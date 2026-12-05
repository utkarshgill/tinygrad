import os, subprocess, sys, textwrap
from pathlib import Path

import pytest

pytestmark = pytest.mark.parametrize('hcq_runtime', ['PYTHON', 'CPU'])


def run_mock(source: str, tmp_path: Path, hcq_runtime: str):
  env = dict(os.environ, DEV='MOCK+QCOM:IR3;CPU:CLANG', HCQ_RUNTIME_DEV=hcq_runtime, CACHEDB=str(tmp_path / 'cache.db'),
             BEAM='0', JIT='1', DEBUG='0', PROFILE='0')
  result = subprocess.run([sys.executable, '-c', textwrap.dedent(source)], cwd=Path(__file__).resolve().parents[3],
                          env=env, text=True, capture_output=True, timeout=60)
  assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize('call_before_open', [False, True])
def test_native_ioctl_preserves_runtime_and_executes_jit_inputs(tmp_path, hcq_runtime, call_before_open):
  run_mock('''
    from tinygrad.runtime.autogen import mesa  # Load a libc dependency before installing the mock ioctl.
    import ctypes, gc, os
    from tinygrad import Device, Tensor, TinyJit, dtypes
    from tinygrad.runtime.ops_qcom import QCOMComputeQueue, QCOMDevice
    from tinygrad.runtime.support.hcq2 import HCQ_RUNTIME_DEV, ccall
    from tinygrad.runtime.support.c import DLL
    from tinygrad.runtime.support.elf import link_sym
    from tinygrad.runtime.ops_cpu import CPUProgram
    from tinygrad.runtime.ops_python import PythonProgram
    from tinygrad.runtime.autogen import kgsl, libc
    from test.mockgpu.mockgpu import tracked_fds
    from test.mockgpu.qcom.qcomdriver import _ioctl_callback, _native_ioctl, _ioctl_request

    original_submit, original_encode, original_lower = QCOMComputeQueue.submit, QCOMDevice.pm_encode, QCOMDevice.pm_lower
    original_cpu_call, original_ioctl = CPUProgram.__call__, libc.dll.ioctl
    original_python_call = PythonProgram.__call__
    early_call = ccall(libc.dll.ioctl, 0, 0, 0) if CALL_BEFORE_OPEN else None
    device = Device['QCOM']
    if early_call is not None:
      # A graph built before open names the symbol; linking after open finds the mock.
      assert early_call.body.arg.name == 'ioctl'
      address = link_sym(early_call.body.arg.name, list(DLL._loaded_.values()))
      assert address == ctypes.cast(_ioctl_callback, ctypes.c_void_p).value
      info = kgsl.struct_kgsl_devinfo()
      request = kgsl.struct_kgsl_device_getproperty(type=kgsl.KGSL_PROP_DEVICE_INFO,
        value=ctypes.addressof(info), sizebytes=ctypes.sizeof(info))
      call = type(_ioctl_callback)(address)
      assert call(device.fd.fd, _ioctl_request(kgsl.IOCTL_KGSL_DEVICE_GETPROPERTY), ctypes.addressof(request)) == 0
      assert info.chip_id == 0x06030000
    driver = tracked_fds[device.fd.fd].driver
    context = driver.contexts[device.ctx]
    assert HCQ_RUNTIME_DEV.value == os.environ['HCQ_RUNTIME_DEV']
    assert CPUProgram.__call__ is original_cpu_call
    assert PythonProgram.__call__ is original_python_call
    assert _native_ioctl is original_ioctl
    assert libc.dll.ioctl is _ioctl_callback
    assert type(device) is QCOMDevice
    assert QCOMComputeQueue.submit is original_submit
    assert device.pm_encode is original_encode
    assert QCOMDevice.pm_lower is device.pm_lower is original_lower

    @TinyJit
    def compute(value): return (value * 3 + 2).realize()

    previous = context.completed_timestamp
    for offset in (0, 7, -4, 23, 5):
      values = [offset + i for i in range(4)]
      value = Tensor(values, device='QCOM', dtype=dtypes.float32).realize()
      # Cached host programs retain only the numeric callback address.
      if compute.cnt >= 2: gc.collect()
      assert compute(value).tolist() == [x * 3 + 2 for x in values]
      device.synchronize()
      assert context.next_timestamp == context.completed_timestamp > previous
      assert not any(ctx.drawqueue for ctx in driver.contexts.values())
      previous = context.completed_timestamp
    assert compute.cnt == 5 and compute.captured is not None
    assert QCOMComputeQueue.submit is original_submit
    assert QCOMDevice.pm_encode is device.pm_encode is original_encode
    assert QCOMDevice.pm_lower is device.pm_lower is original_lower
    assert HCQ_RUNTIME_DEV.value == os.environ['HCQ_RUNTIME_DEV']
    assert libc.dll.ioctl is _ioctl_callback
    assert CPUProgram.__call__ is original_cpu_call
    assert PythonProgram.__call__ is original_python_call
    timeline = device.timeline.host.view(fmt='Q')
    assert timeline[0] == timeline[1] > 0
  '''.replace('CALL_BEFORE_OPEN', repr(call_before_open)), tmp_path, hcq_runtime)


@pytest.mark.parametrize('size', [16, 257, 1025])
def test_native_ioctl_batched_and_interleaved_jit_requests(tmp_path, hcq_runtime, size):
  run_mock('''
    import os
    from tinygrad import Device, Tensor, TinyJit, dtypes
    from tinygrad.runtime.support.hcq2 import HCQ_RUNTIME_DEV

    @TinyJit
    def compute(value):
      a = (value + 1).realize()
      b = (a * 3).realize()
      return b.sum().realize(), (b - 2).realize()

    @TinyJit
    def other(value): return (value * 7 - 1).realize()

    for offset in (0, 7, -4, 23, 5, 11):
      values = [offset + (i % 31) - 15 for i in range(SIZE)]
      value = Tensor(values, device='QCOM', dtype=dtypes.float32).realize()
      total, output = compute(value)
      assert total.item() == sum((x + 1) * 3 for x in values)
      assert output.tolist() == [(x + 1) * 3 - 2 for x in values]
      assert other(value).tolist() == [x * 7 - 1 for x in values]
    assert compute.captured is not None and other.captured is not None
    assert HCQ_RUNTIME_DEV.value == os.environ['HCQ_RUNTIME_DEV']
    Device['QCOM'].synchronize()
  '''.replace('SIZE', str(size)), tmp_path, hcq_runtime)


@pytest.mark.parametrize('bounds', [(-0.5, 0.5), (0.0, 1.0)])
def test_native_ioctl_executes_float_clip(tmp_path, hcq_runtime, bounds):
  run_mock('''
    from tinygrad import Device, Tensor, TinyJit, dtypes
    lower, upper = BOUNDS

    @TinyJit
    def compute(value): return value.clip(lower, upper).realize()

    for values in ((-2.0, -0.25, 0.5, 3.0), (3.0, 0.25, -0.5, -4.0), (-0.75, 0.0, 0.125, 0.75)):
      result = compute(Tensor(values, device='QCOM', dtype=dtypes.float32).realize())
      Device['QCOM'].synchronize()
      assert result.tolist() == [min(max(value, lower), upper) for value in values]
  '''.replace('BOUNDS', repr(bounds)), tmp_path, hcq_runtime)


def test_image_matmul_matches_numpy(tmp_path, hcq_runtime):
  run_mock('''
    import numpy as np
    from tinygrad import Context, Tensor
    a = np.arange(15, dtype=np.float32).reshape(5, 3)
    b = np.arange(15, dtype=np.float32).reshape(3, 5) - 7
    with Context(IMAGE=1, FLOAT16=0): actual = (Tensor(a) @ Tensor(b)).numpy()
    np.testing.assert_array_equal(actual, a @ b)
  ''', tmp_path, hcq_runtime)


def test_float_flush_and_destination_conversion(tmp_path, hcq_runtime):
  run_mock('''
    import numpy as np
    from tinygrad import Tensor
    values = Tensor(np.array([1e-45, -1e-39, 1.0], np.float32))
    np.testing.assert_array_equal((values * 1.5).numpy().view(np.uint32), [0, 0x80000000, 0x3fc00000])
    values = Tensor(np.array([1 + 2**-11 + 2**-13, 1e5, 2**-15 + 2**-17], np.float32))
    actual = (values * Tensor(np.ones(3, np.float32))).half().numpy().view(np.uint16)
    np.testing.assert_array_equal(actual, [0x3c00, 0x7bff, 0])
  ''', tmp_path, hcq_runtime)


def test_native_ioctl_executes_half_mad_jit(tmp_path, hcq_runtime):
  run_mock('''
    from tinygrad import Device, Tensor, TinyJit, dtypes

    @TinyJit
    def compute(a, b, c): return (a * b + c).realize()

    cases = (
      ((2**-8, 2**-8, 2**-8, 2**-8), (2**-8, 2**-8, 2**-8, 2**-8),
       (2**-14, -2**-14, 0.0, 0.0), (2**-14, -2**-14, 0.0, 0.0)),
      ((1.0009765625, -2.0, 0.25, 2.0), (1.0009765625, 3.0, 2.0, 0.5), (-1.00390625, 1.0, 0.25, -1.0),
       (-0.001953125, -5.0, 0.75, 0.0)),
      ((0.5, 2.0, -1.0, 4.0), (1.0, 3.0, 4.0, 0.5), (2**-12, 1.0, 0.0, -1.0), (0.5, 7.0, -4.0, 1.0)),
      ((2.0, 1.0009765625, 0.5, -2.0), (0.5, 1.0009765625, 1.0, 3.0), (-1.0, -1.00390625, 2**-12, 1.0),
       (0.0, -0.001953125, 0.5, -5.0)),
    )
    for a, b, c, expected in cases:
      result = compute(*(Tensor(values, device='QCOM', dtype=dtypes.float16).realize() for values in (a, b, c)))
      Device['QCOM'].synchronize()
      assert result.tolist() == list(expected)
    assert compute.captured is not None
  ''', tmp_path, hcq_runtime)


@pytest.mark.parametrize('source_type', ['float32', 'uint16'])
def test_half_cast_rounding_through_mock_qcom(tmp_path, hcq_runtime, source_type):
  run_mock('''
    import numpy as np
    from tinygrad import Device, Tensor, dtypes

    source_type = SOURCE_TYPE
    values = ([0.0, -0.0, 1.0006, -1.0006, 65520.0, -65520.0, 2**-25, 3 * 2**-25]
              if source_type == 'float32' else [2049, 2051, 32783, 32784, 32785, 65519, 65520, 65535])
    source = Tensor(values, device='QCOM', dtype=getattr(dtypes, source_type)).realize()
    actual = source.cast(dtypes.float16).numpy()
    Device['QCOM'].synchronize()
    with np.errstate(over='ignore'):
      expected = np.array(values, dtype=source_type).astype(np.float16)
    np.testing.assert_array_equal(actual.view(np.uint16), expected.view(np.uint16))
  '''.replace('SOURCE_TYPE', repr(source_type)), tmp_path, hcq_runtime)


def test_half_exp_overflow_through_mock_qcom(tmp_path, hcq_runtime):
  run_mock('''
    import numpy as np
    from tinygrad import Device, Tensor, dtypes

    actual = Tensor([12.0], device='QCOM', dtype=dtypes.float16).exp().numpy()
    Device['QCOM'].synchronize()
    expected = np.array([np.inf], dtype=np.float16)
    assert actual.dtype == np.float16, actual.dtype
    np.testing.assert_array_equal(actual.view(np.uint16), expected.view(np.uint16))
  ''', tmp_path, hcq_runtime)


def test_training_step_matches_numpy(tmp_path, hcq_runtime):
  run_mock('''
    import numpy as np
    from tinygrad import Context, Device, Tensor, nn

    x = ((np.arange(33 * 7, dtype=np.float32) % 17 - 8) / 8).reshape(33, 7)
    weights = ((np.arange(7 * 5, dtype=np.float32) % 11 - 5) / 16).reshape(7, 5)
    bias = np.array([-2, -1, 0, 1, 2], dtype=np.float32) / 32
    target = ((np.arange(33 * 5, dtype=np.float32) % 13 - 6) / 16).reshape(33, 5)
    expected_prediction = x @ weights + bias
    residual = expected_prediction - target
    expected_loss = np.mean(residual ** 2)
    expected_weight_grad = x.T @ residual * np.float32(2 / residual.size)
    expected_bias_grad = residual.sum(axis=0) * np.float32(2 / residual.size)
    learning_rate = 1 / 32

    inputs, parameters, offsets, targets = (Tensor(value, device='QCOM').realize() for value in (x, weights, bias, target))
    optimizer = nn.optim.SGD([parameters, offsets], lr=learning_rate)
    with Context(TRAINING=1):
      optimizer.zero_grad()
      prediction = inputs @ parameters + offsets
      loss = ((prediction - targets) ** 2).mean()
      loss.backward()
      np.testing.assert_allclose(prediction.numpy(), expected_prediction, rtol=1e-5, atol=1e-6)
      np.testing.assert_allclose(loss.item(), expected_loss, rtol=1e-5, atol=1e-6)
      np.testing.assert_allclose(parameters.grad.numpy(), expected_weight_grad, rtol=1e-5, atol=1e-6)
      np.testing.assert_allclose(offsets.grad.numpy(), expected_bias_grad, rtol=1e-5, atol=1e-6)
      optimizer.step()
    Device['QCOM'].synchronize()
    np.testing.assert_allclose(parameters.numpy(), weights - learning_rate * expected_weight_grad, rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(offsets.numpy(), bias - learning_rate * expected_bias_grad, rtol=1e-5, atol=1e-6)
  ''', tmp_path, hcq_runtime)

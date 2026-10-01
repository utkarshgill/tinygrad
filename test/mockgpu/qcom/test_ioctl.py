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
    assert not hasattr(PythonProgram, 'external_calls')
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


def test_native_ioctl_batched_and_interleaved_jit_requests(tmp_path, hcq_runtime):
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
      values = [offset + i for i in range(16)]
      value = Tensor(values, device='QCOM', dtype=dtypes.float32).realize()
      total, output = compute(value)
      assert total.item() == sum((x + 1) * 3 for x in values)
      assert output.tolist() == [(x + 1) * 3 - 2 for x in values]
      assert other(value).tolist() == [x * 7 - 1 for x in values]
    assert compute.captured is not None and other.captured is not None
    assert HCQ_RUNTIME_DEV.value == os.environ['HCQ_RUNTIME_DEV']
    Device['QCOM'].synchronize()
  ''', tmp_path, hcq_runtime)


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


def test_native_ioctl_executes_half_mad_jit(tmp_path, hcq_runtime):
  run_mock('''
    from tinygrad import Device, Tensor, TinyJit, dtypes

    @TinyJit
    def compute(a, b, c): return (a * b + c).realize()

    cases = (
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


def test_native_ioctl_profile_compiles_and_links(tmp_path, hcq_runtime):
  run_mock('''
    import os
    from tinygrad import Device, Tensor, dtypes
    from tinygrad.engine.realize import compile_linear, link_linear
    from tinygrad.runtime.ops_qcom import QCOMDevice
    from tinygrad.runtime.support.hcq2 import HCQ_RUNTIME_DEV

    original_lower = QCOMDevice.pm_lower
    device = Device['QCOM']
    compiled = compile_linear(Tensor.ones(4, device='QCOM').contiguous().schedule_linear(), profile=True)
    call = link_linear(compiled).src[0].without_after
    ((name, index),) = call.arg.aux.slots
    assert name == 'QCOM' and call.src[1 + index].buffer.dtype == dtypes.uint64
    assert HCQ_RUNTIME_DEV.value == os.environ['HCQ_RUNTIME_DEV']
    assert QCOMDevice.pm_lower is device.pm_lower is original_lower
  ''', tmp_path, hcq_runtime)


@pytest.mark.parametrize('failure', ['ioctl', 'gpu'])
def test_native_ioctl_preserves_submission_failure(failure, tmp_path, hcq_runtime):
  run_mock('''
    import ctypes, errno, os
    from tinygrad import Device, Tensor, dtypes
    from tinygrad.runtime.autogen import kgsl
    device = Device['QCOM']
    from test.mockgpu.mockgpu import tracked_fds
    from test.mockgpu.qcom.qcomdriver import QCOMSubmissionError, _ioctl_callback, _ioctl_request

    file = tracked_fds[device.fd.fd]
    driver = file.driver
    context = driver.contexts[device.ctx]
    value = Tensor([1., 2., 3., 4.], device='QCOM', dtype=dtypes.float32).realize()
    device.synchronize()
    completed = context.completed_timestamp
    timeline_done = device.timeline.host.view(fmt='Q')[0]
    error = ValueError('injected native ioctl failure')
    calls = []
    def fail(*args):
      calls.append(args)
      raise error

    if FAILURE == 'ioctl':
      driver.ioctl_handlers[_ioctl_request(kgsl.IOCTL_KGSL_GPU_COMMAND)] = (kgsl.IOCTL_KGSL_GPU_COMMAND.args[3], fail)
    else:
      context.gpu.execute = fail
    (value + 1).realize()
    assert calls and file.submission_error is error
    try:
      device.synchronize()
    except QCOMSubmissionError as caught:
      assert caught.__cause__ is error
    else:
      raise AssertionError('native ioctl failure was swallowed')
    assert context.completed_timestamp == completed
    timeline = device.timeline.host.view(fmt='Q')
    assert timeline[0] == timeline_done < timeline[1]
    call_count = len(calls)
    assert _ioctl_callback(device.fd.fd, _ioctl_request(kgsl.IOCTL_KGSL_GPU_COMMAND), None) == -1
    assert ctypes.get_errno() == errno.EIO and len(calls) == call_count
    # Leave the failed timeline untouched; normal teardown cannot synchronize it.
    os._exit(0)
  '''.replace('FAILURE', repr(failure)), tmp_path, hcq_runtime)


def test_fault_policy_is_identical_through_python_and_native_ioctl(tmp_path, hcq_runtime):
  run_mock('''
    import ctypes, errno
    from tinygrad.runtime.autogen import kgsl
    from tinygrad.runtime.support.system import FileIOInterface
    from test.mockgpu.mockgpu import tracked_fds
    from test.mockgpu.qcom.qcomdriver import GPUObject, QCOMSubmissionError, _ioctl_callback, _ioctl_request

    interface = FileIOInterface('/dev/kgsl-3d0')
    file = tracked_fds[interface.fd]
    driver = file.driver
    error = ValueError('saved submission failure')
    driver.submission_errors[file.fd] = error
    for native in (False, True):
      object_id = driver._register_object(GPUObject(4096, file.fd))
      free = kgsl.struct_kgsl_gpuobj_free(id=object_id)
      call = _ioctl_callback if native else file.ioctl
      assert call(file.fd, _ioctl_request(kgsl.IOCTL_KGSL_GPUOBJ_FREE), ctypes.addressof(free)) == 0
      assert object_id not in driver.gpu_objects and file.submission_error is error
      for ioctl in (kgsl.IOCTL_KGSL_GPU_COMMAND, kgsl.IOCTL_KGSL_CMDSTREAM_READTIMESTAMP_CTXTID):
        if native:
          assert call(file.fd, _ioctl_request(ioctl), None) == -1
          assert ctypes.get_errno() == errno.EIO
        else:
          try:
            call(file.fd, _ioctl_request(ioctl), 0)
          except QCOMSubmissionError as caught:
            assert caught.__cause__ is error
          else:
            raise AssertionError('failed descriptor admitted non-cleanup ioctl')
      assert file.submission_error is error
    del interface
    assert not driver.submission_errors and not driver.gpu_objects
  ''', tmp_path, hcq_runtime)


def test_native_ioctl_attributes_drained_fault_to_submission_owner(tmp_path, hcq_runtime):
  run_mock('''
    import ctypes
    from tinygrad import Device, Tensor
    from tinygrad.runtime.autogen import kgsl
    device = Device['QCOM']
    from test.mockgpu.mockgpu import tracked_fds
    from test.mockgpu.qcom.qcomdriver import GPUObject, KGSLDrawContext, KGSLSubmission, QCOMSubmissionError, _ioctl_callback, _ioctl_request

    caller = tracked_fds[device.fd.fd]
    driver = caller.driver
    other = driver.open('/dev/kgsl-3d0', 0, 0, driver.tracked_files[0])
    tracked_fds[other.fd] = other
    context_id = driver.next_context_id
    driver.next_context_id += 1
    driver.contexts[context_id] = context = KGSLDrawContext(other.fd, next_timestamp=1)
    error = ValueError('injected other-owner execution failure')
    def fail(*args): raise error
    context.gpu.execute = fail
    words = (ctypes.c_uint32 * 1)(0)
    driver._register_object(GPUObject(ctypes.sizeof(words), other.fd, ctypes.addressof(words)))
    context.drawqueue.append(KGSLSubmission(1, ctypes.addressof(words), ctypes.sizeof(words)))
    second_context_id = driver.next_context_id
    driver.next_context_id += 1
    driver.contexts[second_context_id] = second_context = KGSLDrawContext(other.fd, next_timestamp=1)
    second_error = ValueError('injected second failure from the same owner')
    ready_to_fault = False
    def fail_again(*args):
      if ready_to_fault: raise second_error
      return 0  # This context remains blocked during the first drain.
    second_context.gpu.execute = fail_again
    second_context.drawqueue.append(KGSLSubmission(1, ctypes.addressof(words), ctypes.sizeof(words)))

    request = kgsl.struct_kgsl_cmdstream_readtimestamp_ctxtid(context_id=device.ctx, type=kgsl.KGSL_TIMESTAMP_RETIRED)
    read_timestamp = _ioctl_request(kgsl.IOCTL_KGSL_CMDSTREAM_READTIMESTAMP_CTXTID)
    assert _ioctl_callback(caller.fd, read_timestamp, ctypes.addressof(request)) == 0
    assert driver.submission_errors == {other.fd: error}
    assert caller.submission_error is None and other.submission_error is error
    assert context.faulted and context.completed_timestamp == 0
    assert not context.drawqueue and len(second_context.drawqueue) == 1
    ready_to_fault = True
    result = _ioctl_callback(caller.fd, read_timestamp, ctypes.addressof(request))
    assert driver.submission_errors == {other.fd: error}, driver.submission_errors
    assert result == 0 and caller.submission_error is None and other.submission_error is error
    assert second_context.faulted and second_context.completed_timestamp == 0
    assert not any(ctx.drawqueue for ctx in driver.contexts.values())
    try:
      other.ioctl(other.fd, read_timestamp, 0)
    except QCOMSubmissionError as caught:
      assert caught.__cause__ is error
    else:
      raise AssertionError('the submission owner did not receive its failure')
    assert (Tensor([1., 2.], device='QCOM') + 1).tolist() == [2., 3.]
    device.synchronize()
    assert caller.submission_error is None and not driver.contexts[device.ctx].faulted
  ''', tmp_path, hcq_runtime)


def test_native_wait_racing_with_close_does_not_restore_owner_errors(tmp_path, hcq_runtime):
  run_mock('''
    import ctypes, errno, threading, time
    from tinygrad.runtime.autogen import kgsl
    from tinygrad.runtime.support.system import FileIOInterface
    from test.mockgpu.mockgpu import tracked_fds
    from test.mockgpu.qcom.qcomdriver import GPUObject, KGSLDrawContext, KGSLSubmission, _ioctl_callback, _ioctl_request

    interface = FileIOInterface('/dev/kgsl-3d0')
    fd = interface.fd
    file = tracked_fds[fd]
    driver = file.driver
    driver.contexts[1] = context = KGSLDrawContext(fd, next_timestamp=1)
    words = (ctypes.c_uint32 * 1)(0)
    driver._register_object(GPUObject(ctypes.sizeof(words), fd, ctypes.addressof(words)))
    context.drawqueue.append(KGSLSubmission(1, ctypes.addressof(words), ctypes.sizeof(words)))
    KGSLSubmission.pm4_words = lambda self: (0,)  # No raw command-pointer dereference in this race check.
    context.gpu.execute = lambda words, cursor: cursor
    blocked, resume = threading.Event(), threading.Event()
    def pause(delay):
      blocked.set()
      assert resume.wait(5)
    time.sleep = pause
    wait = kgsl.struct_kgsl_device_waittimestamp_ctxtid(context_id=1, timestamp=1, timeout=0)
    result = []
    def wait_for_timestamp():
      status = _ioctl_callback(fd, _ioctl_request(kgsl.IOCTL_KGSL_DEVICE_WAITTIMESTAMP_CTXTID), ctypes.addressof(wait))
      result.append((status, ctypes.get_errno()))
    waiter = threading.Thread(target=wait_for_timestamp)
    waiter.start()
    try:
      assert blocked.wait(5)
      del interface  # The callback keeps the descriptor alive, but not this owning interface.
      assert fd not in tracked_fds and file.closed
      assert not driver.contexts and not driver.gpu_objects and not driver.submission_errors
    finally:
      resume.set()
      waiter.join(timeout=5)
    assert not waiter.is_alive() and result == [(-1, errno.EIO)], result
    assert not driver.contexts and not driver.gpu_objects and not driver.submission_errors
    assert not context.drawqueue and context.completed_timestamp == 0
  ''', tmp_path, hcq_runtime)


def test_untracked_ioctl_uses_real_symbol(tmp_path, hcq_runtime):
  run_mock('''
    import ctypes
    from tinygrad import Device
    from tinygrad.runtime.autogen import libc
    Device['QCOM']
    import test.mockgpu.mockgpu as mock
    import test.mockgpu.qcom.qcomdriver as qcom

    calls = []
    def real_ioctl(fd, request, argp):
      calls.append((fd.value, request.value, argp.value))
      ctypes.cast(argp, ctypes.POINTER(ctypes.c_uint64)).contents.value = 456
      return -7
    qcom._native_ioctl = real_ioctl
    argument = ctypes.c_uint64(123)
    assert -1 not in mock.tracked_fds
    assert libc.dll.ioctl is qcom._ioctl_callback
    assert libc.dll.ioctl(-1, 0xC040094A, ctypes.addressof(argument)) == -7
    assert calls == [(-1, 0xC040094A, ctypes.addressof(argument))]
    assert argument.value == 456
  ''', tmp_path, hcq_runtime)

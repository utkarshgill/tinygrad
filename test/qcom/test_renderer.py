import os
import subprocess
import sys

import pytest

from tinygrad import dtypes
from tinygrad.codegen import to_program
from tinygrad.helpers import Target
from tinygrad.renderer.nir import IR3Renderer
from tinygrad.runtime.autogen import mesa
from tinygrad.runtime.support.compiler_mesa import IR3Compiler
from tinygrad.uop.ops import KernelInfo, UOp
from test.mockgpu.qcom.ir3 import decode_ir3


@pytest.mark.parametrize('source_dtype', [dtypes.float32, dtypes.uint16])
def test_half_cast_compiles_with_nearest_rounding(source_dtype):
  renderer = IR3Renderer(Target('QCOM', 'IR3', 'a630'))
  source = UOp.param(1, source_dtype, 1).index(UOp.const(0)).load()
  output = UOp.param(0, dtypes.float16, 1).index(UOp.const(0))
  program = to_program(output.store(source.cast(dtypes.float16)).sink(arg=KernelInfo(name='half_cast')), renderer).to_elf()
  code = IR3Compiler.unpack_lib(program.lib)[3]
  conversions = [instruction for instruction in decode_ir3(code) if instruction.name in ('cov.f32f16', 'cov.u16f16')]
  assert len(conversions) == 1
  assert conversions[0].fields['ROUND'] == mesa.ROUND_EVEN


def test_half_rounding_through_mock_qcom():
  # A fresh process installs the mock KGSL driver without changing this test process's devices.
  script = """
import numpy as np
from tinygrad import Tensor, dtypes

for dtype, numpy_dtype, values in (
  (dtypes.float32, np.float32, [0.0, -0.0, 1.0006, -1.0006, 65520.0, -65520.0, 2**-25, 3 * 2**-25]),
  (dtypes.uint16, np.uint16, [2049, 2051, 32783, 32784, 32785, 65519, 65520, 65535]),
):
  source = Tensor(values, dtype=dtype).realize()
  actual = source.cast(dtypes.float16).numpy()
  with np.errstate(over='ignore'):
    expected = np.array(values, dtype=numpy_dtype).astype(np.float16)
  np.testing.assert_array_equal(actual.view(np.uint16), expected.view(np.uint16))

actual = Tensor([12.0], dtype=dtypes.float16).exp().numpy()
assert actual.dtype == np.float16 and np.isposinf(actual).all()
"""
  result = subprocess.run([sys.executable, '-c', script], env={**os.environ, 'DEV': 'MOCK+QCOM:IR3;CPU:CLANG', 'HCQ_RUNTIME_DEV': 'CPU'},
                          capture_output=True, text=True, timeout=60)
  assert result.returncode == 0, result.stdout + result.stderr

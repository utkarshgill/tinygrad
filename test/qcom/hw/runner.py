import hashlib, io, json, sys
from contextlib import redirect_stdout
from tinygrad import Device, Tensor, UOp, dtypes
from tinygrad.dtype import AddrSpace
from tinygrad.helpers import DEV
from tinygrad.runtime.support.compiler_mesa import IR3Compiler, disas_adreno
from tinygrad.uop.ops import AxisType, KernelInfo

_RESULT_PREFIX = "QCOM_ORACLE_RESULT="

def _raw_words(values, dtype):
  unsigned = {1: dtypes.uint8, 2: dtypes.uint16, 4: dtypes.uint32, 8: dtypes.uint64}[dtype.itemsize]
  words = Tensor(values, dtype=dtype, device="PYTHON").bitcast(unsigned).tolist()
  assert isinstance(words, list)
  return [f"{word:0{dtype.itemsize * 2}x}" for word in words]


def add_u32():
  lhs_values, rhs_values = [0, 1, 0x7fffffff, 0xffffffff], [0, 0xffffffff, 1, 2]
  lhs, rhs = Tensor(lhs_values, dtype=dtypes.uint32), Tensor(rhs_values, dtype=dtypes.uint32)
  return lhs + rhs, {"lhs": _raw_words(lhs_values, dtypes.uint32), "rhs": _raw_words(rhs_values, dtypes.uint32)}


def select_u8():
  condition_values = [0, 1, 2, 0]
  lhs_values, rhs_values = [0x12, 0x34, 0x56, 0x78], [0x9a, 0xbc, 0xde, 0xf0]
  condition = Tensor(condition_values, dtype=dtypes.uint8) != 0
  lhs, rhs = Tensor(lhs_values, dtype=dtypes.uint8), Tensor(rhs_values, dtype=dtypes.uint8)
  return condition.where(lhs, rhs), {"condition": _raw_words(condition_values, dtypes.uint8),
    "lhs": _raw_words(lhs_values, dtypes.uint8), "rhs": _raw_words(rhs_values, dtypes.uint8)}


def compare_u32_max():
  source_values = [0, 1, 0xfffffffe, 0xffffffff]
  return Tensor(source_values, dtype=dtypes.uint32) < 0xffffffff, \
    {"source": _raw_words(source_values, dtypes.uint32), "limit": ["ffffffff"]}


def sign_extend_i8():
  source_values = [0, 0x7f, 0x80, 0xff]
  source = Tensor(source_values, dtype=dtypes.uint8).bitcast(dtypes.int8)
  return source.cast(dtypes.int16).bitcast(dtypes.uint16), {"source": _raw_words(source_values, dtypes.uint8)}


def multiply_i16():
  lhs_values, rhs_values = [-1, -32768, 0x1234, 300], [2, 2, 10, 200]
  lhs, rhs = Tensor(lhs_values, dtype=dtypes.int16), Tensor(rhs_values, dtype=dtypes.int16)
  return (lhs * rhs).bitcast(dtypes.uint16), {
    "lhs": _raw_words(lhs_values, dtypes.int16), "rhs": _raw_words(rhs_values, dtypes.int16)}


def multiply_u32():
  lhs_values = [0x00010002, 0xffff0003, 0xffffffff, 0x80000000]
  rhs_values = [0x00030004, 0xaaaa0005, 2, 3]
  lhs, rhs = Tensor(lhs_values, dtype=dtypes.uint32), Tensor(rhs_values, dtype=dtypes.uint32)
  return lhs * rhs, {"lhs": _raw_words(lhs_values, dtypes.uint32), "rhs": _raw_words(rhs_values, dtypes.uint32)}


def shift_u64_variable():
  source_values = [0x123456789abcdef0, 0x8000000000000000, 0xffffffffffffffff, 1]
  shift_values = [4, 8, 31, 63]
  source = Tensor(source_values, dtype=dtypes.uint64)
  shift = Tensor(shift_values, dtype=dtypes.uint32)
  return source >> shift, {"source": _raw_words(source_values, dtypes.uint64),
                           "shift": _raw_words(shift_values, dtypes.uint32)}


def shift_u16_boundary():
  def kernel(output: UOp, shifts: UOp) -> UOp:
    lane = UOp.range(4, 0, AxisType.GLOBAL)
    source = UOp.const(0x8001, dtypes.uint16)
    shift = shifts.index(lane).load()
    return output.index(lane).store(source >> shift).end(lane).sink(arg=KernelInfo(name="shift_u16_boundary", opts_to_apply=()))

  shifts = Tensor([16, 17, 18, 19], dtype=dtypes.uint16)
  output = Tensor.custom_kernel(Tensor.empty(4, dtype=dtypes.uint16), shifts, fxn=kernel)[0]
  return output, {"source": ["8001"], "shift": ["0010", "0011", "0012", "0013"]}


def half_constant_add():
  source_values, constant_values = [0.0, 0.0, 0.0, 0.0], [1.5, 2.5, 3.5, 4.5]
  source = Tensor(source_values, dtype=dtypes.float16)
  index = Tensor.arange(4)
  constants = (index == 0).where(1.5, (index == 1).where(2.5, (index == 2).where(3.5, 4.5)))
  return (source + constants).bitcast(dtypes.uint16), {"source": _raw_words(source_values, dtypes.float16),
    "constant_values_f32": _raw_words(constant_values, dtypes.float32)}


def half_multiply_to_full():
  lhs_bits = [0x3c01, 0x3c01, 0x3bff, 0x7bff]
  rhs_bits = [0x3c01, 0x3c02, 0x3c01, 0x0400]
  lhs = Tensor(lhs_bits, dtype=dtypes.uint16).bitcast(dtypes.float16)
  rhs = Tensor(rhs_bits, dtype=dtypes.uint16).bitcast(dtypes.float16)
  return (lhs * rhs).cast(dtypes.float32).bitcast(dtypes.uint32), {
    "lhs": [f"{value:04x}" for value in lhs_bits], "rhs": [f"{value:04x}" for value in rhs_bits]}


def shared_rotate():
  def kernel(output: UOp) -> UOp:
    group = UOp.range(2, 0, AxisType.GLOBAL)
    lane = UOp.range(128, 1, AxisType.LOCAL)
    index = group * 128 + lane
    shared = UOp.placeholder((128,), dtypes.uint32, 0, AddrSpace.LOCAL)
    barrier = shared.index(lane).store(index.cast(dtypes.uint32)).barrier()
    value = shared.after(barrier).index((lane + 1) & 127).load()
    return output.index(index).store(value).end(lane, group).sink(arg=KernelInfo(name="shared_rotate", opts_to_apply=()))

  output = Tensor.custom_kernel(Tensor.empty(256, dtype=dtypes.uint32), fxn=kernel)[0]
  return output, {}


def private_lookup():
  def kernel(output: UOp, source: UOp) -> UOp:
    lane = UOp.range(4, 0, AxisType.GLOBAL)
    private = UOp.placeholder((128,), dtypes.uint32, 0, AddrSpace.REG)
    initialized = private.after(UOp.group(*(private.index(i).store(source.index(i).load()) for i in range(128))))
    index = (lane * 37) & 127
    value = initialized.index(index).load()
    return output.index(lane).store(value).end(lane).sink(arg=KernelInfo(name="private_lookup", opts_to_apply=()))

  source_values = list(range(128))
  source = Tensor(source_values, dtype=dtypes.uint32)
  output = Tensor.custom_kernel(Tensor.empty(4, dtype=dtypes.uint32), source, fxn=kernel)[0]
  return output, {"source": _raw_words(source_values, dtypes.uint32)}


def divergent_loop():
  def kernel(output: UOp, limits: UOp) -> UOp:
    lane = UOp.range(4, 0, AxisType.GLOBAL)
    loop = UOp.loop(1)
    counter = UOp.placeholder((1,), dtypes.int32, 0, AddrSpace.REG)
    counter = counter.after(lane)[0].set(0)
    value = counter.after(loop)[0].load() + 1
    update = counter[0].store(value)
    counter = counter.after(update.end(loop, value < limits.index(lane).load()))
    return output.index(lane).store(counter[0].load()).end(lane).sink(
      arg=KernelInfo(name="divergent_loop", opts_to_apply=()))

  limit_values = [1, 2, 3, 4]
  limits = Tensor(limit_values, dtype=dtypes.int32)
  output = Tensor.custom_kernel(Tensor.empty(4, dtype=dtypes.int32), limits, fxn=kernel)[0]
  return output, {"limits": _raw_words(limit_values, dtypes.int32)}


def conversion_matrix():
  u32_values = [0, 1, 0x7fffffff, 0xffffffff]
  s32_values = [-0x80000000, -1, 0, 0x7fffffff]
  f32_values = [-2.75, -0.0, 1.5, 65504.0]
  f32_unsigned_values = [0.0, 1.0, 1.5, 4294967040.0]
  u16_values = [0, 1, 32768, 65535]
  f16_bits = [0x0000, 0x8000, 0x3c00, 0x7bff]
  u32 = Tensor(u32_values, dtype=dtypes.uint32)
  s32 = Tensor(s32_values, dtype=dtypes.int32)
  f32 = Tensor(f32_values, dtype=dtypes.float32)
  f32_unsigned = Tensor(f32_unsigned_values, dtype=dtypes.float32)
  u16 = Tensor(u16_values, dtype=dtypes.uint16)
  f16 = Tensor(f16_bits, dtype=dtypes.uint16).bitcast(dtypes.float16)
  output = Tensor.cat(u32.cast(dtypes.float32).bitcast(dtypes.uint32),
                      s32.cast(dtypes.float32).bitcast(dtypes.uint32),
                      f32.cast(dtypes.int32).bitcast(dtypes.uint32),
                      f32_unsigned.cast(dtypes.uint32),
                      u16.cast(dtypes.float16).bitcast(dtypes.uint16).cast(dtypes.uint32),
                      u16.cast(dtypes.float32).bitcast(dtypes.uint32),
                      f16.cast(dtypes.float32).bitcast(dtypes.uint32),
                      f32.cast(dtypes.float16).bitcast(dtypes.uint16).cast(dtypes.uint32))
  return output, {"u32": _raw_words(u32_values, dtypes.uint32), "s32": _raw_words(s32_values, dtypes.int32),
                  "f32": _raw_words(f32_values, dtypes.float32),
                  "f32_unsigned": _raw_words(f32_unsigned_values, dtypes.float32),
                  "u16": _raw_words(u16_values, dtypes.uint16),
                  "f16": [f"{value:04x}" for value in f16_bits]}


PROBES = {"add_u32": add_u32, "select_u8": select_u8, "compare_u32_max": compare_u32_max, "sign_extend_i8": sign_extend_i8,
          "multiply_i16": multiply_i16, "multiply_u32": multiply_u32,
          "shift_u64_variable": shift_u64_variable, "shift_u16_boundary": shift_u16_boundary,
          "half_constant_add": half_constant_add, "half_multiply_to_full": half_multiply_to_full,
          "shared_rotate": shared_rotate, "private_lookup": private_lookup, "divergent_loop": divergent_loop,
          "conversion_matrix": conversion_matrix}


def main():
  if len(sys.argv) != 2 or sys.argv[1] not in PROBES: raise ValueError("expected one known QCOM oracle probe")
  images = []
  original_compile = IR3Compiler.compile

  def capture_compile(compiler, source):
    lib = original_compile(compiler, source)
    variant, const_state, immediates, image = IR3Compiler.unpack_lib(lib)
    with redirect_stdout(disassembly:=io.StringIO()): disas_adreno(image, compiler.dev_id.gpu_id)
    images.append({"sha256": hashlib.sha256(image).hexdigest(), "hex": image.hex(),
                   "mesa_disassembly": disassembly.getvalue(),
                   "immediate_offset": const_state.allocs.max_const_offset_vec4 * 16,
                   "immediate_hex": immediates.hex(),
                   "mergedregs": bool(variant.mergedregs), "max_reg": variant.info.max_reg,
                   "max_half_reg": variant.info.max_half_reg, "local_size": list(variant.local_size),
                   "work_group_id": variant.cs.work_group_id, "local_invocation_id": variant.cs.local_invocation_id,
                   "pvtmem_size": variant.pvtmem_size})
    return lib

  setattr(IR3Compiler, "compile", capture_compile)
  output_tensor, inputs = PROBES[sys.argv[1]]()
  output = output_tensor.tolist()
  output_hex = [f"{int(value):0{output_tensor.dtype.itemsize * 2}x}" for value in output]
  pm4_mergedregs, pm4_constant_demotion, pm4_local_size = None, None, None
  if DEV.interface.startswith("MOCK"):
    from test.mockgpu.mockgpu import drivers
    pm4_mergedregs = [context.gpu.merged_regs() for driver in drivers for context in driver.contexts.values()]
    pm4_constant_demotion = [context.gpu.constant_demotion_enabled() for driver in drivers for context in driver.contexts.values()]
    pm4_local_size = [list(context.gpu.local_size()) for driver in drivers for context in driver.contexts.values()]
  device_gpu_id = getattr(Device.default, "gpu_id", None)
  result = {"probe": sys.argv[1], "gpu_id": list(device_gpu_id) if device_gpu_id is not None else None, "inputs": inputs,
            "images": images, "pm4_mergedregs": pm4_mergedregs, "pm4_constant_demotion": pm4_constant_demotion,
            "pm4_local_size": pm4_local_size,
            "output": output, "output_hex": output_hex}
  print(_RESULT_PREFIX + json.dumps(result, sort_keys=True, separators=(",", ":")))


if __name__ == "__main__": main()

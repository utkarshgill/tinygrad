import ctypes, gc, math, operator, struct, weakref, pytest
from dataclasses import FrozenInstanceError
from tinygrad import dtypes
from tinygrad.device import Buffer
from tinygrad.runtime.autogen import mesa
import test.mockgpu.qcom.emu as qcom_emu
from test.mockgpu.qcom.ir3 import IR3Instruction, IR3Register, IR3Source, decode_ir3
from test.mockgpu.qcom.emu import (Shader, Dispatch, IR3Program, PrivateMemory, RegisterLayout, WorkgroupBatch,
                                 DEFAULT_LOCAL_MEMORY_BYTES)

def make_batch(group_size, layout, check_range=None, private_memory=None, *, constants=(), group_capacity=1,
               local_memory_size=DEFAULT_LOCAL_MEMORY_BYTES):
  shader = Shader(b'', layout, constants=constants, local_memory_size=local_memory_size, private_memory=private_memory)
  return WorkgroupBatch(Dispatch(shader, (group_capacity, 1, 1), (group_size, 1, 1)), group_capacity, check_range)

def execute_instruction(state, instruction):
  # A one-instruction shader uses the same executor as a dispatched shader.
  positions = [(wave.pc, wave.done) for wave in state.waves]
  for wave in state.waves: wave.pc, wave.done = 0, False
  try: IR3Program((instruction, IR3Instruction('end', (), ()))).execute(state)
  finally:
    for wave, (pc, done) in zip(state.waves, positions): wave.pc, wave.done = pc, done

def f32_bits(value: float) -> int:
  return struct.unpack('<I', struct.pack('<f', value))[0]

def f16_bits(value: float) -> int:
  return struct.unpack('<H', struct.pack('<e', value))[0]

def f16_to_f32_bits(value: int) -> int:
  return f32_bits(struct.unpack('<e', struct.pack('<H', value))[0])

def f32_to_f16_rtz_bits(value: int) -> int:
  sign = (value >> 16) & 0x8000
  exponent = (value >> 23) & 0xff
  mantissa = value & 0x7fffff
  if exponent == 0xff:
    return sign | (0x7c00 if mantissa == 0 else 0x7e00)
  if exponent == 0: return sign
  exponent -= 127
  significand = (1 << 23) | mantissa
  if exponent > 15: return sign | 0x7bff
  if exponent >= -14: return sign | ((exponent + 15) << 10) | ((significand >> 13) & 0x3ff)
  shift = -(exponent + 1)
  return sign | (significand >> shift if shift <= 23 else 0)

def u16_to_f16_rtz_bits(value: int) -> int:
  if value == 0: return 0
  exponent = value.bit_length() - 1
  significand = value << (10 - exponent) if exponent <= 10 else value >> (exponent - 10)
  return ((exponent + 15) << 10) | (significand & 0x3ff)

def s32_to_f32_rtz_bits(value: int) -> int:
  magnitude = abs(value)
  if magnitude == 0: return 0
  exponent = magnitude.bit_length() - 1
  significand = magnitude << (23 - exponent) if exponent <= 23 else magnitude >> (exponent - 23)
  return (0x80000000 if value < 0 else 0) | ((exponent + 127) << 23) | (significand & 0x7fffff)

def s16_to_f32_bits(value: int) -> int:
  signed = value - (1 << 16) if value & 0x8000 else value
  return f32_bits(float(signed))

@pytest.fixture
def completed_batches(monkeypatch):
  completed = []
  original_execute = IR3Program.execute

  def execute_and_record(program, batch):
    original_execute(program, batch)
    completed.append(batch)

  monkeypatch.setattr(IR3Program, 'execute', execute_and_record)
  return completed

@pytest.mark.parametrize('wave_size', [64, 128])
@pytest.mark.parametrize('mergedregs', [False, True])
def test_register_layout_buffer_specs_are_immutable_and_sized(wave_size, mergedregs):
  layout = RegisterLayout(wave_size, mergedregs=mergedregs)
  expected = ({
    'r': (dtypes.uint32, 64 * 4 * wave_size),
    'p': (dtypes.uint32, 4 * wave_size),
    'c': (dtypes.uint32, 256 * 4),
    'shared': (dtypes.uint32, 8 * 4),
  } if mergedregs else {
    'r': (dtypes.uint32, 64 * 4 * wave_size),
    'hr': (dtypes.uint16, 64 * 4 * wave_size),
    'p': (dtypes.uint32, 4 * wave_size),
    'c': (dtypes.uint32, 256 * 4),
    'shared': (dtypes.uint32, 8 * 4),
  })
  specs = layout.buffer_specs(wave_size)
  assert dict(specs) == expected
  with pytest.raises(TypeError): specs['c'] = expected['c']
  assert dict(layout.buffer_specs(wave_size)) == expected

@pytest.mark.parametrize('wave_size', [64, 128])
@pytest.mark.parametrize('mergedregs', [False, True])
@pytest.mark.parametrize('demotion', [False, True])
def test_register_cells_do_not_depend_on_wave_size(wave_size, mergedregs, demotion):
  layout = RegisterLayout(wave_size, mergedregs=mergedregs, constant_demotion=demotion)
  assert layout.location(IR3Register('r', 4, 0)) == ('r', 16, None)
  assert layout.location(IR3Register('hr', 8, 0)) == (('r', 16, 0) if mergedregs else ('hr', 32, None))
  assert layout.location(IR3Register('hr', 8, 1)) == (('r', 16, 16) if mergedregs else ('hr', 33, None))
  assert layout.location(IR3Register('r', 63, 3)) == ('r', 255, None)
  assert layout.location(IR3Register('p', 0, 3)) == ('p', 3, None)
  assert layout.location(IR3Register('c', 8, 1)) == ('c', 33, None)
  assert layout.location(IR3Register('hc', 8, 0)) == (('c', 32, None) if demotion else ('c', 16, 0))
  assert layout.location(IR3Register('hc', 8, 1)) == (('c', 33, None) if demotion else ('c', 16, 16))

def test_single_instruction_uses_current_predicate_mask():
  state = make_batch(2, RegisterLayout(64))
  dst, predicate = IR3Register('r', 0, 0), IR3Register('p', 0, 0)
  for fiber in range(2):
    state.write_register(dst, fiber, 99)
    state.write_register(predicate, fiber, fiber == 0)
  execute_instruction(state, IR3Instruction('predt', (), ()))
  execute_instruction(state, IR3Instruction('mov-immed', (dst,), (IR3Source(7),), fields={'SRC_TYPE': mesa.TYPE_U32, 'DST_TYPE': mesa.TYPE_U32}))
  assert [state.read_register(dst, fiber) for fiber in range(2)] == [7, 99]

  execute_instruction(state, IR3Instruction('predf', (), ()))
  execute_instruction(state, IR3Instruction('mov-immed', (dst,), (IR3Source(8),), fields={'SRC_TYPE': mesa.TYPE_U32, 'DST_TYPE': mesa.TYPE_U32}))
  assert [state.read_register(dst, fiber) for fiber in range(2)] == [7, 8]

  state.waves[0].end_predicate()
  execute_instruction(state, IR3Instruction('mov-immed', (dst,), (IR3Source(9),), fields={'SRC_TYPE': mesa.TYPE_U32, 'DST_TYPE': mesa.TYPE_U32}))
  assert [state.read_register(dst, fiber) for fiber in range(2)] == [9, 9]

@pytest.mark.parametrize('mergedregs', [False, True])
@pytest.mark.parametrize('register', [IR3Register('r', 0, 4), IR3Register('r', 61, 0), IR3Register('r', 64, 0),
                                    IR3Register('r', -1, 0)])
def test_host_and_uop_reject_invalid_register(register, mergedregs):
  state = make_batch(1, RegisterLayout(64, mergedregs=mergedregs))
  with pytest.raises(ValueError): state.write_register(register, 0, 7)
  with pytest.raises(ValueError):
    execute_instruction(state, IR3Instruction('mov-immed', (register,), (IR3Source(7),), fields={'SRC_TYPE': mesa.TYPE_U32,
      'DST_TYPE': mesa.TYPE_U32}))
  with pytest.raises(ValueError):
    execute_instruction(state, IR3Instruction('mov-gpr', (IR3Register('r', 0, 0),), (IR3Source(register),), fields={'SRC_TYPE': mesa.TYPE_U32,
      'DST_TYPE': mesa.TYPE_U32}))

@pytest.mark.parametrize('demotion', [False, True])
def test_half_constant_addressing_and_integer_demotion(demotion):
  fiber_count = 3
  constants = (0xabcd1234, 0xfedc5678, 0x13579bdf, 0x2468ace0)
  state = make_batch(fiber_count, RegisterLayout(64, constant_demotion=demotion), constants=constants)
  expected = (0x1234, 0x5678, 0x9bdf, 0xace0) if demotion else (0x1234, 0xabcd, 0x5678, 0xfedc)

  for component in range(4):
    dst = IR3Register('hr', 0, component)
    source = IR3Register('hc', 0, component)
    execute_instruction(state, IR3Instruction('mov-const', (dst,), (IR3Source(source),), fields={'SRC_TYPE': mesa.TYPE_U16,
      'DST_TYPE': mesa.TYPE_U16}))
    assert [state.read_register(dst, fiber) for fiber in range(fiber_count)] == [expected[component]] * fiber_count

@pytest.mark.parametrize('mergedregs', [False, True])
@pytest.mark.parametrize('demotion', [False, True])
def test_half_constant_float_demotion_rounds_before_alu(mergedregs, demotion):
  # hc0.y: packed high half of c0.x, or f32 c0.y rounded to f16 before multiplication.
  state = make_batch(1, RegisterLayout(64, mergedregs=mergedregs, constant_demotion=demotion),
                     constants=(f16_bits(2.0) << 16, f32_bits(1.0 + 2**-11)))
  dst, src = IR3Register('r', 0, 0), IR3Register('hr', 1, 0)
  state.write_register(src, 0, f16_bits(1.5))
  execute_instruction(state, IR3Instruction('mul.f', (dst,), (IR3Source(IR3Register('hc', 0, 1)), IR3Source(src))))
  assert state.read_register(dst, 0) == f32_bits(1.5 if demotion else 3.0)

def test_predicated_memory_checks_and_execution_use_same_mask():
  memory = (ctypes.c_uint32 * 2)(11, 22)
  checked = []
  state = make_batch(2, RegisterLayout(64), check_range=lambda address, size: checked.append((address, size)))
  address, dst, predicate = IR3Register('r', 0, 0), IR3Register('r', 1, 0), IR3Register('p', 0, 0)
  for fiber in range(2):
    pointer = ctypes.addressof(memory) + 4 * fiber
    state.write_register(address, fiber, pointer & 0xffffffff)
    state.write_register(IR3Register('r', 0, 1), fiber, pointer >> 32)
    state.write_register(dst, fiber, 99)
    state.write_register(predicate, fiber, fiber == 0)
  execute_instruction(state, IR3Instruction('predt', (), ()))
  execute_instruction(state, IR3Instruction('ldg', (dst,), (IR3Source(address),), fields={'TYPE': mesa.TYPE_U32, 'OFF': 0, 'SIZE': 1}))
  assert checked == [(ctypes.addressof(memory), 4)]
  assert [state.read_register(dst, fiber) for fiber in range(2)] == [11, 99]

@pytest.mark.parametrize('mergedregs', [False, True])
def test_captured_compare_then_float_conversion(mergedregs):
  # Tensor([0, 1, 2, 3], dtype=int32).eq(1).cast(float32), compiled by Mesa.
  # (sy)(rpt3)cmps.s.eq hr1.x, (r)r0.z, 1; (rpt3)cov.u16f32 r1.z, (r)hr1.x
  instructions = decode_ir3(bytes.fromhex('02000120044bb45204000000064b0820'))
  state = make_batch(3, RegisterLayout(64, mergedregs=mergedregs))
  inputs = ((0, 1, 2, 3), (1, -1, 1, 0), (1, 1, 1, 1))
  for fiber, values in enumerate(inputs):
    for component, value in enumerate(values):
      state.write_register(IR3Register('r', (component + 2) // 4, (component + 2) % 4), fiber, value)
      state.write_register(IR3Register('r', (component + 6) // 4, (component + 6) % 4), fiber, f32_bits(9.0))
  state.waves[0].active_bits = 0b11
  for instruction in instructions: execute_instruction(state, instruction)
  for fiber, values in enumerate(inputs):
    output = [state.read_register(IR3Register('r', (component + 6) // 4, (component + 6) % 4), fiber) for component in range(4)]
    expected = [f32_bits(float(value == 1)) for value in values] if fiber < 2 else [f32_bits(9.0)] * 4
    assert output == expected

@pytest.mark.parametrize('mergedregs', [False, True])
def test_execute_captured_f16_to_f32_classes_and_inactive(mergedregs):
  # Captured from TestDTypeALU.test_float16_unary: (sy)cov.f16f32 r0.w, hr1.x.
  instruction, = decode_ir3(bytes.fromhex('0400000003400030'))
  source, destination = IR3Register('hr', 1, 0), IR3Register('r', 0, 3)
  values = (0x0000, 0x8000, 0x0001, 0x8001, 0x0400, 0x7bff, 0x7c00, 0xfc00, 0x7e01)
  state = make_batch(len(values) + 1, RegisterLayout(64, mergedregs=mergedregs))
  for fiber, value in enumerate(values):
    state.write_register(source, fiber, value)
    state.write_register(destination, fiber, 0x12345678)
  state.write_register(source, len(values), 0x3c00)
  state.write_register(destination, len(values), 0xabcdef01)
  state.waves[0].active_bits = (1 << len(values)) - 1

  execute_instruction(state, instruction)

  for fiber, value in enumerate(values):
    result = state.read_register(destination, fiber)
    if value & 0x7c00 == 0x7c00 and value & 0x03ff:
      # The conversion must produce a NaN; its payload is not specified here.
      assert result & 0x7f800000 == 0x7f800000 and result & 0x007fffff
    else:
      assert result == f16_to_f32_bits(value)
  assert state.read_register(destination, len(values)) == 0xabcdef01

@pytest.mark.parametrize('mergedregs', [False, True])
@pytest.mark.parametrize('constant_demotion, source, constant, expected', [
  (False, IR3Register('hc', 0, 1), 0x7bff0000, f16_to_f32_bits(0x7bff)),
  (True, IR3Register('hc', 0, 0), f32_bits(-2.0), f32_bits(-2.0)),
])
def test_execute_f16_to_f32_half_constant_sources(mergedregs, constant_demotion, source, constant, expected):
  destination = IR3Register('r', 0, 0)
  state = make_batch(2, RegisterLayout(64, mergedregs=mergedregs, constant_demotion=constant_demotion), constants=(constant,))
  state.write_register(destination, 0, 0x12345678)
  state.write_register(destination, 1, 0xabcdef01)
  state.waves[0].active_bits = 0b1

  execute_instruction(state, IR3Instruction('mov-gpr', (destination,), (IR3Source(source),), fields={'SRC_TYPE': mesa.TYPE_F16,
    'DST_TYPE': mesa.TYPE_F32}))

  assert state.read_register(destination, 0) == expected
  assert state.read_register(destination, 1) == 0xabcdef01

@pytest.mark.parametrize('mergedregs', [False, True])
def test_execute_f16_to_f32_immediate_source(mergedregs):
  # Constructed from the captured register form by selecting the Cat1 f16 immediate form.
  instruction, = decode_ir3(bytes.fromhex('003e000003404030'))
  destination = IR3Register('r', 0, 3)
  state = make_batch(2, RegisterLayout(64, mergedregs=mergedregs))
  state.write_register(destination, 0, 0x12345678)
  state.write_register(destination, 1, 0xabcdef01)
  state.waves[0].active_bits = 0b1

  execute_instruction(state, instruction)

  assert state.read_register(destination, 0) == f16_to_f32_bits(0x3e00)
  assert state.read_register(destination, 1) == 0xabcdef01

@pytest.mark.parametrize('mergedregs', [False, True])
def test_execute_f16_to_f32_swz_alias_reads_before_write(mergedregs):
  instruction, = decode_ir3(bytes.fromhex('3c041e0002400024'))
  first, second = IR3Register('r', 0, 2), IR3Register('r', 7, 2)
  first_source, second_source = IR3Register('hr', 15, 0), IR3Register('hr', 1, 0)
  values = ((0x8000, 0x7c00), (0x0001, 0x7bff), (0x0000, 0x0400))
  state = make_batch(len(values), RegisterLayout(64, mergedregs=mergedregs))
  first_location, second_location = state.layout.location(first), state.layout.location(second_source)
  third_location, fourth_location = state.layout.location(second), state.layout.location(first_source)
  assert (first_location[:2] == second_location[:2]) == mergedregs
  assert (third_location[:2] == fourth_location[:2]) == mergedregs
  for fiber, (first_value, second_value) in enumerate(values):
    state.write_register(first, fiber, 0x12345678)
    state.write_register(second, fiber, 0xabcdef01)
    state.write_register(first_source, fiber, first_value)
    state.write_register(second_source, fiber, second_value)
  before = [(state.read_register(first, fiber), state.read_register(second, fiber)) for fiber in range(len(values))]
  state.waves[0].active_bits = 0b11

  execute_instruction(state, instruction)

  for fiber, (first_value, second_value) in enumerate(values):
    if fiber < 2:
      assert state.read_register(first, fiber) == f16_to_f32_bits(first_value)
      assert state.read_register(second, fiber) == f16_to_f32_bits(second_value)
    else:
      assert (state.read_register(first, fiber), state.read_register(second, fiber)) == before[fiber]

@pytest.mark.parametrize('mergedregs', [False, True])
def test_execute_captured_f32_to_f16_rtz_classes_and_inactive(mergedregs):
  # Captured from TestDTypeALU.test_float16_unary: (ss)cov.f32f16 hr1.z, r0.w.
  instruction, = decode_ir3(bytes.fromhex('0300000006100420'))
  source, destination = IR3Register('r', 0, 3), IR3Register('hr', 1, 2)
  values = (
    f32_bits(0.0), f32_bits(-0.0), f32_bits(2**-25), f32_bits(-(2**-25)),
    f32_bits(2**-24), f32_bits(-(2**-24)),
    f32_bits(1.0 + 3 * 2**-11), f32_bits(-(1.0 + 3 * 2**-11)),
    f32_bits(65504.0), f32_bits(-65504.0), f32_bits(65520.0), f32_bits(-65520.0),
    f32_bits(65536.0), f32_bits(-65536.0),
    f32_bits(float('inf')), f32_bits(-float('inf')), 0x7fc12345, 0xffc12345,
  )
  state = make_batch(len(values) + 1, RegisterLayout(64, mergedregs=mergedregs))
  source_location, destination_location = state.layout.location(source), state.layout.location(destination)
  assert (source_location[:2] == destination_location[:2]) == mergedregs
  for fiber, value in enumerate(values):
    state.write_register(destination, fiber, 0x3555)
    state.write_register(source, fiber, value)
  state.write_register(destination, len(values), 0x3555)
  state.write_register(source, len(values), f32_bits(3.0))
  inactive = state.read_register(destination, len(values))
  state.waves[0].active_bits = (1 << len(values)) - 1

  execute_instruction(state, instruction)

  for fiber, value in enumerate(values):
    result = state.read_register(destination, fiber)
    if value & 0x7f800000 == 0x7f800000 and value & 0x007fffff:
      # The conversion must produce a NaN; its payload is not specified here.
      assert result & 0x7c00 == 0x7c00 and result & 0x03ff
    else:
      assert result == f32_to_f16_rtz_bits(value)
  assert state.read_register(destination, len(values)) == inactive

@pytest.mark.parametrize('mergedregs', [False, True])
def test_execute_f32_to_f16_round_even_classes_and_inactive(mergedregs):
  source, destination = IR3Register('r', 0, 3), IR3Register('hr', 1, 2)
  instruction = IR3Instruction('mov-gpr', (destination,), (IR3Source(source),), fields={'ROUND': mesa.ROUND_EVEN, 'SRC_TYPE': mesa.TYPE_F32,
    'DST_TYPE': mesa.TYPE_F16})
  values = (
    (f32_bits(0.0), 0x0000), (f32_bits(-0.0), 0x8000),
    (f32_bits(2**-25), 0x0000), (f32_bits(-(2**-25)), 0x8000),
    (f32_bits(3 * 2**-25), 0x0002), (f32_bits(-(3 * 2**-25)), 0x8002),
    (f32_bits(1.0 + 2**-11), 0x3c00), (f32_bits(1.0 + 3 * 2**-11), 0x3c02),
    (f32_bits(1.5), 0x3e00), (f32_bits(65504.0), 0x7bff),
    (f32_bits(65520.0), 0x7c00), (f32_bits(-65520.0), 0xfc00),
    (f32_bits(float('inf')), 0x7c00), (f32_bits(-float('inf')), 0xfc00),
    (0x7fc12345, None), (0xffc12345, None),
  )
  state = make_batch(len(values) + 1, RegisterLayout(64, mergedregs=mergedregs))
  source_location, destination_location = state.layout.location(source), state.layout.location(destination)
  assert (source_location[:2] == destination_location[:2]) == mergedregs
  for fiber, (value, _) in enumerate(values):
    state.write_register(destination, fiber, 0x3555)
    state.write_register(source, fiber, value)
  state.write_register(destination, len(values), 0x3555)
  state.write_register(source, len(values), f32_bits(3.0))
  inactive = state.read_register(destination, len(values))
  state.waves[0].active_bits = (1 << len(values)) - 1

  execute_instruction(state, instruction)

  for fiber, (_, expected) in enumerate(values):
    result = state.read_register(destination, fiber)
    if expected is None:
      assert result & 0x7c00 == 0x7c00 and result & 0x03ff
    else:
      assert result == expected
  assert state.read_register(destination, len(values)) == inactive

@pytest.mark.parametrize('mergedregs', [False, True])
def test_execute_f32_to_f16_round_even_swz_alias(mergedregs):
  word = int.from_bytes(bytes.fromhex('0f011e0002000424'), 'little') | (mesa.ROUND_EVEN << 55)
  instruction, = decode_ir3(word.to_bytes(8, 'little'))
  first, second = IR3Register('hr', 0, 2), IR3Register('hr', 7, 2)
  first_source, second_source = IR3Register('r', 3, 3), IR3Register('r', 0, 1)
  values = ((f32_bits(1.0 + 2**-11), f32_bits(65520.0)), (f32_bits(-0.0), f32_bits(3 * 2**-25)),
            (f32_bits(1.5), f32_bits(float('inf'))))
  state = make_batch(len(values), RegisterLayout(64, mergedregs=mergedregs))
  for fiber, (first_value, second_value) in enumerate(values):
    state.write_register(first, fiber, 0x3555)
    state.write_register(second, fiber, 0x4666)
    state.write_register(first_source, fiber, first_value)
    state.write_register(second_source, fiber, second_value)
  inactive = (state.read_register(first, 2), state.read_register(second, 2))
  state.waves[0].active_bits = 0b11

  execute_instruction(state, instruction)

  expected = ((0x3c00, 0x7c00), (0x8000, 0x0002))
  for fiber, result in enumerate(expected):
    assert state.read_register(first, fiber) == result[0]
    assert state.read_register(second, fiber) == result[1]
  assert (state.read_register(first, 2), state.read_register(second, 2)) == inactive

@pytest.mark.parametrize('mergedregs', [False, True])
def test_execute_f32_to_f16_immediate_source(mergedregs):
  # Constructed from the captured register form by selecting the Cat1 f32 immediate form.
  instruction, = decode_ir3(bytes.fromhex('00f07fc706104420'))
  destination = IR3Register('hr', 1, 2)
  state = make_batch(2, RegisterLayout(64, mergedregs=mergedregs))
  state.write_register(destination, 0, 0x3555)
  state.write_register(destination, 1, 0x4666)
  state.waves[0].active_bits = 0b1

  execute_instruction(state, instruction)

  assert state.read_register(destination, 0) == f32_to_f16_rtz_bits(f32_bits(-65520.0))
  assert state.read_register(destination, 1) == 0x4666

@pytest.mark.parametrize('mergedregs', [False, True])
def test_execute_f32_to_f16_constant_source(mergedregs):
  source, destination = IR3Register('c', 0, 0), IR3Register('hr', 0, 0)
  state = make_batch(2, RegisterLayout(64, mergedregs=mergedregs), constants=(f32_bits(65520.0),))
  state.write_register(destination, 0, 0x3555)
  state.write_register(destination, 1, 0x4666)
  state.waves[0].active_bits = 0b1

  execute_instruction(state, IR3Instruction('mov-gpr', (destination,), (IR3Source(source),), fields={'SRC_TYPE': mesa.TYPE_F32,
    'DST_TYPE': mesa.TYPE_F16}))

  assert state.read_register(destination, 0) == f32_to_f16_rtz_bits(f32_bits(65520.0))
  assert state.read_register(destination, 1) == 0x4666

@pytest.mark.parametrize('mergedregs', [False, True])
def test_execute_f32_to_f16_swz_alias_reads_before_write(mergedregs):
  instruction, = decode_ir3(bytes.fromhex('0f011e0002000424'))
  first, second = IR3Register('hr', 0, 2), IR3Register('hr', 7, 2)
  first_source, second_source = IR3Register('r', 3, 3), IR3Register('r', 0, 1)
  values = ((f32_bits(-65520.0), f32_bits(1.0 + 3 * 2**-11)),
            (f32_bits(65536.0), f32_bits(-0.0)), (f32_bits(65504.0), f32_bits(2**-25)))
  state = make_batch(len(values), RegisterLayout(64, mergedregs=mergedregs))
  first_location, second_location = state.layout.location(first), state.layout.location(second_source)
  third_location, fourth_location = state.layout.location(second), state.layout.location(first_source)
  assert (first_location[:2] == second_location[:2]) == mergedregs
  assert (third_location[:2] == fourth_location[:2]) == mergedregs
  for fiber, (first_value, second_value) in enumerate(values):
    state.write_register(first, fiber, 0x3555)
    state.write_register(second, fiber, 0x4666)
    state.write_register(first_source, fiber, first_value)
    state.write_register(second_source, fiber, second_value)
  before = [(state.read_register(first, fiber), state.read_register(second, fiber)) for fiber in range(len(values))]
  state.waves[0].active_bits = 0b11

  execute_instruction(state, instruction)

  for fiber, (first_value, second_value) in enumerate(values):
    if fiber < 2:
      assert state.read_register(first, fiber) == f32_to_f16_rtz_bits(first_value)
      assert state.read_register(second, fiber) == f32_to_f16_rtz_bits(second_value)
    else:
      assert (state.read_register(first, fiber), state.read_register(second, fiber)) == before[fiber]

@pytest.mark.parametrize('mergedregs', [False, True])
def test_execute_captured_s16_to_f32_extremes_and_inactive(mergedregs):
  # Captured from TestDTypeALU.test_int16: cov.s16f32 r2.x, hr3.z.
  instruction, = decode_ir3(bytes.fromhex('0e00000008401030'))
  source, destination = IR3Register('hr', 3, 2), IR3Register('r', 2, 0)
  values = (0, 1, -1, 32767, -32768, 12345, -23456)
  state = make_batch(len(values) + 1, RegisterLayout(64, mergedregs=mergedregs))
  for fiber, value in enumerate(values):
    state.write_register(source, fiber, value & 0xffff)
    state.write_register(destination, fiber, 0x12345678)
  state.write_register(source, len(values), 0x7fff)
  state.write_register(destination, len(values), 0xabcdef01)
  inactive = state.read_register(destination, len(values))
  state.waves[0].active_bits = (1 << len(values)) - 1

  execute_instruction(state, instruction)

  assert [state.read_register(destination, fiber) for fiber in range(len(values))] == [s16_to_f32_bits(value & 0xffff) for value in values]
  assert state.read_register(destination, len(values)) == inactive

@pytest.mark.parametrize('mergedregs', [False, True])
def test_execute_s16_to_f32_conversion_all_signed16_values(mergedregs):
  source, destination = IR3Register('hr', 4, 0), IR3Register('r', 0, 0)
  instruction = IR3Instruction('mov-gpr', (destination,), (IR3Source(source),), fields={'FULL': False, 'DST_HALF': False,
    'SRC_TYPE': mesa.TYPE_S16, 'DST_TYPE': mesa.TYPE_F32})
  state = make_batch(128, RegisterLayout(128, mergedregs=mergedregs))
  for start in range(-32768, 32768, 128):
    values = range(start, start + 128)
    for fiber, value in enumerate(values): state.write_register(source, fiber, value & 0xffff)
    execute_instruction(state, instruction)
    assert [state.read_register(destination, fiber) for fiber in range(128)] == [s16_to_f32_bits(value & 0xffff) for value in values]

@pytest.mark.parametrize('mergedregs', [False, True])
def test_execute_s16_to_f32_immediate_source(mergedregs):
  word = int.from_bytes(bytes.fromhex('0300000104405420'), 'little')
  word = (word & ~((0x7 << 50) | 0xffffffff)) | (4 << 50) | 0x8001
  instruction, = decode_ir3(word.to_bytes(8, 'little'))
  destination = IR3Register('r', 1, 0)
  state = make_batch(2, RegisterLayout(64, mergedregs=mergedregs))
  state.write_register(destination, 0, 0x12345678)
  state.write_register(destination, 1, 0xabcdef01)
  state.waves[0].active_bits = 0b1

  execute_instruction(state, instruction)

  assert state.read_register(destination, 0) == s16_to_f32_bits(0x8001)
  assert state.read_register(destination, 1) == 0xabcdef01

@pytest.mark.parametrize('mergedregs', [False, True])
@pytest.mark.parametrize('constant_demotion', [False, True])
def test_execute_s16_to_f32_half_constant_source(mergedregs, constant_demotion):
  source, destination = IR3Register('hc', 0, 1), IR3Register('r', 2, 0)
  state = make_batch(2, RegisterLayout(64, mergedregs=mergedregs, constant_demotion=constant_demotion),
                     constants=(0, 0x8001) if constant_demotion else (0x80010000,))
  state.write_register(destination, 0, 0x12345678)
  state.write_register(destination, 1, 0xabcdef01)
  state.waves[0].active_bits = 0b1

  execute_instruction(state, IR3Instruction('mov-gpr', (destination,), (IR3Source(source),), fields={'SRC_TYPE': mesa.TYPE_S16,
    'DST_TYPE': mesa.TYPE_F32}))

  assert state.read_register(destination, 0) == s16_to_f32_bits(0x8001)
  assert state.read_register(destination, 1) == 0xabcdef01

@pytest.mark.parametrize('mergedregs', [False, True])
def test_execute_s16_to_f32_swz_alias_reads_before_write(mergedregs):
  instruction, = decode_ir3(bytes.fromhex('3c041e0002401024'))
  first, second = IR3Register('r', 0, 2), IR3Register('r', 7, 2)
  first_source, second_source = IR3Register('hr', 15, 0), IR3Register('hr', 1, 0)
  values = ((-32768, 32767), (-1, 12345), (0, -23456))
  state = make_batch(len(values), RegisterLayout(64, mergedregs=mergedregs))
  first_location, second_location = state.layout.location(first), state.layout.location(second_source)
  third_location, fourth_location = state.layout.location(second), state.layout.location(first_source)
  assert (first_location[:2] == second_location[:2]) == mergedregs
  assert (third_location[:2] == fourth_location[:2]) == mergedregs
  for fiber, (first_value, second_value) in enumerate(values):
    state.write_register(first, fiber, 0x12345678)
    state.write_register(second, fiber, 0xabcdef01)
    state.write_register(first_source, fiber, first_value & 0xffff)
    state.write_register(second_source, fiber, second_value & 0xffff)
  before = [(state.read_register(first, fiber), state.read_register(second, fiber)) for fiber in range(len(values))]
  state.waves[0].active_bits = 0b11

  execute_instruction(state, instruction)

  for fiber, (first_value, second_value) in enumerate(values):
    if fiber < 2:
      assert state.read_register(first, fiber) == s16_to_f32_bits(first_value & 0xffff)
      assert state.read_register(second, fiber) == s16_to_f32_bits(second_value & 0xffff)
    else:
      assert (state.read_register(first, fiber), state.read_register(second, fiber)) == before[fiber]

@pytest.mark.parametrize('mergedregs', [False, True])
def test_u16_to_f16_conversion_truncates_and_preserves_inactive(mergedregs):
  # Cat1 ROUND_ZERO is the numeric u16->f16 conversion used by Mesa's NIR.
  # 2051 rounds to 2052 natively, then truncates toward zero to 2050.
  state = make_batch(5, RegisterLayout(64, mergedregs=mergedregs))
  source, destination = IR3Register('hr', 4, 0), IR3Register('hr', 0, 0)
  for fiber, value in enumerate((2048, 2049, 2050, 2051, 99)):
    state.write_register(source, fiber, value)
    state.write_register(destination, fiber, 0x2222 if fiber == 4 else 0x1111)
  state.waves[0].active_bits = 0b1111

  execute_instruction(state, IR3Instruction('mov-gpr', (destination,), (IR3Source(source),), fields={'FULL': False, 'DST_HALF': True,
    'SRC_TYPE': mesa.TYPE_U16, 'DST_TYPE': mesa.TYPE_F16}))

  assert [state.read_register(destination, fiber) for fiber in range(5)] == [0x6800, 0x6800, 0x6801, 0x6801, 0x2222]

@pytest.mark.parametrize('mergedregs', [False, True])
def test_execute_u16_to_f16_round_even_classes_and_inactive(mergedregs):
  source, destination = IR3Register('hr', 4, 0), IR3Register('hr', 0, 0)
  instruction = IR3Instruction('mov-gpr', (destination,), (IR3Source(source),), fields={'ROUND': mesa.ROUND_EVEN, 'SRC_TYPE': mesa.TYPE_U16,
    'DST_TYPE': mesa.TYPE_F16})
  values = ((0, 0x0000), (1, 0x3c00), (2048, 0x6800), (2049, 0x6800), (2050, 0x6801),
            (2051, 0x6802), (65504, 0x7bff), (65519, 0x7bff), (65520, 0x7c00), (65535, 0x7c00))
  state = make_batch(len(values) + 1, RegisterLayout(64, mergedregs=mergedregs))
  for fiber, (value, _) in enumerate(values):
    state.write_register(source, fiber, value)
    state.write_register(destination, fiber, 0x2222)
  state.write_register(source, len(values), 99)
  state.write_register(destination, len(values), 0x3333)
  inactive = state.read_register(destination, len(values))
  state.waves[0].active_bits = (1 << len(values)) - 1

  execute_instruction(state, instruction)

  for fiber, (_, expected) in enumerate(values): assert state.read_register(destination, fiber) == expected
  assert state.read_register(destination, len(values)) == inactive

@pytest.mark.parametrize('mergedregs', [False, True])
def test_execute_u16_to_f16_round_even_swz_alias(mergedregs):
  first, second = IR3Register('hr', 0, 0), IR3Register('hr', 0, 1)
  instruction = IR3Instruction('swz', (first, second), (IR3Source(second), IR3Source(first)), fields={'ROUND': mesa.ROUND_EVEN,
    'SRC_TYPE': mesa.TYPE_U16, 'DST_TYPE': mesa.TYPE_F16})
  values = ((2049, 65520), (2051, 1), (65535, 2))
  state = make_batch(len(values), RegisterLayout(64, mergedregs=mergedregs))
  for fiber, (first_value, second_value) in enumerate(values):
    state.write_register(first, fiber, first_value)
    state.write_register(second, fiber, second_value)
  inactive = (state.read_register(first, 2), state.read_register(second, 2))
  state.waves[0].active_bits = 0b11

  execute_instruction(state, instruction)

  expected = ((0x7c00, 0x6800), (0x3c00, 0x6802))
  for fiber, result in enumerate(expected):
    assert state.read_register(first, fiber) == result[0]
    assert state.read_register(second, fiber) == result[1]
  assert (state.read_register(first, 2), state.read_register(second, 2)) == inactive

@pytest.mark.parametrize('src_type, dst_type, destination, source, rounding', [
  (mesa.TYPE_F32, mesa.TYPE_F16, IR3Register('hr', 0, 0), IR3Register('r', 1, 0), mesa.ROUND_POS_INF),
  (mesa.TYPE_U16, mesa.TYPE_F32, IR3Register('r', 0, 0), IR3Register('hr', 1, 0), mesa.ROUND_EVEN),
  (mesa.TYPE_F16, mesa.TYPE_F32, IR3Register('r', 0, 0), IR3Register('hr', 1, 0), True),
])
def test_execute_rejects_invalid_cat1_rounding(src_type, dst_type, destination, source, rounding):
  state = make_batch(1, RegisterLayout(64))
  instruction = IR3Instruction('mov-gpr', (destination,), (IR3Source(source),), fields={'ROUND': rounding, 'SRC_TYPE': src_type,
    'DST_TYPE': dst_type})
  with pytest.raises(NotImplementedError, match='rounding mode'):
    execute_instruction(state, instruction)

@pytest.mark.parametrize('mergedregs', [False, True])
def test_u16_to_f16_conversion_truncates_full_domain_in_batches(mergedregs):
  source, destination = IR3Register('hr', 4, 0), IR3Register('hr', 0, 0)
  instruction = IR3Instruction('mov-gpr', (destination,), (IR3Source(source),), fields={'FULL': False, 'DST_HALF': True,
    'SRC_TYPE': mesa.TYPE_U16, 'DST_TYPE': mesa.TYPE_F16})
  state = make_batch(128, RegisterLayout(128, mergedregs=mergedregs))
  for start in range(0, 1 << 16, 128):
    values = range(start, start + 128)
    for fiber, value in enumerate(values): state.write_register(source, fiber, value)

    execute_instruction(state, instruction)

    assert [state.read_register(destination, fiber) for fiber in range(128)] == [u16_to_f16_rtz_bits(value) for value in values]

@pytest.mark.parametrize('mergedregs', [False, True])
def test_u16_to_f16_swz_conversion_reuses_rtz(mergedregs):
  first, second = IR3Register('hr', 0, 0), IR3Register('hr', 0, 1)
  instruction = IR3Instruction('swz', (first, second), (IR3Source(second), IR3Source(first)), fields={'SRC_TYPE': mesa.TYPE_U16,
    'DST_TYPE': mesa.TYPE_F16})
  values = ((2051, 65535), (65503, 65504), (1, 2))
  state = make_batch(len(values), RegisterLayout(64, mergedregs=mergedregs))
  for fiber, (first_value, second_value) in enumerate(values):
    state.write_register(first, fiber, first_value)
    state.write_register(second, fiber, second_value)
  state.waves[0].active_bits = 0b11

  execute_instruction(state, instruction)

  for fiber, (first_value, second_value) in enumerate(values):
    expected = ((u16_to_f16_rtz_bits(second_value), u16_to_f16_rtz_bits(first_value))
                if fiber < 2 else (first_value, second_value))
    assert state.read_register(first, fiber) == expected[0]
    assert state.read_register(second, fiber) == expected[1]

@pytest.mark.parametrize('dst_type, destination_kind, expected, inactive', [
  (mesa.TYPE_S16, 'hr', [0x0000, 0x007f, 0xff80, 0xffff], 0x2222),
  (mesa.TYPE_S32, 'r', [0x00000000, 0x0000007f, 0xffffff80, 0xffffffff], 0x22222222),
])
@pytest.mark.parametrize('mergedregs', [False, True])
def test_u8_signed_conversion_masks_and_sign_extends(dst_type, destination_kind, expected, inactive, mergedregs):
  state = make_batch(5, RegisterLayout(64, mergedregs=mergedregs))
  source, destination = IR3Register('hr', 4, 0), IR3Register(destination_kind, 0, 0)
  for fiber, value in enumerate((0x00, 0x7f, 0x80, 0xff, 0x1ff)):
    state.write_register(source, fiber, value)
    state.write_register(destination, fiber, inactive if fiber == 4 else 0x1111)
  state.waves[0].active_bits = 0b1111

  execute_instruction(state, IR3Instruction('mov-gpr', (destination,), (IR3Source(source),), fields={'FULL': False,
    'DST_HALF': destination_kind == 'hr', 'SRC_TYPE': mesa.TYPE_U8, 'DST_TYPE': dst_type}))

  assert [state.read_register(destination, fiber) for fiber in range(5)] == expected + [inactive]

def test_execute_unsigned_compare():
  dst, left, right = IR3Register('r', 0, 0), IR3Register('r', 1, 0), IR3Register('c', 0, 0)
  instruction = IR3Instruction('cmps.u', (dst,), (IR3Source(left), IR3Source(right)), fields={'COND': 0})
  state = make_batch(2, RegisterLayout(64), constants=(5,))
  state.write_register(left, 0, 4)
  state.write_register(left, 1, 6)

  execute_instruction(state, instruction)

  assert state.read_register(dst, 0) == 1
  assert state.read_register(dst, 1) == 0

def test_execute_signed_compare_equal():
  dst, left = IR3Register('hr', 0, 0), IR3Register('r', 1, 0)
  instruction = IR3Instruction('cmps.s', (dst,), (IR3Source(left), IR3Source(-1)), fields={'COND': 4})
  state = make_batch(2, RegisterLayout(64))
  state.write_register(left, 0, 0xffffffff)
  state.write_register(left, 1, 1)

  execute_instruction(state, instruction)

  assert state.read_register(dst, 0) == 1
  assert state.read_register(dst, 1) == 0

def test_execute_compare_writes_predicate_register():
  dst, left = IR3Register('p', 0, 0), IR3Register('r', 1, 0)
  instruction = IR3Instruction('cmps.u', (dst,), (IR3Source(left), IR3Source(0)), fields={'COND': 5})
  state = make_batch(2, RegisterLayout(64))
  state.write_register(left, 0, 7)
  state.write_register(left, 1, 0)

  execute_instruction(state, instruction)

  assert [state.read_register(dst, fiber) for fiber in range(2)] == [1, 0]

@pytest.mark.parametrize('name', ['cmps.u', 'cmps.s'])
@pytest.mark.parametrize('half', [False, True])
@pytest.mark.parametrize('destination_kind', ['r', 'hr', 'p'])
@pytest.mark.parametrize('condition, compare', [('lt', operator.lt), ('le', operator.le), ('gt', operator.gt),
                                               ('ge', operator.ge), ('eq', operator.eq), ('ne', operator.ne)])
def test_comparison_source_precision_and_result_encoding(name, half, destination_kind, condition, compare):
  pairs = [(-1, 1), (1, 1), (2, 1)]
  state = make_batch(len(pairs), RegisterLayout(64))
  kind = 'hr' if half else 'r'
  dst, left, right = IR3Register(destination_kind, 0, 0), IR3Register(kind, 4, 0), IR3Register(kind, 8, 0)
  for fiber, (a, b) in enumerate(pairs):
    state.write_register(left, fiber, a)
    state.write_register(right, fiber, b)
  execute_instruction(state, IR3Instruction(name, (dst,), (IR3Source(left), IR3Source(right)), fields={'COND': {'lt': 0, 'le': 1, 'gt': 2,
    'ge': 3, 'eq': 4, 'ne': 5}[condition], 'FULL': not half, 'DST_HALF': destination_kind == 'hr'}))
  mask = 0xffff if half else 0xffffffff
  for fiber, (a, b) in enumerate(pairs):
    if name == 'cmps.u': a, b = a & mask, b & mask
    assert state.read_register(dst, fiber) == int(compare(a, b))

@pytest.mark.parametrize('half', [False, True])
@pytest.mark.parametrize('destination_kind', ['r', 'hr', 'p'])
@pytest.mark.parametrize('condition, compare', [('lt', operator.lt), ('le', operator.le), ('gt', operator.gt),
                                               ('ge', operator.ge), ('eq', operator.eq), ('ne', operator.ne)])
def test_float_compare_ordering_and_nan(half, destination_kind, condition, compare):
  pairs = [(-2.0, 1.0), (1.0, 1.0), (2.0, 1.0), (-0.0, 0.0),
           (float('nan'), 1.0), (1.0, float('nan')), (float('inf'), 1.0), (-float('inf'), 1.0)]
  state = make_batch(len(pairs), RegisterLayout(64, mergedregs=True))
  kind, bits = ('hr', f16_bits) if half else ('r', f32_bits)
  dst, left, right = IR3Register(destination_kind, 0, 0), IR3Register(kind, 4, 0), IR3Register(kind, 8, 0)
  for fiber, (a, b) in enumerate(pairs):
    state.write_register(left, fiber, bits(a))
    state.write_register(right, fiber, bits(b))
  execute_instruction(state, IR3Instruction('cmps.f', (dst,), (IR3Source(left), IR3Source(right)), fields={'COND': {'lt': 0, 'le': 1, 'gt': 2,
    'ge': 3, 'eq': 4, 'ne': 5}[condition], 'FULL': not half, 'DST_HALF': destination_kind == 'hr'}))
  assert [state.read_register(dst, fiber) for fiber in range(len(pairs))] == [int(compare(a, b)) for a, b in pairs]

def test_float_compare_modifiers_and_active_mask():
  state = make_batch(4, RegisterLayout(64, mergedregs=True))
  src, dst = IR3Register('hr', 4, 0), IR3Register('r', 0, 0)
  for fiber, value in enumerate((-2.0, 0.0, float('nan'), 3.0)):
    state.write_register(src, fiber, f16_bits(value))
    state.write_register(dst, fiber, 7)
  state.waves[0].active_bits = 0b111
  instruction = IR3Instruction('cmps.f', (dst,), (IR3Source(src, absolute=True, negate=True), IR3Source(0.0)), fields={'COND': 0})
  execute_instruction(state, instruction)
  assert [state.read_register(dst, fiber) for fiber in range(4)] == [1, 0, 0, 7]

@pytest.mark.parametrize('mergedregs', [False, True])
@pytest.mark.parametrize('destination_kind', ['r', 'hr'])
@pytest.mark.parametrize('name, operation', [('add.u', operator.add), ('sub.u', operator.sub), ('and.b', operator.and_),
                                          ('or.b', operator.or_), ('xor.b', operator.xor)])
def test_half_integer_alu_wraps_before_destination_conversion(mergedregs, destination_kind, name, operation):
  pairs = [(0xffff, 1), (0, 1), (0x8000, 0x8000)]
  state = make_batch(len(pairs), RegisterLayout(64, mergedregs=mergedregs))
  dst, left, right = IR3Register(destination_kind, 0, 0), IR3Register('hr', 4, 0), IR3Register('hr', 8, 0)
  for fiber, (a, b) in enumerate(pairs):
    state.write_register(left, fiber, a)
    state.write_register(right, fiber, b)
  execute_instruction(state, IR3Instruction(name, (dst,), (IR3Source(left), IR3Source(right)), fields={'FULL': False,
    'DST_HALF': destination_kind == 'hr'}))
  assert [state.read_register(dst, fiber) for fiber in range(len(pairs))] == [operation(a, b) & 0xffff for a, b in pairs]

@pytest.mark.parametrize('mergedregs', [False, True])
def test_half_multiply_keeps_full_product(mergedregs):
  state = make_batch(1, RegisterLayout(64, mergedregs=mergedregs))
  dst, source = IR3Register('r', 0, 0), IR3Register('hr', 4, 0)
  state.write_register(source, 0, 0xffff)
  execute_instruction(state, IR3Instruction('mull.u', (dst,), (IR3Source(source), IR3Source(source)), fields={'FULL': False, 'DST_HALF': False}))
  assert state.read_register(dst, 0) == 0xffff * 0xffff

@pytest.mark.parametrize('category, name, source_count', [(2, 'add.u', 2), (3, 'sel.b32', 3)])
@pytest.mark.parametrize('half, kind', [(False, 'hr'), (True, 'r')])
def test_alu_rejects_source_width_mismatch(category, name, source_count, half, kind):
  state = make_batch(1, RegisterLayout(64))
  sources = (IR3Source(IR3Register(kind, 4, 0)),) + (IR3Source(1),) * (source_count - 1)
  instruction = IR3Instruction(name, (IR3Register('r', 0, 0),), sources, fields={'FULL': not half})
  with pytest.raises(ValueError, match='encoded source width'): execute_instruction(state, instruction)

@pytest.mark.parametrize('category, name, sources, half_value, full_value', [
  (2, 'add.u', (IR3Source(0xffff), IR3Source(1)), 0, 0x10000),
  (3, 'sel.b32', (IR3Source(0xaaaa), IR3Source(0x10000), IR3Source(0xbbbb)), 0xbbbb, 0xaaaa),
])
@pytest.mark.parametrize('src_half', [None, False, True])
def test_alu_effective_source_width_for_immediate_only(category, name, sources, half_value, full_value, src_half):
  state = make_batch(1, RegisterLayout(64))
  destination = IR3Register('r', 0, 0)
  execute_instruction(state, IR3Instruction(name, (destination,), sources, fields={'FULL': not src_half}))
  assert state.read_register(destination, 0) == (half_value if src_half else full_value)

@pytest.mark.parametrize('category, name, source_count', [(2, 'add.u', 2), (3, 'sel.b32', 3)])
def test_alu_rejects_mixed_inferred_source_width(category, name, source_count):
  sources = (IR3Source(IR3Register('hr', 4, 0)), IR3Source(IR3Register('r', 8, 0))) + \
            (IR3Source(0),) * (source_count - 2)
  instruction = IR3Instruction(name, (IR3Register('r', 0, 0),), sources)
  with pytest.raises(NotImplementedError, match='mixed source precision'):
    execute_instruction(make_batch(1, RegisterLayout(64)), instruction)

@pytest.mark.parametrize('category, name, sources', [
  (2, 'add.u', (IR3Source(IR3Register('p', 0, 0)), IR3Source(IR3Register('hr', 4, 0)))),
  (3, 'sel.b32', (IR3Source(IR3Register('p', 0, 0)), IR3Source(IR3Register('hr', 4, 0)), IR3Source(0))),
])
def test_alu_rejects_unsupported_register_kind_during_execution(category, name, sources):
  instruction = IR3Instruction(name, (IR3Register('r', 0, 0),), sources)
  with pytest.raises(ValueError, match='encoded source width'):
    execute_instruction(make_batch(1, RegisterLayout(64)), instruction)

@pytest.mark.parametrize('name, category, error', [('not.b', 2, ValueError), ('mov-gpr', 1, NotImplementedError)])
@pytest.mark.parametrize('count', [0, 2])
def test_single_source_instruction_rejects_wrong_arity(name, category, error, count):
  instruction = IR3Instruction(name, (IR3Register('r', 0, 0),), (IR3Source(IR3Register('r', 4, 0)),) * count, fields={'SRC_TYPE': mesa.TYPE_U32,
    'DST_TYPE': mesa.TYPE_U32})
  with pytest.raises(error): execute_instruction(make_batch(1, RegisterLayout(64)), instruction)

def test_execute_half_unsigned_add():
  dst, left, right = IR3Register('hr', 0, 0), IR3Register('hr', 1, 0), IR3Register('hc', 0, 0)
  instruction = IR3Instruction('add.u', (dst,), (IR3Source(left), IR3Source(right)))
  state = make_batch(2, RegisterLayout(64), constants=(2,))
  state.write_register(left, 0, 0xffff)
  state.write_register(left, 1, 3)

  execute_instruction(state, instruction)

  assert state.read_register(dst, 0) == 1
  assert state.read_register(dst, 1) == 5

def test_execute_half_unsigned_subtract():
  dst, left = IR3Register('hr', 0, 0), IR3Register('hr', 1, 0)
  instruction = IR3Instruction('sub.u', (dst,), (IR3Source(left), IR3Source(1)))
  state = make_batch(2, RegisterLayout(64))
  state.write_register(left, 0, 0)
  state.write_register(left, 1, 5)

  execute_instruction(state, instruction)

  assert state.read_register(dst, 0) == 0xffff
  assert state.read_register(dst, 1) == 4

def test_execute_unsigned_low_half_multiply():
  dst, left, right = IR3Register('r', 0, 0), IR3Register('r', 1, 0), IR3Register('r', 2, 0)
  instruction = IR3Instruction('mull.u', (dst,), (IR3Source(left), IR3Source(right)))
  state = make_batch(1, RegisterLayout(64))
  state.write_register(left, 0, 0xffff0003)
  state.write_register(right, 0, 0xabcd0004)

  execute_instruction(state, instruction)

  assert state.read_register(dst, 0) == 12

def test_execute_shift_right_or():
  instruction, = decode_ir3(bytes.fromhex('04b00400050c0165'))
  state = make_batch(1, RegisterLayout(64))
  state.write_register(IR3Register('r', 0, 2), 0, 0x12345678)
  state.write_register(IR3Register('r', 1, 0), 0, 0x80000000)

  execute_instruction(state, instruction)

  assert state.read_register(IR3Register('r', 1, 1), 0) == 0x81234567

@pytest.mark.parametrize('source_kind', ('r', 'hr'))
@pytest.mark.parametrize('destination_kind', ('r', 'hr'))
def test_execute_shift_right_or_register_width(source_kind, destination_kind):
  dst = IR3Register(destination_kind, 0, 0)
  sources = tuple(IR3Register(source_kind, number, 0) for number in (1, 2, 3))
  instruction = IR3Instruction('shrg', (dst,), tuple((IR3Source(source) for source in sources)))
  amounts = (0, 15, 16, 31, 32, 33)
  state = make_batch(len(amounts), RegisterLayout(64))
  for fiber, amount in enumerate(amounts):
    for register, value in zip(sources, (amount, 0x80018000, 0x40000002), strict=True):
      state.write_register(register, fiber, value)

  execute_instruction(state, instruction)

  source_mask = 0xffff if source_kind == 'hr' else 0xffffffff
  width = 16 if destination_kind == 'hr' else 32
  destination_mask = (1 << width) - 1
  value, fill = 0x80018000 & source_mask, 0x40000002 & source_mask
  expected = [(((value & destination_mask) >> (amount % width)) | fill) & destination_mask for amount in amounts]
  assert [state.read_register(dst, fiber) for fiber in range(len(amounts))] == expected

def test_execute_multiply_add_shifted_mixed_16():
  dst = IR3Register('r', 0, 0)
  sources = (IR3Register('r', 1, 0), IR3Register('r', 2, 0), IR3Register('r', 3, 0))
  instruction = IR3Instruction('madsh.m16', (dst,), tuple((IR3Source(source) for source in sources)))
  inputs = ((3, 4 << 16, 5), (0xffff0003, 0x0004abcd, 5), (0xffffffff, 0xffffffff, 0xffffffff))
  state = make_batch(len(inputs), RegisterLayout(64))
  for fiber, values in enumerate(inputs):
    for register, value in zip(sources, values, strict=True): state.write_register(register, fiber, value)

  execute_instruction(state, instruction)

  assert [state.read_register(dst, fiber) for fiber in range(len(inputs))] == [(12 << 16) + 5, (12 << 16) + 5, 0xffff]

@pytest.mark.parametrize('name, kind', (('sel.b16', 'hr'), ('sel.b32', 'r')))
def test_execute_select_uses_nonzero_condition(name, kind):
  dst = IR3Register(kind, 0, 0)
  true_value, condition, false_value = (IR3Register(kind, number, 0) for number in range(1, 4))
  instruction = IR3Instruction(name, (dst,), tuple((IR3Source(register) for register in (true_value, condition, false_value))))
  inputs = ((11, 1, 22), (33, 0, 44), (55, 2, 66), (77, 0x8000, 88))
  state = make_batch(len(inputs), RegisterLayout(64))
  for fiber, values in enumerate(inputs):
    for register, value in zip((true_value, condition, false_value), values, strict=True):
      state.write_register(register, fiber, value)

  execute_instruction(state, instruction)

  assert [state.read_register(dst, fiber) for fiber in range(len(inputs))] == [11, 44, 55, 77]

def test_move_execution_uses_decoded_conversion_types():
  source, destination = IR3Register('r', 1, 0), IR3Register('r', 0, 0)
  instruction = IR3Instruction('mov-gpr', (destination,), (IR3Source(source),), fields={'SRC_TYPE': mesa.TYPE_S32, 'DST_TYPE': mesa.TYPE_F32})
  state = make_batch(1, RegisterLayout(64))
  state.write_register(source, 0, 0xfffffffd)
  execute_instruction(state, instruction)
  assert state.read_register(destination, 0) == f32_bits(-3.0)

def test_execute_u32_immediate_move():
  instruction, = decode_ir3(bytes.fromhex('0000803f04c04c20'))
  state = make_batch(2, RegisterLayout(64))

  execute_instruction(state, instruction)

  assert state.read_register(IR3Register('r', 1, 0), 0) == 0x3f800000
  assert state.read_register(IR3Register('r', 1, 0), 1) == 0x3f800000

def test_execute_u16_register_move():
  destination, source = IR3Register('hr', 0, 2), IR3Register('hr', 1, 1)
  instruction = IR3Instruction('mov-gpr', (destination,), (IR3Source(source),), fields={'SRC_TYPE': mesa.TYPE_U16, 'DST_TYPE': mesa.TYPE_U16})
  state = make_batch(3, RegisterLayout(64))
  for fiber, value in enumerate((0, 0x8000, 0xffff)): state.write_register(source, fiber, value)

  execute_instruction(state, instruction)

  assert [state.read_register(destination, fiber) for fiber in range(3)] == [0, 0x8000, 0xffff]

@pytest.mark.parametrize('mergedregs', [False, True])
def test_execute_u8_to_u8_immediate_move_masks_inactive(mergedregs):
  instruction, = decode_ir3(bytes.fromhex('0000000004805920'))
  destination = IR3Register('hr', 1, 0)
  state = make_batch(3, RegisterLayout(64, mergedregs=mergedregs))
  for fiber in range(3): state.write_register(destination, fiber, 0x1200 + fiber)
  state.waves[0].active_bits = 0b101

  execute_instruction(state, instruction)

  assert [state.read_register(destination, fiber) for fiber in range(3)] == [0, 0x1201, 0]

@pytest.mark.parametrize('mergedregs', [False, True])
def test_execute_u8_to_u8_register_move_copies_half_slot_storage(mergedregs):
  source, destination = IR3Register('hr', 2, 1), IR3Register('hr', 1, 0)
  instruction = IR3Instruction('mov-gpr', (destination,), (IR3Source(source),), fields={'SRC_TYPE': mesa.TYPE_U8, 'DST_TYPE': mesa.TYPE_U8})
  state = make_batch(3, RegisterLayout(64, mergedregs=mergedregs))
  for fiber, value in enumerate((0x1234, 0xabcd, 0xff00)):
    state.write_register(source, fiber, value)

  execute_instruction(state, instruction)

  assert [state.read_register(destination, fiber) for fiber in range(3)] == [0x1234, 0xabcd, 0xff00]

@pytest.mark.parametrize('mergedregs', [False, True])
def test_execute_u8_to_u8_constant_move_copies_half_slot_storage(mergedregs):
  instruction, = decode_ir3(bytes.fromhex('0100000000803920'))
  destination = IR3Register('hr', 0, 0)
  state = make_batch(2, RegisterLayout(64, mergedregs=mergedregs), constants=(0xabcd1234,))

  execute_instruction(state, instruction)

  assert [state.read_register(destination, fiber) for fiber in range(2)] == [0xabcd, 0xabcd]

@pytest.mark.parametrize('mergedregs', [False, True])
def test_execute_decoded_u8_swz_alias_reads_before_write(mergedregs):
  instruction, = decode_ir3(bytes.fromhex('1e021e0002801924'))
  first, second = IR3Register('hr', 0, 2), IR3Register('hr', 7, 2)
  state = make_batch(3, RegisterLayout(64, mergedregs=mergedregs))
  old_values = []
  for fiber, values in enumerate(((0x1234, 0xabcd), (0x2345, 0xbcde), (0x3456, 0xcdef))):
    old_values.append(values)
    state.write_register(first, fiber, values[0])
    state.write_register(second, fiber, values[1])
  state.waves[0].active_bits = 0b101

  execute_instruction(state, instruction)

  for fiber, (first_value, second_value) in enumerate(old_values):
    expected = (second_value, first_value) if fiber != 1 else (first_value, second_value)
    assert state.read_register(first, fiber) == expected[0]
    assert state.read_register(second, fiber) == expected[1]

@pytest.mark.parametrize('mergedregs', [False, True])
def test_execute_s32_to_f32_rtz_register_overlap(mergedregs):
  instruction, = decode_ir3(bytes.fromhex('0000000000401420'))
  source = IR3Register('r', 0, 0)
  values = (0, 1, -1, 16777219, -16777219, 2147483647, -2147483647, -2147483648)
  state = make_batch(len(values) + 1, RegisterLayout(64, mergedregs=mergedregs))
  for fiber, value in enumerate(values): state.write_register(source, fiber, value)
  state.write_register(source, len(values), 0x12345678)
  state.waves[0].active_bits = (1 << len(values)) - 1

  execute_instruction(state, instruction)

  assert [state.read_register(source, fiber) for fiber in range(len(values))] == [s32_to_f32_rtz_bits(value) for value in values]
  assert state.read_register(source, len(values)) == 0x12345678

@pytest.mark.parametrize('mergedregs', [False, True])
@pytest.mark.parametrize('code, value', [
  ('0300000104405420', 16777219), ('fdfffffe04405420', -16777219),
])
def test_execute_s32_to_f32_rtz_immediate(mergedregs, code, value):
  instruction, = decode_ir3(bytes.fromhex(code))
  destination = IR3Register('r', 1, 0)
  state = make_batch(2, RegisterLayout(64, mergedregs=mergedregs))
  state.write_register(destination, 0, 0x12345678)
  state.write_register(destination, 1, 0x12345678)
  state.waves[0].active_bits = 0b1

  execute_instruction(state, instruction)

  assert state.read_register(destination, 0) == s32_to_f32_rtz_bits(value)
  assert state.read_register(destination, 1) == 0x12345678

@pytest.mark.parametrize('mergedregs', [False, True])
def test_execute_s32_to_f32_rtz_constant(mergedregs):
  instruction, = decode_ir3(bytes.fromhex('0000000000403420'))
  destination = IR3Register('r', 0, 0)
  state = make_batch(2, RegisterLayout(64, mergedregs=mergedregs), constants=(-16777219,))
  state.write_register(destination, 0, 0x12345678)
  state.write_register(destination, 1, 0x12345678)
  state.waves[0].active_bits = 0b1

  execute_instruction(state, instruction)

  assert state.read_register(destination, 0) == s32_to_f32_rtz_bits(-16777219)
  assert state.read_register(destination, 1) == 0x12345678

@pytest.mark.parametrize('mergedregs', [False, True])
def test_execute_s32_to_f32_rtz_swz_alias_reads_before_write(mergedregs):
  instruction, = decode_ir3(bytes.fromhex('1e021e0002401424'))
  first, second = IR3Register('r', 0, 2), IR3Register('r', 7, 2)
  values = ((16777219, -16777219), (2147483647, -2147483647), (0, -2147483648), (7, -9))
  state = make_batch(len(values), RegisterLayout(64, mergedregs=mergedregs))
  for fiber, (first_value, second_value) in enumerate(values):
    state.write_register(first, fiber, first_value)
    state.write_register(second, fiber, second_value)
  state.waves[0].active_bits = 0b111

  execute_instruction(state, instruction)

  for fiber, (first_value, second_value) in enumerate(values):
    expected = ((s32_to_f32_rtz_bits(second_value), s32_to_f32_rtz_bits(first_value))
                if fiber < 3 else (first_value & 0xffffffff, second_value & 0xffffffff))
    assert state.read_register(first, fiber) == expected[0]
    assert state.read_register(second, fiber) == expected[1]

def test_execute_u16_to_s32():
  instruction, = decode_ir3(bytes.fromhex('010000000a400920'))
  state = make_batch(2, RegisterLayout(64))
  source = IR3Register('hr', 0, 1)
  state.write_register(source, 0, 0x7fff)
  state.write_register(source, 1, 0xffff)

  execute_instruction(state, instruction)

  destination = IR3Register('r', 2, 2)
  assert state.read_register(destination, 0) == 0x7fff
  assert state.read_register(destination, 1) == 0xffff

@pytest.mark.parametrize('mergedregs', [False, True])
def test_execute_cat1_swz_swaps_and_preserves_inactive(mergedregs):
  instruction, = decode_ir3(bytes.fromhex('1e021e0002c00c24'))
  destinations = (IR3Register('r', 0, 2), IR3Register('r', 7, 2))
  sources = (IR3Register('r', 7, 2), IR3Register('r', 0, 2))
  assert instruction.dsts == destinations
  assert tuple(source.value for source in instruction.srcs) == sources
  state = make_batch(3, RegisterLayout(64, mergedregs=mergedregs))
  old_values = []
  for fiber in range(3):
    values = (0x10000000 + fiber, 0x20000000 + fiber)
    old_values.append(dict(zip(destinations, values, strict=True)))
    for register, value in old_values[-1].items(): state.write_register(register, fiber, value)
  state.waves[0].active_bits = 0b101

  execute_instruction(state, instruction)

  for fiber in range(3):
    expected = ([old_values[fiber][source] for source in sources] if fiber != 1 else
                [old_values[fiber][destination] for destination in destinations])
    assert [state.read_register(destination, fiber) for destination in destinations] == expected

@pytest.mark.parametrize('code, expected_dsts, expected_srcs', [
  ('0504030202c10c24',
   (IR3Register('r', 0, 2), IR3Register('r', 0, 3), IR3Register('r', 1, 0), IR3Register('r', 1, 1)),
   (IR3Register('r', 1, 1), IR3Register('r', 1, 0), IR3Register('r', 0, 3), IR3Register('r', 0, 2))),
  ('0204030205c20c24',
   (IR3Register('r', 1, 1), IR3Register('r', 1, 0), IR3Register('r', 0, 3), IR3Register('r', 0, 2)),
   (IR3Register('r', 0, 2), IR3Register('r', 0, 3), IR3Register('r', 1, 0), IR3Register('r', 1, 1))),
])
@pytest.mark.parametrize('mergedregs', [False, True])
def test_execute_cat1_gat_sct_cross_component(code, expected_dsts, expected_srcs, mergedregs):
  instruction, = decode_ir3(bytes.fromhex(code))
  assert instruction.dsts == expected_dsts
  assert tuple(source.value for source in instruction.srcs) == expected_srcs
  state = make_batch(3, RegisterLayout(64, mergedregs=mergedregs))
  all_registers = tuple(dict.fromkeys(expected_dsts + expected_srcs))
  old_values = []
  for fiber in range(3):
    values = {register: (fiber << 16) + index + 1 for index, register in enumerate(all_registers)}
    old_values.append(values)
    for register, value in values.items(): state.write_register(register, fiber, value)
  state.waves[0].active_bits = 0b101

  execute_instruction(state, instruction)

  for fiber in range(3):
    expected = ([old_values[fiber][source] for source in expected_srcs] if fiber != 1 else
                [old_values[fiber][destination] for destination in expected_dsts])
    assert [state.read_register(destination, fiber) for destination in expected_dsts] == expected

@pytest.mark.parametrize('mergedregs', [False, True])
def test_execute_cat1_swz_half_full_alias_snapshots_sources(mergedregs):
  instruction, = decode_ir3(bytes.fromhex('0001040000400824'))
  source0, source1 = IR3Register('hr', 0, 0), IR3Register('hr', 0, 1)
  destination0, destination1 = IR3Register('r', 0, 0), IR3Register('r', 1, 0)
  assert instruction.dsts == (destination0, destination1)
  assert tuple(source.value for source in instruction.srcs) == (source0, source1)
  state = make_batch(3, RegisterLayout(64, mergedregs=mergedregs))
  old_destination0 = []
  for fiber in range(3):
    low, high = 3 + fiber, 2049 + fiber
    state.write_register(source0, fiber, low)
    state.write_register(source1, fiber, high)
    if not mergedregs: state.write_register(destination0, fiber, 0x11111111)
    state.write_register(destination1, fiber, 0x22222222)
    old_destination0.append((high << 16) | low if mergedregs else 0x11111111)
  state.waves[0].active_bits = 0b101

  execute_instruction(state, instruction)

  for fiber in range(3):
    if fiber == 1:
      assert state.read_register(destination0, fiber) == old_destination0[fiber]
      assert state.read_register(destination1, fiber) == 0x22222222
    else:
      assert state.read_register(destination0, fiber) == f32_bits(float(3 + fiber))
      assert state.read_register(destination1, fiber) == f32_bits(float(2049 + fiber))

@pytest.mark.parametrize('mergedregs', [False, True])
def test_execute_cat1_swz_half_swap(mergedregs):
  first, second = IR3Register('hr', 0, 0), IR3Register('hr', 0, 1)
  instruction = IR3Instruction('swz', (first, second), (IR3Source(second), IR3Source(first)), fields={'SRC_TYPE': mesa.TYPE_U16,
    'DST_TYPE': mesa.TYPE_U16})
  state = make_batch(3, RegisterLayout(64, mergedregs=mergedregs))
  for fiber, values in enumerate(((1, 2), (3, 4), (5, 6))):
    state.write_register(first, fiber, values[0])
    state.write_register(second, fiber, values[1])
  state.waves[0].active_bits = 0b101

  execute_instruction(state, instruction)

  assert [state.read_register(first, fiber) for fiber in range(3)] == [2, 3, 6]
  assert [state.read_register(second, fiber) for fiber in range(3)] == [1, 4, 5]

@pytest.mark.parametrize('mergedregs', [False, True])
def test_execute_repeated_u16_to_f32(mergedregs):
  instruction, = decode_ir3(bytes.fromhex('4a00000027490820'))
  values = (0, 1, 255, 32768, 65535)
  state = make_batch(len(values), RegisterLayout(64, mergedregs=mergedregs))
  for fiber, value in enumerate(values):
    state.write_register(IR3Register('hr', 18, 2), fiber, value)
    state.write_register(IR3Register('hr', 18, 3), fiber, 65535 - value)

  execute_instruction(state, instruction)

  for fiber, value in enumerate(values):
    assert state.read_register(IR3Register('r', 9, 3), fiber) == f32_bits(float(value))
    assert state.read_register(IR3Register('r', 10, 0), fiber) == f32_bits(float(65535 - value))

@pytest.mark.parametrize('mergedregs', [False, True])
def test_execute_ss_u16_to_f32_from_mnist(mergedregs):
  instruction, = decode_ir3(bytes.fromhex('010000003f500820'))
  values = (0, 1, 32768, 65535)
  state = make_batch(len(values), RegisterLayout(64, mergedregs=mergedregs))
  source = IR3Register('hr', 0, 1)
  for fiber, value in enumerate(values): state.write_register(source, fiber, value)

  execute_instruction(state, instruction)

  destination = IR3Register('r', 15, 3)
  assert [state.read_register(destination, fiber) for fiber in range(len(values))] == [f32_bits(float(value)) for value in values]

def test_execute_f32_to_s32():
  instruction, = decode_ir3(bytes.fromhex('450000005e400520'))
  state = make_batch(2, RegisterLayout(64))
  source = IR3Register('r', 17, 1)
  state.write_register(source, 0, f32_bits(3.75))
  state.write_register(source, 1, f32_bits(-2.25))

  execute_instruction(state, instruction)

  destination = IR3Register('r', 23, 2)
  assert state.read_register(destination, 0) == 3
  assert state.read_register(destination, 1) == 0xfffffffe

@pytest.mark.parametrize('value, error', [(float('nan'), ValueError), (float('inf'), OverflowError), (-float('inf'), OverflowError)])
def test_f32_to_s32_rejects_nonfinite_before_writes_and_ignores_inactive(value, error):
  instruction, = decode_ir3(bytes.fromhex('450000005e400520'))
  state = make_batch(2, RegisterLayout(64))
  source, destination = IR3Register('r', 17, 1), IR3Register('r', 23, 2)
  for fiber, number in enumerate((3.75, value)):
    state.write_register(source, fiber, f32_bits(number))
    state.write_register(destination, fiber, 123)
  with pytest.raises(error): execute_instruction(state, instruction)
  assert [state.read_register(destination, fiber) for fiber in range(2)] == [123, 123]
  state.waves[0].active_bits = 1
  execute_instruction(state, instruction)
  assert [state.read_register(destination, fiber) for fiber in range(2)] == [3, 123]

def test_full_register_storage():
  state = make_batch(2, RegisterLayout(64))
  register = IR3Register('r', 2, 1)

  state.write_register(register, 0, 0x12345678)
  state.write_register(register, 1, 0xabcdef01)

  assert state.read_register(register, 0) == 0x12345678
  assert state.read_register(register, 1) == 0xabcdef01

def test_full_register_storage_rejects_invalid_coordinates():
  state = make_batch(2, RegisterLayout(64))

  with pytest.raises(ValueError):
    state.read_register(IR3Register('r', 2, 4), 0)
  with pytest.raises(ValueError):
    state.write_register(IR3Register('r', 2, 4), 0, 0)

  for fiber in (-1, state.fiber_count):
    with pytest.raises(ValueError):
      state.read_register(IR3Register('r', 2, 0), fiber)
    with pytest.raises(ValueError):
      state.write_register(IR3Register('r', 2, 0), fiber, 0)

@pytest.mark.parametrize('kind', ['c', 'hc', 'invalid'])
def test_register_storage_rejects_non_per_fiber_kinds(kind):
  state = make_batch(1, RegisterLayout(64))
  register = IR3Register(kind, 0, 0)

  with pytest.raises(ValueError): state.read_register(register, 0)
  with pytest.raises(ValueError): state.write_register(register, 0, 0)

@pytest.mark.parametrize('mergedregs', [False, True])
def test_register_storage_masks_values_and_normalizes_predicates(mergedregs):
  state = make_batch(1, RegisterLayout(64, mergedregs=mergedregs))
  full, half, predicate = IR3Register('r', 0, 0), IR3Register('hr', 1, 0), IR3Register('p', 0, 0)

  state.write_register(full, 0, -1)
  assert state.read_register(full, 0) == 0xffffffff
  state.write_register(full, 0, 0x100000001)
  assert state.read_register(full, 0) == 1
  state.write_register(half, 0, -1)
  assert state.read_register(half, 0) == 0xffff
  state.write_register(half, 0, 0x10001)
  assert state.read_register(half, 0) == 1
  for value, expected in ((0, 0), (-1, 1), (0x100000000, 1)):
    state.write_register(predicate, 0, value)
    assert state.read_register(predicate, 0) == expected

def test_execute_add():
  instruction, = decode_ir3(bytes.fromhex('0b0010000b001050'))
  state = make_batch(2, RegisterLayout(64))

  state.write_register(IR3Register('r', 2, 3), 0, f32_bits(2.0))
  state.write_register(IR3Register('r', 4, 0), 0, f32_bits(3.0))
  state.write_register(IR3Register('r', 2, 3), 1, f32_bits(7.0))
  state.write_register(IR3Register('r', 4, 0), 1, f32_bits(4.0))

  execute_instruction(state, instruction)

  assert state.read_register(IR3Register('r', 2, 3), 0) == f32_bits(5.0)
  assert state.read_register(IR3Register('r', 2, 3), 1) == f32_bits(11.0)

def test_execute_add_source_modifiers():
  dst = IR3Register('r', 0, 0)
  src0 = IR3Register('r', 1, 0)
  src1 = IR3Register('r', 2, 0)
  instruction = IR3Instruction(bitset='add.f', dsts=(dst,), srcs=(IR3Source(src0, absolute=True), IR3Source(src1, negate=True)))
  state = make_batch(1, RegisterLayout(64))

  state.write_register(src0, 0, f32_bits(-2.0))
  state.write_register(src1, 0, f32_bits(3.0))

  execute_instruction(state, instruction)

  assert state.read_register(dst, 0) == f32_bits(-1.0)

@pytest.mark.parametrize('mergedregs', [False, True])
@pytest.mark.parametrize('half', [False, True])
def test_execute_absneg_f_bit_modifiers_and_inactive_lane(mergedregs, half):
  kind, sign = ('hr', 0x8000) if half else ('r', 0x80000000)
  cases = (
    (0xc300 if half else 0xc0600000, False, False, 0xc300 if half else 0xc0600000),
    (0xc300 if half else 0xc0600000, True, False, 0x4300 if half else 0x40600000),
    (0xc300 if half else 0xc0600000, False, True, 0x4300 if half else 0x40600000),
    (0xc300 if half else 0xc0600000, True, True, 0xc300 if half else 0xc0600000),
    (sign, True, False, 0), (sign, False, True, 0), (sign, True, True, sign),
    (0x7e01 if half else 0x7fc12345, False, False, 0x7e01 if half else 0x7fc12345),
    (0x7e01 if half else 0x7fc12345, True, False, 0x7e01 if half else 0x7fc12345),
    (0x7e01 if half else 0x7fc12345, False, True, 0xfe01 if half else 0xffc12345),
    (0x7e01 if half else 0x7fc12345, True, True, 0xfe01 if half else 0xffc12345),
  )
  source, destination = IR3Register(kind, 1, 0), IR3Register(kind, 0, 0)
  for source_bits, absolute, negate, expected in cases:
    instruction = IR3Instruction('absneg.f', (destination,), (IR3Source(source, absolute=absolute, negate=negate),), fields={'FULL': not half,
      'DST_HALF': half})
    state = make_batch(2, RegisterLayout(64, mergedregs=mergedregs))
    state.write_register(source, 0, source_bits)
    state.write_register(source, 1, source_bits)
    state.write_register(destination, 0, 0x3555 if half else f32_bits(7.0))
    state.write_register(destination, 1, 0x3555 if half else f32_bits(7.0))
    state.waves[0].active_bits = 0b1

    execute_instruction(state, instruction)

    assert state.read_register(destination, 0) == expected
    assert state.read_register(destination, 1) == (0x3555 if half else f32_bits(7.0))

@pytest.mark.parametrize('mergedregs', [False, True])
@pytest.mark.parametrize('source_half', [False, True])
@pytest.mark.parametrize('destination_half', [False, True])
def test_execute_absneg_s_modifiers_signed_width_conversion(mergedregs, source_half, destination_half):
  source_bits = 16 if source_half else 32
  destination_bits = 16 if destination_half else 32
  source_values = ((-32768, -1, 0, 1, 32767, 12345) if source_half else
                   (-2147483648, -1, 0, 1, 2147483647, 123456789))
  source_kind, destination_kind = ('hr' if source_half else 'r'), ('hr' if destination_half else 'r')
  source, destination = IR3Register(source_kind, 4, 0), IR3Register(destination_kind, 0, 0)
  state = make_batch(len(source_values), RegisterLayout(64, mergedregs=mergedregs))
  source_mask, destination_mask = (1 << source_bits) - 1, (1 << destination_bits) - 1
  for fiber, value in enumerate(source_values): state.write_register(source, fiber, value & source_mask)
  state.waves[0].active_bits = 0b11111

  for absolute, negate in ((False, False), (True, False), (False, True), (True, True)):
    for fiber in range(len(source_values)):
      state.write_register(destination, fiber, 0x2222 if destination_half else 0x22222222)
    execute_instruction(state, IR3Instruction('absneg.s', (destination,), (IR3Source(source, absolute=absolute, negate=negate),),
      fields={'FULL': not source_half, 'DST_HALF': destination_half}))

    expected = []
    for value in source_values:
      result = value & source_mask
      if absolute and value < 0: result = (-result) & source_mask
      if negate: result = (-result) & source_mask
      if source_half and not destination_half and result & 0x8000: result |= 0xffff0000
      expected.append(result & destination_mask)
    expected[-1] = 0x2222 if destination_half else 0x22222222
    assert [state.read_register(destination, fiber) for fiber in range(len(source_values))] == expected

@pytest.mark.parametrize('mergedregs', [False, True])
@pytest.mark.parametrize('source_form', ['register', 'constant', 'immediate'])
def test_execute_absneg_s_source_forms(mergedregs, source_form):
  source_value = -7
  state = make_batch(2, RegisterLayout(64, mergedregs=mergedregs), constants=(source_value,) if source_form == 'constant' else ())
  source: IR3Register | int
  if source_form == 'register':
    source = IR3Register('r', 1, 0)
    state.write_register(source, 0, source_value)
  elif source_form == 'constant':
    source = IR3Register('c', 0, 0)
  else:
    source = source_value
  destination = IR3Register('r', 0, 0)
  state.write_register(destination, 0, 0x22222222)
  state.write_register(destination, 1, 0x22222222)
  state.waves[0].active_bits = 0b1

  execute_instruction(state, IR3Instruction('absneg.s', (destination,), (IR3Source(source, absolute=True, negate=True),), fields={'FULL': True,
    'DST_HALF': False}))

  assert state.read_register(destination, 0) == 0xfffffff9
  assert state.read_register(destination, 1) == 0x22222222

@pytest.mark.parametrize('mergedregs', [False, True])
def test_execute_captured_absneg_s_repeat(mergedregs):
  instruction, = decode_ir3(bytes.fromhex('10800000140b5043'))
  source = IR3Register('r', 4, 0)
  values = (-3, -2147483648, 0, 2147483647)
  state = make_batch(1, RegisterLayout(64, mergedregs=mergedregs))
  for component, value in enumerate(values):
    state.write_register(IR3Register('r', 4, component), 0, value)
    state.write_register(IR3Register('r', 5, component), 0, 0x22222222)

  execute_instruction(state, instruction)

  assert instruction.srcs == (IR3Source(source, repeat=True, absolute=True),)
  assert [state.read_register(IR3Register('r', 5, component), 0) for component in range(4)] == [3, 0x80000000, 0, 0x7fffffff]

@pytest.mark.parametrize('value', [-2.0, -0.5, 0.0, 1.0, 3.0])
def test_execute_cat4_exp2(value):
  dst, source = IR3Register('r', 0, 0), IR3Register('r', 1, 0)
  instruction = IR3Instruction('exp2', (dst,), (IR3Source(source),), fields={'FULL': True, 'DST_HALF': False})
  state = make_batch(1, RegisterLayout(64))
  state.write_register(source, 0, f32_bits(value))

  execute_instruction(state, instruction)

  # Positive f32 encodings are ordered: one integer step is one ULP.
  assert abs(state.read_register(dst, 0) - f32_bits(2.0 ** value)) <= 1

def test_execute_cat4_exp2_source_modifier_and_half_conversion():
  source, destination = IR3Register('hr', 1, 0), IR3Register('r', 0, 0)
  instruction = IR3Instruction('hexp2', (destination,), (IR3Source(source, absolute=True, negate=True),), fields={'FULL': False, 'DST_HALF': False})
  state = make_batch(1, RegisterLayout(64))
  state.write_register(source, 0, f16_bits(-1.5))

  execute_instruction(state, instruction)

  rounded_half = struct.unpack('<e', struct.pack('<e', 2.0 ** -1.5))[0]
  assert state.read_register(destination, 0) == f32_bits(rounded_half)

def test_execute_cat4_exp2_repeat_source():
  destination, source = IR3Register('r', 0, 0), IR3Register('r', 1, 0)
  instruction = IR3Instruction('exp2', (destination,), (IR3Source(source, repeat=True),), fields={'REPEAT': 1, 'FULL': True, 'DST_HALF': False})
  state = make_batch(1, RegisterLayout(64))
  state.write_register(source, 0, f32_bits(0.0))
  state.write_register(IR3Register('r', 1, 1), 0, f32_bits(1.0))

  execute_instruction(state, instruction)

  assert state.read_register(destination, 0) == f32_bits(1.0)
  assert state.read_register(IR3Register('r', 0, 1), 0) == f32_bits(2.0)

@pytest.mark.parametrize('mergedregs', [False, True])
@pytest.mark.parametrize('half', [False, True])
def test_execute_floor_classes_and_inactive_lane(mergedregs, half):
  kind = 'hr' if half else 'r'
  bits = f16_bits if half else f32_bits
  sign_bit = 0x8000 if half else 0x80000000
  large = 2048.0 if half else 16777216.0
  values = (-3.75, -0.5, -0.0, 0.0, 0.5, 2.0, large, -large, float('inf'), -float('inf'), float('nan'))
  source, destination = IR3Register(kind, 1, 0), IR3Register(kind, 0, 0)
  state = make_batch(len(values) + 1, RegisterLayout(64, mergedregs=mergedregs))
  for fiber, value in enumerate(values):
    state.write_register(source, fiber, bits(value))
    state.write_register(destination, fiber, 0x3555 if half else f32_bits(7.0))
  state.write_register(source, len(values), bits(1.5))
  state.write_register(destination, len(values), 0x3555 if half else f32_bits(7.0))
  state.waves[0].active_bits = (1 << len(values)) - 1

  execute_instruction(state, IR3Instruction('floor.f', (destination,), (IR3Source(source),), fields={'FULL': not half, 'DST_HALF': half}))

  for fiber, value in enumerate(values):
    result = state.read_register(destination, fiber)
    if math.isnan(value):
      assert result & (0x7c00 if half else 0x7f800000) == (0x7c00 if half else 0x7f800000)
      assert result & (0x03ff if half else 0x007fffff)
    elif math.isinf(value):
      assert result == bits(value)
    elif value == 0.0:
      assert result == (sign_bit if math.copysign(1.0, value) < 0 else 0)
    else:
      assert result == bits(float(math.floor(value)))
  assert state.read_register(destination, len(values)) == (0x3555 if half else f32_bits(7.0))

@pytest.mark.parametrize('mergedregs', [False, True])
@pytest.mark.parametrize('source_half', [False, True])
@pytest.mark.parametrize('destination_half', [False, True])
def test_execute_floor_mixed_precision(mergedregs, source_half, destination_half):
  source_kind, destination_kind = ('hr' if source_half else 'r'), ('hr' if destination_half else 'r')
  source_bits = f16_bits if source_half else f32_bits
  destination_bits = f16_bits if destination_half else f32_bits
  values = (-3.75, -0.5, 0.5, 2.0)
  source, destination = IR3Register(source_kind, 1, 0), IR3Register(destination_kind, 0, 0)
  state = make_batch(len(values), RegisterLayout(64, mergedregs=mergedregs))
  for fiber, value in enumerate(values):
    state.write_register(source, fiber, source_bits(value))
    state.write_register(destination, fiber, 0x3555 if destination_half else f32_bits(7.0))

  execute_instruction(state, IR3Instruction('floor.f', (destination,), (IR3Source(source),), fields={'FULL': not source_half,
    'DST_HALF': destination_half}))

  for fiber, value in enumerate(values):
    rounded_source = struct.unpack('<e', struct.pack('<e', value))[0] if source_half else value
    assert state.read_register(destination, fiber) == destination_bits(float(math.floor(rounded_source)))

@pytest.mark.parametrize('mergedregs', [False, True])
def test_execute_captured_floor_modifier_and_repeat(mergedregs):
  instruction, = decode_ir3(bytes.fromhex('0d00000016083841'))
  source = IR3Register('r', 3, 1)
  destination = IR3Register('r', 5, 2)
  state = make_batch(3, RegisterLayout(64, mergedregs=mergedregs))
  for fiber, value in enumerate((-3.75, -0.5, -3.75)):
    state.write_register(source, fiber, f32_bits(value))
    state.write_register(destination, fiber, f32_bits(7.0))
  state.waves[0].active_bits = 0b101

  # The captured form is scalar; repeat and source modifiers use the same path.
  execute_instruction(state, instruction)
  assert [state.read_register(destination, fiber) for fiber in range(3)] == [f32_bits(-4.0), f32_bits(7.0), f32_bits(-4.0)]

  repeated = IR3Instruction('floor.f', (IR3Register('r', 6, 0),), (IR3Source(IR3Register('r', 7, 0), repeat=True, absolute=True),),
    fields={'REPEAT': 3, 'FULL': True, 'DST_HALF': False})
  for fiber in range(3):
    for component, value in enumerate((-3.75, -0.5, 0.5, 2.0)):
      state.write_register(IR3Register('r', 7, component), fiber, f32_bits(value))
      state.write_register(IR3Register('r', 6, component), fiber, f32_bits(7.0))
  execute_instruction(state, repeated)
  for fiber in (0, 2):
    assert [state.read_register(IR3Register('r', 6, component), fiber) for component in range(4)] == [
      f32_bits(3.0), f32_bits(0.0), f32_bits(0.0), f32_bits(2.0)]
  assert [state.read_register(IR3Register('r', 6, component), 1) for component in range(4)] == [f32_bits(7.0)] * 4

@pytest.mark.parametrize('mergedregs', [False, True])
@pytest.mark.parametrize('source_half', [False, True])
@pytest.mark.parametrize('destination_half', [False, True])
def test_execute_sin_reduced_range_mixed_precision(mergedregs, source_half, destination_half):
  source_kind, destination_kind = ('hr' if source_half else 'r'), ('hr' if destination_half else 'r')
  source_bits = f16_bits if source_half else f32_bits
  values = (-1.5, -0.75, -0.5, -0.25, -0.0, 0.0, 0.25, 0.5, 0.75, 1.5)
  source, destination = IR3Register(source_kind, 1, 0), IR3Register(destination_kind, 0, 0)
  state = make_batch(len(values), RegisterLayout(64, mergedregs=mergedregs))
  for fiber, value in enumerate(values):
    state.write_register(source, fiber, source_bits(value))
    state.write_register(destination, fiber, 0x3555 if destination_half else f32_bits(7.0))

  execute_instruction(state, IR3Instruction('sin', (destination,), (IR3Source(source),), fields={'FULL': not source_half,
    'DST_HALF': destination_half}))

  for fiber, value in enumerate(values):
    rounded_source = struct.unpack('<e', struct.pack('<e', value))[0] if source_half else value
    expected = math.sin(rounded_source)
    if source_half and not destination_half:
      expected = struct.unpack('<e', struct.pack('<e', expected))[0]
    actual = (struct.unpack('<e', struct.pack('<H', state.read_register(destination, fiber)))[0] if destination_half else
              struct.unpack('<f', struct.pack('<I', state.read_register(destination, fiber)))[0])
    tolerance = 2e-3 if source_half or destination_half else 2e-6
    assert math.isclose(actual, expected, rel_tol=tolerance, abs_tol=tolerance)
    if source_half and not destination_half:
      # The source-width result is widened only after its half-precision round.
      assert struct.unpack('<e', struct.pack('<e', actual))[0] == actual
    if value == 0.0:
      expected_sign = (0x8000 if destination_half else 0x80000000) if math.copysign(1.0, value) < 0 else 0
      assert state.read_register(destination, fiber) & (0x8000 if destination_half else 0x80000000) == expected_sign

@pytest.mark.parametrize('mergedregs', [False, True])
def test_execute_sin_repeat_and_inactive(mergedregs):
  instruction = IR3Instruction('sin', (IR3Register('r', 0, 0),), (IR3Source(IR3Register('r', 1, 0), repeat=True),), fields={'REPEAT': 3,
    'FULL': True, 'DST_HALF': False})
  values = (-1.5, -0.5, -0.0, 0.5)
  state = make_batch(3, RegisterLayout(64, mergedregs=mergedregs))
  for fiber in range(3):
    for component, value in enumerate(values):
      state.write_register(IR3Register('r', 1, component), fiber, f32_bits(value))
      state.write_register(IR3Register('r', 0, component), fiber, f32_bits(7.0))
  state.waves[0].active_bits = 0b101

  execute_instruction(state, instruction)

  for fiber in (0, 2):
    for component, value in enumerate(values):
      actual = struct.unpack('<f', struct.pack('<I', state.read_register(IR3Register('r', 0, component), fiber)))[0]
      assert math.isclose(actual, math.sin(value), rel_tol=2e-6, abs_tol=2e-6)
      if value == 0.0: assert math.copysign(1.0, actual) == math.copysign(1.0, value)
  assert [state.read_register(IR3Register('r', 0, component), 1) for component in range(4)] == [f32_bits(7.0)] * 4

@pytest.mark.parametrize('mergedregs', [False, True])
def test_execute_captured_sqrt(mergedregs):
  # Tensor([0.0, 1.0, 2.0, 4.0]).sqrt(): (sy)sqrt r2.w, (abs)r0.z.
  instruction, = decode_ir3(bytes.fromhex('028000000b00d090'))
  state = make_batch(5, RegisterLayout(64, mergedregs=mergedregs))
  source, destination = IR3Register('r', 0, 2), IR3Register('r', 2, 3)
  for fiber, value in enumerate([0.0, -1.0, 2.0, 4.0, 9.0]):
    state.write_register(source, fiber, f32_bits(value))
    state.write_register(destination, fiber, f32_bits(7.0))
  state.waves[0].active_bits = 0b1111

  execute_instruction(state, instruction)

  assert [state.read_register(destination, fiber) for fiber in range(5)] == [
    f32_bits(value) for value in (0.0, 1.0, 2.0 ** 0.5, 2.0, 7.0)]

@pytest.mark.parametrize('mergedregs', [False, True])
def test_execute_captured_reciprocal(mergedregs):
  # Tensor.reciprocal(): (sy)rcp r3.x, r3.x.
  instruction, = decode_ir3(bytes.fromhex('0c0000000c001090'))
  inputs = (2.0, -4.0, 0.0, -0.0, float('inf'), -float('inf'), float('nan'), 7.0)
  state = make_batch(len(inputs), RegisterLayout(64, mergedregs=mergedregs))
  register = IR3Register('r', 3, 0)
  for fiber, value in enumerate(inputs): state.write_register(register, fiber, f32_bits(value))
  state.waves[0].active_bits = 0b1111111

  execute_instruction(state, instruction)

  expected = (0.5, -0.25, float('inf'), -float('inf'), 0.0, -0.0)
  assert [state.read_register(register, fiber) for fiber in range(6)] == [f32_bits(value) for value in expected]
  nan_bits = state.read_register(register, 6)
  assert nan_bits & 0x7f800000 == 0x7f800000 and nan_bits & 0x7fffff
  assert state.read_register(register, 7) == f32_bits(7.0)

@pytest.mark.parametrize('value, expected', [
  (0.5, -1.0), (1.0, 0.0), (2.0, 1.0), (4.0, 2.0),
  (float('inf'), float('inf')), (0.0, -float('inf')), (-0.0, -float('inf')),
  (-1.0, float('nan')), (float('nan'), float('nan')),
])
def test_execute_cat4_log2_classes(value, expected):
  source, destination = IR3Register('r', 0, 0), IR3Register('r', 1, 0)
  instruction = IR3Instruction('log2', (destination,), (IR3Source(source),), fields={'FULL': True, 'DST_HALF': False})
  state = make_batch(1, RegisterLayout(64))
  state.write_register(source, 0, f32_bits(value))

  execute_instruction(state, instruction)

  result = state.read_register(destination, 0)
  if expected != expected:
    assert result & 0x7f800000 == 0x7f800000 and result & 0x7fffff
  else:
    assert result == f32_bits(expected)

@pytest.mark.parametrize('mergedregs', [False, True])
def test_execute_captured_log2_repeat_and_inactive(mergedregs):
  # Tensor([0.5, 1.0, 2.0, 4.0]).log2(): (sy)(rpt3)log2 r1.z, (r)r0.z.
  instruction, = decode_ir3(bytes.fromhex('02000000060b5090'))
  inputs = (0.5, 1.0, 2.0, 4.0)
  source_registers = tuple(IR3Register('r', (2 + component) // 4, (2 + component) % 4) for component in range(4))
  destination_registers = tuple(IR3Register('r', (6 + component) // 4, (6 + component) % 4) for component in range(4))
  state = make_batch(5, RegisterLayout(64, mergedregs=mergedregs))
  for fiber in range(5):
    for register, value in zip(source_registers, inputs, strict=True): state.write_register(register, fiber, f32_bits(value))
    for register in destination_registers: state.write_register(register, fiber, f32_bits(7.0))
  state.waves[0].active_bits = 0b1111

  execute_instruction(state, instruction)

  for fiber in range(4):
    assert [state.read_register(register, fiber) for register in destination_registers] == [
      f32_bits(value) for value in (-1.0, 0.0, 1.0, 2.0)]
  for register in destination_registers: assert state.read_register(register, 4) == f32_bits(7.0)

def test_execute_hlog2_half_source_to_full_destination():
  instruction, = decode_ir3(bytes.fromhex('02000000064b4091'))
  inputs = (1.5, 2.0, 4.0, 0.5)
  source_registers = tuple(IR3Register('hr', (2 + component) // 4, (2 + component) % 4) for component in range(4))
  destination_registers = tuple(IR3Register('r', (6 + component) // 4, (6 + component) % 4) for component in range(4))
  state = make_batch(1, RegisterLayout(64))
  for register, value in zip(source_registers, inputs, strict=True): state.write_register(register, 0, f16_bits(value))

  execute_instruction(state, instruction)

  for register, value in zip(destination_registers, inputs, strict=True):
    rounded_half_input = struct.unpack('<e', struct.pack('<e', value))[0]
    rounded_half_output = struct.unpack('<e', struct.pack('<e', math.log2(rounded_half_input)))[0]
    expected = f32_bits(rounded_half_output)
    assert abs(state.read_register(register, 0) - expected) <= 1

def test_execute_float_multiply():
  dst, left, right = IR3Register('r', 0, 0), IR3Register('r', 1, 0), IR3Register('r', 2, 0)
  instruction = IR3Instruction('mul.f', (dst,), (IR3Source(left), IR3Source(right)))
  state = make_batch(1, RegisterLayout(64))
  state.write_register(left, 0, f32_bits(1.5))
  state.write_register(right, 0, f32_bits(-2.0))

  execute_instruction(state, instruction)

  assert state.read_register(dst, 0) == f32_bits(-3.0)

@pytest.mark.parametrize('mergedregs', [False, True])
def test_execute_max_f_from_mnist(mergedregs):
  instruction, = decode_ir3(bytes.fromhex('00287d007d005040'))
  values = (-3.5, -0.25, 0.25, 3.75)
  state = make_batch(len(values), RegisterLayout(64, mergedregs=mergedregs))
  source = IR3Register('r', 31, 1)
  for fiber, value in enumerate(values): state.write_register(source, fiber, f32_bits(value))

  execute_instruction(state, instruction)

  assert [state.read_register(source, fiber) for fiber in range(len(values))] == [f32_bits(max(0.0, value)) for value in values]

@pytest.mark.parametrize('name, select', [('min.f', min), ('max.f', max)])
@pytest.mark.parametrize('source_half', [False, True])
@pytest.mark.parametrize('destination_half', [False, True])
@pytest.mark.parametrize('mergedregs', [False, True])
def test_execute_float_minmax_register_operands(name, select, source_half, destination_half, mergedregs):
  kind = 'hr' if source_half else 'r'
  source_bits, destination_bits = f16_bits if source_half else f32_bits, f16_bits if destination_half else f32_bits
  values = ((-3.5, -1.25), (2.0, 1.5), (0.25, 4.0), (-math.inf, 1.0), (1.0, math.inf), (math.inf, -math.inf))
  left, right = (IR3Register(kind, register, 0) for register in (1, 2))
  destination = IR3Register('hr' if destination_half else 'r', 1, 0)  # Alias a source in equal-width and merged half->full cases.
  instruction = IR3Instruction(name, (destination,), (IR3Source(left), IR3Source(right)),
                               fields={'FULL': not source_half, 'DST_HALF': destination_half})
  state = make_batch(len(values) + 1, RegisterLayout(64, mergedregs=mergedregs))
  for fiber, (left_value, right_value) in enumerate(values):
    state.write_register(left, fiber, source_bits(left_value))
    state.write_register(right, fiber, source_bits(right_value))
  state.write_register(destination, len(values), destination_bits(99.0))
  state.waves[0].active_bits = (1 << len(values)) - 1

  execute_instruction(state, instruction)

  assert [state.read_register(destination, fiber) for fiber in range(state.fiber_count)] == [
    destination_bits(select(left, right)) for left, right in values] + [destination_bits(99.0)]

@pytest.mark.parametrize('name', ['min.f', 'max.f'])
@pytest.mark.parametrize('half', [False, True])
@pytest.mark.parametrize('mergedregs', [False, True])
def test_execute_float_minmax_nan_and_zero(name, half, mergedregs):
  kind = 'hr' if half else 'r'
  nan, one, negative_zero, positive_zero = ((0x7e01, f16_bits(1.0), 0x8000, 0x0000) if half else
                                             (0x7fc01234, f32_bits(1.0), 0x80000000, 0x00000000))
  left, right, destination = (IR3Register(kind, register, 0) for register in (1, 2, 0))
  zero = negative_zero if name == 'min.f' else positive_zero
  cases = ((nan, one, one), (one, nan, one), (negative_zero, positive_zero, zero), (positive_zero, negative_zero, zero),
           (negative_zero, negative_zero, negative_zero), (positive_zero, positive_zero, positive_zero), (nan, nan, None))
  instruction = IR3Instruction(name, (destination,), (IR3Source(left), IR3Source(right)), fields={'FULL': not half, 'DST_HALF': half})
  state = make_batch(len(cases), RegisterLayout(64, mergedregs=mergedregs))
  for fiber, (left_value, right_value, _) in enumerate(cases):
    state.write_register(left, fiber, left_value)
    state.write_register(right, fiber, right_value)

  execute_instruction(state, instruction)

  for fiber, (_, _, expected) in enumerate(cases):
    actual = state.read_register(destination, fiber)
    if expected is None: assert math.isnan(struct.unpack('<e' if half else '<f', actual.to_bytes(2 if half else 4, 'little'))[0])
    else: assert actual == expected

@pytest.mark.parametrize('code, expected', [
  ('02000128060b3040', (-2.0, -0.25, 0.5, 0.5)),  # (rpt3)min.f r1.z, (r)r0.z, (0.5)
  ('02000200060f5850', (0.0, 0.0, 0.5, 1.0)),     # (sy)(sat)(rpt3)max.f r1.z, (r)r0.z, (r)r0.z
])
@pytest.mark.parametrize('mergedregs', [False, True])
def test_execute_clipping_captured_repeat_preserves_inactive_lane(code, expected, mergedregs):
  # Captured from Tensor.clip(-0.5, 0.5) and Tensor.clip(0, 1), respectively.
  instruction, = decode_ir3(bytes.fromhex(code))
  values = (-2.0, -0.25, 0.5, 3.0)
  state = make_batch(2, RegisterLayout(64, mergedregs=mergedregs))
  for fiber in range(2):
    for component, value in enumerate(values):
      state.write_register(IR3Register('r', 0, 2).offset(component), fiber, f32_bits(value))
      state.write_register(IR3Register('r', 1, 2).offset(component), fiber, f32_bits(99.0))
  state.waves[0].active_bits = 1

  execute_instruction(state, instruction)

  for component, value in enumerate(expected):
    destination = IR3Register('r', 1, 2).offset(component)
    assert state.read_register(destination, 0) == f32_bits(value)
    assert state.read_register(destination, 1) == f32_bits(99.0)

@pytest.mark.parametrize('name, inputs, expected', [
  ('add.f', ((-2.0, 0.5), (0.25, 0.5), (1.0, 1.0)), (0.0, 0.75, 1.0)),
  ('mul.f', ((-2.0, 0.5), (0.25, 2.0), (2.0, 2.0)), (0.0, 0.5, 1.0)),
  ('absneg.f', ((-2.0,), (0.5,), (2.0,)), (0.0, 0.5, 1.0)),
  ('floor.f', ((-0.5,), (0.5,), (2.0,)), (0.0, 0.0, 1.0)),
  ('min.f', ((-2.0, 0.5), (0.25, 0.5), (2.0, 3.0)), (0.0, 0.25, 1.0)),
  ('max.f', ((-2.0, -1.0), (0.25, 0.5), (2.0, 3.0)), (0.0, 0.5, 1.0)),
])
@pytest.mark.parametrize('half', [False, True])
def test_execute_saturated_float_alu(name, inputs, expected, half):
  kind, bits = ('hr', f16_bits) if half else ('r', f32_bits)
  sources = tuple(IR3Register(kind, number, 0) for number in range(1, len(inputs[0]) + 1))
  instruction = IR3Instruction(name, (sources[0],), tuple(IR3Source(source) for source in sources),
                               fields={'SAT': True, 'FULL': not half, 'DST_HALF': half})
  state = make_batch(len(inputs), RegisterLayout(64))
  for fiber, values in enumerate(inputs):
    for source, value in zip(sources, values, strict=True): state.write_register(source, fiber, bits(value))

  execute_instruction(state, instruction)

  assert [state.read_register(sources[0], fiber) for fiber in range(len(inputs))] == [bits(value) for value in expected]

@pytest.mark.parametrize('source_half, destination_half', [(False, False), (False, True), (True, False), (True, True)])
@pytest.mark.parametrize('mergedregs', [False, True])
def test_execute_saturation_special_values_and_conversion(source_half, destination_half, mergedregs):
  # NIR fsat is fmin(fmax(x, +0), 1); ir3_compiler_nir.c emits max.f(sat) with identical sources.
  values = (-math.inf, -2.0, -0.0, 0.0, 0.25, 1.0, 2.0, math.inf, math.nan)
  expected = (0.0, 0.0, 0.0, 0.0, 0.25, 1.0, 1.0, 1.0, 0.0)
  source = IR3Register('hr' if source_half else 'r', 1, 0)
  destination = IR3Register('hr' if destination_half else 'r', 1, 0)
  instruction = IR3Instruction('max.f', (destination,), (IR3Source(source), IR3Source(source)),
                               fields={'SAT': True, 'FULL': not source_half, 'DST_HALF': destination_half})
  source_bits, destination_bits = f16_bits if source_half else f32_bits, f16_bits if destination_half else f32_bits
  state = make_batch(len(values), RegisterLayout(64, mergedregs=mergedregs))
  for fiber, value in enumerate(values): state.write_register(source, fiber, source_bits(value))

  execute_instruction(state, instruction)

  assert [state.read_register(destination, fiber) for fiber in range(len(values))] == [destination_bits(value) for value in expected]

@pytest.mark.parametrize('name, count', [('exp2', 1), ('add.u', 2), ('cmps.f', 2)])
def test_execute_rejects_unsupported_saturation_without_writeback(name, count):
  destination = IR3Register('r', 0, 0)
  instruction = IR3Instruction(name, (destination,), (IR3Source(0.5),) * count, fields={'SAT': True, 'COND': 0})
  state = make_batch(1, RegisterLayout(64))
  state.write_register(destination, 0, 99)

  with pytest.raises(NotImplementedError, match='saturation is not implemented'): execute_instruction(state, instruction)

  assert state.read_register(destination, 0) == 99

def test_execute_max_u_from_bool_add():
  # Captured from Tensor([False], dtype=bool) + Tensor([False], dtype=bool):
  # (nop3)max.u hr1.x, hr1.x, hr3.z.
  instruction, = decode_ir3(bytes.fromhex('04000e0004080843'))
  left, right = IR3Register('hr', 1, 0), IR3Register('hr', 3, 2)
  values = ((0, 0), (0, 1), (1, 0), (1, 1))
  state = make_batch(len(values), RegisterLayout(64))
  for fiber, (left_value, right_value) in enumerate(values):
    state.write_register(left, fiber, left_value)
    state.write_register(right, fiber, right_value)

  execute_instruction(state, instruction)

  assert [state.read_register(left, fiber) for fiber in range(len(values))] == [max(a, b) for a, b in values]

@pytest.mark.parametrize('half', [False, True])
def test_execute_max_u_compares_unsigned_source_bits(half):
  kind, mask = ('hr', 0xffff) if half else ('r', 0xffffffff)
  values = ((0, mask), (mask, 1), (1 << (15 if half else 31), 1))
  left, right, destination = (IR3Register(kind, register, 0) for register in (1, 2, 0))
  instruction = IR3Instruction('max.u', (destination,), (IR3Source(left), IR3Source(right)), fields={'FULL': not half, 'DST_HALF': half})
  state = make_batch(len(values), RegisterLayout(64))
  for fiber, (left_value, right_value) in enumerate(values):
    state.write_register(left, fiber, left_value)
    state.write_register(right, fiber, right_value)

  execute_instruction(state, instruction)

  assert [state.read_register(destination, fiber) for fiber in range(len(values))] == [max(a, b) for a, b in values]

@pytest.mark.parametrize('name, select', [('min.s', min), ('max.s', max)])
@pytest.mark.parametrize('half', [False, True])
@pytest.mark.parametrize('destination_half', [False, True])
@pytest.mark.parametrize('mergedregs', [False, True])
def test_execute_signed_minmax(name, select, half, destination_half, mergedregs):
  kind = 'hr' if half else 'r'
  minimum = -(1 << (15 if half else 31))
  pairs = ((minimum, 1), (-1, 1), (-2, -3), (0, minimum), (-1, -1))
  left, right = IR3Register(kind, 4, 0), IR3Register(kind, 8, 0)
  destination = IR3Register('hr' if destination_half else 'r', 0, 0)
  state = make_batch(len(pairs), RegisterLayout(64, mergedregs=mergedregs))
  for fiber, (a, b) in enumerate(pairs):
    state.write_register(left, fiber, a)
    state.write_register(right, fiber, b)
  execute_instruction(state, IR3Instruction(name, (destination,), (IR3Source(left), IR3Source(right)), fields={'FULL': not half,
    'DST_HALF': destination_half}))
  mask = 0xffff if destination_half else 0xffffffff
  assert [state.read_register(destination, fiber) for fiber in range(len(pairs))] == [select(a, b) & mask for a, b in pairs]

def test_execute_max_s_from_mnist_evaluation():
  # Captured from the first full MNIST evaluation's argmax shader.
  instruction, = decode_ir3(bytes.fromhex('11102f002f003043'))
  constant, destination = IR3Register('c', 4, 1), IR3Register('r', 11, 3)
  assert instruction.name == 'max.s'
  assert instruction.srcs == (IR3Source(constant), IR3Source(destination))
  state = make_batch(3, RegisterLayout(64, mergedregs=True), constants=(0,) * 17 + (-1,))
  for fiber, value in enumerate((-2, 0, 4)): state.write_register(destination, fiber, value)
  execute_instruction(state, instruction)
  assert [state.read_register(destination, fiber) for fiber in range(3)] == [0xffffffff, 0, 4]

@pytest.mark.parametrize('mergedregs', [False, True])
@pytest.mark.parametrize('half', [False, True])
def test_execute_min_u_unsigned_boundaries_and_inactive(mergedregs, half):
  kind, mask = ('hr', 0xffff) if half else ('r', 0xffffffff)
  sign_bit = 1 << (15 if half else 31)
  values = ((0, mask), (mask, 1), (sign_bit, 1), (0x1234, 0x1234),
            (0xabcd if half else 0xdeadbeef, 0x1234 if half else 0x10000000))
  left, right = IR3Register(kind, 1, 0), IR3Register(kind, 2, 0)
  instruction = IR3Instruction('min.u', (left,), (IR3Source(left), IR3Source(right)), fields={'FULL': not half, 'DST_HALF': half})
  state = make_batch(len(values), RegisterLayout(64, mergedregs=mergedregs))
  inactive = mask ^ (0x1111 if half else 0x11111111)
  for fiber, (left_value, right_value) in enumerate(values):
    state.write_register(left, fiber, inactive if fiber == 3 else left_value)
    state.write_register(right, fiber, right_value)
  state.waves[0].active_bits = 0b10111

  execute_instruction(state, instruction)

  expected = [min(left_value, right_value) for left_value, right_value in values]
  expected[3] = inactive
  assert [state.read_register(left, fiber) for fiber in range(len(values))] == expected

def test_execute_mad_f32_from_mnist_shader():
  instruction, = decode_ir3(bytes.fromhex('2600250026009363'))
  destination = IR3Register('r', 9, 2)
  addend = IR3Register('r', 9, 1)
  state = make_batch(2, RegisterLayout(64))
  for fiber, (value, add) in enumerate(((2.0, 3.0), (4.0, 5.0))):
    state.write_register(destination, fiber, f32_bits(value))
    state.write_register(addend, fiber, f32_bits(add))

  execute_instruction(state, instruction)

  assert [state.read_register(destination, fiber) for fiber in range(2)] == [f32_bits(7.0), f32_bits(21.0)]

def test_execute_mad_f32_rounds_product_before_add():
  destination, left, right, addend = (IR3Register('r', number, 0) for number in range(4))
  instruction = IR3Instruction('mad.f32', (destination,), tuple((IR3Source(register) for register in (left, right, addend))),
    fields={'FULL': True, 'DST_HALF': False})
  state = make_batch(1, RegisterLayout(64))
  state.write_register(left, 0, f32_bits(1.0 + 2**-23))
  state.write_register(right, 0, f32_bits(1.0 - 2**-23))
  state.write_register(addend, 0, f32_bits(-1.0))

  execute_instruction(state, instruction)

  assert state.read_register(destination, 0) == f32_bits(0.0)

@pytest.mark.parametrize('destination_half', [False, True])
@pytest.mark.parametrize('mergedregs', [False, True])
def test_execute_mad_f16_rounds_product_and_sum_before_conversion(destination_half, mergedregs):
  # Mesa's A6xx MUL+ADD lowering rounds the product to half. The first exact product is 1050625/1048576.
  cases = ((1.0009765625, 1.0009765625, -1.00390625, -0.001953125),
           (0.5, 1.0, 2**-12, 0.5), (65504.0, 2.0, -65504.0, math.inf),
           (-0.0, 1.0, -0.0, -0.0), (-math.inf, 1.0, 0.0, -math.inf),
           (math.inf, 0.0, 1.0, math.nan), (math.nan, 1.0, 0.0, math.nan))
  sources = tuple(IR3Register('hr', number, 0) for number in (4, 8, 12))
  # Alias the first half source; the full destination shares its word only in merged mode.
  destination = sources[0] if destination_half else IR3Register('r', 2, 0)
  instruction = IR3Instruction('mad.f16', (destination,), tuple(IR3Source(source) for source in sources),
                               fields={'FULL': False, 'DST_HALF': destination_half})
  bits = f16_bits if destination_half else f32_bits
  state = make_batch(len(cases) + 1, RegisterLayout(64, mergedregs=mergedregs))
  for fiber, (*values, _) in enumerate(cases):
    for source, value in zip(sources, values, strict=True): state.write_register(source, fiber, f16_bits(value))
  state.write_register(destination, len(cases), bits(99.0))
  state.waves[0].active_bits = (1 << len(cases)) - 1

  execute_instruction(state, instruction)

  for fiber, (*_, expected) in enumerate(cases):
    actual = state.read_register(destination, fiber)
    if math.isnan(expected):
      assert math.isnan(struct.unpack('<e' if destination_half else '<f', actual.to_bytes(2 if destination_half else 4, 'little'))[0])
    else: assert actual == bits(expected)
  assert state.read_register(destination, len(cases)) == bits(99.0)

@pytest.mark.parametrize('mergedregs', [False, True])
def test_execute_mad_f16_captured_repeat_preserves_inactive_lane(mergedregs):
  # Mesa: (sy)(rpt3)mad.f16 hr7.x, (r)hr1.x, (r)hr5.x, (r)hr6.x.
  instruction, = decode_ir3(bytes.fromhex('048018201c0b0a73'))
  destination, = instruction.dsts
  inputs = ((1.0009765625, -2.0, 0.25, 2.0), (1.0009765625, 3.0, 2.0, 0.5), (-1.00390625, 1.0, 0.25, -1.0))
  state = make_batch(2, RegisterLayout(64, mergedregs=mergedregs))
  for fiber in range(2):
    for source, values in zip(instruction.srcs, inputs, strict=True):
      assert isinstance(source.value, IR3Register)
      for component, value in enumerate(values): state.write_register(source.value.offset(component), fiber, f16_bits(value))
    for component in range(4): state.write_register(destination.offset(component), fiber, f16_bits(99.0))
  state.waves[0].active_bits = 1

  execute_instruction(state, instruction)

  for component, expected in enumerate((-0.001953125, -5.0, 0.75, 0.0)):
    assert state.read_register(destination.offset(component), 0) == f16_bits(expected)
    assert state.read_register(destination.offset(component), 1) == f16_bits(99.0)

@pytest.mark.parametrize('name, half', [('mad.f16', False), ('mad.f32', True)])
def test_execute_mad_rejects_wrong_source_precision(name, half):
  register = IR3Register('hr' if half else 'r', 0, 0)
  instruction = IR3Instruction(name, (register,), (IR3Source(register),) * 3, fields={'FULL': not half, 'DST_HALF': half})
  state = make_batch(1, RegisterLayout(64))
  state.write_register(register, 0, 99)
  with pytest.raises(ValueError, match='source precision'): execute_instruction(state, instruction)
  assert state.read_register(register, 0) == 99

def test_execute_mad_f32_preserves_values_across_masked_calls():
  destination, left, right, addend = (IR3Register('r', number, 0) for number in range(4))
  instruction = IR3Instruction('mad.f32', (destination,), tuple((IR3Source(register) for register in (left, right, addend))),
    fields={'FULL': True, 'DST_HALF': False})
  state = make_batch(3, RegisterLayout(64))
  for fiber, values in enumerate(((2.0, 3.0, 1.0), (4.0, 5.0, 2.0), (6.0, 7.0, 3.0))):
    for source, value in zip((left, right, addend), values, strict=True): state.write_register(source, fiber, f32_bits(value))

  execute_instruction(state, instruction)
  assert [state.read_register(destination, fiber) for fiber in range(3)] == [f32_bits(value) for value in (7.0, 22.0, 45.0)]

  state.waves[0].active_bits = 0b101
  for fiber, values in enumerate(((8.0, 2.0, 10.0), (9.0, 3.0, 20.0), (10.0, 4.0, 30.0))):
    for source, value in zip((left, right, addend), values, strict=True): state.write_register(source, fiber, f32_bits(value))

  execute_instruction(state, instruction)

  assert [state.read_register(destination, fiber) for fiber in range(3)] == [f32_bits(value) for value in (26.0, 22.0, 70.0)]

def test_execute_mad_f32_repeat_advances_repeated_source_and_destination():
  destination, left, right, addend = (IR3Register('r', number, 0) for number in range(4))
  instruction = IR3Instruction('mad.f32', (destination,), (IR3Source(left, repeat=True), IR3Source(right), IR3Source(addend)),
    fields={'REPEAT': 1, 'FULL': True, 'DST_HALF': False})
  state = make_batch(1, RegisterLayout(64))
  state.write_register(left, 0, f32_bits(2.0))
  state.write_register(IR3Register('r', 1, 1), 0, f32_bits(4.0))
  state.write_register(right, 0, f32_bits(3.0))
  state.write_register(addend, 0, f32_bits(1.0))

  execute_instruction(state, instruction)

  assert state.read_register(destination, 0) == f32_bits(7.0)
  assert state.read_register(IR3Register('r', 0, 1), 0) == f32_bits(13.0)

@pytest.mark.parametrize('half', [False, True])
def test_execute_mad_repeat_reads_fixed_alias_each_cycle(half):
  kind, bits = ('hr', f16_bits) if half else ('r', f32_bits)
  destination = IR3Register(kind, 0, 0)
  repeated, fixed, aliased = IR3Register(kind, 1, 0), IR3Register(kind, 2, 0), destination
  instruction = IR3Instruction('mad.f16' if half else 'mad.f32', (destination,),
    (IR3Source(repeated, repeat=True), IR3Source(fixed), IR3Source(aliased)), fields={'REPEAT': 1, 'FULL': not half, 'DST_HALF': half})
  state = make_batch(1, RegisterLayout(64))
  state.write_register(destination, 0, bits(1.0))
  state.write_register(repeated, 0, bits(2.0))
  state.write_register(repeated.offset(1), 0, bits(4.0))
  state.write_register(fixed, 0, bits(3.0))

  execute_instruction(state, instruction)

  assert state.read_register(destination, 0) == bits(7.0)
  assert state.read_register(destination.offset(1), 0) == bits(19.0)

@pytest.mark.parametrize('half', [False, True])
@pytest.mark.parametrize('destination_half', [False, True])
def test_execute_mad_applies_source_negation_saturation_and_conversion(half, destination_half):
  destination = IR3Register('hr' if destination_half else 'r', 0, 0)
  sources = tuple(IR3Register('hr' if half else 'r', number, 0) for number in range(1, 4))
  instruction = IR3Instruction('mad.f16' if half else 'mad.f32', (destination,),
    (IR3Source(sources[0], negate=True), IR3Source(sources[1]), IR3Source(sources[2])),
    fields={'SAT': True, 'FULL': not half, 'DST_HALF': destination_half})
  source_bits, destination_bits = f16_bits if half else f32_bits, f16_bits if destination_half else f32_bits
  state = make_batch(3, RegisterLayout(64))
  for fiber, values in enumerate(((-2.0, 3.0, 1.0), (-0.5, 3.0, -1.0), (2.0, 0.5, -1.0))):
    for source, value in zip(sources, values, strict=True): state.write_register(source, fiber, source_bits(value))

  execute_instruction(state, instruction)

  assert [state.read_register(destination, fiber) for fiber in range(3)] == [destination_bits(value) for value in (1.0, 0.5, 0.0)]

def test_execute_float_immediate():
  instruction, = decode_ir3(bytes.fromhex('1800092818107040'))
  state = make_batch(1, RegisterLayout(64))
  state.write_register(IR3Register('r', 6, 0), 0, f32_bits(10.0))

  execute_instruction(state, instruction)

  assert state.read_register(IR3Register('r', 6, 0), 0) == f32_bits(3.0103001594543457)

def test_execute_half_add():
  dst = IR3Register('hr', 0, 0)
  src0 = IR3Register('hr', 1, 0)
  src1 = IR3Register('hr', 2, 0)
  instruction = IR3Instruction(bitset='add.f', dsts=(dst,), srcs=(IR3Source(src0), IR3Source(src1)))
  state = make_batch(2, RegisterLayout(64))

  state.write_register(src0, 0, f16_bits(1.5))
  state.write_register(src1, 0, f16_bits(2.25))
  state.write_register(src0, 1, f16_bits(-4.0))
  state.write_register(src1, 1, f16_bits(1.5))

  execute_instruction(state, instruction)

  assert state.read_register(dst, 0) == f16_bits(3.75)
  assert state.read_register(dst, 1) == f16_bits(-2.5)

@pytest.mark.parametrize('half', [False, True])
@pytest.mark.parametrize('convert', [False, True])
@pytest.mark.parametrize('ei', [False, True])
def test_encoded_unsigned_halving_add_preserves_carry(half, convert, ei):
  from test.mockgpu.qcom import ir3_raw
  # ir3_compiler_nir.c: nir_op_uhadd emits ADD_U with IR3_REG_EI.
  description = ir3_raw.INSTRUCTIONS['add.u']
  word = description.match
  for name, value in dict(DST=0, SRC1=4, SRC2=8, FULL=int(not half), DST_CONV=int(convert), EI=int(ei)).items():
    low, width, _ = description.fields[name]
    assert isinstance(low, int)
    word = word & ~(((1 << width) - 1) << low) | value << low
  instruction, = decode_ir3(word.to_bytes(8, 'little'))
  destination, = instruction.dsts
  maximum = (1 << (16 if half else 32)) - 1
  values = [(4, 8), (2, 3), (maximum, maximum), (maximum, 1), (maximum, maximum - 1)]
  state = make_batch(len(values), RegisterLayout(64, mergedregs=True))
  for lane, pair in enumerate(values):
    for source, value in zip(instruction.srcs, pair): state.write_register(source.value, lane, value)
  IR3Program((instruction, IR3Instruction('end', (), ()))).execute(state)
  mask = (1 << (16 if destination.kind == 'hr' else 32)) - 1
  assert [state.read_register(destination, lane) for lane in range(len(values))] == [
    (((left + right) // 2) if ei else (left + right) & maximum) & mask for left, right in values]

def test_unimplemented_ei_modifier_fails_before_writing():
  state = make_batch(1, RegisterLayout(64))
  destination = IR3Register('r', 0, 0)
  state.write_register(destination, 0, 123)
  program = IR3Program((IR3Instruction('sub.u', (destination,), (IR3Source(4), IR3Source(2)), fields={'EI': True}),
                        IR3Instruction('end', (), ())))
  with pytest.raises(NotImplementedError, match='EI'): program.execute(state)
  assert state.waves[0].pc == 0 and state.read_register(destination, 0) == 123

def test_execute_half_to_full_add_rounds_to_half():
  dst = IR3Register('r', 0, 0)
  src0 = IR3Register('hr', 1, 0)
  src1 = IR3Register('hr', 2, 0)
  instruction = IR3Instruction(bitset='add.f', dsts=(dst,), srcs=(IR3Source(src0), IR3Source(src1)))
  state = make_batch(1, RegisterLayout(64))

  state.write_register(src0, 0, f16_bits(1.0))
  state.write_register(src1, 0, f16_bits(2**-12))

  execute_instruction(state, instruction)

  assert state.read_register(dst, 0) == f32_bits(1.0)

def test_execute_full_to_half_add():
  dst = IR3Register('hr', 0, 0)
  src0 = IR3Register('r', 1, 0)
  src1 = IR3Register('r', 2, 0)
  instruction = IR3Instruction(bitset='add.f', dsts=(dst,), srcs=(IR3Source(src0), IR3Source(src1)))
  state = make_batch(1, RegisterLayout(64))

  state.write_register(src0, 0, f32_bits(1.0004))
  state.write_register(src1, 0, f32_bits(0.0004))

  execute_instruction(state, instruction)

  assert state.read_register(dst, 0) == f16_bits(1.0009765625)

def test_constant_register_storage():
  state = make_batch(2, RegisterLayout(64), constants=(0,) * 13 + (f32_bits(1.0),))
  register = IR3Register('c', 3, 1)
  assert state.read_c(register) == f32_bits(1.0)
  with pytest.raises(TypeError, match='read-only'): state._views['c'][13] = 99

@pytest.mark.parametrize('kind', ['r', 'hr', 'hc', 'p', 'invalid'])
def test_constant_storage_rejects_non_constant_kinds(kind):
  state = make_batch(1, RegisterLayout(64))
  register = IR3Register(kind, 0, 0)

  with pytest.raises(ValueError): state.read_c(register)

@pytest.mark.parametrize('register', [IR3Register('c', 256, 0), IR3Register('c', 0, 4)])
def test_constant_storage_rejects_invalid_coordinates(register):
  state = make_batch(1, RegisterLayout(64))

  with pytest.raises(ValueError): state.read_c(register)

def test_execute_branch_or_reconverges():
  predicate0, predicate1 = IR3Register('p', 0, 0), IR3Register('p', 0, 1)
  destination, source = IR3Register('r', 0, 0), IR3Register('r', 1, 0)
  instructions = [
    IR3Instruction('brao', (), (IR3Source(predicate0), IR3Source(predicate1), IR3Source(2))),
    IR3Instruction('mov-gpr', (destination,), (IR3Source(source),), fields={'SRC_TYPE': mesa.TYPE_U32, 'DST_TYPE': mesa.TYPE_U32}),
    IR3Instruction('end', (), (), fields={'JP': True}),
  ]
  state = make_batch(2, RegisterLayout(64))
  state.write_register(predicate0, 0, 1)
  state.write_register(predicate0, 1, 0)
  state.write_register(predicate1, 0, 0)
  state.write_register(predicate1, 1, 0)
  state.write_register(destination, 0, 9)
  state.write_register(destination, 1, 9)
  state.write_register(source, 0, 7)
  state.write_register(source, 1, 7)

  IR3Program(instructions).execute(state)

  assert [state.read_register(destination, fiber) for fiber in range(2)] == [9, 7]

def test_execute_single_predicate_branch_reconverges():
  predicate = IR3Register('p', 0, 0)
  destination, source = IR3Register('r', 0, 0), IR3Register('r', 1, 0)
  instructions = [
    IR3Instruction('br', (), (IR3Source(predicate), IR3Source(2))),
    IR3Instruction('mov-gpr', (destination,), (IR3Source(source),), fields={'SRC_TYPE': mesa.TYPE_U32, 'DST_TYPE': mesa.TYPE_U32}),
    IR3Instruction('end', (), (), fields={'JP': True}),
  ]
  state = make_batch(2, RegisterLayout(64))
  state.write_register(predicate, 0, 1)
  state.write_register(predicate, 1, 0)
  state.write_register(destination, 0, 9)
  state.write_register(destination, 1, 9)
  state.write_register(source, 0, 7)
  state.write_register(source, 1, 7)

  IR3Program(instructions).execute(state)

  assert [state.read_register(destination, fiber) for fiber in range(2)] == [9, 7]

def test_execute_predicated_region():
  destination, source = IR3Register('r', 0, 0), IR3Register('r', 1, 0)
  predicate = IR3Register('p', 0, 0)
  instructions = [
    IR3Instruction('predt', (), ()),
    IR3Instruction('mov-gpr', (destination,), (IR3Source(source),), fields={'SRC_TYPE': mesa.TYPE_U32, 'DST_TYPE': mesa.TYPE_U32}),
    IR3Instruction('prede', (), ()),
    IR3Instruction('end', (), ()),
  ]
  state = make_batch(2, RegisterLayout(64))
  state.write_register(predicate, 0, 1)
  state.write_register(predicate, 1, 0)
  state.write_register(destination, 0, 9)
  state.write_register(destination, 1, 9)
  state.write_register(source, 0, 7)
  state.write_register(source, 1, 7)

  IR3Program(instructions).execute(state)

  assert [state.read_register(destination, fiber) for fiber in range(2)] == [7, 9]

def test_execute_bitwise_and_writes_predicate():
  destination = IR3Register('p', 0, 0)
  left, right = IR3Register('hr', 0, 0), IR3Register('hr', 1, 0)
  state = make_batch(2, RegisterLayout(64))
  state.write_register(left, 0, 0xffff)
  state.write_register(right, 0, 0xffff)
  state.write_register(left, 1, 0xffff)
  state.write_register(right, 1, 0)

  execute_instruction(state, IR3Instruction('and.b', (destination,), (IR3Source(left), IR3Source(right)), fields={'FULL': False, 'DST_HALF': False}))

  assert [state.read_register(destination, fiber) for fiber in range(2)] == [1, 0]

@pytest.mark.parametrize('wave_size', [64, 128])
@pytest.mark.parametrize('mergedregs', [False, True])
@pytest.mark.parametrize('batched', [False, True])
@pytest.mark.parametrize('constant, active, expected', [
  (0, [True, False], [0, 0xdeadbeef]),
  (1, [False, True], [0xdeadbeef, 0]),
])
def test_execute_constant_folded_source_preserves_argument_binding(wave_size, mergedregs, batched, constant, active, expected):
  # IR3: and.b r0.x, c0.x, 0.  The compiler folds c0.x & 0 to
  # zero, but the active-mask parameter must still be bound to its own slot.
  instruction, = decode_ir3(bytes.fromhex('0010002000009043'))
  destination = IR3Register('r', 0, 0)
  state = make_batch(2, RegisterLayout(wave_size, mergedregs=mergedregs), constants=(constant,))
  for fiber in range(2): state.write_register(destination, fiber, 0xdeadbeef)
  state.waves[0].active_bits = sum(1 << fiber for fiber, enabled in enumerate(active) if enabled)

  if batched: IR3Program((instruction, IR3Instruction('end', (), ()))).execute(state)
  else: execute_instruction(state, instruction)

  assert [state.read_register(destination, fiber) for fiber in range(2)] == expected

def test_execute_jump_skips_instruction():
  destination, skipped, reached = (IR3Register('r', number, 0) for number in range(3))
  instructions = [
    IR3Instruction('jump', (), (IR3Source(2),)),
    IR3Instruction('mov-gpr', (destination,), (IR3Source(skipped),), fields={'SRC_TYPE': mesa.TYPE_U32, 'DST_TYPE': mesa.TYPE_U32}),
    IR3Instruction('mov-gpr', (destination,), (IR3Source(reached),), fields={'SRC_TYPE': mesa.TYPE_U32, 'DST_TYPE': mesa.TYPE_U32}),
    IR3Instruction('end', (), ()),
  ]
  state = make_batch(1, RegisterLayout(64))
  state.write_register(skipped, 0, 11)
  state.write_register(reached, 0, 22)

  IR3Program(instructions).execute(state)

  assert state.read_register(destination, 0) == 22

def test_execute_instruction_stream():
  instructions = decode_ir3(bytes.fromhex(
    '0000000000000000'
    '0200070002081850'
    '0200070002081850'
    '0000000000000003'
  ))
  state = make_batch(1, RegisterLayout(64))

  state.write_register(IR3Register('r', 0, 2), 0, f32_bits(2.0))
  state.write_register(IR3Register('r', 1, 3), 0, f32_bits(3.0))

  IR3Program(instructions).execute(state)

  assert state.read_register(IR3Register('r', 0, 2), 0) == f32_bits(8.0)

def test_half_register_storage():
  state = make_batch(2, RegisterLayout(64))
  register = IR3Register('hr', 2, 1)

  state.write_register(register, 0, 0x12345)
  state.write_register(register, 1, 0xabcd)

  assert state.read_register(register, 0) == 0x2345
  assert state.read_register(register, 1) == 0xabcd

def test_merged_register_storage_aliases_full_and_half_views():
  state = make_batch(2, RegisterLayout(64, mergedregs=True))
  full = IR3Register('r', 0, 0)
  low, high = IR3Register('hr', 0, 0), IR3Register('hr', 0, 1)

  state.write_register(full, 0, 0xabcdef12)
  assert state.read_register(low, 0) == 0xef12
  assert state.read_register(high, 0) == 0xabcd

  state.write_register(high, 0, 0x1234)
  assert state.read_register(full, 0) == 0x1234ef12

  state.write_register(full, 1, 0x56789abc)
  assert state.read_register(low, 1) == 0x9abc
  assert state.read_register(high, 1) == 0x5678

def test_uop_write_uses_merged_register_storage():
  state = make_batch(1, RegisterLayout(64, mergedregs=True))
  destination = IR3Register('r', 0, 0)

  execute_instruction(state, IR3Instruction('mov-immed', (destination,), (IR3Source(2882400018),), fields={'SRC_TYPE': mesa.TYPE_U32,
    'DST_TYPE': mesa.TYPE_U32}))

  assert state.read_register(IR3Register('hr', 0, 0), 0) == 0xef12
  assert state.read_register(IR3Register('hr', 0, 1), 0) == 0xabcd

@pytest.mark.parametrize('wave_size', [64, 128])
def test_uop_copy_reconstructs_merged_register_and_preserves_inactive_lane(wave_size):
  state = make_batch(3, RegisterLayout(wave_size, mergedregs=True))
  source, destination = IR3Register('r', 0, 0), IR3Register('r', 4, 0)
  source_low, source_high = IR3Register('hr', 0, 0), IR3Register('hr', 0, 1)
  for fiber, (low, high, initial_destination) in enumerate(((0x1234, 0xabcd, 0), (0x5678, 0xdef0, 0x0badf00d),
                                                              (0x9abc, 0x1357, 0xc001d00d))):
    state.write_register(source_low, fiber, low)
    state.write_register(source_high, fiber, high)
    state.write_register(destination, fiber, initial_destination)
  state.waves[0].active_bits = 0b101

  execute_instruction(state, IR3Instruction('mov-gpr', (destination,), (IR3Source(source),), fields={'SRC_TYPE': mesa.TYPE_U32,
    'DST_TYPE': mesa.TYPE_U32}))

  assert [state.read_register(destination, fiber) for fiber in range(3)] == [0xabcd1234, 0x0badf00d, 0x13579abc]

def test_execute_add_constant_source():
  dst = IR3Register('r', 0, 0)
  src = IR3Register('r', 1, 0)
  constant = IR3Register('c', 3, 1)
  instruction = IR3Instruction(bitset='add.f', dsts=(dst,), srcs=(IR3Source(src), IR3Source(constant)))
  state = make_batch(2, RegisterLayout(64), constants=(0,) * 13 + (f32_bits(2.5),))

  state.write_register(src, 0, f32_bits(1.0))
  state.write_register(src, 1, f32_bits(4.0))

  execute_instruction(state, instruction)

  assert state.read_register(dst, 0) == f32_bits(3.5)
  assert state.read_register(dst, 1) == f32_bits(6.5)

def test_execute_arithmetic_shift_right():
  instruction, = decode_ir3(bytes.fromhex('00001f2003081847'))
  state = make_batch(3, RegisterLayout(64))
  src = IR3Register('r', 0, 0)
  dst = IR3Register('r', 0, 3)

  state.write_register(src, 0, 8)
  state.write_register(src, 1, 0xfffffff8)
  state.write_register(src, 2, 0x80000000)

  execute_instruction(state, instruction)

  assert state.read_register(dst, 0) == 0
  assert state.read_register(dst, 1) == 0xffffffff
  assert state.read_register(dst, 2) == 0xffffffff

def test_execute_arithmetic_shift_right_register():
  dst = IR3Register('r', 0, 2)
  value = IR3Register('r', 1, 0)
  shift = IR3Register('r', 2, 0)
  instruction = IR3Instruction(bitset='ashr.b', dsts=(dst,), srcs=(IR3Source(value), IR3Source(shift)))
  state = make_batch(4, RegisterLayout(64))

  state.write_register(value, 0, 0xfffffff8)
  state.write_register(shift, 0, 1)
  state.write_register(value, 1, 0x80000000)
  state.write_register(shift, 1, 31)
  state.write_register(value, 2, 0x12345678)
  state.write_register(shift, 2, 32)
  state.write_register(value, 3, 0xfffffff8)
  state.write_register(shift, 3, 33)

  execute_instruction(state, instruction)

  assert state.read_register(dst, 0) == 0xfffffffc
  assert state.read_register(dst, 1) == 0xffffffff
  assert state.read_register(dst, 2) == 0x12345678
  assert state.read_register(dst, 3) == 0xfffffffc

def test_execute_logical_shift_right():
  dst = IR3Register('r', 0, 2)
  value = IR3Register('r', 1, 0)
  instruction = IR3Instruction(bitset='shr.b', dsts=(dst,), srcs=(IR3Source(value), IR3Source(1)))
  state = make_batch(2, RegisterLayout(64))

  state.write_register(value, 0, 0xfffffff8)
  state.write_register(value, 1, 0x80000000)

  execute_instruction(state, instruction)

  assert state.read_register(dst, 0) == 0x7ffffffc
  assert state.read_register(dst, 1) == 0x40000000

def test_execute_shift_left():
  dst = IR3Register('r', 0, 2)
  value = IR3Register('r', 1, 0)
  instruction = IR3Instruction(bitset='shl.b', dsts=(dst,), srcs=(IR3Source(value), IR3Source(1)))
  state = make_batch(2, RegisterLayout(64))

  state.write_register(value, 0, 0x80000001)
  state.write_register(value, 1, 0x00000001)

  execute_instruction(state, instruction)

  assert state.read_register(dst, 0) == 0x00000002
  assert state.read_register(dst, 1) == 0x00000002

def test_execute_bitwise_and():
  dst = IR3Register('r', 0, 0)
  left = IR3Register('r', 1, 0)
  right = IR3Register('r', 2, 0)
  instruction = IR3Instruction(bitset='and.b', dsts=(dst,), srcs=(IR3Source(left), IR3Source(right)))
  state = make_batch(2, RegisterLayout(64))

  state.write_register(left, 0, 0xf0f0f0f0)
  state.write_register(right, 0, 0x0ff00ff0)
  state.write_register(left, 1, 0xffffffff)
  state.write_register(right, 1, 0x12345678)

  execute_instruction(state, instruction)

  assert state.read_register(dst, 0) == 0x00f000f0
  assert state.read_register(dst, 1) == 0x12345678

def test_execute_bitwise_or():
  dst = IR3Register('r', 0, 0)
  left = IR3Register('r', 1, 0)
  right = IR3Register('r', 2, 0)
  instruction = IR3Instruction(bitset='or.b', dsts=(dst,), srcs=(IR3Source(left), IR3Source(right)))
  state = make_batch(2, RegisterLayout(64))

  state.write_register(left, 0, 0xf0f00000)
  state.write_register(right, 0, 0x00000ff0)
  state.write_register(left, 1, 0x12000000)
  state.write_register(right, 1, 0x00345678)

  execute_instruction(state, instruction)

  assert state.read_register(dst, 0) == 0xf0f00ff0
  assert state.read_register(dst, 1) == 0x12345678

def test_execute_half_bitwise_xor():
  dst, left, right = IR3Register('hr', 0, 0), IR3Register('hr', 1, 0), IR3Register('hr', 2, 0)
  instruction = IR3Instruction('xor.b', (dst,), (IR3Source(left), IR3Source(right)))
  state = make_batch(1, RegisterLayout(64))
  state.write_register(left, 0, 0xff00)
  state.write_register(right, 0, 0x0ff0)

  execute_instruction(state, instruction)

  assert state.read_register(dst, 0) == 0xf0f0

def test_execute_bitwise_not():
  dst = IR3Register('r', 0, 0)
  source = IR3Register('r', 1, 0)
  instruction = IR3Instruction(bitset='not.b', dsts=(dst,), srcs=(IR3Source(source),))
  state = make_batch(2, RegisterLayout(64))

  state.write_register(source, 0, 0x00000000)
  state.write_register(source, 1, 0x12345678)

  execute_instruction(state, instruction)

  assert state.read_register(dst, 0) == 0xffffffff
  assert state.read_register(dst, 1) == 0xedcba987

def test_execute_global_u32_load_store():
  memory = (ctypes.c_uint32 * 4)()
  address = IR3Register('r', 0, 0)
  value = IR3Register('r', 1, 0)
  dst = IR3Register('r', 2, 0)
  checked = []
  state = make_batch(1, RegisterLayout(64), check_range=lambda start, size: checked.append((start, size)))
  base = ctypes.addressof(memory)
  state.write_register(address, 0, base)
  state.write_register(IR3Register('r', 0, 1), 0, base >> 32)
  state.write_register(value, 0, 0x12345678)

  execute_instruction(state, IR3Instruction('stg', (), (IR3Source(address), IR3Source(value)), fields={'TYPE': mesa.TYPE_U32, 'OFF': 4, 'SIZE': 1}))
  execute_instruction(state, IR3Instruction('ldg', (dst,), (IR3Source(address),), fields={'TYPE': mesa.TYPE_U32, 'OFF': 4, 'SIZE': 1}))

  assert memory[1] == 0x12345678
  assert state.read_register(dst, 0) == 0x12345678
  assert checked == [(base + 4, 4), (base + 4, 4)]

def test_execute_global_u8_load():
  memory = (ctypes.c_uint8 * 2)(0xff, 0x80)
  address = IR3Register('r', 0, 0)
  dst = IR3Register('hr', 1, 0)
  checked = []
  state = make_batch(2, RegisterLayout(64), check_range=lambda start, size: checked.append((start, size)))
  base = ctypes.addressof(memory)
  for fiber in range(2):
    state.write_register(address, fiber, base + fiber)
    state.write_register(IR3Register('r', 0, 1), fiber, (base + fiber) >> 32)

  execute_instruction(state, IR3Instruction('ldg', (dst,), (IR3Source(address),), fields={'TYPE': mesa.TYPE_U8, 'OFF': 0, 'SIZE': 1}))

  assert [state.read_register(dst, fiber) for fiber in range(2)] == [0xff, 0x80]
  assert checked == [(base, 2)]

def test_inactive_fiber_does_not_check_global_address():
  memory = (ctypes.c_uint8 * 1)(0x7f)
  address = IR3Register('r', 0, 0)
  destination = IR3Register('hr', 1, 0)
  checked = []
  state = make_batch(2, RegisterLayout(64), check_range=lambda start, size: checked.append((start, size)))
  base = ctypes.addressof(memory)
  state.write_register(address, 0, base)
  state.write_register(IR3Register('r', 0, 1), 0, base >> 32)
  state.write_register(address, 1, 0xffffffff)
  state.write_register(IR3Register('r', 0, 1), 1, 0xffffffff)
  state.waves[0].active_bits = 0b1

  execute_instruction(state, IR3Instruction('ldg', (destination,), (IR3Source(address),), fields={'TYPE': mesa.TYPE_U8, 'OFF': 0, 'SIZE': 1}))

  assert state.read_register(destination, 0) == 0x7f
  assert checked == [(base, 1)]

def test_execute_global_u8_store():
  memory = (ctypes.c_uint8 * 2)()
  address, value = IR3Register('r', 0, 0), IR3Register('hr', 1, 0)
  checked = []
  state = make_batch(2, RegisterLayout(64), check_range=lambda start, size: checked.append((start, size)))
  base = ctypes.addressof(memory)
  for fiber, byte in enumerate((0xab, 0xcd)):
    state.write_register(address, fiber, base + fiber)
    state.write_register(IR3Register('r', 0, 1), fiber, (base + fiber) >> 32)
    state.write_register(value, fiber, byte)

  execute_instruction(state, IR3Instruction('stg', (), (IR3Source(address), IR3Source(value)), fields={'TYPE': mesa.TYPE_U8, 'OFF': 0, 'SIZE': 1}))

  assert list(memory) == [0xab, 0xcd]
  assert checked == [(base, 2)]

@pytest.mark.parametrize('mergedregs', [False, True])
def test_global_checks_scattered_allocations(mergedregs):
  first = (ctypes.c_uint8 * 1)(0x11)
  second = (ctypes.c_uint8 * 1)(0x22)
  first_base, second_base = ctypes.addressof(first), ctypes.addressof(second)
  allocations = ((first_base, 1), (second_base, 1))
  checked = []

  def check_range(start, size):
    checked.append((start, size))
    if not any(base <= start and start + size <= base + length for base, length in allocations):
      raise ValueError('range crosses allocations')

  address, destination = IR3Register('r', 0, 0), IR3Register('hr', 1, 0)
  state = make_batch(2, RegisterLayout(64, mergedregs=mergedregs), check_range=check_range)
  for fiber, base in enumerate((first_base, second_base)):
    state.write_register(address, fiber, base & 0xffffffff)
    state.write_register(IR3Register('r', 0, 1), fiber, base >> 32)

  execute_instruction(state, IR3Instruction('ldg', (destination,), (IR3Source(address),), fields={'TYPE': mesa.TYPE_U8, 'OFF': 0, 'SIZE': 1}))

  assert [state.read_register(destination, fiber) for fiber in range(2)] == [0x11, 0x22]
  assert checked == [(min(first_base, second_base), abs(first_base - second_base) + 1), (first_base, 1), (second_base, 1)]

@pytest.mark.parametrize('mergedregs', [False, True])
def test_global_bounds_rejects_hole_before_memory_runner(mergedregs):
  memory = (ctypes.c_uint8 * 1)(0x42)
  base = ctypes.addressof(memory)
  hole = base + 0x1000
  checked = []

  def check_range(start, size):
    checked.append((start, size))
    if start != base or size != 1: raise ValueError('unmapped hole')

  address, destination = IR3Register('r', 0, 0), IR3Register('hr', 1, 0)
  state = make_batch(2, RegisterLayout(64, mergedregs=mergedregs), check_range=check_range)
  for fiber, pointer in enumerate((base, hole)):
    state.write_register(address, fiber, pointer & 0xffffffff)
    state.write_register(IR3Register('r', 0, 1), fiber, pointer >> 32)
    state.write_register(destination, fiber, 0x77)

  with pytest.raises(ValueError, match='fiber 1') as error:
    execute_instruction(state, IR3Instruction('ldg', (destination,), (IR3Source(address),), fields={'TYPE': mesa.TYPE_U8, 'OFF': 0, 'SIZE': 1}))
  assert error.value.__notes__ == ['IR3 ldg at PC 0']

  assert checked == [(base, hole - base + 1), (base, 1), (hole, 1)]
  assert memory[0] == 0x42
  assert [state.read_register(destination, fiber) for fiber in range(2)] == [0x77, 0x77]

@pytest.mark.parametrize('mergedregs', [False, True])
def test_global_bounds_ignores_inactive_invalid_lane(mergedregs):
  memory = (ctypes.c_uint8 * 1)(0x7f)
  base = ctypes.addressof(memory)
  checked = []
  state = make_batch(2, RegisterLayout(64, mergedregs=mergedregs),
                    check_range=lambda start, size: checked.append((start, size)))
  address, destination = IR3Register('r', 0, 0), IR3Register('hr', 1, 0)
  state.write_register(address, 0, base & 0xffffffff)
  state.write_register(IR3Register('r', 0, 1), 0, base >> 32)
  state.write_register(address, 1, 0)
  state.write_register(IR3Register('r', 0, 1), 1, 0)
  state.write_register(destination, 1, 0x66)
  state.waves[0].active_bits = 0b1

  execute_instruction(state, IR3Instruction('ldg', (destination,), (IR3Source(address),), fields={'TYPE': mesa.TYPE_U8, 'OFF': 0, 'SIZE': 1}))

  assert checked == [(base, 1)]
  assert state.read_register(destination, 0) == 0x7f
  assert state.read_register(destination, 1) == 0x66

def test_global_bounds_rejects_signed_offset_underflow():
  checked = []

  def check_range(start, size):
    checked.append((start, size))
    if start < 0: raise ValueError('negative address')

  address, destination = IR3Register('r', 0, 0), IR3Register('hr', 1, 0)
  state = make_batch(1, RegisterLayout(64), check_range=check_range)
  state.write_register(address, 0, 0)
  state.write_register(IR3Register('r', 0, 1), 0, 0)
  state.write_register(destination, 0, 0x66)

  with pytest.raises(ValueError, match='offset=-0x1'):
    execute_instruction(state, IR3Instruction('ldg', (destination,), (IR3Source(address),), fields={'TYPE': mesa.TYPE_U8, 'OFF': -1, 'SIZE': 1}))

  # Host arithmetic proves the address invalid before allocation validation.
  assert checked == []
  assert state.read_register(destination, 0) == 0x66

@pytest.mark.parametrize('mergedregs', [False, True])
def test_global_bounds_rejects_uint64_tail_overflow(mergedregs):
  checked = []

  def check_range(start, size):
    checked.append((start, size))
    if start < 0 or start + size > 1 << 64: raise ValueError('outside uint64 address space')

  address, destination = IR3Register('r', 0, 0), IR3Register('hr', 1, 0)
  state = make_batch(1, RegisterLayout(64, mergedregs=mergedregs), check_range=check_range)
  state.write_register(address, 0, 0xffffffff)
  state.write_register(IR3Register('r', 0, 1), 0, 0xffffffff)
  state.write_register(destination, 0, 0x66)

  with pytest.raises(ValueError, match='fiber 0') as error:
    execute_instruction(state, IR3Instruction('ldg', (destination,), (IR3Source(address),), fields={'TYPE': mesa.TYPE_U16, 'OFF': 0, 'SIZE': 1}))
  assert error.value.__notes__ == ['IR3 ldg at PC 0']

  # Host arithmetic proves the address invalid before allocation validation.
  assert checked == []
  assert state.read_register(destination, 0) == 0x66

@pytest.mark.parametrize('mergedregs', [False, True])
@pytest.mark.parametrize('data_type', [mesa.TYPE_F16, mesa.TYPE_U16])
def test_execute_global_half_memory_preserves_raw_bits_across_register_boundary(mergedregs, data_type):
  memory = (ctypes.c_uint8 * 8)(*([0xcc] * 8))
  address = IR3Register('r', 0, 3)
  value = IR3Register('hr', 4, 3)
  destination = IR3Register('hr', 8, 3)
  checked = []
  state = make_batch(1, RegisterLayout(64, mergedregs=mergedregs),
                    check_range=lambda start, size: checked.append((start, size)))
  base = ctypes.addressof(memory) + 1
  state.write_register(address, 0, base & 0xffffffff)
  state.write_register(IR3Register('r', 1, 0), 0, base >> 32)
  state.write_register(value, 0, 0x8000)       # f16 -0, preserved as bits
  state.write_register(IR3Register('hr', 5, 0), 0, 0x7e01)  # f16 NaN payload, preserved as bits

  execute_instruction(state, IR3Instruction('stg', (), (IR3Source(address), IR3Source(value)), fields={'TYPE': data_type, 'OFF': -1, 'SIZE': 2}))
  execute_instruction(state, IR3Instruction('ldg', (destination,), (IR3Source(address),), fields={'TYPE': data_type, 'OFF': -1, 'SIZE': 2}))

  assert list(memory) == [0x00, 0x80, 0x01, 0x7e, 0xcc, 0xcc, 0xcc, 0xcc]
  assert state.read_register(destination, 0) == 0x8000
  assert state.read_register(IR3Register('hr', 9, 0), 0) == 0x7e01
  assert checked == [(base - 1, 4), (base - 1, 4)]

@pytest.mark.parametrize('data_type', [mesa.TYPE_F16, mesa.TYPE_U16])
def test_execute_global_half_memory_honors_predication(data_type):
  memory = (ctypes.c_uint8 * 2)(0xaa, 0xbb)
  address = IR3Register('r', 0, 0)
  value = IR3Register('hr', 1, 0)
  destination = IR3Register('hr', 2, 0)
  checked = []
  state = make_batch(2, RegisterLayout(64), check_range=lambda start, size: checked.append((start, size)))
  base = ctypes.addressof(memory)
  state.write_register(address, 0, base)
  state.write_register(IR3Register('r', 0, 1), 0, base >> 32)
  state.write_register(address, 1, 0xffffffff)
  state.write_register(IR3Register('r', 0, 1), 1, 0xffffffff)
  state.write_register(value, 0, 0x8000)
  state.write_register(value, 1, 0x1234)
  state.write_register(destination, 0, 0x1111)
  state.write_register(destination, 1, 0x2222)
  state.waves[0].active_bits = 0b1

  execute_instruction(state, IR3Instruction('stg', (), (IR3Source(address), IR3Source(value)), fields={'TYPE': data_type, 'OFF': 0, 'SIZE': 1}))
  execute_instruction(state, IR3Instruction('ldg', (destination,), (IR3Source(address),), fields={'TYPE': data_type, 'OFF': 0, 'SIZE': 1}))

  assert list(memory) == [0x00, 0x80]
  assert [state.read_register(destination, fiber) for fiber in range(2)] == [0x8000, 0x2222]
  assert checked == [(base, 2), (base, 2)]

@pytest.mark.parametrize('mergedregs', [False, True])
def test_multi_component_memory_crosses_register_boundary_with_signed_offset(mergedregs):
  memory = (ctypes.c_uint8 * 3)(0, 0, 0)
  address = IR3Register('r', 0, 3)  # r0.w; the implied high word is r1.x.
  value = IR3Register('hr', 4, 3)   # hr4.w, then hr5.x.
  destination = IR3Register('hr', 8, 3)  # hr8.w, then hr9.x.
  checked = []
  state = make_batch(1, RegisterLayout(64, mergedregs=mergedregs),
                    check_range=lambda start, size: checked.append((start, size)))
  base = ctypes.addressof(memory) + 1
  state.write_register(address, 0, base & 0xffffffff)
  state.write_register(IR3Register('r', 1, 0), 0, base >> 32)
  state.write_register(value, 0, 0x11)
  state.write_register(IR3Register('hr', 5, 0), 0, 0x22)

  execute_instruction(state, IR3Instruction('stg', (), (IR3Source(address), IR3Source(value)), fields={'TYPE': mesa.TYPE_U8, 'OFF': -1, 'SIZE': 2}))
  execute_instruction(state, IR3Instruction('ldg', (destination,), (IR3Source(address),), fields={'TYPE': mesa.TYPE_U8, 'OFF': -1, 'SIZE': 2}))

  assert list(memory) == [0x11, 0x22, 0]
  assert state.read_register(destination, 0) == 0x11
  assert state.read_register(IR3Register('hr', 9, 0), 0) == 0x22
  assert checked == [(base - 1, 2), (base - 1, 2)]

@pytest.mark.parametrize('mergedregs', [False, True])
@pytest.mark.parametrize('per_wave', [False, True])
@pytest.mark.parametrize('wave_size', [64, 128])
def test_execute_private_u32_roundtrip_uses_register_address(mergedregs, per_wave, wave_size):
  per_item = 512
  per_sp = per_item * 128 * 16
  backing = (ctypes.c_uint8 * per_sp)()
  base = ctypes.addressof(backing)
  checked = []
  private = PrivateMemory(base, per_item, per_sp, per_wave)
  state = make_batch(wave_size, RegisterLayout(wave_size, mergedregs=mergedregs),
                    check_range=lambda start, size: checked.append((start, size)), private_memory=private)
  address, value, destination = IR3Register('r', 0, 3), IR3Register('r', 1, 1), IR3Register('r', 2, 0)
  values = tuple(0x10000000 | fiber for fiber in range(wave_size))
  for fiber, value_bits in enumerate(values):
    state.write_register(address, fiber, 5)
    state.write_register(value, fiber, value_bits)

  execute_instruction(state, IR3Instruction('stp', (), (IR3Source(address), IR3Source(value)), fields={'TYPE': mesa.TYPE_U32, 'OFF': -1, 'SIZE': 1}))
  execute_instruction(state, IR3Instruction('ldp', (destination,), (IR3Source(address),), fields={'TYPE': mesa.TYPE_U32, 'OFF': -1, 'SIZE': 1}))

  assert [state.read_register(destination, fiber) for fiber in range(wave_size)] == list(values)
  selected = (0, 1, 4, wave_size - 1)
  for fiber in selected:
    # Independent expected offsets for logical byte offset 4, not the
    # implementation's mapping method.
    physical = ((fiber * 4) + 512 if per_wave else
                4 + 512 * ((fiber % 4) + 64 * (fiber // 4)))
    assert bytes(backing[physical:physical + 4]) == values[fiber].to_bytes(4, 'little')
  assert checked == [(base, per_sp), (base, per_sp)]

def test_private_operations_use_each_waves_backing():
  per_item, per_sp = 512, 512 * 128 * 16
  backing1 = (ctypes.c_uint8 * per_sp)()
  backing2 = (ctypes.c_uint8 * per_sp)()
  private1 = PrivateMemory(ctypes.addressof(backing1), per_item, per_sp, False)
  private2 = PrivateMemory(ctypes.addressof(backing2), per_item, per_sp, False)
  layout = RegisterLayout(64)
  address, full_value = IR3Register('r', 0, 0), IR3Register('r', 1, 0)
  half_value = IR3Register('hr', 1, 0)
  u32_1 = IR3Instruction('stp', (), (IR3Source(address), IR3Source(full_value)), fields={'TYPE': mesa.TYPE_U32, 'OFF': 0, 'SIZE': 1})
  u32_2 = IR3Instruction('stp', (), (IR3Source(address), IR3Source(full_value)), fields={'TYPE': mesa.TYPE_U32, 'OFF': 0, 'SIZE': 1})
  u16 = IR3Instruction('stp', (), (IR3Source(address), IR3Source(half_value)), fields={'TYPE': mesa.TYPE_U16, 'OFF': 0, 'SIZE': 1})

  state1 = make_batch(1, layout, private_memory=private1)
  state1.write_register(address, 0, 0)
  state1.write_register(full_value, 0, 0x11223344)
  execute_instruction(state1, u32_1)
  state2 = make_batch(1, layout, private_memory=private2)
  state2.write_register(address, 0, 0)
  state2.write_register(full_value, 0, 0xaabbccdd)
  execute_instruction(state2, u32_2)
  assert bytes(backing1[:4]) == bytes.fromhex('44332211')
  assert bytes(backing2[:4]) == bytes.fromhex('ddccbbaa')
  state1.write_register(half_value, 0, 0x7788)
  execute_instruction(state1, u16)
  assert bytes(backing1[:4]) == bytes.fromhex('88772211')
  assert bytes(backing2[:4]) == bytes.fromhex('ddccbbaa')

@pytest.mark.parametrize('per_wave', [False, True])
def test_execute_private_u16_roundtrip_preserves_raw_half_bits(per_wave):
  per_item, per_sp = 512, 512 * 128 * 16
  backing = (ctypes.c_uint8 * per_sp)()
  private = PrivateMemory(ctypes.addressof(backing), per_item, per_sp, per_wave)
  state = make_batch(2, RegisterLayout(64), private_memory=private)
  address, value, destination = IR3Register('r', 0, 0), IR3Register('hr', 1, 0), IR3Register('hr', 2, 0)
  values = (0x8001, 0x7e01)
  for fiber, value_bits in enumerate(values):
    state.write_register(address, fiber, 4)
    state.write_register(value, fiber, value_bits)

  execute_instruction(state, IR3Instruction('stp', (), (IR3Source(address), IR3Source(value)), fields={'TYPE': mesa.TYPE_U16, 'OFF': 0, 'SIZE': 1}))
  execute_instruction(state, IR3Instruction('ldp', (destination,), (IR3Source(address),), fields={'TYPE': mesa.TYPE_U16, 'OFF': 0, 'SIZE': 1}))

  assert [state.read_register(destination, fiber) for fiber in range(2)] == list(values)

def test_execute_private_vector_maps_bytes_across_dword_in_per_fiber_layout():
  per_item, per_sp = 512, 512 * 128 * 16
  backing = (ctypes.c_uint8 * per_sp)(*([0xcc] * per_sp))
  private = PrivateMemory(ctypes.addressof(backing), per_item, per_sp, False)
  state = make_batch(1, RegisterLayout(64), private_memory=private)
  address, value, destination = IR3Register('r', 0, 0), IR3Register('hr', 1, 0), IR3Register('hr', 2, 0)
  state.write_register(address, 0, 1)
  for component, value_bits in enumerate((0x11, 0x22, 0x33, 0x44)):
    state.write_register(IR3Register('hr', 1, component), 0, value_bits)

  execute_instruction(state, IR3Instruction('stp', (), (IR3Source(address), IR3Source(value)), fields={'TYPE': mesa.TYPE_U8, 'OFF': 0, 'SIZE': 4}))
  execute_instruction(state, IR3Instruction('ldp', (destination,), (IR3Source(address),), fields={'TYPE': mesa.TYPE_U8, 'OFF': 0, 'SIZE': 4}))

  assert list(backing[1:5]) == [0x11, 0x22, 0x33, 0x44]
  assert [state.read_register(IR3Register('hr', 2, component), 0) for component in range(4)] == [0x11, 0x22, 0x33, 0x44]

def test_execute_private_vector_rejects_per_wave_dword_straddle_before_native_access():
  per_item, per_sp = 512, 512 * 128 * 16
  backing = (ctypes.c_uint8 * per_sp)(*([0xcc] * per_sp))
  private = PrivateMemory(ctypes.addressof(backing), per_item, per_sp, True)
  state = make_batch(1, RegisterLayout(64), private_memory=private)
  address, value = IR3Register('r', 0, 0), IR3Register('hr', 1, 0)
  state.write_register(address, 0, 1)
  with pytest.raises(NotImplementedError, match='crosses a dword'):
    execute_instruction(state, IR3Instruction('stp', (), (IR3Source(address), IR3Source(value)), fields={'TYPE': mesa.TYPE_U8, 'OFF': 0, 'SIZE': 4}))
  assert list(backing[:8]) == [0xcc] * 8

def test_execute_private_load_reads_address_before_overlapping_vector_writeback():
  per_item, per_sp = 512, 512 * 128 * 16
  backing = (ctypes.c_uint8 * per_sp)(*([0xcc] * per_sp))
  backing[:4] = [0x10, 0x20, 0x30, 0x40]
  private = PrivateMemory(ctypes.addressof(backing), per_item, per_sp, False)
  state = make_batch(1, RegisterLayout(64, mergedregs=True), private_memory=private)
  address = IR3Register('r', 0, 0)
  destination = IR3Register('hr', 0, 0)
  state.write_register(address, 0, 0)

  execute_instruction(state, IR3Instruction('ldp', (destination,), (IR3Source(address),), fields={'TYPE': mesa.TYPE_U8, 'OFF': 0, 'SIZE': 4}))

  assert [state.read_register(IR3Register('hr', 0, component), 0) for component in range(4)] == [0x10, 0x20, 0x30, 0x40]

def test_private_memory_wave_slots_and_owner_checks_are_independent():
  per_item, per_sp = 512, 512 * 128 * 16
  backing = (ctypes.c_uint8 * per_sp)()
  base = ctypes.addressof(backing)
  private = PrivateMemory(base, per_item, per_sp, False)
  checked = []
  address, value = IR3Register('r', 0, 0), IR3Register('r', 1, 0)
  state = make_batch(1, RegisterLayout(64), check_range=lambda start, size: checked.append((start, size)),
                     private_memory=private, group_capacity=2, local_memory_size=1)
  for slot, value_bits in enumerate((0x11223344, 0xaabbccdd)):
    for index, wave in enumerate(state.waves): wave.active_bits = int(index == slot)
    state.write_register(address, slot, 0)
    state.write_register(value, slot, value_bits)
    execute_instruction(state, IR3Instruction('stp', (), (IR3Source(address), IR3Source(value)),
      fields={'TYPE': mesa.TYPE_U32, 'OFF': 0, 'SIZE': 1}))

  for wave_id, value_bits in enumerate((0x11223344, 0xaabbccdd)):
    physical = 512 * 4 * wave_id  # fiber 0, logical offset 0, per-fiber layout
    assert bytes(backing[physical:physical + 4]) == value_bits.to_bytes(4, 'little')
  assert checked == [(base, per_sp), (base, per_sp)]

@pytest.mark.parametrize('per_wave', [False, True])
def test_private_memory_survives_workgroup_barrier_across_wave_slots(per_wave):
  per_item, per_sp = 512, 512 * 128 * 16
  backing = (ctypes.c_uint8 * per_sp)()
  private = PrivateMemory(ctypes.addressof(backing), per_item, per_sp, per_wave)
  address, value, destination = IR3Register('r', 0, 0), IR3Register('r', 1, 0), IR3Register('r', 2, 0)
  instructions = [
    IR3Instruction('stp', (), (IR3Source(address), IR3Source(value)), fields={'TYPE': mesa.TYPE_U32, 'OFF': 0, 'SIZE': 1}),
    IR3Instruction('bar', (), (), fields={'G': True}),
    IR3Instruction('ldp', (destination,), (IR3Source(address),), fields={'TYPE': mesa.TYPE_U32, 'OFF': 0, 'SIZE': 1}),
    IR3Instruction('end', (), ()),
  ]
  state = make_batch(65, RegisterLayout(64), private_memory=private, local_memory_size=1)
  expected = [0x11223344] * 64 + [0xaabbccdd]
  for fiber, value_bits in enumerate(expected):
    state.write_register(address, fiber, 0)
    state.write_register(value, fiber, value_bits)
  IR3Program(instructions).execute(state)
  assert [state.read_register(destination, fiber) for fiber in range(65)] == expected

def test_private_memory_owner_is_checked_for_each_instruction():
  per_item, per_sp = 512, 512 * 128 * 16
  backing = (ctypes.c_uint8 * per_sp)()
  private = PrivateMemory(ctypes.addressof(backing), per_item, per_sp, False)
  checks = []

  def check_owner(start, size):
    checks.append((start, size))
    if len(checks) == 2: raise ValueError('private owner was freed')

  state = make_batch(1, RegisterLayout(64), check_range=check_owner, private_memory=private)
  address, value = IR3Register('r', 0, 0), IR3Register('r', 1, 0)
  state.write_register(address, 0, 0)
  state.write_register(value, 0, 0x12345678)
  instruction = IR3Instruction('stp', (), (IR3Source(address), IR3Source(value)), fields={'TYPE': mesa.TYPE_U32, 'OFF': 0, 'SIZE': 1})
  execute_instruction(state, instruction)
  with pytest.raises(ValueError, match='private owner was freed'):
    execute_instruction(state, instruction)
  assert checks == [(private.base, private.per_sp), (private.base, private.per_sp)]

def test_private_memory_rejects_invalid_backing_and_wave_without_native_access():
  backing = (ctypes.c_uint8 * 8)(*([0xcc] * 8))
  private = PrivateMemory(ctypes.addressof(backing), 512, 8, False)
  state = make_batch(2, RegisterLayout(64), private_memory=private)
  address, value = IR3Register('r', 0, 0), IR3Register('r', 1, 0)
  for fiber in range(2):
    state.write_register(address, fiber, 0)
    state.write_register(value, fiber, 0x12345678)
  state.waves[0].active_bits = 0b1
  execute_instruction(state, IR3Instruction('stp', (), (IR3Source(address), IR3Source(value)), fields={'TYPE': mesa.TYPE_U32, 'OFF': 0, 'SIZE': 1}))
  assert bytes(backing[:4]) == bytes.fromhex('78563412')

  state.waves[0].active_bits = 0b11
  with pytest.raises(ValueError, match='outside per-SP'):
    execute_instruction(state, IR3Instruction('stp', (), (IR3Source(address), IR3Source(value)), fields={'TYPE': mesa.TYPE_U32, 'OFF': 0, 'SIZE': 1}))
  assert bytes(backing[4:]) == bytes.fromhex('cccccccc')
  with pytest.raises(ValueError, match='private memory wave'):
    make_batch(1, RegisterLayout(64), private_memory=private, group_capacity=17, local_memory_size=1).private_offsets

  def unexpected_owner_check(_start, _size): raise AssertionError('inactive private instruction checked owner')
  inactive = make_batch(1, RegisterLayout(64), check_range=unexpected_owner_check, private_memory=private)
  inactive.waves[0].active_bits = 0
  execute_instruction(inactive, IR3Instruction('stp', (), (IR3Source(address), IR3Source(value)), fields={'TYPE': mesa.TYPE_U32, 'OFF': 0,
    'SIZE': 1}))

def test_execute_repeat_advances_selected_registers():
  dst = IR3Register('r', 0, 3)
  advancing = IR3Register('r', 2, 3)
  fixed = IR3Register('r', 4, 0)
  instruction = IR3Instruction(bitset='add.f', dsts=(dst,), srcs=(IR3Source(advancing, repeat=True), IR3Source(fixed)), fields={'REPEAT': 1})
  state = make_batch(1, RegisterLayout(64))

  state.write_register(advancing, 0, f32_bits(1.0))
  state.write_register(IR3Register('r', 3, 0), 0, f32_bits(2.0))
  for value in (10.0, 20.0):
    state.write_register(fixed, 0, f32_bits(value))
    execute_instruction(state, instruction)
    assert state.read_register(dst, 0) == f32_bits(value + 1.0)
    assert state.read_register(IR3Register('r', 1, 0), 0) == f32_bits(value + 2.0)

@pytest.mark.parametrize('mergedregs', [False, True])
def test_workgroup_barrier_shares_local_memory(mergedregs):
  predicate = IR3Register('p', 0, 0)
  address, value, result = IR3Register('r', 0, 0), IR3Register('r', 1, 0), IR3Register('r', 2, 0)
  instructions = [
    IR3Instruction('brao', (), (IR3Source(predicate), IR3Source(predicate), IR3Source(2))),
    IR3Instruction('stl', (), (IR3Source(address), IR3Source(value)), fields={'TYPE': mesa.TYPE_U32, 'OFF': 0, 'SIZE': 1}),
    IR3Instruction('bar', (), (), fields={'G': True}),
    IR3Instruction('ldl', (result,), (IR3Source(address),), fields={'TYPE': mesa.TYPE_U32, 'OFF': 0, 'SIZE': 1}),
    IR3Instruction('end', (), ()),
  ]
  state = make_batch(65, RegisterLayout(64, mergedregs=mergedregs), local_memory_size=256)
  for fiber in range(65):
    state.write_register(predicate, fiber, fiber == 64)
    state.write_register(address, fiber, fiber % 64 * 4)
    state.write_register(value, fiber, 0x12345678)
  IR3Program(instructions).execute(state)
  assert [state.read_register(result, fiber) for fiber in range(65)] == [0x12345678] * 65

@pytest.mark.parametrize('capacity', [1, 2])
def test_dispatch_splits_workgroups_into_waves(capacity, completed_batches, monkeypatch):
  monkeypatch.setattr('test.mockgpu.qcom.emu._EXECUTION_BATCH_LANES', 65 * capacity)
  Dispatch(Shader(code=bytes.fromhex('0000000000000003'), layout=RegisterLayout(64)), (2, 1, 1), (65, 1, 1)).execute()
  assert len(completed_batches) == 2 // capacity
  for batch in completed_batches:
    assert len(batch.workgroups) == capacity
    assert batch.wave_size == 64
    assert [(wave.first, wave.fiber_count) for wave in batch.waves] == [
      (group * 65 + first, count) for group in range(capacity) for first, count in ((0, 64), (64, 1))]

@pytest.mark.parametrize('groups', [(0, 1, 1), (1, 0, 1), (1, 1, 0)])
def test_empty_dispatch_does_not_execute(groups, completed_batches):
  code = bytes.fromhex('0000000000c02c200000000000000003')  # mov.u32u32 r0.x, c0.x; end
  Dispatch(Shader(code, RegisterLayout(64)), groups, (65, 1, 1)).execute()
  assert not completed_batches

def test_dispatch_construction_does_not_execute():
  assert Dispatch(Shader(code=b'', layout=RegisterLayout(64)), (1, 1, 1), (64, 0, 1)).local_size == (64, 0, 1)

def test_layout_construction_is_data_only():
  assert RegisterLayout(32).wave_size == 32

@pytest.mark.parametrize('overrides, error', [
  ({'local_size': (1, 1)}, 'local size'),
  ({'workgroup_count': (1, 1, 1, 1)}, 'workgroup count'),
  ({'workgroup_count': (-1, 1, 1)}, 'workgroup count'),
  ({'constants': (0,) * 1025}, 'constant words'),
  ({'workgroup_size_constant': -1}, 'workgroup-size constant'),
  ({'workgroup_size_constant': 1022}, 'workgroup-size constant'),
  ({'local_memory_size': -1}, 'local memory size'),
  ({'local_id_register': 61}, 'register number'),
  ({'workgroup_id_register': 64}, 'register number'),
])
def test_dispatch_construction_does_not_prepare(overrides, error, monkeypatch):
  def unexpected_decode(code): raise AssertionError('decoded an invalid dispatch')
  def unexpected_allocation(*args, **kwargs): raise AssertionError('allocated an invalid dispatch')
  monkeypatch.setattr('test.mockgpu.qcom.emu.decode_ir3', unexpected_decode)
  monkeypatch.setattr('test.mockgpu.qcom.emu.Buffer', unexpected_allocation)
  inputs = {'workgroup_count': (1, 1, 1), 'local_size': (1, 1, 1), **overrides}
  dimensions = {name: inputs.pop(name) for name in ('workgroup_count', 'local_size')}
  dispatch = Dispatch(Shader(code=b'', layout=RegisterLayout(64), **inputs), **dimensions)
  for name, value in inputs.items(): assert getattr(dispatch.shader, name) == value
  for name, value in dimensions.items(): assert getattr(dispatch, name) == value

def test_dispatch_initializes_unloaded_constants(monkeypatch):
  buffer = Buffer('CPU', 1024, dtypes.uint32).ensure_allocated()
  raw = buffer.as_memoryview(allow_zero_copy=True)
  raw[:] = b'\xa5' * raw.nbytes
  monkeypatch.setattr(qcom_emu, 'Buffer', lambda *args: buffer)
  dispatch = Dispatch(Shader(code=b'', layout=RegisterLayout(64), constants=(7, 11), workgroup_size_constant=4), (1, 1, 1), (1, 1, 1))
  words = tuple(dispatch.constant_buf.as_memoryview(allow_zero_copy=True).cast('I'))
  assert words == (7, 11, 0, 0, 1, 1, 1) + (0,) * (1024 - 7)

def test_dispatch_prepares_shared_inputs_once(monkeypatch, completed_batches):
  IR3Program.from_binary.cache_clear()
  decoded = []
  def decode(code):
    decoded.append(code)
    return decode_ir3(code)
  monkeypatch.setattr('test.mockgpu.qcom.emu.decode_ir3', decode)
  code = bytes.fromhex('0000000000c02c200000000000000003')  # mov.u32u32 r0.x, c0.x; end
  dispatch = Dispatch(Shader(code=code, layout=RegisterLayout(64), constants=(7,)), (2, 1, 1), (65, 1, 1))
  assert not decoded
  program, constants = dispatch.program, dispatch.constant_buf
  for name, value in (('shader', Shader(bytes.fromhex('0000000000000003'), RegisterLayout(128), constants=(9,))),
                      ('workgroup_count', (1, 1, 1)), ('local_size', (1, 1, 1))):
    with pytest.raises(FrozenInstanceError): setattr(dispatch, name, value)
  def check_range(address, size): pass
  for _ in range(2): dispatch.execute(check_range)
  assert completed_batches
  assert decoded == [code]
  assert dispatch.program is program
  assert dispatch.constant_buf is constants
  for batch in completed_batches:
    assert batch.buffers['c'] is constants
    assert batch.check_range is check_range
    assert all(batch.read_register(IR3Register('r', 0, 0), fiber) == 7 for fiber in range(batch.fiber_count))

def test_dispatch_loads_constants_into_every_wave(completed_batches):
  Dispatch(
    Shader(
      code=bytes.fromhex('0000000000000003'),
      layout=RegisterLayout(64),
      constants=(0x12345678, 0x9abcdef0),
    ), (1, 1, 1), (65, 1, 1)).execute()
  batch, = completed_batches
  assert len(batch.waves) == 2
  assert batch.read_c(IR3Register('c', 0, 0)) == 0x12345678
  assert batch.read_c(IR3Register('c', 0, 1)) == 0x9abcdef0

@pytest.mark.parametrize('wave_size', [64, 128])
@pytest.mark.parametrize('mergedregs', [False, True])
@pytest.mark.parametrize('constant_demotion', [False, True])
def test_dispatch_shares_inputs_but_isolates_concurrent_waves(wave_size, mergedregs, constant_demotion, completed_batches, monkeypatch):
  # Reuse storage across groups while preserving each group's hardware-wave boundaries.
  monkeypatch.setattr('test.mockgpu.qcom.emu._EXECUTION_BATCH_LANES', 1)
  # mov.u32u32 r0.x, c0.x; end. Constants must be ready before the first wave runs.
  code = bytes.fromhex('0000000000c02c200000000000000003')
  local_size = (wave_size + 1, 1, 1)
  dispatch = Dispatch(
    Shader(
      code=code,
      layout=RegisterLayout(wave_size, mergedregs, constant_demotion),
      constants=(11, -1, 7, 8, 9),
      workgroup_size_constant=2,
    ), (2, 1, 1), local_size)
  dispatch.execute()
  groups = completed_batches
  assert len(groups) == 2 and groups[0] is groups[1]
  state = groups[0]
  waves = [wave for batch in groups for wave in batch.waves]
  assert [wave.fiber_count for wave in waves] == [wave_size, 1, wave_size, 1]
  assert state.layout is dispatch.shader.layout
  assert state.layout == RegisterLayout(wave_size, mergedregs, constant_demotion)
  assert state.buffers['c'] is dispatch.constant_buf
  assert tuple(state.read_c(IR3Register('c', index // 4, index % 4)) for index in range(5)) == (11, 0xffffffff, *local_size)
  assert all(state.read_register(IR3Register('r', 0, 0), fiber) == 11 for fiber in range(state.fiber_count))
  with pytest.raises(TypeError, match='read-only'): state._views['c'][0] = 99
  waves = state.waves
  waves[0].predicate_bits = 0
  assert all(wave.predicate_bits == (1 << wave_size) - 1 for wave in waves[1:])
  state.write_register(IR3Register('r', 0, 0), 0, 99)
  assert all(state.read_register(IR3Register('r', 0, 0), wave.first) == 11 for wave in waves[1:])
  waves[0].active_bits = 0
  assert all(wave.active_bits == (1 << wave.fiber_count) - 1 for wave in waves[1:])

  assert groups[0].local_memory is groups[1].local_memory

def test_separate_dispatches_keep_separate_constants(completed_batches):
  code = bytes.fromhex('0000000000c02c200000000000000003')
  Dispatch(Shader(code=code, layout=RegisterLayout(64), constants=(7,)), (1, 1, 1), (1, 1, 1)).execute()
  first, = completed_batches
  completed_batches.clear()
  Dispatch(Shader(code=code, layout=RegisterLayout(64), constants=(9,)), (1, 1, 1), (1, 1, 1)).execute()
  second, = completed_batches
  assert first.buffers['c'] is not second.buffers['c']
  for group, expected in ((first, 7), (second, 9)):
    assert group.read_c(IR3Register('c', 0, 0)) == expected
    assert group.read_register(IR3Register('r', 0, 0), 0) == expected

def test_dispatch_initializes_local_identifiers_across_waves(completed_batches):
  Dispatch(Shader(code=bytes.fromhex('0000000000000003'), layout=RegisterLayout(64), local_id_register=5), (1, 1, 1), (4, 3, 6)).execute()
  batch, = completed_batches
  assert tuple(batch.read_register(IR3Register('r', 5, component), 0) for component in range(3)) == (0, 0, 0)
  assert tuple(batch.read_register(IR3Register('r', 5, component), 63) for component in range(3)) == (3, 0, 5)
  assert tuple(batch.read_register(IR3Register('r', 5, component), 64) for component in range(3)) == (0, 1, 5)

def test_dispatch_initializes_workgroup_identifiers(monkeypatch):
  monkeypatch.setattr('test.mockgpu.qcom.emu._EXECUTION_BATCH_LANES', 1)
  observed = []
  original = IR3Program.execute
  def execute(program, batch):
    group_id = tuple(batch.read_register(IR3Register('r', 6, component), 0) for component in range(3))
    for wave in batch.waves:
      assert wave.pc == 0 and not wave.done and wave.active_bits == (1 << wave.fiber_count) - 1
      assert not wave.parked and wave.predicate_bits == (1 << batch.wave_size) - 1
      for fiber in range(wave.fiber_count):
        assert tuple(batch.read_register(IR3Register('r', 6, component), wave.first + fiber) for component in range(3)) == group_id
    original(program, batch)
    observed.append(group_id)
    for wave in batch.waves:
      wave.active_bits = 0
      wave.parked[1] = 1
      wave.predicate_bits = 0
  monkeypatch.setattr(IR3Program, 'execute', execute)
  Dispatch(Shader(code=bytes.fromhex('0000000000000003'), layout=RegisterLayout(64), workgroup_id_register=6), (2, 2, 1), (65, 1, 1)).execute()
  assert observed == [(0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 0)]

def test_dispatch_initializes_workgroup_size_constant(completed_batches):
  Dispatch(
    Shader(
      code=bytes.fromhex('0000000000000003'),
      layout=RegisterLayout(64),
      constants=(0,) * 11,
      workgroup_size_constant=8,
    ), (1, 1, 1), (65, 3, 2)).execute()
  batch, = completed_batches
  assert tuple(batch.read_c(IR3Register('c', index // 4, index % 4)) for index in range(8, 11)) == (65, 3, 2)

def test_execute_dispatch_releases_completed_workgroups(monkeypatch):
  monkeypatch.setattr('test.mockgpu.qcom.emu._EXECUTION_BATCH_LANES', 8)
  code = bytes.fromhex('0000000000c02c200000000000000003')  # mov.u32u32 r0.x, c0.x; end
  completed_refs: list[weakref.ReferenceType[WorkgroupBatch]] = []
  local_memory_refs: list[weakref.ReferenceType[Buffer]] = []
  live_counts: list[int] = []
  local_memory_live_counts: list[int] = []
  observed: list[tuple[tuple[int, int, int], int | None]] = []
  original_execute = IR3Program.execute

  def execute_and_observe(program, workgroup):
    original_execute(program, workgroup)
    completed_refs.append(weakref.ref(workgroup))
    local_memory_refs.append(weakref.ref(workgroup.local_memory))
    live_counts.append(len({id(reference()) for reference in completed_refs if reference() is not None}))
    local_memory_live_counts.append(len({id(reference()) for reference in local_memory_refs if reference() is not None}))
    group = tuple(workgroup.read_register(IR3Register('r', 1, component), 0) for component in range(3))
    observed.append((group, workgroup.read_register(IR3Register('r', 0, 0), 0)))

  monkeypatch.setattr(IR3Program, 'execute', execute_and_observe)
  Dispatch(Shader(code=code, layout=RegisterLayout(64), constants=(7,), workgroup_id_register=1), (32, 1, 1), (1, 1, 1)).execute()
  gc.collect()

  assert observed == [((x, 0, 0), 7) for x in range(0, 32, 8)]
  assert max(live_counts) <= 2
  assert max(local_memory_live_counts) <= 2
  assert all(reference() is None for reference in completed_refs)
  assert all(reference() is None for reference in local_memory_refs)

def test_wave_starts_with_all_fibers_active():
  wave = make_batch(3, RegisterLayout(64))
  assert wave.waves[0].pc == 0
  assert wave.waves[0].active_bits == 0b111
  assert wave.waves[0].parked == {}
  assert not wave.waves[0].done

def test_inactive_fiber_cannot_write_register():
  dst = IR3Register('r', 0, 0)
  left = IR3Register('r', 1, 0)
  right = IR3Register('r', 2, 0)
  instruction = IR3Instruction('add.u', (dst,), (IR3Source(left), IR3Source(right)))
  wave = make_batch(2, RegisterLayout(64))

  wave.write_register(dst, 0, 100)
  wave.write_register(dst, 1, 200)
  wave.write_register(left, 0, 1)
  wave.write_register(left, 1, 2)
  wave.write_register(right, 0, 10)
  wave.write_register(right, 1, 20)
  wave.waves[0].active_bits = 0b1

  execute_instruction(wave, instruction)

  assert wave.read_register(dst, 0) == 11
  assert wave.read_register(dst, 1) == 200

@pytest.mark.parametrize('per_wave', [False, True])
@pytest.mark.parametrize('load', [False, True])
@pytest.mark.parametrize('invalid_offset', [-1, 16])
def test_private_fault_prevents_all_lane_effects(per_wave, load, invalid_offset):
  backing = (ctypes.c_uint8 * (16 * 128 * 16))(*([0xcc] * (16 * 128 * 16)))
  private = PrivateMemory(ctypes.addressof(backing), 16, len(backing), per_wave)
  wave = make_batch(2, RegisterLayout(64), private_memory=private)
  address, value = IR3Register('r', 0, 0), IR3Register('r', 1, 0)
  # Use a signed instruction offset to exercise negative addresses without wrapping the register.
  immediate = min(invalid_offset, 0)
  wave.write_register(address, 0, -immediate)
  wave.write_register(address, 1, invalid_offset - immediate)
  for fiber in range(2): wave.write_register(value, fiber, 0x12345678)
  instruction = IR3Instruction('ldp' if load else 'stp', (value,) if load else (), (IR3Source(address),) if load else (IR3Source(address),
    IR3Source(value)), fields={'TYPE': mesa.TYPE_U32, 'OFF': immediate, 'SIZE': 1})
  with pytest.raises(ValueError, match='outside per-item'):
    execute_instruction(wave, instruction)
  assert bytes(backing) == bytes([0xcc]) * len(backing)
  assert [wave.read_register(value, fiber) for fiber in range(2)] == [0x12345678] * 2

  # Inactive bad addresses must not fault.
  wave.waves[0].active_bits = 1
  execute_instruction(wave, instruction)
  assert wave.read_register(value, 1) == 0x12345678
  if load: assert wave.read_register(value, 0) == 0xcccccccc
  else: assert bytes(backing[:4]) == bytes.fromhex('78563412')

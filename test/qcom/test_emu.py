import struct, pytest
from test.mockgpu.qcom.emu import IR3Instruction, IR3Register, IR3Source, WaveState, decode_ir3, execute_instruction, execute_instructions

def f32_bits(value: float) -> int:
  return struct.unpack('<I', struct.pack('<f', value))[0]

def f16_bits(value: float) -> int:
  return struct.unpack('<H', struct.pack('<e', value))[0]

def test_decode_add():
  expected = IR3Instruction(
    category=2,
    name='add.f',
    dst=IR3Register('r', 2, 3),
    srcs=(
      IR3Source(IR3Register('r', 2, 3)),
      IR3Source(IR3Register('r', 4, 0)),
    ),
    sy=True,
  )
  assert decode_ir3(bytes.fromhex('0b0010000b001050')) == [expected]

def test_decode_add_half_constant():
  expected = IR3Instruction(
    category=2,
    name='add.f',
    dst=IR3Register('hr', 0, 2),
    srcs=(
      IR3Source(IR3Register('hr', 1, 2), repeat=True),
      IR3Source(IR3Register('hc', 8, 0), repeat=True, negate=True),
    ),
    repeat=1,
  )
  assert decode_ir3(bytes.fromhex('0600205002090840')) == [expected]

def test_decode_integer_immediate():
  expected = IR3Instruction(
    category=2,
    name='sub.u',
    dst=IR3Register('hr', 1, 2),
    srcs=(
      IR3Source(1),
      IR3Source(IR3Register('hr', 1, 2)),
    ),
  )
  assert decode_ir3(bytes.fromhex('0120060006004042')) == [expected]

def test_decode_float_immediate():
  expected = IR3Instruction(
    category=2,
    name='mul.f',
    dst=IR3Register('r', 6, 0),
    srcs=(
      IR3Source(IR3Register('r', 6, 0)),
      IR3Source(0.3010300099849701),
    ),
    ss=True,
  )
  assert decode_ir3(bytes.fromhex('1800092818107040')) == [expected]

def test_decode_add_with_delay_slots():
  expected = IR3Instruction(
    category=2,
    name='add.f',
    dst=IR3Register('r', 0, 2),
    srcs=(
      IR3Source(IR3Register('r', 0, 2)),
      IR3Source(IR3Register('r', 1, 3)),
    ),
    sy=True,
    nop=3,
  )
  assert decode_ir3(bytes.fromhex('0200070002081850')) == [expected]

def test_full_register_storage():
  state = WaveState(2, 64)
  register = IR3Register('r', 2, 1)

  state.write_r(register, 0, 0x12345678)
  state.write_r(register, 1, 0xabcdef01)

  assert state.read_r(register, 0) == 0x12345678
  assert state.read_r(register, 1) == 0xabcdef01

def test_full_register_storage_rejects_invalid_coordinates():
  state = WaveState(2, 64)

  with pytest.raises(ValueError):
    state.read_r(IR3Register('r', 2, 4), 0)

  with pytest.raises(ValueError):
    state.read_r(IR3Register('r', 2, 0), 2)

def test_execute_add():
  instruction, = decode_ir3(bytes.fromhex('0b0010000b001050'))
  state = WaveState(2, 64)

  state.write_r(IR3Register('r', 2, 3), 0, f32_bits(2.0))
  state.write_r(IR3Register('r', 4, 0), 0, f32_bits(3.0))
  state.write_r(IR3Register('r', 2, 3), 1, f32_bits(7.0))
  state.write_r(IR3Register('r', 4, 0), 1, f32_bits(4.0))

  execute_instruction(state, instruction)

  assert state.read_r(IR3Register('r', 2, 3), 0) == f32_bits(5.0)
  assert state.read_r(IR3Register('r', 2, 3), 1) == f32_bits(11.0)

def test_execute_add_source_modifiers():
  dst = IR3Register('r', 0, 0)
  src0 = IR3Register('r', 1, 0)
  src1 = IR3Register('r', 2, 0)
  instruction = IR3Instruction(
    category=2,
    name='add.f',
    dst=dst,
    srcs=(
      IR3Source(src0, absolute=True),
      IR3Source(src1, negate=True),
    ),
  )
  state = WaveState(1, 64)

  state.write_r(src0, 0, f32_bits(-2.0))
  state.write_r(src1, 0, f32_bits(3.0))

  execute_instruction(state, instruction)

  assert state.read_r(dst, 0) == f32_bits(-1.0)

def test_execute_half_add():
  dst = IR3Register('hr', 0, 0)
  src0 = IR3Register('hr', 1, 0)
  src1 = IR3Register('hr', 2, 0)
  instruction = IR3Instruction(
    category=2,
    name='add.f',
    dst=dst,
    srcs=(IR3Source(src0), IR3Source(src1)),
  )
  state = WaveState(2, 64)

  state.write_hr(src0, 0, f16_bits(1.5))
  state.write_hr(src1, 0, f16_bits(2.25))
  state.write_hr(src0, 1, f16_bits(-4.0))
  state.write_hr(src1, 1, f16_bits(1.5))

  execute_instruction(state, instruction)

  assert state.read_hr(dst, 0) == f16_bits(3.75)
  assert state.read_hr(dst, 1) == f16_bits(-2.5)

def test_execute_half_to_full_add_rounds_to_half():
  dst = IR3Register('r', 0, 0)
  src0 = IR3Register('hr', 1, 0)
  src1 = IR3Register('hr', 2, 0)
  instruction = IR3Instruction(
    category=2,
    name='add.f',
    dst=dst,
    srcs=(IR3Source(src0), IR3Source(src1)),
  )
  state = WaveState(1, 64)

  state.write_hr(src0, 0, f16_bits(1.0))
  state.write_hr(src1, 0, f16_bits(2**-12))

  execute_instruction(state, instruction)

  assert state.read_r(dst, 0) == f32_bits(1.0)

def test_execute_full_to_half_add():
  dst = IR3Register('hr', 0, 0)
  src0 = IR3Register('r', 1, 0)
  src1 = IR3Register('r', 2, 0)
  instruction = IR3Instruction(
    category=2,
    name='add.f',
    dst=dst,
    srcs=(IR3Source(src0), IR3Source(src1)),
  )
  state = WaveState(1, 64)

  state.write_r(src0, 0, f32_bits(1.0004))
  state.write_r(src1, 0, f32_bits(0.0004))

  execute_instruction(state, instruction)

  assert state.read_hr(dst, 0) == f16_bits(1.0009765625)

def test_constant_register_storage():
  state = WaveState(2, 64)
  register = IR3Register('c', 3, 1)

  state.load_c(register, f32_bits(1.0))

  assert state.read_c(register) == f32_bits(1.0)

def test_decode_nop():
  expected = IR3Instruction(category=0, name='nop', dst=None, srcs=())

  assert decode_ir3(bytes.fromhex('0000000000000000')) == [expected]

def test_decode_end():
  expected = IR3Instruction(category=0, name='end', dst=None, srcs=())

  assert decode_ir3(bytes.fromhex('0000000000000003')) == [expected]

def test_execute_instruction_stream():
  instructions = decode_ir3(bytes.fromhex(
    '0000000000000000'
    '0200070002081850'
    '0200070002081850'
    '0000000000000003'
  ))
  state = WaveState(1, 64)

  state.write_r(IR3Register('r', 0, 2), 0, f32_bits(2.0))
  state.write_r(IR3Register('r', 1, 3), 0, f32_bits(3.0))

  execute_instructions(state, instructions)

  assert state.read_r(IR3Register('r', 0, 2), 0) == f32_bits(8.0)

def test_half_register_storage():
  state = WaveState(2, 64)
  register = IR3Register('hr', 2, 1)

  state.write_hr(register, 0, 0x12345)
  state.write_hr(register, 1, 0xabcd)

  assert state.read_hr(register, 0) == 0x2345
  assert state.read_hr(register, 1) == 0xabcd

def test_execute_add_constant_source():
  dst = IR3Register('r', 0, 0)
  src = IR3Register('r', 1, 0)
  constant = IR3Register('c', 3, 1)
  instruction = IR3Instruction(
    category=2,
    name='add.f',
    dst=dst,
    srcs=(IR3Source(src), IR3Source(constant)),
  )
  state = WaveState(2, 64)

  state.write_r(src, 0, f32_bits(1.0))
  state.write_r(src, 1, f32_bits(4.0))
  state.load_c(constant, f32_bits(2.5))

  execute_instruction(state, instruction)

  assert state.read_r(dst, 0) == f32_bits(3.5)
  assert state.read_r(dst, 1) == f32_bits(6.5)

def test_execute_arithmetic_shift_right():
  instruction, = decode_ir3(bytes.fromhex('00001f2003081847'))
  state = WaveState(3, 64)
  src = IR3Register('r', 0, 0)
  dst = IR3Register('r', 0, 3)

  state.write_r(src, 0, 8)
  state.write_r(src, 1, 0xfffffff8)
  state.write_r(src, 2, 0x80000000)

  execute_instruction(state, instruction)

  assert state.read_r(dst, 0) == 0
  assert state.read_r(dst, 1) == 0xffffffff
  assert state.read_r(dst, 2) == 0xffffffff

def test_execute_arithmetic_shift_right_register():
  dst = IR3Register('r', 0, 2)
  value = IR3Register('r', 1, 0)
  shift = IR3Register('r', 2, 0)
  instruction = IR3Instruction(
    category=2,
    name='ashr.b',
    dst=dst,
    srcs=(IR3Source(value), IR3Source(shift)),
  )
  state = WaveState(4, 64)

  state.write_r(value, 0, 0xfffffff8)
  state.write_r(shift, 0, 1)
  state.write_r(value, 1, 0x80000000)
  state.write_r(shift, 1, 31)
  state.write_r(value, 2, 0x12345678)
  state.write_r(shift, 2, 32)
  state.write_r(value, 3, 0xfffffff8)
  state.write_r(shift, 3, 33)

  execute_instruction(state, instruction)

  assert state.read_r(dst, 0) == 0xfffffffc
  assert state.read_r(dst, 1) == 0xffffffff
  assert state.read_r(dst, 2) == 0x12345678
  assert state.read_r(dst, 3) == 0xfffffffc

def test_execute_logical_shift_right():
  dst = IR3Register('r', 0, 2)
  value = IR3Register('r', 1, 0)
  instruction = IR3Instruction(
    category=2,
    name='shr.b',
    dst=dst,
    srcs=(IR3Source(value), IR3Source(1)),
  )
  state = WaveState(2, 64)

  state.write_r(value, 0, 0xfffffff8)
  state.write_r(value, 1, 0x80000000)

  execute_instruction(state, instruction)

  assert state.read_r(dst, 0) == 0x7ffffffc
  assert state.read_r(dst, 1) == 0x40000000

def test_execute_shift_left():
  dst = IR3Register('r', 0, 2)
  value = IR3Register('r', 1, 0)
  instruction = IR3Instruction(
    category=2,
    name='shl.b',
    dst=dst,
    srcs=(IR3Source(value), IR3Source(1)),
  )
  state = WaveState(2, 64)

  state.write_r(value, 0, 0x80000001)
  state.write_r(value, 1, 0x00000001)

  execute_instruction(state, instruction)

  assert state.read_r(dst, 0) == 0x00000002
  assert state.read_r(dst, 1) == 0x00000002

def test_execute_bitwise_and():
  dst = IR3Register('r', 0, 0)
  left = IR3Register('r', 1, 0)
  right = IR3Register('r', 2, 0)
  instruction = IR3Instruction(
    category=2,
    name='and.b',
    dst=dst,
    srcs=(IR3Source(left), IR3Source(right)),
  )
  state = WaveState(2, 64)

  state.write_r(left, 0, 0xf0f0f0f0)
  state.write_r(right, 0, 0x0ff00ff0)
  state.write_r(left, 1, 0xffffffff)
  state.write_r(right, 1, 0x12345678)

  execute_instruction(state, instruction)

  assert state.read_r(dst, 0) == 0x00f000f0
  assert state.read_r(dst, 1) == 0x12345678

def test_execute_bitwise_or():
  dst = IR3Register('r', 0, 0)
  left = IR3Register('r', 1, 0)
  right = IR3Register('r', 2, 0)
  instruction = IR3Instruction(
    category=2,
    name='or.b',
    dst=dst,
    srcs=(IR3Source(left), IR3Source(right)),
  )
  state = WaveState(2, 64)

  state.write_r(left, 0, 0xf0f00000)
  state.write_r(right, 0, 0x00000ff0)
  state.write_r(left, 1, 0x12000000)
  state.write_r(right, 1, 0x00345678)

  execute_instruction(state, instruction)

  assert state.read_r(dst, 0) == 0xf0f00ff0
  assert state.read_r(dst, 1) == 0x12345678

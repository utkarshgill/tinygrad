import pytest
from typing import cast
from dataclasses import replace

from tinygrad.runtime.autogen import mesa
from test.mockgpu.qcom.ir3 import IR3Instruction, IR3Register, IR3Source, decode_ir3
from test.mockgpu.qcom.emu import IR3Program, RegisterLayout, WaveState
from test.mockgpu.qcom.instructions import execute_instruction

def check_instructions(actual, expected):
  if isinstance(actual, list):
    assert len(actual) == len(expected)
    for decoded, fixture in zip(actual, expected): check_instructions(decoded, fixture)
    return
  assert (actual.bitset, actual.dsts, actual.srcs) == (expected.bitset, expected.dsts, expected.srcs)
  # Fixtures specify execution operands/fields; decoding additionally retains all physical XML fields.
  defaults = dict.fromkeys(('SY', 'SS', 'JP', 'SAT', 'DM', 'REPEAT', 'UL', 'EI', 'ROUND'), 0)
  for name, value in (defaults | expected.fields).items():
    assert actual.fields.get(name, defaults.get(name)) == value, (actual.bitset, name)

def test_decoded_store_preserves_word_fields_and_operand_roles():
  code = bytes.fromhex('00008001000306c1')
  instruction, = decode_ir3(code)
  assert instruction.word == int.from_bytes(code, 'little')
  assert instruction.description.fields['DST'] == (41, 8, '#reg-gpr')
  assert instruction.fields['DST'] == 1 and instruction.fields['SRC'] == 0
  assert instruction.dsts == ()
  assert instruction.srcs == (IR3Source(IR3Register('r', 0, 1)), IR3Source(IR3Register('r', 0, 0)))

def test_instruction_fields_cannot_change_through_the_callers_dictionary():
  fields = {'REPEAT': 2}
  instruction = IR3Instruction('nop', (), (), fields)
  fields['REPEAT'] = 3
  assert instruction.repeat == 2
  with pytest.raises(TypeError): instruction.fields['REPEAT'] = 4

def test_recognized_unimplemented_instruction_faults_when_reached():
  # Mesa ir3-cat6.xml:getwid: Cat6, a6xx discriminator, opcode 100101, destination r0.x.
  getwid = 0xc020000000494000
  move, unknown, end = decode_ir3(bytes.fromhex('0000803f04c04c20') + getwid.to_bytes(8, 'little') + bytes.fromhex('0000000000000003'))
  assert unknown.bitset == 'getwid' and unknown.category == 6
  assert unknown.word == getwid and unknown.fields['DST'] == 0
  assert move.operands_decoded and end.operands_decoded and not unknown.operands_decoded
  assert 'OFF' not in unknown.fields and 'SIZE' not in unknown.fields
  wave = WaveState(1, RegisterLayout(64))
  with pytest.raises(NotImplementedError, match='getwid'): IR3Program((move, unknown, end)).execute(wave)
  assert wave.pc == 1 and wave.read_register(IR3Register('r', 1, 0), 0) == 0x3f800000

def test_decode_add():
  expected = IR3Instruction('add.f', (IR3Register('r', 2, 3),), (IR3Source(IR3Register('r', 2, 3)), IR3Source(IR3Register('r', 4, 0))),
    fields={'SY': True, 'FULL': True, 'DST_HALF': False})
  check_instructions(decode_ir3(bytes.fromhex('0b0010000b001050')), [expected])

def test_decode_add_half_constant():
  expected = IR3Instruction('add.f', (IR3Register('hr', 0, 2),), (IR3Source(IR3Register('hr', 1, 2), repeat=True), IR3Source(IR3Register('hc', 8,
    0), repeat=True, negate=True)), fields={'REPEAT': 1, 'FULL': False, 'DST_HALF': True})
  check_instructions(decode_ir3(bytes.fromhex('0600205002090840')), [expected])

def test_decode_integer_immediate():
  expected = IR3Instruction('sub.u', (IR3Register('hr', 1, 2),), (IR3Source(1), IR3Source(IR3Register('hr', 1, 2))), fields={'FULL': False,
    'DST_HALF': True})
  check_instructions(decode_ir3(bytes.fromhex('0120060006004042')), [expected])

def test_decode_float_immediate():
  expected = IR3Instruction('mul.f', (IR3Register('r', 6, 0),), (IR3Source(IR3Register('r', 6, 0)), IR3Source(0.3010300099849701)),
    fields={'SS': True, 'FULL': True, 'DST_HALF': False})
  check_instructions(decode_ir3(bytes.fromhex('1800092818107040')), [expected])

@pytest.mark.parametrize('code, component', [('0800000008007080', 0), ('0900000009007080', 1)])
def test_decode_captured_elu_exp2(code, component):
  register = IR3Register('r', 2, component)
  expected = IR3Instruction('exp2', (register,), (IR3Source(register),), fields={'FULL': True, 'DST_HALF': False})
  check_instructions(decode_ir3(bytes.fromhex(code)), [expected])

def test_decode_captured_sqrt():
  expected = IR3Instruction('sqrt', (IR3Register('r', 2, 3),), (IR3Source(IR3Register('r', 0, 2), absolute=True),), fields={'SY': True,
    'FULL': True, 'DST_HALF': False})
  check_instructions(decode_ir3(bytes.fromhex('028000000b00d090')), [expected])

def test_decode_captured_reciprocal():
  register = IR3Register('r', 3, 0)
  expected = IR3Instruction('rcp', (register,), (IR3Source(register),), fields={'SY': True, 'FULL': True, 'DST_HALF': False})
  check_instructions(decode_ir3(bytes.fromhex('0c0000000c001090')), [expected])

def test_decode_captured_log2():
  # Tensor([0.5, 1.0, 2.0, 4.0]).log2(): (sy)(rpt3)log2 r1.z, (r)r0.z.
  expected = IR3Instruction('log2', (IR3Register('r', 1, 2),), (IR3Source(IR3Register('r', 0, 2), repeat=True),), fields={'SY': True,
    'REPEAT': 3, 'FULL': True, 'DST_HALF': False})
  check_instructions(decode_ir3(bytes.fromhex('02000000060b5090')), [expected])

def test_decode_captured_floor():
  # Tensor.randn(): (nop3)floor.f r5.z, r3.y.
  expected = IR3Instruction('floor.f', (IR3Register('r', 5, 2),), (IR3Source(IR3Register('r', 3, 1)),), fields={'SRC1_R': 3 & 1,
    'SRC2_R': 3 >> 1, 'FULL': True, 'DST_HALF': False})
  check_instructions(decode_ir3(bytes.fromhex('0d00000016083841')), [expected])

def test_decode_captured_sin():
  # Tensor.randn(): sin r3.y, r3.y.
  register = IR3Register('r', 3, 1)
  expected = IR3Instruction('sin', (register,), (IR3Source(register),), fields={'FULL': True, 'DST_HALF': False})
  check_instructions(decode_ir3(bytes.fromhex('0d0000000d009080')), [expected])

def test_decode_captured_absneg_f():
  # Tensor([-2.0, -0.0, 3.0]).neg(): (sy)(nop3)absneg.f r3.x, (neg)r3.x.
  register = IR3Register('r', 3, 0)
  expected = IR3Instruction('absneg.f', (register,), (IR3Source(register, negate=True),), fields={'SY': True, 'SRC1_R': 3 & 1, 'SRC2_R': 3 >> 1,
    'FULL': True, 'DST_HALF': False})
  check_instructions(decode_ir3(bytes.fromhex('0c4000000c08d850')), [expected])

def test_decode_captured_absneg_s():
  # Existing Mesa-format debug trace: (rpt3)absneg.s r5.x, (abs)(r)r4.x.
  expected = IR3Instruction('absneg.s', (IR3Register('r', 5, 0),), (IR3Source(IR3Register('r', 4, 0), repeat=True, absolute=True),),
    fields={'REPEAT': 3, 'FULL': True, 'DST_HALF': False})
  check_instructions(decode_ir3(bytes.fromhex('10800000140b5043')), [expected])

def test_decode_hlog2_half_source_to_full_destination():
  # The Cat4 XML assigns opcode 10 to hlog2; DST_CONV selects a full destination.
  expected = IR3Instruction('hlog2', (IR3Register('r', 1, 2),), (IR3Source(IR3Register('hr', 0, 2), repeat=True),), fields={'SY': True,
    'REPEAT': 3, 'FULL': False, 'DST_HALF': False})
  check_instructions(decode_ir3(bytes.fromhex('02000000064b4091')), [expected])

def test_decode_max_f_from_mnist():
  # Captured from the MNIST shader: max.f r31.y, (0.0), r31.y.
  expected = IR3Instruction('max.f', (IR3Register('r', 31, 1),), (IR3Source(0.0), IR3Source(IR3Register('r', 31, 1))), fields={'FULL': True,
    'DST_HALF': False})
  check_instructions(decode_ir3(bytes.fromhex('00287d007d005040')), [expected])

def test_decode_max_u_from_bool_add():
  # Captured from Tensor([False], dtype=bool) + Tensor([False], dtype=bool):
  # (nop3)max.u hr1.x, hr1.x, hr3.z.
  expected = IR3Instruction('max.u', (IR3Register('hr', 1, 0),), (IR3Source(IR3Register('hr', 1, 0)), IR3Source(IR3Register('hr', 3, 2))),
    fields={'SRC1_R': 3 & 1, 'SRC2_R': 3 >> 1, 'FULL': False, 'DST_HALF': True})
  check_instructions(decode_ir3(bytes.fromhex('04000e0004080843')), [expected])

def test_decode_min_u_from_bool_mul():
  # Captured with DEBUG=7 from Tensor(bool) * Tensor(bool): min.u hr1.x, hr1.x, hr22.y.
  expected = IR3Instruction('min.u', (IR3Register('hr', 1, 0),), (IR3Source(IR3Register('hr', 1, 0)), IR3Source(IR3Register('hr', 22, 1))),
    fields={'FULL': False, 'DST_HALF': True})
  check_instructions(decode_ir3(bytes.fromhex('040059000400c042')), [expected])

def test_decode_global_u32_load():
  expected = IR3Instruction('ldg', (IR3Register('r', 2, 3),), (IR3Source(IR3Register('r', 1, 0)),), fields={'SY': True, 'TYPE': mesa.TYPE_U32,
    'OFF': 0, 'SIZE': 1})
  check_instructions(decode_ir3(bytes.fromhex('010081010b0006d0')), [expected])
  assert expected.memory_space == 'global'

def test_decode_global_u32_store():
  expected = IR3Instruction('stg', (), (IR3Source(IR3Register('r', 0, 3)), IR3Source(IR3Register('r', 0, 2))), fields={'TYPE': mesa.TYPE_U32,
    'OFF': 0, 'SIZE': 1})
  check_instructions(decode_ir3(bytes.fromhex('040080010007c6c0')), [expected])
  assert expected.memory_space == 'global'

def test_decode_global_u8_store():
  expected = IR3Instruction('stg', (), (IR3Source(IR3Register('r', 0, 3)), IR3Source(IR3Register('hr', 0, 2))), fields={'TYPE': mesa.TYPE_U8,
    'OFF': 0, 'SIZE': 1})
  check_instructions(decode_ir3(bytes.fromhex('040080010007ccc0')), [expected])
  assert expected.memory_space == 'global'

def test_decode_private_u32_load_from_mesa_encoding():
  # Constructed from the local Mesa Cat6 XML and checked with its disassembler:
  # ldp.u32 r2.x, p[r0.w], 1.
  expected = IR3Instruction('ldp', (IR3Register('r', 2, 0),), (IR3Source(IR3Register('r', 0, 3)),), fields={'TYPE': mesa.TYPE_U32, 'OFF': 0,
    'SIZE': 1})
  check_instructions(decode_ir3(bytes.fromhex('01c08001080086c0')), [expected])

def test_decode_private_u32_store_from_mnist_capture():
  # Captured in the MNIST debug trace and checked with Mesa:
  # stp.u32 p[r0.w], r1.y, 1.
  expected = IR3Instruction('stp', (), (IR3Source(IR3Register('r', 0, 3)), IR3Source(IR3Register('r', 1, 1))), fields={'TYPE': mesa.TYPE_U32,
    'OFF': 0, 'SIZE': 1})
  check_instructions(decode_ir3(bytes.fromhex('0a008001000746c1')), [expected])

@pytest.mark.parametrize('type_value, element_bytes', [
  (mesa.TYPE_F16, 2), (mesa.TYPE_U16, 2), (mesa.TYPE_U8, 1),
  (mesa.TYPE_U32, 4),
])
def test_decode_private_load_types(type_value, element_bytes):
  word = (int.from_bytes(bytes.fromhex('01c08001080086c0'), 'little') & ~(0x7 << 49)) | (type_value << 49)
  destination = IR3Register('hr' if element_bytes < 4 else 'r', 2, 0)
  expected = IR3Instruction('ldp', (destination,), (IR3Source(IR3Register('r', 0, 3)),), fields={'TYPE': type_value, 'OFF': 0, 'SIZE': 1})
  check_instructions(decode_ir3(word.to_bytes(8, 'little')), [expected])
  assert expected.memory_space == 'private'

@pytest.mark.parametrize('type_value, element_bytes', [
  (mesa.TYPE_F16, 2), (mesa.TYPE_U16, 2), (mesa.TYPE_U8, 1),
  (mesa.TYPE_U32, 4),
])
def test_decode_private_store_types(type_value, element_bytes):
  word = (int.from_bytes(bytes.fromhex('0a008001000746c1'), 'little') & ~(0x7 << 49)) | (type_value << 49)
  value = IR3Register('hr' if element_bytes < 4 else 'r', 1, 1)
  expected = IR3Instruction('stp', (), (IR3Source(IR3Register('r', 0, 3)), IR3Source(value)), fields={'TYPE': type_value, 'OFF': 0, 'SIZE': 1})
  check_instructions(decode_ir3(word.to_bytes(8, 'little')), [expected])
  assert expected.memory_space == 'private'

def test_decode_private_load_accepts_unreserved_cat6_fields():
  word = int.from_bytes(bytes.fromhex('01c08001080086c0'), 'little')
  expected, = decode_ir3(word.to_bytes(8, 'little'))
  for bit in (22, 40, 52, 53):
    check_instructions(decode_ir3((word | 1 << bit).to_bytes(8, 'little')), [expected])

def test_decode_private_store_requires_src_off_and_immediate_offset():
  word = int.from_bytes(bytes.fromhex('0a008001000746c1'), 'little')
  expected, = decode_ir3(word.to_bytes(8, 'little'))
  for bit in (52, 53):
    check_instructions(decode_ir3((word | 1 << bit).to_bytes(8, 'little')), [expected])
  for invalid_word in (word | (1 << 0), word & ~(1 << 23)):
    with pytest.raises(NotImplementedError, match='unsupported IR3 encoding'):
      decode_ir3(invalid_word.to_bytes(8, 'little'))

@pytest.mark.parametrize('type_value', [mesa.TYPE_F16, mesa.TYPE_U16])
def test_decode_global_half_store_types(type_value):
  word = (0xc0c40f000480000c & ~(0x7 << 49)) | (type_value << 49)
  expected = IR3Instruction('stg', (), (IR3Source(IR3Register('r', 1, 3)), IR3Source(IR3Register('hr', 1, 2))), fields={'TYPE': type_value,
    'OFF': 0, 'SIZE': 4})
  check_instructions(decode_ir3(word.to_bytes(8, 'little')), [expected])
  assert expected.memory_space == 'global'

@pytest.mark.parametrize('type_value', [mesa.TYPE_F16, mesa.TYPE_U16])
def test_decode_global_half_load_types(type_value):
  word = (int.from_bytes(bytes.fromhex('010081010b0006d0'), 'little') & ~(0x7 << 49)) | (type_value << 49)
  expected = IR3Instruction('ldg', (IR3Register('hr', 2, 3),), (IR3Source(IR3Register('r', 1, 0)),), fields={'SY': True, 'TYPE': type_value,
    'OFF': 0, 'SIZE': 1})
  check_instructions(decode_ir3(word.to_bytes(8, 'little')), [expected])
  assert expected.memory_space == 'global'

def test_decode_local_u32_store_barrier_load():
  expected = [
    IR3Instruction('stl', (), (IR3Source(IR3Register('r', 0, 1)), IR3Source(IR3Register('r', 0, 0))), fields={'TYPE': mesa.TYPE_U32, 'OFF': 0,
      'SIZE': 1}),
    IR3Instruction('bar', (), (), fields={'G': True}),
    IR3Instruction('ldl', (IR3Register('r', 0, 3),), (IR3Source(IR3Register('r', 0, 1)),), fields={'SY': True, 'TYPE': mesa.TYPE_U32, 'OFF': 0,
      'SIZE': 1}),
  ]
  check_instructions(decode_ir3(bytes.fromhex('00008001000306c100000000000042e001408001030046d0')), expected)
  assert [instruction.memory_space for instruction in expected] == ['local', None, 'local']

def test_decode_local_u8_store():
  instruction, = decode_ir3(bytes.fromhex('0000800100030cc1'))
  check_instructions(instruction, IR3Instruction('stl', (), (IR3Source(IR3Register('r', 0, 1)), IR3Source(IR3Register('hr', 0, 0))),
    fields={'TYPE': mesa.TYPE_U8, 'OFF': 0, 'SIZE': 1}))
  assert instruction.memory_space == 'local'

def _local_cat6_size(code: str, size: int) -> bytes:
  # Mesa's local SIZE field is the complete fourth byte (bits 24..31).
  encoded = bytearray.fromhex(code)
  encoded[3] = size
  return bytes(encoded)

def test_decode_local_cat6_sizes():
  for code, name in (('01408001030046d0', 'ldl.u32'), ('00008001000306c1', 'stl.u32')):
    for size in (1, 2, 3, 4):
      instruction, = decode_ir3(_local_cat6_size(code, size))
      assert instruction.name == name
      assert isinstance(instruction, IR3Instruction)
      assert instruction.fields['SIZE'] == size

def test_decode_global_cat6_size_ignores_global_tail_bits():
  for code, name in (('010081010b0006d0', 'ldg.u32'), ('040080010007c6c0', 'stg.u32')):
    encoded = bytearray.fromhex(code)
    encoded[3] |= 0x08  # Mesa global SIZE is bits 24..26; bit 27 is don't-care.
    instruction, = decode_ir3(bytes(encoded))
    assert instruction.name == name
    assert isinstance(instruction, IR3Instruction)
    assert instruction.fields['SIZE'] == 1

def test_decode_local_cat6_size_uses_full_field():
  for code, name in (('01408001030046d0', 'ldl'), ('00008001000306c1', 'stl')):
    instruction, = decode_ir3(_local_cat6_size(code, 9))
    assert instruction.bitset == name and instruction.fields['SIZE'] == 9
    with pytest.raises(ValueError, match='invalid memory access width'):
      execute_instruction(WaveState(1, RegisterLayout(64)), instruction)

def test_decode_cat1_gpr_last_is_distinct_from_adjacent_reserved_bits():
  for code, last in (('2a00000005c00c20', False), ('2a04000005c00c20', True)):
    instruction, = decode_ir3(bytes.fromhex(code))
    assert instruction.name == 'mov.u32u32'
    assert instruction.dst == IR3Register('r', 1, 1)
    assert instruction.srcs == (IR3Source(IR3Register('r', 10, 2), last=last),)

def test_decode_cat1_gpr_reserved_adjacent_bits_are_rejected():
  for code in ('2a01000005c00c20', '2a02000005c00c20', '2a08000005c00c20', '2a00008005c00c20'):
    with pytest.raises(NotImplementedError, match='unsupported IR3 (encoding|operation movs-immed)'):
      instruction, = decode_ir3(bytes.fromhex(code))
      execute_instruction(WaveState(1, RegisterLayout(64)), instruction)

@pytest.mark.parametrize('code, bitset, src_type, dst_type, dsts, srcs', [
  ('1e021e0002c00c24', 'swz', mesa.TYPE_U32, mesa.TYPE_U32,
   (IR3Register('r', 0, 2), IR3Register('r', 7, 2)),
   (IR3Register('r', 7, 2), IR3Register('r', 0, 2))),
  ('0504030202c10c24', 'gat', mesa.TYPE_U32, mesa.TYPE_U32,
   (IR3Register('r', 0, 2), IR3Register('r', 0, 3), IR3Register('r', 1, 0), IR3Register('r', 1, 1)),
   (IR3Register('r', 1, 1), IR3Register('r', 1, 0), IR3Register('r', 0, 3), IR3Register('r', 0, 2))),
  ('0204030205c20c24', 'sct', mesa.TYPE_U32, mesa.TYPE_U32,
   (IR3Register('r', 1, 1), IR3Register('r', 1, 0), IR3Register('r', 0, 3), IR3Register('r', 0, 2)),
   (IR3Register('r', 0, 2), IR3Register('r', 0, 3), IR3Register('r', 1, 0), IR3Register('r', 1, 1))),
  ('0001040000400824', 'swz', mesa.TYPE_U16, mesa.TYPE_F32,
   (IR3Register('r', 0, 0), IR3Register('r', 1, 0)),
   (IR3Register('hr', 0, 0), IR3Register('hr', 0, 1))),
])
def test_decode_cat1_multi(code, bitset, src_type, dst_type, dsts, srcs):
  instruction, = decode_ir3(bytes.fromhex(code))
  check_instructions(instruction, IR3Instruction(bitset, dsts, tuple((IR3Source(source) for source in srcs)), fields={'SRC_TYPE': src_type,
    'DST_TYPE': dst_type}))
  assert instruction.repeat == 0
  assert instruction.registers == dsts + srcs
  with pytest.raises(ValueError, match='multiple destinations'):
    _ = instruction.dst

def test_decode_cat1_multi_rejects_nonzero_fixed_fields():
  word = int.from_bytes(bytes.fromhex('1e021e0002c00c24'), 'little')
  for invalid_bit in (24, 43, 53):
    with pytest.raises(NotImplementedError, match='unsupported IR3 encoding'):
      decode_ir3((word | 1 << invalid_bit).to_bytes(8, 'little'))

def test_decode_cat1_multi_propagates_controls():
  word = int.from_bytes(bytes.fromhex('1e021e0002c00c24'), 'little')
  instruction, = decode_ir3((word | (1 << 60) | (1 << 59) | (1 << 45) | (1 << 44) | (1 << 42)).to_bytes(8, 'little'))
  assert (instruction.fields['SY'], instruction.fields['SS'], instruction.jp, instruction.fields['DM'], instruction.fields['UL']) == (True, True,
    True, True, True)

def test_decode_cat1_constant_reserved_bit_is_rejected():
  with pytest.raises(NotImplementedError, match='unsupported IR3 encoding'):
    decode_ir3(bytes.fromhex('ff0f00001b7e2938'))

def test_decode_cat1_constant_header_and_highest_index():
  instruction, = decode_ir3(bytes.fromhex('ff0700001b7e2938'))
  check_instructions(instruction, IR3Instruction('mov-const', (IR3Register('r', 6, 3),), (IR3Source(IR3Register('hc', 511, 3), repeat=True),),
    fields={'SY': True, 'SS': True, 'JP': True, 'DM': True, 'REPEAT': 2, 'UL': True, 'SRC_TYPE': mesa.TYPE_U16, 'DST_TYPE': mesa.TYPE_S32}))

def test_decode_cat1_immediate_preserves_high_bits():
  instruction, = decode_ir3(bytes.fromhex('efbeadde05c04c20'))
  assert instruction.name == 'mov.u32u32'
  assert instruction.srcs == (IR3Source(0xdeadbeef),)

def test_cat6_fields_and_register_operands_are_checked_at_execution():
  from test.mockgpu.qcom.emu import RegisterLayout, WaveState
  from test.mockgpu.qcom.instructions import execute_instruction
  wave = WaveState(1, RegisterLayout(64))
  address, value, destination = IR3Register('r', 0, 0), IR3Register('r', 1, 0), IR3Register('r', 2, 0)
  instruction = IR3Instruction('ldg', (destination,), (IR3Source(address),), fields={'OFF': -4, 'SIZE': 2, 'TYPE': mesa.TYPE_U32})
  assert instruction.category == 6 and instruction.registers == (destination, address)
  assert not hasattr(instruction, 'memory') and not hasattr(instruction, 'element_bytes')
  with pytest.raises(ValueError, match='missing memory instruction fields'):
    execute_instruction(wave, IR3Instruction('ldg', (destination,), (IR3Source(address),)))
  invalid_instructions = (
    replace(instruction, srcs=()),
    replace(instruction, srcs=(IR3Source(address), IR3Source(value))),
    replace(instruction, srcs=(IR3Source(IR3Register('hr', 0, 0)),)),
    replace(instruction, srcs=(IR3Source(address, negate=True),)),
    replace(instruction, fields={**instruction.fields, 'OFF': cast(int, 0.5)}),
    replace(instruction, fields={**instruction.fields, 'SIZE': 0}),
    replace(instruction, fields={**instruction.fields, 'SIZE': cast(int, 1.5)}),
    replace(instruction, dsts=()),
    replace(instruction, fields={**instruction.fields, 'TYPE': mesa.TYPE_U8}),
  )
  for invalid in invalid_instructions:
    with pytest.raises(ValueError): execute_instruction(wave, invalid)

  with pytest.raises(ValueError, match='hr value'):
    execute_instruction(wave, IR3Instruction('stg', (), (IR3Source(address), IR3Source(value)), fields={'OFF': 0, 'SIZE': 1, 'TYPE': mesa.TYPE_U8}))

def test_decode_u32_immediate_move():
  expected = IR3Instruction('mov-immed', (IR3Register('r', 1, 0),), (IR3Source(1065353216),), fields={'SRC_TYPE': mesa.TYPE_U32,
    'DST_TYPE': mesa.TYPE_U32})
  check_instructions(decode_ir3(bytes.fromhex('0000803f04c04c20')), [expected])

def test_decode_u16_immediate_move():
  expected = IR3Instruction('mov-immed', (IR3Register('hr', 0, 2),), (IR3Source(0),), fields={'JP': True, 'SRC_TYPE': mesa.TYPE_U16,
    'DST_TYPE': mesa.TYPE_U16})
  check_instructions(decode_ir3(bytes.fromhex('0000000002804828')), [expected])

def test_decode_unsigned_compare():
  expected = IR3Instruction('cmps.u', (IR3Register('hr', 0, 2),), (IR3Source(IR3Register('hr', 0, 2)), IR3Source(8)), fields={'COND': 0,
    'FULL': False, 'DST_HALF': True})
  check_instructions(decode_ir3(bytes.fromhex('0200082002008042')), [expected])

def test_decode_compare_predicate_destination():
  instruction, = decode_ir3(bytes.fromhex('06000120f900b442'))
  assert instruction.name == 'cmps.s'
  assert instruction.fields['COND'] == 4
  assert instruction.dst == IR3Register('p', 0, 1)

def test_decode_float_compare_from_elu():
  # Mesa output for test_tiny.TestTiny.test_elu.
  expected = IR3Instruction('cmps.f', (IR3Register('r', 2, 2),), (IR3Source(0.0), IR3Source(IR3Register('r', 0, 2), repeat=True)),
    fields={'COND': 0, 'REPEAT': 1, 'FULL': True, 'DST_HALF': False})
  check_instructions(decode_ir3(bytes.fromhex('002802000a01b840')), [expected])

def test_decode_bitwise_predicate_destination():
  instruction, = decode_ir3(bytes.fromhex('32002a00f8008043'))
  assert instruction.name == 'and.b'
  assert instruction.dst == IR3Register('p', 0, 0)
  assert instruction.srcs == (IR3Source(IR3Register('hr', 12, 2)), IR3Source(IR3Register('hr', 10, 2)))

@pytest.mark.parametrize('repeat, source1_repeat, source2_repeat, expected_nop, expected_repeats', [
  (0, 0, 0, 0, (False, False)),
  (0, 0, 1, 2, (False, False)),
  (0, 1, 0, 1, (False, False)),
  (0, 1, 1, 3, (False, False)),
  (1, 0, 0, 0, (False, False)),
  (1, 0, 1, 0, (False, True)),
  (1, 1, 0, 0, (True, False)),
  (1, 1, 1, 0, (True, True)),
  (2, 0, 0, 0, (False, False)),
  (2, 0, 1, 0, (False, True)),
  (2, 1, 0, 0, (True, False)),
  (2, 1, 1, 0, (True, True)),
  (3, 0, 0, 0, (False, False)),
  (3, 0, 1, 0, (False, True)),
  (3, 1, 0, 0, (True, False)),
  (3, 1, 1, 0, (True, True)),
])
def test_decode_cat2_all_repeat_source_repeat_combinations(repeat, source1_repeat, source2_repeat,
                                                            expected_nop, expected_repeats):
  # Cat2 XML: REPEAT[40:41], SRC1_R[43], SRC2_R[51].  The two source bits
  # become NOP[0:1] only when REPEAT is zero; otherwise they remain repeats.
  word = int.from_bytes(bytes.fromhex('0b0010000b001050'), 'little')
  word &= ~((3 << 40) | (1 << 43) | (1 << 51))
  word |= repeat << 40 | source1_repeat << 43 | source2_repeat << 51
  instruction, = decode_ir3(word.to_bytes(8, 'little'))
  assert instruction.repeat == repeat
  assert (0 if instruction.repeat else int(instruction.fields['SRC1_R']) | int(instruction.fields['SRC2_R']) << 1) == expected_nop
  assert tuple(source.repeat for source in instruction.srcs) == expected_repeats

def test_decode_shift_right_or():
  expected = IR3Instruction('shrg', (IR3Register('r', 1, 1),), (IR3Source(4), IR3Source(IR3Register('r', 0, 2)), IR3Source(IR3Register('r', 1,
    0))), fields={'SRC1_R': 3 & 1, 'SRC2_R': 3 >> 1, 'FULL': True, 'DST_HALF': False})
  check_instructions(decode_ir3(bytes.fromhex('04b00400050c0165')), [expected])

def test_decode_mad_f32_from_mnist_shader():
  # Captured word 0x6393002600250026: mad.f32 r9.z, r9.z, r9.z, r9.y.
  expected = IR3Instruction('mad.f32', (IR3Register('r', 9, 2),), (IR3Source(IR3Register('r', 9, 2)), IR3Source(IR3Register('r', 9, 2)),
    IR3Source(IR3Register('r', 9, 1))), fields={'FULL': True, 'DST_HALF': False})
  check_instructions(decode_ir3(bytes.fromhex('2600250026009363')), [expected])

def test_decode_cat3_predicate_destination_is_not_half():
  instruction, = decode_ir3(bytes.fromhex('00000000f8000064'))
  assert instruction.name == 'sel.b16'
  assert instruction.dst == IR3Register('p', 0, 0)
  assert (not instruction.fields['FULL']) is True
  assert instruction.fields['DST_HALF'] is False

def test_decode_cat3_keeps_source_order_and_modifiers():
  # shrg r1.y, (neg)4, r0.z, r1.x: the decoder retains the flag even though execution doesn't support it yet.
  instruction, = decode_ir3(bytes.fromhex('04f00400050c0165'))
  assert instruction.srcs == (IR3Source(4, negate=True), IR3Source(IR3Register('r', 0, 2)), IR3Source(IR3Register('r', 1, 0)))

def test_decode_mad_f32_modifiers_and_half_destination():
  word = int.from_bytes(bytes.fromhex('2600250026009363'), 'little') | (1 << 14) | (1 << 30) | (1 << 31) | (1 << 42) | (1 << 46)
  instruction, = decode_ir3(word.to_bytes(8, 'little'))
  check_instructions(instruction, IR3Instruction('mad.f32', (IR3Register('hr', 9, 2),), (IR3Source(IR3Register('r', 9, 2), negate=True),
    IR3Source(IR3Register('r', 9, 2), negate=True), IR3Source(IR3Register('r', 9, 1), negate=True)), fields={'SAT': True, 'FULL': True,
      'DST_HALF': True}))

@pytest.mark.parametrize('repeat, source_repeat_mask, expected_nop, expected_repeats', [
  (0, 0, 0, (False, False, False)),
  (0, 1, 1, (False, False, False)),
  (0, 2, 2, (False, False, False)),
  (0, 3, 3, (False, False, False)),
  (0, 4, 0, (False, False, True)),
  (0, 5, 1, (False, False, False)),
  (0, 6, 2, (False, False, False)),
  (0, 7, 3, (False, False, False)),
  (1, 0, 0, (False, False, False)),
  (1, 1, 0, (True, False, False)),
  (1, 2, 0, (False, True, False)),
  (1, 3, 0, (True, True, False)),
  (1, 4, 0, (False, False, True)),
  (1, 5, 0, (True, False, True)),
  (1, 6, 0, (False, True, True)),
  (1, 7, 0, (True, True, True)),
  (2, 0, 0, (False, False, False)),
  (2, 1, 0, (True, False, False)),
  (2, 2, 0, (False, True, False)),
  (2, 3, 0, (True, True, False)),
  (2, 4, 0, (False, False, True)),
  (2, 5, 0, (True, False, True)),
  (2, 6, 0, (False, True, True)),
  (2, 7, 0, (True, True, True)),
  (3, 0, 0, (False, False, False)),
  (3, 1, 0, (True, False, False)),
  (3, 2, 0, (False, True, False)),
  (3, 3, 0, (True, True, False)),
  (3, 4, 0, (False, False, True)),
  (3, 5, 0, (True, False, True)),
  (3, 6, 0, (False, True, True)),
  (3, 7, 0, (True, True, True)),
])
def test_decode_cat3_all_repeat_source_repeat_combinations(repeat, source_repeat_mask, expected_nop, expected_repeats):
  # Independent captured mad.f32 word; only the documented repeat coordinates
  # are changed, so source order and the three encoded source fields stay fixed.
  word = int.from_bytes(bytes.fromhex('2600250026009363'), 'little')
  word &= ~(3 << 40)
  word &= ~(1 << 43) & ~(1 << 15) & ~(1 << 29)
  word |= repeat << 40
  for bit, flag in ((43, 1), (15, 2), (29, 4)):
    if source_repeat_mask & flag: word |= 1 << bit
  instruction, = decode_ir3(word.to_bytes(8, 'little'))
  assert instruction.repeat == repeat
  assert (0 if instruction.repeat else int(instruction.fields['SRC1_R']) | int(instruction.fields['SRC2_R']) << 1) == expected_nop
  assert tuple(source.repeat for source in instruction.srcs) == expected_repeats

@pytest.mark.parametrize('word', [0x6393002600251800, 0x6393002618000026])
def test_decode_cat3_rejects_reserved_constant_source_bit(word):
  with pytest.raises(ValueError, match='constant source encoding'):
    decode_ir3(word.to_bytes(8, 'little'))

def test_decode_u16_to_s32():
  expected = IR3Instruction('mov-gpr', (IR3Register('r', 2, 2),), (IR3Source(IR3Register('hr', 0, 1)),), fields={'SRC_TYPE': mesa.TYPE_U16,
    'DST_TYPE': mesa.TYPE_S32})
  check_instructions(decode_ir3(bytes.fromhex('010000000a400920')), [expected])

def test_decode_u8_to_u8_immediate_move():
  # Generated by TestJit.test_jit_assign_int8: mov.u8u8 hr1.x, 0.
  expected = IR3Instruction('mov-immed', (IR3Register('hr', 1, 0),), (IR3Source(0),), fields={'SRC_TYPE': mesa.TYPE_U8, 'DST_TYPE': mesa.TYPE_U8})
  check_instructions(decode_ir3(bytes.fromhex('0000000004805920')), [expected])

def test_decode_u8_to_u8_constant_move():
  # The same Cat1 constant form as mov.u16u16 hr0.x, hc0.y, with both
  # encoded types changed to TYPE_U8.
  expected = IR3Instruction('mov-const', (IR3Register('hr', 0, 0),), (IR3Source(IR3Register('hc', 0, 1)),), fields={'SRC_TYPE': mesa.TYPE_U8,
    'DST_TYPE': mesa.TYPE_U8})
  check_instructions(decode_ir3(bytes.fromhex('0100000000803920')), [expected])

def test_decode_u8_to_u8_swz_alias_move():
  # Constructed by changing the type fields of the existing swz alias fixture
  # to TYPE_U8; the Cat1 multi fields stay independently encoded.
  expected = IR3Instruction('swz', (IR3Register('hr', 0, 2), IR3Register('hr', 7, 2)), (IR3Source(IR3Register('hr', 7, 2)),
    IR3Source(IR3Register('hr', 0, 2))), fields={'SRC_TYPE': mesa.TYPE_U8, 'DST_TYPE': mesa.TYPE_U8})
  check_instructions(decode_ir3(bytes.fromhex('1e021e0002801924')), [expected])

def test_decode_s32_to_f32_rtz_register_move():
  # Captured from TestJit.test_jit_input_view: cov.s32f32 r0.x, r0.x.
  expected = IR3Instruction('mov-gpr', (IR3Register('r', 0, 0),), (IR3Source(IR3Register('r', 0, 0)),), fields={'SRC_TYPE': mesa.TYPE_S32,
    'DST_TYPE': mesa.TYPE_F32})
  check_instructions(decode_ir3(bytes.fromhex('0000000000401420')), [expected])

def test_decode_s32_to_f32_rtz_immediate_move():
  # Constructed from the existing Cat1 immediate fixture by changing its
  # types to S32/F32 and setting the signed immediate to 16777219.
  expected = IR3Instruction('mov-immed', (IR3Register('r', 1, 0),), (IR3Source(16777219),), fields={'SRC_TYPE': mesa.TYPE_S32,
    'DST_TYPE': mesa.TYPE_F32})
  check_instructions(decode_ir3(bytes.fromhex('0300000104405420')), [expected])

def test_decode_s32_to_f32_rtz_constant_move():
  # Constructed from mov.u32u32 r0.x, c0.x by changing its types to S32/F32.
  expected = IR3Instruction('mov-const', (IR3Register('r', 0, 0),), (IR3Source(IR3Register('c', 0, 0)),), fields={'SRC_TYPE': mesa.TYPE_S32,
    'DST_TYPE': mesa.TYPE_F32})
  check_instructions(decode_ir3(bytes.fromhex('0000000000403420')), [expected])

def test_decode_s32_to_f32_rtz_swz_move():
  # Constructed from the existing swz.u32u32 alias fixture by changing its
  # types to S32/F32; source and destination aliases remain unchanged.
  expected = IR3Instruction('swz', (IR3Register('r', 0, 2), IR3Register('r', 7, 2)), (IR3Source(IR3Register('r', 7, 2)),
    IR3Source(IR3Register('r', 0, 2))), fields={'SRC_TYPE': mesa.TYPE_S32, 'DST_TYPE': mesa.TYPE_F32})
  check_instructions(decode_ir3(bytes.fromhex('1e021e0002401424')), [expected])

def test_decode_f16_to_f32_from_float16_unary_capture():
  # Captured from TestDTypeALU.test_float16_unary; Mesa disassembles this as
  # (sy)cov.f16f32 r0.w, hr1.x.
  expected = IR3Instruction('mov-gpr', (IR3Register('r', 0, 3),), (IR3Source(IR3Register('hr', 1, 0)),), fields={'SY': True,
    'SRC_TYPE': mesa.TYPE_F16, 'DST_TYPE': mesa.TYPE_F32})
  check_instructions(decode_ir3(bytes.fromhex('0400000003400030')), [expected])

def test_decode_f16_to_f32_immediate_source():
  # Constructed from the captured register form by selecting the Cat1 f16 immediate form.
  expected = IR3Instruction('mov-immed', (IR3Register('r', 0, 3),), (IR3Source(15872),), fields={'SY': True, 'SRC_TYPE': mesa.TYPE_F16,
    'DST_TYPE': mesa.TYPE_F32})
  check_instructions(decode_ir3(bytes.fromhex('003e000003404030')), [expected])

def test_decode_f16_to_f32_swz_alias():
  # Constructed from the existing swz.s32f32 alias fixture with physical merged-register aliases.
  expected = IR3Instruction('swz', (IR3Register('r', 0, 2), IR3Register('r', 7, 2)), (IR3Source(IR3Register('hr', 15, 0)),
    IR3Source(IR3Register('hr', 1, 0))), fields={'SRC_TYPE': mesa.TYPE_F16, 'DST_TYPE': mesa.TYPE_F32})
  check_instructions(decode_ir3(bytes.fromhex('3c041e0002400024')), [expected])

def test_decode_f32_to_f16_from_float16_unary_capture():
  # Captured from TestDTypeALU.test_float16_unary; ROUND[55:56]=0 is Mesa ROUND_ZERO.
  expected = IR3Instruction('mov-gpr', (IR3Register('hr', 1, 2),), (IR3Source(IR3Register('r', 0, 3)),), fields={'SS': True,
    'SRC_TYPE': mesa.TYPE_F32, 'DST_TYPE': mesa.TYPE_F16})
  check_instructions(decode_ir3(bytes.fromhex('0300000006100420')), [expected])

def test_decode_f32_to_f16_round_even():
  # Producer f2f16_rtne encoding: ROUND[55:56]=Mesa ROUND_EVEN.
  expected = IR3Instruction('mov-gpr', (IR3Register('hr', 7, 2),), (IR3Source(IR3Register('r', 3, 3)),), fields={'SY': True,
    'ROUND': mesa.ROUND_EVEN, 'SRC_TYPE': mesa.TYPE_F32, 'DST_TYPE': mesa.TYPE_F16})
  check_instructions(decode_ir3(bytes.fromhex('0f0000001e008430')), [expected])

def test_decode_f32_to_f16_round_even_multi_move():
  word = int.from_bytes(bytes.fromhex('0f011e0002000424'), 'little') | (mesa.ROUND_EVEN << 55)
  instruction, = decode_ir3(word.to_bytes(8, 'little'))
  assert instruction.name == 'swz.f32f16'
  assert instruction.fields['ROUND'] == mesa.ROUND_EVEN

@pytest.mark.parametrize('code', ['0400000003400030', '4a00000027490820', '3c041e0002400024'])
def test_execute_round_even_rejects_other_cat1_conversions(code):
  word = int.from_bytes(bytes.fromhex(code), 'little') | (mesa.ROUND_EVEN << 55)
  instruction, = decode_ir3(word.to_bytes(8, 'little'))
  assert instruction.fields['ROUND'] == mesa.ROUND_EVEN
  with pytest.raises(NotImplementedError, match='rounding mode'):
    execute_instruction(WaveState(1, RegisterLayout(64)), instruction)

def test_decode_f32_to_f16_immediate_source():
  # Constructed from the captured register form by selecting the Cat1 f32 immediate form.
  expected = IR3Instruction('mov-immed', (IR3Register('hr', 1, 2),), (IR3Source(3347050496),), fields={'SS': True, 'SRC_TYPE': mesa.TYPE_F32,
    'DST_TYPE': mesa.TYPE_F16})
  check_instructions(decode_ir3(bytes.fromhex('00f07fc706104420')), [expected])

def test_decode_f32_to_f16_swz_alias():
  # Constructed from the existing swz.f16f32 alias fixture with reversed types and aliases.
  expected = IR3Instruction('swz', (IR3Register('hr', 0, 2), IR3Register('hr', 7, 2)), (IR3Source(IR3Register('r', 3, 3)),
    IR3Source(IR3Register('r', 0, 1))), fields={'SRC_TYPE': mesa.TYPE_F32, 'DST_TYPE': mesa.TYPE_F16})
  check_instructions(decode_ir3(bytes.fromhex('0f011e0002000424')), [expected])

def test_decode_captured_s16_to_f32():
  # Captured from TestDTypeALU.test_int16; Mesa decodes this as cov.s16f32 r2.x, hr3.z.
  expected = IR3Instruction('mov-gpr', (IR3Register('r', 2, 0),), (IR3Source(IR3Register('hr', 3, 2)),), fields={'SY': True,
    'SRC_TYPE': mesa.TYPE_S16, 'DST_TYPE': mesa.TYPE_F32})
  check_instructions(decode_ir3(bytes.fromhex('0e00000008401030')), [expected])

def test_decode_s16_to_f32_swz_alias():
  # Constructed from the existing swz.f16f32 alias fixture with SRC_TYPE=s16.
  expected = IR3Instruction('swz', (IR3Register('r', 0, 2), IR3Register('r', 7, 2)), (IR3Source(IR3Register('hr', 15, 0)),
    IR3Source(IR3Register('hr', 1, 0))), fields={'SRC_TYPE': mesa.TYPE_S16, 'DST_TYPE': mesa.TYPE_F32})
  check_instructions(decode_ir3(bytes.fromhex('3c041e0002401024')), [expected])

@pytest.mark.parametrize('destination_type, destination', [
  (mesa.TYPE_S16, IR3Register('hr', 2, 2)),
  (mesa.TYPE_S32, IR3Register('r', 2, 2)),
])
def test_decode_u8_signed_conversions(destination_type, destination):
  word = int.from_bytes(bytes.fromhex('010000000a400920'), 'little')
  word = (word & ~(0x7 << 50) & ~(0x7 << 46)) | (mesa.TYPE_U8 << 50) | (destination_type << 46)
  expected = IR3Instruction('mov-gpr', (destination,), (IR3Source(IR3Register('hr', 0, 1)),), fields={'SRC_TYPE': mesa.TYPE_U8,
    'DST_TYPE': destination_type})
  check_instructions(decode_ir3(word.to_bytes(8, 'little')), [expected])

def test_decode_u16_to_f16_from_generated_cat1():
  # The u16->f16 variant of the captured repeated conversion has the same
  # register operands, with DST_TYPE changed from f32 (1) to f16 (0).
  word = int.from_bytes(bytes.fromhex('4a00000027490820'), 'little') & ~(0x7 << 46)
  expected = IR3Instruction('mov-gpr', (IR3Register('hr', 9, 3),), (IR3Source(IR3Register('hr', 18, 2), repeat=True),), fields={'REPEAT': 1,
    'SRC_TYPE': mesa.TYPE_U16, 'DST_TYPE': mesa.TYPE_F16})
  check_instructions(decode_ir3(word.to_bytes(8, 'little')), [expected])

def test_decode_repeated_u16_to_f32():
  # Captured from the MNIST shader: (rpt1)cov.u16f32 r9.w, (r)hr18.z.
  expected = IR3Instruction('mov-gpr', (IR3Register('r', 9, 3),), (IR3Source(IR3Register('hr', 18, 2), repeat=True),), fields={'REPEAT': 1,
    'SRC_TYPE': mesa.TYPE_U16, 'DST_TYPE': mesa.TYPE_F32})
  check_instructions(decode_ir3(bytes.fromhex('4a00000027490820')), [expected])

def test_decode_ss_u16_to_f32_from_mnist():
  # Captured from the MNIST shader: (ss)cov.u16f32 r15.w, hr0.y.
  expected = IR3Instruction('mov-gpr', (IR3Register('r', 15, 3),), (IR3Source(IR3Register('hr', 0, 1)),), fields={'SS': True,
    'SRC_TYPE': mesa.TYPE_U16, 'DST_TYPE': mesa.TYPE_F32})
  check_instructions(decode_ir3(bytes.fromhex('010000003f500820')), [expected])

def test_decode_f32_to_s32():
  expected = IR3Instruction('mov-gpr', (IR3Register('r', 23, 2),), (IR3Source(IR3Register('r', 17, 1)),), fields={'SRC_TYPE': mesa.TYPE_F32,
    'DST_TYPE': mesa.TYPE_S32})
  check_instructions(decode_ir3(bytes.fromhex('450000005e400520')), [expected])

def test_decode_add_with_delay_slots():
  expected = IR3Instruction('add.f', (IR3Register('r', 0, 2),), (IR3Source(IR3Register('r', 0, 2)), IR3Source(IR3Register('r', 1, 3))),
    fields={'SY': True, 'SRC1_R': 3 & 1, 'SRC2_R': 3 >> 1, 'FULL': True, 'DST_HALF': False})
  check_instructions(decode_ir3(bytes.fromhex('0200070002081850')), [expected])

def test_decode_nop():
  check_instructions(decode_ir3(bytes.fromhex('0000000000000000')), [IR3Instruction('nop', (), ())])

def test_decode_predication_controls():
  check_instructions(decode_ir3(bytes.fromhex('0000000000008206')), [IR3Instruction('predt', (), ())])
  check_instructions(decode_ir3(bytes.fromhex('0000000000000207')), [IR3Instruction('predf', (), ())])
  check_instructions(decode_ir3(bytes.fromhex('0000000000008207')), [IR3Instruction('prede', (), ())])

def test_decode_single_predicate_branch():
  check_instructions(decode_ir3(bytes.fromhex('0200000000008000')), [IR3Instruction('br', (), (IR3Source(IR3Register('p', 0, 0)), IR3Source(2)))])

def test_decode_end():
  check_instructions(decode_ir3(bytes.fromhex('0000000000000003')), [IR3Instruction('end', (), ())])

def test_decode_branch_or():
  instruction, = decode_ir3(bytes.fromhex('0200000020008000'))
  assert instruction.name == 'brao'
  assert instruction.dst is None
  assert instruction.srcs == (
    IR3Source(IR3Register('p', 0, 0)), IR3Source(IR3Register('p', 0, 0)), IR3Source(2))

def test_decode_jump():
  check_instructions(decode_ir3(bytes.fromhex('0200000000000001')), [IR3Instruction('jump', (), (IR3Source(2),))])

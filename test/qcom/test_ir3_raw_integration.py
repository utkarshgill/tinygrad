from test.qcom.test_ir3 import check_instructions
from dataclasses import replace

import pytest

from tinygrad.runtime.autogen import mesa
from test.mockgpu.qcom import ir3
from test.mockgpu.qcom.emu import RegisterLayout, WaveState
from test.mockgpu.qcom.instructions import execute_instruction


def _override_fields(monkeypatch, form, **values):
  fields = ir3.raw.INSTRUCTIONS[form].fields
  for name, value in values.items():
    _, width, kind = fields[name]
    monkeypatch.setitem(fields, name, ((lambda fields, value=value: value), width, kind))


@pytest.mark.parametrize('form, code', [
  ('add.f', '0b0010000b001050'),
  ('mad.f32', '2600250026009363'),
  ('exp2', '0800000008007080'),
  ('mov-gpr', '2a00000005c00c20'),
  ('mov-const', 'ff0700001b7e2938'),
  ('mov-immed', 'efbeadde05c04c20'),
  ('swz', '1e021e0002c00c24'),
  ('gat', '0504030202c10c24'),
  ('sct', '0204030205c20c24'),
  ('ldg', '010081010b0006d0'),
  ('stg', '040080010007c6c0'),
  ('ldl', '01008000030046c0'),
  ('stl', '00008001000306c1'),
  ('ldp', '01c08001080086c0'),
  ('stp', '0a008001000746c1'),
])
def test_decoder_selects_opcode_from_generated_pattern(form, code, monkeypatch):
  word = int.from_bytes(bytes.fromhex(code), 'little')
  assert ir3._matches(word, form)
  # Change only the generated pattern: no handwritten opcode lookup may bypass it.
  encoding = ir3.raw.INSTRUCTIONS[form]
  pattern = tuple(field._replace(value=field.value ^ (1 << (63 - field.low))) if field.low <= 63 <= field.high else field
                  for field in encoding.pattern)
  monkeypatch.setitem(ir3.raw.INSTRUCTIONS, form, replace(encoding, pattern=pattern))
  with pytest.raises(NotImplementedError): ir3.decode_ir3(bytes.fromhex(code))


@pytest.mark.parametrize('reserved', [1 << 8, 1 << 9])
def test_multisrc_rejects_reserved_gpr_bits(reserved):
  word = int.from_bytes(bytes.fromhex('0b0010000b001050'), 'little') | reserved
  with pytest.raises(NotImplementedError): ir3.decode_ir3(word.to_bytes(8, 'little'))


def test_multisrc_constant_accepts_xml_dontcare_bit():
  description = ir3.raw.INSTRUCTIONS['add.f'].sources[0]
  pattern = next(encoding.match for encoding in description.alternatives if encoding.kind == 'const')
  source = ir3._decode_operand(pattern | 7, description, {})
  alternative = ir3._decode_operand(pattern | (1 << 13) | 7, description, {})
  assert source == alternative == ir3.IR3Source(ir3.IR3Register('c', 1, 3))


@pytest.mark.parametrize('immediate', [-1024, -1, 0, 1023])
def test_multisrc_consumes_generated_signed_immediate(immediate):
  description = ir3.raw.INSTRUCTIONS['add.f'].sources[0]
  encoded = next(encoding.match for encoding in description.alternatives if encoding.kind == 'int') | immediate % 2048
  assert ir3._decode_operand(encoded, description, {}) == ir3.IR3Source(immediate)


@pytest.mark.parametrize('immediate', [0, 2048, 4095])
def test_cat3_alternate_source_uses_all_twelve_immediate_bits(immediate):
  word = int.from_bytes(bytes.fromhex('04b00400050c0165'), 'little')
  word = (word & ~0x1fff) | 0x1000 | immediate
  instruction, = ir3.decode_ir3(word.to_bytes(8, 'little'))
  assert instruction.name == 'shrg' and instruction.srcs[0] == ir3.IR3Source(immediate)


def test_local_store_accepts_xml_dontcare_high_bits():
  word = int.from_bytes(bytes.fromhex('00008001000306c1'), 'little')
  expected = ir3.decode_ir3(word.to_bytes(8, 'little'))
  for bits in (1 << 52, 1 << 53, 3 << 52):
    check_instructions(ir3.decode_ir3((word | bits).to_bytes(8, 'little')), expected)


@pytest.mark.parametrize('bit', [30, 31, 52, 53])
def test_global_load_rejects_xml_fixed_zero_bits(bit):
  word = int.from_bytes(bytes.fromhex('010081010b0006d0'), 'little')
  with pytest.raises(NotImplementedError, match='unsupported IR3 operation ldg.k' if bit == 52 else 'unsupported IR3 encoding'):
    instruction, = ir3.decode_ir3((word | 1 << bit).to_bytes(8, 'little'))
    execute_instruction(WaveState(1, RegisterLayout(64)), instruction)


def test_cat3_constant_assertion_is_generated(monkeypatch):
  word = 0x6393002600251000
  instruction, = ir3.decode_ir3(word.to_bytes(8, 'little'))
  assert instruction.srcs[0].value == ir3.IR3Register('c', 0, 0)
  description = ir3.raw.INSTRUCTIONS['mad.f32']
  source = description.sources[0]
  alternatives = tuple(replace(encoding, assertion=tuple(field._replace(value=(1 << (field.high - field.low + 1)) - 1)
                                                       for field in encoding.assertion)) for encoding in source.alternatives)
  changed_source = replace(source, alternatives=alternatives)
  monkeypatch.setitem(ir3.raw.INSTRUCTIONS, 'mad.f32', replace(description, sources=(changed_source, *description.sources[1:])))
  with pytest.raises(ValueError, match='constant source encoding'):
    ir3.decode_ir3(word.to_bytes(8, 'little'))


@pytest.mark.parametrize('code, form', [
  ('efbeadde05c04c20', 'mov-immed'), ('2600250026009363', 'mad.f32'), ('0800000008007080', 'exp2'),
])
def test_alu_decoders_read_generated_destination(code, form, monkeypatch):
  _override_fields(monkeypatch, form, DST=29)
  instruction, = ir3.decode_ir3(bytes.fromhex(code))
  assert instruction.dst == ir3.IR3Register('r', 7, 1)


def test_decode_cat2_reads_generated_destination_and_precision(monkeypatch):
  _override_fields(monkeypatch, 'add.f', DST=4, FULL=False)
  instruction, = ir3.decode_ir3(bytes.fromhex('0b0010000b001050'))
  assert instruction.dst == ir3.IR3Register('hr', 1, 0)
  assert instruction.srcs == (ir3.IR3Source(ir3.IR3Register('hr', 2, 3)), ir3.IR3Source(ir3.IR3Register('hr', 4, 0)))
  assert (not instruction.fields['FULL']) is True and instruction.fields['DST_HALF'] is True


def test_decode_cat0_reads_generated_flags_and_predicate(monkeypatch):
  _override_fields(monkeypatch, 'br', IMMED=7, REPEAT=0, SS=True, EQ=False, JP=True, SY=True, COMP1=3, INV1=True)
  instruction, = ir3.decode_ir3(bytes.fromhex('0200000000008000'))
  check_instructions(instruction, ir3.IR3Instruction('br', (), (ir3.IR3Source(ir3.IR3Register('p', 0, 3), negate=True), ir3.IR3Source(7)),
    fields={'SY': True, 'SS': True, 'JP': True}))


def test_decode_cat6_global_load_reads_generated_fields(monkeypatch):
  _override_fields(monkeypatch, 'ldg', TYPE=mesa.TYPE_U32, SY=True, JP=True, DST=29, SRC1=14, OFF=0, SIZE=2)
  instruction, = ir3.decode_ir3(bytes.fromhex('010081010b0006d0'))
  check_instructions(instruction, ir3.IR3Instruction('ldg', (ir3.IR3Register('r', 7, 1),), (ir3.IR3Source(ir3.IR3Register('r', 3, 2)),),
    fields={'SY': True, 'JP': True, 'TYPE': mesa.TYPE_U32, 'OFF': 0, 'SIZE': 2}))


def test_decode_cat6_global_store_reads_generated_fields(monkeypatch):
  _override_fields(monkeypatch, 'stg', TYPE=mesa.TYPE_U32, SY=True, JP=True, DST_OFF=True, SRC1=14, SRC3=29, OFF_LO=255, OFF_HI=-1, SIZE=2)
  instruction, = ir3.decode_ir3(bytes.fromhex('040080010007c6c0'))
  check_instructions(instruction, ir3.IR3Instruction('stg', (), (ir3.IR3Source(ir3.IR3Register('r', 3, 2)), ir3.IR3Source(ir3.IR3Register('r', 7,
    1))), fields={'SY': True, 'JP': True, 'TYPE': mesa.TYPE_U32, 'OFF': -1, 'SIZE': 2}))


def test_decode_cat6_global_store_requires_immediate_offset():
  word = int.from_bytes(bytes.fromhex('040080010007c6c0'), 'little') & ~(1 << 40)
  instruction, = ir3.decode_ir3(word.to_bytes(8, 'little'))
  assert not instruction.fields['DST_OFF']
  with pytest.raises(NotImplementedError, match='immediate destination offset'):
    execute_instruction(WaveState(1, RegisterLayout(64)), instruction)


def test_decode_cat6_local_store_reads_generated_fields(monkeypatch):
  _override_fields(monkeypatch, 'stl', TYPE=mesa.TYPE_U32, SY=True, JP=True, DST=17, SRC=22, OFF_LO=0, OFF_HI=0, SIZE=3)
  instruction, = ir3.decode_ir3(bytes.fromhex('00008001000306c1'))
  check_instructions(instruction, ir3.IR3Instruction('stl', (), (ir3.IR3Source(ir3.IR3Register('r', 4, 1)), ir3.IR3Source(ir3.IR3Register('r', 5,
    2))), fields={'SY': True, 'JP': True, 'TYPE': mesa.TYPE_U32, 'OFF': 0, 'SIZE': 3}))


@pytest.mark.parametrize('form', [name for name in ir3.raw.CATEGORIES[6] if ir3.raw.INSTRUCTIONS[name].memory is not None])
@pytest.mark.parametrize('value_type, suffix', [(mesa.TYPE_F16, 'f16'), (mesa.TYPE_U16, 'u16'),
                                              (mesa.TYPE_U8, 'u8'), (mesa.TYPE_U32, 'u32')])
def test_memory_decoder_agrees_with_supported_forms(form, value_type, suffix):
  encoding = ir3.raw.INSTRUCTIONS[form]
  word = encoding.match
  layout = encoding.fields
  for field, value in (('TYPE', value_type), ('SIZE', 1), ('DST_OFF', 1)):
    if field not in layout: continue
    origin, width, _ = layout[field]
    assert isinstance(origin, int)
    word = (word & ~(((1 << width) - 1) << origin)) | value << origin
  name = f'{form}.{suffix}'
  instruction, = ir3.decode_ir3(word.to_bytes(8, 'little'))
  space, is_load, element_bytes = ir3._memory_info(form, value_type)
  assert instruction.name == name and instruction.memory_space == space
  assert (instruction.dst is not None) == is_load
  assert isinstance(instruction, ir3.IR3Instruction) and instruction.fields['TYPE'] == value_type
  assert instruction.srcs[0].value.kind == 'r'
  data = instruction.dst if is_load else instruction.srcs[1].value
  assert data is not None and data.kind == ('hr' if element_bytes < 4 else 'r')


def test_decode_cat1_retains_xml_types():
  instruction, = ir3.decode_ir3(bytes.fromhex('efbeadde05c04c20'))
  assert instruction.bitset == 'mov-immed'
  assert instruction.fields['SRC_TYPE'] == mesa.TYPE_U32
  assert instruction.fields['DST_TYPE'] == mesa.TYPE_U32


def test_decode_cat7_reads_generated_flags(monkeypatch):
  _override_fields(monkeypatch, 'bar', G=True, L=False, R=False, W=False, SY=True, SS=True, JP=True)
  instruction, = ir3.decode_ir3(bytes.fromhex('00000000000042e0'))
  check_instructions(instruction, ir3.IR3Instruction('bar', (), (), fields={'SY': True, 'SS': True, 'JP': True}))

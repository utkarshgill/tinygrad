import pytest

from tinygrad.runtime.autogen import mesa
from test.mockgpu.qcom import ir3


def _override_fields(monkeypatch, form, **values):
  layout = ir3.raw.FORMS[form][2]
  fields = ir3.raw.LAYOUTS[layout].copy()
  for name, value in values.items():
    _, width, kind = fields[name]
    fields[name] = (lambda fields, value=value: value), width, kind
  monkeypatch.setitem(ir3.raw.LAYOUTS, layout, fields)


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
  bits, (mask, value), layout = ir3.raw.FORMS[form]
  monkeypatch.setitem(ir3.raw.FORMS, form, (bits, (mask, value ^ (1 << 63)), layout))
  with pytest.raises(NotImplementedError): ir3.decode_ir3(bytes.fromhex(code))


@pytest.mark.parametrize('reserved', [1 << 8, 1 << 9])
def test_multisrc_rejects_reserved_gpr_bits(reserved):
  word = int.from_bytes(bytes.fromhex('0b0010000b001050'), 'little') | reserved
  with pytest.raises(NotImplementedError): ir3.decode_ir3(word.to_bytes(8, 'little'))


def test_multisrc_constant_accepts_xml_dontcare_bit():
  pattern = ir3.raw.FORMS['#multisrc-const'][1][1]
  source = ir3._decode_multisrc(pattern | 7, False, False)
  alternative = ir3._decode_multisrc(pattern | (1 << 13) | 7, False, False)
  assert source == alternative == ir3.IR3Source(ir3.IR3Register('c', 1, 3))


@pytest.mark.parametrize('immediate', [-1024, -1, 0, 1023])
def test_multisrc_consumes_generated_signed_immediate(immediate):
  encoded = ir3.raw.FORMS['#mulitsrc-immed'][1][1] | immediate % 2048
  assert ir3._decode_multisrc(encoded, False, False) == ir3.IR3Source(immediate)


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
    assert ir3.decode_ir3((word | bits).to_bytes(8, 'little')) == expected


@pytest.mark.parametrize('bit', [30, 31, 52, 53])
def test_global_load_rejects_xml_fixed_zero_bits(bit):
  word = int.from_bytes(bytes.fromhex('010081010b0006d0'), 'little')
  with pytest.raises(NotImplementedError, match='unsupported IR3 encoding'):
    ir3.decode_ir3((word | 1 << bit).to_bytes(8, 'little'))


def test_cat3_constant_assertion_is_generated(monkeypatch):
  word = 0x6393002600251000
  instruction, = ir3.decode_ir3(word.to_bytes(8, 'little'))
  assert instruction.srcs[0].value == ir3.IR3Register('c', 0, 0)
  form = '#cat3-src-const-or-immed'
  mask, _ = ir3.raw.ASSERTIONS[form]
  monkeypatch.setitem(ir3.raw.ASSERTIONS, form, (mask, mask))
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
  assert instruction.src_half is True and instruction.dst_half is True


def test_decode_cat0_reads_generated_flags_and_predicate(monkeypatch):
  _override_fields(monkeypatch, 'br', IMMED=7, REPEAT=0, SS=True, EQ=False, JP=True, SY=True, COMP1=3, INV1=True)
  instruction, = ir3.decode_ir3(bytes.fromhex('0200000000008000'))
  assert instruction == ir3.IR3Instruction(
    0, 'br', (), (ir3.IR3Source(ir3.IR3Register('p', 0, 3), negate=True), ir3.IR3Source(7)),
    sy=True, ss=True, jp=True)


def test_decode_cat6_global_load_reads_generated_fields(monkeypatch):
  _override_fields(monkeypatch, 'ldg', TYPE=mesa.TYPE_U32, SY=True, JP=True, DST=29, SRC1=14, OFF=0, SIZE=2)
  instruction, = ir3.decode_ir3(bytes.fromhex('010081010b0006d0'))
  assert instruction == ir3.IR3Instruction(
    6, 'ldg.u32', (ir3.IR3Register('r', 7, 1),), (), sy=True, jp=True,
    memory=ir3.MemoryOperands(ir3.IR3Register('r', 3, 2), None, 0, 2, 4))


def test_decode_cat6_global_store_reads_generated_fields(monkeypatch):
  _override_fields(monkeypatch, 'stg', TYPE=mesa.TYPE_U32, SY=True, JP=True, DST_OFF=True, SRC1=14, SRC3=29, OFF_LO=255, OFF_HI=-1, SIZE=2)
  instruction, = ir3.decode_ir3(bytes.fromhex('040080010007c6c0'))
  assert instruction == ir3.IR3Instruction(
    6, 'stg.u32', (), (), sy=True, jp=True,
    memory=ir3.MemoryOperands(ir3.IR3Register('r', 3, 2), ir3.IR3Register('r', 7, 1), -1, 2, 4))


def test_decode_cat6_local_store_reads_generated_fields(monkeypatch):
  _override_fields(monkeypatch, 'stl', TYPE=mesa.TYPE_U32, SY=True, JP=True, DST=17, SRC=22, OFF_LO=0, OFF_HI=0, SIZE=3)
  instruction, = ir3.decode_ir3(bytes.fromhex('00008001000306c1'))
  assert instruction == ir3.IR3Instruction(
    6, 'stl.u32', (), (), sy=True, jp=True,
    memory=ir3.MemoryOperands(ir3.IR3Register('r', 4, 1), ir3.IR3Register('r', 5, 2), 0, 3, 4))


@pytest.mark.parametrize('form', ir3._CAT6_FORMS)
@pytest.mark.parametrize('value_type, suffix', [(mesa.TYPE_F16, 'f16'), (mesa.TYPE_U16, 'u16'),
                                              (mesa.TYPE_U8, 'u8'), (mesa.TYPE_U32, 'u32')])
def test_memory_decoder_agrees_with_supported_forms(form, value_type, suffix):
  word = ir3.raw.FORMS[form][1][1]
  layout = ir3.raw.LAYOUTS[ir3.raw.FORMS[form][2]]
  for field, value in (('TYPE', value_type), ('SIZE', 1), ('DST_OFF', 1)):
    if field not in layout: continue
    origin, width, _ = layout[field]
    assert isinstance(origin, int)
    word = (word & ~(((1 << width) - 1) << origin)) | value << origin
  name = f'{form}.{suffix}'
  if name not in ir3._MEMORY_FORMS:
    with pytest.raises(NotImplementedError): ir3.decode_ir3(word.to_bytes(8, 'little'))
    return
  instruction, = ir3.decode_ir3(word.to_bytes(8, 'little'))
  space, is_load, element_bytes = ir3._MEMORY_FORMS[name]
  assert instruction.name == name and instruction.memory_space == space
  assert (instruction.dst is not None) == is_load
  assert instruction.memory.element_bytes == element_bytes


def test_decode_cat1_retains_xml_types():
  instruction, = ir3.decode_ir3(bytes.fromhex('efbeadde05c04c20'))
  assert instruction.src_type == mesa.TYPE_U32
  assert instruction.dst_type == mesa.TYPE_U32


def test_decode_cat7_reads_generated_flags(monkeypatch):
  _override_fields(monkeypatch, 'bar', G=True, L=False, R=False, W=False, SY=True, SS=True, JP=True)
  instruction, = ir3.decode_ir3(bytes.fromhex('00000000000042e0'))
  assert instruction == ir3.IR3Instruction(7, 'bar.g', (), (), sy=True, ss=True, jp=True)

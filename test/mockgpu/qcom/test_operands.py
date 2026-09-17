import struct
from types import SimpleNamespace
from typing import Any

import pytest

from test.mockgpu import qcom
from test.mockgpu.qcom import generate, ir3


@pytest.mark.parametrize('category,name,count', [
  (1, 'mov.u32u32', 1), (1, 'cov.f32f16', 1), (1, 'swz.u32u32', 2), (1, 'gat.u32u32', 4), (1, 'sct.u32u32', 4),
  (2, 'not.b', 1), (2, 'add.f', 2), (3, 'mad.f32', 3), (4, 'rcp', 1),
])
def test_instruction_source_counts(category, name, count):
  assert ir3.IR3Instruction(category, name, (), ()).source_count == count


def test_layout_uses_generated_special_registers(monkeypatch):
  from test.mockgpu.qcom.emu import RegisterLayout
  register = ir3.IR3Register('r', 60, 0)
  layout = RegisterLayout(64)
  layout.location(register)
  monkeypatch.setitem(ir3.constants.SPECIAL_REGISTERS, register.number, ('a', 1))
  with pytest.raises(ValueError, match='invalid r register number'): layout.location(register)


def install(isa, monkeypatch):
  rendered = generate.render(isa)
  bitsets, constants = SimpleNamespace(), SimpleNamespace()
  exec(rendered['ir3_bitsets.py'], bitsets.__dict__)
  exec(rendered['ir3_constants.py'], constants.__dict__)
  monkeypatch.setattr(qcom, 'ir3_bitsets', bitsets)
  tables: dict[str, Any] = {}
  exec(rendered['ir3_raw.py'], tables)
  monkeypatch.setattr(ir3, 'raw', SimpleNamespace(**tables))
  monkeypatch.setattr(ir3, 'constants', constants)


def test_nested_operand_coordinates_are_resolved_during_generation(monkeypatch):
  isa = generate.fetch_isa()
  source = isa.bitsets['#multisrc-gpr'].cases[-1].fields['SRC']
  source.low, source.high = source.low + 1, source.high + 1
  install(isa, monkeypatch)
  # Shift the nested register while keeping the surrounding modifier fields fixed.
  encoded = (5 * 4 + 2) << source.low | 1 << 10 | 3 << 14
  assert ir3._decode_operand(encoded, ir3.raw.INSTRUCTIONS['add.f'].sources[0], {}, half=True, repeat=True) == ir3.IR3Source(
    ir3.IR3Register('hr', 5, 2), repeat=True, absolute=True, negate=True, last=True)


def test_operand_kind_comes_from_xml_field_type(monkeypatch):
  isa = generate.fetch_isa()
  isa.bitsets['#instruction-cat3-base'].cases[-1].fields['SRC2'].type = '#reg-const'
  install(isa, monkeypatch)
  instruction, = ir3.decode_ir3(bytes.fromhex('2600250026009363'))
  assert instruction.srcs[1].value == ir3.IR3Register('c', 9, 2)


def test_float_lookup_precision_does_not_depend_on_form_name(monkeypatch):
  isa = generate.fetch_isa()
  isa.bitsets['#multisrc-immed-flut-full'].cases[-1].display = '{ABSNEG}{SRC_R}h{IMMED}'
  install(isa, monkeypatch)
  description = ir3.raw.INSTRUCTIONS['add.f'].sources[0]
  # Both float alternatives now print as half, but retain their distinct bit patterns.
  encoded = next(operand.match for operand in description.operands if operand.kind == '#flut') | 4
  expected = struct.unpack('<e', struct.pack('<e', ir3._float_immediate(4, False)))[0]
  assert ir3._decode_operand(encoded, description, {}).value == expected


def test_operand_override_parameter_comes_from_xml(monkeypatch):
  isa = generate.fetch_isa()
  case = isa.bitsets['#cat3-src-const-or-immed'].cases[0]
  isa.expressions[case.expr].expr = 'FULL'
  install(isa, monkeypatch)
  instruction, = ir3.decode_ir3(bytes.fromhex('0010250026009363'))
  assert instruction.srcs[0].value == 0


def test_modifier_bits_come_from_xml_enum(monkeypatch):
  isa = generate.fetch_isa()
  values = list(isa.enums['#absneg'].values.values())
  values[1].displayname, values[2].displayname = values[2].displayname, values[1].displayname
  install(isa, monkeypatch)
  assert ir3._decode_operand(1 << 14, ir3.raw.INSTRUCTIONS['add.f'].sources[0], {}) == ir3.IR3Source(ir3.IR3Register('r', 0, 0), absolute=True)


def test_special_register_numbers_come_from_xml(monkeypatch):
  isa = generate.fetch_isa()
  case = isa.bitsets['#reg-gpr'].cases[0]
  isa.expressions[case.expr].expr = 'GPR == 60'
  assertion, = case.fields.values()
  assertion.val = 60
  install(isa, monkeypatch)
  with pytest.raises(NotImplementedError, match='address register a0'):
    ir3._decode_gpr(60 * 4)
  assert ir3._decode_gpr(61 * 4) == ir3.IR3Register('r', 61, 0)


@pytest.mark.parametrize('half', [False, True])
@pytest.mark.parametrize('encoded', [-1, 1 << 16, True, 1.0])
def test_operand_rejects_invalid_word(encoded, half):
  with pytest.raises(ValueError, match='unsigned 16-bit'):
    ir3._decode_operand(encoded, ir3.raw.INSTRUCTIONS['add.f'].sources[0], {}, half=half)

import ast
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from test.mockgpu import qcom
from test.mockgpu.qcom import generate, ir3, ir3_raw, ir3_bitsets, ir3_types


def _field(name, low, high, field_type='uint', expr=None, **extra):
  return SimpleNamespace(name=name, low=low, high=high, type=field_type, expr=expr, **extra)


def _case(expr, *fields):
  return SimpleNamespace(expr=expr, fields={field.name: field for field in fields})


def _bitset(name, extends=None, *, cases=(), pattern=(0, 0, 0), size=64, gen=(0, 2**32 - 1)):
  mask, match, dontcare = pattern
  bitset = SimpleNamespace(name=name, extends=extends, cases=list(cases),
                           get_size=lambda size=size: size,
                           get_pattern=lambda mask=mask, match=match, dontcare=dontcare:
                           SimpleNamespace(mask=mask, match=match, dontcare=dontcare),
                           get_gen_min=lambda gen=gen: gen[0], get_gen_max=lambda gen=gen: gen[1])
  return bitset


def _isa(*bitsets, leaves=None):
  isa = SimpleNamespace(bitsets={bitset.name: bitset for bitset in bitsets}, leafs=leaves or {})
  for bitset in bitsets:
    bitset.isa = isa
  return isa


def _install(isa, monkeypatch):
  rendered = generate.render(isa)
  bitsets, constants = SimpleNamespace(), SimpleNamespace()
  exec(rendered['ir3_bitsets.py'], bitsets.__dict__)
  exec(rendered['ir3_constants.py'], constants.__dict__)
  monkeypatch.setattr(qcom, 'ir3_bitsets', bitsets)
  tables: dict[str, Any] = {}
  exec(rendered['ir3_raw.py'], tables)
  monkeypatch.setattr(ir3, 'raw', SimpleNamespace(**tables))
  monkeypatch.setattr(ir3, 'constants', constants)
  return tables


@pytest.mark.parametrize('category', range(8))
def test_generated_forms_cover_all_instruction_categories(category):
  name = ir3_raw.CATEGORIES[category][0]
  assert ir3_raw.INSTRUCTIONS[name].bits == 64
  mask, value = ir3_raw.INSTRUCTIONS[name].category_mask, ir3_raw.INSTRUCTIONS[name].category_match
  assert (0 & mask == value) is (category == 0)


@pytest.mark.parametrize('code, dst, full', [
  ('0b0010000b001050', 11, True),
  ('0600205002090840', 2, False),
])
def test_generated_cat2_fields_are_raw_views(code, dst, full):
  word = int.from_bytes(bytes.fromhex(code), 'little')
  fields = ir3._read_fields(word, 'add.f')
  assert type(fields['DST']) is int and fields['DST'] == dst
  assert type(fields['FULL']) is bool and fields['FULL'] is full
  assert any(ir3._matches(word, name) for name in ir3_raw.CATEGORIES[2])
  assert ir3._read_fields(word, 'add.f')['SRC1'] == word & 0xffff


@pytest.mark.parametrize('word', [-1, 1 << 64, True, 1.0])
def test_reader_rejects_invalid_word(word):
  with pytest.raises(ValueError, match='unsigned 64-bit'):
    ir3._read_fields(word, 'add.f')
  with pytest.raises(ValueError, match='unsigned 64-bit'):
    ir3._matches(word, 'add.f')


def test_raw_extraction_is_separate_from_matching_and_returns_fresh_fields():
  word = int.from_bytes(bytes.fromhex('0b0010000b001050'), 'little')
  assert not ir3._matches(word ^ (1 << 62), 'add.f')
  fields = ir3._read_fields(word, 'add.f')
  fields['DST'] = 0
  assert ir3._read_fields(word, 'add.f')['DST'] == 11


def test_real_model_reproduces_shared_instruction_descriptions():
  isa = generate.fetch_isa()
  selected = generate._selected_bitsets(isa)
  assert len(selected) == 325
  assert selected['ldg.a'].get_gen_min() == selected['stg.a'].get_gen_min() == 600
  assert selected['ldg.a'].get_gen_max() == selected['stg.a'].get_gen_max() == 699
  rendered = generate.render(isa)
  for name, content in rendered.items():
    assert content == Path(ir3_raw.__file__).with_name(name).read_text()
    assert not any(isinstance(node, ast.ClassDef) for node in ast.walk(ast.parse(content)))
  source = rendered['ir3_raw.py']
  classes = [node.name for node in ast.walk(ast.parse(Path(ir3_types.__file__).read_text())) if isinstance(node, ast.ClassDef)]
  assert classes == ['FixedBitField', 'OperandEncoding', 'SourceField', 'InstructionDescription']
  assert set(ir3_raw.INSTRUCTIONS) == {name for name in selected if not name.startswith('#')}
  assert len(ir3_raw.INSTRUCTIONS) == 218
  assert ir3_raw.INSTRUCTIONS['tcinv'].category == 5
  assert sum(map(len, ir3_raw.CATEGORIES.values())) == len(ir3_raw.INSTRUCTIONS)
  assert ir3_raw.INSTRUCTIONS['add.f'].fields['DST'] == ir3_raw.INSTRUCTIONS['mul.f'].fields['DST']
  assert ir3_raw.INSTRUCTIONS['add.f'].fields is ir3_raw.INSTRUCTIONS['mul.f'].fields
  assert ir3_raw.INSTRUCTIONS['add.f'].sources is ir3_raw.INSTRUCTIONS['mul.f'].sources
  assert ir3_raw.INSTRUCTIONS['add.f'].pattern != ir3_raw.INSTRUCTIONS['mul.f'].pattern
  assert ir3_raw.INSTRUCTIONS['add.f'].fields is not ir3_raw.INSTRUCTIONS['br'].fields
  assert ir3_bitsets.INSTRUCTION_CAT2_2SRC.func is ir3_types.InstructionDescription
  assert ir3_bitsets.INSTRUCTION_CAT2_2SRC.keywords['fields'] is ir3_raw.INSTRUCTIONS['add.f'].fields
  assert '# XML: #instruction-cat2-2src\nINSTRUCTION_CAT2_2SRC =' in rendered['ir3_bitsets.py']
  assert 'FixedBitField(63, 61, 0b010)' in source
  assert 'FixedBitField(58, 53, 0b000011)' in source
  for name, instruction in ir3_raw.INSTRUCTIONS.items():
    assert (instruction.mask, instruction.match) == generate._pattern(selected[name])
    assert (instruction.category_mask, instruction.category_match) == generate._pattern(selected[f'#instruction-cat{instruction.category}'])
  assert not any(name in source for name in ('_LAYOUTS', 'ENCODINGS', '_DESCRIPTIONS', '.combine(', 'fixed_bits', 'category_bits'))


def test_generation_filter_chooses_one_duplicate_leaf(monkeypatch):
  root = _bitset('instruction')
  old = _bitset('ldg.a', 'instruction', gen=(500, 599), pattern=(0x1, 0x0, 0))
  current = _bitset('ldg.a', 'instruction', gen=(600, 699), pattern=(0x1, 0x1, 0))
  newer = _bitset('ldg.a', 'instruction', gen=(700, 2**32 - 1), pattern=(0x3, 0x3, 0))
  isa = _isa(root, leaves={'ldg.a': [old, current, newer]})
  assert generate._selected_bitsets(isa)['ldg.a'] is current
  tables = _install(isa, monkeypatch)
  instruction = tables['INSTRUCTIONS']['ldg.a']
  assert (instruction.mask, instruction.match) == (1, 1)


def test_override_same_raw_layout_is_safe_even_when_parameters_differ(monkeypatch):
  root = _bitset('instruction')
  field_a = _field('A', 4, 7, params=[['FULL', 'FULL']])
  field_b = _field('A', 4, 7, params=[['ZERO', 'SRC_R']])
  child = _bitset('add.f', 'instruction',
                  cases=[_case('#conditional', field_a), _case(None, field_b)])
  _install(_isa(root, child), monkeypatch)
  assert ir3._read_fields(0xf0, child.name)['A'] == 0xf


def test_conflicting_and_context_derived_fields_cannot_leak_parent_layout(monkeypatch):
  parent = _bitset('parent', cases=[_case(None, _field('A', 0, 3))])
  conflict = _bitset('conflict', 'parent', cases=[
    _case('#conditional', _field('A', 0, 3)), _case(None, _field('A', 4, 7)),
  ])
  conditional = _bitset('conditional-only', 'parent', cases=[
    _case('#conditional', _field('A', 0, 3)), _case(None),
  ])
  derived = _bitset('derived', 'parent', cases=[
    _case(None, _field('A', 0, 0, field_type='bool', expr='derived')),
  ])
  isa = _isa(parent, conflict, conditional, derived)
  isa.expressions = {'derived': SimpleNamespace(expr='EXTERNAL_PARAMETER == 1')}
  _install(isa, monkeypatch)
  for name in ('conflict', 'derived'):
    assert 'A' not in ir3._read_fields(0, name)
  assert ir3._read_fields(0xf, 'parent')['A'] == 0xf
  assert ir3._read_fields(0xf, 'conditional-only')['A'] == 0xf


def test_xml_names_need_no_python_identifier_conversion(monkeypatch):
  root = _bitset('instruction', cases=[_case(None, _field('word', 0, 1), _field('1D', 2, 2), _field('A-B', 3, 3))])
  _install(_isa(root), monkeypatch)
  assert ir3._read_fields(15, root.name) == {'word': 3, '1D': 1, 'A-B': 1}


@pytest.mark.parametrize('low, high', [(-1, 0), (2, 1), (0, 64), (1.0, 2), (1, '2')])
def test_render_rejects_invalid_field_coordinates(low, high):
  root = _bitset('instruction', cases=[_case(None, _field('A', low, high))])
  with pytest.raises(ValueError, match='invalid .* coordinates'):
    generate.render(_isa(root))


@pytest.mark.parametrize('field_type', ['int', 'offset', 'branch', 'uint'])
def test_render_preserves_signedness(field_type, monkeypatch):
  root = _bitset('instruction', size=8, cases=[_case(None, _field('A', 2, 5, field_type))])
  _install(_isa(root), monkeypatch)
  for value in range(16):
    expected = value - 16 if field_type != 'uint' and value >= 8 else value
    assert ir3._read_fields(value << 2, root.name)['A'] == expected


def test_split_offsets_cover_the_complete_signed_range():
  # Loads have a contiguous OFF; stores split OFF_HI[9..13] and OFF_LO[32..39].
  for offset in range(-4096, 4096):
    bits = offset % 8192
    for form in ('ldg', 'ldl', 'ldp'):
      word = ir3_raw.INSTRUCTIONS[form].match | bits << 1
      assert ir3._read_fields(word, form)['OFF'] == offset
    for form in ('stg', 'stl', 'stp'):
      word = ir3_raw.INSTRUCTIONS[form].match | (bits // 256) << 9 | (bits % 256) << 32
      assert ir3._read_fields(word, form)['OFF'] == offset


@pytest.mark.parametrize('expression', ['A()', 'obj.A', 'unknown << 2', '__import__("os")', 'A + 1', 'A << -1'])
def test_packing_translator_rejects_nonpacking_expressions(expression, monkeypatch):
  root = _bitset('instruction', cases=[_case(None, _field('A', 0, 3), _field('B', 0, 7, expr='packing'))])
  isa = _isa(root)
  isa.expressions = {'packing': SimpleNamespace(expr=expression)}
  _install(isa, monkeypatch)
  assert 'B' not in ir3._read_fields(0, root.name)


@pytest.mark.parametrize('expression', ['A()', 'obj.A', 'unknown == 2', 'A & 1 == 0', '0 < A < 3', 'A + 1'])
def test_boolean_translator_rejects_unsupported_expressions(expression, monkeypatch):
  root = _bitset('instruction', cases=[_case(None, _field('A', 0, 3), _field('B', 0, 0, 'bool', expr='comparison'))])
  isa = _isa(root)
  isa.expressions = {'comparison': SimpleNamespace(expr=expression)}
  _install(isa, monkeypatch)
  assert 'B' not in ir3._read_fields(0, root.name)


def test_boolean_translator_preserves_parentheses_and_comments(monkeypatch):
  root = _bitset('instruction', cases=[_case(None, _field('A', 0, 3), _field('B', 0, 0, 'bool', expr='comparison'))])
  isa = _isa(root)
  isa.expressions = {'comparison': SimpleNamespace(expr='(A == 0 /* zero */ || A >= 2) && (A < 4)')}
  _install(isa, monkeypatch)
  for value in range(16):
    assert ir3._read_fields(value, root.name)['B'] is (value in (0, 2, 3))


def test_derived_fields_follow_dependencies_not_alphabetical_order(monkeypatch):
  parent = _bitset('parent', cases=[_case(None, _field('CONVERT', 0, 0, 'bool'), _field('A', 0, 0, 'bool', expr='width'))])
  child = _bitset('child', 'parent', cases=[_case(None, _field('Z', 0, 0, 'bool', expr='one'))])
  grandchild = _bitset('grandchild', 'child', cases=[_case(None, _field('Z', 0, 0, 'bool', expr='zero'))])
  blocked = _bitset('blocked', 'child', cases=[_case(None, _field('Z', 0, 0, 'bool', expr='external'))])
  isa = _isa(parent, child, grandchild, blocked)
  isa.expressions = {name: SimpleNamespace(expr=expr) for name, expr in (
    ('width', 'Z == CONVERT'), ('one', '1'), ('zero', '0'), ('external', 'UNKNOWN'))}
  _install(isa, monkeypatch)
  assert 'A' not in ir3._read_fields(0, 'parent')
  assert not ir3._read_fields(0, 'child')['A'] and ir3._read_fields(1, 'child')['A']
  assert ir3._read_fields(0, 'grandchild')['A'] and not ir3._read_fields(1, 'grandchild')['A']
  assert 'A' not in ir3._read_fields(0, 'blocked')


@pytest.mark.parametrize('form, fixed_full', [('mad.f32', True), ('madsh.m16', True),
                                            ('sel.b16', False), ('sel.b32', True), ('shrg', None)])
def test_generated_cat3_destination_width(form, fixed_full):
  for full in (False, True) if fixed_full is None else (fixed_full,):
    for convert in (False, True):
      for destination in range(256):
        word = ir3_raw.INSTRUCTIONS[form].match | convert << 46 | destination << 32
        if fixed_full is None: word |= full << 42
        fields = ir3._read_fields(word, form)
        assert fields['FULL'] is full
        assert fields['DST_HALF'] is (full == convert and destination // 4 < 62)


@pytest.mark.parametrize('form', ['add.f', 'exp2'])
def test_generated_destination_width_for_all_encodings(form):
  # p0 and the reserved r63 encodings are never half registers.
  for full in (False, True):
    for convert in (False, True):
      for destination in range(256):
        word = ir3_raw.INSTRUCTIONS[form].match | full << 52 | convert << 46 | destination << 32
        assert ir3._read_fields(word, form)['DST_HALF'] is (full == convert and destination // 4 < 62)


def test_generated_cat1_widths_for_all_type_pairs():
  for source_type in range(8):
    for destination_type in range(8):
      word = ir3_raw.INSTRUCTIONS['mov-gpr'].match | source_type << 50 | destination_type << 46
      fields = ir3._read_fields(word, 'mov-gpr')
      assert fields['HALF'] is (source_type not in (1, 3, 5))
      assert fields['DST_HALF'] is (destination_type not in (1, 3, 5))


def test_inverted_display_boolean_preserves_the_raw_bit(monkeypatch):
  root = _bitset('instruction', cases=[_case(None, _field('A', 2, 2, 'bool_inv'))])
  _install(_isa(root), monkeypatch)
  assert ir3._read_fields(0, root.name)['A'] is False
  assert ir3._read_fields(4, root.name)['A'] is True


def test_cat3_constant_and_immediate_share_bits_but_not_default_assertions():
  source = ir3_raw.INSTRUCTIONS['shrg'].sources[0]
  assert ir3._decode_operand(0x17ff, source, {'IMMED_ENCODING': False, 'SRC1_NEG': False}).value == ir3.IR3Register('c', 511, 3)
  assert ir3._decode_operand(0x1fff, source, {'IMMED_ENCODING': True, 'SRC1_NEG': False}).value == 4095
  with pytest.raises(ValueError, match='constant source encoding'):
    ir3._decode_operand(0x1fff, source, {'IMMED_ENCODING': False})

def test_move_operand_order_comes_from_encoder_maps():
  isa = generate.fetch_isa()
  swz = isa.bitsets['swz']
  display = next(case for case in swz.cases if case.expr is None)
  display.display = display.display.replace('{SRC0}', '{SWAP}').replace('{SRC1}', '{SRC0}').replace('{SWAP}', '{SRC1}')
  records, _ = generate.collect_instructions(isa)
  assert records['swz']['move'] == ir3_raw.INSTRUCTIONS['swz'].move
  assert records['add.f']['fields']['DST'] == (32, 8, '#dst-gpr-cat2')
  source = records['add.f']['sources'][0]
  assert source['field'] == 'SRC1'
  assert source['alternatives'][0]['value'] == (0, 11)
  assert source['alternatives'][0]['pattern'] == ((13, 11, 0b100),)

def test_branch_and_memory_decoding_do_not_depend_on_display_punctuation(monkeypatch):
  isa = generate.fetch_isa()
  before = generate.render(isa)
  for bitset in generate._selected_bitsets(isa).values():
    for case in bitset.cases:
      if getattr(case, 'display', None) and (bitset.name.startswith('#instruction-cat0') or
                                           bitset.name in ('ldg', 'stg', 'ldl', 'stl', 'ldp', 'stp')):
        case.display = 'presentation changed'
  assert generate.render(isa) == before
  _install(isa, monkeypatch)
  assert ir3.decode_ir3(bytes.fromhex('00008001000306c1'))[0].memory_space == 'local'

def test_move_missing_encoder_mapping_fails_instead_of_guessing():
  isa = generate.fetch_isa()
  del isa.bitsets['swz'].encode.maps['SRC0']
  with pytest.raises(ValueError, match='incomplete swz srcs mappings'): generate.collect_instructions(isa)


@pytest.mark.parametrize('name', ['ir3_constants.py', 'ir3_bitsets.py', 'ir3_raw.py'])
def test_check_mode_does_not_overwrite_stale_output(tmp_path, monkeypatch, name):
  root = _bitset('instruction')
  monkeypatch.setattr(generate, 'fetch_isa', lambda: _isa(root))
  generate.main(['--output', str(tmp_path)])
  output = tmp_path / name
  stale = '# stale generated output\n'
  output.write_text(stale)
  with pytest.raises(SystemExit, match='out of date'):
    generate.main(['--check', '--output', str(tmp_path)])
  assert output.read_text() == stale


def test_fetch_isa_checks_local_download_before_loading_parser(tmp_path, monkeypatch):
  monkeypatch.chdir(tmp_path)

  def bad_download(url, *, name, sha256):
    assert name == tmp_path / generate.CACHE / 'isa.py'
    name.write_text("raise AssertionError('unverified parser executed')\n")
    return name

  monkeypatch.setattr(generate, 'fetch', bad_download)
  with pytest.raises(ValueError, match='isa.py hash mismatch'):
    generate.fetch_isa()


def test_generated_module_imports_offline_with_stdlib_only():
  source = Path(ir3_raw.__file__).resolve()
  script = """
import builtins
import importlib.util
import pathlib
import sys

real_import = builtins.__import__
blocked = {'http', 'requests', 'socket', 'ssl', 'urllib'}
def offline_import(name, globals=None, locals=None, fromlist=(), level=0):
  if name.partition('.')[0] in blocked:
    raise AssertionError(f'generated module attempted network import: {name}')
  return real_import(name, globals, locals, fromlist, level)
builtins.__import__ = offline_import

path = pathlib.Path(sys.argv[1])
sys.path.insert(0, str(path.parents[3]))
spec = importlib.util.spec_from_file_location('offline_ir3_raw', path)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
word = int.from_bytes(bytes.fromhex('0b0010000b001050'), 'little')
encoding = module.INSTRUCTIONS['add.f']
mask, value = encoding.mask, encoding.match
assert encoding.bits == 64 and word & mask == value
assert encoding.fields['DST'] == (32, 8, '#dst-gpr-cat2')
"""
  result = subprocess.run([sys.executable, '-I', '-S', '-c', script, str(source)], capture_output=True, text=True)
  assert result.returncode == 0, result.stderr

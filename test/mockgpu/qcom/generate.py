"""Collect A630 constants, bitsets, and instructions from Mesa's pinned XML."""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import math
import re
import struct
from pathlib import Path
from pprint import pformat
from typing import Any

from tinygrad.helpers import fetch

MESA_COMMIT = "2ddb67c160f9c6e641b3848603b77a8945bea8da"
MESA_ROOT = f"https://raw.githubusercontent.com/chaotic-cx/mesa-mirror/{MESA_COMMIT}"
GPU_ID = 630
CACHE = Path("build") / "mesa-isa" / MESA_COMMIT
OUTPUT = Path(__file__).parent

# The parser and every XML file imported by ir3.xml are pinned independently.
SOURCES = {
  "isa.py": (f"{MESA_ROOT}/src/compiler/isaspec/isa.py", "f435e8125f3c0fce867eef59f9a840ff459c6bdb47da102d1af164618bcfe0aa"),
  "ir3.xml": (f"{MESA_ROOT}/src/freedreno/isa/ir3.xml", "6c10da025271d08b1eeee0339d4cc32b9a9e6d9e004c1380eefd5950544b61eb"),
  "ir3-common.xml": (f"{MESA_ROOT}/src/freedreno/isa/ir3-common.xml", "9d3883119c6128d759711d65aa59f564363d5a0fa47001de51fa09db4f201969"),
  "ir3-cat0.xml": (f"{MESA_ROOT}/src/freedreno/isa/ir3-cat0.xml", "ed21b672b52e2262c6fdf247d5ffa6e907ddb738247344c0a66a534164494d76"),
  "ir3-cat1.xml": (f"{MESA_ROOT}/src/freedreno/isa/ir3-cat1.xml", "8f28899490793c67f96e8cffa84aafae1e66856a069281430ced6d19542f68ac"),
  "ir3-cat2.xml": (f"{MESA_ROOT}/src/freedreno/isa/ir3-cat2.xml", "4ced9037ce43630f9aa059c8fad6ec3a29cbe660e6fd6e55631a668abaf20def"),
  "ir3-cat3.xml": (f"{MESA_ROOT}/src/freedreno/isa/ir3-cat3.xml", "386e8db5c9fc2aa6838e94a12040df5075ca567106bf1c6efd9afd26299ac520"),
  "ir3-cat4.xml": (f"{MESA_ROOT}/src/freedreno/isa/ir3-cat4.xml", "0da65138acf41f17a7c0c433278b44723f11e222864eca96e4eb73212383a958"),
  "ir3-cat5.xml": (f"{MESA_ROOT}/src/freedreno/isa/ir3-cat5.xml", "9f00c1ca77a92e2e24baa715811974289a8f33dc1110a954007accd6f18c3a65"),
  "ir3-cat6.xml": (f"{MESA_ROOT}/src/freedreno/isa/ir3-cat6.xml", "74175f712b3dd442dbeebd15cd8894034894a530a8ac69a92a73c9a2cd5f1127"),
  "ir3-cat7.xml": (f"{MESA_ROOT}/src/freedreno/isa/ir3-cat7.xml", "e003f048464dac417aa0e582a88f84ea98f4c6027b906278293fbfb1220fdcdf"),
}


def fetch_isa() -> Any:
  """Fetch the verified closure into the local build cache and parse it."""
  cache = Path.cwd() / CACHE
  cache.mkdir(parents=True, exist_ok=True)
  for name, (url, expected) in SOURCES.items():
    path = cache / name
    fetch(url, name=path, sha256=expected)
    if not path.is_file():
      raise ValueError(f"fetch did not produce {path}")
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual != expected:
      raise ValueError(f"{name} hash mismatch: expected {expected}, got {actual}")

  spec = importlib.util.spec_from_file_location("mesa_isaspec", cache / "isa.py")
  if spec is None or spec.loader is None:
    raise ImportError(f"cannot load Mesa parser from {cache / 'isa.py'}")
  module = importlib.util.module_from_spec(spec)
  spec.loader.exec_module(module)
  return module.ISA(str(cache / "ir3.xml"))


def _selected_bitsets(isa: Any) -> dict[str, Any]:
  entries = list(isa.bitsets.items())
  entries += [(name, bitset) for name, bitsets in isa.leafs.items() if len(bitsets) > 1 for bitset in bitsets]
  selected: dict[str, Any] = {}
  for name, bitset in entries:
    if not bitset.get_gen_min() <= GPU_ID <= bitset.get_gen_max():
      continue
    if name in selected:
      raise ValueError(f"multiple Mesa bitsets selected for generation {GPU_ID}: {name}")
    selected[name] = bitset
  for name, bitset in selected.items():
    if bitset.extends is not None and bitset.extends not in selected:
      raise ValueError(f"selected bitset {name} has unavailable parent {bitset.extends}")
  return selected


def _depth(bitset: Any, selected: dict[str, Any]) -> int:
  depth = 0
  while bitset.extends is not None:
    depth += 1
    bitset = selected[bitset.extends]
  return depth


def _field_expression(bitset: Any, field: Any) -> str | None:
  """Translate expressions over physical fields and XML boolean constants."""
  boolean = field.type == 'bool'
  if not boolean and (field.high == 0 or field.type not in ('uint', 'int', 'offset')): return None
  return _expression(bitset, field.expr, boolean)


def _expression(bitset: Any, expr: str, boolean: bool) -> str | None:
  expression = bitset.isa.expressions[expr].expr
  expression = re.sub(r'/\*.*?\*/', '', expression, flags=re.DOTALL)
  expression = ' '.join(expression.replace('&&', ' and ').replace('||', ' or ').split())
  try: tree = ast.parse(expression, mode='eval')
  except SyntaxError: return None
  scope = {}
  ancestor = bitset
  while ancestor is not None:
    for name, value in _fields(ancestor).items():
      if name not in scope: scope[name] = value
    ancestor = bitset.isa.bitsets[ancestor.extends] if ancestor.extends is not None else None
  readable = {name for name, value in scope.items() if value is not None and (value.expr is None or
              value.type == 'bool' and bitset.isa.expressions[value.expr].expr.strip() in ('0', '1'))}
  # Keep bit arithmetic out of comparisons: C and Python disagree on its precedence.
  operators = (ast.BoolOp, ast.And, ast.Or, ast.Compare, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt, ast.GtE) if boolean else (
    ast.BinOp, ast.BitOr, ast.BitAnd, ast.BitXor, ast.LShift, ast.RShift)
  for node in ast.walk(tree):
    if isinstance(node, ast.Name):
      if node.id not in readable: return None
    elif isinstance(node, ast.Constant):
      if type(node.value) is not int or node.value < 0: return None
    elif isinstance(node, ast.Compare) and len(node.ops) != 1: return None
    elif not isinstance(node, (ast.Expression, ast.Load, *operators)):
      return None
  # Names are checked above; no calls, attributes, or arbitrary XML code can be emitted.
  return re.sub(r'\b[A-Za-z_]\w*\b', lambda match: f'f[{match[0]!r}]' if match[0] in readable else match[0], ast.unparse(tree))


def _fields(bitset: Any) -> dict[str, Any | None]:
  """Return safe fields and blockers for this bitset's own cases.

  Physical fields need one coordinate and type across declarations, even when
  conditional: callers select the interpretation, accessors only extract bits.
  Conflicting layouts and unsupported derived expressions remain inaccessible.
  """
  declarations: dict[str, list[tuple[Any, Any]]] = {}
  for case in bitset.cases:
    for name, field in case.fields.items():
      if field.__class__.__name__ == "BitSetAssertField":
        continue
      declarations.setdefault(name, []).append((case, field))

  result: dict[str, Any | None] = {}
  for name, rows in sorted(declarations.items()):
    if any(getattr(field, "expr", None) is not None for _, field in rows):
      result[name] = rows[0][1] if len(rows) == 1 and rows[0][0].expr is None else None
      continue

    signatures = {(field.low, field.high, field.type) for _, field in rows}
    if len(signatures) != 1:
      result[name] = None
    else:
      field = rows[0][1]
      size = bitset.get_size()
      if not isinstance(field.low, int) or not isinstance(field.high, int) or not 0 <= field.low <= field.high < size:
        raise ValueError(f"invalid {bitset.name}.{name} coordinates [{field.low}:{field.high}]")
      result[name] = field
  return result


def _float_value(node: ast.AST) -> float:
  """Evaluate the numeric notation used by Mesa's float lookup enum."""
  match node:
    case ast.Constant(value=value) if isinstance(value, (int, float)) and not isinstance(value, bool): return float(value)
    case ast.Name(id='e'): return math.e
    case ast.Name(id='pi'): return math.pi
    case ast.BinOp(left=left, op=ast.Div(), right=right): return _float_value(left) / _float_value(right)
    case ast.Call(func=ast.Name(id='log2'), args=[value], keywords=[]): return math.log2(_float_value(value))
    case _: raise ValueError(f'unsupported Mesa float literal: {ast.dump(node)}')


def _collect_properties(isa: Any, selected: dict[str, Any], records: dict[str, dict[str, Any]]) -> list[str]:
  enums = {name: {int(value.value, 0): value.displayname for value in enum.values.values()}
           for name, enum in getattr(isa, 'enums', {}).items()}
  floats = {index: struct.unpack('<I', struct.pack('<f', _float_value(ast.parse(value, mode='eval').body)))[0]
            for index, value in enums.get('#flut', {}).items()}
  for name, bitset in selected.items():
    if name not in records: continue
    record = records[name]
    lineage = [bitset]
    while lineage[-1].extends is not None: lineage.append(selected[lineage[-1].extends])
    mask, value = _pattern(bitset)
    for parent_name, parent in selected.items():
      if (category := re.fullmatch(r'#instruction-cat(\d+)', parent_name)) is None: continue
      category_mask, category_value = _pattern(parent)
      if mask & category_mask == category_mask and value & category_mask == category_value:
        record['category'] = int(category[1])
        record['category_pattern'] = _render_pattern((category_mask, category_value), parent)
        break
    display = next((case.display for ancestor in lineage for case in ancestor.cases
                    if case.expr is None and getattr(case, 'display', None)), '')
    if record.get('category') == 0 and (offset := re.search(r'#\{(\w+)\}', display)):
      predicates = tuple((int(register), component, invert)
                         for invert, register, component in re.findall(r'\{(\w+)\}p(\d+)\.\{(\w+)\}', display))
      record['branch'] = repr((predicates, offset[1]))
    if (move := re.search(r'([a-z][a-z0-9]*)\.\{SRC_TYPE\}\{DST_TYPE\}\s+(.*)', display)):
      operands = move[2].split(',')
      # An invocation index, relative literal, or other extra operand needs its own semantics.
      if not all(re.fullmatch(r'\s*(?:\{\w+\})*\{(?:SRC|DST)\d*\}\s*', operand) for operand in operands): continue
      # Display identifies the supported notation and mnemonic, not operand roles or order.
      # Mesa's encoder maps fields to srcs/dsts; descendants override their parents' maps.
      maps = {field: expression for ancestor in reversed(lineage) if getattr(ancestor, 'encode', None) is not None
              for field, expression in ancestor.encode.maps.items()}
      roles: dict[str, dict[int, str]] = {'srcs': {}, 'dsts': {}}
      for field, expression in maps.items():
        if field not in record['fields'] or (role := re.fullmatch(r'src->(srcs|dsts)\[(\d+)\]', expression)) is None: continue
        index = int(role[2])
        if index in roles[role[1]]: raise ValueError(f'ambiguous {name} {role[1]}[{index}] mapping')
        roles[role[1]][index] = field
      for role_name, fields in roles.items():
        if not fields or sorted(fields) != list(range(len(fields))): raise ValueError(f'incomplete {name} {role_name} mappings')
      sources, destinations = (tuple(fields[index] for index in sorted(fields)) for fields in roles.values())
      count = max(len(sources), len(destinations))
      # Cat1 parallel moves fill a single encoded register operand consecutively.
      groups = tuple(tuple((names[index if len(names) > 1 else 0], index if len(names) == 1 else 0)
                           for index in range(count)) for names in (sources, destinations))
      record['move'] = repr(groups)
      names = []
      for ancestor in lineage:
        for case in ancestor.cases:
          if case.expr is None or not (variant := re.search(r'([a-z][a-z0-9]*)\.\{SRC_TYPE\}\{DST_TYPE\}\s+', case.display or '')):
            continue
          if (condition := _expression(bitset, case.expr, True)) is None:
            raise ValueError(f'unsupported move-name condition in {name}')
          names.append((condition, variant[1]))
      variants = ', '.join(f'({"None" if condition is None else "lambda f: " + condition}, {mnemonic!r})'
                           for condition, mnemonic in (*names, (None, move[1])))
      record['names'] = f'({variants},)'
    # The XML has no structured memory-space attribute; g/l/p[...] is its address-space notation.
    operands = display.split(',')
    if len(operands) != 3 or operands[-1].strip() != '{SIZE}': continue
    for index, operand in enumerate(operands[:2]):
      if (address := re.search(r'([a-z])\[\{(\w+)\}\{OFF\}\]', operand)) is None: continue
      if (data := re.search(r'\{(\w+)\}$', operands[1-index].strip())) is None: continue
      record['memory'] = repr((address[1], index == 1, data[1], address[2]))
  declarations = (
    ('ENUMS', 'dict[str, dict[int, str]]', enums),
    ('FLOAT_IMMEDIATES', 'dict[int, int]', floats),
  )
  return ['\n# Shared enum values and literal constants from Mesa.'] + [
    f'{name}: {annotation} = ' + pformat(value, width=110, sort_dicts=True) + '\n' for name, annotation, value in declarations]


def _collect_sources(isa: Any, selected: dict[str, Any], declarations: dict[str, dict[str, Any]],
                    records: dict[str, dict[str, Any]]) -> list[str]:
  """Flatten operand alternatives and nested fields into coordinates in the source word.

  XML field names and display notation are interpreted here, never while decoding.
  Relative operands have no supported value representation and produce no entries.
  """
  children: dict[str, list[str]] = {}
  for name, bitset in selected.items():
    if bitset.extends is not None: children.setdefault(bitset.extends, []).append(name)

  def defaults(bitset):
    fields = defaults(selected[bitset.extends]) if bitset.extends is not None else {}
    for case in bitset.cases:
      if case.expr is None: fields.update(case.fields)
    return fields

  def flag_mask(field, flag: str) -> int:
    values = {int(value.value, 0): flag in value.displayname for value in isa.enums[field.type].values.values()}
    for bit in range(field.high - field.low + 1):
      if all(bool(value & (1 << bit)) == enabled for value, enabled in values.items()): return 1 << (field.low + bit)
    raise ValueError(f'{field.type} does not encode {flag} in one bit')

  def flatten(name, offset=0, pattern=(0, 0), modifiers=(0, 0, 0), condition=None, assertion=None):
    if name in children:
      return [encoding for child in sorted(children[name]) for encoding in flatten(child, offset, pattern, modifiers, condition, assertion)]
    bitset = selected[name]
    fields = defaults(bitset)
    fixed = bitset.get_pattern()
    mask = (fixed.mask & ~fixed.dontcare) << offset
    pattern = (pattern[0] | mask, pattern[1] | (fixed.match << offset & mask))
    overrides = [case for case in bitset.cases if case.expr is not None and
                 any(field.__class__.__name__ == 'BitSetField' for field in case.fields.values())]
    # Cat1 float/integer display overrides all describe the same raw immediate payload.
    own_fields = _fields(bitset)
    raw_immediate = 'IMMED' in fields and 'IMMED' in own_fields and own_fields['IMMED'] is None
    if raw_immediate: overrides = []
    if any(not re.fullmatch(r'[A-Za-z_]\w*', isa.expressions[case.expr].expr.strip()) for case in overrides): return []
    cases = overrides + [next((case for case in bitset.cases if case.expr is None), None)]
    alternatives = []
    for case in cases:
      case_fields, selector, check = fields, condition, assertion
      if overrides:
        case_fields = defaults(selected[bitset.extends]) if bitset.extends is not None else {}
        if case is not None: case_fields.update(case.fields)
        if case is not None and case.expr is not None:
          if selector is not None: raise ValueError(f'nested operand conditions in {name}')
          selector = isa.expressions[case.expr].expr.strip()
        else:
          if offset: raise ValueError(f'nested operand assertions in {name}')
          check = name
      physical = {key: field for key, field in case_fields.items() if field.expr is None and
                  field.__class__.__name__ != 'BitSetAssertField'}
      absolute, negate, last = modifiers
      if 'ABSNEG' in physical:
        absolute |= flag_mask(physical['ABSNEG'], 'abs') << offset
        negate |= flag_mask(physical['ABSNEG'], 'neg') << offset
      if 'LAST' in physical: last |= 1 << (physical['LAST'].low + offset)
      nested = [field for field in physical.values() if field.type in selected]
      if len(nested) == 1:
        field, = nested
        alternatives.extend(flatten(field.type, offset + field.low, pattern, (absolute, negate, last), selector, check))
        continue
      component = (0, 0)
      half = None
      if 'GPR' in physical or 'CONST' in physical:
        key = 'GPR' if 'GPR' in physical else 'CONST'
        kind = 'gpr' if key == 'GPR' else 'const'
        field, swiz = physical[key], physical['SWIZ']
        component = (offset + swiz.low, swiz.high - swiz.low + 1)
      elif 'IMMED' in physical:
        field = physical['IMMED']
        kind = 'uint' if raw_immediate else field.type
        if kind == '#flut':
          # Float lookup precision is encoded by the operand, independent of FULL.
          display = next((case.display for case in bitset.cases if case.expr is None and case.display), '')
          half = bool(re.search(r'h\s*\{IMMED\}', display))
        elif kind not in ('int', 'uint'): raise ValueError(f'unsupported immediate type {name}: {kind}')
      else:
        continue
      value = (offset + field.low, field.high - field.low + 1)
      # Resolve the assertion here; the decoder does not look up XML bitsets.
      assertion = (0, 0)
      if check is not None:
        fixed_mask, fixed_value = _pattern(selected[check])
        assert_mask, assert_value = _assertions(selected[check], selected)
        assertion = (fixed_mask | assert_mask, fixed_value & ~assert_mask | assert_value)
      alternatives.append(dict(pattern=pattern, condition=selector, kind=kind, value=value, component=component,
                               half=half, absolute=absolute, negate=negate, last=last, assertion=assertion))
    return alternatives

  for name, record in records.items():
    sources = []
    for key, field in sorted(declarations[name].items()):
      if not re.fullmatch(r'SRC\d*', key) or field is None or field.type not in selected: continue
      bitset = selected[field.type]
      alternatives = ['OperandEncoding(' + ', '.join(f'{key}='
                                                    f'{_render_pattern(value) if key in ("pattern", "assertion") else repr(value)}'
                                                    for key, value in encoding.items()) + ')' for encoding in flatten(field.type)]
      repeat = key + '_R' if key + '_R' in declarations[name] else None
      negate = key + '_NEG' if key + '_NEG' in declarations[name] else None
      sources += [f'      SourceField(field={key!r}, bits={bitset.get_size()}, pattern={_render_pattern(_pattern(bitset), bitset)},',
                  f'        repeat={repeat!r}, negate={negate!r}, alternatives=(',
                  *[f'          {encoding},' for encoding in alternatives], '        )),']
    if sources: record['sources'] = '(\n' + '\n'.join(sources) + '\n    )'
  special = {}
  if '#reg-gpr' in selected:
    number = defaults(selected['#reg-gpr'])['GPR']
    for case in selected['#reg-gpr'].cases:
      display = re.fullmatch(r'([a-z])(\d+)\.\{SWIZ\}', case.display or '')
      if case.expr is None or display is None: continue
      for field in case.fields.values():
        if field.__class__.__name__ == 'BitSetAssertField' and (field.low, field.high) == (number.low, number.high):
          special[field.val] = (display[1], int(display[2]))
  register_fields = {key: (field.low, field.high - field.low + 1) for key, field in
                     defaults(selected['#reg-gpr']).items() if key in ('GPR', 'SWIZ')} if '#reg-gpr' in selected else {}
  return ['', 'REGISTER_FIELDS: dict[str, tuple[int, int]] = ' + repr(register_fields),
          'SPECIAL_REGISTERS: dict[int, tuple[str, int]] = ' + repr(special)]


def _pattern(bitset: Any) -> tuple[int, int]:
  pattern = bitset.get_pattern()
  mask = pattern.mask & ~pattern.dontcare
  return mask, pattern.match & mask


def _render_pattern(pattern: tuple[int, int], bitset: Any = None) -> str:
  """Emit XML bit positions and binary values, not opaque full-word integers."""
  mask, value = pattern
  if not mask: return '()'
  ranges = []
  ancestor = bitset
  while ancestor is not None and hasattr(ancestor, 'xml'):
    for node in ancestor.xml.findall('pattern'):
      high = int(node.get('high', node.get('pos')))
      for run in re.finditer('[01]+', node.text.strip()):
        ranges.append((high - run.start(), high - run.end() + 1))
    ancestor = ancestor.isa.bitsets[ancestor.extends] if ancestor.extends is not None else None
  # Flattened operand patterns and assertion masks no longer have individual XML nodes.
  if not ranges:
    bits = f'{mask:b}'
    ranges = [(len(bits) - run.start() - 1, len(bits) - run.end()) for run in re.finditer('1+', bits)]
  fields = [f'FixedBitField({high}, {low}, 0b{(value >> low) & ((1 << (high-low+1)) - 1):0{high-low+1}b})'
            for high, low in sorted(ranges, reverse=True)]
  return '(' + ', '.join(fields) + (',' if len(fields) == 1 else '') + ')'


def _assertions(bitset: Any, selected: dict[str, Any]) -> tuple[int, int]:
  mask = value = 0
  while True:
    for case in bitset.cases:
      if case.expr is not None: continue
      for field in case.fields.values():
        if field.__class__.__name__ != 'BitSetAssertField': continue
        field_mask = ((1 << (field.high - field.low + 1)) - 1) << field.low
        if (value ^ field.val << field.low) & mask & field_mask:
          raise ValueError(f'conflicting default assertions in {bitset.name}')
        mask |= field_mask
        value = (value & ~field_mask) | (field.val << field.low)
    if bitset.extends is None: return mask, value
    bitset = selected[bitset.extends]


def collect_instructions(isa: Any) -> tuple[dict[str, dict[str, Any]], list[str]]:
  """Resolve XML parents and collect each instruction's complete description."""
  selected = _selected_bitsets(isa)
  declarations: dict[str, dict[str, Any]] = {}
  records: dict[str, dict[str, Any]] = {}
  for bitset in sorted(selected.values(), key=lambda item: (_depth(item, selected), item.name)):
    fields = declarations.get(bitset.extends, {}).copy()
    fields.update(_fields(bitset))
    declarations[bitset.name] = fields
    if bitset.name.startswith('#'): continue

    physical: list[tuple[str, str, int, str]] = []
    constants: list[tuple[str, str, int, str]] = []
    derived: list[tuple[str, str, int, str]] = []
    for name, field in sorted(fields.items()):
      if field is None: continue
      width = field.high - field.low + 1
      if field.expr is None:
        physical.append((name, str(field.low), width, field.type))
      elif (expression := _field_expression(bitset, field)) is not None:
        entry = (name, f"lambda f: {expression}", width, field.type)
        # Derived expressions can depend on physical fields and boolean constants.
        (constants if expression in ("0", "1") else derived).append(entry)
    entries = {name: f'({origin}, {width}, {kind!r})' for name, origin, width, kind in physical + constants + derived}
    records[bitset.name] = dict(bits=bitset.get_size(), pattern=_render_pattern(_pattern(bitset), bitset), fields=entries)
    if (assertions := _assertions(bitset, selected)) != (0, 0): records[bitset.name]['assertions'] = _render_pattern(assertions)
  shared = _collect_properties(isa, selected, records) + _collect_sources(isa, selected, declarations, records)
  return records, shared


def render(isa: Any) -> dict[str, str]:
  instructions, shared = collect_instructions(isa)
  selected = _selected_bitsets(isa)
  # Use the actual XML parent, not whichever instruction sorts first.
  children_by_parent: dict[str, list[str]] = {}
  for name in sorted(instructions):
    children_by_parent.setdefault(selected[name].extends or name, []).append(name)
  header = f"""# Generated by test/mockgpu/qcom/generate.py; do not edit.
# ruff: noqa: E501
# Mesa {MESA_COMMIT}; A{GPU_ID}. Instruction and field names are verbatim from XML.
"""
  type_import = 'from test.mockgpu.qcom.ir3_types import FixedBitField, InstructionDescription, OperandEncoding, SourceField'
  bitset_lines = [header,
    '# Bitset identifiers are uppercase XML names without the leading #, with punctuation replaced by underscores.',
    '# Fields: (bit position or derived expression, width, XML type).',
    '# Context-dependent/conflicting fields are absent, never inherited by accident.',
    'import functools', type_import]
  defaults: dict[str, dict[str, Any]] = {}
  constructors: dict[str, str] = {}
  used_symbols: set[str] = set()
  for parent, names in sorted(children_by_parent.items()):
    symbol = re.sub(r'\W', '_', parent.removeprefix('#')).upper()
    if not symbol.isidentifier() or symbol in used_symbols: raise ValueError(f'invalid or conflicting XML bitset name: {parent}')
    used_symbols.add(symbol)
    first = instructions[names[0]]
    # Share the common prefix so per-instruction constants still precede expressions that read them.
    fields = {}
    for entries in zip(*(instructions[name]['fields'].items() for name in names)):
      if any(entry != entries[0] for entry in entries): break
      key, value = entries[0]
      fields[key] = value
    common = {key: fields if key == 'fields' else value for key, value in first.items()
              if key == 'fields' or key != 'pattern' and all(instructions[name].get(key) == value for name in names)}
    for name in names:
      constructors[name], defaults[name] = symbol, common
    bitset_lines += ['', f'# XML: {parent}', f'{symbol} = functools.partial(InstructionDescription,', *_arguments(common, indent=2), ')']
  lines = [header, 'from test.mockgpu.qcom import ir3_bitsets as bitsets', type_import,
           '', 'INSTRUCTIONS: dict[str, InstructionDescription] = {']
  for name, instruction in sorted(instructions.items()):
    symbol, common = f'bitsets.{constructors[name]}', defaults[name]
    overrides = {key: value for key, value in instruction.items() if common.get(key) != value}
    if 'fields' in overrides:
      overrides['fields'] = {key: value for key, value in instruction['fields'].items() if common['fields'].get(key) != value}
    if list(overrides) == ['pattern']:
      lines.append(f'  {name!r}: {symbol}(pattern={instruction["pattern"]}),')
    else:
      base = f'{symbol}.keywords["fields"]' if common['fields'] else None
      lines += [f'  {name!r}: {symbol}(', *_arguments(overrides, indent=4, base_fields=base), '  ),']
  lines += ['}', '', '# A names-only index; descriptions live in INSTRUCTIONS.',
            'CATEGORIES: dict[int, tuple[str, ...]] = {category: tuple(name for name, instruction in INSTRUCTIONS.items()',
            '  if instruction.category == category) for category in sorted({instruction.category for instruction in INSTRUCTIONS.values()',
            '    if instruction.category is not None})}']
  return {name: "\n".join(content).rstrip() + "\n" for name, content in (
    ("ir3_constants.py", [header, *shared]), ("ir3_bitsets.py", bitset_lines), ("ir3_raw.py", lines))}


def _arguments(values: dict[str, Any], indent: int, base_fields: str | None = None) -> list[str]:
  """Print constructor arguments, with explicit per-instruction field overrides."""
  lines = []
  for key, value in values.items():
    if key == 'fields':
      lines.append(' ' * indent + 'fields={')
      if base_fields is not None: lines.append(' ' * (indent + 2) + f'**{base_fields},')
      lines += [' ' * (indent + 2) + f'{name!r}: {field},' for name, field in value.items()]
      lines.append(' ' * indent + '},')
    else:
      # Sources are already multiline; their continuation indentation is based on a four-space argument.
      formatted = str(value).splitlines()
      lines.append(' ' * indent + f'{key}={formatted[0]}' + (',' if len(formatted) == 1 else ''))
      lines += [' ' * indent + line[4:] for line in formatted[1:]]
      if len(formatted) > 1: lines[-1] += ','
  return lines


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("-o", "--output", type=Path, default=OUTPUT, help="directory for the three generated files")
  parser.add_argument("--check", action="store_true", help="fail if output is stale")
  args = parser.parse_args(argv)
  rendered = render(fetch_isa())
  if args.check:
    for name, content in rendered.items():
      path = args.output / name
      if not path.is_file() or path.read_text() != content: raise SystemExit(f"{path} is out of date")
    return 0
  args.output.mkdir(parents=True, exist_ok=True)
  for name, content in rendered.items(): (args.output / name).write_text(content)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())

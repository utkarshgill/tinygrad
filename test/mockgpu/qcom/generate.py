"""Generate A630 encoding tables from Mesa's pinned ISA XML."""

from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import re
from pathlib import Path
from typing import Any

from tinygrad.helpers import fetch

MESA_COMMIT = "2ddb67c160f9c6e641b3848603b77a8945bea8da"
MESA_ROOT = f"https://raw.githubusercontent.com/chaotic-cx/mesa-mirror/{MESA_COMMIT}"
GPU_ID = 630
CACHE = Path("build") / "mesa-isa" / MESA_COMMIT
OUTPUT = Path(__file__).with_name("ir3_raw.py")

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
  expression = bitset.isa.expressions[field.expr].expr
  expression = re.sub(r'/\*.*?\*/', '', expression, flags=re.DOTALL)
  expression = ' '.join(expression.replace('&&', ' and ').replace('||', ' or ').split())
  try: tree = ast.parse(expression, mode='eval')
  except SyntaxError: return None
  scope = {}
  ancestor = bitset
  while ancestor is not None:
    for name, value, _ in _fields(ancestor):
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


def _fields(bitset: Any) -> list[tuple[str, Any | None, str | None]]:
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

  result: list[tuple[str, Any | None, str | None]] = []
  for name in sorted(declarations):
    rows = declarations[name]
    derived = [field for _, field in rows if getattr(field, "expr", None) is not None]
    physical = [(case, field) for case, field in rows if getattr(field, "expr", None) is None]
    if derived:
      if len(rows) == 1 and rows[0][0].expr is None:
        result.append((name, derived[0], None))
      else: result.append((name, None, "derived or mixed field"))
      continue

    signatures = {(field.low, field.high, field.type) for _, field in physical}
    if len(signatures) != 1:
      result.append((name, None, "conflicting raw layouts"))
    else:
      field = physical[0][1]
      size = bitset.get_size()
      if not isinstance(field.low, int) or not isinstance(field.high, int) or not 0 <= field.low <= field.high < size:
        raise ValueError(f"invalid {bitset.name}.{name} coordinates [{field.low}:{field.high}]")
      result.append((name, field, None))
  return result


def render_raw(isa: Any) -> str:
  """Resolve inheritance once, then share identical field layouts."""
  selected = _selected_bitsets(isa)
  declarations: dict[str, dict[str, Any]] = {}
  layouts: dict[tuple, str] = {}
  forms, assertions = [], []
  lines = [
    "# Generated by test/mockgpu/qcom/generate.py; do not edit.",
    f"# Mesa {MESA_COMMIT}; A{GPU_ID}. Names are the original XML names.",
    "# Fields: (bit position or derived expression, width, XML type).",
    "# Context-dependent/conflicting fields are absent, never inherited by accident.",
    "from collections.abc import Callable",
    "",
    "Field = tuple[int | Callable[[dict[str, int | bool]], int | bool], int, str]",
    "LAYOUTS: dict[str, dict[str, Field]] = {",
  ]
  for bitset in sorted(selected.values(), key=lambda item: (_depth(item, selected), item.name)):
    fields = declarations.get(bitset.extends, {}).copy()
    fields.update({name: field for name, field, _ in _fields(bitset)})
    declarations[bitset.name] = fields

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
    layout = tuple(physical + constants + derived)
    if layout not in layouts:
      layouts[layout] = bitset.name
      lines.append(f"  {bitset.name!r}: {{")
      for name, origin, width, kind in layout:
        lines.append(f"    {name!r}: ({origin}, {width}, {kind!r}),")
      lines.append("  },")

    pattern = bitset.get_pattern()
    mask = pattern.mask & ~pattern.dontcare
    forms.append(f"  {bitset.name!r}: ({bitset.get_size()}, ({mask:#x}, {pattern.match & mask:#x}), {layouts[layout]!r}),")

    assertion_mask = assertion_value = 0
    ancestor = bitset
    while True:
      for case in ancestor.cases:
        if case.expr is not None: continue
        for field in case.fields.values():
          if field.__class__.__name__ != 'BitSetAssertField': continue
          mask = ((1 << (field.high - field.low + 1)) - 1) << field.low
          if (assertion_value ^ field.val << field.low) & assertion_mask & mask:
            raise ValueError(f'conflicting default assertions in {bitset.name}')
          assertion_mask |= mask
          assertion_value = (assertion_value & ~mask) | (field.val << field.low)
      if ancestor.extends is None: break
      ancestor = selected[ancestor.extends]
    if assertion_mask:
      assertions.append(f"  {bitset.name!r}: ({assertion_mask:#x}, {assertion_value:#x}),")
  lines += [
    "}", "", "# Forms: (word width, (fixed-bit mask, value), field layout).",
    "FORMS: dict[str, tuple[int, tuple[int, int], str]] = {", *forms, "}", "",
    "# Default-case assertions are separate: an override may use those bits.",
    "ASSERTIONS: dict[str, tuple[int, int]] = {", *assertions, "}",
  ]
  return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("-o", "--output", type=Path, default=OUTPUT)
  parser.add_argument("--check", action="store_true", help="fail if output is stale")
  args = parser.parse_args(argv)
  rendered = render_raw(fetch_isa())
  if args.check:
    if not args.output.is_file() or args.output.read_text() != rendered:
      raise SystemExit(f"{args.output} is out of date")
    return 0
  args.output.write_text(rendered)
  return 0


if __name__ == "__main__":
  raise SystemExit(main())

"""Encoding descriptions used by the decoder; decoded instructions and values live in ir3.py."""
from collections.abc import Callable, Mapping
import dataclasses
from typing import NamedTuple

class FixedBitField(NamedTuple):
  high: int
  low: int
  value: int

def _compile_pattern(fields: tuple[FixedBitField, ...]) -> tuple[int, int]:
  """Compile fixed-bit requirements during record initialization, never during decoding."""
  mask = value = 0
  for field in fields:
    if not 0 <= field.low <= field.high or not 0 <= field.value < 1 << (field.high - field.low + 1):
      raise ValueError(f'invalid fixed bit field: {field}')
    field_mask = ((1 << (field.high - field.low + 1)) - 1) << field.low
    field_value = field.value << field.low
    if (value ^ field_value) & mask & field_mask: raise ValueError('conflicting fixed bit fields')
    mask |= field_mask
    value |= field_value
  return mask, value

Field = tuple[int | Callable[[dict[str, int | bool]], int | bool], int, str]

@dataclasses.dataclass(frozen=True)
class OperandEncoding:
  """One alternative for interpreting a source field: register, constant, or immediate."""
  condition: str | None
  kind: str
  value: tuple[int, int]
  component: tuple[int, int]
  half: bool | None
  absolute: int
  negate: int
  last: int
  pattern: tuple[FixedBitField, ...] = ()
  assertion: tuple[FixedBitField, ...] = ()
  mask: int = dataclasses.field(init=False, repr=False)
  match: int = dataclasses.field(init=False, repr=False)
  assertion_mask: int = dataclasses.field(init=False, repr=False)
  assertion_match: int = dataclasses.field(init=False, repr=False)

  def __post_init__(self):
    mask, match = _compile_pattern(self.pattern)
    object.__setattr__(self, 'mask', mask)
    object.__setattr__(self, 'match', match)
    mask, match = _compile_pattern(self.assertion)
    object.__setattr__(self, 'assertion_mask', mask)
    object.__setattr__(self, 'assertion_match', match)

@dataclasses.dataclass(frozen=True)
class SourceField:
  """One encoded instruction field, with alternative operand encodings tried in order."""
  field: str
  bits: int
  repeat: str | None
  negate: str | None
  alternatives: tuple[OperandEncoding, ...]
  pattern: tuple[FixedBitField, ...] = ()
  mask: int = dataclasses.field(init=False, repr=False)
  match: int = dataclasses.field(init=False, repr=False)

  def __post_init__(self):
    mask, match = _compile_pattern(self.pattern)
    object.__setattr__(self, 'mask', mask)
    object.__setattr__(self, 'match', match)

@dataclasses.dataclass(frozen=True)
class InstructionDescription:
  """Shared decoding rules for an XML instruction bitset, not a decoded instruction word."""
  bits: int
  fields: dict[str, Field]
  pattern: tuple[FixedBitField, ...] = ()
  assertions: tuple[FixedBitField, ...] = ()
  category: int | None = None
  category_pattern: tuple[FixedBitField, ...] = ()
  sources: tuple[SourceField, ...] = ()
  move: tuple[tuple[tuple[str, int], ...], tuple[tuple[str, int], ...]] | None = None
  branch: tuple[tuple[tuple[int, str, str], ...], str] | None = None
  memory: tuple[str, bool, str, str] | None = None
  names: tuple[tuple[Callable[[Mapping[str, int | bool]], bool] | None, str], ...] = ()
  mask: int = dataclasses.field(init=False, repr=False)
  match: int = dataclasses.field(init=False, repr=False)
  assertion_mask: int = dataclasses.field(init=False, repr=False)
  assertion_match: int = dataclasses.field(init=False, repr=False)
  category_mask: int = dataclasses.field(init=False, repr=False)
  category_match: int = dataclasses.field(init=False, repr=False)

  def __post_init__(self):
    mask, match = _compile_pattern(self.pattern)
    object.__setattr__(self, 'mask', mask)
    object.__setattr__(self, 'match', match)
    mask, match = _compile_pattern(self.assertions)
    object.__setattr__(self, 'assertion_mask', mask)
    object.__setattr__(self, 'assertion_match', match)
    mask, match = _compile_pattern(self.category_pattern)
    object.__setattr__(self, 'category_mask', mask)
    object.__setattr__(self, 'category_match', match)

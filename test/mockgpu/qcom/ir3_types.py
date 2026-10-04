"""Plain encoding descriptions with generator-resolved masks; decoded values live in ir3.py."""
from collections.abc import Callable, Mapping
import dataclasses

Field = tuple[int | Callable[[dict[str, int | bool]], int | bool], int, str]

@dataclasses.dataclass(frozen=True)
class OperandEncoding:
  """One alternative for interpreting a source field: register, constant, or immediate."""
  mask: int
  match: int
  condition: str | None
  kind: str
  value: tuple[int, int]
  component: tuple[int, int]
  half: bool | None
  absolute: int
  negate: int
  last: int
  assertion_mask: int = 0
  assertion_match: int = 0

@dataclasses.dataclass(frozen=True)
class SourceField:
  """One encoded instruction field, with alternative operand encodings tried in order."""
  field: str
  bits: int
  mask: int
  match: int
  repeat: str | None
  negate: str | None
  alternatives: tuple[OperandEncoding, ...]

@dataclasses.dataclass(frozen=True)
class InstructionDescription:
  """Shared decoding rules for an XML instruction bitset, not a decoded instruction word."""
  bits: int
  fields: dict[str, Field]
  mask: int
  match: int
  assertion_mask: int = 0
  assertion_match: int = 0
  category: int | None = None
  category_mask: int = 0
  category_match: int = 0
  sources: tuple[SourceField, ...] = ()
  move: tuple[tuple[tuple[str, int], ...], tuple[tuple[str, int], ...]] | None = None
  names: tuple[tuple[Callable[[Mapping[str, int | bool]], bool] | None, str], ...] = ()

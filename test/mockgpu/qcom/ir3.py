import functools, struct
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType

from test.mockgpu.qcom import ir3_raw as raw, ir3_constants as constants
from test.mockgpu.qcom.ir3_types import SourceField

CONTROL_CATEGORY = 0

def _matches(word: int, form: str, *, default: bool = False) -> bool:
  instruction = raw.INSTRUCTIONS[form]
  bits, mask, value = instruction.bits, instruction.mask, instruction.match
  if type(word) is not int or not 0 <= word < 1 << bits:
    raise ValueError(f'{form} word must be an unsigned {bits}-bit integer')
  if word & mask != value: return False
  mask, value = (instruction.assertion_mask, instruction.assertion_match) if default else (0, 0)
  return word & mask == value

def _read_fields(word: int, form: str) -> dict[str, int | bool]:
  instruction = raw.INSTRUCTIONS[form]
  bits = instruction.bits
  if type(word) is not int or not 0 <= word < 1 << bits:
    raise ValueError(f'{form} word must be an unsigned {bits}-bit integer')
  fields: dict[str, int | bool] = {}
  # The generator orders physical fields, constants, then dependent expressions.
  for name, (origin, width, kind) in instruction.fields.items():
    value = origin(fields) if callable(origin) else (word >> origin) & ((1 << width) - 1)
    if kind in ('bool', 'bool_inv'):
      fields[name] = bool(value)
    else:
      value &= (1 << width) - 1
      if kind in ('int', 'offset', 'branch') and value & (1 << (width - 1)): value -= 1 << width
      fields[name] = value
  return fields

def _match_form(word: int, forms: tuple[str, ...]) -> tuple[str, dict[str, int | bool]]:
  for form in forms:
    if _matches(word, form): return form, _read_fields(word, form)
  raise NotImplementedError(f'unsupported IR3 encoding {word:#x}')

@dataclass(frozen=True)
class IR3Register:
  kind: str
  number: int     # GPR
  component: int  # SWIZ

  @functools.cached_property
  def key(self) -> tuple: return self.kind, type(self.number), self.number, type(self.component), self.component

  def offset(self, amount: int) -> 'IR3Register':
    component = self.component + amount
    return IR3Register(self.kind, self.number + component // 4, component % 4)

@dataclass(frozen=True, eq=False)
class IR3Source:
  value: IR3Register | int | float
  repeat: bool = False
  absolute: bool = False
  negate: bool = False
  last: bool = False

  @property
  def _key(self):
    # Floating-point operands compare by bit pattern, including signed zero.
    value = struct.pack('<d', self.value) if isinstance(self.value, float) else self.value
    return type(self.value), value, self.repeat, self.absolute, self.negate, self.last

  def __eq__(self, other):
    if type(other) is not type(self): return NotImplemented
    return self._key == other._key

  def __hash__(self): return hash(self._key)

def _memory_info(bitset: str, data_type: int | None) -> tuple[str, bool, int]:
  instruction = raw.INSTRUCTIONS.get(bitset)
  suffix = constants.ENUMS['#type'].get(data_type, '') if data_type is not None else ''
  if instruction is None or instruction.memory is None or not suffix[1:].isdigit():
    raise ValueError(f'unsupported Cat6 instruction {bitset} type {data_type}')
  space, is_load, _, _ = instruction.memory
  return {'g': 'global', 'l': 'local', 'p': 'private'}[space], is_load, int(suffix[1:]) // 8

@dataclass(frozen=True)
class IR3Instruction:
  """One decoded word. Fields retain Mesa names; dsts/srcs are its decoded execution operands."""
  bitset: str
  dsts: tuple[IR3Register, ...]
  srcs: tuple[IR3Source, ...]
  fields: Mapping[str, int | bool] = field(default_factory=dict)
  word: int | None = field(default=None, compare=False)
  operands_decoded: bool = True

  def __post_init__(self):
    # Copy as well as protect: retaining the caller's dictionary would still permit mutation through an alias.
    object.__setattr__(self, 'fields', MappingProxyType(dict(self.fields)))

  @functools.cached_property
  def description(self):
    if self.bitset not in raw.INSTRUCTIONS: raise NotImplementedError(f'unsupported IR3 operation {self.bitset}')
    return raw.INSTRUCTIONS[self.bitset]

  @property
  def category(self) -> int: return self.description.category

  @property
  def repeat(self) -> int: return self.fields.get('REPEAT', 0)

  @property
  def jp(self) -> bool: return bool(self.fields.get('JP', False))

  @functools.cached_property
  def name(self) -> str:
    if self.description.move is not None:
      mnemonic = next(name for condition, name in self.description.names if condition is None or condition(self.fields))
      return f'{mnemonic}.{constants.ENUMS["#type"][self.fields["SRC_TYPE"]]}{constants.ENUMS["#type"][self.fields["DST_TYPE"]]}'
    if self.description.memory is not None: return f'{self.bitset}.{constants.ENUMS["#type"][self.fields["TYPE"]]}'
    if self.bitset in ('bar', 'fence'):
      return self.bitset + ''.join(f'.{flag.lower()}' for flag in ('G', 'L', 'R', 'W') if self.fields.get(flag, False))
    return self.bitset

  @functools.cached_property
  def repeated(self) -> tuple['IR3Instruction', ...]:
    return (self, *(replace(self, dsts=tuple(dst.offset(repeat) for dst in self.dsts),
      srcs=tuple(replace(source, value=source.value.offset(repeat))
                 if source.repeat and isinstance(source.value, IR3Register) else source for source in self.srcs))
      for repeat in range(1, self.repeat + 1)))

  @functools.cached_property
  def source_count(self) -> int:
    instruction = raw.INSTRUCTIONS[self.bitset]
    if instruction.move is not None: return len(instruction.move[0])
    if instruction.memory is not None: return 1 if instruction.memory[1] else 2
    return len(instruction.sources)

  @property
  def memory_space(self) -> str | None:
    return _memory_info(self.bitset, self.fields['TYPE'])[0] if self.description.memory is not None else None

  @functools.cached_property
  def dst(self) -> IR3Register | None:
    if len(self.dsts) > 1: raise ValueError(f'{self.name} has multiple destinations')
    return self.dsts[0] if self.dsts else None

  @functools.cached_property
  def registers(self) -> tuple[IR3Register, ...]:
    return self.dsts + tuple(source.value for source in self.srcs if isinstance(source.value, IR3Register))

  @functools.cached_property
  def has_source_value_modifier(self) -> bool:
    return any(source.absolute or source.negate for source in self.srcs)

  @functools.cached_property
  def effective_src_half(self) -> bool:
    if 'FULL' in self.fields: return not self.fields['FULL']
    widths = {source.value.kind in ('hr', 'hc') for source in self.srcs
              if isinstance(source.value, IR3Register) and source.value.kind in ('r', 'hr', 'c', 'hc')}
    if len(widths) > 1: raise NotImplementedError(f'{self.name} mixed source precision is not implemented')
    return True in widths

def _float_immediate(index: int, half: bool) -> float:
  if index not in constants.FLOAT_IMMEDIATES: raise ValueError(f'invalid IR3 float immediate {index}')
  value = struct.unpack('<f', constants.FLOAT_IMMEDIATES[index].to_bytes(4, 'little'))[0]
  return struct.unpack('<e', struct.pack('<e', value))[0] if half else value

def _register(kind: str, number: int, component: int, half: bool) -> IR3Register:
  if kind == 'r' and number in constants.SPECIAL_REGISTERS:
    kind, number = constants.SPECIAL_REGISTERS[number]
    if kind == 'a': raise NotImplementedError(f'address register {kind}{number} is not implemented')
  if half and kind in ('r', 'c'): kind = 'h' + kind
  return IR3Register(kind, number, component)

def _extract(encoded: int, field: tuple[int, int]) -> int:
  low, width = field
  return (encoded >> low) & ((1 << width) - 1)

def _decode_operand(encoded: int, source: SourceField, parameters: Mapping[str, int | bool], *, half: bool = False,
                    repeat: bool = False, last: bool = False) -> IR3Source:
  if type(encoded) is not int or not 0 <= encoded < 1 << source.bits:
    raise ValueError(f'{source.field} must be an unsigned {source.bits}-bit integer')
  if encoded & source.mask != source.match:
    raise NotImplementedError(f'unsupported IR3 encoding for {source.field}: {encoded:#x}')
  for encoding in source.alternatives:
    if encoded & encoding.mask != encoding.match: continue
    if encoding.condition is not None and not parameters[encoding.condition]: continue
    if encoded & encoding.assertion_mask != encoding.assertion_match:
      raise ValueError(f'invalid {source.field} constant source encoding')

    bits = _extract(encoded, encoding.value)
    value: IR3Register | int | float
    match encoding.kind:
      case 'gpr' | 'const':
        bank = 'r' if encoding.kind == 'gpr' else 'c'
        value = _register(bank, bits, _extract(encoded, encoding.component), half)
      case 'int':
        width = encoding.value[1]
        value = bits - (1 << width) if bits & (1 << (width - 1)) else bits
      case 'uint': value = bits
      case '#flut': value = _float_immediate(bits, bool(encoding.half))
      case _: raise NotImplementedError(f'unsupported operand kind {encoding.kind}')
    # A separate instruction field replaces embedded negation; LAST can occur in either location.
    negate = bool(parameters[source.negate]) if source.negate is not None else bool(encoded & encoding.negate)
    absolute = bool(encoded & encoding.absolute)
    last = last or bool(encoded & encoding.last)
    return IR3Source(value, repeat=repeat, absolute=absolute, negate=negate, last=last)
  raise NotImplementedError(f'unsupported IR3 encoding for {source.field}: {encoded:#x}')

def _decode_sources(form: str, fields: dict[str, int | bool], nop: int = 0) -> tuple[IR3Source, ...]:
  sources = []
  for source_field in raw.INSTRUCTIONS[form].sources:
    repeat = source_field.repeat is not None and bool(fields[source_field.repeat]) and nop == 0
    sources.append(_decode_operand(fields[source_field.field], source_field, fields, half=not fields['FULL'], repeat=repeat))
  return tuple(sources)

def _decode_gpr(value: int, half: bool = False) -> IR3Register:
  bits = max(low + width for low, width in constants.REGISTER_FIELDS.values())
  if type(value) is not int or not 0 <= value < 1 << bits: raise ValueError(f'register must be an unsigned {bits}-bit integer')
  return _register('r', _extract(value, constants.REGISTER_FIELDS['GPR']), _extract(value, constants.REGISTER_FIELDS['SWIZ']), half)

def _decode_cat0(name: str, fields: dict[str, int | bool], word: int) -> IR3Instruction:
  sources: tuple[IR3Source, ...] = ()
  if (branch := raw.INSTRUCTIONS[name].branch) is not None:
    predicates, offset = branch
    sources = tuple(IR3Source(IR3Register('p', register, fields[component]), negate=bool(fields[invert]))
                    for register, component, invert in predicates) + (IR3Source(fields[offset]),)
  return IR3Instruction(name, (), sources, fields, word)

def _decode_cat1(form: str, fields: dict[str, int | bool], word: int) -> IR3Instruction:
  instruction = raw.INSTRUCTIONS[form]
  if instruction.move is None: return IR3Instruction(form, (), (), fields, word, operands_decoded=False)
  if fields.get('DST_REL', False): raise NotImplementedError('relative Cat1 destination is not implemented')
  assert instruction.move is not None
  source_fields, destination_fields = instruction.move
  sources = tuple(_decode_operand(fields[name] + offset, next(source for source in instruction.sources if source.field == name),
                                  fields, half=bool(fields['HALF']),
                                  repeat=bool(fields.get('SRC_R', False)), last=bool(fields.get('LAST', False)))
                  for name, offset in source_fields)
  destinations = tuple(_decode_gpr(fields[name] + offset, bool(fields['DST_HALF'])) for name, offset in destination_fields)
  return IR3Instruction(form, destinations, sources, fields, word)

def _decode_alu(name: str, fields: dict[str, int | bool], word: int) -> IR3Instruction:
  # ir3-common.xml:#cat2-cat3-nop-encoding: without repeat, the first two source-repeat bits encode NOPs.
  nop = int(fields['SRC1_R']) | int(fields['SRC2_R']) << 1 if raw.INSTRUCTIONS[name].category in (2, 3) and fields['REPEAT'] == 0 else 0
  sources = _decode_sources(name, fields, nop)
  destination_half = bool(fields['DST_HALF'])
  destination = _decode_gpr(fields['DST'], destination_half)
  condition = constants.ENUMS['#cond'].get(fields['COND']) if 'COND' in fields else None
  if 'COND' in fields and condition is None: raise ValueError(f'invalid IR3 condition {fields["COND"]}')
  return IR3Instruction(name, (destination,), sources, fields, word)

def _decode_cat6(form: str, fields: dict[str, int | bool], word: int) -> IR3Instruction:
  instruction = raw.INSTRUCTIONS[form]
  if instruction.memory is None: return IR3Instruction(form, (), (), fields, word, operands_decoded=False)
  try:
    _, is_load, element_bytes = _memory_info(form, fields['TYPE'])
  except (KeyError, ValueError): raise NotImplementedError(f'unsupported {form} type {fields["TYPE"]}') from None
  assert instruction.memory is not None
  _, _, data_field, address_field = instruction.memory
  data = _decode_gpr(fields[data_field], element_bytes < 4)
  sources = (IR3Source(_decode_gpr(fields[address_field])),) + (() if is_load else (IR3Source(data),))
  return IR3Instruction(form, (data,) if is_load else (), sources, fields, word)

def _decode_instruction(word: int) -> IR3Instruction:
  category = next(category for category, names in raw.CATEGORIES.items()
                  if word & raw.INSTRUCTIONS[names[0]].category_mask == raw.INSTRUCTIONS[names[0]].category_match)
  name, fields = _match_form(word, raw.CATEGORIES[category])
  match category:
    case 0: return _decode_cat0(name, fields, word)
    case 1: return _decode_cat1(name, fields, word)
    case 2 | 3 | 4: return _decode_alu(name, fields, word)
    case 6: return _decode_cat6(name, fields, word)
    case 7: return IR3Instruction(name, (), (), fields, word)
    case _: return IR3Instruction(name, (), (), fields, word, operands_decoded=False)

def decode_ir3(code: bytes) -> list[IR3Instruction]:
  if len(code) % 8: raise ValueError('IR3 code size must be a multiple of 8 bytes')
  return [_decode_instruction(int.from_bytes(code[offset:offset + 8], 'little')) for offset in range(0, len(code), 8)]

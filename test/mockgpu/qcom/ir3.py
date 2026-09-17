import functools, struct
from dataclasses import dataclass, replace

from tinygrad.runtime.autogen import mesa
from test.mockgpu.qcom import ir3_raw as raw, ir3_constants as constants
from test.mockgpu.qcom.ir3_types import Source

CONTROL_CATEGORY = 0
_MOVES = {name: instruction for instruction in raw.INSTRUCTIONS.values() if instruction.move is not None for _, name in instruction.names}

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

def _move_types(name: str) -> tuple[int, int]:
  prefix, _, suffix = name.partition('.')
  if prefix in _MOVES:
    for source, source_name in constants.ENUMS['#type'].items():
      for destination, destination_name in constants.ENUMS['#type'].items():
        if suffix == source_name + destination_name: return source, destination
  raise ValueError(f'unsupported Cat1 instruction {name}')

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

@dataclass(frozen=True)
class MemoryOperands:
  address: IR3Register
  value: IR3Register | None
  offset: int
  components: int
  element_bytes: int

def _memory_info(name: str) -> tuple[str, bool, int]:
  form, _, suffix = name.partition('.')
  instruction = raw.INSTRUCTIONS.get(form)
  if instruction is None or instruction.memory is None or suffix not in constants.ENUMS['#type'].values() or not suffix[1:].isdigit():
    raise ValueError(f'unsupported Cat6 instruction {name}')
  space, is_load, _, _ = instruction.memory
  return {'g': 'global', 'l': 'local', 'p': 'private'}[space], is_load, int(suffix[1:]) // 8

# Recognition indexes contain names only; all metadata stays on the instruction.
_CAT1_FORMS = tuple(name for name, instruction in raw.INSTRUCTIONS.items() if instruction.move is not None)
_CAT6_FORMS = tuple(name for name, instruction in raw.INSTRUCTIONS.items() if instruction.memory is not None)

@dataclass(frozen=True)
class IR3Instruction:
  category: int
  name: str
  dsts: tuple[IR3Register, ...]
  srcs: tuple[IR3Source, ...]
  sy: bool = False
  ss: bool = False
  jp: bool = False
  sat: bool = False
  repeat: int = 0
  nop: int = 0
  ul: bool = False
  ei: bool = False
  condition: str | None = None
  src_half: bool | None = None
  dst_half: bool | None = None
  memory: MemoryOperands | None = None
  rounding: int = mesa.ROUND_ZERO

  @functools.cached_property
  def repeated(self) -> tuple['IR3Instruction', ...]:
    return (self, *(replace(self, dsts=tuple(dst.offset(repeat) for dst in self.dsts),
      srcs=tuple(replace(source, value=source.value.offset(repeat))
                 if source.repeat and isinstance(source.value, IR3Register) else source for source in self.srcs))
      for repeat in range(1, self.repeat + 1)))

  @functools.cached_property
  def source_count(self) -> int:
    if self.category == 1:
      move = _MOVES[self.name.partition('.')[0]].move
      assert move is not None
      return len(move[0])
    return len(raw.INSTRUCTIONS[self.name].sources)

  @functools.cached_property
  def src_type(self) -> int | None:
    return _move_types(self.name)[0] if self.category == 1 else None

  @functools.cached_property
  def dst_type(self) -> int | None:
    return _move_types(self.name)[1] if self.category == 1 else None

  @property
  def memory_space(self) -> str | None:
    return _memory_info(self.name)[0] if self.category == 6 else None

  @functools.cached_property
  def dst(self) -> IR3Register | None:
    if len(self.dsts) > 1: raise ValueError(f'{self.name} has multiple destinations')
    return self.dsts[0] if self.dsts else None

  @functools.cached_property
  def registers(self) -> tuple[IR3Register, ...]:
    registers = tuple(source.value for source in self.srcs if isinstance(source.value, IR3Register))
    registers = self.dsts + registers
    if self.memory is not None:
      registers += (self.memory.address,)
      if self.memory.value is not None: registers += (self.memory.value,)
    return registers

  @functools.cached_property
  def has_source_value_modifier(self) -> bool:
    return any(source.absolute or source.negate for source in self.srcs)

  @functools.cached_property
  def effective_src_half(self) -> bool:
    if self.src_half is not None: return self.src_half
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

def _decode_operand(encoded: int, source: Source, parameters: dict[str, int | bool], *, half: bool = False,
                    repeat: bool = False, negate: bool | None = None, last: bool = False) -> IR3Source:
  if type(encoded) is not int or not 0 <= encoded < 1 << source.bits:
    raise ValueError(f'{source.field} must be an unsigned {source.bits}-bit integer')
  mask, pattern = source.mask, source.match
  if encoded & mask != pattern: raise NotImplementedError(f'unsupported IR3 encoding for {source.field}: {encoded:#x}')
  for operand in source.operands:
    mask, pattern = operand.mask, operand.match
    if encoded & mask != pattern or operand.condition is not None and not parameters[operand.condition]: continue
    mask, expected = operand.assertion_mask, operand.assertion_match
    if encoded & mask != expected: raise ValueError(f'invalid {source.field} constant source encoding')
    bits = _extract(encoded, operand.value)
    value: IR3Register | int | float
    match operand.kind:
      case 'gpr' | 'const':
        value = _register('r' if operand.kind == 'gpr' else 'c', bits, _extract(encoded, operand.component), half)
      case 'int': value = bits - (1 << operand.value[1]) if bits & (1 << (operand.value[1] - 1)) else bits
      case 'uint': value = bits
      case '#flut': value = _float_immediate(bits, bool(operand.half))
      case _: raise NotImplementedError(f'unsupported operand kind {operand.kind}')
    return IR3Source(value, repeat=repeat, absolute=bool(encoded & operand.absolute),
                     negate=bool(encoded & operand.negate) if negate is None else negate, last=bool(encoded & operand.last) or last)
  raise NotImplementedError(f'unsupported IR3 encoding for {source.field}: {encoded:#x}')

def _decode_sources(form: str, fields: dict[str, int | bool], nop: int = 0) -> tuple[IR3Source, ...]:
  return tuple(_decode_operand(fields[source.field], source, fields, half=not fields['FULL'],
                               repeat=bool(fields[source.repeat]) and nop == 0 if source.repeat is not None else False,
                               negate=bool(fields[source.negate]) if source.negate is not None else None)
               for source in raw.INSTRUCTIONS[form].sources)

def _decode_gpr(value: int, half: bool = False) -> IR3Register:
  bits = max(low + width for low, width in constants.REGISTER_FIELDS.values())
  if type(value) is not int or not 0 <= value < 1 << bits: raise ValueError(f'register must be an unsigned {bits}-bit integer')
  return _register('r', _extract(value, constants.REGISTER_FIELDS['GPR']), _extract(value, constants.REGISTER_FIELDS['SWIZ']), half)

def _decode_cat0(word: int) -> IR3Instruction:
  name, fields = _match_form(word, raw.CATEGORIES[CONTROL_CATEGORY])
  repeat, eq = fields['REPEAT'], fields['EQ']
  sources: tuple[IR3Source, ...] = ()
  if eq: raise NotImplementedError(f'{name} EQ is not implemented')
  if name in ('jump', 'br', 'brao', 'predt', 'predf', 'prede') and repeat:
    raise NotImplementedError(f'{name} repeat is not implemented')
  if (branch := raw.INSTRUCTIONS[name].branch) is not None:
    predicates, offset = branch
    sources = tuple(IR3Source(IR3Register('p', register, fields[component]), negate=bool(fields[invert]))
                    for register, component, invert in predicates) + (IR3Source(fields[offset]),)
  return IR3Instruction(CONTROL_CATEGORY, name, (), sources, sy=bool(fields['SY']), ss=bool(fields['SS']), jp=bool(fields['JP']), repeat=repeat)

def _decode_cat1(word: int) -> IR3Instruction:
  form, fields = _match_form(word, _CAT1_FORMS)
  instruction = raw.INSTRUCTIONS[form]
  types, rounding = (fields['SRC_TYPE'], fields['DST_TYPE']), fields['ROUND']
  if rounding != mesa.ROUND_ZERO and (rounding != mesa.ROUND_EVEN or
                                    types not in ((mesa.TYPE_F32, mesa.TYPE_F16), (mesa.TYPE_U16, mesa.TYPE_F16))):
    raise NotImplementedError(f'unsupported Cat1 rounding mode {rounding}')
  if fields.get('DST_REL', False): raise NotImplementedError('relative Cat1 destination is not implemented')
  assert instruction.move is not None
  source_fields, destination_fields = instruction.move
  sources = tuple(_decode_operand(fields[name] + offset, next(source for source in instruction.sources if source.field == name),
                                  fields, half=bool(fields['HALF']),
                                  repeat=bool(fields.get('SRC_R', False)), last=bool(fields.get('LAST', False)))
                  for name, offset in source_fields)
  destinations = tuple(_decode_gpr(fields[name] + offset, bool(fields['DST_HALF'])) for name, offset in destination_fields)
  mnemonic = next(name for condition, name in instruction.names if condition is None or condition(fields))
  name = f'{mnemonic}.{constants.ENUMS["#type"][types[0]]}{constants.ENUMS["#type"][types[1]]}'
  return IR3Instruction(1, name, destinations, sources, sy=bool(fields['SY']), ss=bool(fields['SS']), jp=bool(fields['JP']),
                        sat=bool(fields['DM']), repeat=fields.get('REPEAT', 0), ul=bool(fields['UL']), rounding=rounding)

def _decode_cat2(word: int) -> IR3Instruction:
  name, fields = _match_form(word, raw.CATEGORIES[2])
  half, repeat = not fields['FULL'], fields['REPEAT']
  # With no repeat, the source-repeat bits encode the NOP count.
  nop = int(fields['SRC1_R']) | int(fields['SRC2_R']) << 1 if repeat == 0 else 0
  sources = _decode_sources(name, fields, nop)
  destination_half = bool(fields['DST_HALF'])
  destination = _decode_gpr(fields['DST'], destination_half)
  condition = constants.ENUMS['#cond'].get(fields['COND']) if 'COND' in fields else None
  if 'COND' in fields and condition is None: raise ValueError(f'invalid IR3 condition {fields["COND"]}')
  return IR3Instruction(2, name, (destination,), sources, sy=bool(fields['SY']), ss=bool(fields['SS']),
                        jp=bool(fields['JP']), sat=bool(fields['SAT']), repeat=repeat, nop=nop, ul=bool(fields['UL']),
                        ei=bool(fields['EI']), condition=condition, src_half=half, dst_half=destination_half)

def _decode_cat3(word: int) -> IR3Instruction:
  name, fields = _match_form(word, raw.CATEGORIES[3])
  half, repeat = not fields['FULL'], fields['REPEAT']
  # ir3-common.xml:#cat2-cat3-nop-encoding uses only the first two bits.
  nop = int(fields['SRC1_R']) | int(fields['SRC2_R']) << 1 if repeat == 0 else 0
  sources = _decode_sources(name, fields, nop)
  destination_half = bool(fields['DST_HALF'])
  destination = _decode_gpr(fields['DST'], destination_half)
  return IR3Instruction(3, name, (destination,), sources, sy=bool(fields['SY']), ss=bool(fields['SS']),
                        jp=bool(fields['JP']), sat=bool(fields['SAT']), repeat=repeat, nop=nop, ul=bool(fields['UL']),
                        src_half=half, dst_half=destination_half)

def _decode_cat4(word: int) -> IR3Instruction:
  name, fields = _match_form(word, raw.CATEGORIES[4])
  half = not fields['FULL']
  destination_half = bool(fields['DST_HALF'])
  destination = _decode_gpr(fields['DST'], destination_half)
  sources = _decode_sources(name, fields)
  return IR3Instruction(category=4, name=name, dsts=(destination,), srcs=sources, sy=bool(fields['SY']),
                        ss=bool(fields['SS']), jp=bool(fields['JP']), sat=bool(fields['SAT']),
                        repeat=fields['REPEAT'], ul=bool(fields['UL']), src_half=half, dst_half=destination_half)

def _decode_cat6(word: int) -> IR3Instruction:
  form, fields = _match_form(word, _CAT6_FORMS)
  instruction = raw.INSTRUCTIONS[form]
  try:
    suffix = constants.ENUMS['#type'][fields['TYPE']]
    name = f'{form}.{suffix}'
    _, is_load, element_bytes = _memory_info(name)
  except (KeyError, ValueError): raise NotImplementedError(f'unsupported {form} type {fields["TYPE"]}') from None
  if form == 'stg' and not fields['DST_OFF']: raise NotImplementedError('stg requires an immediate destination offset')
  if not 1 <= fields['SIZE'] <= 4: raise ValueError(f'invalid {name} size {fields["SIZE"]}')
  assert instruction.memory is not None
  _, _, data_field, address_field = instruction.memory
  data = _decode_gpr(fields[data_field], element_bytes < 4)
  memory = MemoryOperands(address=_decode_gpr(fields[address_field]), value=None if is_load else data,
                          offset=fields['OFF'], components=fields['SIZE'], element_bytes=element_bytes)
  return IR3Instruction(6, name, (data,) if is_load else (), (), sy=bool(fields['SY']), jp=bool(fields['JP']), memory=memory)

def _decode_cat7(word: int) -> IR3Instruction:
  _, fields = _match_form(word, ('bar',))
  if tuple(fields[flag] for flag in ('G', 'L', 'R', 'W')) != (True, False, False, False):
    raise NotImplementedError('only bar.g is implemented')
  return IR3Instruction(7, 'bar.g', (), (), sy=bool(fields['SY']), ss=bool(fields['SS']), jp=bool(fields['JP']))

def _decode_instruction(word: int) -> IR3Instruction:
  category = next(category for category, names in raw.CATEGORIES.items()
                  if word & raw.INSTRUCTIONS[names[0]].category_mask == raw.INSTRUCTIONS[names[0]].category_match)
  match category:
    case 0: return _decode_cat0(word)
    case 1: return _decode_cat1(word)
    case 2: return _decode_cat2(word)
    case 3: return _decode_cat3(word)
    case 4: return _decode_cat4(word)
    case 6: return _decode_cat6(word)
    case 7: return _decode_cat7(word)
    case _: raise NotImplementedError(f'unsupported IR3 category {category}')

def decode_ir3(code: bytes) -> list[IR3Instruction]:
  if len(code) % 8: raise ValueError('IR3 code size must be a multiple of 8 bytes')
  return [_decode_instruction(int.from_bytes(code[offset:offset + 8], 'little')) for offset in range(0, len(code), 8)]

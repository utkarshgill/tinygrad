import struct
from dataclasses import dataclass, field

from tinygrad.runtime.autogen import mesa
from test.mockgpu.qcom import ir3_raw as raw

_FLOAT_IMMEDIATE_BITS = (
  0x00000000, 0x3f000000, 0x3f800000, 0x40000000,
  0x402df854, 0x40490fdb, 0x3ea2f983, 0x3f317218,
  0x3fb8aa3b, 0x3e9a209b, 0x40549a78, 0x40800000,
)

_CONDITION_SUFFIXES = {
  mesa.IR3_COND_LT: 'lt', mesa.IR3_COND_LE: 'le', mesa.IR3_COND_GT: 'gt',
  mesa.IR3_COND_GE: 'ge', mesa.IR3_COND_EQ: 'eq', mesa.IR3_COND_NE: 'ne',
}

# Supported operations; encodings and layouts come from Mesa.
_CAT0_FORMS = ('nop', 'end', 'jump', 'br', 'brao', 'predt', 'predf', 'prede')
_CAT1_FORMS = ('mov-gpr', 'mov-const', 'mov-immed', 'swz', 'gat', 'sct')
_CAT2_FORMS = (
  'add.f', 'max.f', 'mul.f', 'cmps.f', 'absneg.f', 'floor.f', 'add.u', 'sub.u', 'cmps.u', 'cmps.s',
  'min.u', 'max.u', 'min.s', 'max.s', 'absneg.s', 'and.b', 'or.b', 'not.b', 'xor.b', 'mull.u', 'shl.b', 'shr.b', 'ashr.b',
)
_CAT3_FORMS = ('madsh.m16', 'mad.f32', 'sel.b16', 'sel.b32', 'shrg')
_CAT4_FORMS = ('rcp', 'rsq', 'log2', 'exp2', 'sin', 'cos', 'sqrt', 'hrsq', 'hlog2', 'hexp2')
_CAT6_FORMS = ('ldg', 'ldl', 'ldp', 'stg', 'stl', 'stp')
_CATEGORIES = tuple(f'#instruction-cat{category}' for category in range(8))

def _matches(word: int, form: str, *, default: bool = False) -> bool:
  bits, (mask, value), _ = raw.FORMS[form]
  if type(word) is not int or not 0 <= word < 1 << bits:
    raise ValueError(f'{form} word must be an unsigned {bits}-bit integer')
  if word & mask != value: return False
  mask, value = raw.ASSERTIONS.get(form, (0, 0)) if default else (0, 0)
  return word & mask == value

def _read_fields(word: int, form: str) -> dict[str, int | bool]:
  bits, _, layout = raw.FORMS[form]
  if type(word) is not int or not 0 <= word < 1 << bits:
    raise ValueError(f'{form} word must be an unsigned {bits}-bit integer')
  fields: dict[str, int | bool] = {}
  # The generator orders physical fields, constants, then dependent expressions.
  for name, (origin, width, kind) in raw.LAYOUTS[layout].items():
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

_CAT1_OPS = {
  (mesa.TYPE_U32, mesa.TYPE_U32): 'mov.u32u32',
  (mesa.TYPE_U16, mesa.TYPE_U16): 'mov.u16u16',
  (mesa.TYPE_U8, mesa.TYPE_U8): 'mov.u8u8',
  (mesa.TYPE_U16, mesa.TYPE_F16): 'cov.u16f16',
  (mesa.TYPE_U16, mesa.TYPE_S32): 'cov.u16s32',
  (mesa.TYPE_U16, mesa.TYPE_F32): 'cov.u16f32',
  (mesa.TYPE_S16, mesa.TYPE_F32): 'cov.s16f32',
  (mesa.TYPE_F16, mesa.TYPE_F32): 'cov.f16f32',
  (mesa.TYPE_F32, mesa.TYPE_F16): 'cov.f32f16',
  (mesa.TYPE_U8, mesa.TYPE_S16): 'cov.u8s16',
  (mesa.TYPE_U8, mesa.TYPE_S32): 'cov.u8s32',
  (mesa.TYPE_S32, mesa.TYPE_F32): 'cov.s32f32',
  (mesa.TYPE_F32, mesa.TYPE_S32): 'cov.f32s32',
}

# Named construction is convenient in tests; decoded instructions supply the XML types directly.
_CAT1_TYPES = {name: types for types, name in _CAT1_OPS.items()}
_CAT1_TYPES.update({f'{form}.{name.split(".", 1)[1]}': types
                   for form in ('swz', 'gat', 'sct') for types, name in _CAT1_OPS.items()})

@dataclass(frozen=True)
class IR3Register:
  kind: str
  number: int     # GPR
  component: int  # SWIZ

@dataclass(frozen=True)
class IR3Source:
  value: IR3Register | int | float = field(compare=False)
  repeat: bool = False
  absolute: bool = False
  negate: bool = False
  last: bool = False
  _value_key: tuple[type, object] = field(init=False, repr=False)

  def __post_init__(self):
    value = self.value
    value_key = (type(value), struct.pack('<d', value) if isinstance(value, float) else value)
    object.__setattr__(self, '_value_key', value_key)

@dataclass(frozen=True)
class MemoryOperands:
  address: IR3Register
  value: IR3Register | None
  offset: int
  components: int
  element_bytes: int

_MEMORY_FORMS = {
  # memory space, load, bytes per element
  'ldg.u8': ('global', True, 1), 'ldg.f16': ('global', True, 2), 'ldg.u16': ('global', True, 2), 'ldg.u32': ('global', True, 4),
  'stg.u8': ('global', False, 1), 'stg.f16': ('global', False, 2), 'stg.u16': ('global', False, 2), 'stg.u32': ('global', False, 4),
  'ldl.u32': ('local', True, 4), 'stl.u8': ('local', False, 1), 'stl.u32': ('local', False, 4),
  'ldp.u8': ('private', True, 1), 'ldp.f16': ('private', True, 2), 'ldp.u16': ('private', True, 2), 'ldp.u32': ('private', True, 4),
  'stp.u8': ('private', False, 1), 'stp.f16': ('private', False, 2), 'stp.u16': ('private', False, 2), 'stp.u32': ('private', False, 4),
}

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
  src_type: int | None = None
  dst_type: int | None = None

  def __post_init__(self):
    if self.category == 1 and self.src_type is None and self.dst_type is None:
      if self.name not in _CAT1_TYPES: raise ValueError(f'unsupported Cat1 instruction {self.name}')
      source_type, destination_type = _CAT1_TYPES[self.name]
      object.__setattr__(self, 'src_type', source_type)
      object.__setattr__(self, 'dst_type', destination_type)
    if self.category == 1 and (self.src_type is None or self.dst_type is None):
      raise ValueError('Cat1 requires both source and destination types')
    if self.memory is not None and self.category != 6:
      raise ValueError(f'{self.name} has memory operands outside Cat6')
    if self.category != 6:
      return
    if self.srcs:
      raise ValueError(f'{self.name} Cat6 memory operands must use the memory field')
    try: _, is_load, expected_bytes = _MEMORY_FORMS[self.name]
    except KeyError: raise ValueError(f'unsupported Cat6 instruction {self.name}') from None
    if self.memory is None:
      raise ValueError(f'{self.name} requires memory operands')

    operands = self.memory
    if not isinstance(operands, MemoryOperands):
      raise ValueError(f'{self.name} requires MemoryOperands')
    if not isinstance(operands.address, IR3Register) or operands.address.kind != 'r':
      raise ValueError(f'{self.name} requires an r address register')
    if type(operands.offset) is not int:
      raise ValueError(f'{self.name} requires a signed integer offset')
    if type(operands.components) is not int or not 1 <= operands.components <= 4:
      raise ValueError(f'{self.name} requires 1 to 4 components')
    if type(operands.element_bytes) is not int or operands.element_bytes != expected_bytes:
      raise ValueError(f'{self.name} requires {expected_bytes}-byte elements')
    expected_kind = 'hr' if expected_bytes in (1, 2) else 'r'

    if is_load:
      destination = self.dst
      if not isinstance(destination, IR3Register):
        raise ValueError(f'{self.name} requires a destination register')
      if operands.value is not None:
        raise ValueError(f'{self.name} cannot have a store value register')
      if destination.kind != expected_kind:
        raise ValueError(f'{self.name} requires a {expected_kind} destination')
    else:
      if self.dst is not None:
        raise ValueError(f'{self.name} cannot have a destination register')
      if not isinstance(operands.value, IR3Register):
        raise ValueError(f'{self.name} requires a value register')
      if operands.value.kind != expected_kind:
        raise ValueError(f'{self.name} requires a {expected_kind} value register')

  @property
  def memory_space(self) -> str | None:
    form = _MEMORY_FORMS.get(self.name)
    return form[0] if form is not None else None

  @property
  def dst(self) -> IR3Register | None:
    if len(self.dsts) > 1: raise ValueError(f'{self.name} has multiple destinations')
    return self.dsts[0] if self.dsts else None

  @property
  def registers(self) -> tuple[IR3Register, ...]:
    registers = tuple(source.value for source in self.srcs if isinstance(source.value, IR3Register))
    registers = self.dsts + registers
    if self.memory is not None:
      registers += (self.memory.address,)
      if self.memory.value is not None: registers += (self.memory.value,)
    return registers

  def has_source_value_modifier(self) -> bool:
    return any(source.absolute or source.negate for source in self.srcs)

  @property
  def effective_src_half(self) -> bool:
    if self.src_half is not None: return self.src_half
    widths = {source.value.kind in ('hr', 'hc') for source in self.srcs
              if isinstance(source.value, IR3Register) and source.value.kind in ('r', 'hr', 'c', 'hc')}
    if len(widths) > 1: raise NotImplementedError(f'{self.name} mixed source precision is not implemented')
    return True in widths

def _float_immediate(index: int, half: bool) -> float:
  if index not in range(len(_FLOAT_IMMEDIATE_BITS)): raise ValueError(f'invalid IR3 float immediate {index}')
  value = struct.unpack('<f', _FLOAT_IMMEDIATE_BITS[index].to_bytes(4, 'little'))[0]
  return struct.unpack('<e', struct.pack('<e', value))[0] if half else value

def _decode_multisrc(encoded: int, half: bool, repeat: bool) -> IR3Source:
  form, fields = _match_form(encoded, ('#multisrc-gpr', '#multisrc-const', '#mulitsrc-immed',
                                       '#multisrc-immed-flut-full', '#multisrc-immed-flut-half'))
  value: IR3Register | int | float
  last = False
  match form:
    case '#multisrc-gpr':
      value, last = _decode_gpr(fields['SRC'], half), bool(fields['LAST'])
    case '#multisrc-const':
      number, component = divmod(fields['SRC'], 4)
      value = IR3Register('hc' if half else 'c', number, component)
    case '#mulitsrc-immed': value = fields['IMMED']
    case '#multisrc-immed-flut-full' | '#multisrc-immed-flut-half':
      value = _float_immediate(fields['IMMED'], form == '#multisrc-immed-flut-half')
    case _: raise AssertionError(form)
  absneg = fields['ABSNEG']
  return IR3Source(value, repeat=repeat, absolute=bool(absneg & 2), negate=bool(absneg & 1), last=last)

def _decode_gpr(value: int, half: bool = False) -> IR3Register:
  # ir3-common.xml:#reg-gpr: GPR and SWIZ; 61=a0, 62=p0.
  fields = _read_fields(value, '#reg-gpr')
  number, component = fields['GPR'], fields['SWIZ']
  if number == 62: return IR3Register('p', 0, component)
  if number == 61: raise NotImplementedError('address register a0 is not implemented')
  return IR3Register('hr' if half else 'r', number, component)

def _decode_cat0(word: int) -> IR3Instruction:
  name, fields = _match_form(word, _CAT0_FORMS)
  repeat, eq = fields['REPEAT'], fields['EQ']
  sources: tuple[IR3Source, ...] = ()
  if eq: raise NotImplementedError(f'{name} EQ is not implemented')
  if name in ('jump', 'br', 'brao', 'predt', 'predf', 'prede') and repeat:
    raise NotImplementedError(f'{name} repeat is not implemented')
  if name in ('jump', 'br', 'brao'):
    count = {'jump': 0, 'br': 1, 'brao': 2}[name]
    sources = tuple(IR3Source(IR3Register('p', 0, fields[f'COMP{slot}']), negate=bool(fields[f'INV{slot}']))
                    for slot in range(1, count + 1)) + (IR3Source(fields['IMMED']),)
  return IR3Instruction(0, name, (), sources, sy=bool(fields['SY']), ss=bool(fields['SS']), jp=bool(fields['JP']), repeat=repeat)

def _decode_cat1(word: int) -> IR3Instruction:
  form, fields = _match_form(word, _CAT1_FORMS)
  types = (fields['SRC_TYPE'], fields['DST_TYPE'])
  rounding = fields['ROUND']
  if rounding != mesa.ROUND_ZERO:
    if rounding != mesa.ROUND_EVEN or types not in ((mesa.TYPE_F32, mesa.TYPE_F16), (mesa.TYPE_U16, mesa.TYPE_F16)):
      raise NotImplementedError(f'unsupported Cat1 rounding mode {rounding}')
  if types not in _CAT1_OPS: raise NotImplementedError(f'unsupported Cat1 type conversion {types[0]}/{types[1]}')

  source_half, destination_half = bool(fields['HALF']), bool(fields['DST_HALF'])
  if form in ('swz', 'gat', 'sct'):
    source_fields: tuple[int, ...]
    destination_fields: tuple[int, ...]
    match form:
      case 'swz':
        source_fields = (fields['SRC0'], fields['SRC1'])
        destination_fields = (fields['DST0'], fields['DST1'])
      case 'gat':
        source_fields = tuple(fields[f'SRC{index}'] for index in range(4))
        destination_fields = tuple(fields['DST0'] + offset for offset in range(4))
      case 'sct':
        source_fields = tuple(fields['SRC0'] + offset for offset in range(4))
        destination_fields = tuple(fields[f'DST{index}'] for index in range(4))
    destinations = tuple(_decode_gpr(value, destination_half) for value in destination_fields)
    sources = tuple(IR3Source(_decode_gpr(value, source_half)) for value in source_fields)
    name, repeat = f'{form}.{_CAT1_OPS[types].split(".", 1)[1]}', 0
  else:
    if fields['DST_REL']: raise NotImplementedError('relative Cat1 destination is not implemented')
    destinations = (_decode_gpr(fields['DST'], destination_half),)
    match form:
      case 'mov-gpr':
        source = IR3Source(_decode_gpr(fields['SRC'], source_half), repeat=bool(fields['SRC_R']), last=bool(fields['LAST']))
      case 'mov-const':
        number, component = divmod(fields['SRC'], 4)
        source = IR3Source(IR3Register('hc' if source_half else 'c', number, component), repeat=bool(fields['SRC_R']))
      case 'mov-immed': source = IR3Source(fields['SRC'])
      case _: raise AssertionError(form)
    sources, name, repeat = (source,), _CAT1_OPS[types], fields['REPEAT']

  return IR3Instruction(1, name, destinations, sources, sy=bool(fields['SY']), ss=bool(fields['SS']), jp=bool(fields['JP']),
                        sat=bool(fields['DM']), repeat=repeat, ul=bool(fields['UL']), rounding=rounding,
                        src_type=types[0], dst_type=types[1])

def _decode_cat2(word: int) -> IR3Instruction:
  name, fields = _match_form(word, _CAT2_FORMS)
  full, repeat = bool(fields['FULL']), fields['REPEAT']
  source_repeats = (bool(fields['SRC1_R']), bool(fields['SRC2_R']))
  nop = 0
  if repeat == 0 and any(source_repeats):
    nop = int(source_repeats[0]) | int(source_repeats[1]) << 1
    source_repeats = (False, False)

  destination_half = bool(fields['DST_HALF'])
  destination = _decode_gpr(fields['DST'], destination_half)
  sources = [_decode_multisrc(fields['SRC1'], not full, source_repeats[0])]
  if 'SRC2' in fields:
    sources.append(_decode_multisrc(fields['SRC2'], not full, source_repeats[1]))

  condition = None
  if name in ('cmps.f', 'cmps.u', 'cmps.s'):
    try: condition = _CONDITION_SUFFIXES[fields['COND']]
    except KeyError: raise ValueError(f'invalid IR3 condition {fields["COND"]}') from None
  return IR3Instruction(2, name, (destination,), tuple(sources), sy=bool(fields['SY']), ss=bool(fields['SS']),
                        jp=bool(fields['JP']), sat=bool(fields['SAT']), repeat=repeat, nop=nop, ul=bool(fields['UL']),
                        ei=bool(fields['EI']), condition=condition, src_half=not full, dst_half=destination_half)

def _decode_cat3(word: int) -> IR3Instruction:
  name, fields = _match_form(word, _CAT3_FORMS)
  full, repeat = bool(fields['FULL']), fields['REPEAT']

  # ir3-common.xml:#cat2-cat3-nop-encoding uses only the first two bits.
  nop = 0
  if repeat == 0:
    nop = int(fields['SRC1_R']) | int(fields['SRC2_R']) << 1
  sources = []
  value: IR3Register | int
  for slot in (1, 2, 3):
    encoded = fields[f'SRC{slot}']
    negate = bool(fields[f'SRC{slot}_NEG'])
    source_repeat = bool(fields[f'SRC{slot}_R']) and nop == 0
    if slot == 2:  # SRC2 is an 8-bit GPR; SRC1/SRC3 use the 13-bit source forms.
      value, last = _decode_gpr(encoded, not full), False
    else:
      form, source = _match_form(encoded, ('#cat3-src-gpr', '#cat3-src-const-or-immed'))
      match form:
        case '#cat3-src-gpr': value, last = _decode_gpr(source['SRC'], not full), bool(source['LAST'])
        case '#cat3-src-const-or-immed' if fields['IMMED_ENCODING']: value, last = source['IMMED'], False
        case '#cat3-src-const-or-immed':
          if not _matches(encoded, form, default=True): raise ValueError(f'invalid {name} constant source encoding')
          value, last = IR3Register('c' if full else 'hc', source['CONST'], source['SWIZ']), False
        case _: raise AssertionError(form)
    sources.append(IR3Source(value, repeat=source_repeat, negate=negate, last=last))

  destination_half = bool(fields['DST_HALF'])
  destination = _decode_gpr(fields['DST'], destination_half)
  return IR3Instruction(3, name, (destination,), tuple(sources), sy=bool(fields['SY']), ss=bool(fields['SS']),
                        jp=bool(fields['JP']), sat=bool(fields['SAT']), repeat=repeat, nop=nop, ul=bool(fields['UL']),
                        src_half=not full, dst_half=destination_half)

def _decode_cat4(word: int) -> IR3Instruction:
  name, fields = _match_form(word, _CAT4_FORMS)
  half = not fields['FULL']
  destination_half = bool(fields['DST_HALF'])
  destination = _decode_gpr(fields['DST'], destination_half)
  source = _decode_multisrc(fields['SRC'], half, bool(fields['SRC_R']))
  return IR3Instruction(category=4, name=name, dsts=(destination,), srcs=(source,), sy=bool(fields['SY']),
                        ss=bool(fields['SS']), jp=bool(fields['JP']), sat=bool(fields['SAT']),
                        repeat=fields['REPEAT'], ul=bool(fields['UL']), src_half=half, dst_half=destination_half)

def _decode_cat6(word: int) -> IR3Instruction:
  form, fields = _match_form(word, _CAT6_FORMS)
  value_type = fields['TYPE']
  types = {mesa.TYPE_F16: 'f16', mesa.TYPE_U16: 'u16', mesa.TYPE_U8: 'u8', mesa.TYPE_U32: 'u32'}
  if value_type not in types:
    raise NotImplementedError(f'unsupported {form} type {value_type}')
  name = f'{form}.{types[value_type]}'
  if name not in _MEMORY_FORMS:
    raise NotImplementedError(f'unsupported {form} type {value_type}')
  _, is_load, element_bytes = _MEMORY_FORMS[name]
  half = element_bytes < 4

  match form:
    case 'ldg':
      data = _decode_gpr(fields['DST'], half)
      address = _decode_gpr(fields['SRC1'])
    case 'ldl' | 'ldp':
      data = _decode_gpr(fields['DST'], half)
      address = _decode_gpr(fields['SRC'])
    case 'stg':
      if not fields['DST_OFF']: raise NotImplementedError('stg requires an immediate destination offset')
      address = _decode_gpr(fields['SRC1'])
      data = _decode_gpr(fields['SRC3'], half)
    case 'stl' | 'stp':
      address = _decode_gpr(fields['DST'])
      data = _decode_gpr(fields['SRC'], half)
    case _: raise AssertionError(form)
  destinations = (data,) if is_load else ()
  value = None if is_load else data
  offset, components = fields['OFF'], fields['SIZE']
  if not 1 <= components <= 4: raise ValueError(f'invalid {name} size {components}')
  return IR3Instruction(category=6, name=name, dsts=destinations, srcs=(), sy=bool(fields['SY']), jp=bool(fields['JP']),
                        memory=MemoryOperands(address=address, value=value, offset=offset,
                                               components=components, element_bytes=element_bytes))

def _decode_cat7(word: int) -> IR3Instruction:
  _, fields = _match_form(word, ('bar',))
  if tuple(fields[flag] for flag in ('G', 'L', 'R', 'W')) != (True, False, False, False):
    raise NotImplementedError('only bar.g is implemented')
  return IR3Instruction(7, 'bar.g', (), (), sy=bool(fields['SY']), ss=bool(fields['SS']), jp=bool(fields['JP']))

def _decode_instruction(word: int) -> IR3Instruction:
  category = next(index for index, form in enumerate(_CATEGORIES) if _matches(word, form))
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

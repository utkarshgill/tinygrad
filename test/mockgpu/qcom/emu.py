import ctypes, functools, importlib, math, struct
from dataclasses import dataclass, replace
from typing import Any
from tinygrad.device import Buffer, BufferSpec, Device
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.runtime.autogen import libc, mesa
from tinygrad.uop.ops import KernelInfo, UOp

@dataclass(frozen=True)
class IR3Instruction:
  name: str
  dst: Any
  srcs: tuple[Any, ...]
  sy: bool
  nop: int
  repeat: int = 0
  repeat_srcs: tuple[bool, ...] = ()
  ss: bool = False
  sat: bool = False
  src_neg: tuple[bool, ...] = ()
  src_abs: tuple[bool, ...] = ()
  jp: bool = False
  src_half: bool = False
  wrmask: int = 0xf

def _field(fields, name):
  try: return next(value for field, value in fields if field == name)
  except StopIteration as exc:
    raise ValueError(f'missing IR3 field {name}') from exc

def _field_or(fields, name, default):
  return next((value for field, value in fields if field == name), default)

_SFU_NAMES = ('rcp', 'rsq', 'hrsq', 'log2', 'hlog2', 'exp2', 'hexp2', 'sin', 'cos', 'sqrt')
_A630_WAVE_SIZE = 64
_MAX_INSTRUCTIONS_PER_WAVE = 1_000_000
_REPEAT_SOURCE_COUNTS = {'mul.f': 2, 'mull.u': 2, 'min.f': 2, 'max.f': 2,
                         'min.u': 2, 'max.u': 2, 'min.s': 2, 'max.s': 2,
                         'sign.f': 1, 'absneg.f': 1, 'clz.b': 1, **{name: 1 for name in _SFU_NAMES},
                         'floor.f': 1, 'trunc.f': 1,
                         'mad.f16': 3, 'mad.f32': 3, 'madsh.m16': 3, 'sel.b16': 3, 'sel.b32': 3,
                         'shrm': 3, 'shlm': 3, 'shrg': 3, 'shlg': 3, 'andg': 3}
_REPEATED_CONVERSIONS = {
  (mesa.TYPE_U16, mesa.TYPE_F16), (mesa.TYPE_U16, mesa.TYPE_F32), (mesa.TYPE_U16, mesa.TYPE_S32),
  (mesa.TYPE_S16, mesa.TYPE_F16), (mesa.TYPE_S16, mesa.TYPE_U8), (mesa.TYPE_S16, mesa.TYPE_S32),
  (mesa.TYPE_S32, mesa.TYPE_F16), (mesa.TYPE_S32, mesa.TYPE_F32),
  (mesa.TYPE_U32, mesa.TYPE_F16), (mesa.TYPE_U32, mesa.TYPE_F32),
  (mesa.TYPE_F16, mesa.TYPE_F32), (mesa.TYPE_F16, mesa.TYPE_S16), (mesa.TYPE_F16, mesa.TYPE_S32), (mesa.TYPE_F16, mesa.TYPE_U32),
  (mesa.TYPE_F32, mesa.TYPE_S16), (mesa.TYPE_F32, mesa.TYPE_S32), (mesa.TYPE_F32, mesa.TYPE_F16), (mesa.TYPE_S32, mesa.TYPE_S16),
  (mesa.TYPE_S32, mesa.TYPE_U8), (mesa.TYPE_U32, mesa.TYPE_U8), (mesa.TYPE_U32, mesa.TYPE_S16),
  (mesa.TYPE_U32, mesa.TYPE_U16),
}

def _repeat(fields, named_sources=0):
  repeat_srcs = tuple(bool(_field_or(fields, f'SRC{index}_R', 0)) for index in range(1, named_sources + 1)) if named_sources else \
    tuple(bool(value) for field, value in fields if field == 'SRC_R')
  return _field_or(fields, 'REPEAT', 0), repeat_srcs

def _supports_repeat(fields, name):
  repeat, repeat_srcs = _repeat(fields, 3 if name in ('mad.f16', 'mad.f32', 'madsh.m16', 'sel.b16', 'sel.b32',
                                                      'shrm', 'shlm', 'shrg', 'shlg', 'andg') else 0)
  if name is None:
    types = (_field_or(fields, 'SRC_TYPE', -1), _field_or(fields, 'DST_TYPE', -1))
    return 1 <= repeat <= 7 and types in _REPEATED_CONVERSIONS
  if repeat not in (1, 2, 3): return False
  if name in _REPEAT_SOURCE_COUNTS:
    return len(repeat_srcs) == _REPEAT_SOURCE_COUNTS[name] and \
      (name in ('andg', 'sel.b16', 'min.f', 'max.f', 'min.u', 'max.u', 'min.s', 'max.s',
                'sign.f', 'absneg.f', 'floor.f', 'trunc.f',
                'mad.f16', 'shrm', 'shlm', 'shrg', 'shlg', *_SFU_NAMES) or
       not any(field == 'HALF' and value for field, value in fields))
  if name in ('shl.b', 'shr.b', 'ashr.b'):
    return len(repeat_srcs) == 2
  if name == 'sub.u':
    return len(repeat_srcs) == 2 and not any(field == 'CONST' for field, _ in fields)
  if name == 'cmps.u': return len(repeat_srcs) == 2 and not any(field == 'CONST' for field, _ in fields)
  return False

def _is_half_mul(fields, name):
  repeat, repeat_srcs = _repeat(fields)
  return name == 'mul.f' and \
    [bool(value) for field, value in fields if field == 'HALF'] == [True, True] and \
    not any(field == 'IMMED' for field, _ in fields) and \
    ((repeat == 0 and repeat_srcs == (False, False)) or (repeat in (1, 2, 3) and len(repeat_srcs) == 2))

def _reject_unsupported_modifiers(fields, name):
  allowed = {'SAT', 'ABSNEG'} if name == 'add.f' else set()
  if name == 'sqrt' and _field_or(fields, 'ABSNEG', 0) == 2: allowed.add('ABSNEG')
  if name == 'absneg.s' and _field_or(fields, 'ABSNEG', 0) in (1, 2, 3): allowed.add('ABSNEG')
  if name == 'absneg.f' and _field_or(fields, 'ABSNEG', 0) in (1, 2, 3): allowed.add('ABSNEG')
  if name == 'cmps.f' and all(value in (0, 1, 2, 3) for field, value in fields if field == 'ABSNEG'):
    allowed.add('ABSNEG')
  if name == 'mul.f' and not any(field == 'HALF' and value for field, value in fields) and \
     all(value in (0, 1, 2, 3) for field, value in fields if field == 'ABSNEG'):
    allowed.add('ABSNEG')
  if name in ('min.f', 'max.f') and all(value in (0, 1, 2, 3) for field, value in fields if field == 'ABSNEG'):
    allowed.update(('ABSNEG', 'SAT'))
    if _supports_repeat(fields, name): allowed.update(('SRC1_R', 'SRC2_R'))
  if name in _SFU_NAMES and _field_or(fields, 'ABSNEG', 0) in (0, 1, 2, 3): allowed.update(('ABSNEG', 'SAT'))
  if _supports_repeat(fields, name): allowed.update(('SRC_R', 'SRC1_R', 'SRC2_R', 'SRC3_R'))
  if name in ('mad.f16', 'mad.f32'): allowed.update(('SRC1_NEG', 'SRC2_NEG', 'SRC3_NEG', 'SAT'))
  if name in ('ldg', 'stg') and _field_or(fields, 'TYPE', -1) in (mesa.TYPE_U8, mesa.TYPE_U16):
    allowed.add('TYPE_HALF')
  if name == 'stib.b' and _field_or(fields, 'TYPE', -1) == mesa.TYPE_F16: allowed.add('TYPE_HALF')
  unsupported = {'SAT', 'UL', 'EI', 'ABSNEG', 'SRC1_R', 'SRC2_R', 'SRC3_R',
                 'SRC1_NEG', 'SRC2_NEG', 'SRC3_NEG', 'TYPE_HALF', 'ROUND', 'EQ'}
  if bad := next((field for field, value in fields if field in unsupported - allowed and value), None):
    raise NotImplementedError(f'unsupported IR3 modifier {bad}')
  if name not in ('add.u', 'add.f', 'cmps.s', 'cmps.f', 'not.b', 'and.b', 'or.b', 'xor.b', 'absneg.s') and \
     any(field == 'SRC_R' and value for field, value in fields) and \
     not _is_half_mul(fields, name) and not _supports_repeat(fields, name):
    raise NotImplementedError('unsupported IR3 modifier SRC_R')
  if name is not None and name not in ('sub.u', 'shl.b', 'shr.b', 'ashr.b', 'not.b', 'and.b', 'or.b', 'xor.b', 'min.u', 'max.u', 'min.s', 'max.s',
                                        'min.f', 'max.f', 'mul.f', *_SFU_NAMES, 'add.u', 'add.f', 'mul.s24', 'cmps.u', 'cmps.s', 'cmps.f',
                                        'absneg.s', 'sign.f', 'absneg.f', 'floor.f', 'trunc.f', 'mad.f16', 'mad.f32', 'sel.b16',
                                        'shrm', 'shlm', 'shrg', 'shlg', 'andg') and \
     _field_or(fields, 'DST_HALF', 0):
    raise NotImplementedError(f'unsupported IR3 modifier DST_HALF for {name}')
  if name is not None and any(field == 'HALF' and value for field, value in fields) and \
    not _is_half_mul(fields, name) and name not in ('sub.u', 'shl.b', 'shr.b', 'ashr.b', 'not.b', 'and.b', 'or.b', 'xor.b',
                                                    'min.u', 'max.u', 'min.s', 'max.s', 'min.f', 'max.f', 'mul.f', *_SFU_NAMES,
                                                    'add.u', 'add.f', 'mul.s24', 'cmps.u', 'cmps.s', 'cmps.f',
                                                    'absneg.s', 'sign.f', 'absneg.f', 'floor.f', 'trunc.f', 'mad.f16', 'sel.b16',
                                                    'shrm', 'shlm', 'shrg', 'shlg', 'andg'):
    raise NotImplementedError(f'unsupported IR3 modifier HALF for {name}')

def _reg(value, half=False):
  constant = bool(value & 0x1000)
  value &= 0xfff
  if not constant and value // 4 in (61, 62): raise NotImplementedError('unsupported IR3 special register')
  kind = ('hc' if constant else 'hr') if half else ('c' if constant else 'r')
  return kind, value // 4, value % 4

def _destination_reg(value, half=False):
  return ('p', 0, value - 248) if not half and 248 <= value <= 251 else _reg(value, half)

def _is_half_register(reg): return isinstance(reg, tuple) and reg[0] in ('hr', 'hc')

def _source_groups(fields, names):
  starts = tuple(index for index, (field, _) in enumerate(fields) if field in names)
  if len(starts) != len(names): raise ValueError(f'invalid IR3 sources {names}')
  return tuple(fields[start:end] for start, end in zip(starts, (*starts[1:], len(fields)), strict=True))

def _sources(fields, names, signed_immediates=False):
  sources = []
  for source in _source_groups(fields, names):
    immediate = next((value for field, value in source if field == 'IMMED'), None)
    if immediate is not None and signed_immediates: immediate = _signed_immediate(immediate)
    sources.append(immediate if immediate is not None else _reg(source[0][1], bool(_field_or(source, 'HALF', 0))))
  return tuple(sources)

def _cat3_sources(fields):
  half = bool(_field_or(fields, 'HALF', 0))
  sources = []
  for name, source in zip(('SRC1', 'SRC2', 'SRC3'), _source_groups(fields, ('SRC1', 'SRC2', 'SRC3')), strict=True):
    immediate = next((value for field, value in source if field == 'IMMED'), None)
    sources.append(immediate if immediate is not None else _reg(_field(source, name), half))
  return tuple(sources)

def _signed_immediate(value): return value - 0x800 if value & 0x400 else value
def _signed_offset(value): return value - 0x2000 if value & 0x1000 else value

_FLOAT_IMMEDIATE_BITS = (0x00000000, 0x3f000000, 0x3f800000, 0x40000000,
                         0x402df854, 0x40490fdb, 0x3ea2f983, 0x3f317218,
                         0x3fb8aa3b, 0x3e9a209b, 0x40549a78, 0x40800000)

def _float_immediate(value):
  if value not in range(len(_FLOAT_IMMEDIATE_BITS)): raise NotImplementedError(f'unsupported IR3 float immediate {value}')
  return struct.unpack('<f', _FLOAT_IMMEDIATE_BITS[value].to_bytes(4, 'little'))[0]

def _float_source_immediate(fields, value):
  immediate = _float_immediate(value)
  return struct.unpack('<e', struct.pack('<e', immediate))[0] if not _field_or(fields, 'FULL', 1) else immediate

def _decode_fields(fields):
  name = next((value for field, value in fields if field == 'NAME'), None)
  if any(field == 'OFFSET' for field, _ in fields) and _field_or(fields, 'CATEGORY', -1) != 6:
    raise NotImplementedError('relative IR3 register is unsupported')
  if name not in ('nop', 'add.u', 'add.f', 'cmps.s', 'cmps.f', 'not.b', 'and.b', 'or.b', 'xor.b', 'absneg.s') and \
     _field_or(fields, 'REPEAT', 0) and \
     not _is_half_mul(fields, name) and not _supports_repeat(fields, name):
    raise NotImplementedError(f'repeated {name or "conversion"} is unsupported')
  _reject_unsupported_modifiers(fields, name)
  if name is None:
    if any(field == 'DST0' for field, _ in fields):
      if (_field(fields, 'SRC_TYPE'), _field(fields, 'DST_TYPE')) != (mesa.TYPE_U32, mesa.TYPE_U32):
        raise NotImplementedError('unsupported swz type')
      return IR3Instruction('swz.u32u32',
        (_reg(_field(fields, 'DST0')), _reg(_field(fields, 'DST1'))),
        (_reg(_field(fields, 'SRC0')), _reg(_field(fields, 'SRC1'))),
        bool(_field(fields, 'SY')), 0)
    types = (_field(fields, 'SRC_TYPE'), _field(fields, 'DST_TYPE'))
    if types == (mesa.TYPE_U16, mesa.TYPE_F16):
      repeat = _field_or(fields, 'REPEAT', 0)
      src_r = bool(_field_or(fields, 'SRC_R', 0))
      if ((repeat == 0 and src_r) or (repeat and not _supports_repeat(fields, name))) or not _field(fields, 'HALF') or \
         not _field(fields, 'DST_HALF') or _field(fields, 'ROUND') != 0:
        raise NotImplementedError('unsupported cov.u16f16 form')
      return IR3Instruction('cov.u16f16', _reg(_field(fields, 'DST'), True),
        (_reg(_field(fields, 'SRC'), True),), bool(_field_or(fields, 'SY', 0)), 0, repeat=repeat, repeat_srcs=(src_r,),
        ss=bool(_field_or(fields, 'SS', 0)))
    if types == (mesa.TYPE_S16, mesa.TYPE_F16):
      repeat, src_r = _field_or(fields, 'REPEAT', 0), bool(_field_or(fields, 'SRC_R', 0))
      if not _field_or(fields, 'DST_HALF', 0) or not _field_or(fields, 'HALF', 0) or \
         _field_or(fields, 'ROUND', 0) or ((repeat == 0 and src_r) or (repeat and not _supports_repeat(fields, name))):
        raise NotImplementedError('unsupported cov.s16f16 form')
      return IR3Instruction('cov.s16f16', _reg(_field(fields, 'DST'), True),
        (_reg(_field(fields, 'SRC'), True),), bool(_field_or(fields, 'SY', 0)), 0, repeat, (src_r,),
        ss=bool(_field_or(fields, 'SS', 0)))
    if types == (mesa.TYPE_U16, mesa.TYPE_U16):
      if not _field(fields, 'DST_HALF') or not any(field == 'IMMED' for field, _ in fields) or _field(fields, 'SY'):
        raise NotImplementedError('unsupported mov.u16u16 form')
      return IR3Instruction('mov.u16u16', _reg(_field(fields, 'DST'), True),
                            (_field(fields, 'IMMED') & 0xffff,), False, 0)
    if types == (mesa.TYPE_U16, mesa.TYPE_U32):
      if _field_or(fields, 'DST_HALF', 0) or not _field_or(fields, 'HALF', 0) or \
         any(_field_or(fields, field, 0) for field in ('REPEAT', 'SRC_R', 'ROUND')):
        raise NotImplementedError('unsupported cov.u16u32 form')
      return IR3Instruction('cov.u16u32', _reg(_field(fields, 'DST')),
        (_reg(_field(fields, 'SRC'), True),), bool(_field_or(fields, 'SY', 0)), 0,
        ss=bool(_field_or(fields, 'SS', 0)))
    if types == (mesa.TYPE_U8, mesa.TYPE_U8):
      if not _field(fields, 'DST_HALF') or not any(field == 'IMMED' for field, _ in fields) or \
         any(_field_or(fields, field, 0) for field in ('SY', 'REPEAT', 'SRC_R', 'ROUND')):
        raise NotImplementedError('unsupported mov.u8u8 form')
      return IR3Instruction('mov.u8u8', _reg(_field(fields, 'DST'), True),
        (_field(fields, 'IMMED') & 0xff,), False, 0)
    if types == (mesa.TYPE_U32, mesa.TYPE_U32):
      if any(field == 'IMMED' for field, _ in fields): src = _field(fields, 'IMMED')
      elif any(field == 'CONST' for field, _ in fields): src = _reg(0x1000 | _field(fields, 'CONST'))
      else: src = _reg(_field(fields, 'SRC'))
      return IR3Instruction('mov.u32u32', _reg(_field(fields, 'DST')), (src,),
                            bool(_field(fields, 'SY')), 0, ss=bool(_field_or(fields, 'SS', 0)))
    if types == (mesa.TYPE_U16, mesa.TYPE_F32):
      repeat = _field_or(fields, 'REPEAT', 0)
      src_r = bool(_field(fields, 'SRC_R'))
      if ((repeat == 0 and src_r) or (repeat and not _supports_repeat(fields, name))) or \
         _field(fields, 'HALF') != 1 or _field(fields, 'ROUND') != 0:
        raise NotImplementedError('unsupported cov.u16f32 form')
      return IR3Instruction('cov.u16f32', _reg(_field(fields, 'DST')),
        (_reg(_field(fields, 'SRC'), True),), bool(_field(fields, 'SY')), 0,
        repeat=repeat, repeat_srcs=(src_r,))
    if types == (mesa.TYPE_S16, mesa.TYPE_F32):
      repeat, src_r = _field_or(fields, 'REPEAT', 0), bool(_field_or(fields, 'SRC_R', 0))
      if _field_or(fields, 'DST_HALF', 0) or not _field_or(fields, 'HALF', 0) or \
         _field_or(fields, 'ROUND', 0) or ((repeat == 0 and src_r) or (repeat and not _supports_repeat(fields, name))):
        raise NotImplementedError('unsupported cov.s16f32 form')
      return IR3Instruction('cov.s16f32', _reg(_field(fields, 'DST')),
        (_reg(_field(fields, 'SRC'), True),), bool(_field_or(fields, 'SY', 0)), 0, repeat, (src_r,),
        ss=bool(_field_or(fields, 'SS', 0)))
    if types == (mesa.TYPE_U8, mesa.TYPE_S16):
      if not _field(fields, 'DST_HALF') or not _field(fields, 'HALF') or \
         any(_field_or(fields, field, 0) for field in ('REPEAT', 'SRC_R', 'ROUND')):
        raise NotImplementedError('unsupported cov.u8s16 form')
      return IR3Instruction('cov.u8s16', _reg(_field(fields, 'DST'), True),
        (_reg(_field(fields, 'SRC'), True),), bool(_field_or(fields, 'SY', 0)), 0,
        ss=bool(_field_or(fields, 'SS', 0)))
    if types == (mesa.TYPE_U8, mesa.TYPE_S32):
      repeat, src_r = _field_or(fields, 'REPEAT', 0), bool(_field_or(fields, 'SRC_R', 0))
      if _field_or(fields, 'DST_HALF', 0) or not _field_or(fields, 'HALF', 0) or \
         _field_or(fields, 'ROUND', 0) or ((repeat == 0 and src_r) or (repeat and not _supports_repeat(fields, name))):
        raise NotImplementedError('unsupported cov.u8s32 form')
      return IR3Instruction('cov.u8s32', _reg(_field(fields, 'DST')),
        (_reg(_field(fields, 'SRC'), True),), bool(_field_or(fields, 'SY', 0)), 0, repeat, (src_r,),
        ss=bool(_field_or(fields, 'SS', 0)))
    if types == (mesa.TYPE_U16, mesa.TYPE_S16):
      if not _field(fields, 'DST_HALF') or not _field(fields, 'HALF') or \
         any(_field_or(fields, field, 0) for field in ('SY', 'REPEAT', 'SRC_R', 'ROUND')):
        raise NotImplementedError('unsupported cov.u16s16 form')
      return IR3Instruction('cov.u16s16', _reg(_field(fields, 'DST'), True),
        (_reg(_field(fields, 'SRC'), True),), False, 0)
    if types == (mesa.TYPE_U16, mesa.TYPE_U8):
      if not _field(fields, 'DST_HALF') or not _field(fields, 'HALF') or \
         any(_field_or(fields, field, 0) for field in ('REPEAT', 'SRC_R', 'ROUND')):
        raise NotImplementedError('unsupported cov.u16u8 form')
      return IR3Instruction('cov.u16u8', _reg(_field(fields, 'DST'), True),
        (_reg(_field(fields, 'SRC'), True),), bool(_field_or(fields, 'SY', 0)), 0)
    if types == (mesa.TYPE_S16, mesa.TYPE_U8):
      repeat, src_r = _field_or(fields, 'REPEAT', 0), bool(_field_or(fields, 'SRC_R', 0))
      if not _field(fields, 'DST_HALF') or not _field(fields, 'HALF') or _field_or(fields, 'ROUND', 0) or \
         ((repeat == 0 and src_r) or (repeat and not _supports_repeat(fields, name))):
        raise NotImplementedError('unsupported cov.s16u8 form')
      return IR3Instruction('cov.s16u8', _reg(_field(fields, 'DST'), True),
        (_reg(_field(fields, 'SRC'), True),), bool(_field_or(fields, 'SY', 0)), 0, repeat, (src_r,))
    if types == (mesa.TYPE_U32, mesa.TYPE_U8):
      repeat, src_r = _field_or(fields, 'REPEAT', 0), bool(_field_or(fields, 'SRC_R', 0))
      if not _field(fields, 'DST_HALF') or _field(fields, 'HALF') or \
         _field_or(fields, 'ROUND', 0) or \
         ((repeat == 0 and src_r) or (repeat and not _supports_repeat(fields, name))):
        raise NotImplementedError('unsupported cov.u32u8 form')
      return IR3Instruction('cov.u32u8', _reg(_field(fields, 'DST'), True),
        (_reg(_field(fields, 'SRC')),), bool(_field_or(fields, 'SY', 0)), 0, repeat=repeat, repeat_srcs=(src_r,),
        ss=bool(_field_or(fields, 'SS', 0)))
    if types == (mesa.TYPE_U32, mesa.TYPE_S16):
      repeat, src_r = _field_or(fields, 'REPEAT', 0), bool(_field_or(fields, 'SRC_R', 0))
      if not _field(fields, 'DST_HALF') or _field(fields, 'HALF') or _field_or(fields, 'ROUND', 0) or \
         ((repeat == 0 and src_r) or (repeat and not _supports_repeat(fields, name))):
        raise NotImplementedError('unsupported cov.u32s16 form')
      return IR3Instruction('cov.u32s16', _reg(_field(fields, 'DST'), True),
        (_reg(_field(fields, 'SRC')),), bool(_field_or(fields, 'SY', 0)), 0, repeat=repeat, repeat_srcs=(src_r,),
        ss=bool(_field_or(fields, 'SS', 0)))
    if types == (mesa.TYPE_U32, mesa.TYPE_U16):
      repeat, src_r = _field_or(fields, 'REPEAT', 0), bool(_field_or(fields, 'SRC_R', 0))
      if _field_or(fields, 'HALF', 0) or _field_or(fields, 'ROUND', 0) or \
         ((repeat == 0 and src_r) or (repeat and not _supports_repeat(fields, name))) or not _field(fields, 'DST_HALF'):
        raise NotImplementedError('unsupported cov.u32u16 form')
      return IR3Instruction('cov.u32u16', _reg(_field(fields, 'DST'), True),
        (_reg(_field(fields, 'SRC')),), bool(_field_or(fields, 'SY', 0)), 0, repeat=repeat, repeat_srcs=(src_r,),
        ss=bool(_field_or(fields, 'SS', 0)))
    if types == (mesa.TYPE_S32, mesa.TYPE_U8):
      repeat, src_r = _field_or(fields, 'REPEAT', 0), bool(_field_or(fields, 'SRC_R', 0))
      if not _field_or(fields, 'DST_HALF', 0) or _field_or(fields, 'HALF', 0) or \
         _field_or(fields, 'ROUND', 0) or ((repeat == 0 and src_r) or (repeat and not _supports_repeat(fields, name))):
        raise NotImplementedError('unsupported cov.s32u8 form')
      return IR3Instruction('cov.s32u8', _reg(_field(fields, 'DST'), True),
        (_reg(_field(fields, 'SRC')),), bool(_field_or(fields, 'SY', 0)), 0, repeat, (src_r,))
    if types == (mesa.TYPE_U32, mesa.TYPE_F32):
      repeat, src_r = _field_or(fields, 'REPEAT', 0), bool(_field_or(fields, 'SRC_R', 0))
      if _field_or(fields, 'DST_HALF', 0) or _field_or(fields, 'HALF', 0) or \
         _field_or(fields, 'ROUND', 0) or \
         ((repeat == 0 and src_r) or (repeat and not _supports_repeat(fields, name))):
        raise NotImplementedError('unsupported cov.u32f32 form')
      return IR3Instruction('cov.u32f32', _reg(_field(fields, 'DST')),
        (_reg(_field(fields, 'SRC')),), bool(_field_or(fields, 'SY', 0)), 0, repeat, (src_r,))
    if types == (mesa.TYPE_S32, mesa.TYPE_F32):
      repeat, src_r = _field_or(fields, 'REPEAT', 0), bool(_field_or(fields, 'SRC_R', 0))
      if _field_or(fields, 'DST_HALF', 0) or _field_or(fields, 'HALF', 0) or \
         _field_or(fields, 'ROUND', 0) or ((repeat == 0 and src_r) or (repeat and not _supports_repeat(fields, name))):
        raise NotImplementedError('unsupported cov.s32f32 form')
      return IR3Instruction('cov.s32f32', _reg(_field(fields, 'DST')),
        (_reg(_field(fields, 'SRC')),), bool(_field_or(fields, 'SY', 0)), 0, repeat, (src_r,))
    if types in ((mesa.TYPE_S32, mesa.TYPE_F16), (mesa.TYPE_U32, mesa.TYPE_F16)):
      repeat, src_r = _field_or(fields, 'REPEAT', 0), bool(_field_or(fields, 'SRC_R', 0))
      if not _field_or(fields, 'DST_HALF', 0) or _field_or(fields, 'HALF', 0) or \
         _field_or(fields, 'ROUND', 0) or ((repeat == 0 and src_r) or (repeat and not _supports_repeat(fields, name))):
        source_type = 's32' if types[0] == mesa.TYPE_S32 else 'u32'
        raise NotImplementedError(f'unsupported cov.{source_type}f16 form')
      operation = 'cov.s32f16' if types[0] == mesa.TYPE_S32 else 'cov.u32f16'
      return IR3Instruction(operation, _reg(_field(fields, 'DST'), True),
        (_reg(_field(fields, 'SRC')),), bool(_field_or(fields, 'SY', 0)), 0, repeat, (src_r,),
        ss=bool(_field_or(fields, 'SS', 0)))
    if types == (mesa.TYPE_F32, mesa.TYPE_S16):
      repeat, src_r = _field_or(fields, 'REPEAT', 0), bool(_field_or(fields, 'SRC_R', 0))
      if not _field_or(fields, 'DST_HALF', 0) or _field_or(fields, 'HALF', 0) or \
         _field_or(fields, 'ROUND', 0) or \
         ((repeat == 0 and src_r) or (repeat and not _supports_repeat(fields, name))):
        raise NotImplementedError('unsupported cov.f32s16 form')
      return IR3Instruction('cov.f32s16', _reg(_field(fields, 'DST'), True),
        (_reg(_field(fields, 'SRC')),), bool(_field_or(fields, 'SY', 0)), 0, repeat, (src_r,))
    if types == (mesa.TYPE_F32, mesa.TYPE_U16):
      repeat, src_r = _field_or(fields, 'REPEAT', 0), bool(_field_or(fields, 'SRC_R', 0))
      if not _field_or(fields, 'DST_HALF', 0) or _field_or(fields, 'HALF', 0) or \
         _field_or(fields, 'ROUND', 0) or \
         ((repeat == 0 and src_r) or (repeat and not _supports_repeat(fields, name))):
        raise NotImplementedError('unsupported cov.f32u16 form')
      return IR3Instruction('cov.f32u16', _reg(_field(fields, 'DST'), True),
        (_reg(_field(fields, 'SRC')),), bool(_field_or(fields, 'SY', 0)), 0, repeat, (src_r,),
        ss=bool(_field_or(fields, 'SS', 0)))
    if types == (mesa.TYPE_F16, mesa.TYPE_S16):
      repeat, src_r = _field_or(fields, 'REPEAT', 0), bool(_field_or(fields, 'SRC_R', 0))
      if not _field_or(fields, 'DST_HALF', 0) or not _field_or(fields, 'HALF', 0) or \
         _field_or(fields, 'ROUND', 0) or \
         ((repeat == 0 and src_r) or (repeat and not _supports_repeat(fields, name))):
        raise NotImplementedError('unsupported cov.f16s16 form')
      return IR3Instruction('cov.f16s16', _reg(_field(fields, 'DST'), True),
        (_reg(_field(fields, 'SRC'), True),), bool(_field_or(fields, 'SY', 0)), 0, repeat, (src_r,),
        ss=bool(_field_or(fields, 'SS', 0)))
    if types == (mesa.TYPE_F16, mesa.TYPE_U16):
      repeat, src_r = _field_or(fields, 'REPEAT', 0), bool(_field_or(fields, 'SRC_R', 0))
      if not _field_or(fields, 'DST_HALF', 0) or not _field_or(fields, 'HALF', 0) or \
         _field_or(fields, 'ROUND', 0) or \
         ((repeat == 0 and src_r) or (repeat and not _supports_repeat(fields, name))):
        raise NotImplementedError('unsupported cov.f16u16 form')
      return IR3Instruction('cov.f16u16', _reg(_field(fields, 'DST'), True),
        (_reg(_field(fields, 'SRC'), True),), bool(_field_or(fields, 'SY', 0)), 0, repeat, (src_r,),
        ss=bool(_field_or(fields, 'SS', 0)))
    if types == (mesa.TYPE_S32, mesa.TYPE_S16):
      repeat, src_r = _field_or(fields, 'REPEAT', 0), bool(_field_or(fields, 'SRC_R', 0))
      if not _field_or(fields, 'DST_HALF', 0) or _field_or(fields, 'HALF', 0) or \
         _field_or(fields, 'ROUND', 0) or \
         ((repeat == 0 and src_r) or (repeat and not _supports_repeat(fields, name))):
        raise NotImplementedError('unsupported cov.s32s16 form')
      return IR3Instruction('cov.s32s16', _reg(_field(fields, 'DST'), True),
        (_reg(_field(fields, 'SRC')),), bool(_field_or(fields, 'SY', 0)), 0, repeat, (src_r,))
    if types == (mesa.TYPE_F32, mesa.TYPE_S32):
      repeat, src_r = _field_or(fields, 'REPEAT', 0), bool(_field_or(fields, 'SRC_R', 0))
      if _field_or(fields, 'DST_HALF', 0) or _field_or(fields, 'HALF', 0) or \
         _field_or(fields, 'ROUND', 0) or \
         ((repeat == 0 and src_r) or (repeat and not _supports_repeat(fields, name))):
        raise NotImplementedError('unsupported cov.f32s32 form')
      return IR3Instruction('cov.f32s32', _reg(_field(fields, 'DST')),
        (_reg(_field(fields, 'SRC')),), bool(_field_or(fields, 'SY', 0)), 0, repeat, (src_r,))
    if types == (mesa.TYPE_F16, mesa.TYPE_F32):
      repeat, src_r = _field_or(fields, 'REPEAT', 0), bool(_field_or(fields, 'SRC_R', 0))
      if _field_or(fields, 'DST_HALF', 0) or not _field_or(fields, 'HALF', 0) or \
         _field_or(fields, 'ROUND', 0) or \
         ((repeat == 0 and src_r) or (repeat and not _supports_repeat(fields, name))):
        raise NotImplementedError('unsupported cov.f16f32 form')
      return IR3Instruction('cov.f16f32', _reg(_field(fields, 'DST')),
        (_reg(_field(fields, 'SRC'), True),), bool(_field_or(fields, 'SY', 0)), 0, repeat, (src_r,))
    if types == (mesa.TYPE_F16, mesa.TYPE_S32):
      repeat, src_r = _field_or(fields, 'REPEAT', 0), bool(_field_or(fields, 'SRC_R', 0))
      if _field_or(fields, 'DST_HALF', 0) or not _field_or(fields, 'HALF', 0) or \
         _field_or(fields, 'ROUND', 0) or ((repeat == 0 and src_r) or (repeat and not _supports_repeat(fields, name))):
        raise NotImplementedError('unsupported cov.f16s32 form')
      return IR3Instruction('cov.f16s32', _reg(_field(fields, 'DST')),
        (_reg(_field(fields, 'SRC'), True),), bool(_field_or(fields, 'SY', 0)), 0, repeat, (src_r,),
        ss=bool(_field_or(fields, 'SS', 0)))
    if types == (mesa.TYPE_F16, mesa.TYPE_U32):
      repeat, src_r = _field_or(fields, 'REPEAT', 0), bool(_field_or(fields, 'SRC_R', 0))
      if _field_or(fields, 'DST_HALF', 0) or not _field_or(fields, 'HALF', 0) or \
         _field_or(fields, 'ROUND', 0) or ((repeat == 0 and src_r) or (repeat and not _supports_repeat(fields, name))):
        raise NotImplementedError('unsupported cov.f16u32 form')
      return IR3Instruction('cov.f16u32', _reg(_field(fields, 'DST')),
        (_reg(_field(fields, 'SRC'), True),), bool(_field_or(fields, 'SY', 0)), 0, repeat, (src_r,),
        ss=bool(_field_or(fields, 'SS', 0)))
    if types == (mesa.TYPE_F32, mesa.TYPE_F16):
      repeat, src_r = _field_or(fields, 'REPEAT', 0), bool(_field_or(fields, 'SRC_R', 0))
      if not _field_or(fields, 'DST_HALF', 0) or _field_or(fields, 'HALF', 0) or \
         _field_or(fields, 'ROUND', 0) or ((repeat == 0 and src_r) or (repeat and not _supports_repeat(fields, name))):
        raise NotImplementedError('unsupported cov.f32f16 form')
      return IR3Instruction('cov.f32f16', _reg(_field(fields, 'DST'), True),
        (_reg(_field(fields, 'SRC')),), bool(_field_or(fields, 'SY', 0)), 0, repeat, (src_r,))
    if types == (mesa.TYPE_F32, mesa.TYPE_U32):
      if _field_or(fields, 'DST_HALF', 0) or _field_or(fields, 'HALF', 0) or \
         any(_field_or(fields, field, 0) for field in ('REPEAT', 'SRC_R', 'ROUND')):
        raise NotImplementedError('unsupported cov.f32u32 form')
      return IR3Instruction('cov.f32u32', _reg(_field(fields, 'DST')),
        (_reg(_field(fields, 'SRC')),), bool(_field_or(fields, 'SY', 0)), 0)
    if types not in ((mesa.TYPE_U16, mesa.TYPE_S32), (mesa.TYPE_S16, mesa.TYPE_S32)):
      raise NotImplementedError(f'unsupported IR3 conversion {fields}')
    repeat, src_r = _field_or(fields, 'REPEAT', 0), bool(_field_or(fields, 'SRC_R', 0))
    if _field_or(fields, 'DST_HALF', 0) or not _field_or(fields, 'HALF', 0) or _field_or(fields, 'ROUND', 0) or \
       ((repeat == 0 and src_r) or (repeat and not _supports_repeat(fields, name))):
      raise NotImplementedError(f'unsupported cov.{"u16" if types[0] == mesa.TYPE_U16 else "s16"}s32 form')
    return IR3Instruction('cov.u16s32' if types[0] == mesa.TYPE_U16 else 'cov.s16s32', _reg(_field(fields, 'DST')),
      (_reg(_field(fields, 'SRC'), True),), bool(_field(fields, 'SY')), 0,
      repeat, repeat_srcs=(src_r,), ss=bool(_field_or(fields, 'SS', 0)))
  if name == 'nop':
    return IR3Instruction(name, None, (), bool(_field(fields, 'SY')), 0)
  if name == 'end':
    return IR3Instruction(name, None, (), bool(_field(fields, 'SY')), 0)
  if name == 'br':
    predicate = ('p', 0, _field(fields, 'COMP1'))
    offset = ctypes.c_int32(_field(fields, 'IMMED')).value
    return IR3Instruction(name, None, (predicate, offset, bool(_field(fields, 'INV1'))), bool(_field(fields, 'SY')), 0)
  if name in ('brao', 'braa'):
    if any(_field_or(fields, field, 0) for field in ('SS', 'EQ')):
      raise NotImplementedError(f'unsupported {name} form')
    predicates = (('p', 0, _field(fields, 'COMP1')), ('p', 0, _field(fields, 'COMP2')))
    offset = ctypes.c_int32(_field(fields, 'IMMED')).value
    return IR3Instruction(name, None,
      (*predicates, offset, bool(_field(fields, 'INV1')), bool(_field(fields, 'INV2'))), bool(_field(fields, 'SY')), 0)
  if name == 'jump':
    offset = ctypes.c_int32(_field(fields, 'IMMED')).value
    return IR3Instruction(name, None, (offset,), bool(_field(fields, 'SY')), 0)
  if name in ('predt', 'predf', 'prede'):
    if any(_field_or(fields, field, 0) for field in ('SY', 'SS', 'EQ', 'REPEAT')):
      raise NotImplementedError(f'unsupported {name} form')
    return IR3Instruction(name, None, (), False, 0)
  if name in ('ashr.b', 'shl.b', 'shr.b'):
    groups = _source_groups(fields, ('SRC1', 'SRC2'))
    repeat_srcs = tuple(bool(value) for field, value in fields if field == 'SRC_R')
    dst_half = bool(_field_or(fields, 'DST_HALF', 0))
    source_half = not bool(_field_or(fields, 'FULL', 1))
    srcs = tuple(_field(group, 'IMMED') if any(field == 'IMMED' for field, _ in group) else
                 _reg(group[0][1], source_half) for group in groups)
    return IR3Instruction(name, _reg(_field(fields, 'DST'), dst_half),
      srcs,
      bool(_field(fields, 'SY')), _field_or(fields, 'NOP', 0),
      _field_or(fields, 'REPEAT', 0), repeat_srcs, ss=bool(_field_or(fields, 'SS', 0)), src_half=source_half)
  if name == 'absneg.s':
    modifier = _field(fields, 'ABSNEG')
    dst_half, src_half = bool(_field(fields, 'DST_HALF')), bool(_field(fields, 'HALF'))
    if modifier not in (1, 2, 3):
      raise NotImplementedError('unsupported absneg.s form')
    return IR3Instruction(name, _reg(_field(fields, 'DST'), dst_half), (_reg(_field(fields, 'SRC'), src_half),),
      bool(_field(fields, 'SY')), 0, _field_or(fields, 'REPEAT', 0), (bool(_field_or(fields, 'SRC_R', 0)),),
      src_neg=(modifier in (1, 3),), src_abs=(modifier in (2, 3),), src_half=src_half)
  if name == 'absneg.f':
    modifier = _field(fields, 'ABSNEG')
    repeat, repeat_srcs = _repeat(fields)
    source_half = not bool(_field_or(fields, 'FULL', 1))
    if modifier not in (1, 2, 3) or (repeat and not _supports_repeat(fields, name)):
      raise NotImplementedError('unsupported absneg.f form')
    return IR3Instruction(name, _reg(_field(fields, 'DST'), bool(_field_or(fields, 'DST_HALF', 0))),
      (_reg(_field(fields, 'SRC'), source_half),),
      bool(_field(fields, 'SY')), _field_or(fields, 'NOP', 0), repeat, repeat_srcs,
      ss=bool(_field_or(fields, 'SS', 0)), src_neg=(modifier in (1, 3),), src_abs=(modifier in (2, 3),), src_half=source_half)
  if name == 'sign.f':
    repeat, repeat_srcs = _repeat(fields)
    source_half = not bool(_field_or(fields, 'FULL', 1))
    return IR3Instruction(name, _reg(_field(fields, 'DST'), bool(_field_or(fields, 'DST_HALF', 0))),
      (_reg(_field(fields, 'SRC'), source_half),), bool(_field(fields, 'SY')), _field_or(fields, 'NOP', 0),
      repeat, repeat_srcs, ss=bool(_field_or(fields, 'SS', 0)), src_half=source_half)
  if name in ('shrm', 'shlm', 'shrg', 'shlg'):
    repeat, repeat_srcs = _repeat(fields, 3)
    return IR3Instruction(name, _reg(_field(fields, 'DST'), bool(_field_or(fields, 'DST_HALF', 0))),
      _cat3_sources(fields),
      bool(_field(fields, 'SY')), 0, repeat, repeat_srcs)
  if name == 'mull.u':
    repeat, repeat_srcs = _repeat(fields)
    return IR3Instruction(name, _reg(_field(fields, 'DST')), _sources(fields, ('SRC1', 'SRC2'), signed_immediates=True),
      bool(_field(fields, 'SY')), _field_or(fields, 'NOP', 0), repeat, repeat_srcs)
  if name == 'mul.s24':
    dst_half = bool(_field_or(fields, 'DST_HALF', 0))
    srcs = _sources(fields, ('SRC1', 'SRC2'), signed_immediates=True)
    if not dst_half or _field_or(fields, 'REPEAT', 0) or any(isinstance(src, int) or src[0] != 'hr' for src in srcs):
      raise NotImplementedError('unsupported mul.s24 form')
    return IR3Instruction(name, _reg(_field(fields, 'DST'), True), srcs,
      bool(_field(fields, 'SY')), _field_or(fields, 'NOP', 0), ss=bool(_field_or(fields, 'SS', 0)))
  if name == 'not.b':
    repeat_srcs = tuple(bool(value) for field, value in fields if field == 'SRC_R')
    if len(repeat_srcs) != 1: raise ValueError('invalid not.b repeat fields')
    dst_half, src_half = bool(_field_or(fields, 'DST_HALF', 0)), bool(_field_or(fields, 'HALF', 0))
    return IR3Instruction(name, _reg(_field(fields, 'DST'), dst_half), (_reg(_field(fields, 'SRC1'), src_half),),
      bool(_field(fields, 'SY')), _field_or(fields, 'NOP', 0), _field_or(fields, 'REPEAT', 0), repeat_srcs,
      ss=bool(_field_or(fields, 'SS', 0)), src_half=src_half)
  if name == 'clz.b':
    repeat, repeat_srcs = _repeat(fields)
    if len(repeat_srcs) != 1: raise ValueError('invalid clz.b repeat fields')
    if _field_or(fields, 'DST_HALF', 0) or _field_or(fields, 'HALF', 0) or \
       ((repeat == 0 and repeat_srcs[0]) or (repeat and not _supports_repeat(fields, name))):
      raise NotImplementedError('unsupported clz.b form')
    return IR3Instruction(name, _reg(_field(fields, 'DST')), (_reg(_field(fields, 'SRC')),),
      bool(_field(fields, 'SY')), _field_or(fields, 'NOP', 0), repeat, repeat_srcs,
      ss=bool(_field_or(fields, 'SS', 0)))
  if name in ('and.b', 'or.b', 'xor.b'):
    groups = _source_groups(fields, ('SRC1', 'SRC2'))
    repeat_srcs = tuple(bool(value) for field, value in fields if field == 'SRC_R')
    if len(repeat_srcs) != 2: raise ValueError(f'invalid {name} repeat fields')
    encoded_dst = _field(fields, 'DST')
    dst_half = bool(_field(fields, 'DST_HALF'))
    dst = _destination_reg(encoded_dst, dst_half)
    srcs = tuple((_field(group, 'IMMED') - 0x800 if _field(group, 'IMMED') & 0x400 else _field(group, 'IMMED'))
                 if any(field == 'IMMED' for field, _ in group) else
                 _reg(group[0][1], bool(_field_or(group, 'HALF', 0))) for group in groups)
    return IR3Instruction(name, dst,
      srcs,
      bool(_field(fields, 'SY')), 0, _field_or(fields, 'REPEAT', 0), repeat_srcs, ss=bool(_field_or(fields, 'SS', 0)))
  if name == 'sub.u':
    groups = _source_groups(fields, ('SRC1', 'SRC2'))
    dst_half = bool(_field(fields, 'DST_HALF'))
    source_half = not bool(_field_or(fields, 'FULL', 1))
    srcs = tuple((_field(group, 'IMMED') - 0x800 if _field(group, 'IMMED') & 0x400 else _field(group, 'IMMED'))
                 if any(field == 'IMMED' for field, _ in group) else _reg(group[0][1], source_half) for group in groups)
    repeat, repeat_srcs = _repeat(fields)
    return IR3Instruction(name, _reg(_field(fields, 'DST'), dst_half), srcs,
      bool(_field(fields, 'SY')), _field_or(fields, 'NOP', 0), repeat, repeat_srcs,
      ss=bool(_field_or(fields, 'SS', 0)), src_half=source_half)
  if name == 'mul.f':
    if _is_half_mul(fields, name):
      repeat, repeat_srcs = _repeat(fields)
      return IR3Instruction('mul.f16', _reg(_field(fields, 'DST'), bool(_field_or(fields, 'DST_HALF', 0))),
        tuple(_reg(_field(fields, src), True) for src in ('SRC1', 'SRC2')),
        bool(_field(fields, 'SY')), _field_or(fields, 'NOP', 0), repeat, repeat_srcs,
        ss=bool(_field_or(fields, 'SS', 0)))
    groups = _source_groups(fields, ('SRC1', 'SRC2'))
    source_half = not bool(_field_or(fields, 'FULL', 1))
    srcs = tuple(_float_source_immediate(fields, _field(group, 'IMMED')) if any(field == 'IMMED' for field, _ in group) else
                 _reg(group[0][1], source_half) for group in groups)
    modifiers = tuple(_field_or(group, 'ABSNEG', 0) for group in groups)
    repeat, repeat_srcs = _repeat(fields)
    return IR3Instruction(name, _reg(_field(fields, 'DST'), bool(_field_or(fields, 'DST_HALF', 0))), srcs,
      bool(_field(fields, 'SY')), _field_or(fields, 'NOP', 0), repeat, repeat_srcs,
      ss=bool(_field_or(fields, 'SS', 0)),
      src_neg=tuple(modifier in (1, 3) for modifier in modifiers),
      src_abs=tuple(modifier in (2, 3) for modifier in modifiers), src_half=source_half)
  if name in ('min.f', 'max.f'):
    groups = _source_groups(fields, ('SRC1', 'SRC2'))
    source_half = not bool(_field_or(fields, 'FULL', 1))
    repeat, repeat_srcs = _repeat(fields)
    if repeat and not _supports_repeat(fields, name): raise NotImplementedError(f'unsupported repeated {name} form')
    sources, src_neg, src_abs = [], [], []
    for group in groups:
      immediate = next((value for field, value in group if field == 'IMMED'), None)
      sources.append(_float_source_immediate(fields, immediate) if immediate is not None else _reg(group[0][1], source_half))
      modifier = _field_or(group, 'ABSNEG', 0)
      src_neg.append(modifier in (1, 3))
      src_abs.append(modifier in (2, 3))
    return IR3Instruction(name, _reg(_field(fields, 'DST'), bool(_field_or(fields, 'DST_HALF', 0))), tuple(sources),
      bool(_field(fields, 'SY')), _field_or(fields, 'NOP', 0), repeat, repeat_srcs,
      ss=bool(_field_or(fields, 'SS', 0)), sat=bool(_field_or(fields, 'SAT', 0)),
      src_neg=tuple(src_neg), src_abs=tuple(src_abs), src_half=source_half)
  if name in ('min.u', 'max.u', 'min.s', 'max.s'):
    groups = _source_groups(fields, ('SRC1', 'SRC2'))
    dst_half = bool(_field(fields, 'DST_HALF'))
    source_half = not bool(_field_or(fields, 'FULL', 1))
    repeat, repeat_srcs = _repeat(fields)
    if repeat and not _supports_repeat(fields, name): raise NotImplementedError(f'unsupported repeated {name} form')
    integer_srcs = []
    for group in groups:
      if any(field == 'IMMED' for field, _ in group):
        integer_srcs.append(_signed_immediate(_field(group, 'IMMED')))
      else: integer_srcs.append(_reg(group[0][1], source_half))
    return IR3Instruction(name, _reg(_field(fields, 'DST'), dst_half),
      tuple(integer_srcs), bool(_field(fields, 'SY')), _field_or(fields, 'NOP', 0), repeat, repeat_srcs,
      ss=bool(_field_or(fields, 'SS', 0)), src_half=source_half)
  if name in _SFU_NAMES:
    repeat, repeat_srcs = _repeat(fields)
    if repeat and not _supports_repeat(fields, name):
      raise NotImplementedError(f'unsupported repeated {name} form')
    immediate = next((value for field, value in fields if field == 'IMMED'), None)
    source_half = bool(_field_or(fields, 'HALF', not bool(_field_or(fields, 'FULL', 1))))
    if immediate is not None:
      source = _float_source_immediate(fields, immediate)
    else: source = _reg(_field(fields, 'SRC'), source_half)
    modifier = _field_or(fields, 'ABSNEG', 0)
    normalized_name = {'hrsq': 'rsq', 'hlog2': 'log2', 'hexp2': 'exp2'}.get(name, name)
    if normalized_name == 'sqrt' and modifier == 2: normalized_name = 'sqrt.abs'
    return IR3Instruction(normalized_name, _reg(_field(fields, 'DST'), bool(_field_or(fields, 'DST_HALF', 0))), (source,),
                          bool(_field(fields, 'SY')), 0, repeat, repeat_srcs, ss=bool(_field_or(fields, 'SS', 0)),
                          sat=bool(_field_or(fields, 'SAT', 0)), src_neg=(modifier in (1, 3),), src_abs=(modifier in (2, 3),),
                          src_half=source_half)
  if name in ('floor.f', 'trunc.f'):
    repeat, repeat_srcs = _repeat(fields)
    source_half = not bool(_field_or(fields, 'FULL', 1))
    return IR3Instruction(name, _reg(_field(fields, 'DST'), bool(_field_or(fields, 'DST_HALF', 0))),
                          (_reg(_field(fields, 'SRC'), source_half),),
                          bool(_field(fields, 'SY')), _field_or(fields, 'NOP', 0), repeat, repeat_srcs,
                          ss=bool(_field_or(fields, 'SS', 0)), src_half=source_half)
  if name in ('mad.f16', 'mad.f32'):
    repeat, repeat_srcs = _repeat(fields, 3)
    if any(field == 'IMMED' for field, _ in fields):
      raise NotImplementedError(f'unsupported {name} immediate source')
    mad_src_neg = tuple(bool(_field_or(fields, f'SRC{index}_NEG', 0)) for index in range(1, 4))
    source_half = name == 'mad.f16'
    return IR3Instruction(name, _reg(_field(fields, 'DST'), bool(_field_or(fields, 'DST_HALF', 0))),
      _cat3_sources(fields), bool(_field(fields, 'SY')), _field_or(fields, 'NOP', 0), repeat, repeat_srcs,
      ss=bool(_field_or(fields, 'SS', 0)), sat=bool(_field_or(fields, 'SAT', 0)), src_neg=mad_src_neg,
      src_half=source_half)
  if name in ('sel.b16', 'sel.b32'):
    repeat, repeat_srcs = _repeat(fields, 3)
    half = name == 'sel.b16'
    if (repeat and not _supports_repeat(fields, name)) or (not repeat and any(repeat_srcs)) or \
       bool(_field_or(fields, 'DST_HALF', 0)) != half or \
       [bool(value) for field, value in fields if field == 'HALF'] != [half] * 3:
      raise NotImplementedError(f'unsupported {name} form')
    return IR3Instruction(name, _reg(_field(fields, 'DST'), half),
      tuple(_reg(_field(fields, src), half) for src in ('SRC1', 'SRC2', 'SRC3')),
      bool(_field(fields, 'SY')), _field_or(fields, 'NOP', 0), repeat, repeat_srcs, ss=bool(_field_or(fields, 'SS', 0)))
  if name == 'madsh.m16':
    repeat, repeat_srcs = _repeat(fields, 3)
    return IR3Instruction(name, _reg(_field(fields, 'DST')),
      tuple(_reg(_field(fields, src)) for src in ('SRC1', 'SRC2', 'SRC3')),
      bool(_field(fields, 'SY')), _field_or(fields, 'NOP', 0), repeat, repeat_srcs)
  if name == 'andg':
    repeat, repeat_srcs = _repeat(fields, 3)
    return IR3Instruction(name, _reg(_field(fields, 'DST'), bool(_field_or(fields, 'DST_HALF', 0))),
      _cat3_sources(fields),
      bool(_field(fields, 'SY')), _field_or(fields, 'NOP', 0), repeat, repeat_srcs,
      ss=bool(_field_or(fields, 'SS', 0)))
  if name == 'add.u':
    repeat, repeat_srcs = _repeat(fields)
    if len(repeat_srcs) != 2: raise ValueError('invalid add.u repeat fields')
    dst_half = bool(_field_or(fields, 'DST_HALF', 0))
    source_half = not bool(_field_or(fields, 'FULL', 1))
    srcs = _sources(fields, ('SRC1', 'SRC2'), signed_immediates=True)
    return IR3Instruction(name, _reg(_field(fields, 'DST'), dst_half), srcs,
      bool(_field(fields, 'SY')), 0, repeat, repeat_srcs, ss=bool(_field_or(fields, 'SS', 0)), src_half=source_half)
  if name == 'cmps.s' and _field(fields, 'COND') in (mesa.IR3_COND_LT, mesa.IR3_COND_GE, mesa.IR3_COND_NE):
    condition = _field(fields, 'COND')
    encoded_dst, dst_half = _field(fields, 'DST'), bool(_field(fields, 'DST_HALF'))
    dst = _destination_reg(encoded_dst, dst_half)
    groups = _source_groups(fields, ('SRC1', 'SRC2'))
    srcs = _sources(fields, ('SRC1', 'SRC2'), signed_immediates=True)
    suffix = {mesa.IR3_COND_LT: 'lt', mesa.IR3_COND_GE: 'ge', mesa.IR3_COND_NE: 'ne'}[condition]
    repeat_srcs = tuple(bool(value) for field, value in fields if field == 'SRC_R')
    if len(repeat_srcs) != 2: raise ValueError('invalid signed comparison repeat fields')
    return IR3Instruction(f'cmps.s.{suffix}', dst, tuple(srcs), bool(_field(fields, 'SY')),
                          _field_or(fields, 'NOP', 0), _field_or(fields, 'REPEAT', 0), repeat_srcs,
                          ss=bool(_field_or(fields, 'SS', 0)))
  if name == 'cmps.s':
    if _field(fields, 'COND') != mesa.IR3_COND_EQ: raise NotImplementedError('unsupported cmps.s condition')
    repeat = _field_or(fields, 'REPEAT', 0)
    groups = _source_groups(fields, ('SRC1', 'SRC2'))
    srcs = _sources(fields, ('SRC1', 'SRC2'), signed_immediates=True)
    encoded_dst = _field(fields, 'DST')
    dst_half = bool(_field(fields, 'DST_HALF'))
    dst = _destination_reg(encoded_dst, dst_half)
    repeat_srcs = tuple(bool(value) for field, value in fields if field == 'SRC_R')
    if len(repeat_srcs) != 2: raise ValueError('invalid cmps.s repeat fields')
    return IR3Instruction('cmps.s.eq', dst, srcs,
      bool(_field(fields, 'SY')), _field_or(fields, 'NOP', 0), repeat, repeat_srcs)
  if name == 'cmps.u':
    condition = _field(fields, 'COND')
    if condition not in (mesa.IR3_COND_LT, mesa.IR3_COND_GE): raise NotImplementedError('unsupported cmps.u condition')
    groups = _source_groups(fields, ('SRC1', 'SRC2'))
    srcs = _sources(fields, ('SRC1', 'SRC2'), signed_immediates=True)
    repeat_srcs = tuple(bool(value) for field, value in fields if field == 'SRC_R')
    if len(repeat_srcs) != 2: raise ValueError('invalid unsigned comparison repeat fields')
    suffix = 'lt' if condition == mesa.IR3_COND_LT else 'ge'
    encoded_dst, dst_half = _field(fields, 'DST'), bool(_field(fields, 'DST_HALF'))
    dst = _destination_reg(encoded_dst, dst_half)
    return IR3Instruction(f'cmps.u.{suffix}', dst, srcs,
      bool(_field(fields, 'SY')), _field_or(fields, 'NOP', 0), _field_or(fields, 'REPEAT', 0), repeat_srcs,
      ss=bool(_field_or(fields, 'SS', 0)))
  if name == 'cmps.f':
    condition = _field(fields, 'COND')
    if condition not in (mesa.IR3_COND_LT, mesa.IR3_COND_GE, mesa.IR3_COND_NE, mesa.IR3_COND_EQ):
      raise NotImplementedError('unsupported cmps.f condition')
    starts = tuple(index for index, (field, _) in enumerate(fields) if field in ('SRC1', 'SRC2'))
    if len(starts) != 2: raise ValueError('invalid cmps.f sources')
    source_half = not bool(_field_or(fields, 'FULL', 1))
    sources, src_neg, src_abs = [], [], []
    for start, end in zip(starts, (*starts[1:], len(fields)), strict=True):
      source = fields[start:end]
      immediate = next((value for field, value in source if field == 'IMMED'), None)
      sources.append(_float_source_immediate(fields, immediate) if immediate is not None else
                     _reg(source[0][1], source_half))
      modifier = _field_or(source, 'ABSNEG', 0)
      src_neg.append(modifier in (1, 3))
      src_abs.append(modifier in (2, 3))
    encoded_dst, dst_half = _field(fields, 'DST'), bool(_field(fields, 'DST_HALF'))
    dst = _destination_reg(encoded_dst, dst_half)
    suffix = {mesa.IR3_COND_LT: 'lt', mesa.IR3_COND_GE: 'ge', mesa.IR3_COND_NE: 'ne', mesa.IR3_COND_EQ: 'eq'}[condition]
    repeat_srcs = tuple(bool(value) for field, value in fields if field == 'SRC_R')
    if len(repeat_srcs) != 2: raise ValueError('invalid cmps.f repeat fields')
    return IR3Instruction(f'cmps.f.{suffix}', dst, tuple(sources), bool(_field(fields, 'SY')),
                          _field_or(fields, 'NOP', 0), _field_or(fields, 'REPEAT', 0), repeat_srcs,
                          ss=bool(_field_or(fields, 'SS', 0)), src_neg=tuple(src_neg), src_abs=tuple(src_abs), src_half=source_half)
  if name == 'isam':
    if any(_field_or(fields, field, 0) for field in ('3D', 'A', 'O', 'P', 'SV', '1D', 'DST_HALF', 'HALF')) or \
       _field(fields, 'TYPE') != mesa.TYPE_F32 or not 0 < _field(fields, 'WRMASK') <= 0xf:
      raise NotImplementedError('unsupported isam form')
    return IR3Instruction('isam.f32x4.1d', _reg(_field(fields, 'DST')),
      (_reg(_field(fields, 'SRC1')), _field(fields, 'TEX'), _field(fields, 'SAMP')),
      bool(_field(fields, 'SY')), 0, wrmask=_field(fields, 'WRMASK'))
  if name == 'stib.b':
    value_type, value_half = _field(fields, 'TYPE'), bool(_field(fields, 'TYPE_HALF'))
    if not _field(fields, 'TYPED') or _field(fields, 'D') != 2 or (value_type, value_half) not in \
       ((mesa.TYPE_F32, False), (mesa.TYPE_F16, True)) or _field(fields, 'TYPE_SIZE') != 4 or \
       any(_field_or(fields, field, 0) for field in ('MODE', 'BASE', 'OFFSET')):
      raise NotImplementedError('unsupported stib.b form')
    return IR3Instruction('stib.f16x4.2d' if value_half else 'stib.f32x4.2d', None,
      (_reg(_field(fields, 'SRC1'), value_half), _reg(_field(fields, 'SRC2')), _field(fields, 'SSBO')),
      bool(_field(fields, 'SY')), 0)
  if name == 'ldg':
    if any(field in ('SRC2', 'SRC2_SHIFT') for field, _ in fields):
      raise NotImplementedError('indexed ldg addressing is unsupported')
    if _field(fields, 'TYPE') == mesa.TYPE_U8:
      if not _field(fields, 'TYPE_HALF') or _field(fields, 'OFF') != 0 or _field(fields, 'SIZE') != 1:
        raise NotImplementedError('unsupported ldg.u8 form')
      return IR3Instruction('ldg.u8', _reg(_field(fields, 'DST'), True),
        (_reg(_field(fields, 'SRC1')), 0, 1), bool(_field(fields, 'SY')), 0)
    if _field(fields, 'TYPE') == mesa.TYPE_U16:
      size = _field(fields, 'SIZE')
      if not _field(fields, 'TYPE_HALF') or _field(fields, 'OFF') != 0 or \
         not 1 <= size <= 4:
        raise NotImplementedError('unsupported ldg.u16 form')
      return IR3Instruction('ldg.u16', _reg(_field(fields, 'DST'), True),
        (_reg(_field(fields, 'SRC1')), 0, size), bool(_field(fields, 'SY')), 0)
    if _field(fields, 'TYPE') != mesa.TYPE_U32: raise NotImplementedError('unsupported ldg type')
    return IR3Instruction('ldg.u32', _reg(_field(fields, 'DST')),
      (_reg(_field(fields, 'SRC1')), _signed_offset(_field(fields, 'OFF')), _field(fields, 'SIZE')),
      bool(_field(fields, 'SY')), 0)
  if name == 'stg':
    if any(field in ('SRC2', 'SRC2_SHIFT') for field, _ in fields):
      raise NotImplementedError('indexed stg addressing is unsupported')
    if _field(fields, 'TYPE') == mesa.TYPE_U8:
      if not _field(fields, 'TYPE_HALF') or _field(fields, 'OFF') != 0 or _field(fields, 'SIZE') != 1:
        raise NotImplementedError('unsupported stg.u8 form')
      return IR3Instruction('stg.u8', None,
        (_reg(_field(fields, 'SRC1')), _reg(_field(fields, 'SRC3'), True), 0, 1),
        bool(_field(fields, 'SY')), 0)
    if _field(fields, 'TYPE') == mesa.TYPE_U16:
      size = _field(fields, 'SIZE')
      if not _field(fields, 'TYPE_HALF') or _field(fields, 'OFF') != 0 or not 1 <= size <= 4:
        raise NotImplementedError('unsupported stg.u16 form')
      return IR3Instruction('stg.u16', None,
        (_reg(_field(fields, 'SRC1')), _reg(_field(fields, 'SRC3'), True), 0, size),
        bool(_field(fields, 'SY')), 0)
    if _field(fields, 'TYPE') != mesa.TYPE_U32: raise NotImplementedError('unsupported stg type')
    return IR3Instruction('stg.u32', None,
      (_reg(_field(fields, 'SRC1')), _reg(_field(fields, 'SRC3')), _signed_offset(_field(fields, 'OFF')), _field(fields, 'SIZE')),
      bool(_field(fields, 'SY')), 0)
  if name == 'stp':
    size = _field(fields, 'SIZE')
    if _field(fields, 'TYPE') != mesa.TYPE_U32 or not 1 <= size <= 4:
      raise NotImplementedError('unsupported stp form')
    return IR3Instruction('stp.u32', None,
      (_reg(_field(fields, 'DST')), _reg(_field(fields, 'SRC')), _signed_offset(_field(fields, 'OFF')), size),
      bool(_field(fields, 'SY')), 0)
  if name == 'ldp':
    size = _field(fields, 'SIZE')
    if _field(fields, 'TYPE') != mesa.TYPE_U32 or _field(fields, 'TYPE_HALF') or not 1 <= size <= 4:
      raise NotImplementedError('unsupported ldp form')
    return IR3Instruction('ldp.u32', _reg(_field(fields, 'DST')),
      (_reg(_field(fields, 'SRC')), _signed_offset(_field(fields, 'OFF')), size),
      bool(_field(fields, 'SY')), 0)
  if name == 'stl':
    size = _field(fields, 'SIZE')
    if _field(fields, 'TYPE') == mesa.TYPE_U8:
      if size != 1 or _field(fields, 'OFF') != 0:
        raise NotImplementedError('unsupported stl.u8 form')
      return IR3Instruction('stl.u8', None,
        (_reg(_field(fields, 'DST')), _reg(_field(fields, 'SRC'), True), 0, 1), bool(_field(fields, 'SY')), 0)
    if _field(fields, 'TYPE') != mesa.TYPE_U32 or not 1 <= size <= 4:
      raise NotImplementedError('unsupported stl form')
    return IR3Instruction('stl.u32', None,
      (_reg(_field(fields, 'DST')), _reg(_field(fields, 'SRC')), _signed_offset(_field(fields, 'OFF')), size),
      bool(_field(fields, 'SY')), 0)
  if name == 'ldl':
    size = _field(fields, 'SIZE')
    if _field(fields, 'TYPE') != mesa.TYPE_U32 or not 1 <= size <= 4:
      raise NotImplementedError('unsupported ldl form')
    return IR3Instruction('ldl.u32', _reg(_field(fields, 'DST')),
      (_reg(_field(fields, 'SRC')), _signed_offset(_field(fields, 'OFF')), size),
      bool(_field(fields, 'SY')), 0)
  if name == 'bar':
    if tuple(_field(fields, field) for field in ('G', 'L', 'R', 'W')) != (1, 0, 0, 0):
      raise NotImplementedError('unsupported bar form')
    return IR3Instruction('bar.g', None, (), bool(_field(fields, 'SY')), 0)
  if name != 'add.f':
    raise NotImplementedError(f'unsupported IR3 instruction {name}')
  repeat_srcs = tuple(bool(value) for field, value in fields if field == 'SRC_R')
  if len(repeat_srcs) != 2: raise ValueError('invalid add.f repeat fields')
  groups = _source_groups(fields, ('SRC1', 'SRC2'))
  source_half = not bool(_field_or(fields, 'FULL', 1))
  srcs = tuple(_float_source_immediate(fields, src) if isinstance(src, int) else src for src in _sources(fields, ('SRC1', 'SRC2')))
  modifiers = tuple(_field_or(group, 'ABSNEG', 0) for group in groups)
  add_src_neg = tuple(modifier in (1, 3) for modifier in modifiers)
  add_src_abs = tuple(modifier in (2, 3) for modifier in modifiers)
  return IR3Instruction(name, _reg(_field(fields, 'DST'), bool(_field_or(fields, 'DST_HALF', 0))),
                        srcs,
                        bool(_field(fields, 'SY')), _field_or(fields, 'NOP', 0), _field_or(fields, 'REPEAT', 0), repeat_srcs,
                        ss=bool(_field_or(fields, 'SS', 0)), sat=bool(_field_or(fields, 'SAT', 0)),
                        src_neg=add_src_neg, src_abs=add_src_abs, src_half=source_half)

def decode_ir3(code:bytes, gpu_id:int=630) -> list[IR3Instruction]:
  if len(code) % 8:
    raise ValueError('IR3 code size must be a multiple of 8 bytes')
  raw: list[IR3Instruction] = []
  current: list[tuple[str, str | int]] = []
  errors: list[Exception] = []

  @ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p)
  def pre(_data, _number, _instruction):
    current.clear()

  @ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.POINTER(ctypes.c_char),
                    ctypes.POINTER(mesa.struct_isa_decode_value))
  def field(_data, name, value):
    value = value.contents
    current.append((ctypes.string_at(name).decode(),
                    ctypes.string_at(value.str).decode() if value.str else value.num))

  @ctypes.CFUNCTYPE(None, ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p)
  def post(_data, _number, _instruction):
    fields = current.copy()
    word = int.from_bytes(code[_number * 8:(_number + 1) * 8], 'little')
    fields.append(('CATEGORY', word >> 61))
    if word >> 61 in (2, 4) and not any(field == 'FULL' for field, _ in fields): fields.append(('FULL', (word >> 52) & 1))
    try:
      decoded = _decode_fields(fields)
      raw.append(replace(decoded, jp=bool(_field_or(fields, 'JP', 0)), ss=bool(_field_or(fields, 'SS', 0)),
                         sat=decoded.sat or bool(_field_or(fields, 'DM', 0))))
    except Exception as exc: errors.append(exc)

  fp = libc.tmpfile()
  if not fp: raise OSError('failed to create IR3 disassembly stream')
  try:
    opts = mesa.struct_isa_decode_options(gpu_id, True, 0, False, field_cb=field,
                                          pre_instr_cb=pre, post_instr_cb=post)
    out = ctypes.cast(fp, ctypes.POINTER(mesa.struct__IO_FILE))
    mesa.ir3_isa_disasm(code, len(code), out, opts)
    libc.fflush(fp)
  finally: libc.fclose(fp)
  if errors: raise errors[0]
  if len(raw) != len(code) // 8: raise ValueError('invalid IR3 instruction encoding')
  return raw

def _as_f32(bits): return ctypes.c_float.from_buffer_copy(ctypes.c_uint32(bits)).value

def _as_f16(bits):
  return struct.unpack('<e', (bits & 0xffff).to_bytes(2, 'little'))[0]

def _f32_bits(value): return ctypes.c_uint32.from_buffer_copy(ctypes.c_float(value)).value

def _validate_float_to_int(values, operation):
  lower, upper = {'cov.f32s16': (-(1 << 15), 1 << 15),
                  'cov.f16s16': (-(1 << 15), 1 << 15),
                  'cov.f32u16': (0, 1 << 16),
                  'cov.f16u16': (0, 1 << 16),
                  'cov.f32s32': (-(1 << 31), 1 << 32),
                  'cov.f16s32': (-(1 << 31), 1 << 32),
                  'cov.f32u32': (0, 1 << 32),
                  'cov.f16u32': (0, 1 << 32)}[operation]
  for value in values:
    if not math.isfinite(value) or not lower <= value < upper:
      raise NotImplementedError(f'unsupported {operation} value {value}')

def _log2(value):
  if value == 0.0: return -math.inf
  if value < 0.0: return math.nan
  return math.log2(value)

def _sqrt(value): return math.sqrt(value) if value >= 0.0 else math.nan

def _sin(value): return math.sin(value) if not math.isinf(value) else math.nan

def _rcp(value): return math.copysign(math.inf, value) if value == 0.0 else 1.0 / value

def _exp2(value):
  try: return 2.0 ** value
  except OverflowError: return math.inf

def _u16_to_f16_bits(value):
  value &= 0xffff
  if value >= 65520: return 0x7c00
  return int.from_bytes(struct.pack('<e', float(value)), 'little')

def _f32_to_f16_bits(value):
  try: return int.from_bytes(struct.pack('<e', value), 'little')
  except OverflowError: return 0xfc00 if value < 0.0 else 0x7c00

def local_id_regs(local_size, register):
  x_size, y_size, z_size = local_size
  lanes = [(x, y, z) for z in range(z_size) for y in range(y_size) for x in range(x_size)]
  return {('r', register, component): [lane[component] for lane in lanes] for component in range(3)}

def workgroup_id_regs(workgroup_id, lane_count, register):
  return {('r', register, component): [workgroup_id[component]] * lane_count for component in range(3)}

class IR3RegisterFile:
  def __init__(self, regs, lane_count, merged=False, constant_demotion=False, defer_sync=False):
    self.regs, self.lane_count, self.merged = regs, lane_count, merged
    self.constant_demotion, self._defer_sync = constant_demotion, defer_sync
    self.slots, self.defined, self.slot_defined, self.kinds, self.locations = {}, {}, {}, {}, {}
    self.uop_buffers = {
      'r': Buffer('CPU', 256 * lane_count, dtypes.uint32).ensure_allocated(),
      'hr': Buffer('CPU', 256 * lane_count, dtypes.uint16).ensure_allocated(),
      'gpr': Buffer('CPU', 512 * lane_count, dtypes.uint16).ensure_allocated(),
      'c': Buffer('CPU', 2048 * lane_count, dtypes.uint32).ensure_allocated(),
      'p': Buffer('CPU', 4 * lane_count, dtypes.uint32).ensure_allocated(),
    }
    self.uop_views = {kind: buffer.as_memoryview(force_zero_copy=True).cast('H' if kind in ('hr', 'gpr') else 'I')
                      for kind, buffer in self.uop_buffers.items()}
    for buffer in self.uop_buffers.values(): ctypes.memset(buffer._buf.va_addr, 0, buffer.nbytes)
    self.required_mask = lambda: [True] * self.lane_count
    for reg in regs:
      if self._validate(reg) == 'hc': raise ValueError('half constants must be derived from the full constant file')
    for reg, values in regs.items(): self._store(reg, values, True)

  def _validate(self, reg):
    try:
      return self.kinds[reg]
    except (KeyError, TypeError):
      pass

    if not isinstance(reg, tuple) or len(reg) != 3:
      raise ValueError(f'invalid IR3 register {reg}')

    kind, number, component = reg

    if kind not in ('r', 'hr', 'c', 'hc', 'p'):
      raise ValueError(f'invalid IR3 register kind {kind}')
    if not isinstance(number, int) or number < 0:
      raise ValueError(f'invalid IR3 register number {number}')

    # IR3 encodes ordinary GPRs in six bits, with 61 and 62 reserved for a0 and p0.
    if kind in ('r', 'hr') and (number > 63 or number in (61, 62)):
      raise ValueError(f'invalid IR3 general register number {number}')
    if kind in ('c', 'hc') and number > 511:
      raise ValueError(f'invalid IR3 constant register number {number}')
    if kind == 'p' and number != 0:
      raise ValueError(f'invalid IR3 predicate register number {number}')
    if not isinstance(component, int) or component not in range(4):
      raise ValueError(f'invalid IR3 register component {component}')

    self.kinds[reg] = kind
    return kind

  def _normalize(self, reg, values):
    kind = self._validate(reg)
    if any(not isinstance(value, int) for value in values): raise TypeError(f'non-integer IR3 register value for {reg}')
    if kind == 'p':
      if any(value not in (0, 1) for value in values): raise ValueError(f'invalid IR3 predicate value for {reg}')
      return list(values)
    mask = 0xffff if kind in ('hr', 'hc') else 0xffffffff
    return [value & mask for value in values]

  def _location(self, reg):
    try: return self.locations[reg]
    except (KeyError, TypeError): pass
    kind = self._validate(reg)
    _, number, component = reg
    if not self.merged or kind not in ('r', 'hr'): location = None
    else:
      half = kind == 'hr'
      flat = number * 4 + component
      location = 'gpr', flat if half else flat * 2, 1 if half else 2
    self.locations[reg] = location
    return location

  def _uop_location(self, reg):
    kind = self._validate(reg)
    _, number, component = reg
    flat = number * 4 + component
    if kind == 'r': return ('gpr', flat * 2, 2) if self.merged else ('r', flat, 1)
    if kind == 'hr': return ('gpr', flat, 1) if self.merged else ('hr', flat, 1)
    if kind == 'c': return 'c', flat, 1
    if kind == 'p': return 'p', component, 1
    raise ValueError(f'half constant register {reg} has no independent UOp storage')

  def _store_uop(self, reg, values):
    if self._validate(reg) == 'hc': return
    file, offset, size = self._uop_location(reg)
    view = self.uop_views[file]
    part_bits = 16 if file in ('hr', 'gpr') else 32
    part_mask = (1 << part_bits) - 1
    for part in range(size):
      for lane, value in enumerate(values):
        view[(offset + part) * self.lane_count + lane] = (value >> (part * part_bits)) & part_mask

  def _load_uop(self, reg):
    if self._validate(reg) == 'hc': return self._read_half_constant(reg, False)
    file, offset, size = self._uop_location(reg)
    view = self.uop_views[file]
    part_bits = 16 if file in ('hr', 'gpr') else 32
    return [sum(int(view[(offset + part) * self.lane_count + lane]) << (part * part_bits) for part in range(size))
            for lane in range(self.lane_count)]

  def _store(self, reg, values, initializing=False, defined=None):
    if len(values) != self.lane_count: raise ValueError(f'invalid lane count for {reg}')
    values = self._normalize(reg, values)
    if defined is None: defined = [True] * self.lane_count
    if len(defined) != self.lane_count: raise ValueError(f'invalid defined mask for {reg}')
    location = self._location(reg)
    if location is None:
      self.regs[reg] = list(values)
      self.defined[reg] = list(defined)
      self._store_uop(reg, values)
      return
    file, offset, size = location
    for part in range(size):
      part_values = [(value >> (part * 16)) & 0xffff for value in values]
      slot = file, offset + part
      if initializing and slot in self.slots and self.slots[slot] != part_values:
        raise ValueError(f'conflicting IR3 register aliases for {reg}')
      self.slots[slot] = part_values
      self.slot_defined[slot] = list(defined)
    self.regs[reg] = list(values)
    self.defined[reg] = list(defined)
    self._store_uop(reg, values)
    if not initializing and not self._defer_sync:
      for alias in tuple(self.regs):
        if alias != reg and self._overlaps(reg, alias):
          self.regs[alias], self.defined[alias] = self._load_state(alias)

  def _load_state(self, reg):
    location = self._location(reg)
    if location is None: return self.regs[reg], self.defined[reg]
    file, offset, size = location
    if not all((file, offset + part) in self.slots for part in range(size)): raise KeyError(reg)
    values = [sum(self.slots[file, offset + part][lane] << (part * 16) for part in range(size))
              for lane in range(self.lane_count)]
    defined = [all(self.slot_defined[file, offset + part][lane] for part in range(size))
               for lane in range(self.lane_count)]
    return values, defined

  def _load(self, reg):
    values, defined = self._load_state(reg)
    if any(required and not valid for required, valid in zip(self.required_mask(), defined, strict=True)): raise KeyError(reg)
    return values

  def _overlaps(self, left, right):
    left_location, right_location = self._location(left), self._location(right)
    if left_location is None or right_location is None or left_location[0] != right_location[0]: return False
    _, left_offset, left_size = left_location
    _, right_offset, right_size = right_location
    return left_offset < right_offset + right_size and right_offset < left_offset + left_size

  def _sync(self):
    for reg in self.regs:
      if self._location(reg) is not None: self.regs[reg], self.defined[reg] = self._load_state(reg)

  def _read_half_constant(self, reg, floating):
    _, number, component = reg
    if self.constant_demotion:
      values = self._load(('c', number, component))
      return [_f32_to_f16_bits(_as_f32(value)) for value in values] if floating else [value & 0xffff for value in values]
    half_index = number * 4 + component
    full_index, high = divmod(half_index, 2)
    return [(value >> (high * 16)) & 0xffff for value in self._load(('c', full_index // 4, full_index % 4))]

  def __getitem__(self, reg):
    return self.read(reg)

  def read(self, reg, floating=False):
    try: return self._load(reg)
    except KeyError:
      if self._validate(reg) != 'hc': raise
    return self._read_half_constant(reg, floating)

  def __setitem__(self, reg, values):
    if self._validate(reg) in ('c', 'hc'): raise ValueError(f'cannot write IR3 constant register {reg}')
    self._store(reg, values)

  def raw(self, reg):
    try: return self._load_state(reg)
    except KeyError: return [0] * self.lane_count, [False] * self.lane_count

  def write(self, reg, values, mask):
    if self._validate(reg) in ('c', 'hc'): raise ValueError(f'cannot write IR3 constant register {reg}')
    previous, defined = self.raw(reg)
    self._store(reg, [value if enabled else old for value, old, enabled in zip(values, previous, mask, strict=True)],
                defined=[valid or enabled for valid, enabled in zip(defined, mask, strict=True)])

@dataclass
class _IR3ExecutionState:
  regs: IR3RegisterFile
  pc: int
  active: list[bool]
  predication_mask: list[bool]
  predication_mode: str
  parked: list[tuple[int, list[bool]]]
  executed_instructions: int = 0
  done: bool = False
  barrier_pc: int|None = None

def _next_reg(reg):
  kind, number, component = reg
  return kind, number + (component == 3), (component + 1) % 4

def _reg_offset(reg, offset):
  kind, number, component = reg
  return kind, number + (component + offset) // 4, (component + offset) % 4

def _repeated_sources(inst, component):
  repeat_srcs = inst.repeat_srcs or (False,) * len(inst.srcs)
  return tuple(_reg_offset(src, component) if repeated and isinstance(src, tuple) else src
               for src, repeated in zip(inst.srcs, repeat_srcs, strict=True))

_UOP_REGISTER_FILES = {'r': 0, 'hr': 1, 'gpr': 2, 'c': 3, 'p': 4}

class _UOpRegisterAccess:
  def __init__(self, buffers, lane, lane_count, merged, constant_demotion=False):
    self.buffers, self.lane, self.lane_count = buffers, lane, lane_count
    self.merged, self.constant_demotion = merged, constant_demotion

  def _flat(self, reg):
    if len(reg) == 2: return reg[0], reg[1].cast(dtypes.int)
    kind, number, component = reg
    return kind, UOp.const(number * 4 + component, dtypes.int)

  def _index(self, slot):
    return slot * UOp.const(self.lane_count, dtypes.int) + self.lane

  def load(self, reg, floating=False):
    kind, flat = self._flat(reg)
    if kind == 'r' and self.merged:
      low = self.buffers['gpr'].index(self._index(flat * UOp.const(2, dtypes.int))).load().cast(dtypes.uint32)
      high = self.buffers['gpr'].index(self._index(flat * UOp.const(2, dtypes.int) + UOp.const(1, dtypes.int))).load().cast(dtypes.uint32)
      return low | (high << UOp.const(16, dtypes.uint32))
    if kind == 'hr':
      file, slot = ('gpr', flat) if self.merged else ('hr', flat)
      return self.buffers[file].index(self._index(slot)).load().cast(dtypes.uint32)
    if kind == 'hc':
      if self.constant_demotion:
        value = self.buffers['c'].index(self._index(flat)).load()
        return value if floating else value & UOp.const(0xffff, dtypes.uint32)
      slot, high = flat >> UOp.const(1, dtypes.int), flat & UOp.const(1, dtypes.int)
      value = self.buffers['c'].index(self._index(slot)).load()
      return (value >> (high.cast(dtypes.uint32) * UOp.const(16, dtypes.uint32))) & UOp.const(0xffff, dtypes.uint32)
    return self.buffers[kind].index(self._index(flat)).load()

  def store(self, reg, value, after=None):
    kind, flat = self._flat(reg)
    if kind == 'r' and self.merged:
      output = self.buffers['gpr'].after(after) if after is not None else self.buffers['gpr']
      return [output.index(self._index(flat * UOp.const(2, dtypes.int) + UOp.const(part, dtypes.int))).store(
        (value.cast(dtypes.uint32) >> UOp.const(part * 16, dtypes.uint32)).cast(dtypes.uint16)) for part in range(2)]
    file, slot = (('gpr', flat) if kind == 'hr' and self.merged else
                  ('hr', flat) if kind == 'hr' else ('p', flat) if kind == 'p' else ('r', flat))
    output = self.buffers[file].after(after) if after is not None else self.buffers[file]
    return [output.index(self._index(slot)).store(value.cast(self.buffers[file].dtype))]

@functools.cache
def _uop_register_integer_runner(lane_count, operation, mask, source_mask, src_abs, src_neg,
                                 merged, constant_demotion, dst_kind, src_kinds):
  buffers = {
    'r': UOp.param(0, dtypes.uint32, (256 * lane_count,)),
    'hr': UOp.param(1, dtypes.uint16, (256 * lane_count,)),
    'gpr': UOp.param(2, dtypes.uint16, (512 * lane_count,)),
    'c': UOp.param(3, dtypes.uint32, (2048 * lane_count,)),
    'p': UOp.param(4, dtypes.uint32, (4 * lane_count,)),
  }
  fields = UOp.param(5, dtypes.uint32, (1 + len(src_kinds),))
  lane = UOp.range(lane_count, 0)
  access = _UOpRegisterAccess(buffers, lane, lane_count, merged, constant_demotion)
  dst = (dst_kind, fields.index(UOp.const(0)).load())
  srcs = tuple(fields.index(UOp.const(index + 1)).load() if kind is None else
               (kind, fields.index(UOp.const(index + 1)).load()) for index, kind in enumerate(src_kinds))

  def load(source):
    if isinstance(source, UOp): return source
    return access.load(source)

  operands = tuple(load(source) for source in srcs)
  lhs = operands[0]
  rhs = operands[1] if len(operands) >= 2 else UOp.const(0, dtypes.uint32)
  if operation == 'add': result = lhs + rhs
  elif operation == 'sub': result = lhs - rhs
  elif operation == 'and': result = lhs & rhs
  elif operation == 'or': result = lhs | rhs
  elif operation == 'xor': result = lhs ^ rhs
  elif operation == 'not': result = lhs ^ UOp.const(0xffffffff, dtypes.uint32)
  elif operation == 'clz':
    result, value = UOp.const(0, dtypes.uint32), lhs
    for shift in (16, 8, 4, 2, 1):
      shifted = value >> UOp.const(shift, dtypes.uint32)
      upper_is_zero = shifted.eq(UOp.const(0, dtypes.uint32))
      result = result + upper_is_zero.where(UOp.const(shift, dtypes.uint32), UOp.const(0, dtypes.uint32))
      value = upper_is_zero.where(value, shifted)
    # Mesa relies on CLZ_B returning -1 for zero when it lowers find_lsb and ufind_msb.
    result = lhs.eq(UOp.const(0, dtypes.uint32)).where(UOp.const(0xffffffff, dtypes.uint32), result)
  elif operation == 'mov': result = lhs
  elif operation == 'mask8': result = lhs & UOp.const(0xff, dtypes.uint32)
  elif operation == 'mask16': result = lhs & UOp.const(0xffff, dtypes.uint32)
  elif operation in ('sext8', 'sext16'):
    sign = 0x80 if operation == 'sext8' else 0x8000
    width_mask = 0xff if operation == 'sext8' else 0xffff
    value = lhs & UOp.const(width_mask, dtypes.uint32)
    result = ((value ^ UOp.const(sign, dtypes.uint32)) - UOp.const(sign, dtypes.uint32))
  elif operation == 'absneg.s':
    sign = 0x8000 if source_mask == 0xffff else 0x80000000
    value = lhs & UOp.const(source_mask, dtypes.uint32)
    signed = ((value ^ UOp.const(sign, dtypes.uint32)) - UOp.const(sign, dtypes.uint32)).bitcast(dtypes.int32)
    if src_abs: signed = (signed < UOp.const(0, dtypes.int32)).where(-signed, signed)
    if src_neg: signed = -signed
    result = signed.bitcast(dtypes.uint32)
  elif operation in ('shl', 'shr', 'ashr'):
    shift_mask = 15 if source_mask == 0xffff else 31
    amount = (rhs & UOp.const(shift_mask, dtypes.uint32)).cast(dtypes.int32)
    value = lhs & UOp.const(source_mask, dtypes.uint32)
    if operation == 'shl': result = value << amount
    elif operation == 'shr': result = value >> amount
    else:
      sign = 0x8000 if source_mask == 0xffff else 0x80000000
      signed = ((value ^ UOp.const(sign, dtypes.uint32)) - UOp.const(sign, dtypes.uint32)).bitcast(dtypes.int32)
      result = (signed >> amount).bitcast(dtypes.uint32)
  elif operation in ('shrm', 'shlm', 'shrg', 'shlg'):
    shift_mask = 15 if source_mask == 0xffff else 31
    amount = (operands[0] & UOp.const(shift_mask, dtypes.uint32)).cast(dtypes.int32)
    value = operands[1] & UOp.const(source_mask, dtypes.uint32)
    shifted = (value >> amount) if operation in ('shrm', 'shrg') else (value << amount)
    result = (shifted & operands[2]) if operation in ('shrm', 'shlm') else (shifted | operands[2])
  elif operation == 'mull.u':
    result = (lhs & UOp.const(0xffff, dtypes.uint32)) * (rhs & UOp.const(0xffff, dtypes.uint32))
  elif operation == 'mul.s24': result = (lhs * rhs) & UOp.const(0xffff, dtypes.uint32)
  elif operation in ('sel.b16', 'sel.b32'):
    result = operands[1].ne(UOp.const(0, dtypes.uint32)).where(operands[0], operands[2])
  elif operation == 'madsh.m16':
    result = (((operands[0] & UOp.const(0xffff, dtypes.uint32)) *
               ((operands[1] >> UOp.const(16, dtypes.uint32)) & UOp.const(0xffff, dtypes.uint32))) <<
              UOp.const(16, dtypes.uint32)) + operands[2]
  elif operation == 'andg': result = (operands[0] & operands[1]) | operands[2]
  elif operation in ('min.u', 'max.u', 'min.s', 'max.s'):
    left, right = lhs & UOp.const(source_mask, dtypes.uint32), rhs & UOp.const(source_mask, dtypes.uint32)
    if operation.endswith('.s'):
      sign = 0x8000 if source_mask == 0xffff else 0x80000000
      left = ((left ^ UOp.const(sign, dtypes.uint32)) - UOp.const(sign, dtypes.uint32)).bitcast(dtypes.int32)
      right = ((right ^ UOp.const(sign, dtypes.uint32)) - UOp.const(sign, dtypes.uint32)).bitcast(dtypes.int32)
    result = left.minimum(right) if operation.startswith('min.') else left.maximum(right)
    if result.dtype != dtypes.uint32: result = result.bitcast(dtypes.uint32)
  elif operation.startswith('cmps.'):
    left, right = lhs & UOp.const(source_mask, dtypes.uint32), rhs & UOp.const(source_mask, dtypes.uint32)
    if '.s.' in operation:
      sign = 0x8000 if source_mask == 0xffff else 0x80000000
      left = ((left ^ UOp.const(sign, dtypes.uint32)) - UOp.const(sign, dtypes.uint32)).bitcast(dtypes.int32)
      right = ((right ^ UOp.const(sign, dtypes.uint32)) - UOp.const(sign, dtypes.uint32)).bitcast(dtypes.int32)
    condition = operation.rsplit('.', 1)[1]
    if condition == 'lt': comparison = left < right
    elif condition == 'ge': comparison = left >= right
    elif condition == 'ne': comparison = left.ne(right)
    elif condition == 'eq': comparison = left.eq(right)
    else: raise ValueError(f'unsupported UOp comparison {operation}')
    result = comparison.cast(dtypes.uint32)
  else: raise ValueError(f'unsupported UOp integer operation {operation}')
  # A6xx computes these unsigned results at source width, then zero-extends them to destination width.
  if source_mask != 0xffffffff and operation in (
      'add', 'sub', 'min.u', 'max.u', 'and', 'or', 'not', 'xor', 'mull.u',
      'shl', 'shr', 'ashr', 'shrm', 'shlm', 'shrg', 'shlg', 'andg'):
    result = result & UOp.const(source_mask, dtypes.uint32)
  if mask != 0xffffffff: result = result & UOp.const(mask, dtypes.uint32)

  stores = access.store(dst, result)
  sink = UOp.sink(*stores).end(lane).sink(arg=KernelInfo(name=f'qcom_{operation}_register'))
  to_program = importlib.import_module('tinygrad.codegen').to_program
  get_runtime = importlib.import_module('tinygrad.engine.realize').get_runtime
  program = to_program(sink, Device['CPU'].renderer)
  return program, get_runtime('CPU', program)

@functools.cache
def _uop_register_float_runner(lane_count, operation, source_half, src_abs, src_neg, sat, merged, constant_demotion,
                               dst_kind, src_kinds):
  buffers = {
    'r': UOp.param(0, dtypes.uint32, (256 * lane_count,)),
    'hr': UOp.param(1, dtypes.uint16, (256 * lane_count,)),
    'gpr': UOp.param(2, dtypes.uint16, (512 * lane_count,)),
    'c': UOp.param(3, dtypes.uint32, (2048 * lane_count,)),
    'p': UOp.param(4, dtypes.uint32, (4 * lane_count,)),
  }
  fields = UOp.param(5, dtypes.uint32, (1 + len(src_kinds),))
  lane = UOp.range(lane_count, 0)
  access = _UOpRegisterAccess(buffers, lane, lane_count, merged, constant_demotion)
  dst = (dst_kind, fields.index(UOp.const(0)).load())
  srcs = tuple(fields.index(UOp.const(index + 1)).load().bitcast(dtypes.float32) if kind is None else
               (kind, fields.index(UOp.const(index + 1)).load()) for index, kind in enumerate(src_kinds))

  def load_bits(source):
    if isinstance(source, UOp): return source.bitcast(dtypes.uint32)
    return access.load(source)

  def load_float(source, absolute, negate):
    if isinstance(source, UOp): value = source
    else:
      bits = access.load(source, True)
      half = source_half or source[0] in ('hr', 'hc')
      if source[0] == 'hc' and constant_demotion:
        value = bits.bitcast(dtypes.float32).cast(dtypes.float16).cast(dtypes.float32)
      elif half:
        value = bits.cast(dtypes.uint16).bitcast(dtypes.float16).cast(dtypes.float32)
      else: value = bits.bitcast(dtypes.float32)
    if absolute: value = (value.bitcast(dtypes.uint32) & UOp.const(0x7fffffff, dtypes.uint32)).bitcast(dtypes.float32)
    if negate: value = (value.bitcast(dtypes.uint32) ^ UOp.const(0x80000000, dtypes.uint32)).bitcast(dtypes.float32)
    return value

  operands = tuple(load_float(source, absolute, negate) for source, absolute, negate in zip(srcs, src_abs, src_neg, strict=True))
  if operation in ('cov.u16f16', 'cov.s16f16', 'cov.u16f32', 'cov.s16f32',
                    'cov.u32f16', 'cov.s32f16', 'cov.u32f32', 'cov.s32f32'):
    raw = load_bits(srcs[0])
    if operation.startswith(('cov.u16', 'cov.s16')): raw = raw & UOp.const(0xffff, dtypes.uint32)
    if operation in ('cov.s16f16', 'cov.s16f32'):
      signed = ((raw ^ UOp.const(0x8000, dtypes.uint32)) - UOp.const(0x8000, dtypes.uint32)).bitcast(dtypes.int32)
      result = signed.cast(dtypes.float32)
    elif operation in ('cov.s32f16', 'cov.s32f32'): result = raw.bitcast(dtypes.int32).cast(dtypes.float32)
    else: result = raw.cast(dtypes.float32)
  elif operation in ('cov.f16f32', 'cov.f32f16'): result = operands[0]
  elif operation in ('cov.f32s16', 'cov.f16s16', 'cov.f32s32', 'cov.f16s32'):
    value = operands[0]
    if operation in ('cov.f32s32', 'cov.f16s32'):
      value = (value >= UOp.const(float(1 << 31), dtypes.float32)).where(
        value - UOp.const(float(1 << 32), dtypes.float32), value)
    result = value.cast(dtypes.int32).bitcast(dtypes.uint32)
    if operation in ('cov.f32s16', 'cov.f16s16'): result = result & UOp.const(0xffff, dtypes.uint32)
  elif operation in ('cov.f32u16', 'cov.f16u16', 'cov.f32u32', 'cov.f16u32'):
    result = operands[0].cast(dtypes.uint32)
    if operation in ('cov.f32u16', 'cov.f16u16'): result = result & UOp.const(0xffff, dtypes.uint32)
  elif operation == 'add.f': result = operands[0] + operands[1]
  elif operation == 'mul.f': result = operands[0] * operands[1]
  elif operation in ('mad.f16', 'mad.f32'):
    product_dtype = dtypes.uint16 if operation == 'mad.f16' else dtypes.uint32
    product_bits = UOp.placeholder((lane_count,), product_dtype, slot=1, addrspace=AddrSpace.LOCAL)
    product_value = (operands[0] * operands[1]).cast(dtypes.float16).bitcast(dtypes.uint16) if operation == 'mad.f16' else \
                    (operands[0] * operands[1]).bitcast(dtypes.uint32)
    product_store = product_bits.index(lane).store(product_value)
    product = product_bits.after(product_store).index(lane).load().bitcast(
      dtypes.float16 if operation == 'mad.f16' else dtypes.float32).cast(dtypes.float32)
    result = product + operands[2]
  elif operation in ('min.f', 'max.f'):
    lhs, rhs = operands
    zero = UOp.const(0.0, dtypes.float32)
    lhs_nan, rhs_nan = lhs.ne(lhs), rhs.ne(rhs)
    both_zero = lhs.eq(zero) & rhs.eq(zero)
    zero_bits = lhs.bitcast(dtypes.uint32) | rhs.bitcast(dtypes.uint32) if operation == 'min.f' else \
                lhs.bitcast(dtypes.uint32) & rhs.bitcast(dtypes.uint32)
    zero_value = zero_bits.bitcast(dtypes.float32)
    ordered = (lhs < rhs).where(lhs, rhs) if operation == 'min.f' else (lhs > rhs).where(lhs, rhs)
    result = lhs_nan.where(rhs, rhs_nan.where(lhs, both_zero.where(zero_value, ordered)))
  elif operation == 'sign.f':
    bits = operands[0].bitcast(dtypes.uint32)
    magnitude = bits & UOp.const(0x7fffffff, dtypes.uint32)
    signed_one = ((bits & UOp.const(0x80000000, dtypes.uint32)) |
                  UOp.const(0x3f800000, dtypes.uint32)).bitcast(dtypes.float32)
    result = operands[0].ne(operands[0]).where(UOp.const(0.0, dtypes.float32),
      magnitude.eq(UOp.const(0, dtypes.uint32)).where(operands[0], signed_one))
  elif operation == 'absneg.f': result = operands[0]
  elif operation == 'exp2': result = operands[0].exp2()
  elif operation == 'log2': result = operands[0].log2()
  elif operation == 'sin': result = operands[0].sin()
  elif operation == 'cos': result = (UOp.const(math.pi / 2, dtypes.float32) - operands[0]).sin()
  elif operation in ('sqrt', 'sqrt.abs'): result = operands[0].sqrt()
  elif operation == 'rsq': result = operands[0].sqrt().reciprocal()
  elif operation == 'rcp': result = operands[0].reciprocal()
  elif operation == 'trunc.f': result = operands[0].trunc()
  elif operation == 'floor.f':
    truncated = operands[0].trunc()
    result = (operands[0] < truncated).where(truncated - UOp.const(1.0, dtypes.float32), truncated)
  elif operation.startswith('cmps.f.'):
    condition = operation.rsplit('.', 1)[1]
    if condition == 'lt': result = operands[0] < operands[1]
    elif condition == 'ge': result = operands[0] >= operands[1]
    elif condition == 'ne': result = operands[0].ne(operands[1])
    elif condition == 'eq': result = operands[0].eq(operands[1])
    else: raise ValueError(f'unsupported UOp float comparison {operation}')
    result = result.cast(dtypes.uint32)
  else: raise ValueError(f'unsupported UOp float operation {operation}')
  if sat:
    zero, one = UOp.const(0.0, dtypes.float32), UOp.const(1.0, dtypes.float32)
    result = (result > zero).where(result.minimum(one), zero)

  kind = dst[0]
  dependency = None
  if operation.startswith('cmps.f.') or operation in ('cov.f32s16', 'cov.f16s16', 'cov.f32u16', 'cov.f16u16',
                                                       'cov.f32s32', 'cov.f16s32', 'cov.f32u32', 'cov.f16u32'):
    stored = result.cast(dtypes.uint16 if kind == 'hr' else dtypes.uint32)
  else:
    if source_half:
      temporary = UOp.placeholder((lane_count,), dtypes.uint16, slot=0, addrspace=AddrSpace.LOCAL)
      dependency = temporary.index(lane).store(result.cast(dtypes.float16).bitcast(dtypes.uint16))
      result = temporary.after(dependency).index(lane).load().bitcast(dtypes.float16).cast(dtypes.float32)
    stored = result.cast(dtypes.float16).bitcast(dtypes.uint16) if kind == 'hr' else result.bitcast(dtypes.uint32)
  stores = access.store(dst, stored, dependency)
  sink = UOp.sink(*stores).end(lane).sink(arg=KernelInfo(name=f'qcom_{operation}_register'))
  to_program = importlib.import_module('tinygrad.codegen').to_program
  get_runtime = importlib.import_module('tinygrad.engine.realize').get_runtime
  program = to_program(sink, Device['CPU'].renderer)
  return program, get_runtime('CPU', program)

@functools.cache
def _uop_register_swizzle_runner(lane_count, merged, dsts, srcs):
  buffers = {
    'r': UOp.param(0, dtypes.uint32, (256 * lane_count,)),
    'hr': UOp.param(1, dtypes.uint16, (256 * lane_count,)),
    'gpr': UOp.param(2, dtypes.uint16, (512 * lane_count,)),
    'c': UOp.param(3, dtypes.uint32, (2048 * lane_count,)),
    'p': UOp.param(4, dtypes.uint32, (4 * lane_count,)),
  }
  lane = UOp.range(lane_count, 0)
  access = _UOpRegisterAccess(buffers, lane, lane_count, merged)

  staged = tuple(UOp.placeholder((lane_count,), dtypes.uint32, slot=index, addrspace=AddrSpace.LOCAL) for index in range(2))
  stage_stores = tuple(buffer.index(lane).store(access.load(src)) for buffer, src in zip(staged, srcs, strict=True))
  staged_values = tuple(buffer.after(UOp.sink(*stage_stores)).index(lane).load() for buffer in staged)

  stores = []
  previous = None
  for dst, value in zip(dsts, staged_values, strict=True):
    output_stores = access.store(dst, value, previous)
    stores.extend(output_stores)
    previous = UOp.sink(*output_stores)
  sink = UOp.sink(*stores).end(lane).sink(arg=KernelInfo(name='qcom_swz_register'))
  to_program = importlib.import_module('tinygrad.codegen').to_program
  get_runtime = importlib.import_module('tinygrad.engine.realize').get_runtime
  program = to_program(sink, Device['CPU'].renderer)
  return program, get_runtime('CPU', program)

@functools.cache
def _uop_memory_runner(lane_count, operation, merged, constant_demotion, local_memory_size, private_memory_size,
                       dst_kind, address_kind, value_kind, size):
  buffers = {
    'r': UOp.param(0, dtypes.uint32, (256 * lane_count,)),
    'hr': UOp.param(1, dtypes.uint16, (256 * lane_count,)),
    'gpr': UOp.param(2, dtypes.uint16, (512 * lane_count,)),
    'c': UOp.param(3, dtypes.uint32, (2048 * lane_count,)),
    'p': UOp.param(4, dtypes.uint32, (4 * lane_count,)),
  }
  memories = {
    'g': UOp.param(5, dtypes.uint8, (1 << 48,)),
    'l': UOp.param(7, dtypes.uint8, (max(local_memory_size, 1),)),
    'p': UOp.param(8, dtypes.uint8, (max(private_memory_size * lane_count, 1),)),
  }
  enabled = UOp.param(6, dtypes.uint8, (lane_count,))
  fields = UOp.param(9, dtypes.uint32, (4,))
  lane = UOp.range(lane_count, 0)
  active = enabled.index(lane).load().ne(UOp.const(0, dtypes.uint8))
  access = _UOpRegisterAccess(buffers, lane, lane_count, merged, constant_demotion)

  def field(index): return fields.index(UOp.const(index, dtypes.int)).load()
  def reg_offset(reg, component): return reg[0], reg[1] + UOp.const(component, dtypes.int)

  dst = (dst_kind, field(0)) if dst_kind is not None else None
  address_reg = (address_kind, field(1))
  value_reg = (value_kind, field(2)) if value_kind is not None else None
  offset = field(3).bitcast(dtypes.int32).cast(dtypes.int64)

  space = operation[2]
  memory = memories[space]
  if space == 'g':
    low, high = access.load(address_reg), access.load((address_kind, field(1) + UOp.const(1, dtypes.uint32)))
    address = low.cast(dtypes.uint64) | (high.cast(dtypes.uint64) << UOp.const(32, dtypes.uint64))
  else:
    address = access.load(address_reg).cast(dtypes.uint64)
    if space == 'p': address = address + lane.cast(dtypes.uint64) * UOp.const(private_memory_size, dtypes.uint64)
  address = (offset >= UOp.const(0, dtypes.int64)).where(address + offset.cast(dtypes.uint64),
                                                        address - (-offset).cast(dtypes.uint64))
  width = 1 if operation.endswith('.u8') else 2 if operation.endswith('.u16') else 4
  stores = []
  previous = None
  for component in range(size):
    component_address = address + UOp.const(component * width, dtypes.uint64)
    if operation.startswith('ld'):
      value = UOp.const(0, dtypes.uint32)
      for byte in range(width):
        index = (component_address + UOp.const(byte, dtypes.uint64)).valid(active)
        part = active.where(memory.index(index).load().cast(dtypes.uint32), UOp.const(0, dtypes.uint32))
        value = value | (part << UOp.const(byte * 8, dtypes.uint32))
      output_stores = access.store(reg_offset(dst, component), value, previous)
      stores.extend(output_stores)
      previous = UOp.sink(*output_stores)
    else:
      value = access.load(reg_offset(value_reg, component))
      for byte in range(width):
        index = (component_address + UOp.const(byte, dtypes.uint64)).valid(active)
        target = memory.index(index)
        part = ((value >> UOp.const(byte * 8, dtypes.uint32)) & UOp.const(0xff, dtypes.uint32)).cast(dtypes.uint8)
        stores.append(target.store(part))
  sink = UOp.sink(*stores).end(lane).sink(arg=KernelInfo(name=f'qcom_{operation}_memory'))
  to_program = importlib.import_module('tinygrad.codegen').to_program
  get_runtime = importlib.import_module('tinygrad.engine.realize').get_runtime
  program = to_program(sink, Device['CPU'].renderer)
  return program, get_runtime('CPU', program)

@functools.cache
def _uop_image_runner(lane_count, operation, merged, constant_demotion, dst, value_reg, coordinate_reg,
                      width, height, pitch, itemsize, components):
  buffers = {
    'r': UOp.param(0, dtypes.uint32, (256 * lane_count,)),
    'hr': UOp.param(1, dtypes.uint16, (256 * lane_count,)),
    'gpr': UOp.param(2, dtypes.uint16, (512 * lane_count,)),
    'c': UOp.param(3, dtypes.uint32, (2048 * lane_count,)),
    'p': UOp.param(4, dtypes.uint32, (4 * lane_count,)),
  }
  memory = UOp.param(5, dtypes.uint8, (pitch * height,))
  enabled = UOp.param(6, dtypes.uint8, (lane_count,))
  lane = UOp.range(lane_count, 0)
  active = enabled.index(lane).load().ne(UOp.const(0, dtypes.uint8))
  access = _UOpRegisterAccess(buffers, lane, lane_count, merged, constant_demotion)
  x, y = access.load(coordinate_reg), access.load(_next_reg(coordinate_reg))
  in_bounds = active & (x < UOp.const(width, dtypes.uint32)) & (y < UOp.const(height, dtypes.uint32))
  pixel = y.cast(dtypes.uint64) * UOp.const(pitch, dtypes.uint64) + \
    x.cast(dtypes.uint64) * UOp.const(4 * itemsize, dtypes.uint64)
  stores, previous = [], None
  for image_component in components:
    component_address = pixel + UOp.const(image_component * itemsize, dtypes.uint64)
    if operation == 'isam':
      raw = UOp.const(0, dtypes.uint32)
      for byte in range(itemsize):
        index = (component_address + UOp.const(byte, dtypes.uint64)).valid(in_bounds)
        part = in_bounds.where(memory.index(index).load().cast(dtypes.uint32), UOp.const(0, dtypes.uint32))
        raw = raw | (part << UOp.const(byte * 8, dtypes.uint32))
      value = raw if itemsize == 4 else raw.cast(dtypes.uint16).bitcast(dtypes.float16).cast(dtypes.float32).bitcast(dtypes.uint32)
      output_stores = access.store(_reg_offset(dst, image_component), value, previous)
      stores.extend(output_stores)
      previous = UOp.sink(*output_stores)
    else:
      raw = access.load(_reg_offset(value_reg, image_component), operation == 'stib.f16')
      if operation == 'stib.f16' and itemsize == 4:
        raw = raw.cast(dtypes.uint16).bitcast(dtypes.float16).cast(dtypes.float32).bitcast(dtypes.uint32)
      elif operation == 'stib.f32' and itemsize == 2:
        raw = raw.bitcast(dtypes.float32).cast(dtypes.float16).bitcast(dtypes.uint16).cast(dtypes.uint32)
      for byte in range(itemsize):
        index = (component_address + UOp.const(byte, dtypes.uint64)).valid(in_bounds)
        part = ((raw >> UOp.const(byte * 8, dtypes.uint32)) & UOp.const(0xff, dtypes.uint32)).cast(dtypes.uint8)
        stores.append(memory.index(index).store(part))
  sink = UOp.sink(*stores).end(lane).sink(arg=KernelInfo(name=f'qcom_{operation}_image'))
  to_program = importlib.import_module('tinygrad.codegen').to_program
  get_runtime = importlib.import_module('tinygrad.engine.realize').get_runtime
  program = to_program(sink, Device['CPU'].renderer)
  return program, get_runtime('CPU', program)

class IR3UOpExecutor:
  def __init__(self, lane_count, local_memory_size, private_memory_size, local_mem, private_mem):
    self.lane_count = lane_count
    self.local_memory_size, self.private_memory_size = local_memory_size, private_memory_size
    self.vmem = Buffer('CPU', 1 << 48, dtypes.uint8, options=BufferSpec(external_ptr=0)).ensure_allocated()
    self.enabled = Buffer('CPU', lane_count, dtypes.uint8).ensure_allocated()
    self.enabled_view = self.enabled.as_memoryview(force_zero_copy=True).cast('B')
    self.register_fields = Buffer('CPU', 8, dtypes.uint32).ensure_allocated()
    self.register_fields_view = self.register_fields.as_memoryview(force_zero_copy=True).cast('I')
    self.local = Buffer('CPU', max(local_memory_size, 1), dtypes.uint8).ensure_allocated()
    self.private = Buffer('CPU', max(private_memory_size * lane_count, 1), dtypes.uint8).ensure_allocated()
    ctypes.memset(self.local._buf.va_addr, 0, self.local.nbytes)
    ctypes.memset(self.private._buf.va_addr, 0, self.private.nbytes)
    self.local_view = self.local.as_memoryview(force_zero_copy=True).cast('B')
    self.private_view = self.private.as_memoryview(force_zero_copy=True).cast('B')
    self.local_defined: set[int] = set(local_mem)
    self.private_defined: set[tuple[int, int]] = set()
    for address, value in local_mem.items(): self.local_view[address] = value
    for (lane, address), value in private_mem.items():
      for byte in range(4):
        self.private_view[lane * private_memory_size + address + byte] = value >> (byte * 8) & 0xff
        self.private_defined.add((lane, address + byte))

  def _set_register_fields(self, dst, srcs):
    def encode(value):
      if isinstance(value, tuple): return value[1] * 4 + value[2]
      if isinstance(value, float): return _f32_bits(value)
      return value & 0xffffffff
    values = [encode(dst), *(encode(source) for source in srcs)]
    struct.pack_into(f'{len(values)}I', self.register_fields_view, 0, *values)

  def _set_memory_fields(self, dst, address_reg, value_reg, offset):
    def encode(value):
      if value is None: return 0
      return value[1] * 4 + value[2]
    struct.pack_into('4I', self.register_fields_view, 0, encode(dst), encode(address_reg), encode(value_reg), offset & 0xffffffff)

  def register_integer(self, regs, operation, dst, srcs, mask=0xffffffff, source_mask=None, src_abs=False, src_neg=False):
    regs._validate(dst)
    for source in srcs:
      if isinstance(source, tuple): regs[source]
    if source_mask is None: source_mask = mask
    self._set_register_fields(dst, srcs)
    program, runtime = _uop_register_integer_runner(self.lane_count, operation, mask, source_mask, src_abs, src_neg, regs.merged,
      regs.constant_demotion, dst[0], tuple(source[0] if isinstance(source, tuple) else None for source in srcs))
    addresses = [ctypes.c_uint64(regs.uop_buffers[file]._buf.va_addr) for file in _UOP_REGISTER_FILES]
    addresses.append(ctypes.c_uint64(self.register_fields._buf.va_addr))
    runtime.fxn(*(addresses[index] for index in program.arg.globals))
    return regs._load_uop(dst)

  def register_float(self, regs, operation, dst, srcs, source_half=False, src_abs=(), src_neg=(), sat=False):
    regs._validate(dst)
    for source in srcs:
      if isinstance(source, tuple): regs.read(source, source_half)
    if not src_abs: src_abs = (False,) * len(srcs)
    if not src_neg: src_neg = (False,) * len(srcs)
    self._set_register_fields(dst, srcs)
    program, runtime = _uop_register_float_runner(self.lane_count, operation, source_half, src_abs, src_neg, sat, regs.merged,
      regs.constant_demotion, dst[0], tuple(source[0] if isinstance(source, tuple) else None for source in srcs))
    addresses = [ctypes.c_uint64(regs.uop_buffers[file]._buf.va_addr) for file in _UOP_REGISTER_FILES]
    addresses.append(ctypes.c_uint64(self.register_fields._buf.va_addr))
    runtime.fxn(*(addresses[index] for index in program.arg.globals))
    return regs._load_uop(dst)

  def register_swizzle(self, regs, dsts, srcs):
    for source in srcs: regs[source]
    program, runtime = _uop_register_swizzle_runner(self.lane_count, regs.merged, dsts, srcs)
    addresses = [ctypes.c_uint64(regs.uop_buffers[file]._buf.va_addr) for file in _UOP_REGISTER_FILES]
    runtime.fxn(*(addresses[index] for index in program.arg.globals))
    return tuple(regs._load_uop(dst) for dst in dsts)

  def memory(self, regs, operation, dst, address_reg, value_reg, offset, size, active):
    regs[address_reg]
    if operation[2] == 'g': regs[_next_reg(address_reg)]
    if value_reg is not None:
      for component in range(size): regs[_reg_offset(value_reg, component)]
    self.enabled_view[:] = bytes(active)
    self._set_memory_fields(dst, address_reg, value_reg, offset)
    program, runtime = _uop_memory_runner(self.lane_count, operation, regs.merged, regs.constant_demotion,
      self.local_memory_size, self.private_memory_size, dst[0] if dst is not None else None, address_reg[0],
      value_reg[0] if value_reg is not None else None, size)
    addresses = [ctypes.c_uint64(regs.uop_buffers[file]._buf.va_addr) for file in _UOP_REGISTER_FILES]
    addresses.extend((ctypes.c_uint64(self.vmem._buf.va_addr), ctypes.c_uint64(self.enabled._buf.va_addr),
                      ctypes.c_uint64(self.local._buf.va_addr), ctypes.c_uint64(self.private._buf.va_addr),
                      ctypes.c_uint64(self.register_fields._buf.va_addr)))
    runtime.fxn(*(addresses[index] for index in program.arg.globals))
    if dst is None: return ()
    return tuple(regs._load_uop(_reg_offset(dst, component)) for component in range(size))

  def image(self, regs, operation, dst, value_reg, coordinate_reg, descriptor, components, active):
    regs[coordinate_reg], regs[_next_reg(coordinate_reg)]
    if value_reg is not None:
      for component in components: regs.read(_reg_offset(value_reg, component), operation == 'stib.f16')
    self.enabled_view[:] = bytes(active)
    program, runtime = _uop_image_runner(self.lane_count, operation, regs.merged, regs.constant_demotion, dst, value_reg,
      coordinate_reg, descriptor.width, descriptor.height, descriptor.pitch, descriptor.itemsize, components)
    addresses = [ctypes.c_uint64(regs.uop_buffers[file]._buf.va_addr) for file in _UOP_REGISTER_FILES]
    addresses.extend((ctypes.c_uint64(descriptor.address), ctypes.c_uint64(self.enabled._buf.va_addr)))
    runtime.fxn(*(addresses[index] for index in program.arg.globals))
    if dst is None: return ()
    return tuple(regs._load_uop(_reg_offset(dst, component)) for component in components)

def execute_instructions(instructions:list[IR3Instruction],
                         initial_regs:dict[tuple[str, int, int], list[int]]|IR3RegisterFile, lane_count:int,
                         check_range=None, local_mem:dict[int, int]|None=None,
                         private_mem:dict[tuple[int, int], int]|None=None, merged_regs=False, constant_demotion=False,
                         textures=(), uavs=(), samplers=(), local_memory_size=0, private_memory_size=0,
                         require_uniform_exit=False, execution_state:_IR3ExecutionState|None=None, stop_at_barrier=False):
  if local_mem is None: local_mem = {}
  if private_mem is None: private_mem = {}
  if execution_state is None:
    if isinstance(initial_regs, IR3RegisterFile): regs = initial_regs
    else: regs = IR3RegisterFile(initial_regs, lane_count, merged_regs, constant_demotion, defer_sync=True)
    execution_state = _IR3ExecutionState(regs, 0, [True] * lane_count, [True] * lane_count, 'none', [])
  else:
    if initial_regs is not execution_state.regs: raise ValueError('IR3 execution state does not own the supplied register file')
    regs = execution_state.regs
  if regs.lane_count != lane_count or regs.merged != merged_regs or regs.constant_demotion != constant_demotion:
    raise ValueError('IR3 register file does not match the execution mode')
  if execution_state.done: return regs
  uops = IR3UOpExecutor(lane_count, local_memory_size, private_memory_size, local_mem, private_mem)
  pc, active = execution_state.pc, execution_state.active
  predication_mask, predication_mode = execution_state.predication_mask, execution_state.predication_mode
  parked = execution_state.parked
  execution_state.barrier_pc = None

  def enabled_mask():
    if predication_mode == 'none': return active
    if predication_mode == 'true': return [enabled and predicate for enabled, predicate in zip(active, predication_mask, strict=True)]
    return [enabled and not predicate for enabled, predicate in zip(active, predication_mask, strict=True)]

  regs.required_mask = enabled_mask

  def park(resume_pc, mask):
    if any(mask): parked.append((resume_pc, mask))

  def control_target(offset):
    target = pc + offset - 1
    if not 0 <= target < len(instructions): raise ValueError(f'IR3 branch target {target} is outside the shader')
    return target

  def branch(values, offset):
    nonlocal active, pc
    if predication_mode != 'none': raise NotImplementedError('IR3 branch inside predication is unsupported')
    target = control_target(offset)
    enabled = enabled_mask()
    taken = [lane and value for lane, value in zip(enabled, values, strict=True)]
    fallthrough = [lane and not value for lane, value in zip(enabled, values, strict=True)]
    if any(taken) and any(fallthrough):
      if target < pc: raise NotImplementedError('divergent backward IR3 branch is unsupported')
      park(target, taken)
      active = fallthrough
    elif any(taken):
      active, pc = taken, target
    else: active = fallthrough

  def write(dst, values):
    regs.write(dst, values, enabled_mask())

  def memory_access(inst):
    is_load = inst.name.startswith('ld')
    if is_load: address_reg, offset, size = inst.srcs
    else: address_reg, value_reg, offset, size = inst.srcs
    if inst.name.endswith('.u32') and not 1 <= size <= 4:
      raise NotImplementedError(f'unsupported {inst.name.split(".")[0]} size {size}')
    width = 1 if inst.name.endswith('.u8') else 2 if inst.name.endswith('.u16') else 4
    space = inst.name[2]
    low = regs[address_reg]
    if space == 'g':
      high = regs[_next_reg(address_reg)]
      addresses = [lower | upper << 32 for lower, upper in zip(low, high, strict=True)]
    else: addresses = low.copy()
    active_mask = enabled_mask()
    for lane, (address, enabled) in enumerate(zip(addresses, active_mask, strict=True)):
      if not enabled: continue
      base, length = address + offset, size * width
      if space == 'g':
        if check_range is not None: check_range(base, length)
      else:
        capacity = local_memory_size if space == 'l' else private_memory_size
        if base < 0 or base + length > capacity:
          raise ValueError(f'{inst.name} address range {base:#x}:{base + length:#x} exceeds {space} memory size {capacity:#x}')
        defined = uops.local_defined if space == 'l' else uops.private_defined
        if is_load:
          missing = next((byte for byte in range(base, base + length)
                          if (byte if space == 'l' else (lane, byte)) not in defined), None)
          if missing is not None: raise KeyError(f'undefined {space} memory byte {missing:#x}')
        elif space == 'l':
          for byte in range(base, base + length): uops.local_defined.add(byte)
        else:
          for byte in range(base, base + length): uops.private_defined.add((lane, byte))
    outputs = uops.memory(regs, inst.name, inst.dst, address_reg,
                          None if is_load else value_reg, offset, size, active_mask)
    if is_load:
      for component, values in enumerate(outputs): write(_reg_offset(inst.dst, component), values)
    elif space in ('l', 'p'):
      for lane, (address, enabled) in enumerate(zip(addresses, active_mask, strict=True)):
        if not enabled: continue
        base = address + offset
        for component in range(size):
          component_base = base + component * width
          if space == 'l':
            for byte in range(width): local_mem[component_base + byte] = uops.local_view[component_base + byte]
          elif width == 4:
            private_mem[(lane, component_base)] = sum(
              uops.private_view[lane * private_memory_size + component_base + byte] << (byte * 8) for byte in range(4))

  values: list[Any]
  executed_instructions = execution_state.executed_instructions
  while pc < len(instructions):
    if executed_instructions == _MAX_INSTRUCTIONS_PER_WAVE:
      raise RuntimeError('exceeded 1M instructions in single wave, likely infinite loop')
    executed_instructions += 1
    inst = instructions[pc]
    if inst.jp:
      matching = [mask for resume_pc, mask in parked if resume_pc == pc]
      parked[:] = [(resume_pc, mask) for resume_pc, mask in parked if resume_pc != pc]
      for join_mask in matching:
        active = [left or right for left, right in zip(active, join_mask, strict=True)]
    pc += 1
    if inst.name == 'nop': continue
    if inst.name == 'end':
      execution_state.done = True
      break
    if inst.sat and inst.name not in ('add.f', 'min.f', 'max.f', 'exp2', 'log2', 'sin', 'cos', 'sqrt', 'sqrt.abs', 'rsq', 'rcp'):
      raise NotImplementedError(f'saturated IR3 execution {inst.name} is unsupported')
    if inst.name == 'swz.u32u32':
      dst0, dst1 = inst.dst
      values0, values1 = uops.register_swizzle(regs, inst.dst, inst.srcs)
      write(dst0, values0)
      write(dst1, values1)
      continue
    if inst.name in ('cmps.s.ge', 'cmps.s.lt', 'cmps.s.ne'):
      for component in range(inst.repeat + 1):
        srcs = _repeated_sources(inst, component)
        dst = _reg_offset(inst.dst, component)
        source_mask = 0xffff if any(_is_half_register(src) for src in srcs if isinstance(src, tuple)) else 0xffffffff
        dst_mask = 0xffff if _is_half_register(dst) else 0xffffffff
        write(dst, uops.register_integer(regs, inst.name, dst, srcs, dst_mask, source_mask))
      continue
    if inst.name == 'br':
      predicate, offset, inverted = inst.srcs
      values = [not value if inverted else bool(value) for value in regs[predicate]]
      branch(values, offset)
      continue
    if inst.name in ('brao', 'braa'):
      predicate1, predicate2, offset, inverted1, inverted2 = inst.srcs
      values1 = [not value if inverted1 else bool(value) for value in regs[predicate1]]
      values2 = [not value if inverted2 else bool(value) for value in regs[predicate2]]
      if inst.name == 'brao': values = [value1 or value2 for value1, value2 in zip(values1, values2, strict=True)]
      else: values = [value1 and value2 for value1, value2 in zip(values1, values2, strict=True)]
      branch(values, offset)
      continue
    if inst.name == 'jump':
      if predication_mode != 'none': raise NotImplementedError('IR3 jump inside predication is unsupported')
      target = control_target(inst.srcs[0])
      crossed = [(index, resume_pc) for index, (resume_pc, _) in enumerate(parked) if pc <= resume_pc < target]
      if crossed:
        park(target, active)
        index, _ = min(crossed, key=lambda item: item[1])
        pc, active = parked.pop(index)
      else: pc = target
      continue
    if inst.name == 'predt':
      predication_mask = [bool(value) for value in regs[('p', 0, 0)]]
      predication_mode = 'true'
      continue
    if inst.name == 'predf':
      predication_mask = [bool(value) for value in regs[('p', 0, 0)]]
      predication_mode = 'false'
      continue
    if inst.name == 'prede':
      predication_mode = 'none'
      continue
    if inst.name in ('shl.b', 'shr.b', 'ashr.b'):
      for component in range(inst.repeat + 1):
        src, shift = _repeated_sources(inst, component)
        source_half = inst.src_half or any(_is_half_register(value) for value in (src, shift) if isinstance(value, tuple))
        source_mask = 0xffff if source_half else 0xffffffff
        dst = _reg_offset(inst.dst, component)
        write(dst, uops.register_integer(regs, inst.name.split('.')[0], dst, (src, shift), source_mask=source_mask))
      continue
    if inst.name == 'absneg.s':
      for component in range(inst.repeat + 1):
        src = _reg_offset(inst.srcs[0], component) if inst.repeat_srcs[0] else inst.srcs[0]
        source_half = inst.src_half or _is_half_register(src)
        source_mask = 0xffff if source_half else 0xffffffff
        dst = _reg_offset(inst.dst, component)
        dst_mask = 0xffff if _is_half_register(dst) else 0xffffffff
        write(dst, uops.register_integer(regs, inst.name, dst, (src,), dst_mask, source_mask,
                                         inst.src_abs[0], inst.src_neg[0]))
      continue
    if inst.name == 'absneg.f':
      for component in range(inst.repeat + 1):
        src, = _repeated_sources(inst, component)
        source_half = inst.src_half or _is_half_register(src)
        dst = _reg_offset(inst.dst, component)
        write(dst, uops.register_float(regs, inst.name, dst, (src,), source_half, inst.src_abs, inst.src_neg))
      continue
    if inst.name == 'sign.f':
      for component in range(inst.repeat + 1):
        src, = _repeated_sources(inst, component)
        source_half = inst.src_half or _is_half_register(src)
        dst = _reg_offset(inst.dst, component)
        write(dst, uops.register_float(regs, inst.name, dst, (src,), source_half, (False,), (False,)))
      continue
    if inst.name in ('shrm', 'shlm', 'shrg', 'shlg'):
      for component in range(inst.repeat + 1):
        srcs = _repeated_sources(inst, component)
        dst = _reg_offset(inst.dst, component)
        source_mask = 0xffff if any(_is_half_register(src) for src in srcs if not isinstance(src, int)) else 0xffffffff
        dst_mask = 0xffff if _is_half_register(dst) else 0xffffffff
        write(dst, uops.register_integer(regs, inst.name, dst, srcs, dst_mask, source_mask))
      continue
    if inst.name == 'mull.u':
      for component in range(inst.repeat + 1):
        srcs = _repeated_sources(inst, component)
        dst = _reg_offset(inst.dst, component)
        mask = 0xffff if _is_half_register(dst) else 0xffffffff
        write(dst, uops.register_integer(regs, inst.name, dst, srcs, mask))
      continue
    if inst.name == 'mul.s24':
      write(inst.dst, uops.register_integer(regs, inst.name, inst.dst, inst.srcs, 0xffff))
      continue
    if inst.name == 'not.b':
      source_mask = 0xffff if inst.src_half else 0xffffffff
      for component in range(inst.repeat + 1):
        src = _reg_offset(inst.srcs[0], component) if inst.repeat_srcs[0] else inst.srcs[0]
        dst = _reg_offset(inst.dst, component)
        write(dst, uops.register_integer(regs, 'not', dst, (src,), source_mask=source_mask))
      continue
    if inst.name == 'clz.b':
      for component in range(inst.repeat + 1):
        src, = _repeated_sources(inst, component)
        dst = _reg_offset(inst.dst, component)
        write(dst, uops.register_integer(regs, 'clz', dst, (src,)))
      continue
    if inst.name in ('and.b', 'or.b', 'xor.b'):
      for component in range(inst.repeat + 1):
        srcs = tuple(_reg_offset(src, component) if repeated and not isinstance(src, int) else src
                     for src, repeated in zip(inst.srcs, inst.repeat_srcs, strict=True))
        dst = _reg_offset(inst.dst, component)
        mask = 0xffff if dst[0] == 'hr' else 0xffffffff
        write(dst, uops.register_integer(regs, inst.name.split('.')[0], dst, srcs, mask))
      continue
    if inst.name == 'sub.u':
      source_mask = 0xffff if inst.src_half else 0xffffffff
      for component in range(inst.repeat + 1):
        srcs = _repeated_sources(inst, component)
        dst = _reg_offset(inst.dst, component)
        write(dst, uops.register_integer(regs, 'sub', dst, srcs, source_mask=source_mask))
      continue
    if inst.name == 'mul.f16':
      for component in range(inst.repeat + 1):
        srcs = tuple(_reg_offset(src, component) if repeated else src
                     for src, repeated in zip(inst.srcs, inst.repeat_srcs, strict=True))
        dst = _reg_offset(inst.dst, component)
        write(dst, uops.register_float(regs, 'mul.f', dst, srcs, True, (False, False), (False, False)))
      continue
    if inst.name == 'mul.f':
      for component in range(inst.repeat + 1):
        srcs = _repeated_sources(inst, component)
        source_half = inst.src_half or any(_is_half_register(src) for src in srcs)
        dst = _reg_offset(inst.dst, component)
        write(dst, uops.register_float(regs, inst.name, dst, srcs, source_half, inst.src_abs, inst.src_neg))
      continue
    if inst.name in ('min.f', 'max.f'):
      for component in range(inst.repeat + 1):
        srcs = _repeated_sources(inst, component)
        half_sources = inst.src_half or any(_is_half_register(src) for src in srcs)
        dst = _reg_offset(inst.dst, component)
        write(dst, uops.register_float(regs, inst.name, dst, srcs, half_sources,
                                       inst.src_abs, inst.src_neg, inst.sat))
      continue
    if inst.name in ('min.u', 'max.u', 'min.s', 'max.s'):
      for component in range(inst.repeat + 1):
        srcs = _repeated_sources(inst, component)
        dst = _reg_offset(inst.dst, component)
        mask = 0xffff if dst[0] == 'hr' else 0xffffffff
        source_mask = 0xffff if inst.src_half else 0xffffffff
        write(dst, uops.register_integer(regs, inst.name, dst, srcs, mask, source_mask))
      continue
    if inst.name in ('exp2', 'log2', 'sin', 'cos', 'sqrt', 'sqrt.abs', 'rsq', 'rcp'):
      for component in range(inst.repeat + 1):
        src, = _repeated_sources(inst, component)
        half_source = inst.src_half or _is_half_register(src)
        dst = _reg_offset(inst.dst, component)
        absolute = (True,) if inst.name == 'sqrt.abs' else inst.src_abs
        write(dst, uops.register_float(regs, inst.name, dst, (src,), half_source, absolute, inst.src_neg, inst.sat))
      continue
    if inst.name == 'floor.f':
      for component in range(inst.repeat + 1):
        src, = _repeated_sources(inst, component)
        source_half = inst.src_half or _is_half_register(src)
        dst = _reg_offset(inst.dst, component)
        write(dst, uops.register_float(regs, inst.name, dst, (src,), source_half, (False,), (False,)))
      continue
    if inst.name == 'trunc.f':
      for component in range(inst.repeat + 1):
        src, = _repeated_sources(inst, component)
        source_half = inst.src_half or _is_half_register(src)
        dst = _reg_offset(inst.dst, component)
        write(dst, uops.register_float(regs, inst.name, dst, (src,), source_half, (False,), (False,)))
      continue
    if inst.name in ('mad.f16', 'mad.f32'):
      for component in range(inst.repeat + 1):
        srcs = _repeated_sources(inst, component)
        dst = _reg_offset(inst.dst, component)
        write(dst, uops.register_float(regs, inst.name, dst, srcs, inst.src_half,
                                       (False, False, False), inst.src_neg, inst.sat))
      continue
    if inst.name in ('sel.b16', 'sel.b32'):
      for component in range(inst.repeat + 1):
        srcs = _repeated_sources(inst, component)
        mask = 0xffff if inst.name == 'sel.b16' else 0xffffffff
        dst = _reg_offset(inst.dst, component)
        write(dst, uops.register_integer(regs, inst.name, dst, srcs, mask))
      continue
    if inst.name == 'madsh.m16':
      for component in range(inst.repeat + 1):
        srcs = _repeated_sources(inst, component)
        dst = _reg_offset(inst.dst, component)
        write(dst, uops.register_integer(regs, inst.name, dst, srcs))
      continue
    if inst.name == 'andg':
      mask = 0xffff if inst.dst[0] == 'hr' else 0xffffffff
      for component in range(inst.repeat + 1):
        srcs = _repeated_sources(inst, component)
        dst = _reg_offset(inst.dst, component)
        write(dst, uops.register_integer(regs, inst.name, dst, srcs, mask))
      continue
    if inst.name == 'add.u':
      source_mask = 0xffff if inst.src_half else 0xffffffff
      for component in range(inst.repeat + 1):
        srcs = _repeated_sources(inst, component)
        dst = _reg_offset(inst.dst, component)
        try: values = uops.register_integer(regs, 'add', dst, srcs, source_mask=source_mask)
        except KeyError as exc: raise KeyError(f'IR3 pc {pc - 1}: {inst!r} reads unset {exc.args[0]}') from exc
        write(dst, values)
      continue
    if inst.name == 'cmps.s.eq':
      for component in range(inst.repeat + 1):
        srcs = tuple(_reg_offset(src, component) if repeated and not isinstance(src, int) else src
                     for src, repeated in zip(inst.srcs, inst.repeat_srcs, strict=True))
        dst = _reg_offset(inst.dst, component)
        source_mask = 0xffff if any(_is_half_register(src) for src in srcs) else 0xffffffff
        dst_mask = 0xffff if _is_half_register(dst) else 0xffffffff
        write(dst, uops.register_integer(regs, inst.name, dst, srcs, dst_mask, source_mask))
      continue
    if inst.name in ('cmps.u.lt', 'cmps.u.ge'):
      for component in range(inst.repeat + 1):
        srcs = _repeated_sources(inst, component)
        dst = _reg_offset(inst.dst, component)
        source_mask = 0xffff if any(_is_half_register(src) for src in srcs) else 0xffffffff
        dst_mask = 0xffff if _is_half_register(dst) else 0xffffffff
        write(dst, uops.register_integer(regs, inst.name, dst, srcs, dst_mask, source_mask))
      continue
    if inst.name in ('cmps.f.lt', 'cmps.f.ge', 'cmps.f.ne', 'cmps.f.eq'):
      for component in range(inst.repeat + 1):
        srcs = tuple(_reg_offset(src, component) if repeated and not isinstance(src, float) else src
                     for src, repeated in zip(inst.srcs, inst.repeat_srcs, strict=True))
        source_half = inst.src_half or any(_is_half_register(src) for src in srcs)
        dst = _reg_offset(inst.dst, component)
        write(dst, uops.register_float(regs, inst.name, dst, srcs, source_half, inst.src_abs, inst.src_neg))
      continue
    if inst.name in ('cov.u16f16', 'cov.s16f16', 'cov.u32f16', 'cov.s32f16'):
      for component in range(inst.repeat + 1):
        src, = _repeated_sources(inst, component)
        dst = _reg_offset(inst.dst, component)
        write(dst, uops.register_float(regs, inst.name, dst, (src,), False, (False,), (False,)))
      continue
    if inst.name in ('cov.u16f32', 'cov.s16f32'):
      for component in range(inst.repeat + 1):
        src, = _repeated_sources(inst, component)
        dst = _reg_offset(inst.dst, component)
        write(dst, uops.register_float(regs, inst.name, dst, (src,), False, (False,), (False,)))
      continue
    integer_conversions = {
      'cov.u16s32': 'mask16', 'cov.s16s32': 'sext16', 'cov.u8s16': 'sext8', 'cov.u8s32': 'sext8',
      'cov.u16s16': 'mask16', 'cov.u16u8': 'mask8', 'cov.s16u8': 'mask8',
      'cov.u16u32': 'mask16', 'cov.u32u8': 'mask8', 'cov.u32s16': 'mask16',
      'cov.u32u16': 'mask16', 'cov.s32u8': 'mask8', 'cov.s32s16': 'mask16',
    }
    if inst.name in integer_conversions:
      for component in range(inst.repeat + 1):
        src, = _repeated_sources(inst, component)
        dst = _reg_offset(inst.dst, component)
        dst_mask = 0xffff if _is_half_register(dst) else 0xffffffff
        write(dst, uops.register_integer(regs, integer_conversions[inst.name], dst, (src,), dst_mask))
      continue
    if inst.name == 'cov.u32f32':
      for component in range(inst.repeat + 1):
        src, = _repeated_sources(inst, component)
        dst = _reg_offset(inst.dst, component)
        write(dst, uops.register_float(regs, inst.name, dst, (src,), False, (False,), (False,)))
      continue
    if inst.name in ('cov.f32u16', 'cov.f16u16', 'cov.f32u32', 'cov.f16u32',
                      'cov.f32s32', 'cov.f16s32', 'cov.f32s16', 'cov.f16s16'):
      for component in range(inst.repeat + 1):
        src, = _repeated_sources(inst, component)
        convert = _as_f16 if inst.name in ('cov.f16u16', 'cov.f16u32', 'cov.f16s16', 'cov.f16s32') else _as_f32
        values = [convert(value) for value, enabled in zip(regs[src], enabled_mask(), strict=True) if enabled]
        _validate_float_to_int(values, inst.name)
        dst = _reg_offset(inst.dst, component)
        write(dst, uops.register_float(regs, inst.name, dst, (src,), inst.name in ('cov.f16u16', 'cov.f16u32', 'cov.f16s16', 'cov.f16s32'),
                                       (False,), (False,)))
      continue
    if inst.name == 'cov.f32f16':
      for component in range(inst.repeat + 1):
        src, = _repeated_sources(inst, component)
        dst = _reg_offset(inst.dst, component)
        write(dst, uops.register_float(regs, inst.name, dst, (src,), False, (False,), (False,)))
      continue
    if inst.name == 'cov.s32f32':
      for component in range(inst.repeat + 1):
        src, = _repeated_sources(inst, component)
        dst = _reg_offset(inst.dst, component)
        write(dst, uops.register_float(regs, inst.name, dst, (src,), False, (False,), (False,)))
      continue
    if inst.name == 'cov.f16f32':
      for component in range(inst.repeat + 1):
        src, = _repeated_sources(inst, component)
        dst = _reg_offset(inst.dst, component)
        write(dst, uops.register_float(regs, inst.name, dst, (src,), True, (False,), (False,)))
      continue
    if inst.name in ('mov.u16u16', 'mov.u8u8', 'mov.u32u32'):
      dst_mask = 0xffff if _is_half_register(inst.dst) else 0xffffffff
      write(inst.dst, uops.register_integer(regs, 'mov', inst.dst, inst.srcs, dst_mask))
      continue
    if inst.name in ('ldg.u8', 'ldg.u16', 'ldg.u32', 'stg.u8', 'stg.u16', 'stg.u32',
                      'ldl.u32', 'stl.u8', 'stl.u32', 'ldp.u32', 'stp.u32'):
      memory_access(inst)
      continue
    if inst.name == 'isam.f32x4.1d':
      coordinate_reg, texture_index, sampler_index = inst.srcs
      if not 0 <= texture_index < len(textures): raise ValueError(f'invalid texture {texture_index}')
      if not 0 <= sampler_index < len(samplers): raise ValueError(f'invalid sampler {sampler_index}')
      descriptor = textures[texture_index]
      sampler = samplers[sampler_index]
      if not sampler.unnormalized: raise NotImplementedError('normalized isam coordinates are unsupported')
      if descriptor.swizzle != (0, 1, 2, 3): raise NotImplementedError(f'unsupported texture swizzle {descriptor.swizzle}')
      xs, ys = regs[coordinate_reg], regs[_next_reg(coordinate_reg)]
      if any(enabled and (x >= descriptor.width or y >= descriptor.height)
             for x, y, enabled in zip(xs, ys, enabled_mask(), strict=True)) and \
          sampler.wrap[:2] != (mesa.A6XX_TEX_CLAMP_TO_BORDER, mesa.A6XX_TEX_CLAMP_TO_BORDER):
        raise NotImplementedError(f'unsupported out-of-range texture wrap {sampler.wrap}')
      components = tuple(component for component in range(4) if inst.wrmask & 1 << component)
      for component, values in zip(components, uops.image(regs, 'isam', inst.dst, None, coordinate_reg, descriptor,
                                                           components, enabled_mask()), strict=True):
        write(_reg_offset(inst.dst, component), values)
      continue
    if inst.name in ('stib.f16x4.2d', 'stib.f32x4.2d'):
      value_reg, coordinate_reg, uav_index = inst.srcs
      if not 0 <= uav_index < len(uavs): raise ValueError(f'invalid UAV {uav_index}')
      descriptor = uavs[uav_index]
      source_half = inst.name == 'stib.f16x4.2d'
      xs, ys = regs[coordinate_reg], regs[_next_reg(coordinate_reg)]
      if invalid := next(((x, y) for x, y, enabled in zip(xs, ys, enabled_mask(), strict=True)
                          if enabled and (x >= descriptor.width or y >= descriptor.height)), None):
        raise ValueError(f'UAV coordinate {invalid} is outside the image')
      uops.image(regs, 'stib.f16' if source_half else 'stib.f32', None, value_reg, coordinate_reg,
                 descriptor, (0, 1, 2, 3), enabled_mask())
      continue
    if inst.name == 'bar.g':
      if not all(enabled_mask()): raise NotImplementedError('divergent workgroup barrier is unsupported')
      if stop_at_barrier:
        if predication_mode != 'none' or parked: raise NotImplementedError('divergent workgroup barrier is unsupported')
        execution_state.barrier_pc = pc - 1
        break
      continue
    if inst.name == 'add.f':
      half_sources = inst.src_half or any(_is_half_register(src) for src in inst.srcs)
      for component in range(inst.repeat + 1):
        repeat_srcs = inst.repeat_srcs or (False,) * len(inst.srcs)
        srcs = tuple(_reg_offset(src, component) if repeated else src
                     for src, repeated in zip(inst.srcs, repeat_srcs, strict=True))
        dst = _reg_offset(inst.dst, component)
        write(dst, uops.register_float(regs, inst.name, dst, srcs, half_sources,
                                       inst.src_abs or (False,) * len(srcs), inst.src_neg or (False,) * len(srcs), inst.sat))
      continue
    raise NotImplementedError(f'unsupported IR3 execution {inst.name}')
  if pc >= len(instructions) and execution_state.barrier_pc is None: execution_state.done = True
  execution_state.pc, execution_state.active = pc, active
  execution_state.predication_mask, execution_state.predication_mode = predication_mask, predication_mode
  execution_state.parked, execution_state.executed_instructions = parked, executed_instructions
  if execution_state.done and parked: raise ValueError('IR3 shader ended with unresolved divergent lanes')
  if require_uniform_exit and (predication_mode != 'none' or not all(active)):
    raise NotImplementedError('divergent workgroup barrier is unsupported')
  regs._sync()
  regs.required_mask = lambda: [True] * lane_count
  return regs

def execute_dispatch(code, grid_size, local_size, local_id_register, initial_regs=None, check_range=None, workgroup_id_register=0xfc,
                     merged_regs=False, constant_demotion=False, textures=(), uavs=(), samplers=(),
                     local_memory_size=0, private_memory_size=0):
  workgroup_size = local_size[0] * local_size[1] * local_size[2]
  instructions = decode_ir3(code)
  last_regs: dict[tuple[str, int, int], list[int]] = {}
  for z in range(grid_size[2]):
    for y in range(grid_size[1]):
      for x in range(grid_size[0]):
        workgroup_regs = {} if initial_regs is None else initial_regs.copy()
        if local_id_register != 0xfc: workgroup_regs.update(local_id_regs(local_size, local_id_register))
        if workgroup_id_register != 0xfc:
          workgroup_regs.update(workgroup_id_regs((x, y, z), workgroup_size, workgroup_id_register))
        if any(len(values) != workgroup_size for values in workgroup_regs.values()):
          raise ValueError('initial IR3 register lane count does not match the workgroup')
        local_mem: dict[int, int] = {}
        waves: list[tuple[_IR3ExecutionState, dict[tuple[int, int], int], int]] = []
        for wave_start in range(0, workgroup_size, _A630_WAVE_SIZE):
          wave_end = min(wave_start + _A630_WAVE_SIZE, workgroup_size)
          wave_lane_count = wave_end - wave_start
          wave_values = {reg: values[wave_start:wave_end] for reg, values in workgroup_regs.items()}
          regs = IR3RegisterFile(wave_values, wave_lane_count, merged_regs, constant_demotion, defer_sync=True)
          waves.append((_IR3ExecutionState(regs, 0, [True] * wave_lane_count, [True] * wave_lane_count, 'none', []),
                        {}, wave_lane_count))
        while not all(state.done for state, _, _ in waves):
          barrier_pcs = []
          for state, private_mem, wave_lane_count in waves:
            if state.done: continue
            execute_instructions(instructions, state.regs, wave_lane_count,
                                 check_range=check_range, local_mem=local_mem, private_mem=private_mem,
                                 merged_regs=merged_regs, constant_demotion=constant_demotion,
                                 textures=textures, uavs=uavs, samplers=samplers,
                                 local_memory_size=local_memory_size, private_memory_size=private_memory_size,
                                 execution_state=state, stop_at_barrier=workgroup_size > _A630_WAVE_SIZE)
            if state.barrier_pc is not None: barrier_pcs.append(state.barrier_pc)
          if barrier_pcs:
            if any(state.done for state, _, _ in waves) or len(barrier_pcs) != len(waves) or len(set(barrier_pcs)) != 1:
              raise NotImplementedError('workgroup waves did not reach the same IR3 barrier')
          elif not all(state.done for state, _, _ in waves):
            raise RuntimeError('IR3 wave stopped without reaching a barrier or end')
        last_regs = {}
        for state, _, _ in waves:
          for reg, values in state.regs.regs.items(): last_regs.setdefault(reg, []).extend(values)
  return last_regs

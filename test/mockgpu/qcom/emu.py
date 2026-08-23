import ctypes, math, tempfile
from dataclasses import dataclass
from typing import Any
from tinygrad.runtime.autogen import libc, mesa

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

def _field(fields, name):
  try: return next(value for field, value in fields if field == name)
  except StopIteration as exc:
    raise ValueError(f'missing IR3 field {name}') from exc

def _field_or(fields, name, default):
  return next((value for field, value in fields if field == name), default)

def _is_sat_add(fields, name):
  return name == 'add.f' and _field_or(fields, 'SS', 0) == 1 and _field_or(fields, 'SAT', 0) == 1 and \
    _field_or(fields, 'IMMED', -1) == 2 and [value for field, value in fields if field == 'ABSNEG'] == [0, 1]

def _is_neg_add(fields, name):
  return name == 'add.f' and not _field_or(fields, 'SS', 0) and not _field_or(fields, 'SAT', 0) and \
    [value for field, value in fields if field == 'ABSNEG'] == [0, 1]

def _is_repeated_u16f32(fields, name):
  return name is None and (_field_or(fields, 'SRC_TYPE', -1), _field_or(fields, 'DST_TYPE', -1)) == \
    (mesa.TYPE_U16, mesa.TYPE_F32) and _field_or(fields, 'REPEAT', 0) in (2, 3)

def _is_repeated_mad(fields, name):
  return name == 'mad.f32' and _field_or(fields, 'REPEAT', 0) == 1 and \
    tuple(bool(_field_or(fields, f'SRC{index}_R', 0)) for index in range(1, 4)) == (False, True, True)

def _is_repeated_shl(fields, name):
  return name == 'shl.b' and _field_or(fields, 'REPEAT', 0) == 1 and _field(fields, 'IMMED') == 2 and \
    tuple(bool(value) for field, value in fields if field == 'SRC_R') == (True, False)

def _is_repeated_ashr(fields, name):
  return name == 'ashr.b' and _field_or(fields, 'REPEAT', 0) == 2 and _field(fields, 'IMMED') == 31 and \
    tuple(bool(value) for field, value in fields if field == 'SRC_R') == (True, False)

def _is_sync_cmps_u(fields, name):
  return name == 'cmps.u' and _field_or(fields, 'SS', 0) == 1 and _field(fields, 'COND') == mesa.IR3_COND_LT and \
    not _field_or(fields, 'REPEAT', 0) and bool(_field(fields, 'DST_HALF')) and \
    not any(value for field, value in fields if field in ('SRC_R', 'HALF'))

def _is_sync_repeated_add(fields, name):
  return name == 'add.f' and _field_or(fields, 'SS', 0) == 1 and not _field_or(fields, 'SAT', 0) and \
    _field_or(fields, 'REPEAT', 0) == 3 and \
    tuple(bool(value) for field, value in fields if field == 'SRC_R') == (True, True) and \
    not any(value for field, value in fields if field == 'ABSNEG')

def _reject_unsupported_modifiers(fields, name):
  allowed = {'SS', 'SAT', 'ABSNEG'} if _is_sat_add(fields, name) else {'ABSNEG'} if _is_neg_add(fields, name) else set()
  if name in ('ashr.b', 'nop'): allowed.add('SS')
  if _is_sync_cmps_u(fields, name): allowed.add('SS')
  if _is_sync_repeated_add(fields, name): allowed.add('SS')
  if _is_repeated_mad(fields, name): allowed.update(('SRC2_R', 'SRC3_R'))
  if name == 'stg' and _field_or(fields, 'TYPE', -1) == mesa.TYPE_U16: allowed.add('TYPE_HALF')
  unsupported = {'SS', 'JP', 'SAT', 'UL', 'EI', 'ABSNEG', 'SRC1_R', 'SRC2_R', 'SRC3_R',
                 'SRC1_NEG', 'SRC2_NEG', 'SRC3_NEG', 'TYPE_HALF', 'ROUND', 'EQ'}
  if bad := next((field for field, value in fields if field in unsupported - allowed and value), None):
    raise NotImplementedError(f'unsupported IR3 modifier {bad}')
  if name not in ('add.u', 'add.f', 'cmps.s') and any(field == 'SRC_R' and value for field, value in fields) and \
     not _is_repeated_u16f32(fields, name) and not _is_repeated_mad(fields, name) and not _is_repeated_shl(fields, name) and \
     not _is_repeated_ashr(fields, name):
    raise NotImplementedError('unsupported IR3 modifier SRC_R')
  if name is not None and name not in ('cmps.u', 'cmps.s') and _field_or(fields, 'DST_HALF', 0):
    raise NotImplementedError('unsupported IR3 modifier DST_HALF')
  if name is not None and any(field == 'HALF' and value for field, value in fields):
    raise NotImplementedError('unsupported IR3 modifier HALF')

def _reg(value, half=False):
  constant = bool(value & 0x1000)
  value &= 0xfff
  if not constant and value // 4 in (61, 62): raise NotImplementedError('unsupported IR3 special register')
  kind = ('hc' if constant else 'hr') if half else ('c' if constant else 'r')
  return kind, value // 4, value % 4

def _decode_fields(fields):
  name = next((value for field, value in fields if field == 'NAME'), None)
  if name not in ('nop', 'add.u', 'add.f', 'cmps.s') and _field_or(fields, 'REPEAT', 0) and \
     not _is_repeated_u16f32(fields, name) and not _is_repeated_mad(fields, name) and not _is_repeated_shl(fields, name) and \
     not _is_repeated_ashr(fields, name):
    raise NotImplementedError(f'repeated {name or "conversion"} is unsupported')
  _reject_unsupported_modifiers(fields, name)
  if name is None:
    types = (_field(fields, 'SRC_TYPE'), _field(fields, 'DST_TYPE'))
    if types == (mesa.TYPE_U16, mesa.TYPE_U16):
      if not _field(fields, 'DST_HALF') or not any(field == 'IMMED' for field, _ in fields) or _field(fields, 'SY'):
        raise NotImplementedError('unsupported mov.u16u16 form')
      return IR3Instruction('mov.u16u16', _reg(_field(fields, 'DST'), True),
                            (_field(fields, 'IMMED') & 0xffff,), False, 0)
    if types == (mesa.TYPE_U32, mesa.TYPE_U32):
      if any(field == 'IMMED' for field, _ in fields): src = _field(fields, 'IMMED')
      elif any(field == 'CONST' for field, _ in fields): src = _reg(0x1000 | _field(fields, 'CONST'))
      else: src = _reg(_field(fields, 'SRC'))
      return IR3Instruction('mov.u32u32', _reg(_field(fields, 'DST')), (src,),
                            bool(_field(fields, 'SY')), 0)
    if types == (mesa.TYPE_U16, mesa.TYPE_F32):
      repeat = _field_or(fields, 'REPEAT', 0)
      src_r = bool(_field(fields, 'SRC_R'))
      if (repeat, src_r) not in ((0, False), (2, True), (3, True)) or \
         _field(fields, 'HALF') != 1 or _field(fields, 'ROUND') != 0:
        raise NotImplementedError('unsupported cov.u16f32 form')
      return IR3Instruction('cov.u16f32', _reg(_field(fields, 'DST')),
        (_reg(_field(fields, 'SRC'), True),), bool(_field(fields, 'SY')), 0,
        repeat=repeat, repeat_srcs=(src_r,))
    if types != (mesa.TYPE_U16, mesa.TYPE_S32):
      raise NotImplementedError(f'unsupported IR3 conversion {fields}')
    return IR3Instruction('cov.u16s32', _reg(_field(fields, 'DST')),
      (_reg(_field(fields, 'SRC'), bool(_field(fields, 'HALF'))),), bool(_field(fields, 'SY')), 0, _field_or(fields, 'REPEAT', 0))
  if name == 'nop':
    return IR3Instruction(name, None, (), bool(_field(fields, 'SY')), 0)
  if name == 'end':
    return IR3Instruction(name, None, (), bool(_field(fields, 'SY')), 0)
  if name == 'br':
    if _field(fields, 'INV1') or _field(fields, 'COMP1'):
      raise NotImplementedError('unsupported br predicate')
    offset = ctypes.c_int32(_field(fields, 'IMMED')).value
    return IR3Instruction(name, None, (('p', 0, 0), offset), bool(_field(fields, 'SY')), 0)
  if name == 'jump':
    offset = ctypes.c_int32(_field(fields, 'IMMED')).value
    return IR3Instruction(name, None, (offset,), bool(_field(fields, 'SY')), 0)
  if name in ('predt', 'prede'):
    if any(_field_or(fields, field, 0) for field in ('SY', 'SS', 'EQ', 'JP', 'REPEAT')):
      raise NotImplementedError(f'unsupported {name} form')
    return IR3Instruction(name, None, (), False, 0)
  if name in ('ashr.b', 'shl.b'):
    repeat_srcs = tuple(bool(value) for field, value in fields if field == 'SRC_R')
    return IR3Instruction(name, _reg(_field(fields, 'DST')),
      (_reg(_field(fields, 'SRC1')), _field(fields, 'IMMED')),
      bool(_field(fields, 'SY')), _field_or(fields, 'NOP', 0),
      _field_or(fields, 'REPEAT', 0), repeat_srcs, ss=bool(_field_or(fields, 'SS', 0)))
  if name == 'shrg':
    return IR3Instruction(name, _reg(_field(fields, 'DST')),
      (_field(fields, 'IMMED'), _reg(_field(fields, 'SRC2')), _reg(_field(fields, 'SRC3'))),
      bool(_field(fields, 'SY')), 0, _field_or(fields, 'REPEAT', 0))
  if name == 'mull.u':
    if not any(field == 'IMMED' for field, _ in fields): raise NotImplementedError('register mull.u is unsupported')
    return IR3Instruction(name, _reg(_field(fields, 'DST')), (_reg(_field(fields, 'SRC1')), _field(fields, 'IMMED')),
                          bool(_field(fields, 'SY')), _field_or(fields, 'NOP', 0))
  if name == 'mul.f':
    if any(field == 'IMMED' for field, _ in fields):
      if _field(fields, 'IMMED') != 8: raise NotImplementedError('unsupported mul.f immediate')
      srcs = (_reg(_field(fields, 'SRC1')), math.log2(math.e))
    else: srcs = (_reg(_field(fields, 'SRC1')), _reg(_field(fields, 'SRC2')))
    return IR3Instruction(name, _reg(_field(fields, 'DST')), srcs, bool(_field(fields, 'SY')), _field_or(fields, 'NOP', 0))
  if name == 'max.f':
    if _field(fields, 'IMMED') != 0: raise NotImplementedError('unsupported max.f immediate')
    return IR3Instruction(name, _reg(_field(fields, 'DST')), (0.0, _reg(_field(fields, 'SRC2'))),
                          bool(_field(fields, 'SY')), _field_or(fields, 'NOP', 0))
  if name == 'exp2':
    return IR3Instruction(name, _reg(_field(fields, 'DST')), (_reg(_field(fields, 'SRC')),),
                          bool(_field(fields, 'SY')), 0)
  if name == 'mad.f32':
    repeat = _field_or(fields, 'REPEAT', 0)
    repeat_srcs = tuple(bool(_field_or(fields, f'SRC{index}_R', 0)) for index in range(1, 4))
    return IR3Instruction(name, _reg(_field(fields, 'DST')),
      tuple(_reg(_field(fields, src)) for src in ('SRC1', 'SRC2', 'SRC3')),
      bool(_field(fields, 'SY')), _field_or(fields, 'NOP', 0), repeat, repeat_srcs)
  if name == 'madsh.m16':
    return IR3Instruction(name, _reg(_field(fields, 'DST')),
      tuple(_reg(_field(fields, src)) for src in ('SRC1', 'SRC2', 'SRC3')),
      bool(_field(fields, 'SY')), _field_or(fields, 'NOP', 0))
  if name == 'add.u':
    repeat = _field_or(fields, 'REPEAT', 0)
    immediate = any(field == 'IMMED' for field, _ in fields)
    if repeat and immediate: raise NotImplementedError('repeated add.u immediate is unsupported')
    src2 = _field(fields, 'IMMED') if immediate else _reg(_field(fields, 'SRC2'))
    repeat_srcs = tuple(bool(value) for field, value in fields if field == 'SRC_R')
    if len(repeat_srcs) != 2: raise ValueError('invalid add.u repeat fields')
    return IR3Instruction(name, _reg(_field(fields, 'DST')), (_reg(_field(fields, 'SRC1')), src2),
      bool(_field(fields, 'SY')), 0, repeat, repeat_srcs)
  if name == 'cmps.s' and _field(fields, 'COND') == mesa.IR3_COND_GE:
    if _field(fields, 'DST') != 248 or _field(fields, 'DST_HALF'):
      raise NotImplementedError('unsupported cmps.s.ge destination')
    if _field_or(fields, 'REPEAT', 0) or not any(field == 'IMMED' for field, _ in fields):
      raise NotImplementedError('unsupported cmps.s.ge form')
    return IR3Instruction('cmps.s.ge', ('p', 0, 0),
      (_reg(_field(fields, 'SRC1')), _field(fields, 'IMMED')),
      bool(_field(fields, 'SY')), _field_or(fields, 'NOP', 0))
  if name == 'cmps.s':
    if _field(fields, 'COND') != mesa.IR3_COND_EQ: raise NotImplementedError('unsupported cmps.s condition')
    repeat = _field_or(fields, 'REPEAT', 0)
    immediate = any(field == 'IMMED' for field, _ in fields)
    src2 = _field(fields, 'IMMED') if immediate else _reg(_field(fields, 'SRC2'))
    encoded_dst = _field(fields, 'DST')
    dst = ('p', 0, 0) if encoded_dst == 248 else _reg(encoded_dst, bool(_field(fields, 'DST_HALF')))
    repeat_srcs = tuple(bool(value) for field, value in fields if field == 'SRC_R')
    if len(repeat_srcs) != 2: raise ValueError('invalid cmps.s repeat fields')
    return IR3Instruction('cmps.s.eq', dst, (_reg(_field(fields, 'SRC1')), src2),
      bool(_field(fields, 'SY')), _field_or(fields, 'NOP', 0), repeat, repeat_srcs)
  if name == 'cmps.u':
    if _field(fields, 'COND') != mesa.IR3_COND_LT: raise NotImplementedError('unsupported cmps.u condition')
    return IR3Instruction('cmps.u.lt', _reg(_field(fields, 'DST'), bool(_field(fields, 'DST_HALF'))),
      tuple(_reg(_field(fields, src)) for src in ('SRC1', 'SRC2')),
      bool(_field(fields, 'SY')), 0, _field_or(fields, 'REPEAT', 0), ss=bool(_field_or(fields, 'SS', 0)))
  if name == 'ldg':
    if _field(fields, 'TYPE') != mesa.TYPE_U32: raise NotImplementedError('unsupported ldg type')
    return IR3Instruction('ldg.u32', _reg(_field(fields, 'DST')),
      (_reg(_field(fields, 'SRC1')), _field(fields, 'OFF'), _field(fields, 'SIZE')),
      bool(_field(fields, 'SY')), 0)
  if name == 'stg':
    if _field(fields, 'TYPE') == mesa.TYPE_U16:
      if not _field(fields, 'TYPE_HALF') or _field(fields, 'OFF') != 0 or _field(fields, 'SIZE') != 4:
        raise NotImplementedError('unsupported stg.u16 form')
      return IR3Instruction('stg.u16', None,
        (_reg(_field(fields, 'SRC1')), _reg(_field(fields, 'SRC3'), True), 0, 4),
        bool(_field(fields, 'SY')), 0)
    if _field(fields, 'TYPE') != mesa.TYPE_U32: raise NotImplementedError('unsupported stg type')
    return IR3Instruction('stg.u32', None,
      (_reg(_field(fields, 'SRC1')), _reg(_field(fields, 'SRC3')), _field(fields, 'OFF'), _field(fields, 'SIZE')),
      bool(_field(fields, 'SY')), 0)
  if name == 'stl':
    if _field(fields, 'TYPE') != mesa.TYPE_U32 or _field(fields, 'SIZE') != 4:
      raise NotImplementedError('unsupported stl form')
    return IR3Instruction('stl.u32', None,
      (_reg(_field(fields, 'DST')), _reg(_field(fields, 'SRC')), _field(fields, 'OFF'), _field(fields, 'SIZE')),
      bool(_field(fields, 'SY')), 0)
  if name == 'ldl':
    if _field(fields, 'TYPE') != mesa.TYPE_U32 or _field(fields, 'SIZE') != 4:
      raise NotImplementedError('unsupported ldl form')
    return IR3Instruction('ldl.u32', _reg(_field(fields, 'DST')),
      (_reg(_field(fields, 'SRC')), _field(fields, 'OFF'), _field(fields, 'SIZE')),
      bool(_field(fields, 'SY')), 0)
  if name == 'bar':
    if tuple(_field(fields, field) for field in ('G', 'L', 'R', 'W')) != (1, 0, 0, 0):
      raise NotImplementedError('unsupported bar form')
    return IR3Instruction('bar.g', None, (), bool(_field(fields, 'SY')), 0)
  if name != 'add.f':
    raise NotImplementedError(f'unsupported IR3 instruction {name}')
  repeat_srcs = tuple(bool(value) for field, value in fields if field == 'SRC_R')
  if len(repeat_srcs) != 2: raise ValueError('invalid add.f repeat fields')
  if _is_sat_add(fields, name):
    if _field_or(fields, 'REPEAT', 0) or any(repeat_srcs): raise NotImplementedError('repeated saturated add.f is unsupported')
    return IR3Instruction(name, _reg(_field(fields, 'DST')), (1.0, _reg(_field(fields, 'SRC'))),
                          bool(_field(fields, 'SY')), _field_or(fields, 'NOP', 0), ss=True, sat=True, src_neg=(False, True))
  if _is_neg_add(fields, name):
    if _field_or(fields, 'REPEAT', 0) or any(repeat_srcs): raise NotImplementedError('repeated negated add.f is unsupported')
    srcs = tuple(_reg(value) for field, value in fields if field == 'SRC')
    if len(srcs) != 2: raise ValueError('invalid negated add.f sources')
    return IR3Instruction(name, _reg(_field(fields, 'DST')), srcs, bool(_field(fields, 'SY')),
                          _field_or(fields, 'NOP', 0), src_neg=(False, True))
  return IR3Instruction(name, _reg(_field(fields, 'DST')),
                        tuple(_reg(_field(fields, src)) for src in ('SRC1', 'SRC2')),
                        bool(_field(fields, 'SY')), _field_or(fields, 'NOP', 0), _field_or(fields, 'REPEAT', 0), repeat_srcs,
                        ss=bool(_field_or(fields, 'SS', 0)))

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
    try: raw.append(_decode_fields(fields))
    except Exception as exc: errors.append(exc)

  with tempfile.TemporaryFile('w+') as tf:
    fp = libc.fdopen(tf.fileno(), b'w')
    opts = mesa.struct_isa_decode_options(gpu_id, True, 0, False, field_cb=field,
                                          pre_instr_cb=pre, post_instr_cb=post)
    out = ctypes.cast(fp, ctypes.POINTER(mesa.struct__IO_FILE))
    mesa.ir3_isa_disasm(code, len(code), out, opts)
    libc.fflush(fp)
  if errors: raise errors[0]
  if len(raw) != len(code) // 8: raise ValueError('invalid IR3 instruction encoding')
  return raw

def _as_f32(bits): return ctypes.c_float.from_buffer_copy(ctypes.c_uint32(bits)).value

def _f32_bits(value): return ctypes.c_uint32.from_buffer_copy(ctypes.c_float(value)).value

def local_id_regs(local_size, register):
  x_size, y_size, z_size = local_size
  lanes = [(x, y, z) for z in range(z_size) for y in range(y_size) for x in range(x_size)]
  return {('r', register, component): [lane[component] for lane in lanes] for component in range(3)}

def workgroup_id_regs(workgroup_id, lane_count, register):
  return {('r', register, component): [workgroup_id[component]] * lane_count for component in range(3)}

def _next_reg(reg):
  kind, number, component = reg
  return kind, number + (component == 3), (component + 1) % 4

def _reg_offset(reg, offset):
  kind, number, component = reg
  return kind, number + (component + offset) // 4, (component + offset) % 4

def execute_ir3(code:bytes, regs:dict[tuple[str, int, int], list[int]], lane_count:int, gpu_id:int=630, check_range=None,
                local_mem:dict[int, int]|None=None):
  instructions, pc = decode_ir3(code, gpu_id), 0
  if local_mem is None: local_mem = {}
  active = [True] * lane_count

  def write(dst, values):
    previous = regs.get(dst, [0] * lane_count)
    regs[dst] = [value if enabled else old
                 for value, old, enabled in zip(values, previous, active, strict=True)]

  while pc < len(instructions):
    inst = instructions[pc]
    pc += 1
    if inst.name == 'nop': continue
    if inst.name == 'end': break
    if inst.name == 'cmps.s.ge':
      src, immediate = inst.srcs
      write(inst.dst, [int(ctypes.c_int32(value).value >= immediate) for value in regs[src]])
      continue
    if inst.name == 'br':
      predicate, offset = inst.srcs
      values = regs[predicate]
      if any(values) and not all(values): raise NotImplementedError('divergent IR3 branch is unsupported')
      if all(values): pc += offset - 1
      continue
    if inst.name == 'jump':
      pc += inst.srcs[0] - 1
      continue
    if inst.name == 'predt':
      active = [bool(value) for value in regs[('p', 0, 0)]]
      continue
    if inst.name == 'prede':
      active = [True] * lane_count
      continue
    if inst.name == 'ashr.b':
      src, shift = inst.srcs
      shift &= 31
      for component in range(inst.repeat + 1):
        component_src = _reg_offset(src, component) if inst.repeat_srcs[0] else src
        write(_reg_offset(inst.dst, component), [
          (ctypes.c_int32(value).value >> shift) & 0xffffffff for value in regs[component_src]])
      continue
    if inst.name == 'shl.b':
      src, shift = inst.srcs
      shift &= 31
      for component in range(inst.repeat + 1):
        component_src = _reg_offset(src, component) if inst.repeat_srcs[0] else src
        write(_reg_offset(inst.dst, component), [(value << shift) & 0xffffffff for value in regs[component_src]])
      continue
    if inst.name == 'shrg':
      shift, src2, src3 = inst.srcs
      write(inst.dst, [(((value & 0xffffffff) >> (shift & 31)) | other) & 0xffffffff
                       for value, other in zip(regs[src2], regs[src3], strict=True)])
      continue
    if inst.name == 'mull.u':
      src, multiplier = inst.srcs
      write(inst.dst, [(value * multiplier) & 0xffffffff for value in regs[src]])
      continue
    if inst.name == 'mul.f':
      src, multiplier = inst.srcs
      lhs = [_as_f32(value) for value in regs[src]]
      rhs = [multiplier] * lane_count if isinstance(multiplier, float) else [_as_f32(value) for value in regs[multiplier]]
      write(inst.dst, [_f32_bits(x * y) for x, y in zip(lhs, rhs, strict=True)])
      continue
    if inst.name == 'max.f':
      zero, src = inst.srcs
      write(inst.dst, [_f32_bits(max(zero, _as_f32(value))) for value in regs[src]])
      continue
    if inst.name == 'exp2':
      src = inst.srcs[0]
      write(inst.dst, [_f32_bits(2.0 ** _as_f32(value)) for value in regs[src]])
      continue
    if inst.name == 'mad.f32':
      for component in range(inst.repeat + 1):
        srcs = tuple(_reg_offset(src, component) if repeated else src
                     for src, repeated in zip(inst.srcs, inst.repeat_srcs, strict=True))
        src0, src1, src2 = ([_as_f32(value) for value in regs[src]] for src in srcs)
        write(_reg_offset(inst.dst, component), [_f32_bits(x * y + z) for x, y, z in zip(src0, src1, src2, strict=True)])
      continue
    if inst.name == 'madsh.m16':
      src0, src1, src2 = (regs[src] for src in inst.srcs)
      write(inst.dst, [((((x & 0xffff) * ((y >> 16) & 0xffff)) << 16) + z) & 0xffffffff
                       for x, y, z in zip(src0, src1, src2, strict=True)])
      continue
    if inst.name == 'add.u':
      for component in range(inst.repeat + 1):
        srcs = tuple(_reg_offset(src, component) if repeated and not isinstance(src, int) else
                     src + component if repeated else src
                     for src, repeated in zip(inst.srcs, inst.repeat_srcs, strict=True))
        lhs = regs[srcs[0]]
        rhs = [srcs[1]] * len(lhs) if isinstance(srcs[1], int) else regs[srcs[1]]
        write(_reg_offset(inst.dst, component), [(x + y) & 0xffffffff for x, y in zip(lhs, rhs, strict=True)])
      continue
    if inst.name == 'cmps.s.eq':
      for component in range(inst.repeat + 1):
        srcs = tuple(_reg_offset(src, component) if repeated and not isinstance(src, int) else src
                     for src, repeated in zip(inst.srcs, inst.repeat_srcs, strict=True))
        lhs = regs[srcs[0]]
        rhs = [srcs[1]] * lane_count if isinstance(srcs[1], int) else regs[srcs[1]]
        write(_reg_offset(inst.dst, component), [int(ctypes.c_int32(x).value == ctypes.c_int32(y).value)
                                                 for x, y in zip(lhs, rhs, strict=True)])
      continue
    if inst.name == 'cmps.u.lt':
      lhs, rhs = (regs[src] for src in inst.srcs)
      write(inst.dst, [int((x & 0xffffffff) < (y & 0xffffffff)) for x, y in zip(lhs, rhs, strict=True)])
      continue
    if inst.name == 'cov.u16f32':
      for component in range(inst.repeat + 1):
        src = _reg_offset(inst.srcs[0], component)
        dst = _reg_offset(inst.dst, component)
        write(dst, [_f32_bits(float(value & 0xffff)) for value in regs[src]])
      continue
    if inst.name == 'cov.u16s32':
      write(inst.dst, [value & 0xffff for value in regs[inst.srcs[0]]])
      continue
    if inst.name == 'mov.u16u16':
      write(inst.dst, [inst.srcs[0]] * lane_count)
      continue
    if inst.name == 'mov.u32u32':
      src = inst.srcs[0]
      write(inst.dst, [src] * lane_count if isinstance(src, int) else regs[src].copy())
      continue
    if inst.name == 'ldg.u32':
      address_reg, offset, size = inst.srcs
      if not 1 <= size <= 4: raise NotImplementedError(f'unsupported ldg size {size}')
      addresses = [low | high << 32 for low, high in zip(regs[address_reg], regs[_next_reg(address_reg)], strict=True)]
      if check_range is not None:
        for address, enabled in zip(addresses, active, strict=True):
          if enabled: check_range(address + offset, size * 4)
      for component in range(size):
        dst = _reg_offset(inst.dst, component)
        values = regs.get(dst, [0] * lane_count).copy()
        for lane, (address, enabled) in enumerate(zip(addresses, active, strict=True)):
          if enabled: values[lane] = ctypes.c_uint32.from_address(address + offset + component * 4).value
        write(dst, values)
      continue
    if inst.name == 'stg.u16':
      address_reg, value_reg, offset, size = inst.srcs
      addresses = [low | high << 32 for low, high in zip(regs[address_reg], regs[_next_reg(address_reg)], strict=True)]
      if check_range is not None:
        for address, enabled in zip(addresses, active, strict=True):
          if enabled: check_range(address + offset, size * 2)
      for component in range(size):
        values = regs[_reg_offset(value_reg, component)]
        for address, value, enabled in zip(addresses, values, active, strict=True):
          if enabled: ctypes.c_uint16.from_address(address + offset + component * 2).value = value & 0xffff
      continue
    if inst.name == 'stg.u32':
      address_reg, value_reg, offset, size = inst.srcs
      if not 1 <= size <= 4: raise NotImplementedError(f'unsupported stg size {size}')
      addresses = [low | high << 32 for low, high in zip(regs[address_reg], regs[_next_reg(address_reg)], strict=True)]
      if check_range is not None:
        for address, enabled in zip(addresses, active, strict=True):
          if enabled: check_range(address + offset, size * 4)
      for component in range(size):
        for address, value, enabled in zip(addresses, regs[_reg_offset(value_reg, component)], active, strict=True):
          if enabled: ctypes.c_uint32.from_address(address + offset + component * 4).value = value
      continue
    if inst.name == 'stl.u32':
      address_reg, value_reg, offset, size = inst.srcs
      for component in range(size):
        for address, value, enabled in zip(regs[address_reg], regs[_reg_offset(value_reg, component)], active, strict=True):
          if enabled: local_mem[address + offset + component * 4] = value
      continue
    if inst.name == 'ldl.u32':
      address_reg, offset, size = inst.srcs
      for component in range(size):
        dst = _reg_offset(inst.dst, component)
        values = regs.get(dst, [0] * lane_count).copy()
        for lane, (address, enabled) in enumerate(zip(regs[address_reg], active, strict=True)):
          if enabled: values[lane] = local_mem[address + offset + component * 4]
        write(dst, values)
      continue
    if inst.name == 'bar.g': continue
    if inst.name != 'add.f': raise NotImplementedError(f'unsupported IR3 execution {inst.name}')
    for component in range(inst.repeat + 1):
      repeat_srcs = inst.repeat_srcs or (False,) * len(inst.srcs)
      srcs = tuple(_reg_offset(src, component) if repeated else src
                   for src, repeated in zip(inst.srcs, repeat_srcs, strict=True))
      values = tuple([src] * lane_count if isinstance(src, float) else [_as_f32(value) for value in regs[src]] for src in srcs)
      neg = inst.src_neg or (False,) * len(srcs)
      lhs, rhs = tuple([-value if negate else value for value in source] for source, negate in zip(values, neg, strict=True))
      result = [x + y for x, y in zip(lhs, rhs, strict=True)]
      if inst.sat: result = [min(1.0, max(0.0, value)) for value in result]
      write(_reg_offset(inst.dst, component), [_f32_bits(value) for value in result])

def execute_dispatch(code, grid_size, local_size, local_id_register, initial_regs=None, check_range=None, workgroup_id_register=0xfc):
  lane_count = local_size[0] * local_size[1] * local_size[2]
  last_regs: dict[tuple[str, int, int], list[int]] = {}
  for z in range(grid_size[2]):
    for y in range(grid_size[1]):
      for x in range(grid_size[0]):
        regs = {} if initial_regs is None else initial_regs.copy()
        regs.update(local_id_regs(local_size, local_id_register))
        if workgroup_id_register != 0xfc: regs.update(workgroup_id_regs((x, y, z), lane_count, workgroup_id_register))
        execute_ir3(code, regs, lane_count, check_range=check_range, local_mem={})
        last_regs = regs
  return last_regs

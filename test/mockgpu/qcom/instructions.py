"""Decoded IR3 operations: read operands, compute values, then commit writes."""
import ctypes, functools, math, operator, struct
import numpy as np
from typing import Callable

from tinygrad.runtime.autogen import mesa
from test.mockgpu.qcom import ir3_raw as raw
from test.mockgpu.qcom.ir3 import CONTROL_CATEGORY, IR3Instruction, IR3Register, IR3Source, MemoryOperands, _memory_info

# predt/predf implicitly read p0.x.
_EXECUTION_PREDICATE = IR3Register('p', 0, 0)

_OPERATIONS: dict[str, tuple[bool, Callable | None]] = {
  'add.f': (True, operator.add), 'mul.f': (True, operator.mul),
  'add.u': (False, operator.add), 'sub.u': (False, operator.sub),
  'and.b': (False, operator.and_), 'or.b': (False, operator.or_), 'xor.b': (False, operator.xor),
  'min.u': (False, np.minimum), 'max.u': (False, np.maximum), 'min.s': (False, np.minimum), 'max.s': (False, np.maximum),
  **dict.fromkeys(('cmps.f', 'absneg.f', 'floor.f', 'max.f', 'mad.f32',
                   'exp2', 'hexp2', 'log2', 'hlog2', 'sin', 'sqrt', 'rcp'), (True, None)),
  **dict.fromkeys(('cmps.u', 'cmps.s', 'absneg.s', 'mull.u', 'not.b', 'shl.b', 'shr.b', 'ashr.b',
                   'madsh.m16', 'sel.b16', 'sel.b32', 'shrg'), (False, None)),
}
_COMPARE = {'lt': operator.lt, 'le': operator.le, 'gt': operator.gt, 'ge': operator.ge, 'eq': operator.eq, 'ne': operator.ne}
_OPERATION_CATEGORIES = {name: encoding.category for name, encoding in raw.INSTRUCTIONS.items() if name in _OPERATIONS}
_ALU_CATEGORIES = frozenset(_OPERATION_CATEGORIES.values())
def float_bits(value, half: bool = False):
  if isinstance(value, np.ndarray):
    with np.errstate(over='ignore', invalid='ignore'):
      return value.astype(np.float16 if half else np.float32, copy=False).view(np.uint16 if half else np.uint32)
  try: packed = struct.pack('<e' if half else '<f', float(value))
  except OverflowError: packed = struct.pack('<e' if half else '<f', math.copysign(math.inf, value))
  return int.from_bytes(packed, 'little')

def as_float(bits, half: bool = False):
  if isinstance(bits, np.ndarray):
    return bits.astype(np.uint16 if half else np.uint32, copy=False).view(np.float16 if half else np.float32)
  size = 2 if half else 4
  return struct.unpack('<e' if half else '<f', (bits & ((1 << (size * 8)) - 1)).to_bytes(size, 'little'))[0]

def signed(value, bits: int):
  if isinstance(value, np.ndarray): value = value.astype(np.int64)
  sign = 1 << (bits - 1)
  return (value & (sign - 1)) - (value & sign)

@functools.lru_cache(maxsize=4096)
def constant_bits(value: int, half: bool):
  bits = np.array([value], dtype=np.uint16 if half else np.uint32)
  bits.flags.writeable = False
  return bits

def bind_source(wave, source: IR3Source, half: bool, floating: bool = False, numeric: bool = False):
  key = id(source), half, floating, numeric
  if key in wave._source_readers: return wave._source_readers[key][1]
  value = source.value
  per_lane, demoted = False, False
  if isinstance(value, IR3Register):
    if value.kind not in ('r', 'hr', 'c', 'hc') or (value.kind in ('hr', 'hc')) != half:
      raise ValueError(f'{value} disagrees with the encoded source width')
    if value.kind in ('c', 'hc'):
      bank, index, _ = wave.layout.location(value)
      bits = wave._arrays[bank][index:index + 1]
      if value.kind == 'hc':
        if not wave.layout.constant_demotion: bits = bits.view(np.uint16)[value.component % 2:value.component % 2 + 1]
        else: demoted = True
    else: bits, per_lane = wave.lane_register(value), True
  elif isinstance(value, (float, int)):
    bits = constant_bits((float_bits(value, half) if isinstance(value, float) else value) & (0xffff if half else 0xffffffff), half)
  else: raise TypeError(f'invalid IR3 source {value!r}')
  float_dtype = np.float16 if half else np.float32
  if not demoted and not (floating and (source.absolute or source.negate)):
    view = bits.view(float_dtype) if numeric else bits
    reader = (lambda selection: view[selection]) if per_lane else (lambda selection: view)
  else:
    def reader(selection):
      value = bits[selection] if per_lane else bits
      if demoted: value = value.view(np.float32).astype(np.float16).view(np.uint16) if floating else value.astype(np.uint16)
      if floating:
        sign = 0x8000 if half else 0x80000000
        if source.absolute: value = value & (sign - 1)
        if source.negate: value = value ^ sign
      return value.view(float_dtype) if numeric else value
  wave._source_readers[key] = source, reader
  return reader

def read_source(wave, source: IR3Source, fibers: list[int], half: bool, floating: bool = False):
  selection = wave._fiber_selector if fibers is getattr(wave, '_enabled_fibers', None) else np.asarray(fibers, dtype=np.intp)
  return bind_source(wave, source, half, floating)(selection)

def convert(value, source_type: int, destination_type: int, rounding: int):
  pair = source_type, destination_type
  match pair:
    case (mesa.TYPE_U8, mesa.TYPE_U8) | (mesa.TYPE_U16, mesa.TYPE_U16) | (mesa.TYPE_U32, mesa.TYPE_U32): return value
    case (mesa.TYPE_U8, mesa.TYPE_S16) | (mesa.TYPE_U8, mesa.TYPE_S32): return signed(value & 0xff, 8)
    case (mesa.TYPE_U16, mesa.TYPE_S32): return value
    case (mesa.TYPE_F32, mesa.TYPE_S32):
      number = as_float(value)
      if np.any(np.isnan(number)): raise ValueError('cannot convert float NaN to integer')
      if np.any(np.isinf(number)): raise OverflowError('cannot convert float infinity to integer')
      return np.trunc(number).astype(np.int64)
    case (mesa.TYPE_F16, mesa.TYPE_F32): number = as_float(value, half=True)
    case (mesa.TYPE_F32, mesa.TYPE_F16): number = as_float(value)
    case (mesa.TYPE_S16, mesa.TYPE_F32): number = signed(value, 16)
    case (mesa.TYPE_S32, mesa.TYPE_F32): number = signed(value, 32)
    case (mesa.TYPE_U16, mesa.TYPE_F16) | (mesa.TYPE_U16, mesa.TYPE_F32): number = value
    case _: raise NotImplementedError(f'unsupported Cat1 conversion {pair}')
  half = destination_type == mesa.TYPE_F16
  bits = float_bits(number, half)
  # Correct nearest rounding by one ULP when Cat1 requests rounding toward zero.
  if rounding == mesa.ROUND_ZERO: bits -= (abs(as_float(bits, half)) > abs(number)).astype(bits.dtype)
  return bits

def bind_alu(wave, instruction: IR3Instruction):
  """Resolve immutable instruction details and live register views once, not on every loop iteration."""
  name, sources, dst = instruction.name, instruction.srcs, instruction.dst
  assert dst is not None
  half, destination_half = instruction.effective_src_half, dst.kind == 'hr'
  source_bits = 16 if half else 32
  if instruction.dst_half is not None and instruction.dst_half != destination_half and dst.kind != 'p':
    raise ValueError(f'{name} destination register disagrees with the encoded destination width')
  floating, operation = _OPERATIONS[name]
  readers = tuple(bind_source(wave, source, half, floating, numeric=floating) for source in sources)
  if floating:
    if dst.kind == 'p' and name != 'cmps.f': raise NotImplementedError(f'{name} does not support a predicate destination')
  elif name != 'absneg.s' and instruction.has_source_value_modifier:
    raise NotImplementedError(f'{name} value modifiers are not implemented')
  if instruction.sat and name != 'mad.f32': raise NotImplementedError(f'{name} saturation is not implemented')

  comparison = name.startswith('cmps.')
  if comparison:
    if instruction.condition not in _COMPARE: raise ValueError(f'{name} requires a valid comparison condition')
    operation = _COMPARE[instruction.condition]
  if name in ('min.s', 'max.s', 'cmps.s'):
    assert operation is not None
    unsigned_operation = operation
    def operation(left, right): return unsigned_operation(signed(left, source_bits), signed(right, source_bits))
  if dst.kind == 'p' and not comparison and name not in ('and.b', 'or.b', 'xor.b'):
    raise NotImplementedError(f'{name} does not support a predicate destination')
  match name:
    case _ if operation is not None: pass
    case 'absneg.f':
      def operation(value): return value
    case 'floor.f': operation = np.floor
    case 'max.f':
      def operation(left, right):
        return np.where((left == 0) & (right == 0), as_float(float_bits(left, half) & float_bits(right, half), half), np.fmax(left, right))
    case 'mull.u':
      if dst.kind != 'r': raise NotImplementedError('mull.u requires a full-register destination')
      def operation(left, right): return (left.astype(np.uint32, copy=False) & 0xffff) * (right.astype(np.uint32, copy=False) & 0xffff)
    case 'not.b' | 'shl.b' | 'shr.b' | 'ashr.b':
      if dst.kind != 'r' or not isinstance(sources[0].value, IR3Register) or sources[0].value.kind != 'r':
        raise NotImplementedError(f'{name} requires a full-register source and destination')
      if name == 'not.b': operation = operator.invert
      elif name == 'ashr.b':
        def operation(value, amount): return signed(value, 32) >> (amount & 31)
      elif name == 'shl.b':
        def operation(value, amount): return value << (amount & 31)
      else:
        def operation(value, amount): return value >> (amount & 31)
    case 'absneg.s':
      def operation(value):
        result, mask = value.astype(np.int64), (1 << source_bits) - 1
        if sources[0].absolute: result = abs(signed(result, source_bits)) & mask
        if sources[0].negate: result = -result & mask
        return signed(result, 16) if half and not destination_half else result
    case 'mad.f32':
      if half: raise ValueError('mad.f32 requires full-precision sources')
      # NumPy materializes the source-width product before addition; no fused multiply-add.
      if instruction.sat:
        def operation(left, right, add): return np.clip(left * right + add, 0.0, 1.0)
      else:
        def operation(left, right, add): return left * right + add
    case 'madsh.m16':
      def operation(left, right, add):
        return (((left.astype(np.uint32, copy=False) & 0xffff) * ((right.astype(np.uint32, copy=False) >> 16) & 0xffff)) << 16) + add
    case 'sel.b16' | 'sel.b32':
      def operation(left, condition, right): return np.where(condition != 0, left, right)
    case 'shrg':
      bits = 16 if destination_half else 32
      def operation(amount, value, fill): return ((value.astype(np.uint32, copy=False) & ((1 << bits) - 1)) >> (amount & (bits - 1))) | fill
    case name if name in raw.CATEGORIES[4]:
      if name in ('exp2', 'hexp2'): operation = np.exp2
      elif name in ('log2', 'hlog2'): operation = np.log2
      elif name == 'rcp':
        def operation(value): return 1.0 / value
      elif name == 'sqrt': operation = np.sqrt
      else: operation = np.sin
    case _: raise NotImplementedError(f'unsupported IR3 operation {name}')
  if half and name in ('add.f', 'mul.f'):
    arithmetic: Callable = operation
    def operation(left, right):
      # Use f32 array arithmetic, then round at the encoded f16 source precision before destination conversion.
      return arithmetic(left.astype(np.float32), right.astype(np.float32)).astype(np.float16)
  destination = wave.lane_register(dst)
  if floating and not comparison: destination = destination.view(np.float16 if destination_half else np.float32)
  predicate = dst.kind == 'p'
  def execute(selection):
    result = operation(*(reader(selection) for reader in readers))
    # Each operation rounds at source precision; assigning converts to the destination width.
    destination[selection] = result != 0 if predicate else result
  return execute

def validate_memory_operands(wave, instruction: IR3Instruction) -> tuple[MemoryOperands, str, bool, list[IR3Register]]:
  operands = instruction.memory
  if instruction.srcs: raise ValueError(f'{instruction.name} requires the memory field')
  if not isinstance(operands, MemoryOperands): raise ValueError(f'{instruction.name} requires memory operands')
  space, load, element_bytes = _memory_info(instruction.name)
  if operands.address.kind != 'r' or not isinstance(operands.offset, int):
    raise ValueError('memory requires a full address register and integer offset')
  if not 1 <= operands.components <= 4 or operands.element_bytes != element_bytes: raise ValueError('invalid memory access width')
  if load and operands.value is not None or not load and instruction.dst is not None: raise ValueError('invalid memory destination')
  register = instruction.dst if load else operands.value
  kind = 'hr' if element_bytes < 4 else 'r'
  if register is None or register.kind != kind: raise ValueError(f'{instruction.name} requires an {kind} value register')
  registers = [register.offset(component) for component in range(operands.components)]
  for register in registers: wave.layout.location(register)
  return operands, space, load, registers

def resolve_memory_addresses(wave, instruction: IR3Instruction, operands: MemoryOperands, space: str,
                             fibers: list[int], local_memory) -> tuple[np.ndarray, tuple[int, int] | None]:
  size = operands.components * operands.element_bytes
  accesses = []
  if space == 'private' and wave.private_memory is None: raise RuntimeError('private memory is not connected')
  if space == 'private' and fibers and wave.check_range is not None and (wave.memory_ranges is None or not wave._private_range_checked):
    wave.check_range(wave.private_memory.base, wave.private_memory.per_sp)
    wave._private_range_checked = wave.memory_ranges is not None
  addresses = wave.read_lanes(operands.address, fibers)
  if space == 'private':
    selection = wave._fiber_selector if fibers is getattr(wave, '_enabled_fibers', None) else np.asarray(fibers, dtype=np.intp)
    offsets = wave.private_memory.validate_offset(addresses.astype(np.int64) + operands.offset, size, wave.private_offsets[selection])
    base = wave.private_memory.base
    return np.asarray(base + offsets, dtype=np.uint64), (base, base + wave.private_memory.per_sp)
  high = wave.read_lanes(operands.address.offset(1), fibers) if space == 'global' and fibers else None
  # A pinned, owned span permits one bounds check and indexed array access for the entire instruction.
  if space == 'global' and fibers and wave.memory_ranges is not None:
    assert high is not None
    absolute = addresses.astype(np.uint64) | (high.astype(np.uint64) << 32)
    valid = absolute >= -operands.offset if operands.offset < 0 else absolute <= (1 << 64) - 1 - operands.offset
    absolute += np.uint64(operands.offset & ((1 << 64) - 1))
    low, end = int(absolute.min()), int(absolute.max()) + size
    if low > 0 and end <= 1 << 64 and np.all(valid):
      regions = (wave._memory_region,) if wave._memory_region is not None else ()
      for region in (*regions, *wave.memory_ranges):
        if region[0] <= low and end <= region[1]:
          wave._memory_region = region
          return absolute, region
  if space == 'local' and local_memory is not None:
    offsets = addresses.astype(np.int64) + operands.offset
    base = local_memory._buf
    return wave.local_addresses(offsets, size, fibers, local_memory), (base, base + local_memory.nbytes)
  for lane, fiber in enumerate(fibers):
    address = int(addresses[lane])
    if space == 'global':
      assert high is not None
      address |= int(high[lane]) << 32
      address += operands.offset
      try:
        if address <= 0 or address + size > 1 << 64: raise ValueError('address exceeds host memory range')
        if wave.check_range is not None: wave.check_range(address, size)
      except ValueError as error:
        raise ValueError(f'{instruction.name}: invalid global memory access at PC {wave.pc}, fiber {fiber}: '
                         f'{address:#x}, offset={operands.offset:#x}') from error
    elif space == 'local':
      raise ValueError(f'{instruction.name} access is outside local memory')
    else: raise NotImplementedError(f'unsupported memory space {space}')
    accesses.append(address)
  return np.asarray(accesses, dtype=np.uint64), None

def memory_access(wave, instruction: IR3Instruction, fibers: list[int], local_memory) -> None:
  operands, space, load, registers = validate_memory_operands(wave, instruction)
  accesses, region = resolve_memory_addresses(wave, instruction, operands, space, fibers, local_memory)
  width = operands.element_bytes
  if region is not None:
    if region not in wave._memory_arrays:
      wave._memory_arrays[region] = np.ctypeslib.as_array((ctypes.c_uint8 * (region[1] - region[0])).from_address(region[0]))
    memory = wave._memory_arrays[region]
    offsets = (accesses - region[0]).astype(np.intp)
    unit = 1 if np.any(offsets & (width - 1)) else width
    memory = memory[:len(memory) // unit * unit].view(np.dtype(f'<u{unit}'))
    indices = (offsets // unit)[:, None] + np.arange(operands.components * width // unit)
    if load:
      values = memory[indices].view(np.dtype(f'<u{width}')).reshape(len(fibers), operands.components)
      for component, target in enumerate(registers): wave.write_lanes(target, fibers, values[:, component])
      return
    values = np.stack([wave.read_lanes(source, fibers) for source in registers], axis=1).astype(np.dtype(f'<u{width}'))
    data = values.view(np.dtype(f'<u{unit}')).reshape(len(fibers), operands.components * width // unit)
    ordered = offsets if len(offsets) < 2 or np.all(offsets[1:] >= offsets[:-1]) else np.sort(offsets)
    if len(ordered) < 2 or np.all(ordered[1:] >= ordered[:-1] + operands.components * width): memory[indices] = data
    else:
      # Last enabled lane wins each byte, including partially overlapping stores.
      _, last = np.unique(indices.ravel()[::-1], return_index=True)
      memory[indices.ravel()[::-1][last]] = data.ravel()[::-1][last]
    return
  # Snapshot every source before any destination changes, including global/private aliases.
  if load:
    register_writes = [(target, np.array([int.from_bytes(ctypes.string_at(int(address) + component * width, width), 'little')
                                         for address in accesses], dtype=np.int64)) for component, target in enumerate(registers)]
    for target, values in register_writes: wave.write_lanes(target, fibers, values)
  else:
    mask = (1 << (8 * width)) - 1
    sources = [wave.read_lanes(source, fibers) & mask for source in registers]
    memory_writes = [(int(address) + component * width, int(values[lane]).to_bytes(width, 'little'))
                     for lane, address in enumerate(accesses) for component, values in enumerate(sources)]
    for pointer, payload in memory_writes: ctypes.memmove(pointer, payload, width)

def execute_instruction(wave, instruction: IR3Instruction, local_memory=None, *, instruction_count: int | None = None) -> int:
  with np.errstate(all='ignore'):
    return _execute_instruction(wave, instruction, local_memory, instruction_count=instruction_count)

def _execute_instruction(wave, instruction: IR3Instruction, local_memory=None, *, instruction_count: int | None = None) -> int:
  next_pc = wave.pc + 1
  if instruction.category == CONTROL_CATEGORY or instruction.name == 'bar.g':
    match instruction.name:
      case 'jump' | 'br' | 'brao':
        if not instruction.srcs: raise ValueError('branch requires predicates and an immediate offset')
        *predicates, offset = instruction.srcs
        branch = raw.INSTRUCTIONS[instruction.name].branch
        if branch is None or len(predicates) != len(branch[0]) or not isinstance(offset.value, int):
          raise ValueError('branch requires predicates and an immediate offset')
        if instruction_count is None: raise ValueError('branch requires the instruction stream length')
        target = wave.target(offset.value, instruction_count)
        if instruction.name == 'jump': return wave.jump(target)
        condition = 0
        for source in predicates: condition |= wave.predicate_mask(source.value, source.negate)
        return wave.branch(target, condition)
      case 'end':
        return wave.finish()
      case 'nop': pass
      case 'predt' | 'predf':
        wave.predicate_bits = wave.predicate_mask(_EXECUTION_PREDICATE, negate=instruction.name == 'predf')
      case 'prede': wave.end_predicate()
      case 'bar.g':
        if not wave.at_barrier(): raise NotImplementedError('divergent workgroup barrier is not implemented')
      case _: raise NotImplementedError(f'unsupported IR3 instruction {instruction.name}')
    return next_pc
  if instruction.memory is not None and instruction.category != 6: raise ValueError('memory operands outside Cat6')
  if instruction.category in _ALU_CATEGORIES and _OPERATION_CATEGORIES.get(instruction.name) != instruction.category:
    raise NotImplementedError(f'unsupported IR3 operation {instruction.name}')
  for current in instruction.repeated:
    if id(current) not in wave._validated_registers:
      for register in current.registers:
        if register.kind in ('r', 'hr', 'p'): wave.lane_register(register)
        else: wave.layout.location(register)
      wave._validated_registers[id(current)] = current
    fibers = wave.enabled_fibers()
    if current.category == 6:
      memory_access(wave, current, fibers, local_memory)
      continue
    if current.category == 1:
      source_type, destination_type = current.src_type, current.dst_type
      assert source_type is not None and destination_type is not None
      count = current.source_count
      if len(current.dsts) != count or len(current.srcs) != count:
        raise NotImplementedError(f'{current.name} requires {count} destinations and sources')
      if current.rounding not in (mesa.ROUND_ZERO, mesa.ROUND_EVEN) or current.rounding == mesa.ROUND_EVEN and (
        source_type, destination_type) not in ((mesa.TYPE_F32, mesa.TYPE_F16), (mesa.TYPE_U16, mesa.TYPE_F16)):
        raise NotImplementedError(f'{current.name} rounding mode {current.rounding} is not implemented')
      if current.sat or current.ul or current.has_source_value_modifier: raise NotImplementedError(f'{current.name} modifiers are not implemented')
      half = source_type in (mesa.TYPE_U8, mesa.TYPE_U16, mesa.TYPE_S16, mesa.TYPE_F16)
      writes = [(dst, convert(read_source(wave, source, fibers, half, source_type in (mesa.TYPE_F16, mesa.TYPE_F32)),
                             source_type, destination_type, current.rounding))
                for dst, source in zip(current.dsts, current.srcs, strict=True)] if fibers else []
    elif current.category in _ALU_CATEGORIES:
      count = current.source_count
      if current.dst is None or len(current.srcs) != count: raise ValueError(f'{current.name} requires one destination and {count} source operands')
      if fibers:
        if id(current) not in wave._alu_runners: wave._alu_runners[id(current)] = bind_alu(wave, current)
        wave._alu_runners[id(current)](wave._fiber_selector)
      continue
    else: raise NotImplementedError(f'unsupported IR3 category {current.category}')
    if len(writes) > 1: writes = [(dst, values.copy()) for dst, values in writes]
    for dst, values in writes: wave.write_lanes(dst, fibers, values)
  return next_pc

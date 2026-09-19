"""Decoded IR3 operations: read operands, compute values, then commit writes."""
import ctypes, functools, math, operator, struct
import numpy as np
from typing import Callable, TYPE_CHECKING

from tinygrad.runtime.autogen import mesa
from test.mockgpu.qcom import ir3_raw as raw, ir3_constants as constants
from test.mockgpu.qcom.ir3 import CONTROL_CATEGORY, IR3Instruction, IR3Register, IR3Source, _memory_info

if TYPE_CHECKING:
  from tinygrad.device import Buffer
  from test.mockgpu.qcom.emu import ExecutionState, WaveControl

InstructionRunner = Callable[['Buffer | None', int, int | None], int]
InstructionBinder = Callable[['ExecutionState'], InstructionRunner]
ControlOperation = Callable[['WaveControl', int | None, int], int]

# predt/predf implicitly read p0.x.
_EXECUTION_PREDICATE = IR3Register('p', 0, 0)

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

def bind_source(wave, source: IR3Source, half: bool, *, floating: bool = False):
  """Bind storage once; return a reader of raw bits after source-width conversion and modifiers."""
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
  if not demoted and not (floating and (source.absolute or source.negate)):
    return (lambda selection: bits[selection]) if per_lane else (lambda selection: bits)

  def reader(selection):
    value = bits[selection] if per_lane else bits
    if demoted:
      if floating: value = value.view(np.float32).astype(np.float16).view(np.uint16)
      else: value = value.astype(np.uint16)
    if floating:
      sign = 0x8000 if half else 0x80000000
      if source.absolute: value = value & (sign - 1)
      if source.negate: value = value ^ sign
    return value
  return reader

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

def prepare_alu(instruction: IR3Instruction):
  """Select numerical behavior without capturing any wave's storage."""
  name, sources, dst = instruction.bitset, instruction.srcs, instruction.dst
  count = instruction.source_count
  if dst is None or len(sources) != count: raise ValueError(f'{name} requires one destination and {count} source operands')
  assert dst is not None
  half, destination_half = instruction.effective_src_half, dst.kind == 'hr'
  source_bits = 16 if half else 32
  if 'DST_HALF' in instruction.fields and instruction.fields['DST_HALF'] != destination_half and dst.kind != 'p':
    raise ValueError(f'{name} destination register disagrees with the encoded destination width')
  floating, comparison = False, False
  operation: Callable
  match name:
    case 'add.f' | 'mul.f':
      floating = True
      arithmetic = operator.add if name == 'add.f' else operator.mul
      def operation(left, right):
        # Calculate in f32, then round at source precision before destination conversion.
        if half: return arithmetic(left.astype(np.float32), right.astype(np.float32)).astype(np.float16)
        return arithmetic(left, right)
    case 'add.u': operation = operator.add
    case 'sub.u': operation = operator.sub
    case 'and.b': operation = operator.and_
    case 'or.b': operation = operator.or_
    case 'xor.b': operation = operator.xor
    case 'min.u': operation = np.minimum
    case 'max.u': operation = np.maximum
    case 'min.s' | 'max.s':
      extrema = np.minimum if name == 'min.s' else np.maximum
      def operation(left, right): return extrema(signed(left, source_bits), signed(right, source_bits))
    case 'cmps.f' | 'cmps.u' | 'cmps.s':
      floating, comparison = name == 'cmps.f', True
      match constants.ENUMS['#cond'].get(instruction.fields['COND']) if 'COND' in instruction.fields else None:
        case 'lt': compare = operator.lt
        case 'le': compare = operator.le
        case 'gt': compare = operator.gt
        case 'ge': compare = operator.ge
        case 'eq': compare = operator.eq
        case 'ne': compare = operator.ne
        case _: raise ValueError(f'{name} requires a valid comparison condition')
      def operation(left, right):
        if name == 'cmps.s': return compare(signed(left, source_bits), signed(right, source_bits))
        return compare(left, right)
    case 'absneg.f':
      floating = True
      def operation(value): return value
    case 'floor.f': floating, operation = True, np.floor
    case 'max.f':
      floating = True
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
      floating = True
      if half: raise ValueError('mad.f32 requires full-precision sources')
      # NumPy materializes the source-width product before addition; no fused multiply-add.
      if instruction.fields.get('SAT', False):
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
    case 'exp2' | 'hexp2': floating, operation = True, np.exp2
    case 'log2' | 'hlog2': floating, operation = True, np.log2
    case 'sqrt': floating, operation = True, np.sqrt
    case 'sin': floating, operation = True, np.sin
    case 'rcp':
      floating = True
      def operation(value): return 1.0 / value
    case _: raise NotImplementedError(f'unsupported IR3 operation {name}')
  if not floating and name != 'absneg.s' and instruction.has_source_value_modifier:
    raise NotImplementedError(f'{name} value modifiers are not implemented')
  if instruction.fields.get('SAT', False) and name != 'mad.f32': raise NotImplementedError(f'{name} saturation is not implemented')
  if dst.kind == 'p' and not comparison and name not in ('and.b', 'or.b', 'xor.b'):
    raise NotImplementedError(f'{name} does not support a predicate destination')
  return functools.partial(bind_alu, instruction, floating, comparison, operation)

def bind_alu(instruction: IR3Instruction, floating: bool, comparison: bool, operation: Callable, wave):
  dst = instruction.dst
  assert dst is not None
  readers = tuple(bind_source(wave, source, instruction.effective_src_half, floating=floating) for source in instruction.srcs)
  source_dtype = np.float16 if instruction.effective_src_half else np.float32
  destination = wave.lane_register(dst)
  if floating and not comparison: destination = destination.view(np.float16 if dst.kind == 'hr' else np.float32)
  predicate = dst.kind == 'p'
  def execute(local_memory, pc, instruction_count):
    fibers, selection = wave.active_lanes()
    if not len(fibers): return pc + 1
    values = tuple(reader(selection) for reader in readers)
    if floating: values = tuple(value.view(source_dtype) for value in values)
    result = operation(*values)
    # Each operation rounds at source precision; assigning converts to the destination width.
    destination[selection] = result != 0 if predicate else result
    return pc + 1
  return execute

def resolve_memory_addresses(wave, instruction: IR3Instruction, space: str, fibers: np.ndarray, selection: slice | np.ndarray,
                             local_memory, address_registers: tuple[np.ndarray, ...], size: int, pc: int
                             ) -> tuple[np.ndarray, tuple[int, int] | None]:
  offset = instruction.fields['OFF']
  if space == 'private' and wave.private_memory is None: raise RuntimeError('private memory is not connected')
  if space == 'private' and len(fibers) and wave.check_range is not None and (wave.memory_ranges is None or not wave._private_range_checked):
    wave.check_range(wave.private_memory.base, wave.private_memory.per_sp)
    wave._private_range_checked = wave.memory_ranges is not None
  addresses = address_registers[0][selection]
  if space == 'private':
    offsets = wave.private_memory.validate_offset(addresses.astype(np.int64) + offset, size, wave.private_offsets[selection])
    base = wave.private_memory.base
    return np.asarray(base + offsets, dtype=np.uint64), (base, base + wave.private_memory.per_sp)
  if space == 'local':
    if not len(fibers): return np.empty(0, dtype=np.uint64), None
    if local_memory is None: raise ValueError(f'{instruction.name} access is outside local memory')
    offsets = addresses.astype(np.int64) + offset
    base = local_memory._buf
    return wave.local_addresses(offsets, size, fibers, local_memory), (base, base + local_memory.nbytes)
  if space != 'global': raise NotImplementedError(f'unsupported memory space {space}')
  if not len(fibers): return np.empty(0, dtype=np.uint64), None
  high = address_registers[1][selection]
  base_addresses = addresses.astype(np.uint64) | (high.astype(np.uint64) << 32)
  valid = base_addresses >= -offset if offset < 0 else base_addresses <= (1 << 64) - 1 - offset
  absolute = base_addresses + np.uint64(offset & ((1 << 64) - 1))
  # A pinned, owned span permits one bounds check and indexed array access for the entire instruction.
  if wave.memory_ranges is not None:
    low, end = int(absolute.min()), int(absolute.max()) + size
    if low > 0 and end <= 1 << 64 and np.all(valid):
      regions = (wave._memory_region,) if wave._memory_region is not None else ()
      for region in (*regions, *wave.memory_ranges):
        if region[0] <= low and end <= region[1]:
          wave._memory_region = region
          return absolute, region
  # Python integers retain the invalid address for diagnostics instead of wrapping at 64 bits.
  for base, fiber in zip(base_addresses, fibers):
    address = int(base) + offset
    try:
      if address <= 0 or address + size > 1 << 64: raise ValueError('address exceeds host memory range')
      if wave.check_range is not None: wave.check_range(address, size)
    except ValueError as error:
      raise ValueError(f'{instruction.name}: invalid global memory access at PC {pc}, fiber {fiber}: '
                       f'{address:#x}, offset={offset:#x}') from error
  return absolute, None

def index_memory(wave, accesses: np.ndarray, region: tuple[int, int] | None, width: int, formats):
  """Map validated addresses into a pinned array, or leave them for direct byte access."""
  if region is None: return None
  if region not in wave._memory_arrays:
    wave._memory_arrays[region] = np.ctypeslib.as_array((ctypes.c_uint8 * (region[1] - region[0])).from_address(region[0]))
  memory = wave._memory_arrays[region]
  offsets = (accesses - region[0]).astype(np.intp)
  unit = 1 if np.any(offsets & (width - 1)) else width
  dtype, within_access = formats[unit]
  memory = memory[:len(memory) // unit * unit].view(dtype)
  return memory, (offsets // unit)[:, None] + within_access

def load_memory(accesses: np.ndarray, components: int, dtype: np.dtype, indexed) -> np.ndarray:
  """Snapshot all addressed values before the caller changes any registers."""
  if indexed is not None:
    memory, indices = indexed
    return memory[indices].view(dtype).reshape(len(accesses), components)
  data = b''.join(ctypes.string_at(int(address), components * dtype.itemsize) for address in accesses)
  return np.frombuffer(data, dtype=dtype).reshape(len(accesses), components)

def store_memory(accesses: np.ndarray, values: np.ndarray, indexed) -> None:
  """Write a source snapshot; overlapping stores keep the last enabled lane's bytes."""
  size = values.shape[1] * values.dtype.itemsize
  if indexed is None:
    for address, row in zip(accesses, values): ctypes.memmove(int(address), row.tobytes(), size)
    return
  memory, indices = indexed
  data = values.view(memory.dtype).reshape(indices.shape)
  ordered = accesses if len(accesses) < 2 or np.all(accesses[1:] >= accesses[:-1]) else np.sort(accesses)
  if len(ordered) < 2 or np.all(ordered[1:] >= ordered[:-1] + size): memory[indices] = data
  else:
    _, last = np.unique(indices.ravel()[::-1], return_index=True)
    memory[indices.ravel()[::-1][last]] = data.ravel()[::-1][last]

def bind_memory(instruction: IR3Instruction, wave):
  if instruction.description.memory is None: raise NotImplementedError(f'unsupported IR3 operation {instruction.bitset}')
  if not all(name in instruction.fields for name in ('TYPE', 'OFF', 'SIZE')): raise ValueError('missing memory instruction fields')
  space, load, width = _memory_info(instruction.bitset, instruction.fields['TYPE'])
  offset, components = instruction.fields['OFF'], instruction.fields['SIZE']
  if instruction.bitset == 'stg' and not instruction.fields.get('DST_OFF', True):
    raise NotImplementedError('stg requires an immediate destination offset')
  if len(instruction.srcs) != (1 if load else 2) or len(instruction.dsts) != int(load): raise ValueError('invalid memory operands')
  if any(source.repeat or source.absolute or source.negate or source.last for source in instruction.srcs):
    raise ValueError('memory source modifiers are not supported')
  pointer = instruction.srcs[0].value
  if not isinstance(pointer, IR3Register) or pointer.kind != 'r' or type(offset) is not int:
    raise ValueError('memory requires a full address register and integer offset')
  if type(components) is not int or not 1 <= components <= 4: raise ValueError('invalid memory access width')
  value = instruction.dst if load else instruction.srcs[1].value
  kind = 'hr' if width < 4 else 'r'
  if not isinstance(value, IR3Register) or value.kind != kind: raise ValueError(f'{instruction.name} requires an {kind} value register')
  registers = [value.offset(component) for component in range(components)]
  views = tuple(wave.lane_register(register) for register in registers)
  address = tuple(wave.lane_register(pointer.offset(i)) for i in range(2 if space == 'global' else 1))
  size, dtype = components * width, np.dtype(f'<u{width}')
  formats = {unit: (np.dtype(f'<u{unit}'), np.arange(size // unit)) for unit in {1, width}}
  def execute(local_memory, pc, instruction_count):
    fibers, selection = wave.active_lanes()
    accesses, region = resolve_memory_addresses(wave, instruction, space, fibers, selection, local_memory, address, size, pc)
    indexed = index_memory(wave, accesses, region, width, formats)
    if load:
      values = load_memory(accesses, components, dtype, indexed)
      for component, target in enumerate(views): target[selection] = values[:, component]
    else:
      values = np.stack([source[selection] for source in views], axis=1).astype(dtype)
      store_memory(accesses, values, indexed)
    return pc + 1
  return execute

def bind_move(instruction: IR3Instruction, wave):
  if instruction.description.move is None: raise NotImplementedError(f'unsupported IR3 operation {instruction.bitset}')
  source_type, destination_type = instruction.fields['SRC_TYPE'], instruction.fields['DST_TYPE']
  rounding = instruction.fields.get('ROUND', mesa.ROUND_ZERO)
  count = instruction.source_count
  if len(instruction.dsts) != count or len(instruction.srcs) != count:
    raise NotImplementedError(f'{instruction.name} requires {count} destinations and sources')
  if rounding not in (mesa.ROUND_ZERO, mesa.ROUND_EVEN) or rounding == mesa.ROUND_EVEN and (
    source_type, destination_type) not in ((mesa.TYPE_F32, mesa.TYPE_F16), (mesa.TYPE_U16, mesa.TYPE_F16)):
    raise NotImplementedError(f'{instruction.name} rounding mode {rounding} is not implemented')
  if instruction.fields.get('DM', False) or instruction.fields.get('UL', False) or instruction.has_source_value_modifier:
    raise NotImplementedError(f'{instruction.name} modifiers are not implemented')
  half = source_type in (mesa.TYPE_U8, mesa.TYPE_U16, mesa.TYPE_S16, mesa.TYPE_F16)
  readers = tuple(bind_source(wave, source, half, floating=source_type in (mesa.TYPE_F16, mesa.TYPE_F32)) for source in instruction.srcs)
  destinations = tuple(wave.lane_register(dst) for dst in instruction.dsts)
  def execute(local_memory, pc, instruction_count):
    fibers, selection = wave.active_lanes()
    if len(fibers):
      values = [convert(reader(selection), source_type, destination_type, rounding) for reader in readers]
      if len(values) > 1: values = [value.copy() for value in values]
      for dst, target, value in zip(instruction.dsts, destinations, values):
        target[selection] = value != 0 if dst.kind == 'p' else value
    return pc + 1
  return execute

def control_condition(instruction: IR3Instruction, registers) -> int:
  if instruction.bitset in ('predt', 'predf'):
    return registers.predicate_mask(_EXECUTION_PREDICATE, negate=instruction.bitset == 'predf')
  condition = 0
  if instruction.bitset in ('br', 'brao'):
    for source in instruction.srcs[:-1]: condition |= registers.predicate_mask(source.value, source.negate)
  return condition

def prepare_control(instruction: IR3Instruction) -> ControlOperation:
  if not instruction.operands_decoded: raise NotImplementedError(f'unsupported IR3 operation {instruction.bitset}: operands not decoded')
  description = raw.INSTRUCTIONS.get(instruction.bitset)
  if description is None or description.category != instruction.category:
    raise NotImplementedError(f'unsupported IR3 operation {instruction.bitset}')
  if instruction.fields.get('EQ', False): raise NotImplementedError(f'{instruction.bitset} EQ is not implemented')
  if instruction.bitset in ('jump', 'br', 'brao', 'predt', 'predf', 'prede') and instruction.repeat:
    raise NotImplementedError(f'{instruction.bitset} repeat is not implemented')
  match instruction.bitset:
    case 'jump' | 'br' | 'brao':
      if not instruction.srcs: raise ValueError('branch requires predicates and an immediate offset')
      *predicates, offset = instruction.srcs
      branch = raw.INSTRUCTIONS[instruction.bitset].branch
      if branch is None or len(predicates) != len(branch[0]) or not isinstance(offset.value, int):
        raise ValueError('branch requires predicates and an immediate offset')
      is_jump = instruction.bitset == 'jump'
      def execute(wave, instruction_count, condition):
        if instruction_count is None: raise ValueError('branch requires the instruction stream length')
        target = wave.target(offset.value, instruction_count)
        if is_jump: return wave.jump(target)
        return wave.branch(target, condition)
    case 'end':
      def execute(wave, instruction_count, condition): return wave.finish()
    case 'nop':
      def execute(wave, instruction_count, condition): return wave.pc + 1
    case 'predt' | 'predf':
      def execute(wave, instruction_count, condition):
        wave.predicate_bits = condition
        return wave.pc + 1
    case 'prede':
      def execute(wave, instruction_count, condition):
        wave.end_predicate()
        return wave.pc + 1
    case 'bar':
      if tuple(instruction.fields.get(flag, False) for flag in ('G', 'L', 'R', 'W')) != (True, False, False, False):
        raise NotImplementedError('only bar.g is implemented')
      def execute(wave, instruction_count, condition):
        if not wave.at_barrier(): raise NotImplementedError('divergent workgroup barrier is not implemented')
        return wave.pc + 1
    case _: raise NotImplementedError(f'unsupported IR3 instruction {instruction.bitset}')
  return execute

def bind_control(instruction: IR3Instruction, operation, wave):
  def execute(local_memory, pc, instruction_count):
    return operation(wave, instruction_count, control_condition(instruction, wave))
  return execute

def prepare_instruction(instruction: IR3Instruction, *, expand_repeat: bool = True) -> InstructionBinder:
  """Prepare a data instruction: return a reusable binder, not a control operation or a live runner."""
  if not instruction.operands_decoded: raise NotImplementedError(f'unsupported IR3 operation {instruction.bitset}: operands not decoded')
  if instruction.category in (CONTROL_CATEGORY, 7): raise ValueError('control instructions use prepare_control')
  if expand_repeat and instruction.repeat:
    repeated = instruction.repeated
    binders: list[InstructionBinder | None] = [None] * len(repeated)
    def bind_repeated(wave):
      runners: list[InstructionRunner | None] = [None] * len(repeated)
      def execute(local_memory, pc, instruction_count):
        for index, current in enumerate(repeated):
          if (runner := runners[index]) is None:
            if (binder := binders[index]) is None:
              binders[index] = binder = prepare_instruction(current, expand_repeat=False)
            runners[index] = runner = binder(wave)
          runner(local_memory, pc, instruction_count)
        return pc + 1
      return execute
    return bind_repeated
  description = raw.INSTRUCTIONS.get(instruction.bitset)
  if description is None or description.category != instruction.category:
    raise NotImplementedError(f'unsupported IR3 operation {instruction.bitset}')
  if instruction.category == 1: binder = functools.partial(bind_move, instruction)
  elif instruction.category == 6: binder = functools.partial(bind_memory, instruction)
  elif instruction.category in (2, 3, 4): binder = prepare_alu(instruction)
  else: raise NotImplementedError(f'unsupported IR3 operation {instruction.bitset}')
  def bind(wave):
    for register in instruction.registers:
      if register.kind in ('r', 'hr', 'p'): wave.lane_register(register)
      else: wave.layout.location(register)
    return binder(wave)
  return bind

def execute_instruction(wave, instruction: IR3Instruction, local_memory=None, *, instruction_count: int | None = None) -> int:
  with np.errstate(all='ignore'):
    key = id(instruction)
    if key not in wave._instruction_bindings:
      if instruction.category in (CONTROL_CATEGORY, 7): runner = bind_control(instruction, prepare_control(instruction), wave)
      else: runner = prepare_instruction(instruction)(wave)
      wave._instruction_bindings[key] = instruction, runner
    return wave._instruction_bindings[key][1](local_memory, getattr(wave, 'pc', 0), instruction_count)

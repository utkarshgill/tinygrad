"""IR3 data instructions: prepare register reads, computation and writes."""
import ctypes, functools, math, struct
from dataclasses import replace
from typing import Callable, TYPE_CHECKING

from tinygrad.runtime.autogen import mesa
from tinygrad import dtypes
from tinygrad.device import Device
from tinygrad.helpers import Context
from tinygrad.uop.ops import UOp, Ops, KernelInfo, AddrSpace
from tinygrad.codegen import to_program
from tinygrad.engine.realize import get_runtime
from test.mockgpu.qcom import ir3_constants as constants, a6xx_constants as a6xx
from test.mockgpu.qcom.ir3 import CONTROL_CATEGORY, IR3Instruction, IR3Register, IR3Source, _memory_info

if TYPE_CHECKING:
  from test.mockgpu.qcom.emu import WorkgroupBatch, RegisterLayout

InstructionRunner = Callable[['WorkgroupBatch'], None]

def prepare_instruction(instruction: IR3Instruction, layout: 'RegisterLayout', repeat: int) -> InstructionRunner:
  """Prepare one data-instruction repeat; the program owns sequencing and PCs."""
  if not instruction.operands_decoded: raise NotImplementedError(f'unsupported IR3 operation {instruction.bitset}: operands not decoded')
  if instruction.category in (CONTROL_CATEGORY, 7): raise ValueError('control instructions use execute_control')
  for register in instruction.registers: layout.location(register)
  if instruction.category == 1: prepare = prepare_move
  elif instruction.bitset == 'stib.b':
    coordinates, values = (source.value for source in instruction.srcs)
    assert isinstance(coordinates, IR3Register) and isinstance(values, IR3Register)
    return functools.partial(execute_image_store, coordinates, values, instruction.fields['UAV'])
  elif instruction.bitset == 'isam':
    coordinates, destination = instruction.srcs[0].value, instruction.dst
    assert isinstance(coordinates, IR3Register) and destination is not None
    if coordinates.kind != 'r' or destination.kind != 'r': raise NotImplementedError('isam requires full general registers')
    return functools.partial(execute_image_load, coordinates, destination, instruction.fields['TEX'], instruction.fields['SAMP'])
  elif instruction.category == 6: prepare = prepare_memory
  elif instruction.category in (2, 3, 4): prepare = prepare_alu
  else: raise NotImplementedError(f'unsupported IR3 operation {instruction.bitset}')
  return prepare(instruction, layout, repeat)

def prepare_alu(instruction: IR3Instruction, layout: 'RegisterLayout', repeat: int = 0) -> InstructionRunner:
  """Build numerical behavior for a register layout, without capturing live storage."""
  name, sources, dst = instruction.bitset, instruction.srcs, instruction.dst
  count = instruction.source_count
  if dst is None or len(sources) != count: raise ValueError(f'{name} requires one destination and {count} source operands')
  assert dst is not None
  half, destination_half = instruction.effective_src_half, dst.kind == 'hr'
  source_bits = 16 if half else 32
  if 'DST_HALF' in instruction.fields and instruction.fields['DST_HALF'] != destination_half and dst.kind != 'p':
    raise ValueError(f'{name} destination register disagrees with the encoded destination width')
  saturate = instruction.fields.get('SAT', False)
  if instruction.fields.get('EI', False) and name != 'add.u': raise NotImplementedError(f'{name} EI is not implemented')
  context = _Ctx(layout, repeat)
  lane = UOp.range(context.count, 0)
  match name:
    case 'cmps.f' | 'cmps.u' | 'cmps.s':
      if saturate: raise NotImplementedError(f'{name} saturation is not implemented')
      if name != 'cmps.f' and instruction.has_source_value_modifier:
        raise NotImplementedError(f'{name} value modifiers are not implemented')
      left, right = (context.source(source, half, lane, floating=name == 'cmps.f') for source in sources)
      if name == 'cmps.f': left, right = (as_float(flush_denorm(value, half), half).cast(dtypes.float32) for value in (left, right))
      elif name == 'cmps.s': left, right = signed(left, source_bits), signed(right, source_bits)
      match constants.ENUMS['#cond'].get(instruction.fields['COND']) if 'COND' in instruction.fields else None:
        case 'lt': result = left < right
        case 'le': result = (left < right) | left.eq(right)
        case 'gt': result = left > right
        case 'ge': result = (right < left) | left.eq(right)
        case 'eq': result = left.eq(right)
        case 'ne': result = left.ne(right)
        case _: raise ValueError(f'{name} requires a valid comparison condition')
    case ('add.f' | 'mul.f' | 'absneg.f' | 'floor.f' | 'min.f' | 'max.f' | 'mad.f16' | 'mad.f32' |
          'exp2' | 'hexp2' | 'log2' | 'hlog2' | 'sqrt' | 'sin' | 'rcp'):
      # Mesa is_sat_compatible: A6xx saturation works on Cat2/Cat3, not Cat4.
      if saturate and instruction.category not in (2, 3): raise NotImplementedError(f'{name} saturation is not implemented')
      if dst.kind == 'p': raise NotImplementedError(f'{name} does not support a predicate destination')
      if name in ('mad.f16', 'mad.f32') and half != (name == 'mad.f16'): raise ValueError(f'{name} source precision disagrees with the opcode')
      values = [context.source(source, half, lane, floating=True) for source in sources]
      values = [as_float(flush_denorm(value, half), half).cast(dtypes.float32) for value in values]
      match name, values:
        case 'add.f', [left, right]: result = left + right
        case 'mul.f', [left, right]: result = left * right
        case 'absneg.f', [value]: result = value
        case 'floor.f', [value]:
          truncated = value.alu(Ops.TRUNC)
          result = truncated - (value < truncated).cast(value.dtype)
        case 'min.f' | 'max.f', [left, right]:
          both_zero = left.ne(0).logical_not() & right.ne(0).logical_not()
          select_left = left < right if name == 'min.f' else left > right
          extremum = left.ne(left).where(right, right.ne(right).where(left, select_left.where(left, right)))
          left_bits, right_bits = left.bitcast(dtypes.uint32), right.bitcast(dtypes.uint32)
          # Opposite zero signs: min selects -0, max selects +0.
          zero_bits = left_bits | right_bits if name == 'min.f' else left_bits & right_bits
          result = both_zero.where(zero_bits.bitcast(dtypes.float32), extremum)
        case 'mad.f16' | 'mad.f32', [left, right, add]:
          # A6xx MAD rounds its product at source precision; volatile scratch preserves rounding before the add.
          scratch = CPU_BUFFERS['values']
          scratch = scratch.replace(arg=replace(scratch.arg, volatile=True))
          write_product = scratch.index(lane * 4).store(flush_denorm(float_bits(left * right, half), half).cast(dtypes.uint32))
          product = as_float(scratch.after(write_product).index(lane * 4).load(), half).cast(dtypes.float32)
          result = product + add
        case 'exp2' | 'hexp2', [value]: result = value.alu(Ops.EXP2)
        case 'log2' | 'hlog2', [value]: result = value.alu(Ops.LOG2)
        case 'sqrt', [value]: result = value.alu(Ops.SQRT)
        case 'sin', [value]: result = value.alu(Ops.SIN)
        case 'rcp', [value]: result = value.alu(Ops.RECIPROCAL)
        case _: raise ValueError(f'invalid {name} source operands')
      if saturate:
        # NIR fsat: fmin(fmax(result, +0), 1), including NaN -> +0 and -0 -> +0.
        result = (result > 0.0).where((result < 1.0).where(result, 1.0), 0.0)
      # Round at source precision before converting to the destination width.
      if half and not destination_half: result = as_float(flush_denorm(context.round_half(result).bitcast(dtypes.uint16), True), True)
      # A full-to-half ALU destination uses the same conversion policy as cov.
      if destination_half and not half: result = convert(float_bits(result), mesa.TYPE_F32, mesa.TYPE_F16, mesa.ROUND_ZERO)
      else: result = flush_denorm(float_bits(result, destination_half), destination_half)
    case ('add.u' | 'sub.u' | 'and.b' | 'or.b' | 'xor.b' | 'min.u' | 'max.u' | 'min.s' | 'max.s' | 'mull.u' |
          'not.b' | 'shl.b' | 'shr.b' | 'ashr.b' | 'absneg.s' | 'madsh.m16' | 'sel.b16' | 'sel.b32' | 'shrg'):
      if saturate: raise NotImplementedError(f'{name} saturation is not implemented')
      if name != 'absneg.s' and instruction.has_source_value_modifier:
        raise NotImplementedError(f'{name} value modifiers are not implemented')
      if dst.kind == 'p' and name not in ('and.b', 'or.b', 'xor.b'):
        raise NotImplementedError(f'{name} does not support a predicate destination')
      if name == 'mull.u' and dst.kind != 'r': raise NotImplementedError('mull.u requires a full-register destination')
      if name in ('not.b', 'shl.b', 'shr.b', 'ashr.b') and (
        dst.kind != 'r' or not isinstance(sources[0].value, IR3Register) or sources[0].value.kind != 'r'):
        raise NotImplementedError(f'{name} requires a full-register source and destination')
      values = [context.source(source, half, lane) for source in sources]
      match name, values:
        case 'add.u', [left, right]:
          # Mesa lowers nir_op_uhadd to add.u with EI: halve the sum without losing its carry.
          result = (left & right) + ((left ^ right) >> 1) if instruction.fields.get('EI', False) else left + right
        case 'sub.u', [left, right]: result = left - right
        case 'and.b', [left, right]: result = left & right
        case 'or.b', [left, right]: result = left | right
        case 'xor.b', [left, right]: result = left ^ right
        case 'min.u', [left, right]: result = left.minimum(right)
        case 'max.u', [left, right]: result = left.maximum(right)
        case 'min.s' | 'max.s', [left, right]:
          left, right = signed(left, source_bits), signed(right, source_bits)
          result = left.minimum(right) if name == 'min.s' else left.maximum(right)
        case 'mull.u', [left, right]: result = (left & 0xffff) * (right & 0xffff)
        case 'not.b', [value]: result = ~value
        case 'shl.b', [value, amount]: result = value << (amount & 31)
        case 'shr.b', [value, amount]: result = value >> (amount & 31)
        case 'ashr.b', [value, amount]: result = signed(value, 32) >> (amount & 31)
        case 'absneg.s', [value]:
          result, mask = value, (1 << source_bits) - 1
          if sources[0].absolute: result = (signed(result, source_bits) < 0).where(-result, result) & mask
          if sources[0].negate: result = (result.const_like(0) - result) & mask
          if half and not destination_half: result = signed(result, 16)
        case 'madsh.m16', [left, right, add]: result = (((left & 0xffff) * ((right >> 16) & 0xffff)) << 16) + add
        case 'sel.b16' | 'sel.b32', [left, condition, right]: result = condition.ne(0).where(left, right)
        case 'shrg', [amount, value, fill]:
          bits = 16 if destination_half else 32
          result = ((value & ((1 << bits) - 1)) >> (amount & (bits - 1))) | fill
        case _: raise ValueError(f'invalid {name} source operands')
      if half and name not in ('min.s', 'max.s', 'absneg.s', 'mull.u'):
        result = result.cast(dtypes.uint16).cast(dtypes.uint32)
    case _: raise NotImplementedError(f'unsupported IR3 operation {name}')
  return context.compile(instruction.bitset, context.stores(instruction.dsts, [result], lane).end(lane))

def prepare_move(instruction: IR3Instruction, layout: 'RegisterLayout', repeat: int = 0) -> InstructionRunner:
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
  context = _Ctx(layout, repeat)
  lane = UOp.range(context.count, 0)
  sources = [context.source(source, half, lane, floating=source_type in (mesa.TYPE_F16, mesa.TYPE_F32)) for source in instruction.srcs]
  if (source_type, destination_type) == (mesa.TYPE_F32, mesa.TYPE_S32):
    # Reject non-finite conversion before any destination changes or undefined native float-to-int cast.
    snapshot = CPU_BUFFERS['values']
    stores = UOp.group(*(snapshot.index(lane * 4 + i).store(source) for i, source in enumerate(sources)))
    prepare = context.compile(instruction.bitset + '_sources', stores.end(lane))
    sources = [snapshot.index(lane * 4 + i).load() for i in range(count)]
  values = [convert(source, source_type, destination_type, rounding) for source in sources]
  write_lane = lane
  if count > 1:
    # Finish every source read before writing possibly aliased destinations (swz/gat/sct).
    snapshot = CPU_BUFFERS['values']
    reads = UOp.group(*(snapshot.index(lane * 4 + i).store(value.cast(dtypes.uint32)) for i, value in enumerate(values))).end(lane)
    write_lane = UOp.range(context.count, 1)
    values = [snapshot.after(reads).index(write_lane * 4 + i).load() for i in range(count)]
  body = context.stores(instruction.dsts, values, write_lane, shared_move=count == 1 and instruction.bitset.startswith('mov-'))
  runner = context.compile(instruction.bitset, body.end(write_lane))
  if (source_type, destination_type) != (mesa.TYPE_F32, mesa.TYPE_S32): return runner
  def execute(batch):
    prepare(batch)
    values, first_active = batch.scratch['values'], batch.scratch['first_active']
    for i in range(count):
      shared = instruction.dsts[i].offset(repeat).is_shared
      if shared: batch.update_first_active()
      active = [values[lane * 4 + i] & 0x7fffffff for lane in batch.active_lanes()
                if not shared or (first_active[lane // 8] >> (lane % 8)) & 1]
      if any(value > 0x7f800000 for value in active): raise ValueError('cannot convert float NaN to integer')
      if 0x7f800000 in active: raise OverflowError('cannot convert float infinity to integer')
    runner(batch)
  return execute

def prepare_memory(instruction: IR3Instruction, layout: 'RegisterLayout', repeat: int = 0) -> InstructionRunner:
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
  context = _Ctx(layout, repeat)
  lane = UOp.range(context.count, 0)
  addresses, values = CPU_BUFFERS['addresses'], CPU_BUFFERS['values']
  base = context.source(instruction.srcs[0], False, lane).cast(dtypes.uint64)
  if space == 'global': base = base | (context.source(IR3Source(pointer.offset(1)), False, lane).cast(dtypes.uint64) << 32)
  preparation = [addresses.index(lane).store(base)]
  if not load:
    preparation += [values.index(lane * 4 + i).store(context.source(IR3Source(register), width < 4, lane))
                    for i, register in enumerate(registers)]
  prepare = context.compile(instruction.bitset + '_addresses', UOp.group(*preparation).end(lane))

  memory = CPU_BUFFERS['vmem']
  address = addresses.index(lane).load()
  # execute validates the Python-integer sum before this native uint64 addition runs.
  if space == 'global' and offset: address = address + UOp.const(offset & ((1 << 64) - 1), dtypes.uint64)
  stores = []
  for component in range(components):
    if load:
      word = UOp.const(0, dtypes.uint32)
      for byte in range(width):
        index = (address + component * width + byte).valid(context.active(lane))
        word = word | (memory.index(index).load().cast(dtypes.uint32) << (byte * 8))
      stores.append(values.index(lane * 4 + component).store(word))
    else:
      word = values.index(lane * 4 + component).load()
      for byte in range(width):
        stores.append(memory.index((address + component * width + byte).valid(context.active(lane))).store((word >> (byte * 8)).cast(dtypes.uint8)))
  if load:
    # Snapshot all memory reads before changing registers, including memory that aliases the register bank.
    snapshot = UOp.group(*stores).end(lane)
    write_lane = UOp.range(context.count, 1)
    results = [values.after(snapshot).index(write_lane * 4 + i).load() for i in range(components)]
    body = context.stores(registers, results, write_lane).end(write_lane)
  else: body = UOp.group(*stores).end(lane)
  commit = context.compile(instruction.bitset, body)
  def execute(batch):
    fibers = batch.active_lanes()
    prepare(batch)
    addresses = batch.scratch['addresses']
    if space == 'global': validate_global_addresses(batch, fibers, addresses, components * width, offset)
    else:
      accesses = resolve_local_private_addresses(batch, space, fibers, addresses, components * width, offset)
      for fiber, address in zip(fibers, accesses): addresses[fiber] = address
    commit(batch)
  return execute

def execute_image_store(coordinates: IR3Register, values: IR3Register, binding: int, batch: 'WorkgroupBatch') -> None:
  fibers = batch.active_lanes()
  if not len(fibers): return
  base, width, height, pitch = image_layout(batch, binding)
  stores = []
  for fiber in fibers:
    x, y = (batch.read_register(coordinates.offset(component), fiber) for component in range(2))
    if x >= width or y >= height: continue
    address = base + y * pitch + x * 16
    batch.check_range(address, 16)
    value = struct.pack('<4I', *(batch.read_register(values.offset(component), fiber) for component in range(4)))
    stores.append((address, value))
  for address, value in stores: ctypes.memmove(address, value, len(value))


def execute_image_load(coordinates: IR3Register, destination: IR3Register, binding: int, sampler: int, batch: 'WorkgroupBatch') -> None:
  fibers = batch.active_lanes()
  if not len(fibers): return
  validate_image_sampler(batch, sampler)
  base, width, height, pitch = image_layout(batch, binding, texture=True)
  for component in range(4): batch.layout.location(destination.offset(component))
  reads = []
  for fiber in fibers:
    x, y = (batch.read_register(coordinates.offset(component), fiber) for component in range(2))
    if x >= width or y >= height: raise NotImplementedError('image border-color reads are not supported')
    address = base + y * pitch + x * 16
    batch.check_range(address, 16)
    reads.append((fiber, struct.unpack('<4I', ctypes.string_at(address, 16))))
  for fiber, values in reads:
    for component, value in enumerate(values): batch.write_register(destination.offset(component), fiber, value)


def image_layout(batch: 'WorkgroupBatch', binding: int, texture: bool = False) -> tuple[int, int, int, int]:
  """Return pixel address, width, height and row pitch in bytes."""
  base, count = (batch.dispatch.texture_descriptor_base, batch.dispatch.texture_descriptor_count) if texture else \
                (batch.dispatch.image_descriptor_base, batch.dispatch.image_descriptor_count)
  if not 0 <= binding < count: raise ValueError(f'unbound image {binding}')
  descriptor = struct.Struct(f'<{a6xx.FDL6_TEX_CONST_DWORDS}I')
  address = base + binding * descriptor.size
  if batch.check_range is None: raise ValueError('image descriptor lookup requires mapped memory')
  batch.check_range(address, descriptor.size)
  words = descriptor.unpack(ctypes.string_at(address, descriptor.size))
  if words[3] & (mesa.A6XX_TEX_CONST_3_TILE_ALL | mesa.A6XX_TEX_CONST_3_FLAG):
    raise NotImplementedError('tiled or compressed image descriptors are not supported')
  expected_word0 = mesa.FMT6_32_32_32_32_FLOAT << mesa.A6XX_TEX_CONST_0_FMT__SHIFT
  if texture:
    expected_word0 |= 0x8  # ops_qcom._tex sets this flag; Mesa's descriptor XML leaves bit 3 unnamed.
    expected_word0 |= sum(channel << getattr(mesa, f'A6XX_TEX_CONST_0_SWIZ_{axis}__SHIFT') for channel, axis in enumerate('XYZW'))
  if words[0] != expected_word0 or \
      words[2] >> mesa.A6XX_TEX_CONST_2_TYPE__SHIFT != mesa.A6XX_TEX_2D:
    raise NotImplementedError('unsupported image descriptor: expected linear RGBA32 float 2D')
  return (words[4] | words[5] << 32, words[1] & mesa.A6XX_TEX_CONST_1_WIDTH__MASK,
          (words[1] & mesa.A6XX_TEX_CONST_1_HEIGHT__MASK) >> mesa.A6XX_TEX_CONST_1_HEIGHT__SHIFT,
          (words[2] & mesa.A6XX_TEX_CONST_2_PITCH__MASK) >> mesa.A6XX_TEX_CONST_2_PITCH__SHIFT)


def validate_image_sampler(batch: 'WorkgroupBatch', binding: int) -> None:
  if batch.dispatch.isam_mode != mesa.ISAMMODE_GL: raise NotImplementedError('image sampling requires GL mode')
  if not 0 <= binding < batch.dispatch.sampler_descriptor_count: raise ValueError(f'unbound sampler {binding}')
  descriptor = struct.Struct(f'<{a6xx.A6XX_TEX_SAMP_DWORDS}I')
  address = batch.dispatch.sampler_descriptor_base + binding * descriptor.size
  if batch.check_range is None: raise ValueError('sampler lookup requires mapped memory')
  batch.check_range(address, descriptor.size)
  clamp = mesa.A6XX_TEX_CLAMP_TO_BORDER
  expected = (sum(clamp << getattr(mesa, f'A6XX_TEX_SAMP_0_WRAP_{axis}__SHIFT') for axis in 'STR'),
              mesa.A6XX_TEX_SAMP_1_UNNORM_COORDS | mesa.A6XX_TEX_SAMP_1_CUBEMAPSEAMLESSFILTOFF, 0, 0)
  if descriptor.unpack(ctypes.string_at(address, descriptor.size)) != expected: raise NotImplementedError('unsupported image sampler')


def resolve_local_private_addresses(batch, space: str, fibers, addresses, size: int, offset: int):
  if space == 'private':
    private = batch.private_memory
    if private is None: raise RuntimeError('private memory is not connected')
    if len(fibers) and batch.check_range is not None: batch.check_range(private.base, private.per_sp)
    return [private.base + private.validate_offset(addresses[fiber] + offset, size, batch.private_offsets[fiber])
            for fiber in fibers]
  if space == 'local':
    return [batch.local_address(addresses[fiber] + offset, size, fiber) for fiber in fibers]
  raise NotImplementedError(f'unsupported memory space {space}')

def validate_global_addresses(batch, fibers, addresses, size: int, offset: int) -> None:
  """Check every active address before native code adds OFF and dereferences it."""
  if not len(fibers): return
  if isinstance(fibers, range) and fibers == range(batch.fiber_count):
    raw = addresses[:batch.fiber_count]
  else:
    raw = [addresses[fiber] for fiber in fibers]
  low, end = min(raw) + offset, max(raw) + offset + size
  if low > 0 and end <= 1 << 64:
    if batch.check_range is None: return
    try: batch.check_range(low, end - low)
    except ValueError: pass  # Separate valid allocations may not cover the entire span.
    else: return
  for fiber in fibers:
    address = addresses[fiber] + offset
    try:
      if address <= 0 or address + size > 1 << 64: raise ValueError('address exceeds host memory range')
      if batch.check_range is not None: batch.check_range(address, size)
    except ValueError as error:
      raise ValueError(f'invalid global memory access at fiber {fiber}: {address:#x}, offset={offset:#x}') from error

def float_bits(value, half: bool = False):
  if isinstance(value, UOp): return value.cast(dtypes.half if half else dtypes.float32).bitcast(dtypes.uint16 if half else dtypes.uint32)
  try: packed = struct.pack('<e' if half else '<f', float(value))
  except OverflowError: packed = struct.pack('<e' if half else '<f', math.copysign(math.inf, value))
  return int.from_bytes(packed, 'little')

def as_float(bits: UOp, half: bool = False) -> UOp:
  return bits.cast(dtypes.uint16 if half else dtypes.uint32).bitcast(dtypes.half if half else dtypes.float32)

def flush_denorm(bits: UOp, half: bool = False) -> UOp:
  exponent, sign = (0x7c00, 0x8000) if half else (0x7f800000, 0x80000000)
  return (bits & exponent).ne(0).where(bits, bits & sign)

def signed(value: UOp, bits: int) -> UOp:
  unsigned, integer = {8: (dtypes.uint8, dtypes.int8), 16: (dtypes.uint16, dtypes.int16), 32: (dtypes.uint32, dtypes.int32)}[bits]
  return value.cast(unsigned).bitcast(integer).cast(dtypes.int32)

def convert(value, source_type: int, destination_type: int, rounding: int):
  pair = source_type, destination_type
  match pair:
    case (mesa.TYPE_U8, mesa.TYPE_U8) | (mesa.TYPE_U16, mesa.TYPE_U16) | (mesa.TYPE_U32, mesa.TYPE_U32): return value
    case (mesa.TYPE_U8, mesa.TYPE_S16) | (mesa.TYPE_U8, mesa.TYPE_S32): return signed(value & 0xff, 8)
    case (mesa.TYPE_U16, mesa.TYPE_S32): return value
    case (mesa.TYPE_F32, mesa.TYPE_S32):
      number = as_float(value)
      return ((number >= -(2**63)) & (number < 2**63)).where(number, 0.0).cast(dtypes.int64).cast(dtypes.uint32)
    case (mesa.TYPE_F16, mesa.TYPE_F32): number = as_float(value, half=True)
    case (mesa.TYPE_F32, mesa.TYPE_F16): number = as_float(value)
    case (mesa.TYPE_S16, mesa.TYPE_F32): number = signed(value, 16)
    case (mesa.TYPE_S32, mesa.TYPE_F32): number = signed(value, 32)
    case (mesa.TYPE_U16, mesa.TYPE_F16) | (mesa.TYPE_U16, mesa.TYPE_F32): number = value
    case _: raise NotImplementedError(f'unsupported Cat1 conversion {pair}')
  half = destination_type == mesa.TYPE_F16
  bits = float_bits(number, half)
  # Correct nearest rounding by one ULP when Cat1 requests rounding toward zero.
  if rounding == mesa.ROUND_ZERO:
    bits = bits - (as_float(bits, half).cast(dtypes.float64).abs() > number.cast(dtypes.float64).abs()).cast(bits.dtype)
  return flush_denorm(bits, half) if half else bits

# One argument order for compilation; execution binds these buffers by name.
CPU_BUFFERS = {name: UOp.param(slot, dtype, size) for slot, (name, dtype, size) in enumerate((
  ('operands', dtypes.uint32, 32),
  ('r', dtypes.uint32, 1 << 30), ('hr', dtypes.uint16, 1 << 30),
  ('p', dtypes.uint32, 1 << 30), ('c', dtypes.uint32, 1 << 30),
  ('enabled', dtypes.uint8, 1 << 17), ('addresses', dtypes.uint64, 1 << 20),
  ('values', dtypes.uint32, 4 << 20), ('predicate_mask', dtypes.uint8, 1 << 17),
  ('vmem', dtypes.uint8, 1 << 48), ('shared', dtypes.uint32, 1 << 24), ('first_active', dtypes.uint8, 1 << 17),
))}

# Keep scalar slots after every buffer slot, including buffers unused by a particular instruction.
CPU_SCALARS = {name: UOp.param(len(CPU_BUFFERS) + slot, dtypes.uint32, name=name, addrspace=AddrSpace.ALU, vmin_vmax=(0, (1 << 32) - 1))
               for slot, name in enumerate(('fiber_count', 'lane_capacity', 'group_size', 'wave_capacity'))}

class _Ctx:
  """Symbolic register reads and writes; register numbers are runtime operands, not new kernels."""
  def __init__(self, layout, repeat: int = 0):
    self.layout, self.repeat = layout, repeat
    self.scalar_values: list[int] = []
    self.temp_count = 0
    self.count, self.stride = CPU_SCALARS['fiber_count'], CPU_SCALARS['lane_capacity']

  def active(self, lane): return self.selected(CPU_BUFFERS['enabled'], lane)

  def selected(self, mask, lane):
    mask = mask.index(lane // 8).load().cast(dtypes.uint32)
    return ((mask >> (lane.cast(dtypes.uint32) & 7)) & 1).ne(0)

  def scalar(self, value):
    index = len(self.scalar_values)
    self.scalar_values.append(value)
    return CPU_BUFFERS['operands'].index(index).load()

  def round_half(self, value):
    # A bit-valued temporary preserves rounding through codegen's float -> half -> float simplification.
    rounded = UOp.placeholder((1,), dtypes.uint16, slot=self.temp_count, addrspace=AddrSpace.REG)
    self.temp_count += 1
    return rounded.after(rounded.index(0).store(float_bits(value, True))).index(0).load().bitcast(dtypes.half)

  def register(self, register: IR3Register, lane: UOp, offset: int = 0):
    bank, cell, shift = self.layout.location(register.offset(offset) if offset else register)
    index = self.scalar(cell)
    if bank == 'shared':
      group_size, wave_stride = CPU_SCALARS['group_size'], CPU_SCALARS['wave_capacity']
      wave = self.layout.wave_index(lane, group_size)
      index = index * wave_stride + wave
    elif bank != 'c': index = index * self.stride + lane
    return CPU_BUFFERS[bank].index(index), self.scalar(shift) if shift is not None else None

  def source(self, source: IR3Source, half: bool, lane: UOp, floating=False):
    value = source.value
    if isinstance(value, IR3Register):
      if value.kind not in ('r', 'hr', 'c', 'hc') or (value.kind in ('hr', 'hc')) != half:
        raise ValueError(f'{value} disagrees with the encoded source width')
      index, shift = self.register(value, lane, self.repeat if source.repeat else 0)
      bits = index.load().cast(dtypes.uint32)
      if shift is not None: bits = (bits >> shift) & 0xffff
      if value.kind == 'hc' and self.layout.constant_demotion:
        bits = self.round_half(bits.bitcast(dtypes.float32)).bitcast(dtypes.uint16).cast(dtypes.uint32) if floating else bits & 0xffff
    elif isinstance(value, (float, int)):
      bits = self.scalar((float_bits(value, half) if isinstance(value, float) else value) & (0xffff if half else 0xffffffff))
    else: raise TypeError(f'invalid IR3 source {value!r}')
    if floating:
      sign = 0x8000 if half else 0x80000000
      if source.absolute: bits = bits & (sign - 1)
      if source.negate: bits = bits ^ sign
    return bits

  def stores(self, destinations, values, lane: UOp, *, shared_move: bool = False):
    # Commit in order so two half writes to the same word preserve each other.
    before = UOp.group()
    for register, value in zip(destinations, values):
      if self.repeat: register = register.offset(self.repeat)
      if register.is_shared and not shared_move:
        raise NotImplementedError('shared-register writes are only implemented for mov')
      index, shift = self.register(register, lane)
      # ir3_lower_subgroups.c: a move to a shared register selects the first active fiber.
      active = self.selected(CPU_BUFFERS['first_active'], lane) if register.is_shared else self.active(lane)
      index = index.replace(src=(index.src[0].after(before), index.src[1].valid(active)))
      if register.kind == 'p': value = value.ne(0).cast(dtypes.uint32)
      if shift is not None:
        value = (index.load() & ~(UOp.const(0xffff, dtypes.uint32) << shift)) | ((value.cast(dtypes.uint32) & 0xffff) << shift)
      before = index.store(value.cast(index.dtype))
    return before

  def compile(self, name: str, body: UOp) -> InstructionRunner:
    # Own a snapshot for this stage; later stages may add operands. Execution never mutates it.
    operands = (ctypes.c_uint32 * CPU_BUFFERS['operands'].numel())(*self.scalar_values)
    arguments, runtime, scalars = _compile(UOp.sink(body, arg=KernelInfo(name='ir3_' + name.replace('.', '_'))))
    return functools.partial(_run_native, arguments, runtime, scalars, operands)

@functools.cache
def _compile(sink: UOp):
  with Context(NOOPT=1, CHECK_OOB=0, TUPLE_ORDER=0, EMULATED_DTYPES='', CAPTURE_PROCESS_REPLAY=0, PROFILE=0):
    program = to_program(sink.rtag(1), Device['CPU'].renderer)
    assert all(value.arg.slot > max(program.arg.globals, default=-1) for value in program.arg.vars), 'CPU scalars must follow buffers'
    names = tuple(CPU_BUFFERS)
    return tuple(names[slot] for slot in program.arg.globals), get_runtime('CPU', program), tuple(value.expr for value in program.arg.vars)

@functools.cache
def compile_predicate_mask(component: int):
  count, stride = CPU_SCALARS['fiber_count'], CPU_SCALARS['lane_capacity']
  byte, bit = UOp.range((count + 7) // 8, 0), UOp.range(8, 1)
  lane = byte * 8 + bit
  # Read every live fiber, including parked fibers; a partial final byte has zero padding.
  value = CPU_BUFFERS['p'].index((component * stride + lane).valid(lane < count)).load()
  mask = (value.ne(0).cast(dtypes.uint32) << bit.cast(dtypes.uint32)).reduce(bit, arg=Ops.ADD)
  sink = UOp.sink(CPU_BUFFERS['predicate_mask'].index(byte).store(mask.cast(dtypes.uint8)).end(byte), arg=KernelInfo(name='ir3_predicate_mask'))
  arguments, runtime, scalars = _compile(sink)
  return functools.partial(_run_native, arguments, runtime, scalars, None)

def _run_native(arguments, runtime, scalars, operands, batch: 'WorkgroupBatch') -> None:
  if 'enabled' in arguments: batch.update_enabled()
  if 'first_active' in arguments: batch.update_first_active()
  pointers = (ctypes.addressof(operands) if name == 'operands' else 0 if name == 'vmem' else
              batch.buffers[name]._buf for name in arguments)
  runtime(*pointers, vals=tuple(getattr(batch, name) for name in scalars))

import ctypes, functools, itertools

from array import array
from collections.abc import Sequence
from dataclasses import dataclass
from types import MappingProxyType

from tinygrad import dtypes
from tinygrad.device import Buffer
from test.mockgpu.qcom.ir3 import IR3Instruction, IR3Register, decode_ir3, SHARED_REG_START, SHARED_REG_SIZE
from test.mockgpu.qcom.instructions import prepare_instruction, compile_predicate_mask, InstructionRunner, CPUParameters, CPU_BUFFERS
from test.mockgpu.qcom.ir3_constants import SPECIAL_REGISTERS

DEFAULT_LOCAL_MEMORY_BYTES = 32 * 1024
# Amortize instruction dispatch over independent workgroups without unbounded register storage.
_EXECUTION_BATCH_LANES = 16384
_EXECUTION_BATCH_LOCAL_BYTES = 8 * 1024 * 1024
_REGISTER_COMPONENTS = {'r': 64 * 4, 'hr': 64 * 4, 'p': 4, 'c': 256 * 4}
# a6xx.xml:a6xx_sp_xs_pvt_mem_size reserves 128 fiber positions per wave;
# freedreno_devices.py's GPUId(630) sets fibers_per_sp to 128 * 16.
_PRIVATE_FIBERS = 128
_PRIVATE_WAVES = 16

@dataclass(frozen=True)
class PrivateMemory:
  """The byte-addressed A6xx private-memory permutation for one SP."""
  base: int
  per_item: int
  per_sp: int
  per_wave: bool

  def lane_offset(self, fiber: int, wave_id: int) -> int:
    """The invariant part of a lane's position in the SP backing."""
    if type(wave_id) is not int or not 0 <= wave_id < _PRIVATE_WAVES:
      raise ValueError(f'invalid private memory wave {wave_id!r}')
    if type(fiber) is not int or not 0 <= fiber < _PRIVATE_FIBERS:
      raise ValueError(f'invalid private memory fiber {fiber!r}')
    if self.per_wave: return fiber * 4 + wave_id * self.per_item * _PRIVATE_FIBERS
    return self.per_item * ((fiber & 3) + 4 * (wave_id + _PRIVATE_WAVES * (fiber >> 2)))

  def offset_in_lane(self, offset: int, lane_offset: int) -> int:
    return lane_offset + ((offset & 3) + (offset >> 2) * (_PRIVATE_FIBERS * 4) if self.per_wave else offset)

  def validate_offset(self, offset: int, count: int, lane_offset: int) -> int:
    if type(offset) is not int or type(count) is not int or count <= 0:
      raise ValueError(f'invalid private memory access offset={offset!r} count={count!r}')
    if offset < 0 or offset + count > self.per_item:
      raise ValueError('private memory access is outside per-item memory')
    # Mesa commit 55ac28954e6f works around this uncharacterized per-wave crossing.
    if self.per_wave and (offset & 3) + count > 4:
      raise NotImplementedError('per-wave private access crosses a dword')
    physical = self.offset_in_lane(offset, lane_offset)
    if physical < 0 or physical + count > self.per_sp:
      raise ValueError('private memory access is outside per-SP memory')
    return physical

@dataclass(frozen=True)
class RegisterLayout:
  wave_size: int
  mergedregs: bool = False
  constant_demotion: bool = False

  def wave_count(self, group_size): return (group_size + self.wave_size - 1) // self.wave_size

  def wave_index(self, fiber, group_size):
    """Waves restart at each workgroup boundary; works on integers and instruction UOps."""
    return fiber // group_size * self.wave_count(group_size) + fiber % group_size // self.wave_size

  def buffer_specs(self, lanes: int, waves: int = 1):
    specs = {'r': (dtypes.uint32, _REGISTER_COMPONENTS['r'] * lanes)}
    if not self.mergedregs: specs['hr'] = (dtypes.uint16, _REGISTER_COMPONENTS['hr'] * lanes)
    specs['p'] = (dtypes.uint32, _REGISTER_COMPONENTS['p'] * lanes)
    specs['c'] = (dtypes.uint32, _REGISTER_COMPONENTS['c'])
    specs['shared'] = (dtypes.uint32, SHARED_REG_SIZE * waves)
    return MappingProxyType(specs)

  def location(self, register: IR3Register) -> tuple[str, int, int | None]:
    """Register bank, cell index, and packed-half shift; None means the entire cell."""
    kind, number, component = register.kind, register.number, register.component
    if kind not in ('r', 'hr', 'p', 'c', 'hc'): raise ValueError(f'invalid register kind {kind}')
    if not isinstance(component, int) or not 0 <= component < 4: raise ValueError(f'invalid register component {component}')
    limit = _REGISTER_COMPONENTS['c' if kind == 'hc' else kind] // 4
    if kind == 'hc' and not self.constant_demotion: limit *= 2
    if not isinstance(number, int) or not 0 <= number < limit or kind in ('r', 'hr') and number in SPECIAL_REGISTERS:
      raise ValueError(f'invalid {kind} register number {number}')
    flat = number * 4 + component
    # ir3_reg_file_offset: shared half/full registers alias independently of mergedregs.
    if register.is_shared:
      flat -= SHARED_REG_START
      return 'shared', flat // 2 if kind == 'hr' else flat, (flat % 2) * 16 if kind == 'hr' else None
    bank = 'c' if kind in ('c', 'hc') else 'r' if self.mergedregs and kind == 'hr' else kind
    packed = kind == 'hr' and self.mergedregs or kind == 'hc' and not self.constant_demotion
    return bank, flat // 2 if packed else flat, (flat % 2) * 16 if packed else None

@dataclass(frozen=True)
class Shader:
  code: bytes
  layout: RegisterLayout
  constants: tuple[int, ...] = ()
  local_id_register: int | None = None
  workgroup_id_register: int | None = None
  workgroup_size_constant: int | None = None
  local_memory_size: int = DEFAULT_LOCAL_MEMORY_BYTES
  private_memory: PrivateMemory | None = None

@dataclass(frozen=True)
class Dispatch:
  shader: Shader
  workgroup_count: tuple[int, int, int]
  local_size: tuple[int, int, int]

  @functools.cached_property
  def program(self) -> 'IR3Program': return IR3Program.from_binary(self.shader.code)

  @functools.cached_property
  def constant_buf(self) -> Buffer:
    dtype, count = self.shader.layout.buffer_specs(self.shader.layout.wave_size)['c']
    buffer = Buffer('CPU', count, dtype).ensure_allocated()
    raw = buffer.host.view(fmt='B').mv
    raw[:] = bytes(raw.nbytes)
    words = raw.cast('I')
    for index, value in enumerate(self.shader.constants): words[index] = value & 0xffffffff
    if self.shader.workgroup_size_constant is not None:
      for offset, value in enumerate(self.local_size): words[self.shader.workgroup_size_constant + offset] = value & 0xffffffff
    return buffer

  def execute(self, check_range=None) -> None:
    """Execute using the caller's range validator; the caller keeps mapped memory alive."""
    program = self.program
    count_x, count_y, count_z = self.workgroup_count
    group_size = self.local_size[0] * self.local_size[1] * self.local_size[2]
    batch_size = max(1, min(count_x * count_y * count_z, _EXECUTION_BATCH_LANES // group_size,
                           _EXECUTION_BATCH_LOCAL_BYTES // max(self.shader.local_memory_size, 1)))
    if self.shader.private_memory is not None:
      # Concurrent workgroups occupy disjoint physical private-memory wave slots on this SP.
      waves_per_group = self.shader.layout.wave_count(group_size)
      private = self.shader.private_memory
      # Partial backings may only cover the lanes actually used by a single group.
      slots = _PRIVATE_WAVES if private.per_sp >= private.per_item * _PRIVATE_FIBERS * _PRIVATE_WAVES else 1
      batch_size = min(batch_size, max(1, slots // waves_per_group))
    batch = WorkgroupBatch(self, batch_size, check_range)
    groups = ((x, y, z) for z in range(count_z) for y in range(count_y) for x in range(count_x))
    while workgroup_ids := tuple(itertools.islice(groups, batch_size)):
      batch.initialize(workgroup_ids)
      program.execute(batch)

class WaveControl:
  """Control flow for exactly one hardware wave, independent of register storage layout."""
  def __init__(self, fiber_count: int, wave_size: int, first: int = 0):
    self.first, self.fiber_count, self._full_mask = first, fiber_count, (1 << wave_size) - 1
    self.parked: dict[int, int] = {}
    self.reset()

  def reset(self):
    self.pc, self.done = 0, False
    self.active_bits = (1 << self.fiber_count) - 1
    self.parked.clear()
    self.end_predicate()

  def end_predicate(self): self.predicate_bits = self._full_mask

  def _park(self, pc: int, bits: int):
    if bits: self.parked[pc] = self.parked.get(pc, 0) | bits

  def finish(self) -> int:
    if self.parked: raise ValueError('IR3 shader ended with unresolved divergent fibers')
    self.done = True
    return self.pc + 1

  def at_barrier(self) -> bool:
    return not self.parked and self.active_bits & self.predicate_bits == (1 << self.fiber_count) - 1

  def enter(self, instruction: IR3Instruction):
    if instruction.jp: self.active_bits |= self.parked.pop(self.pc, 0)

  def target(self, offset: int, instruction_count: int) -> int:
    target = self.pc + offset
    if not 0 <= target < instruction_count: raise ValueError(f'IR3 branch target {target} is outside the shader')
    return target

  def branch(self, target: int, condition_bits: int) -> int:
    taken, fallthrough = self.active_bits & condition_bits, self.active_bits & ~condition_bits
    if taken and fallthrough:
      # IR3 executes the earlier destination and parks fibers at the later one.
      if target <= self.pc:
        self._park(self.pc + 1, fallthrough)
        self.active_bits = taken
        return target
      self._park(target, taken)
      self.active_bits = fallthrough
    elif taken:
      return self.jump(target)
    return self.pc + 1

  def jump(self, target: int) -> int:
    for join_pc in sorted(self.parked):
      if self.pc < join_pc < target:
        self._park(target, self.active_bits)
        self.active_bits = self.parked.pop(join_pc)
        return join_pc
    return target

class WorkgroupBatch:
  """Reusable registers, local memory and wave controls for complete workgroups."""
  def __init__(self, dispatch: Dispatch, group_capacity: int, check_range=None):
    if group_capacity < 1 or min(dispatch.local_size) < 1: raise ValueError('invalid workgroup batch dimensions')
    shader = dispatch.shader
    x, y, z = dispatch.local_size
    self.layout, self.group_size, self.group_capacity = shader.layout, x * y * z, group_capacity
    lane_capacity = self.lane_capacity = self.group_size * group_capacity
    self.local_memory_stride = max(shader.local_memory_size, 1)
    self.local_memory = Buffer('CPU', self.local_memory_stride * group_capacity, dtypes.uint8).ensure_allocated()
    self.local_id_register, self.workgroup_id_register = shader.local_id_register, shader.workgroup_id_register
    self.local_ids = local_identifiers(dispatch.local_size, lane_capacity) if self.local_id_register is not None else None
    self.wave_capacity = self.wave_index(lane_capacity - 1) + 1
    self.check_range = check_range
    self.private_memory = shader.private_memory

    # Borrow dispatch constants; allocate lane storage for this batch.
    self.buffers = {kind: dispatch.constant_buf if kind == 'c' else Buffer('CPU', size, dtype).ensure_allocated()
                    for kind, (dtype, size) in self.layout.buffer_specs(lane_capacity, self.wave_capacity).items()}

    # Register views share storage, including packed full/half aliases.
    self._views = {kind: buffer.host.view(fmt=buffer.dtype.fmt).mv for kind, buffer in self.buffers.items()}
    self._views['c'] = self._views['c'].toreadonly()
    self._register_views: dict[tuple, memoryview] = {}
    # Executor scratch uses the native interface's dtypes, sized to this batch; it is not hardware memory.
    mask_bytes = (lane_capacity + 7) // 8
    self._scratch_buffers = {name: Buffer('CPU', size, CPU_BUFFERS[name].dtype).ensure_allocated() for name, size in (
      ('enabled', mask_bytes), ('addresses', lane_capacity), ('values', 4 * lane_capacity),
      ('predicate_mask', mask_bytes), ('first_active', mask_bytes))}
    scratch = {name: buffer.host.view(fmt=buffer.dtype.fmt).mv for name, buffer in self._scratch_buffers.items()}
    self._enabled, self._addresses, self._values = scratch['enabled'], scratch['addresses'], scratch['values']
    self._predicate_mask, self._first_active = scratch['predicate_mask'], scratch['first_active']
    self._parameters = CPUParameters(lane_capacity=lane_capacity, group_size=self.group_size, wave_capacity=self.wave_capacity)
    # Keep the Buffer owners above alive; these native pointers borrow their storage.
    self._native_args = {name: ctypes.c_void_p(buffer._buf) for name, buffer in (self.buffers | self._scratch_buffers).items()}
    self._native_args.update(parameters=ctypes.c_void_p(ctypes.addressof(self._parameters)), vmem=ctypes.c_void_p(0))
    self.reset_batch(group_capacity)

  def reset_batch(self, group_count: int):
    if not 1 <= group_count <= self.group_capacity: raise ValueError('workgroup count exceeds batch capacity')
    self.fiber_count = self._parameters.fiber_count = group_count * self.group_size
    self.workgroups = tuple(tuple(WaveControl(min(self.wave_size, self.group_size - first), self.wave_size, group + first)
                                 for first in range(0, self.group_size, self.wave_size))
                            for group in range(0, self.fiber_count, self.group_size))
    self.enabled_bits = (1 << self.fiber_count) - 1

  def update_enabled(self):
    bits = self.enabled_bits
    if getattr(self, '_native_mask', None) != bits:
      self._enabled[:] = bits.to_bytes(len(self._enabled), 'little')
      self._native_mask = bits

  def update_first_active(self):
    bits = self.enabled_bits
    if getattr(self, '_first_active_key', None) != bits:
      first = 0
      for wave in self.waves:
        enabled = (bits >> wave.first) & ((1 << wave.fiber_count) - 1)
        first |= (enabled & -enabled) << wave.first
      self._first_active[:] = first.to_bytes(len(self._first_active), 'little')
      self._first_active_key = bits

  @property
  def wave_size(self): return self.layout.wave_size

  def wave_index(self, fiber: int) -> int:
    return self.layout.wave_index(fiber, self.group_size)

  @property
  def waves(self): return tuple(wave for group in self.workgroups for wave in group)

  @functools.cached_property
  def private_offsets(self) -> array:
    assert self.private_memory is not None
    return array('Q', (self.private_memory.lane_offset(lane % self.group_size % self.wave_size, self.wave_index(lane))
                      for lane in range(self.lane_capacity)))

  def local_address(self, offset: int, size: int, fiber: int) -> int:
    address = offset + fiber // self.group_size * self.local_memory_stride
    if self.local_memory is None or offset < 0 or offset + size > self.local_memory_stride or address + size > self.local_memory.nbytes:
      raise ValueError('access is outside local memory')
    return address + self.local_memory._buf

  def read_register(self, register: IR3Register, fiber: int) -> int:
    if type(fiber) is not int or not 0 <= fiber < self.fiber_count: raise ValueError(f'invalid fiber {fiber}')
    return int(self.register_view(register)[self.wave_index(fiber) if register.is_shared else fiber])

  def write_register(self, register: IR3Register, fiber: int, value: int):
    if type(fiber) is not int or not 0 <= fiber < self.fiber_count: raise ValueError(f'invalid fiber {fiber}')
    self.register_view(register)[self.wave_index(fiber) if register.is_shared else fiber] = (
      bool(value) if register.kind == 'p' else value & (0xffff if register.kind == 'hr' else 0xffffffff))

  def read_lanes(self, register: IR3Register, selection):
    view = self.register_view(register)
    if register.is_shared:
      lanes = range(*selection.indices(self.fiber_count)) if isinstance(selection, slice) else selection
      return array(view.format, (view[self.wave_index(int(lane))] for lane in lanes))
    return view[selection] if isinstance(selection, slice) else array(view.format, (view[int(lane)] for lane in selection))

  def register_view(self, register: IR3Register):
    """One value per lane for ordinary registers, one per wave for shared registers."""
    if (bound := self._register_views.get(register.key)) is None:
      if register.kind not in ('r', 'hr', 'p'): raise ValueError(f'invalid per-fiber register kind {register.kind}')
      bank, cell, shift = self.layout.location(register)
      stride = self.wave_capacity if bank == 'shared' else self.lane_capacity
      bound = self._views[bank][cell * stride:(cell + 1) * stride]
      if shift is not None: bound = bound.cast('B').cast('H')[shift // 16::2]
      self._register_views[register.key] = bound
    return bound

  def write_lanes(self, register: IR3Register, selection, values):
    view = self.register_view(register)
    lanes = range(*selection.indices(self.lane_capacity)) if isinstance(selection, slice) else selection
    for lane, value in zip(lanes, values):
      view[self.wave_index(int(lane)) if register.is_shared else int(lane)] = bool(value) if register.kind == 'p' else int(value)

  def write_fibers(self, register: IR3Register, values: array):
    """Load one full-register component across all live fibers."""
    if register.kind != 'r' or register.is_shared or values.typecode != 'I' or len(values) != self.fiber_count:
      raise ValueError('fiber values must be one unsigned word per live fiber in a full register')
    self.register_view(register)[:self.fiber_count] = values

  def read_c(self, register: IR3Register) -> int:
    if register.kind != 'c': raise ValueError(f'expected c register, got {register.kind}')
    buffer, index, _ = self.layout.location(register)
    return self._views[buffer][index]

  def active_lanes(self) -> range | tuple[int, ...]:
    """Reuse enabled lane indices until the mask or live lane count changes."""
    bits = self.enabled_bits
    key = bits, self.fiber_count
    if getattr(self, '_lane_key', None) != key:
      self._lane_key = key
      self._active_lanes = range(self.fiber_count) if bits == (1 << self.fiber_count) - 1 else tuple(
        lane for lane in range(self.fiber_count) if (bits >> lane) & 1)
    return self._active_lanes

  def predicate_mask(self, register: IR3Register | int | float, negate: bool = False) -> int:
    if not isinstance(register, IR3Register) or register.kind != 'p': raise ValueError('branch requires a predicate register')
    _, component, _ = self.layout.location(register)
    self._parameters.predicate_component = component
    compile_predicate_mask()(self)
    mask = int.from_bytes(self._predicate_mask[:(self.fiber_count + 7) // 8], 'little')
    return mask ^ ((1 << self.fiber_count) - 1) if negate else mask

  def initialize(self, workgroup_ids: tuple[tuple[int, int, int], ...]) -> None:
    self.reset_batch(len(workgroup_ids))
    if self.local_memory is not None: ctypes.memset(self.local_memory._buf, 0, self.local_memory.nbytes)
    if self.local_ids is not None and self.local_id_register is not None:
      for component, values in enumerate(self.local_ids):
        self.write_fibers(IR3Register('r', self.local_id_register, component), values[:self.fiber_count])
    if self.workgroup_id_register is not None:
      for component in range(3):
        register = IR3Register('r', self.workgroup_id_register, component)
        if register.is_shared:
          for group, waves in zip(workgroup_ids, self.workgroups):
            for wave in waves: self.write_register(register, wave.first, group[component])
        else:
          group_values = array('I', (group[component] for group in workgroup_ids for _ in range(self.group_size)))
          self.write_fibers(register, group_values)

def local_identifiers(local_size: tuple[int, int, int], count: int) -> tuple[array, array, array]:
  x, y, z = local_size
  return (array('I', (i % x for i in range(count))), array('I', (i // x % y for i in range(count))),
          array('I', (i // (x * y) % z for i in range(count))))

def execute_control(instruction: IR3Instruction, batch: WorkgroupBatch, waves: Sequence[WaveControl], instruction_count: int) -> None:
  """Read predicates once, then apply the control instruction to each selected hardware wave."""
  if not instruction.operands_decoded: raise NotImplementedError(f'unsupported IR3 operation {instruction.bitset}: operands not decoded')
  name, condition = instruction.bitset, 0
  if instruction.fields.get('EQ', False): raise NotImplementedError(f'{instruction.bitset} EQ is not implemented')
  if name in ('jump', 'br', 'brao', 'predt', 'predf', 'prede') and instruction.repeat:
    raise NotImplementedError(f'{instruction.bitset} repeat is not implemented')
  match name:
    case 'jump' | 'br' | 'brao':
      if not instruction.srcs: raise ValueError('branch requires predicates and an immediate offset')
      *predicates, immediate = instruction.srcs
      predicate_count = sum(field.startswith('COMP') for field in instruction.description.fields)
      if len(predicates) != predicate_count or not isinstance(immediate.value, int):
        raise ValueError('branch requires predicates and an immediate offset')
      offset = immediate.value
      for source in predicates: condition |= batch.predicate_mask(source.value, source.negate)
    case 'predt' | 'predf':
      condition = batch.predicate_mask(IR3Register('p', 0, 0), negate=name == 'predf')
    case 'bar':
      if tuple(instruction.fields.get(flag, False) for flag in ('G', 'L', 'R', 'W')) != (True, False, False, False):
        raise NotImplementedError('only bar.g is implemented')
    case 'end' | 'nop' | 'prede': pass
    case _: raise NotImplementedError(f'unsupported IR3 instruction {instruction.bitset}')
  for wave in waves:
    next_pc = wave.pc + 1
    match name:
      case 'jump': next_pc = wave.jump(wave.target(offset, instruction_count))
      case 'br' | 'brao':
        mask = (condition >> wave.first) & ((1 << wave.fiber_count) - 1)
        next_pc = wave.branch(wave.target(offset, instruction_count), mask)
      case 'end': next_pc = wave.finish()
      case 'predt' | 'predf': wave.predicate_bits = (condition >> wave.first) & ((1 << wave.fiber_count) - 1)
      case 'prede': wave.end_predicate()
      case 'bar':
        if not wave.at_barrier(): raise NotImplementedError('divergent workgroup barrier is not implemented')
    wave.pc = next_pc

class IR3Program:
  def __init__(self, instructions):
    self.instructions = tuple(instructions)
    self._runners: dict[tuple[int, RegisterLayout, int], InstructionRunner] = {}

  @staticmethod
  @functools.cache
  def from_binary(code: bytes):
    return IR3Program(decode_ir3(code))

  def execute(self, batch: WorkgroupBatch) -> None:
    """Run waves by PC, releasing each workgroup's barriers independently."""
    ready: dict[int, list[WaveControl]] = {}
    waiting: set[WaveControl] = set()
    for wave in batch.waves:
      if not wave.done: ready.setdefault(wave.pc, []).append(wave)
    count = len(self.instructions)
    while ready:
      pc = start = min(ready)
      waves = ready.pop(pc)
      if not 0 <= pc < count: raise ValueError('IR3 instruction stream has no end')
      instruction = self.instructions[pc]
      if instruction.jp:
        for wave in waves: wave.enter(instruction)
      if instruction.category in (0, 7):
        execute_control(instruction, batch, waves, count)
        if instruction.bitset == 'bar': waiting.update(waves)
      else:
        batch.enabled_bits = sum((wave.active_bits & wave.predicate_bits) << wave.first for wave in waves)
        # Data instructions share one lane selection until the next control or join boundary.
        try:
          while pc < count:
            instruction = self.instructions[pc]
            if instruction.category in (0, 7) or instruction.jp and pc != start: break
            for repeat in range(instruction.repeat + 1):
              key = pc, batch.layout, repeat
              if key not in self._runners: self._runners[key] = prepare_instruction(instruction, batch.layout, repeat)
              self._runners[key](batch)
            pc += 1
        except Exception as error:
          error.add_note(f'IR3 {instruction.bitset} at PC {pc}')
          raise
        finally:
          for wave in waves: wave.pc = pc  # Retain the failing PC as well as successful progress.
      for wave in waves:
        if not wave.done and wave not in waiting: ready.setdefault(wave.pc, []).append(wave)
      if not waiting: continue
      for group in batch.workgroups:
        if not any(wave in waiting for wave in group): continue
        if any(wave.done for wave in group): raise NotImplementedError('divergent workgroup barrier is not implemented')
        if not all(wave in waiting for wave in group): continue
        if len({wave.pc for wave in group}) != 1: raise NotImplementedError('workgroup waves did not reach the same IR3 barrier')
        waiting.difference_update(group)
        ready.setdefault(group[0].pc, []).extend(group)
    if waiting: raise NotImplementedError('divergent workgroup barrier is not implemented')

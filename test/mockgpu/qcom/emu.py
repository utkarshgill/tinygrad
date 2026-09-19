import contextlib, ctypes, functools
import numpy as np

from array import array
from dataclasses import dataclass
from types import MappingProxyType
from typing import Callable, Literal

from tinygrad import dtypes
from tinygrad.device import Buffer
from test.mockgpu.qcom.ir3 import IR3Instruction, IR3Register, decode_ir3
from test.mockgpu.qcom.instructions import control_condition, prepare_control, prepare_instruction, InstructionBinder, ControlOperation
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

  @staticmethod
  def validate_fiber(fiber: int | np.ndarray):
    if isinstance(fiber, np.ndarray):
      if fiber.dtype.kind not in 'iu' or np.any(fiber < 0) or np.any(fiber >= _PRIVATE_FIBERS): raise ValueError('invalid private memory fibers')
      return
    if type(fiber) is not int or not 0 <= fiber < _PRIVATE_FIBERS:
      raise ValueError(f'invalid private memory fiber {fiber!r}')

  @staticmethod
  def validate_wave(wave_id: int | np.ndarray):
    if isinstance(wave_id, np.ndarray):
      if wave_id.dtype.kind not in 'iu' or np.any(wave_id < 0) or np.any(wave_id >= _PRIVATE_WAVES): raise ValueError('invalid private memory waves')
      return
    if type(wave_id) is not int or not 0 <= wave_id < _PRIVATE_WAVES:
      raise ValueError(f'invalid private memory wave {wave_id!r}')

  def lane_offset(self, fiber: int | np.ndarray, wave_id: int | np.ndarray) -> int | np.ndarray:
    """The invariant part of a lane's position in the SP backing."""
    self.validate_wave(wave_id)
    self.validate_fiber(fiber)
    if self.per_wave: return fiber * 4 + wave_id * self.per_item * _PRIVATE_FIBERS
    return self.per_item * ((fiber & 3) + 4 * (wave_id + _PRIVATE_WAVES * (fiber >> 2)))

  def offset_in_lane(self, offset: int | np.ndarray, lane_offset: int | np.ndarray) -> int | np.ndarray:
    return lane_offset + ((offset & 3) + (offset >> 2) * (_PRIVATE_FIBERS * 4) if self.per_wave else offset)

  def relative_offset(self, offset: int | np.ndarray, fiber: int | np.ndarray, wave_id: int | np.ndarray) -> int | np.ndarray:
    """Map a logical byte offset to the physical byte offset in the SP backing."""
    return self.offset_in_lane(offset, self.lane_offset(fiber, wave_id))

  def validate_access(self, offset: int | np.ndarray, count: int, fiber: int | np.ndarray, wave_id: int | np.ndarray) -> int | np.ndarray:
    """Validate an enabled lane before committing the memory instruction."""
    return self.validate_offset(offset, count, self.lane_offset(fiber, wave_id))

  def validate_offset(self, offset: int | np.ndarray, count: int, lane_offset: int | np.ndarray) -> int | np.ndarray:
    if (not isinstance(offset, np.ndarray) and type(offset) is not int or isinstance(offset, np.ndarray) and offset.dtype.kind not in 'iu' or
        type(count) is not int or count <= 0):
      raise ValueError(f'invalid private memory access offset={offset!r} count={count!r}')
    if np.any(offset < 0) or np.any(offset + count > self.per_item):
      raise ValueError('private memory access is outside per-item memory')
    # Mesa commit 55ac28954e6f works around this uncharacterized per-wave crossing.
    if self.per_wave and np.any((offset & 3) + count > 4):
      raise NotImplementedError('per-wave private access crosses a dword')
    physical = self.offset_in_lane(offset, lane_offset)
    if np.any(physical < 0) or np.any(physical + count > self.per_sp):
      raise ValueError('private memory access is outside per-SP memory')
    return physical

@dataclass(frozen=True)
class RegisterLayout:
  wave_size: int
  mergedregs: bool = False
  constant_demotion: bool = False

  def buffer_specs(self, lanes: int):
    if self.mergedregs:
      specs = {'gpr': (dtypes.uint32, _REGISTER_COMPONENTS['r'] * lanes)}
    else:
      specs = {
        'r': (dtypes.uint32, _REGISTER_COMPONENTS['r'] * lanes),
        'hr': (dtypes.uint16, _REGISTER_COMPONENTS['hr'] * lanes),
      }
    specs['p'] = (dtypes.uint32, _REGISTER_COMPONENTS['p'] * lanes)
    specs['c'] = (dtypes.uint32, _REGISTER_COMPONENTS['c'])
    return MappingProxyType(specs)

  def location(self, register: IR3Register) -> tuple[str, int, int]:
    """Register bank, word index, and bit shift for a packed half register."""
    kind, number, component = register.kind, register.number, register.component
    if kind not in ('r', 'hr', 'p', 'c', 'hc'): raise ValueError(f'invalid register kind {kind}')
    if not isinstance(component, int) or not 0 <= component < 4: raise ValueError(f'invalid register component {component}')
    limit = _REGISTER_COMPONENTS['c' if kind == 'hc' else kind] // 4
    if kind == 'hc' and not self.constant_demotion: limit *= 2
    if not isinstance(number, int) or not 0 <= number < limit or kind in ('r', 'hr') and number in SPECIAL_REGISTERS:
      raise ValueError(f'invalid {kind} register number {number}')
    flat = number * 4 + component
    if kind in ('c', 'hc'): return 'c', flat // 2 if kind == 'hc' and not self.constant_demotion else flat, 0
    if self.mergedregs and kind in ('r', 'hr'):
      return 'gpr', flat // 2 if kind == 'hr' else flat, (flat % 2) * 16 if kind == 'hr' else 0
    return kind, flat, 0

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
class BatchLayout:
  """Execution storage for complete workgroups; hardware wave width stays in RegisterLayout."""
  local_size: tuple[int, int, int]
  group_capacity: int
  local_memory_stride: int

  def __post_init__(self):
    if self.group_capacity < 1 or min(self.local_size) < 1 or self.local_memory_stride < 1:
      raise ValueError('invalid workgroup batch layout')

  @functools.cached_property
  def group_size(self) -> int: return self.local_size[0] * self.local_size[1] * self.local_size[2]

  @functools.cached_property
  def lane_capacity(self) -> int: return self.group_size * self.group_capacity

@dataclass(init=False)
class Dispatch:
  shader: Shader
  workgroup_count: tuple[int, int, int]
  local_size: tuple[int, int, int]

  def __init__(self, shader: Shader, workgroup_count: tuple[int, int, int], local_size: tuple[int, int, int]):
    self.shader = shader
    self.workgroup_count = workgroup_count
    self.local_size = local_size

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
    # Keep the snapshot and its backing allocations alive through the entire dispatch.
    pin = check_range.pin() if hasattr(check_range, 'pin') else contextlib.nullcontext(None)
    with pin as ranges:
      program = self.program
      count_x, count_y, count_z = self.workgroup_count
      group_size = self.local_size[0] * self.local_size[1] * self.local_size[2]
      batch_size = min(count_x * count_y * count_z, max(1, min(_EXECUTION_BATCH_LANES // group_size,
        _EXECUTION_BATCH_LOCAL_BYTES // max(self.shader.local_memory_size, 1)))) if (
        any(inst.category != 0 for inst in program.instructions)) else 1
      if self.shader.private_memory is not None:
        # Concurrent workgroups occupy disjoint physical private-memory wave slots on this SP.
        waves_per_group = (group_size + self.shader.layout.wave_size - 1) // self.shader.layout.wave_size
        private = self.shader.private_memory
        # Partial backings may only cover the lanes actually used by a single group.
        slots = _PRIVATE_WAVES if private.per_sp >= private.per_item * _PRIVATE_FIBERS * _PRIVATE_WAVES else 1
        batch_size = min(batch_size, max(1, slots // waves_per_group))
      execution: WorkgroupBatch | DispatchedWorkgroup
      if batch_size > 1:
        batch_layout = BatchLayout(self.local_size, batch_size, max(self.shader.local_memory_size, 1))
        execution = WorkgroupBatch.create(self, batch_layout, check_range, ranges)
      else:
        execution = DispatchedWorkgroup.create(self, check_range, ranges)
      groups = []
      for z in range(count_z):
        for y in range(count_y):
          for x in range(count_x):
            groups.append((x, y, z))
            if len(groups) == batch_size:
              execution.execute_batch(tuple(groups), program)
              groups.clear()
      if groups: execution.execute_batch(tuple(groups), program)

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

class ExecutionState:
  """Array-backed register storage and operand bindings, not cross-wave control flow."""
  active_bits: int
  predicate_bits: int
  def __init__(self, fiber_count: int, layout: RegisterLayout, constant_buf: Buffer | None = None, check_range=None,
               private_memory: PrivateMemory | None = None, *, lane_capacity: int, memory_ranges=None):
    if not 0 < fiber_count <= lane_capacity:
      raise ValueError(f'invalid fiber count {fiber_count}')
    specs = layout.buffer_specs(lane_capacity)
    if constant_buf is not None:
      expected_dtype, expected_size = specs['c']
      if constant_buf.dtype != expected_dtype or constant_buf.size != expected_size:
        raise ValueError('invalid constant buffer layout')

    self.fiber_count = fiber_count
    self.lane_capacity = lane_capacity
    self.layout = layout
    self.check_range = check_range
    self.private_memory = private_memory
    self.memory_ranges: tuple[tuple[int, int], ...] | None = memory_ranges
    self._memory_region: tuple[int, int] | None = None
    self._memory_arrays: dict[tuple[int, int], np.ndarray] = {}
    self._private_range_checked = False

    # Borrow dispatch constants; allocate lane storage for this execution state.
    self.buffers: dict[str, Buffer] = {}
    for kind, (dtype, size) in specs.items():
      if kind == 'c' and constant_buf is not None:
        self.buffers[kind] = constant_buf
      else:
        self.buffers[kind] = Buffer('CPU', size, dtype).ensure_allocated()

    # Register views share storage, including packed full/half aliases.
    formats: dict[int, Literal['B', 'H', 'I', 'Q']] = {1: 'B', 2: 'H', 4: 'I', 8: 'Q'}
    views = {kind: buffer.host.view(fmt=formats[buffer.dtype.itemsize]).mv
             for kind, buffer in self.buffers.items()}
    self._views = {kind: views[kind] for kind in specs}
    if constant_buf is not None: self._views['c'] = self._views['c'].toreadonly()
    self._arrays = {kind: np.frombuffer(view, dtype=np.dtype(view.format)) for kind, view in self._views.items()}
    self._lane_registers: dict[tuple, np.ndarray] = {}
    self._instruction_bindings: dict[int, tuple[IR3Instruction, Callable]] = {}

  @property
  def wave_size(self): return self.layout.wave_size

  @functools.cached_property
  def private_offsets(self) -> np.ndarray:
    raise NotImplementedError('execution geometry must define private-memory lanes')

  def local_addresses(self, offsets: np.ndarray, size: int, fibers: np.ndarray, local_memory: Buffer) -> np.ndarray:
    if np.any(offsets < 0) or np.any(offsets + size > local_memory.nbytes): raise ValueError('access is outside local memory')
    return (offsets + local_memory._buf).astype(np.uint64)

  @property
  def mergedregs(self): return self.layout.mergedregs

  def _host_location(self, register: IR3Register, fiber: int):
    if register.kind not in ('r', 'hr', 'p'): raise ValueError(f'invalid per-fiber register kind {register.kind}')
    if not 0 <= fiber < self.fiber_count: raise ValueError(f'invalid fiber {fiber}')
    buffer, cell, shift = self.layout.location(register)
    return self._views[buffer], cell * self.lane_capacity + fiber, shift

  def read_register(self, register: IR3Register, fiber: int) -> int:
    view, index, shift = self._host_location(register, fiber)
    return (view[index] >> shift) & (0xffff if register.kind == 'hr' else 0xffffffff)

  def write_register(self, register: IR3Register, fiber: int, value: int):
    view, index, shift = self._host_location(register, fiber)
    if register.kind == 'hr':
      view[index] = (view[index] & ~(0xffff << shift)) | ((value & 0xffff) << shift)
    else: view[index] = int(bool(value)) if register.kind == 'p' else value & 0xffffffff

  def read_lanes(self, register: IR3Register, selection: slice | np.ndarray):
    return self.lane_register(register)[selection]

  def lane_register(self, register: IR3Register):
    if (bound := self._lane_registers.get(register.key)) is None:
      if register.kind not in ('r', 'hr', 'p'): raise ValueError(f'invalid per-fiber register kind {register.kind}')
      bank, cell, shift = self.layout.location(register)
      bound = self._arrays[bank][cell * self.lane_capacity:(cell + 1) * self.lane_capacity]
      if register.kind == 'hr' and bound.dtype.itemsize == 4: bound = bound.view(np.uint16)[shift // 16::2]
      self._lane_registers[register.key] = bound
    return bound

  def write_lanes(self, register: IR3Register, selection: slice | np.ndarray, values):
    view = self.lane_register(register)
    view[selection] = values != 0 if register.kind == 'p' else values

  def write_fibers(self, register: IR3Register, values: array):
    """Load one full-register component across all live fibers."""
    if register.kind != 'r' or values.typecode != 'I' or len(values) != self.fiber_count:
      raise ValueError('fiber values must be one unsigned word per live fiber in a full register')
    view, index, _ = self._host_location(register, 0)
    view[index:index + self.fiber_count] = values

  def read_c(self, register: IR3Register) -> int:
    if register.kind != 'c': raise ValueError(f'expected c register, got {register.kind}')
    buffer, index, _ = self.layout.location(register)
    return self._views[buffer][index]

  def load_c(self, register: IR3Register, value: int):
    if register.kind != 'c': raise ValueError(f'expected c register, got {register.kind}')
    buffer, index, _ = self.layout.location(register)
    view = self._views[buffer]
    view[index] = value & ((1 << (8 * view.itemsize)) - 1)

  def enabled_mask(self) -> list[bool]:
    bits = self.active_bits & self.predicate_bits
    packed = np.frombuffer(bits.to_bytes((self.fiber_count + 7) // 8, 'little'), dtype=np.uint8)
    return np.unpackbits(packed, count=self.fiber_count, bitorder='little').astype(bool).tolist()

  def active_lanes(self) -> tuple[np.ndarray, slice | np.ndarray]:
    """Return lane indices and their array selector together; reuse both until the mask or live lane count changes."""
    bits = self.active_bits & self.predicate_bits
    key = bits, self.fiber_count
    if getattr(self, '_lane_key', None) != key:
      self._lane_key = key
      packed = np.frombuffer(bits.to_bytes((self.fiber_count + 7) // 8, 'little'), dtype=np.uint8)
      fibers = np.flatnonzero(np.unpackbits(packed, count=self.fiber_count, bitorder='little'))
      fibers.flags.writeable = False
      self._active_lanes = fibers, slice(0, self.fiber_count) if len(fibers) == self.fiber_count else fibers
    return self._active_lanes

  def predicate_mask(self, register: IR3Register | int | float, negate: bool = False) -> int:
    if not isinstance(register, IR3Register) or register.kind != 'p': raise ValueError('branch requires a predicate register')
    values = self.lane_register(register)
    return int.from_bytes(np.packbits((values[:self.fiber_count] != 0) != negate, bitorder='little').tobytes(), 'little')

class WaveState(ExecutionState, WaveControl):
  """One hardware wave, including a possibly partial final wave in a workgroup."""
  def __init__(self, fiber_count: int, layout: RegisterLayout, constant_buf: Buffer | None = None, check_range=None,
               private_memory: PrivateMemory | None = None, wave_id: int = 0, *, memory_ranges=None):
    if private_memory is not None: private_memory.validate_wave(wave_id)
    self.wave_id = wave_id
    super().__init__(fiber_count, layout, constant_buf, check_range, private_memory, lane_capacity=layout.wave_size, memory_ranges=memory_ranges)
    WaveControl.__init__(self, fiber_count, layout.wave_size)

  @functools.cached_property
  def private_offsets(self) -> np.ndarray:
    assert self.private_memory is not None
    return np.asarray(self.private_memory.lane_offset(np.arange(self.lane_capacity, dtype=np.intp), self.wave_id))

class BatchState(ExecutionState):
  """A lane array containing complete workgroups, with explicit hardware-wave boundaries."""
  def __init__(self, batch: BatchLayout, layout: RegisterLayout, constant_buf: Buffer | None = None, check_range=None,
               private_memory: PrivateMemory | None = None, *, memory_ranges=None):
    self.batch = batch
    super().__init__(batch.lane_capacity, layout, constant_buf, check_range, private_memory,
                     lane_capacity=batch.lane_capacity, memory_ranges=memory_ranges)
    self.reset_batch(batch.group_capacity)

  def reset_batch(self, group_count: int):
    if not 1 <= group_count <= self.batch.group_capacity: raise ValueError('workgroup count exceeds batch capacity')
    self.fiber_count = group_count * self.batch.group_size
    self.waves = tuple(WaveControl(min(self.wave_size, self.batch.group_size - first), self.wave_size, group + first)
                       for group in range(0, self.fiber_count, self.batch.group_size)
                       for first in range(0, self.batch.group_size, self.wave_size))
    self.active_bits = self.predicate_bits = (1 << self.fiber_count) - 1

  @property
  def done(self): return all(wave.done for wave in self.waves)

  @functools.cached_property
  def private_offsets(self) -> np.ndarray:
    assert self.private_memory is not None
    lanes = np.arange(self.lane_capacity, dtype=np.intp)
    local = lanes % self.batch.group_size
    waves_per_group = (self.batch.group_size + self.wave_size - 1) // self.wave_size
    fibers = local % self.wave_size
    waves = lanes // self.batch.group_size * waves_per_group + local // self.wave_size
    return np.asarray(self.private_memory.lane_offset(fibers, waves))

  def local_addresses(self, offsets: np.ndarray, size: int, fibers: np.ndarray, local_memory: Buffer) -> np.ndarray:
    if np.any(offsets < 0) or np.any(offsets + size > self.batch.local_memory_stride): raise ValueError('access is outside local memory')
    offsets = offsets + fibers // self.batch.group_size * self.batch.local_memory_stride
    return (offsets + local_memory._buf).astype(np.uint64)

def local_identifiers(local_size: tuple[int, int, int], first: int, count: int) -> tuple[array, array, array]:
  x, y, z = local_size
  indices = np.arange(first, first + count, dtype=np.uint32)
  return (array('I', (indices % x).tobytes()), array('I', (indices // x % y).tobytes()), array('I', (indices // (x * y) % z).tobytes()))

@dataclass
class DispatchedWorkgroup:
  workgroup_id: tuple[int, int, int]
  waves: tuple[WaveState, ...]
  local_memory: Buffer
  local_id_register: int | None = None
  workgroup_id_register: int | None = None
  local_ids: tuple[tuple[array, array, array], ...] = ()

  @classmethod
  def create(cls, dispatch: Dispatch, check_range=None, memory_ranges=None) -> 'DispatchedWorkgroup':
    local_x, local_y, local_z = dispatch.local_size
    size, wave_size = local_x * local_y * local_z, dispatch.shader.layout.wave_size
    local_memory = Buffer('CPU', max(dispatch.shader.local_memory_size, 1), dtypes.uint8).ensure_allocated()
    waves, local_ids = [], []
    for wave_id, first in enumerate(range(0, size, wave_size)):
      wave = WaveState(min(wave_size, size - first), dispatch.shader.layout, dispatch.constant_buf,
                       check_range=check_range, private_memory=dispatch.shader.private_memory, wave_id=wave_id, memory_ranges=memory_ranges)
      waves.append(wave)
      if dispatch.shader.local_id_register is not None:
        local_ids.append(local_identifiers(dispatch.local_size, first, wave.fiber_count))
    return cls(workgroup_id=(0, 0, 0), waves=tuple(waves), local_memory=local_memory,
               local_id_register=dispatch.shader.local_id_register, workgroup_id_register=dispatch.shader.workgroup_id_register,
               local_ids=tuple(local_ids))

  def execute_at(self, workgroup_id: tuple[int, int, int], program: 'IR3Program') -> None:
    self.workgroup_id = workgroup_id
    ctypes.memset(self.local_memory._buf, 0, self.local_memory.nbytes)
    for wave_id, wave in enumerate(self.waves):
      wave.reset()
      if self.local_id_register is not None:
        for component, values in enumerate(self.local_ids[wave_id]):
          wave.write_fibers(IR3Register('r', self.local_id_register, component), values)
      if self.workgroup_id_register is not None:
        for component in range(3):
          values = array('I', [workgroup_id[component]]) * wave.fiber_count
          wave.write_fibers(IR3Register('r', self.workgroup_id_register, component), values)
    self.execute(program)

  def execute_batch(self, workgroup_ids: tuple[tuple[int, int, int], ...], program: 'IR3Program') -> None:
    if len(workgroup_ids) != 1: raise ValueError('a dispatched workgroup executes exactly one group')
    self.execute_at(workgroup_ids[0], program)

  def execute(self, program: 'IR3Program'):
    program.execute(self.waves, self.local_memory)

@dataclass
class WorkgroupBatch:
  state: BatchState
  local_memory: Buffer
  local_id_register: int | None
  workgroup_id_register: int | None
  local_ids: tuple[array, array, array] | None

  @classmethod
  def create(cls, dispatch: Dispatch, batch: BatchLayout, check_range=None, memory_ranges=None) -> 'WorkgroupBatch':
    if batch.local_size != dispatch.local_size or batch.local_memory_stride != max(dispatch.shader.local_memory_size, 1):
      raise ValueError('batch layout disagrees with dispatch')
    local_memory = Buffer('CPU', batch.local_memory_stride * batch.group_capacity, dtypes.uint8).ensure_allocated()
    state = BatchState(batch, dispatch.shader.layout, dispatch.constant_buf, check_range, dispatch.shader.private_memory, memory_ranges=memory_ranges)
    return cls(state=state, local_memory=local_memory,
               local_id_register=dispatch.shader.local_id_register, workgroup_id_register=dispatch.shader.workgroup_id_register,
               local_ids=local_identifiers(batch.local_size, 0, batch.lane_capacity) if dispatch.shader.local_id_register is not None else None)

  def execute_batch(self, workgroup_ids: tuple[tuple[int, int, int], ...], program: 'IR3Program') -> None:
    state = self.state
    state.reset_batch(len(workgroup_ids))
    ctypes.memset(self.local_memory._buf, 0, self.local_memory.nbytes)
    if self.local_ids is not None and self.local_id_register is not None:
      for component, values in enumerate(self.local_ids):
        state.write_fibers(IR3Register('r', self.local_id_register, component), values[:state.fiber_count])
    if self.workgroup_id_register is not None:
      for component in range(3):
        group_values = np.repeat(np.asarray([group[component] for group in workgroup_ids], dtype=np.uint32), state.batch.group_size)
        state.write_fibers(IR3Register('r', self.workgroup_id_register, component), array('I', group_values.tobytes()))
    program.execute(state, self.local_memory)

class IR3Program:
  def __init__(self, instructions):
    self.instructions = tuple(instructions)
    self._binders: dict[int, InstructionBinder] = {}
    self._controls: dict[int, ControlOperation] = {}

  @staticmethod
  @functools.cache
  def from_binary(code: bytes):
    return IR3Program(decode_ir3(code))

  def runner(self, wave, instruction: IR3Instruction):
    key = id(instruction)
    if key not in wave._instruction_bindings:
      if key not in self._binders: self._binders[key] = prepare_instruction(instruction)
      wave._instruction_bindings[key] = instruction, self._binders[key](wave)
    return wave._instruction_bindings[key][1]

  def control(self, instruction: IR3Instruction) -> ControlOperation:
    key = id(instruction)
    if key not in self._controls: self._controls[key] = prepare_control(instruction)
    return self._controls[key]

  @np.errstate(all='ignore')
  def execute(self, state: WaveState | BatchState | tuple[WaveState, ...], local_memory: Buffer | None = None,
              stop_at_barrier: bool = False) -> int | None:
    # Separate register allocations cannot share an array operation, even at the same PC.
    stores: tuple[ExecutionState, ...]
    waves: tuple[WaveControl, ...]
    if isinstance(state, BatchState):
      stores, waves = (state,), state.waves
      owners = (0,) * len(waves)
      waves_per_group = (state.batch.group_size + state.wave_size - 1) // state.wave_size
    else:
      stores = waves = state if isinstance(state, tuple) else (state,)
      owners, waves_per_group = tuple(range(len(waves))), len(waves)
    if stop_at_barrier and len(waves) != 1: raise ValueError('stop_at_barrier requires one wave')
    barriers: dict[int, int] = {}
    ready: dict[tuple[int, int], list[int]] = {}
    for i, wave in enumerate(waves):
      if not wave.done: ready.setdefault((wave.pc, owners[i]), []).append(i)
    count = len(self.instructions)
    while ready:
      pc, owner = key = min(ready)
      if not 0 <= pc < count: raise ValueError('IR3 instruction stream has no end')
      selected, registers = ready.pop(key), stores[owner]
      instruction = self.instructions[pc]
      if instruction.jp:
        for i in selected: waves[i].enter(instruction)
      if instruction.category in (0, 7):
        operation, condition = self.control(instruction), control_condition(instruction, registers)
        for i in selected:
          wave = waves[i]
          wave.pc = operation(wave, count, (condition >> wave.first) & ((1 << wave.fiber_count) - 1))
          if instruction.bitset == 'bar': barriers[i] = pc
          elif not wave.done: ready.setdefault((wave.pc, owners[i]), []).append(i)
        if stop_at_barrier and barriers: return pc
        for first in {i // waves_per_group * waves_per_group for i in barriers}:
          group = range(first, first + waves_per_group)
          if any(waves[i].done for i in group): raise NotImplementedError('divergent workgroup barrier is not implemented')
          if all(i in barriers for i in group):
            if len({barriers[i] for i in group}) != 1: raise NotImplementedError('workgroup waves did not reach the same IR3 barrier')
            for i in group:
              del barriers[i]
              ready.setdefault((waves[i].pc, owners[i]), []).append(i)
      else:
        if isinstance(registers, BatchState):
          registers.active_bits = sum((waves[i].active_bits & waves[i].predicate_bits) << waves[i].first for i in selected)
        # Advance a straight-line run locally; publish its position at a boundary or fault.
        try:
          while pc < count:
            instruction = self.instructions[pc]
            if instruction.category in (0, 7) or instruction.jp and pc != key[0]: break
            pc = self.runner(registers, instruction)(local_memory, pc, count)
        finally:
          for i in selected: waves[i].pc = pc
        ready.setdefault((pc, owner), []).extend(selected)
    if barriers: raise NotImplementedError('divergent workgroup barrier is not implemented')
    return None

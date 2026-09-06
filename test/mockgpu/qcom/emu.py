import contextlib, ctypes, functools, sys
from array import array
from collections.abc import Callable
from dataclasses import dataclass, replace
from types import MappingProxyType

from tinygrad import dtypes
from tinygrad.codegen import to_program
from tinygrad.device import Buffer, BufferSpec, Device
from tinygrad.engine.realize import get_runtime
from tinygrad.helpers import Context
from tinygrad.runtime.autogen import mesa
from tinygrad.uop.ops import AddrSpace, KernelInfo, Ops, UOp
from test.mockgpu.qcom.ir3 import IR3Instruction, IR3Register, IR3Source, decode_ir3

_BINARY_OPS = {
  'add.u': Ops.ADD,
  'add.f': Ops.ADD,
  'mul.f': Ops.MUL,
  'and.b': Ops.AND,
  'or.b': Ops.OR,
  'xor.b': Ops.XOR,
  'shl.b': Ops.SHL,
  'shr.b': Ops.SHR,
  'ashr.b': Ops.SHR,
}

_SFU_OPS = {
  'exp2': Ops.EXP2, 'hexp2': Ops.EXP2, 'log2': Ops.LOG2, 'hlog2': Ops.LOG2, 'sin': Ops.SIN,
  'sqrt': Ops.SQRT, 'rcp': Ops.RECIPROCAL,
}
_HOST_ADDRESS_SPACE_SIZE = 1 << 48  # UOp arena for absolute host pointers, not an A630 address-width claim.
_REGISTER_COMPONENTS = {'r': 64 * 4, 'hr': 64 * 4, 'p': 4, 'c': 256 * 4}
# a6xx.xml:a6xx_sp_xs_pvt_mem_size reserves 128 fiber positions per wave;
# freedreno_devices.py's GPUId(630) sets fibers_per_sp to 128 * 16.
_PRIVATE_FIBERS = 128
_PRIVATE_WAVES = 16

# Shared control storage: PC, pending joins, then two u64 words per fiber mask.
_CONTROL_PC, _CONTROL_PENDING, _CONTROL_ACTIVE, _CONTROL_PARKED = 0, 1, 2, 4

@dataclass(frozen=True)
class PrivateMemory:
  """The byte-addressed A6xx private-memory permutation for one SP."""
  base: int
  per_item: int
  per_sp: int
  per_wave: bool

  def __post_init__(self):
    if type(self.base) is not int or self.base <= 0:
      raise ValueError(f'invalid private memory base {self.base!r}')
    if type(self.per_item) is not int or self.per_item <= 0:
      raise ValueError(f'invalid private memory per-item size {self.per_item!r}')
    if type(self.per_sp) is not int or self.per_sp <= 0:
      raise ValueError(f'invalid private memory per-SP size {self.per_sp!r}')
    if type(self.per_wave) is not bool:
      raise ValueError(f'invalid private memory layout flag {self.per_wave!r}')
    if self.base + self.per_sp > 1 << 64:
      raise ValueError('private memory range exceeds 64-bit address space')

  @staticmethod
  def validate_fiber(fiber: int):
    if type(fiber) is not int or not 0 <= fiber < _PRIVATE_FIBERS:
      raise ValueError(f'invalid private memory fiber {fiber!r}')

  @staticmethod
  def validate_wave(wave_id: int):
    if type(wave_id) is not int or not 0 <= wave_id < _PRIVATE_WAVES:
      raise ValueError(f'invalid private memory wave {wave_id!r}')

  def relative_offset(self, offset: int | UOp, fiber: int | UOp, wave_id: int) -> int | UOp:
    """Map a logical byte offset to the physical byte offset in the SP backing."""
    self.validate_wave(wave_id)
    if isinstance(fiber, int): self.validate_fiber(fiber)

    # The native path only runs after the host has rejected negative logical
    # offsets, so unsigned bit decomposition agrees with the host path here.
    if isinstance(offset, UOp) or isinstance(fiber, UOp):
      if not isinstance(offset, UOp): offset = UOp.const(offset & 0xffffffffffffffff, dtypes.uint64)
      else: offset = offset.cast(dtypes.uint64)
      if not isinstance(fiber, UOp): fiber = UOp.const(fiber, dtypes.uint64)
      else: fiber = fiber.cast(dtypes.uint64)

    if self.per_wave:
      return ((offset & 3) + fiber * 4 + (offset >> 2) * (_PRIVATE_FIBERS * 4) +
              wave_id * self.per_item * _PRIVATE_FIBERS)
    return offset + self.per_item * ((fiber & 3) + 4 * (wave_id + _PRIVATE_WAVES * (fiber >> 2)))

  def validate_access(self, offset: int, count: int, fiber: int, wave_id: int):
    """Validate one enabled instruction access before its native runner call."""
    self.validate_fiber(fiber)
    self.validate_wave(wave_id)
    if type(offset) is not int or type(count) is not int or count <= 0:
      raise ValueError(f'invalid private memory access offset={offset!r} count={count!r}')
    if not 0 <= offset or offset + count > self.per_item:
      raise ValueError('private memory access is outside per-item memory')
    # Mesa commit 55ac28954e6f works around this uncharacterized per-wave crossing.
    if self.per_wave and (offset & 3) + count > 4:
      raise NotImplementedError('per-wave private access crosses a dword')
    physical = self.relative_offset(offset, fiber, wave_id)
    if not 0 <= physical or physical + count > self.per_sp:
      raise ValueError('private memory access is outside per-SP memory')

  @functools.cached_property
  def buffer(self) -> Buffer:
    # This is a borrowed view: the backing allocation remains externally owned.
    return Buffer('CPU', self.per_sp, dtypes.uint8, options=BufferSpec(external_ptr=self.base)).ensure_allocated()

@dataclass(frozen=True)
class RegisterLayout:
  wave_size: int
  mergedregs: bool = False
  constant_demotion: bool = False

  def __post_init__(self):
    if self.wave_size not in (64, 128): raise ValueError(f'invalid A6xx wave size {self.wave_size}')

  @functools.cached_property
  def buffer_specs(self):
    if self.mergedregs:
      specs = {'gpr': (dtypes.uint16, 2 * _REGISTER_COMPONENTS['r'] * self.wave_size)}
    else:
      specs = {
        'r': (dtypes.uint32, _REGISTER_COMPONENTS['r'] * self.wave_size),
        'hr': (dtypes.uint16, _REGISTER_COMPONENTS['hr'] * self.wave_size),
      }
    specs['p'] = (dtypes.uint32, _REGISTER_COMPONENTS['p'] * self.wave_size)
    specs['c'] = (dtypes.uint32, _REGISTER_COMPONENTS['c'])
    return MappingProxyType(specs)

  def location(self, register: IR3Register) -> tuple[str, int, int]:
    """Register bank, first cell, and cell count; independent of host array layout."""
    kind, number, component = register.kind, register.number, register.component
    if kind not in ('r', 'hr', 'p', 'c', 'hc'): raise ValueError(f'invalid register kind {kind}')
    if not isinstance(component, int) or not 0 <= component < 4: raise ValueError(f'invalid register component {component}')
    limit = _REGISTER_COMPONENTS['c' if kind == 'hc' else kind] // 4
    if kind == 'hc' and not self.constant_demotion: limit *= 2
    if not isinstance(number, int) or not 0 <= number < limit or kind in ('r', 'hr') and number in (61, 62):
      raise ValueError(f'invalid {kind} register number {number}')
    flat = number * 4 + component
    if kind in ('c', 'hc'): return 'c', flat // 2 if kind == 'hc' and not self.constant_demotion else flat, 1
    parts = 2 if self.mergedregs and kind == 'r' else 1
    buffer = 'gpr' if self.mergedregs and kind in ('r', 'hr') else kind
    return buffer, flat * parts, parts

class WaveState:
  def __init__(self, fiber_count: int, layout: RegisterLayout, constant_buf: Buffer | None = None, check_range=None,
               private_memory: PrivateMemory | None = None, wave_id: int = 0):
    if not 0 < fiber_count <= layout.wave_size:
      raise ValueError(f'invalid fiber count {fiber_count}')
    if private_memory is not None: private_memory.validate_wave(wave_id)
    if constant_buf is not None:
      expected_dtype, expected_size = layout.buffer_specs['c']
      if constant_buf.dtype != expected_dtype or constant_buf.size != expected_size:
        raise ValueError('invalid constant buffer layout')

    self.fiber_count = fiber_count
    self.layout = layout
    self.check_range = check_range
    self.private_memory = private_memory
    self.wave_id = wave_id
    self.control_buf = Buffer('CPU', _CONTROL_PARKED, dtypes.uint64).ensure_allocated()
    self._control = self.control_buf.as_memoryview(force_zero_copy=True).cast('Q')
    self._control.cast('B')[:] = bytes(self.control_buf.nbytes)
    self.pc = 0
    self.active = [True] * fiber_count
    self.predicate_mask: list[bool] | None = None
    self.predicate_inverted = False
    self.done = False
    self.bound_runners: dict[tuple, Callable[[], object]] = {}
    self.memory_ranges: Buffer | None = None

    # Borrow dispatch constants; allocate the rest for this wave.
    self.buffers: dict[str, Buffer] = {}
    for kind, (dtype, size) in layout.buffer_specs.items():
      if kind == 'c' and constant_buf is not None:
        self.buffers[kind] = constant_buf
      else:
        self.buffers[kind] = Buffer('CPU', size, dtype).ensure_allocated()

    # Python and UOp runners access the same bytes, not copies.
    self._views: dict[str, memoryview] = {}
    for kind, buffer in self.buffers.items():
      raw_bytes = buffer.as_memoryview(force_zero_copy=True)
      if buffer.dtype == dtypes.uint16: self._views[kind] = raw_bytes.cast('H')  # unsigned 16-bit words
      else: self._views[kind] = raw_bytes.cast('I')  # unsigned 32-bit words
    if constant_buf is not None: self._views['c'] = self._views['c'].toreadonly()

    # One mask byte per lane for the UOp runner.
    self.active_buf = Buffer('CPU', layout.wave_size, dtypes.uint8).ensure_allocated()
    self._active = self.active_buf.as_memoryview(force_zero_copy=True).cast('B')
    self._prepared_mask: tuple | None = None
    self._enabled: tuple[bool, ...] = ()

  @property
  def wave_size(self): return self.layout.wave_size

  @functools.cached_property
  def fault_buf(self): return Buffer('CPU', 2, dtypes.uint64).ensure_allocated()

  def reserve_control(self, instruction_count: int):
    size = _CONTROL_PARKED + 2 * instruction_count
    if size <= self.control_buf.size: return
    buffer = Buffer('CPU', size, dtypes.uint64).ensure_allocated()
    view = buffer.as_memoryview(force_zero_copy=True)
    view[:] = bytes(buffer.nbytes)
    view[:self.control_buf.nbytes] = self._control.cast('B')
    self.control_buf, self._control = buffer, view.cast('Q')

  def _read_mask(self, offset: int) -> list[bool]:
    mask = self._control[offset] | self._control[offset + 1] << 64
    if mask == 0: return [False] * self.fiber_count
    if mask == (1 << self.fiber_count) - 1: return [True] * self.fiber_count
    return [bool(mask >> fiber & 1) for fiber in range(self.fiber_count)]

  def _write_mask(self, offset: int, enabled: list[bool]):
    mask = sum(int(active) << fiber for fiber, active in enumerate(enabled))
    self._control[offset], self._control[offset + 1] = mask & dtypes.uint64.max, mask >> 64

  @property
  def pc(self) -> int: return self._control[_CONTROL_PC]
  @pc.setter
  def pc(self, value: int): self._control[_CONTROL_PC] = value

  @property
  def active(self) -> list[bool]: return self._read_mask(_CONTROL_ACTIVE)
  @active.setter
  def active(self, enabled: list[bool]): self._write_mask(_CONTROL_ACTIVE, enabled)

  @property
  def parked(self) -> list[tuple[int, list[bool]]]:
    return [((offset - _CONTROL_PARKED) // 2, self._read_mask(offset))
            for offset in range(_CONTROL_PARKED, len(self._control), 2) if self._control[offset] or self._control[offset + 1]]

  def _park(self, pc: int, mask: list[bool]):
    self.reserve_control(pc + 1)
    offset = _CONTROL_PARKED + 2 * pc
    previous = self._read_mask(offset)
    if any(mask) and not any(previous): self._control[_CONTROL_PENDING] += 1
    self._write_mask(offset, [left or right for left, right in zip(previous, mask, strict=True)])

  @property
  def mergedregs(self): return self.layout.mergedregs

  @functools.cached_property
  def mad_scratch(self) -> Buffer:
    return Buffer('CPU', self.fiber_count, dtypes.float32).ensure_allocated()

  @functools.cached_property
  def global_bounds_buf(self) -> Buffer:
    return Buffer('CPU', 2, dtypes.uint64).ensure_allocated()

  @functools.cached_property
  def global_bounds(self) -> memoryview:
    return self.global_bounds_buf.as_memoryview(force_zero_copy=True).cast('Q')

  def _host_location(self, register: IR3Register, fiber: int):
    if register.kind not in ('r', 'hr', 'p'): raise ValueError(f'invalid per-fiber register kind {register.kind}')
    if not 0 <= fiber < self.fiber_count: raise ValueError(f'invalid fiber {fiber}')
    buffer, cell, parts = self.layout.location(register)
    return self._views[buffer], cell * self.wave_size + fiber, parts

  def read_register(self, register: IR3Register, fiber: int) -> int:
    view, index, parts = self._host_location(register, fiber)
    return view[index] | (view[index + self.wave_size] << 16 if parts == 2 else 0)

  def write_register(self, register: IR3Register, fiber: int, value: int):
    view, index, parts = self._host_location(register, fiber)
    view[index] = int(bool(value)) if register.kind == 'p' else value & ((1 << (8 * view.itemsize)) - 1)
    if parts == 2: view[index + self.wave_size] = value >> 16 & 0xffff

  def write_fibers(self, register: IR3Register, values: array):
    """Load one full-register component across all live fibers."""
    if register.kind != 'r' or values.typecode != 'I' or len(values) != self.fiber_count:
      raise ValueError('fiber values must be one unsigned word per live fiber in a full register')
    view, index, parts = self._host_location(register, 0)
    if parts == 1:
      view[index:index + self.fiber_count] = values
    else:
      halves = memoryview(values).cast('B').cast('H')
      low = 0 if sys.byteorder == 'little' else 1
      view[index:index + self.fiber_count] = halves[low::2]
      view[index + self.wave_size:index + self.wave_size + self.fiber_count] = halves[1 - low::2]

  def read_c(self, register: IR3Register) -> int:
    if register.kind != 'c': raise ValueError(f'expected c register, got {register.kind}')
    buffer, index, _ = self.layout.location(register)
    return self._views[buffer][index]

  def load_c(self, register: IR3Register, value: int):
    if register.kind != 'c': raise ValueError(f'expected c register, got {register.kind}')
    buffer, index, _ = self.layout.location(register)
    view = self._views[buffer]
    view[index] = value & ((1 << (8 * view.itemsize)) - 1)

  def set_active(self, active: list[bool]):
    if len(active) != self.fiber_count:
      raise ValueError(f'active mask has {len(active)} fibers, expected {self.fiber_count}')
    self.active = list(active)

  def enabled_mask(self) -> list[bool]:
    if self.predicate_mask is None: return self.active
    return [active and (predicate != self.predicate_inverted)
            for active, predicate in zip(self.active, self.predicate_mask, strict=True)]

  def prepare_mask(self) -> tuple[bool, ...]:
    # The runner mask changes only with active fibers or predicate state, not with the PC.
    key = (self._control[_CONTROL_ACTIVE], self._control[_CONTROL_ACTIVE + 1],
           None if self.predicate_mask is None else tuple(self.predicate_mask), self.predicate_inverted)
    if key != self._prepared_mask:
      self._enabled = tuple(self.enabled_mask())
      self._active[:] = bytes(self._enabled) + bytes(self.wave_size - self.fiber_count)
      self._prepared_mask = key
    return self._enabled

  def read_predicate(self, register: IR3Register, inverted: bool = False) -> list[bool]:
    if register.kind != 'p': raise ValueError(f'expected predicate register, got {register}')
    kind, cell, _ = self.layout.location(register)
    offset = cell * self.wave_size
    values = self._views[kind][offset:offset + self.fiber_count]
    return [bool(value) != inverted for value in values]

  def predicate(self, inverted: bool):
    predicate = IR3Register('p', 0, 0)
    self.predicate_mask = self.read_predicate(predicate)
    self.predicate_inverted = inverted

  def end_predicate(self):
    self.predicate_mask = None
    self.predicate_inverted = False

  def enter(self, instruction: IR3Instruction):
    offset = _CONTROL_PARKED + 2 * self.pc
    if instruction.jp and offset < len(self._control) and (self._control[offset] or self._control[offset + 1]):
      for half in range(2):
        self._control[_CONTROL_ACTIVE + half] |= self._control[offset + half]
        self._control[offset + half] = 0
      self._control[_CONTROL_PENDING] -= 1

  def target(self, offset: int, instruction_count: int) -> int:
    target = self.pc + offset
    if not 0 <= target < instruction_count: raise ValueError(f'IR3 branch target {target} is outside the shader')
    return target

  def branch(self, target: int, condition: list[bool]) -> int:
    if len(condition) != self.fiber_count: raise ValueError('branch condition must cover every fiber')
    # Uniform branches change only the PC, not the active mask.
    if all(condition):
      return target if self._control[_CONTROL_ACTIVE] or self._control[_CONTROL_ACTIVE + 1] else self.pc + 1
    if not any(condition): return self.pc + 1
    active = self.active
    taken = [enabled and branch for enabled, branch in zip(active, condition, strict=True)]
    fallthrough = [enabled and not branch for enabled, branch in zip(active, condition, strict=True)]
    if any(taken) and any(fallthrough):
      if target <= self.pc: raise NotImplementedError('divergent backward brao is not implemented')
      self._park(target, taken)
      self.active = fallthrough
    elif any(taken):
      return target
    return self.pc + 1

@dataclass
class DispatchedWorkgroup:
  workgroup_id: tuple[int, int, int]
  waves: tuple[WaveState, ...]
  local_memory: Buffer

  def execute(self, program: 'IR3Program'):
    while not all(wave.done for wave in self.waves):
      barriers = []
      for wave in self.waves:
        if wave.done: continue
        barrier = program.execute(wave, self.local_memory, stop_at_barrier=len(self.waves) > 1)
        if barrier is not None: barriers.append(barrier)
      if barriers:
        if any(wave.done for wave in self.waves) or len(barriers) != len(self.waves) or len(set(barriers)) != 1:
          raise NotImplementedError('workgroup waves did not reach the same IR3 barrier')
      elif not all(wave.done for wave in self.waves):
        raise RuntimeError('IR3 wave stopped without reaching a barrier or end')

class _IR3UOpContext:
  def __init__(self, layout: RegisterLayout, fiber_count: int, register_kinds: tuple[str, ...],
               memory_space: str | None = None, local_memory_size: int = 0, volatile_scratch: bool = False,
               private_memory: PrivateMemory | None = None, wave_id: int = 0, range_count: int = 0):
    self.layout = layout
    self.fiber_count = fiber_count
    self.private_memory = private_memory
    self.wave_id = wave_id
    if memory_space == 'private':
      if private_memory is None: raise ValueError('private memory is not connected')
      private_memory.validate_wave(wave_id)
    specs = {kind: layout.buffer_specs[kind] for kind in register_kinds}
    specs['active'] = dtypes.uint8, layout.wave_size
    if volatile_scratch: specs['scratch'] = dtypes.float32, fiber_count
    memory_size = (_HOST_ADDRESS_SPACE_SIZE if memory_space == 'global' else
                   private_memory.per_sp if memory_space == 'private' and private_memory is not None else local_memory_size)
    if memory_space is not None: specs[memory_space] = dtypes.uint8, memory_size
    self.range_count = range_count
    if range_count:
      specs['ranges'] = dtypes.uint64, 2 * range_count
      specs['fault'] = dtypes.uint64, 2
    self.arguments = {name: UOp.param(slot, dtype, size, volatile=name == 'scratch')
                      for slot, (name, (dtype, size)) in enumerate(specs.items())}
    self.active = self.arguments['active']
    self.memory = self.arguments.get(memory_space) if memory_space is not None else None
    self.effect: UOp | None = None
    self.fiber = UOp.range(fiber_count, 0, dtype=dtypes.int)
    self.enabled = self.active.index(self.fiber).load().ne(0)
    self.instruction_pc = 0

  def check_global_address(self, base: UOp, offset: int, size: int) -> UOp:
    """Validate every active fiber before this instruction has any effects."""
    ranges, fault = self.arguments['ranges'], self.arguments['fault']
    if self.effect is not None:
      ranges, fault = ranges.after(self.effect), fault.after(self.effect)
    address = base + offset
    no_wrap = base >= -offset if offset < 0 else base <= 2**64 - 1 - offset
    no_wrap = no_wrap & (address <= 2**64 - 1 - size)

    # Find the last allocation starting at or before address, one index bit at a time.
    selected = UOp.const(0, dtypes.int)
    for bit in reversed(range((self.range_count - 1).bit_length())):
      candidate = selected + (1 << bit)
      candidate = (candidate < self.range_count).where(candidate, self.range_count - 1)
      selected = (ranges.index(candidate * 2).load() <= address).where(candidate, selected)
    within = (ranges.index(0).load() <= address) & (address + size <= ranges.index(selected * 2 + 1).load()) & no_wrap
    invalid = self.enabled & within.logical_not()
    checker = UOp.range(self.fiber_count, self.fiber.arg[0] + 1, dtype=dtypes.int)
    bad_fiber = invalid.where(self.fiber + 1, 0).substitute({self.fiber: checker}).reduce(checker, arg=Ops.MAX)
    failed = bad_fiber.ne(0)
    checked = UOp.group(fault.index(0).store(failed.where(self.instruction_pc + 1, fault.index(0).load()).cast(dtypes.uint64)),
                        fault.index(1).store(failed.where(bad_fiber.cast(dtypes.uint64), fault.index(1).load())))
    self.effect = checked
    self.enabled = self.active.index(self.fiber).load().ne(0) & fault.after(checked).index(0).load().eq(0)
    return address

  @property
  def scratch(self) -> UOp | None:
    buffer = self.arguments.get('scratch')
    return buffer.after(self.effect) if buffer is not None and self.effect is not None else buffer

  def load_register(self, buffer: UOp, cell: int) -> UOp:
    return buffer.index(cell * self.layout.wave_size + self.fiber).load()

  def register_location(self, register: IR3Register) -> tuple[UOp, int, int]:
    kind, cell, parts = self.layout.location(register)
    try: buffer = self.arguments[kind]
    except KeyError: raise ValueError(f'unsupported UOp register kind {register.kind}') from None
    # Every instruction accesses registers after the preceding instruction's effects.
    if self.effect is not None: buffer = buffer.after(self.effect)
    return buffer, cell, parts

  def read_register(self, register: IR3Register, floating: bool = False) -> UOp:
    buffer, cell, parts = self.register_location(register)
    if register.kind in ('c', 'hc'):
      value = buffer.index(cell).load()
    else:
      value = self.load_register(buffer, cell)

    # Merged r: combine this fiber's low and high halves.
    if parts == 2:
      low = value.cast(dtypes.uint32)
      high = self.load_register(buffer, cell + 1).cast(dtypes.uint32)
      return low | (high << 16)
    if register.kind != 'hc': return value

    # Packed hc: two half constants share one word.
    if not self.layout.constant_demotion:
      shift = (register.component & 1) * 16
      return (value >> shift).cast(dtypes.uint16)

    # Demoted hc: convert the full constant instead of unpacking it.
    if floating:
      full_float = value.bitcast(dtypes.float32)
      half_float = full_float.cast(dtypes.float16)
      return half_float.bitcast(dtypes.uint16)
    return value.cast(dtypes.uint16)

  def read_source(self, source: IR3Source, half: bool, floating: bool = False) -> UOp:
    bits = dtypes.uint16 if half else dtypes.uint32
    match source.value:
      case IR3Register(kind=kind) as register:
        if (kind in ('hr', 'hc')) != half or kind not in ('r', 'hr', 'c', 'hc'):
          raise ValueError(f'{register} disagrees with the encoded source width')
        return self.read_register(register, floating).cast(bits)
      case float(value): return UOp.const(value, dtypes.float16 if half else dtypes.float32).bitcast(bits)
      case int(value): return UOp.const(value & (0xffff if half else 0xffffffff), bits)
      case _: raise TypeError(f'invalid IR3 source {source.value!r}')

  def write_register(self, register: IR3Register, value: UOp) -> UOp:
    if register.kind not in ('r', 'hr', 'p'): raise ValueError(f'invalid destination register {register}')
    buffer, cell, parts = self.register_location(register)
    active = self.enabled
    index = cell * self.layout.wave_size + self.fiber
    if parts == 2:
      low_value = value.cast(dtypes.uint16)
      high_value = (value >> 16).cast(dtypes.uint16)
      if self.range_count:
        low_value = active.where(low_value, buffer.index(index).load())
        high_value = active.where(high_value, buffer.index(index + self.layout.wave_size).load())
      low = buffer.index(index.valid(active)).store(low_value)
      high_index = (index + self.layout.wave_size).valid(active)
      high = buffer.index(high_index).store(high_value)
      return UOp.sink(low, high)
    if self.range_count: value = active.where(value, buffer.index(index).load())
    return buffer.index(index.valid(active)).store(value)

  def load_bytes(self, address: UOp, count: int, active: UOp) -> UOp:
    if self.memory is None: raise RuntimeError('instruction memory is not connected')
    memory = self.memory.after(self.effect) if self.effect is not None else self.memory
    value = UOp.const(0, dtypes.uint32)
    for byte in range(count):
      index = (address + UOp.const(byte, dtypes.uint64)).valid(active)
      value = value | (memory.index(index).load().cast(dtypes.uint32) << UOp.const(byte * 8, dtypes.uint32))
    return value

  def store_bytes(self, address: UOp, value: UOp, count: int, active: UOp) -> list[UOp]:
    if self.memory is None: raise RuntimeError('instruction memory is not connected')
    memory = self.memory.after(self.effect) if self.effect is not None else self.memory
    return [memory.index((address + UOp.const(byte, dtypes.uint64)).valid(active)).store(
      (value >> UOp.const(byte * 8, dtypes.uint32)).cast(dtypes.uint8)) for byte in range(count)]

def _apply_float_modifiers(value: UOp, absolute: bool, negate: bool) -> UOp:
  if value.dtype == dtypes.float16:
    bit_dtype, sign_bit = dtypes.uint16, 0x8000
  elif value.dtype == dtypes.float32:
    bit_dtype, sign_bit = dtypes.uint32, 0x80000000
  else: raise ValueError(f'unsupported float modifier dtype {value.dtype}')

  bits = value.bitcast(bit_dtype)
  if absolute: bits = bits & UOp.const(sign_bit - 1, bit_dtype)
  if negate: bits = bits ^ UOp.const(sign_bit, bit_dtype)
  return bits.bitcast(value.dtype)

@functools.cache
def _compile_runner(sink: UOp):
  # Deep instruction dependencies make recursive tuple tie-breaking expensive; keep topological ordering.
  with Context(NOOPT=1, PROFILE=0, TUPLE_ORDER=0):
    program = to_program(sink, Device['CPU'].renderer)
    return get_runtime('CPU', program), program.arg.globals

@functools.cache
def _compile_instructions(layout: RegisterLayout, fiber_count: int, instructions: tuple[IR3Instruction, ...],
                          memory_space: str | None = None, local_memory_size: int = 0,
                          private_memory: PrivateMemory | None = None, wave_id: int = 0, name: str = 'ir3',
                          range_count: int = 0, instruction_pcs: tuple[int, ...] = ()):
  if not instructions: raise ValueError('cannot compile an empty instruction sequence')
  used_buffers = {layout.location(register)[0] for instruction in instructions for register in instruction.registers}
  register_kinds = tuple(kind for kind in layout.buffer_specs if kind in used_buffers)
  context = _IR3UOpContext(layout, fiber_count, register_kinds, memory_space, local_memory_size,
                            volatile_scratch=any(instruction.name == 'mad.f32' for instruction in instructions),
                            private_memory=private_memory, wave_id=wave_id, range_count=range_count)
  for index, instruction in enumerate(instructions):
    if range_count:
      # Finish the preceding wave-wide effects before checking the next address.
      # Arithmetic between accesses stays in one fiber loop.
      if instruction.memory is not None and context.effect is not None:
        context.effect = context.effect.end(context.fiber)
        context.fiber = UOp.range(fiber_count, index * 2, dtype=dtypes.int)
      context.instruction_pc = instruction_pcs[index]
      if instruction.memory is not None:
        fault = context.arguments['fault']
        if context.effect is not None: fault = fault.after(context.effect)
        context.enabled = context.active.index(context.fiber).load().ne(0) & fault.index(0).load().eq(0)
    context.effect = _compile_instruction(context, instruction)
  assert context.effect is not None
  sink = UOp.sink(context.effect.end(context.fiber), arg=KernelInfo(name=name)).rtag(1)
  runner, arg_slots = _compile_runner(sink)
  argument_names = tuple(context.arguments)
  return runner, tuple(argument_names[slot] for slot in arg_slots)

def _scalar_value(instruction: IR3Instruction, values: list[UOp]) -> UOp:
  """IR3 arithmetic on already-read values; no register or memory access."""
  name = instruction.name
  match name:
    case 'cmps.f' | 'cmps.u' | 'cmps.s':
      left, right = values
      match instruction.condition:
        case 'lt': return left < right
        case 'le': return (left < right) | left.eq(right)
        case 'gt': return right < left
        case 'ge': return (right < left) | left.eq(right)
        case 'eq': return left.eq(right)
        case 'ne': return left.ne(right)
        case _: raise ValueError(f'invalid comparison condition {instruction.condition}')
    case 'absneg.f': return values[0]  # Source modifiers have already applied abs/neg.
    case 'floor.f':
      value = values[0]
      truncated = value.alu(Ops.TRUNC)
      # Truncation rounds toward zero; negative fractions need one more step down.
      return (value < truncated).where(truncated - UOp.const(1.0, value.dtype), truncated)
    case 'max.f':
      left, right = values
      result = (left < right).where(right, left)
      zero = UOp.const(0.0, left.dtype)
      bits = dtypes.uint16 if left.dtype == dtypes.float16 else dtypes.uint32
      sign_bit = UOp.const(1 << (bits.bitsize - 1), bits)
      # Prefer +0 over -0, and a number over NaN.
      zero_bits = left.bitcast(bits) & right.bitcast(bits) & sign_bit
      result = (left.eq(zero) & right.eq(zero)).where(zero_bits.bitcast(left.dtype), result)
      return left.ne(left).where(right, right.ne(right).where(left, result))
    case 'mull.u':
      mask = UOp.const(0xffff, dtypes.uint32)
      return (values[0] & mask) * (values[1] & mask)
    case 'not.b': return values[0].alu(Ops.XOR, UOp.const(0xffffffff, dtypes.uint32))
    case 'min.u' | 'min.s': return (values[0] < values[1]).where(values[0], values[1])
    case 'max.u' | 'max.s': return (values[0] < values[1]).where(values[1], values[0])
    case 'shl.b' | 'shr.b' | 'ashr.b':
      value, amount = values
      amount = amount & UOp.const(31, dtypes.uint32)
      if name == 'ashr.b': value, amount = value.bitcast(dtypes.int32), amount.bitcast(dtypes.int32)
      return value.alu(_BINARY_OPS[name], amount).bitcast(dtypes.uint32)
    case 'absneg.s':
      source = instruction.srcs[0]
      bits = dtypes.uint16 if instruction.effective_src_half else dtypes.uint32
      mask = UOp.const(bits.max, dtypes.uint32)
      sign_bit = UOp.const(1 << (bits.bitsize - 1), dtypes.uint32)
      value = values[0] & mask
      if source.absolute:
        negated = (UOp.const(0, dtypes.uint32) - value) & mask
        value = (value & sign_bit).ne(0).where(negated, value)
      if source.negate: value = (UOp.const(0, dtypes.uint32) - value) & mask
      return value
    # Elementwise subtraction lowers to ADD/NEG; raw Ops.SUB has no LLVM lowering.
    case 'sub.u': return values[0] - values[1]
    case _: return values[0].alu(_BINARY_OPS[name], *values[1:])

def _compile_scalar_alu(context: _IR3UOpContext, instruction: IR3Instruction) -> UOp:
  name, dst, sources = instruction.name, instruction.dst, instruction.srcs

  source_count = 1 if name in ('not.b', 'absneg.f', 'absneg.s', 'floor.f') else 2
  if dst is None or len(sources) != source_count:
    raise ValueError(f'{name} requires one destination and {source_count} source operands')
  if dst.kind not in ('r', 'hr', 'p'):
    raise NotImplementedError(f'{name} requires a general-register destination')
  if instruction.sat:
    raise NotImplementedError(f'{name} value modifiers are not implemented')

  source_half = instruction.effective_src_half
  destination_half = dst.kind == 'hr'
  if dst.kind in ('r', 'hr') and instruction.dst_half is not None and instruction.dst_half != destination_half:
    raise ValueError(f'{name} destination register disagrees with the encoded destination width')
  destination_bits = dtypes.uint16 if destination_half else dtypes.uint32

  match name:
    case 'cmps.f' | 'cmps.u' | 'cmps.s':
      if name != 'cmps.f' and instruction.has_source_value_modifier():
        raise NotImplementedError(f'{name} value modifiers are not implemented')
      if instruction.condition not in ('lt', 'le', 'gt', 'ge', 'eq', 'ne'):
        raise ValueError(f'{name} requires a valid comparison condition')
      source_dtype = dtypes.uint16 if source_half else dtypes.uint32
      if name == 'cmps.f': source_dtype = dtypes.float16 if source_half else dtypes.float32
      elif name == 'cmps.s': source_dtype = dtypes.int16 if source_half else dtypes.int32
      values = []
      for source in sources:
        value = context.read_source(source, source_half, floating=name == 'cmps.f').bitcast(source_dtype)
        if name == 'cmps.f': value = _apply_float_modifiers(value, source.absolute, source.negate)
        else: value = value.cast(dtypes.int32 if name == 'cmps.s' else dtypes.uint32)
        values.append(value)
      # Comparisons write 0 or 1, including to general registers.
      result = _scalar_value(instruction, values).cast(destination_bits)
    case 'add.f' | 'max.f' | 'mul.f' | 'absneg.f' | 'floor.f':
      if dst.kind == 'p':
        raise NotImplementedError(f'{name} does not support a predicate destination')
      source_dtype = dtypes.float16 if source_half else dtypes.float32
      values = []
      for source in sources:
        value = context.read_source(source, source_half, floating=True).bitcast(source_dtype)
        value = _apply_float_modifiers(value, source.absolute, source.negate)
        values.append(value)
      result = _scalar_value(instruction, values)
      if source_half and not destination_half:
        # Keep the half-precision rounding before widening to a full register.
        rounded_bits = UOp.placeholder((context.fiber_count,), dtypes.uint16, slot=0, addrspace=AddrSpace.REG)
        rounding_store = rounded_bits.index(context.fiber).store(result.bitcast(dtypes.uint16))
        result = rounded_bits.after(rounding_store).index(context.fiber).load().bitcast(dtypes.float16)
      result = result.cast(dtypes.float16 if destination_half else dtypes.float32).bitcast(destination_bits)
    case 'add.u' | 'sub.u' | 'mull.u' | 'min.u' | 'max.u' | 'min.s' | 'max.s' | 'and.b' | 'or.b' | 'xor.b' | 'not.b':
      if dst.kind == 'p' and name not in ('and.b', 'or.b', 'xor.b'):
        raise NotImplementedError(f'{name} does not support a predicate destination')
      if name in ('mull.u', 'not.b') and dst.kind != 'r':
        raise NotImplementedError(f'{name} currently requires a full-register destination')
      if instruction.has_source_value_modifier():
        raise NotImplementedError(f'{name} value modifiers are not implemented')
      if name == 'not.b':
        operand = sources[0].value
        if not isinstance(operand, IR3Register) or operand.kind != 'r':
          raise NotImplementedError(f'{name} currently requires a full-register source')
      if name in ('min.s', 'max.s'):
        source_dtype = dtypes.int16 if source_half else dtypes.int32
        values = [context.read_source(source, source_half).bitcast(source_dtype).cast(dtypes.int32) for source in sources]
      else:
        values = [context.read_source(source, source_half).cast(dtypes.uint32) for source in sources]
      result = _scalar_value(instruction, values)
      if name in ('add.u', 'sub.u', 'and.b', 'or.b', 'xor.b'):
        result = result & UOp.const(0xffff if source_half else 0xffffffff, dtypes.uint32)
      if dst.kind == 'p': result = result.ne(UOp.const(0, dtypes.uint32))
      result = result.cast(destination_bits)
    case 'shl.b' | 'shr.b' | 'ashr.b':
      if dst.kind != 'r':
        raise NotImplementedError(f'{name} currently requires a full-register destination')
      if instruction.has_source_value_modifier():
        raise NotImplementedError(f'{name} value modifiers are not implemented')
      operand = sources[0].value
      if not isinstance(operand, IR3Register) or operand.kind != 'r':
        raise NotImplementedError(f'{name} currently requires a full-register source')
      shift_source = sources[1].value
      if not isinstance(shift_source, int) and not (isinstance(shift_source, IR3Register) and shift_source.kind == 'r'):
        raise NotImplementedError(f'{name} currently requires a full-register or immediate shift')
      values = [context.read_source(source, source_half).cast(dtypes.uint32) for source in sources]
      result = _scalar_value(instruction, values)
    case 'absneg.s':
      if dst.kind == 'p':
        raise NotImplementedError(f'{name} does not support a predicate destination')
      values = [context.read_source(sources[0], source_half).cast(dtypes.uint32)]
      result = _scalar_value(instruction, values)
      if source_half and not destination_half:
        # Interpret the 16-bit result as signed before widening.
        result = result.cast(dtypes.uint16).bitcast(dtypes.int16).cast(dtypes.int32).bitcast(dtypes.uint32)
      result = result.cast(destination_bits)
    case _: raise NotImplementedError(f'unsupported scalar ALU instruction {name}')
  return context.write_register(dst, result)

def _compile_sfu(context: _IR3UOpContext, instruction: IR3Instruction) -> UOp:
  name, dst, sources = instruction.name, instruction.dst, instruction.srcs
  if name not in _SFU_OPS:
    raise NotImplementedError(f'unsupported Cat4 SFU instruction {name}')
  if dst is None or len(sources) != 1:
    raise ValueError(f'{name} requires one destination and one source operand')
  if dst.kind not in ('r', 'hr'):
    raise NotImplementedError(f'{name} requires a general-register destination')
  if instruction.sat or instruction.ul:
    raise NotImplementedError(f'{name} value modifiers are not implemented')

  source_half = instruction.effective_src_half
  destination_half = dst.kind == 'hr'
  if instruction.dst_half is not None and instruction.dst_half != destination_half:
    raise ValueError(f'{name} destination register disagrees with the encoded destination width')
  source_dtype = dtypes.float16 if source_half else dtypes.float32
  destination_bits = dtypes.uint16 if destination_half else dtypes.uint32
  source = sources[0]
  value = context.read_source(source, source_half, floating=True).bitcast(source_dtype)
  value = _apply_float_modifiers(value, source.absolute, source.negate)
  result = value.alu(_SFU_OPS[name])

  # Round at source precision before converting the destination.
  if source_half and not destination_half:
    rounded_bits = UOp.placeholder((context.fiber_count,), dtypes.uint16, slot=0, addrspace=AddrSpace.REG)
    rounding_store = rounded_bits.index(context.fiber).store(result.bitcast(dtypes.uint16))
    result = rounded_bits.after(rounding_store).index(context.fiber).load().bitcast(dtypes.float16)
  result = result.cast(dtypes.float16 if destination_half else dtypes.float32).bitcast(destination_bits)
  return context.write_register(dst, result)

def _compile_ternary_alu(context: _IR3UOpContext, instruction: IR3Instruction) -> UOp:
  name, dst, sources = instruction.name, instruction.dst, instruction.srcs
  if name not in ('shrg', 'mad.f32', 'madsh.m16', 'sel.b16', 'sel.b32'):
    raise NotImplementedError(f'unsupported ternary ALU instruction {name}')
  if dst is None or len(sources) != 3:
    raise ValueError(f'{name} requires one destination and three sources')
  if dst.kind not in ('r', 'hr'):
    raise NotImplementedError(f'{name} currently requires a general-register destination')
  if instruction.dst_half is not None and instruction.dst_half != (dst.kind == 'hr'):
    raise ValueError(f'{name} destination register disagrees with the encoded destination width')
  if name != 'mad.f32' and (instruction.sat or instruction.has_source_value_modifier()):
    raise NotImplementedError(f'{name} value modifiers are not implemented')

  source_half = instruction.effective_src_half
  match name:
    case 'mad.f32':
      if source_half:
        raise ValueError('mad.f32 requires full-precision sources')
      left, right, addend = (_apply_float_modifiers(context.read_source(source, False, floating=True).bitcast(dtypes.float32),
                                                   source.absolute, source.negate) for source in sources)
      product = left * right
      # Round the product before adding; do not fuse the two operations.
      if context.scratch is None: raise RuntimeError('mad.f32 scratch is not connected')
      product_store = context.scratch.index(context.fiber).store(product)
      rounded_product = context.scratch.after(product_store).index(context.fiber).load()
      result = rounded_product + addend
      if instruction.sat:
        zero, one = UOp.const(0.0, dtypes.float32), UOp.const(1.0, dtypes.float32)
        result = (result < zero).where(zero, (result > one).where(one, result))
      result = result.cast(dtypes.float16).bitcast(dtypes.uint16) if dst.kind == 'hr' else result.bitcast(dtypes.uint32)
    case 'madsh.m16':
      if dst.kind != 'r':
        raise NotImplementedError(f'{name} currently requires a full-register destination')
      low, high, addend = (context.read_source(source, source_half).cast(dtypes.uint32) for source in sources)
      low = low & UOp.const(0xffff, dtypes.uint32)
      high = (high >> UOp.const(16, dtypes.uint32)) & UOp.const(0xffff, dtypes.uint32)
      result = ((low * high) << UOp.const(16, dtypes.uint32)) + addend
      result = result.cast(dtypes.uint32)
    case 'sel.b16' | 'sel.b32':
      if name == 'sel.b16' and dst.kind != 'hr':
        raise NotImplementedError('sel.b16 requires a half-register destination')
      if name == 'sel.b32' and dst.kind != 'r':
        raise NotImplementedError(f'{name} currently requires a full-register destination')
      true_value, condition, false_value = (context.read_source(source, source_half).cast(dtypes.uint32) for source in sources)
      result = condition.ne(UOp.const(0, dtypes.uint32)).where(true_value, false_value)
      result = result.cast(dtypes.uint16 if dst.kind == 'hr' else dtypes.uint32)
    case 'shrg':
      amount, value, fill = (context.read_source(source, source_half).cast(dtypes.uint32) for source in sources)
      result_dtype = dtypes.uint16 if dst.kind == 'hr' else dtypes.uint32
      value = value & UOp.const(result_dtype.max, dtypes.uint32)
      amount = amount & UOp.const(result_dtype.bitsize - 1, dtypes.uint32)
      result = (value >> amount) | fill
      result = result.cast(result_dtype)
    case _: raise AssertionError(name)
  return context.write_register(dst, result)

def _compile_move(context: _IR3UOpContext, instruction: IR3Instruction) -> UOp:
  name, destinations, sources = instruction.name, instruction.dsts, instruction.srcs
  prefix = name.partition('.')[0]
  count = {'swz': 2, 'gat': 4, 'sct': 4}.get(prefix, 1)
  if count == 1 and len(destinations) > 1: raise ValueError(f'{name} has multiple destinations')
  if len(destinations) != count or len(sources) != count:
    raise NotImplementedError(f'{name} requires {count} destinations and {count} sources')
  conversion = instruction.src_type, instruction.dst_type

  if type(instruction.rounding) is not int or instruction.rounding not in (mesa.ROUND_ZERO, mesa.ROUND_EVEN):
    raise NotImplementedError(f'{name} rounding mode {instruction.rounding} is not implemented')
  if instruction.rounding == mesa.ROUND_EVEN and conversion not in ((mesa.TYPE_F32, mesa.TYPE_F16), (mesa.TYPE_U16, mesa.TYPE_F16)):
    raise NotImplementedError(f'{name} rounding mode {instruction.rounding} is not implemented')

  destination_kind = 'hr' if instruction.dst_type in (mesa.TYPE_U8, mesa.TYPE_U16, mesa.TYPE_F16, mesa.TYPE_S16) else 'r'
  if any(destination.kind != destination_kind for destination in destinations):
    raise NotImplementedError(f'{name} requires {destination_kind} destinations')
  # SS changes scheduling, not values, in this synchronous executor.
  if instruction.sat or instruction.ul or instruction.has_source_value_modifier():
    raise NotImplementedError(f'{name} modifiers are not implemented')

  values = []
  for source in sources:
    if instruction.src_type in (mesa.TYPE_U8, mesa.TYPE_U16) and instruction.src_type != instruction.dst_type:
      if not isinstance(source.value, IR3Register) or source.value.kind not in ('hr', 'hc'):
        raise NotImplementedError(f'{name} requires one half register or half constant source')
    match conversion:
      case (mesa.TYPE_F16, mesa.TYPE_F32):
        source_value = context.read_source(source, True, floating=True)
        value = source_value.bitcast(dtypes.float16).cast(dtypes.float32).bitcast(dtypes.uint32)
      case (mesa.TYPE_F32, mesa.TYPE_F16):
        source_value = context.read_source(source, False, floating=True).bitcast(dtypes.float32)
        rounded = source_value.cast(dtypes.float16)
        if instruction.rounding == mesa.ROUND_EVEN:
          value = rounded.bitcast(dtypes.uint16)
        else:
          source_magnitude = (source_value.bitcast(dtypes.uint32) & UOp.const(0x7fffffff, dtypes.uint32)).bitcast(dtypes.float32)
          rounded_bits = rounded.bitcast(dtypes.uint16)
          rounded_magnitude = rounded_bits & UOp.const(0x7fff, dtypes.uint16)
          # Cat1 ROUND_ZERO corrects native nearest conversion by one half ULP.
          overshot = rounded_magnitude.bitcast(dtypes.float16).cast(dtypes.float32) > source_magnitude
          value = (rounded_magnitude - overshot.cast(dtypes.uint16)) | (rounded_bits & UOp.const(0x8000, dtypes.uint16))
      case (mesa.TYPE_S16, mesa.TYPE_F32):
        value = context.read_source(source, True).bitcast(dtypes.int16).cast(dtypes.float32).bitcast(dtypes.uint32)
      # Same-type moves reuse our half-slot copy; U8 upper bits are not specified by the sources.
      case (mesa.TYPE_U8, mesa.TYPE_U8) | (mesa.TYPE_U16, mesa.TYPE_U16): value = context.read_source(source, True)
      case (mesa.TYPE_U32, mesa.TYPE_U32): value = context.read_source(source, False)
      case (mesa.TYPE_U8, mesa.TYPE_S16) | (mesa.TYPE_U8, mesa.TYPE_S32):
        # Cat1 has no S8 type: U8 -> signed destination sign-extends the low byte.
        byte = (context.read_source(source, True) & UOp.const(0xff, dtypes.uint16)).cast(dtypes.int8)
        signed_dtype = dtypes.int16 if conversion == (mesa.TYPE_U8, mesa.TYPE_S16) else dtypes.int32
        bits_dtype = dtypes.uint16 if conversion == (mesa.TYPE_U8, mesa.TYPE_S16) else dtypes.uint32
        value = byte.cast(signed_dtype).bitcast(bits_dtype)
      case (mesa.TYPE_U16, mesa.TYPE_F16):
        source_value = context.read_source(source, True)
        rounded = source_value.cast(dtypes.float16)
        if instruction.rounding == mesa.ROUND_EVEN:
          value = rounded.bitcast(dtypes.uint16)
        else:
          # Compare as f32 so half overflow still rounds toward zero.
          overshot = rounded.cast(dtypes.float32) > source_value.cast(dtypes.float32)
          value = rounded.bitcast(dtypes.uint16) - overshot.cast(dtypes.uint16)
      case (mesa.TYPE_U16, mesa.TYPE_S32): value = context.read_source(source, True).cast(dtypes.uint32)
      case (mesa.TYPE_U16, mesa.TYPE_F32): value = context.read_source(source, True).cast(dtypes.float32).bitcast(dtypes.uint32)
      case (mesa.TYPE_F32, mesa.TYPE_S32):
        if not isinstance(source.value, IR3Register) or source.value.kind not in ('r', 'c'):
          raise NotImplementedError('cov.f32s32 requires one full register or constant source')
        value = context.read_source(source, False).bitcast(dtypes.float32).cast(dtypes.int32).bitcast(dtypes.uint32)
      case (mesa.TYPE_S32, mesa.TYPE_F32):
        signed = context.read_source(source, False).bitcast(dtypes.int32)
        rounded = signed.cast(dtypes.float32)
        # Cat1 ROUND_ZERO corrects the native nearest cast; int64 holds +2**31.
        signed64 = signed.cast(dtypes.int64)
        rounded64 = rounded.cast(dtypes.int64)
        signed_magnitude = (signed64 < 0).where(-signed64, signed64)
        rounded_magnitude = (rounded64 < 0).where(-rounded64, rounded64)
        overshot = rounded_magnitude > signed_magnitude
        rounded_bits = rounded.bitcast(dtypes.uint32)
        value = rounded_bits - overshot.cast(dtypes.uint32)
      case _: raise NotImplementedError(f'unsupported Cat1 instruction {name}')
    values.append(value)

  if count == 1: return context.write_register(destinations[0], values[0])

  # Cat1 multi moves are architecturally parallel: all converted source
  # values must be captured before any destination alias is overwritten.
  temporary = UOp.placeholder((len(values) * context.fiber_count,), dtypes.uint32, slot=0, addrspace=AddrSpace.REG)
  read_stores = [temporary.index(index * context.fiber_count + context.fiber).store(value.cast(dtypes.uint32))
                 for index, value in enumerate(values)]
  read_phase = UOp.group(*read_stores)
  outputs = [temporary.after(read_phase).index(index * context.fiber_count + context.fiber).load().cast(
               dtypes.uint16 if destination_kind == 'hr' else dtypes.uint32)
             for index in range(len(destinations))]
  return UOp.sink(*(context.write_register(destination, value) for destination, value in zip(destinations, outputs, strict=True)))

def _compile_memory(context: _IR3UOpContext, instruction: IR3Instruction) -> UOp:
  if instruction.memory is None: raise ValueError(f'{instruction.name} has no memory operands')
  operands = instruction.memory

  # Register address -> byte offset -> memory-space address.
  base = context.read_register(operands.address).cast(dtypes.uint64)
  if instruction.memory_space == 'global':
    high = context.read_register(_offset_register(operands.address, 1)).cast(dtypes.uint64)
    base = base | (high << UOp.const(32, dtypes.uint64))
  if instruction.memory_space == 'global' and context.range_count:
    base = context.check_global_address(base, operands.offset, operands.components * operands.element_bytes)
  else:
    base = base + UOp.const(operands.offset & 0xffffffffffffffff, dtypes.uint64)
  if instruction.memory_space == 'private':
    if context.private_memory is None: raise RuntimeError('private memory is not connected')
    mapped = context.private_memory.relative_offset(base, context.fiber, context.wave_id)
    if not isinstance(mapped, UOp): raise AssertionError('private UOp address did not remain symbolic')
    base = mapped
  active = context.enabled

  if instruction.dst is not None:
    register = instruction.dst
  else:
    if operands.value is None: raise ValueError(f'{instruction.name} store has no value register')
    register = operands.value

  stores = []
  for component in range(operands.components):
    component_register = _offset_register(register, component)
    byte_address = base + UOp.const(component * operands.element_bytes, dtypes.uint64)
    if instruction.dst is not None:
      value = context.load_bytes(byte_address, operands.element_bytes, active)
      if operands.element_bytes < 4: value = value.cast(dtypes.uint16)
      # LLVM masked stores also need the old value to preserve inactive fibers.
      value = active.where(value, context.read_register(component_register))
      stores.append(context.write_register(component_register, value))
    else:
      value = context.read_register(component_register)
      stores.extend(context.store_bytes(byte_address, value, operands.element_bytes, active))
  return UOp.sink(*stores)

def _compile_instruction(context: _IR3UOpContext, instruction: IR3Instruction) -> UOp:
  match instruction.category:
    case 1: return _compile_move(context, instruction)
    case 2: return _compile_scalar_alu(context, instruction)
    case 3: return _compile_ternary_alu(context, instruction)
    case 4: return _compile_sfu(context, instruction)
    case 6: return _compile_memory(context, instruction)
    case _: raise NotImplementedError(f'unsupported IR3 category {instruction.category}')

def _offset_register(register: IR3Register, offset: int) -> IR3Register:
  flat_component = register.component + offset
  return IR3Register(register.kind, register.number + flat_component // 4, flat_component % 4)

@functools.cache
def _expand_repeat(instruction: IR3Instruction) -> tuple[IR3Instruction, ...]:
  expanded = []
  for offset in range(instruction.repeat + 1):
    dsts = tuple(_offset_register(destination, offset) for destination in instruction.dsts)
    srcs = tuple(replace(source, value=_offset_register(source.value, offset) if source.repeat and
                         isinstance(source.value, IR3Register) else source.value, repeat=False) for source in instruction.srcs)
    expanded.append(replace(instruction, dsts=dsts, srcs=srcs, repeat=0))
  return tuple(expanded)

def _run_runner(runner, argument_names: tuple[str, ...], state: WaveState, local_memory: Buffer | None):
  # Code is shared across waves; bound pointers belong only to this wave and memory backing.
  key = (runner, argument_names, local_memory if 'local' in argument_names else None)
  if key in state.bound_runners:
    state.bound_runners[key]()
    return
  from tinygrad.runtime.ops_cpu import CPUProgram
  arguments = []
  for name in argument_names:
    match name:
      case 'active': arguments.append(state.active_buf._buf)
      case 'scratch': arguments.append(state.mad_scratch._buf)
      case 'bounds': arguments.append(state.global_bounds_buf._buf)
      case 'ranges':
        assert state.memory_ranges is not None
        arguments.append(state.memory_ranges._buf)
      case 'fault': arguments.append(state.fault_buf._buf)
      case 'global': arguments.append(_global_memory_buffer()._buf)
      case 'local':
        if local_memory is None: raise RuntimeError('local memory is not connected')
        arguments.append(local_memory._buf)
      case 'private':
        if state.private_memory is None: raise RuntimeError('private memory is not connected')
        arguments.append(state.private_memory.buffer._buf)
      case _: arguments.append(state.buffers[name]._buf)
  if isinstance(runner, CPUProgram) and not runner.lvp and not runner.runtimevars:
    # These UOp bodies take pointers only. Bind the native ABI once, not at every IR3 loop iteration.
    call = functools.partial(runner.fxn, *(ctypes.c_uint64(buffer.va_addr) for buffer in arguments))
  else:
    call = functools.partial(runner, *arguments)
  state.bound_runners[key] = call
  call()

@functools.cache
def _get_global_bounds_runner(layout: RegisterLayout, fiber_count: int, address: IR3Register):
  kind = layout.location(address)[0]
  context = _IR3UOpContext(layout, fiber_count, (kind,))
  output = UOp.param(2, dtypes.uint64, 2)
  # The fiber dependency keeps accumulator loads inside the loop.
  initial = UOp.group(*(output.index(i).store(UOp.const(value, dtypes.uint64))
                        for i, value in enumerate((2**64 - 1, 0))))
  accum = output.after(initial, context.fiber)
  low = context.read_register(address).cast(dtypes.uint64)
  high = context.read_register(_offset_register(address, 1)).cast(dtypes.uint64)
  base = low | (high << 32)
  enabled = context.active.index(context.fiber).load().ne(0)
  minimum, maximum = (accum.index(i).load() for i in range(2))
  values = (
    enabled.where((base < minimum).where(base, minimum), minimum),
    enabled.where((maximum < base).where(base, maximum), maximum),
  )
  store = UOp.group(*(accum.index(i).store(value) for i, value in enumerate(values)))
  sink = UOp.sink(store.end(context.fiber), arg=KernelInfo(name='ir3_global_bounds')).rtag(1)
  runner, arg_slots = _compile_runner(sink)
  return runner, arg_slots, kind

class IR3Program:
  def __init__(self, instructions):
    self.instructions = tuple(instructions)
    self.compiled_blocks = {}

  @staticmethod
  @functools.cache
  def from_binary(code: bytes):
    return IR3Program(decode_ir3(code))

  def _get_block(self, wave: WaveState, local_memory: Buffer | None):
    start, layout, fiber_count = wave.pc, wave.layout, wave.fiber_count
    memory_space = self.instructions[start].memory_space
    range_count = wave.memory_ranges.size // 2 if wave.memory_ranges is not None else 0
    if range_count and memory_space in (None, 'global'): memory_space = 'global'
    else: range_count = 0
    local_memory_size = local_memory.size if memory_space == 'local' and local_memory is not None else 0
    private_memory = wave.private_memory if memory_space == 'private' else None
    wave_id = wave.wave_id if private_memory is not None else 0
    key = (start, layout, fiber_count, local_memory_size, private_memory, wave_id, range_count)
    if key in self.compiled_blocks: return self.compiled_blocks[key]

    first = self.instructions[start]
    if first.memory is not None and first.repeat and not range_count:
      for register in first.registers: layout.location(register)
      # A repeated load can overwrite its own address. Check each repetition after the previous one runs.
      blocks = tuple((*_compile_instructions(layout, fiber_count, (expanded,), memory_space=memory_space,
                      local_memory_size=local_memory_size, private_memory=private_memory, wave_id=wave_id), expanded)
                     for expanded in _expand_repeat(first))
      self.compiled_blocks[key] = blocks, 1
      return self.compiled_blocks[key]

    block_length = 0
    expanded_instructions: list[IR3Instruction] = []
    instruction_pcs = []
    for index in range(start, len(self.instructions)):
      instruction = self.instructions[index]
      if index != start and instruction.jp: break
      if range_count:
        if instruction.name == 'nop':
          block_length += 1
          continue
        if instruction.memory is not None:
          if instruction.category != 6 or instruction.memory_space != 'global': break
        elif instruction.category not in (1, 2, 3, 4): break
      elif index == start:
        if instruction.memory is not None:
          if instruction.category != 6 or instruction.repeat != 0: break
        elif instruction.category not in (1, 2, 3, 4): break
      elif instruction.category not in (1, 2, 3, 4) or instruction.memory is not None: break
      for register in instruction.registers: layout.location(register)
      expanded = _expand_repeat(instruction)
      expanded_instructions.extend(expanded)
      instruction_pcs.extend([index] * len(expanded))
      block_length += 1
    assert block_length

    runner, argument_names = _compile_instructions(layout, fiber_count, tuple(expanded_instructions),
                                                   memory_space=memory_space, local_memory_size=local_memory_size,
                                                   private_memory=private_memory, wave_id=wave_id,
                                                   name=f'ir3_block_{start}', range_count=range_count,
                                                   instruction_pcs=tuple(instruction_pcs))
    self.compiled_blocks[key] = ((runner, argument_names, first),), block_length
    return self.compiled_blocks[key]

  def execute(self, wave: WaveState, local_memory: Buffer | None = None, stop_at_barrier: bool = False) -> int | None:
    wave.reserve_control(len(self.instructions))
    while wave.pc < len(self.instructions):
      instruction = self.instructions[wave.pc]
      wave.enter(instruction)
      memory_block = instruction.category == 6 and instruction.memory is not None
      alu_block = instruction.category in (1, 2, 3, 4) and instruction.memory is None
      if memory_block or alu_block:
        blocks, block_length = self._get_block(wave, local_memory)
        enabled = wave.prepare_mask()
        for runner, argument_names, first in blocks:
          checked = 'fault' in argument_names
          if checked:
            wave.fault_buf.as_memoryview(force_zero_copy=True).cast('B')[:] = bytes(wave.fault_buf.nbytes)
          elif first.memory is not None: _check_memory(wave, first, enabled, local_memory)
          _run_runner(runner, argument_names, wave, local_memory)
          if checked:
            fault_pc, fault_fiber = wave.fault_buf.as_memoryview(force_zero_copy=True).cast('Q')
            if fault_pc:
              wave.pc = fault_pc - 1
              operands = self.instructions[wave.pc].memory
              assert operands is not None
              fiber = fault_fiber - 1
              address = wave.read_register(operands.address, fiber) | wave.read_register(_offset_register(operands.address, 1), fiber) << 32
              raise ValueError(f'invalid global memory access at PC {wave.pc}, fiber {fiber}: {address + operands.offset:#x}')
        wave.pc += block_length
        continue

      next_pc = wave.pc + 1
      match instruction.name:
        case 'end':
          if wave.parked: raise ValueError('IR3 shader ended with unresolved divergent fibers')
          wave.done = True
          wave.pc = next_pc
          return None
        case 'nop': pass
        case 'jump':
          if len(instruction.srcs) != 1 or not isinstance(instruction.srcs[0].value, int):
            raise ValueError('jump requires one immediate offset')
          next_pc = wave.target(instruction.srcs[0].value, len(self.instructions))
          # Run the earliest skipped join before continuing to the jump target.
          if wave._control[_CONTROL_PENDING]:
            for join_pc, mask in wave.parked:
              if wave.pc < join_pc < next_pc:
                wave._park(next_pc, wave.active)
                wave.active = mask
                wave._write_mask(_CONTROL_PARKED + 2 * join_pc, [False] * wave.fiber_count)
                wave._control[_CONTROL_PENDING] -= 1
                next_pc = join_pc
                break
        case 'bar.g':
          if not all(wave.enabled_mask()) or wave.parked:
            raise NotImplementedError('divergent workgroup barrier is not implemented')
          if stop_at_barrier:
            barrier_pc = wave.pc
            wave.pc = next_pc
            return barrier_pc
        case 'predt' | 'predf':
          wave.predicate(instruction.name == 'predf')
        case 'prede':
          wave.end_predicate()
        case 'br':
          if len(instruction.srcs) != 2: raise ValueError('br requires one predicate and one offset')
          predicate, offset = instruction.srcs
          if not isinstance(predicate.value, IR3Register) or predicate.value.kind != 'p' or not isinstance(offset.value, int):
            raise ValueError('invalid br operands')
          condition = wave.read_predicate(predicate.value, predicate.negate)
          next_pc = wave.branch(wave.target(offset.value, len(self.instructions)), condition)
        case 'brao':
          if len(instruction.srcs) != 3: raise ValueError('brao requires two predicates and one offset')
          first, second, offset = instruction.srcs
          if not isinstance(first.value, IR3Register) or first.value.kind != 'p' or \
             not isinstance(second.value, IR3Register) or second.value.kind != 'p' or not isinstance(offset.value, int):
            raise ValueError('invalid brao operands')
          first_mask = wave.read_predicate(first.value, first.negate)
          second_mask = wave.read_predicate(second.value, second.negate)
          condition = [first or second for first, second in zip(first_mask, second_mask, strict=True)]
          next_pc = wave.branch(wave.target(offset.value, len(self.instructions)), condition)
        case _:
          raise NotImplementedError(f'unsupported IR3 instruction {instruction.name}')
      wave.pc = next_pc
    raise ValueError('IR3 instruction stream has no end')

@functools.cache
def _global_memory_buffer() -> Buffer:
  return Buffer('CPU', _HOST_ADDRESS_SPACE_SIZE, dtypes.uint8, options=BufferSpec(external_ptr=0)).ensure_allocated()

def _check_global_memory(state: WaveState, expanded: IR3Instruction, enabled: list[bool] | tuple[bool, ...]):
  if not any(enabled): return
  operands = expanded.memory
  assert operands is not None
  access_size = operands.components * operands.element_bytes
  runner, arg_slots, kind = _get_global_bounds_runner(state.layout, state.fiber_count, operands.address)
  names = (kind, 'active', 'bounds')
  _run_runner(runner, tuple(names[slot] for slot in arg_slots), state, None)
  minimum, maximum = state.global_bounds
  # Add the shared signed offset in Python, where overflow cannot wrap.
  minimum, maximum = minimum + operands.offset, maximum + operands.offset
  # Most waves access one allocation. Validate that envelope in one call;
  # scattered accesses crossing allocation boundaries still need per-fiber checks.
  if 0 <= minimum <= maximum <= 2**64 - access_size:
    try:
      state.check_range(minimum, maximum - minimum + access_size)
      return
    except ValueError: pass

  address_view, address_index, address_parts = state._host_location(operands.address, 0)
  high_view, high_index, high_parts = state._host_location(_offset_register(operands.address, 1), 0)
  for fiber, active in enumerate(enabled):
    if not active: continue
    low = address_view[address_index + fiber]
    if address_parts == 2: low |= address_view[address_index + state.wave_size + fiber] << 16
    high = high_view[high_index + fiber]
    if high_parts == 2: high |= high_view[high_index + state.wave_size + fiber] << 16
    base = low | high << 32
    try:
      if not 0 <= base + operands.offset <= 2**64 - access_size: raise ValueError('global address exceeds 64-bit address space')
      state.check_range(base + operands.offset, access_size)
    except ValueError as error:
      raise ValueError(f'{expanded.name} fiber {fiber} uses invalid address from {operands.address}: '
                       f'low={low:#x}, high={high:#x}, offset={operands.offset:#x}, mergedregs={state.mergedregs}; '
                       f'{expanded!r}') from error

def _check_memory(state: WaveState, expanded: IR3Instruction, enabled: list[bool] | tuple[bool, ...], local_memory: Buffer | None):
  operands = expanded.memory
  assert operands is not None
  if expanded.memory_space == 'global' and state.check_range is not None:
    _check_global_memory(state, expanded, enabled)
  if expanded.memory_space == 'local':
    if local_memory is None: raise RuntimeError('local memory is not connected')
    address_view, address_index, address_parts = state._host_location(operands.address, 0)
    access_size = operands.components * operands.element_bytes
    for fiber, active in enumerate(enabled):
      if not active: continue
      start = address_view[address_index + fiber]
      if address_parts == 2: start |= address_view[address_index + state.wave_size + fiber] << 16
      start += operands.offset
      if start < 0 or start + access_size > local_memory.size:
        raise ValueError(f'{expanded.name} access is outside local memory')
  if expanded.memory_space == 'private':
    if state.private_memory is None: raise RuntimeError('private memory is not connected')
    if state.check_range is not None and any(enabled):
      state.check_range(state.private_memory.base, state.private_memory.per_sp)
    address_view, address_index, address_parts = state._host_location(operands.address, 0)
    access_size = operands.components * operands.element_bytes
    for fiber, active in enumerate(enabled):
      if not active: continue
      offset = address_view[address_index + fiber]
      if address_parts == 2: offset |= address_view[address_index + state.wave_size + fiber] << 16
      offset += operands.offset
      try: state.private_memory.validate_access(offset, access_size, fiber, state.wave_id)
      except (NotImplementedError, ValueError) as error:
        raise type(error)(f'{expanded.name} fiber {fiber} uses invalid private address from {operands.address}: '
                         f'offset={offset:#x}, wave={state.wave_id}, mergedregs={state.mergedregs}; {error}; {expanded!r}') from error

@dataclass(frozen=True)
class Dispatch:
  code: bytes
  workgroup_count: tuple[int, int, int]
  local_size: tuple[int, int, int]
  layout: RegisterLayout
  constants: tuple[int, ...] = ()
  local_id_register: int | None = None
  workgroup_id_register: int | None = None
  workgroup_size_constant: int | None = None
  local_memory_size: int = 32 * 1024
  private_memory: PrivateMemory | None = None

  def __post_init__(self):
    if len(self.local_size) != 3 or any(size <= 0 for size in self.local_size): raise ValueError(f'invalid local size {self.local_size}')
    if len(self.workgroup_count) != 3 or any(count < 0 for count in self.workgroup_count):
      raise ValueError(f'invalid workgroup count {self.workgroup_count}')
    if len(self.constants) > _REGISTER_COMPONENTS['c']: raise ValueError(f'too many IR3 constant words {len(self.constants)}')
    if self.local_memory_size < 0: raise ValueError(f'invalid local memory size {self.local_memory_size}')
    if self.private_memory is not None: self.private_memory.validate_wave(0)
    if self.workgroup_size_constant is not None and not 0 <= self.workgroup_size_constant <= _REGISTER_COMPONENTS['c'] - 3:
      raise ValueError(f'invalid workgroup-size constant {self.workgroup_size_constant}')
    for register in (self.local_id_register, self.workgroup_id_register):
      if register is not None: self.layout.location(IR3Register('r', register, 0))

  @functools.cached_property
  def program(self) -> IR3Program: return IR3Program.from_binary(self.code)

  @functools.cached_property
  def constant_buf(self) -> Buffer:
    dtype, count = self.layout.buffer_specs['c']
    buffer = Buffer('CPU', count, dtype).ensure_allocated()
    raw = buffer.as_memoryview(force_zero_copy=True)
    raw[:] = bytes(raw.nbytes)
    words = raw.cast('I')
    for index, value in enumerate(self.constants): words[index] = value & 0xffffffff
    if self.workgroup_size_constant is not None:
      for offset, value in enumerate(self.local_size): words[self.workgroup_size_constant + offset] = value & 0xffffffff
    return buffer

def execute_dispatch(dispatch: Dispatch, check_range=None) -> None:
  # Freeze allocation lifetimes for native accesses; plain callbacks retain host validation.
  pin = check_range.pin() if hasattr(check_range, 'pin') else contextlib.nullcontext(None)
  with pin as allocations:
    ranges = None
    if allocations is not None:
      # Prefix maximum ends also handle duplicate or nested borrowed mappings.
      entries: list[int] = []
      end = 0
      for start, stop in sorted(allocations):
        end = max(end, stop)
        entries.extend((start, end))
      if not entries: entries = [0, 0]  # Empty address space: every nonempty access faults.
      # Reuse compiled code while the number of live allocations changes within a capacity bucket.
      capacity = 1 << (len(entries) // 2 - 1).bit_length()
      entries.extend([2**64 - 1, 0] * (capacity - len(entries) // 2))
      ranges = Buffer('CPU', len(entries), dtypes.uint64).ensure_allocated()
      ranges.as_memoryview(force_zero_copy=True).cast('Q')[:] = array('Q', entries)
    _execute_workgroups(dispatch, check_range, ranges)

def _execute_workgroups(dispatch: Dispatch, check_range, ranges: Buffer | None) -> None:
  program, constant_buf = dispatch.program, dispatch.constant_buf
  local_x, local_y, local_z = dispatch.local_size
  workgroup_size = local_x * local_y * local_z
  wave_size = dispatch.layout.wave_size
  # Local IDs repeat unchanged in every workgroup. Prepare each wave's three component vectors once.
  local_ids = []
  if dispatch.local_id_register is not None:
    for first_fiber in range(0, workgroup_size, wave_size):
      indices = range(first_fiber, min(first_fiber + wave_size, workgroup_size))
      local_ids.append((array('I', (i % local_x for i in indices)),
                        array('I', (i // local_x % local_y for i in indices)),
                        array('I', (i // (local_x * local_y) for i in indices))))
  for z in range(dispatch.workgroup_count[2]):
    for y in range(dispatch.workgroup_count[1]):
      for x in range(dispatch.workgroup_count[0]):
        local_memory = Buffer('CPU', max(dispatch.local_memory_size, 1), dtypes.uint8).ensure_allocated()
        waves = []
        # Model one SP (SP0); serialized workgroups reuse its local wave slots.
        for wave_id, first_fiber in enumerate(range(0, workgroup_size, wave_size)):
          wave = WaveState(min(wave_size, workgroup_size - first_fiber), dispatch.layout, constant_buf,
                           check_range=check_range, private_memory=dispatch.private_memory, wave_id=wave_id)
          wave.memory_ranges = ranges
          if dispatch.local_id_register is not None:
            for component, values in enumerate(local_ids[wave_id]):
              wave.write_fibers(IR3Register('r', dispatch.local_id_register, component), values)
          if dispatch.workgroup_id_register is not None:
            for component, value in enumerate((x, y, z)):
              wave.write_fibers(IR3Register('r', dispatch.workgroup_id_register, component), array('I', [value]) * wave.fiber_count)
          waves.append(wave)

        workgroup = DispatchedWorkgroup((x, y, z), tuple(waves), local_memory)
        workgroup.execute(program)

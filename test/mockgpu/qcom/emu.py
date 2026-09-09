import contextlib, ctypes, functools, struct, threading
from concurrent.futures import ThreadPoolExecutor

from array import array
from dataclasses import dataclass, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
  from tinygrad.runtime.ops_cpu import CPUProgram

from tinygrad import dtypes
from tinygrad.codegen import to_program
from tinygrad.device import Buffer, BufferSpec, Device
from tinygrad.engine.realize import get_runtime
from tinygrad.helpers import Context, NUM_CPU_THREADS
from tinygrad.renderer.cstyle import ClangRenderer
from tinygrad.runtime.autogen import mesa
from tinygrad.uop.ops import AddrSpace, AxisType, KernelInfo, Ops, UOp
from test.mockgpu.qcom.ir3 import IR3Instruction, IR3Register, IR3Source, decode_ir3

_compile_lock = threading.RLock()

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
      specs = {'gpr': (dtypes.uint32, _REGISTER_COMPONENTS['r'] * self.wave_size)}
    else:
      specs = {
        'r': (dtypes.uint32, _REGISTER_COMPONENTS['r'] * self.wave_size),
        'hr': (dtypes.uint16, _REGISTER_COMPONENTS['hr'] * self.wave_size),
      }
    specs['p'] = (dtypes.uint32, _REGISTER_COMPONENTS['p'] * self.wave_size)
    specs['c'] = (dtypes.uint32, _REGISTER_COMPONENTS['c'])
    return MappingProxyType(specs)

  def location(self, register: IR3Register) -> tuple[str, int, int]:
    """Register bank, word index, and bit shift for a packed half register."""
    kind, number, component = register.kind, register.number, register.component
    if kind not in ('r', 'hr', 'p', 'c', 'hc'): raise ValueError(f'invalid register kind {kind}')
    if not isinstance(component, int) or not 0 <= component < 4: raise ValueError(f'invalid register component {component}')
    limit = _REGISTER_COMPONENTS['c' if kind == 'hc' else kind] // 4
    if kind == 'hc' and not self.constant_demotion: limit *= 2
    if not isinstance(number, int) or not 0 <= number < limit or kind in ('r', 'hr') and number in (61, 62):
      raise ValueError(f'invalid {kind} register number {number}')
    flat = number * 4 + component
    if kind in ('c', 'hc'): return 'c', flat // 2 if kind == 'hc' and not self.constant_demotion else flat, 0
    if self.mergedregs and kind in ('r', 'hr'):
      return 'gpr', flat // 2 if kind == 'hr' else flat, (flat % 2) * 16 if kind == 'hr' else 0
    return kind, flat, 0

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
  def program(self) -> 'IR3Program': return IR3Program.from_binary(self.code)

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

  def execute(self, check_range=None) -> None:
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

      program, constant_buf = self.program, self.constant_buf
      local_x, local_y, local_z = self.local_size
      workgroup_size = local_x * local_y * local_z
      wave_size = self.layout.wave_size
      # Local IDs repeat unchanged in every workgroup. Prepare each wave's three component vectors once.
      local_ids = []
      if self.local_id_register is not None:
        for first_fiber in range(0, workgroup_size, wave_size):
          indices = range(first_fiber, min(first_fiber + wave_size, workgroup_size))
          local_ids.append((array('I', (i % local_x for i in indices)),
                            array('I', (i // local_x % local_y for i in indices)),
                            array('I', (i // (local_x * local_y) for i in indices))))
      group_count = self.workgroup_count[0] * self.workgroup_count[1] * self.workgroup_count[2]
      wave_count = (workgroup_size + wave_size - 1) // wave_size
      worker_count = min(NUM_CPU_THREADS.value, max(1, group_count)) if allocations is not None else 1
      if self.private_memory is not None:
        worker_count = min(worker_count, max(1, _PRIVATE_WAVES // wave_count))
        while worker_count > 1 and self.private_memory.relative_offset(self.private_memory.per_item - 1,
            min(wave_size, workgroup_size) - 1, worker_count * wave_count - 1) >= self.private_memory.per_sp: worker_count -= 1
      workers = []
      for worker in range(worker_count):
        local_memory = Buffer('CPU', max(self.local_memory_size, 1), dtypes.uint8).ensure_allocated()
        waves = tuple(WaveState(min(wave_size, workgroup_size - first_fiber), self.layout, constant_buf,
                                check_range=check_range, private_memory=self.private_memory, wave_id=worker * wave_count + wave_id)
                      for wave_id, first_fiber in enumerate(range(0, workgroup_size, wave_size)))
        for wave in waves:
          wave.memory_ranges = ranges
          if self.private_memory is not None and allocations is not None:
            wave.private_owned = any(start <= self.private_memory.base and self.private_memory.base + self.private_memory.per_sp <= stop
                                     for start, stop in allocations)
        workers.append((local_memory, waves))
      def run(worker):
        local_memory, waves = workers[worker]
        for group in range(worker, group_count, worker_count):
          x = group % self.workgroup_count[0]
          y = group // self.workgroup_count[0] % self.workgroup_count[1]
          z = group // (self.workgroup_count[0] * self.workgroup_count[1])
          for wave_id, wave in enumerate(waves):
            wave.pc, wave.done = 0, False
            wave.active_bits = (1 << wave.fiber_count) - 1
            wave.parked.clear()
            wave.end_predicate()
            if self.local_id_register is not None:
              for component, values in enumerate(local_ids[wave_id]):
                wave.write_fibers(IR3Register('r', self.local_id_register, component), values)
            if self.workgroup_id_register is not None:
              for component, value in enumerate((x, y, z)):
                wave.write_fibers(IR3Register('r', self.workgroup_id_register, component), array('I', [value]) * wave.fiber_count)
          DispatchedWorkgroup((x, y, z), waves, local_memory).execute(program)

      if worker_count == 1: run(0)
      else:
        # Executor exit waits for every worker before pinned allocations can be released, including on faults.
        with ThreadPoolExecutor(worker_count) as pool: list(pool.map(run, range(worker_count)))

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
    self.pc = 0
    self.active_bits = (1 << fiber_count) - 1
    self.parked: dict[int, int] = {}  # Join PC -> waiting fiber bits.
    self.done = False
    self.bound_programs: dict[tuple, BoundProgram] = {}
    self.memory_ranges: Buffer | None = None
    self.private_owned: bool | None = None

    # Borrow dispatch constants; allocate the rest for this wave.
    self.buffers: dict[str, Buffer] = {}
    specs = dict(layout.buffer_specs, active=(dtypes.uint8, layout.wave_size), cursor=(dtypes.uint64, 8),
                 fault=(dtypes.uint64, 2), branch=(dtypes.uint64, layout.wave_size // 64))
    for kind, (dtype, size) in specs.items():
      if kind == 'c' and constant_buf is not None:
        self.buffers[kind] = constant_buf
      else:
        self.buffers[kind] = Buffer('CPU', size, dtype).ensure_allocated()

    # Python and UOp runners access the same bytes, not copies.
    formats: dict[int, Literal['B', 'H', 'I', 'Q']] = {1: 'B', 2: 'H', 4: 'I', 8: 'Q'}
    views = {kind: buffer.as_memoryview(force_zero_copy=True).cast(formats[buffer.dtype.itemsize]) for kind, buffer in self.buffers.items()}
    self._views = {kind: views[kind] for kind in layout.buffer_specs}
    if constant_buf is not None: self._views['c'] = self._views['c'].toreadonly()
    # Native code and Python share the wave's control words and active-lane bytes.
    self.cursor, self._active = views['cursor'], views['active']
    self.fault, self.branch_mask = views['fault'], views['branch']
    self.end_predicate()

  @property
  def wave_size(self): return self.layout.wave_size

  def _park(self, pc: int, bits: int):
    if bits: self.parked[pc] = self.parked.get(pc, 0) | bits

  @property
  def mergedregs(self): return self.layout.mergedregs

  def _host_location(self, register: IR3Register, fiber: int):
    if register.kind not in ('r', 'hr', 'p'): raise ValueError(f'invalid per-fiber register kind {register.kind}')
    if not 0 <= fiber < self.fiber_count: raise ValueError(f'invalid fiber {fiber}')
    buffer, cell, shift = self.layout.location(register)
    return self._views[buffer], cell * self.wave_size + fiber, shift

  def read_register(self, register: IR3Register, fiber: int) -> int:
    view, index, shift = self._host_location(register, fiber)
    return (view[index] >> shift) & (0xffff if register.kind == 'hr' else 0xffffffff)

  def write_register(self, register: IR3Register, fiber: int, value: int):
    view, index, shift = self._host_location(register, fiber)
    if register.kind == 'hr':
      view[index] = (view[index] & ~(0xffff << shift)) | ((value & 0xffff) << shift)
    else: view[index] = int(bool(value)) if register.kind == 'p' else value & 0xffffffff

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
    bits = self.active_bits & (self.cursor[6] | self.cursor[7] << 64)
    return [bool(bits >> fiber & 1) for fiber in range(self.fiber_count)]

  def prepare_mask(self) -> tuple[bool, ...]:
    enabled = tuple(self.enabled_mask())
    self._active[:] = bytes(enabled) + bytes(self.wave_size - self.fiber_count)
    return enabled

  def end_predicate(self):
    self.cursor[6:8] = array('Q', (2**64 - 1, 2**64 - 1))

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
    # Any forward edge crossing an outstanding join must resume that join first.
    for join_pc in sorted(self.parked):
      if self.pc < join_pc < target:
        self._park(target, self.active_bits)
        self.active_bits = self.parked.pop(join_pc)
        return join_pc
    return target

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

class IR3Program:
  def __init__(self, instructions):
    self.instructions = tuple(instructions)

  @staticmethod
  @functools.cache
  def from_binary(code: bytes):
    return IR3Program(decode_ir3(code))

  def execute(self, wave: WaveState, local_memory: Buffer | None = None, stop_at_barrier: bool = False) -> int | None:
    key = (self, local_memory, wave.private_memory, wave.wave_id, wave.memory_ranges)
    if key not in wave.bound_programs:
      with _compile_lock: wave.bound_programs[key] = BoundProgram(self.instructions, wave, local_memory)
    return wave.bound_programs[key].execute(stop_at_barrier)

class BoundProgram:
  """Wave-local pointers; instruction machine code is shared across waves."""
  HOST, BRANCH, FAULT, JUMP = range(4)
  def __init__(self, instructions: tuple[IR3Instruction, ...], wave: WaveState, local_memory: Buffer | None):
    self.instructions, self.wave, self.local_memory = instructions, wave, local_memory
    instruction_count = len(instructions)
    self.table = Buffer('CPU', (instruction_count + 1) * ctypes.sizeof(ProgramEntry) // 8, dtypes.uint64).ensure_allocated()
    ctypes.memset(self.table._buf.va_addr, 0, self.table.nbytes)
    self.entries = (ProgramEntry * (instruction_count + 1)).from_address(self.table._buf.va_addr)
    self.runners: list[InstructionRunner] = []
    self.host: set[int] = set()
    self.parked: set[int] = set()
    self.boundaries = {pc for pc, instruction in enumerate(instructions) if instruction.jp}
    self.boundaries.update(pc + instruction.srcs[-1].value for pc, instruction in enumerate(instructions)
                           if instruction.name in ('jump', 'br', 'brao') and instruction.srcs and isinstance(instruction.srcs[-1].value, int))
    runner, slots, self.noop = _get_program_runner(instruction_count, wave.wave_size)
    arguments = (self.table._buf, *(wave.buffers[name]._buf for name in ('cursor', 'branch', 'fault')))
    self.run_native = functools.partial(runner, *(arguments[slot] for slot in slots))

  def _get_runner(self, instruction: IR3Instruction, following: tuple[IR3Instruction, ...] = ()) -> 'InstructionRunner':
    wave, local_memory = self.wave, self.local_memory
    if following: return _get_region_runner(wave.layout, (instruction,) + following)
    memory_space = instruction.memory_space
    range_count = wave.memory_ranges.size // 2 if memory_space == 'global' and wave.memory_ranges is not None else 0
    local_size = local_memory.size if memory_space == 'local' and local_memory is not None else 0
    private = wave.private_memory if memory_space == 'private' else None
    wave_id = wave.wave_id if private is not None else 0
    return _get_instruction_runner(wave.layout, instruction, local_size, private, wave_id, range_count)

  def _prepare(self):
    wave, local_memory = self.wave, self.local_memory
    instruction = self.instructions[wave.pc]
    entry = self.entries[wave.pc]
    if instruction.name in ('br', 'brao'):
      offset = instruction.srcs[-1].value
      assert isinstance(offset, int)
      entry.target = wave.target(offset, len(self.instructions))
    memory_space = instruction.memory_space
    host_check = wave.check_range is not None and memory_space in ('global', 'private')
    if host_check and wave.memory_ranges is not None:
      # An inactive private access cannot validate its owner yet; keep checking it on the host.
      host_check = memory_space == 'private' and not any(wave.prepare_mask())
    if instruction.memory is not None and (instruction.repeat or host_check):
      self.host.add(wave.pc)
      return
    end = wave.pc + 1
    if instruction.category in (1, 2, 3, 4):
      while end < len(self.instructions) and end not in self.boundaries and self.instructions[end].category in (1, 2, 3, 4): end += 1
    run = self._get_runner(instruction, self.instructions[wave.pc + 1:end])
    arguments = _runner_arguments(run.argument_names, wave, local_memory, run.operands)
    if run.runner.lvp or run.runner.runtimevars:
      self.host.add(wave.pc)
      return
    if memory_space == 'private' and wave.check_range is not None:
      # Dispatch pins the allocation snapshot for this execution; a borrowed backing must belong to it.
      _check_private_owner(wave, wave.prepare_mask())
    entry.function, entry.checked = run.runner.addr, run.reports_memory_fault
    if instruction.name not in ('br', 'brao'): entry.target = wave.pc + run.length
    entry.arguments[:len(arguments)] = [argument.va_addr for argument in arguments]
    self.runners.append(run)
    # Publish only after all validation and argument binding have succeeded.
    entry.kind = ProgramEntry.BRANCH if instruction.name in ('br', 'brao') else ProgramEntry.CALL

  def _raise_memory_fault(self, instruction: IR3Instruction):
    wave = self.wave
    operands = instruction.memory
    assert operands is not None
    fiber = wave.fault[1] - 1
    if instruction.memory_space == 'local':
      raise ValueError(f'{instruction.name} access is outside local memory')
    if instruction.memory_space == 'private':
      assert wave.private_memory is not None
      offset = wave.read_register(operands.address, fiber) + operands.offset
      wave.private_memory.validate_access(offset, operands.components * operands.element_bytes, fiber, wave.wave_id)
      raise RuntimeError('private memory fault did not reproduce')
    address = wave.read_register(operands.address, fiber) | wave.read_register(_offset_register(operands.address, 1), fiber) << 32
    raise ValueError(f'invalid global memory access at PC {wave.pc}, fiber {fiber}: {address + operands.offset:#x}')

  def execute(self, stop_at_barrier: bool = False) -> int | None:
    wave, instruction_count = self.wave, len(self.instructions)
    wave.prepare_mask()
    while wave.pc < instruction_count:
      parked = wave.parked.keys()
      if self.parked != parked:
        # Only changed joins need table writes; ordinary instructions never change with divergence.
        for pc in self.parked ^ parked:
          self.entries[pc].joining = self.instructions[pc].jp and pc in wave.parked
        self.parked = set(parked)
      previous_join = max((pc + 1 for pc in parked if pc < wave.pc), default=0)
      next_join = min((pc for pc in parked if pc > wave.pc), default=instruction_count)
      wave.cursor[:6] = array('Q', (wave.pc, 0, wave.active_bits & (2**64 - 1), wave.active_bits >> 64, previous_join, next_join))
      self.run_native()
      wave.pc, reason = wave.cursor[:2]
      if wave.pc == instruction_count: break
      instruction = self.instructions[wave.pc]
      if reason == BoundProgram.FAULT: self._raise_memory_fault(instruction)
      if instruction.jp and wave.pc in wave.parked:
        wave.enter(instruction)
        wave.prepare_mask()
        continue
      if reason != BoundProgram.BRANCH and (instruction.category in (1, 2, 3, 4, 6) or instruction.name in ('br', 'brao', 'predt', 'predf', 'prede')):
        if wave.pc not in self.host:
          with _compile_lock: self._prepare()
          continue
        for expanded in _expand_repeat(instruction):
          with _compile_lock:
            run = self._get_runner(expanded)
            arguments = _runner_arguments(run.argument_names, wave, self.local_memory, run.operands)
          if wave.check_range is not None:
            if expanded.memory_space == 'global' and not run.reports_memory_fault: _check_global_memory(wave, expanded, wave.prepare_mask())
            if expanded.memory_space == 'private': _check_private_owner(wave, wave.prepare_mask())
          run.runner(*arguments)
          if run.reports_memory_fault and wave.fault[0]: self._raise_memory_fault(expanded)
        if instruction.name not in ('br', 'brao'):
          wave.pc += 1
          continue

      next_pc = wave.pc + 1
      match instruction.name:
        case 'end':
          if wave.parked: raise ValueError('IR3 shader ended with unresolved divergent fibers')
          wave.done = True
          wave.pc = next_pc
          return None
        case 'nop':
          self.entries[wave.pc].kind = ProgramEntry.NOP
        case 'jump':
          if len(instruction.srcs) != 1 or not isinstance(instruction.srcs[0].value, int):
            raise ValueError('jump requires one immediate offset')
          target = wave.target(instruction.srcs[0].value, instruction_count)
          if reason != BoundProgram.JUMP and target != wave.pc:
            entry = self.entries[wave.pc]
            entry.kind, entry.target = ProgramEntry.JUMP, target
            continue
          next_pc = wave.jump(target)
          wave.prepare_mask()
        case 'bar.g':
          if not all(wave.enabled_mask()) or wave.parked:
            raise NotImplementedError('divergent workgroup barrier is not implemented')
          if stop_at_barrier:
            barrier_pc = wave.pc
            wave.pc = next_pc
            return barrier_pc
        case 'br' | 'brao':
          condition = wave.branch_mask[0]
          if wave.wave_size == 128: condition |= wave.branch_mask[1] << 64
          next_pc = wave.branch(self.entries[wave.pc].target, condition)
          wave.prepare_mask()
        case _:
          raise NotImplementedError(f'unsupported IR3 instruction {instruction.name}')
      wave.pc = next_pc
    raise ValueError('IR3 instruction stream has no end')

class _IR3UOpContext:
  argument_names = ('gpr', 'r', 'hr', 'p', 'c', 'active', 'operands', 'global', 'local', 'private', 'ranges', 'fault', 'branch', 'cursor')

  def __init__(self, layout: RegisterLayout, local_memory_size: int = 0,
               private_memory: PrivateMemory | None = None, wave_id: int = 0, range_count: int = 0):
    self.layout, self.fiber_count = layout, layout.wave_size
    self.private_memory, self.wave_id, self.range_count = private_memory, wave_id, range_count
    self.local_memory_size = local_memory_size
    self.gpr = UOp.param(0, dtypes.uint32, 256 * layout.wave_size)
    self.r = UOp.param(1, dtypes.uint32, 256 * layout.wave_size)
    self.hr = UOp.param(2, dtypes.uint16, 256 * layout.wave_size)
    self.p = UOp.param(3, dtypes.uint32, 4 * layout.wave_size)
    self.c = UOp.param(4, dtypes.uint32, 1024)
    self.active = UOp.param(5, dtypes.uint8, layout.wave_size)
    self.operands = UOp.param(6, dtypes.uint64, 1)
    self.global_memory = UOp.param(7, dtypes.uint8, _HOST_ADDRESS_SPACE_SIZE)
    self.local_memory = UOp.param(8, dtypes.uint8, max(1, local_memory_size))
    self.private = UOp.param(9, dtypes.uint8, private_memory.per_sp if private_memory is not None else 1)
    self.ranges = UOp.param(10, dtypes.uint64, max(1, 2 * range_count))
    self.fault = UOp.param(11, dtypes.uint64, 2)
    self.branch = UOp.param(12, dtypes.uint64, layout.wave_size // 64)
    self.cursor = UOp.param(13, dtypes.uint64, 8)
    self.fiber = UOp.range(layout.wave_size, 0, dtype=dtypes.int)
    self.enabled = self.active.index(self.fiber).load().ne(0)
    self.register_values: dict[tuple[UOp, UOp], UOp] | None = None
    self.bindings: dict[tuple[str, int], int] = {}
    self.temporary_count = 0

  def bind(self, kind: str, value: int) -> UOp:
    slot = self.bindings.setdefault((kind, value), len(self.bindings))
    return self.operands.index(slot).load()

  def immediate(self, value: int | float, half: bool = False) -> UOp:
    bits = int.from_bytes(struct.pack('<e' if half else '<f', value), 'little') if isinstance(value, float) else value & (2**64 - 1)
    return UOp.const(bits, dtypes.uint64) if self.register_values is not None else self.bind('immediate', bits)

  def compile(self, effect: UOp, name: str, length: int = 1, checked: bool = False) -> 'InstructionRunner':
    operands = Buffer('CPU', max(1, len(self.bindings)), dtypes.uint64).ensure_allocated()
    operands.as_memoryview(force_zero_copy=True).cast('Q')[:len(self.bindings)] = array('Q', (value for _, value in self.bindings))
    effect = effect.substitute({self.operands: UOp.param(6, dtypes.uint64, operands.size)}, walk=True)
    runner, slots = _compile_runner(UOp.sink(effect, arg=KernelInfo(name='ir3_' + name.replace('.', '_'))).rtag(1))
    return InstructionRunner(runner, tuple(self.argument_names[slot] for slot in slots), operands, checked, length)

  def check_global_address(self, base: UOp, offset: UOp, size: int) -> tuple[UOp, UOp, UOp]:
    """Validate every active fiber before this instruction has any effects."""
    address = base + offset
    signed_offset = offset.bitcast(dtypes.int64)
    no_wrap = (signed_offset < 0).where(base >= -offset, base <= UOp.const(2**64 - 1, dtypes.uint64) - offset)
    no_wrap = no_wrap & (address <= 2**64 - 1 - size)
    # Neighboring lanes usually share an allocation. Look it up once, then check each lane against it.
    first = address.substitute({self.fiber: UOp.const(0, dtypes.int)})
    start, stop = self.memory_range(first, UOp.const(True))
    within = (start <= address) & (address + size <= stop)
    if self.range_count > 1:
      start, stop = self.memory_range(address, self.enabled & no_wrap & within.logical_not())
      within = within | ((start <= address) & (address + size <= stop))
    checked, active = self.check_address(within & no_wrap)
    return address, checked, active

  def memory_range(self, address: UOp, active: UOp) -> tuple[UOp, UOp]:
    # Find the last allocation starting at or before address, one index bit at a time.
    def load(index): return self.ranges.index(index.valid(active)).load()
    selected = UOp.const(0, dtypes.int)
    for bit in reversed(range((self.range_count - 1).bit_length())):
      candidate = selected + (1 << bit)
      candidate = (candidate < self.range_count).where(candidate, self.range_count - 1)
      selected = (load(candidate * 2) <= address).where(candidate, selected)
    return load(selected * 2), load(selected * 2 + 1)

  def check_address(self, within: UOp) -> tuple[UOp, UOp]:
    """Reject the entire instruction before any lane accesses an invalid address."""
    fault = self.fault
    invalid = self.enabled & within.logical_not()
    checker = UOp.range(self.fiber_count, self.fiber.arg[0] + 1, dtype=dtypes.int)
    bad_fiber = invalid.where(self.fiber + 1, 0).substitute({self.fiber: checker}).reduce(checker, arg=Ops.MAX)
    failed = bad_fiber.ne(0)
    checked = UOp.group(fault.index(0).store(failed.cast(dtypes.uint64)), fault.index(1).store(bad_fiber.cast(dtypes.uint64)))
    active = self.enabled & fault.after(checked).index(0).load().eq(0)
    return checked, active

  def temporary(self, dtype, count=1, volatile=False):
    self.temporary_count += 1
    return UOp.placeholder((count * self.fiber_count,), dtype, slot=self.temporary_count, addrspace=AddrSpace.REG, volatile=volatile)

  def round_float(self, value: UOp) -> UOp:
    # Preserve the result bits before another operation or a widening conversion.
    bits = self.temporary(dtypes.uint16 if value.dtype == dtypes.float16 else dtypes.uint32, volatile=True)
    store = bits.index(self.fiber).store(value.bitcast(bits.dtype))
    return bits.after(store).index(self.fiber).load().bitcast(value.dtype)

  def register_location(self, register: IR3Register, offset: int = 0) -> tuple[UOp, UOp, int]:
    register = _offset_register(register, offset)
    bank, cell, shift = self.layout.location(register)
    index = self.bind(bank, cell).cast(dtypes.int)
    if register.kind == 'hc': shift = (register.component % 2) * 16
    return getattr(self, bank), index if bank == 'c' else index * self.fiber_count + self.fiber, shift

  def read_register(self, register: IR3Register, floating: bool = False, offset: int = 0, after: UOp | None = None) -> UOp:
    buffer, index, shift = self.register_location(register, offset)
    if after is not None: buffer = buffer.after(after)
    value = buffer.index(index).load()
    if self.register_values is not None and register.kind in ('r', 'hr', 'p'):
      value = self.register_values.get((buffer, index), value)
    if register.kind == 'hr': return (value >> shift).cast(dtypes.uint16)
    if register.kind != 'hc': return value
    if not self.layout.constant_demotion: return (value >> shift).cast(dtypes.uint16)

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
      case float() | int(): return self.immediate(source.value, half).cast(bits)
      case _: raise TypeError(f'invalid IR3 source {source.value!r}')

  def read_float(self, source: IR3Source, half: bool) -> UOp:
    dtype = dtypes.float16 if half else dtypes.float32
    value = self.read_source(source, half, floating=True).bitcast(dtype)
    # Preserve constant bit patterns, including negative zero, through arithmetic simplification.
    if self.register_values is not None and not any(node.op is Ops.LOAD for node in value.toposort()):
      value = self.round_float(value)
    return _apply_float_modifiers(value, source.absolute, source.negate)

  def write_float(self, register: IR3Register, value: UOp) -> UOp:
    if register.kind == 'hr': value = value.cast(dtypes.float16)
    if value.dtype == dtypes.float16 or self.register_values is not None: value = self.round_float(value)
    dtype, bits = (dtypes.float32, dtypes.uint32) if register.kind == 'r' else (dtypes.float16, dtypes.uint16)
    return self.write_register(register, value.cast(dtype).bitcast(bits))

  def write_register(self, register: IR3Register, value: UOp, offset: int = 0,
                     active: UOp | None = None, after: UOp | None = None) -> UOp:
    if register.kind not in ('r', 'hr', 'p'): raise ValueError(f'invalid destination register {register}')
    buffer, index, shift = self.register_location(register, offset)
    if after is not None and self.register_values is None: buffer = buffer.after(after)
    if active is None: active = self.enabled
    old = (self.register_values.get((buffer, index), buffer.index(index).load())
           if self.register_values is not None else buffer.index(index).load())
    if register.kind == 'hr' and self.layout.mergedregs:
      mask = UOp.const(0xffff, dtypes.uint32) << shift
      value = (old & mask.bitwise_not()) | (value.cast(dtypes.uint32) << shift)
    if self.register_values is not None:
      self.register_values[buffer, index] = value.cast(buffer.dtype)
      return UOp(Ops.NOOP)
    # Bit selection preserves vector stores; WHERE(old, new) lowers to per-lane branches.
    mask = -active.cast(buffer.dtype)
    value = (value.cast(buffer.dtype) & mask) | (old & mask.bitwise_not())
    return buffer.index(index).store(value)

  def load_bytes(self, memory: UOp, address: UOp, count: int, active: UOp) -> UOp:
    value = UOp.const(0, dtypes.uint32)
    for byte in range(count):
      index = (address + UOp.const(byte, dtypes.uint64)).valid(active)
      value = value | (memory.index(index).load().cast(dtypes.uint32) << UOp.const(byte * 8, dtypes.uint32))
    return value

  def store_bytes(self, memory: UOp, address: UOp, value: UOp, count: int, active: UOp) -> list[UOp]:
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

def _compile_runner(sink: UOp, renderer=None):
  with Context(NOOPT=1, CHECK_OOB=0, TUPLE_ORDER=0, EMULATED_DTYPES="", CAPTURE_PROCESS_REPLAY=0, PROFILE=0):
    program = to_program(sink, renderer or Device['CPU'].renderer)
    return get_runtime('CPU', program), program.arg.globals

@functools.cache
def _get_instruction_runner(layout: RegisterLayout, instruction: IR3Instruction, local_memory_size: int = 0,
                            private_memory: PrivateMemory | None = None, wave_id: int = 0, range_count: int = 0) -> 'InstructionRunner':
  for register in instruction.registers: layout.location(register)
  context = _IR3UOpContext(layout, local_memory_size, private_memory, wave_id, range_count)
  effect = None
  for offset, expanded in enumerate(_expand_repeat(instruction)):
    component = _compile_instruction(context, expanded)
    # Each repeat finishes before the next reads registers, including aliases.
    lanes: tuple[UOp, ...] = (UOp.range(layout.wave_size, offset * 4, dtype=dtypes.int),)
    # Keep sin scalar to preserve signed zero with LLVM.
    if instruction.category in (1, 2, 3, 4) and instruction.name != 'sin':
      # Four adjacent fibers expose 128-bit CPU vector arithmetic without unrolling the entire wave.
      lanes = (UOp.range(layout.wave_size // 4, offset * 4, dtype=dtypes.int),
               UOp.range(4, offset * 4 + 1, AxisType.UPCAST, dtype=dtypes.int))
    replacements = {context.fiber: lanes[0] * 4 + lanes[1] if len(lanes) == 2 else lanes[0]}
    if effect is not None:
      replacements.update({node: node.after(effect) for node in component.toposort() if node.op is Ops.PARAM})
    effect = component.substitute(replacements, walk=True)
    if instruction.category != 0: effect = effect.end(*lanes)
  assert effect is not None
  return context.compile(effect, instruction.name, checked=bool(range_count) or instruction.memory_space in ('private', 'local'))

@functools.cache
def _get_region_runner(layout: RegisterLayout, instructions: tuple[IR3Instruction, ...]) -> 'InstructionRunner':
  context = _IR3UOpContext(layout)
  context.register_values = {}
  count = 0
  for instruction in instructions:
    previous = dict(context.register_values)
    try:
      for register in instruction.registers: layout.location(register)
      for expanded in _expand_repeat(instruction): _compile_instruction(context, expanded)
    except (ValueError, NotImplementedError):
      if not count: raise
      context.register_values = previous
      break
    count += 1
  lanes = ((UOp.range(layout.wave_size, 0, dtype=dtypes.int),) if any(inst.name == 'sin' for inst in instructions[:count]) else
           (UOp.range(layout.wave_size // 4, 0, dtype=dtypes.int), UOp.range(4, 1, AxisType.UPCAST, dtype=dtypes.int)))
  stores = [buffer.index(index).store(context.enabled.where(value, buffer.index(index).load()))
            for (buffer, index), value in context.register_values.items()]
  effect = UOp.group(*stores)
  fiber = lanes[0] if len(lanes) == 1 else lanes[0] * 4 + lanes[1]
  effect = effect.substitute({context.fiber: fiber}, walk=True).end(*lanes)
  return context.compile(effect, 'region', count)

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
      left, right = values
      match instruction.condition:
        case 'lt': result = left < right
        case 'le': result = (left < right) | left.eq(right)
        case 'gt': result = right < left
        case 'ge': result = (right < left) | left.eq(right)
        case 'eq': result = left.eq(right)
        case 'ne': result = left.ne(right)
        case _: raise ValueError(f'{name} requires a valid comparison condition')
      result = result.cast(destination_bits)
    case 'add.f' | 'max.f' | 'mul.f' | 'absneg.f' | 'floor.f':
      if dst.kind == 'p':
        raise NotImplementedError(f'{name} does not support a predicate destination')
      values = [context.read_float(source, source_half) for source in sources]
      match name:
        case 'absneg.f': result = values[0]  # Source modifiers have already applied abs/neg.
        case 'floor.f':
          value = values[0]
          truncated = value.alu(Ops.TRUNC)
          # Truncation rounds toward zero; negative fractions need one more step down.
          result = (value < truncated).where(truncated - UOp.const(1.0, value.dtype), truncated)
        case 'max.f':
          left, right = values
          result = (left < right).where(right, left)
          zero = UOp.const(0.0, left.dtype)
          bits = dtypes.uint16 if source_half else dtypes.uint32
          sign_bit = UOp.const(1 << (bits.bitsize - 1), bits)
          # Prefer +0 over -0, and a number over NaN.
          zero_bits = left.bitcast(bits) & right.bitcast(bits) & sign_bit
          result = (left.eq(zero) & right.eq(zero)).where(zero_bits.bitcast(left.dtype), result)
          result = left.ne(left).where(right, right.ne(right).where(left, result))
        case _: result = values[0].alu(_BINARY_OPS[name], values[1])
      return context.write_float(dst, result)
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
      match name:
        case 'mull.u':
          mask = UOp.const(0xffff, dtypes.uint32)
          result = (values[0] & mask) * (values[1] & mask)
        case 'not.b': result = values[0].alu(Ops.XOR, UOp.const(0xffffffff, dtypes.uint32))
        case 'min.u' | 'min.s': result = (values[0] < values[1]).where(values[0], values[1])
        case 'max.u' | 'max.s': result = (values[0] < values[1]).where(values[1], values[0])
        # Elementwise subtraction lowers to ADD/NEG; raw Ops.SUB has no LLVM lowering.
        case 'sub.u': result = values[0] - values[1]
        case _: result = values[0].alu(_BINARY_OPS[name], values[1])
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
      value, amount = (context.read_source(source, source_half).cast(dtypes.uint32) for source in sources)
      amount = amount & UOp.const(31, dtypes.uint32)
      if name == 'ashr.b': value, amount = value.bitcast(dtypes.int32), amount.bitcast(dtypes.int32)
      result = value.alu(_BINARY_OPS[name], amount).bitcast(dtypes.uint32)
    case 'absneg.s':
      if dst.kind == 'p':
        raise NotImplementedError(f'{name} does not support a predicate destination')
      source = sources[0]
      bits = dtypes.uint16 if source_half else dtypes.uint32
      mask = UOp.const(bits.max, dtypes.uint32)
      sign_bit = UOp.const(1 << (bits.bitsize - 1), dtypes.uint32)
      result = context.read_source(source, source_half).cast(dtypes.uint32) & mask
      if source.absolute:
        negated = (UOp.const(0, dtypes.uint32) - result) & mask
        result = (result & sign_bit).ne(0).where(negated, result)
      if source.negate: result = (UOp.const(0, dtypes.uint32) - result) & mask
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
  value = context.read_float(sources[0], source_half)
  result = value.alu(_SFU_OPS[name])
  return context.write_float(dst, result)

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
  if name == 'mad.f32':
    if source_half: raise ValueError('mad.f32 requires full-precision sources')
    left, right, addend = (context.read_float(source, half=False) for source in sources)
    result = context.round_float(left * right) + addend
    if instruction.sat:
      zero, one = UOp.const(0.0, dtypes.float32), UOp.const(1.0, dtypes.float32)
      result = (result < zero).where(zero, (result > one).where(one, result))
    return context.write_float(dst, result)

  required_kind = {'madsh.m16': 'r', 'sel.b16': 'hr', 'sel.b32': 'r'}.get(name)
  if required_kind is not None and dst.kind != required_kind:
    raise NotImplementedError(f'{name} requires a {required_kind} destination')
  values = [context.read_source(source, source_half).cast(dtypes.uint32) for source in sources]
  destination_bits = dtypes.uint16 if dst.kind == 'hr' else dtypes.uint32
  match name:
    case 'madsh.m16':
      low, high, addend = values
      low = low & UOp.const(0xffff, dtypes.uint32)
      high = (high >> UOp.const(16, dtypes.uint32)) & UOp.const(0xffff, dtypes.uint32)
      result = ((low * high) << UOp.const(16, dtypes.uint32)) + addend
    case 'sel.b16' | 'sel.b32':
      true_value, condition, false_value = values
      result = condition.ne(UOp.const(0, dtypes.uint32)).where(true_value, false_value)
    case 'shrg':
      amount, value, fill = values
      value = value & UOp.const(destination_bits.max, dtypes.uint32)
      amount = amount & UOp.const(destination_bits.bitsize - 1, dtypes.uint32)
      result = (value >> amount) | fill
    case _: raise AssertionError(name)
  return context.write_register(dst, result.cast(destination_bits))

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
    if instruction.dst_type == mesa.TYPE_F16: value = context.round_float(value.bitcast(dtypes.float16)).bitcast(dtypes.uint16)
    values.append(value)

  if count == 1: return context.write_register(destinations[0], values[0])

  # Cat1 multi moves are architecturally parallel: all converted source
  # values must be captured before any destination alias is overwritten.
  temporary = context.temporary(dtypes.uint32, len(values))
  read_stores = [temporary.index(index * context.fiber_count + context.fiber).store(value.cast(dtypes.uint32))
                 for index, value in enumerate(values)]
  read_phase = UOp.group(*read_stores)
  outputs = [temporary.after(read_phase).index(index * context.fiber_count + context.fiber).load().cast(
               dtypes.uint16 if destination_kind == 'hr' else dtypes.uint32)
             for index in range(len(destinations))]
  stores: list[UOp] = []
  for destination, value in zip(destinations, outputs, strict=True):
    stores.append(context.write_register(destination, value, after=stores[-1] if stores else None))
  return UOp.sink(*stores)

def _compile_memory(context: _IR3UOpContext, instruction: IR3Instruction) -> UOp:
  if instruction.memory is None: raise ValueError(f'{instruction.name} has no memory operands')
  operands = instruction.memory

  # Register address -> byte offset -> memory-space address.
  base = context.read_register(operands.address).cast(dtypes.uint64)
  if instruction.memory_space == 'global':
    high = context.read_register(operands.address, offset=1).cast(dtypes.uint64)
    base = base | (high << UOp.const(32, dtypes.uint64))
  offset = context.immediate(operands.offset)
  checked = None
  active = context.enabled
  if instruction.memory_space == 'global' and context.range_count:
    base, checked, active = context.check_global_address(base, offset, operands.components * operands.element_bytes)
  else:
    base = base + offset
  if instruction.memory_space == 'local':
    size = operands.components * operands.element_bytes
    within = (base <= max(0, context.local_memory_size - size)) & UOp.const(size <= context.local_memory_size)
    checked, active = context.check_address(within)
  if instruction.memory_space == 'private':
    if (private := context.private_memory) is None: raise RuntimeError('private memory is not connected')
    mapped = private.relative_offset(base, context.fiber, context.wave_id)
    assert isinstance(mapped, UOp)
    size = operands.components * operands.element_bytes
    # Subtraction avoids wrapping the end address. Negative offsets are unsigned and fail this bound.
    within = (base <= max(0, private.per_item - size)) & UOp.const(size <= private.per_item)
    within = within & (mapped <= max(0, private.per_sp - size)) & UOp.const(size <= private.per_sp)
    if private.per_wave: within = within & ((base & 3) + size <= 4)
    checked, active = context.check_address(within)
    base = mapped
  match instruction.memory_space:
    case 'global': memory = context.global_memory
    case 'local': memory = context.local_memory
    case 'private': memory = context.private
    case _: raise ValueError(f'unsupported memory space {instruction.memory_space}')
  if checked is not None: memory = memory.after(checked)

  if instruction.dst is not None:
    register = instruction.dst
  else:
    if operands.value is None: raise ValueError(f'{instruction.name} store has no value register')
    register = operands.value

  stores: list[UOp] = []
  for component in range(operands.components):
    byte_address = base + UOp.const(component * operands.element_bytes, dtypes.uint64)
    if instruction.dst is not None:
      value = context.load_bytes(memory, byte_address, operands.element_bytes, active)
      if operands.element_bytes < 4: value = value.cast(dtypes.uint16)
      stores.append(context.write_register(register, value, offset=component, active=active, after=stores[-1] if stores else checked))
    else:
      value = context.read_register(register, offset=component, after=checked)
      stores.extend(context.store_bytes(memory, byte_address, value, operands.element_bytes, active))
  return UOp.sink(*stores)

def _compile_control(context: _IR3UOpContext, instruction: IR3Instruction) -> UOp:
  predicating = instruction.name in ('predt', 'predf', 'prede')
  sources = (IR3Source(IR3Register('p', 0, 0), negate=instruction.name == 'predf'),) if predicating else instruction.srcs[:-1]
  count = 1 if instruction.name == 'br' else 2
  if not predicating and (instruction.name not in ('br', 'brao') or len(instruction.srcs) != count + 1):
    raise ValueError('branch requires predicates and an offset')
  if not predicating and not isinstance(instruction.srcs[-1].value, int): raise ValueError('branch offset must be an immediate')
  condition = UOp.const(False, dtypes.bool)
  for source in sources:
    if not isinstance(source.value, IR3Register) or source.value.kind != 'p': raise ValueError('branch source must be a predicate')
    predicate = (context.p.index(context.fiber).load() if predicating else context.read_register(source.value)).ne(0)
    condition = condition | (predicate.logical_not() if source.negate else predicate)
  if instruction.name == 'prede': condition = UOp.const(True)
  stores = []
  for word in range(context.layout.wave_size // 64):
    lane = UOp.range(64, word + 1, dtype=dtypes.int)
    predicate = condition.substitute({context.fiber: lane + word * 64})
    bits = (predicate.cast(dtypes.uint64) << lane.cast(dtypes.uint64)).reduce(lane, arg=Ops.ADD)
    stores.append(context.cursor.index(6 + word).store(bits) if predicating else context.branch.index(word).store(bits))
  if predicating:
    cursor = context.cursor.after(UOp.group(*stores))
    word, bit = context.fiber // 64, (context.fiber % 64).cast(dtypes.uint64)
    enabled = ((cursor.index(2 + word).load() & cursor.index(6 + word).load()) >> bit) & UOp.const(1, dtypes.uint64)
    return context.active.index(context.fiber).store(enabled.cast(dtypes.uint8)).end(context.fiber)
  return UOp.sink(*stores)

def _compile_instruction(context: _IR3UOpContext, instruction: IR3Instruction) -> UOp:
  match instruction.category:
    case 0: return _compile_control(context, instruction)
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

def _runner_arguments(argument_names: tuple[str, ...], state: WaveState, local_memory: Buffer | None, operands: Buffer):
  # Code is shared across waves; bound pointers belong only to this wave and memory backing.
  arguments = []
  for name in argument_names:
    match name:
      case 'operands': arguments.append(operands._buf)
      case 'ranges':
        assert state.memory_ranges is not None
        arguments.append(state.memory_ranges._buf)
      case 'global': arguments.append(_global_memory_buffer()._buf)
      case 'local':
        if local_memory is None: raise RuntimeError('local memory is not connected')
        arguments.append(local_memory._buf)
      case 'private':
        if state.private_memory is None: raise RuntimeError('private memory is not connected')
        arguments.append(state.private_memory.buffer._buf)
      case _: arguments.append(state.buffers[name]._buf)
  return arguments

@dataclass(frozen=True)
class InstructionRunner:
  runner: 'CPUProgram'
  argument_names: tuple[str, ...]
  operands: Buffer
  reports_memory_fault: bool
  length: int = 1

class ProgramEntry(ctypes.Structure):
  """Prepared CPU calls and control flow, not a second IR3 encoding."""
  HOST, CALL, BRANCH, JUMP, NOP = range(5)
  _fields_ = [('function', ctypes.c_uint64), ('target', ctypes.c_uint64), ('kind', ctypes.c_uint64),
              ('joining', ctypes.c_uint64), ('checked', ctypes.c_uint64),
              ('arguments', ctypes.c_uint64 * len(_IR3UOpContext.argument_names))]

@functools.cache
def _get_program_runner(instruction_count: int, wave_size: int):
  # Like tinygrad's CPU worker, the sequencer uses Clang's existing indirect CALL lowering.
  renderer = ClangRenderer(replace(Device['CPU'].renderer.target, renderer='CLANG'))
  noop, _ = _compile_runner(UOp.sink(UOp(Ops.NOOP), arg=KernelInfo(name='ir3_noop')).rtag(1), renderer)
  words = ctypes.sizeof(ProgramEntry) // 8
  table = UOp.param(0, dtypes.uint64, (instruction_count + 1) * words)
  cursor = UOp.param(1, dtypes.uint64, 8)
  branch = UOp.param(2, dtypes.uint64, wave_size // 64)
  fault = UOp.param(3, dtypes.uint64, 2)
  loop = UOp.loop(0)
  pc = cursor.after(loop)[0].load()
  entry = {field[0]: table.after(loop).index(pc * words + getattr(ProgramEntry, field[0]).offset // 8).load()
           for field in ProgramEntry._fields_ if field[0] != 'arguments'}
  kind = entry['kind']
  previous_join, next_join = cursor.after(loop)[4].load(), cursor.after(loop)[5].load()
  ready = kind.ne(ProgramEntry.HOST) & entry['joining'].eq(0) & (pc < next_join)
  function = (ready & entry['function'].ne(0)).where(entry['function'], UOp.const(noop.addr, dtypes.uint64))
  arguments = [table.after(loop).index(pc * words + ProgramEntry.arguments.offset // 8 + slot).load()
               for slot in range(len(_IR3UOpContext.argument_names))]
  call = function.call(*arguments, ret_dtype=dtypes.void)

  # Uniform branches stay in compiled execution. A split or a crossed join returns to the wave scheduler.
  taken, fallthrough = UOp.const(0, dtypes.uint64), UOp.const(0, dtypes.uint64)
  for word in range(wave_size // 64):
    active = cursor.after(call)[2 + word].load()
    condition = branch.after(call)[word].load()
    taken, fallthrough = taken | (active & condition), fallthrough | (active & condition.bitwise_not())
  branching = kind.eq(ProgramEntry.BRANCH)
  next_pc = (kind.eq(ProgramEntry.CALL) | kind.eq(ProgramEntry.JUMP) | (branching & taken.ne(0))).where(entry['target'], pc + 1)
  # Stay inside the current interval of parked PCs. Re-entering after a backward edge refreshes its bounds.
  crossed = ((pc < next_join) & (next_join < next_pc)) | (next_pc < previous_join)
  split = branching & taken.ne(0) & fallthrough.ne(0)
  failed = entry['checked'].ne(0) & fault.after(call)[0].load().ne(0)
  stopped = ready.logical_not() | crossed | split | failed
  reason = ready.where(failed.where(BoundProgram.FAULT, branching.where(BoundProgram.BRANCH,
    crossed.where(BoundProgram.JUMP, BoundProgram.HOST))), BoundProgram.HOST).cast(dtypes.uint64)
  stores = UOp.group(cursor.after(call)[0].store(stopped.where(pc, next_pc)), cursor.after(call)[1].store(reason))
  runner, names = _compile_runner(UOp.sink(stores.end(loop, stopped.logical_not()), arg=KernelInfo(name='ir3_execute')).rtag(1), renderer)
  return runner, names, noop


@functools.cache
def _global_memory_buffer() -> Buffer:
  return Buffer('CPU', _HOST_ADDRESS_SPACE_SIZE, dtypes.uint8, options=BufferSpec(external_ptr=0)).ensure_allocated()

def _check_global_memory(state: WaveState, expanded: IR3Instruction, enabled: list[bool] | tuple[bool, ...]):
  if not any(enabled): return
  operands = expanded.memory
  assert operands is not None
  access_size = operands.components * operands.element_bytes
  address_view, address_index, _ = state._host_location(operands.address, 0)
  high_view, high_index, _ = state._host_location(_offset_register(operands.address, 1), 0)
  for fiber, active in enumerate(enabled):
    if not active: continue
    low = address_view[address_index + fiber]
    high = high_view[high_index + fiber]
    base = low | high << 32
    try:
      if not 0 <= base + operands.offset <= 2**64 - access_size: raise ValueError('global address exceeds 64-bit address space')
      state.check_range(base + operands.offset, access_size)
    except ValueError as error:
      raise ValueError(f'{expanded.name} fiber {fiber} uses invalid address from {operands.address}: '
                       f'low={low:#x}, high={high:#x}, offset={operands.offset:#x}, mergedregs={state.mergedregs}; '
                       f'{expanded!r}') from error

def _check_private_owner(state: WaveState, enabled: list[bool] | tuple[bool, ...]):
  assert state.private_memory is not None and state.check_range is not None
  if not any(enabled): return
  if state.private_owned is False: raise ValueError('private backing is not owned')
  if state.private_owned is None: state.check_range(state.private_memory.base, state.private_memory.per_sp)

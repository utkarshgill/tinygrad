import contextlib, ctypes, errno, functools, mmap, threading, time, typing
from dataclasses import dataclass, field

from tinygrad.helpers import round_up
from tinygrad.runtime.autogen import kgsl, libc
from test.mockgpu.driver import VirtDriver, VirtFile, VirtFileDesc
from test.mockgpu.qcom.qcomgpu import QCOMGPU
from test.mockgpu.qcom.emu import execute_dispatch

_A630_CHIP_ID = 0x06030000
_PAGE_SIZE = 0x1000

def _flag(name: str, value: int) -> int:
  return (value << getattr(kgsl, f'{name}_SHIFT')) & getattr(kgsl, f'{name}_MASK')

# Mirrors gpumem_alloc_entry()/kgsl_memdesc_init() for ordinary A630 objects.
# https://android.googlesource.com/kernel/msm/+/c5f80a76a167e5d81f8f8fa2cf06d24f01e6773f/drivers/gpu/msm/kgsl.c#L3394
_SUPPORTED_ALLOC_FLAG_MASK = kgsl.KGSL_MEMALIGN_MASK | kgsl.KGSL_CACHEMODE_MASK | kgsl.KGSL_MEMFLAGS_USE_CPU_MAP
# Supported subset of the flags returned by MAP_USER_MEM.  Cache hints are
# intentionally omitted because the kernel ignores them for this ioctl.
_MAP_USER_MEM_FLAG_MASK = kgsl.KGSL_MEMTYPE_MASK | kgsl.KGSL_MEMALIGN_MASK | kgsl.KGSL_MEMFLAGS_USE_CPU_MAP
_DRAW_CONTEXT_FLAGS = kgsl.KGSL_CONTEXT_PREAMBLE | kgsl.KGSL_CONTEXT_PWR_CONSTRAINT | kgsl.KGSL_CONTEXT_NO_FAULT_TOLERANCE | \
  kgsl.KGSL_CONTEXT_NO_GMEM_ALLOC | _flag('KGSL_CONTEXT_PREEMPT_STYLE', kgsl.KGSL_CONTEXT_PREEMPT_STYLE_FINEGRAIN)

@dataclass
class GPUObject:
  size: int
  owner_fd: int
  address: int | None = None
  metadata: bytes = b''
  user_mem: bool = False

  def contains(self, address: int, size: int, owner_fd: int) -> bool:
    if self.owner_fd != owner_fd or self.address is None: return False
    return self.address <= address and address + size <= self.address + self.size

class GPUAddressSpace:
  def __init__(self, driver: "QCOMDriver", owner_fd: int):
    self.driver = driver
    self.owner_fd = owner_fd

  def __call__(self, address: int, size: int) -> GPUObject:
    return self.driver._gpu_object_for_range(address, size, self.owner_fd)

  def snapshot(self) -> tuple[tuple[int, int], ...]:
    with self.driver._lock:
      return tuple((gpu_object.address, gpu_object.address + gpu_object.size)
                   for gpu_object in self.driver.gpu_objects.values()
                   if gpu_object.owner_fd == self.owner_fd and gpu_object.address is not None)

  @contextlib.contextmanager
  def pin(self):
    # Native execution releases the GIL. Keep these mappings alive until it returns.
    with self.driver._lock:
      yield self.snapshot()

@dataclass
class KGSLDrawContext:
  owner_fd: int
  gpu: QCOMGPU = field(default_factory=QCOMGPU)
  next_timestamp: int = 0
  completed_timestamp: int = 0
  faulted: bool = False
  power_level: int | None = None

@dataclass
class KGSLSubmission:
  context_id: int
  timestamp: int
  gpu_address: int
  size: int
  cursor: int = 0

  def pm4_words(self) -> tuple[int, ...]:
    return tuple((ctypes.c_uint32 * (self.size // 4)).from_address(self.gpu_address))

def _ioctl_request(ioctl: functools.partial) -> int:
  direction, base, number, struct_type = ioctl.args
  return direction << 30 | ctypes.sizeof(struct_type) << 16 | base << 8 | number

_KGSL_IOCTL_REQUESTS = {
  0x02: _ioctl_request(kgsl.IOCTL_KGSL_DEVICE_GETPROPERTY),
  0x07: _ioctl_request(kgsl.IOCTL_KGSL_DEVICE_WAITTIMESTAMP_CTXTID),
  0x13: _ioctl_request(kgsl.IOCTL_KGSL_DRAWCTXT_CREATE),
  0x15: _ioctl_request(kgsl.IOCTL_KGSL_MAP_USER_MEM),
  0x21: _ioctl_request(kgsl.IOCTL_KGSL_SHAREDMEM_FREE),
  0x32: _ioctl_request(kgsl.IOCTL_KGSL_SETPROPERTY),
  0x45: _ioctl_request(kgsl.IOCTL_KGSL_GPUOBJ_ALLOC),
  0x46: _ioctl_request(kgsl.IOCTL_KGSL_GPUOBJ_FREE),
  0x4a: _ioctl_request(kgsl.IOCTL_KGSL_GPU_COMMAND),
}

class KGSLFileDesc(VirtFileDesc):
  def __init__(self, fd: int, driver: "QCOMDriver"):
    super().__init__(fd)
    self.driver = driver

  def ioctl(self, fd: int, request: int, argp: int):
    number = request & 0xff
    if _KGSL_IOCTL_REQUESTS.get(number) != request:
      raise NotImplementedError(f'unsupported KGSL ioctl request {request:#x}')
    return self.driver.kgsl_ioctl(number, argp, self.fd)

  def mmap(self, start: int, size: int, prot: int, flags: int, fd: int, offset: int):
    return self.driver.kgsl_mmap(start, size, prot, flags, offset, self.fd)

class QCOMDriver(VirtDriver):
  def __init__(self):
    super().__init__()
    self._lock = threading.RLock()
    self.next_fd = 1 << 28
    self.next_object_id = 1
    self.gpu_objects: dict[int, GPUObject] = {}
    self._last_range: tuple[int, GPUObject] | None = None
    self.next_context_id = 1
    self.contexts: dict[int, KGSLDrawContext] = {}
    self.pending_submissions: list[KGSLSubmission] = []
    self.tracked_files.append(VirtFile('/dev/kgsl-3d0', functools.partial(KGSLFileDesc, driver=self)))

  def open(self, name, flags, mode, virtfile):
    fd = self.next_fd
    self.next_fd += 1
    return virtfile.fdcls(fd)

  def _context(self, context_id: int, owner_fd: int) -> KGSLDrawContext:
    context = self.contexts.get(context_id)
    if context is None or context.owner_fd != owner_fd:
      raise ValueError(f'invalid KGSL draw context {context_id}')
    if context.faulted: raise RuntimeError(f'faulted KGSL draw context {context_id}')
    return context

  def _gpu_object_for_range(self, address: int, size: int, owner_fd: int) -> GPUObject:
    with self._lock:
      if address < 0 or size <= 0 or address + size > 1 << 64:
        raise ValueError(f'invalid GPU memory range {address:#x}:{address + size:#x}')
      cached = self._last_range
      if cached is not None:
        object_id, gpu_object = cached
        if self.gpu_objects.get(object_id) is not gpu_object:
          self._last_range = None
        elif gpu_object.contains(address, size, owner_fd):
          return gpu_object
      for object_id, gpu_object in self.gpu_objects.items():
        if gpu_object.contains(address, size, owner_fd):
          self._last_range = (object_id, gpu_object)
          return gpu_object
      raise ValueError(f'invalid GPU memory range {address:#x}:{address + size:#x}')

  def _drain(self) -> None:
    with self._lock:
      while self.pending_submissions:
        blocked_contexts: set[int] = set()
        made_progress = False
        # Each round preserves global order; a blocked submission keeps later work in its context behind it.
        for submission in tuple(self.pending_submissions):
          if submission.context_id in blocked_contexts:
            continue
          context = self.contexts[submission.context_id]
          try:
            if context.faulted: raise RuntimeError(f'faulted KGSL draw context {submission.context_id}')
            if submission.timestamp != (context.completed_timestamp + 1) & 0xffffffff:
              raise RuntimeError(f'out-of-order KGSL timestamp {submission.timestamp}')
            blocked_at = context.gpu.execute(submission.pm4_words(), submission.cursor)
          except Exception:
            context.faulted = True
            self.pending_submissions = [pending for pending in self.pending_submissions if pending.context_id != submission.context_id]
            raise
          if blocked_at is None:
            context.completed_timestamp = submission.timestamp
            self.pending_submissions.remove(submission)
            made_progress = True
            continue
          if blocked_at != submission.cursor:
            made_progress = True
          submission.cursor = blocked_at
          blocked_contexts.add(submission.context_id)
        if not made_progress: return

  def _device_getproperty(self, argp: int, _owner_fd: int) -> int:
    request = kgsl.struct_kgsl_device_getproperty.from_address(argp)
    if request.type != kgsl.KGSL_PROP_DEVICE_INFO:
      raise NotImplementedError(f'unsupported KGSL property {request.type:#x}')
    if request.sizebytes < ctypes.sizeof(kgsl.struct_kgsl_devinfo):
      raise ValueError('KGSL device information buffer is too small')
    if not request.value: raise ValueError('KGSL device information buffer is null')
    kgsl.struct_kgsl_devinfo.from_address(typing.cast(int, request.value)).chip_id = _A630_CHIP_ID
    return 0

  def _waittimestamp(self, argp: int, owner_fd: int) -> int:
    request = kgsl.struct_kgsl_device_waittimestamp_ctxtid.from_address(argp)
    with self._lock:
      context = self._context(request.context_id, owner_fd)
      if ctypes.c_int32(request.timestamp - context.next_timestamp).value > 0:
        raise ValueError(f'unissued KGSL timestamp {request.timestamp}')
      if ctypes.c_int32(request.timestamp - context.completed_timestamp).value <= 0: return 0

    # KGSL treats zero and values too large for a signed millisecond timeout as infinite.
    deadline = None if request.timeout == 0 or request.timeout > 0x7fffffff else time.monotonic() + request.timeout / 1000
    while True:
      with self._lock:
        self._drain()
        if ctypes.c_int32(request.timestamp - context.completed_timestamp).value <= 0: return 0
      if deadline is not None:
        remaining = deadline - time.monotonic()
        if remaining <= 0: raise OSError(errno.ETIMEDOUT, 'KGSL timestamp wait timed out')
        time.sleep(min(remaining, 0.001))
      else:
        time.sleep(0.001)

  def _drawctxt_create(self, argp: int, owner_fd: int) -> int:
    request = kgsl.struct_kgsl_drawctxt_create.from_address(argp)
    if request.flags & ~kgsl.KGSL_CONTEXT_PRIORITY_MASK != _DRAW_CONTEXT_FLAGS:
      raise NotImplementedError(f'unsupported KGSL draw-context flags {request.flags:#x}')
    context_id = self.next_context_id
    self.next_context_id += 1
    request.drawctxt_id = context_id
    self.contexts[context_id] = KGSLDrawContext(owner_fd, QCOMGPU(
      check_range=GPUAddressSpace(self, owner_fd), execute_shader=execute_dispatch))
    return 0

  def _setproperty(self, argp: int, owner_fd: int) -> int:
    request = kgsl.struct_kgsl_device_getproperty.from_address(argp)
    if request.type != kgsl.KGSL_PROP_PWR_CONSTRAINT:
      raise NotImplementedError(f'unsupported KGSL property {request.type:#x}')
    if request.sizebytes < ctypes.sizeof(kgsl.struct_kgsl_device_constraint):
      raise ValueError('KGSL power constraint is too small')
    if not request.value: raise ValueError('KGSL power constraint is null')

    constraint = kgsl.struct_kgsl_device_constraint.from_address(typing.cast(int, request.value))
    context = self._context(constraint.context_id, owner_fd)
    if constraint.type != kgsl.KGSL_CONSTRAINT_PWRLEVEL:
      raise NotImplementedError(f'unsupported KGSL constraint {constraint.type:#x}')
    if constraint.size < ctypes.sizeof(kgsl.struct_kgsl_device_constraint_pwrlevel):
      raise ValueError('KGSL power-level constraint is too small')
    if not constraint.data: raise ValueError('KGSL power-level constraint is null')

    power = kgsl.struct_kgsl_device_constraint_pwrlevel.from_address(typing.cast(int, constraint.data))
    if power.level != kgsl.KGSL_CONSTRAINT_PWR_MAX:
      raise NotImplementedError(f'unsupported KGSL power level {power.level}')
    context.power_level = power.level
    return 0

  def _gpuobj_alloc(self, argp: int, owner_fd: int) -> int:
    request = kgsl.struct_kgsl_gpuobj_alloc.from_address(argp)
    if request.size <= 0 or request.size > 0xffffffff:
      raise ValueError(f'invalid KGSL allocation size {request.size}')

    flags = int(request.flags)
    if flags & ~_SUPPORTED_ALLOC_FLAG_MASK:
      raise NotImplementedError(f'unsupported KGSL allocation flags {request.flags:#x}')
    if not flags & kgsl.KGSL_MEMFLAGS_USE_CPU_MAP:
      raise NotImplementedError('KGSL allocations require USE_CPU_MAP')

    # mmap() supplies page-aligned CPU/GPU addresses here; larger hints are not
    # accepted until the mock can enforce them rather than merely echoing them.
    alignment = (flags & kgsl.KGSL_MEMALIGN_MASK) >> kgsl.KGSL_MEMALIGN_SHIFT
    if alignment > 12:
      raise NotImplementedError(f'unsupported KGSL allocation alignment {alignment}')
    flags = (flags & ~kgsl.KGSL_MEMALIGN_MASK) | _flag('KGSL_MEMALIGN', 12)

    cache_mode = (flags & kgsl.KGSL_CACHEMODE_MASK) >> kgsl.KGSL_CACHEMODE_SHIFT
    # The A630 kernel's arm64 filter maps WRITETHROUGH to WRITEBACK.
    if cache_mode == kgsl.KGSL_CACHEMODE_WRITETHROUGH:
      flags = (flags & ~kgsl.KGSL_CACHEMODE_MASK) | _flag('KGSL_CACHEMODE', kgsl.KGSL_CACHEMODE_WRITEBACK)

    metadata = b''
    if request.metadata_len and request.metadata:
      metadata = bytearray(ctypes.string_at(request.metadata, min(request.metadata_len, kgsl.KGSL_GPUOBJ_ALLOC_METADATA_MAX)))
      # Linux isprint() includes the upper Latin-1 range.
      for index, value in enumerate(metadata):
        if value == 0: break
        if not (0x20 <= value <= 0x7e or 0xa0 <= value <= 0xff): metadata[index] = ord('?')
      metadata = bytes(metadata)

    size = round_up(request.size, _PAGE_SIZE)
    if size > 0xffffffff:
      raise ValueError(f'invalid KGSL allocation size {request.size}')
    object_id = self.next_object_id
    self.next_object_id += 1
    request.size, request.flags = size, flags
    request.mmapsize = size
    request.id = object_id
    self.gpu_objects[object_id] = GPUObject(size, owner_fd, metadata=metadata)
    self._last_range = None
    return 0

  def _gpuobj_free(self, argp: int, owner_fd: int) -> int:
    request = kgsl.struct_kgsl_gpuobj_free.from_address(argp)
    if request.flags or request.priv or request.type or request.len:
      raise NotImplementedError('asynchronous KGSL object free is not implemented')
    gpu_object = self.gpu_objects.get(request.id)
    if gpu_object is None or gpu_object.owner_fd != owner_fd: raise ValueError(f'invalid KGSL object {request.id}')
    self.gpu_objects.pop(request.id)
    self._last_range = None
    return 0

  def _map_user_mem(self, argp: int, owner_fd: int) -> int:
    request = kgsl.struct_kgsl_map_user_mem.from_address(argp)
    request.gpuaddr = 0
    if request.memtype != kgsl.KGSL_USER_MEM_TYPE_ADDR:
      raise NotImplementedError(f'unsupported KGSL user-memory type {request.memtype}')

    flags = int(request.flags)
    if flags & kgsl.KGSL_MEMFLAGS_SECURE:
      raise NotImplementedError('secure KGSL user memory is not supported')
    if flags & kgsl.KGSL_MEMFLAGS_GPUREADONLY:
      raise NotImplementedError('read-only KGSL user memory is not supported')
    if request.hostptr == 0 or request.len == 0:
      raise ValueError('invalid KGSL user-memory range')
    if request.hostptr % _PAGE_SIZE:
      raise ValueError(f'unaligned KGSL user-memory address {request.hostptr:#x}')
    if request.offset != 0 or request.len % _PAGE_SIZE:
      raise ValueError('KGSL user-memory range must be page aligned')
    if request.hostptr + request.len > 1 << 64:
      raise ValueError('KGSL user-memory range exceeds 64 bits')

    mapping_end = request.hostptr + request.len
    for gpu_object in self.gpu_objects.values():
      if gpu_object.address is None:
        continue
      object_end = gpu_object.address + gpu_object.size
      if request.hostptr >= object_end or gpu_object.address >= mapping_end:
        continue
      if not gpu_object.user_mem:
        raise OSError(errno.EFAULT, 'KGSL GPU memory cannot be mapped as user memory')
      if gpu_object.address != request.hostptr or object_end != mapping_end:
        raise NotImplementedError('overlapping KGSL user mappings need GPU address translation')

    # Real ADDR mappings may receive a separate IOVA when USE_CPU_MAP is
    # absent.  The emulator has one coherent host address space, so its GPU VA
    # is the borrowed host range; no allocation or ownership transfer occurs.
    request.gpuaddr = request.hostptr
    request.flags = (flags & _MAP_USER_MEM_FLAG_MASK) | kgsl.KGSL_MEMFLAGS_USERMEM_ADDR
    object_id = self.next_object_id
    self.next_object_id += 1
    self.gpu_objects[object_id] = GPUObject(request.len, owner_fd, address=request.gpuaddr, user_mem=True)
    self._last_range = None
    return 0

  def _sharedmem_free(self, argp: int, owner_fd: int) -> int:
    request = kgsl.struct_kgsl_sharedmem_free.from_address(argp)
    if request.gpuaddr == 0:
      raise ValueError('null KGSL shared-memory address')
    object_id = next((object_id for object_id, gpu_object in self.gpu_objects.items()
                      if gpu_object.owner_fd == owner_fd and gpu_object.address is not None and
                      gpu_object.address <= request.gpuaddr < gpu_object.address + gpu_object.size), None)
    if object_id is not None:
      self.gpu_objects.pop(object_id)
      self._last_range = None
      return 0
    raise ValueError(f'invalid KGSL shared-memory address {request.gpuaddr:#x}')

  def _gpu_command(self, argp: int, owner_fd: int) -> int:
    request = kgsl.struct_kgsl_gpu_command.from_address(argp)
    context = self._context(request.context_id, owner_fd)
    if request.flags or request.objlist or request.objsize or request.numobjs or \
       request.synclist or request.syncsize or request.numsyncs:
      raise NotImplementedError('unsupported KGSL command metadata')
    if request.numcmds != 1 or request.cmdsize != ctypes.sizeof(kgsl.struct_kgsl_command_object):
      raise NotImplementedError('unsupported KGSL command list')
    if not request.cmdlist: raise ValueError('KGSL command list is null')

    command = kgsl.struct_kgsl_command_object.from_address(request.cmdlist)
    if command.offset or command.id: raise NotImplementedError('unsupported KGSL command-object metadata')
    if command.flags != kgsl.KGSL_CMDLIST_IB or command.size <= 0 or command.size % 4:
      raise ValueError('invalid KGSL command object')
    self._gpu_object_for_range(command.gpuaddr, command.size, owner_fd)

    context.next_timestamp = (context.next_timestamp + 1) & 0xffffffff
    request.timestamp = context.next_timestamp
    self.pending_submissions.append(KGSLSubmission(
      request.context_id, request.timestamp, command.gpuaddr, command.size))
    return 0

  def kgsl_ioctl(self, number: int, argp: int, owner_fd: int):
    if number == 0x07: return self._waittimestamp(argp, owner_fd)
    with self._lock:
      match number:
        case 0x02: return self._device_getproperty(argp, owner_fd)
        case 0x13: return self._drawctxt_create(argp, owner_fd)
        case 0x15: return self._map_user_mem(argp, owner_fd)
        case 0x21: return self._sharedmem_free(argp, owner_fd)
        case 0x32: return self._setproperty(argp, owner_fd)
        case 0x45: return self._gpuobj_alloc(argp, owner_fd)
        case 0x46: return self._gpuobj_free(argp, owner_fd)
        case 0x4a: return self._gpu_command(argp, owner_fd)
        case _: raise NotImplementedError(f'unsupported KGSL ioctl {number:#x}')

  def kgsl_mmap(self, start: int, size: int, prot: int, flags: int, offset: int, owner_fd: int) -> int:
    with self._lock:
      if offset % _PAGE_SIZE:
        raise ValueError(f'invalid KGSL mmap offset {offset:#x}')

      object_id = offset // _PAGE_SIZE
      gpu_object = self.gpu_objects.get(object_id)
      if gpu_object is None or gpu_object.size != size or gpu_object.owner_fd != owner_fd:
        raise ValueError(f'invalid KGSL object mapping {object_id}')
      if gpu_object.address is not None:
        raise ValueError(f'KGSL object {object_id} is already mapped')
      if start or prot != mmap.PROT_READ | mmap.PROT_WRITE or flags != mmap.MAP_SHARED:
        raise NotImplementedError('unsupported KGSL object mapping form')

      address = libc.mmap(start, size, prot, flags | mmap.MAP_ANONYMOUS, -1, 0)
      if address == ctypes.c_void_p(-1).value:
        raise OSError('KGSL object mapping failed')
      gpu_object.address = address
      self._last_range = None
      return address

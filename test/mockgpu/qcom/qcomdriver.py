import ctypes, errno, functools, mmap, threading, time, typing
from collections import deque
from dataclasses import dataclass, field

from tinygrad.helpers import DEV, round_up
from tinygrad.runtime.autogen import kgsl, libc
from test.mockgpu.driver import VirtDriver, VirtFile, VirtFileDesc
from test.mockgpu.qcom.qcomgpu import QCOMGPU

_A630_CHIP_ID = 0x06030000
_PAGE_SIZE = 0x1000
_PAGE_ALIGNMENT_BITS = _PAGE_SIZE.bit_length() - 1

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

@dataclass
class KGSLSubmission:
  timestamp: int
  gpu_address: int
  size: int
  cursor: int = 0  # Offset in 32-bit command words.

  def pm4_words(self) -> tuple[int, ...]:
    return tuple((ctypes.c_uint32 * (self.size // 4)).from_address(self.gpu_address))

@dataclass
class KGSLDrawContext:
  owner_fd: int
  gpu: QCOMGPU = field(default_factory=QCOMGPU)
  next_timestamp: int = 0
  completed_timestamp: int = 0
  faulted: bool = False
  power_level: int | None = None
  drawqueue: deque[KGSLSubmission] = field(default_factory=deque)

  def execute(self, check_range: typing.Callable[[int, int, int], GPUObject]) -> bool:
    """Run this context's FIFO until empty or blocked; report progress to the driver."""
    made_progress = False
    try:
      while self.drawqueue:
        if self.faulted: raise RuntimeError('faulted KGSL draw context')
        submission = self.drawqueue[0]
        if submission.timestamp != (self.completed_timestamp + 1) & 0xffffffff:
          raise RuntimeError(f'out-of-order KGSL timestamp {submission.timestamp}')
        check_range(submission.gpu_address, submission.size, self.owner_fd)
        blocked_at = self.gpu.execute(submission.pm4_words(), submission.cursor)
        if blocked_at is not None:
          made_progress |= blocked_at != submission.cursor
          submission.cursor = blocked_at
          break
        self.completed_timestamp = submission.timestamp
        self.drawqueue.popleft()
        made_progress = True
    except BaseException:
      self.faulted = True
      self.drawqueue.clear()
      raise
    return made_progress

def _ioctl_request(ioctl: functools.partial) -> int:
  direction, base, number, struct_type = ioctl.args
  return direction << 30 | ctypes.sizeof(struct_type) << 16 | base << 8 | number

class QCOMSubmissionError(Exception):
  """A native submission failed; its original exception is retained as the cause."""

class KGSLFileDesc(VirtFileDesc):
  def __init__(self, fd: int, driver: "QCOMDriver"):
    super().__init__(fd)
    self.driver = driver
    self.closed = False

  def _check_open(self):
    if self.closed: raise OSError(errno.EBADF, 'closed KGSL descriptor')

  @property
  def submission_error(self) -> BaseException | None:
    return self.driver.submission_errors.get(self.fd)

  def ioctl(self, fd: int, request: int, argp: int):
    with self.driver._lock:
      self._check_open()
      struct_type, handler = self.driver.ioctl_handlers.get(request, (None, None))
      # A failed descriptor admits only cleanup, identically through Python and the native ABI.
      if self.submission_error is not None and handler not in (self.driver._gpuobj_free, self.driver._sharedmem_free):
        raise QCOMSubmissionError(f'QCOM submission failed on fd {self.fd}') from self.submission_error
      # Match the full request before dereferencing argp.
      if struct_type is None or handler is None: raise NotImplementedError(f'unsupported KGSL ioctl request {request:#x}')
      args = struct_type.from_address(argp)
      if handler != self.driver._waittimestamp:
        return handler(args, self.fd)
    # Timestamp waits release the lock so other owners and close can make progress.
    return handler(args, self.fd)

  def mmap(self, start: int, size: int, prot: int, flags: int, fd: int, offset: int):
    with self.driver._lock:
      self._check_open()
      return self.driver.kgsl_mmap(start, size, prot, flags, offset, self.fd)

  def close(self, fd: int):
    with self.driver._lock:
      self.closed = True
      return self.driver.kgsl_close(self.fd)

# Preserve the real ioctl for file descriptors outside the QCOM mock.
_native_ioctl = libc.dll.ioctl

# Keep the callback object at module scope while HCQ can call its C address.
@ctypes.CFUNCTYPE(ctypes.c_int, ctypes.c_int, ctypes.c_uint32, ctypes.c_void_p, use_errno=True)
def _ioctl_callback(fd: int, request: int, argp: int) -> int:
  from test.mockgpu.mockgpu import tracked_fds
  file = tracked_fds.get(fd)
  if not isinstance(file, KGSLFileDesc):
    return _native_ioctl(ctypes.c_int(fd), ctypes.c_ulong(request), ctypes.c_void_p(argp))
  try:
    previous_error = file.submission_error
    result = file.ioctl(fd, request, argp)
    file.driver._drain(raise_errors=False)
    if file.submission_error is previous_error: return result
  except BaseException as error:
    # Admission failures belong to this fd. Execution failures are recorded
    # against their actual owner by _drain and do not escape the native call.
    with file.driver._lock:
      if not file.closed: file.driver.submission_errors.setdefault(fd, error)
  ctypes.set_errno(errno.EIO)
  return -1

# ccall resolves symbols by module and name, using the unchanged libc ioctl ABI.
setattr(_ioctl_callback, '__name__', 'ioctl')
_ioctl_callback.__module__ = _native_ioctl.__module__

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
    self.submission_errors: dict[int, BaseException] = {}
    self.ioctl_handlers = {_ioctl_request(ioctl): (ioctl.args[3], handler) for ioctl, handler in (
      (kgsl.IOCTL_KGSL_DEVICE_GETPROPERTY, self._device_getproperty),
      (kgsl.IOCTL_KGSL_DEVICE_WAITTIMESTAMP_CTXTID, self._waittimestamp),
      (kgsl.IOCTL_KGSL_CMDSTREAM_READTIMESTAMP_CTXTID, self._readtimestamp),
      (kgsl.IOCTL_KGSL_DRAWCTXT_CREATE, self._drawctxt_create),
      (kgsl.IOCTL_KGSL_MAP_USER_MEM, self._map_user_mem),
      (kgsl.IOCTL_KGSL_SHAREDMEM_FREE, self._sharedmem_free),
      (kgsl.IOCTL_KGSL_SETPROPERTY, self._setproperty),
      (kgsl.IOCTL_KGSL_GPUOBJ_ALLOC, self._gpuobj_alloc),
      (kgsl.IOCTL_KGSL_GPUOBJ_FREE, self._gpuobj_free),
      (kgsl.IOCTL_KGSL_GPU_COMMAND, self._gpu_command),
    )}
    self.tracked_files.append(VirtFile('/dev/kgsl-3d0', functools.partial(KGSLFileDesc, driver=self)))

  def open(self, name, flags, mode, virtfile):
    if any(t.interface == 'MOCK' and t.device == 'QCOM' for t in DEV.value):
      from tinygrad.runtime.support.hcq2 import cfunc_buf
      setattr(libc.dll, 'ioctl', _ioctl_callback)
      # Already-linked HCQ callers may hold this same cached buffer.
      cfunc_buf('libc', 'ioctl').host.view(fmt='Q')[0] = typing.cast(int, ctypes.cast(_ioctl_callback, ctypes.c_void_p).value)
    fd = self.next_fd
    self.next_fd += 1
    return virtfile.fdcls(fd)

  def kgsl_close(self, owner_fd: int) -> int:
    with self._lock:
      for context_id, context in tuple(self.contexts.items()):
        if context.owner_fd != owner_fd: continue
        context.drawqueue.clear()
        self.contexts.pop(context_id)
      for object_id, gpu_object in tuple(self.gpu_objects.items()):
        if gpu_object.owner_fd == owner_fd: self._free_object(object_id, owner_fd)
      self.submission_errors.pop(owner_fd, None)
    return 0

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

  def _drain(self, raise_errors: bool = True) -> None:
    # Prevent mapping removal throughout PM4 and shader execution, including native calls that release the GIL.
    with self._lock:
      made_progress = True
      while made_progress:
        made_progress = False
        for context in self.contexts.values():
          if not context.drawqueue: continue
          try:
            made_progress |= context.execute(self._gpu_object_for_range)
          except BaseException as error:
            self.submission_errors.setdefault(context.owner_fd, error)
            if raise_errors: raise
            made_progress = True

  def _device_getproperty(self, request: kgsl.struct_kgsl_device_getproperty, _owner_fd: int) -> int:
    if request.type != kgsl.KGSL_PROP_DEVICE_INFO:
      raise NotImplementedError(f'unsupported KGSL property {request.type:#x}')
    if request.sizebytes < ctypes.sizeof(kgsl.struct_kgsl_devinfo):
      raise ValueError('KGSL device information buffer is too small')
    if not request.value: raise ValueError('KGSL device information buffer is null')
    kgsl.struct_kgsl_devinfo.from_address(typing.cast(int, request.value)).chip_id = _A630_CHIP_ID
    return 0

  def _readtimestamp(self, request: kgsl.struct_kgsl_cmdstream_readtimestamp_ctxtid, owner_fd: int) -> int:
    with self._lock:
      context = self._context(request.context_id, owner_fd)
      if request.type == kgsl.KGSL_TIMESTAMP_QUEUED: request.timestamp = context.next_timestamp
      elif request.type == kgsl.KGSL_TIMESTAMP_RETIRED: request.timestamp = context.completed_timestamp
      else: raise NotImplementedError(f'unsupported KGSL timestamp type {request.type}')
    return 0

  def _waittimestamp(self, request: kgsl.struct_kgsl_device_waittimestamp_ctxtid, owner_fd: int) -> int:
    with self._lock:
      context = self._context(request.context_id, owner_fd)
      if ctypes.c_int32(request.timestamp - context.next_timestamp).value > 0:
        raise ValueError(f'unissued KGSL timestamp {request.timestamp}')
      if ctypes.c_int32(request.timestamp - context.completed_timestamp).value <= 0: return 0

    # KGSL treats zero and values too large for a signed millisecond timeout as infinite.
    deadline = None if request.timeout == 0 or request.timeout > 0x7fffffff else time.monotonic() + request.timeout / 1000
    while True:
      with self._lock:
        context = self._context(request.context_id, owner_fd)
        self._drain()
        if ctypes.c_int32(request.timestamp - context.completed_timestamp).value <= 0: return 0
      if deadline is not None:
        remaining = deadline - time.monotonic()
        if remaining <= 0: raise OSError(errno.ETIMEDOUT, 'KGSL timestamp wait timed out')
        time.sleep(min(remaining, 0.001))
      else:
        time.sleep(0.001)

  def _drawctxt_create(self, request: kgsl.struct_kgsl_drawctxt_create, owner_fd: int) -> int:
    if request.flags & ~kgsl.KGSL_CONTEXT_PRIORITY_MASK != _DRAW_CONTEXT_FLAGS:
      raise NotImplementedError(f'unsupported KGSL draw-context flags {request.flags:#x}')
    context_id = self.next_context_id
    self.next_context_id += 1
    request.drawctxt_id = context_id
    self.contexts[context_id] = KGSLDrawContext(owner_fd, QCOMGPU(check_range=functools.partial(self._gpu_object_for_range, owner_fd=owner_fd)))
    return 0

  def _setproperty(self, request: kgsl.struct_kgsl_device_getproperty, owner_fd: int) -> int:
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

  def _gpuobj_alloc(self, request: kgsl.struct_kgsl_gpuobj_alloc, owner_fd: int) -> int:
    """Register an object; kgsl_mmap provides its backing memory later."""
    size = round_up(request.size, _PAGE_SIZE)
    if not 0 < size <= 0xffffffff:
      raise ValueError(f'invalid KGSL allocation size {request.size}')

    flags = request.flags
    if flags & ~_SUPPORTED_ALLOC_FLAG_MASK:
      raise NotImplementedError(f'unsupported KGSL allocation flags {request.flags:#x}')
    if not flags & kgsl.KGSL_MEMFLAGS_USE_CPU_MAP:
      raise NotImplementedError('KGSL allocations require USE_CPU_MAP')

    # The mock only supports page alignment.
    alignment = (flags & kgsl.KGSL_MEMALIGN_MASK) >> kgsl.KGSL_MEMALIGN_SHIFT
    if alignment > _PAGE_ALIGNMENT_BITS:
      raise NotImplementedError(f'unsupported KGSL allocation alignment {alignment}')
    cache_mode = (flags & kgsl.KGSL_CACHEMODE_MASK) >> kgsl.KGSL_CACHEMODE_SHIFT
    # The A630 kernel's arm64 filter maps WRITETHROUGH to WRITEBACK.
    if cache_mode == kgsl.KGSL_CACHEMODE_WRITETHROUGH: cache_mode = kgsl.KGSL_CACHEMODE_WRITEBACK
    flags = kgsl.KGSL_MEMFLAGS_USE_CPU_MAP | _flag('KGSL_MEMALIGN', _PAGE_ALIGNMENT_BITS) | _flag('KGSL_CACHEMODE', cache_mode)

    metadata = b''
    if request.metadata_len and request.metadata:
      metadata = bytearray(ctypes.string_at(request.metadata, min(request.metadata_len, kgsl.KGSL_GPUOBJ_ALLOC_METADATA_MAX)))
      # Linux isprint() includes the upper Latin-1 range.
      for index, value in enumerate(metadata):
        if value == 0: break
        if not (0x20 <= value <= 0x7e or 0xa0 <= value <= 0xff): metadata[index] = ord('?')
      metadata = bytes(metadata)

    request.id = self._register_object(GPUObject(size, owner_fd, metadata=metadata))
    request.size = request.mmapsize = size
    request.flags = flags
    return 0

  def _register_object(self, gpu_object: GPUObject) -> int:
    object_id = self.next_object_id
    self.next_object_id += 1
    self.gpu_objects[object_id] = gpu_object
    self._last_range = None
    return object_id

  def _free_object(self, object_id: int, owner_fd: int) -> None:
    gpu_object = self.gpu_objects.get(object_id)
    if gpu_object is None or gpu_object.owner_fd != owner_fd: raise ValueError(f'invalid KGSL object {object_id}')
    self.gpu_objects.pop(object_id)
    self._last_range = None

  def _gpuobj_free(self, request: kgsl.struct_kgsl_gpuobj_free, owner_fd: int) -> int:
    if request.flags or request.priv or request.type or request.len:
      raise NotImplementedError('asynchronous KGSL object free is not implemented')
    self._free_object(request.id, owner_fd)
    return 0

  def _map_user_mem(self, request: kgsl.struct_kgsl_map_user_mem, owner_fd: int) -> int:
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
    self._register_object(GPUObject(request.len, owner_fd, address=request.gpuaddr, user_mem=True))
    return 0

  def _sharedmem_free(self, request: kgsl.struct_kgsl_sharedmem_free, owner_fd: int) -> int:
    if request.gpuaddr == 0:
      raise ValueError('null KGSL shared-memory address')
    object_id = next((object_id for object_id, gpu_object in self.gpu_objects.items()
                      if gpu_object.owner_fd == owner_fd and gpu_object.address is not None and
                      gpu_object.address <= request.gpuaddr < gpu_object.address + gpu_object.size), None)
    if object_id is not None:
      self._free_object(object_id, owner_fd)
      return 0
    raise ValueError(f'invalid KGSL shared-memory address {request.gpuaddr:#x}')

  def _gpu_command(self, request: kgsl.struct_kgsl_gpu_command, owner_fd: int) -> int:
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
    context.drawqueue.append(KGSLSubmission(request.timestamp, command.gpuaddr, command.size))
    return 0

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

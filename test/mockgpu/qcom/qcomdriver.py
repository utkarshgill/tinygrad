import bisect, ctypes, functools, mmap, time, typing
from dataclasses import dataclass
from tinygrad.runtime.autogen import kgsl, libc
from test.mockgpu.driver import VirtDriver, VirtFile, VirtFileDesc
from test.mockgpu.qcom.qcomgpu import QCOMGPU
from test.mockgpu.qcom.emu import execute_dispatch

def _flag(name, value):
  return (value << getattr(kgsl, f'{name}_SHIFT')) & getattr(kgsl, f'{name}_MASK')

_CONTEXT_FLAGS = kgsl.KGSL_CONTEXT_PREAMBLE | kgsl.KGSL_CONTEXT_PWR_CONSTRAINT | kgsl.KGSL_CONTEXT_NO_FAULT_TOLERANCE | \
  kgsl.KGSL_CONTEXT_NO_GMEM_ALLOC | _flag('KGSL_CONTEXT_PRIORITY', 8) | \
  _flag('KGSL_CONTEXT_PREEMPT_STYLE', kgsl.KGSL_CONTEXT_PREEMPT_STYLE_FINEGRAIN)
_CONTEXT_FLAGS_WITHOUT_PRIORITY = _CONTEXT_FLAGS & ~kgsl.KGSL_CONTEXT_PRIORITY_MASK
_ALLOC_FLAGS = _flag('KGSL_MEMALIGN', 12) | kgsl.KGSL_MEMFLAGS_USE_CPU_MAP
_SUPPORTED_ALLOC_FLAGS = (_ALLOC_FLAGS, _ALLOC_FLAGS | _flag('KGSL_CACHEMODE', kgsl.KGSL_CACHEMODE_UNCACHED))

def _ioctl_request(direction, nr, struct):
  return direction << 30 | ctypes.sizeof(struct) << 16 | kgsl.KGSL_IOC_TYPE << 8 | nr

_KGSL_IOCTL_REQUESTS = {
  0x02: _ioctl_request(3, 0x02, kgsl.struct_kgsl_device_getproperty),
  0x07: _ioctl_request(1, 0x07, kgsl.struct_kgsl_device_waittimestamp_ctxtid),
  0x13: _ioctl_request(3, 0x13, kgsl.struct_kgsl_drawctxt_create),
  0x15: _ioctl_request(3, 0x15, kgsl.struct_kgsl_map_user_mem),
  0x21: _ioctl_request(1, 0x21, kgsl.struct_kgsl_sharedmem_free),
  0x32: _ioctl_request(1, 0x32, kgsl.struct_kgsl_device_getproperty),
  0x45: _ioctl_request(3, 0x45, kgsl.struct_kgsl_gpuobj_alloc),
  0x46: _ioctl_request(1, 0x46, kgsl.struct_kgsl_gpuobj_free),
  0x4a: _ioctl_request(3, 0x4a, kgsl.struct_kgsl_gpu_command),
}

def _timestamp_reached(completed, target):
  window, mask = 0x80000000, 0xffffffff
  if completed == target: return True
  if completed > target and completed - target < window: return True
  completed, target = (completed + window) & mask, (target + window) & mask
  return completed > target and completed - target <= window

@dataclass
class PendingSubmission:
  context_id: int
  timestamp: int
  gpuaddr: int
  size: int
  words: tuple[int, ...]
  cursor: int = 0

@dataclass
class GPUObject:
  size: int
  address: int|None = None
  owner_fd: int|None = None

@dataclass
class GPUContext:
  gpu: QCOMGPU
  owner_fd: int|None = None
  completed_timestamp: int = 0
  next_timestamp: int = 0
  faulted: bool = False

class KGSLFileDesc(VirtFileDesc):
  def __init__(self, fd, driver):
    super().__init__(fd)
    self.driver = driver

  def ioctl(self, fd, request, argp):
    nr = request & 0xff
    if _KGSL_IOCTL_REQUESTS.get(nr) != request:
      raise NotImplementedError(f'unsupported KGSL ioctl request {request:#x}')
    return self.driver.kgsl_ioctl(nr, argp, self.fd)

  def mmap(self, st, sz, prot, flags, fd, off):
    return self.driver.kgsl_mmap(st, sz, prot, flags, off, self.fd)

  def close(self, fd):
    self.driver.close_fd(self.fd)
    return 0

class QCOMDriver(VirtDriver):
  def __init__(self, wait_timeout=10000):
    super().__init__()
    self.wait_timeout = wait_timeout
    self.next_fd = 1 << 28
    self.tracked_files.append(VirtFile('/dev/kgsl-3d0', functools.partial(KGSLFileDesc, driver=self)))
    self.next_obj, self.gpuobjs = 1, {}
    self.usermaps = {}
    self.usermap_owners = {}
    self.mapped_starts, self.mapped_sizes, self.mapped_owners = [], {}, {}
    self.next_ctx, self.contexts = 1, {}
    self.pending = []

  def _complete(self, context_id, timestamp):
    context = self.contexts[context_id]
    if timestamp != (context.completed_timestamp + 1) & 0xffffffff: raise RuntimeError(f'out-of-order KGSL timestamp {timestamp}')
    context.completed_timestamp = timestamp

  def _drain(self, target_context_id=None):
    while True:
      progress = False
      restart = False
      remaining, scheduled_contexts = [], set()
      pending = self.pending
      for index, submission in enumerate(pending):
        if submission.context_id in scheduled_contexts:
          remaining.append(submission)
          continue
        scheduled_contexts.add(submission.context_id)
        context = self.contexts[submission.context_id]
        context.gpu.check_range = functools.partial(self.check_gpu_range, owner_fd=context.owner_fd)
        try:
          self.check_gpu_range(submission.gpuaddr, submission.size, context.owner_fd)
          cursor = context.gpu.execute(submission.words, submission.cursor)
        except Exception:
          context.faulted = True
          self.pending = [item for item in remaining + pending[index + 1:] if item.context_id != submission.context_id]
          if target_context_id is None or submission.context_id == target_context_id: raise
          restart = True
          break
        if cursor is None:
          self._complete(submission.context_id, submission.timestamp)
          progress = True
        else:
          progress |= cursor != submission.cursor
          submission.cursor = cursor
          remaining.append(submission)
      if restart: continue
      self.pending = remaining
      if not progress: return

  def _add_gpu_range(self, address, size, owner_fd=None):
    index = bisect.bisect_left(self.mapped_starts, address)
    if index and self.mapped_starts[index - 1] + self.mapped_sizes[self.mapped_starts[index - 1]] > address or \
       index < len(self.mapped_starts) and address + size > self.mapped_starts[index]:
      raise ValueError(f'overlapping KGSL range {address:#x}+{size:#x}')
    self.mapped_starts.insert(index, address)
    self.mapped_sizes[address] = size
    self.mapped_owners[address] = owner_fd

  def _remove_gpu_range(self, address):
    index = bisect.bisect_left(self.mapped_starts, address)
    if index == len(self.mapped_starts) or self.mapped_starts[index] != address: raise ValueError(f'unmapped KGSL range {address:#x}')
    self.mapped_starts.pop(index)
    self.mapped_sizes.pop(address)
    self.mapped_owners.pop(address)

  def check_gpu_range(self, address, size, owner_fd=None):
    if size <= 0: raise ValueError(f'invalid KGSL range size {size}')
    index = bisect.bisect_right(self.mapped_starts, address) - 1
    if index < 0 or address + size > self.mapped_starts[index] + self.mapped_sizes[self.mapped_starts[index]]:
      raise ValueError(f'unmapped KGSL range {address:#x}+{size:#x}')
    if owner_fd is not None and self.mapped_owners[self.mapped_starts[index]] != owner_fd:
      raise ValueError(f'KGSL range {address:#x}+{size:#x} belongs to another file')

  def _context(self, context_id, owner_fd=None):
    context = self.contexts.get(context_id)
    if context is None or owner_fd is not None and context.owner_fd != owner_fd:
      raise ValueError(f'invalid KGSL context {context_id}')
    return context

  def close_fd(self, owner_fd):
    context_ids = {context_id for context_id, context in self.contexts.items() if context.owner_fd == owner_fd}
    self.pending = [submission for submission in self.pending if submission.context_id not in context_ids]
    for context_id in context_ids: self.contexts.pop(context_id)
    for obj_id, obj in tuple(self.gpuobjs.items()):
      if obj.owner_fd != owner_fd: continue
      if obj.address is not None: self._remove_gpu_range(typing.cast(int, obj.address))
      self.gpuobjs.pop(obj_id)
    for address, mapping_owner in tuple(self.usermap_owners.items()):
      if mapping_owner != owner_fd: continue
      self._remove_gpu_range(address)
      self.usermaps.pop(address)
      self.usermap_owners.pop(address)

  def execute_shader(self, gpu, code, grid_size, local_size):
    lanes = local_size[0] * local_size[1] * local_size[2]
    textures, uavs, samplers = gpu.resource_descriptors()
    return execute_dispatch(code, grid_size, local_size, gpu.local_id_register(), gpu.constant_regs(lanes),
                            check_range=gpu.check_range, workgroup_id_register=gpu.workgroup_id_register(),
                            merged_regs=gpu.merged_regs(), constant_demotion=gpu.constant_demotion_enabled(),
                            textures=textures, uavs=uavs, samplers=samplers,
                            local_memory_size=gpu.local_memory_size(), private_memory_size=gpu.private_memory_size())

  def kgsl_ioctl(self, nr, argp, owner_fd=None):
    if nr == 0x02:
      prop = kgsl.struct_kgsl_device_getproperty.from_address(argp)
      if prop.type != kgsl.KGSL_PROP_DEVICE_INFO: raise NotImplementedError(f'unsupported KGSL property {prop.type:#x}')
      if prop.sizebytes < ctypes.sizeof(kgsl.struct_kgsl_devinfo): raise ValueError('KGSL device info buffer is too small')
      if not prop.value: raise ValueError('KGSL device info buffer is null')
      kgsl.struct_kgsl_devinfo.from_address(typing.cast(int, prop.value)).chip_id = 0x06030000
      return 0
    if nr == 0x45:
      alloc = kgsl.struct_kgsl_gpuobj_alloc.from_address(argp)
      if alloc.size <= 0 or alloc.size % 0x1000: raise ValueError(f'invalid KGSL allocation size {alloc.size:#x}')
      if alloc.flags not in _SUPPORTED_ALLOC_FLAGS or alloc.va_len or alloc.metadata_len or alloc.metadata:
        raise NotImplementedError('unsupported KGSL allocation form')
      alloc.id = self.next_obj
      self.next_obj += 1
      alloc.mmapsize = alloc.size
      self.gpuobjs[alloc.id] = GPUObject(alloc.size, owner_fd=owner_fd)
      return 0
    if nr == 0x13:
      ctx = kgsl.struct_kgsl_drawctxt_create.from_address(argp)
      if (ctx.flags & ~kgsl.KGSL_CONTEXT_PRIORITY_MASK) != _CONTEXT_FLAGS_WITHOUT_PRIORITY:
        raise NotImplementedError(f'unsupported KGSL context flags {ctx.flags:#x}')
      ctx.drawctxt_id = self.next_ctx
      gpu = QCOMGPU(check_range=functools.partial(self.check_gpu_range, owner_fd=owner_fd))
      gpu.executor = functools.partial(self.execute_shader, gpu)
      self.contexts[self.next_ctx] = GPUContext(gpu, owner_fd)
      self.next_ctx += 1
      return 0
    if nr == 0x15:
      mapping = kgsl.struct_kgsl_map_user_mem.from_address(argp)
      if mapping.fd or mapping.offset or mapping.flags or mapping.memtype != kgsl.KGSL_USER_MEM_TYPE_ADDR:
        raise NotImplementedError('unsupported KGSL user memory mapping form')
      if not mapping.hostptr or mapping.hostptr % 0x1000 or mapping.len <= 0 or mapping.len % 0x1000:
        raise ValueError('invalid KGSL user memory range')
      if any(base < mapping.hostptr + mapping.len and mapping.hostptr < base + size for base, size in self.usermaps.items()):
        raise ValueError('overlapping KGSL user memory mapping')
      mapping.gpuaddr = mapping.hostptr
      self._add_gpu_range(mapping.gpuaddr, mapping.len, owner_fd)
      self.usermaps[mapping.gpuaddr] = mapping.len
      self.usermap_owners[mapping.gpuaddr] = owner_fd
      return 0
    if nr == 0x32:
      prop = kgsl.struct_kgsl_device_getproperty.from_address(argp)
      if prop.type != kgsl.KGSL_PROP_PWR_CONSTRAINT: raise NotImplementedError(f'unsupported KGSL property {prop.type:#x}')
      if prop.sizebytes < ctypes.sizeof(kgsl.struct_kgsl_device_constraint): raise ValueError('KGSL power constraint is too small')
      if not prop.value: raise ValueError('KGSL power constraint is null')
      constraint = kgsl.struct_kgsl_device_constraint.from_address(typing.cast(int, prop.value))
      self._context(constraint.context_id, owner_fd)
      if constraint.type != kgsl.KGSL_CONSTRAINT_PWRLEVEL: raise NotImplementedError(f'unsupported KGSL constraint {constraint.type:#x}')
      if constraint.size < ctypes.sizeof(kgsl.struct_kgsl_device_constraint_pwrlevel):
        raise ValueError('KGSL power level is too small')
      if not constraint.data: raise ValueError('KGSL power level is null')
      level = kgsl.struct_kgsl_device_constraint_pwrlevel.from_address(typing.cast(int, constraint.data))
      if level.level != kgsl.KGSL_CONSTRAINT_PWR_MAX: raise NotImplementedError(f'unsupported KGSL power level {level.level}')
      return 0
    if nr == 0x07:
      wait = kgsl.struct_kgsl_device_waittimestamp_ctxtid.from_address(argp)
      context = self._context(wait.context_id, owner_fd)
      if context.faulted: raise RuntimeError(f'faulted KGSL context {wait.context_id}')
      if not _timestamp_reached(context.next_timestamp, wait.timestamp):
        raise ValueError(f'unissued KGSL timestamp {wait.timestamp}')
      timeout = self.wait_timeout if wait.timeout == 0xffffffff else wait.timeout
      deadline = None if timeout == 0 else time.monotonic() + timeout / 1000
      while True:
        if _timestamp_reached(context.completed_timestamp, wait.timestamp): return 0
        self._drain(wait.context_id)
        if _timestamp_reached(context.completed_timestamp, wait.timestamp): return 0
        if deadline is not None and time.monotonic() >= deadline:
          raise TimeoutError(f'incomplete KGSL timestamp {wait.timestamp}')
        time.sleep(0.001)
    if nr == 0x46:
      free = kgsl.struct_kgsl_gpuobj_free.from_address(argp)
      if free.flags or free.priv or free.type or free.len: raise NotImplementedError('unsupported KGSL object free form')
      if free.id not in self.gpuobjs: raise ValueError(f'invalid KGSL object {free.id}')
      if owner_fd is not None and self.gpuobjs[free.id].owner_fd != owner_fd: raise ValueError(f'invalid KGSL object {free.id}')
      # The runtime unmaps its CPU view after this ioctl returns.
      if self.gpuobjs[free.id].address is not None: self._remove_gpu_range(typing.cast(int, self.gpuobjs[free.id].address))
      self.gpuobjs.pop(free.id)
      return 0
    if nr == 0x21:
      shared_free = kgsl.struct_kgsl_sharedmem_free.from_address(argp)
      if shared_free.gpuaddr not in self.usermaps: raise ValueError(f'invalid KGSL user memory {shared_free.gpuaddr:#x}')
      if owner_fd is not None and self.usermap_owners[shared_free.gpuaddr] != owner_fd:
        raise ValueError(f'invalid KGSL user memory {shared_free.gpuaddr:#x}')
      self._remove_gpu_range(shared_free.gpuaddr)
      self.usermaps.pop(shared_free.gpuaddr)
      self.usermap_owners.pop(shared_free.gpuaddr)
      return 0
    if nr == 0x4a:
      cmd = kgsl.struct_kgsl_gpu_command.from_address(argp)
      context = self._context(cmd.context_id, owner_fd)
      if cmd.flags or cmd.objlist or cmd.objsize or cmd.numobjs or cmd.synclist or cmd.syncsize or cmd.numsyncs:
        raise NotImplementedError('unsupported KGSL command metadata')
      if cmd.numcmds != 1 or cmd.cmdsize != ctypes.sizeof(kgsl.struct_kgsl_command_object):
        raise NotImplementedError('unsupported KGSL command list')
      if not cmd.cmdlist: raise ValueError('invalid KGSL command list pointer')
      obj = kgsl.struct_kgsl_command_object.from_address(cmd.cmdlist)
      if obj.offset or obj.id: raise NotImplementedError('unsupported KGSL command object metadata')
      if obj.flags != kgsl.KGSL_CMDLIST_IB or obj.size % 4: raise ValueError('invalid KGSL command object')
      self.check_gpu_range(obj.gpuaddr, obj.size, owner_fd)
      if context.faulted: raise RuntimeError(f'faulted KGSL context {cmd.context_id}')
      context.next_timestamp = (context.next_timestamp + 1) & 0xffffffff
      cmd.timestamp = context.next_timestamp
      words = tuple((ctypes.c_uint32 * (obj.size // 4)).from_address(obj.gpuaddr))
      self.pending.append(PendingSubmission(cmd.context_id, cmd.timestamp, obj.gpuaddr, obj.size, words))
      self._drain(cmd.context_id)
      return 0
    raise NotImplementedError(f'unsupported KGSL ioctl {nr:#x}')

  def kgsl_mmap(self, st, sz, prot, flags, off, owner_fd=None):
    if off % 0x1000: raise ValueError('KGSL mmap offset is not page aligned')
    obj_id = off // 0x1000
    obj = self.gpuobjs.get(obj_id)
    if obj is None or obj.size != sz: raise ValueError(f'invalid KGSL object mapping {obj_id}')
    if owner_fd is not None and obj.owner_fd != owner_fd: raise ValueError(f'invalid KGSL object mapping {obj_id}')
    if obj.address is not None: raise ValueError(f'KGSL object {obj_id} is already mapped')
    if st or prot != mmap.PROT_READ | mmap.PROT_WRITE or flags != mmap.MAP_SHARED:
      raise NotImplementedError('unsupported KGSL object mapping form')
    addr = libc.mmap(st, sz, prot, flags | mmap.MAP_ANONYMOUS, -1, 0)
    if addr == ctypes.c_void_p(-1).value: raise OSError('KGSL object mapping failed')
    try: self._add_gpu_range(addr, sz, owner_fd)
    except ValueError:
      libc.munmap(addr, sz)
      raise
    obj.address = addr
    return addr

  def open(self, name, flags, mode, virtfile):
    fd = self.next_fd
    self.next_fd += 1
    return virtfile.fdcls(fd)

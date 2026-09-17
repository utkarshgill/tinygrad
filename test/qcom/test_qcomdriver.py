import ctypes, errno, mmap, pytest, threading, time

from tinygrad.runtime.autogen import kgsl, libc, mesa
import tinygrad.runtime.ops_qcom as ops_qcom
from tinygrad.runtime.ops_qcom import QCOMDevice, pkt4_hdr, pkt7_hdr, qreg
from test.mockgpu.qcom.qcomdriver import GPUAddressSpace, GPUObject, KGSLDrawContext, KGSLSubmission, QCOMDriver, _ioctl_request

@pytest.mark.parametrize('ioctl', [kgsl.IOCTL_KGSL_GPUOBJ_ALLOC, kgsl.IOCTL_KGSL_DEVICE_WAITTIMESTAMP_CTXTID])
@pytest.mark.parametrize('changed_bit', [0, 8, 16, 30])
def test_ioctl_rejects_malformed_request_before_reading_arguments(ioctl, changed_bit):
  driver = QCOMDriver()
  with pytest.raises(NotImplementedError, match='unsupported KGSL ioctl request'):
    driver.kgsl_ioctl(_ioctl_request(ioctl) ^ (1 << changed_bit), 0, 1)

def test_fault_does_not_replay_retired_submissions(monkeypatch):
  driver = QCOMDriver()
  driver.contexts[1] = context = KGSLDrawContext(1, next_timestamp=3)
  driver.contexts[2] = other = KGSLDrawContext(2, next_timestamp=1)
  calls = []

  def execute(words, cursor):
    calls.append(words[0])
    if words[0] == 2: raise ValueError('injected fault')
    return None

  monkeypatch.setattr(context.gpu, 'execute', execute)
  monkeypatch.setattr(other.gpu, 'execute', execute)
  words = [(ctypes.c_uint32 * 1)(value) for value in (1, 2, 3, 4)]
  driver.pending_submissions = [KGSLSubmission(context_id, timestamp, ctypes.addressof(word), ctypes.sizeof(word))
                                for context_id, timestamp, word in zip((1, 1, 1, 2), (1, 2, 3, 1), words, strict=True)]
  with pytest.raises(ValueError, match='injected fault'): driver._drain()
  assert context.completed_timestamp == 1 and context.faulted
  assert [(item.context_id, item.timestamp) for item in driver.pending_submissions] == [(2, 1)]
  driver._drain()
  assert calls == [1, 2, 4]
  assert other.completed_timestamp == 1 and not other.faulted
  assert driver.pending_submissions == []

  request = kgsl.struct_kgsl_gpu_command(context_id=1)
  with pytest.raises(RuntimeError, match='faulted KGSL draw context'):
    driver._gpu_command(ctypes.addressof(request), 1)
  wait = kgsl.struct_kgsl_device_waittimestamp_ctxtid(context_id=1, timestamp=2)
  with pytest.raises(RuntimeError, match='faulted KGSL draw context'):
    driver._waittimestamp(ctypes.addressof(wait), 1)
  assert context.next_timestamp == 3

def test_out_of_order_submission_is_rejected_before_execution():
  driver = QCOMDriver()
  driver.contexts[1] = context = KGSLDrawContext(1, next_timestamp=2)
  words = (ctypes.c_uint32 * 2)(pkt4_hdr(0x200, 1), 7)
  driver.pending_submissions = [KGSLSubmission(1, 2, ctypes.addressof(words), ctypes.sizeof(words))]
  with pytest.raises(RuntimeError, match='out-of-order'): driver._drain()
  assert context.gpu.registers == {}
  assert context.completed_timestamp == 0 and context.faulted
  assert driver.pending_submissions == []

def test_device_information():
  driver = QCOMDriver()
  file = driver.open('/dev/kgsl-3d0', 0, 0, driver.tracked_files[0])
  device = kgsl.struct_kgsl_devinfo()
  request = kgsl.struct_kgsl_device_getproperty(
    type=kgsl.KGSL_PROP_DEVICE_INFO,
    value=ctypes.addressof(device),
    sizebytes=ctypes.sizeof(device),
  )

  file.ioctl(file.fd, _ioctl_request(kgsl.IOCTL_KGSL_DEVICE_GETPROPERTY), ctypes.addressof(request))

  assert device.chip_id == 0x06030000

def test_create_draw_context():
  driver = QCOMDriver()
  file = driver.open('/dev/kgsl-3d0', 0, 0, driver.tracked_files[0])
  flags = kgsl.KGSL_CONTEXT_PREAMBLE | kgsl.KGSL_CONTEXT_PWR_CONSTRAINT | kgsl.KGSL_CONTEXT_NO_FAULT_TOLERANCE | \
    kgsl.KGSL_CONTEXT_NO_GMEM_ALLOC
  flags |= (8 << kgsl.KGSL_CONTEXT_PRIORITY_SHIFT) & kgsl.KGSL_CONTEXT_PRIORITY_MASK
  flags |= (kgsl.KGSL_CONTEXT_PREEMPT_STYLE_FINEGRAIN << kgsl.KGSL_CONTEXT_PREEMPT_STYLE_SHIFT) & \
    kgsl.KGSL_CONTEXT_PREEMPT_STYLE_MASK
  request = kgsl.struct_kgsl_drawctxt_create(flags=flags)

  file.ioctl(file.fd, _ioctl_request(kgsl.IOCTL_KGSL_DRAWCTXT_CREATE), ctypes.addressof(request))

  assert request.drawctxt_id == 1
  assert driver.contexts[1].owner_fd == file.fd
  assert isinstance(driver.contexts[1].gpu.check_range, GPUAddressSpace)
  assert driver.contexts[1].gpu.check_range.owner_fd == file.fd

def test_set_maximum_power_constraint():
  driver = QCOMDriver()
  file = driver.open('/dev/kgsl-3d0', 0, 0, driver.tracked_files[0])
  context = kgsl.struct_kgsl_drawctxt_create(flags=kgsl.KGSL_CONTEXT_PREAMBLE | kgsl.KGSL_CONTEXT_PWR_CONSTRAINT |
    kgsl.KGSL_CONTEXT_NO_FAULT_TOLERANCE | kgsl.KGSL_CONTEXT_NO_GMEM_ALLOC |
    ((8 << kgsl.KGSL_CONTEXT_PRIORITY_SHIFT) & kgsl.KGSL_CONTEXT_PRIORITY_MASK) |
    ((kgsl.KGSL_CONTEXT_PREEMPT_STYLE_FINEGRAIN << kgsl.KGSL_CONTEXT_PREEMPT_STYLE_SHIFT) &
     kgsl.KGSL_CONTEXT_PREEMPT_STYLE_MASK))
  file.ioctl(file.fd, _ioctl_request(kgsl.IOCTL_KGSL_DRAWCTXT_CREATE), ctypes.addressof(context))
  power = kgsl.struct_kgsl_device_constraint_pwrlevel(level=kgsl.KGSL_CONSTRAINT_PWR_MAX)
  constraint = kgsl.struct_kgsl_device_constraint(
    type=kgsl.KGSL_CONSTRAINT_PWRLEVEL,
    context_id=context.drawctxt_id,
    data=ctypes.addressof(power),
    size=ctypes.sizeof(power),
  )
  request = kgsl.struct_kgsl_device_getproperty(
    type=kgsl.KGSL_PROP_PWR_CONSTRAINT,
    value=ctypes.addressof(constraint),
    sizebytes=ctypes.sizeof(constraint),
  )

  file.ioctl(file.fd, _ioctl_request(kgsl.IOCTL_KGSL_SETPROPERTY), ctypes.addressof(request))

  assert driver.contexts[context.drawctxt_id].power_level == kgsl.KGSL_CONSTRAINT_PWR_MAX

def test_allocate_gpu_object():
  driver = QCOMDriver()
  file = driver.open('/dev/kgsl-3d0', 0, 0, driver.tracked_files[0])
  flags = (12 << kgsl.KGSL_MEMALIGN_SHIFT) & kgsl.KGSL_MEMALIGN_MASK
  flags |= kgsl.KGSL_MEMFLAGS_USE_CPU_MAP
  request = kgsl.struct_kgsl_gpuobj_alloc(size=0x1001, flags=flags)

  file.ioctl(file.fd, _ioctl_request(kgsl.IOCTL_KGSL_GPUOBJ_ALLOC), ctypes.addressof(request))

  assert request.id == 1
  assert request.size == request.mmapsize == 0x2000
  assert request.flags == flags
  assert driver.gpu_objects[1].size == 0x2000
  assert driver.gpu_objects[1].owner_fd == file.fd

@pytest.mark.parametrize('size, expected', [(0, None), (1, 0x1000), (0xfffff000, 0xfffff000),
                                           (0xfffff001, None), (0xffffffff, None), (1 << 32, None), ((1 << 64) - 1, None)])
def test_allocate_gpu_object_validates_rounded_size_before_metadata(size, expected):
  driver = QCOMDriver()
  request = kgsl.struct_kgsl_gpuobj_alloc(size=size, flags=kgsl.KGSL_MEMFLAGS_USE_CPU_MAP, id=99,
                                        metadata=1 if expected is None else 0, metadata_len=1)
  if expected is None:
    with pytest.raises(ValueError, match='allocation size'): driver._gpuobj_alloc(ctypes.addressof(request), 1)
    assert not driver.gpu_objects and driver.next_object_id == 1 and request.id == 99
  else:
    assert driver._gpuobj_alloc(ctypes.addressof(request), 1) == 0
    assert request.size == request.mmapsize == driver.gpu_objects[request.id].size == expected

def test_allocate_gpu_object_normalizes_alignment_hint():
  driver = QCOMDriver()
  file = driver.open('/dev/kgsl-3d0', 0, 0, driver.tracked_files[0])
  flags = (8 << kgsl.KGSL_MEMALIGN_SHIFT) & kgsl.KGSL_MEMALIGN_MASK
  flags |= kgsl.KGSL_MEMFLAGS_USE_CPU_MAP
  request = kgsl.struct_kgsl_gpuobj_alloc(size=0x1000, flags=flags)

  file.ioctl(file.fd, _ioctl_request(kgsl.IOCTL_KGSL_GPUOBJ_ALLOC), ctypes.addressof(request))

  expected_flags = ((12 << kgsl.KGSL_MEMALIGN_SHIFT) & kgsl.KGSL_MEMALIGN_MASK) | kgsl.KGSL_MEMFLAGS_USE_CPU_MAP
  assert request.flags == expected_flags

@pytest.mark.parametrize('cache_mode', (kgsl.KGSL_CACHEMODE_WRITECOMBINE, kgsl.KGSL_CACHEMODE_UNCACHED,
                                         kgsl.KGSL_CACHEMODE_WRITETHROUGH, kgsl.KGSL_CACHEMODE_WRITEBACK))
def test_allocate_gpu_object_accepts_cache_modes(cache_mode):
  driver = QCOMDriver()
  file = driver.open('/dev/kgsl-3d0', 0, 0, driver.tracked_files[0])
  flags = kgsl.KGSL_MEMFLAGS_USE_CPU_MAP | (cache_mode << kgsl.KGSL_CACHEMODE_SHIFT)
  request = kgsl.struct_kgsl_gpuobj_alloc(size=0x1000, flags=flags)

  file.ioctl(file.fd, _ioctl_request(kgsl.IOCTL_KGSL_GPUOBJ_ALLOC), ctypes.addressof(request))

  normalized_mode = kgsl.KGSL_CACHEMODE_WRITEBACK if cache_mode == kgsl.KGSL_CACHEMODE_WRITETHROUGH else cache_mode
  expected_flags = ((12 << kgsl.KGSL_MEMALIGN_SHIFT) & kgsl.KGSL_MEMALIGN_MASK) | kgsl.KGSL_MEMFLAGS_USE_CPU_MAP | \
    (normalized_mode << kgsl.KGSL_CACHEMODE_SHIFT)
  assert request.flags == expected_flags

def test_allocate_gpu_object_copies_bounded_sanitized_metadata():
  driver = QCOMDriver()
  file = driver.open('/dev/kgsl-3d0', 0, 0, driver.tracked_files[0])
  flags = (12 << kgsl.KGSL_MEMALIGN_SHIFT) & kgsl.KGSL_MEMALIGN_MASK
  flags |= kgsl.KGSL_MEMFLAGS_USE_CPU_MAP
  payload = ctypes.create_string_buffer(b'gpu\x01object' + b'x' * 80)
  request = kgsl.struct_kgsl_gpuobj_alloc(
    size=0x1000, flags=flags, va_len=0x3000, mmapsize=0xdeadbeef,
    metadata_len=len(payload.raw), metadata=ctypes.addressof(payload))

  file.ioctl(file.fd, _ioctl_request(kgsl.IOCTL_KGSL_GPUOBJ_ALLOC), ctypes.addressof(request))

  expected_metadata = b'gpu?object' + b'x' * (kgsl.KGSL_GPUOBJ_ALLOC_METADATA_MAX - len(b'gpu?object'))
  assert request.va_len == 0x3000
  assert request.mmapsize == 0x1000
  assert driver.gpu_objects[request.id].metadata == expected_metadata

def test_allocate_gpu_object_ignores_metadata_pointer_without_length():
  driver = QCOMDriver()
  file = driver.open('/dev/kgsl-3d0', 0, 0, driver.tracked_files[0])
  flags = (12 << kgsl.KGSL_MEMALIGN_SHIFT) & kgsl.KGSL_MEMALIGN_MASK
  flags |= kgsl.KGSL_MEMFLAGS_USE_CPU_MAP
  payload = ctypes.create_string_buffer(b'ignored')
  request = kgsl.struct_kgsl_gpuobj_alloc(size=0x1000, flags=flags,
    metadata=ctypes.addressof(payload), va_len=0x2000)

  file.ioctl(file.fd, _ioctl_request(kgsl.IOCTL_KGSL_GPUOBJ_ALLOC), ctypes.addressof(request))

  assert driver.gpu_objects[request.id].metadata == b''

def test_allocate_gpu_object_preserves_metadata_after_nul():
  driver = QCOMDriver()
  file = driver.open('/dev/kgsl-3d0', 0, 0, driver.tracked_files[0])
  flags = (12 << kgsl.KGSL_MEMALIGN_SHIFT) & kgsl.KGSL_MEMALIGN_MASK
  flags |= kgsl.KGSL_MEMFLAGS_USE_CPU_MAP
  payload = ctypes.create_string_buffer(b'gpu\0tail\x01')
  request = kgsl.struct_kgsl_gpuobj_alloc(size=0x1000, flags=flags,
    metadata_len=len(payload.raw), metadata=ctypes.addressof(payload))

  file.ioctl(file.fd, _ioctl_request(kgsl.IOCTL_KGSL_GPUOBJ_ALLOC), ctypes.addressof(request))

  assert driver.gpu_objects[request.id].metadata == payload.raw

def test_allocate_gpu_object_matches_linux_isprint_boundaries():
  driver = QCOMDriver()
  file = driver.open('/dev/kgsl-3d0', 0, 0, driver.tracked_files[0])
  flags = (12 << kgsl.KGSL_MEMALIGN_SHIFT) & kgsl.KGSL_MEMALIGN_MASK
  flags |= kgsl.KGSL_MEMFLAGS_USE_CPU_MAP
  payload = ctypes.create_string_buffer(b'\x7f\x80\x9f\xa0\xff\0tail\x01')
  request = kgsl.struct_kgsl_gpuobj_alloc(size=0x1000, flags=flags,
    metadata_len=len(payload.raw), metadata=ctypes.addressof(payload))

  file.ioctl(file.fd, _ioctl_request(kgsl.IOCTL_KGSL_GPUOBJ_ALLOC), ctypes.addressof(request))

  assert driver.gpu_objects[request.id].metadata == b'???\xa0\xff\0tail\x01\0'

def test_allocate_gpu_object_rejects_missing_cpu_map():
  driver = QCOMDriver()
  file = driver.open('/dev/kgsl-3d0', 0, 0, driver.tracked_files[0])
  flags = (12 << kgsl.KGSL_MEMALIGN_SHIFT) & kgsl.KGSL_MEMALIGN_MASK
  request = kgsl.struct_kgsl_gpuobj_alloc(size=0x1000, flags=flags)

  with pytest.raises(NotImplementedError, match='require USE_CPU_MAP'):
    file.ioctl(file.fd, _ioctl_request(kgsl.IOCTL_KGSL_GPUOBJ_ALLOC), ctypes.addressof(request))

@pytest.mark.parametrize('unsupported_flags', (
  kgsl.KGSL_MEMFLAGS_GPUREADONLY,
  kgsl.KGSL_MEMFLAGS_SECURE,
  (13 << kgsl.KGSL_MEMALIGN_SHIFT) & kgsl.KGSL_MEMALIGN_MASK,
))
def test_allocate_gpu_object_rejects_unmodeled_flags(unsupported_flags):
  driver = QCOMDriver()
  file = driver.open('/dev/kgsl-3d0', 0, 0, driver.tracked_files[0])
  flags = kgsl.KGSL_MEMFLAGS_USE_CPU_MAP | unsupported_flags
  request = kgsl.struct_kgsl_gpuobj_alloc(size=0x1000, flags=flags)

  with pytest.raises(NotImplementedError):
    file.ioctl(file.fd, _ioctl_request(kgsl.IOCTL_KGSL_GPUOBJ_ALLOC), ctypes.addressof(request))

def test_map_gpu_object():
  driver = QCOMDriver()
  file = driver.open('/dev/kgsl-3d0', 0, 0, driver.tracked_files[0])
  flags = (12 << kgsl.KGSL_MEMALIGN_SHIFT) & kgsl.KGSL_MEMALIGN_MASK
  flags |= kgsl.KGSL_MEMFLAGS_USE_CPU_MAP
  request = kgsl.struct_kgsl_gpuobj_alloc(size=0x1000, flags=flags)
  file.ioctl(file.fd, _ioctl_request(kgsl.IOCTL_KGSL_GPUOBJ_ALLOC), ctypes.addressof(request))

  address = file.mmap(0, request.mmapsize, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED, file.fd, request.id * 0x1000)
  try:
    ctypes.c_uint32.from_address(address).value = 0x12345678
    assert ctypes.c_uint32.from_address(address).value == 0x12345678
    assert driver.gpu_objects[request.id].address == address
  finally:
    libc.munmap(address, request.mmapsize)

def test_map_user_memory_executes_pm4_and_preserves_borrowed_backing():
  driver = QCOMDriver()
  file = driver.open('/dev/kgsl-3d0', 0, 0, driver.tracked_files[0])
  context = kgsl.struct_kgsl_drawctxt_create(flags=kgsl.KGSL_CONTEXT_PREAMBLE | kgsl.KGSL_CONTEXT_PWR_CONSTRAINT |
    kgsl.KGSL_CONTEXT_NO_FAULT_TOLERANCE | kgsl.KGSL_CONTEXT_NO_GMEM_ALLOC |
    ((8 << kgsl.KGSL_CONTEXT_PRIORITY_SHIFT) & kgsl.KGSL_CONTEXT_PRIORITY_MASK) |
    ((kgsl.KGSL_CONTEXT_PREEMPT_STYLE_FINEGRAIN << kgsl.KGSL_CONTEXT_PREEMPT_STYLE_SHIFT) &
     kgsl.KGSL_CONTEXT_PREEMPT_STYLE_MASK))
  file.ioctl(file.fd, _ioctl_request(kgsl.IOCTL_KGSL_DRAWCTXT_CREATE), ctypes.addressof(context))

  page_size = 0x1000
  address = libc.mmap(0, page_size, mmap.PROT_READ | mmap.PROT_WRITE,
                      mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, -1, 0)
  assert address != ctypes.c_void_p(-1).value
  try:
    output_address = address + 0x100
    mapping_flags = kgsl.KGSL_MEMFLAGS_USE_CPU_MAP | \
      (kgsl.KGSL_CACHEMODE_UNCACHED << kgsl.KGSL_CACHEMODE_SHIFT) | kgsl.KGSL_MEMFLAGS_GPUWRITEONLY
    mapping = kgsl.struct_kgsl_map_user_mem(hostptr=address, len=page_size,
      memtype=kgsl.KGSL_USER_MEM_TYPE_ADDR, flags=mapping_flags)
    file.ioctl(file.fd, _ioctl_request(kgsl.IOCTL_KGSL_MAP_USER_MEM), ctypes.addressof(mapping))
    assert mapping.gpuaddr == address
    assert mapping.flags == kgsl.KGSL_MEMFLAGS_USE_CPU_MAP | kgsl.KGSL_MEMFLAGS_USERMEM_ADDR

    event = qreg.cp_event_write_0(event=mesa.CACHE_FLUSH_TS)
    words = (ctypes.c_uint32 * 5).from_address(address)
    words[:] = list((pkt7_hdr(mesa.CP_EVENT_WRITE, 4), event, output_address & 0xffffffff, output_address >> 32, 0xa630a630))
    command = kgsl.struct_kgsl_command_object(gpuaddr=address, size=ctypes.sizeof(words), flags=kgsl.KGSL_CMDLIST_IB)
    request = kgsl.struct_kgsl_gpu_command(cmdlist=ctypes.addressof(command), cmdsize=ctypes.sizeof(command),
      numcmds=1, context_id=context.drawctxt_id)
    file.ioctl(file.fd, _ioctl_request(kgsl.IOCTL_KGSL_GPU_COMMAND), ctypes.addressof(request))
    driver._drain()
    assert ctypes.c_uint32.from_address(output_address).value == 0xa630a630

    free = kgsl.struct_kgsl_sharedmem_free(gpuaddr=mapping.gpuaddr + 0x100)
    file.ioctl(file.fd, _ioctl_request(kgsl.IOCTL_KGSL_SHAREDMEM_FREE), ctypes.addressof(free))
    with pytest.raises(ValueError, match='invalid GPU memory range'):
      driver._gpu_object_for_range(address, 4, file.fd)
    # SHAREDMEM_FREE releases only the GPU mapping; the caller owns this host page.
    ctypes.c_uint32.from_address(output_address).value = 0x12345678
    assert ctypes.c_uint32.from_address(output_address).value == 0x12345678
  finally:
    libc.munmap(address, page_size)

def test_map_user_memory_rejects_existing_gpu_mapping_without_mutating_owner():
  driver = QCOMDriver()
  file = driver.open('/dev/kgsl-3d0', 0, 0, driver.tracked_files[0])
  flags = (12 << kgsl.KGSL_MEMALIGN_SHIFT) & kgsl.KGSL_MEMALIGN_MASK | kgsl.KGSL_MEMFLAGS_USE_CPU_MAP
  allocation = kgsl.struct_kgsl_gpuobj_alloc(size=0x1000, flags=flags)
  file.ioctl(file.fd, _ioctl_request(kgsl.IOCTL_KGSL_GPUOBJ_ALLOC), ctypes.addressof(allocation))
  address = file.mmap(0, allocation.mmapsize, mmap.PROT_READ | mmap.PROT_WRITE,
                      mmap.MAP_SHARED, file.fd, allocation.id * 0x1000)
  try:
    owner = driver.gpu_objects[allocation.id]
    mapping = kgsl.struct_kgsl_map_user_mem(hostptr=address, len=allocation.mmapsize,
      memtype=kgsl.KGSL_USER_MEM_TYPE_ADDR, gpuaddr=0xdeadbeef)
    with pytest.raises(OSError) as error:
      file.ioctl(file.fd, _ioctl_request(kgsl.IOCTL_KGSL_MAP_USER_MEM), ctypes.addressof(mapping))
    assert error.value.errno == 14
    assert mapping.gpuaddr == 0 and driver.gpu_objects[allocation.id] is owner
  finally:
    libc.munmap(address, allocation.mmapsize)

def test_map_user_memory_allows_exact_duplicate_ranges_to_free_independently():
  driver = QCOMDriver()
  file = driver.open('/dev/kgsl-3d0', 0, 0, driver.tracked_files[0])
  page_size = 0x1000
  address = libc.mmap(0, page_size, mmap.PROT_READ | mmap.PROT_WRITE,
                      mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, -1, 0)
  assert address != ctypes.c_void_p(-1).value
  try:
    mappings = [kgsl.struct_kgsl_map_user_mem(hostptr=address, len=page_size,
      memtype=kgsl.KGSL_USER_MEM_TYPE_ADDR) for _ in range(2)]
    for mapping in mappings:
      file.ioctl(file.fd, _ioctl_request(kgsl.IOCTL_KGSL_MAP_USER_MEM), ctypes.addressof(mapping))
    assert mappings[0].gpuaddr == mappings[1].gpuaddr == address
    assert len(driver.gpu_objects) == 2
    first_object, second_object = driver.gpu_objects.values()
    assert driver._gpu_object_for_range(address, 4, file.fd) is first_object
    free = kgsl.struct_kgsl_sharedmem_free(gpuaddr=address)
    file.ioctl(file.fd, _ioctl_request(kgsl.IOCTL_KGSL_SHAREDMEM_FREE), ctypes.addressof(free))
    assert driver._gpu_object_for_range(address, 4, file.fd) is second_object
    file.ioctl(file.fd, _ioctl_request(kgsl.IOCTL_KGSL_SHAREDMEM_FREE), ctypes.addressof(free))
    with pytest.raises(ValueError, match='invalid GPU memory range'):
      driver._gpu_object_for_range(address, 4, file.fd)
    ctypes.c_uint32.from_address(address).value = 0x12345678
    assert ctypes.c_uint32.from_address(address).value == 0x12345678
  finally:
    libc.munmap(address, page_size)

def test_map_user_memory_rejects_nonidentical_overlapping_imports():
  driver = QCOMDriver()
  file = driver.open('/dev/kgsl-3d0', 0, 0, driver.tracked_files[0])
  page_size = 0x1000
  address = libc.mmap(0, page_size * 2, mmap.PROT_READ | mmap.PROT_WRITE,
                      mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, -1, 0)
  assert address != ctypes.c_void_p(-1).value
  try:
    mapping = kgsl.struct_kgsl_map_user_mem(hostptr=address, len=page_size * 2,
      memtype=kgsl.KGSL_USER_MEM_TYPE_ADDR)
    file.ioctl(file.fd, _ioctl_request(kgsl.IOCTL_KGSL_MAP_USER_MEM), ctypes.addressof(mapping))
    overlap = kgsl.struct_kgsl_map_user_mem(hostptr=address + page_size, len=page_size,
      memtype=kgsl.KGSL_USER_MEM_TYPE_ADDR, gpuaddr=0xdeadbeef)
    with pytest.raises(NotImplementedError, match='GPU address translation'):
      file.ioctl(file.fd, _ioctl_request(kgsl.IOCTL_KGSL_MAP_USER_MEM), ctypes.addressof(overlap))
    assert overlap.gpuaddr == 0 and len(driver.gpu_objects) == 1
    driver._gpu_object_for_range(address, page_size * 2, file.fd)
  finally:
    libc.munmap(address, page_size * 2)

def test_range_lookup_cache_rechecks_live_identity_bounds_and_owner():
  driver = QCOMDriver()
  address = 0x100000
  original = GPUObject(0x1000, 7, address=address)
  driver.gpu_objects[1] = original

  assert driver._gpu_object_for_range(address + 4, 4, 7) is original
  for invalid_address, invalid_size in ((address, 0), (address, -1), (-1, 4), ((1 << 64) - 2, 4)):
    with pytest.raises(ValueError, match='invalid GPU memory range'):
      driver._gpu_object_for_range(invalid_address, invalid_size, 7)
  with pytest.raises(ValueError, match='invalid GPU memory range'):
    driver._gpu_object_for_range(address + 0xfff, 4, 7)
  with pytest.raises(ValueError, match='invalid GPU memory range'):
    driver._gpu_object_for_range(address + 4, 4, 8)

  original.owner_fd = 8
  with pytest.raises(ValueError, match='invalid GPU memory range'):
    driver._gpu_object_for_range(address + 4, 4, 7)
  assert driver._gpu_object_for_range(address + 4, 4, 8) is original
  original.owner_fd = 7
  original.size = 8
  with pytest.raises(ValueError, match='invalid GPU memory range'):
    driver._gpu_object_for_range(address + 8, 4, 7)
  original.size = 0x1000
  original.address = address + 0x2000
  with pytest.raises(ValueError, match='invalid GPU memory range'):
    driver._gpu_object_for_range(address + 4, 4, 7)
  assert driver._gpu_object_for_range(address + 0x2004, 4, 7) is original

  replacement = GPUObject(0x1000, 7, address=address + 0x4000)
  driver.gpu_objects[1] = replacement
  with pytest.raises(ValueError, match='invalid GPU memory range'):
    driver._gpu_object_for_range(address + 0x2004, 4, 7)
  assert driver._gpu_object_for_range(address + 0x4004, 4, 7) is replacement

def test_gpu_address_space_snapshot_filters_owner_and_tracks_mappings():
  driver = QCOMDriver()
  owned = GPUObject(0x1000, 7, address=0x100000)
  other = GPUObject(0x2000, 8, address=0x200000)
  unmapped = GPUObject(0x1000, 7)
  driver.gpu_objects.update({1: owned, 2: other, 3: unmapped})
  address_space = GPUAddressSpace(driver, 7)

  assert address_space.snapshot() == ((0x100000, 0x101000),)
  assert address_space(0x100004, 4) is owned

  owned.address = 0x300000
  assert address_space.snapshot() == ((0x300000, 0x301000),)
  driver.gpu_objects.pop(1)
  assert address_space.snapshot() == ()
  with pytest.raises(ValueError, match='invalid GPU memory range'):
    address_space(0x300000, 4)

def test_gpu_object_free_waits_for_inflight_drain(monkeypatch):
  driver = QCOMDriver()
  context = KGSLDrawContext(1, next_timestamp=1)
  driver.contexts[1] = context
  driver.gpu_objects[1] = GPUObject(0x1000, 1, address=0x100000)
  words = (ctypes.c_uint32 * 1)(0)
  driver.pending_submissions = [KGSLSubmission(1, 1, ctypes.addressof(words), ctypes.sizeof(words))]
  entered, release, free_done = threading.Event(), threading.Event(), threading.Event()

  def execute(_words, _cursor):
    entered.set()
    assert release.wait(1)
    return None

  monkeypatch.setattr(context.gpu, 'execute', execute)
  drain = threading.Thread(target=driver._drain)
  drain.start()
  assert entered.wait(1)

  result: list[BaseException | int | None] = []
  free = kgsl.struct_kgsl_gpuobj_free(id=1)

  def free_object():
    try:
      result.append(driver.kgsl_ioctl(_ioctl_request(kgsl.IOCTL_KGSL_GPUOBJ_FREE), ctypes.addressof(free), 1))
    except BaseException as error:
      result.append(error)
    finally:
      free_done.set()

  freeing = threading.Thread(target=free_object)
  freeing.start()
  try:
    assert not free_done.wait(0.05)
    release.set()
    drain.join(timeout=1)
    freeing.join(timeout=1)
    assert not drain.is_alive() and not freeing.is_alive()
  finally:
    release.set()
    drain.join(timeout=1)
    freeing.join(timeout=1)

  assert result == [0]
  assert 1 not in driver.gpu_objects

def test_sharedmem_free_enforces_owner_and_invalid_handles():
  driver = QCOMDriver()
  first = driver.open('/dev/kgsl-3d0', 0, 0, driver.tracked_files[0])
  second = driver.open('/dev/kgsl-3d0', 0, 0, driver.tracked_files[0])
  page_size = 0x1000
  address = libc.mmap(0, page_size, mmap.PROT_READ | mmap.PROT_WRITE,
                      mmap.MAP_PRIVATE | mmap.MAP_ANONYMOUS, -1, 0)
  assert address != ctypes.c_void_p(-1).value
  try:
    mapping = kgsl.struct_kgsl_map_user_mem(hostptr=address, len=page_size, memtype=kgsl.KGSL_USER_MEM_TYPE_ADDR)
    first.ioctl(first.fd, _ioctl_request(kgsl.IOCTL_KGSL_MAP_USER_MEM), ctypes.addressof(mapping))
    free = kgsl.struct_kgsl_sharedmem_free(gpuaddr=mapping.gpuaddr)
    with pytest.raises(ValueError, match='invalid KGSL shared-memory address'):
      second.ioctl(second.fd, _ioctl_request(kgsl.IOCTL_KGSL_SHAREDMEM_FREE), ctypes.addressof(free))
    driver._gpu_object_for_range(address, 4, first.fd)
    first.ioctl(first.fd, _ioctl_request(kgsl.IOCTL_KGSL_SHAREDMEM_FREE), ctypes.addressof(free))
    with pytest.raises(ValueError, match='invalid KGSL shared-memory address'):
      first.ioctl(first.fd, _ioctl_request(kgsl.IOCTL_KGSL_SHAREDMEM_FREE), ctypes.addressof(free))
  finally:
    libc.munmap(address, page_size)

@pytest.mark.parametrize('mapping_request, error', (
  (kgsl.struct_kgsl_map_user_mem(hostptr=0, len=0x1000, memtype=kgsl.KGSL_USER_MEM_TYPE_ADDR), ValueError),
  (kgsl.struct_kgsl_map_user_mem(hostptr=0x1001, len=0x1000, memtype=kgsl.KGSL_USER_MEM_TYPE_ADDR), ValueError),
  (kgsl.struct_kgsl_map_user_mem(hostptr=0x1000, len=0, memtype=kgsl.KGSL_USER_MEM_TYPE_ADDR), ValueError),
  (kgsl.struct_kgsl_map_user_mem(hostptr=0x1000, len=0x1001, memtype=kgsl.KGSL_USER_MEM_TYPE_ADDR), ValueError),
  (kgsl.struct_kgsl_map_user_mem(hostptr=0x1000, len=0x1000, offset=0x1000, memtype=kgsl.KGSL_USER_MEM_TYPE_ADDR), ValueError),
  (kgsl.struct_kgsl_map_user_mem(hostptr=0x1000, len=0x1000, memtype=kgsl.KGSL_USER_MEM_TYPE_ION), NotImplementedError),
  (kgsl.struct_kgsl_map_user_mem(hostptr=0x1000, len=0x1000, memtype=kgsl.KGSL_USER_MEM_TYPE_ADDR,
                                 flags=kgsl.KGSL_MEMFLAGS_GPUREADONLY), NotImplementedError),
  (kgsl.struct_kgsl_map_user_mem(hostptr=0x1000, len=0x1000, memtype=kgsl.KGSL_USER_MEM_TYPE_ADDR,
                                 flags=kgsl.KGSL_MEMFLAGS_SECURE), NotImplementedError),
))
def test_map_user_memory_rejects_invalid_or_unmodeled_requests(mapping_request, error):
  driver = QCOMDriver()
  file = driver.open('/dev/kgsl-3d0', 0, 0, driver.tracked_files[0])
  mapping_request.gpuaddr = 0xdeadbeef
  with pytest.raises(error):
    file.ioctl(file.fd, _ioctl_request(kgsl.IOCTL_KGSL_MAP_USER_MEM), ctypes.addressof(mapping_request))
  assert mapping_request.gpuaddr == 0
  assert driver.gpu_objects == {}

def test_free_gpu_object():
  driver = QCOMDriver()
  file = driver.open('/dev/kgsl-3d0', 0, 0, driver.tracked_files[0])
  flags = (12 << kgsl.KGSL_MEMALIGN_SHIFT) & kgsl.KGSL_MEMALIGN_MASK
  flags |= kgsl.KGSL_MEMFLAGS_USE_CPU_MAP
  allocation = kgsl.struct_kgsl_gpuobj_alloc(size=0x1000, flags=flags)
  file.ioctl(file.fd, _ioctl_request(kgsl.IOCTL_KGSL_GPUOBJ_ALLOC), ctypes.addressof(allocation))
  address = file.mmap(0, allocation.mmapsize, mmap.PROT_READ | mmap.PROT_WRITE,
                      mmap.MAP_SHARED, file.fd, allocation.id * 0x1000)

  try:
    free = kgsl.struct_kgsl_gpuobj_free(id=allocation.id)
    assert driver._gpu_object_for_range(address, 4, file.fd) is driver.gpu_objects[allocation.id]
    file.ioctl(file.fd, _ioctl_request(kgsl.IOCTL_KGSL_GPUOBJ_FREE), ctypes.addressof(free))
    assert allocation.id not in driver.gpu_objects
    with pytest.raises(ValueError, match='invalid GPU memory range'):
      driver._gpu_object_for_range(address, 4, file.fd)
  finally:
    libc.munmap(address, allocation.mmapsize)

def test_submit_gpu_command():
  driver = QCOMDriver()
  file = driver.open('/dev/kgsl-3d0', 0, 0, driver.tracked_files[0])
  context = kgsl.struct_kgsl_drawctxt_create(flags=kgsl.KGSL_CONTEXT_PREAMBLE | kgsl.KGSL_CONTEXT_PWR_CONSTRAINT |
    kgsl.KGSL_CONTEXT_NO_FAULT_TOLERANCE | kgsl.KGSL_CONTEXT_NO_GMEM_ALLOC |
    ((8 << kgsl.KGSL_CONTEXT_PRIORITY_SHIFT) & kgsl.KGSL_CONTEXT_PRIORITY_MASK) |
    ((kgsl.KGSL_CONTEXT_PREEMPT_STYLE_FINEGRAIN << kgsl.KGSL_CONTEXT_PREEMPT_STYLE_SHIFT) &
     kgsl.KGSL_CONTEXT_PREEMPT_STYLE_MASK))
  file.ioctl(file.fd, _ioctl_request(kgsl.IOCTL_KGSL_DRAWCTXT_CREATE), ctypes.addressof(context))
  allocation_flags = (12 << kgsl.KGSL_MEMALIGN_SHIFT) & kgsl.KGSL_MEMALIGN_MASK
  allocation_flags |= kgsl.KGSL_MEMFLAGS_USE_CPU_MAP
  allocation = kgsl.struct_kgsl_gpuobj_alloc(size=0x1000, flags=allocation_flags)
  file.ioctl(file.fd, _ioctl_request(kgsl.IOCTL_KGSL_GPUOBJ_ALLOC), ctypes.addressof(allocation))
  address = file.mmap(0, allocation.mmapsize, mmap.PROT_READ | mmap.PROT_WRITE,
                      mmap.MAP_SHARED, file.fd, allocation.id * 0x1000)

  try:
    words = (ctypes.c_uint32 * 2).from_address(address)
    words[:] = [0x12345678, 0x9abcdef0]
    command = kgsl.struct_kgsl_command_object(gpuaddr=address, size=8, flags=kgsl.KGSL_CMDLIST_IB)
    request = kgsl.struct_kgsl_gpu_command(
      cmdlist=ctypes.addressof(command),
      cmdsize=ctypes.sizeof(command),
      numcmds=1,
      context_id=context.drawctxt_id,
    )

    file.ioctl(file.fd, _ioctl_request(kgsl.IOCTL_KGSL_GPU_COMMAND), ctypes.addressof(request))

    assert request.timestamp == 1
    assert driver.pending_submissions == [
      KGSLSubmission(context.drawctxt_id, 1, address, 8)
    ]
  finally:
    libc.munmap(address, allocation.mmapsize)

def test_drain_submission_updates_context_gpu():
  driver = QCOMDriver()
  file = driver.open('/dev/kgsl-3d0', 0, 0, driver.tracked_files[0])
  context = kgsl.struct_kgsl_drawctxt_create(flags=kgsl.KGSL_CONTEXT_PREAMBLE | kgsl.KGSL_CONTEXT_PWR_CONSTRAINT |
    kgsl.KGSL_CONTEXT_NO_FAULT_TOLERANCE | kgsl.KGSL_CONTEXT_NO_GMEM_ALLOC |
    ((8 << kgsl.KGSL_CONTEXT_PRIORITY_SHIFT) & kgsl.KGSL_CONTEXT_PRIORITY_MASK) |
    ((kgsl.KGSL_CONTEXT_PREEMPT_STYLE_FINEGRAIN << kgsl.KGSL_CONTEXT_PREEMPT_STYLE_SHIFT) &
     kgsl.KGSL_CONTEXT_PREEMPT_STYLE_MASK))
  file.ioctl(file.fd, _ioctl_request(kgsl.IOCTL_KGSL_DRAWCTXT_CREATE), ctypes.addressof(context))
  allocation_flags = (12 << kgsl.KGSL_MEMALIGN_SHIFT) & kgsl.KGSL_MEMALIGN_MASK
  allocation_flags |= kgsl.KGSL_MEMFLAGS_USE_CPU_MAP
  allocation = kgsl.struct_kgsl_gpuobj_alloc(size=0x1000, flags=allocation_flags)
  file.ioctl(file.fd, _ioctl_request(kgsl.IOCTL_KGSL_GPUOBJ_ALLOC), ctypes.addressof(allocation))
  address = file.mmap(0, allocation.mmapsize, mmap.PROT_READ | mmap.PROT_WRITE,
                      mmap.MAP_SHARED, file.fd, allocation.id * 0x1000)

  try:
    register = 0x200
    command_words = (pkt4_hdr(register, 2), 0x12345678, 0x9abcdef0)
    words = (ctypes.c_uint32 * len(command_words)).from_address(address)
    words[:] = list(command_words)
    command = kgsl.struct_kgsl_command_object(gpuaddr=address, size=len(command_words) * 4, flags=kgsl.KGSL_CMDLIST_IB)
    request = kgsl.struct_kgsl_gpu_command(
      cmdlist=ctypes.addressof(command), cmdsize=ctypes.sizeof(command), numcmds=1, context_id=context.drawctxt_id)
    file.ioctl(file.fd, _ioctl_request(kgsl.IOCTL_KGSL_GPU_COMMAND), ctypes.addressof(request))

    driver._drain()

    draw_context = driver.contexts[context.drawctxt_id]
    assert draw_context.gpu.registers == {register: 0x12345678, register + 1: 0x9abcdef0}
    assert draw_context.completed_timestamp == request.timestamp == 1
    assert driver.pending_submissions == []
  finally:
    libc.munmap(address, allocation.mmapsize)

def test_wait_timestamp_drains_submission():
  driver = QCOMDriver()
  file = driver.open('/dev/kgsl-3d0', 0, 0, driver.tracked_files[0])
  context = kgsl.struct_kgsl_drawctxt_create(flags=kgsl.KGSL_CONTEXT_PREAMBLE | kgsl.KGSL_CONTEXT_PWR_CONSTRAINT |
    kgsl.KGSL_CONTEXT_NO_FAULT_TOLERANCE | kgsl.KGSL_CONTEXT_NO_GMEM_ALLOC |
    ((8 << kgsl.KGSL_CONTEXT_PRIORITY_SHIFT) & kgsl.KGSL_CONTEXT_PRIORITY_MASK) |
    ((kgsl.KGSL_CONTEXT_PREEMPT_STYLE_FINEGRAIN << kgsl.KGSL_CONTEXT_PREEMPT_STYLE_SHIFT) &
     kgsl.KGSL_CONTEXT_PREEMPT_STYLE_MASK))
  file.ioctl(file.fd, _ioctl_request(kgsl.IOCTL_KGSL_DRAWCTXT_CREATE), ctypes.addressof(context))
  draw_context = driver.contexts[context.drawctxt_id]
  draw_context.next_timestamp = 1
  command_words = (ctypes.c_uint32 * 2)(pkt4_hdr(0x200, 1), 7)
  driver.pending_submissions.append(KGSLSubmission(
    context.drawctxt_id, 1, ctypes.addressof(command_words), ctypes.sizeof(command_words)))
  wait = kgsl.struct_kgsl_device_waittimestamp_ctxtid(context_id=context.drawctxt_id, timestamp=1, timeout=0xffffffff)

  file.ioctl(file.fd, _ioctl_request(kgsl.IOCTL_KGSL_DEVICE_WAITTIMESTAMP_CTXTID), ctypes.addressof(wait))

  assert draw_context.completed_timestamp == 1
  assert draw_context.gpu.registers[0x200] == 7

def test_wait_timestamp_rejects_unissued_timestamp():
  driver = QCOMDriver()
  file = driver.open('/dev/kgsl-3d0', 0, 0, driver.tracked_files[0])
  context = kgsl.struct_kgsl_drawctxt_create(flags=kgsl.KGSL_CONTEXT_PREAMBLE | kgsl.KGSL_CONTEXT_PWR_CONSTRAINT |
    kgsl.KGSL_CONTEXT_NO_FAULT_TOLERANCE | kgsl.KGSL_CONTEXT_NO_GMEM_ALLOC |
    ((8 << kgsl.KGSL_CONTEXT_PRIORITY_SHIFT) & kgsl.KGSL_CONTEXT_PRIORITY_MASK) |
    ((kgsl.KGSL_CONTEXT_PREEMPT_STYLE_FINEGRAIN << kgsl.KGSL_CONTEXT_PREEMPT_STYLE_SHIFT) &
     kgsl.KGSL_CONTEXT_PREEMPT_STYLE_MASK))
  file.ioctl(file.fd, _ioctl_request(kgsl.IOCTL_KGSL_DRAWCTXT_CREATE), ctypes.addressof(context))
  wait = kgsl.struct_kgsl_device_waittimestamp_ctxtid(context_id=context.drawctxt_id, timestamp=1, timeout=0xffffffff)

  try: file.ioctl(file.fd, _ioctl_request(kgsl.IOCTL_KGSL_DEVICE_WAITTIMESTAMP_CTXTID), ctypes.addressof(wait))
  except ValueError as error: assert str(error) == 'unissued KGSL timestamp 1'
  else: raise AssertionError('unissued timestamp was accepted')

def test_wait_timestamp_timeout_preserves_blocked_cursor_and_pending_work(monkeypatch):
  driver = QCOMDriver()
  context = KGSLDrawContext(1, next_timestamp=1)
  driver.contexts[1] = context
  cursors = []

  def execute(_words, cursor):
    cursors.append(cursor)
    return 1

  monkeypatch.setattr(context.gpu, 'execute', execute)
  words = (ctypes.c_uint32 * 1)(0)
  submission = KGSLSubmission(1, 1, ctypes.addressof(words), ctypes.sizeof(words))
  driver.pending_submissions = [submission]
  wait = kgsl.struct_kgsl_device_waittimestamp_ctxtid(context_id=1, timestamp=1, timeout=20)

  started = time.monotonic()
  with pytest.raises(OSError) as error:
    driver.kgsl_ioctl(_ioctl_request(kgsl.IOCTL_KGSL_DEVICE_WAITTIMESTAMP_CTXTID), ctypes.addressof(wait), 1)
  elapsed = time.monotonic() - started

  assert error.value.errno == errno.ETIMEDOUT
  assert elapsed >= 0.015
  assert cursors[0] == 0 and cursors.count(0) == 1
  assert submission.cursor == 1 and driver.pending_submissions == [submission]
  assert context.completed_timestamp == 0 and not context.faulted

def test_wait_timestamp_retries_until_delayed_completion(monkeypatch):
  driver = QCOMDriver()
  context = KGSLDrawContext(1, next_timestamp=1)
  driver.contexts[1] = context
  released = threading.Event()

  def execute(_words, cursor): return None if released.is_set() else cursor

  monkeypatch.setattr(context.gpu, 'execute', execute)
  words = (ctypes.c_uint32 * 1)(0)
  driver.pending_submissions = [KGSLSubmission(1, 1, ctypes.addressof(words), ctypes.sizeof(words))]
  wait = kgsl.struct_kgsl_device_waittimestamp_ctxtid(context_id=1, timestamp=1, timeout=200)

  def release_later():
    time.sleep(0.01)
    released.set()

  setter = threading.Thread(target=release_later)
  setter.start()
  try:
    driver.kgsl_ioctl(_ioctl_request(kgsl.IOCTL_KGSL_DEVICE_WAITTIMESTAMP_CTXTID), ctypes.addressof(wait), 1)
  finally:
    released.set()
    setter.join(timeout=1)

  assert not setter.is_alive()
  assert context.completed_timestamp == 1 and driver.pending_submissions == []

@pytest.mark.parametrize('timeout', (0, 0xffffffff))
def test_wait_timestamp_infinite_timeout_waits_for_setter(timeout, monkeypatch):
  driver = QCOMDriver()
  context = KGSLDrawContext(1, next_timestamp=1)
  driver.contexts[1] = context
  released = threading.Event()

  def execute(_words, cursor): return None if released.is_set() else cursor

  monkeypatch.setattr(context.gpu, 'execute', execute)
  words = (ctypes.c_uint32 * 1)(0)
  driver.pending_submissions = [KGSLSubmission(1, 1, ctypes.addressof(words), ctypes.sizeof(words))]
  wait = kgsl.struct_kgsl_device_waittimestamp_ctxtid(context_id=1, timestamp=1, timeout=timeout)
  result: list[BaseException | None] = []

  def wait_for_timestamp():
    try: driver.kgsl_ioctl(_ioctl_request(kgsl.IOCTL_KGSL_DEVICE_WAITTIMESTAMP_CTXTID), ctypes.addressof(wait), 1)
    except BaseException as error: result.append(error)
    else: result.append(None)

  def release_later():
    time.sleep(0.01)
    released.set()

  setter = threading.Thread(target=release_later)
  waiter = threading.Thread(target=wait_for_timestamp, daemon=True)
  setter.start()
  waiter.start()
  try:
    waiter.join(timeout=1)
    assert not waiter.is_alive() and result == [None]
  finally:
    released.set()
    setter.join(timeout=1)
    waiter.join(timeout=1)

def test_wait_timestamp_returns_before_draining_already_retired_target(monkeypatch):
  driver = QCOMDriver()
  context = KGSLDrawContext(1, next_timestamp=1, completed_timestamp=1)
  driver.contexts[1] = context
  calls = []

  def execute(_words, _cursor):
    calls.append(True)
    raise AssertionError('already-retired wait drained unrelated work')

  monkeypatch.setattr(context.gpu, 'execute', execute)
  words = (ctypes.c_uint32 * 1)(0)
  driver.pending_submissions = [KGSLSubmission(1, 2, ctypes.addressof(words), ctypes.sizeof(words))]
  wait = kgsl.struct_kgsl_device_waittimestamp_ctxtid(context_id=1, timestamp=1, timeout=1)

  assert driver.kgsl_ioctl(_ioctl_request(kgsl.IOCTL_KGSL_DEVICE_WAITTIMESTAMP_CTXTID), ctypes.addressof(wait), 1) == 0
  assert calls == [] and driver.pending_submissions

@pytest.mark.parametrize('error', [None, errno.ETIMEDOUT, errno.EIO])
def test_qcom_wait_signal_uses_bounded_hcq2_fallback(error, monkeypatch):
  device = QCOMDevice.__new__(QCOMDevice)
  device.fd, device.ctx, device.device, device.can_recover = 1, 2, 'QCOM', True
  signal = memoryview(bytearray(8)).cast('Q')
  calls = []

  def queued(fd, **kwargs):
    assert fd == 1 and kwargs == {'context_id': 2, 'type': kgsl.KGSL_TIMESTAMP_QUEUED}
    calls.append('read')
    return kgsl.struct_kgsl_cmdstream_readtimestamp_ctxtid(timestamp=3)

  def wait(fd, **kwargs):
    assert fd == 1 and kwargs == {'context_id': 2, 'timestamp': 3, 'timeout': 10}
    calls.append('wait')
    if error is not None: raise OSError(error, 'wait failed')
    signal[0] = 1

  ticks = iter((0, 0.009, 0.011, 0.012))
  monkeypatch.setattr(time, 'perf_counter', lambda: next(ticks))
  monkeypatch.setattr(ops_qcom.kgsl, 'IOCTL_KGSL_CMDSTREAM_READTIMESTAMP_CTXTID', queued)
  monkeypatch.setattr(ops_qcom.kgsl, 'IOCTL_KGSL_DEVICE_WAITTIMESTAMP_CTXTID', wait)
  if error is None: device._wait_signal(signal, 1, timeout=10)
  else:
    with pytest.raises(RuntimeError, match='QCOM signal wait timed out'): device._wait_signal(signal, 1, timeout=10)
  signal[0] = 1
  device._wait_signal(signal, 1, timeout=10)
  assert calls == ['read', 'wait']

def test_drain_preserves_blocked_submission():
  driver = QCOMDriver()
  context = KGSLDrawContext(1)
  driver.contexts[1] = context
  value = ctypes.c_uint32(0)
  wait = (qreg.cp_wait_reg_mem_0(function=mesa.WRITE_GE, poll=mesa.POLL_MEMORY),
          ctypes.addressof(value) & 0xffffffff, ctypes.addressof(value) >> 32,
          qreg.cp_wait_reg_mem_3(ref=1), qreg.cp_wait_reg_mem_4(mask=0xffffffff),
          qreg.cp_wait_reg_mem_5(delay_loop_cycles=32))
  command_words = (ctypes.c_uint32 * (len(wait) + 3))(
    pkt7_hdr(mesa.CP_WAIT_REG_MEM, len(wait)), *wait, pkt4_hdr(0x200, 1), 7)
  context.next_timestamp = 1
  driver.pending_submissions.append(KGSLSubmission(
    1, 1, ctypes.addressof(command_words), ctypes.sizeof(command_words)))

  driver._drain()
  assert context.completed_timestamp == 0
  assert len(driver.pending_submissions) == 1

  value.value = 1
  driver._drain()
  assert context.completed_timestamp == 1
  assert context.gpu.registers[0x200] == 7
  assert driver.pending_submissions == []

def test_drain_resumes_cross_context_wait_without_overtake_or_replay():
  driver = QCOMDriver()
  driver.contexts[1] = first = KGSLDrawContext(1, next_timestamp=2)
  driver.contexts[2] = second = KGSLDrawContext(1, next_timestamp=1)

  prefix = ctypes.c_uint32(0)
  flag = ctypes.c_uint32(0)
  order = ctypes.c_uint32(0)
  event = qreg.cp_event_write_0(event=mesa.CACHE_FLUSH_TS)
  wait = (
    pkt7_hdr(mesa.CP_WAIT_REG_MEM, 6),
    qreg.cp_wait_reg_mem_0(function=mesa.WRITE_GE, poll=mesa.POLL_MEMORY),
    ctypes.addressof(flag) & 0xffffffff, ctypes.addressof(flag) >> 32,
    qreg.cp_wait_reg_mem_3(ref=1), qreg.cp_wait_reg_mem_4(mask=0xffffffff),
    qreg.cp_wait_reg_mem_5(delay_loop_cycles=32),
  )
  # A1 waits after its prefix; A2 must stay behind it while B1 releases the wait.
  first_words = (
    pkt7_hdr(mesa.CP_EVENT_WRITE, 4), event,
    ctypes.addressof(prefix) & 0xffffffff, ctypes.addressof(prefix) >> 32, 1,
    *wait,
    pkt7_hdr(mesa.CP_EVENT_WRITE, 4), event,
    ctypes.addressof(order) & 0xffffffff, ctypes.addressof(order) >> 32, 1,
  )
  second_words = (
    pkt7_hdr(mesa.CP_EVENT_WRITE, 4), event,
    ctypes.addressof(order) & 0xffffffff, ctypes.addressof(order) >> 32, 2,
  )
  signal_words = (
    pkt7_hdr(mesa.CP_EVENT_WRITE, 4), event,
    ctypes.addressof(prefix) & 0xffffffff, ctypes.addressof(prefix) >> 32, 2,
    pkt7_hdr(mesa.CP_EVENT_WRITE, 4), event,
    ctypes.addressof(flag) & 0xffffffff, ctypes.addressof(flag) >> 32, 1,
  )
  first_buffer = (ctypes.c_uint32 * len(first_words))(*first_words)
  second_buffer = (ctypes.c_uint32 * len(second_words))(*second_words)
  signal_buffer = (ctypes.c_uint32 * len(signal_words))(*signal_words)
  first_submission = KGSLSubmission(1, 1, ctypes.addressof(first_buffer), ctypes.sizeof(first_buffer))
  second_submission = KGSLSubmission(1, 2, ctypes.addressof(second_buffer), ctypes.sizeof(second_buffer))
  signal_submission = KGSLSubmission(2, 1, ctypes.addressof(signal_buffer), ctypes.sizeof(signal_buffer))
  driver.pending_submissions = [first_submission, second_submission, signal_submission]

  driver._drain()

  assert (prefix.value, flag.value, order.value) == (2, 1, 2)
  assert (first.completed_timestamp, second.completed_timestamp) == (2, 1)
  assert driver.pending_submissions == []

def test_draw_contexts_have_independent_gpu_state():
  first = KGSLDrawContext(1)
  second = KGSLDrawContext(1)
  first.gpu.registers[0x200] = 1
  assert second.gpu.registers == {}

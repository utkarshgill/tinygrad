import ctypes, mmap, threading
import pytest

from tinygrad.runtime.autogen import kgsl, libc, mesa
from tinygrad.runtime.ops_qcom import data64_le, pkt4_hdr, pkt7_hdr, qreg
from test.mockgpu.qcom.emu import decode_ir3, execute_instructions
from test.mockgpu.qcom.qcomdriver import KGSLFileDesc, QCOMDriver, _ALLOC_FLAGS, _CONTEXT_FLAGS, _KGSL_IOCTL_REQUESTS, _timestamp_reached


def _context(driver):
  ctx = kgsl.struct_kgsl_drawctxt_create(flags=_CONTEXT_FLAGS)
  driver.kgsl_ioctl(0x13, ctypes.addressof(ctx))
  return ctx


def _allocation(driver, size=0x1000):
  alloc = kgsl.struct_kgsl_gpuobj_alloc(size=size, flags=_ALLOC_FLAGS, mmapsize=size)
  driver.kgsl_ioctl(0x45, ctypes.addressof(alloc))
  return alloc


def test_device_identity_and_unknown_ioctl():
  driver = QCOMDriver()
  info = kgsl.struct_kgsl_devinfo()
  prop = kgsl.struct_kgsl_device_getproperty(type=kgsl.KGSL_PROP_DEVICE_INFO,
    value=ctypes.addressof(info), sizebytes=ctypes.sizeof(info))
  assert driver.kgsl_ioctl(0x02, ctypes.addressof(prop)) == 0
  assert info.chip_id == 0x06030000
  prop = kgsl.struct_kgsl_device_getproperty(type=kgsl.KGSL_PROP_DEVICE_INFO, value=0, sizebytes=ctypes.sizeof(info))
  with pytest.raises(ValueError, match='device info buffer is null'):
    driver.kgsl_ioctl(0x02, ctypes.addressof(prop))
  with pytest.raises(NotImplementedError, match='unsupported KGSL ioctl'):
    driver.kgsl_ioctl(0, 0)


def test_ioctl_encoding_is_validated_at_file_boundary():
  driver = QCOMDriver()
  descriptor = KGSLFileDesc(1, driver)
  info = kgsl.struct_kgsl_devinfo()
  prop = kgsl.struct_kgsl_device_getproperty(type=kgsl.KGSL_PROP_DEVICE_INFO,
    value=ctypes.addressof(info), sizebytes=ctypes.sizeof(info))
  request = _KGSL_IOCTL_REQUESTS[0x02]
  assert descriptor.ioctl(1, request, ctypes.addressof(prop)) == 0
  assert info.chip_id == 0x06030000
  for invalid in (0x02, request ^ 1 << 30, request ^ 1 << 16, request ^ 1 << 8):
    with pytest.raises(NotImplementedError, match='unsupported KGSL ioctl request'):
      descriptor.ioctl(1, invalid, ctypes.addressof(prop))


def test_object_mapping_range_and_free():
  driver, alloc = QCOMDriver(), None
  alloc = _allocation(driver)
  assert (alloc.id, alloc.mmapsize) == (1, 0x1000)
  address = driver.kgsl_mmap(0, alloc.mmapsize, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED, alloc.id * 0x1000)
  try:
    driver.check_gpu_range(address, 4)
    driver.check_gpu_range(address + 0xffc, 4)
    with pytest.raises(ValueError, match='unmapped KGSL range'):
      driver.check_gpu_range(address + 0xffd, 4)
    free = kgsl.struct_kgsl_gpuobj_free(id=alloc.id)
    assert driver.kgsl_ioctl(0x46, ctypes.addressof(free)) == 0
    assert alloc.id not in driver.gpuobjs
    with pytest.raises(ValueError, match='unmapped KGSL range'):
      driver.check_gpu_range(address, 4)
  finally:
    libc.munmap(address, alloc.mmapsize)


def test_user_memory_mapping_range_and_free():
  driver = QCOMDriver()
  address = libc.mmap(0, 0x2000, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED | mmap.MAP_ANONYMOUS, -1, 0)
  if address == ctypes.c_void_p(-1).value: raise OSError('test mapping failed')
  try:
    mapping = kgsl.struct_kgsl_map_user_mem(hostptr=address, len=0x2000, memtype=kgsl.KGSL_USER_MEM_TYPE_ADDR)
    assert driver.kgsl_ioctl(0x15, ctypes.addressof(mapping)) == 0
    assert mapping.gpuaddr == address
    driver.check_gpu_range(address + 0x1ffc, 4)

    duplicate = kgsl.struct_kgsl_map_user_mem(hostptr=address, len=0x1000, memtype=kgsl.KGSL_USER_MEM_TYPE_ADDR)
    with pytest.raises(ValueError, match='overlapping KGSL user memory mapping'):
      driver.kgsl_ioctl(0x15, ctypes.addressof(duplicate))

    free = kgsl.struct_kgsl_sharedmem_free(gpuaddr=mapping.gpuaddr)
    assert driver.kgsl_ioctl(0x21, ctypes.addressof(free)) == 0
    with pytest.raises(ValueError, match='unmapped KGSL range'):
      driver.check_gpu_range(address, 4)
  finally:
    libc.munmap(address, 0x2000)


def test_mapped_range_index():
  driver = QCOMDriver()
  driver._add_gpu_range(0x3000, 0x1000)
  driver._add_gpu_range(0x1000, 0x1000)
  driver.check_gpu_range(0x1000, 4)
  driver.check_gpu_range(0x3ffc, 4)
  with pytest.raises(ValueError, match='unmapped KGSL range'):
    driver.check_gpu_range(0x2000, 4)
  with pytest.raises(ValueError, match='unmapped KGSL range'):
    driver.check_gpu_range(0x1ffc, 8)
  with pytest.raises(ValueError, match='overlapping KGSL range'):
    driver._add_gpu_range(0x1800, 0x1000)
  driver._remove_gpu_range(0x1000)
  with pytest.raises(ValueError, match='unmapped KGSL range'):
    driver.check_gpu_range(0x1000, 4)


def test_shader_global_store_checks_driver_mapping():
  driver = QCOMDriver()
  alloc = _allocation(driver)
  address = driver.kgsl_mmap(0, alloc.mmapsize, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED, alloc.id * 0x1000)
  try:
    inst = decode_ir3(bytes.fromhex('040080010007c6c0'))[0]  # stg.u32 g[r0.w], r0.z, 1
    mapped_word = address + alloc.mmapsize - 4
    regs = {('r', 0, 2): [0x11223344], ('r', 0, 3): [mapped_word & 0xffffffff], ('r', 1, 0): [mapped_word >> 32]}
    execute_instructions([inst], regs, 1, check_range=driver.check_gpu_range)
    assert ctypes.c_uint32.from_address(mapped_word).value == 0x11223344

    out_of_range = mapped_word + 1
    regs[('r', 0, 3)], regs[('r', 1, 0)] = [out_of_range & 0xffffffff], [out_of_range >> 32]
    with pytest.raises(ValueError, match='unmapped KGSL range'):
      execute_instructions([inst], regs, 1, check_range=driver.check_gpu_range)
  finally:
    libc.munmap(address, alloc.mmapsize)


def test_command_submission_advances_context_timestamp():
  driver = QCOMDriver()
  ctx, alloc = _context(driver), _allocation(driver)
  address = driver.kgsl_mmap(0, alloc.mmapsize, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED, alloc.id * 0x1000)
  try:
    ctypes.c_uint32.from_address(address).value = pkt7_hdr(mesa.CP_WAIT_FOR_IDLE, 0)
    obj = kgsl.struct_kgsl_command_object(gpuaddr=address, size=4, flags=kgsl.KGSL_CMDLIST_IB)
    cmd = kgsl.struct_kgsl_gpu_command(cmdlist=ctypes.addressof(obj), cmdsize=ctypes.sizeof(obj),
      numcmds=1, context_id=ctx.drawctxt_id)
    assert driver.kgsl_ioctl(0x4a, ctypes.addressof(cmd)) == 0
    assert cmd.timestamp == 1
    wait = kgsl.struct_kgsl_device_waittimestamp_ctxtid(
      context_id=ctx.drawctxt_id, timestamp=1, timeout=0xffffffff)
    assert driver.kgsl_ioctl(0x07, ctypes.addressof(wait)) == 0
    wait.timestamp, wait.timeout = 2, 1
    with pytest.raises(ValueError, match='unissued KGSL timestamp'):
      driver.kgsl_ioctl(0x07, ctypes.addressof(wait))
  finally:
    libc.munmap(address, alloc.mmapsize)


def test_invalid_shader_fails_through_submission():
  driver = QCOMDriver()
  ctx, alloc = _context(driver), _allocation(driver)
  address = driver.kgsl_mmap(0, alloc.mmapsize, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED, alloc.id * 0x1000)
  try:
    shader, constants, command = address, address + 0x100, address + 0x200
    ctypes.c_uint64.from_address(shader).value = 0xffffffffffffffff
    shader_state = qreg.cp_load_state6_0(state_type=mesa.ST_SHADER, state_src=mesa.SS6_INDIRECT,
      state_block=mesa.SB6_CS_SHADER, num_unit=1)
    constant_state = qreg.cp_load_state6_0(state_type=mesa.ST_CONSTANTS, state_src=mesa.SS6_INDIRECT,
      state_block=mesa.SB6_CS_SHADER, num_unit=1)
    dispatch = (0, qreg.cp_exec_cs_1(ngroups_x=1), qreg.cp_exec_cs_2(ngroups_y=1), qreg.cp_exec_cs_3(_ngroups_z=1))
    words = [
      pkt4_hdr(mesa.REG_A6XX_SP_CS_NDRANGE_0, 1), qreg.a6xx_sp_cs_ndrange_0(kerneldim=3),
      pkt4_hdr(mesa.REG_A6XX_SP_CS_INSTR_SIZE, 1), qreg.a6xx_sp_cs_instr_size(1),
      pkt4_hdr(mesa.REG_A6XX_SP_CS_CONST_CONFIG_0, 1), qreg.a6xx_sp_cs_const_config_0(
        wgidconstid=0xfc, wgsizeconstid=0xfc, wgoffsetconstid=0xfc, localidregid=0xfc),
      pkt7_hdr(mesa.CP_LOAD_STATE6_FRAG, 3), constant_state, *data64_le(constants),
      pkt7_hdr(mesa.CP_LOAD_STATE6_FRAG, 3), shader_state, *data64_le(shader),
      pkt7_hdr(mesa.CP_EXEC_CS, len(dispatch)), *dispatch,
    ]
    (ctypes.c_uint32 * len(words)).from_address(command)[:] = words
    obj = kgsl.struct_kgsl_command_object(gpuaddr=command, size=len(words) * 4, flags=kgsl.KGSL_CMDLIST_IB)
    cmd = kgsl.struct_kgsl_gpu_command(cmdlist=ctypes.addressof(obj), cmdsize=ctypes.sizeof(obj),
      numcmds=1, context_id=ctx.drawctxt_id)
    with pytest.raises(ValueError, match='invalid IR3 instruction encoding'):
      driver.kgsl_ioctl(0x4a, ctypes.addressof(cmd))
    assert driver.contexts[ctx.drawctxt_id].completed_timestamp == 0
    assert driver.pending == []
    assert driver.contexts[ctx.drawctxt_id].faulted
    with pytest.raises(RuntimeError, match='faulted KGSL context'):
      driver.kgsl_ioctl(0x4a, ctypes.addressof(cmd))
    assert driver.kgsl_ioctl(0x46, ctypes.addressof(kgsl.struct_kgsl_gpuobj_free(id=alloc.id))) == 0
  finally:
    libc.munmap(address, alloc.mmapsize)


def test_context_accepts_runtime_priority_field():
  driver = QCOMDriver()
  flags = (_CONTEXT_FLAGS & ~kgsl.KGSL_CONTEXT_PRIORITY_MASK) | 3 << kgsl.KGSL_CONTEXT_PRIORITY_SHIFT
  context = kgsl.struct_kgsl_drawctxt_create(flags=flags)
  assert driver.kgsl_ioctl(0x13, ctypes.addressof(context)) == 0
  assert context.drawctxt_id == 1


def test_blocked_submission_resumes_after_later_signal():
  driver = QCOMDriver()
  waiting_ctx, signaling_ctx, alloc = _context(driver), _context(driver), _allocation(driver)
  address = driver.kgsl_mmap(0, alloc.mmapsize, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED, alloc.id * 0x1000)
  try:
    signal = address + 0x200
    wait = (qreg.cp_wait_reg_mem_0(function=mesa.WRITE_GE, poll=mesa.POLL_MEMORY),
            *data64_le(signal), qreg.cp_wait_reg_mem_3(ref=1),
            qreg.cp_wait_reg_mem_4(mask=0xffffffff), qreg.cp_wait_reg_mem_5(delay_loop_cycles=32))
    finish = (qreg.cp_event_write_0(event=mesa.CACHE_FLUSH_TS), *data64_le(signal), 2)
    wake = (qreg.cp_event_write_0(event=mesa.CACHE_FLUSH_TS), *data64_le(signal), 1)
    first = [pkt7_hdr(mesa.CP_WAIT_REG_MEM, len(wait)), *wait, pkt7_hdr(mesa.CP_EVENT_WRITE, len(finish)), *finish]
    second = [pkt7_hdr(mesa.CP_EVENT_WRITE, len(wake)), *wake]
    (ctypes.c_uint32 * len(first)).from_address(address)[:] = first
    (ctypes.c_uint32 * len(second)).from_address(address + 0x100)[:] = second

    def submit(context_id, command_address, size):
      obj = kgsl.struct_kgsl_command_object(gpuaddr=command_address, size=size, flags=kgsl.KGSL_CMDLIST_IB)
      cmd = kgsl.struct_kgsl_gpu_command(cmdlist=ctypes.addressof(obj), cmdsize=ctypes.sizeof(obj),
        numcmds=1, context_id=context_id)
      assert driver.kgsl_ioctl(0x4a, ctypes.addressof(cmd)) == 0
      return cmd.timestamp

    assert submit(waiting_ctx.drawctxt_id, address, len(first) * 4) == 1
    assert driver.contexts[waiting_ctx.drawctxt_id].completed_timestamp == 0
    free = kgsl.struct_kgsl_gpuobj_free(id=alloc.id)
    assert submit(signaling_ctx.drawctxt_id, address + 0x100, len(second) * 4) == 1
    assert ctypes.c_uint32.from_address(signal).value == 2
    assert driver.contexts[waiting_ctx.drawctxt_id].completed_timestamp == 1
    assert driver.contexts[signaling_ctx.drawctxt_id].completed_timestamp == 1
    assert driver.pending == []
    assert driver.kgsl_ioctl(0x46, ctypes.addressof(free)) == 0
  finally:
    libc.munmap(address, alloc.mmapsize)


def test_free_command_memory_faults_pending_submission():
  driver = QCOMDriver()
  ctx, alloc = _context(driver), _allocation(driver)
  address = driver.kgsl_mmap(0, alloc.mmapsize, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED, alloc.id * 0x1000)
  mapped = True
  try:
    signal = address + 0x100
    wait = (qreg.cp_wait_reg_mem_0(function=mesa.WRITE_GE, poll=mesa.POLL_MEMORY),
            *data64_le(signal), qreg.cp_wait_reg_mem_3(ref=1),
            qreg.cp_wait_reg_mem_4(mask=0xffffffff), qreg.cp_wait_reg_mem_5(delay_loop_cycles=32))
    words = [pkt7_hdr(mesa.CP_WAIT_REG_MEM, len(wait)), *wait]
    (ctypes.c_uint32 * len(words)).from_address(address)[:] = words
    obj = kgsl.struct_kgsl_command_object(gpuaddr=address, size=len(words) * 4, flags=kgsl.KGSL_CMDLIST_IB)
    cmd = kgsl.struct_kgsl_gpu_command(cmdlist=ctypes.addressof(obj), cmdsize=ctypes.sizeof(obj),
      numcmds=1, context_id=ctx.drawctxt_id)
    assert driver.kgsl_ioctl(0x4a, ctypes.addressof(cmd)) == 0
    assert len(driver.pending) == 1

    free = kgsl.struct_kgsl_gpuobj_free(id=alloc.id)
    assert driver.kgsl_ioctl(0x46, ctypes.addressof(free)) == 0
    assert libc.munmap(address, alloc.mmapsize) == 0
    mapped = False
    with pytest.raises(ValueError, match='unmapped KGSL range'):
      driver._drain(ctx.drawctxt_id)
    assert driver.contexts[ctx.drawctxt_id].faulted
    assert driver.pending == []
  finally:
    if mapped: libc.munmap(address, alloc.mmapsize)


def test_free_indirect_memory_faults_pending_submission():
  driver = QCOMDriver()
  ctx, command_alloc, signal_alloc = _context(driver), _allocation(driver), _allocation(driver)
  command_address = driver.kgsl_mmap(0, command_alloc.mmapsize, mmap.PROT_READ | mmap.PROT_WRITE,
    mmap.MAP_SHARED, command_alloc.id * 0x1000)
  signal_address = driver.kgsl_mmap(0, signal_alloc.mmapsize, mmap.PROT_READ | mmap.PROT_WRITE,
    mmap.MAP_SHARED, signal_alloc.id * 0x1000)
  signal_mapped = True
  try:
    wait = (qreg.cp_wait_reg_mem_0(function=mesa.WRITE_GE, poll=mesa.POLL_MEMORY),
            *data64_le(signal_address), qreg.cp_wait_reg_mem_3(ref=1),
            qreg.cp_wait_reg_mem_4(mask=0xffffffff), qreg.cp_wait_reg_mem_5(delay_loop_cycles=32))
    words = [pkt7_hdr(mesa.CP_WAIT_REG_MEM, len(wait)), *wait]
    (ctypes.c_uint32 * len(words)).from_address(command_address)[:] = words
    obj = kgsl.struct_kgsl_command_object(gpuaddr=command_address, size=len(words) * 4, flags=kgsl.KGSL_CMDLIST_IB)
    cmd = kgsl.struct_kgsl_gpu_command(cmdlist=ctypes.addressof(obj), cmdsize=ctypes.sizeof(obj),
      numcmds=1, context_id=ctx.drawctxt_id)
    assert driver.kgsl_ioctl(0x4a, ctypes.addressof(cmd)) == 0
    assert len(driver.pending) == 1

    free = kgsl.struct_kgsl_gpuobj_free(id=signal_alloc.id)
    assert driver.kgsl_ioctl(0x46, ctypes.addressof(free)) == 0
    assert libc.munmap(signal_address, signal_alloc.mmapsize) == 0
    signal_mapped = False
    with pytest.raises(ValueError, match='unmapped KGSL range'):
      driver._drain(ctx.drawctxt_id)
    assert driver.contexts[ctx.drawctxt_id].faulted
    assert driver.pending == []
  finally:
    libc.munmap(command_address, command_alloc.mmapsize)
    if signal_mapped: libc.munmap(signal_address, signal_alloc.mmapsize)


@pytest.mark.parametrize('timeout', (0, 0xffffffff))
def test_wait_timestamp_blocks_for_host_signal(timeout):
  driver = QCOMDriver()
  ctx, alloc = _context(driver), _allocation(driver)
  address = driver.kgsl_mmap(0, alloc.mmapsize, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED, alloc.id * 0x1000)
  worker = None
  try:
    signal = address + 0x200
    wait = (qreg.cp_wait_reg_mem_0(function=mesa.WRITE_GE, poll=mesa.POLL_MEMORY),
            *data64_le(signal), qreg.cp_wait_reg_mem_3(ref=1),
            qreg.cp_wait_reg_mem_4(mask=0xffffffff), qreg.cp_wait_reg_mem_5(delay_loop_cycles=32))
    words = [pkt7_hdr(mesa.CP_WAIT_REG_MEM, len(wait)), *wait]
    (ctypes.c_uint32 * len(words)).from_address(address)[:] = words
    obj = kgsl.struct_kgsl_command_object(gpuaddr=address, size=len(words) * 4, flags=kgsl.KGSL_CMDLIST_IB)
    cmd = kgsl.struct_kgsl_gpu_command(cmdlist=ctypes.addressof(obj), cmdsize=ctypes.sizeof(obj),
      numcmds=1, context_id=ctx.drawctxt_id)
    assert driver.kgsl_ioctl(0x4a, ctypes.addressof(cmd)) == 0

    finite_wait = kgsl.struct_kgsl_device_waittimestamp_ctxtid(
      context_id=ctx.drawctxt_id, timestamp=cmd.timestamp, timeout=1)
    with pytest.raises(TimeoutError, match='incomplete KGSL timestamp'):
      driver.kgsl_ioctl(0x07, ctypes.addressof(finite_wait))

    def release_signal():
      threading.Event().wait(0.02)
      ctypes.c_uint32.from_address(signal).value = 1

    worker = threading.Thread(target=release_signal)
    worker.start()
    timestamp_wait = kgsl.struct_kgsl_device_waittimestamp_ctxtid(
      context_id=ctx.drawctxt_id, timestamp=cmd.timestamp, timeout=timeout)
    assert driver.kgsl_ioctl(0x07, ctypes.addressof(timestamp_wait)) == 0
    worker.join(timeout=1)
    assert not worker.is_alive()
    assert driver.contexts[ctx.drawctxt_id].completed_timestamp == cmd.timestamp
  finally:
    if worker is not None: worker.join(timeout=1)
    libc.munmap(address, alloc.mmapsize)


def test_default_timestamp_timeout_is_finite():
  driver = QCOMDriver(wait_timeout=1)
  ctx, alloc = _context(driver), _allocation(driver)
  address = driver.kgsl_mmap(0, alloc.mmapsize, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED, alloc.id * 0x1000)
  try:
    signal = address + 0x200
    wait = (qreg.cp_wait_reg_mem_0(function=mesa.WRITE_GE, poll=mesa.POLL_MEMORY),
            *data64_le(signal), qreg.cp_wait_reg_mem_3(ref=1),
            qreg.cp_wait_reg_mem_4(mask=0xffffffff), qreg.cp_wait_reg_mem_5(delay_loop_cycles=32))
    words = [pkt7_hdr(mesa.CP_WAIT_REG_MEM, len(wait)), *wait]
    (ctypes.c_uint32 * len(words)).from_address(address)[:] = words
    obj = kgsl.struct_kgsl_command_object(gpuaddr=address, size=len(words) * 4, flags=kgsl.KGSL_CMDLIST_IB)
    cmd = kgsl.struct_kgsl_gpu_command(cmdlist=ctypes.addressof(obj), cmdsize=ctypes.sizeof(obj),
      numcmds=1, context_id=ctx.drawctxt_id)
    assert driver.kgsl_ioctl(0x4a, ctypes.addressof(cmd)) == 0

    timestamp_wait = kgsl.struct_kgsl_device_waittimestamp_ctxtid(
      context_id=ctx.drawctxt_id, timestamp=cmd.timestamp, timeout=0xffffffff)
    with pytest.raises(TimeoutError, match='incomplete KGSL timestamp'):
      driver.kgsl_ioctl(0x07, ctypes.addressof(timestamp_wait))
    assert len(driver.pending) == 1
    assert driver.contexts[ctx.drawctxt_id].completed_timestamp == 0
  finally:
    libc.munmap(address, alloc.mmapsize)


def test_context_timestamp_wraps():
  driver = QCOMDriver()
  ctx, alloc = _context(driver), _allocation(driver)
  context = driver.contexts[ctx.drawctxt_id]
  context.completed_timestamp = context.next_timestamp = 0xffffffff
  address = driver.kgsl_mmap(0, alloc.mmapsize, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED, alloc.id * 0x1000)
  try:
    ctypes.c_uint32.from_address(address).value = pkt7_hdr(mesa.CP_WAIT_FOR_IDLE, 0)
    obj = kgsl.struct_kgsl_command_object(gpuaddr=address, size=4, flags=kgsl.KGSL_CMDLIST_IB)
    cmd = kgsl.struct_kgsl_gpu_command(cmdlist=ctypes.addressof(obj), cmdsize=ctypes.sizeof(obj),
      numcmds=1, context_id=ctx.drawctxt_id)
    assert driver.kgsl_ioctl(0x4a, ctypes.addressof(cmd)) == 0
    assert cmd.timestamp == 0
    assert context.completed_timestamp == 0
    wait = kgsl.struct_kgsl_device_waittimestamp_ctxtid(context_id=ctx.drawctxt_id, timestamp=0, timeout=1)
    assert driver.kgsl_ioctl(0x07, ctypes.addressof(wait)) == 0
  finally:
    libc.munmap(address, alloc.mmapsize)


def test_timestamp_rollover_window():
  assert _timestamp_reached(0, 0xffffffff)
  assert _timestamp_reached(0, 0x80000000)
  assert not _timestamp_reached(0x80000000, 0)


def test_blocked_submission_preserves_context_fifo():
  driver = QCOMDriver()
  ctx, alloc = _context(driver), _allocation(driver)
  address = driver.kgsl_mmap(0, alloc.mmapsize, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED, alloc.id * 0x1000)
  try:
    signal = address + 0x200
    wait = (qreg.cp_wait_reg_mem_0(function=mesa.WRITE_GE, poll=mesa.POLL_MEMORY),
            *data64_le(signal), qreg.cp_wait_reg_mem_3(ref=1),
            qreg.cp_wait_reg_mem_4(mask=0xffffffff), qreg.cp_wait_reg_mem_5(delay_loop_cycles=32))
    event = (qreg.cp_event_write_0(event=mesa.CACHE_FLUSH_TS), *data64_le(signal), 2)
    commands = ([pkt7_hdr(mesa.CP_WAIT_REG_MEM, len(wait)), *wait], [pkt7_hdr(mesa.CP_EVENT_WRITE, len(event)), *event])

    for index, words in enumerate(commands):
      command_address = address + index * 0x100
      (ctypes.c_uint32 * len(words)).from_address(command_address)[:] = list(words)
      obj = kgsl.struct_kgsl_command_object(gpuaddr=command_address, size=len(words) * 4, flags=kgsl.KGSL_CMDLIST_IB)
      cmd = kgsl.struct_kgsl_gpu_command(cmdlist=ctypes.addressof(obj), cmdsize=ctypes.sizeof(obj),
        numcmds=1, context_id=ctx.drawctxt_id)
      assert driver.kgsl_ioctl(0x4a, ctypes.addressof(cmd)) == 0

    assert ctypes.c_uint32.from_address(signal).value == 0
    assert driver.contexts[ctx.drawctxt_id].completed_timestamp == 0
    assert len(driver.pending) == 2

    ctypes.c_uint32.from_address(signal).value = 1
    wait_timestamp = kgsl.struct_kgsl_device_waittimestamp_ctxtid(context_id=ctx.drawctxt_id, timestamp=2)
    assert driver.kgsl_ioctl(0x07, ctypes.addressof(wait_timestamp)) == 0
    assert ctypes.c_uint32.from_address(signal).value == 2
    assert driver.contexts[ctx.drawctxt_id].completed_timestamp == 2
    assert driver.pending == []
  finally:
    libc.munmap(address, alloc.mmapsize)


def test_contexts_keep_separate_pm4_state():
  driver = QCOMDriver()
  first_ctx, second_ctx, alloc = _context(driver), _context(driver), _allocation(driver)
  address = driver.kgsl_mmap(0, alloc.mmapsize, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED, alloc.id * 0x1000)
  try:
    register = mesa.REG_A6XX_SP_UPDATE_CNTL
    for index, (context_id, value) in enumerate(((first_ctx.drawctxt_id, 1), (second_ctx.drawctxt_id, 2))):
      words = (pkt4_hdr(register, 1), value)
      command_address = address + index * 0x100
      (ctypes.c_uint32 * len(words)).from_address(command_address)[:] = list(words)
      obj = kgsl.struct_kgsl_command_object(gpuaddr=command_address, size=len(words) * 4, flags=kgsl.KGSL_CMDLIST_IB)
      cmd = kgsl.struct_kgsl_gpu_command(cmdlist=ctypes.addressof(obj), cmdsize=ctypes.sizeof(obj),
        numcmds=1, context_id=context_id)
      assert driver.kgsl_ioctl(0x4a, ctypes.addressof(cmd)) == 0

    assert driver.contexts[first_ctx.drawctxt_id].gpu.regs[register] == 1
    assert driver.contexts[second_ctx.drawctxt_id].gpu.regs[register] == 2
  finally:
    libc.munmap(address, alloc.mmapsize)


def test_completed_context_wait_does_not_execute_other_context():
  driver = QCOMDriver()
  completed_ctx, faulting_ctx, alloc = _context(driver), _context(driver), _allocation(driver)
  address = driver.kgsl_mmap(0, alloc.mmapsize, mmap.PROT_READ | mmap.PROT_WRITE, mmap.MAP_SHARED, alloc.id * 0x1000)
  try:
    signal = address + 0x300
    first = [pkt7_hdr(mesa.CP_WAIT_FOR_IDLE, 0)]
    wait = (qreg.cp_wait_reg_mem_0(function=mesa.WRITE_GE, poll=mesa.POLL_MEMORY),
            *data64_le(signal), qreg.cp_wait_reg_mem_3(ref=1),
            qreg.cp_wait_reg_mem_4(mask=0xffffffff), qreg.cp_wait_reg_mem_5(delay_loop_cycles=32))
    second = [pkt7_hdr(mesa.CP_WAIT_REG_MEM, len(wait)), *wait, pkt7_hdr(mesa.CP_NOP, 0)]

    def submit(context_id, command_address, words):
      (ctypes.c_uint32 * len(words)).from_address(command_address)[:] = words
      obj = kgsl.struct_kgsl_command_object(gpuaddr=command_address, size=len(words) * 4, flags=kgsl.KGSL_CMDLIST_IB)
      cmd = kgsl.struct_kgsl_gpu_command(cmdlist=ctypes.addressof(obj), cmdsize=ctypes.sizeof(obj),
        numcmds=1, context_id=context_id)
      assert driver.kgsl_ioctl(0x4a, ctypes.addressof(cmd)) == 0
      return cmd.timestamp

    assert submit(completed_ctx.drawctxt_id, address, first) == 1
    assert submit(faulting_ctx.drawctxt_id, address + 0x100, second) == 1
    ctypes.c_uint32.from_address(signal).value = 1
    timestamp_wait = kgsl.struct_kgsl_device_waittimestamp_ctxtid(context_id=completed_ctx.drawctxt_id, timestamp=1)
    assert driver.kgsl_ioctl(0x07, ctypes.addressof(timestamp_wait)) == 0
    assert not driver.contexts[faulting_ctx.drawctxt_id].faulted
    with pytest.raises(NotImplementedError, match='unsupported PM4 opcode'):
      driver._drain()
    assert driver.contexts[faulting_ctx.drawctxt_id].faulted
  finally:
    libc.munmap(address, alloc.mmapsize)


def test_invalid_context_and_mapping_fail_closed():
  driver = QCOMDriver()
  wait = kgsl.struct_kgsl_device_waittimestamp_ctxtid(context_id=99, timestamp=0)
  with pytest.raises(ValueError, match='invalid KGSL context'):
    driver.kgsl_ioctl(0x07, ctypes.addressof(wait))
  alloc = _allocation(driver)
  with pytest.raises(ValueError, match='not page aligned'):
    driver.kgsl_mmap(0, alloc.mmapsize, mmap.PROT_READ, mmap.MAP_SHARED, alloc.id * 0x1000 + 1)


def test_invalid_allocation_and_duplicate_mapping_fail_closed():
  driver = QCOMDriver()
  for size in (0, 1, 0xfff, 0x1001):
    alloc = kgsl.struct_kgsl_gpuobj_alloc(size=size, flags=_ALLOC_FLAGS)
    with pytest.raises(ValueError, match='invalid KGSL allocation size'):
      driver.kgsl_ioctl(0x45, ctypes.addressof(alloc))

  alloc = _allocation(driver)
  assert alloc.id == 1
  with pytest.raises(NotImplementedError, match='unsupported KGSL object mapping form'):
    driver.kgsl_mmap(0, alloc.mmapsize, mmap.PROT_READ, mmap.MAP_SHARED, alloc.id * 0x1000)
  address = driver.kgsl_mmap(0, alloc.mmapsize, mmap.PROT_READ | mmap.PROT_WRITE,
                             mmap.MAP_SHARED, alloc.id * 0x1000)
  try:
    with pytest.raises(ValueError, match='already mapped'):
      driver.kgsl_mmap(0, alloc.mmapsize, mmap.PROT_READ | mmap.PROT_WRITE,
                       mmap.MAP_SHARED, alloc.id * 0x1000)
  finally:
    libc.munmap(address, alloc.mmapsize)

  unsupported_free = kgsl.struct_kgsl_gpuobj_free(id=alloc.id, flags=1)
  with pytest.raises(NotImplementedError, match='unsupported KGSL object free form'):
    driver.kgsl_ioctl(0x46, ctypes.addressof(unsupported_free))


def test_unsupported_driver_forms_fail_closed():
  driver = QCOMDriver()
  context = kgsl.struct_kgsl_drawctxt_create(flags=0)
  with pytest.raises(NotImplementedError, match='unsupported KGSL context flags'):
    driver.kgsl_ioctl(0x13, ctypes.addressof(context))

  allocation = kgsl.struct_kgsl_gpuobj_alloc(size=0x1000, flags=0)
  with pytest.raises(NotImplementedError, match='unsupported KGSL allocation form'):
    driver.kgsl_ioctl(0x45, ctypes.addressof(allocation))

  context = _context(driver)
  command = kgsl.struct_kgsl_gpu_command(context_id=context.drawctxt_id, flags=1)
  with pytest.raises(NotImplementedError, match='unsupported KGSL command metadata'):
    driver.kgsl_ioctl(0x4a, ctypes.addressof(command))

  command_object = kgsl.struct_kgsl_command_object(offset=4, gpuaddr=1, size=4, flags=kgsl.KGSL_CMDLIST_IB)
  command = kgsl.struct_kgsl_gpu_command(cmdlist=ctypes.addressof(command_object),
    cmdsize=ctypes.sizeof(command_object), numcmds=1, context_id=context.drawctxt_id)
  with pytest.raises(NotImplementedError, match='unsupported KGSL command object metadata'):
    driver.kgsl_ioctl(0x4a, ctypes.addressof(command))


def test_power_constraint_validates_nested_buffer():
  driver, context = QCOMDriver(), None
  context = _context(driver)
  constraint = kgsl.struct_kgsl_device_constraint(type=kgsl.KGSL_CONSTRAINT_PWRLEVEL,
    context_id=context.drawctxt_id, size=0)
  prop = kgsl.struct_kgsl_device_getproperty(type=kgsl.KGSL_PROP_PWR_CONSTRAINT,
    value=ctypes.addressof(constraint), sizebytes=ctypes.sizeof(constraint))
  with pytest.raises(ValueError, match='power level is too small'):
    driver.kgsl_ioctl(0x32, ctypes.addressof(prop))

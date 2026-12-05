import ctypes
import pytest

from tinygrad.runtime.autogen import mesa
from tinygrad.runtime.ops_qcom import data64_le, pkt4_hdr, pkt7_hdr, qreg
import test.mockgpu.qcom.qcomgpu as qcomgpu
from test.mockgpu.qcom.qcomgpu import QCOMGPU, decode_pm4


def test_pm4_packet_boundaries():
  words = [pkt4_hdr(mesa.REG_A6XX_SP_UPDATE_CNTL, 2), 1, 2, pkt7_hdr(mesa.CP_WAIT_FOR_IDLE, 0)]
  assert decode_pm4(words) == [
    (4, mesa.REG_A6XX_SP_UPDATE_CNTL, (1, 2)), (7, mesa.CP_WAIT_FOR_IDLE, ())]
  with pytest.raises(ValueError, match='truncated PM4 packet'):
    decode_pm4([pkt4_hdr(mesa.REG_A6XX_SP_UPDATE_CNTL, 2), 1])
  with pytest.raises(ValueError, match='invalid PM4 type 7 header'):
    decode_pm4([pkt7_hdr(mesa.CP_WAIT_FOR_IDLE, 0) ^ 1 << 23])
  with pytest.raises(ValueError, match='invalid PM4 type 4 header'):
    decode_pm4([pkt4_hdr(mesa.REG_A6XX_SP_UPDATE_CNTL, 1) | 1 << 26, 0])
  with pytest.raises(ValueError, match='empty PM4 type 4 packet'):
    decode_pm4([pkt4_hdr(mesa.REG_A6XX_SP_UPDATE_CNTL, 0)])
  with pytest.raises(ValueError, match='unsigned 32-bit'):
    decode_pm4([-1])
  with pytest.raises(ValueError, match='exceeds register space'):
    decode_pm4([pkt4_hdr(0x3ffff, 2), 0, 0])


def test_register_packet_updates_consecutive_registers():
  reg = mesa.REG_A6XX_SP_UPDATE_CNTL
  gpu = QCOMGPU()
  gpu.execute([pkt4_hdr(reg, 2), 10, 20])
  assert gpu.regs == {reg: 10, reg + 1: 20}


def test_shader_instruction_size_rejects_reserved_bits():
  gpu = QCOMGPU()
  key = (mesa.SB6_CS_SHADER, mesa.ST_SHADER)
  gpu.regs[mesa.REG_A6XX_SP_CS_INSTR_SIZE] = 1 << 28 | 1
  gpu.state_units[key] = 1
  gpu.state_data[key] = bytes(128)
  with pytest.raises(ValueError, match='reserved A6XX shader instruction size bits'):
    gpu.shader_image()


def test_memory_packets_check_ranges_and_write():
  value = ctypes.c_uint32(5)
  checked = []
  wait = (qreg.cp_wait_reg_mem_0(function=mesa.WRITE_GE, poll=mesa.POLL_MEMORY),
          *data64_le(ctypes.addressof(value)), qreg.cp_wait_reg_mem_3(ref=4),
          qreg.cp_wait_reg_mem_4(mask=0xffffffff), qreg.cp_wait_reg_mem_5(delay_loop_cycles=32))
  event = (qreg.cp_event_write_0(event=mesa.CACHE_FLUSH_TS),
           *data64_le(ctypes.addressof(value)), 7)
  gpu = QCOMGPU(check_range=lambda address, size: checked.append((address, size)))
  gpu.execute([pkt7_hdr(mesa.CP_WAIT_REG_MEM, len(wait)), *wait,
               pkt7_hdr(mesa.CP_EVENT_WRITE, len(event)), *event])
  assert value.value == 7
  assert checked == [(ctypes.addressof(value), 4)] * 2


def test_runtime_control_packets(monkeypatch):
  timestamp = ctypes.c_uint64()
  checked = []
  monkeypatch.setattr(qcomgpu.time, 'perf_counter_ns', lambda: 125_000_000)
  marker = (qreg.a6xx_cp_set_marker_0(mode=mesa.RM6_COMPUTE),)
  counter = (qreg.cp_reg_to_mem_0(reg=mesa.REG_A6XX_CP_ALWAYS_ON_COUNTER, cnt=2, _64b=True),
             *data64_le(ctypes.addressof(timestamp)))
  words = [pkt7_hdr(mesa.CP_SET_MARKER, len(marker)), *marker,
           pkt7_hdr(mesa.CP_WAIT_FOR_IDLE, 0),
           pkt7_hdr(mesa.CP_WAIT_MEM_WRITES, 0),
           pkt7_hdr(mesa.CP_EVENT_WRITE, 1), mesa.CACHE_INVALIDATE,
           pkt7_hdr(mesa.CP_REG_TO_MEM, len(counter)), *counter]
  QCOMGPU(check_range=lambda address, size: checked.append((address, size))).execute(words)
  assert timestamp.value == 2_400_000
  assert checked == [(ctypes.addressof(timestamp), 8)]


def test_blocked_wait_returns_packet_cursor():
  value = ctypes.c_uint32(0)
  wait = (qreg.cp_wait_reg_mem_0(function=mesa.WRITE_GE, poll=mesa.POLL_MEMORY),
          *data64_le(ctypes.addressof(value)), qreg.cp_wait_reg_mem_3(ref=1),
          qreg.cp_wait_reg_mem_4(mask=0xffffffff), qreg.cp_wait_reg_mem_5(delay_loop_cycles=32))
  event = (qreg.cp_event_write_0(event=mesa.CACHE_FLUSH_TS),
           *data64_le(ctypes.addressof(value)), 2)
  words = [pkt7_hdr(mesa.CP_WAIT_REG_MEM, len(wait)), *wait,
           pkt7_hdr(mesa.CP_EVENT_WRITE, len(event)), *event]
  gpu = QCOMGPU()
  assert gpu.execute(words) == 0
  assert value.value == 0
  value.value = 1
  assert gpu.execute(words, 0) is None
  assert value.value == 2


def test_wait_mask_applies_only_to_polled_value():
  # Qualcomm KGSL defines mask as the value applied to the polled register value:
  # https://android.googlesource.com/kernel/msm/+/2db776e4f994f895799dd7cb47397db6bfe1e616/drivers/gpu/msm/adreno_iommu.c
  value = ctypes.c_uint32(0x101)
  wait = (qreg.cp_wait_reg_mem_0(function=mesa.WRITE_GE, poll=mesa.POLL_MEMORY),
          *data64_le(ctypes.addressof(value)), qreg.cp_wait_reg_mem_3(ref=0x101),
          qreg.cp_wait_reg_mem_4(mask=0xff), qreg.cp_wait_reg_mem_5(delay_loop_cycles=32))
  gpu = QCOMGPU()
  assert gpu.execute([pkt7_hdr(mesa.CP_WAIT_REG_MEM, len(wait)), *wait]) == 0


def test_load_state_and_dispatch():
  image = (ctypes.c_ubyte * 128)(*range(128))
  calls = []
  gpu = QCOMGPU(lambda code, grid, local: calls.append((code, grid, local)))
  shader_state = qreg.cp_load_state6_0(state_type=mesa.ST_SHADER, state_src=mesa.SS6_INDIRECT,
    state_block=mesa.SB6_CS_SHADER, num_unit=1)
  gpu.regs[mesa.REG_A6XX_SP_CS_NDRANGE_0] = qreg.a6xx_sp_cs_ndrange_0(
    kerneldim=3, localsizex=4, localsizey=5, localsizez=6)
  gpu.regs[mesa.REG_A6XX_SP_CS_INSTR_SIZE] = qreg.a6xx_sp_cs_instr_size(1)
  dispatch = (0, qreg.cp_exec_cs_1(ngroups_x=2), qreg.cp_exec_cs_2(ngroups_y=3), qreg.cp_exec_cs_3(_ngroups_z=4))
  gpu.execute([pkt7_hdr(mesa.CP_LOAD_STATE6_FRAG, 3), shader_state, *data64_le(ctypes.addressof(image)),
               pkt7_hdr(mesa.CP_EXEC_CS, len(dispatch)), *dispatch])
  assert calls == [(bytes(image), (2, 3, 4), (5, 6, 7))]


def test_compute_constant_state_uses_vec4_units():
  constants = (ctypes.c_uint32 * 4)(1, 2, 3, 4)
  checked = []
  gpu = QCOMGPU(check_range=lambda address, size: checked.append((address, size)))
  state = qreg.cp_load_state6_0(state_type=mesa.ST_CONSTANTS, state_src=mesa.SS6_INDIRECT,
    state_block=mesa.SB6_CS_SHADER, num_unit=1)
  address = ctypes.addressof(constants)
  gpu.execute([pkt7_hdr(mesa.CP_LOAD_STATE6_FRAG, 3), state, *data64_le(address)])
  assert checked == [(address, 16)]
  assert gpu.constant_regs(1) == {
    ('c', 0, 0): [1], ('c', 0, 1): [2], ('c', 0, 2): [3], ('c', 0, 3): [4]}


def test_compute_kernel_dimension_fails_closed():
  gpu = QCOMGPU()
  gpu.regs[mesa.REG_A6XX_SP_CS_NDRANGE_0] = qreg.a6xx_sp_cs_ndrange_0(
    kerneldim=2, localsizex=4, localsizey=5, localsizez=0)
  with pytest.raises(NotImplementedError, match='kernel dimension 2'):
    gpu.local_size()


def test_shader_state_size_must_match_instruction_size():
  image = (ctypes.c_ubyte * 256)()
  gpu = QCOMGPU()
  key = (mesa.SB6_CS_SHADER, mesa.ST_SHADER)
  gpu.state[key], gpu.state_units[key] = ctypes.addressof(image), 2
  gpu.regs[mesa.REG_A6XX_SP_CS_INSTR_SIZE] = qreg.a6xx_sp_cs_instr_size(1)
  with pytest.raises(ValueError, match='shader state size does not match'):
    gpu.shader_image()


def test_image_descriptor_swap_fails_closed():
  image = (ctypes.c_float * 4)()
  words = (ctypes.c_uint32 * 16)(
    qreg.a6xx_tex_const_0(fmt=mesa.FMT6_32_32_32_32_FLOAT, swap=1),
    qreg.a6xx_tex_const_1(width=1, height=1),
    qreg.a6xx_tex_const_2(type=mesa.A6XX_TEX_2D, pitch=16), 0,
    *data64_le(ctypes.addressof(image)), *([0] * 10))
  gpu = QCOMGPU()
  key = (mesa.SB6_CS_TEX, mesa.ST_CONSTANTS)
  gpu.state[key], gpu.state_units[key] = ctypes.addressof(words), 1
  with pytest.raises(NotImplementedError, match='unsupported A6XX image layout'):
    gpu.image_descriptors(*key, 1)


def test_resource_counts_ignore_stale_descriptor_state():
  gpu = QCOMGPU()
  key = (mesa.SB6_CS_TEX, mesa.ST_CONSTANTS)
  gpu.state[key], gpu.state_units[key] = 1, 1
  gpu.regs[mesa.REG_A6XX_SP_CS_CONFIG] = qreg.a6xx_sp_cs_config(enabled=True)
  assert gpu.resource_descriptors() == ((), (), ())
  missing = QCOMGPU()
  missing.regs[mesa.REG_A6XX_SP_CS_CONFIG] = qreg.a6xx_sp_cs_config(enabled=True, ntex=1)
  with pytest.raises(ValueError, match='active A6XX image state is not loaded'):
    missing.resource_descriptors()
  gpu.regs[mesa.REG_A6XX_SP_CS_CONFIG] = qreg.a6xx_sp_cs_config(enabled=True) | mesa.A6XX_SP_CS_CONFIG_BINDLESS_TEX
  with pytest.raises(NotImplementedError, match='bindless A6XX resources'):
    gpu.resource_descriptors()


def test_packet_control_words_fail_closed():
  gpu = QCOMGPU()
  with pytest.raises(ValueError, match='invalid CP_EVENT_WRITE payload'):
    gpu.execute([pkt7_hdr(mesa.CP_EVENT_WRITE, 0)])

  wait = (qreg.cp_wait_reg_mem_0(function=mesa.WRITE_GE, poll=mesa.POLL_MEMORY) | mesa.CP_WAIT_REG_MEM_0_SIGNED_COMPARE,
          0, 0, 0, 0xffffffff, 32)
  with pytest.raises(NotImplementedError, match='unsupported CP_WAIT_REG_MEM mode'):
    gpu.execute([pkt7_hdr(mesa.CP_WAIT_REG_MEM, len(wait)), *wait])

  with pytest.raises(NotImplementedError, match='unsupported CP_EVENT_WRITE control word'):
    gpu.execute([pkt7_hdr(mesa.CP_EVENT_WRITE, 1), mesa.CACHE_INVALIDATE | mesa.CP_EVENT_WRITE_0_IRQ])

  state = qreg.cp_load_state6_0(state_type=mesa.ST_SHADER, state_src=mesa.SS6_INDIRECT,
    state_block=mesa.SB6_CS_SHADER, num_unit=1, dst_off=1)
  with pytest.raises(NotImplementedError, match='unsupported CP_LOAD_STATE6_FRAG control word'):
    gpu.execute([pkt7_hdr(mesa.CP_LOAD_STATE6_FRAG, 3), state, 1, 0])

  state = qreg.cp_load_state6_0(state_type=mesa.ST_SHADER, state_src=mesa.SS6_INDIRECT,
    state_block=mesa.SB6_CS_SHADER, num_unit=1)
  with pytest.raises(ValueError, match='unaligned CP_LOAD_STATE6_FRAG address'):
    gpu.execute([pkt7_hdr(mesa.CP_LOAD_STATE6_FRAG, 3), state, 1, 0])

  state = qreg.cp_load_state6_0(state_type=mesa.ST_SHADER, state_src=mesa.SS6_INDIRECT,
    state_block=mesa.SB6_VS_SHADER, num_unit=1)
  with pytest.raises(NotImplementedError, match='unsupported compute state block/type'):
    gpu.execute([pkt7_hdr(mesa.CP_LOAD_STATE6_FRAG, 3), state, 128, 0])

  reg_to_mem = qreg.cp_reg_to_mem_0(reg=mesa.REG_A6XX_CP_ALWAYS_ON_COUNTER, cnt=2, _64b=True, accumulate=True)
  with pytest.raises(NotImplementedError, match='unsupported CP_REG_TO_MEM mode'):
    gpu.execute([pkt7_hdr(mesa.CP_REG_TO_MEM, 3), reg_to_mem, 1, 0])

  marker = qreg.a6xx_cp_set_marker_0(mode=mesa.RM6_COMPUTE) | 1 << 4
  with pytest.raises(NotImplementedError, match='unsupported CP_SET_MARKER control word'):
    gpu.execute([pkt7_hdr(mesa.CP_SET_MARKER, 1), marker])


def test_compute_register_configuration():
  constants = (ctypes.c_uint32 * 4)(0x11223344, 0x55667788, 0x99aabbcc, 0xddeeff00)
  gpu = QCOMGPU()
  key = (mesa.SB6_CS_SHADER, mesa.ST_CONSTANTS)
  gpu.state[key], gpu.state_units[key] = ctypes.addressof(constants), 1
  gpu.regs[mesa.REG_A6XX_SP_CS_CONST_CONFIG_0] = qreg.a6xx_sp_cs_const_config_0(
    wgidconstid=48 * 4, wgsizeconstid=0xfc, wgoffsetconstid=0xfc, localidregid=7 * 4)
  regs = gpu.constant_regs(2)
  assert regs[('c', 0, 2)] == [0x99aabbcc, 0x99aabbcc]
  assert not any(register[0] == 'hc' for register in regs)
  assert gpu.local_id_register() == 7
  assert gpu.workgroup_id_register() == 48
  assert not gpu.merged_regs()
  assert not gpu.constant_demotion_enabled()
  gpu.regs[mesa.REG_A6XX_SP_CS_CNTL_0] = mesa.A6XX_SP_CS_CNTL_0_MERGEDREGS
  assert gpu.merged_regs()
  gpu.regs[mesa.REG_A6XX_SP_MODE_CNTL] = mesa.A6XX_SP_MODE_CNTL_CONSTANT_DEMOTION_ENABLE
  assert gpu.constant_demotion_enabled()


def test_compute_memory_sizes_from_registers():
  gpu = QCOMGPU()
  assert gpu.local_memory_size() == 32 * 1024
  assert gpu.private_memory_size() == 0
  gpu.regs[mesa.REG_A6XX_SP_CS_CNTL_1] = qreg.a6xx_sp_cs_cntl_1(shared_size=3)
  gpu.regs[mesa.REG_A6XX_SP_CS_PVT_MEM_PARAM] = qreg.a6xx_sp_cs_pvt_mem_param(memsizeperitem=2)
  assert gpu.local_memory_size() == 4 * 1024
  assert gpu.private_memory_size() == 1024

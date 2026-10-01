import ctypes
from types import SimpleNamespace
from typing import Any

import pytest

from tinygrad.runtime.autogen import mesa
from tinygrad.runtime.ops_qcom import QCOMComputeQueue, pkt4_hdr, pkt7_hdr, qreg
from test.mockgpu.qcom.qcomgpu import PM4Packet, QCOMGPU, decode_pm4
from test.mockgpu.qcom.emu import Shader, Dispatch, IR3Program, PrivateMemory, RegisterLayout
from test.mockgpu.qcom.ir3 import IR3Register


def test_decode_register_write():
  words = (pkt4_hdr(mesa.REG_A6XX_SP_UPDATE_CNTL, 2), 0x12345678, 0x9abcdef0)
  assert list(decode_pm4(words)) == [(0, PM4Packet(words[0], (0x12345678, 0x9abcdef0)))]


def test_decode_command():
  words = (pkt7_hdr(mesa.CP_WAIT_FOR_IDLE, 0),)
  assert list(decode_pm4(words)) == [(0, PM4Packet(words[0], ()))]


def test_decode_packet_sequence():
  words = (
    pkt4_hdr(mesa.REG_A6XX_SP_UPDATE_CNTL, 1), 1,
    pkt7_hdr(mesa.CP_SET_MARKER, 1), mesa.RM6_COMPUTE,
  )
  assert list(decode_pm4(words)) == [(0, PM4Packet(words[0], (1,))), (2, PM4Packet(words[2], (mesa.RM6_COMPUTE,)))]
  assert list(decode_pm4(words, 2)) == [(2, PM4Packet(words[2], (mesa.RM6_COMPUTE,)))]

def test_packet_header_context_disambiguates_register_and_opcode():
  same_integer = mesa.CP_SET_MARKER
  words = (
    pkt4_hdr(same_integer, 1), 0x12345678,
    pkt7_hdr(same_integer, 1), mesa.RM6_COMPUTE,
  )
  gpu = QCOMGPU()

  gpu.execute(words)

  assert gpu.registers[same_integer] == 0x12345678
  assert gpu.operation_mode == mesa.RM6_COMPUTE

def test_wait_reg_mem_resumes_at_word_cursor_without_replay():
  value = ctypes.c_uint32(4)
  wait = (qreg.cp_wait_reg_mem_0(function=mesa.WRITE_GE, poll=mesa.POLL_MEMORY),
          ctypes.addressof(value) & 0xffffffff, ctypes.addressof(value) >> 32,
          qreg.cp_wait_reg_mem_3(ref=5), qreg.cp_wait_reg_mem_4(mask=0xffffffff),
          qreg.cp_wait_reg_mem_5(delay_loop_cycles=32))
  register = mesa.REG_A6XX_SP_UPDATE_CNTL
  words = (pkt4_hdr(register, 1), 1, pkt7_hdr(mesa.CP_WAIT_REG_MEM, len(wait)), *wait, pkt4_hdr(register, 1), 2)
  checked: list[tuple[int, int]] = []
  gpu = QCOMGPU(check_range=lambda address, size: checked.append((address, size)))

  assert gpu.execute(words) == 2
  assert gpu.registers[register] == 1
  gpu.registers[register] = 9
  assert gpu.execute(words, 2) == 2
  assert gpu.registers[register] == 9
  value.value = 5
  assert gpu.execute(words, 2) is None
  assert gpu.registers[register] == 2
  assert gpu.execute(words, len(words)) is None
  assert checked == [(ctypes.addressof(value), 4)] * 3

def test_blocked_wait_does_not_decode_later_packet():
  value = ctypes.c_uint32(0)
  address = ctypes.addressof(value)
  wait = (qreg.cp_wait_reg_mem_0(function=mesa.WRITE_GE, poll=mesa.POLL_MEMORY), address & 0xffffffff, address >> 32, 1, 0xffffffff, 32)
  words = (pkt7_hdr(mesa.CP_WAIT_REG_MEM, len(wait)), *wait, pkt7_hdr(mesa.CP_WAIT_FOR_IDLE, 0) ^ (1 << 23))
  gpu = QCOMGPU()
  assert gpu.execute(words) == 0
  value.value = 1
  with pytest.raises(ValueError, match='header'): gpu.execute(words)

@pytest.mark.parametrize('start', (-1, 2, 0.5))
def test_reject_invalid_word_cursor(start):
  with pytest.raises(ValueError, match='word cursor'): QCOMGPU().execute((pkt7_hdr(mesa.CP_WAIT_FOR_IDLE, 0),), start)

def test_event_write_updates_signal_memory():
  signal = ctypes.c_uint32(0)
  address = ctypes.addressof(signal)
  event = (qreg.cp_event_write_0(event=mesa.CACHE_FLUSH_TS), address & 0xffffffff, address >> 32, 7)
  checked: list[tuple[int, int]] = []

  QCOMGPU(check_range=lambda checked_address, size: checked.append((checked_address, size))).execute(
    (pkt7_hdr(mesa.CP_EVENT_WRITE, len(event)), *event))

  assert signal.value == 7
  assert checked == [(address, 4)]


def test_reg_to_mem_copies_registers_in_bulk():
  gpu = QCOMGPU()
  register = mesa.REG_A6XX_SP_UPDATE_CNTL
  destination = (ctypes.c_uint32 * 3)(0, 0, 0)
  address = ctypes.addressof(destination)
  gpu.execute((pkt4_hdr(register, 3), 1, 2, 3,
               pkt7_hdr(mesa.CP_REG_TO_MEM, 3), qreg.cp_reg_to_mem_0(reg=register, cnt=3),
               address & 0xffffffff, address >> 32))
  assert tuple(destination) == (1, 2, 3)


def test_reg_to_mem_count_zero_copies_one_register():
  register = mesa.REG_A6XX_SP_UPDATE_CNTL
  destination = ctypes.c_uint32(0)
  address = ctypes.addressof(destination)
  gpu = QCOMGPU()
  gpu.registers[register] = 7

  gpu.execute((pkt7_hdr(mesa.CP_REG_TO_MEM, 3), qreg.cp_reg_to_mem_0(reg=register, cnt=0),
               address & 0xffffffff, address >> 32))

  assert destination.value == 7


def test_reg_to_mem_rejects_unknown_register_without_writing():
  register = mesa.REG_A6XX_SP_UPDATE_CNTL
  destination = (ctypes.c_uint32 * 2)(11, 22)
  address = ctypes.addressof(destination)
  gpu = QCOMGPU()
  gpu.registers[register] = 7

  with pytest.raises(ValueError, match='unknown CP_REG_TO_MEM register'):
    gpu.execute((pkt7_hdr(mesa.CP_REG_TO_MEM, 3), qreg.cp_reg_to_mem_0(reg=register, cnt=2),
                 address & 0xffffffff, address >> 32))

  assert tuple(destination) == (11, 22)


def test_reg_to_mem_range_is_checked_before_writing():
  register = mesa.REG_A6XX_SP_UPDATE_CNTL
  destination = ctypes.c_uint32(11)
  address = ctypes.addressof(destination)
  def reject_range(_address: int, _size: int) -> object: raise ValueError('unmapped destination')
  gpu = QCOMGPU(check_range=reject_range)
  gpu.registers[register] = 7

  with pytest.raises(ValueError, match='unmapped destination'):
    gpu.execute((pkt7_hdr(mesa.CP_REG_TO_MEM, 3), qreg.cp_reg_to_mem_0(reg=register, cnt=1),
                 address & 0xffffffff, address >> 32))

  assert destination.value == 11


@pytest.mark.parametrize('control', [
  qreg.cp_reg_to_mem_0(reg=mesa.REG_A6XX_SP_UPDATE_CNTL, cnt=1, accumulate=True),
  qreg.cp_reg_to_mem_0(reg=mesa.REG_A6XX_SP_UPDATE_CNTL, cnt=1, _64b=True),
])
def test_reg_to_mem_rejects_unsupported_modes_without_writing(control):
  destination = ctypes.c_uint32(11)
  address = ctypes.addressof(destination)
  gpu = QCOMGPU()
  gpu.registers[mesa.REG_A6XX_SP_UPDATE_CNTL] = 7

  with pytest.raises(NotImplementedError, match='CP_REG_TO_MEM'):
    gpu.execute((pkt7_hdr(mesa.CP_REG_TO_MEM, 3), control, address & 0xffffffff, address >> 32))

  assert destination.value == 11


def test_reg_to_mem_counter_uses_coherent_64bit_snapshot():
  clock_values = iter((0x1_00000007 / 19_200_000,))
  destination = ctypes.c_uint64(0)
  address = ctypes.addressof(destination)
  gpu = QCOMGPU(clock=lambda: next(clock_values))
  control = qreg.cp_reg_to_mem_0(reg=mesa.REG_A6XX_CP_ALWAYS_ON_COUNTER, cnt=2, _64b=True)

  gpu.execute((pkt7_hdr(mesa.CP_REG_TO_MEM, 3), control, address & 0xffffffff, address >> 32))

  assert destination.value == 0x1_00000007


def test_reg_to_mem_counter_uses_19_2_mhz_elapsed_host_time():
  now = [1.0]
  destination = ctypes.c_uint64(0)
  address = ctypes.addressof(destination)
  gpu = QCOMGPU(clock=lambda: now[0])
  control = qreg.cp_reg_to_mem_0(reg=mesa.REG_A6XX_CP_ALWAYS_ON_COUNTER, cnt=2, _64b=True)

  gpu.execute((pkt7_hdr(mesa.CP_REG_TO_MEM, 3), control, address & 0xffffffff, address >> 32))

  assert destination.value == 19_200_000

def test_cache_invalidate_event_is_a_coherent_memory_noop():
  event = (qreg.cp_event_write_0(event=mesa.CACHE_INVALIDATE),)
  assert QCOMGPU().execute((pkt7_hdr(mesa.CP_EVENT_WRITE, len(event)), *event)) is None

def test_wait_mem_writes_has_no_payload():
  assert QCOMGPU().execute((pkt7_hdr(mesa.CP_WAIT_MEM_WRITES, 0),)) is None
  with pytest.raises(ValueError, match='invalid CP_WAIT_MEM_WRITES payload'):
    QCOMGPU().execute((pkt7_hdr(mesa.CP_WAIT_MEM_WRITES, 1), 0))


def test_reject_truncated_packet():
  with pytest.raises(ValueError, match='truncated'):
    list(decode_pm4((pkt4_hdr(mesa.REG_A6XX_SP_UPDATE_CNTL, 2), 1)))


def test_reject_bad_parity():
  with pytest.raises(ValueError, match='header'):
    list(decode_pm4((pkt7_hdr(mesa.CP_WAIT_FOR_IDLE, 0) ^ (1 << 23),)))

@pytest.mark.parametrize('header, bit', [
  (pkt4_hdr(0x200, 1), 7), (pkt4_hdr(0x200, 1), 27), (pkt4_hdr(0x200, 1), 26),
  (pkt7_hdr(mesa.CP_SET_MARKER, 1), 15), (pkt7_hdr(mesa.CP_SET_MARKER, 1), 23),
  (pkt7_hdr(mesa.CP_SET_MARKER, 1), 14), (pkt7_hdr(mesa.CP_SET_MARKER, 1), 24),
])
def test_reject_corrupt_header_bits(header, bit):
  with pytest.raises(ValueError, match='header'): list(decode_pm4((header ^ (1 << bit), 0)))

def test_register_packet_bounds():
  header = pkt4_hdr(0x3ffff, 1)
  assert list(decode_pm4((header, 7))) == [(0, PM4Packet(header, (7,)))]
  with pytest.raises(ValueError, match='exceeds register space'): list(decode_pm4((pkt4_hdr(0x3ffff, 2), 7, 8)))
  with pytest.raises(ValueError, match='empty'): list(decode_pm4((pkt4_hdr(0x200, 0),)))

def test_reject_truncated_command_packet():
  with pytest.raises(ValueError, match='truncated'): list(decode_pm4((pkt7_hdr(mesa.CP_SET_MARKER, 1),)))


def test_register_write_updates_consecutive_registers():
  gpu = QCOMGPU()
  register = mesa.REG_A6XX_SP_CS_NDRANGE_0
  gpu.execute((pkt4_hdr(register, 3), 0x11111111, 0x22222222, 0x33333333))
  assert gpu.registers == {
    register: 0x11111111,
    register + 1: 0x22222222,
    register + 2: 0x33333333,
  }


def test_register_write_replaces_prior_value():
  gpu = QCOMGPU()
  register = mesa.REG_A6XX_SP_UPDATE_CNTL
  gpu.execute((pkt4_hdr(register, 1), 1, pkt4_hdr(register, 1), 0))
  assert gpu.registers[register] == 0


@pytest.mark.parametrize('tail,error,match', [
  ((pkt7_hdr(mesa.CP_NOP, 0),), NotImplementedError, 'PM4 command'),
  ((pkt7_hdr(mesa.CP_WAIT_FOR_IDLE, 0) ^ (1 << 23),), ValueError, 'header'),
  ((pkt4_hdr(mesa.REG_A6XX_SP_UPDATE_CNTL, 2), 7), ValueError, 'truncated'),
  ((pkt4_hdr(mesa.REG_A6XX_SP_UPDATE_CNTL, 1), 1 << 32), ValueError, 'unsigned'),
  ((-1,), ValueError, 'unsigned'),
])
def test_later_packet_fault_preserves_completed_packets(tail, error, match):
  gpu = QCOMGPU()
  register = mesa.REG_A6XX_SP_UPDATE_CNTL
  with pytest.raises(error, match=match): gpu.execute((pkt4_hdr(register, 1), 1, *tail))
  assert gpu.registers[register] == 1


def test_set_compute_mode():
  gpu = QCOMGPU()
  gpu.execute((pkt7_hdr(mesa.CP_SET_MARKER, 1), mesa.RM6_COMPUTE))
  assert gpu.operation_mode == mesa.RM6_COMPUTE


def test_set_marker_requires_one_control_word():
  gpu = QCOMGPU()
  with pytest.raises(ValueError, match='CP_SET_MARKER payload'):
    gpu.execute((pkt7_hdr(mesa.CP_SET_MARKER, 0),))


def test_set_marker_rejects_unmodeled_control_bits():
  gpu = QCOMGPU()
  with pytest.raises(NotImplementedError, match='control word'):
    gpu.execute((pkt7_hdr(mesa.CP_SET_MARKER, 1), mesa.RM6_COMPUTE | mesa.A6XX_CP_SET_MARKER_0_USES_GMEM))


def test_set_marker_rejects_non_compute_mode():
  gpu = QCOMGPU()
  with pytest.raises(NotImplementedError, match='operation mode'):
    gpu.execute((pkt7_hdr(mesa.CP_SET_MARKER, 1), mesa.RM6_DIRECT_RENDER))


def test_wait_for_idle_preserves_completed_state():
  gpu = QCOMGPU()
  register = mesa.REG_A6XX_SP_UPDATE_CNTL
  gpu.execute((
    pkt4_hdr(register, 1), 0x12345678,
    pkt7_hdr(mesa.CP_WAIT_FOR_IDLE, 0),
  ))
  assert gpu.registers[register] == 0x12345678


def test_wait_for_idle_rejects_payload():
  gpu = QCOMGPU()
  with pytest.raises(ValueError, match='CP_WAIT_FOR_IDLE payload'):
    gpu.execute((pkt7_hdr(mesa.CP_WAIT_FOR_IDLE, 1), 0))


def test_read_compute_ndrange():
  gpu = QCOMGPU()
  control = 3 << mesa.A6XX_SP_CS_NDRANGE_0_KERNELDIM__SHIFT | \
    31 << mesa.A6XX_SP_CS_NDRANGE_0_LOCALSIZEX__SHIFT | \
    3 << mesa.A6XX_SP_CS_NDRANGE_0_LOCALSIZEY__SHIFT | \
    1 << mesa.A6XX_SP_CS_NDRANGE_0_LOCALSIZEZ__SHIFT
  gpu.execute((
    pkt4_hdr(mesa.REG_A6XX_SP_CS_NDRANGE_0, 7),
    control, 256, 4, 8, 5, 2, 6,
  ))
  assert gpu.local_size() == (32, 4, 2)
  assert gpu.global_size() == (256, 8, 2)
  assert gpu.global_offset() == (4, 5, 6)


def test_reject_unsupported_kernel_dimension():
  gpu = QCOMGPU()
  gpu.registers[mesa.REG_A6XX_SP_CS_NDRANGE_0] = 2
  with pytest.raises(NotImplementedError, match='kernel dimension'):
    gpu.local_size()


def test_load_compute_shader_state():
  shader = (ctypes.c_uint32 * 32)(*range(32))
  address = ctypes.addressof(shader)
  checked: list[tuple[int, int]] = []
  control = qreg.cp_load_state6_0(
    state_type=mesa.ST6_SHADER, state_src=mesa.SS6_INDIRECT, state_block=mesa.SB6_CS_SHADER, num_unit=1)
  gpu = QCOMGPU(check_range=lambda start, size: checked.append((start, size)))

  gpu.execute((pkt7_hdr(mesa.CP_LOAD_STATE6_FRAG, 3), control, address & 0xffffffff, address >> 32))

  assert gpu.loaded_state[(mesa.SB6_CS_SHADER, mesa.ST6_SHADER)] == bytes(shader)
  assert checked == [(address, 128)]

@pytest.mark.parametrize('block, state_type, unit_bytes', [
  (mesa.SB6_CS_SHADER, mesa.ST6_SHADER, 128), (mesa.SB6_CS_SHADER, mesa.ST6_CONSTANTS, 16),
  (mesa.SB6_CS_SHADER, mesa.ST6_UAV, 64), (mesa.SB6_CS_TEX, mesa.ST6_SHADER, 16),
  (mesa.SB6_CS_TEX, mesa.ST6_CONSTANTS, 64),
])
def test_loaded_state_copies_units_at_load_time(block, state_type, unit_bytes):
  original = bytes(range(unit_bytes)) * 2
  source = (ctypes.c_uint8 * len(original)).from_buffer_copy(original)
  address = ctypes.addressof(source)
  checked = []
  gpu = QCOMGPU(check_range=lambda start, size: checked.append((start, size)))
  control = qreg.cp_load_state6_0(state_type=state_type, state_src=mesa.SS6_INDIRECT, state_block=block, num_unit=2)
  command = (pkt7_hdr(mesa.CP_LOAD_STATE6_FRAG, 3), control, address & 0xffffffff, address >> 32)

  gpu.execute(command)
  source[0] = 255
  assert gpu.loaded_state[(block, state_type)] == original
  assert checked == [(address, 2 * unit_bytes)]
  gpu.execute(command)
  assert gpu.loaded_state[(block, state_type)] == bytes(source)

def test_failed_state_range_check_does_not_read_or_replace_state(monkeypatch):
  def reject_range(address, size): raise ValueError('unmapped source')
  def unexpected_read(address, size): raise AssertionError('read before range check')
  monkeypatch.setattr(ctypes, 'string_at', unexpected_read)
  gpu = QCOMGPU(check_range=reject_range)
  key = (mesa.SB6_CS_SHADER, mesa.ST6_CONSTANTS)
  gpu.loaded_state[key] = bytes(range(16))
  control = qreg.cp_load_state6_0(state_type=key[1], state_src=mesa.SS6_INDIRECT, state_block=key[0], num_unit=1)
  with pytest.raises(ValueError, match='unmapped source'):
    gpu.execute((pkt7_hdr(mesa.CP_LOAD_STATE6_FRAG, 3), control, 4, 0))
  assert gpu.loaded_state[key] == bytes(range(16))


def test_load_state_rejects_direct_source():
  gpu = QCOMGPU()
  control = qreg.cp_load_state6_0(
    state_type=mesa.ST6_SHADER, state_src=mesa.SS6_DIRECT, state_block=mesa.SB6_CS_SHADER, num_unit=1)
  with pytest.raises(NotImplementedError, match='state source'):
    gpu.execute((pkt7_hdr(mesa.CP_LOAD_STATE6_FRAG, 3), control, 4, 0))


def test_shader_image_matches_loaded_instruction_groups():
  shader = (ctypes.c_uint32 * 32)(*range(32))
  address = ctypes.addressof(shader)
  control = qreg.cp_load_state6_0(
    state_type=mesa.ST6_SHADER, state_src=mesa.SS6_INDIRECT, state_block=mesa.SB6_CS_SHADER, num_unit=1)
  gpu = QCOMGPU()
  gpu.execute((
    pkt7_hdr(mesa.CP_LOAD_STATE6_FRAG, 3), control, address & 0xffffffff, address >> 32,
    pkt4_hdr(mesa.REG_A6XX_SP_CS_INSTR_SIZE, 1), 1,
  ))
  assert gpu.shader_image() == bytes(shader)


def test_shader_image_requires_loaded_state():
  gpu = QCOMGPU()
  gpu.registers[mesa.REG_A6XX_SP_CS_INSTR_SIZE] = 1
  with pytest.raises(ValueError, match='shader state is not loaded'):
    gpu.shader_image()


def test_shader_image_requires_matching_unit_count():
  gpu = QCOMGPU()
  gpu.registers[mesa.REG_A6XX_SP_CS_INSTR_SIZE] = 2
  gpu.loaded_state[(mesa.SB6_CS_SHADER, mesa.ST6_SHADER)] = bytes(128)
  with pytest.raises(ValueError, match='does not match'):
    gpu.shader_image()

@pytest.mark.parametrize('byte_count', [0, 127, 129, 255])
def test_shader_image_requires_exact_byte_count(byte_count):
  gpu = QCOMGPU()
  gpu.registers[mesa.REG_A6XX_SP_CS_INSTR_SIZE] = 1
  gpu.loaded_state[(mesa.SB6_CS_SHADER, mesa.ST6_SHADER)] = bytes(byte_count)
  with pytest.raises(ValueError, match='does not match'): gpu.shader_image()


def test_shader_image_rejects_reserved_size_bits():
  gpu = QCOMGPU()
  gpu.registers[mesa.REG_A6XX_SP_CS_INSTR_SIZE] = 1 << 28 | 1
  gpu.loaded_state[(mesa.SB6_CS_SHADER, mesa.ST6_SHADER)] = bytes(128)
  with pytest.raises(ValueError, match='reserved'):
    gpu.shader_image()


@pytest.mark.parametrize('demotion', [False, True])
def test_execute_compute_shader(demotion, monkeypatch):
  shader = (ctypes.c_uint32 * 32)(*range(32))
  address = ctypes.addressof(shader)
  constants = (ctypes.c_uint32 * 4)(10, 20, 30, 40)
  constants_address = ctypes.addressof(constants)
  calls = []
  monkeypatch.setattr(Dispatch, 'execute', lambda dispatch, check_range: calls.append((dispatch, check_range)))
  gpu = QCOMGPU()
  state_control = qreg.cp_load_state6_0(
    state_type=mesa.ST6_SHADER, state_src=mesa.SS6_INDIRECT, state_block=mesa.SB6_CS_SHADER, num_unit=1)
  constant_control = qreg.cp_load_state6_0(
    state_type=mesa.ST6_CONSTANTS, state_src=mesa.SS6_INDIRECT, state_block=mesa.SB6_CS_SHADER, num_unit=1)
  ndrange_control = 3 << mesa.A6XX_SP_CS_NDRANGE_0_KERNELDIM__SHIFT | \
    7 << mesa.A6XX_SP_CS_NDRANGE_0_LOCALSIZEX__SHIFT | \
    3 << mesa.A6XX_SP_CS_NDRANGE_0_LOCALSIZEY__SHIFT
  gpu.execute((
    pkt7_hdr(mesa.CP_SET_MARKER, 1), mesa.RM6_COMPUTE,
    pkt4_hdr(mesa.REG_A6XX_SP_MODE_CNTL, 1), qreg.a6xx_sp_mode_cntl(constant_demotion_enable=demotion),
    pkt4_hdr(mesa.REG_A6XX_SP_CS_NDRANGE_0, 1), ndrange_control,
    pkt7_hdr(mesa.CP_LOAD_STATE6_FRAG, 3), state_control, address & 0xffffffff, address >> 32,
    pkt7_hdr(mesa.CP_LOAD_STATE6_FRAG, 3), constant_control, constants_address & 0xffffffff, constants_address >> 32,
    pkt4_hdr(mesa.REG_A6XX_SP_CS_INSTR_SIZE, 1), 1,
    pkt4_hdr(mesa.REG_A6XX_SP_CS_CNTL_0, 1), qreg.a6xx_sp_cs_cntl_0(threadsize=mesa.THREAD64),
    pkt4_hdr(mesa.REG_A6XX_SP_CS_CONST_CONFIG_0, 1),
    qreg.a6xx_sp_cs_const_config_0(localidregid=12, wgidconstid=16, wgsizeconstid=20, wgoffsetconstid=0xfc),
    pkt7_hdr(mesa.CP_EXEC_CS, 4), 0, 2, 3, 4,
  ))
  expected = Dispatch(
    Shader(
      code=bytes(shader),
      layout=RegisterLayout(64, mergedregs=False, constant_demotion=demotion),
      constants=(10, 20, 30, 40),
      local_id_register=3,
      workgroup_id_register=4,
      workgroup_size_constant=20,
      local_memory_size=32 * 1024,
    ), (2, 3, 4), (8, 4, 1))
  assert calls == [(expected, None)]

  # A later PM4 update must not change the launch we already handed off.
  constants[0] = 99
  gpu.execute((
    pkt4_hdr(mesa.REG_A6XX_SP_CS_CNTL_0, 1), qreg.a6xx_sp_cs_cntl_0(threadsize=mesa.THREAD128, mergedregs=True),
    pkt7_hdr(mesa.CP_LOAD_STATE6_FRAG, 3), constant_control, constants_address & 0xffffffff, constants_address >> 32,
    pkt7_hdr(mesa.CP_EXEC_CS, 4), 0, 1, 1, 1,
  ))
  first, second = (dispatch for dispatch, _ in calls)
  assert first == expected
  assert second.workgroup_count == (1, 1, 1)
  assert second.shader.layout == RegisterLayout(128, mergedregs=True, constant_demotion=demotion)
  assert second.shader.constants == (99, 20, 30, 40)
  # Prepare the older launch after the update, not before it.
  words = first.constant_buf.as_memoryview(allow_zero_copy=True).cast('I')
  assert tuple(words[:4]) == (10, 20, 30, 40)
  assert tuple(words[20:23]) == (8, 4, 1)


@pytest.mark.parametrize('per_wave', [False, True])
def test_execute_compute_carries_private_memory_registers(per_wave, monkeypatch):
  shader = bytes(128)
  constants = bytes(16)
  backing = (ctypes.c_uint8 * (3 * 4096))()
  base = ctypes.addressof(backing)
  calls = []
  monkeypatch.setattr(Dispatch, 'execute', lambda dispatch, check_range: calls.append(dispatch))
  gpu = QCOMGPU()
  gpu.loaded_state[(mesa.SB6_CS_SHADER, mesa.ST6_SHADER)] = shader
  gpu.loaded_state[(mesa.SB6_CS_SHADER, mesa.ST6_CONSTANTS)] = constants

  gpu.execute((
    pkt4_hdr(mesa.REG_A6XX_SP_CS_NDRANGE_0, 1), qreg.a6xx_sp_cs_ndrange_0(kerneldim=3),
    pkt4_hdr(mesa.REG_A6XX_SP_CS_CNTL_0, 1), qreg.a6xx_sp_cs_cntl_0(threadsize=mesa.THREAD64),
    pkt4_hdr(mesa.REG_A6XX_SP_CS_INSTR_SIZE, 1), 1,
    pkt4_hdr(mesa.REG_A6XX_SP_CS_CONST_CONFIG_0, 1),
    qreg.a6xx_sp_cs_const_config_0(localidregid=0xfc, wgidconstid=0xfc, wgsizeconstid=0xfc, wgoffsetconstid=0xfc),
    pkt4_hdr(mesa.REG_A6XX_SP_CS_PVT_MEM_PARAM, 1),
    qreg.a6xx_sp_cs_pvt_mem_param(memsizeperitem=2),
    pkt4_hdr(mesa.REG_A6XX_SP_CS_PVT_MEM_BASE, 2), base & 0xffffffff, base >> 32,
    pkt4_hdr(mesa.REG_A6XX_SP_CS_PVT_MEM_SIZE, 1),
    qreg.a6xx_sp_cs_pvt_mem_size(totalpvtmemsize=3, perwavememlayout=per_wave),
    pkt7_hdr(mesa.CP_EXEC_CS, 4), 0, 1, 1, 1,
  ))

  expected_shader = Shader(code=shader, layout=RegisterLayout(64), constants=(0, 0, 0, 0),
                           private_memory=PrivateMemory(base=base, per_item=1024, per_sp=3 * 4096, per_wave=per_wave))
  assert calls == [Dispatch(expected_shader, (1, 1, 1), (1, 1, 1))]


@pytest.mark.parametrize('per_wave', [False, True])
def test_pm4_private_bytes_are_visible_through_global_alias(per_wave):
  # Cat6 stp.u32 p[r0.y], r0.x, 1; ldg.u32 r1.x, g[r2.x], 1;
  # stg.u32 g[r3.x], r1.x, 1.  The two pointers both name the PVT base.
  shader_words = (
    '7856341200c04c20',  # mov.u32u32 r0.x, 0x12345678
    '0000000001c04c20',  # mov.u32u32 r0.y, 0
    '00008001000346c1',  # stp.u32 p[r0.y], r0.x, 1
    '0000000008c02c20',  # mov.u32u32 r2.x, c0.x
    '0100000009c02c20',  # mov.u32u32 r2.y, c0.y
    '01008201040006d0',  # ldg.u32 r1.x, g[r2.x], 1
    '020000000cc02c20',  # mov.u32u32 r3.x, c0.z
    '030000000dc02c20',  # mov.u32u32 r3.y, c0.w
    '080080010019c6c0',  # stg.u32 g[r3.x], r1.x, 1
    '0000000000000003',  # end
  )
  shader_bytes = bytes.fromhex(''.join(shader_words)).ljust(128, b'\0')
  private = (ctypes.c_uint8 * 4096)()
  output = ctypes.c_uint32(0xdeadbeef)
  private_base, output_base = ctypes.addressof(private), ctypes.addressof(output)
  constants = (ctypes.c_uint32 * 4)(private_base & 0xffffffff, private_base >> 32,
                                     output_base & 0xffffffff, output_base >> 32)
  shader = (ctypes.c_uint8 * len(shader_bytes)).from_buffer_copy(shader_bytes)
  checked: list[tuple[int, int]] = []
  gpu = QCOMGPU(check_range=lambda address, size: checked.append((address, size)))

  gpu.execute((
    pkt7_hdr(mesa.CP_SET_MARKER, 1), mesa.RM6_COMPUTE,
    pkt4_hdr(mesa.REG_A6XX_SP_CS_NDRANGE_0, 1), qreg.a6xx_sp_cs_ndrange_0(kerneldim=3),
    pkt4_hdr(mesa.REG_A6XX_SP_CS_CNTL_0, 1), qreg.a6xx_sp_cs_cntl_0(threadsize=mesa.THREAD64),
    pkt4_hdr(mesa.REG_A6XX_SP_CS_INSTR_SIZE, 1), 1,
    pkt4_hdr(mesa.REG_A6XX_SP_CS_CONST_CONFIG_0, 1),
    qreg.a6xx_sp_cs_const_config_0(localidregid=0xfc, wgidconstid=0xfc, wgsizeconstid=0xfc, wgoffsetconstid=0xfc),
    pkt4_hdr(mesa.REG_A6XX_SP_CS_PVT_MEM_PARAM, 1), qreg.a6xx_sp_cs_pvt_mem_param(memsizeperitem=1),
    pkt4_hdr(mesa.REG_A6XX_SP_CS_PVT_MEM_BASE, 2), private_base & 0xffffffff, private_base >> 32,
    pkt4_hdr(mesa.REG_A6XX_SP_CS_PVT_MEM_SIZE, 1),
    qreg.a6xx_sp_cs_pvt_mem_size(totalpvtmemsize=1, perwavememlayout=per_wave),
  ))
  for state_type, data in ((mesa.ST6_SHADER, shader), (mesa.ST6_CONSTANTS, constants)):
    address = ctypes.addressof(data)
    control = qreg.cp_load_state6_0(state_type=state_type, state_src=mesa.SS6_INDIRECT,
                                    state_block=mesa.SB6_CS_SHADER, num_unit=1)
    gpu.execute((pkt7_hdr(mesa.CP_LOAD_STATE6_FRAG, 3), control, address & 0xffffffff, address >> 32))

  gpu.execute((pkt7_hdr(mesa.CP_EXEC_CS, 4), 0, 1, 1, 1))

  assert bytes(private[:4]) == bytes.fromhex('78563412')
  assert output.value == 0x12345678
  assert (private_base, 4096) in checked
  assert (private_base, 4) in checked
  assert (output_base, 4) in checked


def test_qcom_program_copies_compiler_private_layout_variant():
  # Compile a real A630 NIR variant, then exercise both serialized values of
  # the compiler-owned layout bit through QCOMProgramData.
  from tinygrad import dtypes
  from tinygrad.codegen import to_program
  from tinygrad.device import TinyELF
  from tinygrad.helpers import Target
  from tinygrad.renderer.nir import IR3Renderer
  from tinygrad.runtime.ops_qcom import QCOMProgramData
  from tinygrad.runtime.support.compiler_mesa import IR3Compiler
  from tinygrad.uop.ops import AddrSpace, KernelInfo, UOp

  renderer = IR3Renderer(Target('QCOM', 'IR3', 'a630'))
  output = UOp.param(0, dtypes.uint32, 1, addrspace=AddrSpace.GLOBAL)
  store = output.index(UOp.const(0)).store(UOp.const(7, dtypes.uint32))
  elf = to_program(store.sink(arg=KernelInfo(name='qcom_private_layout')), renderer).to_elf()
  variant, _, _, _ = IR3Compiler.unpack_lib(elf.lib)
  generated_mode = bool(variant.pvtmem_per_wave)

  device = SimpleNamespace(renderer=renderer)
  variant_offset = getattr(type(variant).pvtmem_per_wave, 'offset')  # type: ignore[attr-defined]
  for mode in (generated_mode, not generated_mode):
    serialized = bytearray(elf.lib)
    serialized[variant_offset] = int(mode)
    program = QCOMProgramData(device, TinyELF(bytes(serialized), elf.name, elf.target, elf.signature))  # type: ignore[arg-type]
    assert program.pvtmem_per_wave is mode
    assert program.mergedregs is bool(variant.mergedregs)


def test_qcom_program_allocates_compiler_constant_extent_before_descriptors():
  import struct
  from tinygrad import dtypes
  from tinygrad.codegen import to_program
  from tinygrad.device import TinyELF
  from tinygrad.helpers import Target
  from tinygrad.renderer.nir import IR3Renderer
  from tinygrad.runtime.ops_qcom import QCOMProgramData
  from tinygrad.runtime.support.compiler_mesa import IR3Compiler
  from tinygrad.uop.ops import AddrSpace, KernelInfo, UOp

  renderer = IR3Renderer(Target('QCOM', 'IR3', 'a630'))
  inp = UOp.param(0, dtypes.float32, 1, addrspace=AddrSpace.GLOBAL)
  out = UOp.param(1, dtypes.float32, 1, addrspace=AddrSpace.GLOBAL)
  value = inp.index(UOp.const(0)).load()
  for i in range(260):
    value = value * UOp.const(1.0 + i / 1000, dtypes.float32) + UOp.const(i + .25, dtypes.float32)
  elf = to_program(out.index(UOp.const(0)).store(value).sink(arg=KernelInfo(name='qcom_const_extent')), renderer).to_elf()
  variant, const_state, imm_vals, _ = IR3Compiler.unpack_lib(elf.lib)

  device = SimpleNamespace(renderer=renderer)
  program = QCOMProgramData(device, elf)  # type: ignore[arg-type]

  assert variant.constlen > 128
  assert len(imm_vals) > 2048
  assert program.constlen == variant.constlen
  assert program.const_area_size >= program.constlen * 16
  assert program.tex_off == program.const_area_size
  assert program.ibo_off == program.const_area_size
  assert program.samp_off == program.const_area_size
  assert program.kernargs_alloc_size >= program.const_area_size
  assert max((offset + size for _, offset, size in program.consts_info), default=0) <= program.const_area_size
  assert const_state.ubo_state.range[0].end <= program.const_area_size

  variant_offset = getattr(type(variant).constlen, 'offset')  # type: ignore[attr-defined]
  oversized = bytearray(elf.lib)
  struct.pack_into('<I', oversized, variant_offset, 260)
  with pytest.raises(ValueError, match='exceeds A630 limit'):
    QCOMProgramData(device, TinyELF(bytes(oversized), elf.name, elf.target, elf.signature))  # type: ignore[arg-type]


def test_private_memory_allows_base_with_zero_sizes():
  gpu = QCOMGPU()
  gpu.registers[mesa.REG_A6XX_SP_CS_PVT_MEM_BASE] = 0x1234
  assert gpu.private_memory() is None


@pytest.mark.parametrize('param, size, expected', [
  (qreg.a6xx_sp_cs_pvt_mem_param(memsizeperitem=1), 0, 'incomplete private memory'),
  (0, qreg.a6xx_sp_cs_pvt_mem_size(totalpvtmemsize=1), 'incomplete private memory'),
  (qreg.a6xx_sp_cs_pvt_mem_param(memsizeperitem=1), qreg.a6xx_sp_cs_pvt_mem_size(totalpvtmemsize=1),
   'private memory base'),
])
def test_private_memory_rejects_incomplete_configuration(param, size, expected):
  gpu = QCOMGPU()
  gpu.registers[mesa.REG_A6XX_SP_CS_PVT_MEM_PARAM] = param
  gpu.registers[mesa.REG_A6XX_SP_CS_PVT_MEM_SIZE] = size
  with pytest.raises(ValueError, match=expected): gpu.private_memory()


@pytest.mark.parametrize('per_wave', [False, True])
@pytest.mark.parametrize('mergedregs', [False, True])
@pytest.mark.parametrize('constlen', [0, 4, 256])
def test_compute_queue_emits_constant_and_private_memory_state(per_wave, mergedregs, constlen, monkeypatch):
  from tinygrad import dtypes
  from tinygrad.runtime import ops_qcom
  from tinygrad.runtime.support.hcq2 import EncodeCtx
  from tinygrad.uop.ops import Ops, ProgramInfo, UOp

  # Encode symbolic addresses on CPU; this unit test neither allocates nor launches on QCOM.
  devs = ('CPU',)
  program = UOp(Ops.PROGRAM, arg=ProgramInfo())
  call = program.call()
  submit = UOp.custom_function('submit_qcom_compute', UOp(Ops.LINEAR, src=(call,), arg=(devs, 'COMPUTE')))
  queue: Any = QCOMComputeQueue(EncodeCtx(devs), submit)
  emitted = []
  queue.cmd = lambda opcode, *values: emitted.append(('cmd', opcode, values))
  queue.reg = lambda register, *values: emitted.append(('reg', register, values))
  queue._cache_flush = lambda **_kwargs: None

  data = SimpleNamespace(
    NIR=True, constlen=constlen, mergedregs=mergedregs, pvtmem_per_wave=per_wave, pvtmem_size_per_item=2, pvtmem_size_total=3,
    hregs=0, fregs=0, brnchstck=0, prg_offset=0, shared_size=1, wgsz=0xfc, max_threads=1024,
    hw_stack_offset=4096, image_size=128, samp_cnt=0, tex_cnt=0, ibo_cnt=0, wgid=0xfc, lid=0xfc,
    signature=(), consts_info=(), samplers=[], samp_off=4096, tex_off=4096, ibo_off=4096, buf_off=0, kernargs_alloc_size=4096,
  )
  image = UOp.placeholder((128,), dtypes.uint8, device=devs)
  monkeypatch.setattr(ops_qcom, 'qcom_build_program', lambda _dev, _prg, _devs: (data, image))

  queue.exec(call, program)

  _, values = next((kind, values) for kind, register, values in emitted
                   if kind == 'reg' and register == mesa.REG_A6XX_SP_CS_CNTL_0)
  assert bool(values[0] & mesa.A6XX_SP_CS_CNTL_0_MERGEDREGS) is mergedregs
  assert bool(values[-1] & mesa.A6XX_SP_CS_PVT_MEM_SIZE_PERWAVEMEMLAYOUT) is per_wave

  constant_commands = [values for kind, opcode, values in emitted
                       if kind == 'cmd' and opcode == mesa.CP_LOAD_STATE6_FRAG and
                       ((values[0] & mesa.CP_LOAD_STATE6_0_STATE_TYPE__MASK) >> mesa.CP_LOAD_STATE6_0_STATE_TYPE__SHIFT) == mesa.ST_CONSTANTS]
  assert len(constant_commands) == bool(constlen)
  if constlen:
    assert ((constant_commands[0][0] & mesa.CP_LOAD_STATE6_0_NUM_UNIT__MASK) >> mesa.CP_LOAD_STATE6_0_NUM_UNIT__SHIFT) == constlen
  config = next(values[-1] for kind, register, values in emitted
                if kind == 'reg' and register == mesa.REG_A6XX_SP_REG_PROG_ID_0)
  assert (config & mesa.A6XX_SP_CS_CONST_CONFIG_CONSTLEN__MASK) >> mesa.A6XX_SP_CS_CONST_CONFIG_CONSTLEN__SHIFT == constlen // 4
  assert bool(config & mesa.A6XX_SP_CS_CONST_CONFIG_ENABLED) == bool(constlen)


def test_qcom_gpu_drops_stale_constants_when_constant_state_is_disabled(monkeypatch):
  calls = []
  monkeypatch.setattr(Dispatch, 'execute', lambda dispatch, _check_range: calls.append(dispatch.shader.constants))
  gpu = QCOMGPU()
  gpu.registers.update({
    mesa.REG_A6XX_SP_CS_NDRANGE_0: qreg.a6xx_sp_cs_ndrange_0(kerneldim=3),
    mesa.REG_A6XX_SP_CS_CNTL_0: qreg.a6xx_sp_cs_cntl_0(threadsize=mesa.THREAD64),
    mesa.REG_A6XX_SP_CS_INSTR_SIZE: 1,
    mesa.REG_A6XX_SP_CS_CONST_CONFIG_0: qreg.a6xx_sp_cs_const_config_0(localidregid=0xfc, wgidconstid=0xfc, wgsizeconstid=0xfc, wgoffsetconstid=0xfc),
    mesa.REG_A6XX_SP_CS_CONST_CONFIG: qreg.a6xx_sp_cs_const_config(constlen=1, enabled=True),
  })
  gpu.loaded_state[(mesa.SB6_CS_SHADER, mesa.ST6_SHADER)] = bytes(128)
  gpu.loaded_state[(mesa.SB6_CS_SHADER, mesa.ST6_CONSTANTS)] = bytes.fromhex('78563412000000000000000000000000')

  gpu.execute((pkt7_hdr(mesa.CP_EXEC_CS, 4), 0, 1, 1, 1))
  gpu.registers[mesa.REG_A6XX_SP_CS_CONST_CONFIG] = qreg.a6xx_sp_cs_const_config(constlen=0, enabled=False)
  gpu.execute((pkt7_hdr(mesa.CP_EXEC_CS, 4), 0, 1, 1, 1))

  assert calls == [(0x12345678, 0, 0, 0), ()]


def test_execute_compute_shader_rejects_control_word():
  gpu = QCOMGPU()
  with pytest.raises(NotImplementedError, match='CP_EXEC_CS control word'):
    gpu.execute((pkt7_hdr(mesa.CP_EXEC_CS, 4), 1, 2, 3, 4))


def test_execute_compute_shader_requires_configuration():
  gpu = QCOMGPU()
  with pytest.raises(ValueError, match='compute constant configuration is not set'):
    gpu.execute((pkt7_hdr(mesa.CP_EXEC_CS, 4), 0, 2, 3, 4))


def test_wave_size_comes_from_compute_control():
  gpu = QCOMGPU()
  gpu.registers[mesa.REG_A6XX_SP_CS_CNTL_0] = qreg.a6xx_sp_cs_cntl_0(threadsize=mesa.THREAD64)
  assert gpu.register_layout().wave_size == 64
  gpu.registers[mesa.REG_A6XX_SP_CS_CNTL_0] = qreg.a6xx_sp_cs_cntl_0(threadsize=mesa.THREAD128)
  assert gpu.register_layout().wave_size == 128

def test_merged_register_mode_comes_from_compute_control():
  gpu = QCOMGPU()
  gpu.registers[mesa.REG_A6XX_SP_CS_CNTL_0] = qreg.a6xx_sp_cs_cntl_0(threadsize=mesa.THREAD64)
  assert not gpu.register_layout().mergedregs
  gpu.registers[mesa.REG_A6XX_SP_CS_CNTL_0] |= mesa.A6XX_SP_CS_CNTL_0_MERGEDREGS
  assert gpu.register_layout().mergedregs


def test_wave_size_requires_compute_control():
  with pytest.raises(ValueError, match='compute shader control'):
    QCOMGPU().register_layout()

@pytest.mark.parametrize('thread_size', [mesa.THREAD64, mesa.THREAD128])
def test_scalar_threadsize_is_rejected_unless_ignored_by_hardware(thread_size):
  gpu = QCOMGPU()
  gpu.registers[mesa.REG_A6XX_SP_CS_CNTL_0] = qreg.a6xx_sp_cs_cntl_0(threadsize=thread_size)
  gpu.registers[mesa.REG_A6XX_SP_CS_WGE_CNTL] = qreg.a6xx_sp_cs_wge_cntl(threadsize=thread_size, threadsize_scalar=True)
  if thread_size == mesa.THREAD64:
    with pytest.raises(NotImplementedError, match='THREADSIZE_SCALAR'): gpu.register_layout()
  else: assert gpu.register_layout().wave_size == 128

@pytest.mark.parametrize('linear', [False, True])
def test_unimplemented_system_value_outputs_fail_before_dispatch(monkeypatch, linear):
  def unexpected(*args, **kwargs): raise AssertionError('unsupported system values reached dispatch')
  monkeypatch.setattr(Dispatch, 'execute', unexpected)
  gpu = QCOMGPU()
  gpu.execute((pkt7_hdr(mesa.CP_SET_MARKER, 1), mesa.RM6_COMPUTE,
               pkt4_hdr(mesa.REG_A6XX_SP_CS_CONST_CONFIG_0, 2),
               qreg.a6xx_sp_cs_const_config_0(wgoffsetconstid=0xfc if linear else 0),
               qreg.a6xx_sp_cs_wge_cntl(linearlocalidregid=0 if linear else 0xfc)))
  with pytest.raises(NotImplementedError, match='LINEARLOCALIDREGID' if linear else 'WGOFFSETCONSTID'):
    gpu.execute((pkt7_hdr(mesa.CP_EXEC_CS, 4), 0, 1, 1, 1))


def test_local_id_register():
  gpu = QCOMGPU()
  gpu.registers[mesa.REG_A6XX_SP_CS_CONST_CONFIG_0] = qreg.a6xx_sp_cs_const_config_0(localidregid=20, wgoffsetconstid=0xfc)
  assert gpu.system_value_locations() == (5, 0, 0)

  gpu.registers[mesa.REG_A6XX_SP_CS_CONST_CONFIG_0] = qreg.a6xx_sp_cs_const_config_0(localidregid=0xfc, wgoffsetconstid=0xfc)
  assert gpu.system_value_locations() == (None, 0, 0)


def test_local_id_register_rejects_unaligned_encoding():
  gpu = QCOMGPU()
  gpu.registers[mesa.REG_A6XX_SP_CS_CONST_CONFIG_0] = qreg.a6xx_sp_cs_const_config_0(localidregid=21, wgoffsetconstid=0xfc)
  with pytest.raises(ValueError, match='unaligned local identifier register'):
    gpu.system_value_locations()


def test_workgroup_id_register():
  gpu = QCOMGPU()
  gpu.registers[mesa.REG_A6XX_SP_CS_CONST_CONFIG_0] = qreg.a6xx_sp_cs_const_config_0(wgidconstid=24, wgoffsetconstid=0xfc)
  assert gpu.system_value_locations() == (0, 6, 0)

  gpu.registers[mesa.REG_A6XX_SP_CS_CONST_CONFIG_0] = qreg.a6xx_sp_cs_const_config_0(wgidconstid=0xfc, wgoffsetconstid=0xfc)
  assert gpu.system_value_locations() == (0, None, 0)


def test_workgroup_id_register_rejects_unaligned_encoding():
  gpu = QCOMGPU()
  gpu.registers[mesa.REG_A6XX_SP_CS_CONST_CONFIG_0] = qreg.a6xx_sp_cs_const_config_0(wgidconstid=25, wgoffsetconstid=0xfc)
  with pytest.raises(ValueError, match='unaligned workgroup identifier register'):
    gpu.system_value_locations()


def test_workgroup_size_constant():
  gpu = QCOMGPU()
  gpu.registers[mesa.REG_A6XX_SP_CS_CONST_CONFIG_0] = qreg.a6xx_sp_cs_const_config_0(wgsizeconstid=28, wgoffsetconstid=0xfc)
  assert gpu.system_value_locations() == (0, 0, 28)

  gpu.registers[mesa.REG_A6XX_SP_CS_CONST_CONFIG_0] = qreg.a6xx_sp_cs_const_config_0(wgsizeconstid=0xfc, wgoffsetconstid=0xfc)
  assert gpu.system_value_locations() == (0, 0, None)

def test_local_memory_size():
  gpu = QCOMGPU()
  gpu.registers[mesa.REG_A6XX_SP_CS_CNTL_1] = qreg.a6xx_sp_cs_cntl_1(shared_size=0)
  assert gpu.local_memory_size() == 32 * 1024

  gpu.registers[mesa.REG_A6XX_SP_CS_CNTL_1] = qreg.a6xx_sp_cs_cntl_1(shared_size=3)
  assert gpu.local_memory_size() == 4 * 1024


def test_constant_words_preserve_loaded_bits():
  gpu = QCOMGPU()
  gpu.loaded_state[(mesa.SB6_CS_SHADER, mesa.ST6_CONSTANTS)] = bytes.fromhex('78563412f0debc9a0000803f00000080')
  assert gpu.constant_words() == (0x12345678, 0x9abcdef0, 0x3f800000, 0x80000000)

@pytest.mark.parametrize('mergedregs', [False, True])
def test_pm4_constant_mode_reaches_native_execution(mergedregs, monkeypatch):
  # Mesa ir3-cat1.xml: mov.u16u16 hr0.x, hc0.y; end. Pad to one shader state unit.
  code = bytes.fromhex('01000000008028200000000000000003').ljust(128, b'\0')
  shader = (ctypes.c_uint8 * 128).from_buffer_copy(code)
  constants = (ctypes.c_uint32 * 4)(0xabcd1234, 0xffff5678, 0, 0)
  observed = []
  original_execute = IR3Program.execute

  def execute_and_observe(program, workgroup):
    original_execute(program, workgroup)
    observed.append(workgroup.read_register(IR3Register('hr', 0, 0), 0))

  monkeypatch.setattr(IR3Program, 'execute', execute_and_observe)

  gpu = QCOMGPU()
  gpu.execute((
    pkt7_hdr(mesa.CP_SET_MARKER, 1), mesa.RM6_COMPUTE,
    pkt4_hdr(mesa.REG_A6XX_SP_CS_NDRANGE_0, 1), qreg.a6xx_sp_cs_ndrange_0(kerneldim=3),
    pkt4_hdr(mesa.REG_A6XX_SP_CS_CNTL_0, 1), qreg.a6xx_sp_cs_cntl_0(threadsize=mesa.THREAD64, mergedregs=mergedregs),
    pkt4_hdr(mesa.REG_A6XX_SP_CS_INSTR_SIZE, 1), 1,
    pkt4_hdr(mesa.REG_A6XX_SP_CS_CONST_CONFIG_0, 1),
    qreg.a6xx_sp_cs_const_config_0(localidregid=0xfc, wgidconstid=0xfc, wgsizeconstid=0xfc, wgoffsetconstid=0xfc),
  ))
  for state_type, data in ((mesa.ST6_SHADER, shader), (mesa.ST6_CONSTANTS, constants)):
    address = ctypes.addressof(data)
    control = qreg.cp_load_state6_0(state_type=state_type, state_src=mesa.SS6_INDIRECT, state_block=mesa.SB6_CS_SHADER, num_unit=1)
    gpu.execute((pkt7_hdr(mesa.CP_LOAD_STATE6_FRAG, 3), control, address & 0xffffffff, address >> 32))

  # Toggle the mode on the same GPU to catch stale dispatch state and runner cache keys.
  for demotion, expected in ((False, 0xabcd), (True, 0x5678), (False, 0xabcd)):
    gpu.execute((pkt4_hdr(mesa.REG_A6XX_SP_MODE_CNTL, 1), qreg.a6xx_sp_mode_cntl(constant_demotion_enable=demotion),
                 pkt7_hdr(mesa.CP_EXEC_CS, 4), 0, 1, 1, 1))
    assert observed[-1] == expected

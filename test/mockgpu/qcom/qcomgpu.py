import ctypes
import struct
import time
from collections.abc import Callable
from dataclasses import dataclass

from tinygrad.runtime.autogen import mesa
from test.mockgpu.qcom.emu import Dispatch, PrivateMemory, RegisterLayout

_A6XX_INSTRUCTION_GROUP_BYTES = 16 * 8
_A6XX_INSTRUCTION_GROUP_COUNT_MASK = (1 << 28) - 1
_PM4_TYPE_MASK = 0xf0000000
_STATE_UNIT_BYTES = {
  (mesa.SB6_CS_SHADER, mesa.ST6_SHADER): 128,
  (mesa.SB6_CS_SHADER, mesa.ST6_CONSTANTS): 16,
  (mesa.SB6_CS_SHADER, mesa.ST6_UAV): 64,
  (mesa.SB6_CS_TEX, mesa.ST6_SHADER): 16,
  (mesa.SB6_CS_TEX, mesa.ST6_CONSTANTS): 64,
}

@dataclass(frozen=True)
class PM4Packet:
  header: int
  values: tuple[int, ...]

def _parity(value: int) -> int:
  return 1 ^ (value.bit_count() & 1)

def decode_pm4(words: tuple[int, ...]) -> tuple[PM4Packet, ...]:
  # Mesa freedreno_pm4.h: pm4_pkt4_hdr / pm4_pkt7_hdr (bits high to low).
  # Type4: type[31:28], reg parity[27], reserved[26], register[25:8], count parity[7], count[6:0].
  # Type7: type[31:28], reserved[27:24], opcode parity[23], opcode[22:16], count parity[15], reserved[14], count[13:0].
  if any(not 0 <= word <= 0xffffffff for word in words):
    raise ValueError('PM4 words must be unsigned 32-bit integers')

  packets: list[PM4Packet] = []
  position = 0
  while position < len(words):
    header = words[position]
    position += 1

    packet_type = header & _PM4_TYPE_MASK
    if packet_type == mesa.CP_TYPE4_PKT:
      count = header & 0x7f
      first_register = (header >> 8) & 0x3ffff
      expected = (mesa.CP_TYPE4_PKT | count | _parity(count) << 7 |
                  first_register << 8 | _parity(first_register) << 27)
      if count == 0: raise ValueError('empty PM4 register write')
      if first_register + count > 0x40000: raise ValueError('PM4 register write exceeds register space')
    elif packet_type == mesa.CP_TYPE7_PKT:
      count = header & 0x3fff
      opcode = (header >> 16) & 0x7f
      expected = mesa.CP_TYPE7_PKT | count | _parity(count) << 15 | opcode << 16 | _parity(opcode) << 23
    else:
      raise NotImplementedError(f'unsupported PM4 packet type {packet_type:#x}')

    if header != expected: raise ValueError(f'invalid PM4 packet header {header:#x}')
    end = position + count
    if end > len(words): raise ValueError('truncated PM4 packet')
    packets.append(PM4Packet(header, words[position:end]))
    position = end

  return tuple(packets)


class QCOMGPU:
  def __init__(self, check_range: Callable[[int, int], object] | None = None,
               execute_shader: Callable[[Dispatch, Callable[[int, int], object] | None], object] | None = None,
               clock: Callable[[], float] | None = None):
    self.registers: dict[int, int] = {}
    self.operation_mode: int | None = None
    self.loaded_state: dict[tuple[int, int], bytes] = {}
    self.check_range = check_range
    self.execute_shader = execute_shader
    self._clock = clock or time.monotonic

  def _set_marker(self, values: tuple[int, ...]):
    if len(values) != 1: raise ValueError('invalid CP_SET_MARKER payload')
    control = values[0]
    if control & ~mesa.A6XX_CP_SET_MARKER_0_MODE__MASK:
      raise NotImplementedError(f'unsupported CP_SET_MARKER control word {control:#x}')
    mode = (control & mesa.A6XX_CP_SET_MARKER_0_MODE__MASK) >> mesa.A6XX_CP_SET_MARKER_0_MODE__SHIFT
    if mode != mesa.RM6_COMPUTE: raise NotImplementedError(f'unsupported A6xx operation mode {mode}')
    self.operation_mode = mode

  def _wait_reg_mem(self, values: tuple[int, ...]) -> bool:
    if len(values) != 6: raise ValueError('invalid CP_WAIT_REG_MEM payload')
    control, address_low, address_high, reference, mask, _delay = values
    expected_control = mesa.WRITE_GE << mesa.CP_WAIT_REG_MEM_0_FUNCTION__SHIFT | \
      mesa.POLL_MEMORY << mesa.CP_WAIT_REG_MEM_0_POLL__SHIFT
    if control != expected_control: raise NotImplementedError(f'unsupported CP_WAIT_REG_MEM control word {control:#x}')
    address = address_low | address_high << 32
    if address == 0: raise ValueError('null CP_WAIT_REG_MEM address')
    if self.check_range is not None: self.check_range(address, 4)
    return (ctypes.c_uint32.from_address(address).value & mask) >= reference

  def _event_write(self, values: tuple[int, ...]):
    if len(values) not in (1, 4): raise ValueError('invalid CP_EVENT_WRITE payload')
    event = values[0] & mesa.CP_EVENT_WRITE_0_EVENT__MASK
    if values[0] != event: raise NotImplementedError(f'unsupported CP_EVENT_WRITE control word {values[0]:#x}')
    if event == mesa.CACHE_INVALIDATE and len(values) == 1:
      return  # CPU and MockGPU share one coherent host mapping.
    if event != mesa.CACHE_FLUSH_TS or len(values) != 4:
      raise NotImplementedError(f'unsupported CP_EVENT_WRITE event {event:#x}')
    address = values[1] | values[2] << 32
    if address == 0: raise ValueError('null CP_EVENT_WRITE address')
    if self.check_range is not None: self.check_range(address, 4)
    ctypes.c_uint32.from_address(address).value = values[3]

  def _reg_to_mem(self, values: tuple[int, ...]):
    if len(values) != 3: raise ValueError('invalid CP_REG_TO_MEM payload')
    control, address_low, address_high = values
    register = (control & mesa.CP_REG_TO_MEM_0_REG__MASK) >> mesa.CP_REG_TO_MEM_0_REG__SHIFT
    count = (control & mesa.CP_REG_TO_MEM_0_CNT__MASK) >> mesa.CP_REG_TO_MEM_0_CNT__SHIFT
    count = max(count, 1)
    is_64b = bool(control & mesa.CP_REG_TO_MEM_0_64B)
    if control & mesa.CP_REG_TO_MEM_0_ACCUMULATE:
      raise NotImplementedError('CP_REG_TO_MEM accumulate is not supported')
    if is_64b and (register != mesa.REG_A6XX_CP_ALWAYS_ON_COUNTER or count != 2):
      raise NotImplementedError('unsupported CP_REG_TO_MEM 64-bit source')

    address = address_low | address_high << 32
    byte_count = 8 if is_64b else count * 4
    if address == 0: raise ValueError('null CP_REG_TO_MEM address')
    if address + byte_count > 1 << 64: raise ValueError('CP_REG_TO_MEM address range exceeds 64 bits')
    if self.check_range is not None: self.check_range(address, byte_count)

    if is_64b:
      # Mesa's CP_REG_TO_MEM XML describes 64B as a 64-bit source; A6xx's
      # timestamp path emits CNT=2 for the 64-bit CP_ALWAYS_ON_COUNTER.
      # QCOMSignal's 19.2 divider is 19.2 MHz; this is host elapsed time,
      # not a claim of cycle-accurate A630 emulation.
      value = int(self._clock() * 19_200_000) & 0xffffffffffffffff
      ctypes.c_uint64.from_address(address).value = value
      return

    source = []
    for offset in range(count):
      source_register = register + offset
      if source_register not in self.registers:
        raise ValueError(f'unknown CP_REG_TO_MEM register {source_register:#x}')
      source.append(self.registers[source_register])
    for offset, value in enumerate(source):
      ctypes.c_uint32.from_address(address + offset * 4).value = value

  def _load_state(self, values: tuple[int, ...]):
    if len(values) != 3: raise ValueError('invalid CP_LOAD_STATE6_FRAG payload')

    # Decode the command.
    control, address_low, address_high = values
    destination_offset = (control & mesa.CP_LOAD_STATE6_0_DST_OFF__MASK) >> mesa.CP_LOAD_STATE6_0_DST_OFF__SHIFT
    state_type = (control & mesa.CP_LOAD_STATE6_0_STATE_TYPE__MASK) >> mesa.CP_LOAD_STATE6_0_STATE_TYPE__SHIFT
    state_source = (control & mesa.CP_LOAD_STATE6_0_STATE_SRC__MASK) >> mesa.CP_LOAD_STATE6_0_STATE_SRC__SHIFT
    state_block = (control & mesa.CP_LOAD_STATE6_0_STATE_BLOCK__MASK) >> mesa.CP_LOAD_STATE6_0_STATE_BLOCK__SHIFT
    unit_count = (control & mesa.CP_LOAD_STATE6_0_NUM_UNIT__MASK) >> mesa.CP_LOAD_STATE6_0_NUM_UNIT__SHIFT
    state_key = (state_block, state_type)
    source_address = address_low | (address_high << 32)

    # Check the load before touching memory.
    if destination_offset: raise NotImplementedError('CP_LOAD_STATE6_FRAG destination offset is not supported')
    if state_source != mesa.SS6_INDIRECT: raise NotImplementedError(f'unsupported A6xx state source {state_source}')
    if state_key not in _STATE_UNIT_BYTES:
      raise NotImplementedError(f'unsupported A6xx state block/type {state_block}/{state_type}')
    if unit_count == 0: raise ValueError('empty CP_LOAD_STATE6_FRAG state')
    if address_low & ~mesa.CP_LOAD_STATE6_1_EXT_SRC_ADDR__MASK:
      raise ValueError('unaligned CP_LOAD_STATE6_FRAG address')
    if source_address == 0: raise ValueError('null CP_LOAD_STATE6_FRAG address')
    unit_bytes = _STATE_UNIT_BYTES[state_key]
    byte_count = unit_count * unit_bytes
    if self.check_range is not None: self.check_range(source_address, byte_count)

    # Keep the bytes loaded now, not a pointer to memory that can change later.
    self.loaded_state[state_key] = ctypes.string_at(source_address, byte_count)

  def _execute_compute(self, values: tuple[int, ...]):
    if len(values) != 4: raise ValueError('invalid CP_EXEC_CS payload')
    if values[0] != 0: raise NotImplementedError(f'unsupported CP_EXEC_CS control word {values[0]:#x}')
    if self.execute_shader is None: raise RuntimeError('IR3 shader executor is not connected')
    layout = RegisterLayout(self.wave_size(), mergedregs=self.mergedregs(), constant_demotion=bool(
      self.registers.get(mesa.REG_A6XX_SP_MODE_CNTL, 0) & mesa.A6XX_SP_MODE_CNTL_CONSTANT_DEMOTION_ENABLE))
    const_config = self.registers.get(mesa.REG_A6XX_SP_CS_CONST_CONFIG)
    constants = self.constant_words() if const_config is None or const_config & mesa.A6XX_SP_CS_CONST_CONFIG_ENABLED else ()
    dispatch = Dispatch(code=self.shader_image(), workgroup_count=(values[1], values[2], values[3]),
                        local_size=self.local_size(), layout=layout, constants=constants,
                        local_id_register=self.local_id_register(), workgroup_id_register=self.workgroup_id_register(),
                        workgroup_size_constant=self.workgroup_size_constant(), local_memory_size=self.local_memory_size(),
                        private_memory=self.private_memory())
    self.execute_shader(dispatch, self.check_range)

  def execute_packet(self, packet: PM4Packet) -> bool | None:
    header, values = packet.header, packet.values
    packet_type = header & _PM4_TYPE_MASK
    if packet_type == mesa.CP_TYPE4_PKT:
      first_register = (header >> 8) & 0x3ffff
      for offset, value in enumerate(values): self.registers[first_register + offset] = value
    elif packet_type == mesa.CP_TYPE7_PKT:
      opcode = (header >> 16) & 0x7f
      match opcode:
        case mesa.CP_SET_MARKER: self._set_marker(values)
        case mesa.CP_WAIT_FOR_IDLE:
          if values: raise ValueError('invalid CP_WAIT_FOR_IDLE payload')
        case mesa.CP_WAIT_MEM_WRITES:
          if values: raise ValueError('invalid CP_WAIT_MEM_WRITES payload')
        case mesa.CP_WAIT_REG_MEM: return self._wait_reg_mem(values)
        case mesa.CP_EVENT_WRITE: self._event_write(values)
        case mesa.CP_REG_TO_MEM: self._reg_to_mem(values)
        case mesa.CP_LOAD_STATE6_FRAG: self._load_state(values)
        case mesa.CP_EXEC_CS: self._execute_compute(values)
        case _: raise NotImplementedError(f'unsupported PM4 command {opcode:#x}')
    else:
      raise NotImplementedError(f'unsupported PM4 packet type {packet_type:#x}')
    return None

  def execute(self, words: tuple[int, ...], start: int = 0) -> int | None:
    packets = decode_pm4(words)
    if not 0 <= start <= len(packets): raise ValueError(f'invalid PM4 packet cursor {start}')
    for position in range(start, len(packets)):
      if self.execute_packet(packets[position]) is False: return position
    return None

  def local_size(self) -> tuple[int, int, int]:
    control = self.registers[mesa.REG_A6XX_SP_CS_NDRANGE_0]
    kernel_dimension = (control & mesa.A6XX_SP_CS_NDRANGE_0_KERNELDIM__MASK) >> \
      mesa.A6XX_SP_CS_NDRANGE_0_KERNELDIM__SHIFT
    if kernel_dimension != 3: raise NotImplementedError(f'unsupported compute kernel dimension {kernel_dimension}')
    return (
      1 + ((control & mesa.A6XX_SP_CS_NDRANGE_0_LOCALSIZEX__MASK) >> mesa.A6XX_SP_CS_NDRANGE_0_LOCALSIZEX__SHIFT),
      1 + ((control & mesa.A6XX_SP_CS_NDRANGE_0_LOCALSIZEY__MASK) >> mesa.A6XX_SP_CS_NDRANGE_0_LOCALSIZEY__SHIFT),
      1 + ((control & mesa.A6XX_SP_CS_NDRANGE_0_LOCALSIZEZ__MASK) >> mesa.A6XX_SP_CS_NDRANGE_0_LOCALSIZEZ__SHIFT),
    )

  def global_size(self) -> tuple[int, int, int]:
    return (self.registers[mesa.REG_A6XX_SP_CS_NDRANGE_1], self.registers[mesa.REG_A6XX_SP_CS_NDRANGE_3],
            self.registers[mesa.REG_A6XX_SP_CS_NDRANGE_5])

  def global_offset(self) -> tuple[int, int, int]:
    return (self.registers[mesa.REG_A6XX_SP_CS_NDRANGE_2], self.registers[mesa.REG_A6XX_SP_CS_NDRANGE_4],
            self.registers[mesa.REG_A6XX_SP_CS_NDRANGE_6])

  def wave_size(self) -> int:
    if mesa.REG_A6XX_SP_CS_CNTL_0 not in self.registers: raise ValueError('compute shader control is not set')
    thread_size = (self.registers[mesa.REG_A6XX_SP_CS_CNTL_0] & mesa.A6XX_SP_CS_CNTL_0_THREADSIZE__MASK) >> \
      mesa.A6XX_SP_CS_CNTL_0_THREADSIZE__SHIFT
    return 128 if thread_size == mesa.THREAD128 else 64

  def mergedregs(self) -> bool:
    if mesa.REG_A6XX_SP_CS_CNTL_0 not in self.registers: raise ValueError('compute shader control is not set')
    return bool(self.registers[mesa.REG_A6XX_SP_CS_CNTL_0] & mesa.A6XX_SP_CS_CNTL_0_MERGEDREGS)

  def local_memory_size(self) -> int:
    control = self.registers.get(mesa.REG_A6XX_SP_CS_CNTL_1, 0)
    encoded = (control & mesa.A6XX_SP_CS_CNTL_1_SHARED_SIZE__MASK) >> mesa.A6XX_SP_CS_CNTL_1_SHARED_SIZE__SHIFT
    return 32 * 1024 if encoded == 0 else (encoded + 1) * 1024

  def private_memory(self) -> PrivateMemory | None:
    param = self.registers.get(mesa.REG_A6XX_SP_CS_PVT_MEM_PARAM, 0)
    size = self.registers.get(mesa.REG_A6XX_SP_CS_PVT_MEM_SIZE, 0)
    if param & ~(mesa.A6XX_SP_CS_PVT_MEM_PARAM_MEMSIZEPERITEM__MASK |
                 mesa.A6XX_SP_CS_PVT_MEM_PARAM_HWSTACKSIZEPERTHREAD__MASK):
      raise ValueError('reserved SP_CS_PVT_MEM_PARAM bits are set')
    if size & ~(mesa.A6XX_SP_CS_PVT_MEM_SIZE_TOTALPVTMEMSIZE__MASK |
                mesa.A6XX_SP_CS_PVT_MEM_SIZE_PERWAVEMEMLAYOUT):
      raise ValueError('reserved SP_CS_PVT_MEM_SIZE bits are set')

    # A6xx encodes private memory in 512-byte per-item and 4096-byte per-SP
    # units. A base may still be programmed for a shader with no private
    # memory, so only require it for a nonzero configuration.
    per_item = ((param & mesa.A6XX_SP_CS_PVT_MEM_PARAM_MEMSIZEPERITEM__MASK) >>
                mesa.A6XX_SP_CS_PVT_MEM_PARAM_MEMSIZEPERITEM__SHIFT) * 512
    per_sp = ((size & mesa.A6XX_SP_CS_PVT_MEM_SIZE_TOTALPVTMEMSIZE__MASK) >>
              mesa.A6XX_SP_CS_PVT_MEM_SIZE_TOTALPVTMEMSIZE__SHIFT) * 4096
    if per_item == 0 and per_sp == 0: return None
    if per_item == 0 or per_sp == 0: raise ValueError('incomplete private memory configuration')

    # The base is borrowed from the device-owned stack backing; range ownership
    # is checked when an LDP/STP access is translated by the emulator.
    base = self.registers.get(mesa.REG_A6XX_SP_CS_PVT_MEM_BASE, 0) | \
      self.registers.get(mesa.REG_A6XX_SP_CS_PVT_MEM_BASE + 1, 0) << 32
    if base == 0: raise ValueError('private memory base is not set')
    return PrivateMemory(base=base, per_item=per_item, per_sp=per_sp,
                         per_wave=bool(size & mesa.A6XX_SP_CS_PVT_MEM_SIZE_PERWAVEMEMLAYOUT))

  def constant_words(self) -> tuple[int, ...]:
    state_key = (mesa.SB6_CS_SHADER, mesa.ST6_CONSTANTS)
    if state_key not in self.loaded_state: raise ValueError('compute constant state is not loaded')
    data = self.loaded_state[state_key]
    return struct.unpack(f'<{len(data) // 4}I', data)

  def local_id_register(self) -> int | None:
    if mesa.REG_A6XX_SP_CS_CONST_CONFIG_0 not in self.registers:
      raise ValueError('compute constant configuration is not set')
    value = self.registers[mesa.REG_A6XX_SP_CS_CONST_CONFIG_0]
    encoded = (value & mesa.A6XX_SP_CS_CONST_CONFIG_0_LOCALIDREGID__MASK) >> \
      mesa.A6XX_SP_CS_CONST_CONFIG_0_LOCALIDREGID__SHIFT
    if encoded == 0xfc: return None
    if encoded % 4: raise ValueError(f'unaligned local identifier register {encoded:#x}')
    return encoded // 4

  def workgroup_id_register(self) -> int | None:
    if mesa.REG_A6XX_SP_CS_CONST_CONFIG_0 not in self.registers:
      raise ValueError('compute constant configuration is not set')
    value = self.registers[mesa.REG_A6XX_SP_CS_CONST_CONFIG_0]
    encoded = (value & mesa.A6XX_SP_CS_CONST_CONFIG_0_WGIDCONSTID__MASK) >> \
      mesa.A6XX_SP_CS_CONST_CONFIG_0_WGIDCONSTID__SHIFT
    if encoded == 0xfc: return None
    if encoded % 4: raise ValueError(f'unaligned workgroup identifier register {encoded:#x}')
    return encoded // 4

  def workgroup_size_constant(self) -> int | None:
    if mesa.REG_A6XX_SP_CS_CONST_CONFIG_0 not in self.registers:
      raise ValueError('compute constant configuration is not set')
    value = self.registers[mesa.REG_A6XX_SP_CS_CONST_CONFIG_0]
    encoded = (value & mesa.A6XX_SP_CS_CONST_CONFIG_0_WGSIZECONSTID__MASK) >> \
      mesa.A6XX_SP_CS_CONST_CONFIG_0_WGSIZECONSTID__SHIFT
    return None if encoded == 0xfc else encoded

  def shader_image(self) -> bytes:
    state_key = (mesa.SB6_CS_SHADER, mesa.ST6_SHADER)
    if state_key not in self.loaded_state: raise ValueError('compute shader state is not loaded')
    if mesa.REG_A6XX_SP_CS_INSTR_SIZE not in self.registers:
      raise ValueError('compute shader instruction size is not set')
    instruction_groups = self.registers[mesa.REG_A6XX_SP_CS_INSTR_SIZE]
    if instruction_groups & ~_A6XX_INSTRUCTION_GROUP_COUNT_MASK:
      raise ValueError('reserved compute shader instruction size bits are set')
    shader = self.loaded_state[state_key]
    if len(shader) != instruction_groups * _A6XX_INSTRUCTION_GROUP_BYTES:
      raise ValueError('compute shader state size does not match instruction size')
    return shader

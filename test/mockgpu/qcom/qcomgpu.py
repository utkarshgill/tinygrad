import ctypes
import struct
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass

from tinygrad.runtime.autogen import mesa
from test.mockgpu.qcom import a6xx_constants as a6xx
from test.mockgpu.qcom.emu import DEFAULT_LOCAL_MEMORY_BYTES, Dispatch, IR3Program, PrivateMemory, RegisterLayout

@dataclass(frozen=True)
class PM4Packet:
  packet_type: int
  target: int  # First register for type4; command opcode for type7.
  values: tuple[int, ...]

def _parity(value: int) -> int:
  return 1 ^ (value.bit_count() & 1)

def decode_pm4(words: tuple[int, ...], start: int = 0) -> Iterator[tuple[int, PM4Packet]]:
  """Decode packets as reached, yielding their offsets in 32-bit command words."""
  if type(start) is not int or not 0 <= start <= len(words): raise ValueError(f'invalid PM4 word cursor {start}')
  position = start
  while position < len(words):
    packet_type, target, count = _decode_pm4_header(words[position])
    end = position + 1 + count
    if end > len(words): raise ValueError('truncated PM4 packet')
    values = words[position + 1:end]
    if any(not 0 <= word <= 0xffffffff for word in values): raise ValueError('PM4 words must be unsigned 32-bit integers')
    yield position, PM4Packet(packet_type, target, values)
    position = end

def _decode_pm4_header(header: int) -> tuple[int, int, int]:
  """Validate one header and return (packet_type, target, payload word count)."""
  # Mesa freedreno_pm4.h: pm4_pkt4_hdr / pm4_pkt7_hdr (bits high to low).
  # Type4: type[31:28], reg parity[27], reserved[26], register[25:8], count parity[7], count[6:0].
  # Type7: type[31:28], reserved[27:24], opcode parity[23], opcode[22:16], count parity[15], reserved[14], count[13:0].
  if not 0 <= header <= 0xffffffff: raise ValueError('PM4 words must be unsigned 32-bit integers')

  packet_type = header & 0xf0000000
  if packet_type == mesa.CP_TYPE4_PKT:
    count = header & 0x7f
    target = (header >> 8) & 0x3ffff
    expected = (mesa.CP_TYPE4_PKT | count | _parity(count) << 7 |
                target << 8 | _parity(target) << 27)
    if count == 0: raise ValueError('empty PM4 register write')
    if target + count > 0x40000: raise ValueError('PM4 register write exceeds register space')
  elif packet_type == mesa.CP_TYPE7_PKT:
    count = header & 0x3fff
    target = (header >> 16) & 0x7f
    expected = mesa.CP_TYPE7_PKT | count | _parity(count) << 15 | target << 16 | _parity(target) << 23
  else:
    raise NotImplementedError(f'unsupported PM4 packet type {packet_type:#x}')

  if header != expected: raise ValueError(f'invalid PM4 packet header {header:#x}')
  return packet_type, target, count


class QCOMGPU:
  # cffdec.c: CP_LOAD_STATE6 units are instruction groups, vec4 constants, samplers or descriptors.
  _STATE_UNIT_BYTES = {
    (mesa.SB6_CS_SHADER, mesa.ST6_SHADER): a6xx.A630_INSTRUCTION_GROUP_BYTES,
    (mesa.SB6_CS_SHADER, mesa.ST6_CONSTANTS): 4 * ctypes.sizeof(ctypes.c_uint32),
    (mesa.SB6_CS_SHADER, mesa.ST6_UAV): a6xx.FDL6_TEX_CONST_DWORDS * ctypes.sizeof(ctypes.c_uint32),
    (mesa.SB6_CS_TEX, mesa.ST6_SHADER): a6xx.A6XX_TEX_SAMP_DWORDS * ctypes.sizeof(ctypes.c_uint32),
    (mesa.SB6_CS_TEX, mesa.ST6_CONSTANTS): a6xx.FDL6_TEX_CONST_DWORDS * ctypes.sizeof(ctypes.c_uint32),
  }

  def __init__(self, check_range: Callable[[int, int], object] | None = None,
               clock: Callable[[], float] | None = None):
    self.registers: dict[int, int] = {}
    self.loaded_state: dict[tuple[int, int], bytes] = {}
    self.check_range = check_range
    self._clock = clock or time.monotonic

  def _set_marker(self, values: tuple[int, ...]):
    if len(values) != 1: raise ValueError('invalid CP_SET_MARKER payload')
    control = values[0]
    if control & ~mesa.A6XX_CP_SET_MARKER_0_MODE__MASK:
      raise NotImplementedError(f'unsupported CP_SET_MARKER control word {control:#x}')
    mode = (control & mesa.A6XX_CP_SET_MARKER_0_MODE__MASK) >> mesa.A6XX_CP_SET_MARKER_0_MODE__SHIFT
    if mode != mesa.RM6_COMPUTE: raise NotImplementedError(f'unsupported A6xx operation mode {mode}')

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
    if state_key not in self._STATE_UNIT_BYTES:
      raise NotImplementedError(f'unsupported A6xx state block/type {state_block}/{state_type}')
    if unit_count == 0: raise ValueError('empty CP_LOAD_STATE6_FRAG state')
    if address_low & ~mesa.CP_LOAD_STATE6_1_EXT_SRC_ADDR__MASK:
      raise ValueError('unaligned CP_LOAD_STATE6_FRAG address')
    if source_address == 0: raise ValueError('null CP_LOAD_STATE6_FRAG address')
    unit_bytes = self._STATE_UNIT_BYTES[state_key]
    byte_count = unit_count * unit_bytes
    if self.check_range is not None: self.check_range(source_address, byte_count)

    # Keep the bytes loaded now, not a pointer to memory that can change later.
    self.loaded_state[state_key] = ctypes.string_at(source_address, byte_count)

  def _execute_compute(self, values: tuple[int, ...]):
    if len(values) != 4: raise ValueError('invalid CP_EXEC_CS payload')
    if values[0] != 0: raise NotImplementedError(f'unsupported CP_EXEC_CS control word {values[0]:#x}')
    local_id, workgroup_id, workgroup_size = self.system_value_locations()
    const_config = self.registers.get(mesa.REG_A6XX_SP_CS_CONST_CONFIG)
    constants = self.constant_words() if const_config is None or const_config & mesa.A6XX_SP_CS_CONST_CONFIG_ENABLED else ()
    code, layout = self.shader_image(), self.register_layout()
    local_memory_size, private_memory = self.local_memory_size(), self.private_memory()
    local_size = self.local_size()
    config = self.registers.get(mesa.REG_A6XX_SP_CS_CONFIG, 0)
    image_count = (config & mesa.A6XX_SP_CS_CONFIG_NUAV__MASK) >> mesa.A6XX_SP_CS_CONFIG_NUAV__SHIFT
    image_base = self.registers.get(mesa.REG_A6XX_SP_CS_UAV_BASE, 0) | \
                 self.registers.get(mesa.REG_A6XX_SP_CS_UAV_BASE + 1, 0) << 32
    texture_count = (config & mesa.A6XX_SP_CS_CONFIG_NTEX__MASK) >> mesa.A6XX_SP_CS_CONFIG_NTEX__SHIFT
    texture_base = self.registers.get(mesa.REG_A6XX_SP_CS_TEXMEMOBJ_BASE, 0) | \
                   self.registers.get(mesa.REG_A6XX_SP_CS_TEXMEMOBJ_BASE + 1, 0) << 32
    sampler_count = (config & mesa.A6XX_SP_CS_CONFIG_NSAMP__MASK) >> mesa.A6XX_SP_CS_CONFIG_NSAMP__SHIFT
    sampler_base = self.registers.get(mesa.REG_A6XX_SP_CS_SAMPLER_BASE, 0) | \
                   self.registers.get(mesa.REG_A6XX_SP_CS_SAMPLER_BASE + 1, 0) << 32
    mode = self.registers.get(mesa.REG_A6XX_SP_MODE_CNTL, 0)
    isam_mode = (mode & mesa.A6XX_SP_MODE_CNTL_ISAMMODE__MASK) >> mesa.A6XX_SP_MODE_CNTL_ISAMMODE__SHIFT
    if sampler_count and self.registers.get(mesa.REG_A6XX_TPL1_MODE_CNTL, 0) != isam_mode:
      raise NotImplementedError('unsupported shader/texture mode configuration')
    dispatch = Dispatch(IR3Program.from_binary(code), layout, (values[1], values[2], values[3]), local_size, constants=constants,
                        local_id_register=local_id, workgroup_id_register=workgroup_id, workgroup_size_constant=workgroup_size,
                        local_memory_size=local_memory_size, private_memory=private_memory,
                        image_descriptor_base=image_base, image_descriptor_count=image_count,
                        texture_descriptor_base=texture_base, texture_descriptor_count=texture_count,
                        sampler_descriptor_base=sampler_base, sampler_descriptor_count=sampler_count, isam_mode=isam_mode)
    dispatch.execute(self.check_range)

  def execute_packet(self, packet: PM4Packet) -> bool | None:
    values = packet.values
    if packet.packet_type == mesa.CP_TYPE4_PKT:
      first_register = packet.target
      for offset, value in enumerate(values): self.registers[first_register + offset] = value
    elif packet.packet_type == mesa.CP_TYPE7_PKT:
      opcode = packet.target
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
      raise NotImplementedError(f'unsupported PM4 packet type {packet.packet_type:#x}')
    return None

  def execute(self, words: tuple[int, ...], start: int = 0) -> int | None:
    for position, packet in decode_pm4(words, start):
      if self.execute_packet(packet) is False: return position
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

  def register_layout(self) -> RegisterLayout:
    if mesa.REG_A6XX_SP_CS_CNTL_0 not in self.registers: raise ValueError('compute shader control is not set')
    control = self.registers[mesa.REG_A6XX_SP_CS_CNTL_0]
    thread_size = (control & mesa.A6XX_SP_CS_CNTL_0_THREADSIZE__MASK) >> mesa.A6XX_SP_CS_CNTL_0_THREADSIZE__SHIFT
    wge = self.registers.get(mesa.REG_A6XX_SP_CS_WGE_CNTL, 0)
    # a6xx.xml: scalar mode selects one lane, except when WGE THREADSIZE selects 128.
    if wge & mesa.A6XX_SP_CS_WGE_CNTL_THREADSIZE_SCALAR and not wge & mesa.A6XX_SP_CS_WGE_CNTL_THREADSIZE__MASK:
      raise NotImplementedError('THREADSIZE_SCALAR is not implemented')
    return RegisterLayout(128 if thread_size == mesa.THREAD128 else 64, mergedregs=bool(control & mesa.A6XX_SP_CS_CNTL_0_MERGEDREGS),
                          constant_demotion=bool(self.registers.get(mesa.REG_A6XX_SP_MODE_CNTL, 0) & mesa.A6XX_SP_MODE_CNTL_CONSTANT_DEMOTION_ENABLE))

  def local_memory_size(self) -> int:
    control = self.registers.get(mesa.REG_A6XX_SP_CS_CNTL_1, 0)
    encoded = (control & mesa.A6XX_SP_CS_CNTL_1_SHARED_SIZE__MASK) >> mesa.A6XX_SP_CS_CNTL_1_SHARED_SIZE__SHIFT
    return DEFAULT_LOCAL_MEMORY_BYTES if encoded == 0 else (encoded + 1) * 1024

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

  def system_value_locations(self) -> tuple[int | None, int | None, int | None]:
    """Local-ID GPR, workgroup-ID GPR, and workgroup-size constant component."""
    if mesa.REG_A6XX_SP_CS_CONST_CONFIG_0 not in self.registers:
      raise ValueError('compute constant configuration is not set')
    value = self.registers[mesa.REG_A6XX_SP_CS_CONST_CONFIG_0]
    workgroup_offset = (value & mesa.A6XX_SP_CS_CONST_CONFIG_0_WGOFFSETCONSTID__MASK) >> \
      mesa.A6XX_SP_CS_CONST_CONFIG_0_WGOFFSETCONSTID__SHIFT
    if workgroup_offset != a6xx.INVALID_REG: raise NotImplementedError('WGOFFSETCONSTID is not implemented')
    wge = self.registers.get(mesa.REG_A6XX_SP_CS_WGE_CNTL, a6xx.INVALID_REG)
    linear_local_id = (wge & mesa.A6XX_SP_CS_WGE_CNTL_LINEARLOCALIDREGID__MASK) >> mesa.A6XX_SP_CS_WGE_CNTL_LINEARLOCALIDREGID__SHIFT
    if linear_local_id != a6xx.INVALID_REG: raise NotImplementedError('LINEARLOCALIDREGID is not implemented')
    local_id = (value & mesa.A6XX_SP_CS_CONST_CONFIG_0_LOCALIDREGID__MASK) >> \
      mesa.A6XX_SP_CS_CONST_CONFIG_0_LOCALIDREGID__SHIFT
    workgroup_id = (value & mesa.A6XX_SP_CS_CONST_CONFIG_0_WGIDCONSTID__MASK) >> \
      mesa.A6XX_SP_CS_CONST_CONFIG_0_WGIDCONSTID__SHIFT
    workgroup_size = (value & mesa.A6XX_SP_CS_CONST_CONFIG_0_WGSIZECONSTID__MASK) >> \
      mesa.A6XX_SP_CS_CONST_CONFIG_0_WGSIZECONSTID__SHIFT
    for name, encoded in (('local', local_id), ('workgroup', workgroup_id)):
      if encoded % 4: raise ValueError(f'unaligned {name} identifier register {encoded:#x}')
    return (None if local_id == a6xx.INVALID_REG else local_id // 4,
            None if workgroup_id == a6xx.INVALID_REG else workgroup_id // 4,
            None if workgroup_size == a6xx.INVALID_REG else workgroup_size)

  def shader_image(self) -> bytes:
    state_key = (mesa.SB6_CS_SHADER, mesa.ST6_SHADER)
    if state_key not in self.loaded_state: raise ValueError('compute shader state is not loaded')
    if mesa.REG_A6XX_SP_CS_INSTR_SIZE not in self.registers:
      raise ValueError('compute shader instruction size is not set')
    instruction_groups = self.registers[mesa.REG_A6XX_SP_CS_INSTR_SIZE]
    if instruction_groups & ~a6xx.A6XX_SP_CS_INSTR_SIZE__MASK:
      raise ValueError('reserved compute shader instruction size bits are set')
    shader = self.loaded_state[state_key]
    if len(shader) != instruction_groups * a6xx.A630_INSTRUCTION_GROUP_BYTES:
      raise ValueError('compute shader state size does not match instruction size')
    return shader

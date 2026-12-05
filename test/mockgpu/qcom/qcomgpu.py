import ctypes, time
from dataclasses import dataclass
from typing import cast
from tinygrad.runtime.autogen import mesa

_SP_CS_INSTR_SIZE_MASK = (1 << 28) - 1  # a6xx.xml defines SP_CS_INSTR_SIZE in bits 0-27.

@dataclass(frozen=True)
class ImageDescriptor:
  address: int
  width: int
  height: int
  pitch: int
  itemsize: int
  swizzle: tuple[int, int, int, int]

@dataclass(frozen=True)
class SamplerDescriptor:
  wrap: tuple[int, int, int]
  unnormalized: bool

def _parity(value): return 1 ^ value.bit_count() & 1

def decode_pm4(words):
  if any(not isinstance(word, int) or not 0 <= word <= 0xffffffff for word in words):
    raise ValueError('PM4 words must be unsigned 32-bit integers')
  packets, pc = [], 0
  while pc < len(words):
    header = words[pc]
    pc += 1
    packet_type = header >> 28
    if packet_type == 7:
      count, key = header & 0x3fff, (header >> 16) & 0x7f
      expected = mesa.CP_TYPE7_PKT | count | _parity(count) << 15 | key << 16 | _parity(key) << 23
    elif packet_type == 4:
      count, key = header & 0x7f, (header >> 8) & 0x3ffff
      if count == 0: raise ValueError('empty PM4 type 4 packet')
      if key + count > 0x40000: raise ValueError('PM4 register packet exceeds register space')
      expected = mesa.CP_TYPE4_PKT | count | _parity(count) << 7 | key << 8 | _parity(key) << 27
    else:
      raise NotImplementedError(f'unsupported PM4 packet type {packet_type}')
    if header != expected: raise ValueError(f'invalid PM4 type {packet_type} header {header:#x}')
    if pc + count > len(words): raise ValueError('truncated PM4 packet')
    packets.append((packet_type, key, tuple(words[pc:pc+count])))
    pc += count
  return packets

class QCOMGPU:
  def __init__(self, executor=None, check_range=None):
    self.regs = {}
    self.state = {}
    self.state_units = {}
    self.state_data = {}
    self.executor = executor
    self.check_range = check_range

  def _state_data(self, key, unit_size):
    size = self.state_units[key] * unit_size
    if key in self.state_data:
      if len(self.state_data[key]) != size: raise ValueError('loaded state size does not match unit count')
      return self.state_data[key]
    if self.check_range is not None: self.check_range(self.state[key], size)
    return ctypes.string_at(self.state[key], size)

  def shader_image(self):
    key = (mesa.SB6_CS_SHADER, mesa.ST_SHADER)
    instruction_units = self.regs[mesa.REG_A6XX_SP_CS_INSTR_SIZE]
    if instruction_units & ~_SP_CS_INSTR_SIZE_MASK: raise ValueError('reserved A6XX shader instruction size bits are set')
    size = instruction_units * 128
    if self.state_units[key] * 128 != size: raise ValueError('shader state size does not match instruction size')
    return self._state_data(key, 128)

  def local_size(self):
    value = self.regs[mesa.REG_A6XX_SP_CS_NDRANGE_0]
    kernel_dim = (value & mesa.A6XX_SP_CS_NDRANGE_0_KERNELDIM__MASK) >> mesa.A6XX_SP_CS_NDRANGE_0_KERNELDIM__SHIFT
    if kernel_dim != 3: raise NotImplementedError(f'unsupported compute kernel dimension {kernel_dim}')
    return tuple(1 + ((value & mask) >> shift) for mask, shift in (
      (mesa.A6XX_SP_CS_NDRANGE_0_LOCALSIZEX__MASK, mesa.A6XX_SP_CS_NDRANGE_0_LOCALSIZEX__SHIFT),
      (mesa.A6XX_SP_CS_NDRANGE_0_LOCALSIZEY__MASK, mesa.A6XX_SP_CS_NDRANGE_0_LOCALSIZEY__SHIFT),
      (mesa.A6XX_SP_CS_NDRANGE_0_LOCALSIZEZ__MASK, mesa.A6XX_SP_CS_NDRANGE_0_LOCALSIZEZ__SHIFT)))

  def constant_regs(self, lane_count):
    key = (mesa.SB6_CS_SHADER, mesa.ST_CONSTANTS)
    data = self._state_data(key, 16)
    words = (ctypes.c_uint32 * (len(data) // 4)).from_buffer_copy(data)
    return {('c', index // 4, index % 4): [value] * lane_count for index, value in enumerate(words)}

  def image_descriptors(self, state_block, state_type, count):
    key = (state_block, state_type)
    if count == 0: return ()
    if key not in self.state: raise ValueError('active A6XX image state is not loaded')
    if count > self.state_units[key]: raise ValueError('active A6XX image count exceeds loaded state')
    data = self._state_data(key, 64)
    words = (ctypes.c_uint32 * (len(data) // 4)).from_buffer_copy(data)
    descriptors = []
    for index in range(count):
      descriptor = words[index * 16:(index + 1) * 16]
      fmt = (descriptor[0] & mesa.A6XX_TEX_CONST_0_FMT__MASK) >> mesa.A6XX_TEX_CONST_0_FMT__SHIFT
      if fmt == mesa.FMT6_32_32_32_32_FLOAT: itemsize = 4
      elif fmt == mesa.FMT6_16_16_16_16_FLOAT: itemsize = 2
      else: raise NotImplementedError(f'unsupported A6XX image format {fmt}')
      tile_mode = (descriptor[0] & mesa.A6XX_TEX_CONST_0_TILE_MODE__MASK) >> mesa.A6XX_TEX_CONST_0_TILE_MODE__SHIFT
      swap = (descriptor[0] & mesa.A6XX_TEX_CONST_0_SWAP__MASK) >> mesa.A6XX_TEX_CONST_0_SWAP__SHIFT
      image_type = (descriptor[2] & mesa.A6XX_TEX_CONST_2_TYPE__MASK) >> mesa.A6XX_TEX_CONST_2_TYPE__SHIFT
      if tile_mode != 0 or image_type != mesa.A6XX_TEX_2D or swap:
        raise NotImplementedError(f'unsupported A6XX image layout {tile_mode}/{image_type}/{swap}')
      width = (descriptor[1] & mesa.A6XX_TEX_CONST_1_WIDTH__MASK) >> mesa.A6XX_TEX_CONST_1_WIDTH__SHIFT
      height = (descriptor[1] & mesa.A6XX_TEX_CONST_1_HEIGHT__MASK) >> mesa.A6XX_TEX_CONST_1_HEIGHT__SHIFT
      pitch = (descriptor[2] & mesa.A6XX_TEX_CONST_2_PITCH__MASK) >> mesa.A6XX_TEX_CONST_2_PITCH__SHIFT
      if descriptor[4] & ~mesa.A6XX_TEX_CONST_4_BASE_LO__MASK: raise ValueError('unaligned A6XX image address')
      address = (descriptor[4] & mesa.A6XX_TEX_CONST_4_BASE_LO__MASK) | \
        (descriptor[5] & mesa.A6XX_TEX_CONST_5_BASE_HI__MASK) << 32
      if not address or not width or not height or pitch < width * itemsize * 4:
        raise ValueError('invalid A6XX image descriptor')
      if self.check_range is not None: self.check_range(address, pitch * height)
      swizzle = cast(tuple[int, int, int, int], tuple((descriptor[0] & mask) >> shift for mask, shift in (
        (mesa.A6XX_TEX_CONST_0_SWIZ_X__MASK, mesa.A6XX_TEX_CONST_0_SWIZ_X__SHIFT),
        (mesa.A6XX_TEX_CONST_0_SWIZ_Y__MASK, mesa.A6XX_TEX_CONST_0_SWIZ_Y__SHIFT),
        (mesa.A6XX_TEX_CONST_0_SWIZ_Z__MASK, mesa.A6XX_TEX_CONST_0_SWIZ_Z__SHIFT),
        (mesa.A6XX_TEX_CONST_0_SWIZ_W__MASK, mesa.A6XX_TEX_CONST_0_SWIZ_W__SHIFT))))
      descriptors.append(ImageDescriptor(address, width, height, pitch, itemsize, swizzle))
    return tuple(descriptors)

  def sampler_descriptors(self, count):
    key = (mesa.SB6_CS_TEX, mesa.ST_SHADER)
    if count == 0: return ()
    if key not in self.state: raise ValueError('active A6XX sampler state is not loaded')
    if count > self.state_units[key]: raise ValueError('active A6XX sampler count exceeds loaded state')
    data = self._state_data(key, 16)
    words = (ctypes.c_uint32 * (len(data) // 4)).from_buffer_copy(data)
    samplers = []
    for index in range(count):
      word0, word1 = words[index * 4:index * 4 + 2]
      wrap = cast(tuple[int, int, int], tuple((word0 & mask) >> shift for mask, shift in (
        (mesa.A6XX_TEX_SAMP_0_WRAP_S__MASK, mesa.A6XX_TEX_SAMP_0_WRAP_S__SHIFT),
        (mesa.A6XX_TEX_SAMP_0_WRAP_T__MASK, mesa.A6XX_TEX_SAMP_0_WRAP_T__SHIFT),
        (mesa.A6XX_TEX_SAMP_0_WRAP_R__MASK, mesa.A6XX_TEX_SAMP_0_WRAP_R__SHIFT))))
      samplers.append(SamplerDescriptor(wrap, bool(word1 & mesa.A6XX_TEX_SAMP_1_UNNORM_COORDS)))
    return tuple(samplers)

  def resource_descriptors(self):
    value = self.regs.get(mesa.REG_A6XX_SP_CS_CONFIG, 0)
    if not value & mesa.A6XX_SP_CS_CONFIG_ENABLED: return (), (), ()
    if value & (mesa.A6XX_SP_CS_CONFIG_BINDLESS_TEX | mesa.A6XX_SP_CS_CONFIG_BINDLESS_SAMP |
                mesa.A6XX_SP_CS_CONFIG_BINDLESS_UAV | mesa.A6XX_SP_CS_CONFIG_BINDLESS_UBO):
      raise NotImplementedError('bindless A6XX resources are unsupported')
    texture_count = (value & mesa.A6XX_SP_CS_CONFIG_NTEX__MASK) >> mesa.A6XX_SP_CS_CONFIG_NTEX__SHIFT
    sampler_count = (value & mesa.A6XX_SP_CS_CONFIG_NSAMP__MASK) >> mesa.A6XX_SP_CS_CONFIG_NSAMP__SHIFT
    uav_count = (value & mesa.A6XX_SP_CS_CONFIG_NUAV__MASK) >> mesa.A6XX_SP_CS_CONFIG_NUAV__SHIFT
    return (self.image_descriptors(mesa.SB6_CS_TEX, mesa.ST_CONSTANTS, texture_count),
            self.image_descriptors(mesa.SB6_CS_SHADER, mesa.ST6_UAV, uav_count),
            self.sampler_descriptors(sampler_count))

  def local_id_register(self):
    value = self.regs[mesa.REG_A6XX_SP_CS_CONST_CONFIG_0]
    encoded = (value & mesa.A6XX_SP_CS_CONST_CONFIG_0_LOCALIDREGID__MASK) >> mesa.A6XX_SP_CS_CONST_CONFIG_0_LOCALIDREGID__SHIFT
    if encoded != 0xfc and encoded % 4: raise ValueError(f'unaligned local ID register {encoded:#x}')
    return encoded if encoded == 0xfc else encoded // 4

  def workgroup_id_register(self):
    value = self.regs[mesa.REG_A6XX_SP_CS_CONST_CONFIG_0]
    encoded = (value & mesa.A6XX_SP_CS_CONST_CONFIG_0_WGIDCONSTID__MASK) >> mesa.A6XX_SP_CS_CONST_CONFIG_0_WGIDCONSTID__SHIFT
    if encoded != 0xfc and encoded % 4: raise ValueError(f'unaligned workgroup ID register {encoded:#x}')
    return encoded if encoded == 0xfc else encoded // 4

  def merged_regs(self):
    return bool(self.regs.get(mesa.REG_A6XX_SP_CS_CNTL_0, 0) & mesa.A6XX_SP_CS_CNTL_0_MERGEDREGS)

  def constant_demotion_enabled(self):
    return bool(self.regs.get(mesa.REG_A6XX_SP_MODE_CNTL, 0) & mesa.A6XX_SP_MODE_CNTL_CONSTANT_DEMOTION_ENABLE)

  def local_memory_size(self):
    value = self.regs.get(mesa.REG_A6XX_SP_CS_CNTL_1, 0)
    encoded = (value & mesa.A6XX_SP_CS_CNTL_1_SHARED_SIZE__MASK) >> mesa.A6XX_SP_CS_CNTL_1_SHARED_SIZE__SHIFT
    return 32 * 1024 if encoded == 0 else (encoded + 1) * 1024

  def private_memory_size(self):
    value = self.regs.get(mesa.REG_A6XX_SP_CS_PVT_MEM_PARAM, 0)
    encoded = (value & mesa.A6XX_SP_CS_PVT_MEM_PARAM_MEMSIZEPERITEM__MASK) >> \
      mesa.A6XX_SP_CS_PVT_MEM_PARAM_MEMSIZEPERITEM__SHIFT
    return encoded * 512

  def execute(self, words, cursor=0):
    packets = decode_pm4(words)
    if cursor < 0 or cursor > len(packets): raise ValueError(f'invalid PM4 cursor {cursor}')
    for packet_index in range(cursor, len(packets)):
      packet_type, key, payload = packets[packet_index]
      if packet_type == 4:
        self.regs.update((key + index, value) for index, value in enumerate(payload))
      elif packet_type == 7 and key == mesa.CP_LOAD_STATE6_FRAG:
        if len(payload) != 3: raise ValueError('invalid CP_LOAD_STATE6_FRAG payload')
        control = payload[0]
        state_type = (control & mesa.CP_LOAD_STATE6_0_STATE_TYPE__MASK) >> mesa.CP_LOAD_STATE6_0_STATE_TYPE__SHIFT
        state_src = (control & mesa.CP_LOAD_STATE6_0_STATE_SRC__MASK) >> mesa.CP_LOAD_STATE6_0_STATE_SRC__SHIFT
        state_block = (control & mesa.CP_LOAD_STATE6_0_STATE_BLOCK__MASK) >> mesa.CP_LOAD_STATE6_0_STATE_BLOCK__SHIFT
        allowed = mesa.CP_LOAD_STATE6_0_DST_OFF__MASK | mesa.CP_LOAD_STATE6_0_STATE_TYPE__MASK | \
          mesa.CP_LOAD_STATE6_0_STATE_SRC__MASK | mesa.CP_LOAD_STATE6_0_STATE_BLOCK__MASK | mesa.CP_LOAD_STATE6_0_NUM_UNIT__MASK
        if control & ~allowed or control & mesa.CP_LOAD_STATE6_0_DST_OFF__MASK:
          raise NotImplementedError('unsupported CP_LOAD_STATE6_FRAG control word')
        if state_src != mesa.SS6_INDIRECT: raise NotImplementedError(f'unsupported state source {state_src}')
        supported_states = {
          (mesa.SB6_CS_SHADER, mesa.ST_SHADER), (mesa.SB6_CS_SHADER, mesa.ST_CONSTANTS), (mesa.SB6_CS_SHADER, mesa.ST6_UAV),
          (mesa.SB6_CS_TEX, mesa.ST_SHADER), (mesa.SB6_CS_TEX, mesa.ST_CONSTANTS)}
        if (state_block, state_type) not in supported_states:
          raise NotImplementedError(f'unsupported compute state block/type {state_block}/{state_type}')
        units = (control & mesa.CP_LOAD_STATE6_0_NUM_UNIT__MASK) >> mesa.CP_LOAD_STATE6_0_NUM_UNIT__SHIFT
        if units == 0: raise ValueError('empty CP_LOAD_STATE6_FRAG state')
        if payload[1] & ~mesa.CP_LOAD_STATE6_1_EXT_SRC_ADDR__MASK:
          raise ValueError('unaligned CP_LOAD_STATE6_FRAG address')
        address = payload[1] | payload[2] << 32
        if address == 0: raise ValueError('null CP_LOAD_STATE6_FRAG address')
        state_key = (state_block, state_type)
        unit_size = 128 if state_key == (mesa.SB6_CS_SHADER, mesa.ST_SHADER) else \
          64 if state_key in ((mesa.SB6_CS_SHADER, mesa.ST6_UAV), (mesa.SB6_CS_TEX, mesa.ST_CONSTANTS)) else 16
        size = units * unit_size
        if self.check_range is not None: self.check_range(address, size)
        self.state[state_key] = address
        self.state_units[state_key] = units
        self.state_data[state_key] = ctypes.string_at(address, size)
      elif packet_type == 7 and key == mesa.CP_WAIT_REG_MEM:
        if len(payload) != 6: raise ValueError('invalid CP_WAIT_REG_MEM payload')
        control = payload[0]
        function = (control & mesa.CP_WAIT_REG_MEM_0_FUNCTION__MASK) >> mesa.CP_WAIT_REG_MEM_0_FUNCTION__SHIFT
        poll = (control & mesa.CP_WAIT_REG_MEM_0_POLL__MASK) >> mesa.CP_WAIT_REG_MEM_0_POLL__SHIFT
        expected = mesa.WRITE_GE << mesa.CP_WAIT_REG_MEM_0_FUNCTION__SHIFT | mesa.POLL_MEMORY << mesa.CP_WAIT_REG_MEM_0_POLL__SHIFT
        if control != expected or function != mesa.WRITE_GE or poll != mesa.POLL_MEMORY:
          raise NotImplementedError('unsupported CP_WAIT_REG_MEM mode')
        address = payload[1] | payload[2] << 32
        mask, reference = payload[4], payload[3]
        if self.check_range is not None: self.check_range(address, 4)
        current = ctypes.c_uint32.from_address(address).value
        # Delay changes polling cadence only. It does not change the functional result.
        if (current & mask) < reference: return packet_index
      elif packet_type == 7 and key == mesa.CP_EVENT_WRITE:
        if len(payload) not in (1, 4): raise ValueError('invalid CP_EVENT_WRITE payload')
        event = payload[0] & mesa.CP_EVENT_WRITE_0_EVENT__MASK
        if payload[0] != event: raise NotImplementedError('unsupported CP_EVENT_WRITE control word')
        if len(payload) == 4 and event == mesa.CACHE_FLUSH_TS:
          address = payload[1] | payload[2] << 32
          if self.check_range is not None: self.check_range(address, 4)
          ctypes.c_uint32.from_address(address).value = payload[3]
        elif len(payload) == 1 and event == mesa.CACHE_INVALIDATE:
          pass  # CPU and MockGPU use one coherent host mapping.
        else:
          raise NotImplementedError(f'unsupported CP_EVENT_WRITE event {event} with {len(payload)} words')
      elif packet_type == 7 and key == mesa.CP_REG_TO_MEM:
        if len(payload) != 3: raise ValueError('invalid CP_REG_TO_MEM payload')
        control = payload[0]
        reg = (control & mesa.CP_REG_TO_MEM_0_REG__MASK) >> mesa.CP_REG_TO_MEM_0_REG__SHIFT
        count = (control & mesa.CP_REG_TO_MEM_0_CNT__MASK) >> mesa.CP_REG_TO_MEM_0_CNT__SHIFT
        expected = mesa.REG_A6XX_CP_ALWAYS_ON_COUNTER | 2 << mesa.CP_REG_TO_MEM_0_CNT__SHIFT | mesa.CP_REG_TO_MEM_0_64B
        if control != expected or reg != mesa.REG_A6XX_CP_ALWAYS_ON_COUNTER or count != 2:
          raise NotImplementedError('unsupported CP_REG_TO_MEM mode')
        address = payload[1] | payload[2] << 32
        if self.check_range is not None: self.check_range(address, 8)
        ctypes.c_uint64.from_address(address).value = time.perf_counter_ns() * 19_200_000 // 1_000_000_000
      elif packet_type == 7 and key == mesa.CP_SET_MARKER:
        if len(payload) != 1: raise ValueError('invalid CP_SET_MARKER payload')
        if payload[0] & ~mesa.A6XX_CP_SET_MARKER_0_MODE__MASK:
          raise NotImplementedError('unsupported CP_SET_MARKER control word')
        mode = (payload[0] & mesa.A6XX_CP_SET_MARKER_0_MODE__MASK) >> mesa.A6XX_CP_SET_MARKER_0_MODE__SHIFT
        if mode != mesa.RM6_COMPUTE: raise NotImplementedError(f'unsupported CP_SET_MARKER mode {mode}')
      elif packet_type == 7 and key == mesa.CP_EXEC_CS:
        if len(payload) != 4: raise ValueError('invalid CP_EXEC_CS payload')
        if payload[0] != 0: raise NotImplementedError('unsupported CP_EXEC_CS control word')
        grid = (payload[1] & mesa.CP_EXEC_CS_1_NGROUPS_X__MASK,
          payload[2] & mesa.CP_EXEC_CS_2_NGROUPS_Y__MASK,
          payload[3] & mesa.CP_EXEC_CS_3_NGROUPS_Z__MASK)
        if self.executor is None: raise RuntimeError('IR3 executor is not connected')
        self.executor(self.shader_image(), grid, self.local_size())
      elif packet_type == 7 and key in (mesa.CP_WAIT_FOR_IDLE, mesa.CP_WAIT_MEM_WRITES):
        if payload: raise ValueError(f'invalid PM4 wait payload for opcode {key:#x}')
        # Packet execution is synchronous, so all earlier mock operations are complete here.
      else:
        raise NotImplementedError(f'unsupported PM4 opcode {key:#x}')
    return None

import contextlib, ctypes
import numpy as np
import pytest

from test.mockgpu.qcom.emu import BatchLayout, BatchState, Dispatch, IR3Program, PrivateMemory, RegisterLayout, Shader, WaveState, WorkgroupBatch
from test.mockgpu.qcom.instructions import execute_instruction
from test.mockgpu.qcom.ir3 import IR3Instruction as Instruction, IR3Register as Register, IR3Source as Source, MemoryOperands

def move(dst, value): return Instruction(1, 'mov.u32u32', (dst,), (Source(value),))
def alu(name, dst, *values): return Instruction(2, name, (dst,), tuple(Source(value) for value in values))

@pytest.mark.parametrize('wave_size', [64, 128])
def test_batch_geometry_does_not_change_hardware_register_layout(wave_size):
  from dataclasses import FrozenInstanceError
  layout = RegisterLayout(wave_size, mergedregs=True)
  dispatch = Dispatch(Shader(b'', layout, local_id_register=0, workgroup_id_register=1, local_memory_size=96), (3, 1, 1), (8, 12, 1))
  geometry = BatchLayout(dispatch.local_size, 3, 96)
  batch = WorkgroupBatch.create(dispatch, geometry)
  assert batch.state.layout is layout and batch.state.wave_size == wave_size
  assert batch.state.batch is geometry and batch.state.lane_capacity == 288
  assert batch.local_memory.nbytes == 288
  assert not isinstance(batch.state, WaveState)
  assert not hasattr(batch.state, 'local_group_size') and not hasattr(batch.state, 'local_memory_stride')
  with pytest.raises(FrozenInstanceError): geometry.group_capacity = 7
  with pytest.raises(ValueError, match='invalid fiber count'): WaveState(wave_size + 1, layout)

@pytest.mark.parametrize('merged', [False, True])
def test_batch_reuse_keeps_capacity_but_resets_live_groups_and_identifiers(merged):
  dispatch = Dispatch(Shader(b'', RegisterLayout(64, mergedregs=merged), local_id_register=0, workgroup_id_register=1,
                             local_memory_size=32), (3, 1, 1), (8, 12, 1))
  batch = WorkgroupBatch.create(dispatch, BatchLayout(dispatch.local_size, 3, 32))
  state, local_memory = batch.state, batch.local_memory
  registers = state.lane_register(Register('r', 0, 0))
  end = IR3Program((Instruction(0, 'end', (), ()),))
  for groups in (((0, 0, 0), (1, 0, 0), (2, 0, 0)), ((3, 4, 5),), ((6, 0, 0), (7, 0, 0), (8, 0, 0))):
    state.pc, state.active_bits, state.predicate_bits = 17, 0, 0
    state.parked[7] = 1
    state.automatic_joins[7] = 1
    ctypes.memset(local_memory._buf, 0xa5, local_memory.nbytes)
    batch.execute_batch(groups, end)
    assert batch.state is state and batch.local_memory is local_memory
    assert state.lane_register(Register('r', 0, 0)) is registers and len(registers) == 288
    assert state.lane_capacity == 288 and state.fiber_count == len(groups) * 96 and state.wave_size == 64
    assert state.done and not state.parked and not state.automatic_joins
    assert ctypes.string_at(local_memory._buf, local_memory.nbytes) == bytes(local_memory.nbytes)
    for lane in range(state.fiber_count):
      assert tuple(state.read_register(Register('r', 0, component), lane) for component in range(3)) == (lane % 8, lane // 8 % 12, 0)
      assert tuple(state.read_register(Register('r', 1, component), lane) for component in range(3)) == groups[lane // 96]

@pytest.mark.parametrize('wave_size', [64, 128])
@pytest.mark.parametrize('per_wave', [False, True])
def test_batch_private_offsets_preserve_partial_hardware_waves(wave_size, per_wave):
  group_size, capacity = wave_size + 1, 3
  private = PrivateMemory(0, 16, 16 * 128 * 16, per_wave)
  state = BatchState(BatchLayout((group_size, 1, 1), capacity, 1), RegisterLayout(wave_size), private_memory=private)
  expected = [private.lane_offset((lane % group_size) % wave_size, lane // group_size * 2 + (lane % group_size) // wave_size)
              for lane in range(group_size * capacity)]
  assert state.private_offsets.tolist() == expected
  offsets = state.private_offsets
  state.reset_batch(1)
  assert state.private_offsets is offsets and state.fiber_count == group_size

@pytest.mark.parametrize('count', [0, 4])
def test_batch_rejects_invalid_live_group_count_without_changing_state(count):
  state = BatchState(BatchLayout((4, 1, 1), 3, 1), RegisterLayout(64))
  with pytest.raises(ValueError, match='batch capacity'): state.reset_batch(count)
  assert state.fiber_count == 12 and state.active_bits == (1 << 12) - 1

@pytest.mark.parametrize('group_size', [1, 63, 64, 65, 96, 128, 129])
@pytest.mark.parametrize('wave_size', [64, 128])
def test_independent_wave_masks_match_scalar_reference(group_size, wave_size):
  count = group_size * 3
  wave = BatchState(BatchLayout((group_size, 1, 1), 3, 1), RegisterLayout(wave_size))
  rng = np.random.default_rng(42)
  for _ in range(20):
    waiting = int.from_bytes(rng.bytes((count + 7) // 8), 'little') & ((1 << count) - 1)
    running, expected = 0, 0
    for group in range(0, count, group_size):
      for first in range(0, group_size, wave_size):
        if rng.integers(2): running |= 1 << (group + first + int(rng.integers(min(wave_size, group_size - first))))
    for group in range(0, count, group_size):
      for first in range(0, group_size, wave_size):
        mask = ((1 << min(wave_size, group_size - first)) - 1) << (group + first)
        if not running & mask: expected |= waiting & mask
    assert wave.independent_bits(waiting, running) == expected

def test_enabled_fibers_does_not_roundtrip_through_boolean_list(monkeypatch):
  wave = BatchState(BatchLayout((96, 1, 1), 170, 1), RegisterLayout(64))
  def forbidden(): raise AssertionError('enabled_fibers must not build a Python boolean list')
  monkeypatch.setattr(wave, 'enabled_mask', forbidden)
  for bits in (0, 1, 0x123456789, (1 << wave.fiber_count) - 1):
    wave.active_bits = bits
    assert wave.enabled_fibers() == [i for i in range(wave.fiber_count) if (bits >> i) & 1]
    assert wave.enabled_fibers() is wave._enabled_fibers

class PinnedMemory:
  def __init__(self, memory):
    self.base, self.size = ctypes.addressof(memory), ctypes.sizeof(memory)
    self.pinned = False

  def __call__(self, address, size):
    assert self.pinned
    if not self.base <= address or address + size > self.base + self.size: raise ValueError('not owned')

  @contextlib.contextmanager
  def pin(self):
    self.pinned = True
    try: yield ((self.base, self.base + self.size),)
    finally: self.pinned = False

@pytest.mark.parametrize('size', [1, 65, 129])
@pytest.mark.parametrize('wave_size', [64, 128])
@pytest.mark.parametrize('merged', [False, True])
def test_batches_match_sequential_groups_with_loops_local_memory_and_barriers(monkeypatch, size, wave_size, merged):
  local, group, group_y, group_z = Register('r', 0, 0), Register('r', 1, 0), Register('r', 1, 1), Register('r', 1, 2)
  group_index, index, value, counter, offset, pointer = (Register('r', n, 0) for n in range(2, 8))
  predicate = Register('p', 0, 0)
  body = [alu('mull.u', group_index, group_z, 6), alu('mull.u', value, group_y, 3),
          alu('add.u', group_index, group_index, value), alu('add.u', group_index, group_index, group),
          alu('mull.u', index, group_index, size), alu('add.u', index, index, local), move(value, index),
          alu('and.b', counter, group_index, 3), alu('add.u', counter, counter, 1)]
  loop = len(body)
  body += [alu('add.u', value, value, 1), alu('sub.u', counter, counter, 1),
           Instruction(2, 'cmps.u', (predicate,), (Source(counter), Source(0)), condition='gt')]
  body += [Instruction(0, 'br', (), (Source(predicate), Source(loop - len(body))))]
  body += [alu('shl.b', offset, local, 2),
           Instruction(6, 'stl.u32', (), (), memory=MemoryOperands(offset, value, 0, 1, 4)), Instruction(7, 'bar.g', (), ()),
           alu('sub.u', offset, size - 1, local), alu('shl.b', offset, offset, 2),
           Instruction(6, 'ldl.u32', (value,), (), memory=MemoryOperands(offset, None, 0, 1, 4)),
           move(pointer, Register('c', 0, 0)), move(Register('r', pointer.number, 1), Register('c', 0, 1)),
           alu('shl.b', offset, index, 2), alu('add.u', pointer, pointer, offset),
           Instruction(6, 'stg.u32', (), (), memory=MemoryOperands(pointer, value, 0, 1, 4)), Instruction(0, 'end', (), ())]
  results = []
  for budget in (1, 1024):
    monkeypatch.setattr('test.mockgpu.qcom.emu._EXECUTION_BATCH_LANES', budget)
    output = (ctypes.c_uint32 * (12 * size))()
    memory = PinnedMemory(output)
    assert (memory.base & 0xffffffff) + memory.size < 1 << 32
    dispatch = Dispatch(Shader(b'', RegisterLayout(wave_size, merged), (memory.base & 0xffffffff, memory.base >> 32),
                               local_id_register=0, workgroup_id_register=1, local_memory_size=size * 4), (3, 2, 2), (size, 1, 1))
    dispatch.__dict__['program'] = IR3Program(body)
    dispatch.execute(memory)
    assert not memory.pinned
    results.append(tuple(output))
  expected = tuple(group * size + size - 1 - local + (group & 3) + 1 for group in range(12) for local in range(size))
  assert results[0] == results[1] == expected

@pytest.mark.parametrize('offsets', [(0, 4, 8), (8, 0, 4), (0, 0, 0), (0, 1, 2)])
def test_bulk_stores_preserve_last_lane_bytes(offsets):
  output = (ctypes.c_uint8 * 16)()
  memory = PinnedMemory(output)
  wave = WaveState(3, RegisterLayout(64))
  wave.memory_ranges = ((memory.base, memory.base + memory.size),)
  address, value = Register('r', 0, 0), Register('r', 1, 0)
  expected = bytearray(16)
  for lane, offset in enumerate(offsets):
    pointer, bits = memory.base + offset, 0x12345678 + lane * 0x10101010
    wave.write_register(address, lane, pointer & 0xffffffff)
    wave.write_register(Register('r', 0, 1), lane, pointer >> 32)
    wave.write_register(value, lane, bits)
    expected[offset:offset+4] = bits.to_bytes(4, 'little')
  execute_instruction(wave, Instruction(6, 'stg.u32', (), (), memory=MemoryOperands(address, value, 0, 1, 4)))
  assert bytes(output) == expected

def test_bulk_global_access_cannot_cross_a_pinned_mapping():
  output = (ctypes.c_uint8 * 16)(*range(16))
  memory = PinnedMemory(output)
  wave = WaveState(2, RegisterLayout(64), check_range=memory)
  address, value = Register('r', 0, 0), Register('r', 1, 0)
  with memory.pin() as ranges:
    wave.memory_ranges = ranges
    for lane, offset in enumerate((0, 14)):
      wave.write_register(address, lane, (memory.base + offset) & 0xffffffff)
      wave.write_register(Register('r', 0, 1), lane, (memory.base + offset) >> 32)
      wave.write_register(value, lane, 0xffffffff)
    with pytest.raises(ValueError, match='invalid global memory access'):
      execute_instruction(wave, Instruction(6, 'stg.u32', (), (), memory=MemoryOperands(address, value, 0, 1, 4)))
  assert bytes(output) == bytes(range(16))

def test_batched_predicate_mask_covers_all_lanes():
  wave = WaveState(4096, RegisterLayout(4096))
  predicate = Register('p', 0, 0)
  values = np.arange(wave.fiber_count) % 3 == 0
  wave.write_lanes(predicate, list(range(wave.fiber_count)), values)
  expected = sum(1 << lane for lane in range(wave.fiber_count) if lane % 3 == 0)
  assert wave.predicate_mask(predicate) == expected
  assert wave.predicate_mask(predicate, negate=True) == ((1 << wave.fiber_count) - 1) ^ expected

def test_independent_groups_can_finish_at_different_instructions():
  wave = BatchState(BatchLayout((2, 1, 1), 2, 1), RegisterLayout(64))
  predicate, value = Register('p', 0, 0), Register('r', 0, 0)
  for lane in range(4): wave.write_register(predicate, lane, lane >= 2)
  IR3Program((Instruction(0, 'br', (), (Source(predicate), Source(2))), Instruction(0, 'end', (), ()),
              Instruction(7, 'bar.g', (), ()), move(value, 7), Instruction(0, 'end', (), ()))).execute(wave)
  assert wave.done and wave.finished_bits == 0b1111
  assert [wave.read_register(value, lane) for lane in (2, 3)] == [7, 7]

def test_finished_hardware_wave_cannot_skip_its_workgroup_barrier():
  wave = BatchState(BatchLayout((4, 1, 1), 1, 1), RegisterLayout(2))
  predicate = Register('p', 0, 0)
  for lane in range(4): wave.write_register(predicate, lane, lane >= 2)
  with pytest.raises(NotImplementedError, match='divergent workgroup barrier'):
    IR3Program((Instruction(0, 'br', (), (Source(predicate), Source(2))), Instruction(0, 'end', (), ()),
                Instruction(7, 'bar.g', (), ()), Instruction(0, 'end', (), ()))).execute(wave)

@pytest.mark.parametrize('per_wave', [False, True])
def test_partial_private_backing_keeps_single_group_allocation(per_wave):
  memory = (ctypes.c_uint8 * 16)(*([0xcc] * 16))
  owner = PinnedMemory(memory)
  group, offset = Register('r', 0, 0), Register('r', 1, 0)
  dispatch = Dispatch(Shader(b'', RegisterLayout(64), workgroup_id_register=0,
                             private_memory=PrivateMemory(owner.base, 16, 16, per_wave)), (2, 1, 1), (1, 1, 1))
  dispatch.__dict__['program'] = IR3Program((move(offset, 0),
    Instruction(6, 'stp.u32', (), (), memory=MemoryOperands(offset, group, 0, 1, 4)), Instruction(0, 'end', (), ())))
  dispatch.execute(owner)
  assert bytes(memory) == (1).to_bytes(4, 'little') + b'\xcc' * 12

@pytest.mark.parametrize('invalid', [Register('r', 0.0, 0), Register('r', 0, 0.0)])
def test_register_binding_cache_does_not_accept_float_indices(invalid):
  wave = WaveState(1, RegisterLayout(64))
  execute_instruction(wave, move(Register('r', 0, 0), 7))
  with pytest.raises(ValueError, match='invalid .*register'):
    execute_instruction(wave, move(invalid, 8))
  assert wave.read_register(Register('r', 0, 0), 0) == 7

@pytest.mark.parametrize('name, operation', [('add.f', np.add), ('mul.f', np.multiply)])
@pytest.mark.parametrize('shift', [997, 32768])
@pytest.mark.parametrize('destination_half', [False, True])
def test_half_arithmetic_matches_numpy_across_all_source_bit_patterns(name, operation, shift, destination_half):
  bits = np.arange(1 << 16, dtype=np.uint16)
  other = np.roll(bits, shift)
  with np.errstate(all='ignore'):
    expected = operation(bits.view(np.float16), other.view(np.float16))
    if not destination_half: expected = expected.astype(np.float32)
  wave = BatchState(BatchLayout((64, 1, 1), 4, 1), RegisterLayout(64, mergedregs=True))
  left, right, destination = Register('hr', 0, 0), Register('hr', 1, 0), Register('hr' if destination_half else 'r', 3, 0)
  instruction = alu(name, destination, left, right)
  lanes = wave.enabled_fibers()
  dtype, bit_dtype = (np.float16, np.uint16) if destination_half else (np.float32, np.uint32)
  for start in range(0, len(bits), wave.fiber_count):
    wave.write_lanes(left, lanes, bits[start:start+wave.fiber_count])
    wave.write_lanes(right, lanes, other[start:start+wave.fiber_count])
    execute_instruction(wave, instruction)
    actual = wave.read_lanes(destination, lanes).view(dtype)
    reference = expected[start:start+wave.fiber_count]
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(reference))
    finite_or_infinite = ~np.isnan(reference)
    np.testing.assert_array_equal(actual.view(bit_dtype)[finite_or_infinite], reference.view(bit_dtype)[finite_or_infinite])

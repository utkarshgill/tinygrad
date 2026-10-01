from test.qcom.test_emu import make_batch
from tinygrad.runtime.autogen import mesa
import ctypes
import numpy as np
from array import array
import pytest

from test.mockgpu.qcom.emu import (Dispatch, IR3Program, PrivateMemory, RegisterLayout, Shader, WorkgroupBatch)
from test.mockgpu.qcom.instructions import CPU_BUFFERS, CPUParameters
from test.qcom.test_emu import execute_instruction
from test.mockgpu.qcom.ir3 import IR3Instruction as Instruction, IR3Register as Register, IR3Source as Source

def move(dst, value):
  bitset = 'mov-immed' if isinstance(value, int) else 'mov-const' if value.kind in ('c', 'hc') else 'mov-gpr'
  return Instruction(bitset, (dst,), (Source(value),), fields={'SRC_TYPE': mesa.TYPE_U32, 'DST_TYPE': mesa.TYPE_U32})
def alu(name, dst, *values): return Instruction(name, (dst,), tuple((Source(value) for value in values)))

@pytest.mark.parametrize('group_size, capacity', [(0, 1), (-1, 1), (1, 0), (1, -1)])
def test_batch_rejects_invalid_dimensions_before_allocating(group_size, capacity, monkeypatch):
  def unexpected_allocation(*args): raise AssertionError('allocated an invalid batch')
  monkeypatch.setattr('test.mockgpu.qcom.emu.Buffer', unexpected_allocation)
  with pytest.raises(ValueError, match='invalid workgroup batch dimensions'):
    make_batch(group_size, RegisterLayout(64), group_capacity=capacity)

@pytest.mark.parametrize('wave_size', [64, 128])
@pytest.mark.parametrize('merged', [False, True])
def test_batch_geometry_does_not_change_hardware_register_layout(wave_size, merged):
  layout = RegisterLayout(wave_size, mergedregs=merged)
  dispatch = Dispatch(Shader(b'', layout, local_id_register=0, workgroup_id_register=1, local_memory_size=96), (3, 1, 1), (8, 12, 1))
  batch = WorkgroupBatch(dispatch, 3)
  assert batch.layout is layout and batch.wave_size == wave_size
  assert batch.group_size == 96 and batch.group_capacity == 3 and batch.lane_capacity == 288
  assert batch.local_memory_stride == 96
  assert batch.local_memory.nbytes == 288
  expected = set(CPU_BUFFERS) - {'operands'}
  if merged: expected.remove('hr')
  assert set(batch._native_args) == expected
  for name, buffer in (batch.buffers | batch._scratch_buffers).items():
    assert CPU_BUFFERS[name].dtype == buffer.dtype
    assert batch._native_args[name].value == buffer._buf
  for name, view in batch._views.items():
    assert view.format == batch.buffers[name].dtype.fmt and view.nbytes == batch.buffers[name].nbytes
    assert view.readonly == (name == 'c')
  assert batch._native_args['parameters'].value == ctypes.addressof(batch._parameters)
  assert ctypes.sizeof(batch._parameters) == CPU_BUFFERS['parameters'].numel() * ctypes.sizeof(ctypes.c_uint32)
  assert batch._native_args['vmem'].value is None
  assert not hasattr(batch, 'pc')
  assert not hasattr(batch, 'active_bits') and not hasattr(batch, 'predicate_bits')
  partial = make_batch(wave_size + 1, layout)
  assert [wave.fiber_count for wave in partial.waves] == [wave_size, 1]

@pytest.mark.parametrize('merged', [False, True])
def test_batch_reuse_keeps_capacity_but_resets_live_groups_and_identifiers(merged):
  dispatch = Dispatch(Shader(b'', RegisterLayout(64, mergedregs=merged), local_id_register=0, workgroup_id_register=1,
                             local_memory_size=32), (3, 1, 1), (8, 12, 1))
  batch = WorkgroupBatch(dispatch, 3)
  local_memory = batch.local_memory
  registers = batch.register_view(Register('r', 0, 0))
  native_addresses = {name: pointer.value for name, pointer in batch._native_args.items()}
  end = IR3Program((Instruction('end', (), ()),))
  for groups in (((0, 0, 0), (1, 0, 0), (2, 0, 0)), ((3, 4, 5),), ((6, 0, 0), (7, 0, 0), (8, 0, 0))):
    for wave in batch.waves:
      wave.pc, wave.active_bits, wave.predicate_bits = 17, 0, 0
      wave.parked[7] = 1
    ctypes.memset(local_memory._buf, 0xa5, local_memory.nbytes)
    batch.initialize(groups)
    parameters = CPUParameters.from_address(batch._native_args['parameters'].value)
    assert parameters.fiber_count == batch.fiber_count == len(groups) * 96
    assert (parameters.lane_capacity, parameters.group_size, parameters.wave_capacity) == (288, 96, 6)
    assert {name: pointer.value for name, pointer in batch._native_args.items()} == native_addresses
    end.execute(batch)
    assert batch.local_memory is local_memory
    assert batch.register_view(Register('r', 0, 0)) is registers and len(registers) == 288
    assert batch.lane_capacity == 288 and batch.fiber_count == len(groups) * 96 and batch.wave_size == 64
    assert [[(wave.first, wave.fiber_count) for wave in group] for group in batch.workgroups] == [
      [(first, 64), (first + 64, 32)] for first in range(0, batch.fiber_count, 96)]
    assert all(wave.done and not wave.parked for wave in batch.waves)
    assert ctypes.string_at(local_memory._buf, local_memory.nbytes) == bytes(local_memory.nbytes)
    for lane in range(batch.fiber_count):
      assert tuple(batch.read_register(Register('r', 0, component), lane) for component in range(3)) == (lane % 8, lane // 8 % 12, 0)
      assert tuple(batch.read_register(Register('r', 1, component), lane) for component in range(3)) == groups[lane // 96]

@pytest.mark.parametrize('wave_size', [64, 128])
@pytest.mark.parametrize('per_wave', [False, True])
def test_batch_private_offsets_preserve_partial_hardware_waves(wave_size, per_wave):
  group_size, capacity = wave_size + 1, 3
  private = PrivateMemory(0, 16, 16 * 128 * 16, per_wave)
  state = make_batch(group_size, RegisterLayout(wave_size), private_memory=private, group_capacity=capacity, local_memory_size=1)
  expected = [private.lane_offset((lane % group_size) % wave_size, lane // group_size * 2 + (lane % group_size) // wave_size)
              for lane in range(group_size * capacity)]
  assert state.private_offsets.tolist() == expected
  offsets = state.private_offsets
  state.reset_batch(1)
  assert state.private_offsets is offsets and state.fiber_count == group_size

@pytest.mark.parametrize('count', [0, 4])
def test_batch_rejects_invalid_live_group_count_without_changing_state(count):
  state = make_batch(4, RegisterLayout(64), group_capacity=3, local_memory_size=1)
  with pytest.raises(ValueError, match='batch capacity'): state.reset_batch(count)
  assert state._parameters.fiber_count == state.fiber_count == 12 and state.enabled_bits == (1 << 12) - 1

@pytest.mark.parametrize('group_size', [1, 63, 64, 65, 96, 128, 129])
@pytest.mark.parametrize('wave_size', [64, 128])
def test_batch_has_independent_control_state_for_each_hardware_wave(group_size, wave_size):
  count = group_size * 3
  wave = make_batch(group_size, RegisterLayout(wave_size), group_capacity=3, local_memory_size=1)
  assert [[(control.first, control.fiber_count) for control in group] for group in wave.workgroups] == [
    [(group + first, min(wave_size, group_size - first)) for first in range(0, group_size, wave_size)]
    for group in range(0, count, group_size)]
  assert wave.waves == tuple(control for group in wave.workgroups for control in group)
  wave.waves[0].pc = 17
  wave.waves[0].parked[9] = 1
  assert all(control.pc == 0 and not control.parked for control in wave.waves[1:])

def test_active_lanes_reuses_immutable_indices():
  wave = make_batch(96, RegisterLayout(64), group_capacity=170, local_memory_size=1)
  for bits in (0, 1, 0x123456789, (1 << wave.fiber_count) - 1):
    wave.enabled_bits = bits
    fibers = wave.active_lanes()
    np.testing.assert_array_equal(fibers, [i for i in range(wave.fiber_count) if (bits >> i) & 1])
    assert wave.active_lanes() is fibers

def test_lane_selection_survives_later_selection_and_batch_size_changes():
  wave = make_batch(4, RegisterLayout(64), group_capacity=2, local_memory_size=1)
  register = Register('r', 0, 0)
  wave.write_fibers(register, array('I', range(8)))
  wave.enabled_bits = 0b1111
  fibers = wave.active_lanes()
  wave.reset_batch(1)
  short_fibers = wave.active_lanes()
  np.testing.assert_array_equal(fibers, short_fibers)
  wave.enabled_bits = 0b1010
  wave.active_lanes()
  np.testing.assert_array_equal(wave.read_lanes(register, fibers), [0, 1, 2, 3])
  with pytest.raises(TypeError): fibers[0] = 7

class CheckedMemory:
  def __init__(self, memory):
    self.base, self.size = ctypes.addressof(memory), ctypes.sizeof(memory)

  def __call__(self, address, size):
    if not self.base <= address or address + size > self.base + self.size: raise ValueError('not owned')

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
           Instruction('cmps.u', (predicate,), (Source(counter), Source(0)), fields={'COND': 2})]
  body += [Instruction('br', (), (Source(predicate), Source(loop - len(body))))]
  body += [alu('shl.b', offset, local, 2),
           Instruction('stl', (), (Source(offset), Source(value)), fields={'TYPE': mesa.TYPE_U32, 'OFF': 0, 'SIZE': 1}), Instruction('bar', (),
             (), fields={'G': True}),
           alu('sub.u', offset, size - 1, local), alu('shl.b', offset, offset, 2),
           Instruction('ldl', (value,), (Source(offset),), fields={'TYPE': mesa.TYPE_U32, 'OFF': 0, 'SIZE': 1}),
           move(pointer, Register('c', 0, 0)), move(Register('r', pointer.number, 1), Register('c', 0, 1)),
           alu('shl.b', offset, index, 2), alu('add.u', pointer, pointer, offset),
           Instruction('stg', (), (Source(pointer), Source(value)), fields={'TYPE': mesa.TYPE_U32, 'OFF': 0, 'SIZE': 1}), Instruction('end', (), ())]
  results = []
  for budget in (1, 1024):
    monkeypatch.setattr('test.mockgpu.qcom.emu._EXECUTION_BATCH_LANES', budget)
    output = (ctypes.c_uint32 * (12 * size))()
    memory = CheckedMemory(output)
    assert (memory.base & 0xffffffff) + memory.size < 1 << 32
    dispatch = Dispatch(Shader(b'', RegisterLayout(wave_size, merged), (memory.base & 0xffffffff, memory.base >> 32),
                               local_id_register=0, workgroup_id_register=1, local_memory_size=size * 4), (3, 2, 2), (size, 1, 1))
    dispatch.__dict__['program'] = IR3Program(body)
    dispatch.execute(memory)
    results.append(tuple(output))
  expected = tuple(group * size + size - 1 - local + (group & 3) + 1 for group in range(12) for local in range(size))
  assert results[0] == results[1] == expected

@pytest.mark.parametrize('offsets', [(0, 4, 8), (8, 0, 4), (0, 0, 0), (0, 1, 2)])
def test_bulk_stores_preserve_last_lane_bytes(offsets):
  output = (ctypes.c_uint8 * 16)()
  memory = CheckedMemory(output)
  wave = make_batch(3, RegisterLayout(64), check_range=memory)
  address, value = Register('r', 0, 0), Register('r', 1, 0)
  expected = bytearray(16)
  for lane, offset in enumerate(offsets):
    pointer, bits = memory.base + offset, 0x12345678 + lane * 0x10101010
    wave.write_register(address, lane, pointer & 0xffffffff)
    wave.write_register(Register('r', 0, 1), lane, pointer >> 32)
    wave.write_register(value, lane, bits)
    expected[offset:offset+4] = bits.to_bytes(4, 'little')
  execute_instruction(wave, Instruction('stg', (), (Source(address), Source(value)), fields={'TYPE': mesa.TYPE_U32, 'OFF': 0, 'SIZE': 1}))
  assert bytes(output) == expected

def test_bulk_global_access_cannot_cross_a_mapping():
  output = (ctypes.c_uint8 * 16)(*range(16))
  memory = CheckedMemory(output)
  wave = make_batch(2, RegisterLayout(64), check_range=memory)
  address, value = Register('r', 0, 0), Register('r', 1, 0)
  for lane, offset in enumerate((0, 14)):
    wave.write_register(address, lane, (memory.base + offset) & 0xffffffff)
    wave.write_register(Register('r', 0, 1), lane, (memory.base + offset) >> 32)
    wave.write_register(value, lane, 0xffffffff)
  with pytest.raises(ValueError, match='invalid global memory access'):
    execute_instruction(wave, Instruction('stg', (), (Source(address), Source(value)), fields={'TYPE': mesa.TYPE_U32, 'OFF': 0, 'SIZE': 1}))
  assert bytes(output) == bytes(range(16))

@pytest.mark.parametrize('wave_size', [64, 128])
@pytest.mark.parametrize('group_size', [1, 7, 8, 65, 4097])
def test_batched_predicate_mask_covers_live_lanes_after_reuse(wave_size, group_size):
  state = make_batch(group_size, RegisterLayout(wave_size), group_capacity=3, local_memory_size=1)
  for phase, groups in enumerate((3, 1, 2, 3)):
    state.reset_batch(groups)
    state.enabled_bits = 0  # Predicate reads must include all live lanes, not only the executor's enabled lanes.
    for wave in state.waves: wave.active_bits = wave.predicate_bits = 0
    for component in range(4):
      predicate = Register('p', 0, component)
      values = array('I', ((lane + component + phase) % 3 for lane in range(state.lane_capacity)))
      state.register_view(predicate)[:] = values
      expected = sum(1 << lane for lane in range(state.fiber_count) if values[lane])
      assert state.predicate_mask(predicate) == expected
      assert state.predicate_mask(predicate, negate=True) == ((1 << state.fiber_count) - 1) ^ expected

def test_batch_enabled_lanes_combine_wave_masks_without_changing_them():
  state = make_batch(128, RegisterLayout(64), local_memory_size=1)
  first, second = state.waves
  first.active_bits, first.predicate_bits = 0b1011, 0b0101
  second.active_bits, second.predicate_bits = 0b1110, 0b0110
  destination = Register('r', 0, 0)
  state.write_fibers(destination, array('I', [99] * 128))
  program = IR3Program((alu('add.u', destination, 1, 2), Instruction('end', (), ())))
  program.execute(state)
  assert state.enabled_bits == 1 | (6 << 64)
  assert tuple(state.active_lanes()) == (0, 65, 66)
  assert [state.read_register(destination, lane) for lane in range(128)] == [3 if lane in (0, 65, 66) else 99 for lane in range(128)]
  assert (first.active_bits, first.predicate_bits, second.active_bits, second.predicate_bits) == (0b1011, 0b0101, 0b1110, 0b0110)

def test_independent_groups_can_finish_at_different_instructions():
  wave = make_batch(2, RegisterLayout(64), group_capacity=2, local_memory_size=1)
  predicate, value = Register('p', 0, 0), Register('r', 0, 0)
  for lane in range(4): wave.write_register(predicate, lane, lane >= 2)
  program = IR3Program((Instruction('br', (), (Source(predicate), Source(2))), Instruction('end', (), ()),
    Instruction('bar', (), (), fields={'G': True}), move(value, 7), Instruction('end', (), ())))
  program.execute(wave)
  assert all(control.done for control in wave.waves) and [control.pc for control in wave.waves] == [2, 5]
  assert [wave.read_register(value, lane) for lane in (2, 3)] == [7, 7]

def test_finished_hardware_wave_cannot_skip_its_workgroup_barrier():
  wave = make_batch(4, RegisterLayout(2), local_memory_size=1)
  predicate = Register('p', 0, 0)
  for lane in range(4): wave.write_register(predicate, lane, lane >= 2)
  program = IR3Program((Instruction('br', (), (Source(predicate), Source(2))), Instruction('end', (), ()), Instruction('bar', (), (),
    fields={'G': True}), Instruction('end', (), ())))
  with pytest.raises(NotImplementedError, match='divergent workgroup barrier'): program.execute(wave)

def test_workgroup_waves_must_reach_the_same_barrier_instruction():
  state = make_batch(4, RegisterLayout(2), local_memory_size=1)
  predicate = Register('p', 0, 0)
  for lane in range(4): state.write_register(predicate, lane, lane >= 2)
  program = IR3Program((Instruction('br', (), (Source(predicate), Source(3))), Instruction('bar', (), (), fields={'G': True}),
    Instruction('end', (), ()), Instruction('bar', (), (), fields={'G': True}), Instruction('end', (), ())))
  with pytest.raises(NotImplementedError, match='same IR3 barrier'): program.execute(state)

def test_independent_workgroups_can_reach_different_barrier_instructions():
  state = make_batch(4, RegisterLayout(2), group_capacity=2, local_memory_size=1)
  predicate, value = Register('p', 0, 0), Register('r', 0, 0)
  for lane in range(8): state.write_register(predicate, lane, lane >= 4)
  program = IR3Program((Instruction('br', (), (Source(predicate), Source(5))), move(value, 11), Instruction('bar', (), (), fields={'G': True}),
    Instruction('jump', (),
    (Source(5),)), Instruction('nop', (), ()), move(value, 22), Instruction('bar', (), (), fields={'G': True}), Instruction('jump', (), (Source(1),)),
      Instruction('end', (), ())))
  program.execute(state)
  assert [state.read_register(value, lane) for lane in range(8)] == [11] * 4 + [22] * 4
  assert all(wave.done and not wave.parked for wave in state.waves)

def test_batched_divergent_loops_match_independent_waves():
  counter, result, predicate = Register('r', 0, 0), Register('r', 1, 0), Register('p', 0, 0)
  program = IR3Program((alu('add.u', result, result, 1), alu('sub.u', counter, counter, 1), Instruction('cmps.u', (predicate,), (Source(counter),
    Source(0)), fields={'COND': 2}), Instruction('br', (), (Source(predicate), Source(-3))),
    Instruction('add.u', (result,), (Source(result), Source(100)), fields={'JP': True}), Instruction('end', (), ())))
  batch = make_batch(5, RegisterLayout(4), group_capacity=3, local_memory_size=1)
  for lane in range(15):
    batch.write_register(counter, lane, 1 + lane % 7)
    batch.write_register(result, lane, 0)
  program.execute(batch)
  assert [batch.read_register(result, lane) for lane in range(15)] == [101 + lane % 7 for lane in range(15)]
  for control in batch.waves:
    wave = make_batch(control.fiber_count, RegisterLayout(4))
    for lane in range(wave.fiber_count):
      wave.write_register(counter, lane, 1 + (control.first + lane) % 7)
      wave.write_register(result, lane, 0)
    program.execute(wave)
    assert control.pc == wave.waves[0].pc and control.done and not control.parked
    for lane in range(wave.fiber_count):
      assert batch.read_register(result, control.first + lane) == wave.read_register(result, lane)

def test_batched_fault_commits_each_wave_pc_and_preserves_completed_writes():
  state = make_batch(3, RegisterLayout(2), group_capacity=2, local_memory_size=1)
  value = Register('r', 0, 0)
  program = IR3Program((move(value, 9), alu('unsupported', value, value), Instruction('end', (), ())))
  with pytest.raises(NotImplementedError): program.execute(state)
  assert all(wave.pc == 1 and not wave.done for wave in state.waves)
  assert [state.read_register(value, lane) for lane in range(6)] == [9] * 6

@pytest.mark.parametrize('per_wave', [False, True])
def test_partial_private_backing_keeps_single_group_allocation(per_wave):
  memory = (ctypes.c_uint8 * 16)(*([0xcc] * 16))
  owner = CheckedMemory(memory)
  group, offset = Register('r', 0, 0), Register('r', 1, 0)
  dispatch = Dispatch(Shader(b'', RegisterLayout(64), workgroup_id_register=0,
                             private_memory=PrivateMemory(owner.base, 16, 16, per_wave)), (2, 1, 1), (1, 1, 1))
  dispatch.__dict__['program'] = IR3Program((move(offset, 0), Instruction('stp', (), (Source(offset), Source(group)),
    fields={'TYPE': mesa.TYPE_U32, 'OFF': 0, 'SIZE': 1}), Instruction('end', (), ())))
  dispatch.execute(owner)
  assert bytes(memory) == (1).to_bytes(4, 'little') + b'\xcc' * 12

@pytest.mark.parametrize('invalid', [Register('r', 0.0, 0), Register('r', 0, 0.0)])
def test_register_binding_cache_does_not_accept_float_indices(invalid):
  wave = make_batch(1, RegisterLayout(64))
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
  wave = make_batch(64, RegisterLayout(64, mergedregs=True), group_capacity=4, local_memory_size=1)
  left, right, destination = Register('hr', 0, 0), Register('hr', 1, 0), Register('hr' if destination_half else 'r', 3, 0)
  instruction = alu(name, destination, left, right)
  program = IR3Program((instruction, Instruction('end', (), ())))
  lanes = wave.active_lanes()
  dtype, bit_dtype = (np.float16, np.uint16) if destination_half else (np.float32, np.uint32)
  for start in range(0, len(bits), wave.fiber_count):
    wave.write_lanes(left, lanes, bits[start:start+wave.fiber_count])
    wave.write_lanes(right, lanes, other[start:start+wave.fiber_count])
    wave.reset_batch(wave.group_capacity)
    program.execute(wave)
    actual = np.asarray(wave.read_lanes(destination, lanes), dtype=bit_dtype).view(dtype)
    reference = expected[start:start+wave.fiber_count]
    np.testing.assert_array_equal(np.isnan(actual), np.isnan(reference))
    finite_or_infinite = ~np.isnan(reference)
    np.testing.assert_array_equal(actual.view(bit_dtype)[finite_or_infinite], reference.view(bit_dtype)[finite_or_infinite])

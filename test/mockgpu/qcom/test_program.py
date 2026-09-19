from tinygrad.runtime.autogen import mesa
from array import array
from dataclasses import replace
import contextlib, threading

import pytest

from tinygrad import dtypes
from tinygrad.device import Buffer
from test.mockgpu.qcom.emu import Shader, Dispatch, DispatchedWorkgroup, IR3Program, PrivateMemory, RegisterLayout, WaveState
from test.mockgpu.qcom.ir3 import IR3Instruction, IR3Register, IR3Source


def test_wave_reset_restores_launch_state_without_clearing_registers():
  wave = WaveState(3, RegisterLayout(64))
  register = IR3Register('r', 0, 0)
  wave.write_register(register, 0, 17)
  wave.pc, wave.done, wave.active_bits, wave.predicate_bits = 9, True, 0, 0
  wave.parked[4] = 1
  wave.reset()
  fresh = WaveState(wave.fiber_count, wave.layout)
  assert (wave.pc, wave.done, wave.active_bits, wave.predicate_bits, wave.parked) == (
    fresh.pc, fresh.done, fresh.active_bits, fresh.predicate_bits, fresh.parked)
  assert wave.read_register(register, 0) == 17

def test_program_does_not_create_per_instruction_error_contexts():
  import numpy as np
  from unittest.mock import patch
  wave = WaveState(64, RegisterLayout(64))
  add = IR3Instruction('add.u', (IR3Register('r', 0, 0),), (IR3Source(3), IR3Source(4)))
  program = IR3Program((add,) * 100 + (IR3Instruction('end', (), ()),))
  before = np.geterr()
  with patch.object(np, 'errstate', wraps=np.errstate) as error_context:
    program.execute(wave)
    error_context.assert_not_called()
  assert np.geterr() == before
  # The program decorator creates its context at definition time; no instruction creates another.
  assert wave.read_register(IR3Register('r', 0, 0), 63) == 7


def test_alu_executes_a_wave_without_scalar_register_calls(monkeypatch):
  from test.mockgpu.qcom.instructions import execute_instruction
  wave = WaveState(64, RegisterLayout(64))
  destination, source = IR3Register('r', 0, 0), IR3Register('r', 1, 0)
  for fiber in range(wave.fiber_count): wave.write_register(source, fiber, fiber)
  def unexpected(*args): raise AssertionError('scalar register access in wave execution')
  with monkeypatch.context() as patch:
    patch.setattr(wave, 'read_register', unexpected)
    patch.setattr(wave, 'write_register', unexpected)
    execute_instruction(wave, IR3Instruction('add.u', (destination,), (IR3Source(source), IR3Source(7))))
  assert [wave.read_register(destination, fiber) for fiber in range(wave.fiber_count)] == list(range(7, 71))


def test_repeat_expansion_is_reused_across_waves(monkeypatch):
  from test.mockgpu.qcom import instructions, ir3
  instruction = IR3Instruction('add.u', (IR3Register('r', 0, 0),), (IR3Source(3), IR3Source(4)), fields={'REPEAT': 3})
  expanded = instruction.repeated
  def unexpected(*args, **kwargs): raise AssertionError('repeat expansion in the execution loop')
  monkeypatch.setattr(ir3, 'replace', unexpected)
  for _ in range(2):
    wave = WaveState(64, RegisterLayout(64))
    instructions.execute_instruction(wave, instruction)
    assert instruction.repeated is expanded
    assert [wave.read_register(IR3Register('r', 0, component), 63) for component in range(4)] == [7] * 4

def test_bound_alu_reuses_metadata_but_reads_live_packed_registers(monkeypatch):
  from test.mockgpu.qcom import instructions
  wave = WaveState(2, RegisterLayout(64, mergedregs=True))
  left, right, destination = IR3Register('hr', 0, 0), IR3Register('hr', 0, 1), IR3Register('r', 0, 0)
  instruction = IR3Instruction('add.f', (destination,), (IR3Source(left), IR3Source(right)))
  for lane in range(2):
    wave.write_register(left, lane, 0x3c00)
    wave.write_register(right, lane, 0x4000)
  instructions.execute_instruction(wave, instruction)
  def unexpected(*args, **kwargs): raise AssertionError('ALU was rebound in the instruction loop')
  monkeypatch.setattr(instructions, 'bind_alu', unexpected)
  for lane in range(2):
    wave.write_register(left, lane, 0x4200)
    wave.write_register(right, lane, 0x4400)
  instructions.execute_instruction(wave, instruction)
  assert [wave.read_register(destination, lane) for lane in range(2)] == [0x40e00000] * 2


@pytest.mark.parametrize('load', [False, True])
def test_bound_memory_reuses_views_but_checks_live_addresses(monkeypatch, load):
  import numpy as np
  from test.mockgpu.qcom.instructions import execute_instruction
  memory = Buffer('CPU', 32, dtypes.uint8).ensure_allocated()
  data = memory.as_memoryview(allow_zero_copy=True)
  data[:] = bytes(range(32))
  wave = WaveState(2, RegisterLayout(64))
  address, value = IR3Register('r', 0, 0), IR3Register('r', 1, 0)
  instruction = IR3Instruction('ldl' if load else 'stl', (value,) if load else (), (IR3Source(address),) if load else (IR3Source(address),
    IR3Source(value)), fields={'TYPE': mesa.TYPE_U32, 'OFF': 0, 'SIZE': 2})
  for lane in range(2):
    wave.write_register(address, lane, lane * 8)
    for component in range(2): wave.write_register(value.offset(component), lane, 10 + lane + component)
  execute_instruction(wave, instruction, memory)
  # Reuse the binding with an unaligned address, new values and an inactive invalid lane.
  wave.active_bits = 2
  wave.write_register(address, 0, 0xffffffff)
  wave.write_register(address, 1, 1)
  for lane in range(2):
    for component in range(2): wave.write_register(value.offset(component), lane, 20 + lane + component)
  expected = bytearray(data)
  if not load: expected[1:9] = (21).to_bytes(4, 'little') + (22).to_bytes(4, 'little')
  def unexpected(*args, **kwargs): raise AssertionError('memory instruction rebuilt register views or component indices')
  monkeypatch.setattr(wave, 'lane_register', unexpected)
  monkeypatch.setattr(np, 'arange', unexpected)
  execute_instruction(wave, instruction, memory)
  for component in range(2):
    assert wave.read_register(value.offset(component), 0) == 20 + component
    result = int.from_bytes(expected[1 + component * 4:5 + component * 4], 'little') if load else 21 + component
    assert wave.read_register(value.offset(component), 1) == result
  assert bytes(data) == expected
  wave.write_register(address, 1, 28)
  registers = bytes(wave._views['r'])
  with pytest.raises(ValueError, match='outside local memory'): execute_instruction(wave, instruction, memory)
  assert bytes(data) == expected and bytes(wave._views['r']) == registers


@pytest.mark.parametrize('sources', [(), (IR3Source(1), IR3Source(1)), (IR3Source(1.5),)])
def test_malformed_jump_preserves_state(sources):
  wave = WaveState(1, RegisterLayout(64))
  program = IR3Program((IR3Instruction('jump', (), sources), IR3Instruction('end', (), ())))
  with pytest.raises(ValueError, match='branch requires predicates and an immediate offset'): program.execute(wave)
  assert wave.pc == 0 and not wave.done


def test_program_prepares_instructions_once_across_waves(monkeypatch):
  from test.mockgpu.qcom import emu
  prepare, prepare_control, seen = emu.prepare_instruction, emu.prepare_control, []
  def record(instruction):
    seen.append(instruction.name)
    return prepare(instruction)
  monkeypatch.setattr(emu, 'prepare_instruction', record)
  def record_control(instruction):
    seen.append(instruction.name)
    return prepare_control(instruction)
  monkeypatch.setattr(emu, 'prepare_control', record_control)
  destination = IR3Register('r', 0, 0)
  instructions = (
    IR3Instruction('nop', (), ()),
    IR3Instruction('mov-immed', (destination,), (IR3Source(7),), fields={'SRC_TYPE': mesa.TYPE_U32, 'DST_TYPE': mesa.TYPE_U32}),
    IR3Instruction('bar', (), (), fields={'G': True}),
    IR3Instruction('end', (), ()),
  )
  program = IR3Program(instructions)
  for _ in range(2):
    wave = WaveState(1, RegisterLayout(64))
    assert program.execute(wave, stop_at_barrier=True) == 2
    assert program.execute(wave, stop_at_barrier=True) is None
    assert wave.done and wave.pc == len(instructions)
    assert wave.read_register(destination, 0) == 7
  assert seen == [instruction.name for instruction in instructions]


@pytest.mark.parametrize('mergedregs', [False, True])
def test_repeat_failure_preserves_completed_memory_access(mergedregs):
  memory = Buffer('CPU', 4, dtypes.uint8).ensure_allocated()
  memory.as_memoryview(allow_zero_copy=True).cast('I')[0] = 17
  wave = WaveState(1, RegisterLayout(64, mergedregs))
  address, destination, later = IR3Register('r', 0, 0), IR3Register('r', 60, 3), IR3Register('r', 1, 0)
  wave.write_register(address, 0, 0)
  wave.write_register(destination, 0, 99)
  wave.write_register(later, 0, 88)
  program = IR3Program((IR3Instruction('ldl', (destination,), (IR3Source(address),), fields={'REPEAT': 1, 'TYPE': mesa.TYPE_U32, 'OFF': 0,
    'SIZE': 1}), IR3Instruction('mov-immed', (later,), (IR3Source(7),), fields={'SRC_TYPE': mesa.TYPE_U32, 'DST_TYPE': mesa.TYPE_U32}),
      IR3Instruction('end', (), ())))
  with pytest.raises(ValueError, match='invalid r register number 61'): program.execute(wave, memory)
  assert wave.pc == 0 and not wave.done
  assert wave.read_register(destination, 0) == 17
  assert wave.read_register(later, 0) == 88


@pytest.mark.parametrize('invalid', ['target', 'predicate'])
def test_failed_branch_preserves_state(invalid):
  wave = WaveState(2, RegisterLayout(64))
  predicate = IR3Register('r' if invalid == 'predicate' else 'p', 0, 0)
  for fiber in range(2): wave.write_register(predicate, fiber, fiber)
  program = IR3Program((IR3Instruction('br', (), (IR3Source(predicate), IR3Source(99 if invalid == 'target' else 1))), IR3Instruction('end', (), ())))
  before = wave.pc, wave.active_bits, dict(wave.parked), wave.predicate_bits
  registers = {name: bytes(view) for name, view in wave._views.items()}
  for _ in range(2):
    with pytest.raises(ValueError, match='target|predicate'): program.execute(wave)
    assert (wave.pc, wave.active_bits, wave.parked, wave.predicate_bits) == before
    assert {name: bytes(view) for name, view in wave._views.items()} == registers


def test_warm_branch_validates_target_before_calling(monkeypatch):
  wave = WaveState(2, RegisterLayout(64))
  predicate = IR3Register('p', 0, 0)
  for fiber in range(2): wave.write_register(predicate, fiber, 1)
  program = IR3Program((IR3Instruction('br', (), (IR3Source(predicate), IR3Source(1))), IR3Instruction('end', (), ())))
  program.execute(wave)
  wave.pc, wave.done = 0, False
  def invalid_target(*args): raise ValueError('target rejected on warm execution')
  monkeypatch.setattr(wave, 'target', invalid_target)
  with pytest.raises(ValueError, match='target rejected'): program.execute(wave)
  assert wave.pc == 0 and not wave.done and wave.active_bits == 3 and not wave.parked


def test_warm_program_restores_parked_lanes_at_join(monkeypatch):
  wave = WaveState(2, RegisterLayout(64))
  value = IR3Register('r', 0, 0)
  wave.write_fibers(value, array('I', [0, 0]))
  instructions = [IR3Instruction('nop', (), ())] * 1024
  instructions[0] = IR3Instruction('add.u', (value,), (IR3Source(value), IR3Source(10)))
  instructions[512] = IR3Instruction('add.u', (value,), (IR3Source(value), IR3Source(100)), fields={'JP': True})
  program = IR3Program((*instructions, IR3Instruction('end', (), ())))
  program.execute(wave)
  assert [wave.read_register(value, fiber) for fiber in range(2)] == [110, 110]
  wave.write_fibers(value, array('I', [0, 0]))
  wave.pc, wave.done, wave.active_bits = 0, False, 1
  wave._park(512, 2)
  program.execute(wave)
  assert [wave.read_register(value, fiber) for fiber in range(2)] == [110, 100]
  assert wave.active_bits == 3 and not wave.parked and wave.done


@pytest.mark.parametrize('mergedregs', [False, True])
def test_program_reads_changed_registers_and_active_mask(mergedregs, monkeypatch):
  source, destination = IR3Register('r', 0, 0), IR3Register('r', 1, 0)
  wave = WaveState(2, RegisterLayout(64, mergedregs))
  wave.write_fibers(source, array('I', [10, 20]))
  program = IR3Program((IR3Instruction('add.u', (destination,), (IR3Source(source), IR3Source(1))), IR3Instruction('end', (), ())))
  program.execute(wave)
  wave.write_fibers(source, array('I', [30, 40]))
  wave.active_bits, wave.pc, wave.done = 0b10, 0, False
  program.execute(wave)
  assert [wave.read_register(destination, fiber) for fiber in range(2)] == [11, 41]


@pytest.mark.parametrize('mergedregs', [False, True])
@pytest.mark.parametrize('wave_size', [64, 128])
def test_long_backward_loop_preserves_inactive_lanes(mergedregs, wave_size, monkeypatch):
  counter, predicate = IR3Register('r', 0, 0), IR3Register('p', 0, 0)
  wave = WaveState(wave_size, RegisterLayout(wave_size, mergedregs))
  wave.active_bits = 1 | (1 << (wave_size - 1))
  wave.write_fibers(counter, array('I', [77] * wave_size))
  program = IR3Program((IR3Instruction('mov-immed', (counter,), (IR3Source(0),), fields={'SRC_TYPE': mesa.TYPE_U32, 'DST_TYPE': mesa.TYPE_U32}),
    IR3Instruction('add.u', (counter,), (IR3Source(counter), IR3Source(1)), fields={'JP': True}), IR3Instruction('cmps.u', (predicate,),
      (IR3Source(counter), IR3Source(1000)), fields={'COND': 0}), IR3Instruction('br', (), (IR3Source(predicate), IR3Source(-2))),
        IR3Instruction('end', (), ())))
  program.execute(wave)
  wave.pc, wave.done = 0, False
  program.execute(wave)
  assert [wave.read_register(counter, fiber) for fiber in range(wave_size)] == [1000] + [77] * (wave_size - 2) + [1000]
  assert wave.pc == len(program.instructions) and wave.done and not wave.parked


@pytest.mark.parametrize('wave_size', [64, 128])
@pytest.mark.parametrize('mergedregs', [False, True])
def test_warm_predication_reads_changed_predicates_and_masks(wave_size, mergedregs, monkeypatch):
  wave = WaveState(wave_size - 1, RegisterLayout(wave_size, mergedregs))
  predicate, destination = IR3Register('p', 0, 0), IR3Register('r', 1, 0)
  program = IR3Program((IR3Instruction('predt', (), ()), IR3Instruction('mov-immed', (destination,), (IR3Source(7),),
    fields={'SRC_TYPE': mesa.TYPE_U32, 'DST_TYPE': mesa.TYPE_U32}), IR3Instruction('predf', (), ()), IR3Instruction('mov-immed', (destination,),
      (IR3Source(8),), fields={'SRC_TYPE': mesa.TYPE_U32, 'DST_TYPE': mesa.TYPE_U32}), IR3Instruction('prede', (), ()), IR3Instruction('add.u',
        (destination,), (IR3Source(destination), IR3Source(1))), IR3Instruction('end', (), ())))
  for phase in range(2):
    wave.pc, wave.done = 0, False
    wave.active_bits = sum(1 << fiber for fiber in range(wave.fiber_count) if fiber % 3 != phase)
    for fiber in range(wave.fiber_count): wave.write_register(predicate, fiber, (fiber + phase) % 2)
    wave.write_fibers(destination, array('I', [99] * wave.fiber_count))
    program.execute(wave)
    assert [wave.read_register(destination, fiber) for fiber in range(wave.fiber_count)] == [
      (8 if (fiber + phase) % 2 else 9) if fiber % 3 != phase else 99 for fiber in range(wave.fiber_count)]
    assert wave.enabled_mask() == [bool(wave.active_bits >> fiber & 1) for fiber in range(wave.fiber_count)]


@pytest.mark.parametrize('fail_group', [None, 2])
def test_sequential_dispatch_reuses_reset_waves_while_allocations_are_pinned(fail_group, monkeypatch):
  backing = Buffer('CPU', 4 * 128 * 16, dtypes.uint8).ensure_allocated()
  address, owner = backing._buf, threading.get_ident()
  events: list[str | tuple[int, int, int]] = []
  seen: list[DispatchedWorkgroup] = []
  class Pinned:
    live = False
    def pin(self): return self
    def __enter__(self):
      self.live = True
      events.append('pin')
      return ((address, address + backing.size),)
    def __exit__(self, exc_type, exc_value, traceback):
      assert self.live
      self.live = False
      events.append('unpin')
    def __call__(self, start, size):
      assert self.live and threading.get_ident() == owner
      assert address <= start and start + size <= address + backing.size
  pin = Pinned()
  dispatch = Dispatch(
    Shader(
      code=b'',
      layout=RegisterLayout(64),
      local_id_register=0,
      workgroup_id_register=1,
      private_memory=PrivateMemory(address, 4, backing.size, True),
    ), (2, 2, 2), (65, 1, 1))
  dispatch.__dict__['program'] = IR3Program((IR3Instruction('end', (), ()),))
  def execute(group, program):
    assert pin.live and threading.get_ident() == owner
    assert program is dispatch.program
    if seen:
      assert group.waves is seen[0].waves and group.local_memory is seen[0].local_memory
    local_memory = group.local_memory.as_memoryview(allow_zero_copy=True)
    assert bytes(local_memory) == bytes(group.local_memory.nbytes)
    local_memory[:] = b'\xa5' * group.local_memory.nbytes
    seen.append(replace(group))
    events.append(group.workgroup_id)
    assert [wave.wave_id for wave in group.waves] == [0, 1]
    for wave in group.waves:
      assert wave.pc == 0 and not wave.done and not wave.parked
      assert wave.active_bits == (1 << wave.fiber_count) - 1 and all(wave.enabled_mask())
      assert wave.private_memory is dispatch.shader.private_memory
      wave.check_range(address, 4)
      for fiber in range(wave.fiber_count):
        assert tuple(wave.read_register(IR3Register('r', 0, component), fiber) for component in range(3)) == (
          wave.wave_id * 64 + fiber, 0, 0)
        assert tuple(wave.read_register(IR3Register('r', 1, component), fiber) for component in range(3)) == group.workgroup_id
      # Leave control state and launch IDs dirty; the next group must restore them.
      wave.pc, wave.done, wave.active_bits = 17, True, 0
      wave._park(7, 1)
      wave.predicate_bits = 0
      for register in (0, 1):
        for component in range(3):
          wave.write_fibers(IR3Register('r', register, component), array('I', [99] * wave.fiber_count))
    if len(seen) - 1 == fail_group: raise ValueError('group failure')
  monkeypatch.setattr(DispatchedWorkgroup, 'execute', execute)
  if fail_group is None: dispatch.execute(pin)
  else:
    with pytest.raises(ValueError, match='group failure'): dispatch.execute(pin)
  expected = [(x, y, z) for z in range(2) for y in range(2) for x in range(2)]
  if fail_group is not None: expected = expected[:fail_group + 1]
  assert [group.workgroup_id for group in seen] == expected
  assert events == ['pin', *expected, 'unpin'] and not pin.live


@pytest.mark.parametrize('per_wave', [False, True])
def test_pinned_sequential_private_memory_outputs(per_wave):
  groups, size = 3, 65
  output = Buffer('CPU', groups * size, dtypes.uint32).ensure_allocated()
  words = output.as_memoryview(allow_zero_copy=True).cast('I')
  words[:] = array('I', [0xdeadbeef] * len(words))
  backing = Buffer('CPU', 16 * 128 * 16 + 8, dtypes.uint8).ensure_allocated()
  backing.as_memoryview(allow_zero_copy=True)[-8:] = b'canaries'
  address = output._buf
  assert (address & 0xffffffff) + output.nbytes < 2**32
  private = PrivateMemory(backing._buf, 16, backing.size - 8, per_wave)
  local, group, pointer, value, offset, private_offset = (IR3Register('r', index, 0) for index in range(6))
  def move(dst, src):
    bitset = 'mov-immed' if isinstance(src, int) else 'mov-const' if src.kind in ('c', 'hc') else 'mov-gpr'
    return IR3Instruction(bitset, (dst,), (IR3Source(src),), fields={'SRC_TYPE': mesa.TYPE_U32, 'DST_TYPE': mesa.TYPE_U32})
  def alu(name, dst, *srcs): return IR3Instruction(name, (dst,), tuple((IR3Source(src) for src in srcs)))
  body = [alu('mull.u', value, group, size), alu('add.u', value, value, local), move(private_offset, 0),
          IR3Instruction('stp', (), (IR3Source(private_offset), IR3Source(value)), fields={'TYPE': mesa.TYPE_U32, 'OFF': 0, 'SIZE': 1}),
          IR3Instruction('ldp', (value,), (IR3Source(private_offset),), fields={'TYPE': mesa.TYPE_U32, 'OFF': 0, 'SIZE': 1}),
          alu('shl.b', offset, value, 2), move(pointer, IR3Register('c', 0, 0)), move(IR3Register('r', 2, 1), IR3Register('c', 0, 1)),
          alu('add.u', pointer, pointer, offset), IR3Instruction('stg', (), (IR3Source(pointer), IR3Source(value)),
            fields={'TYPE': mesa.TYPE_U32, 'OFF': 0, 'SIZE': 1}),
          IR3Instruction('end', (), ())]
  dispatch = Dispatch(
    Shader(
      code=b'',
      layout=RegisterLayout(64, mergedregs=True),
      constants=(address & 0xffffffff, address >> 32),
      local_id_register=0,
      workgroup_id_register=1,
      private_memory=private,
    ), (groups, 1, 1), (size, 1, 1))
  dispatch.__dict__['program'] = IR3Program(body)
  ranges = ((address, address + output.nbytes), (private.base, private.base + private.per_sp))
  class Pinned:
    def pin(self): return contextlib.nullcontext(ranges)
    def __call__(self, start, count): assert any(low <= start and start + count <= high for low, high in ranges)
  dispatch.execute(Pinned())
  assert list(words) == list(range(groups * size))
  assert bytes(backing.as_memoryview(allow_zero_copy=True)[-8:]) == b'canaries'

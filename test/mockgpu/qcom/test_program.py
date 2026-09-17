from array import array
from dataclasses import replace
import contextlib, threading

import pytest

from tinygrad import dtypes
from tinygrad.device import Buffer
from test.mockgpu.qcom.emu import Shader, Dispatch, DispatchedWorkgroup, IR3Program, PrivateMemory, RegisterLayout, WaveState
from test.mockgpu.qcom.ir3 import IR3Instruction, IR3Register, IR3Source, MemoryOperands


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
  add = IR3Instruction(2, 'add.u', (IR3Register('r', 0, 0),), (IR3Source(3), IR3Source(4)))
  program = IR3Program((add,) * 100 + (IR3Instruction(0, 'end', (), ()),))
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
    execute_instruction(wave, IR3Instruction(2, 'add.u', (destination,), (IR3Source(source), IR3Source(7))))
  assert [wave.read_register(destination, fiber) for fiber in range(wave.fiber_count)] == list(range(7, 71))


def test_repeat_expansion_is_reused_across_waves(monkeypatch):
  from test.mockgpu.qcom import instructions, ir3
  instruction = IR3Instruction(2, 'add.u', (IR3Register('r', 0, 0),), (IR3Source(3), IR3Source(4)), repeat=3)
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
  instruction = IR3Instruction(2, 'add.f', (destination,), (IR3Source(left), IR3Source(right)))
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


@pytest.mark.parametrize('sources', [(), (IR3Source(1), IR3Source(1)), (IR3Source(1.5),)])
def test_malformed_jump_preserves_state(sources):
  wave = WaveState(1, RegisterLayout(64))
  program = IR3Program((IR3Instruction(0, 'jump', (), sources), IR3Instruction(0, 'end', (), ())))
  with pytest.raises(ValueError, match='branch requires predicates and an immediate offset'): program.execute(wave)
  assert wave.pc == 0 and not wave.done


def test_program_uses_one_instruction_executor(monkeypatch):
  from test.mockgpu.qcom import emu
  execute, seen = emu.execute_instruction, []
  def record(wave, instruction, *args, **kwargs):
    seen.append(instruction.name)
    return execute(wave, instruction, *args, **kwargs)
  monkeypatch.setattr(emu, 'execute_instruction', record)
  destination = IR3Register('r', 0, 0)
  instructions = (
    IR3Instruction(0, 'nop', (), ()),
    IR3Instruction(1, 'mov.u32u32', (destination,), (IR3Source(7),)),
    IR3Instruction(7, 'bar.g', (), ()),
    IR3Instruction(0, 'end', (), ()),
  )
  wave = WaveState(1, RegisterLayout(64))
  program = IR3Program(instructions)
  assert program.execute(wave, stop_at_barrier=True) == 2
  assert program.execute(wave, stop_at_barrier=True) is None
  assert seen == [instruction.name for instruction in instructions]
  assert wave.done and wave.pc == len(instructions)
  assert wave.read_register(destination, 0) == 7


@pytest.mark.parametrize('mergedregs', [False, True])
def test_repeat_failure_preserves_completed_memory_access(mergedregs):
  memory = Buffer('CPU', 4, dtypes.uint8).ensure_allocated()
  memory.as_memoryview(allow_zero_copy=True).cast('I')[0] = 17
  wave = WaveState(1, RegisterLayout(64, mergedregs))
  address, destination, later = IR3Register('r', 0, 0), IR3Register('r', 60, 3), IR3Register('r', 1, 0)
  wave.write_register(address, 0, 0)
  wave.write_register(destination, 0, 99)
  wave.write_register(later, 0, 88)
  program = IR3Program((
    # r60.w is valid, but the next expanded destination is the reserved r61.x.
    IR3Instruction(6, 'ldl.u32', (destination,), (), repeat=1, memory=MemoryOperands(address, None, 0, 1, 4)),
    IR3Instruction(1, 'mov.u32u32', (later,), (IR3Source(7),)),
    IR3Instruction(0, 'end', (), ()),
  ))
  with pytest.raises(ValueError, match='invalid r register number 61'): program.execute(wave, memory)
  assert wave.pc == 0 and not wave.done
  assert wave.read_register(destination, 0) == 17
  assert wave.read_register(later, 0) == 88


@pytest.mark.parametrize('invalid', ['target', 'predicate'])
def test_failed_branch_preserves_state(invalid):
  wave = WaveState(2, RegisterLayout(64))
  predicate = IR3Register('r' if invalid == 'predicate' else 'p', 0, 0)
  for fiber in range(2): wave.write_register(predicate, fiber, fiber)
  program = IR3Program((IR3Instruction(0, 'br', (), (IR3Source(predicate), IR3Source(99 if invalid == 'target' else 1))),
                        IR3Instruction(0, 'end', (), ())))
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
  program = IR3Program((IR3Instruction(0, 'br', (), (IR3Source(predicate), IR3Source(1))), IR3Instruction(0, 'end', (), ())))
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
  instructions = [IR3Instruction(0, 'nop', (), ())] * 1024
  instructions[0] = IR3Instruction(2, 'add.u', (value,), (IR3Source(value), IR3Source(10)))
  instructions[512] = IR3Instruction(2, 'add.u', (value,), (IR3Source(value), IR3Source(100)), jp=True)
  program = IR3Program((*instructions, IR3Instruction(0, 'end', (), ())))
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
  program = IR3Program((IR3Instruction(2, 'add.u', (destination,), (IR3Source(source), IR3Source(1))),
                        IR3Instruction(0, 'end', (), ())))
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
  program = IR3Program((
    IR3Instruction(1, 'mov.u32u32', (counter,), (IR3Source(0),)),
    IR3Instruction(2, 'add.u', (counter,), (IR3Source(counter), IR3Source(1)), jp=True),
    IR3Instruction(2, 'cmps.u', (predicate,), (IR3Source(counter), IR3Source(1000)), condition='lt'),
    IR3Instruction(0, 'br', (), (IR3Source(predicate), IR3Source(-2))),
    IR3Instruction(0, 'end', (), ()),
  ))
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
  program = IR3Program((
    IR3Instruction(0, 'predt', (), ()),
    IR3Instruction(1, 'mov.u32u32', (destination,), (IR3Source(7),)),
    IR3Instruction(0, 'predf', (), ()),
    IR3Instruction(1, 'mov.u32u32', (destination,), (IR3Source(8),)),
    IR3Instruction(0, 'prede', (), ()),
    IR3Instruction(2, 'add.u', (destination,), (IR3Source(destination), IR3Source(1))),
    IR3Instruction(0, 'end', (), ()),
  ))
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
  dispatch.__dict__['program'] = IR3Program((IR3Instruction(0, 'end', (), ()),))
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
  def move(dst, src): return IR3Instruction(1, 'mov.u32u32', (dst,), (IR3Source(src),))
  def alu(name, dst, *srcs): return IR3Instruction(2, name, (dst,), tuple(IR3Source(src) for src in srcs))
  body = [alu('mull.u', value, group, size), alu('add.u', value, value, local), move(private_offset, 0),
          IR3Instruction(6, 'stp.u32', (), (), memory=MemoryOperands(private_offset, value, 0, 1, 4)),
          IR3Instruction(6, 'ldp.u32', (value,), (), memory=MemoryOperands(private_offset, None, 0, 1, 4)),
          alu('shl.b', offset, value, 2), move(pointer, IR3Register('c', 0, 0)), move(IR3Register('r', 2, 1), IR3Register('c', 0, 1)),
          alu('add.u', pointer, pointer, offset), IR3Instruction(6, 'stg.u32', (), (), memory=MemoryOperands(pointer, value, 0, 1, 4)),
          IR3Instruction(0, 'end', (), ())]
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

from test.qcom.test_emu import make_batch
from tinygrad.runtime.autogen import mesa
from array import array
import threading

import pytest

from tinygrad import dtypes
from tinygrad.device import Buffer
from test.mockgpu.qcom.emu import (Shader, Dispatch, IR3Program, PrivateMemory, RegisterLayout)
from test.mockgpu.qcom.ir3 import IR3Instruction, IR3Register, IR3Source
from test.qcom.test_emu import execute_instruction


def test_wave_reset_restores_launch_state_without_clearing_registers():
  wave = make_batch(3, RegisterLayout(64))
  register = IR3Register('r', 0, 0)
  wave.write_register(register, 0, 17)
  wave.waves[0].pc, wave.waves[0].done, wave.waves[0].active_bits, wave.waves[0].predicate_bits = 9, True, 0, 0
  wave.waves[0].parked[4] = 1
  wave.waves[0].reset()
  fresh = make_batch(wave.fiber_count, wave.layout)
  assert (wave.waves[0].pc, wave.waves[0].done, wave.waves[0].active_bits, wave.waves[0].predicate_bits, wave.waves[0].parked) == (
    fresh.waves[0].pc, fresh.waves[0].done, fresh.waves[0].active_bits, fresh.waves[0].predicate_bits, fresh.waves[0].parked)
  assert wave.read_register(register, 0) == 17

@pytest.mark.parametrize('kind, merged', [('r', False), ('hr', True)])
def test_program_reuses_compiled_instruction_with_different_operands(monkeypatch, kind, merged):
  from test.mockgpu.qcom import instructions
  compile_original, runtimes = instructions._compile, []
  def record(sink):
    result = compile_original(sink)
    runtimes.append(result[1])
    return result
  monkeypatch.setattr(instructions, '_compile', record)
  wave = make_batch(64, RegisterLayout(64, mergedregs=merged))
  first, second = IR3Register(kind, 0, 0), IR3Register(kind, 3, 3)
  wave.write_lanes(first, slice(None), [3] * 64)
  wave.write_lanes(second, slice(None), [5] * 64)
  add = IR3Instruction('add.u', (first,), (IR3Source(first), IR3Source(4)))
  other = IR3Instruction('add.u', (second,), (IR3Source(second), IR3Source(6)))
  program = IR3Program((add, other, IR3Instruction('end', (), ())))
  program.execute(wave)
  assert len(runtimes) == 2 and runtimes[0] is runtimes[1]
  assert wave.read_register(first, 63) == 7 and wave.read_register(second, 63) == 11
  def unexpected(*args): raise AssertionError('compilation during warm execution')
  monkeypatch.setattr(instructions, '_compile', unexpected)
  wave.waves[0].reset()
  program.execute(wave)
  assert wave.read_register(first, 63) == 11 and wave.read_register(second, 63) == 17


def test_alu_executes_a_wave_without_scalar_register_calls(monkeypatch):
  wave = make_batch(64, RegisterLayout(64))
  destination, source = IR3Register('r', 0, 0), IR3Register('r', 1, 0)
  for fiber in range(wave.fiber_count): wave.write_register(source, fiber, fiber)
  def unexpected(*args): raise AssertionError('scalar register access in wave execution')
  with monkeypatch.context() as patch:
    patch.setattr(wave, 'read_register', unexpected)
    patch.setattr(wave, 'write_register', unexpected)
    execute_instruction(wave, IR3Instruction('add.u', (destination,), (IR3Source(source), IR3Source(7))))
  assert [wave.read_register(destination, fiber) for fiber in range(wave.fiber_count)] == list(range(7, 71))


def test_prepared_alu_reuses_metadata_but_reads_live_packed_registers(monkeypatch):
  from test.mockgpu.qcom import instructions
  wave = make_batch(2, RegisterLayout(64, mergedregs=True))
  left, right, destination = IR3Register('hr', 0, 0), IR3Register('hr', 0, 1), IR3Register('r', 0, 0)
  instruction = IR3Instruction('add.f', (destination,), (IR3Source(left), IR3Source(right)))
  program = IR3Program((instruction, IR3Instruction('end', (), ())))
  for lane in range(2):
    wave.write_register(left, lane, 0x3c00)
    wave.write_register(right, lane, 0x4000)
  program.execute(wave)
  def unexpected(*args, **kwargs): raise AssertionError('ALU was rebuilt in the instruction loop')
  monkeypatch.setattr(instructions, 'prepare_alu', unexpected)
  for lane in range(2):
    wave.write_register(left, lane, 0x4200)
    wave.write_register(right, lane, 0x4400)
  wave.waves[0].reset()
  program.execute(wave)
  assert [wave.read_register(destination, lane) for lane in range(2)] == [0x40e00000] * 2


@pytest.mark.parametrize('load', [False, True])
def test_prepared_memory_reuses_views_but_checks_live_addresses(monkeypatch, load):
  from test.mockgpu.qcom import instructions
  memory = Buffer('CPU', 32, dtypes.uint8).ensure_allocated()
  data = memory.as_memoryview(allow_zero_copy=True)
  data[:] = bytes(range(32))
  wave = make_batch(2, RegisterLayout(64))
  address, value = IR3Register('r', 0, 0), IR3Register('r', 1, 0)
  instruction = IR3Instruction('ldl' if load else 'stl', (value,) if load else (), (IR3Source(address),) if load else (IR3Source(address),
    IR3Source(value)), fields={'TYPE': mesa.TYPE_U32, 'OFF': 0, 'SIZE': 2})
  program = IR3Program((instruction, IR3Instruction('end', (), ())))
  for lane in range(2):
    wave.write_register(address, lane, lane * 8)
    for component in range(2): wave.write_register(value.offset(component), lane, 10 + lane + component)
  wave.local_memory = memory
  program.execute(wave)
  wave.waves[0].reset()
  # Reuse the program with an unaligned address, new values and an inactive invalid lane.
  wave.waves[0].active_bits = 2
  wave.write_register(address, 0, 0xffffffff)
  wave.write_register(address, 1, 1)
  for lane in range(2):
    for component in range(2): wave.write_register(value.offset(component), lane, 20 + lane + component)
  expected = bytearray(data)
  if not load: expected[1:9] = (21).to_bytes(4, 'little') + (22).to_bytes(4, 'little')
  def unexpected(*args, **kwargs): raise AssertionError('memory instruction rebuilt register views or component indices')
  monkeypatch.setattr(instructions, '_compile', unexpected)
  with monkeypatch.context() as patch:
    patch.setattr(wave, 'register_view', unexpected)
    wave.local_memory = memory
    program.execute(wave)
  for component in range(2):
    assert wave.read_register(value.offset(component), 0) == 20 + component
    result = int.from_bytes(expected[1 + component * 4:5 + component * 4], 'little') if load else 21 + component
    assert wave.read_register(value.offset(component), 1) == result
  assert bytes(data) == expected
  wave.write_register(address, 1, 28)
  registers = bytes(wave._views['r'])
  wave.waves[0].pc, wave.waves[0].done = 0, False
  wave.local_memory = memory
  with pytest.raises(ValueError, match='outside local memory'): program.execute(wave)
  assert bytes(data) == expected and bytes(wave._views['r']) == registers


@pytest.mark.parametrize('sources', [(), (IR3Source(1), IR3Source(1)), (IR3Source(1.5),)])
def test_malformed_jump_preserves_state(sources):
  wave = make_batch(1, RegisterLayout(64))
  program = IR3Program((IR3Instruction('jump', (), sources), IR3Instruction('end', (), ())))
  with pytest.raises(ValueError, match='branch requires predicates and an immediate offset'): program.execute(wave)
  assert wave.waves[0].pc == 0 and not wave.waves[0].done


@pytest.mark.parametrize('instruction', [
  IR3Instruction('add.u', (IR3Register('r', 0, 0),), (IR3Source(3), IR3Source(4)), fields={'REPEAT': 3}),
  IR3Instruction('mov-immed', (IR3Register('r', 0, 0),), (IR3Source(7),), fields={'SRC_TYPE': mesa.TYPE_U32, 'DST_TYPE': mesa.TYPE_U32}),
])
def test_program_prepares_data_repeats_once_across_waves(instruction, monkeypatch):
  from test.mockgpu.qcom import emu
  prepare, seen = emu.prepare_instruction, []
  def record(current, layout, repeat):
    seen.append((current, repeat))
    return prepare(current, layout, repeat)
  monkeypatch.setattr(emu, 'prepare_instruction', record)
  program = IR3Program((IR3Instruction('nop', (), ()), instruction, IR3Instruction('bar', (), (), fields={'G': True}),
                       IR3Instruction('end', (), ())))
  for fibers in (1, 64):
    wave = make_batch(fibers, RegisterLayout(64))
    program.execute(wave)
    assert wave.waves[0].done and wave.waves[0].pc == len(program.instructions)
    assert [wave.read_register(instruction.dst.offset(repeat), fibers - 1)
            for repeat in range(instruction.repeat + 1)] == [7] * (instruction.repeat + 1)
  assert seen == [(instruction, repeat) for repeat in range(instruction.repeat + 1)]


def test_prepared_instructions_share_code_across_execution_storage(monkeypatch):
  from test.mockgpu.qcom import instructions
  address, source, added, loaded, copied, converted, floating = (IR3Register('r', i, 0) for i in range(7))
  program = IR3Program((
    IR3Instruction('add.u', (added,), (IR3Source(source), IR3Source(7)), fields={'REPEAT': 1}),
    IR3Instruction('stl', (), (IR3Source(address), IR3Source(added)), fields={'TYPE': mesa.TYPE_U32, 'OFF': 0, 'SIZE': 2}),
    IR3Instruction('ldl', (loaded,), (IR3Source(address),), fields={'TYPE': mesa.TYPE_U32, 'OFF': 0, 'SIZE': 2}),
    IR3Instruction('mov-gpr', (copied,), (IR3Source(loaded),), fields={'SRC_TYPE': mesa.TYPE_U32, 'DST_TYPE': mesa.TYPE_U32}),
    IR3Instruction('mov-gpr', (converted,), (IR3Source(floating),), fields={'SRC_TYPE': mesa.TYPE_F32, 'DST_TYPE': mesa.TYPE_S32}),
    IR3Instruction('end', (), ()),
  ))
  layout = RegisterLayout(64, mergedregs=True)
  states = (make_batch(2, layout), make_batch(3, layout, group_capacity=2, local_memory_size=24))
  def unexpected(*args, **kwargs): raise AssertionError('rebuilding an instruction for different execution storage')
  for index, (state, groups) in enumerate(((states[0], 1), (states[1], 2), (states[0], 1), (states[1], 1), (states[1], 2))):
    state.reset_batch(groups)
    memory = Buffer('CPU', 48, dtypes.uint8).ensure_allocated()
    memory.host.view(fmt='I').mv[:] = array('I', [0] * 12)
    for lane in range(state.fiber_count):
      state.write_register(address, lane, lane % state.group_size * 8)
      state.write_register(source, lane, 100 * index + lane)
      state.write_register(floating, lane, 0x40200000 if state.group_size == 3 else 0x3fc00000)  # 2.5 or 1.5
    if index:
      monkeypatch.setattr(instructions._Ctx, '__init__', unexpected)
      monkeypatch.setattr(instructions, '_compile', unexpected)
    state.local_memory = memory
    program.execute(state)
    expected = [100 * index + lane + 7 for lane in range(state.fiber_count)]
    for register in (added, added.offset(1), loaded, loaded.offset(1), copied):
      assert [state.read_register(register, lane) for lane in range(state.fiber_count)] == expected
    assert [state.read_register(converted, lane) for lane in range(state.fiber_count)] == [2 if state.group_size == 3 else 1] * state.fiber_count
    assert list(memory.host.view(fmt='I').mv[:state.fiber_count * 2]) == [value for value in expected for _ in range(2)]
  assert [states[0].read_register(copied, lane) for lane in range(2)] == [207, 208]


def test_program_preparation_keeps_register_layouts_separate():
  destination, half, constant = IR3Register('r', 1, 0), IR3Register('hr', 0, 0), IR3Register('hc', 0, 1)
  add = IR3Instruction('add.f', (destination,), (IR3Source(half), IR3Source(constant)))
  program = IR3Program((add, IR3Instruction('end', (), ())))
  for wave_size in (64, 128):
    for merged in (True, False):
      for demotion in (False, True):
        # hc0.y: packed high half 2.0, or demoted full constant 4.0.
        wave = make_batch(1, RegisterLayout(wave_size, merged, demotion), constants=(0x40000000, 0x40800000))
        wave.write_register(half, 0, 0x3c00)  # 1.0
        program.execute(wave)
        assert wave.read_register(destination, 0) == (0x40a00000 if demotion else 0x40400000)  # 5.0 or 3.0


@pytest.mark.parametrize('mergedregs', [False, True])
def test_repeat_failure_preserves_completed_memory_access(mergedregs):
  memory = Buffer('CPU', 4, dtypes.uint8).ensure_allocated()
  memory.as_memoryview(allow_zero_copy=True).cast('I')[0] = 17
  wave = make_batch(1, RegisterLayout(64, mergedregs))
  address, destination, later = IR3Register('r', 0, 0), IR3Register('r', 60, 3), IR3Register('r', 1, 0)
  wave.write_register(address, 0, 0)
  wave.write_register(destination, 0, 99)
  wave.write_register(later, 0, 88)
  program = IR3Program((IR3Instruction('ldl', (destination,), (IR3Source(address),), fields={'REPEAT': 1, 'TYPE': mesa.TYPE_U32, 'OFF': 0,
    'SIZE': 1}), IR3Instruction('mov-immed', (later,), (IR3Source(7),), fields={'SRC_TYPE': mesa.TYPE_U32, 'DST_TYPE': mesa.TYPE_U32}),
      IR3Instruction('end', (), ())))
  wave.local_memory = memory
  with pytest.raises(ValueError, match='invalid r register number 61') as error: program.execute(wave)
  assert error.value.__notes__ == ['IR3 ldl at PC 0']
  assert wave.waves[0].pc == 0 and not wave.waves[0].done
  assert wave.read_register(destination, 0) == 17
  assert wave.read_register(later, 0) == 88


@pytest.mark.parametrize('mergedregs', [False, True])
@pytest.mark.parametrize('demotion', [False, True])
def test_repeat_failure_preserves_completed_half_constant_read(mergedregs, demotion):
  # 1.0 in the last half constant.
  wave = make_batch(1, RegisterLayout(64, mergedregs, demotion), constants=(0,) * 1023 + (0x3f800000 if demotion else 0x3c000000,))
  source, destination = IR3Register('hc', 255 if demotion else 511, 3), IR3Register('hr', 0, 0)
  wave.write_register(destination.offset(1), 0, 0xdead)
  instruction = IR3Instruction('add.f', (destination,), (IR3Source(source, repeat=True), IR3Source(2.0)), fields={'REPEAT': 1, 'FULL': False})
  program = IR3Program((instruction, IR3Instruction('end', (), ())))
  with pytest.raises(ValueError, match='invalid hc register number') as error: program.execute(wave)
  assert error.value.__notes__ == ['IR3 add.f at PC 0']
  assert wave.waves[0].pc == 0 and not wave.waves[0].done
  assert wave.read_register(destination, 0) == 0x4200  # 3.0, from the completed first repeat
  assert wave.read_register(destination.offset(1), 0) == 0xdead


@pytest.mark.parametrize('invalid_source', [False, True])
def test_repeat_does_not_normalize_invalid_original_register(invalid_source):
  wave = make_batch(1, RegisterLayout(64))
  invalid, valid = IR3Register('r', 0, 4), IR3Register('r', 1, 0)
  wave.write_register(valid, 0, 17)
  instruction = IR3Instruction('add.u', (valid if invalid_source else invalid,),
    (IR3Source(invalid if invalid_source else valid, repeat=True), IR3Source(1)), fields={'REPEAT': 1})
  with pytest.raises(ValueError, match='invalid register component 4'):
    IR3Program((instruction, IR3Instruction('end', (), ()))).execute(wave)
  assert wave.read_register(valid, 0) == 17


@pytest.mark.parametrize('invalid', ['target', 'predicate'])
def test_failed_branch_preserves_state(invalid):
  wave = make_batch(2, RegisterLayout(64))
  predicate = IR3Register('r' if invalid == 'predicate' else 'p', 0, 0)
  for fiber in range(2): wave.write_register(predicate, fiber, fiber)
  program = IR3Program((IR3Instruction('br', (), (IR3Source(predicate), IR3Source(99 if invalid == 'target' else 1))), IR3Instruction('end', (), ())))
  before = wave.waves[0].pc, wave.waves[0].active_bits, dict(wave.waves[0].parked), wave.waves[0].predicate_bits
  registers = {name: bytes(view) for name, view in wave._views.items()}
  for _ in range(2):
    with pytest.raises(ValueError, match='target|predicate'): program.execute(wave)
    assert (wave.waves[0].pc, wave.waves[0].active_bits, wave.waves[0].parked, wave.waves[0].predicate_bits) == before
    assert {name: bytes(view) for name, view in wave._views.items()} == registers


def test_warm_branch_validates_target_before_calling(monkeypatch):
  wave = make_batch(2, RegisterLayout(64))
  predicate = IR3Register('p', 0, 0)
  for fiber in range(2): wave.write_register(predicate, fiber, 1)
  program = IR3Program((IR3Instruction('br', (), (IR3Source(predicate), IR3Source(1))), IR3Instruction('end', (), ())))
  program.execute(wave)
  wave.waves[0].pc, wave.waves[0].done = 0, False
  def invalid_target(*args): raise ValueError('target rejected on warm execution')
  monkeypatch.setattr(wave.waves[0], 'target', invalid_target)
  with pytest.raises(ValueError, match='target rejected'): program.execute(wave)
  assert wave.waves[0].pc == 0 and not wave.waves[0].done and wave.waves[0].active_bits == 3 and not wave.waves[0].parked


def test_warm_program_restores_parked_lanes_at_join(monkeypatch):
  wave = make_batch(2, RegisterLayout(64))
  value = IR3Register('r', 0, 0)
  wave.write_fibers(value, array('I', [0, 0]))
  instructions = [IR3Instruction('nop', (), ())] * 1024
  instructions[0] = IR3Instruction('add.u', (value,), (IR3Source(value), IR3Source(10)))
  instructions[512] = IR3Instruction('add.u', (value,), (IR3Source(value), IR3Source(100)), fields={'JP': True})
  program = IR3Program((*instructions, IR3Instruction('end', (), ())))
  program.execute(wave)
  assert [wave.read_register(value, fiber) for fiber in range(2)] == [110, 110]
  wave.write_fibers(value, array('I', [0, 0]))
  wave.waves[0].pc, wave.waves[0].done, wave.waves[0].active_bits = 0, False, 1
  wave.waves[0]._park(512, 2)
  program.execute(wave)
  assert [wave.read_register(value, fiber) for fiber in range(2)] == [110, 100]
  assert wave.waves[0].active_bits == 3 and not wave.waves[0].parked and wave.waves[0].done


@pytest.mark.parametrize('mergedregs', [False, True])
def test_program_reads_changed_registers_and_active_mask(mergedregs, monkeypatch):
  source, destination = IR3Register('r', 0, 0), IR3Register('r', 1, 0)
  wave = make_batch(2, RegisterLayout(64, mergedregs))
  wave.write_fibers(source, array('I', [10, 20]))
  program = IR3Program((IR3Instruction('add.u', (destination,), (IR3Source(source), IR3Source(1))), IR3Instruction('end', (), ())))
  program.execute(wave)
  wave.write_fibers(source, array('I', [30, 40]))
  wave.waves[0].active_bits, wave.waves[0].pc, wave.waves[0].done = 0b10, 0, False
  program.execute(wave)
  assert [wave.read_register(destination, fiber) for fiber in range(2)] == [11, 41]


@pytest.mark.parametrize('mergedregs', [False, True])
@pytest.mark.parametrize('wave_size', [64, 128])
def test_long_backward_loop_preserves_inactive_lanes(mergedregs, wave_size, monkeypatch):
  counter, predicate = IR3Register('r', 0, 0), IR3Register('p', 0, 0)
  wave = make_batch(wave_size, RegisterLayout(wave_size, mergedregs))
  wave.waves[0].active_bits = 1 | (1 << (wave_size - 1))
  wave.write_fibers(counter, array('I', [77] * wave_size))
  program = IR3Program((IR3Instruction('mov-immed', (counter,), (IR3Source(0),), fields={'SRC_TYPE': mesa.TYPE_U32, 'DST_TYPE': mesa.TYPE_U32}),
    IR3Instruction('add.u', (counter,), (IR3Source(counter), IR3Source(1)), fields={'JP': True}), IR3Instruction('cmps.u', (predicate,),
      (IR3Source(counter), IR3Source(1000)), fields={'COND': 0}), IR3Instruction('br', (), (IR3Source(predicate), IR3Source(-2))),
        IR3Instruction('end', (), ())))
  program.execute(wave)
  wave.waves[0].pc, wave.waves[0].done = 0, False
  program.execute(wave)
  assert [wave.read_register(counter, fiber) for fiber in range(wave_size)] == [1000] + [77] * (wave_size - 2) + [1000]
  assert wave.waves[0].pc == len(program.instructions) and wave.waves[0].done and not wave.waves[0].parked


@pytest.mark.parametrize('wave_size', [64, 128])
@pytest.mark.parametrize('mergedregs', [False, True])
def test_warm_predication_reads_changed_predicates_and_masks(wave_size, mergedregs, monkeypatch):
  wave = make_batch(wave_size - 1, RegisterLayout(wave_size, mergedregs))
  predicate, destination = IR3Register('p', 0, 0), IR3Register('r', 1, 0)
  program = IR3Program((IR3Instruction('predt', (), ()), IR3Instruction('mov-immed', (destination,), (IR3Source(7),),
    fields={'SRC_TYPE': mesa.TYPE_U32, 'DST_TYPE': mesa.TYPE_U32}), IR3Instruction('predf', (), ()), IR3Instruction('mov-immed', (destination,),
      (IR3Source(8),), fields={'SRC_TYPE': mesa.TYPE_U32, 'DST_TYPE': mesa.TYPE_U32}), IR3Instruction('prede', (), ()), IR3Instruction('add.u',
        (destination,), (IR3Source(destination), IR3Source(1))), IR3Instruction('end', (), ())))
  for phase in range(2):
    wave.waves[0].pc, wave.waves[0].done = 0, False
    wave.waves[0].active_bits = sum(1 << fiber for fiber in range(wave.fiber_count) if fiber % 3 != phase)
    for fiber in range(wave.fiber_count): wave.write_register(predicate, fiber, (fiber + phase) % 2)
    wave.write_fibers(destination, array('I', [99] * wave.fiber_count))
    program.execute(wave)
    assert [wave.read_register(destination, fiber) for fiber in range(wave.fiber_count)] == [
      (8 if (fiber + phase) % 2 else 9) if fiber % 3 != phase else 99 for fiber in range(wave.fiber_count)]
    assert wave.enabled_bits == wave.waves[0].active_bits


@pytest.mark.parametrize('wave_size', [64, 128])
def test_predication_snapshot_survives_join_and_live_predicate_write(wave_size):
  # Mesa ir3-cat0.xml: predt samples all fibers' p0.x; (jp) keeps the predication mode.
  wave = make_batch(4, RegisterLayout(wave_size))
  source, destination = IR3Register('r', 0, 0), IR3Register('r', 1, 0)
  predicate, branch_predicate = IR3Register('p', 0, 0), IR3Register('p', 0, 1)
  wave.write_fibers(source, array('I', [0, 1, 2, 3]))
  wave.write_fibers(destination, array('I', [0, 0, 0, 0]))
  program = IR3Program((
    IR3Instruction('cmps.u', (branch_predicate,), (IR3Source(source), IR3Source(2)), fields={'COND': 0}),
    IR3Instruction('and.b', (predicate,), (IR3Source(source), IR3Source(1))),
    IR3Instruction('br', (), (IR3Source(branch_predicate), IR3Source(2))),
    IR3Instruction('predt', (), ()),  # Lane 1 is parked but must be included in the saved filter.
    IR3Instruction('and.b', (predicate,), (IR3Source(source), IR3Source(0)), fields={'JP': True}),
    IR3Instruction('add.u', (destination,), (IR3Source(destination), IR3Source(10))),
    IR3Instruction('predf', (), ()),  # Read the now-zero live predicates, not the earlier snapshot.
    IR3Instruction('add.u', (destination,), (IR3Source(destination), IR3Source(1))),
    IR3Instruction('prede', (), ()), IR3Instruction('end', (), ()),
  ))
  program.execute(wave)
  assert [wave.read_register(destination, lane) for lane in range(4)] == [1, 11, 1, 11]
  assert wave.predicate_mask(predicate) == 0
  assert wave.waves[0].done and not wave.waves[0].parked


@pytest.mark.parametrize('fail_group', [None, 0, 2])
@pytest.mark.parametrize('local_size', [(65, 1, 1), (5, 13, 1)])
def test_sequential_dispatch_reuses_storage_and_validator(fail_group, local_size, monkeypatch):
  monkeypatch.setattr('test.mockgpu.qcom.emu._EXECUTION_BATCH_LANES', 1)
  backing = Buffer('CPU', 4 * 128 * 16, dtypes.uint8).ensure_allocated()
  address, owner = backing._buf, threading.get_ident()
  events: list[tuple[int, int, int]] = []
  seen: list[tuple[int, tuple[int, ...], int]] = []
  def check_range(start, size):
    assert threading.get_ident() == owner
    assert address <= start and start + size <= address + backing.size
  dispatch = Dispatch(
    Shader(
      code=b'',
      layout=RegisterLayout(64),
      local_id_register=0,
      workgroup_id_register=1,
      private_memory=PrivateMemory(address, 4, backing.size, True),
    ), (2, 2, 2), local_size)
  dispatch.__dict__['program'] = IR3Program((IR3Instruction('end', (), ()),))
  def execute(program, batch):
    local_memory = batch.local_memory
    assert batch.check_range is check_range and threading.get_ident() == owner
    assert program is dispatch.program
    storage = (id(batch), tuple(id(buffer) for buffer in batch.buffers.values()), id(local_memory))
    if seen: assert storage == seen[0]
    raw = local_memory.as_memoryview(allow_zero_copy=True)
    assert bytes(raw) == bytes(local_memory.nbytes)
    raw[:] = b'\xa5' * local_memory.nbytes
    seen.append(storage)
    group_id = tuple(batch.read_register(IR3Register('r', 1, component), 0) for component in range(3))
    events.append(group_id)
    assert [wave.first for wave in batch.waves] == [0, 64]
    assert batch.private_memory is dispatch.shader.private_memory
    batch.check_range(address, 4)
    assert batch.enabled_bits == (1 << batch.fiber_count) - 1
    for wave in batch.waves:
      assert wave.pc == 0 and not wave.done and not wave.parked
      assert wave.active_bits == (1 << wave.fiber_count) - 1
      for fiber in range(wave.fiber_count):
        lane = wave.first + fiber
        assert tuple(batch.read_register(IR3Register('r', 0, component), lane) for component in range(3)) == (
          lane % local_size[0], lane // local_size[0], 0)
        assert tuple(batch.read_register(IR3Register('r', 1, component), lane) for component in range(3)) == group_id
      # Leave control state and launch IDs dirty; the next group must restore them.
      wave.pc, wave.done, wave.active_bits = 17, True, 0
      wave._park(7, 1)
      wave.predicate_bits = 0
    for register in (0, 1):
      for component in range(3):
        batch.write_fibers(IR3Register('r', register, component), array('I', [99] * batch.fiber_count))
    if len(seen) - 1 == fail_group: raise ValueError('group failure')
  monkeypatch.setattr(IR3Program, 'execute', execute)
  if fail_group is None: dispatch.execute(check_range)
  else:
    with pytest.raises(ValueError, match='group failure'): dispatch.execute(check_range)
  expected = [(x, y, z) for z in range(2) for y in range(2) for x in range(2)]
  if fail_group is not None: expected = expected[:fail_group + 1]
  assert events == expected


@pytest.mark.parametrize('per_wave', [False, True])
def test_sequential_private_memory_outputs(per_wave):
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
  def check_range(start, count):
    if not any(low <= start and start + count <= high for low, high in ranges): raise ValueError('unmapped memory')
  dispatch.execute(check_range)
  assert list(words) == list(range(groups * size))
  assert bytes(backing.as_memoryview(allow_zero_copy=True)[-8:]) == b'canaries'

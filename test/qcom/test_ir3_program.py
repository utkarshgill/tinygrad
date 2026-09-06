import struct
from array import array

import pytest

from tinygrad import dtypes
from tinygrad.device import Buffer
from test.mockgpu.qcom import emu
from test.mockgpu.qcom.emu import IR3Program, PrivateMemory, RegisterLayout, WaveState
from test.qcom.test_emu import execute_instruction
from test.mockgpu.qcom.ir3 import IR3Instruction, IR3Register, IR3Source, MemoryOperands


def f32_bits(value: float) -> int:
  return struct.unpack('<I', struct.pack('<f', value))[0]


def f16_bits(value: float) -> int:
  return struct.unpack('<H', struct.pack('<e', value))[0]


@pytest.mark.parametrize('mergedregs', [False, True])
@pytest.mark.parametrize('invalid_fiber', [None, 0, 1])
def test_checked_global_block(mergedregs, invalid_fiber, monkeypatch):
  memory = Buffer('CPU', 16, dtypes.uint8).ensure_allocated()
  words = memory.as_memoryview(force_zero_copy=True).cast('I')
  words[:] = array('I', [7, 8, 99, 99])
  wave = WaveState(2, RegisterLayout(64, mergedregs=mergedregs))
  wave.memory_ranges = Buffer('CPU', 2, dtypes.uint64).ensure_allocated()
  pointer = memory._buf.va_addr
  wave.memory_ranges.as_memoryview(force_zero_copy=True).cast('Q')[:] = array('Q', [pointer, pointer + 16])
  address, value, result = (IR3Register('r', n, 0) for n in range(3))
  for fiber in range(2):
    ptr = 0 if fiber == invalid_fiber else pointer + fiber * 4
    wave.write_register(address, fiber, ptr & 0xffffffff)
    wave.write_register(IR3Register('r', 0, 1), fiber, ptr >> 32)
    wave.write_register(value, fiber, 55)
    wave.write_register(result, fiber, 66)
  program = IR3Program((
    IR3Instruction(6, 'ldg.u32', (value,), (), memory=MemoryOperands(address, None, 0, 1, 4)),
    IR3Instruction(0, 'nop', (), ()),
    IR3Instruction(2, 'add.u', (value,), (IR3Source(value), IR3Source(1))),
    IR3Instruction(6, 'stg.u32', (), (), memory=MemoryOperands(address, value, 8, 1, 4)),
    IR3Instruction(6, 'ldg.u32', (result,), (), memory=MemoryOperands(address, None, 8, 1, 4)),
    IR3Instruction(0, 'end', (), ()),
  ))
  calls = []
  run = emu._run_runner
  def counted(*args):
    calls.append(args[0])
    return run(*args)
  monkeypatch.setattr(emu, '_run_runner', counted)
  if invalid_fiber is None:
    program.execute(wave)
    assert list(words) == [7, 8, 8, 9]
    assert [wave.read_register(result, f) for f in range(2)] == [8, 9]
  else:
    with pytest.raises(ValueError, match=f'PC 0, fiber {invalid_fiber}'): program.execute(wave)
    assert wave.pc == 0
    assert list(words) == [7, 8, 99, 99]
    assert [wave.read_register(value, f) for f in range(2)] == [55, 55]
    assert [wave.read_register(result, f) for f in range(2)] == [66, 66]
  assert len(calls) == 1
  assert len(program.compiled_blocks) == 1


@pytest.mark.parametrize('mergedregs', [False, True])
def test_checked_block_fault_preserves_prior_effects(mergedregs):
  memory = Buffer('CPU', 16, dtypes.uint8).ensure_allocated()
  words = memory.as_memoryview(force_zero_copy=True).cast('I')
  words[:] = array('I', [1, 2, 3, 4])
  pointer = memory._buf.va_addr
  wave = WaveState(2, RegisterLayout(64, mergedregs=mergedregs))
  # Two adjacent allocations must not be treated as one for a crossing access.
  wave.memory_ranges = Buffer('CPU', 4, dtypes.uint64).ensure_allocated()
  wave.memory_ranges.as_memoryview(force_zero_copy=True).cast('Q')[:] = array('Q', [pointer, pointer + 8, pointer + 8, pointer + 16])
  address, value, later = (IR3Register('r', n, 0) for n in range(3))
  for fiber in range(2):
    ptr = pointer + fiber * 8
    wave.write_register(address, fiber, ptr & 0xffffffff)
    wave.write_register(IR3Register('r', 0, 1), fiber, ptr >> 32)
    wave.write_register(value, fiber, 77)
    wave.write_register(later, fiber, 88)
  program = IR3Program((
    IR3Instruction(1, 'mov.u32u32', (value,), (IR3Source(9),)),
    IR3Instruction(6, 'stg.u32', (), (), memory=MemoryOperands(address, value, 4, 2, 4)),
    IR3Instruction(1, 'mov.u32u32', (later,), (IR3Source(10),)),
    IR3Instruction(0, 'end', (), ()),
  ))
  # Fiber zero always crosses the first allocation's end: the whole store must fail.
  with pytest.raises(ValueError, match='PC 1'): program.execute(wave)
  assert wave.pc == 1
  assert list(words) == [1, 2, 3, 4]
  assert [wave.read_register(value, f) for f in range(2)] == [9, 9]
  assert [wave.read_register(later, f) for f in range(2)] == [88, 88]


@pytest.mark.parametrize('mergedregs', [False, True])
@pytest.mark.parametrize('padding', [0, 1, 2])
def test_checked_address_boundaries_and_inactive_fibers(mergedregs, padding):
  memory = Buffer('CPU', 16, dtypes.uint8).ensure_allocated()
  memory.as_memoryview(force_zero_copy=True).cast('I')[:] = array('I', [7, 8, 9, 10])
  pointer = memory._buf.va_addr
  entries = [pointer, pointer + 8, pointer + 12, pointer + 16] + [2**64 - 1, 0] * padding
  ranges = Buffer('CPU', len(entries), dtypes.uint64).ensure_allocated()
  ranges.as_memoryview(force_zero_copy=True).cast('Q')[:] = array('Q', entries)
  address, value = IR3Register('r', 0, 0), IR3Register('r', 1, 0)
  for offset in (-4, 0, 4):
    program = IR3Program((IR3Instruction(6, 'ldg.u32', (value,), (), memory=MemoryOperands(address, None, offset, 1, 4)),
                          IR3Instruction(0, 'end', (), ())))
    for ptr in (0, 2**64 - 1, pointer - 1, pointer, pointer + 4, pointer + 8, pointer + 12, pointer + 16):
      for active in (True, False):
        wave = WaveState(2, RegisterLayout(64, mergedregs=mergedregs))
        wave.memory_ranges = ranges
        wave.set_active([False, active])
        for fiber in range(2):
          wave.write_register(address, fiber, ptr & 0xffffffff)
          wave.write_register(IR3Register('r', 0, 1), fiber, ptr >> 32)
          wave.write_register(value, fiber, 99)
        start = ptr + offset
        valid = pointer <= start and start + 4 <= pointer + 8 or pointer + 12 <= start and start + 4 <= pointer + 16
        if active and not valid:
          with pytest.raises(ValueError, match='PC 0, fiber 1'): program.execute(wave)
          assert wave.read_register(value, 1) == 99
        else:
          program.execute(wave)
          expected = int.from_bytes(bytes(memory.as_memoryview()[start-pointer:start-pointer+4]), 'little') if active else 99
          assert wave.read_register(value, 1) == expected
        assert wave.read_register(value, 0) == 99
    assert len(program.compiled_blocks) == 1


@pytest.mark.parametrize('mergedregs', [False, True])
@pytest.mark.parametrize('fiber_count', [1, 3, 65, 128])
def test_bulk_fiber_write_matches_scalar_writes(mergedregs, fiber_count):
  layout = RegisterLayout(128, mergedregs=mergedregs)
  bulk, scalar = WaveState(fiber_count, layout), WaveState(fiber_count, layout)
  for wave in (bulk, scalar):
    for kind in wave._views:
      view = wave._views[kind].cast('B')
      view[:] = bytes([0xaa]) * len(view)
  register = IR3Register('r', 3, 2)
  values = array('I', ((0xffffffff, 0x12345678, 0x80000000)[i % 3] for i in range(fiber_count)))
  bulk.write_fibers(register, values)
  for fiber, value in enumerate(values): scalar.write_register(register, fiber, value)
  assert {kind: bytes(view) for kind, view in bulk._views.items()} == {kind: bytes(view) for kind, view in scalar._views.items()}


def test_jump_updates_control_state(monkeypatch):
  class NextInstruction(Exception): pass
  high = 1 << 127
  # Current PC, target, active mask, parked masks -> next PC, active mask, parked masks.
  cases = (
    (2, 7, 1, {}, 7, 1, {}),
    (2, 7, 1, {4: high}, 4, high, {7: 1}),
    (2, 7, 1, {6: 2, 4: high}, 4, high, {6: 2, 7: 1}),
    (2, 7, 1, {4: high, 7: 2}, 4, high, {7: 3}),
    (2, 7, 1, {2: high, 7: 2}, 7, 1, {2: high, 7: 2}),
    (6, 2, 1, {4: high}, 2, 1, {4: high}),
    (2, 2, 1, {4: high}, 2, 1, {4: high}),
    (2, 7, 0, {4: high}, 4, high, {}),
  )
  wave = WaveState(128, RegisterLayout(128))
  wave.reserve_control(8)
  for pc, target, active, parked, expected_pc, expected_active, expected_parked in cases:
    wave._control.cast('B')[:] = bytes(wave.control_buf.nbytes)
    wave.pc = pc
    wave.set_active([bool(active >> fiber & 1) for fiber in range(128)])
    for resume, mask in parked.items(): wave._park(resume, [bool(mask >> fiber & 1) for fiber in range(128)])

    instructions = [IR3Instruction(0, 'nop', (), ()) for _ in range(8)]
    instructions[pc] = IR3Instruction(0, 'jump', (), (IR3Source(target - pc),))
    entered = False
    def enter(instruction):
      nonlocal entered
      if entered: raise NextInstruction
      entered = True
      WaveState.enter(wave, instruction)
    monkeypatch.setattr(wave, 'enter', enter)
    with pytest.raises(NextInstruction): IR3Program(instructions).execute(wave)

    assert wave.pc == expected_pc
    assert wave.active == [bool(expected_active >> fiber & 1) for fiber in range(128)]
    assert dict(wave.parked) == {resume: [bool(mask >> fiber & 1) for fiber in range(128)] for resume, mask in expected_parked.items()}
    assert wave._control[emu._CONTROL_PENDING] == len(expected_parked)


@pytest.mark.parametrize('fiber_count', [4, 64, 128])
def test_branch_changes_masks_only_on_divergence(fiber_count, monkeypatch):
  masks = ([False] * fiber_count, [True] * fiber_count,
           [fiber % 2 == 0 for fiber in range(fiber_count)], [fiber == fiber_count - 1 for fiber in range(fiber_count)])
  for active in masks:
    for condition in masks:
      wave = WaveState(fiber_count, RegisterLayout(128))
      wave.reserve_control(8)
      wave.pc = 2
      wave.set_active(list(active))
      taken = [enabled and branch for enabled, branch in zip(active, condition)]
      fallthrough = [enabled and not branch for enabled, branch in zip(active, condition)]
      divergent = any(taken) and any(fallthrough)
      writes = []
      write_mask = wave._write_mask
      def record_write(offset, mask):
        writes.append(offset)
        write_mask(offset, mask)
      monkeypatch.setattr(wave, '_write_mask', record_write)
      assert wave.branch(7, list(condition)) == (7 if any(taken) and not divergent else 3)
      assert wave.active == (fallthrough if divergent else list(active))
      assert wave.parked == ([(7, taken)] if divergent else [])
      if not divergent: assert writes == []


@pytest.mark.parametrize('offset', [-1, 2])
def test_invalid_jump_keeps_pc_and_masks(offset):
  wave = WaveState(2, RegisterLayout(64))
  instructions = [IR3Instruction(0, 'jump', (), (IR3Source(offset),)), IR3Instruction(0, 'end', (), ())]
  before = wave.pc, wave.active, wave.parked
  with pytest.raises(ValueError, match='outside the shader'): IR3Program(instructions).execute(wave)
  assert (wave.pc, wave.active, wave.parked) == before


def test_cached_block_still_checks_current_memory_address():
  address, destination = IR3Register('r', 0, 0), IR3Register('r', 1, 0)
  program = IR3Program((
    IR3Instruction(6, 'ldl.u32', (destination,), (), memory=MemoryOperands(address, None, 0, 1, 4)),
    IR3Instruction(0, 'end', (), ()),
  ))
  memory = Buffer('CPU', 4, dtypes.uint8).ensure_allocated()
  memory.as_memoryview(force_zero_copy=True)[:] = bytes((7, 0, 0, 0))
  for offset in (0, 4):
    wave = WaveState(1, RegisterLayout(64))
    wave.write_register(address, 0, offset)
    wave.write_register(destination, 0, 99)
    if offset == 0:
      program.execute(wave, memory)
      assert wave.read_register(destination, 0) == 7
    else:
      with pytest.raises(ValueError, match='outside local memory'): program.execute(wave, memory)
      assert wave.pc == 0
      assert wave.read_register(destination, 0) == 99
    assert len(program.compiled_blocks) == 1


def test_failed_instruction_keeps_its_pc():
  wave = WaveState(1, RegisterLayout(64))
  program = IR3Program([IR3Instruction(0, 'nop', (), ()), IR3Instruction(0, 'unsupported', (), ())])
  with pytest.raises(NotImplementedError): program.execute(wave)
  assert wave.pc == 1


@pytest.mark.parametrize('fiber_count,wave_size', [(3, 64), (64, 64), (65, 128), (128, 128)])
def test_prepared_mask_tracks_control_and_predicate_changes(fiber_count, wave_size):
  wave = WaveState(fiber_count, RegisterLayout(wave_size))
  def check():
    expected = tuple(wave.enabled_mask())
    prepared = wave.prepare_mask()
    assert prepared == expected
    assert bytes(wave._active) == bytes(expected) + bytes(wave_size - fiber_count)
    assert wave.prepare_mask() is prepared
  check()
  wave.set_active([fiber % 2 == 0 for fiber in range(fiber_count)])
  check()
  wave.predicate_mask = [True] * fiber_count
  check()
  wave.predicate_mask[-1] = False
  check()
  wave.predicate_inverted = True
  check()
  wave.end_predicate()
  check()
  wave.reserve_control(2)
  wave._park(1, [True] * fiber_count)
  wave.pc = 1
  wave.enter(IR3Instruction(0, 'nop', (), (), jp=True))
  check()


def test_barrier_reports_current_pc_and_resumes_at_next_instruction():
  wave = WaveState(1, RegisterLayout(64))
  program = IR3Program([IR3Instruction(7, 'bar.g', (), ()), IR3Instruction(0, 'end', (), ())])
  assert program.execute(wave, stop_at_barrier=True) == 0
  assert wave.pc == 1 and not wave.done
  assert program.execute(wave, stop_at_barrier=True) is None
  assert wave.pc == 2 and wave.done


def test_growing_control_storage_preserves_wave_state():
  wave = WaveState(128, RegisterLayout(128))
  wave.pc = 3
  wave.set_active([fiber == 127 for fiber in range(128)])
  wave._park(4, [fiber == 0 for fiber in range(128)])
  before = wave.pc, wave.active, wave.parked
  wave.reserve_control(20)
  assert (wave.pc, wave.active, wave.parked) == before
  assert wave._control[emu._CONTROL_PENDING] == 1


def execute_stepwise(wave: WaveState, instructions: list[IR3Instruction]):
  while wave.pc < len(instructions):
    instruction = instructions[wave.pc]
    wave.enter(instruction)
    if instruction.name == 'end':
      wave.done = True
      wave.pc += 1
      return
    execute_instruction(wave, instruction)
    wave.pc += 1
  raise AssertionError('instruction stream has no end')


def register_values(wave: WaveState, registers: tuple[IR3Register, ...]) -> tuple[tuple[int, ...], ...]:
  return tuple(tuple(wave.read_register(register, fiber) for fiber in range(wave.fiber_count)) for register in registers)


def run_pair(instructions: list[IR3Instruction], setup, observed: tuple[IR3Register, ...], mergedregs: bool,
             fiber_count: int = 3) -> WaveState:
  layout = RegisterLayout(64, mergedregs=mergedregs)
  stepwise, batched = WaveState(fiber_count, layout), WaveState(fiber_count, layout)
  setup(stepwise)
  setup(batched)
  execute_stepwise(stepwise, instructions)
  IR3Program(instructions).execute(batched)
  assert register_values(batched, observed) == register_values(stepwise, observed)
  return batched


@pytest.mark.parametrize('mergedregs', [False, True])
def test_program_batches_dependent_writes(mergedregs):
  dst, left, right, increment = (IR3Register('r', number, 0) for number in range(4))
  instructions = [
    IR3Instruction(2, 'add.u', (dst,), (IR3Source(left), IR3Source(right)), src_half=False, dst_half=False),
    IR3Instruction(2, 'add.u', (dst,), (IR3Source(dst), IR3Source(increment)), src_half=False, dst_half=False),
    IR3Instruction(0, 'end', (), ()),
  ]

  def setup(wave):
    for fiber in range(wave.fiber_count):
      wave.write_register(left, fiber, 10 + fiber)
      wave.write_register(right, fiber, 20 + fiber)
      wave.write_register(increment, fiber, 30 + fiber)

  wave = run_pair(instructions, setup, (dst,), mergedregs)
  assert [wave.read_register(dst, fiber) for fiber in range(3)] == [60, 63, 66]


@pytest.mark.parametrize('mergedregs', [False, True])
def test_block_preserves_writes_to_unrelated_banks(mergedregs):
  full, half, predicate = IR3Register('r', 0, 0), IR3Register('hr', 2, 0), IR3Register('p', 0, 0)
  instructions = [
    IR3Instruction(1, 'mov.u32u32', (full,), (IR3Source(5),)),
    IR3Instruction(1, 'mov.u16u16', (half,), (IR3Source(7),)),
    IR3Instruction(2, 'or.b', (predicate,), (IR3Source(0), IR3Source(1))),
    IR3Instruction(0, 'end', (), ()),
  ]
  wave = run_pair(instructions, lambda wave: None, (full, half, predicate), mergedregs)
  assert register_values(wave, (full, half, predicate)) == ((5, 5, 5), (7, 7, 7), (1, 1, 1))


@pytest.mark.parametrize('mergedregs', [False, True])
def test_program_batches_repeat_aliasing(mergedregs):
  dst, repeated = IR3Register('r', 0, 0), IR3Register('r', 1, 0)
  instructions = [IR3Instruction(
    2, 'add.u', (dst,), (IR3Source(repeated, repeat=True), IR3Source(dst)),
    repeat=2, src_half=False, dst_half=False), IR3Instruction(0, 'end', (), ())]

  def setup(wave):
    for fiber in range(wave.fiber_count):
      wave.write_register(dst, fiber, 10)
      for component, value in enumerate((1, 2, 3)):
        wave.write_register(IR3Register('r', 1, component), fiber, value)

  observed = tuple(IR3Register('r', 0, component) for component in range(3))
  wave = run_pair(instructions, setup, observed, mergedregs, fiber_count=2)
  assert [wave.read_register(IR3Register('r', 0, component), 0) for component in range(3)] == [11, 13, 14]


@pytest.mark.parametrize('mergedregs', [False, True])
def test_program_batches_half_rounding_before_widening(mergedregs):
  destination = IR3Register('r', 0, 0)
  first, second = IR3Register('hr', 1, 0), IR3Register('hr', 2, 0)
  instructions = [
    IR3Instruction(2, 'add.f', (destination,), (IR3Source(first), IR3Source(second)), src_half=True, dst_half=False),
    IR3Instruction(0, 'end', (), ()),
  ]
  values = ((1.0, 2**-12), (1.5, 0.25), (-2.0, 0.5))

  def setup(wave):
    for fiber, (left, right) in enumerate(values):
      wave.write_register(first, fiber, f16_bits(left))
      wave.write_register(second, fiber, f16_bits(right))

  wave = run_pair(instructions, setup, (destination,), mergedregs)
  assert [wave.read_register(destination, fiber) for fiber in range(3)] == [f32_bits(value) for value in (1.0, 1.75, -1.5)]


@pytest.mark.parametrize('mergedregs', [False, True])
def test_program_batches_unfused_mad_with_intermediate_rounding(mergedregs):
  destination, left, right = (IR3Register('r', number, 0) for number in range(3))
  mad = IR3Instruction(
    3, 'mad.f32', (destination,), (IR3Source(left), IR3Source(right), IR3Source(destination)),
    src_half=False, dst_half=False)
  instructions = [mad, mad, IR3Instruction(0, 'end', (), ())]

  def setup(wave):
    for fiber in range(wave.fiber_count):
      wave.write_register(destination, fiber, f32_bits(-1.0))
      wave.write_register(left, fiber, 0x3f800001)
      wave.write_register(right, fiber, 0x3f7fffff)

  wave = run_pair(instructions, setup, (destination,), mergedregs)
  assert [wave.read_register(destination, fiber) for fiber in range(3)] == [f32_bits(1.0)] * 3


@pytest.mark.parametrize('mergedregs', [False, True])
def test_program_batches_parallel_swz_swap(mergedregs):
  first, second, destination = (IR3Register('r', number, 0) for number in range(3))
  instructions = [
    IR3Instruction(1, 'swz.u32u32', (first, second), (IR3Source(second), IR3Source(first))),
    IR3Instruction(2, 'add.u', (destination,), (IR3Source(first), IR3Source(second)), src_half=False, dst_half=False),
    IR3Instruction(0, 'end', (), ()),
  ]

  def setup(wave):
    for fiber in range(wave.fiber_count):
      wave.write_register(first, fiber, 7)
      wave.write_register(second, fiber, 11)

  wave = run_pair(instructions, setup, (first, second, destination), mergedregs)
  assert [wave.read_register(first, fiber) for fiber in range(3)] == [11] * 3
  assert [wave.read_register(second, fiber) for fiber in range(3)] == [7] * 3
  assert [wave.read_register(destination, fiber) for fiber in range(3)] == [18] * 3


@pytest.mark.parametrize('mergedregs', [False, True])
def test_program_batches_masked_lanes(mergedregs):
  destination, left, right = (IR3Register('r', number, 0) for number in range(3))
  instructions = [
    IR3Instruction(2, 'add.u', (destination,), (IR3Source(left), IR3Source(right)), src_half=False, dst_half=False),
    IR3Instruction(2, 'add.u', (destination,), (IR3Source(destination), IR3Source(1)), src_half=False, dst_half=False),
    IR3Instruction(0, 'end', (), ()),
  ]

  def setup(wave):
    for fiber, (left_value, right_value) in enumerate(((10, 1), (20, 2), (30, 3))):
      wave.write_register(destination, fiber, 0xdeadbeef)
      wave.write_register(left, fiber, left_value)
      wave.write_register(right, fiber, right_value)
    wave.set_active([True, False, True])

  wave = run_pair(instructions, setup, (destination,), mergedregs)
  assert [wave.read_register(destination, fiber) for fiber in range(3)] == [12, 0xdeadbeef, 34]


@pytest.mark.parametrize('mergedregs', [False, True])
def test_program_reuses_cached_block_across_waves(mergedregs):
  destination, source = IR3Register('r', 0, 0), IR3Register('r', 1, 0)
  constant = IR3Register('c', 0, 0)
  instructions = [
    IR3Instruction(2, 'add.u', (destination,), (IR3Source(source), IR3Source(constant)), src_half=False, dst_half=False),
    IR3Instruction(0, 'end', (), ()),
  ]
  layout = RegisterLayout(64, mergedregs=mergedregs)
  program = IR3Program(instructions)
  batched_waves = [WaveState(3, layout), WaveState(3, layout)]
  stepwise_waves = [WaveState(3, layout), WaveState(3, layout)]
  setups = [
    ((10, 20, 30), [True, False, True], 3, 0xaaaaaaaa),
    ((100, 200, 300), [False, True, True], 7, 0xbbbbbbbb),
  ]

  for wave, stepwise, (values, active, constant_value, sentinel) in zip(batched_waves, stepwise_waves, setups, strict=True):
    for fiber, value in enumerate(values):
      wave.write_register(source, fiber, value)
      stepwise.write_register(source, fiber, value)
      wave.write_register(destination, fiber, sentinel)
      stepwise.write_register(destination, fiber, sentinel)
    wave.load_c(constant, constant_value)
    stepwise.load_c(constant, constant_value)
    wave.set_active(active)
    stepwise.set_active(active)
    execute_stepwise(stepwise, instructions)

  for wave in batched_waves:
    program.execute(wave)

  for wave, stepwise in zip(batched_waves, stepwise_waves, strict=True):
    assert register_values(wave, (destination, source)) == register_values(stepwise, (destination, source))
  register_kind = layout.location(destination)[0]
  assert batched_waves[0].buffers[register_kind] is not batched_waves[1].buffers[register_kind]
  assert batched_waves[0].buffers['c'] is not batched_waves[1].buffers['c']
  assert len(program.compiled_blocks) == 1
  assert [batched_waves[0].read_register(destination, fiber) for fiber in range(3)] == [13, 0xaaaaaaaa, 33]
  assert [batched_waves[1].read_register(destination, fiber) for fiber in range(3)] == [0xbbbbbbbb, 207, 307]


@pytest.mark.parametrize('mergedregs', [False, True])
def test_program_binds_current_local_memory_and_mask(mergedregs):
  address, loaded, result = (IR3Register('r', number, 0) for number in range(3))
  program = IR3Program((
    IR3Instruction(6, 'ldl.u32', (loaded,), (), memory=MemoryOperands(address, None, 0, 1, 4)),
    IR3Instruction(2, 'add.u', (result,), (IR3Source(loaded), IR3Source(1))),
    IR3Instruction(0, 'end', (), ()),
  ))
  waves = []
  for values, addresses, active in (((7, 9), (0, 4), (True, False)), ((41, 99), (4, 0), (False, True))):
    memory = Buffer('CPU', 8, dtypes.uint8).ensure_allocated()
    memory.as_memoryview(force_zero_copy=True)[:] = struct.pack('<II', *values)
    wave = WaveState(2, RegisterLayout(64, mergedregs=mergedregs))
    for fiber, offset in enumerate(addresses):
      wave.write_register(address, fiber, offset)
      wave.write_register(result, fiber, 0xdeadbeef)
    wave.set_active(list(active))
    program.execute(wave, memory)
    waves.append(wave)
  assert [[wave.read_register(result, fiber) for fiber in range(2)] for wave in waves] == [
    [8, 0xdeadbeef], [0xdeadbeef, 42]]


@pytest.mark.parametrize('batched', [False, True])
@pytest.mark.parametrize('first_float', [False, True])
def test_instruction_cache_distinguishes_integer_and_float_immediates(batched, first_float):
  destination = IR3Register('r', 0, 0)
  integer = IR3Instruction(
    2, 'add.f', (destination,), (IR3Source(1), IR3Source(0.0)), src_half=False, dst_half=False)
  floating = IR3Instruction(
    2, 'add.f', (destination,), (IR3Source(1.0), IR3Source(0.0)), src_half=False, dst_half=False)
  order = (floating, integer) if first_float else (integer, floating)
  expected = (0x3f800000, 0x00000001) if first_float else (0x00000001, 0x3f800000)

  results = []
  for instruction in order:
    wave = WaveState(1, RegisterLayout(64))
    if batched:
      IR3Program((instruction, IR3Instruction(0, 'end', (), ()))).execute(wave)
    else:
      execute_instruction(wave, instruction)
    results.append(wave.read_register(destination, 0))
  assert tuple(results) == expected


@pytest.mark.parametrize('batched', [False, True])
@pytest.mark.parametrize('first_negative', [False, True])
def test_instruction_cache_distinguishes_signed_zero_immediates(batched, first_negative):
  destination = IR3Register('r', 0, 0)
  positive = IR3Instruction(
    2, 'max.f', (destination,), (IR3Source(0.0), IR3Source(-0.0)), src_half=False, dst_half=False)
  negative = IR3Instruction(
    2, 'max.f', (destination,), (IR3Source(-0.0), IR3Source(-0.0)), src_half=False, dst_half=False)
  order = (negative, positive) if first_negative else (positive, negative)
  expected = (0x80000000, 0x00000000) if first_negative else (0x00000000, 0x80000000)

  results = []
  for instruction in order:
    wave = WaveState(1, RegisterLayout(64))
    if batched:
      IR3Program((instruction, IR3Instruction(0, 'end', (), ()))).execute(wave)
    else:
      execute_instruction(wave, instruction)
    results.append(wave.read_register(destination, 0))
  assert tuple(results) == expected


@pytest.mark.parametrize('space', ['g', 'l', 'p'])
@pytest.mark.parametrize('store', [False, True])
@pytest.mark.parametrize('mergedregs', [False, True])
def test_memory_and_following_alu_use_one_runner(space, store, mergedregs, monkeypatch):
  memory = Buffer('CPU', 64, dtypes.uint8).ensure_allocated()
  words = memory.as_memoryview(force_zero_copy=True).cast('I')
  words[0] = 7
  address, value, result = (IR3Register('r', number, 0) for number in range(3))
  private = PrivateMemory(memory._buf.va_addr, 16, memory.size, False) if space == 'p' else None

  def check_range(start, size):
    assert memory._buf.va_addr <= start and start + size <= memory._buf.va_addr + memory.size

  wave = WaveState(2, RegisterLayout(64, mergedregs=mergedregs), check_range=check_range, private_memory=private)
  for fiber in range(2):
    pointer = memory._buf.va_addr if space == 'g' else 0
    wave.write_register(address, fiber, pointer & 0xffffffff)
    wave.write_register(IR3Register('r', 0, 1), fiber, pointer >> 32)
    wave.write_register(value, fiber, 31)
    wave.write_register(result, fiber, 99)
  wave.set_active([True, False])
  instruction = IR3Instruction(6, f'{"st" if store else "ld"}{space}.u32', () if store else (value,), (),
                               memory=MemoryOperands(address, value if store else None, 0, 1, 4))
  program = IR3Program((instruction, IR3Instruction(2, 'add.u', (result,), (IR3Source(value), IR3Source(1))),
                        IR3Instruction(0, 'end', (), ())))
  calls = []
  run = emu._run_runner

  def counted(*args):
    if 'bounds' not in args[1]: calls.append(args[0])
    return run(*args)

  monkeypatch.setattr(emu, '_run_runner', counted)
  program.execute(wave, memory if space == 'l' else None)
  assert len(calls) == 1
  assert words[0] == (31 if store else 7)
  assert [wave.read_register(result, fiber) for fiber in range(2)] == [32 if store else 8, 99]


def test_memory_block_checks_changed_address_before_next_access():
  memory = Buffer('CPU', 4, dtypes.uint8).ensure_allocated()
  memory.as_memoryview(force_zero_copy=True).cast('I')[0] = 17
  address, value, result = (IR3Register('r', number, 0) for number in range(3))
  load = IR3Instruction(6, 'ldl.u32', (value,), (), memory=MemoryOperands(address, None, 0, 1, 4))
  program = IR3Program((load, IR3Instruction(2, 'add.u', (address,), (IR3Source(address), IR3Source(4))), load,
                        IR3Instruction(1, 'mov.u32u32', (result,), (IR3Source(42),)), IR3Instruction(0, 'end', (), ())))
  wave = WaveState(1, RegisterLayout(64))
  wave.write_register(address, 0, 0)
  wave.write_register(result, 0, 99)
  with pytest.raises(ValueError, match='outside local memory'): program.execute(wave, memory)
  assert wave.read_register(value, 0) == 17
  assert wave.read_register(address, 0) == 4
  assert wave.read_register(result, 0) == 99


def test_repeated_memory_still_checks_between_expansions():
  memory = Buffer('CPU', 4, dtypes.uint8).ensure_allocated()
  memory.as_memoryview(force_zero_copy=True).cast('I')[0] = 4
  address = IR3Register('r', 0, 0)
  load = IR3Instruction(6, 'ldl.u32', (address,), (), repeat=1, memory=MemoryOperands(address, None, 0, 1, 4))
  wave = WaveState(1, RegisterLayout(64))
  wave.write_register(address, 0, 0)
  with pytest.raises(ValueError, match='outside local memory'):
    IR3Program((load, IR3Instruction(0, 'end', (), ()))).execute(wave, memory)
  assert wave.read_register(address, 0) == 4


@pytest.mark.parametrize('mergedregs', [False, True])
def test_memory_block_binds_scratch_and_preserves_unfused_mad(mergedregs):
  memory = Buffer('CPU', 4, dtypes.uint8).ensure_allocated()
  memory.as_memoryview(force_zero_copy=True).cast('I')[0] = 0x3f800001
  address, left, right, result = (IR3Register('r', number, 0) for number in range(4))
  program = IR3Program((
    IR3Instruction(6, 'ldl.u32', (left,), (), memory=MemoryOperands(address, None, 0, 1, 4)),
    IR3Instruction(3, 'mad.f32', (result,), (IR3Source(left), IR3Source(right), IR3Source(result))),
    IR3Instruction(0, 'end', (), ()),
  ))
  wave = WaveState(1, RegisterLayout(64, mergedregs=mergedregs))
  wave.write_register(address, 0, 0)
  wave.write_register(right, 0, 0x3f7fffff)
  wave.write_register(result, 0, f32_bits(-1.0))
  program.execute(wave, memory)
  assert wave.read_register(result, 0) == f32_bits(0.0)


@pytest.mark.parametrize('mergedregs', [False, True])
def test_bound_runner_reuses_call_but_reads_current_registers(mergedregs):
  source, destination = IR3Register('r', 0, 0), IR3Register('r', 1, 0)
  instruction = IR3Instruction(2, 'add.u', (destination,), (IR3Source(source), IR3Source(1)))
  wave = WaveState(2, RegisterLayout(64, mergedregs=mergedregs))
  wave.write_register(source, 0, 10)
  wave.write_register(source, 1, 20)
  execute_instruction(wave, instruction)
  bound = tuple(wave.bound_runners.values())
  assert len(bound) == 1
  wave.write_register(source, 0, 30)
  wave.write_register(source, 1, 40)
  wave.set_active([False, True])
  execute_instruction(wave, instruction)
  assert tuple(wave.bound_runners.values()) == bound
  assert [wave.read_register(destination, fiber) for fiber in range(2)] == [11, 41]


def test_bound_runner_rebinds_local_memory_in_same_wave():
  address, destination = IR3Register('r', 0, 0), IR3Register('r', 1, 0)
  instruction = IR3Instruction(6, 'ldl.u32', (destination,), (), memory=MemoryOperands(address, None, 0, 1, 4))
  memories = [Buffer('CPU', 4, dtypes.uint8).ensure_allocated() for _ in range(2)]
  wave = WaveState(1, RegisterLayout(64))
  wave.write_register(address, 0, 0)
  for memory, value in zip(memories, (17, 29), strict=True):
    memory.as_memoryview(force_zero_copy=True).cast('I')[0] = value
    execute_instruction(wave, instruction, memory)
    assert wave.read_register(destination, 0) == value
  assert len(wave.bound_runners) == 2


@pytest.mark.parametrize('wave_size', [64, 128])
def test_predicate_read_uses_selected_component_and_live_values(wave_size):
  wave = WaveState(3, RegisterLayout(wave_size))
  selected, other = IR3Register('p', 0, 2), IR3Register('p', 0, 3)
  for fiber in range(3):
    wave.write_register(selected, fiber, fiber % 2)
    wave.write_register(other, fiber, 1)
  assert wave.read_predicate(selected) == [False, True, False]
  assert wave.read_predicate(selected, inverted=True) == [True, False, True]
  wave.write_register(selected, 2, 1)
  assert wave.read_predicate(selected) == [False, True, True]

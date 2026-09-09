import struct
from array import array

import pytest

from tinygrad import dtypes
from tinygrad.device import Buffer
from test.mockgpu.qcom.emu import BoundProgram, IR3Program, PrivateMemory, RegisterLayout, WaveState
from test.qcom.test_emu import execute_instruction
from test.mockgpu.qcom.ir3 import IR3Instruction, IR3Register, IR3Source, MemoryOperands


def f32_bits(value: float) -> int:
  return struct.unpack('<I', struct.pack('<f', value))[0]


def f16_bits(value: float) -> int:
  return struct.unpack('<H', struct.pack('<e', value))[0]


@pytest.mark.parametrize('mergedregs', [False, True])
@pytest.mark.parametrize('invalid_fiber', [None, 0, 1])
def test_checked_global_instructions(mergedregs, invalid_fiber):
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


@pytest.mark.parametrize('mergedregs', [False, True])
def test_checked_instruction_fault_preserves_prior_effects(mergedregs):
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
        wave.active_bits = 0b10 if active else 0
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


@pytest.mark.parametrize('mergedregs', [False, True])
@pytest.mark.parametrize('first_active', [False, True])
@pytest.mark.parametrize('invalid', [False, True])
def test_checked_load_across_allocations(mergedregs, first_active, invalid):
  memory = [Buffer('CPU', 16, dtypes.uint8).ensure_allocated() for _ in range(2)]
  for n, buffer in enumerate(memory): buffer.as_memoryview(force_zero_copy=True).cast('I')[:] = array('I', range(n * 100, n * 100 + 4))
  wave = WaveState(4, RegisterLayout(64, mergedregs=mergedregs))
  wave.memory_ranges = Buffer('CPU', 4, dtypes.uint64).ensure_allocated()
  wave.memory_ranges.as_memoryview(force_zero_copy=True).cast('Q')[:] = array('Q',
    [bound for buffer in sorted(memory, key=lambda b: b._buf.va_addr) for bound in (buffer._buf.va_addr, buffer._buf.va_addr + 16)])
  wave.active_bits = 0b1111 if first_active else 0b1110
  address, value = IR3Register('r', 0, 0), IR3Register('r', 1, 0)
  for fiber in range(4):
    pointer = memory[fiber % 2]._buf.va_addr + fiber * 4
    if fiber == 0 and not first_active or fiber == 3 and invalid: pointer = 0
    wave.write_register(address, fiber, pointer & 0xffffffff)
    wave.write_register(IR3Register('r', 0, 1), fiber, pointer >> 32)
    wave.write_register(value, fiber, 99)
  program = IR3Program((IR3Instruction(6, 'ldg.u32', (value,), (), memory=MemoryOperands(address, None, 0, 1, 4)),
                        IR3Instruction(0, 'end', (), ())))
  if invalid:
    with pytest.raises(ValueError, match='fiber 3'): program.execute(wave)
    assert [wave.read_register(value, fiber) for fiber in range(4)] == [99] * 4
  else:
    program.execute(wave)
    assert [wave.read_register(value, fiber) for fiber in range(4)] == [0 if first_active else 99, 101, 2, 103]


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


@pytest.mark.parametrize('wave_size', [64, 128])
@pytest.mark.parametrize('mergedregs', [False, True])
@pytest.mark.parametrize('kind', ['r', 'hr'])
def test_arithmetic_preserves_masked_lanes_padding_and_aliases(wave_size, mergedregs, kind):
  wave, expected = (WaveState(wave_size - 1, RegisterLayout(wave_size, mergedregs=mergedregs)) for _ in range(2))
  value = IR3Register(kind, 3, 1)
  mask = 0xffff if kind == 'hr' else 0xffffffff
  for state in (wave, expected):
    for view in state._views.values(): view.cast('B')[:] = bytes([0xa5]) * view.nbytes
    for fiber in range(state.fiber_count): state.write_register(value, fiber, mask - fiber * 3)
  program = IR3Program((IR3Instruction(2, 'add.u', (value,), (IR3Source(value), IR3Source(17))),
                        IR3Instruction(0, 'end', (), ())))
  for remainder in (0, 1):
    wave.pc, wave.done = 0, False
    wave.active_bits = sum(1 << fiber for fiber in range(wave.fiber_count) if fiber % 3 == remainder)
    for fiber in range(wave.fiber_count):
      if wave.active_bits >> fiber & 1: expected.write_register(value, fiber, (expected.read_register(value, fiber) + 17) & mask)
    program.execute(wave)
    assert {name: bytes(view) for name, view in wave._views.items()} == {name: bytes(view) for name, view in expected._views.items()}


@pytest.mark.parametrize('wave_size', [64, 128])
def test_conditional_branch_resumes_crossed_join(wave_size):
  wave = WaveState(wave_size, RegisterLayout(wave_size))
  first, last = 0, wave_size - 1
  wave.active_bits = (1 << first) | (1 << last)
  value, split, skip = IR3Register('r', 0, 0), IR3Register('p', 0, 0), IR3Register('p', 0, 1)
  wave.write_fibers(value, array('I', [99] * wave_size))
  for fiber in (first, last):
    wave.write_register(split, fiber, int(fiber == first))
    wave.write_register(skip, fiber, 1)
  instructions = (
    IR3Instruction(0, 'br', (), (IR3Source(split), IR3Source(4))),
    IR3Instruction(1, 'mov.u32u32', (value,), (IR3Source(10),)),
    IR3Instruction(0, 'br', (), (IR3Source(skip), IR3Source(4))),
    IR3Instruction(0, 'nop', (), ()),
    IR3Instruction(1, 'mov.u32u32', (value,), (IR3Source(20),), jp=True),
    IR3Instruction(0, 'jump', (), (IR3Source(1),)),
    IR3Instruction(2, 'add.u', (value,), (IR3Source(value), IR3Source(1)), jp=True),
    IR3Instruction(0, 'end', (), ()),
  )
  IR3Program(instructions).execute(wave)
  assert [wave.read_register(value, fiber) for fiber in range(wave_size)] == [21] + [99] * (wave_size - 2) + [11]
  assert not wave.parked


@pytest.mark.parametrize('wave_size', [64, 128])
def test_divergent_backward_branch_rejoins_after_loop(wave_size):
  wave = WaveState(3, RegisterLayout(wave_size))
  counter, limit, result = (IR3Register('r', number, 0) for number in range(3))
  predicate = IR3Register('p', 0, 0)
  wave.write_fibers(limit, array('I', [1, 3, 5]))
  instructions = (
    IR3Instruction(1, 'mov.u32u32', (counter,), (IR3Source(0),)),
    IR3Instruction(2, 'add.u', (counter,), (IR3Source(counter), IR3Source(1)), jp=True),
    IR3Instruction(2, 'cmps.u', (predicate,), (IR3Source(counter), IR3Source(limit)), condition='lt'),
    IR3Instruction(0, 'br', (), (IR3Source(predicate), IR3Source(-2))),
    IR3Instruction(2, 'add.u', (result,), (IR3Source(counter), IR3Source(100)), jp=True),
    IR3Instruction(0, 'end', (), ()),
  )
  IR3Program(instructions).execute(wave)
  assert [wave.read_register(result, fiber) for fiber in range(3)] == [101, 103, 105]
  assert wave.active_bits == 7 and not wave.parked


def test_backward_jump_refreshes_crossed_join_boundaries():
  wave = WaveState(3, RegisterLayout(64))
  value = IR3Register('r', 0, 0)
  wave.write_fibers(value, array('I', [0, 0, 0]))
  wave.pc, wave.active_bits, wave.parked = 6, 1, {2: 2, 8: 4}
  program = IR3Program((
    IR3Instruction(0, 'nop', (), ()),
    IR3Instruction(0, 'jump', (), (IR3Source(3),)),
    IR3Instruction(2, 'add.u', (value,), (IR3Source(value), IR3Source(10)), jp=True),
    IR3Instruction(0, 'jump', (), (IR3Source(5),)),
    IR3Instruction(2, 'add.u', (value,), (IR3Source(value), IR3Source(20)), jp=True),
    IR3Instruction(0, 'jump', (), (IR3Source(3),)),
    IR3Instruction(0, 'jump', (), (IR3Source(-5),)),
    IR3Instruction(0, 'nop', (), ()),
    IR3Instruction(2, 'add.u', (value,), (IR3Source(value), IR3Source(100)), jp=True),
    IR3Instruction(0, 'end', (), ()),
  ))
  program.execute(wave)
  assert [wave.read_register(value, lane) for lane in range(3)] == [120, 110, 100]
  assert wave.active_bits == 7 and not wave.parked


def test_divergence_updates_only_changed_join_entries():
  wave = WaveState(2, RegisterLayout(64))
  instructions = [IR3Instruction(0, 'nop', (), ())] * 1024
  instructions[512] = IR3Instruction(0, 'nop', (), (), jp=True)
  program = IR3Program((*instructions, IR3Instruction(0, 'end', (), ())))
  program.execute(wave)
  bound = next(iter(wave.bound_programs.values()))
  entries, touched = bound.entries, []
  class TrackedEntries:
    def __getitem__(self, pc):
      touched.append(pc)
      return entries[pc]
  bound.entries = TrackedEntries()
  wave.pc, wave.done, wave.active_bits = 0, False, 1
  wave._park(512, 2)
  program.execute(wave)
  assert touched == [512, 512]
  assert wave.active_bits == 3 and not wave.parked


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
  for pc, target, active, parked, expected_pc, expected_active, expected_parked in cases:
    wave = WaveState(128, RegisterLayout(128))
    wave.pc = pc
    wave.active_bits = active
    for resume, mask in parked.items(): wave._park(resume, mask)

    instructions = [IR3Instruction(1, 'mov.u32u32', (IR3Register('r', 0, 0),), (IR3Source(0),)) for _ in range(8)]
    instructions[pc] = IR3Instruction(0, 'jump', (), (IR3Source(target - pc),))
    def stop_before_next_instruction(*args): raise NextInstruction
    monkeypatch.setattr(BoundProgram, '_get_runner', stop_before_next_instruction)
    if target == pc:
      original_target = wave.target
      target_calls = 0
      def stop_on_second_jump(offset, instruction_count):
        nonlocal target_calls
        target_calls += 1
        if target_calls == 2: raise NextInstruction
        return original_target(offset, instruction_count)
      monkeypatch.setattr(wave, 'target', stop_on_second_jump)
    with pytest.raises(NextInstruction): IR3Program(instructions).execute(wave)

    assert wave.pc == expected_pc
    assert wave.active_bits == expected_active
    assert wave.parked == expected_parked


@pytest.mark.parametrize('fiber_count', [4, 64, 128])
def test_branch_changes_masks_only_on_divergence(fiber_count):
  class ObservedWave(WaveState):
    def __setattr__(self, name, value):
      if name == 'active_bits': self.mask_writes += 1
      super().__setattr__(name, value)
    mask_writes = 0

  masks = ([False] * fiber_count, [True] * fiber_count,
           [fiber % 2 == 0 for fiber in range(fiber_count)], [fiber == fiber_count - 1 for fiber in range(fiber_count)])
  for active in masks:
    for condition in masks:
      wave = ObservedWave(fiber_count, RegisterLayout(128))
      wave.pc = 2
      wave.active_bits = sum(1 << fiber for fiber, enabled in enumerate(active) if enabled)
      taken = [enabled and branch for enabled, branch in zip(active, condition)]
      fallthrough = [enabled and not branch for enabled, branch in zip(active, condition)]
      divergent = any(taken) and any(fallthrough)
      wave.mask_writes = 0
      assert wave.branch(7, sum(int(value) << fiber for fiber, value in enumerate(condition))) == (7 if any(taken) and not divergent else 3)
      expected_active = fallthrough if divergent else active
      assert wave.active_bits == sum(1 << fiber for fiber, enabled in enumerate(expected_active) if enabled)
      assert wave.parked == ({7: sum(int(active) << fiber for fiber, active in enumerate(taken))} if divergent else {})
      if not divergent: assert wave.mask_writes == 0


@pytest.mark.parametrize('offset', [-1, 2])
def test_invalid_jump_keeps_pc_and_masks(offset):
  wave = WaveState(2, RegisterLayout(64))
  instructions = [IR3Instruction(0, 'jump', (), (IR3Source(offset),)), IR3Instruction(0, 'end', (), ())]
  before = wave.pc, wave.active_bits, wave.parked
  with pytest.raises(ValueError, match='outside the shader'): IR3Program(instructions).execute(wave)
  assert (wave.pc, wave.active_bits, wave.parked) == before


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
    assert wave.prepare_mask() == prepared
  check()
  wave.active_bits = sum(1 << fiber for fiber in range(fiber_count) if fiber % 2 == 0)
  check()
  predicate = IR3Register('p', 0, 0)
  for fiber in range(fiber_count): wave.write_register(predicate, fiber, 1)
  execute_instruction(wave, IR3Instruction(0, 'predt', (), ()))
  check()
  wave.write_register(predicate, fiber_count - 1, 0)
  execute_instruction(wave, IR3Instruction(0, 'predt', (), ()))
  check()
  execute_instruction(wave, IR3Instruction(0, 'predf', (), ()))
  check()
  wave.end_predicate()
  check()
  wave._park(1, (1 << fiber_count) - 1)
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


def test_parking_distant_join_preserves_wave_state():
  wave = WaveState(128, RegisterLayout(128))
  wave.pc = 3
  wave.active_bits = 1 << 127
  wave._park(4, 1)
  before = wave.pc, wave.active_bits
  wave._park(2000, 1 << 127)
  assert (wave.pc, wave.active_bits) == before
  assert wave.parked == {4: 1, 2000: 1 << 127}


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
    wave.active_bits = 0b101

  wave = run_pair(instructions, setup, (destination,), mergedregs)
  assert [wave.read_register(destination, fiber) for fiber in range(3)] == [12, 0xdeadbeef, 34]


@pytest.mark.parametrize('mergedregs', [False, True])
def test_program_reuses_cached_instructions_across_waves(mergedregs):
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
    wave.active_bits = sum(1 << fiber for fiber, enabled in enumerate(active) if enabled)
    stepwise.active_bits = sum(1 << fiber for fiber, enabled in enumerate(active) if enabled)
    execute_stepwise(stepwise, instructions)

  for wave in batched_waves:
    program.execute(wave)

  for wave, stepwise in zip(batched_waves, stepwise_waves, strict=True):
    assert register_values(wave, (destination, source)) == register_values(stepwise, (destination, source))
  register_kind = layout.location(destination)[0]
  assert batched_waves[0].buffers[register_kind] is not batched_waves[1].buffers[register_kind]
  assert batched_waves[0].buffers['c'] is not batched_waves[1].buffers['c']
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
    wave.active_bits = sum(1 << fiber for fiber, enabled in enumerate(active) if enabled)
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
def test_memory_and_following_alu_preserve_effects(space, store, mergedregs):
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
  wave.active_bits = 0b1
  instruction = IR3Instruction(6, f'{"st" if store else "ld"}{space}.u32', () if store else (value,), (),
                               memory=MemoryOperands(address, value if store else None, 0, 1, 4))
  program = IR3Program((instruction, IR3Instruction(2, 'add.u', (result,), (IR3Source(value), IR3Source(1))),
                        IR3Instruction(0, 'end', (), ())))
  program.execute(wave, memory if space == 'l' else None)
  assert words[0] == (31 if store else 7)
  assert [wave.read_register(result, fiber) for fiber in range(2)] == [32 if store else 8, 99]


@pytest.mark.parametrize('store', [False, True])
@pytest.mark.parametrize('offset', [-1, 4])
@pytest.mark.parametrize('invalid_active', [False, True])
def test_local_fault_prevents_all_lane_effects(store, offset, invalid_active):
  memory = Buffer('CPU', 4, dtypes.uint8).ensure_allocated()
  words = memory.as_memoryview(force_zero_copy=True).cast('I')
  words[0] = 17
  address, value = IR3Register('r', 0, 0), IR3Register('r', 1, 0)
  instruction = IR3Instruction(6, 'stl.u32' if store else 'ldl.u32', () if store else (value,), (),
                               memory=MemoryOperands(address, value if store else None, offset, 1, 4))
  wave = WaveState(2, RegisterLayout(64))
  wave.write_register(address, 0, -offset if offset < 0 else 0)
  wave.write_register(address, 1, 0 if offset < 0 else 4)
  # With a positive offset, use a larger allocation so lane zero remains valid.
  if offset > 0:
    memory = Buffer('CPU', 8, dtypes.uint8).ensure_allocated()
    words = memory.as_memoryview(force_zero_copy=True).cast('I')
    words[:] = array('I', [17, 17])
  for fiber in range(2): wave.write_register(value, fiber, 99)
  wave.active_bits = 3 if invalid_active else 1
  program = IR3Program((instruction, IR3Instruction(0, 'end', (), ())))
  if invalid_active:
    with pytest.raises(ValueError, match='outside local memory'): program.execute(wave, memory)
    assert list(words) == [17] * len(words)
    assert [wave.read_register(value, fiber) for fiber in range(2)] == [99, 99]
    assert wave.pc == 0
  else:
    program.execute(wave, memory)
    assert words[-1] == (99 if store else 17)
    assert wave.read_register(value, 0) == (99 if store else 17)
    assert wave.read_register(value, 1) == 99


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
def test_memory_block_preserves_unfused_mad(mergedregs):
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
  program = IR3Program((instruction, IR3Instruction(0, 'end', (), ())))
  program.execute(wave)
  bound = next(iter(wave.bound_programs.values()))
  function = bound.entries[0].function
  wave.write_register(source, 0, 30)
  wave.write_register(source, 1, 40)
  wave.active_bits = 0b10
  wave.pc, wave.done = 0, False
  program.execute(wave)
  assert next(iter(wave.bound_programs.values())) is bound
  assert bound.entries[0].function == function
  assert [wave.read_register(destination, fiber) for fiber in range(2)] == [11, 41]


@pytest.mark.parametrize('mergedregs', [False, True])
@pytest.mark.parametrize('wave_size', [64, 128])
def test_prepared_loop_stays_in_compiled_execution(mergedregs, wave_size, monkeypatch):
  counter, predicate = IR3Register('r', 0, 0), IR3Register('p', 0, 0)
  wave = WaveState(wave_size, RegisterLayout(wave_size, mergedregs=mergedregs))
  wave.active_bits = 1 | (1 << (wave_size - 1))
  for fiber in range(wave_size): wave.write_register(counter, fiber, 77)
  program = IR3Program((
    IR3Instruction(1, 'mov.u32u32', (counter,), (IR3Source(0),)),
    IR3Instruction(2, 'add.u', (counter,), (IR3Source(counter), IR3Source(1)), jp=True),
    IR3Instruction(2, 'cmps.u', (predicate,), (IR3Source(counter), IR3Source(1000)), condition='lt'),
    IR3Instruction(0, 'br', (), (IR3Source(predicate), IR3Source(-2))),
    IR3Instruction(0, 'end', (), ()),
  ))
  program.execute(wave)
  calls = []
  bound = next(iter(wave.bound_programs.values()))
  execute = bound.run_native
  def record():
    calls.append(wave.pc)
    return execute()
  monkeypatch.setattr(bound, 'run_native', record)
  wave.pc, wave.done = 0, False
  program.execute(wave)
  assert calls == [0]
  assert [wave.read_register(counter, fiber) for fiber in range(wave_size)] == [1000] + [77] * (wave_size - 2) + [1000]


def test_bound_runner_rebinds_local_memory_in_same_wave():
  address, destination = IR3Register('r', 0, 0), IR3Register('r', 1, 0)
  instruction = IR3Instruction(6, 'ldl.u32', (destination,), (), memory=MemoryOperands(address, None, 0, 1, 4))
  memories = [Buffer('CPU', 4, dtypes.uint8).ensure_allocated() for _ in range(2)]
  wave = WaveState(1, RegisterLayout(64))
  wave.write_register(address, 0, 0)
  program = IR3Program((instruction, IR3Instruction(0, 'end', (), ())))
  for memory, value in zip(memories, (17, 29), strict=True):
    memory.as_memoryview(force_zero_copy=True).cast('I')[0] = value
    wave.pc, wave.done = 0, False
    program.execute(wave, memory)
    assert wave.read_register(destination, 0) == value
  assert len(wave.bound_programs) == 2


def test_failed_branch_preparation_is_not_published():
  from test.mockgpu.qcom.emu import ProgramEntry
  wave = WaveState(1, RegisterLayout(64))
  predicate = IR3Register('p', 0, 0)
  wave.write_register(predicate, 0, 1)
  program = IR3Program((IR3Instruction(0, 'br', (), (IR3Source(predicate), IR3Source(99))),
                        IR3Instruction(0, 'end', (), ())))
  for _ in range(2):
    with pytest.raises(ValueError, match='target'): program.execute(wave)
    assert wave.pc == 0
    assert next(iter(wave.bound_programs.values())).entries[0].kind == ProgramEntry.HOST


@pytest.mark.parametrize('store', [False, True])
def test_prepared_private_memory_checks_owner_when_lanes_become_active(store):
  memory = Buffer('CPU', 4, dtypes.uint8).ensure_allocated()
  words = memory.as_memoryview(force_zero_copy=True).cast('I')
  words[0] = 17
  private = PrivateMemory(memory._buf.va_addr, 4, 4, False)
  checks = []
  def check_range(start, size):
    checks.append((start, size))
    raise ValueError('private backing is not owned')
  wave = WaveState(1, RegisterLayout(64), check_range=check_range, private_memory=private)
  wave.memory_ranges = Buffer('CPU', 2, dtypes.uint64).ensure_allocated()
  wave.memory_ranges.as_memoryview(force_zero_copy=True).cast('Q')[:] = array('Q', [0, 0])
  address, value = IR3Register('r', 0, 0), IR3Register('r', 1, 0)
  wave.write_register(address, 0, 0)
  wave.write_register(value, 0, 99)
  program = IR3Program((IR3Instruction(6, 'stp.u32' if store else 'ldp.u32', () if store else (value,), (),
                                     memory=MemoryOperands(address, value if store else None, 0, 1, 4)),
                        IR3Instruction(0, 'end', (), ())))
  wave.active_bits = 0
  program.execute(wave)
  assert not checks
  wave.pc, wave.done, wave.active_bits = 0, False, 1
  with pytest.raises(ValueError, match='not owned'): program.execute(wave)
  assert checks == [(private.base, private.per_sp)]
  assert words[0] == 17 and wave.read_register(value, 0) == 99


@pytest.mark.parametrize('wave_size', [64, 128])
def test_predicate_read_uses_selected_component_and_live_values(wave_size):
  wave = WaveState(3, RegisterLayout(wave_size))
  selected, other = IR3Register('p', 0, 2), IR3Register('p', 0, 3)
  for fiber in range(3):
    wave.write_register(selected, fiber, fiber % 2)
    wave.write_register(other, fiber, 1)
  assert [bool(wave.read_register(selected, fiber)) for fiber in range(3)] == [False, True, False]
  assert [not wave.read_register(selected, fiber) for fiber in range(3)] == [True, False, True]
  wave.write_register(selected, 2, 1)
  assert [bool(wave.read_register(selected, fiber)) for fiber in range(3)] == [False, True, True]


@pytest.mark.parametrize('wave_size', [64, 128])
@pytest.mark.parametrize('mergedregs', [False, True])
def test_warm_predication_stays_in_native_execution(wave_size, mergedregs, monkeypatch):
  wave = WaveState(wave_size - 1, RegisterLayout(wave_size, mergedregs))
  predicate, destination = IR3Register('p', 0, 0), IR3Register('r', 1, 0)
  wave.active_bits = sum(1 << fiber for fiber in range(wave.fiber_count) if fiber % 3 != 0)
  program = IR3Program((
    IR3Instruction(0, 'predt', (), ()),
    IR3Instruction(1, 'mov.u32u32', (destination,), (IR3Source(7),)),
    IR3Instruction(0, 'predf', (), ()),
    IR3Instruction(1, 'mov.u32u32', (destination,), (IR3Source(8),)),
    IR3Instruction(0, 'prede', (), ()),
    IR3Instruction(2, 'add.u', (destination,), (IR3Source(destination), IR3Source(1))),
    IR3Instruction(0, 'end', (), ()),
  ))
  for fiber in range(wave.fiber_count):
    wave.write_register(predicate, fiber, fiber % 2)
    wave.write_register(destination, fiber, 99)
  program.execute(wave)
  bound = next(iter(wave.bound_programs.values()))
  calls, execute = [], bound.run_native
  def record():
    calls.append(wave.pc)
    return execute()
  monkeypatch.setattr(bound, 'run_native', record)
  wave.pc, wave.done = 0, False
  for fiber in range(wave.fiber_count): wave.write_register(destination, fiber, 99)
  program.execute(wave)
  assert calls == [0]
  assert [wave.read_register(destination, fiber) for fiber in range(wave.fiber_count)] == [
    (8 if fiber % 2 else 9) if fiber % 3 else 99 for fiber in range(wave.fiber_count)]
  assert list(wave._active) == [int(wave.active_bits >> fiber & 1) for fiber in range(wave_size)]


@pytest.mark.parametrize('mergedregs', [False, True])
def test_instruction_code_shared_across_registers_and_immediates(mergedregs, monkeypatch):
  from test.mockgpu.qcom import emu
  emu._get_instruction_runner.cache_clear()
  lowerings = []
  original = emu._compile_instruction
  def lower(context, instruction):
    lowerings.append(instruction)
    return original(context, instruction)
  monkeypatch.setattr(emu, '_compile_instruction', lower)
  wave = WaveState(1, RegisterLayout(64, mergedregs=mergedregs))
  first = IR3Instruction(2, 'add.u', (IR3Register('r', 0, 0),), (IR3Source(IR3Register('r', 1, 0)), IR3Source(3)))
  second = IR3Instruction(2, 'add.u', (IR3Register('r', 2, 0),), (IR3Source(IR3Register('r', 3, 0)), IR3Source(7)))
  program = IR3Program((first, second, IR3Instruction(0, 'end', (), ())))
  bound = BoundProgram(program.instructions, wave, None)
  first_run, second_run = (bound._get_runner(instruction) for instruction in (first, second))
  assert first_run.runner is second_run.runner
  assert lowerings == [first, second]
  wave.write_register(IR3Register('r', 1, 0), 0, 10)
  wave.write_register(IR3Register('r', 3, 0), 0, 20)
  program.execute(wave)
  assert wave.read_register(IR3Register('r', 0, 0), 0) == 13
  assert wave.read_register(IR3Register('r', 2, 0), 0) == 27


@pytest.mark.parametrize('wave_size', [64, 128])
@pytest.mark.parametrize('negations', [(False,), (True,), (False, False), (True, False), (False, True), (True, True)])
def test_branch_runners_preserve_negation_and_all_lanes(wave_size, negations):
  wave = WaveState(wave_size, RegisterLayout(wave_size))
  predicates = (IR3Register('p', 0, 0), IR3Register('p', 0, 1))
  destination = IR3Register('r', 0, 0)
  active = [fiber % 7 != 0 for fiber in range(wave_size)]
  expected = []
  for fiber in range(wave_size):
    values = (fiber % 3 == 0, fiber % 5 == 0)
    for register, value in zip(predicates, values): wave.write_register(register, fiber, value)
    wave.write_register(destination, fiber, 9)
    taken = any(value != negate for value, negate in zip(values, negations))
    expected.append(1 if active[fiber] and not taken else 9)
  wave.active_bits = sum(1 << fiber for fiber, enabled in enumerate(active) if enabled)
  sources = tuple(IR3Source(register, negate=negate) for register, negate in zip(predicates, negations)) + (IR3Source(2),)
  program = IR3Program((IR3Instruction(0, 'br' if len(negations) == 1 else 'brao', (), sources),
                        IR3Instruction(1, 'mov.u32u32', (destination,), (IR3Source(1),)),
                        IR3Instruction(0, 'end', (), (), jp=True)))
  program.execute(wave)
  assert [wave.read_register(destination, fiber) for fiber in range(wave_size)] == expected
  assert wave.active_bits == sum(1 << fiber for fiber, enabled in enumerate(active) if enabled)

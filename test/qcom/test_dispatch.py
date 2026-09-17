import contextlib, ctypes
from dataclasses import replace
import pytest

from test.mockgpu.qcom.emu import Shader, Dispatch, DispatchedWorkgroup, IR3Program, PrivateMemory, RegisterLayout
from test.mockgpu.qcom.ir3 import IR3Instruction as Instruction, IR3Register as Register, IR3Source as Source, MemoryOperands


def move(dst, value): return Instruction(1, 'mov.u32u32', (dst,), (Source(value),))
def alu(name, dst, *values): return Instruction(2, name, (dst,), tuple(Source(value) for value in values))


@pytest.mark.parametrize('fail', (False, True))
def test_dispatch_owns_pin_and_reuses_initialized_workgroup(monkeypatch, fail):
  class AddressSpace:
    pinned = False

    @contextlib.contextmanager
    def pin(self):
      self.pinned = True
      try: yield ()
      finally: self.pinned = False

  memory = AddressSpace()
  dispatch = Dispatch(Shader(code=b'', layout=RegisterLayout(64), local_id_register=0, workgroup_id_register=1), (2, 2, 2), (5, 13, 1))
  visited, backing = [], []

  def execute(group, program):
    assert memory.pinned
    assert not any(group.local_memory.as_memoryview(allow_zero_copy=True))
    current = (id(group), tuple(id(wave) for wave in group.waves), id(group.local_memory))
    if backing: assert current == backing[0]
    else: backing.append(current)
    visited.append(group.workgroup_id)
    for wave_id, wave in enumerate(group.waves):
      assert wave.pc == 0 and not wave.done and not wave.parked
      assert wave.active_bits == (1 << wave.fiber_count) - 1
      for fiber in range(wave.fiber_count):
        local = wave_id * 64 + fiber
        assert tuple(wave.read_register(Register('r', 0, c), fiber) for c in range(3)) == (local % 5, local // 5, 0)
        assert tuple(wave.read_register(Register('r', 1, c), fiber) for c in range(3)) == group.workgroup_id
      wave.pc, wave.done, wave.active_bits = 99, True, 0
      wave.parked[99] = 1
      wave.write_register(Register('r', 0, 0), 0, 999)
    group.local_memory.as_memoryview(allow_zero_copy=True)[0] = 123
    if fail: raise ValueError('execution failed')

  monkeypatch.setattr(DispatchedWorkgroup, 'execute', execute)
  if fail:
    with pytest.raises(ValueError, match='execution failed'): dispatch.execute(memory)
  else:
    dispatch.execute(memory)
    assert visited == [(x, y, z) for z in range(2) for y in range(2) for x in range(2)]
  assert not memory.pinned


def run_dispatch(body, size=8, merged=False, local_memory_size=1024, wave_size=64):
  output = (ctypes.c_uint32 * size)()
  address = ctypes.addressof(output)
  pointer, offset, value = Register('r', 2, 0), Register('r', 3, 0), Register('r', 4, 0)
  instructions = [move(pointer, Register('c', 0, 0)), move(Register('r', 2, 1), Register('c', 0, 1)),
                  alu('shl.b', offset, Register('r', 0, 0), 2), alu('add.u', pointer, pointer, offset), *body,
                  Instruction(6, 'stg.u32', (), (), memory=MemoryOperands(pointer, value, 0, 1, 4)), Instruction(0, 'end', (), ())]
  dispatch = Dispatch(
    Shader(
      code=b'',
      layout=RegisterLayout(wave_size, merged),
      constants=(address & 0xffffffff, address >> 32),
      local_id_register=0,
      local_memory_size=local_memory_size,
    ), (1, 1, 1), (size, 1, 1))
  dispatch.__dict__['program'] = IR3Program(instructions)

  def check_range(start, count):
    if not address <= start or start + count > address + ctypes.sizeof(output): raise ValueError('outside output')
  dispatch.execute(check_range)
  return tuple(output), output, dispatch


@pytest.mark.parametrize('merged', (False, True))
@pytest.mark.parametrize('size', (1, 8, 64, 65, 128))
@pytest.mark.parametrize('wave_size', (64, 128))
def test_dispatch_registers_and_partial_waves(merged, size, wave_size):
  value = Register('r', 4, 0)
  actual, _, _ = run_dispatch([alu('add.u', value, Register('r', 0, 0), 10)], size=size, merged=merged, wave_size=wave_size)
  assert actual == tuple(range(10, size + 10))


@pytest.mark.parametrize('merged', (False, True))
@pytest.mark.parametrize('wave_size', (64, 128))
def test_dispatch_last_register_cell_across_branch(merged, wave_size):
  last, predicate, value = Register('r', 63, 3), Register('p', 0, 3), Register('r', 4, 0)
  body = [move(last, 0x12345670), alu('add.u', last, last, Register('r', 0, 0)),
          Instruction(2, 'cmps.u', (predicate,), (Source(Register('r', 0, 0)), Source(4)), condition='lt'),
          Instruction(0, 'br', (), (Source(predicate), Source(2))), alu('add.u', last, last, 7),
          replace(move(value, last), jp=True)]
  actual, _, _ = run_dispatch(body, size=65, merged=merged, wave_size=wave_size)
  assert actual == tuple(0x12345670 + fiber + (7 if fiber >= 4 else 0) for fiber in range(65))


@pytest.mark.parametrize('merged', (False, True))
def test_dispatch_loop_target_without_join_point(merged):
  value, predicate = Register('r', 4, 0), Register('p', 0, 0)
  body = [move(value, 0), alu('add.u', value, value, 1),
          Instruction(2, 'cmps.u', (predicate,), (Source(value), Source(5)), condition='lt'),
          Instruction(0, 'br', (), (Source(predicate), Source(-2)))]
  actual, _, _ = run_dispatch(body, merged=merged)
  assert actual == (5,) * 8


def test_dispatch_nop_branch_target():
  value, predicate = Register('r', 4, 0), Register('p', 0, 0)
  body = [move(value, 0), Instruction(0, 'nop', (), ()), alu('add.u', value, value, 1),
          Instruction(2, 'cmps.u', (predicate,), (Source(value), Source(5)), condition='lt'),
          Instruction(0, 'br', (), (Source(predicate), Source(-3)))]
  actual, _, _ = run_dispatch(body)
  assert actual == (5,) * 8


@pytest.mark.parametrize('merged', (False, True))
def test_dispatch_divergence_and_join(merged):
  value, predicate = Register('r', 4, 0), Register('p', 0, 0)
  body = [move(value, 10), Instruction(2, 'cmps.u', (predicate,), (Source(Register('r', 0, 0)), Source(4)), condition='lt'),
          Instruction(0, 'br', (), (Source(predicate), Source(2))), move(value, 20),
          Instruction(2, 'add.u', (value,), (Source(value), Source(1)), jp=True)]
  actual, _, _ = run_dispatch(body, merged=merged)
  assert actual == (11,) * 4 + (21,) * 4


@pytest.mark.parametrize('merged', (False, True))
@pytest.mark.parametrize('wave_size', (64, 128))
def test_dispatch_jump_resumes_parked_fibers_after_store(merged, wave_size):
  value, predicate, offset = Register('r', 4, 0), Register('p', 0, 3), Register('r', 3, 0)
  # A jump must resume parked fibers even after a memory instruction.
  body = [move(value, 10), Instruction(6, 'stl.u32', (), (), memory=MemoryOperands(offset, value, 0, 1, 4)),
          Instruction(2, 'cmps.u', (predicate,), (Source(Register('r', 0, 0)), Source(4)), condition='lt'),
          Instruction(0, 'br', (), (Source(predicate), Source(3))), move(value, 20),
          Instruction(0, 'jump', (), (Source(2),)), replace(alu('add.u', value, value, 1), jp=True),
          replace(alu('add.u', value, value, 1), jp=True)]
  actual, _, _ = run_dispatch(body, size=65, merged=merged, wave_size=wave_size, local_memory_size=65 * 4)
  assert actual == (12,) * 4 + (21,) * 61


@pytest.mark.parametrize('wave_size', (64, 128))
def test_dispatch_jump_without_parked_fibers_after_store(wave_size):
  value, offset, invalid_address = Register('r', 4, 0), Register('r', 3, 0), Register('r', 6, 0)
  body = [move(value, 7), Instruction(6, 'stl.u32', (), (), memory=MemoryOperands(offset, value, 0, 1, 4)),
          Instruction(0, 'jump', (), (Source(3),)), move(value, 99),
          Instruction(6, 'ldg.u32', (value,), (), memory=MemoryOperands(invalid_address, None, 0, 1, 4)),
          replace(alu('add.u', value, value, 1), jp=True)]
  actual, _, _ = run_dispatch(body, size=65, wave_size=wave_size, local_memory_size=65 * 4)
  assert actual == (8,) * 65


def test_dispatch_predicate_snapshot():
  value, predicate = Register('r', 4, 0), Register('p', 0, 0)
  body = [move(value, 10), Instruction(2, 'cmps.u', (predicate,), (Source(Register('r', 0, 0)), Source(4)), condition='lt'),
          Instruction(0, 'predt', (), ()), move(value, 20),
          Instruction(2, 'cmps.u', (predicate,), (Source(0), Source(0)), condition='ne'),
          alu('add.u', value, value, 1), Instruction(0, 'prede', (), ())]
  actual, _, _ = run_dispatch(body)
  assert actual == (21,) * 4 + (10,) * 4


def test_dispatch_barrier_between_waves():
  value, offset = Register('r', 4, 0), Register('r', 3, 0)
  body = [move(value, Register('r', 0, 0)),
          Instruction(6, 'stl.u32', (), (), memory=MemoryOperands(offset, value, 0, 1, 4)),
          Instruction(7, 'bar.g', (), ()), move(offset, 64 * 4),
          Instruction(6, 'ldl.u32', (value,), (), memory=MemoryOperands(offset, None, 0, 1, 4))]
  actual, _, _ = run_dispatch(body, size=65)
  assert actual == (64,) * 65


def test_dispatch_rechecks_current_mappings():
  _, output, dispatch = run_dispatch([move(Register('r', 4, 0), 42)])
  def reject(start, count): raise ValueError('mapping removed')
  with pytest.raises(ValueError, match='invalid global memory access') as error: dispatch.execute(reject)
  assert str(error.value.__cause__) == 'mapping removed'
  assert tuple(output) == (42,) * 8


@pytest.mark.parametrize('merged', (False, True))
def test_dispatch_mad_rounds_before_add(merged):
  value, left, right, addend = (Register('r', index, 0) for index in range(4, 8))
  body = [move(left, 0x3f800001), move(right, 0x3f7ffffe), move(addend, 0xbf800000),
          Instruction(3, 'mad.f32', (value,), tuple(Source(reg) for reg in (left, right, addend)), src_half=False, dst_half=False)]
  actual, _, _ = run_dispatch(body, merged=merged)
  assert actual == (0,) * 8  # Fused multiply/add would leave a nonzero product error.


def test_dispatch_reads_finish_before_other_fibers_store():
  value, offset = Register('r', 4, 0), Register('r', 3, 0)
  store = Instruction(6, 'stl.u32', (), (), memory=MemoryOperands(offset, value, 0, 1, 4))
  load = Instruction(6, 'ldl.u32', (value,), (), memory=MemoryOperands(offset, None, 0, 1, 4))
  body = [alu('add.u', value, Register('r', 0, 0), 10), store,
          alu('add.u', offset, offset, 4), alu('and.b', offset, offset, 31), load,
          alu('shl.b', offset, Register('r', 0, 0), 2), store, load]
  actual, _, _ = run_dispatch(body)
  assert actual == (11, 12, 13, 14, 15, 16, 17, 10)


def test_dispatch_reuses_program_with_new_constants():
  pointer, value = Register('r', 1, 0), Register('r', 2, 0)
  instructions = (move(pointer, Register('c', 0, 0)), move(Register('r', 1, 1), Register('c', 0, 1)),
                  move(value, Register('c', 0, 2)),
                  Instruction(6, 'stg.u32', (), (), memory=MemoryOperands(pointer, value, 0, 1, 4)), Instruction(0, 'end', (), ()))
  program = IR3Program(instructions)
  outputs = [ctypes.c_uint32() for _ in range(3)]
  for output, expected in zip(outputs, (0, 0xffffffff, 0x7f800000), strict=True):
    address = ctypes.addressof(output)
    dispatch = Dispatch(Shader(code=b'', layout=RegisterLayout(64), constants=(address & 0xffffffff, address >> 32, expected)), (1, 1, 1), (1, 1, 1))
    dispatch.__dict__['program'] = program
    dispatch.execute()
    assert output.value == expected


def test_dispatch_merged_register_aliases():
  value = Register('r', 4, 0)
  high_half = Register('hr', 8, 1)
  body = [move(value, 0x12345678), Instruction(1, 'mov.u16u16', (high_half,), (Source(0xabcd),)),
          alu('add.u', value, value, 1)]
  actual, _, _ = run_dispatch(body, merged=True)
  assert actual == (0xabcd5679,) * 8


@pytest.mark.parametrize('merged', (False, True))
def test_dispatch_parallel_move_aliases(merged):
  value, other = Register('r', 4, 0), Register('r', 5, 0)
  body = [move(value, 17), move(other, 29), Instruction(1, 'swz.u32u32', (value, other), (Source(other), Source(value))),
          alu('sub.u', value, value, other)]
  actual, _, _ = run_dispatch(body, merged=merged)
  assert actual == (12,) * 8


def test_dispatch_workgroup_ids():
  # Every workgroup writes its own x/y/z-derived index.
  count = (7, 5, 9)
  output = (ctypes.c_uint32 * (7 * 5 * 9))()
  address = ctypes.addressof(output)
  group, pointer, value, offset = (Register('r', index, 0) for index in range(4))
  body = [alu('mull.u', value, Register('r', 0, 2), 35), alu('mull.u', offset, Register('r', 0, 1), 7),
          alu('add.u', value, value, offset), alu('add.u', value, value, group),
          alu('shl.b', offset, value, 2), move(pointer, Register('c', 0, 0)),
          move(Register('r', 1, 1), Register('c', 0, 1)), alu('add.u', pointer, pointer, offset),
          Instruction(6, 'stg.u32', (), (), memory=MemoryOperands(pointer, value, 0, 1, 4)), Instruction(0, 'end', (), ())]
  dispatch = Dispatch(
    Shader(
      code=b'',
      layout=RegisterLayout(64),
      constants=(address & 0xffffffff, address >> 32),
      workgroup_id_register=0,
    ), count, (1, 1, 1))
  dispatch.__dict__['program'] = IR3Program(body)
  dispatch.execute()
  assert tuple(output) == tuple(range(len(output)))


@pytest.mark.parametrize('per_wave', (False, True))
@pytest.mark.parametrize('size', (1, 65, 128))
def test_dispatch_private_wave_slots(per_wave, size):
  groups = 257
  output = (ctypes.c_uint32 * (groups * size))()
  backing = (ctypes.c_uint8 * (16 * 128 * 16 + 8))()
  backing[-8:] = b'canaries'
  address = ctypes.addressof(output)
  private = PrivateMemory(ctypes.addressof(backing), 16, len(backing) - 8, per_wave)
  local, group, pointer, value, offset, private_offset = (Register('r', index, 0) for index in range(6))
  body = [alu('mull.u', value, group, size), alu('add.u', value, value, local), move(private_offset, 0),
          Instruction(6, 'stp.u32', (), (), memory=MemoryOperands(private_offset, value, 0, 1, 4)),
          Instruction(6, 'ldp.u32', (value,), (), memory=MemoryOperands(private_offset, None, 0, 1, 4)),
          alu('shl.b', offset, value, 2), move(pointer, Register('c', 0, 0)),
          move(Register('r', 2, 1), Register('c', 0, 1)), alu('add.u', pointer, pointer, offset),
          Instruction(6, 'stg.u32', (), (), memory=MemoryOperands(pointer, value, 0, 1, 4)), Instruction(0, 'end', (), ())]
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
  dispatch.execute()
  assert tuple(output) == tuple(range(len(output)))
  assert bytes(backing[-8:]) == b'canaries'


@pytest.mark.parametrize('per_wave', (False, True))
def test_dispatch_private_memory_keeps_its_global_alias(per_wave):
  backing = (ctypes.c_uint32 * 512)()
  private = PrivateMemory(ctypes.addressof(backing), 4, ctypes.sizeof(backing), per_wave)
  output = (ctypes.c_uint32 * 1)()
  output_address = ctypes.addressof(output)
  pointer, offset, value = (Register('r', index, 0) for index in range(3))
  body = [move(pointer, Register('c', 0, 0)), move(Register('r', 0, 1), Register('c', 0, 1)),
          move(offset, 0), move(value, 42), Instruction(6, 'stp.u32', (), (), memory=MemoryOperands(offset, value, 0, 1, 4)),
          Instruction(6, 'ldg.u32', (value,), (), memory=MemoryOperands(pointer, None, 0, 1, 4)),
          alu('add.u', value, value, 1), Instruction(6, 'stp.u32', (), (), memory=MemoryOperands(offset, value, 0, 1, 4)),
          Instruction(6, 'ldg.u32', (value,), (), memory=MemoryOperands(pointer, None, 0, 1, 4)),
          move(pointer, Register('c', 0, 2)), move(Register('r', 0, 1), Register('c', 0, 3)),
          Instruction(6, 'stg.u32', (), (), memory=MemoryOperands(pointer, value, 0, 1, 4)), Instruction(0, 'end', (), ())]
  dispatch = Dispatch(
    Shader(
      code=b'',
      layout=RegisterLayout(64),
      constants=(private.base & 0xffffffff, private.base >> 32, output_address & 0xffffffff, output_address >> 32),
      private_memory=private,
    ), (1, 1, 1), (1, 1, 1))
  dispatch.__dict__['program'] = IR3Program(body)
  dispatch.execute()
  assert backing[0] == output[0] == 43

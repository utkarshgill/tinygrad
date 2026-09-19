from tinygrad.runtime.autogen import mesa
import contextlib, ctypes, threading
import pytest
from test.mockgpu.qcom.emu import Shader, Dispatch, DispatchedWorkgroup, IR3Program, PrivateMemory, RegisterLayout
from test.mockgpu.qcom.ir3 import IR3Instruction as Instruction, IR3Register as Register, IR3Source as Source

def move(dst, value):
  bitset = 'mov-immed' if isinstance(value, int) else 'mov-const' if value.kind in ('c', 'hc') else 'mov-gpr'
  return Instruction(bitset, (dst,), (Source(value),), fields={'SRC_TYPE': mesa.TYPE_U32, 'DST_TYPE': mesa.TYPE_U32})
def alu(name, dst, *values): return Instruction(name, (dst,), tuple((Source(value) for value in values)))

class Pinned:
  def __init__(self, ranges):
    self.ranges, self.owner, self.live = ranges, threading.get_ident(), False
  def __call__(self, start, size):
    assert threading.get_ident() == self.owner, 'worker attempted to reacquire the pin owner lock'
    if not any(low <= start and start + size <= high for low, high in self.ranges): raise ValueError('not owned')
  @contextlib.contextmanager
  def pin(self):
    self.live = True
    try: yield self.ranges
    finally: self.live = False

@pytest.mark.parametrize('per_wave', [False, True])
@pytest.mark.parametrize('size', [1, 65, 128])
def test_private_slots_across_sequential_groups(per_wave, size):
  groups = 256
  output = (ctypes.c_uint32 * (groups * size))()
  backing = (ctypes.c_uint8 * (16 * 128 * 16 + 8))()
  backing[-8:] = list(b'canaries')
  address = ctypes.addressof(output)
  assert (address & 0xffffffff) + ctypes.sizeof(output) < 2**32
  private = PrivateMemory(ctypes.addressof(backing), 16, len(backing) - 8, per_wave)
  local, group, pointer, value, offset, private_offset = (Register('r', index, 0) for index in range(6))
  body = [alu('mull.u', value, group, size), alu('add.u', value, value, local), move(private_offset, 0),
          Instruction('stp', (), (Source(private_offset), Source(value)), fields={'TYPE': mesa.TYPE_U32, 'OFF': 0, 'SIZE': 1}),
          Instruction('ldp', (value,), (Source(private_offset),), fields={'TYPE': mesa.TYPE_U32, 'OFF': 0, 'SIZE': 1}),
          alu('shl.b', offset, value, 2), move(pointer, Register('c', 0, 0)), move(Register('r', 2, 1), Register('c', 0, 1)),
          alu('add.u', pointer, pointer, offset), Instruction('stg', (), (Source(pointer), Source(value)), fields={'TYPE': mesa.TYPE_U32,
            'OFF': 0, 'SIZE': 1}),
          Instruction('end', (), ())]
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
  pin = Pinned(((address, address + ctypes.sizeof(output)), (private.base, private.base + private.per_sp)))
  dispatch.execute(pin)
  assert tuple(output) == tuple(range(len(output)))
  assert bytes(backing[-8:]) == b'canaries'
  assert not pin.live

@pytest.mark.parametrize('per_wave', [False, True])
@pytest.mark.parametrize('batch_lanes', [1, 16])
def test_global_alias_can_read_other_private_wave_slot(per_wave, batch_lanes, monkeypatch):
  monkeypatch.setattr('test.mockgpu.qcom.emu._EXECUTION_BATCH_LANES', batch_lanes)
  groups = 256
  output, backing = (ctypes.c_uint32 * groups)(), (ctypes.c_uint8 * (16 * 128 * 16))()
  address = ctypes.addressof(output)
  private = PrivateMemory(ctypes.addressof(backing), 16, len(backing), per_wave)
  group, pointer, offset, value, private_offset = (Register('r', index, 0) for index in range(5))
  body = [move(private_offset, 0), Instruction('stp', (), (Source(private_offset), Source(group)), fields={'TYPE': mesa.TYPE_U32, 'OFF': 0,
    'SIZE': 1}),
          alu('and.b', offset, group, 1), alu('mull.u', offset, offset, private.relative_offset(0, 0, 1)),
          move(pointer, Register('c', 0, 0)), move(Register('r', 1, 1), Register('c', 0, 1)), alu('add.u', pointer, pointer, offset),
          Instruction('ldg', (value,), (Source(pointer),), fields={'TYPE': mesa.TYPE_U32, 'OFF': 0, 'SIZE': 1}),
          alu('shl.b', offset, group, 2), move(pointer, Register('c', 0, 2)), move(Register('r', 1, 1), Register('c', 0, 3)),
          alu('add.u', pointer, pointer, offset), Instruction('stg', (), (Source(pointer), Source(value)), fields={'TYPE': mesa.TYPE_U32,
            'OFF': 0, 'SIZE': 1}),
          Instruction('end', (), ())]
  dispatch = Dispatch(
    Shader(
      code=b'',
      layout=RegisterLayout(64),
      constants=(private.base & 0xffffffff, private.base >> 32, address & 0xffffffff, address >> 32),
      workgroup_id_register=0,
      private_memory=private,
    ), (groups, 1, 1), (1, 1, 1))
  dispatch.__dict__['program'] = IR3Program(body)
  pin = Pinned(((address, address + ctypes.sizeof(output)), (private.base, private.base + private.per_sp)))
  dispatch.execute(pin)
  # A physical-slot alias observes that slot's owner, not the querying workgroup's logical private storage.
  # Sequential dispatch leaves slot one untouched; concurrent groups occupy distinct slots on the same SP.
  expected = (group if group % 2 == 0 else 0 for group in range(groups)) if batch_lanes == 1 else (
    group // batch_lanes * batch_lanes + group % 2 for group in range(groups))
  assert tuple(output) == tuple(expected)

def test_dispatch_failure_releases_pin_and_stops(monkeypatch):
  pin, visited = Pinned(()), []
  def execute(workgroup, program):
    assert pin.live
    visited.append(workgroup.workgroup_id)
    if workgroup.workgroup_id[0] == 1: raise ValueError('workgroup failure')
  monkeypatch.setattr(DispatchedWorkgroup, 'execute', execute)
  dispatch = Dispatch(Shader(code=b'', layout=RegisterLayout(64)), (256, 1, 1), (1, 1, 1))
  dispatch.__dict__['program'] = IR3Program((Instruction('end', (), ()),))
  with pytest.raises(ValueError, match='workgroup failure'): dispatch.execute(pin)
  assert visited == [(0, 0, 0), (1, 0, 0)] and not pin.live

from test.qcom.test_emu import make_batch
from array import array

import pytest

from tinygrad.runtime.autogen import mesa
from test.mockgpu.qcom.emu import (Dispatch, IR3Program, RegisterLayout, Shader, WorkgroupBatch)
from test.mockgpu.qcom.ir3 import IR3Instruction, IR3Register, IR3Source

# Independently checked with Mesa 25.2.7's A630 disassembler, not our decoder/encoder:
# mov.u32u32 r48.x, r0.x; mov.u32u32 r1.x, r48.x; end.
WRITE = bytes.fromhex('00000000c0c00c20')
READ = bytes.fromhex('c000000004c00c20')
END = bytes.fromhex('0000000000000003')
SOURCE, SHARED, RESULT = (IR3Register('r', number, 0) for number in (0, 48, 1))


@pytest.mark.parametrize('wave_size', [64, 128])
@pytest.mark.parametrize('merged', [False, True])
@pytest.mark.parametrize('active,predicate,expected', [(0, 15, 99), (1, 15, 11), (15, 15, 11), (10, 12, 14)])
def test_binary_shared_move_selects_first_enabled_fiber(wave_size, merged, active, predicate, expected):
  # Mesa ir3.h:95 and ir3_lower_subgroups.c:266: one shared value, MOV selects first active fiber.
  wave = make_batch(4, RegisterLayout(wave_size, mergedregs=merged))
  wave.write_fibers(SOURCE, array('I', [11, 12, 13, 14]))
  wave.write_register(SHARED, 0, 99)
  wave.waves[0].active_bits, wave.waves[0].predicate_bits = active, predicate
  IR3Program.from_binary(WRITE + END).execute(wave)
  wave.waves[0].reset()
  IR3Program.from_binary(READ + END).execute(wave)
  assert list(wave.read_lanes(RESULT, slice(0, wave.fiber_count))) == [expected] * 4
  assert len(wave.register_view(SHARED)) == 1


@pytest.mark.parametrize('merged', [False, True])
def test_shared_halves_alias_shared_full_registers_not_ordinary_registers(merged):
  # Mesa ir3_reg_file_offset puts shared halves/full words in one separate aliasing domain, even without mergedregs.
  wave = make_batch(2, RegisterLayout(64, mergedregs=merged))
  ordinary = IR3Register('r', 24, 0)
  wave.write_register(ordinary, 0, 0xdeadbeef)
  wave.write_register(ordinary, 1, 0xcafef00d)
  for component in range(32):
    half = IR3Register('hr', 48 + component // 4, component % 4)
    full = IR3Register('r', 48 + component // 8, component // 2 % 4)
    wave.write_register(full, 0, 0xabcd1234)
    instruction = IR3Instruction('mov-immed', (half,), (IR3Source(0x5678),),
                                 fields={'SRC_TYPE': mesa.TYPE_U16, 'DST_TYPE': mesa.TYPE_U16})
    wave.waves[0].active_bits = 2
    IR3Program((instruction, IR3Instruction('end', (), ()))).execute(wave)
    expected = 0x56781234 if component % 2 else 0xabcd5678
    assert [wave.read_register(full, lane) for lane in range(2)] == [expected] * 2
    wave.waves[0].reset()
  assert list(wave.read_lanes(ordinary, slice(0, wave.fiber_count))) == [0xdeadbeef, 0xcafef00d]


@pytest.mark.parametrize('wave_size', [64, 128])
@pytest.mark.parametrize('group_size', [3, 65, 129])
def test_shared_values_are_per_wave_including_partial_batched_workgroups(wave_size, group_size):
  batch = make_batch(group_size, RegisterLayout(wave_size, mergedregs=True), group_capacity=3, local_memory_size=1)
  for live_groups in (3, 1, 2):
    batch.reset_batch(live_groups)
    batch.write_fibers(SOURCE, array('I', range(100, 100 + batch.fiber_count)))
    expected = []
    index = 0
    # Derive expected wave boundaries from launch dimensions, not the state's wave objects.
    for group in range(live_groups):
      for local in range(0, group_size, wave_size):
        first, count = group * group_size + local, min(wave_size, group_size - local)
        batch.write_register(SHARED, first, 99)
        selected = min(1, count - 1)
        batch.workgroups[group][local // wave_size].active_bits = 0 if index == 1 else 1 << selected
        expected.extend([99 if index == 1 else 100 + first + selected] * count)
        index += 1
    IR3Program.from_binary(WRITE + END).execute(batch)
    batch.reset_batch(live_groups)
    IR3Program.from_binary(READ + END).execute(batch)
    assert list(batch.read_lanes(RESULT, slice(0, batch.fiber_count))) == expected


@pytest.mark.parametrize('wave_size', [64, 128])
def test_dispatch_loads_workgroup_ids_into_each_waves_shared_registers(wave_size):
  dispatch = Dispatch(Shader(READ + END, RegisterLayout(wave_size), workgroup_id_register=48), (3, 1, 1), (65, 1, 1))
  batch = WorkgroupBatch(dispatch, 3)
  for groups in (((7, 8, 9), (10, 11, 12), (13, 14, 15)), ((23, 24, 25),)):
    batch.initialize(groups)
    dispatch.program.execute(batch)
    assert list(batch.read_lanes(RESULT, slice(0, batch.fiber_count))) == [group[0] for group in groups for _ in range(65)]
    for lane in range(batch.fiber_count):
      assert tuple(batch.read_register(IR3Register('r', 48, component), lane) for component in range(3)) == groups[lane // 65]


def test_shared_move_repeat_preserves_first_fiber_selection():
  wave = make_batch(2, RegisterLayout(64))
  for component in range(2):
    wave.write_fibers(SOURCE.offset(component), array('I', [11 + component, 21 + component]))
  instruction = IR3Instruction('mov-gpr', (SHARED,), (IR3Source(SOURCE, repeat=True),),
                               fields={'SRC_TYPE': mesa.TYPE_U32, 'DST_TYPE': mesa.TYPE_U32, 'REPEAT': 1})
  IR3Program((instruction, IR3Instruction('end', (), ()))).execute(wave)
  for component in range(2): assert list(wave.read_lanes(SHARED.offset(component), slice(None))) == [11 + component] * 2


def test_shared_float_conversion_checks_only_selected_source():
  wave = make_batch(2, RegisterLayout(64))
  wave.write_fibers(SOURCE, array('I', [0x40000000, 0x7fc00000]))  # 2.0, NaN
  instruction = IR3Instruction('mov-gpr', (SHARED,), (IR3Source(SOURCE),),
                               fields={'SRC_TYPE': mesa.TYPE_F32, 'DST_TYPE': mesa.TYPE_S32})
  program = IR3Program((instruction, IR3Instruction('end', (), ())))
  program.execute(wave)
  assert list(wave.read_lanes(SHARED, slice(None))) == [2, 2]
  wave.waves[0].reset()
  wave.waves[0].active_bits = 2
  with pytest.raises(ValueError, match='NaN'): program.execute(wave)
  assert list(wave.read_lanes(SHARED, slice(None))) == [2, 2]


def test_unsupported_shared_destination_does_not_silently_execute_as_lane_private():
  wave = make_batch(2, RegisterLayout(64))
  wave.write_register(SHARED, 0, 99)
  instruction = IR3Instruction('add.u', (SHARED,), (IR3Source(1), IR3Source(2)))
  with pytest.raises(NotImplementedError, match='shared-register writes'):
    IR3Program((instruction, IR3Instruction('end', (), ()))).execute(wave)
  assert list(wave.read_lanes(SHARED, slice(None))) == [99, 99]

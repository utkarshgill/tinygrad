from test.qcom.test_emu import make_batch
import struct
import pytest
from tinygrad.runtime.autogen import mesa
from test.mockgpu.qcom.emu import IR3Program, RegisterLayout
from test.mockgpu.qcom.ir3 import IR3Instruction as Instruction, IR3Register as Register, IR3Source as Source

def reg(number, kind='r', component=0): return Register(kind, number, component)
def alu(category, name, dst, *srcs): return Instruction(name, (dst,), tuple((Source(src) for src in srcs)))
def move(dst, src, src_type=mesa.TYPE_U32, dst_type=mesa.TYPE_U32):
  return Instruction('mov-immed' if isinstance(src, int) else 'mov-gpr', (dst,), (Source(src),), fields={'SRC_TYPE': src_type, 'DST_TYPE': dst_type})
END = Instruction('end', (), ())

@pytest.mark.parametrize('merged', [False, True])
@pytest.mark.parametrize('lanes', [4, 64, 128])
@pytest.mark.parametrize('active', [0, 0b0101, -1])
@pytest.mark.parametrize('body', [(alu(2, 'add.u', reg(0), reg(1), 7), alu(2, 'xor.b', reg(2), reg(0), reg(2)), alu(2, 'add.u', reg(1), reg(2),
  reg(0))), (alu(2, 'add.u', reg(0, 'hr'), reg(0, 'hr'), 1), alu(2, 'xor.b', reg(2), reg(0), reg(1)), alu(2, 'add.u', reg(0, 'hr', 1), reg(0,
    'hr', 1), 3)), (alu(2, 'mul.f', reg(0), reg(0), reg(1)), alu(2, 'add.f', reg(0), reg(0), reg(2))), (alu(3, 'mad.f32', reg(0), reg(0), reg(1),
      reg(2)), alu(3, 'mad.f32', reg(3), reg(1), reg(2), reg(3))), (move(reg(0), 2147483648), alu(4, 'sin', reg(1), reg(0))), (move(reg(0),
        2147483648), alu(2, 'mul.f', reg(1), reg(0), reg(3))), (Instruction('swz', (reg(1), reg(0)), (Source(reg(0)), Source(reg(1))),
          fields={'SRC_TYPE': mesa.TYPE_U32, 'DST_TYPE': mesa.TYPE_U32}), alu(2, 'xor.b', reg(2), reg(0), reg(1))), (alu(2, 'add.f', reg(0,
            'hr'), reg(0), reg(1)), move(reg(2), reg(0, 'hr'), mesa.TYPE_F16, mesa.TYPE_F32)), (alu(2, 'mul.f', reg(0, 'hr'), reg(0), reg(1)),
              move(reg(2), reg(0, 'hr'), mesa.TYPE_F16, mesa.TYPE_F32)), (move(reg(0, 'hr'), reg(0), mesa.TYPE_F32, mesa.TYPE_F16), move(reg(2),
                reg(0, 'hr'), mesa.TYPE_F16, mesa.TYPE_F32)), (Instruction('mov-gpr', (reg(0, 'hr'),), (Source(reg(0)),),
                  fields={'ROUND': mesa.ROUND_EVEN, 'SRC_TYPE': mesa.TYPE_F32, 'DST_TYPE': mesa.TYPE_F16}), move(reg(2), reg(0, 'hr'),
                    mesa.TYPE_F16, mesa.TYPE_F32))])
def test_sequence_matches_instruction_boundaries(merged, lanes, active, body):
  layout = RegisterLayout(128 if lanes == 128 else 64, mergedregs=merged)
  states = [make_batch(lanes, layout) for _ in range(2)]
  for wave in states:
    for kind, view in wave._views.items():
      if kind != 'c': view.cast('B')[:] = bytes(view.nbytes)
    wave.waves[0].active_bits = active & ((1 << lanes) - 1)
    for fiber in range(lanes):
      for number, value in enumerate((1.0000001192092896, 0.9999998807907104, -1.0, 3.25)):
        wave.write_register(reg(number), fiber, struct.unpack('<I', struct.pack('<f', value))[0] + fiber % 3)
  IR3Program((*body, END)).execute(states[0])
  for instruction in body:
    states[1].waves[0].pc, states[1].waves[0].done = 0, False
    IR3Program((instruction, END)).execute(states[1])
  for bank in states[0]._views:
    assert bytes(states[0]._views[bank]) == bytes(states[1]._views[bank]), bank

def test_sequence_commits_before_unsupported_instruction():
  wave = make_batch(1, RegisterLayout(64))
  body = (move(reg(0), 4), alu(2, 'add.u', reg(0), reg(0), 3),
          alu(2, 'not_implemented', reg(1), reg(0), 0), END)
  with pytest.raises(NotImplementedError): IR3Program(body).execute(wave)
  assert wave.waves[0].pc == 2 and wave.read_register(reg(0), 0) == 7

@pytest.mark.parametrize('merged', [False, True])
def test_sequence_reads_its_register_operands(merged):
  layout = RegisterLayout(64, mergedregs=merged)
  bodies = [(alu(2, 'add.u', reg(n), reg(n + 1), 7), alu(2, 'xor.b', reg(n + 2), reg(n), reg(n + 1))) for n in (0, 4)]
  for n, body in zip((0, 4), bodies):
    wave = make_batch(1, layout)
    wave.write_register(reg(n + 1), 0, 13)
    IR3Program((*body, END)).execute(wave)
    assert wave.read_register(reg(n), 0) == 20
    assert wave.read_register(reg(n + 2), 0) == 20 ^ 13

@pytest.mark.parametrize('half', [False, True])
def test_sequence_rounds_at_each_instruction(half):
  kind = 'hr' if half else 'r'
  wave = make_batch(1, RegisterLayout(64))
  left, right, result = reg(0, kind), reg(1, kind), reg(2)
  def bits(value): return int.from_bytes(struct.pack('<e' if half else '<f', value), 'little')
  wave.write_register(left, 0, bits(2048.0))
  wave.write_register(right, 0, bits(1.0))
  IR3Program((alu(2, 'add.f', result, left, right),
              alu(2, 'add.f', result, result, -2048.0), END)).execute(wave)
  assert wave.read_register(result, 0) == struct.unpack('<I', struct.pack('<f', 0.0 if half else 1.0))[0]

@pytest.mark.parametrize('merged', [False, True])
@pytest.mark.parametrize('demotion', [False, True])
def test_sequence_reads_its_half_constants(merged, demotion):
  layout = RegisterLayout(64, mergedregs=merged, constant_demotion=demotion)
  bodies = [(alu(2, 'add.f', reg(n, 'hr'), reg(n + 4, 'hr'), reg(n, 'hc', 1)),
             alu(2, 'add.f', reg(n + 1), reg(n, 'hr'), reg(n, 'hc'))) for n in (0, 8)]
  for n, body in zip((0, 8), bodies):
    constants = [0] * 1024
    for component, value in enumerate((0x3f800000, 0x40000000)):
      _, cell, _ = layout.location(reg(n, 'hc', component))
      constants[cell] = value if demotion else 0x3c004000
    wave = make_batch(1, layout, constants=tuple(constants))
    wave.write_register(reg(n + 4, 'hr'), 0, 0x3e00)  # 1.5
    IR3Program((*body, END)).execute(wave)
    assert wave.read_register(reg(n, 'hr'), 0) == (0x4300 if demotion else 0x4100)
    assert wave.read_register(reg(n + 1), 0) == 0x40900000  # 4.5

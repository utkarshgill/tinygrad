import ctypes, math, struct
import pytest

import test.mockgpu.qcom.emu as emu
from test.mockgpu.qcom.emu import IR3Instruction, IR3RegisterFile, decode_ir3, execute_instructions, local_id_regs, workgroup_id_regs
from test.mockgpu.qcom.qcomgpu import ImageDescriptor, SamplerDescriptor
from tinygrad.runtime.autogen import mesa


def _bits(*values): return [struct.unpack('<I', struct.pack('<f', value))[0] for value in values]
def _half_bits(*values): return [struct.unpack('<H', struct.pack('<e', value))[0] for value in values]
def _floats(values): return [struct.unpack('<f', struct.pack('<I', value))[0] for value in values]


@pytest.mark.parametrize('code, name, dst, srcs', (
  ('0b0010000b081850', 'add.f', ('r', 2, 3), (('r', 2, 3), ('r', 4, 0))),  # (sy)(nop3) add.f r2.w, r2.w, r4.x
  ('020000000f003041', 'floor.f', ('r', 3, 3), (('r', 0, 2),)),           # floor.f r3.w, r0.z
  ('0200000010009080', 'sin', ('r', 4, 0), (('r', 0, 2),)),              # sin r4.x, r0.z
  ('4a0000005d00b041', 'trunc.f', ('r', 23, 1), (('r', 18, 2),)),          # trunc.f r23.y, r18.z
  ('450000005e400520', 'cov.f32s32', ('r', 23, 2), (('r', 17, 1),)),      # cov.f32s32 r23.z, r17.y
  ('010000000a400920', 'cov.u16s32', ('r', 2, 2), (('hr', 0, 1),)),       # cov.u16s32 r2.z, hr0.y
))
def test_decode_scalar_forms(code, name, dst, srcs):
  inst = decode_ir3(bytes.fromhex(code))[0]
  assert (inst.name, inst.dst, inst.srcs) == (name, dst, srcs)


def test_half_multiply_with_half_destination():
  inst = decode_ir3(bytes.fromhex('1500180015036840'))[0]  # (rpt3)mul.f hr5.y, hr5.y, (r)hr6.x
  assert (inst.name, inst.dst, inst.srcs, inst.repeat, inst.repeat_srcs) == \
    ('mul.f16', ('hr', 5, 1), (('hr', 5, 1), ('hr', 6, 0)), 3, (False, True))


@pytest.mark.parametrize('code, name', (
  ('0f0000000f001090', 'rcp'),       # (sy)rcp r3.w, r3.w
  ('0d0000000d400530', 'cov.f32s32'), # (sy)cov.f32s32 r3.y, r3.y
))
def test_decode_scheduling_flag(code, name):
  inst = decode_ir3(bytes.fromhex(code))[0]
  assert inst.name == name and inst.sy


def test_decode_move_shared_sync_flag():
  inst = decode_ir3(bytes.fromhex('0a00000004d04c20'))[0]  # (ss)mov.u32u32 r1.x, 10
  assert inst.name == 'mov.u32u32' and inst.ss


@pytest.mark.parametrize('code, name', (
  ('0c4000000c084843', 'absneg.s'),  # cat2
  ('04b00400050c0165', 'shrg'),     # cat3
  ('0200000010007080', 'exp2'),     # cat4
))
def test_decode_preserves_shared_sync_flag(code, name):
  encoded = int.from_bytes(bytes.fromhex(code), 'little') | 1 << 44
  inst = decode_ir3(encoded.to_bytes(8, 'little'))[0]
  assert inst.name == name and inst.ss


def test_decode_half_global_load_scheduling_flag():
  inst = decode_ir3(bytes.fromhex('010081010b0004d0'))[0]  # (sy)ldg.u16 hr2.w, g[r1.x], 1
  assert (inst.name, inst.dst, inst.srcs, inst.sy) == \
    ('ldg.u16', ('hr', 2, 3), (('r', 1, 0), 0, 1), True)


def test_invalid_encoding_fails_closed():
  with pytest.raises(ValueError, match='invalid IR3 instruction encoding'):
    decode_ir3(bytes.fromhex('ffffffffffffffff'))


@pytest.mark.parametrize('code', (
  '0a00000004c04e20',  # mov.u32u32 r<a0.x + 4>, 10
  '0a08000004c00c20',  # mov.u32u32 r1.x, r<a0.x + 10>
  '04a80400050c0165',  # (nop3)shrg r1.y, r<a0.x + 4>, r0.z, r1.x
))
def test_relative_register_fails_closed(code):
  with pytest.raises(NotImplementedError, match='relative IR3 register'):
    decode_ir3(bytes.fromhex(code))


@pytest.mark.parametrize('merged_regs', (False, True))
def test_swizzle_moves_sources_in_parallel(merged_regs):
  left, right = ('r', 0, 0), ('r', 0, 1)
  inst = IR3Instruction('swz.u32u32', (right, left), (left, right), False, 0)
  regs = {left: [1, 2], right: [3, 4]}
  execute_instructions([inst], regs, 2, merged_regs=merged_regs)
  assert regs[left] == [3, 4]
  assert regs[right] == [1, 2]


def test_repeat_and_source_modifiers():
  dst, lhs, repeated_lhs, rhs = ('r', 2, 0), ('r', 0, 0), ('r', 0, 1), ('r', 1, 0)
  inst = IR3Instruction('add.f', dst, (lhs, rhs), False, 0, repeat=1, repeat_srcs=(True, False),
                        sat=True, src_neg=(False, True), src_abs=(False, True))
  regs = {lhs: _bits(2.0, 0.5), repeated_lhs: _bits(5.0, 1.0), rhs: _bits(-1.0, -2.0)}
  execute_instructions([inst], regs, 2)
  assert _floats(regs[dst]) == [1.0, 0.0]
  assert _floats(regs[('r', 2, 1)]) == [1.0, 0.0]


def test_saturation_maps_nan_and_negative_zero_to_positive_zero():
  lhs, rhs, dst = ('r', 0, 0), ('r', 1, 0), ('r', 2, 0)
  inst = IR3Instruction('add.f', dst, (lhs, rhs), False, 0, sat=True,
                        src_neg=(False, False), src_abs=(False, False))
  regs = {lhs: [0x7fc00000, 0x80000000, *_bits(2.0, -2.0)], rhs: [0, 0, 0, 0]}
  execute_instructions([inst], regs, 4)
  assert regs[dst] == [0, 0, _bits(1.0)[0], 0]


def test_float_sign_preserves_zero_sign_and_clears_nan():
  source, dst = ('r', 0, 0), ('r', 1, 0)
  inst = IR3Instruction('sign.f', dst, (source,), False, 0,
                        src_neg=(False,), src_abs=(False,))
  regs = {source: [0x7fc00000, 0, 0x80000000, *_bits(2.0, -2.0)]}
  execute_instructions([inst], regs, 5)
  assert regs[dst] == [0, 0, 0x80000000, *_bits(1.0, -1.0)]


def test_bitwise_immediate_is_sign_extended():
  inst = decode_ir3(bytes.fromhex('0d00fe270d089843'))[0]  # (nop3)and.b r3.y, r3.y, -2
  assert (inst.name, inst.dst, inst.srcs) == ('and.b', ('r', 3, 1), (('r', 3, 1), -2))
  regs = {('r', 3, 1): [0xffffffff, 0xfffffffc, 3, 2]}
  execute_instructions([inst], regs, 4)
  assert regs[('r', 3, 1)] == [0xfffffffe, 0xfffffffc, 2, 2]


def test_half_bitwise_xor():
  inst = decode_ir3(bytes.fromhex('000001000008e843'))[0]  # (nop3)xor.b hr0.x, hr0.x, hr0.y
  assert (inst.name, inst.dst, inst.srcs) == ('xor.b', ('hr', 0, 0), (('hr', 0, 0), ('hr', 0, 1)))
  regs = {('hr', 0, 0): [0, 0xffff, 0x1234], ('hr', 0, 1): [0xffff, 0xffff, 0x00ff]}
  execute_instructions([inst], regs, 3)
  assert regs[('hr', 0, 0)] == [0xffff, 0, 0x12cb]


def test_repeated_bitwise_xor():
  inst = decode_ir3(bytes.fromhex('020008000a09f853'))[0]  # (sy)(rpt1)xor.b r2.z, (r)r0.z, (r)r2.x
  assert (inst.name, inst.dst, inst.srcs, inst.repeat, inst.repeat_srcs) == \
    ('xor.b', ('r', 2, 2), (('r', 0, 2), ('r', 2, 0)), 1, (True, True))
  regs = {
    ('r', 0, 2): [0xaaaaaaaa, 0x12345678], ('r', 0, 3): [0xffffffff, 0],
    ('r', 2, 0): [0x55555555, 0x11111111], ('r', 2, 1): [0x00ff00ff, 0xffffffff],
  }
  execute_instructions([inst], regs, 2)
  assert regs[('r', 2, 2)] == [0xffffffff, 0x03254769]
  assert regs[('r', 2, 3)] == [0xff00ff00, 0xffffffff]


def test_bitwise_not_scheduling_flag():
  inst = decode_ir3(bytes.fromhex('0d0000003910d043'))[0]  # (ss)not.b r14.y, r3.y
  assert (inst.name, inst.dst, inst.srcs, inst.ss) == \
    ('not.b', ('r', 14, 1), (('r', 3, 1),), True)
  regs = {('r', 3, 1): [0, 0xffffffff, 0x12345678]}
  execute_instructions([inst], regs, 3)
  assert regs[('r', 14, 1)] == [0xffffffff, 0, 0xedcba987]


def test_count_leading_zero_bits():
  inst = decode_ir3(bytes.fromhex('100000001200b046'))[0]  # clz.b r4.z, r4.x
  assert (inst.name, inst.dst, inst.srcs) == ('clz.b', ('r', 4, 2), (('r', 4, 0),))
  regs = {('r', 4, 0): [0, 1, 2, 0x00f00000, 0x80000000, 0xffffffff]}
  execute_instructions([inst], regs, 6)
  assert regs[('r', 4, 2)] == [0xffffffff, 31, 30, 8, 0, 0]


def test_repeated_count_leading_zero_bits():
  inst = decode_ir3(bytes.fromhex('130000002a09b056'))[0]  # (sy)(rpt1)clz.b r10.z, (r)r4.w
  assert (inst.name, inst.dst, inst.srcs, inst.repeat, inst.repeat_srcs, inst.sy) == \
    ('clz.b', ('r', 10, 2), (('r', 4, 3),), 1, (True,), True)
  regs = {('r', 4, 3): [1, 0x80000000], ('r', 5, 0): [0x10, 0]}
  execute_instructions([inst], regs, 2)
  assert regs[('r', 10, 2)] == [31, 0]
  assert regs[('r', 10, 3)] == [27, 0xffffffff]


def test_repeated_half_bitwise_not():
  inst = decode_ir3(bytes.fromhex('01000000010bc043'))[0]  # (rpt3)not.b hr0.y, (r)hr0.y
  assert (inst.name, inst.dst, inst.srcs, inst.repeat, inst.repeat_srcs) == \
    ('not.b', ('hr', 0, 1), (('hr', 0, 1),), 3, (True,))
  regs = {('hr', 0, 1): [0], ('hr', 0, 2): [0xffff], ('hr', 0, 3): [0x1234], ('hr', 1, 0): [0xff00]}
  execute_instructions([inst], regs, 1)
  assert [regs[dst][0] for dst in (('hr', 0, 1), ('hr', 0, 2), ('hr', 0, 3), ('hr', 1, 0))] == \
    [0xffff, 0, 0xedcb, 0x00ff]


def test_left_shift_register_source():
  inst = decode_ir3(bytes.fromhex('0f0012000f08d856'))[0]  # (sy)(nop3)shl.b r3.w, r3.w, r4.z
  assert (inst.name, inst.dst, inst.srcs) == \
    ('shl.b', ('r', 3, 3), (('r', 3, 3), ('r', 4, 2)))
  regs = {('r', 3, 3): [1, 2, 3], ('r', 4, 2): [0, 2, 4]}
  execute_instructions([inst], regs, 3)
  assert regs[('r', 3, 3)] == [1, 8, 48]


def test_right_shift_register_source():
  inst = decode_ir3(bytes.fromhex('0f0012000f08f856'))[0]  # (sy)(nop3)shr.b r3.w, r3.w, r4.z
  assert (inst.name, inst.dst, inst.srcs) == \
    ('shr.b', ('r', 3, 3), (('r', 3, 3), ('r', 4, 2)))
  regs = {('r', 3, 3): [8, 16, 32], ('r', 4, 2): [1, 2, 3]}
  execute_instructions([inst], regs, 3)
  assert regs[('r', 3, 3)] == [4, 4, 4]


def test_repeated_left_shift_register_sources():
  inst = decode_ir3(bytes.fromhex('0e001200160bd856'))[0]  # (sy)(rpt3)shl.b r5.z, (r)r3.z, (r)r4.z
  assert (inst.name, inst.dst, inst.srcs, inst.repeat, inst.repeat_srcs) == \
    ('shl.b', ('r', 5, 2), (('r', 3, 2), ('r', 4, 2)), 3, (True, True))
  regs = {
    ('r', 3, 2): [1], ('r', 3, 3): [2], ('r', 4, 0): [3], ('r', 4, 1): [4],
    ('r', 4, 2): [0], ('r', 4, 3): [2], ('r', 5, 0): [8], ('r', 5, 1): [31],
  }
  execute_instructions([inst], regs, 1)
  assert [regs[dst][0] for dst in (('r', 5, 2), ('r', 5, 3), ('r', 6, 0), ('r', 6, 1))] == [1, 8, 768, 0]


def test_repeated_logical_right_shift_immediate():
  inst = decode_ir3(bytes.fromhex('240010204109f046'))[0]  # (rpt1)shr.b r16.y, (r)r9.x, 16
  assert (inst.name, inst.dst, inst.srcs, inst.repeat, inst.repeat_srcs) == \
    ('shr.b', ('r', 16, 1), (('r', 9, 0), 16), 1, (True, False))
  regs = {('r', 9, 0): [0x12345678], ('r', 9, 1): [0x9abcdef0]}
  execute_instructions([inst], regs, 1)
  assert [regs[dst][0] for dst in (('r', 16, 1), ('r', 16, 2))] == [0x1234, 0x9abc]


def test_half_right_shift_uses_source_width_before_full_conversion():
  decoded = decode_ir3(bytes.fromhex('0b0007200b48e846'))[0]  # (nop3)shr.b r2.w, hr2.w, h(7)
  assert (decoded.dst, decoded.srcs[0]) == (('r', 2, 3), ('hr', 2, 3))
  inst = IR3Instruction('shr.b', decoded.dst, (decoded.srcs[0], 16), False, 0)
  regs = {('hr', 2, 3): [0x8001]}
  execute_instructions([inst], regs, 1)
  assert regs[('r', 2, 3)] == [0x8001]


def test_full_right_shift_uses_source_width_before_half_conversion():
  inst = decode_ir3(bytes.fromhex('0f0012000f48f856'))[0]  # (sy)(nop3)shr.b hr3.w, r3.w, r4.z
  regs = {('r', 3, 3): [0x80010000], ('r', 4, 2): [16]}
  execute_instructions([inst], regs, 1)
  assert regs[('hr', 3, 3)] == [0x8001]


def test_repeated_arithmetic_right_shift_register_sources():
  inst = decode_ir3(bytes.fromhex('0e001200160b1857'))[0]  # (sy)(rpt3)ashr.b r5.z, (r)r3.z, (r)r4.z
  assert (inst.name, inst.dst, inst.srcs, inst.repeat, inst.repeat_srcs) == \
    ('ashr.b', ('r', 5, 2), (('r', 3, 2), ('r', 4, 2)), 3, (True, True))
  regs = {
    ('r', 3, 2): [0xfffffff8], ('r', 3, 3): [0xfffffff0], ('r', 4, 0): [32], ('r', 4, 1): [64],
    ('r', 4, 2): [1], ('r', 4, 3): [2], ('r', 5, 0): [3], ('r', 5, 1): [4],
  }
  execute_instructions([inst], regs, 1)
  assert [regs[dst][0] for dst in (('r', 5, 2), ('r', 5, 3), ('r', 6, 0), ('r', 6, 1))] == \
    [0xfffffffc, 0xfffffffc, 4, 4]


def test_shift_right_or_immediate():
  inst = decode_ir3(bytes.fromhex('04b00400050c0165'))[0]  # (nop3)shrg r1.y, 4, r0.z, r1.x
  assert (inst.name, inst.dst, inst.srcs) == ('shrg', ('r', 1, 1), (4, ('r', 0, 2), ('r', 1, 0)))
  regs = {('r', 0, 2): [0x12345678, 0x80000000], ('r', 1, 0): [0x80000000, 1]}
  execute_instructions([inst], regs, 2)
  assert regs[('r', 1, 1)] == [0x81234567, 0x08000001]


def test_shift_right_or_register():
  inst = decode_ir3(bytes.fromhex('02a00c000c8c0365'))[0]  # (nop3)shrg r3.x, r0.z, r1.w, r3.x
  assert (inst.name, inst.dst, inst.srcs) == \
    ('shrg', ('r', 3, 0), (('r', 0, 2), ('r', 1, 3), ('r', 3, 0)))
  regs = {('r', 0, 2): [4, 36], ('r', 1, 3): [0x12345678, 0x80000000], ('r', 3, 0): [0x80000000, 1]}
  execute_instructions([inst], regs, 2)
  assert regs[('r', 3, 0)] == [0x81234567, 0x08000001]


def test_shift_left_or_immediate():
  inst = decode_ir3(bytes.fromhex('04b00400050c8165'))[0]  # (nop3)shlg r1.y, 4, r0.z, r1.x
  assert (inst.name, inst.dst, inst.srcs) == ('shlg', ('r', 1, 1), (4, ('r', 0, 2), ('r', 1, 0)))
  regs = {('r', 0, 2): [0x01234567, 0x80000000], ('r', 1, 0): [8, 1]}
  execute_instructions([inst], regs, 2)
  assert regs[('r', 1, 1)] == [0x12345678, 1]


def test_shift_left_or_half_sources():
  inst = decode_ir3(bytes.fromhex('0830020003808165'))[0]  # shlg hr0.w, 8, hr0.w, hr0.z
  assert (inst.name, inst.dst, inst.srcs) == ('shlg', ('hr', 0, 3), (8, ('hr', 0, 3), ('hr', 0, 2)))
  regs = {('hr', 0, 3): [0x1234, 0xffff], ('hr', 0, 2): [0x56, 1]}
  execute_instructions([inst], regs, 2)
  assert regs[('hr', 0, 3)] == [0x3456, 0xff01]


@pytest.mark.parametrize('code, name, expected', (
  ('04b00400050c0164', 'shrm', 0x01030507),
  ('04b00400050c8164', 'shlm', 0x03050700),
))
def test_shift_and_immediate(code, name, expected):
  inst = decode_ir3(bytes.fromhex(code))[0]
  assert (inst.name, inst.dst, inst.srcs) == (name, ('r', 1, 1), (4, ('r', 0, 2), ('r', 1, 0)))
  regs = {('r', 0, 2): [0x12345678], ('r', 1, 0): [0x0f0f0f0f]}
  execute_instructions([inst], regs, 1)
  assert regs[('r', 1, 1)] == [expected]


def test_repeated_shift_right_or():
  # This sets REPEAT=1 and repeats the first two sources in Mesa's generated register-shift instruction.
  inst = decode_ir3(bytes.fromhex('02a00a000c8d0365'))[0]
  assert (inst.name, inst.dst, inst.srcs, inst.repeat, inst.repeat_srcs) == \
    ('shrg', ('r', 3, 0), (('r', 0, 2), ('r', 1, 3), ('r', 2, 2)), 1, (True, True, False))
  regs = {('r', 0, 2): [4], ('r', 0, 3): [8], ('r', 1, 3): [0x12345678], ('r', 2, 0): [0xabcdef00],
          ('r', 2, 2): [0x80000000]}
  execute_instructions([inst], regs, 1)
  assert (regs[('r', 3, 0)], regs[('r', 3, 1)]) == ([0x81234567], [0x80abcdef])


@pytest.mark.parametrize('code, ss', (
  ('0228284028041040', False),  # (sat)add.f r10.x, (1.0), (neg)r10.x
  ('0228274027141040', True),   # (ss)(sat)add.f r9.w, (1.0), (neg)r9.w
))
def test_decode_saturated_add(code, ss):
  inst = decode_ir3(bytes.fromhex(code))[0]
  assert inst.name == 'add.f' and inst.sat and inst.ss == ss
  assert inst.srcs[0] == 1.0 and inst.src_neg == (False, True)


def test_half_input_add_rounds_before_full_conversion():
  inst = decode_ir3(bytes.fromhex('0b0010000b480850'))[0]  # (sy)(nop3)add.f r2.w, hr2.w, hr4.x
  regs = {('hr', 2, 3): [0x3c00], ('hr', 4, 0): [0x1000]}
  execute_instructions([inst], regs, 1)
  assert regs[('r', 2, 3)] == [0x3f800000]


def test_full_input_add_rounds_before_half_conversion():
  inst = decode_ir3(bytes.fromhex('0b0010000b481850'))[0]  # (sy)(nop3)add.f hr2.w, r2.w, r4.x
  regs = {('r', 2, 3): _bits(1.0), ('r', 4, 0): _bits(0.00048828125)}
  execute_instructions([inst], regs, 1)
  assert regs[('hr', 2, 3)] == [0x3c00]


def test_log10_multiplier_immediate():
  inst = decode_ir3(bytes.fromhex('1800092818107040'))[0]  # (ss)mul.f r6.x, r6.x, (1/log2(10))
  assert (inst.name, inst.dst, inst.srcs[0], inst.ss) == ('mul.f', ('r', 6, 0), ('r', 6, 0), True)
  assert _bits(inst.srcs[1]) == [0x3e9a209b]
  regs = {('r', 6, 0): _bits(math.log2(1000.0))}
  execute_instructions([inst], regs, 1)
  assert _floats(regs[('r', 6, 0)])[0] == pytest.approx(3.0, rel=1e-6)


def test_four_multiplier_immediate():
  inst = decode_ir3(bytes.fromhex('07000b2807087040'))[0]  # (nop1)mul.f r1.w, r1.w, (4.0)
  assert (inst.name, inst.dst, inst.srcs) == ('mul.f', ('r', 1, 3), (('r', 1, 3), 4.0))
  regs = {('r', 1, 3): _bits(-2.5, 0.0, 3.0)}
  execute_instructions([inst], regs, 3)
  assert _floats(regs[('r', 1, 3)]) == [-10.0, 0.0, 12.0]


def test_half_unsigned_subtract():
  inst = decode_ir3(bytes.fromhex('0120060006004042'))[0]  # sub.u hr1.z, h(1), hr1.z
  assert (inst.name, inst.dst, inst.srcs) == ('sub.u', ('hr', 1, 2), (1, ('hr', 1, 2)))
  regs = {('hr', 1, 2): [0, 1, 0xffff]}
  execute_instructions([inst], regs, 3)
  assert regs[('hr', 1, 2)] == [1, 0, 2]


def test_repeated_half_unsigned_subtract():
  inst = decode_ir3(bytes.fromhex('0120020002034842'))[0]  # (rpt3)sub.u hr0.z, h(1), (r)hr0.z
  assert (inst.name, inst.dst, inst.srcs, inst.repeat, inst.repeat_srcs) == \
    ('sub.u', ('hr', 0, 2), (1, ('hr', 0, 2)), 3, (False, True))
  regs = {('hr', 0, 2): [0], ('hr', 0, 3): [1], ('hr', 1, 0): [0xffff], ('hr', 1, 1): [2]}
  execute_instructions([inst], regs, 1)
  assert [regs[dst][0] for dst in (('hr', 0, 2), ('hr', 0, 3), ('hr', 1, 0), ('hr', 1, 1))] == [1, 0, 2, 0xffff]


def test_subtract_constant_register():
  inst = decode_ir3(bytes.fromhex('10101c001c005042'))[0]  # sub.u r7.x, c4.x, r7.x
  assert (inst.name, inst.dst, inst.srcs) == \
    ('sub.u', ('r', 7, 0), (('c', 4, 0), ('r', 7, 0)))
  regs = {('c', 4, 0): [10, 20], ('r', 7, 0): [3, 25]}
  execute_instructions([inst], regs, 2)
  assert regs[('r', 7, 0)] == [7, 0xfffffffb]


def test_float_greater_equal_compare():
  inst = decode_ir3(bytes.fromhex('002827000640b340'))[0]  # cmps.f.ge hr1.z, (0.0), r9.w
  assert (inst.name, inst.dst, inst.srcs) == ('cmps.f.ge', ('hr', 1, 2), (0.0, ('r', 9, 3)))
  regs = {('r', 9, 3): _bits(-1.0, 0.0, 1.0)}
  execute_instructions([inst], regs, 3)
  assert regs[('hr', 1, 2)] == [1, 1, 0]


def test_float_less_than_half_sources():
  inst = decode_ir3(bytes.fromhex('030014100c00a040'))[0]  # cmps.f.lt hr3.x, hr0.w, hc5.x
  assert (inst.name, inst.dst, inst.srcs) == ('cmps.f.lt', ('hr', 3, 0), (('hr', 0, 3), ('hc', 5, 0)))
  regs = {('hr', 0, 3): _half_bits(-2.0, 2.0), ('c', 2, 2): _half_bits(-1.0, 1.0)}
  execute_instructions([inst], regs, 2)
  assert regs[('hr', 3, 0)] == [1, 0]


def test_signed_greater_equal_half_destination():
  inst = decode_ir3(bytes.fromhex('0e0011000348bb52'))[0]  # (sy)(nop3) cmps.s.ge hr0.w, r3.z, r4.y
  assert (inst.name, inst.dst, inst.srcs) == ('cmps.s.ge', ('hr', 0, 3), (('r', 3, 2), ('r', 4, 1)))
  regs = {('r', 3, 2): [0xffffffff, 2], ('r', 4, 1): [0, 2]}
  execute_instructions([inst], regs, 2)
  assert regs[('hr', 0, 3)] == [0, 1]


def test_byte_to_signed_half_sign_extension():
  inst = decode_ir3(bytes.fromhex('0f0000000f101920'))[0]  # (ss)cov.u8s16 hr3.w, hr3.w
  assert (inst.name, inst.dst, inst.srcs, inst.ss) == \
    ('cov.u8s16', ('hr', 3, 3), (('hr', 3, 3),), True)
  regs = {('hr', 3, 3): [0, 0x7f, 0x80, 0xff, 0x1ff]}
  execute_instructions([inst], regs, 5)
  assert regs[('hr', 3, 3)] == [0, 0x7f, 0xff80, 0xffff, 0xffff]


def test_byte_to_signed_full_sign_extension():
  inst = decode_ir3(bytes.fromhex('040000000f401930'))[0]  # (sy)cov.u8s32 r3.w, hr1.x
  assert (inst.name, inst.dst, inst.srcs, inst.sy) == \
    ('cov.u8s32', ('r', 3, 3), (('hr', 1, 0),), True)
  regs = {('hr', 1, 0): [0, 0x7f, 0x80, 0xff, 0x1ff]}
  execute_instructions([inst], regs, 5)
  assert regs[('r', 3, 3)] == [0, 0x7f, 0xffffff80, 0xffffffff, 0xffffffff]


def test_decode_scalar_half_store():
  inst = decode_ir3(bytes.fromhex('00008001001dc4c0'))[0]  # stg.u16 g[r3.z], hr0.x, 1
  assert (inst.name, inst.srcs) == ('stg.u16', (('r', 3, 2), ('hr', 0, 0), 0, 1))


def test_scalar_local_memory_round_trip():
  code = bytes.fromhex(
    '00008001000306c1'  # stl.u32 l[r0.y], r0.x, 1
    '00000000000042e0'  # bar.g
    '01408001030046d0') # (sy)ldl.u32 r0.w, l[r0.y], 1
  instructions = decode_ir3(code)
  assert [(inst.name, inst.dst, inst.srcs) for inst in instructions] == [
    ('stl.u32', None, (('r', 0, 1), ('r', 0, 0), 0, 1)),
    ('bar.g', None, ()),
    ('ldl.u32', ('r', 0, 3), (('r', 0, 1), 0, 1)),
  ]
  regs = {('r', 0, 0): [0x11223344, 0xaabbccdd], ('r', 0, 1): [0, 4]}
  execute_instructions(instructions, regs, 2, local_memory_size=32 * 1024)
  assert regs[('r', 0, 3)] == [0x11223344, 0xaabbccdd]


def test_private_memory_is_lane_local():
  instructions = decode_ir3(bytes.fromhex(
    '2a3e8001a05b46c1'  # stp.u32 p[r11.y-96], r5.y, 1
    '01008601080086c0')) # ldp.u32 r2.x, p[r6.x], 1
  assert [(inst.name, inst.dst, inst.srcs) for inst in instructions] == [
    ('stp.u32', None, (('r', 11, 1), ('r', 5, 1), -96, 1)),
    ('ldp.u32', ('r', 2, 0), (('r', 6, 0), 0, 1)),
  ]
  regs = {('r', 11, 1): [100, 100], ('r', 5, 1): [0x11223344, 0xaabbccdd], ('r', 6, 0): [4, 4]}
  execute_instructions(instructions, regs, 2, private_memory_size=512)
  assert regs[('r', 2, 0)] == [0x11223344, 0xaabbccdd]


def test_local_memory_rejects_undefined_load():
  address, dst = ('r', 0, 0), ('r', 1, 0)
  inst = IR3Instruction('ldl.u32', dst, (address, 0, 1), False, 0)
  with pytest.raises(KeyError, match='undefined l memory byte'):
    execute_instructions([inst], {address: [0]}, 1, local_memory_size=32 * 1024)


def test_private_memory_rejects_out_of_range_store():
  address, value = ('r', 0, 0), ('r', 1, 0)
  inst = IR3Instruction('stp.u32', None, (address, value, 0, 1), False, 0)
  with pytest.raises(ValueError, match='exceeds p memory size'):
    execute_instructions([inst], {address: [510], value: [1]}, 1, private_memory_size=512)


def test_signed_less_than_register_sources():
  inst = decode_ir3(bytes.fromhex('0e0011000348b852'))[0]  # (sy)(nop3) cmps.s.lt hr0.w, r3.z, r4.y
  assert (inst.name, inst.dst, inst.srcs) == ('cmps.s.lt', ('hr', 0, 3), (('r', 3, 2), ('r', 4, 1)))
  regs = {('r', 3, 2): [0xffffffff, 2], ('r', 4, 1): [0, 2]}
  execute_instructions([inst], regs, 2)
  assert regs[('hr', 0, 3)] == [1, 0]


def test_signed_not_equal_half_register_sources():
  inst = decode_ir3(bytes.fromhex('030004000408a542'))[0]  # (nop1)cmps.s.ne hr1.x, hr0.w, hr1.x
  assert (inst.name, inst.dst, inst.srcs) == \
    ('cmps.s.ne', ('hr', 1, 0), (('hr', 0, 3), ('hr', 1, 0)))
  regs = {('hr', 0, 3): [0, 1, 0xffff], ('hr', 1, 0): [0, 2, 0]}
  execute_instructions([inst], regs, 3)
  assert regs[('hr', 1, 0)] == [0, 1, 1]


def test_unsigned_greater_equal_register_sources():
  inst = decode_ir3(bytes.fromhex('120011002e009342'))[0]  # cmps.u.ge r11.z, r4.z, r4.y
  assert (inst.name, inst.dst, inst.srcs) == \
    ('cmps.u.ge', ('r', 11, 2), (('r', 4, 2), ('r', 4, 1)))
  regs = {('r', 4, 2): [0, 2, 0xffffffff], ('r', 4, 1): [1, 2, 0]}
  execute_instructions([inst], regs, 3)
  assert regs[('r', 11, 2)] == [0, 1, 1]


def test_unsigned_less_than_half_sources():
  inst = decode_ir3(bytes.fromhex('0200082002008042'))[0]  # cmps.u.lt hr0.z, hr0.z, h(8)
  assert (inst.name, inst.dst, inst.srcs) == ('cmps.u.lt', ('hr', 0, 2), (('hr', 0, 2), 8))
  regs = {('hr', 0, 2): [0, 7, 8, 0xffff]}
  execute_instructions([inst], regs, 4)
  assert regs[('hr', 0, 2)] == [1, 1, 0, 0]


def test_repeated_unsigned_less_than_register_sources():
  inst = decode_ir3(bytes.fromhex('1500210003499842'))[0]  # (rpt1)cmps.u.lt hr0.w, (r)r5.y, (r)r8.y
  assert (inst.name, inst.dst, inst.srcs, inst.repeat, inst.repeat_srcs) == \
    ('cmps.u.lt', ('hr', 0, 3), (('r', 5, 1), ('r', 8, 1)), 1, (True, True))
  regs = {('r', 5, 1): [1, 3], ('r', 8, 1): [2, 3],
          ('r', 5, 2): [5, 4], ('r', 8, 2): [4, 4]}
  execute_instructions([inst], regs, 2)
  assert regs[('hr', 0, 3)] == [1, 0]
  assert regs[('hr', 1, 0)] == [0, 0]


def test_signed_equal_second_predicate_component():
  inst = decode_ir3(bytes.fromhex('06000120f900b442'))[0]  # cmps.s.eq p0.y, r1.z, 1
  assert (inst.name, inst.dst, inst.srcs) == ('cmps.s.eq', ('p', 0, 1), (('r', 1, 2), 1))
  regs = {('r', 1, 2): [1, 0, 0xffffffff]}
  execute_instructions([inst], regs, 3)
  assert regs[('p', 0, 1)] == [1, 0, 0]


def test_signed_equal_negative_immediate():
  inst = decode_ir3(bytes.fromhex('0600ff27f900b442'))[0]  # cmps.s.eq p0.y, r1.z, -1
  assert inst.srcs == (('r', 1, 2), -1)
  regs = {('r', 1, 2): [0xffffffff, 0, 1]}
  execute_instructions([inst], regs, 3)
  assert regs[('p', 0, 1)] == [1, 0, 0]


def test_unsigned_compare_negative_immediate():
  # Emitted by Mesa for uint32 input < 0xffffffff on A630.
  inst = decode_ir3(bytes.fromhex('0200ff27004b9042'))[0]  # (rpt3)cmps.u.lt hr0.x, (r)r0.z, -1
  assert inst.srcs == (('r', 0, 2), -1)
  regs = {('r', 0, 2): [0], ('r', 0, 3): [1], ('r', 1, 0): [0xfffffffe], ('r', 1, 1): [0xffffffff]}
  execute_instructions([inst], regs, 1)
  assert [regs[('hr', 0, component)][0] for component in range(4)] == [1, 1, 1, 0]


def test_repeated_signed_less_than_advances_marked_source():
  inst = decode_ir3(bytes.fromhex('570000205d09b042'))[0]  # (rpt1)cmps.s.lt r23.y, (r)r21.w, 0
  assert (inst.name, inst.dst, inst.srcs, inst.repeat, inst.repeat_srcs) == \
    ('cmps.s.lt', ('r', 23, 1), (('r', 21, 3), 0), 1, (True, False))
  regs = {('r', 21, 3): [0xffffffff, 0], ('r', 22, 0): [1, 0xffffffff]}
  execute_instructions([inst], regs, 2)
  assert regs[('r', 23, 1)] == [1, 0]
  assert regs[('r', 23, 2)] == [0, 1]


@pytest.mark.parametrize('repeat_srcs, sources, expected', (
  ((False, True, True), {
    ('r', 0, 0): [10, 20], ('r', 1, 0): [1, 0], ('r', 1, 1): [0, 1],
    ('r', 2, 0): [30, 40], ('r', 2, 1): [50, 60]}, ([10, 40], [50, 20])),
  ((True, True, False), {
    ('r', 0, 0): [1, 2], ('r', 0, 1): [3, 4], ('r', 1, 0): [1, 0],
    ('r', 1, 1): [0, 1], ('r', 2, 0): [9, 8]}, ([1, 8], [9, 4])),
))
def test_repeated_select_advances_marked_sources(repeat_srcs, sources, expected):
  dst = ('r', 3, 0)
  inst = IR3Instruction('sel.b32', dst, (('r', 0, 0), ('r', 1, 0), ('r', 2, 0)),
                        False, 0, repeat=1, repeat_srcs=repeat_srcs)
  execute_instructions([inst], sources, 2)
  assert (sources[dst], sources[('r', 3, 1)]) == expected


def test_half_select_uses_nonzero_condition():
  # Mesa lowers a 16-bit NIR bcsel to ir3_SEL_B16(true_value, condition, false_value):
  # https://chromium.googlesource.com/chromiumos/third_party/mesa/+/a11d1bd247df18057ecb9945e01bf39ff85d8d9d/src/freedreno/ir3/ir3_compiler_nir.c
  inst = decode_ir3(bytes.fromhex('0380151003880064'))[0]  # (nop3)sel.b16 hr0.w, hr0.w, hr0.y, hc5.y
  assert (inst.name, inst.dst, inst.srcs) == \
    ('sel.b16', ('hr', 0, 3), (('hr', 0, 3), ('hr', 0, 1), ('hc', 5, 1)))
  regs = {('hr', 0, 3): [0x12345, 0x23456], ('hr', 0, 1): [1, 0], ('c', 5, 1): [0xabcd, 0xbcde]}
  execute_instructions([inst], regs, 2, constant_demotion=True)
  assert regs[('hr', 0, 3)] == [0x2345, 0xbcde]


def test_repeated_half_select_advances_sources():
  decoded = decode_ir3(bytes.fromhex('0380153003890064'))[0]
  assert (decoded.name, decoded.dst, decoded.srcs, decoded.repeat, decoded.repeat_srcs) == \
    ('sel.b16', ('hr', 0, 3), (('hr', 0, 3), ('hr', 0, 1), ('hc', 5, 1)), 1, (True, True, True))

  dst = ('hr', 3, 0)
  inst = IR3Instruction('sel.b16', dst, (('hr', 0, 0), ('hr', 1, 0), ('hr', 2, 0)),
                        False, 0, repeat=1, repeat_srcs=(True, True, True))
  regs = {
    ('hr', 0, 0): [0x10001, 2], ('hr', 0, 1): [3, 0x10004],
    ('hr', 1, 0): [1, 0], ('hr', 1, 1): [0, 1],
    ('hr', 2, 0): [5, 0x10006], ('hr', 2, 1): [0x10007, 8],
  }
  execute_instructions([inst], regs, 2)
  assert regs[dst] == [1, 6]
  assert regs[('hr', 3, 1)] == [7, 4]


def test_madsh_m16_uses_low_and_high_halves():
  # Mesa defines imadsh_mix16 as low16(src0) * high16(src1) << 16 + src2:
  # https://chromium.googlesource.com/external/gitlab.freedesktop.org/mesa/mesa/+/31db17f653cbba464e432b3c4e2a144e2785425d/src/compiler/nir/nir_opcodes.py
  dst, src0, src1, src2 = ('r', 3, 0), ('r', 0, 0), ('r', 1, 0), ('r', 2, 0)
  inst = IR3Instruction('madsh.m16', dst, (src0, src1, src2), False, 0)
  regs = {src0: [2, 0xffff, 2, 0xffff], src1: [0x00030000, 0x00020000, 0xffff0000, 0xffff0000], src2: [4, 1, 1, 1]}
  execute_instructions([inst], regs, 4)
  assert regs[dst] == [0x00060004, 0xfffe0001, 0xfffe0001, 0x00010001]


def test_mull_u_multiplies_low_16_bit_halves():
  # Mesa combines this low-half product with madsh.m16 cross terms for a uint32 multiply.
  dst, src0, src1 = ('r', 2, 0), ('r', 0, 0), ('r', 1, 0)
  inst = IR3Instruction('mull.u', dst, (src0, src1), False, 0)
  regs = {src0: [0x00010002, 0xffff0003], src1: [0x00030004, 0xaaaa0005]}
  execute_instructions([inst], regs, 2)
  assert regs[dst] == [8, 15]


def test_andg_combines_three_half_sources():
  inst = decode_ir3(bytes.fromhex('0620090006000566'))[0]  # andg hr1.z, hr1.z, hr2.z, hr2.y
  assert (inst.name, inst.dst, inst.srcs) == \
    ('andg', ('hr', 1, 2), (('hr', 1, 2), ('hr', 2, 2), ('hr', 2, 1)))
  regs = {('hr', 1, 2): [0xffff, 0x00f0], ('hr', 2, 2): [0x0f0f, 0x0f00], ('hr', 2, 1): [0x1000, 3]}
  execute_instructions([inst], regs, 2)
  assert regs[('hr', 1, 2)] == [0x1f0f, 3]


def test_andg_a6xx_immediate_is_unsigned():
  inst = decode_ir3(bytes.fromhex('0038090006000566'))[0]  # andg hr1.z, 0x800, hr2.z, hr2.y
  assert inst.srcs[0] == 0x800
  regs = {('hr', 2, 2): [0xf000], ('hr', 2, 1): [0]}
  execute_instructions([inst], regs, 1)
  assert regs[('hr', 1, 2)] == [0]


def test_repeated_andg_advances_sources():
  inst = decode_ir3(bytes.fromhex('06a0092006090566'))[0]
  assert (inst.name, inst.dst, inst.srcs, inst.repeat, inst.repeat_srcs) == \
    ('andg', ('hr', 1, 2), (('hr', 1, 2), ('hr', 2, 2), ('hr', 2, 1)), 1, (True, True, True))
  regs = {('hr', 1, 2): [0xffff], ('hr', 1, 3): [0x00f0], ('hr', 2, 1): [0x1000],
          ('hr', 2, 2): [0x0f0f], ('hr', 2, 3): [0x0f00]}
  execute_instructions([inst], regs, 1)
  assert (regs[('hr', 1, 2)], regs[('hr', 1, 3)]) == ([0x1f0f], [0x0f0f])


@pytest.mark.parametrize('inst, source, expected', (
  (IR3Instruction('log2', ('r', 1, 0), (('r', 0, 0),), False, 0, src_neg=(False,), src_abs=(True,)), -8.0, 3.0),
  (IR3Instruction('exp2', ('r', 1, 0), (('r', 0, 0),), False, 0, src_neg=(True,), src_abs=(False,)), 3.0, 0.125),
))
def test_transcendental_source_modifiers(inst, source, expected):
  regs = {('r', 0, 0): _bits(source)}
  execute_instructions([inst], regs, 1)
  assert _floats(regs[inst.dst]) == [expected]


def test_exp2_float32_extremes():
  source, dst = ('r', 0, 0), ('r', 1, 0)
  regs = {source: _bits(2000.0, -2000.0, math.inf, -math.inf)}
  execute_instructions([IR3Instruction('exp2', dst, (source,), False, 0,
                                       src_neg=(False,), src_abs=(False,))], regs, 4)
  assert _floats(regs[dst]) == [math.inf, 0.0, math.inf, 0.0]


def test_multiply_source_absolute_modifier():
  inst = decode_ir3(bytes.fromhex('188014102b007040'))[0]  # mul.f r10.w, (abs)r6.x, c5.x
  assert (inst.name, inst.dst, inst.srcs, inst.src_abs, inst.src_neg) == \
    ('mul.f', ('r', 10, 3), (('r', 6, 0), ('c', 5, 0)), (True, False), (False, False))
  regs = {('r', 6, 0): _bits(-2.0, 3.0), ('c', 5, 0): _bits(4.0, -5.0)}
  execute_instructions([inst], regs, 2)
  assert _floats(regs[('r', 10, 3)]) == [8.0, -15.0]


def test_multiply_source_negation_modifier():
  lhs, rhs, dst = ('r', 0, 0), ('r', 1, 0), ('r', 2, 0)
  inst = IR3Instruction('mul.f', dst, (lhs, rhs), False, 0,
                        src_neg=(True, False), src_abs=(False, False))
  regs = {lhs: _bits(2.0, -3.0), rhs: _bits(4.0, -5.0)}
  execute_instructions([inst], regs, 2)
  assert _floats(regs[dst]) == [-8.0, -15.0]


@pytest.mark.parametrize('name, expected_zero', (('min.f', 0x80000000), ('max.f', 0x00000000)))
def test_float_minmax_nan_and_signed_zero(name, expected_zero):
  lhs, rhs, dst = ('r', 0, 0), ('r', 1, 0), ('r', 2, 0)
  inst = IR3Instruction(name, dst, (lhs, rhs), False, 0, src_neg=(False, False), src_abs=(False, False))
  regs = {lhs: [0x00000000, 0x80000000, 0x7fc00000, 0x3f800000],
          rhs: [0x80000000, 0x00000000, 0x3f800000, 0x7fc00000]}
  execute_instructions([inst], regs, 4)
  assert regs[dst] == [expected_zero, expected_zero, 0x3f800000, 0x3f800000]


@pytest.mark.parametrize('code, name', (('0b0010000b193040', 'min.f'), ('0b0010000b195040', 'max.f')))
def test_repeated_float_minmax_preserves_scheduling_flag(code, name):
  inst = decode_ir3(bytes.fromhex(code))[0]
  assert (inst.name, inst.repeat, inst.repeat_srcs, inst.ss) == (name, 1, (True, False), True)


def test_mad_f32_rounds_multiply_before_add():
  lhs, rhs, addend, dst = ('r', 0, 0), ('r', 0, 1), ('r', 0, 2), ('r', 0, 3)
  inst = IR3Instruction('mad.f32', dst, (lhs, rhs, addend), False, 0, src_neg=(False, False, False))
  regs = {lhs: [0x3f800001], rhs: [0x3f7ffffe], addend: [0xbf800000]}
  execute_instructions([inst], regs, 1)
  assert regs[dst] == [0]


def test_mad_f16_rounds_multiply_before_add():
  inst = decode_ir3(bytes.fromhex('0f00030022000463'))[0]  # mad.f16 hr8.z, hr3.w, hr2.x, hr0.w
  assert (inst.name, inst.dst, inst.srcs, inst.src_half) == \
    ('mad.f16', ('hr', 8, 2), (('hr', 3, 3), ('hr', 2, 0), ('hr', 0, 3)), True)
  regs = {('hr', 3, 3): [0xbdf8], ('hr', 2, 0): [0x18c8], ('hr', 0, 3): [0x00d4]}
  execute_instructions([inst], regs, 1)
  assert regs[('hr', 8, 2)] == [0x9b1b]


def test_repeated_mad_f16_advances_each_marked_source():
  inst = decode_ir3(bytes.fromhex('0f80032022090463'))[0]  # (rpt1)mad.f16 hr8.z, (r)hr3.w, (r)hr2.x, (r)hr0.w
  assert (inst.name, inst.dst, inst.srcs, inst.repeat, inst.repeat_srcs) == \
    ('mad.f16', ('hr', 8, 2), (('hr', 3, 3), ('hr', 2, 0), ('hr', 0, 3)), 1, (True, True, True))
  regs = {('hr', 3, 3): _half_bits(2.0), ('hr', 4, 0): _half_bits(5.0),
          ('hr', 2, 0): _half_bits(3.0), ('hr', 2, 1): _half_bits(6.0),
          ('hr', 0, 3): _half_bits(4.0), ('hr', 1, 0): _half_bits(7.0)}
  execute_instructions([inst], regs, 1)
  assert regs[('hr', 8, 2)] == _half_bits(10.0)
  assert regs[('hr', 8, 3)] == _half_bits(37.0)


def test_mad_f32_narrows_to_half_destination():
  inst = decode_ir3(bytes.fromhex('1310180003c08b63'))[0]  # mad.f32 hr0.w, c4.w, r5.w, r6.x
  assert (inst.name, inst.dst, inst.srcs, inst.src_half) == \
    ('mad.f32', ('hr', 0, 3), (('c', 4, 3), ('r', 5, 3), ('r', 6, 0)), False)
  regs = {('c', 4, 3): _bits(1.5), ('r', 5, 3): _bits(2.0), ('r', 6, 0): _bits(0.25)}
  execute_instructions([inst], regs, 1)
  assert regs[('hr', 0, 3)] == _half_bits(3.25)


def test_half_constant_demotion_add():
  inst = decode_ir3(bytes.fromhex('00001010000b0850'))[0]  # (sy)(rpt3)add.f hr0.x, (r)hr0.x, (r)hc4.x
  regs = {('hr', 0, component): [0] for component in range(4)}
  regs.update({('c', 4, component): _bits(value) for component, value in enumerate((1.5, 2.5, 3.5, 4.5))})
  execute_instructions([inst], regs, 1, constant_demotion=True)
  assert [regs[('hr', 0, component)][0] for component in range(4)] == [0x3e00, 0x4100, 0x4300, 0x4480]


def test_repeated_half_input_multiply():
  inst = decode_ir3(bytes.fromhex('1500180015436840'))[0]  # (rpt3)mul.f r5.y, hr5.y, (r)hr6.x
  assert (inst.name, inst.dst, inst.srcs, inst.repeat, inst.repeat_srcs) == \
    ('mul.f16', ('r', 5, 1), (('hr', 5, 1), ('hr', 6, 0)), 3, (False, True))
  regs = {('hr', 5, 1): [0x4000], ('hr', 6, 0): [0x3c00], ('hr', 6, 1): [0x4000],
          ('hr', 6, 2): [0x4200], ('hr', 6, 3): [0x4400]}
  execute_instructions([inst], regs, 1)
  dsts = (('r', 5, 1), ('r', 5, 2), ('r', 5, 3), ('r', 6, 0))
  assert [_floats(regs[dst])[0] for dst in dsts] == [2.0, 4.0, 6.0, 8.0]


def test_half_input_multiply_rounds_before_full_conversion():
  inst = decode_ir3(bytes.fromhex('1500180015436840'))[0]  # (rpt3)mul.f r5.y, hr5.y, (r)hr6.x
  regs = {('hr', 5, 1): [0x3c01], ('hr', 6, 0): [0x3c01], ('hr', 6, 1): [0x3c01],
          ('hr', 6, 2): [0x3c01], ('hr', 6, 3): [0x3c01]}
  execute_instructions([inst], regs, 1)
  assert regs[('r', 5, 1)] == [0x3f804000]


def test_half_multiply_inline_float_constant():
  inst = decode_ir3(bytes.fromhex('0000072c00186840'))[0]  # (ss)(nop3)mul.f hr0.x, hr0.x, h(1/log2(e))
  assert (inst.name, inst.dst, inst.srcs, inst.src_half) == \
    ('mul.f', ('hr', 0, 0), (('hr', 0, 0), 0.693359375), True)
  regs = {('hr', 0, 0): [_half_bits(2.0)[0]]}
  execute_instructions([inst], regs, 1)
  assert regs[('hr', 0, 0)] == [_half_bits(2.0 * 0.693359375)[0]]


def test_half_multiply_uses_demoted_float_constant():
  inst = IR3Instruction('mul.f16', ('hr', 1, 0), (('hr', 0, 0), ('hc', 4, 0)), False, 0,
                        repeat_srcs=(False, False))
  regs = {('hr', 0, 0): [0x4000], ('c', 4, 0): _bits(1.5)}
  execute_instructions([inst], regs, 1, constant_demotion=True)
  assert regs[('hr', 1, 0)] == [0x4200]


def test_half_to_full_conversion_uses_demoted_float_constant():
  inst = IR3Instruction('cov.f16f32', ('r', 1, 0), (('hc', 4, 0),), False, 0)
  regs = {('c', 4, 0): _bits(1.5)}
  execute_instructions([inst], regs, 1, constant_demotion=True)
  assert regs[('r', 1, 0)] == [0x3fc00000]


def test_half_float_to_signed_full_conversion():
  inst = decode_ir3(bytes.fromhex('0000000002400130'))[0]  # (sy)cov.f16s32 r0.z, hr0.x
  assert (inst.name, inst.dst, inst.srcs, inst.sy) == \
    ('cov.f16s32', ('r', 0, 2), (('hr', 0, 0),), True)
  regs = {('hr', 0, 0): [_half_bits(value)[0] for value in (0.0, 1.9, -1.9, 254.0)]}
  execute_instructions([inst], regs, 4)
  assert regs[('r', 0, 2)] == [0, 1, 0xffffffff, 254]


def test_half_float_to_unsigned_full_conversion():
  inst = decode_ir3(bytes.fromhex('0600000012c00020'))[0]  # cov.f16u32 r4.z, hr1.z
  assert (inst.name, inst.dst, inst.srcs) == ('cov.f16u32', ('r', 4, 2), (('hr', 1, 2),))
  regs = {('hr', 1, 2): [_half_bits(value)[0] for value in (0.0, 1.9, 42.75, 65504.0)]}
  execute_instructions([inst], regs, 4)
  assert regs[('r', 4, 2)] == [0, 1, 42, 65504]


def test_full_input_multiply_rounds_before_half_conversion():
  inst = decode_ir3(bytes.fromhex('188014102b407040'))[0]  # mul.f hr10.w, (abs)r6.x, c5.x
  assert (inst.name, inst.dst, inst.srcs) == ('mul.f', ('hr', 10, 3), (('r', 6, 0), ('c', 5, 0)))
  regs = {('r', 6, 0): _bits(1.00048828125), ('c', 5, 0): _bits(1.00048828125)}
  execute_instructions([inst], regs, 1)
  assert regs[('hr', 10, 3)] == [0x3c01]


def test_float_integer_conversion_and_truncation():
  source, converted, truncated = ('r', 0, 0), ('r', 1, 0), ('r', 1, 1)
  regs = {source: _bits(-2.75, 3.9)}
  execute_instructions([
    IR3Instruction('cov.f32s32', converted, (source,), False, 0),
    IR3Instruction('trunc.f', truncated, (source,), False, 0),
  ], regs, 2)
  assert regs[converted] == [0xfffffffe, 3]
  assert _floats(regs[truncated]) == [-2.0, 3.0]


def test_unsigned_integer_to_float_conversion():
  inst = decode_ir3(bytes.fromhex('1100000014400c20'))[0]  # cov.u32f32 r5.x, r4.y
  assert (inst.name, inst.dst, inst.srcs) == ('cov.u32f32', ('r', 5, 0), (('r', 4, 1),))
  regs = {('r', 4, 1): [0, 1, 0xffffffff]}
  execute_instructions([inst], regs, 3)
  assert _floats(regs[('r', 5, 0)]) == [0.0, 1.0, 4294967296.0]


def test_repeated_unsigned_integer_to_float_conversion():
  # Mesa emits this form for a four-element uint32-to-float32 Tensor cast when it targets A630.
  inst = decode_ir3(bytes.fromhex('02000000064b0c30'))[0]  # (sy)(rpt3)cov.u32f32 r1.z, (r)r0.z
  assert (inst.name, inst.dst, inst.srcs, inst.repeat, inst.repeat_srcs, inst.sy) == \
    ('cov.u32f32', ('r', 1, 2), (('r', 0, 2),), 3, (True,), True)
  regs = {('r', 0, 2): [0], ('r', 0, 3): [1], ('r', 1, 0): [65535], ('r', 1, 1): [0xffffffff]}
  execute_instructions([inst], regs, 1)
  assert [_floats(regs[('r', 1 + (2 + component) // 4, (2 + component) % 4)])[0] for component in range(4)] == \
    [0.0, 1.0, 65535.0, 4294967296.0]


def test_repeated_conversion_keeps_unmarked_source():
  # The category 1 SRC_R bit is clear, so each repeated conversion reads the same source register.
  inst = decode_ir3(bytes.fromhex('0200000006430c30'))[0]  # (sy)(rpt3)cov.u32f32 r1.z, r0.z
  assert (inst.name, inst.dst, inst.srcs, inst.repeat, inst.repeat_srcs, inst.sy) == \
    ('cov.u32f32', ('r', 1, 2), (('r', 0, 2),), 3, (False,), True)
  regs = {('r', 0, 2): [42]}
  execute_instructions([inst], regs, 1)
  assert [_floats(regs[('r', 1 + (2 + component) // 4, (2 + component) % 4)])[0] for component in range(4)] == \
    [42.0, 42.0, 42.0, 42.0]


def test_two_element_unsigned_half_to_half_float_conversion():
  inst = decode_ir3(bytes.fromhex('2c00000029090820'))[0]  # (rpt1)cov.u16f16 hr10.y, (r)hr11.x
  assert (inst.name, inst.dst, inst.srcs, inst.repeat, inst.repeat_srcs) == \
    ('cov.u16f16', ('hr', 10, 1), (('hr', 11, 0),), 1, (True,))
  regs = {('hr', 11, 0): [0], ('hr', 11, 1): [1]}
  execute_instructions([inst], regs, 1)
  assert [regs[('hr', 10, component)][0] for component in (1, 2)] == [0, 0x3c00]


def test_scheduled_unsigned_half_to_half_float_conversion():
  inst = decode_ir3(bytes.fromhex('010000000a000830'))[0]  # (sy)cov.u16f16 hr2.z, hr0.y
  assert (inst.name, inst.dst, inst.srcs, inst.sy) == \
    ('cov.u16f16', ('hr', 2, 2), (('hr', 0, 1),), True)
  regs = {('hr', 0, 1): [0, 2, 0xffff]}
  execute_instructions([inst], regs, 3)
  assert regs[('hr', 2, 2)] == [0, 0x4000, 0x7c00]


def test_signed_half_to_half_float_conversion():
  inst = decode_ir3(bytes.fromhex('0300000004001020'))[0]  # cov.s16f16 hr1.x, hr0.w
  assert (inst.name, inst.dst, inst.srcs) == ('cov.s16f16', ('hr', 1, 0), (('hr', 0, 3),))
  regs = {('hr', 0, 3): [0, 1, 0x7fff, 0x8000, 0xffff]}
  execute_instructions([inst], regs, 5)
  assert regs[('hr', 1, 0)] == [0, 0x3c00, 0x7800, 0xf800, 0xbc00]


def test_scheduled_signed_half_to_half_float_conversion():
  inst = decode_ir3(bytes.fromhex('010000000a001030'))[0]  # (sy)cov.s16f16 hr2.z, hr0.y
  assert (inst.name, inst.dst, inst.srcs, inst.sy) == \
    ('cov.s16f16', ('hr', 2, 2), (('hr', 0, 1),), True)
  regs = {('hr', 0, 1): [0xffff, 2]}
  execute_instructions([inst], regs, 2)
  assert regs[('hr', 2, 2)] == [0xbc00, 0x4000]


def test_float_to_unsigned_integer_conversion():
  inst = decode_ir3(bytes.fromhex('1400000014c00420'))[0]  # cov.f32u32 r5.x, r5.x
  assert (inst.name, inst.dst, inst.srcs) == ('cov.f32u32', ('r', 5, 0), (('r', 5, 0),))
  regs = {('r', 5, 0): _bits(0.0, 1.9, 42.75, 4294967040.0)}
  execute_instructions([inst], regs, 4)
  assert regs[('r', 5, 0)] == [0, 1, 42, 4294967040]


def test_unsigned_half_to_integer_conversion():
  inst = decode_ir3(bytes.fromhex('0300000013c00820'))[0]  # cov.u16u32 r4.w, hr0.w
  assert (inst.name, inst.dst, inst.srcs) == ('cov.u16u32', ('r', 4, 3), (('hr', 0, 3),))
  regs = {('hr', 0, 3): [0, 1, 0xffff, 0x12345678]}
  execute_instructions([inst], regs, 4)
  assert regs[('r', 4, 3)] == [0, 1, 0xffff, 0x5678]


def test_repeated_signed_integer_to_unsigned_byte_conversion():
  inst = decode_ir3(bytes.fromhex('02000000018b1530'))[0]  # (sy)(rpt3)cov.s32u8 hr0.y, (r)r0.z
  assert (inst.name, inst.dst, inst.srcs, inst.repeat, inst.repeat_srcs, inst.sy) == \
    ('cov.s32u8', ('hr', 0, 1), (('r', 0, 2),), 3, (True,), True)
  regs = {('r', 0, 2): [0xffffffff], ('r', 0, 3): [256], ('r', 1, 0): [257], ('r', 1, 1): [0xffffff80]}
  execute_instructions([inst], regs, 1)
  assert [regs[dst][0] for dst in (('hr', 0, 1), ('hr', 0, 2), ('hr', 0, 3), ('hr', 1, 0))] == [255, 0, 1, 128]


def test_repeated_signed_half_to_unsigned_byte_conversion():
  inst = decode_ir3(bytes.fromhex('00000000008b1120'))[0]  # (rpt3)cov.s16u8 hr0.x, (r)hr0.x
  assert (inst.name, inst.dst, inst.srcs, inst.repeat, inst.repeat_srcs) == \
    ('cov.s16u8', ('hr', 0, 0), (('hr', 0, 0),), 3, (True,))
  regs = {('hr', 0, component): [value] for component, value in enumerate((0, 1, 0xfffe, 0x0103))}
  execute_instructions([inst], regs, 1)
  assert [regs[('hr', 0, component)][0] for component in range(4)] == [0, 1, 0xfe, 3]


def test_unsigned_half_to_integer_scheduling_flag():
  inst = decode_ir3(bytes.fromhex('040000002ad00820'))[0]  # (ss)cov.u16u32 r10.z, hr1.x
  assert (inst.name, inst.dst, inst.srcs, inst.ss) == \
    ('cov.u16u32', ('r', 10, 2), (('hr', 1, 0),), True)


def test_repeated_signed_integer_to_float_conversion():
  source, dst = ('r', 0, 0), ('r', 1, 0)
  regs = {('r', 0, component): [component + 1, -(component + 1)] for component in range(4)}
  inst = IR3Instruction('cov.s32f32', dst, (source,), True, 0, repeat=3, repeat_srcs=(True,))
  execute_instructions([inst], regs, 2)
  assert [_floats(regs[('r', 1, component)]) for component in range(4)] == \
    [[1.0, -1.0], [2.0, -2.0], [3.0, -3.0], [4.0, -4.0]]


def test_repeated_signed_integer_to_half_float_conversion():
  inst = decode_ir3(bytes.fromhex('10000000020b1430'))[0]  # (sy)(rpt3)cov.s32f16 hr0.z, (r)r4.x
  assert (inst.name, inst.dst, inst.srcs, inst.repeat, inst.repeat_srcs, inst.sy) == \
    ('cov.s32f16', ('hr', 0, 2), (('r', 4, 0),), 3, (True,), True)
  regs = {('r', 4, component): [value] for component, value in enumerate((0, 1, 0xfffffffe, 32767))}
  execute_instructions([inst], regs, 1)
  assert [regs[('hr', (2 + component) // 4, (2 + component) % 4)][0] for component in range(4)] == \
    [_half_bits(value)[0] for value in (0.0, 1.0, -2.0, 32767.0)]


def test_repeated_unsigned_half_to_float_conversion():
  inst = decode_ir3(bytes.fromhex('2c00000029490820'))[0]  # (rpt1)cov.u16f32 r10.y, (r)hr11.x
  assert (inst.name, inst.dst, inst.srcs, inst.repeat, inst.repeat_srcs) == \
    ('cov.u16f32', ('r', 10, 1), (('hr', 11, 0),), 1, (True,))
  regs = {('hr', 11, 0): [0, 0xffff], ('hr', 11, 1): [1, 42]}
  execute_instructions([inst], regs, 2)
  assert _floats(regs[('r', 10, 1)]) == [0.0, 65535.0]
  assert _floats(regs[('r', 10, 2)]) == [1.0, 42.0]


def test_signed_half_to_full_float_conversion():
  inst = decode_ir3(bytes.fromhex('0100000006401030'))[0]  # (sy)cov.s16f32 r1.z, hr0.y
  assert (inst.name, inst.dst, inst.srcs, inst.sy) == \
    ('cov.s16f32', ('r', 1, 2), (('hr', 0, 1),), True)
  regs = {('hr', 0, 1): [0, 1, 0xffff, 0x8000, 0x7fff]}
  execute_instructions([inst], regs, 5)
  assert _floats(regs[('r', 1, 2)]) == [0.0, 1.0, -1.0, -32768.0, 32767.0]


def test_repeated_half_float_to_signed_full_conversion():
  inst = decode_ir3(bytes.fromhex('00000000024b0130'))[0]  # (sy)(rpt3)cov.f16s32 r0.z, (r)hr0.x
  assert (inst.name, inst.dst, inst.srcs, inst.repeat, inst.repeat_srcs, inst.sy) == \
    ('cov.f16s32', ('r', 0, 2), (('hr', 0, 0),), 3, (True,), True)
  regs = {('hr', 0, component): [_half_bits(value)[0]] for component, value in enumerate((0.0, 1.0, -2.0, 3.5))}
  execute_instructions([inst], regs, 1)
  assert [regs[('r', (2 + component) // 4, (2 + component) % 4)][0] for component in range(4)] == [0, 1, 0xfffffffe, 3]


def test_repeated_float_to_half_conversion():
  inst = decode_ir3(bytes.fromhex('2d000000080b0430'))[0]  # (sy)(rpt3)cov.f32f16 hr2.x, (r)r11.y
  assert (inst.name, inst.dst, inst.srcs, inst.repeat, inst.repeat_srcs, inst.sy) == \
    ('cov.f32f16', ('hr', 2, 0), (('r', 11, 1),), 3, (True,), True)
  regs = {('r', 11, 1): _bits(1.0), ('r', 11, 2): _bits(-2.0),
          ('r', 11, 3): _bits(0.5), ('r', 12, 0): _bits(math.inf)}
  execute_instructions([inst], regs, 1)
  assert [regs[('hr', 2, component)][0] for component in range(4)] == [0x3c00, 0xc000, 0x3800, 0x7c00]


def test_repeated_float_to_signed_half_conversion():
  # Mesa emits this form for a four-element float32-to-int16 Tensor cast when it targets A630.
  inst = decode_ir3(bytes.fromhex('02000000000b0520'))[0]  # (rpt3)cov.f32s16 hr0.x, (r)r0.z
  assert (inst.name, inst.dst, inst.srcs, inst.repeat, inst.repeat_srcs) == \
    ('cov.f32s16', ('hr', 0, 0), (('r', 0, 2),), 3, (True,))
  regs = {('r', 0, 2): _bits(-100.5), ('r', 0, 3): _bits(-1.0),
          ('r', 1, 0): _bits(0.0), ('r', 1, 1): _bits(100.5)}
  execute_instructions([inst], regs, 1)
  assert [regs[('hr', 0, component)][0] for component in range(4)] == [0xff9c, 0xffff, 0, 100]


def test_float_to_unsigned_half_conversion():
  inst = decode_ir3(bytes.fromhex('0700000002800420'))[0]  # cov.f32u16 hr0.z, r1.w
  assert (inst.name, inst.dst, inst.srcs) == ('cov.f32u16', ('hr', 0, 2), (('r', 1, 3),))
  regs = {('r', 1, 3): _bits(0.0, 1.9, 42.75, 65535.0)}
  execute_instructions([inst], regs, 4)
  assert regs[('hr', 0, 2)] == [0, 1, 42, 0xffff]


def test_half_float_to_signed_half_conversion():
  inst = decode_ir3(bytes.fromhex('0500000005000120'))[0]  # cov.f16s16 hr1.y, hr1.y
  assert (inst.name, inst.dst, inst.srcs) == ('cov.f16s16', ('hr', 1, 1), (('hr', 1, 1),))
  regs = {('hr', 1, 1): [0x0000, 0x3e00, 0xbe00, 0x77ff, 0xf800]}
  execute_instructions([inst], regs, 5)
  assert regs[('hr', 1, 1)] == [0, 1, 0xffff, 0x7ff0, 0x8000]


def test_repeated_half_float_to_signed_half_conversion():
  # Mesa emits this form for a four-element float16-to-int8 Tensor cast when it targets A630.
  inst = decode_ir3(bytes.fromhex('00000000000b0130'))[0]  # (sy)(rpt3)cov.f16s16 hr0.x, (r)hr0.x
  assert (inst.name, inst.dst, inst.srcs, inst.repeat, inst.repeat_srcs, inst.sy) == \
    ('cov.f16s16', ('hr', 0, 0), (('hr', 0, 0),), 3, (True,), True)
  regs = {('hr', 0, component): [_half_bits(value)[0]] for component, value in enumerate((0.0, 1.0, -2.0, 3.5))}
  execute_instructions([inst], regs, 1)
  assert [regs[('hr', 0, component)][0] for component in range(4)] == [0, 1, 0xfffe, 3]


def test_half_float_to_unsigned_half_conversion():
  inst = decode_ir3(bytes.fromhex('0200000002800020'))[0]  # cov.f16u16 hr0.z, hr0.z
  assert (inst.name, inst.dst, inst.srcs) == ('cov.f16u16', ('hr', 0, 2), (('hr', 0, 2),))
  regs = {('hr', 0, 2): [0x0000, 0x3e00, 0x5158, 0x7bff]}
  execute_instructions([inst], regs, 4)
  assert regs[('hr', 0, 2)] == [0, 1, 42, 65504]


def test_repeated_float_to_signed_integer_conversion():
  # Mesa emits this form for a four-element float32-to-uint32 Tensor cast within the signed range.
  inst = decode_ir3(bytes.fromhex('02000000064b0530'))[0]  # (sy)(rpt3)cov.f32s32 r1.z, (r)r0.z
  assert (inst.name, inst.dst, inst.srcs, inst.repeat, inst.repeat_srcs, inst.sy) == \
    ('cov.f32s32', ('r', 1, 2), (('r', 0, 2),), 3, (True,), True)
  regs = {('r', 0, 2): _bits(0.0), ('r', 0, 3): _bits(1.0),
          ('r', 1, 0): _bits(1000.5), ('r', 1, 1): _bits(65535.0)}
  execute_instructions([inst], regs, 1)
  assert [regs[('r', 1 + (2 + component) // 4, (2 + component) % 4)][0] for component in range(4)] == \
    [0, 1, 1000, 65535]


def test_repeated_half_float_to_float_conversion():
  # Mesa emits this form for a four-element float16-to-float32 Tensor cast when it targets A630.
  inst = decode_ir3(bytes.fromhex('00000000024b0030'))[0]  # (sy)(rpt3)cov.f16f32 r0.z, (r)hr0.x
  assert (inst.name, inst.dst, inst.srcs, inst.repeat, inst.repeat_srcs, inst.sy) == \
    ('cov.f16f32', ('r', 0, 2), (('hr', 0, 0),), 3, (True,), True)
  regs = {('hr', 0, 0): [0xc000], ('hr', 0, 1): [0], ('hr', 0, 2): [0x3e00], ('hr', 0, 3): [0x7bff]}
  execute_instructions([inst], regs, 1)
  assert [_floats(regs[('r', (2 + component) // 4, (2 + component) % 4)])[0] for component in range(4)] == \
    [-2.0, 0.0, 1.5, 65504.0]


def test_float_to_signed_half_conversion():
  inst = decode_ir3(bytes.fromhex('0c00000007000520'))[0]  # cov.f32s16 hr1.w, r3.x
  assert (inst.name, inst.dst, inst.srcs) == ('cov.f32s16', ('hr', 1, 3), (('r', 3, 0),))
  regs = {('r', 3, 0): _bits(0.0, 1.9, -2.9, 255.0)}
  execute_instructions([inst], regs, 4)
  assert regs[('hr', 1, 3)] == [0, 1, 0xfffe, 255]


@pytest.mark.parametrize('name,dst,value', (
  ('cov.f32s32', ('r', 1, 0), math.nan),
  ('cov.f32s32', ('r', 1, 0), -2147483904.0),
  ('cov.f32u32', ('r', 1, 0), -1.0),
  ('cov.f32s16', ('hr', 1, 0), 32768.0),
))
def test_float_to_integer_rejects_undefined_inputs(name, dst, value):
  source = ('r', 0, 0)
  with pytest.raises(NotImplementedError, match='unsupported cov'):
    execute_instructions([IR3Instruction(name, dst, (source,), False, 0)], {source: _bits(value)}, 1)


def test_f32s32_supports_generated_unsigned_lowering_range():
  # Mesa uses cov.f32s32 inside its generated float32-to-uint32 lowering.
  source, dst = ('r', 0, 0), ('r', 1, 0)
  regs = {source: _bits(2147483648.0, 4294967040.0)}
  execute_instructions([IR3Instruction('cov.f32s32', dst, (source,), False, 0)], regs, 2)
  assert regs[dst] == [0x80000000, 0xffffff00]


def test_invocation_registers():
  assert local_id_regs((3, 1, 1), 7) == {
    ('r', 7, 0): [0, 1, 2], ('r', 7, 1): [0, 0, 0], ('r', 7, 2): [0, 0, 0]}
  assert workgroup_id_regs((2, 3, 4), 2, 48) == {
    ('r', 48, 0): [2, 2], ('r', 48, 1): [3, 3], ('r', 48, 2): [4, 4]}


def test_dispatch_decodes_shader_once(monkeypatch):
  calls = []

  def decode(code, gpu_id=630):
    calls.append((code, gpu_id))
    return [IR3Instruction('end', None, (), False, 0)]

  monkeypatch.setattr(emu, 'decode_ir3', decode)
  emu.execute_dispatch(b'shader', (2, 3, 1), (1, 1, 1), 0)
  assert calls == [(b'shader', 630)]


def test_dispatch_skips_invalid_invocation_registers(monkeypatch):
  monkeypatch.setattr(emu, 'decode_ir3', lambda code, gpu_id=630: [IR3Instruction('end', None, (), False, 0)])
  assert emu.execute_dispatch(b'shader', (1, 1, 1), (1, 1, 1), 0xfc, workgroup_id_register=0xfc) == {}


def test_dispatch_executes_each_workgroup():
  output = ctypes.c_uint32()
  address = ctypes.addressof(output)
  checked = []
  code = bytes.fromhex('040080010007c6c00000000000000003')  # stg.u32 g[r0.w], r0.z, 1; end
  initial_regs = {('r', 0, 3): [address & 0xffffffff], ('r', 1, 0): [address >> 32]}
  emu.execute_dispatch(code, (1, 1, 3), (1, 1, 1), 0xfc, initial_regs,
                       lambda base, size: checked.append((base, size)), workgroup_id_register=0)
  assert output.value == 2
  assert checked == [(address, 4)] * 3


def test_dispatch_splits_workgroup_into_thread64_waves(monkeypatch):
  calls = []
  monkeypatch.setattr(emu, 'decode_ir3', lambda code, gpu_id=630: [IR3Instruction('end', None, (), False, 0)])

  def execute(instructions, regs, lane_count, **kwargs):
    calls.append((lane_count, regs[('r', 7, 0)].copy()))
    kwargs['execution_state'].done = True

  monkeypatch.setattr(emu, 'execute_instructions', execute)
  regs = emu.execute_dispatch(b'shader', (1, 1, 1), (65, 1, 1), 7, workgroup_id_register=0xfc)
  assert calls == [(64, list(range(64))), (1, [64])]
  assert regs[('r', 7, 0)] == list(range(65))


def test_dispatch_schedules_all_waves_between_barrier_phases(monkeypatch):
  calls = []
  monkeypatch.setattr(emu, 'decode_ir3', lambda code, gpu_id=630: [
    IR3Instruction('bar.g', None, (), False, 0), IR3Instruction('end', None, (), False, 0)])

  def execute(instructions, regs, lane_count, **kwargs):
    calls.append((tuple(inst.name for inst in instructions), lane_count))
    state = kwargs['execution_state']
    if state.pc == 0:
      state.pc, state.barrier_pc = 1, 0
    else:
      state.pc, state.barrier_pc, state.done = 2, None, True

  monkeypatch.setattr(emu, 'execute_instructions', execute)
  emu.execute_dispatch(b'shader', (1, 1, 1), (65, 1, 1), 7, workgroup_id_register=0xfc)
  assert calls == [(('bar.g', 'end'), 64), (('bar.g', 'end'), 1),
                   (('bar.g', 'end'), 64), (('bar.g', 'end'), 1)]


def test_dispatch_reconverges_at_multiwave_barrier(monkeypatch):
  predicate, source, output = ('p', 0, 0), ('r', 0, 0), ('r', 1, 0)
  monkeypatch.setattr(emu, 'decode_ir3', lambda code, gpu_id=630: [
    IR3Instruction('br', None, (predicate, 2, False), False, 0),
    IR3Instruction('nop', None, (), False, 0),
    IR3Instruction('bar.g', None, (), False, 0, jp=True),
    IR3Instruction('mov.u32u32', output, (source,), False, 0),
    IR3Instruction('end', None, (), False, 0),
  ])
  values = list(range(65))
  regs = emu.execute_dispatch(b'shader', (1, 1, 1), (65, 1, 1), 0xfc,
    {predicate: [index % 2 for index in values], source: values}, workgroup_id_register=0xfc)
  assert regs[output] == values


def test_dispatch_repeats_multiwave_barrier_in_loop(monkeypatch):
  counter, predicate = ('r', 0, 0), ('p', 0, 0)
  monkeypatch.setattr(emu, 'decode_ir3', lambda code, gpu_id=630: [
    IR3Instruction('add.u', counter, (counter, -1), False, 0),
    IR3Instruction('bar.g', None, (), False, 0),
    IR3Instruction('cmps.s.ne', predicate, (counter, 0), False, 0),
    IR3Instruction('br', None, (predicate, -3, False), False, 0),
    IR3Instruction('end', None, (), False, 0),
  ])
  regs = emu.execute_dispatch(b'shader', (1, 1, 1), (65, 1, 1), 0xfc,
    {counter: [3] * 65}, workgroup_id_register=0xfc)
  assert regs[counter] == [0] * 65


def test_dispatch_does_not_resume_ended_waves_after_barrier(monkeypatch):
  source, output = ('r', 0, 0), ('r', 1, 0)
  monkeypatch.setattr(emu, 'decode_ir3', lambda code, gpu_id=630: [
    IR3Instruction('end', None, (), False, 0),
    IR3Instruction('bar.g', None, (), False, 0),
    IR3Instruction('mov.u32u32', output, (source,), False, 0),
    IR3Instruction('end', None, (), False, 0),
  ])
  regs = emu.execute_dispatch(b'shader', (1, 1, 1), (65, 1, 1), 0xfc,
    {source: [1] * 65}, workgroup_id_register=0xfc)
  assert output not in regs


def test_dispatch_rejects_wave_end_before_multiwave_barrier(monkeypatch):
  predicate = ('p', 0, 0)
  monkeypatch.setattr(emu, 'decode_ir3', lambda code, gpu_id=630: [
    IR3Instruction('br', None, (predicate, 2, False), False, 0),
    IR3Instruction('end', None, (), False, 0),
    IR3Instruction('bar.g', None, (), False, 0),
  ])
  with pytest.raises(NotImplementedError, match='did not reach the same'):
    emu.execute_dispatch(b'shader', (1, 1, 1), (65, 1, 1), 0xfc,
      {predicate: [0] * 64 + [1]}, workgroup_id_register=0xfc)


def test_dispatch_preserves_undefined_register_lanes_across_barrier(monkeypatch):
  source, temporary, output = ('r', 0, 0), ('r', 1, 0), ('r', 2, 0)
  monkeypatch.setattr(emu, 'decode_ir3', lambda code, gpu_id=630: [
    IR3Instruction('predt', None, (), False, 0),
    IR3Instruction('mov.u32u32', temporary, (source,), False, 0),
    IR3Instruction('prede', None, (), False, 0),
    IR3Instruction('bar.g', None, (), False, 0),
    IR3Instruction('add.u', output, (temporary, source), False, 0),
    IR3Instruction('end', None, (), False, 0),
  ])
  initial_regs = {('p', 0, 0): [1, *([0] * 64)], source: [7] * 65}
  with pytest.raises(KeyError, match='reads unset'):
    emu.execute_dispatch(b'shader', (1, 1, 1), (65, 1, 1), 0xfc, initial_regs, workgroup_id_register=0xfc)


def test_dispatch_rejects_predication_across_multiwave_barrier(monkeypatch):
  monkeypatch.setattr(emu, 'decode_ir3', lambda code, gpu_id=630: [
    IR3Instruction('predt', None, (), False, 0),
    IR3Instruction('bar.g', None, (), False, 0),
    IR3Instruction('end', None, (), False, 0),
  ])
  with pytest.raises(NotImplementedError, match='divergent workgroup barrier'):
    emu.execute_dispatch(b'shader', (1, 1, 1), (65, 1, 1), 0xfc,
                         {('p', 0, 0): [1] * 65}, workgroup_id_register=0xfc)


@pytest.mark.parametrize('suffix,width,kind,value,sentinel', (
  ('u8', 1, 'hr', 0xab, 0x1234), ('u16', 2, 'hr', 0xabcd, 0x1234),
  ('u32', 4, 'r', 0x89abcdef, 0x12345678),
))
def test_global_memory_uop_width_and_lane_mask(suffix, width, kind, value, sentinel):
  memory = (ctypes.c_ubyte * 32)()
  base = ctypes.addressof(memory) + 1
  address, source, dst = ('r', 0, 0), (kind, 1, 0), (kind, 2, 0)
  regs = {
    address: [base & 0xffffffff, (base + 8) & 0xffffffff],
    ('r', 0, 1): [base >> 32, (base + 8) >> 32],
    source: [value, value], dst: [sentinel, sentinel], ('p', 0, 0): [1, 0],
  }
  instructions = [
    IR3Instruction('predt', None, (), False, 0),
    IR3Instruction(f'stg.{suffix}', None, (address, source, 0, 1), False, 0),
    IR3Instruction(f'ldg.{suffix}', dst, (address, 0, 1), False, 0),
    IR3Instruction('prede', None, (), False, 0),
  ]
  checked = []
  execute_instructions(instructions, regs, 2, check_range=lambda checked_address, size: checked.append((checked_address, size)))
  assert bytes(memory[1:1 + width]) == value.to_bytes(width, 'little')
  assert bytes(memory[9:9 + width]) == bytes(width)
  assert regs[dst] == [value, sentinel]
  assert checked == [(base, width), (base, width)]


def test_memory_uop_runner_reuses_dynamic_register_fields():
  emu._uop_memory_runner.cache_clear()
  memory = (ctypes.c_uint32 * 8)()
  base = ctypes.addressof(memory)
  first_address, first_value, first_dst = ('r', 0, 0), ('r', 1, 0), ('r', 2, 0)
  second_address, second_value, second_dst = ('r', 3, 0), ('r', 4, 0), ('r', 5, 0)
  regs = {
    first_address: [(base + 4) & 0xffffffff], ('r', 0, 1): [(base + 4) >> 32], first_value: [0x11223344], first_dst: [0],
    second_address: [(base + 12) & 0xffffffff], ('r', 3, 1): [(base + 12) >> 32], second_value: [0x55667788], second_dst: [0],
  }
  instructions = [
    IR3Instruction('stg.u32', None, (first_address, first_value, -4, 1), False, 0),
    IR3Instruction('ldg.u32', first_dst, (first_address, -4, 1), False, 0),
    IR3Instruction('stg.u32', None, (second_address, second_value, 4, 1), False, 0),
    IR3Instruction('ldg.u32', second_dst, (second_address, 4, 1), False, 0),
  ]
  execute_instructions(instructions, regs, 1)
  assert tuple(memory) == (0x11223344, 0, 0, 0, 0x55667788, 0, 0, 0)
  assert regs[first_dst] == [0x11223344] and regs[second_dst] == [0x55667788]
  info = emu._uop_memory_runner.cache_info()
  assert (info.hits, info.misses) == (2, 2)


@pytest.mark.parametrize('merged_regs', (False, True))
def test_global_memory_uop_vector_load_store(merged_regs):
  memory = (ctypes.c_uint32 * 4)()
  base = ctypes.addressof(memory)
  address, source, dst = ('r', 0, 0), ('r', 1, 0), ('r', 2, 0)
  values = (0x11223344, 0x55667788, 0x99aabbcc, 0xddeeff00)
  regs = {address: [base & 0xffffffff], ('r', 0, 1): [base >> 32]}
  regs.update({_reg: [value] for _reg, value in
               ((('r', 1, component), value) for component, value in enumerate(values))})
  instructions = [
    IR3Instruction('stg.u32', None, (address, source, 0, 4), False, 0),
    IR3Instruction('ldg.u32', dst, (address, 0, 4), False, 0),
  ]
  execute_instructions(instructions, regs, 1, merged_regs=merged_regs)
  assert tuple(memory) == values
  assert tuple(regs[('r', 2, component)][0] for component in range(4)) == values


def test_global_half_store_uses_demoted_constant_layout():
  output = ctypes.c_uint16()
  base = ctypes.addressof(output)
  address = ('r', 0, 0)
  regs = {address: [base & 0xffffffff], ('r', 0, 1): [base >> 32], ('c', 1, 0): [0x12345678]}
  execute_instructions([IR3Instruction('stg.u16', None, (address, ('hc', 1, 0), 0, 1), False, 0)],
                       regs, 1, constant_demotion=True)
  assert output.value == 0x5678


def test_image_load_uop_mask_and_border():
  image = (ctypes.c_float * 8)(1, 2, 3, 4, 5, 6, 7, 8)
  descriptor = ImageDescriptor(ctypes.addressof(image), 2, 1, 32, 4, (0, 1, 2, 3))
  sampler = SamplerDescriptor((mesa.A6XX_TEX_CLAMP_TO_BORDER,) * 3, True)
  coordinate, dst = ('r', 0, 0), ('r', 1, 0)
  regs = {coordinate: [0, 1, 2], ('r', 0, 1): [0, 0, 0]}
  execute_instructions([IR3Instruction('isam.f32x4.1d', dst, (coordinate, 0, 0), False, 0, wrmask=0b0101)],
                       regs, 3, textures=(descriptor,), samplers=(sampler,))
  assert regs[dst] == _bits(1, 5, 0)
  assert ('r', 1, 1) not in regs
  assert regs[('r', 1, 2)] == _bits(3, 7, 0)


def test_image_load_uop_f16_to_f32():
  image = (ctypes.c_uint16 * 4)(0x3c00, 0xc000, 0x3800, 0x7bff)
  descriptor = ImageDescriptor(ctypes.addressof(image), 1, 1, 8, 2, (0, 1, 2, 3))
  sampler = SamplerDescriptor((mesa.A6XX_TEX_CLAMP_TO_BORDER,) * 3, True)
  coordinate, dst = ('r', 0, 0), ('r', 1, 0)
  regs = {coordinate: [0], ('r', 0, 1): [0]}
  execute_instructions([IR3Instruction('isam.f32x4.1d', dst, (coordinate, 0, 0), False, 0)],
                       regs, 1, textures=(descriptor,), samplers=(sampler,))
  assert tuple(regs[('r', 1, component)][0] for component in range(4)) == tuple(_bits(1.0, -2.0, 0.5, 65504.0))


def test_image_store_uop_f32_to_f16():
  image = (ctypes.c_uint16 * 4)()
  descriptor = ImageDescriptor(ctypes.addressof(image), 1, 1, 8, 2, (0, 1, 2, 3))
  value, coordinate = ('r', 0, 0), ('r', 1, 0)
  regs = {coordinate: [0], ('r', 1, 1): [0]}
  regs.update({('r', 0, component): _bits(number) for component, number in enumerate((1.0, -2.0, 0.5, 65504.0))})
  execute_instructions([IR3Instruction('stib.f32x4.2d', None, (value, coordinate, 0), False, 0)],
                       regs, 1, uavs=(descriptor,))
  assert tuple(image) == (0x3c00, 0xc000, 0x3800, 0x7bff)


@pytest.mark.parametrize('itemsize, expected', ((2, (0x3c00, 0xc000, 0x3800, 0x7bff)),
                                                 (4, tuple(_bits(1.0, -2.0, 0.5, 65504.0)))))
def test_image_store_uop_f16_source(itemsize, expected):
  image = (ctypes.c_ubyte * (4 * itemsize))()
  descriptor = ImageDescriptor(ctypes.addressof(image), 1, 1, 4 * itemsize, itemsize, (0, 1, 2, 3))
  value, coordinate = ('hr', 0, 0), ('r', 1, 0)
  regs = {coordinate: [0], ('r', 1, 1): [0]}
  regs.update({('hr', 0, component): [bits] for component, bits in enumerate((0x3c00, 0xc000, 0x3800, 0x7bff))})
  execute_instructions([IR3Instruction('stib.f16x4.2d', None, (value, coordinate, 0), False, 0)],
                       regs, 1, uavs=(descriptor,))
  kind = ctypes.c_uint16 if itemsize == 2 else ctypes.c_uint32
  assert tuple((kind * 4).from_buffer(image)) == expected


def test_image_store_uop_respects_predication():
  image = (ctypes.c_uint32 * 8)()
  descriptor = ImageDescriptor(ctypes.addressof(image), 2, 1, 32, 4, (0, 1, 2, 3))
  value, coordinate = ('r', 0, 0), ('r', 1, 0)
  regs = {coordinate: [0, 1], ('r', 1, 1): [0, 0], ('p', 0, 0): [1, 0]}
  regs.update({('r', 0, component): [component + 1] * 2 for component in range(4)})
  execute_instructions([IR3Instruction('predt', None, (), False, 0),
                        IR3Instruction('stib.f32x4.2d', None, (value, coordinate, 0), False, 0),
                        IR3Instruction('prede', None, (), False, 0)], regs, 2, uavs=(descriptor,))
  assert tuple(image) == (1, 2, 3, 4, 0, 0, 0, 0)


def test_merged_full_and_half_registers():
  regs = {('r', 0, 0): [0x12345678, 0x89abcdef]}
  register_file = IR3RegisterFile(regs, 2, merged=True)
  assert register_file[('hr', 0, 0)] == [0x5678, 0xcdef]
  assert register_file[('hr', 0, 1)] == [0x1234, 0x89ab]
  register_file[('hr', 0, 1)] = [0xabcd, 0x0123]
  assert register_file[('r', 0, 0)] == [0xabcd5678, 0x0123cdef]
  assert regs[('r', 0, 0)] == [0xabcd5678, 0x0123cdef]


def test_full_register_spans_two_half_components():
  register_file = IR3RegisterFile({}, 1, merged=True)
  register_file[('r', 0, 1)] = [0x89abcdef]
  assert register_file[('hr', 0, 2)] == [0xcdef]
  assert register_file[('hr', 0, 3)] == [0x89ab]


def test_partial_merged_full_register_is_undefined():
  register_file = IR3RegisterFile({}, 1, merged=True)
  register_file[('hr', 0, 0)] = [0x1234]
  with pytest.raises(KeyError): register_file[('r', 0, 0)]


def test_separate_full_and_half_registers():
  regs = {('r', 0, 0): [0x12345678], ('hr', 0, 0): [0xabcd]}
  register_file = IR3RegisterFile(regs, 1)
  register_file[('hr', 0, 0)] = [0x4321]
  assert register_file[('r', 0, 0)] == [0x12345678]
  assert register_file[('hr', 0, 0)] == [0x4321]


def test_uop_register_storage_matches_alias_model():
  merged = IR3RegisterFile({('r', 0, 0): [0x12345678, 0x89abcdef]}, 2, merged=True)
  assert merged._load_uop(('r', 0, 0)) == [0x12345678, 0x89abcdef]
  assert merged._load_uop(('hr', 0, 0)) == [0x5678, 0xcdef]
  assert merged._load_uop(('hr', 0, 1)) == [0x1234, 0x89ab]
  merged[('hr', 0, 1)] = [0xabcd, 0x0123]
  assert merged._load_uop(('r', 0, 0)) == [0xabcd5678, 0x0123cdef]

  separate = IR3RegisterFile({('r', 0, 0): [0x12345678], ('hr', 0, 0): [0xabcd]}, 1)
  assert separate._load_uop(('r', 0, 0)) == [0x12345678]
  assert separate._load_uop(('hr', 0, 0)) == [0xabcd]


def test_packed_half_constant_registers():
  regs = IR3RegisterFile({('c', 0, 0): [0x11223344], ('c', 0, 1): [0x55667788]}, 1)
  assert [regs[('hc', 0, component)][0] for component in range(4)] == [0x3344, 0x1122, 0x7788, 0x5566]


def test_signed_half_constant_uses_half_width():
  predicate, dst = ('p', 0, 0), ('hr', 0, 1)
  regs = {('c', 0, 0): [0x0000ffff], ('hr', 0, 0): [0]}
  execute_instructions([
    IR3Instruction('cmps.s.lt', predicate, (('hc', 0, 0), ('hr', 0, 0)), False, 0),
    IR3Instruction('absneg.s', dst, (('hc', 0, 0),), False, 0, repeat_srcs=(False,), src_abs=(True,), src_neg=(False,)),
  ], regs, 1)
  assert regs[predicate] == [1]
  assert regs[dst] == [1]


def test_register_widths_are_normalized():
  regs = {('r', 0, 0): [-1], ('hr', 0, 0): [0x12345], ('c', 0, 0): [0x10000ffff]}
  register_file = IR3RegisterFile(regs, 1)
  assert register_file[('r', 0, 0)] == [0xffffffff]
  assert register_file[('hr', 0, 0)] == [0x2345]
  assert register_file[('c', 0, 0)] == [0xffff]
  assert register_file[('hc', 0, 0)] == [0xffff]


@pytest.mark.parametrize('reg', (
  ('x', 0, 0), ('r', -1, 0), ('r', 0, 4), ('r', 0),
  ('r', 61, 0), ('r', 62, 0), ('hr', 61, 0), ('hr', 62, 0), ('r', 64, 0), ('c', 512, 0), ('p', 1, 0),
))
def test_invalid_register_rejected(reg):
  with pytest.raises(ValueError): IR3RegisterFile({reg: [0]}, 1)


def test_invalid_register_value_rejected():
  with pytest.raises(TypeError): IR3RegisterFile({('r', 0, 0): [1.0]}, 1)
  with pytest.raises(ValueError): IR3RegisterFile({('p', 0, 0): [2]}, 1)


def test_constant_register_is_read_only():
  register_file = IR3RegisterFile({('c', 0, 0): [7]}, 1)
  assert register_file[('c', 0, 0)] == [7]
  assert register_file[('hc', 0, 0)] == [7]
  with pytest.raises(ValueError): register_file[('c', 0, 0)] = [9]
  with pytest.raises(ValueError): register_file.write(('hc', 0, 0), [9], [True])


def test_half_constant_has_no_independent_storage():
  with pytest.raises(ValueError, match='derived from the full constant file'):
    IR3RegisterFile({('hc', 0, 0): [1]}, 1)


def test_trunc_preserves_nonfinite_values():
  source, dst = ('r', 0, 0), ('r', 1, 0)
  regs = {source: _bits(math.inf, -math.inf, math.nan)}
  execute_instructions([IR3Instruction('trunc.f', dst, (source,), False, 0)], regs, 3)
  values = _floats(regs[dst])
  assert values[:2] == [math.inf, -math.inf]
  assert math.isnan(values[2])


def test_floor_rounds_toward_negative_infinity():
  source, dst = ('r', 0, 2), ('r', 3, 3)
  regs = {source: _bits(1.75, -1.25, math.inf, math.nan)}
  execute_instructions([IR3Instruction('floor.f', dst, (source,), False, 0)], regs, 4)
  values = _floats(regs[dst])
  assert values[:3] == [1.0, -2.0, math.inf]
  assert math.isnan(values[3])


def test_repeated_floor_advances_source_and_destination():
  inst = decode_ir3(bytes.fromhex('020000000f193041'))[0]  # (ss)(rpt1)floor.f r3.w, (r)r0.z
  assert (inst.name, inst.dst, inst.srcs, inst.repeat, inst.repeat_srcs, inst.ss) == \
    ('floor.f', ('r', 3, 3), (('r', 0, 2),), 1, (True,), True)
  regs = {('r', 0, 2): _bits(1.75), ('r', 0, 3): _bits(-1.25)}
  execute_instructions([inst], regs, 1)
  assert (_floats(regs[('r', 3, 3)]), _floats(regs[('r', 4, 0)])) == ([1.0], [-2.0])


def test_sine_uses_radians():
  source, dst = ('r', 0, 2), ('r', 4, 0)
  regs = {source: _bits(0.0, math.pi / 2, -math.pi / 2, math.pi)}
  execute_instructions([IR3Instruction('sin', dst, (source,), False, 0)], regs, 4)
  assert _floats(regs[dst]) == pytest.approx([0.0, 1.0, -1.0, 0.0], abs=1e-6)


def test_cosine_uses_radians():
  source, dst = ('r', 0, 0), ('r', 1, 0)
  regs = {source: _bits(0.0, math.pi / 2, -math.pi / 2, math.pi)}
  execute_instructions([IR3Instruction('cos', dst, (source,), False, 0)], regs, 4)
  assert _floats(regs[dst]) == pytest.approx([1.0, 0.0, 0.0, -1.0], abs=1e-6)


def test_repeated_cosine_advances_source_and_destination():
  source, dst = ('r', 0, 0), ('r', 1, 0)
  regs = {source: _bits(0.0), ('r', 0, 1): _bits(math.pi)}
  inst = IR3Instruction('cos', dst, (source,), False, 0, repeat=1, repeat_srcs=(True,))
  execute_instructions([inst], regs, 1)
  assert _floats(regs[dst]) == pytest.approx([1.0], abs=1e-6)
  assert _floats(regs[('r', 1, 1)]) == pytest.approx([-1.0], abs=1e-6)


def test_repeated_sine_advances_source():
  inst = decode_ir3(bytes.fromhex('070000000e0b9080'))[0]  # (rpt3)sin r3.z, (r)r1.w
  assert (inst.name, inst.dst, inst.srcs, inst.repeat, inst.repeat_srcs) == \
    ('sin', ('r', 3, 2), (('r', 1, 3),), 3, (True,))
  regs = {('r', 1 + (3 + component) // 4, (3 + component) % 4): _bits(component * math.pi / 2)
          for component in range(4)}
  execute_instructions([inst], regs, 1)
  assert [_floats(regs[('r', 3 + (2 + component) // 4, (2 + component) % 4)])[0] for component in range(4)] == \
    pytest.approx([0.0, 1.0, 0.0, -1.0], abs=1e-6)


def test_repeated_float_negation_advances_source():
  inst = decode_ir3(bytes.fromhex('07400000101bd040'))[0]  # (ss)(rpt3)absneg.f r4.x, (neg)(r)r1.w
  assert (inst.name, inst.dst, inst.srcs, inst.repeat, inst.repeat_srcs, inst.ss) == \
    ('absneg.f', ('r', 4, 0), (('r', 1, 3),), 3, (True,), True)
  regs = {('r', 1 + (3 + component) // 4, (3 + component) % 4): _bits(float(component + 1))
          for component in range(4)}
  execute_instructions([inst], regs, 1)
  assert [_floats(regs[('r', 4 + component // 4, component % 4)])[0] for component in range(4)] == \
    [-1.0, -2.0, -3.0, -4.0]


def test_signed_half_negation():
  inst = decode_ir3(bytes.fromhex('0c4000000c084843'))[0]  # (nop3) absneg.s hr3.x, (neg)hr3.x
  assert (inst.name, inst.dst, inst.srcs, inst.src_neg) == \
    ('absneg.s', ('hr', 3, 0), (('hr', 3, 0),), (True,))
  regs = {('hr', 3, 0): [0x0001, 0xffff, 0x8000, 0x7fff]}
  execute_instructions([inst], regs, 4)
  assert regs[('hr', 3, 0)] == [0xffff, 0x0001, 0x8000, 0x8001]


def test_signed_half_to_unsigned_byte_conversion():
  inst = decode_ir3(bytes.fromhex('0c0000000c801120'))[0]  # cov.s16u8 hr3.x, hr3.x
  assert (inst.name, inst.dst, inst.srcs) == ('cov.s16u8', ('hr', 3, 0), (('hr', 3, 0),))
  regs = {('hr', 3, 0): [0, 255, 256, 0xffff]}
  execute_instructions([inst], regs, 4)
  assert regs[('hr', 3, 0)] == [0, 255, 0, 255]


def test_signed_half_to_unsigned_byte_conversion_with_sync():
  # Mesa emits this form for an int16-to-uint8 Tensor cast when it targets A630.
  inst = decode_ir3(bytes.fromhex('0000000000801130'))[0]  # (sy)cov.s16u8 hr0.x, hr0.x
  assert (inst.name, inst.dst, inst.srcs, inst.sy) == \
    ('cov.s16u8', ('hr', 0, 0), (('hr', 0, 0),), True)


def test_unsigned_half_to_unsigned_byte_conversion_with_sync():
  # Mesa emits this form for a uint16-to-uint8 Tensor cast when it targets A630.
  inst = decode_ir3(bytes.fromhex('0000000000800930'))[0]  # (sy)cov.u16u8 hr0.x, hr0.x
  assert (inst.name, inst.dst, inst.srcs, inst.sy) == \
    ('cov.u16u8', ('hr', 0, 0), (('hr', 0, 0),), True)
  regs = {('hr', 0, 0): [0, 255, 256, 0xffff]}
  execute_instructions([inst], regs, 4)
  assert regs[('hr', 0, 0)] == [0, 255, 0, 255]


def test_repeated_unsigned_word_to_unsigned_byte_conversion():
  # Mesa emits this form for a four-element uint32-to-uint8 Tensor cast when it targets A630.
  inst = decode_ir3(bytes.fromhex('02000000008b0d20'))[0]  # (rpt3)cov.u32u8 hr0.x, (r)r0.z
  assert (inst.name, inst.dst, inst.srcs, inst.repeat, inst.repeat_srcs) == \
    ('cov.u32u8', ('hr', 0, 0), (('r', 0, 2),), 3, (True,))
  regs = {('r', 0, 2): [0], ('r', 0, 3): [255], ('r', 1, 0): [256], ('r', 1, 1): [257]}
  execute_instructions([inst], regs, 1)
  assert tuple(regs[('hr', 0, component)][0] for component in range(4)) == (0, 255, 0, 1)


def test_unsigned_word_to_unsigned_byte_conversion_with_sync():
  # Mesa emits this form for a uint32-to-uint8 Tensor cast when it targets A630.
  inst = decode_ir3(bytes.fromhex('0c00000002800d30'))[0]  # (sy)cov.u32u8 hr0.z, r3.x
  assert (inst.name, inst.dst, inst.srcs, inst.sy) == \
    ('cov.u32u8', ('hr', 0, 2), (('r', 3, 0),), True)
  regs = {('r', 3, 0): [0, 255, 256, 0xffffffff]}
  execute_instructions([inst], regs, 4)
  assert regs[('hr', 0, 2)] == [0, 255, 0, 255]


def test_unsigned_word_to_signed_half_conversion():
  inst = decode_ir3(bytes.fromhex('340000000f000d20'))[0]  # cov.u32s16 hr3.w, r13.x
  assert (inst.name, inst.dst, inst.srcs) == ('cov.u32s16', ('hr', 3, 3), (('r', 13, 0),))
  regs = {('r', 13, 0): [0, 0x7fff, 0x8000, 0xffff, 0x12345678]}
  execute_instructions([inst], regs, 5)
  assert regs[('hr', 3, 3)] == [0, 0x7fff, 0x8000, 0xffff, 0x5678]


def test_unsigned_word_to_unsigned_half_conversion():
  inst = decode_ir3(bytes.fromhex('2100000011800c20'))[0]  # cov.u32u16 hr4.y, r8.y
  assert (inst.name, inst.dst, inst.srcs) == ('cov.u32u16', ('hr', 4, 1), (('r', 8, 1),))
  regs = {('r', 8, 1): [0, 0xffff, 0x10000, 0x12345678]}
  execute_instructions([inst], regs, 4)
  assert regs[('hr', 4, 1)] == [0, 0xffff, 0, 0x5678]


def test_repeated_unsigned_word_to_unsigned_half_conversion():
  inst = decode_ir3(bytes.fromhex('12000000028a0c30'))[0]  # (sy)(rpt2)cov.u32u16 hr0.z, (r)r4.z
  assert (inst.name, inst.dst, inst.srcs, inst.repeat, inst.repeat_srcs, inst.sy) == \
    ('cov.u32u16', ('hr', 0, 2), (('r', 4, 2),), 2, (True,), True)
  regs = {('r', 4, 2): [0x12345678], ('r', 4, 3): [0x00010000], ('r', 5, 0): [0x0000ffff]}
  execute_instructions([inst], regs, 1)
  assert tuple(regs[dst][0] for dst in (('hr', 0, 2), ('hr', 0, 3), ('hr', 1, 0))) == (0x5678, 0, 0xffff)


def test_unsigned_half_addition():
  inst = decode_ir3(bytes.fromhex('0b000c000b080842'))[0]  # (nop3) add.u hr2.w, hr2.w, hr3.x
  assert (inst.name, inst.dst, inst.srcs) == ('add.u', ('hr', 2, 3), (('hr', 2, 3), ('hr', 3, 0)))
  regs = {('hr', 2, 3): [0xffff, 1, 0x8000], ('hr', 3, 0): [1, 2, 0x8000]}
  execute_instructions([inst], regs, 3)
  assert regs[('hr', 2, 3)] == [0, 3, 0]


@pytest.mark.parametrize('name,values,expected', (
  ('add.u', (0xffff, 1), 0),
  ('sub.u', (0, 1), 0xffff),
  ('not.b', (0,), 0xffff),
  ('shl.b', (0x8000, 1), 0),
  ('ashr.b', (0x8000, 1), 0xc000),
))
def test_half_integer_result_zero_extends_to_full(name, values, expected):
  dst, src = ('r', 1, 0), ('hr', 0, 0)
  if name in ('shl.b', 'ashr.b'):
    srcs, repeat_srcs, regs = (src, values[1]), (False, False), {src: [values[0]]}
  else:
    srcs = tuple(('hr', 0, component) for component in range(len(values)))
    repeat_srcs, regs = (False,) * len(srcs), {reg: [value] for reg, value in zip(srcs, values, strict=True)}
  execute_instructions([IR3Instruction(name, dst, srcs, False, 0, repeat_srcs=repeat_srcs, src_half=True)], regs, 1)
  assert regs[dst] == [expected]


@pytest.mark.parametrize('name,src_half,lhs,rhs,expected', (
  ('min.u', True, [0xffff, 1], [0, 2], [0, 1]),
  ('max.u', True, [0xffff, 1], [0, 2], [0xffff, 2]),
  ('min.s', True, [0xffff, 1], [0, 2], [0xffffffff, 1]),
  ('max.s', False, [0xffffffff, 1], [0, 2], [0, 2]),
))
def test_integer_minmax(name, src_half, lhs, rhs, expected):
  source_kind = 'hr' if src_half else 'r'
  src0, src1, dst = (source_kind, 0, 0), (source_kind, 0, 1), ('r', 1, 0)
  regs = {src0: lhs, src1: rhs}
  execute_instructions([IR3Instruction(name, dst, (src0, src1), False, 0, src_half=src_half)], regs, 2)
  assert regs[dst] == expected


def test_repeated_unsigned_max():
  inst = decode_ir3(bytes.fromhex('1900080026091043'))[0]  # (rpt1)max.u r9.z, (r)r6.y, r2.x
  assert (inst.name, inst.dst, inst.srcs, inst.repeat, inst.repeat_srcs) == \
    ('max.u', ('r', 9, 2), (('r', 6, 1), ('r', 2, 0)), 1, (True, False))
  regs = {('r', 6, 1): [3, 10], ('r', 6, 2): [7, 2], ('r', 2, 0): [5, 5]}
  execute_instructions([inst], regs, 2)
  assert regs[('r', 9, 2)] == [5, 10]
  assert regs[('r', 9, 3)] == [7, 5]


def test_half_integer_multiply_low_bits():
  inst = decode_ir3(bytes.fromhex('0b0007000b082846'))[0]  # (nop3) mul.s24 hr2.w, hr2.w, hr1.w
  assert (inst.name, inst.dst, inst.srcs) == ('mul.s24', ('hr', 2, 3), (('hr', 2, 3), ('hr', 1, 3)))
  regs = {('hr', 2, 3): [0xffff, 0x8000, 0x1234], ('hr', 1, 3): [2, 2, 10]}
  execute_instructions([inst], regs, 3)
  assert regs[('hr', 2, 3)] == [0xfffe, 0, 0xb608]


def test_unsigned_half_right_shift():
  inst = decode_ir3(bytes.fromhex('0b0007200b08e846'))[0]  # (nop3) shr.b hr2.w, hr2.w, h(7)
  assert (inst.name, inst.dst, inst.srcs) == ('shr.b', ('hr', 2, 3), (('hr', 2, 3), 7))
  regs = {('hr', 2, 3): [0xffff, 0x8000, 0x007f]}
  execute_instructions([inst], regs, 3)
  assert regs[('hr', 2, 3)] == [0x01ff, 0x0100, 0]


def test_unsigned_half_right_shift_masks_amount_to_four_bits():
  inst = decode_ir3(bytes.fromhex('101002000208e846'))[0]  # (nop3)shr.b hr0.z, hc4.x, hr0.z
  assert (inst.name, inst.dst, inst.srcs) == ('shr.b', ('hr', 0, 2), (('hc', 4, 0), ('hr', 0, 2)))
  regs = {('c', 2, 0): [0x8001, 0x8001], ('hr', 0, 2): [16, 17]}
  execute_instructions([inst], regs, 2)
  assert regs[('hr', 0, 2)] == [0x8001, 0x4000]


def test_repeated_float_truncate():
  inst = decode_ir3(bytes.fromhex('0c000000100bb051'))[0]  # (sy)(rpt3)trunc.f r4.x, (r)r3.x
  assert (inst.name, inst.dst, inst.srcs, inst.repeat, inst.repeat_srcs) == \
    ('trunc.f', ('r', 4, 0), (('r', 3, 0),), 3, (True,))
  regs = {('r', 3, component): _bits(value) for component, value in enumerate((1.9, -2.9, 3.1, -4.1))}
  execute_instructions([inst], regs, 1)
  assert [_floats(regs[('r', 4, component)])[0] for component in range(4)] == [1.0, -2.0, 3.0, -4.0]


def test_reciprocal_preserves_zero_sign():
  source, dst = ('r', 0, 0), ('r', 1, 0)
  regs = {source: _bits(0.0, -0.0, math.inf, -math.inf)}
  execute_instructions([IR3Instruction('rcp', dst, (source,), False, 0)], regs, 4)
  assert _floats(regs[dst]) == [math.inf, -math.inf, 0.0, -0.0]
  assert math.copysign(1.0, _floats(regs[dst])[3]) == -1.0


def test_reciprocal_scheduling_flag():
  inst = decode_ir3(bytes.fromhex('1700000017101080'))[0]  # (ss)rcp r5.w, r5.w
  assert (inst.name, inst.dst, inst.srcs, inst.ss) == \
    ('rcp', ('r', 5, 3), (('r', 5, 3),), True)


def test_absolute_sqrt_scheduling_flag():
  inst = decode_ir3(bytes.fromhex('178000001710d080'))[0]  # (ss)sqrt r5.w, (abs)r5.w
  assert (inst.name, inst.dst, inst.srcs, inst.ss) == \
    ('sqrt.abs', ('r', 5, 3), (('r', 5, 3),), True)
  regs = {('r', 5, 3): _bits(-4.0, 0.0, 9.0)}
  execute_instructions([inst], regs, 3)
  assert _floats(regs[('r', 5, 3)]) == [2.0, 0.0, 3.0]


def test_repeated_sqrt_advances_source_and_destination():
  inst = decode_ir3(bytes.fromhex('178000001709d080'))[0]  # (rpt1)sqrt r5.w, (abs)(r)r5.w
  assert (inst.name, inst.dst, inst.srcs, inst.repeat, inst.repeat_srcs) == \
    ('sqrt.abs', ('r', 5, 3), (('r', 5, 3),), 1, (True,))
  regs = {('r', 5, 3): _bits(-4.0), ('r', 6, 0): _bits(9.0)}
  execute_instructions([inst], regs, 1)
  assert (_floats(regs[('r', 5, 3)]), _floats(regs[('r', 6, 0)])) == ([2.0], [3.0])


def test_repeated_rsq_advances_source_and_destination():
  inst = decode_ir3(bytes.fromhex('1700000017093080'))[0]  # (rpt1)rsq r5.w, (r)r5.w
  assert (inst.name, inst.dst, inst.srcs, inst.repeat, inst.repeat_srcs) == \
    ('rsq', ('r', 5, 3), (('r', 5, 3),), 1, (True,))
  regs = {('r', 5, 3): _bits(4.0), ('r', 6, 0): _bits(16.0)}
  execute_instructions([inst], regs, 1)
  assert (_floats(regs[('r', 5, 3)]), _floats(regs[('r', 6, 0)])) == ([0.5], [0.25])


def test_uniform_branch_taken_and_fallthrough():
  predicate, source, dst = ('p', 0, 0), ('r', 0, 0), ('r', 1, 0)
  program = [
    IR3Instruction('br', None, (predicate, 2, False), False, 0),
    IR3Instruction('mov.u32u32', dst, (source,), False, 0),
    IR3Instruction('end', None, (), False, 0),
  ]
  taken = {predicate: [1, 1], source: [7, 9]}
  execute_instructions(program, taken, 2)
  assert dst not in taken
  fallthrough = {predicate: [0, 0], source: [7, 9]}
  execute_instructions(program, fallthrough, 2)
  assert fallthrough[dst] == [7, 9]

  inverted = {predicate: [1, 1], source: [7, 9]}
  program[0] = IR3Instruction('br', None, (predicate, 2, True), False, 0)
  execute_instructions(program, inverted, 2)
  assert inverted[dst] == [7, 9]


@pytest.mark.parametrize('instruction, regs', (
  (IR3Instruction('jump', None, (-2,), False, 0), {}),
  (IR3Instruction('br', None, (('p', 0, 0), 3, False), False, 0), {('p', 0, 0): [1]}),
))
def test_control_flow_target_outside_shader(instruction, regs):
  with pytest.raises(ValueError, match='outside the shader'):
    execute_instructions([instruction], regs, 1)


@pytest.mark.parametrize('code, name', (
  ('0200000020008000', 'brao'),
  ('0200000040008000', 'braa'),
))
def test_decode_two_predicate_branch(code, name):
  inst = decode_ir3(bytes.fromhex(code))[0]
  assert (inst.name, inst.srcs) == (name, (('p', 0, 0), ('p', 0, 0), 2, False, False))


@pytest.mark.parametrize('name, first, second, inverted_first, expected', (
  ('brao', [1, 1], [0, 0], False, [9, 9]),
  ('braa', [1, 1], [1, 0], False, [9, 7]),
  ('brao', [0, 0], [0, 0], True, [9, 9]),
  ('braa', [0, 0], [1, 0], True, [9, 7]),
))
def test_two_predicate_branch(name, first, second, inverted_first, expected):
  predicate1, predicate2, source, dst = ('p', 0, 0), ('p', 0, 1), ('r', 0, 0), ('r', 1, 0)
  program = [
    IR3Instruction(name, None, (predicate1, predicate2, 2, inverted_first, False), False, 0),
    IR3Instruction('mov.u32u32', dst, (source,), False, 0),
    IR3Instruction('end', None, (), False, 0, jp=True),
  ]
  regs = {predicate1: first, predicate2: second, source: [7, 7], dst: [9, 9]}
  execute_instructions(program, regs, 2)
  assert regs[dst] == expected


def test_divergent_branch_reconverges():
  predicate, fallthrough, taken, dst = ('p', 0, 0), ('r', 0, 0), ('r', 0, 1), ('r', 1, 0)
  program = [
    IR3Instruction('br', None, (predicate, 3, False), False, 0),
    IR3Instruction('mov.u32u32', dst, (fallthrough,), False, 0),
    IR3Instruction('jump', None, (2,), False, 0),
    IR3Instruction('mov.u32u32', dst, (taken,), False, 0),
    IR3Instruction('nop', None, (), False, 0, jp=True),
    IR3Instruction('end', None, (), False, 0),
  ]
  regs = {predicate: [1, 0, 1, 0], fallthrough: [10] * 4, taken: [20] * 4}
  execute_instructions(program, regs, 4)
  assert regs[dst] == [20, 10, 20, 10]


def test_divergent_branch_requires_join_point():
  predicate, source, dst = ('p', 0, 0), ('r', 0, 0), ('r', 1, 0)
  program = [
    IR3Instruction('br', None, (predicate, 2, False), False, 0),
    IR3Instruction('mov.u32u32', dst, (source,), False, 0),
    IR3Instruction('end', None, (), False, 0),
  ]
  with pytest.raises(ValueError, match='unresolved divergent lanes'):
    execute_instructions(program, {predicate: [1, 0], source: [7, 9]}, 2)


def test_divergent_workgroup_barrier_fails_closed():
  predicate = ('p', 0, 0)
  program = [
    IR3Instruction('br', None, (predicate, 2, False), False, 0),
    IR3Instruction('bar.g', None, (), False, 0),
    IR3Instruction('bar.g', None, (), False, 0),
  ]
  with pytest.raises(NotImplementedError, match='divergent workgroup barrier'):
    execute_instructions(program, {predicate: [1, 0]}, 2)


def test_predicated_workgroup_barrier_fails_closed():
  predicate = ('p', 0, 0)
  program = [
    IR3Instruction('predt', None, (), False, 0),
    IR3Instruction('bar.g', None, (), False, 0),
  ]
  with pytest.raises(NotImplementedError, match='divergent workgroup barrier'):
    execute_instructions(program, {predicate: [1, 0]}, 2)


def test_decoded_divergent_branch_reconverges():
  code = bytes.fromhex(
    '0300000000008000'  # br p0.x, #3
    '0a00000004c04c20'  # mov.u32u32 r1.x, 10
    '0200000000000001'  # jump #2
    '1400000004c04c20'  # mov.u32u32 r1.x, 20
    '000000000bc04c28'  # (jp)mov.u32u32 r2.w, 0
    '0000000000000003') # end
  instructions = decode_ir3(code)
  assert [inst.name for inst in instructions] == ['br', 'mov.u32u32', 'jump', 'mov.u32u32', 'mov.u32u32', 'end']
  regs = {('p', 0, 0): [1, 0, 1, 0]}
  execute_instructions(instructions, regs, 4)
  assert regs[('r', 1, 0)] == [20, 10, 20, 10]


def test_predication_modes():
  predicate, source = ('p', 0, 0), ('r', 0, 0)
  true_dst, false_dst, all_dst = ('r', 1, 0), ('r', 1, 1), ('r', 1, 2)
  program = [
    IR3Instruction('predt', None, (), False, 0),
    IR3Instruction('mov.u32u32', true_dst, (source,), False, 0),
    IR3Instruction('predf', None, (), False, 0),
    IR3Instruction('mov.u32u32', false_dst, (source,), False, 0),
    IR3Instruction('prede', None, (), False, 0),
    IR3Instruction('mov.u32u32', all_dst, (source,), False, 0),
  ]
  regs = {predicate: [1, 0, 1], source: [4, 5, 6], true_dst: [10, 11, 12], false_dst: [20, 21, 22]}
  execute_instructions(program, regs, 3)
  assert regs[true_dst] == [4, 11, 6]
  assert regs[false_dst] == [20, 5, 22]
  assert regs[all_dst] == [4, 5, 6]


def test_partial_predicated_destination_is_undefined():
  predicate, source, dst = ('p', 0, 0), ('r', 0, 0), ('r', 1, 0)
  program = [IR3Instruction('predt', None, (), False, 0), IR3Instruction('mov.u32u32', dst, (source,), False, 0)]
  register_file = execute_instructions(program, {predicate: [1, 0], source: [4, 5]}, 2)
  with pytest.raises(KeyError): register_file[dst]


def test_complementary_predicated_writes_define_destination():
  predicate, true_source, false_source, dst = ('p', 0, 0), ('r', 0, 0), ('r', 0, 1), ('r', 1, 0)
  program = [
    IR3Instruction('predt', None, (), False, 0),
    IR3Instruction('mov.u32u32', dst, (true_source,), False, 0),
    IR3Instruction('predf', None, (), False, 0),
    IR3Instruction('mov.u32u32', dst, (false_source,), False, 0),
  ]
  regs = {predicate: [1, 0], true_source: [4, 5], false_source: [6, 7]}
  register_file = execute_instructions(program, regs, 2)
  assert register_file[dst] == [4, 7]


def test_predicate_true_join_point():
  inst = decode_ir3(bytes.fromhex('000000000000820e'))[0]  # (jp)predt
  assert inst.name == 'predt' and inst.jp


@pytest.mark.parametrize('control', (
  IR3Instruction('br', None, (('p', 0, 0), 1, False), False, 0),
  IR3Instruction('jump', None, (1,), False, 0),
))
def test_control_flow_inside_predication_is_rejected(control):
  program = [IR3Instruction('predt', None, (), False, 0), control, IR3Instruction('end', None, (), False, 0)]
  with pytest.raises(NotImplementedError, match='inside predication'):
    execute_instructions(program, {('p', 0, 0): [1]}, 1)


def test_uniform_backward_branch_loop():
  counter, predicate = ('r', 0, 0), ('p', 0, 0)
  program = [
    IR3Instruction('add.u', counter, (counter, -1), False, 0),
    IR3Instruction('cmps.s.ne', predicate, (counter, 0), False, 0),
    IR3Instruction('br', None, (predicate, -2, False), False, 0),
    IR3Instruction('end', None, (), False, 0),
  ]
  regs = {counter: [3, 3]}
  execute_instructions(program, regs, 2)
  assert regs[counter] == [0, 0]


def test_infinite_uniform_loop_is_rejected():
  program = [IR3Instruction('jump', None, (0,), False, 0)]
  with pytest.raises(RuntimeError, match='likely infinite loop'):
    execute_instructions(program, {}, 1)


def test_nested_divergence_reconverges():
  outer, inner = ('p', 0, 0), ('p', 0, 1)
  source10, source11, source20, dst = ('r', 0, 0), ('r', 0, 1), ('r', 0, 2), ('r', 1, 0)
  program = [
    IR3Instruction('br', None, (outer, 7, False), False, 0),
    IR3Instruction('br', None, (inner, 3, False), False, 0),
    IR3Instruction('mov.u32u32', dst, (source10,), False, 0),
    IR3Instruction('jump', None, (2,), False, 0),
    IR3Instruction('mov.u32u32', dst, (source11,), False, 0),
    IR3Instruction('nop', None, (), False, 0, jp=True),
    IR3Instruction('jump', None, (3,), False, 0),
    IR3Instruction('mov.u32u32', dst, (source20,), False, 0),
    IR3Instruction('jump', None, (1,), False, 0),
    IR3Instruction('nop', None, (), False, 0, jp=True),
    IR3Instruction('end', None, (), False, 0),
  ]
  regs = {outer: [1, 0, 0, 1], inner: [0, 1, 0, 1],
          source10: [10] * 4, source11: [11] * 4, source20: [20] * 4}
  execute_instructions(program, regs, 4)
  assert regs[dst] == [20, 11, 10, 20]

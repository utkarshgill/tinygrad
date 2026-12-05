from test.qcom.hw.helpers import run_oracle


def test_oracle_pipeline():
  result = run_oracle("add_u32")
  assert result["gpu_id"] == [6, 3, 0]
  assert result["output"] == [0, 0, 0x80000000, 1]
  assert result["images"]


def test_select_register_probe():
  result = run_oracle("select_u8")
  assert result["output"] == [0x9a, 0x34, 0x56, 0xf0]
  assert any("sel.b16" in image["mesa_disassembly"] for image in result["images"])


def test_unsigned_compare_probe():
  result = run_oracle("compare_u32_max")
  assert result["output"] == [True, True, True, False]


def test_byte_sign_extension_probe():
  result = run_oracle("sign_extend_i8")
  assert result["output"] == [0, 0x7f, 0xff80, 0xffff]
  assert any("cov.u8s16" in image["mesa_disassembly"] for image in result["images"])


def test_half_integer_multiply_probe():
  result = run_oracle("multiply_i16")
  assert result["output"] == [0xfffe, 0, 0xb608, 60000]
  assert any("mul.s24" in image["mesa_disassembly"] for image in result["images"])


def test_full_integer_multiply_probe():
  result = run_oracle("multiply_u32")
  assert result["output"] == [0x000a0008, 0xfff9000f, 0xfffffffe, 0x80000000]
  disassembly = "\n".join(image["mesa_disassembly"] for image in result["images"])
  assert all(opcode in disassembly for opcode in ("mull.u", "madsh.m16"))


def test_variable_u64_shift_probe():
  result = run_oracle("shift_u64_variable")
  assert result["output"] == [0x0123456789abcdef, 0x0080000000000000, 0x00000001ffffffff, 0]
  assert any("shrg" in image["mesa_disassembly"] for image in result["images"])


def test_u16_shift_boundary_probe():
  result = run_oracle("shift_u16_boundary")
  assert result["output"] == [0x8001, 0x4000, 0x2000, 0x1000]
  assert any("shr.b" in image["mesa_disassembly"] for image in result["images"])


def test_half_constant_probe():
  result = run_oracle("half_constant_add")
  image = next(image for image in result["images"] if "(r)hc" in image["mesa_disassembly"])
  assert image["immediate_offset"] == 64
  assert image["immediate_hex"] == "0000c03f000020400000604000009040"
  assert result["output"] == [0x3e00, 0x4100, 0x4300, 0x4480]


def test_half_multiply_to_full_probe():
  result = run_oracle("half_multiply_to_full")
  assert result["output"] == [0x3f804000, 0x3f806000, 0x3f800000, 0x407fe000]
  assert any("mul.f r" in image["mesa_disassembly"] and ", hr" in image["mesa_disassembly"] for image in result["images"])


def test_shared_memory_probe():
  result = run_oracle("shared_rotate")
  assert result["pm4_local_size"] == [[128, 1, 1]]
  assert result["output"] == [*range(1, 128), 0, *range(129, 256), 128]
  disassembly = "\n".join(image["mesa_disassembly"] for image in result["images"])
  assert all(opcode in disassembly for opcode in ("stl.u32", "bar.g", "ldl.u32"))


def test_private_memory_probe():
  result = run_oracle("private_lookup")
  image = next(image for image in result["images"] if image["pvtmem_size"])
  assert image["pvtmem_size"] == 512
  assert result["output"] == [0, 37, 74, 111]
  assert all(opcode in image["mesa_disassembly"] for opcode in ("stp.u32", "ldp.u32"))


def test_divergent_loop_probe():
  result = run_oracle("divergent_loop")
  assert result["output"] == [1, 2, 3, 4]
  disassembly = "\n".join(image["mesa_disassembly"] for image in result["images"])
  assert "br " in disassembly
  assert "jump " in disassembly


def test_conversion_matrix_probe():
  result = run_oracle("conversion_matrix")
  assert result["output"] == [
    0x00000000, 0x3f800000, 0x4f000000, 0x4f800000,
    0xcf000000, 0xbf800000, 0x00000000, 0x4f000000,
    0xfffffffe, 0x00000000, 0x00000001, 0x0000ffe0,
    0x00000000, 0x00000001, 0x00000001, 0xffffff00,
    0x00000000, 0x00003c00, 0x00007800, 0x00007c00,
    0x00000000, 0x3f800000, 0x47000000, 0x477fff00,
    0x00000000, 0x80000000, 0x3f800000, 0x477fe000,
    0x0000c180, 0x00008000, 0x00003e00, 0x00007bff,
  ]
  disassembly = "\n".join(image["mesa_disassembly"] for image in result["images"])
  assert all(opcode in disassembly for opcode in
             ("cov.u32f32", "cov.s32f32", "cov.f32s32", "cov.u16f16",
              "cov.u16f32", "cov.f16f32", "cov.f32f16"))
  assert "cov.f32u32" in disassembly or all(opcode in disassembly for opcode in ("cov.f32s32", "sel.b32"))

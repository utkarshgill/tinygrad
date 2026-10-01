import unittest, subprocess, platform, struct
from unittest.mock import patch
from tinygrad.runtime.support.compiler_cpu import ClangCompiler
from tinygrad.runtime.support.elf import elf_loader, jit_loader
from tinygrad.runtime.autogen import libc
from tinygrad.runtime.support.c import DLL

class TestElfLoader(unittest.TestCase):
  def test_arm64_trampoline_alignment(self):
    target = 1 << 40
    for relocation, opcode in ((libc.R_AARCH64_CALL26, 0x94000000), (libc.R_AARCH64_JUMP26, 0x14000000)):
      for tail_size in range(8):
        with self.subTest(relocation=relocation, tail_size=tail_size):
          image = struct.pack('<I', opcode) + bytes(tail_size)
          with patch('tinygrad.runtime.support.elf.elf_loader', return_value=(image, [], [(0, target, relocation, 0)])):
            loaded = jit_loader(b'')
          instruction, = struct.unpack_from('<I', loaded)
          trampoline = (instruction & 0x3ffffff) * 4
          self.assertEqual(instruction & ~0x3ffffff, opcode)
          self.assertEqual(trampoline % 8, 0)
          self.assertGreaterEqual(trampoline, len(image))
          self.assertEqual(struct.unpack_from('<IIQ', loaded, trampoline), (0x58000051, 0xD61F0220, target))

  def test_load_clang_jit_strtab(self):
    src = '''
      int something; // will be a load from a relocation (needed for .rela.text to exist)
      int test(int x) {
        return something + x;
      }
    '''
    args = ('-x', 'c', '-c', '-target', f'{platform.machine()}-none-unknown-elf', '-march=native', '-fPIC', '-O2', '-ffreestanding', '-nostdlib')
    obj = subprocess.check_output(('clang',) + args + ('-', '-o', '-'), input=src.encode('utf-8'))
    _, sections, _ = elf_loader(obj)
    section_names = [sh.name for sh in sections]
    assert '.text' in section_names and '.rela.text' in section_names, str(section_names)
  def test_clang_jit_compiler_external_raise(self):
    src = '''
      int evil_external_function(int);
      int test(int x) {
        return evil_external_function(x+2)*2;
      }
    '''
    with self.assertRaisesRegex(RuntimeError, 'evil_external_function'):
      elf_loader(ClangCompiler([{'AMD64':'x86_64', 'aarch64':'arm64'}.get(m:=platform.machine(), m), "native"]).compile(src))
  def test_link(self):
    src = '''
      float powf(float, float); // from libm
      float test(float x, float y) { return powf(x, y); }
    '''
    args = ('-x', 'c', '-c', '-target', f'{platform.machine()}-none-unknown-elf', '-march=native', '-fPIC', '-O2', '-ffreestanding', '-nostdlib')
    obj = subprocess.check_output(('clang',) + args + ('-', '-o', '-'), input=src.encode())
    with self.assertRaisesRegex(RuntimeError, 'powf'): elf_loader(obj)
    elf_loader(obj, link_libs=[DLL('m', 'm')])

if __name__ == '__main__':
  unittest.main()

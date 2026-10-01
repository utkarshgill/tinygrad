import pytest

from test.mockgpu.qcom import generate_a6xx as generate


def test_literal_define_rejects_expressions_and_duplicate_definitions(tmp_path):
  header = tmp_path / 'sizes.h'
  header.write_text('#define DESCRIPTOR_DWORDS 16\n')
  assert generate.literal_define(header, 'DESCRIPTOR_DWORDS') == 16
  for source in ('#define DESCRIPTOR_DWORDS (4 * 4)\n', '#define DESCRIPTOR_DWORDS 16\n' * 2):
    header.write_text(source)
    with pytest.raises(ValueError, match='expected one integer definition'):
      generate.literal_define(header, 'DESCRIPTOR_DWORDS')


def test_fetch_rejects_changed_cached_source(tmp_path, monkeypatch):
  monkeypatch.chdir(tmp_path)
  monkeypatch.setattr(generate, 'fetch', lambda url, *, name, sha256: name.write_text('changed source'))
  with pytest.raises(ValueError, match='a6xx.xml hash mismatch'): generate.fetch_sources()


@pytest.mark.parametrize('stale', [None, '# stale\n'])
def test_check_does_not_write_output(tmp_path, monkeypatch, stale):
  output = tmp_path / 'a6xx_constants.py'
  monkeypatch.setattr(generate, 'fetch_sources', lambda: tmp_path)
  monkeypatch.setattr(generate, 'render', lambda source: '# generated\n')
  if stale is not None: output.write_text(stale)
  with pytest.raises(SystemExit, match='out of date'): generate.main(['--output', str(output), '--check'])
  assert (output.read_text() if output.exists() else None) == stale
  assert generate.main(['--output', str(output)]) == 0
  assert generate.main(['--output', str(output), '--check']) == 0


def test_compiler_metadata_requires_pinned_package(monkeypatch):
  class Package:
    version = 'wrong version'
  monkeypatch.setattr(generate, 'distribution', lambda name: Package())
  with pytest.raises(ValueError, match='generation requires tinymesa'): generate.instruction_group_bytes()

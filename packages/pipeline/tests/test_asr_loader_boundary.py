"""Synthetic only: no external package imports, weights, model or network."""
from __future__ import annotations

import sys
import json
import traceback
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest

from isl_caption import asr_streaming as asr


@pytest.fixture
def fixture_dir(tmp_path: Path) -> Path:
    root = tmp_path / "synthetic-model"
    root.mkdir()
    (root / "config.json").write_text('{"lang_ids":[1],"suppress_ids":[],"suppress_ids_begin":[]}', encoding="utf-8")
    (root / "tokenizer.json").write_text('{"model":{"type":"BPE","vocab":{"a":1},"merges":[]}}', encoding="utf-8")
    # This deliberately is not a loadable model: the constructor is mocked.
    (root / "model.bin").write_bytes(b"synthetic-local-bytes")
    (root / "vocabulary.txt").write_text("fixture\n", encoding="utf-8")
    return root


@pytest.fixture
def backend(monkeypatch: pytest.MonkeyPatch, fixture_dir: Path):
    calls, downloads, handles = [], [], []
    controls = SimpleNamespace(fail=False, fail_transcribe=False, downloaded=fixture_dir, delete_on_constructor=False)
    fake_fw = ModuleType("faster_whisper")
    fake_utils = ModuleType("faster_whisper.utils")

    class MockModel:
        def __init__(self, model_size_or_path, *, device, compute_type, local_files_only, files):
            calls.append((model_size_or_path, device, compute_type, local_files_only, set(files)))
            assert model_size_or_path == "signsaath-local-whisper"
            assert local_files_only is True
            assert isinstance(files["config.json"], bytes)
            assert isinstance(files["tokenizer.json"], bytes) and files["tokenizer.json"]
            assert "model" in files["tokenizer.json"].decode()
            # Emulate documented upstream branch: nonempty explicit bytes mean
            # no relative identifier directory fallback for optional settings.
            assert isinstance(files["preprocessor_config.json"], bytes)
            assert isinstance(json.loads(files["preprocessor_config.json"]), dict)
            handle = files["model.bin"]
            handles.append(handle)
            assert not handle.closed
            assert handle.read() == b"synthetic-local-bytes"
            if controls.delete_on_constructor:
                (fixture_dir / "tokenizer.json").unlink()
                assert files["tokenizer.json"], "Already-pinned bytes must survive unlink"
            if controls.fail:
                raise RuntimeError("synthetic-private-path-marker")

        def transcribe(self, wav, **kwargs):
            assert wav.read(4) == b"RIFF"
            assert kwargs["vad_filter"] is False
            if controls.fail_transcribe:
                raise RuntimeError("synthetic-private-path-marker")
            return [SimpleNamespace(text="synthetic transcript")], SimpleNamespace(language="en")

    def mock_download(repository, *, local_files_only, use_auth_token):
        downloads.append((repository, local_files_only, use_auth_token))
        # Never download. Only supply synthetic local fixture directory.
        return str(controls.downloaded)

    fake_fw.WhisperModel = MockModel
    fake_utils.download_model = mock_download
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_fw)
    monkeypatch.setitem(sys.modules, "faster_whisper.utils", fake_utils)
    monkeypatch.setattr(asr, "_is_module_available", lambda _name: True)
    monkeypatch.delenv(asr.FASTER_WHISPER_ENV_VAR, raising=False)
    monkeypatch.delenv(asr.FASTER_WHISPER_AUTO_DOWNLOAD_ENV, raising=False)
    monkeypatch.delenv(asr.INDIC_CONFORMER_ENV_VAR, raising=False)
    return SimpleNamespace(calls=calls, downloads=downloads, handles=handles, controls=controls, module=fake_fw)


def test_local_loader_pins_assets_and_closes_weight_handle(fixture_dir, backend):
    backend.controls.delete_on_constructor = True
    engine = asr.FasterWhisperStreamAdapter(model_dir=str(fixture_dir), device="cpu")
    assert engine.is_available
    out = engine.transcribe_pcm(b"\x00\x00" * 32)
    assert out.text == "synthetic transcript" and out.backend == engine.name
    assert backend.calls == [("signsaath-local-whisper", "cpu", "int8", True,
                              {"config.json", "model.bin", "tokenizer.json", "vocabulary.txt", "preprocessor_config.json"})]
    assert backend.downloads == [] and backend.handles[0].closed
    assert engine.transcribe_pcm(b"\x00\x00").text == out.text
    assert len(backend.calls) == 1


def test_json_vocabulary_and_optional_local_preprocessor(fixture_dir, backend):
    (fixture_dir / "vocabulary.txt").unlink()
    (fixture_dir / "vocabulary.json").write_text('["test"]')
    (fixture_dir / "preprocessor_config.json").write_text('{"feature_size":80}')
    engine = asr.FasterWhisperStreamAdapter(model_dir=str(fixture_dir))
    assert engine.is_available
    engine._ensure_model()
    assert backend.calls[0][-1] == {"config.json", "tokenizer.json", "model.bin", "vocabulary.json", "preprocessor_config.json"}
    assert backend.handles[0].closed


@pytest.mark.parametrize("missing", ["config.json", "model.bin", "tokenizer.json", "vocabulary.txt"])
def test_missing_local_files_do_not_invoke_backend_or_fallback(fixture_dir, backend, monkeypatch, missing):
    (fixture_dir / missing).unlink()
    monkeypatch.setenv(asr.FASTER_WHISPER_AUTO_DOWNLOAD_ENV, "1")
    engine = asr.FasterWhisperStreamAdapter(model_dir=str(fixture_dir), model_size="small")
    assert not engine.is_available
    with pytest.raises(ImportError, match="trusted local CTranslate2"):
        engine._ensure_model()
    assert backend.calls == backend.downloads == []


@pytest.mark.parametrize("name,data", [
    ("config.json", b"not json"), ("config.json", b"{}"),
    ("config.json", b'{"fixture":true}'),
    ("config.json", b'{"lang_ids":[],"suppress_ids":[]}'),
    ("config.json", b'{"lang_ids":"bad","suppress_ids":[],"suppress_ids_begin":[]}'),
    ("config.json", b'{"lang_ids":[true],"suppress_ids":[],"suppress_ids_begin":[]}'),
    ("config.json", b'{"lang_ids":[-1],"suppress_ids":[],"suppress_ids_begin":[]}'), ("config.json", b'{"value":NaN}'),
    ("tokenizer.json", b""), ("tokenizer.json", b"not json"),
    ("tokenizer.json", b'{"version": 1}'),
    ("tokenizer.json", b'{"model":{}}'),
    ("tokenizer.json", b'{"model":{"type":"unknown","vocab":{"a":1}}}'),
    ("tokenizer.json", b'{"model":{"type":"BPE","vocab":{"a":1}}}'),
    ("tokenizer.json", b'{"model":{"type":"BPE","vocab":{},"merges":[]}}'),
    ("tokenizer.json", b'{"model":{"type":"BPE","vocab":{"a":true},"merges":[]}}'), ("tokenizer.json", b"\xff"),
    ("vocabulary.txt", b" \n"), ("vocabulary.txt", b"\xff"),
    ("preprocessor_config.json", b"not json"), ("preprocessor_config.json", b'{"feature_size":1e999}'),
    ("vocabulary.json", b"[]"),
])
def test_malformed_metadata_fails_before_constructor(fixture_dir, backend, name, data):
    (fixture_dir / name).write_bytes(data)
    with pytest.raises(ImportError, match="trusted local CTranslate2") as err:
        asr.FasterWhisperStreamAdapter(model_dir=str(fixture_dir))._ensure_model()
    assert str(fixture_dir) not in str(err.value)
    assert backend.calls == backend.downloads == []


def test_metadata_budget_and_nonregular_model_rejected(fixture_dir, backend, monkeypatch):
    monkeypatch.setattr(asr, "_FW_METADATA_CAP", 100)
    (fixture_dir / "tokenizer.json").write_bytes(b"x" * 101)
    with pytest.raises(ImportError):
        asr.FasterWhisperStreamAdapter(model_dir=str(fixture_dir))._ensure_model()
    assert not backend.calls
    (fixture_dir / "model.bin").unlink()
    (fixture_dir / "model.bin").mkdir()
    engine = asr.FasterWhisperStreamAdapter(model_dir=str(fixture_dir))
    assert not engine.is_available
    with pytest.raises(ImportError):
        engine._ensure_model()
    assert not backend.calls and not backend.downloads


def test_error_path_not_exposed_and_handles_closed(fixture_dir, backend):
    backend.controls.fail = True
    with pytest.raises(ImportError) as err:
        asr.FasterWhisperStreamAdapter(model_dir=str(fixture_dir))._ensure_model()
    assert backend.handles[0].closed
    assert "synthetic-private-path-marker" not in "".join(traceback.format_exception(err.value))
    assert str(fixture_dir) not in str(err.value)
    backend.controls.fail = False
    backend.controls.fail_transcribe = True
    with pytest.raises(RuntimeError, match="local transcription failed") as transcribe_error:
        asr.FasterWhisperStreamAdapter(model_dir=str(fixture_dir)).transcribe_pcm(b"\x00\x00")
    assert "synthetic-private-path-marker" not in "".join(traceback.format_exception(transcribe_error.value))


@pytest.mark.parametrize("alias", ["small", "large-v3-turbo"])
def test_explicit_public_alias_download_mock_local_files_only_after(fixture_dir, backend, monkeypatch, alias):
    engine = asr.FasterWhisperStreamAdapter(model_size=alias)
    assert not engine.is_available
    with pytest.raises(ImportError):
        engine._ensure_model()
    assert backend.downloads == backend.calls == []
    monkeypatch.setenv(asr.FASTER_WHISPER_AUTO_DOWNLOAD_ENV, "1")
    assert engine.is_available
    engine._ensure_model()
    assert backend.downloads == [(asr._FW_PUBLIC_REPOS[alias], False, False)]
    assert backend.calls[0][3] is True and backend.handles[0].closed


@pytest.mark.parametrize("alias", ["external/private-model", "https://invalid.invalid/model", "../synthetic-path", "nonexistent-alias"])
def test_arbitrary_alias_rejected_even_when_download_opted_in(backend, monkeypatch, alias):
    monkeypatch.setenv(asr.FASTER_WHISPER_AUTO_DOWNLOAD_ENV, "1")
    engine = asr.FasterWhisperStreamAdapter(model_size=alias)
    assert not engine.is_available
    with pytest.raises(ImportError):
        engine._ensure_model()
    assert backend.downloads == backend.calls == []


def test_bad_configured_path_is_not_auto_download_trigger(tmp_path, backend, monkeypatch):
    monkeypatch.setenv(asr.FASTER_WHISPER_AUTO_DOWNLOAD_ENV, "1")
    monkeypatch.setenv(asr.FASTER_WHISPER_ENV_VAR, str(tmp_path / "synthetic-absent"))
    engine = asr.FasterWhisperStreamAdapter()
    assert not engine.is_available
    with pytest.raises(ImportError):
        engine._ensure_model()
    assert backend.calls == backend.downloads == []


def test_downloaded_incomplete_fixture_never_constructor(fixture_dir, backend, monkeypatch):
    monkeypatch.setenv(asr.FASTER_WHISPER_AUTO_DOWNLOAD_ENV, "1")
    (fixture_dir / "tokenizer.json").unlink()
    with pytest.raises(ImportError):
        asr.FasterWhisperStreamAdapter(model_size="small")._ensure_model()
    assert backend.downloads == [("Systran/faster-whisper-small", False, False)]
    assert backend.calls == []


def test_older_constructor_without_files_refused(fixture_dir, backend, monkeypatch):
    def unsupported(model_path, **kwargs):
        raise AssertionError("must never call incompatible loader")
    monkeypatch.setattr(backend.module, "WhisperModel", unsupported)
    with pytest.raises(ImportError):
        asr.FasterWhisperStreamAdapter(model_dir=str(fixture_dir))._ensure_model()
    assert backend.calls == backend.downloads == []


def test_indic_model_custom_auto_map_never_imported_or_executed(tmp_path, backend, monkeypatch):
    root = tmp_path / "synthetic-indic"
    root.mkdir()
    (root / "config.json").write_text('{"auto_map":{"AutoModel":"synthetic_custom.Model"}}')
    (root / "synthetic_custom.py").write_text('raise AssertionError("must never execute")')
    # Poisoned optional imports: if imported or attributes dereferenced, fail loudly.
    class DeniedModule(ModuleType):
        def __getattr__(self, name):
            raise AssertionError("unexpected custom backend import")
    monkeypatch.setitem(sys.modules, "transformers", DeniedModule("transformers"))
    monkeypatch.setitem(sys.modules, "torch", DeniedModule("torch"))
    engine = asr.IndicConformerStreamAdapter(model_dir=str(root))
    assert not engine.is_available
    with pytest.raises(ImportError, match="reviewed local integration") as err:
        engine.transcribe_pcm(b"\x00\x00")
    assert str(root) not in str(err.value)
    assert backend.downloads == backend.calls == []


def test_absent_optional_preprocessor_does_not_read_relative_identifier(fixture_dir, backend, monkeypatch, tmp_path):
    # A separate synthetic cwd directory has the exact fixed constructor
    # identifier. The upstream fallback is prevented by explicit default bytes.
    unrelated = tmp_path / "signsaath-local-whisper"
    unrelated.mkdir()
    (unrelated / "preprocessor_config.json").write_text('{"feature_size":999}')
    monkeypatch.chdir(tmp_path)
    actual = backend.module.WhisperModel
    observed = []
    def inspect_default(model_size_or_path, *, device, compute_type, local_files_only, files):
        observed.append(files["preprocessor_config.json"])
        return actual(model_size_or_path, device=device, compute_type=compute_type,
                      local_files_only=local_files_only, files=files)
    monkeypatch.setattr(backend.module, "WhisperModel", inspect_default)
    asr.FasterWhisperStreamAdapter(model_dir=str(fixture_dir))._ensure_model()
    assert observed == [b"{}"]
    # Explicit existing defaults are also valid, and their bytes are retained.
    (fixture_dir / "preprocessor_config.json").write_bytes(b"{ }")
    asr.FasterWhisperStreamAdapter(model_dir=str(fixture_dir))._ensure_model()
    assert observed == [b"{}", b"{ }"]
    assert backend.downloads == []

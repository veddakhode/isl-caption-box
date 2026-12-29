"""Capabilities do not publish private local or configured model strings."""
from __future__ import annotations

import json

import pytest

from isl_caption import asr_streaming as asr


@pytest.fixture
def synthetic_asr(monkeypatch):
    monkeypatch.setattr(asr, "_is_module_available", lambda _: True)
    for key in (asr.FASTER_WHISPER_ENV_VAR, asr.INDIC_CONFORMER_ENV_VAR,
                asr.FASTER_WHISPER_AUTO_DOWNLOAD_ENV):
        monkeypatch.delenv(key, raising=False)


@pytest.mark.parametrize("configured", [True, False])
def test_capability_indicates_actual_directory_but_never_discloses_path(monkeypatch, tmp_path, synthetic_asr, configured):
    fw = tmp_path / "synthetic-private-whisper-location"
    ic = tmp_path / "synthetic-private-indic-location"
    if configured:
        fw.mkdir(); ic.mkdir()
    monkeypatch.setenv(asr.FASTER_WHISPER_ENV_VAR, str(fw))
    monkeypatch.setenv(asr.INDIC_CONFORMER_ENV_VAR, str(ic))
    result = asr.get_asr_capabilities()
    for name in ("faster_whisper", "indic_conformer"):
        assert result[name]["model_dir"] is None
        assert result[name]["model_configured"] is configured
        assert result[name]["available"] is False
    assert result["asr_available"] is False
    encoded = json.dumps(result)
    assert str(fw) not in encoded and str(ic) not in encoded
    assert fw.name not in encoded and ic.name not in encoded
    # Internal constructors still see the configured path; never load a model.
    assert asr.FasterWhisperStreamAdapter().model_dir == str(fw)
    assert asr.IndicConformerStreamAdapter().model_dir == str(ic)


def test_untrusted_configured_values_and_opt_in_are_not_echoed(monkeypatch, synthetic_asr):
    fw = "synthetic-account/private-fw-model"
    ic = "synthetic-account/private-ic-model"
    monkeypatch.setenv(asr.FASTER_WHISPER_ENV_VAR, fw)
    monkeypatch.setenv(asr.INDIC_CONFORMER_ENV_VAR, ic)
    monkeypatch.setenv(asr.FASTER_WHISPER_AUTO_DOWNLOAD_ENV, "1")
    result = asr.get_asr_capabilities()
    assert result["faster_whisper"]["available"] is False  # invalid configured path must not auto-download
    assert result["faster_whisper"]["model_configured"] is False
    assert result["indic_conformer"]["available"] is False
    assert result["indic_conformer"]["model_configured"] is False
    assert result["asr_available"] is False
    for key in ("faster_whisper", "indic_conformer"):
        assert result[key]["model_dir"] is None
    encoded = json.dumps(result)
    assert fw not in encoded and ic not in encoded


def test_missing_package_does_not_disclose_valid_directory(monkeypatch, tmp_path, synthetic_asr):
    monkeypatch.setattr(asr, "_is_module_available", lambda _: False)
    for key in (asr.FASTER_WHISPER_ENV_VAR, asr.INDIC_CONFORMER_ENV_VAR):
        monkeypatch.setenv(key, str(tmp_path))
    result = asr.get_asr_capabilities()
    assert not result["asr_available"]
    for key in ("faster_whisper", "indic_conformer"):
        assert result[key]["model_dir"] is None and result[key]["model_configured"] is True
        assert result[key]["available"] is False and result[key]["install_hint"]
    assert str(tmp_path) not in json.dumps(result)


def test_actual_http_capability_response_does_not_expose_paths(monkeypatch, tmp_path, synthetic_asr):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from isl_caption.api import create_app
    fw = tmp_path / "private-asr-valid-fw"; fw.mkdir()
    # Synthetic assets only, capability probe never invokes model loader.
    (fw / "model.bin").write_bytes(b"fixture")
    (fw / "config.json").write_text('{"lang_ids":[],"suppress_ids":[],"suppress_ids_begin":[]}')
    (fw / "tokenizer.json").write_text('{"model":{"type":"BPE","vocab":{"fixture":1},"merges":[]}}')
    (fw / "vocabulary.txt").write_text("fixture\n")
    ic = tmp_path / "private-asr-invalid-ic"
    monkeypatch.setenv(asr.FASTER_WHISPER_ENV_VAR, str(fw))
    monkeypatch.setenv(asr.INDIC_CONFORMER_ENV_VAR, str(ic))
    with TestClient(create_app()) as client:
        response = client.get("/api/streaming/capabilities")
        before = response.json()
        assert response.status_code == 200 and before["faster_whisper"]["available"]
        assert not before["indic_conformer"]["available"]
        assert before["faster_whisper"]["model_dir"] is before["indic_conformer"]["model_dir"] is None
        assert before["stream_plan"]["captured_only"] and before["l4_budget_p95_ms"] == 3500.0
        assert fw.name not in response.text and ic.name not in response.text
        # A subsequent request reflects configured-directory state, never enabling unreviewed custom code.
        ic.mkdir()
        after = client.get("/api/streaming/capabilities")
        assert not after.json()["indic_conformer"]["available"] and after.json()["indic_conformer"]["model_dir"] is None
        assert after.json()["indic_conformer"]["model_configured"]
        assert fw.name not in after.text and ic.name not in after.text


def test_public_opt_in_only_without_explicit_directory(monkeypatch, synthetic_asr):
    monkeypatch.setenv(asr.FASTER_WHISPER_AUTO_DOWNLOAD_ENV, "1")
    result = asr.get_asr_capabilities()
    assert result["faster_whisper"]["available"] and result["asr_available"]
    assert not result["faster_whisper"]["model_configured"]
    assert result["faster_whisper"]["model_dir"] is None
    assert "not verified" in result["faster_whisper"]["install_hint"]


def test_capability_metadata_validation_and_cache_invalidation(monkeypatch, tmp_path, synthetic_asr):
    fw = tmp_path / "synthetic-private-model"
    fw.mkdir()
    (fw / "model.bin").write_bytes(b"fixture")
    (fw / "config.json").write_text('{"lang_ids":[],"suppress_ids":[],"suppress_ids_begin":[]}')
    (fw / "tokenizer.json").write_text('{"model":{"type":"BPE","vocab":{"fixture":1},"merges":[]}}')
    (fw / "vocabulary.txt").write_text("fixture\n")
    monkeypatch.setenv(asr.FASTER_WHISPER_ENV_VAR, str(fw))
    asr._fw_metadata_ready.cache_clear()
    before = asr.get_asr_capabilities()
    assert before["faster_whisper"]["available"]
    hits = asr._fw_metadata_ready.cache_info().hits
    assert asr.get_asr_capabilities()["faster_whisper"]["available"]
    assert asr._fw_metadata_ready.cache_info().hits > hits
    (fw / "tokenizer.json").write_text("malformed synthetic metadata")
    after = asr.get_asr_capabilities()
    assert after["faster_whisper"]["model_configured"]
    assert not after["faster_whisper"]["available"] and not after["asr_available"]
    assert after["faster_whisper"]["model_dir"] is None
    assert str(fw) not in json.dumps(after)
    (fw / "tokenizer.json").write_text('{"model":{"type":"BPE","vocab":{"fixture-restored":1},"merges":[]}}')
    assert asr.get_asr_capabilities()["faster_whisper"]["available"]
    asr._fw_metadata_ready.cache_clear()

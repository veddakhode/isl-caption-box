"""Regression: no operator paths or raw parser/model errors in public warnings."""
from __future__ import annotations

import json
import logging
import sys
from types import ModuleType, SimpleNamespace

import pytest

from isl_caption.lexicon import Lexicon, NEUTRAL_IDLE_POSE
from isl_caption.pose_io import build_plan
from isl_caption.translate import _try_indictrans2

MARKER = "SYNTHETIC_PRIVATE_MARKER"


def _assert_safe(warnings, *forbidden):
    assert warnings
    for warning in warnings:
        assert isinstance(warning, str) and len(warning) < 1024
        assert MARKER not in warning
        for value in forbidden:
            assert str(value) not in warning


def _fixture_manifest(tmp_path):
    root = tmp_path / MARKER
    root.mkdir()
    broken = root / "unhydrated-alternate.pose"
    # Git LFS pointer-like fixture; no download and no actual signer data.
    broken.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:" + "a"*64 + "\nsize 1234\n")
    wrong = root / "unsupported.txt"
    wrong.write_text(MARKER)
    good = root / "valid.json"
    good.write_text(json.dumps({"keyframes": [
        {"t": 0, "pose": NEUTRAL_IDLE_POSE.to_dict()},
        {"t": 1, "pose": NEUTRAL_IDLE_POSE.to_dict()},
    ]}))
    manifest = root / "manifest.json"
    manifest.write_text(json.dumps({"entries": [
        {"gloss": "HELLO", "license": "CC BY 4.0", "source_dataset": "include", "pose_path": good.name},
        {"gloss": "HELLO", "license": "CC BY 4.0", "source_dataset": "include", "pose_path": broken.name},
        {"gloss": "SECOND", "license": "CC BY 4.0", "pose_path": f"{MARKER}.json"},
        {"gloss": "QUANTUM", "license": "CC BY 4.0", "pose_path": wrong.name},
        {"gloss": "INVALID", "license": "CC BY 4.0", "keyframes": [{"t": MARKER}]},
    ]}))
    return manifest, good, broken


def test_manifest_and_lazy_capture_warnings_are_bounded_and_use_opaque_ids(tmp_path, monkeypatch, caplog):
    manifest, good, broken = _fixture_manifest(tmp_path)
    from isl_caption import pose_io
    real_loader = pose_io.load_pose_file

    def mock_loader(path):
        if path == broken:
            raise RuntimeError(f"parser failed at {path}; token={MARKER}")
        return real_loader(path)

    monkeypatch.setattr(pose_io, "load_pose_file", mock_loader)
    with caplog.at_level(logging.DEBUG, logger="isl_caption.lexicon"):
        lexicon = Lexicon(manifest_path=manifest)
        plan = build_plan("Hello.", lexicon=lexicon, prefer_neural=False)
    assert plan.cues[0].gloss_tokens[0].pose_source == "lexicon"
    assert lexicon.get_entry("HELLO").pose_path == str(good)  # local operator metadata unchanged
    assert lexicon.summary()["manifest_path"] == str(manifest)
    _assert_safe(plan.warnings, tmp_path, broken.name, good.name)
    assert any("[parse_failed capture-0002]" in w and "Failed to load pose" in w for w in plan.warnings)
    assert any("[file_missing capture-0003]" in w for w in plan.warnings)
    assert any("[extension_unsupported capture-0004]" in w for w in plan.warnings)
    assert any("[inline_invalid capture-0005]" in w for w in plan.warnings)
    assert "capture-0002" in caplog.text and "RuntimeError" in caplog.text
    assert MARKER not in caplog.text and str(tmp_path) not in caplog.text
    missing = Lexicon(manifest_path=tmp_path / MARKER / "missing-manifest.json")
    _assert_safe(missing.warnings, tmp_path)
    assert "[manifest_missing]" in missing.warnings[0]


def test_lexicon_parser_import_error_and_consent_reason_are_safe(tmp_path, monkeypatch):
    manifest, _good, broken = _fixture_manifest(tmp_path)
    from isl_caption import pose_io
    real_loader = pose_io.load_pose_file
    def mock_loader(path):
        if path == broken:
            raise ImportError(MARKER)
        return real_loader(path)
    monkeypatch.setattr(pose_io, "load_pose_file", mock_loader)
    lexicon = Lexicon(manifest_path=manifest)
    assert lexicon.resolve_pose_source("HELLO") == "lexicon"
    assert any("[import_unavailable capture-0002]" in w and "pose-format" in w for w in lexicon.warnings)
    _assert_safe(lexicon.warnings, tmp_path)
    monkeypatch.setattr(lexicon._consent_gate, "denial", lambda *a, **kw: f"unsafe detail {MARKER}")
    assert lexicon.resolve_pose_source("HELLO") == "procedural_baseline"
    assert any("consent not verified" in w for w in lexicon.warnings)
    _assert_safe(lexicon.warnings, tmp_path)


def test_actual_pointer_parser_warning_rest_ws_and_cached_preview_are_safe(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from isl_caption.api import create_app
    manifest, good, broken = _fixture_manifest(tmp_path)
    with TestClient(create_app(lexicon_manifest=manifest)) as client:
        for endpoint in ("/api/plan", "/api/translate"):
            response = client.post(endpoint, json={"text": "Hello.", "prefer_neural": False})
            assert response.status_code == 200
            result = response.json()
            assert result["cues"][0]["gloss_tokens"][0]["pose_source"] == "lexicon"
            _assert_safe(result["warnings"], tmp_path, broken.name, good.name)
            assert any("capture-0002" in w and ("parse_failed" in w or "import_unavailable" in w)
                       for w in result["warnings"])
        token = client.post("/api/stream-session").json()["session_id"]
        base = {"session_id": token, "text": "Hello.", "prefer_neural": False, "chunk_kind": "final"}
        result = client.post("/api/stream-chunk", json=base).json()
        _assert_safe(result["emitted"][0]["warnings"], tmp_path, broken.name, good.name)
        with client.websocket_connect("/api/ws/stream") as ws:
            ws.send_json(base)
            result = ws.receive_json()
        clause = result["emitted"][0]
        assert clause["cue_index"] == 2 and clause["gloss_tokens"][0]["pose_source"] == "lexicon"
        _assert_safe(clause["warnings"], tmp_path, broken.name, good.name)
        preview = client.post("/api/stream-plan", json={
            "session_id": token, "stream_generation": result["stream_generation"], "cue_index": 2, "fps": 15,
        })
        assert preview.status_code == 200
        captured = preview.json()
        assert captured["render_status"] == "captured_preview"
        assert captured["plan"]["frames"]
        _assert_safe(captured["warnings"], tmp_path, broken.name, good.name)
        _assert_safe(captured["plan"]["warnings"], tmp_path, broken.name, good.name)
        # Filesystem paths are operator-only even in adjacent API metadata.
        metadata = client.get("/api/lexicon/HELLO").json()
        assert metadata["pose_path"] is None and metadata["capture_id"] == "capture-0001"
        assert metadata["license"] == "CC BY 4.0" and metadata["attribution"]
        summary = client.get("/api/lexicon").json()
        assert summary["manifest_path"] is None and summary["manifest_configured"]
        assert all(item["pose_path"] is None for item in summary["entries"])
        _assert_safe(summary["warnings"], tmp_path, broken.name, good.name)


@pytest.mark.parametrize("backend", ["ct2", "transformers"])
def test_neural_backend_exception_does_not_disclose_path_or_token(tmp_path, monkeypatch, caplog, backend):
    def fail(*args, **kwargs):
        raise RuntimeError(f"{tmp_path}/{MARKER} with synthetic secret={MARKER}")
    toolkit = ModuleType("IndicTransToolkit")
    toolkit.IndicProcessor = object
    transformers = ModuleType("transformers")
    transformers.AutoTokenizer = SimpleNamespace(from_pretrained=fail)
    transformers.AutoModelForSeq2SeqLM = SimpleNamespace(from_pretrained=fail)
    monkeypatch.setitem(sys.modules, "IndicTransToolkit", toolkit)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "ctranslate2", ModuleType("ctranslate2"))
    monkeypatch.setitem(sys.modules, "torch", ModuleType("torch"))
    monkeypatch.setenv("HF_TOKEN", MARKER)
    monkeypatch.delenv("INDICTRANS2_AUTO_DOWNLOAD", raising=False)
    if backend == "ct2":
        monkeypatch.setenv("INDICTRANS2_CT2_DIR", str(tmp_path))
    else:
        monkeypatch.delenv("INDICTRANS2_CT2_DIR", raising=False)
        monkeypatch.setenv("INDICTRANS2_MODEL_DIR", str(tmp_path))
    with caplog.at_level(logging.DEBUG, logger="isl_caption.translate"):
        result, warning = _try_indictrans2(["नमस्ते"], "hin_Deva")
    assert result is None and warning
    assert f"[mt_{backend}_failed]" in warning and "falling back" in warning
    _assert_safe([warning], tmp_path)
    assert "RuntimeError" in caplog.text and MARKER not in caplog.text


def test_arbitrary_parser_value_errors_not_echoed_on_rest_or_ws(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from isl_caption import api, streaming
    def fail(*args, **kwargs):
        raise ValueError(f"Bad parser input {tmp_path}/{MARKER}")
    with TestClient(api.create_app()) as client:
        monkeypatch.setattr(api, "build_plan", fail)
        monkeypatch.setattr(api, "translate_texts", fail)
        monkeypatch.setattr(streaming, "translate_texts", fail)
        for endpoint in ("/api/plan", "/api/translate"):
            response = client.post(endpoint, json={"text": "Hello.", "prefer_neural": False})
            assert response.status_code == 400
            _assert_safe([response.json()["detail"]], tmp_path)
        token = client.post("/api/stream-session").json()["session_id"]
        response = client.post("/api/stream-chunk", json={
            "session_id": token, "text": "Hello.", "prefer_neural": False})
        assert response.status_code == 400
        _assert_safe([response.json()["detail"]], tmp_path)
        with client.websocket_connect("/api/ws/stream") as ws:
            ws.send_json({"text": "Hello.", "prefer_neural": False})
            result = ws.receive_json()
        assert result["error_code"] == "invalid_request"
        _assert_safe([result["error"]], tmp_path)

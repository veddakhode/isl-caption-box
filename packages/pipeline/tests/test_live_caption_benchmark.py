"""Text transport rejects dropped inputs; metric helpers stay honest without a model."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


def _benchmark():
    path = Path(__file__).resolve().parents[3] / "scripts" / "benchmark_live_caption.py"
    spec = importlib.util.spec_from_file_location("benchmark_live_caption", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_reference_wer_and_percentiles():
    b = _benchmark()
    assert b.edits("Hello, world!", "HELLO WORLD") == (0, 2)
    assert b.edits("a b c", "a d") == (2, 3)
    assert b.edits("a b", "a b c d") == (2, 2)
    assert b.edits("a b", "") == (2, 2)
    assert b.timing([]) == {"sample_count": 0, "p50_ms": None, "p95_ms": None}
    assert b.timing(list(range(1, 21))) == {"sample_count": 20, "p50_ms": 10, "p95_ms": 19}


def test_missing_local_model_is_blocked_even_with_auto_download_opt_in(monkeypatch, tmp_path):
    b = _benchmark()
    from isl_caption.asr_streaming import FasterWhisperStreamAdapter
    monkeypatch.setenv("FASTER_WHISPER_AUTO_DOWNLOAD", "1")
    def forbidden(*args, **kwargs):
        raise AssertionError("Missing explicit directory must never call the model loader")
    monkeypatch.setattr(FasterWhisperStreamAdapter, "_ensure_model", forbidden)
    out, code = b.local_asr(tmp_path / "absent", device="cpu", compute_type="int8")
    assert code == 2 and out["status"] == "blocked" and out["wer"] is None
    assert out["model_download_allowed"] is False


def test_http_unknown_fields_rejected_without_echo_or_buffer_mutation():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from isl_caption.api import create_app
    with TestClient(create_app()) as c:
        token = c.post("/api/stream-session").json()["session_id"]
        base = {"session_id": token, "source_lang": "en", "prefer_neural": False,
                "timestamp_sec": 0, "wpm": 130, "max_buffer_sec": 2, "max_words": 16,
                "chunk_kind": "rolling", "allow_non_commercial": False}
        assert c.post("/api/stream-chunk", json={**base, "text": "keep this"}).json()["pending_text"] == "keep this"
        for field in ("audio", "pcm16", "txt"):
            r = c.post("/api/stream-chunk", json={**base, field: "synthetic-private-marker", "reset": True})
            assert r.status_code == 422
            assert r.headers["cache-control"] == "no-store"
            assert "synthetic-private-marker" not in r.text and token not in r.text
        tick = c.post("/api/stream-chunk", json={**base, "text": ""})
        assert tick.status_code == 200 and tick.json()["pending_text"] == "keep this"
        flushed = c.post("/api/stream-chunk", json={**base, "text": "", "flush": True})
        assert flushed.status_code == 200 and flushed.json()["emitted"][0]["source_text"] == "keep this"
        reset = c.post("/api/stream-chunk", json={**base, "text": "", "reset": True})
        assert reset.status_code == 200 and reset.json()["stream_generation"] == 1
        final = c.post("/api/stream-chunk", json={**base, "text": "All clear.", "chunk_kind": "final", "chunk_id": "new"})
        assert final.status_code == 200 and final.json()["emitted"][0]["source_text"] == "All clear."


def test_ws_unknown_fields_rejected_before_session_creation_and_recovers(monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from isl_caption.api import create_app
    from isl_caption.service_sessions import IssuedStreamSessions
    original = IssuedStreamSessions.create
    allocations = []
    def track(self, *args, **kwargs):
        allocations.append(True)
        return original(self, *args, **kwargs)
    monkeypatch.setattr(IssuedStreamSessions, "create", track)
    with TestClient(create_app()) as c:
        with c.websocket_connect("/api/ws/stream") as ws:
            ws.send_json({"audio": "synthetic-private-marker"})
            response = ws.receive_json()
            assert response["error_code"] == "invalid_request"
            assert "synthetic-private-marker" not in json.dumps(response)
            assert "session_id" not in response and allocations == []
            ws.send_json({"text": "keep this", "source_lang": "en", "prefer_neural": False,
                          "timestamp_sec": 0, "chunk_kind": "rolling"})
            good = ws.receive_json()
            assert good["pending_text"] == "keep this" and allocations == [True]
            ws.send_json({"audio": "synthetic-private-marker", "reset": True})
            response = ws.receive_json()
            assert response["error_code"] == "invalid_request" and allocations == [True]
            ws.send_json({"text": "", "source_lang": "en", "prefer_neural": False,
                          "timestamp_sec": 0, "flush": True})
            flushed = ws.receive_json()
            assert flushed["emitted"][0]["source_text"] == "keep this"
            ws.send_json({"text": "", "reset": True, "prefer_neural": False})
            assert ws.receive_json()["stream_generation"] == 1
            ws.send_json({"text": "All clear.", "source_lang": "en", "prefer_neural": False,
                          "chunk_kind": "final", "chunk_id": "new"})
            assert ws.receive_json()["emitted"][0]["source_text"] == "All clear."

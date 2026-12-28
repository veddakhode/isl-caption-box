"""Local service isolation, request bounds and generated-pose provenance."""
from __future__ import annotations

import json
import time
from pathlib import Path

import pytest

from isl_caption.service_limits import MAX_BODY_BYTES, MAX_STREAM_CHARS, MAX_WS_MESSAGE_BYTES
from isl_caption.service_sessions import IssuedStreamSessions, SessionError


def test_registry_bounded_nonoverlapping_lease_and_expiry(monkeypatch):
    clock = [10.0]
    monkeypatch.setattr("isl_caption.service_sessions.time.monotonic", lambda: clock[0])
    registry = IssuedStreamSessions(max_sessions=1, ttl_sec=5)
    token = registry.create(origin="http://localhost:5173")
    assert len(token) == 43
    with registry.lease(token, origin="http://localhost:5173"):
        with pytest.raises(SessionError, match="processing another"):
            with registry.lease(token, origin="http://localhost:5173"):
                pass
        with pytest.raises(SessionError, match="capacity"):
            registry.create()
    with pytest.raises(SessionError, match="different browser origin"):
        with registry.lease(token, origin="http://localhost:8000"):
            pass
    clock[0] = 16.0
    with pytest.raises(SessionError, match="expired"):
        with registry.lease(token, origin="http://localhost:5173"):
            pass
    assert registry.create() != token


def client():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from isl_caption.api import create_app
    return TestClient(create_app())


def test_websocket_default_isolation_and_valid_reconnect():
    c = client()
    with c.websocket_connect("/api/ws/stream") as a:
        a.send_json({"text": "synthetic session A", "prefer_neural": False, "timestamp_sec": 0})
        ar = a.receive_json()
        token = ar["session_id"]
        assert ar["pending_text"] == "synthetic session A"
        with c.websocket_connect("/api/ws/stream") as b:
            b.send_json({"text": "", "flush": True, "prefer_neural": False, "timestamp_sec": 0})
            br = b.receive_json()
            assert br["session_id"] != token
            assert br["emitted"] == []
            b.send_json({"session_id": token, "text": "", "flush": True, "prefer_neural": False})
            assert b.receive_json()["error_code"] == "session_switch"
    # After A disconnects, the explicitly issued token can resume over HTTP.
    resumed = c.post("/api/stream-chunk", json={"session_id": token, "text": "", "flush": True,
                                               "prefer_neural": False, "timestamp_sec": 0})
    assert resumed.status_code == 200
    assert resumed.json()["emitted"][0]["source_text"] == "synthetic session A"


def test_arbitrary_tokens_and_wrong_origins_refused():
    c = client()
    assert c.post("/api/stream-chunk", json={"session_id": "guessed", "text": "Hello"}).status_code == 404
    with c.websocket_connect("/api/ws/stream") as w:
        w.send_json({"session_id": "guessed", "text": "Hello"})
        assert w.receive_json()["error_code"] == "session_expired"
    first = c.post("/api/stream-session", headers={"origin": "http://localhost:5173"})
    assert first.status_code == 201
    assert first.headers["cache-control"] == "no-store"
    token = first.json()["session_id"]
    assert c.post("/api/stream-chunk", headers={"origin": "http://localhost:8000"},
                  json={"session_id": token, "text": "Hello"}).status_code == 403
    assert c.post("/api/stream-chunk", headers={"origin": "http://localhost:5173"},
                  json={"session_id": token, "text": "Hello"}).status_code == 200


def test_untrusted_host_origin_and_large_requests():
    c = client()
    assert c.get("/api/health", headers={"host": "untrusted.example"}).status_code == 400
    assert c.post("/api/plan", headers={"origin": "https://untrusted.example"},
                  json={"text": "Hello"}).status_code == 403
    from starlette.websockets import WebSocketDisconnect
    with pytest.raises(WebSocketDisconnect):
        with c.websocket_connect("/api/ws/stream", headers={"origin": "https://untrusted.example"}):
            pass
    large = c.post("/api/plan", content=b"x" * (MAX_BODY_BYTES + 1))
    assert large.status_code == 413
    assert c.post("/api/plan", content=iter([b"x" * 128_000, b"y" * 129_000])).status_code == 413
    overlong = c.post("/api/plan", json={"text": "synthetic-marker" * 2000})
    assert overlong.status_code == 422
    assert "synthetic-marker" not in overlong.text
    long_cue = "1\n00:00:00,000 --> 00:10:00,000\nHello\n"
    for endpoint in ("/api/plan", "/api/translate"):
        result = c.post(endpoint, json={"text": long_cue, "format": "srt", "prefer_neural": False})
        assert result.status_code == 413
    long_frames = "1\n00:00:00,000 --> 00:02:00,000\nHello\n"
    assert c.post("/api/plan", json={"text": long_frames, "fps": 120, "prefer_neural": False}).status_code == 413
    token = c.post("/api/stream-session").json()["session_id"]
    assert c.post("/api/stream-chunk", json={"session_id": token, "text": "x" * (MAX_STREAM_CHARS + 1)}).status_code == 422
    with pytest.raises(WebSocketDisconnect) as exc:
        with c.websocket_connect("/api/ws/stream") as w:
            w.send_text("x" * (MAX_WS_MESSAGE_BYTES + 1))
            w.receive_json()
    assert exc.value.code == 1009


def test_actual_websocket_processing_time_excludes_idle_and_types_are_strict():
    c = client()
    with c.websocket_connect("/api/ws/stream") as w:
        time.sleep(0.8)
        w.send_json({"text": "", "prefer_neural": False})
        reply = w.receive_json()
        assert reply["processing_ms"] < 700
        w.send_json({"text": "Hello", "flush": "false"})
        assert w.receive_json()["error_code"] == "invalid_request"


def test_neural_origin_is_backward_readable_and_never_lexicon():
    from isl_caption.schema import CaptionPlan, GlossToken
    tok = GlossToken("HELLO", "sign", "hello", 0, 1, "procedural_baseline", "neutral",
                     pose_origin="neural_generated")
    assert GlossToken.from_dict(tok.to_dict()).pose_origin == "neural_generated"
    assert tok.to_dict()["pose_source"] == "procedural_baseline"
    with pytest.raises(ValueError, match="must not be labeled"):
        GlossToken("HELLO", "sign", "hello", 0, 1, "lexicon", "neutral", "neural_generated").validate()
    # Simulate a known earlier neural exporter with v1.0 legacy lexicon enum.
    legacy = {
        "version": "1.0.0", "source_language": "eng_Latn", "source_language_label": "English",
        "translation_backend": "passthrough_demo", "fps": 30, "duration_sec": 1,
        "cues": [{"id": "cue-1", "index": 1, "start_sec": 0, "end_sec": 1,
                  "source_text": "Hello", "english_text": "Hello", "gloss_tokens": [
                      {"gloss": "HELLO", "token_type": "sign", "source_word": "hello",
                       "start_sec": 0, "end_sec": 1, "pose_source": "lexicon", "nmm": "neutral"}],
                  "nmm_markers": ["neutral"]}], "frames": [],
        "warnings": ["Frames exported from decoded L3 neural pose sequence (legacy)."],
    }
    result = CaptionPlan.from_dict(legacy).cues[0].gloss_tokens[0]
    assert result.pose_origin == "neural_generated"
    assert result.pose_source == "procedural_baseline"
    assert legacy["cues"][0]["gloss_tokens"][0]["pose_source"] == "lexicon"

def test_runtime_consent_revoke_and_missing_ledger(tmp_path, monkeypatch):
    from isl_caption.lexicon import Lexicon, NEUTRAL_IDLE_POSE
    from isl_caption.qa_governance import ConsentLedger, ConsentRecord

    ledger_path = tmp_path / "ledger.json"
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"entries": [
        {"gloss": "SYNTHETIC_SIGN", "license": "CC BY 4.0", "source_dataset": "custom-studio",
         "signer_id": "fixture-signer", "consent_version": "v1",
         "keyframes": [{"t": 0, "pose": NEUTRAL_IDLE_POSE.to_dict()}]},
        {"gloss": "LEGACY_SIGN", "license": "CC BY 4.0", "source_dataset": "include",
         "keyframes": [{"t": 0, "pose": NEUTRAL_IDLE_POSE.to_dict()}]},
    ]}), encoding="utf-8")
    monkeypatch.delenv("ISL_CONSENT_LEDGER", raising=False)
    monkeypatch.delenv("ISL_REQUIRE_CONSENT_LEDGER", raising=False)
    preview = Lexicon(manifest_path=manifest)
    assert preview.resolve_pose_source("SYNTHETIC_SIGN") == "fingerspell_placeholder"
    assert preview.resolve_pose_source("LEGACY_SIGN") == "lexicon"

    monkeypatch.setenv("ISL_REQUIRE_CONSENT_LEDGER", "1")
    strict_missing = Lexicon(manifest_path=manifest)
    assert strict_missing.resolve_pose_source("LEGACY_SIGN") == "fingerspell_placeholder"
    # Synthetic fixture only; this is not real human signer consent.
    ledger = ConsentLedger([ConsentRecord("fixture-signer", "v1", "test fixture only", True,
                                          "2020-01-01T00:00:00Z")])
    ledger.save(ledger_path)
    monkeypatch.setenv("ISL_CONSENT_LEDGER", str(ledger_path))
    strict = Lexicon(manifest_path=manifest)
    assert strict.resolve_pose_source("SYNTHETIC_SIGN") == "lexicon"
    assert strict.resolve_pose_source("LEGACY_SIGN") == "fingerspell_placeholder"
    ledger.revoke_signer("fixture-signer", consent_version="v1")
    ledger.save(ledger_path)
    assert strict.resolve_pose_source("SYNTHETIC_SIGN") == "fingerspell_placeholder"
    assert strict.summary()["loaded_local_count"] == 0


def test_actual_ml_exporter_neural_origin(monkeypatch):
    # Test actual pure-Python exporter, not PyTorch training or inference.
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "ml"))
    from isl_ml.export_to_plan import holistic_sequence_to_caption_plan
    from isl_caption.schema import CaptionPlan
    plan = holistic_sequence_to_caption_plan([[0.0] * 1629] * 2, gloss_tokens=["HELLO"])
    tok = plan["cues"][0]["gloss_tokens"][0]
    assert tok["pose_source"] == "procedural_baseline"
    assert tok["pose_origin"] == "neural_generated"
    assert CaptionPlan.from_dict(plan).cues[0].gloss_tokens[0].pose_origin == "neural_generated"

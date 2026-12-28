"""Exact server-emitted capture preview plans, ownership, bounds and reset safety."""
from __future__ import annotations

import json
import pytest

from isl_caption.lexicon import Lexicon, NEUTRAL_IDLE_POSE
from isl_caption.schema import CaptionPlan
from isl_caption.streaming import StreamingClauseBuffer
from isl_caption.stream_plan import StreamPlanCache, StreamPlanLookupError, render_cached_clause


def capture_manifest(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"entries": [
        {"gloss": "HELLO", "license": "CC BY 4.0", "source_dataset": "include",
         "keyframes": [{"t": 0, "pose": NEUTRAL_IDLE_POSE.to_dict()},
                       {"t": 1, "pose": NEUTRAL_IDLE_POSE.to_dict()}]},
    ]}))
    return manifest


def test_authoritative_cache_bounds_ttl_and_snapshot(tmp_path, monkeypatch):
    clock = [10.]
    monkeypatch.setattr("isl_caption.stream_plan.time.monotonic", lambda: clock[0])
    lex = Lexicon(capture_manifest(tmp_path))
    b = StreamingClauseBuffer(lexicon=lex, prefer_neural=False)
    b.plan_cache = StreamPlanCache(max_entries=2, max_bytes=4000, ttl_sec=3)
    first = b.push("Hello.", timestamp=5, chunk_kind="final").emitted[0]
    saved = b.plan_cache.get(0, 1)
    first.source_text = "not the cached text"
    assert json.loads(saved.payload)["source_text"] == "Hello."
    rendered = render_cached_clause(saved, lex, fps=15)
    assert rendered["render_status"] == "captured_preview"
    plan = CaptionPlan.from_dict(rendered["plan"])
    assert plan.cues[0].start_sec == 0
    assert plan.cues[0].id == "stream-0001"
    assert plan.cues[0].index == 1
    assert plan.cues[0].gloss_tokens[0].pose_source == "lexicon"
    assert plan.frames and plan.frames[-1].t == pytest.approx(plan.duration_sec)
    assert "not native-signer validated" in " ".join(plan.warnings)
    b.push("Hello.", timestamp=6, chunk_kind="final")
    b.push("Hello.", timestamp=7, chunk_kind="final")
    assert b.plan_cache.retained_bytes <= 4000
    with pytest.raises(StreamPlanLookupError) as evicted:
        b.plan_cache.get(0, 1)
    assert evicted.value.status_code == 410
    assert b.plan_cache.get(0, 3)
    clock[0] = 14
    with pytest.raises(StreamPlanLookupError) as expired:
        b.plan_cache.get(0, 3)
    assert expired.value.status_code == 410
    assert b.plan_cache.retained_bytes == 0
    b.reset()
    assert b.plan_cache.generation == 1
    with pytest.raises(StreamPlanLookupError) as stale:
        b.plan_cache.get(0, 3)
    assert stale.value.status_code == 409


def test_oversized_snapshot_and_future_cue():
    b = StreamingClauseBuffer(prefer_neural=False)
    b.plan_cache = StreamPlanCache(max_entries=2, max_bytes=10)
    result = b.push("Hello.", timestamp=0)
    assert result.stream_generation == 0
    assert b.plan_cache.retained_bytes == 0
    with pytest.raises(StreamPlanLookupError) as missing:
        b.plan_cache.get(0, 1)
    assert missing.value.status_code == 410
    with pytest.raises(StreamPlanLookupError) as future:
        b.plan_cache.get(0, 2)
    assert future.value.status_code == 404


def test_capture_identity_or_runtime_consent_change_is_text_only(tmp_path, monkeypatch):
    lex = Lexicon(capture_manifest(tmp_path))
    b = StreamingClauseBuffer(lexicon=lex, prefer_neural=False)
    b.push("Hello.", timestamp=0)
    saved = b.plan_cache.get(0, 1)
    # A different loaded capture object must not be substituted.
    replacement = Lexicon(capture_manifest(tmp_path))
    result = render_cached_clause(saved, replacement, fps=15)
    assert result["render_status"] == "text_only" and result["plan"] is None
    monkeypatch.setattr(lex, "_consent_allowed", lambda entry: False)
    result = render_cached_clause(saved, lex, fps=15)
    assert result["render_status"] == "text_only" and result["plan"] is None


def test_real_endpoint_capture_preview_reconnect_conflict_and_reset(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from isl_caption.api import create_app
    origin = {"origin": "http://localhost:5173"}
    with TestClient(create_app(lexicon_manifest=capture_manifest(tmp_path))) as client:
        assert client.get("/api/streaming/capabilities").json()["stream_plan"]["captured_only"] is True
        token = client.post("/api/stream-session", headers=origin).json()["session_id"]
        first_request = {"session_id": token, "stream_generation": 0, "cue_index": 1, "fps": 15}
        def plan(**kw):
            return client.post("/api/stream-plan", headers=origin, json={**first_request, **kw})
        assert plan().status_code == 404
        with client.websocket_connect("/api/ws/stream", headers=origin) as ws:
            ws.send_json({"session_id": token, "text": "Hello.", "chunk_kind": "final", "chunk_id": "one",
                          "timestamp_sec": 7, "prefer_neural": False})
            emitted = ws.receive_json()
            assert emitted["stream_generation"] == 0
            assert emitted["emitted"][0]["cue_index"] == 1
        rendered = plan()
        assert rendered.status_code == 200, rendered.text
        assert rendered.headers["cache-control"] == "no-store"
        result = rendered.json()
        assert result["render_status"] == "captured_preview"
        assert result["stream_generation"] == 0
        assert plan().json() == result  # no state mutation on preview retries
        clip = result["plan"]["cues"][0]
        original = emitted["emitted"][0]
        assert clip["source_text"] == original["source_text"]
        assert clip["nmm_markers"] == original["nmm_markers"]
        assert clip["gloss_tokens"][0]["gloss"] == original["gloss_tokens"][0]["gloss"]
        assert clip["gloss_tokens"][0]["start_sec"] == 0
        # Never authorize caller-forged gloss, pose, text or license flags.
        assert plan(gloss_tokens=[{"gloss": "HELLO"}]).status_code == 422
        assert plan(allow_non_commercial=True).status_code == 422
        assert plan(cue_index=True).status_code == 422
        assert plan(fps=61).status_code == 422
        assert client.post("/api/stream-plan", json=first_request, headers={"origin":"http://localhost:8000"}).status_code == 403
        other = client.post("/api/stream-session", headers=origin).json()["session_id"]
        assert plan(session_id=other).status_code == 404
        assert plan(session_id="invented").status_code == 404
        retry = client.post("/api/stream-chunk", headers=origin, json={
            "session_id": token, "text": "Hello.", "chunk_kind": "final", "chunk_id": "one", "prefer_neural": False})
        assert retry.json()["emitted"] == [] and plan().json() == result
        # If reset happens while planning, discard old preview even if a new
        # clause has reused cue index one.
        import isl_caption.api as api_module
        original_render = api_module.render_cached_clause
        def reset_during_render(*args, **kwargs):
            reset = client.post("/api/stream-chunk", headers=origin, json={
                "session_id": token, "reset": True, "text": "Unknownthing.", "prefer_neural": False})
            assert reset.status_code == 200 and reset.json()["stream_generation"] == 1
            return original_render(*args, **kwargs)
        monkeypatch.setattr(api_module, "render_cached_clause", reset_during_render)
        assert plan().status_code == 409
        monkeypatch.setattr(api_module, "render_cached_clause", original_render)
        assert plan().status_code == 409
        fallback = plan(stream_generation=1).json()
        assert fallback["render_status"] == "text_only" and fallback["plan"] is None
        assert fallback["source_text"] == "Unknownthing."
        assert plan(stream_generation=1, cue_index=2).status_code == 404


def test_live_duration_budget_enforced_before_frames():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from isl_caption.api import create_app
    with TestClient(create_app()) as client:
        token = client.post("/api/stream-session").json()["session_id"]
        emitted = client.post("/api/stream-chunk", json={
            "session_id": token, "text": ("Hello " * 19) + "Hello.", "wpm": 30,
            "prefer_neural": False, "chunk_kind": "final",
        }).json()
        assert emitted["emitted"][0]["end_sec"] > 30
        response = client.post("/api/stream-plan", json={
            "session_id": token, "stream_generation": 0, "cue_index": 1, "fps": 60,
        })
        assert response.status_code == 413
        assert response.headers["cache-control"] == "no-store"


def test_actual_runtime_ledger_revocation_after_emission(tmp_path, monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from isl_caption.api import create_app
    from isl_caption.qa_governance import ConsentLedger, ConsentRecord

    ledger_path = tmp_path / "ledger.json"
    ledger = ConsentLedger([ConsentRecord("synthetic-signer", "v1", "synthetic test only", True,
                                          "2020-01-01T00:00:00Z")])
    ledger.save(ledger_path)
    monkeypatch.setenv("ISL_CONSENT_LEDGER", str(ledger_path))
    manifest = capture_manifest(tmp_path)
    content = json.loads(manifest.read_text())
    content["entries"][0].update(source_dataset="custom-studio", signer_id="synthetic-signer", consent_version="v1")
    manifest.write_text(json.dumps(content))
    with TestClient(create_app(lexicon_manifest=manifest)) as client:
        token = client.post("/api/stream-session").json()["session_id"]
        emitted = client.post("/api/stream-chunk", json={
            "session_id": token, "text": "Hello.", "prefer_neural": False, "chunk_kind": "final",
        }).json()
        assert emitted["emitted"][0]["gloss_tokens"][0]["pose_source"] == "lexicon"
        request = {"session_id": token, "stream_generation": 0, "cue_index": 1, "fps": 15}
        assert client.post("/api/stream-plan", json=request).json()["render_status"] == "captured_preview"
        ledger.revoke_signer("synthetic-signer", consent_version="v1")
        ledger.save(ledger_path)
        denied = client.post("/api/stream-plan", json=request).json()
        assert denied["render_status"] == "text_only" and denied["plan"] is None
        assert "no longer available or permitted" in " ".join(denied["warnings"])

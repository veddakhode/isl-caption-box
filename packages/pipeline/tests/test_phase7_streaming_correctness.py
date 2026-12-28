"""Phase 7: rolling punctuation, finalized repeats, silence ticks, reconnect."""
from __future__ import annotations

import pytest

from isl_caption.streaming import StreamingClauseBuffer


def buffer(**kwargs):
    return StreamingClauseBuffer(prefer_neural=False, max_buffer_sec=2, **kwargs)


def test_rolling_punctuation_revises_pending_not_emitted():
    b = buffer()
    assert b.push("Hello", timestamp=0).pending_text == "Hello"
    result = b.push("Hello.", timestamp=.5)
    assert result.deduplicated_words == 1
    assert [c.source_text for c in result.emitted] == ["Hello."]
    assert b.push("Hello.", timestamp=.6).emitted == []
    assert b.push("Hello. How are you", timestamp=.7).pending_text == "How are you"
    result = b.push("are you?", timestamp=.8)
    assert [c.source_text for c in result.emitted] == ["How are you?"]
    assert result.emitted[0].cue_index == 2


@pytest.mark.parametrize("initial,final", [("नमस्ते", "नमस्ते।"), ("Hello", "Hello!"), ("Hello world", "Hello, world.")])
def test_multilingual_punctuation(initial, final):
    b = buffer()
    b.push(initial, timestamp=0)
    assert [c.source_text for c in b.push(final, timestamp=1).emitted] == [final]


def test_punctuation_only_and_empty_tick():
    b = buffer()
    b.push("Hello", timestamp=0)
    assert [c.source_text for c in b.push(".", timestamp=.2).emitted] == ["Hello."]
    assert b.push(".", timestamp=.3).emitted == []
    b.push("Tomorrow", timestamp=2)
    assert b.push("", timestamp=3.99).pending_text == "Tomorrow"
    result = b.push("", timestamp=4)
    assert [c.source_text for c in result.emitted] == ["Tomorrow"]
    assert result.emitted[0].flush_reason == "max_buffer_sec"
    assert not b.push("", timestamp=5).emitted


def test_explicit_final_repeats_and_retry_ids():
    b = buffer()
    first = b.push("Hello.", timestamp=0, chunk_kind="final", chunk_id="one")
    retry = b.push("Hello.", timestamp=.1, chunk_kind="final", chunk_id="one")
    second = b.push("Hello.", timestamp=.2, chunk_kind="final", chunk_id="two")
    assert not retry.emitted
    assert [c.source_text for c in first.emitted + second.emitted] == ["Hello.", "Hello."]
    assert second.emitted[0].cue_index == 2
    assert second.emitted[0].start_sec >= first.emitted[0].end_sec
    with pytest.raises(ValueError, match="different final"):
        b.push("Different", chunk_kind="final", chunk_id="one")
    b.push("again", timestamp=1, chunk_kind="final")
    b.push("again", timestamp=1.1, chunk_kind="final")
    assert b.flush(timestamp=1.2).emitted[0].source_text == "again again"
    b.reset()
    assert b.push("Hello.", timestamp=0, chunk_kind="final", chunk_id="one").emitted[0].cue_index == 1


def test_silence_tick_continues_from_explicit_clock(monkeypatch):
    clock = [10.]
    monkeypatch.setattr("isl_caption.streaming.time.monotonic", lambda: clock[0])
    b = buffer()
    b.push("Hello", timestamp=100)
    clock[0] = 10.9
    assert not b.push("").emitted
    # Stale timestamp cannot move the stream clock backwards.
    clock[0] = 11.0
    assert b.push("", timestamp=90).buffer_age_sec == pytest.approx(.9)
    clock[0] = 12.2
    assert b.push("").emitted[0].flush_reason == "max_buffer_sec"


def test_http_ws_reconnect_final_retry_silence_and_session_isolation():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from isl_caption.api import create_app
    with TestClient(create_app()) as c:
        token = c.post("/api/stream-session").json()["session_id"]
        base = {"session_id": token, "prefer_neural": False, "max_buffer_sec": 2}
        def post(**kw):
            response = c.post("/api/stream-chunk", json={**base, **kw})
            assert response.status_code == 200, response.text
            return response.json()
        assert post(text="Hello", timestamp_sec=0)["pending_text"] == "Hello"
        with c.websocket_connect("/api/ws/stream") as ws:
            ws.send_json({**base, "text": "Hello.", "timestamp_sec": .5})
            first = ws.receive_json()
            assert [cue["source_text"] for cue in first["emitted"]] == ["Hello."]
            ws.send_json({**base, "text": "Hello.", "chunk_kind": "final", "chunk_id": "f1"})
            second = ws.receive_json()
            assert second["emitted"][0]["cue_index"] == 2
        retry = post(text="Hello.", chunk_kind="final", chunk_id="f1")
        assert retry["emitted"] == []
        assert post(text="Hello.", chunk_kind="final", chunk_id="f2")["emitted"][0]["cue_index"] == 3
        assert post(text="silence", timestamp_sec=5)["pending_text"] == "silence"
        other = c.post("/api/stream-session").json()["session_id"]
        assert post(session_id=other, text="", timestamp_sec=8)["emitted"] == []
        tick = post(text="", timestamp_sec=8)
        assert tick["emitted"][0]["source_text"] == "silence"
        assert tick["emitted"][0]["cue_index"] == 4
        assert c.post("/api/stream-chunk", json={**base,"text":"oops","chunk_kind":"unknown"}).status_code == 422
        assert c.post("/api/stream-chunk", json={**base,"text":"oops","chunk_kind":"final","chunk_id":"f1"}).status_code == 400
        assert c.post("/api/stream-chunk", json={**base,"text":"oops","chunk_kind":"final","chunk_id":"id","reset":True}).status_code == 400

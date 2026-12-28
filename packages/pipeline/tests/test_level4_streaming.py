"""Tests for Level-4 real-time streaming ASR capabilities, latency tracking, and WebSocket API."""

from __future__ import annotations

import importlib.util
import math
from typing import Any

import pytest

from isl_caption import asr_streaming
from isl_caption.asr_streaming import (
    FASTER_WHISPER_AUTO_DOWNLOAD_ENV,
    FASTER_WHISPER_ENV_VAR,
    INDIC_CONFORMER_ENV_VAR,
    INSTALL_CMD_FASTER_WHISPER,
    INSTALL_CMD_INDIC_CONFORMER,
    L4_BUDGET_P95_MS,
    L4_DEFAULT_MAX_BUFFER_SEC,
    L4_DEFAULT_MAX_WORDS,
    LATENCY_STAGES,
    FasterWhisperStreamAdapter,
    IndicConformerStreamAdapter,
    LatencyBudgetTracker,
    StreamingASREngine,
    get_asr_capabilities,
)


def _has_spec(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def test_get_asr_capabilities_shape_and_honest_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(FASTER_WHISPER_ENV_VAR, raising=False)
    monkeypatch.delenv(FASTER_WHISPER_AUTO_DOWNLOAD_ENV, raising=False)
    monkeypatch.delenv(INDIC_CONFORMER_ENV_VAR, raising=False)

    caps = get_asr_capabilities()

    for key in (
        "asr_available",
        "audio_vad_available",
        "faster_whisper",
        "indic_conformer",
        "sounddevice",
        "webrtcvad",
        "websockets",
    ):
        assert key in caps

    assert caps["faster_whisper"]["package_installed"] is _has_spec("faster_whisper")
    assert caps["faster_whisper"]["available"] is False
    assert caps["faster_whisper"]["license"] == "MIT"
    assert isinstance(caps["faster_whisper"]["install_hint"], str) and caps["faster_whisper"]["install_hint"]

    assert caps["indic_conformer"]["transformers_installed"] is _has_spec("transformers")
    assert caps["indic_conformer"]["torch_installed"] is _has_spec("torch")
    assert caps["indic_conformer"]["model_configured"] is False
    assert caps["indic_conformer"]["available"] is False
    assert caps["indic_conformer"]["license"] == "MIT"
    assert isinstance(caps["indic_conformer"]["install_hint"], str) and caps["indic_conformer"]["install_hint"]

    assert caps["sounddevice"]["available"] is _has_spec("sounddevice")
    assert caps["webrtcvad"]["available"] is _has_spec("webrtcvad")
    assert caps["websockets"]["available"] is _has_spec("websockets")
    assert caps["asr_available"] is False
    assert caps["audio_vad_available"] is (_has_spec("sounddevice") and _has_spec("webrtcvad"))

    for key in ("sounddevice", "webrtcvad", "websockets"):
        if not caps[key]["available"]:
            assert isinstance(caps[key]["install_hint"], str) and "pip install" in caps[key]["install_hint"]
        else:
            assert caps[key]["install_hint"] is None

    # Simulate an environment missing every optional dependency.
    monkeypatch.setattr(asr_streaming, "_is_module_available", lambda _name: False)
    missing_caps = get_asr_capabilities()
    assert missing_caps["asr_available"] is False
    assert missing_caps["audio_vad_available"] is False
    for key in ("faster_whisper", "indic_conformer", "sounddevice", "webrtcvad", "websockets"):
        assert missing_caps[key]["available"] is False
        assert isinstance(missing_caps[key]["install_hint"], str) and "pip install" in missing_caps[key]["install_hint"]


def test_latency_budget_tracker_percentiles_and_thresholds() -> None:
    tracker = LatencyBudgetTracker(max_samples=100, budget_p95_ms=L4_BUDGET_P95_MS)

    empty = tracker.summary()
    assert empty["sample_count"] == 0
    assert empty["total_p50_ms"] == 0.0
    assert empty["total_p95_ms"] == 0.0
    assert empty["within_l4_budget"] is None
    assert empty["complete_sample_count"] == 0
    assert empty["complete_p95_ms"] is None
    assert set(empty["stages"].keys()) == set(LATENCY_STAGES)

    # Record 21 deterministic samples spanning 1000..3000 ms total.
    for i in range(21):
        tracker.record(
            vad_ms=100.0 + i * 5.0,
            asr_ms=150.0 + i * 10.0,
            buffer_ms=500.0 + i * 50.0,
            mt_ms=100.0 + i * 10.0,
            pose_ms=100.0 + i * 15.0,
            render_ms=50.0 + i * 10.0,
        )

    summary = tracker.summary()
    assert summary["sample_count"] == 21
    assert summary["total_p50_ms"] == pytest.approx(2000.0, abs=1e-3)
    assert summary["total_p95_ms"] == pytest.approx(2900.0, abs=1e-3)
    assert summary["within_l4_budget"] is True

    assert summary["stages"]["vad_ms"]["p50_ms"] == pytest.approx(150.0, abs=1e-3)
    assert summary["stages"]["vad_ms"]["p95_ms"] == pytest.approx(195.0, abs=1e-3)
    assert summary["stages"]["buffer_ms"]["p50_ms"] == pytest.approx(1000.0, abs=1e-3)
    assert summary["stages"]["buffer_ms"]["p95_ms"] == pytest.approx(1450.0, abs=1e-3)

    # Exceeding 3500 ms P95 flips within_l4_budget to False.
    tracker.reset()
    assert tracker.summary()["sample_count"] == 0
    for total_buffer in (1500.0, 2000.0, 2800.0, 3400.0):
        tracker.record(vad_ms=200.0, asr_ms=300.0, buffer_ms=total_buffer, mt_ms=100.0, pose_ms=100.0, render_ms=50.0)
    over = tracker.summary()
    assert over["total_p95_ms"] > L4_BUDGET_P95_MS
    assert over["within_l4_budget"] is False

    # Fallback sum of per-stage P95 when only record_stage() is used.
    stage_only = LatencyBudgetTracker()
    stage_only.record_stage("vad_ms", 120.0)
    stage_only.record_stage("asr_ms", 280.0)
    stage_only_summary = stage_only.summary()
    assert stage_only_summary["total_p95_ms"] == pytest.approx(400.0, abs=1e-3)
    assert stage_only_summary["within_l4_budget"] is None
    assert stage_only_summary["complete_sample_count"] == 0

    # Partial timings cannot turn a failed complete sample into a pass.
    mixed = LatencyBudgetTracker()
    mixed.record(vad_ms=1, asr_ms=1, buffer_ms=4000, mt_ms=1, pose_ms=1, render_ms=1)
    for _ in range(20):
        mixed.record(vad_ms=1)
    assert mixed.summary()["within_l4_budget"] is False
    assert mixed.summary()["complete_sample_count"] == 1

    # Input validation guards.
    with pytest.raises(ValueError):
        stage_only.record_stage("bogus_stage", 10.0)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        stage_only.record(vad_ms=-1.0)
    with pytest.raises(ValueError):
        stage_only.record(asr_ms=math.nan)
    with pytest.raises(ValueError):
        stage_only.record(mt_ms=True)  # type: ignore[arg-type]

    # Rolling window caps retained samples.
    bounded = LatencyBudgetTracker(max_samples=2)
    bounded.record(vad_ms=10.0)
    bounded.record(vad_ms=20.0)
    bounded.record(vad_ms=30.0)
    assert bounded.summary()["sample_count"] == 2
    assert bounded.stage_stats("vad_ms")["p50_ms"] == pytest.approx(25.0, abs=1e-3)


def test_streaming_asr_adapters_import_error_honesty(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(FASTER_WHISPER_ENV_VAR, raising=False)
    monkeypatch.delenv(FASTER_WHISPER_AUTO_DOWNLOAD_ENV, raising=False)
    monkeypatch.delenv(INDIC_CONFORMER_ENV_VAR, raising=False)

    fw = FasterWhisperStreamAdapter()
    ic = IndicConformerStreamAdapter()

    assert isinstance(fw, StreamingASREngine)
    assert isinstance(ic, StreamingASREngine)
    assert fw.license == "MIT"
    assert ic.license == "MIT"
    assert fw.is_available is False
    assert ic.is_available is False

    # Never emit fake transcriptions when packages or weights are absent.
    with pytest.raises(ImportError) as fw_exc:
        fw.transcribe_pcm(b"\x00\x00" * 160, sample_rate=16000)
    assert INSTALL_CMD_FASTER_WHISPER in str(fw_exc.value) or FASTER_WHISPER_ENV_VAR in str(fw_exc.value)

    with pytest.raises(ImportError) as ic_exc:
        ic.transcribe_pcm(b"\x00\x00" * 160, sample_rate=16000)
    ic_msg = str(ic_exc.value)
    assert INSTALL_CMD_INDIC_CONFORMER in ic_msg
    assert INDIC_CONFORMER_ENV_VAR in ic_msg or "torch" in ic_msg.lower()

    # Force missing-package branch directly for IndicConformer too.
    monkeypatch.setattr(asr_streaming, "_is_module_available", lambda _name: False)
    assert fw.is_available is False
    assert ic.is_available is False
    fw.reset()
    ic.reset()


def test_streaming_capabilities_and_websocket_if_fastapi_installed() -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from isl_caption.api import create_app

    client = TestClient(create_app())

    r_caps = client.get("/api/streaming/capabilities")
    assert r_caps.status_code == 200
    caps: dict[str, Any] = r_caps.json()
    expected = get_asr_capabilities()
    assert caps["default_max_buffer_sec"] == L4_DEFAULT_MAX_BUFFER_SEC == 2.0
    assert caps["default_max_words"] == L4_DEFAULT_MAX_WORDS == 16
    assert caps["l4_budget_p95_ms"] == L4_BUDGET_P95_MS == 3500.0
    assert caps["asr_available"] == expected["asr_available"]
    assert caps["faster_whisper"] == expected["faster_whisper"]
    assert caps["indic_conformer"] == expected["indic_conformer"]
    assert caps["sounddevice"] == expected["sounddevice"]
    assert caps["webrtcvad"] == expected["webrtcvad"]
    assert caps["websockets"] == expected["websockets"]

    token = client.post("/api/stream-session").json()["session_id"]
    with client.websocket_connect("/api/ws/stream") as ws:
        # Partial chunk accumulates in SOV lookahead buffer without premature flush.
        ws.send_json(
            {
                "session_id": token,
                "text": "I am going",
                "timestamp_sec": 0.0,
                "flush": False,
                "reset": False,
                "source_lang": "auto",
                "prefer_neural": False,
            }
        )
        msg1 = ws.receive_json()
        assert msg1["session_id"] == token
        assert msg1["flushed"] is False
        assert msg1["pending_text"] == "I am going"
        assert isinstance(msg1["processing_ms"], (int, float)) and msg1["processing_ms"] >= 0.0
        assert msg1["asr_available"] is expected["asr_available"]

        # Rolling overlap + sentence boundary emits ISL SOV gloss tokens.
        ws.send_json(
            {
                "session_id": token,
                "text": "am going to school tomorrow.",
                "timestamp_sec": 0.8,
                "flush": False,
                "reset": False,
                "source_lang": "auto",
                "prefer_neural": False,
            }
        )
        msg2 = ws.receive_json()
        assert msg2["flushed"] is True
        assert msg2["deduplicated_words"] == 2
        assert [tok["gloss"] for tok in msg2["emitted"][0]["gloss_tokens"]] == [
            "TOMORROW",
            "I",
            "SCHOOL",
            "GO",
        ]
        assert isinstance(msg2["processing_ms"], (int, float)) and msg2["processing_ms"] >= 0.0
        assert msg2["asr_available"] is expected["asr_available"]

        # Invalid source_lang returns a structured error without killing the socket.
        ws.send_json(
            {
                "session_id": token,
                "text": "hello",
                "source_lang": "xx_Invalid",
            }
        )
        err = ws.receive_json()
        assert "error" in err
        assert err["asr_available"] is expected["asr_available"]

        # Reset-only clears buffer cleanly.
        ws.send_json(
            {
                "session_id": token,
                "text": "",
                "timestamp_sec": 1.0,
                "flush": False,
                "reset": True,
                "source_lang": "auto",
                "prefer_neural": False,
            }
        )
        msg_reset = ws.receive_json()
        assert msg_reset["flushed"] is False
        assert msg_reset["pending_text"] == ""
        assert isinstance(msg_reset["processing_ms"], (int, float)) and msg_reset["processing_ms"] >= 0.0
        assert msg_reset["asr_available"] is expected["asr_available"]

        # Partial text + manual flush emits immediately with flush_reason == manual_flush.
        ws.send_json(
            {
                "session_id": token,
                "text": "Good morning",
                "timestamp_sec": 1.5,
                "flush": True,
                "reset": False,
                "source_lang": "eng_Latn",
                "prefer_neural": False,
            }
        )
        msg_flush = ws.receive_json()
        assert msg_flush["flushed"] is True
        assert msg_flush["emitted"][0]["flush_reason"] == "manual_flush"
        assert msg_flush["pending_text"] == ""
        assert msg_flush["asr_available"] is expected["asr_available"]

"""Smoke tests for the CLI and optional FastAPI app."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from isl_caption.cli import main
from isl_caption.schema import CaptionPlan


def test_cli_languages_and_lexicon(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["languages", "--json"]) == 0
    langs = json.loads(capsys.readouterr().out)
    assert len([item for item in langs if item["scheduled"] and item["is_primary_tag"]]) == 22

    assert main(["lexicon", "--json"]) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["procedural_baseline_count"] >= 45
    assert isinstance(summary["entries"], list)


def test_cli_plan_file_roundtrip(tmp_path: Path) -> None:
    in_file = tmp_path / "script.txt"
    out_file = tmp_path / "plan.json"
    in_file.write_text("नमस्ते। कल मैं स्कूल जाऊँगा।", encoding="utf-8")

    code = main(
        [
            "plan",
            "--input",
            str(in_file),
            "--out",
            str(out_file),
            "--lang",
            "auto",
            "--fps",
            "15",
            "--no-neural",
        ]
    )
    assert code == 0
    assert out_file.exists()
    data = json.loads(out_file.read_text(encoding="utf-8"))
    plan = CaptionPlan.from_dict(data)
    assert plan.source_language == "hin_Deva"
    assert plan.translation_backend == "heuristic_fallback"
    assert plan.fps == 15
    assert len(plan.cues) == 2
    assert any("heuristic_fallback" in w for w in plan.warnings)


def test_api_smoke_if_fastapi_installed() -> None:
    fastapi = pytest.importorskip("fastapi")
    assert fastapi is not None
    from fastapi.testclient import TestClient
    from isl_caption.api import create_app

    client = TestClient(create_app())
    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    assert r_health.json()["schema_version"] == "1.0.0"

    r_langs = client.get("/api/languages")
    assert r_langs.status_code == 200
    assert r_langs.json()["scheduled_count"] == 22

    r_lex = client.get("/api/lexicon")
    assert r_lex.status_code == 200
    assert r_lex.json()["procedural_baseline_count"] >= 45

    r_plan = client.post(
        "/api/plan",
        json={"text": "Hello! What is your name?", "fps": 15, "prefer_neural": False},
    )
    assert r_plan.status_code == 200
    plan = CaptionPlan.from_dict(r_plan.json())
    assert plan.source_language == "eng_Latn"
    assert plan.fps == 15

    r_sub = client.post(
        "/api/subtitles",
        files={"file": ("demo.srt", "1\n00:00:00,000 --> 00:00:02,000\nThank you!\n", "text/plain")},
        data={"fps": "15", "prefer_neural": "false"},
    )
    assert r_sub.status_code == 200
    sub_plan = CaptionPlan.from_dict(r_sub.json())
    assert len(sub_plan.cues) == 1


def test_api_validation_and_edge_cases_if_fastapi_installed() -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from isl_caption.api import create_app

    client = TestClient(create_app())

    # Auto-detect disambiguates Marathi (Devanagari) instead of collapsing to Hindi.
    r_mr = client.post(
        "/api/plan",
        json={"text": "नमस्कार। तुम्ही कसे आहात?", "source_lang": "auto", "fps": 15, "prefer_neural": False},
    )
    assert r_mr.status_code == 200
    mr_plan = CaptionPlan.from_dict(r_mr.json())
    assert mr_plan.source_language == "mar_Deva"

    # Blank input yields an empty valid plan/translation; invalid source_lang or format returns 400.
    r_blank_plan = client.post("/api/plan", json={"text": "   ", "prefer_neural": False})
    assert r_blank_plan.status_code == 200
    blank_plan = CaptionPlan.from_dict(r_blank_plan.json())
    assert blank_plan.cues == []
    assert blank_plan.duration_sec == 0.0

    r_blank_tr = client.post("/api/translate", json={"text": "   ", "prefer_neural": False})
    assert r_blank_tr.status_code == 200
    assert r_blank_tr.json()["cues"] == []
    assert r_blank_tr.json()["duration_sec"] == 0.0

    assert (
        client.post("/api/plan", json={"text": "Hello", "source_lang": "xx_Invalid", "prefer_neural": False}).status_code
        == 400
    )
    assert (
        client.post("/api/translate", json={"text": "Hello", "format": "invalid_fmt", "prefer_neural": False}).status_code
        == 400
    )

    # English /api/translate uses identity_en and omits heavy frames array.
    r_tr_en = client.post(
        "/api/translate",
        json={"text": "Hello! What is your name?", "source_lang": "eng_Latn", "format": "text", "prefer_neural": False},
    )
    assert r_tr_en.status_code == 200
    tr_en = r_tr_en.json()
    assert tr_en["version"] == "1.0.0"
    assert tr_en["translation_backend"] == "identity_en"
    assert "frames" not in tr_en
    assert all("heuristic_fallback" not in warning for warning in tr_en["warnings"])
    assert any("procedural_baseline" in warning for warning in tr_en["warnings"])
    assert len(tr_en["cues"]) == 2

    # /api/stream-chunk handles reset-only, Devanagari danda flush, and manual flush.
    edge_session = client.post("/api/stream-session").json()["session_id"]
    r_reset = client.post(
        "/api/stream-chunk",
        json={"session_id": edge_session, "reset": True, "text": "", "prefer_neural": False},
    )
    assert r_reset.status_code == 200
    assert r_reset.json() == {
        "session_id": edge_session,
        "stream_generation": 1,
        "flushed": False,
        "emitted": [],
        "pending_text": "",
        "pending_word_count": 0,
        "deduplicated_words": 0,
        "buffer_age_sec": 0.0,
    }

    r_danda = client.post(
        "/api/stream-chunk",
        json={
            "session_id": edge_session,
            "text": "नमस्ते। कल मैं",
            "timestamp_sec": 0.0,
            "source_lang": "auto",
            "prefer_neural": False,
        },
    )
    assert r_danda.status_code == 200
    danda_body = r_danda.json()
    assert danda_body["flushed"] is True
    assert danda_body["emitted"][0]["source_text"] == "नमस्ते।"
    assert danda_body["emitted"][0]["flush_reason"] == "sentence_boundary"
    assert danda_body["pending_text"] == "कल मैं"

    r_flush = client.post(
        "/api/stream-chunk",
        json={"session_id": edge_session, "text": "", "flush": True, "timestamp_sec": 0.5, "prefer_neural": False},
    )
    assert r_flush.status_code == 200
    flush_body = r_flush.json()
    assert flush_body["flushed"] is True
    assert flush_body["emitted"][0]["flush_reason"] == "manual_flush"
    assert flush_body["pending_text"] == ""


@pytest.mark.parametrize("fmt", ["srt", "vtt"])
@pytest.mark.parametrize("route", ["/api/subtitles", "/api/plan", "/api/translate"])
def test_api_preserves_whitespace_separated_lesson_cues(fmt: str, route: str) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from isl_caption.api import create_app

    if fmt == "srt":
        text = (
            "1\n00:00:01,000 --> 00:00:03,000\nA triangle has three sides.\n \t\n"
            "2\n00:00:04,000 --> 00:00:07,000\nA square has four equal sides.\n"
        )
    else:
        text = (
            "WEBVTT\n\n00:01.000 --> 00:03.000\nA triangle has three sides.\n \t\n"
            "00:04.000 --> 00:07.000\nA square has four equal sides.\n"
        )
    client = TestClient(create_app())
    if route == "/api/subtitles":
        response = client.post(route, files={"file": (f"lesson.{fmt}", text, "text/plain")},
                               data={"fps": "5", "prefer_neural": "false"})
    else:
        response = client.post(route, json={"text": text, "format": fmt, "fps": 5,
                                            "prefer_neural": False})
    assert response.status_code == 200
    body = response.json()
    assert body["duration_sec"] == 7.0
    assert [(cue["index"], cue["start_sec"], cue["end_sec"], cue["source_text"]) for cue in body["cues"]] == [
        (1, 1.0, 3.0, "A triangle has three sides."),
        (2, 4.0, 7.0, "A square has four equal sides."),
    ]

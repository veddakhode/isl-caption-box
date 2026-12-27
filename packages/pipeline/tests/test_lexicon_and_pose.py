"""Tests for lexicon NC guard, procedural baseline poses, pose timeline, and CaptionPlan v1.0.0."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from isl_caption.lexicon import Lexicon, NEUTRAL_IDLE_POSE, is_non_commercial_license
from isl_caption.pose_io import build_plan, load_pose_file
from isl_caption.schema import CaptionPlan, SCHEMA_VERSION, UPPER_BODY_JOINTS


def test_non_commercial_license_refusal_guard(tmp_path: Path) -> None:
    assert is_non_commercial_license("CC BY-NC 4.0")
    assert is_non_commercial_license("non-commercial research only")
    assert not is_non_commercial_license("CC BY 4.0")
    assert not is_non_commercial_license("MIT")

    good_pose = tmp_path / "hello.json"
    bad_pose = tmp_path / "secret.json"
    payload = {"keyframes": [{"t": 0.0, "pose": NEUTRAL_IDLE_POSE.to_dict()}]}
    good_pose.write_text(json.dumps(payload), encoding="utf-8")
    bad_pose.write_text(json.dumps(payload), encoding="utf-8")

    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "dataset": "custom_test",
                "entries": [
                    {"gloss": "HELLO", "path": "hello.json", "license": "CC BY 4.0"},
                    {"gloss": "SECRET", "path": "secret.json", "license": "CC BY-NC 4.0"},
                ],
            }
        ),
        encoding="utf-8",
    )

    lex_safe = Lexicon(manifest_path=manifest, allow_non_commercial=False)
    assert lex_safe.resolve_pose_source("HELLO") == "lexicon"
    assert lex_safe.resolve_pose_source("SECRET") == "fingerspell_placeholder"
    assert len(lex_safe.refused_entries) == 1
    assert lex_safe.refused_entries[0]["gloss"] == "SECRET"

    lex_override = Lexicon(manifest_path=manifest, allow_non_commercial=True)
    assert lex_override.resolve_pose_source("SECRET") == "lexicon"
    assert lex_override.refused_entries == []


def test_plan_contract_v1_roundtrip_and_nmm_channels() -> None:
    script = (
        "WEBVTT\n\n"
        "00:00:00.000 --> 00:00:01.500\n"
        "Hello, welcome!\n\n"
        "00:00:02.000 --> 00:00:03.500\n"
        "Do you understand?\n\n"
        "00:00:04.000 --> 00:00:05.500\n"
        "What is your name?\n\n"
        "00:00:06.000 --> 00:00:07.500\n"
        "I do not know quantum.\n"
    )
    plan = build_plan(script, fps=30, prefer_neural=False)
    data = json.loads(plan.to_json())

    # Exact top-level keys from docs/DESIGN.md v1.0.0
    assert data["version"] == SCHEMA_VERSION == "1.0.0"
    assert set(data.keys()) == {
        "version",
        "source_language",
        "source_language_label",
        "translation_backend",
        "fps",
        "duration_sec",
        "cues",
        "frames",
        "warnings",
    }
    assert data["fps"] == 30
    assert data["duration_sec"] == pytest.approx(7.5)
    assert len(data["frames"]) == int(round(7.5 * 30)) + 1

    # Roundtrip strict validation via from_dict
    parsed = CaptionPlan.from_dict(data)
    assert len(parsed.cues) == 4

    # Check pose structure on first frame
    first_pose = data["frames"][0]["pose"]
    assert set(first_pose["upper_body"].keys()) == set(UPPER_BODY_JOINTS)
    assert len(first_pose["left_hand_curls"]) == 5
    assert len(first_pose["right_hand_curls"]) == 5
    assert set(first_pose["face"].keys()) == {
        "brow_raise",
        "brow_furrow",
        "blink",
        "mouth_open",
        "mouth_smile",
        "head_nod",
        "head_shake",
    }

    # Verify NMM channels activate on corresponding cues
    yn_frames = [f for f in parsed.frames if f.cue_id == "cue-0002"]
    assert yn_frames and max(f.pose.face.brow_raise for f in yn_frames) >= 0.75

    wh_frames = [f for f in parsed.frames if f.cue_id == "cue-0003"]
    assert wh_frames and max(f.pose.face.brow_furrow for f in wh_frames) >= 0.75

    neg_frames = [f for f in parsed.frames if f.cue_id == "cue-0004" and f.active_gloss == "NOT"]
    assert neg_frames
    shakes = [f.pose.face.head_shake for f in neg_frames]
    assert max(shakes) > 0.2 and min(shakes) < -0.2

    # Verify OOV word labeled honestly as fingerspell_placeholder
    cue4_sources = {tok.gloss: tok.pose_source for tok in parsed.cues[3].gloss_tokens}
    assert cue4_sources["QUANTUM"] == "fingerspell_placeholder"
    assert any("procedural_baseline" in w for w in parsed.warnings)
    assert any("fingerspell_placeholder" in w for w in parsed.warnings)


def test_build_plan_smoothing_between_cue_gap() -> None:
    srt = (
        "1\n00:00:00,000 --> 00:00:01,000\nHello\n\n"
        "2\n00:00:02,000 --> 00:00:03,000\nStop\n"
    )
    plan = build_plan(srt, fps=30, prefer_neural=False)
    gap_frames = [f for f in plan.frames if 1.0 < f.t < 2.0]
    assert len(gap_frames) > 10
    assert all(f.active_gloss is None for f in gap_frames)
    # Verify smooth transitions across cue boundaries and idle gaps
    for f0, f1 in zip(plan.frames, plan.frames[1:]):
        diff = abs(f1.pose.upper_body["right_shoulder"][0] - f0.pose.upper_body["right_shoulder"][0])
        assert diff < 0.35, f"jump of {diff:.4f} rad between t={f0.t} and t={f1.t}"
    # Verify continuity specifically entering cue-0002 at t=2.0
    entering = [i for i, f in enumerate(plan.frames) if f.t == pytest.approx(2.0)][0]
    assert abs(
        plan.frames[entering].pose.upper_body["right_shoulder"][0]
        - plan.frames[entering - 1].pose.upper_body["right_shoulder"][0]
    ) < 0.10


def test_load_pose_file_binary_raises_clear_error_or_loads(tmp_path: Path) -> None:
    fake_pose = tmp_path / "demo.pose"
    fake_pose.write_bytes(b"FAKE")
    try:
        import pose_format  # type: ignore[import-not-found]  # noqa: F401
    except ImportError:
        with pytest.raises(ImportError, match="pose-format"):
            load_pose_file(fake_pose)

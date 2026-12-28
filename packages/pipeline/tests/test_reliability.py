"""Regression checks for honest preview fallbacks, provenance, and API boundaries."""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

from isl_caption.lexicon import Lexicon, NEUTRAL_IDLE_POSE
from isl_caption.pose_io import build_plan
from isl_caption.streaming import StreamingClauseBuffer
from isl_caption.translate import translate_texts


def manifest(tmp_path: Path, entries: list[dict]) -> Path:
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"entries": entries}), encoding="utf-8")
    return path


def test_corrupt_capture_is_not_reported_as_lexicon(tmp_path: Path) -> None:
    broken = tmp_path / "broken.json"
    broken.write_text("bad JSON", encoding="utf-8")
    path = manifest(tmp_path, [{"gloss": "HELLO", "license": "CC BY 4.0", "pose_path": broken.name}])
    lex = Lexicon(manifest_path=path)
    plan = build_plan("Hello!", lexicon=lex, prefer_neural=False)
    assert plan.cues[0].gloss_tokens[0].pose_source == "procedural_baseline"
    assert any("Failed to load pose" in warning for warning in plan.warnings)
    before = len(lex.warnings)
    for _ in range(3):
        assert lex.resolve_pose_source("HELLO") == "procedural_baseline"
    assert len(lex.warnings) == before


def test_alternative_valid_capture_used_after_failed_preferred(tmp_path: Path) -> None:
    good = tmp_path / "good.json"
    good.write_text(json.dumps({"keyframes": [{"t": 0, "pose": NEUTRAL_IDLE_POSE.to_dict()}]}), encoding="utf-8")
    bad = tmp_path / "bad.json"
    bad.write_text("bad JSON", encoding="utf-8")
    path = manifest(tmp_path, [
        {"gloss": "HELLO", "license": "CC BY 4.0", "pose_path": good.name},
        {"gloss": "HELLO", "license": "CC BY 4.0", "pose_path": bad.name},
    ])
    lex = Lexicon(manifest_path=path)
    assert lex.resolve_pose_source("HELLO") == "lexicon"
    assert lex.get_entry("HELLO").pose_path == str(good)


@pytest.mark.parametrize("license", [None, "", "Unknown", "GPL-3.0", "CC BY-ND 4.0"])
def test_commercial_manifest_does_not_guess_license(tmp_path: Path, license: str | None) -> None:
    entry = {"gloss": "QUANTUM", "keyframes": [{"t": 0, "pose": NEUTRAL_IDLE_POSE.to_dict()}]}
    if license is not None:
        entry["license"] = license
    lex = Lexicon(manifest_path=manifest(tmp_path, [entry]))
    assert lex.resolve_pose_source("QUANTUM") == "fingerspell_placeholder"
    assert len(lex.refused_entries) == 1


def test_path_outside_manifest_is_rejected(tmp_path: Path) -> None:
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps({"keyframes": [{"t": 0, "pose": NEUTRAL_IDLE_POSE.to_dict()}]}), encoding="utf-8")
    directory = tmp_path / "manifest_dir"
    directory.mkdir()
    lex = Lexicon(manifest_path=manifest(directory, [
        {"gloss": "QUANTUM", "license": "MIT", "pose_path": "../outside.json"}
    ]))
    assert lex.resolve_pose_source("QUANTUM") == "fingerspell_placeholder"
    assert any("outside manifest directory" in warning for warning in lex.warnings)


def test_untranslated_indic_cue_retained_as_text_not_signing() -> None:
    source = "असाधारण क्वांटम पदार्थ"
    tr = translate_texts([source], source_lang="hin_Deva", prefer_neural=False)
    assert not tr.can_gloss(0)
    plan = build_plan(source, source_lang="hin_Deva", prefer_neural=False)
    assert plan.cues[0].source_text == source
    assert plan.cues[0].english_text == ""
    assert plan.cues[0].gloss_tokens == []
    assert all(frame.active_gloss is None for frame in plan.frames)
    stream = StreamingClauseBuffer(source_lang="hin_Deva", prefer_neural=False)
    result = stream.push(source + "।", timestamp=0)
    assert result.emitted[0].gloss_tokens == []
    assert result.emitted[0].english_text == ""


def test_unknown_english_word_does_not_generate_fake_fingerspelling() -> None:
    lex = Lexicon(auto_discover=False)
    assert lex.sample_pose("QUANTUM", 0.2).to_dict() == NEUTRAL_IDLE_POSE.to_dict()
    plan = build_plan("Quantum", lexicon=lex, prefer_neural=False)
    assert plan.cues[0].gloss_tokens[0].pose_source == "fingerspell_placeholder"
    assert any("text-only" in warning for warning in plan.warnings)
    assert all(f.pose.right_hand_curls == NEUTRAL_IDLE_POSE.right_hand_curls for f in plan.frames)


def test_regressing_stream_timestamp_cannot_extend_buffer_window() -> None:
    stream = StreamingClauseBuffer(prefer_neural=False, max_buffer_sec=1)
    stream.push("Hello", timestamp=3)
    assert stream.push("Hello world", timestamp=2).buffer_age_sec >= 0
    assert stream.push("Hello world", timestamp=4.2).emitted
    with pytest.raises(ValueError, match="finite"):
        stream.push("test", timestamp=float("nan"))


def test_commercial_server_refuses_research_override(tmp_path: Path) -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from isl_caption.api import create_app

    path = manifest(tmp_path, [{
        "gloss": "QUANTUM", "license": "CC BY-NC 4.0",
        "keyframes": [{"t": 0, "pose": NEUTRAL_IDLE_POSE.to_dict()}],
    }])
    client = TestClient(create_app(lexicon_manifest=path))
    for endpoint in ("/api/plan", "/api/translate", "/api/stream-chunk"):
        request = {"text": "Quantum.", "allow_non_commercial": True, "prefer_neural": False}
        if endpoint == "/api/stream-chunk":
            request["session_id"] = client.post("/api/stream-session").json()["session_id"]
        assert client.post(endpoint, json=request).status_code == 400

    research = TestClient(create_app(lexicon_manifest=path, allow_non_commercial=True))
    result = research.post("/api/translate", json={"text": "Quantum.", "prefer_neural": False})
    assert result.status_code == 200
    assert result.json()["cues"][0]["gloss_tokens"][0]["pose_source"] == "lexicon"
    assert research.get("/api/lexicon/QUANTUM").json()["commercial_safe"] is False


def test_source_import_rejects_cross_label_duplicate_before_writes(tmp_path: Path) -> None:
    root = tmp_path / "input"
    one = root / "Hello" / "one.mp4"
    two = root / "Goodbye" / "two.mp4"
    for source in (one, two):
        source.parent.mkdir(parents=True)
        source.write_bytes(b"same test fixture bytes")
    output = tmp_path / "output"
    script = Path(__file__).resolve().parents[3] / "scripts" / "import_include_poses.py"
    run = subprocess.run([sys.executable, str(script), "--input", str(root), "--output", str(output),
                          "--dry-run"], capture_output=True, text=True)
    assert run.returncode == 2
    assert "Conflicting glosses" in run.stderr
    assert not output.exists()


def test_source_import_rejects_symlink_escape(tmp_path: Path) -> None:
    root = tmp_path / "input"
    root.mkdir()
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"outside")
    (root / "escape.mp4").symlink_to(outside)
    script = Path(__file__).resolve().parents[3] / "scripts" / "import_include_poses.py"
    run = subprocess.run([sys.executable, str(script), "--input", str(root), "--dry-run"], capture_output=True, text=True)
    assert run.returncode == 2
    assert "outside input directory" in run.stderr

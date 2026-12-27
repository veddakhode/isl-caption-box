"""Focused unit tests for Lexicon lazy loading and multi-word bigram gloss matching."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

from isl_caption.gloss import gloss_cue
from isl_caption.lexicon import Lexicon, NEUTRAL_IDLE_POSE


def _write_minimal_pose_json(path: Path) -> None:
    payload = {
        "keyframes": [
            {"t": 0.0, "pose": NEUTRAL_IDLE_POSE.to_dict()},
            {"t": 1.0, "pose": NEUTRAL_IDLE_POSE.to_dict()},
        ]
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def test_lexicon_lazy_loads_and_caches_pose_keyframes(tmp_path: Path) -> None:
    pose_file = tmp_path / "hello.json"
    _write_minimal_pose_json(pose_file)

    manifest_file = tmp_path / "manifest.json"
    manifest_file.write_text(
        json.dumps(
            {
                "source_dataset": "unit_test",
                "license": "CC BY 4.0",
                "entries": [
                    {
                        "gloss": "HELLO",
                        "pose_path": str(pose_file),
                        "license": "CC BY 4.0",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    lexicon = Lexicon(manifest_path=manifest_file, auto_discover=False)
    entry = lexicon.local_entries["HELLO"]

    # Right after init, keyframes must be empty (lazy loading).
    assert entry.keyframes == []
    assert entry.pose_path == str(pose_file)

    # First get_entry loads keyframes from disk.
    loaded = lexicon.get_entry("HELLO")
    assert loaded is entry
    assert len(entry.keyframes) == 2

    # Subsequent calls return cached keyframes without re-reading disk.
    with patch("isl_caption.pose_io.load_pose_file") as mock_load:
        cached = lexicon.get_entry("HELLO")
        assert cached is entry
        mock_load.assert_not_called()


def test_gloss_cue_matches_multiword_bigrams_with_time_fronting(tmp_path: Path) -> None:
    good_evening_pose = tmp_path / "good_evening.json"
    thank_you_pose = tmp_path / "thank_you.json"
    _write_minimal_pose_json(good_evening_pose)
    _write_minimal_pose_json(thank_you_pose)

    manifest_file = tmp_path / "manifest.json"
    manifest_file.write_text(
        json.dumps(
            {
                "source_dataset": "unit_test",
                "license": "CC BY 4.0",
                "entries": [
                    {"gloss": "GOOD_EVENING", "pose_path": str(good_evening_pose)},
                    {"gloss": "THANK_YOU", "pose_path": str(thank_you_pose)},
                ],
            }
        ),
        encoding="utf-8",
    )

    lexicon = Lexicon(manifest_path=manifest_file, auto_discover=False)
    result = gloss_cue("Good evening! Thank you!", lexicon=lexicon)

    assert [(t.gloss, t.pose_source) for t in result.tokens] == [
        ("GOOD_EVENING", "lexicon"),
        ("THANK_YOU", "lexicon"),
    ]

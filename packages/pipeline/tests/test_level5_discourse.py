"""Tests for Level-5 ISL Discourse, Spatial Loci, Role-Shift, ARKit Descriptors & Dialect scaffold."""

from __future__ import annotations

import json

import pytest

from isl_caption.discourse import (
    ARKIT_52_BLENDSHAPES,
    CANONICAL_LOCI,
    DIALECT_REGISTRY,
    DIRECTIONAL_VERBS,
    SCAFFOLD_STATUS,
    DiscourseStateTracker,
    GazeEvent,
    LocusCoord,
    MouthingEvent,
    RoleShiftSpan,
    annotate_discourse,
    list_dialects,
    resolve_dialect,
)
from isl_caption.schema import GlossToken


def test_canonical_loci_and_arkit52_constants() -> None:
    assert set(CANONICAL_LOCI.keys()) == {
        "left_locus",
        "right_locus",
        "neutral_front",
        "past_behind",
        "future_ahead",
    }
    assert len(ARKIT_52_BLENDSHAPES) == 52
    for name in (
        "jawOpen",
        "mouthFunnel",
        "mouthPucker",
        "eyeLookOutLeft",
        "browInnerUp",
        "browDownLeft",
    ):
        assert name in ARKIT_52_BLENDSHAPES
    assert DIRECTIONAL_VERBS == {"GIVE", "TELL", "ASK", "SHOW", "HELP", "SEND"}

    coord = LocusCoord(name="left_locus", x=-0.32, y=0.05, z=0.32, description="left")
    assert coord.to_dict() == {
        "name": "left_locus",
        "x": -0.32,
        "y": 0.05,
        "z": 0.32,
        "description": "left",
    }


def test_locus_persistence_and_time_anchors_across_turns() -> None:
    tracker = DiscourseStateTracker()

    # Turn 1 introduces past/future anchors and two referents.
    first = annotate_discourse(
        ["YESTERDAY", "TEACHER", "STUDENT", "TOMORROW"],
        tracker=tracker,
    )
    ref_map = {r["label"]: r for r in first["referents"]}
    assert ref_map["YESTERDAY"]["locus_name"] == "past_behind"
    assert ref_map["TOMORROW"]["locus_name"] == "future_ahead"
    assert ref_map["TEACHER"]["locus_name"] == "left_locus"
    assert ref_map["STUDENT"]["locus_name"] == "right_locus"
    teacher_coord = ref_map["TEACHER"]["locus"]
    student_coord = ref_map["STUDENT"]["locus"]

    # Turn 2 re-mentions TEACHER and STUDENT; coordinates must remain persistent.
    second = annotate_discourse(["TEACHER", "IX", "STUDENT"], tracker=tracker)
    ref_map_2 = {r["label"]: r for r in second["referents"]}
    assert ref_map_2["TEACHER"]["locus"] == teacher_coord
    assert ref_map_2["STUDENT"]["locus"] == student_coord
    assert ref_map_2["TEACHER"]["reference_count"] == 3  # Turn 1 TEACHER + Turn 2 TEACHER + Turn 2 IX
    assert ref_map_2["STUDENT"]["reference_count"] == 2

    # IX resolves to the most recently active third-person referent (TEACHER right before IX).
    assert len(second["ix_resolutions"]) == 1
    ix_res = second["ix_resolutions"][0]
    assert ix_res["resolved_label"] == "TEACHER"
    assert ix_res["locus_name"] == "left_locus"

    # Reset clears state completely.
    tracker.reset()
    snap = tracker.to_dict()
    assert snap["referents"] == []
    assert snap["ix_resolutions"] == []
    assert snap["directional_verbs"] == []
    assert snap["token_cursor"] == 0


def test_ix_explicit_locus_resolution() -> None:
    res = annotate_discourse(["TEACHER", "STUDENT", "IX-L", "IX-R", "IX-1", "IX-2"])
    ix = res["ix_resolutions"]
    assert [entry["token"] for entry in ix] == ["IX-L", "IX-R", "IX-1", "IX-2"]
    assert ix[0]["resolved_label"] == "TEACHER"
    assert ix[0]["locus_name"] == "left_locus"
    assert ix[1]["resolved_label"] == "STUDENT"
    assert ix[1]["locus_name"] == "right_locus"
    assert ix[2]["resolved_label"] == "I"
    assert ix[2]["locus_name"] == "neutral_front"
    assert ix[3]["resolved_label"] == "YOU"
    assert ix[3]["locus_name"] == "neutral_front"


def test_directional_verb_agreement_all_core_verbs() -> None:
    for verb in sorted(DIRECTIONAL_VERBS):
        out = annotate_discourse(["TEACHER", "STUDENT", "BOOK", verb])
        assert len(out["directional_verbs"]) == 1
        dv = out["directional_verbs"][0]
        assert dv["verb"] == verb
        assert dv["source_locus"] == "left_locus"
        assert dv["target_locus"] == "right_locus"
        assert dv["motion_vector"][0] > 0.0  # left (-x) -> right (+x)

    # First-person to active referent
    out_i = annotate_discourse(["I", "DOCTOR", "HELP"])
    dv_i = out_i["directional_verbs"][0]
    assert dv_i["source_locus"] == "neutral_front"
    assert dv_i["target_locus"] == "left_locus"

    # Active referent back to signer
    out_me = annotate_discourse(["DOCTOR", "ME", "TELL"])
    dv_me = out_me["directional_verbs"][0]
    assert dv_me["source_locus"] == "left_locus"
    assert dv_me["target_locus"] == "neutral_front"

    # Explicit directional verb affixes
    out_affix = annotate_discourse(["DOCTOR", "NURSE", "R-GIVE-L"])
    dv_affix = out_affix["directional_verbs"][0]
    assert dv_affix["verb"] == "GIVE"
    assert dv_affix["source_locus"] == "right_locus"
    assert dv_affix["target_locus"] == "left_locus"
    assert dv_affix["motion_vector"][0] < 0.0


def test_role_shift_detection_quote_and_explicit_tags() -> None:
    # Quoted speech via English source text + reporting verb
    quoted = annotate_discourse(
        ["TEACHER", "SAY", "BOOK", "OPEN"],
        english_text='The teacher said, "Open your book."',
    )
    assert len(quoted["role_shifts"]) == 1
    rs = quoted["role_shifts"][0]
    assert rs["role_label"] == "TEACHER"
    assert rs["shift_type"] == "quoted_speech"
    assert rs["source_locus"] == "left_locus"
    assert rs["torso_yaw_deg"] < 0.0
    assert rs["shoulder_shift_deg"] < 0.0
    assert rs["head_turn_deg"] < 0.0
    assert rs["eye_gaze_target"] == "right_locus"
    assert rs["text_excerpt"] == "Open your book."

    # Explicit [RS:ROLE] ... [/RS] markers in gloss stream
    explicit = annotate_discourse(
        ["TEACHER", "FRIEND", "[RS:FRIEND]", "HELLO", "HOW", "[/RS]"]
    )
    assert len(explicit["role_shifts"]) == 1
    rs_exp = explicit["role_shifts"][0]
    assert rs_exp["role_label"] == "FRIEND"
    assert rs_exp["shift_type"] == "constructed_action"
    assert rs_exp["source_locus"] == "right_locus"
    assert rs_exp["torso_yaw_deg"] > 0.0
    assert rs_exp["eye_gaze_target"] == "left_locus"
    assert rs_exp["detection_method"] == "explicit_rs_tag"

    # Direct RoleShiftSpan serialization
    span_obj = RoleShiftSpan(
        span_id="rs_test",
        start_index=0,
        end_index=2,
        role_label="DOCTOR",
        shift_type="constructed_action",
        torso_yaw_deg=-12.5,
        shoulder_shift_deg=-8.0,
        head_turn_deg=-15.0,
        eye_gaze_target="right_locus",
        source_locus="left_locus",
        detection_method="manual",
    )
    assert span_obj.to_dict()["torso_yaw_deg"] == -12.5


def test_mouthing_and_gaze_arkit52_structural_descriptors() -> None:
    out = annotate_discourse(["TEACHER", "BOOK", "IX", "WHO"])
    assert len(out["mouthing_events"]) == 4
    for m in out["mouthing_events"]:
        assert m["descriptor_kind"] == "structural_descriptor"
        assert m["is_trained_model"] is False
        assert "not a trained" in m["note"].lower()
        for k, v in m["blendshapes"].items():
            assert k in ARKIT_52_BLENDSHAPES
            assert 0.0 <= v <= 1.0

    assert len(out["gaze_events"]) >= 2
    for g in out["gaze_events"]:
        assert g["descriptor_kind"] == "structural_descriptor"
        assert g["is_trained_model"] is False
        for k, v in g["blendshapes"].items():
            assert k in ARKIT_52_BLENDSHAPES
            assert 0.0 <= v <= 1.0

    # Reject unknown blendshape names or out-of-range weights.
    with pytest.raises(ValueError, match="Unknown ARKit 52 blendshape"):
        MouthingEvent(token_index=0, gloss="BOOK", mouth_pattern="test", blendshapes={"notARealShape": 0.5})
    with pytest.raises(ValueError, match=r"\[0\.0, 1\.0\]"):
        GazeEvent(
            start_index=0,
            end_index=0,
            target_locus="left_locus",
            reason="test",
            blendshapes={"eyeLookOutLeft": 1.5},
        )


def test_dialect_registry_and_transparent_fallback() -> None:
    expected_ids = {
        "pan_india_standard",
        "north_delhi",
        "west_mumbai",
        "south_chennai",
        "east_kolkata",
    }
    assert set(DIALECT_REGISTRY.keys()) == expected_ids
    listed = list_dialects()
    assert len(listed) == 5
    for profile in listed:
        assert profile["status"] == SCAFFOLD_STATUS
        assert profile["verified_vocabulary_count"] == 0
        assert profile["sign_overrides"] == {}

    base = resolve_dialect("pan_india_standard")
    assert base["requested_dialect"] == "pan_india_standard"
    assert base["resolved_dialect"] == "pan_india_standard"
    assert base["fallback_used"] is False
    assert base["status"] == "scaffold_unverified"

    for regional in ("north_delhi", "west_mumbai", "south_chennai", "east_kolkata"):
        resolved = resolve_dialect(regional)
        assert resolved["requested_dialect"] == regional
        assert resolved["resolved_dialect"] == "pan_india_standard"
        assert resolved["fallback_used"] is True
        assert resolved["status"] == "scaffold_unverified"
        assert resolved["fallback_reason"] is not None

    unknown = resolve_dialect("unknown_dialect_xyz")
    assert unknown["requested_dialect"] == "unknown_dialect_xyz"
    assert unknown["resolved_dialect"] == "pan_india_standard"
    assert unknown["fallback_used"] is True
    assert unknown["status"] == "scaffold_unverified"


def test_accepts_glosstoken_dicts_empty_and_json_serializable() -> None:
    tokens = [
        GlossToken(
            gloss="YESTERDAY",
            token_type="time",
            source_word="yesterday",
            start_sec=0.0,
            end_sec=0.5,
            pose_source="lexicon",
        ),
        {"gloss": "TEACHER", "token_type": "topic"},
        "STUDENT",
        "GIVE",
    ]
    out = annotate_discourse(
        tokens,
        english_text='Yesterday the teacher told the student to give it.',
        dialect="south_chennai",
    )
    encoded = json.dumps(out)
    decoded = json.loads(encoded)
    assert decoded["status"] == "scaffold_unverified"
    assert decoded["dialect"]["fallback_used"] is True
    assert decoded["dialect"]["resolved_dialect"] == "pan_india_standard"
    assert decoded["directional_verbs"][0]["source_locus"] == "left_locus"
    assert decoded["directional_verbs"][0]["target_locus"] == "right_locus"

    empty = annotate_discourse([])
    assert json.loads(json.dumps(empty))["tokens"] == []
    assert empty["referents"] == []
    assert empty["role_shifts"] == []

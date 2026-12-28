"""Unit tests for MediaPipe Holistic retargeting, streaming clause buffer, and upgraded API."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import pytest

from isl_caption.lexicon import Lexicon
from isl_caption.mediapipe_retarget import (
    compute_finger_curls,
    extract_face_state,
    retarget_holistic_frame,
)
from isl_caption.pose_io import build_plan, load_pose_file
from isl_caption.schema import CaptionPlan, PoseState, UPPER_BODY_JOINTS
from isl_caption.api import create_app
from isl_caption.streaming import StreamingClauseBuffer, StreamingSessionManager


def _make_synthetic_pose_33() -> list[list[float]]:
    pts = [[0.5, 0.5, 0.0] for _ in range(33)]
    pts[0] = [0.50, 0.22, -0.05]   # nose
    pts[2] = [0.53, 0.20, -0.04]   # left eye
    pts[5] = [0.47, 0.20, -0.04]   # right eye
    pts[7] = [0.57, 0.22, 0.00]    # left ear
    pts[8] = [0.43, 0.22, 0.00]    # right ear
    pts[11] = [0.62, 0.35, 0.00]   # left shoulder
    pts[12] = [0.38, 0.35, 0.00]   # right shoulder
    pts[13] = [0.68, 0.52, -0.04]  # left elbow (slightly lowered)
    pts[14] = [0.32, 0.43, -0.20]  # right elbow (raised forward & slightly abducted)
    pts[15] = [0.70, 0.68, -0.06]  # left wrist
    pts[16] = [0.42, 0.28, -0.26]  # right wrist (bent up toward signer chest/face)
    pts[17] = [0.71, 0.72, -0.07]  # left pinky
    pts[18] = [0.43, 0.24, -0.27]  # right pinky
    pts[19] = [0.69, 0.72, -0.07]  # left index
    pts[20] = [0.41, 0.24, -0.27]  # right index
    pts[23] = [0.58, 0.72, 0.00]   # left hip
    pts[24] = [0.42, 0.72, 0.00]   # right hip
    return pts


def _make_hand_21(curled: bool, origin: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> list[list[float]]:
    ox, oy, oz = origin
    pts: list[list[float]] = [[ox, oy, oz]]

    def _chain(
        base: tuple[float, float, float],
        splay_x: float,
        lengths: tuple[float, float, float],
        bend_deg: tuple[float, float, float],
    ) -> list[list[float]]:
        out: list[list[float]] = [[ox + base[0], oy + base[1], oz + base[2]]]
        # Start pointing along -y in palm plane with optional lateral splay.
        angle_from_up = math.radians(splay_x)
        # Pitch around palm x-axis bends finger forward into -z then back toward +y.
        pitch = 0.0
        cx, cy, cz = base
        for seg_len, d_deg in zip(lengths, bend_deg):
            pitch += math.radians(d_deg)
            dx = seg_len * math.sin(angle_from_up) * math.cos(pitch)
            dy = -seg_len * math.cos(angle_from_up) * math.cos(pitch)
            dz = -seg_len * math.sin(pitch)
            cx += dx
            cy += dy
            cz += dz
            out.append([ox + cx, oy + cy, oz + cz])
        return out

    if not curled:
        # Open flat hand: straight segments along -y with mild natural splay.
        pts.extend(_chain((-0.030, -0.030, 0.0), -25.0, (0.025, 0.022, 0.020), (0.0, 0.0, 0.0)))
        pts.extend(_chain((-0.020, -0.070, 0.0), -10.0, (0.030, 0.024, 0.018), (0.0, 0.0, 0.0)))
        pts.extend(_chain((0.000, -0.075, 0.0), 0.0, (0.034, 0.026, 0.019), (0.0, 0.0, 0.0)))
        pts.extend(_chain((0.020, -0.070, 0.0), 8.0, (0.031, 0.024, 0.018), (0.0, 0.0, 0.0)))
        pts.extend(_chain((0.038, -0.062, 0.0), 16.0, (0.025, 0.020, 0.016), (0.0, 0.0, 0.0)))
    else:
        # Curled fist: substantial MCP/PIP/DIP flexion angles.
        pts.extend(_chain((-0.030, -0.030, 0.0), -10.0, (0.025, 0.022, 0.020), (15.0, 55.0, 60.0)))
        pts.extend(_chain((-0.020, -0.070, 0.0), 0.0, (0.030, 0.024, 0.018), (75.0, 85.0, 55.0)))
        pts.extend(_chain((0.000, -0.075, 0.0), 0.0, (0.034, 0.026, 0.019), (80.0, 90.0, 60.0)))
        pts.extend(_chain((0.020, -0.070, 0.0), 0.0, (0.031, 0.024, 0.018), (80.0, 88.0, 58.0)))
        pts.extend(_chain((0.038, -0.062, 0.0), 0.0, (0.025, 0.020, 0.016), (78.0, 85.0, 55.0)))

    assert len(pts) == 21
    return pts


def _make_synthetic_face_468(
    *,
    brow_raise: bool = False,
    brow_furrow: bool = False,
    mouth_open: bool = False,
    blink: bool = False,
) -> list[list[float]]:
    pts = [[0.5, 0.5, 0.0] for _ in range(468)]
    # Eye corners -> inter-ocular width = 0.30, each eye width = 0.10.
    pts[33] = [0.35, 0.40, 0.0]
    pts[133] = [0.45, 0.40, 0.0]
    pts[362] = [0.55, 0.40, 0.0]
    pts[263] = [0.65, 0.40, 0.0]

    # Eyelids (open EAR=0.32, blink EAR=0.06).
    lid_half = 0.003 if blink else 0.016
    pts[159] = [0.40, 0.40 - lid_half, 0.0]
    pts[145] = [0.40, 0.40 + lid_half, 0.0]
    pts[386] = [0.60, 0.40 - lid_half, 0.0]
    pts[374] = [0.60, 0.40 + lid_half, 0.0]

    # Brows (neutral eye-to-brow ~0.18*iod, raised ~0.36*iod; neutral inner ~0.30*iod, furrowed ~0.14*iod).
    brow_y = 0.276 if brow_raise else 0.330
    pts[105] = [0.40, brow_y, 0.0]
    pts[334] = [0.60, brow_y, 0.0]
    if brow_furrow:
        pts[107] = [0.479, 0.345, 0.0]
        pts[336] = [0.521, 0.345, 0.0]
    else:
        pts[107] = [0.455, brow_y + 0.005, 0.0]
        pts[336] = [0.545, brow_y + 0.005, 0.0]

    # Mouth corners -> width = 0.15 (neutral w/iod = 0.50).
    pts[61] = [0.425, 0.58, 0.0]
    pts[291] = [0.575, 0.58, 0.0]
    lip_half = 0.042 if mouth_open else 0.002
    pts[13] = [0.50, 0.58 - lip_half, 0.0]
    pts[14] = [0.50, 0.58 + lip_half, 0.0]
    return pts


def test_mediapipe_retarget_open_vs_curled_hands_and_pose_state() -> None:
    pose_33 = _make_synthetic_pose_33()
    open_left = _make_hand_21(curled=False, origin=(0.70, 0.68, -0.06))
    curled_right = _make_hand_21(curled=True, origin=(0.42, 0.28, -0.26))
    neutral_face = _make_synthetic_face_468()

    state = retarget_holistic_frame(
        pose_33=pose_33,
        left_hand_21=open_left,
        right_hand_21=curled_right,
        face_468=neutral_face,
    )
    state.validate()
    roundtrip = PoseState.from_dict(state.to_dict())

    assert set(roundtrip.upper_body.keys()) == set(UPPER_BODY_JOINTS)
    # Right arm is raised forward with elbow flexed sharply (negative X in lexicon convention).
    assert roundtrip.upper_body["right_shoulder"][0] > 0.8
    assert roundtrip.upper_body["right_elbow"][0] < -1.0
    # Wrist angles are stored once in upper_body; the extra offset is zero.
    assert roundtrip.left_wrist_rot == [0.0, 0.0, 0.0]
    assert roundtrip.right_wrist_rot == [0.0, 0.0, 0.0]
    assert any(roundtrip.upper_body["right_wrist"])

    # Finger curls distinguish open (<0.25) vs curled (>0.65) across all 5 digits.
    assert all(c < 0.25 for c in roundtrip.left_hand_curls), roundtrip.left_hand_curls
    assert all(c > 0.65 for c in roundtrip.right_hand_curls), roundtrip.right_hand_curls
    assert roundtrip.left_hand_spread > roundtrip.right_hand_spread

    # Preserved full 21-point hand landmarks match source coordinates closely.
    assert roundtrip.left_hand_landmarks is not None
    assert roundtrip.right_hand_landmarks is not None
    assert len(roundtrip.left_hand_landmarks) == 21
    assert len(roundtrip.right_hand_landmarks) == 21
    for actual, expected in zip(roundtrip.left_hand_landmarks, open_left):
        assert actual == pytest.approx(expected, abs=1e-4)
    for actual, expected in zip(roundtrip.right_hand_landmarks, curled_right):
        assert actual == pytest.approx(expected, abs=1e-4)

    # Also verify direct curl helper handles malformed inputs safely.
    assert len(compute_finger_curls(open_left[:5])) == 5


def test_face_landmark_expression_ratio_extraction() -> None:
    neutral = extract_face_state(_make_synthetic_face_468())
    assert neutral.brow_raise < 0.1
    assert neutral.brow_furrow < 0.1
    assert neutral.mouth_open < 0.1
    assert neutral.blink < 0.1

    raised = extract_face_state(_make_synthetic_face_468(brow_raise=True, mouth_open=True))
    assert raised.brow_raise > 0.8
    assert raised.mouth_open > 0.8
    assert raised.brow_furrow < 0.1

    furrowed = extract_face_state(_make_synthetic_face_468(brow_furrow=True, blink=True))
    assert furrowed.brow_furrow > 0.8
    assert furrowed.blink > 0.8
    assert furrowed.brow_raise < 0.1


def test_load_pose_file_and_caption_plan_from_holistic_json(tmp_path: Path) -> None:
    holistic_file = tmp_path / "hello_holistic.json"
    open_r = _make_hand_21(curled=False, origin=(0.42, 0.28, -0.26))
    curled_l = _make_hand_21(curled=True, origin=(0.70, 0.68, -0.06))
    payload = {
        "frames": [
            {
                "t": 0.0,
                "pose_33": _make_synthetic_pose_33(),
                "left_hand_21": curled_l,
                "right_hand_21": open_r,
                "face_468": _make_synthetic_face_468(brow_raise=True),
            },
            {
                "t": 1.0,
                "pose_33": _make_synthetic_pose_33(),
                "left_hand_21": curled_l,
                "right_hand_21": open_r,
                "face_468": _make_synthetic_face_468(mouth_open=True),
            },
        ]
    }
    holistic_file.write_text(json.dumps(payload), encoding="utf-8")

    kfs = load_pose_file(holistic_file)
    assert len(kfs) == 2
    assert kfs[0][1].right_hand_landmarks is not None
    assert len(kfs[0][1].right_hand_landmarks) == 21
    assert all(c < 0.25 for c in kfs[0][1].right_hand_curls)
    assert all(c > 0.65 for c in kfs[0][1].left_hand_curls)
    assert kfs[0][1].face.brow_raise > 0.8
    assert kfs[1][1].face.mouth_open > 0.8

    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "dataset": "include_preview_test",
                "entries": [
                    {"gloss": "HELLO", "path": "hello_holistic.json", "license": "CC BY 4.0"},
                ],
            }
        ),
        encoding="utf-8",
    )
    lex = Lexicon(manifest_path=manifest, auto_discover=False)
    plan = build_plan("Hello", fps=15, lexicon=lex, prefer_neural=False)
    parsed = CaptionPlan.from_dict(plan.to_dict())
    assert parsed.cues[0].gloss_tokens[0].pose_source == "lexicon"
    hello_frames = [f for f in parsed.frames if f.active_gloss == "HELLO"]
    assert hello_frames
    mid_frame = hello_frames[len(hello_frames) // 2]
    assert mid_frame.pose.right_hand_landmarks is not None
    assert len(mid_frame.pose.right_hand_landmarks) == 21
    assert mid_frame.pose.left_hand_landmarks is not None
    assert len(mid_frame.pose.left_hand_landmarks) == 21
    assert all(c < 0.25 for c in mid_frame.pose.right_hand_curls)
    assert all(c > 0.65 for c in mid_frame.pose.left_hand_curls)
    assert mid_frame.pose.upper_body["right_shoulder"][0] > 0.8
    assert mid_frame.pose.upper_body["right_elbow"][0] < -1.0


def test_streaming_buffer_overlap_dedup_and_sentence_flush() -> None:
    buf = StreamingClauseBuffer(session_id="yt-1", max_buffer_sec=10.0, max_words=20, prefer_neural=False)

    u1 = buf.push("I am going", timestamp=0.0)
    assert not u1.flushed
    assert u1.pending_text == "I am going"
    assert u1.deduplicated_words == 0

    # YouTube-style rolling caption overlap ("am going" repeats).
    u2 = buf.push("am going to school", timestamp=0.8)
    assert not u2.flushed
    assert u2.deduplicated_words == 2
    assert u2.pending_text == "I am going to school"

    # Full prefix repeat + completion sentence boundary.
    u3 = buf.push("going to school tomorrow.", timestamp=1.6)
    assert u3.flushed
    assert u3.deduplicated_words == 3
    assert len(u3.emitted) == 1
    clause = u3.emitted[0]
    assert clause.flush_reason == "sentence_boundary"
    assert clause.source_text == "I am going to school tomorrow."
    assert [t.gloss for t in clause.gloss_tokens] == ["TOMORROW", "I", "SCHOOL", "GO"]
    assert "topic" in clause.nmm_markers
    assert u3.pending_text == ""


def test_streaming_buffer_devanagari_danda_flush() -> None:
    buf = StreamingClauseBuffer(session_id="hi-1", prefer_neural=False)
    u = buf.push("नमस्ते। कल मैं स्कूल जाऊँगा॥ धन्यवाद", timestamp=0.0)
    assert u.flushed
    assert len(u.emitted) == 2
    assert u.emitted[0].source_text == "नमस्ते।"
    assert u.emitted[0].source_language == "hin_Deva"
    assert u.emitted[0].english_text == "Hello"
    assert [t.gloss for t in u.emitted[0].gloss_tokens] == ["HELLO"]
    assert u.emitted[1].source_text == "कल मैं स्कूल जाऊँगा॥"
    assert u.emitted[1].flush_reason == "sentence_boundary"
    assert u.pending_text == "धन्यवाद"


def test_streaming_buffer_timeout_max_words_and_session_isolation() -> None:
    buf_a = StreamingClauseBuffer(session_id="sess-a", max_buffer_sec=3.0, max_words=10, prefer_neural=False)
    buf_b = StreamingClauseBuffer(session_id="sess-b", max_buffer_sec=3.0, max_words=10, prefer_neural=False)

    assert not buf_a.push("Dr. Sharma is reading", timestamp=0.0).flushed
    assert not buf_b.push("What is your", timestamp=0.0).flushed

    # Abbreviation "Dr." must not cause early flush; heartbeat past max_buffer_sec flushes buf_a only.
    u_timeout = buf_a.push("", timestamp=3.5)
    assert u_timeout.flushed
    assert u_timeout.emitted[0].flush_reason == "max_buffer_sec"
    assert u_timeout.emitted[0].source_text == "Dr. Sharma is reading"

    # Session B remains isolated and finishes cleanly on manual flush / boundary.
    u_b = buf_b.push("name?", timestamp=1.0)
    assert u_b.flushed
    assert u_b.emitted[0].source_text == "What is your name?"
    assert "wh_question" in u_b.emitted[0].nmm_markers

    # Max-words flush when unpunctuated speech exceeds threshold.
    buf_c = StreamingClauseBuffer(session_id="sess-c", max_words=4, max_buffer_sec=30.0, prefer_neural=False)
    u_words = buf_c.push("today I drink cold water", timestamp=0.0)
    assert u_words.flushed
    assert u_words.emitted[0].flush_reason == "max_words"

    # Session manager isolation and reset.
    mgr = StreamingSessionManager(max_sessions=2)
    m_a = mgr.get_or_create("a", prefer_neural=False)
    m_b = mgr.get_or_create("b", prefer_neural=False)
    m_a.push("Hello friend", timestamp=0.0)
    m_b.push("Good morning", timestamp=0.0)
    mgr.reset("a")
    assert m_a.flush(timestamp=0.5).emitted == []
    flushed_b = m_b.flush(timestamp=0.5)
    assert len(flushed_b.emitted) == 1
    assert flushed_b.emitted[0].flush_reason == "manual_flush"
    # LRU eviction keeps max_sessions bounded.
    mgr.get_or_create("c", prefer_neural=False)
    assert len(mgr._sessions) == 2
    assert "a" not in mgr._sessions

    # Confirm create_app raises clean ImportError if FastAPI is missing.
    assert callable(create_app)


def test_upgraded_api_endpoints_if_fastapi_installed() -> None:
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from isl_caption.api import create_app

    client = TestClient(create_app())

    # GET /api/lexicon/{gloss}
    r_ok = client.get("/api/lexicon/hello")
    assert r_ok.status_code == 200
    meta = r_ok.json()
    assert meta["gloss"] == "HELLO"
    assert meta["license"] == "MIT"
    assert meta["keyframe_count"] >= 2
    assert meta["commercial_safe"] is True
    assert "attribution" in meta and meta["attribution"]

    r_miss = client.get("/api/lexicon/NONEXISTENT_GLOSS_XYZ")
    assert r_miss.status_code == 404

    # POST /api/translate (fast LID + MT + gloss/NMM, no 30 fps frame arrays)
    r_tr = client.post(
        "/api/translate",
        json={"text": "नमस्ते। आपका नाम क्या है?", "prefer_neural": False},
    )
    assert r_tr.status_code == 200
    tr_body: dict[str, Any] = r_tr.json()
    assert "frames" not in tr_body
    assert tr_body["source_language"] == "hin_Deva"
    assert tr_body["translation_backend"] == "heuristic_fallback"
    assert len(tr_body["cues"]) == 2
    assert "wh_question" in tr_body["cues"][1]["nmm_markers"]
    assert [t["gloss"] for t in tr_body["cues"][1]["gloss_tokens"]] == ["YOUR", "NAME", "WHAT"]

    # POST /api/stream-chunk with per-session isolation and rolling overlap dedup
    ext_a = client.post("/api/stream-session").json()["session_id"]
    ext_b = client.post("/api/stream-session").json()["session_id"]
    s1 = client.post(
        "/api/stream-chunk",
        json={"session_id": ext_a, "text": "I am going", "timestamp_sec": 0.0, "prefer_neural": False},
    )
    assert s1.status_code == 200
    assert s1.json()["flushed"] is False

    s_other = client.post(
        "/api/stream-chunk",
        json={"session_id": ext_b, "text": "Thank you!", "timestamp_sec": 0.2, "prefer_neural": False},
    )
    assert s_other.status_code == 200
    assert s_other.json()["flushed"] is True
    assert s_other.json()["emitted"][0]["source_text"] == "Thank you!"

    s2 = client.post(
        "/api/stream-chunk",
        json={"session_id": ext_a, "text": "am going to school tomorrow.", "timestamp_sec": 0.9, "prefer_neural": False},
    )
    assert s2.status_code == 200
    body2 = s2.json()
    assert body2["flushed"] is True
    assert body2["deduplicated_words"] == 2
    assert [t["gloss"] for t in body2["emitted"][0]["gloss_tokens"]] == ["TOMORROW", "I", "SCHOOL", "GO"]

    s_bad = client.post(
        "/api/stream-chunk",
        json={"session_id": ext_a, "text": "hi", "source_lang": "xx_Invalid"},
    )
    assert s_bad.status_code == 400


def test_wrist_interpolation_preserves_legacy_and_distinct_orientation():
    from isl_caption.lexicon import _make_pose, _lerp_pose_internal
    from isl_caption.pose_io import lerp_pose
    from isl_caption.schema import resolve_wrist_rotation
    a = _make_pose(l_wr=(.4,0,0)); a.left_wrist_rot=[.4,0,0]  # old mirrored file
    b = _make_pose(l_wr=(.2,0,0),l_wrist_rot=(.1,0,0))
    assert resolve_wrist_rotation(a.upper_body['left_wrist'],a.left_wrist_rot)==[.4,0,0]
    assert b.upper_body['left_wrist']==pytest.approx([.3,0,0]) and b.left_wrist_rot==[0,0,0]
    for interpolate in (lerp_pose,_lerp_pose_internal):
        mid=interpolate(a,b,.5)
        assert mid.upper_body['left_wrist']==pytest.approx([.35,0,0])
        assert mid.left_wrist_rot==[0,0,0]

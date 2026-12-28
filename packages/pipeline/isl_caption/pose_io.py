"""Pose interpolation, NMM facial/head animation, .pose loading, and CaptionPlan builder."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Sequence

from .gloss import gloss_for_translation, pose_preview_warnings
from .lexicon import Lexicon, NEUTRAL_IDLE_POSE, _load_json_keyframes
from .mediapipe_retarget import (
    is_holistic_frame_dict,
    retarget_holistic_dict,
    retarget_holistic_frame,
    retarget_holistic_sequence,
)
from .schema import (
    CaptionPlan,
    Cue,
    FaceState,
    GlossToken,
    NMMTag,
    PoseFrame,
    PoseState,
    UPPER_BODY_JOINTS,
    clamp,
    resolve_wrist_rotation,
)
from .subtitles import parse_subtitles
from .translate import translate_texts


def ease_in_out_cubic(u: float) -> float:
    """Smooth cubic ease-in-out curve on [0, 1]."""
    x = clamp(u, 0.0, 1.0)
    if x < 0.5:
        return 4.0 * x * x * x
    return 1.0 - ((-2.0 * x + 2.0) ** 3) / 2.0


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def lerp_pose(p0: PoseState, p1: PoseState, t: float) -> PoseState:
    """Linearly interpolate two PoseState objects (handles optional 21x3 landmarks)."""
    u = clamp(t, 0.0, 1.0)
    upper = {
        joint: [lerp(p0.upper_body[joint][i], p1.upper_body[joint][i], u) for i in range(3)]
        for joint in UPPER_BODY_JOINTS
    }
    # Resolve legacy mirrored rotations before interpolation, then store once.
    for side in ("left", "right"):
        joint = f"{side}_wrist"
        a = resolve_wrist_rotation(p0.upper_body[joint], getattr(p0, f"{side}_wrist_rot"))
        b = resolve_wrist_rotation(p1.upper_body[joint], getattr(p1, f"{side}_wrist_rot"))
        upper[joint] = [lerp(a[i], b[i], u) for i in range(3)]
    if p0.left_hand_landmarks is not None and p1.left_hand_landmarks is not None:
        l_lm = [
            [lerp(p0.left_hand_landmarks[i][j], p1.left_hand_landmarks[i][j], u) for j in range(3)]
            for i in range(21)
        ]
    else:
        l_lm = p0.left_hand_landmarks if u < 0.5 else p1.left_hand_landmarks

    if p0.right_hand_landmarks is not None and p1.right_hand_landmarks is not None:
        r_lm = [
            [lerp(p0.right_hand_landmarks[i][j], p1.right_hand_landmarks[i][j], u) for j in range(3)]
            for i in range(21)
        ]
    else:
        r_lm = p0.right_hand_landmarks if u < 0.5 else p1.right_hand_landmarks

    return PoseState(
        upper_body=upper,
        left_hand_curls=[clamp(lerp(p0.left_hand_curls[i], p1.left_hand_curls[i], u), 0.0, 1.0) for i in range(5)],
        right_hand_curls=[clamp(lerp(p0.right_hand_curls[i], p1.right_hand_curls[i], u), 0.0, 1.0) for i in range(5)],
        left_hand_spread=clamp(lerp(p0.left_hand_spread, p1.left_hand_spread, u), 0.0, 1.0),
        right_hand_spread=clamp(lerp(p0.right_hand_spread, p1.right_hand_spread, u), 0.0, 1.0),
        left_wrist_rot=[0.0, 0.0, 0.0],
        right_wrist_rot=[0.0, 0.0, 0.0],
        left_hand_landmarks=l_lm,
        right_hand_landmarks=r_lm,
        face=FaceState(
            brow_raise=clamp(lerp(p0.face.brow_raise, p1.face.brow_raise, u), 0.0, 1.0),
            brow_furrow=clamp(lerp(p0.face.brow_furrow, p1.face.brow_furrow, u), 0.0, 1.0),
            blink=clamp(lerp(p0.face.blink, p1.face.blink, u), 0.0, 1.0),
            mouth_open=clamp(lerp(p0.face.mouth_open, p1.face.mouth_open, u), 0.0, 1.0),
            mouth_smile=clamp(lerp(p0.face.mouth_smile, p1.face.mouth_smile, u), 0.0, 1.0),
            head_nod=clamp(lerp(p0.face.head_nod, p1.face.head_nod, u), -1.0, 1.0),
            head_shake=clamp(lerp(p0.face.head_shake, p1.face.head_shake, u), -1.0, 1.0),
        ),
    )


def _copy_pose(pose: PoseState) -> PoseState:
    return PoseState(
        upper_body={joint: list(vals) for joint, vals in pose.upper_body.items()},
        left_hand_curls=list(pose.left_hand_curls),
        right_hand_curls=list(pose.right_hand_curls),
        left_hand_spread=pose.left_hand_spread,
        right_hand_spread=pose.right_hand_spread,
        left_wrist_rot=list(pose.left_wrist_rot),
        right_wrist_rot=list(pose.right_wrist_rot),
        left_hand_landmarks=(
            [list(pt) for pt in pose.left_hand_landmarks]
            if pose.left_hand_landmarks is not None
            else None
        ),
        right_hand_landmarks=(
            [list(pt) for pt in pose.right_hand_landmarks]
            if pose.right_hand_landmarks is not None
            else None
        ),
        face=FaceState(
            brow_raise=pose.face.brow_raise,
            brow_furrow=pose.face.brow_furrow,
            blink=pose.face.blink,
            mouth_open=pose.face.mouth_open,
            mouth_smile=pose.face.mouth_smile,
            head_nod=pose.face.head_nod,
            head_shake=pose.face.head_shake,
        ),
    )


def apply_nmm_and_idle(
    base_pose: PoseState,
    t: float,
    token_nmm: NMMTag,
    cue_nmm_markers: Sequence[NMMTag],
    *,
    in_cue: bool,
) -> PoseState:
    """Layer subtle breathing/blink animation and linguistic NMM face/head signals onto a pose."""
    pose = _copy_pose(base_pose)

    # Subtle breathing cycle (~0.22 Hz).
    breath = math.sin(2.0 * math.pi * 0.22 * t)
    pose.upper_body["spine"][0] += 0.018 * breath
    pose.upper_body["left_shoulder"][2] += 0.010 * breath
    pose.upper_body["right_shoulder"][2] -= 0.010 * breath

    # Periodic natural blink every 4.2s (smooth raised-cosine pulse lasting 0.18s).
    blink_period = 4.2
    phase = t % blink_period
    if 3.6 <= phase <= 3.78:
        b = (phase - 3.6) / 0.18
        blink_val = math.sin(math.pi * b) ** 2
        pose.face.blink = clamp(max(pose.face.blink, blink_val), 0.0, 1.0)

    if not in_cue:
        return pose

    active_tags: set[NMMTag] = set(cue_nmm_markers)
    active_tags.add(token_nmm)

    # Topic / fronted time: raised brows + gentle nod.
    if token_nmm == "topic":
        pose.face.brow_raise = clamp(max(pose.face.brow_raise, 0.65), 0.0, 1.0)
        pose.face.head_nod = clamp(pose.face.head_nod + 0.18, -1.0, 1.0)
        pose.upper_body["head"][0] += 0.04

    # Y/N question: sustained raised brows + slight forward lean/head tilt.
    if "yn_question" in active_tags or token_nmm == "yn_question":
        pose.face.brow_raise = clamp(max(pose.face.brow_raise, 0.78), 0.0, 1.0)
        pose.upper_body["head"][0] += 0.09
        pose.upper_body["neck"][0] += 0.05

    # WH question: furrowed brows + slight inquisitive tilt.
    if "wh_question" in active_tags or token_nmm == "wh_question":
        pose.face.brow_furrow = clamp(max(pose.face.brow_furrow, 0.80), 0.0, 1.0)
        pose.upper_body["head"][0] += 0.06
        pose.upper_body["head"][2] += 0.07

    # Negation: smooth sinusoidal headshake on negation token (or cue scope).
    if token_nmm == "negation" or "negation" in active_tags:
        shake_wave = math.sin(2.0 * math.pi * 2.4 * t)
        strength = 0.82 if token_nmm == "negation" else 0.42
        pose.face.head_shake = clamp(shake_wave * strength, -1.0, 1.0)
        pose.upper_body["head"][1] += 0.24 * shake_wave * strength
        pose.face.brow_furrow = clamp(max(pose.face.brow_furrow, 0.35 if token_nmm != "negation" else 0.50), 0.0, 1.0)

    return pose


def _load_holistic_json_if_applicable(pose_path: Path) -> list[tuple[float, PoseState]] | None:
    """Detect and retarget MediaPipe Holistic JSON files, or return None if not Holistic."""
    raw = json.loads(pose_path.read_text(encoding="utf-8"))
    if isinstance(raw, list) and raw and all(isinstance(item, dict) for item in raw):
        if any(is_holistic_frame_dict(item) for item in raw):
            return retarget_holistic_sequence(raw)
        return None
    if isinstance(raw, dict):
        if is_holistic_frame_dict(raw):
            state = retarget_holistic_dict(raw)
            return [(0.0, state), (1.0, state)]
        for seq_key in ("frames", "keyframes"):
            seq = raw.get(seq_key)
            if isinstance(seq, list) and seq and isinstance(seq[0], dict):
                if "pose" in seq[0] and is_holistic_frame_dict(seq[0]["pose"]):
                    normalized = [
                        {"t": item.get("t", idx / max(1, len(seq) - 1)), **item["pose"]}
                        for idx, item in enumerate(seq)
                        if isinstance(item, dict) and isinstance(item.get("pose"), dict)
                    ]
                    return retarget_holistic_sequence(normalized)
                if is_holistic_frame_dict(seq[0]):
                    return retarget_holistic_sequence(seq)
    return None


def load_pose_file(path: str | Path) -> list[tuple[float, PoseState]]:
    """Load keyframes from a JSON landmark/Holistic file or optional binary `.pose` file."""
    pose_path = Path(path)
    suffix = pose_path.suffix.lower()
    if suffix == ".json":
        holistic_kfs = _load_holistic_json_if_applicable(pose_path)
        if holistic_kfs is not None:
            return holistic_kfs
        return _load_json_keyframes(pose_path)
    if suffix != ".pose":
        raise ValueError(f"Unsupported pose file extension: {pose_path.suffix!r} (expected .pose or .json)")

    try:
        from pose_format import Pose  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "Reading binary .pose files requires the optional 'pose-format' package. "
            "Install with: pip install -e '.[pose]'"
        ) from exc

    with pose_path.open("rb") as fh:
        pose_obj = Pose.read(fh.read())

    data = pose_obj.body.data  # (frames, people, points, dims)
    frame_count = int(data.shape[0])
    if frame_count <= 0:
        raise ValueError(f"Binary .pose file contains no frames: {pose_path}")

    component_names = [c.name for c in pose_obj.header.components]
    offsets: dict[str, tuple[int, int]] = {}
    cursor = 0
    for comp in pose_obj.header.components:
        count = len(comp.points)
        offsets[comp.name] = (cursor, cursor + count)
        cursor += count

    def _extract_component(
        comp_name: str,
        frame_idx: int,
        *,
        expected: int,
        allow_more: bool = False,
    ) -> list[list[float]] | None:
        if not comp_name or comp_name not in offsets:
            return None
        start, end = offsets[comp_name]
        count = end - start
        if allow_more:
            if count < expected:
                return None
        elif count != expected:
            return None
        pts = data[frame_idx, 0, start:end]
        out: list[list[float]] = []
        for pt in pts:
            coords = [float(pt[0]), float(pt[1]), float(pt[2]) if len(pt) > 2 else 0.0]
            if not all(math.isfinite(c) for c in coords):
                return None
            out.append(coords)
        return out

    pose_comp = next((n for n in component_names if "POSE" in n.upper()), "")
    left_comp = next((n for n in component_names if "LEFT_HAND" in n.upper()), "")
    right_comp = next((n for n in component_names if "RIGHT_HAND" in n.upper()), "")
    face_comp = next((n for n in component_names if "FACE" in n.upper()), "")

    keyframes: list[tuple[float, PoseState]] = []
    for idx in range(frame_count):
        t_norm = 0.0 if frame_count == 1 else idx / float(frame_count - 1)
        pose_33 = _extract_component(pose_comp, idx, expected=33)
        left_21 = _extract_component(left_comp, idx, expected=21)
        right_21 = _extract_component(right_comp, idx, expected=21)
        face_468 = _extract_component(face_comp, idx, expected=468, allow_more=True)
        if pose_33 is None and left_21 is None and right_21 is None and face_468 is None:
            state = _copy_pose(NEUTRAL_IDLE_POSE)
        else:
            state = retarget_holistic_frame(
                pose_33=pose_33,
                left_hand_21=left_21,
                right_hand_21=right_21,
                face_468=face_468,
            )
        keyframes.append((t_norm, state))
    return keyframes


def _find_active_cue_and_token(
    t: float,
    cues: list[Cue],
) -> tuple[Cue | None, GlossToken | None, int | None]:
    for cue in cues:
        if cue.start_sec <= t <= cue.end_sec:
            if not cue.gloss_tokens:
                return cue, None, None
            for idx, tok in enumerate(cue.gloss_tokens):
                if tok.start_sec <= t <= tok.end_sec or (
                    idx == len(cue.gloss_tokens) - 1 and t >= tok.start_sec
                ):
                    return cue, tok, idx
            return cue, cue.gloss_tokens[0], 0
    return None, None, None


def _sample_cue_gap_pose(t: float, cues: list[Cue], lexicon: Lexicon, transition_sec: float = 0.25) -> PoseState:
    """Smoothly return to idle after a cue ends and anticipate into the next cue."""
    prev_cue: Cue | None = None
    next_cue: Cue | None = None
    for cue in cues:
        if cue.end_sec < t:
            prev_cue = cue
        elif cue.start_sec > t and next_cue is None:
            next_cue = cue
            break

    if prev_cue is not None and prev_cue.gloss_tokens and (t - prev_cue.end_sec) < transition_sec:
        last_tok = prev_cue.gloss_tokens[-1]
        end_pose = lexicon.sample_pose(last_tok.gloss, 1.0)
        u = ease_in_out_cubic((t - prev_cue.end_sec) / transition_sec)
        return lerp_pose(end_pose, NEUTRAL_IDLE_POSE, u)

    if next_cue is not None and next_cue.gloss_tokens and (next_cue.start_sec - t) < transition_sec:
        first_tok = next_cue.gloss_tokens[0]
        start_pose = lexicon.sample_pose(first_tok.gloss, 0.0)
        u = ease_in_out_cubic(1.0 - (next_cue.start_sec - t) / transition_sec)
        return lerp_pose(NEUTRAL_IDLE_POSE, start_pose, u)

    return NEUTRAL_IDLE_POSE


def _build_frames(cues: list[Cue], duration_sec: float, fps: int, lexicon: Lexicon) -> list[PoseFrame]:
    if duration_sec <= 0.0:
        idle = apply_nmm_and_idle(NEUTRAL_IDLE_POSE, 0.0, "neutral", ("neutral",), in_cue=False)
        return [PoseFrame(t=0.0, cue_id=None, active_gloss=None, active_token_type=None, pose=idle)]

    frame_count = max(1, math.ceil(duration_sec * fps) + 1)
    frames: list[PoseFrame] = []
    max_blend = 0.25
    gap_transition = 0.25

    for i in range(frame_count):
        t = min(duration_sec, round(i / float(fps), 4))
        cue, tok, tok_idx = _find_active_cue_and_token(t, cues)
        if cue is None or tok is None or tok_idx is None:
            base = _sample_cue_gap_pose(t, cues, lexicon, transition_sec=gap_transition)
            posed = apply_nmm_and_idle(base, t, "neutral", ("neutral",), in_cue=False)
            frames.append(
                PoseFrame(
                    t=t,
                    cue_id=cue.id if cue is not None else None,
                    active_gloss=None,
                    active_token_type=None,
                    pose=posed,
                )
            )
            continue

        tok_dur = max(1e-4, tok.end_sec - tok.start_sec)
        local_u = clamp((t - tok.start_sec) / tok_dur, 0.0, 1.0)
        raw_pose = lexicon.sample_pose(tok.gloss, local_u)

        blend_window = min(max_blend, tok_dur * 0.35)
        if blend_window > 1e-4 and (t - tok.start_sec) < blend_window:
            alpha = ease_in_out_cubic((t - tok.start_sec) / blend_window)
            if tok_idx > 0:
                prev_tok = cue.gloss_tokens[tok_idx - 1]
                prev_pose = lexicon.sample_pose(prev_tok.gloss, 1.0)
                raw_pose = lerp_pose(prev_pose, raw_pose, alpha)
            else:
                cue_pos = cues.index(cue)
                prev_cue = cues[cue_pos - 1] if cue_pos > 0 else None
                if prev_cue is not None and prev_cue.gloss_tokens and (cue.start_sec - prev_cue.end_sec) <= 0.05:
                    prev_pose = lexicon.sample_pose(prev_cue.gloss_tokens[-1].gloss, 1.0)
                    raw_pose = lerp_pose(prev_pose, raw_pose, alpha)
                elif cue.start_sec <= 1e-4:
                    # Cue starts at t=0 with no preceding gap anticipation: ease in from neutral idle.
                    raw_pose = lerp_pose(NEUTRAL_IDLE_POSE, raw_pose, alpha)
                # Otherwise, _sample_cue_gap_pose already anticipated smoothly to start_pose at cue.start_sec.

        is_placeholder = tok.pose_source == "fingerspell_placeholder"
        posed = apply_nmm_and_idle(raw_pose, t, tok.nmm, cue.nmm_markers, in_cue=not is_placeholder)
        frames.append(
            PoseFrame(
                t=t,
                cue_id=cue.id,
                active_gloss=tok.gloss,
                active_token_type=tok.token_type,
                pose=posed,
            )
        )
    return frames


def build_plan(
    text: str,
    *,
    source_lang: str | None = "auto",
    fmt: str = "auto",
    fps: int = 30,
    wpm: int = 130,
    lexicon: Lexicon | None = None,
    lexicon_manifest: str | Path | None = None,
    allow_non_commercial: bool = False,
    prefer_neural: bool = True,
    enforce_service_limits: bool = False,
) -> CaptionPlan:
    """Run the full subtitle -> LID/MT -> ISL gloss -> smoothed 3D pose timeline pipeline."""
    if fps < 1 or fps > 120:
        raise ValueError(f"fps must be in [1, 120], got {fps}")
    if wpm <= 0:
        raise ValueError(f"wpm must be positive, got {wpm}")

    _resolved_fmt, raw_cues = parse_subtitles(text, fmt=fmt, wpm=wpm)
    if enforce_service_limits:
        from .service_limits import check_cue_budget
        check_cue_budget(raw_cues, fps=fps)
    lex = lexicon if lexicon is not None else Lexicon(
        manifest_path=lexicon_manifest,
        allow_non_commercial=allow_non_commercial,
    )

    tr = translate_texts(
        [cue.text for cue in raw_cues],
        source_lang=source_lang,
        prefer_neural=prefer_neural,
    )

    warnings: list[str] = list(tr.warnings)
    cues: list[Cue] = []

    for index, (raw_cue, eng_text) in enumerate(zip(raw_cues, tr.translations)):
        available = tr.can_gloss(index)
        gloss_res = gloss_for_translation(
            eng_text,
            available=available,
            start_sec=raw_cue.start_sec,
            end_sec=raw_cue.end_sec,
            lexicon=lex,
        )
        cues.append(
            Cue(
                id=f"cue-{raw_cue.index:04d}",
                index=raw_cue.index,
                start_sec=raw_cue.start_sec,
                end_sec=raw_cue.end_sec,
                source_text=raw_cue.text,
                english_text=eng_text if available else "",
                gloss_tokens=gloss_res.tokens,
                nmm_markers=gloss_res.nmm_markers,
            )
        )

    tokens = [token for cue in cues for token in cue.gloss_tokens]
    warnings.extend(pose_preview_warnings(tokens))
    if not any(token.pose_source == "lexicon" for token in tokens) and raw_cues:
        warnings.append("No local lexicon captures matched this plan.")

    duration_sec = round(max((cue.end_sec for cue in cues), default=0.0), 4)
    frames = _build_frames(cues, duration_sec=duration_sec, fps=fps, lexicon=lex)

    # Capture warnings emitted by lazy loading during gloss/pose resolution.
    warnings.extend(lex.warnings)
    warnings = list(dict.fromkeys(warnings))

    plan = CaptionPlan(
        source_language=tr.source_language,
        source_language_label=tr.source_language_label,
        translation_backend=tr.translation_backend,
        fps=fps,
        duration_sec=duration_sec,
        cues=cues,
        frames=frames,
        warnings=warnings,
    )
    plan.validate()
    return plan

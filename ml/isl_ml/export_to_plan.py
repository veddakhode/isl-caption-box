"""Convert decoded `(T, D)` MediaPipe Holistic pose sequences into CaptionPlan v1.0.0 JSON.

Output strictly conforms to `docs/DESIGN.md` / `packages/pipeline/isl_caption/schema.py`
and is consumed identically by `apps/web/` (Three.js + `@pixiv/three-vrm`) and
`scripts/export_overlay.mjs`.

Uses pure-Python math by default (accepts nested Python lists or NumPy arrays) so
conversion can be verified on machines without PyTorch.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

from .dataset import (
    FEATURE_DIM_TOTAL,
    NMM_TAGS,
    PART_LANDMARK_COUNTS,
    PART_SLICES,
    POSE_COORDS,
    TOTAL_LANDMARKS,
)

CAPTION_PLAN_VERSION = "1.0.0"

UPPER_BODY_JOINTS: tuple[str, ...] = (
    "spine",
    "neck",
    "head",
    "left_shoulder",
    "left_elbow",
    "left_wrist",
    "right_shoulder",
    "right_elbow",
    "right_wrist",
)

# Canonical MediaPipe Pose landmark indices.
_P_NOSE = 0
_P_LEFT_EAR = 7
_P_RIGHT_EAR = 8
_P_LEFT_SHOULDER = 11
_P_RIGHT_SHOULDER = 12
_P_LEFT_ELBOW = 13
_P_RIGHT_ELBOW = 14
_P_LEFT_WRIST = 15
_P_RIGHT_WRIST = 16
_P_LEFT_HIP = 23
_P_RIGHT_HIP = 24

# Canonical MediaPipe FaceMesh 468 indices for NMM approximation.
_F_FOREHEAD = 10
_F_CHIN = 152
_F_LEFT_EYE_TOP = 159
_F_LEFT_EYE_BOT = 145
_F_RIGHT_EYE_TOP = 386
_F_RIGHT_EYE_BOT = 374
_F_LEFT_BROW = 105
_F_RIGHT_BROW = 334
_F_LEFT_EYE_OUT = 33
_F_RIGHT_EYE_OUT = 263
_F_UPPER_LIP = 13
_F_LOWER_LIP = 14
_F_MOUTH_LEFT = 61
_F_MOUTH_RIGHT = 291
_F_NOSE_TIP = 1
_F_LEFT_CHEEK = 234
_F_RIGHT_CHEEK = 454

# Hand landmark triplets for fallback curl estimation (matching apps/web/src/retarget.ts).
_FINGER_TRIPLETS: tuple[tuple[int, int, int], ...] = (
    (1, 2, 4),    # thumb
    (5, 6, 8),    # index
    (9, 10, 12),  # middle
    (13, 14, 16), # ring
    (17, 18, 20), # pinky
)


def _clamp(value: float, low: float, high: float) -> float:
    if not math.isfinite(value):
        return low
    return max(low, min(high, value))


def _r(value: float, digits: int = 5) -> float:
    return round(float(value), digits)


def _sub(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    return (float(a[0]) - float(b[0]), float(a[1]) - float(b[1]), float(a[2]) - float(b[2]))


def _norm(v: tuple[float, float, float]) -> float:
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


def _dot(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _mid(a: Sequence[float], b: Sequence[float]) -> tuple[float, float, float]:
    return (
        0.5 * (float(a[0]) + float(b[0])),
        0.5 * (float(a[1]) + float(b[1])),
        0.5 * (float(a[2]) + float(b[2])),
    )


def _is_valid_pt(pt: Sequence[float], eps: float = 1e-6) -> bool:
    return (
        len(pt) >= 3
        and all(math.isfinite(float(pt[i])) for i in range(3))
        and (abs(float(pt[0])) + abs(float(pt[1])) + abs(float(pt[2])) > eps)
    )


def _angle_between(u: tuple[float, float, float], v: tuple[float, float, float]) -> float:
    nu, nv = _norm(u), _norm(v)
    if nu < 1e-6 or nv < 1e-6:
        return 0.0
    cos_theta = _clamp(_dot(u, v) / (nu * nv), -1.0, 1.0)
    return math.acos(cos_theta)


def _mp_to_three_vec(v: tuple[float, float, float]) -> tuple[float, float, float]:
    # MediaPipe image coords (+x right, +y down, +z toward camera negated) -> Three.js (+x right, +y up, +z forward).
    return (v[0], -v[1], -v[2])


def _to_frame_parts(frame_row: Sequence[float] | Any) -> tuple[list[list[float]], list[list[float]], list[list[float]], list[list[float]]]:
    """Unpack one canonical `(1629,)` frame vector into (body[33], lh[21], rh[21], face[468])."""
    vals = frame_row.tolist() if hasattr(frame_row, "tolist") else list(frame_row)
    if len(vals) != FEATURE_DIM_TOTAL:
        raise ValueError(f"Expected packed frame vector of length {FEATURE_DIM_TOTAL}, got {len(vals)}.")

    def _chunk(part_name: str, count: int) -> list[list[float]]:
        sl = PART_SLICES[part_name]  # type: ignore[index]
        seg = vals[sl]
        return [[float(seg[i * 3]), float(seg[i * 3 + 1]), float(seg[i * 3 + 2])] for i in range(count)]

    return (
        _chunk("body", PART_LANDMARK_COUNTS["body"]),
        _chunk("left_hand", PART_LANDMARK_COUNTS["left_hand"]),
        _chunk("right_hand", PART_LANDMARK_COUNTS["right_hand"]),
        _chunk("face", PART_LANDMARK_COUNTS["face"]),
    )


def _hand_curls_and_spread(hand: list[list[float]]) -> tuple[list[float], float, list[list[float]] | None]:
    if not any(_is_valid_pt(pt) for pt in hand):
        return [0.2, 0.2, 0.2, 0.2, 0.2], 0.25, None

    curls: list[float] = []
    for a_idx, b_idx, c_idx in _FINGER_TRIPLETS:
        v1 = _sub(hand[b_idx], hand[a_idx])
        v2 = _sub(hand[c_idx], hand[b_idx])
        flex = _angle_between(v1, v2)
        curls.append(_clamp(flex / 2.2, 0.0, 1.0))

    idx_ray = _sub(hand[5], hand[0])
    pinky_ray = _sub(hand[17], hand[0])
    spread_angle = _angle_between(idx_ray, pinky_ray)
    spread = _clamp((spread_angle - 0.30) / 0.65, 0.0, 1.0)
    clean_lms = [[_r(pt[0]), _r(pt[1]), _r(pt[2])] for pt in hand]
    return [_r(c) for c in curls], _r(spread), clean_lms


def _upper_body_from_pose(body: list[list[float]]) -> dict[str, list[float]]:
    """Derive bounded Euler XYZ joint deltas relative to the retargeter's neutral signing rest pose."""
    ub: dict[str, list[float]] = {joint: [0.0, 0.0, 0.0] for joint in UPPER_BODY_JOINTS}
    ls, rs = body[_P_LEFT_SHOULDER], body[_P_RIGHT_SHOULDER]
    if not (_is_valid_pt(ls) and _is_valid_pt(rs)):
        return ub

    mid_sh = _mid(ls, rs)
    lh, rh = body[_P_LEFT_HIP], body[_P_RIGHT_HIP]
    if _is_valid_pt(lh) and _is_valid_pt(rh):
        mid_hip = _mid(lh, rh)
        torso = _mp_to_three_vec(_sub(mid_sh, mid_hip))
        tn = max(_norm(torso), 1e-6)
        spine_pitch = _clamp(math.atan2(torso[2], torso[1]), -0.45, 0.45)
        spine_roll = _clamp(-math.atan2(torso[0], torso[1]), -0.35, 0.35)
        ub["spine"] = [_r(spine_pitch * 0.5), 0.0, _r(spine_roll * 0.5)]
        _ = tn

    nose = body[_P_NOSE]
    le, re = body[_P_LEFT_EAR], body[_P_RIGHT_EAR]
    if _is_valid_pt(nose):
        head_vec = _mp_to_three_vec(_sub(nose, mid_sh))
        head_pitch = _clamp(math.atan2(head_vec[2], max(head_vec[1], 1e-4)) * 0.5, -0.5, 0.5)
        head_yaw = _clamp(math.atan2(head_vec[0], max(abs(head_vec[2]), 0.1)) * 0.35, -0.7, 0.7)
        head_roll = 0.0
        if _is_valid_pt(le) and _is_valid_pt(re):
            ear_v = _mp_to_three_vec(_sub(le, re))
            head_roll = _clamp(math.atan2(ear_v[1], max(abs(ear_v[0]), 1e-4)) * 0.6, -0.45, 0.45)
        ub["neck"] = [_r(head_pitch * 0.35), _r(head_yaw * 0.35), _r(head_roll * 0.35)]
        ub["head"] = [_r(head_pitch * 0.65), _r(head_yaw * 0.65), _r(head_roll * 0.65)]

    def _arm_angles(sh_pt: list[float], el_pt: list[float], wr_pt: list[float], side_sign: float) -> tuple[list[float], list[float]]:
        if not (_is_valid_pt(sh_pt) and _is_valid_pt(el_pt)):
            return [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]
        upper = _mp_to_three_vec(_sub(el_pt, sh_pt))
        pitch = _clamp(math.atan2(upper[2], max(-upper[1], 0.15)), -1.4, 1.4)
        roll = _clamp(math.atan2(upper[0], max(-upper[1], 0.15)) * 0.7, -1.2, 1.2)
        sh_rot = [_r(pitch * 0.65), 0.0, _r(roll * 0.65 * side_sign)]
        if _is_valid_pt(wr_pt):
            fore = _mp_to_three_vec(_sub(wr_pt, el_pt))
            bend = _angle_between(upper, fore)
            el_rot = [_r(-_clamp(bend - 0.8, -1.6, 1.6)), 0.0, 0.0]
        else:
            el_rot = [0.0, 0.0, 0.0]
        return sh_rot, el_rot

    ub["left_shoulder"], ub["left_elbow"] = _arm_angles(ls, body[_P_LEFT_ELBOW], body[_P_LEFT_WRIST], 1.0)
    ub["right_shoulder"], ub["right_elbow"] = _arm_angles(rs, body[_P_RIGHT_ELBOW], body[_P_RIGHT_WRIST], -1.0)
    return ub


def _face_nmm_from_landmarks(face: list[list[float]]) -> dict[str, float]:
    neutral = {
        "brow_raise": 0.0,
        "brow_furrow": 0.0,
        "blink": 0.0,
        "mouth_open": 0.0,
        "mouth_smile": 0.0,
        "head_nod": 0.0,
        "head_shake": 0.0,
    }
    if not (_is_valid_pt(face[_F_FOREHEAD]) and _is_valid_pt(face[_F_CHIN])):
        return neutral

    face_h = max(_norm(_sub(face[_F_CHIN], face[_F_FOREHEAD])), 1e-4)

    # Blink: inverted vertical eyelid aperture normalized by face height.
    l_eye = _norm(_sub(face[_F_LEFT_EYE_TOP], face[_F_LEFT_EYE_BOT])) / face_h
    r_eye = _norm(_sub(face[_F_RIGHT_EYE_TOP], face[_F_RIGHT_EYE_BOT])) / face_h
    avg_eye = 0.5 * (l_eye + r_eye)
    blink = _clamp((0.045 - avg_eye) / 0.032, 0.0, 1.0)

    # Brow raise / furrow relative to canonical resting eye-to-brow spacing.
    l_brow = _norm(_sub(face[_F_LEFT_BROW], face[_F_LEFT_EYE_OUT])) / face_h
    r_brow = _norm(_sub(face[_F_RIGHT_BROW], face[_F_RIGHT_EYE_OUT])) / face_h
    avg_brow = 0.5 * (l_brow + r_brow)
    brow_raise = _clamp((avg_brow - 0.14) / 0.07, 0.0, 1.0)
    brow_furrow = _clamp((0.12 - avg_brow) / 0.06, 0.0, 1.0)

    # Mouth open & smile.
    lip_open = _norm(_sub(face[_F_UPPER_LIP], face[_F_LOWER_LIP])) / face_h
    mouth_open = _clamp((lip_open - 0.015) / 0.14, 0.0, 1.0)
    mouth_w = _norm(_sub(face[_F_MOUTH_LEFT], face[_F_MOUTH_RIGHT])) / face_h
    mouth_smile = _clamp((mouth_w - 0.28) / 0.14, 0.0, 1.0)

    # Head nod/shake proxy from nose tip relative to cheek midpoint / eye line.
    head_nod = 0.0
    head_shake = 0.0
    if _is_valid_pt(face[_F_LEFT_CHEEK]) and _is_valid_pt(face[_F_RIGHT_CHEEK]) and _is_valid_pt(face[_F_NOSE_TIP]):
        cheek_mid = _mid(face[_F_LEFT_CHEEK], face[_F_RIGHT_CHEEK])
        cheek_w = max(_norm(_sub(face[_F_RIGHT_CHEEK], face[_F_LEFT_CHEEK])), 1e-4)
        yaw_ratio = (float(face[_F_NOSE_TIP][0]) - cheek_mid[0]) / cheek_w
        head_shake = _clamp(yaw_ratio * 2.5, -1.0, 1.0)
        pitch_ratio = (float(face[_F_NOSE_TIP][1]) - cheek_mid[1]) / face_h
        head_nod = _clamp((pitch_ratio - 0.02) * 3.0, -1.0, 1.0)

    return {
        "brow_raise": _r(brow_raise),
        "brow_furrow": _r(brow_furrow),
        "blink": _r(blink),
        "mouth_open": _r(mouth_open),
        "mouth_smile": _r(mouth_smile),
        "head_nod": _r(head_nod),
        "head_shake": _r(head_shake),
    }


def holistic_sequence_to_caption_plan(
    sequence: Sequence[Sequence[float]] | Any,
    *,
    fps: int = 30,
    source_language: str = "eng_Latn",
    source_language_label: str = "English",
    translation_backend: str = "passthrough_demo",
    source_text: str = "",
    english_text: str = "",
    gloss_tokens: Sequence[str] = (),
    nmm_markers: Sequence[str] = ("neutral",),
    provenance_meta: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Convert a `(T, 1629)` (or `(T, 543, 3)`) Holistic pose sequence to `CaptionPlan` v1.0.0."""
    if fps < 1 or fps > 120:
        raise ValueError(f"fps must be in [1, 120], got {fps}")
    if translation_backend not in {"indictrans2", "identity_en", "heuristic_fallback", "passthrough_demo"}:
        raise ValueError(f"Invalid translation_backend: {translation_backend!r}")

    rows: list[list[float]] = []
    raw_iter = sequence.tolist() if hasattr(sequence, "tolist") else list(sequence)
    for item in raw_iter:
        # Accept either (1629,) packed canonical rows or (543, 3) in canonical body/lh/rh/face order.
        if item and isinstance(item[0], (list, tuple)):
            if len(item) != TOTAL_LANDMARKS:
                raise ValueError(f"Expected {TOTAL_LANDMARKS} landmarks per frame, got {len(item)}.")
            flat: list[float] = []
            for pt in item:
                flat.extend([float(pt[0]), float(pt[1]), float(pt[2])])
            rows.append(flat)
        else:
            rows.append([float(v) for v in item])

    if not rows:
        raise ValueError("Cannot export an empty pose sequence.")

    T = len(rows)
    duration_sec = round((T - 1) / float(fps), 4) if T > 1 else 0.0
    valid_nmm = [tag for tag in nmm_markers if tag in NMM_TAGS] or ["neutral"]
    gloss_list = [g.strip().upper() for g in gloss_tokens if g.strip()] or ["GENERATED_SIGN"]

    tok_dur = (duration_sec / len(gloss_list)) if len(gloss_list) > 0 else 0.0
    cue_tokens: list[dict[str, Any]] = []
    for idx, gloss in enumerate(gloss_list):
        s_t = round(idx * tok_dur, 4)
        e_t = round(duration_sec if idx == len(gloss_list) - 1 else (idx + 1) * tok_dur, 4)
        cue_tokens.append(
            {
                "gloss": gloss,
                "token_type": "sign",
                "source_word": gloss.lower(),
                "start_sec": s_t,
                "end_sec": e_t,
                # Older v1.0 readers know this is an unvalidated preview, not real capture.
                # New readers distinguish neural generation via the additive origin field.
                "pose_source": "procedural_baseline",
                "pose_origin": "neural_generated",
                "nmm": valid_nmm[0],
            }
        )

    cues = [
        {
            "id": "cue-0001",
            "index": 1,
            "start_sec": 0.0,
            "end_sec": duration_sec,
            "source_text": source_text or " ".join(gloss_list),
            "english_text": english_text or " ".join(gloss_list),
            "gloss_tokens": cue_tokens,
            "nmm_markers": valid_nmm,
        }
    ]

    frames: list[dict[str, Any]] = []
    for i, row in enumerate(rows):
        t = min(duration_sec, round(i / float(fps), 4))
        body, lh, rh, face = _to_frame_parts(row)
        ub = _upper_body_from_pose(body)
        l_curls, l_spread, l_lms = _hand_curls_and_spread(lh)
        r_curls, r_spread, r_lms = _hand_curls_and_spread(rh)
        face_state = _face_nmm_from_landmarks(face)

        active_idx = 0
        for j, tok in enumerate(cue_tokens):
            if tok["start_sec"] <= t <= tok["end_sec"]:
                active_idx = j
                break
        active_tok = cue_tokens[active_idx]

        frames.append(
            {
                "t": t,
                "cue_id": "cue-0001",
                "active_gloss": active_tok["gloss"],
                "active_token_type": active_tok["token_type"],
                "pose": {
                    "upper_body": ub,
                    "left_hand_curls": l_curls,
                    "right_hand_curls": r_curls,
                    "left_hand_spread": l_spread,
                    "right_hand_spread": r_spread,
                    "left_wrist_rot": [0.0, 0.0, 0.0],
                    "right_wrist_rot": [0.0, 0.0, 0.0],
                    "left_hand_landmarks": l_lms,
                    "right_hand_landmarks": r_lms,
                    "face": face_state,
                },
            }
        )

    warnings = [
        "Frames exported from decoded L3 neural pose sequence (isl_ml.export_to_plan); "
        "pose_origin='neural_generated'; this is an unvalidated model preview, not a native signer capture."
    ]
    if provenance_meta is not None:
        track = provenance_meta.get("training_track", "unknown")
        safe = provenance_meta.get("commercial_safe")
        ds_list = provenance_meta.get("datasets", [])
        lic_list = provenance_meta.get("licenses", [])
        warnings.append(
            f"Checkpoint provenance: training_track={track}, commercial_safe={safe}, "
            f"datasets={ds_list}, licenses={lic_list}."
        )
        if safe is not True or track != "commercial":
            warnings.append(
                "NON-COMMERCIAL WARNING: source checkpoint is NOT verified commercial-safe. "
                "Do NOT redistribute or ship this CaptionPlan in commercial builds."
            )
    else:
        warnings.append(
            "No checkpoint provenance sidecar (.meta.json) supplied; verify dataset license "
            "compliance before commercial use."
        )

    return {
        "version": CAPTION_PLAN_VERSION,
        "source_language": source_language,
        "source_language_label": source_language_label,
        "translation_backend": translation_backend,
        "fps": fps,
        "duration_sec": duration_sec,
        "cues": cues,
        "frames": frames,
        "warnings": warnings,
    }


def _load_sequence_file(path: Path) -> Any:
    suffix = path.suffix.lower()
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, Mapping):
            return payload.get("poses") or payload.get("sequence") or payload["frames"]
        return payload
    if suffix in {".npy", ".npz"}:
        try:
            import numpy as np  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "Reading .npy/.npz sequences requires 'numpy'. Install with: pip install -e 'ml[train]'"
            ) from exc
        if suffix == ".npz":
            with np.load(path, allow_pickle=False) as archive:
                key = next((k for k in ("pose", "poses", "sequence", "data") if k in archive.files), archive.files[0])
                return archive[key]
        return np.load(path, allow_pickle=False)
    raise ValueError(f"Unsupported input format: {path.suffix!r} (expected .json, .npy, or .npz).")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Convert a decoded (T, 1629) Holistic pose sequence into CaptionPlan v1.0.0 JSON."
    )
    parser.add_argument("--input", required=True, help="Input .json, .npy, or .npz sequence in canonical (T, 1629) layout.")
    parser.add_argument("--output", required=True, help="Output CaptionPlan v1.0.0 JSON path.")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--gloss", nargs="*", default=["GENERATED_SIGN"], help="Gloss tokens aligned across the clip.")
    parser.add_argument("--nmm", nargs="*", default=["neutral"], help="NMM tags (neutral/topic/yn_question/wh_question/negation).")
    parser.add_argument("--source-lang", default="eng_Latn")
    parser.add_argument("--source-lang-label", default="English")
    parser.add_argument("--source-text", default="")
    parser.add_argument("--english-text", default="")
    parser.add_argument(
        "--provenance-meta",
        default=None,
        help="Optional checkpoint `.meta.json` sidecar to stamp provenance warnings into the plan.",
    )
    args = parser.parse_args(argv)

    try:
        seq = _load_sequence_file(Path(args.input))
        prov_meta = (
            json.loads(Path(args.provenance_meta).read_text(encoding="utf-8"))
            if args.provenance_meta
            else None
        )
        plan = holistic_sequence_to_caption_plan(
            seq,
            fps=args.fps,
            source_language=args.source_lang,
            source_language_label=args.source_lang_label,
            source_text=args.source_text,
            english_text=args.english_text,
            gloss_tokens=args.gloss,
            nmm_markers=args.nmm,
            provenance_meta=prov_meta,
        )
    except (FileNotFoundError, ValueError, ImportError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote CaptionPlan v{CAPTION_PLAN_VERSION}: {out_path} ({len(plan['frames'])} frames)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

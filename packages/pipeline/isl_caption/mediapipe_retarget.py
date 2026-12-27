"""Stdlib-only retargeting from MediaPipe Holistic landmarks to CaptionPlan PoseState.

Converts per-frame MediaPipe Holistic landmark arrays:
- ``pose_33`` (33 upper/full-body landmarks)
- ``left_hand_21`` / ``right_hand_21`` (21 hand landmarks each)
- optional ``face_468`` (468 or 478 FaceMesh landmarks)

into validated ``PoseState`` objects matching ``isl_caption.schema``:
- Upper-body Euler XYZ rotations (radians) for all 9 ``UPPER_BODY_JOINTS``
- Preserved 21x3 ``left_hand_landmarks`` / ``right_hand_landmarks`` coordinates
- Finger curls in ``[0, 1]`` from joint dot-product flexion angles
- Heuristic ``FaceState`` channels (``brow_raise``, ``brow_furrow``, ``mouth_open``,
  ``blink``, ``mouth_smile``) derived from scale-invariant FaceMesh ratios.

Pure Python standard library implementation with zero ML or network dependencies.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from .schema import FaceState, PoseState, UPPER_BODY_JOINTS, clamp

_Vec3 = tuple[float, float, float]

# MediaPipe Pose (33-landmark) indices
_POSE_NOSE = 0
_POSE_LEFT_EYE = 2
_POSE_RIGHT_EYE = 5
_POSE_LEFT_EAR = 7
_POSE_RIGHT_EAR = 8
_POSE_LEFT_SHOULDER = 11
_POSE_RIGHT_SHOULDER = 12
_POSE_LEFT_ELBOW = 13
_POSE_RIGHT_ELBOW = 14
_POSE_LEFT_WRIST = 15
_POSE_RIGHT_WRIST = 16
_POSE_LEFT_PINKY = 17
_POSE_RIGHT_PINKY = 18
_POSE_LEFT_INDEX = 19
_POSE_RIGHT_INDEX = 20
_POSE_LEFT_HIP = 23
_POSE_RIGHT_HIP = 24

# MediaPipe Hand (21-landmark) finger joint chains:
# - Thumb uses MCP (1-2-3) and IP (2-3-4) because CMC naturally splays laterally.
# - Fingers use MCP (0-m-p), PIP (m-p-d), and DIP (p-d-t).
_THUMB_TRIPLETS: tuple[tuple[int, int, int], ...] = ((1, 2, 3), (2, 3, 4))
_FINGER_TRIPLETS: tuple[tuple[tuple[int, int, int], ...], ...] = (
    ((0, 5, 6), (5, 6, 7), (6, 7, 8)),        # Index
    ((0, 9, 10), (9, 10, 11), (10, 11, 12)),  # Middle
    ((0, 13, 14), (13, 14, 15), (14, 15, 16)),  # Ring
    ((0, 17, 18), (17, 18, 19), (18, 19, 20)),  # Pinky
)
_FOUR_FINGER_BASE_TIPS: tuple[tuple[int, int], ...] = ((5, 8), (9, 12), (13, 16), (17, 20))

# MediaPipe FaceMesh (468-landmark) indices
_FACE_LEFT_EYE_OUTER = 33
_FACE_LEFT_EYE_INNER = 133
_FACE_LEFT_EYE_TOP = 159
_FACE_LEFT_EYE_BOTTOM = 145
_FACE_RIGHT_EYE_INNER = 362
_FACE_RIGHT_EYE_OUTER = 263
_FACE_RIGHT_EYE_TOP = 386
_FACE_RIGHT_EYE_BOTTOM = 374
_FACE_LEFT_BROW_MID = 105
_FACE_LEFT_BROW_INNER = 107
_FACE_RIGHT_BROW_MID = 334
_FACE_RIGHT_BROW_INNER = 336
_FACE_UPPER_LIP_INNER = 13
_FACE_LOWER_LIP_INNER = 14
_FACE_MOUTH_LEFT = 61
_FACE_MOUTH_RIGHT = 291

_EPS = 1e-8
_DEFAULT_REST_CURLS: tuple[float, float, float, float, float] = (0.15, 0.15, 0.15, 0.15, 0.15)
_DEFAULT_UPPER_BODY: dict[str, list[float]] = {
    "spine": [0.0, 0.0, 0.0],
    "neck": [0.0, 0.0, 0.0],
    "head": [0.0, 0.0, 0.0],
    "left_shoulder": [0.12, 0.0, 0.14],
    "left_elbow": [-0.28, 0.0, 0.08],
    "left_wrist": [0.0, 0.0, 0.0],
    "right_shoulder": [0.12, 0.0, -0.14],
    "right_elbow": [-0.28, 0.0, -0.08],
    "right_wrist": [0.0, 0.0, 0.0],
}

# Known Holistic keys in JSON payloads (without CaptionPlan's upper_body / hand_curls).
_HOLISTIC_KEYS: frozenset[str] = frozenset(
    {
        "pose_33",
        "left_hand_21",
        "right_hand_21",
        "face_468",
        "pose_landmarks",
        "face_landmarks",
    }
)


def _sub(a: _Vec3, b: _Vec3) -> _Vec3:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _add(a: _Vec3, b: _Vec3) -> _Vec3:
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def _scale(a: _Vec3, s: float) -> _Vec3:
    return (a[0] * s, a[1] * s, a[2] * s)


def _mid(a: _Vec3, b: _Vec3) -> _Vec3:
    return ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5, (a[2] + b[2]) * 0.5)


def _dot(a: _Vec3, b: _Vec3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: _Vec3, b: _Vec3) -> _Vec3:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def _norm_len(a: _Vec3) -> float:
    return math.sqrt(a[0] * a[0] + a[1] * a[1] + a[2] * a[2])


def _dist(a: _Vec3, b: _Vec3) -> float:
    return _norm_len(_sub(a, b))


def _normalize(a: _Vec3, fallback: _Vec3 = (0.0, 0.0, 0.0)) -> _Vec3:
    length = _norm_len(a)
    if length <= _EPS or not math.isfinite(length):
        return fallback
    inv = 1.0 / length
    return (a[0] * inv, a[1] * inv, a[2] * inv)


def _angle_between(u: _Vec3, v: _Vec3) -> float | None:
    """Return unsigned angle in radians [0, pi] between two 3D vectors, or None if degenerate."""
    lu = _norm_len(u)
    lv = _norm_len(v)
    if lu <= _EPS or lv <= _EPS:
        return None
    cos_val = clamp(_dot(u, v) / (lu * lv), -1.0, 1.0)
    return math.acos(cos_val)


def _parse_point(raw: Any) -> _Vec3 | None:
    """Parse a single 2D/3D sequence or {x,y,z} mapping into a finite 3-tuple."""
    if raw is None:
        return None
    if isinstance(raw, Mapping):
        x = raw.get("x")
        y = raw.get("y")
        z = raw.get("z", 0.0)
        coords = (x, y, z)
    elif isinstance(raw, (list, tuple)):
        if len(raw) < 2:
            return None
        coords = (raw[0], raw[1], raw[2] if len(raw) >= 3 else 0.0)
    else:
        return None

    out: list[float] = []
    for val in coords:
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            return None
        fval = float(val)
        if not math.isfinite(fval):
            return None
        out.append(fval)
    return (out[0], out[1], out[2])


def _parse_points(
    raw: Sequence[Any] | None,
    *,
    expected: int,
    allow_more: bool = False,
) -> list[_Vec3] | None:
    """Parse a landmark array requiring exact length (or >= expected if allow_more)."""
    if raw is None or not isinstance(raw, (list, tuple)):
        return None
    if allow_more:
        if len(raw) < expected:
            return None
    elif len(raw) != expected:
        return None

    pts: list[_Vec3] = []
    for item in raw:
        pt = _parse_point(item)
        if pt is None:
            return None
        pts.append(pt)
    return pts


def compute_finger_curls(hand_21: Sequence[Any]) -> list[float]:
    """Compute normalized ``[thumb, index, middle, ring, pinky]`` curls in ``[0, 1]``.

    Uses coordinate-frame-invariant dot-product flexion angles between consecutive
    bone segments so straight fingers yield ~0.0 and closed fists yield ~0.75-1.0.
    """
    pts = _parse_points(hand_21, expected=21)
    if pts is None:
        return list(_DEFAULT_REST_CURLS)

    # Thumb: sum of MCP + IP flexion normalized to 120 deg (2*pi/3 rad).
    thumb_angles: list[float] = []
    for a, b, c in _THUMB_TRIPLETS:
        ang = _angle_between(_sub(pts[b], pts[a]), _sub(pts[c], pts[b]))
        if ang is not None:
            thumb_angles.append(ang)
    thumb_curl = clamp(sum(thumb_angles) / math.radians(120.0), 0.0, 1.0) if thumb_angles else 0.15

    # Index..Pinky: sum of MCP + PIP + DIP flexion normalized to 180 deg (pi rad).
    curls: list[float] = [round(thumb_curl, 5)]
    for triplets in _FINGER_TRIPLETS:
        angles: list[float] = []
        for a, b, c in triplets:
            ang = _angle_between(_sub(pts[b], pts[a]), _sub(pts[c], pts[b]))
            if ang is not None:
                angles.append(ang)
        curl = clamp(sum(angles) / math.pi, 0.0, 1.0) if angles else 0.15
        curls.append(round(curl, 5))
    return curls


def compute_hand_spread(hand_21: Sequence[Any], curls: Sequence[float] | None = None) -> float:
    """Estimate finger abduction spread in ``[0, 1]`` from adjacent finger vectors."""
    pts = _parse_points(hand_21, expected=21)
    if pts is None:
        return 0.2

    dirs: list[_Vec3] = []
    for base, tip in _FOUR_FINGER_BASE_TIPS:
        vec = _sub(pts[tip], pts[base])
        if _norm_len(vec) <= _EPS:
            return 0.2
        dirs.append(vec)

    pair_angles: list[float] = []
    for d0, d1 in zip(dirs, dirs[1:]):
        ang = _angle_between(d0, d1)
        if ang is not None:
            pair_angles.append(ang)
    if not pair_angles:
        return 0.2

    raw_spread = clamp((sum(pair_angles) / len(pair_angles)) / math.radians(25.0), 0.0, 1.0)
    if curls is not None and len(curls) == 5:
        avg_curl = sum(curls[1:]) / 4.0
        raw_spread *= clamp(1.0 - 0.7 * avg_curl, 0.0, 1.0)
    return round(clamp(raw_spread, 0.0, 1.0), 5)


def extract_face_state(face_468: Sequence[Any] | None) -> FaceState:
    """Heuristically extract FaceState channels from MediaPipe FaceMesh landmarks.

    All ratios are normalized against inter-ocular width or mouth width so the
    output is invariant to translation, camera distance, and vertical axis sign.
    """
    pts = _parse_points(face_468, expected=468, allow_more=True)
    if pts is None:
        return FaceState()

    iod = _dist(pts[_FACE_LEFT_EYE_OUTER], pts[_FACE_RIGHT_EYE_OUTER])
    if iod <= _EPS:
        return FaceState()

    # Eye Aspect Ratio (EAR) -> blink (open ~0.30 -> 0.0, closed ~0.08 -> 1.0).
    l_eye_w = max(_EPS, _dist(pts[_FACE_LEFT_EYE_OUTER], pts[_FACE_LEFT_EYE_INNER]))
    r_eye_w = max(_EPS, _dist(pts[_FACE_RIGHT_EYE_INNER], pts[_FACE_RIGHT_EYE_OUTER]))
    l_ear = _dist(pts[_FACE_LEFT_EYE_TOP], pts[_FACE_LEFT_EYE_BOTTOM]) / l_eye_w
    r_ear = _dist(pts[_FACE_RIGHT_EYE_TOP], pts[_FACE_RIGHT_EYE_BOTTOM]) / r_eye_w
    ear = 0.5 * (l_ear + r_ear)
    blink = clamp((0.26 - ear) / (0.26 - 0.08), 0.0, 1.0)

    # Mouth Aspect Ratio (MAR) -> mouth_open (closed <=0.05 -> 0.0, open >=0.50 -> 1.0).
    mouth_w = _dist(pts[_FACE_MOUTH_LEFT], pts[_FACE_MOUTH_RIGHT])
    mouth_v = _dist(pts[_FACE_UPPER_LIP_INNER], pts[_FACE_LOWER_LIP_INNER])
    mar = mouth_v / max(_EPS, mouth_w)
    mouth_open = clamp((mar - 0.05) / 0.45, 0.0, 1.0)

    # Gentle smile heuristic from mouth width relative to inter-ocular distance.
    mouth_w_ratio = mouth_w / iod
    mouth_smile = clamp((mouth_w_ratio - 0.56) / 0.18, 0.0, 1.0)

    # Brow-to-eye vertical separation normalized by inter-ocular width -> brow_raise.
    l_brow_eye = _dist(pts[_FACE_LEFT_BROW_MID], pts[_FACE_LEFT_EYE_TOP]) / iod
    r_brow_eye = _dist(pts[_FACE_RIGHT_BROW_MID], pts[_FACE_RIGHT_EYE_TOP]) / iod
    brow_eye = 0.5 * (l_brow_eye + r_brow_eye)
    brow_raise = clamp((brow_eye - 0.21) / 0.14, 0.0, 1.0)

    # Inner-brow pinch (plus brow drop) -> brow_furrow.
    inner_brow_ratio = _dist(pts[_FACE_LEFT_BROW_INNER], pts[_FACE_RIGHT_BROW_INNER]) / iod
    furrow_pinch = clamp((0.28 - inner_brow_ratio) / 0.12, 0.0, 1.0)
    furrow_drop = clamp((0.19 - brow_eye) / 0.08, 0.0, 1.0)
    brow_furrow = clamp(max(furrow_pinch, 0.7 * furrow_drop), 0.0, 1.0)

    return FaceState(
        brow_raise=round(brow_raise, 5),
        brow_furrow=round(brow_furrow, 5),
        blink=round(blink, 5),
        mouth_open=round(mouth_open, 5),
        mouth_smile=round(mouth_smile, 5),
        head_nod=0.0,
        head_shake=0.0,
    )


def _torso_basis(pose: Sequence[_Vec3]) -> tuple[_Vec3, _Vec3, _Vec3, _Vec3, _Vec3, float]:
    """Build orthonormal (axis_left, axis_up, axis_fwd), mid_sh, mid_hip, and y_sign."""
    l_sh = pose[_POSE_LEFT_SHOULDER]
    r_sh = pose[_POSE_RIGHT_SHOULDER]
    mid_sh = _mid(l_sh, r_sh)

    l_hip = pose[_POSE_LEFT_HIP]
    r_hip = pose[_POSE_RIGHT_HIP]
    mid_hip = _mid(l_hip, r_hip)

    sh_span = _dist(l_sh, r_sh)
    torso_vec = _sub(mid_sh, mid_hip)
    if _norm_len(torso_vec) <= _EPS:
        # Fallback if hip landmarks coincide with shoulders.
        y_sign = -1.0
        torso_vec = (0.0, y_sign * max(sh_span, 1.0), 0.0)
    else:
        # Detect MediaPipe image coordinates (y-down -> shoulders have smaller y than hips)
        # vs upright 3D coordinates (y-up -> shoulders have larger y than hips).
        y_sign = -1.0 if mid_sh[1] < mid_hip[1] else 1.0

    axis_up = _normalize(torso_vec, fallback=(0.0, y_sign, 0.0))
    raw_left = _sub(l_sh, r_sh)
    axis_left = _normalize(raw_left, fallback=(1.0, 0.0, 0.0))

    # Cross(left, up) points toward the camera in both y-down and y-up right-handed frames.
    axis_fwd = _normalize(_cross(axis_left, axis_up), fallback=(0.0, 0.0, y_sign))
    axis_left = _normalize(_cross(axis_up, axis_fwd), fallback=axis_left)
    return axis_left, axis_up, axis_fwd, mid_sh, mid_hip, y_sign


def _project_local(v: _Vec3, axis_left: _Vec3, axis_up: _Vec3, axis_fwd: _Vec3) -> _Vec3:
    return (_dot(v, axis_left), _dot(v, axis_up), _dot(v, axis_fwd))


def _arm_euler_xyz(
    shoulder: _Vec3,
    elbow: _Vec3,
    wrist: _Vec3,
    axis_left: _Vec3,
    axis_up: _Vec3,
    axis_fwd: _Vec3,
) -> tuple[list[float], list[float]]:
    """Compute (shoulder_xyz, elbow_xyz) Euler vectors matching lexicon.py sign conventions."""
    u_arm = _normalize(_sub(elbow, shoulder), fallback=_scale(axis_up, -1.0))
    f_arm = _normalize(_sub(wrist, elbow), fallback=u_arm)

    lx, ly, lz = _project_local(u_arm, axis_left, axis_up, axis_fwd)
    # Shoulder pitch X: 0 hanging down (0,-1,0), +pi/2 forward, +pi overhead.
    sh_x = math.atan2(lz, -ly)
    # Shoulder roll Z: +Z abducts left arm outward (lx > 0), -Z abducts right arm outward (lx < 0).
    sh_z = math.atan2(lx, math.hypot(-ly, lz))

    # Elbow flexion magnitude [0, pi], negated on X to match lexicon.py convention.
    flex = _angle_between(u_arm, f_arm) or 0.0
    el_x = -flex

    # Shoulder yaw Y: estimate internal/external humeral rotation from forearm plane when bent.
    sh_y = 0.0
    el_z = 0.0
    if flex > math.radians(12.0):
        proj = _sub(f_arm, _scale(u_arm, _dot(f_arm, u_arm)))
        if _norm_len(proj) > _EPS:
            proj_n = _normalize(proj)
            px, _py, pz = _project_local(proj_n, axis_left, axis_up, axis_fwd)
            sh_y = clamp(math.atan2(px, pz) * 0.35, -1.4, 1.4)
            el_z = clamp(px * 0.35, -0.9, 0.9)

    return (
        [round(clamp(sh_x, -math.pi, math.pi), 5), round(sh_y, 5), round(clamp(sh_z, -math.pi, math.pi), 5)],
        [round(clamp(el_x, -math.pi, 0.0), 5), 0.0, round(el_z, 5)],
    )


def _wrist_euler_xyz(
    hand_21: Sequence[_Vec3] | None,
    pose_wrist: _Vec3 | None,
    pose_elbow: _Vec3 | None,
    pose_pinky: _Vec3 | None,
    pose_index: _Vec3 | None,
    axis_left: _Vec3,
    axis_up: _Vec3,
    axis_fwd: _Vec3,
    is_left: bool,
) -> list[float]:
    """Compute wrist Euler XYZ rotation relative to forearm (or torso) frame."""
    palm_fwd: _Vec3 | None = None
    palm_across: _Vec3 | None = None

    if hand_21 is not None:
        raw_fwd = _sub(hand_21[9], hand_21[0])
        raw_across = _sub(hand_21[5], hand_21[17])
        if _norm_len(raw_fwd) > _EPS and _norm_len(raw_across) > _EPS:
            palm_fwd = _normalize(raw_fwd)
            palm_across = _normalize(raw_across)
    elif pose_wrist is not None and pose_pinky is not None and pose_index is not None:
        raw_fwd = _sub(_mid(pose_pinky, pose_index), pose_wrist)
        raw_across = _sub(pose_index, pose_pinky)
        if _norm_len(raw_fwd) > _EPS and _norm_len(raw_across) > _EPS:
            palm_fwd = _normalize(raw_fwd)
            palm_across = _normalize(raw_across)

    if palm_fwd is None or palm_across is None:
        return [0.0, 0.0, 0.0]

    # Reference direction is forearm axis if available, else torso up.
    if pose_wrist is not None and pose_elbow is not None and _dist(pose_wrist, pose_elbow) > _EPS:
        ref_fwd = _normalize(_sub(pose_wrist, pose_elbow))
    else:
        ref_fwd = axis_up

    ref_side = _normalize(_sub(axis_left, _scale(ref_fwd, _dot(axis_left, ref_fwd))), fallback=axis_left)
    ref_normal = _normalize(_cross(ref_side, ref_fwd), fallback=axis_fwd)

    fx, fy, fz = _dot(palm_fwd, ref_side), _dot(palm_fwd, ref_fwd), _dot(palm_fwd, ref_normal)
    pitch = math.atan2(fz, fy)
    yaw = math.atan2(fx, math.hypot(fy, fz))

    palm_normal = _normalize(_cross(palm_across, palm_fwd), fallback=ref_normal)
    if not is_left:
        palm_normal = _scale(palm_normal, -1.0)
    roll = math.atan2(_dot(palm_normal, ref_side), _dot(palm_normal, ref_normal))

    return [
        round(clamp(pitch, -math.pi, math.pi), 5),
        round(clamp(yaw, -math.pi, math.pi), 5),
        round(clamp(roll, -math.pi, math.pi), 5),
    ]


def _extract_upper_body(
    pose_33: Sequence[Any] | None,
    left_hand: list[_Vec3] | None,
    right_hand: list[_Vec3] | None,
) -> dict[str, list[float]]:
    pose = _parse_points(pose_33, expected=33)
    if pose is None:
        # Still derive wrist orientation from standalone hand landmarks if supplied.
        axis_left: _Vec3 = (1.0, 0.0, 0.0)
        axis_up: _Vec3 = (0.0, -1.0, 0.0)
        axis_fwd: _Vec3 = (0.0, 0.0, -1.0)
        upper = {k: list(v) for k, v in _DEFAULT_UPPER_BODY.items()}
        upper["left_wrist"] = _wrist_euler_xyz(left_hand, None, None, None, None, axis_left, axis_up, axis_fwd, True)
        upper["right_wrist"] = _wrist_euler_xyz(right_hand, None, None, None, None, axis_left, axis_up, axis_fwd, False)
        return upper

    axis_left, axis_up, axis_fwd, mid_sh, _mid_hip, y_sign = _torso_basis(pose)

    world_up: _Vec3 = (0.0, y_sign, 0.0)
    world_left: _Vec3 = (1.0, 0.0, 0.0)
    world_fwd: _Vec3 = _cross(world_left, world_up)

    # Spine Euler XYZ relative to upright camera reference.
    spine_x = math.asin(clamp(_dot(axis_up, world_fwd), -1.0, 1.0))
    spine_z = math.atan2(-_dot(axis_up, world_left), _dot(axis_up, world_up))
    spine_y = math.atan2(_dot(axis_fwd, world_left), _dot(axis_fwd, world_fwd))
    spine = [
        round(clamp(spine_x, -1.2, 1.2), 5),
        round(clamp(spine_y, -1.2, 1.2), 5),
        round(clamp(spine_z, -1.2, 1.2), 5),
    ]

    # Head/neck orientation relative to torso frame.
    mid_ear = _mid(pose[_POSE_LEFT_EAR], pose[_POSE_RIGHT_EAR])
    head_up_raw = _sub(mid_ear, mid_sh)
    if _norm_len(head_up_raw) <= _EPS:
        head_up_raw = _sub(pose[_POSE_NOSE], mid_sh)
    head_up = _normalize(head_up_raw, fallback=axis_up)

    ear_axis = _sub(pose[_POSE_LEFT_EAR], pose[_POSE_RIGHT_EAR])
    if _norm_len(ear_axis) <= _EPS:
        ear_axis = _sub(pose[_POSE_LEFT_EYE], pose[_POSE_RIGHT_EYE])
    head_left = _normalize(ear_axis, fallback=axis_left)
    head_fwd = _normalize(_cross(head_left, head_up), fallback=axis_fwd)

    h_ux, h_uy, h_uz = _project_local(head_up, axis_left, axis_up, axis_fwd)
    h_fx, _h_fy, h_fz = _project_local(head_fwd, axis_left, axis_up, axis_fwd)
    head_pitch = math.atan2(h_uz, h_uy)
    head_yaw = math.atan2(h_fx, h_fz)
    head_roll = math.atan2(-h_ux, h_uy)

    neck = [
        round(clamp(head_pitch * 0.35, -0.7, 0.7), 5),
        round(clamp(head_yaw * 0.35, -0.8, 0.8), 5),
        round(clamp(head_roll * 0.35, -0.6, 0.6), 5),
    ]
    head = [
        round(clamp(head_pitch * 0.65, -1.0, 1.0), 5),
        round(clamp(head_yaw * 0.65, -1.2, 1.2), 5),
        round(clamp(head_roll * 0.65, -0.8, 0.8), 5),
    ]

    l_sh, l_el = _arm_euler_xyz(
        pose[_POSE_LEFT_SHOULDER],
        pose[_POSE_LEFT_ELBOW],
        pose[_POSE_LEFT_WRIST],
        axis_left,
        axis_up,
        axis_fwd,
    )
    r_sh, r_el = _arm_euler_xyz(
        pose[_POSE_RIGHT_SHOULDER],
        pose[_POSE_RIGHT_ELBOW],
        pose[_POSE_RIGHT_WRIST],
        axis_left,
        axis_up,
        axis_fwd,
    )

    l_wr = _wrist_euler_xyz(
        left_hand,
        pose[_POSE_LEFT_WRIST],
        pose[_POSE_LEFT_ELBOW],
        pose[_POSE_LEFT_PINKY],
        pose[_POSE_LEFT_INDEX],
        axis_left,
        axis_up,
        axis_fwd,
        True,
    )
    r_wr = _wrist_euler_xyz(
        right_hand,
        pose[_POSE_RIGHT_WRIST],
        pose[_POSE_RIGHT_ELBOW],
        pose[_POSE_RIGHT_PINKY],
        pose[_POSE_RIGHT_INDEX],
        axis_left,
        axis_up,
        axis_fwd,
        False,
    )

    return {
        "spine": spine,
        "neck": neck,
        "head": head,
        "left_shoulder": l_sh,
        "left_elbow": l_el,
        "left_wrist": l_wr,
        "right_shoulder": r_sh,
        "right_elbow": r_el,
        "right_wrist": r_wr,
    }


def retarget_holistic_frame(
    *,
    pose_33: Sequence[Any] | None = None,
    left_hand_21: Sequence[Any] | None = None,
    right_hand_21: Sequence[Any] | None = None,
    face_468: Sequence[Any] | None = None,
) -> PoseState:
    """Convert a single MediaPipe Holistic landmark frame into a validated PoseState.

    Full 21-point hand landmark coordinates are preserved verbatim (as ``[x, y, z]``
    float lists) whenever valid 21-point sequences are provided.
    """
    l_pts = _parse_points(left_hand_21, expected=21)
    r_pts = _parse_points(right_hand_21, expected=21)

    upper = _extract_upper_body(pose_33, l_pts, r_pts)
    l_curls = compute_finger_curls(l_pts) if l_pts is not None else list(_DEFAULT_REST_CURLS)
    r_curls = compute_finger_curls(r_pts) if r_pts is not None else list(_DEFAULT_REST_CURLS)
    l_spread = compute_hand_spread(l_pts, l_curls) if l_pts is not None else 0.2
    r_spread = compute_hand_spread(r_pts, r_curls) if r_pts is not None else 0.2
    face = extract_face_state(face_468)

    state = PoseState(
        upper_body={joint: list(upper[joint]) for joint in UPPER_BODY_JOINTS},
        left_hand_curls=l_curls,
        right_hand_curls=r_curls,
        left_hand_spread=l_spread,
        right_hand_spread=r_spread,
        left_wrist_rot=list(upper["left_wrist"]),
        right_wrist_rot=list(upper["right_wrist"]),
        left_hand_landmarks=[[round(c, 6) for c in pt] for pt in l_pts] if l_pts is not None else None,
        right_hand_landmarks=[[round(c, 6) for c in pt] for pt in r_pts] if r_pts is not None else None,
        face=face,
    )
    state.validate()
    return state


def is_holistic_frame_dict(data: Any) -> bool:
    """Return True if a mapping represents MediaPipe Holistic landmarks (not PoseState)."""
    if not isinstance(data, Mapping):
        return False
    if "upper_body" in data or "left_hand_curls" in data or "right_hand_curls" in data:
        return False
    return any(key in data for key in _HOLISTIC_KEYS)


def retarget_holistic_dict(frame: Mapping[str, Any]) -> PoseState:
    """Retarget a JSON-decoded Holistic frame dict into a validated PoseState."""
    pose_33 = frame.get("pose_33")
    if pose_33 is None:
        pose_33 = frame.get("pose_landmarks")

    left_hand = frame.get("left_hand_21")
    if left_hand is None:
        left_hand = frame.get("left_hand_landmarks")

    right_hand = frame.get("right_hand_21")
    if right_hand is None:
        right_hand = frame.get("right_hand_landmarks")

    face = frame.get("face_468")
    if face is None:
        face = frame.get("face_landmarks")

    return retarget_holistic_frame(
        pose_33=pose_33,
        left_hand_21=left_hand,
        right_hand_21=right_hand,
        face_468=face,
    )


def retarget_holistic_sequence(
    frames: Sequence[Mapping[str, Any]],
) -> list[tuple[float, PoseState]]:
    """Retarget a sequence of Holistic frame dicts to normalized ``(t, PoseState)`` keyframes."""
    if not frames:
        raise ValueError("Holistic landmark sequence is empty.")

    keyframes: list[tuple[float, PoseState]] = []
    n = len(frames)
    for idx, item in enumerate(frames):
        raw_t = item.get("t", 0.0 if n == 1 else idx / float(n - 1))
        t_val = float(raw_t)
        if not math.isfinite(t_val):
            raise ValueError(f"Non-finite timestamp in holistic frame {idx}: {raw_t!r}")
        keyframes.append((t_val, retarget_holistic_dict(item)))

    if len(keyframes) > 1:
        min_t = min(t for t, _ in keyframes)
        max_t = max(t for t, _ in keyframes)
        if max_t > 1.0 or min_t < 0.0:
            span = max(1e-6, max_t - min_t)
            keyframes = [(clamp((t - min_t) / span, 0.0, 1.0), p) for t, p in keyframes]
    else:
        keyframes = [(0.0, keyframes[0][1])]
    keyframes.sort(key=lambda pair: pair[0])
    return keyframes

"""Local CC BY 4.0 lexicon loader, NC license guard, and procedural baseline pose bank.

Honest labeling policy:
- Real motion captures loaded from `data/lexicon/manifest.json` carry `pose_source="lexicon"`.
- Built-in v1 preview keyframes carry `pose_source="procedural_baseline"`.
- Out-of-vocabulary fallback frames carry `pose_source="fingerspell_placeholder"`.
- Entries marked non-commercial (e.g. CC BY-NC) are refused unless `allow_non_commercial=True`.
"""

from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass, field
import json
import logging
import math
from pathlib import Path
import re
from typing import Any

from .runtime_consent import RuntimeConsentGate
from .schema import (
    FaceState,
    NMMTag,
    PoseSource,
    PoseState,
    UPPER_BODY_JOINTS,
    clamp,
    resolve_wrist_rotation,
)

_LOGGER = logging.getLogger(__name__)

# These fixed messages can travel through REST, WS, export and cached previews.
# Never interpolate filesystem paths, manifest free text or parser exceptions.
_CAPTURE_WARNINGS = {
    "manifest_missing": "Lexicon manifest not found; using procedural baseline.",
    "license_denied": "Refused lexicon entry due to unapproved commercial license.",
    "consent_denied": "Refused lexicon entry due to runtime consent gate.",
    "inline_invalid": "Invalid inline pose; capture skipped.",
    "path_outside": "Refused pose path outside manifest directory.",
    "extension_unsupported": "Unsupported pose extension; capture skipped.",
    "file_missing": "Lexicon file missing; capture skipped.",
    "keyframes_missing": "Lexicon entry had no usable pose keyframes; capture skipped.",
    "import_unavailable": "Skipping binary .pose; optional pose-format dependency or parser unavailable.",
    "parse_failed": "Failed to load pose; capture skipped. Check the local asset and parser.",
    "timestamp_invalid": "Invalid keyframe timestamp; capture skipped.",
    "pose_invalid": "Invalid pose data; capture skipped.",
}

# Runtime consent messages come from a fixed policy vocabulary, but map them
# explicitly so a future exception or third-party field cannot leak here.
_CONSENT_REASONS = {
    "missing explicit signer consent identity or version": "missing consent identity/version",
    "no runtime consent ledger configured": "consent ledger not configured",
    "runtime consent ledger missing or invalid": "consent ledger missing or invalid",
    "missing_signer_id": "missing consent identity",
    "invalid_consent_version": "invalid consent version",
    "missing_consent": "missing consent",
    "consent_version_mismatch": "consent version mismatch",
    "consent_revoked": "consent revoked",
    "consent_expired": "consent expired",
    "consent_pending": "consent pending",
    "commercial_not_permitted": "commercial use not permitted",
    "entry_marked_non_commercial": "entry marked non-commercial",
}

_NON_COMMERCIAL_RE = re.compile(
    r"(?:non[\s_-]*commercial|cc[\s_-]*by[\s_-]*nc|\bby[\s_-]*nc\b|\bnc[\s_-]*(?:nd|sa)\b|research[\s_-]*only|academic[\s_-]*only)",
    re.IGNORECASE,
)


@dataclass(slots=True)
class LexiconEntry:
    """Single lexicon entry backed by either a local file or procedural preview keyframes."""

    gloss: str
    pose_source: PoseSource
    license: str
    source_dataset: str
    keyframes: list[tuple[float, PoseState]] = field(default_factory=list)
    pose_path: str | None = None
    notes: str = ""
    commercial_safe: bool = True
    capture_id: str | None = None

    def to_metadata(self) -> dict[str, Any]:
        return {
            "gloss": self.gloss,
            "pose_source": self.pose_source,
            "license": self.license,
            "source_dataset": self.source_dataset,
            "keyframe_count": len(self.keyframes),
            "pose_path": self.pose_path,
            "notes": self.notes,
            "commercial_safe": self.commercial_safe,
            "capture_id": self.capture_id,
        }


def is_non_commercial_license(license_str: str, commercial_ok: bool | None = None) -> bool:
    """Return True if an entry's license forbids commercial use."""
    if commercial_ok is False:
        return True
    return bool(_NON_COMMERCIAL_RE.search(license_str or ""))


_COMMERCIAL_LICENSES = frozenset({
    "cc by 4.0", "cc-by-4.0", "cc-by-4", "cc by 4",
    "cc0", "cc0 1.0", "cc0-1.0", "mit", "apache-2.0", "apache 2.0", "apache2",
    "bsd-2-clause", "bsd-3-clause", "consented-commercial",
    "custom-consented-commercial",
})


def is_approved_commercial_license(license_str: str, commercial_ok: bool | None = None) -> bool:
    """Fail closed on absent, ambiguous, NC or otherwise unapproved license terms."""
    return (
        (commercial_ok is None or commercial_ok is True)
        and re.sub(r"\s+", " ", license_str.strip().lower()) in _COMMERCIAL_LICENSES
    )


def _make_pose(
    *,
    spine: tuple[float, float, float] = (0.0, 0.0, 0.0),
    neck: tuple[float, float, float] = (0.0, 0.0, 0.0),
    head: tuple[float, float, float] = (0.0, 0.0, 0.0),
    l_sh: tuple[float, float, float] = (0.12, 0.0, 0.14),
    l_el: tuple[float, float, float] = (-0.28, 0.0, 0.08),
    l_wr: tuple[float, float, float] = (0.0, 0.0, 0.0),
    r_sh: tuple[float, float, float] = (0.12, 0.0, -0.14),
    r_el: tuple[float, float, float] = (-0.28, 0.0, -0.08),
    r_wr: tuple[float, float, float] = (0.0, 0.0, 0.0),
    l_curls: tuple[float, float, float, float, float] = (0.18, 0.18, 0.18, 0.18, 0.18),
    r_curls: tuple[float, float, float, float, float] = (0.18, 0.18, 0.18, 0.18, 0.18),
    l_spread: float = 0.2,
    r_spread: float = 0.2,
    l_wrist_rot: tuple[float, float, float] | None = None,
    r_wrist_rot: tuple[float, float, float] | None = None,
    brow_raise: float = 0.0,
    brow_furrow: float = 0.0,
    blink: float = 0.0,
    mouth_open: float = 0.0,
    mouth_smile: float = 0.0,
    head_nod: float = 0.0,
    head_shake: float = 0.0,
) -> PoseState:
    return PoseState(
        upper_body={
            "spine": list(spine),
            "neck": list(neck),
            "head": list(head),
            "left_shoulder": list(l_sh),
            "left_elbow": list(l_el),
            "left_wrist": [l_wr[i] + (l_wrist_rot[i] if l_wrist_rot is not None else 0.0) for i in range(3)],
            "right_shoulder": list(r_sh),
            "right_elbow": list(r_el),
            "right_wrist": [r_wr[i] + (r_wrist_rot[i] if r_wrist_rot is not None else 0.0) for i in range(3)],
        },
        left_hand_curls=list(l_curls),
        right_hand_curls=list(r_curls),
        left_hand_spread=l_spread,
        right_hand_spread=r_spread,
        left_wrist_rot=[0.0, 0.0, 0.0],
        right_wrist_rot=[0.0, 0.0, 0.0],
        left_hand_landmarks=None,
        right_hand_landmarks=None,
        face=FaceState(
            brow_raise=brow_raise,
            brow_furrow=brow_furrow,
            blink=blink,
            mouth_open=mouth_open,
            mouth_smile=mouth_smile,
            head_nod=head_nod,
            head_shake=head_shake,
        ),
    )


NEUTRAL_IDLE_POSE = _make_pose()


def _lerp_num(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def _lerp_pose_internal(p0: PoseState, p1: PoseState, t: float) -> PoseState:
    u = clamp(t, 0.0, 1.0)
    upper = {
        joint: [_lerp_num(p0.upper_body[joint][i], p1.upper_body[joint][i], u) for i in range(3)]
        for joint in UPPER_BODY_JOINTS
    }
    # Resolve legacy mirrored rotations before interpolation, then store once.
    for side in ("left", "right"):
        joint = f"{side}_wrist"
        a = resolve_wrist_rotation(p0.upper_body[joint], getattr(p0, f"{side}_wrist_rot"))
        b = resolve_wrist_rotation(p1.upper_body[joint], getattr(p1, f"{side}_wrist_rot"))
        upper[joint] = [_lerp_num(a[i], b[i], u) for i in range(3)]
    l_lm = None
    if p0.left_hand_landmarks is not None and p1.left_hand_landmarks is not None:
        l_lm = [
            [_lerp_num(p0.left_hand_landmarks[i][j], p1.left_hand_landmarks[i][j], u) for j in range(3)]
            for i in range(21)
        ]
    elif u < 0.5:
        l_lm = p0.left_hand_landmarks
    else:
        l_lm = p1.left_hand_landmarks

    r_lm = None
    if p0.right_hand_landmarks is not None and p1.right_hand_landmarks is not None:
        r_lm = [
            [_lerp_num(p0.right_hand_landmarks[i][j], p1.right_hand_landmarks[i][j], u) for j in range(3)]
            for i in range(21)
        ]
    elif u < 0.5:
        r_lm = p0.right_hand_landmarks
    else:
        r_lm = p1.right_hand_landmarks

    return PoseState(
        upper_body=upper,
        left_hand_curls=[_lerp_num(p0.left_hand_curls[i], p1.left_hand_curls[i], u) for i in range(5)],
        right_hand_curls=[_lerp_num(p0.right_hand_curls[i], p1.right_hand_curls[i], u) for i in range(5)],
        left_hand_spread=_lerp_num(p0.left_hand_spread, p1.left_hand_spread, u),
        right_hand_spread=_lerp_num(p0.right_hand_spread, p1.right_hand_spread, u),
        left_wrist_rot=[0.0, 0.0, 0.0],
        right_wrist_rot=[0.0, 0.0, 0.0],
        left_hand_landmarks=l_lm,
        right_hand_landmarks=r_lm,
        face=FaceState(
            brow_raise=clamp(_lerp_num(p0.face.brow_raise, p1.face.brow_raise, u), 0.0, 1.0),
            brow_furrow=clamp(_lerp_num(p0.face.brow_furrow, p1.face.brow_furrow, u), 0.0, 1.0),
            blink=clamp(_lerp_num(p0.face.blink, p1.face.blink, u), 0.0, 1.0),
            mouth_open=clamp(_lerp_num(p0.face.mouth_open, p1.face.mouth_open, u), 0.0, 1.0),
            mouth_smile=clamp(_lerp_num(p0.face.mouth_smile, p1.face.mouth_smile, u), 0.0, 1.0),
            head_nod=clamp(_lerp_num(p0.face.head_nod, p1.face.head_nod, u), -1.0, 1.0),
            head_shake=clamp(_lerp_num(p0.face.head_shake, p1.face.head_shake, u), -1.0, 1.0),
        ),
    )


def _sample_keyframes(keyframes: list[tuple[float, PoseState]], progress: float) -> PoseState:
    if not keyframes:
        return NEUTRAL_IDLE_POSE
    if len(keyframes) == 1:
        return keyframes[0][1]
    u = clamp(progress, 0.0, 1.0)
    if u <= keyframes[0][0]:
        return keyframes[0][1]
    if u >= keyframes[-1][0]:
        return keyframes[-1][1]
    # Keyframes are sorted on load. Avoid scanning every capture frame for every
    # output frame (especially long, high-fps captures).
    idx = bisect_right(keyframes, u, key=lambda frame: frame[0])
    t0, p0 = keyframes[idx - 1]
    t1, p1 = keyframes[idx]
    span = max(1e-6, t1 - t0)
    local = (u - t0) / span
    eased = local * local * (3.0 - 2.0 * local)
    return _lerp_pose_internal(p0, p1, eased)


def _make_baseline(
    gloss: str,
    p_start: PoseState,
    p_mid: PoseState | None = None,
    p_end: PoseState | None = None,
    notes: str = "Procedural preview pose — replace with CC BY 4.0 INCLUDE/studio capture for production accuracy.",
) -> LexiconEntry:
    if p_mid is None and p_end is None:
        kfs = [(0.0, p_start), (1.0, p_start)]
    elif p_end is None:
        assert p_mid is not None
        kfs = [(0.0, p_start), (0.55, p_mid), (1.0, p_start)]
    else:
        assert p_mid is not None
        kfs = [(0.0, p_start), (0.5, p_mid), (1.0, p_end)]
    return LexiconEntry(
        gloss=gloss,
        pose_source="procedural_baseline",
        license="MIT",
        source_dataset="procedural_baseline",
        keyframes=kfs,
        notes=notes,
    )


# Handshape curl presets [thumb, index, middle, ring, pinky].
_OPEN = (0.05, 0.04, 0.04, 0.04, 0.04)
_FLAT_B = (0.28, 0.05, 0.05, 0.05, 0.05)
_POINT = (0.72, 0.05, 0.88, 0.90, 0.92)
_FIST = (0.78, 0.90, 0.92, 0.92, 0.92)
_CUP = (0.35, 0.42, 0.44, 0.44, 0.44)
_TWO = (0.75, 0.06, 0.08, 0.88, 0.90)
_PINCH = (0.52, 0.55, 0.16, 0.16, 0.18)
_RELAX = (0.18, 0.18, 0.18, 0.18, 0.18)
_THUMB_UP = (0.04, 0.88, 0.90, 0.90, 0.90)
_Y_HAND = (0.05, 0.88, 0.90, 0.90, 0.08)


def _build_procedural_bank() -> dict[str, LexiconEntry]:
    """Anatomically plausible procedural baseline keyframes for common ISL gloss concepts."""
    entries: dict[str, LexiconEntry] = {}

    def add(gloss: str, p0: PoseState, p1: PoseState | None = None, p2: PoseState | None = None) -> None:
        entries[gloss] = _make_baseline(gloss, p0, p1, p2)

    # Greetings & politeness
    add(
        "HELLO",
        _make_pose(r_sh=(0.95, 0.18, -0.58), r_el=(-1.55, 0.0, -0.22), r_wr=(0.05, 0.0, -0.24), r_curls=_OPEN, r_spread=0.65, mouth_smile=0.55, head=(0.0, 0.06, 0.04)),
        _make_pose(r_sh=(0.98, 0.22, -0.66), r_el=(-1.42, 0.0, -0.05), r_wr=(0.05, 0.0, 0.22), r_curls=_OPEN, r_spread=0.72, mouth_smile=0.60, head=(0.0, -0.05, -0.04)),
        _make_pose(r_sh=(0.92, 0.16, -0.56), r_el=(-1.52, 0.0, -0.20), r_wr=(0.05, 0.0, -0.18), r_curls=_OPEN, r_spread=0.65, mouth_smile=0.52),
    )
    add(
        "WELCOME",
        _make_pose(l_sh=(0.55, -0.25, 0.42), l_el=(-1.10, 0.0, 0.28), r_sh=(0.55, 0.25, -0.42), r_el=(-1.10, 0.0, -0.28), l_curls=_FLAT_B, r_curls=_FLAT_B, l_spread=0.35, r_spread=0.35, mouth_smile=0.55, brow_raise=0.30),
        _make_pose(l_sh=(0.68, 0.18, 0.18), l_el=(-1.32, 0.0, -0.15), r_sh=(0.68, -0.18, -0.18), r_el=(-1.32, 0.0, 0.15), l_curls=_FLAT_B, r_curls=_FLAT_B, l_spread=0.30, r_spread=0.30, mouth_smile=0.60, head_nod=0.25),
    )
    add(
        "THANK",
        _make_pose(r_sh=(0.82, -0.20, -0.18), r_el=(-1.68, 0.0, 0.22), r_wr=(-0.18, 0.0, 0.0), r_curls=_FLAT_B, l_curls=_RELAX, mouth_smile=0.45, head=(0.08, 0.0, 0.0), head_nod=0.22),
        _make_pose(r_sh=(0.62, -0.05, -0.12), r_el=(-1.02, 0.0, 0.10), r_wr=(-0.38, 0.0, 0.0), r_curls=_FLAT_B, mouth_smile=0.50, head=(0.02, 0.0, 0.0), head_nod=0.35),
    )
    add(
        "PLEASE",
        _make_pose(r_sh=(0.48, -0.28, -0.16), r_el=(-1.58, 0.0, 0.36), r_wr=(0.12, 0.0, 0.08), r_curls=_FLAT_B, brow_raise=0.32, mouth_smile=0.30),
        _make_pose(r_sh=(0.56, -0.34, -0.24), r_el=(-1.42, 0.0, 0.22), r_wr=(-0.12, 0.0, -0.10), r_curls=_FLAT_B, brow_raise=0.36, mouth_smile=0.35),
    )
    add(
        "SORRY",
        _make_pose(r_sh=(0.50, -0.30, -0.15), r_el=(-1.62, 0.0, 0.38), r_curls=_FIST, brow_furrow=0.55, head=(0.10, -0.08, 0.06)),
        _make_pose(r_sh=(0.58, -0.22, -0.22), r_el=(-1.46, 0.0, 0.22), r_curls=_FIST, brow_furrow=0.60, head=(0.12, 0.08, -0.06)),
    )

    # Pronouns & core deixis
    add("I", _make_pose(r_sh=(0.46, -0.22, -0.16), r_el=(-1.72, 0.0, 0.34), r_wr=(0.12, -0.35, 0.0), r_curls=_POINT))
    add("ME", _make_pose(r_sh=(0.44, -0.24, -0.14), r_el=(-1.75, 0.0, 0.36), r_wr=(0.15, -0.38, 0.0), r_curls=_POINT))
    add("MY", _make_pose(r_sh=(0.44, -0.28, -0.14), r_el=(-1.68, 0.0, 0.38), r_wr=(0.05, -0.25, 0.0), r_curls=_FLAT_B))
    add("YOU", _make_pose(r_sh=(0.68, -0.04, -0.10), r_el=(-0.62, 0.0, 0.05), r_wr=(-0.05, 0.0, 0.0), r_curls=_POINT))
    add("YOUR", _make_pose(r_sh=(0.72, -0.02, -0.10), r_el=(-0.58, 0.0, 0.04), r_wr=(-0.22, 0.0, 0.0), r_curls=_FLAT_B))
    add(
        "WE",
        _make_pose(r_sh=(0.56, -0.18, -0.22), r_el=(-1.45, 0.0, 0.25), r_curls=_POINT),
        _make_pose(r_sh=(0.56, 0.24, -0.28), r_el=(-1.28, 0.0, -0.18), r_curls=_POINT),
    )
    add(
        "OUR",
        _make_pose(r_sh=(0.52, -0.24, -0.18), r_el=(-1.55, 0.0, 0.28), r_curls=_FLAT_B),
        _make_pose(r_sh=(0.56, 0.18, -0.22), r_el=(-1.35, 0.0, -0.14), r_curls=_FLAT_B),
    )
    add(
        "THEY",
        _make_pose(r_sh=(0.66, 0.10, -0.22), r_el=(-0.78, 0.0, -0.10), r_curls=_POINT),
        _make_pose(r_sh=(0.66, 0.34, -0.34), r_el=(-0.72, 0.0, -0.22), r_curls=_POINT),
    )
    add("HE", _make_pose(r_sh=(0.65, 0.20, -0.26), r_el=(-0.76, 0.0, -0.14), r_curls=_POINT, head=(0.0, -0.10, 0.0)))
    add("SHE", _make_pose(r_sh=(0.65, 0.24, -0.28), r_el=(-0.82, 0.0, -0.16), r_curls=_POINT, head=(0.0, -0.12, 0.04)))

    # Affirmation / negation / evaluative
    add(
        "YES",
        _make_pose(r_sh=(0.74, 0.04, -0.22), r_el=(-1.26, 0.0, 0.06), r_wr=(-0.22, 0.0, 0.0), r_curls=_FIST, head_nod=0.55, mouth_smile=0.25),
        _make_pose(r_sh=(0.72, 0.04, -0.22), r_el=(-1.26, 0.0, 0.06), r_wr=(0.24, 0.0, 0.0), r_curls=_FIST, head_nod=0.20, mouth_smile=0.25),
    )
    add(
        "NO",
        _make_pose(r_sh=(0.72, 0.06, -0.24), r_el=(-1.20, 0.0, -0.05), r_wr=(0.0, 0.0, -0.25), r_curls=_TWO, head_shake=-0.65, brow_furrow=0.35),
        _make_pose(r_sh=(0.72, 0.06, -0.24), r_el=(-1.20, 0.0, 0.08), r_wr=(0.0, 0.0, 0.25), r_curls=_PINCH, head_shake=0.65, brow_furrow=0.35),
    )
    add(
        "NOT",
        _make_pose(r_sh=(0.68, -0.12, -0.16), r_el=(-1.32, 0.0, 0.16), r_curls=_THUMB_UP, head_shake=-0.70, brow_furrow=0.45),
        _make_pose(r_sh=(0.70, 0.18, -0.32), r_el=(-1.02, 0.0, -0.18), r_curls=_OPEN, head_shake=0.70, brow_furrow=0.45),
    )
    add(
        "NEVER",
        _make_pose(r_sh=(0.68, -0.24, -0.12), r_el=(-1.42, 0.0, 0.22), r_curls=_FLAT_B, head_shake=-0.75, brow_furrow=0.55),
        _make_pose(r_sh=(0.66, 0.26, -0.34), r_el=(-0.92, 0.0, -0.26), r_curls=_FLAT_B, head_shake=0.75, brow_furrow=0.55),
    )
    add(
        "GOOD",
        _make_pose(r_sh=(0.72, -0.12, -0.20), r_el=(-1.42, 0.0, 0.10), r_curls=_THUMB_UP, mouth_smile=0.52),
        _make_pose(r_sh=(0.78, -0.06, -0.24), r_el=(-1.24, 0.0, 0.06), r_curls=_THUMB_UP, mouth_smile=0.58, head_nod=0.25),
    )
    add(
        "BAD",
        _make_pose(r_sh=(0.76, -0.16, -0.16), r_el=(-1.55, 0.0, 0.18), r_wr=(-0.10, 0.0, 0.0), r_curls=_FLAT_B, brow_furrow=0.40),
        _make_pose(r_sh=(0.60, 0.04, -0.22), r_el=(-1.05, 0.0, -0.12), r_wr=(0.45, 0.0, 0.28), r_curls=_FLAT_B, brow_furrow=0.48),
    )
    add(
        "HAPPY",
        _make_pose(l_sh=(0.56, 0.16, 0.24), l_el=(-1.48, 0.0, -0.22), r_sh=(0.56, -0.16, -0.24), r_el=(-1.48, 0.0, 0.22), l_curls=_OPEN, r_curls=_OPEN, mouth_smile=0.75),
        _make_pose(l_sh=(0.72, 0.12, 0.26), l_el=(-1.58, 0.0, -0.18), r_sh=(0.72, -0.12, -0.26), r_el=(-1.58, 0.0, 0.18), l_curls=_OPEN, r_curls=_OPEN, mouth_smile=0.80, brow_raise=0.25),
    )
    add("NICE", _make_pose(l_sh=(0.50, 0.22, 0.16), l_el=(-1.38, 0.0, -0.20), r_sh=(0.52, -0.20, -0.16), r_el=(-1.42, 0.0, 0.22), l_curls=_FLAT_B, r_curls=_FLAT_B, mouth_smile=0.42))

    # Question words (WH)
    add(
        "WHAT",
        _make_pose(l_sh=(0.54, -0.12, 0.34), l_el=(-1.12, 0.0, 0.18), r_sh=(0.54, 0.12, -0.34), r_el=(-1.12, 0.0, -0.18), l_curls=_OPEN, r_curls=_OPEN, l_spread=0.65, r_spread=0.65, l_wrist_rot=(-0.15, 0.0, -0.35), r_wrist_rot=(-0.15, 0.0, 0.35), brow_furrow=0.68),
        _make_pose(l_sh=(0.58, -0.18, 0.42), l_el=(-1.04, 0.0, 0.26), r_sh=(0.58, 0.18, -0.42), r_el=(-1.04, 0.0, -0.26), l_curls=_OPEN, r_curls=_OPEN, l_spread=0.75, r_spread=0.75, l_wrist_rot=(-0.22, 0.0, 0.22), r_wrist_rot=(-0.22, 0.0, -0.22), brow_furrow=0.72),
    )
    add(
        "WHERE",
        _make_pose(r_sh=(0.78, 0.08, -0.24), r_el=(-1.36, 0.0, -0.12), r_wr=(0.0, 0.0, -0.22), r_curls=_POINT, brow_furrow=0.68),
        _make_pose(r_sh=(0.78, 0.08, -0.24), r_el=(-1.36, 0.0, 0.10), r_wr=(0.0, 0.0, 0.22), r_curls=_POINT, brow_furrow=0.72),
    )
    add(
        "WHEN",
        _make_pose(l_sh=(0.62, 0.12, 0.18), l_el=(-1.30, 0.0, -0.14), r_sh=(0.70, -0.10, -0.22), r_el=(-1.32, 0.0, 0.12), l_curls=_POINT, r_curls=_POINT, brow_furrow=0.66),
        _make_pose(l_sh=(0.62, 0.12, 0.18), l_el=(-1.30, 0.0, -0.14), r_sh=(0.64, -0.16, -0.18), r_el=(-1.42, 0.0, 0.20), l_curls=_POINT, r_curls=_POINT, brow_furrow=0.70),
    )
    add(
        "WHO",
        _make_pose(r_sh=(0.82, -0.14, -0.16), r_el=(-1.62, 0.0, 0.12), r_curls=_POINT, brow_furrow=0.68, mouth_open=0.25),
        _make_pose(r_sh=(0.84, -0.06, -0.22), r_el=(-1.50, 0.0, 0.04), r_curls=_POINT, brow_furrow=0.72, mouth_open=0.15),
    )
    add(
        "WHY",
        _make_pose(r_sh=(1.02, -0.14, -0.22), r_el=(-1.66, 0.0, 0.16), r_curls=_OPEN, brow_furrow=0.72),
        _make_pose(r_sh=(0.82, 0.04, -0.28), r_el=(-1.20, 0.0, -0.06), r_curls=_Y_HAND, brow_furrow=0.75),
    )
    add(
        "HOW",
        _make_pose(l_sh=(0.56, 0.18, 0.22), l_el=(-1.32, 0.0, -0.18), r_sh=(0.56, -0.18, -0.22), r_el=(-1.32, 0.0, 0.18), l_curls=_CUP, r_curls=_CUP, brow_furrow=0.66),
        _make_pose(l_sh=(0.62, -0.05, 0.30), l_el=(-1.12, 0.0, 0.12), r_sh=(0.62, 0.05, -0.30), r_el=(-1.12, 0.0, -0.12), l_curls=_OPEN, r_curls=_OPEN, brow_furrow=0.70),
    )
    add(
        "WHICH",
        _make_pose(l_sh=(0.58, 0.06, 0.24), l_el=(-1.16, 0.0, 0.04), r_sh=(0.66, -0.06, -0.24), r_el=(-1.30, 0.0, -0.04), l_curls=_THUMB_UP, r_curls=_THUMB_UP, brow_furrow=0.65),
        _make_pose(l_sh=(0.66, 0.06, 0.24), l_el=(-1.30, 0.0, 0.04), r_sh=(0.58, -0.06, -0.24), r_el=(-1.16, 0.0, -0.04), l_curls=_THUMB_UP, r_curls=_THUMB_UP, brow_furrow=0.68),
    )

    # Time signs
    add(
        "TODAY",
        _make_pose(l_sh=(0.48, 0.06, 0.28), l_el=(-1.22, 0.0, 0.12), r_sh=(0.48, -0.06, -0.28), r_el=(-1.22, 0.0, -0.12), l_curls=_FLAT_B, r_curls=_FLAT_B, l_wrist_rot=(0.35, 0.0, 0.0), r_wrist_rot=(0.35, 0.0, 0.0)),
        _make_pose(l_sh=(0.40, 0.06, 0.26), l_el=(-1.06, 0.0, 0.10), r_sh=(0.40, -0.06, -0.26), r_el=(-1.06, 0.0, -0.10), l_curls=_FLAT_B, r_curls=_FLAT_B, l_wrist_rot=(0.42, 0.0, 0.0), r_wrist_rot=(0.42, 0.0, 0.0)),
    )
    add(
        "NOW",
        _make_pose(l_sh=(0.46, 0.08, 0.26), l_el=(-1.18, 0.0, 0.10), r_sh=(0.46, -0.08, -0.26), r_el=(-1.18, 0.0, -0.10), l_curls=_Y_HAND, r_curls=_Y_HAND),
        _make_pose(l_sh=(0.36, 0.08, 0.24), l_el=(-1.00, 0.0, 0.08), r_sh=(0.36, -0.08, -0.24), r_el=(-1.00, 0.0, -0.08), l_curls=_Y_HAND, r_curls=_Y_HAND),
    )
    add(
        "TOMORROW",
        _make_pose(r_sh=(0.82, -0.12, -0.18), r_el=(-1.62, 0.0, 0.18), r_curls=_POINT),
        _make_pose(r_sh=(0.90, 0.02, -0.12), r_el=(-0.82, 0.0, 0.04), r_curls=_POINT),
    )
    add(
        "YESTERDAY",
        _make_pose(r_sh=(0.82, -0.14, -0.22), r_el=(-1.60, 0.0, 0.16), r_curls=_THUMB_UP, head=(0.0, 0.06, 0.0)),
        _make_pose(r_sh=(0.76, -0.28, -0.34), r_el=(-1.82, 0.0, 0.22), r_curls=_THUMB_UP, head=(0.0, -0.08, 0.0)),
    )
    add(
        "LATER",
        _make_pose(r_sh=(0.68, 0.08, -0.24), r_el=(-1.32, 0.0, 0.04), r_curls=_OPEN),
        _make_pose(r_sh=(0.76, 0.14, -0.20), r_el=(-0.92, 0.0, -0.06), r_curls=_OPEN),
    )
    add(
        "MORNING",
        _make_pose(l_sh=(0.48, 0.24, 0.14), l_el=(-1.32, 0.0, -0.18), r_sh=(0.50, -0.10, -0.22), r_el=(-1.12, 0.0, 0.10), l_curls=_FLAT_B, r_curls=_FLAT_B),
        _make_pose(l_sh=(0.48, 0.24, 0.14), l_el=(-1.32, 0.0, -0.18), r_sh=(0.88, -0.04, -0.18), r_el=(-1.42, 0.0, 0.16), l_curls=_FLAT_B, r_curls=_FLAT_B, mouth_smile=0.25),
    )
    add(
        "EVENING",
        _make_pose(l_sh=(0.52, 0.22, 0.16), l_el=(-1.28, 0.0, -0.14), r_sh=(0.74, -0.08, -0.22), r_el=(-1.34, 0.0, 0.12), l_curls=_FLAT_B, r_curls=_FLAT_B),
        _make_pose(l_sh=(0.46, 0.22, 0.16), l_el=(-1.28, 0.0, -0.14), r_sh=(0.48, -0.12, -0.20), r_el=(-1.10, 0.0, 0.10), l_curls=_FLAT_B, r_curls=_FLAT_B),
    )
    add(
        "NIGHT",
        _make_pose(l_sh=(0.48, 0.22, 0.16), l_el=(-1.28, 0.0, -0.14), r_sh=(0.68, -0.10, -0.18), r_el=(-1.42, 0.0, 0.16), l_curls=_FLAT_B, r_curls=_CUP),
        _make_pose(l_sh=(0.42, 0.22, 0.16), l_el=(-1.28, 0.0, -0.14), r_sh=(0.48, -0.16, -0.14), r_el=(-1.56, 0.0, 0.22), l_curls=_FLAT_B, r_curls=_CUP),
    )
    add(
        "TIME",
        _make_pose(l_sh=(0.50, 0.24, 0.14), l_el=(-1.36, 0.0, -0.20), r_sh=(0.58, -0.16, -0.18), r_el=(-1.48, 0.0, 0.18), l_curls=_FLAT_B, r_curls=_POINT),
        _make_pose(l_sh=(0.50, 0.24, 0.14), l_el=(-1.36, 0.0, -0.20), r_sh=(0.52, -0.20, -0.14), r_el=(-1.54, 0.0, 0.24), l_curls=_FLAT_B, r_curls=_POINT),
    )
    add("DAY", _make_pose(l_sh=(0.46, 0.22, 0.14), l_el=(-1.32, 0.0, -0.16), r_sh=(0.66, -0.10, -0.18), r_el=(-1.42, 0.0, 0.14), l_curls=_FLAT_B, r_curls=_POINT))
    add("WEEK", _make_pose(l_sh=(0.50, 0.20, 0.16), l_el=(-1.28, 0.0, -0.18), r_sh=(0.54, -0.22, -0.16), r_el=(-1.36, 0.0, 0.20), l_curls=_FLAT_B, r_curls=_POINT))
    add("YEAR", _make_pose(l_sh=(0.52, 0.20, 0.18), l_el=(-1.32, 0.0, -0.18), r_sh=(0.58, -0.18, -0.20), r_el=(-1.40, 0.0, 0.18), l_curls=_FIST, r_curls=_FIST))

    # Actions & verbs
    add(
        "GO",
        _make_pose(l_sh=(0.56, 0.06, 0.22), l_el=(-1.16, 0.0, 0.12), r_sh=(0.56, -0.06, -0.22), r_el=(-1.16, 0.0, -0.12), l_curls=_POINT, r_curls=_POINT),
        _make_pose(l_sh=(0.76, 0.04, 0.18), l_el=(-0.72, 0.0, 0.08), r_sh=(0.76, -0.04, -0.18), r_el=(-0.72, 0.0, -0.08), l_curls=_POINT, r_curls=_POINT),
    )
    add(
        "COME",
        _make_pose(l_sh=(0.78, 0.04, 0.20), l_el=(-0.68, 0.0, 0.08), r_sh=(0.78, -0.04, -0.20), r_el=(-0.68, 0.0, -0.08), l_curls=_POINT, r_curls=_POINT),
        _make_pose(l_sh=(0.54, 0.10, 0.22), l_el=(-1.38, 0.0, -0.10), r_sh=(0.54, -0.10, -0.22), r_el=(-1.38, 0.0, 0.10), l_curls=_POINT, r_curls=_POINT),
    )
    add(
        "HELP",
        _make_pose(l_sh=(0.48, 0.16, 0.18), l_el=(-1.28, 0.0, -0.14), r_sh=(0.50, -0.16, -0.18), r_el=(-1.34, 0.0, 0.16), l_curls=_FLAT_B, r_curls=_THUMB_UP),
        _make_pose(l_sh=(0.68, 0.14, 0.18), l_el=(-1.34, 0.0, -0.12), r_sh=(0.70, -0.14, -0.18), r_el=(-1.40, 0.0, 0.14), l_curls=_FLAT_B, r_curls=_THUMB_UP),
    )
    add(
        "LEARN",
        _make_pose(l_sh=(0.52, 0.18, 0.18), l_el=(-1.32, 0.0, -0.14), r_sh=(0.56, -0.14, -0.20), r_el=(-1.34, 0.0, 0.12), l_curls=_FLAT_B, r_curls=_PINCH),
        _make_pose(l_sh=(0.52, 0.18, 0.18), l_el=(-1.32, 0.0, -0.14), r_sh=(0.98, -0.10, -0.20), r_el=(-1.68, 0.0, 0.18), l_curls=_FLAT_B, r_curls=_PINCH),
    )
    add(
        "STUDY",
        _make_pose(l_sh=(0.50, 0.18, 0.18), l_el=(-1.32, 0.0, -0.14), r_sh=(0.58, -0.12, -0.22), r_el=(-1.32, 0.0, 0.10), l_curls=_FLAT_B, r_curls=_OPEN, r_spread=0.65),
        _make_pose(l_sh=(0.50, 0.18, 0.18), l_el=(-1.32, 0.0, -0.14), r_sh=(0.62, -0.16, -0.18), r_el=(-1.42, 0.0, 0.18), l_curls=_FLAT_B, r_curls=_CUP, r_spread=0.45),
    )
    add(
        "WORK",
        _make_pose(l_sh=(0.48, 0.18, 0.18), l_el=(-1.36, 0.0, -0.16), r_sh=(0.58, -0.18, -0.18), r_el=(-1.48, 0.0, 0.18), l_curls=_FIST, r_curls=_FIST),
        _make_pose(l_sh=(0.48, 0.18, 0.18), l_el=(-1.36, 0.0, -0.16), r_sh=(0.48, -0.18, -0.18), r_el=(-1.34, 0.0, 0.16), l_curls=_FIST, r_curls=_FIST),
    )
    add(
        "STOP",
        _make_pose(l_sh=(0.52, 0.18, 0.18), l_el=(-1.28, 0.0, -0.14), r_sh=(0.76, -0.14, -0.18), r_el=(-1.32, 0.0, 0.14), l_curls=_FLAT_B, r_curls=_FLAT_B, r_wrist_rot=(0.0, 0.0, -0.6)),
        _make_pose(l_sh=(0.52, 0.18, 0.18), l_el=(-1.28, 0.0, -0.14), r_sh=(0.52, -0.18, -0.16), r_el=(-1.32, 0.0, 0.18), l_curls=_FLAT_B, r_curls=_FLAT_B, r_wrist_rot=(0.0, 0.0, -0.6)),
    )
    add(
        "WAIT",
        _make_pose(l_sh=(0.52, -0.02, 0.30), l_el=(-1.16, 0.0, 0.10), r_sh=(0.56, 0.02, -0.30), r_el=(-1.24, 0.0, -0.10), l_curls=_OPEN, r_curls=_OPEN, l_spread=0.6, r_spread=0.6),
        _make_pose(l_sh=(0.52, -0.02, 0.30), l_el=(-1.16, 0.0, 0.10), r_sh=(0.56, 0.02, -0.30), r_el=(-1.24, 0.0, -0.10), l_curls=_CUP, r_curls=_CUP, l_spread=0.55, r_spread=0.55),
    )
    add(
        "UNDERSTAND",
        _make_pose(r_sh=(0.94, -0.12, -0.22), r_el=(-1.64, 0.0, 0.16), r_curls=_FIST, brow_raise=0.20),
        _make_pose(r_sh=(0.98, -0.12, -0.22), r_el=(-1.62, 0.0, 0.16), r_curls=_POINT, brow_raise=0.42, head_nod=0.35),
    )
    add("KNOW", _make_pose(r_sh=(0.96, -0.16, -0.20), r_el=(-1.68, 0.0, 0.22), r_curls=_FLAT_B, head_nod=0.22))
    add(
        "EAT",
        _make_pose(r_sh=(0.74, -0.14, -0.16), r_el=(-1.56, 0.0, 0.16), r_curls=_PINCH, mouth_open=0.30),
        _make_pose(r_sh=(0.82, -0.16, -0.14), r_el=(-1.72, 0.0, 0.20), r_curls=_PINCH, mouth_open=0.12),
    )
    add(
        "DRINK",
        _make_pose(r_sh=(0.70, -0.10, -0.22), r_el=(-1.42, 0.0, 0.12), r_wr=(0.0, 0.0, 0.0), r_curls=_CUP, mouth_open=0.22),
        _make_pose(r_sh=(0.86, -0.12, -0.20), r_el=(-1.62, 0.0, 0.14), r_wr=(-0.38, 0.0, 0.0), r_curls=_CUP, mouth_open=0.32, head=(-0.08, 0.0, 0.0)),
    )
    add(
        "READ",
        _make_pose(l_sh=(0.50, 0.16, 0.18), l_el=(-1.32, 0.0, -0.14), r_sh=(0.54, -0.10, -0.22), r_el=(-1.36, 0.0, 0.10), l_curls=_FLAT_B, r_curls=_TWO),
        _make_pose(l_sh=(0.50, 0.16, 0.18), l_el=(-1.32, 0.0, -0.14), r_sh=(0.46, -0.14, -0.22), r_el=(-1.28, 0.0, 0.12), l_curls=_FLAT_B, r_curls=_TWO),
    )
    add(
        "WRITE",
        _make_pose(l_sh=(0.50, 0.18, 0.18), l_el=(-1.32, 0.0, -0.14), r_sh=(0.54, -0.14, -0.20), r_el=(-1.34, 0.0, 0.14), l_curls=_FLAT_B, r_curls=_PINCH),
        _make_pose(l_sh=(0.50, 0.18, 0.18), l_el=(-1.32, 0.0, -0.14), r_sh=(0.54, -0.02, -0.28), r_el=(-1.26, 0.0, 0.04), l_curls=_FLAT_B, r_curls=_PINCH),
    )
    add("SEE", _make_pose(r_sh=(0.88, -0.10, -0.22), r_el=(-1.56, 0.0, 0.12), r_curls=_TWO))
    add("WATCH", _make_pose(r_sh=(0.86, -0.08, -0.22), r_el=(-1.38, 0.0, 0.08), r_curls=_TWO))
    add("LISTEN", _make_pose(r_sh=(0.94, -0.12, -0.32), r_el=(-1.62, 0.0, 0.06), r_curls=_CUP, head=(0.0, 0.08, 0.10)))
    add("LIKE", _make_pose(r_sh=(0.50, -0.24, -0.14), r_el=(-1.58, 0.0, 0.28), r_curls=_PINCH, mouth_smile=0.40))
    add("LOVE", _make_pose(l_sh=(0.54, 0.30, 0.12), l_el=(-1.68, 0.0, -0.34), r_sh=(0.54, -0.30, -0.12), r_el=(-1.68, 0.0, 0.34), l_curls=_FIST, r_curls=_FIST, mouth_smile=0.65))
    add("WANT", _make_pose(l_sh=(0.64, 0.0, 0.26), l_el=(-0.92, 0.0, 0.08), r_sh=(0.64, 0.0, -0.26), r_el=(-0.92, 0.0, -0.08), l_curls=_CUP, r_curls=_CUP))
    add("NEED", _make_pose(r_sh=(0.66, 0.0, -0.22), r_el=(-1.18, 0.0, 0.06), r_curls=_POINT))
    add("MEET", _make_pose(l_sh=(0.58, 0.16, 0.24), l_el=(-1.28, 0.0, -0.10), r_sh=(0.58, -0.16, -0.24), r_el=(-1.28, 0.0, 0.10), l_curls=_POINT, r_curls=_POINT, mouth_smile=0.35))

    # Nouns & domain concepts
    add(
        "NAME",
        _make_pose(l_sh=(0.58, 0.18, 0.20), l_el=(-1.34, 0.0, -0.16), r_sh=(0.64, -0.16, -0.20), r_el=(-1.38, 0.0, 0.16), l_curls=_TWO, r_curls=_TWO),
        _make_pose(l_sh=(0.58, 0.18, 0.20), l_el=(-1.34, 0.0, -0.16), r_sh=(0.58, -0.20, -0.16), r_el=(-1.44, 0.0, 0.20), l_curls=_TWO, r_curls=_TWO),
    )
    add(
        "BOOK",
        _make_pose(l_sh=(0.54, 0.18, 0.18), l_el=(-1.36, 0.0, -0.16), r_sh=(0.54, -0.18, -0.18), r_el=(-1.36, 0.0, 0.16), l_curls=_FLAT_B, r_curls=_FLAT_B),
        _make_pose(l_sh=(0.54, 0.02, 0.30), l_el=(-1.20, 0.0, 0.08), r_sh=(0.54, -0.02, -0.30), r_el=(-1.20, 0.0, -0.08), l_curls=_FLAT_B, r_curls=_FLAT_B),
    )
    add("WATER", _make_pose(r_sh=(0.78, -0.12, -0.18), r_el=(-1.58, 0.0, 0.16), r_curls=(0.75, 0.06, 0.06, 0.06, 0.88), r_spread=0.55))
    add(
        "HOME",
        _make_pose(l_sh=(0.74, 0.18, 0.24), l_el=(-1.44, 0.0, -0.18), r_sh=(0.74, -0.18, -0.24), r_el=(-1.44, 0.0, 0.18), l_curls=_FLAT_B, r_curls=_FLAT_B),
        _make_pose(l_sh=(0.58, 0.12, 0.30), l_el=(-1.26, 0.0, -0.06), r_sh=(0.58, -0.12, -0.30), r_el=(-1.26, 0.0, 0.06), l_curls=_FLAT_B, r_curls=_FLAT_B),
    )
    add("HOUSE", entries["HOME"].keyframes[0][1], entries["HOME"].keyframes[1][1])
    add(
        "SCHOOL",
        _make_pose(l_sh=(0.54, 0.14, 0.20), l_el=(-1.28, 0.0, -0.14), r_sh=(0.58, -0.14, -0.20), r_el=(-1.32, 0.0, 0.14), l_curls=_FLAT_B, r_curls=_FLAT_B),
        _make_pose(l_sh=(0.50, 0.20, 0.16), l_el=(-1.36, 0.0, -0.20), r_sh=(0.50, -0.20, -0.16), r_el=(-1.36, 0.0, 0.20), l_curls=_FLAT_B, r_curls=_FLAT_B),
    )
    add(
        "FRIEND",
        _make_pose(l_sh=(0.56, 0.18, 0.18), l_el=(-1.38, 0.0, -0.16), r_sh=(0.56, -0.18, -0.18), r_el=(-1.38, 0.0, 0.16), l_curls=_POINT, r_curls=_POINT, mouth_smile=0.40),
        _make_pose(l_sh=(0.58, 0.14, 0.22), l_el=(-1.34, 0.0, -0.10), r_sh=(0.58, -0.14, -0.22), r_el=(-1.34, 0.0, 0.10), l_curls=_CUP, r_curls=_CUP, mouth_smile=0.45),
    )
    add("INDIA", _make_pose(r_sh=(1.02, -0.14, -0.18), r_el=(-1.68, 0.0, 0.18), r_curls=_THUMB_UP, head_nod=0.20))
    add(
        "LANGUAGE",
        _make_pose(l_sh=(0.56, 0.16, 0.26), l_el=(-1.28, 0.0, -0.10), r_sh=(0.56, -0.16, -0.26), r_el=(-1.28, 0.0, 0.10), l_curls=(0.05, 0.05, 0.88, 0.90, 0.90), r_curls=(0.05, 0.05, 0.88, 0.90, 0.90)),
        _make_pose(l_sh=(0.56, -0.02, 0.34), l_el=(-1.16, 0.0, 0.12), r_sh=(0.56, 0.02, -0.34), r_el=(-1.16, 0.0, -0.12), l_curls=(0.05, 0.05, 0.88, 0.90, 0.90), r_curls=(0.05, 0.05, 0.88, 0.90, 0.90)),
    )
    add(
        "SIGN",
        _make_pose(l_sh=(0.52, 0.10, 0.26), l_el=(-1.22, 0.0, 0.04), r_sh=(0.64, -0.10, -0.26), r_el=(-1.38, 0.0, -0.04), l_curls=_POINT, r_curls=_POINT),
        _make_pose(l_sh=(0.64, 0.10, 0.26), l_el=(-1.38, 0.0, 0.04), r_sh=(0.52, -0.10, -0.26), r_el=(-1.22, 0.0, -0.04), l_curls=_POINT, r_curls=_POINT),
    )
    add(
        "CAPTION",
        _make_pose(l_sh=(0.48, 0.22, 0.18), l_el=(-1.34, 0.0, -0.14), r_sh=(0.48, -0.22, -0.18), r_el=(-1.34, 0.0, 0.14), l_curls=_PINCH, r_curls=_PINCH),
        _make_pose(l_sh=(0.48, -0.04, 0.34), l_el=(-1.16, 0.0, 0.16), r_sh=(0.48, 0.04, -0.34), r_el=(-1.16, 0.0, -0.16), l_curls=_PINCH, r_curls=_PINCH),
    )
    add(
        "VIDEO",
        _make_pose(l_sh=(0.56, 0.04, 0.28), l_el=(-1.26, 0.0, 0.06), r_sh=(0.56, -0.04, -0.28), r_el=(-1.26, 0.0, -0.06), l_curls=(0.05, 0.05, 0.88, 0.90, 0.90), r_curls=(0.05, 0.05, 0.88, 0.90, 0.90)),
        _make_pose(l_sh=(0.64, 0.08, 0.26), l_el=(-1.36, 0.0, 0.02), r_sh=(0.64, -0.08, -0.26), r_el=(-1.36, 0.0, -0.02), l_curls=(0.05, 0.05, 0.88, 0.90, 0.90), r_curls=(0.05, 0.05, 0.88, 0.90, 0.90)),
    )
    add("FAMILY", _make_pose(l_sh=(0.56, 0.18, 0.22), l_el=(-1.34, 0.0, -0.16), r_sh=(0.56, -0.18, -0.22), r_el=(-1.34, 0.0, 0.16), l_curls=_PINCH, r_curls=_PINCH))

    # Common aliases mapped to procedural baseline entries.
    entries["THANKS"] = entries["THANK"]
    entries["HI"] = entries["HELLO"]
    return entries


PROCEDURAL_BASELINE_BANK: dict[str, LexiconEntry] = _build_procedural_bank()


def _char_curls(ch: str) -> tuple[float, float, float, float, float]:
    """Deterministic placeholder finger curls for OOV fingerspelling visualization."""
    code = ord(ch)
    return (
        round(0.15 + ((code * 3) % 7) * 0.11, 3),
        round(0.08 + ((code * 5) % 8) * 0.11, 3),
        round(0.10 + ((code * 7) % 8) * 0.11, 3),
        round(0.12 + ((code * 11) % 8) * 0.11, 3),
        round(0.12 + ((code * 13) % 8) * 0.11, 3),
    )


def make_fingerspell_keyframes(word: str) -> list[tuple[float, PoseState]]:
    """Build clearly labeled alternating two-hand placeholder frames (up to 6 chars)."""
    chars = [ch for ch in word.upper() if ch.isalnum()][:6]
    if not chars:
        chars = ["?"]

    keyframes: list[tuple[float, PoseState]] = []
    n = len(chars)
    for idx, ch in enumerate(chars):
        t_pos = 0.0 if n == 1 else idx / float(n - 1)
        curls = _char_curls(ch)
        alt = 1.0 if idx % 2 == 0 else -1.0
        keyframes.append(
            (
                t_pos,
                _make_pose(
                    l_sh=(0.64 + 0.05 * alt, 0.12, 0.24),
                    l_el=(-1.34 + 0.06 * alt, 0.0, -0.08),
                    r_sh=(0.68 - 0.04 * alt, -0.10, -0.24),
                    r_el=(-1.38 - 0.06 * alt, 0.0, 0.08),
                    l_curls=(curls[4], curls[0], curls[1], curls[2], curls[3]),
                    r_curls=curls,
                    l_spread=0.32,
                    r_spread=0.38,
                    r_wrist_rot=(0.05 * alt, 0.0, 0.12 * alt),
                    head=(0.0, 0.03 * alt, 0.0),
                ),
            )
        )
    if len(keyframes) == 1:
        keyframes.append((1.0, keyframes[0][1]))
    return keyframes


def _default_manifest_path() -> Path:
    # packages/pipeline/isl_caption/lexicon.py -> repo_root/data/lexicon/manifest.json
    return Path(__file__).resolve().parents[3] / "data" / "lexicon" / "manifest.json"


def _load_json_keyframes(file_path: Path) -> list[tuple[float, PoseState]]:
    raw = json.loads(file_path.read_text(encoding="utf-8"))
    if isinstance(raw, dict) and "keyframes" in raw and isinstance(raw["keyframes"], list):
        items = raw["keyframes"]
        kfs: list[tuple[float, PoseState]] = []
        for idx, item in enumerate(items):
            t_val = float(item.get("t", idx / max(1, len(items) - 1)))
            pose_raw = item.get("pose", item)
            kfs.append((t_val, PoseState.from_dict(pose_raw)))
        if kfs:
            max_t = max(t for t, _ in kfs)
            if max_t > 1.0:
                kfs = [(t / max_t, p) for t, p in kfs]
        return kfs
    if isinstance(raw, dict) and "frames" in raw and isinstance(raw["frames"], list):
        frames = raw["frames"]
        kfs = []
        for idx, item in enumerate(frames):
            t_val = float(item.get("t", idx / max(1, len(frames) - 1)))
            pose_raw = item.get("pose", item)
            kfs.append((t_val, PoseState.from_dict(pose_raw)))
        if kfs:
            max_t = max(t for t, _ in kfs)
            if max_t > 1.0:
                kfs = [(t / max_t, p) for t, p in kfs]
        return kfs
    if isinstance(raw, dict) and ("upper_body" in raw or "left_hand_landmarks" in raw or "right_hand_landmarks" in raw):
        pose_dict = {
            "upper_body": raw.get("upper_body", NEUTRAL_IDLE_POSE.upper_body),
            "left_hand_curls": raw.get("left_hand_curls", NEUTRAL_IDLE_POSE.left_hand_curls),
            "right_hand_curls": raw.get("right_hand_curls", NEUTRAL_IDLE_POSE.right_hand_curls),
            "left_hand_spread": raw.get("left_hand_spread", NEUTRAL_IDLE_POSE.left_hand_spread),
            "right_hand_spread": raw.get("right_hand_spread", NEUTRAL_IDLE_POSE.right_hand_spread),
            "left_wrist_rot": raw.get("left_wrist_rot", NEUTRAL_IDLE_POSE.left_wrist_rot),
            "right_wrist_rot": raw.get("right_wrist_rot", NEUTRAL_IDLE_POSE.right_wrist_rot),
            "left_hand_landmarks": raw.get("left_hand_landmarks"),
            "right_hand_landmarks": raw.get("right_hand_landmarks"),
            "face": raw.get("face", NEUTRAL_IDLE_POSE.face.to_dict()),
        }
        pose = PoseState.from_dict(pose_dict)
        return [(0.0, pose), (1.0, pose)]
    raise ValueError(f"Unrecognized JSON pose format in {file_path}")


class Lexicon:
    """Combines optional local CC BY 4.0 captures with the procedural baseline preview bank."""

    def __init__(
        self,
        manifest_path: str | Path | None = None,
        *,
        allow_non_commercial: bool = False,
        auto_discover: bool = True,
    ) -> None:
        self.allow_non_commercial = allow_non_commercial
        self.local_entries: dict[str, LexiconEntry] = {}
        self._local_candidates: dict[str, list[LexiconEntry]] = {}
        self._failed_candidates: set[int] = set()
        self._consent_gate = RuntimeConsentGate()
        self._consent_fields: dict[int, dict[str, Any]] = {}
        self._reported_consent_denials: set[tuple[int, str]] = set()
        self.baseline_entries: dict[str, LexiconEntry] = dict(PROCEDURAL_BASELINE_BANK)
        self.refused_entries: list[dict[str, str]] = []
        self.warnings: list[str] = []
        self.manifest_path: Path | None = None

        target: Path | None = None
        if manifest_path is not None:
            target = Path(manifest_path)
        elif auto_discover:
            candidate = _default_manifest_path()
            if candidate.exists():
                target = candidate

        if target is not None and target.exists():
            self.load_manifest(target, allow_non_commercial=allow_non_commercial)
        elif manifest_path is not None:
            self._warn("manifest_missing")

    def _warn(self, code: str, capture_id: str | None = None, *,
              exc: Exception | None = None, denial: str | None = None) -> str:
        # IDs are generated from the manifest's one-based entry ordinal, not
        # supplied filenames or IDs. They are only stable until manifest reload.
        ref = capture_id if capture_id and re.fullmatch(r"capture-[0-9]{1,12}", capture_id) else None
        label = f" {ref}" if ref else ""
        safe_denial = _CONSENT_REASONS.get(denial, "consent not verified") if denial else None
        reason = f" ({safe_denial})" if safe_denial else ""
        warning = f"[{code}{label}] {_CAPTURE_WARNINGS[code]}{reason}"
        if warning not in self.warnings:
            self.warnings.append(warning)
        # Operators can find the manifest entry by ordinal and reproduce the
        # parser locally; do not put raw exception strings, captions or paths
        # into logs that may themselves later be shared.
        _LOGGER.debug("Lexicon diagnostic: code=%s capture_id=%s exception_type=%s",
                      code, ref, type(exc).__name__ if exc is not None else None)
        return warning

    def load_manifest(self, manifest_path: str | Path, *, allow_non_commercial: bool = False) -> None:
        path = Path(manifest_path)
        self.manifest_path = path
        raw = json.loads(path.read_text(encoding="utf-8"))
        entries_raw = raw.get("entries", raw) if isinstance(raw, dict) else raw
        if isinstance(entries_raw, dict):
            iterable = [{"gloss": key, **(val if isinstance(val, dict) else {"path": val})} for key, val in entries_raw.items()]
        elif isinstance(entries_raw, list):
            iterable = entries_raw
        else:
            raise ValueError(f"Invalid lexicon manifest structure in {path}")

        manifest_dir = path.parent
        manifest_license = raw.get("license", "") if isinstance(raw, dict) else ""
        manifest_dataset = (
            raw.get("source_dataset") or raw.get("dataset") or "custom"
            if isinstance(raw, dict)
            else "custom"
        )

        self.local_entries.clear()
        self._local_candidates.clear()
        self._failed_candidates.clear()
        self._consent_fields.clear()
        self._reported_consent_denials.clear()
        for ordinal, item in enumerate(iterable, start=1):
            capture_id = f"capture-{ordinal:04d}"
            if not isinstance(item, dict):
                continue
            if item.get("example_only"):
                continue
            gloss = str(item.get("gloss", "")).strip().upper()
            if not gloss:
                continue
            license_str = str(item.get("license") or manifest_license or "").strip()
            commercial_ok = (
                item["commercial_safe"]
                if "commercial_safe" in item
                else item.get("commercial_ok")
            )
            if not is_approved_commercial_license(license_str, commercial_ok) and not allow_non_commercial:
                reason = self._warn("license_denied", capture_id)
                self.refused_entries.append({"gloss": gloss, "license": license_str, "reason": reason,
                                             "capture_id": capture_id})
                continue

            dataset = str(item.get("source_dataset") or item.get("dataset") or manifest_dataset or "custom")
            consent_fields = {
                "signer_id": item.get("signer_id"),
                "consent_version": item.get("consent_version"),
                "commercial_safe": commercial_ok,
            }
            denial = self._consent_gate.denial(
                consent_fields, dataset=dataset, license=license_str,
                require_commercial=not allow_non_commercial,
            )
            if denial:
                reason = self._warn("consent_denied", capture_id, denial=denial)
                self.refused_entries.append({"gloss": gloss, "license": license_str, "reason": reason,
                                             "capture_id": capture_id})
                continue
            pose_file_rel = item.get("pose_path") or item.get("path")
            kfs: list[tuple[float, PoseState]] = []
            resolved_pose_path: str | None = None

            if isinstance(item.get("keyframes"), list):
                try:
                    for idx, kf in enumerate(item["keyframes"]):
                        t_val = float(kf.get("t", idx / max(1, len(item["keyframes"]) - 1)))
                        if not math.isfinite(t_val) or not 0.0 <= t_val <= 1.0:
                            raise ValueError("invalid keyframe timestamp")
                        kfs.append((t_val, PoseState.from_dict(kf.get("pose", kf))))
                except (AttributeError, TypeError, ValueError) as exc:
                    self._warn("inline_invalid", capture_id, exc=exc)
                    continue
            elif pose_file_rel:
                pose_path = Path(str(pose_file_rel))
                if not pose_path.is_absolute():
                    pose_path = manifest_dir / pose_path
                # Manifest paths are local, but must not escape the manifest's asset root
                # even via absolute paths or symlinks.
                pose_path = pose_path.resolve()
                if not pose_path.is_relative_to(manifest_dir.resolve()):
                    self._warn("path_outside", capture_id)
                    continue
                resolved_pose_path = str(pose_path)
                if pose_path.is_file():
                    if pose_path.suffix.lower() not in {".json", ".pose"}:
                        self._warn("extension_unsupported", capture_id)
                        continue
                else:
                    self._warn("file_missing", capture_id)
                    continue

            if not kfs and not resolved_pose_path:
                self._warn("keyframes_missing", capture_id)
                continue

            if kfs:
                kfs.sort(key=lambda pair: pair[0])
            candidate = LexiconEntry(
                gloss=gloss,
                pose_source="lexicon",
                license=license_str or "UNKNOWN",
                source_dataset=dataset,
                keyframes=kfs,
                pose_path=resolved_pose_path,
                notes=str(item.get("notes", "")),
                commercial_safe=is_approved_commercial_license(license_str, commercial_ok),
                capture_id=capture_id,
            )
            self._consent_fields[id(candidate)] = consent_fields
            self._local_candidates.setdefault(gloss, []).append(candidate)
            self.local_entries[gloss] = candidate

    def _consent_allowed(self, entry: LexiconEntry) -> bool:
        fields = self._consent_fields.get(id(entry), {})
        denial = self._consent_gate.denial(fields, dataset=entry.source_dataset,
                                           license=entry.license,
                                           require_commercial=not self.allow_non_commercial)
        if denial:
            key = (id(entry), denial)
            if key not in self._reported_consent_denials:
                self._reported_consent_denials.add(key)
                self._warn("consent_denied", entry.capture_id, denial=denial)
            return False
        return True

    def _ensure_loaded(self, entry: LexiconEntry) -> bool:
        """Lazily load pose keyframes from disk on first access."""
        if entry.keyframes:
            return True
        if id(entry) in self._failed_candidates:
            return False
        if not entry.pose_path:
            return False
        pose_path = Path(entry.pose_path)
        if not pose_path.exists():
            self._warn("file_missing", entry.capture_id)
            return False
        try:
            from .pose_io import load_pose_file

            kfs = load_pose_file(pose_path)
        except ImportError as exc:
            self._warn("import_unavailable", entry.capture_id, exc=exc)
            return False
        except Exception as exc:
            self._warn("parse_failed", entry.capture_id, exc=exc)
            return False
        if not kfs:
            self._warn("keyframes_missing", entry.capture_id)
            return False
        if any(not math.isfinite(t) or not 0.0 <= t <= 1.0 for t, _ in kfs):
            self._warn("timestamp_invalid", entry.capture_id)
            return False
        try:
            for _, pose in kfs:
                pose.validate()
        except (TypeError, ValueError) as exc:
            self._warn("pose_invalid", entry.capture_id, exc=exc)
            return False
        kfs.sort(key=lambda pair: pair[0])
        entry.keyframes = kfs
        return True

    def resolve_pose_source(self, gloss: str) -> PoseSource:
        entry = self.get_entry(gloss)
        return entry.pose_source if entry is not None else "fingerspell_placeholder"

    def get_entry(self, gloss: str) -> LexiconEntry | None:
        key = gloss.upper()
        # Prefer the selected capture, then other captures of the same gloss.
        # Cache failed candidates for this manifest lifetime; reload to retry
        # after fetching missing Git LFS objects or installing pose-format.
        for entry in reversed(self._local_candidates.get(key, [])):
            if not self._consent_allowed(entry):
                continue
            if self._ensure_loaded(entry):
                self.local_entries[key] = entry
                return entry
            self._failed_candidates.add(id(entry))
        return self.baseline_entries.get(key)

    def sample_pose(self, gloss: str, progress: float = 0.5) -> PoseState:
        entry = self.get_entry(gloss)
        if entry is not None:
            return _sample_keyframes(entry.keyframes, progress)
        # Unknown words are text-only. Hash-generated handshapes are not
        # the two-handed ISL alphabet and must not be played as a sign.
        return NEUTRAL_IDLE_POSE

    def list_entries(self) -> list[dict[str, Any]]:
        seen: set[str] = set()
        items: list[dict[str, Any]] = []
        for gloss in sorted(self.local_entries):
            entry = self.local_entries[gloss]
            if id(entry) not in self._failed_candidates and self._consent_allowed(entry):
                seen.add(gloss)
                items.append(entry.to_metadata())
        for gloss in sorted(self.baseline_entries):
            if gloss in seen:
                continue
            items.append(self.baseline_entries[gloss].to_metadata())
        return items

    def summary(self) -> dict[str, Any]:
        entries = self.list_entries()
        return {
            "manifest_path": str(self.manifest_path) if self.manifest_path else None,
            "local_count": sum(item["pose_source"] == "lexicon" for item in entries),
            "loaded_local_count": sum(item["pose_source"] == "lexicon" and item["keyframe_count"] > 0 for item in entries),
            "configured_local_count": len(self.local_entries),
            "runtime_consent_mode": "strict" if self._consent_gate.strict else "custom_recordings_only",
            "procedural_baseline_count": len(self.baseline_entries),
            "total_entries": len(entries),
            "refused_entries": list(self.refused_entries),
            "warnings": list(self.warnings),
            "entries": entries,
        }

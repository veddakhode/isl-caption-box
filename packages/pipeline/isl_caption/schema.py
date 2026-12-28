"""Strict dataclasses and validation for the CaptionPlan v1.0.0 JSON contract."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from typing import Any, Literal

def resolve_wrist_rotation(base: list[float], extra: list[float]) -> list[float]:
    """Resolve legacy exact mirrors once; otherwise retain distinct XYZ offsets."""
    return list(base) if base == extra else [base[i] + extra[i] for i in range(3)]


SCHEMA_VERSION = "1.0.0"

TokenType = Literal["time", "topic", "sign", "fingerspell", "wh", "neg"]
PoseSource = Literal["lexicon", "procedural_baseline", "fingerspell_placeholder"]
NMMTag = Literal["neutral", "topic", "yn_question", "wh_question", "negation"]
TranslationBackend = Literal[
    "indictrans2",
    "identity_en",
    "heuristic_fallback",
    "passthrough_demo",
]

VALID_TOKEN_TYPES: tuple[TokenType, ...] = (
    "time",
    "topic",
    "sign",
    "fingerspell",
    "wh",
    "neg",
)
VALID_POSE_SOURCES: tuple[PoseSource, ...] = (
    "lexicon",
    "procedural_baseline",
    "fingerspell_placeholder",
)
VALID_NMM_TAGS: tuple[NMMTag, ...] = (
    "neutral",
    "topic",
    "yn_question",
    "wh_question",
    "negation",
)
VALID_TRANSLATION_BACKENDS: tuple[TranslationBackend, ...] = (
    "indictrans2",
    "identity_en",
    "heuristic_fallback",
    "passthrough_demo",
)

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

FACE_ZERO_ONE_KEYS: tuple[str, ...] = (
    "brow_raise",
    "brow_furrow",
    "blink",
    "mouth_open",
    "mouth_smile",
)
FACE_BIPOLAR_KEYS: tuple[str, ...] = ("head_nod", "head_shake")

_TIMING_EPS = 1e-3


def clamp(value: float, low: float, high: float) -> float:
    """Clamp a finite numeric value to [low, high]."""
    if value < low:
        return low
    if value > high:
        return high
    return value


def _check_finite_number(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number, got {type(value).__name__}")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return result


def _check_range(name: str, value: Any, low: float, high: float) -> float:
    num = _check_finite_number(name, value)
    if num < low - 1e-6 or num > high + 1e-6:
        raise ValueError(f"{name} must be within [{low}, {high}], got {num}")
    return num


def _check_vec(name: str, value: Any, length: int) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        raise ValueError(f"{name} must be a sequence of {length} numbers")
    return [_check_finite_number(f"{name}[{i}]", item) for i, item in enumerate(value)]


def _check_landmarks(name: str, value: Any) -> list[list[float]] | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)) or len(value) != 21:
        raise ValueError(f"{name} must be None or a sequence of 21 [x, y, z] points")
    return [_check_vec(f"{name}[{i}]", pt, 3) for i, pt in enumerate(value)]


def _r(value: float, digits: int = 5) -> float:
    return round(float(value), digits)


@dataclass(slots=True)
class FaceState:
    """Facial expression and head gesture channels for NMM rendering."""

    brow_raise: float = 0.0
    brow_furrow: float = 0.0
    blink: float = 0.0
    mouth_open: float = 0.0
    mouth_smile: float = 0.0
    head_nod: float = 0.0
    head_shake: float = 0.0

    def validate(self) -> None:
        for key in FACE_ZERO_ONE_KEYS:
            _check_range(f"face.{key}", getattr(self, key), 0.0, 1.0)
        for key in FACE_BIPOLAR_KEYS:
            _check_range(f"face.{key}", getattr(self, key), -1.0, 1.0)

    def to_dict(self) -> dict[str, float]:
        self.validate()
        return {
            "brow_raise": _r(self.brow_raise),
            "brow_furrow": _r(self.brow_furrow),
            "blink": _r(self.blink),
            "mouth_open": _r(self.mouth_open),
            "mouth_smile": _r(self.mouth_smile),
            "head_nod": _r(self.head_nod),
            "head_shake": _r(self.head_shake),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> FaceState:
        obj = cls(
            brow_raise=_check_range("face.brow_raise", data.get("brow_raise", 0.0), 0.0, 1.0),
            brow_furrow=_check_range("face.brow_furrow", data.get("brow_furrow", 0.0), 0.0, 1.0),
            blink=_check_range("face.blink", data.get("blink", 0.0), 0.0, 1.0),
            mouth_open=_check_range("face.mouth_open", data.get("mouth_open", 0.0), 0.0, 1.0),
            mouth_smile=_check_range("face.mouth_smile", data.get("mouth_smile", 0.0), 0.0, 1.0),
            head_nod=_check_range("face.head_nod", data.get("head_nod", 0.0), -1.0, 1.0),
            head_shake=_check_range("face.head_shake", data.get("head_shake", 0.0), -1.0, 1.0),
        )
        obj.validate()
        return obj


def _default_upper_body() -> dict[str, list[float]]:
    return {joint: [0.0, 0.0, 0.0] for joint in UPPER_BODY_JOINTS}


@dataclass(slots=True)
class PoseState:
    """Upper-body articulated joint rotations, hand curls, optional landmarks, and face."""

    upper_body: dict[str, list[float]] = field(default_factory=_default_upper_body)
    left_hand_curls: list[float] = field(default_factory=lambda: [0.15, 0.15, 0.15, 0.15, 0.15])
    right_hand_curls: list[float] = field(default_factory=lambda: [0.15, 0.15, 0.15, 0.15, 0.15])
    left_hand_spread: float = 0.2
    right_hand_spread: float = 0.2
    left_wrist_rot: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    right_wrist_rot: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    left_hand_landmarks: list[list[float]] | None = None
    right_hand_landmarks: list[list[float]] | None = None
    face: FaceState = field(default_factory=FaceState)

    def validate(self) -> None:
        if not isinstance(self.upper_body, dict):
            raise ValueError("pose.upper_body must be a dict")
        missing = [joint for joint in UPPER_BODY_JOINTS if joint not in self.upper_body]
        if missing:
            raise ValueError(f"pose.upper_body is missing required joints: {missing}")
        for joint in UPPER_BODY_JOINTS:
            _check_vec(f"pose.upper_body.{joint}", self.upper_body[joint], 3)

        l_curls = _check_vec("pose.left_hand_curls", self.left_hand_curls, 5)
        r_curls = _check_vec("pose.right_hand_curls", self.right_hand_curls, 5)
        for i, val in enumerate(l_curls):
            _check_range(f"pose.left_hand_curls[{i}]", val, 0.0, 1.0)
        for i, val in enumerate(r_curls):
            _check_range(f"pose.right_hand_curls[{i}]", val, 0.0, 1.0)

        _check_range("pose.left_hand_spread", self.left_hand_spread, 0.0, 1.0)
        _check_range("pose.right_hand_spread", self.right_hand_spread, 0.0, 1.0)
        _check_vec("pose.left_wrist_rot", self.left_wrist_rot, 3)
        _check_vec("pose.right_wrist_rot", self.right_wrist_rot, 3)
        _check_landmarks("pose.left_hand_landmarks", self.left_hand_landmarks)
        _check_landmarks("pose.right_hand_landmarks", self.right_hand_landmarks)
        if not isinstance(self.face, FaceState):
            raise ValueError("pose.face must be a FaceState instance")
        self.face.validate()

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        result: dict[str, Any] = {
            "upper_body": {
                joint: [_r(c) for c in self.upper_body[joint]]
                for joint in UPPER_BODY_JOINTS
            },
            "left_hand_curls": [_r(c) for c in self.left_hand_curls],
            "right_hand_curls": [_r(c) for c in self.right_hand_curls],
            "left_hand_spread": _r(self.left_hand_spread),
            "right_hand_spread": _r(self.right_hand_spread),
            "left_wrist_rot": [_r(c) for c in self.left_wrist_rot],
            "right_wrist_rot": [_r(c) for c in self.right_wrist_rot],
            "left_hand_landmarks": (
                [[_r(c) for c in pt] for pt in self.left_hand_landmarks]
                if self.left_hand_landmarks is not None
                else None
            ),
            "right_hand_landmarks": (
                [[_r(c) for c in pt] for pt in self.right_hand_landmarks]
                if self.right_hand_landmarks is not None
                else None
            ),
            "face": self.face.to_dict(),
        }
        return result

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PoseState:
        upper_raw = data.get("upper_body")
        if not isinstance(upper_raw, dict):
            raise ValueError("pose.upper_body must be a dict")
        upper = {
            joint: _check_vec(f"pose.upper_body.{joint}", upper_raw.get(joint), 3)
            for joint in UPPER_BODY_JOINTS
        }
        face_raw = data.get("face", {})
        face = face_raw if isinstance(face_raw, FaceState) else FaceState.from_dict(face_raw)
        obj = cls(
            upper_body=upper,
            left_hand_curls=_check_vec("pose.left_hand_curls", data.get("left_hand_curls"), 5),
            right_hand_curls=_check_vec("pose.right_hand_curls", data.get("right_hand_curls"), 5),
            left_hand_spread=_check_range("pose.left_hand_spread", data.get("left_hand_spread", 0.0), 0.0, 1.0),
            right_hand_spread=_check_range("pose.right_hand_spread", data.get("right_hand_spread", 0.0), 0.0, 1.0),
            left_wrist_rot=_check_vec("pose.left_wrist_rot", data.get("left_wrist_rot", [0.0, 0.0, 0.0]), 3),
            right_wrist_rot=_check_vec("pose.right_wrist_rot", data.get("right_wrist_rot", [0.0, 0.0, 0.0]), 3),
            left_hand_landmarks=_check_landmarks("pose.left_hand_landmarks", data.get("left_hand_landmarks")),
            right_hand_landmarks=_check_landmarks("pose.right_hand_landmarks", data.get("right_hand_landmarks")),
            face=face,
        )
        obj.validate()
        return obj


@dataclass(slots=True)
class PoseFrame:
    """Single sampled animation frame in the CaptionPlan timeline."""

    t: float
    cue_id: str | None
    active_gloss: str | None
    active_token_type: TokenType | None
    pose: PoseState

    def validate(self) -> None:
        t_val = _check_finite_number("frame.t", self.t)
        if t_val < -1e-6:
            raise ValueError(f"frame.t must be >= 0, got {t_val}")
        if self.cue_id is not None and not isinstance(self.cue_id, str):
            raise ValueError("frame.cue_id must be a string or None")
        if self.active_gloss is not None and not isinstance(self.active_gloss, str):
            raise ValueError("frame.active_gloss must be a string or None")
        if self.active_token_type is not None and self.active_token_type not in VALID_TOKEN_TYPES:
            raise ValueError(
                f"frame.active_token_type must be one of {VALID_TOKEN_TYPES} or None, "
                f"got {self.active_token_type!r}"
            )
        if not isinstance(self.pose, PoseState):
            raise ValueError("frame.pose must be a PoseState instance")
        self.pose.validate()

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "t": _r(self.t, 4),
            "cue_id": self.cue_id,
            "active_gloss": self.active_gloss,
            "active_token_type": self.active_token_type,
            "pose": self.pose.to_dict(),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PoseFrame:
        pose_raw = data.get("pose")
        if not isinstance(pose_raw, dict):
            raise ValueError("frame.pose must be a dict")
        obj = cls(
            t=_check_finite_number("frame.t", data.get("t")),
            cue_id=data.get("cue_id"),
            active_gloss=data.get("active_gloss"),
            active_token_type=data.get("active_token_type"),
            pose=PoseState.from_dict(pose_raw),
        )
        obj.validate()
        return obj


@dataclass(slots=True)
class GlossToken:
    """Single ISL gloss token aligned inside a Cue time window."""

    gloss: str
    token_type: TokenType
    source_word: str
    start_sec: float
    end_sec: float
    pose_source: PoseSource = "procedural_baseline"
    nmm: NMMTag = "neutral"
    pose_origin: Literal["neural_generated"] | None = None

    def validate(self) -> None:
        if not isinstance(self.gloss, str) or not self.gloss.strip():
            raise ValueError("gloss_token.gloss must be a non-empty string")
        if self.token_type not in VALID_TOKEN_TYPES:
            raise ValueError(
                f"gloss_token.token_type must be one of {VALID_TOKEN_TYPES}, got {self.token_type!r}"
            )
        if not isinstance(self.source_word, str):
            raise ValueError("gloss_token.source_word must be a string")
        start = _check_finite_number("gloss_token.start_sec", self.start_sec)
        end = _check_finite_number("gloss_token.end_sec", self.end_sec)
        if start < -_TIMING_EPS:
            raise ValueError(f"gloss_token.start_sec must be >= 0, got {start}")
        if end < start - _TIMING_EPS:
            raise ValueError(
                f"gloss_token.end_sec ({end}) must be >= start_sec ({start})"
            )
        if self.pose_source not in VALID_POSE_SOURCES:
            raise ValueError(
                f"gloss_token.pose_source must be one of {VALID_POSE_SOURCES}, "
                f"got {self.pose_source!r}"
            )
        if self.pose_origin not in (None, "neural_generated"):
            raise ValueError("Unknown optional pose_origin.")
        if self.pose_origin == "neural_generated" and self.pose_source != "procedural_baseline":
            raise ValueError("Generated poses must not be labeled lexicon captures.")
        if self.nmm not in VALID_NMM_TAGS:
            raise ValueError(
                f"gloss_token.nmm must be one of {VALID_NMM_TAGS}, got {self.nmm!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        payload = {
            "gloss": self.gloss,
            "token_type": self.token_type,
            "source_word": self.source_word,
            "start_sec": _r(self.start_sec, 4),
            "end_sec": _r(self.end_sec, 4),
            "pose_source": self.pose_source,
            "nmm": self.nmm,
        }
        if self.pose_origin is not None:
            payload["pose_origin"] = self.pose_origin
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> GlossToken:
        obj = cls(
            gloss=str(data["gloss"]),
            token_type=data["token_type"],
            source_word=str(data.get("source_word", "")),
            start_sec=_check_finite_number("gloss_token.start_sec", data["start_sec"]),
            end_sec=_check_finite_number("gloss_token.end_sec", data["end_sec"]),
            pose_source=data.get("pose_source", "procedural_baseline"),
            nmm=data.get("nmm", "neutral"),
            pose_origin=data.get("pose_origin"),
        )
        obj.validate()
        return obj


@dataclass(slots=True)
class Cue:
    """Subtitle/sentence cue with source text, English pivot, gloss tokens, and NMMs."""

    id: str
    index: int
    start_sec: float
    end_sec: float
    source_text: str
    english_text: str
    gloss_tokens: list[GlossToken] = field(default_factory=list)
    nmm_markers: list[NMMTag] = field(default_factory=lambda: ["neutral"])

    def validate(self) -> None:
        if not isinstance(self.id, str) or not self.id.strip():
            raise ValueError("cue.id must be a non-empty string")
        if isinstance(self.index, bool) or not isinstance(self.index, int) or self.index < 1:
            raise ValueError(f"cue.index must be a 1-based int, got {self.index!r}")
        start = _check_finite_number("cue.start_sec", self.start_sec)
        end = _check_finite_number("cue.end_sec", self.end_sec)
        if start < -_TIMING_EPS:
            raise ValueError(f"cue.start_sec must be >= 0, got {start}")
        if end < start - _TIMING_EPS:
            raise ValueError(f"cue.end_sec ({end}) must be >= start_sec ({start})")
        if not isinstance(self.source_text, str):
            raise ValueError("cue.source_text must be a string")
        if not isinstance(self.english_text, str):
            raise ValueError("cue.english_text must be a string")
        if not self.nmm_markers:
            raise ValueError("cue.nmm_markers must contain at least one NMM tag")
        for tag in self.nmm_markers:
            if tag not in VALID_NMM_TAGS:
                raise ValueError(
                    f"cue.nmm_markers entry must be one of {VALID_NMM_TAGS}, got {tag!r}"
                )
        for token in self.gloss_tokens:
            if not isinstance(token, GlossToken):
                raise ValueError("cue.gloss_tokens entries must be GlossToken instances")
            token.validate()
            if token.start_sec < start - _TIMING_EPS or token.end_sec > end + _TIMING_EPS:
                raise ValueError(
                    f"gloss_token '{token.gloss}' [{token.start_sec}, {token.end_sec}] "
                    f"exceeds cue '{self.id}' window [{start}, {end}]"
                )

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "id": self.id,
            "index": self.index,
            "start_sec": _r(self.start_sec, 4),
            "end_sec": _r(self.end_sec, 4),
            "source_text": self.source_text,
            "english_text": self.english_text,
            "gloss_tokens": [token.to_dict() for token in self.gloss_tokens],
            "nmm_markers": list(self.nmm_markers),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Cue:
        obj = cls(
            id=str(data["id"]),
            index=int(data["index"]),
            start_sec=_check_finite_number("cue.start_sec", data["start_sec"]),
            end_sec=_check_finite_number("cue.end_sec", data["end_sec"]),
            source_text=str(data.get("source_text", "")),
            english_text=str(data.get("english_text", "")),
            gloss_tokens=[GlossToken.from_dict(t) for t in data.get("gloss_tokens", [])],
            nmm_markers=list(data.get("nmm_markers", ["neutral"])),
        )
        obj.validate()
        return obj


@dataclass(slots=True)
class CaptionPlan:
    """Top-level CaptionPlan v1.0.0 contract consumed by both Python and TypeScript."""

    source_language: str
    source_language_label: str
    translation_backend: TranslationBackend
    fps: int = 30
    duration_sec: float = 0.0
    cues: list[Cue] = field(default_factory=list)
    frames: list[PoseFrame] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    version: str = SCHEMA_VERSION

    def validate(self) -> None:
        if self.version != SCHEMA_VERSION:
            raise ValueError(f"version must be {SCHEMA_VERSION!r}, got {self.version!r}")
        if not isinstance(self.source_language, str) or not self.source_language.strip():
            raise ValueError("source_language must be a non-empty Flores/BCP tag")
        if not isinstance(self.source_language_label, str) or not self.source_language_label.strip():
            raise ValueError("source_language_label must be a non-empty string")
        if self.translation_backend not in VALID_TRANSLATION_BACKENDS:
            raise ValueError(
                f"translation_backend must be one of {VALID_TRANSLATION_BACKENDS}, "
                f"got {self.translation_backend!r}"
            )
        if isinstance(self.fps, bool) or not isinstance(self.fps, int) or self.fps < 1 or self.fps > 120:
            raise ValueError(f"fps must be an integer in [1, 120], got {self.fps!r}")
        dur = _check_finite_number("duration_sec", self.duration_sec)
        if dur < -_TIMING_EPS:
            raise ValueError(f"duration_sec must be >= 0, got {dur}")
        if not isinstance(self.warnings, list) or not all(isinstance(w, str) for w in self.warnings):
            raise ValueError("warnings must be a list of strings")

        prev_idx = 0
        for cue in self.cues:
            if not isinstance(cue, Cue):
                raise ValueError("cues entries must be Cue instances")
            cue.validate()
            if cue.index <= prev_idx:
                raise ValueError(
                    f"cue indices must be strictly increasing (saw {cue.index} after {prev_idx})"
                )
            prev_idx = cue.index
            if cue.end_sec > dur + _TIMING_EPS:
                raise ValueError(
                    f"cue '{cue.id}' end_sec ({cue.end_sec}) exceeds duration_sec ({dur})"
                )

        prev_t = -1.0
        for frame in self.frames:
            if not isinstance(frame, PoseFrame):
                raise ValueError("frames entries must be PoseFrame instances")
            frame.validate()
            if frame.t + _TIMING_EPS < prev_t:
                raise ValueError(
                    f"frame timestamps must be non-decreasing (saw {frame.t} after {prev_t})"
                )
            prev_t = frame.t

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "version": self.version,
            "source_language": self.source_language,
            "source_language_label": self.source_language_label,
            "translation_backend": self.translation_backend,
            "fps": self.fps,
            "duration_sec": _r(self.duration_sec, 4),
            "cues": [cue.to_dict() for cue in self.cues],
            "frames": [frame.to_dict() for frame in self.frames],
            "warnings": list(self.warnings),
        }

    def to_json(self, indent: int | None = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CaptionPlan:
        legacy_neural = any(
            isinstance(warning, str) and "Frames exported from decoded L3 neural pose sequence" in warning
            for warning in data.get("warnings", [])
        )
        if legacy_neural:
            # v1.0 legacy exporter used the lexicon enum for generated frames.
            data = {**data, "cues": [
                {**cue, "gloss_tokens": [
                    {**token, "pose_source": "procedural_baseline", "pose_origin": "neural_generated"}
                    if token.get("pose_source") == "lexicon" else token
                    for token in cue.get("gloss_tokens", [])
                ]} for cue in data.get("cues", [])
            ]}
        obj = cls(
            version=str(data.get("version", "")),
            source_language=str(data["source_language"]),
            source_language_label=str(data["source_language_label"]),
            translation_backend=data["translation_backend"],
            fps=int(data.get("fps", 30)),
            duration_sec=_check_finite_number("duration_sec", data.get("duration_sec", 0.0)),
            cues=[Cue.from_dict(c) for c in data.get("cues", [])],
            frames=[PoseFrame.from_dict(f) for f in data.get("frames", [])],
            warnings=list(data.get("warnings", [])),
        )
        obj.validate()
        return obj

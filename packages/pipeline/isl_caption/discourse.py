"""Level-5 ISL Discourse, Spatial Loci, Role-Shift, ARKit Descriptors & Dialect Scaffold.

Pure Python standard library implementation with zero external dependencies.

IMPORTANT HONESTY / SCOPE NOTES:
- MouthingEvent and GazeEvent are *structural* ARKit 52 blendshape descriptors derived
  from gloss tokens, discourse state, and simple rules. They are NOT trained
  audio-to-phoneme, lip-sync, or eye-gaze prediction models.
- DialectProfile entries define a transparent scaffold registry with explicit fallback
  resolution to ``pan_india_standard``. Zero regional sign vocabulary variants are
  claimed or fabricated; every profile carries ``status="scaffold_unverified"``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
import re
from typing import Any, Literal, Mapping, Sequence

SCHEMA_NAME = "isl_discourse_scaffold"
SCHEMA_VERSION = "1.0.0"
SCAFFOLD_STATUS = "scaffold_unverified"

LocusName = Literal[
    "left_locus",
    "right_locus",
    "neutral_front",
    "past_behind",
    "future_ahead",
]

ReferentCategory = Literal[
    "person",
    "entity",
    "inanimate_entity",
    "pronoun_first",
    "pronoun_second",
    "pronoun_third",
    "time_past",
    "time_future",
    "time_present",
]

# Canonical Apple ARKit 52 face-tracking blendshape names.
ARKIT_52_BLENDSHAPES: frozenset[str] = frozenset(
    {
        # Eyes (14)
        "eyeBlinkLeft",
        "eyeBlinkRight",
        "eyeLookDownLeft",
        "eyeLookDownRight",
        "eyeLookInLeft",
        "eyeLookInRight",
        "eyeLookOutLeft",
        "eyeLookOutRight",
        "eyeLookUpLeft",
        "eyeLookUpRight",
        "eyeSquintLeft",
        "eyeSquintRight",
        "eyeWideLeft",
        "eyeWideRight",
        # Jaw (4)
        "jawForward",
        "jawLeft",
        "jawOpen",
        "jawRight",
        # Mouth (23)
        "mouthClose",
        "mouthFunnel",
        "mouthPucker",
        "mouthLeft",
        "mouthRight",
        "mouthSmileLeft",
        "mouthSmileRight",
        "mouthFrownLeft",
        "mouthFrownRight",
        "mouthDimpleLeft",
        "mouthDimpleRight",
        "mouthStretchLeft",
        "mouthStretchRight",
        "mouthRollLower",
        "mouthRollUpper",
        "mouthShrugLower",
        "mouthShrugUpper",
        "mouthPressLeft",
        "mouthPressRight",
        "mouthLowerDownLeft",
        "mouthLowerDownRight",
        "mouthUpperUpLeft",
        "mouthUpperUpRight",
        # Brows (5)
        "browDownLeft",
        "browDownRight",
        "browInnerUp",
        "browOuterUpLeft",
        "browOuterUpRight",
        # Cheeks (3)
        "cheekPuff",
        "cheekSquintLeft",
        "cheekSquintRight",
        # Nose (2)
        "noseSneerLeft",
        "noseSneerRight",
        # Tongue (1)
        "tongueOut",
    }
)

assert len(ARKIT_52_BLENDSHAPES) == 52, "ARKIT_52_BLENDSHAPES must contain exactly 52 names"

DIRECTIONAL_VERBS: frozenset[str] = frozenset(
    {"GIVE", "TELL", "ASK", "SHOW", "HELP", "SEND"}
)

_DIRECTIONAL_VERB_LEMMAS: dict[str, str] = {
    "GIVE": "GIVE",
    "GIVES": "GIVE",
    "GAVE": "GIVE",
    "GIVEN": "GIVE",
    "GIVING": "GIVE",
    "TELL": "TELL",
    "TELLS": "TELL",
    "TOLD": "TELL",
    "TELLING": "TELL",
    "ASK": "ASK",
    "ASKS": "ASK",
    "ASKED": "ASK",
    "ASKING": "ASK",
    "SHOW": "SHOW",
    "SHOWS": "SHOW",
    "SHOWED": "SHOW",
    "SHOWN": "SHOW",
    "SHOWING": "SHOW",
    "HELP": "HELP",
    "HELPS": "HELP",
    "HELPED": "HELP",
    "HELPING": "HELP",
    "SEND": "SEND",
    "SENDS": "SEND",
    "SENT": "SEND",
    "SENDING": "SEND",
}

_REPORTING_VERBS: frozenset[str] = frozenset(
    {"SAY", "SAID", "TELL", "TOLD", "ASK", "ASKED", "REPLY", "ANSWER", "SHOUT", "WHISPER", "QUOTE"}
)

_FIRST_PERSON: frozenset[str] = frozenset(
    {"I", "ME", "MY", "MINE", "MYSELF", "WE", "US", "OUR", "OURS", "OURSELVES"}
)
_SECOND_PERSON: frozenset[str] = frozenset(
    {"YOU", "YOUR", "YOURS", "YOURSELF", "YOURSELVES"}
)
_THIRD_PERSON: frozenset[str] = frozenset(
    {"HE", "HIM", "HIS", "HIMSELF", "SHE", "HER", "HERS", "HERSELF", "IT", "ITS", "THEY", "THEM", "THEIR", "THEIRS"}
)

_TIME_PAST: frozenset[str] = frozenset(
    {"YESTERDAY", "BEFORE", "AGO", "PAST", "LAST", "PREVIOUS", "PREVIOUSLY", "EARLIER", "FORMER"}
)
_TIME_FUTURE: frozenset[str] = frozenset(
    {"TOMORROW", "NEXT", "FUTURE", "SOON", "LATER", "UPCOMING", "EVENTUALLY"}
)
_TIME_PRESENT: frozenset[str] = frozenset(
    {"TODAY", "NOW", "TONIGHT", "CURRENT", "CURRENTLY", "PRESENT"}
)

_TIME_UNITS: frozenset[str] = frozenset(
    {
        "MORNING",
        "AFTERNOON",
        "EVENING",
        "NIGHT",
        "WEEK",
        "MONTH",
        "YEAR",
        "DAY",
        "HOUR",
        "MINUTE",
        "MONDAY",
        "TUESDAY",
        "WEDNESDAY",
        "THURSDAY",
        "FRIDAY",
        "SATURDAY",
        "SUNDAY",
    }
)

_WH_WORDS: frozenset[str] = frozenset(
    {"WHO", "WHAT", "WHERE", "WHEN", "WHY", "HOW", "WHICH"}
)
_NEG_WORDS: frozenset[str] = frozenset(
    {"NOT", "NEVER", "NO", "NONE", "NOBODY", "NOTHING", "NOWHERE", "NEITHER"}
)

_NON_REFERENT_TOKENS: frozenset[str] = (
    _WH_WORDS
    | _NEG_WORDS
    | DIRECTIONAL_VERBS
    | frozenset(
        {
            "A",
            "AN",
            "THE",
            "IS",
            "AM",
            "ARE",
            "WAS",
            "WERE",
            "BE",
            "BEEN",
            "BEING",
            "DO",
            "DOES",
            "DID",
            "HAVE",
            "HAS",
            "HAD",
            "WILL",
            "SHALL",
            "WOULD",
            "COULD",
            "SHOULD",
            "CAN",
            "MAY",
            "MIGHT",
            "MUST",
            "TO",
            "OF",
            "IN",
            "ON",
            "AT",
            "BY",
            "FOR",
            "FROM",
            "WITH",
            "ABOUT",
            "INTO",
            "ONTO",
            "UP",
            "DOWN",
            "OUT",
            "OFF",
            "OVER",
            "UNDER",
            "AND",
            "OR",
            "BUT",
            "IF",
            "BECAUSE",
            "THEN",
            "SO",
            "ALSO",
            "TOO",
            "VERY",
            "MORE",
            "MOST",
            "SOME",
            "ANY",
            "ALL",
            "MANY",
            "MUCH",
            "FEW",
            "THIS",
            "THAT",
            "THESE",
            "THOSE",
            "HERE",
            "THERE",
            "YES",
            "OK",
            "OKAY",
            "PLEASE",
            "THANK",
            "THANKS",
            "HELLO",
            "HI",
            "GOODBYE",
            "BYE",
            "SORRY",
            "GO",
            "GOING",
            "WENT",
            "GONE",
            "COME",
            "CAME",
            "COMING",
            "EAT",
            "ATE",
            "DRINK",
            "DRANK",
            "SEE",
            "SAW",
            "LOOK",
            "WATCH",
            "HEAR",
            "LISTEN",
            "SAY",
            "SAID",
            "SPEAK",
            "TALK",
            "REPLY",
            "ANSWER",
            "SHOUT",
            "WHISPER",
            "QUOTE",
            "KNOW",
            "THINK",
            "UNDERSTAND",
            "REMEMBER",
            "FORGET",
            "WANT",
            "NEED",
            "LIKE",
            "LOVE",
            "HATE",
            "MAKE",
            "BUILD",
            "TAKE",
            "PUT",
            "GET",
            "BRING",
            "BUY",
            "SELL",
            "OPEN",
            "CLOSE",
            "START",
            "BEGIN",
            "STOP",
            "END",
            "FINISH",
            "DONE",
            "WAIT",
            "WORK",
            "PLAY",
            "RUN",
            "WALK",
            "SIT",
            "STAND",
            "SLEEP",
            "WAKE",
            "READ",
            "WRITE",
            "LEARN",
            "TEACH",
            "STUDY",
            "MEET",
            "LIVE",
            "STAY",
            "CALL",
            "USE",
            "FIND",
            "MOVE",
            "TURN",
            "DRIVE",
            "TRAVEL",
            "VISIT",
            "COOK",
            "CLEAN",
            "WASH",
            "SING",
            "DANCE",
            "SMILE",
            "CRY",
            "LAUGH",
            "GOOD",
            "BAD",
            "BIG",
            "SMALL",
            "HOT",
            "COLD",
            "NEW",
            "OLD",
            "FAST",
            "SLOW",
            "HAPPY",
            "SAD",
            "ANGRY",
            "TIRED",
            "READY",
            "EARLY",
            "LATE",
            "ALWAYS",
            "AGAIN",
            "STILL",
            "JUST",
            "ONLY",
            "EVERY",
            "RIGHT",
            "WRONG",
            "TRUE",
            "FALSE",
            "SAME",
            "DIFFERENT",
            "ALONE",
            "TOGETHER",
            "WHOLE",
            "LONG",
            "SHORT",
            "HIGH",
            "LOW",
        }
    )
)

_ANIMATE_NOUNS: frozenset[str] = frozenset(
    {
        "TEACHER",
        "STUDENT",
        "FRIEND",
        "DOCTOR",
        "NURSE",
        "PATIENT",
        "MOTHER",
        "FATHER",
        "MOM",
        "DAD",
        "PARENT",
        "SISTER",
        "BROTHER",
        "CHILD",
        "KID",
        "BABY",
        "SON",
        "DAUGHTER",
        "FAMILY",
        "MAN",
        "WOMAN",
        "BOY",
        "GIRL",
        "PERSON",
        "PEOPLE",
        "BOSS",
        "MANAGER",
        "COLLEAGUE",
        "WORKER",
        "EMPLOYEE",
        "DRIVER",
        "POLICE",
        "OFFICER",
        "JUDGE",
        "LAWYER",
        "CUSTOMER",
        "CLIENT",
        "GUEST",
        "NEIGHBOR",
        "NEIGHBOUR",
        "PRINCIPAL",
        "PROFESSOR",
        "DEAN",
        "SPEAKER",
        "SIGNER",
        "INTERPRETER",
        "TEAM",
        "GROUP",
        "USER",
        "ADMIN",
        "PARTNER",
        "UNCLE",
        "AUNT",
        "COUSIN",
        "GRANDMOTHER",
        "GRANDFATHER",
        "HUSBAND",
        "WIFE",
    }
)

_INANIMATE_NOUNS: frozenset[str] = frozenset(
    {
        "BOOK",
        "PEN",
        "PENCIL",
        "LETTER",
        "EMAIL",
        "MESSAGE",
        "NOTE",
        "PHONE",
        "MOBILE",
        "CAR",
        "BUS",
        "TRAIN",
        "BIKE",
        "HOUSE",
        "HOME",
        "SCHOOL",
        "COLLEGE",
        "UNIVERSITY",
        "OFFICE",
        "HOSPITAL",
        "SHOP",
        "STORE",
        "MARKET",
        "BANK",
        "ROOM",
        "CLASS",
        "FOOD",
        "WATER",
        "TEA",
        "COFFEE",
        "RICE",
        "BREAD",
        "FRUIT",
        "MONEY",
        "CASH",
        "CARD",
        "TICKET",
        "BAG",
        "BOX",
        "TABLE",
        "CHAIR",
        "DOOR",
        "WINDOW",
        "COMPUTER",
        "LAPTOP",
        "PAPER",
        "DOCUMENT",
        "FILE",
        "REPORT",
        "KEY",
        "CUP",
        "PLATE",
        "GLASS",
        "GIFT",
        "PRESENT",
        "FLOWER",
        "PHOTO",
        "PICTURE",
        "VIDEO",
        "MOVIE",
        "SONG",
        "STORY",
        "NEWS",
        "ADDRESS",
        "NUMBER",
        "NAME",
        "IDEA",
        "PLAN",
        "PROJECT",
        "TASK",
        "PROBLEM",
        "QUESTION",
        "HOMEWORK",
        "EXAM",
        "TEST",
        "CITY",
        "TOWN",
        "VILLAGE",
        "COUNTRY",
        "ROAD",
        "STREET",
    }
)

_IX_EXPLICIT_RE = re.compile(
    r"^(?:IX|INDEX|POINT)(?:[-_](?P<tag>[A-Z0-9]+))?$",
    re.IGNORECASE,
)
_EXPLICIT_AGREE_RE = re.compile(
    r"^(?P<src>[123LR]|LEFT|RIGHT)[-_](?P<verb>GIVE|TELL|ASK|SHOW|HELP|SEND)[-_](?P<dst>[123LR]|LEFT|RIGHT)$",
    re.IGNORECASE,
)
_RS_START_TAG_RE = re.compile(r"^\[?RS[:=-](?P<role>[A-Z0-9_]+)\]?$", re.IGNORECASE)
_RS_END_TOKENS: frozenset[str] = frozenset({"[/RS]", "RS-END", "RS_END", "/RS"})
_RS_GENERIC_START_TOKENS: frozenset[str] = frozenset({"[RS]", "RS-START", "RS_START", "RS"})
_QUOTE_RE = re.compile(r'["“]([^"”]+)["”]')


def _round_num(value: float, digits: int = 4) -> float:
    return round(float(value), digits)


def _validate_blendshapes(blendshapes: dict[str, float]) -> dict[str, float]:
    """Validate that every key is a canonical ARKit 52 blendshape name in [0.0, 1.0]."""
    validated: dict[str, float] = {}
    for name, raw in blendshapes.items():
        if name not in ARKIT_52_BLENDSHAPES:
            raise ValueError(f"Unknown ARKit 52 blendshape name: {name!r}")
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"Blendshape {name!r} weight must be numeric, got {type(raw).__name__}")
        val = float(raw)
        if not math.isfinite(val) or val < 0.0 or val > 1.0:
            raise ValueError(f"Blendshape {name!r} weight must be finite in [0.0, 1.0], got {raw!r}")
        validated[name] = _round_num(val)
    return validated


@dataclass(slots=True, frozen=True)
class LocusCoord:
    """3D coordinate in signer-centric signing space (meters).

    Axes:
        x: lateral (- left, + right)
        y: vertical relative to chest/shoulder neutral plane
        z: sagittal depth (- behind signer, + ahead of signer)
    """

    name: LocusName
    x: float
    y: float
    z: float
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "x": _round_num(self.x),
            "y": _round_num(self.y),
            "z": _round_num(self.z),
            "description": self.description,
        }


CANONICAL_LOCI: dict[LocusName, LocusCoord] = {
    "left_locus": LocusCoord(
        name="left_locus",
        x=-0.32,
        y=0.05,
        z=0.32,
        description="Signer's left horizontal signing-space locus for discourse referents.",
    ),
    "right_locus": LocusCoord(
        name="right_locus",
        x=0.32,
        y=0.05,
        z=0.32,
        description="Signer's right horizontal signing-space locus for discourse referents.",
    ),
    "neutral_front": LocusCoord(
        name="neutral_front",
        x=0.0,
        y=0.0,
        z=0.35,
        description="Neutral central signing space in front of the signer (present time / addressee / self).",
    ),
    "past_behind": LocusCoord(
        name="past_behind",
        x=-0.18,
        y=0.12,
        z=-0.25,
        description="Retrospective timeline locus over/behind the signer's shoulder for past anchors.",
    ),
    "future_ahead": LocusCoord(
        name="future_ahead",
        x=0.18,
        y=0.05,
        z=0.55,
        description="Prospective timeline locus forward along the timeline for future anchors.",
    ),
}

_SIGNER_COORD = LocusCoord(
    name="neutral_front",
    x=0.0,
    y=0.0,
    z=0.12,
    description="First-person signer body anchor within neutral_front zone.",
)
_ADDRESSEE_COORD = LocusCoord(
    name="neutral_front",
    x=0.0,
    y=0.0,
    z=0.55,
    description="Second-person addressee anchor forward within neutral_front zone.",
)


@dataclass(slots=True)
class SpatialReferent:
    """A discourse referent anchored to a persistent 3D signing-space locus."""

    referent_id: str
    label: str
    category: ReferentCategory
    locus: LocusCoord
    introduced_at_index: int
    last_referenced_index: int
    reference_count: int = 1
    aliases: list[str] = field(default_factory=list)

    @property
    def is_animate_candidate(self) -> bool:
        return self.category in {
            "person",
            "entity",
            "pronoun_first",
            "pronoun_second",
            "pronoun_third",
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "referent_id": self.referent_id,
            "label": self.label,
            "category": self.category,
            "locus_name": self.locus.name,
            "locus": self.locus.to_dict(),
            "introduced_at_index": self.introduced_at_index,
            "last_referenced_index": self.last_referenced_index,
            "reference_count": self.reference_count,
            "aliases": list(self.aliases),
        }


@dataclass(slots=True)
class RoleShiftSpan:
    """Constructed action or quoted speech segment with postural shift parameters."""

    span_id: str
    start_index: int
    end_index: int
    role_label: str
    shift_type: Literal["quoted_speech", "constructed_action"]
    torso_yaw_deg: float
    shoulder_shift_deg: float
    head_turn_deg: float
    eye_gaze_target: str
    source_locus: str
    detection_method: str
    text_excerpt: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "span_id": self.span_id,
            "start_index": self.start_index,
            "end_index": self.end_index,
            "role_label": self.role_label,
            "shift_type": self.shift_type,
            "torso_yaw_deg": _round_num(self.torso_yaw_deg, 2),
            "shoulder_shift_deg": _round_num(self.shoulder_shift_deg, 2),
            "head_turn_deg": _round_num(self.head_turn_deg, 2),
            "eye_gaze_target": self.eye_gaze_target,
            "source_locus": self.source_locus,
            "detection_method": self.detection_method,
            "text_excerpt": self.text_excerpt,
        }


@dataclass(slots=True)
class MouthingEvent:
    """Structural ARKit 52 blendshape descriptor for a gloss token's mouthing shape.

    This is a structural descriptor only — NOT a trained audio-to-phoneme or lip-sync model.
    """

    token_index: int
    gloss: str
    mouth_pattern: str
    blendshapes: dict[str, float]
    descriptor_kind: str = "structural_descriptor"
    is_trained_model: bool = False
    note: str = (
        "Structural ARKit 52 blendshape descriptor only; "
        "not a trained audio-to-phoneme or lip-sync model."
    )

    def __post_init__(self) -> None:
        self.blendshapes = _validate_blendshapes(self.blendshapes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "token_index": self.token_index,
            "gloss": self.gloss,
            "mouth_pattern": self.mouth_pattern,
            "blendshapes": dict(self.blendshapes),
            "descriptor_kind": self.descriptor_kind,
            "is_trained_model": self.is_trained_model,
            "note": self.note,
        }


@dataclass(slots=True)
class GazeEvent:
    """Structural ARKit 52 blendshape descriptor for signing eye gaze and brow posture.

    This is a structural descriptor only — NOT a trained gaze or audio-to-phoneme model.
    """

    start_index: int
    end_index: int
    target_locus: str
    reason: str
    blendshapes: dict[str, float]
    descriptor_kind: str = "structural_descriptor"
    is_trained_model: bool = False
    note: str = (
        "Structural ARKit 52 blendshape descriptor only; "
        "not a trained gaze-prediction or audio-to-phoneme model."
    )

    def __post_init__(self) -> None:
        self.blendshapes = _validate_blendshapes(self.blendshapes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_index": self.start_index,
            "end_index": self.end_index,
            "target_locus": self.target_locus,
            "reason": self.reason,
            "blendshapes": dict(self.blendshapes),
            "descriptor_kind": self.descriptor_kind,
            "is_trained_model": self.is_trained_model,
            "note": self.note,
        }


@dataclass(slots=True, frozen=True)
class DialectProfile:
    """Metadata scaffold for an ISL regional dialect profile."""

    dialect_id: str
    display_name: str
    region: str
    status: str = SCAFFOLD_STATUS
    verified_vocabulary_count: int = 0
    sign_overrides: dict[str, str] = field(default_factory=dict)
    fallback_dialect_id: str | None = "pan_india_standard"
    notes: str = (
        "Unverified scaffold profile; contains no fabricated regional sign vocabulary. "
        "Community-reviewed Deaf-led datasets are required before enabling overrides."
    )

    def to_dict(self) -> dict[str, Any]:
        return {
            "dialect_id": self.dialect_id,
            "display_name": self.display_name,
            "region": self.region,
            "status": self.status,
            "verified_vocabulary_count": self.verified_vocabulary_count,
            "sign_overrides": dict(self.sign_overrides),
            "fallback_dialect_id": self.fallback_dialect_id,
            "notes": self.notes,
        }


DIALECT_REGISTRY: dict[str, DialectProfile] = {
    "pan_india_standard": DialectProfile(
        dialect_id="pan_india_standard",
        display_name="Pan-India Standard (Scaffold)",
        region="National / Reference",
        fallback_dialect_id=None,
        notes=(
            "Baseline unverified scaffold target for transparent fallback resolution. "
            "No regional sign overrides are claimed."
        ),
    ),
    "north_delhi": DialectProfile(
        dialect_id="north_delhi",
        display_name="North India / Delhi (Scaffold)",
        region="North India (Delhi NCR)",
        fallback_dialect_id="pan_india_standard",
    ),
    "west_mumbai": DialectProfile(
        dialect_id="west_mumbai",
        display_name="West India / Mumbai (Scaffold)",
        region="West India (Maharashtra / Mumbai)",
        fallback_dialect_id="pan_india_standard",
    ),
    "south_chennai": DialectProfile(
        dialect_id="south_chennai",
        display_name="South India / Chennai (Scaffold)",
        region="South India (Tamil Nadu / Chennai)",
        fallback_dialect_id="pan_india_standard",
    ),
    "east_kolkata": DialectProfile(
        dialect_id="east_kolkata",
        display_name="East India / Kolkata (Scaffold)",
        region="East India (West Bengal / Kolkata)",
        fallback_dialect_id="pan_india_standard",
    ),
}


def list_dialects() -> list[dict[str, Any]]:
    """Return all registered dialect scaffold profiles as JSON-serializable dicts."""
    return [profile.to_dict() for profile in DIALECT_REGISTRY.values()]


def resolve_dialect(requested_dialect: str | None = None) -> dict[str, Any]:
    """Resolve a requested dialect with transparent fallback metadata."""
    raw = (requested_dialect or "pan_india_standard").strip()
    normalized = re.sub(r"[\s\-]+", "_", raw.lower()) if raw else "pan_india_standard"
    default_profile = DIALECT_REGISTRY["pan_india_standard"]

    if normalized == "pan_india_standard":
        return {
            "requested_dialect": raw or "pan_india_standard",
            "resolved_dialect": "pan_india_standard",
            "fallback_used": False,
            "fallback_reason": None,
            "status": SCAFFOLD_STATUS,
            "verified_vocabulary_count": default_profile.verified_vocabulary_count,
            "profile": default_profile.to_dict(),
        }

    profile = DIALECT_REGISTRY.get(normalized)
    if profile is not None:
        has_verified = profile.verified_vocabulary_count > 0 and bool(profile.sign_overrides)
        if has_verified:
            return {
                "requested_dialect": raw,
                "resolved_dialect": profile.dialect_id,
                "fallback_used": False,
                "fallback_reason": None,
                "status": profile.status,
                "verified_vocabulary_count": profile.verified_vocabulary_count,
                "profile": profile.to_dict(),
            }
        return {
            "requested_dialect": raw,
            "resolved_dialect": "pan_india_standard",
            "fallback_used": True,
            "fallback_reason": (
                f"Dialect '{profile.dialect_id}' has no verified regional sign vocabulary "
                f"entries in this scaffold; falling back to 'pan_india_standard'."
            ),
            "status": SCAFFOLD_STATUS,
            "verified_vocabulary_count": 0,
            "profile": profile.to_dict(),
        }

    return {
        "requested_dialect": raw,
        "resolved_dialect": "pan_india_standard",
        "fallback_used": True,
        "fallback_reason": (
            f"Requested dialect '{raw}' is not in DIALECT_REGISTRY; "
            f"falling back to 'pan_india_standard'."
        ),
        "status": SCAFFOLD_STATUS,
        "verified_vocabulary_count": 0,
        "profile": default_profile.to_dict(),
    }


def _extract_token_fields(token: Any) -> tuple[str, str | None]:
    """Extract normalized uppercase gloss text and optional token_type."""
    if isinstance(token, str):
        return token.strip().upper(), None
    if isinstance(token, Mapping):
        gloss = str(token.get("gloss", "")).strip().upper()
        tok_type = token.get("token_type")
        return gloss, (str(tok_type).strip().lower() if tok_type is not None else None)
    gloss = str(getattr(token, "gloss", "")).strip().upper()
    tok_type = getattr(token, "token_type", None)
    return gloss, (str(tok_type).strip().lower() if tok_type is not None else None)


def _normalize_directional_verb(token: str) -> str | None:
    if token in _DIRECTIONAL_VERB_LEMMAS:
        return _DIRECTIONAL_VERB_LEMMAS[token]
    match = _EXPLICIT_AGREE_RE.match(token)
    if match:
        return match.group("verb").upper()
    return None


def _vector_diff(src: LocusCoord, dst: LocusCoord) -> list[float]:
    return [
        _round_num(dst.x - src.x),
        _round_num(dst.y - src.y),
        _round_num(dst.z - src.z),
    ]


class DiscourseStateTracker:
    """Tracks persistent 3D spatial loci, IX references, and directional verb agreement."""

    def __init__(self) -> None:
        self._referents_by_label: dict[str, SpatialReferent] = {}
        self._referents_order: list[SpatialReferent] = []
        self._last_third_person_id: str | None = None
        self._next_ref_num: int = 1
        self._lateral_slot_count: int = 0
        self._token_cursor: int = 0
        self.ix_resolutions: list[dict[str, Any]] = []
        self.directional_verbs: list[dict[str, Any]] = []

    def reset(self) -> None:
        """Clear all tracked referents, locus assignments, and event logs."""
        self._referents_by_label.clear()
        self._referents_order.clear()
        self._last_third_person_id = None
        self._next_ref_num = 1
        self._lateral_slot_count = 0
        self._token_cursor = 0
        self.ix_resolutions.clear()
        self.directional_verbs.clear()

    @property
    def referents(self) -> list[SpatialReferent]:
        return list(self._referents_order)

    def get_referent(self, label: str) -> SpatialReferent | None:
        """Look up an already-introduced referent by uppercase or raw label."""
        return self._referents_by_label.get(label.strip().upper())

    def get_referent_by_id(self, referent_id: str) -> SpatialReferent | None:
        for ref in self._referents_order:
            if ref.referent_id == referent_id:
                return ref
        return None

    def _allocate_lateral_locus(self) -> LocusCoord:
        """Assign alternating left_locus / right_locus with deterministic depth offsets."""
        slot = self._lateral_slot_count
        self._lateral_slot_count += 1
        base = CANONICAL_LOCI["left_locus"] if slot % 2 == 0 else CANONICAL_LOCI["right_locus"]
        tier = slot // 2
        if tier == 0:
            return base
        return LocusCoord(
            name=base.name,
            x=base.x,
            y=_round_num(base.y + 0.04 * tier),
            z=_round_num(base.z + 0.12 * tier),
            description=base.description,
        )

    def _register_or_touch(
        self,
        label: str,
        category: ReferentCategory,
        token_index: int,
        explicit_locus: LocusCoord | None = None,
        alias: str | None = None,
    ) -> SpatialReferent:
        key = label.strip().upper()
        existing = self._referents_by_label.get(key)
        if existing is not None:
            existing.last_referenced_index = token_index
            existing.reference_count += 1
            if alias and alias not in existing.aliases:
                existing.aliases.append(alias)
            if existing.category in {"person", "entity", "pronoun_third"}:
                self._last_third_person_id = existing.referent_id
            return existing

        if explicit_locus is not None:
            coord = explicit_locus
        elif category == "pronoun_first":
            coord = _SIGNER_COORD
        elif category == "pronoun_second":
            coord = _ADDRESSEE_COORD
        elif category == "time_past":
            coord = CANONICAL_LOCI["past_behind"]
        elif category == "time_future":
            coord = CANONICAL_LOCI["future_ahead"]
        elif category == "time_present":
            coord = CANONICAL_LOCI["neutral_front"]
        elif category == "inanimate_entity":
            coord = CANONICAL_LOCI["neutral_front"]
        else:
            coord = self._allocate_lateral_locus()

        ref = SpatialReferent(
            referent_id=f"ref_{self._next_ref_num}",
            label=key,
            category=category,
            locus=coord,
            introduced_at_index=token_index,
            last_referenced_index=token_index,
            reference_count=1,
            aliases=[alias] if alias else [],
        )
        self._next_ref_num += 1
        self._referents_by_label[key] = ref
        self._referents_order.append(ref)
        if category in {"person", "entity", "pronoun_third"}:
            self._last_third_person_id = ref.referent_id
        return ref

    def _most_recent_at_locus(self, locus_name: LocusName) -> SpatialReferent | None:
        matches = [r for r in self._referents_order if r.locus.name == locus_name]
        if not matches:
            return None
        matches.sort(key=lambda r: (r.last_referenced_index, r.introduced_at_index))
        return matches[-1]

    def _most_recent_third_person(self) -> SpatialReferent | None:
        if self._last_third_person_id is not None:
            found = self.get_referent_by_id(self._last_third_person_id)
            if found is not None:
                return found
        candidates = [
            r for r in self._referents_order if r.category in {"person", "entity", "pronoun_third"}
        ]
        if not candidates:
            return None
        candidates.sort(key=lambda r: (r.last_referenced_index, r.introduced_at_index))
        return candidates[-1]

    def resolve_ix(self, token: str, token_index: int) -> dict[str, Any]:
        """Resolve an IX pointing token to a persistent locus and referent."""
        match = _IX_EXPLICIT_RE.match(token)
        tag = (match.group("tag") or "").upper() if match else ""
        ref: SpatialReferent | None = None
        resolution_method = "context_last_third_person"

        if tag == "1":
            ref = self._register_or_touch("I", "pronoun_first", token_index, alias=token)
            resolution_method = "explicit_first_person"
        elif tag == "2":
            ref = self._register_or_touch("YOU", "pronoun_second", token_index, alias=token)
            resolution_method = "explicit_second_person"
        elif tag in {"L", "LEFT"}:
            ref = self._most_recent_at_locus("left_locus")
            if ref is not None:
                ref.last_referenced_index = token_index
                ref.reference_count += 1
                resolution_method = "explicit_left_locus"
            else:
                ref = self._register_or_touch(
                    "IX_LEFT_REF",
                    "pronoun_third",
                    token_index,
                    explicit_locus=CANONICAL_LOCI["left_locus"],
                    alias=token,
                )
                resolution_method = "allocated_left_locus"
        elif tag in {"R", "RIGHT"}:
            ref = self._most_recent_at_locus("right_locus")
            if ref is not None:
                ref.last_referenced_index = token_index
                ref.reference_count += 1
                resolution_method = "explicit_right_locus"
            else:
                ref = self._register_or_touch(
                    "IX_RIGHT_REF",
                    "pronoun_third",
                    token_index,
                    explicit_locus=CANONICAL_LOCI["right_locus"],
                    alias=token,
                )
                resolution_method = "allocated_right_locus"
        elif tag == "PAST":
            ref = self._most_recent_at_locus("past_behind")
            if ref is None:
                ref = self._register_or_touch(
                    "PAST", "time_past", token_index, explicit_locus=CANONICAL_LOCI["past_behind"], alias=token
                )
                resolution_method = "allocated_past_locus"
            else:
                ref.last_referenced_index = token_index
                ref.reference_count += 1
                resolution_method = "explicit_past_locus"
        elif tag == "FUTURE":
            ref = self._most_recent_at_locus("future_ahead")
            if ref is None:
                ref = self._register_or_touch(
                    "FUTURE",
                    "time_future",
                    token_index,
                    explicit_locus=CANONICAL_LOCI["future_ahead"],
                    alias=token,
                )
                resolution_method = "allocated_future_locus"
            else:
                ref.last_referenced_index = token_index
                ref.reference_count += 1
                resolution_method = "explicit_future_locus"
        elif tag == "HERE":
            ref = self._register_or_touch(
                "HERE",
                "time_present",
                token_index,
                explicit_locus=CANONICAL_LOCI["neutral_front"],
                alias=token,
            )
            resolution_method = "explicit_neutral_front"
        else:
            ref = self._most_recent_third_person()
            if ref is not None:
                ref.last_referenced_index = token_index
                ref.reference_count += 1
                if token not in ref.aliases:
                    ref.aliases.append(token)
                resolution_method = "anaphoric_last_referent"
            else:
                ref = self._register_or_touch(
                    "IX_UNBOUND_REF",
                    "pronoun_third",
                    token_index,
                    alias=token,
                )
                resolution_method = "allocated_new_locus"

        record = {
            "token_index": token_index,
            "token": token,
            "referent_id": ref.referent_id,
            "resolved_label": ref.label,
            "locus_name": ref.locus.name,
            "locus": ref.locus.to_dict(),
            "resolution_method": resolution_method,
        }
        self.ix_resolutions.append(record)
        return record

    def _resolve_agreement_hint(self, hint: str, token_index: int) -> tuple[str | None, LocusCoord]:
        h = hint.upper()
        if h == "1":
            ref = self._register_or_touch("I", "pronoun_first", token_index)
            return ref.referent_id, ref.locus
        if h == "2":
            ref = self._register_or_touch("YOU", "pronoun_second", token_index)
            return ref.referent_id, ref.locus
        if h in {"L", "LEFT"}:
            ref = self._most_recent_at_locus("left_locus")
            if ref is not None:
                return ref.referent_id, ref.locus
            return None, CANONICAL_LOCI["left_locus"]
        if h in {"R", "RIGHT"}:
            ref = self._most_recent_at_locus("right_locus")
            if ref is not None:
                return ref.referent_id, ref.locus
            return None, CANONICAL_LOCI["right_locus"]
        ref = self._most_recent_third_person()
        if ref is not None:
            return ref.referent_id, ref.locus
        return None, CANONICAL_LOCI["left_locus"]

    def _annotate_directional_verb(
        self,
        raw_token: str,
        verb: str,
        token_index: int,
        clause_mentions: list[SpatialReferent],
        upcoming_mentions: list[SpatialReferent],
    ) -> dict[str, Any]:
        explicit_match = _EXPLICIT_AGREE_RE.match(raw_token)
        src_ref_id: str | None = None
        dst_ref_id: str | None = None
        src_coord: LocusCoord = _SIGNER_COORD
        dst_coord: LocusCoord = _ADDRESSEE_COORD
        agreement_basis = "default_signer_to_addressee"

        if explicit_match:
            src_ref_id, src_coord = self._resolve_agreement_hint(explicit_match.group("src"), token_index)
            dst_ref_id, dst_coord = self._resolve_agreement_hint(explicit_match.group("dst"), token_index)
            agreement_basis = "explicit_verb_affixes"
        else:
            # Prefer animate participants over inanimate theme objects (e.g. BOOK).
            animate_prior = [r for r in clause_mentions if r.is_animate_candidate]
            dedup_prior: list[SpatialReferent] = []
            seen_ids: set[str] = set()
            for r in animate_prior:
                if r.referent_id not in seen_ids:
                    dedup_prior.append(r)
                    seen_ids.add(r.referent_id)

            animate_next = [r for r in upcoming_mentions if r.is_animate_candidate]

            if len(dedup_prior) >= 2:
                src_ref = dedup_prior[0]
                dst_ref = dedup_prior[1]
                src_ref_id, src_coord = src_ref.referent_id, src_ref.locus
                dst_ref_id, dst_coord = dst_ref.referent_id, dst_ref.locus
                agreement_basis = "sov_prior_participants"
            elif len(dedup_prior) == 1:
                only = dedup_prior[0]
                other_next = [r for r in animate_next if r.referent_id != only.referent_id]
                if other_next:
                    src_ref_id, src_coord = only.referent_id, only.locus
                    dst_ref_id, dst_coord = other_next[0].referent_id, other_next[0].locus
                    agreement_basis = "svo_cross_verb_participants"
                elif only.category == "pronoun_first":
                    src_ref_id, src_coord = only.referent_id, only.locus
                    dst_ref = self._most_recent_third_person()
                    if dst_ref is not None:
                        dst_ref_id, dst_coord = dst_ref.referent_id, dst_ref.locus
                        agreement_basis = "first_person_to_active_referent"
                    else:
                        dst_coord = _ADDRESSEE_COORD
                        agreement_basis = "first_person_to_addressee"
                else:
                    src_ref_id, src_coord = only.referent_id, only.locus
                    signer = self.get_referent("I")
                    if signer is not None:
                        dst_ref_id, dst_coord = signer.referent_id, signer.locus
                        agreement_basis = "referent_to_signer"
                    else:
                        dst_coord = CANONICAL_LOCI["neutral_front"]
                        agreement_basis = "referent_to_neutral_front"
            elif animate_next:
                src_coord = _SIGNER_COORD
                dst_ref_id, dst_coord = animate_next[0].referent_id, animate_next[0].locus
                agreement_basis = "implicit_signer_to_following_referent"

        record = {
            "token_index": token_index,
            "token": raw_token,
            "verb": verb,
            "source_locus": src_coord.name,
            "target_locus": dst_coord.name,
            "source_coord": src_coord.to_dict(),
            "target_coord": dst_coord.to_dict(),
            "source_referent_id": src_ref_id,
            "target_referent_id": dst_ref_id,
            "motion_vector": _vector_diff(src_coord, dst_coord),
            "agreement_basis": agreement_basis,
        }
        self.directional_verbs.append(record)
        return record

    def _classify_referent(self, gloss: str, token_type: str | None) -> ReferentCategory | None:
        if not gloss:
            return None
        if token_type in {"wh", "neg"}:
            return None
        if gloss in _RS_END_TOKENS or gloss in _RS_GENERIC_START_TOKENS or _RS_START_TAG_RE.match(gloss):
            return None
        if _IX_EXPLICIT_RE.match(gloss):
            return None
        if _normalize_directional_verb(gloss) is not None:
            return None
        if gloss in _FIRST_PERSON:
            return "pronoun_first"
        if gloss in _SECOND_PERSON:
            return "pronoun_second"
        if gloss in _THIRD_PERSON:
            return "pronoun_third"
        if gloss in _TIME_PAST:
            return "time_past"
        if gloss in _TIME_FUTURE:
            return "time_future"
        if gloss in _TIME_PRESENT:
            return "time_present"
        if token_type == "time" or gloss in _TIME_UNITS:
            return "time_present"
        if gloss in _NON_REFERENT_TOKENS:
            return None
        if gloss in _ANIMATE_NOUNS:
            return "person"
        if gloss in _INANIMATE_NOUNS:
            return "inanimate_entity"
        if not re.match(r"^[A-Z][A-Z0-9_-]*$", gloss):
            return None
        return "entity"

    def process_tokens(
        self,
        gloss_tokens: Sequence[Any],
    ) -> list[dict[str, Any]]:
        """Process a sequence of gloss tokens, updating persistent state and returning annotations."""
        base_index = self._token_cursor
        normalized: list[tuple[str, str | None]] = [_extract_token_fields(tok) for tok in gloss_tokens]
        annotations: list[dict[str, Any]] = []
        mentions_per_pos: list[SpatialReferent | None] = [None] * len(normalized)

        # First pass: establish referents, time anchors, and IX resolutions in sequence.
        for offset, (gloss, tok_type) in enumerate(normalized):
            idx = base_index + offset
            if not gloss:
                annotations.append(
                    {
                        "token_index": idx,
                        "gloss": gloss,
                        "role": "empty",
                        "referent_id": None,
                        "locus_name": None,
                    }
                )
                continue

            if _RS_END_TOKENS.__contains__(gloss) or _RS_GENERIC_START_TOKENS.__contains__(gloss) or _RS_START_TAG_RE.match(gloss):
                annotations.append(
                    {
                        "token_index": idx,
                        "gloss": gloss,
                        "role": "role_shift_marker",
                        "referent_id": None,
                        "locus_name": None,
                    }
                )
                continue

            if _IX_EXPLICIT_RE.match(gloss):
                ix_res = self.resolve_ix(gloss, idx)
                ref = self.get_referent_by_id(ix_res["referent_id"])
                mentions_per_pos[offset] = ref
                annotations.append(
                    {
                        "token_index": idx,
                        "gloss": gloss,
                        "role": "ix_pointer",
                        "referent_id": ix_res["referent_id"],
                        "locus_name": ix_res["locus_name"],
                    }
                )
                continue

            dir_verb = _normalize_directional_verb(gloss)
            if dir_verb is not None:
                annotations.append(
                    {
                        "token_index": idx,
                        "gloss": gloss,
                        "role": "directional_verb",
                        "verb": dir_verb,
                        "referent_id": None,
                        "locus_name": None,
                    }
                )
                continue

            cat = self._classify_referent(gloss, tok_type)
            if cat is not None:
                ref = self._register_or_touch(gloss, cat, idx)
                mentions_per_pos[offset] = ref
                annotations.append(
                    {
                        "token_index": idx,
                        "gloss": gloss,
                        "role": cat,
                        "referent_id": ref.referent_id,
                        "locus_name": ref.locus.name,
                    }
                )
                continue

            annotations.append(
                {
                    "token_index": idx,
                    "gloss": gloss,
                    "role": "wh" if gloss in _WH_WORDS or tok_type == "wh" else (
                        "neg" if gloss in _NEG_WORDS or tok_type == "neg" else "lexical"
                    ),
                    "referent_id": None,
                    "locus_name": None,
                }
            )

        # Second pass: resolve directional verb agreement using clause participants.
        for offset, (gloss, _tok_type) in enumerate(normalized):
            dir_verb = _normalize_directional_verb(gloss)
            if dir_verb is None:
                continue
            idx = base_index + offset
            prior = [m for m in mentions_per_pos[:offset] if m is not None]
            upcoming = [m for m in mentions_per_pos[offset + 1 :] if m is not None]
            agree = self._annotate_directional_verb(gloss, dir_verb, idx, prior, upcoming)
            annotations[offset]["source_locus"] = agree["source_locus"]
            annotations[offset]["target_locus"] = agree["target_locus"]
            annotations[offset]["motion_vector"] = agree["motion_vector"]

        self._token_cursor = base_index + len(normalized)
        return annotations

    def to_dict(self) -> dict[str, Any]:
        return {
            "token_cursor": self._token_cursor,
            "loci": {name: coord.to_dict() for name, coord in CANONICAL_LOCI.items()},
            "referents": [ref.to_dict() for ref in self._referents_order],
            "ix_resolutions": list(self.ix_resolutions),
            "directional_verbs": list(self.directional_verbs),
        }


def _locus_shift_angles(source_locus: str) -> tuple[float, float, float, str]:
    """Return (torso_yaw_deg, shoulder_shift_deg, head_turn_deg, eye_gaze_target)."""
    if source_locus == "left_locus":
        return (-15.0, -10.0, -18.0, "right_locus")
    if source_locus == "right_locus":
        return (15.0, 10.0, 18.0, "left_locus")
    return (8.0, 5.0, 10.0, "neutral_front")


def detect_role_shifts(
    tokens: Sequence[str],
    token_annotations: Sequence[dict[str, Any]],
    tracker: DiscourseStateTracker,
    english_text: str | None = None,
) -> list[RoleShiftSpan]:
    """Detect explicit or quote-triggered role-shift (constructed action) spans."""
    spans: list[RoleShiftSpan] = []
    span_num = 1
    used_ranges: list[tuple[int, int]] = []

    def _overlaps(start: int, end: int) -> bool:
        return any(not (end < s or start > e) for s, e in used_ranges)

    # 1. Explicit [RS:ROLE] ... [/RS] markers in gloss tokens.
    open_role: str | None = None
    open_start: int | None = None
    for offset, tok in enumerate(tokens):
        m = _RS_START_TAG_RE.match(tok)
        if m:
            open_role = m.group("role").upper()
            open_start = offset
        elif tok in _RS_GENERIC_START_TOKENS:
            open_role = "NARRATED_ROLE"
            open_start = offset
        elif tok in _RS_END_TOKENS and open_start is not None:
            ref = tracker.get_referent(open_role or "")
            src_locus = ref.locus.name if ref is not None else "left_locus"
            yaw, shoulder, head, gaze = _locus_shift_angles(src_locus)
            start_idx = token_annotations[open_start]["token_index"]
            end_idx = token_annotations[offset]["token_index"]
            spans.append(
                RoleShiftSpan(
                    span_id=f"rs_{span_num}",
                    start_index=start_idx,
                    end_index=end_idx,
                    role_label=open_role or "NARRATED_ROLE",
                    shift_type="constructed_action",
                    torso_yaw_deg=yaw,
                    shoulder_shift_deg=shoulder,
                    head_turn_deg=head,
                    eye_gaze_target=gaze,
                    source_locus=src_locus,
                    detection_method="explicit_rs_tag",
                )
            )
            used_ranges.append((open_start, offset))
            span_num += 1
            open_role = None
            open_start = None

    # 2. Quoted speech detected from English source text + reporting verb anchor.
    if english_text:
        for quote_match in _QUOTE_RE.finditer(english_text):
            excerpt = quote_match.group(1).strip()
            if not excerpt:
                continue
            quote_words = [
                w.upper() for w in re.findall(r"[A-Za-z0-9']+", excerpt) if w.strip()
            ]
            # Anchor speaker from reporting verb or preceding referent in tokens.
            rep_pos: int | None = None
            for offset, tok in enumerate(tokens):
                if tok in _REPORTING_VERBS:
                    rep_pos = offset
                    break

            start_off: int | None = None
            end_off: int | None = None
            if rep_pos is not None and rep_pos + 1 < len(tokens):
                start_off = rep_pos + 1
                end_off = len(tokens) - 1
            elif quote_words:
                # Try matching any quoted word directly inside gloss tokens.
                hit_indices = [i for i, t in enumerate(tokens) if t in quote_words]
                if hit_indices:
                    start_off = hit_indices[0]
                    end_off = hit_indices[-1]
            if start_off is None or end_off is None or _overlaps(start_off, end_off):
                continue

            speaker_label = "SPEAKER"
            src_locus = "left_locus"
            search_end = rep_pos if rep_pos is not None else start_off
            for j in range(search_end - 1, -1, -1):
                ref_id = token_annotations[j].get("referent_id")
                if ref_id:
                    ref = tracker.get_referent_by_id(ref_id)
                    if ref is not None and ref.is_animate_candidate:
                        speaker_label = ref.label
                        src_locus = ref.locus.name
                        break

            yaw, shoulder, head, gaze = _locus_shift_angles(src_locus)
            spans.append(
                RoleShiftSpan(
                    span_id=f"rs_{span_num}",
                    start_index=token_annotations[start_off]["token_index"],
                    end_index=token_annotations[end_off]["token_index"],
                    role_label=speaker_label,
                    shift_type="quoted_speech",
                    torso_yaw_deg=yaw,
                    shoulder_shift_deg=shoulder,
                    head_turn_deg=head,
                    eye_gaze_target=gaze,
                    source_locus=src_locus,
                    detection_method="english_quote_reporting_verb" if rep_pos is not None else "english_quote_token_overlap",
                    text_excerpt=excerpt,
                )
            )
            used_ranges.append((start_off, end_off))
            span_num += 1

    return spans


def _build_mouthing_events(
    tokens: Sequence[str],
    token_annotations: Sequence[dict[str, Any]],
) -> list[MouthingEvent]:
    """Generate structural ARKit 52 mouthing descriptors (not a trained phoneme model)."""
    events: list[MouthingEvent] = []
    for offset, gloss in enumerate(tokens):
        ann = token_annotations[offset]
        idx = ann["token_index"]
        if not gloss or ann.get("role") == "role_shift_marker":
            continue

        if gloss in _WH_WORDS:
            pattern = "wh_question_posture"
            weights = {"browDownLeft": 0.65, "browDownRight": 0.65, "jawOpen": 0.25, "mouthFunnel": 0.2}
        elif gloss in _NEG_WORDS:
            pattern = "negation_tight_mouth"
            weights = {"browDownLeft": 0.55, "browDownRight": 0.55, "mouthPressLeft": 0.4, "mouthPressRight": 0.4}
        elif any(v in gloss for v in ("O", "U")):
            pattern = "rounded_vowel_descriptor"
            weights = {"jawOpen": 0.25, "mouthFunnel": 0.55, "mouthPucker": 0.45}
        elif any(v in gloss for v in ("A", "E")):
            pattern = "open_vowel_descriptor"
            weights = {"jawOpen": 0.5, "mouthFunnel": 0.1}
        elif any(c in gloss for c in ("M", "B", "P")):
            pattern = "bilabial_closure_descriptor"
            weights = {"mouthClose": 0.6, "jawOpen": 0.05}
        else:
            pattern = "neutral_mouth_descriptor"
            weights = {"jawOpen": 0.1}

        events.append(
            MouthingEvent(
                token_index=idx,
                gloss=gloss,
                mouth_pattern=pattern,
                blendshapes=weights,
            )
        )
    return events


def _gaze_blendshapes_for_locus(target_locus: str, reason: str) -> dict[str, float]:
    if target_locus == "left_locus":
        bs: dict[str, float] = {"eyeLookOutLeft": 0.65, "eyeLookInRight": 0.65}
    elif target_locus == "right_locus":
        bs = {"eyeLookInLeft": 0.65, "eyeLookOutRight": 0.65}
    elif target_locus == "past_behind":
        bs = {"eyeLookOutLeft": 0.5, "eyeLookUpLeft": 0.35, "eyeLookUpRight": 0.35}
    elif target_locus == "future_ahead":
        bs = {"eyeLookUpLeft": 0.2, "eyeLookUpRight": 0.2}
    else:
        bs = {"eyeLookUpLeft": 0.0, "eyeLookUpRight": 0.0}

    if reason == "question_nmm":
        bs["browDownLeft"] = 0.65
        bs["browDownRight"] = 0.65
    elif reason == "referent_establishment":
        bs["browInnerUp"] = 0.35
    return bs


def _build_gaze_events(
    tokens: Sequence[str],
    token_annotations: Sequence[dict[str, Any]],
    role_shifts: Sequence[RoleShiftSpan],
) -> list[GazeEvent]:
    """Generate structural ARKit 52 gaze descriptors (not a trained gaze model)."""
    events: list[GazeEvent] = []

    for offset, ann in enumerate(token_annotations):
        idx = ann["token_index"]
        role = ann.get("role")
        if role == "ix_pointer" and ann.get("locus_name"):
            target = str(ann["locus_name"])
            events.append(
                GazeEvent(
                    start_index=idx,
                    end_index=idx,
                    target_locus=target,
                    reason="ix_pointing",
                    blendshapes=_gaze_blendshapes_for_locus(target, "ix_pointing"),
                )
            )
        elif role == "directional_verb" and ann.get("target_locus"):
            target = str(ann["target_locus"])
            events.append(
                GazeEvent(
                    start_index=idx,
                    end_index=idx,
                    target_locus=target,
                    reason="directional_agreement",
                    blendshapes=_gaze_blendshapes_for_locus(target, "directional_agreement"),
                )
            )
        elif role in {"person", "entity", "time_past", "time_future"} and ann.get("locus_name"):
            target = str(ann["locus_name"])
            events.append(
                GazeEvent(
                    start_index=idx,
                    end_index=idx,
                    target_locus=target,
                    reason="referent_establishment",
                    blendshapes=_gaze_blendshapes_for_locus(target, "referent_establishment"),
                )
            )
        elif offset < len(tokens) and tokens[offset] in _WH_WORDS:
            events.append(
                GazeEvent(
                    start_index=idx,
                    end_index=idx,
                    target_locus="neutral_front",
                    reason="question_nmm",
                    blendshapes=_gaze_blendshapes_for_locus("neutral_front", "question_nmm"),
                )
            )

    for rs in role_shifts:
        events.append(
            GazeEvent(
                start_index=rs.start_index,
                end_index=rs.end_index,
                target_locus=rs.eye_gaze_target,
                reason="role_shift",
                blendshapes=_gaze_blendshapes_for_locus(rs.eye_gaze_target, "role_shift"),
            )
        )

    return events


def annotate_discourse(
    gloss_tokens: Sequence[Any],
    *,
    english_text: str | None = None,
    dialect: str = "pan_india_standard",
    tracker: DiscourseStateTracker | None = None,
) -> dict[str, Any]:
    """Annotate gloss tokens with Level-5 ISL discourse metadata as a JSON-serializable dict.

    Args:
        gloss_tokens: Sequence of gloss strings, ``GlossToken`` instances, or dicts with ``"gloss"``.
        english_text: Optional English source sentence used for quoted-speech role-shift detection.
        dialect: Requested dialect ID (transparently falls back to ``pan_india_standard``).
        tracker: Optional persistent ``DiscourseStateTracker`` reused across cues/utterances.

    Returns:
        A JSON-serializable ``DiscourseAnnotation`` dictionary.
    """
    active_tracker = tracker if tracker is not None else DiscourseStateTracker()
    normalized_tokens = [_extract_token_fields(tok)[0] for tok in gloss_tokens]
    token_annotations = active_tracker.process_tokens(gloss_tokens)
    role_shifts = detect_role_shifts(
        normalized_tokens,
        token_annotations,
        active_tracker,
        english_text=english_text,
    )
    mouthing_events = _build_mouthing_events(normalized_tokens, token_annotations)
    gaze_events = _build_gaze_events(normalized_tokens, token_annotations, role_shifts)
    dialect_resolution = resolve_dialect(dialect)

    return {
        "schema": SCHEMA_NAME,
        "schema_version": SCHEMA_VERSION,
        "status": SCAFFOLD_STATUS,
        "tokens": normalized_tokens,
        "token_annotations": token_annotations,
        "english_text": english_text,
        "dialect": dialect_resolution,
        "loci": {name: coord.to_dict() for name, coord in CANONICAL_LOCI.items()},
        "referents": [ref.to_dict() for ref in active_tracker.referents],
        "ix_resolutions": list(active_tracker.ix_resolutions),
        "directional_verbs": list(active_tracker.directional_verbs),
        "role_shifts": [rs.to_dict() for rs in role_shifts],
        "mouthing_events": [m.to_dict() for m in mouthing_events],
        "gaze_events": [g.to_dict() for g in gaze_events],
        "tracker_state": active_tracker.to_dict(),
        "disclaimers": [
            "MouthingEvent and GazeEvent are structural ARKit 52 blendshape descriptors, not trained audio-to-phoneme or gaze models.",
            "Dialect registry entries are unverified scaffolds with zero fabricated regional sign vocabulary overrides.",
        ],
    }


__all__ = [
    "ARKIT_52_BLENDSHAPES",
    "CANONICAL_LOCI",
    "DIALECT_REGISTRY",
    "DIRECTIONAL_VERBS",
    "DialectProfile",
    "DiscourseStateTracker",
    "GazeEvent",
    "LocusCoord",
    "MouthingEvent",
    "RoleShiftSpan",
    "SCAFFOLD_STATUS",
    "SCHEMA_NAME",
    "SCHEMA_VERSION",
    "SpatialReferent",
    "annotate_discourse",
    "detect_role_shifts",
    "list_dialects",
    "resolve_dialect",
]

"""isl_caption: Multilingual Indian Sign Language (ISL) caption planning pipeline."""

from .gloss import GlossResult, gloss_cue, gloss_text, lemmatize_word
from .lexicon import Lexicon, LexiconEntry, NEUTRAL_IDLE_POSE
from .mediapipe_retarget import (
    compute_finger_curls,
    compute_hand_spread,
    extract_face_state,
    is_holistic_frame_dict,
    retarget_holistic_dict,
    retarget_holistic_frame,
    retarget_holistic_sequence,
)
from .pose_io import build_plan, load_pose_file
from .schema import (
    SCHEMA_VERSION,
    CaptionPlan,
    Cue,
    FaceState,
    GlossToken,
    NMMTag,
    PoseFrame,
    PoseSource,
    PoseState,
    TokenType,
    TranslationBackend,
)
from .streaming import (
    StreamClause,
    StreamingClauseBuffer,
    StreamingSessionManager,
    StreamUpdate,
)
from .subtitles import RawCue, detect_format, parse_srt, parse_subtitles, parse_vtt, segment_plain_text
from .translate import (
    SUPPORTED_LANGUAGES,
    LanguageInfo,
    TranslationResult,
    detect_language,
    list_languages,
    normalize_language_tag,
    translate_texts,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "SCHEMA_VERSION",
    "CaptionPlan",
    "Cue",
    "FaceState",
    "GlossResult",
    "GlossToken",
    "LanguageInfo",
    "Lexicon",
    "LexiconEntry",
    "NEUTRAL_IDLE_POSE",
    "NMMTag",
    "PoseFrame",
    "PoseSource",
    "PoseState",
    "RawCue",
    "SUPPORTED_LANGUAGES",
    "StreamClause",
    "StreamUpdate",
    "StreamingClauseBuffer",
    "StreamingSessionManager",
    "TokenType",
    "TranslationBackend",
    "TranslationResult",
    "build_plan",
    "compute_finger_curls",
    "compute_hand_spread",
    "detect_format",
    "detect_language",
    "extract_face_state",
    "gloss_cue",
    "gloss_text",
    "is_holistic_frame_dict",
    "lemmatize_word",
    "list_languages",
    "load_pose_file",
    "normalize_language_tag",
    "parse_srt",
    "parse_subtitles",
    "parse_vtt",
    "retarget_holistic_dict",
    "retarget_holistic_frame",
    "retarget_holistic_sequence",
    "segment_plain_text",
    "translate_texts",
]

"""Rule-based English -> ISL SOV Gloss + Non-Manual Marker (NMM) reorderer.

Target clause template:
    [TIME] + [TOPIC] + Subject + Object + Verb/Predicate + [NEG / WH]

Pure Python standard library implementation with zero external downloads.
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Protocol

from .schema import GlossToken, NMMTag, PoseSource, TokenType


class LexiconLookup(Protocol):
    """Minimal protocol implemented by `isl_caption.lexicon.Lexicon`."""

    def resolve_pose_source(self, gloss: str) -> PoseSource: ...


@dataclass(slots=True)
class GlossResult:
    """Glossed tokens and cue-level NMM markers for a single subtitle cue."""

    tokens: list[GlossToken]
    nmm_markers: list[NMMTag]


_CONTRACTIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bwon['’]t\b", re.IGNORECASE), "will not"),
    (re.compile(r"\bcan['’]t\b", re.IGNORECASE), "can not"),
    (re.compile(r"\bcannot\b", re.IGNORECASE), "can not"),
    (re.compile(r"\bshan['’]t\b", re.IGNORECASE), "shall not"),
    (re.compile(r"\bdon['’]t\b", re.IGNORECASE), "do not"),
    (re.compile(r"\bdoesn['’]t\b", re.IGNORECASE), "does not"),
    (re.compile(r"\bdidn['’]t\b", re.IGNORECASE), "did not"),
    (re.compile(r"\bisn['’]t\b", re.IGNORECASE), "is not"),
    (re.compile(r"\baren['’]t\b", re.IGNORECASE), "are not"),
    (re.compile(r"\bwasn['’]t\b", re.IGNORECASE), "was not"),
    (re.compile(r"\bweren['’]t\b", re.IGNORECASE), "were not"),
    (re.compile(r"\bhaven['’]t\b", re.IGNORECASE), "have not"),
    (re.compile(r"\bhasn['’]t\b", re.IGNORECASE), "has not"),
    (re.compile(r"\bhadn['’]t\b", re.IGNORECASE), "had not"),
    (re.compile(r"\bwouldn['’]t\b", re.IGNORECASE), "would not"),
    (re.compile(r"\bcouldn['’]t\b", re.IGNORECASE), "could not"),
    (re.compile(r"\bshouldn['’]t\b", re.IGNORECASE), "should not"),
    (re.compile(r"\bi['’]m\b", re.IGNORECASE), "i am"),
    (re.compile(r"\byou['’]re\b", re.IGNORECASE), "you are"),
    (re.compile(r"\bwe['’]re\b", re.IGNORECASE), "we are"),
    (re.compile(r"\bthey['’]re\b", re.IGNORECASE), "they are"),
    (re.compile(r"\bhe['’]s\b", re.IGNORECASE), "he is"),
    (re.compile(r"\bshe['’]s\b", re.IGNORECASE), "she is"),
    (re.compile(r"\bit['’]s\b", re.IGNORECASE), "it is"),
    (re.compile(r"\bwhat['’]s\b", re.IGNORECASE), "what is"),
    (re.compile(r"\bwhere['’]s\b", re.IGNORECASE), "where is"),
    (re.compile(r"\bwho['’]s\b", re.IGNORECASE), "who is"),
    (re.compile(r"\bwhen['’]s\b", re.IGNORECASE), "when is"),
    (re.compile(r"\bwhy['’]s\b", re.IGNORECASE), "why is"),
    (re.compile(r"\bhow['’]s\b", re.IGNORECASE), "how is"),
    (re.compile(r"\blet['’]s\b", re.IGNORECASE), "let us"),
    (re.compile(r"\bi['’]ll\b", re.IGNORECASE), "i will"),
    (re.compile(r"\byou['’]ll\b", re.IGNORECASE), "you will"),
    (re.compile(r"\bwe['’]ll\b", re.IGNORECASE), "we will"),
    (re.compile(r"\bthey['’]ll\b", re.IGNORECASE), "they will"),
    (re.compile(r"\bi['’]ve\b", re.IGNORECASE), "i have"),
    (re.compile(r"\byou['’]ve\b", re.IGNORECASE), "you have"),
    (re.compile(r"\bwe['’]ve\b", re.IGNORECASE), "we have"),
    (re.compile(r"\bthey['’]ve\b", re.IGNORECASE), "they have"),
    (re.compile(r"\bdont\b", re.IGNORECASE), "do not"),
    (re.compile(r"\bdoesnt\b", re.IGNORECASE), "does not"),
    (re.compile(r"\bdidnt\b", re.IGNORECASE), "did not"),
    (re.compile(r"\bcant\b", re.IGNORECASE), "can not"),
)

_WORD_RE = re.compile(r"[^\s,;:.!?।॥؟۔()\[\]{}\"'“”‘’]+", re.UNICODE)

ARTICLES = frozenset({"a", "an", "the"})
COPULAS = frozenset({"is", "am", "are", "was", "were", "be", "been", "being"})
DO_AUXILIARIES = frozenset({"do", "does", "did"})
MODAL_AUXILIARIES = frozenset({"will", "shall", "would", "could", "should", "may", "might"})
HAVE_AUXILIARIES = frozenset({"have", "has", "had"})
STRIP_PREPOSITIONS = frozenset({"to", "of"})

LEADING_YN_AUX = COPULAS | DO_AUXILIARIES | MODAL_AUXILIARIES | frozenset({"can", "have", "has", "had"})

TIME_WORDS = frozenset(
    {
        "YESTERDAY",
        "TOMORROW",
        "TODAY",
        "TONIGHT",
        "NOW",
        "LATER",
        "MORNING",
        "AFTERNOON",
        "EVENING",
        "NIGHT",
        "WEEK",
        "MONTH",
        "YEAR",
        "SOON",
        "ALWAYS",
        "BEFORE",
        "AFTER",
        "EARLY",
        "LATE",
        "MONDAY",
        "TUESDAY",
        "WEDNESDAY",
        "THURSDAY",
        "FRIDAY",
        "SATURDAY",
        "SUNDAY",
    }
)
TIME_MODIFIERS = frozenset({"NEXT", "LAST", "THIS", "EVERY", "RIGHT"})

WH_WORDS = frozenset({"WHO", "WHAT", "WHERE", "WHEN", "WHY", "HOW", "WHICH"})
NEG_WORDS = frozenset({"NOT", "NEVER", "NO", "NONE", "NOBODY", "NOTHING", "NOWHERE", "NEITHER"})
SUBJECT_PRONOUNS = frozenset({"I", "YOU", "WE", "THEY", "HE", "SHE", "IT"})

COMMON_VERBS = frozenset(
    {
        "GO",
        "COME",
        "EAT",
        "DRINK",
        "SEE",
        "WATCH",
        "LOOK",
        "HEAR",
        "LISTEN",
        "SPEAK",
        "TALK",
        "SAY",
        "TELL",
        "ASK",
        "ANSWER",
        "LEARN",
        "TEACH",
        "STUDY",
        "READ",
        "WRITE",
        "WORK",
        "PLAY",
        "WALK",
        "RUN",
        "SIT",
        "STAND",
        "SLEEP",
        "WAKE",
        "BUY",
        "SELL",
        "GIVE",
        "TAKE",
        "BRING",
        "SEND",
        "GET",
        "MAKE",
        "BUILD",
        "OPEN",
        "CLOSE",
        "START",
        "BEGIN",
        "STOP",
        "END",
        "FINISH",
        "WAIT",
        "HELP",
        "NEED",
        "WANT",
        "LIKE",
        "LOVE",
        "HATE",
        "KNOW",
        "UNDERSTAND",
        "THINK",
        "REMEMBER",
        "FORGET",
        "MEET",
        "LIVE",
        "STAY",
        "CALL",
        "SHOW",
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
        "LAUGH",
        "CRY",
        "FEEL",
        "TRY",
        "KEEP",
        "PUT",
        "HOLD",
        "PUSH",
        "PULL",
        "CUT",
        "CHOOSE",
        "CHECK",
        "FOLLOW",
        "PAY",
        "SIGN",
        "TYPE",
        "SHARE",
        "CREATE",
        "CHANGE",
        "SAVE",
        "LEAVE",
        "ARRIVE",
        "ENTER",
        "EXIT",
        "JOIN",
        "WIN",
        "LOSE",
        "PASS",
        "FAIL",
        "BORROW",
        "LEND",
        "WEAR",
        "FIX",
        "BREAK",
        "HAVE",
        "CAN",
    }
)

IRREGULAR_LEMMAS: dict[str, str] = {
    "going": "GO",
    "went": "GO",
    "gone": "GO",
    "goes": "GO",
    "coming": "COME",
    "came": "COME",
    "comes": "COME",
    "eating": "EAT",
    "ate": "EAT",
    "eaten": "EAT",
    "drinking": "DRINK",
    "drank": "DRINK",
    "drunk": "DRINK",
    "seeing": "SEE",
    "saw": "SEE",
    "seen": "SEE",
    "buying": "BUY",
    "bought": "BUY",
    "selling": "SELL",
    "sold": "SELL",
    "giving": "GIVE",
    "gave": "GIVE",
    "given": "GIVE",
    "taking": "TAKE",
    "took": "TAKE",
    "taken": "TAKE",
    "making": "MAKE",
    "made": "MAKE",
    "bringing": "BRING",
    "brought": "BRING",
    "sending": "SEND",
    "sent": "SEND",
    "getting": "GET",
    "got": "GET",
    "gotten": "GET",
    "running": "RUN",
    "ran": "RUN",
    "sitting": "SIT",
    "sat": "SIT",
    "standing": "STAND",
    "stood": "STAND",
    "sleeping": "SLEEP",
    "slept": "SLEEP",
    "speaking": "SPEAK",
    "spoke": "SPEAK",
    "spoken": "SPEAK",
    "saying": "SAY",
    "said": "SAY",
    "telling": "TELL",
    "told": "TELL",
    "knowing": "KNOW",
    "knew": "KNOW",
    "known": "KNOW",
    "thinking": "THINK",
    "thought": "THINK",
    "writing": "WRITE",
    "wrote": "WRITE",
    "written": "WRITE",
    "reading": "READ",
    "learning": "LEARN",
    "learned": "LEARN",
    "learnt": "LEARN",
    "teaching": "TEACH",
    "taught": "TEACH",
    "studying": "STUDY",
    "studied": "STUDY",
    "studies": "STUDY",
    "working": "WORK",
    "worked": "WORK",
    "walking": "WALK",
    "walked": "WALK",
    "finding": "FIND",
    "found": "FIND",
    "feeling": "FEEL",
    "felt": "FEEL",
    "leaving": "LEAVE",
    "left": "LEAVE",
    "meeting": "MEET",
    "met": "MEET",
    "paying": "PAY",
    "paid": "PAY",
    "keeping": "KEEP",
    "kept": "KEEP",
    "building": "BUILD",
    "built": "BUILD",
    "understanding": "UNDERSTAND",
    "understood": "UNDERSTAND",
    "hearing": "HEAR",
    "heard": "HEAR",
    "winning": "WIN",
    "won": "WIN",
    "losing": "LOSE",
    "lost": "LOSE",
    "breaking": "BREAK",
    "broke": "BREAK",
    "broken": "BREAK",
    "choosing": "CHOOSE",
    "chose": "CHOOSE",
    "chosen": "CHOOSE",
    "forgetting": "FORGET",
    "forgot": "FORGET",
    "forgotten": "FORGET",
    "having": "HAVE",
    "has": "HAVE",
    "had": "HAVE",
    "cannot": "NOT",
    "children": "CHILD",
    "people": "PERSON",
    "men": "MAN",
    "women": "WOMAN",
    "feet": "FOOT",
    "teeth": "TOOTH",
    "mice": "MOUSE",
    "better": "GOOD",
    "best": "GOOD",
    "worse": "BAD",
    "worst": "BAD",
    "thanks": "THANK",
    "thank": "THANK",
    "thanking": "THANK",
    "thanked": "THANK",
    "hi": "HELLO",
    "hey": "HELLO",
    "greetings": "HELLO",
}

_PROTECT_ING = frozenset(
    {
        "ring",
        "sing",
        "bring",
        "king",
        "wing",
        "thing",
        "string",
        "spring",
        "morning",
        "evening",
        "nothing",
        "something",
        "everything",
        "anything",
        "during",
        "ceiling",
        "building",
        "feeling",
        "meeting",
    }
)
_RESTORE_E_ING = frozenset(
    {
        "mak",
        "com",
        "writ",
        "giv",
        "tak",
        "liv",
        "lov",
        "mov",
        "us",
        "hop",
        "clos",
        "chang",
        "sav",
        "leav",
        "driv",
        "smil",
        "danc",
        "typ",
        "shar",
        "creat",
        "arriv",
        "choos",
        "los",
        "bor",
        "car",
        "hat",
    }
)
_PROTECT_ED = frozenset(
    {
        "bed",
        "red",
        "led",
        "fed",
        "need",
        "feed",
        "seed",
        "speed",
        "hundred",
        "tired",
        "excited",
        "interested",
    }
)
_RESTORE_E_ED = frozenset(
    {
        "lik",
        "lov",
        "liv",
        "clos",
        "typ",
        "mov",
        "chang",
        "sav",
        "smil",
        "danc",
        "shar",
        "creat",
        "arriv",
        "us",
        "hop",
        "car",
        "hat",
        "invit",
        "decid",
    }
)
_PROTECT_S = frozenset(
    {
        "this",
        "his",
        "yes",
        "us",
        "as",
        "is",
        "was",
        "has",
        "does",
        "always",
        "plus",
        "news",
        "class",
        "glass",
        "bus",
        "gas",
        "dress",
        "boss",
        "pass",
        "cross",
        "address",
        "progress",
        "across",
        "thanks",
        "please",
        "because",
        "house",
        "close",
        "these",
        "those",
        "whose",
        "course",
        "else",
        "india",
    }
)


def _is_ascii_word(word: str) -> bool:
    return bool(word) and all(ord(ch) < 128 and (ch.isalpha() or ch in {"'", "-", "’"}) for ch in word)


def lemmatize_word(word: str) -> str:
    """Return an uppercased ISL-style lemma using irregular lookups and safe suffix rules."""
    cleaned = word.strip(".,!?;:()[]{}\"'“”‘’।॥؟۔")
    if not cleaned:
        return ""
    if not _is_ascii_word(cleaned):
        return cleaned

    lower = cleaned.lower()
    if lower in IRREGULAR_LEMMAS:
        return IRREGULAR_LEMMAS[lower]
    upper = lower.upper()
    if upper in TIME_WORDS or upper in WH_WORDS or upper in NEG_WORDS or lower in {"i", "you", "me", "my", "your", "we", "our", "they", "their", "he", "she", "it"}:
        return upper

    # Keep short acronyms intact (e.g. ISL, TV, AI).
    if cleaned.isupper() and 2 <= len(cleaned) <= 5:
        return cleaned

    # -ing
    if len(lower) > 4 and lower.endswith("ing") and lower not in _PROTECT_ING:
        stem = lower[:-3]
        if len(stem) >= 3 and stem[-1] == stem[-2] and stem[-1] not in {"s", "l", "z"}:
            return stem[:-1].upper()
        if stem in _RESTORE_E_ING:
            return (stem + "e").upper()
        return stem.upper()

    # -ed
    if len(lower) > 3 and lower.endswith("ed") and lower not in _PROTECT_ED:
        if lower.endswith("ied") and len(lower) > 4:
            return (lower[:-3] + "y").upper()
        stem = lower[:-2]
        if len(stem) >= 3 and stem[-1] == stem[-2] and stem[-1] not in {"s", "l", "z"}:
            return stem[:-1].upper()
        if stem in _RESTORE_E_ED:
            return (stem + "e").upper()
        return stem.upper()

    # -s / -es / -ies plural / 3sg
    if len(lower) > 3 and lower.endswith("s") and not lower.endswith("ss") and lower not in _PROTECT_S:
        if lower.endswith("ies") and len(lower) > 4:
            return (lower[:-3] + "y").upper()
        if lower.endswith(("ches", "shes", "xes", "zes", "oes")) and len(lower) > 4:
            return lower[:-2].upper()
        if lower.endswith("es") and lower[-3] == "s":
            return lower[:-2].upper()
        if not lower.endswith(("us", "is", "as")):
            return lower[:-1].upper()

    return lower.upper()


def _expand_contractions(text: str) -> str:
    expanded = text
    for pattern, replacement in _CONTRACTIONS:
        expanded = pattern.sub(replacement, expanded)
    return expanded


@dataclass(slots=True)
class _RawItem:
    source_word: str
    lemma: str
    raw_lower: str
    looks_like_verb: bool
    is_topic: bool = False


def _looks_verb_form(raw_lower: str, lemma: str) -> bool:
    if lemma in COMMON_VERBS:
        return True
    if raw_lower.endswith("ing") and raw_lower not in _PROTECT_ING and len(raw_lower) > 4:
        return True
    if raw_lower.endswith("ed") and raw_lower not in _PROTECT_ED and len(raw_lower) > 4:
        return True
    return False


def _detect_topic_prefix(expanded: str) -> tuple[list[str], str]:
    """Detect simple comma-fronted topic phrases like 'Book, I like it' or 'As for school, I go'."""
    if "," not in expanded:
        return [], expanded
    left, right = expanded.split(",", 1)
    left_clean = left.strip()
    right_clean = right.strip()
    right_words = _WORD_RE.findall(right_clean)
    if not left_clean or not right_words:
        return [], expanded
    first_right = right_words[0].lower()
    if first_right not in {"i", "you", "we", "they", "he", "she"}:
        return [], expanded
    left_lower = left_clean.lower()
    if left_lower.startswith(("as for ", "regarding ", "about ")):
        left_clean = re.sub(r"^(?:as for|regarding|about)\s+", "", left_clean, flags=re.IGNORECASE).strip()
        return _WORD_RE.findall(left_clean), right_clean
    left_words = _WORD_RE.findall(left_clean)
    if 1 <= len(left_words) <= 3:
        first_left_lemma = lemmatize_word(left_words[0])
        if first_left_lemma in {"HELLO", "YES", "NO", "PLEASE", "SORRY", "THANK"} or first_left_lemma in TIME_WORDS:
            return [], expanded
        return left_words, right_clean
    return [], expanded


def _reorder_items(
    expanded: str,
    original_text: str,
) -> tuple[list[tuple[_RawItem, TokenType, NMMTag]], list[NMMTag]]:
    raw_stripped = original_text.strip()
    has_qmark = raw_stripped.endswith("?") or raw_stripped.endswith("؟")

    topic_words_raw, body_text = _detect_topic_prefix(expanded)
    body_words = _WORD_RE.findall(body_text)
    if not body_words and not topic_words_raw:
        return [], ["neutral"]

    all_raw_words: list[tuple[str, bool]] = [(w, True) for w in topic_words_raw] + [
        (w, False) for w in body_words
    ]
    leading_word_lower = body_words[0].lower() if body_words else ""
    starts_with_aux = leading_word_lower in LEADING_YN_AUX

    filtered: list[_RawItem] = []
    n = len(all_raw_words)
    for idx, (raw_word, is_topic_flag) in enumerate(all_raw_words):
        raw_lower = raw_word.lower()
        if raw_lower in ARTICLES:
            continue
        if raw_lower in COPULAS:
            continue
        if raw_lower in STRIP_PREPOSITIONS:
            continue
        if raw_lower in DO_AUXILIARIES:
            continue
        if raw_lower in MODAL_AUXILIARIES:
            continue
        if raw_lower in HAVE_AUXILIARIES:
            next_lower = all_raw_words[idx + 1][0].lower() if idx + 1 < n else ""
            if next_lower in {"not", "never", "been"} or (
                next_lower and next_lower.endswith("ed") and next_lower not in _PROTECT_ED
            ):
                continue
        lemma = lemmatize_word(raw_word)
        if not lemma:
            continue
        if raw_lower in {"can"} and idx + 1 < n:
            next_lemma = lemmatize_word(all_raw_words[idx + 1][0])
            if next_lemma in COMMON_VERBS and (idx == 0 or (idx == 1 and all_raw_words[0][0].lower() in {"i", "you", "we", "they", "he", "she"})):
                # Keep CAN only for negation contrast or drop pure modal before main verb?
                # Keeping CAN at the end or dropping keeps simple SOV crisp; keep if standalone.
                continue
        filtered.append(
            _RawItem(
                source_word=raw_word,
                lemma=lemma,
                raw_lower=raw_lower,
                looks_like_verb=_looks_verb_form(raw_lower, lemma),
                is_topic=is_topic_flag,
            )
        )

    time_slot: list[_RawItem] = []
    topic_slot: list[_RawItem] = []
    core_slot: list[_RawItem] = []
    neg_slot: list[_RawItem] = []
    wh_slot: list[_RawItem] = []

    idx = 0
    while idx < len(filtered):
        item = filtered[idx]
        if item.is_topic:
            topic_slot.append(item)
            idx += 1
            continue
        if item.lemma in WH_WORDS:
            wh_slot.append(item)
            idx += 1
            continue
        if item.lemma in NEG_WORDS:
            neg_slot.append(item)
            idx += 1
            continue
        if item.lemma in TIME_MODIFIERS and idx + 1 < len(filtered) and filtered[idx + 1].lemma in TIME_WORDS:
            time_slot.append(item)
            time_slot.append(filtered[idx + 1])
            idx += 2
            continue
        if item.lemma in TIME_WORDS:
            time_slot.append(item)
            idx += 1
            continue
        core_slot.append(item)
        idx += 1

    # SOV reordering on core_slot: if a verb sits before remaining non-verb objects, move verb(s) to end.
    reordered_core = _apply_sov(core_slot)

    # Determine cue-level NMM markers.
    has_wh = bool(wh_slot)
    has_neg = bool(neg_slot)
    has_yn = (has_qmark or starts_with_aux) and not has_wh
    has_topic = bool(topic_slot) or bool(time_slot)

    nmm_markers: list[NMMTag] = []
    if has_topic:
        nmm_markers.append("topic")
    if has_neg:
        nmm_markers.append("negation")
    if has_wh:
        nmm_markers.append("wh_question")
    elif has_yn:
        nmm_markers.append("yn_question")
    if not nmm_markers:
        nmm_markers.append("neutral")

    base_clause_nmm: NMMTag
    if has_wh:
        base_clause_nmm = "wh_question"
    elif has_yn:
        base_clause_nmm = "yn_question"
    else:
        base_clause_nmm = "neutral"

    ordered: list[tuple[_RawItem, TokenType, NMMTag]] = []
    for item in time_slot:
        ordered.append((item, "time", "topic"))
    for item in topic_slot:
        ordered.append((item, "topic", "topic"))
    for idx_core, item in enumerate(reordered_core):
        token_nmm = base_clause_nmm
        # Scope negation lightly over the immediately preceding predicate verb if no question marker.
        if has_neg and base_clause_nmm == "neutral" and idx_core == len(reordered_core) - 1 and item.looks_like_verb:
            token_nmm = "negation"
        ordered.append((item, "sign", token_nmm))
    for item in neg_slot:
        ordered.append((item, "neg", "negation"))
    for item in wh_slot:
        ordered.append((item, "wh", "wh_question"))

    return ordered, nmm_markers


def _apply_sov(core: list[_RawItem]) -> list[_RawItem]:
    """Reorder English SVO core clauses to ISL SOV while preserving noun phrases."""
    if len(core) < 3:
        return core

    # Check standard pronoun/noun subject followed by a verb and objects/locations.
    subject_idx = 0 if core[0].lemma in SUBJECT_PRONOUNS else None
    verb_search_start = 1 if subject_idx is not None else 0

    verb_idx: int | None = None
    for i in range(verb_search_start, len(core) - 1):
        if core[i].looks_like_verb and core[i].lemma not in {"GOOD", "BAD"}:
            # Avoid reordering if it's a greeting like "THANK YOU" or "HELLO FRIEND".
            if core[i].lemma in {"HELLO", "PLEASE", "SORRY", "WELCOME", "THANK"}:
                continue
            verb_idx = i
            break

    if verb_idx is None:
        return core

    subject_part = core[:verb_idx]
    verb_item = core[verb_idx]
    rest = core[verb_idx + 1 :]
    if not rest:
        return core
    # Avoid moving a verb past another trailing verb if it's already verb-final or serial.
    return subject_part + rest + [verb_item]


def _allocate_token_timings(
    items: list[tuple[str, TokenType, str, PoseSource, NMMTag]],
    start_sec: float,
    end_sec: float,
) -> list[GlossToken]:
    if not items:
        return []
    total_dur = max(0.05, end_sec - start_sec)
    weights: list[float] = []
    for gloss, token_type, _src, pose_source, _nmm in items:
        if pose_source == "fingerspell_placeholder":
            w = 1.35
        elif token_type in {"time", "topic"}:
            w = 1.05
        elif token_type in {"wh", "neg"}:
            w = 0.95
        elif len(gloss) <= 2:
            w = 0.85
        else:
            w = 1.0
        weights.append(w)

    total_weight = sum(weights)
    cursor = start_sec
    tokens: list[GlossToken] = []
    for i, ((gloss, token_type, source_word, pose_source, nmm), w) in enumerate(zip(items, weights)):
        t_start = round(cursor, 4)
        if i == len(items) - 1:
            t_end = round(end_sec, 4)
        else:
            cursor += total_dur * (w / total_weight)
            t_end = round(min(end_sec, max(t_start + 0.001, cursor)), 4)
        tokens.append(
            GlossToken(
                gloss=gloss,
                token_type=token_type,
                source_word=source_word,
                start_sec=t_start,
                end_sec=t_end,
                pose_source=pose_source,
                nmm=nmm,
            )
        )
    return tokens


def gloss_cue(
    text: str,
    start_sec: float = 0.0,
    end_sec: float = 2.0,
    lexicon: LexiconLookup | None = None,
) -> GlossResult:
    """Convert an English (or passthrough Indic) cue string into timed ISL GlossTokens + NMMs."""
    expanded = _expand_contractions(text)
    ordered, nmm_markers = _reorder_items(expanded, text)
    if not ordered:
        return GlossResult(tokens=[], nmm_markers=["neutral"])

    resolved: list[tuple[str, TokenType, str, PoseSource, NMMTag]] = []
    i = 0
    while i < len(ordered):
        item, token_type, nmm = ordered[i]
        if lexicon is not None and i + 1 < len(ordered):
            next_item, next_type, next_nmm = ordered[i + 1]
            merged_gloss: str | None = None
            for cand in (f"{item.lemma}_{next_item.lemma}", f"{next_item.lemma}_{item.lemma}"):
                if lexicon.resolve_pose_source(cand) == "lexicon":
                    merged_gloss = cand
                    break
            if merged_gloss is not None:
                merged_type: TokenType = "time" if "time" in {token_type, next_type} else "sign"
                merged_nmm: NMMTag = nmm if nmm != "neutral" else next_nmm
                merged_src = (
                    f"{next_item.source_word} {item.source_word}"
                    if merged_gloss == f"{next_item.lemma}_{item.lemma}"
                    else f"{item.source_word} {next_item.source_word}"
                )
                resolved.append((merged_gloss, merged_type, merged_src, "lexicon", merged_nmm))
                i += 2
                continue
        if lexicon is not None:
            pose_source = lexicon.resolve_pose_source(item.lemma)
        else:
            # Without a local lexicon only the actual built-in preview bank is available.
            from .lexicon import PROCEDURAL_BASELINE_BANK
            pose_source = "procedural_baseline" if item.lemma in PROCEDURAL_BASELINE_BANK else "fingerspell_placeholder"
        final_type: TokenType = token_type
        if pose_source == "fingerspell_placeholder" and token_type == "sign":
            final_type = "fingerspell"
        resolved.append((item.lemma, final_type, item.source_word, pose_source, nmm))
        i += 1

    tokens = _allocate_token_timings(resolved, start_sec=start_sec, end_sec=end_sec)
    return GlossResult(tokens=tokens, nmm_markers=nmm_markers)



def gloss_for_translation(text: str, *, available: bool, start_sec: float,
                          end_sec: float, lexicon: LexiconLookup | None) -> GlossResult:
    """Do not gloss untranslated source text as if it were English."""
    if not available:
        return GlossResult(tokens=[], nmm_markers=["neutral"])
    return gloss_cue(text, start_sec=start_sec, end_sec=end_sec, lexicon=lexicon)


def pose_preview_warnings(tokens: list[GlossToken]) -> list[str]:
    """Share honest warnings across the batch planner, translate and streaming APIs."""
    procedural = sum(t.pose_source == "procedural_baseline" for t in tokens)
    unknown = sum(t.pose_source == "fingerspell_placeholder" for t in tokens)
    warnings: list[str] = []
    if procedural:
        warnings.append(f"{procedural} token(s) use procedural_baseline preview poses, not verified native ISL signing.")
    if unknown:
        warnings.append(f"{unknown} out-of-vocabulary token(s) are text-only (fingerspell_placeholder); no verified sign is available.")
    return warnings


def gloss_text(text: str, lexicon: LexiconLookup | None = None) -> GlossResult:
    """Convenience helper glossing a single sentence into a [0, 3.0]s preview window."""
    return gloss_cue(text, start_sec=0.0, end_sec=3.0, lexicon=lexicon)

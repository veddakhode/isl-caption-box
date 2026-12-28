"""Language ID (all 22 scheduled Indian languages + English) and Indic->EN translation adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import math
import logging
import os
import re
import unicodedata
from typing import Any

from .schema import TranslationBackend

_LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class LanguageInfo:
    """Metadata for a supported Flores-200 language tag."""

    code: str
    label: str
    native_name: str
    iso639_1: str | None
    script: str
    scheduled: bool
    is_primary_tag: bool = True


SUPPORTED_LANGUAGES: dict[str, LanguageInfo] = {
    "eng_Latn": LanguageInfo("eng_Latn", "English", "English", "en", "Latin", False),
    "asm_Beng": LanguageInfo("asm_Beng", "Assamese", "অসমীয়া", "as", "Bengali", True),
    "ben_Beng": LanguageInfo("ben_Beng", "Bengali", "বাংলা", "bn", "Bengali", True),
    "brx_Deva": LanguageInfo("brx_Deva", "Bodo", "बर'", None, "Devanagari", True),
    "doi_Deva": LanguageInfo("doi_Deva", "Dogri", "डोगरी", None, "Devanagari", True),
    "guj_Gujr": LanguageInfo("guj_Gujr", "Gujarati", "ગુજરાતી", "gu", "Gujarati", True),
    "hin_Deva": LanguageInfo("hin_Deva", "Hindi", "हिन्दी", "hi", "Devanagari", True),
    "kan_Knda": LanguageInfo("kan_Knda", "Kannada", "ಕನ್ನಡ", "kn", "Kannada", True),
    "kas_Arab": LanguageInfo("kas_Arab", "Kashmiri (Perso-Arabic)", "کٲشُر", "ks", "Arabic", True),
    "kas_Deva": LanguageInfo("kas_Deva", "Kashmiri (Devanagari)", "कॉशुर", "ks", "Devanagari", True, False),
    "gom_Deva": LanguageInfo("gom_Deva", "Konkani", "कोंकणी", None, "Devanagari", True),
    "mai_Deva": LanguageInfo("mai_Deva", "Maithili", "मैथिली", None, "Devanagari", True),
    "mal_Mlym": LanguageInfo("mal_Mlym", "Malayalam", "മലയാളം", "ml", "Malayalam", True),
    "mni_Mtei": LanguageInfo("mni_Mtei", "Manipuri (Meitei Mayek)", "ꯃꯩꯇꯩꯂꯣꯟ", None, "Meetei Mayek", True),
    "mni_Beng": LanguageInfo("mni_Beng", "Manipuri (Bengali)", "মৈতৈলোন্", None, "Bengali", True, False),
    "mar_Deva": LanguageInfo("mar_Deva", "Marathi", "मराठी", "mr", "Devanagari", True),
    "npi_Deva": LanguageInfo("npi_Deva", "Nepali", "नेपाली", "ne", "Devanagari", True),
    "ory_Orya": LanguageInfo("ory_Orya", "Odia", "ଓଡ଼ିଆ", "or", "Odia", True),
    "pan_Guru": LanguageInfo("pan_Guru", "Punjabi", "ਪੰਜਾਬੀ", "pa", "Gurmukhi", True),
    "san_Deva": LanguageInfo("san_Deva", "Sanskrit", "संस्कृतम्", "sa", "Devanagari", True),
    "sat_Olck": LanguageInfo("sat_Olck", "Santali", "ᱥᱟᱱᱛᱟᱲᱤ", None, "Ol Chiki", True),
    "snd_Arab": LanguageInfo("snd_Arab", "Sindhi (Perso-Arabic)", "سنڌي", "sd", "Arabic", True),
    "snd_Deva": LanguageInfo("snd_Deva", "Sindhi (Devanagari)", "सिंधी", "sd", "Devanagari", True, False),
    "tam_Taml": LanguageInfo("tam_Taml", "Tamil", "தமிழ்", "ta", "Tamil", True),
    "tel_Telu": LanguageInfo("tel_Telu", "Telugu", "తెలుగు", "te", "Telugu", True),
    "urd_Arab": LanguageInfo("urd_Arab", "Urdu", "اردو", "ur", "Arabic", True),
}

LANGUAGE_ALIASES: dict[str, str] = {
    "en": "eng_Latn",
    "eng": "eng_Latn",
    "english": "eng_Latn",
    "as": "asm_Beng",
    "asm": "asm_Beng",
    "assamese": "asm_Beng",
    "bn": "ben_Beng",
    "ben": "ben_Beng",
    "bengali": "ben_Beng",
    "brx": "brx_Deva",
    "bodo": "brx_Deva",
    "doi": "doi_Deva",
    "dogri": "doi_Deva",
    "gu": "guj_Gujr",
    "guj": "guj_Gujr",
    "gujarati": "guj_Gujr",
    "hi": "hin_Deva",
    "hin": "hin_Deva",
    "hindi": "hin_Deva",
    "kn": "kan_Knda",
    "kan": "kan_Knda",
    "kannada": "kan_Knda",
    "ks": "kas_Arab",
    "kas": "kas_Arab",
    "kashmiri": "kas_Arab",
    "kok": "gom_Deva",
    "kok_deva": "gom_Deva",
    "gom": "gom_Deva",
    "konkani": "gom_Deva",
    "mai": "mai_Deva",
    "maithili": "mai_Deva",
    "ml": "mal_Mlym",
    "mal": "mal_Mlym",
    "malayalam": "mal_Mlym",
    "mni": "mni_Mtei",
    "manipuri": "mni_Mtei",
    "meitei": "mni_Mtei",
    "mr": "mar_Deva",
    "mar": "mar_Deva",
    "marathi": "mar_Deva",
    "ne": "npi_Deva",
    "nep": "npi_Deva",
    "npi": "npi_Deva",
    "nepali": "npi_Deva",
    "or": "ory_Orya",
    "od": "ory_Orya",
    "ory": "ory_Orya",
    "odia": "ory_Orya",
    "oriya": "ory_Orya",
    "pa": "pan_Guru",
    "pan": "pan_Guru",
    "punjabi": "pan_Guru",
    "sa": "san_Deva",
    "san": "san_Deva",
    "sanskrit": "san_Deva",
    "sat": "sat_Olck",
    "santali": "sat_Olck",
    "sd": "snd_Arab",
    "snd": "snd_Arab",
    "sindhi": "snd_Arab",
    "ta": "tam_Taml",
    "tam": "tam_Taml",
    "tamil": "tam_Taml",
    "te": "tel_Telu",
    "tel": "tel_Telu",
    "telugu": "tel_Telu",
    "ur": "urd_Arab",
    "urd": "urd_Arab",
    "urdu": "urd_Arab",
}

# Tiny curated demo-only phrase map used strictly when neural IndicTrans2 is unavailable.
# Always reported transparently as translation_backend="heuristic_fallback" with a warning.
_STRIP_PUNCT_RE = re.compile(r"[।॥,;:!?\"'“”‘’()\[\]{}؟۔]+")
_SPACE_RE = re.compile(r"\s+")

CURATED_DEMO_PHRASES: dict[str, dict[str, str]] = {
    "hin_Deva": {
        "नमस्ते": "Hello",
        "नमस्कार": "Hello",
        "धन्यवाद": "Thank you",
        "शुक्रिया": "Thank you",
        "आपका स्वागत है": "Welcome",
        "स्वागत है": "Welcome",
        "आपका नाम क्या है": "What is your name?",
        "तुम्हारा नाम क्या है": "What is your name?",
        "मेरा नाम भारत है": "My name is India",
        "आप कैसे हैं": "How are you?",
        "तुम कैसे हो": "How are you?",
        "मैं ठीक हूँ": "I am good",
        "मैं ठीक हूं": "I am good",
        "हाँ": "Yes",
        "हां": "Yes",
        "नहीं": "No",
        "कृपया मदद करें": "Please help",
        "मदद": "Help",
        "माफ़ कीजिए": "Sorry",
        "माफ कीजिए": "Sorry",
        "कल मैं स्कूल जाऊँगा": "Tomorrow I am going to school",
        "कल मैं स्कूल जाऊंगा": "Tomorrow I am going to school",
        "मैं कल स्कूल जाऊँगा": "Tomorrow I am going to school",
        "मैं कल स्कूल जाऊंगा": "Tomorrow I am going to school",
        "मैं पानी पी रहा हूँ": "I am drinking water",
        "मैं किताब पढ़ रहा हूँ": "I am reading a book",
        "आप कहाँ जा रहे हैं": "Where are you going?",
        "आप कहां जा रहे हैं": "Where are you going?",
        "क्या आप समझते हैं": "Do you understand?",
    },
    "tam_Taml": {
        "வணக்கம்": "Hello",
        "நன்றி": "Thank you",
        "நல்வரவு": "Welcome",
        "உங்கள் பெயர் என்ன": "What is your name?",
        "நீங்கள் எப்படி இருக்கிறீர்கள்": "How are you?",
        "நான் நன்றாக இருக்கிறேன்": "I am good",
        "ஆம்": "Yes",
        "இல்லை": "No",
        "தயவுசெய்து உதவுங்கள்": "Please help",
        "மன்னிக்கவும்": "Sorry",
        "நாளை நான் பள்ளிக்கு செல்கிறேன்": "Tomorrow I am going to school",
        "நீங்கள் எங்கே போகிறீர்கள்": "Where are you going?",
    },
    "ben_Beng": {
        "নমস্কার": "Hello",
        "ধন্যবাদ": "Thank you",
        "স্বাগতম": "Welcome",
        "আপনার নাম কি": "What is your name?",
        "আপনি কেমন আছেন": "How are you?",
        "আমি ভালো আছি": "I am good",
        "হ্যাঁ": "Yes",
        "না": "No",
        "দয়া করে সাহায্য করুন": "Please help",
        "দুঃখিত": "Sorry",
        "আগামীকাল আমি স্কুলে যাব": "Tomorrow I am going to school",
        "আপনি কোথায় যাচ্ছেন": "Where are you going?",
    },
    "mar_Deva": {
        "नमस्कार": "Hello",
        "धन्यवाद": "Thank you",
        "स्वागत आहे": "Welcome",
        "तुमचे नाव काय आहे": "What is your name?",
        "तुम्ही कसे आहात": "How are you?",
        "होय": "Yes",
        "नाही": "No",
    },
    "tel_Telu": {
        "నమస్కారం": "Hello",
        "ధన్యవాదాలు": "Thank you",
        "స్వాగతం": "Welcome",
        "మీ పేరు ఏమిటి": "What is your name?",
        "మీరు ఎలా ఉన్నారు": "How are you?",
        "అవును": "Yes",
        "కాదు": "No",
    },
    "urd_Arab": {
        "سلام": "Hello",
        "السلام علیکم": "Hello",
        "شکریہ": "Thank you",
        "خوش آمدید": "Welcome",
        "آپ کا نام کیا ہے": "What is your name?",
        "آپ کیسے ہیں": "How are you?",
        "ہاں": "Yes",
        "نہیں": "No",
    },
}


# Distinctive Unicode characters / lexical markers for disambiguating shared scripts.
_MARATHI_WORDS = frozenset(
    {"आहे", "आहेत", "नाही", "तुम्ही", "आम्ही", "आपण", "कसे", "कसा", "काय", "कुठे", "माझे", "तुमचे", "आणि", "मध्ये", "झाले", "करतो", "करते", "होय"}
)
_NEPALI_WORDS = frozenset(
    {"छ", "छन्", "छैन", "हो", "हुनुहुन्छ", "तपाईं", "तपाई", "म", "राम्रो", "कस्तो", "गर्छु", "गर्नुहुन्छ", "बाट", "तथा", "पनि", "अनि", "सन्चै", "नमस्ते", "जान्नँ", "भोलि"}
)
_NEPALI_EXCLUSIVE = frozenset({"छ", "छन्", "छैन", "हुनुहुन्छ", "तपाईं", "तपाई", "कस्तो", "गर्छु", "सन्चै", "राम्रो", "जान्नँ", "भोलि"})
_SANSKRIT_WORDS = frozenset(
    {"अस्ति", "सन्ति", "नमः", "भवान्", "भवति", "अहम्", "किम्", "इति", "एव", "गच्छति", "पठति", "कुत्र", "मम", "तव", "सर्वे", "शुभम्", "धन्यवादाः"}
)
_MAITHILI_WORDS = frozenset({"अछि", "छथि", "अहाँ", "केना", "नहि", "छै", "अहाँक", "हमर", "कोना"})
_KONKANI_WORDS = frozenset({"आसा", "हांव", "तूं", "बरो", "बरें", "कशें", "कितें", "देव", "मोग", "आयलां"})
_DOGRI_WORDS = frozenset({"तुस", "अऊं", "नेईं", "केह्", "शैल", "आक्खना", "तुंदे", "कुत्थै", "कित्थै"})
_BODO_WORDS = frozenset({"दं", "गैया", "आं", "नों", "खुलुमबाय", "मोजां", "जादों", "मा", "बिजाब"})
_SINDHI_DEVA_CHARS = frozenset("ॻॼॾॿ")
_SINDHI_DEVA_WORDS = frozenset({"आहिन", "मूं", "तव्हां", "तहां", "छा", "आह्यां"})
_HINDI_WORDS = frozenset(
    {"है", "हैं", "हूँ", "हूं", "था", "थी", "थे", "मैं", "हम", "आप", "तुम", "यह", "वह", "क्या", "कहाँ", "कहां", "कैसे", "कब", "क्यों", "कौन", "नहीं", "हाँ", "हां", "मेरा", "आपका", "तुम्हारा", "जा", "रहा", "रही", "रहे", "के", "की", "का", "को", "से", "में", "पर", "और", "कल", "आज", "नमस्ते", "धन्यवाद", "शुक्रिया"}
)
_ASSAMESE_CHARS = frozenset("ৰৱ")
_ASSAMESE_WORDS = frozenset({"মই", "আপুনি", "নমস্কাৰ", "কেনেকুৱা", "ভাল", "নহয়", "কৰি", "আছে", "আগন্তুক", "ধন্যবাদ"})
_MANIPURI_BENG_WORDS = frozenset({"খুরুমজরি", "নহাক", "কদাইদা", "লৈ", "ঙসি", "হয়েং", "ঐ", "ঐহাক"})
_BENGALI_WORDS = frozenset(
    {"আমি", "আপনি", "তুমি", "কেমন", "আছেন", "ভালো", "নমস্কার", "ধন্যবাদ", "হ্যাঁ", "কোথায়", "কবে", "কেন", "আগামীকাল", "আজ", "কি", "কী", "স্কুলে", "যাব", "আছি"}
)
_SINDHI_ARAB_CHARS = frozenset("ٻڀٿٽٺڄڃڇڌڊڍڦڳڱڻڪ")
_KASHMIRI_ARAB_CHARS = frozenset("ۄۆؠٲٳࢠ")
_KASHMIRI_ARAB_WORDS = frozenset({"کٲشُر", "تُہؠ", "بہٕ", "کیاہ", "چھُ", "آداب"})


@dataclass(frozen=True, slots=True)
class LanguageRoute:
    """Per-cue LID evidence; canonical MT tag is not a transliteration."""

    language: str
    detector_backend: str
    raw_label: str | None = None
    confidence: float | None = None
    status: str = "ready"
    warning: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {"language": self.language, "detector_backend": self.detector_backend,
                "raw_label": self.raw_label, "confidence": self.confidence,
                "status": self.status, "warning": self.warning}


@dataclass(slots=True)
class TranslationResult:
    """Output from language detection and optional English pivot translation."""

    source_language: str
    source_language_label: str
    translation_backend: TranslationBackend
    translations: list[str]
    warnings: list[str]
    detector_backend: str = "unicode_heuristic"
    # Distinguishes actually translated cues from source text retained for display.
    cue_translation_available: list[bool] = field(default_factory=list)
    cue_language_routes: list[LanguageRoute] = field(default_factory=list)
    cue_translation_backends: list[TranslationBackend] = field(default_factory=list)

    def can_gloss(self, index: int) -> bool:
        return self.cue_translation_available[index]


def list_languages(include_alternates: bool = True) -> list[dict[str, Any]]:
    """Return metadata dicts for all supported languages."""
    items = []
    for info in SUPPORTED_LANGUAGES.values():
        if not include_alternates and not info.is_primary_tag:
            continue
        items.append(
            {
                "code": info.code,
                "label": info.label,
                "native_name": info.native_name,
                "iso639_1": info.iso639_1,
                "script": info.script,
                "scheduled": info.scheduled,
                "is_primary_tag": info.is_primary_tag,
            }
        )
    return items


# IndicLID emits e.g. hin_Latn independently of IndicTrans2's hin_Deva.
# The mapping is only a canonical destination tag; Latin input remains unavailable
# until a validated transliterator exists. Never feed Roman text to a native model.
_ROMAN_TAGS = {f"{code.split('_')[0]}_latn": code for code, info in SUPPORTED_LANGUAGES.items()
               if info.scheduled and info.is_primary_tag}


def normalize_language_tag(tag: str | None) -> str | None:
    """Normalize a user-supplied language tag to canonical Flores-200 format, or None for auto."""
    if tag is None:
        return None
    cleaned = tag.strip()
    if not cleaned or cleaned.lower() == "auto":
        return None
    # Direct exact case-insensitive lookup against Flores-200 keys.
    for code in SUPPORTED_LANGUAGES:
        if code.lower() == cleaned.lower().replace("-", "_"):
            return code
    alias_key = cleaned.lower().replace("-", "_")
    if alias_key in LANGUAGE_ALIASES:
        return LANGUAGE_ALIASES[alias_key]
    if alias_key in _ROMAN_TAGS:
        return _ROMAN_TAGS[alias_key]
    raise ValueError(
        f"Unsupported language tag: {tag!r}. Use 'auto' or a supported Flores-200 tag "
        f"(e.g. 'eng_Latn', 'hin_Deva', 'tam_Taml', 'ben_Beng')."
    )


def _count_scripts(text: str) -> dict[str, int]:
    counts: dict[str, int] = {
        "latin": 0,
        "devanagari": 0,
        "bengali": 0,
        "tamil": 0,
        "telugu": 0,
        "gujarati": 0,
        "kannada": 0,
        "malayalam": 0,
        "gurmukhi": 0,
        "odia": 0,
        "arabic": 0,
        "ol_chiki": 0,
        "meetei": 0,
    }
    for ch in text:
        cp = ord(ch)
        if ((0x0041 <= cp <= 0x005A) or (0x0061 <= cp <= 0x007A)
                or (unicodedata.category(ch).startswith("L") and unicodedata.name(ch, "").startswith("LATIN "))):
            counts["latin"] += 1
        elif 0x0900 <= cp <= 0x097F or 0xA8E0 <= cp <= 0xA8FF:
            if ch in {"।", "॥"}:
                continue
            counts["devanagari"] += 1
        elif 0x0980 <= cp <= 0x09FF:
            counts["bengali"] += 1
        elif 0x0B80 <= cp <= 0x0BFF:
            counts["tamil"] += 1
        elif 0x0C00 <= cp <= 0x0C7F:
            counts["telugu"] += 1
        elif 0x0A80 <= cp <= 0x0AFF:
            counts["gujarati"] += 1
        elif 0x0C80 <= cp <= 0x0CFF:
            counts["kannada"] += 1
        elif 0x0D00 <= cp <= 0x0D7F:
            counts["malayalam"] += 1
        elif 0x0A00 <= cp <= 0x0A7F:
            counts["gurmukhi"] += 1
        elif 0x0B00 <= cp <= 0x0B7F:
            counts["odia"] += 1
        elif 0x1C50 <= cp <= 0x1C7F:
            counts["ol_chiki"] += 1
        elif (0xABC0 <= cp <= 0xABFF) or (0xAAE0 <= cp <= 0xAAFF):
            counts["meetei"] += 1
        elif (
            (0x0600 <= cp <= 0x06FF)
            or (0x0750 <= cp <= 0x077F)
            or (0xFB50 <= cp <= 0xFDFF)
            or (0xFE70 <= cp <= 0xFEFF)
        ):
            if ch in {"،", "؛", "؟", "۔"}:
                continue
            counts["arabic"] += 1
    return counts


def _tokenize_script_words(text: str) -> list[str]:
    stripped = _STRIP_PUNCT_RE.sub(" ", text)
    return [tok for tok in stripped.split() if tok]


def _disambiguate_devanagari(text: str) -> str:
    if any(ch in _SINDHI_DEVA_CHARS for ch in text):
        return "snd_Deva"
    words = _tokenize_script_words(text)
    scores: dict[str, int] = {
        "hin_Deva": 0,
        "mar_Deva": 0,
        "npi_Deva": 0,
        "san_Deva": 0,
        "mai_Deva": 0,
        "gom_Deva": 0,
        "doi_Deva": 0,
        "brx_Deva": 0,
        "snd_Deva": 0,
    }
    if "ळ" in text:
        scores["mar_Deva"] += 3
    if "ः" in text:
        scores["san_Deva"] += 2
    if "्" in text and text.endswith(("म्", "न्", "त्")):
        scores["san_Deva"] += 2

    for word in words:
        if word in _HINDI_WORDS:
            scores["hin_Deva"] += 2
        if word in _MARATHI_WORDS:
            scores["mar_Deva"] += 3
        if word in _NEPALI_WORDS:
            scores["npi_Deva"] += 3 if word in _NEPALI_EXCLUSIVE else 2
        if word in _SANSKRIT_WORDS:
            scores["san_Deva"] += 3
        if word in _MAITHILI_WORDS:
            scores["mai_Deva"] += 4
        if word in _KONKANI_WORDS:
            scores["gom_Deva"] += 4
        if word in _DOGRI_WORDS:
            scores["doi_Deva"] += 4
        if word in _BODO_WORDS:
            scores["brx_Deva"] += 4
        if word in _SINDHI_DEVA_WORDS:
            scores["snd_Deva"] += 4

    # Tie-breaker prefers Hindi unless another Devanagari language clearly leads.
    best_lang = max(scores.items(), key=lambda item: (item[1], item[0] == "hin_Deva"))[0]
    if scores[best_lang] == 0:
        return "und"
    return best_lang


def _disambiguate_bengali_script(text: str) -> str:
    if any(ch in _ASSAMESE_CHARS for ch in text):
        return "asm_Beng"
    words = _tokenize_script_words(text)
    asm_score = sum(3 for w in words if w in _ASSAMESE_WORDS)
    mni_score = sum(4 for w in words if w in _MANIPURI_BENG_WORDS)
    ben_score = sum(2 for w in words if w in _BENGALI_WORDS)
    if mni_score > max(asm_score, ben_score) and mni_score > 0:
        return "mni_Beng"
    if asm_score > ben_score and asm_score > 0:
        return "asm_Beng"
    return "ben_Beng"


def _disambiguate_arabic_script(text: str) -> str:
    if any(ch in _SINDHI_ARAB_CHARS for ch in text):
        return "snd_Arab"
    if any(ch in _KASHMIRI_ARAB_CHARS for ch in text):
        return "kas_Arab"
    words = _tokenize_script_words(text)
    if any(w in _KASHMIRI_ARAB_WORDS for w in words):
        return "kas_Arab"
    urdu_markers = {"میں", "آپ", "ہم", "تم", "ہے", "ہیں", "نہیں", "آج", "کل", "کیا", "کیسے", "کتنے", "بجے", "کہاں", "شکریہ", "ہاں", "سلام"}
    if any(w in urdu_markers for w in words) or _normalize_phrase(text) in CURATED_DEMO_PHRASES["urd_Arab"]:
        return "urd_Arab"
    return "und"


# Small, conservative guardrails, not a general-purpose language classifier.
# Shared English/Indic names are deliberately excluded. Require distinctive
# evidence before routing Roman Hindi; otherwise prefer explicit language choice.
_ROMAN_HINDI_STRONG = frozenset({"nahi", "nahin", "nhi", "chahiye", "chahie", "mujhe", "tumne", "jaunga", "jaaunga", "jaungi", "paani", "kitne", "kaise", "kahan", "kyun", "kya", "raha", "rahi", "sakta", "sakti", "aaj", "rasta"})
_ROMAN_HINDI_COMMON = frozenset({"kal", "main", "hai", "hain", "ghar", "tum", "aap", "baje", "pe", "aana", "jana", "liye", "do", "na", "mat", "ho", "se"})
_ROMAN_SHORT_AMBIGUOUS = frozenset({"acha", "accha", "achha", "haan", "han", "ha", "na", "nahi", "nahin", "nhi", "kal", "aaj", "hai", "ok", "namaste", "namaskar"})
_SHARED_SHORT = frozenset({"नमस्कार", "ना", "السلام عليكم"})
_EN_EVIDENCE = frozenset("i you he she it we they my our your their his her am is are was were be been being do does did not no don't cannot can't will would can could should have has had the a an and or for of to in on at by from with about what why who where when how please hello hi hey thanks thank welcome yes good morning evening night sorry help school class exam home book water friend friends today tomorrow yesterday go come going meet meeting need want bring open close door stop start ready first next now later again time bus ticket notebook notebooks test left right turn phone online offline eat drink read write name understand see look learn live work number one two three four five six seven eight nine ten welcome goodbye happy hello world sign language india".split())
# Common English spellings also used in Roman Hindi (do/main etc.) are not
# sufficient evidence of code-switching. Function/content evidence is stronger.
_EN_MIX_EVIDENCE = _EN_EVIDENCE - _ROMAN_HINDI_COMMON - frozenset({"hi", "hello", "school", "class", "exam", "ticket", "time", "meeting", "phone", "online", "please"})


@lru_cache(maxsize=2)
def _load_indiclid_model(path: str, mtime_ns: int, size: int) -> Any:
    import fasttext  # type: ignore[import-not-found]
    return fasttext.load_model(path)


def _try_indiclid(text: str) -> tuple[str, float] | None:
    """Return raw label and actual model confidence, not a guessed MT route."""
    counts = _count_scripts(text)
    path = os.environ.get("INDICLID_ROMAN_MODEL_PATH" if counts["latin"] else "INDICLID_NATIVE_MODEL_PATH")
    path = path or os.environ.get("INDICLID_MODEL_PATH")  # legacy single-file config
    if not path:
        return None
    try:
        resolved = os.path.realpath(path)
        stat = os.stat(resolved)
        model = _load_indiclid_model(resolved, stat.st_mtime_ns, stat.st_size)
        labels, probs = model.predict(text.replace("\n", " "), k=1)
        if not labels or len(probs) == 0:
            return None
        raw = str(labels[0]).replace("__label__", "").strip()
        confidence = float(probs[0])
        if not raw or not math.isfinite(confidence) or not 0 <= confidence <= 1:
            return None
        return raw, confidence
    except (ImportError, OSError, ValueError, RuntimeError, TypeError, AttributeError):
        return None


def _route_language(text: str, *, use_indiclid: bool, explicit: str | None = None,
                    explicit_raw: str | None = None) -> LanguageRoute:
    """Resolve one cue; fail closed on text whose route is not established."""
    sample = text.strip()
    counts = _count_scripts(sample)
    # _count_scripts includes many block nonletters. For routing use actual
    # script letters (including diacritics, detected by nearby letters), and
    # do not treat digit/emoji/punctuation as a language.
    letters = "".join(ch for ch in sample if unicodedata.category(ch).startswith("L"))
    counts = _count_scripts(letters)
    scripts = [key for key, count in counts.items() if count]
    detector = "explicit" if explicit else "unicode_heuristic"

    def stop(status: str, message: str, language: str = "und", raw: str | None = None,
             confidence: float | None = None, backend: str = detector) -> LanguageRoute:
        return LanguageRoute(language, backend, raw, confidence, status, message)

    if not letters:
        return stop("text_only", "No lexical text for language identification; retained as text only.", explicit or "und")
    if len(scripts) != 1 or sum(counts.values()) != len(letters):
        return stop("mixed_or_unsupported", "Mixed or unsupported script; retained as text only. Split or clarify the cue.", "mul" if len(scripts) > 1 else "und")
    script = scripts[0]
    # Shared words and Roman fragments are ambiguous without a user override.
    words = re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", sample)
    lower = set(w.casefold() for w in words)
    strong = lower & _ROMAN_HINDI_STRONG
    common = lower & _ROMAN_HINDI_COMMON
    roman_evidence = script == "latin" and (len(strong) >= 2 or bool(strong and common) or len(common) >= 3)
    mixed_roman = roman_evidence and bool(lower & _EN_MIX_EVIDENCE)

    if explicit:
        expected_script = SUPPORTED_LANGUAGES[explicit].script
        expected_key = {"Latin":"latin", "Devanagari":"devanagari", "Bengali":"bengali", "Tamil":"tamil", "Telugu":"telugu", "Gujarati":"gujarati", "Kannada":"kannada", "Malayalam":"malayalam", "Gurmukhi":"gurmukhi", "Odia":"odia", "Arabic":"arabic", "Ol Chiki":"ol_chiki", "Meetei Mayek":"meetei"}[expected_script]
        if script == "latin" and explicit != "eng_Latn":
            return stop("romanized_text_only", "Romanized Indic text needs validated transliteration before translation; retained as text only.", explicit, explicit_raw)
        if script != expected_key:
            return stop("script_mismatch", "Source language override does not match cue script; retained as text only.", explicit, explicit_raw)
        if explicit == "eng_Latn" and roman_evidence:
            return stop("mixed_or_unsupported", "Cue appears to contain Roman Indic text despite English override; retained as text only.", explicit)
        return LanguageRoute(explicit, detector, explicit_raw or explicit)

    if sample.strip(" .!?।॥؟،") in _SHARED_SHORT or (script == "latin" and len(words) == 1 and lower & _ROMAN_SHORT_AMBIGUOUS):
        return stop("ambiguous", "Short shared or Roman text has uncertain language; choose a source language or retain as text only.")
    if mixed_roman:
        return stop("mixed_or_unsupported", "Possible English/Roman Indic code-switch; retained as text only.", "mul")
    if use_indiclid:
        prediction = _try_indiclid(sample)
        if prediction is not None:
            raw, confidence = prediction
            try:
                lang = normalize_language_tag(raw)
            except ValueError:
                lang = None
            if lang is None or confidence < 0.60:
                return stop("ambiguous", "IndicLID prediction is unsupported or below the confidence threshold; retained as text only.", raw=raw, confidence=confidence, backend="indiclid")
            if roman_evidence and lang == "eng_Latn":
                return stop("romanized_text_only", "Roman Indic evidence conflicts with English LID; retained as text only.", "hin_Deva", raw, confidence, "indiclid")
            if raw.lower().replace("-", "_") in _ROMAN_TAGS or (script == "latin" and lang != "eng_Latn"):
                return stop("romanized_text_only", "IndicLID detected Roman Indic text; validated transliteration is unavailable, retained as text only.", lang, raw, confidence, "indiclid")
            # Do not accept a model label whose script conflicts with the cue.
            checked = _route_language(sample, use_indiclid=False, explicit=lang, explicit_raw=raw)
            if checked.status != "ready":
                return LanguageRoute(lang, "indiclid", raw, confidence, checked.status, checked.warning)
            return LanguageRoute(lang, "indiclid", raw, confidence)

    if roman_evidence:
        return stop("romanized_text_only", "Likely Roman Hindi; validated transliteration is not available, so retained as text only.", "hin_Deva", "hin_Latn")
    if script == "latin":
        # Preserve conventional English phrases and capitalized English/name
        # tokens; unknown lower-case fragments need an explicit source language.
        if not lower or not (lower & _EN_EVIDENCE or all(w[:1].isupper() for w in words)):
            return stop("ambiguous", "Latin script alone does not establish English; choose a source language or retain as text only.")
        return LanguageRoute("eng_Latn", "unicode_heuristic")
    direct = {"tamil":"tam_Taml", "telugu":"tel_Telu", "gujarati":"guj_Gujr", "kannada":"kan_Knda", "malayalam":"mal_Mlym", "gurmukhi":"pan_Guru", "odia":"ory_Orya", "ol_chiki":"sat_Olck", "meetei":"mni_Mtei"}
    if script == "devanagari":
        lang = _disambiguate_devanagari(sample)
    elif script == "bengali":
        lang = _disambiguate_bengali_script(sample)
    elif script == "arabic":
        lang = _disambiguate_arabic_script(sample)
    else:
        lang = direct[script]
    if lang == "und":
        phrase = _normalize_phrase(sample)
        matches = [tag for tag, table in CURATED_DEMO_PHRASES.items() if phrase in table]
        if len(matches) == 1:
            lang = matches[0]
        else:
            return stop("ambiguous", "Shared script has insufficient language evidence; choose a source language or retain as text only.")
    return LanguageRoute(lang, "unicode_heuristic")


def detect_language(text: str, use_indiclid: bool = True) -> tuple[str, str, list[str]]:
    """Compatibility wrapper; unknown/mixed routes use und/mul, never false English."""
    route = _route_language(text, use_indiclid=use_indiclid)
    return route.language, route.detector_backend, [route.warning] if route.warning else []


@dataclass(frozen=True, slots=True)
class _MTConfig:
    """Operator-selected runtime configuration, never sent to callers/logs."""
    backend: str
    model_target: str
    tokenizer_target: str
    local_only: bool


def _existing_local_directory(value: str | None) -> str | None:
    """Resolve only actual directories; a repository ID is not a local model."""
    if not value:
        return None
    try:
        resolved = os.path.realpath(value)
        return resolved if os.path.isdir(resolved) else None
    except (OSError, ValueError):
        return None


_MT_LOCAL_CONFIG_WARNING = (
    "[mt_local_config_invalid] IndicTrans2 local-only configuration requires existing model and "
    "tokenizer directories; falling back to heuristic mode."
)


def _resolve_mt_config() -> tuple[_MTConfig | None, str | None]:
    """Select the same backend for capability and inference, without loading it.

    Explicit legacy download opt-in retains its prior targets. Otherwise every
    Hugging Face loader target must be an existing local directory.
    """
    allow_download = os.environ.get("INDICTRANS2_AUTO_DOWNLOAD") == "1"
    ct2 = os.environ.get("INDICTRANS2_CT2_DIR")
    model = os.environ.get("INDICTRANS2_MODEL_DIR")
    local_ct2 = _existing_local_directory(ct2)
    if local_ct2:
        tokenizer = os.environ.get("INDICTRANS2_TOKENIZER", ct2)
        if allow_download:
            return _MTConfig("ct2", ct2, tokenizer, False), None
        local_tokenizer = _existing_local_directory(tokenizer)
        if local_tokenizer is None:
            return None, _MT_LOCAL_CONFIG_WARNING
        return _MTConfig("ct2", local_ct2, local_tokenizer, True), None
    if allow_download:
        target = model or "ai4bharat/indictrans2-indic-en-dist-200M"
        return _MTConfig("transformers", target, target, False), None
    local_model = _existing_local_directory(model)
    if local_model:
        return _MTConfig("transformers", local_model, local_model, True), None
    return None, _MT_LOCAL_CONFIG_WARNING if ct2 or model else None


def is_neural_translation_available() -> bool:
    """Probe selected configuration and optional packages, not weight integrity."""
    config, _ = _resolve_mt_config()
    if config is None:
        return False
    try:
        import IndicTransToolkit  # type: ignore[import-not-found]  # noqa: F401
        import transformers  # type: ignore[import-not-found]  # noqa: F401
        if config.backend == "ct2":
            import ctranslate2  # type: ignore[import-not-found]  # noqa: F401
        else:
            import torch  # type: ignore[import-not-found]  # noqa: F401
        return True
    except ImportError:
        return False


def _try_indictrans2(texts: list[str], source_lang: str) -> tuple[list[str] | None, str | None]:
    """Optional IndicTrans2 (CTranslate2 INT8 or Transformers) adapter.

    Returns (translations, warning_if_failed). Standard model loaders use local files
    only unless `INDICTRANS2_AUTO_DOWNLOAD=1` is explicitly enabled. Operator-
    reviewed executable model code is still required; loader flags are not a sandbox.
    """
    config, warning = _resolve_mt_config()
    if config is None:
        return None, warning
    try:
        from IndicTransToolkit import IndicProcessor  # type: ignore[import-not-found]
    except ImportError:
        return None, None

    target_lang = "eng_Latn"
    # Never pass a Hub credential to a local-only loader (including implicit
    # cached authentication); retain explicit opt-in's existing behavior.
    load_options = {"trust_remote_code": True, "token": False, "local_files_only": True} if config.local_only else {
        "trust_remote_code": True, "token": os.environ.get("HF_TOKEN") or None,
    }

    if config.backend == "ct2":
        try:
            import ctranslate2  # type: ignore[import-not-found]
            from transformers import AutoTokenizer  # type: ignore[import-not-found]

            tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_target, **load_options)
            translator = ctranslate2.Translator(config.model_target, device="cpu", compute_type="int8")
            ip = IndicProcessor(inference=True)
            batch = ip.preprocess_batch(texts, src_lang=source_lang, tgt_lang=target_lang)
            tokens = [tokenizer.convert_ids_to_tokens(tokenizer.encode(sent)) for sent in batch]
            results = translator.translate_batch(tokens, beam_size=4, max_decoding_length=256)
            decoded = [
                tokenizer.decode(tokenizer.convert_tokens_to_ids(res.hypotheses[0]), skip_special_tokens=True)
                for res in results
            ]
            return ip.postprocess_batch(decoded, lang=target_lang), None
        except Exception as exc:
            _LOGGER.debug("IndicTrans2 CTranslate2 failed: exception_type=%s", type(exc).__name__)
            return None, "[mt_ct2_failed] IndicTrans2 CTranslate2 backend failed; falling back to heuristic mode."

    try:
        import torch  # type: ignore[import-not-found]
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # type: ignore[import-not-found]

        tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_target, **load_options)
        model = AutoModelForSeq2SeqLM.from_pretrained(config.model_target, **load_options)
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model = model.to(device).eval()
        ip = IndicProcessor(inference=True)
        batch = ip.preprocess_batch(texts, src_lang=source_lang, tgt_lang=target_lang)
        inputs = tokenizer(batch, padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
        with torch.inference_mode():
            generated = model.generate(**inputs, max_length=256, num_beams=4)
        decoded = tokenizer.batch_decode(generated, skip_special_tokens=True)
        return ip.postprocess_batch(decoded, lang=target_lang), None
    except Exception as exc:
        _LOGGER.debug("IndicTrans2 Transformers failed: exception_type=%s", type(exc).__name__)
        return None, "[mt_transformers_failed] IndicTrans2 Transformers backend failed; falling back to heuristic mode."


def _normalize_phrase(text: str) -> str:
    cleaned = _STRIP_PUNCT_RE.sub(" ", text).strip()
    return _SPACE_RE.sub(" ", cleaned)


def _heuristic_translate_one(text: str, source_lang: str) -> tuple[str, bool]:
    """Translate via tiny curated demo phrase table or pass through honestly."""
    table = CURATED_DEMO_PHRASES.get(source_lang, {})
    norm = _normalize_phrase(text)
    if norm in table:
        return table[norm], True
    return text, False


def translate_texts(
    texts: list[str],
    source_lang: str | None = "auto",
    prefer_neural: bool = True,
) -> TranslationResult:
    """Route each cue independently, batch same-language cues, and preserve order."""
    explicit = normalize_language_tag(source_lang)
    routes = [_route_language(text, use_indiclid=prefer_neural, explicit=explicit,
                              explicit_raw=source_lang if explicit else None) for text in texts]
    translations = list(texts)
    available = [False] * len(texts)
    backends: list[TranslationBackend] = ["passthrough_demo"] * len(texts)
    warnings: list[str] = []
    groups: dict[str, list[int]] = {}
    for i, route in enumerate(routes):
        if route.warning:
            warnings.append(f"Cue {i + 1}: {route.warning}")
        if route.status != "ready":
            continue
        if route.language == "eng_Latn":
            available[i] = True
            backends[i] = "identity_en"
        else:
            groups.setdefault(route.language, []).append(i)
    for lang, indices in groups.items():
        group = [texts[i] for i in indices]
        info = SUPPORTED_LANGUAGES[lang]
        neural_out = None
        if prefer_neural:
            neural_out, neural_warning = _try_indictrans2(group, lang)
            if neural_warning:
                warnings.append(neural_warning)
            if neural_out is not None and len(neural_out) == len(group) and all(
                isinstance(out, str) and (out.strip() or not source.strip())
                for source, out in zip(group, neural_out)
            ):
                for i, output in zip(indices, neural_out):
                    translations[i], available[i], backends[i] = output, True, "indictrans2"
                continue
            if neural_out is not None:
                warnings.append("Neural translation returned invalid cue count or empty output; using fallback.")
        matched_count = 0
        for i in indices:
            output, matched = _heuristic_translate_one(texts[i], lang)
            translations[i], available[i], backends[i] = output, matched, "heuristic_fallback"
            matched_count += int(matched)
        unmatched = len(indices) - matched_count
        message = (f"Neural IndicTrans2 translation is unavailable for {info.label} ({lang}); "
                   f"using heuristic_fallback ({matched_count}/{len(indices)} cue(s) matched the tiny demo phrase table")
        if unmatched:
            message += f", {unmatched} retained as text only (no signing); install extras [indic] and configure a local neural MT model)."
        else:
            message += "; this is NOT neural MT)."
        warnings.append(message)
    # Aggregate metadata remains schema-compatible. An ambiguous cue must not
    # overrule a known document language, but every per-cue route is preserved.
    known = {route.language for route in routes if route.language in SUPPORTED_LANGUAGES}
    if len(known) > 1 or any(route.language == "mul" for route in routes):
        lang, label = "mul", "Multiple languages"
    elif len(known) == 1:
        lang = next(iter(known)); label = SUPPORTED_LANGUAGES[lang].label
    elif not routes and explicit:
        lang, label = explicit, SUPPORTED_LANGUAGES[explicit].label
    else:
        lang, label = "und", "Undetermined language"
    detector_set = {r.detector_backend for r in routes}
    detector = next(iter(detector_set)) if len(detector_set) == 1 else ("mixed" if detector_set else "explicit" if explicit else "unicode_heuristic")
    backend_set = set(backends)
    if len(backend_set) == 1:
        backend = next(iter(backend_set))
    elif backend_set == {"heuristic_fallback", "passthrough_demo"}:
        # Existing single-language fallback summary is retained for compatibility.
        backend = "heuristic_fallback"
    else:
        backend = "passthrough_demo"
        if backend_set:
            warnings.append("Multiple per-cue translation routes; inspect cue-level availability and backends (aggregate passthrough_demo).")
    return TranslationResult(lang, label, backend, translations, warnings, detector, available, routes, backends)

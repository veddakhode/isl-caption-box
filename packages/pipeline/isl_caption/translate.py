"""Language ID (all 22 scheduled Indian languages + English) and Indic->EN translation adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
import os
import re
from typing import Any

from .schema import TranslationBackend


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
    {"छ", "छन्", "छैन", "हो", "हुनुहुन्छ", "तपाईं", "तपाई", "म", "राम्रो", "कस्तो", "गर्छु", "गर्नुहुन्छ", "बाट", "तथा", "पनि", "अनि", "सन्चै", "नमस्ते"}
)
_NEPALI_EXCLUSIVE = frozenset({"छ", "छन्", "छैन", "हुनुहुन्छ", "तपाईं", "तपाई", "कस्तो", "गर्छु", "सन्चै", "राम्रो"})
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
        if (0x0041 <= cp <= 0x005A) or (0x0061 <= cp <= 0x007A):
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
        return "hin_Deva"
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
    return "urd_Arab"


def _try_indiclid(text: str) -> str | None:
    """Attempt language identification with optional AI4Bharat/IndicLID if locally configured."""
    model_path = os.environ.get("INDICLID_MODEL_PATH")
    if not model_path or not os.path.exists(model_path):
        return None
    try:
        import fasttext  # type: ignore[import-not-found]
    except ImportError:
        return None
    try:
        model = fasttext.load_model(model_path)
        labels, _probs = model.predict(text.replace("\n", " "), k=1)
        if not labels:
            return None
        raw = str(labels[0]).replace("__label__", "").strip()
        return normalize_language_tag(raw)
    except Exception:
        return None


def detect_language(
    text: str,
    use_indiclid: bool = True,
) -> tuple[str, str, list[str]]:
    """Detect Flores-200 language tag via optional IndicLID or Unicode script heuristics."""
    warnings: list[str] = []
    sample = text.strip()
    if not sample:
        return "eng_Latn", "unicode_heuristic", warnings

    if use_indiclid:
        lid_tag = _try_indiclid(sample)
        if lid_tag is not None:
            return lid_tag, "indiclid", warnings

    counts = _count_scripts(sample)
    dominant_script, dominant_count = max(counts.items(), key=lambda item: item[1])
    if dominant_count == 0:
        return "eng_Latn", "unicode_heuristic", warnings

    direct_map = {
        "latin": "eng_Latn",
        "tamil": "tam_Taml",
        "telugu": "tel_Telu",
        "gujarati": "guj_Gujr",
        "kannada": "kan_Knda",
        "malayalam": "mal_Mlym",
        "gurmukhi": "pan_Guru",
        "odia": "ory_Orya",
        "ol_chiki": "sat_Olck",
        "meetei": "mni_Mtei",
    }
    if dominant_script in direct_map:
        return direct_map[dominant_script], "unicode_heuristic", warnings
    if dominant_script == "devanagari":
        return _disambiguate_devanagari(sample), "unicode_heuristic", warnings
    if dominant_script == "bengali":
        return _disambiguate_bengali_script(sample), "unicode_heuristic", warnings
    if dominant_script == "arabic":
        return _disambiguate_arabic_script(sample), "unicode_heuristic", warnings
    return "eng_Latn", "unicode_heuristic", warnings


def is_neural_translation_available() -> bool:
    """Return True if optional IndicTrans2 runtime packages appear available."""
    try:
        import IndicTransToolkit  # type: ignore[import-not-found]  # noqa: F401
    except ImportError:
        return False
    ct2_dir = os.environ.get("INDICTRANS2_CT2_DIR")
    if ct2_dir and os.path.isdir(ct2_dir):
        try:
            import ctranslate2  # type: ignore[import-not-found]  # noqa: F401
            import transformers  # type: ignore[import-not-found]  # noqa: F401
            return True
        except ImportError:
            pass
    try:
        import torch  # type: ignore[import-not-found]  # noqa: F401
        import transformers  # type: ignore[import-not-found]  # noqa: F401
        return bool(os.environ.get("INDICTRANS2_MODEL_DIR") or os.environ.get("INDICTRANS2_AUTO_DOWNLOAD") == "1")
    except ImportError:
        return False


def _try_indictrans2(texts: list[str], source_lang: str) -> tuple[list[str] | None, str | None]:
    """Optional IndicTrans2 (CTranslate2 INT8 or Transformers) adapter.

    Returns (translations, warning_if_failed). Does not initiate network downloads unless
    `INDICTRANS2_AUTO_DOWNLOAD=1` is explicitly enabled in the environment.
    """
    try:
        from IndicTransToolkit import IndicProcessor  # type: ignore[import-not-found]
    except ImportError:
        return None, None

    target_lang = "eng_Latn"
    hf_token = os.environ.get("HF_TOKEN") or None
    ct2_dir = os.environ.get("INDICTRANS2_CT2_DIR")

    if ct2_dir and os.path.isdir(ct2_dir):
        try:
            import ctranslate2  # type: ignore[import-not-found]
            from transformers import AutoTokenizer  # type: ignore[import-not-found]

            model_id = os.environ.get("INDICTRANS2_TOKENIZER", ct2_dir)
            tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True, token=hf_token)
            translator = ctranslate2.Translator(ct2_dir, device="cpu", compute_type="int8")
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
            return None, f"IndicTrans2 CTranslate2 backend failed ({exc}); falling back to heuristic mode."

    local_model_dir = os.environ.get("INDICTRANS2_MODEL_DIR")
    allow_download = os.environ.get("INDICTRANS2_AUTO_DOWNLOAD") == "1"
    if not local_model_dir and not allow_download:
        return None, None

    model_name = local_model_dir or "ai4bharat/indictrans2-indic-en-dist-200M"
    try:
        import torch  # type: ignore[import-not-found]
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer  # type: ignore[import-not-found]

        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, token=hf_token)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name, trust_remote_code=True, token=hf_token)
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
        return None, f"IndicTrans2 Transformers backend failed ({exc}); falling back to heuristic mode."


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
    """Detect source language (if auto) and pivot Indic text to English."""
    warnings: list[str] = []
    explicit_lang = normalize_language_tag(source_lang)

    if explicit_lang is not None:
        resolved_lang = explicit_lang
        detector_backend = "explicit"
    else:
        combined = " ".join(t for t in texts if t.strip())
        resolved_lang, detector_backend, det_warnings = detect_language(
            combined,
            use_indiclid=prefer_neural,
        )
        warnings.extend(det_warnings)

    info = SUPPORTED_LANGUAGES[resolved_lang]

    if resolved_lang == "eng_Latn":
        return TranslationResult(
            source_language=resolved_lang,
            source_language_label=info.label,
            translation_backend="identity_en",
            translations=list(texts),
            warnings=warnings,
            detector_backend=detector_backend,
            cue_translation_available=[True] * len(texts),
        )

    if prefer_neural and texts:
        neural_out, neural_warning = _try_indictrans2(texts, resolved_lang)
        if neural_warning:
            warnings.append(neural_warning)
        if neural_out is not None and len(neural_out) == len(texts) and all(
            isinstance(out, str) and (out.strip() or not source.strip())
            for source, out in zip(texts, neural_out)
        ):
            return TranslationResult(
                source_language=resolved_lang,
                source_language_label=info.label,
                translation_backend="indictrans2",
                translations=neural_out,
                warnings=warnings,
                detector_backend=detector_backend,
                cue_translation_available=[True] * len(texts),
            )
        if neural_out is not None:
            warnings.append("Neural translation returned invalid cue count or empty output; using fallback.")

    translated: list[str] = []
    matched_count = 0
    available: list[bool] = []
    for text in texts:
        out_text, matched = _heuristic_translate_one(text, resolved_lang)
        translated.append(out_text)
        available.append(matched)
        if matched:
            matched_count += 1

    unmatched_count = len(texts) - matched_count
    warning_msg = (
        f"Neural IndicTrans2 translation is unavailable for {info.label} ({resolved_lang}); "
        f"using heuristic_fallback ({matched_count}/{len(texts)} cue(s) matched the tiny demo phrase table"
    )
    if unmatched_count > 0:
        warning_msg += f", {unmatched_count} retained as text only (no signing) — install extras [indic] and set INDICTRANS2_CT2_DIR or INDICTRANS2_AUTO_DOWNLOAD=1 for neural MT)."
    else:
        warning_msg += "; this is NOT neural MT)."
    warnings.append(warning_msg)

    return TranslationResult(
        source_language=resolved_lang,
        source_language_label=info.label,
        translation_backend="heuristic_fallback",
        translations=translated,
        warnings=warnings,
        detector_backend=detector_backend,
        cue_translation_available=available,
    )

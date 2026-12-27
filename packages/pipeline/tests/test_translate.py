"""Tests for all 22 scheduled Indian languages + English detection and fallback translation."""

from __future__ import annotations

import pytest

from isl_caption.translate import (
    SUPPORTED_LANGUAGES,
    detect_language,
    list_languages,
    normalize_language_tag,
    translate_texts,
)


def test_all_22_scheduled_languages_plus_english_present() -> None:
    primary_scheduled = [
        info for info in SUPPORTED_LANGUAGES.values() if info.scheduled and info.is_primary_tag
    ]
    assert len(primary_scheduled) == 22
    assert "eng_Latn" in SUPPORTED_LANGUAGES
    assert normalize_language_tag("kok") == "gom_Deva"
    assert normalize_language_tag("hi") == "hin_Deva"
    assert normalize_language_tag("en") == "eng_Latn"
    assert normalize_language_tag("auto") is None
    assert len(list_languages(include_alternates=True)) >= 26


@pytest.mark.parametrize(
    ("sample", "expected_lang"),
    [
        ("Hello, tomorrow I am going to school.", "eng_Latn"),
        ("नमस्ते, कल मैं स्कूल जाऊँगा।", "hin_Deva"),
        ("नमस्कार, तुम्ही कसे आहात? माझे नाव भारत आहे आणि मी शाळेत जातो.", "mar_Deva"),
        ("नमस्ते, तपाईं कस्तो हुनुहुन्छ? म राम्रो छु।", "npi_Deva"),
        ("নমস্কার, আপনি কেমন আছেন? আমি ভালো আছি।", "ben_Beng"),
        ("নমস্কাৰ, আপুনি কেনেকুৱা? মই ভাল।", "asm_Beng"),
        ("வணக்கம், நீங்கள் எப்படி இருக்கிறீர்கள்?", "tam_Taml"),
        ("నమస్కారం, మీరు ఎలా ఉన్నారు?", "tel_Telu"),
        ("નમસ્તે, તમે કેમ છો?", "guj_Gujr"),
        ("ನಮಸ್ಕಾರ, ನೀವು ಹೇಗಿದ್ದೀರಿ?", "kan_Knda"),
        ("നമസ്കാരം, സുഖമാണോ?", "mal_Mlym"),
        ("ਸਤ ਸ੍ਰੀ ਅਕਾਲ, ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ?", "pan_Guru"),
        ("ନମସ୍କାର, ଆପଣ କେମିତି ଅଛନ୍ତି?", "ory_Orya"),
        ("سلام، آپ کیسے ہیں؟", "urd_Arab"),
        ("سنڌي ٻولي ۽ اسڪول", "snd_Arab"),
        ("کٲشُر ادب چھُ شَرِیف", "kas_Arab"),
        ("ᱡᱚᱦᱟᱨ ᱥᱟᱱᱛᱟᱲᱤ", "sat_Olck"),
        ("ꯈꯨꯔꯨꯝꯖꯔꯤ ꯃꯩꯇꯩꯂꯣꯟ", "mni_Mtei"),
    ],
)
def test_unicode_heuristic_detects_indic_languages(sample: str, expected_lang: str) -> None:
    lang, backend, _warnings = detect_language(sample, use_indiclid=False)
    assert lang == expected_lang
    assert backend == "unicode_heuristic"


def test_translate_english_identity_without_fallback_warning() -> None:
    res = translate_texts(["Hello friend"], source_lang="auto", prefer_neural=False)
    assert res.source_language == "eng_Latn"
    assert res.translation_backend == "identity_en"
    assert res.translations == ["Hello friend"]
    assert res.warnings == []


def test_translate_hindi_fallback_honest_warning_and_demo_phrase() -> None:
    res = translate_texts(
        ["नमस्ते।", "यह एक अनजान वाक्य है।"],
        source_lang="hin_Deva",
        prefer_neural=False,
    )
    assert res.source_language == "hin_Deva"
    assert res.translation_backend == "heuristic_fallback"
    assert res.translations[0] == "Hello"
    assert res.translations[1] == "यह एक अनजान वाक्य है।"
    assert any("heuristic_fallback" in w for w in res.warnings)
    assert any("1/2" in w for w in res.warnings)


def test_invalid_language_tag_raises() -> None:
    with pytest.raises(ValueError, match="Unsupported language tag"):
        normalize_language_tag("xx_Yyyy")

"""Offline per-language benchmark for LID, fallback translation, and ISL glossing.

Tests all 22 scheduled Indian languages plus English (23 languages total) using
`translate_texts(..., prefer_neural=False)` and `gloss_cue(..., lexicon=Lexicon())`.
Reports strictly measured results with zero fabricated accuracy numbers.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
PIPELINE_DIR = REPO_ROOT / "packages" / "pipeline"
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from isl_caption.gloss import gloss_cue  # noqa: E402
from isl_caption.lexicon import Lexicon  # noqa: E402
from isl_caption.translate import SUPPORTED_LANGUAGES, translate_texts  # noqa: E402

# Curated realistic short everyday/greeting phrase per language (22 scheduled + English = 23).
TEST_PHRASES: list[tuple[str, str]] = [
    ("eng_Latn", "Hello, how are you?"),
    ("hin_Deva", "नमस्ते, आप कैसे हैं?"),
    ("ben_Beng", "নমস্কার, আপনি কেমন আছেন?"),
    ("tam_Taml", "வணக்கம், நீங்கள் எப்படி இருக்கிறீர்கள்?"),
    ("tel_Telu", "నమస్కారం, మీరు ఎలా ఉన్నారు?"),
    ("mar_Deva", "नमस्कार, तुम्ही कसे आहात?"),
    ("guj_Gujr", "નમસ્તે, તમે કેમ છો?"),
    ("kan_Knda", "ನಮಸ್ಕಾರ, ನೀವು ಹೇಗಿದ್ದೀರಿ?"),
    ("mal_Mlym", "നമസ്കാരം, സുഖമാണോ?"),
    ("pan_Guru", "ਸਤ ਸ੍ਰੀ ਅਕਾਲ, ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ?"),
    ("ory_Orya", "ନମସ୍କାର, ଆପଣ କେମିତି ଅଛନ୍ତି?"),
    ("asm_Beng", "নমস্কাৰ, আপুনি কেনেকুৱা আছে?"),
    ("urd_Arab", "السلام علیکم، آپ کیسے ہیں؟"),
    ("san_Deva", "नमः, भवान् कथम् अस्ति?"),
    ("mai_Deva", "प्रणाम, अहाँ केना छी?"),
    ("gom_Deva", "नमस्कार, तूं कसो आसा?"),
    ("doi_Deva", "नमस्ते, तुस केह् हाल है?"),
    ("brx_Deva", "खुलुमबाय, नों माबोरै दं?"),
    ("npi_Deva", "नमस्ते, तपाईं कस्तो हुनुहुन्छ?"),
    ("kas_Arab", "آداب، تُہؠ کِتھ کَن چھُ؟"),
    ("mni_Mtei", "ꯈꯨꯔꯨꯝꯖꯔꯤ, ꯅꯍꯥꯛ ꯀꯝꯗꯧꯔꯤ?"),
    ("sat_Olck", "ᱡᱚᱦᱟᱨ, ᱪᱮᱫ ᱞᱮᱠᱟ ᱢᱮᱱᱟᱢᱟ?"),
    ("snd_Arab", "سلام، توهان ڪيئن آهيو؟"),
]

HONEST_NOTE = (
    "This benchmark runs strictly offline (prefer_neural=False) using Unicode script "
    "heuristics for LID and the built-in heuristic_fallback phrase table. "
    "Full-sentence translation accuracy requires IndicTrans2 neural MT + native "
    "Deaf-signer evaluation."
)


def run_benchmark() -> dict[str, Any]:
    lexicon = Lexicon()
    results: list[dict[str, Any]] = []
    lid_matches = 0
    total_tokens = 0
    total_lexicon_hits = 0
    total_baseline_hits = 0
    total_fingerspell_hits = 0

    for expected_lang, phrase in TEST_PHRASES:
        t0 = time.perf_counter()
        tr = translate_texts([phrase], source_lang="auto", prefer_neural=False)
        translated_text = tr.translations[0] if tr.translations else ""
        gl = gloss_cue(translated_text, start_sec=0.0, end_sec=2.5, lexicon=lexicon)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        detected_lang = tr.source_language
        lid_match = detected_lang == expected_lang
        if lid_match:
            lid_matches += 1

        token_count = len(gl.tokens)
        lexicon_hits = sum(1 for tok in gl.tokens if tok.pose_source == "lexicon")
        baseline_hits = sum(1 for tok in gl.tokens if tok.pose_source == "procedural_baseline")
        fingerspell_hits = sum(1 for tok in gl.tokens if tok.pose_source == "fingerspell_placeholder")
        lexicon_hit_pct = round((lexicon_hits / token_count) * 100.0, 1) if token_count else 0.0

        total_tokens += token_count
        total_lexicon_hits += lexicon_hits
        total_baseline_hits += baseline_hits
        total_fingerspell_hits += fingerspell_hits

        results.append(
            {
                "expected_lang": expected_lang,
                "label": SUPPORTED_LANGUAGES[expected_lang].label,
                "phrase": phrase,
                "detected_lang": detected_lang,
                "lid_match": lid_match,
                "detector_backend": tr.detector_backend,
                "translation_backend": tr.translation_backend,
                "translated_text": translated_text,
                "token_count": token_count,
                "lexicon_hits": lexicon_hits,
                "baseline_hits": baseline_hits,
                "fingerspell_hits": fingerspell_hits,
                "lexicon_hit_pct": lexicon_hit_pct,
                "nmm_markers": list(gl.nmm_markers),
                "latency_ms": latency_ms,
            }
        )

    total_langs = len(TEST_PHRASES)
    lid_accuracy_pct = round((lid_matches / total_langs) * 100.0, 1) if total_langs else 0.0
    overall_lex_pct = round((total_lexicon_hits / total_tokens) * 100.0, 1) if total_tokens else 0.0

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": "offline_heuristic",
        "prefer_neural": False,
        "lexicon_entries_loaded": len(lexicon.local_entries),
        "baseline_entries_available": len(lexicon.baseline_entries),
        "summary": {
            "total_languages": total_langs,
            "lid_correct": lid_matches,
            "lid_accuracy_pct": lid_accuracy_pct,
            "total_tokens": total_tokens,
            "total_lexicon_hits": total_lexicon_hits,
            "total_baseline_hits": total_baseline_hits,
            "total_fingerspell_hits": total_fingerspell_hits,
            "overall_lexicon_hit_pct": overall_lex_pct,
        },
        "note": HONEST_NOTE,
        "results": results,
    }


def print_summary(report: dict[str, Any]) -> None:
    s = report["summary"]
    print(
        f"LID Accuracy: {s['lid_correct']}/{s['total_languages']} "
        f"({s['lid_accuracy_pct']:.1f}%) | "
        f"Local Lexicon Hits: {s['total_lexicon_hits']}/{s['total_tokens']} "
        f"({s['overall_lexicon_hit_pct']:.1f}%) | "
        f"Baseline: {s['total_baseline_hits']} | "
        f"Fingerspell: {s['total_fingerspell_hits']}"
    )
    print()
    header = (
        f"{'Expected':<10} {'Detected':<10} {'LID':<5} {'Backend':<19} "
        f"{'Tok':>3} {'Lex':>3} {'Base':>4} {'FS':>3} {'Lex%':>6} {'ms':>7}  {'NMM'}"
    )
    print(header)
    print("-" * len(header))
    for r in report["results"]:
        lid_flag = "OK" if r["lid_match"] else "MISS"
        nmm_str = ",".join(r["nmm_markers"])
        print(
            f"{r['expected_lang']:<10} {r['detected_lang']:<10} {lid_flag:<5} "
            f"{r['translation_backend']:<19} {r['token_count']:>3} {r['lexicon_hits']:>3} "
            f"{r['baseline_hits']:>4} {r['fingerspell_hits']:>3} "
            f"{r['lexicon_hit_pct']:>5.1f}% {r['latency_ms']:>7.3f}  {nmm_str}"
        )
    print()
    print(f"NOTE: {report['note']}")


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    report = run_benchmark()
    out_path = REPO_ROOT / "data" / "benchmark_report.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print_summary(report)
    print(f"\nSaved report to: {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

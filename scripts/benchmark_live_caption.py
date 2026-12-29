#!/usr/bin/env python3
"""Local SignSaath caption benchmark: distinct speech, text and transport evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
import unicodedata
import wave

# Original, intentionally short educational speech. No human recordings, names,
# copyrighted lesson extracts, or external speech provider are used.
REFERENCES = (
    "A triangle has three sides.",
    "Water changes into steam when heated.",
    "The earth moves around the sun.",
    "Practice helps us remember new ideas.",
    "Can you explain your answer again?",
)
SAMPLE_RATE = 16000
VOICE = "slt"


def words(text: str) -> list[str]:
    # English fixture normalization: ignore punctuation/case, preserve Unicode
    # letters, marks and numbers. Do not normalize synonyms or spellings.
    return "".join(c if unicodedata.category(c)[0] in "LMN" else " "
                   for c in unicodedata.normalize("NFKC", text).casefold()).split()


def edits(reference: str, hypothesis: str) -> tuple[int, int]:
    a, b = words(reference), words(hypothesis)
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        next_row = [i]
        for j, y in enumerate(b, 1):
            next_row.append(min(next_row[-1] + 1, row[j] + 1, row[j - 1] + (x != y)))
        row = next_row
    return row[-1], len(a)


def timing(samples: list[float]) -> dict:
    def percentile(p: float) -> float | None:
        if not samples:
            return None
        sorted_samples = sorted(samples)
        return round(sorted_samples[max(0, math.ceil(p * len(samples)) - 1)], 3)
    return {"sample_count": len(samples), "p50_ms": percentile(.5),
            "p95_ms": percentile(.95)}


def speech_pcm(reference: str) -> bytes:
    # The reference values are fixed above; no user-supplied filter expression.
    if reference not in REFERENCES:
        raise ValueError("Use an original benchmark reference.")
    result = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i",
         f"flite=voice={VOICE}:text='{reference}'", "-ac", "1", "-ar", str(SAMPLE_RATE),
         "-f", "s16le", "pipe:1"], check=True, stdout=subprocess.PIPE,
        stderr=subprocess.PIPE, timeout=20,
    )
    if not result.stdout or len(result.stdout) % 2:
        raise ValueError("Local speech generator produced invalid PCM.")
    return result.stdout


def fixture(out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    records = []
    for i, reference in enumerate(REFERENCES, 1):
        pcm = speech_pcm(reference)
        filename = f"speech-{i:02d}.wav"
        with wave.open(str(out / filename), "wb") as wav:
            wav.setnchannels(1)
            wav.setsampwidth(2)
            wav.setframerate(SAMPLE_RATE)
            wav.writeframes(pcm)
        records.append({"file": filename, "reference": reference,
                        "duration_sec": len(pcm) / (2 * SAMPLE_RATE),
                        "pcm_sha256": hashlib.sha256(pcm).hexdigest()})
    manifest = {"fixture": "original synthetic English speech, FFmpeg flite slt",
                "sample_rate_hz": SAMPLE_RATE, "channels": 1, "clips": records,
                "human_recordings": False, "representative_accuracy_claim": False}
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def local_asr(model_dir: Path, *, device: str, compute_type: str) -> tuple[dict, int]:
    from isl_caption.asr_streaming import FasterWhisperStreamAdapter

    base = {"mode": "local_asr", "fixture": "original synthetic English speech",
            "model_download_allowed": False, "native_isl_accuracy": None,
            "live_browser_end_to_end_latency": None, "wer": None}
    # Explicit nonempty configured path prevents the adapter's optional public
    # download path regardless of ambient opt-in. No implicit cache lookup.
    if not model_dir.is_dir():
        return {**base, "status": "blocked", "reason": "Explicit local model directory missing."}, 2
    adapter = FasterWhisperStreamAdapter(model_dir=str(model_dir.resolve()),
                                         device=device, compute_type=compute_type)
    if not adapter.is_available:
        return {**base, "status": "blocked", "reason": "Trusted local model assets or Faster-Whisper dependency unavailable."}, 2
    try:
        clips = [(ref, speech_pcm(ref)) for ref in REFERENCES]
        t0 = time.perf_counter()
        adapter.transcribe_pcm(clips[0][1], sample_rate=SAMPLE_RATE, language="en")
        cold_ms = (time.perf_counter() - t0) * 1000
        rows, wall = [], []
        for reference, pcm in clips:
            start = time.perf_counter()
            chunk = adapter.transcribe_pcm(pcm, sample_rate=SAMPLE_RATE, language="en")
            elapsed = (time.perf_counter() - start) * 1000
            wall.append(elapsed)
            e, n = edits(reference, chunk.text)
            rows.append({"reference": reference, "hypothesis": chunk.text, "edit_count": e,
                         "reference_word_count": n, "audio_sec": len(pcm) / (2 * SAMPLE_RATE),
                         "adapter_ms": chunk.latency_ms, "wall_ms": round(elapsed, 3)})
    except (ImportError, RuntimeError, ValueError, OSError, subprocess.SubprocessError):
        return {**base, "status": "blocked", "reason": "Local model load, transcription or fixture generation failed; no metrics asserted."}, 2
    num = sum(x["edit_count"] for x in rows)
    den = sum(x["reference_word_count"] for x in rows)
    return {**base, "status": "measured_synthetic_only", "wer": num / den,
            "reference_word_count": den, "edit_count": num,
            "cold_first_decode_wall_ms": round(cold_ms, 3), "warm_wall": timing(wall),
            "warm_realtime_factor": sum(wall) / (1000 * sum(x["audio_sec"] for x in rows)),
            "rows": rows}, 0


def transport(port: int, repeats: int) -> tuple[dict, int]:
    import httpx
    from websockets.sync.client import connect

    base_url = f"http://127.0.0.1:{port}"
    ws_url = f"ws://127.0.0.1:{port}/api/ws/stream"
    results: dict = {"mode": "actual_loopback_text_transport", "speech_recognition": False,
                     "wer": None, "browser_end_to_end_latency": None,
                     "timing_scope": "send of finalized reference text to response containing emitted clauses; not paced audio or display delay"}
    with httpx.Client(base_url=base_url, timeout=5, trust_env=False) as http:
        caps = http.get("/api/streaming/capabilities")
        caps.raise_for_status()
        results["optional_asr_configuration_available"] = caps.json()["asr_available"]
        for kind in ("http", "ws"):
            session = http.post("/api/stream-session")
            session.raise_for_status()
            token = session.json()["session_id"]
            payload_base = {"session_id": token, "source_lang": "en", "prefer_neural": False,
                            "chunk_kind": "final"}
            times, processing, exact, invalid, recovered = [], [], 0, False, False
            # Avoid proxying the loopback WebSocket even if ambient proxy settings exist.
            # websockets 12–14 clients don't accept a proxy keyword; recent clients do.
            import inspect
            options = {"open_timeout": 5, "close_timeout": 2}
            if "proxy" in inspect.signature(connect).parameters:
                options["proxy"] = None
            def execute(request):
                if kind == "http":
                    response = http.post("/api/stream-chunk", json=request)
                    return response.status_code, response.json()
                ws.send(json.dumps(request))
                response = json.loads(ws.recv(timeout=5))
                return (400 if "error" in response else 200), response
            # One dedicated WS per trial; only actual HTTP mode uses the dummy context.
            from contextlib import nullcontext
            with (connect(ws_url, **options) if kind == "ws" else nullcontext()) as ws:
                # Unknown audio fields must not masquerade as successful empty captions.
                code, rejected = execute({"session_id": token, "audio": "AAA="})
                invalid = code == (422 if kind == "http" else 400)
                invalid = invalid and "AAA=" not in json.dumps(rejected)
                for i, reference in enumerate(REFERENCES * repeats):
                    request = {**payload_base, "text": reference, "chunk_id": f"bench-{i}",
                               "timestamp_sec": i * 5, "flush": False}
                    begin = time.perf_counter()
                    code, response = execute(request)
                    times.append((time.perf_counter() - begin) * 1000)
                    if code == 200 and "processing_ms" in response:
                        processing.append(float(response["processing_ms"]))
                    is_exact = (code == 200 and " ".join(x["source_text"] for x in response["emitted"]) == reference)
                    exact += is_exact
                    if i == 0:
                        recovered = is_exact
            results[kind] = {"roundtrip": timing(times), "server_processing": timing(processing),
                             "exact_reference_responses": exact, "total": len(times),
                             "unknown_audio_rejected_without_echo": invalid,
                             "recovered_after_rejection": recovered}
    ok = all(results[k]["exact_reference_responses"] == results[k]["total"] and
             results[k]["unknown_audio_rejected_without_echo"] and
             results[k]["recovered_after_rejection"] for k in ("http", "ws"))
    results["status"] = "passed" if ok else "failed"
    return results, 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    f = sub.add_parser("fixture")
    f.add_argument("--output-dir", type=Path, required=True)
    asr = sub.add_parser("local-asr")
    asr.add_argument("--model-dir", type=Path, required=True)
    asr.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    asr.add_argument("--compute-type", default="int8", choices=("int8", "float32", "float16", "int8_float16"))
    tx = sub.add_parser("transport")
    tx.add_argument("--port", type=int, default=8000)
    tx.add_argument("--repeats", type=int, default=6)
    args = parser.parse_args()
    if args.mode == "fixture":
        result, code = fixture(args.output_dir), 0
    elif args.mode == "local-asr":
        result, code = local_asr(args.model_dir, device=args.device, compute_type=args.compute_type)
    else:
        if not 1 <= args.port <= 65535 or not 1 <= args.repeats <= 20:
            parser.error("Port must be 1–65535 and repeats 1–20.")
        result, code = transport(args.port, args.repeats)
    print(json.dumps(result, indent=2, allow_nan=False))
    return code


if __name__ == "__main__":
    sys.exit(main())

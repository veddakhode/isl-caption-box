# Local live caption evidence: separate transport and speech metrics

The existing `/api/stream-chunk` and `/api/ws/stream` endpoints accept **text** chunks, not PCM/audio. Browser speech recognition and the optional local ASR adapter are separate. A server capability flag signifies configuration, not verified speech accuracy. This milestone measures distinct boundaries instead of implying text transport speed is microphone-to-caption delay.

The text endpoints reject unknown fields (HTTP 422 / WS `invalid_request`), including accidental audio submissions or misspellings. No audio content is consumed, and validation errors do not echo payloads. Existing documented final, rolling, empty tick, flush and reset operations remain supported.

## 1. Text transport (actual local API, no model required)

From the repository root in the project Python environment with the API and dev dependencies installed, start the actual service:

```sh
PYTHONPATH=packages/pipeline python -m uvicorn isl_caption.api:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```sh
PYTHONPATH=packages/pipeline python scripts/benchmark_live_caption.py transport --port 8000 --repeats 6
```

On PowerShell set `$env:PYTHONPATH='packages/pipeline'` before the corresponding Python commands. The benchmark sends five fixed, short, finalized English reference sentences six times over each **actual loopback HTTP and WS connection**, checks exact returned source text and recovery after a sanitized invalid audio field, and measures nearest-rank p50/p95 round-trip and WS processing milliseconds. It bypasses ambient proxies, addresses only `127.0.0.1`, and does not send audio. It does not include speech recognition, capture pacing, browser rendering or signer motion. `wer: null` is intentional. First-request and steady-state effects can coexist in the reported small sample; results vary with local hardware and load. Any wrong text or silent acceptance of audio is a failing run (exit 1).

## 2. Original synthetic speech fixture

FFmpeg with the `flite` filter can generate fixed original English utterances, without network access or human audio:

```sh
PYTHONPATH=packages/pipeline python scripts/benchmark_live_caption.py fixture --output-dir ./caption-benchmark-fixture
```

The five mono, 16 kHz PCM WAVs and JSON manifest include exact reference text, durations and PCM SHA-256. This narrow computer-speech fixture is an engineering smoke benchmark, not representative of human, Indian-accented, multilingual or code-mixed learners.

## 3. Actual optional local ASR (only after model provisioning)

With an intentionally installed compatible Faster-Whisper package and **reviewed, explicit local CTranslate2 model directory** (see [Level 4 streaming setup](LEVEL4_STREAMING.md)):

```sh
PYTHONPATH=packages/pipeline python scripts/benchmark_live_caption.py local-asr --model-dir /path/to/reviewed-model --device cpu --compute-type int8
```

The explicit directory must exist and pass adapter checks; no model is implicitly discovered or downloaded, even with the service's ambient public-download opt-in. Missing dependencies, invalid assets or load errors block the run with exit 2 and `wer: null`. Do not point it at untrusted binaries or enable auto-download to silence this benchmark. The fixture uses the same generated PCM and English references. Cold first decode wall time includes model setup. Then each of the five utterances is decoded warm, computing corpus WER = total Levenshtein word edits / total reference words (punctuation/case ignored), warm wall p50/p95, adapter latency and real-time factor. WER may exceed one. No browser, network, rendering, natural ISL quality or representative speech accuracy claim follows from these metrics.

Before publishing performance or accessibility claims, use a separately authorized and representative set of human recordings (with speaker-aware consent, accents, languages, background noise, exact independent transcripts and held-out evaluation). Benchmark true capture-to-visible-caption latency on the actual supported browser or production PCM pipeline after the latter exists; do not extrapolate from this synthetic text test.

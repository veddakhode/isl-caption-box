# Level-4 Real-Time Streaming Overlay & API Contract

Level 4 upgrades `isl-caption-box` from offline/chunked caption planning to a live **microphone/broadcast audio → SOV-buffered ISL gloss/NMM → transparent overlay stream** pipeline using strictly permissive (**MIT / Apache-2.0 / CC0 1.0 / CC BY 4.0**) components. See [UPGRADE_ROADMAP.md](UPGRADE_ROADMAP.md) and [LICENSES_AND_DATA.md](LICENSES_AND_DATA.md).

## 1. Architecture

```text
Live Mic / Broadcast Audio (16 kHz PCM ring buffer + VAD chunking)
  └─▶ Streaming ASR (optional MIT installs)
        ├─ ai4bharat/indic-conformer-600m-multilingual (future reviewed integration; unavailable now)
        └─ faster-whisper (English / code-mixed fallback, CTranslate2 INT8/FP16, 1-4 GB VRAM)
  └─▶ packages/pipeline (FastAPI streaming layer)
        ├─ SOV Clause Lookahead Buffer (StreamingClauseBuffer: 1.0-2.2 s window + overlap dedup)
        ├─ IndicLID (MIT) + IndicTrans2 INT8 pivot MT (MIT)
        ├─ ISL SOV + NMM reorderer ([TIME]+[TOPIC]+S+O+V+[NEG/WH])
        ├─ L2 .pose lexicon / L3 neural pose synthesis (overlap-add crossfade)
        └─ HTTP + WebSocket API:
              ├─ POST /api/stream-chunk          (implemented today in api.py)
              ├─ GET  /api/streaming/capabilities (Level-4 capability probe contract)
              └─ WS   /api/ws/stream              (Level-4 bidirectional clause stream contract)
  └─▶ apps/web (?export=1 transparent stage, WebGPU + WebGL2 fallback, @pixiv/three-vrm)
        ├─ OBS Browser Source (direct alpha capture, no chroma key)
        └─ scripts/stream_overlay.mjs (persistent Playwright omitBackground:true)
              └─ in-memory PNG pipe (image2pipe -> pipe:0, zero temp PNG files)
                    ├─ libvpx-vp9 -pix_fmt yuva420p -auto-alt-ref 0 (.webm / Matroska SRT)
                    └─ hevc_videotoolbox -alpha_quality 0.85 -tag:v hvc1 (macOS .mov / RTMP)
```

> **Why SOV clause buffering is required:** Indic languages and ISL place verbs, negation, and WH-words clause-finally (`[TIME] + [TOPIC] + S + O + V + [NEG / WH]`). Streaming word-by-word breaks ISL syntax and NMM scope, so `StreamingClauseBuffer` holds partial tokens until a sentence boundary (`.`, `!`, `?`, `।`, `॥`, `؟`, `۔`), `max_words`, `max_buffer_sec`, or manual `flush`.

## 2. End-to-End Latency Budget (P50 / P95)

| Stage | P50 | P95 | Notes |
| :--- | ---: | ---: | :--- |
| Audio capture + VAD chunking | `150 ms` | `250 ms` | 16 kHz PCM ring buffer |
| Streaming ASR (`IndicConformer` / `Faster-Whisper`) | `200 ms` | `450 ms` | GPU FP16/ONNX |
| SOV clause lookahead buffer | `1,000 ms` | `2,000 ms` | Tunable: lower delay = more clause fragmentation |
| IndicLID + IndicTrans2 INT8 pivot MT | `80 ms` | `220 ms` | Batched per clause on GPU/fast CPU |
| Gloss/NMM + L3 neural pose synthesis | `100 ms` | `280 ms` | Chunked overlap-add crossfade |
| WebGPU VRM render + FFmpeg mux | `50 ms` | `120 ms` | 30/60 fps frame pacing |
| **Total Glass-to-Glass Budget** | **`~1.58 s`** | **`~3.32 s`** | Comparable to professional live broadcast captioning |

**Target acceptance gates:** single `12–16 GB` VRAM workstation GPU (`16–32 GB` RAM), `RTF < 0.30` per stream, `0` dropped frames over a 30-min soak at `30 fps` (`< 0.5%` at `60 fps`), and `< 40 ms` audio-to-sign sync drift.

## 3. Streaming API JSON Contract (local prototype)

The HTTP/WS transports share private, server-issued session capabilities. This is local-prototype isolation, not account-level authentication. Keep the service loopback-only; do not expose it publicly or treat an issued token as account authentication.

### Create a private session

Call `POST /api/stream-session` (empty body). The server returns HTTP 201 and:

```json
{"session_id": "<opaque server-issued token>", "idle_timeout_sec": 900}
```

The token is a secret capability. Keep it in memory and send it only in JSON request bodies, never query strings, logs, or shared links. An arbitrary client-chosen string cannot create or access a session. Browser-origin binding applies when a session is created with an origin header. Idle sessions expire after 15 minutes; capacity is 256 sessions (least recently used idle sessions can be removed). Explicitly retry or reset if a capability expires; no silent replay. The browser uses the same capability for WS and HTTP fallback.

### `GET /api/streaming/capabilities`

Returns current optional ASR/backend availability plus `default_max_buffer_sec`, `default_max_words`, and `l4_budget_p95_ms`. Availability probes and configured budget targets are not measured transcription or glass-to-glass performance. The `faster_whisper.model_dir` and `indic_conformer.model_dir` compatibility keys are always `null` to avoid leaking operator filesystem paths, private repository identifiers or malformed setting values. Use `model_configured` (existing local directory) and `available` instead: Faster-Whisper availability is a complete local-assets/metadata probe or an explicit supported public-download opt-in without a configured directory, not verified load or model quality. A malformed or incomplete configured directory remains configured but unavailable; IndicConformer remains unavailable even with a directory and installed dependencies until a reviewed local architecture exists. The compatibility paths remain redacted.

### `POST /api/stream-chunk` or `WS /api/ws/stream`

Use the same JSON payload on either transport:

```json
{
  "session_id": "<opaque server-issued token>",
  "text": "Hello!",
  "timestamp_sec": 1.25,
  "chunk_kind": "rolling",
  "flush": false,
  "reset": false,
  "source_lang": "auto",
  "wpm": 130,
  "max_buffer_sec": 2.0,
  "max_words": 16,
  "prefer_neural": true,
  "allow_non_commercial": null
}
```

A WS client may omit `session_id` on its first valid message, creating a fresh unique session; the reply contains that capability. Every later message on that socket is bound to that capability. A new socket can reconnect with a valid token. Never send a token through a URL. The WS reply is a plain `StreamUpdate` JSON object plus `processing_ms` (measured after receipt, not end-to-end) and `asr_available`. On invalid input, a structured response contains `error` and `error_code`. HTTP returns 404 for expired/unknown tokens, 409 for concurrent mutation of the same session, 429 for capacity, and 413/422 for size or field limits. WebSocket closes on oversized messages, forbidden browser origin/host, or 120 seconds of idle; reconnect using the same unexpired token.

One accepted request per session is processed at a time; send chunks in order. A response lost on disconnect may already have changed server state, so do not automatically replay it. Explicit `flush: true` emits pending text, and `reset: true` clears pending text/timing/overlap history. These are booleans, not message type strings. `chunk_kind` defaults to `rolling` for compatibility, with suffix overlap deduplication and punctuation updates on pending text. Use `chunk_kind: "final"` for independently finalized ASR chunks (including genuine identical utterances); these append normally and still use clause boundaries and time/word limits. Rolling overlap cannot infer arbitrary transcription corrections or distinguish identical new utterances without this metadata. An optional `chunk_id` (nonempty, at most 128 characters) on a final chunk protects against duplicate mutation for the most recent 256 IDs within a session, including reconnects. Reusing an ID with different text is rejected; a retry reports current pending text and does not replay already emitted clauses. Do not combine an ID with flush/reset. Reset clears retained IDs; this is not a guaranteed-delivery protocol.

An empty rolling request without flush/reset is a clock tick: send it when the pending buffer reaches its time limit during silence, then consume the normal response in order. Clients must schedule the tick; the server does not send spontaneous replies or guarantee unattended silence flushing. Omitted timestamps advance by monotonic elapsed time from the last clock reading, while explicit timestamps are clamped to nondecreasing stream time. The browser Web Speech API hook now sends independently identified final results and schedules a single empty rolling tick from the latest acknowledged pending-buffer age. It waits for each WS acknowledgment before submitting the next caption, with HTTP fallback and at most one retry of a confirmed busy request or uncertain finalized request using the same payload. Uncertain rolling chunks or flush/reset operations are not automatically replayed. A recovered final retry may still miss an earlier emitted cue because the server does not replay emissions. Reset/disconnect invalidate old operations and cancel silence timers. Browser microphone final handling uses synthetic speech fixtures in tests; recognition accuracy depends on the browser. No server-driven signing queue or true microphone PCM ingestion is established by this transport.

Latency tracker `within_l4_budget` is unknown (`null`) without a paired sample covering every stage. `complete_sample_count` and `complete_p95_ms` distinguish measured complete samples from estimates or partial stage timings. This is a measurement contract, not evidence that the full signing pipeline meets the target.

For client regression testing from `apps/web` after installing dependencies and Playwright Chromium, run `node tests/test_live_stream_client.mjs` (optional `CHROMIUM_PATH` for an installed browser). This uses local Vite + Chromium with synthetic speech/transport responses; real backend endpoints are verified separately.

### `POST /api/stream-plan` (captured-pose preview only)

Each normal streaming response includes an additive integer `stream_generation` (initially 0; reset increments it). A queue client can request exactly one previously emitted cue, **not** submit its own gloss, language, pose data or license options:

```json
{"session_id":"<opaque server-issued token>","stream_generation":0,"cue_index":1,"fps":30}
```

The response includes the same generation, cue index/ID, source and English caption, warnings and either `render_status: "captured_preview"` with a one-cue `plan` or `render_status: "text_only"` with `plan: null`. The latter is expected when even one token lacks its originally selected, currently permitted captured pose. The plan rebases exact emitted token timing to clip zero and does not retranslate or promote procedural placeholders into signs. Captured preview does not establish native-signer accuracy. The isolated browser queue controller can prepare these previews, but is not yet wired to the Studio playback stage. Production UI must inject the shared full CaptionPlan validator, explicitly enable the queue with a fresh/reset stream, present text-only items, and call the exact active item's completion key only after its display/signing finishes.

Only the owning session capability (and browser origin when bound) can retrieve the server-owned metadata. Cache stores at most 32 clauses and 128,000 serialized metadata bytes per session for 180 seconds, never full frame plans. A missing future cue is 404; evicted/expired/oversized or skipped prior cue is 410; reset generation mismatch or concurrent mutation is 409. The stream session's idle TTL still applies. Frame generation uses a bounded server work slot and happens outside the session lease; before returning, it rechecks the requested cue and generation to discard stale reset/eviction results. Client must still discard stale asynchronous responses on its own reset/disconnect. Full preview clips are limited to 30 seconds and 60 FPS, in addition to existing service limits. Retry with the same session/generation/cue is read-only; no emitted cue is replayed automatically. All plan responses use `Cache-Control: no-store`.

### Capture diagnostics and path privacy

Capture failures are still reported in plans, translations, streamed clauses and cached previews, using fixed reason messages and an opaque `capture-NNNN` reference (the manifest's one-based entry ordinal). The reference is local to the active manifest and may change when entries are reordered. Parser exceptions, local asset/model paths and credentials are not interpolated in public warnings; opt-in server debug logging records the reason, capture reference and exception class. Operators can reproduce a failure against their local manifest and inspect local CLI metadata. The REST lexicon summary and entry endpoints retain the historical `manifest_path` and `pose_path` fields as null rather than exposing filesystem paths; attribution, capture reference and availability remain visible. A failed capture does not become a valid lexicon sign, and a different valid candidate can still be selected.

### Request limits

Max HTTP body 256,000 bytes (including multipart), max script text 16,000 characters, max stream chunk 2,000 characters, max WS JSON frame 16,384 bytes, max pending stream text 8,000 characters. The plan API rejects over 600 cues, 300 seconds or 9,001 generated frames before frame allocation. Two expensive jobs may execute concurrently; excess work fails quickly. Body read and WS idle timers bound input waiting; a model computation already running is not forcibly canceled. Split long inputs into smaller clips.

Default browser origins are exact loopback HTTP origins on ports 3000, 4173, 5173, 8000 and 8080 (also default port 80). API requests from browser origins outside this list are rejected; explicitly configure exact additional trusted origins with `ISL_ALLOWED_ORIGINS` and host names with `ISL_ALLOWED_HOSTS`. For a local Chrome extension use its exact `chrome-extension://<installed-extension-id>` origin when needed. This is not public-service auth; use a separate authenticated design for any multi-user/network deployment. Vite and Nginx proxy HTTP and WS, and the Studio uses same-origin endpoints by default.

## 4. Optional MIT ASR Installation

Both ASR options are **MIT-licensed** and strictly optional; core `packages/pipeline` runs with zero required ML dependencies.

### `faster-whisper` (MIT — English / code-mixed fallback)

```powershell
# Windows (PowerShell)
packages\pipeline\.venv\Scripts\python.exe -m pip install faster-whisper
```

```bash
# macOS / Linux
packages/pipeline/.venv/bin/python -m pip install faster-whisper
```

Runs via CTranslate2 (`int8` on CPU or `float16` on CUDA GPU; model-dependent resource requirements). The optional adapter is not wired to server-side PCM ingress. Use a trusted, reviewed local CTranslate2 directory with nonempty `model.bin`, `config.json`, `tokenizer.json`, and `vocabulary.json` or `vocabulary.txt`; the tokenizer model/vocabulary and the documented config token-ID arrays must be structurally valid. An optional `preprocessor_config.json` must be valid local metadata when present; when absent the loader passes explicit empty default settings rather than allowing a relative identifier-path lookup. Set `FASTER_WHISPER_MODEL_DIR` to that directory. Preserve original model/version/hash provenance and licenses separately. A directory or configuration probe is not proof that the model loaded, is safe on untrusted input, or transcribes accurately.

The local adapter uses bounded configuration/tokenizer/vocabulary bytes and an opened regular weight-file handle with the documented `files` interface, plus `local_files_only=True`. No model-sized Python byte buffer is created; the handle closes after synchronous construction. This prevents Faster-Whisper's otherwise implicit missing-tokenizer lookup (which is not controlled by `local_files_only`). Missing, malformed, unreadable or incomplete assets fail closed; a configured but invalid directory never triggers a model-name fallback. Compatible installed Faster-Whisper and CTranslate2 versions must implement the documented `files` loader; older incompatible versions fail closed. This adapter is not a sandbox for arbitrary model or native runtime binaries. Use reviewed local models and dependencies; do not enable automatic retrieval merely to silence an error.

`FASTER_WHISPER_AUTO_DOWNLOAD=1` is a separate deliberate operator opt-in only when no local directory is configured. It accepts a fixed allowlist of known public Whisper aliases, downloads their designated public CTranslate2 repositories without an ambient Hub auth token, and then applies the same local file checks. Arbitrary repository IDs, URLs and failed local paths cannot reach that path. The opt-in is not used in automated tests, and does not establish a pinned release/provenance or commercial-use authorization. No model or audio is downloaded for the synthetic loader tests.

Upstream primary references: [Faster-Whisper loader](https://github.com/SYSTRAN/faster-whisper/blob/master/faster_whisper/transcribe.py), [download allowlist behavior](https://github.com/SYSTRAN/faster-whisper/blob/master/faster_whisper/utils.py), [CTranslate2 Whisper `files` API](https://opennmt.net/CTranslate2/python/ctranslate2.models.Whisper.html).

### `ai4bharat/indic-conformer-600m-multilingual` (future integration; unavailable)

The advertised IndicConformer checkpoint requires custom model-repository Python via `auto_map` (see [upstream pinned config](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual/blob/1141948d96b5c3bffc6501b635d81bc188756cac/config.json) and [model card](https://huggingface.co/ai4bharat/indic-conformer-600m-multilingual)). A local copy does not make this code trusted; the generic adapter is fail-closed until a separately reviewed, pinned local architecture and validated weights are implemented. Do not run custom-model code as a setup shortcut, or install credentials merely to fetch it. A model path or dependency probe cannot make the adapter usable; there is no native-sign quality, speech coverage or latency guarantee. The generic adapter does not import Transformers or Torch, execute custom model code, or fetch a model.

## 5. OBS Browser Source & `scripts/stream_overlay.mjs`

### OBS Browser Source (`?export=1`)

1. Start the web app (`cd apps/web && npm run dev`) so it serves `http://127.0.0.1:5173/?export=1`.
2. In OBS Studio, add **Sources → Browser**:
   - **URL:** `http://127.0.0.1:5173/?export=1`
   - **Width / Height:** `480` × `540` (or match your PiP box aspect ratio; keep even dimensions for downstream encoders)
   - **FPS:** `30` (or `60` on GPU workstations)
   - **Custom CSS:**
     ```css
     body { background-color: rgba(0, 0, 0, 0); margin: 0; overflow: hidden; }
     ```
   - **Alpha:** Transparent natively over the program scene — no green-screen chroma key needed.

### Persistent Pipe Worker (`scripts/stream_overlay.mjs`)

[`scripts/stream_overlay.mjs`](../scripts/stream_overlay.mjs) keeps a single headless Chromium page (`omitBackground: true`) and a single FFmpeg process open, writing in-memory PNG frame buffers directly into FFmpeg `image2pipe` (`pipe:0`) with zero temporary PNG files on disk. (When bypassing DOM caption compositing in a future WebGPU worker, `OffscreenCanvas` raw RGBA buffers can feed `-f rawvideo -pix_fmt rgba` directly.)

```bash
# Preflight check (Node >= 20, Playwright, FFmpeg + libvpx-vp9)
node scripts/stream_overlay.mjs --check

# Print resolved FFmpeg command without launching Playwright
node scripts/stream_overlay.mjs --dry-run --out exports/live_test.webm

# Live transparent WebM (VP9 alpha) capture
node scripts/stream_overlay.mjs \
  --url "http://127.0.0.1:5173/?export=1" \
  --out exports/live.webm \
  --width 480 --height 540 --fps 30 --duration-sec 10

# macOS VideoToolbox HEVC-with-alpha (.mov)
node scripts/stream_overlay.mjs \
  --url "http://127.0.0.1:5173/?export=1" \
  --out exports/live.mov \
  --codec hevc --duration-sec 10
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `--url <url>` | `http://localhost:5173/?export=1` | Transparent overlay URL |
| `--out <path\|url>` | `exports/isl-stream.webm` | Output `.webm` / `.mov` path or `rtmp://` / `srt://` / `udp://` URL |
| `--fps <number>` | `30` | Output frame rate |
| `--width <int>` | `480` | Viewport width (even pixels recommended for `yuva420p`) |
| `--height <int>` | `540` | Viewport height (even pixels recommended for `yuva420p`) |
| `--duration-sec <sec>` | `5` | Capture duration in seconds |
| `--codec <vp9\|hevc>` | `vp9` | `vp9` (`libvpx-vp9`) or macOS-only `hevc` (`hevc_videotoolbox`) |
| `--check` | `false` | Preflight Node, Playwright, and FFmpeg (`libvpx-vp9`) check |
| `--dry-run` | `false` | Print resolved FFmpeg args without launching Playwright |

> **RTMP / alpha caveat:** Legacy RTMP/FLV muxers reject VP9 or drop alpha channels. Use `.webm` / `srt://` (Matroska) for VP9-alpha transport, FFmpeg Enhanced RTMP where supported, or `--codec hevc` on macOS for HEVC-alpha workflows.

## Ordered browser preview controller (integration pending)

`LiveAvatarQueue` consumes direct emitted-clause events from `useLiveStream` rather than the capped visible caption history. Its opaque local stream key and server generation never expose the session capability; the hook sends private `/api/stream-plan` requests internally. Queue defaults are eight pending items and 30 seconds of pending clip duration; recent duplicate metadata is bounded. It holds one prepared active clip, never interrupts that clip on a new emission, and only prepares the next after `finish(active.key)`. A missing/conflicting cue or excess backlog halts automatic preview with an explicit captions-only state until reset. Pausing does not discard the active item. A reset or disconnect cancels pending async render work and invalidates stale completion callbacks. The transport caps decoded preview response bytes at 8 MiB before JSON parsing. The queue allows one bounded retry on temporary plan-fetch failures, preserves source text and exact cue/gloss/NMM timing, and refuses mismatched frame cue/gloss metadata. Unknown or unsupported content remains text-only.

Tests:
- `node --experimental-strip-types tests/test_live_avatar_queue.mjs` (pure controller unit assertions).
- `ISL_TEST_API_URL=http://127.0.0.1:8189 ISL_TEST_WEB_PORT=5189 node tests/test_live_avatar_queue_browser.mjs` (real loopback API with an already-permitted local SECOND capture, allowed browser origin `http://127.0.0.1:5189`, Playwright Chromium installed). The harness uses synthetic speech, the shared full CaptionPlan validator and real queue transport; it does not establish production-stage playback or native signer quality.

### Opt-in authoritative live avatar viewport

In Studio's Live L4 panel, choose **Enable live avatar preview (resets stream)**.
This explicitly pauses the mic and clears the previous live session history;
automatic preview only consumes subsequently emitted authoritative cues. The
separate stage shows original captions, built-in captured-motion preview when
available, and text-only when missing, mismatched, or rendering fails. It cannot
seek or export a live cue as the Studio lesson. Pause/Resume only affects preview,
not incoming captions. The backlog remains visible; on missed cues or exceeded
limits, preview visibly halts and finalized captions remain available. Reset the
stream to restart from its new generation. Disable, disconnect, switch tabs, or
enter Digital Educator to cancel previews and return to your existing Studio plan.
Older servers without the stream generation contract remain captions-only.

Outside automatic mode users can explicitly generate a **separate unvalidated
Studio preview** from a finalized clause (without a lesson video loaded); this
separate manual preview is not the authoritative emitted signing clip. No
automatic preview re-runs translation or falls back to procedural motion. The
default automatic renderer is the built-in preview rig only. Each captured cue
has its own renderer/clock lifetime and matching completion identity; this
prioritizes cancellation safety over cross-cue render reuse and does not claim
real-time latency or linguistic validity.

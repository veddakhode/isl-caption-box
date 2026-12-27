# Level-4 Real-Time Streaming Overlay & API Contract

Level 4 upgrades `isl-caption-box` from offline/chunked caption planning to a live **microphone/broadcast audio → SOV-buffered ISL gloss/NMM → transparent overlay stream** pipeline using strictly permissive (**MIT / Apache-2.0 / CC0 1.0 / CC BY 4.0**) components. See [UPGRADE_ROADMAP.md](UPGRADE_ROADMAP.md) and [LICENSES_AND_DATA.md](LICENSES_AND_DATA.md).

## 1. Architecture

```text
Live Mic / Broadcast Audio (16 kHz PCM ring buffer + VAD chunking)
  └─▶ Streaming ASR (optional MIT installs)
        ├─ ai4bharat/indic-conformer-600m-multilingual (22 scheduled Indic langs, 4-8 GB VRAM)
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

## 3. Streaming API JSON Contract

> `POST /api/stream-chunk` is already implemented in [`packages/pipeline/isl_caption/api.py`](../packages/pipeline/isl_caption/api.py) using `StreamingSessionManager` and `StreamingClauseBuffer`. The two endpoints below define the Level-4 capability discovery and WebSocket transport contract using the same `StreamChunkRequest`, `StreamUpdate`, and `StreamClause` shapes.

### `GET /api/streaming/capabilities`

Returns runtime availability for optional streaming ASR, neural MT, WebSocket transport, and overlay encoder presets without loading model weights.

```json
{
  "schema_version": "1.0.0",
  "commercial_safe": true,
  "transports": {
    "http_chunk": true,
    "websocket": true,
    "websocket_path": "/api/ws/stream"
  },
  "clause_buffer_defaults": {
    "source_lang": "auto",
    "wpm": 130,
    "max_buffer_sec": 4.0,
    "max_words": 16,
    "min_cue_sec": 0.8,
    "max_overlap_words": 24
  },
  "backends": {
    "translation_neural_available": false,
    "indic_conformer_available": false,
    "faster_whisper_available": false,
    "asr_models": [
      {
        "id": "ai4bharat/indic-conformer-600m-multilingual",
        "license": "MIT",
        "installed": false,
        "recommended_vram_gb": "4-8"
      },
      {
        "id": "faster-whisper",
        "license": "MIT",
        "installed": false,
        "recommended_vram_gb": "1-4"
      }
    ]
  },
  "overlay_pipe": {
    "script": "scripts/stream_overlay.mjs",
    "supported_codecs": ["vp9", "hevc"],
    "hevc_platform": "darwin"
  }
}
```

### `WS /api/ws/stream`

Bidirectional JSON text frames scoped to a single `session_id` (optionally passed as query param `?session_id=<id>`).

**Client → Server messages:**

```json
{
  "type": "chunk",
  "session_id": "live-001",
  "text": "Today India launched a new satellite",
  "timestamp_sec": 1.25,
  "flush": false,
  "reset": false,
  "source_lang": "auto",
  "wpm": 130,
  "max_buffer_sec": 4.0,
  "max_words": 16,
  "prefer_neural": true,
  "allow_non_commercial": null
}
```

Supported `type` values: `"chunk"` (append rolling text and emit ready clauses), `"flush"` (force-emit remaining buffer with `flush_reason: "manual_flush"`), `"reset"` (clear pending text, overlap history, and clock), `"ping"` (keepalive).

**Server → Client messages:**

- `ready` (sent on connect):
  ```json
  { "type": "ready", "session_id": "live-001", "schema_version": "1.0.0" }
  ```
- `update` (mirrors `StreamUpdate.to_dict()` from `streaming.py`):
  ```json
  {
    "type": "update",
    "session_id": "live-001",
    "flushed": true,
    "emitted": [
      {
        "cue_index": 1,
        "cue_id": "stream-0001",
        "start_sec": 0.0,
        "end_sec": 2.7692,
        "source_text": "Today India launched a new satellite.",
        "english_text": "Today India launched a new satellite.",
        "source_language": "eng_Latn",
        "source_language_label": "English",
        "translation_backend": "identity_en",
        "gloss_tokens": [
          {
            "gloss": "TODAY",
            "token_type": "time",
            "source_word": "Today",
            "start_sec": 0.0,
            "end_sec": 0.5538,
            "pose_source": "procedural_baseline",
            "nmm": "topic"
          }
        ],
        "nmm_markers": ["topic"],
        "flush_reason": "sentence_boundary",
        "warnings": []
      }
    ],
    "pending_text": "",
    "pending_word_count": 0,
    "deduplicated_words": 0,
    "buffer_age_sec": 0.0
  }
  ```
  `flush_reason` is one of `"sentence_boundary" | "max_words" | "max_buffer_sec" | "manual_flush"`.
- `pong` / `error`:
  ```json
  { "type": "pong", "ts": 1.25 }
  { "type": "error", "code": "invalid_payload", "detail": "max_words must be >= 2" }
  ```

When proxying `/api/ws/stream` behind [`deploy/nginx.conf`](../deploy/nginx.conf), add `proxy_set_header Upgrade $http_upgrade;` and `proxy_set_header Connection "upgrade";` in the WebSocket location block.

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

Runs via CTranslate2 (`int8` on CPU or `float16` on CUDA GPU; `~1–4 GB` VRAM depending on `small` / `medium` / `large-v3-turbo`).

### `ai4bharat/indic-conformer-600m-multilingual` (MIT — 22 scheduled Indic languages)

```powershell
# Windows (PowerShell) — requires accepting the HF gate once and setting $env:HF_TOKEN
packages\pipeline\.venv\Scripts\python.exe -m pip install torch torchaudio transformers onnxruntime huggingface_hub
$env:HF_TOKEN = "<YOUR_HF_TOKEN>"
packages\pipeline\.venv\Scripts\python.exe -c "from transformers import AutoModel; AutoModel.from_pretrained('ai4bharat/indic-conformer-600m-multilingual', trust_remote_code=True)"
```

```bash
# macOS / Linux
packages/pipeline/.venv/bin/python -m pip install torch torchaudio transformers onnxruntime huggingface_hub
export HF_TOKEN="<YOUR_HF_TOKEN>"
packages/pipeline/.venv/bin/python -c "from transformers import AutoModel; AutoModel.from_pretrained('ai4bharat/indic-conformer-600m-multilingual', trust_remote_code=True)"
```

Never commit `HF_TOKEN` values to source control. Inference targets `4–8 GB` VRAM (`2–4 GB` for monolingual ~120M IndicConformer checkpoints).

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

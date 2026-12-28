# SignSaath

SignSaath is the product name of this existing `isl-caption-box` repository. Package names, commands, APIs and historical assets remain unchanged. This is an experimental accessibility project; branding does not establish native signing validation, content rights, affiliation or production release.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Commercial Safety](https://img.shields.io/badge/Policy-MIT%20%7C%20Apache--2.0%20%7C%20CC%20BY%204.0-2ea44f)](docs/LICENSES_AND_DATA.md)
[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](packages/pipeline)
[![React + Three.js + VRM 1.0](https://img.shields.io/badge/Web-Three.js%20%2B%20VRM%201.0-111827)](apps/web)
[![Tests: 75/75 passing](https://img.shields.io/badge/pytest-75%2F75%20passed-2ea44f)](packages/pipeline/tests)

**Open-source, commercially safe multilingual Indian Sign Language (ISL) caption-box studio, neural training pipeline, live streaming overlay server, and CDI governance scaffold — with zero Blender required at runtime.**

Paste a script or `.srt`/`.vtt` subtitles (or stream live captions) in **English, Hindi, or any of India's 22 scheduled languages** → detect language & pivot to English → reorder into **ISL SOV gloss + Non-Manual Marker (NMM) tags** → play back on a real **VRM 1.0** avatar in a live **Three.js + `@pixiv/three-vrm`** Picture-in-Picture caption box → export **transparent VP9-alpha `.webm` (or HEVC-alpha `.mov`)** overlays.

---

## Digital Educator (optional preview)

Open **Digital Educator** in the Studio header or visit `?view=educator`. This optional learning player shares the current CaptionPlan and local video/VRM selection. It uses the existing articulated rig, separate captions, independent CC/ISL controls, responsive layout and adjustable desktop split. Load a matching local subtitle track; sample captions are not silently applied to unrelated video. **Studio, live input, extension and `?export=1` remain separate, existing modes.** Captured and generated signing are unvalidated previews, not replacements for native review. See `docs/DIGITAL_EDUCATOR.md` for implementation scope and QA.

## Visual Showcase

| Hand Clarity **ON** *(Deaf-friendly contrast)* | Hand Clarity **OFF** *(Original white shirt)* | Frameless Export Mode (`?export=1`) |
| :---: | :---: | :---: |
| ![VRM 1.0 signer with Hand Clarity contrast shader ON](docs/media/vrm-hand-clarity-on.png) | ![VRM 1.0 signer with Hand Clarity contrast shader OFF](docs/media/vrm-hand-clarity-off.png) | ![Frameless portrait ?export=1 overlay capture mode](docs/media/export-mode-portrait.png) |
| Bone-masked shader darkens torso shirt to matte slate `#283444` so handshapes & fingers pop clearly | Default white shirt before contrast tinting | Zero-chrome transparent overlay feed for Playwright + FFmpeg (`yuva420p`) |

**Transparent VP9-Alpha Demo Video:** Download [`isl-overlay.webm`](https://github.com/veddakhode/isl-caption-box/releases/download/v0.2.0/isl-overlay.webm) (`480×540`, `30 fps`, `yuva420p` true VP9 alpha, `527 KiB`) from the [`v0.2.0` Release](https://github.com/veddakhode/isl-caption-box/releases/tag/v0.2.0).

---

## What It Does
- **Multilingual Input (22 Scheduled Indian Languages + EN):** Detects script and language (`100%` `23/23` offline LID), pivots to English via optional `IndicTrans2 200M`, and preserves honest fallback warnings when offline.
- **ISL-Aware Grammar:** Reorders English clauses into **Subject-Object-Verb (SOV)** with `[TIME] + [TOPIC] + S + O + V + [NEG / WH]` ordering, Non-Manual Marker tags (`topic`, `yn_question`, `wh_question`, `negation`), and greedy bigram multi-word gloss matching (`GOOD_EVENING`, `THANK_YOU`).
- **Accessible 3D Signer Rendering (No Blender at Runtime):** Real VRM 1.0 avatar (`30/30` finger phalanges, `12/12` critical ISL NMM blendshapes), custom normalized-bone solver (no `kalidokit`), FK signing-envelope anti-clipping, tapered motion trails, and bone-masked `Hand Clarity` shirt contrast toggle.
- **Live Streaming & Overlay Export:** Level-4 `WS /api/ws/stream` + `LiveStreamPanel` (with Web Speech API mic & HTTP fallback) plus Playwright/FFmpeg transparent `.webm` / `.mov` overlay exporters (`export_overlay.mjs`, `stream_overlay.mjs`).
- **Strict Commercial-Safe & Deaf-Governance Guardrails:** Hard `commercial` vs `research_nc` provenance firewall (`ml/isl_ml/provenance.py`), fail-closed signer consent-revocation ledger (`qa_governance.py`), 5-dimension Deaf-interpreter QA rubric (`>= 4.2/5.0` target), and high-stakes medical/legal/emergency CDI disclaimers.

---

## Verified Milestone Snapshot (L1 → L5)

| Level | Focus | Status | Verified Evidence |
| :--- | :--- | :--- | :--- |
| **L1** | Architecture, Schema v1.0.0 & PiP Studio | **Done** | End-to-end playback, `CaptionPlan` v1.0.0, alpha export (`exports/isl-overlay.webm`, `480×540`, `30 fps`, `yuva420p`) |
| **L2** | Real CC BY 4.0 Lexicon & Indic LID/MT | **Done** | **`232`** real `AI4Bharat/INCLUDE` `.pose` clips (`13` glosses), **`23/23 (100%)`** offline LID across all 22 scheduled Indic langs + EN, `3.30s` lazy load |
| **L3** | Neural VQ-VAE + Gloss-to-Pose Training | **Pipeline Verified** | Real Colab **Tesla T4** (`fp16` + `GradScaler`) run on `84` CC BY 4.0 clips (`4` glosses): VQ-VAE `2.6721 → 0.0952` (`0.59 GB`), Transformer `14.8423 → 0.1254` (`1.20 GB`), `4` `CaptionPlan` exports (`nan=False`) |
| **L4** | Real-Time Streaming Studio & Alpha Pipe | **Scaffold & UI Ready** | `GET /api/streaming/capabilities`, `WS /api/ws/stream`, `LiveStreamPanel` wired into `App.tsx`, `scripts/stream_overlay.mjs` (`image2pipe` RGBA/VP9-alpha), `LatencyBudgetTracker` (`<= 3.5 s` P95 budget) |
| **L5** | CDI Discourse, QA Rubric & Consent Ledger | **Scaffold Complete** | `discourse.py` (5 canonical 3D loci, 6 directional verbs, role-shift, ARKit-52 structural descriptors, 5 `scaffold_unverified` dialect profiles), `qa_governance.py` (fail-closed consent ledger, 5-dim Deaf rubric `>= 4.2/5.0`), `scripts/export_l5_qa_report.py` |

> **Honest Scope Notice:** L3 training above validates the **full GPU pipeline on 1 starter zip (`84` clips, `4` glosses)** — not open-vocabulary ISL fluency. Reaching production L3/L5 signing quality requires the remaining CC BY 4.0 `INCLUDE` zips + `ISL-CSLTR` + **500–2,000+ hrs** of consented `60 fps` multi-camera Deaf studio recordings and independent native Deaf-interpreter panel sign-off (`>= 4.2/5.0`).

---

## Architecture

```text
Script / .srt / .vtt / Live Mic / YouTube Auto-Captions
  └─▶ packages/pipeline/ (Python 3.11+ / FastAPI / WebSocket / CLI)
        ├─ translate.py       22 scheduled Indic langs + EN (IndicLID + IndicTrans2 hook + offline fallback)
        ├─ gloss.py           Rule-based ISL SOV + NMM reorderer + greedy bigram multi-word matcher
        ├─ lexicon.py         Lazy CC BY 4.0 .pose stitcher (INCLUDE / ISL-CSLTR + NC license firewall)
        ├─ streaming.py       SOV clause-buffered dedup & flushing (StreamingClauseBuffer)
        ├─ asr_streaming.py   L4 honest ASR capability probe, LatencyBudgetTracker, lazy MIT adapters
        ├─ discourse.py       L5 spatial loci, IX/directional verbs, role-shift, ARKit-52 & dialect profiles
        ├─ qa_governance.py   L5 fail-closed signer consent-revocation ledger, Deaf QA rubric, CDI detector
        └─ api.py             REST + WS /api/ws/stream (GET /health, /languages, /lexicon, /streaming/capabilities)
  └─▶ apps/web/ (Vite + React + TypeScript + Three.js + @pixiv/three-vrm)
        ├─ Built-in preview signer; optional operator-reviewed local VRM (historical disputed VRM excluded from builds)
        ├─ Custom normalized-bone solver (no kalidokit), FK signing-envelope clamp, Hand Clarity shirt shader
        ├─ Toggleable Live Stream (L4) panel (`LiveStreamPanel.tsx` + `useLiveStream.ts`, hidden in `?export=1`)
        └─ Deterministic `window.__ISL_EXPORT_API__` for frame-exact alpha capture
  └─▶ ml/ (L3 MIT Training Suite + Colab T4 Notebook)
        ├─ provenance.py      Hard `commercial` vs `research_nc` license firewall + `.meta.json` sidecars
        ├─ vqvae.py           DisentangledPoseVQVAE (~25.6M params: body, L/R hand, face)
        ├─ train_vqvae.py     Stage-1 trainer (`fp16` GradScaler + bf16 fallback + EMA codebooks)
        ├─ gloss_to_pose.py   Stage-2 GlossToPoseTransformer (~40.3M params + duration head)
        ├─ export_to_plan.py  (T, 1629) Holistic sequence -> CaptionPlan v1.0.0 JSON
        └─ notebooks/train_isl_l3_colab.ipynb
  └─▶ scripts/
        ├─ setup_level2.py         Environment audit & Zenodo INCLUDE archive lister
        ├─ import_include_poses.py MediaPipe Holistic .pose extractor (CC BY 4.0)
        ├─ export_overlay.mjs      Offline Playwright + FFmpeg VP9-alpha / HEVC-alpha exporter
        ├─ stream_overlay.mjs      L4 live in-memory image2pipe FFmpeg alpha streaming worker
        └─ export_l5_qa_report.py  L5 fail-closed manifest / consent / Deaf QA audit CLI
  └─▶ extensions/chrome/      MV3 YouTube/HTML5 caption overlay + rolling dedup + live API relay
  └─▶ tools/blender_vrm/      Optional offline VRM 1.0 + 52 ARKit blendshape auditor & Blender helper
  └─▶ deploy/ & .github/      Docker Compose, Nginx, CI workflow, issue/PR templates
```

---

## Quick Start

### 1. Clone (with Git LFS for `.vrm` and `.pose` assets)
```bash
git lfs install
git clone <your-repo-url> isl-caption-box
cd isl-caption-box
```

### 2. Web Caption Box Studio (no Python required for demos)
```bash
cd apps/web
npm install
npm run dev
```
Open `http://127.0.0.1:5173/` to preview English, Hindi, Tamil, and Bengali captions, toggle **Motion Trails**, **Hand Clarity**, or **Live Stream (L4)**, upload a background video, or drop in a custom `.vrm` avatar.

### 3. Python Pipeline API & Test Suite
```powershell
# Windows (PowerShell)
python -m venv packages/pipeline/.venv
packages\pipeline\.venv\Scripts\python.exe -m pip install -e "packages/pipeline[api,dev]"
packages\pipeline\.venv\Scripts\python.exe -m pytest packages/pipeline/tests
packages\pipeline\.venv\Scripts\isl-caption.exe serve --port 8000
```
```bash
# macOS / Linux
python3 -m venv packages/pipeline/.venv
packages/pipeline/.venv/bin/python -m pip install -e "packages/pipeline[api,dev]"
packages/pipeline/.venv/bin/python -m pytest packages/pipeline/tests
packages/pipeline/.venv/bin/isl-caption serve --port 8000
```
*(Optional live WebSocket serving under `uvicorn`: `pip install websockets`. Optional Indic neural MT: `pip install -e "packages/pipeline[indic]"` + accept the MIT Hugging Face gate for `ai4bharat/indictrans2-indic-en-dist-200M` using `HF_TOKEN` env var — note `ctranslate2==4.9.5` lacks `IndicTransConfig`, so run via `transformers==4.49.0` + `torch` directly.)*

### 4. Export Transparent Video Overlay (`.webm` VP9 + Alpha)
Browser `MediaRecorder` and Chromium `WebCodecs` drop alpha channels; use Playwright + FFmpeg:
```bash
node scripts/export_overlay.mjs --url "http://127.0.0.1:5173/?export=1" --out exports/isl-overlay.webm --fps 30
```
For live streaming pipe capture (`image2pipe`, zero temp PNGs), see [docs/LEVEL4_STREAMING.md](docs/LEVEL4_STREAMING.md) and `scripts/stream_overlay.mjs`.

### 5. Level-3 Cloud GPU Training (Google Colab T4)
Open [ml/notebooks/train_isl_l3_colab.ipynb](ml/notebooks/train_isl_l3_colab.ipynb) on a **T4 GPU** (`--precision fp16` with `GradScaler`; do **not** use `bf16` or TPU). See [ml/README.md](ml/README.md) for the verified `commercial` vs `research_nc` provenance firewall.

**Measured Tesla T4 Run (`Greetings_2of2.zip`, `84` clips, `4` glosses, `fp16`):**
| Stage | Model | Params | Epochs / Steps | Time | Peak VRAM | Loss |
| :--- | :--- | ---: | ---: | ---: | ---: | :--- |
| Stage 1 | `DisentangledPoseVQVAE` | `25,615,773` | `40` / `240` | `32.5s` | `0.59 GB` | `2.6721 → 0.0952` |
| Stage 2 | `GlossToPoseTransformer` | `40,342,541` | `40` / `240` | `24.7s` | `1.20 GB` | `14.8423 → 0.1254` |

### 6. Level-5 Governance Audit CLI
```bash
python scripts/export_l5_qa_report.py --manifest data/lexicon/manifest.example.json --require-commercial --dry-run
```
Exits non-zero whenever a commercial manifest contains unconsented, revoked, expired, or non-commercial clips.

---

## Documentation Index

- [Reliability and honest preview boundaries](docs/RELIABILITY.md) — text-only fallbacks, licensing, source provenance, evaluation and reproducible checks.
- [docs/DESIGN.md](docs/DESIGN.md) — System design & shared `CaptionPlan` v1.0.0 schema
- [docs/LICENSES_AND_DATA.md](docs/LICENSES_AND_DATA.md) — Permissive license policy & dataset audit
- [docs/UPGRADE_ROADMAP.md](docs/UPGRADE_ROADMAP.md) — L1 → L5 technical progression matrix
- [docs/LEVEL4_STREAMING.md](docs/LEVEL4_STREAMING.md) — Streaming ASR, WebSocket API, latency budget & OBS setup
- [docs/LEVEL5_CDI_ARCHITECTURE.md](docs/LEVEL5_CDI_ARCHITECTURE.md) — Spatial loci, role-shift, Deaf QA rubric & consent schema
- [ml/README.md](ml/README.md) — Disentangled VQ-VAE & Gloss-to-Pose Transformer guide
- [apps/web/public/avatars/ATTRIBUTION.md](apps/web/public/avatars/ATTRIBUTION.md) — Bundled VRM 1.0 audit & upstream metadata caveat
- [CONTRIBUTING.md](CONTRIBUTING.md) · [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) · [SECURITY.md](SECURITY.md) · [CHANGELOG.md](CHANGELOG.md)

## License & Attribution
- Code in this repository is released under the **MIT License** ([LICENSE](LICENSE)).
- Commercial track permits **MIT / Apache-2.0 / CC0 1.0 / CC BY 4.0 / BSD-2/3-Clause / Consented-Commercial** only. Non-commercial datasets (`iSign`, `ISLTranslate`, `glosl-isl`, `ISL-Fingerspelling`) are strictly isolated from commercial builds via `ml/isl_ml/provenance.py`.
- **Avatar metadata caveat:** `apps/web/public/avatars/default.vrm` originates from `TLTMedia/valid-vrm-avatars` (stated **CC BY 4.0**, derived from Google Research VALID), but its embedded Blender `VRMC_vrm.meta` block retains default placeholder flags. Verify upstream rights before any redistribution. The historical asset is excluded from Vite and Docker builds; see `deploy/README.md` for an explicit reviewed local mount.
- **High-stakes disclaimer:** Generated ISL captions must **not** replace a Certified Deaf Interpreter (CDI) in medical, legal, emergency, or critical financial contexts.

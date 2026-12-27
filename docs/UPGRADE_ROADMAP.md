# `isl-caption-box` — Upgrade Roadmap (L1 → L5)

This roadmap moves `isl-caption-box` from a working, zero-ML-weights commercial-safe studio (**L1**) to a CDI-grade Indian Sign Language interpreter system (**L5**), while enforcing the licensing firewall documented in [LICENSES_AND_DATA.md](LICENSES_AND_DATA.md) and the runtime constraints in [DESIGN.md](DESIGN.md).

## Master Progression Matrix

| Level | Status | Commercial Safety | Asset / Model Disk Size | Runtime RAM / VRAM | Training Compute | Target Latency | Primary Acceptance Gate |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **L1** — Software Architecture & Preview Rig | **Done** | **MIT** (zero third-party weights/videos) | `< 150 MB` (repo + web deps) | `< 500 MB` RAM, integrated GPU / WebGL2 | None | Offline batch | Schema v1.0.0 validated; 22 scheduled Indic scripts detected; live PiP & alpha export contract pass |
| **L2** — Real CC BY 4.0 Lexicon + Neural Indic MT | **In Repo / Data Prep** | **MIT / CC0 1.0 / CC BY 4.0 only** | `~1–3 GB` models (+ selective `INCLUDE` shards out of `~57 GB` raw) + `~100–500 MB` `.pose` | `~2.0–3.5 GB` CPU RAM (INT8), no GPU required | None | `~0.2–1.0 s` / cue on CPU | IndicTrans2 active (`translation_backend="indictrans2"`), 36 consented two-handed fingerspelling clips, real `.pose` hit rate verified |
| **L3** — Neural Co-Articulated Pose Generation | Planned | **Split Tracks:** Track A (`NC` research only) vs Track B (commercial capture) | `~1–10 GB` checkpoints; `~50–400 GB` training corpora | `~2–6 GB` VRAM (or `~4–8 GB` RAM ONNX/CPU) | `1–4 × A100/H100 (80 GB)` days–weeks | `~0.1–0.4 s` / clause | Disentangled body/L-hand/R-hand/face model beats L2 stitched baselines on jerk smoothness & Deaf comprehension |
| **L4** — Real-Time Streaming Studio & Broadcast | Planned | **MIT / Apache-2.0 / CC0 / CC BY 4.0** | `~2–6 GB` ASR + MT + pose models | `~6–12 GB` VRAM (600M ASR + MT + pose + WebGPU) | None (inference optimization) | **`1.8–3.5 s`** glass-to-glass P95 (SOV buffer) | `RTF < 0.30`, `30/60 fps` WebGPU sustained, `< 40 ms` audio-to-sign drift over 30-min soak |
| **L5** — CDI-Grade Studio Signer | Long-Term | **Consented Commercial Studio Data** | `~500 GB–5 TB+` curated multi-view studio corpora | `~8–16 GB` VRAM (client WebGPU or cloud worker) | Multi-node GPU cluster + continuous Deaf QA | `1.5–3.0 s` live or offline studio pass | Native Deaf-interpreter rubric sign-off across grammar, NMMs, mouthing, spatial loci, and regional dialects |

---

## L1 — Working Architecture & Honest Baseline (**Done**)

**What ships in-repo today:**
- `packages/pipeline`: Zero-required-dependency Python 3.11+ planner emitting `CaptionPlan` v1.0.0 (`eng_Latn` + all 22 scheduled Indian languages via Unicode script/word disambiguation, optional IndicLID/IndicTrans2 hooks, rule-based ISL SOV + NMM reorderer, `.pose` lexicon loader, CLI + FastAPI server).
- `apps/web`: React + TypeScript + `Three.js` + `@pixiv/three-vrm` studio with built-in articulated upper-body/two-hand/face fallback rig, drag/resize PiP caption box, `requestVideoFrameCallback` sync, drag-and-drop `.vrm`, and deterministic `window.__ISL_EXPORT_API__`.
- `scripts/export_overlay.mjs`: Playwright (`omitBackground: true`) + FFmpeg VP9-alpha (`.webm`) / macOS VideoToolbox HEVC-alpha (`.mov`) exporter.
- `scripts/import_include_poses.py`: License-guarded CC BY 4.0 MediaPipe Holistic `.pose` extractor + `data/lexicon/fingerspelling.template.json` (36 two-handed `A–Z`, `0–9` slots).
- **Acceptance met:** Clean end-to-end playback, explicit `pose_source` labeling (`lexicon` vs `procedural_baseline` vs `fingerspell_placeholder`), explicit `warnings` whenever neural MT or `.pose` files are absent, zero fabricated model weights.

---

## L2 — Commercial-Safe Assets & Neural Indic MT (**In Repo / Data Prep**)

Automate audit and prep via [`scripts/setup_level2.py`](../scripts/setup_level2.py) (`--check`, `--list-include-files`, `--print-commands`, `--convert-indictrans2-int8`, `--download-indiclid`).

**Components & Sizes:**
- **Auto Language ID (`AI4Bharat/IndicLID`, MIT, ungated):** `IndicLID-FTN` (~0.2–0.3 GB native script fastText), `IndicLID-FTR` (~0.26 GB romanized fastText), optional `IndicLID-BERT` (~1.11 GB fallback). Wired via `INDICLID_MODEL_PATH`.
- **Pivot MT (`ai4bharat/indictrans2-indic-en-dist-200M`, MIT, one-time HF gate via `HF_TOKEN`):** Exported to CTranslate2 INT8 (~0.25–0.4 GB on disk, ~1.5 GB CPU RAM). Wired via `INDICTRANS2_CT2_DIR` + `INDICTRANS2_TOKENIZER`.
- **Isolated Signs (`AI4Bharat/INCLUDE`, Zenodo `4010759`, CC BY 4.0):** 263 signs, 4,287+ videos; **full raw archive is ~57 GB** — use `setup_level2.py --list-include-files` to inspect sizes and download only needed category archives into `data/raw/include/`.
- **Continuous Sentences (`ISL-CSLTR`, Mendeley DOI `10.17632/kcmpdxky7p.1`, CC BY 4.0):** 100 spoken sentences, 700 annotated videos (7 signers), 18,863 sentence-level frames, 1,036 word-level images.
- **Two-Handed Fingerspelling (`data/lexicon/fingerspelling.template.json`):** Record 36 consented clips (`A.mp4`–`Z.mp4`, `0.mp4`–`9.mp4`) following `data/lexicon/README.md`, then extract via `scripts/import_include_poses.py`.
- **CC0 Avatar:** Source a CC0 1.0 `.vrm` from `https://www.opensourceavatars.com/` (`ToxSam/open-source-avatars`) or author a custom MPFB2/Blender VRM 1.0 avatar with all 52 ARKit blendshapes (avoid Pixiv `AvatarSample_A/B/C`).

**Hardware / VRAM:**
- Runtime: CPU-only machine with `>= 8 GB` system RAM (`~1.5 GB` IndicTrans2 INT8 + OS/browser). Optional `2–4 GB` GPU accelerates pose extraction and WebGL2 preview.
- Storage: `>= 10 GB` free for models + selective `INCLUDE` categories (`>= 75 GB` free if mirroring full `INCLUDE` raw + extracted `.pose` cache).

**Acceptance Metrics:**
- `setup_level2.py --check` shows `fastapi`, `ctranslate2`, `transformers`, `IndicTransToolkit`, `fasttext`, `mediapipe`, `cv2`, `pose_format`, `ffmpeg` (`libvpx-vp9`), and `playwright` installed.
- Hindi/Tamil/Bengali cues return `translation_backend == "indictrans2"` with zero fallback warnings.
- `data/lexicon/manifest.json` contains **all 36** `two_handed` fingerspelling entries with `signer_consent_verified: true` and `commercial_safe: true`, plus `INCLUDE`/`ISL-CSLTR` extractions.
- Visually inspect exported transparent `.webm` alpha channel over a contrasting checkerboard background and verify `pose_source == "lexicon"` hits on seeded test scripts.

---

## L3 — Neural Co-Articulated Pose Generation

Replace dictionary clip stitching (which shows boundary snaps and stiff transitions) with a **disentangled neural motion generator** outputting smooth, co-articulated skeletal trajectories + facial NMMs from gloss/text sequences.

**Target Architecture:**
- **Part-Disentangled Representation:** Separate encoders / VQ-VAE codebooks for **4 anatomical streams**:
  1. `body` (spine, neck, head, shoulders, elbows, wrists — 3D rotations/6D continuous representation),
  2. `left_hand` (21 landmarks / 15 bone rotations per hand — preserves crisp ISL two-handed contact),
  3. `right_hand` (21 landmarks / 15 bone rotations),
  4. `face_nmm` (52 ARKit blendshapes or low-dim brow/gaze/mouth PCA for syntactic NMMs).
- **Sequence Generator:** Autoregressive Transformer over discrete VQ tokens or conditional latent diffusion (e.g., MDM-style transformer denoiser with classifier-free guidance on gloss + NMM tokens + duration budget).
- **Post-Processing:** Foot/torso anchoring, contact-aware two-hand IK refinement, velocity/acceleration smoothing, and direct retargeting onto `vrm.humanoid.getNormalizedBoneNode(name)`.

**Mandatory Licensing Firewall (Two Separate Tracks):**

| Track | Datasets | License | Permitted Use |
| :--- | :--- | :--- | :--- |
| **Track A — NC Research Only (Isolated)** | `pedroodb/glosl-isl` (126,846 samples, ~269.03 hrs, 543 3D Holistic points), `Exploration-Lab/iSign` (gated), `Exploration-Lab/ISLTranslate` | `CC BY-NC 4.0` / `CC BY-NC-SA 4.0` | **Academic ablations & architecture benchmarks ONLY.** Store weights/data in an isolated path; tag `commercial_safe: false`. **Never** distill, initialize, or ship into production. |
| **Track B — Commercial Capture Track** | Consented native Deaf ISL signer studio recordings (multi-camera 60 fps RGB + markerless/optical 3D mocap), CC BY 4.0 `INCLUDE` + `ISL-CSLTR`, verified CC BY 4.0 AIKosh/BHASHINI/ISLRTC releases | `CC BY 4.0` / `Consented-Commercial` | Production checkpoints, SaaS, broadcast, and public commercial releases. |

**Data Scale & Hardware / VRAM:**
- Track A prototyping: `~269 hrs` (`glosl-isl` tar shards, tens of GB pre-extracted poses); training VQ-VAE + conditional diffusion/autoregressive model takes `1–2 × A100 80 GB` (or `4 × 4090 24 GB`) for ~2–7 days.
- Track B commercial MVP: minimum `50–200+ hrs` studio-grade continuous ISL from diverse native Deaf signers (high-resolution hands/face, consistent calibration) before neural generation beats L2 retrieval on held-out domains.
- Inference: `2–6 GB` VRAM (`fp16` ONNX/TensorRT or PyTorch) or `4–8 GB` CPU RAM (quantized INT8/FP16).

**Acceptance Metrics:**
- Hand-shape / upper-body accuracy: lower **MPJPE** and higher **PCK@0.05/0.10** vs L2 stitched baseline on held-out signer splits.
- Smoothness: reduced mean **jerk** and inter-frame velocity spikes at gloss boundaries (no pop/teleport frames).
- Meaning preservation: **Sign-to-Text back-translation BLEU / chrF** improvement over L2 baseline, paired with blind preference testing (`>= 70%` preferred over stitched baseline) by native Deaf ISL reviewers.
- Clean license audit: CI asserts zero `commercial_safe: false` artifacts in any release branch.

---

## L4 — Real-Time Streaming Pipeline

Convert live microphone/broadcast audio into a synchronized live ISL caption overlay.

**Pipeline Components:**
- **Streaming ASR (permissive MIT):**
  - Primary Indic (22 official languages): `ai4bharat/indic-conformer-600m-multilingual` (MIT, ~600M params, Hybrid CTC+RNNT; **`4–8 GB` VRAM** inference) or monolingual `IndicConformer` (~120M params, **`2–4 GB` VRAM**).
  - English / mixed fallback: `Faster-Whisper` (MIT, CTranslate2 INT8/FP16; `~1–4 GB` VRAM depending on `small`/`medium`/`large-v3-turbo`).
- **Why an SOV Clause Buffer Is Mandatory:** Indic languages and ISL place verbs, negation, and WH-words at clause-final positions (`[TIME] + [TOPIC] + S + O + V + [NEG / WH]`). Word-by-word streaming breaks ISL grammar and NMM scope. Maintain a **rolling clause buffer** driven by VAD endpointing + lightweight punctuation/clause-boundary detection (`1.0–2.2 s` lookahead window), locking finalized clauses while rendering subtle resting/hold frames during partial accumulation.
- **WebGPU Renderer Upgrade:** Move `@pixiv/three-vrm` rendering to `Three.js` WebGPU backend (with WebGL2 fallback) inside a dedicated worker/`OffscreenCanvas` so UI/decoding never stalls 30/60 fps frames.
- **Streaming FFmpeg Worker:** Persistent FFmpeg subprocess (`rawvideo` RGBA pipe or shared memory → `libvpx-vp9` / hardware encoder) for live RTMP/WHIP/HLS/OBS browser-source output without intermediate PNG disk I/O.

**End-to-End Latency Budget (Target P50 / P95):**

| Stage | P50 | P95 | Notes |
| :--- | ---: | ---: | :--- |
| Audio capture + VAD chunking | `150 ms` | `250 ms` | 16 kHz PCM ring buffer |
| Streaming ASR (`IndicConformer` / `Faster-Whisper`) | `200 ms` | `450 ms` | GPU FP16/ONNX |
| SOV clause lookahead buffer | `1,000 ms` | `2,000 ms` | Tunable: lower delay = more clause fragmentation |
| IndicLID + IndicTrans2 INT8 pivot MT | `80 ms` | `220 ms` | Batched per clause on GPU/fast CPU |
| Gloss/NMM + L3 neural pose synthesis | `100 ms` | `280 ms` | Chunked overlap-add crossfade |
| WebGPU VRM render + FFmpeg mux | `50 ms` | `120 ms` | 30/60 fps frame pacing |
| **Total Glass-to-Glass Budget** | **`~1.58 s`** | **`~3.32 s`** | Comparable to professional live broadcast captioning |

**Hardware / VRAM & Acceptance Metrics:**
- Edge/studio workstation: single `12–16 GB` VRAM GPU (e.g., RTX 4070 Ti/4080/L4 class), `16–32 GB` system RAM.
- Acceptance: **RTF < 0.30** per stream, **0 dropped frames** over 30-min soak at 30 fps (or `< 0.5%` at 60 fps), **audio-sign sync drift `< 40 ms`**, graceful clause rollback/recovery on ASR hypothesis revision without avatar snapping.

---

## L5 — CDI-Grade Studio Signer

Achieve fidelity approaching a **Certified Deaf Interpreter (CDI)** for news, civic broadcasts, education, and high-stakes communication (medical/legal still requiring human CDI verification/sign-off).

**Capabilities:**
- **Spatial Indexing & Loci:** Discourse state tracker assigns persistent 3D signing-space coordinates (`left_locus`, `right_locus`, `neutral_front`) to introduced referents, enabling natural pointing (`IX`), directional/agreeing verbs (`GIVE`, `TELL`, `ASK`), and timeline axes (`past` behind shoulder, `future` ahead).
- **Role-Shifting (Constructed Action / Dialogue):** Torso yaw, shoulder shift, head turn, and eye-gaze switching between speaker/referent perspectives during quoted speech or narratives.
- **ISL Mouthing & Mouth Gestures:** Phoneme-aligned English/Indic **mouthings** (to disambiguate homonymous manual signs) plus non-lexical adverbial/intensity **mouth morphemes** driven by all 52 ARKit blendshapes (and custom tongue/cheek shapes where needed).
- **Eye-Gaze & Micro-NMMs:** Addressee eye contact vs locus glances, brow raise/furrow scoping across exact topic/WH/conditional clauses, headshake onset/offset aligned to negation scope, and realistic blinks/breathing idle motion.
- **Regional ISL Dialects:** Audience-selectable dialect profiles (e.g., regional lexical & NMM variants across North, West, South, East India) with transparent dialect fallback tagging when a local variant is absent.
- **Deaf-Interpreter QA & Governance Loop:** Web review workbench where native Deaf ISL interpreters play back generated plans alongside source audio/captions, flag grammar/NMM/mouthing errors, apply timestamped override patches or record drop-in corrections, and track **versioned signer consent + revocation** across every training and lexicon clip.

**Data Scale, Hardware & Acceptance Metrics:**
- Data: `500–2,000+ hrs` multi-camera high-speed (`60 fps`, `4K` hands/face framing) consented studio corpus covering domains (news, STEM, civic, everyday) and regional dialects (`~500 GB–5 TB+` archive + curated pose/blendshape labels).
- Hardware: multi-node GPU training cluster; inference fits `8–16 GB` VRAM workstation or cloud render worker (optional cloud-free distilled WebGPU avatar profile).
- Acceptance:
  - Formal evaluation panel of **independent native Deaf ISL interpreters** scoring Comprehension, Grammaticality, NMM/Mouthing Accuracy, Spatial Consistency, and Naturalness (target `>= 4.2 / 5.0` average on broadcast domains before production sign-off).
  - Transparent disclaimer retained for high-stakes medical/legal/emergency content recommending human CDI review.
  - 100% auditable provenance ledger (zero unlicensed or revoked signer clips).

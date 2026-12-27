# Changelog

All notable changes to **`isl-caption-box`** are documented here.
Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), with dates matching local repository history.

## [Unreleased]

### Changed
- Upgraded repository presentation & governance docs: refreshed [README.md](README.md) with verified L1–L5 milestone & Colab T4 training tables; added [CONTRIBUTING.md](CONTRIBUTING.md), [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md), [SECURITY.md](SECURITY.md), [CHANGELOG.md](CHANGELOG.md), and `.github/` issue/PR templates.

## [0.2.0] — `94657f2`

### Added
- **Level-3 Training (`ml/`):**
  - `ml/isl_ml/train_vqvae.py` (`isl-ml-train-vqvae`) Stage-1 trainer for `DisentangledPoseVQVAE` (`25.6M` params) with `fp16` `GradScaler`, `bf16 → fp16` fallback, and `.meta.json` provenance sidecars.
  - Verified real Tesla T4 GPU training on Colab (`Greetings_2of2.zip`, `84` CC BY 4.0 clips, `4` glosses): Stage-1 `2.6721 → 0.0952` (`0.59 GB` VRAM, `32.5s`), Stage-2 `14.8423 → 0.1254` (`1.20 GB` VRAM, `24.7s`), `4` `CaptionPlan` v1.0.0 exports (`nan=False`).
- **Level-4 Real-Time Streaming:**
  - `packages/pipeline/isl_caption/asr_streaming.py` (`get_asr_capabilities()`, `LatencyBudgetTracker`, `StreamingASREngine` Protocol, lazy MIT `Faster-Whisper` / `IndicConformer` adapters).
  - `GET /api/streaming/capabilities` and `WS /api/ws/stream` in `packages/pipeline/isl_caption/api.py` + `tests/test_level4_streaming.py`.
  - `apps/web/src/useLiveStream.ts` and `apps/web/src/LiveStreamPanel.tsx` mounted in `apps/web/src/App.tsx` (toggleable **Live Stream (L4)** button, hidden in `?export=1`).
  - `scripts/stream_overlay.mjs` (in-memory Playwright → FFmpeg `image2pipe` RGBA/VP9-alpha worker) and `docs/LEVEL4_STREAMING.md`.
- **Level-5 CDI Software Scaffold:**
  - `packages/pipeline/isl_caption/discourse.py` (5 canonical 3D loci, `IX` & 6 directional verbs, `RoleShiftSpan`, ARKit-52 structural mouthing/gaze descriptors, 5 `scaffold_unverified` regional dialect profiles) + `tests/test_level5_discourse.py`.
  - `packages/pipeline/isl_caption/qa_governance.py` (fail-closed `ConsentRecord`/`ConsentLedger`, 5-dimension Deaf-interpreter rubric targeting `>= 4.2/5.0`, `detect_high_stakes_domain()`) + `tests/test_level5_qa_governance.py`.
  - `docs/LEVEL5_CDI_ARCHITECTURE.md` and `scripts/export_l5_qa_report.py`.

### Fixed
- Added `torch.amp.GradScaler("cuda")` and automatic `bf16 → fp16` fallback in `ml/isl_ml/gloss_to_pose.py`.
- Fixed `temporal_stride` formula (`2 ** downsample_stages`) and CUDA assertions in `ml/notebooks/train_isl_l3_colab.ipynb`.

### Verified
- `pytest packages/pipeline/tests`: **`75 passed, 0 failed`** (`1` pre-existing `numpy` masked-element warning in `pose_io.py:262`).
- `apps/web` `npm run build` (`tsc --noEmit && vite build`): **PASS** (`0` errors, `0` warnings, `1591` modules).

## [0.1.0] — `694d1ec`

### Added
- Initial `isl-caption-box` v2 monorepo with Git LFS (`233` tracked binaries: VRM 1.0 `default.vrm` + `232` CC BY 4.0 `AI4Bharat/INCLUDE` `.pose` clips across `13` glosses).
- Offline Unicode script LID achieving **`23/23 (100.0%)`** accuracy across English + all 22 scheduled Indian languages (fixed `U+06AA` Swash Kaf for Sindhi `snd_Arab`).
- Lazy `.pose` lexicon loading (`3m 20s → 3.30s`) and greedy bigram multi-word gloss matching (`GOOD_EVENING`, `THANK_YOU`).
- Real sculpted VRM 1.0 avatar with custom normalized-bone solver, FK signing-envelope clamp, motion trails, and bone-masked shirt contrast shader (`Hand Clarity`).
- Transparent VP9-alpha overlay export verified (`exports/isl-overlay.webm`, `480×540`, `30 fps`, `yuva420p`, `527 KiB`).
- Chrome MV3 overlay extension, Docker Compose / Nginx deployment manifests, and GitHub Actions CI workflow.

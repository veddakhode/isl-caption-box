# isl-caption-box

> **Open-source, commercially safe (MIT / Apache-2.0 / CC BY 4.0) multilingual Indian Sign Language (ISL) caption-box studio & transparent overlay exporter.**

Paste a script or `.srt`/`.vtt` subtitles in **Hindi, English, or any of India's 22 scheduled languages** → convert to **ISL SOV gloss + Non-Manual Marker (NMM) tags** → play back in a live **Three.js + `@pixiv/three-vrm`** Picture-in-Picture caption box → export **transparent VP9-alpha `.webm` (or HEVC-alpha `.mov`)** overlays for video editors with **zero Blender required at runtime**.

---

## Architecture

```text
Script / .srt / .vtt (optional AI4Bharat/Chitralekha ASR upstream)
  └─▶ packages/pipeline (Python / FastAPI / CLI)
        ├─ IndicLID (MIT) + Unicode script detector across all 22 scheduled Indic languages
        ├─ IndicTrans2 200M INT8 (MIT, optional HF install) -> English pivot
        ├─ Rule-based ISL SOV + NMM gloss reorderer ([TIME]+[TOPIC]+S+O+V+[NEG/WH])
        └─ Lexicon pose stitcher (CC BY 4.0 INCLUDE / ISL-CSLTR .pose + clean fallback)
  └─▶ apps/web (Vite + React + TypeScript + Three.js + @pixiv/three-vrm)
        ├─ Bundled default VRM 1.0 avatar (`apps/web/public/avatars/default.vrm`, 64.46 MB, Git LFS) + procedural fallback rig
        ├─ Drop any CC0/CC BY 4.0 `.vrm` (e.g. opensourceavatars.com) or custom MPFB2/Blender VRM 1.0
        ├─ Syncs live to uploaded base <video> via requestVideoFrameCallback
        └─ Exposes deterministic window.__ISL_EXPORT_API__ for frame-exact export
  └─▶ scripts/
        ├─ setup_level2.py (disk/RAM/GPU/HF_TOKEN audit, Zenodo INCLUDE lister, CTranslate2 INT8 helper)
        ├─ export_overlay.mjs (Playwright omitBackground + FFmpeg VP9-alpha / HEVC-alpha)
        └─ import_include_poses.py (Extract MediaPipe Holistic poses from local CC BY 4.0 videos)
  └─▶ extensions/chrome/ (Manifest V3 YouTube/HTML5 caption overlay + rolling dedup + live API relay)
  └─▶ ml/ (L3 Disentangled VQ-VAE + GlossToPoseTransformer scaffold + Colab notebook `ml/notebooks/train_isl_l3_colab.ipynb`)
  └─▶ tools/blender_vrm/ (Optional offline VRM 1.0 + 52 ARKit blendshape auditor & Blender helper)
  └─▶ deploy/ & .github/workflows/ci.yml (Docker Compose self-hosting + CI + tests/verify_repo.mjs)
```

## Quick Start

### 0. Environment Audit & Full Repo Check
```bash
python scripts/setup_level2.py --check
python scripts/setup_level2.py --print-commands
node tests/verify_repo.mjs
```
See [docs/UPGRADE_ROADMAP.md](docs/UPGRADE_ROADMAP.md) for the concrete **L1 → L5** progression (including when a cloud GPU / Colab is needed for L3 training).

### 1. Web Caption Box Studio (no Python required for built-in demos)
```bash
cd apps/web
npm install
npm run dev
```
Open `http://127.0.0.1:5173/` to test English, Hindi, Tamil, and Bengali samples, paste your own script or `.srt`/`.vtt`, drag/resize the PiP caption box, load an optional background video, or drop in a custom `.vrm` avatar.

#### Bundled Default Avatar (`default.vrm`)
- Ships with `apps/web/public/avatars/default.vrm` (`64.46 MB`, local copy of `Asian/Asian_F_1_Casual.vrm` from `TLTMedia/valid-vrm-avatars`, derived from Google Research **VALID**; stated **CC BY 4.0**).
- **VRM 1.0**, `30/30` finger phalanges, `12/12` critical ISL NMM blendshapes (`37/52` ARKit exact coverage).
- **Git LFS:** `.gitattributes` tracks `*.vrm`, `*.glb`, `*.pose`, `*.pt`, and `*.safetensors` via Git LFS (`git lfs install` before committing or cloning large binaries).
- **Attribution & metadata caveat:** See [apps/web/public/avatars/ATTRIBUTION.md](apps/web/public/avatars/ATTRIBUTION.md). The `.vrm` file's embedded `VRMC_vrm.meta` block still carries Blender VRM Add-on default placeholders (`name: "undefined"`, `authors: ["undefined"]`, `allowRedistribution: false`, `commercialUsage: "personalNonProfit"`, `modification: "prohibited"`), so verify with upstream or re-export updated CC BY 4.0 metadata before public or commercial redistribution.

### 2. Python Pipeline API & CLI
Create the pipeline virtualenv once (if not already present):
```powershell
# Windows (PowerShell)
python -m venv packages/pipeline/.venv
packages\pipeline\.venv\Scripts\python.exe -m pip install -e "packages/pipeline[api,dev]"
```
```bash
# macOS / Linux
python3 -m venv packages/pipeline/.venv
packages/pipeline/.venv/bin/python -m pip install -e "packages/pipeline[api,dev]"
```

Run tests and start the FastAPI pipeline at `http://127.0.0.1:8000`:
```powershell
# Windows (PowerShell)
packages\pipeline\.venv\Scripts\python.exe -m pytest packages/pipeline/tests
packages\pipeline\.venv\Scripts\isl-caption.exe serve --port 8000
```
```bash
# macOS / Linux
packages/pipeline/.venv/bin/python -m pytest packages/pipeline/tests
packages/pipeline/.venv/bin/isl-caption serve --port 8000
```

Optional extras for full ML translation across all 22 scheduled Indian languages:
```bash
packages/pipeline/.venv/bin/python -m pip install -e "packages/pipeline[indic]"
# Accept the MIT gate once on Hugging Face for ai4bharat/indictrans2-indic-en-dist-200M
# and set HF_TOKEN in your environment.
```
(On Windows PowerShell, substitute `packages\pipeline\.venv\Scripts\python.exe`.)
Without `.[indic]` or `HF_TOKEN`, the pipeline cleanly falls back to offline Unicode script detection across all 22 scheduled Indic scripts + explicit warnings in `CaptionPlan.warnings`.

### 3. Import Real CC BY 4.0 ISL Poses (`INCLUDE` / `ISL-CSLTR`)
Download starter single-category zips from `AI4Bharat/INCLUDE` (Zenodo record [`4010759`](https://zenodo.org/records/4010759), **CC BY 4.0**) instead of the full **46 files / 52.85 GB** archive:

| Starter Zip | Size |
| :--- | ---: |
| `Electronics_2of2.zip` | 785.93 MB |
| `Adjectives_8of8.zip` | 796.31 MB |
| `Days_and_Time_3of3.zip` | 813.44 MB |
| `Pronouns_2of2.zip` | 902.97 MB |
| `Greetings_2of2.zip` | 1.13 GB |
| `Seasons_1of1.zip` | 1.17 GB |

Full archive total: **46 files / 52.85 GB** (list all entries with `python scripts/setup_level2.py --list-include-files`). Download URLs follow `https://zenodo.org/records/4010759/files/<zip>?download=1`.

Extract local clips into `data/lexicon`:
```bash
python scripts/import_include_poses.py --input data/raw/include --output data/lexicon
```

### 4. Level-3 Cloud GPU Training (Google Colab)
For neural VQ-VAE + Gloss-to-Pose Transformer training on a cloud GPU (T4 / L4 / A10G), use [ml/notebooks/train_isl_l3_colab.ipynb](ml/notebooks/train_isl_l3_colab.ipynb). See [ml/README.md](ml/README.md) for architecture details and the strict `commercial` vs `research_nc` provenance wall.

### 5. Export Transparent Video Overlay (`.webm` VP9 + Alpha)
Browser `MediaRecorder` and Chromium `WebCodecs` drop alpha in practice, so transparent exports use Playwright + FFmpeg:
```bash
node scripts/export_overlay.mjs --url "http://127.0.0.1:5173/?export=1" --out exports/isl-overlay.webm --fps 30
```
On macOS, pass `--format mov` to encode Safari/iOS-compatible HEVC-with-alpha (`-tag:v hvc1`).

## Honest Status & License Guarantee
- **Zero Blender at runtime** (Blender + MPFB2 is only recommended once if authoring a bespoke VRM 1.0 with 52 ARKit blendshapes).
- **100% permissive v1 boundary** — see [docs/LICENSES_AND_DATA.md](docs/LICENSES_AND_DATA.md). Non-commercial datasets (`iSign`, `ISLTranslate`, `glosl-isl`) are intentionally excluded from v1 builds.
- **No fabricated ML claims:** Bundled procedural poses & fingerspelling frames are structural v1 baselines labeled clearly via `pose_source` so native Deaf-signer clips and CC BY 4.0 `INCLUDE`/`ISL-CSLTR` extractions can drop in seamlessly.

See [docs/DESIGN.md](docs/DESIGN.md) for the full technical design and shared `CaptionPlan` v1.0.0 schema.

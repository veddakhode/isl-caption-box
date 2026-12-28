# `isl-ml` — Level-3 Neural Training Scaffold (MIT)

> **Honest Status Notice:** This directory ships the **MIT-licensed training scaffold** only (license-provenance wall, dataset loaders, Disentangled Part-Aware VQ-VAE, Gloss/NMM-Conditioned Autoregressive Transformer, and `CaptionPlan` v1.0.0 exporter). **No pretrained neural weights and no non-commercial datasets are bundled or fabricated.**

## Temporal contract and checkpoint compatibility

New training runs use `temporal_contract: true_frames_masked_v1` in their checkpoint and provenance sidecar. Dataset `max_frames` now crops only; collation pads to the batch maximum and preserves retained lengths, source timestamps, FPS and per-part tracking masks. At default 4× downsample, 48 observed frames yield 12 latent slots, not 64; the final partial block is kept. A latent block is eligible if at least one frame tracks that part. Unobserved blocks never train codebook EMA or commitment or produce a false Stage-2 code target. Empty/untracked clips fail clearly.

Stage 2 ignores missing observations in cross-entropy without compressing aligned time positions; duration is predicted in latent observation slots, and EOS follows each part's last observed block. `generate()` stops parts and samples independently, returning aligned indices with `-1` for missing/ended parts, never fake EOS-as-code motion. `max_steps` caps individual predicted duration. `decode()` accepts `-1` and zeros those missing frames; this numeric mask is **not** a valid sign. Entirely ended output has zero time slots. Preview files have sampled, potentially nonuniform timestamps, retained but not yet used for physical-time duration training. Prefer full-rate binary `.pose` data for actual model training; previews omit face and many body landmarks. No missing-part imputation, physical-time calibration, or sign accuracy is claimed.

Landmark QC uses `landmark_contract: observed_points_v1`. Binary confidence > 0 and finite XYZ, explicit preview coordinates, or an array's fourth confidence channel determine point validity. Bare XYZ arrays conservatively treat all-zero triples as missing (a true origin without explicit confidence cannot be distinguished). Only clips with at least one observed, nondegenerate shoulder pair are normalized. The reference is a fixed clip-level median from those paired observations; individual missing coordinates remain zero placeholders, not displaced landmarks. Collation carries `(B,T,N_part)` boolean observation masks; encoders mask absent inputs and Stage-1 reconstruction/velocity losses exclude individual unobserved points (velocity requires observation at both times). Stage-2 code targets retain the existing any-observed-frame policy. Sparse previews omit many body points and all face points; neither confidence scores nor synthetic tests validate linguistic signing or true coordinate accuracy. Checkpoints predating this contract also require the explicit legacy override/retraining.

Checkpoint parameter shapes stay unchanged, but earlier learned behavior/losses cannot be considered corrected. Keep older runs untouched. Retrain both stages into a **new output directory** with reviewed data and held-out validation. Stage 2 rejects legacy Stage-1 checkpoints by default; `--allow-legacy-vqvae` is an explicit experimental-only override and records the legacy source contract.

CPU regressions use synthetic landmarks and small models. From the repository root, install the local sibling pipeline package as well as ML: `python -m pip install -e packages/pipeline -e 'ml[train,pose,dev]'`, then `python -m pytest ml/tests`. For a CPU-only Torch environment, install the CPU wheel first (as in CI).

## Architecture Overview

```text
Stage 1: DisentangledPoseVQVAE (isl_ml/vqvae.py)
  543-pt MediaPipe Holistic (T, 1629)  [body 99 | left_hand 63 | right_hand 63 | face 1404]
    -> 4 independent temporal 1D-Conv encoders / codebooks (K=512 each) / decoders
    -> Discrete aligned latent token streams (T / 4)

Stage 2: GlossToPoseTransformer (isl_ml/gloss_to_pose.py)
  [ISL gloss tokens + NMM tags]
    -> Transformer Encoder + learned duration head
    -> Causal Transformer Decoder (4 aligned codebook heads)
    -> Decoded via Stage-1 VQ-VAE -> (T, 1629) Holistic sequence

Stage 3: CaptionPlan Export (isl_ml/export_to_plan.py)
  (T, 1629) Holistic sequence
    -> CaptionPlan v1.0.0 JSON (upper_body Euler XYZ + 21x3 hand landmarks + NMM face channels)
    -> Ready for apps/web/ (Three.js + @pixiv/three-vrm) & scripts/export_overlay.mjs
```

Canonical packed `(T, 1629)` layout (`PART_ORDER = ("body", "left_hand", "right_hand", "face")`):
- `body`: 33 × 3 = 99 (`[0:99]`)
- `left_hand`: 21 × 3 = 63 (`[99:162]`)
- `right_hand`: 21 × 3 = 63 (`[162:225]`)
- `face`: 468 × 3 = 1404 (`[225:1629]`)

Binary `.pose` files store `POSE_LANDMARKS`, `FACE_LANDMARKS`, `LEFT_HAND_LANDMARKS`, and `RIGHT_HAND_LANDMARKS` in header-defined order; `isl_ml/dataset.py` resolves offsets dynamically from `pose.header.components` and re-packs into canonical order.

## Strict Track Separation (`commercial` vs `research_nc`)

Per [docs/LICENSES_AND_DATA.md](../docs/LICENSES_AND_DATA.md), `isl_ml/provenance.py` enforces a hard wall **before** any dataset is opened or checkpoint metadata is stamped:

| Track | Allowed Sources | Checkpoint `commercial_safe` |
| :--- | :--- | :--- |
| `--track commercial` | `MIT`, `Apache-2.0`, `CC0 1.0`, `CC BY 4.0`, `BSD-2/3-Clause`, `Consented-Commercial` (e.g., `AI4Bharat/INCLUDE`, `ISL-CSLTR`, consented studio captures) | `true` (verified) |
| `--track research_nc` | Adds non-commercial research corpora such as `pedroodb/glosl-isl` (`CC BY-NC 4.0`), `iSign`, `ISLTranslate` | **Always `false`** |

Every saved checkpoint writes a `<checkpoint>.meta.json` sidecar containing:
- `training_track`
- `datasets`
- `licenses`
- `commercial_safe`
- `dataset_records` & `warnings`

When `--track commercial` is active, Stage-2 training also verifies the Stage-1 VQ-VAE `.meta.json` sidecar so non-commercial tokenizers can never bleed into a commercial build.

## Installation

Core provenance/config tooling has **zero** required dependencies (Python 3.11+):

```bash
pip install -e ml
```

The optional [held-out preflight](../docs/EXPERIMENTAL_HELDOUT_PREFLIGHT.md) and [selection contract](../docs/EXPERIMENTAL_HELDOUT_SELECTION.md) use the versioned `ConsentLedger` from this repository's pipeline package. Install both **from the same checkout**, not an unrelated package from a package index. These offline helpers do not need Torch:

```bash
python -m pip install -e packages/pipeline -e ml
python -c "from isl_caption.qa_governance import ConsentLedger"
```

Without the pipeline package the gate fails closed; a license-valid manifest alone is not a held-out evaluation. To run the dependency-light held-out tests, install `ml[dev]` instead of bare `ml` and run `python -m pytest ml/tests/test_evaluation_gate.py ml/tests/test_heldout_selection.py`.

Install optional GPU / dataset packages when ready to train:

```bash
pip install -e "ml[train,pose,data,dev]"
```

## Google Colab GPU Notebook (T4 / L4 / A10G)

For turnkey cloud GPU runs, open [notebooks/train_isl_l3_colab.ipynb](notebooks/train_isl_l3_colab.ipynb) (`ml/notebooks/train_isl_l3_colab.ipynb`):

1. Select a **T4 / L4 / A10G** GPU runtime (if `torch.cuda.is_available()` is `False` or `PyTorch +cpu` is attached, use **Runtime -> Disconnect and delete runtime -> Reconnect**) and explicitly set `TRACK = "commercial"` (default) or `TRACK = "research_nc"`.
2. Install `packages/pipeline[pose]` + `ml[train,pose,data]`, run the provenance wall & dry-run checks before any download/training, and optionally pull a starter CC BY 4.0 `AI4Bharat/INCLUDE` zip.
3. **Secrets reminder:** Store any gated Hugging Face token in **Colab Secrets** under the key `HF_TOKEN` (the notebook reads it via `google.colab.userdata.get("HF_TOKEN")` without printing it) — never paste tokens directly into notebook cells or commit them.

## Compute & VRAM Planning Estimates

These are planning heuristics (not measured benchmarks):

| Stage | Approximate Scale | Precision | Batch Size / Seq | Recommended Single GPU |
| :--- | :--- | :--- | :--- | :--- |
| Stage 1 — `DisentangledPoseVQVAE` | ~18–25M params (4 codebooks, K=512) | `fp16` (`GradScaler`, default) / `bf16` | `B=32`, `T=128` | 1× T4 (16 GB, `--precision fp16`) or L4/A10G/RTX 3090/4090 (24 GB) |
| Stage 2 — `GlossToPoseTransformer` | ~30–50M params (`d_model=512`, 4E+6D) | `fp16` (`GradScaler`) / `bf16` | `B=16`, `T_latent=64` | 1× A10G / RTX 3090 / RTX 4090 (24 GB); T4 (16 GB) with `--precision fp16` and smaller batch |
| Full `glosl-isl` pretraining (126k+ clips, `research_nc`) | Same models, longer schedule | `bf16` (or `fp16` on T4) | `B=32–64`, `T=256` | 1× A100 (40/80 GB) recommended for faster epochs |

> **Turing T4 precision note:** Use `--precision fp16` on NVIDIA T4 GPUs (enabled with `GradScaler` by default in `train_vqvae`). Both trainers also check `torch.cuda.is_bf16_supported()` and automatically fall back from `bf16` to `fp16` (with `GradScaler`) when native `bf16` is unavailable.

## Usage Commands

### 1. Verify license provenance (zero GPU / zero `torch` required)

```bash
# Commercial check against local CC BY 4.0 lexicon manifest
python -m isl_ml.provenance --track commercial --manifest data/lexicon/manifest.example.json

# Dry-run Stage-1 VQ-VAE config + exact analytical parameter counts
python -m isl_ml.vqvae --dry-run

# Dry-run Stage-1 trainer (module or script `isl-ml-train-vqvae`) with provenance wall
python -m isl_ml.train_vqvae --track commercial --data data/lexicon/manifest.example.json --out runs/comm_vqvae.pt --dry-run

# Dry-run Stage-2 Transformer config + VRAM plan (no weights written)
python -m isl_ml.gloss_to_pose --track commercial --data data/lexicon/manifest.example.json --out runs/comm_g2p.pt --dry-run
```

### 2. Commercial track (`AI4Bharat/INCLUDE`, `ISL-CSLTR`, or consented studio captures)

After importing CC BY 4.0 videos via `scripts/import_include_poses.py` into `data/lexicon/manifest.json`:

```bash
# Stage 1: train DisentangledPoseVQVAE -> writes runs/comm_vqvae.pt + runs/comm_vqvae.pt.meta.json
# (also available as console script: `isl-ml-train-vqvae`)
python -m isl_ml.train_vqvae \
  --track commercial \
  --data data/lexicon/manifest.json \
  --out runs/comm_vqvae.pt \
  --epochs 30 \
  --batch-size 16 \
  --precision fp16

# Stage 2: train GlossToPoseTransformer against the commercial-safe Stage-1 checkpoint
# (on Turing T4, use --precision fp16; automatic bf16 -> fp16 fallback with GradScaler is also built in)
python -m isl_ml.gloss_to_pose \
  --track commercial \
  --data data/lexicon/manifest.json \
  --vqvae-checkpoint runs/comm_vqvae.pt \
  --out runs/comm_g2p.pt \
  --epochs 60 \
  --batch-size 16 \
  --precision fp16
```

### 3. Research-only track (`pedroodb/glosl-isl`, `CC BY-NC 4.0`)

> **WARNING:** Do **not** deploy, ship, or mix `research_nc` checkpoints into commercial products.

```bash
# Explicitly verify research_nc dry-run (stamps commercial_safe=false)
python -m isl_ml.gloss_to_pose \
  --track research_nc \
  --data datasets/glosl-isl \
  --data-source glosl-isl \
  --out runs/research_glosl_g2p.pt \
  --dry-run

# Train Stage-1 VQ-VAE after downloading shards locally under research_nc via isl_ml.dataset.download_glosl_isl_shards(..., track="research_nc")
python -m isl_ml.train_vqvae \
  --track research_nc \
  --data datasets/glosl-isl \
  --data-source glosl-isl \
  --out runs/research_glosl_vqvae.pt \
  --epochs 30 \
  --batch-size 32 \
  --precision fp16

# Train Stage-2 GlossToPoseTransformer (use --precision bf16 on Ampere/Hopper A10G/A100, or --precision fp16 on T4)
python -m isl_ml.gloss_to_pose \
  --track research_nc \
  --data datasets/glosl-isl \
  --data-source glosl-isl \
  --vqvae-checkpoint runs/research_glosl_vqvae.pt \
  --out runs/research_glosl_g2p.pt \
  --epochs 30 \
  --batch-size 32 \
  --precision fp16
```

### 4. Export decoded `(T, 1629)` sequences to `CaptionPlan` v1.0.0 JSON

```bash
python -m isl_ml.export_to_plan \
  --input runs/decoded_seq.npz \
  --output runs/demo_plan.json \
  --fps 30 \
  --gloss HELLO WELCOME \
  --nmm neutral \
  --provenance-meta runs/comm_g2p.pt.meta.json
```

The resulting JSON conforms to `CaptionPlan` v1.0.0 (`apps/web/` and `scripts/export_overlay.mjs`). If `--provenance-meta` points to a `research_nc` (`commercial_safe: false`) checkpoint, an explicit non-commercial warning is injected into `warnings`.

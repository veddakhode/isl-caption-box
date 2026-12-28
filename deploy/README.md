# Self-Hosting with Docker Compose

Run the `isl-caption-box` web studio and FastAPI planning pipeline together in one command.

## Quick Start (Baseline Mode — Fast & Light)

From the repository root:

```bash
mkdir -p data/models
docker compose -f deploy/docker-compose.yml up --build
```

Then open:

- Web Studio: `http://localhost:8080`
- Pipeline API Health (proxied via Nginx): `http://localhost:8080/api/health`
- Direct loopback API Health: `http://127.0.0.1:8000/api/health`
- Nginx Health: `http://localhost:8080/healthz`

Baseline mode (`INSTALL_INDIC=0`) uses offline Unicode script detection across all 22 scheduled Indian languages plus the procedural baseline (and any CC BY 4.0 `manifest.json` + `.pose` files placed in `data/lexicon/`). No Hugging Face token is required.

Both services publish loopback-only by default. The CLI refuses a non-loopback listener unless explicitly given `--allow-isolated-network-bind`. The pipeline image uses this flag solely to communicate with its web proxy on the isolated Compose network. The flag does not authenticate users, authorize public deployment, or restrict Docker host-port publishing; keep both published addresses on `127.0.0.1`. Do not expose the stack through a public bind, tunnel, or public reverse proxy without separate account authentication and a security/privacy review. Override the published web port with `WEB_PORT`:

```bash
WEB_PORT=3000 docker compose -f deploy/docker-compose.yml up --build
```

For non-default ports/origins, define exact `ISL_ALLOWED_ORIGINS` (e.g. `http://localhost:9090`) and, if needed, exact `ISL_ALLOWED_HOSTS`. The browser uses same-origin session/WS endpoints. Do not enable broad wildcards. For a Chrome extension, configure its installed exact extension origin if required. See [local streaming isolation and limits](../docs/LEVEL4_STREAMING.md).

## Optional Full ML Translation (`INSTALL_INDIC=1`)

To include IndicTrans2 + IndicLID dependencies (`packages/pipeline[api,indic,pose]`):

1. Accept the MIT access gate on Hugging Face for `ai4bharat/indictrans2-indic-en-dist-200M`.
2. Export `HF_TOKEN` in your shell (or place it in an untracked `.env` file — never commit secrets to Git):

```bash
export HF_TOKEN="your_hf_token_here"
INSTALL_INDIC=1 docker compose -f deploy/docker-compose.yml up --build
```

Downloaded model weights are cached in the persistent `hf-cache` Docker volume. Optional local offline weights can be placed in `data/models/` (mounted read-only at `/app/data/models`).

## Lexicon Mounts

`data/lexicon/` is mounted read-only at `/app/data/lexicon`. The pipeline service starts with `--lexicon /app/data/lexicon/manifest.json`:

- If `manifest.json` is absent, the API cleanly logs a warning and uses the built-in procedural baseline.
- Drop reviewed CC BY 4.0 captures and `manifest.json` into `data/lexicon/` and restart `pipeline`. For explicit consented/custom records, provide the operator's real consent ledger using a private read-only mount plus `ISL_CONSENT_LEDGER`; strict mode also blocks legacy captures without a known signer/version. Do not bake private consent records into an image or commit them.
- Both the web image and Vite builds have an explicit release-safe public directory, excluding the historical disputed VRM. Built-in articulated preview is the default (not native-validated). The original repository asset remains untouched.

## Explicit local avatar (optional)

Only after independently confirming the model's rights (including commercial/export rights if applicable), provide your own self-contained GLB VRM, maximum 100 MiB and 8 MiB JSON chunk. Use a file-picker in the studio for local preview, or the optional read-only single-file mount:

```bash
ISL_LOCAL_AVATAR_FILE=/absolute/path/to/reviewed.vrm docker compose -f deploy/docker-compose.yml -f deploy/docker-compose.local-avatar.yml up --build
```

Open `http://localhost:8080/?avatar=local` (or use Avatar tab → Use locally mounted, rights-reviewed VRM). For export mode explicitly add `?export=1&avatar=local`. No arbitrary URLs or external buffers/textures are loaded. The mount is not part of the image and is not broadly CORS-enabled. This opt-in does not verify legal rights. A failed selection displays a labeled built-in fallback but prevents successful export until the operator returns to built-in or loads a valid selected model. Capture waits for an actual rendered selected rig and rejects lost WebGL context or load failure. No public deployment or validated signing accuracy is implied.

## Staging verification

For the known-capture smoke, first hydrate just the existing test pose with `git lfs pull --include="data/lexicon/poses/include/second_mvi_5056.pose" --exclude=""` (not the historical VRM). After the baseline stack is up, run `python -m pip install websockets` then `python tests/smoke_deployment.py --require-nginx`. For actual browser capture smoke, from `apps/web` run `npm ci`, `npm install --no-save --package-lock=false playwright`, `npx playwright install chromium`, then `node tests/test_capture_readiness.mjs`. GitHub CI repeats a clean Docker staging and capture check. The fixtures use only local, synthetic captions; no disputed VRM is loaded.

## RAM & Disk Guide

| Profile | `INSTALL_INDIC` | Docker Images (approx.) | Persistent Model Cache | Runtime RAM (approx.) |
| :--- | :--- | :--- | :--- | :--- |
| Baseline (offline script ID + lexicon) | `0` (default) | ~350–500 MB | 0 MB | 256–512 MB |
| Full IndicTrans2 + IndicLID (CPU) | `1` | ~3–5 GB | ~1.5–2 GB (`hf-cache`) | 2.5–4 GB peak |

> Note: Transparent VP9-alpha `.webm` / HEVC-alpha `.mov` overlay rendering runs via Playwright + FFmpeg (`scripts/export_overlay.mjs`) on the host CLI rather than inside the Nginx container.

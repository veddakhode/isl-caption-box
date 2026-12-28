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

Both services publish loopback-only by default. Do not change this to a public bind without separate account authentication and a security/privacy review. Override the published web port with `WEB_PORT`:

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
- The Docker image does not yet bundle the default VRM avatar (embedded license metadata requires resolution). The built-in signer can preview motion. Real VRM, native validation and production rights remain separate release gates.

## RAM & Disk Guide

| Profile | `INSTALL_INDIC` | Docker Images (approx.) | Persistent Model Cache | Runtime RAM (approx.) |
| :--- | :--- | :--- | :--- | :--- |
| Baseline (offline script ID + lexicon) | `0` (default) | ~350–500 MB | 0 MB | 256–512 MB |
| Full IndicTrans2 + IndicLID (CPU) | `1` | ~3–5 GB | ~1.5–2 GB (`hf-cache`) | 2.5–4 GB peak |

> Note: Transparent VP9-alpha `.webm` / HEVC-alpha `.mov` overlay rendering runs via Playwright + FFmpeg (`scripts/export_overlay.mjs`) on the host CLI rather than inside the Nginx container.

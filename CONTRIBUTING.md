# Contributing to `isl-caption-box`

Thank you for helping build open, accessible, commercially safe Indian Sign Language tooling!

## Non-Negotiable Ground Rules

1. **Strict License Firewall (`commercial` Track):**
   - Only contribute code, avatars, and pose/video assets under **MIT, Apache-2.0, CC0 1.0, CC BY 4.0, BSD-2/3-Clause, or explicit Consented-Commercial** terms.
   - **Never** mix non-commercial (`CC BY-NC*` such as `iSign`, `ISLTranslate`, `glosl-isl`, `ISL-Fingerspelling`), copyleft (`GPL/LGPL/AGPL`), or unlicensed/unattributed datasets into the commercial pipeline or main branch. See [docs/LICENSES_AND_DATA.md](docs/LICENSES_AND_DATA.md).
2. **Signed Consent & Revocation:**
   - Any human signer recording or extracted `.pose` clip must carry verifiable consent metadata compatible with `packages/pipeline/isl_caption/qa_governance.py` (`ConsentLedger`).
3. **No Fabricated Claims or Weights:**
   - Do not commit dummy model weights, synthetic benchmark scores, or unverified Deaf-interpreter QA ratings. Label structural scaffolds and fallbacks explicitly (`pose_source`, `translation_backend`, `status="scaffold_unverified"`).
4. **No Secrets:**
   - Never commit `.env` files, API keys, or Hugging Face tokens (`HF_TOKEN`). Store tokens in environment variables or Colab Secrets only.
5. **Respect & Accessibility for Deaf/HoH Communities:**
   - ISL is a distinct visual language with its own grammar (SOV ordering, two-handed fingerspelling, non-manual markers, spatial indexing) — not word-for-word English/Hindi signed verbatim. Feedback from native Deaf ISL signers and Certified Deaf Interpreters (CDIs) takes priority on linguistic decisions.

## Local Development Setup

```bash
# 1. Enable Git LFS for *.vrm, *.glb, *.pose, *.pt, *.safetensors
git lfs install

# 2. Install Python pipeline + dev tools
python -m venv packages/pipeline/.venv
packages/pipeline/.venv/bin/python -m pip install -e "packages/pipeline[api,dev]"

# 3. Install Web Studio
cd apps/web && npm install
```
*(On Windows PowerShell, use `packages\pipeline\.venv\Scripts\python.exe`.)*

## Required Verification Before Opening a PR

Run all checks that apply to your change and paste the exact output summary into the PR description:

```bash
# Python pipeline (L1–L5 unit & API tests)
packages/pipeline/.venv/bin/python -m pytest packages/pipeline/tests

# Repository integrity & JSON schema checks
node tests/verify_repo.mjs

# Web studio typecheck + production bundle
cd apps/web && npm run build

# Chrome extension JS syntax
node --check extensions/chrome/background.js
node --check extensions/chrome/content.js
node --check extensions/chrome/popup.js

# Streaming pipe script syntax
node --check scripts/stream_overlay.mjs

# Optional Level-5 governance audit (when touching manifests/lexicon)
packages/pipeline/.venv/bin/python scripts/export_l5_qa_report.py --manifest data/lexicon/manifest.json --require-commercial --dry-run
```

## Pull Request Guidelines
- Keep PRs focused on a single feature, fix, or doc update.
- Use [Conventional Commits](https://www.conventionalcommits.org/) (`feat:`, `fix:`, `docs:`, `test:`, `chore:`).
- Update relevant docs (`docs/`, `ml/README.md`, or `CHANGELOG.md`) whenever schemas, CLI flags, or API endpoints change.

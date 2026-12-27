# Security, Privacy & Signer-Consent Policy

## Supported Versions

Only the latest commit on the default branch receives security fixes and license-audit updates.

## Reporting a Vulnerability

Please **do not** open public issues for security vulnerabilities, leaked credentials, or privacy concerns involving signer likenesses. Use **GitHub Private Vulnerability Reporting** (Security Advisories) on the repository host to report:

- Remote code execution, XSS, or origin-validation bypasses in `apps/web` (`postMessage` handler) or `extensions/chrome`.
- API / WebSocket denial-of-service or path-traversal flaws in `packages/pipeline/isl_caption/api.py`.
- License-provenance bypasses allowing `research_nc` / GPL / unconsented assets into `--track commercial`.
- Accidental credential exposure (e.g., `HF_TOKEN`, API keys).

## Credential & Token Hygiene

- Never paste or commit `HF_TOKEN`, cloud keys, or `.env` files into code, issues, logs, or Colab notebook cells.
- On Google Colab, store tokens exclusively in **Colab Secrets** (`HF_TOKEN`).
- If a token is ever pasted into a log or terminal screenshot, revoke and rotate it immediately at `https://huggingface.co/settings/tokens`.

## Signer Consent Revocation & Data Takedown

Human sign-language recordings are biometric and likeness data. If a signer withdraws consent for any clip included in a lexicon or training manifest:

1. Record the revocation immediately in the `ConsentLedger` (`packages/pipeline/isl_caption/qa_governance.py`) with `status="revoked"` and UTC `revoked_at`.
2. Re-run `scripts/export_l5_qa_report.py --manifest <path> --consent-ledger <ledger.json> --require-commercial` — the audit fails closed and flags every affected entry unusable.
3. Remove revoked `.pose`/video assets and invalidate derived checkpoints whose provenance metadata references those clips.

## High-Stakes Safety Notice

Automated ISL captions emitted by `isl-caption-box` are **assistive software** and must not be relied upon without human **Certified Deaf Interpreter (CDI)** review in medical, legal, emergency, or critical financial situations. `isl_caption.qa_governance.detect_high_stakes_domain()` flags these domains automatically.

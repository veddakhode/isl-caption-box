## Summary
Describe what changed and why.

## Type of Change
- [ ] Bug fix (`fix:`)
- [ ] Feature (`feat:`)
- [ ] Documentation (`docs:`)
- [ ] Tests (`test:`)
- [ ] Maintenance / CI (`chore:`)

## Checklist
- [ ] **Commercial-safe license wall:** No `CC BY-NC*`, `GPL/LGPL/AGPL`, or unlicensed datasets/assets added to the `commercial` track.
- [ ] **No secrets:** No `HF_TOKEN`, API keys, or `.env` files included.
- [ ] **Honest claims:** No fabricated weights, accuracy numbers, or QA scores.
- [ ] **Consent / provenance:** Any new clips or manifests pass `scripts/export_l5_qa_report.py --require-commercial`.
- [ ] **Tests & build verified** (paste exact results below):
  - [ ] `pytest packages/pipeline/tests`
  - [ ] `node tests/verify_repo.mjs`
  - [ ] `cd apps/web && npm run build`
  - [ ] `node --check` on touched JS/MJS files

## Verification Output
```text
Paste exact command outputs here.
```

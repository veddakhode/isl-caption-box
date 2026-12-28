# Experimental held-out selection contract v1 — optional offline API

Exact base PR #15: `2be0003d1cfdcc5db9008926306b32325acbed2d`. Additive reference module only. Existing trainer CLI, application, dataset loader and consent/provenance semantics are unchanged.

**Legacy warning:** a license-valid manifest or successful training run is not held-out evaluation. The existing trainers accept merged manifests and build vocabularies from supplied rows. Do not call a legacy run signer-independent or held-out, and do not give a merged manifest to the existing trainers. This contract does not activate itself automatically or prove a model was trained on its output.

## Dependency-light contract
`isl_ml.heldout_selection` calls the optional preflight gate itself; it never accepts an edited caller-supplied gate report. It binds the exact manifest and consent ledger bytes, per-partition row membership and complete canonical selected-row metadata (including expected artifact hashes), deterministic train-only vocabulary, and gate/schema version into a frozen plan with SHA-256. Row order and even whitespace changes in source inputs cause old plan rejection. All three partitions must be disjoint, nonempty, exhaustive and agree with the reviewed official split. Missing signer/provenance/consent, source/recording/content duplicate leakage or changed artifact bytes deny all selection roles.

Three separate access methods return immutable objects containing only that partition's indices and canonical entry JSON bytes; each re-runs the gate and verifies the complete plan commitment. Each selection shares the frozen vocabulary, built from sorted unique training glosses only, with the existing four specials in order. Unknown glosses and reserved tokens used as glosses fail closed. `as_manifest()` returns a fresh mutable working copy; edits or reserialization do not preserve the original commitment. It is not a trainer input by itself. No method loads pose tensors or invokes training.

```python
from isl_ml.heldout_selection import (
    build_heldout_plan, open_train_selection, open_validation_selection,
    open_final_test_selection, FinalTestAuthorization,
)
plan = build_heldout_plan(manifest_path, private_consent_ledger_path)
train = open_train_selection(plan, manifest_path, private_consent_ledger_path)
# Only train.as_manifest()["entries"] and train.vocabulary.tokens for fitting.
validation = open_validation_selection(
    plan, manifest_path, private_consent_ledger_path, purpose="model_selection"
)
# Validation selects configuration/model only, never fit weights or vocab.
# Only after separately freezing and verifying final checkpoint and config:
finalization = FinalTestAuthorization(
    plan.plan_sha256, final_checkpoint_sha256, selection_config_sha256,
    reviewed_finalization_id
)
test = open_final_test_selection(
    plan, manifest_path, private_consent_ledger_path,
    purpose="final_evaluation", authorization=finalization
)
```

Test purpose is explicit; it requires a finalization assertion bound to the plan and syntactically valid SHA-256 of checkpoint and fixed selection configuration plus a reviewed finalization ID. It does **not** verify checkpoint contents or review authorization authenticity, nor lock a test to one use across runs. Future evaluator must independently hash the actual checkpoint/config, validate finalization approval, and use a durable protected experiment registry to prevent repeated/adaptive test access. The role-specific API is a correctness contract, not security isolation from callers who can directly read the source manifest or invoke private functions.

## Integration prerequisites
- Route an explicit opt-in trainer through the selected train snapshot only. Require reviewed immutable, private input storage; gate hashes current files immediately before each selection but does not create a byte-level immutable filesystem snapshot. Preserve relative artifact resolution at the original manifest root. Do not publish private records, signer IDs or consent ledger.
- Vocabulary passed to actual loader/model must be built from frozen train tokens in the exact order. The current mutable GlossVocab can be initialized from those tokens; a future strict loader must ensure it cannot extend or reorder them. Use role-specific loader and metric policy; validation/test never affect fitting, feature normalization, oversampling, vocabulary or checkpoint selection (test never selects any configuration). Audit full training loop and checkpoint provenance before claiming enforcement.
- Keep plan commitment, selection commitment, artifact hashes, vocabulary, model seed/config/checkpoint digest, evidence and run/consent checks. Recheck revocation and derivative handling before each new use. The gate is a metadata consistency and local-byte check; it cannot independently establish claimed consent, signer identity, source SHA-256 truth or semantic quality. Do not invent missing source identities, consent or signer grouping.
- Final held-out evaluation requires actual signer-independent/recording-independent approved evidence and native Deaf ISL validation. Reconstruction loss alone is not language accuracy.
- Existing trainer commands are legacy unless explicitly integrated with and audited against this contract. No behavioral changes are made without Torch/runtime validation.

## Tests
```sh
PYTHONPATH=ml:packages/pipeline python -m pytest -q \
  ml/tests/test_heldout_selection.py ml/tests/test_evaluation_gate.py \
  packages/pipeline/tests/test_level5_qa_governance.py
```
99 passed: 29 new contract tests, 61 existing synthetic preflight tests, and 9 existing governance tests. Includes frozen plan/vocab, train-only and separate role snapshots, rejection of unknown/reserved tokens, changed consent/manifest/order/artifact, forged plans, invalid finalization, purpose violations, and deterministic commitments. A constructor-only synthetic test verifies selected subsets and frozen token order against existing LexiconManifestDataset; it never calls `dataset[i]` or decodes a pose. All local test bytes are invented stubs. Torch unavailable; no actual training, dataset/pose processing, model/checkpoint access, or native signer validation attempted.

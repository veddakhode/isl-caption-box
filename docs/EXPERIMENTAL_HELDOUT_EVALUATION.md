# Experimental opt-in Stage-1 held-out reconstruction evaluation

This is a separate **Stage-1 numerical reconstruction** evaluator, not
an end-to-end sign generator, native-language or signer-generalization score.
It never optimizes a model, evaluates only one explicitly selected non-training
role per invocation, and does not integrate model selection or final-test
single-use enforcement. Stage 2 has a separate experimental [teacher-forced evaluator](EXPERIMENTAL_HELDOUT_STAGE2_EVALUATION.md)
requiring newly bound tokenizer bytes; do not substitute a different tokenizer
or retrofit legacy checkpoints.

Prepare a separately reviewed immutable config JSON, with exact fields:

```json
{
  "schema_version": "heldout_stage1_eval_v1",
  "metric_contract": "observed_normalized_coordinate_errors_v1",
  "plan_sha256": "<actual reviewed heldout plan SHA-256>",
  "checkpoint_sha256": "<actual Stage-1 checkpoint SHA-256>",
  "sidecar_sha256": "<actual Stage-1 sidecar SHA-256>",
  "role": "validation",
  "max_frames": 128
}
```

The config's exact byte digest must be independently reviewed and supplied
to the evaluator. Accepted role is validation or test only. For test, provide
separate reviewed final-test authorization containing exactly
`plan_sha256`, `final_checkpoint_sha256`, `selection_config_sha256`, and
`finalization_id`. These must match the frozen plan, checkpoint bytes and
config digest. Authorization is a declared external review reference, not
authenticated legal consent or verification of approver authority. A durable
reviewed experiment registry must prevent repeated or adaptive final-test
access; this standalone evaluator does not provide that registry.

```sh
python -m isl_ml.heldout_evaluation --manifest /private/manifest.json \
  --consent-ledger /private/ledger.json --checkpoint /private/stage1.pt \
  --config /private/eval.json --expected-config-sha256 <reviewed digest> --dry-run
```

For the test role, additionally use `--final-authorization /private/review.json`
only after the external review has approved the exact run. Without
`--dry-run`, the evaluator loads the actual Stage-1 weights via
`weights_only=True`, checks matching train selection and model config in
payload and sidecar, uses CPU FP32 batch size one, `model.eval()`, frozen
parameters and inference mode. It checks the declared consent and frozen
artifact bytes before selection and again before emitting scores. Preflight
hashes all partitions' artifacts for integrity, but tensor decoding is
limited to the requested role. The loader never falls back to preview files,
never extends train vocab, and refuses clips exceeding the frozen frame
limit rather than cropping them. Private immutable input storage is still
required: checks do not constitute an atomic snapshot or concurrent access
control.

Reports are aggregate only: per-part and global observed-coordinate MAE/RMSE
in **normalized** pose space, exact observed-coordinate denominators and
scored row count. No observations for a part yields null, not zero. Dry-run
reports no score. No local report/checkpoint file is created by evaluation;
the caller must store approved output privately. No claim of native
comprehension, signer independence, semantic accuracy, real-world efficacy
or commercial rights follows from these metrics or a passing gate.

The Stage-1 training commitment and frozen evaluation config bind the
checkpoint bytes and model config, but they do not independently establish
that prior model/optimizer hyperparameters were selected without leakage,
or authenticate training history. Independent review before validation/model
selection and final-test authorization is required. Current approved
engineering evidence is synthetic only; do not evaluate denied historical
data or launch production.

Tests include strict config/checkpoint/sidecar hash mismatches, role
selection, final authorization, train vocab preservation, artifact mutation,
and a Torch+pose-format CPU canary with synthetic Stage-1 fitting followed
by actual reconstruction on each separately selected non-training role.
Torch/pose-format unavailable locally; the canary is for Torch-enabled CI,
not a locally measured numerical result.

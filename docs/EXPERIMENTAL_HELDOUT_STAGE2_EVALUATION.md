# Experimental opt-in Stage-2 teacher-forced evaluation

This separately evaluates held-out **latent-code prediction when the decoder is
given the reference prefix** and latent-slot duration. It does not measure
autoregressive generation, native-language accuracy, comprehension, signer
generalization, efficacy, or commercial suitability.

New opt-in Stage-2 training records the exact Stage-1 tokenizer checkpoint and
sidecar SHA-256 in both Stage-2 payload and sidecar. The Stage-1 payload config
must match its sidecar; both tokenizer digests are rechecked after loading and
before saving. Existing Stage-2 checkpoints without this binding are denied
for this evaluator; do not retrofit them by adding a sidecar or substituting
an equivalent architecture. Retrain only on authorized reviewed training data
in a new output path. Legacy route remains explicitly unbound.

Prepare an independently reviewed immutable JSON config containing exactly:

```json
{
  "schema_version": "heldout_stage2_eval_v1",
  "metric_contract": "observed_teacher_forced_code_errors_v1",
  "plan_sha256": "<reviewed heldout plan SHA-256>",
  "checkpoint_sha256": "<actual Stage-2 checkpoint SHA-256>",
  "sidecar_sha256": "<actual Stage-2 sidecar SHA-256>",
  "tokenizer_checkpoint_sha256": "<actual bound Stage-1 checkpoint SHA-256>",
  "tokenizer_sidecar_sha256": "<actual bound Stage-1 sidecar SHA-256>",
  "role": "validation",
  "max_frames": 128
}
```

The config digest binds both checkpoints and sidecars. Both stages' training
selection commitments must match the reconstructed train partition and frozen
vocab, both sidecar model configurations must match their payloads, and the
Stage-2 payload and sidecar must agree on exact tokenizer binding. The Stage-2
payload also has to match the tokenizer configuration, temporal and landmark
contracts, and frozen gloss vocabulary. No real data or checkpoint was used
when developing this boundary.

```sh
python -m isl_ml.heldout_stage2_evaluation --manifest /private/manifest.json \
  --consent-ledger /private/ledger.json --checkpoint /private/stage2.pt \
  --tokenizer-checkpoint /private/stage1.pt --config /private/eval2.json \
  --expected-config-sha256 <reviewed exact digest> --dry-run
```

For the test role, additionally supply `--final-authorization` after external
review. Same authorization schema as Stage 1: `plan_sha256`,
`final_checkpoint_sha256` (Stage-2 SHA), `selection_config_sha256` (binds both
tokenizer digests), `finalization_id`. Validation rejects final authorization.
A separate durable single-use registry and authentic reviewer authorization
are still required; the declared finalization ID is not self-authenticating.

Preflight hashes all partitions' artifacts for integrity but decodes only the
selected validation or final-test role during scoring; no train tensors or
other-role tensors are loaded by the evaluator. Only binary poses, no preview
fallback, no cropping, no frozen vocab additions. Assumes private immutable
input storage; checks are not an atomic snapshot. Both model weights are loaded
with `weights_only=True` after the digest/role checks; CPU FP32 single-clip
inference, both modules in eval mode, parameters frozen, no optimizer, no
EMA update. Frozen evidence and declared consent rechecked before reporting.

Metrics: observed-code cross-entropy in nats and top-1 accuracy, globally
count-weighted and per-part, with explicit observed and correct target counts.
PAD/BOS/EOS are excluded from this metric even though training loss may count
EOS. Teacher-forced exposed code targets are cross-checked against the frozen
tokenizer's actual aligned observed code labels. Missing parts have null metrics.
Latent-slot duration MAE is separate, in slots not physical seconds. All
reported metrics are aggregate only. Nonfinite observed values or mismatching
target alignment deny output. Dry-run does not decode poses, load weights,
or emit metrics. No native-language claim or production release follows.

Local synthetic tests exercise commitment mutations, role separation, final
authorization, incompatible/rebound tokenizer and dry-run behavior. A
Torch/pose-format CPU canary trains both stages on four invented rows and
scores only the separately selected held-out roles, verifies zero optimizer
construction during evaluation and exact immutable checkpoint bytes, and
rejects a substituted tokenizer even with its own refrozen digest. The
Torch runtime is not installed locally; actual optimization/scoring canary
requires remote Torch-enabled CI before any real use.

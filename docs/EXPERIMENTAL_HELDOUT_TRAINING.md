# Experimental opt-in train-only trainer boundary

Both training CLI entry points accept a private reviewed manifest via existing
`--data` plus BOTH `--heldout-consent-ledger` and
`--heldout-plan-sha256`. Freeze the plan with the existing
`build_heldout_plan(manifest_path, ledger_path)` API and independently review
it before passing its digest. Flags are optional for compatibility, but
omitting both is explicitly legacy, without held-out enforcement. Supplying
only one, changing the plan, research track, max-samples, or legacy Stage-1
override fails closed. No training authorization is implied by a successful
gate. A dry-run with both flags performs the same metadata and artifact
preflight without PyTorch, decoding pose data, or writing checkpoints.

Preflight rehashes all partitions' artifact bytes for integrity; only the
train role is exposed as the fitting dataset. Vocab is the immutable sorted
train-only token list. Actual loader decodes selected binary train poses
only, validates each selected pose hash before decoding, and never falls
back to a preview or silently skips a missing file. Source/signer/consent
attestation remains externally reviewed. Preserve private immutable input
storage and prevent concurrent writes; hash-before-open is not an atomic
snapshot nor a security sandbox. Reconcile any consent withdrawal before
further use and derivative checkpoint retention/release. The existing
max-frames cropping policy remains; independently QC duration and suitability.

For opt-in runs, torch seed 20261229 is set, new output paths are required
(check before training and again before saving; concurrent writers still
require isolated output storage), the checkpoint and sidecar record the
train selection's manifest, ledger, plan and partition commitments and
vocabulary, and the sidecar hashes the checkpoint. Stage 2 requires Stage 1
sidecar and weights payload commitments to match the exact current training
selection and checks checkpoint bytes against the sidecar digest. This is
integrity consistency, not authenticated proof of how weights were trained
or a guarantee of deterministic hardware operations. The plan commitment does not freeze optimizer/model hyperparameters or a
checkpoint-selection protocol; those must be separately reviewed and bound
before final evaluation. No held-out validation or final-test scoring is integrated; no held-out performance claim, native
comprehension claim, commercial release or real-world training authorization.

Local synthetic tests exercise both real CLI dry-run branches, rejection before
runtime, actual inherited decoder call paths (stubbed decoder for invented
bytes), immutable vocabulary, changed artifact and mismatch denials. Actual
GPU/CPU optimization and checkpoint round trip require the full Torch-enabled
CI and independent review before any real use.

"""Opt-in Stage-1 held-out reconstruction evaluation (CPU, no fitting).

Requires private, reviewed immutable source/input storage; digest and declared
consent checks are not evidence of identity, rights, or review authorization.
This role boundary is a correctness contract, not a security sandbox.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
import re
from pathlib import Path

from .dataset import LexiconManifestDataset, PART_ORDER, collate_holistic_batch
from .evaluation_gate import _check_artifact, _read_json
from .heldout_selection import (
    FinalTestAuthorization, HeldoutSelectionError, build_heldout_plan,
    open_validation_selection, open_final_test_selection,
)
from .heldout_training import _TrainingVocabulary, checkpoint_sha256
from .vqvae import VQVAEConfig, build_disentangled_vqvae


CONFIG_VERSION = "heldout_stage1_eval_v1"
METRIC_VERSION = "observed_normalized_coordinate_errors_v1"
CLAIM_LIMIT = (
    "Stage-1 held-out normalized-coordinate reconstruction only; no gloss-to-sign "
    "generation, native-language accuracy, comprehension, efficacy, legal rights, "
    "or final-test single-use guarantee."
)
_CONFIG_KEYS = {
    "schema_version", "metric_contract", "plan_sha256", "checkpoint_sha256",
    "sidecar_sha256", "role", "max_frames",
}
_AUTH_KEYS = {
    "plan_sha256", "final_checkpoint_sha256",
    "selection_config_sha256", "finalization_id",
}


def _sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _require(condition, reason):
    if not condition:
        raise HeldoutSelectionError(reason)


class HeldoutEvaluationDataset(LexiconManifestDataset):
    """Decode exactly the requested non-training partition, never previews."""

    def __init__(self, manifest_path, selection, *, max_frames):
        self.base_dir = Path(manifest_path).parent.resolve()
        self.max_frames = None  # Preserve full clip; refuse excess instead of cropping.
        self.limit = max_frames
        self.vocab = _TrainingVocabulary(selection.vocabulary)
        items = []
        for entry in selection.as_manifest()["entries"]:
            path = self.base_dir / entry["pose_path"]
            _require(not entry.get("example_only") and entry["official_split"] == selection.role
                     and selection.role in ("validation", "test") and path.suffix.lower() == ".pose",
                     "invalid held-out evaluation row")
            items.append({
                "id": entry["id"], "dataset": entry["source_dataset"],
                "license": entry["license"], "commercial_safe": entry["commercial_safe"],
                "gloss": entry["gloss"].strip().upper(),
                "nmm_default": list(entry.get("nmm_default") or ["neutral"]),
                "fps": float(entry.get("fps") or 30.0), "path": path,
                "rel": entry["pose_path"], "sha256": entry["pose_sha256"],
            })
        self.items = tuple(items)

    def __getitem__(self, idx):
        item = self.items[idx]
        _require(not _check_artifact(self.base_dir, item["rel"], item["sha256"]),
                 "evaluation artifact changed since selection")
        sample = super().__getitem__(idx)
        _require(sample.num_frames <= self.limit, "evaluation clip exceeds frozen max_frames")
        return sample


def prepare_selection(args, *, config_version, metric_version, extra_keys=(), claim_limit):
    """Validate one frozen role and return only its held-out selection."""
    config, config_sha = _read_json(args.config)
    _require(_sha(args.expected_config_sha256) and config_sha == args.expected_config_sha256,
             "evaluation config commitment changed")
    _require(isinstance(config, dict) and set(config) == _CONFIG_KEYS | set(extra_keys)
             and config["schema_version"] == config_version
             and config["metric_contract"] == metric_version
             and all(_sha(config[x]) for x in ("plan_sha256", "checkpoint_sha256", "sidecar_sha256", *extra_keys))
             and config["role"] in ("validation", "test")
             and type(config["max_frames"]) is int and 1 <= config["max_frames"] <= 4096,
             "invalid frozen evaluation config")

    plan = build_heldout_plan(args.manifest, args.consent_ledger)
    _require(plan.plan_sha256 == config["plan_sha256"], "evaluation plan commitment changed")
    if config["role"] == "validation":
        _require(args.final_authorization is None, "final authorization only valid for test")
        selection = open_validation_selection(plan, args.manifest, args.consent_ledger,
                                              purpose="model_selection")
    else:
        _require(args.final_authorization is not None, "explicit final-test authorization required")
        auth, _ = _read_json(args.final_authorization)
        _require(isinstance(auth, dict) and set(auth) == _AUTH_KEYS
                 and auth["plan_sha256"] == plan.plan_sha256
                 and auth["final_checkpoint_sha256"] == config["checkpoint_sha256"]
                 and auth["selection_config_sha256"] == config_sha,
                 "final-test authorization does not match frozen evaluation")
        selection = open_final_test_selection(
            plan, args.manifest, args.consent_ledger, purpose="final_evaluation",
            authorization=FinalTestAuthorization(**auth),
        )

    # Rebuild expected train commitment independently of checkpoint metadata.
    train = next(c for c in plan.partition_commitments if c.role == "train")
    boundary = {
        "mode": "heldout_train_only_v1", "plan_sha256": plan.plan_sha256,
        "partition_sha256": train.sha256, "manifest_sha256": plan.manifest_sha256,
        "consent_ledger_sha256": plan.consent_ledger_sha256,
        "vocabulary": {"tokens": list(plan.vocabulary.tokens)}, "train_rows": train.count,
    }
    data = HeldoutEvaluationDataset(args.manifest, selection,
                                     max_frames=config["max_frames"])
    receipt = {
        "mode": "heldout_evaluation_preflight_only", "scored": False,
        "role": selection.role, "plan_sha256": plan.plan_sha256,
        "partition_sha256": selection.partition_sha256, "config_sha256": config_sha,
        "checkpoint_sha256": config["checkpoint_sha256"],
        "sidecar_sha256": config["sidecar_sha256"], "scheduled_rows": len(data),
        "metric_contract": metric_version, "claim_limit": claim_limit,
    }
    if selection.role == "test":
        receipt["finalization_id"] = selection.finalization_id
    return config, data, receipt, boundary


def prepare_evaluation(args):
    """Stage-1 preflight: validate role and frozen model provenance before decoding."""
    config, data, receipt, boundary = prepare_selection(
        args, config_version=CONFIG_VERSION, metric_version=METRIC_VERSION, claim_limit=CLAIM_LIMIT,
    )
    ckpt = Path(args.checkpoint)
    sidecar, sidecar_sha = _read_json(ckpt.with_name(ckpt.name + ".meta.json"))
    _require(sidecar_sha == config["sidecar_sha256"] and
             checkpoint_sha256(ckpt) == config["checkpoint_sha256"],
             "evaluation checkpoint or sidecar commitment changed")
    _require(isinstance(sidecar, dict)
             and sidecar.get("model_type") == "DisentangledPoseVQVAE"
             and sidecar.get("training_track") == "commercial"
             and sidecar.get("commercial_safe") is True
             and sidecar.get("temporal_contract") == "true_frames_masked_v1"
             and sidecar.get("landmark_contract") == "observed_points_v1"
             and sidecar.get("heldout_training") == boundary
             and sidecar.get("checkpoint_sha256") == config["checkpoint_sha256"],
             "incompatible Stage-1 checkpoint provenance")
    model_config = VQVAEConfig.from_dict(sidecar["model_config"]).to_dict()
    _require(model_config == sidecar["model_config"], "noncanonical model config")
    # Reject non-finite numeric JSON values (including model parameters) here.
    json.dumps(model_config, allow_nan=False)
    return data, receipt, boundary, model_config


def evaluate_stage1(args):
    data, receipt, boundary, model_config = prepare_evaluation(args)
    import torch  # optional runtime, deliberately after the gates

    # Load only a checked Stage-1 checkpoint; no optimizer, no training calls,
    # no dropout or EMA update. Strict state_dict loading is required.
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    _require(checkpoint_sha256(args.checkpoint) == receipt["checkpoint_sha256"],
             "checkpoint changed during load")
    _require(isinstance(payload, dict) and payload.get("heldout_training") == boundary
             and payload.get("training_track") == "commercial"
             and payload.get("commercial_safe") is True
             and payload.get("temporal_contract") == "true_frames_masked_v1"
             and payload.get("landmark_contract") == "observed_points_v1"
             and payload.get("config") == model_config, "checkpoint payload provenance mismatch")
    model = build_disentangled_vqvae(VQVAEConfig.from_dict(model_config)).cpu()
    model.load_state_dict(payload["state_dict"], strict=True)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)
    # Count coordinates globally, not per-clip means; absent parts get null
    # rather than a misleading perfect score. FP32 batch=1 fixed by v1.
    sums = {p: [0.0, 0.0, 0] for p in PART_ORDER}
    with torch.inference_mode():
        for sample in data:
            batch = collate_holistic_batch([sample])
            out = model(batch["parts"], part_masks=batch["part_masks"],
                        lengths=batch["lengths"], landmark_masks=batch["landmark_masks"])
            for part in PART_ORDER:
                mask = batch["landmark_masks"][part].repeat_interleave(3, dim=-1)
                errors = (out["recons"][part] - batch["parts"][part])[mask].double()
                _require(bool(torch.isfinite(errors).all()), "nonfinite observed reconstruction")
                sums[part][0] += float(errors.abs().sum().item())
                sums[part][1] += float(errors.square().sum().item())
                sums[part][2] += errors.numel()

    def metric(values):
        absolute, squared, count = values
        _require(math.isfinite(absolute) and math.isfinite(squared), "nonfinite aggregate")
        return {"observed_coordinates": count,
                "mae": absolute / count if count else None,
                "rmse": math.sqrt(squared / count) if count else None}
    combined = [sum(x[i] for x in sums.values()) for i in range(3)]
    _require(combined[2] > 0, "no observed coordinates for scoring")
    # Recheck the frozen inputs and current declared consent before emitting
    # results. Private immutable storage remains required during evaluation.
    _require(prepare_evaluation(args)[1] == receipt, "evaluation inputs changed during scoring")
    return {**receipt, "mode": "heldout_stage1_reconstruction_only", "scored": True,
            "scored_rows": len(data), "per_part": {p: metric(sums[p]) for p in PART_ORDER},
            "overall": metric(combined)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--consent-ledger", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--expected-config-sha256", required=True)
    parser.add_argument("--final-authorization")
    parser.add_argument("--dry-run", action="store_true", help="No Torch or pose decoding.")
    args = parser.parse_args(argv)
    try:
        result = prepare_evaluation(args)[1] if args.dry_run else evaluate_stage1(args)
        print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
        return 0
    except (ValueError, OSError, TypeError, KeyError, ImportError, RuntimeError, pickle.UnpicklingError, AttributeError, OverflowError) as exc:
        # Do not expose per-signer data or paths in a denial receipt.
        import sys
        print("Evaluation denied: " + (str(exc) if isinstance(exc, HeldoutSelectionError)
                                        else type(exc).__name__), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

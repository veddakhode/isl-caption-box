"""Opt-in Stage-2 held-out teacher-forced token evaluation (CPU, no fitting).

Both model and tokenizer must be the exact bound checkpoints. Scores describe
latent token prediction conditioned on the reference prefix, not generated
signs, sign-language meaning, or real-world efficacy.
"""
from __future__ import annotations

import argparse
import json
import math
import pickle
from pathlib import Path

from .dataset import PART_ORDER, collate_holistic_batch
from .evaluation_gate import _read_json
from .heldout_evaluation import _require, prepare_selection
from .heldout_selection import HeldoutSelectionError
from .heldout_training import checkpoint_sha256
from .gloss_to_pose import GlossToPoseConfig, build_gloss_to_pose_model
from .vqvae import VQVAEConfig, build_disentangled_vqvae


CONFIG_VERSION = "heldout_stage2_eval_v1"
METRIC_VERSION = "observed_teacher_forced_code_errors_v1"
CLAIM_LIMIT = (
    "Stage-2 teacher-forced observed latent-code prediction and latent-slot duration only; "
    "not autoregressive generation quality, native-language accuracy, comprehension, "
    "efficacy, legal rights or final-test single-use guarantee."
)
_TOKENIZER_KEYS = ("tokenizer_checkpoint_sha256", "tokenizer_sidecar_sha256")


def _verified_sidecar(path, *, checkpoint_sha, sidecar_sha, boundary, model_type):
    ckpt = Path(path)
    sidecar, actual_sidecar_sha = _read_json(ckpt.with_name(ckpt.name + ".meta.json"))
    _require(actual_sidecar_sha == sidecar_sha and checkpoint_sha256(ckpt) == checkpoint_sha,
             "evaluation model or tokenizer commitment changed")
    _require(isinstance(sidecar, dict) and sidecar.get("model_type") == model_type
             and sidecar.get("training_track") == "commercial"
             and sidecar.get("commercial_safe") is True
             and sidecar.get("temporal_contract") == "true_frames_masked_v1"
             and sidecar.get("landmark_contract") == "observed_points_v1"
             and sidecar.get("heldout_training") == boundary
             and sidecar.get("checkpoint_sha256") == checkpoint_sha,
             "incompatible Stage-2 model or tokenizer provenance")
    return sidecar


def prepare_stage2_evaluation(args):
    config, data, receipt, boundary = prepare_selection(
        args, config_version=CONFIG_VERSION, metric_version=METRIC_VERSION,
        extra_keys=_TOKENIZER_KEYS, claim_limit=CLAIM_LIMIT,
    )
    stage2 = _verified_sidecar(args.checkpoint, checkpoint_sha=config["checkpoint_sha256"],
                               sidecar_sha=config["sidecar_sha256"], boundary=boundary,
                               model_type="GlossToPoseTransformer")
    tokenizer = _verified_sidecar(args.tokenizer_checkpoint,
                                  checkpoint_sha=config["tokenizer_checkpoint_sha256"],
                                  sidecar_sha=config["tokenizer_sidecar_sha256"], boundary=boundary,
                                  model_type="DisentangledPoseVQVAE")
    binding = {"checkpoint_sha256": config["tokenizer_checkpoint_sha256"],
               "sidecar_sha256": config["tokenizer_sidecar_sha256"]}
    _require(stage2.get("tokenizer_binding") == binding
             and stage2.get("vqvae_temporal_contract") == "true_frames_masked_v1"
             and stage2.get("vqvae_landmark_contract") == "observed_points_v1",
             "Stage-2 checkpoint lacks exact tokenizer binding")
    model_cfg = GlossToPoseConfig.from_dict(stage2["model_config"])
    vq_cfg = VQVAEConfig.from_dict(tokenizer["model_config"])
    _require(model_cfg.to_dict() == stage2["model_config"] and vq_cfg.to_dict() == tokenizer["model_config"]
             and model_cfg.codebook_sizes == vq_cfg.codebook_sizes()
             and model_cfg.temporal_downsample == vq_cfg.temporal_downsample
             and model_cfg.gloss_vocab_size >= len(data.vocab),
             "incompatible frozen Stage-2 model/tokenizer configuration")
    json.dumps([model_cfg.to_dict(), vq_cfg.to_dict()], allow_nan=False)
    return data, {**receipt, **{k: config[k] for k in _TOKENIZER_KEYS}}, boundary, model_cfg, vq_cfg


def _load_frozen_payload(torch, path, digest, boundary, config):
    payload = torch.load(path, map_location="cpu", weights_only=True)
    _require(checkpoint_sha256(path) == digest, "evaluation checkpoint changed during load")
    _require(isinstance(payload, dict) and payload.get("heldout_training") == boundary
             and payload.get("training_track") == "commercial"
             and payload.get("commercial_safe") is True
             and payload.get("temporal_contract") == "true_frames_masked_v1"
             and payload.get("landmark_contract") == "observed_points_v1"
             and payload.get("config") == config, "evaluation payload provenance mismatch")
    return payload


def evaluate_stage2(args):
    data, receipt, boundary, model_cfg, vq_cfg = prepare_stage2_evaluation(args)
    import torch
    import torch.nn.functional as F

    model_payload = _load_frozen_payload(torch, args.checkpoint, receipt["checkpoint_sha256"],
                                        boundary, model_cfg.to_dict())
    tokenizer_payload = _load_frozen_payload(torch, args.tokenizer_checkpoint,
                                            receipt["tokenizer_checkpoint_sha256"],
                                            boundary, vq_cfg.to_dict())
    _require(model_payload.get("tokenizer_binding") == {
                "checkpoint_sha256": receipt["tokenizer_checkpoint_sha256"],
                "sidecar_sha256": receipt["tokenizer_sidecar_sha256"]}
             and model_payload.get("vqvae_config") == vq_cfg.to_dict()
             and model_payload.get("vocab") == boundary["vocabulary"]
             and model_payload.get("vqvae_temporal_contract") == "true_frames_masked_v1"
             and model_payload.get("vqvae_landmark_contract") == "observed_points_v1",
             "Stage-2 payload tokenizer or vocabulary mismatch")

    tokenizer = build_disentangled_vqvae(vq_cfg).cpu()
    model = build_gloss_to_pose_model(model_cfg).cpu()
    tokenizer.load_state_dict(tokenizer_payload["state_dict"], strict=True)
    model.load_state_dict(model_payload["state_dict"], strict=True)
    for module in (tokenizer, model):
        module.eval()
        for param in module.parameters():
            param.requires_grad_(False)

    # Only real observed code targets contribute; PAD/BOS/EOS are excluded even
    # when the training loss includes EOS. Count-weighted global aggregation.
    sums = {p: [0.0, 0, 0] for p in PART_ORDER}
    duration_abs = 0.0
    with torch.inference_mode():
        for sample in data:
            batch = collate_holistic_batch([sample])
            lengths = batch["lengths"]
            lengths_l = (lengths + vq_cfg.temporal_downsample - 1) // vq_cfg.temporal_downsample
            _require(int(lengths_l.max().item()) + 1 <= model_cfg.max_pose_tokens
                     and batch["gloss_ids"].shape[1] <= model_cfg.max_gloss_len,
                     "held-out clip exceeds Stage-2 positional capacity")
            tokens, masks = tokenizer.encode_with_masks(
                batch["parts"], part_masks=batch["part_masks"], lengths=lengths,
                landmark_masks=batch["landmark_masks"],
            )
            out = model(gloss_ids=batch["gloss_ids"], nmm_ids=batch["nmm_ids"],
                        target_tokens=tokens, gloss_mask=batch["gloss_mask"],
                        target_lengths=lengths_l, target_masks=masks)
            for part in PART_ORDER:
                targets = out["targets_shifted"][part]
                observed = (targets >= 0) & (targets < model_cfg.codebook_sizes[part])
                expected_mask = torch.cat([masks[part].bool(),
                    torch.zeros_like(masks[part][:, :1], dtype=torch.bool)], dim=1)
                expected_count = int(masks[part].sum().item())
                count = int(observed.sum().item())
                # Cross-check exposed teacher-forced targets against exact
                # aligned token/mask inputs, including slots after missing parts.
                expected = tokens[part][masks[part].bool()]
                selected = targets[observed]
                _require(torch.equal(observed, expected_mask) and count == expected_count
                         and torch.equal(expected, selected),
                         "teacher-forced observed token alignment mismatch")
                if not count:
                    continue
                logits = out["logits"][part][observed].double()
                _require(bool(torch.isfinite(logits).all()), "nonfinite observed token logits")
                sums[part][0] += float(F.cross_entropy(logits, selected.long(), reduction="sum").item())
                sums[part][1] += int((logits.argmax(dim=-1) == selected).sum().item())
                sums[part][2] += count
            predicted = out["pred_token_durations"].sum(dim=1)
            duration_abs += float((predicted - lengths_l).abs().sum().item())

    def metric(values):
        ce_sum, correct, count = values
        _require(math.isfinite(ce_sum), "nonfinite aggregate token metric")
        return {"observed_code_targets": count, "correct_code_targets": correct,
                "cross_entropy_nats": ce_sum / count if count else None,
                "top1_accuracy": correct / count if count else None}
    combined = [sum(x[i] for x in sums.values()) for i in range(3)]
    _require(combined[2] > 0 and math.isfinite(duration_abs), "no finite held-out score")
    _require(prepare_stage2_evaluation(args)[1] == receipt,
             "evaluation inputs changed during scoring")
    return {**receipt, "mode": "heldout_stage2_teacher_forced_only", "scored": True,
            "scored_rows": len(data), "per_part": {p: metric(sums[p]) for p in PART_ORDER},
            "overall": metric(combined), "latent_slot_duration_mae": duration_abs / len(data)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--consent-ledger", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--tokenizer-checkpoint", required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--expected-config-sha256", required=True)
    parser.add_argument("--final-authorization")
    parser.add_argument("--dry-run", action="store_true", help="No Torch or pose decoding.")
    args = parser.parse_args(argv)
    try:
        result = prepare_stage2_evaluation(args)[1] if args.dry_run else evaluate_stage2(args)
        print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
        return 0
    except (ValueError, OSError, TypeError, KeyError, ImportError, RuntimeError,
            pickle.UnpicklingError, AttributeError, OverflowError) as exc:
        import sys
        print("Evaluation denied: " + (str(exc) if isinstance(exc, HeldoutSelectionError)
                                        else type(exc).__name__), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

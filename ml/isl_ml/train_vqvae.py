"""Stage-1 trainer for the 4-part DisentangledPoseVQVAE (MIT).

Enforces `isl_ml.provenance` BEFORE opening any dataset shards and stamps every
saved checkpoint with `<out>.meta.json` (`training_track`, `datasets`,
`licenses`, `commercial_safe`).

Supports:
  - `commercial` track: local CC BY 4.0 `data/lexicon/manifest.json`
    (`.pose` binaries via `pose-format` or `.preview.json` snippets).
  - `research_nc` track: `pedroodb/glosl-isl` 543-pt Holistic tar shards
    (strictly refused when `--track commercial`).

On T4 (Turing) GPUs, use `--precision fp16` (with `GradScaler`) rather than
`bf16`. `--dry-run` validates config + provenance + parameter estimates without
requiring PyTorch or writing weights.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Sequence

from .dataset import (
    GloslISLTarShardDataset,
    LexiconManifestDataset,
    PART_ORDER,
    collate_holistic_batch,
    guard_glosl_isl_access,
)
from .gloss_to_pose import cosine_warmup_lr
from .heldout_training import add_heldout_arguments, prepare_heldout_dataset, checkpoint_sha256, require_new_output
from .provenance import (
    ProvenanceReport,
    ProvenanceViolationError,
    VALID_TRACKS,
    validate_manifest_file,
    validate_track,
    write_checkpoint_provenance,
)
from .vqvae import VQVAEConfig, build_disentangled_vqvae


def _require_torch() -> tuple[Any, Any, Any]:
    try:
        import torch  # type: ignore[import-not-found]
        import torch.nn as nn  # type: ignore[import-not-found]
        import torch.nn.functional as F  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required to train DisentangledPoseVQVAE. "
            "Install optional dependencies with: pip install -e 'ml[train]' "
            "(or pass `--dry-run` to validate config & provenance without PyTorch)."
        ) from exc
    return torch, nn, F


def _resolve_dataset_and_provenance(
    *,
    track: str,
    data_path: str,
    data_source: str,
) -> tuple[ProvenanceReport, str]:
    resolved_track = validate_track(track)
    source = data_source.lower()
    lower_data = data_path.lower()
    if source == "auto":
        source = (
            "glosl-isl"
            if ("glosl-isl" in lower_data or "glosl_isl" in lower_data or "glosl" in lower_data)
            else "lexicon"
        )
    if source == "glosl-isl":
        report = guard_glosl_isl_access(resolved_track)
        return report, source
    report = validate_manifest_file(data_path, track=resolved_track)
    return report, source


def _make_grad_scaler(torch: Any, *, enabled: bool) -> Any:
    if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler"):
        return torch.amp.GradScaler("cuda", enabled=enabled)
    return torch.cuda.amp.GradScaler(enabled=enabled)


def train_vqvae(args: argparse.Namespace) -> int:
    """Run real Stage-1 DisentangledPoseVQVAE training with provenance stamping."""
    selected_dataset = prepare_heldout_dataset(args)
    if selected_dataset is not None:
        require_new_output(args.out)
    torch, _nn, _F = _require_torch()
    if selected_dataset is not None:
        torch.manual_seed(20261229)
    else:
        print("Warning: legacy training route; held-out selection is not enforced.", file=sys.stderr)

    if selected_dataset is not None:
        dataset = selected_dataset
        report, source = dataset.provenance, "lexicon"
    else:
        report, source = _resolve_dataset_and_provenance(
            track=args.track,
            data_path=args.data,
            data_source=args.data_source,
        )

        if source == "glosl-isl":
            dataset: Any = GloslISLTarShardDataset(
                args.data,
                track=args.track,
                max_frames=args.max_frames,
                max_samples=args.max_samples,
            )
        else:
            dataset = LexiconManifestDataset(
                args.data,
                track=args.track,
                max_frames=args.max_frames,
            )
    if len(dataset) == 0:
        raise RuntimeError(f"Dataset '{args.data}' produced 0 usable training clips.")

    from torch.utils.data import DataLoader  # type: ignore[import-not-found]

    device = torch.device(
        args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")
    )
    cfg = (
        VQVAEConfig.from_dict(json.loads(Path(args.config).read_text(encoding="utf-8")))
        if args.config
        else VQVAEConfig()
    )
    cfg.validate()

    model = build_disentangled_vqvae(cfg).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_holistic_batch,
    )
    total_steps = max(1, args.epochs * len(loader))
    warmup_steps = min(args.warmup_steps, max(1, total_steps // 10))

    effective_precision = args.precision
    if device.type == "cuda" and effective_precision == "bf16" and not torch.cuda.is_bf16_supported():
        print("Warning: bf16 not natively supported on this GPU; falling back to fp16 with GradScaler.")
        effective_precision = "fp16"

    use_amp = device.type == "cuda" and effective_precision in {"bf16", "fp16"}
    amp_dtype = torch.bfloat16 if effective_precision == "bf16" else torch.float16
    use_scaler = use_amp and effective_precision == "fp16"
    scaler = _make_grad_scaler(torch, enabled=use_scaler)

    global_step = 0
    last_loss = 0.0
    history: list[dict[str, float]] = []

    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        epoch_ppl = {p: 0.0 for p in PART_ORDER}

        for batch in loader:
            lr_now = cosine_warmup_lr(global_step, total_steps, warmup_steps, args.lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            parts = {p: batch["parts"][p].to(device) for p in PART_ORDER}
            part_masks = {p: batch["part_masks"][p].to(device) for p in PART_ORDER}

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(parts, part_masks=part_masks, lengths=batch["lengths"].to(device),
                            landmark_masks={p: batch["landmark_masks"][p].to(device) for p in PART_ORDER})
                loss = out["loss"]

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()

            step_val = float(loss.detach().item())
            epoch_loss += step_val
            last_loss = step_val
            for p in PART_ORDER:
                epoch_ppl[p] += float(out["perplexities"][p].detach().item())
            global_step += 1

        denom = max(1, len(loader))
        avg_loss = epoch_loss / denom
        avg_ppl = {p: round(epoch_ppl[p] / denom, 2) for p in PART_ORDER}
        history.append({"epoch": float(epoch), "avg_loss": round(avg_loss, 6)})
        print(
            f"epoch={epoch}/{args.epochs} avg_loss={avg_loss:.4f} "
            f"ppl={avg_ppl} last_lr={optimizer.param_groups[0]['lr']:.2e}"
        )

    out_path = Path(args.out)
    if selected_dataset is not None:
        require_new_output(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": cfg.to_dict(),
            "temporal_contract": "true_frames_masked_v1",
            "landmark_contract": "observed_points_v1",
            "state_dict": model.state_dict(),
            "heldout_training": selected_dataset.boundary if selected_dataset is not None else None,
            "training_track": report.training_track,
            "commercial_safe": report.commercial_safe,
            "datasets": list(report.datasets),
            "licenses": list(report.licenses),
        },
        out_path,
    )
    sidecar = write_checkpoint_provenance(
        out_path,
        report,
        extra={
            "heldout_training": selected_dataset.boundary if selected_dataset is not None else None,
            "checkpoint_sha256": checkpoint_sha256(out_path) if selected_dataset is not None else None,
            "seed": 20261229 if selected_dataset is not None else None,
            "model_type": "DisentangledPoseVQVAE",
            "temporal_contract": "true_frames_masked_v1",
            "landmark_contract": "observed_points_v1",
            "model_config": cfg.to_dict(),
            "training_config": {
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "precision": effective_precision,
                "max_frames": args.max_frames,
                "steps": global_step,
                "num_samples": len(dataset),
                "last_step_loss": round(last_loss, 6),
                "device": str(device),
            },
            "loss_history": history,
        },
    )
    print(f"Saved VQ-VAE checkpoint: {out_path}")
    print(f"Saved provenance sidecar: {sidecar}")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train or dry-run validate the Stage-1 DisentangledPoseVQVAE."
    )
    parser.add_argument(
        "--track",
        required=True,
        choices=VALID_TRACKS,
        help="Strict license track: 'commercial' or 'research_nc'.",
    )
    parser.add_argument(
        "--data",
        required=True,
        help="Manifest JSON path (commercial) or glosl-isl shard directory (research_nc).",
    )
    parser.add_argument(
        "--data-source",
        default="auto",
        choices=("auto", "lexicon", "glosl-isl"),
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output `.pt` checkpoint path (writes `<out>.meta.json` sidecar).",
    )
    parser.add_argument("--config", default=None, help="Optional JSON overriding VQVAEConfig.")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--warmup-steps", type=int, default=200)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--max-frames", type=int, default=128)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="fp16")
    parser.add_argument("--device", default=None)
    parser.add_argument("--dry-run", action="store_true")
    add_heldout_arguments(parser)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.dry_run:
        try:
            selected_dataset = prepare_heldout_dataset(args)
            if selected_dataset is not None:
                report, source = selected_dataset.provenance, "lexicon"
            else:
                report, source = _resolve_dataset_and_provenance(
                    track=args.track,
                    data_path=args.data,
                    data_source=args.data_source,
                )
        except (ProvenanceViolationError, FileNotFoundError, ValueError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1

        cfg = (
            VQVAEConfig.from_dict(json.loads(Path(args.config).read_text(encoding="utf-8")))
            if args.config
            else VQVAEConfig()
        )
        cfg.validate()
        print(
            json.dumps(
                {
                    "mode": "dry_run_only_no_weights_written",
                    "heldout_training": selected_dataset.boundary if selected_dataset is not None else None,
                    "data_source": source,
                    "checkpoint_target": Path(args.out).as_posix(),
                    "provenance": report.to_dict(),
                    "estimated_parameters": cfg.estimate_parameter_count(),
                    "config": cfg.to_dict(),
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return 0

    try:
        return train_vqvae(args)
    except (ProvenanceViolationError, FileNotFoundError, ValueError, ImportError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

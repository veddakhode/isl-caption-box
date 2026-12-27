"""Disentangled Part-Aware VQ-VAE for 543-point MediaPipe Holistic sign poses.

Fresh MIT-licensed PyTorch implementation inspired by the Sign-Pose-VQ-VAE design
pattern: separate temporal 1D-Conv encoder, discrete vector-quantizer codebook,
and decoder for each semantic body part:
  - `body`       (33 x 3 =   99 dims)
  - `left_hand`  (21 x 3 =   63 dims)
  - `right_hand` (21 x 3 =   63 dims)
  - `face`       (468 x 3 = 1404 dims)

PyTorch is imported lazily inside module constructors / training helpers so config
inspection, architecture validation (`--dry-run`), and metadata tooling work on
CPU-only / zero-dependency machines without `torch`.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

from .dataset import PART_DIMS, PART_ORDER, SemanticPart


def _require_torch() -> tuple[Any, Any, Any]:
    try:
        import torch  # type: ignore[import-not-found]
        import torch.nn as nn  # type: ignore[import-not-found]
        import torch.nn.functional as F  # type: ignore[import-not-found]
    except ImportError as exc:
        raise ImportError(
            "PyTorch is required to instantiate or train DisentangledPoseVQVAE. "
            "Install optional training dependencies with: pip install -e 'ml[train]' "
            "(use `--dry-run` to validate configs without PyTorch)."
        ) from exc
    return torch, nn, F


@dataclass(frozen=True)
class PartVQVAEConfig:
    """Hyperparameters for a single semantic part encoder/codebook/decoder."""

    input_dim: int
    hidden_dim: int = 256
    code_dim: int = 128
    codebook_size: int = 512
    num_res_blocks: int = 2
    downsample_stages: int = 2  # temporal_downsample = 2 ** downsample_stages (default: 4x)
    dilation_growth: int = 3
    dropout: float = 0.05
    commitment_cost: float = 0.25
    use_ema: bool = True
    ema_decay: float = 0.99
    ema_eps: float = 1e-5
    dead_code_threshold: float = 1.0

    @property
    def temporal_downsample(self) -> int:
        return 2 ** self.downsample_stages

    def validate(self) -> None:
        if self.input_dim <= 0 or self.hidden_dim <= 0 or self.code_dim <= 0:
            raise ValueError("input_dim, hidden_dim, and code_dim must be positive.")
        if self.codebook_size < 2:
            raise ValueError("codebook_size must be >= 2.")
        if self.downsample_stages < 0 or self.downsample_stages > 4:
            raise ValueError("downsample_stages must be within [0, 4].")
        if self.num_res_blocks < 1:
            raise ValueError("num_res_blocks must be >= 1.")
        if not (0.0 < self.ema_decay < 1.0):
            raise ValueError("ema_decay must be within (0, 1).")

    def estimate_parameter_count(self) -> int:
        """Exact analytical parameter count matching `build_part_vqvae`."""
        self.validate()
        h = self.hidden_dim
        c = self.code_dim
        k_in = 3
        total = 0

        # Encoder stem Conv1d(input_dim, h, k=3) + bias
        total += self.input_dim * h * k_in + h
        # Downsample stages: strided Conv1d(h, h, k=4, s=2) + num_res_blocks (two k=3 convs + norms)
        for _ in range(self.downsample_stages):
            total += h * h * 4 + h
            total += self.num_res_blocks * (2 * (h * h * 3 + h) + 4 * h)
        # Encoder projection Conv1d(h, c, k=1) + bias
        total += h * c + c

        # Codebook embedding (codebook_size x code_dim)
        total += self.codebook_size * c

        # Decoder stem Conv1d(c, h, k=1) + bias
        total += c * h + h
        # Upsample stages: num_res_blocks + Conv1d(h, h, k=3) after nearest upsample
        for _ in range(self.downsample_stages):
            total += self.num_res_blocks * (2 * (h * h * 3 + h) + 4 * h)
            total += h * h * 3 + h
        # Decoder head Conv1d(h, input_dim, k=3) + bias
        total += h * self.input_dim * k_in + self.input_dim
        return total


def _default_part_configs() -> dict[SemanticPart, PartVQVAEConfig]:
    return {
        "body": PartVQVAEConfig(
            input_dim=PART_DIMS["body"],
            hidden_dim=256,
            code_dim=128,
            codebook_size=512,
        ),
        "left_hand": PartVQVAEConfig(
            input_dim=PART_DIMS["left_hand"],
            hidden_dim=256,
            code_dim=128,
            codebook_size=512,
        ),
        "right_hand": PartVQVAEConfig(
            input_dim=PART_DIMS["right_hand"],
            hidden_dim=256,
            code_dim=128,
            codebook_size=512,
        ),
        "face": PartVQVAEConfig(
            input_dim=PART_DIMS["face"],
            hidden_dim=384,
            code_dim=192,
            codebook_size=512,
        ),
    }


@dataclass
class VQVAEConfig:
    """Configuration for the 4-part Disentangled Holistic Pose VQ-VAE."""

    parts: dict[SemanticPart, PartVQVAEConfig] = field(default_factory=_default_part_configs)
    recon_loss_type: str = "smooth_l1"  # "smooth_l1" | "l1" | "mse"
    velocity_loss_weight: float = 0.5
    part_loss_weights: dict[SemanticPart, float] = field(
        default_factory=lambda: {
            "body": 1.0,
            "left_hand": 1.5,
            "right_hand": 1.5,
            "face": 0.75,
        }
    )

    def validate(self) -> None:
        if set(self.parts.keys()) != set(PART_ORDER):
            raise ValueError(f"VQVAEConfig.parts must contain exactly {PART_ORDER}.")
        for part in PART_ORDER:
            self.parts[part].validate()
        if self.recon_loss_type not in {"smooth_l1", "l1", "mse"}:
            raise ValueError(f"Unsupported recon_loss_type: {self.recon_loss_type!r}")

    @property
    def temporal_downsample(self) -> int:
        factors = {self.parts[p].temporal_downsample for p in PART_ORDER}
        if len(factors) != 1:
            raise ValueError(f"All parts must share temporal_downsample for aligned tokens; got {factors}.")
        return next(iter(factors))

    def codebook_sizes(self) -> dict[SemanticPart, int]:
        return {p: self.parts[p].codebook_size for p in PART_ORDER}

    def estimate_parameter_count(self) -> dict[str, int]:
        self.validate()
        per_part = {p: self.parts[p].estimate_parameter_count() for p in PART_ORDER}
        per_part["total"] = sum(per_part.values())
        return per_part

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "parts": {p: asdict(self.parts[p]) for p in PART_ORDER},
            "recon_loss_type": self.recon_loss_type,
            "velocity_loss_weight": self.velocity_loss_weight,
            "part_loss_weights": {p: float(self.part_loss_weights[p]) for p in PART_ORDER},
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> VQVAEConfig:
        raw_parts = data["parts"]
        parts: dict[SemanticPart, PartVQVAEConfig] = {
            p: PartVQVAEConfig(**raw_parts[p]) for p in PART_ORDER
        }
        raw_weights = data.get("part_loss_weights", {})
        weights: dict[SemanticPart, float] = {
            p: float(raw_weights.get(p, 1.0)) for p in PART_ORDER
        }
        cfg = cls(
            parts=parts,
            recon_loss_type=str(data.get("recon_loss_type", "smooth_l1")),
            velocity_loss_weight=float(data.get("velocity_loss_weight", 0.5)),
            part_loss_weights=weights,
        )
        cfg.validate()
        return cfg


def build_disentangled_vqvae(config: VQVAEConfig | None = None) -> Any:
    """Instantiate the real PyTorch `DisentangledPoseVQVAE` `nn.Module` (lazy torch import)."""
    torch, nn, F = _require_torch()
    cfg = config if config is not None else VQVAEConfig()
    cfg.validate()

    class ResConvBlock1D(nn.Module):
        def __init__(self, channels: int, dilation: int, dropout: float) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.GroupNorm(num_groups=8 if channels % 8 == 0 else 1, num_channels=channels),
                nn.SiLU(),
                nn.Conv1d(channels, channels, kernel_size=3, padding=dilation, dilation=dilation),
                nn.GroupNorm(num_groups=8 if channels % 8 == 0 else 1, num_channels=channels),
                nn.SiLU(),
                nn.Dropout(dropout),
                nn.Conv1d(channels, channels, kernel_size=3, padding=1),
            )

        def forward(self, x: Any) -> Any:
            return x + self.net(x)

    class VectorQuantizer1D(nn.Module):
        """Discrete codebook with straight-through estimator and optional EMA updates."""

        def __init__(self, pcfg: PartVQVAEConfig) -> None:
            super().__init__()
            self.codebook_size = pcfg.codebook_size
            self.code_dim = pcfg.code_dim
            self.commitment_cost = pcfg.commitment_cost
            self.use_ema = pcfg.use_ema
            self.ema_decay = pcfg.ema_decay
            self.ema_eps = pcfg.ema_eps
            self.dead_code_threshold = pcfg.dead_code_threshold

            self.embedding = nn.Embedding(self.codebook_size, self.code_dim)
            nn.init.uniform_(self.embedding.weight, -1.0 / self.codebook_size, 1.0 / self.codebook_size)

            self.register_buffer("ema_cluster_size", torch.zeros(self.codebook_size))
            self.register_buffer("ema_embed_sum", self.embedding.weight.detach().clone())

        def lookup(self, indices: Any) -> Any:
            """Map discrete indices `(B, T_l)` to continuous vectors `(B, C, T_l)`."""
            return self.embedding(indices).transpose(1, 2).contiguous()

        def forward(self, z_e: Any, mask_latent: Any | None = None) -> dict[str, Any]:
            # z_e: (B, C, T_l)
            B, C, T_l = z_e.shape
            z_perm = z_e.permute(0, 2, 1).contiguous()  # (B, T_l, C)
            flat = z_perm.view(-1, C)  # (N, C)

            if mask_latent is not None:
                valid_flat = mask_latent.reshape(-1).bool()
            else:
                valid_flat = torch.ones(flat.shape[0], dtype=torch.bool, device=flat.device)

            # Pairwise squared Euclidean distance: ||z||^2 + ||e||^2 - 2 z·e
            emb = self.embedding.weight  # (K, C)
            distances = (
                flat.pow(2).sum(dim=1, keepdim=True)
                + emb.pow(2).sum(dim=1).unsqueeze(0)
                - 2.0 * torch.matmul(flat, emb.t())
            )
            indices_flat = torch.argmin(distances, dim=1)
            z_q_flat = emb[indices_flat]
            z_q = z_q_flat.view(B, T_l, C)

            active_flat = flat[valid_flat] if valid_flat.any() else flat
            active_z_q = z_q_flat[valid_flat] if valid_flat.any() else z_q_flat
            active_indices = indices_flat[valid_flat] if valid_flat.any() else indices_flat

            if self.use_ema and self.training and active_flat.shape[0] > 0:
                with torch.no_grad():
                    one_hot = F.one_hot(active_indices, num_classes=self.codebook_size).float()
                    counts = one_hot.sum(dim=0)
                    embed_sum = torch.matmul(one_hot.t(), active_flat.float())

                    self.ema_cluster_size.mul_(self.ema_decay).add_(counts, alpha=1.0 - self.ema_decay)
                    self.ema_embed_sum.mul_(self.ema_decay).add_(embed_sum, alpha=1.0 - self.ema_decay)

                    # Laplace smoothing for stable normalization.
                    n_total = self.ema_cluster_size.sum()
                    smoothed = (
                        (self.ema_cluster_size + self.ema_eps)
                        / (n_total + self.codebook_size * self.ema_eps)
                        * n_total
                    )
                    updated = self.ema_embed_sum / smoothed.unsqueeze(1).clamp_min(self.ema_eps)
                    self.embedding.weight.data.copy_(updated.to(self.embedding.weight.dtype))

                    # Dead-code revival using random active encoder latents.
                    dead_mask = self.ema_cluster_size < self.dead_code_threshold
                    if dead_mask.any():
                        n_dead = int(dead_mask.sum().item())
                        rand_idx = torch.randint(0, active_flat.shape[0], (n_dead,), device=flat.device)
                        revived = active_flat[rand_idx].detach()
                        self.embedding.weight.data[dead_mask] = revived.to(self.embedding.weight.dtype)
                        self.ema_embed_sum.data[dead_mask] = revived.float()
                        self.ema_cluster_size.data[dead_mask] = self.dead_code_threshold

                codebook_loss = active_flat.new_tensor(0.0)
            else:
                codebook_loss = F.mse_loss(active_z_q, active_flat.detach())

            commit_loss = F.mse_loss(active_flat, active_z_q.detach()) * self.commitment_cost

            # Straight-through estimator.
            z_st = z_perm + (z_q - z_perm).detach()
            z_st = z_st.permute(0, 2, 1).contiguous()
            indices = indices_flat.view(B, T_l)

            with torch.no_grad():
                hist = torch.bincount(active_indices, minlength=self.codebook_size).float()
                probs = hist / hist.sum().clamp_min(1.0)
                entropy = -(probs * torch.log(probs.clamp_min(1e-12))).sum()
                perplexity = torch.exp(entropy)

            return {
                "quantized": z_st,
                "indices": indices,
                "codebook_loss": codebook_loss,
                "commit_loss": commit_loss,
                "perplexity": perplexity,
            }

    class PartVQVAE(nn.Module):
        def __init__(self, pcfg: PartVQVAEConfig) -> None:
            super().__init__()
            self.config = pcfg
            h = pcfg.hidden_dim

            enc_layers: list[Any] = [nn.Conv1d(pcfg.input_dim, h, kernel_size=3, padding=1)]
            for _ in range(pcfg.downsample_stages):
                enc_layers.append(nn.Conv1d(h, h, kernel_size=4, stride=2, padding=1))
                for b in range(pcfg.num_res_blocks):
                    enc_layers.append(ResConvBlock1D(h, dilation=pcfg.dilation_growth ** b, dropout=pcfg.dropout))
            enc_layers.append(nn.Conv1d(h, pcfg.code_dim, kernel_size=1))
            self.encoder = nn.Sequential(*enc_layers)

            self.quantizer = VectorQuantizer1D(pcfg)

            dec_layers: list[Any] = [nn.Conv1d(pcfg.code_dim, h, kernel_size=1)]
            for _ in range(pcfg.downsample_stages):
                for b in range(pcfg.num_res_blocks):
                    dec_layers.append(
                        ResConvBlock1D(
                            h,
                            dilation=pcfg.dilation_growth ** (pcfg.num_res_blocks - 1 - b),
                            dropout=pcfg.dropout,
                        )
                    )
                dec_layers.append(nn.Upsample(scale_factor=2, mode="nearest"))
                dec_layers.append(nn.Conv1d(h, h, kernel_size=3, padding=1))
            dec_layers.append(nn.Conv1d(h, pcfg.input_dim, kernel_size=3, padding=1))
            self.decoder = nn.Sequential(*dec_layers)

        def encode(self, x: Any, mask: Any | None = None) -> tuple[Any, Any]:
            # x: (B, T, D_part)
            z_e = self.encoder(x.transpose(1, 2).contiguous())
            mask_l = None
            if mask is not None:
                ds = self.config.temporal_downsample
                if ds > 1:
                    pooled = F.avg_pool1d(mask.float().unsqueeze(1), kernel_size=ds, stride=ds)
                    mask_l = pooled.squeeze(1) > 0.5
                else:
                    mask_l = mask.bool()
                if mask_l.shape[1] != z_e.shape[2]:
                    mask_l = F.interpolate(mask.float().unsqueeze(1), size=z_e.shape[2], mode="nearest").squeeze(1) > 0.5
            vq = self.quantizer(z_e, mask_latent=mask_l)
            return vq["indices"], vq["quantized"]

        def decode_indices(self, indices: Any, target_length: int | None = None) -> Any:
            z_q = self.quantizer.lookup(indices)
            recon = self.decoder(z_q).transpose(1, 2).contiguous()
            if target_length is not None and recon.shape[1] != target_length:
                recon = F.interpolate(
                    recon.transpose(1, 2), size=target_length, mode="linear", align_corners=False
                ).transpose(1, 2)
            return recon

        def forward(self, x: Any, mask: Any | None = None) -> dict[str, Any]:
            T = x.shape[1]
            z_e = self.encoder(x.transpose(1, 2).contiguous())
            mask_l = None
            if mask is not None:
                ds = self.config.temporal_downsample
                if ds > 1:
                    mask_l = F.interpolate(
                        mask.float().unsqueeze(1), size=z_e.shape[2], mode="nearest"
                    ).squeeze(1) > 0.5
                else:
                    mask_l = mask.bool()
            vq = self.quantizer(z_e, mask_latent=mask_l)
            recon = self.decoder(vq["quantized"]).transpose(1, 2).contiguous()
            if recon.shape[1] != T:
                recon = recon[:, :T, :] if recon.shape[1] > T else F.pad(recon, (0, 0, 0, T - recon.shape[1]))
            return {
                "recon": recon,
                "indices": vq["indices"],
                "codebook_loss": vq["codebook_loss"],
                "commit_loss": vq["commit_loss"],
                "perplexity": vq["perplexity"],
            }

    class DisentangledPoseVQVAE(nn.Module):
        """Four-part disentangled pose tokenizer (`body`, `left_hand`, `right_hand`, `face`)."""

        def __init__(self, model_cfg: VQVAEConfig) -> None:
            super().__init__()
            self.config = model_cfg
            self.parts = nn.ModuleDict({p: PartVQVAE(model_cfg.parts[p]) for p in PART_ORDER})

        def _recon_criterion(self, pred: Any, target: Any) -> Any:
            if self.config.recon_loss_type == "mse":
                return F.mse_loss(pred, target, reduction="none")
            if self.config.recon_loss_type == "l1":
                return F.l1_loss(pred, target, reduction="none")
            return F.smooth_l1_loss(pred, target, beta=0.1, reduction="none")

        @torch.no_grad()
        def encode(
            self,
            part_inputs: Mapping[SemanticPart, Any],
            part_masks: Mapping[SemanticPart, Any] | None = None,
        ) -> dict[SemanticPart, Any]:
            return {
                p: self.parts[p].encode(part_inputs[p], None if part_masks is None else part_masks.get(p))[0]
                for p in PART_ORDER
            }

        @torch.no_grad()
        def decode(
            self,
            part_indices: Mapping[SemanticPart, Any],
            target_length: int | None = None,
        ) -> dict[SemanticPart, Any]:
            return {
                p: self.parts[p].decode_indices(part_indices[p], target_length=target_length)
                for p in PART_ORDER
            }

        def forward(
            self,
            part_inputs: Mapping[SemanticPart, Any],
            part_masks: Mapping[SemanticPart, Any] | None = None,
        ) -> dict[str, Any]:
            recons: dict[SemanticPart, Any] = {}
            indices: dict[SemanticPart, Any] = {}
            losses: dict[str, Any] = {}
            perplexities: dict[SemanticPart, Any] = {}

            total_loss = None
            for p in PART_ORDER:
                x = part_inputs[p]
                mask = None if part_masks is None else part_masks.get(p)
                out = self.parts[p](x, mask=mask)
                recon = out["recon"]
                recons[p] = recon
                indices[p] = out["indices"]
                perplexities[p] = out["perplexity"]

                err = self._recon_criterion(recon, x).mean(dim=-1)  # (B, T)
                if mask is not None:
                    w = mask.float()
                    recon_loss = (err * w).sum() / w.sum().clamp_min(1.0)
                else:
                    recon_loss = err.mean()

                # Temporal velocity smoothness term to prevent frame jitter.
                if x.shape[1] > 1:
                    v_err = self._recon_criterion(recon[:, 1:] - recon[:, :-1], x[:, 1:] - x[:, :-1]).mean(dim=-1)
                    if mask is not None:
                        vw = (mask[:, 1:] & mask[:, :-1]).float()
                        vel_loss = (v_err * vw).sum() / vw.sum().clamp_min(1.0)
                    else:
                        vel_loss = v_err.mean()
                else:
                    vel_loss = recon_loss.new_tensor(0.0)

                part_loss = (
                    recon_loss
                    + self.config.velocity_loss_weight * vel_loss
                    + out["codebook_loss"]
                    + out["commit_loss"]
                ) * float(self.config.part_loss_weights[p])

                losses[f"{p}_recon"] = recon_loss
                losses[f"{p}_vel"] = vel_loss
                losses[f"{p}_vq"] = out["codebook_loss"] + out["commit_loss"]
                losses[f"{p}_total"] = part_loss
                total_loss = part_loss if total_loss is None else total_loss + part_loss

            losses["total"] = total_loss
            return {
                "loss": total_loss,
                "loss_breakdown": losses,
                "recons": recons,
                "indices": indices,
                "perplexities": perplexities,
            }

    return DisentangledPoseVQVAE(cfg)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect config / parameter budget for the Disentangled Part-Aware Pose VQ-VAE."
    )
    parser.add_argument(
        "--config",
        default=None,
        help="Optional JSON file overriding default VQVAEConfig.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate configuration and print exact analytical parameter counts without requiring PyTorch.",
    )
    args = parser.parse_args(argv)

    cfg = (
        VQVAEConfig.from_dict(json.loads(Path(args.config).read_text(encoding="utf-8")))
        if args.config
        else VQVAEConfig()
    )
    cfg.validate()
    summary = {
        "architecture": "DisentangledPoseVQVAE (MIT fresh implementation, Sign-Pose-VQ-VAE inspired)",
        "temporal_downsample": cfg.temporal_downsample,
        "codebook_sizes": cfg.codebook_sizes(),
        "estimated_parameters": cfg.estimate_parameter_count(),
        "config": cfg.to_dict(),
        "note": "No pretrained weights bundled. Use `ml/README.md` for full Stage-1 training commands.",
    }
    print(json.dumps(summary, indent=2))
    if not args.dry_run:
        print(
            "Tip: pass --dry-run for config inspection, or call build_disentangled_vqvae() from your "
            "training script with PyTorch installed.",
            file=sys.stderr,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

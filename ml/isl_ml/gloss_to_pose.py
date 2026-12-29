"""Gloss/NMM-conditioned autoregressive Transformer predicting part VQ tokens + duration.

Stage 2 of the Level-3 neural pipeline:
  - Input conditioning: ISL gloss token IDs + NMM tag IDs (`neutral`, `topic`,
    `yn_question`, `wh_question`, `negation`) + learned positional encoding.
  - Autoregressive target: 4 aligned discrete token streams from Stage-1
    `DisentangledPoseVQVAE` (`body`, `left_hand`, `right_hand`, `face`).
  - Auxiliary duration head: predicts positive latent frame duration per gloss token
    (and summed sequence duration) using Smooth-L1 regression.

Hard safety walls:
  - Enforces `isl_ml.provenance` validation BEFORE loading any dataset or saving any
    checkpoint.
  - Stamps every exported checkpoint with `<out>.meta.json` containing
    `training_track`, `datasets`, `licenses`, and `commercial_safe`.
  - `--dry-run` validates config + provenance + parameter/VRAM estimates WITHOUT
    requiring PyTorch and WITHOUT writing dummy weights or fake metrics.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
import sys
from typing import Any, Mapping, Sequence

from .dataset import (
    GlossVocab,
    GloslISLTarShardDataset,
    LexiconManifestDataset,
    NMM_TAGS,
    PART_ORDER,
    SemanticPart,
    collate_holistic_batch,
    guard_glosl_isl_access,
)
from .heldout_training import add_heldout_arguments, prepare_heldout_dataset, checkpoint_sha256, require_new_output
from .evaluation_gate import _read_json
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
            "PyTorch is required for training or running GlossToPoseTransformer. "
            "Install optional dependencies with: pip install -e 'ml[train]' "
            "(or pass `--dry-run` to validate config & provenance without PyTorch)."
        ) from exc
    return torch, nn, F


@dataclass
class GlossToPoseConfig:
    """Architecture hyperparameters for the Gloss/NMM-conditioned autoregressive Transformer."""

    gloss_vocab_size: int = 2048
    nmm_vocab_size: int = len(NMM_TAGS)
    codebook_sizes: dict[SemanticPart, int] = field(
        default_factory=lambda: {
            "body": 512,
            "left_hand": 512,
            "right_hand": 512,
            "face": 512,
        }
    )
    d_model: int = 512
    nhead: int = 8
    num_encoder_layers: int = 4
    num_decoder_layers: int = 6
    dim_feedforward: int = 2048
    dropout: float = 0.1
    max_gloss_len: int = 64
    max_pose_tokens: int = 256
    duration_loss_weight: float = 0.2
    temporal_downsample: int = 4

    def validate(self) -> None:
        if self.gloss_vocab_size < 4:
            raise ValueError("gloss_vocab_size must be >= 4 (special tokens PAD/BOS/EOS/UNK).")
        if self.d_model % self.nhead != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by nhead ({self.nhead}).")
        if set(self.codebook_sizes.keys()) != set(PART_ORDER):
            raise ValueError(f"codebook_sizes must contain exactly {PART_ORDER}.")
        for part, size in self.codebook_sizes.items():
            if size < 2:
                raise ValueError(f"codebook_sizes[{part!r}] must be >= 2.")
        if self.num_encoder_layers < 1 or self.num_decoder_layers < 1:
            raise ValueError("Encoder and decoder layer counts must be >= 1.")

    def estimate_parameter_count(self) -> int:
        """Analytical parameter count estimate for planning GPU VRAM."""
        self.validate()
        d = self.d_model
        ff = self.dim_feedforward
        total = 0

        # Embeddings (gloss + nmm + 4 part codebooks with BOS/PAD/EOS extras)
        total += self.gloss_vocab_size * d
        total += self.nmm_vocab_size * d
        for size in self.codebook_sizes.values():
            total += (size + 3) * d  # PAD, BOS, EOS per part stream

        # Encoder layers: self-attn (4*d^2 + 4*d) + FFN (2*d*ff + d + ff) + 2*LN (4*d)
        enc_layer = (4 * d * d + 4 * d) + (2 * d * ff + d + ff) + 4 * d
        total += self.num_encoder_layers * enc_layer

        # Decoder layers: self-attn + cross-attn + FFN + 3*LN
        dec_layer = 2 * (4 * d * d + 4 * d) + (2 * d * ff + d + ff) + 6 * d
        total += self.num_decoder_layers * dec_layer

        # Output heads (4 part logits + duration head)
        for size in self.codebook_sizes.values():
            total += d * (size + 3) + (size + 3)
        total += d * (d // 2) + (d // 2) + (d // 2) * 1 + 1
        return total

    def estimate_vram_gb(self, *, batch_size: int = 16, mixed_precision: bool = True) -> dict[str, Any]:
        """Rough single-GPU VRAM planning guide (honest heuristic, not a benchmark)."""
        params = self.estimate_parameter_count()
        bytes_per_param = 2 if mixed_precision else 4
        # Weights + AdamW fp32 master/m/v states (~16 bytes/param worst-case in AMP) + activations buffer
        weights_gb = (params * bytes_per_param) / (1024 ** 3)
        opt_states_gb = (params * 12) / (1024 ** 3)
        act_gb = (batch_size * self.max_pose_tokens * self.d_model * (self.num_decoder_layers + 2) * 8) / (1024 ** 3)
        total_est = weights_gb + opt_states_gb + act_gb + 1.5  # CUDA context overhead
        return {
            "estimated_params": params,
            "estimated_total_gb": round(total_est, 2),
            "recommended_gpu": (
                "1x T4 (16 GB) / L4 / RTX 3090 / 4090 / A10G (24 GB)"
                if total_est <= 14.0
                else "1x A10G / RTX 3090 / 4090 (24 GB) or A100 (40/80 GB)"
            ),
            "note": "Planning heuristic only; measure exact peak memory with torch.cuda.max_memory_allocated().",
        }

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> GlossToPoseConfig:
        raw_cb = data.get("codebook_sizes", {})
        cb: dict[SemanticPart, int] = {p: int(raw_cb.get(p, 512)) for p in PART_ORDER}
        kwargs = dict(data)
        kwargs["codebook_sizes"] = cb
        cfg = cls(**kwargs)
        cfg.validate()
        return cfg


def build_gloss_to_pose_model(config: GlossToPoseConfig) -> Any:
    """Instantiate the real PyTorch `GlossToPoseTransformer` `nn.Module`."""
    torch, nn, F = _require_torch()
    config.validate()

    class SinusoidalPositionalEncoding(nn.Module):
        def __init__(self, d_model: int, max_len: int = 512) -> None:
            super().__init__()
            pe = torch.zeros(max_len, d_model)
            pos = torch.arange(0, max_len, dtype=torch.float32).unsqueeze(1)
            div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
            pe[:, 0::2] = torch.sin(pos * div)
            pe[:, 1::2] = torch.cos(pos * div)
            self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

        def forward(self, x: Any) -> Any:
            return x + self.pe[:, : x.shape[1]].to(dtype=x.dtype)

    class GlossToPoseTransformer(nn.Module):
        """Autoregressive encoder-decoder Transformer over 4 disentangled pose token streams."""

        def __init__(self, cfg: GlossToPoseConfig) -> None:
            super().__init__()
            self.config = cfg
            self.part_pad_ids = {p: cfg.codebook_sizes[p] for p in PART_ORDER}
            self.part_bos_ids = {p: cfg.codebook_sizes[p] + 1 for p in PART_ORDER}
            self.part_eos_ids = {p: cfg.codebook_sizes[p] + 2 for p in PART_ORDER}

            # Conditioning encoder embeddings.
            self.gloss_embed = nn.Embedding(cfg.gloss_vocab_size, cfg.d_model, padding_idx=0)
            self.nmm_embed = nn.Embedding(cfg.nmm_vocab_size, cfg.d_model)
            self.enc_pos = SinusoidalPositionalEncoding(cfg.d_model, max_len=max(cfg.max_gloss_len, 128))
            self.dec_pos = SinusoidalPositionalEncoding(cfg.d_model, max_len=max(cfg.max_pose_tokens + 4, 512))

            enc_layer = nn.TransformerEncoderLayer(
                d_model=cfg.d_model,
                nhead=cfg.nhead,
                dim_feedforward=cfg.dim_feedforward,
                dropout=cfg.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=cfg.num_encoder_layers)

            # Separate embedding tables per pose part (summed into shared decoder d_model).
            self.part_embeds = nn.ModuleDict(
                {
                    p: nn.Embedding(
                        cfg.codebook_sizes[p] + 3,
                        cfg.d_model,
                        padding_idx=self.part_pad_ids[p],
                    )
                    for p in PART_ORDER
                }
            )
            self.dec_input_norm = nn.LayerNorm(cfg.d_model)

            dec_layer = nn.TransformerDecoderLayer(
                d_model=cfg.d_model,
                nhead=cfg.nhead,
                dim_feedforward=cfg.dim_feedforward,
                dropout=cfg.dropout,
                activation="gelu",
                batch_first=True,
                norm_first=True,
            )
            self.decoder = nn.TransformerDecoder(dec_layer, num_layers=cfg.num_decoder_layers)

            self.part_heads = nn.ModuleDict(
                {p: nn.Linear(cfg.d_model, cfg.codebook_sizes[p] + 3) for p in PART_ORDER}
            )
            self.duration_head = nn.Sequential(
                nn.Linear(cfg.d_model, cfg.d_model // 2),
                nn.GELU(),
                nn.Linear(cfg.d_model // 2, 1),
                nn.Softplus(),
            )

        def encode_condition(
            self,
            gloss_ids: Any,
            nmm_ids: Any,
            gloss_mask: Any | None = None,
        ) -> tuple[Any, Any]:
            """Encode gloss + NMM conditioning sequence and predict per-token latent durations."""
            g_emb = self.gloss_embed(gloss_ids)
            if nmm_ids.shape[1] == 1:
                n_emb = self.nmm_embed(nmm_ids).expand(-1, g_emb.shape[1], -1)
            else:
                # Pool or align NMM tags broadcast across gloss sequence length.
                n_seq = self.nmm_embed(nmm_ids)
                if n_seq.shape[1] == g_emb.shape[1]:
                    n_emb = n_seq
                else:
                    n_emb = n_seq.mean(dim=1, keepdim=True).expand(-1, g_emb.shape[1], -1)

            src = self.enc_pos(g_emb + n_emb)
            src_key_padding_mask = None if gloss_mask is None else ~gloss_mask.bool()
            memory = self.encoder(src, src_key_padding_mask=src_key_padding_mask)
            pred_token_durations = self.duration_head(memory).squeeze(-1)  # (B, L)
            if gloss_mask is not None:
                pred_token_durations = pred_token_durations * gloss_mask.float()
            return memory, pred_token_durations

        def forward(
            self,
            gloss_ids: Any,
            nmm_ids: Any,
            target_tokens: Mapping[SemanticPart, Any],
            *,
            gloss_mask: Any | None = None,
            target_lengths: Any | None = None,
            target_masks: Mapping[SemanticPart, Any] | None = None,
        ) -> dict[str, Any]:
            """Teacher-forced training forward returning cross-entropy + duration losses."""
            memory, pred_tok_dur = self.encode_condition(gloss_ids, nmm_ids, gloss_mask=gloss_mask)
            B, T_l = target_tokens["body"].shape
            device = gloss_ids.device

            # Preserve aligned time slots. Missing observations are ignored, not fake code labels.
            if target_lengths is None:
                target_lengths = torch.full((B,), T_l, dtype=torch.long, device=device)
            if target_lengths.shape != (B,) or ((target_lengths < 1) | (target_lengths > T_l)).any():
                raise ValueError("Invalid latent target lengths.")
            positions = torch.arange(T_l, device=device)[None, :]
            within = positions < target_lengths[:, None]
            dec_in = torch.zeros((B, T_l + 1, self.config.d_model), device=device, dtype=memory.dtype)
            targets_shifted: dict[SemanticPart, Any] = {}
            for p in PART_ORDER:
                tok = target_tokens[p]
                if tok.shape != (B, T_l):
                    raise ValueError("All part streams must have aligned token shapes.")
                observed = within & (tok != -1)
                if target_masks is not None:
                    if target_masks[p].shape != tok.shape:
                        raise ValueError("Latent target mask shape does not match tokens.")
                    observed = observed & target_masks[p].bool()
                if ((tok[observed] < 0) | (tok[observed] >= self.config.codebook_sizes[p])).any():
                    raise ValueError("Observed target contains an invalid codebook index.")
                pad = self.part_pad_ids[p]
                cleaned = tok.masked_fill(~observed, pad)
                bos = torch.full((B, 1), self.part_bos_ids[p], dtype=torch.long, device=device)
                pad_col = torch.full((B, 1), pad, dtype=torch.long, device=device)
                inp_p = torch.cat([bos, cleaned], dim=1)
                tgt_p = torch.cat([cleaned, pad_col], dim=1)
                end = torch.where(observed, positions + 1, 0).amax(dim=1)
                tgt_p.scatter_(1, end[:, None], self.part_eos_ids[p])
                dec_in = dec_in + self.part_embeds[p](inp_p)
                targets_shifted[p] = tgt_p

            dec_in = self.dec_pos(self.dec_input_norm(dec_in))
            seq_len = T_l + 1
            causal_mask = torch.triu(
                torch.ones((seq_len, seq_len), dtype=torch.bool, device=device), diagonal=1
            )
            mem_pad_mask = None if gloss_mask is None else ~gloss_mask.bool()
            hidden = self.decoder(
                dec_in,
                memory,
                tgt_mask=causal_mask,
                memory_key_padding_mask=mem_pad_mask,
            )

            logits: dict[SemanticPart, Any] = {}
            ce_losses: dict[str, Any] = {}
            total_ce = hidden.new_tensor(0.0)
            for p in PART_ORDER:
                part_logits = self.part_heads[p](hidden)
                logits[p] = part_logits
                ce = F.cross_entropy(
                    part_logits.reshape(-1, part_logits.shape[-1]),
                    targets_shifted[p].reshape(-1),
                    ignore_index=self.part_pad_ids[p],
                )
                ce_losses[f"{p}_ce"] = ce
                total_ce = total_ce + ce / len(PART_ORDER)

            pred_seq_dur = pred_tok_dur.sum(dim=1)  # (B,)
            if target_lengths is not None:
                dur_loss = F.smooth_l1_loss(pred_seq_dur, target_lengths.float())
            else:
                dur_loss = F.smooth_l1_loss(pred_seq_dur, torch.full_like(pred_seq_dur, float(T_l)))

            total_loss = total_ce + self.config.duration_loss_weight * dur_loss
            return {
                "loss": total_loss,
                "ce_loss": total_ce,
                "duration_loss": dur_loss,
                "loss_breakdown": {**ce_losses, "duration": dur_loss, "total": total_loss},
                "logits": logits,
                "targets_shifted": targets_shifted,
                "pred_token_durations": pred_tok_dur,
            }

        @torch.no_grad()
        def generate(
            self,
            gloss_ids: Any,
            nmm_ids: Any,
            *,
            gloss_mask: Any | None = None,
            max_steps: int | None = None,
            temperature: float = 0.8,
        ) -> dict[SemanticPart, Any]:
            """Generate aligned code indices; -1 marks ended/missing parts, never EOS-as-code."""
            self.eval()
            memory, pred_tok_dur = self.encode_condition(gloss_ids, nmm_ids, gloss_mask=gloss_mask)
            B = gloss_ids.shape[0]
            device = gloss_ids.device
            predicted = pred_tok_dur.sum(dim=1).round().long().clamp(min=1, max=self.config.max_pose_tokens)
            if max_steps is not None and max_steps < 1:
                raise ValueError("max_steps must be positive.")
            if max_steps is not None:
                predicted = predicted.clamp(max=max_steps)
            limit = int(predicted.max().item())
            generated: dict[SemanticPart, list[Any]] = {p: [] for p in PART_ORDER}
            cur_inputs = {p: torch.full((B, 1), self.part_bos_ids[p], dtype=torch.long, device=device) for p in PART_ORDER}
            mem_pad_mask = None if gloss_mask is None else ~gloss_mask.bool()
            finished = {p: torch.zeros(B, dtype=torch.bool, device=device) for p in PART_ORDER}

            for step in range(limit):
                step_len = cur_inputs["body"].shape[1]
                dec_in = torch.zeros((B, step_len, self.config.d_model), device=device, dtype=memory.dtype)
                for p in PART_ORDER:
                    dec_in = dec_in + self.part_embeds[p](cur_inputs[p])
                dec_in = self.dec_pos(self.dec_input_norm(dec_in))
                causal_mask = torch.triu(torch.ones((step_len, step_len), dtype=torch.bool, device=device), diagonal=1)
                hidden = self.decoder(dec_in, memory, tgt_mask=causal_mask, memory_key_padding_mask=mem_pad_mask)
                last_h = hidden[:, -1, :]
                for p in PART_ORDER:
                    ended = finished[p] | (step >= predicted)
                    logits_p = self.part_heads[p](last_h).clone()
                    logits_p[:, self.part_pad_ids[p]] = -torch.inf
                    logits_p[:, self.part_bos_ids[p]] = -torch.inf
                    if temperature <= 0.0:
                        next_tok = torch.argmax(logits_p, dim=-1)
                    else:
                        next_tok = torch.multinomial(F.softmax(logits_p / temperature, dim=-1), num_samples=1).squeeze(-1)
                    eos = next_tok == self.part_eos_ids[p]
                    finished[p] = ended | eos
                    generated[p].append(next_tok.masked_fill(finished[p], -1))
                    cur_inputs[p] = torch.cat([cur_inputs[p], next_tok.masked_fill(finished[p], self.part_pad_ids[p]).unsqueeze(1)], dim=1)
                if all(done.all() for done in finished.values()):
                    break
            result = {p: torch.stack(generated[p], dim=1) for p in PART_ORDER}
            present = torch.stack([result[p] >= 0 for p in PART_ORDER]).any(dim=(0, 1))
            width = int(torch.where(present, torch.arange(present.numel(), device=device) + 1, 0).max().item())
            return {p: seq[:, :width] for p, seq in result.items()}

    return GlossToPoseTransformer(config)


def cosine_warmup_lr(step: int, total_steps: int, warmup_steps: int, base_lr: float, min_lr_ratio: float = 0.05) -> float:
    """Linear warmup followed by cosine decay learning-rate multiplier."""
    if total_steps <= 0:
        return base_lr
    if step < warmup_steps:
        return base_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    progress = min(1.0, max(0.0, progress))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def _resolve_dataset_and_provenance(
    *,
    track: str,
    data_path: str,
    data_source: str,
    max_frames: int,
    max_samples: int | None,
) -> tuple[ProvenanceReport, str, Any | None]:
    """Validate provenance unconditionally; instantiate dataset only when not dry-running."""
    resolved_track = validate_track(track)
    source = data_source.lower()
    lower_data = data_path.lower()
    if source == "auto":
        source = "glosl-isl" if ("glosl-isl" in lower_data or "glosl_isl" in lower_data or "glosl" in lower_data) else "lexicon"

    if source == "glosl-isl":
        report = guard_glosl_isl_access(resolved_track)
        return report, source, None
    report = validate_manifest_file(data_path, track=resolved_track)
    return report, source, None


def train_gloss_to_pose(args: argparse.Namespace) -> int:
    """Run real Stage-2 Gloss-to-Pose training loop with provenance sidecar stamping."""
    selected_dataset = prepare_heldout_dataset(args)
    if selected_dataset is not None:
        require_new_output(args.out)
    torch, _nn, _F = _require_torch()
    if selected_dataset is not None:
        torch.manual_seed(20261229)
    else:
        print("Warning: legacy training route; held-out selection is not enforced.", file=sys.stderr)
    if not args.vqvae_checkpoint:
        raise ValueError(
            "Real training requires --vqvae-checkpoint pointing to a trained Stage-1 "
            "DisentangledPoseVQVAE checkpoint (this scaffold does not bundle pretrained weights). "
            "Use --dry-run to validate config and provenance without training."
        )

    vq_ckpt_path = Path(args.vqvae_checkpoint)
    if not vq_ckpt_path.is_file():
        raise FileNotFoundError(f"Stage-1 VQ-VAE checkpoint not found: {vq_ckpt_path}")

    # Load & verify provenance BEFORE opening any training shards.
    if selected_dataset is not None:
        report, source = selected_dataset.provenance, "lexicon"
    else:
        report, source, _ = _resolve_dataset_and_provenance(
            track=args.track,
            data_path=args.data,
            data_source=args.data_source,
            max_frames=args.max_frames,
            max_samples=args.max_samples,
        )

    # Also enforce Stage-1 VQ-VAE provenance sidecar matches track (prevent NC->commercial bleed!).
    vq_meta_path = vq_ckpt_path.with_name(f"{vq_ckpt_path.name}.meta.json")
    tokenizer_binding = None
    if args.track == "commercial":
        if not vq_meta_path.is_file():
            raise ProvenanceViolationError(
                f"PROVENANCE WALL BLOCKED (track='commercial'): missing Stage-1 provenance sidecar "
                f"'{vq_meta_path}'. Cannot verify VQ-VAE weights are commercial-safe."
            )
        if selected_dataset is not None:
            vq_meta, tokenizer_sidecar_sha = _read_json(vq_meta_path)
        else:
            vq_meta = json.loads(vq_meta_path.read_text(encoding="utf-8"))
        if vq_meta.get("commercial_safe") is not True or vq_meta.get("training_track") != "commercial":
            raise ProvenanceViolationError(
                f"PROVENANCE WALL BLOCKED (track='commercial'): Stage-1 VQ-VAE checkpoint "
                f"'{vq_ckpt_path}' is NOT commercial_safe (training_track={vq_meta.get('training_track')!r})."
            )

    if selected_dataset is not None:
        tokenizer_sha = checkpoint_sha256(vq_ckpt_path)
        if (vq_meta.get("heldout_training") != selected_dataset.boundary
                or vq_meta.get("checkpoint_sha256") != tokenizer_sha
                or vq_meta.get("model_type") != "DisentangledPoseVQVAE"
                or vq_meta.get("temporal_contract") != "true_frames_masked_v1"
                or vq_meta.get("landmark_contract") != "observed_points_v1"):
            raise ValueError("Stage-1 checkpoint does not match reviewed training selection")
        tokenizer_binding = {"checkpoint_sha256": tokenizer_sha, "sidecar_sha256": tokenizer_sidecar_sha}
        dataset = selected_dataset
    elif source == "glosl-isl":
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
    vq_payload = torch.load(vq_ckpt_path, map_location=device, weights_only=True)
    if selected_dataset is not None and (
            not isinstance(vq_payload, dict)
            or vq_payload.get("heldout_training") != selected_dataset.boundary
            or vq_payload.get("config") != vq_meta.get("model_config")
            or vq_payload.get("training_track") != "commercial"
            or vq_payload.get("commercial_safe") is not True
            or tokenizer_binding["checkpoint_sha256"] != checkpoint_sha256(vq_ckpt_path)
            or tokenizer_binding["sidecar_sha256"] != checkpoint_sha256(vq_meta_path)):
        raise ValueError("Stage-1 checkpoint payload does not match reviewed training selection")
    if (vq_payload.get("temporal_contract") != "true_frames_masked_v1" or vq_payload.get("landmark_contract") != "observed_points_v1") and not getattr(args, "allow_legacy_vqvae", False):
        raise ValueError("Legacy VQ-VAE uses old padding or landmark-mask semantics; retrain Stage 1 or explicitly pass --allow-legacy-vqvae for experimental comparison.")
    vq_cfg = VQVAEConfig.from_dict(vq_payload["config"])
    vqvae = build_disentangled_vqvae(vq_cfg).to(device)
    vqvae.load_state_dict(vq_payload["state_dict"])
    vqvae.eval()
    for param in vqvae.parameters():
        param.requires_grad_(False)

    model_cfg = GlossToPoseConfig(
        gloss_vocab_size=max(len(dataset.vocab) + 16, args.min_vocab_size),
        codebook_sizes=vq_cfg.codebook_sizes(),
        d_model=args.d_model,
        nhead=args.nhead,
        num_encoder_layers=args.num_encoder_layers,
        num_decoder_layers=args.num_decoder_layers,
        dim_feedforward=args.dim_feedforward,
        max_pose_tokens=max(4, (args.max_frames + vq_cfg.temporal_downsample - 1) // vq_cfg.temporal_downsample + 4),
        temporal_downsample=vq_cfg.temporal_downsample,
    )
    model = build_gloss_to_pose_model(model_cfg).to(device)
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
    scaler = (
        torch.amp.GradScaler("cuda", enabled=use_scaler)
        if hasattr(torch, "amp") and hasattr(torch.amp, "GradScaler")
        else torch.cuda.amp.GradScaler(enabled=use_scaler)
    )

    global_step = 0
    last_loss = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        for batch in loader:
            lr_now = cosine_warmup_lr(global_step, total_steps, warmup_steps, args.lr)
            for pg in optimizer.param_groups:
                pg["lr"] = lr_now

            parts = {p: batch["parts"][p].to(device) for p in PART_ORDER}
            part_masks = {p: batch["part_masks"][p].to(device) for p in PART_ORDER}
            gloss_ids = batch["gloss_ids"].to(device)
            gloss_mask = batch["gloss_mask"].to(device)
            nmm_ids = batch["nmm_ids"].to(device)
            lengths = batch["lengths"].to(device)
            lengths_l = (lengths + vq_cfg.temporal_downsample - 1) // vq_cfg.temporal_downsample

            with torch.no_grad():
                target_tokens, target_masks = vqvae.encode_with_masks(parts, part_masks=part_masks, lengths=lengths,
                    landmark_masks={p: batch["landmark_masks"][p].to(device) for p in PART_ORDER})

            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                out = model(
                    gloss_ids=gloss_ids,
                    nmm_ids=nmm_ids,
                    target_tokens=target_tokens,
                    gloss_mask=gloss_mask,
                    target_lengths=lengths_l,
                    target_masks=target_masks,
                )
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
            global_step += 1

        avg_loss = epoch_loss / max(1, len(loader))
        print(f"epoch={epoch}/{args.epochs} avg_loss={avg_loss:.4f} last_lr={optimizer.param_groups[0]['lr']:.2e}")

    out_path = Path(args.out)
    if selected_dataset is not None:
        if (tokenizer_binding["checkpoint_sha256"] != checkpoint_sha256(vq_ckpt_path)
                or tokenizer_binding["sidecar_sha256"] != checkpoint_sha256(vq_meta_path)):
            raise ValueError("Stage-1 tokenizer bytes changed during training")
        require_new_output(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "config": model_cfg.to_dict(),
            "temporal_contract": "true_frames_masked_v1",
            "landmark_contract": "observed_points_v1",
            "vqvae_landmark_contract": vq_payload.get("landmark_contract", "legacy"),
            "vqvae_temporal_contract": vq_payload.get("temporal_contract", "legacy"),
            "vqvae_config": vq_cfg.to_dict(),
            "vocab": dataset.vocab.to_dict(),
            "state_dict": model.state_dict(),
            "heldout_training": selected_dataset.boundary if selected_dataset is not None else None,
            "tokenizer_binding": tokenizer_binding,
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
            "tokenizer_binding": tokenizer_binding,
            "checkpoint_sha256": checkpoint_sha256(out_path) if selected_dataset is not None else None,
            "seed": 20261229 if selected_dataset is not None else None,
            "model_type": "GlossToPoseTransformer",
            "temporal_contract": "true_frames_masked_v1",
            "landmark_contract": "observed_points_v1",
            "vqvae_landmark_contract": vq_payload.get("landmark_contract", "legacy"),
            "vqvae_temporal_contract": vq_payload.get("temporal_contract", "legacy"),
            "model_config": model_cfg.to_dict(),
            "vqvae_checkpoint": vq_ckpt_path.as_posix(),
            "training_config": {
                "epochs": args.epochs,
                "batch_size": args.batch_size,
                "lr": args.lr,
                "precision": effective_precision,
                "max_frames": args.max_frames,
                "steps": global_step,
                "last_step_loss": round(last_loss, 6),
            },
        },
    )
    print(f"Saved checkpoint: {out_path}")
    print(f"Saved provenance sidecar: {sidecar}")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Train or dry-run validate the Gloss/NMM-conditioned autoregressive Transformer."
    )
    parser.add_argument("--allow-legacy-vqvae", action="store_true", help="Explicit experimental override for old Stage-1 padding/mask semantics; retraining recommended.")
    parser.add_argument(
        "--track",
        required=True,
        choices=VALID_TRACKS,
        help="Strict license track: 'commercial' or 'research_nc'.",
    )
    parser.add_argument(
        "--data",
        required=True,
        help="Manifest JSON path (commercial) or glosl-isl shard directory/identifier (research_nc).",
    )
    parser.add_argument(
        "--data-source",
        default="auto",
        choices=("auto", "lexicon", "glosl-isl"),
        help="Dataset loader backend (auto-detects glosl-isl paths).",
    )
    parser.add_argument(
        "--out",
        required=True,
        help="Output checkpoint path (writes `<out>.meta.json` provenance sidecar on real training).",
    )
    parser.add_argument("--vqvae-checkpoint", default=None, help="Trained Stage-1 DisentangledPoseVQVAE `.pt` checkpoint.")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--max-frames", type=int, default=256)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--min-vocab-size", type=int, default=512)
    parser.add_argument("--d-model", type=int, default=512)
    parser.add_argument("--nhead", type=int, default=8)
    parser.add_argument("--num-encoder-layers", type=int, default=4)
    parser.add_argument("--num-decoder-layers", type=int, default=6)
    parser.add_argument("--dim-feedforward", type=int, default=2048)
    parser.add_argument("--precision", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate provenance wall and print architecture + VRAM plan without requiring torch or writing weights.",
    )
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
                report, source, _ = _resolve_dataset_and_provenance(
                    track=args.track,
                    data_path=args.data,
                    data_source=args.data_source,
                    max_frames=args.max_frames,
                    max_samples=args.max_samples,
                )
        except (ProvenanceViolationError, FileNotFoundError, ValueError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1

        vq_cfg = VQVAEConfig()
        model_cfg = GlossToPoseConfig(
            gloss_vocab_size=args.min_vocab_size,
            codebook_sizes=vq_cfg.codebook_sizes(),
            d_model=args.d_model,
            nhead=args.nhead,
            num_encoder_layers=args.num_encoder_layers,
            num_decoder_layers=args.num_decoder_layers,
            dim_feedforward=args.dim_feedforward,
            max_pose_tokens=max(4, args.max_frames // vq_cfg.temporal_downsample + 4),
            temporal_downsample=vq_cfg.temporal_downsample,
        )
        output = {
            "mode": "dry_run_only_no_weights_written",
            "heldout_training": selected_dataset.boundary if selected_dataset is not None else None,
            "data_source": source,
            "checkpoint_target": Path(args.out).as_posix(),
            "provenance": report.to_dict(),
            "model_config": model_cfg.to_dict(),
            "vram_plan": model_cfg.estimate_vram_gb(
                batch_size=args.batch_size,
                mixed_precision=args.precision in {"bf16", "fp16"},
            ),
            "vqvae_estimated_parameters": vq_cfg.estimate_parameter_count(),
        }
        print(json.dumps(output, indent=2, ensure_ascii=False))
        return 0

    try:
        return train_gloss_to_pose(args)
    except (ProvenanceViolationError, FileNotFoundError, ValueError, ImportError, RuntimeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

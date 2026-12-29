"""Explicit train-only loader integration for the optional held-out contract.

Preflight hashes all split artifacts to check integrity, but the fitting loader
only decodes binary poses in the train selection. Immutable, private input
storage remains required; this is a correctness contract, not a security wall.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from .dataset import LexiconManifestDataset
from .evaluation_gate import _check_artifact
from .heldout_selection import (
    FrozenTrainVocabulary, HeldoutSelectionError, build_heldout_plan,
    open_train_selection,
)
from .provenance import validate_manifest


class _TrainingVocabulary:
    """Adapter to the legacy loader interface without a mutable add method."""
    def __init__(self, frozen: FrozenTrainVocabulary):
        self._frozen = frozen

    def encode(self, glosses, *, add_bos_eos=True):
        return list(self._frozen.encode(tuple(glosses), add_bos_eos=add_bos_eos))

    def to_dict(self):
        return {"tokens": list(self._frozen.tokens)}

    def __len__(self):
        return len(self._frozen.tokens)


class HeldoutTrainingDataset(LexiconManifestDataset):
    """Exact train partition only; no silent skips or preview fallback."""
    def __init__(self, manifest_path, ledger_path, expected_plan_sha256, *, max_frames):
        self.manifest_path = Path(manifest_path)
        self.base_dir = self.manifest_path.parent.resolve()
        plan = build_heldout_plan(self.manifest_path, ledger_path)
        if plan.plan_sha256 != expected_plan_sha256:
            raise HeldoutSelectionError("held-out plan commitment changed")
        selected = open_train_selection(plan, self.manifest_path, ledger_path)
        self.track = "commercial"
        self.max_frames = max_frames
        self.vocab = _TrainingVocabulary(selected.vocabulary)
        self.boundary = {
            "mode": "heldout_train_only_v1",
            "plan_sha256": plan.plan_sha256,
            "partition_sha256": selected.partition_sha256,
            "manifest_sha256": plan.manifest_sha256,
            "consent_ledger_sha256": plan.consent_ledger_sha256,
            "vocabulary": self.vocab.to_dict(),
            "train_rows": len(selected.row_indices),
        }
        snapshot = selected.as_manifest()
        self.provenance = validate_manifest(snapshot, track=self.track,
                                             manifest_ref=self.manifest_path.as_posix())
        items = []
        for entry in snapshot["entries"]:
            if entry.get("example_only") or entry["official_split"] != "train":
                raise HeldoutSelectionError("invalid training row")
            path = self.base_dir / entry["pose_path"]
            if path.suffix.lower() != ".pose":
                raise HeldoutSelectionError("binary pose required for held-out training")
            items.append({
                "id": entry["id"], "dataset": entry["source_dataset"],
                "license": entry["license"], "commercial_safe": self.provenance.commercial_safe,
                "gloss": entry["gloss"].strip().upper(),
                "nmm_default": list(entry.get("nmm_default") or ["neutral"]),
                "fps": float(entry.get("fps") or 30.0), "path": path,
                "rel": entry["pose_path"], "sha256": entry["pose_sha256"],
            })
        self.items = tuple(items)

    def __getitem__(self, idx):
        item = self.items[idx]
        if _check_artifact(self.base_dir, item["rel"], item["sha256"]):
            raise HeldoutSelectionError("train artifact changed since selection")
        return super().__getitem__(idx)


def add_heldout_arguments(parser):
    parser.add_argument("--heldout-consent-ledger", help="Private reviewed consent ledger, requires plan SHA.")
    parser.add_argument("--heldout-plan-sha256", help="Expected frozen reviewed plan SHA-256.")


def prepare_heldout_dataset(args):
    """Both flags required; incompatible routes and overrides fail closed."""
    ledger = getattr(args, "heldout_consent_ledger", None)
    expected = getattr(args, "heldout_plan_sha256", None)
    if ledger is None and expected is None:
        return None
    if not ledger or not expected:
        raise HeldoutSelectionError("both held-out consent ledger and plan SHA required")
    if type(args.max_frames) is not int or args.max_frames < 1:
        raise HeldoutSelectionError("positive max_frames required")
    if (args.track != "commercial" or args.data_source not in ("auto", "lexicon")
            or getattr(args, "max_samples", None) is not None
            or getattr(args, "allow_legacy_vqvae", False)):
        raise HeldoutSelectionError("held-out training requires full commercial lexicon selection without legacy overrides")
    return HeldoutTrainingDataset(args.data, ledger, expected, max_frames=args.max_frames)


def checkpoint_sha256(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def require_new_output(path):
    path = Path(path)
    sidecar = path.with_name(path.name + ".meta.json")
    if any(p.exists() or p.is_symlink() for p in (path, sidecar)):
        raise HeldoutSelectionError("held-out training requires a new output path")

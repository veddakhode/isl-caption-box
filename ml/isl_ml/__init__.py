"""MIT-licensed Level-3 neural training scaffold for isl-caption-box.

Important notice:
    This package ships architecture, dataset loaders, license-provenance enforcement,
    and CaptionPlan v1.0.0 export utilities ONLY. No pretrained weights and no
    non-commercial datasets are bundled or fabricated.
"""

from typing import Any

__all__ = [
    "FEATURE_DIM_TOTAL",
    "PART_DIMS",
    "PART_LANDMARK_COUNTS",
    "PART_ORDER",
    "PART_SLICES",
    "POSE_COORDS",
    "ProvenanceReport",
    "ProvenanceViolationError",
    "SemanticPart",
    "Track",
    "VALID_TRACKS",
    "build_checkpoint_provenance",
    "validate_dataset_records",
    "validate_manifest",
    "validate_manifest_file",
    "write_checkpoint_provenance",
]

__version__ = "0.1.0"

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    "ProvenanceReport": (".provenance", "ProvenanceReport"),
    "ProvenanceViolationError": (".provenance", "ProvenanceViolationError"),
    "Track": (".provenance", "Track"),
    "VALID_TRACKS": (".provenance", "VALID_TRACKS"),
    "build_checkpoint_provenance": (".provenance", "build_checkpoint_provenance"),
    "validate_dataset_records": (".provenance", "validate_dataset_records"),
    "validate_manifest": (".provenance", "validate_manifest"),
    "validate_manifest_file": (".provenance", "validate_manifest_file"),
    "write_checkpoint_provenance": (".provenance", "write_checkpoint_provenance"),
    "FEATURE_DIM_TOTAL": (".dataset", "FEATURE_DIM_TOTAL"),
    "PART_DIMS": (".dataset", "PART_DIMS"),
    "PART_LANDMARK_COUNTS": (".dataset", "PART_LANDMARK_COUNTS"),
    "PART_ORDER": (".dataset", "PART_ORDER"),
    "PART_SLICES": (".dataset", "PART_SLICES"),
    "POSE_COORDS": (".dataset", "POSE_COORDS"),
    "SemanticPart": (".dataset", "SemanticPart"),
}


def __getattr__(name: str) -> Any:
    if name in _LAZY_EXPORTS:
        import importlib

        mod_name, attr_name = _LAZY_EXPORTS[name]
        module = importlib.import_module(mod_name, __name__)
        return getattr(module, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

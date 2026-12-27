"""Strict commercial vs. research_nc license-provenance wall for isl-ml.

Mirrors the policy in `docs/LICENSES_AND_DATA.md`:
  - `commercial` track: strictly permits MIT, Apache-2.0, CC0 1.0, CC BY 4.0,
    BSD-2-Clause, BSD-3-Clause, and consented-commercial captures ONLY.
    Refuses CC BY-NC*, GPL/LGPL/AGPL, unknown/unlicensed datasets, and known
    non-commercial or copyleft sources (`iSign`, `ISLTranslate`, `glosl-isl`,
    `ISL-Fingerspelling`, `pose-to-video`, `sign.mt`, `text_to_isl`, `Sign-Kit`,
    `CWASA`, `JASigning`).
  - `research_nc` track: permits non-commercial research datasets such as
    `pedroodb/glosl-isl` (CC BY-NC 4.0), while ALWAYS stamping exported
    checkpoint provenance metadata with `commercial_safe: false`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
from typing import Any, Literal, Mapping, Sequence

PROVENANCE_SCHEMA_VERSION = "1.0.0"

Track = Literal["commercial", "research_nc"]
VALID_TRACKS: tuple[Track, ...] = ("commercial", "research_nc")

# Canonical commercial-safe licenses allowed under `--track commercial`.
APPROVED_COMMERCIAL_LICENSES: dict[str, str] = {
    "mit": "MIT",
    "apache-2.0": "Apache-2.0",
    "apache 2.0": "Apache-2.0",
    "apache2": "Apache-2.0",
    "cc0-1.0": "CC0 1.0",
    "cc0 1.0": "CC0 1.0",
    "cc0": "CC0 1.0",
    "cc-by-4.0": "CC BY 4.0",
    "cc by 4.0": "CC BY 4.0",
    "cc-by-4": "CC BY 4.0",
    "cc by 4": "CC BY 4.0",
    "bsd-2-clause": "BSD-2-Clause",
    "bsd-3-clause": "BSD-3-Clause",
    "consented-commercial": "Consented-Commercial",
    "custom-consented-commercial": "Consented-Commercial",
}

# Patterns that are strictly forbidden in `--track commercial`.
BLOCKED_LICENSE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(?:^|[^a-z])nc(?:$|[^a-z])"), "non-commercial (NC) license"),
    (re.compile(r"non[\s\-_]*commercial"), "non-commercial license"),
    (re.compile(r"(?:^|[^a-z])(?:a|l)?gpl(?:$|[^a-z0-9])"), "copyleft (GPL/LGPL/AGPL) license"),
    (re.compile(r"copyleft"), "copyleft license"),
    (
        re.compile(r"(?:^|[^a-z])(?:unknown|unlicensed|none|proprietary|undetermined)(?:$|[^a-z])"),
        "unknown or unlicensed terms",
    ),
    (re.compile(r"all[\s\-_]*rights[\s\-_]*reserved"), "all-rights-reserved terms"),
)

# Dataset names / URL substrings excluded from `--track commercial` per docs/LICENSES_AND_DATA.md.
BLOCKED_COMMERCIAL_DATASETS: tuple[tuple[str, str], ...] = (
    ("isign", "Exploration-Lab/iSign (CC BY-NC-SA 4.0, non-commercial research only)"),
    ("isltranslate", "Exploration-Lab/ISLTranslate (CC BY-NC(-SA) 4.0, non-commercial research only)"),
    ("glosl-isl", "pedroodb/glosl-isl (CC BY-NC 4.0, derived from non-commercial sources)"),
    ("glosl_isl", "pedroodb/glosl-isl (CC BY-NC 4.0, derived from non-commercial sources)"),
    ("glosl", "pedroodb/glosl-isl (CC BY-NC 4.0, derived from non-commercial sources)"),
    ("isl-fingerspelling", "kirandevraj/ISL-Fingerspelling (CC BY-NC 4.0, non-commercial research only)"),
    ("isl_fingerspelling", "kirandevraj/ISL-Fingerspelling (CC BY-NC 4.0, non-commercial research only)"),
    ("pose-to-video", "sign-language-processing/pose-to-video (CC BY-NC 4.0)"),
    ("sign.mt", "sign.mt (CC BY-NC(-SA) 4.0)"),
    ("text_to_isl", "shoebham/text_to_isl (GPL-2.0 copyleft)"),
    ("text-to-isl", "shoebham/text_to_isl (GPL-2.0 copyleft)"),
    ("sign-kit", "spectre900/Sign-Kit-* (no license / all rights reserved)"),
    ("sign_kit", "spectre900/Sign-Kit-* (no license / all rights reserved)"),
    ("cwasa", "CWASA (remote-only commercial terms)"),
    ("jasigning", "JASigning (remote-only commercial terms)"),
)

# Known default license metadata for research_nc sources when omitted.
KNOWN_NON_COMMERCIAL_LICENSES: dict[str, str] = {
    "glosl-isl": "CC BY-NC 4.0",
    "glosl_isl": "CC BY-NC 4.0",
    "pedroodb/glosl-isl": "CC BY-NC 4.0",
    "isign": "CC BY-NC-SA 4.0",
    "exploration-lab/isign": "CC BY-NC-SA 4.0",
    "isltranslate": "CC BY-NC-SA 4.0",
    "exploration-lab/isltranslate": "CC BY-NC-SA 4.0",
    "isl-fingerspelling": "CC BY-NC 4.0",
    "kirandevraj/isl-fingerspelling": "CC BY-NC 4.0",
}

# Known commercial-safe canonical license hints (used only for reporting, never to bypass missing licenses).
KNOWN_COMMERCIAL_SOURCE_HINTS: dict[str, str] = {
    "include": "CC BY 4.0",
    "ai4bharat/include": "CC BY 4.0",
    "isl-csltr": "CC BY 4.0",
    "isl_csltr": "CC BY 4.0",
}


class ProvenanceViolationError(ValueError):
    """Raised when a dataset, entry, or license violates the active training track policy."""


@dataclass(frozen=True)
class DatasetProvenanceRecord:
    """Normalized provenance record for a single dataset referenced in training."""

    name: str
    license: str
    commercial_safe: bool
    source_url: str = ""
    attribution: str = ""
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "license": self.license,
            "commercial_safe": self.commercial_safe,
            "source_url": self.source_url,
            "attribution": self.attribution,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class ProvenanceReport:
    """Validated provenance summary stamped onto every exported checkpoint."""

    training_track: Track
    datasets: tuple[str, ...]
    licenses: tuple[str, ...]
    commercial_safe: bool
    records: tuple[DatasetProvenanceRecord, ...]
    source_manifests: tuple[str, ...] = ()
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": PROVENANCE_SCHEMA_VERSION,
            "training_track": self.training_track,
            "datasets": list(self.datasets),
            "licenses": list(self.licenses),
            "commercial_safe": self.commercial_safe,
            "provenance_verified": True,
            "source_manifests": list(self.source_manifests),
            "dataset_records": [rec.to_dict() for rec in self.records],
            "warnings": list(self.warnings),
        }


def validate_track(track: str) -> Track:
    """Normalize and validate the training track identifier."""
    cleaned = track.strip().lower()
    if cleaned not in VALID_TRACKS:
        raise ValueError(
            f"Invalid training track {track!r}. Expected one of {VALID_TRACKS}."
        )
    return cleaned  # type: ignore[return-value]


def _normalize_text(value: str) -> str:
    return re.sub(r"\s+", " ", value.strip().lower())


def match_blocked_dataset(*values: str) -> str | None:
    """Return the human-readable exclusion reason if any string names a blocked NC/GPL dataset."""
    for raw in values:
        if not raw:
            continue
        low = _normalize_text(raw)
        # Check exact path-token boundaries so unrelated words cannot false-trigger.
        for slug, reason in BLOCKED_COMMERCIAL_DATASETS:
            escaped = re.escape(slug)
            if re.search(rf"(?:^|[^a-z0-9]){escaped}(?:$|[^a-z0-9])", low):
                return reason
    return None


def classify_license(raw_license: str) -> tuple[str, bool, str]:
    """Return `(display_license, is_commercial_safe, reason)` for a license string."""
    cleaned = raw_license.strip()
    low = _normalize_text(cleaned)
    if not low:
        return ("UNKNOWN", False, "Empty or missing license identifier.")

    for pattern, label in BLOCKED_LICENSE_PATTERNS:
        if pattern.search(low):
            return (cleaned, False, f"License '{cleaned}' matches restricted {label}.")

    if low in APPROVED_COMMERCIAL_LICENSES:
        return (
            APPROVED_COMMERCIAL_LICENSES[low],
            True,
            "Approved commercial-safe license (docs/LICENSES_AND_DATA.md).",
        )

    return (
        cleaned,
        False,
        f"License '{cleaned}' is not in the commercial allowlist "
        f"({sorted(set(APPROVED_COMMERCIAL_LICENSES.values()))}).",
    )


def infer_research_license(name: str, source_url: str = "") -> str:
    """Infer a known NC license label for research_nc reporting; otherwise UNKNOWN."""
    for candidate in (name, source_url):
        low = _normalize_text(candidate)
        for key, lic in KNOWN_NON_COMMERCIAL_LICENSES.items():
            if key in low:
                return lic
    return "UNKNOWN"


def _evaluate_single_dataset(
    *,
    name: str,
    raw_license: str,
    explicit_commercial_safe: bool | None,
    source_url: str,
    attribution: str,
    track: Track,
) -> DatasetProvenanceRecord:
    dataset_name = name.strip() or "<unnamed-dataset>"
    blocked_reason = match_blocked_dataset(dataset_name, source_url)

    effective_license = raw_license.strip()
    if not effective_license and track == "research_nc":
        effective_license = infer_research_license(dataset_name, source_url)

    display_license, lic_safe, lic_reason = classify_license(effective_license)
    record_safe = lic_safe and (blocked_reason is None) and (explicit_commercial_safe is not False)

    reasons: list[str] = []
    if blocked_reason is not None:
        reasons.append(f"Dataset '{dataset_name}' is excluded from commercial track: {blocked_reason}.")
    if not lic_safe:
        reasons.append(lic_reason)
    if explicit_commercial_safe is False:
        reasons.append(f"Manifest marks '{dataset_name}' with commercial_safe=false.")

    combined_reason = " ".join(reasons) if reasons else lic_reason

    if track == "commercial" and not record_safe:
        raise ProvenanceViolationError(
            f"PROVENANCE WALL BLOCKED (track='commercial'): {combined_reason} "
            "See docs/LICENSES_AND_DATA.md. Do NOT mix non-commercial, copyleft, or unknown "
            "datasets into commercial builds. Use `--track research_nc` strictly for isolated "
            "non-commercial research."
        )

    return DatasetProvenanceRecord(
        name=dataset_name,
        license=display_license,
        commercial_safe=record_safe,
        source_url=source_url,
        attribution=attribution,
        reason=combined_reason,
    )


def validate_dataset_records(
    records: Sequence[Mapping[str, Any]],
    *,
    track: str,
    source_manifests: Sequence[str] = (),
) -> ProvenanceReport:
    """Validate an explicit list of dataset metadata dicts under the requested track."""
    resolved_track = validate_track(track)
    if not records:
        raise ProvenanceViolationError(
            f"Cannot validate provenance for track={resolved_track!r}: no datasets provided."
        )

    evaluated: list[DatasetProvenanceRecord] = []
    warnings: list[str] = []
    for rec in records:
        raw_name = str(rec.get("name") or rec.get("dataset") or rec.get("source_dataset") or "")
        raw_license = str(rec.get("license") or "")
        raw_flag = rec.get("commercial_safe")
        explicit_safe = raw_flag if isinstance(raw_flag, bool) else None
        source_url = str(rec.get("source_url") or "")
        attribution = str(rec.get("attribution") or "")
        evaluated.append(
            _evaluate_single_dataset(
                name=raw_name,
                raw_license=raw_license,
                explicit_commercial_safe=explicit_safe,
                source_url=source_url,
                attribution=attribution,
                track=resolved_track,
            )
        )

    datasets = tuple(sorted({r.name for r in evaluated}))
    licenses = tuple(sorted({r.license for r in evaluated}))
    all_records_safe = all(r.commercial_safe for r in evaluated)

    # Critical safety wall: ANY checkpoint trained under research_nc is stamped commercial_safe=False.
    commercial_safe = (resolved_track == "commercial") and all_records_safe

    if resolved_track == "research_nc":
        warnings.append(
            "NON-COMMERCIAL RESEARCH TRACK (`research_nc`): checkpoint MUST be stamped "
            "`commercial_safe: false` and MUST NOT be shipped or mixed into commercial builds."
        )
    if not all_records_safe and resolved_track == "research_nc":
        unsafe_names = sorted({r.name for r in evaluated if not r.commercial_safe})
        warnings.append(f"Restricted/non-commercial source(s) included: {', '.join(unsafe_names)}.")

    return ProvenanceReport(
        training_track=resolved_track,
        datasets=datasets,
        licenses=licenses,
        commercial_safe=commercial_safe,
        records=tuple(evaluated),
        source_manifests=tuple(source_manifests),
        warnings=tuple(warnings),
    )


def validate_manifest(
    manifest: Mapping[str, Any],
    *,
    track: str,
    manifest_ref: str = "<in-memory>",
) -> ProvenanceReport:
    """Validate a `data/lexicon/manifest.json` dict (or dataset manifest dict) against `track`.

    Supports both:
      1. `data/lexicon/manifest.json` layout (`datasets` dict + `entries` list), and
      2. ML dataset manifest layout (`datasets` list of dicts or top-level `dataset`/`license`).
    """
    resolved_track = validate_track(track)
    candidate_records: list[dict[str, Any]] = []
    warnings: list[str] = []

    datasets_field = manifest.get("datasets")
    dataset_defaults: dict[str, Mapping[str, Any]] = {}

    if isinstance(datasets_field, Mapping):
        for ds_name, meta in datasets_field.items():
            if isinstance(meta, Mapping):
                dataset_defaults[str(ds_name)] = meta
                candidate_records.append(
                    {
                        "name": str(ds_name),
                        "license": str(meta.get("license") or ""),
                        "commercial_safe": meta.get("commercial_safe"),
                        "source_url": str(meta.get("source_url") or ""),
                        "attribution": str(meta.get("attribution") or ""),
                    }
                )
            elif isinstance(meta, str):
                candidate_records.append({"name": str(ds_name), "license": meta})
    elif isinstance(datasets_field, Sequence) and not isinstance(datasets_field, (str, bytes)):
        for item in datasets_field:
            if isinstance(item, Mapping):
                ds_name = str(item.get("name") or item.get("id") or item.get("source_dataset") or "")
                if ds_name:
                    dataset_defaults[ds_name] = item
                candidate_records.append(dict(item))
            elif isinstance(item, str):
                candidate_records.append({"name": item, "license": ""})

    entries_field = manifest.get("entries")
    example_only_count = 0
    if isinstance(entries_field, Sequence) and not isinstance(entries_field, (str, bytes)):
        for entry in entries_field:
            if not isinstance(entry, Mapping):
                continue
            if entry.get("example_only") is True:
                example_only_count += 1
            ds_name = str(entry.get("source_dataset") or entry.get("dataset") or "")
            parent = dataset_defaults.get(ds_name, {})
            entry_license = str(entry.get("license") or parent.get("license") or "")
            entry_safe = entry.get("commercial_safe")
            if entry_safe is None and isinstance(parent.get("commercial_safe"), bool):
                entry_safe = parent["commercial_safe"]
            entry_url = str(entry.get("source_url") or parent.get("source_url") or "")
            entry_attr = str(entry.get("attribution") or parent.get("attribution") or "")
            candidate_records.append(
                {
                    "name": ds_name or str(entry.get("id") or "<unnamed-entry>"),
                    "license": entry_license,
                    "commercial_safe": entry_safe,
                    "source_url": entry_url,
                    "attribution": entry_attr,
                }
            )

    # Top-level single-dataset fallback shape.
    if not candidate_records and (
        manifest.get("dataset") or manifest.get("source_dataset") or manifest.get("license")
    ):
        candidate_records.append(
            {
                "name": str(manifest.get("source_dataset") or manifest.get("dataset") or "<unnamed>"),
                "license": str(manifest.get("license") or ""),
                "commercial_safe": manifest.get("commercial_safe"),
                "source_url": str(manifest.get("source_url") or ""),
                "attribution": str(manifest.get("attribution") or ""),
            }
        )

    # Deduplicate identical records while keeping any conflicting license/flag visible so conflicts cannot hide.
    deduped: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str, bool | None, str]] = set()
    for rec in candidate_records:
        key = (
            str(rec.get("name") or ""),
            str(rec.get("license") or ""),
            rec.get("commercial_safe") if isinstance(rec.get("commercial_safe"), bool) else None,
            str(rec.get("source_url") or ""),
        )
        if key not in seen_keys:
            seen_keys.add(key)
            deduped.append(rec)

    if not deduped:
        raise ProvenanceViolationError(
            f"Manifest '{manifest_ref}' contains no dataset or license metadata; "
            "refusing to assume provenance."
        )

    # Also enforce policy field consistency if manifest explicitly flags non_commercial_excluded=false.
    policy = manifest.get("policy")
    if isinstance(policy, Mapping) and policy.get("non_commercial_excluded") is False:
        if resolved_track == "commercial":
            raise ProvenanceViolationError(
                f"PROVENANCE WALL BLOCKED (track='commercial'): manifest '{manifest_ref}' sets "
                "policy.non_commercial_excluded=false."
            )
        warnings.append("Manifest policy sets non_commercial_excluded=false.")

    report = validate_dataset_records(
        deduped,
        track=resolved_track,
        source_manifests=(manifest_ref,),
    )
    if example_only_count > 0:
        warnings.append(
            f"Manifest contains {example_only_count} example_only entry(ies); "
            "replace with real local CC BY 4.0 captures before training."
        )
    if warnings:
        return ProvenanceReport(
            training_track=report.training_track,
            datasets=report.datasets,
            licenses=report.licenses,
            commercial_safe=report.commercial_safe,
            records=report.records,
            source_manifests=report.source_manifests,
            warnings=tuple(list(report.warnings) + warnings),
        )
    return report


def validate_manifest_file(path: str | Path, *, track: str) -> ProvenanceReport:
    """Load a JSON manifest file and validate it against `track`."""
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")
    data = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(data, Mapping):
        raise ValueError(f"Manifest root must be a JSON object: {manifest_path}")
    return validate_manifest(data, track=track, manifest_ref=manifest_path.as_posix())


def build_checkpoint_provenance(
    report: ProvenanceReport,
    *,
    checkpoint_path: str | Path | None = None,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a strictly verified provenance sidecar JSON dict for an exported checkpoint."""
    # Re-verify commercial safety defensively so callers cannot forge commercial_safe=True.
    if report.training_track == "commercial":
        recheck = validate_dataset_records(
            [r.to_dict() for r in report.records],
            track="commercial",
            source_manifests=report.source_manifests,
        )
        commercial_safe = recheck.commercial_safe
    else:
        commercial_safe = False

    payload: dict[str, Any] = {
        "schema_version": PROVENANCE_SCHEMA_VERSION,
        "training_track": report.training_track,
        "datasets": list(report.datasets),
        "licenses": list(report.licenses),
        "commercial_safe": commercial_safe,
        "provenance_verified": True,
        "created_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "source_manifests": list(report.source_manifests),
        "dataset_records": [r.to_dict() for r in report.records],
        "warnings": list(report.warnings),
    }
    if checkpoint_path is not None:
        payload["checkpoint_path"] = Path(checkpoint_path).as_posix()
    if extra:
        for key, value in extra.items():
            # Prevent callers from silently overwriting provenance-critical fields.
            if key in {"training_track", "datasets", "licenses", "commercial_safe", "provenance_verified"}:
                continue
            payload[key] = value
    return payload


def provenance_sidecar_path(checkpoint_path: str | Path) -> Path:
    """Return canonical `<checkpoint>.meta.json` sidecar path for a checkpoint file."""
    ckpt = Path(checkpoint_path)
    return ckpt.with_name(f"{ckpt.name}.meta.json")


def write_checkpoint_provenance(
    checkpoint_path: str | Path,
    report: ProvenanceReport,
    *,
    extra: Mapping[str, Any] | None = None,
) -> Path:
    """Write `<checkpoint>.meta.json` provenance sidecar atomically."""
    sidecar = provenance_sidecar_path(checkpoint_path)
    sidecar.parent.mkdir(parents=True, exist_ok=True)
    payload = build_checkpoint_provenance(report, checkpoint_path=checkpoint_path, extra=extra)
    sidecar.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return sidecar


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify dataset manifest license provenance for commercial vs. research_nc tracks."
    )
    parser.add_argument(
        "--track",
        required=True,
        choices=VALID_TRACKS,
        help="Training track: 'commercial' (strict allowlist) or 'research_nc' (non-commercial research only).",
    )
    parser.add_argument(
        "--manifest",
        required=True,
        help="Path to manifest JSON (e.g. data/lexicon/manifest.json).",
    )
    parser.add_argument(
        "--write-sidecar",
        default=None,
        help="Optional output checkpoint path to write a verified `.meta.json` sidecar (no weights written).",
    )
    args = parser.parse_args(argv)

    try:
        report = validate_manifest_file(args.manifest, track=args.track)
    except (ProvenanceViolationError, FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    payload = build_checkpoint_provenance(report, checkpoint_path=args.write_sidecar)
    if args.write_sidecar:
        out_path = write_checkpoint_provenance(args.write_sidecar, report)
        print(f"Wrote provenance sidecar: {out_path}")
    print(json.dumps(payload, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

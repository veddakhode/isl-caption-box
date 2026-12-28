"""Level-5 governance, consent-ledger, commercial-license, and QA-panel audit CLI.

Runs strictly honest, fail-closed checks via `isl_caption.qa_governance` (zero
fabricated consent records, reviews, or accuracy scores). Exits non-zero when a
manifest fails consent or commercial-safety checks.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Any, Sequence

REPO_ROOT = Path(__file__).resolve().parents[1]
PIPELINE_DIR = REPO_ROOT / "packages" / "pipeline"

try:
    from isl_caption.lexicon import is_approved_commercial_license
    from isl_caption.qa_governance import (
        ConsentLedger,
        L5_QA_PASS_THRESHOLD,
        QAReviewEntry,
        SCHEMA_VERSION,
        summarize_qa_panel,
    )
except ImportError:
    if str(PIPELINE_DIR) not in sys.path:
        sys.path.insert(0, str(PIPELINE_DIR))
    from isl_caption.lexicon import is_approved_commercial_license  # noqa: E402
    from isl_caption.qa_governance import (  # noqa: E402
        ConsentLedger,
        L5_QA_PASS_THRESHOLD,
        QAReviewEntry,
        SCHEMA_VERSION,
        summarize_qa_panel,
    )

HONEST_AUDIT_NOTE = (
    "This report reflects strictly measured checks against the supplied manifest, "
    "consent ledger, and QA review files. No consent records, Deaf-interpreter "
    "reviews, or accuracy scores are synthesized or assumed."
)


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def _load_json(path: Path, label: str) -> Any:
    if not path.is_file():
        raise FileNotFoundError(f"{label} file not found: {path}")
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {label} ({path}): {exc}") from exc


def _load_qa_reviews(path: Path) -> list[QAReviewEntry]:
    payload = _load_json(path, "QA reviews")
    if isinstance(payload, list):
        raw_items = payload
    elif isinstance(payload, dict) and isinstance(payload.get("reviews"), list):
        raw_items = payload["reviews"]
    else:
        raise ValueError(
            "QA reviews JSON must be a list of QAReviewEntry objects or an object with a 'reviews' list."
        )
    return [QAReviewEntry.from_dict(item) for item in raw_items]


def _extract_manifest_entries(manifest: Any) -> list[dict[str, Any]]:
    if isinstance(manifest, dict):
        if "entries" not in manifest:
            raise ValueError("Manifest mapping must contain an 'entries' field.")
        raw_entries = manifest["entries"]
    elif isinstance(manifest, list):
        raw_entries = manifest
    else:
        raise ValueError(f"Unsupported manifest JSON root type: {type(manifest).__name__}")

    entries: list[dict[str, Any]] = []
    if isinstance(raw_entries, dict):
        for key, val in raw_entries.items():
            if isinstance(val, dict):
                copied = dict(val)
                copied.setdefault("gloss", str(key))
                entries.append(copied)
            else:
                entries.append({"gloss": str(key), "path": val})
    elif isinstance(raw_entries, list):
        for item in raw_entries:
            if not isinstance(item, dict):
                raise ValueError(f"Manifest entry must be an object, got {type(item).__name__}")
            entries.append(dict(item))
    else:
        raise ValueError(f"Manifest 'entries' must be a list or object, got {type(raw_entries).__name__}")
    return entries


def _audit_licenses(entries: Sequence[dict[str, Any]]) -> dict[str, Any]:
    flagged: list[dict[str, Any]] = []
    for idx, entry in enumerate(entries):
        entry_id = str(entry.get("id") or entry.get("gloss") or entry.get("pose_path") or f"entry:{idx}")
        license_str = str(entry.get("license") or "")
        commercial_safe_flag = entry.get("commercial_safe")
        if commercial_safe_flag is not None and not isinstance(commercial_safe_flag, bool):
            commercial_safe_flag = None
        if not is_approved_commercial_license(license_str, commercial_ok=commercial_safe_flag):
            flagged.append(
                {
                    "id": entry_id,
                    "gloss": str(entry["gloss"]) if entry.get("gloss") is not None else None,
                    "license": license_str or None,
                    "commercial_safe": entry.get("commercial_safe"),
                    "reason": "unknown_or_unapproved_commercial_license_or_flag",
                }
            )
    return {
        "total_entries": len(entries),
        "flagged_count": len(flagged),
        "commercial_clean": len(flagged) == 0,
        "flagged_entries": flagged,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="export_l5_qa_report",
        description=(
            "Audit a lexicon manifest against a Level-5 ConsentLedger, commercial-license "
            "rules, and optional native Deaf-interpreter QAReviewEntry records."
        ),
    )
    parser.add_argument(
        "--manifest",
        required=True,
        type=Path,
        help="Path to the lexicon manifest.json file to audit.",
    )
    parser.add_argument(
        "--consent-ledger",
        default=None,
        type=Path,
        help="Optional path to a ConsentLedger JSON file (empty fail-closed ledger if omitted).",
    )
    parser.add_argument(
        "--qa-reviews",
        default=None,
        type=Path,
        help="Optional path to a JSON list (or {\"reviews\": [...]}) of QAReviewEntry records.",
    )
    parser.add_argument(
        "--require-commercial",
        action="store_true",
        help="Fail the audit if any entry lacks commercial permission or carries a non-commercial license.",
    )
    parser.add_argument(
        "--out",
        default=None,
        type=Path,
        help="Optional output path for the JSON audit report.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run the full audit and report status without writing --out to disk.",
    )
    return parser


def run_audit(
    *,
    manifest_path: Path,
    consent_ledger_path: Path | None = None,
    qa_reviews_path: Path | None = None,
    require_commercial: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    manifest = _load_json(manifest_path, "manifest")
    entries = _extract_manifest_entries(manifest)

    ledger = ConsentLedger.load(consent_ledger_path) if consent_ledger_path is not None else ConsentLedger()
    reviews = _load_qa_reviews(qa_reviews_path) if qa_reviews_path is not None else []

    consent_audit = ledger.audit_manifest(manifest, require_commercial=require_commercial)
    license_audit = _audit_licenses(entries)
    qa_panel = summarize_qa_panel(reviews, threshold=L5_QA_PASS_THRESHOLD, min_reviews=1)

    consent_ok = bool(consent_audit["all_usable"])
    commercial_ok = (not require_commercial) or bool(license_audit["commercial_clean"])
    passed_gate = consent_ok and commercial_ok

    warnings: list[str] = []
    if consent_ledger_path is None:
        warnings.append("no_consent_ledger_provided")
    if qa_reviews_path is None:
        warnings.append("no_qa_reviews_provided")
    if not consent_ok:
        warnings.append("consent_gate_failed")
    if not license_audit["commercial_clean"]:
        warnings.append("non_commercial_entries_detected")
    for warn in qa_panel.get("warnings", []):
        if warn not in warnings:
            warnings.append(str(warn))

    return {
        "schema_version": SCHEMA_VERSION,
        "generated_at": _utc_now_iso(),
        "manifest_path": str(manifest_path),
        "consent_ledger_path": str(consent_ledger_path) if consent_ledger_path is not None else None,
        "qa_reviews_path": str(qa_reviews_path) if qa_reviews_path is not None else None,
        "require_commercial": bool(require_commercial),
        "dry_run": bool(dry_run),
        "status": "pass" if passed_gate else "fail",
        "passed_governance_gate": passed_gate,
        "consent_audit": consent_audit,
        "license_audit": license_audit,
        "qa_panel": qa_panel,
        "warnings": warnings,
        "notes": HONEST_AUDIT_NOTE,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)

    try:
        report = run_audit(
            manifest_path=args.manifest,
            consent_ledger_path=args.consent_ledger,
            qa_reviews_path=args.qa_reviews,
            require_commercial=args.require_commercial,
            dry_run=args.dry_run,
        )
    except (FileNotFoundError, ValueError, KeyError, OSError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    payload = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    if args.out is not None and not args.dry_run:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(payload, encoding="utf-8")
    elif args.out is not None and args.dry_run:
        print(f"[dry-run] Skipping write to {args.out}", file=sys.stderr)
    else:
        sys.stdout.write(payload)

    consent_audit = report["consent_audit"]
    license_audit = report["license_audit"]
    qa_panel = report["qa_panel"]
    print(
        f"L5 QA Audit: status={report['status']} | "
        f"consent={consent_audit['usable_count']}/{consent_audit['total_entries']} usable | "
        f"nc_flagged={license_audit['flagged_count']} | "
        f"qa_reviews={qa_panel['review_count']} "
        f"(meets_l5_target={qa_panel['meets_l5_target']}) | "
        f"warnings={','.join(report['warnings']) if report['warnings'] else 'none'}",
        file=sys.stderr,
    )
    return 0 if report["passed_governance_gate"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

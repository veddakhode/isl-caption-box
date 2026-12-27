"""Level-5 Deaf-interpreter QA rubric, high-stakes domain guard, and consent-revocation ledger.

Pure Python standard library only. Enforces fail-closed signer consent gating,
honest 5-dimension native Deaf-interpreter rubric aggregation (zero fabricated
reviews bundled), and high-stakes domain detection requiring human CDI review.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import tempfile
import threading
from typing import Any, Literal, Mapping, Sequence

ConsentStatus = Literal["active", "revoked", "expired", "pending"]
VALID_CONSENT_STATUSES: frozenset[str] = frozenset({"active", "revoked", "expired", "pending"})

SCHEMA_VERSION = "1.0.0"

# Level-5 rubric and target derived from docs/UPGRADE_ROADMAP.md.
QA_RUBRIC_DIMENSIONS: tuple[str, ...] = (
    "comprehension",
    "grammaticality",
    "nmm_mouthing_accuracy",
    "spatial_consistency",
    "naturalness",
)
L5_QA_PASS_THRESHOLD: float = 4.2
QA_SCORE_MIN: float = 1.0
QA_SCORE_MAX: float = 5.0

HIGH_STAKES_DISCLAIMER = (
    "High-stakes content detected ({domains}). Automated ISL generation is provided "
    "for preview and assistive purposes only and must be reviewed and signed off by "
    "a qualified human Certified Deaf Interpreter (CDI) before broadcast or reliance."
)

# Word-boundary patterns tuned to minimize false positives on everyday text.
_HIGH_STAKES_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "medical": (
        re.compile(r"\b(?:diagnos(?:is|e|ed|tic)|prescription|prescribe[ds]?|medication|dosage|antibiotics?|insulin|chemotherapy|surgery|surgical|vaccine|vaccination|symptom[s]?|hospital|physician|doctor|clinic|pharmacy|blood\s+pressure|cardiac|stroke|seizure|pregnancy|allergic\s+reaction|medical\s+advice|health\s+care|healthcare|patient|clinical\s+trial)\b", re.IGNORECASE),
    ),
    "legal": (
        re.compile(r"\b(?:lawsuit|litigation|attorney|lawyer|advocate|court\s+order|subpoena|warrant|affidavit|indictment|prosecut(?:ion|or|e)|verdict|felony|misdemeanor|bail|divorce|custody|contract|liability|legal\s+advice|legal\s+notice|statute|immigration\s+hearing|arbitration|tribunal|supreme\s+court|high\s+court|courtroom)\b", re.IGNORECASE),
    ),
    "emergency": (
        re.compile(r"\b(?:emergency|evacuat(?:e|ion|ed|ing)|ambulance|fire\s+alarm|wildfire|earthquake|tsunami|flood\s+warning|cyclone|tornado|hurricane|landslide|poison(?:ing)?|overdose|choking|severe\s+bleeding|heart\s+attack|cpr|active\s+shooter|distress\s+signal|disaster|rescue|sos|mayday|urgent\s+help|(?:call|dial|phone|contact)\s+(?:911|112|108|100|101|102))\b", re.IGNORECASE),
    ),
    "financial": (
        re.compile(r"\b(?:financial\s+advice|investment\s+advice|invest(?:ment|ing|or)|stock\s+market|mutual\s+funds?|securities|dividend|mortgage|bankruptcy|insolvency|insurance\s+claim|pension|retirement\s+fund|tax\s+(?:filing|return|audit|advice|evasion)|fiduciary|estate\s+planning|debt\s+settlement|loan\s+(?:default|agreement|approval)|credit\s+score|interest\s+rate|portfolio)\b", re.IGNORECASE),
    ),
}


def _utc_now() -> datetime:
    return datetime.now(timezone.utc)


def _utc_now_iso() -> str:
    return _utc_now().isoformat().replace("+00:00", "Z")


def _parse_iso_datetime(value: datetime | str, *, field_name: str = "timestamp") -> datetime:
    """Parse an ISO-8601 timestamp string or datetime into a timezone-aware UTC datetime."""
    if isinstance(value, datetime):
        dt = value
    elif isinstance(value, str):
        raw = value.strip()
        if not raw:
            raise ValueError(f"{field_name} must be a non-empty ISO-8601 timestamp string")
        normalized = f"{raw[:-1]}+00:00" if raw.endswith(("Z", "z")) else raw
        try:
            dt = datetime.fromisoformat(normalized)
        except ValueError as exc:
            raise ValueError(f"Invalid ISO-8601 {field_name}: {value!r}") from exc
    else:
        raise ValueError(f"{field_name} must be a datetime or ISO-8601 string, got {type(value).__name__}")
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _format_iso_utc(value: datetime | str, *, field_name: str = "timestamp") -> str:
    dt = _parse_iso_datetime(value, field_name=field_name)
    return dt.isoformat().replace("+00:00", "Z")


def _require_non_empty_str(value: Any, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string")
    return value.strip()


def _validate_rubric_score(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number in [{QA_SCORE_MIN}, {QA_SCORE_MAX}], got {type(value).__name__}")
    score = float(value)
    if not math.isfinite(score) or score < QA_SCORE_MIN or score > QA_SCORE_MAX:
        raise ValueError(f"{name} must be finite and within [{QA_SCORE_MIN}, {QA_SCORE_MAX}], got {value!r}")
    return score


def _normalize_manifest_entries(manifest: Mapping[str, Any] | Sequence[Any]) -> list[dict[str, Any]]:
    """Extract entry dicts from a lexicon manifest dict or entry sequence."""
    raw_entries: Any
    if isinstance(manifest, Mapping):
        if "entries" not in manifest:
            raise ValueError("Manifest mapping must contain an 'entries' field")
        raw_entries = manifest["entries"]
    elif isinstance(manifest, (list, tuple)):
        raw_entries = manifest
    else:
        raise ValueError(f"Unsupported manifest type: {type(manifest).__name__}")

    normalized: list[dict[str, Any]] = []
    if isinstance(raw_entries, Mapping):
        for key, val in raw_entries.items():
            if isinstance(val, Mapping):
                entry = dict(val)
                entry.setdefault("gloss", str(key))
                normalized.append(entry)
            else:
                normalized.append({"gloss": str(key), "path": val})
    elif isinstance(raw_entries, (list, tuple)):
        for item in raw_entries:
            if isinstance(item, Mapping):
                normalized.append(dict(item))
            else:
                raise ValueError(f"Manifest entry must be a mapping, got {type(item).__name__}")
    else:
        raise ValueError(f"Manifest 'entries' must be a list or mapping, got {type(raw_entries).__name__}")
    return normalized


@dataclass(frozen=True, slots=True)
class ConsentRecord:
    """Immutable, versioned consent record for a single ISL signer."""

    signer_id: str
    consent_version: str
    scope: str
    commercial_permitted: bool
    granted_at: str
    revoked_at: str | None = None
    expires_at: str | None = None
    status: ConsentStatus = "active"
    notes: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "signer_id", _require_non_empty_str(self.signer_id, "signer_id"))
        object.__setattr__(self, "consent_version", _require_non_empty_str(self.consent_version, "consent_version"))
        object.__setattr__(self, "scope", _require_non_empty_str(self.scope, "scope"))
        if not isinstance(self.commercial_permitted, bool):
            raise ValueError("commercial_permitted must be a bool")
        object.__setattr__(self, "granted_at", _format_iso_utc(self.granted_at, field_name="granted_at"))
        if self.revoked_at is not None:
            object.__setattr__(self, "revoked_at", _format_iso_utc(self.revoked_at, field_name="revoked_at"))
        if self.expires_at is not None:
            object.__setattr__(self, "expires_at", _format_iso_utc(self.expires_at, field_name="expires_at"))
        if self.status not in VALID_CONSENT_STATUSES:
            raise ValueError(
                f"status must be one of {sorted(VALID_CONSENT_STATUSES)}, got {self.status!r}"
            )
        if not isinstance(self.notes, str):
            raise ValueError("notes must be a string")

    def effective_status(self, at: datetime | str | None = None) -> ConsentStatus:
        """Compute the fail-closed consent status at timestamp `at`."""
        if self.status == "revoked" or self.revoked_at is not None:
            return "revoked"
        if self.status == "expired":
            return "expired"
        ref = _utc_now() if at is None else _parse_iso_datetime(at, field_name="at")
        if self.expires_at is not None and ref >= _parse_iso_datetime(self.expires_at, field_name="expires_at"):
            return "expired"
        if self.status != "active":
            return self.status
        if ref < _parse_iso_datetime(self.granted_at, field_name="granted_at"):
            return "pending"
        return "active"

    def evaluate(
        self,
        *,
        require_commercial: bool = True,
        at: datetime | str | None = None,
        required_version: str | None = None,
    ) -> tuple[bool, str | None]:
        """Return `(is_usable, denial_reason)` failing closed on any gap."""
        if required_version is not None and self.consent_version != required_version:
            return (False, "consent_version_mismatch")
        eff = self.effective_status(at=at)
        if eff == "revoked":
            return (False, "consent_revoked")
        if eff == "expired":
            return (False, "consent_expired")
        if eff != "active":
            return (False, f"consent_{eff}")
        if require_commercial and not self.commercial_permitted:
            return (False, "commercial_not_permitted")
        return (True, None)

    def with_revocation(self, revoked_at: datetime | str | None = None, *, notes: str | None = None) -> ConsentRecord:
        """Return a new revoked `ConsentRecord` without mutating this instance."""
        ts = _utc_now_iso() if revoked_at is None else _format_iso_utc(revoked_at, field_name="revoked_at")
        updated_notes = self.notes if notes is None else notes
        return ConsentRecord(
            signer_id=self.signer_id,
            consent_version=self.consent_version,
            scope=self.scope,
            commercial_permitted=self.commercial_permitted,
            granted_at=self.granted_at,
            revoked_at=ts,
            expires_at=self.expires_at,
            status="revoked",
            notes=updated_notes,
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "signer_id": self.signer_id,
            "consent_version": self.consent_version,
            "scope": self.scope,
            "commercial_permitted": self.commercial_permitted,
            "granted_at": self.granted_at,
            "revoked_at": self.revoked_at,
            "expires_at": self.expires_at,
            "status": self.status,
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ConsentRecord:
        if not isinstance(data, Mapping):
            raise ValueError("ConsentRecord data must be a mapping")
        return cls(
            signer_id=data["signer_id"],
            consent_version=data["consent_version"],
            scope=data["scope"],
            commercial_permitted=data["commercial_permitted"],
            granted_at=data["granted_at"],
            revoked_at=data.get("revoked_at"),
            expires_at=data.get("expires_at"),
            status=data.get("status", "active"),
            notes=str(data.get("notes", "")),
        )


class ConsentLedger:
    """Thread-safe ledger of versioned signer consent records with fail-closed auditing."""

    def __init__(self, records: Sequence[ConsentRecord] | None = None) -> None:
        self._lock = threading.RLock()
        # Preserves insertion order per (signer_id, consent_version) key.
        self._records: dict[tuple[str, str], ConsentRecord] = {}
        self._latest_version: dict[str, str] = {}
        if records:
            for record in records:
                self.record_consent(record)

    def record_consent(self, record: ConsentRecord) -> ConsentRecord:
        """Store an immutable `ConsentRecord` keyed by `(signer_id, consent_version)`."""
        if not isinstance(record, ConsentRecord):
            raise ValueError(f"Expected ConsentRecord, got {type(record).__name__}")
        with self._lock:
            key = (record.signer_id, record.consent_version)
            self._records[key] = record
            self._latest_version[record.signer_id] = record.consent_version
        return record

    def revoke_signer(
        self,
        signer_id: str,
        *,
        consent_version: str | None = None,
        revoked_at: datetime | str | None = None,
        notes: str | None = None,
    ) -> list[ConsentRecord]:
        """Immutably revoke consent for `signer_id` (one version or all versions)."""
        sid = _require_non_empty_str(signer_id, "signer_id")
        ts = _utc_now_iso() if revoked_at is None else _format_iso_utc(revoked_at, field_name="revoked_at")
        revoked: list[ConsentRecord] = []
        with self._lock:
            target_keys = [
                key
                for key in self._records
                if key[0] == sid and (consent_version is None or key[1] == consent_version)
            ]
            if not target_keys:
                raise KeyError(
                    f"No consent record found for signer_id={sid!r}"
                    + (f", consent_version={consent_version!r}" if consent_version is not None else "")
                )
            for key in target_keys:
                updated = self._records[key].with_revocation(ts, notes=notes)
                self._records[key] = updated
                revoked.append(updated)
        return revoked

    def get_record(self, signer_id: str, consent_version: str | None = None) -> ConsentRecord | None:
        """Look up a signer's specific versioned record, or latest if omitted."""
        with self._lock:
            if consent_version is not None:
                return self._records.get((signer_id, consent_version))
            latest = self._latest_version.get(signer_id)
            if latest is None:
                return None
            return self._records.get((signer_id, latest))

    def list_records(self, signer_id: str | None = None) -> list[ConsentRecord]:
        """Return a snapshot list of immutable consent records."""
        with self._lock:
            if signer_id is None:
                return list(self._records.values())
            return [rec for (sid, _ver), rec in self._records.items() if sid == signer_id]

    def evaluate_entry(
        self,
        entry: Mapping[str, Any],
        *,
        require_commercial: bool = True,
        at: datetime | str | None = None,
    ) -> tuple[bool, str | None, ConsentRecord | None]:
        """Evaluate a single manifest entry against the ledger, failing closed."""
        raw_signer = entry.get("signer_id")
        if not isinstance(raw_signer, str) or not raw_signer.strip():
            return (False, "missing_signer_id", None)
        signer_id = raw_signer.strip()

        raw_version = entry.get("consent_version")
        requested_version: str | None = None
        if raw_version is not None:
            if not isinstance(raw_version, str) or not raw_version.strip():
                return (False, "invalid_consent_version", None)
            requested_version = raw_version.strip()

        if require_commercial and entry.get("commercial_safe") is False:
            record = self.get_record(signer_id, requested_version)
            return (False, "entry_marked_non_commercial", record)

        record = self.get_record(signer_id, requested_version)
        if record is None:
            return (False, "missing_consent", None)

        ok, reason = record.evaluate(
            require_commercial=require_commercial,
            at=at,
            required_version=requested_version,
        )
        return (ok, reason, record)

    def audit_manifest(
        self,
        manifest: Mapping[str, Any] | Sequence[Any],
        require_commercial: bool = True,
        *,
        at: datetime | str | None = None,
    ) -> dict[str, Any]:
        """Audit every entry in a manifest against this ledger (fail-closed)."""
        ref_dt = _utc_now() if at is None else _parse_iso_datetime(at, field_name="at")
        ref_iso = ref_dt.isoformat().replace("+00:00", "Z")
        entries = _normalize_manifest_entries(manifest)

        usable: list[dict[str, Any]] = []
        unusable: list[dict[str, Any]] = []
        reason_counts: dict[str, int] = {}

        with self._lock:
            for idx, entry in enumerate(entries):
                entry_id = entry.get("id") or entry.get("gloss") or entry.get("pose_path") or f"entry:{idx}"
                gloss = entry.get("gloss")
                ok, reason, record = self.evaluate_entry(
                    entry,
                    require_commercial=require_commercial,
                    at=ref_dt,
                )
                item_summary: dict[str, Any] = {
                    "id": str(entry_id),
                    "gloss": str(gloss) if gloss is not None else None,
                    "signer_id": entry.get("signer_id"),
                    "consent_version": record.consent_version if record else entry.get("consent_version"),
                    "status": record.effective_status(at=ref_dt) if record else "missing",
                    "commercial_permitted": record.commercial_permitted if record else False,
                }
                if ok:
                    usable.append(item_summary)
                else:
                    denial = reason or "consent_denied"
                    item_summary["reason"] = denial
                    reason_counts[denial] = reason_counts.get(denial, 0) + 1
                    unusable.append(item_summary)

        return {
            "audited_at": ref_iso,
            "require_commercial": bool(require_commercial),
            "total_entries": len(entries),
            "usable_count": len(usable),
            "unusable_count": len(unusable),
            "all_usable": len(unusable) == 0,
            "provenance_clean": len(unusable) == 0,
            "reason_counts": dict(sorted(reason_counts.items())),
            "usable_entries": usable,
            "unusable_entries": unusable,
        }

    def filter_usable_entries(
        self,
        entries: Mapping[str, Any] | Sequence[Any],
        require_commercial: bool = True,
        *,
        at: datetime | str | None = None,
    ) -> list[dict[str, Any]]:
        """Return shallow copies of only those manifest entries that pass consent gating."""
        ref_dt = _utc_now() if at is None else _parse_iso_datetime(at, field_name="at")
        normalized = _normalize_manifest_entries(entries)
        with self._lock:
            return [
                dict(entry)
                for entry in normalized
                if self.evaluate_entry(entry, require_commercial=require_commercial, at=ref_dt)[0]
            ]

    def to_dict(self) -> dict[str, Any]:
        with self._lock:
            return {
                "schema_version": SCHEMA_VERSION,
                "updated_at": _utc_now_iso(),
                "record_count": len(self._records),
                "records": [rec.to_dict() for rec in self._records.values()],
            }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ConsentLedger:
        if not isinstance(data, Mapping):
            raise ValueError("ConsentLedger payload must be a mapping")
        raw_records = data.get("records")
        if not isinstance(raw_records, list):
            raise ValueError("ConsentLedger payload must contain a 'records' list")
        return cls([ConsentRecord.from_dict(item) for item in raw_records])

    def save(self, path: str | Path) -> Path:
        """Atomically persist this ledger to a UTF-8 JSON file."""
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n"
        fd, tmp_name = tempfile.mkstemp(dir=str(target.parent), prefix=f".{target.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
            os.replace(tmp_name, target)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        return target

    @classmethod
    def load(cls, path: str | Path) -> ConsentLedger:
        """Load a `ConsentLedger` from a UTF-8 JSON file."""
        target = Path(path)
        data = json.loads(target.read_text(encoding="utf-8"))
        return cls.from_dict(data)


@dataclass(frozen=True, slots=True)
class QARubricScore:
    """5-dimension native Deaf-interpreter evaluation rubric (1.0..5.0)."""

    comprehension: float
    grammaticality: float
    nmm_mouthing_accuracy: float
    spatial_consistency: float
    naturalness: float

    def __post_init__(self) -> None:
        for dim in QA_RUBRIC_DIMENSIONS:
            val = _validate_rubric_score(dim, getattr(self, dim))
            object.__setattr__(self, dim, val)

    @property
    def overall_mean(self) -> float:
        total = sum(getattr(self, dim) for dim in QA_RUBRIC_DIMENSIONS)
        return round(total / len(QA_RUBRIC_DIMENSIONS), 6)

    def passes_threshold(self, threshold: float = L5_QA_PASS_THRESHOLD) -> bool:
        return self.overall_mean >= threshold

    def to_dict(self) -> dict[str, float]:
        return {dim: getattr(self, dim) for dim in QA_RUBRIC_DIMENSIONS}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> QARubricScore:
        if not isinstance(data, Mapping):
            raise ValueError("QARubricScore data must be a mapping")
        return cls(
            comprehension=data["comprehension"],
            grammaticality=data["grammaticality"],
            nmm_mouthing_accuracy=data["nmm_mouthing_accuracy"],
            spatial_consistency=data["spatial_consistency"],
            naturalness=data["naturalness"],
        )


def _normalize_override_patches(patches: Sequence[Mapping[str, Any]] | None) -> tuple[dict[str, Any], ...]:
    if not patches:
        return ()
    normalized: list[dict[str, Any]] = []
    for idx, patch in enumerate(patches):
        if not isinstance(patch, Mapping):
            raise ValueError(f"override_patches[{idx}] must be a mapping")
        copied = dict(patch)
        if "timestamp" not in copied or copied["timestamp"] is None:
            raise ValueError(f"override_patches[{idx}] must include a valid ISO-8601 'timestamp'")
        copied["timestamp"] = _format_iso_utc(copied["timestamp"], field_name=f"override_patches[{idx}].timestamp")
        normalized.append(copied)
    return tuple(normalized)


@dataclass(frozen=True, slots=True)
class QAReviewEntry:
    """Immutable native Deaf-interpreter review record (zero fabricated defaults)."""

    review_id: str
    plan_id: str
    reviewer_id: str
    reviewer_role: str
    rubric: QARubricScore
    reviewed_at: str
    override_patches: tuple[dict[str, Any], ...] = ()
    issues: tuple[str, ...] = ()
    domain: str = "broadcast"
    notes: str = ""

    def __post_init__(self) -> None:
        object.__setattr__(self, "review_id", _require_non_empty_str(self.review_id, "review_id"))
        object.__setattr__(self, "plan_id", _require_non_empty_str(self.plan_id, "plan_id"))
        object.__setattr__(self, "reviewer_id", _require_non_empty_str(self.reviewer_id, "reviewer_id"))
        object.__setattr__(self, "reviewer_role", _require_non_empty_str(self.reviewer_role, "reviewer_role"))
        if not isinstance(self.rubric, QARubricScore):
            raise ValueError(f"rubric must be QARubricScore, got {type(self.rubric).__name__}")
        object.__setattr__(self, "reviewed_at", _format_iso_utc(self.reviewed_at, field_name="reviewed_at"))
        object.__setattr__(self, "override_patches", _normalize_override_patches(self.override_patches))
        if not isinstance(self.issues, (list, tuple)):
            raise ValueError("issues must be a sequence of strings")
        clean_issues = tuple(_require_non_empty_str(item, "issue") for item in self.issues)
        object.__setattr__(self, "issues", clean_issues)
        object.__setattr__(self, "domain", _require_non_empty_str(self.domain, "domain"))
        if not isinstance(self.notes, str):
            raise ValueError("notes must be a string")

    def to_dict(self) -> dict[str, Any]:
        return {
            "review_id": self.review_id,
            "plan_id": self.plan_id,
            "reviewer_id": self.reviewer_id,
            "reviewer_role": self.reviewer_role,
            "domain": self.domain,
            "rubric": self.rubric.to_dict(),
            "overall_mean": self.rubric.overall_mean,
            "reviewed_at": self.reviewed_at,
            "override_patches": [dict(patch) for patch in self.override_patches],
            "issues": list(self.issues),
            "notes": self.notes,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> QAReviewEntry:
        if not isinstance(data, Mapping):
            raise ValueError("QAReviewEntry data must be a mapping")
        rubric_raw = data["rubric"]
        rubric = rubric_raw if isinstance(rubric_raw, QARubricScore) else QARubricScore.from_dict(rubric_raw)
        return cls(
            review_id=data["review_id"],
            plan_id=data["plan_id"],
            reviewer_id=data["reviewer_id"],
            reviewer_role=data["reviewer_role"],
            rubric=rubric,
            reviewed_at=data["reviewed_at"],
            override_patches=data.get("override_patches", ()),
            issues=data.get("issues", ()),
            domain=data.get("domain", "broadcast"),
            notes=str(data.get("notes", "")),
        )


def detect_high_stakes_domain(text: str) -> dict[str, Any]:
    """Detect medical, legal, emergency, and financial advisory keywords in text."""
    if not isinstance(text, str):
        raise ValueError(f"text must be a string, got {type(text).__name__}")
    matched_terms: dict[str, list[str]] = {}
    for domain, patterns in _HIGH_STAKES_PATTERNS.items():
        hits: set[str] = set()
        for pattern in patterns:
            for match in pattern.finditer(text):
                hits.add(match.group(0).lower())
        if hits:
            matched_terms[domain] = sorted(hits)

    matched_domains = sorted(matched_terms)
    requires_cdi = bool(matched_domains)
    disclaimer = (
        HIGH_STAKES_DISCLAIMER.format(domains=", ".join(matched_domains))
        if requires_cdi
        else None
    )
    return {
        "is_high_stakes": requires_cdi,
        "matched_domains": matched_domains,
        "matched_terms": matched_terms,
        "requires_human_cdi_review": requires_cdi,
        "disclaimer": disclaimer,
    }


def summarize_qa_panel(
    reviews: Sequence[QAReviewEntry],
    *,
    threshold: float = L5_QA_PASS_THRESHOLD,
    min_reviews: int = 1,
) -> dict[str, Any]:
    """Aggregate native Deaf-interpreter rubric reviews honestly.

    Returns `meets_l5_target=False` and includes `"insufficient_reviews"` in
    `warnings` when zero reviews (or fewer than `min_reviews`) are provided.
    """
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(float(threshold)):
        raise ValueError(f"threshold must be a finite number, got {threshold!r}")
    if isinstance(min_reviews, bool) or not isinstance(min_reviews, int) or min_reviews < 1:
        raise ValueError(f"min_reviews must be an integer >= 1, got {min_reviews!r}")

    review_list = list(reviews)
    for item in review_list:
        if not isinstance(item, QAReviewEntry):
            raise ValueError(f"All items in reviews must be QAReviewEntry, got {type(item).__name__}")

    count = len(review_list)
    if count == 0:
        return {
            "review_count": 0,
            "threshold": float(threshold),
            "min_reviews": min_reviews,
            "dimension_means": {dim: None for dim in QA_RUBRIC_DIMENSIONS},
            "overall_mean": None,
            "meets_l5_target": False,
            "reviewer_ids": [],
            "unique_reviewer_count": 0,
            "total_issues": 0,
            "total_override_patches": 0,
            "warnings": ["insufficient_reviews"],
        }

    dim_means: dict[str, float] = {
        dim: round(sum(getattr(rev.rubric, dim) for rev in review_list) / count, 6)
        for dim in QA_RUBRIC_DIMENSIONS
    }
    overall_mean = round(sum(dim_means.values()) / len(QA_RUBRIC_DIMENSIONS), 6)
    reviewer_ids = sorted({rev.reviewer_id for rev in review_list})
    total_issues = sum(len(rev.issues) for rev in review_list)
    total_patches = sum(len(rev.override_patches) for rev in review_list)

    warnings: list[str] = []
    if count < min_reviews:
        warnings.append("insufficient_reviews")
    if overall_mean < float(threshold):
        warnings.append("below_l5_threshold")

    meets_target = count >= min_reviews and overall_mean >= float(threshold)
    return {
        "review_count": count,
        "threshold": float(threshold),
        "min_reviews": min_reviews,
        "dimension_means": dim_means,
        "overall_mean": overall_mean,
        "meets_l5_target": meets_target,
        "reviewer_ids": reviewer_ids,
        "unique_reviewer_count": len(reviewer_ids),
        "total_issues": total_issues,
        "total_override_patches": total_patches,
        "warnings": warnings,
    }


__all__ = [
    "ConsentLedger",
    "ConsentRecord",
    "ConsentStatus",
    "HIGH_STAKES_DISCLAIMER",
    "L5_QA_PASS_THRESHOLD",
    "QA_RUBRIC_DIMENSIONS",
    "QA_SCORE_MAX",
    "QA_SCORE_MIN",
    "QAReviewEntry",
    "QARubricScore",
    "SCHEMA_VERSION",
    "VALID_CONSENT_STATUSES",
    "detect_high_stakes_domain",
    "summarize_qa_panel",
]

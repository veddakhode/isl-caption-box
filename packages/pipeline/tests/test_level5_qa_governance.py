"""Tests for Level-5 Deaf-interpreter QA rubric, high-stakes detection, and consent ledger."""

from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path
import threading

import pytest

from isl_caption.qa_governance import (
    ConsentLedger,
    ConsentRecord,
    L5_QA_PASS_THRESHOLD,
    QA_RUBRIC_DIMENSIONS,
    QAReviewEntry,
    QARubricScore,
    detect_high_stakes_domain,
    summarize_qa_panel,
)


def _make_record(
    signer_id: str = "signer_01",
    consent_version: str = "v1.0",
    scope: str = "commercial_studio",
    commercial_permitted: bool = True,
    granted_at: str = "2026-01-01T00:00:00Z",
    revoked_at: str | None = None,
    expires_at: str | None = "2027-01-01T00:00:00Z",
    status: str = "active",
    notes: str = "",
) -> ConsentRecord:
    return ConsentRecord(
        signer_id=signer_id,
        consent_version=consent_version,
        scope=scope,
        commercial_permitted=commercial_permitted,
        granted_at=granted_at,
        revoked_at=revoked_at,
        expires_at=expires_at,
        status=status,  # type: ignore[arg-type]
        notes=notes,
    )


def _make_review(
    review_id: str,
    reviewer_id: str,
    scores: tuple[float, float, float, float, float],
    *,
    plan_id: str = "plan_001",
    reviewer_role: str = "CDI",
    reviewed_at: str = "2026-12-20T10:00:00Z",
    override_patches: tuple[dict[str, object], ...] = (),
    issues: tuple[str, ...] = (),
    domain: str = "broadcast",
) -> QAReviewEntry:
    rubric = QARubricScore(
        comprehension=scores[0],
        grammaticality=scores[1],
        nmm_mouthing_accuracy=scores[2],
        spatial_consistency=scores[3],
        naturalness=scores[4],
    )
    return QAReviewEntry(
        review_id=review_id,
        plan_id=plan_id,
        reviewer_id=reviewer_id,
        reviewer_role=reviewer_role,
        rubric=rubric,
        reviewed_at=reviewed_at,
        override_patches=override_patches,
        issues=issues,
        domain=domain,
    )


def test_consent_record_lifecycle_and_immutability() -> None:
    rec = _make_record(expires_at="2026-12-31T00:00:00Z")
    assert rec.effective_status(at="2026-06-01T00:00:00Z") == "active"
    assert rec.evaluate(require_commercial=True, at="2026-06-01T00:00:00Z") == (True, None)

    # Future granted_at fails closed as pending.
    assert rec.effective_status(at="2025-12-01T00:00:00Z") == "pending"
    assert rec.evaluate(require_commercial=False, at="2025-12-01T00:00:00Z") == (False, "consent_pending")

    # Expiration fails closed at boundary and after.
    assert rec.effective_status(at="2026-12-31T00:00:00Z") == "expired"
    assert rec.evaluate(require_commercial=False, at="2026-12-31T00:00:00Z") == (False, "consent_expired")

    # Version mismatch fails closed.
    assert rec.evaluate(require_commercial=True, at="2026-06-01T00:00:00Z", required_version="v2.0") == (
        False,
        "consent_version_mismatch",
    )

    # Immutability check.
    with pytest.raises(dataclasses.FrozenInstanceError):
        rec.status = "revoked"  # type: ignore[misc]

    revoked = rec.with_revocation(revoked_at="2026-07-01T00:00:00Z", notes="withdrawn")
    assert rec.status == "active"
    assert revoked.status == "revoked"
    assert revoked.revoked_at == "2026-07-01T00:00:00Z"
    assert revoked.evaluate(require_commercial=False, at="2026-06-01T00:00:00Z") == (False, "consent_revoked")

    # Even if status says active, non-null revoked_at fails closed.
    stealth_revoked = _make_record(status="active", revoked_at="2026-05-01T00:00:00Z")
    assert stealth_revoked.effective_status(at="2026-06-01T00:00:00Z") == "revoked"

    # Serialization round-trip.
    rehydrated = ConsentRecord.from_dict(revoked.to_dict())
    assert rehydrated == revoked


def test_consent_record_validation_rejects_bad_inputs() -> None:
    with pytest.raises(ValueError):
        _make_record(signer_id="   ")
    with pytest.raises(ValueError):
        _make_record(granted_at="not-a-timestamp")
    with pytest.raises(ValueError):
        _make_record(status="unknown_status")
    with pytest.raises(ValueError):
        ConsentRecord(
            signer_id="s1",
            consent_version="v1",
            scope="research",
            commercial_permitted="yes",  # type: ignore[arg-type]
            granted_at="2026-01-01T00:00:00Z",
        )


def test_consent_ledger_audit_and_filtering_fail_closed() -> None:
    at_ts = "2026-06-15T12:00:00Z"
    ledger = ConsentLedger(
        [
            _make_record(signer_id="s_comm", consent_version="v2", commercial_permitted=True, expires_at="2027-01-01T00:00:00Z"),
            _make_record(signer_id="s_research", consent_version="v1", scope="research_only", commercial_permitted=False, expires_at="2027-01-01T00:00:00Z"),
            _make_record(signer_id="s_revoked", consent_version="v1", commercial_permitted=True, status="revoked", revoked_at="2026-03-01T00:00:00Z"),
            _make_record(signer_id="s_expired", consent_version="v1", commercial_permitted=True, expires_at="2026-02-01T00:00:00Z"),
        ]
    )

    manifest = {
        "schema_version": "1.0.0",
        "entries": [
            {"id": "c1", "gloss": "HELLO", "signer_id": "s_comm", "consent_version": "v2", "commercial_safe": True},
            {"id": "c2", "gloss": "STUDY", "signer_id": "s_research", "consent_version": "v1", "commercial_safe": True},
            {"id": "c3", "gloss": "OLD", "signer_id": "s_revoked", "consent_version": "v1", "commercial_safe": True},
            {"id": "c4", "gloss": "PAST", "signer_id": "s_expired", "consent_version": "v1", "commercial_safe": True},
            {"id": "c5", "gloss": "GHOST", "signer_id": "s_missing", "commercial_safe": True},
            {"id": "c6", "gloss": "ANON"},
            {"id": "c7", "gloss": "NC_TAG", "signer_id": "s_comm", "consent_version": "v2", "commercial_safe": False},
            {"id": "c8", "gloss": "BAD_VER", "signer_id": "s_comm", "consent_version": "v99", "commercial_safe": True},
        ],
    }

    # Commercial mode: only c1 passes.
    comm_audit = ledger.audit_manifest(manifest, require_commercial=True, at=at_ts)
    assert comm_audit["total_entries"] == 8
    assert comm_audit["usable_count"] == 1
    assert comm_audit["unusable_count"] == 7
    assert comm_audit["all_usable"] is False
    assert comm_audit["provenance_clean"] is False
    assert [item["id"] for item in comm_audit["usable_entries"]] == ["c1"]
    assert comm_audit["reason_counts"] == {
        "commercial_not_permitted": 1,
        "consent_expired": 1,
        "consent_revoked": 1,
        "entry_marked_non_commercial": 1,
        "missing_consent": 2,
        "missing_signer_id": 1,
    }

    comm_usable = ledger.filter_usable_entries(manifest, require_commercial=True, at=at_ts)
    assert [item["id"] for item in comm_usable] == ["c1"]

    # Research mode: c1, c2, and c7 pass (research consent and NC tag allowed when require_commercial=False).
    research_audit = ledger.audit_manifest(manifest, require_commercial=False, at=at_ts)
    assert research_audit["usable_count"] == 3
    assert research_audit["unusable_count"] == 5
    research_usable = ledger.filter_usable_entries(manifest["entries"], require_commercial=False, at=at_ts)
    assert [item["id"] for item in research_usable] == ["c1", "c2", "c7"]


def test_consent_ledger_dict_manifest_and_revoke_all_versions() -> None:
    ledger = ConsentLedger()
    ledger.record_consent(_make_record(signer_id="s1", consent_version="v1"))
    ledger.record_consent(_make_record(signer_id="s1", consent_version="v2"))

    dict_manifest = {
        "entries": {
            "NAMASTE": {"signer_id": "s1", "consent_version": "v1"},
            "THANK_YOU": {"signer_id": "s1", "consent_version": "v2"},
        }
    }
    assert ledger.audit_manifest(dict_manifest, at="2026-06-01T00:00:00Z")["all_usable"] is True

    # Revoke only v1 first.
    revoked_one = ledger.revoke_signer("s1", consent_version="v1", revoked_at="2026-06-02T00:00:00Z")
    assert [r.consent_version for r in revoked_one] == ["v1"]
    res_mid = ledger.audit_manifest(dict_manifest, at="2026-06-03T00:00:00Z")
    assert res_mid["usable_count"] == 1
    assert res_mid["unusable_count"] == 1

    # Revoke all remaining versions for s1.
    revoked_all = ledger.revoke_signer("s1", revoked_at="2026-06-04T00:00:00Z")
    assert len(revoked_all) == 2
    res_after = ledger.audit_manifest(dict_manifest, at="2026-06-05T00:00:00Z")
    assert res_after["usable_count"] == 0
    assert res_after["unusable_count"] == 2

    with pytest.raises(KeyError):
        ledger.revoke_signer("does_not_exist")


def test_consent_ledger_json_persistence_and_thread_safety(tmp_path: Path) -> None:
    ledger = ConsentLedger()
    errors: list[Exception] = []

    def worker(idx: int) -> None:
        try:
            ledger.record_consent(
                _make_record(signer_id=f"signer_{idx:03d}", consent_version="v1", commercial_permitted=idx % 2 == 0)
            )
        except Exception as exc:  # pragma: no cover - defensive
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(25)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert len(ledger.list_records()) == 25

    ledger_path = tmp_path / "governance" / "consent_ledger.json"
    ledger.save(ledger_path)
    assert ledger_path.exists()

    loaded = ConsentLedger.load(ledger_path)
    assert len(loaded.list_records()) == 25
    assert loaded.get_record("signer_004", "v1").commercial_permitted is True  # type: ignore[union-attr]
    assert loaded.get_record("signer_005", "v1").commercial_permitted is False  # type: ignore[union-attr]


def test_empty_ledger_fails_closed_on_fingerspelling_template() -> None:
    template_path = Path(__file__).resolve().parents[3] / "data" / "lexicon" / "fingerspelling.template.json"
    manifest = json.loads(template_path.read_text(encoding="utf-8"))
    report = ConsentLedger().audit_manifest(manifest, require_commercial=True)
    assert report["total_entries"] == 36
    assert report["usable_count"] == 0
    assert report["unusable_count"] == 36
    assert report["provenance_clean"] is False


def test_qa_rubric_score_validation_and_threshold() -> None:
    score = QARubricScore(
        comprehension=4.5,
        grammaticality=4.2,
        nmm_mouthing_accuracy=4.0,
        spatial_consistency=4.3,
        naturalness=4.0,
    )
    assert math.isclose(score.overall_mean, 4.2)
    assert score.passes_threshold(L5_QA_PASS_THRESHOLD) is True
    assert QARubricScore.from_dict(score.to_dict()) == score

    for bad_val in (0.9, 5.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            QARubricScore(
                comprehension=bad_val,  # type: ignore[arg-type]
                grammaticality=4.0,
                nmm_mouthing_accuracy=4.0,
                spatial_consistency=4.0,
                naturalness=4.0,
            )


def test_qa_review_entry_and_panel_summary_honesty() -> None:
    # 0 reviews must NEVER pass L5 target.
    empty = summarize_qa_panel([])
    assert empty["review_count"] == 0
    assert empty["overall_mean"] is None
    assert empty["meets_l5_target"] is False
    assert "insufficient_reviews" in empty["warnings"]
    assert all(empty["dimension_means"][d] is None for d in QA_RUBRIC_DIMENSIONS)

    r1 = _make_review(
        "rev_1",
        "cdi_asha",
        (4.5, 4.0, 4.2, 4.3, 4.0),
        override_patches=({"timestamp": "2026-12-20T10:05:00Z", "start_ms": 1000, "end_ms": 1400, "gloss": "DOCTOR"},),
        issues=("slight_brow_timing_lag",),
    )
    r2 = _make_review(
        "rev_2",
        "cdi_ravi",
        (4.7, 4.4, 4.4, 4.5, 4.2),
        issues=(),
    )
    assert QAReviewEntry.from_dict(r1.to_dict()) == r1

    # Passing panel (>= 4.2).
    passing = summarize_qa_panel([r1, r2], min_reviews=2)
    assert passing["review_count"] == 2
    assert passing["unique_reviewer_count"] == 2
    assert passing["dimension_means"] == {
        "comprehension": 4.6,
        "grammaticality": 4.2,
        "nmm_mouthing_accuracy": 4.3,
        "spatial_consistency": 4.4,
        "naturalness": 4.1,
    }
    assert math.isclose(passing["overall_mean"], 4.32)
    assert passing["meets_l5_target"] is True
    assert passing["total_issues"] == 1
    assert passing["total_override_patches"] == 1
    assert passing["warnings"] == []

    # High score with too few reviews still fails min_reviews.
    under_quorum = summarize_qa_panel([r2], min_reviews=2)
    assert under_quorum["meets_l5_target"] is False
    assert "insufficient_reviews" in under_quorum["warnings"]

    # Below threshold fails L5 target.
    low = _make_review("rev_3", "cdi_neha", (3.5, 3.8, 3.2, 3.4, 3.6))
    failing = summarize_qa_panel([low])
    assert failing["meets_l5_target"] is False
    assert "below_l5_threshold" in failing["warnings"]

    # Override patch missing timestamp fails closed.
    with pytest.raises(ValueError):
        _make_review("rev_bad", "cdi_x", (4.0, 4.0, 4.0, 4.0, 4.0), override_patches=({"gloss": "TEST"},))


def test_detect_high_stakes_domain() -> None:
    med = detect_high_stakes_domain("Take this prescription medication dosage after visiting the hospital.")
    assert med["is_high_stakes"] is True
    assert med["requires_human_cdi_review"] is True
    assert med["matched_domains"] == ["medical"]
    assert isinstance(med["disclaimer"], str) and "Certified Deaf Interpreter" in med["disclaimer"]

    legal = detect_high_stakes_domain("The attorney filed an affidavit after the court order and subpoena.")
    assert legal["matched_domains"] == ["legal"]
    assert legal["requires_human_cdi_review"] is True

    emerg = detect_high_stakes_domain("Evacuate immediately due to the earthquake and call 112 for an ambulance.")
    assert emerg["matched_domains"] == ["emergency"]
    assert emerg["requires_human_cdi_review"] is True

    fin = detect_high_stakes_domain("Review your mortgage terms, pension plan, and tax filing before investing.")
    assert fin["matched_domains"] == ["financial"]
    assert fin["requires_human_cdi_review"] is True

    multi = detect_high_stakes_domain("Emergency hospital admission triggered an insurance claim and lawsuit.")
    assert multi["matched_domains"] == ["emergency", "financial", "legal", "medical"]

    safe = detect_high_stakes_domain("Good morning! Welcome to room 108. There is no flaw in this software issue.")
    assert safe["is_high_stakes"] is False
    assert safe["requires_human_cdi_review"] is False
    assert safe["matched_domains"] == []
    assert safe["matched_terms"] == {}
    assert safe["disclaimer"] is None

    empty = detect_high_stakes_domain("")
    assert empty["requires_human_cdi_review"] is False
    assert empty["disclaimer"] is None

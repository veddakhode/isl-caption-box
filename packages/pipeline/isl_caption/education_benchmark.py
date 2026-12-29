"""Synthetic-only preregistered comparator preflight; not a human-study or release API."""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import re

VERSION = "education_comparison_v1"
ARMS = ("captions_only", "human_signed_plus_captions", "signsaath_plus_captions")
STATUSES = ("not_started", "incomplete", "completed", "withdrawn")
LIMIT = 1000
PROTOCOL = {"schema_version", "data_kind", "registered_at", "development_lesson_groups",
            "development_learner_groups", "development_material_sha256s", "learner_roster", "lessons", "reviewers"}
LESSON = {"lesson_id", "lesson_group_id", "objective_sha256", "source_sha256",
          "captions_sha256", "questionnaire_sha256", "question_ids", "critical_opportunity_ids", "arms"}
ARM = {"material_sha256", "artifact_sha256", "rights", "performer_group_id",
       "performer_consent", "build_sha256"}
EVIDENCE = {"evidence_id", "version", "scope", "status", "granted_at", "expires_at", "revoked_at"}
ALLOCATION = {"protocol_sha256", "frozen_at", "assignments"}
ASSIGNMENT = {"learner_group_id", "lesson_id", "arm", "consent"}
OBSERVATION = {"protocol_sha256", "allocation_sha256", "recorded_at", "outcomes", "semantic_reviews"}
OUTCOME = {"learner_group_id", "status", "started_at", "answers", "fallback_exposed"}
REVIEW = {"reviewer_group_id", "lesson_id", "arm", "opportunities"}
REVIEWER = {"reviewer_group_id", "review_attestation"}
UNKNOWN = {"unknown", "unverified", "unset", "none", "null", "na", "tbd", "pending", "missing"}


def canonical_digest(value):
    """Caller must pin the digest before any observation; no signature/authentication."""
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                         allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def lesson_material_digest(lesson):
    """Binds matching lesson design, captions and assessment across all arms."""
    return canonical_digest({k: lesson[k] for k in LESSON - {"arms"}})


def _keys(value, expected):
    return isinstance(value, dict) and set(value) == expected


def _id(value):
    # Canonical lower-case IDs only; externally curated group aliases are required.
    return (isinstance(value, str) and re.fullmatch(r"[a-z0-9][a-z0-9._-]{0,127}", value) is not None
            and value not in UNKNOWN)


def _ids(value, *, empty=False):
    return (isinstance(value, list) and (empty or bool(value)) and len(value) <= LIMIT
            and all(_id(x) for x in value) and len(set(value)) == len(value))


def _rows(value, *, empty=False):
    return isinstance(value, list) and (empty or bool(value)) and len(value) <= LIMIT


def _sha(value):
    return isinstance(value, str) and re.fullmatch(r"[a-f0-9]{64}", value) is not None


def _shas(value):
    return (isinstance(value, list) and len(value) <= LIMIT and all(_sha(x) for x in value)
            and len(value) == len(set(value)))


def _time(value):
    if not isinstance(value, str) or len(value) > 64:
        raise ValueError("invalid time")
    t = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if t.tzinfo is None:
        raise ValueError("timezone required")
    return t.astimezone(timezone.utc)


def _evidence(value, scope, first, last):
    try:
        return (_keys(value, EVIDENCE) and _id(value["evidence_id"]) and _id(value["version"])
                and value["scope"] == scope and value["status"] == "approved"
                and value["revoked_at"] is None
                and _time(value["granted_at"]) <= first <= last < _time(value["expires_at"]))
    except (ValueError, TypeError, OverflowError):
        return False


def audit_education_comparison(protocol, allocation, observation, *,
                               expected_protocol_sha256, expected_allocation_sha256):
    """Fail closed on structural inconsistency; only synthetic fixtures permitted.

    Does not ingest media, learner responses, names or actual consent evidence. It
    cannot authenticate a digest, identity group, independence, rights, reviewing
    expertise or allocation randomness. Aggregates are illustrative counts only.
    """
    errors = Counter()

    def err(code):
        errors[code] += 1

    def report(arms=None, cells=None):
        return {"schema_version": VERSION,
                "state": "synthetic_metadata_consistent" if not errors else "blocked",
                "errors": dict(sorted(errors.items())), "arms": arms if not errors else None,
                "matched_lesson_cells": cells if not errors else None,
                "preregistered_roster_count": sum(a["allocated"] for a in arms.values()) if arms is not None and not errors else None,
                "native_validation": False, "publishable": False,
                "claim_limit": "Synthetic metadata/count reconciliation only; no learner, clinical, native-sign, efficacy, superiority or release evidence."}

    if not _keys(protocol, PROTOCOL) or protocol.get("schema_version") != VERSION:
        err("invalid_protocol"); return report()
    if protocol["data_kind"] != "synthetic_only":
        err("real_data_not_supported"); return report()
    if not _keys(allocation, ALLOCATION) or not _keys(observation, OBSERVATION):
        err("invalid_allocation_or_observation"); return report()
    try:
        if not _sha(expected_protocol_sha256) or canonical_digest(protocol) != expected_protocol_sha256:
            err("protocol_digest_mismatch")
        if not _sha(expected_allocation_sha256) or canonical_digest(allocation) != expected_allocation_sha256:
            err("allocation_digest_mismatch")
    except (ValueError, TypeError, OverflowError, UnicodeError, RecursionError):
        err("invalid_digest_input"); return report()
    if allocation["protocol_sha256"] != expected_protocol_sha256 or observation["protocol_sha256"] != expected_protocol_sha256:
        err("protocol_reference_mismatch")
    if observation["allocation_sha256"] != expected_allocation_sha256:
        err("allocation_reference_mismatch")
    try:
        registered = _time(protocol["registered_at"])
        frozen = _time(allocation["frozen_at"])
        recorded = _time(observation["recorded_at"])
        if not registered < frozen < recorded <= datetime.now(timezone.utc):
            raise ValueError("invalid chronological order")
    except (ValueError, TypeError, OverflowError):
        err("invalid_registration_timeline"); return report()
    if not (_ids(protocol["development_lesson_groups"], empty=True) and _ids(protocol["development_learner_groups"], empty=True)
            and _shas(protocol["development_material_sha256s"]) and _ids(protocol["learner_roster"])
            and _rows(protocol["lessons"]) and _rows(protocol["reviewers"])
            and _rows(allocation["assignments"]) and _rows(observation["outcomes"], empty=True)
            and _rows(observation["semantic_reviews"], empty=True)):
        err("invalid_protocol_lists"); return report()
    development_lessons = set(protocol["development_lesson_groups"])
    development_learners = set(protocol["development_learner_groups"])
    development_material = set(protocol["development_material_sha256s"])
    roster = set(protocol["learner_roster"])
    lessons, groups, performers, reviewers = {}, set(), set(), set()
    build_digests = set()
    heldout_artifact_digests = set()
    # A synthetic lesson group appears once; prevents repeated near-identical
    # topics/items and repeated question exposure from inflating this pilot.
    for lesson in protocol["lessons"]:
        if (not _keys(lesson, LESSON) or not _id(lesson["lesson_id"]) or not _id(lesson["lesson_group_id"])
                or not all(_sha(lesson[k]) for k in ("objective_sha256", "source_sha256", "captions_sha256", "questionnaire_sha256"))
                or not _ids(lesson["question_ids"]) or not _ids(lesson["critical_opportunity_ids"])
                or not _keys(lesson["arms"], set(ARMS))):
            err("invalid_matched_lesson"); continue
        lid, group = lesson["lesson_id"], lesson["lesson_group_id"]
        if lid in lessons or group in groups:
            err("duplicate_lesson_or_group"); continue
        if group in development_lessons or any(lesson[k] in development_material for k in ("objective_sha256", "source_sha256", "captions_sha256", "questionnaire_sha256")):
            err("development_lesson_leakage")
        lessons[lid] = lesson; groups.add(group)
        digest = lesson_material_digest(lesson)
        if digest in development_material:
            err("development_matched_material_leakage")
        for name in ARMS:
            arm = lesson["arms"][name]
            if not _keys(arm, ARM) or not _sha(arm["artifact_sha256"]):
                err("invalid_arm"); continue
            if arm["material_sha256"] != digest:
                err("unmatched_arm_material")
            if arm["artifact_sha256"] in development_material:
                err("development_arm_artifact_leakage")
            if arm["artifact_sha256"] in heldout_artifact_digests:
                err("duplicate_arm_artifact")
            heldout_artifact_digests.add(arm["artifact_sha256"])
            if not _evidence(arm["rights"], "benchmark_stimulus_rights", registered, recorded):
                err("stimulus_rights_not_current")
            if name == "human_signed_plus_captions":
                if not _id(arm["performer_group_id"]) or not _evidence(arm["performer_consent"], "benchmark_performer_consent", registered, recorded):
                    err("human_performer_consent_not_current")
                else:
                    performers.add(arm["performer_group_id"])
            elif arm["performer_group_id"] is not None or arm["performer_consent"] is not None:
                err("unexpected_performer_consent")
            if name == "signsaath_plus_captions":
                if not _sha(arm["build_sha256"]):
                    err("missing_signsaath_build_digest")
                else:
                    build_digests.add(arm["build_sha256"])
            elif arm["build_sha256"] is not None:
                err("unexpected_signsaath_build_digest")
    if len(build_digests) > 1:
        err("mixed_signsaath_build_versions")
    # Prevent exact source/questionnaire duplication even if group labels differ.
    for k in ("source_sha256", "questionnaire_sha256"):
        if len({l[k] for l in lessons.values()}) != len(lessons):
            err("duplicate_heldout_material")
    for reviewer in protocol["reviewers"]:
        if not _keys(reviewer, REVIEWER) or not _id(reviewer["reviewer_group_id"]):
            err("invalid_reviewer"); continue
        rid = reviewer["reviewer_group_id"]
        if rid in reviewers:
            err("duplicate_reviewer")
        if rid in performers or rid in development_learners:
            err("reviewer_not_independent")
        if not _evidence(reviewer["review_attestation"], "independent_deaf_led_benchmark_review", registered, recorded):
            err("reviewer_attestation_not_current")
        reviewers.add(rid)
    assignments = {}
    cells = Counter()
    consent_refs = set()
    for a in allocation["assignments"]:
        if not _keys(a, ASSIGNMENT) or not _id(a["learner_group_id"]) or not _id(a["lesson_id"]) or a["lesson_id"] not in lessons or a["arm"] not in ARMS:
            err("invalid_assignment"); continue
        learner = a["learner_group_id"]
        if learner in assignments:
            err("duplicate_learner_assignment"); continue
        if learner in development_learners or learner in reviewers or learner in performers:
            err("learner_identity_leakage")
        if not _evidence(a["consent"], "benchmark_learner_participation", frozen, recorded):
            err("learner_consent_not_current")
        else:
            ref = a["consent"]["evidence_id"]
            if ref in consent_refs:
                err("duplicate_learner_consent_reference")
            consent_refs.add(ref)
        assignments[learner] = a
        cells[(a["lesson_id"], a["arm"])] += 1
    if set(assignments) != roster:
        err("allocation_roster_mismatch")
    if any(not cells[(lid, arm)] for lid in lessons for arm in ARMS):
        err("incomplete_matched_arm_allocation")
    # Bound the complete reviewer-by-lesson-by-arm grid before materializing it.
    if len(reviewers) * len(lessons) * len(ARMS) > LIMIT:
        err("review_grid_too_large")
    if errors:
        return report()
    def zero_row():
        return {key: 0 for key in (
        "allocated", "started", "viewing_completed", "viewing_incomplete", "withdrawn", "not_started",
        "questionnaire_complete", "questionnaire_partial", "questionnaire_unanswered", "questions_expected", "correct", "incorrect", "missing_answers", "fallback_exposure_observed",
        "fallback_exposure_yes", "fallback_exposure_unknown_started", "semantic_review_cells",
        "semantic_opportunity_ratings", "semantic_no_critical_error", "semantic_critical_error", "semantic_unassessed")}
    by_cell = {(lid, name): zero_row() for lid in lessons for name in ARMS}
    for a in assignments.values():
        row = by_cell[(a["lesson_id"], a["arm"])]
        row["allocated"] += 1
        row["questions_expected"] += len(lessons[a["lesson_id"]]["question_ids"])
    seen = set()
    for o in observation["outcomes"]:
        if not _keys(o, OUTCOME) or not _id(o["learner_group_id"]) or o["learner_group_id"] not in assignments:
            err("unknown_or_invalid_outcome"); continue
        learner = o["learner_group_id"]
        if learner in seen:
            err("duplicate_outcome"); continue
        seen.add(learner)
        a = assignments[learner]; row = by_cell[(a["lesson_id"], a["arm"])]; questions = set(lessons[a["lesson_id"]]["question_ids"])
        status = o["status"]
        if status not in STATUSES or not _keys(o["answers"], questions) or not all(v in ("correct", "incorrect", None) for v in o["answers"].values()):
            err("invalid_outcome_or_answer_set"); continue
        started = o["started_at"] is not None
        try:
            if started and not frozen < _time(o["started_at"]) <= recorded:
                raise ValueError("started before allocation")
        except (ValueError, TypeError, OverflowError):
            err("invalid_start_time"); continue
        if ((status in ("completed", "incomplete") and not started) or (status == "not_started" and started)
                or (status in ("withdrawn", "not_started") and (any(v is not None for v in o["answers"].values()) or o["fallback_exposed"] is not None))
                or (o["fallback_exposed"] is not None and type(o["fallback_exposed"]) is not bool)):
            err("inconsistent_attrition_or_fallback"); continue
        row[{"completed": "viewing_completed", "incomplete": "viewing_incomplete"}.get(status, status)] += 1
        row["started"] += int(started)
        answered_count = sum(answer is not None for answer in o["answers"].values())
        questionnaire_state = ("questionnaire_complete" if answered_count == len(questions) else
                               "questionnaire_partial" if answered_count else "questionnaire_unanswered")
        row[questionnaire_state] += 1
        for answer in o["answers"].values():
            row["missing_answers" if answer is None else answer] += 1
        if started:
            if o["fallback_exposed"] is None:
                row["fallback_exposure_unknown_started"] += 1
            else:
                row["fallback_exposure_observed"] += 1
                row["fallback_exposure_yes"] += int(o["fallback_exposed"])
    if seen != set(assignments):
        err("missing_allocated_outcomes")
    review_cells = set()
    for r in observation["semantic_reviews"]:
        if (not _keys(r, REVIEW) or not _id(r["reviewer_group_id"]) or r["reviewer_group_id"] not in reviewers
                or not _id(r["lesson_id"]) or r["lesson_id"] not in lessons or r["arm"] not in ARMS):
            err("unknown_or_invalid_semantic_review"); continue
        key = (r["reviewer_group_id"], r["lesson_id"], r["arm"])
        if key in review_cells:
            err("duplicate_semantic_review"); continue
        review_cells.add(key)
        opps = set(lessons[r["lesson_id"]]["critical_opportunity_ids"])
        if not _keys(r["opportunities"], opps) or not all(v in ("no_critical_error", "critical_error", "unassessed") for v in r["opportunities"].values()):
            err("invalid_semantic_opportunity_ratings"); continue
        row = by_cell[(r["lesson_id"], r["arm"])]; row["semantic_review_cells"] += 1
        row["semantic_opportunity_ratings"] += len(opps)
        for v in r["opportunities"].values():
            row["semantic_"+v] += 1
    if len(review_cells) != len(reviewers) * len(lessons) * len(ARMS):
        err("missing_semantic_review_cells")
    for row in by_cell.values():
        row["answered"] = row["correct"] + row["incorrect"]
        row["semantic_assessed"] = row["semantic_no_critical_error"] + row["semantic_critical_error"]
    summary = {name: {key: sum(by_cell[(lid, name)][key] for lid in lessons)
                      for key in by_cell[(next(iter(lessons)), name)]} for name in ARMS}
    anon_cells = [{"lesson_ordinal": i+1, "arms": {name: by_cell[(lid, name)] for name in ARMS}}
                  for i, lid in enumerate(lessons)]
    return report(summary, anon_cells)

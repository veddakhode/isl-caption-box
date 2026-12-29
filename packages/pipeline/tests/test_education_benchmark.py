"""Invented IDs/digests and outcomes only; no actual participant or sign data."""
from copy import deepcopy
import hashlib
import json

import pytest
from isl_caption.education_benchmark import ARMS, VERSION, audit_education_comparison, canonical_digest, lesson_material_digest


def digest(label):
    return hashlib.sha256(label.encode()).hexdigest()


def evidence(ref, scope):
    return dict(evidence_id=ref, version="v1", scope=scope, status="approved",
                granted_at="2000-01-01T00:00:00Z", expires_at="2099-01-01T00:00:00Z", revoked_at=None)


def fixture():
    lesson = dict(lesson_id="lesson-a", lesson_group_id="heldout-topic-a", objective_sha256=digest("objective"),
                  source_sha256=digest("source"), captions_sha256=digest("caption"), questionnaire_sha256=digest("questionnaire"),
                  question_ids=["q1", "q2"], critical_opportunity_ids=["op1", "op2"], arms={})
    for arm in ARMS:
        human = arm == ARMS[1]
        lesson["arms"][arm] = dict(material_sha256=lesson_material_digest(lesson), artifact_sha256=digest(arm),
              rights=evidence("rights-"+arm, "benchmark_stimulus_rights"), performer_group_id="performer-a" if human else None,
              performer_consent=evidence("performer-consent", "benchmark_performer_consent") if human else None,
              build_sha256=digest("build") if arm == ARMS[2] else None)
    protocol = dict(schema_version=VERSION, data_kind="synthetic_only", registered_at="2020-01-01T00:00:00Z",
                    development_lesson_groups=["dev-topic-a"], development_learner_groups=["dev-learner-a"],
                    development_material_sha256s=[digest("dev-material")], learner_roster=["learner-a", "learner-b", "learner-c", "learner-d"],
                    lessons=[lesson], reviewers=[dict(reviewer_group_id="reviewer-a", review_attestation=evidence("review-a", "independent_deaf_led_benchmark_review")),
                                                dict(reviewer_group_id="reviewer-b", review_attestation=evidence("review-b", "independent_deaf_led_benchmark_review"))])
    allocation = dict(protocol_sha256=canonical_digest(protocol), frozen_at="2020-02-01T00:00:00Z", assignments=[])
    obs = dict(protocol_sha256=canonical_digest(protocol), allocation_sha256="", recorded_at="2020-03-01T00:00:00Z", outcomes=[], semantic_reviews=[])
    cases = [("learner-a", ARMS[0], "completed", {"q1":"correct", "q2":"incorrect"}, False),
             ("learner-b", ARMS[1], "completed", {"q1":"correct", "q2":None}, None),
             ("learner-c", ARMS[2], "incomplete", {"q1":"incorrect", "q2":None}, True),
             ("learner-d", ARMS[2], "withdrawn", {"q1":None, "q2":None}, None)]
    for learner,arm,status,answers,fallback in cases:
        allocation["assignments"].append(dict(learner_group_id=learner, lesson_id="lesson-a", arm=arm, consent=evidence("consent-"+learner, "benchmark_learner_participation")))
        obs["outcomes"].append(dict(learner_group_id=learner,status=status,started_at="2020-02-02T00:00:00Z",answers=answers,fallback_exposed=fallback))
    for arm in ARMS:
        for reviewer in ("reviewer-a", "reviewer-b"):
            obs["semantic_reviews"].append(dict(reviewer_group_id=reviewer, lesson_id="lesson-a", arm=arm,
                opportunities={"op1":"critical_error" if arm==ARMS[2] else "no_critical_error", "op2":"unassessed"}))
    obs["allocation_sha256"] = canonical_digest(allocation)
    return protocol, allocation, obs


def audit(p,a,o,*,rebind=True):
    # Re-freezing mutated synthetic metadata tests the structural checks even if
    # someone supplies internally consistent but invalid data.
    if rebind:
        a["protocol_sha256"] = o["protocol_sha256"] = canonical_digest(p)
        o["allocation_sha256"] = canonical_digest(a)
    return audit_education_comparison(p,a,o,expected_protocol_sha256=canonical_digest(p),expected_allocation_sha256=canonical_digest(a))


def blocked(result, code):
    assert result["state"] == "blocked"
    assert code in result["errors"]
    assert result["arms"] is None and result["preregistered_roster_count"] is None
    assert result["publishable"] is result["native_validation"] is False


def test_counts_no_inflation_or_private_ids():
    result = audit(*fixture())
    assert result["state"] == "synthetic_metadata_consistent"
    assert result["preregistered_roster_count"] == 4
    assert result["publishable"] is result["native_validation"] is False
    assert result["errors"] == {}
    arms = result["arms"]
    assert arms[ARMS[0]]["answered"] == 2
    assert arms[ARMS[1]]["questions_expected"] == 2 and arms[ARMS[1]]["missing_answers"] == 1
    row = arms[ARMS[2]]
    assert row["allocated"] == row["started"] == 2
    assert row["viewing_incomplete"] == row["withdrawn"] == 1
    assert row["questions_expected"] == 4 and row["incorrect"] == 1 and row["missing_answers"] == 3
    assert row["fallback_exposure_yes"] == row["fallback_exposure_observed"] == row["fallback_exposure_unknown_started"] == 1
    assert row["semantic_review_cells"] == row["semantic_critical_error"] == row["semantic_unassessed"] == row["semantic_assessed"] == 2
    assert row["semantic_opportunity_ratings"] == 4
    serialized = json.dumps(result)
    assert all(s not in serialized for s in ("reviewer-a", "learner-a", "performer-a", "lesson-a", "consent-"))
    for row in arms.values():
        assert row["allocated"] == sum(row[k] for k in ("viewing_completed","viewing_incomplete","withdrawn","not_started"))
        assert row["questions_expected"] == row["answered"] + row["missing_answers"]
        assert row["allocated"] == sum(row[k] for k in ("questionnaire_complete", "questionnaire_partial", "questionnaire_unanswered"))
        assert row["started"] == row["fallback_exposure_observed"] + row["fallback_exposure_unknown_started"]
        assert row["semantic_opportunity_ratings"] == row["semantic_assessed"] + row["semantic_unassessed"]


def test_explicit_not_started_counts_as_missing_not_wrong():
    p,a,o=fixture(); row=o["outcomes"][3]; row.update(status="not_started",started_at=None)
    result=audit(p,a,o); assert result["state"]=="synthetic_metadata_consistent"
    row=result["arms"][ARMS[2]]; assert row["not_started"]==1 and row["started"]==1 and row["missing_answers"]==3


@pytest.mark.parametrize("target,key,value,code", [
    ("protocol","schema_version","v2","invalid_protocol"),("protocol","data_kind","real","real_data_not_supported"),
    ("protocol","registered_at","2030-01-01T00:00:00Z","invalid_registration_timeline"),
    ("allocation","frozen_at","2019-01-01T00:00:00Z","invalid_registration_timeline"),
    ("observation","recorded_at","2020-02-01T00:00:00Z","invalid_registration_timeline"),
    ("protocol","learner_roster",["learner-a","learner-a"],"invalid_protocol_lists"),
    ("protocol","learner_roster",["learner-a","learner-b","learner-c","learner-d","learner-e"],"allocation_roster_mismatch"),
    ("protocol","development_learner_groups",["learner-a"],"learner_identity_leakage"),
    ("protocol","development_lesson_groups",["heldout-topic-a"],"development_lesson_leakage"),
    ("protocol","development_material_sha256s",[digest("questionnaire")],"development_lesson_leakage"),
    ("outcome","status","unknown","invalid_outcome_or_answer_set"),
    ("outcome","started_at","2020-01-30T00:00:00Z","invalid_start_time"),
    ("outcome","fallback_exposed",2,"inconsistent_attrition_or_fallback"),
    ("outcome","fallback_exposed",0,"inconsistent_attrition_or_fallback"),
    ("outcome","answers",{"q1":True,"q2":"incorrect"},"invalid_outcome_or_answer_set"),
    ("outcome","answers",{"q1":"correct"},"invalid_outcome_or_answer_set"),
    ("outcome","status","withdrawn","inconsistent_attrition_or_fallback"),
    ("outcome","status","not_started","inconsistent_attrition_or_fallback"),
    ("review","opportunities",{"op1":2,"op2":"unassessed"},"invalid_semantic_opportunity_ratings"),
    ("review","opportunities",{"op1":"critical_error"},"invalid_semantic_opportunity_ratings"),
    ("arm","material_sha256",digest("wrong"),"unmatched_arm_material"),
    ("arm","artifact_sha256",digest(ARMS[0]),"duplicate_arm_artifact"),
    ("arm","build_sha256",None,"missing_signsaath_build_digest"),
    ("consent","status","revoked","learner_consent_not_current"),
    ("consent","scope","benchmark_performer_consent","learner_consent_not_current"),
    ("consent","expires_at","2020-02-10T00:00:00Z","learner_consent_not_current"),
    ("consent","version","unknown","learner_consent_not_current"),
    ("performer","revoked_at","2020-02-02T00:00:00Z","human_performer_consent_not_current"),
    ("rights","scope","public_teaching","stimulus_rights_not_current"),
    ("reviewer","scope","benchmark_learner_participation","reviewer_attestation_not_current"),
])
def test_invalid_fields(target,key,value,code):
    p,a,o=fixture(); targets={"protocol":p,"allocation":a,"observation":o,"outcome":o["outcomes"][0],"review":o["semantic_reviews"][0],
        "arm":p["lessons"][0]["arms"][ARMS[2]],"consent":a["assignments"][0]["consent"],
        "performer":p["lessons"][0]["arms"][ARMS[1]]["performer_consent"],"rights":p["lessons"][0]["arms"][ARMS[0]]["rights"],
        "reviewer":p["reviewers"][0]["review_attestation"]}
    targets[target][key]=value
    blocked(audit(p,a,o),code)


@pytest.mark.parametrize("case,code", [
    ("missing-arm","incomplete_matched_arm_allocation"),("missing-arm-profile","invalid_matched_lesson"),
    ("duplicate-learner","duplicate_learner_assignment"),("duplicate-consent","duplicate_learner_consent_reference"),
    ("duplicate-lesson","duplicate_lesson_or_group"),("duplicate-reviewer","duplicate_reviewer"),
    ("performer-reviewer","reviewer_not_independent"),("learner-reviewer","learner_identity_leakage"),
    ("missing-outcome","missing_allocated_outcomes"),("duplicate-outcome","duplicate_outcome"),
    ("extra-outcome","unknown_or_invalid_outcome"),("duplicate-review","duplicate_semantic_review"),
    ("missing-review","missing_semantic_review_cells"),("extra-review","unknown_or_invalid_semantic_review"),
])
def test_completeness_and_non_leakage(case,code):
    p,a,o=fixture()
    if case=="missing-arm": a["assignments"][1]["arm"]=ARMS[0]
    elif case=="missing-arm-profile": del p["lessons"][0]["arms"][ARMS[1]]
    elif case=="duplicate-learner": a["assignments"].append(deepcopy(a["assignments"][0]))
    elif case=="duplicate-consent": a["assignments"][1]["consent"]=deepcopy(a["assignments"][0]["consent"])
    elif case=="duplicate-lesson": p["lessons"].append(deepcopy(p["lessons"][0]))
    elif case=="duplicate-reviewer": p["reviewers"].append(deepcopy(p["reviewers"][0]))
    elif case=="performer-reviewer": p["reviewers"][0]["reviewer_group_id"]="performer-a"
    elif case=="learner-reviewer": p["reviewers"][0]["reviewer_group_id"]="learner-a"
    elif case=="missing-outcome": o["outcomes"].pop()
    elif case=="duplicate-outcome": o["outcomes"].append(deepcopy(o["outcomes"][0]))
    elif case=="extra-outcome": o["outcomes"][0]["learner_group_id"]="extra-learner"
    elif case=="duplicate-review": o["semantic_reviews"].append(deepcopy(o["semantic_reviews"][0]))
    elif case=="missing-review": o["semantic_reviews"].pop()
    elif case=="extra-review": o["semantic_reviews"][0]["reviewer_group_id"]="extra-reviewer"
    blocked(audit(p,a,o),code)


def test_external_pins_and_version_references():
    p,a,o=fixture(); hp,ha=canonical_digest(p),canonical_digest(a)
    p["lessons"][0]["objective_sha256"]=digest("changed")
    blocked(audit_education_comparison(p,a,o,expected_protocol_sha256=hp,expected_allocation_sha256=ha),"protocol_digest_mismatch")
    p,a,o=fixture(); hp,ha=canonical_digest(p),canonical_digest(a)
    a["assignments"][0]["arm"]=ARMS[1]
    blocked(audit_education_comparison(p,a,o,expected_protocol_sha256=hp,expected_allocation_sha256=ha),"allocation_digest_mismatch")
    p,a,o=fixture(); o["protocol_sha256"]=digest("wrong")
    blocked(audit(p,a,o,rebind=False),"protocol_reference_mismatch")
    p,a,o=fixture(); o["allocation_sha256"]=digest("wrong")
    blocked(audit(p,a,o,rebind=False),"allocation_reference_mismatch")


@pytest.mark.parametrize("p,a,o", [(None,{},{}), ({},None,{}), ({},{},None)])
def test_malformed_top_level(p,a,o):
    blocked(audit_education_comparison(p,a,o,expected_protocol_sha256="",expected_allocation_sha256=""),"invalid_protocol")


def test_anonymous_cell_denominators_and_no_mixed_build_versions():
    p,a,o=fixture()
    report=audit(p,a,o); assert report["matched_lesson_cells"]==[{"lesson_ordinal":1,"arms":report["arms"]}]
    second=deepcopy(p["lessons"][0]); second.update(lesson_id="lesson-b",lesson_group_id="heldout-topic-b",
        source_sha256=digest("second-source"),questionnaire_sha256=digest("second-quiz"))
    for name,arm in second["arms"].items():
        arm["material_sha256"]=lesson_material_digest(second); arm["artifact_sha256"]=digest("second-"+name)
    second["arms"][ARMS[2]]["build_sha256"]=digest("different-build")
    p["lessons"].append(second)
    blocked(audit(p,a,o),"mixed_signsaath_build_versions")


def test_actual_consent_scope_is_not_inferred_from_model_or_learn_ledger():
    p,a,o=fixture(); a["assignments"][0]["consent"]["scope"]="ml_training_and_evaluation"
    blocked(audit(p,a,o),"learner_consent_not_current")
    p,a,o=fixture(); p["lessons"][0]["arms"][ARMS[1]]["performer_consent"]["scope"]="learn_isl_public_product_teaching"
    blocked(audit(p,a,o),"human_performer_consent_not_current")


def test_unknown_fallback_and_unassessed_are_not_zero_error_evidence():
    p,a,o=fixture()
    for r in o["semantic_reviews"]:
        r["opportunities"]={"op1":"unassessed","op2":"unassessed"}
    o["outcomes"][2]["fallback_exposed"]=None
    row=audit(p,a,o)["arms"][ARMS[2]]
    assert row["semantic_assessed"]==row["semantic_critical_error"]==0 and row["semantic_unassessed"]==4
    assert row["fallback_exposure_yes"]==row["fallback_exposure_observed"]==0 and row["fallback_exposure_unknown_started"]==2


def test_two_matched_lessons_preserve_anonymous_cell_counts():
    p,a,o=fixture()
    second=deepcopy(p["lessons"][0]); second.update(lesson_id="lesson-b",lesson_group_id="heldout-topic-b",
        source_sha256=digest("second-source"),questionnaire_sha256=digest("second-quiz"))
    for name,arm in second["arms"].items():
        arm["material_sha256"]=lesson_material_digest(second); arm["artifact_sha256"]=digest("second-"+name)
    p["lessons"].append(second)
    for i,arm in enumerate(ARMS):
        ident=f"new-learner-{i}"; p["learner_roster"].append(ident)
        a["assignments"].append(dict(learner_group_id=ident,lesson_id="lesson-b",arm=arm,consent=evidence("new-consent-"+str(i),"benchmark_learner_participation")))
        o["outcomes"].append(dict(learner_group_id=ident,status="not_started",started_at=None,answers={"q1":None,"q2":None},fallback_exposed=None))
    for r in deepcopy(o["semantic_reviews"]):
        r["lesson_id"]="lesson-b"; o["semantic_reviews"].append(r)
    result=audit(p,a,o); assert result["state"]=="synthetic_metadata_consistent"
    assert [c["lesson_ordinal"] for c in result["matched_lesson_cells"]]==[1,2]
    assert result["preregistered_roster_count"]==7
    for arm in ARMS:
        assert result["matched_lesson_cells"][1]["arms"][arm]["not_started"]==1
        for key,value in result["arms"][arm].items():
            assert value==sum(c["arms"][arm][key] for c in result["matched_lesson_cells"])


@pytest.mark.parametrize("kind,code", [("arm", "development_arm_artifact_leakage"), ("matched", "development_matched_material_leakage")])
def test_development_artifact_or_matched_material_leakage(kind,code):
    p,a,o=fixture(); lesson=p["lessons"][0]
    p["development_material_sha256s"].append(lesson["arms"][ARMS[2]]["artifact_sha256"] if kind=="arm" else lesson_material_digest(lesson))
    blocked(audit(p,a,o),code)


def test_exact_heldout_artifact_reused_across_different_lesson_groups():
    p,a,o=fixture(); second=deepcopy(p["lessons"][0]); second.update(lesson_id="lesson-b",lesson_group_id="heldout-topic-b",
        source_sha256=digest("second-source"),questionnaire_sha256=digest("second-quiz"))
    for name,arm in second["arms"].items():
        arm["material_sha256"]=lesson_material_digest(second)
        if name!=ARMS[2]: arm["artifact_sha256"]=digest("second-"+name)
    p["lessons"].append(second)
    blocked(audit(p,a,o),"duplicate_arm_artifact")


def test_completed_viewing_is_not_assessment_completion():
    p,a,o=fixture(); o["outcomes"][1]["answers"]={"q1":None,"q2":None}
    result=audit(p,a,o); assert result["state"]=="synthetic_metadata_consistent"
    human=result["arms"][ARMS[1]]
    assert human["viewing_completed"]==human["questionnaire_unanswered"]==1
    assert human["questionnaire_complete"]==human["questionnaire_partial"]==human["answered"]==0
    assert human["missing_answers"]==2
    captions=result["arms"][ARMS[0]]; assert captions["viewing_completed"]==captions["questionnaire_complete"]==1
    signsaath=result["arms"][ARMS[2]]; assert signsaath["viewing_incomplete"]==signsaath["questionnaire_partial"]==signsaath["questionnaire_unanswered"]==1

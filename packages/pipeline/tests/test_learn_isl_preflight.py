import copy
import hashlib
import json
import pytest
from isl_caption.learn_isl_preflight import (VERSION,EVIDENCE_VERSION,CONSENT_SCOPE,RIGHTS_SCOPE,CHECKS,
    audit_learn_isl,lesson_review_digest,main)

@pytest.fixture
def packet(tmp_path):
    captures=[];rights=[];records=[]
    for i in range(3):
        # Invented non-media bytes, not sign data or playable footage.
        path=f"synthetic{i}.mp4";data=f"synthetic non-media stub {i}".encode()
        (tmp_path/path).write_bytes(data);digest=hashlib.sha256(data).hexdigest()
        c=dict(capture_id=f"fake-capture-{i}",source_kind="human_signed_recording",source_ref=f"fake-source-{i}",
               origin_evidence_id=f"fake-origin-{i}",native_signer_verified=True,single_signer_verified=True,
               media_path=path,media_sha256=digest,signer_id=f"fake-signer-{i}",consent_version="v1",
               rights_id=f"fake-rights-{i}",rights_version="v1")
        captures.append(c)
        rights.append(dict(rights_id=c["rights_id"],rights_version="v1",capture_id=c["capture_id"],media_sha256=digest,
            source_ref=c["source_ref"],basis="explicit_written_permission",terms_ref="synthetic terms",
            attribution="Synthetic only",scope=RIGHTS_SCOPE,commercial_permitted=True,redistribution_permitted=True,
            teaching_permitted=True,evidence_id=f"fake-rights-evidence-{i}",status="approved",reviewed_at="2020-01-01T00:00:00Z",
            expires_at="2999-01-01T00:00:00Z",revoked_at=None))
        records.append(dict(signer_id=c["signer_id"],consent_version="v1",scope=CONSENT_SCOPE,
            commercial_permitted=True,granted_at="2020-01-01T00:00:00Z",status="active"))
    lesson=dict(lesson_id="fake-lesson",revision="v1",review_version="v1",level="foundation",title="Synthetic only",
        objectives=["Synthetic objective"],context="Synthetic context",deaf_culture_notes="Synthetic note",
        vocabulary=[dict(concept_id="fake-concept",meaning="Synthetic meaning",usage_context="Synthetic usage",
            variants=[dict(variant_id=f"fake-variant-{i}",regional_context="Synthetic variant context",capture_id=captures[i]["capture_id"]) for i in range(2)])],
        grammar_examples=[dict(context="Synthetic grammar context",explanation="Synthetic explanation",capture_id=captures[2]["capture_id"])],
        practice=[dict(prompt="Synthetic prompt",accepted_variant_ids=["fake-variant-0","fake-variant-1"],feedback="Synthetic feedback")])
    review=dict(lesson_id=lesson["lesson_id"],revision="v1",review_version="v1",lesson_sha256=lesson_review_digest(lesson,captures),
        reviewer_id="fake-reviewer",reviewer_evidence_id="fake-pedagogy-evidence",native_deaf_isl_educator_verified=True,
        deaf_led=True,checks={k:True for k in CHECKS},status="approved",reviewed_at="2020-01-01T00:00:00Z",
        expires_at="2999-01-01T00:00:00Z",revoked_at=None)
    return dict(schema_version=VERSION,lessons=[lesson],captures=captures),dict(schema_version=EVIDENCE_VERSION,rights=rights,pedagogy_reviews=[review]),dict(schema_version="1.0.0",record_count=3,records=records),tmp_path
def run(packet):return audit_learn_isl(*packet[:3],artifact_root=packet[3])
def denied(packet,reason,read=False):
    r=run(packet);assert r["preflight_state"]=="blocked" and not r["publishable"]
    assert r["learner_state"]=="blocked" and reason in r["errors"]
    if not read:assert r["artifact_checks"]==0
    return r
def test_pass_metadata_only(packet):
    r=run(packet)
    assert r["preflight_state"]=="metadata_preflight_passed" and r["artifact_checks"]==3
    assert r["learner_state"]=="blocked" and r["publishable"] is False
    assert "fake-signer" not in json.dumps(r) and "fake-reviewer" not in json.dumps(r) and "synthetic0.mp4" not in json.dumps(r)
def test_empty(packet):
    r=audit_learn_isl(dict(schema_version=VERSION,lessons=[],captures=[]),None,None,artifact_root=packet[3])
    assert r["preflight_state"]=="empty" and r["learner_state"]=="empty" and not r["publishable"] and r["artifact_checks"]==0
def test_empty_unlinked(packet):
    packet[0]["lessons"]=[];denied(packet,"unlinked_captures")
@pytest.mark.parametrize("kind",["generated_avatar","neural_generated","unknown","synthetic","pose_only"])
def test_generated_blocked(packet,kind):
    packet[0]["captures"][0]["source_kind"]=kind;denied(packet,"not_reviewed_human_native_capture")
@pytest.mark.parametrize("f",["native_signer_verified","single_signer_verified"])
def test_unreviewed_origin(packet,f):
    packet[0]["captures"][0][f]=False;denied(packet,"not_reviewed_human_native_capture")
@pytest.mark.parametrize("change,reason",[
    ({"commercial_permitted":False},"rights_not_current_or_not_product_teaching"),
    ({"redistribution_permitted":False},"rights_not_current_or_not_product_teaching"),
    ({"teaching_permitted":False},"rights_not_current_or_not_product_teaching"),
    ({"scope":"free_noncommercial"},"rights_not_current_or_not_product_teaching"),
    ({"basis":"free_web_access"},"rights_not_current_or_not_product_teaching"),
    ({"media_sha256":"0"*64},"rights_not_current_or_not_product_teaching"),
    ({"expires_at":"2021-01-01T00:00:00Z"},"rights_not_current_or_not_product_teaching"),
    ({"status":"revoked"},"rights_revocation_requires_reconciliation"),
    ({"reviewed_at":"2999-01-01T00:00:00Z"},"rights_not_current_or_not_product_teaching")])
def test_rights_denied(packet,change,reason):
    packet[1]["rights"][0].update(change);denied(packet,reason)
def test_rights_missing_version(packet):
    packet[0]["captures"][0]["rights_version"]="v2";denied(packet,"missing_rights_version")
@pytest.mark.parametrize("change,reason",[
    ({"status":"revoked"},"consent_revoked"),({"status":"pending"},"consent_pending"),
    ({"expires_at":"2021-01-01T00:00:00Z"},"consent_expired"),
    ({"granted_at":"2999-01-01T00:00:00Z"},"consent_pending"),
    ({"commercial_permitted":False},"commercial_not_permitted"),
    ({"scope":"ml_training_and_evaluation"},"consent_scope_not_teaching")])
def test_consent_denied(packet,change,reason):
    packet[2]["records"][0].update(change);denied(packet,reason)
def test_consent_missing_version(packet):
    packet[0]["captures"][0]["consent_version"]="v2";denied(packet,"missing_consent")
def test_duplicate_consent(packet):
    l=packet[2];l["records"].append(copy.deepcopy(l["records"][0]));l["record_count"]+=1
    denied(packet,"invalid_consent_ledger")
def test_prior_revocation(packet):
    l=packet[2];r=copy.deepcopy(l["records"][0]);r.update(consent_version="v0",status="revoked");l["records"].append(r);l["record_count"]+=1
    denied(packet,"signer_revocation_requires_reconciliation")
@pytest.mark.parametrize("change,reason",[
    ({"deaf_led":False},"pedagogy_not_current_or_deaf_led"),
    ({"native_deaf_isl_educator_verified":False},"pedagogy_not_current_or_deaf_led"),
    ({"status":"revoked"},"pedagogy_revocation_requires_reconciliation"),
    ({"expires_at":"2021-01-01T00:00:00Z"},"pedagogy_not_current_or_deaf_led"),
    ({"lesson_sha256":"0"*64},"lesson_review_digest_mismatch")])
def test_review_denied(packet,change,reason):
    packet[1]["pedagogy_reviews"][0].update(change);denied(packet,reason)
def test_incomplete_review_check(packet):
    packet[1]["pedagogy_reviews"][0]["checks"].pop("regional_variants");denied(packet,"pedagogy_not_current_or_deaf_led")
@pytest.mark.parametrize("field,value",[("title","changed"),("objectives",["changed"]),("deaf_culture_notes","changed"),("context","changed")])
def test_edit_invalidates_review(packet,field,value):
    packet[0]["lessons"][0][field]=value;denied(packet,"lesson_review_digest_mismatch")
def test_context_edit_invalidates_review(packet):
    packet[0]["lessons"][0]["vocabulary"][0]["variants"][0]["regional_context"]="changed"
    denied(packet,"lesson_review_digest_mismatch")
def test_capture_edit_invalidates_review(packet):
    packet[0]["captures"][0]["origin_evidence_id"]="changed";denied(packet,"lesson_review_digest_mismatch")
def test_missing_review_version(packet):
    packet[0]["lessons"][0]["review_version"]="v2";denied(packet,"missing_pedagogy_version")
def test_invalid_practice(packet):
    packet[0]["lessons"][0]["practice"][0]["accepted_variant_ids"]=["not-linked"];denied(packet,"invalid_practice")
def test_invalid_grammar_link(packet):
    packet[0]["lessons"][0]["grammar_examples"][0]["capture_id"]="not-linked";denied(packet,"missing_linked_capture")
def test_missing_objective(packet):
    packet[0]["lessons"][0]["objectives"]=[];denied(packet,"invalid_lesson")
def test_duplicate_capture(packet):
    packet[0]["captures"].append(copy.deepcopy(packet[0]["captures"][0]));denied(packet,"duplicate_capture")
def test_duplicate_rights(packet):
    packet[1]["rights"].append(copy.deepcopy(packet[1]["rights"][0]));denied(packet,"duplicate_rights_record")
def test_duplicate_review(packet):
    packet[1]["pedagogy_reviews"].append(copy.deepcopy(packet[1]["pedagogy_reviews"][0]));denied(packet,"duplicate_pedagogy_record")
@pytest.mark.parametrize("path",["../escape.mp4","/escape.mp4","folder/../a.mp4","https://example.invalid/a.mp4","file.pose"])
def test_invalid_path(packet,path):
    packet[0]["captures"][0]["media_path"]=path;denied(packet,"invalid_capture")
def test_hash_mismatch(packet):
    (packet[3]/"synthetic0.mp4").write_bytes(b"changed")
    denied(packet,"capture_hash_mismatch",read=True)
def test_missing_file(packet):
    (packet[3]/"synthetic0.mp4").unlink()
    denied(packet,"capture_missing_or_outside",read=True)
def test_symlink(packet):
    p=packet[3]/"synthetic0.mp4";p.unlink();p.symlink_to(packet[3]/"synthetic1.mp4")
    denied(packet,"capture_symlink",read=True)
def test_cli_duplicate_json(packet,capsys):
    root=packet[3];mp=root/"manifest.json";ep=root/"evidence.json";lp=root/"consent.json"
    for p,d in zip((mp,ep,lp),packet):p.write_text(json.dumps(d))
    args=["--manifest",str(mp),"--evidence",str(ep),"--consent-ledger",str(lp)]
    assert main(args)==0;assert json.loads(capsys.readouterr().out)["publishable"] is False
    mp.write_text('{"lessons":[],"lessons":[]}')
    assert main(args)==2;assert json.loads(capsys.readouterr().out)["learner_state"]=="blocked"
def test_prior_rights_revocation_other_id(packet):
    r=copy.deepcopy(packet[1]["rights"][0]);r.update(rights_id="old-rights",status="revoked")
    packet[1]["rights"].append(r);denied(packet,"rights_revocation_requires_reconciliation")
def test_prior_pedagogy_revocation(packet):
    r=copy.deepcopy(packet[1]["pedagogy_reviews"][0]);r.update(review_version="v0",status="revoked")
    packet[1]["pedagogy_reviews"].append(r);denied(packet,"pedagogy_revocation_requires_reconciliation")
def test_unknown_capture_field_denied(packet):
    packet[0]["captures"][0]["download_url"]="https://example.invalid/media"
    denied(packet,"invalid_capture")
def test_unknown_lesson_field_denied(packet):
    packet[0]["lessons"][0]["generated_example"]="synthetic"
    denied(packet,"invalid_lesson")

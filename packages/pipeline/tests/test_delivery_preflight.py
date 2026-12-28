"""Synthetic-only delivery package gate. No real media, sign data or reviewers."""
import copy
import hashlib
import json

import pytest
from isl_caption.delivery_preflight import (
    VERSION,EVIDENCE_VERSION,RECEIPT_VERSION,SCOPE,CHECKS,MAX_INPUT,MAX_ARTIFACT,
    audit_delivery,delivery_manifest_digest,main,
)
from isl_caption.pose_io import build_plan

CAPTIONS="1\n00:00:00,000 --> 00:00:01,000\nHello.\n\n2\n00:00:01,000 --> 00:00:03,000\nSecond quantum.\n"
START="2020-01-01T00:00:00Z"
RENDER="2021-01-01T00:00:00Z"
CREATED="2021-01-02T00:00:00Z"
REVIEWED="2021-01-03T00:00:00Z"
EXPIRES="2999-01-01T00:00:00Z"

def put(root,rel,data):
    if isinstance(data,dict):data=json.dumps(data,ensure_ascii=False).encode()
    (root/rel).write_bytes(data)
    return dict(path=rel,sha256=hashlib.sha256(data).hexdigest(),byte_size=len(data))

def receipt_for(m):
    a=m["artifacts"];mapping={role:v["sha256"] for role,v in a.items() if role!="renderer_receipt"}
    mapping["captures"]={c["capture_id"]:c["sha256"] for c in m["captures"]}
    return dict(schema_version=RECEIPT_VERSION,renderer_build_id=m["renderer_build_id"],rendered_at=RENDER,
                settings=copy.deepcopy(m["settings"]),artifact_sha256=mapping)

def approve(p,receipt=True):
    m,e,_,root=p
    if receipt:m["artifacts"]["renderer_receipt"]=put(root,"fake-receipt.json",receipt_for(m))
    e["delivery_reviews"][0]["manifest_sha256"]=delivery_manifest_digest(m)

def rights_record(a,kind,ident):
    return dict(rights_id=a["rights_id"],rights_version=a["rights_version"],artifact_kind=kind,artifact_id=ident,
                sha256=a["sha256"],scope=SCOPE,basis="explicit_written_permission",evidence_id="fake-rights-proof",
                commercial_permitted=True,derivative_export_permitted=True,redistribution_permitted=True,
                status="approved",reviewed_at=START,expires_at=EXPIRES,revoked_at=None)

@pytest.fixture
def packet(tmp_path):
    # All media/build/capture bytes are deliberately non-media invented stubs.
    plan=build_plan(CAPTIONS,fmt="srt",source_lang="eng_Latn",prefer_neural=False,fps=15)
    plan.cues[0].gloss_tokens[0].pose_source="lexicon"
    plan.cues[1].gloss_tokens[0].pose_source="lexicon"
    a={
        "lesson_source":{**put(tmp_path,"fake-lesson.mp4",b"synthetic non-video source"),"rights_id":"fake-source-rights","rights_version":"v1"},
        "caption_input":{**put(tmp_path,"fake-caption.srt",CAPTIONS.encode()),"rights_id":"fake-caption-rights","rights_version":"v1"},
        "caption_plan":put(tmp_path,"fake-plan.json",plan.to_dict()),
        "renderer_build":put(tmp_path,"fake-renderer.zip",b"synthetic non-archive build"),
        "export":put(tmp_path,"fake-output.webm",b"synthetic non-video export"),
    }
    captures=[];rights=[rights_record(a[k],k,"fake-lesson") for k in ("lesson_source","caption_input")];records=[]
    for i,cue in enumerate(plan.cues):
        token=cue.gloss_tokens[0]
        c={**put(tmp_path,f"fake-capture-{i}.pose",f"synthetic non-pose bytes {i}".encode()),
           "capture_id":f"fake-capture-{i}","gloss":token.gloss,"source_kind":"human_capture",
           "origin_evidence_id":f"fake-origin-{i}","signer_id":f"fake-signer-{i}","consent_version":"v1",
           "rights_id":f"fake-capture-rights-{i}","rights_version":"v1"}
        captures.append(c);rights.append(rights_record(c,"capture",c["capture_id"]))
        records.append(dict(signer_id=c["signer_id"],consent_version="v1",scope=SCOPE,
                            commercial_permitted=True,granted_at=START,status="active"))
    coverage=[dict(cue_id=c.id,start_sec=c.start_sec,end_sec=c.end_sec,
                   state="captured_candidate" if i==0 else "unavailable",
                   token_capture_ids=[captures[i]["capture_id"]]+[None]*(len(c.gloss_tokens)-1))
              for i,c in enumerate(plan.cues)]
    m=dict(schema_version=VERSION,data_kind="synthetic_only",package_id="fake-package",lesson_id="fake-lesson",lesson_revision="v1",
           created_at=CREATED,review_id="fake-review",review_version="v1",renderer_build_id="fake-build",
           artifacts=a,settings=dict(format="webm",width=480,height=540,fps=15,frame_count=45),
           captures=captures,coverage=coverage)
    a["renderer_receipt"]=put(tmp_path,"fake-receipt.json",receipt_for(m))
    review=dict(review_id=m["review_id"],review_version="v1",package_id=m["package_id"],
                lesson_id=m["lesson_id"],lesson_revision="v1",manifest_sha256=delivery_manifest_digest(m),
                reviewer_id="fake-reviewer",review_evidence_id="fake-review-evidence",
                checks={k:True for k in CHECKS},status="approved",reviewed_at=REVIEWED,
                expires_at=EXPIRES,revoked_at=None)
    return m,dict(schema_version=EVIDENCE_VERSION,rights=rights,delivery_reviews=[review]),dict(
        schema_version="1.0.0",record_count=len(records),records=records),tmp_path

def run(p):return audit_delivery(*p[:3],artifact_root=p[3])
def denied(p,code,read=False):
    r=run(p)
    assert r["preflight_state"]=="blocked" and not r["publishable"] and not r["verified_signing"]
    assert not r["deterministic_rerender_verified"] and r["errors"]=={code:1},r
    assert r["coverage_counts"] is None and r["manifest_sha256"] is None and r["verified_artifact_sha256"] is None
    if not read:assert r["artifact_checks"]==0
    assert "fake-signer" not in json.dumps(r) and "fake-reviewer" not in json.dumps(r) and "fake-output.webm" not in json.dumps(r)
    return r

def test_mixed_capture_and_unavailable_pass_metadata_only(packet):
    r=run(packet)
    assert r["preflight_state"]=="metadata_preflight_passed",r
    assert r["artifact_checks"]==8 and r["coverage_counts"]=={"captured_candidate":1,"unavailable":1}
    assert r["manifest_sha256"]==delivery_manifest_digest(packet[0])
    assert r["verified_artifact_sha256"]=={k:packet[0]["artifacts"][k]["sha256"] for k in ("caption_plan","renderer_build","export")}
    assert not r["publishable"] and not r["verified_signing"] and not r["deterministic_rerender_verified"]
    assert "fake-signer" not in json.dumps(r) and "fake-reviewer" not in json.dumps(r)

@pytest.mark.parametrize("role",["lesson_source","caption_input","caption_plan","renderer_build","renderer_receipt","export"])
def test_artifact_tamper_same_length(packet,role):
    a=packet[0]["artifacts"][role];p=packet[3]/a["path"];raw=p.read_bytes();p.write_bytes(b"x"+raw[1:])
    denied(packet,"artifact_hash_mismatch",read=True)

def test_capture_tamper(packet):
    c=packet[0]["captures"][0];p=packet[3]/c["path"];raw=p.read_bytes();p.write_bytes(b"x"+raw[1:])
    denied(packet,"artifact_hash_mismatch",read=True)

def test_artifact_trailing_bytes(packet):
    p=packet[3]/packet[0]["artifacts"]["export"]["path"];p.write_bytes(p.read_bytes()+b"extra")
    denied(packet,"artifact_size_mismatch",read=True)

def test_manifest_edit_invalidates_review(packet):
    packet[0]["renderer_build_id"]="changed"
    denied(packet,"delivery_review_digest_mismatch")

def test_stale_review_after_rehashed_export(packet):
    packet[0]["artifacts"]["export"]=put(packet[3],"fake-output.webm",b"new output")
    denied(packet,"delivery_review_digest_mismatch")

@pytest.mark.parametrize("role",["renderer_build","export","caption_plan"])
def test_reapproval_cannot_reuse_stale_renderer_receipt(packet,role):
    m,_,_,root=packet
    if role=="caption_plan":
        plan=json.loads((root/m["artifacts"][role]["path"]).read_text())
        plan["warnings"].append("synthetic edit")
        m["artifacts"][role]=put(root,"fake-plan.json",plan)
    else:m["artifacts"][role]=put(root,m["artifacts"][role]["path"],b"new synthetic bytes")
    approve(packet,receipt=False)
    denied(packet,"renderer_receipt_mismatch",read=True)

def test_rehashed_caption_does_not_match_plan(packet):
    m,e,_,root=packet
    m["artifacts"]["caption_input"]={**put(root,"fake-caption.srt",CAPTIONS.replace("Hello.","Changed.").encode()),
                                     "rights_id":"fake-caption-rights","rights_version":"v1"}
    e["rights"][1]["sha256"]=m["artifacts"]["caption_input"]["sha256"]
    approve(packet);denied(packet,"caption_input_plan_mismatch",read=True)

def test_frame_count_and_fps_bound_to_plan(packet):
    packet[0]["settings"]["frame_count"]=46;approve(packet)
    denied(packet,"export_plan_settings_mismatch",read=True)

@pytest.mark.parametrize("field,value,reason",[
    ("state","captured_candidate","coverage_claim_mismatch"),
    ("start_sec",1.1,"coverage_timing_or_binding_mismatch"),
    ("token_capture_ids",[None,None],"capture_binding_mismatch"),
    ("token_capture_ids",["fake-capture-0",None],"capture_binding_mismatch"),
    ("token_capture_ids",["fake-capture-1","fake-capture-1"],"noncapture_binding"),
])
def test_mixed_coverage_fail_closed(packet,field,value,reason):
    packet[0]["coverage"][1][field]=value;approve(packet);denied(packet,reason,read=True)

def test_generated_cannot_be_candidate(packet):
    m,_,_,root=packet
    plan=json.loads((root/"fake-plan.json").read_text())
    token=plan["cues"][0]["gloss_tokens"][0];token["pose_source"]="procedural_baseline";token["pose_origin"]="neural_generated"
    m["artifacts"]["caption_plan"]=put(root,"fake-plan.json",plan)
    approve(packet);denied(packet,"coverage_claim_mismatch",read=True)

def test_missing_coverage_and_unused_capture_denied(packet):
    packet[0]["coverage"].pop();approve(packet);denied(packet,"coverage_cue_mismatch",read=True)

@pytest.mark.parametrize("update,reason",[
    ({"commercial_permitted":False},"rights_not_current_or_wrong_artifact"),
    ({"derivative_export_permitted":False},"rights_not_current_or_wrong_artifact"),
    ({"redistribution_permitted":False},"rights_not_current_or_wrong_artifact"),
    ({"sha256":"0"*64},"rights_not_current_or_wrong_artifact"),
    ({"artifact_id":"different-lesson"},"rights_not_current_or_wrong_artifact"),
    ({"scope":"research_only"},"rights_not_current_or_wrong_artifact"),
    ({"expires_at":RENDER},"rights_not_current_or_wrong_artifact"),
    ({"status":"revoked"},"rights_revocation_requires_reconciliation"),
])
def test_rights_current_and_exact_scope(packet,update,reason):
    packet[1]["rights"][0].update(update);denied(packet,reason)

def test_rights_version_missing(packet):
    packet[0]["captures"][0]["rights_version"]="v2";approve(packet);denied(packet,"rights_version_missing")

def test_revoked_rights_different_id_same_asset(packet):
    r=copy.deepcopy(packet[1]["rights"][2]);r.update(rights_id="old-fake-rights",status="revoked")
    packet[1]["rights"].append(r);denied(packet,"rights_revocation_requires_reconciliation")

def test_stale_rights_version(packet):
    r=copy.deepcopy(packet[1]["rights"][0]);r.update(rights_version="v2",reviewed_at=REVIEWED)
    packet[1]["rights"].append(r);denied(packet,"rights_version_stale")

@pytest.mark.parametrize("update,reason",[
    ({"status":"revoked"},"signer_revocation_requires_reconciliation"),
    ({"status":"pending"},"consent_not_current_or_wrong_scope"),
    ({"commercial_permitted":False},"consent_not_current_or_wrong_scope"),
    ({"scope":"training_only"},"consent_not_current_or_wrong_scope"),
    ({"expires_at":RENDER},"consent_not_current_or_wrong_scope"),
])
def test_consent_current_even_for_mixed_cue(packet,update,reason):
    packet[2]["records"][1].update(update);denied(packet,reason)

def test_stale_consent_version(packet):
    l=packet[2];r=copy.deepcopy(l["records"][0]);r.update(consent_version="v2",granted_at=REVIEWED)
    l["records"].append(r);l["record_count"]+=1;denied(packet,"consent_version_stale")

def test_earlier_consent_revocation(packet):
    l=packet[2];r=copy.deepcopy(l["records"][0]);r.update(consent_version="v0",status="revoked")
    l["records"].append(r);l["record_count"]+=1;denied(packet,"signer_revocation_requires_reconciliation")

def test_duplicate_consent(packet):
    l=packet[2];l["records"].append(copy.deepcopy(l["records"][0]));l["record_count"]+=1
    denied(packet,"invalid_consent_ledger")

@pytest.mark.parametrize("field,value,reason",[
    ("status","revoked","delivery_review_revocation_requires_reconciliation"),
    ("expires_at","2022-01-01T00:00:00Z","delivery_review_not_current"),
    ("lesson_revision","v2","delivery_review_not_current"),
    ("manifest_sha256","0"*64,"delivery_review_digest_mismatch"),
])
def test_review_current_and_exact(packet,field,value,reason):
    packet[1]["delivery_reviews"][0][field]=value;denied(packet,reason)

def test_missing_performance_review(packet):
    packet[1]["delivery_reviews"][0]["checks"]["performance_reviewed"]=False
    denied(packet,"delivery_review_not_current")

def test_stale_delivery_review(packet):
    r=copy.deepcopy(packet[1]["delivery_reviews"][0])
    r.update(review_version="v2",reviewed_at="2022-01-01T00:00:00Z")
    packet[1]["delivery_reviews"].append(r);denied(packet,"delivery_review_stale")

def test_prior_permission_at_render_required(packet):
    packet[1]["rights"][0]["reviewed_at"]=REVIEWED
    denied(packet,"render_time_or_prior_permission_mismatch",read=True)

@pytest.mark.parametrize("path",["../fake.mp4","/fake.mp4","http://example.invalid/fake.mp4","dir/../fake.mp4","fake.txt"])
def test_path_traversal_denied(packet,path):
    packet[0]["artifacts"]["lesson_source"]["path"]=path;approve(packet)
    denied(packet,"invalid_artifact_metadata")

def test_artifact_symlink_denied(packet):
    root=packet[3];src=root/"fake-output.webm";src.unlink();src.symlink_to(root/"fake-lesson.mp4")
    denied(packet,"artifact_symlink",read=True)

def test_missing_artifact(packet):
    (packet[3]/"fake-renderer.zip").unlink()
    denied(packet,"artifact_missing_or_unreadable",read=True)

def test_artifact_size_bound(packet):
    packet[0]["artifacts"]["lesson_source"]["byte_size"]=MAX_ARTIFACT+1;approve(packet)
    denied(packet,"invalid_artifact_metadata")

def test_total_artifact_budget(packet):
    for role in ("lesson_source","renderer_build","export"):
        packet[0]["artifacts"][role]["byte_size"]=MAX_ARTIFACT
    approve(packet);denied(packet,"artifact_budget_or_alias")

def test_artifact_alias(packet):
    packet[0]["artifacts"]["export"]["path"]=packet[0]["artifacts"]["lesson_source"]["path"]
    packet[0]["settings"]["format"]="mp4"
    approve(packet);denied(packet,"artifact_budget_or_alias")

def test_duplicate_meta_and_unknown_fields_denied(packet):
    packet[0]["coverage"].append(copy.deepcopy(packet[0]["coverage"][0]));approve(packet)
    denied(packet,"duplicate_coverage")

def test_cli_valid_and_fails_duplicate_json(packet,capsys):
    root=packet[3];manifest=root/"manifest.json";evidence=root/"evidence.json";consent=root/"consent.json"
    for p,data in zip((manifest,evidence,consent),packet):p.write_text(json.dumps(data))
    args=["--manifest",str(manifest),"--evidence",str(evidence),"--consent-ledger",str(consent)]
    assert main(args)==0
    r=json.loads(capsys.readouterr().out);assert not r["publishable"] and not r["verified_signing"]
    manifest.write_text('{"schema_version":"delivery_manifest_v1","schema_version":"delivery_manifest_v1"}')
    assert main(args)==2
    r=json.loads(capsys.readouterr().out);assert r["errors"]=={"invalid_input_file":1}
    manifest.write_bytes(b"x"*(MAX_INPUT+1));assert main(args)==2
    r=json.loads(capsys.readouterr().out);assert r["errors"]=={"invalid_input_file":1}

def test_same_byte_artifacts_aliased_under_different_paths(packet):
    m,_,_,root=packet
    m["artifacts"]["export"]=put(root,"fake-output.webm",(root/"fake-lesson.mp4").read_bytes())
    approve(packet);denied(packet,"artifact_budget_or_alias")

def test_wrong_renderer_receipt_build_id(packet):
    m,_,_,root=packet;receipt=receipt_for(m);receipt["renderer_build_id"]="different-build"
    m["artifacts"]["renderer_receipt"]=put(root,"fake-receipt.json",receipt)
    approve(packet,receipt=False);denied(packet,"renderer_receipt_mismatch",read=True)

def test_receipt_capture_hash_mismatch(packet):
    m,_,_,root=packet;receipt=receipt_for(m);receipt["artifact_sha256"]["captures"]["fake-capture-1"]="0"*64
    m["artifacts"]["renderer_receipt"]=put(root,"fake-receipt.json",receipt)
    approve(packet,receipt=False);denied(packet,"renderer_receipt_mismatch",read=True)

def test_no_media_read_for_invalid_permissions(packet):
    m=packet[0];(packet[3]/m["artifacts"]["lesson_source"]["path"]).unlink()
    packet[1]["rights"][0]["commercial_permitted"]=False
    denied(packet,"rights_not_current_or_wrong_artifact") # fails before touching missing asset

def test_invalid_json_plan_even_with_new_hash_and_review(packet):
    m,_,_,root=packet
    m["artifacts"]["caption_plan"]=put(root,"fake-plan.json",b'{"fps":15,"fps":30}')
    approve(packet);denied(packet,"invalid_caption_plan",read=True)

def test_text_only_package_can_pass_metadata_without_claiming_signing(packet):
    m,e,l,root=packet
    plan=json.loads((root/"fake-plan.json").read_text())
    for i,c in enumerate(plan["cues"]):
        for t in c["gloss_tokens"]:
            if t["pose_source"]=="lexicon":
                t["pose_source"]="procedural_baseline"
                if i==0:t["pose_origin"]="neural_generated"
    m["artifacts"]["caption_plan"]=put(root,"fake-plan.json",plan)
    for row,c in zip(m["coverage"],plan["cues"]):
        row["state"]="unavailable";row["token_capture_ids"]=[None]*len(c["gloss_tokens"])
    m["captures"]=[];e["rights"]=e["rights"][:2];l["records"]=[];l["record_count"]=0
    approve(packet)
    r=run(packet)
    assert r["preflight_state"]=="metadata_preflight_passed",r
    assert r["coverage_counts"]=={"captured_candidate":0,"unavailable":2} and r["artifact_checks"]==6
    assert not r["publishable"] and not r["verified_signing"]

def test_missing_capture_binding_record_denied_before_io(packet):
    packet[0]["captures"].pop();approve(packet)
    denied(packet,"invalid_coverage")

def test_missing_consent_version_denied(packet):
    packet[0]["captures"][0]["consent_version"]="missing-version";approve(packet)
    denied(packet,"consent_not_current_or_wrong_scope")

def test_future_manifest_denied(packet):
    packet[0]["created_at"]="2999-01-01T00:00:00Z";approve(packet)
    denied(packet,"manifest_future")

def test_capture_hash_alias_denied(packet):
    c1,c2=packet[0]["captures"];c2["sha256"]=c1["sha256"]
    approve(packet);denied(packet,"artifact_budget_or_alias")


@pytest.mark.parametrize("attack",["remove_capture_frames","wrong_gloss","other_cue","wrong_type","wrong_time","duplicate_frame","zero_duration","gap","overlap"])
def test_rehashed_timeline_tamper(packet,attack):
    m,_,_,root=packet
    plan=json.loads((root/"fake-plan.json").read_text())
    cue=plan["cues"][0];frames=plan["frames"];frame=next(f for f in frames if f["cue_id"]==cue["id"])
    code="frame_timeline_mismatch"
    if attack=="remove_capture_frames":plan["frames"]=[f for f in frames if f["cue_id"]!=cue["id"]]
    elif attack=="wrong_gloss":frame["active_gloss"]="UNRELATED"
    elif attack=="other_cue":frame["cue_id"]=plan["cues"][1]["id"]
    elif attack=="wrong_type":frame["active_token_type"]="time"
    elif attack=="wrong_time":frames[1]["t"]=0.01
    elif attack=="duplicate_frame":frames.insert(1,copy.deepcopy(frames[0]))
    else:
        code="invalid_token_timeline"
        token=cue["gloss_tokens"][0]
        if attack=="zero_duration":token["end_sec"]=token["start_sec"]
        elif attack=="gap":token["start_sec"]=0.01
        elif attack=="overlap":
            extra=copy.deepcopy(token);extra["start_sec"]=0.5;cue["gloss_tokens"].append(extra)
            m["coverage"][0]["token_capture_ids"].append(m["captures"][0]["capture_id"])
    m["artifacts"]["caption_plan"]=put(root,"fake-plan.json",plan);approve(packet)
    denied(packet,code,read=True)

@pytest.mark.parametrize("value",[None,"real","production","synthetic"])
def test_synthetic_only_gate(packet,value):
    if value is None:packet[0].pop("data_kind")
    else:packet[0]["data_kind"]=value
    approve(packet);denied(packet,"invalid_manifest")


@pytest.mark.parametrize("first_window",["00:00:00,020 --> 00:00:00,030","00:00:00,000 --> 00:00:01,500"])
def test_unsampled_or_overlapping_capture_cue_is_unavailable(packet,first_window):
    m,e,_,root=packet
    captions=CAPTIONS.replace("00:00:00,000 --> 00:00:01,000",first_window)
    plan=build_plan(captions,fmt="srt",source_lang="eng_Latn",prefer_neural=False,fps=15)
    for cue in plan.cues:cue.gloss_tokens[0].pose_source="lexicon"
    m["artifacts"]["caption_input"]={**put(root,"fake-caption.srt",captions.encode()),"rights_id":"fake-caption-rights","rights_version":"v1"}
    next(r for r in e["rights"] if r["artifact_kind"]=="caption_input")["sha256"]=m["artifacts"]["caption_input"]["sha256"]
    m["artifacts"]["caption_plan"]=put(root,"fake-plan.json",plan.to_dict())
    m["coverage"][0].update(start_sec=plan.cues[0].start_sec,end_sec=plan.cues[0].end_sec)
    approve(packet);denied(packet,"coverage_claim_mismatch",read=True)
    m["coverage"][0]["state"]="unavailable";approve(packet)
    r=run(packet)
    assert r["preflight_state"]=="metadata_preflight_passed",r
    assert r["coverage_counts"]=={"captured_candidate":0,"unavailable":2}


def test_producer_and_exporter_frame_counts_differ_at_float_boundary(packet):
    m,e,_,root=packet
    captions=CAPTIONS.replace("00:00:03,000","00:00:16,600")
    plan=build_plan(captions,fmt="srt",source_lang="eng_Latn",prefer_neural=False,fps=15)
    assert plan.duration_sec*plan.fps>249 and len(plan.frames)==251
    for cue in plan.cues:cue.gloss_tokens[0].pose_source="lexicon"
    m["artifacts"]["caption_input"]={**put(root,"fake-caption.srt",captions.encode()),"rights_id":"fake-caption-rights","rights_version":"v1"}
    next(r for r in e["rights"] if r["artifact_kind"]=="caption_input")["sha256"]=m["artifacts"]["caption_input"]["sha256"]
    m["artifacts"]["caption_plan"]=put(root,"fake-plan.json",plan.to_dict())
    m["coverage"][1]["end_sec"]=16.6
    m["settings"]["frame_count"]=249;approve(packet)
    r=run(packet)
    assert r["preflight_state"]=="metadata_preflight_passed",r
    assert r["coverage_counts"]=={"captured_candidate":1,"unavailable":1}
    m["settings"]["frame_count"]=250;approve(packet)
    denied(packet,"export_plan_settings_mismatch",read=True)

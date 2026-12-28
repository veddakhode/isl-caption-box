import copy
import hashlib
import json
from pathlib import Path
import pytest
from isl_ml.evaluation_gate import audit_evaluation_manifest, main

def digest(b):return hashlib.sha256(b).hexdigest()
@pytest.fixture
def sample(tmp_path):
    rows=[]; records=[]
    for i,split in enumerate(("train","train","validation","test")):
        # All bytes are deliberately invented non-pose test stubs.
        sid="synthetic-signer-"+str(i if i!=1 else 0)
        pose=f"clip{i}.pose"; preview=f"clip{i}.preview.json"
        pb=f"synthetic pose {i}".encode();qb=f"synthetic preview {i}".encode()
        (tmp_path/pose).write_bytes(pb);(tmp_path/preview).write_bytes(qb)
        rows.append(dict(id=f"row{i}",gloss="HELLO",source_dataset="synthetic-test",source_url="https://example.invalid/source",attribution="Synthetic test only",
            license="CC BY 4.0",commercial_safe=True,source_clip_id=f"source{i}",source_video_path=f"video{i}.mp4",source_sha256=digest(f"fake source{i}".encode()),
            signer_id=sid,signer_group_id=sid,consent_version="v1",signer_consent_verified=True,official_split=split,
            recording_group_id=f"recording-{0 if i==1 else i}",reviewed_content_group_id=f"content{i}",review_evidence_id=f"fake-review{i}",
            pose_path=pose,pose_sha256=digest(pb),preview_path=preview,preview_sha256=digest(qb)))
        if i!=1:records.append(dict(signer_id=sid,consent_version="v1",scope="ml_training_and_evaluation",commercial_permitted=True,granted_at="2020-01-01T00:00:00Z",status="active"))
    return dict(entries=rows),dict(schema_version="1.0.0",record_count=len(records),records=records),tmp_path
def check(sample):
    m,l,root=sample
    return audit_evaluation_manifest(m,l,artifact_root=root)
def failed(sample,code):
    result=check(sample)
    assert not result["passed"]
    assert result["consistent_partition_row_indices"] is None
    assert code in {e["code"] for e in result["errors"]}
    return result
def test_pass(sample):
    result=check(sample)
    assert result["passed"] and result["artifact_checks"]==8
    assert result["consistent_partition_row_indices"]=={"train":[0,1],"validation":[2],"test":[3]}
    assert "synthetic-signer" not in json.dumps(result)
@pytest.mark.parametrize("field",["id","source_sha256","source_clip_id","source_video_path","pose_path","pose_sha256","preview_path","preview_sha256","reviewed_content_group_id"])
def test_exact_duplicates_cross_split(sample,field):
    m,_,_=sample;m["entries"][2][field]=m["entries"][0][field]
    assert failed(sample,"cross_split_"+field)["artifact_checks"]==0
@pytest.mark.parametrize("field",["id","source_sha256","source_clip_id","source_video_path","pose_path","pose_sha256","preview_path","preview_sha256","reviewed_content_group_id"])
def test_exact_duplicates_same_split(sample,field):
    m,_,_=sample;m["entries"][1][field]=m["entries"][0][field]
    failed(sample,"duplicate_"+field)
@pytest.mark.parametrize("field",["signer_id","signer_group_id","recording_group_id"])
def test_groups_cross_split(sample,field):
    m,_,_=sample;m["entries"][2][field]=m["entries"][0][field]
    failed(sample,"cross_split_"+field)
def test_cross_dataset_alias(sample):
    m,_,_=sample;m["entries"][2].update(source_dataset="synthetic-other",signer_group_id=m["entries"][0]["signer_group_id"])
    failed(sample,"cross_split_signer_group_id")
def test_conflicting_signer_group_same_split(sample):
    m,_,_=sample;m["entries"][1]["signer_group_id"]="synthetic-inconsistent"
    failed(sample,"conflicting_signer_group")
@pytest.mark.parametrize("field",["signer_id","consent_version","source_clip_id","source_sha256","source_video_path","official_split","pose_sha256","preview_sha256","review_evidence_id","recording_group_id","reviewed_content_group_id","signer_group_id"])
def test_missing_metadata_no_file_read(sample,field):
    m,_,_=sample;del m["entries"][0][field]
    r=failed(sample,"missing_or_invalid_"+field)
    assert r["artifact_checks"]==0
def test_placeholder(sample):
    m,_,_=sample;m["entries"][0]["signer_group_id"]="unknown"
    failed(sample,"missing_or_invalid_signer_group_id")
def test_manifest_consent_false(sample):
    m,_,_=sample;m["entries"][0]["signer_consent_verified"]=False
    failed(sample,"consent_not_attested")
@pytest.mark.parametrize("change,code",[
    ({"status":"revoked"},"consent_revoked"),({"status":"expired"},"consent_expired"),({"status":"pending"},"consent_pending"),
    ({"expires_at":"2021-01-01T00:00:00Z"},"consent_expired"),({"granted_at":"2999-01-01T00:00:00Z"},"consent_pending"),
    ({"commercial_permitted":False},"commercial_not_permitted"),({"scope":"recording only"},"consent_scope_not_reviewed_for_ml")])
def test_bad_consent(sample,change,code):
    _,l,_=sample;l["records"][0].update(change);failed(sample,code)
def test_wrong_version(sample):
    m,_,_=sample;m["entries"][0]["consent_version"]="not-reviewed";failed(sample,"missing_consent")
def test_ambiguous_ledger(sample):
    _,l,_=sample;l["records"].append(copy.deepcopy(l["records"][0]));l["record_count"]+=1;failed(sample,"invalid_consent_ledger")
def test_revoked_older_version(sample):
    _,l,_=sample;r=copy.deepcopy(l["records"][0]);r.update(consent_version="v0",status="revoked");l["records"].append(r);l["record_count"]+=1
    failed(sample,"signer_revocation_requires_reconciliation")
def test_heldout_gloss(sample):
    m,_,_=sample;m["entries"][2]["gloss"]="OTHER";failed(sample,"heldout_gloss_absent_from_train")
def test_empty_split(sample):
    m,_,_=sample;m["entries"].pop();failed(sample,"empty_test")
def test_license_wall(sample):
    m,_,_=sample;m["entries"][2]["license"]="CC BY-NC 4.0";failed(sample,"commercial_license_gate_failed")
@pytest.mark.parametrize("path",["../secret.pose","/secret.pose","a/../secret.pose","a//b.pose","a\\b.pose","a:b.pose"])
def test_escape(sample,path):
    m,_,_=sample;m["entries"][0]["pose_path"]=path;failed(sample,"invalid_pose_path")
def test_hash_changed(sample):
    _,_,root=sample;(root/"clip0.pose").write_bytes(b"changed")
    failed(sample,"artifact_hash_mismatch")
def test_missing_file(sample):
    _,_,root=sample;(root/"clip0.pose").unlink();failed(sample,"artifact_missing_or_outside")
def test_symlink(sample):
    _,_,root=sample;(root/"clip0.pose").unlink();(root/"clip0.pose").symlink_to(root/"clip1.pose");failed(sample,"artifact_symlink")
def test_cli(sample,tmp_path,capsys):
    m,l,_=sample;mp=tmp_path/"manifest.json";lp=tmp_path/"ledger.json";mp.write_text(json.dumps(m));lp.write_text(json.dumps(l))
    assert main(["--manifest",str(mp),"--consent-ledger",str(lp)])==0
    assert json.loads(capsys.readouterr().out)["passed"]
    mp.write_text('{"entries":[],"entries":[]}')
    assert main(["--manifest",str(mp),"--consent-ledger",str(lp)])==2
    assert not json.loads(capsys.readouterr().out)["passed"]

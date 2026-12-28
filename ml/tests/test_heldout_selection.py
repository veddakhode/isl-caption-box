from dataclasses import FrozenInstanceError, replace
import hashlib
import json
import pytest
from isl_ml.heldout_selection import (
    SPECIALS, FinalTestAuthorization, FrozenTrainVocabulary, HeldoutSelectionError,
    build_heldout_plan, open_train_selection, open_validation_selection, open_final_test_selection,
)
from test_evaluation_gate import sample

@pytest.fixture
def inputs(sample):
    m,l,root=sample
    # Two glosses in training, only HELLO in held-out sets.
    m["entries"][1]["gloss"]="THANK"
    mp=root/"manifest.json"; lp=root/"ledger.json"
    mp.write_text(json.dumps(m),encoding="utf-8");lp.write_text(json.dumps(l),encoding="utf-8")
    return mp,lp

def plan(inputs):return build_heldout_plan(*inputs)
def digest(x):return hashlib.sha256(x).hexdigest()
def auth(p):
    return FinalTestAuthorization(p.plan_sha256,digest(b"synthetic checkpoint"),digest(b"synthetic fixed config"),"synthetic-finalization")
def change(path,fn):
    d=json.loads(path.read_text());fn(d);path.write_text(json.dumps(d))

def test_plan_deterministic_and_frozen(inputs):
    p=plan(inputs);q=plan(inputs)
    assert p==q
    assert len(p.plan_sha256)==64
    assert p.manifest_sha256==digest(inputs[0].read_bytes())
    assert p.consent_ledger_sha256==digest(inputs[1].read_bytes())
    assert [(x.role,x.count)for x in p.partition_commitments]==[("train",2),("validation",1),("test",1)]
    assert p.vocabulary.tokens==SPECIALS+("HELLO","THANK")
    with pytest.raises(FrozenInstanceError):p.plan_sha256="bad"
    with pytest.raises(FrozenInstanceError):p.vocabulary.tokens=()

def test_train_only_snapshot(inputs):
    p=plan(inputs);s=open_train_selection(p,*inputs)
    assert s.role=="train" and s.purpose=="optimization" and s.row_indices==(0,1)
    assert s.partition_sha256==p.partition_commitments[0].sha256
    assert {r["official_split"] for r in s.as_manifest()["entries"]}=={"train"}
    assert b'row2' not in s.entries_json and b'row3' not in s.entries_json
    assert s.vocabulary.encode(("hello","THANK"))==(1,4,5,2)
    temp=s.as_manifest();temp["entries"][0]["gloss"]="ATTACK"
    assert s.as_manifest()["entries"][0]["gloss"]=="HELLO"
    with pytest.raises(FrozenInstanceError):s.entries_json=b"[]"
    with pytest.raises(HeldoutSelectionError):s.vocabulary.token_id("UNSEEN")

def test_validation_only(inputs):
    p=plan(inputs);s=open_validation_selection(p,*inputs,purpose="model_selection")
    assert s.role=="validation" and s.row_indices==(2,)
    assert s.vocabulary is p.vocabulary
    assert {r["official_split"] for r in s.as_manifest()["entries"]}=={"validation"}
    assert b'row0' not in s.entries_json and b'row3' not in s.entries_json
    assert s.vocabulary.tokens==SPECIALS+("HELLO","THANK")
    with pytest.raises(HeldoutSelectionError):open_validation_selection(p,*inputs,purpose="optimization")

def test_final_test_requires_explicit_binding(inputs):
    p=plan(inputs);a=auth(p);s=open_final_test_selection(p,*inputs,purpose="final_evaluation",authorization=a)
    assert s.role=="test" and s.row_indices==(3,) and s.final_checkpoint_sha256==a.final_checkpoint_sha256
    assert s.selection_config_sha256==a.selection_config_sha256 and s.finalization_id==a.finalization_id
    assert s.vocabulary==p.vocabulary and s.partition_sha256==p.partition_commitments[2].sha256
    assert {r["official_split"] for r in s.as_manifest()["entries"]}=={"test"}
    assert b'row0' not in s.entries_json and b'row2' not in s.entries_json
@pytest.mark.parametrize("patch",[{"plan_sha256":"0"*64},{"final_checkpoint_sha256":"unverified"},{"selection_config_sha256":None},{"finalization_id":""},{"finalization_id":"a/b"}])
def test_final_test_reject_bad_auth(inputs,patch):
    p=plan(inputs)
    with pytest.raises(HeldoutSelectionError):open_final_test_selection(p,*inputs,purpose="final_evaluation",authorization=replace(auth(p),**patch))
def test_wrong_test_role(inputs):
    p=plan(inputs)
    with pytest.raises(HeldoutSelectionError):open_final_test_selection(p,*inputs,purpose="model_selection",authorization=auth(p))
    with pytest.raises(HeldoutSelectionError):open_final_test_selection(p,*inputs,purpose="final_evaluation",authorization=None)

@pytest.mark.parametrize("part",[0,1])
def test_exact_snapshot_hash_even_whitespace(inputs,part):
    p=plan(inputs);path=inputs[part];path.write_bytes(path.read_bytes()+b"\n")
    with pytest.raises(HeldoutSelectionError,match="commitment changed"):open_train_selection(p,*inputs)

def test_reordered_rows_denied(inputs):
    p=plan(inputs);change(inputs[0],lambda d:d["entries"].reverse())
    with pytest.raises(HeldoutSelectionError,match="commitment changed"):open_train_selection(p,*inputs)

def test_revoked_after_plan(inputs):
    p=plan(inputs);change(inputs[1],lambda d:d["records"][0].update(status="revoked"))
    with pytest.raises(HeldoutSelectionError,match="preflight denied"):open_train_selection(p,*inputs)
def test_artifact_changed_after_plan(inputs):
    p=plan(inputs);(inputs[0].parent/"clip0.pose").write_bytes(b"modified fake artifact")
    with pytest.raises(HeldoutSelectionError,match="preflight denied"):open_train_selection(p,*inputs)
def test_heldout_artifact_changed_after_plan(inputs):
    p=plan(inputs);(inputs[0].parent/"clip3.pose").write_bytes(b"modified fake heldout artifact")
    with pytest.raises(HeldoutSelectionError,match="preflight denied"):open_train_selection(p,*inputs)
def test_forged_plan_rejected(inputs):
    p=plan(inputs);wrong=replace(p,vocabulary=FrozenTrainVocabulary(SPECIALS+("EXTRA","HELLO","THANK")))
    with pytest.raises(HeldoutSelectionError,match="commitment changed"):open_train_selection(wrong,*inputs)
def test_bad_gate_metadata(inputs):
    change(inputs[0],lambda d:d["entries"][2].pop("signer_id"))
    with pytest.raises(HeldoutSelectionError,match="preflight denied"):plan(inputs)
def test_unknown_heldout_gloss(inputs):
    change(inputs[0],lambda d:d["entries"][2].update(gloss="UNSEEN"))
    with pytest.raises(HeldoutSelectionError,match="preflight denied"):plan(inputs)
def test_reserved_training_gloss(inputs):
    change(inputs[0],lambda d:d["entries"][1].update(gloss="<PAD>"))
    with pytest.raises(HeldoutSelectionError,match="invalid train vocabulary"):plan(inputs)
def test_duplicate_json_denied(inputs):
    inputs[0].write_text('{"entries":[],"entries":[]}')
    with pytest.raises(HeldoutSelectionError,match="invalid held-out source"):plan(inputs)
@pytest.mark.parametrize("tokens",[[],SPECIALS,SPECIALS+("THANK","HELLO"),SPECIALS+("HELLO","HELLO"),SPECIALS+("<UNK>",),SPECIALS+("hello",)])
def test_vocab_rejects_invalid(tokens):
    with pytest.raises(HeldoutSelectionError):FrozenTrainVocabulary(tokens)
def test_validation_and_test_denied_after_consent_change(inputs):
    p=plan(inputs);change(inputs[1],lambda d:d["records"][-1].update(status="revoked"))
    with pytest.raises(HeldoutSelectionError):open_validation_selection(p,*inputs,purpose="model_selection")
    with pytest.raises(HeldoutSelectionError):open_final_test_selection(p,*inputs,purpose="final_evaluation",authorization=auth(p))

def test_legacy_loader_constructor_selected_metadata_only(inputs):
    """Constructor inspects file names only; never decode invented pose stubs."""
    from isl_ml.dataset import GlossVocab,LexiconManifestDataset
    p=plan(inputs)
    train=open_train_selection(p,*inputs)
    valid=open_validation_selection(p,*inputs,purpose="model_selection")
    test=open_final_test_selection(p,*inputs,purpose="final_evaluation",authorization=auth(p))
    vocab=GlossVocab(list(p.vocabulary.tokens))
    assert tuple(vocab.id_to_token)==p.vocabulary.tokens
    for selected in (train,valid,test):
        subset=inputs[0].parent/f"synthetic-{selected.role}-only.json"
        subset.write_text(json.dumps(selected.as_manifest()))
        ds=LexiconManifestDataset(subset,vocab=vocab)
        assert len(ds)==len(selected.row_indices)
        assert [item["id"] for item in ds.items]==[f"row{i}" for i in selected.row_indices]
        assert tuple(vocab.id_to_token)==p.vocabulary.tokens
        # Calling ds[i] would parse fake pose bytes; intentionally not called.

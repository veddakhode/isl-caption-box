"""Synthetic, dependency-light tests for actual trainer selection routing."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from isl_ml.heldout_selection import build_heldout_plan, HeldoutSelectionError
from isl_ml.heldout_training import prepare_heldout_dataset
from isl_ml import dataset as legacy, train_vqvae, gloss_to_pose
from test_evaluation_gate import sample


@pytest.fixture
def args(sample):
    m, ledger, root = sample
    m["entries"][0]["gloss"] = "ZETA"
    m["entries"][1]["gloss"] = "ALPHA"
    m["entries"][2]["gloss"] = "ALPHA"
    m["entries"][3]["gloss"] = "ZETA"
    mp, lp = root/"manifest.json", root/"ledger.json"
    mp.write_text(json.dumps(m)); lp.write_text(json.dumps(ledger))
    plan = build_heldout_plan(mp, lp)
    return SimpleNamespace(data=str(mp), data_source="auto", track="commercial",
                           max_frames=128, max_samples=None, allow_legacy_vqvae=False,
                           heldout_consent_ledger=str(lp), heldout_plan_sha256=plan.plan_sha256)


def test_train_only_actual_loader_path_and_vocab(args, monkeypatch):
    data = prepare_heldout_dataset(args)
    assert len(data) == 2
    assert [r["id"] for r in data.items] == ["row0","row1"]
    assert data.vocab.to_dict()["tokens"] == ["<PAD>","<BOS>","<EOS>","<UNK>","ALPHA","ZETA"]
    assert data.vocab.encode(["ZETA"]) == [1,5,2]
    with pytest.raises(HeldoutSelectionError):
        data.vocab.encode(["OTHER"])
    assert not hasattr(data.vocab,"add")
    seen = []
    def fake_decoder(path, **kwargs):
        seen.append(path.name)
        raise RuntimeError("synthetic decoder stop")
    monkeypatch.setattr(legacy,"load_pose_binary_parts",fake_decoder)
    for i in range(len(data)):
        with pytest.raises(RuntimeError, match="synthetic decoder stop"):
            data[i]
    assert seen == ["clip0.pose","clip1.pose"]
    with pytest.raises(IndexError):
        data[2]


def test_changed_train_bytes_rejected_before_decoder(args, monkeypatch):
    data = prepare_heldout_dataset(args)
    Path(data.items[0]["path"]).write_text("changed")
    monkeypatch.setattr(legacy,"load_pose_binary_parts",lambda *a,**k:pytest.fail("decoder called"))
    with pytest.raises(HeldoutSelectionError, match="artifact changed"):
        data[0]


@pytest.mark.parametrize("attr,value",[
    ("heldout_consent_ledger",None),("heldout_plan_sha256",None),
    ("heldout_plan_sha256","0"*64),("track","research_nc"),("data_source","glosl-isl"),
    ("max_samples",1),("allow_legacy_vqvae",True)])
def test_no_fallback(args,attr,value):
    setattr(args,attr,value)
    with pytest.raises(HeldoutSelectionError):
        prepare_heldout_dataset(args)


def test_changed_plan(args):
    p=Path(args.data)
    p.write_text(p.read_text()+"\n")
    with pytest.raises(HeldoutSelectionError,match="commitment changed"):
        prepare_heldout_dataset(args)


@pytest.mark.parametrize("trainer",[train_vqvae,gloss_to_pose])
def test_actual_cli_dry_run_selection(args,trainer,capsys,tmp_path):
    cli=["--track","commercial","--data",args.data,"--out",str(tmp_path/"noweights.pt"),
         "--heldout-consent-ledger",args.heldout_consent_ledger,
         "--heldout-plan-sha256",args.heldout_plan_sha256,"--dry-run"]
    assert trainer.main(cli)==0
    response=json.loads(capsys.readouterr().out)
    assert response["heldout_training"]["train_rows"]==2
    assert not (tmp_path/"noweights.pt").exists()
    cli[-2]="0"*64
    assert trainer.main(cli)==1


@pytest.mark.parametrize("trainer,fn",[(train_vqvae,"train_vqvae"),(gloss_to_pose,"train_gloss_to_pose")])
def test_real_entry_validates_before_runtime(args,trainer,fn,monkeypatch):
    monkeypatch.setattr(trainer,"_require_torch",lambda:pytest.fail("runtime reached"))
    args.heldout_plan_sha256="0"*64
    with pytest.raises(HeldoutSelectionError):
        getattr(trainer,fn)(args)


@pytest.mark.parametrize("trainer,fn",[(train_vqvae,"train_vqvae"),(gloss_to_pose,"train_gloss_to_pose")])
def test_new_output_required_before_torch(args,trainer,fn,tmp_path,monkeypatch):
    args.out = str(tmp_path/"existing.pt")
    Path(args.out).write_text("prior checkpoint")
    monkeypatch.setattr(trainer,"_require_torch",lambda:pytest.fail("runtime reached"))
    with pytest.raises(HeldoutSelectionError, match="new output"):
        getattr(trainer,fn)(args)
    assert Path(args.out).read_text()=="prior checkpoint"


def test_stage2_rejects_wrong_stage1_commitment_before_weights(args, tmp_path, monkeypatch):
    args.out = str(tmp_path/"new.pt")
    args.vqvae_checkpoint = str(tmp_path/"synthetic-old.pt")
    ckpt = Path(args.vqvae_checkpoint)
    ckpt.write_text("invented non-checkpoint bytes")
    ckpt.with_name(ckpt.name+".meta.json").write_text(json.dumps({
        "commercial_safe":True,"training_track":"commercial",
        "heldout_training":{"plan_sha256":"0"*64},
    }))
    monkeypatch.setattr(gloss_to_pose,"_require_torch",lambda:(SimpleNamespace(manual_seed=lambda seed:None,
        load=lambda *a,**k:pytest.fail("weights loaded")),None,None))
    with pytest.raises(ValueError,match="does not match reviewed training selection"):
        gloss_to_pose.train_gloss_to_pose(args)
    assert not Path(args.out).exists()


def test_actual_cpu_trainers_binary_roundtrip_when_runtime_available(args, tmp_path, monkeypatch):
    """Actual optimizer/pose decoding canary on invented data, CI with Torch."""
    torch = pytest.importorskip("torch")
    np = pytest.importorskip("numpy")
    pytest.importorskip("pose_format")
    from pose_format import Pose
    from pose_format.pose_header import PoseHeader, PoseHeaderComponent, PoseHeaderDimensions
    from pose_format.numpy.pose_body import NumPyPoseBody
    from isl_ml.vqvae import PartVQVAEConfig, VQVAEConfig
    from isl_ml.dataset import PART_DIMS, PART_ORDER, PART_LANDMARK_COUNTS

    torch.set_num_threads(1)
    order = ("body","face","left_hand","right_hand")
    names = ("POSE_LANDMARKS","FACE_LANDMARKS","LEFT_HAND_LANDMARKS","RIGHT_HAND_LANDMARKS")
    components = [PoseHeaderComponent(n,[str(i) for i in range(PART_LANDMARK_COUNTS[p])],[],[],"XYZC")
                  for p,n in zip(order,names)]
    header = PoseHeader(.2,PoseHeaderDimensions(100,100,100),components)
    path=Path(args.data)
    m=json.loads(path.read_text())
    from hashlib import sha256
    for i,row in enumerate(m["entries"]):
        xyz=np.zeros((3+i,1,543,3),np.float32)
        xyz[:,:,11]=[.25,.4,.1]; xyz[:,:,12]=[.75,.4,.1]
        xyz[:,0,0]=[.5,.2,.1]; xyz[:,0,33+468]=[.2,.3,.1]
        conf=(xyz!=0).any(axis=-1).astype(np.float32)
        binary=path.parent/row["pose_path"]
        with binary.open("wb") as f: Pose(header,NumPyPoseBody(25.,xyz,conf)).write(f)
        row["pose_sha256"]=sha256(binary.read_bytes()).hexdigest()
    path.write_text(json.dumps(m))
    plan=build_heldout_plan(path,args.heldout_consent_ledger)
    cfg=tmp_path/"vq.json"
    cfg.write_text(json.dumps(VQVAEConfig(parts={
        p:PartVQVAEConfig(input_dim=PART_DIMS[p],hidden_dim=16,code_dim=8,codebook_size=8,
                         num_res_blocks=1,dropout=0) for p in PART_ORDER}).to_dict()))
    vq,g2p=tmp_path/"vq.pt",tmp_path/"g2p.pt"
    common=["--track","commercial","--data",str(path),"--epochs","1","--batch-size","2",
            "--max-frames","16","--device","cpu","--precision","fp32",
            "--heldout-consent-ledger",args.heldout_consent_ledger,"--heldout-plan-sha256",plan.plan_sha256]
    seen=[]
    original=legacy.load_pose_binary_parts
    def watch(p,**kw):
        seen.append(p.name)
        return original(p,**kw)
    monkeypatch.setattr(legacy,"load_pose_binary_parts",watch)
    assert train_vqvae.main(common+["--config",str(cfg),"--out",str(vq)])==0
    assert gloss_to_pose.main(common+["--vqvae-checkpoint",str(vq),"--out",str(g2p),
           "--d-model","16","--nhead","2","--num-encoder-layers","1","--num-decoder-layers","1",
           "--dim-feedforward","32","--min-vocab-size","16"])==0
    assert sorted(seen)==["clip0.pose","clip0.pose","clip1.pose","clip1.pose"]
    for checkpoint in (vq,g2p):
        payload=torch.load(checkpoint,weights_only=True)
        meta=json.loads(checkpoint.with_name(checkpoint.name+".meta.json").read_text())
        assert payload["heldout_training"]==meta["heldout_training"]
        assert payload["heldout_training"]["plan_sha256"]==plan.plan_sha256
        assert meta["checkpoint_sha256"]==sha256(checkpoint.read_bytes()).hexdigest()
        assert all(torch.isfinite(x).all() for x in payload["state_dict"].values())

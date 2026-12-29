"""Synthetic evaluation preflight and actual CPU reconstruction canary."""
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from isl_ml import heldout_evaluation as ev, dataset as legacy
from isl_ml.heldout_training import prepare_heldout_dataset
from isl_ml.heldout_selection import build_heldout_plan, HeldoutSelectionError
from isl_ml.vqvae import VQVAEConfig, PartVQVAEConfig
from isl_ml.dataset import PART_ORDER, PART_DIMS, PART_LANDMARK_COUNTS
from test_heldout_training import args, sample


def write(path, value):
    path.write_text(json.dumps(value, indent=2))
    return sha256(path.read_bytes()).hexdigest()


def tiny_vq():
    return VQVAEConfig(parts={p: PartVQVAEConfig(input_dim=PART_DIMS[p],hidden_dim=16,
                      code_dim=8,codebook_size=8,num_res_blocks=1,dropout=0) for p in PART_ORDER})


def selected_args(args, checkpoint, config_path, role="validation", final_path=None):
    config={
        "schema_version":ev.CONFIG_VERSION, "metric_contract":ev.METRIC_VERSION,
        "plan_sha256":args.heldout_plan_sha256,
        "checkpoint_sha256":sha256(checkpoint.read_bytes()).hexdigest(),
        "sidecar_sha256":sha256(checkpoint.with_name(checkpoint.name+".meta.json").read_bytes()).hexdigest(),
        "role":role, "max_frames":16,
    }
    digest=write(config_path,config)
    if final_path:
        write(final_path,{
            "plan_sha256":config["plan_sha256"],
            "final_checkpoint_sha256":config["checkpoint_sha256"],
            "selection_config_sha256":digest,"finalization_id":"synthetic-review-1",
        })
    return SimpleNamespace(manifest=args.data,consent_ledger=args.heldout_consent_ledger,
                           config=str(config_path),expected_config_sha256=digest,
                           checkpoint=str(checkpoint),final_authorization=str(final_path) if final_path else None)


@pytest.fixture
def prepared(args,tmp_path):
    data=prepare_heldout_dataset(args)
    checkpoint=tmp_path/"synthetic-stub.pt"
    checkpoint.write_bytes(b"invented non-model bytes; dry run only")
    write(checkpoint.with_name(checkpoint.name+".meta.json"),{
        "model_type":"DisentangledPoseVQVAE", "training_track":"commercial", "commercial_safe":True,
        "temporal_contract":"true_frames_masked_v1","landmark_contract":"observed_points_v1",
        "heldout_training":data.boundary, "checkpoint_sha256":sha256(checkpoint.read_bytes()).hexdigest(),
        "model_config":tiny_vq().to_dict(),
    })
    return args,checkpoint,tmp_path


@pytest.mark.parametrize("role,filename",[("validation","clip2.pose"),("test","clip3.pose")])
def test_selected_decoder_role_and_frozen_vocab(prepared,role,filename,monkeypatch):
    args,ckpt,root=prepared
    options=selected_args(args,ckpt,root/"config.json",role,root/"auth.json" if role=="test" else None)
    dataset,receipt,_,_=ev.prepare_evaluation(options)
    assert receipt["role"]==role and receipt["scored"] is False and len(dataset)==1
    assert dataset.vocab.to_dict()["tokens"]==["<PAD>","<BOS>","<EOS>","<UNK>","ALPHA","ZETA"]
    seen=[]
    def decoder(path,**kw):
        seen.append(path.name)
        raise RuntimeError("synthetic decoder stop")
    monkeypatch.setattr(legacy,"load_pose_binary_parts",decoder)
    with pytest.raises(RuntimeError,match="synthetic decoder stop"):
        dataset[0]
    assert seen==[filename]


@pytest.mark.parametrize("target",["config","checkpoint","sidecar","manifest","ledger"])
def test_commitment_changes_fail_closed(prepared,target):
    args,ckpt,root=prepared
    options=selected_args(args,ckpt,root/"config.json")
    paths={"config":options.config,"checkpoint":options.checkpoint,
           "sidecar":str(ckpt)+".meta.json","manifest":options.manifest,"ledger":options.consent_ledger}
    path=Path(paths[target])
    path.write_bytes(path.read_bytes()+b"\n")
    with pytest.raises(HeldoutSelectionError,match="commitment changed"):
        ev.prepare_evaluation(options)


def test_test_requires_matching_final_authorization(prepared):
    args,ckpt,root=prepared
    options=selected_args(args,ckpt,root/"config.json","test")
    with pytest.raises(HeldoutSelectionError,match="authorization required"):
        ev.prepare_evaluation(options)
    options=selected_args(args,ckpt,root/"config.json","test",root/"auth.json")
    auth=json.loads(Path(options.final_authorization).read_text())
    auth["selection_config_sha256"]="0"*64
    write(Path(options.final_authorization),auth)
    with pytest.raises(HeldoutSelectionError,match="does not match"):
        ev.prepare_evaluation(options)


def test_validation_rejects_final_auth_and_train_role(prepared):
    args,ckpt,root=prepared
    options=selected_args(args,ckpt,root/"config.json","validation",root/"auth.json")
    with pytest.raises(HeldoutSelectionError,match="only valid for test"):
        ev.prepare_evaluation(options)
    options=selected_args(args,ckpt,root/"config.json","train")
    with pytest.raises(HeldoutSelectionError,match="invalid frozen"):
        ev.prepare_evaluation(options)


def test_checkpoint_provenance_mismatch_and_artifact_mutation(prepared,monkeypatch):
    args,ckpt,root=prepared
    options=selected_args(args,ckpt,root/"config.json")
    dataset,*_=ev.prepare_evaluation(options)
    Path(dataset.items[0]["path"]).write_text("changed")
    monkeypatch.setattr(legacy,"load_pose_binary_parts",lambda *a,**k:pytest.fail("decoder called"))
    with pytest.raises(HeldoutSelectionError,match="artifact changed"):
        dataset[0]
    # restore test stub before independent provenance check
    Path(dataset.items[0]["path"]).write_text("synthetic pose 2")
    mp=ckpt.with_name(ckpt.name+".meta.json")
    meta=json.loads(mp.read_text())
    meta["heldout_training"]["mode"]="legacy"
    write(mp,meta)
    options=selected_args(args,ckpt,root/"config.json")
    with pytest.raises(HeldoutSelectionError,match="incompatible Stage-1"):
        ev.prepare_evaluation(options)


def test_cli_dry_run_does_not_score(prepared,capsys):
    args,ckpt,root=prepared
    opts=selected_args(args,ckpt,root/"config.json")
    cli=["--manifest",opts.manifest,"--consent-ledger",opts.consent_ledger,
         "--checkpoint",opts.checkpoint,"--config",opts.config,
         "--expected-config-sha256",opts.expected_config_sha256,"--dry-run"]
    assert ev.main(cli)==0
    output=json.loads(capsys.readouterr().out)
    assert output["scored"] is False and "overall" not in output


def test_actual_stage1_cpu_metrics_on_selected_synthetic_rows(args,tmp_path,monkeypatch):
    torch=pytest.importorskip("torch")
    np=pytest.importorskip("numpy")
    pytest.importorskip("pose_format")
    from pose_format import Pose
    from pose_format.pose_header import PoseHeader,PoseHeaderComponent,PoseHeaderDimensions
    from pose_format.numpy.pose_body import NumPyPoseBody
    from isl_ml.train_vqvae import main as train_stage1

    torch.set_num_threads(1)
    order=("body","face","left_hand","right_hand")
    names=("POSE_LANDMARKS","FACE_LANDMARKS","LEFT_HAND_LANDMARKS","RIGHT_HAND_LANDMARKS")
    components=[PoseHeaderComponent(n,[str(i) for i in range(PART_LANDMARK_COUNTS[p])],[],[],"XYZC")
                for p,n in zip(order,names)]
    header=PoseHeader(.2,PoseHeaderDimensions(100,100,100),components)
    mp=Path(args.data)
    m=json.loads(mp.read_text())
    for i,row in enumerate(m["entries"]):
        xyz=np.zeros((3+i,1,543,3),np.float32)
        xyz[:,:,11]=[.25,.4,.1];xyz[:,:,12]=[.75,.4,.1]
        xyz[:,0,0]=[.5,.2,.1];xyz[:,0,33+468]=[.2,.3,.1]
        conf=(xyz!=0).any(axis=-1).astype(np.float32)
        binary=mp.parent/row["pose_path"]
        with binary.open("wb") as f:Pose(header,NumPyPoseBody(25.,xyz,conf)).write(f)
        row["pose_sha256"]=sha256(binary.read_bytes()).hexdigest()
    mp.write_text(json.dumps(m))
    args.heldout_plan_sha256=build_heldout_plan(mp,args.heldout_consent_ledger).plan_sha256
    cfg=tmp_path/"vq.json"
    write(cfg,tiny_vq().to_dict())
    ckpt=tmp_path/"trained-synthetic.pt"
    common=["--track","commercial","--data",str(mp),"--epochs","1","--batch-size","2",
            "--max-frames","16","--device","cpu","--precision","fp32",
            "--heldout-consent-ledger",args.heldout_consent_ledger,
            "--heldout-plan-sha256",args.heldout_plan_sha256]
    assert train_stage1(common+["--config",str(cfg),"--out",str(ckpt)])==0
    before=ckpt.read_bytes()
    monkeypatch.setattr(torch.optim,"AdamW",lambda *a,**k:pytest.fail("optimizer constructed during evaluation"))
    seen=[]
    original=legacy.load_pose_binary_parts
    def watch(p,**kw):
        seen.append(p.name)
        return original(p,**kw)
    monkeypatch.setattr(legacy,"load_pose_binary_parts",watch)
    for role,filename,nframes in (("validation","clip2.pose",5),("test","clip3.pose",6)):
        opts=selected_args(args,ckpt,tmp_path/"eval.json",role,tmp_path/"auth.json" if role=="test" else None)
        result=ev.evaluate_stage1(opts)
        assert result["scored"] and result["scored_rows"]==1
        assert result["overall"]["observed_coordinates"]==nframes*12
        assert result["per_part"]["face"]=={"observed_coordinates":0,"mae":None,"rmse":None}
        assert np.isfinite(result["overall"]["mae"]) and np.isfinite(result["overall"]["rmse"])
        assert seen[-1]==filename
    assert seen==["clip2.pose","clip3.pose"] and ckpt.read_bytes()==before

    # A newly frozen digest is not enough if actual checkpoint payload config
    # disagrees with the independently checked sidecar.
    bad=tmp_path/"bad-config-synthetic.pt"
    payload=torch.load(ckpt,weights_only=True)
    payload["config"]["velocity_loss_weight"]=.99
    torch.save(payload,bad)
    meta=json.loads(ckpt.with_name(ckpt.name+".meta.json").read_text())
    meta["checkpoint_sha256"]=sha256(bad.read_bytes()).hexdigest()
    write(bad.with_name(bad.name+".meta.json"),meta)
    wrong=selected_args(args,bad,tmp_path/"wrong-eval.json")
    with pytest.raises(HeldoutSelectionError,match="payload provenance mismatch"):
        ev.evaluate_stage1(wrong)
    assert seen==["clip2.pose","clip3.pose"]

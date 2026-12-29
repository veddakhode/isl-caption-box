"""Synthetic exact-tokenizer binding and Stage-2 evaluation canaries."""
import json
from hashlib import sha256
from pathlib import Path
from types import SimpleNamespace

import pytest

from isl_ml import heldout_stage2_evaluation as ev, dataset as legacy
from isl_ml.heldout_training import prepare_heldout_dataset
from isl_ml.heldout_selection import build_heldout_plan, HeldoutSelectionError
from isl_ml.gloss_to_pose import GlossToPoseConfig
from isl_ml.dataset import PART_ORDER, PART_LANDMARK_COUNTS
from test_heldout_evaluation import write, tiny_vq
from test_heldout_training import args, sample


def dig(path):
    return sha256(path.read_bytes()).hexdigest()


def options(args, checkpoint, tokenizer, config_path, role="validation", auth_path=None):
    config={
        "schema_version":ev.CONFIG_VERSION,"metric_contract":ev.METRIC_VERSION,
        "plan_sha256":args.heldout_plan_sha256,"role":role,"max_frames":16,
        "checkpoint_sha256":dig(checkpoint),"sidecar_sha256":dig(Path(str(checkpoint)+".meta.json")),
        "tokenizer_checkpoint_sha256":dig(tokenizer),"tokenizer_sidecar_sha256":dig(Path(str(tokenizer)+".meta.json")),
    }
    digest=write(config_path,config)
    if auth_path:
        write(auth_path, {"plan_sha256":config["plan_sha256"],
                          "final_checkpoint_sha256":config["checkpoint_sha256"],
                          "selection_config_sha256":digest,"finalization_id":"synthetic-review"})
    return SimpleNamespace(manifest=args.data,consent_ledger=args.heldout_consent_ledger,
                           config=str(config_path),expected_config_sha256=digest,
                           checkpoint=str(checkpoint),tokenizer_checkpoint=str(tokenizer),
                           final_authorization=str(auth_path) if auth_path else None)


@pytest.fixture
def prepared(args,tmp_path):
    data=prepare_heldout_dataset(args)
    tokenizer=tmp_path/"tokenizer-stub.pt"
    checkpoint=tmp_path/"stage2-stub.pt"
    tokenizer.write_bytes(b"invented tokenizer stub")
    checkpoint.write_bytes(b"invented transformer stub")
    common={"training_track":"commercial","commercial_safe":True,
            "temporal_contract":"true_frames_masked_v1","landmark_contract":"observed_points_v1",
            "heldout_training":data.boundary}
    vq_cfg=tiny_vq()
    model_cfg=GlossToPoseConfig(gloss_vocab_size=16,codebook_sizes=vq_cfg.codebook_sizes(),
                              d_model=16,nhead=2,num_encoder_layers=1,num_decoder_layers=1,
                              dim_feedforward=32,max_pose_tokens=8)
    tok_meta=Path(str(tokenizer)+".meta.json")
    write(tok_meta,{**common,"model_type":"DisentangledPoseVQVAE",
                    "checkpoint_sha256":dig(tokenizer),"model_config":vq_cfg.to_dict()})
    write(Path(str(checkpoint)+".meta.json"),{
        **common,"model_type":"GlossToPoseTransformer","checkpoint_sha256":dig(checkpoint),
        "model_config":model_cfg.to_dict(),
        "vqvae_temporal_contract":"true_frames_masked_v1","vqvae_landmark_contract":"observed_points_v1",
        "tokenizer_binding":{"checkpoint_sha256":dig(tokenizer),"sidecar_sha256":dig(tok_meta)}
    })
    return args,checkpoint,tokenizer,tmp_path


@pytest.mark.parametrize("role,filename",[("validation","clip2.pose"),("test","clip3.pose")])
def test_role_preflight_decoder_paths(prepared,role,filename,monkeypatch):
    args,model,tok,root=prepared
    opts=options(args,model,tok,root/"eval.json",role,root/"auth.json" if role=="test" else None)
    data,receipt,boundary,_,_=ev.prepare_stage2_evaluation(opts)
    assert not receipt["scored"] and receipt["role"]==role
    assert data.vocab.to_dict()==boundary["vocabulary"]
    seen=[]
    def decoder(path,**kw):
        seen.append(path.name)
        raise RuntimeError("synthetic decoder stop")
    monkeypatch.setattr(legacy,"load_pose_binary_parts",decoder)
    with pytest.raises(RuntimeError,match="synthetic decoder stop"):
        data[0]
    assert seen==[filename]


@pytest.mark.parametrize("target",["config","checkpoint","sidecar","tokenizer","tokenizer_sidecar"])
def test_all_frozen_commitments_deny_changes(prepared,target):
    args,model,tok,root=prepared
    opts=options(args,model,tok,root/"eval.json")
    p={"config":Path(opts.config),"checkpoint":model,"sidecar":Path(str(model)+".meta.json"),
       "tokenizer":tok,"tokenizer_sidecar":Path(str(tok)+".meta.json")}[target]
    p.write_bytes(p.read_bytes()+b"\n")
    with pytest.raises(HeldoutSelectionError,match="commitment changed"):
        ev.prepare_stage2_evaluation(opts)


def test_reject_missing_or_wrong_tokenizer_binding_even_if_refrozen(prepared):
    args,model,tok,root=prepared
    sm=Path(str(model)+".meta.json")
    meta=json.loads(sm.read_text())
    meta.pop("tokenizer_binding")
    write(sm,meta)
    with pytest.raises(HeldoutSelectionError,match="lacks exact tokenizer binding"):
        ev.prepare_stage2_evaluation(options(args,model,tok,root/"eval.json"))
    meta["tokenizer_binding"]={"checkpoint_sha256":"0"*64,"sidecar_sha256":dig(Path(str(tok)+".meta.json"))}
    write(sm,meta)
    with pytest.raises(HeldoutSelectionError,match="lacks exact tokenizer binding"):
        ev.prepare_stage2_evaluation(options(args,model,tok,root/"eval.json"))


def test_final_authorization_binds_tokenizer_config_and_role(prepared):
    args,model,tok,root=prepared
    opts=options(args,model,tok,root/"eval.json","test")
    with pytest.raises(HeldoutSelectionError,match="authorization required"):
        ev.prepare_stage2_evaluation(opts)
    opts=options(args,model,tok,root/"eval.json","test",root/"auth.json")
    # Refreeze otherwise valid changed max_frames, but retain old final authorization.
    cfg=json.loads(Path(opts.config).read_text()); cfg["max_frames"]=15
    opts.expected_config_sha256=write(Path(opts.config),cfg)
    with pytest.raises(HeldoutSelectionError,match="does not match frozen evaluation"):
        ev.prepare_stage2_evaluation(opts)
    opts=options(args,model,tok,root/"eval.json","validation",root/"auth.json")
    with pytest.raises(HeldoutSelectionError,match="only valid for test"):
        ev.prepare_stage2_evaluation(opts)


def test_cli_dry_run_no_scores(prepared,capsys):
    args,model,tok,root=prepared
    opts=options(args,model,tok,root/"eval.json")
    cli=["--manifest",opts.manifest,"--consent-ledger",opts.consent_ledger,
         "--checkpoint",opts.checkpoint,"--tokenizer-checkpoint",opts.tokenizer_checkpoint,
         "--config",opts.config,"--expected-config-sha256",opts.expected_config_sha256,"--dry-run"]
    assert ev.main(cli)==0
    result=json.loads(capsys.readouterr().out)
    assert not result["scored"] and result["tokenizer_checkpoint_sha256"]==dig(tok)
    assert "overall" not in result


def test_actual_stage2_cpu_token_metrics_and_exact_training_binding(args,tmp_path,monkeypatch):
    torch=pytest.importorskip("torch")
    np=pytest.importorskip("numpy")
    pytest.importorskip("pose_format")
    from pose_format import Pose
    from pose_format.pose_header import PoseHeader,PoseHeaderComponent,PoseHeaderDimensions
    from pose_format.numpy.pose_body import NumPyPoseBody
    from isl_ml.train_vqvae import main as train_stage1
    from isl_ml.gloss_to_pose import main as train_stage2
    torch.set_num_threads(1)
    names=("POSE_LANDMARKS","FACE_LANDMARKS","LEFT_HAND_LANDMARKS","RIGHT_HAND_LANDMARKS")
    order=("body","face","left_hand","right_hand")
    components=[PoseHeaderComponent(n,[str(i) for i in range(PART_LANDMARK_COUNTS[p])],[],[],"XYZC")
                for p,n in zip(order,names)]
    header=PoseHeader(.2,PoseHeaderDimensions(100,100,100),components)
    mp=Path(args.data);m=json.loads(mp.read_text())
    for i,row in enumerate(m["entries"]):
        xyz=np.zeros((3+i,1,543,3),np.float32)
        xyz[:,:,11]=[.25,.4,.1];xyz[:,:,12]=[.75,.4,.1]
        xyz[:,0,0]=[.5,.2,.1];xyz[:,0,33+468]=[.2,.3,.1]
        conf=(xyz!=0).any(axis=-1).astype(np.float32)
        binary=mp.parent/row["pose_path"]
        with binary.open("wb") as f: Pose(header,NumPyPoseBody(25.,xyz,conf)).write(f)
        row["pose_sha256"]=dig(binary)
    mp.write_text(json.dumps(m))
    args.heldout_plan_sha256=build_heldout_plan(mp,args.heldout_consent_ledger).plan_sha256
    cfg=tmp_path/"vq.json";write(cfg,tiny_vq().to_dict())
    tok,model=tmp_path/"tokenizer.pt",tmp_path/"transformer.pt"
    common=["--track","commercial","--data",str(mp),"--epochs","1","--batch-size","2",
            "--max-frames","16","--device","cpu","--precision","fp32",
            "--heldout-consent-ledger",args.heldout_consent_ledger,
            "--heldout-plan-sha256",args.heldout_plan_sha256]
    assert train_stage1(common+["--config",str(cfg),"--out",str(tok)])==0
    assert train_stage2(common+["--vqvae-checkpoint",str(tok),"--out",str(model),
           "--d-model","16","--nhead","2","--num-encoder-layers","1","--num-decoder-layers","1",
           "--dim-feedforward","32","--min-vocab-size","16"])==0
    binding={"checkpoint_sha256":dig(tok),"sidecar_sha256":dig(Path(str(tok)+".meta.json"))}
    payload=torch.load(model,weights_only=True)
    assert payload["tokenizer_binding"]==binding
    assert json.loads(Path(str(model)+".meta.json").read_text())["tokenizer_binding"]==binding
    before=(dig(tok),dig(model))
    seen=[]
    original=legacy.load_pose_binary_parts
    def watch(p,**kw):
        seen.append(p.name);return original(p,**kw)
    monkeypatch.setattr(legacy,"load_pose_binary_parts",watch)
    monkeypatch.setattr(torch.optim,"AdamW",lambda *a,**k:pytest.fail("optimizer constructed during evaluation"))
    for role,filename in (("validation","clip2.pose"),("test","clip3.pose")):
        opts=options(args,model,tok,tmp_path/"eval.json",role,tmp_path/"auth.json" if role=="test" else None)
        result=ev.evaluate_stage2(opts)
        assert result["scored"] and result["scored_rows"]==1
        assert result["overall"]["observed_code_targets"]==4 # body+left hand, 2 slots each
        assert result["per_part"]["face"]=={"observed_code_targets":0,"correct_code_targets":0,
                                          "cross_entropy_nats":None,"top1_accuracy":None}
        assert np.isfinite(result["overall"]["cross_entropy_nats"])
        assert 0 <= result["overall"]["top1_accuracy"] <= 1
        assert np.isfinite(result["latent_slot_duration_mae"]) and seen[-1]==filename
    assert seen==["clip2.pose","clip3.pose"] and before==(dig(tok),dig(model))
    # Same architecture and reviewed plan, but different actual tokenizer bytes:
    # even with refrozen eval config and matching substituted sidecar, Stage-2 binding denies.
    other=tmp_path/"other-tokenizer.pt"
    other_payload=torch.load(tok,weights_only=True)
    other_payload["extra_fixture"]="different checkpoint bytes"
    torch.save(other_payload,other)
    other_meta=json.loads(Path(str(tok)+".meta.json").read_text())
    other_meta["checkpoint_sha256"]=dig(other)
    write(Path(str(other)+".meta.json"),other_meta)
    opts=options(args,model,other,tmp_path/"other.json")
    with pytest.raises(HeldoutSelectionError,match="lacks exact tokenizer binding"):
        ev.evaluate_stage2(opts)
    # Refrozen Stage-2 payload with a wrong tokenizer receipt fails even when sidecar matches.
    bad=tmp_path/"bad-stage2.pt"
    payload["tokenizer_binding"]={"checkpoint_sha256":"0"*64,"sidecar_sha256":"0"*64}
    torch.save(payload,bad)
    bad_meta=json.loads(Path(str(model)+".meta.json").read_text())
    bad_meta["checkpoint_sha256"]=dig(bad)
    write(Path(str(bad)+".meta.json"),bad_meta)
    with pytest.raises(HeldoutSelectionError,match="payload tokenizer or vocabulary mismatch"):
        ev.evaluate_stage2(options(args,bad,tok,tmp_path/"bad.json"))
    assert seen==["clip2.pose","clip3.pose"]

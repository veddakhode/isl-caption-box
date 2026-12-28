"""Synthetic CPU regressions; no real training data or accuracy claims."""
import io
import json
import tarfile
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from torch import nn
from isl_ml.dataset import LexiconManifestDataset, GloslISLTarShardDataset, PART_DIMS, PART_ORDER, collate_holistic_batch
from isl_ml.vqvae import PartVQVAEConfig, VQVAEConfig, build_disentangled_vqvae
from isl_ml.gloss_to_pose import GlossToPoseConfig, build_gloss_to_pose_model, main as train_stage2
from isl_ml.train_vqvae import main as train_stage1


def setup_module():
    torch.set_num_threads(1)
    torch.manual_seed(10)


def manifest(tmp_path, lengths):
    entries = []
    for i, length in enumerate(lengths):
        name = f"clip{i}.preview.json"
        frames = [{"frame": t * 2, "t": round(t * 2 / 25, 3),
                   "upper_body_landmarks": {"left_shoulder": [.25,.4,.1], "right_shoulder": [.75,.4,.1], "nose": [.5,.2,.1]},
                   "left_hand_landmarks": [[.2,.3,.1]] * 21 if t % 2 else None} for t in range(length)]
        (tmp_path / name).write_text(json.dumps({"fps":25,"sampled_frames":frames}))
        entries.append({"id":f"synthetic:{i}","gloss":f"TEST{i}","source_dataset":"synthetic","license":"CC0-1.0","commercial_safe":True,"preview_path":name})
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps({"datasets":{"synthetic":{"license":"CC0-1.0","commercial_safe":True}},"entries":entries}))
    return path


def test_real_lengths_and_sparse_timestamps(tmp_path):
    ds = LexiconManifestDataset(manifest(tmp_path,[48,1,300]),max_frames=256)
    samples = [ds[i] for i in range(3)]
    assert [s.num_frames for s in samples] == [48,1,256]
    assert samples[-1].metadata["source_sample_count"] == 300
    b = collate_holistic_batch(samples)
    assert b["lengths"].tolist() == [48,1,256]
    assert b["frame_mask"].sum(dim=1).tolist() == [48,1,256]
    assert b["timestamps_sec"][0,47].item() == pytest.approx(3.76)
    assert torch.isnan(b["timestamps_sec"][0,48:]).all()
    assert not b["part_masks"]["face"].any()
    assert b["part_masks"]["left_hand"][0].sum() == 24
    assert ((b["lengths"]+3)//4).tolist() == [12,1,64]


def test_empty_and_untracked_rejected(tmp_path):
    with pytest.raises(ValueError,match="no sampled_frames"):
        LexiconManifestDataset(manifest(tmp_path,[0]))[0]
    path = manifest(tmp_path,[1])
    (tmp_path/"clip0.preview.json").write_text(json.dumps({"fps":25,"sampled_frames":[{"frame":0}]}))
    with pytest.raises(ValueError,match="no tracked landmarks"):
        LexiconManifestDataset(path)[0]


def test_research_tar_true_lengths(tmp_path):
    with tarfile.open(tmp_path/"fixture.tar","w") as ar:
        for i,n in enumerate([5,320]):
            arr=np.ones((n,543,3),dtype=np.float32); arr[:,11,0]=.25; arr[:,12,0]=.75
            buf=io.BytesIO(); np.save(buf,arr); raw=buf.getvalue()
            member=tarfile.TarInfo(f"clip{i}.npy"); member.size=len(raw); ar.addfile(member,io.BytesIO(raw))
            raw=json.dumps({"gloss":"SYNTHETIC","fps":20}).encode(); member=tarfile.TarInfo(f"clip{i}.json"); member.size=len(raw); ar.addfile(member,io.BytesIO(raw))
    ds=GloslISLTarShardDataset(tmp_path,track="research_nc",max_frames=256)
    b=collate_holistic_batch([ds[0],ds[1]])
    assert b["lengths"].tolist()==[5,256]
    assert b["timestamps_sec"][0,4].item()==pytest.approx(.2)
    assert not b["part_masks"]["body"][0,5:].any()


def tiny_vq():
    return VQVAEConfig(parts={p:PartVQVAEConfig(input_dim=PART_DIMS[p],hidden_dim=16,code_dim=8,codebook_size=8,num_res_blocks=1,dropout=0) for p in PART_ORDER})


def tiny_g2p():
    return build_gloss_to_pose_model(GlossToPoseConfig(gloss_vocab_size=16,codebook_sizes={p:8 for p in PART_ORDER},d_model=16,nhead=2,num_encoder_layers=1,num_decoder_layers=1,dim_feedforward=32,dropout=0))


def test_part_masks_short_clip_and_missing_ema():
    m=build_disentangled_vqvae(tiny_vq()); lengths=torch.tensor([1,5,48])
    values={p:torch.randn(3,48,PART_DIMS[p]) for p in PART_ORDER}; masks={p:torch.arange(48)[None,:]<lengths[:,None] for p in PART_ORDER}
    masks["face"][:]=False; masks["left_hand"][1,:4]=False
    face=m.parts["face"].quantizer; before=face.embedding.weight.detach().clone()
    out=m(values,part_masks=masks,lengths=lengths)
    assert out["recons"]["body"].shape==values["body"].shape
    assert out["loss_breakdown"]["face_vq"].item()==0 and out["perplexities"]["face"].item()==0
    assert not face.ema_cluster_size.any() and torch.equal(before,face.embedding.weight)
    assert torch.isfinite(out["loss"]); out["loss"].backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
    m.eval(); tok,valid=m.encode_with_masks(values,masks,lengths)
    assert valid["body"].sum(dim=1).tolist()==[1,2,12]
    assert valid["left_hand"][1,:3].tolist()==[False,True,False]
    assert not valid["face"].any() and (tok["face"]==-1).all()
    isolated,_=m.encode_with_masks({p:x[:1,:1] for p,x in values.items()},{p:x[:1,:1] for p,x in masks.items()},lengths[:1])
    assert tok["body"][0,0]==isolated["body"][0,0]
    assert not m.decode(tok)["face"].any()


def test_per_part_teacher_eos_and_missing_targets():
    m=tiny_g2p(); tokens={p:torch.tensor([[2,3,4],[5,4,1]]) for p in PART_ORDER}; masks={p:torch.ones(2,3,dtype=torch.bool) for p in PART_ORDER}
    masks["face"][:]=False; masks["left_hand"][1,0]=False; masks["right_hand"][1,2]=False
    gloss=torch.tensor([[1,4,2],[1,5,2]]); nmm=torch.zeros(2,1,dtype=torch.long); lengths=torch.tensor([1,3])
    out=m(gloss,nmm,tokens,target_lengths=lengths,target_masks=masks); t=out["targets_shifted"]
    assert t["body"].tolist()==[[2,10,8,8],[5,4,1,10]]
    assert t["left_hand"][1].tolist()==[8,4,1,10]
    assert t["right_hand"][1].tolist()==[5,4,10,8]
    assert t["face"].tolist()==[[10,8,8,8],[10,8,8,8]]
    assert torch.isfinite(out["loss"]); out["loss"].backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())
    tokens["body"][0,0]=8
    with pytest.raises(ValueError,match="invalid codebook"):
        m(gloss,nmm,tokens,target_lengths=lengths,target_masks=masks)


class ScriptedHead(nn.Module):
    def __init__(self, sequence):
        super().__init__(); self.sequence=sequence; self.i=0
    def forward(self,x):
        tok=self.sequence[min(self.i,len(self.sequence)-1)]; self.i+=1
        return torch.full((x.shape[0],11),-100.,device=x.device).scatter(1,torch.tensor(tok,device=x.device)[:,None],100.)


def test_sticky_independent_generation_eos():
    m=tiny_g2p()
    def condition(self,gloss,nmm,gloss_mask=None):
        return torch.zeros(2,3,16),torch.tensor([[2.,0.,0.],[5.,0.,0.]])
    m.encode_condition=types.MethodType(condition,m)
    m.part_heads["body"]=ScriptedHead([[3,2],[10,2],[4,10],[4,4]])
    m.part_heads["left_hand"]=ScriptedHead([[10,1],[3,10],[3,3]])
    m.part_heads["right_hand"]=ScriptedHead([[2,1],[3,2],[4,3],[4,10]])
    m.part_heads["face"]=ScriptedHead([[10,10],[1,1]])
    r=m.generate(torch.ones(2,3,dtype=torch.long),torch.zeros(2,1,dtype=torch.long),temperature=0)
    assert r["body"].tolist()==[[3,-1,-1],[2,2,-1]]
    assert r["left_hand"].tolist()==[[-1,-1,-1],[1,-1,-1]]
    assert r["right_hand"].tolist()==[[2,3,-1],[1,2,3]] and (r["face"]==-1).all()


def test_all_eos_means_empty_motion():
    m=tiny_g2p()
    for p in PART_ORDER: m.part_heads[p]=ScriptedHead([[10,10]])
    r=m.generate(torch.ones(2,3,dtype=torch.long),torch.zeros(2,1,dtype=torch.long),temperature=0,max_steps=2)
    assert all(x.shape==(2,0) for x in r.values())
    assert all(x.shape[1]==0 for x in build_disentangled_vqvae(tiny_vq()).decode(r,target_length=30).values())


def test_both_actual_cpu_trainers_and_legacy_gate(tmp_path):
    path=manifest(tmp_path,[1,5,8]); cfg=tmp_path/"vq.json"; cfg.write_text(json.dumps(tiny_vq().to_dict()))
    vq=tmp_path/"vq.pt"; g2p=tmp_path/"g2p.pt"
    args=["--track","commercial","--data",str(path),"--epochs","1","--batch-size","3","--max-frames","16","--device","cpu","--precision","fp32"]
    assert train_stage1(args+["--config",str(cfg),"--out",str(vq)])==0
    stage2_args=args+["--vqvae-checkpoint",str(vq),"--out",str(g2p),"--d-model","16","--nhead","2","--num-encoder-layers","1","--num-decoder-layers","1","--dim-feedforward","32","--min-vocab-size","16"]
    assert train_stage2(stage2_args)==0
    for checkpoint in (vq,g2p):
        payload=torch.load(checkpoint,weights_only=True)
        assert payload["temporal_contract"]=="true_frames_masked_v1"
        assert payload["landmark_contract"]=="observed_points_v1"
        assert json.loads(Path(str(checkpoint)+".meta.json").read_text())["temporal_contract"]=="true_frames_masked_v1"
        assert all(torch.isfinite(x).all() for x in payload["state_dict"].values())
    original=torch.load(vq,weights_only=True)
    for contract in ("temporal_contract", "landmark_contract"):
        old=dict(original); old.pop(contract); torch.save(old,vq)
        assert train_stage2(stage2_args)==1

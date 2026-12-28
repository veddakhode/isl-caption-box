"""Observation-aware normalization and loss regressions, without training data."""
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from pose_format import Pose
from pose_format.pose_header import PoseHeader, PoseHeaderComponent, PoseHeaderDimensions
from pose_format.numpy.pose_body import NumPyPoseBody
from isl_ml.dataset import (PART_ORDER, PART_DIMS, PART_LANDMARK_COUNTS, LexiconManifestDataset,
    collate_holistic_batch, normalize_holistic_parts, load_pose_binary_parts, load_preview_json_parts,
    split_543_array_to_parts)
from isl_ml.vqvae import build_disentangled_vqvae, VQVAEConfig, PartVQVAEConfig


def setup_module():
    torch.set_num_threads(1)
    torch.manual_seed(19)


def fixture():
    a = {p: np.zeros((2, PART_LANDMARK_COUNTS[p], 3), np.float32) for p in PART_ORDER}
    a['body'][:, 11] = [.25,.4,.1]; a['body'][:, 12] = [.75,.4,.1]
    a['body'][:, 0] = [.5,.2,.1]; a['left_hand'][0, 1] = [.2,.3,.1]
    a['left_hand'][1, 2] = [.2,.3,.1]
    return a


def test_missing_points_do_not_turn_into_displaced_targets():
    a=fixture(); a['body'][1, 12]=0; a['left_hand'][1,3]=[np.nan,1,1]
    parts,frames,points=normalize_holistic_parts(*(a[p] for p in PART_ORDER),return_landmark_masks=True)
    assert points['body'][:,12].tolist()==[True,False]
    assert points['left_hand'].sum()==2 and not points['face'].any() and not frames['right_hand'].any()
    assert np.array_equal(parts['body'][0,3:6],np.zeros(3))
    assert np.array_equal(parts['left_hand'][1,9:12],np.zeros(3))
    np.testing.assert_allclose(parts['body'][0,33:36],[-.5,0,0],atol=1e-6)
    assert np.isfinite(parts['body']).all()


def test_invalid_shoulders_reject_and_confirmed_zero_is_valid():
    a=fixture(); a['body'][:,12]=a['body'][:,11]
    with pytest.raises(ValueError,match='shoulder anchor'):
        normalize_holistic_parts(*(a[p] for p in PART_ORDER))
    a=fixture(); observed={p:(a[p]!=0).any(axis=-1) for p in PART_ORDER}; observed['left_hand'][0,0]=True
    parts,_,points=normalize_holistic_parts(*(a[p] for p in PART_ORDER),landmark_masks=observed,return_landmark_masks=True)
    assert points['left_hand'][0,0]; np.testing.assert_allclose(parts['left_hand'][0,:3],[-1,-.8,-.2],atol=1e-6)


def test_confidence_channel_and_bare_xyz():
    a=fixture(); order=('body','face','left_hand','right_hand')
    xyz=np.concatenate([a[p] for p in order],axis=1)
    conf=(xyz!=0).any(axis=-1).astype(np.float32)
    conf[0,0]=0; conf[0,33+468]=1
    _,_,points=split_543_array_to_parts(np.concatenate([xyz,conf[...,None]],axis=-1),return_landmark_masks=True)
    assert not points['body'][0,0] and points['left_hand'][0,0]
    _,_,bare=split_543_array_to_parts(xyz,return_landmark_masks=True)
    assert bare['body'][0,0] and not bare['left_hand'][0,0]


def test_binary_pose_and_sparse_preview(tmp_path):
    a=fixture(); order=('body','face','left_hand','right_hand')
    names=('POSE_LANDMARKS','FACE_LANDMARKS','LEFT_HAND_LANDMARKS','RIGHT_HAND_LANDMARKS')
    xyz=np.concatenate([a[p] for p in order],axis=1)[:,None,:,:]
    conf=(xyz!=0).any(axis=-1).astype(np.float32)
    conf[0,0,0]=0; conf[0,0,33+468]=1
    # A world-space component preceding image-space pose must not be selected.
    world=np.ones((2,1,33,3),np.float32)
    xyz=np.concatenate([world,xyz],axis=2); conf=np.concatenate([np.ones((2,1,33),np.float32),conf],axis=2)
    components=[PoseHeaderComponent('POSE_WORLD_LANDMARKS',[str(i) for i in range(33)],[],[],'XYZC')]
    components += [PoseHeaderComponent(n,[str(i) for i in range(PART_LANDMARK_COUNTS[p])],[],[],'XYZC') for p,n in zip(order,names)]
    header=PoseHeader(.2,PoseHeaderDimensions(100,100,100),components)
    binary=tmp_path/'clip.pose'
    with binary.open('wb') as f: Pose(header,NumPyPoseBody(25.,xyz,conf)).write(f)
    _,parts,frames,points=load_pose_binary_parts(binary,return_landmark_masks=True)
    assert not points['body'][0,0] and points['left_hand'][0,0]
    assert not points['face'].any() and np.count_nonzero(parts['face'])==0
    assert np.count_nonzero(parts['body'][0,:3])==0
    preview=tmp_path/'clip.preview.json'
    preview.write_text(json.dumps({'fps':25,'sampled_frames':[{'t':0,'upper_body_landmarks':{'left_shoulder':[.25,.4,.1],'right_shoulder':[.75,.4,.1]},'left_hand_landmarks':[[0,0,0],None]}]}))
    _,parts,_,points=load_preview_json_parts(preview,return_landmark_masks=True)
    assert points['body'].sum()==2 and points['left_hand'].sum()==1 and not points['face'].any()
    assert points['left_hand'][0,0] and np.count_nonzero(parts['left_hand'][0,3:6])==0
    manifest=tmp_path/'manifest.json'; manifest.write_text(json.dumps({'datasets':{'fixture':{'license':'CC0-1.0','commercial_safe':True}},'entries':[{'id':'binary','gloss':'TEST','source_dataset':'fixture','license':'CC0-1.0','commercial_safe':True,'pose_path':'clip.pose'},{'id':'preview','gloss':'TEST','source_dataset':'fixture','license':'CC0-1.0','commercial_safe':True,'preview_path':'clip.preview.json'}]}))
    ds=LexiconManifestDataset(manifest,max_frames=256); b=collate_holistic_batch([ds[0],ds[1]])
    assert b['lengths'].tolist()==[2,1] and not b['landmark_masks']['body'][1,1].any()
    assert b['landmark_masks']['left_hand'][1,0,0] and not b['landmark_masks']['left_hand'][1,0,1]


def tiny_vq():
    return build_disentangled_vqvae(VQVAEConfig(parts={p:PartVQVAEConfig(input_dim=PART_DIMS[p],hidden_dim=16,code_dim=8,codebook_size=8,num_res_blocks=1,dropout=0) for p in PART_ORDER}))


def test_loss_and_encoder_ignore_missing_coordinate_perturbations():
    m=tiny_vq().eval(); x={p:torch.randn(1,4,PART_DIMS[p]) for p in PART_ORDER}; masks={p:torch.zeros(1,4,PART_LANDMARK_COUNTS[p],dtype=torch.bool) for p in PART_ORDER}
    masks['body'][:, :, 0]=True; masks['left_hand'][:,0,0]=True; masks['left_hand'][:,1,1]=True
    contaminated={p:v.masked_fill(~masks[p].repeat_interleave(3,dim=-1),float('nan')) for p,v in x.items()}
    a=m(x,landmark_masks=masks); b=m(contaminated,landmark_masks=masks)
    torch.testing.assert_close(a['loss'],b['loss']); assert torch.isfinite(b['loss'])
    assert b['loss_breakdown']['left_hand_vel'].item()==0  # no point observed in adjacent frames
    assert b['loss_breakdown']['face_recon'].item()==0
    for p in PART_ORDER: torch.testing.assert_close(a['indices'][p],b['indices'][p])
    b['loss'].backward(); assert all(p.grad is None or torch.isfinite(p.grad).all() for p in m.parameters())

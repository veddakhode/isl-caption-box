import assert from 'node:assert/strict';
import * as THREE from 'three';
import { applyPoseToRig, createNeutralPose, resolveWristRotation } from '../src/retarget.ts';
const bones = { leftHand: new THREE.Object3D(), rightHand: new THREE.Object3D() };
const rig = { mode: 'builtin', name: 'synthetic bones', root: new THREE.Object3D(),
  getBoneNode: n => bones[n] ?? null, setExpression() {}, resetExpressions() {}, update() {}, dispose() {} };
const pose = createNeutralPose();
applyPoseToRig(rig, pose, {snap: true});
const rest = { left: bones.leftHand.quaternion.clone(), right: bones.rightHand.quaternion.clone() };
const assertAngle = (side, expected) => {
  const actual = rest[side].angleTo(bones[`${side}Hand`].quaternion);
  assert.ok(Math.abs(actual - expected) < 1e-6, `${side}: ${actual} != ${expected}`);
};
pose.upper_body.left_wrist = [0.4,0,0]; pose.left_wrist_rot = [0.4,0,0];
pose.upper_body.right_wrist = [-0.3,0,0]; pose.right_wrist_rot = [-0.3,0,0];
applyPoseToRig(rig, pose, {snap:true}); assertAngle('left',0.4); assertAngle('right',0.3);
pose.left_wrist_rot = [0,0,0]; pose.right_wrist_rot = [-0.15,0,0];
applyPoseToRig(rig, pose, {snap:true}); assertAngle('left',0.4); assertAngle('right',0.45);
assert.deepEqual(resolveWristRotation([0.2,0.3,0.4], [0.2,0.3,0.4]), [0.2,0.3,0.4]);
assert.deepEqual(resolveWristRotation([0.25,0.25,0.25], [0.125,-0.125,0]), [0.375,0.125,0.25]);
console.log('Wrist orientation: mirrored and distinct offsets verified on actual rig entry point');

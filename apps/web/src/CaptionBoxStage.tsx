import { fitLessonCamera, expandLessonCamera, projectLessonSupport, lessonSampleIndices, LESSON_FOV, type LessonAnchor, type LessonFit, type SupportPoint } from './educatorCamera.ts';
import {
  useEffect,
  useRef,
  useState,
  useImperativeHandle,
  forwardRef,
  useCallback,
  type MutableRefObject,
} from 'react';
import { flushSync } from 'react-dom';
import * as THREE from 'three';
import {
  BUILTIN_FRAMING,
  createBuiltInSigner,
  loadVRMAvatarFromFile,
  loadVRMAvatarFromUrl,
} from './rigBuilder.ts';
import type { VRMHumanBoneName } from '@pixiv/three-vrm';
import {
  applyPoseToRig,
  createNeutralPose,
  resolveWristRotation,
  type HumanoidRigAdapter,
} from './retarget.ts';
import {
  NMM_LABELS,
  type BoxSize,
  type CaptionPlan,
  type Cue,
  type GlossToken,
  type ISLExportState,
  type NMMTag,
  type PoseData,
  type PoseFrame,
  type PoseSource,
  type Vec3,
  type FingerCurls,
} from './types.ts';

export interface CaptionBoxStageHandle {
  renderTimeExact: (timeSec: number, snap?: boolean) => void;
  getStateSnapshot: () => ISLExportState;
  isRigReady: () => boolean;
}

export interface CaptionBoxStageProps {
  plan: CaptionPlan;
  currentTimeRef: MutableRefObject<number>;
  isPlaying: boolean;
  playbackRate: number;
  videoElement: HTMLVideoElement | null;
  vrmFile: File | null;
  exportMode: boolean;
  presentation?: "studio" | "educator";
  /** Opt-in only for the Digital Educator lesson player, not live/export. */
  cameraProfile?: "lesson_eye_level" | "legacy";
  boxSize: BoxSize;
  showGloss: boolean;
  showNmm: boolean;
  showMotionTrails?: boolean;
  handClarityMode?: boolean;
  defaultAvatarUrl?: string | null;
  onTimeUpdate: (timeSec: number) => void;
  onEnded: () => void;
  onAvatarInfoChange?: (info: { mode: 'builtin' | 'vrm'; name: string; vrmVersion?: string; error?: string | null }) => void;
  onReadyChange?: (ready: boolean, renderError?: string | null) => void;
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function lerpVec3(a: Vec3, b: Vec3, t: number): Vec3 {
  return [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)];
}

function lerpCurls(a: FingerCurls, b: FingerCurls, t: number): FingerCurls {
  return [
    lerp(a[0], b[0], t),
    lerp(a[1], b[1], t),
    lerp(a[2], b[2], t),
    lerp(a[3], b[3], t),
    lerp(a[4], b[4], t),
  ];
}

function interpolatePose(a: PoseData, b: PoseData, alpha: number): PoseData {
  // Never interpolate mismatched landmark arrays; snap to nearest if landmarks exist.
  if (a.left_hand_landmarks || b.left_hand_landmarks || a.right_hand_landmarks || b.right_hand_landmarks) {
    return alpha < 0.5 ? a : b;
  }
  return {
    upper_body: {
      spine: lerpVec3(a.upper_body.spine, b.upper_body.spine, alpha),
      neck: lerpVec3(a.upper_body.neck, b.upper_body.neck, alpha),
      head: lerpVec3(a.upper_body.head, b.upper_body.head, alpha),
      left_shoulder: lerpVec3(a.upper_body.left_shoulder, b.upper_body.left_shoulder, alpha),
      left_elbow: lerpVec3(a.upper_body.left_elbow, b.upper_body.left_elbow, alpha),
      left_wrist: lerpVec3(resolveWristRotation(a.upper_body.left_wrist, a.left_wrist_rot), resolveWristRotation(b.upper_body.left_wrist, b.left_wrist_rot), alpha),
      right_shoulder: lerpVec3(a.upper_body.right_shoulder, b.upper_body.right_shoulder, alpha),
      right_elbow: lerpVec3(a.upper_body.right_elbow, b.upper_body.right_elbow, alpha),
      right_wrist: lerpVec3(resolveWristRotation(a.upper_body.right_wrist, a.right_wrist_rot), resolveWristRotation(b.upper_body.right_wrist, b.right_wrist_rot), alpha),
    },
    left_hand_curls: lerpCurls(a.left_hand_curls, b.left_hand_curls, alpha),
    right_hand_curls: lerpCurls(a.right_hand_curls, b.right_hand_curls, alpha),
    left_hand_spread: lerp(a.left_hand_spread, b.left_hand_spread, alpha),
    right_hand_spread: lerp(a.right_hand_spread, b.right_hand_spread, alpha),
    left_wrist_rot: [0, 0, 0],
    right_wrist_rot: [0, 0, 0],
    face: {
      brow_raise: lerp(a.face.brow_raise, b.face.brow_raise, alpha),
      brow_furrow: lerp(a.face.brow_furrow, b.face.brow_furrow, alpha),
      blink: lerp(a.face.blink, b.face.blink, alpha),
      mouth_open: lerp(a.face.mouth_open, b.face.mouth_open, alpha),
      mouth_smile: lerp(a.face.mouth_smile, b.face.mouth_smile, alpha),
      head_nod: lerp(a.face.head_nod, b.face.head_nod, alpha),
      head_shake: lerp(a.face.head_shake, b.face.head_shake, alpha),
    },
  };
}

function sampleFrame(frames: PoseFrame[], timeSec: number): { frame: PoseFrame | null; pose: PoseData } {
  if (frames.length === 0) {
    return { frame: null, pose: createNeutralPose() };
  }
  if (timeSec <= frames[0].t) {
    return { frame: frames[0], pose: frames[0].pose };
  }
  const last = frames[frames.length - 1];
  if (timeSec >= last.t) {
    return { frame: last, pose: last.pose };
  }

  // Binary search for bracketing pose frames.
  let lo = 0;
  let hi = frames.length - 1;
  while (lo + 1 < hi) {
    const mid = (lo + hi) >> 1;
    if (frames[mid].t <= timeSec) lo = mid;
    else hi = mid;
  }

  const f0 = frames[lo];
  const f1 = frames[hi];
  const span = f1.t - f0.t;
  const alpha = span > 1e-5 ? (timeSec - f0.t) / span : 0;
  return {
    frame: alpha < 0.5 ? f0 : f1,
    pose: interpolatePose(f0.pose, f1.pose, alpha),
  };
}

function resolveCueSnapshot(
  plan: CaptionPlan,
  timeSec: number,
): {
  cue: Cue | null;
  token: GlossToken | null;
  nmm: NMMTag;
  poseSource: PoseSource;
} {
  const cue = plan.cues.find((c) => timeSec >= c.start_sec && timeSec <= c.end_sec) ?? null;
  if (!cue) {
    return { cue: null, token: null, nmm: 'neutral', poseSource: 'procedural_baseline' };
  }
  const token =
    cue.gloss_tokens.find((g) => timeSec >= g.start_sec && timeSec <= g.end_sec) ??
    cue.gloss_tokens[cue.gloss_tokens.length - 1] ??
    null;

  const nmm: NMMTag =
    token && token.nmm !== 'neutral'
      ? token.nmm
      : cue.nmm_markers.find((m) => m !== 'neutral') ?? 'neutral';

  const poseSource: PoseSource = token?.pose_source ?? 'procedural_baseline';
  return { cue, token, nmm, poseSource };
}

function poseSourceLabel(source: PoseSource): { text: string; isLexicon: boolean } {
  if (source === 'lexicon') return { text: 'Capture · Unvalidated', isLexicon: true };
  if (source === 'fingerspell_placeholder') return { text: 'Sign unavailable · Text only', isLexicon: false };
  return { text: 'Baseline Preview', isLexicon: false };
}

interface OverlayUIState {
  cue: Cue | null;
  token: GlossToken | null;
  nmm: NMMTag;
  poseSource: PoseSource;
}

interface SigningEnvelope {
  center: THREE.Vector3;
  halfWidth: number;
  halfHeight: number;
  frontReachOffset: number;
  crownOffset: number;
}

interface StudioLights {
  hemi: THREE.HemisphereLight;
  key: THREE.DirectionalLight;
  fill: THREE.DirectionalLight;
  frontRim: THREE.DirectionalLight;
  backRim: THREE.DirectionalLight;
}

interface MotionTrail {
  primaryBone: VRMHumanBoneName;
  fallbackBone: VRMHumanBoneName;
  maxSamples: number;
  width: number;
  samples: Float32Array;
  positions: Float32Array;
  alphas: Float32Array;
  sides: Float32Array;
  head: number;
  count: number;
  geometry: THREE.BufferGeometry;
  material: THREE.ShaderMaterial;
  mesh: THREE.Mesh;
}

const MAX_SAFE_NDC = 0.88;
const TARGET_GUARD_NDC = 0.865;
const CAMERA_Y_OFFSET = 0.02;
const EXPORT_PORTRAIT_DIST_SCALE = 0.93;

const TRACKED_GUARD_BONES: ReadonlyArray<{ bone: VRMHumanBoneName; pad: number }> = [
  { bone: 'leftLowerArm', pad: 0.065 },
  { bone: 'rightLowerArm', pad: 0.065 },
  { bone: 'leftHand', pad: 0.06 },
  { bone: 'rightHand', pad: 0.06 },
  { bone: 'leftThumbDistal', pad: 0.045 },
  { bone: 'leftIndexDistal', pad: 0.045 },
  { bone: 'leftMiddleDistal', pad: 0.045 },
  { bone: 'leftRingDistal', pad: 0.045 },
  { bone: 'leftLittleDistal', pad: 0.045 },
  { bone: 'rightThumbDistal', pad: 0.045 },
  { bone: 'rightIndexDistal', pad: 0.045 },
  { bone: 'rightMiddleDistal', pad: 0.045 },
  { bone: 'rightRingDistal', pad: 0.045 },
  { bone: 'rightLittleDistal', pad: 0.045 },
];

const EDUCATOR_GUARD_BONES: ReadonlyArray<{bone: VRMHumanBoneName; pad: number}> = [...TRACKED_GUARD_BONES, {bone:"leftUpperArm",pad:.07}, {bone:"rightUpperArm",pad:.07}, {bone:"hips",pad:.07}];

type LessonBasis = {anchor:LessonAnchor; crown:number};
type LessonPlanSupport = {rig:HumanoidRigAdapter; plan:CaptionPlan; points:SupportPoint[]; samples:number; tracked:number};

function lessonBasis(rig:HumanoidRigAdapter, env:SigningEnvelope):LessonBasis|null {
  const head=rig.getBoneNode('head');
  if(!head)return null;
  rig.root.updateMatrixWorld(true);
  const scale=env.halfWidth/.615;
  let eyeY:number,source:LessonAnchor['source'];
  const left=rig.getBoneNode('leftEye'),right=rig.getBoneNode('rightEye');
  if(rig.mode==='builtin'){
    // Exact built-in face geometry: rigBuilder eye group Y=.092, Z=.096.
    eyeY=head.localToWorld(new THREE.Vector3(0,.092,.096)).y;source='builtin_eye_geometry';
  }else if(left&&right){
    eyeY=(left.getWorldPosition(new THREE.Vector3()).y+right.getWorldPosition(new THREE.Vector3()).y)/2;source='mapped_eye_bones';
  }else{
    eyeY=head.getWorldPosition(new THREE.Vector3()).y+env.crownOffset*.42;source='estimated_head_offset';
  }
  const anchor={x:env.center.x,eyeY,z:env.center.z,scale,source};
  if(![anchor.x,anchor.eyeY,anchor.z,scale,env.crownOffset].every(Number.isFinite)||scale<.25||scale>4||env.crownOffset<=0)return null;
  return {anchor,crown:env.crownOffset};
}

function lessonGuardSupport(rig:HumanoidRigAdapter,basis:LessonBasis):{points:SupportPoint[];tracked:number}|null {
  const points:SupportPoint[]=[],scale=basis.anchor.scale,center=new THREE.Vector3();
  for(const {bone,pad} of EDUCATOR_GUARD_BONES){
    const node=rig.getBoneNode(bone);
    // Absent mapped fingers/limbs cannot establish the complete guarded envelope.
    if(!node)return null;
    node.getWorldPosition(center);
    if(![center.x,center.y,center.z].every(Number.isFinite))return null;
    const r=pad*scale;
    for(const x of [-r,r])for(const y of [-r,r])for(const z of [-r,r])points.push([center.x+x,center.y+y,center.z+z]);
  }
  const head=rig.getBoneNode('head');
  if(!head)return null;
  head.getWorldPosition(center);
  const rotation=head.getWorldQuaternion(new THREE.Quaternion());
  const radial=Math.max(.13*scale,basis.crown*.65),depth=Math.max(.15*scale,basis.crown*.68),edge=new THREE.Vector3();
  // Approximate rotating head volume includes face, crown and chin, not just a crown point.
  for(const x of [-radial,radial])for(const y of [-.065*scale,basis.crown+.035*scale])for(const z of [-depth,depth]){
    edge.set(x,y,z).applyQuaternion(rotation).add(center);
    if(![edge.x,edge.y,edge.z].every(Number.isFinite))return null;
    points.push([edge.x,edge.y,edge.z]);
  }
  return {points,tracked:EDUCATOR_GUARD_BONES.length+1};
}

function sampleLessonPlan(rig:HumanoidRigAdapter,plan:CaptionPlan,basis:LessonBasis):LessonPlanSupport|null {
  const indices=lessonSampleIndices(plan.frames.length);
  if(!indices.length)return null;
  const points:SupportPoint[]=[];
  let tracked=0;
  for(const idx of indices){
    const frame=plan.frames[idx],cue=resolveCueSnapshot(plan,frame.t);
    // Normalized guard joints only: no renderer, spring simulation, or full mesh advance during preflight.
    applyPoseToRig(rig,frame.pose,{snap:true,smoothing:1,nmm:cue.nmm});
    rig.root.updateMatrixWorld(true);
    const support=lessonGuardSupport(rig,basis);
    if(!support)return null;
    points.push(...support.points);tracked=support.tracked;
  }
  return {rig,plan,points,samples:indices.length,tracked};
}

const _tmpHead = new THREE.Vector3();
const _tmpChest = new THREE.Vector3();
const _tmpHips = new THREE.Vector3();
const _tmpLS = new THREE.Vector3();
const _tmpRS = new THREE.Vector3();
const _tmpLH = new THREE.Vector3();
const _tmpRH = new THREE.Vector3();
const _tmpPt = new THREE.Vector3();
const _tmpProj = new THREE.Vector3();
const _tmpPrev = new THREE.Vector3();
const _tmpCurr = new THREE.Vector3();
const _tmpNext = new THREE.Vector3();
const _tmpTangent = new THREE.Vector3();
const _tmpToCam = new THREE.Vector3();
const _tmpSide = new THREE.Vector3();
const _tmpFallbackSide = new THREE.Vector3(1, 0, 0);

function createMotionTrail(
  primaryBone: VRMHumanBoneName,
  fallbackBone: VRMHumanBoneName,
  hexColor: number,
  opacity: number,
  maxSamples: number,
  width: number,
): MotionTrail {
  const samples = new Float32Array(maxSamples * 3);
  const positions = new Float32Array(maxSamples * 2 * 3);
  const alphas = new Float32Array(maxSamples * 2);
  const sides = new Float32Array(maxSamples * 2);
  const indices = new Uint16Array(Math.max(0, maxSamples - 1) * 6);

  for (let i = 0; i < maxSamples; i++) {
    sides[i * 2] = -1;
    sides[i * 2 + 1] = 1;
  }
  for (let i = 0; i < maxSamples - 1; i++) {
    const v = i * 2;
    const idx = i * 6;
    indices[idx] = v;
    indices[idx + 1] = v + 1;
    indices[idx + 2] = v + 2;
    indices[idx + 3] = v + 1;
    indices[idx + 4] = v + 3;
    indices[idx + 5] = v + 2;
  }

  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute('aAlpha', new THREE.BufferAttribute(alphas, 1));
  geometry.setAttribute('aSide', new THREE.BufferAttribute(sides, 1));
  geometry.setIndex(new THREE.BufferAttribute(indices, 1));
  geometry.setDrawRange(0, 0);

  const material = new THREE.ShaderMaterial({
    transparent: true,
    depthWrite: false,
    depthTest: true,
    side: THREE.DoubleSide,
    blending: THREE.NormalBlending,
    uniforms: {
      uColor: { value: new THREE.Color(hexColor) },
      uOpacity: { value: opacity },
    },
    vertexShader: `
      attribute float aAlpha;
      attribute float aSide;
      varying float vAlpha;
      varying float vSide;
      void main() {
        vAlpha = aAlpha;
        vSide = aSide;
        gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0);
      }
    `,
    fragmentShader: `
      uniform vec3 uColor;
      uniform float uOpacity;
      varying float vAlpha;
      varying float vSide;
      void main() {
        float edge = 1.0 - smoothstep(0.32, 1.0, abs(vSide));
        float alpha = clamp(vAlpha * uOpacity * edge, 0.0, 1.0);
        if (alpha < 0.004) discard;
        gl_FragColor = vec4(uColor, alpha);
      }
    `,
  });

  const mesh = new THREE.Mesh(geometry, material);
  mesh.frustumCulled = false;
  mesh.renderOrder = 10;
  mesh.visible = false;

  return {
    primaryBone,
    fallbackBone,
    maxSamples,
    width,
    samples,
    positions,
    alphas,
    sides,
    head: 0,
    count: 0,
    geometry,
    material,
    mesh,
  };
}

function clearMotionTrail(trail: MotionTrail): void {
  trail.head = 0;
  trail.count = 0;
  trail.geometry.setDrawRange(0, 0);
  trail.mesh.visible = false;
}

function pushMotionTrailSample(
  trail: MotionTrail,
  worldPos: THREE.Vector3,
  cameraPos: THREE.Vector3,
  visible: boolean,
): void {
  const slot = trail.head * 3;
  trail.samples[slot] = worldPos.x;
  trail.samples[slot + 1] = worldPos.y;
  trail.samples[slot + 2] = worldPos.z;
  trail.head = (trail.head + 1) % trail.maxSamples;
  trail.count = Math.min(trail.maxSamples, trail.count + 1);

  if (trail.count < 2) {
    trail.geometry.setDrawRange(0, 0);
    trail.mesh.visible = false;
    return;
  }

  const start = trail.count < trail.maxSamples ? 0 : trail.head;
  const denom = Math.max(1, trail.count - 1);
  _tmpFallbackSide.set(1, 0, 0);

  for (let i = 0; i < trail.count; i++) {
    const currSlot = ((start + i) % trail.maxSamples) * 3;
    const prevSlot = ((start + Math.max(0, i - 1)) % trail.maxSamples) * 3;
    const nextSlot = ((start + Math.min(trail.count - 1, i + 1)) % trail.maxSamples) * 3;

    _tmpCurr.set(trail.samples[currSlot], trail.samples[currSlot + 1], trail.samples[currSlot + 2]);
    _tmpPrev.set(trail.samples[prevSlot], trail.samples[prevSlot + 1], trail.samples[prevSlot + 2]);
    _tmpNext.set(trail.samples[nextSlot], trail.samples[nextSlot + 1], trail.samples[nextSlot + 2]);

    _tmpTangent.subVectors(_tmpNext, _tmpPrev);
    _tmpToCam.subVectors(cameraPos, _tmpCurr);
    if (_tmpTangent.lengthSq() > 1e-8 && _tmpToCam.lengthSq() > 1e-8) {
      _tmpSide.crossVectors(_tmpTangent, _tmpToCam);
      if (_tmpSide.lengthSq() > 1e-8) {
        _tmpSide.normalize();
        _tmpFallbackSide.copy(_tmpSide);
      } else {
        _tmpSide.copy(_tmpFallbackSide);
      }
    } else {
      _tmpSide.copy(_tmpFallbackSide);
    }

    const t = i / denom;
    // Taper ribbon width gently from tail (28%) to leading tip (100%).
    const halfWidth = trail.width * 0.5 * (0.28 + 0.72 * Math.pow(t, 0.55));
    const fade = t * Math.pow(t, 0.25);

    const vBase = i * 6;
    trail.positions[vBase] = _tmpCurr.x - _tmpSide.x * halfWidth;
    trail.positions[vBase + 1] = _tmpCurr.y - _tmpSide.y * halfWidth;
    trail.positions[vBase + 2] = _tmpCurr.z - _tmpSide.z * halfWidth;
    trail.positions[vBase + 3] = _tmpCurr.x + _tmpSide.x * halfWidth;
    trail.positions[vBase + 4] = _tmpCurr.y + _tmpSide.y * halfWidth;
    trail.positions[vBase + 5] = _tmpCurr.z + _tmpSide.z * halfWidth;

    const aBase = i * 2;
    trail.alphas[aBase] = fade;
    trail.alphas[aBase + 1] = fade;
  }

  (trail.geometry.getAttribute('position') as THREE.BufferAttribute).needsUpdate = true;
  (trail.geometry.getAttribute('aAlpha') as THREE.BufferAttribute).needsUpdate = true;
  trail.geometry.setDrawRange(0, (trail.count - 1) * 6);
  trail.mesh.visible = visible && trail.count >= 2;
}

function computeSigningEnvelopeFromRig(rig: HumanoidRigAdapter, exportMode = false): SigningEnvelope {
  rig.root.updateMatrixWorld(true);

  const headNode = rig.getBoneNode('head');
  const chestNode = rig.getBoneNode('chest') ?? rig.getBoneNode('spine');
  const hipsNode = rig.getBoneNode('hips');
  const lShoulderNode = rig.getBoneNode('leftUpperArm') ?? rig.getBoneNode('leftShoulder');
  const rShoulderNode = rig.getBoneNode('rightUpperArm') ?? rig.getBoneNode('rightShoulder');
  const lHandNode = rig.getBoneNode('leftHand');
  const rHandNode = rig.getBoneNode('rightHand');

  let crownOffset = rig.mode === 'builtin' ? 0.235 : 0.22;
  if (headNode && chestNode) {
    headNode.getWorldPosition(_tmpHead);
    chestNode.getWorldPosition(_tmpChest);
    if (rig.mode === 'vrm') {
      const box = new THREE.Box3().setFromObject(rig.root);
      if (Number.isFinite(box.max.y)) {
        crownOffset = Math.max(0.16, Math.min(0.32, box.max.y - _tmpHead.y));
      }
    }
  } else {
    const box = new THREE.Box3().setFromObject(rig.root);
    const size = box.getSize(new THREE.Vector3());
    const ctr = box.getCenter(new THREE.Vector3());
    _tmpHead.set(ctr.x, box.max.y - size.y * 0.14, ctr.z);
    _tmpChest.set(ctr.x, box.min.y + size.y * 0.66, ctr.z);
  }

  if (hipsNode) {
    hipsNode.getWorldPosition(_tmpHips);
  } else {
    _tmpHips.set(_tmpChest.x, _tmpChest.y - 0.24, _tmpChest.z);
  }

  let shoulderWidth = 0.39;
  let centerX = _tmpChest.x;
  if (lShoulderNode && rShoulderNode) {
    lShoulderNode.getWorldPosition(_tmpLS);
    rShoulderNode.getWorldPosition(_tmpRS);
    shoulderWidth = Math.max(0.28, _tmpLS.distanceTo(_tmpRS));
    centerX = (_tmpLS.x + _tmpRS.x) * 0.5;
  }

  let handMinY = _tmpHips.y;
  if (lHandNode && rHandNode) {
    lHandNode.getWorldPosition(_tmpLH);
    rHandNode.getWorldPosition(_tmpRH);
    handMinY = Math.min(_tmpLH.y, _tmpRH.y) - 0.08;
  }

  const headroomPad = exportMode ? 0.11 : 0.18;
  const maxY = _tmpHead.y + crownOffset + headroomPad;
  const minY = Math.max(_tmpHead.y - 0.9, Math.min(_tmpHips.y - 0.04, _tmpChest.y - 0.22, handMinY));
  const halfHeight = Math.max(0.46, (maxY - minY) * 0.5);
  const scale = shoulderWidth / 0.39;
  const halfWidth = shoulderWidth * 0.5 + 0.42 * scale;
  const centerZ = (_tmpChest.z + _tmpHead.z) * 0.5 + 0.08;

  return {
    center: new THREE.Vector3(centerX, (minY + maxY) * 0.5, centerZ),
    halfWidth,
    halfHeight,
    frontReachOffset: 0.14 * scale,
    crownOffset,
  };
}

function computeBaseCameraDistance(
  camera: THREE.PerspectiveCamera,
  env: SigningEnvelope,
  width: number,
  height: number,
  exportMode = false,
): number {
  const aspect = Math.max(0.45, width / Math.max(1, height));
  camera.aspect = aspect;
  const vfovRad = THREE.MathUtils.degToRad(camera.fov);
  const tanHalfV = Math.tan(vfovRad * 0.5);
  const hfovRad = 2 * Math.atan(tanHalfV * aspect);
  const tanHalfH = Math.tan(hfovRad * 0.5);

  const distV = env.halfHeight / Math.max(1e-4, tanHalfV);
  const distH = env.halfWidth / Math.max(1e-4, tanHalfH);
  const rawDist = Math.max(distV, distH) + env.frontReachOffset;
  const scaled = exportMode && height >= width ? rawDist * EXPORT_PORTRAIT_DIST_SCALE : rawDist;
  return Math.max(1.15, scaled);
}

function applyLightingPreset(renderer: THREE.WebGLRenderer, lights: StudioLights, handClarityMode: boolean): void {
  if (handClarityMode) {
    renderer.toneMappingExposure = 1.11;
    lights.hemi.intensity = 1.02;
    lights.key.intensity = 2.25;
    lights.fill.intensity = 0.92;
    lights.frontRim.intensity = 0.95;
    lights.backRim.intensity = 1.55;
  } else {
    renderer.toneMappingExposure = 1.04;
    lights.hemi.intensity = 1.14;
    lights.key.intensity = 1.95;
    lights.fill.intensity = 0.96;
    lights.frontRim.intensity = 0.42;
    lights.backRim.intensity = 1.05;
  }
}

export const CaptionBoxStage = forwardRef<CaptionBoxStageHandle, CaptionBoxStageProps>(
  function CaptionBoxStage(
    {
      plan,
      currentTimeRef,
      isPlaying,
      playbackRate,
      videoElement,
      vrmFile,
      exportMode,
      presentation = "studio",
      cameraProfile = "legacy",
      boxSize,
      showGloss,
      showNmm,
      showMotionTrails = true,
      handClarityMode = true,
      defaultAvatarUrl = null,
      onTimeUpdate,
      onEnded,
      onAvatarInfoChange,
      onReadyChange,
    },
    ref,
  ) {
    const containerRef = useRef<HTMLDivElement | null>(null);
    const canvasRef = useRef<HTMLCanvasElement | null>(null);
    const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
    const sceneRef = useRef<THREE.Scene | null>(null);
    const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
    const lightsRef = useRef<StudioLights | null>(null);
    const trailsRef = useRef<MotionTrail[]>([]);
    const rigRef = useRef<HumanoidRigAdapter | null>(null);
    const rigReadyRef = useRef<boolean>(false);
    const avatarErrorRef = useRef<string | null>(null);
    const selectionSettledRef = useRef<boolean>(false);
    const planRef = useRef<CaptionPlan>(plan);
    const isPlayingRef = useRef<boolean>(isPlaying);
    const rateRef = useRef<number>(playbackRate);
    const showMotionTrailsRef = useRef<boolean>(showMotionTrails);
    const handClarityModeRef = useRef<boolean>(handClarityMode);
    const exportModeRef = useRef<boolean>(exportMode);
    const presentationRef = useRef(presentation);
    const cameraProfileRef = useRef(cameraProfile);
    const lessonRigRef=useRef<{rig:HumanoidRigAdapter;basis:LessonBasis|null}|null>(null);
    const lessonAttemptRef=useRef<{rig:HumanoidRigAdapter;plan:CaptionPlan}|null>(null);
    const lessonPlanRef=useRef<LessonPlanSupport|null>(null);
    const lessonFitRef=useRef<{support:LessonPlanSupport;aspect:number;fit:LessonFit|null}|null>(null);
    const lessonSizeRef=useRef({width:0,height:0});
    const lessonMetricsRef=useRef<ISLExportState['framing']>(undefined);
    const lessonErrorRef=useRef<string|null>(null);

    const lastTrailTimeRef = useRef<number>(0);
    const onTimeUpdateRef = useRef(onTimeUpdate);
    const onEndedRef = useRef(onEnded);
    const onAvatarInfoChangeRef = useRef(onAvatarInfoChange);
    const onReadyChangeRef = useRef(onReadyChange);
    const lastOverlayKeyRef = useRef<string>('');
    const webglErrorRef = useRef<string | null>(null);
    const envelopeRef = useRef<SigningEnvelope>({
      center: BUILTIN_FRAMING.center.clone(),
      halfWidth: 0.615,
      halfHeight: 0.525,
      frontReachOffset: 0.14,
      crownOffset: 0.235,
    });
    const baseDistanceRef = useRef<number>(BUILTIN_FRAMING.distance);
    const currentDistanceRef = useRef<number>(BUILTIN_FRAMING.distance);

    const clearAllTrails = useCallback(() => {
      for (const trail of trailsRef.current) {
        clearMotionTrail(trail);
      }
    }, []);

    const updateTrails = useCallback(
      (rig: HumanoidRigAdapter, camera: THREE.PerspectiveCamera | null, timeSec: number, snap: boolean) => {
        const trails = trailsRef.current;
        if (trails.length === 0) return;
        const deltaT = timeSec - lastTrailTimeRef.current;
        const jumpDetected = Math.abs(deltaT) > 0.28;
        lastTrailTimeRef.current = timeSec;

        if (snap || jumpDetected || !showMotionTrailsRef.current || !camera) {
          clearAllTrails();
          return;
        }
        if (Math.abs(deltaT) < 1e-4) {
          return;
        }

        for (const trail of trails) {
          const bone = rig.getBoneNode(trail.primaryBone) ?? rig.getBoneNode(trail.fallbackBone);
          if (!bone) {
            clearMotionTrail(trail);
            continue;
          }
          bone.getWorldPosition(_tmpPt);
          pushMotionTrailSample(trail, _tmpPt, camera.position, showMotionTrailsRef.current);
        }
      },
      [clearAllTrails],
    );

    const computeRequiredGuardDistance = useCallback(
      (rig: HumanoidRigAdapter, camera: THREE.PerspectiveCamera, env: SigningEnvelope): number => {
        const baseDist = baseDistanceRef.current;
        const vfovRad = THREE.MathUtils.degToRad(camera.fov);
        const tanHalfV = Math.tan(vfovRad * 0.5);
        const tanHalfH = tanHalfV * Math.max(0.45, camera.aspect);
        const camCenterY = env.center.y + CAMERA_Y_OFFSET;

        let reqDist = baseDist;
        const considerPoint = (pt: THREE.Vector3, pad: number, targetNdc: number) => {
          const dx = Math.abs(pt.x - env.center.x) + pad;
          const dy = Math.abs(pt.y - camCenterY) + pad;
          const dz = pt.z - env.center.z;
          const needX = dz + dx / Math.max(1e-4, targetNdc * tanHalfH);
          const needY = dz + dy / Math.max(1e-4, targetNdc * tanHalfV);
          if (needX > reqDist) reqDist = needX;
          if (needY > reqDist) reqDist = needY;
        };

        for (const entry of presentationRef.current === "educator" ? EDUCATOR_GUARD_BONES : TRACKED_GUARD_BONES) {
          const node = rig.getBoneNode(entry.bone);
          if (!node) continue;
          node.getWorldPosition(_tmpPt);
          considerPoint(_tmpPt, entry.pad, TARGET_GUARD_NDC);
        }

        const headNode = rig.getBoneNode('head');
        if (headNode) {
          headNode.getWorldPosition(_tmpPt);
          _tmpPt.y += env.crownOffset;
          considerPoint(_tmpPt, 0.05, TARGET_GUARD_NDC);
        }

        return reqDist;
      },
      [],
    );

    const positionCamera = useCallback((camera: THREE.PerspectiveCamera, env: SigningEnvelope, distance: number) => {
      camera.position.set(env.center.x, env.center.y + CAMERA_Y_OFFSET, env.center.z + distance);
      camera.lookAt(env.center);
      camera.updateProjectionMatrix();
      camera.updateMatrixWorld(true);
    }, []);

    const verifyAndClampCameraNdc = useCallback(
      (rig: HumanoidRigAdapter, camera: THREE.PerspectiveCamera, env: SigningEnvelope, currentDist: number): number => {
        let dist = currentDist;
        const headNode = rig.getBoneNode('head');

        for (let iter = 0; iter < 3; iter++) {
          let maxAbsNdc = 0;
          const checkPoint = (pt: THREE.Vector3) => {
            _tmpProj.copy(pt).project(camera);
            const ax = Math.abs(_tmpProj.x);
            const ay = Math.abs(_tmpProj.y);
            if (ax > maxAbsNdc) maxAbsNdc = ax;
            if (ay > maxAbsNdc) maxAbsNdc = ay;
          };

          for (const entry of presentationRef.current === "educator" ? EDUCATOR_GUARD_BONES : TRACKED_GUARD_BONES) {
            const node = rig.getBoneNode(entry.bone);
            if (!node) continue;
            node.getWorldPosition(_tmpPt);
            checkPoint(_tmpPt);
          }

          if (headNode) {
            headNode.getWorldPosition(_tmpPt);
            _tmpPt.y += env.crownOffset;
            checkPoint(_tmpPt);
          }

          if (maxAbsNdc <= MAX_SAFE_NDC) break;
          dist *= maxAbsNdc / TARGET_GUARD_NDC;
          positionCamera(camera, env, dist);
        }
        return dist;
      },
      [positionCamera],
    );

    const applyCameraFraming = useCallback(
      (camera: THREE.PerspectiveCamera, width: number, height: number, snapDistance = false) => {
        const env = envelopeRef.current;
        if(cameraProfileRef.current==='lesson_eye_level'){
          lessonSizeRef.current={width,height};
          camera.aspect=width/Math.max(1,height);camera.fov=LESSON_FOV;
          camera.updateProjectionMatrix();
          return;
        }
        const baseDist = computeBaseCameraDistance(camera, env, width, height, exportModeRef.current) * (presentationRef.current === "educator" ? 1.06 : 1);
        baseDistanceRef.current = baseDist;
        const nextDist = snapDistance ? baseDist : Math.max(baseDist, currentDistanceRef.current);
        currentDistanceRef.current = nextDist;
        positionCamera(camera, env, nextDist);
      },
      [positionCamera],
    );

    // The lesson panel is intentionally 0×0 while ISL is switched off.
    // Do not replace the last visible fit with a fabricated 160×160 profile.
    // Observe actual visible dimensions before rendering, too: ResizeObserver
    // delivery can lag a UI toggle or exact seek by a frame.
    const syncLessonSurface = useCallback((renderer: THREE.WebGLRenderer, camera: THREE.PerspectiveCamera, container: HTMLDivElement): boolean => {
      const actualWidth=container.clientWidth,actualHeight=container.clientHeight;
      if(actualWidth===0||actualHeight===0||(actualWidth<=1&&actualHeight<=1))return false;
      const width=Math.max(160,actualWidth),height=Math.max(160,actualHeight);
      const previous=lessonSizeRef.current;
      if(previous.width!==width||previous.height!==height){
        renderer.setSize(width,height,false);
        applyCameraFraming(camera,width,height,true);
      }
      return true;
    },[applyCameraFraming]);

    const refreshRigEnvelope = useCallback(
      (rig: HumanoidRigAdapter, camera: THREE.PerspectiveCamera, snapDistance = true) => {
        envelopeRef.current = computeSigningEnvelopeFromRig(rig, exportModeRef.current);
        const c = containerRef.current;
        if(cameraProfileRef.current==='lesson_eye_level'){
          if(c&&rendererRef.current)syncLessonSurface(rendererRef.current,camera,c);
          return;
        }
        applyCameraFraming(camera, c?.clientWidth || 340, c?.clientHeight || 300, snapDistance);
      },
      [applyCameraFraming,syncLessonSurface],
    );

    const [webglError, setWebglError] = useState<string | null>(null);
    const [overlay, setOverlay] = useState<OverlayUIState>(() => {
      const snap = resolveCueSnapshot(plan, 0);
      return { cue: snap.cue, token: snap.token, nmm: snap.nmm, poseSource: snap.poseSource };
    });

    planRef.current = plan;
    isPlayingRef.current = isPlaying;
    rateRef.current = playbackRate;
    showMotionTrailsRef.current = showMotionTrails;
    handClarityModeRef.current = handClarityMode;
    exportModeRef.current = exportMode;
    presentationRef.current = presentation;
    cameraProfileRef.current = cameraProfile;
    onTimeUpdateRef.current = onTimeUpdate;
    onEndedRef.current = onEnded;
    onAvatarInfoChangeRef.current = onAvatarInfoChange;
    onReadyChangeRef.current = onReadyChange;

    const syncOverlay = useCallback((p: CaptionPlan, t: number, force = false, flushNow = false) => {
      const snap = resolveCueSnapshot(p, t);
      const key = `${snap.cue?.id ?? ''}|${snap.token?.gloss ?? ''}|${snap.token?.start_sec ?? ''}|${snap.nmm}|${snap.poseSource}`;
      if (force || key !== lastOverlayKeyRef.current) {
        lastOverlayKeyRef.current = key;
        const applyState = () =>
          setOverlay({ cue: snap.cue, token: snap.token, nmm: snap.nmm, poseSource: snap.poseSource });
        if (flushNow) {
          flushSync(applyState);
        } else {
          applyState();
        }
      }
    }, []);

    const renderSceneAtTime = useCallback(
      (timeSec: number, deltaSec = 1 / 30, snap = false, forceOverlay = false, flushOverlay = false) => {
        const renderer = rendererRef.current;
        const scene = sceneRef.current;
        const camera = cameraRef.current;
        const rig = rigRef.current;
        const activePlan = planRef.current;

        currentTimeRef.current = timeSec;
        const { pose } = sampleFrame(activePlan.frames, timeSec);
        const cueSnap = resolveCueSnapshot(activePlan, timeSec);

        let lessonSafe=true,lessonResampled=false;
        const lesson=cameraProfileRef.current==='lesson_eye_level';
        // Reading two client dimensions is bounded; GPU backing allocation
        // and plan/aspect refit occur only on an actual geometry change.
        if(lesson&&renderer&&camera&&containerRef.current)syncLessonSurface(renderer,camera,containerRef.current);
        if (rig) {
          if(lesson&&camera){
            try{
              if(lessonRigRef.current?.rig!==rig){
                lessonRigRef.current={rig,basis:lessonBasis(rig,envelopeRef.current)};
                lessonAttemptRef.current=null;lessonPlanRef.current=null;lessonFitRef.current=null;
              }
              const basis=lessonRigRef.current.basis;
              if(!basis)lessonSafe=false;
              else if(lessonAttemptRef.current?.rig!==rig||lessonAttemptRef.current.plan!==activePlan){
                lessonResampled=true;lessonAttemptRef.current={rig,plan:activePlan};
                lessonPlanRef.current=sampleLessonPlan(rig,activePlan,basis);lessonFitRef.current=null;
              }
              if(!lessonPlanRef.current)lessonSafe=false;
            }catch{lessonSafe=false;lessonResampled=true;lessonPlanRef.current=null;lessonFitRef.current=null;}
          }
          // Restore current pose by snapping once after off-screen preflight;
          // never smooth from a future sampled pose.
          const poseSnap=snap||lessonResampled;
          applyPoseToRig(rig, pose, { snap:poseSnap, smoothing: poseSnap ? 1 : 0.42, nmm: cueSnap.nmm });
          rig.update(Math.max(0.001, Math.min(0.1, deltaSec)));
          rig.root.updateMatrixWorld(true);

          if(camera&&lesson){
            const basis=lessonRigRef.current?.basis,support=lessonPlanRef.current,size=lessonSizeRef.current;
            const aspect=size.width/Math.max(1,size.height);
            if(lessonSafe&&basis&&support){
              if(lessonFitRef.current?.support!==support||lessonFitRef.current.aspect!==aspect){
                lessonFitRef.current={support,aspect,fit:fitLessonCamera(support.points,basis.anchor,aspect)};
              }
              const current=lessonGuardSupport(rig,basis),cached=lessonFitRef.current;
              const next=cached?.fit&&current?expandLessonCamera(current.points,basis.anchor,cached.fit):null;
              const metrics=next&&current?projectLessonSupport(current.points,basis.anchor,next):null;
              if(next&&metrics?.safe&&current&&cached){
                cached.fit=next;
                camera.aspect=aspect;camera.fov=LESSON_FOV;
                camera.position.set(basis.anchor.x,basis.anchor.eyeY,basis.anchor.z+next.distance);
                camera.lookAt(basis.anchor.x,next.lookY,basis.anchor.z);
                camera.updateProjectionMatrix();camera.updateMatrixWorld(true);
                lessonMetricsRef.current={...metrics,tracked:current.tracked,profile:'lesson_eye_level',supportCount:current.points.length,
                  preflightSamples:support.samples,anchorSource:basis.anchor.source,eyeY:basis.anchor.eyeY,cameraY:camera.position.y,
                  lookY:next.lookY,distance:next.distance,aspect,width:size.width,height:size.height,fov:camera.fov};
              }else lessonSafe=false;
            }else lessonSafe=false;
            if(!lessonSafe)lessonMetricsRef.current=undefined;
          } else if (camera) {
            const env = envelopeRef.current;
            const requiredDist = computeRequiredGuardDistance(rig, camera, env);
            const curDist = currentDistanceRef.current;
            let nextDist: number;
            if (snap) {
              nextDist = Math.max(baseDistanceRef.current, requiredDist);
            } else if (presentationRef.current === "educator") {
              // Stable framing in a lesson: expand only if necessary, never chase hands inward.
              nextDist = Math.max(curDist, requiredDist, baseDistanceRef.current);
            } else if (requiredDist > curDist) {
              // Fast damped zoom-out so hands stay comfortably inside the box border.
              const outAlpha = 1 - Math.exp(-16 * Math.max(0.008, deltaSec));
              nextDist = lerp(curDist, requiredDist, outAlpha);
            } else {
              // Gracefully relax back toward idle envelope distance when hands return inward.
              const inAlpha = 1 - Math.exp(-2.4 * Math.max(0.008, deltaSec));
              nextDist = lerp(curDist, Math.max(baseDistanceRef.current, requiredDist), inAlpha);
            }
            positionCamera(camera, env, nextDist);
            nextDist = verifyAndClampCameraNdc(rig, camera, env, nextDist);
            currentDistanceRef.current = nextDist;
          }

          updateTrails(rig, camera, timeSec, snap);
        }

        let rendered = false;
        if(lesson&&!lessonSafe){
          if(!lessonErrorRef.current){
            lessonErrorRef.current='Educator framing unsafe: captions only.';
            rigReadyRef.current=false;onReadyChangeRef.current?.(false,lessonErrorRef.current);
          }
          // No stale visible motion frame at an unsafe aspect/pose.
          try{renderer?.clear();}catch{/* WebGL context error handled separately */}
        } else if (renderer && scene && camera && rig) {
          try {
            if (renderer.getContext().isContextLost()) throw new Error('WebGL context lost.');
            renderer.render(scene, camera);
            rendered = true;
            if(lesson&&lessonErrorRef.current){
              lessonErrorRef.current=null;
              rigReadyRef.current=selectionSettledRef.current&&!avatarErrorRef.current&&!webglErrorRef.current;
              onReadyChangeRef.current?.(rigReadyRef.current,webglErrorRef.current);
            }
          } catch (err) {
            const message = err instanceof Error ? err.message : 'WebGL render failed.';
            webglErrorRef.current = message; setWebglError(message);
            rigReadyRef.current = false; onReadyChangeRef.current?.(false, message);
          }
        }
        syncOverlay(activePlan, timeSec, forceOverlay, flushOverlay);
        return rendered;
      },
      [
        computeRequiredGuardDistance,
        currentTimeRef,
        positionCamera,
        syncOverlay,
        syncLessonSurface,
        updateTrails,
        verifyAndClampCameraNdc,
      ],
    );

    const getStateSnapshot = useCallback((): ISLExportState => {
      const p = planRef.current;
      const t = currentTimeRef.current;
      const snap = resolveCueSnapshot(p, t);
      const rig = rigRef.current;
      const camera = cameraRef.current;
      let framing: ISLExportState['framing'];
      if(cameraProfileRef.current==='lesson_eye_level'){
        framing=lessonMetricsRef.current;
      }else if (presentationRef.current === "educator" && rig && camera) {
        let maxAbsNdc=0, tracked=0;
        for (const {bone} of EDUCATOR_GUARD_BONES) {
          const node=rig.getBoneNode(bone); if(!node)continue;
          node.getWorldPosition(_tmpPt); _tmpProj.copy(_tmpPt).project(camera);
          maxAbsNdc=Math.max(maxAbsNdc,Math.abs(_tmpProj.x),Math.abs(_tmpProj.y)); tracked++;
        }
        const head=rig.getBoneNode('head'); if(head){head.getWorldPosition(_tmpPt);_tmpPt.y+=envelopeRef.current.crownOffset;_tmpProj.copy(_tmpPt).project(camera);maxAbsNdc=Math.max(maxAbsNdc,Math.abs(_tmpProj.x),Math.abs(_tmpProj.y));tracked++;}
        framing={maxAbsNdc,tracked};
      }
      return {
        framing,
        ready: rigReadyRef.current && !webglErrorRef.current && !avatarErrorRef.current && !lessonErrorRef.current,
        timeSec: t,
        durationSec: p.duration_sec,
        fps: p.fps,
        cueId: snap.cue?.id ?? null,
        activeGloss: snap.token?.gloss ?? null,
        avatarMode: rig?.mode ?? 'builtin',
        avatarName: rig?.name ?? 'Studio Preview Signer (Built-in)',
        avatarError: avatarErrorRef.current,
        renderError: webglErrorRef.current ?? lessonErrorRef.current,
        sourceLanguage: p.source_language,
        planVersion: p.version,
        translationBackend: p.translation_backend,
        exportMode,
      };
    }, [currentTimeRef, exportMode]);

    useImperativeHandle(
      ref,
      () => ({
        renderTimeExact(timeSec: number, snap = true) {
          const clamped = Math.max(0, Math.min(planRef.current.duration_sec, timeSec));
          renderSceneAtTime(clamped, 1 / Math.max(1, planRef.current.fps), snap, true, snap);
        },
        getStateSnapshot,
        isRigReady: () => rigReadyRef.current,
      }),
      [getStateSnapshot, renderSceneAtTime],
    );

    // Initialize transparent Three.js studio scene once.
    useEffect(() => {
      const container = containerRef.current;
      const canvas = canvasRef.current;
      if (!container || !canvas) return;

      rigReadyRef.current = false; selectionSettledRef.current = false; avatarErrorRef.current = null;
      lessonRigRef.current=null;lessonAttemptRef.current=null;lessonPlanRef.current=null;lessonFitRef.current=null;lessonMetricsRef.current=undefined;lessonErrorRef.current=null;
      lessonSizeRef.current={width:0,height:0};
      onReadyChangeRef.current?.(false);
      let renderer: THREE.WebGLRenderer;
      try {
        renderer = new THREE.WebGLRenderer({
          canvas,
          alpha: true,
          antialias: true,
          premultipliedAlpha: false,
          powerPreference: 'high-performance',
        });
      } catch (err) {
        const message = err instanceof Error ? err.message : 'WebGL initialization failed.';
        webglErrorRef.current = message;
        setWebglError(message);
        onReadyChangeRef.current?.(false, message);
        return;
      }

      webglErrorRef.current = null; setWebglError(null);
      renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
      renderer.setClearColor(0x000000, 0);
      renderer.outputColorSpace = THREE.SRGBColorSpace;
      renderer.toneMapping = THREE.ACESFilmicToneMapping;

      const scene = new THREE.Scene();

      const camera = new THREE.PerspectiveCamera(presentationRef.current === "educator" ? 38 : 32, 1, 0.08, 30);
      camera.position.set(
        BUILTIN_FRAMING.center.x,
        BUILTIN_FRAMING.center.y + CAMERA_Y_OFFSET,
        BUILTIN_FRAMING.center.z + BUILTIN_FRAMING.distance,
      );
      camera.lookAt(BUILTIN_FRAMING.center);

      // Studio lighting engineered for razor-sharp hand, knuckle, and finger legibility on dark/transparent outputs.
      const hemi = new THREE.HemisphereLight(0xf8fafc, 0x243040, 1.02);
      scene.add(hemi);

      const keyLight = new THREE.DirectionalLight(0xfff4e2, 2.25);
      keyLight.position.set(1.55, 2.35, 2.55);
      scene.add(keyLight);

      const fillLight = new THREE.DirectionalLight(0xbfd9fb, 0.92);
      fillLight.position.set(-2.1, 1.4, 1.85);
      scene.add(fillLight);

      // Dedicated front-rim raking light carves individual knuckles, thumbs, and curled fingers cleanly.
      const frontRimLight = new THREE.DirectionalLight(0xfff6ea, 0.95);
      frontRimLight.position.set(1.95, 0.42, 1.05);
      scene.add(frontRimLight);

      // Soft neutral back-rim separation light (no neon cyan hair hotspot on dark hair).
      const backRimLight = new THREE.DirectionalLight(0xe8edf5, 1.15);
      backRimLight.position.set(-0.65, 2.0, -2.15);
      scene.add(backRimLight);

      const lights: StudioLights = {
        hemi,
        key: keyLight,
        fill: fillLight,
        frontRim: frontRimLight,
        backRim: backRimLight,
      };
      lightsRef.current = lights;
      applyLightingPreset(renderer, lights, handClarityModeRef.current);

      // Camera-facing ribbon motion trails for wrists & index fingertips (smooth alpha fade, zero black fringes).
      const trails: MotionTrail[] = [
        createMotionTrail('rightIndexDistal', 'rightHand', 0x2dd4bf, 0.94, 52, 0.0095),
        createMotionTrail('rightHand', 'rightLowerArm', 0x5eead4, 0.62, 40, 0.0072),
        createMotionTrail('leftIndexDistal', 'leftHand', 0x38bdf8, 0.92, 52, 0.0092),
        createMotionTrail('leftHand', 'leftLowerArm', 0x7dd3fc, 0.58, 40, 0.0068),
      ];
      for (const trail of trails) {
        scene.add(trail.mesh);
      }
      trailsRef.current = trails;

      const builtIn = createBuiltInSigner({educator: presentationRef.current === "educator"});
      scene.add(builtIn.root);
      rigRef.current = builtIn;
      envelopeRef.current = computeSigningEnvelopeFromRig(builtIn, exportModeRef.current);
      // Provisional built-in rig is visible, but cannot authorize capture.
      onAvatarInfoChangeRef.current?.({ mode: 'builtin', name: builtIn.name, error: null });

      rendererRef.current = renderer;
      sceneRef.current = scene;
      cameraRef.current = camera;

      const updateSize = () => {
        if(cameraProfileRef.current==='lesson_eye_level'){
          if(!syncLessonSurface(renderer,camera,container))return;
        }else{
          const w = Math.max(160, container.clientWidth);
          const h = Math.max(160, container.clientHeight);
          renderer.setSize(w, h, false);
          applyCameraFraming(camera, w, h, true);
        }
        renderSceneAtTime(currentTimeRef.current, 1 / 30, true, false);
      };

      updateSize();
      const ro = new ResizeObserver(updateSize);
      ro.observe(container);

      const contextLost = (event: Event) => {
        event.preventDefault(); webglErrorRef.current = 'WebGL context lost.';
        setWebglError(webglErrorRef.current); rigReadyRef.current = false; onReadyChangeRef.current?.(false, webglErrorRef.current);
      };
      const contextRestored = () => {
        webglErrorRef.current = null; setWebglError(null);
        const rendered = renderSceneAtTime(currentTimeRef.current, 1 / 30, true, false);
        rigReadyRef.current = rendered && selectionSettledRef.current && !avatarErrorRef.current;
        onReadyChangeRef.current?.(rigReadyRef.current, webglErrorRef.current ?? lessonErrorRef.current);
      };
      canvas.addEventListener('webglcontextlost', contextLost);
      canvas.addEventListener('webglcontextrestored', contextRestored);
      return () => {
        ro.disconnect();
        canvas.removeEventListener('webglcontextlost', contextLost);
        canvas.removeEventListener('webglcontextrestored', contextRestored);
        rigReadyRef.current = false; selectionSettledRef.current = false; onReadyChangeRef.current?.(false);
        for (const trail of trailsRef.current) {
          scene.remove(trail.mesh);
          trail.geometry.dispose();
          trail.material.dispose();
        }
        trailsRef.current = [];
        lightsRef.current = null;
        if (rigRef.current) {
          scene.remove(rigRef.current.root);
          rigRef.current.dispose();
          rigRef.current = null;
        }
        renderer.dispose();
        rendererRef.current = null;
        sceneRef.current = null;
        cameraRef.current = null;
      };
    }, [applyCameraFraming, currentTimeRef, renderSceneAtTime,syncLessonSurface]);

    // Update hand-clarity lighting, shirt tint & motion-trail visibility live without recreating the WebGL scene.
    useEffect(() => {
      const renderer = rendererRef.current;
      const lights = lightsRef.current;
      const scene = sceneRef.current;
      const camera = cameraRef.current;
      if (!renderer || !lights || !scene || !camera) return;
      applyLightingPreset(renderer, lights, handClarityMode);
      rigRef.current?.setHandClarity?.(handClarityMode);
      if(cameraProfileRef.current!=='lesson_eye_level'||!lessonErrorRef.current)renderer.render(scene, camera);
    }, [handClarityMode]);

    // Refresh portrait export headroom & framing if exportMode changes after mount.
    useEffect(() => {
      const rig = rigRef.current;
      const camera = cameraRef.current;
      if (!rig || !camera) return;
      refreshRigEnvelope(rig, camera, true);
      renderSceneAtTime(currentTimeRef.current, 1 / 30, true, false);
    }, [currentTimeRef, exportMode, refreshRigEnvelope, renderSceneAtTime]);

    useEffect(() => {
      if (!showMotionTrails) {
        clearAllTrails();
        const renderer = rendererRef.current;
        const scene = sceneRef.current;
        const camera = cameraRef.current;
        if (renderer && scene && camera && (cameraProfileRef.current!=='lesson_eye_level'||!lessonErrorRef.current)) {
          renderer.render(scene, camera);
        }
      }
    }, [clearAllTrails, showMotionTrails]);

    // Handle seamless hot-swap between defaultAvatarUrl, user-dropped .vrm file, and built-in studio signer.
    useEffect(() => {
      const scene = sceneRef.current;
      const camera = cameraRef.current;
      if (!scene || !camera) return;

      let cancelled = false;
      const selectionAbort=new AbortController();
      selectionSettledRef.current = false; rigReadyRef.current = false; avatarErrorRef.current = null;
      onReadyChangeRef.current?.(false);
      const commitRenderedRig = (nextRig: HumanoidRigAdapter, info: { mode: 'builtin' | 'vrm'; name: string; vrmVersion?: string; error: string | null }) => {
        if (cancelled) { nextRig.dispose(); return; }
        if (rigRef.current !== nextRig) {
          if (rigRef.current) { scene.remove(rigRef.current.root); rigRef.current.dispose(); }
          clearAllTrails(); nextRig.setHandClarity?.(handClarityModeRef.current);
          scene.add(nextRig.root); rigRef.current = nextRig; refreshRigEnvelope(nextRig, camera, true);
        }
        avatarErrorRef.current = info.error;
        const rendered = renderSceneAtTime(currentTimeRef.current, 1 / 30, true, true);
        selectionSettledRef.current = true;
        rigReadyRef.current = rendered && !info.error && !webglErrorRef.current;
        onAvatarInfoChangeRef.current?.(info); onReadyChangeRef.current?.(rigReadyRef.current, webglErrorRef.current ?? lessonErrorRef.current);
      };
      const applyBuiltInFallback = (errorMessage: string | null) => {
        const builtIn = rigRef.current?.mode === 'builtin' ? rigRef.current : createBuiltInSigner({educator: presentationRef.current === "educator"});
        commitRenderedRig(builtIn, { mode: 'builtin', name: builtIn.name, error: errorMessage });
      };
      const selected = vrmFile ? loadVRMAvatarFromFile(vrmFile,selectionAbort.signal) : defaultAvatarUrl ? loadVRMAvatarFromUrl(defaultAvatarUrl,selectionAbort.signal) : null;
      if (!selected) applyBuiltInFallback(null);
      else selected.then((loaded) => {
        if (cancelled) { loaded.adapter.dispose(); return; }
        commitRenderedRig(loaded.adapter, { mode: 'vrm', name: vrmFile?.name ?? loaded.adapter.name, vrmVersion: loaded.vrmVersion, error: null });
      }).catch((err: unknown) => {
        if (cancelled) return;
        applyBuiltInFallback(err instanceof Error ? err.message : 'Could not load selected local VRM.');
      });

      return () => {
        cancelled = true;selectionAbort.abort();
      };
    }, [clearAllTrails, currentTimeRef, defaultAvatarUrl, refreshRigEnvelope, renderSceneAtTime, vrmFile]);

    // Immediately re-render & clear stale motion trails when the plan changes.
    useEffect(() => {
      clearAllTrails();
      renderSceneAtTime(currentTimeRef.current, 1 / Math.max(1, plan.fps), true, true);
    }, [clearAllTrails, currentTimeRef, plan, renderSceneAtTime]);

    // Playback clock:
    //  - Export mode (?export=1): internal clock stays paused so Playwright controls every exact frame.
    //  - Uploaded base <video>: locks strictly to requestVideoFrameCallback (metadata.mediaTime).
    //  - No video: smooth performance.now() delta clock.
    useEffect(() => {
      if (exportMode || !isPlaying) return;

      const rvfcVideo = videoElement as
        | (HTMLVideoElement & {
            requestVideoFrameCallback?: (cb: (now: number, meta: { mediaTime: number }) => void) => number;
            cancelVideoFrameCallback?: (handle: number) => void;
          })
        | null;

      if (presentationRef.current === 'educator' && videoElement) {
        // Read actual media time, including buffering and speed; this keeps the signer
        // synchronized even when the learner selects focus and the video is hidden.
        let handle=0, previous=-1;
        const tick=()=>{
          if(!isPlayingRef.current)return;
          const actual=videoElement.currentTime;
          if(actual !== previous && Number.isFinite(actual)) {
            const delta=previous<0 ? 1/30 : Math.max(.001,Math.min(.1,actual-previous));
            previous=actual;
            renderSceneAtTime(Math.min(planRef.current.duration_sec,actual),delta,false,false);
            onTimeUpdateRef.current(actual);
          }
          handle=requestAnimationFrame(tick);
        };
        handle=requestAnimationFrame(tick);
        return ()=>cancelAnimationFrame(handle);
      }

      if (rvfcVideo && typeof rvfcVideo.requestVideoFrameCallback === 'function') {
        let active = true;
        let handle = 0;
        let lastMedia = rvfcVideo.currentTime;

        const onVideoFrame = (_now: number, metadata: { mediaTime: number }) => {
          if (!active) return;
          const mt = Math.min(planRef.current.duration_sec, metadata.mediaTime);
          const dt = Math.max(0.001, Math.min(0.1, mt - lastMedia));
          lastMedia = mt;
          renderSceneAtTime(mt, dt, false, false);
          onTimeUpdateRef.current(mt);
          handle = rvfcVideo.requestVideoFrameCallback!(onVideoFrame);
        };

        handle = rvfcVideo.requestVideoFrameCallback(onVideoFrame);
        return () => {
          active = false;
          rvfcVideo.cancelVideoFrameCallback?.(handle);
        };
      }

      let rafId = 0;
      let lastTs = performance.now();
      let lastUiEmit = 0;

      const tick = (now: number) => {
        if (!isPlayingRef.current) return;
        const dt = Math.min(0.08, (now - lastTs) / 1000);
        lastTs = now;

        let next = currentTimeRef.current + dt * rateRef.current;
        const dur = planRef.current.duration_sec;
        if (next >= dur) {
          next = dur;
          renderSceneAtTime(next, dt, false, true);
          onTimeUpdateRef.current(next);
          onEndedRef.current();
          return;
        }

        renderSceneAtTime(next, dt, false, false);
        if (now - lastUiEmit > 45) {
          lastUiEmit = now;
          onTimeUpdateRef.current(next);
        }
        rafId = requestAnimationFrame(tick);
      };

      rafId = requestAnimationFrame(tick);
      return () => cancelAnimationFrame(rafId);
    }, [exportMode, isPlaying, videoElement, currentTimeRef, renderSceneAtTime]);

    const nmmMeta = NMM_LABELS[overlay.nmm];
    // Legacy neural plans explicitly warned that their lexicon label was schema
    // compatibility only. Recognize them as generated without mutating old files.
    const legacyNeural = plan.warnings.some((warning) =>
      typeof warning === 'string' && warning.includes('Frames exported from decoded L3 neural pose sequence'));
    const isNeural = overlay.token?.pose_origin === 'neural_generated' ||
      (legacyNeural && overlay.poseSource === 'lexicon');
    const sourceMeta = overlay.cue && !overlay.token
      ? { text: 'Signing unavailable · Text only', isLexicon: false }
      : isNeural
        ? { text: 'Neural preview · Unvalidated', isLexicon: false }
        : poseSourceLabel(overlay.poseSource);

    return (
      <div
        className={[
          'isl-caption-box',
          `isl-caption-box--${boxSize.toLowerCase()}`,
          exportMode ? 'isl-caption-box--export' : '',
          presentation === 'educator' ? 'isl-caption-box--educator' : '',
        ]
          .filter(Boolean)
          .join(' ')}
        data-export-mode={exportMode ? '1' : '0'}
        data-cue-id={overlay.cue?.id ?? ''}
        data-active-gloss={overlay.token?.gloss ?? ''}
        data-nmm={overlay.nmm}
        aria-label="Indian Sign Language caption box"
      >
        {/* Top subtle status row (kept minimal & clean in export mode) */}
        {(presentation !== "educator" || (showNmm && overlay.token && overlay.nmm !== "neutral" && overlay.poseSource !== "fingerspell_placeholder")) && <div className="isl-box-header">
          {presentation !== "educator" && <span
            className={`isl-honesty-badge ${sourceMeta.isLexicon ? 'isl-honesty-badge--lexicon' : 'isl-honesty-badge--baseline'}`}
          >
            {sourceMeta.text}
          </span>}
          {showNmm && overlay.token && overlay.poseSource !== 'fingerspell_placeholder' && overlay.nmm !== 'neutral' && (
            <span className={`isl-nmm-badge isl-nmm-badge--${nmmMeta.tone}`}>
              {nmmMeta.badge} · {nmmMeta.cue}
            </span>
          )}
        </div>}

        {/* Transparent WebGL signer canvas */}
        <div className="isl-canvas-wrap" ref={containerRef}>
          {webglError ? (
            <div className="isl-webgl-fallback" role="alert">
              WebGL unavailable: {webglError}
            </div>
          ) : (
            <canvas ref={canvasRef} className="isl-canvas" />
          )}
        </div>

        {/* Caption + Active ISL Gloss bar */}
        {(presentation !== "educator" || (showGloss && overlay.token)) && <div className="isl-subtitle-strip">
          {showGloss && overlay.token && (
            <div className="isl-gloss-row">
              <span className="isl-gloss-label">ISL GLOSS</span>
              <span
                className={`isl-gloss-pill isl-gloss-pill--${overlay.token.token_type}`}
              >
                {overlay.token.gloss}
              </span>
              {overlay.cue && overlay.cue.gloss_tokens.length > 1 && (
                <div className="isl-gloss-sequence" aria-hidden="true">
                  {overlay.cue.gloss_tokens.map((gt, idx) => (
                    <span
                      key={`${gt.gloss}-${idx}`}
                      className={`isl-gloss-mini ${gt.start_sec === overlay.token?.start_sec && gt.gloss === overlay.token?.gloss ? 'is-active' : ''}`}
                    >
                      {gt.gloss}
                    </span>
                  ))}
                </div>
              )}
            </div>
          )}

          {presentation !== "educator" && <p className="isl-subtitle-text" lang={plan.source_language.slice(0, 2)}>
            {overlay.cue ? overlay.cue.source_text : 'Ready — press Play to preview ISL caption box'}
          </p>}

          {presentation !== 'educator' && overlay.cue?.english_text && plan.source_language !== 'eng_Latn' && (
            <p className="isl-subtitle-pivot">{overlay.cue.english_text}</p>
          )}
        </div>}
      </div>
    );
  },
);

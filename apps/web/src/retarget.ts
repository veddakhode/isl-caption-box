import * as THREE from 'three';
import type { VRM, VRMHumanBoneName } from '@pixiv/three-vrm';
import type { FacePose, FingerCurls, HandLandmarks, NMMTag, PoseData, Vec3 } from './types.ts';

/**
 * Unified humanoid rig interface shared by both the built-in articulated
 * Three.js preview signer and any user-dropped VRM 0.x / 1.0 avatar.
 *
 * CRITICAL: For VRM avatars, getNormalizedBoneNode(name) is always used —
 * writing to raw bones gets overwritten by vrm.update(dt).
 */
export interface HumanoidRigAdapter {
  readonly mode: 'builtin' | 'vrm';
  readonly name: string;
  readonly root: THREE.Object3D;
  getBoneNode(name: VRMHumanBoneName): THREE.Object3D | null;
  hasExpression?(name: string): boolean;
  setExpression(name: string, value: number): void;
  resetExpressions(): void;
  setHandClarity?(enabled: boolean): void;
  update(deltaSec: number): void;
  dispose(): void;
}

const FINGER_KEYS = ['thumb', 'index', 'middle', 'ring', 'pinky'] as const;

const VRM_FINGER_CHAINS: Record<
  'left' | 'right',
  Record<(typeof FINGER_KEYS)[number], readonly [VRMHumanBoneName, VRMHumanBoneName, VRMHumanBoneName]>
> = {
  left: {
    thumb: ['leftThumbMetacarpal', 'leftThumbProximal', 'leftThumbDistal'],
    index: ['leftIndexProximal', 'leftIndexIntermediate', 'leftIndexDistal'],
    middle: ['leftMiddleProximal', 'leftMiddleIntermediate', 'leftMiddleDistal'],
    ring: ['leftRingProximal', 'leftRingIntermediate', 'leftRingDistal'],
    pinky: ['leftLittleProximal', 'leftLittleIntermediate', 'leftLittleDistal'],
  },
  right: {
    thumb: ['rightThumbMetacarpal', 'rightThumbProximal', 'rightThumbDistal'],
    index: ['rightIndexProximal', 'rightIndexIntermediate', 'rightIndexDistal'],
    middle: ['rightMiddleProximal', 'rightMiddleIntermediate', 'rightMiddleDistal'],
    ring: ['rightRingProximal', 'rightRingIntermediate', 'rightRingDistal'],
    pinky: ['rightLittleProximal', 'rightLittleIntermediate', 'rightLittleDistal'],
  },
};

/** Anatomical finger curl limits in radians [proximal/mcp, intermediate/pip, distal/dip]. */
const FINGER_CURL_MAX: Record<(typeof FINGER_KEYS)[number], readonly [number, number, number]> = {
  thumb: [0.58, 0.72, 0.65],
  index: [1.38, 1.52, 1.05],
  middle: [1.42, 1.55, 1.08],
  ring: [1.4, 1.52, 1.05],
  pinky: [1.36, 1.48, 1.02],
};

/** Spread offset per finger relative to palm center (positive = toward pinky on left hand). */
const FINGER_SPREAD_SIGN: Record<(typeof FINGER_KEYS)[number], number> = {
  thumb: -0.45,
  index: -0.22,
  middle: -0.02,
  ring: 0.16,
  pinky: 0.3,
};

/** MediaPipe 21-landmark joint indices for each finger chain [parent, a, b, c]. */
const MP_FINGER_CHAINS: Record<(typeof FINGER_KEYS)[number], readonly [number, number, number, number]> = {
  thumb: [1, 2, 3, 4],
  index: [0, 5, 6, 7],
  middle: [0, 9, 10, 11],
  ring: [0, 13, 14, 15],
  pinky: [0, 17, 18, 19],
};

const MP_FINGER_TIP_CHAINS: Record<(typeof FINGER_KEYS)[number], readonly [number, number, number, number]> = {
  thumb: [0, 1, 2, 3],
  index: [5, 6, 7, 8],
  middle: [9, 10, 11, 12],
  ring: [13, 14, 15, 16],
  pinky: [17, 18, 19, 20],
};

// Reusable math temporaries to avoid per-frame allocations in the 30/60fps loop.
const _euler = new THREE.Euler(0, 0, 0, 'XYZ');
const _qA = new THREE.Quaternion();
const _qB = new THREE.Quaternion();
const _qC = new THREE.Quaternion();
const _qBase = new THREE.Quaternion();
const _qDelta = new THREE.Quaternion();
const _vA = new THREE.Vector3();
const _vB = new THREE.Vector3();
const _vC = new THREE.Vector3();
const _vD = new THREE.Vector3();
const _vE = new THREE.Vector3();
const _vF = new THREE.Vector3();
const _xAxis = new THREE.Vector3(1, 0, 0);
const _yAxis = new THREE.Vector3(0, 1, 0);
const _zAxis = new THREE.Vector3(0, 0, 1);

function clamp(v: number, min: number, max: number): number {
  return Math.max(min, Math.min(max, v));
}

/**
 * C1-smooth envelope clamp: identity inside [min + knee, max - knee],
 * asymptotically curves toward [min, max] via tanh near the boundaries so
 * broadcast-interpreter arms never hit robotic hard stops or fling out of frame.
 */
function softClamp(v: number, min: number, max: number, knee = 0.1): number {
  const safeKnee = Math.min(knee, (max - min) * 0.45);
  if (safeKnee <= 1e-5) return clamp(v, min, max);
  if (v > max - safeKnee) {
    return max - safeKnee + safeKnee * Math.tanh((v - (max - safeKnee)) / safeKnee);
  }
  if (v < min + safeKnee) {
    return min + safeKnee - safeKnee * Math.tanh((min + safeKnee - v) / safeKnee);
  }
  return v;
}

const _clampedSpine: Vec3 = [0, 0, 0];
const _clampedLShoulder: Vec3 = [0, 0, 0];
const _clampedRShoulder: Vec3 = [0, 0, 0];
const _clampedLElbow: Vec3 = [0, 0, 0];
const _clampedRElbow: Vec3 = [0, 0, 0];

/** Softly constrains shoulder/elbow/spine deltas inside a natural chest-to-forehead signing envelope. */
function softClampVec3(src: Vec3, out: Vec3, bounds: readonly [readonly [number, number, number], readonly [number, number, number], readonly [number, number, number]]): Vec3 {
  out[0] = softClamp(src[0], bounds[0][0], bounds[0][1], bounds[0][2]);
  out[1] = softClamp(src[1], bounds[1][0], bounds[1][1], bounds[1][2]);
  out[2] = softClamp(src[2], bounds[2][0], bounds[2][1], bounds[2][2]);
  return out;
}

// Broadcast-interpreter signing envelope bounds [min, max, softKnee] in radians relative to base pose.
// Keeps elbows and forearms inside natural chest-to-forehead signing space without clipping sideways.
const ENVELOPE_SPINE = [
  [-0.18, 0.2, 0.06],
  [-0.24, 0.24, 0.08],
  [-0.16, 0.16, 0.05],
] as const;
const ENVELOPE_LEFT_UPPER_ARM = [
  [-0.78, 0.26, 0.14],
  [-0.38, 0.18, 0.1],
  [-0.18, 0.42, 0.1],
] as const;
const ENVELOPE_RIGHT_UPPER_ARM = [
  [-0.78, 0.26, 0.14],
  [-0.18, 0.38, 0.1],
  [-0.42, 0.18, 0.1],
] as const;
const ENVELOPE_LEFT_LOWER_ARM = [
  [-0.28, 0.3, 0.08],
  [-0.36, 0.56, 0.1],
  [-0.26, 0.32, 0.08],
] as const;
const ENVELOPE_RIGHT_LOWER_ARM = [
  [-0.28, 0.3, 0.08],
  [-0.56, 0.36, 0.1],
  [-0.32, 0.26, 0.08],
] as const;

function makeYXZ(x: number, y: number, z: number, target: THREE.Quaternion): THREE.Quaternion {
  _qA.setFromAxisAngle(_zAxis, z);
  _qB.setFromAxisAngle(_xAxis, x);
  _qC.setFromAxisAngle(_yAxis, y);
  return target.copy(_qC).multiply(_qB).multiply(_qA);
}

/**
 * Wraps a loaded @pixiv/three-vrm VRM instance into HumanoidRigAdapter.
 * Always addresses normalized bones so vrm.update(dt) preserves our pose.
 */
export function createVRMHumanoidAdapter(
  vrm: VRM,
  displayName: string,
  options: { setHandClarity?: (enabled: boolean) => void; disposeExtra?: () => void } = {},
): HumanoidRigAdapter {
  const manager = vrm.expressionManager;

  const hasExpr = (name: string): boolean => Boolean(manager?.getExpression(name));

  const setExpr = (name: string, value: number) => {
    if (!manager) return;
    const v = clamp(value, 0, 1);
    // Support both VRM 1.0 preset names and ARKit 52 blendshape names gracefully.
    if (manager.getExpression(name)) {
      manager.setValue(name, v);
    }
  };

  return {
    mode: 'vrm',
    name: displayName,
    root: vrm.scene,
    getBoneNode(name: VRMHumanBoneName): THREE.Object3D | null {
      return vrm.humanoid.getNormalizedBoneNode(name);
    },
    hasExpression: hasExpr,
    setExpression: setExpr,
    setHandClarity: options.setHandClarity,
    resetExpressions() {
      if (!manager) return;
      const names = [
        'happy',
        'angry',
        'sad',
        'relaxed',
        'surprised',
        'blink',
        'blinkLeft',
        'blinkRight',
        'aa',
        'ih',
        'ou',
        'ee',
        'oh',
        'browInnerUp',
        'browDownLeft',
        'browDownRight',
        'browOuterUpLeft',
        'browOuterUpRight',
        'eyeWideLeft',
        'eyeWideRight',
        'eyeSquintLeft',
        'eyeSquintRight',
        'jawOpen',
        'mouthClose',
        'mouthSmileLeft',
        'mouthSmileRight',
        'mouthFrownLeft',
        'mouthFrownRight',
        'mouthPressLeft',
        'mouthPressRight',
        'mouthPucker',
        'mouthFunnel',
        'eyeBlinkLeft',
        'eyeBlinkRight',
      ];
      for (const n of names) {
        if (manager.getExpression(n)) {
          manager.setValue(n, 0);
        }
      }
    },
    update(deltaSec: number) {
      vrm.update(deltaSec);
    },
    dispose() {
      options.disposeExtra?.();
      const geometries = new Set<THREE.BufferGeometry>();
      const materials = new Set<THREE.Material>();
      vrm.scene.traverse((obj) => {
        const mesh = obj as THREE.Mesh;
        if (mesh.isMesh) {
          if (mesh.geometry) geometries.add(mesh.geometry);
          const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
          for (const mat of mats) {
            if (mat) materials.add(mat);
          }
        }
      });
      for (const g of geometries) g.dispose();
      for (const m of materials) m.dispose();
    },
  };
}

/** Applies a pose relative to a base rest orientation in normalized bone space. */
function applyBoneWithBase(
  rig: HumanoidRigAdapter,
  boneName: VRMHumanBoneName,
  base: THREE.Quaternion,
  delta: Vec3,
  slerpAlpha: number,
  extraPitch = 0,
  extraYaw = 0,
): void {
  const node = rig.getBoneNode(boneName);
  if (!node) return;
  _euler.set(delta[0] + extraPitch, delta[1] + extraYaw, delta[2], 'XYZ');
  _qDelta.setFromEuler(_euler);
  _qA.copy(base).multiply(_qDelta);
  if (slerpAlpha >= 0.999) {
    node.quaternion.copy(_qA);
  } else {
    node.quaternion.slerp(_qA, slerpAlpha);
  }
}

/**
 * Scalar curl + spread retargeter for all 15 phalanges of one hand.
 * Works identically on VRM 1.0 (+Z forward, left arm +X, right arm -X)
 * and the built-in articulated preview signer.
 */
function applyHandCurls(
  rig: HumanoidRigAdapter,
  side: 'left' | 'right',
  curls: FingerCurls,
  spread: number,
  slerpAlpha: number,
): void {
  const sign = side === 'left' ? -1 : 1; // Left hand fingers curl around -Z; right around +Z.
  const spreadDir = side === 'left' ? 1 : -1;
  const chains = VRM_FINGER_CHAINS[side];
  const clampedSpread = clamp(spread, 0, 1);

  for (let fi = 0; fi < FINGER_KEYS.length; fi++) {
    const key = FINGER_KEYS[fi];
    const curl = clamp(curls[fi] ?? 0.25, 0, 1);
    const [b0, b1, b2] = chains[key];
    const [m0, m1, m2] = FINGER_CURL_MAX[key];

    const spreadAngle = FINGER_SPREAD_SIGN[key] * (0.28 + clampedSpread * 0.72) * spreadDir;

    const n0 = rig.getBoneNode(b0);
    const n1 = rig.getBoneNode(b1);
    const n2 = rig.getBoneNode(b2);

    if (key === 'thumb') {
      // Thumb sits on the +Z side and opposes diagonally across the palm.
      const baseAbduct = (side === 'left' ? 1 : -1) * (0.34 - curl * 0.36);
      const yawOp = (side === 'left' ? 1 : -1) * (0.18 + curl * 0.42);
      if (n0) {
        _euler.set(-0.18 * curl, baseAbduct + yawOp * 0.5, sign * m0 * curl * 0.65, 'XYZ');
        _qA.setFromEuler(_euler);
        n0.quaternion.slerp(_qA, slerpAlpha);
      }
      if (n1) {
        _euler.set(0, yawOp * 0.35, sign * m1 * curl, 'XYZ');
        _qA.setFromEuler(_euler);
        n1.quaternion.slerp(_qA, slerpAlpha);
      }
      if (n2) {
        _euler.set(0, 0, sign * m2 * curl, 'XYZ');
        _qA.setFromEuler(_euler);
        n2.quaternion.slerp(_qA, slerpAlpha);
      }
    } else {
      if (n0) {
        _euler.set(0, spreadAngle, sign * m0 * curl, 'XYZ');
        _qA.setFromEuler(_euler);
        n0.quaternion.slerp(_qA, slerpAlpha);
      }
      if (n1) {
        _euler.set(0, 0, sign * m1 * curl, 'XYZ');
        _qA.setFromEuler(_euler);
        n1.quaternion.slerp(_qA, slerpAlpha);
      }
      if (n2) {
        _euler.set(0, 0, sign * m2 * curl, 'XYZ');
        _qA.setFromEuler(_euler);
        n2.quaternion.slerp(_qA, slerpAlpha);
      }
    }
  }
}

/** Converts MediaPipe normalized image coordinates [x, y, z] to Three.js Y-up +Z forward. */
function mpToVec(pt: Vec3, out: THREE.Vector3): THREE.Vector3 {
  return out.set(pt[0], -pt[1], -pt[2]);
}

function jointFlexionAngle(
  a: Vec3,
  b: Vec3,
  c: Vec3,
): number {
  mpToVec(a, _vA);
  mpToVec(b, _vB);
  mpToVec(c, _vC);
  _vD.subVectors(_vB, _vA);
  const v2 = _vC.sub(_vB);
  const l1 = _vD.length();
  const l2 = v2.length();
  if (l1 < 1e-5 || l2 < 1e-5) return 0;
  const cos = clamp(_vD.dot(v2) / (l1 * l2), -1, 1);
  return Math.acos(cos);
}

/**
 * Retargets optional 21-joint MediaPipe hand landmarks to VRM finger curls &
 * palm spread. Uses vector-to-angle flexion clamped to human joint limits so
 * bones never suffer twist flips on noisy webcam or .pose captures.
 */
function applyHandLandmarks(
  rig: HumanoidRigAdapter,
  side: 'left' | 'right',
  landmarks: HandLandmarks,
  slerpAlpha: number,
): void {
  const sign = side === 'left' ? -1 : 1;
  const spreadDir = side === 'left' ? 1 : -1;
  const chains = VRM_FINGER_CHAINS[side];

  // Estimate palm spread from angle between index (0->5) and pinky (0->17) rays.
  const idxSpread = jointFlexionAngle(landmarks[0], landmarks[5], landmarks[8]);
  mpToVec(landmarks[0], _vA);
  mpToVec(landmarks[5], _vE).sub(_vA).normalize();
  mpToVec(landmarks[17], _vF).sub(_vA).normalize();
  const spreadFactor = clamp((Math.acos(clamp(_vE.dot(_vF), -1, 1)) - 0.35) / 0.55, 0, 1);

  for (let fi = 0; fi < FINGER_KEYS.length; fi++) {
    const key = FINGER_KEYS[fi];
    const [b0, b1, b2] = chains[key];
    const [p0, p1, p2, p3] = MP_FINGER_CHAINS[key];
    const [, t1, t2, t3] = MP_FINGER_TIP_CHAINS[key];
    const [m0, m1, m2] = FINGER_CURL_MAX[key];

    const a0 = clamp(jointFlexionAngle(landmarks[p0], landmarks[p1], landmarks[p2]), 0, m0);
    const a1 = clamp(jointFlexionAngle(landmarks[p1], landmarks[p2], landmarks[p3]), 0, m1);
    const a2 = clamp(jointFlexionAngle(landmarks[t1], landmarks[t2], landmarks[t3]), 0, m2);
    const curlBias = key === 'index' ? idxSpread * 0.08 : 0;

    const spreadAngle = FINGER_SPREAD_SIGN[key] * (0.2 + spreadFactor * 0.8) * spreadDir;
    const n0 = rig.getBoneNode(b0);
    const n1 = rig.getBoneNode(b1);
    const n2 = rig.getBoneNode(b2);

    if (n0) {
      _euler.set(0, key === 'thumb' ? spreadDir * -0.25 : spreadAngle, sign * (a0 + curlBias), 'XYZ');
      _qA.setFromEuler(_euler);
      n0.quaternion.slerp(_qA, slerpAlpha);
    }
    if (n1) {
      _euler.set(0, 0, sign * a1, 'XYZ');
      _qA.setFromEuler(_euler);
      n1.quaternion.slerp(_qA, slerpAlpha);
    }
    if (n2) {
      _euler.set(0, 0, sign * a2, 'XYZ');
      _qA.setFromEuler(_euler);
      n2.quaternion.slerp(_qA, slerpAlpha);
    }
  }
}

/**
 * Applies facial NMM expressions supporting BOTH VRM 1.0 preset names
 * (`happy`, `blink`, `aa`, `surprised`, `angry`) and ARKit 52 blendshape names
 * (`browInnerUp`, `browDownLeft/Right`, `jawOpen`, `mouthClose`,
 * `mouthSmileLeft/Right`, `mouthFrownLeft/Right`, `mouthPressLeft/Right`,
 * `mouthPucker`, `mouthFunnel`, `eyeWideLeft/Right`, `eyeSquintLeft/Right`).
 *
 * Avoids double-stacking overlapping VRM preset + ARKit shapes (such as
 * `aa` + `jawOpen` or `blink` + `eyeBlinkLeft/Right`) and applies subtle
 * `mouthClose` at resting idle so lips seal gently instead of hanging ajar.
 */
function applyFaceExpressions(rig: HumanoidRigAdapter, face: FacePose, nmm: NMMTag = 'neutral'): void {
  const has = rig.hasExpression ? (name: string) => rig.hasExpression!(name) : null;
  const hasBlinkPreset = has ? has('blink') : false;
  const hasJawOpen = has ? has('jawOpen') : false;
  const hasArkitBrows = has ? has('browInnerUp') || has('browDownLeft') || has('browDownRight') : false;

  let browRaise = clamp(face.brow_raise, 0, 1);
  let browFurrow = clamp(face.brow_furrow, 0, 1);
  const blink = clamp(face.blink, 0, 1);
  let mouthSmile = clamp(face.mouth_smile, 0, 1);
  let rawOpen = clamp(face.mouth_open, 0, 1);

  let eyeWide = 0;
  let eyeSquint = 0;
  let mouthPress = 0.06;
  let mouthFrown = 0;
  let mouthPucker = 0;
  let mouthFunnel = 0;
  let closeFloor = 0.28;

  // Subtle natural lip/brow shaping driven by active ISL NMM tag.
  if (nmm === 'topic') {
    browRaise = Math.max(browRaise, 0.72);
    browFurrow = Math.min(browFurrow, 0.08);
    eyeWide = 0.18;
    mouthPress = 0.12;
    rawOpen *= 0.55;
    closeFloor = 0.26;
  } else if (nmm === 'yn_question') {
    browRaise = Math.max(browRaise, 0.86);
    browFurrow = 0;
    eyeWide = 0.28;
    mouthPucker = 0.1;
    mouthSmile = Math.max(mouthSmile, 0.14);
    rawOpen *= 0.6;
    closeFloor = 0.22;
  } else if (nmm === 'wh_question') {
    browFurrow = Math.max(browFurrow, 0.86);
    browRaise = Math.min(browRaise, 0.04);
    eyeSquint = 0.3;
    mouthSmile = 0;
    mouthFrown = 0.14;
    mouthPucker = 0.16;
    mouthFunnel = 0.08;
    rawOpen *= 0.65;
    closeFloor = 0.18;
  } else if (nmm === 'negation') {
    browFurrow = Math.max(browFurrow, 0.62);
    browRaise = Math.min(browRaise, 0.06);
    eyeSquint = 0.2;
    mouthSmile = 0;
    mouthPress = 0.24;
    mouthFrown = 0.26;
    rawOpen *= 0.35;
    closeFloor = 0.32;
  }

  // Deadzone keeps neutral idle / near-rest mouth strictly closed (zero jawOpen).
  const openDeadzone = 0.055;
  const openNorm = rawOpen <= openDeadzone ? 0 : clamp((rawOpen - openDeadzone) / (1 - openDeadzone), 0, 1);
  const mouthOpen = openNorm * 0.42;
  const mouthClose = clamp(Math.max(closeFloor * (1 - openNorm * 0.9), openNorm === 0 ? closeFloor : 0), 0, 0.36);

  // Fade eye squint/wide out cleanly during blinks.
  const openEyeFactor = 1 - blink;

  // VRM 1.0 standard presets (guarded to avoid double-stacking with ARKit equivalents).
  rig.setExpression('blink', blink);
  if (hasJawOpen) {
    rig.setExpression('aa', 0);
    rig.setExpression('jawOpen', mouthOpen);
  } else {
    rig.setExpression('aa', mouthOpen * 1.08);
    rig.setExpression('jawOpen', 0);
  }
  rig.setExpression('happy', mouthSmile * 0.68);
  rig.setExpression('surprised', hasArkitBrows ? browRaise * 0.18 : browRaise * 0.55);
  rig.setExpression('angry', hasArkitBrows ? browFurrow * 0.18 : browFurrow * 0.65);

  // ARKit 52 blendshape equivalents (used when present on avatar + built-in signer).
  rig.setExpression('browInnerUp', browRaise);
  rig.setExpression('browOuterUpLeft', browRaise * 0.88);
  rig.setExpression('browOuterUpRight', browRaise * 0.88);
  rig.setExpression('browDownLeft', browFurrow);
  rig.setExpression('browDownRight', browFurrow);
  rig.setExpression('eyeWideLeft', eyeWide * openEyeFactor);
  rig.setExpression('eyeWideRight', eyeWide * openEyeFactor);
  rig.setExpression('eyeSquintLeft', eyeSquint * openEyeFactor);
  rig.setExpression('eyeSquintRight', eyeSquint * openEyeFactor);
  rig.setExpression('eyeBlinkLeft', hasBlinkPreset ? 0 : blink);
  rig.setExpression('eyeBlinkRight', hasBlinkPreset ? 0 : blink);
  rig.setExpression('mouthClose', mouthClose);
  rig.setExpression('mouthSmileLeft', mouthSmile);
  rig.setExpression('mouthSmileRight', mouthSmile);
  rig.setExpression('mouthFrownLeft', mouthFrown);
  rig.setExpression('mouthFrownRight', mouthFrown);
  rig.setExpression('mouthPressLeft', mouthPress);
  rig.setExpression('mouthPressRight', mouthPress);
  rig.setExpression('mouthPucker', mouthPucker);
  rig.setExpression('mouthFunnel', mouthFunnel);
}

// Neutral signing-ready base orientations from VRM 1.0 normalized T-pose (+Z forward, +Y up, left arm +X, right arm -X).
const BASE_IDENTITY = new THREE.Quaternion();
const BASE_LEFT_SHOULDER = makeYXZ(0.02, -0.08, -0.05, new THREE.Quaternion());
const BASE_RIGHT_SHOULDER = makeYXZ(0.02, 0.08, 0.05, new THREE.Quaternion());
const BASE_LEFT_UPPER_ARM = makeYXZ(-0.36, -0.22, -1.16, new THREE.Quaternion());
const BASE_RIGHT_UPPER_ARM = makeYXZ(-0.36, 0.22, 1.16, new THREE.Quaternion());
const BASE_LEFT_LOWER_ARM = makeYXZ(0.1, -1.32, 0.12, new THREE.Quaternion());
const BASE_RIGHT_LOWER_ARM = makeYXZ(0.1, 1.32, -0.12, new THREE.Quaternion());
const BASE_LEFT_HAND = makeYXZ(0.45, -0.12, -0.05, new THREE.Quaternion());
const BASE_RIGHT_HAND = makeYXZ(0.45, 0.12, 0.05, new THREE.Quaternion());

/** Legacy v1 producers mirrored the same wrist rotation into both fields.
 * Resolve an exact mirror once; distinct fields remain additive in XYZ space.
 */
export function resolveWristRotation(base: Vec3, extra: Vec3): Vec3 {
  return base.every((v, i) => v === extra[i]) ? [...base] as Vec3
    : [base[0] + extra[0], base[1] + extra[1], base[2] + extra[2]];
}

/**
 * Main retarget entry point. Applies one PoseData frame to a normalized VRM or
 * built-in articulated signer rig.
 *
 * When `snap` is true (used by deterministic export hook `setTime(t)`), all
 * quaternions jump directly to the exact pose with zero frame-history drift.
 */
export function applyPoseToRig(
  rig: HumanoidRigAdapter,
  pose: PoseData,
  options: { snap?: boolean; smoothing?: number; nmm?: NMMTag } = {},
): void {
  const alpha = options.snap ? 1 : clamp(options.smoothing ?? 0.34, 0.05, 1);
  const { upper_body: ub, face } = pose;

  // Head/neck NMM pitch (head_nod) & yaw (head_shake) blend cleanly with base pose.
  const nodRad = clamp(face.head_nod, -1, 1) * 0.26;
  const shakeRad = clamp(face.head_shake, -1, 1) * 0.32;

  // Softly constrain torso/shoulder/elbow rotations inside the broadcast-interpreter signing space,
  // while preserving crisp wrist twists and full 0..1 finger curls.
  const spineDelta = softClampVec3(ub.spine, _clampedSpine, ENVELOPE_SPINE);
  const lShoulderDelta = softClampVec3(ub.left_shoulder, _clampedLShoulder, ENVELOPE_LEFT_UPPER_ARM);
  const rShoulderDelta = softClampVec3(ub.right_shoulder, _clampedRShoulder, ENVELOPE_RIGHT_UPPER_ARM);
  const lElbowDelta = softClampVec3(ub.left_elbow, _clampedLElbow, ENVELOPE_LEFT_LOWER_ARM);
  const rElbowDelta = softClampVec3(ub.right_elbow, _clampedRElbow, ENVELOPE_RIGHT_LOWER_ARM);

  applyBoneWithBase(rig, 'spine', BASE_IDENTITY, spineDelta, alpha);
  applyBoneWithBase(rig, 'neck', BASE_IDENTITY, ub.neck, alpha, nodRad * 0.35, shakeRad * 0.3);
  applyBoneWithBase(rig, 'head', BASE_IDENTITY, ub.head, alpha, nodRad * 0.65, shakeRad * 0.7);

  // Subtle clavicle lift following clamped shoulder height motion.
  _qBase.copy(BASE_LEFT_SHOULDER);
  applyBoneWithBase(
    rig,
    'leftShoulder',
    _qBase,
    [lShoulderDelta[0] * 0.12, lShoulderDelta[1] * 0.12, lShoulderDelta[2] * 0.16],
    alpha,
  );
  _qBase.copy(BASE_RIGHT_SHOULDER);
  applyBoneWithBase(
    rig,
    'rightShoulder',
    _qBase,
    [rShoulderDelta[0] * 0.12, rShoulderDelta[1] * 0.12, rShoulderDelta[2] * 0.16],
    alpha,
  );

  // Upper arms, forearms, wrists.
  applyBoneWithBase(rig, 'leftUpperArm', BASE_LEFT_UPPER_ARM, lShoulderDelta, alpha);
  applyBoneWithBase(rig, 'rightUpperArm', BASE_RIGHT_UPPER_ARM, rShoulderDelta, alpha);
  applyBoneWithBase(rig, 'leftLowerArm', BASE_LEFT_LOWER_ARM, lElbowDelta, alpha);
  applyBoneWithBase(rig, 'rightLowerArm', BASE_RIGHT_LOWER_ARM, rElbowDelta, alpha);

  const lWrist = resolveWristRotation(ub.left_wrist, pose.left_wrist_rot);
  const rWrist = resolveWristRotation(ub.right_wrist, pose.right_wrist_rot);
  applyBoneWithBase(rig, 'leftHand', BASE_LEFT_HAND, lWrist, alpha);
  applyBoneWithBase(rig, 'rightHand', BASE_RIGHT_HAND, rWrist, alpha);

  // Hands: MediaPipe 21-joint landmarks take priority over scalar curls when present.
  if (pose.left_hand_landmarks && pose.left_hand_landmarks.length === 21) {
    applyHandLandmarks(rig, 'left', pose.left_hand_landmarks, alpha);
  } else {
    applyHandCurls(rig, 'left', pose.left_hand_curls, pose.left_hand_spread, alpha);
  }

  if (pose.right_hand_landmarks && pose.right_hand_landmarks.length === 21) {
    applyHandLandmarks(rig, 'right', pose.right_hand_landmarks, alpha);
  } else {
    applyHandCurls(rig, 'right', pose.right_hand_curls, pose.right_hand_spread, alpha);
  }

  applyFaceExpressions(rig, face, options.nmm ?? 'neutral');
}

/** Returns a relaxed neutral pose for idle frames before playback starts. */
export function createNeutralPose(): PoseData {
  return {
    upper_body: {
      spine: [0, 0, 0],
      neck: [0, 0, 0],
      head: [0, 0, 0],
      left_shoulder: [0, 0, 0],
      left_elbow: [0, 0, 0],
      left_wrist: [0, 0, 0],
      right_shoulder: [0, 0, 0],
      right_elbow: [0, 0, 0],
      right_wrist: [0, 0, 0],
    },
    left_hand_curls: [0.22, 0.18, 0.22, 0.26, 0.3],
    right_hand_curls: [0.22, 0.18, 0.22, 0.26, 0.3],
    left_hand_spread: 0.28,
    right_hand_spread: 0.28,
    left_wrist_rot: [0, 0, 0],
    right_wrist_rot: [0, 0, 0],
    face: {
      brow_raise: 0.04,
      brow_furrow: 0,
      blink: 0,
      mouth_open: 0,
      mouth_smile: 0.12,
      head_nod: 0,
      head_shake: 0,
    },
  };
}

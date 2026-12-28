import * as THREE from 'three';
import { LOCAL_AVATAR_URL, MAX_AVATAR_BYTES, validateLocalAvatar, checkAvatarFileSelection } from './avatarPolicy.ts';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { VRMLoaderPlugin, VRMUtils, type VRM, type VRMHumanBoneName } from '@pixiv/three-vrm';
import { createVRMHumanoidAdapter, type HumanoidRigAdapter } from './retarget.ts';

function disposeObjectTree(root: THREE.Object3D): void {
  const geometries = new Set<THREE.BufferGeometry>();
  const materials = new Set<THREE.Material>();
  root.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    if (mesh.isMesh) {
      if (mesh.geometry) geometries.add(mesh.geometry);
      const list = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
      for (const m of list) {
        if (m) materials.add(m);
      }
    }
  });
  for (const g of geometries) g.dispose();
  for (const m of materials) m.dispose();
}

/**
 * Built-in articulated 3D preview signer built entirely with Three.js primitives
 * so the ISL Caption Box plays immediately offline with zero external downloads.
 *
 * Coordinate convention matches VRM 1.0 normalized T-pose:
 *  - Faces +Z toward viewer camera
 *  - Up is +Y
 *  - Left arm extends along +X, right arm along -X
 *  - Palms face -Y with thumb on the +Z radial side
 */
export function createBuiltInSigner(options: { educator?: boolean } = {}): HumanoidRigAdapter {
  const educationalPalette = options.educator === true;
  const root = new THREE.Group();
  root.name = 'BuiltInISLSigner';

  const bones = new Map<VRMHumanBoneName, THREE.Object3D>();
  const registerBone = (name: VRMHumanBoneName, parent: THREE.Object3D, x = 0, y = 0, z = 0): THREE.Group => {
    const g = new THREE.Group();
    g.name = name;
    g.position.set(x, y, z);
    parent.add(g);
    bones.set(name, g);
    return g;
  };

  // High-legibility matte broadcast palette: dark matte sleeves frame lighter warm hands for razor-sharp fingers.
  const skinMat = new THREE.MeshStandardMaterial({
    color: educationalPalette ? 0xbd8868 : 0xeedbcb,
    roughness: 0.54,
    metalness: 0.02,
  });
  const knuckleMat = new THREE.MeshStandardMaterial({
    color: educationalPalette ? 0xa87559 : 0xcfb59d,
    roughness: 0.62,
    metalness: 0.03,
  });
  const jacketMat = new THREE.MeshStandardMaterial({
    color: educationalPalette ? 0x182c43 : 0x182230,
    roughness: 0.88,
    metalness: 0.03,
  });
  const collarMat = new THREE.MeshStandardMaterial({
    color: educationalPalette ? 0x203650 : 0xd9dfe6,
    roughness: 0.88,
    metalness: 0.01,
  });
  const accentMat = new THREE.MeshStandardMaterial({
    color: educationalPalette ? 0x203650 : 0x2dd4bf,
    roughness: educationalPalette ? 0.88 : 0.42,
    metalness: educationalPalette ? 0.02 : 0.12,
    emissive: educationalPalette ? 0x000000 : 0x0b3a35,
    emissiveIntensity: educationalPalette ? 0 : 0.3,
  });
  const hairMat = new THREE.MeshStandardMaterial({
    color: 0x171d26,
    roughness: 0.76,
    metalness: 0.05,
  });
  const eyeWhiteMat = new THREE.MeshStandardMaterial({
    color: 0xf4f1ea,
    roughness: 0.32,
    metalness: 0,
  });
  const irisMat = new THREE.MeshStandardMaterial({
    color: 0x1f2e3b,
    roughness: 0.2,
    metalness: 0.12,
  });
  const browMat = new THREE.MeshStandardMaterial({
    color: 0x171d26,
    roughness: 0.72,
    metalness: 0.04,
  });
  const lipMat = new THREE.MeshStandardMaterial({
    color: 0xa8766f,
    roughness: 0.54,
    metalness: 0.02,
  });
  const mouthCavityMat = new THREE.MeshStandardMaterial({
    color: 0x3b2326,
    roughness: 0.85,
    metalness: 0,
  });

  // Torso hierarchy
  const hips = registerBone('hips', root, 0, 0.9, 0);
  const spine = registerBone('spine', hips, 0, 0.06, 0);
  const chest = registerBone('chest', spine, 0, 0.16, 0);

  // Sculpted upper torso jacket (smoothly tucked inside rounded shoulder bridge to avoid flat top seam)
  const waistMesh = new THREE.Mesh(new THREE.CylinderGeometry(0.132, 0.124, 0.22, 24), jacketMat);
  waistMesh.position.set(0, 0.08, 0);
  waistMesh.scale.set(1.14, 1, 0.72);
  spine.add(waistMesh);

  const chestMesh = new THREE.Mesh(new THREE.CylinderGeometry(0.146, 0.132, 0.22, 28), jacketMat);
  chestMesh.position.set(0, 0.11, 0);
  chestMesh.scale.set(1.18, 1, 0.72);
  chest.add(chestMesh);

  // Soft shoulder cap rounding across torso
  const shoulderBridge = new THREE.Mesh(new THREE.CapsuleGeometry(0.082, 0.27, 14, 24), jacketMat);
  shoulderBridge.rotation.z = Math.PI / 2;
  shoulderBridge.position.set(0, 0.225, 0);
  shoulderBridge.scale.set(1, 1, 0.96);
  chest.add(shoulderBridge);

  // Smooth rounded collar ring hugging the neck cleanly
  const collarRing = new THREE.Mesh(new THREE.TorusGeometry(0.064, 0.025, 14, 30), jacketMat);
  collarRing.rotation.x = Math.PI / 2;
  collarRing.position.set(0, 0.282, 0.004);
  collarRing.scale.set(1.18, 0.96, 0.92);
  chest.add(collarRing);

  // Soft matte inner crew/V-collar shirt & refined teal lapel trim
  const shirtMesh = new THREE.Mesh(new THREE.CylinderGeometry(0.064, 0.042, 0.185, 18), collarMat);
  shirtMesh.position.set(0, 0.195, 0.094);
  shirtMesh.scale.set(1.04, 1, 0.42);
  chest.add(shirtMesh);

  const lapelGeo = new THREE.BoxGeometry(0.018, 0.165, 0.02);
  const lapelL = new THREE.Mesh(lapelGeo, accentMat);
  lapelL.position.set(0.054, 0.19, 0.114);
  lapelL.rotation.set(-0.08, 0.15, -0.22);
  chest.add(lapelL);

  const lapelR = new THREE.Mesh(lapelGeo, accentMat);
  lapelR.position.set(-0.054, 0.19, 0.114);
  lapelR.rotation.set(-0.08, -0.15, 0.22);
  chest.add(lapelR);

  // Neck + Head
  const neck = registerBone('neck', chest, 0, 0.28, 0);
  const neckMesh = new THREE.Mesh(new THREE.CylinderGeometry(0.049, 0.057, 0.13, 22), skinMat);
  neckMesh.position.set(0, 0.046, 0);
  neck.add(neckMesh);

  const head = registerBone('head', neck, 0, 0.1, 0);
  const headMesh = new THREE.Mesh(new THREE.SphereGeometry(0.113, 30, 26), skinMat);
  headMesh.position.set(0, 0.082, 0.008);
  headMesh.scale.set(0.93, 1.1, 0.99);
  head.add(headMesh);

  // Softer tapered jaw blending seamlessly into cheeks and chin
  const jawBlend = new THREE.Mesh(new THREE.SphereGeometry(0.082, 22, 18), skinMat);
  jawBlend.position.set(0, 0.044, 0.018);
  jawBlend.scale.set(0.96, 0.88, 0.94);
  head.add(jawBlend);

  const chinMesh = new THREE.Mesh(new THREE.SphereGeometry(0.062, 22, 16), skinMat);
  chinMesh.position.set(0, 0.02, 0.032);
  chinMesh.scale.set(0.94, 0.82, 0.92);
  head.add(chinMesh);

  // Sculpted ears
  const earGeo = new THREE.SphereGeometry(0.022, 14, 12);
  const earL = new THREE.Mesh(earGeo, skinMat);
  earL.position.set(0.102, 0.075, -0.004);
  earL.scale.set(0.55, 1.2, 0.8);
  head.add(earL);
  const earR = new THREE.Mesh(earGeo, skinMat);
  earR.position.set(-0.102, 0.075, -0.004);
  earR.scale.set(0.55, 1.2, 0.8);
  head.add(earR);

  // Hair cap for crisp head silhouette
  const hairCap = new THREE.Mesh(new THREE.SphereGeometry(0.118, 28, 20, 0, Math.PI * 2, 0, Math.PI * 0.58), hairMat);
  hairCap.position.set(0, 0.095, -0.008);
  hairCap.scale.set(0.95, 1.08, 1.02);
  hairCap.rotation.x = -0.2;
  head.add(hairCap);

  const hairBack = new THREE.Mesh(new THREE.SphereGeometry(0.114, 20, 16), hairMat);
  hairBack.position.set(0, 0.072, -0.025);
  hairBack.scale.set(0.93, 0.88, 0.88);
  head.add(hairBack);

  // Subtle sculpted nose
  const nose = new THREE.Mesh(new THREE.CapsuleGeometry(0.011, 0.026, 8, 12), skinMat);
  nose.position.set(0, 0.068, 0.113);
  nose.rotation.x = 0.24;
  head.add(nose);

  // Expressive eyes + eyelids
  const eyeGeo = new THREE.SphereGeometry(0.0165, 16, 12);
  const pupilGeo = new THREE.SphereGeometry(0.009, 14, 10);
  const glintGeo = new THREE.SphereGeometry(0.003, 8, 8);
  const glintMat = new THREE.MeshBasicMaterial({ color: 0xffffff });
  const lidGeo = new THREE.SphereGeometry(0.0185, 16, 10, 0, Math.PI * 2, 0, Math.PI * 0.5);

  const eyeGroupL = new THREE.Group();
  eyeGroupL.position.set(0.036, 0.092, 0.096);
  eyeGroupL.add(new THREE.Mesh(eyeGeo, eyeWhiteMat));
  const pupilL = new THREE.Mesh(pupilGeo, irisMat);
  pupilL.position.set(0, 0, 0.011);
  eyeGroupL.add(pupilL);
  const glintL = new THREE.Mesh(glintGeo, glintMat);
  glintL.position.set(0.0035, 0.004, 0.018);
  eyeGroupL.add(glintL);
  const lidL = new THREE.Mesh(lidGeo, skinMat);
  lidL.rotation.x = -Math.PI * 0.45;
  eyeGroupL.add(lidL);
  head.add(eyeGroupL);

  const eyeGroupR = new THREE.Group();
  eyeGroupR.position.set(-0.036, 0.092, 0.096);
  eyeGroupR.add(new THREE.Mesh(eyeGeo, eyeWhiteMat));
  const pupilR = new THREE.Mesh(pupilGeo, irisMat);
  pupilR.position.set(0, 0, 0.011);
  eyeGroupR.add(pupilR);
  const glintR = new THREE.Mesh(glintGeo, glintMat);
  glintR.position.set(0.0035, 0.004, 0.018);
  eyeGroupR.add(glintR);
  const lidR = new THREE.Mesh(lidGeo, skinMat);
  lidR.rotation.x = -Math.PI * 0.45;
  eyeGroupR.add(lidR);
  head.add(eyeGroupR);

  // Expressive eyebrows (high legibility for WH-Q furrow vs YN-Q/Topic raise!)
  const browGeo = new THREE.CapsuleGeometry(0.0068, 0.032, 6, 12);
  browGeo.rotateZ(Math.PI / 2);
  const browL = new THREE.Mesh(browGeo, browMat);
  browL.position.set(0.037, 0.124, 0.104);
  head.add(browL);
  const browR = new THREE.Mesh(browGeo, browMat);
  browR.position.set(-0.037, 0.124, 0.104);
  head.add(browR);

  // Expressive mouth (cavity + upper/lower lips)
  const mouthGroup = new THREE.Group();
  mouthGroup.position.set(0, 0.028, 0.103);
  const mouthCavity = new THREE.Mesh(new THREE.SphereGeometry(0.022, 16, 12), mouthCavityMat);
  mouthCavity.scale.set(1.05, 0.15, 0.45);
  mouthGroup.add(mouthCavity);

  const upperLip = new THREE.Mesh(new THREE.CapsuleGeometry(0.0055, 0.032, 6, 12), lipMat);
  upperLip.rotation.z = Math.PI / 2;
  upperLip.position.set(0, 0.004, 0.005);
  mouthGroup.add(upperLip);

  const lowerLip = new THREE.Mesh(new THREE.CapsuleGeometry(0.0062, 0.03, 6, 12), lipMat);
  lowerLip.rotation.z = Math.PI / 2;
  lowerLip.position.set(0, -0.004, 0.005);
  mouthGroup.add(lowerLip);
  head.add(mouthGroup);

  // Helper to build articulated arm + hand along +X (left) or -X (right)
  const buildArmAndHand = (side: 'left' | 'right') => {
    const dir = side === 'left' ? 1 : -1;
    const upperLen = 0.255;
    const lowerLen = 0.238;

    const shoulder = registerBone(side === 'left' ? 'leftShoulder' : 'rightShoulder', chest, dir * 0.1, 0.23, 0);
    const upperArm = registerBone(side === 'left' ? 'leftUpperArm' : 'rightUpperArm', shoulder, dir * 0.095, 0, 0);

    const shoulderBall = new THREE.Mesh(new THREE.SphereGeometry(0.056, 18, 14), jacketMat);
    upperArm.add(shoulderBall);

    const upperMesh = new THREE.Mesh(new THREE.CapsuleGeometry(0.044, upperLen - 0.06, 10, 18), jacketMat);
    upperMesh.rotation.z = Math.PI / 2;
    upperMesh.position.set(dir * upperLen * 0.5, 0, 0);
    upperArm.add(upperMesh);

    const lowerArm = registerBone(side === 'left' ? 'leftLowerArm' : 'rightLowerArm', upperArm, dir * upperLen, 0, 0);
    const elbowBall = new THREE.Mesh(new THREE.SphereGeometry(0.043, 16, 12), jacketMat);
    lowerArm.add(elbowBall);

    const lowerMesh = new THREE.Mesh(new THREE.CapsuleGeometry(0.036, lowerLen - 0.05, 10, 18), jacketMat);
    lowerMesh.rotation.z = Math.PI / 2;
    lowerMesh.position.set(dir * lowerLen * 0.5, 0, 0);
    lowerArm.add(lowerMesh);

    // Slim crisp teal cuff ring marking wrist boundary cleanly against darker matte sleeve
    const cuff = new THREE.Mesh(new THREE.CylinderGeometry(0.032, 0.033, 0.011, 20), accentMat);
    cuff.rotation.z = Math.PI / 2;
    cuff.position.set(dir * (lowerLen - 0.019), 0, 0);
    lowerArm.add(cuff);

    const hand = registerBone(side === 'left' ? 'leftHand' : 'rightHand', lowerArm, dir * lowerLen, 0, 0);

    // Wrist joint + sculpted palm (palm faces -Y, thumb on +Z side)
    const wristBall = new THREE.Mesh(new THREE.SphereGeometry(0.024, 14, 10), knuckleMat);
    hand.add(wristBall);

    const palm = new THREE.Mesh(new THREE.BoxGeometry(0.078, 0.024, 0.078), skinMat);
    palm.position.set(dir * 0.044, 0, 0);
    hand.add(palm);

    // Rounded palm sides so hand never looks boxy from side angles
    const palmEdgeA = new THREE.Mesh(new THREE.CapsuleGeometry(0.012, 0.056, 6, 10), skinMat);
    palmEdgeA.rotation.z = Math.PI / 2;
    palmEdgeA.position.set(dir * 0.044, 0, 0.038);
    hand.add(palmEdgeA);
    const palmEdgeB = new THREE.Mesh(new THREE.CapsuleGeometry(0.0115, 0.056, 6, 10), skinMat);
    palmEdgeB.rotation.z = Math.PI / 2;
    palmEdgeB.position.set(dir * 0.044, 0, -0.038);
    hand.add(palmEdgeB);

    // 5 articulated fingers × 3 phalanges each
    const fingerSpecs: Array<{
      names: readonly [VRMHumanBoneName, VRMHumanBoneName, VRMHumanBoneName];
      rootPos: [number, number, number];
      lengths: [number, number, number];
      radii: [number, number, number];
      isThumb?: boolean;
    }> =
      side === 'left'
        ? [
            {
              names: ['leftThumbMetacarpal', 'leftThumbProximal', 'leftThumbDistal'],
              rootPos: [0.028, -0.004, 0.044],
              lengths: [0.028, 0.025, 0.022],
              radii: [0.0108, 0.0096, 0.0082],
              isThumb: true,
            },
            {
              names: ['leftIndexProximal', 'leftIndexIntermediate', 'leftIndexDistal'],
              rootPos: [0.084, 0.001, 0.029],
              lengths: [0.034, 0.024, 0.019],
              radii: [0.0088, 0.008, 0.007],
            },
            {
              names: ['leftMiddleProximal', 'leftMiddleIntermediate', 'leftMiddleDistal'],
              rootPos: [0.088, 0.001, 0.009],
              lengths: [0.038, 0.027, 0.02],
              radii: [0.009, 0.0081, 0.0071],
            },
            {
              names: ['leftRingProximal', 'leftRingIntermediate', 'leftRingDistal'],
              rootPos: [0.085, 0.001, -0.011],
              lengths: [0.035, 0.025, 0.019],
              radii: [0.0085, 0.0076, 0.0067],
            },
            {
              names: ['leftLittleProximal', 'leftLittleIntermediate', 'leftLittleDistal'],
              rootPos: [0.079, 0.001, -0.03],
              lengths: [0.028, 0.02, 0.017],
              radii: [0.0075, 0.0068, 0.006],
            },
          ]
        : [
            {
              names: ['rightThumbMetacarpal', 'rightThumbProximal', 'rightThumbDistal'],
              rootPos: [-0.028, -0.004, 0.044],
              lengths: [0.028, 0.025, 0.022],
              radii: [0.0108, 0.0096, 0.0082],
              isThumb: true,
            },
            {
              names: ['rightIndexProximal', 'rightIndexIntermediate', 'rightIndexDistal'],
              rootPos: [-0.084, 0.001, 0.029],
              lengths: [0.034, 0.024, 0.019],
              radii: [0.0088, 0.008, 0.007],
            },
            {
              names: ['rightMiddleProximal', 'rightMiddleIntermediate', 'rightMiddleDistal'],
              rootPos: [-0.088, 0.001, 0.009],
              lengths: [0.038, 0.027, 0.02],
              radii: [0.009, 0.0081, 0.0071],
            },
            {
              names: ['rightRingProximal', 'rightRingIntermediate', 'rightRingDistal'],
              rootPos: [-0.085, 0.001, -0.011],
              lengths: [0.035, 0.025, 0.019],
              radii: [0.0085, 0.0076, 0.0067],
            },
            {
              names: ['rightLittleProximal', 'rightLittleIntermediate', 'rightLittleDistal'],
              rootPos: [-0.079, 0.001, -0.03],
              lengths: [0.028, 0.02, 0.017],
              radii: [0.0075, 0.0068, 0.006],
            },
          ];

    for (const f of fingerSpecs) {
      let parentObj: THREE.Object3D = hand;
      for (let i = 0; i < 3; i++) {
        const px = i === 0 ? f.rootPos[0] : dir * f.lengths[i - 1];
        const py = i === 0 ? f.rootPos[1] : 0;
        const pz = i === 0 ? f.rootPos[2] : 0;
        const joint = registerBone(f.names[i], parentObj, px, py, pz);

        const knuckle = new THREE.Mesh(new THREE.SphereGeometry(f.radii[i] * 1.06, 10, 8), knuckleMat);
        joint.add(knuckle);

        const segLen = f.lengths[i];
        const seg = new THREE.Mesh(new THREE.CapsuleGeometry(f.radii[i], Math.max(0.004, segLen - f.radii[i] * 1.2), 6, 10), skinMat);
        seg.rotation.z = Math.PI / 2;
        seg.position.set(dir * segLen * 0.5, 0, 0);
        joint.add(seg);

        if (f.isThumb && i === 0) {
          // Subtle thenar pad bulge
          const pad = new THREE.Mesh(new THREE.SphereGeometry(0.015, 10, 8), skinMat);
          pad.position.set(dir * 0.006, -0.002, -0.008);
          pad.scale.set(1.2, 0.9, 1);
          joint.add(pad);
        }

        parentObj = joint;
      }
    }
  };

  buildArmAndHand('left');
  buildArmAndHand('right');

  // Expression state synced smoothly on update()
  const expr = new Map<string, number>();

  const applyBuiltInFace = () => {
    const raise = Math.max(expr.get('browInnerUp') ?? 0, expr.get('surprised') ?? 0);
    const furrow = Math.max(expr.get('browDownLeft') ?? 0, expr.get('browDownRight') ?? 0, expr.get('angry') ?? 0);
    const blink = Math.max(expr.get('blink') ?? 0, expr.get('eyeBlinkLeft') ?? 0);
    const jaw = Math.max(expr.get('jawOpen') ?? 0, expr.get('aa') ?? 0);
    const smile = Math.max(expr.get('mouthSmileLeft') ?? 0, expr.get('happy') ?? 0);

    // Eyebrows: unmistakable vertical + tilt contrast for YN-Q vs WH-Q!
    const dy = raise * 0.017 - furrow * 0.014;
    browL.position.y = 0.124 + dy;
    browR.position.y = 0.124 + dy;
    browL.rotation.z = furrow * 0.34 - raise * 0.16;
    browR.rotation.z = -furrow * 0.34 + raise * 0.16;

    // Eyelids blink cleanly down over sclera
    const lidPitch = -Math.PI * 0.45 + blink * Math.PI * 0.56;
    lidL.rotation.x = lidPitch;
    lidR.rotation.x = lidPitch;

    // Mouth open + smile curve
    mouthCavity.scale.set(1.02 + smile * 0.18, 0.14 + jaw * 0.92, 0.45);
    upperLip.position.y = 0.004 + jaw * 0.009 + smile * 0.001;
    lowerLip.position.y = -0.004 - jaw * 0.012 + smile * 0.002;
    upperLip.scale.set(1, 1 + smile * 0.25, 1);
    lowerLip.scale.set(1, 1 + smile * 0.3, 1);
    mouthGroup.position.y = 0.028 + smile * 0.003;
  };

  return {
    mode: 'builtin',
    name: 'Studio Preview Signer (Built-in)',
    root,
    getBoneNode(name: VRMHumanBoneName): THREE.Object3D | null {
      return bones.get(name) ?? null;
    },
    setExpression(name: string, value: number) {
      expr.set(name, value);
    },
    resetExpressions() {
      expr.clear();
      applyBuiltInFace();
    },
    update() {
      applyBuiltInFace();
    },
    dispose() {
      disposeObjectTree(root);
    },
  };
}

export interface LoadedVRMAvatar {
  adapter: HumanoidRigAdapter;
  vrm: VRM;
  framingCenter: THREE.Vector3;
  framingDistance: number;
  vrmVersion: '0.x' | '1.0';
}

function extractDisplayNameFromUrl(url: string): string {
  try {
    const clean = url.split('?')[0].split('#')[0];
    const parts = clean.split('/').filter(Boolean);
    return decodeURIComponent(parts[parts.length - 1] ?? '') || 'Default VRM Avatar';
  } catch {
    return 'Default VRM Avatar';
  }
}

const HAND_CLARITY_SHIRT_HEX = 0x283444;
const CLOTHING_MATERIAL_RE =
  /(shirt|blouse|top|tshirt|t-shirt|tee|jacket|coat|sweater|hoodie|uniform|clothes|cloth|garment|outfit|dress|kurta|polo|cardigan|jersey|tunic)/i;
const EXCLUDED_MATERIAL_RE =
  /(skin|face|head|body|neck|hand|arm|finger|leg|foot|eye|iris|pupil|cornea|sclera|gland|tear|lash|brow|hair|beard|lip|mouth|teeth|tooth|tongue|gum|ear|nail|shoe|boot|pant|trouser|jean|skirt|sock|ribbon|metal|glass|button)/i;
const SKIP_ATLAS_MESH_RE =
  /(eye|gland|tear|cornea|iris|pupil|sclera|teeth|tooth|tongue|mouth|gum|lash|brow|hair|beard)/i;

const SHIRT_INCLUDE_BONES: ReadonlyArray<VRMHumanBoneName> = [
  'hips',
  'spine',
  'chest',
  'upperChest',
  'neck',
  'leftShoulder',
  'rightShoulder',
  'leftUpperArm',
  'rightUpperArm',
  'leftLowerArm',
  'rightLowerArm',
];

const SHIRT_EXCLUDE_BONES: ReadonlyArray<VRMHumanBoneName> = [
  'head',
  'jaw',
  'leftEye',
  'rightEye',
  'leftHand',
  'rightHand',
  'leftThumbMetacarpal',
  'leftThumbProximal',
  'leftThumbDistal',
  'leftIndexProximal',
  'leftIndexIntermediate',
  'leftIndexDistal',
  'leftMiddleProximal',
  'leftMiddleIntermediate',
  'leftMiddleDistal',
  'leftRingProximal',
  'leftRingIntermediate',
  'leftRingDistal',
  'leftLittleProximal',
  'leftLittleIntermediate',
  'leftLittleDistal',
  'rightThumbMetacarpal',
  'rightThumbProximal',
  'rightThumbDistal',
  'rightIndexProximal',
  'rightIndexIntermediate',
  'rightIndexDistal',
  'rightMiddleProximal',
  'rightMiddleIntermediate',
  'rightMiddleDistal',
  'rightRingProximal',
  'rightRingIntermediate',
  'rightRingDistal',
  'rightLittleProximal',
  'rightLittleIntermediate',
  'rightLittleDistal',
];

const SHIRT_INCLUDE_NAME_RE =
  /^(hips|pelvis|spine|chest|upperchest|neck|.*shoulder|.*clavicle|.*upperarm|.*arm|.*forearm|.*lowerarm)/i;
const SHIRT_EXCLUDE_NAME_RE =
  /(head|eye|jaw|hand|thumb|index|middle|ring|little|pinky|finger)/i;

function sampleTextureBrightNeutral(map: THREE.Texture | null): { lum: number; sat: number } | null {
  const image = map?.image as CanvasImageSource & { width?: number; height?: number } | undefined;
  if (!image || typeof document === 'undefined') return null;
  const w = image.width ?? 0;
  const h = image.height ?? 0;
  if (w < 1 || h < 1) return null;
  try {
    const sampleSize = 24;
    const canvas = document.createElement('canvas');
    canvas.width = sampleSize;
    canvas.height = sampleSize;
    const ctx = canvas.getContext('2d');
    if (!ctx) return null;
    ctx.drawImage(image, 0, 0, sampleSize, sampleSize);
    const data = ctx.getImageData(0, 0, sampleSize, sampleSize).data;
    let sumLum = 0;
    let sumSat = 0;
    let count = 0;
    for (let i = 0; i < data.length; i += 4) {
      if (data[i + 3] < 128) continue;
      const r = data[i] / 255;
      const g = data[i + 1] / 255;
      const b = data[i + 2] / 255;
      const maxC = Math.max(r, g, b);
      const minC = Math.min(r, g, b);
      const sat = maxC > 0.001 ? (maxC - minC) / maxC : 0;
      const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      sumLum += lum;
      sumSat += sat;
      count++;
    }
    if (count === 0) return null;
    return { lum: sumLum / count, sat: sumSat / count };
  } catch {
    return null;
  }
}

function isBrightNeutralMaterial(mat: THREE.MeshStandardMaterial): boolean {
  if (mat.map) {
    const stats = sampleTextureBrightNeutral(mat.map);
    if (stats) {
      return stats.lum >= 0.62 && stats.sat <= 0.18;
    }
  }
  const c = mat.color;
  const maxC = Math.max(c.r, c.g, c.b);
  const minC = Math.min(c.r, c.g, c.b);
  const sat = maxC > 0.001 ? (maxC - minC) / maxC : 0;
  const lum = 0.2126 * c.r + 0.7152 * c.g + 0.0722 * c.b;
  return lum >= 0.35 && sat <= 0.18;
}

function buildShirtBoneMaskAttribute(
  mesh: THREE.SkinnedMesh,
  includeSet: Set<THREE.Object3D>,
  excludeSet: Set<THREE.Object3D>,
): THREE.BufferAttribute | null {
  const geom = mesh.geometry;
  const skinIndex = geom.getAttribute('skinIndex') as THREE.BufferAttribute | undefined;
  const skinWeight = geom.getAttribute('skinWeight') as THREE.BufferAttribute | undefined;
  const bones = mesh.skeleton?.bones;
  if (!skinIndex || !skinWeight || !bones || bones.length === 0) return null;

  const isIncluded = new Uint8Array(bones.length);
  const isExcluded = new Uint8Array(bones.length);
  for (let b = 0; b < bones.length; b++) {
    const bone = bones[b];
    if (!bone) continue;
    if (excludeSet.has(bone)) {
      isExcluded[b] = 1;
    } else if (includeSet.has(bone)) {
      isIncluded[b] = 1;
    } else if (SHIRT_EXCLUDE_NAME_RE.test(bone.name)) {
      isExcluded[b] = 1;
    } else if (SHIRT_INCLUDE_NAME_RE.test(bone.name)) {
      isIncluded[b] = 1;
    }
  }

  const count = skinIndex.count;
  const mask = new Float32Array(count);
  let activeVerts = 0;

  for (let i = 0; i < count; i++) {
    let inc = 0;
    let exc = 0;
    for (let k = 0; k < 4; k++) {
      const w = skinWeight.getComponent(i, k);
      if (w <= 0) continue;
      const bi = Math.round(skinIndex.getComponent(i, k));
      if (bi < 0 || bi >= bones.length) continue;
      if (isExcluded[bi]) exc += w;
      if (isIncluded[bi]) inc += w;
    }
    if (exc > 0.35 || inc <= 0.15) {
      mask[i] = 0;
    } else {
      const m = Math.min(1, (inc - 0.15) / 0.55);
      mask[i] = m;
      if (m > 0.05) activeVerts++;
    }
  }

  if (activeVerts === 0) return null;
  return new THREE.BufferAttribute(mask, 1);
}

/**
 * Non-destructively darkens bright neutral white upper-torso shirt fabric toward
 * cool matte slate-charcoal (#283444) when handClarityMode is enabled, while
 * restoring exact original colors/roughness when toggled off.
 *
 * Handles both:
 *  1) Dedicated clothing material(s) on multi-material VRMs (name + bright/neutral check).
 *  2) Single-atlas VRMs (such as Google VALID Asian_F_1_Casual.vrm, where body,
 *     skin, hair, eyes, teeth, and white shirt all share one texture material) via
 *     a torso/arm/collar bone-weight mask + linear luminance/saturation gate in a
 *     cloned MeshStandardMaterial shader. Skin, face, palms, eyes, teeth, hair,
 *     and dark garments remain untouched.
 */
function createShirtClarityController(vrm: VRM): {
  setEnabled: (enabled: boolean) => void;
  dispose: () => void;
} {
  const slateTarget = new THREE.Color(HAND_CLARITY_SHIRT_HEX);
  const directTintEntries: Array<{
    material: THREE.MeshStandardMaterial;
    origColor: THREE.Color;
    origRoughness: number;
    origMetalness: number;
    tintedColor: THREE.Color;
  }> = [];
  const handledMaterials = new Set<THREE.Material>();
  const shaderUniforms: Array<{ value: number }> = [];
  const clonedMaterials: THREE.Material[] = [];

  const includeBones = new Set<THREE.Object3D>();
  const excludeBones = new Set<THREE.Object3D>();
  for (const name of SHIRT_INCLUDE_BONES) {
    const raw = vrm.humanoid.getRawBoneNode(name);
    if (raw) includeBones.add(raw);
  }
  for (const name of SHIRT_EXCLUDE_BONES) {
    const raw = vrm.humanoid.getRawBoneNode(name);
    if (raw) excludeBones.add(raw);
  }

  // Pass 1: Dedicated bright neutral clothing materials on multi-material VRMs.
  const seenDirect = new Set<THREE.MeshStandardMaterial>();
  vrm.scene.traverse((obj) => {
    const mesh = obj as THREE.Mesh;
    if (!mesh.isMesh) return;
    const mats = Array.isArray(mesh.material) ? mesh.material : [mesh.material];
    for (const mat of mats) {
      if (!(mat instanceof THREE.MeshStandardMaterial)) continue;
      if (seenDirect.has(mat)) continue;
      const matName = mat.name ?? '';
      if (!CLOTHING_MATERIAL_RE.test(matName) || EXCLUDED_MATERIAL_RE.test(matName)) continue;
      if (!isBrightNeutralMaterial(mat)) continue;
      seenDirect.add(mat);
      handledMaterials.add(mat);
      const origColor = mat.color.clone();
      directTintEntries.push({
        material: mat,
        origColor,
        origRoughness: mat.roughness,
        origMetalness: mat.metalness,
        tintedColor: origColor.clone().multiply(slateTarget),
      });
    }
  });

  // Pass 2: Single-atlas or generically named SkinnedMesh materials via bone mask + color gate.
  vrm.scene.traverse((obj) => {
    const skinned = obj as THREE.SkinnedMesh;
    if (!skinned.isSkinnedMesh) return;
    if (SKIP_ATLAS_MESH_RE.test(skinned.name ?? '')) return;

    const isArray = Array.isArray(skinned.material);
    const mats: THREE.Material[] = Array.isArray(skinned.material)
      ? [...skinned.material]
      : [skinned.material];
    let changed = false;

    for (let mi = 0; mi < mats.length; mi++) {
      const mat = mats[mi];
      if (!(mat instanceof THREE.MeshStandardMaterial)) continue;
      if (handledMaterials.has(mat)) continue;
      if (!mat.map) continue;
      if (EXCLUDED_MATERIAL_RE.test(mat.name ?? '') && !/body/i.test(mat.name ?? '')) continue;

      const maskAttr = skinned.geometry.getAttribute('aShirtMask') ?? buildShirtBoneMaskAttribute(skinned, includeBones, excludeBones);
      if (!maskAttr) continue;
      if (!skinned.geometry.getAttribute('aShirtMask')) {
        skinned.geometry.setAttribute('aShirtMask', maskAttr);
      }

      const cloned = mat.clone();
      cloned.name = `${mat.name || 'material'}_islClarity`;
      const uHandClarity = { value: 0 };
      const uShirtTarget = { value: slateTarget.clone() };
      shaderUniforms.push(uHandClarity);
      clonedMaterials.push(cloned);

      cloned.customProgramCacheKey = () => 'isl-shirt-clarity-v1';
      cloned.onBeforeCompile = (shader) => {
        shader.uniforms.uHandClarity = uHandClarity;
        shader.uniforms.uShirtTarget = uShirtTarget;

        shader.vertexShader = shader.vertexShader
          .replace(
            '#include <common>',
            '#include <common>\nattribute float aShirtMask;\nvarying float vShirtMask;',
          )
          .replace(
            '#include <begin_vertex>',
            '#include <begin_vertex>\nvShirtMask = aShirtMask;',
          );

        shader.fragmentShader = shader.fragmentShader
          .replace(
            '#include <common>',
            '#include <common>\nuniform float uHandClarity;\nuniform vec3 uShirtTarget;\nvarying float vShirtMask;',
          )
          .replace(
            '#include <map_fragment>',
            `#include <map_fragment>
            float islShirtBlend = 0.0;
            if (uHandClarity > 0.001 && vShirtMask > 0.001) {
              float islMaxC = max(diffuseColor.r, max(diffuseColor.g, diffuseColor.b));
              float islMinC = min(diffuseColor.r, min(diffuseColor.g, diffuseColor.b));
              float islSat = islMaxC > 0.001 ? (islMaxC - islMinC) / islMaxC : 0.0;
              float islLum = dot(diffuseColor.rgb, vec3(0.2126, 0.7152, 0.0722));
              float islBrightGate = smoothstep(0.14, 0.30, islLum);
              float islNeutralGate = 1.0 - smoothstep(0.14, 0.24, islSat);
              islShirtBlend = clamp(vShirtMask * islBrightGate * islNeutralGate * uHandClarity, 0.0, 1.0);
              float islShade = clamp(islLum / 0.62, 0.38, 1.28);
              vec3 islSlate = uShirtTarget * islShade;
              diffuseColor.rgb = mix(diffuseColor.rgb, islSlate, islShirtBlend);
            }`,
          )
          .replace(
            '#include <roughnessmap_fragment>',
            `#include <roughnessmap_fragment>
            roughnessFactor = mix(roughnessFactor, max(roughnessFactor, 0.88), islShirtBlend);`,
          );
      };
      cloned.needsUpdate = true;

      mats[mi] = cloned;
      changed = true;
    }

    if (changed) {
      skinned.material = isArray ? mats : mats[0];
    }
  });

  const setEnabled = (enabled: boolean) => {
    for (const entry of directTintEntries) {
      if (enabled) {
        entry.material.color.copy(entry.tintedColor);
        entry.material.roughness = Math.max(entry.origRoughness, 0.88);
        entry.material.metalness = Math.min(entry.origMetalness, 0.04);
      } else {
        entry.material.color.copy(entry.origColor);
        entry.material.roughness = entry.origRoughness;
        entry.material.metalness = entry.origMetalness;
      }
    }
    const targetVal = enabled ? 1.0 : 0.0;
    for (const u of shaderUniforms) {
      u.value = targetVal;
    }
  };

  const dispose = () => {
    for (const entry of directTintEntries) {
      entry.material.color.copy(entry.origColor);
      entry.material.roughness = entry.origRoughness;
      entry.material.metalness = entry.origMetalness;
    }
    directTintEntries.length = 0;
    shaderUniforms.length = 0;
    clonedMaterials.length = 0;
  };

  return { setEnabled, dispose };
}

/**
 * Shared GLTFLoader + VRMLoaderPlugin core helper used by both file uploads and URL auto-loading.
 * Automatically normalizes legacy VRM 0.x orientation via VRMUtils.rotateVRM0(vrm).
 */
async function loadVRMAvatarFromSource(sourceUrl: string, displayName: string, signal?:AbortSignal): Promise<LoadedVRMAvatar> {
  signal?.throwIfAborted();
  const manager = new THREE.LoadingManager();
  manager.setURLModifier((url) => {
    if (url.startsWith('blob:') || url.startsWith('data:')) return url;
    throw new Error('External avatar resource URLs are not allowed.');
  });
  const loader = new GLTFLoader(manager);
  loader.register((parser) => new VRMLoaderPlugin(parser));

  const gltf = await loader.loadAsync(sourceUrl).catch(()=>{throw new Error('Could not parse this local VRM model.');});
  try {
  signal?.throwIfAborted();
  const vrm = gltf.userData.vrm as VRM | undefined;
  if (!vrm) {
    throw new Error('The file does not contain a valid VRM humanoid model.');
  }

  const metaVersion = (vrm.meta as { metaVersion?: string } | undefined)?.metaVersion;
  const vrmVersion: '0.x' | '1.0' = metaVersion === '0' ? '0.x' : '1.0';

  VRMUtils.removeUnnecessaryVertices(gltf.scene);
  VRMUtils.combineSkeletons(gltf.scene);
  if (vrmVersion === '0.x') {
    VRMUtils.rotateVRM0(vrm);
  }

  vrm.scene.traverse((obj) => {
    obj.frustumCulled = false;
  });

  // Compute initial upper-body signing-envelope framing from actual normalized humanoid bones.
  vrm.scene.updateMatrixWorld(true);
  const headNode = vrm.humanoid.getNormalizedBoneNode('head');
  const chestNode = vrm.humanoid.getNormalizedBoneNode('chest') ?? vrm.humanoid.getNormalizedBoneNode('spine');
  const hipsNode = vrm.humanoid.getNormalizedBoneNode('hips');
  const lShoulderNode = vrm.humanoid.getNormalizedBoneNode('leftUpperArm') ?? vrm.humanoid.getNormalizedBoneNode('leftShoulder');
  const rShoulderNode = vrm.humanoid.getNormalizedBoneNode('rightUpperArm') ?? vrm.humanoid.getNormalizedBoneNode('rightShoulder');

  const headPos = new THREE.Vector3();
  const chestPos = new THREE.Vector3();
  const hipsPos = new THREE.Vector3();
  const lShoulderPos = new THREE.Vector3();
  const rShoulderPos = new THREE.Vector3();

  const box = new THREE.Box3().setFromObject(vrm.scene);
  if (headNode && chestNode) {
    headNode.getWorldPosition(headPos);
    chestNode.getWorldPosition(chestPos);
  } else {
    const size = box.getSize(new THREE.Vector3());
    const center = box.getCenter(new THREE.Vector3());
    headPos.set(center.x, box.max.y - size.y * 0.14, center.z);
    chestPos.set(center.x, box.min.y + size.y * 0.66, center.z);
  }

  if (hipsNode) {
    hipsNode.getWorldPosition(hipsPos);
  } else {
    hipsPos.set(chestPos.x, chestPos.y - 0.24, chestPos.z);
  }

  let shoulderWidth = 0.39;
  let centerX = chestPos.x;
  if (lShoulderNode && rShoulderNode) {
    lShoulderNode.getWorldPosition(lShoulderPos);
    rShoulderNode.getWorldPosition(rShoulderPos);
    shoulderWidth = Math.max(0.28, lShoulderPos.distanceTo(rShoulderPos));
    centerX = (lShoulderPos.x + rShoulderPos.x) * 0.5;
  }

  const crownOffset = Number.isFinite(box.max.y) ? Math.max(0.16, Math.min(0.32, box.max.y - headPos.y)) : 0.22;
  const maxY = headPos.y + crownOffset + 0.18;
  const minY = Math.max(headPos.y - 0.9, Math.min(hipsPos.y - 0.04, chestPos.y - 0.22));
  const halfHeight = Math.max(0.45, (maxY - minY) * 0.5);
  const halfWidth = shoulderWidth * 0.5 + 0.42 * (shoulderWidth / 0.39);
  const tanHalfV = Math.tan(THREE.MathUtils.degToRad(32) * 0.5);

  const framingCenter = new THREE.Vector3(centerX, (minY + maxY) * 0.5, (chestPos.z + headPos.z) * 0.5 + 0.08);
  const framingDistance = Math.max(1.15, Math.max(halfHeight / tanHalfV, halfWidth / tanHalfV) + 0.14);

  const shirtClarity = createShirtClarityController(vrm);
  const adapter = createVRMHumanoidAdapter(vrm, displayName, {
    setHandClarity: shirtClarity.setEnabled,
    disposeExtra: shirtClarity.dispose,
  });
  return { adapter, vrm, framingCenter, framingDistance, vrmVersion };
  }catch(err){
    // A parsed-but-invalid or cancelled model must not retain its scene resources.
    VRMUtils.deepDispose(gltf.scene);
    if(signal?.aborted)signal.throwIfAborted();
    throw new Error('Local file could not be prepared as a VRM humanoid model.');
  }
}

/**
 * Loads a user-dropped/uploaded .vrm file via GLTFLoader + VRMLoaderPlugin.
 * Automatically normalizes legacy VRM 0.x orientation via VRMUtils.rotateVRM0(vrm).
 */
export async function loadVRMAvatarFromFile(file: File, signal?:AbortSignal): Promise<LoadedVRMAvatar> {
  checkAvatarFileSelection(file);signal?.throwIfAborted();
  await validateLocalAvatar(file);signal?.throwIfAborted();
  const objectUrl = URL.createObjectURL(file);
  try {
    return await loadVRMAvatarFromSource(objectUrl, file.name, signal);
  } finally {
    URL.revokeObjectURL(objectUrl);
  }
}

/**
 * Loads a hosted/public .vrm avatar by URL (e.g. '/avatars/default.vrm').
 * Rejects HTML SPA fallback responses cleanly before invoking GLTFLoader.
 */
export async function loadVRMAvatarFromUrl(url: string, signal?:AbortSignal): Promise<LoadedVRMAvatar> {
  if (url !== LOCAL_AVATAR_URL) throw new Error('Only the explicit local avatar mount is allowed.');
  const timeout=AbortSignal.timeout(20_000);
  const requestSignal=signal?AbortSignal.any([signal,timeout]):timeout;
  const response = await fetch(url, { redirect: 'error', cache: 'no-store', credentials: 'same-origin', signal: requestSignal });
  if (!response.ok) {await response.body?.cancel().catch(()=>{});throw new Error(`Local VRM mount is unavailable (${response.status}).`);}
  if ((response.headers.get('content-type') ?? '').toLowerCase().includes('text/html')) {await response.body?.cancel().catch(()=>{});throw new Error('No local VRM is mounted.');}
  if (Number(response.headers.get('content-length')) > MAX_AVATAR_BYTES) {await response.body?.cancel().catch(()=>{});throw new Error('VRM exceeds 100 MiB.');}
  const reader=response.body?.getReader();
  if (!reader) throw new Error('Local avatar response has no body.');
  const chunks: BlobPart[]=[];
  let bytes=0;
  try {
    while (true) {
      const {value,done}=await reader.read(); if (done) break;
      bytes+=value.byteLength; if(bytes>MAX_AVATAR_BYTES) throw new Error('VRM exceeds 100 MiB.');
      chunks.push(new Uint8Array(value));
    }
  } finally { await reader.cancel().catch(()=>{});reader.releaseLock(); }
  const blob=new Blob(chunks,{type:'model/gltf-binary'});
  signal?.throwIfAborted();await validateLocalAvatar(blob);signal?.throwIfAborted();
  const objectUrl = URL.createObjectURL(blob);
  try {
    return await loadVRMAvatarFromSource(objectUrl, extractDisplayNameFromUrl(url), signal);
  } finally {
    URL.revokeObjectURL(objectUrl);
  }
}

/** Default framing target for the built-in studio preview signer. */
export const BUILTIN_FRAMING = {
  center: new THREE.Vector3(0, 1.38, 0.08),
  distance: 2.28,
};

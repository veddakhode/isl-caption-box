/**
 * TypeScript contract mirroring docs/DESIGN.md CaptionPlan JSON schema v1.0.0.
 * Consumed identically by packages/pipeline (Python) and apps/web (TypeScript).
 */

export type Vec3 = [number, number, number];

/** [thumb, index, middle, ring, pinky], normalized 0..1 (0 = extended, 1 = closed). */
export type FingerCurls = [number, number, number, number, number];

/** 21 MediaPipe hand landmarks in normalized image space [x, y, z]. */
export type HandLandmarks = Vec3[];

export type NMMTag =
  | 'neutral'
  | 'topic'
  | 'yn_question'
  | 'wh_question'
  | 'negation';

export type TokenType =
  | 'time'
  | 'topic'
  | 'sign'
  | 'fingerspell'
  | 'wh'
  | 'neg';

export type PoseSource =
  | 'lexicon'
  | 'procedural_baseline'
  | 'fingerspell_placeholder';

export type TranslationBackend =
  | 'indictrans2'
  | 'identity_en'
  | 'heuristic_fallback'
  | 'passthrough_demo';

export type UpperBodyBoneKey =
  | 'spine'
  | 'neck'
  | 'head'
  | 'left_shoulder'
  | 'left_elbow'
  | 'left_wrist'
  | 'right_shoulder'
  | 'right_elbow'
  | 'right_wrist';

export type UpperBodyPose = Record<UpperBodyBoneKey, Vec3>;

export interface FacePose {
  /** 0..1 */
  brow_raise: number;
  /** 0..1 */
  brow_furrow: number;
  /** 0..1 */
  blink: number;
  /** 0..1 */
  mouth_open: number;
  /** 0..1 */
  mouth_smile: number;
  /** -1..1 */
  head_nod: number;
  /** -1..1 */
  head_shake: number;
}

export interface PoseData {
  upper_body: UpperBodyPose;
  left_hand_curls: FingerCurls;
  right_hand_curls: FingerCurls;
  /** 0..1 */
  left_hand_spread: number;
  /** 0..1 */
  right_hand_spread: number;
  /** Euler XYZ radians */
  left_wrist_rot: Vec3;
  /** Euler XYZ radians */
  right_wrist_rot: Vec3;
  /** Optional 21 x [x, y, z] MediaPipe landmarks; takes priority over scalar curls when present. */
  left_hand_landmarks?: HandLandmarks | null;
  /** Optional 21 x [x, y, z] MediaPipe landmarks; takes priority over scalar curls when present. */
  right_hand_landmarks?: HandLandmarks | null;
  face: FacePose;
}

export interface GlossToken {
  gloss: string;
  token_type: TokenType;
  source_word: string;
  start_sec: number;
  end_sec: number;
  pose_source: PoseSource;
  /** Optional additive origin; old plan readers still see an unvalidated preview. */
  pose_origin?: 'neural_generated';
  nmm: NMMTag;
}

export interface Cue {
  id: string;
  index: number;
  start_sec: number;
  end_sec: number;
  source_text: string;
  english_text: string;
  gloss_tokens: GlossToken[];
  nmm_markers: NMMTag[];
}

export interface PoseFrame {
  t: number;
  cue_id: string | null;
  active_gloss: string | null;
  active_token_type: TokenType | null;
  pose: PoseData;
}

export interface CaptionPlan {
  version: '1.0.0';
  source_language: string;
  source_language_label: string;
  translation_backend: TranslationBackend;
  fps: number;
  duration_sec: number;
  cues: Cue[];
  frames: PoseFrame[];
  warnings: string[];
}

export type BoxSize = 'S' | 'M' | 'L';

export interface ActiveCueSnapshot {
  timeSec: number;
  cue: Cue | null;
  glossToken: GlossToken | null;
  frame: PoseFrame | null;
  dominantNmm: NMMTag;
  poseSource: PoseSource;
}

export interface ISLExportState {
  ready: boolean;
  timeSec: number;
  durationSec: number;
  fps: number;
  cueId: string | null;
  activeGloss: string | null;
  avatarMode: 'builtin' | 'vrm';
  avatarName: string;
  avatarError?: string | null;
  renderError?: string | null;
  /** Observed educational viewport guard-bone projection, not anatomy validation. */
  framing?: {maxAbsNdc:number;tracked:number;profile?:'lesson_eye_level';safe?:boolean;
    left?:number;right?:number;top?:number;bottom?:number;minDepth?:number;maxDepth?:number;
    supportCount?:number;preflightSamples?:number;anchorSource?:string;eyeY?:number;cameraY?:number;
    lookY?:number;distance?:number;aspect?:number;width?:number;height?:number;fov?:number};
  sourceLanguage: string;
  planVersion: string;
  translationBackend: TranslationBackend;
  exportMode: boolean;
}

export interface ISLExportAPI {
  ready: boolean;
  getDuration: () => number;
  getFps: () => number;
  setTime: (t: number) => void;
  loadPlan: (plan: CaptionPlan) => void;
  getState: () => ISLExportState;
}

declare global {
  interface Window {
    __ISL_EXPORT_API__?: ISLExportAPI;
  }
}

export const NMM_LABELS: Record<NMMTag, { badge: string; cue: string; tone: string }> = {
  neutral: {
    badge: 'NEUTRAL',
    cue: 'relaxed brow',
    tone: 'neutral',
  },
  topic: {
    badge: 'TOPIC',
    cue: 'raised brows',
    tone: 'topic',
  },
  yn_question: {
    badge: 'YN-Q',
    cue: 'raised brows + tilt',
    tone: 'question',
  },
  wh_question: {
    badge: 'WH-Q',
    cue: 'furrowed brows',
    tone: 'wh',
  },
  negation: {
    badge: 'NEG',
    cue: 'headshake',
    tone: 'negation',
  },
};

import { PLAN_LIMITS } from './planValidation.ts';
import type {
  CaptionPlan,
  Cue,
  FingerCurls,
  GlossToken,
  NMMTag,
  PoseData,
  PoseFrame,
  TokenType,
  TranslationBackend,
  Vec3,
} from './types.ts';

export interface ParsedSubtitleCue {
  start_sec: number;
  end_sec: number;
  text: string;
}

export interface DetectedLanguage {
  code: string;
  label: string;
  script: string;
}

const SCRIPT_LANGUAGE_TABLE: Array<{ regex: RegExp; code: string; label: string; script: string }> = [
  { regex: /[\u0B80-\u0BFF]/, code: 'tam_Taml', label: 'Tamil (தமிழ்)', script: 'Tamil' },
  { regex: /[\u0980-\u09FF]/, code: 'ben_Beng', label: 'Bengali (বাংলা)', script: 'Bengali' },
  { regex: /[\u0900-\u097F]/, code: 'hin_Deva', label: 'Hindi (हिन्दी)', script: 'Devanagari' },
  { regex: /[\u0C00-\u0C7F]/, code: 'tel_Telu', label: 'Telugu (తెలుగు)', script: 'Telugu' },
  { regex: /[\u0C80-\u0CFF]/, code: 'kan_Knda', label: 'Kannada (ಕನ್ನಡ)', script: 'Kannada' },
  { regex: /[\u0D00-\u0D7F]/, code: 'mal_Mlym', label: 'Malayalam (മലയാളം)', script: 'Malayalam' },
  { regex: /[\u0A80-\u0AFF]/, code: 'guj_Gujr', label: 'Gujarati (ગુજરાતી)', script: 'Gujarati' },
  { regex: /[\u0A00-\u0A7F]/, code: 'pan_Guru', label: 'Punjabi (ਪੰਜਾਬੀ)', script: 'Gurmukhi' },
  { regex: /[\u0B00-\u0B7F]/, code: 'ory_Orya', label: 'Odia (ଓଡ଼ିଆ)', script: 'Odia' },
  { regex: /[\u0600-\u06FF]/, code: 'urd_Arab', label: 'Urdu (اردو)', script: 'Arabic' },
  { regex: /[\uABC0-\uABFF]/, code: 'mni_Mtei', label: 'Manipuri (মৈতৈলোন্)', script: 'Meitei' },
];

export function detectLanguageOffline(text: string): DetectedLanguage {
  const counts = SCRIPT_LANGUAGE_TABLE.map((entry) => {
    const matches = text.match(new RegExp(entry.regex.source, 'g'));
    return { entry, count: matches ? matches.length : 0 };
  });
  counts.sort((a, b) => b.count - a.count);
  if (counts[0] && counts[0].count > 0) {
    const { code, label, script } = counts[0].entry;
    return { code, label, script };
  }
  return { code: 'eng_Latn', label: 'English', script: 'Latin' };
}

function parseTimestamp(raw: string): number {
  const match = /^(?:(\d{1,2}):)?(\d{2}):(\d{2})(?:[,.](\d{1,3}))?$/.exec(raw.trim());
  if (!match || Number(match[2]) >= 60 || Number(match[3]) >= 60) throw new Error('Invalid subtitle timestamp.');
  return Number(match[1] ?? 0) * 3600 + Number(match[2]) * 60 + Number(match[3]) + Number('0.' + (match[4] ?? '0'));
}

export function formatSrtTime(sec: number): string {
  const totalMs = Math.max(0, Math.round(sec * 1000));
  const h = Math.floor(totalMs / 3600000);
  const m = Math.floor((totalMs % 3600000) / 60000);
  const s = Math.floor((totalMs % 60000) / 1000);
  const ms = totalMs % 1000;
  const pad = (n: number, w = 2) => String(n).padStart(w, '0');
  return `${pad(h)}:${pad(m)}:${pad(s)},${pad(ms, 3)}`;
}

export function parseSubtitlesOrScript(input: string): {
  format: 'srt' | 'vtt' | 'text';
  cues: ParsedSubtitleCue[];
} {
  const normalized = input.replace(/\r\n/g, '\n').replace(/\r/g, '\n').trim();
  if (!normalized) return { format: 'text', cues: [] };

  const isVtt = /^WEBVTT\b/i.test(normalized);
  const hasArrows = /(?:^|\n)\s*\d{1,2}:\d{2}[^\n]*-->/.test(normalized);

  if (isVtt || hasArrows) {
    const body = isVtt ? normalized.replace(/^WEBVTT[^\n]*\n+/, '') : normalized;
    const blocks = body.split(/\n{2,}/);
    const cues: ParsedSubtitleCue[] = [];
    for (const block of blocks) {
      const lines = block
        .split('\n')
        .map((l) => l.trim())
        .filter(Boolean);
      if (isVtt && /^(NOTE(?:$|\s)|STYLE$|REGION$)/.test(lines[0] ?? '')) continue;
      const timeIdx = lines.findIndex((l) => l.includes('-->'));
      if (timeIdx === -1) continue;
      const timing = /^\s*((?:\d{1,2}:)?\d{2}:\d{2}[,.]\d{1,3})\s*-->\s*((?:\d{1,2}:)?\d{2}:\d{2}[,.]\d{1,3})(?:\s+.*)?$/.exec(lines[timeIdx]);
      if (!timing) throw new Error('Invalid subtitle cue timing.');
      const start = parseTimestamp(timing[1]);
      const rawEnd = parseTimestamp(timing[2]);
      if (rawEnd < start) throw new Error('Subtitle end precedes start.');
      const end = rawEnd === start ? start + .2 : rawEnd;
      const text = lines
        .slice(timeIdx + 1)
        .join(' ')
        .replace(/<[^>]+>/g, '')
        .trim();
      if (text) cues.push({ start_sec: start, end_sec: end, text });
    }
    if (!cues.length) throw new Error('No valid timed subtitle cues.');
    return { format: isVtt ? 'vtt' : 'srt', cues };
  }

  // Plain-text script: split cleanly on sentence delimiters or newlines.
  const sentences = normalized
    .split(/(?<=[.!?।॥])\s+|\n+/)
    .map((s) => s.trim())
    .filter(Boolean);

  let cursor = 0;
  const cues: ParsedSubtitleCue[] = sentences.map((text) => {
    const words = text.split(/\s+/).filter(Boolean).length;
    const dur = Math.max(2.2, Math.min(6.0, 1.15 + words * 0.44));
    const cue = { start_sec: round3(cursor), end_sec: round3(cursor + dur), text };
    cursor += dur + 0.35;
    return cue;
  });

  return { format: 'text', cues };
}

// Offline compact phrase/token dictionary for Indic preview glosses when IndicTrans2 backend is offline.
const INDIC_WORD_GLOSS_MAP: Record<string, string> = {
  // Hindi (Devanagari)
  नमस्ते: 'HELLO',
  कल: 'TOMORROW',
  आज: 'TODAY',
  अभी: 'NOW',
  मैं: 'I',
  हम: 'WE',
  आप: 'YOU',
  तुम: 'YOU',
  यह: 'THIS',
  वह: 'THAT',
  कहाँ: 'WHERE',
  क्या: 'WHAT',
  कब: 'WHEN',
  क्यों: 'WHY',
  कैसे: 'HOW',
  कौन: 'WHO',
  नहीं: 'NOT',
  मत: 'NOT',
  कृपया: 'PLEASE',
  धन्यवाद: 'THANK-YOU',
  अस्पताल: 'HOSPITAL',
  स्टेशन: 'STATION',
  ट्रेन: 'TRAIN',
  मदद: 'HELP',
  पानी: 'WATER',
  स्कूल: 'SCHOOL',
  जाऊँगा: 'GO',
  जाना: 'GO',
  जाता: 'GO',
  चाहिए: 'NEED',
  स्वागत: 'WELCOME',
  // Tamil
  வணக்கம்: 'HELLO',
  நன்றி: 'THANK-YOU',
  இன்று: 'TODAY',
  நாளை: 'TOMORROW',
  நான்: 'I',
  நீங்கள்: 'YOU',
  எங்கே: 'WHERE',
  என்ன: 'WHAT',
  எப்போது: 'WHEN',
  இல்லை: 'NOT',
  மருத்துவமனை: 'HOSPITAL',
  ரயில்: 'TRAIN',
  தயவுசெய்து: 'PLEASE',
  உதவி: 'HELP',
  தண்ணீர்: 'WATER',
  பள்ளி: 'SCHOOL',
  // Bengali
  নমস্কার: 'HELLO',
  ধন্যবাদ: 'THANK-YOU',
  আজ: 'TODAY',
  আগামীকাল: 'TOMORROW',
  আমি: 'I',
  আপনি: 'YOU',
  কোথায়: 'WHERE',
  কি: 'WHAT',
  কী: 'WHAT',
  কখন: 'WHEN',
  না: 'NOT',
  হাসপাতাল: 'HOSPITAL',
  ট্রেন: 'TRAIN',
  সাহায্য: 'HELP',
  জল: 'WATER',
  স্কুল: 'SCHOOL',
  দয়া: 'PLEASE',
};

const TIME_WORDS = new Set([
  'TODAY',
  'TOMORROW',
  'YESTERDAY',
  'NOW',
  'LATER',
  'TONIGHT',
  'MORNING',
  'EVENING',
  'NEXT',
  'WEEK',
  'MONDAY',
  'TUESDAY',
  'WEDNESDAY',
  'THURSDAY',
  'FRIDAY',
]);

const WH_WORDS = new Set(['WHO', 'WHAT', 'WHERE', 'WHEN', 'WHY', 'HOW', 'WHICH']);
const NEG_WORDS = new Set(['NOT', 'NO', 'NEVER', 'NONE', 'DONT', "DON'T", 'CANT', "CAN'T", 'WITHOUT', 'NOTHING']);
const STOP_WORDS = new Set(['A', 'AN', 'THE', 'IS', 'ARE', 'AM', 'WAS', 'WERE', 'BE', 'BEEN', 'TO', 'OF', 'AT', 'DO', 'DOES', 'DID', 'WILL', 'SHALL']);

const KNOWN_SIGNS = new Set([
  ...TIME_WORDS,
  ...WH_WORDS,
  ...NEG_WORDS,
  'HELLO',
  'WELCOME',
  'PLEASE',
  'THANK-YOU',
  'THANKS',
  'I',
  'YOU',
  'WE',
  'THEY',
  'HE',
  'SHE',
  'THIS',
  'THAT',
  'GO',
  'COME',
  'HELP',
  'NEED',
  'WANT',
  'KNOW',
  'UNDERSTAND',
  'LEARN',
  'READ',
  'WRITE',
  'SPEAK',
  'SIGN',
  'LANGUAGE',
  'INDIA',
  'INDIAN',
  'HOME',
  'SCHOOL',
  'HOSPITAL',
  'STATION',
  'TRAIN',
  'BUS',
  'WATER',
  'FOOD',
  'FRIEND',
  'FAMILY',
  'NAME',
  'GOOD',
  'HAPPY',
  'SAFE',
  'READY',
  'OPEN',
  'CLOSE',
  'START',
  'STOP',
  'WAIT',
  'LEFT',
  'RIGHT',
  'TIME',
  'WEATHER',
  'RAIN',
  'VIDEO',
  'CAPTION',
  'ACCESSIBLE',
  'EVERYONE',
]);

function round3(n: number): number {
  return Math.round(n * 1000) / 1000;
}

function hashString(s: string): number {
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return Math.abs(h);
}

/**
 * Lightweight rule-based ISL grammar reorderer:
 * [TIME] + [TOPIC] + Subject + Object + Verb/Predicate + [NEG / WH]
 * + Non-Manual Markers (yn_question, wh_question, negation, topic)
 */
export function buildGlossTokensOffline(
  text: string,
  startSec: number,
  endSec: number,
): { tokens: GlossToken[]; nmmMarkers: NMMTag[]; englishPreview: string } {
  const isQuestion = /[?？]\s*$/.test(text.trim());
  const rawTokens = text
    .replace(/[.,!?।॥;:"'()[\]{}]/g, ' ')
    .split(/\s+/)
    .map((w) => w.trim())
    .filter(Boolean);

  const timeBucket: Array<{ gloss: string; src: string }> = [];
  const coreBucket: Array<{ gloss: string; src: string }> = [];
  const negBucket: Array<{ gloss: string; src: string }> = [];
  const whBucket: Array<{ gloss: string; src: string }> = [];

  for (const word of rawTokens) {
    const mapped = INDIC_WORD_GLOSS_MAP[word] ?? null;
    const candidate = mapped ?? word;
    const upper = /^[A-Za-z0-9'-]+$/.test(candidate) ? candidate.toUpperCase() : '';
    if (!upper) {
      // Unmapped non-Latin word: keep readable token as fallback gloss.
      coreBucket.push({ gloss: word.toUpperCase(), src: word });
      continue;
    }
    if (STOP_WORDS.has(upper)) continue;
    const normalizedUpper = upper === 'THANKS' ? 'THANK-YOU' : upper;

    if (TIME_WORDS.has(normalizedUpper)) {
      timeBucket.push({ gloss: normalizedUpper, src: word });
    } else if (WH_WORDS.has(normalizedUpper)) {
      whBucket.push({ gloss: normalizedUpper, src: word });
    } else if (NEG_WORDS.has(normalizedUpper)) {
      negBucket.push({ gloss: 'NOT', src: word });
    } else {
      coreBucket.push({ gloss: normalizedUpper, src: word });
    }
  }

  const ordered: Array<{ gloss: string; src: string; type: TokenType }> = [];
  for (const t of timeBucket) ordered.push({ ...t, type: 'time' });

  coreBucket.forEach((item, idx) => {
    const isTopic = timeBucket.length === 0 && idx === 0 && coreBucket.length >= 3 && !isQuestion;
    const isProperLike = !KNOWN_SIGNS.has(item.gloss);
    ordered.push({
      ...item,
      type: isTopic ? 'topic' : isProperLike ? 'fingerspell' : 'sign',
    });
  });

  for (const n of negBucket) ordered.push({ ...n, type: 'neg' });
  for (const w of whBucket) ordered.push({ ...w, type: 'wh' });

  if (ordered.length === 0) {
    ordered.push({ gloss: 'PAUSE', src: text, type: 'sign' });
  }

  const hasWh = whBucket.length > 0;
  const hasNeg = negBucket.length > 0;
  const hasTopic = ordered.some((o) => o.type === 'topic');
  const isYn = isQuestion && !hasWh;

  const nmmMarkers: NMMTag[] = [];
  if (hasTopic) nmmMarkers.push('topic');
  if (hasNeg) nmmMarkers.push('negation');
  if (hasWh) nmmMarkers.push('wh_question');
  else if (isYn) nmmMarkers.push('yn_question');
  if (nmmMarkers.length === 0) nmmMarkers.push('neutral');

  const cueDuration = Math.max(0, endSec - startSec);
  const weightSum = ordered.reduce((acc, o) => acc + (o.type === 'fingerspell' ? 1.35 : 1), 0);
  let cursor = startSec;

  const tokens: GlossToken[] = ordered.map((item, idx) => {
    const weight = item.type === 'fingerspell' ? 1.35 : 1;
    const slice = (cueDuration * weight) / weightSum;
    const tStart = round3(cursor);
    const tEnd = round3(idx === ordered.length - 1 ? endSec : cursor + slice);
    cursor += slice;

    let nmm: NMMTag = 'neutral';
    if (item.type === 'wh' || hasWh) nmm = 'wh_question';
    if (item.type === 'neg') nmm = 'negation';
    else if (item.type === 'topic') nmm = 'topic';
    else if (isYn) nmm = 'yn_question';

    return {
      gloss: item.gloss,
      token_type: item.type,
      source_word: item.src,
      start_sec: tStart,
      end_sec: tEnd,
      pose_source: !KNOWN_SIGNS.has(item.gloss) ? 'fingerspell_placeholder' : 'procedural_baseline',
      nmm,
    };
  });

  const englishPreview = ordered.map((o) => o.gloss).join(' ');
  return { tokens, nmmMarkers, englishPreview };
}

interface ProceduralTarget {
  leftShoulder: Vec3;
  rightShoulder: Vec3;
  leftElbow: Vec3;
  rightElbow: Vec3;
  leftWrist: Vec3;
  rightWrist: Vec3;
  leftCurls: FingerCurls;
  rightCurls: FingerCurls;
  leftSpread: number;
  rightSpread: number;
  leftWristRot: Vec3;
  rightWristRot: Vec3;
  spine: Vec3;
  head: Vec3;
  browRaise: number;
  browFurrow: number;
  mouthOpen: number;
  mouthSmile: number;
  headNod: number;
  headShake: number;
  twoHanded: boolean;
}

const NEUTRAL_TARGET: ProceduralTarget = {
  leftShoulder: [0.02, -0.08, -0.06],
  rightShoulder: [0.02, 0.08, 0.06],
  leftElbow: [0, -0.1, -0.1],
  rightElbow: [0, 0.1, 0.1],
  leftWrist: [0, 0, 0],
  rightWrist: [0, 0, 0],
  leftCurls: [0.24, 0.22, 0.28, 0.34, 0.38],
  rightCurls: [0.24, 0.22, 0.28, 0.34, 0.38],
  leftSpread: 0.22,
  rightSpread: 0.22,
  leftWristRot: [0.18, -0.06, 0],
  rightWristRot: [0.18, 0.06, 0],
  spine: [0, 0, 0],
  head: [0, 0, 0],
  browRaise: 0.04,
  browFurrow: 0,
  mouthOpen: 0.02,
  mouthSmile: 0.14,
  headNod: 0,
  headShake: 0,
  twoHanded: true,
};

const NAMED_HANDSHAPES: Record<string, { curls: FingerCurls; spread: number; twoHanded?: boolean }> = {
  HELLO: { curls: [0.04, 0.02, 0.02, 0.04, 0.08], spread: 0.38, twoHanded: false },
  WELCOME: { curls: [0.08, 0.04, 0.04, 0.06, 0.08], spread: 0.3, twoHanded: true },
  'THANK-YOU': { curls: [0.06, 0.03, 0.03, 0.05, 0.07], spread: 0.12, twoHanded: false },
  PLEASE: { curls: [0.06, 0.03, 0.03, 0.04, 0.06], spread: 0.08, twoHanded: false },
  I: { curls: [0.78, 0.05, 0.88, 0.9, 0.92], spread: 0.1, twoHanded: false },
  YOU: { curls: [0.76, 0.04, 0.88, 0.9, 0.92], spread: 0.1, twoHanded: false },
  WE: { curls: [0.55, 0.06, 0.08, 0.86, 0.9], spread: 0.2, twoHanded: false },
  TODAY: { curls: [0.1, 0.05, 0.06, 0.08, 0.12], spread: 0.24, twoHanded: true },
  TOMORROW: { curls: [0.06, 0.1, 0.88, 0.9, 0.92], spread: 0.22, twoHanded: false },
  WHERE: { curls: [0.1, 0.06, 0.08, 0.12, 0.16], spread: 0.68, twoHanded: true },
  WHAT: { curls: [0.08, 0.05, 0.07, 0.1, 0.14], spread: 0.62, twoHanded: true },
  WHEN: { curls: [0.72, 0.04, 0.86, 0.9, 0.92], spread: 0.12, twoHanded: true },
  WHY: { curls: [0.1, 0.22, 0.2, 0.24, 0.28], spread: 0.48, twoHanded: false },
  NOT: { curls: [0.06, 0.04, 0.06, 0.1, 0.14], spread: 0.42, twoHanded: false },
  HELP: { curls: [0.08, 0.88, 0.9, 0.92, 0.94], spread: 0.1, twoHanded: true },
  HOSPITAL: { curls: [0.24, 0.06, 0.08, 0.86, 0.9], spread: 0.14, twoHanded: true },
  TRAIN: { curls: [0.78, 0.04, 0.05, 0.9, 0.92], spread: 0.06, twoHanded: true },
  WATER: { curls: [0.72, 0.05, 0.06, 0.06, 0.86], spread: 0.56, twoHanded: false },
  SCHOOL: { curls: [0.06, 0.03, 0.03, 0.04, 0.06], spread: 0.12, twoHanded: true },
  GOOD: { curls: [0.04, 0.9, 0.92, 0.92, 0.94], spread: 0.1, twoHanded: false },
  HAPPY: { curls: [0.08, 0.05, 0.05, 0.07, 0.1], spread: 0.34, twoHanded: true },
  STOP: { curls: [0.06, 0.03, 0.03, 0.04, 0.06], spread: 0.14, twoHanded: true },
  WAIT: { curls: [0.08, 0.04, 0.04, 0.06, 0.08], spread: 0.34, twoHanded: true },
  LEFT: { curls: [0.76, 0.04, 0.88, 0.9, 0.92], spread: 0.12, twoHanded: false },
  RIGHT: { curls: [0.76, 0.04, 0.88, 0.9, 0.92], spread: 0.12, twoHanded: false },
};

function targetForToken(token: GlossToken, phase01: number): ProceduralTarget {
  // An unknown sign is not an ISL fingerspelling sequence. Keep the avatar
  // neutral and retain the word in the text overlay.
  if (token.pose_source === 'fingerspell_placeholder') return NEUTRAL_TARGET;
  const h = hashString(token.gloss);
  const pick = (shift: number) => ((h >> shift) & 0xff) / 255;
  const preset = NAMED_HANDSHAPES[token.gloss];

  const wave = Math.sin(phase01 * Math.PI * 2);
  const stroke = Math.sin(Math.min(1, phase01) * Math.PI);

  let twoHanded = preset?.twoHanded ?? (token.token_type === 'sign' ? pick(0) > 0.38 : true);
  let rCurls: FingerCurls = preset?.curls ?? [
    0.12 + pick(1) * 0.66,
    0.04 + pick(3) * 0.28,
    0.06 + pick(5) * 0.82,
    0.22 + pick(7) * 0.7,
    0.28 + pick(9) * 0.66,
  ];
  let lCurls: FingerCurls = twoHanded
    ? ([...rCurls] as FingerCurls)
    : [0.28, 0.3, 0.36, 0.42, 0.46];
  let rSpread = preset?.spread ?? 0.14 + pick(11) * 0.52;
  let lSpread = twoHanded ? rSpread : 0.2;

  // Broadcast-interpreter chest-to-chin signing box (aligned to retarget.ts normalized bone axes
  // and strictly inside ENVELOPE_* so hands remain clearly readable in front of the dark torso).
  // Right arm: +Y lifts up, +Z tucks inward. Left arm: -Y lifts up, -Z tucks inward.
  let rShoulder: Vec3 = [
    round3((pick(2) - 0.35) * 0.07),
    round3(0.2 + pick(4) * 0.1),
    round3(0.02 + pick(6) * 0.07),
  ];
  let rElbow: Vec3 = [
    0.04,
    round3(0.2 + pick(8) * 0.08),
    round3(0.08 + pick(10) * 0.09),
  ];
  let lShoulder: Vec3 = twoHanded
    ? [
        round3((pick(2) - 0.35) * 0.06),
        round3(-(0.18 + pick(4) * 0.1)),
        round3(-(0.02 + pick(6) * 0.07)),
      ]
    : [0.02, -0.08, -0.06];
  let lElbow: Vec3 = twoHanded
    ? [
        0.04,
        round3(-(0.18 + pick(8) * 0.08)),
        round3(-(0.08 + pick(10) * 0.09)),
      ]
    : [0, -0.1, -0.1];

  let rWristRot: Vec3 = [0.58 + stroke * 0.18, 0.16 + wave * 0.14, -0.06];
  let lWristRot: Vec3 = twoHanded
    ? [0.58 + stroke * 0.18, -0.16 - wave * 0.14, 0.06]
    : [0.18, -0.06, 0];
  let spine: Vec3 = [0.02 * stroke, (pick(12) - 0.5) * 0.04, 0];
  let head: Vec3 = [0, 0, 0];
  let browRaise = 0.05;
  let browFurrow = 0;
  let mouthOpen = 0.05 + stroke * 0.12;
  let mouthSmile = 0.14;
  let headNod = 0.16 * stroke;
  let headShake = 0;

  if (token.token_type === 'time') {
    twoHanded = false;
    rShoulder = [0.02, 0.28 + stroke * 0.02, 0.06];
    rElbow = [0.04, 0.26 + stroke * 0.03, 0.14];
    rWristRot = [0.64, 0.18 + wave * 0.12, -0.06];
    lShoulder = [0.02, -0.08, -0.06];
    lElbow = [0, -0.1, -0.1];
    lWristRot = [0.18, -0.06, 0];
    lCurls = [0.28, 0.3, 0.36, 0.42, 0.46];
    lSpread = 0.2;
    headNod = 0.22 * stroke;
  } else if (token.token_type === 'topic') {
    browRaise = 0.78;
    head = [-0.04, 0.03, 0.04];
    spine = [0.025, 0.02, 0];
  } else if (token.token_type === 'wh') {
    twoHanded = true;
    lShoulder = [0.02, -0.24, -0.02];
    rShoulder = [0.02, 0.24, 0.02];
    lElbow = [0.04, -0.24, -0.1];
    rElbow = [0.04, 0.24, 0.1];
    lWristRot = [1.34, -0.2 - wave * 0.14, 0.06];
    rWristRot = [1.34, 0.2 + wave * 0.14, -0.06];
    lCurls = [0.08, 0.06, 0.08, 0.12, 0.16];
    rCurls = [0.08, 0.06, 0.08, 0.12, 0.16];
    lSpread = 0.64;
    rSpread = 0.64;
    browFurrow = 0.92;
    browRaise = 0;
    head = [0.04, 0, 0.06];
    mouthSmile = 0;
    mouthOpen = 0.14;
  } else if (token.token_type === 'neg') {
    twoHanded = false;
    rShoulder = [0.02, 0.3, 0.04];
    rElbow = [0.04, 0.28, 0.1 + wave * 0.06];
    rWristRot = [0.98, 0.26 + wave * 0.24, -0.06];
    rCurls = [0.06, 0.04, 0.06, 0.1, 0.14];
    rSpread = 0.4;
    lShoulder = [0.02, -0.08, -0.06];
    lElbow = [0, -0.1, -0.1];
    lWristRot = [0.18, -0.06, 0];
    lCurls = [0.28, 0.3, 0.36, 0.42, 0.46];
    lSpread = 0.2;
    browFurrow = 0.72;
    mouthSmile = 0;
    headShake = wave * 0.8;
  } else if (token.token_type === 'fingerspell') {
    twoHanded = true;
    const step = Math.floor(phase01 * Math.max(3, token.gloss.length));
    const sh = hashString(`${token.gloss}_${step}`);
    rCurls = [
      0.08 + ((sh >> 1) & 15) / 18,
      0.04 + ((sh >> 4) & 15) / 17,
      0.08 + ((sh >> 7) & 15) / 17,
      0.14 + ((sh >> 10) & 15) / 17,
      0.16 + ((sh >> 13) & 15) / 17,
    ];
    rShoulder = [0.02, 0.28, 0.08];
    rElbow = [0.04, 0.26, 0.16];
    rWristRot = [0.82, 0.22 + Math.sin(phase01 * Math.PI * 6) * 0.1, -0.05];
    lShoulder = [0.02, -0.18, -0.06];
    lElbow = [0.02, -0.18, -0.16];
    lWristRot = [0.36, -0.12, 0.05];
  }

  // Apply sentence-level NMM coloring smoothly across the cue.
  if (token.nmm === 'yn_question') {
    browRaise = Math.max(browRaise, 0.88);
    browFurrow = 0;
    head = [-0.06, head[1], 0.07];
    mouthSmile = 0.18;
  } else if (token.nmm === 'wh_question') {
    browFurrow = Math.max(browFurrow, 0.86);
    browRaise = Math.min(browRaise, 0.05);
    mouthSmile = 0;
  } else if (token.nmm === 'negation') {
    browFurrow = Math.max(browFurrow, 0.58);
    headShake = headShake || wave * 0.52;
    mouthSmile = 0;
  } else if (token.nmm === 'topic') {
    browRaise = Math.max(browRaise, 0.72);
  }

  // Broadcast-tuned iconic sign trajectories kept strictly inside chest-to-chin signing box.
  if (token.gloss === 'HELLO') {
    twoHanded = false;
    rShoulder = [-0.02, 0.32, 0.04];
    rElbow = [0.04, 0.3, 0.08 + wave * 0.05];
    rWristRot = [0.95, 0.24 + wave * 0.18, -0.08];
    lShoulder = [0.02, -0.08, -0.06];
    lElbow = [0, -0.1, -0.1];
    lWristRot = [0.18, -0.06, 0];
    lCurls = [0.28, 0.3, 0.36, 0.42, 0.46];
    lSpread = 0.2;
    mouthSmile = 0.52;
    browRaise = Math.max(browRaise, 0.22);
    headNod = 0.16 * stroke;
  } else if (token.gloss === 'WELCOME') {
    twoHanded = true;
    rShoulder = [0.02, 0.24, 0.02 + stroke * 0.04];
    lShoulder = [0.02, -0.24, -(0.02 + stroke * 0.04)];
    rElbow = [0.04, 0.26, 0.12 + stroke * 0.04];
    lElbow = [0.04, -0.26, -(0.12 + stroke * 0.04)];
    rWristRot = [1.14, 0.2, -0.06];
    lWristRot = [1.14, -0.2, 0.06];
    mouthSmile = 0.46;
    headNod = 0.2 * stroke;
  } else if (token.gloss === 'THANK-YOU') {
    twoHanded = false;
    rShoulder = [0.06, 0.3 - stroke * 0.04, 0.1 - stroke * 0.04];
    rElbow = [0.04, 0.28 - stroke * 0.04, 0.16 - stroke * 0.04];
    rWristRot = [0.65 + stroke * 0.18, 0.2, -0.08];
    lShoulder = [0.02, -0.08, -0.06];
    lElbow = [0, -0.1, -0.1];
    lWristRot = [0.18, -0.06, 0];
    lCurls = [0.28, 0.3, 0.36, 0.42, 0.46];
    lSpread = 0.2;
    mouthSmile = 0.56;
    headNod = 0.32 * stroke;
  } else if (token.gloss === 'PLEASE') {
    twoHanded = false;
    rShoulder = [0.06, 0.26 + wave * 0.03, 0.1 + stroke * 0.02];
    rElbow = [0.04, 0.26 + Math.cos(phase01 * Math.PI * 2) * 0.03, 0.18];
    rWristRot = [0.78, 0.2, -0.06];
    mouthSmile = 0.28;
    headNod = 0.18 * stroke;
  } else if (token.gloss === 'TOMORROW') {
    twoHanded = false;
    rShoulder = [0.02, 0.29 + stroke * 0.03, 0.06];
    rElbow = [0.04, 0.26 + stroke * 0.04, 0.14];
    rWristRot = [0.68, 0.18 + wave * 0.14, -0.06];
    lShoulder = [0.02, -0.08, -0.06];
    lElbow = [0, -0.1, -0.1];
    lWristRot = [0.18, -0.06, 0];
    lCurls = [0.28, 0.3, 0.36, 0.42, 0.46];
    lSpread = 0.2;
    headNod = 0.22 * stroke;
  } else if (token.gloss === 'TRAIN') {
    // Two-handed parallel rail motion squarely in front of the torso (no wide outward jab).
    twoHanded = true;
    rShoulder = [0.04, 0.24, 0.08];
    rElbow = [0.04, 0.26, 0.16 + stroke * 0.04];
    rWristRot = [0.58, 0.18 + wave * 0.08, -0.06];
    lShoulder = [0.02, -0.18, -0.08];
    lElbow = [0.02, -0.2, -0.16];
    lWristRot = [0.42, -0.14, 0.05];
    lCurls = [0.12, 0.06, 0.06, 0.08, 0.1];
    lSpread = 0.1;
  } else if (token.gloss === 'STOP') {
    twoHanded = true;
    rShoulder = [0.04, 0.3 - stroke * 0.06, 0.06];
    rElbow = [0.06, 0.28 - stroke * 0.04, 0.12];
    rWristRot = [0.95, 0.28, -0.05];
    lShoulder = [0.02, -0.16, -0.08];
    lElbow = [0.02, -0.14, -0.16];
    lWristRot = [0.35, -0.1, 0.05];
    browFurrow = Math.max(browFurrow, 0.25);
    headNod = 0.22 * stroke;
  } else if (token.gloss === 'WAIT') {
    twoHanded = true;
    rShoulder = [0.02, 0.26 - stroke * 0.03, 0.04];
    lShoulder = [0.02, -0.26 + stroke * 0.03, -0.04];
    rElbow = [0.04, 0.26, 0.1];
    lElbow = [0.04, -0.26, -0.1];
    rWristRot = [0.88, 0.22 + wave * 0.08, -0.05];
    lWristRot = [0.88, -0.22 - wave * 0.08, 0.05];
  } else if (token.gloss === 'LEFT') {
    twoHanded = false;
    rShoulder = [0.04, 0.26, 0.1];
    rElbow = [0.02, 0.24, 0.2 + stroke * 0.03];
    rWristRot = [0.68, 0.18 + stroke * 0.1, -0.08];
    lShoulder = [0.02, -0.08, -0.06];
    lElbow = [0, -0.1, -0.1];
    lWristRot = [0.18, -0.06, 0];
    lCurls = [0.28, 0.3, 0.36, 0.42, 0.46];
    lSpread = 0.2;
    head = [head[0], 0.05 * stroke, head[2]];
  } else if (token.gloss === 'RIGHT') {
    twoHanded = false;
    rShoulder = [0, 0.26, 0];
    rElbow = [0.02, 0.24, 0.04 + (1 - stroke) * 0.03];
    rWristRot = [0.68, 0.18 - stroke * 0.08, 0.04];
    lShoulder = [0.02, -0.08, -0.06];
    lElbow = [0, -0.1, -0.1];
    lWristRot = [0.18, -0.06, 0];
    lCurls = [0.28, 0.3, 0.36, 0.42, 0.46];
    lSpread = 0.2;
    head = [head[0], -0.05 * stroke, head[2]];
  }

  return {
    leftShoulder: lShoulder,
    rightShoulder: rShoulder,
    leftElbow: lElbow,
    rightElbow: rElbow,
    leftWrist: [0, 0, 0],
    rightWrist: [0, 0, 0],
    leftCurls: lCurls,
    rightCurls: rCurls,
    leftSpread: lSpread,
    rightSpread: rSpread,
    leftWristRot: lWristRot,
    rightWristRot: rWristRot,
    spine,
    head,
    browRaise,
    browFurrow,
    mouthOpen,
    mouthSmile,
    headNod,
    headShake,
    twoHanded,
  };
}

function lerp(a: number, b: number, t: number): number {
  return a + (b - a) * t;
}

function lerpVec3(a: Vec3, b: Vec3, t: number): Vec3 {
  return [round3(lerp(a[0], b[0], t)), round3(lerp(a[1], b[1], t)), round3(lerp(a[2], b[2], t))];
}

function lerpCurls(a: FingerCurls, b: FingerCurls, t: number): FingerCurls {
  return [
    round3(lerp(a[0], b[0], t)),
    round3(lerp(a[1], b[1], t)),
    round3(lerp(a[2], b[2], t)),
    round3(lerp(a[3], b[3], t)),
    round3(lerp(a[4], b[4], t)),
  ];
}

function easeInOutCubic(x: number): number {
  return x < 0.5 ? 4 * x * x * x : 1 - Math.pow(-2 * x + 2, 3) / 2;
}

function targetToPoseData(t: ProceduralTarget, timeSec: number): PoseData {
  // Subtle natural breathing + periodic blinks (~every 3.7s).
  const breath = Math.sin(timeSec * 1.45) * 0.018;
  const blinkCycle = timeSec % 3.7;
  const blink = blinkCycle > 3.52 ? Math.sin(((blinkCycle - 3.52) / 0.18) * Math.PI) : 0;

  return {
    upper_body: {
      spine: [round3(t.spine[0] + breath * 0.7), t.spine[1], t.spine[2]],
      neck: [0, 0, 0],
      head: t.head,
      left_shoulder: [round3(t.leftShoulder[0] + breath * 0.4), t.leftShoulder[1], t.leftShoulder[2]],
      left_elbow: t.leftElbow,
      left_wrist: t.leftWrist,
      right_shoulder: [round3(t.rightShoulder[0] + breath * 0.4), t.rightShoulder[1], t.rightShoulder[2]],
      right_elbow: t.rightElbow,
      right_wrist: t.rightWrist,
    },
    left_hand_curls: t.leftCurls,
    right_hand_curls: t.rightCurls,
    left_hand_spread: round3(t.leftSpread),
    right_hand_spread: round3(t.rightSpread),
    left_wrist_rot: t.leftWristRot,
    right_wrist_rot: t.rightWristRot,
    face: {
      brow_raise: round3(t.browRaise),
      brow_furrow: round3(t.browFurrow),
      blink: round3(Math.max(0, Math.min(1, blink))),
      mouth_open: round3(t.mouthOpen),
      mouth_smile: round3(t.mouthSmile),
      head_nod: round3(t.headNod),
      head_shake: round3(t.headShake),
    },
  };
}

function blendTargets(a: ProceduralTarget, b: ProceduralTarget, k: number): ProceduralTarget {
  const e = easeInOutCubic(Math.max(0, Math.min(1, k)));
  return {
    leftShoulder: lerpVec3(a.leftShoulder, b.leftShoulder, e),
    rightShoulder: lerpVec3(a.rightShoulder, b.rightShoulder, e),
    leftElbow: lerpVec3(a.leftElbow, b.leftElbow, e),
    rightElbow: lerpVec3(a.rightElbow, b.rightElbow, e),
    leftWrist: lerpVec3(a.leftWrist, b.leftWrist, e),
    rightWrist: lerpVec3(a.rightWrist, b.rightWrist, e),
    leftCurls: lerpCurls(a.leftCurls, b.leftCurls, e),
    rightCurls: lerpCurls(a.rightCurls, b.rightCurls, e),
    leftSpread: lerp(a.leftSpread, b.leftSpread, e),
    rightSpread: lerp(a.rightSpread, b.rightSpread, e),
    leftWristRot: lerpVec3(a.leftWristRot, b.leftWristRot, e),
    rightWristRot: lerpVec3(a.rightWristRot, b.rightWristRot, e),
    spine: lerpVec3(a.spine, b.spine, e),
    head: lerpVec3(a.head, b.head, e),
    browRaise: lerp(a.browRaise, b.browRaise, e),
    browFurrow: lerp(a.browFurrow, b.browFurrow, e),
    mouthOpen: lerp(a.mouthOpen, b.mouthOpen, e),
    mouthSmile: lerp(a.mouthSmile, b.mouthSmile, e),
    headNod: lerp(a.headNod, b.headNod, e),
    headShake: lerp(a.headShake, b.headShake, e),
    twoHanded: e < 0.5 ? a.twoHanded : b.twoHanded,
  };
}

/**
 * Generates smooth 30fps procedural baseline preview frames from cues & gloss tokens.
 * Clearly labeled as procedural_baseline — not native Deaf-signer motion capture.
 */
export function generatePoseFramesForCues(cues: Cue[], durationSec: number, fps = 30): PoseFrame[] {
  if (!Number.isInteger(fps) || fps < 1 || fps > 120 || !Number.isFinite(durationSec) || durationSec < 0 || durationSec > PLAN_LIMITS.seconds ||
      cues.length > PLAN_LIMITS.cues || Math.ceil(durationSec * fps) + 1 > PLAN_LIMITS.frames) throw new Error('Preview timeline exceeds limits.');
  const frameCount = Math.max(1, Math.ceil(durationSec * fps) + 1);
  const frames: PoseFrame[] = [];

  for (let i = 0; i < frameCount; i++) {
    const t = round3(Math.min(durationSec, i / fps));
    const cue = cues.find((c) => t >= c.start_sec && t <= c.end_sec) ?? null;

    if (!cue || cue.gloss_tokens.length === 0) {
      frames.push({
        t,
        cue_id: cue?.id ?? null,
        active_gloss: null,
        active_token_type: null,
        pose: targetToPoseData(NEUTRAL_TARGET, t),
      });
      continue;
    }

    const tokIdx = cue.gloss_tokens.findIndex((g) => t >= g.start_sec && t <= g.end_sec);
    const activeIdx = tokIdx === -1 ? cue.gloss_tokens.length - 1 : tokIdx;
    const tok = cue.gloss_tokens[activeIdx];
    const prevTok = activeIdx > 0 ? cue.gloss_tokens[activeIdx - 1] : null;
    const tokDur = Math.max(0.15, tok.end_sec - tok.start_sec);
    const localPhase = Math.max(0, Math.min(1, (t - tok.start_sec) / tokDur));

    const currentTarget = targetForToken(tok, localPhase);
    const prevTarget = prevTok ? targetForToken(prevTok, 1) : NEUTRAL_TARGET;

    // Smooth 26% blend-in at the start of every gloss token so transitions flow organically.
    const blendWindow = 0.26;
    const target = localPhase < blendWindow ? blendTargets(prevTarget, currentTarget, localPhase / blendWindow) : currentTarget;

    frames.push({
      t,
      cue_id: cue.id,
      active_gloss: tok.gloss,
      active_token_type: tok.token_type,
      pose: targetToPoseData(target, t),
    });
  }

  return frames;
}

export function buildCaptionPlanOffline(rawInput: string, fps = 30): CaptionPlan {
  if (rawInput.length > PLAN_LIMITS.text) throw new Error('Caption text exceeds preview limit.');
  const { format, cues: rawCues } = parseSubtitlesOrScript(rawInput);
  if (rawCues.length > PLAN_LIMITS.cues) throw new Error('Too many preview cues.');
  const fullText = rawCues.map((c) => c.text).join(' ');
  const detected = detectLanguageOffline(fullText);

  const cues: Cue[] = rawCues.map((rc, idx) => {
    const { tokens, nmmMarkers } = buildGlossTokensOffline(rc.text, rc.start_sec, rc.end_sec);
    return {
      id: `cue_${idx + 1}`,
      index: idx + 1,
      start_sec: round3(rc.start_sec),
      end_sec: round3(rc.end_sec),
      source_text: rc.text,
      english_text: detected.code === 'eng_Latn' ? rc.text : '',
      gloss_tokens: tokens,
      nmm_markers: nmmMarkers,
    };
  });

  const durationSec = round3(Math.max(1.5, ...(cues.length ? cues.map(c => c.end_sec) : [2.0])) + 0.45);
  const frames = generatePoseFramesForCues(cues, durationSec, fps);
  const translationBackend: TranslationBackend =
    detected.code === 'eng_Latn' ? 'identity_en' : 'heuristic_fallback';

  const warnings: string[] = [
    'Baseline Preview only: offline poses are not verified ISL. Enable the Pipeline API for loaded sign captures. Missing signs remain text-only.',
  ];
  if (detected.code !== 'eng_Latn') {
    warnings.unshift(
      `Offline heuristic preview for ${detected.label}. Enable "Use Pipeline API" with IndicTrans2 running at /api/plan for full 22-language neural pivot translation.`,
    );
  }
  if (format === 'text' && cues.length > 0) {
    warnings.push('Input parsed as plain script with estimated reading-pace cue timings.');
  }

  return {
    version: '1.0.0',
    source_language: detected.code,
    source_language_label: detected.label,
    translation_backend: translationBackend,
    fps,
    duration_sec: durationSec,
    cues,
    frames,
    warnings,
  };
}

export function captionPlanToSrt(plan: CaptionPlan): string {
  return plan.cues
    .map((cue, idx) => {
      const glossLine = cue.gloss_tokens.map((g) => g.gloss).join(' ');
      const nmmLine = cue.nmm_markers.filter((m) => m !== 'neutral').map((m) => m.toUpperCase()).join(', ');
      const unavailable = cue.gloss_tokens.length === 0 || cue.gloss_tokens.some((g) => g.pose_source === 'fingerspell_placeholder');
    const label = unavailable ? 'ISL PREVIEW (SIGNING INCOMPLETE)' : 'ISL PREVIEW (UNVALIDATED)';
    const meta = nmmLine ? `[${label}: ${glossLine} | ${nmmLine}]` : `[${label}: ${glossLine}]`;
      return `${idx + 1}\n${formatSrtTime(cue.start_sec)} --> ${formatSrtTime(cue.end_sec)}\n${cue.source_text}\n${meta}`;
    })
    .join('\n\n')
    .concat('\n');
}

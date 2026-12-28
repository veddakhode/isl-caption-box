// Node 24 can read the project's TypeScript modules without bundling.
import assert from 'node:assert/strict';
import {
  buildCaptionPlanOffline,
  buildGlossTokensOffline,
  generatePoseFramesForCues,
  captionPlanToSrt,
} from '../apps/web/src/subtitles.ts';

const unknown = buildCaptionPlanOffline('Quantum');
const token = unknown.cues[0].gloss_tokens[0];
assert.equal(token.pose_source, 'fingerspell_placeholder');
assert.ok(unknown.warnings.some(w => w.includes('text-only')));
const rest = generatePoseFramesForCues([], unknown.duration_sec);
const middle = unknown.frames.find(f => f.active_gloss === 'QUANTUM' && f.t > 0.3);
const idle = rest.find(f => f.t === middle.t);
assert.deepEqual(middle.pose, idle.pose);
assert.match(captionPlanToSrt(unknown), /SIGNING INCOMPLETE/);

const short = buildGlossTokensOffline('Hello welcome', 1, 1.25).tokens;
assert.ok(short.every(t => t.start_sec >= 1 && t.end_sec <= 1.25 && t.start_sec <= t.end_sec));

const untranslated = buildCaptionPlanOffline('असाधारण क्वांटम पदार्थ');
assert.equal(untranslated.cues[0].english_text, '');
assert.ok(untranslated.cues[0].gloss_tokens.every(t => t.pose_source === 'fingerspell_placeholder'));

console.log('Offline frontend planner: 7 reliability assertions passed');

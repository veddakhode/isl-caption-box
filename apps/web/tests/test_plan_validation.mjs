import assert from 'node:assert/strict';
import fs from 'node:fs';
import { parseCaptionPlan,readPlanResponse,PLAN_LIMITS } from '../src/planValidation.ts';
import { SAMPLE_PLANS } from '../src/samplePlans.ts';
import { buildCaptionPlanOffline,parseSubtitlesOrScript,generatePoseFramesForCues } from '../src/subtitles.ts';
import { registerExportHook } from '../src/exportHook.ts';
const timed='1\n00:00:00,250   --> 00:00:01,500\nHello!\n\n2\n00:00:03,000 --> 00:00:03,200\nThanks.';
const parsed=parseSubtitlesOrScript(timed);
assert.equal(parsed.format,'srt');assert.deepEqual(parsed.cues.map(c=>[c.start_sec,c.end_sec]),[[.25,1.5],[3,3.2]]);
assert.deepEqual(parseSubtitlesOrScript('WEBVTT\n\n00:01.100 --> 00:02.200 align:start\nHello!').cues.map(c=>[c.start_sec,c.end_sec]),[[1.1,2.2]]);
assert.ok(parseCaptionPlan(buildCaptionPlanOffline(timed)));
for(const t of ['00:00:04,000 --> 00:00:03,000','00:00:00,000 --> invalid','00:00:61,000 --> 00:01:03,000'])assert.throws(()=>parseSubtitlesOrScript('1\n'+t+'\nHello!'));
assert.throws(()=>buildCaptionPlanOffline('1\n00:00:00,000 --> 09:00:00,000\nHello!'),/limit/);
assert.throws(()=>generatePoseFramesForCues([],301,30),/limit/);
const good=buildCaptionPlanOffline('Hello! Thank you.');
assert.ok(parseCaptionPlan(good));
for(const {plan} of SAMPLE_PLANS)assert.ok(parseCaptionPlan(plan));
for(const file of ['test_en_srt_plan','sample_hi_plan','real_include_plan']){
  const plan=JSON.parse(fs.readFileSync(new URL('../../../data/'+file+'.json',import.meta.url),'utf8'));
  assert.ok(parseCaptionPlan(plan),file);
}
const mutations=[
  p=>p.fps=0,p=>p.fps=30.5,p=>p.duration_sec=Infinity,p=>p.duration_sec=301,p=>p.duration_sec=-1,
  p=>p.translation_backend='native_verified',p=>p.source_language='',p=>p.warnings=[{}],
  p=>p.cues=[null],p=>p.cues[0].index=0,p=>p.cues[1].id=p.cues[0].id,
  p=>p.cues[0].end_sec=999,p=>p.cues[0].start_sec=-1,p=>p.cues[0].nmm_markers=[],
  p=>p.cues[0].gloss_tokens[0].end_sec=999,p=>p.cues[0].gloss_tokens[0].pose_source='verified',
  p=>p.cues[0].gloss_tokens[0].pose_origin='wrong',p=>{p.cues[0].gloss_tokens[0].pose_origin='neural_generated';p.cues[0].gloss_tokens[0].pose_source='lexicon';},
  p=>p.frames[0].pose=null,p=>p.frames[0].pose.upper_body.head=[1,2],p=>p.frames[0].pose.upper_body.head=[1,2,NaN],
  p=>p.frames[0].pose.upper_body.head=[1,2,1e30],p=>p.frames[0].pose.left_hand_curls=[0,0,0,0,2],
  p=>p.frames[0].pose.right_hand_spread=-1,p=>p.frames[0].pose.face.blink=Infinity,p=>p.frames[0].pose.face.head_nod=2,
  p=>p.frames[0].pose.left_hand_landmarks=[[0,0,0]],p=>p.frames[0].pose.right_hand_landmarks=Array(21).fill([1e300,0,0]),
  p=>p.frames[0].t=-1,p=>p.frames[3].t=0,p=>p.frames[0].cue_id='missing',
  p=>p.frames[0].active_gloss='made up',p=>p.frames[0].active_token_type='unknown',
  p=>p.frames.splice(2,8),p=>p.frames.splice(-10),p=>p.frames=[],p=>p.frames=Array(PLAN_LIMITS.frames+1).fill(p.frames[0])
];
for(const mutate of mutations){const p=structuredClone(good);mutate(p);assert.equal(parseCaptionPlan(p),null,mutate.toString());}
const legacy=structuredClone(good);legacy.cues[0].gloss_tokens[0].pose_source='lexicon';legacy.warnings.push('Frames exported from decoded L3 neural pose sequence');
const migrated=parseCaptionPlan(legacy);assert.equal(migrated.cues[0].gloss_tokens[0].pose_origin,'neural_generated');assert.equal(migrated.cues[0].gloss_tokens[0].pose_source,'procedural_baseline');assert.equal(legacy.cues[0].gloss_tokens[0].pose_source,'lexicon');
assert.ok(await readPlanResponse(new Response(JSON.stringify(good))));
assert.equal(await readPlanResponse(new Response('{broken')),null);
assert.equal(await readPlanResponse(new Response('{}',{headers:{'Content-Length':String(PLAN_LIMITS.bytes+1)}})),null);
let cancelled=false,reads=0;const chunk=new Uint8Array(1024*1024);
const stream=new ReadableStream({pull(controller){reads++;controller.enqueue(chunk);},cancel(){cancelled=true;}});
assert.equal(await readPlanResponse(new Response(stream)),null);assert.ok(cancelled&&reads<=67);
let loaded=good,time=0;globalThis.window={};registerExportHook({getDuration:()=>loaded.duration_sec,getFps:()=>loaded.fps,setTime:t=>{time=t;},loadPlan:p=>{loaded=p;},getState:()=>({ready:true})});
assert.throws(()=>window.__ISL_EXPORT_API__.loadPlan({version:'1.0.0'}),/Rejected invalid/);assert.equal(loaded,good);
window.__ISL_EXPORT_API__.loadPlan(legacy);assert.equal(loaded.cues[0].gloss_tokens[0].pose_origin,'neural_generated');
window.__ISL_EXPORT_API__.setTime(1e9);assert.equal(time,loaded.duration_sec);
console.log('Accepted 4 sample plans, 3 archived fixture plans, generated offline plan; rejected '+mutations.length+' malformed cases, invalid streamed JSON, oversized body; legacy migration and export non-mutation passed.');

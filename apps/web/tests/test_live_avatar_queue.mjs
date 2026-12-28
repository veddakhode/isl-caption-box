import assert from 'node:assert/strict';
import { LiveAvatarQueue } from '../src/liveAvatarQueue.ts';
import { readBoundedStreamPlanResponse } from '../src/streamPlanResponse.ts';

const scope = { streamKey: 'opaque-client-key', generation: 0 };
const cue = (index, text='Second.', pose_source='lexicon') => ({
  cue_index:index, cue_id:`stream-${String(index).padStart(4,'0')}`, start_sec:index*2, end_sec:index*2+1,
  source_text:text, english_text:text, source_language:'eng_Latn', source_language_label:'English',
  translation_backend:'identity_en', flush_reason:'sentence_boundary', warnings:[], nmm_markers:['neutral'],
  gloss_tokens:[{ gloss:'SECOND',source_word:text,token_type:'sign',pose_source,nmm:'neutral',start_sec:index*2,end_sec:index*2+1 }],
});
const exactPlan = (clause, fps=30) => ({
  source_language:clause.source_language, source_language_label:clause.source_language_label,
  translation_backend:clause.translation_backend, fps, duration_sec:clause.end_sec-clause.start_sec,
  cues:[{id:clause.cue_id,index:clause.cue_index,start_sec:0,end_sec:1,source_text:clause.source_text,
    english_text:clause.english_text,nmm_markers:clause.nmm_markers,
    gloss_tokens:clause.gloss_tokens.map(t=>({...t,start_sec:t.start_sec-clause.start_sec,end_sec:t.end_sec-clause.start_sec}))}],
  frames:[{t:0,cue_id:clause.cue_id,active_gloss:'SECOND',active_token_type:'sign'}], warnings:[],
});
const event = (...clauses) => ({type:'emitted',scope,clauses});
const spin = async (condition, max=500) => {
  for(let i=0;i<max/5;i++) {
    if(condition())return;
    await new Promise(r=>setTimeout(r,5));
  }
  throw Error('condition not reached');
};
const pending = [];
const queue = new LiveAvatarQueue({
  fetchPlan: (req, signal) => new Promise(resolve => pending.push({req, signal, resolve})),
  validatePlan: value => value,
});
queue.accept(event(cue(1)));
assert.equal(pending.length,0,'disabled queue must not fetch');
queue.setEnabled(true);
queue.accept(event(cue(1),cue(2),cue(3,'Unknown.','fingerspell_placeholder')));
assert.equal(pending.length,1);
assert.equal(queue.getSnapshot().pendingCount,3);
pending[0].resolve({kind:'captured_preview',plan:exactPlan(pending[0].req.clause),warnings:['preview']});
await spin(()=>queue.getSnapshot().active?.clause.cue_index===1);
assert.equal(queue.getSnapshot().active.kind,'captured_preview');
queue.accept(event(cue(1),cue(2))); // duplicates, not new utterances
assert.equal(queue.getSnapshot().pendingCount,2);
const activeKey=queue.getSnapshot().active.key;
queue.setPaused(true);
queue.finish(activeKey);
assert.equal(pending.length,1);
queue.setPaused(false);
assert.equal(pending.length,2);
queue.finish(activeKey); // stale completion cannot affect next
pending[1].resolve({kind:'captured_preview',plan:exactPlan(pending[1].req.clause),warnings:[]});
await spin(()=>queue.getSnapshot().active?.clause.cue_index===2);
assert.equal(queue.getSnapshot().active.clause.source_text,'Second.'); // genuine repeat
queue.finish(queue.getSnapshot().active.key);
pending[2].resolve({kind:'text_only',warnings:['unsupported']});
await spin(()=>queue.getSnapshot().active?.clause.cue_index===3);
assert.equal(queue.getSnapshot().active.kind,'text_only');
assert.equal(queue.getSnapshot().active.plan,null);
queue.finish(queue.getSnapshot().active.key);
assert.equal(queue.getSnapshot().active,null);

queue.accept(event(cue(5)));
assert.match(queue.getSnapshot().halted,/Missing live cue/);
assert.equal(pending.length,3);
queue.accept(event(cue(4),cue(5)));
assert.equal(pending.length,3,'halted queue cannot silently skip gap');
queue.accept({type:'clear',reason:'reset'});
assert.equal(queue.getSnapshot().halted,null);
queue.accept({...event(cue(1)),scope:{...scope,generation:1}});
assert.equal(pending.length,4);
queue.accept({type:'clear',reason:'disconnect'});
assert.equal(pending[3].signal.aborted,true);
pending[3].resolve({kind:'captured_preview',plan:exactPlan(pending[3].req.clause),warnings:[]});
await new Promise(r=>setTimeout(r,10));
assert.equal(queue.getSnapshot().active,null);

let fetchCount=0;
const retry = new LiveAvatarQueue({
  fetchPlan: async req => {
    fetchCount++;
    if(fetchCount===1)return {kind:'unavailable',retryable:true,reason:'busy'};
    // Wrong source text must be rejected even if the shared validator accepts shape.
    const plan=exactPlan(req.clause);plan.cues[0].source_text='forged';
    return {kind:'captured_preview',plan,warnings:[]};
  },
  validatePlan:value=>value,
});
retry.setEnabled(true);
retry.accept(event(cue(1)));
await spin(()=>!!retry.getSnapshot().active);
assert.equal(fetchCount,2);
assert.equal(retry.getSnapshot().active.kind,'text_only');
assert.match(retry.getSnapshot().active.warnings.join(' '),/did not match/);

const conflict=new LiveAvatarQueue({fetchPlan:()=>new Promise(()=>{}),validatePlan:()=>null});
conflict.setEnabled(true);
conflict.accept(event(cue(1)));
conflict.accept(event(cue(1,'Conflicting text.')));
assert.match(conflict.getSnapshot().halted,/Conflicting live cue/);

const overflow=new LiveAvatarQueue({fetchPlan:()=>new Promise(()=>{}),validatePlan:()=>null,maxCount:2,maxSeconds:2});
overflow.setEnabled(true);
overflow.accept(event(cue(1),cue(2),cue(3)));
assert.match(overflow.getSnapshot().halted,/backlog limit/);
assert.equal(overflow.getSnapshot().pendingCount,0);
assert.equal(overflow.getSnapshot().pendingSeconds,0);
const tooLong=new LiveAvatarQueue({fetchPlan:()=>new Promise(()=>{}),validatePlan:()=>null,maxCount:8,maxSeconds:.5});
tooLong.setEnabled(true);tooLong.accept(event(cue(1)));
assert.match(tooLong.getSnapshot().halted,/backlog limit/);
console.log('Ordered avatar queue assertions passed: enable, repeat/dedup, pause, metadata, fallback, stale cancellation, gap, count/duration cap and bounded retry.');

const encoder = new TextEncoder();
assert.deepEqual(await readBoundedStreamPlanResponse(new Response('{"ok":true}')), {ok:true});
assert.equal(await readBoundedStreamPlanResponse(new Response('{"ok":true}',{headers:{'Content-Length':'999'}}),32),null);
let cancelled=false;
const oversized=new Response(new ReadableStream({
  start(controller){controller.enqueue(encoder.encode('{"x":"'));controller.enqueue(encoder.encode('a'.repeat(40)));},
  cancel(){cancelled=true;}
}),{headers:{'Content-Length':'1'}});
assert.equal(await readBoundedStreamPlanResponse(oversized,16),null);
assert.equal(cancelled,true);
assert.equal(await readBoundedStreamPlanResponse(new Response(new Uint8Array([0xff,0xfe]))),null);
assert.equal(await readBoundedStreamPlanResponse(new Response('{malformed}')),null);
console.log('Preview response cap passed: real decoded bytes, lying Content-Length, invalid UTF-8/JSON.');

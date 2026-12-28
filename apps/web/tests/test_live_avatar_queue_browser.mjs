import assert from 'node:assert/strict';
import { createServer } from 'vite';
import { chromium } from 'playwright';

// Local-only end-to-end test against a real API with the known SECOND capture.
// Configure the API to allow this exact Vite browser origin first.
const apiUrl=process.env.ISL_TEST_API_URL;
if(!apiUrl || !/^http:\/\/127\.0\.0\.1:\d+$/.test(apiUrl)) throw Error('Set ISL_TEST_API_URL to the loopback test API with SECOND capture.');
const port=Number(process.env.ISL_TEST_WEB_PORT??5189);
const vite=await createServer({ configFile:false,root:process.cwd(),cacheDir:'.vite-live-test',
  server:{host:'127.0.0.1',port,strictPort:true,proxy:{'/api':{target:apiUrl,changeOrigin:true,ws:true}}}});
await vite.listen();
let browser;
try {
  browser=await chromium.launch({...(process.env.CHROMIUM_PATH?{executablePath:process.env.CHROMIUM_PATH}:{}),args:['--no-sandbox']});
  const page=await browser.newPage();
  const errors=[], planRequests=[];
  page.on('pageerror',e=>errors.push(String(e)));
  page.on('request',req=>{if(req.url().endsWith('/api/stream-plan'))planRequests.push(req.postDataJSON());});
  await page.addInitScript(()=>{
    class Recognition{constructor(){window.rec=this;}start(){}stop(){}}
    window.SpeechRecognition=Recognition;
    window.finalEvent=words=>window.rec.onresult({resultIndex:0,results:words.map(text=>({isFinal:true,0:{transcript:text}}))});
  });
  await page.goto(`http://127.0.0.1:${port}/tests/live_avatar_queue_harness.html`);
  await page.waitForFunction(()=>!!window.live);
  await page.evaluate(()=>window.live.connect());
  await page.waitForFunction(()=>window.live.status==='live_ws');
  await page.evaluate(()=>{window.live.startMic();window.finalEvent(['Second.','Second.','Unknownthing.']);});
  const active=()=>page.evaluate(()=>window.queue.getSnapshot().active);
  await page.waitForFunction(()=>window.queue.getSnapshot().active?.clause.cue_index===1);
  let clip=await active();
  assert.equal(clip.kind,'captured_preview');
  assert.equal(clip.plan.cues[0].source_text,'Second.');
  assert.ok(clip.plan.frames.length);
  await page.waitForFunction(()=>window.live.emittedClauses.length===3);
  assert.equal((await active()).clause.cue_index,1,'later captions must not interrupt current clip');
  await page.evaluate(()=>window.queue.finish(window.queue.getSnapshot().active.key));
  await page.waitForFunction(()=>window.queue.getSnapshot().active?.clause.cue_index===2);
  clip=await active();
  assert.equal(clip.kind,'captured_preview');
  assert.equal(clip.clause.source_text,'Second.');
  await page.evaluate(()=>window.queue.finish(window.queue.getSnapshot().active.key));
  await page.waitForFunction(()=>window.queue.getSnapshot().active?.clause.cue_index===3);
  clip=await active();
  assert.equal(clip.kind,'text_only');
  assert.equal(clip.plan,null);
  assert.equal(clip.clause.source_text,'Unknownthing.');
  assert.deepEqual(planRequests.map(p=>p.cue_index),[1,2,3]);
  assert.ok(planRequests.every(p=>Object.keys(p).sort().join(',')==='cue_index,fps,session_id,stream_generation'));
  const eventJson=JSON.stringify(await page.evaluate(()=>window.events));
  assert.ok(!eventJson.includes(planRequests[0].session_id),'capability must not leave transport');
  assert.ok(!eventJson.includes('session_id'));
  // A malformed envelope must never become a playable clip.
  await page.evaluate(()=>window.live.reset());
  await page.route('**/api/stream-plan',async route=>{
    await route.fulfill({json:{stream_generation:999,cue_index:1,cue_id:'stream-0001',
      source_text:'Second.',english_text:'Second.',render_status:'captured_preview',plan:{},warnings:[]}});
  });
  await page.evaluate(()=>window.live.sendChunk('Second.'));
  await page.waitForFunction(()=>window.queue.getSnapshot().active?.kind==='text_only');
  clip=await active();
  assert.match(clip.warnings.join(' '),/did not match/);
  await page.unroute('**/api/stream-plan');
  // A delayed response after reset cannot revive an old-generation preview.
  await page.evaluate(()=>window.live.reset());
  let delayedResolve;
  const delayed = new Promise(resolve=>{delayedResolve=resolve;});
  let delayedStarted=false;
  await page.route('**/api/stream-plan',async route=>{
    delayedStarted=true;await delayed;
    try{await route.continue();}catch{/* browser already aborted */}
  });
  await page.evaluate(()=>window.live.sendChunk('Second.'));
  for(let i=0;i<100&&!delayedStarted;i++)await new Promise(r=>setTimeout(r,10));
  assert.ok(delayedStarted);
  await page.evaluate(()=>window.live.reset());
  delayedResolve();
  await page.waitForTimeout(200);
  assert.equal(await active(),null);
  assert.equal(await page.evaluate(()=>window.queue.getSnapshot().pendingCount),0);
  await page.evaluate(()=>window.live.disconnect());
  assert.deepEqual(errors,[]);
  console.log('Actual Chromium + loopback API queue regression passed: ordered captured clips, genuine repeat, text fallback, private capability, mismatched metadata, reset cancellation.');
}finally{if(browser)await browser.close();await vite.close();}

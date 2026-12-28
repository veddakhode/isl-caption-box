/** Actual application browser test; real loopback API, synthetic speech only. */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {chromium} from 'playwright';
const base=process.env.ISL_SMOKE_URL||'http://127.0.0.1:8080';
assert.ok(['localhost','127.0.0.1'].includes(new URL(base).hostname));
const browser=await chromium.launch({headless:true,executablePath:process.env.ISL_CHROMIUM_PATH||undefined,args:['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader']});
const wait={timeout:45000};
const source=(page,index)=>page.locator(`[data-testid="live-avatar-item"][data-cue-index="${index}"]`);
const enable=async page=>{
  await page.getByRole('tab',{name:'Live L4'}).click();
  await page.getByRole('button',{name:'Enable live avatar preview (resets stream)',exact:true}).click();
  await page.getByTestId('live-avatar-viewport').waitFor(wait);
};
const send=async (page,text)=>{
  await page.getByRole('textbox',{name:'Manual caption chunk'}).fill(text,wait);
  await page.getByRole('button',{name:'Send chunk'}).click();
};
const pageWith=async (noWebGL=false)=>{
  const page=await browser.newPage({viewport:{width:1366,height:900}});
  await page.addInitScript(noWebGL=>{
    class Recognition{constructor(){window.rec=this;}start(){}stop(){}}
    window.SpeechRecognition=Recognition;
    window.finalEvent=words=>window.rec.onresult({resultIndex:0,results:words.map(text=>({isFinal:true,0:{transcript:text}}))});
    if(noWebGL){const get=HTMLCanvasElement.prototype.getContext;HTMLCanvasElement.prototype.getContext=function(type,...args){return type.startsWith('webgl')?null:get.call(this,type,...args);};}
  },noWebGL);
  await page.goto(base,{waitUntil:'load'});
  return page;
};
try {
  const page=await pageWith();const faults=[],plans=[],general=[];
  page.on('pageerror',e=>faults.push(e.message));
  page.on('request',r=>{if(r.url().endsWith('/api/stream-plan'))plans.push(r.postDataJSON());if(r.url().endsWith('/api/plan'))general.push(r.url());});
  await page.waitForFunction(()=>window.__ISL_EXPORT_API__?.ready,undefined,wait);
  const studio=await page.evaluate(()=>({duration:window.__ISL_EXPORT_API__.getDuration(),language:window.__ISL_EXPORT_API__.getState().sourceLanguage}));
  await enable(page);
  assert.equal(await page.getByRole('button',{name:'Play caption box'}).count(),0);
  assert.equal(await page.evaluate(()=>window.__ISL_EXPORT_API__.ready),false);
  await page.getByRole('button',{name:'Connect live stream WebSocket'}).click();
  await page.getByRole('button',{name:'Disconnect live stream'}).waitFor(wait);
  await page.getByRole('button',{name:'Start microphone capture'}).click();
  await page.evaluate(()=>window.finalEvent(['Second.','Unknownthing.','Second.']));
  await source(page,1).waitFor(wait);
  await source(page,1).getByText(/Captured motion · unvalidated/).waitFor(wait);
  assert.equal(await source(page,1).getAttribute('data-preview-kind'),'captured_preview');
  await page.getByRole('button',{name:'Pause live avatar'}).click();
  const progress=source(page,1).getByRole('progressbar');
  const paused=await progress.evaluate(p=>p.value);
  await page.waitForFunction(()=>document.querySelector('[data-testid="live-avatar-backlog"]')?.textContent.includes('2 waiting'),undefined,wait);
  await page.waitForTimeout(250);
  assert.ok(Math.abs(await progress.evaluate(p=>p.value)-paused)<.001);
  assert.equal(await source(page,1).count(),1,'later cues must not interrupt active capture');
  const screenshots=process.env.ISL_QA_SCREENSHOT_DIR;
  if(screenshots){
    fs.mkdirSync(screenshots,{recursive:true});
    await page.screenshot({path:path.join(screenshots,'live-preview-desktop.png'),fullPage:true});
    await page.setViewportSize({width:390,height:844});
    await page.waitForFunction(()=>document.querySelector('[data-testid="live-avatar-viewport"]')?.getBoundingClientRect().width<390,undefined,wait);
    const viewportBounds=await page.getByTestId('live-avatar-viewport').boundingBox();
    assert.ok(viewportBounds.x>=0 && viewportBounds.x+viewportBounds.width<=391);
    await page.screenshot({path:path.join(screenshots,'live-preview-mobile.png'),fullPage:true});
    await page.setViewportSize({width:1366,height:900});
  }
  await page.getByRole('button',{name:'Resume live avatar'}).click();
  await source(page,2).waitFor(wait);
  assert.equal(await source(page,2).getAttribute('data-preview-kind'),'text_only');
  assert.equal(await source(page,2).getByTestId('live-avatar-caption').textContent(),'Unknownthing.');
  assert.equal(await source(page,2).locator('canvas').count(),0);
  await source(page,3).waitFor(wait);
  assert.equal(await source(page,3).getAttribute('data-preview-kind'),'captured_preview');
  assert.deepEqual(plans.map(p=>p.cue_index),[1,2,3]);
  assert.equal(general.length,0,'automatic mode must not replan text');
  assert.ok(plans.every(p=>Object.keys(p).sort().join(',')==='cue_index,fps,session_id,stream_generation'));
  const privateSurface=await page.evaluate(()=>JSON.stringify({body:document.body.innerText,url:location.href,storage:{...localStorage,...sessionStorage}}));
  assert.ok(!privateSurface.includes(plans[0].session_id),'capability is absent from UI/storage/URL');
  console.log('Real ordered captures/text fallback, pause, backlog and privacy passed');
  await page.getByRole('button',{name:'Stop microphone capture'}).click();
  await page.getByRole('button',{name:'Reset stream session'}).click();
  await page.getByText(/Waiting for a finalized live cue/).waitFor(wait);
  assert.equal(await page.getByTestId('live-avatar-item').count(),0);
  // Delayed plan from older generation cannot revive after reset.
  let release;const gate=new Promise(r=>release=r);let intercepted;const requestSeen=new Promise(r=>intercepted=r);
  await page.route('**/api/stream-plan',async route=>{const response=await route.fetch();intercepted();await gate;try{await route.fulfill({response});}catch{}});
  await send(page,'Second.');
  await Promise.race([requestSeen,new Promise((_,rej)=>setTimeout(()=>rej(Error('stream plan not requested')),15000))]);
  await page.getByRole('button',{name:'Reset stream session'}).click();
  await page.getByText(/Waiting for a finalized live cue/).waitFor(wait);
  release();await page.unroute('**/api/stream-plan');await page.waitForTimeout(250);
  assert.equal(await page.getByTestId('live-avatar-item').count(),0);
  await page.getByRole('button',{name:'Return to Studio preview'}).click();
  await page.getByRole('button',{name:'Play caption box'}).waitFor(wait);
  await page.waitForFunction(()=>window.__ISL_EXPORT_API__?.ready,undefined,wait);
  assert.deepEqual(await page.evaluate(()=>({duration:window.__ISL_EXPORT_API__.getDuration(),language:window.__ISL_EXPORT_API__.getState().sourceLanguage})),studio);
  // Disable and tab change preserve Studio; enable is opt-in anew.
  await page.getByRole('button',{name:'Enable live avatar preview (resets stream)',exact:true}).click();
  await page.getByTestId('live-avatar-viewport').waitFor(wait);
  await page.getByRole('tab',{name:'Script',exact:true}).click();
  assert.equal(await page.getByTestId('live-avatar-viewport').count(),0);
  await page.getByRole('tab',{name:'Live L4'}).click();
  assert.equal(await page.getByRole('button',{name:'Enable live avatar preview (resets stream)',exact:true}).getAttribute('aria-pressed'),'false');
  await page.getByRole('button',{name:'Enable live avatar preview (resets stream)',exact:true}).click();
  await page.getByTestId('live-avatar-viewport').waitFor(wait);
  await page.getByRole('button',{name:'Connect live stream WebSocket'}).click();
  await page.getByRole('button',{name:'Disconnect live stream'}).click();
  await page.getByRole('button',{name:'Play caption box'}).waitFor(wait);
  assert.equal(await page.getByTestId('live-avatar-viewport').count(),0);
  await page.getByRole('button',{name:'Enable live avatar preview (resets stream)',exact:true}).click();
  await page.getByTestId('live-avatar-viewport').waitFor(wait);
  await page.getByRole('button',{name:'Digital Educator',exact:true}).click();
  await page.getByTestId('educator-view').waitFor(wait);
  assert.equal(await page.getByTestId('live-avatar-viewport').count(),0);
  await page.getByRole('button',{name:'Studio',exact:true}).click();
  await page.getByRole('button',{name:'Play caption box'}).waitFor(wait);
  assert.deepEqual(faults,[]);
  await page.close();
  console.log('Reset cancellation and separate Studio plan passed');

  // Old server: no generation means captions, not auto motion.
  const old=await pageWith();let oldPlans=0;
  old.on('request',r=>{if(r.url().endsWith('/api/stream-plan'))oldPlans++;});
  await old.routeWebSocket('**/api/ws/stream',ws=>ws.close());
  await old.route('**/api/stream-chunk',async route=>{const response=await route.fetch();const data=await response.json();delete data.stream_generation;await route.fulfill({response,json:data});});
  await enable(old);await send(old,'Second.');
  await old.getByTestId('live-avatar-halted').waitFor(wait);
  await old.getByText(/does not support authoritative live previews/).waitFor(wait);
  assert.equal(oldPlans,0);assert.equal(await old.getByTestId('live-avatar-viewport').locator('canvas').count(),0);
  assert.ok(await old.getByRole('list',{name:'Emitted streaming clauses'}).getByText('Second.',{exact:true}).isVisible());
  await old.close();
  console.log('Older generation-less server captions-only passed');
  const gap=await pageWith();let gapPlans=0;
  gap.on('request',r=>{if(r.url().endsWith('/api/stream-plan'))gapPlans++;});
  await gap.routeWebSocket('**/api/ws/stream',ws=>ws.close());
  await gap.route('**/api/stream-chunk',async route=>{
    const response=await route.fetch();const data=await response.json();
    if(data.emitted?.length){data.emitted[0].cue_index=3;data.emitted[0].cue_id='stream-0003';}
    await route.fulfill({response,json:data});
  });
  await enable(gap);await send(gap,'Second.');
  await gap.getByTestId('live-avatar-halted').waitFor(wait);
  assert.match(await gap.getByTestId('live-avatar-halted').textContent(),/Missing live cue/);
  assert.equal(gapPlans,0);assert.equal(await gap.getByTestId('live-avatar-viewport').locator('canvas').count(),0);
  assert.ok(await gap.getByRole('list',{name:'Emitted streaming clauses'}).getByText('Second.',{exact:true}).isVisible());
  await gap.close();
  console.log('Missing cue halts real viewport while caption history remains usable');

  // Wrong authoritative envelope never renders, and actual GPU failure falls back to text.
  const broken=await pageWith();
  await broken.routeWebSocket('**/api/ws/stream',ws=>ws.close());
  await broken.route('**/api/stream-plan',route=>route.fulfill({json:{stream_generation:999,cue_index:1,cue_id:'stream-0001',source_text:'Second.',english_text:'Second.',render_status:'captured_preview',plan:{},warnings:[]}}));
  await enable(broken);await send(broken,'Second.');
  await source(broken,1).waitFor(wait);
  assert.equal(await source(broken,1).getAttribute('data-preview-kind'),'text_only');
  assert.equal(await source(broken,1).locator('canvas').count(),0);
  await broken.close();
  const gpu=await pageWith(true);
  await gpu.routeWebSocket('**/api/ws/stream',ws=>ws.close());
  await enable(gpu);await send(gpu,'Second.');
  await gpu.getByText(/Signer unavailable \(rendering failed\)/).waitFor(wait);
  assert.equal(await source(gpu,1).getAttribute('data-preview-kind'),'text_only');
  await gpu.close();
  console.log('Actual App live avatar viewport: opt-in, real SECOND captured/text-only/repeated cue order, pause/backlog, private capability, reset cancellation, Studio isolation, old server, incompatible envelope and WebGL text fallback passed.');
}finally{await browser.close();}

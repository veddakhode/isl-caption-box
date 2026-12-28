/** B1 installed-extension and actual loopback API gate. Requires full Chromium; failure is a blocker, not a skip. */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { execFileSync, spawn } from 'node:child_process';
import { chromium } from '../../../apps/web/node_modules/playwright/index.mjs';

const temp=fs.mkdtempSync(path.join(os.tmpdir(),'isl-proof-installed-'));
const extension=path.join(temp,'extension');
const marker=path.join(temp,'plan-marker');
const auditMarker=path.join(temp,'audit-marker');
const trace=()=>fs.existsSync(marker)?fs.readFileSync(marker,'utf8').trim().split('\n').filter(Boolean):[];
const planCalls=()=>trace().filter(line=>line==='plan').length;
const main='https://www.youtube.com/watch?v=isl-bridge-proof';
const mobile='https://m.youtube.com/watch?v=isl-bridge-proof';
const fixture='<!doctype html><html><body><div data-isl-bridge-proof>Local synthetic fixture only</div><iframe id="hostile-sibling" srcdoc="<p>Sibling</p>"></iframe></body></html>';
let context,server,workerForDiagnostic,pageForDiagnostic;
const manifest=process.env.ISL_B1_LOCAL_MANIFEST;
const python=process.env.ISL_B1_PYTHON||'python';
try{
  execFileSync(process.execPath,[fileURLToPath(new URL('build-private.mjs',import.meta.url)),extension]);
  const executable=process.env.CHROMIUM_PATH||chromium.executablePath();
  assert.ok(fs.existsSync(executable),'B1 BLOCKED: full Chromium executable is unavailable; install Playwright Chromium.');
  context=await chromium.launchPersistentContext(path.join(temp,'profile'),{
    executablePath:executable,headless:true,ignoreDefaultArgs:['--disable-extensions'],
    args:['--no-sandbox','--disable-background-networking','--disable-extensions-except='+extension,'--load-extension='+extension],
  });
  const external=[];
  await context.route('**/*',route=>{
    const url=route.request().url();
    if(url===main||url===mobile)return route.fulfill({contentType:'text/html',body:fixture});
    if(url.startsWith('chrome-extension://')||url.startsWith('about:')||['http://127.0.0.1:8000/api/stream-session','http://127.0.0.1:8000/api/stream-chunk','http://127.0.0.1:8000/api/stream-plan'].includes(url))return route.continue();
    external.push(url);return route.abort();
  });
  await context.addInitScript(()=>{
    if(window!==window.top)return;
    window.capturedReady=null;
    window.addEventListener('message',event=>{
      if(event?.data?.type==='ISL_PROOF_READY'&&event.origin.startsWith('chrome-extension://')){
        window.capturedReady=event.data; // deliberately public correlation
        // Hostile top page tries sending the copied candidate from its own
        // window. Source/origin do not match the trusted viewer.
        window.postMessage(event.data,location.origin);
        const injected=document.querySelector('#isl-proof-viewer');
        if(injected)window.dispatchEvent(new MessageEvent('message',{
          data:event.data,origin:event.origin,source:injected.contentWindow,
        }));
        const sibling=document.getElementById('hostile-sibling');
        if(sibling?.contentWindow){
          try{sibling.contentWindow.eval('parent.postMessage('+JSON.stringify(event.data)+','+JSON.stringify(location.origin)+')');}catch{}
        }
      }
    });
  });
  const page=context.pages()[0]||await context.newPage();pageForDiagnostic=page;
  await page.goto(main);
  const start=page.locator('#isl-proof-start'),topStatus=page.locator('#isl-proof-top-status');
  await start.waitFor({timeout:15_000}).catch(()=>{throw Error('B1 BLOCKED: actual unpacked extension content script did not load in this Chromium. Full extension-capable browser required.');});
  // Service workers may start eagerly or only on the first port connection.
  await start.evaluate(button=>button.click());
  assert.equal(await page.locator('#isl-proof-viewer').count(),0,'untrusted page click cannot start proof');
  await start.click();
  const activeWorker=context.serviceWorkers()[0]||await context.waitForEvent('serviceworker',{timeout:10_000});
  assert.ok(activeWorker.url().startsWith('chrome-extension://'),'actual extension worker is required');workerForDiagnostic=activeWorker;
  await page.waitForFunction(()=>document.querySelector('#isl-proof-top-status')?.dataset.state==='bound',undefined,{timeout:15_000});
  const origin=activeWorker.url().split('/').slice(0,3).join('/');
  assert.match(origin,/^chrome-extension:\/\/[a-p]{32}$/);
  server=spawn(python,[fileURLToPath(new URL('fixture_api.py',import.meta.url)),'--origin',origin,'--delay-ms','1200','--request-marker',marker,'--audit-marker',auditMarker,
    ...(manifest?['--manifest',manifest]:[])],{env:{...process.env,PYTHONPATH:path.resolve(fileURLToPath(new URL('../../../packages/pipeline',import.meta.url)))},stdio:['ignore','ignore','pipe']});
  let serverFailed=false;server.on('exit',()=>{serverFailed=true;});
  for(let i=0;i<80;i++){
    assert.ok(!serverFailed,'fixture API exited');
    try{const res=await fetch('http://127.0.0.1:8000/api/health',{headers:{Origin:origin}});if(res.ok)break;}catch{}
    if(i===79)throw Error('fixture API unavailable');
    await new Promise(r=>setTimeout(r,150));
  }
  assert.equal((await fetch('http://127.0.0.1:8000/api/health')).status,403);
  const frame=page.frameLocator('#isl-proof-viewer');
  await frame.locator('#proof-viewer-status[data-state="bound"]').waitFor();
  const src=await page.locator('#isl-proof-viewer').getAttribute('src');
  assert.ok(src.startsWith('chrome-extension://'));
  const instance=new URL(src).searchParams.get('instance');
  assert.ok(instance && !src.includes('session_id') && !src.includes('caption'));
  const envelope=await page.evaluate(()=>window.capturedReady);
  assert.ok(envelope?.candidateId && envelope.instance===instance);
  assert.deepEqual(Object.keys(envelope).sort(),['candidateId','epoch','instance','type']);
  assert.equal(await page.evaluate(()=>document.querySelector('#isl-proof-viewer').contentDocument),null,'parent page cannot read extension-owned viewer DOM');

  // Duplicate viewer created from the visible (nonsecret) correlation URL.
  // It cannot become the selected receiver or receive our proof ping.
  await page.evaluate(src=>{
    const f=document.createElement('iframe');f.id='hostile-copy';f.src=src;document.body.append(f);
  },src);
  await page.frameLocator('#hostile-copy').locator('#proof-viewer-status').waitFor();
  await page.locator('#isl-proof-ping').click();
  await page.waitForFunction(()=>document.querySelector('#isl-proof-top-status')?.dataset.sequence==='1');
  assert.equal(await frame.locator('#proof-viewer-status').getAttribute('data-sequence'),'1');
  assert.equal(await frame.locator('#proof-viewer-status').getAttribute('data-kind'),'captured_preview');
  assert.ok(Number(await frame.locator('#proof-viewer-status').getAttribute('data-frames'))>0);
  assert.equal(await frame.locator('#fixture-source').textContent(),'Second.');
  assert.equal(await frame.locator('#fixture-english').textContent(),'Second.');
  assert.equal(await page.frameLocator('#hostile-copy').locator('#proof-viewer-status').getAttribute('data-sequence'),null);
  assert.notEqual(await page.frameLocator('#hostile-copy').locator('#proof-viewer-status').getAttribute('data-state'),'bound');
  // Direct hostile page-to-viewer message is never an authorized data channel.
  await page.evaluate(e=>document.querySelector('#isl-proof-viewer').contentWindow.postMessage(
    {type:'FIXTURE_RESULT',epoch:e.epoch,instance:e.instance,candidateId:e.candidateId,sequence:999,result:{source:'forged',english:'forged',index:999,kind:'text_only',plan:null}},'*'),envelope);
  await page.waitForTimeout(200);
  assert.equal(await frame.locator('#proof-viewer-status').getAttribute('data-sequence'),'1');

  await page.locator('#isl-proof-unknown').click();
  await page.waitForFunction(()=>document.querySelector('#isl-proof-top-status')?.dataset.sequence==='2');
  assert.equal(await frame.locator('#proof-viewer-status').getAttribute('data-kind'),'text_only');
  assert.equal(await frame.locator('#proof-viewer-status').getAttribute('data-frames'),'0');
  assert.equal(await frame.locator('#fixture-source').textContent(),'Qzxwv.');
  await page.locator('#isl-proof-ping').click();
  await page.waitForFunction(()=>document.querySelector('#isl-proof-top-status')?.dataset.sequence==='3');
  assert.equal(await frame.locator('#proof-viewer-status').getAttribute('data-kind'),'captured_preview');
  assert.equal(await frame.locator('#fixture-source').textContent(),'Second.');
  // Real reset while the local API intentionally delays a stream-plan response.
  const beforeReset=planCalls();
  await page.locator('#isl-proof-ping').click();
  for(let i=0;planCalls()===beforeReset&&i<100;i++)await new Promise(r=>setTimeout(r,20));
  assert.equal(planCalls(),beforeReset+1,'actual delayed plan request reached API before reset');
  await page.locator('#isl-proof-reset').click();
  await page.waitForTimeout(1500);
  assert.equal(await page.locator('#isl-proof-viewer').count(),0,'late HTTP response cannot restore reset iframe');
  assert.equal(await topStatus.getAttribute('data-sequence'),null);
  // Unrelated tab copies old correlation and is denied; no receiver is bound.
  const other=await context.newPage();await other.goto(mobile);
  await other.locator('#isl-proof-start').waitFor();
  await other.evaluate(src=>{const f=document.createElement('iframe');f.id='unrelated';f.src=src;document.body.append(f);},src);
  await other.frameLocator('#unrelated').locator('#proof-viewer-status').waitFor();
  assert.notEqual(await other.frameLocator('#unrelated').locator('#proof-viewer-status').getAttribute('data-state'),'bound');
  await other.close();

  assert.equal(await page.locator('#isl-proof-viewer').count(),0);
  await start.click();
  await page.waitForFunction(()=>document.querySelector('#isl-proof-top-status')?.dataset.state==='bound');
  const nextSrc=await page.locator('#isl-proof-viewer').getAttribute('src');
  assert.notEqual(nextSrc,src);
  // Stop the real MV3 worker; old ports/iframe must be invalidated. This is
  // required for B1, not silently substituted by a simulated restart.
  const cdp=await context.newCDPSession(page);
  const targets=await cdp.send('Target.getTargets');
  const workerTarget=targets.targetInfos.find(t=>t.type==='service_worker'&&t.url===activeWorker.url());
  assert.ok(workerTarget,'B1 BLOCKED: actual MV3 service worker target unavailable for restart test');
  const closed=await cdp.send('Target.closeTarget',{targetId:workerTarget.targetId});
  assert.ok(closed.success,'B1 BLOCKED: actual MV3 worker could not be stopped');
  await page.waitForFunction(()=>document.querySelector('#isl-proof-top-status')?.dataset.state==='idle'&&!document.querySelector('#isl-proof-viewer'),undefined,{timeout:10_000});
  await start.click();
  await page.waitForFunction(()=>document.querySelector('#isl-proof-top-status')?.dataset.state==='bound',undefined,{timeout:15_000});
  assert.notEqual(await page.locator('#isl-proof-viewer').getAttribute('src'),nextSrc);
  await page.locator('#isl-proof-ping').click();
  await page.waitForFunction(()=>document.querySelector('#isl-proof-top-status')?.dataset.sequence==='1');
  assert.equal(await frame.locator('#fixture-source').textContent(),'Second.');
  assert.equal(await frame.locator('#proof-viewer-status').getAttribute('data-kind'),'captured_preview');
  // Bare pushState (NO application event) then an actual mouse click at the
  // old control location. Both synchronous route check and watchdog fail closed.
  const beforeSilentNav=trace().length,bounds=await page.locator('#isl-proof-ping').boundingBox();
  assert.ok(bounds);
  await page.evaluate(()=>history.pushState({},'','/watch?v=not-proof'));
  await page.mouse.click(bounds.x+bounds.width/2,bounds.y+bounds.height/2);
  await page.waitForFunction(()=>!document.querySelector('#isl-proof-viewer'),undefined,{timeout:3000});
  await page.waitForTimeout(1500);
  assert.equal(trace().length,beforeSilentNav,'silent off-fixture click made no stream API request');
  assert.equal(await start.isDisabled(),true);
  // Separate same-document navigation while an actual API plan is in flight:
  // no click and no synthetic page event, so only the watchdog can clear it.
  await page.goto(main);
  await start.waitFor();
  await start.click();
  await page.waitForFunction(()=>document.querySelector('#isl-proof-top-status')?.dataset.state==='bound');
  const beforeMidFlight=planCalls();
  await page.locator('#isl-proof-ping').click();
  for(let i=0;planCalls()===beforeMidFlight&&i<100;i++)await new Promise(r=>setTimeout(r,20));
  assert.equal(planCalls(),beforeMidFlight+1,'actual delayed plan reached API before silent navigation');
  await page.evaluate(()=>history.pushState({},'','/watch?v=not-proof'));
  await page.waitForFunction(()=>!document.querySelector('#isl-proof-viewer'),undefined,{timeout:3000});
  await page.waitForTimeout(1500);
  assert.equal(await page.locator('#isl-proof-viewer').count(),0);
  assert.equal(await topStatus.getAttribute('data-sequence'),null);
  assert.equal(await start.isDisabled(),true);
  assert.equal(planCalls(),beforeMidFlight+1,'no post-navigation retries');
  assert.equal(external.filter(url=>!url.endsWith('/favicon.ico')).length,0,'No external page/network used');
  console.log(manifest?'B1 ACTUAL installed Chromium + authorized local SECOND capture transport passed; no playback or native validation.':'B1 ACTUAL installed Chromium + synthetic neutral fixture API transport passed; not captured sign data, no playback or native validation.');
}catch(error){
  const audit=fs.existsSync(auditMarker)?fs.readFileSync(auditMarker,'utf8').trim().split('\n').slice(-20):[];
  let worker=[],status='unavailable';
  try{worker=await Promise.race([workerForDiagnostic?.evaluate(()=>globalThis.ISL_B1_TEST_DIAGNOSTIC?.slice()||[])||[],new Promise(r=>setTimeout(()=>r([]),2000))]);}catch{}
  try{status=await pageForDiagnostic?.locator('#isl-proof-top-status').getAttribute('data-state',{timeout:1000})||'unavailable';}catch{}
  console.error('B1 fixed diagnostics (no payload or capability):',JSON.stringify({audit,worker,status}));
  throw error;
}finally{
  if(context)await context.close();
  if(server){server.kill();await new Promise(r=>{server.once('exit',r);setTimeout(r,1000);});}
  fs.rmSync(temp,{recursive:true,force:true});
}

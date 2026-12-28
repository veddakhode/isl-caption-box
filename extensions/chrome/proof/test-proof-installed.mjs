/** Installed-extension gate. Requires full Chromium; failure is a blocker, not a skip. */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { execFileSync } from 'node:child_process';
import { chromium } from '../../../apps/web/node_modules/playwright/index.mjs';

const temp=fs.mkdtempSync(path.join(os.tmpdir(),'isl-proof-installed-'));
const extension=path.join(temp,'extension');
const main='https://www.youtube.com/watch?v=isl-bridge-proof';
const mobile='https://m.youtube.com/watch?v=isl-bridge-proof';
const fixture='<!doctype html><html><body><div data-isl-bridge-proof>Local synthetic fixture only</div><iframe id="hostile-sibling" srcdoc="<p>Sibling</p>"></iframe></body></html>';
let context;
try{
  execFileSync(process.execPath,[fileURLToPath(new URL('build-proof.mjs',import.meta.url)),extension]);
  const executable=process.env.CHROMIUM_PATH||chromium.executablePath();
  assert.ok(fs.existsSync(executable),'B0 BLOCKED: full Chromium executable is unavailable; install Playwright Chromium.');
  context=await chromium.launchPersistentContext(path.join(temp,'profile'),{
    executablePath:executable,headless:true,ignoreDefaultArgs:['--disable-extensions'],
    args:['--no-sandbox','--disable-background-networking','--disable-extensions-except='+extension,'--load-extension='+extension],
  });
  const external=[];
  await context.route('**/*',route=>{
    const url=route.request().url();
    if(url===main||url===mobile)return route.fulfill({contentType:'text/html',body:fixture});
    if(url.startsWith('chrome-extension://')||url.startsWith('about:'))return route.continue();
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
  const page=context.pages()[0]||await context.newPage();
  await page.goto(main);
  const start=page.locator('#isl-proof-start'),topStatus=page.locator('#isl-proof-top-status');
  await start.waitFor({timeout:15_000}).catch(()=>{throw Error('B0 BLOCKED: actual unpacked extension content script did not load in this Chromium. Full extension-capable browser required.');});
  // Service workers may start eagerly or only on the first port connection.
  await start.evaluate(button=>button.click());
  assert.equal(await page.locator('#isl-proof-viewer').count(),0,'untrusted page click cannot start proof');
  await start.click();
  const activeWorker=context.serviceWorkers()[0]||await context.waitForEvent('serviceworker',{timeout:10_000});
  assert.ok(activeWorker.url().startsWith('chrome-extension://'),'actual extension worker is required');
  await page.waitForFunction(()=>document.querySelector('#isl-proof-top-status')?.dataset.state==='bound',undefined,{timeout:15_000});
  const frame=page.frameLocator('#isl-proof-viewer');
  await frame.locator('#proof-viewer-status[data-state="bound"]').waitFor();
  const src=await page.locator('#isl-proof-viewer').getAttribute('src');
  assert.ok(src.startsWith('chrome-extension://'));
  const instance=new URL(src).searchParams.get('instance');
  assert.ok(instance && !src.includes('session_id') && !src.includes('caption'));
  const envelope=await page.evaluate(()=>window.capturedReady);
  assert.ok(envelope?.candidateId && envelope.instance===instance);

  // Duplicate viewer created from the visible (nonsecret) correlation URL.
  // It cannot become the selected receiver or receive our proof ping.
  await page.evaluate(src=>{
    const f=document.createElement('iframe');f.id='hostile-copy';f.src=src;document.body.append(f);
  },src);
  await page.frameLocator('#hostile-copy').locator('#proof-viewer-status').waitFor();
  await page.locator('#isl-proof-ping').click();
  await page.waitForFunction(()=>document.querySelector('#isl-proof-top-status')?.dataset.sequence==='1');
  assert.equal(await frame.locator('#proof-viewer-status').getAttribute('data-sequence'),'1');
  assert.equal(await page.frameLocator('#hostile-copy').locator('#proof-viewer-status').getAttribute('data-sequence'),null);
  assert.notEqual(await page.frameLocator('#hostile-copy').locator('#proof-viewer-status').getAttribute('data-state'),'bound');
  // Direct hostile page-to-viewer message is never an authorized data channel.
  await page.evaluate(e=>document.querySelector('#isl-proof-viewer').contentWindow.postMessage(
    {type:'PROOF_PING',epoch:e.epoch,instance:e.instance,candidateId:e.candidateId,sequence:999},'*'),envelope);
  await page.waitForTimeout(200);
  assert.equal(await frame.locator('#proof-viewer-status').getAttribute('data-sequence'),'1');

  // Unrelated tab copies old correlation and is denied; no receiver is bound.
  const other=await context.newPage();await other.goto(mobile);
  await other.locator('#isl-proof-start').waitFor();
  await other.evaluate(src=>{const f=document.createElement('iframe');f.id='unrelated';f.src=src;document.body.append(f);},src);
  await other.frameLocator('#unrelated').locator('#proof-viewer-status').waitFor();
  assert.notEqual(await other.frameLocator('#unrelated').locator('#proof-viewer-status').getAttribute('data-state'),'bound');
  await other.close();

  await page.locator('#isl-proof-reset').click();
  assert.equal(await page.locator('#isl-proof-viewer').count(),0);
  await start.click();
  await page.waitForFunction(()=>document.querySelector('#isl-proof-top-status')?.dataset.state==='bound');
  const nextSrc=await page.locator('#isl-proof-viewer').getAttribute('src');
  assert.notEqual(nextSrc,src);
  // Stop the real MV3 worker; old ports/iframe must be invalidated. This is
  // required for B0, not silently substituted by a simulated restart.
  const cdp=await context.newCDPSession(page);
  const targets=await cdp.send('Target.getTargets');
  const workerTarget=targets.targetInfos.find(t=>t.type==='service_worker'&&t.url===activeWorker.url());
  assert.ok(workerTarget,'B0 BLOCKED: actual MV3 service worker target unavailable for restart test');
  const closed=await cdp.send('Target.closeTarget',{targetId:workerTarget.targetId});
  assert.ok(closed.success,'B0 BLOCKED: actual MV3 worker could not be stopped');
  await page.waitForFunction(()=>document.querySelector('#isl-proof-top-status')?.dataset.state==='idle'&&!document.querySelector('#isl-proof-viewer'),undefined,{timeout:10_000});
  await start.click();
  await page.waitForFunction(()=>document.querySelector('#isl-proof-top-status')?.dataset.state==='bound',undefined,{timeout:15_000});
  assert.notEqual(await page.locator('#isl-proof-viewer').getAttribute('src'),nextSrc);
  await page.evaluate(()=>{history.pushState({},'','/watch?v=not-proof');dispatchEvent(new Event('yt-navigate-finish'));});
  await page.waitForFunction(()=>!document.querySelector('#isl-proof-viewer'));
  assert.equal(await start.isDisabled(),true);
  assert.equal(external.filter(url=>!url.endsWith('/favicon.ico')).length,0,'No external page/network used');
  console.log('B0 ACTUAL installed Chromium proof passed: trusted top/frame/worker routing, hostile messages/copy, unrelated tab, reset, real worker restart and navigation. No caption or sign payload.');
}finally{
  if(context)await context.close();
  fs.rmSync(temp,{recursive:true,force:true});
}

/** Actual unchanged production MV3 manifest, synthetic routed pages and exact disposable loopback HTTP API.
 * No real YouTube, accounts, media, permission grants, avatar/signing, or mocked chrome.*.
 */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import http from 'node:http';
import { fileURLToPath } from 'node:url';
import { chromium } from '../../../apps/web/node_modules/playwright/index.mjs';
const extension=fileURLToPath(new URL('../',import.meta.url));
const manifest=JSON.parse(fs.readFileSync(path.join(extension,'manifest.json'),'utf8'));
assert.equal(manifest.manifest_version,3);assert.deepEqual(manifest.permissions,['storage']);
assert.deepEqual(manifest.host_permissions,['http://127.0.0.1:8000/*','http://localhost:8000/*']);
assert.deepEqual(manifest.content_scripts[0].matches,['https://www.youtube.com/*','https://m.youtube.com/*']);
assert.equal(manifest.content_scripts[0].all_frames??false,false);assert.equal(manifest.externally_connectable,undefined);
assert.equal(manifest.web_accessible_resources,undefined);assert.equal(manifest.background.service_worker,'background.js');
const temp=fs.mkdtempSync(path.join(os.tmpdir(),'isl-prod-installed-'));
const main='https://www.youtube.com/watch?v=synthetic-a',next='https://www.youtube.com/watch?v=synthetic-next',mobile='https://m.youtube.com/watch?v=synthetic-b',nested='https://www.youtube.com/watch?v=synthetic-sibling',other='https://unrelated.invalid/synthetic';
const fixture=(caption='Synthetic first')=>`<!doctype html><html><body><div id="movie_player" class="html5-video-player" style="width:780px;height:440px;position:relative"><div class="ytp-caption-window-container"><span class="ytp-caption-segment">${caption}</span></div></div></body></html>`;
const requests=[],faults=[],unexpected=[],external=[];let context,origin=null;
const routeCounts={allowedLoopback:0,blockedLoopback:0,blockedExternal:0};
const cancellationCounts={workerSignalAbortVerified:0,serverEarlyCloseObserved:0,browserRequestAborted:0,browserOtherRequestFailure:0};
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
const until=async(fn,msg,ms=6000)=>{const start=Date.now();while(Date.now()-start<ms){if(fn())return;await sleep(25);}throw Error(msg);};
const translations=()=>requests.filter(x=>x.kind==='translation');
const sent=(text)=>translations().filter(x=>x.text===text);
const server=http.createServer(async(req,res)=>{
 try{
  if(req.headers.cookie||req.headers.authorization||req.headers.referer)throw Error('credential/referrer leaked');
  if(req.headers.origin && req.headers.origin!==origin)throw Error('unexpected origin');
  if(req.headers.host!=='127.0.0.1:8000')throw Error('unexpected host');
  if(req.headers.origin===origin){res.setHeader('Access-Control-Allow-Origin',origin);res.setHeader('Vary','Origin');}
  res.setHeader('Cache-Control','no-store');
  if(req.method==='OPTIONS'&&['/api/translate','/api/health'].includes(req.url)){res.setHeader('Access-Control-Allow-Methods','GET, POST, OPTIONS');res.setHeader('Access-Control-Allow-Headers','Content-Type');res.writeHead(204).end();return;}
  if(req.method==='GET'&&req.url==='/api/health'){requests.push({kind:'health'});res.setHeader('Content-Type','application/json');res.end(JSON.stringify({status:'ok',translation_neural_available:false}));return;}
  if(req.method!=='POST'||req.url!=='/api/translate'){unexpected.push('unexpected_route');res.writeHead(400).end();return;}
  let raw='';for await(const chunk of req){raw+=chunk.toString();if(raw.length>8192)throw Error('oversized request');}
  const msg=JSON.parse(raw);assert.deepEqual(Object.keys(msg).sort(),['format','source_lang','text']);assert.equal(msg.format,'text');assert.equal(msg.source_lang,'auto');assert.equal(typeof msg.text,'string');assert.ok(msg.text.length>0&&msg.text.length<=2000);
  const entry={kind:'translation',text:msg.text,closedEarly:false};requests.push(entry);res.on('close',()=>{if(!res.writableEnded)entry.closedEarly=true;});
  if(msg.text==='Synthetic redirect'){res.writeHead(307,{Location:'http://127.0.0.1:8000/forbidden-redirect'}).end();return;}
  if(msg.text.startsWith('Synthetic delayed'))await sleep(1500);
  if(res.destroyed)return;
  res.setHeader('Content-Type','application/json');
  if(msg.text==='Synthetic oversized'){res.end(JSON.stringify({padding:'X'.repeat(270*1024)}));return;}
  res.end(JSON.stringify({translation_backend:'heuristic_fallback',source_language:'eng_Latn',cues:[{source_text:msg.text==='Synthetic mismatch'?'Unrelated source':msg.text,english_text:msg.text==='Synthetic missing'?'':`Fixture English: ${msg.text}`}],warnings:['/private/test-only/path-not-to-echo'],gloss_tokens:['NOT_A_SIGN'],poses:[{fixture:true}]}));
 }catch{faults.push('invalid_request');if(!res.headersSent)res.writeHead(400);res.end();}
});
function listen(){return new Promise((resolve,reject)=>{server.once('error',reject);server.listen(8000,'127.0.0.1',resolve);});}
const caption=page=>page.locator('.islcb-caption-text'),english=page=>page.locator('.islcb-source-line');
const setCaption=(page,text)=>page.locator('.ytp-caption-window-container').evaluate((n,t)=>{n.style.display='';n.querySelector('span').textContent=t;},text);
const assertTextOnly=async page=>{assert.equal(await page.getByRole('button',{name:'3D off'}).isDisabled(),true);assert.equal(await page.locator('iframe[src^="chrome-extension:"]').count(),0);assert.equal(await page.locator('.islcb-pill').count(),0);};
const awaitSource=async(page,text)=>{await page.waitForFunction(t=>document.querySelector('.islcb-caption-text')?.textContent===t,text);};
const awaitEnglish=async(page,text)=>{await page.waitForFunction(t=>document.querySelector('.islcb-source-line')?.textContent?.includes('English preview (unvalidated): Fixture English: '+t),text);};
const pref=async popup=>popup.evaluate(()=>chrome.storage.local.get(['apiOptInV1','apiBase']));
// The rendered production switch intentionally hides its native input. Use the
// visible label exactly as a user would, never force-click or mutate storage.
const setOptIn=async(popup,expected)=>{
 const input=popup.locator('#toggleApi');const label=popup.locator('label.switch').filter({has:input});
 assert.equal(await label.count(),1);assert.ok(await label.isVisible());
 if(await input.isChecked()!==expected)await label.click();
 await popup.waitForFunction(async v=>document.querySelector('#toggleApi').checked===v&&(await chrome.storage.local.get('apiOptInV1')).apiOptInV1===v,expected);
 assert.equal(await input.isChecked(),expected);assert.equal((await pref(popup)).apiOptInV1,expected);
};
try{
 const executable=process.env.CHROMIUM_PATH||chromium.executablePath();assert.ok(fs.existsSync(executable),'BLOCKED: full extension-capable Chromium not installed.');
 await listen();
 context=await chromium.launchPersistentContext(path.join(temp,'profile'),{executablePath:executable,headless:true,ignoreDefaultArgs:['--disable-extensions'],args:['--no-sandbox','--disable-background-networking','--disable-extensions-except='+extension,'--load-extension='+extension]});
 context.on('requestfailed',request=>{if(request.url()!=='http://127.0.0.1:8000/api/translate')return;const error=request.failure()?.errorText;if(error==='net::ERR_ABORTED')cancellationCounts.browserRequestAborted++;else cancellationCounts.browserOtherRequestFailure++;});
 await context.route('**/*',route=>{
  const url=route.request().url();if(url===main||url===next)return route.fulfill({contentType:'text/html',body:fixture()});
  if(url===mobile)return route.fulfill({contentType:'text/html',body:fixture('Synthetic second tab')});
  if(url===nested)return route.fulfill({contentType:'text/html',body:fixture('Synthetic hostile sibling')});
  if(url===other)return route.fulfill({contentType:'text/html',body:fixture('Synthetic unrelated site')});
  if(url.startsWith('chrome-extension://')||url.startsWith('about:'))return route.continue();
  // The actual extension worker fetches these exact fixture URLs. Playwright
  // may route service-worker requests too; do not self-block the test API.
  if(['http://127.0.0.1:8000/api/translate','http://127.0.0.1:8000/api/health'].includes(url)){routeCounts.allowedLoopback++;return route.continue();}
  if(url.startsWith('http://127.0.0.1:8000/'))routeCounts.blockedLoopback++;else routeCounts.blockedExternal++;
  external.push(url);return route.abort();
 });
 const worker=context.serviceWorkers()[0]||await context.waitForEvent('serviceworker',{timeout:15000});// Node URL gives null for chrome-extension; use protocol and host explicitly.
 const workerUrl=new URL(worker.url());assert.equal(workerUrl.protocol,'chrome-extension:');origin=`chrome-extension://${workerUrl.host}`;
 assert.equal(workerUrl.pathname,'/background.js');
 // Observe the actual worker's active AbortSignal through the disposable test
 // debugging context. Only retain a signal reference, not caption data or a
 // capability; do not call abort(), invoke handlers, alter settings or modify
 // extension flow. Server socket lifetime under Playwright interception is
 // independent of a canceled client fetch, so record it only as telemetry.
 const beginCancelWitness=async()=>{const ready=await worker.evaluate(()=>{const jobs=[...inflight.values()];if(jobs.length!==1||jobs[0].controller.signal.aborted)return false;const signal=jobs[0].controller.signal;const witness={signal,beganAt:performance.now(),abortedAt:null};signal.addEventListener('abort',()=>{witness.abortedAt=performance.now();},{once:true});globalThis.__islTestCancellationWitness=witness;return true;});assert.equal(ready,true,'Expected exactly one actual live worker request before cancellation');};
 const verifyCancelWitness=async(text)=>{const aborted=await worker.evaluate(async()=>{const witness=globalThis.__islTestCancellationWitness;const deadline=(witness?.beganAt??0)+1000;while(witness&&!witness.signal.aborted&&performance.now()<deadline)await new Promise(r=>setTimeout(r,20));delete globalThis.__islTestCancellationWitness;return witness?.signal.aborted===true&&witness.abortedAt!==null&&witness.abortedAt<=deadline;});assert.equal(aborted,true,'Actual worker AbortSignal did not cancel within 1s, before delayed response and 2s API timeout');cancellationCounts.workerSignalAbortVerified++;void text;};
 const page=context.pages()[0]||await context.newPage();await page.goto(main);await awaitSource(page,'Synthetic first');await assertTextOnly(page);await sleep(400);assert.equal(requests.length,0,'Default off must cause zero network, even health.');
 // Extension-owned actual popup document as a tab, NOT Chrome toolbar action. Its own real JS/storage is exercised; tab sender must be denied popup-only health.
 const popup=await context.newPage();await popup.goto(origin+'/popup.html');await popup.waitForFunction(()=>document.querySelector('#healthText').textContent.includes('Local translation off'));assert.equal(await popup.locator('#toggleApi').isChecked(),false);assert.equal(requests.length,0);
 const bad=await popup.evaluate(()=>chrome.runtime.sendMessage({action:'ISL_TRANSLATE',text:'Synthetic forged popup',request_id:1}));assert.equal(bad.ok,false);assert.match(bad.error,/Unauthorized/);
 const retired=await popup.evaluate(()=>chrome.runtime.sendMessage({action:'ISL_STUDIO_HEALTH'}));assert.equal(retired.ok,false);assert.equal(requests.length,0);
 await setOptIn(popup,true);await until(()=>sent('Synthetic first').length===1,'explicit opt-in did not send caption');await awaitEnglish(page,'Synthetic first');assert.equal((await pref(popup)).apiOptInV1,true);assert.equal(await caption(page).textContent(),'Synthetic first');assert.equal(await page.getByText('/private/test-only/path-not-to-echo').count(),0);assert.equal(await page.getByText('NOT_A_SIGN').count(),0);await assertTextOnly(page);
 // As an opened extension tab popup-only health is rejected; do not assert actual toolbar popup success here.
 const badHealth=await popup.evaluate(()=>chrome.runtime.sendMessage({action:'ISL_HEALTH'}));assert.equal(badHealth.ok,false);assert.match(badHealth.error,/Unauthorized/);assert.equal(requests.filter(r=>r.kind==='health').length,0);
 await page.evaluate(()=>{window.postMessage({action:'ISL_TRANSLATE',text:'Synthetic forged page',request_id:999},location.origin);const f=document.createElement('iframe');f.id='hostile-sibling';f.src='https://www.youtube.com/watch?v=synthetic-sibling';document.body.append(f);});
 await page.frameLocator('#hostile-sibling').locator('.ytp-caption-segment').waitFor();await sleep(350);assert.equal(await page.frameLocator('#hostile-sibling').locator('.islcb-root').count(),0);assert.equal(sent('Synthetic hostile sibling').length,0);assert.equal(sent('Synthetic forged page').length,0);
 const untrusted=await context.newPage();await untrusted.goto(other);await untrusted.locator('.ytp-caption-segment').waitFor();await sleep(300);assert.equal(await untrusted.locator('.islcb-root').count(),0);assert.equal(sent('Synthetic unrelated site').length,0);await untrusted.close();
 const page2=await context.newPage();await page2.goto(mobile);await awaitEnglish(page2,'Synthetic second tab');assert.equal(await caption(page2).textContent(),'Synthetic second tab');await assertTextOnly(page2);
 await setCaption(page,'Synthetic delayed stale');await until(()=>sent('Synthetic delayed stale').length===1,'missing delayed caption');await beginCancelWitness();await setCaption(page,'Synthetic fresh.');await verifyCancelWitness('Synthetic delayed stale');await awaitEnglish(page,'Synthetic fresh.');await sleep(1650);assert.equal(await caption(page).textContent(),'Synthetic fresh.');assert.match(await english(page).textContent(),/Synthetic fresh\./);assert.equal(await caption(page2).textContent(),'Synthetic second tab');
 // CC hidden while request in-flight. Independent second tab remains valid.
 await setCaption(page,'Synthetic delayed hidden');await until(()=>sent('Synthetic delayed hidden').length===1,'missing hidden candidate');await beginCancelWitness();await page.locator('.ytp-caption-window-container').evaluate(n=>n.style.display='none');await verifyCancelWitness('Synthetic delayed hidden');await page.waitForFunction(()=>!document.querySelector('.islcb-caption-text'));await sleep(1650);assert.equal(await caption(page).count(),0);assert.equal(await caption(page2).textContent(),'Synthetic second tab');
 // Same-document navigation and synthetic video events, no footage or audio.
 await setCaption(page,'Synthetic delayed navigation');await until(()=>sent('Synthetic delayed navigation').length===1,'missing navigation candidate');
 await beginCancelWitness();await page.evaluate(()=>{document.querySelector('.ytp-caption-window-container').style.display='none';history.pushState({},'', '/watch?v=synthetic-next');dispatchEvent(new Event('yt-navigate-finish'));});await verifyCancelWitness('Synthetic delayed navigation');
 await page.waitForFunction(()=>!document.querySelector('.islcb-caption-text'));await sleep(1650);assert.equal(await caption(page).count(),0);
 await setCaption(page,'Synthetic delayed bare navigation');await until(()=>sent('Synthetic delayed bare navigation').length===1,'missing bare navigation candidate');
 await page.evaluate(()=>{document.querySelector('.ytp-caption-window-container').style.display='none';history.pushState({},'', '/watch?v=synthetic-a');});
 await page.waitForFunction(()=>!document.querySelector('.islcb-caption-text'));await sleep(1650);assert.equal(await caption(page).count(),0);assert.equal(await english(page).isVisible(),false);
 // A page-world expando does not change a native HTMLMediaElement getter
 // in the real isolated extension world. Generate silent flat-color canvas
 // frames locally; no camera, mic, audio, downloaded media or user permission.
 const silentFixture=await page.evaluate(async()=>{const v=document.createElement('video'),c=document.createElement('canvas');c.width=c.height=16;const ctx=c.getContext('2d');ctx.fillStyle='#0c2238';ctx.fillRect(0,0,16,16);const stream=c.captureStream(10);window.__syntheticVideoStream=stream;window.__syntheticVideoTimer=setInterval(()=>{ctx.fillStyle=ctx.fillStyle==='#0c2238'?'#0d2339':'#0c2238';ctx.fillRect(0,0,16,16);},80);v.muted=true;v.playsInline=true;v.srcObject=stream;document.querySelector('#movie_player').append(v);await v.play();return {paused:v.paused,audio:stream.getAudioTracks().length,video:stream.getVideoTracks().length};});assert.deepEqual(silentFixture,{paused:false,audio:0,video:1});
 await setCaption(page,'Synthetic delayed pause');await until(()=>sent('Synthetic delayed pause').length===1,'missing pause candidate');await beginCancelWitness();await page.evaluate(()=>document.querySelector('video').pause());assert.equal(await page.locator('video').evaluate(v=>v.paused),true);await verifyCancelWitness('Synthetic delayed pause');await sleep(1650);assert.equal(await english(page).isVisible(),false);assert.equal(await caption(page).textContent(),'Synthetic delayed pause');
 await page.evaluate(()=>document.querySelector('video').dispatchEvent(new Event('seeking')));await page.waitForFunction(()=>!document.querySelector('.islcb-caption-text'));await page.evaluate(()=>{window.__syntheticVideoStream.getTracks().forEach(t=>t.stop());clearInterval(window.__syntheticVideoTimer);document.querySelector('video').remove();delete window.__syntheticVideoStream;delete window.__syntheticVideoTimer;});
 // Opt-out cancels both tabs; explicit API settings are local not sync, no caption persisted.
 await setCaption(page,'Synthetic delayed optout');await until(()=>sent('Synthetic delayed optout').length===1,'missing optout fixture');await beginCancelWitness();await setOptIn(popup,false);await verifyCancelWitness('Synthetic delayed optout');await popup.waitForFunction(()=>document.querySelector('#healthText').textContent.includes('Local translation off'));await sleep(1650);assert.equal(await caption(page).textContent(),'Synthetic delayed optout');assert.equal(await english(page).isVisible(),false);assert.equal(await english(page2).isVisible(),false);const n=translations().length;await setCaption(page,'Synthetic off');await awaitSource(page,'Synthetic off');await sleep(400);assert.equal(translations().length,n);
 const storage=await popup.evaluate(async()=>({local:await chrome.storage.local.get(null),sync:await chrome.storage.sync.get(null)}));assert.equal(storage.local.apiOptInV1,false);assert.equal(storage.sync.apiOptInV1,undefined);assert.equal(storage.sync.apiBase,undefined);assert.ok(!JSON.stringify(storage).includes('Synthetic'));
 // Explicit invalid URL revokes consent and is not persisted. Use the real popup's input boundary.
 await setOptIn(popup,true);await awaitEnglish(page,'Synthetic off');await popup.locator('#apiBase').fill('https://invalid.invalid/?secret=fixture');await popup.locator('#apiBase').press('Tab');await popup.waitForFunction(async()=>!(await chrome.storage.local.get('apiOptInV1')).apiOptInV1);assert.equal(await popup.locator('#toggleApi').isChecked(),false);assert.equal((await pref(popup)).apiBase,'http://127.0.0.1:8000');assert.equal(await english(page).isVisible(),false);
 // Confirm worker termination is real. Re-enable with the real popup document; stale reply cannot become fresh; new caption after reload works.
 await popup.locator('#apiBase').fill('http://127.0.0.1:8000');await popup.locator('#apiBase').press('Tab');await setOptIn(popup,true);await awaitEnglish(page,'Synthetic off');await setCaption(page,'Synthetic delayed restart');await until(()=>sent('Synthetic delayed restart').length===1,'missing restart fixture');
 const cdp=await context.newCDPSession(page);const targets=await cdp.send('Target.getTargets');const tgt=targets.targetInfos.find(t=>t.type==='service_worker'&&t.url===worker.url());assert.ok(tgt,'real MV3 worker target missing');assert.ok((await cdp.send('Target.closeTarget',{targetId:tgt.targetId})).success);await sleep(1650);assert.equal(await english(page).isVisible(),false);await page.goto(next);await awaitEnglish(page,'Synthetic first');await setCaption(page,'Synthetic post restart');await awaitEnglish(page,'Synthetic post restart');await assertTextOnly(page);
 // Failure inputs in independent fresh documents to avoid intentionally long API retry backoff.
 for(const text of ['Synthetic mismatch','Synthetic missing','Synthetic oversized','Synthetic redirect']){
  await page.reload();await awaitSource(page,'Synthetic first');await awaitEnglish(page,'Synthetic first');await setCaption(page,text);await until(()=>sent(text).length===1,'missing controlled failure request');await sleep(350);assert.equal(await caption(page).textContent(),text);assert.equal(await english(page).isVisible(),false);await assertTextOnly(page);
 }
 assert.deepEqual(faults,[]);assert.deepEqual(unexpected,[]);assert.equal(external.filter(u=>!u.endsWith('/favicon.ico')).length,0);
 console.log('ACTUAL production manifest synthetic installed MV3 test passed: unchanged extension, extension-owned popup document opt-in/out (toolbar health intentionally not claimed), storage, isolated top frames/tabs, local bounded HTTP, stale cancellation and actual worker stop/reload, unavailable/oversize/mismatch/redirect fallback, no avatar bridge or external network.');
}finally{console.log('Synthetic fixture routing counts (categorical only):',JSON.stringify(routeCounts));cancellationCounts.serverEarlyCloseObserved=translations().filter(r=>r.closedEarly).length;console.log('Synthetic cancellation evidence counts (categorical only):',JSON.stringify(cancellationCounts));if(context)await context.close();server.closeAllConnections();await new Promise(resolve=>server.close(resolve));fs.rmSync(temp,{recursive:true,force:true});}

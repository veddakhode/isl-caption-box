/** Actual local Chromium + synthetic page and Chrome messaging; no external site. */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import { fileURLToPath } from 'node:url';
import { chromium } from '../../../apps/web/node_modules/playwright/index.mjs';
const browser=await chromium.launch({
  ...(process.env.CHROMIUM_PATH?{executablePath:process.env.CHROMIUM_PATH}:{}),args:['--no-sandbox'],
});
try {
  const page=await browser.newPage();
  const faults=[];
  const remote=[];
  page.on('pageerror',err=>faults.push(String(err)));
  const source='https://www.youtube.com/watch?v=synthetic';
  const html=`<!doctype html><html><body><div id="movie_player" class="html5-video-player" style="width:800px;height:450px;position:relative">
  <div class="ytp-caption-window-container"><span class="ytp-caption-segment">Hello</span></div></div></body></html>`;
  await page.route('**/*',route=>{
    const url=route.request().url();
    if(url===source || url==='https://example.invalid/')return route.fulfill({contentType:'text/html',body:html});
    remote.push(url); return route.abort();
  });
  await page.addInitScript(()=>{
    window.messages=[];
    window.callbacks=new Map();
    window.localSettings={};
    const listeners=[];
    window.changeStorage=(changes,area)=>{
      if(area==='local')for(const [k,v] of Object.entries(changes))window.localSettings[k]=v.newValue;
      listeners.forEach(fn=>fn(changes,area));
    };
    window.chrome={
      runtime:{id:'synthetic-extension',sendMessage:(message,cb)=>{
        window.messages.push(message);
        if(message.action==='ISL_TRANSLATE')window.callbacks.set(message.request_id,cb);
        else cb({ok:true});
      }},
      storage:{
        sync:{get:async()=>({enabled:true,size:'M',useApi:true,studioUrl:'https://bad.invalid',apiBase:'https://bad.invalid'}),
          set:async()=>{}},
        local:{get:async()=>({...window.localSettings})},
        onChanged:{addListener:fn=>listeners.push(fn)},
      },
    };
    window.respond=(id,englishText)=>{
      const msg=window.messages.find(m=>m.action==='ISL_TRANSLATE'&&m.request_id===id);
      window.callbacks.get(id)?.({ok:true,result:{sourceText:msg.text,englishText,sourceLanguage:'eng_Latn',translationBackend:'heuristic_fallback',warning:''}});
    };
  });
  await page.goto(source);
  await page.addStyleTag({path:fileURLToPath(new URL('../content.css',import.meta.url))});
  await page.addScriptTag({path:fileURLToPath(new URL('../privacy.js',import.meta.url))});
  await page.addScriptTag({path:fileURLToPath(new URL('../content.js',import.meta.url))});
  const caption=page.locator('.islcb-caption-text');
  const english=page.locator('.islcb-source-line');
  await caption.waitFor();
  const manifest=JSON.parse(fs.readFileSync(new URL('../manifest.json',import.meta.url),'utf8'));
  assert.equal(manifest.name,'SignSaath');assert.equal(manifest.action.default_title,'SignSaath');
  assert.equal(await page.locator('.islcb-brand').textContent(),'SignSaath');
  assert.equal(await page.locator('.islcb-brand').evaluate(n=>getComputedStyle(n).textTransform),'none');
  assert.equal(await page.getByRole('region',{name:'SignSaath text captions'}).count(),1);
  await page.getByRole('button',{name:'S',exact:true}).click();
  const fit=await page.evaluate(()=>{
    const controls=document.querySelector('.islcb-controls').getBoundingClientRect();
    const badge=document.querySelector('.islcb-title-group .islcb-badge:last-child').getBoundingClientRect();
    const root=document.querySelector('.islcb-root').getBoundingClientRect();
    return controls.right<=root.right&&badge.right<=root.right&&(badge.right<=controls.left||controls.top>=badge.bottom);
  });
  assert.ok(fit,'new name and caption controls fit small overlay');
  await page.getByRole('button',{name:'M',exact:true}).click();
  await page.getByRole('button',{name:'Minimize SignSaath captions'}).click();
  const restore=page.getByRole('button',{name:'Restore SignSaath captions'});
  assert.match(await restore.textContent(),/SignSaath/);
  await restore.click();
  assert.equal(await caption.textContent(),'Hello');
  assert.equal(await page.locator('iframe').count(),0);
  assert.equal(await page.getByRole('button',{name:'3D off'}).isDisabled(),true);
  await page.waitForTimeout(350);
  assert.equal(await page.evaluate(()=>messages.length),0,'legacy synced default never enables API');
  await page.evaluate(()=>changeStorage({apiBase:{newValue:'http://127.0.0.1:8000'},apiOptInV1:{newValue:true}},'local'));
  await page.waitForFunction(()=>messages.some(m=>m.action==='ISL_TRANSLATE'));
  const first=await page.evaluate(()=>messages.find(m=>m.action==='ISL_TRANSLATE'));
  assert.equal(first.text,'Hello');
  await page.locator('.ytp-caption-segment').evaluate(n=>n.textContent='Hello.');
  await page.waitForFunction(()=>messages.filter(m=>m.action==='ISL_TRANSLATE').length===2);
  assert.equal(await caption.textContent(),'Hello.');
  const second=await page.evaluate(()=>messages.filter(m=>m.action==='ISL_TRANSLATE')[1]);
  assert.ok(second.request_id!==first.request_id);
  assert.ok(await page.evaluate(id=>messages.some(m=>m.action==='ISL_CANCEL'&&m.request_id===id),first.request_id));
  await page.evaluate(id=>respond(id,'Late OLD translation'),first.request_id);
  await page.waitForTimeout(80);
  assert.equal(await english.isVisible(),false);
  await page.evaluate(id=>respond(id,'Fresh translation'),second.request_id);
  await english.waitFor();
  assert.equal(await caption.textContent(),'Hello.');
  assert.match(await english.textContent(),/English preview \(unvalidated\): Fresh translation/);
  assert.equal(await page.locator('.islcb-pill').count(),0);
  assert.equal(await page.locator('iframe').count(),0);

  // An in-flight caption is cancelled on CC disappearance; stale reply cannot
  // revive it. A punctuation-only update was not lost to normalized dedup.
  await page.locator('.ytp-caption-segment').evaluate(n=>n.textContent='New caption');
  await page.waitForFunction(()=>messages.filter(m=>m.action==='ISL_TRANSLATE').length===3);
  const third=await page.evaluate(()=>messages.filter(m=>m.action==='ISL_TRANSLATE')[2]);
  await page.locator('.ytp-caption-window-container').evaluate(n=>n.style.display='none');
  await page.waitForFunction(id=>messages.some(m=>m.action==='ISL_CANCEL'&&m.request_id===id),third.request_id);
  await page.evaluate(id=>respond(id,'Must stay absent'),third.request_id);
  await page.waitForTimeout(100);
  assert.equal(await caption.count(),0); assert.equal(await english.isVisible(),false);

  await page.locator('.ytp-caption-window-container').evaluate(n=>{n.style.display='';n.querySelector('span').textContent='Pending opt-out';});
  await page.waitForFunction(()=>messages.filter(m=>m.action==='ISL_TRANSLATE').length===4);
  const fourth=await page.evaluate(()=>messages.filter(m=>m.action==='ISL_TRANSLATE')[3]);
  await page.evaluate(()=>changeStorage({apiOptInV1:{newValue:false}},'local'));
  await page.evaluate(id=>respond(id,'Must not appear'),fourth.request_id);
  await page.waitForTimeout(250);
  assert.equal(await caption.textContent(),'Pending opt-out');
  assert.equal(await english.isVisible(),false);
  assert.equal(await page.evaluate(()=>messages.filter(m=>m.action==='ISL_TRANSLATE').length),4);

  // SPA navigation cancels/debounces, clears stale text and never sends it.
  await page.evaluate(()=>{document.querySelector('.ytp-caption-window-container').style.display='none';
    history.pushState({},'', '/watch?v=synthetic2');dispatchEvent(new Event('yt-navigate-finish'));});
  await page.waitForTimeout(250);
  assert.equal(await caption.count(),0);
  assert.equal(await page.evaluate(()=>messages.filter(m=>m.action==='ISL_TRANSLATE').length),4);

  // A real DOM video element with controlled playback properties exercises
  // the seek/pause listeners without loading any footage or audio.
  await page.evaluate(()=>{
    const video=document.createElement('video');window.syntheticVideo=video;window.syntheticPaused=false;
    Object.defineProperty(video,'paused',{get:()=>window.syntheticPaused});
    document.querySelector('#movie_player').append(video);
    changeStorage({apiOptInV1:{newValue:true}},'local');
    const container=document.querySelector('.ytp-caption-window-container');
    container.style.display='';container.querySelector('span').textContent='Pause fixture';
  });
  await page.waitForFunction(()=>messages.filter(m=>m.action==='ISL_TRANSLATE').length>=5);
  const fifth=await page.evaluate(()=>messages.filter(m=>m.action==='ISL_TRANSLATE').at(-1));
  await page.evaluate(()=>{window.syntheticPaused=true;window.syntheticVideo.dispatchEvent(new Event('pause'));});
  await page.waitForFunction(id=>messages.some(m=>m.action==='ISL_CANCEL'&&m.request_id===id),fifth.request_id);
  await page.evaluate(id=>respond(id,'Unavailable paused translation'),fifth.request_id);
  await page.waitForTimeout(120);
  assert.equal(await caption.textContent(),'Pause fixture');
  assert.equal(await english.isVisible(),false);
  await page.evaluate(()=>window.syntheticVideo.dispatchEvent(new Event('seeking')));
  await page.waitForTimeout(100);
  assert.equal(await caption.count(),0);
  assert.deepEqual(faults,[]);
  assert.equal(remote.filter(url=>!url.endsWith('/favicon.ico')).length,0);

  // Even artificial injection on a different site is fail-closed.
  await page.goto('https://example.invalid/');
  await page.addScriptTag({path:fileURLToPath(new URL('../privacy.js',import.meta.url))});
  await page.addScriptTag({path:fileURLToPath(new URL('../content.js',import.meta.url))});
  assert.equal(await page.locator('.islcb-root').count(),0);
  assert.equal(await page.evaluate(()=>messages.length),0);
  const popup=await browser.newPage();
  await popup.evaluate(()=>{
    window.localPrefs={};window.saved=[];window.healthCalls=[];
    window.chrome={runtime:{sendMessage:async message=>{healthCalls.push(message);return {ok:true,neural:false};}},
      storage:{sync:{get:async()=>({enabled:true,size:'M',useApi:true,apiBase:'https://bad.invalid'}),set:async()=>{}},
        local:{get:async()=>({...localPrefs}),set:async values=>{Object.assign(localPrefs,values);saved.push(values);}}}};
  });
  const popupHtml=fs.readFileSync(new URL('../popup.html',import.meta.url),'utf8')
    .replace(/<script[^>]*><\/script>/g,'').replace(/<link[^>]+>/g,'');
  await popup.setContent(popupHtml);
  assert.equal(await popup.title(),'SignSaath');
  assert.equal(await popup.getByRole('heading',{name:'SignSaath',exact:true}).count(),1);
  await popup.addScriptTag({path:fileURLToPath(new URL('../privacy.js',import.meta.url))});
  await popup.addScriptTag({path:fileURLToPath(new URL('../popup.js',import.meta.url))});
  await popup.waitForFunction(()=>document.querySelector('#healthText').textContent.includes('Local translation off'));
  assert.equal(await popup.locator('#toggleApi').isChecked(),false);
  assert.equal(await popup.evaluate(()=>healthCalls.length),0);
  await popup.locator('#toggleApi').check();
  await popup.waitForFunction(()=>localPrefs.apiOptInV1===true&&healthCalls.length===1);
  await popup.locator('#apiBase').fill('https://remote.invalid/?secret=fixture');
  await popup.locator('#apiBase').press('Tab');
  await popup.waitForFunction(()=>localPrefs.apiOptInV1===false);
  assert.equal(await popup.locator('#toggleApi').isChecked(),false);
  assert.equal(await popup.evaluate(()=>JSON.stringify(saved).includes('remote.invalid')),false);
  await popup.locator('#apiBase').fill('http://localhost:8000');
  await popup.locator('#apiBase').press('Tab');
  await popup.waitForFunction(()=>localPrefs.apiBase==='http://localhost:8000');
  assert.equal(await popup.locator('#toggleApi').isChecked(),false);
  assert.equal(await popup.evaluate(()=>healthCalls.length),1);
  await popup.close();
  console.log('Synthetic Chromium YouTube DOM passed: default-off, punctuation, explicit opt-in, original source + labelled English, stale reply/cancel, CC hidden, opt-out, navigation, pause/seek cancellation, no iframe, no unsupported-host overlay; actual popup default-off, explicit local consent and unsafe URL revocation.');
}finally{await browser.close();}

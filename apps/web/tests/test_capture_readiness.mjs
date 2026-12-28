/** Actual local browser smoke; no uploaded avatar, no external site or model. */
import assert from 'node:assert/strict';
import { chromium } from 'playwright';
const base=process.env.ISL_SMOKE_URL || 'http://127.0.0.1:8080';
assert.ok(['localhost','127.0.0.1'].includes(new URL(base).hostname),'Smoke must stay loopback-only');
const browser=await chromium.launch({headless:true,executablePath:process.env.ISL_CHROMIUM_PATH || undefined,args:['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader']});
try {
  const page=await browser.newPage({viewport:{width:480,height:540}});
  const historicalRequests=[]; page.on('request',r=>{ if(r.url().includes('/avatars/default.vrm')) historicalRequests.push(r.url()); });
  await page.goto(base+'/?export=1',{waitUntil:'load'});
  await page.waitForFunction(()=>window.__ISL_EXPORT_API__?.ready && window.__ISL_EXPORT_API__.getState().ready,undefined,{timeout:45000});
  let state=await page.evaluate(()=>window.__ISL_EXPORT_API__.getState());
  assert.equal(state.avatarMode,'builtin'); assert.equal(state.avatarError,null); assert.equal(state.renderError,null);
  assert.equal(historicalRequests.length,0);
  const one=await page.screenshot({omitBackground:true});
  await page.evaluate(()=>window.__ISL_EXPORT_API__.setTime(1));
  await page.evaluate(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r))));
  state=await page.evaluate(()=>window.__ISL_EXPORT_API__.getState());
  assert.equal(state.timeSec,1); assert.ok(state.ready);
  const two=await page.screenshot({omitBackground:true}); assert.ok(one.length>1000 && two.length>1000); assert.notDeepEqual(one,two);
  // Deterministically delay the chosen avatar. A visible provisional rig is not ready.
  let release; const gate=new Promise(r=>{release=r;});
  let requested; const requestSeen=new Promise(r=>{requested=r;});
  await page.route('**/local-avatar/avatar.vrm',async route=>{requested();await gate;await route.fulfill({status:404,body:'missing'});});
  await page.goto(base+'/?export=1&avatar=local',{waitUntil:'load'});
  await Promise.race([requestSeen,new Promise((_,reject)=>setTimeout(()=>reject(new Error('Local mount was not requested')),15000))]);
  await page.waitForFunction(()=>Boolean(window.__ISL_EXPORT_API__),undefined,{timeout:15000});
  assert.equal(await page.evaluate(()=>window.__ISL_EXPORT_API__.ready),false);
  release();
  await page.waitForFunction(()=>Boolean(window.__ISL_EXPORT_API__?.getState().avatarError),undefined,{timeout:30000});
  state=await page.evaluate(()=>window.__ISL_EXPORT_API__.getState()); assert.equal(state.avatarMode,'builtin'); assert.equal(state.ready,false);
  const broken=await browser.newPage();
  await broken.addInitScript(()=>{const get=HTMLCanvasElement.prototype.getContext; HTMLCanvasElement.prototype.getContext=function(type,...args){return type.startsWith('webgl')?null:get.call(this,type,...args);};});
  await broken.goto(base+'/?export=1',{waitUntil:'load'});
  await broken.waitForFunction(()=>Boolean(window.__ISL_EXPORT_API__?.getState().renderError),undefined,{timeout:15000});
  assert.equal(await broken.evaluate(()=>window.__ISL_EXPORT_API__.ready),false);
  console.log('Browser verified built-in capture, delayed local selection, failed mount, no WebGL and no historical avatar request');
} finally { await browser.close(); }

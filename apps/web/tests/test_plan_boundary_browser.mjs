/** Real browser boundary tests with synthetic HTTP responses; no external data. */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {chromium} from 'playwright';
const base=process.env.ISL_SMOKE_URL||'http://127.0.0.1:8080';
assert.ok(['localhost','127.0.0.1'].includes(new URL(base).hostname));
const fixture=JSON.parse(fs.readFileSync(new URL('../../../data/test_en_srt_plan.json',import.meta.url),'utf8'));
const browser=await chromium.launch({headless:true,executablePath:process.env.ISL_CHROMIUM_PATH||undefined,args:['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader']});
try {
  const page=await browser.newPage({viewport:{width:1366,height:900}});
  const faults=[];page.on('pageerror',e=>faults.push(e.message));
  await page.route('**/api/health',route=>route.fulfill({json:{status:'ok',lexicon_entries:0}}));
  let release;let seen;let gate=new Promise(r=>release=r);let requested=new Promise(r=>seen=r);
  let payload=fixture;
  await page.route('**/api/plan',async route=>{const body=payload;seen();await gate;await route.fulfill({json:body});});
  await page.goto(base,{waitUntil:'load'});
  await page.waitForFunction(()=>window.__ISL_EXPORT_API__?.ready,undefined,{timeout:30000});
  await page.getByRole('checkbox',{name:'Pipeline API'}).check();
  await page.getByText(/Pipeline API online/).waitFor();
  const script=page.getByLabel('Script or subtitle text');
  await script.fill('A synthetic test request.');
  await page.getByRole('button',{name:'Generate Plan'}).click();await requested;
  await page.locator('.preset-chip').nth(1).click();
  const preserved=await page.evaluate(()=>window.__ISL_EXPORT_API__.getState().sourceLanguage);
  const delayed=page.waitForResponse(r=>r.url().endsWith('/api/plan'));
  release();await delayed;await page.waitForTimeout(250);
  assert.equal(await page.evaluate(()=>window.__ISL_EXPORT_API__.getState().sourceLanguage),preserved);
  assert.ok(await page.getByRole('button',{name:'Generate Plan'}).isEnabled());
  // A valid outer object with malformed inner pose used to pass the shallow validation.
  payload=structuredClone(fixture);payload.frames[0].pose=null;
  gate=Promise.resolve();
  await script.fill('Hello!');
  await page.getByRole('button',{name:'Generate Plan'}).click();
  await page.getByText(/incompatible CaptionPlan payload/).waitFor();
  assert.ok(await page.getByRole('button',{name:'Generate Plan'}).isEnabled());
  assert.equal(await page.evaluate(()=>window.__ISL_EXPORT_API__.getState().translationBackend),'identity_en');
  const unchanged=await page.evaluate(()=>window.__ISL_EXPORT_API__.getDuration());
  const invalid=await page.evaluate(p=>{try{window.__ISL_EXPORT_API__.loadPlan(p);return false;}catch{return true;}},payload);
  assert.ok(invalid);assert.equal(await page.evaluate(()=>window.__ISL_EXPORT_API__.getDuration()),unchanged);
  await page.getByRole('checkbox',{name:'Pipeline API'}).uncheck();
  await script.fill('1\n00:00:00,000 --> 09:00:00,000\nHello!');
  await page.getByRole('button',{name:'Generate Plan'}).click();
  await page.getByText(/Caption plan rejected/).waitFor();
  assert.equal(await page.evaluate(()=>window.__ISL_EXPORT_API__.getDuration()),unchanged);
  // Incoming valid plan stays supported; exact export time clamped to duration.
  await page.evaluate(p=>window.__ISL_EXPORT_API__.loadPlan(p),fixture);
  await page.evaluate(()=>window.__ISL_EXPORT_API__.setTime(1e9));
  assert.equal(await page.evaluate(()=>window.__ISL_EXPORT_API__.getState().timeSec),fixture.duration_sec);
  // A compatible streaming response can contain a malformed timestamp-like clause.
  // Select it through the actual existing live panel; no parser exception may escape.
  const session='a'.repeat(43);
  await page.route('**/api/stream-session',route=>route.fulfill({json:{session_id:session}}));
  await page.route('**/api/stream-chunk',route=>route.fulfill({json:{session_id:session,flushed:true,emitted:[{cue_index:1,cue_id:'synthetic',start_sec:0,end_sec:1,source_text:'00:00:00,000 --> invalid',english_text:'',source_language:'eng_Latn',source_language_label:'English',translation_backend:'identity_en',gloss_tokens:[],nmm_markers:['neutral'],flush_reason:'manual_flush',warnings:[]}],pending_text:'',pending_word_count:0,deduplicated_words:0,buffer_age_sec:0}}));
  await page.routeWebSocket('**/api/ws/stream',ws=>ws.close());
  await page.getByRole('tab',{name:'Live L4'}).click();
  await page.getByRole('textbox',{name:'Manual caption chunk'}).fill('synthetic');
  await page.getByRole('button',{name:'Send chunk'}).click();
  await page.getByRole('button',{name:'Generate separate unvalidated Studio preview for clause 1'}).click();
  await page.getByText(/Live clause rejected/).waitFor();
  assert.equal(await page.evaluate(()=>window.__ISL_EXPORT_API__.getDuration()),fixture.duration_sec);
  assert.deepEqual(faults,[]);
  console.log('Browser verified delayed response cannot overwrite preset; malformed API fallback, invalid export rejection, oversized offline timeline rejection, valid fixture export, clamped time, malformed live clause guard.');
} finally {await browser.close();}

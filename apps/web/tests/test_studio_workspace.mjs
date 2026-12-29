/** Local-only Studio workspace visual and interaction regression. Verifies Day & Night themes, CITAH stage backdrop, desktop zero-scroll cockpit, cue view switcher, shortcuts, Educator isolation, and WCAG AA contrast. */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import {chromium} from 'playwright';
const base=process.env.ISL_SMOKE_URL||'http://127.0.0.1:8080';
assert.ok(['localhost','127.0.0.1'].includes(new URL(base).hostname));
const origin=new URL(base).origin;
const browser=await chromium.launch({headless:true,executablePath:process.env.ISL_CHROMIUM_PATH||undefined,args:['--no-sandbox','--disable-dev-shm-usage','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader']});
const wait={timeout:90000};
const screenshots=process.env.ISL_STUDIO_SCREENSHOT_DIR;
if(screenshots)fs.mkdirSync(screenshots,{recursive:true});
const themes=['day','night'];
function lum(rgb) {
 const ch=rgb.match(/[\d.]+/g).slice(0,3).map(x=>Number(x)/255).map(x=>x<=.04045?x/12.92:((x+.055)/1.055)**2.4);
 return ch[0]*.2126+ch[1]*.7152+ch[2]*.0722;
}
function contrast(a,b){const x=lum(a),y=lum(b);return (Math.max(x,y)+.05)/(Math.min(x,y)+.05)}
async function checkLayout(page,width,height){
 const dimensions=await page.evaluate(()=>({vw:innerWidth,vh:innerHeight,docW:document.documentElement.scrollWidth,bodyW:document.body.scrollWidth,docH:document.documentElement.scrollHeight}));
 assert.ok(dimensions.docW<=width+1&&dimensions.bodyW<=width+1,JSON.stringify(dimensions));
 const headerPaint=await page.evaluate(()=>{
  const h=getComputedStyle(document.querySelector('.studio-header'));
  const g=getComputedStyle(document.querySelector('.studio-grid'));
  const a=getComputedStyle(document.querySelector('.studio-voice-aurora'));
  const tabs=getComputedStyle(document.querySelector('.inspector-tabs'));
  return {headerZ:Number(h.zIndex),gridZ:Number(g.zIndex),auroraZ:Number(a.zIndex),headerBg:h.backgroundColor,headerBlur:h.backdropFilter,tabsBlur:tabs.backdropFilter,tabsIsolation:tabs.isolation};
 });
 assert.ok(headerPaint.headerZ>headerPaint.gridZ&&headerPaint.headerZ>headerPaint.auroraZ,JSON.stringify(headerPaint));
 assert.match(headerPaint.headerBg,/^rgb\(/,'header uses opaque theme backdrop');
 assert.equal(headerPaint.headerBlur,'none');assert.equal(headerPaint.tabsBlur,'none');assert.equal(headerPaint.tabsIsolation,'isolate');
 const cards=await page.locator('.studio-preview-card,.studio-review,.controls-column').evaluateAll(els=>els.map(e=>{const {left,top,width,height}=e.getBoundingClientRect();return {left,top,width,height}}));
 assert.equal(cards.length,3);
 if(width>=1024){
  assert.ok(cards[0].left<cards[2].left,JSON.stringify(cards));
  assert.ok(Math.abs(cards[0].top-cards[2].top)<=24,JSON.stringify(cards));
  assert.ok(dimensions.docH<=height+1,`Desktop zero-scroll exceeded ${height}px: ${JSON.stringify(dimensions)}`);
 }else{
  assert.ok(cards[0].top<cards[1].top&&cards[1].top<cards[2].top,JSON.stringify(cards));
 }
}
async function colorPair(page,selector){
 return page.locator(selector).first().evaluate(e=>{const c=getComputedStyle(e);return [c.color,c.backgroundColor]});
}
try{
 for(const [width,height] of [[320,900],[390,844],[1366,768],[1366,900]]){
  const page=await browser.newPage({viewport:{width,height},reducedMotion:'reduce',acceptDownloads:true});
  page.setDefaultTimeout(90000);page.setDefaultNavigationTimeout(90000);
  const faults=[],external=[];page.on('pageerror',e=>faults.push(e.message));
  await page.route('**/*',r=>new URL(r.request().url()).origin===origin?r.continue():(external.push(r.request().url()),r.abort()));
  await page.goto(base,{waitUntil:'domcontentloaded'});
  await page.locator('.studio-shell').waitFor(wait);
  await page.waitForFunction(()=>window.__ISL_EXPORT_API__?.getState().ready,undefined,wait);
  await page.evaluate(()=>document.fonts.ready);
  assert.equal(await page.locator('.studio-shell').getAttribute('data-studio-theme'),'day');
  assert.equal(await page.locator('.studio-bg-noise-canvas').count(),1);
  const toggle=page.getByRole('button',{name:'Switch to Night mode',exact:true});
  assert.equal(await toggle.isVisible(),true);
  await toggle.focus();assert.ok(await toggle.evaluate(e=>e.matches(':focus-visible')));
  for(const t of themes){
   if(t==='night') await page.getByRole('button',{name:'Switch to Night mode',exact:true}).click();
   else if((await page.locator('.studio-shell').getAttribute('data-studio-theme'))!=='day') await page.getByRole('button',{name:'Switch to Day mode',exact:true}).click();
   assert.equal(await page.locator('.studio-shell').getAttribute('data-studio-theme'),t);
   await checkLayout(page,width,height);
   for(const sel of ['.studio-shell','.controls-column','.studio-boundary','.studio-source-warning','.script-textarea','.preset-chip.is-active','.action-row .btn--primary','.gloss-token-btn--wh','.gloss-token-btn--time','.gloss-token-btn--neg']){
    const pair=await colorPair(page,sel);
    assert.ok(contrast(...pair)>=4.5,`${t}/${sel}: ${JSON.stringify(pair)} ${contrast(...pair)}`);
   }
   await page.evaluate(()=>window.__ISL_EXPORT_API__.setTime(6.5));
   await page.locator('.isl-nmm-badge--question').waitFor(wait);
   const qPair=await colorPair(page,'.isl-nmm-badge--question');
   assert.ok(contrast(...qPair)>=4.5,`${t}/.isl-nmm-badge--question: ${JSON.stringify(qPair)} ${contrast(...qPair)}`);
   await page.evaluate(()=>window.__ISL_EXPORT_API__.setTime(9.5));
   await page.locator('.isl-nmm-badge--negation').waitFor(wait);
   const nPair=await colorPair(page,'.isl-nmm-badge--negation');
   assert.ok(contrast(...nPair)>=4.5,`${t}/.isl-nmm-badge--negation: ${JSON.stringify(nPair)} ${contrast(...nPair)}`);
   await page.evaluate(()=>window.__ISL_EXPORT_API__.setTime(0));
   for(const bSel of ['.script-textarea','.studio-theme-icon-btn','.toggle-chip--quick']){
    const border=await page.locator(bSel).first().evaluate(e=>[getComputedStyle(e).borderColor,getComputedStyle(e).backgroundColor]);
    assert.ok(contrast(...border)>=3,`${t} control border ${bSel}: ${JSON.stringify(border)}`);
   }
   const transition=await page.locator('.action-row .btn--primary').evaluate(e=>getComputedStyle(e).transitionDuration);
   assert.equal(transition,'1e-05s');
   if(screenshots){await page.screenshot({path:path.join(screenshots,`Studio-${t}-${width}x${height}.png`),fullPage:true,timeout:90000});}
  }
  await page.reload({waitUntil:'domcontentloaded'});assert.equal(await page.locator('.studio-shell').getAttribute('data-studio-theme'),'night');
  await page.evaluate(()=>localStorage.setItem('signsaath.studio.theme','ivory-indigo'));
  await page.reload({waitUntil:'domcontentloaded'});assert.equal(await page.locator('.studio-shell').getAttribute('data-studio-theme'),'day');
  await page.evaluate(()=>localStorage.setItem('signsaath.studio.theme','invalid'));
  await page.reload({waitUntil:'domcontentloaded'});assert.equal(await page.locator('.studio-shell').getAttribute('data-studio-theme'),'day');
  await page.waitForFunction(()=>window.__ISL_EXPORT_API__?.getState().ready,undefined,wait);

  const edit=page.getByRole('button',{name:'Edit script',exact:true});
  await edit.focus();await page.keyboard.press('Enter');
  assert.ok(await page.getByLabel('Script or subtitle text').evaluate(e=>e===document.activeElement));
  const back=page.getByRole('button',{name:'Back to preview',exact:true});
  await back.focus();await page.keyboard.press('Enter');
  assert.ok(await page.locator('.studio-preview-card .studio-section-heading h2').evaluate(e=>e===document.activeElement));
  assert.ok(await page.getByRole('note',{name:'Signing safety notice'}).isVisible());
  assert.match(await page.getByRole('note',{name:'Signing safety notice'}).innerText(),/Do not use as an ISL interpretation/);
  assert.ok(await page.getByRole('status',{name:'Plan warnings'}).isVisible());
  assert.ok(await page.getByRole('status',{name:'Plan warnings'}).locator('.warning-item').count()>0);
  const firstMarker=page.locator('.studio-review .cue-card').first().locator('.studio-cue-details summary');
  await firstMarker.focus();await page.keyboard.press('Enter');
  assert.ok(await firstMarker.locator('..').evaluate(e=>e.open));
  assert.ok(await firstMarker.locator('..').locator('.cue-tokens').isVisible());
  await firstMarker.focus();await page.keyboard.press('Enter');
  assert.equal(await firstMarker.locator('..').evaluate(e=>e.open),false);

  const expandBtn=page.getByRole('button',{name:/Expand all cue glosses/});
  await expandBtn.click();
  assert.equal(await page.locator('.studio-cue-details[open]').count(),4);
  const firstCue=page.locator('.studio-review .cue-card').first();
  await firstCue.locator('.studio-cue-details summary').click();
  assert.equal(await page.locator('.studio-cue-details[open]').count(),3);
  await page.getByRole('button',{name:'List',exact:true}).click();
  assert.equal(await page.locator('.cue-list.is-list-mode').count(),1);
  await page.getByRole('button',{name:'Cards',exact:true}).click();
  assert.equal(await page.locator('.cue-list.is-list-mode').count(),0);

  const scriptTab=page.getByRole('tab',{name:'Script',exact:true});
  await scriptTab.focus();await page.keyboard.press('ArrowRight');
  assert.equal(await page.getByRole('tab',{name:'Live L4'}).getAttribute('aria-selected'),'true');
  await checkLayout(page,width,height);
  await page.keyboard.press('ArrowRight');
  assert.equal(await page.getByRole('tab',{name:'Avatar',exact:true}).getAttribute('aria-selected'),'true');
  await checkLayout(page,width,height);
  await page.keyboard.press('ArrowRight');
  assert.equal(await page.getByRole('tab',{name:'Export',exact:true}).getAttribute('aria-selected'),'true');
  await checkLayout(page,width,height);
  if(width===1366){
   const dl=page.waitForEvent('download');await page.getByRole('button',{name:/Caption Plan JSON/}).click();assert.match((await dl).suggestedFilename(),/caption-plan/);
  }
  await page.getByRole('tab',{name:'Export',exact:true}).focus();await page.keyboard.press('Home');assert.equal(await scriptTab.getAttribute('aria-selected'),'true');
  const preset=page.locator('.preset-chip').nth(1);await preset.focus();await page.keyboard.press('Enter');assert.equal(await preset.getAttribute('aria-pressed'),'true');
  const input=page.getByLabel('Script or subtitle text');
  await input.fill('Hello! SignSaath Studio workspace test.');
  await input.press('Space');
  assert.equal(await page.getByRole('button',{name:'Play caption box'}).isVisible(),true);
  await page.getByRole('button',{name:'Generate Plan'}).click();
  await page.locator('.studio-review .cue-source').first().waitFor(wait);
  assert.match(await page.locator('.studio-review').innerText(),/workspace test/i);

  const file=page.getByLabel('Import SRT, VTT or TXT file');
  await file.focus();assert.ok(await file.evaluate(e=>e===document.activeElement));
  await file.setInputFiles({name:'fixture.vtt',mimeType:'text/vtt',buffer:Buffer.from('WEBVTT\n\n00:00:00.000 --> 00:00:02.000\nHello!\n\n00:00:02.000 --> 00:00:04.000\nWelcome!\n')});
  await page.waitForFunction(()=>document.querySelector('.studio-review')?.textContent.includes('Welcome!'),undefined,wait);
  await page.getByRole('button',{name:'Generate Plan'}).click();

  const seek=page.getByRole('slider',{name:'Seek timeline'});
  await seek.focus();await page.keyboard.press('End');assert.ok(Number(await seek.inputValue())>0);
  await page.getByRole('button',{name:'Reset to start'}).click();
  const stage=page.locator('.stage-viewport');const initial=await stage.boundingBox();
  await page.getByRole('button',{name:'Play caption box'}).click();await page.getByRole('button',{name:'Pause playback'}).waitFor(wait);
  assert.equal(await page.locator('.studio-shell.is-speech-active').count(),1);
  assert.equal(await page.locator('.stage-viewport.is-speech-active').count(),1);
  await page.getByRole('button',{name:'Pause playback'}).click();
  assert.equal(await page.locator('.studio-shell.is-speech-active').count(),0);
  const after=await stage.boundingBox();assert.equal(after.height,initial.height,'stage height stable during playback');
  await page.locator('.studio-shell h1').click();
  await page.keyboard.press('Space');await page.getByRole('button',{name:'Pause playback'}).waitFor(wait);
  assert.equal(await page.locator('.studio-shell.is-speech-active').count(),1);
  await page.keyboard.press('r');await page.getByRole('button',{name:'Play caption box'}).waitFor(wait);
  assert.equal(await page.locator('.studio-shell.is-speech-active').count(),0);

  await page.getByRole('button',{name:/^Playback speed:/}).click();const speedOpt=page.getByRole('menu',{name:'Playback speed presets'}).getByRole('menuitemradio',{name:'0.75x',exact:true});await speedOpt.click();assert.equal(await page.getByRole('button',{name:'Playback speed: 0.75x'}).isVisible(),true);
  const speedTrigger=page.getByRole('button',{name:/^Playback speed:/});
  assert.ok(await speedTrigger.evaluate(e=>document.activeElement===e));
  await speedTrigger.press('Enter');
  const speedMenu=page.getByRole('menu',{name:'Playback speed presets'});
  await speedMenu.getByRole('menuitemradio',{name:'0.75x',exact:true}).waitFor(wait);
  assert.ok(await speedMenu.getByRole('menuitemradio',{name:'0.75x',exact:true}).evaluate(e=>document.activeElement===e));
  await page.keyboard.press('ArrowDown');
  assert.ok(await speedMenu.getByRole('menuitemradio',{name:'1x',exact:true}).evaluate(e=>document.activeElement===e));
  await page.keyboard.press('End');
  assert.ok(await speedMenu.getByRole('menuitemradio',{name:'2x',exact:true}).evaluate(e=>document.activeElement===e));
  await page.keyboard.press('Home');
  assert.ok(await speedMenu.getByRole('menuitemradio',{name:'0.5x',exact:true}).evaluate(e=>document.activeElement===e));
  await page.keyboard.press('ArrowUp');
  assert.ok(await speedMenu.getByRole('menuitemradio',{name:'2x',exact:true}).evaluate(e=>document.activeElement===e));
  await page.keyboard.press('Enter');
  assert.equal(await speedMenu.count(),0);
  assert.ok(await page.getByRole('button',{name:'Playback speed: 2x'}).evaluate(e=>document.activeElement===e));
  await speedTrigger.press('ArrowDown');await speedMenu.waitFor(wait);
  await page.keyboard.press('Escape');assert.equal(await speedMenu.count(),0);
  assert.ok(await speedTrigger.evaluate(e=>document.activeElement===e));
  await speedTrigger.press('Enter');await speedMenu.waitFor(wait);
  await page.keyboard.press('Tab');assert.equal(await speedMenu.count(),0);
  assert.ok(await page.getByRole('group',{name:'Caption box size'}).getByRole('button',{name:'S',exact:true}).evaluate(e=>document.activeElement===e));
  await speedTrigger.click();await speedMenu.waitFor(wait);
  await page.getByRole('button',{name:'Cards',exact:true}).click();assert.equal(await speedMenu.count(),0);

  await page.getByRole('group',{name:'Caption box size'}).getByRole('button',{name:'L',exact:true}).click();assert.equal(await page.getByRole('group',{name:'Caption box size'}).getByRole('button',{name:'L',exact:true}).getAttribute('aria-pressed'),'true');
  const summary=page.locator('.studio-preview-settings summary');await summary.focus();await page.keyboard.press('Enter');
  const gloss=page.getByRole('checkbox',{name:'ISL Gloss'});assert.ok(await gloss.isVisible());await gloss.uncheck();await gloss.check();
  await checkLayout(page,width,height);

  await page.getByRole('button',{name:'Switch to Night mode',exact:true}).click();
  const enter=page.getByRole('button',{name:'Digital Educator',exact:true});await enter.focus();await page.keyboard.press('Enter');
  await page.getByTestId('educator-view').waitFor(wait);assert.equal(await page.locator('[data-studio-theme]').count(),0);
  await page.getByRole('button',{name:'Studio',exact:true}).click();
  assert.equal(await page.locator('.studio-shell').getAttribute('data-studio-theme'),'night');
  assert.ok(await enter.evaluate(e=>e===document.activeElement));

  const playBox=await page.getByRole('button',{name:'Play caption box'}).boundingBox();
  assert.ok(playBox&&playBox.y+playBox.height<=height,`Play button below fold at ${width}x${height}: ${JSON.stringify(playBox)}`);
  assert.deepEqual(faults,[]);assert.deepEqual(external,[]);
  await page.close();
  console.log(`Studio ${width}x${height} Day/Night CITAH cockpit, contrast & Educator isolation passed.`);
 }

 const blocked=await browser.newPage();
 await blocked.addInitScript(()=>{Object.defineProperty(window,'localStorage',{get(){throw new Error('disabled')}})});
 blocked.setDefaultTimeout(90000);blocked.setDefaultNavigationTimeout(90000);
 await blocked.goto(base,{waitUntil:'domcontentloaded'});
 assert.equal(await blocked.locator('.studio-shell').getAttribute('data-studio-theme'),'day');
 await blocked.getByRole('button',{name:'Switch to Night mode',exact:true}).click();
 assert.equal(await blocked.locator('.studio-shell').getAttribute('data-studio-theme'),'night');
 await blocked.reload({waitUntil:'domcontentloaded'});
 assert.equal(await blocked.locator('.studio-shell').getAttribute('data-studio-theme'),'day');
 await blocked.close();
 console.log('Storage unavailable: session-only theme choice remains functional.');
}finally{await browser.close()}

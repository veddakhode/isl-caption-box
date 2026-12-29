/** Local-only Studio workspace visual and interaction regression. Tests actual controls, no signing-accuracy claim. */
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
const themes=['quiet-teal','ivory-indigo','night-ink'];
function lum(rgb) {
 const ch=rgb.match(/[\d.]+/g).slice(0,3).map(x=>Number(x)/255).map(x=>x<=.04045?x/12.92:((x+.055)/1.055)**2.4);
 return ch[0]*.2126+ch[1]*.7152+ch[2]*.0722;
}
function contrast(a,b){const x=lum(a),y=lum(b);return (Math.max(x,y)+.05)/(Math.min(x,y)+.05)}
async function checkLayout(page,width){
 const dimensions=await page.evaluate(()=>({vw:innerWidth,doc:document.documentElement.scrollWidth,body:document.body.scrollWidth,canvas:document.querySelector('.stage-viewport')?.getBoundingClientRect().width}));
 assert.ok(dimensions.doc<=width+1&&dimensions.body<=width+1,JSON.stringify(dimensions));
 const cards=await page.locator('.controls-column,.studio-preview-card,.studio-review').evaluateAll(els=>els.map(e=>{const {left,top,width,height}=e.getBoundingClientRect();return {left,top,width,height}}));
 assert.equal(cards.length,3);
 assert.ok(cards[0].top < cards[1].top && cards[1].top < cards[2].top,JSON.stringify(cards));
 assert.ok(Math.abs(cards[0].left-cards[1].left)<=2&&Math.abs(cards[1].left-cards[2].left)<=2,JSON.stringify(cards));
 assert.ok(Math.abs(cards[0].width-cards[1].width)<=2&&Math.abs(cards[1].width-cards[2].width)<=2,JSON.stringify(cards));
 assert.ok(cards[1].top-(cards[0].top+cards[0].height)<=4 && cards[2].top-(cards[1].top+cards[1].height)<=20,JSON.stringify(cards));
 console.log('V3 geometry',width,JSON.stringify(cards));
}
async function colorPair(page,selector){
 return page.locator(selector).first().evaluate(e=>{const c=getComputedStyle(e);return [c.color,c.backgroundColor]});
}
try{
 for(const width of [320,390,1366]){
  const page=await browser.newPage({viewport:{width,height:900},reducedMotion:'reduce',acceptDownloads:true});
  page.setDefaultTimeout(90000);page.setDefaultNavigationTimeout(90000);
  const faults=[],external=[];page.on('pageerror',e=>faults.push(e.message));
  await page.route('**/*',r=>new URL(r.request().url()).origin===origin?r.continue():(external.push(r.request().url()),r.abort()));
  await page.goto(base,{waitUntil:'domcontentloaded'});
  await page.locator('.studio-shell').waitFor(wait);
  await page.waitForFunction(()=>window.__ISL_EXPORT_API__?.getState().ready,undefined,wait);
  await page.evaluate(()=>document.fonts.ready);
  const theme=page.getByRole('combobox',{name:'Studio theme'});
  assert.equal(await theme.inputValue(),'quiet-teal');
  for(const t of themes){
   await theme.focus();assert.ok(await theme.evaluate(e=>e.matches(':focus-visible')));
   await theme.selectOption(t);assert.equal(await page.locator('.studio-shell').getAttribute('data-studio-theme'),t);
   await checkLayout(page,width);
   for(const sel of ['.studio-shell','.controls-column','.studio-boundary','.studio-source-warning','.script-textarea','.preset-chip.is-active','.action-row .btn--primary','.gloss-token-btn--wh','.gloss-token-btn--time','.gloss-token-btn--neg']){
    const pair=await colorPair(page,sel);assert.ok(contrast(...pair)>=4.5,`${t}/${sel}: ${JSON.stringify(pair)} ${contrast(...pair)}`);
   }
   // Validate the visible control outline against its background at each palette.
   const border=await page.locator('.script-textarea').evaluate(e=>[getComputedStyle(e).borderColor,getComputedStyle(e).backgroundColor]);
   assert.ok(contrast(...border)>=3,`${t}: control border ${JSON.stringify(border)}`);
   const transition=await page.locator('.action-row .btn--primary').evaluate(e=>getComputedStyle(e).transitionDuration);
   assert.equal(transition,'0s');
   if(screenshots){await theme.evaluate(e=>e.blur());await page.screenshot({path:path.join(screenshots,`Studio-${t}-${width}.png`),fullPage:true,timeout:90000});}
   console.log(`Studio ${width}px ${t} layout and contrast passed.`);
  }
  // Local persistence and invalid values fail closed to the approved default.
  await page.reload({waitUntil:'domcontentloaded'});assert.equal(await theme.inputValue(),'night-ink');
  await page.evaluate(()=>localStorage.setItem('signsaath.studio.theme','invalid'));
  await page.reload({waitUntil:'domcontentloaded'});assert.equal(await theme.inputValue(),'quiet-teal');
  await page.waitForFunction(()=>window.__ISL_EXPORT_API__?.getState().ready,undefined,wait);
  const edit=page.getByRole('button',{name:'Edit script',exact:true});
  await edit.focus();await page.keyboard.press('Enter');
  assert.ok(await page.getByLabel('Script or subtitle text').evaluate(e=>e===document.activeElement));
  const back=page.getByRole('button',{name:'Back to preview',exact:true});
  await back.focus();await page.keyboard.press('Enter');
  assert.ok(await page.locator('.studio-preview-card .studio-section-heading h2').evaluate(e=>e===document.activeElement));
  const firstCue=page.locator('.studio-review .cue-card').first();
  assert.ok(await firstCue.locator('.cue-source').isVisible());
  const marker=firstCue.locator('.studio-cue-details summary');
  await marker.focus();await page.keyboard.press('Enter');
  assert.ok(await firstCue.locator('.studio-cue-details').evaluate(e=>e.open));
  assert.ok(await firstCue.locator('.cue-tokens').isVisible());
  await marker.focus();await page.keyboard.press('Enter');
  const script=page.getByRole('tab',{name:'Script',exact:true});
  await script.focus();await page.keyboard.press('ArrowRight');
  assert.equal(await page.getByRole('tab',{name:'Live L4'}).getAttribute('aria-selected'),'true');
  await checkLayout(page,width);
  await page.keyboard.press('ArrowRight');
  assert.equal(await page.getByRole('tab',{name:'Avatar',exact:true}).getAttribute('aria-selected'),'true');
  await checkLayout(page,width);
  await page.keyboard.press('ArrowRight');
  assert.equal(await page.getByRole('tab',{name:'Export',exact:true}).getAttribute('aria-selected'),'true');
  await checkLayout(page,width);
  if(width===1366){
   const dl=page.waitForEvent('download');await page.getByRole('button',{name:/Caption Plan JSON/}).click();assert.match((await dl).suggestedFilename(),/caption-plan/);
  }
  await page.getByRole('tab',{name:'Export',exact:true}).focus();await page.keyboard.press('Home');assert.equal(await script.getAttribute('aria-selected'),'true');
  const preset=page.locator('.preset-chip').nth(1);await preset.focus();await page.keyboard.press('Enter');assert.equal(await preset.getAttribute('aria-pressed'),'true');
  const input=page.getByLabel('Script or subtitle text');
  await input.fill('Hello! SignSaath Studio workspace test.');await page.getByRole('button',{name:'Generate Plan'}).click();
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
  await page.getByRole('button',{name:'Pause playback'}).click();
  const after=await stage.boundingBox();assert.equal(after.height,initial.height,'stage height stable during playback');
  await page.getByRole('combobox',{name:'Playback speed'}).selectOption('0.75');
  await page.getByRole('group',{name:'Caption box size'}).getByRole('button',{name:'L',exact:true}).click();assert.equal(await page.getByRole('group',{name:'Caption box size'}).getByRole('button',{name:'L',exact:true}).getAttribute('aria-pressed'),'true');
  const summary=page.locator('.studio-preview-settings summary');await summary.focus();await page.keyboard.press('Enter');
  const gloss=page.getByRole('checkbox',{name:'ISL Gloss'});assert.ok(await gloss.isVisible());await gloss.uncheck();await gloss.check();
  await checkLayout(page,width);
  await theme.selectOption('night-ink');
  const enter=page.getByRole('button',{name:'Digital Educator',exact:true});await enter.focus();await page.keyboard.press('Enter');await page.getByTestId('educator-view').waitFor(wait);assert.equal(await page.locator('[data-studio-theme]').count(),0);
  await page.getByRole('button',{name:'Studio',exact:true}).click();assert.equal(await theme.inputValue(),'night-ink');
  assert.ok(await enter.evaluate(e=>e===document.activeElement));
  assert.deepEqual(faults,[]);assert.deepEqual(external,[]);
  await page.close();console.log(`Studio ${width}px, three themes/contrast, storage, keyboard tabs, script/import/transport/overlay and Educator isolation passed.`);
 }
 const blocked=await browser.newPage();
 await blocked.addInitScript(()=>{Object.defineProperty(window,'localStorage',{get(){throw new Error('disabled')}})});
 blocked.setDefaultTimeout(90000);blocked.setDefaultNavigationTimeout(90000);
 await blocked.goto(base,{waitUntil:'domcontentloaded'});const control=blocked.getByRole('combobox',{name:'Studio theme'});
 assert.equal(await control.inputValue(),'quiet-teal');await control.selectOption('night-ink');
 assert.equal(await control.inputValue(),'night-ink');await blocked.reload({waitUntil:'domcontentloaded'});assert.equal(await control.inputValue(),'quiet-teal');
 await blocked.close();console.log('Storage unavailable: session-only theme choice remains functional.');
}finally{await browser.close()}

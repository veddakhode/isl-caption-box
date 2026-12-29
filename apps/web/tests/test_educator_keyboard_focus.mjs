/** Actual Chromium regression: keyboard view transitions and narrow learner layout. */
import assert from 'node:assert/strict';
import { chromium } from 'playwright';
const base=process.env.ISL_SMOKE_URL||'http://127.0.0.1:8080';
assert.ok(['localhost','127.0.0.1'].includes(new URL(base).hostname));
const origin=new URL(base).origin;
const browser=await chromium.launch({headless:true,executablePath:process.env.ISL_CHROMIUM_PATH||undefined,args:['--no-sandbox','--disable-dev-shm-usage','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader']});
const wait={timeout:30000};
try {
 for (const width of [320,390,1366]) {
  const page=await browser.newPage({viewport:{width,height:900}});
  let faults=[];page.on('pageerror',e=>faults.push(e.message));
  // Only localhost test app; no actual lesson link or external service opened.
  await page.route('**/*',r=>new URL(r.request().url()).origin===origin?r.continue():r.abort());
  await page.goto(base+'/?view=educator');
  await page.getByTestId('educator-view').waitFor(wait);
  assert.notEqual(await page.evaluate(()=>document.activeElement?.tagName),'H1','direct deep-link must not steal focus');
  await page.goto(base);
  const enter=page.getByRole('button',{name:'Digital Educator',exact:true});
  await enter.focus();await page.keyboard.press('Enter');
  const heading=page.getByRole('heading',{name:'Lesson preview',exact:true});await heading.waitFor(wait);
  await page.waitForFunction(()=>document.activeElement?.tagName==='H1',undefined,wait);
  assert.ok(await heading.evaluate(x=>x===document.activeElement));
  assert.ok(await heading.evaluate(x=>x.matches(':focus-visible')),'destination has visible keyboard focus');
  await page.keyboard.press('Tab');assert.equal(await page.evaluate(()=>document.activeElement?.getAttribute('aria-label')),'Upload lesson video');
  const cc=page.getByRole('button',{name:'Closed captions',exact:true});await cc.focus();await page.keyboard.press('Space');assert.equal(await cc.getAttribute('aria-pressed'),'false');assert.equal(await page.getByTestId('educator-captions').isVisible(),false);await page.keyboard.press('Space');assert.equal(await cc.getAttribute('aria-pressed'),'true');
  const splitter=page.getByRole('separator',{name:'Resize video and signer panels'});await splitter.focus();const initial=await splitter.getAttribute('aria-valuenow');assert.equal(await splitter.getAttribute('aria-orientation'),width<700?'horizontal':'vertical');await page.keyboard.press('Home');assert.equal(await splitter.getAttribute('aria-valuenow'),await splitter.getAttribute('aria-valuemax'));await page.keyboard.press('End');assert.equal(await splitter.getAttribute('aria-valuenow'),await splitter.getAttribute('aria-valuemin'));await page.keyboard.press('Escape');assert.equal(await splitter.getAttribute('aria-valuenow'),initial);
  const isl=page.getByRole('button',{name:'Indian Sign Language preview',exact:true});await isl.focus();await page.keyboard.press('Space');assert.equal(await isl.getAttribute('aria-pressed'),'false');assert.equal(await splitter.count(),0);await page.keyboard.press('Space');assert.equal(await isl.getAttribute('aria-pressed'),'true');
  const settings=page.locator('summary');await settings.focus();await page.keyboard.press('Enter');assert.equal(await page.locator('details').getAttribute('open'),'');
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'no mobile educator overflow');
  const back=page.getByRole('button',{name:'Studio',exact:true});await back.focus();await page.keyboard.press('Enter');await enter.waitFor(wait);assert.ok(await enter.evaluate(x=>x===document.activeElement),'restore initiating Studio control');
  assert.equal(new URL(page.url()).searchParams.has('view'),false);
  // Pointer activation follows the same navigation without leaving a lost focus.
  await enter.click();await heading.waitFor(wait);assert.ok(await heading.evaluate(x=>x===document.activeElement));assert.equal(new URL(page.url()).searchParams.get('view'),'educator');
  await back.click();await enter.waitFor(wait);assert.ok(await enter.evaluate(x=>x===document.activeElement));assert.equal(new URL(page.url()).searchParams.has('view'),false);
  // Switching from a software-WebGL preview can take longer than the network load.
  // Keep the complete load and readiness assertion; allow the same 90s budget as Studio QA.
  await page.goto(base+'/learn',{waitUntil:'load',timeout:90000});await page.getByTestId('learn-empty').waitFor(wait);
  assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth+1),'no Learn overflow');
  // Five original links remain reachable in order, plus the new non-media theme control.
  const learnFocus=['A','BUTTON','A','A','A','A'];
  for(const tag of learnFocus){
   await page.keyboard.press('Tab');
   assert.ok(await page.evaluate(expected=>document.activeElement?.tagName===expected&&document.activeElement?.matches(':focus-visible'),tag),'Learn links and theme control keyboard reachable');
   if(tag==='BUTTON')assert.match(await page.evaluate(()=>document.activeElement?.getAttribute('aria-label')),/^Switch to (Night|Day) mode$/);
  }
  assert.deepEqual(faults,[]);await page.close();
  console.log(`Actual Chromium ${width}px educator keyboard transition, CC/ISL, splitter, settings and Learn focus/geometry passed.`);
 }
}finally{await browser.close();}

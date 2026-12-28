/** Text-only brand consistency; existing mode boundaries remain independent. */
import assert from 'node:assert/strict';
import {chromium} from 'playwright';
const base=process.env.ISL_SMOKE_URL||'http://127.0.0.1:8080';
assert.ok(['localhost','127.0.0.1'].includes(new URL(base).hostname));
const browser=await chromium.launch({headless:true,executablePath:process.env.ISL_CHROMIUM_PATH||undefined,args:['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader']});
try{
  const page=await browser.newPage({viewport:{width:1366,height:900}});
  const errors=[];page.on('pageerror',e=>errors.push(e.message));
  await page.route('**/*',route=>new URL(route.request().url()).origin===new URL(base).origin?route.continue():route.abort());
  const title=async expected=>{await page.waitForFunction(t=>document.title===t,expected);assert.equal(await page.title(),expected);};
  await page.goto(base+'/',{waitUntil:'load'});
  await page.getByRole('heading',{name:'SignSaath Studio',exact:true}).waitFor();
  await title('SignSaath Studio');
  assert.match(await page.locator('meta[name=description]').getAttribute('content'),/^SignSaath/);
  await page.getByRole('button',{name:'Digital Educator',exact:true}).click();
  await page.getByTestId('educator-view').waitFor();
  await title('Digital Educator | SignSaath');
  assert.equal(await page.locator('.edu-brand strong').textContent(),'SignSaath');
  await page.getByRole('button',{name:'Studio',exact:true}).click();
  await page.getByRole('heading',{name:'SignSaath Studio',exact:true}).waitFor();
  await title('SignSaath Studio');
  await page.getByRole('link',{name:'Learn ISL',exact:true}).click();
  await page.getByTestId('learn-empty').waitFor();
  await title('Learn ISL | SignSaath');
  assert.equal(await page.getByRole('link',{name:'SignSaath Studio',exact:true}).textContent(),'SignSaath');
  assert.equal(await page.locator('canvas,video,iframe').count(),0);
  await page.goto(base+'/?export=1&view=educator',{waitUntil:'load'});
  await page.locator('.export-root').waitFor();
  await title('Overlay export | SignSaath');
  assert.equal(await page.locator('.studio-header,.edu-header,.learn-header').count(),0);
  await page.waitForFunction(()=>window.__ISL_EXPORT_API__?.ready,undefined,{timeout:45000});
  assert.equal(await page.evaluate(()=>window.__ISL_EXPORT_API__.getState().avatarMode),'builtin');
  assert.deepEqual(errors,[]);
  console.log('SignSaath visible text, title and mode boundaries verified for Studio, Digital Educator, Learn and frameless export.');
}finally{await browser.close();}

/** Lightweight browser verification of public empty route; never visit external resources. */
import assert from 'node:assert/strict';
import {chromium} from 'playwright';
const base=process.env.ISL_SMOKE_URL||'http://127.0.0.1:8080';
assert.ok(['localhost','127.0.0.1'].includes(new URL(base).hostname));
const browser=await chromium.launch({headless:true,executablePath:process.env.ISL_CHROMIUM_PATH||undefined,args:['--no-sandbox','--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader']});
try{
  for(const [width,height,route] of [[1366,900,'/learn'],[390,844,'/learn/'],[320,740,'/learn/unreleased?export=1&view=educator&avatar=local']]){
    const page=await browser.newPage({viewport:{width,height}});
    const errors=[],unexpected=[];
    page.on('pageerror',e=>errors.push(e.message));
    page.on('request',r=>{
      const url=new URL(r.url());
      if(url.origin!==new URL(base).origin||['xhr','fetch','media'].includes(r.resourceType())||url.pathname.startsWith('/api/')||url.pathname.endsWith('.vrm'))unexpected.push(r.url());
    });
    await page.route('**/*',route=>new URL(route.request().url()).origin===new URL(base).origin?route.continue():route.abort());
    await page.goto(base+route,{waitUntil:'load'});
    await page.getByTestId('learn-empty').waitFor();
    assert.equal(await page.title(),'Learn ISL | SignSaath');
    assert.equal(await page.getByRole('heading',{name:'Learn Indian Sign Language.'}).count(),1);
    assert.equal(await page.getByRole('heading',{name:'Reviewed lessons are being prepared.'}).count(),1);
    assert.equal(await page.locator('canvas,video,audio,iframe,input[type=file]').count(),0);
    assert.equal(await page.getByTestId('educator-view').count(),0);
    assert.equal(await page.evaluate(()=>Boolean(window.__ISL_EXPORT_API__)),false);
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=window.innerWidth));
    const official=page.getByRole('link',{name:/ISLRTC (basic ISL course|dictionary)/});
    assert.equal(await official.count(),2);
    const hrefs=await official.evaluateAll(links=>links.map(a=>[a.href,a.target,a.rel]));
    assert.deepEqual(hrefs,[
      ['https://islrtc.nic.in/online-basic-isl-course-in-self-learning-mode/','_blank','noopener noreferrer'],
      ['https://islrtc.nic.in/isl-dictionary/','_blank','noopener noreferrer']
    ]);
    assert.equal(await page.getByRole('button').count(),1);
    const theme=page.getByRole('button',{name:'Switch to Night mode',exact:true});
    await theme.focus();await page.keyboard.press('Enter');
    const switchBack=page.getByRole('button',{name:'Switch to Day mode',exact:true});
    assert.ok(await switchBack.evaluate(e=>e===document.activeElement));
    assert.equal(await page.getByTestId('learn-page').getAttribute('data-learn-theme'),'night');
    assert.equal(await page.evaluate(()=>localStorage.getItem('signsaath.studio.theme')),'night');
    await page.reload({waitUntil:'load'});
    assert.equal(await page.getByTestId('learn-page').getAttribute('data-learn-theme'),'night');
    await page.getByRole('button',{name:'Switch to Day mode',exact:true}).click();
    assert.equal(await page.getByTestId('learn-page').getAttribute('data-learn-theme'),'day');
    assert.ok(await page.evaluate(()=>document.documentElement.scrollWidth<=innerWidth));
    assert.deepEqual(errors,[]);assert.deepEqual(unexpected,[]);
    console.log('Learn empty route verified',width,height,route);
    if(process.env.ISL_LEARN_SCREENSHOT&&width===390)await page.screenshot({path:process.env.ISL_LEARN_SCREENSHOT,fullPage:true});
    await page.close();
  }
  // Smoke discoverability in Studio without waiting for the signer or engaging media.
  const page=await browser.newPage({viewport:{width:1366,height:900}});
  await page.goto(base+'/',{waitUntil:'domcontentloaded'});
  const link=page.getByRole('link',{name:'Learn ISL',exact:true});
  await link.waitFor();assert.equal(await link.getAttribute('href'),'/learn');
  await link.click();await page.getByTestId('learn-empty').waitFor();
  assert.equal(new URL(page.url()).pathname,'/learn');
  await page.close();
  console.log('Studio Learn entry navigates to the isolated empty route.');
}finally{await browser.close();}

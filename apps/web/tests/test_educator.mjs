/** Local-only browser regression for the optional educational view. */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import path from 'node:path';
import { chromium } from 'playwright';
const base=process.env.ISL_SMOKE_URL||'http://127.0.0.1:8080';
assert.ok(['localhost','127.0.0.1'].includes(new URL(base).hostname));
const browser=await chromium.launch({headless:true,executablePath:process.env.ISL_CHROMIUM_PATH||undefined,args:['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader']});
const screenshots=process.env.ISL_QA_SCREENSHOT_DIR;
if(screenshots)fs.mkdirSync(screenshots,{recursive:true});
const viewportWidths=[320,390,768,1024,1366,1920];
try {
  const page=await browser.newPage({viewport:{width:1366,height:900}});
  const faults=[];page.on('pageerror',e=>faults.push(e.message));
  await page.goto(base,{waitUntil:'load'});
  await page.getByRole('button',{name:'Digital Educator',exact:true}).click();
  await page.getByTestId('educator-view').waitFor();
  await page.waitForFunction(()=>window.__ISL_EXPORT_API__?.getState().ready,undefined,{timeout:30000});
  assert.ok(page.url().includes('view=educator'));
  const cc=page.getByRole('button',{name:'Closed captions',exact:true});
  const isl=page.getByRole('button',{name:'Indian Sign Language preview',exact:true});
  const divider=page.getByRole('separator',{name:'Resize video and signer panels'});
  const videoPanel=page.getByRole('region',{name:'Lesson video'});
  const signerPanel=page.getByRole('region',{name:'Indian Sign Language preview'});
  const captions=page.getByTestId('educator-captions');
  const checkOverflow=async()=>{
    const dimensions=await page.evaluate(()=>({w:innerWidth,sw:document.documentElement.scrollWidth,body:document.body.scrollWidth}));
    assert.ok(dimensions.sw<=dimensions.w+1 && dimensions.body<=dimensions.w+1,JSON.stringify(dimensions));
  };
  const checkFraming=async(count)=>{
    let max=0,minTracked=99;
    const duration=await page.evaluate(()=>window.__ISL_EXPORT_API__.getDuration());
    for(let i=0;i<count;i++){
      const t=(duration-.05)*i/Math.max(1,count-1);
      const state=await page.evaluate(t=>{window.__ISL_EXPORT_API__.setTime(t);return window.__ISL_EXPORT_API__.getState();},t);
      assert.ok(state.framing&&state.framing.tracked>=16,JSON.stringify(state.framing));
      max=Math.max(max,state.framing.maxAbsNdc);minTracked=Math.min(minTracked,state.framing.tracked);
      assert.ok(state.framing.maxAbsNdc<=.96,`guard exceeded at ${t}: ${JSON.stringify(state.framing)}`);
    }
    await page.evaluate(()=>window.__ISL_EXPORT_API__.setTime(0));
    return {max,minTracked,count};
  };
  await checkOverflow();
  const initial=Number(await divider.getAttribute('aria-valuenow'));assert.equal(initial,60);
  const vb=await videoPanel.boundingBox(),sb=await signerPanel.boundingBox();assert.ok(Math.abs(vb.width/(vb.width+sb.width)-.6)<.025);assert.ok(vb.height<=550&&sb.height<=550, `Media panel grew unexpectedly: ${vb.height}/${sb.height}`);
  await divider.focus();await divider.press('ArrowLeft');assert.equal(Number(await divider.getAttribute('aria-valuenow')),55);
  await divider.press('Shift+ArrowLeft');assert.equal(Number(await divider.getAttribute('aria-valuenow')),45);
  await divider.press('Escape');assert.equal(Number(await divider.getAttribute('aria-valuenow')),60);
  await page.getByRole('combobox',{name:'Player layout'}).selectOption('equal');assert.equal(Number(await divider.getAttribute('aria-valuenow')),50);
  await page.getByRole('combobox',{name:'Player layout'}).selectOption('balanced');
  await cc.click();assert.equal(await cc.getAttribute('aria-pressed'),'false');assert.equal(await captions.isVisible(),false);assert.equal(await isl.getAttribute('aria-pressed'),'true');
  await cc.click();assert.ok(await captions.isVisible());
  await isl.click();assert.equal(await isl.getAttribute('aria-pressed'),'false');assert.equal(await signerPanel.isVisible(),false);assert.equal(await cc.getAttribute('aria-pressed'),'true');
  await isl.click();assert.ok(await signerPanel.isVisible());
  console.log('Desktop frame bounds',await checkFraming(14));
  await page.evaluate(()=>window.__ISL_EXPORT_API__.setTime(1));
  if(screenshots)await page.screenshot({path:path.join(screenshots,'educator-desktop.png'),fullPage:true});
  for(const width of viewportWidths){await page.setViewportSize({width,height:width===1920?1080:844});await page.waitForTimeout(180);await checkOverflow();}
  await page.setViewportSize({width:390,height:844});await page.waitForTimeout(250);
  const mv=await videoPanel.boundingBox(),ms=await signerPanel.boundingBox(),mc=await captions.boundingBox();assert.ok(ms.y>mv.y&&mc.y>ms.y);assert.ok(mv.height<=360&&ms.height<=480, `Mobile media panel grew unexpectedly: ${mv.height}/${ms.height}`);
  assert.equal(await divider.isVisible(),false);assert.ok(await page.getByRole('button',{name:'Mute audio'}).isVisible());
  console.log('Mobile frame bounds',await checkFraming(14));
  await page.evaluate(()=>window.__ISL_EXPORT_API__.setTime(1));
  if(screenshots)await page.screenshot({path:path.join(screenshots,'educator-mobile.png'),fullPage:true});
  await page.setViewportSize({width:320,height:800});await page.waitForTimeout(180);await checkOverflow();
  await page.evaluate(()=>document.documentElement.style.fontSize='200%');await page.waitForTimeout(180);await checkOverflow();
  await page.evaluate(()=>document.documentElement.style.fontSize='');
  await page.setViewportSize({width:390,height:844});
  const fixture=process.env.ISL_TEST_VIDEO;
  if(fixture){
    await page.getByLabel('Upload lesson video',{exact:true}).setInputFiles(fixture);
    await page.waitForFunction(()=>document.querySelector('video')?.duration>3,undefined,{timeout:15000});
    await page.getByText(/Sample captions are not automatically synchronized/).waitFor();
    const srt='1\n00:00:00,000 --> 00:00:01,500\nHello!\n\n2\n00:00:01,500 --> 00:00:03,000\nQuantum.\n';
    await page.getByLabel('Load timed captions').setInputFiles({name:'synthetic-captions.srt',mimeType:'text/plain',buffer:Buffer.from(srt)});
    await page.getByText('Hello!',{exact:true}).waitFor();
    await page.getByRole('button',{name:'Mute audio'}).click();assert.equal(await page.locator('video').evaluate(v=>v.muted),true);
    await page.getByRole('button',{name:'Unmute audio'}).click();assert.equal(await page.locator('video').evaluate(v=>v.muted),false);
    const volume=page.getByRole('slider',{name:'Volume'});await volume.focus();await volume.press('Home');await volume.press('ArrowRight');
    assert.ok(Math.abs(await page.locator('video').evaluate(v=>v.volume)-.05)<.001);
    await page.getByRole('combobox',{name:'Playback speed'}).selectOption('1.25');assert.equal(await page.locator('video').evaluate(v=>v.playbackRate),1.25);
    await page.getByRole('combobox',{name:'Player layout'}).selectOption('focus');assert.equal(await videoPanel.isVisible(),false);
    await page.getByRole('button',{name:'Play lesson'}).click();await page.waitForFunction(()=>document.querySelector('video').currentTime>.3,undefined,{timeout:10000});
    await page.getByRole('button',{name:'Pause lesson'}).click();
    await page.getByRole('combobox',{name:'Player layout'}).selectOption('balanced');
    const seek=page.getByRole('slider',{name:'Seek lesson timeline'});await seek.focus();await seek.press('End');
    await page.getByText('No timed caption at this point.',{exact:true}).waitFor();assert.equal(await page.getByTestId('educator-signer-content').getAttribute('aria-hidden'),'true');
    await page.getByRole('button',{name:'Replay 10 seconds'}).click();await page.getByText('Hello!',{exact:true}).waitFor();
    await page.getByRole('button',{name:'Fullscreen',exact:true}).click();await page.getByRole('button',{name:'Exit fullscreen'}).waitFor();await page.getByRole('button',{name:'Exit fullscreen'}).click();await page.getByRole('button',{name:'Fullscreen',exact:true}).waitFor();
    if(screenshots)await page.screenshot({path:path.join(screenshots,'educator-local-video-mobile.png'),fullPage:true});
    console.log('Local video, unmatched captions, CC/ISL availability, mute, volume, focus, speed, seek, replay and fullscreen passed');
  } else console.log('No local video fixture supplied; video-specific assertions skipped.');
  await page.getByRole('button',{name:'Studio',exact:true}).click();await page.getByRole('heading',{name:'ISL Caption Box Studio'}).waitFor();
  assert.equal(await page.getByTestId('educator-view').count(),0);
  await page.goto(base+'/?export=1&view=educator',{waitUntil:'load'});await page.waitForFunction(()=>window.__ISL_EXPORT_API__?.ready,undefined,{timeout:30000});
  assert.equal(await page.getByTestId('educator-view').count(),0);assert.ok(await page.locator('[data-export-mode="1"]').isVisible());
  assert.deepEqual(faults,[]);console.log('Responsive educator, keyboard controls, framing and unchanged Studio/export entry points passed');
} finally {await browser.close();}

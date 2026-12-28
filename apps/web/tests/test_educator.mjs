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
    // Visibility and React layout updates can precede ResizeObserver. Wait
    // for the measured backing surface, not simply a visible parent panel.
    const matchingGeometry=()=>page.waitForFunction(()=>{
      const canvas=document.querySelector('.isl-canvas-wrap'),f=window.__ISL_EXPORT_API__?.getState().framing;
      return canvas?.clientWidth>1&&canvas?.clientHeight>1&&f?.safe&&f.width===Math.max(160,canvas.clientWidth)&&f.height===Math.max(160,canvas.clientHeight);
    },undefined,{timeout:30000});
    await matchingGeometry();
    await page.evaluate(()=>new Promise(r=>requestAnimationFrame(()=>requestAnimationFrame(r))));
    await matchingGeometry();
    let max=0,minTracked=99,minMargin=[1,1,1,1],lastDistance=0,lookY,eyeY,aspect;
    const duration=await page.evaluate(()=>window.__ISL_EXPORT_API__.getDuration());
    for(let i=0;i<count;i++){
      const t=(duration-.05)*i/Math.max(1,count-1);
      const {state,width,height}=await page.evaluate(t=>{
        const api=window.__ISL_EXPORT_API__,canvas=document.querySelector('.isl-canvas-wrap');api.setTime(t);
        return {state:api.getState(),width:Math.max(160,canvas.clientWidth),height:Math.max(160,canvas.clientHeight)};
      },t);
      const f=state.framing;
      assert.ok(f&&f.profile==='lesson_eye_level'&&f.safe&&f.tracked>=18&&f.supportCount>=144,JSON.stringify(state));
      assert.equal(f.fov,38);assert.equal(f.anchorSource,'builtin_eye_geometry');assert.ok(Math.abs(f.cameraY-f.eyeY)<1e-8);
      assert.ok(f.preflightSamples>=1&&f.preflightSamples<=48);
      assert.equal(f.width,width);assert.equal(f.height,height);
      assert.ok(Math.abs(f.aspect-width/height)<1e-8 && f.minDepth>.08 && f.maxDepth<30);
      assert.ok(f.left>=.08&&f.right>=.08&&f.top>=.10&&f.bottom>=.08,JSON.stringify(f));
      if(i>0){assert.ok(f.distance>=lastDistance-1e-8,'camera shrank while seeking');assert.equal(f.lookY,lookY);assert.equal(f.eyeY,eyeY);assert.equal(f.aspect,aspect,'visible profile resized during fixed-layout seek test');}
      lastDistance=f.distance;lookY=f.lookY;eyeY=f.eyeY;aspect=f.aspect;
      max=Math.max(max,f.maxAbsNdc);minTracked=Math.min(minTracked,f.tracked);minMargin=minMargin.map((m,j)=>Math.min(m,[f.left,f.right,f.top,f.bottom][j]));
    }
    const reverse=await page.evaluate(()=>{window.__ISL_EXPORT_API__.setTime(0);return window.__ISL_EXPORT_API__.getState().framing;});
    assert.ok(reverse.distance>=lastDistance-1e-8);assert.equal(reverse.lookY,lookY);assert.equal(reverse.eyeY,eyeY);assert.equal(reverse.aspect,aspect);
    return {max,minTracked,count,minMargin,aspect,eyeY,distance:reverse.distance};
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
  assert.ok(await divider.isVisible());assert.equal(await divider.getAttribute('aria-orientation'),'horizontal');
  assert.ok(await page.getByRole('button',{name:'Mute audio'}).isVisible());
  const portraitBefore=Number(await divider.getAttribute('aria-valuenow'));
  await divider.focus();await divider.press('ArrowDown');
  const portraitAfter=Number(await divider.getAttribute('aria-valuenow'));
  assert.equal(portraitAfter,Math.min(portraitBefore+5,Number(await divider.getAttribute('aria-valuemax'))));
  await divider.press('Shift+ArrowDown');const largerVideo=Number(await divider.getAttribute('aria-valuenow'));
  assert.equal(largerVideo,Math.min(portraitAfter+10,Number(await divider.getAttribute('aria-valuemax'))));
  await divider.press('Escape');assert.equal(Number(await divider.getAttribute('aria-valuenow')),portraitBefore);
  await divider.press('ArrowDown');const savedPortrait=Number(await divider.getAttribute('aria-valuenow'));
  await page.setViewportSize({width:1366,height:900});await page.waitForFunction(()=>document.querySelector('[role=separator]')?.getAttribute('aria-orientation')==='vertical');assert.equal(Number(await divider.getAttribute('aria-valuenow')),60);
  await page.setViewportSize({width:390,height:844});await page.waitForFunction(()=>document.querySelector('[role=separator]')?.getAttribute('aria-orientation')==='horizontal');assert.equal(Number(await divider.getAttribute('aria-valuenow')),savedPortrait);
  await page.reload({waitUntil:'load'});await page.waitForFunction(()=>window.__ISL_EXPORT_API__?.ready,undefined,{timeout:30000});await page.waitForFunction(()=>document.querySelector('[role=separator]')?.getAttribute('aria-orientation')==='horizontal');
  assert.equal(Number(await divider.getAttribute('aria-valuenow')),savedPortrait);
  const grip=await divider.boundingBox();await page.mouse.move(grip.x+grip.width/2,grip.y+grip.height/2);await page.mouse.down();await page.mouse.move(grip.x+grip.width/2,grip.y+grip.height/2-22,{steps:3});await page.mouse.up();assert.ok(Number(await divider.getAttribute('aria-valuenow'))<savedPortrait);
  await page.locator('.edu-settings summary').click();const beforeButton=Number(await divider.getAttribute('aria-valuenow'));await page.getByRole('button',{name:'Decrease signer size'}).click();assert.equal(Number(await divider.getAttribute('aria-valuenow')),Math.min(beforeButton+5,Number(await divider.getAttribute('aria-valuemax'))));
  await page.getByRole('button',{name:'Reset layout'}).click();assert.equal(Number(await divider.getAttribute('aria-valuenow')),portraitBefore);await page.locator('.edu-settings summary').click();
  console.log('Mobile vertical drag, keyboard/presets, separate wide/stacked persistence and reset passed');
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
    await page.getByLabel('Choose or replace lesson video',{exact:true}).setInputFiles(fixture);
    await page.getByText(/Sample captions are not automatically synchronized/).waitFor();
    assert.equal(await page.getByTestId('educator-signer-content').getAttribute('aria-hidden'),'true');
    await page.getByLabel('Load timed captions').setInputFiles({name:'not-timed.txt',mimeType:'text/plain',buffer:Buffer.from('Hello!')});
    await page.getByText(/Sample captions are not automatically synchronized/).waitFor();
    await page.getByLabel('Load timed captions').setInputFiles({name:'synthetic-captions.srt',mimeType:'text/plain',buffer:Buffer.from(srt)});
    await page.getByText('Hello!',{exact:true}).waitFor();
    console.log('Replacement media invalidates old timed captions; plain scripts cannot silently match; reattachment works');
    console.log('Local video, unmatched captions, CC/ISL availability, mute, volume, focus, speed, seek, replay and fullscreen passed');
  } else console.log('No local video fixture supplied; video-specific assertions skipped.');
  await page.getByRole('button',{name:'Studio',exact:true}).click();await page.getByRole('heading',{name:'ISL Caption Box Studio'}).waitFor();
  assert.equal(await page.getByTestId('educator-view').count(),0);
  await page.goto(base+'/?export=1&view=educator',{waitUntil:'load'});await page.waitForFunction(()=>window.__ISL_EXPORT_API__?.ready,undefined,{timeout:30000});
  assert.equal(await page.getByTestId('educator-view').count(),0);assert.ok(await page.locator('[data-export-mode="1"]').isVisible());
  assert.deepEqual(faults,[]);console.log('Responsive educator, keyboard controls, framing and unchanged Studio/export entry points passed');
} finally {await browser.close();}

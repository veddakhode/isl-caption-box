/** Actual UI failure/recovery and optional private local avatar profile check. */
import assert from 'node:assert/strict';
import {chromium} from 'playwright';
const base=process.env.ISL_SMOKE_URL||'http://127.0.0.1:8080';
assert.ok(['localhost','127.0.0.1'].includes(new URL(base).hostname));
const browser=await chromium.launch({headless:true,executablePath:process.env.ISL_CHROMIUM_PATH||undefined,args:['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader']});
try{
  const page=await browser.newPage({viewport:{width:1366,height:900}});
  const errors=[];page.on('pageerror',e=>errors.push(e.message));
  // Controlled, deliberately unsupported backing-surface aspect; no invalid
  // source pose or user content. Ensure safe message and recovery on resize.
  await page.addInitScript(()=>{
    window.unsafeCanvasAspect=true;
    for(const [name,size] of [['clientWidth',1],['clientHeight',2000]]){
      const desc=Object.getOwnPropertyDescriptor(Element.prototype,name);
      Object.defineProperty(Element.prototype,name,{...desc,get(){return window.unsafeCanvasAspect&&this.classList.contains('isl-canvas-wrap')?size:desc.get.call(this);}});
    }
  });
  await page.goto(base+'/?view=educator',{waitUntil:'load'});
  await page.getByText('Signing frame unavailable · text only',{exact:true}).waitFor({timeout:30000});
  assert.equal(await page.evaluate(()=>window.__ISL_EXPORT_API__.ready),false);
  assert.match(await page.evaluate(()=>window.__ISL_EXPORT_API__.getState().renderError),/Educator framing unsafe/);
  assert.equal(await page.getByTestId('educator-signer-content').getAttribute('aria-hidden'),'true');
  await page.evaluate(()=>{window.unsafeCanvasAspect=false;});
  await page.setViewportSize({width:1100,height:900});
  await page.waitForFunction(()=>window.__ISL_EXPORT_API__?.ready,undefined,{timeout:30000});
  const recovered=await page.evaluate(()=>window.__ISL_EXPORT_API__.getState().framing);
  assert.ok(recovered.safe&&recovered.profile==='lesson_eye_level'&&recovered.tracked>=18);
  await page.getByRole('button',{name:'Studio',exact:true}).click();
  await page.waitForFunction(()=>window.__ISL_EXPORT_API__?.ready,undefined,{timeout:30000});
  assert.equal(await page.evaluate(()=>window.__ISL_EXPORT_API__.getState().framing?.profile),undefined);
  await page.goto(base+'/?export=1&view=educator',{waitUntil:'load'});
  await page.waitForFunction(()=>window.__ISL_EXPORT_API__?.ready,undefined,{timeout:30000});
  assert.equal(await page.evaluate(()=>window.__ISL_EXPORT_API__.getState().framing?.profile),undefined);
  assert.deepEqual(errors,[]);
  console.log('Actual unsafe lesson camera fails closed and recovers on resize; Studio/export profile stays unchanged.');
  // An explicitly supplied, locally reviewed private avatar can be checked.
  // The asset is never part of the repo/build, and no raw signing data is used.
  const privateVRM=process.env.ISL_PRIVATE_VRM;
  if(privateVRM){
    const vrm=await browser.newPage({viewport:{width:1366,height:900}});
    const faults=[];vrm.on('pageerror',e=>faults.push(e.message));
    await vrm.route('**/local-avatar/avatar.vrm',route=>route.fulfill({path:privateVRM,contentType:'application/octet-stream'}));
    await vrm.goto(base+'/?view=educator&avatar=local',{waitUntil:'load'});
    await vrm.waitForFunction(()=>window.__ISL_EXPORT_API__?.ready&&window.__ISL_EXPORT_API__.getState().avatarMode==='vrm',undefined,{timeout:45000});
    for(const width of [1366,390]){
      await vrm.setViewportSize({width,height:width===390?844:900});
      await vrm.waitForTimeout(250);
      let min=[1,1,1,1],tracked=0,source;
      for(let i=0;i<14;i++){
        const frame=await vrm.evaluate(i=>{const api=window.__ISL_EXPORT_API__;api.setTime((api.getDuration()-.05)*i/13);return api.getState().framing;},i);
        assert.ok(frame?.safe&&frame.tracked>=18&&frame.fov===38&&frame.cameraY===frame.eyeY,JSON.stringify(frame));
        min=min.map((m,j)=>Math.min(m,[frame.left,frame.right,frame.top,frame.bottom][j]));tracked=frame.tracked;source=frame.anchorSource;
      }
      console.log('Private local rig QA',JSON.stringify({width,tracked,anchorSource:source,minMargins:min,samples:14}));
    }
    assert.deepEqual(faults,[]);
  }
}finally{await browser.close();}

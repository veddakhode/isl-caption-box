/** Deterministically delay only the lesson canvas ResizeObserver to cover the
 * off→on and actual resize race. Exact seeks must use the visible geometry. */
import assert from 'node:assert/strict';
import { chromium } from 'playwright';
const base=process.env.ISL_SMOKE_URL||'http://127.0.0.1:8080';
assert.ok(['localhost','127.0.0.1'].includes(new URL(base).hostname));
const browser=await chromium.launch({headless:true,executablePath:process.env.ISL_CHROMIUM_PATH||undefined,args:['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader']});
const wait={timeout:30000};
try{
  const page=await browser.newPage({viewport:{width:1366,height:900}});
  await page.addInitScript(()=>{
    const Native=ResizeObserver;
    let pending=[];
    window.lessonRO={hold:false,held:0,last:null,release(){window.lessonRO.hold=false;const callbacks=pending;pending=[];for(const callback of callbacks)callback();}};
    window.ResizeObserver=class{
      constructor(callback){this.inner=new Native((entries)=>{
        const lesson=entries.find(e=>e.target.classList.contains('isl-canvas-wrap'));
        const invoke=()=>{if(lesson)window.lessonRO.last={w:lesson.target.clientWidth,h:lesson.target.clientHeight};callback(entries,this);};
        if(lesson&&window.lessonRO.hold){window.lessonRO.held++;pending.push(invoke);}else invoke();
      });}
      observe(...args){return this.inner.observe(...args);}
      unobserve(...args){return this.inner.unobserve(...args);}
      disconnect(){return this.inner.disconnect();}
    };
  });
  const faults=[];page.on('pageerror',e=>faults.push(e.message));
  await page.goto(base+'/?view=educator',{waitUntil:'load'});
  await page.waitForFunction(()=>window.__ISL_EXPORT_API__?.ready&&window.lessonRO.last?.w>160&&window.lessonRO.last?.h>160,undefined,wait);
  await page.evaluate(()=>window.__ISL_EXPORT_API__.setTime(1));
  const visibleBefore=await page.evaluate(()=>window.__ISL_EXPORT_API__.getState().framing);
  const isl=page.getByRole('button',{name:'Indian Sign Language preview',exact:true});
  await isl.click();
  await page.waitForFunction(()=>window.lessonRO.last?.w<=2&&window.lessonRO.last?.h<=2,undefined,wait);
  const hidden=await page.evaluate(()=>({metrics:window.__ISL_EXPORT_API__.getState().framing,actual:window.lessonRO.last}));
  await page.evaluate(()=>{window.lessonRO.hold=true;window.lessonRO.held=0;});
  await isl.click();
  await page.waitForFunction(()=>{const c=document.querySelector('.isl-canvas-wrap');return c?.clientWidth>160&&c?.clientHeight>160&&window.lessonRO.held>0;},undefined,wait);
  const exact=async t=>page.evaluate(t=>{
    const api=window.__ISL_EXPORT_API__,c=document.querySelector('.isl-canvas-wrap');
    const before=api.getState().framing;
    api.setTime(t);
    return {before,after:api.getState().framing,w:Math.max(160,c.clientWidth),h:Math.max(160,c.clientHeight)};
  },t);
  const restored=await exact(1);
  console.log('Off/on controlled ResizeObserver delay',JSON.stringify({hidden: hidden.actual,hiddenAspect:hidden.metrics?.aspect,priorAspect:restored.before?.aspect,afterAspect:restored.after?.aspect,visibleAspect:restored.w/restored.h}));
  const assertFit=r=>{
    assert.ok(r.after?.safe&&r.after.tracked>=18,JSON.stringify(r));
    assert.equal(r.after.width,r.w);assert.equal(r.after.height,r.h);
    assert.equal(r.after.aspect,r.w/r.h);
    assert.equal(r.after.eyeY,visibleBefore.eyeY);
    assert.ok(r.after.left>=.08&&r.after.right>=.08&&r.after.top>=.1&&r.after.bottom>=.08);
  };
  assert.equal(hidden.metrics.aspect,visibleBefore.aspect,"hidden surface replaced visible camera fit");
  assert.equal(hidden.metrics.distance,visibleBefore.distance,"hidden surface changed camera distance");
  assertFit(restored);
  await page.evaluate(()=>window.lessonRO.release());
  // A genuine layout/aspect change must refit before even a delayed RO,
  // without confusing it with outward-only behavior at one fixed aspect.
  await page.evaluate(()=>{window.lessonRO.hold=true;window.lessonRO.held=0;});
  await page.setViewportSize({width:390,height:844});
  await page.waitForFunction(previous=>{const c=document.querySelector('.isl-canvas-wrap');return c?.clientWidth>160&&c?.clientHeight>160&&Math.abs(c.clientWidth/c.clientHeight-previous)>.02&&window.lessonRO.held>0&&document.querySelector('[role=separator]')?.getAttribute('aria-orientation')==='horizontal';},restored.after.aspect,wait);
  const resized=await exact(1.5);assertFit(resized);assert.notEqual(resized.after.aspect,restored.after.aspect);
  await page.evaluate(()=>window.lessonRO.release());
  // Wait for the actual backing surface to settle; then keep strict
  // fixed-profile distance/aim assertions in both temporal directions.
  await page.waitForFunction(()=>{const c=document.querySelector('.isl-canvas-wrap'),f=window.__ISL_EXPORT_API__?.getState().framing;return f?.safe&&f.width===Math.max(160,c.clientWidth)&&f.height===Math.max(160,c.clientHeight);},undefined,wait);
  let prior;
  for(const t of [0,.5,1,1.5,0]){
    const f=await exact(t);assertFit(f);
    if(prior){assert.equal(f.after.aspect,prior.aspect);assert.equal(f.after.lookY,prior.lookY);assert.ok(f.after.distance>=prior.distance-1e-8);}
    prior=f.after;
  }
  assert.deepEqual(faults,[]);
  console.log('Lesson exact seeks use current visible geometry despite held ResizeObserver, preserve eye level, and do not shrink within a stable profile.');
}finally{await browser.close();}

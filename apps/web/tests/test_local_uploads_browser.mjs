/** Actual local upload UI; generated test media and optional explicitly reviewed local VRM. */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import {chromium} from 'playwright';
const base=process.env.ISL_SMOKE_URL||'http://127.0.0.1:8080';
const fixture=process.env.ISL_TEST_VIDEO;
assert.ok(['localhost','127.0.0.1'].includes(new URL(base).hostname));
if(!fixture)throw Error('Provide generated local ISL_TEST_VIDEO fixture.');
const browser=await chromium.launch({headless:true,executablePath:process.env.ISL_CHROMIUM_PATH||undefined,args:['--use-gl=angle','--use-angle=swiftshader','--enable-unsafe-swiftshader']});
const wait={timeout:45000};
function glb(obj,bin=null){
  const raw=Buffer.from(JSON.stringify(obj)),json=Buffer.concat([raw,Buffer.alloc((4-raw.length%4)%4,32)]);
  const data=bin&&Buffer.concat([bin,Buffer.alloc((4-bin.length%4)%4)]);
  const h=Buffer.alloc(20);h.writeUInt32LE(0x46546c67);h.writeUInt32LE(2,4);h.writeUInt32LE(20+json.length+(data?8+data.length:0),8);h.writeUInt32LE(json.length,12);h.writeUInt32LE(0x4e4f534a,16);
  if(!data)return Buffer.concat([h,json]);
  const b=Buffer.alloc(8);b.writeUInt32LE(data.length);b.writeUInt32LE(0x004e4942,4);return Buffer.concat([h,json,b,data]);
}
const root={asset:{version:'2.0'},extensions:{VRMC_vrm:{specVersion:'1.0'}}};
try{
  const page=await browser.newPage({viewport:{width:1366,height:900}});
  const errors=[],external=[];
  page.on('pageerror',e=>errors.push(e.message));
  page.on('request',r=>{const u=new URL(r.url());if(['http:','https:'].includes(u.protocol)&&u.origin!==new URL(base).origin)external.push(r.url());});
  // Track preview object URL ownership, not contents. Oversize checks use a
  // synthetic File size getter rather than allocating a 1 GiB fixture.
  await page.addInitScript(()=>{
    window.localObjectUrls=[];
    const create=URL.createObjectURL.bind(URL),revoke=URL.revokeObjectURL.bind(URL);
    URL.createObjectURL=blob=>{const url=create(blob);window.localObjectUrls.push({url,type:blob.type,name:blob.name??'',revoked:0});return url;};
    URL.revokeObjectURL=url=>{const item=window.localObjectUrls.find(x=>x.url===url);if(item)item.revoked++;revoke(url);};
    const size=Object.getOwnPropertyDescriptor(Blob.prototype,'size').get;
    Object.defineProperty(File.prototype,'size',{get(){return this.name==='oversized.mp4'?1024*1024*1024+1:this.name==='oversized.vrm'?100*1024*1024+1:size.call(this);}});
  });
  await page.goto(base+'/?view=educator',{waitUntil:'load'});
  await page.getByLabel('Upload lesson video',{exact:true}).setInputFiles(fixture);
  await page.waitForFunction(()=>document.querySelector('video')?.duration>3,undefined,wait);
  const old=await page.locator('video').getAttribute('src');
  const srt='1\n00:00:00,000 --> 00:00:02,000\nHello!\n';
  await page.getByLabel('Load timed captions').setInputFiles({name:'synthetic.srt',mimeType:'text/plain',buffer:Buffer.from(srt)});
  await page.getByText('Hello!',{exact:true}).waitFor(wait);
  const replace=page.getByLabel('Choose or replace lesson video',{exact:true});
  await replace.setInputFiles({name:'fake.mp4',mimeType:'video/mp4',buffer:Buffer.from('<html>not a video</html>')});
  await page.getByText(/Video rejected: Unrecognized local video container/).waitFor(wait);
  assert.equal(await page.locator('video').getAttribute('src'),old);
  assert.ok(await page.getByText('Hello!',{exact:true}).isVisible());
  await replace.setInputFiles({name:'oversized.mp4',mimeType:'video/mp4',buffer:Buffer.alloc(20)});
  await page.getByText(/Video rejected: Choose a non-empty local video no larger than 1 GiB/).waitFor(wait);
  assert.equal(await page.locator('video').getAttribute('src'),old);
  // Container signature passes, actual browser decoder rejects.
  const bad=Buffer.alloc(20);bad.writeUInt32BE(20);bad.write('ftyp',4);bad.write('isom',8);
  await replace.setInputFiles({name:'broken.mp4',mimeType:'video/mp4',buffer:bad});
  await page.getByText(/Video rejected: This browser could not read the video format or codec/).waitFor(wait);
  assert.equal(await page.locator('video').getAttribute('src'),old);
  assert.ok(await page.evaluate(()=>window.localObjectUrls.some(x=>x.name==='broken.mp4'&&x.revoked===1)));
  assert.equal(await page.evaluate(old=>window.localObjectUrls.find(x=>x.url===old)?.revoked,old),0);
  assert.ok(await page.evaluate(()=>!window.localObjectUrls.some(x=>['fake.mp4','oversized.mp4'].includes(x.name))));
  if(process.env.ISL_TEST_AUDIO_ONLY){
    await replace.setInputFiles({name:'audio-only.webm',mimeType:'video/webm',buffer:fs.readFileSync(process.env.ISL_TEST_AUDIO_ONLY)});
    await page.getByText(/Video rejected: (The file has no finite playable video track|This browser could not read the video format or codec)/).waitFor(wait);
    assert.ok(await page.evaluate(()=>window.localObjectUrls.some(x=>x.name==='audio-only.webm'&&x.revoked===1)));
    assert.equal(await page.locator('video').getAttribute('src'),old);
  }
  // Deliberately pause the detached metadata probe for a valid candidate,
  // then replace it with another valid file. The old candidate must cancel.
  await page.evaluate(()=>{
    const descriptor=Object.getOwnPropertyDescriptor(HTMLMediaElement.prototype,'src');
    Object.defineProperty(HTMLMediaElement.prototype,'src',{...descriptor,set(value){
      if(this instanceof HTMLVideoElement&&!this.isConnected&&window.localObjectUrls.some(x=>x.url===value&&x.name==='delayed.webm')){window.delayedProbe=true;return;}
      descriptor.set.call(this,value);
    }});
  });
  await replace.setInputFiles({name:'delayed.webm',mimeType:'video/webm',buffer:fs.readFileSync(fixture)});
  await page.waitForFunction(()=>window.delayedProbe,undefined,wait);
  assert.equal(await page.locator('video').getAttribute('src'),old);
  await replace.setInputFiles(fixture);
  await page.waitForFunction(old=>document.querySelector('video')?.getAttribute('src')!==old&&document.querySelector('video')?.duration>3,old,wait);
  assert.ok(await page.evaluate(()=>window.localObjectUrls.some(x=>x.name==='delayed.webm'&&x.revoked===1)));
  const next=await page.locator('video').getAttribute('src');
  assert.ok(await page.evaluate(old=>window.localObjectUrls.find(x=>x.url===old)?.revoked===1,old));
  await page.getByText(/Sample captions are not automatically synchronized/).waitFor(wait);
  await page.getByRole('button',{name:'Studio',exact:true}).click();
  await page.getByRole('tab',{name:'Avatar',exact:true}).click();
  await page.getByRole('button',{name:'Remove Video',exact:true}).click();
  await page.waitForFunction(next=>window.localObjectUrls.find(x=>x.url===next)?.revoked===1,next,wait);
  assert.equal(await page.locator('video').count(),0);
  console.log('Valid media, wrong/malformed/oversize/audio-only rejection preserving prior caption pair, cancelled decoder probe, replacement and URL release passed.');

  const input=page.locator('input[accept=".vrm"]');
  await input.setInputFiles({name:'oversized.vrm',mimeType:'application/octet-stream',buffer:Buffer.alloc(20)});
  await page.getByText(/Avatar rejected: VRM must be a non-empty GLB no larger than 100 MiB/).waitFor(wait);
  const malformed=glb({...root,buffers:[{byteLength:999}]},Buffer.alloc(4));
  await input.setInputFiles({name:'malformed.vrm',mimeType:'application/octet-stream',buffer:malformed});
  await page.waitForFunction(()=>Boolean(window.__ISL_EXPORT_API__?.getState().avatarError),undefined,wait);
  let status=await page.evaluate(()=>window.__ISL_EXPORT_API__.getState());
  assert.equal(status.avatarMode,'builtin');assert.equal(status.ready,false);assert.match(status.avatarError,/buffer length/);
  assert.ok(await page.getByText(/reverted to built-in signer/).isVisible());
  await input.setInputFiles({name:'external.vrm',mimeType:'application/octet-stream',buffer:glb({...root,buffers:[{byteLength:4,uri:'https://example.invalid/avatar.bin'}]})});
  await page.waitForFunction(()=>window.__ISL_EXPORT_API__?.getState().avatarError?.includes('external URLs'),undefined,wait);
  assert.ok(await page.evaluate(()=>!window.localObjectUrls.some(x=>['malformed.vrm','external.vrm','oversized.vrm'].includes(x.name))));
  await page.getByRole('button',{name:'Revert to Built-in Preview'}).click();
  await page.waitForFunction(()=>window.__ISL_EXPORT_API__?.ready,undefined,wait);
  if(process.env.ISL_PRIVATE_VRM){
    await input.setInputFiles(process.env.ISL_PRIVATE_VRM);
    await page.waitForFunction(()=>window.__ISL_EXPORT_API__?.ready&&window.__ISL_EXPORT_API__.getState().avatarMode==='vrm',undefined,wait);
    const created=await page.evaluate(()=>window.localObjectUrls.filter(x=>x.name.toLowerCase().endsWith('.vrm')));
    assert.ok(created.length>=1&&created.every(x=>x.revoked===1));
    await page.getByRole('button',{name:'Revert to Built-in Preview'}).click();
    await page.waitForFunction(()=>window.__ISL_EXPORT_API__?.ready&&window.__ISL_EXPORT_API__.getState().avatarMode==='builtin',undefined,wait);
    console.log('Explicit, privately supplied valid local VRM upload and return to built-in passed.');
  }
  // Delayed local mount request cannot replace a subsequently selected built-in.
  let release,seen;const gate=new Promise(r=>release=r),requested=new Promise(r=>seen=r);
  await page.route('**/local-avatar/avatar.vrm',async route=>{seen();await gate;try{await route.fulfill({status:404,body:'missing'});}catch{}});
  await page.getByRole('button',{name:'Use locally mounted, rights-reviewed VRM'}).click();
  await Promise.race([requested,new Promise((_,reject)=>setTimeout(()=>reject(Error('local mount request not observed')),15000))]);
  await page.getByRole('button',{name:'Revert to Built-in Preview'}).click();
  await page.waitForFunction(()=>window.__ISL_EXPORT_API__?.ready,undefined,wait);
  release();await page.waitForTimeout(200);
  status=await page.evaluate(()=>window.__ISL_EXPORT_API__.getState());
  assert.equal(status.avatarMode,'builtin');assert.equal(status.avatarError,null);
  assert.deepEqual(external,[]);assert.deepEqual(errors,[]);
  console.log('Malformed/oversized/external avatar preflight and fallback, stale mount cancellation and no external requests passed.');
}finally{await browser.close();}

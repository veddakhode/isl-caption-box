import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import vm from 'node:vm';
import {fileURLToPath} from 'node:url';
import {spawn,execFileSync} from 'node:child_process';
const source=path.dirname(fileURLToPath(import.meta.url));
const temp=fs.mkdtempSync(path.join(os.tmpdir(),'isl-b1-transport-'));
const origin='chrome-extension://'+'a'.repeat(32);
const manifest=process.env.ISL_B1_LOCAL_MANIFEST;
const python=process.env.ISL_B1_PYTHON||'python';
let server;
try{
  const output=path.join(temp,'extension');
  execFileSync(process.execPath,[path.join(source,'build-private.mjs'),output]);
  const module=vm.runInNewContext(fs.readFileSync(path.join(output,'transport.js'),'utf8')+'\nBridgeTransport;',{
    crypto,fetch,AbortController,TextDecoder,setTimeout,clearTimeout,
  });
  server=spawn(python,[path.join(source,'fixture_api.py'),'--origin',origin,...(manifest?['--manifest',manifest]:[])],{
    env:{...process.env,PYTHONPATH:path.resolve(source,'../../../packages/pipeline')},stdio:['ignore','ignore','pipe'],
  });
  let serverFailed=false;server.on('exit',()=>{serverFailed=true;});
  for(let i=0;i<80;i++){
    assert.ok(!serverFailed,'fixture API exited');
    try{const response=await fetch('http://127.0.0.1:8000/api/health',{headers:{Origin:origin}});if(response.ok)break;}catch{}
    if(i===79)throw Error('fixture API unavailable');
    await new Promise(r=>setTimeout(r,150));
  }
  assert.equal((await fetch('http://127.0.0.1:8000/api/health')).status,403);
  const requests=[];
  let secret;
  // Strict receiver check catches browser-style native-method invocation
  // regression even though Node fetch itself accepts foreign receivers.
  const clientFetch=async function(url,options){
    assert.equal(this,undefined,'injected fetch must be called bare, not as a FixtureTransport method');
    const body=JSON.parse(options.body);
    assert.ok(url.startsWith('http://127.0.0.1:8000/api/'));
    assert.equal(options.credentials,'omit');assert.equal(options.redirect,'error');
    requests.push(url.split('/').at(-1));
    const response=await fetch(url,{...options,headers:{...options.headers,Origin:origin}});
    if(url.endsWith('/stream-session'))secret=(await response.clone().json()).session_id;
    if(body.session_id)assert.equal(body.session_id,secret);
    return response;
  };
  const transport=new module.FixtureTransport(clientFetch);
  const result=await transport.next('second',1);
  assert.ok(result,'authoritative SECOND fixture transport returned result');
  assert.equal(result.kind,'captured_preview');assert.ok(result.plan.frames.length>0);
  assert.ok(!JSON.stringify(result).includes(secret));assert.ok(!JSON.stringify(result).includes('session_id'));
  assert.ok(module.validateViewerResult(result,1));
  const unknown=await transport.next('unknown',2);
  assert.equal(unknown?.kind,'text_only');assert.equal(unknown.plan,null);
  const repeat=await transport.next('second',3);assert.equal(repeat?.kind,'captured_preview');
  assert.equal(repeat.index,3);assert.equal(await transport.next('second',3),null);
  assert.equal(await transport.next('injected text',4),null);
  assert.equal(await transport.next('second',5),null);
  assert.deepEqual(requests,['stream-session','stream-chunk','stream-plan','stream-chunk','stream-plan','stream-chunk','stream-plan']);
  transport.close();assert.equal(await transport.next('second',4),null);
  // Session secret is captured by the test transport wrapper only to assert ownership; never log it.
  const wrong=await fetch('http://127.0.0.1:8000/api/stream-plan',{method:'POST',headers:{Origin:'chrome-extension://'+'b'.repeat(32),'Content-Type':'application/json'},
    body:JSON.stringify({session_id:secret,stream_generation:0,cue_index:1,fps:15})});
  assert.equal(wrong.status,403);
  const other=await fetch('http://127.0.0.1:8000/api/stream-session',{method:'POST',headers:{Origin:origin,'Content-Type':'application/json'},body:'{}'});
  const otherToken=(await other.json()).session_id;
  const lookup=body=>fetch('http://127.0.0.1:8000/api/stream-plan',{method:'POST',headers:{Origin:origin,'Content-Type':'application/json'},body:JSON.stringify(body)});
  assert.equal((await lookup({session_id:otherToken,stream_generation:0,cue_index:1,fps:15})).status,404);
  assert.equal((await lookup({session_id:secret,stream_generation:0,cue_index:1,fps:15,gloss:'SECOND'})).status,422);
  // Alter a genuine response after network read, ensure mismatch is rejected not rendered.
  const forgedFetch=async(url,options)=>{
    const response=await fetch(url,{...options,headers:{...options.headers,Origin:origin}});
    if(!url.endsWith('/stream-plan'))return response;
    const data=await response.json();data.source_text='not the authoritative source';
    return Response.json(data);
  };
  const forged=new module.FixtureTransport(forgedFetch);assert.equal(await forged.next('second',1),null);
  assert.equal(await forged.next('second',1),null,'uncertain state is closed');
  const altered=kind=>async(url,options)=>{
    const response=await fetch(url,{...options,headers:{...options.headers,Origin:origin}});
    if(!url.endsWith('/stream-plan'))return response;
    if(kind==='oversized')return new Response('x'.repeat(2*1024*1024+1));
    const data=await response.json();
    if(kind==='provenance')data.plan.cues[0].gloss_tokens[0].pose_source='procedural_baseline';
    if(kind==='unexpected')data.plan.extra_session_id=JSON.parse(options.body).session_id;
    return Response.json(data);
  };
  for(const kind of ['oversized','provenance']){
    const invalid=new module.FixtureTransport(altered(kind));assert.equal(await invalid.next('second',1),null);
  }
  const projected=new module.FixtureTransport(altered('unexpected'));
  const clean=await projected.next('second',1);assert.ok(clean);assert.equal(clean.plan.extra_session_id,undefined);projected.close();
  for(const [key,value] of [['source_language','fra_Latn'],['source_language_label','Not English']]){
    const wrongMetadata=new module.FixtureTransport(async(url,options)=>{
      const response=await fetch(url,{...options,headers:{...options.headers,Origin:origin}});
      if(!url.endsWith('/stream-chunk'))return response;
      const data=await response.json();data.emitted[0][key]=value;
      return Response.json(data);
    });
    assert.equal(await wrongMetadata.next('second',1),null,'exact English emission metadata required');
    assert.equal(await wrongMetadata.next('second',1),null,'bad emission closes transport');
    const wrongPlan=structuredClone(result);wrongPlan.plan[key]=value;
    assert.equal(module.validateViewerResult(wrongPlan,1),false,'viewer independently checks English metadata');
  }
  // Reset revokes pending async response and prevents automatic retry.
  let release;
  const delayed=new module.FixtureTransport(async(url,options)=>{
    if(url.endsWith('/stream-plan'))await new Promise(r=>{release=r;});
    return fetch(url,{...options,headers:{...options.headers,Origin:origin}});
  });
  const pending=delayed.next('second',1);
  for(let i=0;!release&&i<100;i++)await new Promise(r=>setTimeout(r,20));
  assert.ok(release);delayed.close();release();assert.equal(await pending,null);
  console.log(manifest?'B1 actual authorized local SECOND capture HTTP proof passed (not installed browser).':'B1 synthetic neutral fixture HTTP proof passed (not installed browser, not sign data).');
}finally{
  if(server){server.kill();await new Promise(r=>{server.once('exit',r);setTimeout(r,1000);});}
  fs.rmSync(temp,{recursive:true,force:true});
}

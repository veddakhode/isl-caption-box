/** Dependency-light protocol and adversarial runtime-port simulation. */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import vm from 'node:vm';
import { randomUUID } from 'node:crypto';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const base=new URL('./',import.meta.url);
const read=name=>fs.readFileSync(new URL(name,base),'utf8');
const id='a'.repeat(32),origin='chrome-extension://'+id;
const event=()=>({callbacks:[],addListener(fn){this.callbacks.push(fn);},fire(...args){for(const fn of this.callbacks)fn(...args);}});
function system(){
  const chrome={runtime:{id,onConnect:event()},tabs:{onRemoved:event()}};
  const context=vm.createContext({chrome,URL,crypto:{randomUUID},console});
  context.importScripts=name=>vm.runInContext(read(name),context);
  vm.runInContext(read('proof-worker.js'),context);
  const P=context.ISL_PROOF_PROTOCOL;
  function connect(name,sender){
    const port={name,sender,onMessage:event(),onDisconnect:event(),messages:[],closed:false,
      postMessage(msg){if(this.closed)throw Error('closed');this.messages.push(structuredClone(msg));},
      disconnect(){if(!this.closed){this.closed=true;this.onDisconnect.fire();}},
      inbound(message){if(!this.closed)this.onMessage.fire(message);}};
    chrome.runtime.onConnect.fire(port);return port;
  }
  return {P,connect,chrome};
}
const topSender=(tabId=1,documentId='topDoc')=>({id,tab:{id:tabId},frameId:0,documentId,origin:'https://www.youtube.com',url:'https://www.youtube.com/watch?v=isl-bridge-proof'});
const viewerSender=(instance,tabId=1,frameId=2,documentId='viewerDoc')=>({id,tab:{id:tabId},frameId,documentId,origin,url:origin+'/viewer.html?instance='+instance});
const {P,connect,chrome}=system();
for(const sender of [
  {...topSender(),url:'https://evil.invalid/watch?v=isl-bridge-proof'},
  {...topSender(),origin:'null'}, {...topSender(),frameId:1},
  {...topSender(),documentId:undefined}, {...topSender(),id:'b'.repeat(32)},
  {...topSender(),url:'https://www.youtube.com/watch?v=isl-bridge-proof&extra=1'},
]) assert.equal(connect(P.TOP_PORT,sender).closed,true);
const top=connect(P.TOP_PORT,topSender());
const {epoch,instance}=top.messages.at(-1);
assert.equal(top.messages.at(-1).type,'WELCOME');
const scope={epoch,instance};
for(const sender of [
  {...viewerSender(instance),frameId:0},
  {...viewerSender(instance),documentId:null},
  {...viewerSender(instance),origin:'https://www.youtube.com'},
  {...viewerSender(instance),url:origin+'/viewer.html?instance='+instance+'&x=1'},
  viewerSender(instance,2),
  viewerSender(randomUUID()),
]) assert.equal(connect(P.VIEWER_PORT,sender).closed,true);

// The hostile page copied the iframe URL and registered a provisional viewer
// BEFORE the actual iframe. Correlation alone is not an authorization.
const copied=connect(P.VIEWER_PORT,viewerSender(instance,1,5,'copiedDoc'));
const viewer=connect(P.VIEWER_PORT,viewerSender(instance,1,2,'viewerDoc'));
const copiedCandidate=copied.messages.at(-1).candidateId;
const candidate=viewer.messages.at(-1).candidateId;
assert.equal(viewer.messages.at(-1).type,'CANDIDATE');
assert.equal(connect(P.VIEWER_PORT,viewerSender(instance,1,2,'anotherDoc')).closed,true);
const data={type:'ISL_PROOF_READY',...scope,candidateId:candidate};
const actualFrame={},sibling={},parent={};
assert.equal(P.ready({data,origin,source:actualFrame,isTrusted:true},actualFrame,origin,scope),true);
assert.equal(P.ready({data,origin,source:actualFrame,isTrusted:false},actualFrame,origin,scope),false);
assert.equal(P.ready({data,origin,source:actualFrame},actualFrame,origin,scope),false);
assert.equal(P.ready({data,origin,source:sibling,isTrusted:true},actualFrame,origin,scope),false);
assert.equal(P.ready({data,origin,source:parent,isTrusted:true},actualFrame,origin,scope),false);
assert.equal(P.ready({data,origin:'https://www.youtube.com',source:actualFrame,isTrusted:true},actualFrame,origin,scope),false);
assert.equal(P.ready({data:{...data,payload:'caption'},origin,source:actualFrame,isTrusted:true},actualFrame,origin,scope),false);
assert.equal(P.ready({data:{...data,epoch:randomUUID()},origin,source:actualFrame,isTrusted:true},actualFrame,origin,scope),false);

copied.inbound({type:'SELECT',...scope,candidateId:copiedCandidate});
assert.equal(copied.messages.at(-1).type,'DENIED');
top.inbound({type:'PING',...scope,candidateId:copiedCandidate,sequence:1});
assert.equal(top.messages.at(-1).type,'DENIED');
top.inbound({type:'SELECT',...scope,candidateId:candidate});
assert.equal(top.messages.at(-1).type,'BOUND');
assert.equal(viewer.messages.at(-1).type,'BOUND');
assert.equal(copied.closed,true);
assert.equal(copied.messages.some(m=>m.type==='BOUND'||m.type==='PROOF_PING'),false);

top.inbound({type:'PING',...scope,candidateId:candidate,sequence:1,payload:'x'.repeat(200000)});
assert.equal(top.messages.at(-1).type,'DENIED');
assert.equal(viewer.messages.some(m=>m.type==='PROOF_PING'),false);
top.inbound({type:'PING',...scope,candidateId:candidate,sequence:1});
assert.deepEqual(viewer.messages.at(-1),{type:'PROOF_PING',...scope,candidateId:candidate,sequence:1});
top.inbound({type:'PING',...scope,candidateId:candidate,sequence:2});
assert.equal(top.messages.at(-1).type,'DENIED');
viewer.inbound({type:'PROOF_ACK',...scope,candidateId:copiedCandidate,sequence:1});
assert.equal(viewer.messages.at(-1).type,'DENIED');
viewer.inbound({type:'PROOF_ACK',...scope,candidateId:candidate,sequence:1});
assert.equal(top.messages.at(-1).type,'ACK');
assert.equal(top.messages.at(-1).sequence,1);
viewer.inbound({type:'PROOF_ACK',...scope,candidateId:candidate,sequence:1});
assert.equal(viewer.messages.at(-1).type,'DENIED');
assert.equal(connect(P.VIEWER_PORT,viewerSender(instance,1,9,'newDoc')).closed,true);

// Unrelated tab cannot receive the first tab's instance. The second tab has
// its own generation and the selected first viewer remains independent.
const top2=connect(P.TOP_PORT,topSender(2,'top2Doc'));
assert.notEqual(top2.messages.at(-1).instance,instance);
assert.equal(connect(P.VIEWER_PORT,viewerSender(instance,2)).closed,true);
top.inbound({type:'RESET',...scope});
assert.equal(top.closed,true);assert.equal(viewer.closed,true);
assert.equal(top2.closed,false);
assert.equal(connect(P.VIEWER_PORT,viewerSender(instance)).closed,true);
const fresh=connect(P.TOP_PORT,topSender(1,'newTopDoc'));
assert.notEqual(fresh.messages.at(-1).epoch,epoch);
assert.equal(connect(P.VIEWER_PORT,viewerSender(instance)).closed,true);
chrome.tabs.onRemoved.fire(1);
assert.equal(fresh.closed,true);assert.equal(top2.closed,false);
const restarted=system();
assert.equal(restarted.connect(restarted.P.VIEWER_PORT,viewerSender(instance)).closed,true);
const afterRestart=restarted.connect(restarted.P.TOP_PORT,topSender());
assert.notEqual(afterRestart.messages.at(-1).epoch,epoch);

const tmp=fs.mkdtempSync(path.join(os.tmpdir(),'isl-proof-build-'));
try{
  const build=fileURLToPath(new URL('build-proof.mjs',base));
  for(const name of ['a','b'])execFileSync(process.execPath,[build,path.join(tmp,name)]);
  const manifest=JSON.parse(fs.readFileSync(path.join(tmp,'a','manifest.json'),'utf8'));
  assert.deepEqual(manifest.permissions,[]);assert.deepEqual(manifest.host_permissions,[]);
  assert.equal(manifest.externally_connectable,undefined);assert.equal(manifest.optional_host_permissions,undefined);
  assert.deepEqual(manifest.web_accessible_resources[0].resources,['viewer.html']);
  assert.deepEqual(manifest.web_accessible_resources[0].matches,['https://www.youtube.com/*','https://m.youtube.com/*']);
  for(const file of fs.readdirSync(path.join(tmp,'a')))assert.deepEqual(fs.readFileSync(path.join(tmp,'a',file)),fs.readFileSync(path.join(tmp,'b',file)));
  assert.throws(()=>execFileSync(process.execPath,[build,path.join(tmp,'a')],{stdio:'pipe'}));
  assert.equal(JSON.parse(fs.readFileSync(new URL('../manifest.json',base),'utf8')).web_accessible_resources,undefined);
}finally{fs.rmSync(tmp,{recursive:true,force:true});}
console.log('B0 VM proof passed: strict sender origin/tab/frame/document, wrong/copied receiver, exact frame source, bounded payload, sequence/replay, reset/tab isolation, worker restart, reproducible zero-permission proof build. Not an installed-browser test.');

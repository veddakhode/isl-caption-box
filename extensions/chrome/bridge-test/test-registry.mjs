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
  const pending=[];
  class StubTransport {
    constructor(){this.closed=false;}
    close(){this.closed=true;}
    next(sample,sequence){return new Promise(resolve=>pending.push({sample,sequence,resolve,transport:this}));}
  }
  const context=vm.createContext({chrome,URL,crypto:{randomUUID},console,setTimeout,clearTimeout,fetch,
    BridgeTransport:{FixtureTransport:StubTransport}});
  context.importScripts=(...names)=>{for(const name of names)if(name==='proof-protocol.js')vm.runInContext(read('../proof/'+name),context);};
  vm.runInContext(read('worker.js'),context);
  const P=context.ISL_PROOF_PROTOCOL;
  function connect(name,sender){
    const port={name,sender,onMessage:event(),onDisconnect:event(),messages:[],closed:false,
      postMessage(msg){if(this.closed)throw Error('closed');this.messages.push(structuredClone(msg));},
      disconnect(){if(!this.closed){this.closed=true;this.onDisconnect.fire();}},
      inbound(message){if(!this.closed)this.onMessage.fire(message);}};
    chrome.runtime.onConnect.fire(port);return port;
  }
  return {P,connect,chrome,pending};
}
const topSender=(tabId=1,documentId='topDoc')=>({id,tab:{id:tabId},frameId:0,documentId,origin:'https://www.youtube.com',url:'https://www.youtube.com/watch?v=isl-bridge-proof'});
const viewerSender=(instance,tabId=1,frameId=2,documentId='viewerDoc')=>({id,tab:{id:tabId},frameId,documentId,origin,url:origin+'/viewer.html?instance='+instance});
const {P,connect,chrome,pending}=system();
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
top.inbound({type:'FIXTURE',...scope,candidateId:copiedCandidate,sequence:1,sample:'second'});
assert.equal(top.messages.at(-1).type,'DENIED');
top.inbound({type:'SELECT',...scope,candidateId:candidate});
assert.equal(top.messages.at(-1).type,'BOUND');
assert.equal(viewer.messages.at(-1).type,'BOUND');
assert.equal(copied.closed,true);
assert.equal(copied.messages.some(m=>m.type==='BOUND'||m.type==='FIXTURE_RESULT'),false);

top.inbound({type:'FIXTURE',...scope,candidateId:candidate,sequence:1,sample:'second',payload:'x'.repeat(200000)});
assert.equal(top.messages.at(-1).type,'DENIED');
top.inbound({type:'FIXTURE',...scope,candidateId:candidate,sequence:1,sample:'arbitrary caption'});
assert.equal(top.messages.at(-1).type,'DENIED');
assert.equal(pending.length,0);
top.inbound({type:'FIXTURE',...scope,candidateId:candidate,sequence:1,sample:'second'});
assert.equal(pending.length,1);
viewer.inbound({type:'PROOF_ACK',...scope,candidateId:candidate,sequence:1});
assert.equal(viewer.messages.at(-1).type,'DENIED','early acknowledgment cannot advance queue');
top.inbound({type:'FIXTURE',...scope,candidateId:candidate,sequence:2,sample:'unknown'});
assert.equal(top.messages.at(-1).type,'DENIED');
const result={source:'Second.',english:'Second.',index:1,kind:'text_only',plan:null};
pending[0].resolve(result);await Promise.resolve();
assert.deepEqual(viewer.messages.at(-1),{type:'FIXTURE_RESULT',...scope,candidateId:candidate,sequence:1,result});
assert.ok(!top.messages.some(m=>m.type==='FIXTURE_RESULT'));
assert.ok(!copied.messages.some(m=>m.type==='FIXTURE_RESULT'));
viewer.inbound({type:'PROOF_ACK',...scope,candidateId:copiedCandidate,sequence:1});
assert.equal(viewer.messages.at(-1).type,'DENIED');
viewer.inbound({type:'PROOF_ACK',...scope,candidateId:candidate,sequence:1});
assert.equal(top.messages.at(-1).type,'ACK');
assert.equal(top.messages.at(-1).sequence,1);
viewer.inbound({type:'PROOF_ACK',...scope,candidateId:candidate,sequence:1});
assert.equal(viewer.messages.at(-1).type,'DENIED');
assert.equal(connect(P.VIEWER_PORT,viewerSender(instance,1,9,'newDoc')).closed,true);
top.inbound({type:'FIXTURE',...scope,candidateId:candidate,sequence:2,sample:'unknown'});
assert.equal(pending.length,2);
// Unrelated tab cannot receive the first tab's instance. The second tab has
// its own generation and the selected first viewer remains independent.
const top2=connect(P.TOP_PORT,topSender(2,'top2Doc'));
assert.notEqual(top2.messages.at(-1).instance,instance);
assert.equal(connect(P.VIEWER_PORT,viewerSender(instance,2)).closed,true);
top.inbound({type:'RESET',...scope});
assert.equal(top.closed,true);assert.equal(viewer.closed,true);
assert.equal(pending[1].transport.closed,true);
const count=viewer.messages.length;
pending[1].resolve({source:'Qzxwv.',english:'Qzxwv.',index:2,kind:'text_only',plan:null});await Promise.resolve();
assert.equal(viewer.messages.length,count,'late result after reset cannot be delivered');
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
chrome.tabs.onRemoved.fire(2);restarted.chrome.tabs.onRemoved.fire(1);

// Exercise the actual isolated top controller against deterministic DOM/port
// fakes as well as the full installed-browser regression (separate gate).
function topController(){
  const nodes=new Map(),listeners=new Map(),sent=[];
  const location={href:'https://www.youtube.com/watch?v=isl-bridge-proof'};
  let activeTimer=null;
  function element(){
    return {dataset:{},disabled:false,isConnected:true,contentWindow:{},children:[],listeners:new Map(),
      set id(value){this._id=value;nodes.set(value,this);},get id(){return this._id;},
      append(...children){this.children.push(...children);},
      remove(){this.isConnected=false;nodes.delete(this._id);},
      setAttribute(){},addEventListener(name,callback){this.listeners.set(name,callback);},
      click(){this.listeners.get('click')?.({isTrusted:true});}};
  }
  const port={onMessage:event(),onDisconnect:event(),postMessage(message){sent.push(structuredClone(message));},
    disconnect(){this.onDisconnect.fire();}};
  const win={addEventListener(name,callback){listeners.set(name,callback);}};win.top=win;
  const document={querySelector(){return {};},createElement:element,body:element()};
  const cx=vm.createContext({window:win,document,location,ISL_PROOF_PROTOCOL:P,
    chrome:{runtime:{getURL:name=>origin+'/'+name,connect:()=>port}},
    setInterval(callback){activeTimer=callback;return 1;},clearInterval(){activeTimer=null;}});
  vm.runInContext(read('top.js'),cx);
  nodes.get('isl-proof-start').click();
  const scope={epoch:randomUUID(),instance:randomUUID()},candidateId=randomUUID();
  port.onMessage.fire({type:'WELCOME',...scope});
  function ready(){
    listeners.get('message')({data:{type:'ISL_PROOF_READY',...scope,candidateId},origin,
      source:nodes.get('isl-proof-viewer')?.contentWindow,isTrusted:true});
  }
  function bound(){ready();port.onMessage.fire({type:'BOUND',...scope,candidateId});}
  function navigate(){location.href='https://www.youtube.com/watch?v=not-proof';}
  return {nodes,sent,port,scope,candidateId,ready,bound,navigate,tick:()=>activeTimer?.()};
}
{
  const t=topController();t.navigate();t.ready();
  assert.ok(!t.nodes.has('isl-proof-viewer'));
  assert.ok(!t.sent.some(m=>m.type==='SELECT'),'silent navigation before READY prevents selection');
}
{
  const t=topController();t.bound();t.navigate();t.nodes.get('isl-proof-ping').click();
  assert.ok(!t.nodes.has('isl-proof-viewer'));
  assert.ok(!t.sent.some(m=>m.type==='FIXTURE'),'silent navigation before sample prevents API input');
}
{
  const t=topController();t.bound();t.nodes.get('isl-proof-ping').click();t.navigate();
  t.port.onMessage.fire({type:'ACK',...t.scope,candidateId:t.candidateId,sequence:1});
  assert.ok(!t.nodes.has('isl-proof-viewer'));
  assert.equal(t.nodes.get('isl-proof-top-status').dataset.sequence,undefined,'stale ACK discarded');
}
{
  const t=topController();t.bound();t.nodes.get('isl-proof-ping').click();t.navigate();t.tick();
  assert.ok(!t.nodes.has('isl-proof-viewer'),'watchdog clears viewer without subsequent page event or click');
  assert.ok(t.sent.some(m=>m.type==='RESET'));
}

const tmp=fs.mkdtempSync(path.join(os.tmpdir(),'isl-proof-build-'));
try{
  const build=fileURLToPath(new URL('build-private.mjs',base));
  for(const name of ['a','b'])execFileSync(process.execPath,[build,path.join(tmp,name)]);
  const manifest=JSON.parse(fs.readFileSync(path.join(tmp,'a','manifest.json'),'utf8'));
  assert.deepEqual(manifest.permissions,[]);assert.deepEqual(manifest.host_permissions,['http://127.0.0.1:8000/*']);
  assert.equal(manifest.externally_connectable,undefined);assert.equal(manifest.optional_host_permissions,undefined);
  assert.deepEqual(manifest.web_accessible_resources[0].resources,['viewer.html']);
  assert.deepEqual(manifest.web_accessible_resources[0].matches,['https://www.youtube.com/*','https://m.youtube.com/*']);
  for(const file of fs.readdirSync(path.join(tmp,'a')))assert.deepEqual(fs.readFileSync(path.join(tmp,'a',file)),fs.readFileSync(path.join(tmp,'b',file)));
  assert.throws(()=>execFileSync(process.execPath,[build,path.join(tmp,'a')],{stdio:'pipe'}));
  assert.equal(JSON.parse(fs.readFileSync(new URL('../manifest.json',base),'utf8')).web_accessible_resources,undefined);
}finally{fs.rmSync(tmp,{recursive:true,force:true});}
console.log('B1 registry VM proof passed: selected viewer only, no arbitrary fixture input, no early ACK, late reset discard, copied/foreign sender rejection, silent-route guards, watchdog, bounded exact host and reproducible build. Not installed browser.');

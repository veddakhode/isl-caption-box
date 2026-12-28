import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';

const root = new URL('../', import.meta.url);
const read = name => fs.readFileSync(new URL(name, root), 'utf8');
const event = () => {
  const listeners = [];
  return { addListener: fn => listeners.push(fn), fire: (...args) => listeners.forEach(fn=>fn(...args)), listeners };
};
const stored = {
  sync: { enabled:true, size:'L', useApi:true, apiBase:'https://bad.invalid/private', studioUrl:'https://bad.invalid/secret' },
  local: {},
};
const writes = [];
const storage = {
  onChanged:event(),
  ...Object.fromEntries(['sync','local'].map(area=>[area,{
    get: async keys => Object.fromEntries(keys.filter(k=>Object.hasOwn(stored[area],k)).map(k=>[k,stored[area][k]])),
    set:async values=>{Object.assign(stored[area],values);writes.push({area,values});},
    remove:async keys=>keys.forEach(k=>delete stored[area][k]),
  }]))
};
const chrome = {storage,runtime:{id:'fixture-extension',getURL:p=>'chrome-extension://fixture-extension/'+p,
  onInstalled:event(),onMessage:event()},tabs:{onRemoved:event()}};
const calls = [];
let responder = async () => new Response(JSON.stringify({ status:'ok', translation_neural_available:false }));
const mockFetch = async (url, options) => { calls.push({url,options}); return responder(url,options); };
const context = vm.createContext({ chrome, fetch:mockFetch, URL, Response, TextDecoder, AbortController,
  setTimeout, clearTimeout, console });
context.importScripts = name => vm.runInContext(read(name),context);
vm.runInContext(read('background.js'),context);
const P = context.ISL_EXTENSION_PRIVACY;

assert.equal(P.apiBase('http://127.0.0.1:8000/'),'http://127.0.0.1:8000');
assert.equal(P.apiBase('http://localhost:8000'),'http://localhost:8000');
for (const bad of ['https://evil.invalid','http://127.0.0.1:8001','http://user:pass@localhost:8000',
  'http://localhost:8000/?','http://localhost:8000/#','http://localhost:8000/?secret=1',
  'http://localhost:8000/api','http://localhost:8000/../','https://localhost:8000',
  'http://localhost.evil.invalid:8000','http://127.0.0.1:8000//',null]) assert.equal(P.apiBase(bad),null,bad);
assert.equal(P.studioBase('http://127.0.0.1:5173'),'http://127.0.0.1:5173');
assert.equal(P.studioBase('https://remote.invalid/?export=1'),null);
const manifest = JSON.parse(read('manifest.json'));
assert.deepEqual(manifest.permissions,['storage']);
assert.deepEqual(manifest.host_permissions,['http://127.0.0.1:8000/*','http://localhost:8000/*']);
assert.equal(manifest.optional_host_permissions,undefined);
assert.deepEqual(manifest.content_scripts[0].matches,['https://www.youtube.com/*','https://m.youtube.com/*']);

const youtube = {id:chrome.runtime.id,frameId:0,tab:{id:2},url:'https://www.youtube.com/watch?v=fixture',origin:'https://www.youtube.com',documentId:'doc1'};
const popup = {id:chrome.runtime.id,url:chrome.runtime.getURL('popup.html')};
const send=(message,sender=youtube)=>new Promise(resolve=>chrome.runtime.onMessage.listeners[0](message,sender,resolve));
const caption=(text,request_id)=>({action:'ISL_TRANSLATE',text,request_id});
chrome.runtime.onInstalled.fire();
await new Promise(resolve=>setTimeout(resolve,20));
assert.equal(stored.local.apiOptInV1,false);
assert.equal(stored.local.apiBase,P.API_DEFAULT);
assert.equal(stored.sync.useApi,undefined);
assert.equal(stored.sync.apiBase,undefined);
assert.equal(stored.sync.studioUrl,undefined);
assert.equal(stored.sync.size,'L');
assert.equal((await send(caption('Hello.',1))).ok,false);
assert.equal((await send({action:'ISL_HEALTH'},popup)).ok,false);
assert.equal(calls.length,0,'legacy default true is not consent');

stored.local.apiOptInV1=true;
for (const sender of [
  {...youtube,url:'https://evil.invalid/'},{...youtube,frameId:1},
  {...youtube,origin:'null'},{...youtube,id:'other-extension'},{...youtube,tab:{id:-1}},
  popup,
]) assert.equal((await send(caption('Hello.',2),sender)).ok,false);
assert.equal((await send({...caption('Hello.',3),apiBase:'https://evil.invalid'})).ok,false);
assert.equal((await send(caption('X'.repeat(2001),4))).ok,false);
assert.equal((await send({action:'ISL_STUDIO_HEALTH',studioUrl:'https://evil.invalid'})).ok,false);
assert.equal((await send({action:'ISL_HEALTH'},youtube)).ok,false);
assert.equal(calls.length,0);

const validPlan = text=>({source_language:'hin_Deva',translation_backend:'indictrans2',cues:[
  {source_text:text,english_text:'Hello',gloss_tokens:[{gloss:'NOT_A_SIGN',pose_source:'procedural_baseline'}]}
],warnings:['/SYNTHETIC_PRIVATE_PATH/credential']});
responder = async (_,opts) => new Response(JSON.stringify(validPlan(JSON.parse(opts.body).text)));
let result = await send(caption('नमस्ते',5));
assert.equal(result.ok,true);
assert.equal(result.result.sourceText,'नमस्ते');
assert.equal(result.result.englishText,'Hello');
assert.equal(result.result.glossTokens,undefined);
assert.equal(result.result.warning.includes('SYNTHETIC_PRIVATE_PATH'),false);
assert.equal(calls[0].url,'http://127.0.0.1:8000/api/translate');
assert.equal(calls[0].options.redirect,'error');
assert.equal(calls[0].options.credentials,'omit');
assert.equal(calls[0].options.referrerPolicy,'no-referrer');
assert.equal(JSON.parse(calls[0].options.body).source_lang,'auto');

responder = async () => new Response(JSON.stringify({source_language:'hin_Deva',translation_backend:'passthrough_demo',
  cues:[{source_text:'part',english_text:'translated'},{source_text:'missing',english_text:''}],warnings:[]}));
result=await send(caption('part missing',6));
assert.equal(result.ok,true); assert.equal(result.result.englishText,'');
responder = async () => new Response(JSON.stringify(validPlan('different')));
assert.equal((await send(caption('Expected source.',7))).ok,false);
responder = async () => new Response('x'.repeat(300000),{headers:{'Content-Length':'1'}});
assert.equal((await send(caption('Oversize.',8))).ok,false);
responder = async () => new Response('redirect',{status:302,headers:{location:'https://evil.invalid'}});
assert.equal((await send(caption('Redirect.',9))).ok,false);

let pendingSignal;
let started;
let gate=new Promise(resolve=>started=resolve);
responder = async (_,opts)=>new Promise((_,reject)=>{
  pendingSignal=opts.signal; started();
  opts.signal.addEventListener('abort',()=>reject(new DOMException('cancelled','AbortError')));
});
const pending=send(caption('Old caption.',10));
await gate;
assert.equal((await send({action:'ISL_CANCEL',request_id:9})).ok,true);
assert.equal(pendingSignal.aborted,false);
assert.equal((await send({action:'ISL_CANCEL',request_id:10},{...youtube,documentId:'other-doc'})).ok,true);
assert.equal(pendingSignal.aborted,false);
assert.equal((await send({action:'ISL_CANCEL',request_id:10})).ok,true);
assert.equal((await pending).ok,false);
assert.equal(pendingSignal.aborted,true);

gate=new Promise(resolve=>started=resolve);
const revoke=send(caption('Revoked caption.',11));await gate;
stored.local.apiOptInV1=false;
storage.onChanged.fire({apiOptInV1:{oldValue:true,newValue:false}},'local');
assert.equal((await revoke).ok,false);
assert.equal(pendingSignal.aborted,true);
const count=calls.length;
stored.local.apiOptInV1=true;stored.local.apiBase='http://localhost:8000/?secret=1';
assert.equal((await send(caption('No unsafe destination.',12))).ok,false);
assert.equal(calls.length,count);
assert.equal(JSON.stringify(writes).includes('Old caption'),false);
console.log('Extension worker privacy assertions passed: legacy migration, explicit opt-in, exact loopback, sender/action, bounded text/body, fixed diagnostics, no fabricated English, cancellation, redirect/cookie constraints.');

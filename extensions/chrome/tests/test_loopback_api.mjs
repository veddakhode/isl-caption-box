/** Optional real local API relay test. Start port 8000 with the exact
 * synthetic Origin configured; this is not an installed browser extension.
 */
import assert from 'node:assert/strict';
import fs from 'node:fs';
import vm from 'node:vm';
const root=new URL('../',import.meta.url);
const event=()=>({listeners:[],addListener(fn){this.listeners.push(fn)}});
const chrome={runtime:{id:'fixture-extension',getURL:p=>'chrome-extension://fixture-extension/'+p,onInstalled:event(),onMessage:event()},
  storage:{sync:{},local:{get:async()=>({apiBase:'http://127.0.0.1:8000',apiOptInV1:true})},onChanged:event()},
  tabs:{onRemoved:event()}};
const sandbox=vm.createContext({chrome,URL,Response,TextDecoder,AbortController,setTimeout,clearTimeout,console,
  fetch:(url,options)=>fetch(url,{...options,headers:{...(options.headers||{}),Origin:'chrome-extension://fixture-extension'}})});
sandbox.importScripts=name=>vm.runInContext(fs.readFileSync(new URL(name,root),'utf8'),sandbox);
vm.runInContext(fs.readFileSync(new URL('background.js',root),'utf8'),sandbox);
const send=(message,sender)=>new Promise(resolve=>chrome.runtime.onMessage.listeners[0](message,sender,resolve));
const top={id:chrome.runtime.id,frameId:0,tab:{id:1},url:'https://www.youtube.com/watch?v=fixture',origin:'https://www.youtube.com',documentId:'synthetic'};
const popup={id:chrome.runtime.id,url:chrome.runtime.getURL('popup.html')};
const health=await send({action:'ISL_HEALTH'},popup);
assert.equal(health.ok,true,'Start the local API with the exact synthetic extension origin.');
for (const [i,text] of ['Hello. Second.','असाधारण क्वांटम पदार्थ'].entries()) {
  const reply=await send({action:'ISL_TRANSLATE',text,request_id:i+1},top);
  assert.equal(reply.ok,true,reply.error);
  assert.equal(reply.result.sourceText,text);
  assert.equal(reply.result.glossTokens,undefined);
  if(i===1) assert.equal(reply.result.englishText,'');
}
console.log('Real local Pipeline API synthetic-origin relay passed: health, exact multi-cue source, unavailable Indic translation remains empty, no pose frames.');

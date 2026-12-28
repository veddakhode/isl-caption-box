/** Private B1 worker. Fixture-only authoritative transport; no production capability. */
'use strict';
importScripts('proof-protocol.js','transport.js');
const P=globalThis.ISL_PROOF_PROTOCOL;
const tabs=new Map();
// Proof-only, fixed bounded stage codes, no request body, Origin value or capability.
const diagnostic=[];
globalThis.ISL_B1_TEST_DIAGNOSTIC=diagnostic;
function trace(code){if(diagnostic.length>=40)diagnostic.shift();diagnostic.push(code);}
const MAX_TABS=8, MAX_CANDIDATES=4;
const newId=()=>crypto.randomUUID();
function send(port,message){try{port.postMessage(message);return true;}catch{return false;}}
function disconnect(port){try{port.disconnect();}catch{}}
function refuse(port,reason){send(port,{type:'REJECTED',reason});disconnect(port);}
function clear(state){
  if(tabs.get(state.top.tabId)!==state)return;
  tabs.delete(state.top.tabId);
  state.transport.close();
  clearTimeout(state.timer);state.timer=null;state.delivered=false;
  state.pending=null;
  for(const candidate of state.candidates.values())disconnect(candidate.port);
  state.candidates.clear();
  disconnect(state.port);
}
function validState(state){return tabs.get(state.top.tabId)===state;}
function scoped(message,state,keys){
  return P.exact(message,keys)&&message.epoch===state.epoch&&message.instance===state.instance;
}
function acceptTop(port,top){
  const old=tabs.get(top.tabId);
  if(old)clear(old);
  if(tabs.size>=MAX_TABS){refuse(port,'proof_capacity');return;}
  const state={top,port,epoch:newId(),instance:newId(),candidates:new Map(),selected:null,pending:null,lastSequence:0,delivered:false,timer:null,transport:new BridgeTransport.FixtureTransport(undefined,trace)};
  tabs.set(top.tabId,state);
  state.timer=setTimeout(()=>clear(state),10000);
  port.onDisconnect.addListener(()=>clear(state));
  port.onMessage.addListener(message=>{
    if(!validState(state))return;
    if(message?.type==='RESET'&&scoped(message,state,['type','epoch','instance'])){
      clear(state);return;
    }
    if(message?.type==='SELECT'&&scoped(message,state,['type','epoch','instance','candidateId'])&&P.isId(message.candidateId)){
      const candidate=state.candidates.get(message.candidateId);
      // No viewer gets bound until selected by the verified, isolated top port.
      if(!candidate||state.selected||candidate.identity.tabId!==top.tabId){send(port,{type:'DENIED',reason:'receiver_not_selectable'});return;}
      state.selected=candidate;
      clearTimeout(state.timer);state.timer=null;
      if(!send(candidate.port,{type:'BOUND',epoch:state.epoch,instance:state.instance,candidateId:candidate.id})){clear(state);return;}
      send(port,{type:'BOUND',epoch:state.epoch,instance:state.instance,candidateId:candidate.id});
      // Disconnect other provisional candidates, including copied iframe URLs.
      for(const [id,other] of state.candidates)if(other!==candidate){state.candidates.delete(id);disconnect(other.port);}
      return;
    }
    if(message?.type==='FIXTURE'&&scoped(message,state,['type','epoch','instance','candidateId','sequence','sample'])&&
       P.sequence(message.sequence)&&message.sequence<=8&&state.selected?.id===message.candidateId&&!state.pending&&
       message.sequence===state.lastSequence+1&&['second','unknown'].includes(message.sample)){
      state.pending=message.sequence;state.delivered=false;trace("fixture_accepted");
      state.transport.next(message.sample,message.sequence).then(result=>{
        if(!validState(state)||state.pending!==message.sequence)return;
        if(!result){clear(state);return;}
        state.delivered=true;trace("viewer_send");state.timer=setTimeout(()=>clear(state),3000);
        if(!send(state.selected.port,{type:'FIXTURE_RESULT',epoch:state.epoch,instance:state.instance,
          candidateId:state.selected.id,sequence:message.sequence,result}))clear(state);
      },()=>clear(state));
      return;
    }
    send(port,{type:'DENIED',reason:'invalid_proof_message'});
  });
  send(port,{type:'WELCOME',epoch:state.epoch,instance:state.instance});
}
function acceptViewer(port,identity){
  const state=tabs.get(identity.tabId);
  if(!state||state.instance!==identity.instance||state.selected||state.candidates.size>=MAX_CANDIDATES||
     [...state.candidates.values()].some(c=>c.identity.frameId===identity.frameId||c.identity.documentId===identity.documentId)){
    refuse(port,'receiver_not_registered');return;
  }
  const candidate={identity,port,id:newId()};
  state.candidates.set(candidate.id,candidate);
  port.onDisconnect.addListener(()=>{
    if(!validState(state))return;
    state.candidates.delete(candidate.id);
    // Loss of the chosen frame invalidates the entire proof, not just its UI.
    if(state.selected===candidate)clear(state);
  });
  port.onMessage.addListener(message=>{
    if(!validState(state)||!state.candidates.has(candidate.id))return;
    if(state.selected===candidate&&state.delivered&&message?.type==='PROOF_ACK'&&
       scoped(message,state,['type','epoch','instance','candidateId','sequence'])&&
       message.candidateId===candidate.id&&P.sequence(message.sequence)&&state.pending===message.sequence){
      trace("viewer_ack");state.lastSequence=message.sequence;state.pending=null;state.delivered=false;
      clearTimeout(state.timer);state.timer=null;
      send(state.port,{type:'ACK',epoch:state.epoch,instance:state.instance,candidateId:candidate.id,sequence:message.sequence});
      return;
    }
    send(port,{type:'DENIED',reason:'invalid_viewer_message'});
  });
  send(port,{type:'CANDIDATE',epoch:state.epoch,instance:state.instance,candidateId:candidate.id,parentOrigin:state.top.origin});
}
chrome.runtime.onConnect.addListener(port=>{
  const id=chrome.runtime.id;
  if(port.name===P.TOP_PORT){
    const top=P.topSender(port.sender,id);
    if(top)acceptTop(port,top);else refuse(port,'unauthorized_top');
  }else if(port.name===P.VIEWER_PORT){
    const viewer=P.viewerSender(port.sender,id);
    if(viewer)acceptViewer(port,viewer);else refuse(port,'unauthorized_viewer');
  }else refuse(port,'unsupported_proof_port');
});
chrome.tabs?.onRemoved?.addListener(tabId=>{const state=tabs.get(tabId);if(state)clear(state);});

/** Isolated top-frame fixture controller; not in the production manifest. */
'use strict';
(() => {
  const P=globalThis.ISL_PROOF_PROTOCOL;
  if(!P||window!==window.top||!P.fixtureUrl(location.href)||!document.querySelector('[data-isl-bridge-proof]'))return;
  const origin=P.extOrigin(chrome.runtime.getURL('viewer.html'));
  if(!origin)return;
  const root=document.createElement('section');root.id='isl-bridge-proof-top';
  const status=document.createElement('p');status.id='isl-proof-top-status';status.textContent='Proof idle';status.dataset.state='idle';
  const start=document.createElement('button');start.id='isl-proof-start';start.textContent='Start private local transport test';
  const ping=document.createElement('button');ping.id='isl-proof-ping';ping.textContent='Test Second';ping.disabled=true;
  const unknown=document.createElement('button');unknown.id='isl-proof-unknown';unknown.textContent='Test unknown text';unknown.disabled=true;
  const reset=document.createElement('button');reset.id='isl-proof-reset';reset.textContent='Reset proof';reset.disabled=true;
  root.append(status,start,ping,unknown,reset);document.body.append(root);
  const fixtureHref=location.href;
  let port=null,scope=null,frame=null,candidateId=null,selectingCandidateId=null,lastSequence=0,waiting=false,watchdog=null;
  const setStatus=(text,state)=>{status.textContent=text;status.dataset.state=state;};
  function stop(reason='Proof reset'){
    const oldPort=port,oldScope=scope;
    port=null;scope=null;candidateId=null;selectingCandidateId=null;lastSequence=0;waiting=false;delete status.dataset.sequence;
    clearInterval(watchdog);watchdog=null;
    frame?.remove();frame=null;ping.disabled=true;unknown.disabled=true;reset.disabled=true;start.disabled=!sameFixture();
    setStatus(reason,'idle');
    if(oldPort){
      try{if(oldScope)oldPort.postMessage({type:'RESET',...oldScope});oldPort.disconnect();}catch{}
    }
  }
  function sameFixture(){return location.href===fixtureHref&&P.fixtureUrl(location.href)!==null;}
  function ensureFixture(){
    if(sameFixture())return true;
    stop('Navigation invalidated proof');return false;
  }
  function current(p){return port===p&&ensureFixture();}
  window.addEventListener('message',event=>{
    if(!ensureFixture()||!scope||!frame||!frame.isConnected||candidateId||selectingCandidateId||!P.ready(event,frame.contentWindow,origin,scope))return;
    // The page-visible correlation is not authentication: this message only
    // identifies our actual frame. The worker independently verifies the
    // registered tab/frame/document and the trusted runtime top port.
    selectingCandidateId=event.data.candidateId;
    try{port.postMessage({type:'SELECT',...scope,candidateId:selectingCandidateId});}catch{stop('Proof disconnected');}
  });
  start.addEventListener('click',event=>{
    if(!ensureFixture()||!event.isTrusted||port)return;
    start.disabled=true;reset.disabled=false;setStatus('Registering isolated top frame','registering');
    const p=chrome.runtime.connect({name:P.TOP_PORT});port=p;
    // A real same-document pushState need not emit an observable page event.
    // Check each privileged transition synchronously, with a bounded periodic
    // cleanup while active even if no subsequent click/message arrives.
    watchdog=setInterval(()=>{if(port===p)ensureFixture();},100);
    p.onDisconnect.addListener(()=>{if(port===p)stop('Proof disconnected');});
    p.onMessage.addListener(m=>{
      if(!current(p))return;
      if(P.exact(m,['type','epoch','instance'])&&m.type==='WELCOME'&&P.isId(m.epoch)&&P.isId(m.instance)&&!scope){
        scope={epoch:m.epoch,instance:m.instance};
        frame=document.createElement('iframe');frame.id='isl-proof-viewer';
        frame.title='Private extension authoritative transport (no signing playback)';
        frame.referrerPolicy='no-referrer';
        frame.setAttribute('sandbox','allow-scripts allow-same-origin');
        frame.src=chrome.runtime.getURL('viewer.html?instance='+scope.instance);
        root.append(frame);setStatus('Waiting for exact viewer registration','waiting');
      }else if(P.exact(m,['type','epoch','instance','candidateId'])&&m.type==='BOUND'&&scope&&
        m.epoch===scope.epoch&&m.instance===scope.instance&&m.candidateId===selectingCandidateId&&P.isId(m.candidateId)){
        candidateId=m.candidateId;selectingCandidateId=null;ping.disabled=false;unknown.disabled=false;setStatus('Verified fixture viewer bound; no automatic signing','bound');
      }else if(P.exact(m,['type','epoch','instance','candidateId','sequence'])&&m.type==='ACK'&&scope&&waiting&&
        m.epoch===scope.epoch&&m.instance===scope.instance&&m.candidateId===candidateId&&m.sequence===lastSequence+1){
        lastSequence=m.sequence;waiting=false;ping.disabled=lastSequence>=8;unknown.disabled=lastSequence>=8;
        status.dataset.sequence=String(lastSequence);setStatus('Viewer acknowledged private fixture result','bound');
      }else if(m?.type==='REJECTED'){stop('Proof rejected');}
    });
  });
  function sample(event,name){
    if(!ensureFixture()||!event.isTrusted||!port||!scope||!candidateId||waiting||lastSequence>=8)return;
    waiting=true;ping.disabled=true;unknown.disabled=true;
    try{port.postMessage({type:'FIXTURE',...scope,candidateId,sequence:lastSequence+1,sample:name});}catch{stop('Proof disconnected');}
  }
  ping.addEventListener('click',event=>sample(event,'second'));
  unknown.addEventListener('click',event=>sample(event,'unknown'));
  reset.addEventListener('click',event=>{if(event.isTrusted)stop();});
  const navigation=()=>{ensureFixture();};
  window.addEventListener('popstate',navigation);
  window.addEventListener('yt-navigate-finish',navigation);
  window.addEventListener('pagehide',()=>stop('Page left'));
})();

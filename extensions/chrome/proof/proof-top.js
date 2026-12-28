/** Isolated top-frame fixture controller; not in the production manifest. */
'use strict';
(() => {
  const P=globalThis.ISL_PROOF_PROTOCOL;
  if(!P||window!==window.top||!P.fixtureUrl(location.href)||!document.querySelector('[data-isl-bridge-proof]'))return;
  const origin=P.extOrigin(chrome.runtime.getURL('viewer.html'));
  if(!origin)return;
  const root=document.createElement('section');root.id='isl-bridge-proof-top';
  const status=document.createElement('p');status.id='isl-proof-top-status';status.textContent='Proof idle';status.dataset.state='idle';
  const start=document.createElement('button');start.id='isl-proof-start';start.textContent='Start private trust proof';
  const ping=document.createElement('button');ping.id='isl-proof-ping';ping.textContent='Send proof ping';ping.disabled=true;
  const reset=document.createElement('button');reset.id='isl-proof-reset';reset.textContent='Reset proof';reset.disabled=true;
  root.append(status,start,ping,reset);document.body.append(root);
  let port=null,scope=null,frame=null,candidateId=null,selectingCandidateId=null,lastSequence=0,waiting=false;
  const setStatus=(text,state)=>{status.textContent=text;status.dataset.state=state;};
  function stop(reason='Proof reset'){
    const oldPort=port,oldScope=scope;
    port=null;scope=null;candidateId=null;selectingCandidateId=null;lastSequence=0;waiting=false;
    frame?.remove();frame=null;ping.disabled=true;reset.disabled=true;start.disabled=!P.fixtureUrl(location.href);
    setStatus(reason,'idle');
    if(oldPort){
      try{if(oldScope)oldPort.postMessage({type:'RESET',...oldScope});oldPort.disconnect();}catch{}
    }
  }
  function current(p){return port===p&&P.fixtureUrl(location.href)!==null;}
  window.addEventListener('message',event=>{
    if(!scope||!frame||!frame.isConnected||candidateId||selectingCandidateId||!P.ready(event,frame.contentWindow,origin,scope))return;
    // The page-visible correlation is not authentication: this message only
    // identifies our actual frame. The worker independently verifies the
    // registered tab/frame/document and the trusted runtime top port.
    selectingCandidateId=event.data.candidateId;
    try{port.postMessage({type:'SELECT',...scope,candidateId:selectingCandidateId});}catch{stop('Proof disconnected');}
  });
  start.addEventListener('click',event=>{
    if(!event.isTrusted||port||!P.fixtureUrl(location.href))return;
    start.disabled=true;reset.disabled=false;setStatus('Registering isolated top frame','registering');
    const p=chrome.runtime.connect({name:P.TOP_PORT});port=p;
    p.onDisconnect.addListener(()=>{if(port===p)stop('Proof disconnected');});
    p.onMessage.addListener(m=>{
      if(!current(p))return;
      if(P.exact(m,['type','epoch','instance'])&&m.type==='WELCOME'&&P.isId(m.epoch)&&P.isId(m.instance)&&!scope){
        scope={epoch:m.epoch,instance:m.instance};
        frame=document.createElement('iframe');frame.id='isl-proof-viewer';
        frame.title='Private extension trust proof (no sign content)';
        frame.referrerPolicy='no-referrer';
        frame.setAttribute('sandbox','allow-scripts allow-same-origin');
        frame.src=chrome.runtime.getURL('viewer.html?instance='+scope.instance);
        root.append(frame);setStatus('Waiting for exact viewer registration','waiting');
      }else if(P.exact(m,['type','epoch','instance','candidateId'])&&m.type==='BOUND'&&scope&&
        m.epoch===scope.epoch&&m.instance===scope.instance&&m.candidateId===selectingCandidateId&&P.isId(m.candidateId)){
        candidateId=m.candidateId;selectingCandidateId=null;ping.disabled=false;setStatus('Verified viewer bound; no caption or sign data','bound');
      }else if(P.exact(m,['type','epoch','instance','candidateId','sequence'])&&m.type==='ACK'&&scope&&waiting&&
        m.epoch===scope.epoch&&m.instance===scope.instance&&m.candidateId===candidateId&&m.sequence===lastSequence+1){
        lastSequence=m.sequence;waiting=false;ping.disabled=false;
        status.dataset.sequence=String(lastSequence);setStatus('Verified viewer acknowledged proof ping','bound');
      }else if(m?.type==='REJECTED'){stop('Proof rejected');}
    });
  });
  ping.addEventListener('click',event=>{
    if(!event.isTrusted||!port||!scope||!candidateId||waiting||!P.sequence(lastSequence+1))return;
    waiting=true;ping.disabled=true;
    try{port.postMessage({type:'PING',...scope,candidateId,sequence:lastSequence+1});}catch{stop('Proof disconnected');}
  });
  reset.addEventListener('click',event=>{if(event.isTrusted)stop();});
  const fixtureHref=location.href;
  const navigation=()=>{if(location.href!==fixtureHref)stop('Navigation invalidated proof');};
  window.addEventListener('popstate',navigation);
  window.addEventListener('yt-navigate-finish',navigation);
  window.addEventListener('pagehide',()=>stop('Page left'));
})();

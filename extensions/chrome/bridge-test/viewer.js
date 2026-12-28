/** Extension-owned viewer; does not consume ANY parent postMessage. */
'use strict';
(() => {
  const P=globalThis.ISL_PROOF_PROTOCOL;
  const status=document.getElementById('proof-viewer-status');
  const sourceText=document.getElementById('fixture-source'),englishText=document.getElementById('fixture-english');
  let privatePlan=null;
  function clearResult(){privatePlan=null;sourceText.textContent='';englishText.textContent='';delete status.dataset.kind;delete status.dataset.sequence;delete status.dataset.frames;}
  const url=new URL(location.href),instance=url.searchParams.get('instance');
  const setStatus=(text,state)=>{status.textContent=text;status.dataset.state=state;};
  if(!P||window.parent===window||!P.isId(instance)||url.search!=='?instance='+instance){
    setStatus('Viewer not registered','rejected');return;
  }
  const port=chrome.runtime.connect({name:P.VIEWER_PORT});
  let scope=null,candidateId=null,bound=false,lastSequence=0;
  port.onDisconnect.addListener(()=>{scope=null;candidateId=null;bound=false;clearResult();setStatus('Proof disconnected','disconnected');});
  port.onMessage.addListener(message=>{
    if(P.exact(message,['type','epoch','instance','candidateId','parentOrigin'])&&message.type==='CANDIDATE'&&!scope&&
       message.instance===instance&&P.isId(message.epoch)&&P.isId(message.candidateId)&&P.TOP_ORIGINS.has(message.parentOrigin)){
      scope={epoch:message.epoch,instance};candidateId=message.candidateId;
      setStatus('Provisional viewer, waiting for trusted top selection','candidate');
      window.parent.postMessage({type:'ISL_PROOF_READY',...scope,candidateId},message.parentOrigin);
      return;
    }
    if(P.exact(message,['type','epoch','instance','candidateId'])&&message.type==='BOUND'&&scope&&
       message.epoch===scope.epoch&&message.instance===instance&&message.candidateId===candidateId){
      bound=true;setStatus('Verified viewer bound; awaiting private fixture','bound');return;
    }
    if(bound&&P.exact(message,['type','epoch','instance','candidateId','sequence','result'])&&message.type==='FIXTURE_RESULT'&&scope&&
       message.epoch===scope.epoch&&message.instance===instance&&message.candidateId===candidateId&&
       P.sequence(message.sequence)&&message.sequence===lastSequence+1&&BridgeTransport.validateViewerResult(message.result,message.sequence)){
      clearResult();
      const r=message.result;
      privatePlan=r.plan; // memory only, never DOM attributes/storage/window/network.
      lastSequence=message.sequence;status.dataset.sequence=String(lastSequence);status.dataset.kind=r.kind;
      status.dataset.frames=String(privatePlan?.frames?.length||0);
      sourceText.textContent=r.source;englishText.textContent=r.english;
      setStatus(r.kind==='captured_preview'?'Captured plan received; no playback or signer validation':'Text-only; no captured plan','bound');
      port.postMessage({type:'PROOF_ACK',...scope,candidateId,sequence:lastSequence});return;
    }
    if(message?.type==='FIXTURE_RESULT'){clearResult();port.disconnect();return;}
    if(message?.type==='REJECTED'){bound=false;clearResult();setStatus('Viewer rejected','rejected');}
  });
})();

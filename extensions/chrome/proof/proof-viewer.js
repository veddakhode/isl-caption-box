/** Extension-owned viewer; does not consume ANY parent postMessage. */
'use strict';
(() => {
  const P=globalThis.ISL_PROOF_PROTOCOL;
  const status=document.getElementById('proof-viewer-status');
  const url=new URL(location.href),instance=url.searchParams.get('instance');
  const setStatus=(text,state)=>{status.textContent=text;status.dataset.state=state;};
  if(!P||window.parent===window||!P.isId(instance)||url.search!=='?instance='+instance){
    setStatus('Viewer not registered','rejected');return;
  }
  const port=chrome.runtime.connect({name:P.VIEWER_PORT});
  let scope=null,candidateId=null,bound=false,lastSequence=0;
  port.onDisconnect.addListener(()=>{scope=null;candidateId=null;bound=false;setStatus('Proof disconnected','disconnected');});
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
      bound=true;setStatus('Verified viewer bound (no sign content)','bound');return;
    }
    if(bound&&P.exact(message,['type','epoch','instance','candidateId','sequence'])&&message.type==='PROOF_PING'&&scope&&
       message.epoch===scope.epoch&&message.instance===instance&&message.candidateId===candidateId&&
       P.sequence(message.sequence)&&message.sequence===lastSequence+1){
      lastSequence=message.sequence;status.dataset.sequence=String(lastSequence);
      setStatus('Proof ping received from trusted worker','bound');
      port.postMessage({type:'PROOF_ACK',...scope,candidateId,sequence:lastSequence});return;
    }
    if(message?.type==='REJECTED'){bound=false;setStatus('Viewer rejected','rejected');}
  });
})();

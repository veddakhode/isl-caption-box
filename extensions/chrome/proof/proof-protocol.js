/** Private B0 bridge-proof protocol. No caption, pose or API capability data. */
'use strict';
(() => {
  const TOP_ORIGINS = new Set(['https://www.youtube.com', 'https://m.youtube.com']);
  const UUID = /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/;
  const isId = value => typeof value === 'string' && UUID.test(value);
  const exact = (value, keys) => !!value && typeof value === 'object' && !Array.isArray(value) &&
    Object.keys(value).length === keys.length && keys.every(key=>Object.hasOwn(value,key));
  const validDocument = value => typeof value === 'string' && /^[A-Za-z0-9_-]{1,128}$/.test(value);
  const sequence = value => Number.isSafeInteger(value) && value >= 1 && value <= 1_000_000;
  function fixtureUrl(raw) {
    if (typeof raw !== 'string' || raw.length > 200) return null;
    try {
      const url=new URL(raw);
      return TOP_ORIGINS.has(url.origin) && !url.username && !url.password &&
        url.pathname==='/watch' && url.search==='?v=isl-bridge-proof' && !url.hash ? url : null;
    } catch { return null; }
  }
  function extOrigin(raw) {
    try {
      const url=new URL(raw);
      return url.protocol==='chrome-extension:' && /^[a-p]{32}$/.test(url.hostname)
        ? 'chrome-extension://'+url.hostname : null;
    } catch { return null; }
  }
  function baseSender(sender,id) {
    return sender?.id===id && Number.isSafeInteger(sender.tab?.id) && sender.tab.id>=0 &&
      validDocument(sender.documentId) && Number.isSafeInteger(sender.frameId) &&
      typeof sender.origin==='string';
  }
  function topSender(sender,id) {
    const url=fixtureUrl(sender?.url);
    return baseSender(sender,id) && sender.frameId===0 && !!url && sender.origin===url.origin
      ? {tabId:sender.tab.id,frameId:0,documentId:sender.documentId,origin:url.origin} : null;
  }
  function viewerSender(sender,id) {
    if (!baseSender(sender,id) || sender.frameId<=0 || sender.origin!=='chrome-extension://'+id ||
        typeof sender.url!=='string' || sender.url.length>200) return null;
    try {
      const url=new URL(sender.url);
      if (extOrigin(sender.url)!==sender.origin || url.pathname!=='/viewer.html' ||
          url.username || url.password || url.hash || url.searchParams.size!==1) return null;
      const instance=url.searchParams.get('instance');
      if (!isId(instance) || url.search!=='?instance='+instance) return null;
      return {tabId:sender.tab.id,frameId:sender.frameId,documentId:sender.documentId,instance};
    } catch { return null; }
  }
  function ready(event, frameWindow, origin, scope) {
    // The correlation is public, NOT a bearer credential. Both source and
    // origin must be the exact iframe selected by the isolated top script.
    const d=event?.data;
    // A page can construct and dispatch a synthetic MessageEvent with
    // fabricated origin AND source. Only browser-dispatched postMessage
    // events are trusted by the isolated-world listener.
    return !!frameWindow && !!origin && !!scope && event.isTrusted===true &&
      event.source===frameWindow && event.origin===origin &&
      exact(d,['type','epoch','instance','candidateId']) && d.type==='ISL_PROOF_READY' &&
      d.epoch===scope.epoch && d.instance===scope.instance && isId(d.candidateId);
  }
  globalThis.ISL_PROOF_PROTOCOL=Object.freeze({
    TOP_ORIGINS, isId, exact, sequence, fixtureUrl, extOrigin, topSender, viewerSender, ready,
    TOP_PORT:'isl-bridge-proof-top-v1', VIEWER_PORT:'isl-bridge-proof-viewer-v1',
  });
})();

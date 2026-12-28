/** MV3 local-only caption relay. No avatar/pose execution or web-page authority. */
'use strict';
importScripts('privacy.js');

const P = globalThis.ISL_EXTENSION_PRIVACY;
const API_TIMEOUT_MS = 2000;
const MAX_TRANSLATION_BYTES = 256 * 1024;
const MAX_HEALTH_BYTES = 32 * 1024;
const MAX_INFLIGHT = 8;
const inflight = new Map();

async function loadNetworkSettings() {
  try {
    return P.networkSettings(await chrome.storage.local.get(Object.keys(P.NETWORK_DEFAULTS)));
  } catch { return { ...P.NETWORK_DEFAULTS }; }
}

async function ensureDefaultSettings() {
  try {
    const display = await chrome.storage.sync.get(Object.keys(P.DISPLAY_DEFAULTS));
    const missing = {};
    for (const [key, value] of Object.entries(P.DISPLAY_DEFAULTS)) {
      if (typeof display[key] === 'undefined') missing[key] = value;
    }
    if (Object.keys(missing).length) await chrome.storage.sync.set(missing);
    // Old useApi=true was the default, not evidence of explicit opt-in. Do
    // not migrate it. Remove legacy URLs (including any credentials) from sync.
    await chrome.storage.sync.remove(P.LEGACY_KEYS);
    await chrome.storage.local.set(await loadNetworkSettings());
  } catch { /* safe defaults remain off */ }
}
chrome.runtime.onInstalled.addListener(() => { void ensureDefaultSettings(); });

async function boundedJson(response, cap) {
  const length = response.headers.get('Content-Length');
  if (length !== null && Number(length) > cap) {
    await response.body?.cancel().catch(() => {});
    return null;
  }
  if (!response.body) return null;
  const reader = response.body.getReader();
  const decoder = new TextDecoder('utf-8', { fatal: true });
  let size = 0;
  const parts = [];
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      size += value.byteLength;
      if (size > cap) { await reader.cancel().catch(() => {}); return null; }
      parts.push(decoder.decode(value, { stream: true }));
    }
    parts.push(decoder.decode());
    return JSON.parse(parts.join(''));
  } catch {
    await reader.cancel().catch(() => {});
    return null;
  } finally { reader.releaseLock(); }
}

async function fetchJson(base, endpoint, options, cap, controller) {
  // Re-validate the exact endpoint at the network boundary. Do not follow
  // redirects, send cookies, or propagate a page referrer.
  if (!P.apiBase(base)) return { ok: false, error: 'Local API address rejected' };
  const timer = setTimeout(() => controller.abort(), API_TIMEOUT_MS);
  try {
    const response = await fetch(base + endpoint, {
      ...options, signal: controller.signal, cache: 'no-store',
      redirect: 'error', credentials: 'omit', referrerPolicy: 'no-referrer',
    });
    if (!response.ok) {
      await response.body?.cancel().catch(() => {});
      return { ok: false, status: response.status, error: `Local API HTTP ${response.status}` };
    }
    const data = await boundedJson(response, cap);
    if (controller.signal.aborted) return { ok: false, error: 'Local API request cancelled' };
    if (!data) return { ok: false, error: 'Invalid or oversized local API response' };
    return { ok: true, data };
  } catch (error) {
    return { ok: false, error: error?.name === 'AbortError' ? 'Local API request cancelled or timed out' : 'Local API unavailable' };
  } finally { clearTimeout(timer); }
}

const knownBackends = new Set(['identity_en', 'indictrans2', 'heuristic_fallback', 'passthrough_demo']);
const compact = text => String(text).replace(/\s+/g, ' ').trim();
function textResult(plan, text) {
  if (!plan || !Array.isArray(plan.cues) || plan.cues.length < 1 || plan.cues.length > 128 ||
      !knownBackends.has(plan.translation_backend)) return null;
  const cues = plan.cues;
  if (cues.some(c => !c || typeof c.source_text !== 'string' || typeof c.english_text !== 'string')) return null;
  if (compact(cues.map(c=>c.source_text).join(' ')) !== compact(text)) return null;
  const completeEnglish = cues.every(c=>c.english_text.trim().length > 0);
  const englishText = completeEnglish ? cues.map(c=>c.english_text.trim()).join(' ') : '';
  if (englishText.length > 8000) return null;
  // Warning text from older local backends can include raw operator paths.
  // Convey limitations explicitly without echoing arbitrary diagnostics.
  const warning = Array.isArray(plan.warnings) && plan.warnings.length
    ? 'Local API reported translation or capture limitations; inspect the local Studio.' : '';
  return {
    sourceText: text,
    englishText,
    sourceLanguage: typeof plan.source_language === 'string' && /^[A-Za-z0-9_-]{2,32}$/.test(plan.source_language)
      ? plan.source_language : 'auto',
    translationBackend: plan.translation_backend,
    warning,
  };
}

function cancelTab(sender, requestId) {
  const key = sender.tab.id;
  const active = inflight.get(key);
  if (active && active.documentId === (sender.documentId ?? sender.url) && active.requestId === requestId) {
    active.controller.abort();
    inflight.delete(key);
  }
}
function cancelAll() {
  for (const job of inflight.values()) job.controller.abort();
  inflight.clear();
}
chrome.storage.onChanged.addListener((changes, area) => {
  if (area === 'local' && (changes.apiOptInV1 || changes.apiBase)) cancelAll();
});
chrome.tabs?.onRemoved?.addListener(tabId => {
  inflight.get(tabId)?.controller.abort();
  inflight.delete(tabId);
});

async function handleTranslate(message, sender) {
  if (typeof message.text !== 'string' || !message.text.trim() || message.text.length > P.MAX_CAPTION_CHARS ||
      !Number.isSafeInteger(message.request_id) || message.request_id < 1 ||
      Object.keys(message).some(k=>k !== 'action' && k !== 'text' && k !== 'request_id')) {
    return { ok: false, error: 'Invalid caption request; text-only mode' };
  }
  const text = message.text.trim();
  const key = sender.tab.id;
  const prior = inflight.get(key);
  const documentId = sender.documentId ?? sender.url;
  if (prior && prior.documentId === documentId && prior.requestId >= message.request_id) {
    return { ok: false, error: 'Stale caption request' };
  }
  prior?.controller.abort();
  inflight.delete(key);
  if (inflight.size >= MAX_INFLIGHT) return { ok: false, error: 'Local translation busy; text-only mode' };
  const job = { controller: new AbortController(), documentId, requestId: message.request_id };
  inflight.set(key, job);
  try {
    const settings = await loadNetworkSettings();
    if (!settings.apiOptInV1 || job.controller.signal.aborted || inflight.get(key) !== job) {
      return { ok: false, error: 'Local caption translation is off or cancelled' };
    }
    const reply = await fetchJson(settings.apiBase, '/api/translate', {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ text, source_lang: 'auto', format: 'text' }),
    }, MAX_TRANSLATION_BYTES, job.controller);
    if (job.controller.signal.aborted || inflight.get(key) !== job) return { ok: false, error: 'Caption request cancelled' };
    if (!reply.ok) return reply;
    const result = textResult(reply.data, text);
    return result ? { ok: true, result } : { ok: false, error: 'Invalid translation output; captions only' };
  } finally {
    if (inflight.get(key) === job) inflight.delete(key);
  }
}

async function handleHealth() {
  const settings = await loadNetworkSettings();
  if (!settings.apiOptInV1) return { ok: false, error: 'Local caption translation is off' };
  const started = Date.now();
  const reply = await fetchJson(settings.apiBase, '/api/health', { method: 'GET' }, MAX_HEALTH_BYTES, new AbortController());
  if (!reply.ok) return reply;
  if (reply.data?.status !== 'ok') return { ok: false, error: 'Invalid local API health response' };
  return { ok: true, latencyMs: Date.now() - started, neural: reply.data.translation_neural_available === true };
}

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (!message || typeof message.action !== 'string') return false;
  const id = chrome.runtime.id;
  if (message.action === 'ISL_TRANSLATE' || message.action === 'ISL_CANCEL') {
    if (!P.isYouTubeTopSender(sender, id)) { sendResponse({ ok: false, error: 'Unauthorized caption sender' }); return false; }
    if (message.action === 'ISL_CANCEL') {
      if (!Number.isSafeInteger(message.request_id) || message.request_id < 1) {
        sendResponse({ ok: false, error: 'Invalid cancellation request' }); return false;
      }
      cancelTab(sender, message.request_id);
      sendResponse({ ok: true });
      return false;
    }
    handleTranslate(message, sender).then(sendResponse, () => sendResponse({ ok: false, error: 'Local caption translation failed' }));
    return true;
  }
  if (message.action === 'ISL_HEALTH') {
    if (!P.isPopupSender(sender, id, chrome.runtime.getURL('popup.html'))) {
      sendResponse({ ok: false, error: 'Unauthorized health sender' }); return false;
    }
    handleHealth().then(sendResponse, () => sendResponse({ ok: false, error: 'Local API unavailable' }));
    return true;
  }
  // The retired iframe health/preview path must never cause a network request.
  sendResponse({ ok: false, error: 'Unsupported extension action' });
  return false;
});

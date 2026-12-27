/**
 * ISL Caption Box — MV3 Background Service Worker
 * MIT License — Copyright (c) 2026 isl-caption-box contributors
 *
 * Relays requests from HTTPS video pages (e.g. YouTube) to the optional
 * local FastAPI pipeline (http://127.0.0.1:8000) and checks local 3D Studio
 * availability (http://127.0.0.1:5173), avoiding page-level mixed-content
 * and CORS failures.
 */

'use strict';

const DEFAULT_SETTINGS = Object.freeze({
  enabled: true,
  useApi: true,
  apiBase: 'http://127.0.0.1:8000',
  studioUrl: 'http://127.0.0.1:5173/?export=1',
  size: 'M',
  showAvatarFrame: false,
  showNmm: true,
  position: null,
});

const API_TIMEOUT_MS = 2000;
const STUDIO_TIMEOUT_MS = 1500;

function normalizeHttpUrl(rawUrl, fallback) {
  try {
    const parsed = new URL(String(rawUrl || fallback).trim());
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      return fallback;
    }
    return parsed.toString().replace(/\/+$/, '');
  } catch {
    return fallback;
  }
}

function normalizeApiBase(rawBase) {
  return normalizeHttpUrl(rawBase, DEFAULT_SETTINGS.apiBase).replace(/\/api(?:\/.*)?$/, '');
}

function normalizeStudioUrl(rawUrl) {
  try {
    const parsed = new URL(String(rawUrl || DEFAULT_SETTINGS.studioUrl).trim());
    if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
      return DEFAULT_SETTINGS.studioUrl;
    }
    return parsed.toString();
  } catch {
    return DEFAULT_SETTINGS.studioUrl;
  }
}

async function fetchWithTimeout(url, options, timeoutMs) {
  const controller = new AbortController();
  const timer = setTimeout(() => controller.abort(), timeoutMs);
  try {
    return await fetch(url, {
      ...options,
      signal: controller.signal,
      cache: 'no-store',
    });
  } finally {
    clearTimeout(timer);
  }
}

async function ensureDefaultSettings() {
  try {
    const existing = await chrome.storage.sync.get(Object.keys(DEFAULT_SETTINGS));
    const missing = {};
    for (const [key, value] of Object.entries(DEFAULT_SETTINGS)) {
      if (typeof existing[key] === 'undefined') {
        missing[key] = value;
      }
    }
    if (Object.keys(missing).length > 0) {
      await chrome.storage.sync.set(missing);
    }
  } catch {
    // Storage errors are non-fatal during worker startup.
  }
}

chrome.runtime.onInstalled.addListener(() => {
  void ensureDefaultSettings();
});

async function handleHealthCheck(apiBase) {
  const base = normalizeApiBase(apiBase);
  const startedAt = Date.now();
  try {
    const response = await fetchWithTimeout(`${base}/api/health`, { method: 'GET' }, API_TIMEOUT_MS);
    const latencyMs = Date.now() - startedAt;
    if (!response.ok) {
      return { ok: false, status: response.status, latencyMs, error: `HTTP ${response.status}` };
    }
    const data = await response.json();
    return { ok: true, status: response.status, latencyMs, data };
  } catch (err) {
    const isTimeout = err && err.name === 'AbortError';
    return {
      ok: false,
      status: 0,
      latencyMs: Date.now() - startedAt,
      error: isTimeout ? `Timed out after ${API_TIMEOUT_MS}ms` : 'Server unreachable',
    };
  }
}

async function handleStudioCheck(studioUrl) {
  const target = normalizeStudioUrl(studioUrl);
  let probeUrl = target;
  try {
    const parsed = new URL(target);
    probeUrl = `${parsed.origin}/`;
  } catch {
    return { ok: false, error: 'Invalid studio URL' };
  }
  try {
    const response = await fetchWithTimeout(probeUrl, { method: 'GET' }, STUDIO_TIMEOUT_MS);
    return { ok: response.ok, status: response.status, url: target };
  } catch (err) {
    const isTimeout = err && err.name === 'AbortError';
    return {
      ok: false,
      status: 0,
      url: target,
      error: isTimeout ? `Timed out after ${STUDIO_TIMEOUT_MS}ms` : 'Local 3D Studio unreachable',
    };
  }
}

async function handlePlanRequest(message) {
  const text = String(message?.text || '').trim();
  if (!text) {
    return { ok: false, error: 'Empty caption text' };
  }
  const base = normalizeApiBase(message?.apiBase);
  const sourceLang = message?.sourceLang || 'auto';
  const startedAt = Date.now();

  try {
    // Prefer lightweight POST /api/translate (no heavy 30fps frames payload).
    // Gracefully fall back to POST /api/plan for older backends returning 404/405.
    let response = await fetchWithTimeout(
      `${base}/api/translate`,
      {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          text,
          source_lang: sourceLang,
          format: 'text',
        }),
      },
      API_TIMEOUT_MS,
    );

    if (response.status === 404 || response.status === 405) {
      const remainingMs = Math.max(600, API_TIMEOUT_MS - (Date.now() - startedAt));
      response = await fetchWithTimeout(
        `${base}/api/plan`,
        {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({
            text,
            source_lang: sourceLang,
            format: 'text',
            fps: 30,
          }),
        },
        remainingMs,
      );
    }

    if (!response.ok) {
      return { ok: false, status: response.status, error: `HTTP ${response.status}` };
    }

    const plan = await response.json();
    if (!plan || !Array.isArray(plan.cues) || plan.cues.length === 0) {
      return { ok: false, status: response.status, error: 'Invalid translation response' };
    }

    const glossTokens = [];
    const nmmSet = new Set();
    const englishParts = [];

    for (const cue of plan.cues) {
      if (Array.isArray(cue.gloss_tokens)) {
        for (const tok of cue.gloss_tokens) {
          glossTokens.push({
            gloss: String(tok.gloss || ''),
            token_type: String(tok.token_type || 'sign'),
            source_word: String(tok.source_word || ''),
            start_sec: Number(tok.start_sec) || 0,
            end_sec: Number(tok.end_sec) || 0,
            pose_source: String(tok.pose_source || 'procedural_baseline'),
            nmm: String(tok.nmm || 'neutral'),
          });
        }
      }
      if (Array.isArray(cue.nmm_markers)) {
        for (const marker of cue.nmm_markers) {
          nmmSet.add(String(marker));
        }
      }
      if (cue.english_text) {
        englishParts.push(String(cue.english_text));
      }
    }

    const nmmMarkers = Array.from(nmmSet).filter((m) => m !== 'neutral');
    return {
      ok: true,
      result: {
        sourceLanguage: String(plan.source_language || sourceLang),
        sourceLanguageLabel: String(plan.source_language_label || plan.source_language || sourceLang),
        translationBackend: String(plan.translation_backend || 'heuristic_fallback'),
        englishText: englishParts.join(' ').trim() || text,
        glossTokens,
        nmmMarkers: nmmMarkers.length > 0 ? nmmMarkers : ['neutral'],
        warnings: Array.isArray(plan.warnings) ? plan.warnings.map(String) : [],
      },
    };
  } catch (err) {
    const isTimeout = err && err.name === 'AbortError';
    return {
      ok: false,
      status: 0,
      error: isTimeout ? `API timed out (${API_TIMEOUT_MS}ms)` : 'API unreachable',
    };
  }
}

chrome.runtime.onMessage.addListener((message, _sender, sendResponse) => {
  if (!message || typeof message.action !== 'string') {
    return false;
  }

  switch (message.action) {
    case 'ISL_TRANSLATE':
      handlePlanRequest(message).then(sendResponse);
      return true;

    case 'ISL_HEALTH':
      handleHealthCheck(message.apiBase).then(sendResponse);
      return true;

    case 'ISL_STUDIO_HEALTH':
      handleStudioCheck(message.studioUrl).then(sendResponse);
      return true;

    case 'ISL_GET_DEFAULTS':
      sendResponse({ ok: true, defaults: DEFAULT_SETTINGS });
      return false;

    default:
      return false;
  }
});

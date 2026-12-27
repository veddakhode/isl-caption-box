/**
 * ISL Caption Box — Popup Controller
 * MIT License — Copyright (c) 2026 isl-caption-box contributors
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

const els = {
  toggleEnabled: document.getElementById('toggleEnabled'),
  toggleNmm: document.getElementById('toggleNmm'),
  toggleAvatar: document.getElementById('toggleAvatar'),
  toggleApi: document.getElementById('toggleApi'),
  apiBase: document.getElementById('apiBase'),
  studioUrl: document.getElementById('studioUrl'),
  sizeButtons: Array.from(document.querySelectorAll('.seg-btn[data-size]')),
  healthDot: document.getElementById('healthDot'),
  healthText: document.getElementById('healthText'),
  btnCheckHealth: document.getElementById('btnCheckHealth'),
  btnResetPos: document.getElementById('btnResetPos'),
  btnDocsToggle: document.getElementById('btnDocsToggle'),
  docsPanel: document.getElementById('docsPanel'),
};

function normalizeHttpUrl(raw, fallback) {
  try {
    const u = new URL(String(raw || fallback).trim());
    if (u.protocol !== 'http:' && u.protocol !== 'https:') {
      return fallback;
    }
    return u.toString();
  } catch {
    return fallback;
  }
}

function normalizeApiBase(raw) {
  return normalizeHttpUrl(raw, DEFAULT_SETTINGS.apiBase).replace(/\/+$/, '').replace(/\/api(?:\/.*)?$/, '');
}

async function saveSettings(patch) {
  try {
    await chrome.storage.sync.set(patch);
  } catch {
    // Ignore transient storage errors.
  }
}

function setSizeUi(size) {
  const active = ['S', 'M', 'L'].includes(size) ? size : 'M';
  for (const btn of els.sizeButtons) {
    btn.setAttribute('aria-pressed', btn.dataset.size === active ? 'true' : 'false');
  }
}

function setHealthUi(state, text) {
  els.healthDot.dataset.state = state;
  els.healthText.textContent = text;
  els.healthText.title = text;
}

async function checkApiHealth() {
  if (!els.toggleApi.checked) {
    setHealthUi('disabled', 'API off — using built-in offline engine');
    return;
  }
  const base = normalizeApiBase(els.apiBase.value);
  setHealthUi('checking', `Checking ${base}/api/health…`);
  try {
    const res = await chrome.runtime.sendMessage({ action: 'ISL_HEALTH', apiBase: base });
    if (res && res.ok) {
      const neural = Boolean(res.data && res.data.translation_neural_available);
      const entries = res.data && typeof res.data.lexicon_entries === 'number' ? res.data.lexicon_entries : 0;
      const modeLabel = neural ? 'Online · IndicTrans2 ready' : 'Online · heuristic fallback';
      setHealthUi('online', `${modeLabel} (${entries} signs, ${res.latencyMs}ms)`);
    } else {
      const reason = (res && res.error) || 'Offline';
      setHealthUi('offline', `${reason} — offline fallback active`);
    }
  } catch {
    setHealthUi('offline', 'Offline — built-in fallback active');
  }
}

function applySettingsToUi(settings) {
  els.toggleEnabled.checked = settings.enabled !== false;
  els.toggleNmm.checked = settings.showNmm !== false;
  els.toggleAvatar.checked = Boolean(settings.showAvatarFrame);
  els.toggleApi.checked = settings.useApi !== false;
  els.apiBase.value = settings.apiBase || DEFAULT_SETTINGS.apiBase;
  els.studioUrl.value = settings.studioUrl || DEFAULT_SETTINGS.studioUrl;
  setSizeUi(settings.size || DEFAULT_SETTINGS.size);
}

async function init() {
  let stored = {};
  try {
    stored = await chrome.storage.sync.get(Object.keys(DEFAULT_SETTINGS));
  } catch {
    stored = {};
  }
  const settings = { ...DEFAULT_SETTINGS, ...stored };
  applySettingsToUi(settings);
  void checkApiHealth();

  els.toggleEnabled.addEventListener('change', () => {
    void saveSettings({ enabled: els.toggleEnabled.checked });
  });

  els.toggleNmm.addEventListener('change', () => {
    void saveSettings({ showNmm: els.toggleNmm.checked });
  });

  els.toggleAvatar.addEventListener('change', () => {
    void saveSettings({ showAvatarFrame: els.toggleAvatar.checked });
  });

  els.toggleApi.addEventListener('change', () => {
    void saveSettings({ useApi: els.toggleApi.checked }).then(() => checkApiHealth());
  });

  for (const btn of els.sizeButtons) {
    btn.addEventListener('click', () => {
      const next = btn.dataset.size || 'M';
      setSizeUi(next);
      void saveSettings({ size: next });
    });
  }

  let apiSaveTimer = null;
  const commitApiBase = () => {
    const normalized = normalizeApiBase(els.apiBase.value);
    els.apiBase.value = normalized;
    void saveSettings({ apiBase: normalized }).then(() => checkApiHealth());
  };
  els.apiBase.addEventListener('change', commitApiBase);
  els.apiBase.addEventListener('input', () => {
    if (apiSaveTimer) clearTimeout(apiSaveTimer);
    apiSaveTimer = setTimeout(commitApiBase, 650);
  });

  els.studioUrl.addEventListener('change', () => {
    const normalized = normalizeHttpUrl(els.studioUrl.value, DEFAULT_SETTINGS.studioUrl);
    els.studioUrl.value = normalized;
    void saveSettings({ studioUrl: normalized });
  });

  els.btnCheckHealth.addEventListener('click', () => {
    void checkApiHealth();
  });

  els.btnResetPos.addEventListener('click', () => {
    void saveSettings({ position: null });
    els.btnResetPos.textContent = 'Position Reset';
    setTimeout(() => {
      els.btnResetPos.textContent = 'Reset Position';
    }, 1200);
  });

  els.btnDocsToggle.addEventListener('click', () => {
    const willOpen = els.docsPanel.hidden;
    els.docsPanel.hidden = !willOpen;
    els.btnDocsToggle.textContent = willOpen ? 'Hide Help' : 'Load Unpacked Help';
  });
}

void init();

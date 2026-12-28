/** Popup settings: display preferences only sync; caption consent is per-device. */
'use strict';
const P = globalThis.ISL_EXTENSION_PRIVACY;
const els = {
  toggleEnabled: document.getElementById('toggleEnabled'),
  toggleApi: document.getElementById('toggleApi'),
  apiBase: document.getElementById('apiBase'),
  sizeButtons: Array.from(document.querySelectorAll('.seg-btn[data-size]')),
  healthDot: document.getElementById('healthDot'),
  healthText: document.getElementById('healthText'),
  btnCheckHealth: document.getElementById('btnCheckHealth'),
  btnResetPos: document.getElementById('btnResetPos'),
  btnDocsToggle: document.getElementById('btnDocsToggle'),
  docsPanel: document.getElementById('docsPanel'),
};
let healthEpoch = 0;

function setHealthUi(state, text) {
  els.healthDot.dataset.state = state;
  els.healthText.textContent = text;
  els.healthText.title = text;
}
function setSizeUi(size) {
  for (const btn of els.sizeButtons) btn.setAttribute('aria-pressed', btn.dataset.size === size ? 'true' : 'false');
}
async function saveDisplay(patch) {
  try { await chrome.storage.sync.set(patch); } catch { /* display preferences optional */ }
}
async function saveNetwork(settings) {
  try { await chrome.storage.local.set(settings); return true; }
  catch {
    // Do not tell the user local transmission is off when a revoke failed.
    try {
      const actual = P.networkSettings(await chrome.storage.local.get(Object.keys(P.NETWORK_DEFAULTS)));
      els.toggleApi.checked = actual.apiOptInV1;
    } catch { /* cannot verify the previous preference */ }
    setHealthUi('offline', 'Preference was not saved. Translation may still be on; disable the extension to stop until saving works.');
    return false;
  }
}

async function checkApiHealth() {
  const epoch = ++healthEpoch;
  if (!els.toggleApi.checked) {
    setHealthUi('disabled', 'Local translation off; no captions sent.');
    return;
  }
  const base = P.apiBase(els.apiBase.value);
  if (!base) {
    setHealthUi('offline', 'Only exact localhost:8000 or 127.0.0.1:8000 is permitted.');
    return;
  }
  setHealthUi('checking', 'Checking local API…');
  try {
    const reply = await chrome.runtime.sendMessage({ action: 'ISL_HEALTH' });
    if (epoch !== healthEpoch || !els.toggleApi.checked) return;
    if (reply?.ok) setHealthUi('online', reply.neural ? 'Local API online; neural translation available.' : 'Local API online; text fallback may be used.');
    else setHealthUi('offline', 'Local API unavailable; source captions remain.');
  } catch {
    if (epoch === healthEpoch) setHealthUi('offline', 'Local API unavailable; source captions remain.');
  }
}

async function init() {
  let display = { ...P.DISPLAY_DEFAULTS };
  let network = { ...P.NETWORK_DEFAULTS };
  try {
    display = { ...display, ...await chrome.storage.sync.get(Object.keys(P.DISPLAY_DEFAULTS)) };
    network = P.networkSettings(await chrome.storage.local.get(Object.keys(P.NETWORK_DEFAULTS)));
  } catch { /* reset to safe defaults */ }
  els.toggleEnabled.checked = display.enabled !== false;
  els.toggleApi.checked = network.apiOptInV1;
  els.apiBase.value = network.apiBase;
  setSizeUi(['S', 'M', 'L'].includes(display.size) ? display.size : 'M');
  // No automatic network probe before explicit opt-in.
  void checkApiHealth();

  els.toggleEnabled.addEventListener('change', () => {
    void saveDisplay({ enabled: els.toggleEnabled.checked });
  });
  els.toggleApi.addEventListener('change', async () => {
    ++healthEpoch;
    const base = P.apiBase(els.apiBase.value);
    const optedIn = els.toggleApi.checked && Boolean(base);
    els.toggleApi.checked = optedIn;
    if (!await saveNetwork({ apiBase: base || P.API_DEFAULT, apiOptInV1: optedIn })) return;
    if (!base) setHealthUi('offline', 'Address rejected. Enter an exact local API origin before enabling.');
    else void checkApiHealth();
  });
  // Changing the endpoint revokes the previous opt-in. Do not store invalid
  // URLs (which may contain credentials). Require another explicit checkbox.
  els.apiBase.addEventListener('input', () => {
    if (!els.toggleApi.checked) return;
    ++healthEpoch;
    els.toggleApi.checked = false;
    void saveNetwork({ apiOptInV1: false }).then(saved => {
      if (saved) setHealthUi('disabled', 'API address editing; local translation off.');
    });
  });
  els.apiBase.addEventListener('change', async () => {
    ++healthEpoch;
    els.toggleApi.checked = false;
    const base = P.apiBase(els.apiBase.value);
    if (!await saveNetwork({ apiBase: base || P.API_DEFAULT, apiOptInV1: false })) return;
    els.apiBase.value = base || P.API_DEFAULT;
    setHealthUi(base ? 'disabled' : 'offline', base
      ? 'API address saved. Enable translation explicitly to send captions.'
      : 'Address rejected. Local API translation remains off.');
  });
  for (const btn of els.sizeButtons) btn.addEventListener('click', () => {
    const size = btn.dataset.size || 'M'; setSizeUi(size); void saveDisplay({ size });
  });
  els.btnCheckHealth.addEventListener('click', () => { void checkApiHealth(); });
  els.btnResetPos.addEventListener('click', () => {
    void saveDisplay({ position: null });
    els.btnResetPos.textContent = 'Position Reset';
    setTimeout(() => { els.btnResetPos.textContent = 'Reset Position'; }, 1200);
  });
  els.btnDocsToggle.addEventListener('click', () => {
    const willOpen = els.docsPanel.hidden;
    els.docsPanel.hidden = !willOpen;
    els.btnDocsToggle.textContent = willOpen ? 'Hide Help' : 'Load Unpacked Help';
  });
}
void init();

/** Shared fail-closed rules for extension-owned contexts (never page scripts). */
'use strict';
(() => {
  const API_DEFAULT = 'http://127.0.0.1:8000';
  const API_ORIGINS = new Set([API_DEFAULT, 'http://localhost:8000']);
  const STUDIO_ORIGINS = new Set(['http://127.0.0.1:5173', 'http://localhost:5173']);
  const DISPLAY_DEFAULTS = Object.freeze({ enabled: true, size: 'M', position: null });
  const NETWORK_DEFAULTS = Object.freeze({ apiOptInV1: false, apiBase: API_DEFAULT });
  const LEGACY_KEYS = Object.freeze(['useApi', 'apiBase', 'studioUrl', 'showAvatarFrame', 'showNmm']);
  const MAX_CAPTION_CHARS = 2000;

  function exactLoopback(raw, origins) {
    if (typeof raw !== 'string' || raw.length > 128) return null;
    try {
      const url = new URL(raw.trim());
      if (!origins.has(url.origin) || url.username || url.password ||
          url.pathname !== '/' || url.search || url.hash) return null;
      // URL parsers normalize empty query/fragment and encoded path components.
      // Accept only an exact documented endpoint, with optional trailing slash.
      const input = raw.trim();
      if (input !== url.origin && input !== url.origin + '/') return null;
      return url.origin;
    } catch { return null; }
  }
  const apiBase = raw => exactLoopback(raw, API_ORIGINS);
  const studioBase = raw => exactLoopback(raw, STUDIO_ORIGINS);
  function networkSettings(raw = {}) {
    const base = apiBase(raw.apiBase);
    return { apiBase: base || API_DEFAULT, apiOptInV1: Boolean(base && raw.apiOptInV1 === true) };
  }
  function isYouTubeTopSender(sender, extensionId) {
    if (sender?.id !== extensionId || sender.frameId !== 0 ||
        !Number.isSafeInteger(sender.tab?.id) || sender.tab.id < 0 || typeof sender.url !== 'string') return false;
    try {
      const url = new URL(sender.url);
      return !url.username && !url.password && (sender.origin === undefined || sender.origin === url.origin) &&
        (url.origin === 'https://www.youtube.com' || url.origin === 'https://m.youtube.com');
    } catch { return false; }
  }
  function isPopupSender(sender, extensionId, popupUrl) {
    return sender?.id === extensionId && sender.url === popupUrl && !sender.tab;
  }
  globalThis.ISL_EXTENSION_PRIVACY = Object.freeze({
    API_DEFAULT, DISPLAY_DEFAULTS, NETWORK_DEFAULTS, LEGACY_KEYS, MAX_CAPTION_CHARS,
    apiBase, studioBase, networkSettings, isYouTubeTopSender, isPopupSender,
  });
})();

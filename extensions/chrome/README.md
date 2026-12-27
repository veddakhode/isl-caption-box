# ISL Caption Box — Chrome / Chromium Extension (MV3)

An **MIT-licensed** Manifest V3 browser extension that overlays a floating, draggable, resizable **Indian Sign Language (ISL) gloss + Non-Manual Marker (NMM)** Picture-in-Picture caption box on **YouTube** (live & VOD) and HTML5 `<video>` `<track>` captions.

## Features

- **YouTube + HTML5 caption capture:** Watches `.ytp-caption-segment` via `MutationObserver` (with SPA navigation handling on `yt-navigate-finish`) and HTML5 `<video>` `<track>` `cuechange` listeners, deduplicating rolling YouTube auto-captions using word-level suffix-prefix overlap.
- **Standalone offline mode:** Built-in Unicode script detector covering 11+ Indic script blocks across India's 22 scheduled languages + English, plus a rule-based English → ISL `[TIME]+[TOPIC]+S+O+V+[NEG/WH]` reorderer and NMM tagger (`topic`, `yn_question`, `wh_question`, `negation`).
- **Live Pipeline API mode (default ON, 2s timeout fallback):** Relays captions through the MV3 background service worker to lightweight `POST http://127.0.0.1:8000/api/translate` (no heavy 30 fps frame array), automatically falling back to `POST http://127.0.0.1:8000/api/plan` (`CaptionPlan v1.0.0`) on HTTP `404`/`405` for older backends. Avoids mixed-content / CORS failures on HTTPS YouTube pages, transparently displays backend badges (`indictrans2`, `identity_en`, `heuristic_fallback`, or `offline_ext`), and falls back seamlessly when the local server is offline.
- **Floating PiP controls:** Dark translucent matte overlay (`#0B0F14` @ 90%, `#F4F1EA` text, `#2DD4BF` active gloss pill, `#F59E0B` amber fallback notices), drag-to-move, corner resize grip, `S`/`M`/`L` presets, minimize pill, NMM badge toggle, fullscreen-safe player mounting on YouTube, and synced preferences via `chrome.storage.sync`.
- **Optional 3D Signer iframe drawer:** Toggleable drawer targeting `http://127.0.0.1:5173/?export=1` with live reachability check, clear offline fallback instructions, and origin-scoped `window.postMessage` caption sync events (`ISL_CAPTION_UPDATE`).

## Load Unpacked (Chrome / Edge / Brave / Chromium)

1. Open `chrome://extensions` (or `edge://extensions` / `brave://extensions`).
2. Toggle **Developer mode** ON (top-right corner).
3. Click **Load unpacked**.
4. Select this directory:
   ```text
   extensions/chrome
   ```
5. Open a YouTube video and turn on captions (**CC**). The floating **ISL** caption box appears inside the player. Click the toolbar icon to adjust size, NMM badges, API URL/health check, or the 3D Avatar drawer.

## Optional Local Services

Offline English ISL glossing and Indic script detection work **out of the box with zero servers running**. For full capabilities:

1. **22-Language Python Pipeline API (`POST /api/translate`, `POST /api/plan` fallback, `GET /api/health`):**

   Run directly from the repository `.venv` (already set up with `.[api]`):
   ```powershell
   # Windows (from repo root)
   packages\pipeline\.venv\Scripts\isl-caption.exe serve --port 8000
   ```
   ```bash
   # macOS / Linux (from repo root)
   packages/pipeline/.venv/bin/isl-caption serve --port 8000
   ```

   Or install from scratch:
   ```bash
   cd packages/pipeline
   pip install -e ".[api]"
   # Optional neural pivot translation (all 22 scheduled Indic languages):
   # pip install -e ".[indic]"
   isl-caption serve --port 8000
   ```
   Click the extension toolbar icon and hit **Check** to confirm `GET /api/health` turns teal.

   > **Note on API endpoints:** The FastAPI service (`packages/pipeline/isl_caption/api.py`) exposes `POST /api/translate` (returning `cues`, `gloss_tokens`, `nmm_markers`, `source_language`, `source_language_label`, `translation_backend`, and `warnings` without 30 fps frame arrays), plus `POST /api/plan`, `POST /api/stream-chunk`, `GET /api/languages`, `GET /api/lexicon`, and `GET /api/lexicon/{gloss}`. The background worker (`background.js`) prefers `POST /api/translate` and automatically falls back to `POST /api/plan` if a backend returns HTTP `404` or `405`.

2. **3D Signer Studio Drawer (`apps/web`):**
   ```bash
   cd apps/web
   npm install
   npm run dev
   ```
   This serves the studio at `http://127.0.0.1:5173`. `apps/web/src/App.tsx` handles both `window.__ISL_EXPORT_API__` (for Playwright `?export=1` frame-exact capture) and origin-scoped inbound `ISL_CAPTION_UPDATE` `postMessage` payloads from the extension's iframe drawer.

## Privacy & Permissions

- **`storage`**: Persists your overlay preferences (`enabled`, `useApi`, `apiBase`, `studioUrl`, `size`, `showAvatarFrame`, `showNmm`, `position`) in `chrome.storage.sync`.
- **`activeTab`**: Standard minimal extension permission; no browsing history or `tabs` spying.
- **`host_permissions`**: Strictly scoped to local loopback servers (`127.0.0.1` / `localhost` on ports `8000` and `5173`).
- **`content_scripts`**: Strictly scoped to `https://www.youtube.com/*` and `https://m.youtube.com/*` by default (`optional_host_permissions: ["<all_urls>"]` is declared for future opt-in sites without broad default access).
- **Zero telemetry / zero external cloud calls:** Captions never leave your machine except to your configured local Pipeline API URL. All rendered caption/gloss text uses DOM `textContent` (never `innerHTML`).

## Verification

```bash
node --check background.js
node --check content.js
node --check popup.js
node -e "JSON.parse(require('fs').readFileSync('manifest.json', 'utf8')); console.log('manifest.json OK')"
```

## License

MIT License — see the repository root [`LICENSE`](../../LICENSE).

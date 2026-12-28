# SignSaath — Chrome / Chromium Extension (MV3)

This local prototype overlays the **visible source captions** of YouTube videos as a draggable, resizable text caption box. Optional English text translation is available through the local Pipeline API only after explicit opt-in. It does not interpret audio, download videos, or provide validated ISL signing.

The previous experimental 3D iframe drawer is **disabled**. It used a heuristic re-planning path that was not an authoritative captured-pose preview. A secure session-owned captured-pose bridge and actual renderer readiness verification are required before re-enabling it. Offline text remains useful without any server.

## Load unpacked (local developer test)

1. Open `chrome://extensions` (or your Chromium-based browser's extensions page).
2. Enable **Developer mode** and choose **Load unpacked**.
3. Select `extensions/chrome`.
4. Open a YouTube video and enable the player's CC. The overlay uses visible caption DOM text and shown text tracks on the already-injected YouTube page.
5. Reload any already-open YouTube pages after updating the unpacked extension, to discard legacy injected code and overlays.
6. The toolbar popup provides display size, reset-position and an optional local text-translation switch. The switch is off by default, including upgrades from the legacy default-on version.

Automatic injection is restricted to `https://www.youtube.com/*` and `https://m.youtube.com/*`. Generic HTML5 track handling is available only on those already-injected pages. This prototype does not claim access to arbitrary streaming services or other sites.

## Optional local English translation

Start the local Pipeline API, e.g.:

```bash
cd packages/pipeline
pip install -e ".[api]"
isl-caption serve --port 8000
```

The API must explicitly allow the installed extension's exact origin if browser cross-origin requests require it. Configure `ISL_ALLOWED_ORIGINS=chrome-extension://<your-installed-extension-id>` for the local API process. Do not use a wildcard or broadly allow unrelated sites.

The only allowed addresses are `http://127.0.0.1:8000` and `http://localhost:8000`. Select the local address in the toolbar popup and explicitly enable **Send visible captions to local API**. Changing the address revokes the opt-in; enabling remains a separate action. No third-party endpoint, URL credential, URL query/fragment, custom path, redirect or cookie transmission is allowed. The local request uses bounded text and response sizes, a 2-second timeout and no-store fetches. It requests only `POST /api/translate` (text output, not pose frames), checks the returned caption correspondence, keeps source text intact, and never substitutes the source as a fabricated English translation. Missing, partial or uncertain translation remains source-caption-only. Heuristic/mixed English output is explicitly marked as an unvalidated text preview. Local API warning presence is shown as a safe generic limitation rather than echoing raw diagnostics from older servers.

The content script cancels stale translation work on new visible captions, CC removal, seek, pause, video end, navigation, disable, and network setting changes. Repeated unchanged DOM snapshots are not retranslated; punctuation-only visible changes remain visible. No final-utterance inference, avatar queue, microphone or real-time signing claim is made.

## Privacy & permissions

- `storage`: display preferences (enabled/size/position) may sync; local API address and explicit translation opt-in are saved only in device-local extension storage. Legacy synced network settings are removed during migration. Captions are not stored or synced by the extension.
- Host permissions: only the two documented loopback API origins on port 8000. No `activeTab`, `<all_urls>`, optional broad hosts, arbitrary website injection, or local Studio network permission while the avatar bridge is disabled.
- The background relay checks the extension ID, exact YouTube origin, top-frame and tab identity for caption actions; popup-only requests may check local API health. Unsupported actions cause no network access.
- No iframe is created; no caption, sign pose, or session capability is sent through page `postMessage`, URLs or remote services. Text uses DOM `textContent` rather than HTML injection. When local translation is off or unavailable, visible source captions remain local to the page.

The permission model and synthetic harness do not establish an actual installed extension on real YouTube, native-signer comprehension, production readiness, or compatibility with every YouTube layout. Real-browser extension verification and Deaf-led feedback remain separate gates.

## Verification

```bash
node --check extensions/chrome/privacy.js
node --check extensions/chrome/background.js
node --check extensions/chrome/content.js
node --check extensions/chrome/popup.js
node extensions/chrome/tests/test_privacy.mjs
```

The local synthetic DOM browser test uses Playwright installed in `apps/web`, a synthetic routed YouTube page and mocked Chrome messaging; it does not contact real YouTube or install the extension. Run from repository root:

```bash
node extensions/chrome/tests/test_content_browser.mjs
```

Use `CHROMIUM_PATH` for an existing local browser binary if needed. An additional optional loopback test uses the real API, with model auto-download disabled and exact synthetic origin `chrome-extension://fixture-extension` configured:
```bash
node extensions/chrome/tests/test_loopback_api.mjs
```
That test uses a synthetic extension-origin header, not an actual loaded extension.

## License

MIT License — see the repository root [LICENSE](../../LICENSE).

### Installed production-manifest synthetic gate

`node extensions/chrome/tests/test_production_installed.mjs` loads the unchanged `extensions/chrome/manifest.json` in a disposable full Chromium MV3 profile, routes exact synthetic YouTube-like pages locally and uses a temporary test-only HTTP server bound to `127.0.0.1:8000` (fails if the port is occupied). This gate is separate from mock/VM checks and B0/B1 proof-only manifests. It does not install anything into a user's Chrome profile or visit real YouTube. The actual extension-owned popup document is opened as a tab to exercise its real preferences UI and storage; this is intentionally **not** a real toolbar action popup, and the tab must be rejected for worker popup-only health access. Tests verify source-only default, explicit device-local opt-in, authorized top-frame relay, no extra routes/credentials, bounded malformed/oversized/redirect responses, stale/cancellation and worker restart, separate tabs, no avatar or sign transport. Local full Chromium installation is required; an unavailable browser is a blocker, not a pass or a substitution by headless-shell/VM tests. The CI job independently runs this same installed gate. Successful execution would still not establish real YouTube compatibility, actual toolbar health, or validated ISL signing.

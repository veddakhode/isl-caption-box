# Private B1 authoritative transport fixture (not production)

B0 proved installed runtime port trust. B1 adds an isolated, opt-in test fixture. Its generated manifest is never used by the production extension. The real extension remains captions/text-only. No user YouTube videos, audio, media API, avatar renderer or signing playback is accessed. The only permitted source strings are fixed test cases "Second." and "Qzxwv."; an actual trusted click in the exact locally routed fixture is required. No page-provided text, gloss or pose commands are accepted.

## Security contract

- B0's exact sender ID/origin/tab/frame/document and actual selected iframe correlation are reused. Window messaging carries only the public readiness correlation, never captions, plans or capabilities. The selected viewer receives a bounded plan via its internal extension runtime port only. Copied frames, hostile sibling/window messages, arbitrary source or sequence fields have no authority.
- The worker alone creates and holds an ephemeral server-issued session credential in memory. It posts only to the literal `http://127.0.0.1:8000` stream session/chunk/plan endpoints; credentials/referrer/cache/redirects are disabled. The local fixture API requires the exact actual extension Origin, not a wildcard. No URL, DOM, logs, sync/local storage or viewer message includes the session token. The backend session is allowed to expire after reset; there is no public release or auth claim.
- One in-flight final fixture operation at a time, max eight operations per selected session, exact echoed session/generation/index/source and English text plus fixed English language tag/label/backend, 15fps, max 30 seconds, max 2 MiB plan response, an 8-second cancellation deadline, no automatic retry for uncertain finalization. The authoritative cue is selected only by emitted generation/index, not caller gloss. Worker validates the full plan using the existing shared CaptionPlan parser and verifies exact source/timing/tokens/captured-only provenance. It projects only known fields and fixed warnings, then viewer repeats structural and captured-only validation.
- Unknown fixture text must yield text-only and clear prior in-memory plan. Reset, navigation, frame/port disconnect, worker restart, mismatch, timeout or unavailable API abort/clear; no stale replay. Exact fixture URL is rechecked before selection, sample and worker response, plus a 100ms active watchdog for silent same-document navigation; the timer is a bounded polling check, not an immediate navigation event guarantee.
- Generated synthetic neutral sample is labeled fixture-only; it is not evidence of correct sign motion. For a separately authorized existing local manifest, the same private harness can exercise a real SECOND capture without copying sample bytes. Neither test is a native-signer validation.

## Reproducible tests

Use the existing app web dependencies and full Playwright Chromium:
```bash
(cd apps/web && npm ci && npm install --no-save --package-lock=false playwright && npx playwright install --with-deps chromium)
python -m pip install -e 'packages/pipeline[api]'
node extensions/chrome/bridge-test/test-registry.mjs
node extensions/chrome/bridge-test/test-transport.mjs
node extensions/chrome/bridge-test/test-installed.mjs
```

The latter creates a temporary unpacked extension plus isolated profile; exact synthetic YouTube fixture routed locally, other requests aborted except the three exact loopback stream endpoints. It starts a disposable local API bound to port 8000 after learning the actual extension origin; origin is strictly required by the fixture. A process already using port 8000 is a blocker, not an instruction to use or terminate it. No production manifest or storage is changed.

For already-authorized local capture only, set `ISL_B1_LOCAL_MANIFEST` to its existing manifest path (and `ISL_B1_PYTHON` to a Python interpreter with API and pose extras). CI never sets that variable or hydrates private capture data; it generates synthetic neutral positions in a temporary directory. The actual installed-browser result is a distinct gate from the Node/HTTP proof. A failure must not be silently waived; production remains disabled pending separate renderer, source finalization and accessibility review.

When the real browser gate fails, it reports only bounded fixed worker stage codes, fixture request endpoint/method and an origin verdict (exact/missing/opaque/different), and a UI state. This diagnostic never prints origin values, raw exceptions or response/request payloads, captions, plans, or session credentials, and does not change the exact-origin gate.

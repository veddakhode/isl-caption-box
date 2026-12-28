# Private B0 extension bridge trust proof (not a feature)

This isolated source folder is not referenced by the production extension manifest. Build only for a temporary local test profile; it does **not** enable the 3D avatar, access an API, carry captions/signs/poses, request media permissions, or transmit session capabilities. The existing text-only extension remains the production source.

The proof builds an extension-owned viewer page and uses internal runtime ports. A top content script is restricted to an exact synthetic YouTube fixture route and marker and requires a trusted click. The service worker verifies the browser-provided extension ID, exact origin and URL, tab, frame and document ID; viewer candidates are provisionally registered to the same tab and correlation instance. A parent-facing readiness message contains only public correlation metadata, checked against the actual iframe's `event.source`, exact extension origin and browser-dispatched `isTrusted` flag (synthetic dispatchEvent can forge source/origin), **not** authorization. The verified isolated top runtime port selects that registered candidate. Copied iframe URLs and page/sibling messages cannot select a viewer. The worker forwards only fixed proof states and bounded sequential numeric ping/ack messages, to one chosen viewer; no arbitrary payloads. Reset, tab removal, navigation and worker lifetime invalidate the ephemeral state. No persistent secrets or external messaging are added.

## Local proof build and tests

From repository root:

```bash
node extensions/chrome/proof/build-proof.mjs /path/to/new/private-proof-directory
node extensions/chrome/proof/test-proof-vm.mjs
```

The output manifest intentionally has **zero permissions and zero host permissions**, a fixture-only runtime guard, and one viewer HTML resource available only to exact YouTube origins. No existing output directory is overwritten. VM tests cover sender/candidate/source checks, copied correlations, unauthorized messages, bounded numeric protocol, tab isolation, reset, and simulated worker restart. They do not prove actual extension installation.

**Required actual installation gate** (not an optional substitute for VM assertions): install full Chromium and Playwright in the existing web test environment, then run:

```bash
node extensions/chrome/proof/test-proof-installed.mjs
```

Use `CHROMIUM_PATH` only for a known full extension-capable local Chromium binary. The test builds temporary unpacked extension and browser profile, routes a synthetic YouTube document locally, aborts other web requests, exercises actual extension service worker and viewer frames, forged page/sibling messages, copied iframe, unrelated tab, trusted ping/ack, reset, real worker termination/reconnect and navigation. It fails if the extension cannot load or the actual worker restart cannot be verified. No public website or installed user extension is involved.

Do not enable any caption/pose transport or production avatar bridge unless the real installed-browser gate passes and the separate authoritative stream-plan integration is reviewed. A successful trust proof would still not establish real microphone/YouTube translation or native-signer quality.

CI runs the same full Playwright Chromium installation as the staging browser suite in an independent, proof-only job. The job does not start Docker, hydrate captures, connect to a backend, or enable the production avatar bridge. A failure keeps the installed-browser trust gate unverified; it is not waived or replaced by the VM tests.

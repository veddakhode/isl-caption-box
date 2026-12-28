# Learn ISL entry route — empty state only

Base PR24 `5a73e0daf91420df4f01df34a7bd3f1099d641c3`. This isolated UI slice adds `/learn` (including `/learn/` and unreleased nested learning paths) and a Studio entry link. It does not publish lessons or use the separately reviewed offline Learn preflight module as a release authorization.

## State
- Recognisable education-first entry with truthful "reviewed lessons are not available yet" information. Free access is planned, not a claim that a current course is released.
- No lesson cards, number of lessons, progress, points, assessments, signer, video, uploaded files, generated sign examples, API calls or learner data collection.
- Two ordinary external links to official ISLRTC course information and dictionary resource page. No iframe, embedding, media download, endorsement or copied curriculum. External links open in a new tab with `noopener noreferrer`.
- Studio remains an experimental separate preview. Direct `/learn` stays the empty learning route even if former player/export/avatar query parameters are present; it does not mount the Studio or educator component. Unknown nested Learn paths are also empty, not guessed lesson routes.
- A future trusted release service must verify rights, consent, Deaf-led native educational review, byte integrity and revocation before any content is available. A successful offline metadata check is not publication authority. See `EXPERIMENTAL_LEARN_ISL_PREFLIGHT.md` when that separate module is integrated.

## Verification
```sh
cd apps/web
npm run build
# With a local running web server and Playwright Chromium installed:
ISL_SMOKE_URL=http://127.0.0.1:8080 node tests/test_learn_empty.mjs
```
Production build and TypeScript pass. Actual Playwright Chromium checks pass at 1366×900, 390×844 and 320×740, direct paths including an unreleased nested path with avatar/export queries, no horizontal overflow, no fetch/API/media/third-party requests, no WebGL/video iframe or export-hook initialization on Learn, correct external links, and Studio navigation into Learn. Existing Docker browser smoke registers this lightweight test. Only the existing local Chromium fallback was used after the system Chromium wrapper lacked its binary; no new browser install. No external links opened, no actual teaching content or rights asserted.

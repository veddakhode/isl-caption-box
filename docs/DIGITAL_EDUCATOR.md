# Digital Educator player foundation

The optional `?view=educator` view follows the approved Digital Educator handoff's warm porcelain, deep teal, ink caption strip and mist-blue signer direction. No visual reference, disputed model or invented lesson footage is bundled. The existing articulated preview rig has educator-only warm matte colors and is labeled honestly. Open it from the Studio header; return to Studio without losing the selected plan or video. Export and extension entry paths take precedence and remain unchanged.

## Included

- Local lesson video stays on device and uses `object-fit: contain`. Upload matching timed captions; the default demo plan is not silently displayed over unrelated video. Open Studio for script, live, avatar and export workflows.
- Desktop 60/40 default; stacked 40/60 video/signer default. Both arrangements have bounded draggable/keyboard separators (horizontal movement on desktop, vertical in stacked mode), 5/10-point steps, presets, non-drag size adjustment and reset. Wide/stacked preferences are saved separately in local storage; no lesson media/captions are stored. Stacks when minimum panel widths cannot be maintained. Signer focus keeps the video media clock/audio running; CC off collapses captions and ISL off releases the signer pane without stopping the shared clock.
- Separate opaque caption strip with size and available English pivot controls; visible explicit CC/ISL states, missing/unverified/failed status, play/pause/replay/seek/speed/mute/volume, local upload and complete-player fullscreen or immersive fallback.
- Educational camera uses 38° vertical field of view, added safety margin and existing all-distal-point guard, expands only if needed during playback, recalculates after layout changes; observed guard projection in browser tests is a geometric QA measure, not complete mesh or linguistic validation.

## Browser QA

Run `npm run build` in `apps/web`. Start local staging (see `deploy/README.md`). In `apps/web` install Playwright locally and Chromium, then `ISL_SMOKE_URL=http://127.0.0.1:4173 node tests/test_educator.mjs`. Set `ISL_TEST_VIDEO` to an authorized local short WebM video fixture of >3 seconds to test the actual media controls; set `ISL_QA_SCREENSHOT_DIR` for private screenshots. The test checks viewport reflow, keyboard split, layout toggles, observed guard projection, default Studio and export precedence. No external media used.

This is a bounded foundation, not final accessibility compliance. Remaining: reviewed avatar, mesh-level signing-envelope coverage on diverse motion, native-signer validation, broader display preference persistence, expanded keyboard shortcut settings and user evaluation, formal multi-script/contrast/assistive-technology checks, hardware performance profiling, and real educational lesson evaluation. No WCAG or ISL accuracy claim.

### Caption plan boundary and lesson association

External API responses and the deterministic export hook validate the v1 shape all
the way to each pose, including finite numbers, bounded channels, cue/token/frame
references, sampling coverage and supported provenance labels. The local preview
accepts at most 300 seconds, 9,001 frames, 600 cues and 16,000 input characters;
oversized or malformed plans are rejected instead of partially loading motion.
Fetched plan JSON is capped at 64 MiB of decoded response bytes before parsing. SRT/VTT timestamps preserve their declared start/end (including whitespace and short cues). Invalid, reversed or oversized timelines are rejected.
Legacy neural-export warnings conservatively relabel affected lexicon tokens as
generated previews. A valid label is not evidence of native-signer verification.

Changing the selected preset, editing the script, switching the API setting,
uploading captions or replacing video invalidates older pending plan requests.
For a local lesson video, a successfully loaded/generated **timed** plan must
belong to the current video selection. Replacing the video clears that association;
plain scripts, demo plans and unrelated live captions do not silently match it.
Attach the matching SRT/VTT after selecting the lesson video. This is an explicit
user association, not automated synchronization or proof that the captions match the speech.

### Lesson eye-height framing

The lesson player alone uses a 38° frontal perspective camera at a fixed
eye-height anchor (built-in eye geometry, mapped VRM eyes when available,
otherwise an explicitly estimated head offset). Studio, live preview and
export keep their existing camera behavior. The fit samples up to 48 actual
discrete plan frames (all frames for a shorter plan); padded supports from
both shoulders/arms/wrists, all distal digits, hips and rotating head bounds
are used rather than a global mesh bounding box. At the actual canvas aspect
the target is at least 8% left/right/bottom and 10% top support clearance.
Aim and eye height remain fixed across playback/seek; the camera may expand
outward if an unsampled/interpolated pose exceeds the fit. A new plan, rig or
viewport aspect recalibrates the profile. Nonfinite/depth/absent required
bone or unfit support geometry suppresses signing and leaves captions visible.

This is a bounded normalized-bone support estimate, not a guarantee of every
mesh vertex, face/finger occlusion, collision or language comprehension.
The actual camera measurements are reported in the local diagnostic state.
Private local VRMs remain optional and require independent rights and
native-signer review; no avatar asset is included in this change.

### Local upload safety limits

A lesson video stays local. The player first checks a recognized container,
maximum 1 GiB, browser-readable metadata and a finite positive video track,
with width/height ≤8,192 and ≤32 Mi pixels per frame. An incompatible or
oversized candidate does not replace the current video or its timed-caption
association. Failed/stale probes and replaced media object URLs are released.
Actual codec support depends on the browser; container recognition alone does
not certify playable video.

The explicit local avatar selection remains a preview, not a license or
native-signer approval. Before GLTFLoader parses a VRM, the self-contained
GLB 2.0 subset requires aligned, complete JSON/BIN chunks, VRM declaration,
bounded buffer/view/accessor and sparse ranges, resource/scene/node reference
counts, decoded accessor and texture budgets, valid supported texture headers
(PNG/JPEG/WebP, each dimension ≤8,192, total ≤64 Mi pixels), and a bounded
acyclic node hierarchy. Models remain limited to 100 MiB with an 8 MiB JSON
chunk, ≤256 MiB estimated decoded accessor bytes, ≤3 million mesh/instance
vertices and ≤12 million indices. Unsupported compressed decoders, external
buffers/textures and trailing chunks are rejected. Local mount fetches are
cancelled when the selection changes and resolved scene resources are disposed
when discarded. These are conservative resource/structure guards for this
preview renderer, not complete glTF validation or a commercial-use assurance.

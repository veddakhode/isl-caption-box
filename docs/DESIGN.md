# `isl-caption-box` — Design Specification (v1.0)

## 1. Goal & Scope
An open-source, commercially permissive (**MIT / Apache-2.0 / CC BY 4.0 only**) monorepo that converts **Hindi, English, and all 22 scheduled Indian languages** (plain script, `.srt`, or `.vtt`) into a synchronized **Indian Sign Language (ISL) caption box** rendered in the browser via **Three.js + `@pixiv/three-vrm`**—with **zero Blender required at runtime** and deterministic **transparent WebM/MOV overlay export** via Playwright + FFmpeg.

## 2. Why No Blender at Runtime
- **Three.js + `@pixiv/three-vrm` (MIT)** provides instant playback, tiny downloads, standardized humanoid bones (including all 15 phalanges per hand), and `VRMExpressionManager` support for VRM 1.0 presets + 52 ARKit blendshapes.
- **Blender** is strictly an optional *one-time offline authoring tool* (e.g. **MPFB2 / MakeHuman** CC0 base meshes + `vrm-addon-for-blender`) to author a bespoke VRM 1.0 avatar with clean knuckle deformation and all 52 ARKit facial blendshapes.
- **2026 Ecosystem Gotchas Avoided:**
  - **Ready Player Me** shut down its public platform/APIs on **Jan 31, 2026** — do not depend on RPM APIs.
  - **Pixiv `AvatarSample_A/B/C`** are *not* CC0 — use `opensourceavatars.com` (CC0 1.0) `.vrm` or original VRoid/MPFB2 assets.
  - **`kalidokit`** is deprecated and tied to legacy MediaPipe Holistic — use `@mediapipe/tasks-vision` (native 52 ARKit blendshapes) + a custom TS normalized-bone quaternion solver (`apps/web/src/retarget.ts`).
  - **In-browser alpha video fails:** `MediaRecorder` and Chromium `WebCodecs` drop VP9 alpha in practice; transparent export uses **Playwright (`omitBackground: true`) + FFmpeg** (`libvpx-vp9 -pix_fmt yuva420p -auto-alt-ref 0`, plus macOS `hevc_videotoolbox -alpha_quality 0.85 -tag:v hvc1` for Safari/iOS).
  - **VRM 0.x vs 1.0:** Always call `VRMUtils.rotateVRM0(vrm)` on legacy VRM 0.x models and always write quaternions to `vrm.humanoid.getNormalizedBoneNode(name)` (raw bones get overwritten on `vrm.update(dt)`).

## 3. Multilingual Pipeline (v1 vs v2)
```
Input (script / .srt / .vtt; optional AI4Bharat/Chitralekha ASR upstream)
  -> Language ID: AI4Bharat/IndicLID (MIT, ungated; Unicode script fallback offline)
  -> Pivot MT: ai4bharat/indictrans2-indic-en-dist-200M (MIT, CTranslate2 INT8 ~1.5 GB RAM)
  -> Rule-Based ISL Gloss + NMM Reorderer:
       [TIME] + [TOPIC] + Subject + Object + Verb/Predicate + [NEG / WH]
       + Non-Manual Markers (yn_question, wh_question, negation, topic)
  -> Lexicon / Pose Stitcher:
       1) Local CC BY 4.0 `.pose` lexicon (INCLUDE / ISL-CSLTR / custom studio capture)
       2) Clean 36-symbol two-handed ISL fingerspelling (A-Z, 0-9) when commissioned/imported
       3) Transparently labeled procedural baseline keyframes (v1 out-of-the-box preview only)
  -> Shared `CaptionPlan` JSON (schema v1.0.0)
  -> `apps/web` (`Three.js` + `@pixiv/three-vrm`, `requestVideoFrameCallback` live sync)
  -> `scripts/export_overlay.mjs` (Playwright `omitBackground: true` + FFmpeg VP9-alpha `.webm` / HEVC-alpha `.mov`)
```

> **Honest Accuracy Boundary:** v1 ships the full software architecture, Indic language detection/translation adapters, rule-based ISL SOV + NMM grammar reorderer, timing-aligned cue scheduler, `.pose` loader/importer, articulated 3D preview signer + VRM retargeter, and deterministic alpha-video exporter. It does **not** claim to include trained neural text-to-sign weights or verified native Deaf-signer motion clips in-repo; those plug directly into `data/lexicon/` via `scripts/import_include_poses.py` (CC BY 4.0) or custom studio captures.

## 4. Shared `CaptionPlan` JSON Contract (`version: "1.0.0"`)
Consumed identically by `packages/pipeline` (Python) and `apps/web` (TypeScript):
- `version`: `"1.0.0"`
- `source_language`: BCP/Flores tag (e.g. `"eng_Latn"`, `"hin_Deva"`, `"tam_Taml"`, `"ben_Beng"`, ...)
- `source_language_label`: human-readable name
- `translation_backend`: `"indictrans2" | "identity_en" | "heuristic_fallback" | "passthrough_demo"`
- `fps`: integer (default `30`)
- `duration_sec`: float
- `cues`: `Array<Cue>` where each `Cue` has:
  - `id`: string, `index`: int (1-based), `start_sec`: float, `end_sec`: float
  - `source_text`: string, `english_text`: string
  - `gloss_tokens`: `Array<{ gloss, token_type, source_word, start_sec, end_sec, pose_source, nmm }>`
    - `token_type`: `"time" | "topic" | "sign" | "fingerspell" | "wh" | "neg"`
    - `pose_source`: `"lexicon" | "procedural_baseline" | "fingerspell_placeholder"`
    - `nmm`: `"neutral" | "topic" | "yn_question" | "wh_question" | "negation"`
  - `nmm_markers`: `Array<"neutral" | "topic" | "yn_question" | "wh_question" | "negation">`
- `frames`: `Array<{ t, cue_id, active_gloss, active_token_type, pose }>`
  - `pose.upper_body`: Euler XYZ radians for `spine`, `neck`, `head`, `left_shoulder`, `left_elbow`, `left_wrist`, `right_shoulder`, `right_elbow`, `right_wrist`
  - `pose.left_hand_curls` / `pose.right_hand_curls`: `[thumb, index, middle, ring, pinky]` normalized `0..1`
  - `pose.left_hand_spread` / `pose.right_hand_spread`: float `0..1`
  - `pose.left_wrist_rot` / `pose.right_wrist_rot`: optional additional XYZ radians; exact equality with the corresponding `upper_body` wrist is reserved for legacy mirrored values and applied once. New producers store the full wrist rotation in `upper_body` and a zero additional offset. Distinct legacy offsets remain additive; explicit equal offsets can be represented by a summed primary rotation and zero offset.
  - `pose.left_hand_landmarks` / `pose.right_hand_landmarks`: optional `21 x [x, y, z]` MediaPipe coordinates (takes priority over scalar curls when present!)
  - `pose.face`: `{ brow_raise, brow_furrow, blink, mouth_open, mouth_smile, head_nod, head_shake }` (`0..1`, `head_nod`/`head_shake` `-1..1`)
- `warnings`: `Array<string>` (explicitly flags fallbacks or missing lexicon/MT assets)

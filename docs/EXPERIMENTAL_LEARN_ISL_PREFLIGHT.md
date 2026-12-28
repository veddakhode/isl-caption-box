# Learn ISL — optional offline content preflight (v1)

Originally developed on PR22 `3cafd343caf7c0e5b091298fdebbab003806aa09`; rebased onto exact PR24 `5a73e0daf91420df4f01df34a7bd3f1099d641c3`. Additive dependency-light governance helper plus synthetic tests. **No lesson catalogue, actual ISL teaching content, source media, rights grants, or approvals are shipped.** No API, UI, lexicon, training, or generated-sign pipeline is changed.

## Education-first source checklist

Official ISLRTC resources are planning/reference sources, not copied lessons or a partnership:
- [Online Basic ISL Course](https://islrtc.nic.in/online-basic-isl-course-in-self-learning-mode/) describes foundational communication, vocabulary, grammar, cultural understanding, use in situations and self-assessment. This is a rationale to ask a Deaf-led educator to define our own original outcomes and exercises, not copy the course or issue its certificate.
- [Diploma in Teaching ISL](https://islrtc.nic.in/dtisl/) describes training Deaf teachers in language teaching, Deaf culture and pedagogy. Require independently verified native Deaf ISL educator leadership and compensate qualified reviewers/creators if engaged through an authorized later process. No contact made.
- [ISLRTC Dictionary and FAQ](https://islrtc.nic.in/faq/) distinguish meanings/context and regional alternatives, and describe Deaf participation. A gloss in a legacy lexicon is not a dictionary equivalence, full sentence, or universal sign.
- The same FAQ Q23 permits teaching/research/technology use subject to restrictions on resale/profiteering and proper acknowledgement. The [general copyright policy](https://islrtc.nic.in/copyright-policy/) requires permission for reproduction. A free entry point into an envisioned commercial product or B2B business is **not automatically noncommercial**, and public access is not participant consent or permission to adapt/redistribute clips. No external footage downloaded; do not embed, copy, train on or publish dictionary videos based merely on free availability. Link to the official page for independent learning if appropriate; seek specific verified rights for actual product use. No legal guarantee.
- [ISLRTC/NCERT educational resources](https://islrtc.nic.in/ncert-books-in-isl/) provide a pointer to official education resources; separate terms must be reviewed before any reuse.

## Content and evidence contract

Three private JSON inputs, plus local capture-byte files in the same private manifest directory. The helper reuses existing versioned `ConsentLedger`. All attestations must derive from independently reviewed, documented evidence; **the tool cannot authenticate a reviewer, infer native signing, verify legal permission, or establish a person's Deaf status.** Never populate synthetic or guessed evidence for real content.

### 1. Manifest (`learn_isl_lesson_v1`)
Exact top-level keys: `schema_version`, `lessons`, `captures`. Empty safe state:
```json
{"schema_version":"learn_isl_lesson_v1","lessons":[],"captures":[]}
```
Lesson fields:
- `lesson_id, revision, review_version, level, title, objectives, context, deaf_culture_notes`. Levels foundation/beginner/intermediate/advanced are internal labels, **not** a recognized certification. Objectives are a nonempty list of reviewable outcomes.
- `vocabulary`: nonempty concept rows `concept_id, meaning, usage_context, variants`; each variant `variant_id, regional_context, capture_id`. Distinguish concept/sense and usage; don't assume one written word corresponds to one sign or one variant suits every region.
- `grammar_examples`: `context, explanation, capture_id` with a recorded human example, not invented English word order/animated signs.
- `practice`: `prompt, accepted_variant_ids, feedback`. References known variants; native educator checks acceptable alternatives, objectives, grammar/non-manual markers (NMM), accessibility, Deaf culture, and feedback. v1 supports lessons with all three sections, not every possible lesson type.

Capture fields: `capture_id, source_kind, source_ref, origin_evidence_id, native_signer_verified, single_signer_verified, media_path, media_sha256, signer_id, consent_version, rights_id, rights_version`.
Require independently reviewed native human recording only (`source_kind=human_signed_recording`), one signer per clip, true origin attestations backed by a protected evidence reference. Multi-person footage, generated/avatar/pose-derived signs and unknown origins **cannot be teaching content in v1**. IDs are private pseudonyms; do not infer identities from videos. Paths are canonical relative .mp4/.webm files under the private root; no remote URLs, symlinks, escapes or fallback. Exact SHA-256 checks occur only if all metadata/evidence checks pass. This verifies byte identity, not media format or signing quality; separately review playable bytes, framing, unobstructed hands, face/NMM, and content. Repeated exact media is blocked; reuse by capture ID is allowed. Do not guess or auto-generate signer/rights IDs.

### 2. Independent rights + pedagogy evidence (`learn_isl_evidence_v1`)
Top-level keys `schema_version, rights, pedagogy_reviews`. Store privately with real signed/reviewed source records, not as self-approved lesson metadata.

Rights record keys: `rights_id, rights_version, capture_id, media_sha256, source_ref, basis, terms_ref, attribution, scope, commercial_permitted, redistribution_permitted, teaching_permitted, evidence_id, status, reviewed_at, expires_at, revoked_at`.
- Exact capture ID, SHA, source ref and rights version must bind. Rights basis must be creator-owned with release, explicit written permission, or reviewed permissive license; documentary terms and attribution references required.
- Conservative single scope `public_product_teaching` plus independently recorded true commercial, redistribution and teaching permissions. The free learning pillar still sits in the planned product. Strict v1 does not implement a separate genuinely nonprofit distribution path. A mismatched, expired, pending, revoked or unreviewed permission blocks the catalogue; any earlier revoked rights for same ID/capture/hash require reconciliation.

Pedagogy record keys: `lesson_id, revision, review_version, lesson_sha256, reviewer_id, reviewer_evidence_id, native_deaf_isl_educator_verified, deaf_led, checks, status, reviewed_at, expires_at, revoked_at`.
- A qualified native Deaf ISL educator's independent evidence is required, with Deaf-led review asserted and all checks true: objectives, concept meaning, grammar/NMM, context, regional variants, Deaf culture, practice/feedback, capture quality.
- `lesson_review_digest(lesson, linked_captures)` canonical SHA binds the exact lesson content including revision/version, all text, variants, practice and all linked capture metadata/byte hashes. Creating a digest grants no approval. An independent reviewer examines those exact lesson/recorded assets and records the corresponding review. Any edit invalidates previous digest. No automatic scoring or approval from generated outputs.
- Both evidence types require status approved, timezone-aware review and expiry timestamps, no revocation. Re-review changed/revoked material rather than assigning a new version to escape revocation. Duplicate version keys denied.

### 3. Existing private ConsentLedger v1
Exact versioned signer records must be active, commercial-permitted, and independently verified for explicit scope `learn_isl_public_product_teaching`. The scope token is a machine-readable representation of actual reviewed participant permission; it is **not** consent by declaration. Existing ML-only scope is insufficient. Earlier signer revocation or ambiguous duplicate version records blocks pending reconciliation. Do not store identities, consent contracts or records in public repos; maintain secure access, revocation tracking, removal propagation and derived material review. Any multi-signer clip needs a future all-participants schema, not a falsely asserted single-signer flag.

## Offline usage and UI contract
From repo root:
```sh
PYTHONPATH=packages/pipeline python -m isl_caption.learn_isl_preflight \
  --manifest /private/learn/manifest.json \
  --evidence /private/learn/review-evidence.json \
  --consent-ledger /private/learn/consent-ledger.json
```
Exit 0 for empty or successful metadata preflight; exit 2 for blocked/error. Reports aggregate safe reason codes/counts, timestamp, input file SHA-256, and number of local artifact checks; no content, paths, signer IDs or reviewer IDs are emitted. Entire v1 catalogue fails closed if any row is blocked. The report itself remains private. This helper is offline only, not a runtime asset-serving permission or security boundary.

| Preflight state | UI learner state | What UI may display |
|---|---|---|
| empty | empty | “Reviewed lessons are not available yet.” |
| blocked | blocked | “Lessons are under review.” No playable signs, lesson claims, study scoring, or sensitive diagnostic detail. |
| metadata_preflight_passed | blocked | Still waiting for independent release approval. No course content shown by this helper. |

`publishable` is **always false** here. A future trusted release service must independently verify real evidence, approve versioned immutable media and lesson bytes, prevent time-of-check/use changes, handle consent/rights/reviewer revocation before access, and safely invalidate cached/previous versions. Do not use this report as authorization for distribution. UI should never substitute generated signs when lesson content is empty/unavailable. Keep learning free at entry as the product decision, but never dilute review/rights for monetization, and clearly separate approved teaching materials from Watch/Live/Create/Integrate experimental outputs.

## Verification
```sh
PYTHONPATH=packages/pipeline python -m pytest -q packages/pipeline/tests/test_learn_isl_preflight.py
```
61 new synthetic test cases + 9 existing governance tests = 70 passed; full pipeline suite 210 passed. Test payloads are invented textual non-media stubs, not playable sign clips, curriculum or evidence. Dependency deprecation warnings only. No Torch, training, real capture processing, source media downloads or external communication.

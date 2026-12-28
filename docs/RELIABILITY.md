# Reliability and honest preview boundaries

This is a prototype caption-planning and avatar-rendering toolkit, not a validated interpreter. A loaded sign capture or successfully trained model does not establish linguistic correctness. Procedural gestures are visual previews only. Never use these outputs instead of qualified human interpretation in high-stakes contexts.

## Behavior

- The planner now opens a local sign's pose file **before** labeling the token `lexicon`. If it is missing or unreadable (including Git LFS pointers or unavailable pose-format support), other captures of that gloss are tried, then a labeled preview or a text-only gap. Load failures are cached for the current manifest lifetime; restart the process after fixing assets.
- Untranslated non-English cues keep their original text but emit no sign tokens. An unsupported gloss is text-only with neutral hand poses. The backwards-compatible `fingerspell_placeholder` schema value does not signify valid ISL fingerspelling. A procedural baseline is explicitly unvalidated. Batch and streaming APIs return warnings; the studio displays live warnings and labels unavailable signs, including in export mode.
- For commercial runtime manifests, a missing or unapproved license is refused rather than guessed. Pose paths must resolve within the manifest directory. Research-only assets require `isl-caption serve --allow-non-commercial` on a separate local research server: an API request on the commercial server cannot enable them.
- `/api/health` distinguishes configured local lexicon entries from those loaded successfully. Neither metric means independently validated signs. Older manifest entries may lack source identity, split and consent evidence; a CC license alone is not a production consent audit.

## Local-service privacy and generated provenance

- Streaming sessions now use unique server-issued bearer tokens. HTTP callers first create a session through `POST /api/stream-session`; WebSocket callers can omit a token on the first valid message and then retain the returned token for reconnect. A socket cannot switch sessions. Tokens expire, and same-session operations cannot run together. Exact trusted host/origin controls and input limits protect the local prototype; **do not expose the service publicly** until account authentication, authorization, rate limits, and a separate privacy review exist. See [streaming API](LEVEL4_STREAMING.md).
- Neural exports use `pose_origin="neural_generated"` with the existing `procedural_baseline` preview enum for older clients. The updated Studio recognizes the optional origin and legacy export warning to label model output as an unvalidated neural preview, never as native capture. Old exported files are not modified. Passing a provenance sidecar is not independent sign-quality or licensing verification.
- For custom studio/fingerspelling records, explicit signer/version, or a consented-commercial license, playback now requires the operator's real versioned consent ledger. Set `ISL_CONSENT_LEDGER=/absolute/private/ledger.json` to enforce the ledger on all captures, or `ISL_REQUIRE_CONSENT_LEDGER=1` to fail closed when it is absent. The runtime reads changed ledger snapshots and rechecks known captures on access; a revoked, expired, missing or malformed record prevents future capture playback. Newly authorized entries require manifest/service reload. Do not add synthetic signer identities, consent records or private ledger files to the repository. Historical public dataset entries without signer/version evidence can still be used as **unvalidated prototype captures** in default mode, not production-approved. A ledger only verifies supplied operator records; confirm appropriate scope, rights, native-sign validity, and revoke/remove previously generated derived assets separately. Already-issued plans cannot be recalled.

## Source provenance before expanding the lexicon

Review the official dataset license and metadata first. For a bounded tranche of local clips, create a JSON map keyed by paths relative to the import input directory:

```json
{
  "greeting/clip001.mp4": {
    "label": "Good evening",
    "source_clip_id": "official-identifier",
    "signer_id": null,
    "official_split": null
  }
}
```

This is an illustrative metadata shape, not an actual dataset record. Copy IDs and split values only from reviewed source evidence; use null where unavailable. Supported official split values: train, validation, test. Do not invent signer identity or train/test splits. For custom recordings, include `consent_version` and an actual signer ID and pass the existing versioned consent ledger (`--consent-ledger`).

```bash
python scripts/import_include_poses.py --input data/raw/include \
  --output data/lexicon --dataset include --license cc-by-4.0 \
  --source-metadata reviewed-sources.json --max-videos 20 --dry-run
```

The preflight records relative paths, source SHA-256, label source, available signer identity, official split and reviewed source ID. It rejects conflicting labels for identical bytes, conflicts with previously recorded hashes and source IDs, duplicate IDs and source symlinks outside the input directory. A dry run writes no captures. Without a metadata map, labels are explicitly marked folder/filename inferred. The checks apply to the scanned tranche and already recorded hashes; historical clips without hashes are still unverified. Re-extract an existing legacy entry only after verifying its source, using `--overwrite` deliberately. Avoid committed raw footage or private consent records. Passing preflight is not signer-independent evaluation or a guarantee of sign accuracy.

For training, use the revised Colab notebook with a fresh unique run directory, audit the actual training manifest, and keep prior weights, checkpoint sidecars, exported plans and reports intact. Build held-out data splits from reviewed metadata, exclude same-source duplicates across splits, use disjoint signers where supported, and report actual metrics only. Native Deaf ISL reviewers must independently evaluate meaning, grammar, non-manual signals, spatial consistency and naturalness before any production claim.

## Reproducible technical checks

```bash
python -m pip install -e "packages/pipeline[api,dev,pose]"
python -m pytest packages/pipeline/tests
node tests/test_offline_reliability.mjs
node tests/verify_repo.mjs
cd apps/web && npm ci && npm run build
```

Use Git LFS to retrieve the actual avatar and pose assets for real browser and playback tests. HTTP/WebSocket contract tests do not establish glass-to-glass latency or native ISL comprehension. Test full video rendering, mobile playback, OBS/export, and review with native signers before release.

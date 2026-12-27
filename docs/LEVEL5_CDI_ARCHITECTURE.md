# Level-5 CDI-Grade Architecture, Schemas & Governance

This document defines the **Level-5 Certified Deaf Interpreter (CDI)** governance contract, discourse/dialect data schemas, and audit workflow for `isl-caption-box`, aligned with [UPGRADE_ROADMAP.md](UPGRADE_ROADMAP.md), [LICENSES_AND_DATA.md](LICENSES_AND_DATA.md), [LEVEL4_STREAMING.md](LEVEL4_STREAMING.md), and [DESIGN.md](DESIGN.md).

> **Honesty & Provenance Notice:** Zero accuracy scores, evaluation panel ratings, corpus recordings, or signer reviews are fabricated or bundled in this repository. All metrics reported by in-repo tooling reflect strictly measured checks against caller-supplied manifests, consent ledgers, and human review records.

---

## 1. Boundary: Software Scaffold vs. Real Human Studio Data

Level-5 fidelity cannot be achieved with software engineering alone. The table below strictly separates what ships in code/contracts from what requires real consented human Deaf studio data and independent human verification.

| Layer | What Ships in Software Scaffold | What Requires Real Human Studio Data & Sign-Off |
| :--- | :--- | :--- |
| **Spatial Indexing & Loci** | **Implemented** in [`packages/pipeline/isl_caption/discourse.py`](../packages/pipeline/isl_caption/discourse.py) (`DiscourseStateTracker`, `CANONICAL_LOCI`, `SpatialReferent`): assigns persistent 3D signing-space coordinates (`left_locus`, `right_locus`, `neutral_front`, `past_behind`, `future_ahead`), resolves `IX` pointing refs, and links directional/agreeing verbs (`GIVE`, `TELL`, `ASK`, `SHOW`, `HELP`, `SEND`). | Consistent 3D spatial grammar corpus performed by native Deaf ISL signers across multi-sentence narratives, news, and STEM explanations; perceptual verification of locus memory and reference tracking. |
| **Role-Shifting (Constructed Action)** | **Implemented** in [`packages/pipeline/isl_caption/discourse.py`](../packages/pipeline/isl_caption/discourse.py) (`RoleShiftSpan`, `detect_role_shifts`): explicit `[RS:ROLE] ... [/RS]` markers and quoted-speech detection emitting `torso_yaw_deg`, `shoulder_shift_deg`, `head_turn_deg`, `eye_gaze_target`, and `source_locus`. | Real multi-camera motion/pose recordings capturing nuanced torso/head/gaze timing transitions and dialogue boundaries. |
| **Regional ISL Dialects** | **Implemented** in [`packages/pipeline/isl_caption/discourse.py`](../packages/pipeline/isl_caption/discourse.py) (`DialectProfile`, `DIALECT_REGISTRY`, `list_dialects`, `resolve_dialect`): scaffold registry (`pan_india_standard`, `north_delhi`, `west_mumbai`, `south_chennai`, `east_kolkata`) with explicit `fallback_used` and `fallback_reason` to `pan_india_standard`; every profile carries `status="scaffold_unverified"` and zero fabricated overrides. | Regionally balanced studio capture from native Deaf signers representing distinct Indian Deaf communities, validated for lexical and NMM accuracy by local signers. |
| **Mouthing & Eye-Gaze Descriptors** | **Implemented** in [`packages/pipeline/isl_caption/discourse.py`](../packages/pipeline/isl_caption/discourse.py) (`MouthingEvent`, `GazeEvent`, `ARKIT_52_BLENDSHAPES`): **structural** ARKit 52 blendshape descriptors only (`descriptor_kind="structural_descriptor"`, `is_trained_model=false`). Not trained audio-to-phoneme, lip-sync, or eye-gaze prediction models. | High-speed (`60 fps`, `4K` hands/face framing) recordings for trained phoneme-aligned English/Indic mouthings, non-lexical adverbial mouth morphemes, and natural eye-gaze dynamics. |
| **Consent & Revocation Ledger** | **Implemented** in [`packages/pipeline/isl_caption/qa_governance.py`](../packages/pipeline/isl_caption/qa_governance.py) (`ConsentRecord`, `ConsentLedger`) with fail-closed evaluation, version pinning, expiration, and immutable revocation. | Executed, legally binding, versioned written/signed consent agreements from real human Deaf signers and live operational revocation workflows (including retraining/re-export on revocation). |
| **Deaf-Interpreter QA Rubric** | **Implemented** in [`packages/pipeline/isl_caption/qa_governance.py`](../packages/pipeline/isl_caption/qa_governance.py) (`QARubricScore`, `QAReviewEntry`, `summarize_qa_panel`) scoring 5 dimensions (`1.0–5.0`) with zero fabricated defaults (`insufficient_reviews` warning when empty). | Formal evaluation panel of **independent native Deaf ISL interpreters** scoring Comprehension, Grammaticality, NMM/Mouthing Accuracy, Spatial Consistency, and Naturalness to **`>= 4.2 / 5.0`** mean on target broadcast domains before production sign-off. |
| **High-Stakes CDI Guard** | **Implemented** in [`packages/pipeline/isl_caption/qa_governance.py`](../packages/pipeline/isl_caption/qa_governance.py) (`detect_high_stakes_domain`, `HIGH_STAKES_DISCLAIMER`) covering `medical`, `legal`, `emergency`, and `financial` domains. | Mandatory **human Certified Deaf Interpreter (CDI) review and sign-off** before relying on or broadcasting medical, legal, emergency, or financial content. |
| **Governance Audit CLI** | **Implemented** in [`scripts/export_l5_qa_report.py`](../scripts/export_l5_qa_report.py) auditing manifest provenance, commercial-safety flags, consent status, and optional QA review JSON files (exits non-zero on consent/commercial failure). | End-to-end production release governance backed by **`500–2,000+ hrs`** consented `60 fps` multi-camera Deaf studio corpus (`~500 GB–5 TB+` archive), multi-node GPU training, and ongoing independent Deaf QA audits. |

> **Honest Scope Note:** `MouthingEvent` and `GazeEvent` are structural ARKit 52 blendshape descriptors only—not trained audio-to-phoneme or gaze prediction models. `DialectProfile` entries carry `status="scaffold_unverified"` and `verified_vocabulary_count=0` until Deaf-led community datasets populate them.

---

## 2. Commercial-Safety & Licensing Firewall

Consistent with [LICENSES_AND_DATA.md](LICENSES_AND_DATA.md) and [UPGRADE_ROADMAP.md](UPGRADE_ROADMAP.md):

- **Allowed production / commercial sources:** `MIT`, `Apache-2.0`, `CC0 1.0`, `CC BY 4.0`, and `Consented-Commercial` studio recordings (with active, unrevoked `ConsentRecord` entries authorizing `commercial_permitted: true`).
- **Excluded / isolated Track A research-only sources:** `CC BY-NC 4.0`, `CC BY-NC-SA 4.0` (e.g., `pedroodb/glosl-isl`, `Exploration-Lab/iSign`, `Exploration-Lab/ISLTranslate`), copyleft `GPL-*`, and unlicensed assets must carry `commercial_safe: false` and must never enter commercial checkpoints, production lexicons, or release builds.
- **Two-handed ISL fingerspelling policy:** Fingerspelling entries must document explicit native-signer consent for the two-handed ISL manual alphabet (`A–Z`, `0–9`).
- **Fail-closed auditing:** Missing `signer_id`, missing consent record, mismatched `consent_version`, revoked/expired/pending status, or `commercial_safe: false` (when `--require-commercial` is active) automatically denies the entry.

---

## 3. JSON Schemas

All three governance and discourse schemas carry `"schema_version": "1.0.0"` and use strict UTC ISO-8601 timestamps ending in `"Z"`.

### 3.1 `DiscourseAnnotation` (Spatial Loci, Role Shifts, ARKit Descriptors & Dialect Fallback)

Matches the output of `annotate_discourse()` in [`packages/pipeline/isl_caption/discourse.py`](../packages/pipeline/isl_caption/discourse.py) verbatim (`"schema": "isl_discourse_scaffold"`, `"schema_version": "1.0.0"`, `"status": "scaffold_unverified"`).

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "DiscourseAnnotation",
  "type": "object",
  "additionalProperties": false,
  "required": [
    "schema",
    "schema_version",
    "status",
    "tokens",
    "token_annotations",
    "english_text",
    "dialect",
    "loci",
    "referents",
    "ix_resolutions",
    "directional_verbs",
    "role_shifts",
    "mouthing_events",
    "gaze_events",
    "tracker_state",
    "disclaimers"
  ],
  "properties": {
    "schema": { "type": "string", "const": "isl_discourse_scaffold" },
    "schema_version": { "type": "string", "const": "1.0.0" },
    "status": { "type": "string", "const": "scaffold_unverified" },
    "tokens": { "type": "array", "items": { "type": "string" } },
    "token_annotations": { "type": "array", "items": { "type": "object" } },
    "english_text": { "type": ["string", "null"] },
    "dialect": {
      "type": "object",
      "required": [
        "requested_dialect",
        "resolved_dialect",
        "fallback_used",
        "fallback_reason",
        "status",
        "verified_vocabulary_count",
        "profile"
      ],
      "properties": {
        "requested_dialect": { "type": "string" },
        "resolved_dialect": { "type": "string" },
        "fallback_used": { "type": "boolean" },
        "fallback_reason": { "type": ["string", "null"] },
        "status": { "type": "string" },
        "verified_vocabulary_count": { "type": "integer", "minimum": 0 },
        "profile": {
          "type": "object",
          "required": [
            "dialect_id",
            "display_name",
            "region",
            "status",
            "verified_vocabulary_count",
            "sign_overrides",
            "fallback_dialect_id",
            "notes"
          ]
        }
      }
    },
    "loci": {
      "type": "object",
      "required": [
        "left_locus",
        "right_locus",
        "neutral_front",
        "past_behind",
        "future_ahead"
      ],
      "additionalProperties": {
        "type": "object",
        "required": ["name", "x", "y", "z", "description"],
        "properties": {
          "name": {
            "type": "string",
            "enum": [
              "left_locus",
              "right_locus",
              "neutral_front",
              "past_behind",
              "future_ahead"
            ]
          },
          "x": { "type": "number" },
          "y": { "type": "number" },
          "z": { "type": "number" },
          "description": { "type": "string" }
        }
      }
    },
    "referents": {
      "type": "array",
      "items": {
        "type": "object",
        "required": [
          "referent_id",
          "label",
          "category",
          "locus_name",
          "locus",
          "introduced_at_index",
          "last_referenced_index",
          "reference_count",
          "aliases"
        ],
        "properties": {
          "referent_id": { "type": "string" },
          "label": { "type": "string" },
          "category": {
            "type": "string",
            "enum": [
              "person",
              "entity",
              "inanimate_entity",
              "pronoun_first",
              "pronoun_second",
              "pronoun_third",
              "time_past",
              "time_future",
              "time_present"
            ]
          },
          "locus_name": { "type": "string" },
          "locus": { "type": "object" },
          "introduced_at_index": { "type": "integer", "minimum": 0 },
          "last_referenced_index": { "type": "integer", "minimum": 0 },
          "reference_count": { "type": "integer", "minimum": 1 },
          "aliases": { "type": "array", "items": { "type": "string" } }
        }
      }
    },
    "ix_resolutions": {
      "type": "array",
      "items": {
        "type": "object",
        "required": [
          "token_index",
          "token",
          "referent_id",
          "resolved_label",
          "locus_name",
          "locus",
          "resolution_method"
        ]
      }
    },
    "directional_verbs": {
      "type": "array",
      "items": {
        "type": "object",
        "required": [
          "token_index",
          "token",
          "verb",
          "source_locus",
          "target_locus",
          "source_coord",
          "target_coord",
          "source_referent_id",
          "target_referent_id",
          "motion_vector",
          "agreement_basis"
        ],
        "properties": {
          "verb": {
            "type": "string",
            "enum": ["GIVE", "TELL", "ASK", "SHOW", "HELP", "SEND"]
          },
          "motion_vector": {
            "type": "array",
            "prefixItems": [
              { "type": "number" },
              { "type": "number" },
              { "type": "number" }
            ],
            "minItems": 3,
            "maxItems": 3
          }
        }
      }
    },
    "role_shifts": {
      "type": "array",
      "items": {
        "type": "object",
        "required": [
          "span_id",
          "start_index",
          "end_index",
          "role_label",
          "shift_type",
          "torso_yaw_deg",
          "shoulder_shift_deg",
          "head_turn_deg",
          "eye_gaze_target",
          "source_locus",
          "detection_method",
          "text_excerpt"
        ],
        "properties": {
          "span_id": { "type": "string" },
          "start_index": { "type": "integer", "minimum": 0 },
          "end_index": { "type": "integer", "minimum": 0 },
          "role_label": { "type": "string" },
          "shift_type": {
            "type": "string",
            "enum": ["quoted_speech", "constructed_action"]
          },
          "torso_yaw_deg": { "type": "number" },
          "shoulder_shift_deg": { "type": "number" },
          "head_turn_deg": { "type": "number" },
          "eye_gaze_target": { "type": "string" },
          "source_locus": { "type": "string" },
          "detection_method": { "type": "string" },
          "text_excerpt": { "type": ["string", "null"] }
        }
      }
    },
    "mouthing_events": {
      "type": "array",
      "items": {
        "type": "object",
        "required": [
          "token_index",
          "gloss",
          "mouth_pattern",
          "blendshapes",
          "descriptor_kind",
          "is_trained_model",
          "note"
        ],
        "properties": {
          "blendshapes": {
            "type": "object",
            "additionalProperties": { "type": "number", "minimum": 0.0, "maximum": 1.0 }
          },
          "descriptor_kind": { "type": "string", "const": "structural_descriptor" },
          "is_trained_model": { "type": "boolean", "const": false }
        }
      }
    },
    "gaze_events": {
      "type": "array",
      "items": {
        "type": "object",
        "required": [
          "start_index",
          "end_index",
          "target_locus",
          "reason",
          "blendshapes",
          "descriptor_kind",
          "is_trained_model",
          "note"
        ],
        "properties": {
          "blendshapes": {
            "type": "object",
            "additionalProperties": { "type": "number", "minimum": 0.0, "maximum": 1.0 }
          },
          "descriptor_kind": { "type": "string", "const": "structural_descriptor" },
          "is_trained_model": { "type": "boolean", "const": false }
        }
      }
    },
    "tracker_state": {
      "type": "object",
      "required": [
        "token_cursor",
        "loci",
        "referents",
        "ix_resolutions",
        "directional_verbs"
      ]
    },
    "disclaimers": { "type": "array", "items": { "type": "string" } }
  }
}
```

> High-stakes domain screening is intentionally separated into `detect_high_stakes_domain()` in `qa_governance.py` (see Section 5) rather than embedded inside `DiscourseAnnotation`.

### 3.2 `ConsentLedger` (Versioned Signer Consent & Revocation)

Matches `ConsentLedger` and `ConsentRecord` in [`packages/pipeline/isl_caption/qa_governance.py`](../packages/pipeline/isl_caption/qa_governance.py) verbatim. Records are immutable and keyed by `(signer_id, consent_version)`.

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "ConsentLedger",
  "type": "object",
  "additionalProperties": false,
  "required": ["schema_version", "updated_at", "record_count", "records"],
  "properties": {
    "schema_version": { "type": "string", "const": "1.0.0" },
    "updated_at": { "type": "string", "format": "date-time" },
    "record_count": { "type": "integer", "minimum": 0 },
    "records": {
      "type": "array",
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": [
          "signer_id",
          "consent_version",
          "scope",
          "commercial_permitted",
          "granted_at",
          "revoked_at",
          "expires_at",
          "status",
          "notes"
        ],
        "properties": {
          "signer_id": { "type": "string", "minLength": 1 },
          "consent_version": { "type": "string", "minLength": 1 },
          "scope": { "type": "string", "minLength": 1 },
          "commercial_permitted": { "type": "boolean" },
          "granted_at": { "type": "string", "format": "date-time" },
          "revoked_at": { "type": ["string", "null"], "format": "date-time" },
          "expires_at": { "type": ["string", "null"], "format": "date-time" },
          "status": {
            "type": "string",
            "enum": ["active", "revoked", "expired", "pending"]
          },
          "notes": { "type": "string" }
        }
      }
    }
  }
}
```

**Fail-closed denial reasons emitted by `ConsentLedger.audit_manifest()`:**

| Denial Reason | Condition |
| :--- | :--- |
| `missing_signer_id` | Manifest entry lacks a non-empty `signer_id`. |
| `invalid_consent_version` | Manifest entry specifies a blank or non-string `consent_version`. |
| `entry_marked_non_commercial` | `require_commercial=True` and entry has `"commercial_safe": false`. |
| `missing_consent` | No matching `(signer_id, consent_version)` record exists in the ledger. |
| `consent_version_mismatch` | Requested version does not match the resolved record's `consent_version`. |
| `consent_revoked` | Record has `status == "revoked"` or a non-null `revoked_at` timestamp. |
| `consent_expired` | Record has `status == "expired"` or reference time `>= expires_at`. |
| `consent_pending` | Record has `status == "pending"` or reference time `< granted_at`. |
| `commercial_not_permitted` | `require_commercial=True` and record has `commercial_permitted == false`. |

### 3.3 `QAReviewEntry` (Native Deaf-Interpreter Evaluation Rubric)

Matches `QAReviewEntry` and `QARubricScore` in [`packages/pipeline/isl_caption/qa_governance.py`](../packages/pipeline/isl_caption/qa_governance.py) verbatim. Scores are strictly bounded to `[1.0, 5.0]`, and `L5_QA_PASS_THRESHOLD` is `4.2`.

```json
{
  "$schema": "https://json-schema.org/draft/2020-12/schema",
  "title": "QAReviewEntry",
  "type": "object",
  "additionalProperties": false,
  "required": [
    "review_id",
    "plan_id",
    "reviewer_id",
    "reviewer_role",
    "domain",
    "rubric",
    "overall_mean",
    "reviewed_at",
    "override_patches",
    "issues",
    "notes"
  ],
  "properties": {
    "review_id": { "type": "string", "minLength": 1 },
    "plan_id": { "type": "string", "minLength": 1 },
    "reviewer_id": { "type": "string", "minLength": 1 },
    "reviewer_role": { "type": "string", "minLength": 1 },
    "domain": { "type": "string", "minLength": 1 },
    "rubric": {
      "type": "object",
      "additionalProperties": false,
      "required": [
        "comprehension",
        "grammaticality",
        "nmm_mouthing_accuracy",
        "spatial_consistency",
        "naturalness"
      ],
      "properties": {
        "comprehension": { "type": "number", "minimum": 1.0, "maximum": 5.0 },
        "grammaticality": { "type": "number", "minimum": 1.0, "maximum": 5.0 },
        "nmm_mouthing_accuracy": { "type": "number", "minimum": 1.0, "maximum": 5.0 },
        "spatial_consistency": { "type": "number", "minimum": 1.0, "maximum": 5.0 },
        "naturalness": { "type": "number", "minimum": 1.0, "maximum": 5.0 }
      }
    },
    "overall_mean": { "type": "number", "minimum": 1.0, "maximum": 5.0 },
    "reviewed_at": { "type": "string", "format": "date-time" },
    "override_patches": {
      "type": "array",
      "items": {
        "type": "object",
        "required": ["timestamp"],
        "properties": {
          "timestamp": { "type": "string", "format": "date-time" }
        },
        "additionalProperties": true
      }
    },
    "issues": {
      "type": "array",
      "items": { "type": "string", "minLength": 1 }
    },
    "notes": { "type": "string" }
  }
}
```

When zero review entries are supplied to `summarize_qa_panel()`, the output sets `"overall_mean": null`, `"meets_l5_target": false`, and `"warnings": ["insufficient_reviews"]`. When fewer than `min_reviews` or `overall_mean < 4.2`, the corresponding warning (`"insufficient_reviews"` / `"below_l5_threshold"`) is emitted and `"meets_l5_target"` remains `false`.

---

## 4. Governance Audit CLI (`scripts/export_l5_qa_report.py`)

Run a real fail-closed provenance, license, consent, and QA-panel audit against any lexicon manifest:

```bash
python scripts/export_l5_qa_report.py \
  --manifest data/lexicon/manifest.json \
  --consent-ledger data/governance/consent_ledger.json \
  --qa-reviews data/governance/qa_reviews.json \
  --require-commercial \
  --out exports/l5_qa_report.json
```

**Supported flags:**
- `--manifest <path>` (required): Path to lexicon `manifest.json`.
- `--consent-ledger <path>` (optional): Path to saved `ConsentLedger` JSON. If omitted, an empty ledger is used (fail-closed — entries missing verified consent are denied).
- `--qa-reviews <path>` (optional): Path to JSON array of `QAReviewEntry` objects or `{"reviews": [...]}`. If omitted, zero reviews are aggregated (`meets_l5_target: false`, `warnings: ["insufficient_reviews"]`).
- `--require-commercial`: Enforces both `ConsentRecord.commercial_permitted == true` and permissive commercial licensing (rejects `commercial_safe: false` and `CC BY-NC*` / research-only licenses).
- `--out <report.json>` (optional): Destination path for the audit JSON report.
- `--dry-run`: Runs the full audit and prints the summary without writing `--out`.

**Exit codes:**
- `0`: Manifest passed all consent checks (and commercial-license checks when `--require-commercial` is set).
- `1`: Manifest failed consent or commercial checks (fail-closed gate triggered).
- `2`: Invalid input file, malformed JSON, or schema validation error.

---

## 5. High-Stakes CDI Disclaimer Policy

Any utterance or caption matching `medical`, `legal`, `emergency`, or `financial` terms via `detect_high_stakes_domain()` returns `"requires_human_cdi_review": true` along with:

> `High-stakes content detected ({domains}). Automated ISL generation is provided for preview and assistive purposes only and must be reviewed and signed off by a qualified human Certified Deaf Interpreter (CDI) before broadcast or reliance.`

Automated pipelines must never suppress this disclaimer for medical, legal, emergency, or financial content.

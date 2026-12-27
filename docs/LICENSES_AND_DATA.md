# Licenses, Data Provenance & Commercial-Safety Boundary

This repository's code is **MIT-licensed**. All default runtime dependencies and recommended v1 datasets are strictly **MIT, Apache-2.0, CC0 1.0, or CC BY 4.0**. Non-commercial (`CC BY-NC*`), copyleft (`GPL-*`), and unlicensed community assets are **explicitly excluded**.

## Approved v1 Building Blocks (Commercial-Safe)

| Component | Source | License | Notes |
| :--- | :--- | :--- | :--- |
| Indic video → SRT (upstream) | `AI4Bharat/Chitralekha` | MIT | Optional upstream ASR/caption tool |
| Auto Language ID | `ai4bharat/IndicLID-FTN`, `IndicLID-FTR`, `IndicLID-BERT` | MIT | Ungated HF access; 22 scheduled Indic langs + English (native & romanized) |
| Indic ↔ English MT | `ai4bharat/indictrans2-indic-en-dist-200M` (or `1B`) | MIT | Requires accepting HF profile-share gate (`HF_TOKEN`) once; export to CTranslate2 INT8 (~1.5 GB CPU RAM) |
| IndicTransToolkit | `VarunGumma/IndicTransToolkit` | MIT | Preprocessing helper for IndicTrans2 |
| Pose format I/O | `sign-language-processing/pose` (`pose-format`) | MIT | Do **not** bundle `pose-to-video` (CC BY-NC 4.0) |
| 3D Runtime | `Three.js`, `@pixiv/three-vrm` | MIT | Normalized bone API |
| Starter Avatar | `opensourceavatars.com` (CC0 `.vrm`) or original VRoid / MPFB2-Blender VRM 1.0 | CC0 1.0 / Creator-owned | Do **not** redistribute Pixiv `AvatarSample_A/B/C` (not CC0) |
| Isolated ISL Seed Data | `AI4Bharat/INCLUDE` (Zenodo `4010759`) | CC BY 4.0 | Attribution required; 263 signs, 4,287+ videos |
| Sentence ISL Seed Data | `ISL-CSLTR` (Mendeley DOI `10.17632/kcmpdxky7p.1`) | CC BY 4.0 | Prefer official Mendeley release over mirrors |
| HamNoSys Notation Spec | IDGS, Universität Hamburg | CC BY 4.0 | Spec itself is permissive; author your own SiGML entries |
| AIKosh / BHASHINI / ISLRTC | `aikosh.indiaai.gov.in` | Check per-dataset card | Verify CC BY 4.0 on each dataset before redistributing |

## Separate v2 Research-Only Track (Do NOT Mix Into Commercial Builds)

| Dataset / Tool | License | Reason Excluded from v1 |
| :--- | :--- | :--- |
| `Exploration-Lab/iSign` | CC BY-NC-SA 4.0 (gated) | Non-commercial research only; no redistribution |
| `Exploration-Lab/ISLTranslate` | CC BY-NC(-SA) 4.0 | Non-commercial research only |
| `pedroodb/glosl-isl` | CC BY-NC 4.0 | Derived from NC sources (126,846 pre-extracted poses) |
| `kirandevraj/ISL-Fingerspelling` | CC BY-NC 4.0 | Non-commercial research only |
| `sign-language-processing/pose-to-video` & `sign.mt` | CC BY-NC(-SA) 4.0 | Non-commercial |
| `shoebham/text_to_isl` | GPL-2.0 | Copyleft + legacy Java/CWASA dependency |
| `spectre900/Sign-Kit-*` | No license | All rights reserved by default |
| Community GitHub `.sigml` dumps | Unlicensed / mixed GPL | Provenance unclear; record 36 clean two-handed A-Z/0-9 clips instead |
| `CWASA` / `JASigning` | Remote-only commercial terms | Self-hosting / extra avatars require UEA agreement |

## Two-Handed ISL Fingerspelling Policy
Unlike ASL (one-handed), ISL uses a **two-handed manual alphabet**. For commercial distribution, commission or record **36 clean two-handed clips (A–Z, 0–9)** with explicit consent from a native ISL signer and extract MediaPipe Holistic `.pose` files via `scripts/import_include_poses.py`.

# Local ISL Pose Lexicon (`data/lexicon/`)

This directory holds **locally imported, commercially safe** Indian Sign Language (ISL) pose assets extracted from **CC BY 4.0** datasets (`AI4Bharat/INCLUDE`, `ISL-CSLTR`) or **custom consented native-signer recordings** (including the 36 two-handed `A–Z` / `0–9` fingerspelling symbols).

No third-party video files, `.pose` binaries, or non-commercial (`CC BY-NC*`) assets are committed to this repository.

## Folder Structure

```text
data/
  raw/                         # Local staging (keep outside git; downloaded datasets & recordings)
    include/                   # AI4Bharat/INCLUDE (Zenodo 4010759, CC BY 4.0)
    isl-csltr/                 # ISL-CSLTR (Mendeley DOI 10.17632/kcmpdxky7p.1, CC BY 4.0)
    fingerspelling/            # 36 user-recorded two-handed clips: A.mp4..Z.mp4, 0.mp4..9.mp4
  lexicon/
    README.md                  # This guide
    manifest.example.json      # Schema example (zero fake binaries or NC data)
    manifest.json              # Generated/updated by scripts/import_include_poses.py
    fingerspelling.template.json  # Optional starter checklist (--init-fingerspelling-template)
    poses/
      <dataset>/<gloss_clip>.pose
    previews/
      <dataset>/<gloss_clip>.preview.json
```

All paths inside `manifest.json` are relative to `data/lexicon/` using POSIX forward slashes (`/`) so manifests remain portable across Windows, macOS, and Linux.

## Quick Start Commands

Preview an import without installing `opencv-python`, `mediapipe`, or `pose-format`:

```bash
python scripts/import_include_poses.py --input data/raw/include --output data/lexicon --dry-run
```

Extract `.pose` files and compact JSON previews (requires `pip install opencv-python mediapipe pose-format numpy`):

```bash
# AI4Bharat/INCLUDE isolated signs (CC BY 4.0)
python scripts/import_include_poses.py --input data/raw/include --output data/lexicon --dataset include --license cc-by-4.0

# ISL-CSLTR sentence clips (CC BY 4.0)
python scripts/import_include_poses.py --input data/raw/isl-csltr --output data/lexicon --dataset isl-csltr --license cc-by-4.0

# Generate 36-symbol two-handed fingerspelling starter template (zero extra deps)
python scripts/import_include_poses.py --init-fingerspelling-template --input data/raw/fingerspelling --output data/lexicon
```

> **License-Safety Guard:** `import_include_poses.py` refuses `nc`, `non-commercial`, `gpl`, `unknown`, and non-allowlisted licenses by default. See [docs/LICENSES_AND_DATA.md](../../docs/LICENSES_AND_DATA.md). For strictly local research experiments only, `--allow-non-commercial` overrides the guard and flags entries `commercial_safe: false` so they are never mixed into commercial builds.

## CC BY 4.0 Attribution Templates

When redistributing or publishing outputs derived from CC BY 4.0 datasets, include clear attribution, a link to the license (`https://creativecommons.org/licenses/by/4.0/`), and indicate whether changes (such as MediaPipe Holistic pose extraction) were made.

### AI4Bharat/INCLUDE (Zenodo `4010759`)

```text
Sign pose data derived from AI4Bharat/INCLUDE
Source: https://zenodo.org/records/4010759
Citation: [Authors & year from Zenodo record 4010759]
License: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)
Changes: Extracted 3D pose, face, and hand landmarks into `.pose` format and sampled JSON previews via MediaPipe Holistic.
```

### ISL-CSLTR (Mendeley DOI `10.17632/kcmpdxky7p.1`)

```text
Sign pose data derived from ISL-CSLTR
Source: https://doi.org/10.17632/kcmpdxky7p.1 (official Mendeley release)
Citation: [Authors & year from Mendeley DOI 10.17632/kcmpdxky7p.1]
License: CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/)
Changes: Extracted 3D pose, face, and hand landmarks into `.pose` format and sampled JSON previews via MediaPipe Holistic.
```

## Recording Guidelines: 36 Two-Handed ISL Fingerspelling Clips (`A–Z`, `0–9`)

Unlike ASL (one-handed), **Indian Sign Language uses a two-handed manual alphabet**. To ship commercially safe fingerspelling without relying on NC or unlicensed community files, commission or record **36 clean clips** (`A.mp4`–`Z.mp4`, `0.mp4`–`9.mp4`) with native Deaf ISL signers:

1. **Explicit Signer Consent (Required)**
   - Obtain a signed written release covering the intended license (e.g., CC BY 4.0 or project-owned commercial terms), attribution preference (name or pseudonym), and withdrawal/revocation expectations.
   - Compensate native ISL signers fairly and verify regional handshape clarity before bulk extraction.
   - Only set `"signer_consent_verified": true` in `manifest.json` after consent is documented.
2. **Camera Distance & Framing**
   - Tripod-mounted, eye-level camera in **landscape 16:9** (`1920x1080` or `1280x720`, constant **30 fps**, fixed focus/exposure/zoom).
   - Frame from **waist/mid-torso to above the head** with generous left/right elbow margin so both wrists, elbows, all fingers, and facial Non-Manual Markers (NMMs) remain inside the frame at all times.
3. **Plain Backdrop, Clothing & Lighting**
   - Use a **plain, solid, matte backdrop** with strong contrast against the signer's hands and forearms (no patterns, windows, mirrors, or moving objects behind the signer).
   - Wear solid, matte, fitted sleeves (short sleeves or pushed above the wrist) with no watches, rings, or glossy jewelry that destabilize hand tracking.
   - Use soft, even front lighting (minimal harsh shadows or backlit silhouettes) and a fast enough shutter to avoid hand motion blur.
4. **Neutral Start & End Rest Pose**
   - Start relaxed in a **neutral rest pose** (hands lowered comfortably at waist/neutral level, neutral face) for **~0.5 s**.
   - Form the **two-handed symbol cleanly** at natural signing height, hold the canonical shape steadily for **~0.3–0.5 s** (so loop/stitch anchor selection is unambiguous), then return smoothly to the exact **neutral rest pose** for **~0.5 s**.
   - Keep camera stationary and eyes directed at the lens unless the symbol calls for a slight gaze shift.
5. **Naming & Import**
   - Save clips directly as `data/raw/fingerspelling/A.mp4` … `Z.mp4`, `0.mp4` … `9.mp4` (uppercase symbol name; `.mov`/`.mkv`/`.webm` also accepted).
   - Import with:
     ```bash
     python scripts/import_include_poses.py --input data/raw/fingerspelling --output data/lexicon --dataset custom-fingerspelling --category fingerspell --license cc-by-4.0
     ```

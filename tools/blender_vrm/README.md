# Offline VRM 1.0 Avatar Authoring & Auditing Toolkit

> **Zero Blender at runtime.** `isl-caption-box` loads a ready-made **VRM 1.0**
> (`.vrm`) avatar directly in the browser. Everything in this folder is optional,
> one-time offline tooling for sourcing, authoring, and auditing an avatar before
> placing it in `apps/web`.

Indian Sign Language (ISL) relies heavily on both **manual articulation** (all
30 finger phalanges) and **Non-Manual Markers (NMMs)** — eyebrows, eye blink,
head tilt, mouthing, and cheek puff. This toolkit checks that any candidate
`.vrm` has clean finger topology, VRM 1.0 spec compliance, **52 ARKit facial
blendshapes**, and redistribution-safe licensing.

---

## 1. Zero-Blender Starter (Fastest Path)

Start with a **CC0 1.0** open-source VRM library before opening Blender:

- **`opensourceavatars.com`** (`ToxSam/open-source-avatars`, CC0 1.0 public domain).
  Always run `audit_vrm_blendshapes.py` on the downloaded `.vrm` file — even in
  CC0 packs, individual stylized avatars vary in finger rigging and ARKit
  blendshape coverage.

### Avatar Sources We Deliberately Avoid

- **Ready Player Me:** Avoid — the public API shut down on **January 31, 2026**,
  so it cannot be relied on as an active generation/runtime dependency.
- **Pixiv `AvatarSample_A` / `B` / `C` (VRoid sample avatars):** Avoid — these
  assets are **not CC0** and carry sample/redistribution restrictions that make
  them unsuitable for bundling in open or commercial releases. `audit_vrm_blendshapes.py`
  flags `AvatarSample` metadata loudly whenever detected.

---

## 2. Custom Commercial-Safe VRM 1.0 (One-Time Blender Workflow)

When you want a bespoke broadcast-quality avatar with full **30 finger bones**
and all **52 ARKit blendshapes**, author it once offline with:

1. **Blender** (offline only — never required by `isl-caption-box` users).
2. **MPFB2 / MakeHuman** — generates CC0 1.0 base human meshes. Double-check any
   third-party clothing, hair, or skin packs separately; only bundle CC0 or
   explicitly commercially licensed additions.
3. **`vrm-addon-for-blender`** (`https://vrm-addon-for-blender.info/`) — exports
   native **VRM 1.0** (`extensions.VRMC_vrm`).

### Authoring Checklist

1. Build the base character in MPFB2 with a rig that includes **all 30 finger
   phalanx bones** (3 segments per finger on both hands).
2. Put the rest pose in **T-pose facing Blender `-Y`** (Z-up in Blender maps to
   Y-up, **`+Z` forward** in exported VRM 1.0), palms down, feet grounded at
   `Z = 0`, and apply Scale `(1, 1, 1)` & Rotation `(0, 0, 0)`.
3. Author or transfer all **52 exact ARKit shape keys** (keep `Basis` neutral).
4. Enable `vrm-addon-for-blender`, set spec version to **VRM 1.0**, map the
   humanoid bones (note VRM 1.0 thumb naming: `thumbMetacarpal`,
   `thumbProximal`, `thumbDistal`), and bind the VRM 1.0 preset expressions.
5. Populate VRM 1.0 `meta` honestly (`authors`, `licenseUrl`,
   `commercialUsage`, `allowRedistribution`).
6. Run the optional Blender preparation script (manually — never run automatically):

```powershell
blender -b avatar.blend -P tools/blender_vrm/prepare_avatar_bpy.py -- --out avatar.vrm --setup-camera --export
```

`prepare_avatar_bpy.py` checks `vrm-addon-for-blender` availability, validates
the finger bone parent-child chains, checks T-pose orientation & applied
transforms, lists missing ARKit shape keys, and optionally sets up a waist-up
55 mm broadcast studio rig with overhead headroom for raised ISL signs.

---

## 3. Auditing Any `.vrm` / `.glb` Before Dropping Into `apps/web`

`audit_vrm_blendshapes.py` is **pure Python 3.11+ stdlib** — it reads the binary
glTF 2.0 container header and JSON chunk (`0x4E4F534A`) directly with zero
external packages and zero Blender.

### Commands

```powershell
# Human-readable audit report
python tools/blender_vrm/audit_vrm_blendshapes.py path/to/avatar.vrm

# Machine-readable JSON output
python tools/blender_vrm/audit_vrm_blendshapes.py path/to/avatar.vrm --json

# Strict CI/pre-release gate (exits 1 on non-VRM-1.0, missing bones/ISL NMM, or license warnings)
python tools/blender_vrm/audit_vrm_blendshapes.py path/to/avatar.vrm --strict

# Built-in self-test (in-memory synthetic VRM 1.0, VRM 0.x, and plain GLB)
python tools/blender_vrm/audit_vrm_blendshapes.py --self-test
```

### What Gets Checked

| Check | Details |
| --- | --- |
| **Spec version** | Detects `VRM 1.0` (`VRMC_vrm`), `VRM 0.x` (`VRM`), or plain `GLB`. |
| **Humanoid bones** | Required/recommended upper-body bones plus all **30 finger phalanges** (15 left + 15 right; handles both VRM 1.0 `thumbMetacarpal` and VRM 0.x `thumbIntermediate`). |
| **VRM 1.0 preset expressions** | All 18 presets (`happy`, `angry`, `sad`, `relaxed`, `surprised`, `aa`/`ih`/`ou`/`ee`/`oh`, `blink`/`blinkLeft`/`blinkRight`, `lookUp`/`Down`/`Left`/`Right`, `neutral`), flagging unbound empty stubs. |
| **ARKit 52 blendshapes** | Exact coverage across mesh `extras.targetNames`, primitive `extras.targetNames`, and VRM custom expressions, plus case-mismatch hints. |
| **Critical ISL NMM subset (12)** | `browInnerUp`, `browOuterUpLeft`, `browOuterUpRight`, `browDownLeft`, `browDownRight`, `eyeBlinkLeft`, `eyeBlinkRight`, `jawOpen`, `mouthSmileLeft`, `mouthSmileRight`, `mouthPucker`, `cheekPuff`. |
| **License metadata** | Warns loudly on `AvatarSample`, non-CC0 `licenseUrl`/`licenseName`, `allowRedistribution: false`, `commercialUsage: personalNonProfit` / VRM 0.x `Disallow`, or missing `meta`. |

### Passing Gate Before Committing to `apps/web`

1. Format is **`VRM 1.0`** (`VRMC_vrm`).
2. Upper-body required bones are complete and fingers are **`30/30`**.
3. Critical ISL NMM blendshapes are **`12/12`** (target **`52/52`** ARKit).
4. License metadata shows clear redistribution/commercial permission (ideally CC0 1.0) with zero `AvatarSample` warnings.

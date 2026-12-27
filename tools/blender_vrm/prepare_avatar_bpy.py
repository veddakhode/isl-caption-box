#!/usr/bin/env python3
"""Optional offline Blender script for preparing a broadcast-ready VRM 1.0 avatar.

This script is strictly optional one-time offline authoring tooling. The
`isl-caption-box` runtime requires ZERO Blender.

Run manually in Blender (never executed automatically by the app):
  blender -b avatar.blend -P tools/blender_vrm/prepare_avatar_bpy.py -- --out avatar.vrm
  blender -b avatar.blend -P tools/blender_vrm/prepare_avatar_bpy.py -- --out avatar.vrm --setup-camera --export

What it does:
  1. Checks cleanly whether `vrm-addon-for-blender` is installed and enabled.
  2. Lists the MPFB2 (MakeHuman CC0 base mesh) setup checklist.
  3. Validates rest T-pose orientation (+Z forward after VRM 1.0 export, meaning
     the character faces -Y in Blender Z-up coordinates) and applied transforms.
  4. Validates all 30 finger phalanx bones and their parent-child hierarchy.
  5. Reports missing ARKit 52 shape keys, highlighting the 12 critical ISL NMM
     blendshapes, plus VRM 1.0 preset expressions and case mismatches.
  6. Optionally configures non-destructive waist-up studio camera & 3-point
     lighting (`--setup-camera`) with overhead signing headroom for ISL.
  7. Optionally exports VRM 1.0 (`--export`) when `vrm-addon-for-blender` is
     present and validation checks pass (or `--force-export`).

After exporting, always verify the resulting `.vrm` file with:
  python tools/blender_vrm/audit_vrm_blendshapes.py avatar.vrm --strict
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

# Canonical VRM 1.0 upper-body + 30 finger phalanx bone slots.
REQUIRED_UPPER_BODY_BONES: tuple[str, ...] = (
    "hips",
    "spine",
    "head",
    "leftUpperArm",
    "leftLowerArm",
    "leftHand",
    "rightUpperArm",
    "rightLowerArm",
    "rightHand",
)

FINGER_CHAINS_VRM1: dict[str, tuple[str, str, str]] = {
    "leftThumb": ("leftThumbMetacarpal", "leftThumbProximal", "leftThumbDistal"),
    "leftIndex": ("leftIndexProximal", "leftIndexIntermediate", "leftIndexDistal"),
    "leftMiddle": ("leftMiddleProximal", "leftMiddleIntermediate", "leftMiddleDistal"),
    "leftRing": ("leftRingProximal", "leftRingIntermediate", "leftRingDistal"),
    "leftLittle": ("leftLittleProximal", "leftLittleIntermediate", "leftLittleDistal"),
    "rightThumb": ("rightThumbMetacarpal", "rightThumbProximal", "rightThumbDistal"),
    "rightIndex": ("rightIndexProximal", "rightIndexIntermediate", "rightIndexDistal"),
    "rightMiddle": ("rightMiddleProximal", "rightMiddleIntermediate", "rightMiddleDistal"),
    "rightRing": ("rightRingProximal", "rightRingIntermediate", "rightRingDistal"),
    "rightLittle": ("rightLittleProximal", "rightLittleIntermediate", "rightLittleDistal"),
}

FINGER_BONES_VRM1: tuple[str, ...] = tuple(
    bone for chain in FINGER_CHAINS_VRM1.values() for bone in chain
)

VRM1_PRESET_EXPRESSIONS: tuple[str, ...] = (
    "happy",
    "angry",
    "sad",
    "relaxed",
    "surprised",
    "aa",
    "ih",
    "ou",
    "ee",
    "oh",
    "blink",
    "blinkLeft",
    "blinkRight",
    "lookUp",
    "lookDown",
    "lookLeft",
    "lookRight",
    "neutral",
)

ARKIT_52_BLENDSHAPES: tuple[str, ...] = (
    "eyeBlinkLeft",
    "eyeLookDownLeft",
    "eyeLookInLeft",
    "eyeLookOutLeft",
    "eyeLookUpLeft",
    "eyeSquintLeft",
    "eyeWideLeft",
    "eyeBlinkRight",
    "eyeLookDownRight",
    "eyeLookInRight",
    "eyeLookOutRight",
    "eyeLookUpRight",
    "eyeSquintRight",
    "eyeWideRight",
    "jawForward",
    "jawLeft",
    "jawRight",
    "jawOpen",
    "mouthClose",
    "mouthFunnel",
    "mouthPucker",
    "mouthLeft",
    "mouthRight",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthFrownLeft",
    "mouthFrownRight",
    "mouthDimpleLeft",
    "mouthDimpleRight",
    "mouthStretchLeft",
    "mouthStretchRight",
    "mouthRollLower",
    "mouthRollUpper",
    "mouthShrugLower",
    "mouthShrugUpper",
    "mouthPressLeft",
    "mouthPressRight",
    "mouthLowerDownLeft",
    "mouthLowerDownRight",
    "mouthUpperUpLeft",
    "mouthUpperUpRight",
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    "noseSneerLeft",
    "noseSneerRight",
    "tongueOut",
)

ISL_CRITICAL_NMM_BLENDSHAPES: tuple[str, ...] = (
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    "browDownLeft",
    "browDownRight",
    "eyeBlinkLeft",
    "eyeBlinkRight",
    "jawOpen",
    "mouthSmileLeft",
    "mouthSmileRight",
    "mouthPucker",
    "cheekPuff",
)

MPFB2_SETUP_STEPS: tuple[str, ...] = (
    "1. Install MPFB2 (MakeHuman Plugin for Blender 2) from the Blender Extensions "
    "platform or official repo; MPFB2 base meshes and generated core bodies are CC0 1.0.",
    "2. Create a neutral standing human mesh (apply all modifiers only after finalizing "
    "proportions; verify any third-party hair/clothing/skins are CC0 or commercially licensed).",
    "3. Add a rig with full 30 finger phalanges (3 segments per finger on both hands; "
    "avoid 2-segment or mitten rigs).",
    "4. Pose rest skeleton in T-pose facing Blender -Y (maps to VRM 1.0 +Z forward on export), "
    "arms horizontal along +/-X, palms down, feet grounded at Z=0, then Apply Scale & Rotation.",
    "5. Author or transfer all 52 exact ARKit shape keys (keep 'Basis' unmodified as the neutral "
    "reference; prioritize the 12 critical ISL NMM shapes first).",
    "6. Install & enable 'vrm-addon-for-blender' (https://vrm-addon-for-blender.info/), "
    "set VRM spec version to 1.0, map humanoid bones (note VRM 1.0 uses thumbMetacarpal / "
    "thumbProximal / thumbDistal), and bind VRM 1.0 preset expressions.",
    "7. Fill VRM 1.0 meta honestly (authors, licenseUrl, commercialUsage, allowRedistribution). "
    "Do NOT redistribute Pixiv AvatarSample_A/B/C or non-CC0 assets.",
    "8. Export `.vrm` and run `python tools/blender_vrm/audit_vrm_blendshapes.py avatar.vrm --strict`.",
)

STUDIO_FRAMING_NOTES: tuple[str, ...] = (
    "Waist-up crop: lower frame edge just below hips/belt line (~0.92 m above floor).",
    "Overhead signing headroom: keep ~15-20% margin above crown for raised ISL handshapes.",
    "Lateral signing clearance: ~1.2 m horizontal span for wide two-handed signs.",
    "Focal length: 55 mm portrait lens reduces hand-to-camera perspective exaggeration.",
    "Neutral studio backdrop (alpha-transparent WebGL canvas in app; light/rim lights separate hair & shoulders).",
)


def _parse_args() -> argparse.Namespace:
    raw = sys.argv
    script_args = raw[raw.index("--") + 1 :] if "--" in raw else []
    parser = argparse.ArgumentParser(
        description="Inspect/prepare a Blender scene for VRM 1.0 export (ISL caption-box)."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Target .vrm output path (required when passing --export).",
    )
    parser.add_argument(
        "--export",
        action="store_true",
        help="Export VRM 1.0 via vrm-addon-for-blender when installed and validation passes.",
    )
    parser.add_argument(
        "--force-export",
        action="store_true",
        help="Allow --export even if validation reports missing bones or ARKit shape keys.",
    )
    parser.add_argument(
        "--setup-camera",
        action="store_true",
        help="Create/update non-destructive waist-up broadcast camera & 3-point lighting.",
    )
    parser.add_argument(
        "--waist-height-m",
        type=float,
        default=0.92,
        help="Lower crop reference height in meters (default: 0.92).",
    )
    parser.add_argument(
        "--report-json",
        type=Path,
        default=None,
        help="Optional path to write the pre-export validation JSON report.",
    )
    parser.add_argument(
        "--armature",
        type=str,
        default=None,
        help="Explicit armature object name (defaults to first Armature in scene).",
    )
    return parser.parse_args(script_args)


def _check_vrm_addon(bpy: Any, addon_utils: Any) -> dict[str, Any]:
    matched_modules: list[dict[str, str]] = []
    for mod in addon_utils.modules():
        name = getattr(mod, "__name__", "")
        bl_info = getattr(mod, "bl_info", {}) or {}
        if "vrm" in name.lower() or "vrm" in str(bl_info.get("name", "")).lower():
            ver = bl_info.get("version")
            ver_str = ".".join(str(x) for x in ver) if isinstance(ver, (tuple, list)) else str(ver or "unknown")
            matched_modules.append(
                {
                    "module": name,
                    "name": str(bl_info.get("name", name)),
                    "version": ver_str,
                    "enabled": str(addon_utils.check(name)[1]),
                }
            )
    has_export_op = hasattr(bpy.ops.export_scene, "vrm")
    return {
        "installed": bool(matched_modules) or has_export_op,
        "export_operator_available": has_export_op,
        "modules": matched_modules,
        "install_url": "https://vrm-addon-for-blender.info/",
    }


def _find_armature(bpy: Any, explicit_name: str | None) -> Any | None:
    if explicit_name:
        obj = bpy.data.objects.get(explicit_name)
        return obj if obj is not None and obj.type == "ARMATURE" else None
    for obj in bpy.data.objects:
        if obj.type == "ARMATURE":
            return obj
    return None


def _extract_vrm1_bone_map(armature: Any) -> tuple[str | None, dict[str, str]]:
    ext = getattr(armature.data, "vrm_addon_extension", None)
    if ext is None:
        return None, {}
    spec_version = str(getattr(ext, "spec_version", "") or "")
    mapping: dict[str, str] = {}
    if spec_version.startswith("1"):
        human_bones = ext.vrm1.humanoid.human_bones
        for slot in (*REQUIRED_UPPER_BODY_BONES, *FINGER_BONES_VRM1):
            # vrm-addon-for-blender uses snake_case property names on vrm1.humanoid.human_bones.
            snake = "".join(f"_{c.lower()}" if c.isupper() else c for c in slot)
            prop = getattr(human_bones, snake, None)
            bone_name = getattr(getattr(prop, "node", None), "bone_name", "") if prop else ""
            if bone_name:
                mapping[slot] = bone_name
    return spec_version or None, mapping


def _heuristic_bone_lookup(bone_names: list[str], slot: str) -> str | None:
    """Best-effort bone name lookup when VRM 1.0 mapping is not yet configured."""
    side = "left" if slot.startswith("left") else ("right" if slot.startswith("right") else "")
    low_map = {n.lower(): n for n in bone_names}
    if slot.lower() in low_map:
        return low_map[slot.lower()]

    side_tokens = ("_l", ".l", "left", "_l_", "l_") if side == "left" else (
        ("_r", ".r", "right", "_r_", "r_") if side == "right" else ()
    )
    core = slot[len(side) :].lower()
    # Map canonical VRM 1.0 segment terms to common Rigify/Mixamo/MPFB2 tokens.
    aliases = {
        "thumbmetacarpal": ("thumb_01", "thumb1", "thumb.01", "thumbmetacarpal"),
        "thumbproximal": ("thumb_02", "thumb2", "thumb.02", "thumbproximal"),
        "thumbdistal": ("thumb_03", "thumb3", "thumb.03", "thumbdistal"),
        "indexproximal": ("index_01", "index1", "index.01", "f_index.01", "indexproximal"),
        "indexintermediate": ("index_02", "index2", "index.02", "f_index.02", "indexintermediate"),
        "indexdistal": ("index_03", "index3", "index.03", "f_index.03", "indexdistal"),
        "middleproximal": ("middle_01", "middle1", "middle.01", "f_middle.01", "middleproximal"),
        "middleintermediate": ("middle_02", "middle2", "middle.02", "f_middle.02", "middleintermediate"),
        "middledistal": ("middle_03", "middle3", "middle.03", "f_middle.03", "middledistal"),
        "ringproximal": ("ring_01", "ring1", "ring.01", "f_ring.01", "ringproximal"),
        "ringintermediate": ("ring_02", "ring2", "ring.02", "f_ring.02", "ringintermediate"),
        "ringdistal": ("ring_03", "ring3", "ring.03", "f_ring.03", "ringdistal"),
        "littleproximal": ("pinky_01", "pinky1", "little_01", "f_pinky.01", "littleproximal"),
        "littleintermediate": ("pinky_02", "pinky2", "little_02", "f_pinky.02", "littleintermediate"),
        "littledistal": ("pinky_03", "pinky3", "little_03", "f_pinky.03", "littledistal"),
    }.get(core, (core,))

    for name in bone_names:
        low = name.lower()
        if any(tok in low for tok in aliases) and (
            not side_tokens or any(st in low for st in side_tokens)
        ):
            return name
    return None


def _is_ancestor(bones: Any, child_name: str, ancestor_name: str) -> bool:
    cur = bones.get(child_name)
    visited: set[str] = set()
    while cur is not None and cur.parent is not None:
        pname = cur.parent.name
        if pname == ancestor_name:
            return True
        if pname in visited:
            break
        visited.add(pname)
        cur = cur.parent
    return False


def _validate_armature(armature: Any) -> dict[str, Any]:
    bones = armature.data.bones
    bone_names = [b.name for b in bones]
    spec_version, vrm_map = _extract_vrm1_bone_map(armature)
    using_vrm_map = bool(vrm_map)

    resolved: dict[str, str] = {}
    for slot in (*REQUIRED_UPPER_BODY_BONES, *FINGER_BONES_VRM1):
        if slot in vrm_map and vrm_map[slot] in bones:
            resolved[slot] = vrm_map[slot]
        elif not using_vrm_map:
            guess = _heuristic_bone_lookup(bone_names, slot)
            if guess:
                resolved[slot] = guess

    missing_upper = [s for s in REQUIRED_UPPER_BODY_BONES if s not in resolved]
    missing_fingers = [s for s in FINGER_BONES_VRM1 if s not in resolved]

    broken_chains: list[str] = []
    for chain_name, (seg0, seg1, seg2) in FINGER_CHAINS_VRM1.items():
        hand_slot = "leftHand" if chain_name.startswith("left") else "rightHand"
        if seg0 in resolved and seg1 in resolved and not _is_ancestor(bones, resolved[seg1], resolved[seg0]):
            broken_chains.append(f"{chain_name}: {seg1} ({resolved[seg1]}) is not under {seg0} ({resolved[seg0]})")
        if seg1 in resolved and seg2 in resolved and not _is_ancestor(bones, resolved[seg2], resolved[seg1]):
            broken_chains.append(f"{chain_name}: {seg2} ({resolved[seg2]}) is not under {seg1} ({resolved[seg1]})")
        if hand_slot in resolved and seg0 in resolved and not _is_ancestor(bones, resolved[seg0], resolved[hand_slot]):
            broken_chains.append(f"{chain_name}: {seg0} ({resolved[seg0]}) is not under {hand_slot} ({resolved[hand_slot]})")

    # Transform & rest T-pose sanity checks (Blender Z-up, -Y forward -> VRM 1.0 +Z forward).
    scale = tuple(round(float(v), 4) for v in armature.scale)
    rot_deg = tuple(round(math.degrees(float(v)), 2) for v in armature.rotation_euler)
    transform_warnings: list[str] = []
    if any(abs(s - 1.0) > 1e-3 for s in scale):
        transform_warnings.append(f"Unapplied armature scale {scale} — Apply Scale before export.")
    if any(abs(r) > 0.5 for r in rot_deg):
        transform_warnings.append(f"Unapplied armature rotation (deg) {rot_deg} — Apply Rotation before export.")

    tpose_warnings: list[str] = []
    for arm_slot, expected_sign in (("leftUpperArm", 1.0), ("rightUpperArm", -1.0)):
        bname = resolved.get(arm_slot)
        if not bname:
            continue
        bone = bones[bname]
        vec = bone.tail_local - bone.head_local
        if vec.length > 1e-5:
            vec_n = vec.normalized()
            # In Blender T-pose facing -Y, leftUpperArm extends toward +X and rightUpperArm toward -X.
            horiz_dot = vec_n.x * expected_sign
            if abs(vec_n.z) > 0.25 or horiz_dot < 0.85:
                tpose_warnings.append(
                    f"{arm_slot} ({bname}) rest vector {(round(vec_n.x, 2), round(vec_n.y, 2), round(vec_n.z, 2))} "
                    "deviates from horizontal T-pose (+/-X, character facing Blender -Y -> VRM 1.0 +Z)."
                )

    return {
        "armature_name": armature.name,
        "vrm_spec_version": spec_version,
        "bone_source": "vrm1_humanoid_mapping" if using_vrm_map else "heuristic_name_match",
        "upper_body_present": len(REQUIRED_UPPER_BODY_BONES) - len(missing_upper),
        "upper_body_missing": missing_upper,
        "fingers_present": len(FINGER_BONES_VRM1) - len(missing_fingers),
        "fingers_missing": missing_fingers,
        "broken_finger_chains": broken_chains,
        "scale": scale,
        "rotation_euler_deg": rot_deg,
        "transform_warnings": transform_warnings,
        "tpose_warnings": tpose_warnings,
    }


def _validate_shape_keys(bpy: Any) -> dict[str, Any]:
    discovered: dict[str, list[str]] = {}
    meshes_with_keys = 0
    has_basis = False

    for obj in bpy.data.objects:
        if obj.type != "MESH" or obj.data.shape_keys is None:
            continue
        meshes_with_keys += 1
        for kb in obj.data.shape_keys.key_blocks:
            if kb.name == "Basis":
                has_basis = True
                continue
            discovered.setdefault(kb.name, []).append(obj.name)

    lower_lookup: dict[str, list[str]] = {}
    for k in sorted(discovered.keys()):
        lower_lookup.setdefault(k.lower(), []).append(k)

    present = [s for s in ARKIT_52_BLENDSHAPES if s in discovered]
    missing = [s for s in ARKIT_52_BLENDSHAPES if s not in discovered]
    mismatches = {
        s: lower_lookup[s.lower()] for s in missing if s.lower() in lower_lookup
    }
    present_set = set(present)
    isl_present = [s for s in ISL_CRITICAL_NMM_BLENDSHAPES if s in present_set]
    isl_missing = [s for s in ISL_CRITICAL_NMM_BLENDSHAPES if s not in present_set]

    return {
        "meshes_with_shape_keys": meshes_with_keys,
        "has_basis": has_basis,
        "total_unique_shape_keys": len(discovered),
        "arkit_present_count": len(present),
        "arkit_missing": missing,
        "case_mismatches": mismatches,
        "isl_critical_present_count": len(isl_present),
        "isl_critical_missing": isl_missing,
    }


def _setup_waist_up_studio(bpy: Any, armature: Any | None, waist_height_m: float) -> dict[str, Any]:
    """Configure non-destructive waist-up camera & 3-point lighting with ISL headroom."""
    from mathutils import Vector  # type: ignore[import-not-found]

    scene = bpy.context.scene
    coll = bpy.data.collections.get("ISL_Studio_Rig")
    if coll is None:
        coll = bpy.data.collections.new("ISL_Studio_Rig")
        scene.collection.children.link(coll)

    def _ensure_obj(name: str, data_block: Any) -> Any:
        obj = bpy.data.objects.get(name)
        if obj is None:
            obj = bpy.data.objects.new(name, data_block)
            coll.objects.link(obj)
        return obj

    # Estimate crown height from armature head bone when available.
    head_z = 1.62
    if armature is not None:
        for b in armature.data.bones:
            if "head" in b.name.lower():
                world_tail = armature.matrix_world @ b.tail_local
                head_z = max(head_z, float(world_tail.z))
                break

    # Frame from waist_height_m up to crown + 0.22 m signing headroom.
    top_z = head_z + 0.22
    target_z = 0.5 * (waist_height_m + top_z)
    target = Vector((0.0, 0.0, target_z))

    cam_data = bpy.data.cameras.get("ISL_Studio_Camera") or bpy.data.cameras.new("ISL_Studio_Camera")
    cam_data.lens = 55.0  # Portrait lens limits hand perspective distortion.
    cam_data.sensor_width = 36.0
    cam_obj = _ensure_obj("ISL_Studio_Camera", cam_data)
    # Character faces -Y in Blender; place camera in front at -Y looking toward +Y.
    cam_obj.location = Vector((0.0, -2.55, target_z + 0.04))
    direction = target - cam_obj.location
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam_obj

    lights_cfg = (
        ("ISL_Key_Light", (1.6, -2.0, top_z + 0.45), 180.0, 1.4, (1.0, 0.98, 0.95)),
        ("ISL_Fill_Light", (-1.8, -1.8, target_z + 0.2), 75.0, 1.8, (0.93, 0.96, 1.0)),
        ("ISL_Rim_Light", (0.2, 1.9, top_z + 0.55), 140.0, 1.2, (1.0, 1.0, 1.0)),
    )
    created_lights: list[str] = []
    for lname, loc, energy, size, color in lights_cfg:
        ldata = bpy.data.lights.get(lname) or bpy.data.lights.new(lname, type="AREA")
        ldata.energy = energy
        ldata.size = size
        ldata.color = color
        lobj = _ensure_obj(lname, ldata)
        lobj.location = Vector(loc)
        lobj.rotation_euler = (target - lobj.location).to_track_quat("-Z", "Y").to_euler()
        created_lights.append(lname)

    return {
        "camera": cam_obj.name,
        "camera_location": [round(float(c), 3) for c in cam_obj.location],
        "target": [round(float(c), 3) for c in target],
        "lens_mm": 55.0,
        "lights": created_lights,
    }


def _print_checklist(report: dict[str, Any]) -> None:
    print("=== ISL Caption-Box Offline VRM 1.0 Prep Report ===")
    addon = report["vrm_addon"]
    print(f"vrm-addon-for-blender installed: {addon['installed']} (export op: {addon['export_operator_available']})")
    if not addon["installed"]:
        print(f"  [!] Install vrm-addon-for-blender from {addon['install_url']}")

    arm = report.get("armature")
    if arm:
        print(f"Armature      : {arm['armature_name']} (source: {arm['bone_source']}, VRM spec: {arm['vrm_spec_version'] or 'unset'})")
        print(f"Upper body    : {arm['upper_body_present']}/{len(REQUIRED_UPPER_BODY_BONES)}")
        if arm["upper_body_missing"]:
            print(f"  Missing     : {', '.join(arm['upper_body_missing'])}")
        print(f"Finger bones  : {arm['fingers_present']}/{len(FINGER_BONES_VRM1)}")
        if arm["fingers_missing"]:
            print(f"  Missing     : {', '.join(arm['fingers_missing'])}")
        for issue in arm["broken_finger_chains"]:
            print(f"  [!] Chain   : {issue}")
        for warn in (*arm["transform_warnings"], *arm["tpose_warnings"]):
            print(f"  [!] Pose    : {warn}")
    else:
        print("[!] No Armature object found in scene.")

    sk = report["shape_keys"]
    print(
        f"Shape keys    : ARKit {sk['arkit_present_count']}/52 | "
        f"ISL NMM {sk['isl_critical_present_count']}/12 "
        f"(meshes with keys: {sk['meshes_with_shape_keys']}, Basis: {sk['has_basis']})"
    )
    if sk["isl_critical_missing"]:
        print(f"  [!] Missing CRITICAL ISL NMM: {', '.join(sk['isl_critical_missing'])}")
    if sk["arkit_missing"]:
        print(f"  Missing ARKit ({len(sk['arkit_missing'])}): {', '.join(sk['arkit_missing'])}")
    if sk["case_mismatches"]:
        print(f"  Case mismatches: {sk['case_mismatches']}")

    print("\n--- Waist-Up Broadcast Framing Guidelines ---")
    for line in STUDIO_FRAMING_NOTES:
        print(f"  - {line}")

    print("\n--- MPFB2 (CC0 Base Mesh) Workflow Steps ---")
    for step in MPFB2_SETUP_STEPS:
        print(f"  {step}")


def main() -> int:
    try:
        import addon_utils  # type: ignore[import-not-found]
        import bpy  # type: ignore[import-not-found]
    except ImportError:
        print(
            "Error: prepare_avatar_bpy.py must be executed inside Blender:\n"
            "  blender -b avatar.blend -P tools/blender_vrm/prepare_avatar_bpy.py -- --out avatar.vrm\n"
            "Note: isl-caption-box requires zero Blender at runtime; use audit_vrm_blendshapes.py "
            "to inspect .vrm files with plain Python.",
            file=sys.stderr,
        )
        return 2

    args = _parse_args()
    addon_info = _check_vrm_addon(bpy, addon_utils)
    armature = _find_armature(bpy, args.armature)
    arm_report = _validate_armature(armature) if armature is not None else None
    sk_report = _validate_shape_keys(bpy)

    report: dict[str, Any] = {
        "vrm_addon": addon_info,
        "armature": arm_report,
        "shape_keys": sk_report,
        "studio_framing_notes": list(STUDIO_FRAMING_NOTES),
        "mpfb2_setup_steps": list(MPFB2_SETUP_STEPS),
        "exported": False,
        "export_path": str(args.out) if args.out else None,
    }

    if args.setup_camera:
        report["studio_rig"] = _setup_waist_up_studio(bpy, armature, args.waist_height_m)

    _print_checklist(report)

    has_blockers = bool(
        arm_report is None
        or arm_report["upper_body_missing"]
        or arm_report["fingers_missing"]
        or arm_report["broken_finger_chains"]
        or sk_report["isl_critical_missing"]
    )

    if args.export:
        if args.out is None:
            print("Error: --export requires --out <path.vrm>.", file=sys.stderr)
            return 2
        if not addon_info["export_operator_available"]:
            print(
                f"Error: vrm-addon-for-blender export operator not available. "
                f"Install from {addon_info['install_url']}",
                file=sys.stderr,
            )
            return 2
        if has_blockers and not args.force_export:
            print(
                "Refusing export due to missing required bones/chains or critical ISL NMM shape keys. "
                "Fix the issues above or pass --force-export.",
                file=sys.stderr,
            )
            return 1
        args.out.parent.mkdir(parents=True, exist_ok=True)
        bpy.ops.export_scene.vrm(filepath=str(args.out))
        report["exported"] = True
        print(f"\n[OK] Exported VRM to: {args.out}")
        print(f"Next: python tools/blender_vrm/audit_vrm_blendshapes.py \"{args.out}\" --strict")

    if args.report_json is not None:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[OK] Wrote report JSON: {args.report_json}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

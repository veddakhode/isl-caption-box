#!/usr/bin/env python3
"""Pure-stdlib VRM / GLB avatar auditor for ISL caption-box assets.

Parses the binary glTF 2.0 (`.glb` / `.vrm`) container and its JSON chunk
(`0x4E4F534A`) directly using only the Python 3.11+ standard library. No
Blender installation or third-party packages are required.

Checks:
  1. Spec version: VRM 1.0 (`extensions.VRMC_vrm`), VRM 0.x (`extensions.VRM`),
     or plain GLB.
  2. Required/recommended upper-body humanoid bones and all 30 finger phalanx
     bones (15 left + 15 right).
  3. VRM 1.0 preset expressions (with VRM 0.x blendShapeGroup compatibility).
  4. Exact coverage of all 52 ARKit facial blendshapes, highlighting the
     12-shape critical ISL Non-Manual Marker (NMM) subset.
  5. Embedded license metadata flags (warns loudly on `AvatarSample`, non-CC0,
     non-commercial, or redistribution-restricted terms).

Usage:
  python audit_vrm_blendshapes.py path/to/avatar.vrm
  python audit_vrm_blendshapes.py path/to/avatar.vrm --json
  python audit_vrm_blendshapes.py path/to/avatar.vrm --strict
  python audit_vrm_blendshapes.py --self-test
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
from pathlib import Path
from typing import Any

# glTF 2.0 binary container constants.
GLB_MAGIC = 0x46546C67  # b"glTF"
GLB_VERSION_2 = 2
CHUNK_TYPE_JSON = 0x4E4F534A  # b"JSON"
CHUNK_TYPE_BIN = 0x004E4942  # b"BIN\x00"

# Humanoid upper-body bones (VRM 1.0 canonical names; same names apply in VRM 0.x).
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

RECOMMENDED_UPPER_BODY_BONES: tuple[str, ...] = (
    "chest",
    "upperChest",
    "neck",
    "leftShoulder",
    "rightShoulder",
    "leftEye",
    "rightEye",
)

# 30 finger phalanx bones (15 left + 15 right).
# Note: VRM 1.0 renamed thumbIntermediate -> thumbMetacarpal (proximal stays,
# metacarpal is the base thumb segment). VRM 0.x uses thumbProximal/Intermediate/Distal.
FINGER_BONES_VRM1: tuple[str, ...] = (
    "leftThumbMetacarpal",
    "leftThumbProximal",
    "leftThumbDistal",
    "leftIndexProximal",
    "leftIndexIntermediate",
    "leftIndexDistal",
    "leftMiddleProximal",
    "leftMiddleIntermediate",
    "leftMiddleDistal",
    "leftRingProximal",
    "leftRingIntermediate",
    "leftRingDistal",
    "leftLittleProximal",
    "leftLittleIntermediate",
    "leftLittleDistal",
    "rightThumbMetacarpal",
    "rightThumbProximal",
    "rightThumbDistal",
    "rightIndexProximal",
    "rightIndexIntermediate",
    "rightIndexDistal",
    "rightMiddleProximal",
    "rightMiddleIntermediate",
    "rightMiddleDistal",
    "rightRingProximal",
    "rightRingIntermediate",
    "rightRingDistal",
    "rightLittleProximal",
    "rightLittleIntermediate",
    "rightLittleDistal",
)

FINGER_BONES_VRM0: tuple[str, ...] = (
    "leftThumbProximal",
    "leftThumbIntermediate",
    "leftThumbDistal",
    "leftIndexProximal",
    "leftIndexIntermediate",
    "leftIndexDistal",
    "leftMiddleProximal",
    "leftMiddleIntermediate",
    "leftMiddleDistal",
    "leftRingProximal",
    "leftRingIntermediate",
    "leftRingDistal",
    "leftLittleProximal",
    "leftLittleIntermediate",
    "leftLittleDistal",
    "rightThumbProximal",
    "rightThumbIntermediate",
    "rightThumbDistal",
    "rightIndexProximal",
    "rightIndexIntermediate",
    "rightIndexDistal",
    "rightMiddleProximal",
    "rightMiddleIntermediate",
    "rightMiddleDistal",
    "rightRingProximal",
    "rightRingIntermediate",
    "rightRingDistal",
    "rightLittleProximal",
    "rightLittleIntermediate",
    "rightLittleDistal",
)

# All 18 canonical VRM 1.0 preset expressions.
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

# Mapping from VRM 0.x blendShapeGroup presetName (lowercased) to VRM 1.0 preset.
VRM0_TO_VRM1_PRESET: dict[str, str] = {
    "joy": "happy",
    "angry": "angry",
    "sorrow": "sad",
    "fun": "relaxed",
    "surprised": "surprised",
    "a": "aa",
    "i": "ih",
    "u": "ou",
    "e": "ee",
    "o": "oh",
    "blink": "blink",
    "blink_l": "blinkLeft",
    "blink_r": "blinkRight",
    "lookup": "lookUp",
    "lookdown": "lookDown",
    "lookleft": "lookLeft",
    "lookright": "lookRight",
    "neutral": "neutral",
}

# Exact 52 canonical Apple ARKit facial blendshapes.
ARKIT_52_BLENDSHAPES: tuple[str, ...] = (
    # Eyes (14)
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
    # Jaw (4)
    "jawForward",
    "jawLeft",
    "jawRight",
    "jawOpen",
    # Mouth (23)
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
    # Brows (5)
    "browDownLeft",
    "browDownRight",
    "browInnerUp",
    "browOuterUpLeft",
    "browOuterUpRight",
    # Cheeks (3)
    "cheekPuff",
    "cheekSquintLeft",
    "cheekSquintRight",
    # Nose (2)
    "noseSneerLeft",
    "noseSneerRight",
    # Tongue (1)
    "tongueOut",
)

# Critical ISL Non-Manual Marker (NMM) blendshape subset (12 shapes).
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

# Lower-cased substrings that mark restricted or sample licenses.
RESTRICTED_LICENSE_NAME_HINTS: tuple[str, ...] = (
    "avatarsample",
    "avatar_sample",
    "vroid_sample",
    "vroid sample",
)

RESTRICTED_VRM0_LICENSES: tuple[str, ...] = (
    "redistribution_prohibited",
    "cc_by_nc",
    "cc_by_nd",
    "cc_by_nc_sa",
    "cc_by_nc_nd",
    "other",
)


class GlbFormatError(ValueError):
    """Raised when binary input is not a valid glTF 2.0 / GLB container."""


def parse_glb_bytes(data: bytes) -> dict[str, Any]:
    """Parse a GLB/VRM byte buffer and return the decoded glTF JSON document."""
    if len(data) < 12:
        raise GlbFormatError(f"File too small for GLB header ({len(data)} bytes < 12).")

    magic, version, total_length = struct.unpack_from("<III", data, 0)
    if magic != GLB_MAGIC:
        raise GlbFormatError(
            f"Invalid GLB magic 0x{magic:08X} (expected 0x{GLB_MAGIC:08X} 'glTF')."
        )
    if version != GLB_VERSION_2:
        raise GlbFormatError(f"Unsupported glTF binary version {version} (expected 2).")
    if total_length > len(data):
        raise GlbFormatError(
            f"Truncated GLB: header declares {total_length} bytes, buffer has {len(data)}."
        )

    offset = 12
    limit = min(total_length, len(data))
    json_payload: bytes | None = None

    while offset < limit:
        if offset + 8 > limit:
            raise GlbFormatError(f"Truncated chunk header at byte offset {offset}.")
        chunk_length, chunk_type = struct.unpack_from("<II", data, offset)
        offset += 8
        if offset + chunk_length > limit:
            raise GlbFormatError(
                f"Truncated chunk 0x{chunk_type:08X} at offset {offset} "
                f"(declares {chunk_length} bytes, only {limit - offset} available)."
            )
        if chunk_type == CHUNK_TYPE_JSON and json_payload is None:
            json_payload = data[offset : offset + chunk_length]
        offset += chunk_length

    if json_payload is None:
        raise GlbFormatError(
            f"No glTF JSON chunk (0x{CHUNK_TYPE_JSON:08X}) found in GLB container."
        )

    try:
        decoded = json_payload.decode("utf-8").strip("\x00 \t\r\n")
        gltf = json.loads(decoded)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise GlbFormatError(f"Failed to decode glTF JSON chunk: {exc}") from exc

    if not isinstance(gltf, dict):
        raise GlbFormatError("Decoded glTF JSON root must be an object.")
    return gltf


def build_glb_bytes(gltf: dict[str, Any], bin_chunk: bytes = b"") -> bytes:
    """Pack a glTF JSON dict (and optional BIN payload) into a valid GLB 2.0 buffer."""
    json_bytes = json.dumps(gltf, separators=(",", ":")).encode("utf-8")
    json_pad = (4 - (len(json_bytes) % 4)) % 4
    json_padded = json_bytes + (b" " * json_pad)

    chunks = [struct.pack("<II", len(json_padded), CHUNK_TYPE_JSON), json_padded]

    if bin_chunk:
        bin_pad = (4 - (len(bin_chunk) % 4)) % 4
        bin_padded = bin_chunk + (b"\x00" * bin_pad)
        chunks.extend([struct.pack("<II", len(bin_padded), CHUNK_TYPE_BIN), bin_padded])

    body = b"".join(chunks)
    header = struct.pack("<III", GLB_MAGIC, GLB_VERSION_2, 12 + len(body))
    return header + body


def _detect_format(gltf: dict[str, Any]) -> tuple[str, str | None]:
    extensions = gltf.get("extensions") or {}
    if isinstance(extensions, dict):
        vrm1 = extensions.get("VRMC_vrm")
        if isinstance(vrm1, dict):
            spec = vrm1.get("specVersion")
            return "VRM 1.0", str(spec) if spec is not None else "1.0"
        vrm0 = extensions.get("VRM")
        if isinstance(vrm0, dict):
            spec = vrm0.get("specVersion")
            return "VRM 0.x", str(spec) if spec is not None else "0.x"
    return "GLB", None


def _collect_human_bones(gltf: dict[str, Any], fmt: str) -> tuple[dict[str, int], list[str]]:
    """Return (mapped_bones -> node_index, invalid_node_ref_names)."""
    extensions = gltf.get("extensions") or {}
    nodes = gltf.get("nodes") or []
    node_count = len(nodes) if isinstance(nodes, list) else 0
    bones: dict[str, int] = {}
    invalid_refs: list[str] = []

    if fmt == "VRM 1.0":
        raw = ((extensions.get("VRMC_vrm") or {}).get("humanoid") or {}).get("humanBones") or {}
        if isinstance(raw, dict):
            for bone_name, entry in raw.items():
                if not isinstance(entry, dict):
                    continue
                node_idx = entry.get("node")
                if isinstance(node_idx, int) and 0 <= node_idx < node_count:
                    bones[bone_name] = node_idx
                else:
                    invalid_refs.append(bone_name)
    elif fmt == "VRM 0.x":
        raw = ((extensions.get("VRM") or {}).get("humanoid") or {}).get("humanBones") or []
        if isinstance(raw, list):
            for entry in raw:
                if not isinstance(entry, dict):
                    continue
                bone_name = entry.get("bone")
                node_idx = entry.get("node")
                if not isinstance(bone_name, str):
                    continue
                if isinstance(node_idx, int) and 0 <= node_idx < node_count:
                    bones[bone_name] = node_idx
                else:
                    invalid_refs.append(bone_name)

    return bones, sorted(invalid_refs)


def _audit_bones(gltf: dict[str, Any], fmt: str) -> dict[str, Any]:
    mapped_bones, invalid_refs = _collect_human_bones(gltf, fmt)
    finger_expected = FINGER_BONES_VRM0 if fmt == "VRM 0.x" else FINGER_BONES_VRM1

    present_req = [b for b in REQUIRED_UPPER_BODY_BONES if b in mapped_bones]
    missing_req = [b for b in REQUIRED_UPPER_BODY_BONES if b not in mapped_bones]

    present_rec = [b for b in RECOMMENDED_UPPER_BODY_BONES if b in mapped_bones]
    missing_rec = [b for b in RECOMMENDED_UPPER_BODY_BONES if b not in mapped_bones]

    left_expected = [b for b in finger_expected if b.startswith("left")]
    right_expected = [b for b in finger_expected if b.startswith("right")]

    left_present = [b for b in left_expected if b in mapped_bones]
    left_missing = [b for b in left_expected if b not in mapped_bones]
    right_present = [b for b in right_expected if b in mapped_bones]
    right_missing = [b for b in right_expected if b not in mapped_bones]

    result: dict[str, Any] = {
        "has_humanoid_mapping": fmt in ("VRM 1.0", "VRM 0.x") and bool(mapped_bones),
        "total_mapped_bones": len(mapped_bones),
        "invalid_node_refs": invalid_refs,
        "required_upper_body": {
            "expected": len(REQUIRED_UPPER_BODY_BONES),
            "present_count": len(present_req),
            "present": present_req,
            "missing": missing_req,
        },
        "recommended_upper_body": {
            "expected": len(RECOMMENDED_UPPER_BODY_BONES),
            "present_count": len(present_rec),
            "present": present_rec,
            "missing": missing_rec,
        },
        "fingers": {
            "schema": "VRM 0.x (thumbIntermediate)" if fmt == "VRM 0.x" else "VRM 1.0 (thumbMetacarpal)",
            "expected": len(finger_expected),
            "present_count": len(left_present) + len(right_present),
            "left_present_count": len(left_present),
            "right_present_count": len(right_present),
            "left_missing": left_missing,
            "right_missing": right_missing,
            "missing": left_missing + right_missing,
        },
    }

    if fmt == "GLB":
        nodes = gltf.get("nodes") or []
        node_names = [n.get("name", "") for n in nodes if isinstance(n, dict) and n.get("name")]
        result["plain_glb_node_count"] = len(node_names)

    return result


def _audit_expressions(gltf: dict[str, Any], fmt: str) -> dict[str, Any]:
    extensions = gltf.get("extensions") or {}
    present_bound: list[str] = []
    present_unbound: list[str] = []
    custom_names: list[str] = []

    if fmt == "VRM 1.0":
        expr = (extensions.get("VRMC_vrm") or {}).get("expressions") or {}
        preset = expr.get("preset") or {}
        if isinstance(preset, dict):
            for name in VRM1_PRESET_EXPRESSIONS:
                if name in preset and isinstance(preset[name], dict):
                    cfg = preset[name]
                    has_binds = bool(
                        cfg.get("morphTargetBinds")
                        or cfg.get("materialColorBinds")
                        or cfg.get("textureTransformBinds")
                    )
                    if has_binds:
                        present_bound.append(name)
                    else:
                        present_unbound.append(name)
        custom = expr.get("custom") or {}
        if isinstance(custom, dict):
            custom_names = sorted(k for k in custom.keys() if isinstance(k, str))
    elif fmt == "VRM 0.x":
        groups = ((extensions.get("VRM") or {}).get("blendShapeMaster") or {}).get(
            "blendShapeGroups"
        ) or []
        if isinstance(groups, list):
            seen_presets: dict[str, bool] = {}
            for grp in groups:
                if not isinstance(grp, dict):
                    continue
                preset_key = str(grp.get("presetName") or "").strip().lower()
                grp_name = str(grp.get("name") or "").strip()
                has_binds = bool(grp.get("binds") or grp.get("materialValues"))
                mapped = VRM0_TO_VRM1_PRESET.get(preset_key)
                if mapped:
                    seen_presets[mapped] = seen_presets.get(mapped, False) or has_binds
                elif grp_name:
                    custom_names.append(grp_name)
            for name in VRM1_PRESET_EXPRESSIONS:
                if name in seen_presets:
                    if seen_presets[name]:
                        present_bound.append(name)
                    else:
                        present_unbound.append(name)
            custom_names = sorted(set(custom_names))

    present_all = set(present_bound) | set(present_unbound)
    missing = [name for name in VRM1_PRESET_EXPRESSIONS if name not in present_all]

    return {
        "expected_presets": len(VRM1_PRESET_EXPRESSIONS),
        "present_count": len(present_all),
        "bound_count": len(present_bound),
        "unbound_count": len(present_unbound),
        "present_bound": present_bound,
        "present_unbound": present_unbound,
        "missing": missing,
        "custom_count": len(custom_names),
        "custom_names": custom_names,
    }


def _collect_blendshape_sources(gltf: dict[str, Any], fmt: str) -> dict[str, set[str]]:
    sources: dict[str, set[str]] = {}

    def _add(name: Any, source: str) -> None:
        if isinstance(name, str) and name:
            sources.setdefault(name, set()).add(source)

    meshes = gltf.get("meshes") or []
    if isinstance(meshes, list):
        for mesh in meshes:
            if not isinstance(mesh, dict):
                continue
            extras = mesh.get("extras") or {}
            if isinstance(extras, dict):
                target_names = extras.get("targetNames")
                if isinstance(target_names, list):
                    for tname in target_names:
                        _add(tname, "morph_targets")
            primitives = mesh.get("primitives") or []
            if isinstance(primitives, list):
                for prim in primitives:
                    if not isinstance(prim, dict):
                        continue
                    pextras = prim.get("extras") or {}
                    if isinstance(pextras, dict):
                        ptargets = pextras.get("targetNames")
                        if isinstance(ptargets, list):
                            for tname in ptargets:
                                _add(tname, "primitive_morph_targets")

    extensions = gltf.get("extensions") or {}
    if fmt == "VRM 1.0":
        custom = ((extensions.get("VRMC_vrm") or {}).get("expressions") or {}).get("custom") or {}
        if isinstance(custom, dict):
            for name in custom.keys():
                _add(name, "vrm_custom_expressions")
    elif fmt == "VRM 0.x":
        groups = ((extensions.get("VRM") or {}).get("blendShapeMaster") or {}).get(
            "blendShapeGroups"
        ) or []
        if isinstance(groups, list):
            for grp in groups:
                if isinstance(grp, dict):
                    _add(grp.get("name"), "vrm0_blend_shape_groups")

    return sources


def _audit_arkit(gltf: dict[str, Any], fmt: str) -> dict[str, Any]:
    sources = _collect_blendshape_sources(gltf, fmt)
    lower_lookup: dict[str, list[str]] = {}
    for discovered in sorted(sources.keys()):
        lower_lookup.setdefault(discovered.lower(), []).append(discovered)

    present_exact: list[str] = []
    missing_exact: list[str] = []
    case_mismatches: dict[str, list[str]] = {}
    source_breakdown: dict[str, int] = {
        "morph_targets": 0,
        "primitive_morph_targets": 0,
        "vrm_custom_expressions": 0,
        "vrm0_blend_shape_groups": 0,
    }

    for shape in ARKIT_52_BLENDSHAPES:
        if shape in sources:
            present_exact.append(shape)
            for src in sources[shape]:
                source_breakdown[src] = source_breakdown.get(src, 0) + 1
        else:
            missing_exact.append(shape)
            alts = lower_lookup.get(shape.lower())
            if alts:
                case_mismatches[shape] = alts

    present_set = set(present_exact)
    isl_present = [s for s in ISL_CRITICAL_NMM_BLENDSHAPES if s in present_set]
    isl_missing = [s for s in ISL_CRITICAL_NMM_BLENDSHAPES if s not in present_set]

    return {
        "expected": len(ARKIT_52_BLENDSHAPES),
        "present_count": len(present_exact),
        "missing_count": len(missing_exact),
        "present": present_exact,
        "missing": missing_exact,
        "case_mismatches": case_mismatches,
        "source_breakdown": source_breakdown,
        "total_discovered_targets": len(sources),
        "isl_critical_nmm": {
            "expected": len(ISL_CRITICAL_NMM_BLENDSHAPES),
            "present_count": len(isl_present),
            "present": isl_present,
            "missing": isl_missing,
        },
    }


def _is_cc0_text(value: str) -> bool:
    low = value.lower()
    return (
        "creativecommons.org/publicdomain/zero" in low
        or "cc0-1.0" in low
        or low.strip() in ("cc0", "cc0 1.0", "cc0-1.0", "cc_0", "public domain")
    )


def _audit_license(
    gltf: dict[str, Any], fmt: str, source_name: str | None = None
) -> dict[str, Any]:
    extensions = gltf.get("extensions") or {}
    warnings: list[str] = []
    meta_summary: dict[str, Any] = {}
    is_cc0 = False
    has_avatar_sample = False
    redistribution_restricted = False
    commercial_restricted = False

    haystack_parts: list[str] = []
    if source_name:
        haystack_parts.append(source_name)

    if fmt == "VRM 1.0":
        meta = (extensions.get("VRMC_vrm") or {}).get("meta")
        if not isinstance(meta, dict):
            warnings.append("Missing VRMC_vrm.meta — license and redistribution rights unknown.")
        else:
            license_url = str(meta.get("licenseUrl") or "")
            other_license_url = str(meta.get("otherLicenseUrl") or "")
            authors = meta.get("authors") or []
            if isinstance(authors, str):
                authors = [authors]
            meta_summary = {
                "name": meta.get("name"),
                "version": meta.get("version"),
                "authors": authors,
                "copyrightInformation": meta.get("copyrightInformation"),
                "licenseUrl": license_url or None,
                "otherLicenseUrl": other_license_url or None,
                "avatarPermission": meta.get("avatarPermission"),
                "commercialUsage": meta.get("commercialUsage"),
                "allowRedistribution": meta.get("allowRedistribution"),
                "modification": meta.get("modification"),
                "creditNotation": meta.get("creditNotation"),
            }
            for field in (
                meta.get("name"),
                meta.get("copyrightInformation"),
                meta.get("contactInformation"),
                meta.get("references"),
                license_url,
                other_license_url,
                *authors,
            ):
                if isinstance(field, str):
                    haystack_parts.append(field)
                elif isinstance(field, list):
                    haystack_parts.extend(str(item) for item in field)

            if _is_cc0_text(license_url) or _is_cc0_text(other_license_url):
                is_cc0 = True
            else:
                warnings.append(
                    f"Non-CC0 licenseUrl ({license_url or 'unset'}); verify rights before bundling or redistributing."
                )

            if meta.get("allowRedistribution") is False:
                redistribution_restricted = True
                warnings.append(
                    "Redistribution restricted: meta.allowRedistribution is false."
                )
            elif meta.get("allowRedistribution") is None and not is_cc0:
                warnings.append(
                    "Redistribution flag unset (meta.allowRedistribution is missing); assume restricted until verified."
                )

            commercial = meta.get("commercialUsage")
            if commercial == "personalNonProfit":
                commercial_restricted = True
                warnings.append(
                    "Commercial usage restricted: meta.commercialUsage is 'personalNonProfit'."
                )
            elif commercial == "personalProfit":
                warnings.append(
                    "Commercial usage is 'personalProfit' only (not 'corporation'); verify corporate/org use."
                )
            elif commercial is None and not is_cc0:
                warnings.append("Commercial usage flag unset (meta.commercialUsage is missing).")

            modification = meta.get("modification")
            if modification == "prohibited":
                warnings.append("Modification prohibited: meta.modification is 'prohibited'.")

            credit = meta.get("creditNotation")
            if credit == "required" and not is_cc0:
                warnings.append("Attribution required: meta.creditNotation is 'required'.")

    elif fmt == "VRM 0.x":
        meta = (extensions.get("VRM") or {}).get("meta")
        if not isinstance(meta, dict):
            warnings.append("Missing VRM.meta — license and redistribution rights unknown.")
        else:
            license_name = str(meta.get("licenseName") or "")
            other_url = str(meta.get("otherPermissionUrl") or "")
            other_license_url = str(meta.get("otherLicenseUrl") or "")
            # Note: 'commercialUssageName' (double 's') is the actual VRM 0.x spec field name.
            commercial_raw = meta.get("commercialUssageName")
            meta_summary = {
                "title": meta.get("title"),
                "version": meta.get("version"),
                "author": meta.get("author"),
                "reference": meta.get("reference"),
                "licenseName": license_name or None,
                "otherPermissionUrl": other_url or None,
                "otherLicenseUrl": other_license_url or None,
                "allowedUserName": meta.get("allowedUserName"),
                "commercialUssageName": commercial_raw,
            }
            for field in (
                meta.get("title"),
                meta.get("author"),
                meta.get("reference"),
                meta.get("contactInformation"),
                license_name,
                other_url,
                other_license_url,
            ):
                if isinstance(field, str):
                    haystack_parts.append(field)

            if _is_cc0_text(license_name) or _is_cc0_text(other_license_url):
                is_cc0 = True
            else:
                warnings.append(
                    f"Non-CC0 VRM 0.x licenseName ({license_name or 'unset'}); verify rights before bundling or redistributing."
                )

            low_lic = license_name.lower()
            if any(token in low_lic for token in RESTRICTED_VRM0_LICENSES):
                redistribution_restricted = True
                warnings.append(
                    f"Redistribution or derivative use restricted by VRM 0.x licenseName='{license_name}'."
                )

            if str(commercial_raw or "").lower() == "disallow":
                commercial_restricted = True
                warnings.append(
                    "Commercial usage restricted: VRM 0.x commercialUssageName is 'Disallow'."
                )
    else:
        warnings.append(
            "Plain GLB container has no embedded VRM meta — verify license externally before redistribution."
        )

    joined_haystack = " ".join(haystack_parts).lower()
    if any(hint in joined_haystack for hint in RESTRICTED_LICENSE_NAME_HINTS):
        has_avatar_sample = True
        redistribution_restricted = True
        warnings.insert(
            0,
            "AVATARSAMPLE DETECTED: Pixiv/VRoid AvatarSample assets are NOT CC0 and restrict redistribution; do NOT ship in production builds.",
        )

    return {
        "meta": meta_summary,
        "is_cc0": is_cc0,
        "avatar_sample_detected": has_avatar_sample,
        "redistribution_restricted": redistribution_restricted,
        "commercial_restricted": commercial_restricted,
        "warnings": warnings,
    }


def audit_gltf(gltf: dict[str, Any], source_name: str | None = None) -> dict[str, Any]:
    """Run all VRM/GLB checks on an already-parsed glTF JSON document."""
    fmt, spec_version = _detect_format(gltf)
    bones = _audit_bones(gltf, fmt)
    expressions = _audit_expressions(gltf, fmt)
    arkit = _audit_arkit(gltf, fmt)
    license_info = _audit_license(gltf, fmt, source_name=source_name)

    asset = gltf.get("asset") or {}
    return {
        "source": source_name,
        "format": fmt,
        "spec_version": spec_version,
        "generator": asset.get("generator") if isinstance(asset, dict) else None,
        "gltf_version": asset.get("version") if isinstance(asset, dict) else None,
        "bones": bones,
        "expressions": expressions,
        "arkit_52": arkit,
        "license": license_info,
    }


def audit_file(path: Path) -> dict[str, Any]:
    """Read and audit a `.vrm` or `.glb` file from disk."""
    data = path.read_bytes()
    gltf = parse_glb_bytes(data)
    return audit_gltf(gltf, source_name=path.name)


def _format_human_report(report: dict[str, Any]) -> str:
    lines: list[str] = []
    source = report.get("source") or "<in-memory>"
    spec = report.get("spec_version")
    spec_label = f" (specVersion {spec})" if spec else ""
    lines.append(f"=== VRM / GLB Audit: {source} ===")
    lines.append(f"Format   : {report['format']}{spec_label}")
    if report.get("generator"):
        lines.append(f"Generator: {report['generator']}")

    # License warnings FIRST so restricted assets stand out loudly.
    lic = report["license"]
    lines.append("")
    lines.append("[License & Provenance]")
    meta = lic.get("meta") or {}
    if meta:
        title = meta.get("name") or meta.get("title") or "(unnamed)"
        authors = meta.get("authors") or ([meta["author"]] if meta.get("author") else [])
        lines.append(f"  Asset  : {title}")
        if authors:
            lines.append(f"  Authors: {', '.join(str(a) for a in authors)}")
        lic_ref = meta.get("licenseUrl") or meta.get("licenseName") or "(unset)"
        lines.append(f"  License: {lic_ref} (CC0 detected: {'yes' if lic['is_cc0'] else 'NO'})")
    if lic["warnings"]:
        for warn in lic["warnings"]:
            lines.append(f"  [!] WARNING: {warn}")
    else:
        lines.append("  [OK] CC0 detected with no redistribution/commercial warnings.")

    # Humanoid bones + 30 finger phalanges.
    bones = report["bones"]
    req = bones["required_upper_body"]
    rec = bones["recommended_upper_body"]
    fing = bones["fingers"]
    lines.append("")
    lines.append("[Humanoid Bones]")
    if not bones["has_humanoid_mapping"]:
        lines.append("  [!] No VRM humanoid bone mapping found.")
        if "plain_glb_node_count" in bones:
            lines.append(f"      Named glTF nodes present: {bones['plain_glb_node_count']}")
    lines.append(f"  Upper-body required   : {req['present_count']}/{req['expected']}")
    if req["missing"]:
        lines.append(f"    Missing required    : {', '.join(req['missing'])}")
    lines.append(f"  Upper-body recommended: {rec['present_count']}/{rec['expected']}")
    if rec["missing"]:
        lines.append(f"    Missing recommended : {', '.join(rec['missing'])}")
    lines.append(
        f"  Finger phalanges (30) : {fing['present_count']}/{fing['expected']} "
        f"(L {fing['left_present_count']}/15, R {fing['right_present_count']}/15) [{fing['schema']}]"
    )
    if fing["missing"]:
        lines.append(f"    Missing fingers     : {', '.join(fing['missing'])}")
    if bones["invalid_node_refs"]:
        lines.append(
            f"  [!] Invalid node refs : {', '.join(bones['invalid_node_refs'])}"
        )

    # VRM 1.0 preset expressions.
    expr = report["expressions"]
    lines.append("")
    lines.append("[VRM Preset Expressions]")
    lines.append(
        f"  Presets present: {expr['present_count']}/{expr['expected_presets']} "
        f"(bound: {expr['bound_count']}, unbound empty: {expr['unbound_count']})"
    )
    if expr["present_unbound"]:
        lines.append(f"    Unbound stubs: {', '.join(expr['present_unbound'])}")
    if expr["missing"]:
        lines.append(f"    Missing      : {', '.join(expr['missing'])}")
    if expr["custom_count"]:
        lines.append(f"  Custom exprs   : {expr['custom_count']}")

    # ARKit 52 blendshapes + ISL critical subset.
    arkit = report["arkit_52"]
    isl = arkit["isl_critical_nmm"]
    lines.append("")
    lines.append("[ARKit 52 Blendshapes]")
    lines.append(
        f"  Exact coverage : {arkit['present_count']}/{arkit['expected']} "
        f"(discovered total targets/exprs: {arkit['total_discovered_targets']})"
    )
    lines.append(f"  ISL NMM subset : {isl['present_count']}/{isl['expected']} critical shapes")
    if isl["missing"]:
        lines.append(f"  [!] Missing CRITICAL ISL NMM: {', '.join(isl['missing'])}")
    else:
        lines.append("  [OK] All 12 critical ISL NMM blendshapes present.")
    if arkit["missing"]:
        lines.append(f"  Missing ARKit ({arkit['missing_count']}): {', '.join(arkit['missing'])}")
    if arkit["case_mismatches"]:
        pairs = [f"{k} (found: {', '.join(v)})" for k, v in arkit["case_mismatches"].items()]
        lines.append(f"  Case mismatches: {'; '.join(pairs)}")

    return "\n".join(lines)


def _has_strict_failures(report: dict[str, Any]) -> bool:
    bones = report["bones"]
    arkit = report["arkit_52"]
    lic = report["license"]
    return bool(
        report["format"] != "VRM 1.0"
        or bones["required_upper_body"]["missing"]
        or bones["fingers"]["missing"]
        or bones["invalid_node_refs"]
        or arkit["isl_critical_nmm"]["missing"]
        or lic["warnings"]
    )


def _make_synthetic_vrm1(
    *,
    name: str,
    license_url: str,
    allow_redistribution: bool,
    commercial_usage: str,
    omit_fingers: tuple[str, ...] = (),
    target_names: list[str] | None = None,
    unbound_presets: tuple[str, ...] = (),
    omit_presets: tuple[str, ...] = (),
) -> bytes:
    """Create a synthetic in-memory VRM 1.0 GLB buffer for self-testing."""
    all_bones = list(REQUIRED_UPPER_BODY_BONES) + list(RECOMMENDED_UPPER_BODY_BONES)
    all_bones.extend(b for b in FINGER_BONES_VRM1 if b not in omit_fingers)

    nodes = [{"name": bone} for bone in all_bones]
    human_bones = {bone: {"node": idx} for idx, bone in enumerate(all_bones)}

    preset_map: dict[str, Any] = {}
    for pname in VRM1_PRESET_EXPRESSIONS:
        if pname in omit_presets:
            continue
        if pname in unbound_presets:
            preset_map[pname] = {"morphTargetBinds": []}
        else:
            preset_map[pname] = {
                "morphTargetBinds": [{"node": 0, "index": 0, "weight": 1.0}]
            }

    gltf: dict[str, Any] = {
        "asset": {"version": "2.0", "generator": "audit_vrm_blendshapes self-test"},
        "nodes": nodes,
        "meshes": [
            {
                "name": "FaceMesh",
                "extras": {"targetNames": target_names if target_names is not None else list(ARKIT_52_BLENDSHAPES)},
                "primitives": [{"attributes": {"POSITION": 0}}],
            }
        ],
        "extensionsUsed": ["VRMC_vrm"],
        "extensions": {
            "VRMC_vrm": {
                "specVersion": "1.0",
                "meta": {
                    "name": name,
                    "version": "1.0.0",
                    "authors": ["SelfTest Author"],
                    "licenseUrl": license_url,
                    "allowRedistribution": allow_redistribution,
                    "commercialUsage": commercial_usage,
                    "modification": "allowModificationRedistribution"
                    if allow_redistribution
                    else "prohibited",
                    "creditNotation": "unnecessary" if _is_cc0_text(license_url) else "required",
                },
                "humanoid": {"humanBones": human_bones},
                "expressions": {"preset": preset_map, "custom": {}},
            }
        },
    }
    return build_glb_bytes(gltf, bin_chunk=b"\x01\x02\x03")


def _make_synthetic_vrm0() -> bytes:
    all_bones = list(REQUIRED_UPPER_BODY_BONES) + list(FINGER_BONES_VRM0)
    nodes = [{"name": bone} for bone in all_bones]
    gltf = {
        "asset": {"version": "2.0", "generator": "vrm0 self-test"},
        "nodes": nodes,
        "meshes": [{"name": "Head", "extras": {"targetNames": list(ISL_CRITICAL_NMM_BLENDSHAPES)}}],
        "extensionsUsed": ["VRM"],
        "extensions": {
            "VRM": {
                "specVersion": "0.0",
                "meta": {
                    "title": "LegacySample",
                    "author": "Legacy",
                    "licenseName": "Redistribution_Prohibited",
                    "commercialUssageName": "Disallow",
                },
                "humanoid": {
                    "humanBones": [{"bone": b, "node": i} for i, b in enumerate(all_bones)]
                },
                "blendShapeMaster": {
                    "blendShapeGroups": [
                        {"name": "Joy", "presetName": "joy", "binds": [{"mesh": 0, "index": 0, "weight": 100}]},
                        {"name": "Blink", "presetName": "blink", "binds": []},
                    ]
                },
            }
        },
    }
    return build_glb_bytes(gltf)


def run_self_test(*, as_json: bool = False) -> int:
    """Exercise GLB parsing, VRM 1.0/0.x detection, blendshape audit, and license checks."""
    # Sanity-check constant table sizes.
    assert len(FINGER_BONES_VRM1) == 30, f"Expected 30 VRM 1.0 finger bones, got {len(FINGER_BONES_VRM1)}"
    assert len(FINGER_BONES_VRM0) == 30, f"Expected 30 VRM 0.x finger bones, got {len(FINGER_BONES_VRM0)}"
    assert len(ARKIT_52_BLENDSHAPES) == 52, f"Expected 52 ARKit shapes, got {len(ARKIT_52_BLENDSHAPES)}"
    assert len(set(ARKIT_52_BLENDSHAPES)) == 52, "Duplicate ARKit blendshape name detected"
    assert len(ISL_CRITICAL_NMM_BLENDSHAPES) == 12, "Expected 12 critical ISL NMM shapes"
    assert set(ISL_CRITICAL_NMM_BLENDSHAPES).issubset(set(ARKIT_52_BLENDSHAPES))

    # Case 1: Restricted AvatarSample VRM 1.0 with missing finger, unbound/missing presets,
    # missing critical ISL blendshapes, and a case mismatch.
    missing_arkit = {"browDownRight", "cheekPuff", "tongueOut", "browInnerUp"}
    targets = [s for s in ARKIT_52_BLENDSHAPES if s not in missing_arkit]
    targets.append("BrowInnerUp")  # Intentional case mismatch hint.

    restricted_glb = _make_synthetic_vrm1(
        name="AvatarSample_A",
        license_url="https://vrm.dev/licenses/1.0/",
        allow_redistribution=False,
        commercial_usage="personalNonProfit",
        omit_fingers=("rightLittleDistal",),
        target_names=targets,
        unbound_presets=("surprised",),
        omit_presets=("angry",),
    )
    rep_restricted = audit_gltf(parse_glb_bytes(restricted_glb), source_name="synthetic_restricted.vrm")

    assert rep_restricted["format"] == "VRM 1.0"
    assert rep_restricted["spec_version"] == "1.0"
    assert rep_restricted["bones"]["fingers"]["present_count"] == 29
    assert rep_restricted["bones"]["fingers"]["missing"] == ["rightLittleDistal"]
    assert "surprised" in rep_restricted["expressions"]["present_unbound"]
    assert "angry" in rep_restricted["expressions"]["missing"]
    assert rep_restricted["arkit_52"]["present_count"] == 48
    assert set(rep_restricted["arkit_52"]["missing"]) == missing_arkit
    assert rep_restricted["arkit_52"]["case_mismatches"] == {"browInnerUp": ["BrowInnerUp"]}
    assert set(rep_restricted["arkit_52"]["isl_critical_nmm"]["missing"]) == {
        "browInnerUp",
        "browDownRight",
        "cheekPuff",
    }
    assert rep_restricted["license"]["avatar_sample_detected"] is True
    assert rep_restricted["license"]["redistribution_restricted"] is True
    assert rep_restricted["license"]["commercial_restricted"] is True
    assert any("AVATARSAMPLE" in w for w in rep_restricted["license"]["warnings"])
    assert any("allowRedistribution" in w for w in rep_restricted["license"]["warnings"])
    assert any("personalNonProfit" in w for w in rep_restricted["license"]["warnings"])
    assert _has_strict_failures(rep_restricted) is True

    # Case 2: Clean CC0 VRM 1.0 avatar with full 30 fingers, 18 bound presets, 52/52 ARKit.
    clean_glb = _make_synthetic_vrm1(
        name="CleanOpenAvatar",
        license_url="https://creativecommons.org/publicdomain/zero/1.0/",
        allow_redistribution=True,
        commercial_usage="corporation",
    )
    rep_clean = audit_gltf(parse_glb_bytes(clean_glb), source_name="synthetic_clean_cc0.vrm")

    assert rep_clean["format"] == "VRM 1.0"
    assert rep_clean["bones"]["fingers"]["present_count"] == 30
    assert rep_clean["expressions"]["bound_count"] == 18
    assert rep_clean["arkit_52"]["present_count"] == 52
    assert rep_clean["arkit_52"]["isl_critical_nmm"]["present_count"] == 12
    assert rep_clean["license"]["is_cc0"] is True
    assert rep_clean["license"]["warnings"] == []
    assert _has_strict_failures(rep_clean) is False

    # Case 3: VRM 0.x thumbIntermediate + Ussage license warnings.
    rep_vrm0 = audit_gltf(parse_glb_bytes(_make_synthetic_vrm0()), source_name="synthetic_vrm0.vrm")
    assert rep_vrm0["format"] == "VRM 0.x"
    assert rep_vrm0["bones"]["fingers"]["present_count"] == 30
    assert "happy" in rep_vrm0["expressions"]["present_bound"]
    assert "blink" in rep_vrm0["expressions"]["present_unbound"]
    assert rep_vrm0["license"]["redistribution_restricted"] is True
    assert rep_vrm0["license"]["commercial_restricted"] is True

    # Case 4: Plain GLB fallback & invalid container error check.
    rep_glb = audit_gltf(
        parse_glb_bytes(build_glb_bytes({"asset": {"version": "2.0"}, "nodes": [{"name": "Root"}]})),
        source_name="plain.glb",
    )
    assert rep_glb["format"] == "GLB"
    assert rep_glb["license"]["warnings"]

    bad_rejected = False
    try:
        parse_glb_bytes(b"NOT_A_GLB_FILE")
    except GlbFormatError:
        bad_rejected = True
    assert bad_rejected, "Expected GlbFormatError on invalid magic header"

    summary = {
        "self_test": "PASS",
        "cases_verified": 4,
        "restricted_case": {
            "format": rep_restricted["format"],
            "fingers": f"{rep_restricted['bones']['fingers']['present_count']}/30",
            "arkit_52": f"{rep_restricted['arkit_52']['present_count']}/52",
            "isl_nmm": f"{rep_restricted['arkit_52']['isl_critical_nmm']['present_count']}/12",
            "case_mismatches": rep_restricted["arkit_52"]["case_mismatches"],
            "license_warnings_count": len(rep_restricted["license"]["warnings"]),
        },
        "clean_cc0_case": {
            "format": rep_clean["format"],
            "fingers": f"{rep_clean['bones']['fingers']['present_count']}/30",
            "arkit_52": f"{rep_clean['arkit_52']['present_count']}/52",
            "isl_nmm": f"{rep_clean['arkit_52']['isl_critical_nmm']['present_count']}/12",
            "license_warnings_count": len(rep_clean["license"]["warnings"]),
        },
        "vrm0_case": {
            "format": rep_vrm0["format"],
            "fingers": f"{rep_vrm0['bones']['fingers']['present_count']}/30",
        },
    }

    if as_json:
        print(json.dumps(summary, indent=2))
    else:
        print("PASS: audit_vrm_blendshapes self-test verified 4 synthetic cases.")
        print(
            f"  1) Restricted VRM 1.0: format={rep_restricted['format']}, "
            f"fingers={rep_restricted['bones']['fingers']['present_count']}/30 "
            f"(missing {rep_restricted['bones']['fingers']['missing']}), "
            f"ARKit={rep_restricted['arkit_52']['present_count']}/52, "
            f"ISL NMM={rep_restricted['arkit_52']['isl_critical_nmm']['present_count']}/12, "
            f"license_warnings={len(rep_restricted['license']['warnings'])}"
        )
        print(
            f"  2) Clean CC0 VRM 1.0 : format={rep_clean['format']}, "
            f"fingers=30/30, presets=18/18 bound, ARKit=52/52, ISL NMM=12/12, license_warnings=0"
        )
        print(f"  3) Legacy VRM 0.x    : format={rep_vrm0['format']}, fingers=30/30, license flagged")
        print("  4) Plain GLB + invalid magic rejection verified.")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Pure-stdlib auditor for VRM 1.0 / VRM 0.x / GLB avatars (bones, ARKit 52, ISL NMM, license)."
    )
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        help="Path to a .vrm or .glb file to audit.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON output.",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit with code 1 if format != VRM 1.0, bones/ISL NMM are missing, or license warnings exist.",
    )
    parser.add_argument(
        "--self-test",
        action="store_true",
        help="Run built-in synthetic GLB/VRM verification checks without needing an external file.",
    )
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test(as_json=args.json)

    if args.path is None:
        parser.error("Provide a .vrm/.glb path or pass --self-test.")

    if not args.path.is_file():
        print(f"Error: file not found: {args.path}", file=sys.stderr)
        return 2

    try:
        report = audit_file(args.path)
    except (GlbFormatError, OSError) as exc:
        print(f"Error: failed to audit {args.path}: {exc}", file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report, indent=2))
    else:
        print(_format_human_report(report))

    if args.strict and _has_strict_failures(report):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

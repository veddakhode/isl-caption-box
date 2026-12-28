#!/usr/bin/env python3
"""Import local CC BY 4.0 ISL video clips into standardized `.pose` lexicon assets.

Supports:
  - AI4Bharat/INCLUDE (Zenodo 4010759, CC BY 4.0)
  - ISL-CSLTR (Mendeley DOI 10.17632/kcmpdxky7p.1, CC BY 4.0)
  - Custom consented native-signer recordings, including the 36 two-handed
    ISL fingerspelling clips (A-Z, 0-9)

Design notes:
  - Heavy extraction libraries (`cv2`, `mediapipe`, `pose_format`, `numpy`) are
    imported lazily so `--help`, `--dry-run`, and `--init-fingerspelling-template`
    work in a zero-dependency Python 3.11+ environment.
  - Enforces the commercial-safety license guard documented in
    `docs/LICENSES_AND_DATA.md`: refuses `nc` / `non-commercial` / `gpl` /
    `unknown` (and other non-allowlisted licenses) unless `--allow-non-commercial`
    is explicitly passed, in which case imported entries are marked
    `commercial_safe: false`.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import sys
from typing import Any

SCHEMA_VERSION = "1.0.0"
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
GENERIC_DIR_NAMES = {
    "raw",
    "data",
    "videos",
    "video",
    "clips",
    "clip",
    "train",
    "val",
    "valid",
    "test",
    "all",
    "include",
    "isl-csltr",
    "isl_csltr",
    "fingerspelling",
}
FINGERSPELLING_SYMBOLS = [*(chr(c) for c in range(ord("A"), ord("Z") + 1)), *(str(d) for d in range(10))]

# Key upper-body MediaPipe Pose indices stored in compact preview JSON snippets.
PREVIEW_POSE_INDICES = {
    "nose": 0,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_hip": 23,
    "right_hip": 24,
}

# Canonical metadata defaults from docs/LICENSES_AND_DATA.md (no fabricated citations).
DATASET_DEFAULTS: dict[str, dict[str, str]] = {
    "include": {
        "source_url": "https://zenodo.org/records/4010759",
        "attribution": (
            "AI4Bharat/INCLUDE (Zenodo 4010759), licensed under CC BY 4.0. "
            "Verify exact author/year citation from the downloaded Zenodo record."
        ),
    },
    "isl-csltr": {
        "source_url": "https://doi.org/10.17632/kcmpdxky7p.1",
        "attribution": (
            "ISL-CSLTR (Mendeley Data DOI 10.17632/kcmpdxky7p.1), licensed under CC BY 4.0. "
            "Verify exact author/year citation from the official Mendeley release."
        ),
    },
    "custom-fingerspelling": {
        "source_url": "local://custom-fingerspelling",
        "attribution": (
            "Custom two-handed ISL fingerspelling recordings with explicit native-signer consent. "
            "Update signer attribution and release terms before redistribution."
        ),
    },
    "custom-studio": {
        "source_url": "local://custom-studio",
        "attribution": (
            "Custom native-signer ISL studio recordings with explicit consent. "
            "Update signer attribution and release terms before redistribution."
        ),
    },
}

APPROVED_LICENSES: dict[str, str] = {
    "cc-by-4.0": "CC BY 4.0",
    "cc by 4.0": "CC BY 4.0",
    "cc-by-4": "CC BY 4.0",
    "cc0-1.0": "CC0 1.0",
    "cc0": "CC0 1.0",
    "mit": "MIT",
    "apache-2.0": "Apache-2.0",
    "bsd-2-clause": "BSD-2-Clause",
    "bsd-3-clause": "BSD-3-Clause",
    "consented-commercial": "Consented-Commercial",
    "custom-consented-commercial": "Consented-Commercial",
}

BLOCKED_TOKEN_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (re.compile(r"(?:^|[^a-z])nc(?:$|[^a-z])"), "non-commercial ('NC') license"),
    (re.compile(r"non[\s\-_]*commercial"), "non-commercial license"),
    (re.compile(r"(?:^|[^a-z])(?:a|l)?gpl(?:$|[^a-z0-9])"), "copyleft (GPL/LGPL/AGPL) license"),
    (re.compile(r"copyleft"), "copyleft license"),
    (re.compile(r"(?:^|[^a-z])(?:unknown|unlicensed|none|proprietary)(?:$|[^a-z])"), "unknown or unlicensed terms"),
    (re.compile(r"all[\s\-_]*rights[\s\-_]*reserved"), "all-rights-reserved terms"),
]


@dataclass(frozen=True)
class LicenseDecision:
    normalized: str
    display: str
    commercial_safe: bool
    override_used: bool
    reason: str


def evaluate_license(raw_license: str, allow_non_commercial: bool) -> LicenseDecision:
    """Enforce the v1 commercial-safety license boundary from docs/LICENSES_AND_DATA.md."""
    cleaned = raw_license.strip()
    lower = re.sub(r"\s+", " ", cleaned.lower())

    if not lower:
        reason = "Empty license identifier."
        if not allow_non_commercial:
            raise ValueError(
                f"License check failed: {reason} Specify --license cc-by-4.0 (or another approved "
                "MIT/Apache-2.0/CC0-1.0/CC BY 4.0 license). See docs/LICENSES_AND_DATA.md."
            )
        return LicenseDecision("unknown", "UNKNOWN", False, True, reason)

    for pattern, label in BLOCKED_TOKEN_PATTERNS:
        if pattern.search(lower):
            reason = f"'{cleaned}' matches restricted {label}."
            if not allow_non_commercial:
                raise ValueError(
                    f"License-safety guard refused import: {reason}\n"
                    "Commercial v1 builds exclude CC BY-NC*, GPL-*, and unknown/unlicensed datasets "
                    "(see docs/LICENSES_AND_DATA.md).\n"
                    "If you are conducting strictly local non-commercial research, re-run with "
                    "--allow-non-commercial (imported entries will be marked commercial_safe: false)."
                )
            return LicenseDecision(lower, cleaned, False, True, reason)

    if lower in APPROVED_LICENSES:
        return LicenseDecision(lower, APPROVED_LICENSES[lower], True, False, "Approved v1 commercial-safe license.")

    reason = f"'{cleaned}' is not in the approved v1 commercial-safe allowlist ({', '.join(sorted(set(APPROVED_LICENSES.values())))})."
    if not allow_non_commercial:
        raise ValueError(
            f"License-safety guard refused import: {reason}\n"
            "Verify the dataset card and pass a standard approved license or use "
            "--allow-non-commercial for local non-commercial research only."
        )
    return LicenseDecision(lower, cleaned, False, True, reason)


def slugify(text: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return slug or "clip"


def normalize_gloss(label: str) -> str:
    """Convert a folder/file label such as '48. Good Morning' into 'GOOD_MORNING'."""
    cleaned = re.sub(r"^\d+[\.\-_\s]+", "", label.strip())
    cleaned = re.sub(r"[^A-Za-z0-9]+", "_", cleaned).strip("_")
    return cleaned.upper() or "UNKNOWN_SIGN"


def infer_label_and_gloss(video_path: Path, input_root: Path) -> tuple[str, str]:
    """Infer a human label and normalized gloss token from INCLUDE / ISL-CSLTR / custom layouts."""
    parent = video_path.parent
    stem = video_path.stem

    if parent != input_root and parent.name.lower() not in GENERIC_DIR_NAMES:
        raw_label = re.sub(r"^\d+[\.\-_\s]+", "", parent.name.strip()).strip()
        if raw_label:
            return raw_label, normalize_gloss(raw_label)

    raw_label = re.sub(r"^\d+[\.\-_\s]+", "", stem.strip()).strip()
    return raw_label or stem, normalize_gloss(raw_label or stem)


def infer_category(requested: str, gloss: str, dataset: str) -> str:
    if requested != "auto":
        return requested
    if "fingerspell" in dataset.lower() or (len(gloss) == 1 and gloss.isalnum()):
        return "fingerspell"
    if dataset.lower() == "isl-csltr" or gloss.count("_") >= 2:
        return "sentence"
    return "sign"


def to_posix_rel(target: Path, base: Path) -> str:
    try:
        return target.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return target.as_posix()


def discover_videos(input_dir: Path, max_videos: int | None) -> list[Path]:
    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")
    if not input_dir.is_dir():
        raise NotADirectoryError(f"Input path is not a directory: {input_dir}")
    videos = sorted(
        p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS
    )
    root = input_dir.resolve()
    for video in videos:
        if not video.resolve().is_relative_to(root):
            raise ValueError(f"Refused video outside input directory: {video}")
    if max_videos is not None:
        videos = videos[: max(0, max_videos)]
    return videos


def sha256_file(path: Path) -> str:
    """Hash source video bytes using bounded memory."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_source_metadata(path: Path | None) -> dict[str, dict[str, Any]]:
    """Optional operator-reviewed map from source-relative POSIX paths to labels."""
    if path is None:
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("Source metadata must be a JSON object keyed by relative video path.")
    for key, record in raw.items():
        if not isinstance(record, dict) or not isinstance(record.get("label"), str) or not record["label"].strip():
            raise ValueError(f"Source metadata entry {key!r} needs a non-empty label.")
        if "official_split" in record and record["official_split"] not in (None, "train", "validation", "test"):
            raise ValueError(f"Invalid official_split for {key!r}.")
        for field in ("signer_id", "source_clip_id", "consent_version"):
            if record.get(field) is not None and (not isinstance(record[field], str) or not record[field].strip()):
                raise ValueError(f"Invalid {field} for {key!r}.")
    return raw


def preflight_imports(videos: list[Path], input_dir: Path, dataset: str, category: str,
                      metadata: dict[str, dict[str, Any]], existing: list[dict[str, Any]],
                      *, require_metadata: bool = False) -> list[tuple[Path, dict[str, Any]]]:
    """Detect conflicting labels/IDs/splits before writing any poses."""
    by_digest = {item["source_sha256"]: item for item in existing if item.get("source_sha256")}
    by_id = {item["id"]: item for item in existing if item.get("id")}
    by_source_id = {item["source_clip_id"]: item for item in existing
                    if item.get("source_dataset") == dataset and item.get("source_clip_id")}
    seen_ids: set[str] = set()
    planned: list[tuple[Path, dict[str, Any]]] = []
    for video in videos:
        rel = video.relative_to(input_dir).as_posix()
        row = metadata.get(rel)
        if require_metadata and row is None:
            raise ValueError(f"No source metadata entry for {rel!r}.")
        if row is not None:
            label = row["label"].strip()
            gloss = normalize_gloss(label)
        else:
            label, gloss = infer_label_and_gloss(video, input_dir)
        if gloss == "UNKNOWN_SIGN":
            raise ValueError(f"No usable gloss for source {rel!r}.")
        row = row or {}
        digest = sha256_file(video)
        clip_slug = slugify(video.stem)
        entry_id = f"{dataset}:{gloss}:{clip_slug}"
        entry = {
            "id": entry_id,
            "label": label,
            "gloss": gloss,
            "category": infer_category(category, gloss, dataset),
            "source_sha256": digest,
            "source_dataset": dataset,
            "source_video_path": rel,
            "source_clip_id": row.get("source_clip_id"),
            "label_source": "operator_reviewed_metadata" if rel in metadata else "folder_or_filename_inferred",
            "signer_id": row.get("signer_id"),
            "official_split": row.get("official_split"),
            "consent_version": row.get("consent_version"),
        }

        source_id = entry["source_clip_id"]
        indexed = by_source_id.get(source_id) if source_id else None
        if indexed and (indexed.get("gloss") != gloss or indexed.get("source_sha256") != digest):
            raise ValueError(f"Conflicting label or bytes for source_clip_id {source_id!r} ({rel}).")
        if source_id:
            by_source_id[source_id] = entry
        previous = by_digest.get(digest)
        if previous and previous.get("gloss") != gloss:
            raise ValueError(f"Conflicting glosses for identical source SHA-256: {previous.get('gloss')} vs {gloss} ({rel}).")
        if previous and previous.get("official_split") and entry["official_split"] and previous["official_split"] != entry["official_split"]:
            raise ValueError(f"Identical source SHA-256 crosses official splits: {rel}.")
        if previous and previous.get("id") != entry_id:
            raise ValueError(f"Duplicate source video {rel!r} matches {previous.get('id')}; resolve duplicate before importing.")
        prior_id = by_id.get(entry_id)
        if entry_id in seen_ids:
            raise ValueError(f"Duplicate inferred entry ID {entry_id!r}; rename or correct metadata before importing.")
        if prior_id and prior_id.get("source_sha256") not in (None, digest):
            raise ValueError(f"Entry ID {entry_id!r} already points to different source bytes.")
        seen_ids.add(entry_id)
        by_digest[digest] = entry
        planned.append((video, entry))
    return planned


def load_manifest(manifest_path: Path) -> dict[str, Any]:
    if manifest_path.exists():
        return json.loads(manifest_path.read_text(encoding="utf-8"))
    return {
        "schema_version": SCHEMA_VERSION,
        "description": "Local ISL pose lexicon manifest generated by scripts/import_include_poses.py.",
        "policy": {
            "allowed_v1_licenses": ["MIT", "Apache-2.0", "CC0-1.0", "CC BY 4.0"],
            "non_commercial_excluded": True,
            "fingerspelling_mode": "two_handed_isl",
        },
        "updated_at": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "datasets": {},
        "entries": [],
    }


def save_manifest(manifest_path: Path, manifest: dict[str, Any]) -> None:
    manifest["schema_version"] = SCHEMA_VERSION
    manifest["updated_at"] = datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = manifest_path.with_suffix(".json.tmp")
    tmp_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp_path.replace(manifest_path)


def upsert_entry(entries: list[dict[str, Any]], new_entry: dict[str, Any]) -> None:
    for idx, existing in enumerate(entries):
        if existing.get("id") == new_entry["id"]:
            entries[idx] = new_entry
            return
    entries.append(new_entry)


def round_point(vals: Any, conf: float) -> list[float] | None:
    if conf <= 0.0:
        return None
    return [round(float(vals[0]), 4), round(float(vals[1]), 4), round(float(vals[2]), 4)]


def build_preview_snippet(
    pose: Any,
    gloss: str,
    dataset: str,
    fps: float,
    preview_frames: int,
) -> dict[str, Any]:
    """Sample compact upper-body + two-hand landmark frames straight from the Pose object."""
    data = pose.body.data  # shape: (frames, people, landmarks, dims)
    confidence = pose.body.confidence
    frame_count = int(data.shape[0])

    # Map component names to (offset, length) using the Pose header so we avoid hardcoded offsets.
    offsets: dict[str, tuple[int, int]] = {}
    cursor = 0
    for component in pose.header.components:
        length = len(component.points)
        offsets[component.name] = (cursor, length)
        cursor += length

    pose_offset, pose_len = offsets.get("POSE_LANDMARKS", (0, 0))
    left_offset, left_len = offsets.get("LEFT_HAND_LANDMARKS", (0, 0))
    right_offset, right_len = offsets.get("RIGHT_HAND_LANDMARKS", (0, 0))

    if frame_count == 0:
        indices: list[int] = []
    elif frame_count <= preview_frames:
        indices = list(range(frame_count))
    else:
        step = (frame_count - 1) / max(1, preview_frames - 1)
        indices = sorted({round(i * step) for i in range(preview_frames)})

    sampled_frames: list[dict[str, Any]] = []
    for f_idx in indices:
        upper_body: dict[str, list[float] | None] = {}
        for name, lm_idx in PREVIEW_POSE_INDICES.items():
            if lm_idx < pose_len:
                abs_idx = pose_offset + lm_idx
                upper_body[name] = round_point(data[f_idx, 0, abs_idx], float(confidence[f_idx, 0, abs_idx]))
            else:
                upper_body[name] = None

        left_hand: list[list[float] | None] | None = None
        if left_len >= 21:
            pts = [
                round_point(data[f_idx, 0, left_offset + i], float(confidence[f_idx, 0, left_offset + i]))
                for i in range(21)
            ]
            if any(p is not None for p in pts):
                left_hand = pts

        right_hand: list[list[float] | None] | None = None
        if right_len >= 21:
            pts = [
                round_point(data[f_idx, 0, right_offset + i], float(confidence[f_idx, 0, right_offset + i]))
                for i in range(21)
            ]
            if any(p is not None for p in pts):
                right_hand = pts

        sampled_frames.append(
            {
                "frame": int(f_idx),
                "t": round(f_idx / fps, 3) if fps > 0 else 0.0,
                "upper_body_landmarks": upper_body,
                "left_hand_landmarks": left_hand,
                "right_hand_landmarks": right_hand,
            }
        )

    return {
        "schema_version": SCHEMA_VERSION,
        "gloss": gloss,
        "source_dataset": dataset,
        "fps": round(fps, 3),
        "frame_count": frame_count,
        "duration_sec": round(frame_count / fps, 3) if fps > 0 else 0.0,
        "landmark_counts": {name: length for name, (_, length) in offsets.items()},
        "sampled_frames": sampled_frames,
    }


def extract_video_to_pose(
    video_path: Path,
    pose_path: Path,
    preview_path: Path,
    gloss: str,
    dataset: str,
    fps_override: float | None,
    preview_frames: int,
) -> dict[str, Any]:
    """Lazily import cv2/mediapipe/pose_format and convert one video to `.pose` + preview JSON."""
    try:
        import cv2  # type: ignore[import-not-found]
        import mediapipe as _mp  # noqa: F401  # type: ignore[import-not-found]
        from pose_format.utils.holistic import load_holistic  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            f"Missing optional extraction dependency: {exc.name}.\n"
            "Install pose-extraction dependencies with:\n"
            "  pip install opencv-python mediapipe pose-format numpy\n"
            "(Use --dry-run or --init-fingerspelling-template to run without these packages.)"
        ) from exc

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video file: {video_path}")

    frames_rgb = []
    try:
        detected_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        fps = fps_override if fps_override is not None else (detected_fps if detected_fps > 0 else 30.0)
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)

        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            frames_rgb.append(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
    finally:
        cap.release()

    if not frames_rgb:
        raise RuntimeError(f"No readable video frames found in: {video_path}")

    if width <= 0 or height <= 0:
        height, width = frames_rgb[0].shape[:2]

    try:
        pose = load_holistic(
            frames_rgb,
            fps=fps,
            width=width,
            height=height,
            progress=False,
            additional_holistic_config={"model_complexity": 1, "refine_face_landmarks": False},
        )
    except AttributeError as exc:
        raise RuntimeError(
            "Installed `mediapipe` / `pose-format` version mismatch during Holistic extraction "
            f"({exc}). Note: newer MediaPipe releases deprecate `mp.solutions.holistic`; "
            "pin a compatible MediaPipe version (e.g. `mediapipe==0.10.21`) or check "
            "`pose-format` release notes."
        ) from exc

    pose_path.parent.mkdir(parents=True, exist_ok=True)
    with pose_path.open("wb") as handle:
        pose.write(handle)

    preview = build_preview_snippet(pose, gloss=gloss, dataset=dataset, fps=fps, preview_frames=preview_frames)
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    preview_path.write_text(json.dumps(preview, indent=2) + "\n", encoding="utf-8")

    return {
        "fps": preview["fps"],
        "frame_count": preview["frame_count"],
        "duration_sec": preview["duration_sec"],
        "landmarks": {
            "pose": preview["landmark_counts"].get("POSE_LANDMARKS", 33),
            "face": preview["landmark_counts"].get("FACE_LANDMARKS", 468),
            "left_hand": preview["landmark_counts"].get("LEFT_HAND_LANDMARKS", 21),
            "right_hand": preview["landmark_counts"].get("RIGHT_HAND_LANDMARKS", 21),
        },
    }


def write_fingerspelling_template(
    output_dir: Path,
    input_dir: Path,
    template_out: Path | None,
    decision: LicenseDecision,
    attribution: str,
    source_url: str,
) -> Path:
    """Create a starter manifest template for the 36 two-handed ISL fingerspelling clips (A-Z, 0-9)."""
    out_path = template_out or (output_dir / "fingerspelling.template.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)

    entries: list[dict[str, Any]] = []
    for symbol in FINGERSPELLING_SYMBOLS:
        expected_clip = input_dir / f"{symbol}.mp4"
        entries.append(
            {
                "id": f"custom-fingerspelling:{symbol}:{symbol.lower()}",
                "gloss": symbol,
                "label": symbol,
                "symbol": symbol,
                "category": "fingerspell",
                "handedness": "two_handed",
                "source_dataset": "custom-fingerspelling",
                "source_url": source_url,
                "expected_video_path": expected_clip.as_posix(),
                "pose_path": f"poses/custom-fingerspelling/{symbol.lower()}.pose",
                "preview_path": f"previews/custom-fingerspelling/{symbol.lower()}.preview.json",
                "license": decision.display,
                "commercial_safe": decision.commercial_safe,
                "attribution": attribution,
                "signer_consent_verified": False,
                "status": "pending_recording",
                "nmm_default": ["neutral"],
                "notes": (
                    "Record two-handed ISL symbol with plain backdrop, waist-up framing, "
                    "and ~0.5s neutral rest pose before and after signing."
                ),
            }
        )

    payload = {
        "schema_version": SCHEMA_VERSION,
        "description": (
            "Starter template for the 36 two-handed Indian Sign Language (ISL) fingerspelling "
            "symbols (A-Z, 0-9). Record local consented clips, then run: "
            f"python scripts/import_include_poses.py --input {input_dir.as_posix()} "
            f"--output {output_dir.as_posix()} --dataset custom-fingerspelling --category fingerspell "
            "--source-metadata reviewed-sources.json --consent-ledger consent-ledger.json"
        ),
        "handedness": "two_handed",
        "symbol_count": len(entries),
        "license": decision.display,
        "commercial_safe": decision.commercial_safe,
        "entries": entries,
    }
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out_path


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Convert locally downloaded CC BY 4.0 ISL videos (INCLUDE, ISL-CSLTR, or custom "
            "consented native-signer recordings) into standardized `.pose` files, preview JSONs, "
            "and an updated data/lexicon/manifest.json."
        )
    )
    parser.add_argument(
        "-i",
        "--input",
        type=Path,
        help="Input directory containing local video clips (required unless --init-fingerspelling-template is set).",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("data/lexicon"),
        help="Output lexicon directory (default: data/lexicon).",
    )
    parser.add_argument(
        "--dataset",
        default="include",
        help="Dataset key written to manifest (e.g. include, isl-csltr, custom-fingerspelling; default: include).",
    )
    parser.add_argument(
        "--source-url",
        default="",
        help="Source URL or DOI override (auto-populated for include / isl-csltr when omitted).",
    )
    parser.add_argument(
        "--attribution",
        default="",
        help="Attribution text override (auto-populated for include / isl-csltr when omitted).",
    )
    parser.add_argument(
        "--license",
        default="cc-by-4.0",
        help="License identifier (default: cc-by-4.0). Non-commercial/GPL/unknown refused unless overridden.",
    )
    parser.add_argument(
        "--allow-non-commercial",
        action="store_true",
        help="Explicit opt-in for local non-commercial research only. Marks entries commercial_safe: false.",
    )
    parser.add_argument(
        "--category",
        choices=["auto", "sign", "fingerspell", "sentence"],
        default="auto",
        help="Manifest entry category (default: auto).",
    )
    parser.add_argument(
        "--max-videos",
        type=int,
        default=None,
        help="Optional cap on number of videos to process.",
    )
    parser.add_argument(
        "--preview-frames",
        type=int,
        default=16,
        help="Maximum sampled frames saved in each preview JSON snippet (default: 16).",
    )
    parser.add_argument(
        "--fps-override",
        type=float,
        default=None,
        help="Override detected video FPS when source metadata is missing or incorrect.",
    )
    parser.add_argument("--source-metadata", type=Path, default=None,
                        help="Reviewed JSON map of relative video paths to label, source_clip_id, signer_id, official_split and consent_version.")
    parser.add_argument("--consent-ledger", type=Path, default=None,
                        help="Existing ConsentLedger JSON, required for custom recordings.")
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Re-extract videos even if target `.pose` and preview files already exist.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Scan videos, infer glosses, and check licenses without importing cv2/mediapipe/pose_format or writing files.",
    )
    parser.add_argument(
        "--init-fingerspelling-template",
        action="store_true",
        help="Write a starter template covering the 36 two-handed ISL symbols (A-Z, 0-9) and exit.",
    )
    parser.add_argument(
        "--template-out",
        type=Path,
        default=None,
        help="Custom path for --init-fingerspelling-template output (default: <output>/fingerspelling.template.json).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        decision = evaluate_license(args.license, allow_non_commercial=args.allow_non_commercial)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if decision.override_used:
        print(
            f"WARNING: --allow-non-commercial override active ({decision.reason}). "
            "Entries will be marked commercial_safe: false.",
            file=sys.stderr,
        )

    dataset_key = slugify(args.dataset).replace("_", "-")
    defaults = DATASET_DEFAULTS.get(dataset_key, DATASET_DEFAULTS["custom-studio"])
    source_url = args.source_url.strip() or defaults["source_url"]
    attribution = args.attribution.strip() or defaults["attribution"]

    if args.init_fingerspelling_template:
        fs_input = args.input or Path("data/raw/fingerspelling")
        fs_defaults = DATASET_DEFAULTS["custom-fingerspelling"]
        out_path = write_fingerspelling_template(
            output_dir=args.output,
            input_dir=fs_input,
            template_out=args.template_out,
            decision=decision,
            attribution=args.attribution.strip() or fs_defaults["attribution"],
            source_url=args.source_url.strip() or fs_defaults["source_url"],
        )
        print(f"Wrote 36-symbol two-handed ISL fingerspelling template to: {out_path}")
        return 0

    if args.input is None:
        print("ERROR: --input is required unless --init-fingerspelling-template is specified.", file=sys.stderr)
        return 2

    if args.preview_frames < 1:
        print("ERROR: --preview-frames must be >= 1.", file=sys.stderr)
        return 2

    if args.fps_override is not None and args.fps_override <= 0:
        print("ERROR: --fps-override must be > 0.", file=sys.stderr)
        return 2

    try:
        videos = discover_videos(args.input, args.max_videos)
    except (FileNotFoundError, NotADirectoryError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    print(
        f"Dataset: {dataset_key} | License: {decision.display} | "
        f"commercial_safe={decision.commercial_safe} | Found {len(videos)} video(s)"
    )

    if not videos:
        print("No matching video files found.")
        return 0

    manifest_path = args.output / "manifest.json"
    try:
        manifest = load_manifest(manifest_path)
        metadata = read_source_metadata(args.source_metadata)
        is_custom = dataset_key not in ("include", "isl-csltr")
        planned = preflight_imports(videos, args.input, dataset_key, args.category,
                                    metadata, manifest.get("entries", []),
                                    require_metadata=args.source_metadata is not None or is_custom)
        if is_custom:
            if not args.consent_ledger:
                raise ValueError("Custom recordings require an existing consent ledger and source metadata.")
            pipeline = Path(__file__).resolve().parents[1] / "packages" / "pipeline"
            sys.path.insert(0, str(pipeline))
            from isl_caption.qa_governance import ConsentLedger
            ledger = ConsentLedger.load(args.consent_ledger)
            for _, record in planned:
                if not record.get("signer_id") or not record.get("consent_version"):
                    raise ValueError(f"Custom recording lacks signer_id or consent_version: {record['source_video_path']}")
                ok, reason, _ = ledger.evaluate_entry(
                    {**record, "commercial_safe": decision.commercial_safe},
                    require_commercial=decision.commercial_safe,
                )
                if not ok:
                    raise ValueError(f"Consent check failed for {record['source_video_path']}: {reason}")
    except (OSError, TypeError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if not args.dry_run:
        dataset_meta: dict[str, Any] = {
            "license": decision.display,
            "commercial_safe": decision.commercial_safe,
            "source_url": source_url,
            "attribution": attribution,
        }
        if decision.override_used:
            dataset_meta["non_commercial_override"] = True
        manifest.setdefault("datasets", {})[dataset_key] = dataset_meta

    processed = 0
    skipped = 0

    existing_ids = {entry.get("id"): entry for entry in manifest.get("entries", [])}
    for video_path, provenance in planned:
        label, gloss = provenance["label"], provenance["gloss"]
        category = provenance["category"]
        clip_slug = slugify(video_path.stem)
        gloss_slug = slugify(gloss)
        file_stem = f"{gloss_slug}_{clip_slug}" if clip_slug != gloss_slug else gloss_slug
        entry_id = provenance["id"]

        pose_path = args.output / "poses" / dataset_key / f"{file_stem}.pose"
        preview_path = args.output / "previews" / dataset_key / f"{file_stem}.preview.json"

        rel_pose = to_posix_rel(pose_path, args.output)
        rel_preview = to_posix_rel(preview_path, args.output)

        if args.dry_run:
            print(
                f"[DRY-RUN] {video_path.as_posix()} -> id={entry_id} gloss={gloss} "
                f"category={category} pose={rel_pose} source_sha256={provenance['source_sha256']} "
                f"label_source={provenance['label_source']}"
            )
            processed += 1
            continue

        if not all(target.resolve().is_relative_to(args.output.resolve()) for target in (pose_path, preview_path)):
            print(f"ERROR: Refused output path outside lexicon directory: {rel_pose}", file=sys.stderr)
            return 2
        if pose_path.exists() and preview_path.exists() and not args.overwrite:
            existing = existing_ids.get(entry_id, {})
            if existing.get("source_sha256") != provenance["source_sha256"]:
                print(f"ERROR: Existing entry lacks matching source provenance: {entry_id}. Use --overwrite after checking the source.", file=sys.stderr)
                return 2
            print(f"[SKIP] Matching source bytes already imported: {rel_pose}")
            skipped += 1
            continue

        try:
            stats = extract_video_to_pose(
                video_path=video_path,
                pose_path=pose_path,
                preview_path=preview_path,
                gloss=gloss,
                dataset=dataset_key,
                fps_override=args.fps_override,
                preview_frames=args.preview_frames,
            )
        except RuntimeError as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1

        entry: dict[str, Any] = {
            **provenance,
            "id": entry_id,
            "gloss": gloss,
            "label": label,
            "category": category,
            "source_dataset": dataset_key,
            "source_url": source_url,
            "pose_format": "pose-format-v0.1",
            "pose_path": rel_pose,
            "preview_path": rel_preview,
            "fps": stats["fps"],
            "frame_count": stats["frame_count"],
            "duration_sec": stats["duration_sec"],
            "landmarks": stats["landmarks"],
            "nmm_default": ["neutral"],
            "license": decision.display,
            "commercial_safe": decision.commercial_safe,
            "attribution": attribution,
            "handedness": "two_handed" if category == "fingerspell" else "unspecified",
        }
        if is_custom:
            entry["signer_consent_verified"] = True
        if category == "fingerspell" and len(gloss) == 1 and gloss.isalnum():
            entry["symbol"] = gloss
        if decision.override_used:
            entry["non_commercial_override"] = True

        upsert_entry(manifest.setdefault("entries", []), entry)
        processed += 1
        print(f"[OK] Extracted {entry_id} ({stats['frame_count']} frames, {stats['duration_sec']}s) -> {rel_pose}")

    if not args.dry_run:
        save_manifest(manifest_path, manifest)
        print(f"Updated manifest: {manifest_path} (processed={processed}, skipped={skipped})")
    else:
        print(f"Dry run complete (would process {processed} video(s); no files written).")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

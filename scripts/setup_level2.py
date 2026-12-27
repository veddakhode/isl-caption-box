#!/usr/bin/env python3
"""Level-2 setup audit, dataset inspection, and model prep helper for isl-caption-box.

Core runs on Python 3.11+ standard library only (zero third-party dependencies).
Optional ML tools (`ct2-transformers-converter`, `huggingface_hub`) are invoked
lazily only when explicitly requested.

Safety rules:
  - Never prints `HF_TOKEN` or any secret environment variable value.
  - Never downloads large archives (such as the ~57 GB AI4Bharat/INCLUDE release).
  - Refuses model downloads unless `--confirm` is explicitly provided.
"""

from __future__ import annotations

import argparse
import ctypes
import importlib.metadata
import importlib.util
import json
import os
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
from typing import Any
import urllib.error
import urllib.request

REPO_ROOT = Path(__file__).resolve().parent.parent
ZENODO_INCLUDE_RECORD_ID = "4010759"
ZENODO_INCLUDE_API_URL = f"https://zenodo.org/api/records/{ZENODO_INCLUDE_RECORD_ID}"
INDICTRANS2_DEFAULT_REPO = "ai4bharat/indictrans2-indic-en-dist-200M"
INDICLID_BASE_REPOS: tuple[tuple[str, str, float], ...] = (
    ("ai4bharat/IndicLID-FTN", "IndicLID-FTN", 0.32),
    ("ai4bharat/IndicLID-FTR", "IndicLID-FTR", 0.27),
)
INDICLID_BERT_REPO: tuple[str, str, float] = (
    "ai4bharat/IndicLID-BERT",
    "IndicLID-BERT",
    1.15,
)

# (import_name, pip_distribution_name, group_label)
PYTHON_EXTRAS: tuple[tuple[str, str, str], ...] = (
    ("fastapi", "fastapi", "api"),
    ("uvicorn", "uvicorn", "api"),
    ("transformers", "transformers", "indic"),
    ("ctranslate2", "ctranslate2", "indic"),
    ("torch", "torch", "indic"),
    ("IndicTransToolkit", "IndicTransToolkit", "indic"),
    ("fasttext", "fasttext", "indic"),
    ("huggingface_hub", "huggingface-hub", "indic"),
    ("mediapipe", "mediapipe", "pose"),
    ("cv2", "opencv-python", "pose"),
    ("pose_format", "pose-format", "pose"),
)

GIB = 1024**3
MIB = 1024**2


def format_bytes(num_bytes: int | float) -> str:
    value = float(num_bytes)
    if value >= GIB:
        return f"{value / GIB:.2f} GB"
    if value >= MIB:
        return f"{value / MIB:.2f} MB"
    if value >= 1024:
        return f"{value / 1024:.1f} KB"
    return f"{int(value)} B"


def get_ram_info() -> dict[str, int] | None:
    """Best-effort cross-platform physical RAM probe using stdlib only."""
    system = platform.system()
    if system == "Windows":
        try:
            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):  # type: ignore[attr-defined]
                return {"total": int(stat.ullTotalPhys), "available": int(stat.ullAvailPhys)}
        except Exception:
            return None
        return None

    if system == "Linux":
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            try:
                values: dict[str, int] = {}
                for line in meminfo.read_text(encoding="utf-8").splitlines():
                    parts = line.split(":")
                    if len(parts) == 2:
                        num = parts[1].strip().split()[0]
                        values[parts[0].strip()] = int(num) * 1024
                if "MemTotal" in values:
                    info = {"total": values["MemTotal"]}
                    if "MemAvailable" in values:
                        info["available"] = values["MemAvailable"]
                    return info
            except Exception:
                return None
        return None

    if system == "Darwin":
        sysctl = shutil.which("sysctl")
        if sysctl:
            try:
                res = subprocess.run(
                    [sysctl, "-n", "hw.memsize"],
                    capture_output=True,
                    text=True,
                    timeout=5,
                    check=False,
                )
                if res.returncode == 0 and res.stdout.strip().isdigit():
                    return {"total": int(res.stdout.strip())}
            except Exception:
                return None
    return None


def probe_gpu() -> tuple[bool, list[str]]:
    nvidia_smi = shutil.which("nvidia-smi")
    if not nvidia_smi:
        return False, []
    try:
        res = subprocess.run(
            [
                nvidia_smi,
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except Exception:
        return False, []
    if res.returncode != 0:
        return False, []
    lines = [line.strip() for line in res.stdout.splitlines() if line.strip()]
    return bool(lines), lines


def probe_package(import_name: str, dist_name: str) -> tuple[bool, str | None]:
    try:
        found = importlib.util.find_spec(import_name) is not None
    except (ImportError, ValueError):
        found = False
    if not found:
        return False, None
    version: str | None = None
    try:
        version = importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        try:
            version = importlib.metadata.version(import_name)
        except importlib.metadata.PackageNotFoundError:
            version = None
    return True, version


def run_version_cmd(exe: str, args: list[str]) -> str | None:
    try:
        res = subprocess.run(
            [exe, *args],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
    except Exception:
        return None
    output = (res.stdout or res.stderr or "").strip()
    if res.returncode != 0 or not output:
        return None
    return output.splitlines()[0].strip()


def probe_playwright(repo_root: Path) -> tuple[bool, str]:
    candidates = [
        repo_root / "node_modules" / "playwright" / "package.json",
        repo_root / "apps" / "web" / "node_modules" / "playwright" / "package.json",
    ]
    for pkg_json in candidates:
        if pkg_json.is_file():
            try:
                data = json.loads(pkg_json.read_text(encoding="utf-8"))
                ver = data.get("version", "unknown")
            except Exception:
                ver = "unknown"
            rel = pkg_json.relative_to(repo_root).as_posix()
            return True, f"v{ver} ({rel})"
    exe = shutil.which("playwright")
    if exe:
        return True, f"CLI on PATH ({exe})"
    return False, "not installed in repo node_modules or PATH"


def check_ffmpeg_encoders(ffmpeg_exe: str) -> dict[str, bool]:
    try:
        res = subprocess.run(
            [ffmpeg_exe, "-hide_banner", "-encoders"],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        )
        out = res.stdout if res.returncode == 0 else ""
    except Exception:
        out = ""
    return {
        "libvpx-vp9": bool(re.search(r"\blibvpx-vp9\b", out)),
        "hevc_videotoolbox": bool(re.search(r"\bhevc_videotoolbox\b", out)),
    }


def probe_env_path_status(var_name: str, expect_dir: bool = False) -> str:
    raw = os.environ.get(var_name, "").strip()
    if not raw:
        return "not set"
    p = Path(raw)
    if expect_dir:
        return "set (dir exists)" if p.is_dir() else "set (dir missing)"
    return "set (file exists)" if p.is_file() else "set (path missing)"


def run_check(repo_root: Path) -> int:
    print("isl-caption-box — Level-2 Environment Audit")
    print("=" * 44)
    print(f"Repo root : {repo_root}")
    print(f"Platform  : {platform.system()} {platform.release()} ({platform.machine()})")
    print(f"Python    : {platform.python_version()} ({sys.executable})")

    # Disk space
    disk = shutil.disk_usage(repo_root)
    disk_flag = "OK" if disk.free >= 10 * GIB else "WARN"
    print(
        f"\n[Disk]    [{disk_flag}] free={format_bytes(disk.free)} / "
        f"total={format_bytes(disk.total)} (used={format_bytes(disk.used)})"
    )
    if disk.free < 10 * GIB:
        print("          Note: <10 GB free. AI4Bharat/INCLUDE raw archive is ~57 GB (download selectively or use another drive).")

    # RAM
    ram = get_ram_info()
    if ram is not None:
        avail_part = f", avail={format_bytes(ram['available'])}" if "available" in ram else ""
        print(f"[RAM]     total={format_bytes(ram['total'])}{avail_part}")
    else:
        print("[RAM]     unavailable (could not query system memory via stdlib)")

    # GPU / CUDA
    has_gpu, gpu_lines = probe_gpu()
    if has_gpu:
        print("[GPU]     [OK] nvidia-smi detected NVIDIA GPU(s):")
        for line in gpu_lines:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 3:
                print(f"          - {parts[0]} ({parts[1]} MiB VRAM, driver {parts[2]})")
            else:
                print(f"          - {line}")
    else:
        print("[GPU]     [INFO] nvidia-smi not found (CPU mode; IndicTrans2 INT8 runs on CPU in ~1.5 GB RAM)")

    # Python extras
    print("\n[Python Extras]")
    missing_groups: dict[str, list[str]] = {}
    for import_name, dist_name, group in PYTHON_EXTRAS:
        ok, version = probe_package(import_name, dist_name)
        status = "OK" if ok else "MISSING"
        ver_str = f"v{version}" if version else "installed" if ok else ""
        print(f"  [{status:<7}] {import_name:<18} ({group:<5}) {ver_str}".rstrip())
        if not ok:
            missing_groups.setdefault(group, []).append(import_name)

    # Environment variables (NEVER print HF_TOKEN value!)
    print("\n[Environment Variables]")
    hf_present = bool(os.environ.get("HF_TOKEN", "").strip())
    print(f"  HF_TOKEN               : {'set' if hf_present else 'not set'} (value never printed)")
    print(f"  INDICLID_MODEL_PATH    : {probe_env_path_status('INDICLID_MODEL_PATH', expect_dir=False)}")
    print(f"  INDICTRANS2_CT2_DIR    : {probe_env_path_status('INDICTRANS2_CT2_DIR', expect_dir=True)}")
    print(f"  INDICTRANS2_MODEL_DIR  : {probe_env_path_status('INDICTRANS2_MODEL_DIR', expect_dir=True)}")

    # External binaries
    print("\n[External Tools]")
    node_exe = shutil.which("node")
    if node_exe:
        node_ver = run_version_cmd(node_exe, ["--version"]) or "version unknown"
        print(f"  [OK     ] node       : {node_ver} ({node_exe})")
    else:
        print("  [MISSING] node       : not found on PATH (Node.js 20+ required for apps/web & export)")

    ffmpeg_exe = shutil.which("ffmpeg")
    if ffmpeg_exe:
        ff_ver = run_version_cmd(ffmpeg_exe, ["-version"]) or "version unknown"
        enc = check_ffmpeg_encoders(ffmpeg_exe)
        print(f"  [OK     ] ffmpeg     : {ff_ver}")
        print(
            f"            encoders   : libvpx-vp9={'yes' if enc['libvpx-vp9'] else 'no'}, "
            f"hevc_videotoolbox={'yes' if enc['hevc_videotoolbox'] else 'no'}"
        )
    else:
        print("  [MISSING] ffmpeg     : not found on PATH (required for alpha video export)")

    pw_ok, pw_detail = probe_playwright(repo_root)
    print(f"  [{'OK' if pw_ok else 'MISSING':<7}] playwright : {pw_detail}")

    # Lexicon status
    print("\n[Lexicon Assets]")
    manifest_path = repo_root / "data" / "lexicon" / "manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            entries = manifest.get("entries", [])
            safe_count = sum(1 for e in entries if e.get("commercial_safe") is True)
            datasets = sorted((manifest.get("datasets") or {}).keys())
            ds_str = ", ".join(datasets) if datasets else "none"
            print(
                f"  [OK     ] manifest.json : {len(entries)} entries "
                f"({safe_count} commercial_safe), datasets=[{ds_str}]"
            )
        except Exception as exc:
            print(f"  [WARN   ] manifest.json : failed to parse ({exc})")
    else:
        print("  [MISSING] manifest.json : not created yet (0 imported pose entries)")

    template_path = repo_root / "data" / "lexicon" / "fingerspelling.template.json"
    if template_path.is_file():
        try:
            tmpl = json.loads(template_path.read_text(encoding="utf-8"))
            count = len(tmpl.get("entries", []))
            print(f"  [OK     ] fingerspelling.template.json : {count} two-handed ISL slots")
        except Exception as exc:
            print(f"  [WARN   ] fingerspelling.template.json : failed to parse ({exc})")
    else:
        print("  [MISSING] fingerspelling.template.json : run import_include_poses.py --init-fingerspelling-template")

    print("\nNext steps:")
    print("  - Print verified install/download commands: python scripts/setup_level2.py --print-commands")
    print("  - Inspect AI4Bharat/INCLUDE archive sizes : python scripts/setup_level2.py --list-include-files")
    if missing_groups:
        print(f"  - Missing Python extra groups detected    : {', '.join(sorted(missing_groups))}")
    return 0


def list_include_files() -> int:
    print(f"Querying Zenodo public metadata: {ZENODO_INCLUDE_API_URL}")
    req = urllib.request.Request(
        ZENODO_INCLUDE_API_URL,
        headers={
            "Accept": "application/json",
            "User-Agent": "isl-caption-box-setup-level2/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=25) as resp:
            raw = resp.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        print(f"ERROR: Zenodo returned HTTP {exc.code}: {exc.reason}", file=sys.stderr)
        print("Hint: Retry later or inspect https://zenodo.org/records/4010759 in a browser.", file=sys.stderr)
        return 1
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        print(f"ERROR: Could not reach Zenodo API ({exc}).", file=sys.stderr)
        print(
            "Hint: Check internet connectivity/proxy, or open https://zenodo.org/records/4010759 directly.",
            file=sys.stderr,
        )
        return 1

    try:
        record = json.loads(raw)
    except json.JSONDecodeError as exc:
        print(f"ERROR: Invalid JSON returned by Zenodo API ({exc}).", file=sys.stderr)
        return 1

    meta = record.get("metadata") or {}
    title = meta.get("title", "AI4Bharat/INCLUDE")
    lic = meta.get("license") or {}
    lic_id = lic.get("id") if isinstance(lic, dict) else str(lic)
    files: list[dict[str, Any]] = list(record.get("files") or [])
    files.sort(key=lambda item: str(item.get("key", "")))

    total_bytes = sum(int(f.get("size") or 0) for f in files)
    print(f"Title   : {title}")
    print(f"License : {lic_id or 'verify on Zenodo record'}")
    print(f"Files   : {len(files)} | Combined size: {format_bytes(total_bytes)} (metadata only; nothing downloaded)")
    print("-" * 78)
    print(f"{'Filename':<48} {'Size':>12}  Checksum")
    print("-" * 78)
    for item in files:
        key = str(item.get("key", "<unnamed>"))
        size = int(item.get("size") or 0)
        checksum = str(item.get("checksum") or "")
        print(f"{key:<48} {format_bytes(size):>12}  {checksum}")
    print("-" * 78)
    print("Note: Download only the category archives you need into data/raw/include/, then run:")
    print("  python scripts/import_include_poses.py --input data/raw/include --output data/lexicon --dataset include --license cc-by-4.0")
    return 0


def print_commands() -> int:
    sections: list[tuple[str, list[str]]] = [
        (
            "1. Python pipeline extras (api + indic + pose + dev)",
            [
                'pip install -e "packages/pipeline[api,indic,pose,dev]"',
                'pip install opencv-python "mediapipe==0.10.21" pose-format numpy sentencepiece',
            ],
        ),
        (
            "2. Export ai4bharat/indictrans2-indic-en-dist-200M to CTranslate2 INT8 (MIT, gated HF_TOKEN once)",
            [
                f"ct2-transformers-converter --model {INDICTRANS2_DEFAULT_REPO} --output_dir data/models/indictrans2-indic-en-dist-200M-ct2-int8 --quantization int8 --trust_remote_code",
                f"python scripts/setup_level2.py --convert-indictrans2-int8 --model-dir {INDICTRANS2_DEFAULT_REPO} --out-dir data/models/indictrans2-indic-en-dist-200M-ct2-int8",
                f"# Then set INDICTRANS2_CT2_DIR=data/models/indictrans2-indic-en-dist-200M-ct2-int8 and INDICTRANS2_TOKENIZER={INDICTRANS2_DEFAULT_REPO}",
            ],
        ),
        (
            "3. Download AI4Bharat/IndicLID (MIT, ungated: FTN ~0.3 GB + FTR ~0.26 GB; optional BERT ~1.11 GB)",
            [
                "python scripts/setup_level2.py --download-indiclid --out-dir data/models/indiclid --confirm",
                'python -c "from huggingface_hub import snapshot_download; snapshot_download(\'ai4bharat/IndicLID-FTN\', local_dir=\'data/models/indiclid/IndicLID-FTN\'); snapshot_download(\'ai4bharat/IndicLID-FTR\', local_dir=\'data/models/indiclid/IndicLID-FTR\')"',
                "# Add --include-bert to setup_level2.py if you also want ai4bharat/IndicLID-BERT (~1.11 GB)",
            ],
        ),
        (
            "4. Download ISL-CSLTR (Mendeley DOI 10.17632/kcmpdxky7p.1, CC BY 4.0: 100 sentences / 700 videos)",
            [
                "# Official release page: https://data.mendeley.com/datasets/kcmpdxky7p/1  (DOI: https://doi.org/10.17632/kcmpdxky7p.1)",
                "python scripts/import_include_poses.py --input data/raw/isl-csltr --output data/lexicon --dataset isl-csltr --license cc-by-4.0",
            ],
        ),
        (
            "5. Source a CC0 1.0 .vrm avatar (do NOT redistribute Pixiv AvatarSample_A/B/C)",
            [
                "# Browse & download CC0 .vrm: https://www.opensourceavatars.com/  (registry: https://github.com/ToxSam/open-source-avatars)",
                "# Drop the downloaded .vrm into the web studio UI (Load VRM button) or apps/web/public/.",
            ],
        ),
        (
            "6. Install Playwright + FFmpeg for deterministic alpha-video export",
            [
                "npm install -D playwright && npx playwright install chromium",
                "winget install Gyan.FFmpeg   # Windows",
                "brew install ffmpeg          # macOS",
                "sudo apt install ffmpeg      # Debian/Ubuntu Linux",
                "node scripts/export_overlay.mjs --check",
            ],
        ),
    ]

    print("isl-caption-box — Verified Level-2 Setup Commands")
    print("=" * 49)
    for title, cmds in sections:
        print(f"\n[{title}]")
        for cmd in cmds:
            print(f"  {cmd}")
    return 0


def find_converter_executable() -> str | None:
    on_path = shutil.which("ct2-transformers-converter")
    if on_path:
        return on_path
    py_dir = Path(sys.executable).resolve().parent
    for candidate_name in ("ct2-transformers-converter", "ct2-transformers-converter.exe"):
        for folder in (py_dir, py_dir / "Scripts", py_dir.parent / "Scripts"):
            cand = folder / candidate_name
            if cand.is_file():
                return str(cand)
    return None


def looks_like_local_path(value: str) -> bool:
    if value.startswith((".", "/", "\\", "~")):
        return True
    if re.match(r"^[A-Za-z]:[\\/]", value):
        return True
    if "\\" in value:
        return True
    return Path(value).exists()


def convert_indictrans2_int8(
    model_dir: str,
    out_dir: Path,
    quantization: str,
    force: bool,
    repo_root: Path,
) -> int:
    converter = find_converter_executable()
    if not converter:
        print(
            "ERROR: `ct2-transformers-converter` was not found on PATH or next to the active Python binary.",
            file=sys.stderr,
        )
        print(
            'Install conversion dependencies with:\n  pip install -e "packages/pipeline[indic]" sentencepiece',
            file=sys.stderr,
        )
        return 2

    if looks_like_local_path(model_dir):
        model_path = Path(model_dir).expanduser()
        if not model_path.exists():
            print(f"ERROR: Local model directory does not exist: {model_path}", file=sys.stderr)
            return 2
        resolved_model = str(model_path.resolve())
    else:
        resolved_model = model_dir.strip()
        if not resolved_model:
            print("ERROR: --model-dir must not be empty.", file=sys.stderr)
            return 2

    target_dir = out_dir if out_dir.is_absolute() else (repo_root / out_dir)
    if target_dir.exists() and any(target_dir.iterdir()) and not force:
        print(
            f"ERROR: Output directory already exists and is not empty: {target_dir}\n"
            "Pass --force to overwrite it.",
            file=sys.stderr,
        )
        return 2

    check_root = target_dir.parent if target_dir.parent.exists() else repo_root
    free_bytes = shutil.disk_usage(check_root).free
    min_required = int(2.5 * GIB)
    if free_bytes < min_required:
        print(
            f"ERROR: Insufficient free disk space ({format_bytes(free_bytes)} free; "
            f"recommend at least {format_bytes(min_required)} for conversion).",
            file=sys.stderr,
        )
        return 2

    target_dir.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        converter,
        "--model",
        resolved_model,
        "--output_dir",
        str(target_dir),
        "--quantization",
        quantization,
        "--trust_remote_code",
    ]
    if force:
        cmd.append("--force")

    print(f"Running: {' '.join(cmd)}")
    print("Note: If converting a gated Hugging Face model, HF_TOKEN is read from the environment (never printed).")
    res = subprocess.run(cmd, check=False)
    if res.returncode != 0:
        print(f"ERROR: Conversion failed with exit code {res.returncode}.", file=sys.stderr)
        return res.returncode

    print(f"\nConverted CTranslate2 ({quantization}) model saved to: {target_dir}")
    print("Configure runtime environment variables:")
    print(f"  INDICTRANS2_CT2_DIR={target_dir.as_posix()}")
    print(f"  INDICTRANS2_TOKENIZER={resolved_model}")
    return 0


def download_indiclid(
    out_dir: Path,
    confirm: bool,
    include_bert: bool,
    repo_root: Path,
) -> int:
    repos = list(INDICLID_BASE_REPOS)
    if include_bert:
        repos.append(INDICLID_BERT_REPO)

    target_dir = out_dir if out_dir.is_absolute() else (repo_root / out_dir)
    est_gb = sum(item[2] for item in repos)

    if not confirm:
        print("REFUSED: Model download requires explicit --confirm.")
        print(f"Target directory : {target_dir}")
        print(f"Estimated size   : ~{est_gb:.2f} GB (MIT license, ungated Hugging Face repos)")
        for repo_id, subdir, size_gb in repos:
            print(f"  - {repo_id:<28} -> {(target_dir / subdir).as_posix()} (~{size_gb:.2f} GB)")
        bert_flag = " --include-bert" if include_bert else ""
        print(
            f"\nRe-run with --confirm to download:\n"
            f"  python scripts/setup_level2.py --download-indiclid --out-dir {out_dir.as_posix()}{bert_flag} --confirm"
        )
        return 2

    check_root = target_dir if target_dir.exists() else (target_dir.parent if target_dir.parent.exists() else repo_root)
    free_bytes = shutil.disk_usage(check_root).free
    min_required = int((est_gb + 1.0) * GIB)
    if free_bytes < min_required:
        print(
            f"ERROR: Insufficient free disk space at {check_root}: "
            f"{format_bytes(free_bytes)} free, need at least {format_bytes(min_required)} "
            f"(~{est_gb:.2f} GB download + 1.0 GB safety margin).",
            file=sys.stderr,
        )
        return 2

    try:
        from huggingface_hub import snapshot_download  # type: ignore[import-not-found]
    except ImportError:
        print(
            "ERROR: Missing optional dependency `huggingface_hub`.\n"
            'Install it with: pip install huggingface_hub  (or pip install -e "packages/pipeline[indic]")',
            file=sys.stderr,
        )
        return 2

    target_dir.mkdir(parents=True, exist_ok=True)
    for repo_id, subdir, _size_gb in repos:
        dest = target_dir / subdir
        print(f"Downloading {repo_id} -> {dest} ...")
        snapshot_download(repo_id=repo_id, local_dir=str(dest))

    print(f"\nIndicLID download complete: {target_dir}")
    print("Set INDICLID_MODEL_PATH to the downloaded fastText .bin model file to enable neural LID in packages/pipeline.")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Level-2 environment audit, AI4Bharat/INCLUDE metadata inspector, "
            "and opt-in IndicLID / IndicTrans2 preparation helper (stdlib-only core)."
        )
    )
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument(
        "--check",
        action="store_true",
        help="Run environment audit: disk, RAM, GPU, Python extras, HF_TOKEN presence, node/ffmpeg/playwright, lexicon count (default).",
    )
    actions.add_argument(
        "--list-include-files",
        action="store_true",
        help="Query Zenodo record 4010759 metadata API to list AI4Bharat/INCLUDE filenames and sizes without downloading.",
    )
    actions.add_argument(
        "--print-commands",
        action="store_true",
        help="Print verified one-line install/export/download commands for Level-2 setup.",
    )
    actions.add_argument(
        "--convert-indictrans2-int8",
        action="store_true",
        help="Convert IndicTrans2 to CTranslate2 INT8 using ct2-transformers-converter.",
    )
    actions.add_argument(
        "--download-indiclid",
        action="store_true",
        help="Download ungated MIT AI4Bharat/IndicLID repos via huggingface_hub (requires --confirm).",
    )

    parser.add_argument(
        "--model-dir",
        default=INDICTRANS2_DEFAULT_REPO,
        help=f"Source local model dir or Hugging Face repo ID for --convert-indictrans2-int8 (default: {INDICTRANS2_DEFAULT_REPO}).",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Output directory (defaults: data/models/indictrans2-indic-en-dist-200M-ct2-int8 or data/models/indiclid).",
    )
    parser.add_argument(
        "--quantization",
        default="int8",
        help="CTranslate2 quantization mode for --convert-indictrans2-int8 (default: int8).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Allow overwriting a non-empty --out-dir during --convert-indictrans2-int8.",
    )
    parser.add_argument(
        "--confirm",
        action="store_true",
        help="Explicitly confirm downloading weights in --download-indiclid.",
    )
    parser.add_argument(
        "--include-bert",
        action="store_true",
        help="Also download ai4bharat/IndicLID-BERT (~1.11 GB fallback) in --download-indiclid.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_include_files:
        return list_include_files()
    if args.print_commands:
        return print_commands()
    if args.convert_indictrans2_int8:
        out_dir = args.out_dir or Path("data/models/indictrans2-indic-en-dist-200M-ct2-int8")
        return convert_indictrans2_int8(
            model_dir=args.model_dir,
            out_dir=out_dir,
            quantization=args.quantization,
            force=args.force,
            repo_root=REPO_ROOT,
        )
    if args.download_indiclid:
        out_dir = args.out_dir or Path("data/models/indiclid")
        return download_indiclid(
            out_dir=out_dir,
            confirm=args.confirm,
            include_bert=args.include_bert,
            repo_root=REPO_ROOT,
        )
    return run_check(REPO_ROOT)


if __name__ == "__main__":
    raise SystemExit(main())

"""Level-4 real-time streaming ASR capability probes, latency tracker, and lazy engine stubs.

Pure Python standard library at import time with zero required ML dependencies.
Optional speech-to-text backends (Faster-Whisper, AI4Bharat IndicConformer) are
imported lazily only when explicitly invoked and never emit fabricated transcripts
or placeholder weights. All referenced packages and models use commercial-safe
permissive licenses (MIT / BSD-3-Clause).
"""

from __future__ import annotations

from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass
from functools import lru_cache
import importlib.util
import inspect
import json
import math
import os
from pathlib import Path
import stat
import threading
import time
from typing import Any, Literal, Protocol, Sequence, runtime_checkable

LatencyStage = Literal[
    "vad_ms",
    "asr_ms",
    "buffer_ms",
    "mt_ms",
    "pose_ms",
    "render_ms",
]

LATENCY_STAGES: tuple[LatencyStage, ...] = (
    "vad_ms",
    "asr_ms",
    "buffer_ms",
    "mt_ms",
    "pose_ms",
    "render_ms",
)

# Targets derived from docs/UPGRADE_ROADMAP.md (Level 4 glass-to-glass latency budget).
L4_BUDGET_P95_MS: float = 3500.0
L4_DEFAULT_MAX_BUFFER_SEC: float = 2.0
L4_DEFAULT_MAX_WORDS: int = 16

L4_STAGE_TARGETS_MS: dict[LatencyStage, dict[str, float]] = {
    "vad_ms": {"p50_ms": 150.0, "p95_ms": 250.0},
    "asr_ms": {"p50_ms": 200.0, "p95_ms": 450.0},
    "buffer_ms": {"p50_ms": 1000.0, "p95_ms": 2000.0},
    "mt_ms": {"p50_ms": 80.0, "p95_ms": 220.0},
    "pose_ms": {"p50_ms": 100.0, "p95_ms": 280.0},
    "render_ms": {"p50_ms": 50.0, "p95_ms": 120.0},
}

INDIC_CONFORMER_MODEL_ID = "ai4bharat/indic-conformer-600m-multilingual"
INDIC_CONFORMER_ENV_VAR = "INDIC_CONFORMER_MODEL_DIR"
FASTER_WHISPER_ENV_VAR = "FASTER_WHISPER_MODEL_DIR"
FASTER_WHISPER_AUTO_DOWNLOAD_ENV = "FASTER_WHISPER_AUTO_DOWNLOAD"

INSTALL_CMD_FASTER_WHISPER = "pip install faster-whisper"
INSTALL_CMD_INDIC_CONFORMER = "pip install torch transformers torchaudio"
INSTALL_CMD_SOUNDDEVICE = "pip install sounddevice"
INSTALL_CMD_WEBRTCVAD = "pip install webrtcvad"
INSTALL_CMD_WEBSOCKETS = "pip install websockets"


def _is_module_available(module_name: str) -> bool:
    """Return True if a Python module can be located without importing it."""
    try:
        return importlib.util.find_spec(module_name) is not None
    except (ImportError, ValueError, ModuleNotFoundError):
        return False


def _is_dir_configured(path: str | None) -> bool:
    return bool(path and os.path.isdir(path))


# Public upstream aliases are deliberately finite. Only explicit operator
# download opt-in may resolve one of these public model repositories; an
# arbitrary repository ID, URL, or invalid configured local path is never
# interpreted as a remote request. This is not a model/provenance approval.
_FW_PUBLIC_REPOS = {
    "tiny": "Systran/faster-whisper-tiny",
    "tiny.en": "Systran/faster-whisper-tiny.en",
    "base": "Systran/faster-whisper-base",
    "base.en": "Systran/faster-whisper-base.en",
    "small": "Systran/faster-whisper-small",
    "small.en": "Systran/faster-whisper-small.en",
    "medium": "Systran/faster-whisper-medium",
    "medium.en": "Systran/faster-whisper-medium.en",
    "large-v1": "Systran/faster-whisper-large-v1",
    "large-v2": "Systran/faster-whisper-large-v2",
    "large-v3": "Systran/faster-whisper-large-v3",
    "large": "Systran/faster-whisper-large-v3",
    "distil-large-v2": "Systran/faster-distil-whisper-large-v2",
    "distil-medium.en": "Systran/faster-distil-whisper-medium.en",
    "distil-small.en": "Systran/faster-distil-whisper-small.en",
    "distil-large-v3": "Systran/faster-distil-whisper-large-v3",
    "distil-large-v3.5": "distil-whisper/distil-large-v3.5-ct2",
    "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    "turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
}
_FW_VOCAB_FILES = ("vocabulary.json", "vocabulary.txt")
_FW_METADATA_CAP = 16 * 1024 * 1024
_FW_LOCAL_ERROR = (
    "Faster-Whisper requires complete, trusted local CTranslate2 model, config, "
    f"tokenizer and vocabulary files. Set {FASTER_WHISPER_ENV_VAR} to a valid local "
    f"directory; {FASTER_WHISPER_AUTO_DOWNLOAD_ENV}=1 permits only a supported public "
    "model alias when no directory is configured. No remote fallback occurred."
)
_INDIC_UNAVAILABLE = (
    f"IndicConformer is unavailable: {INDIC_CONFORMER_MODEL_ID} requires unreviewed "
    "custom model code. A reviewed local integration is required; configuring "
    f"{INDIC_CONFORMER_ENV_VAR} alone cannot enable it. Optional dependencies: "
    f"{INSTALL_CMD_INDIC_CONFORMER}."
)


def _regular_nonempty(path: Path) -> bool:
    try:
        info = path.stat()
        return stat.S_ISREG(info.st_mode) and info.st_size > 0
    except (OSError, ValueError):
        return False


@lru_cache(maxsize=16)
def _fw_metadata_ready(root: str, signature: tuple[tuple[str, int, int, int, int, int], ...]) -> bool:
    # Capability probes occur on the streaming path. Cache only the bounded
    # metadata syntax result keyed by local file identity/size/timestamps;
    # constructor independently reopens and validates every asset. This is a
    # configuration hint, not an integrity or actual-load certificate.
    try:
        for name, *_ in signature:
            _fw_read_metadata(Path(root) / name)
        return True
    except (OSError, ValueError, TypeError, RecursionError, OverflowError):
        return False


def _fw_local_ready(path: str | None) -> bool:
    # No ML import, model load, weight reading, download or authenticity claim.
    if not path:
        return False
    try:
        root = Path(path).absolute()
        if not root.is_dir() or not _regular_nonempty(root / "model.bin"):
            return False
        names = ["config.json", "tokenizer.json"]
        vocab = [name for name in _FW_VOCAB_FILES if os.path.lexists(root / name)]
        if not vocab:
            return False
        names.extend(vocab)
        if os.path.lexists(root / "preprocessor_config.json"):
            names.append("preprocessor_config.json")
        signature = []
        for name in names:
            info = (root / name).stat()
            if not stat.S_ISREG(info.st_mode) or not 0 < info.st_size <= _FW_METADATA_CAP:
                return False
            signature.append((name, info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns))
        return _fw_metadata_ready(str(root), tuple(signature))
    except (OSError, ValueError, TypeError):
        return False


def _fw_auto_repository(model_size: str) -> str | None:
    if os.environ.get(FASTER_WHISPER_AUTO_DOWNLOAD_ENV) != "1" or not isinstance(model_size, str):
        return None
    return _FW_PUBLIC_REPOS.get(model_size)


def _open_regular_model_file(stack: ExitStack, path: Path) -> Any:
    # Open once and retain the handle through the synchronous CTranslate2 load.
    # A Hub cache snapshot may legitimately use symlinks to local regular files;
    # fstat validates the opened object and avoids following a renamed pathname
    # later. Nonblocking open avoids a substituted FIFO blocking this loader.
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NONBLOCK", 0) | getattr(os, "O_BINARY", 0))
    try:
        info = os.fstat(fd)
        if not stat.S_ISREG(info.st_mode) or info.st_size <= 0:
            raise ValueError("Model asset is not a nonempty regular file")
        handle = os.fdopen(fd, "rb")
    except BaseException:
        os.close(fd)
        raise
    return stack.enter_context(handle)


def _reject_nonfinite_model_metadata(_value: str) -> Any:
    raise ValueError("Model metadata is not strict JSON")


def _finite_model_metadata_float(value: str) -> float:
    parsed = float(value)
    if not math.isfinite(parsed):
        raise ValueError("Model metadata is not finite JSON")
    return parsed


def _fw_token_id(value: Any) -> bool:
    # CTranslate2 reads these configuration arrays as integer token IDs.
    return type(value) is int and 0 <= value <= 2**31 - 1


def _validate_fw_tokenizer(model: Any) -> None:
    # Conservative structural check of the documented tokenizer model variants,
    # not a substitute for the tokenizer library validating vocabulary/merges.
    if not isinstance(model, dict):
        raise ValueError("Tokenizer is missing a local model")
    kind, vocab = model.get("type"), model.get("vocab")
    if kind in ("BPE", "WordPiece", "WordLevel"):
        if not isinstance(vocab, dict) or not vocab or not all(_fw_token_id(v) for v in vocab.values()):
            raise ValueError("Tokenizer has no valid token-ID vocabulary")
        if kind == "BPE" and not isinstance(model.get("merges"), list):
            raise ValueError("BPE tokenizer is missing its merge list")
    elif kind == "Unigram":
        if not isinstance(vocab, list) or not vocab or not all(
            isinstance(entry, list) and len(entry) == 2 and isinstance(entry[0], str)
            and type(entry[1]) in (int, float) and math.isfinite(entry[1])
            for entry in vocab
        ):
            raise ValueError("Unigram tokenizer is missing valid vocabulary entries")
    else:
        raise ValueError("Unsupported local tokenizer model variant")


def _fw_read_metadata(path: Path) -> bytes:
    with ExitStack() as reader_stack:
        handle = _open_regular_model_file(reader_stack, path)
        data = handle.read(_FW_METADATA_CAP + 1)
    if not data or len(data) > _FW_METADATA_CAP:
        raise ValueError("Model metadata missing or too large")
    # Validate JSON syntax/shape before downstream constructor, not model quality.
    if path.suffix == ".json":
        parsed = json.loads(data.decode("utf-8"), parse_constant=_reject_nonfinite_model_metadata, parse_float=_finite_model_metadata_float)
        if path.name == "vocabulary.json":
            if not isinstance(parsed, (list, dict)) or not parsed:
                raise ValueError("Vocabulary is not a nonempty JSON list/object")
        elif not isinstance(parsed, dict) or (not parsed and path.name != "preprocessor_config.json"):
            raise ValueError("Model metadata is not a valid JSON object")
        elif path.name == "config.json":
            # Faster-Whisper's documented _verify_model_config requires these
            # keys. Keep the legitimate empty arrays allowed and reject wrong
            # element/container types before reporting structural readiness.
            for name in ("lang_ids", "suppress_ids", "suppress_ids_begin"):
                values = parsed.get(name)
                if not isinstance(values, list) or not all(_fw_token_id(v) for v in values):
                    raise ValueError("Model config is missing required token-ID arrays")
        elif path.name == "tokenizer.json":
            _validate_fw_tokenizer(parsed.get("model"))
    elif not data.decode("utf-8").strip():
        raise ValueError("Vocabulary is empty")
    return data


def _fw_open_files(stack: ExitStack, root: Path) -> dict[str, Any]:
    # Fast-Whisper's local_files_only flag does not guard its missing-tokenizer
    # fallback. Supply the complete documented files mapping and nonempty local
    # tokenizer bytes, not a pathname that can be resolved as a Hub identifier.
    # The weight file is not buffered into Python memory. Constructor reads the
    # opened handle synchronously before ExitStack closes it.
    files: dict[str, Any] = {
        "config.json": _fw_read_metadata(root / "config.json"),
        "tokenizer.json": _fw_read_metadata(root / "tokenizer.json"),
        "model.bin": _open_regular_model_file(stack, root / "model.bin"),
    }
    for name in _FW_VOCAB_FILES:
        if os.path.lexists(root / name):
            files[name] = _fw_read_metadata(root / name)
    if not any(name in files for name in _FW_VOCAB_FILES):
        raise ValueError("No local vocabulary")
    if os.path.lexists(root / "preprocessor_config.json"):
        files["preprocessor_config.json"] = _fw_read_metadata(root / "preprocessor_config.json")
    else:
        # Upstream falls back to reading <model identifier>/preprocessor_config.json
        # when preprocessor bytes are absent. Explicit empty JSON takes exactly
        # its normal default extractor kwargs without any cwd path lookup.
        files["preprocessor_config.json"] = b"{}"
    return files


def _check_non_negative_ms(name: str, value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a non-negative number, got {type(value).__name__}")
    num = float(value)
    if not math.isfinite(num) or num < 0.0:
        raise ValueError(f"{name} must be finite and >= 0, got {value!r}")
    return num


def _percentile(values: Sequence[float], pct: float) -> float:
    """Compute linear-interpolated percentile in pure stdlib."""
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (pct / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return ordered[low]
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def get_asr_capabilities() -> dict[str, Any]:
    """Report installed capabilities without disclosing operator model paths."""
    faster_whisper_pkg = _is_module_available("faster_whisper")
    faster_whisper_model_dir = os.environ.get(FASTER_WHISPER_ENV_VAR, "").strip() or None
    # Preserve the redacted configured-directory compatibility flag; availability
    # is stricter and must match the adapter's default configuration boundary.
    faster_whisper_model_ready = _is_dir_configured(faster_whisper_model_dir)
    faster_whisper_auto_dl = faster_whisper_model_dir is None and _fw_auto_repository("small") is not None
    faster_whisper_available = faster_whisper_pkg and (
        _fw_local_ready(faster_whisper_model_dir) or faster_whisper_auto_dl
    )

    if not faster_whisper_pkg:
        fw_hint: str | None = INSTALL_CMD_FASTER_WHISPER
    elif not faster_whisper_available:
        fw_hint = _FW_LOCAL_ERROR
    elif faster_whisper_auto_dl:
        fw_hint = "Explicit public model download opt-in configured; weights and loading are not verified."
    else:
        fw_hint = None

    transformers_ok = _is_module_available("transformers")
    torch_ok = _is_module_available("torch")
    indic_packages_ok = transformers_ok and torch_ok
    indic_model_dir = os.environ.get(INDIC_CONFORMER_ENV_VAR, "").strip() or None
    indic_model_ready = _is_dir_configured(indic_model_dir)
    indic_available = False  # Unreviewed custom model code is never loaded.
    ic_hint: str | None = _INDIC_UNAVAILABLE

    sounddevice_ok = _is_module_available("sounddevice")
    webrtcvad_ok = _is_module_available("webrtcvad")
    websockets_ok = _is_module_available("websockets")

    return {
        "asr_available": bool(faster_whisper_available or indic_available),
        "audio_vad_available": bool(sounddevice_ok and webrtcvad_ok),
        "faster_whisper": {
            "available": faster_whisper_available,
            "package_installed": faster_whisper_pkg,
            "model_dir": None,  # Compatibility key; raw operator paths are private.
            "model_configured": faster_whisper_model_ready,
            "license": "MIT",
            "install_hint": fw_hint,
        },
        "indic_conformer": {
            "available": indic_available,
            "packages_installed": indic_packages_ok,
            "transformers_installed": transformers_ok,
            "torch_installed": torch_ok,
            "model_dir": None,  # Use model_configured rather than a filesystem path.
            "model_configured": indic_model_ready,
            "default_model_id": INDIC_CONFORMER_MODEL_ID,
            "license": "MIT",
            "install_hint": ic_hint,
        },
        "sounddevice": {
            "available": sounddevice_ok,
            "license": "MIT",
            "install_hint": None if sounddevice_ok else INSTALL_CMD_SOUNDDEVICE,
        },
        "webrtcvad": {
            "available": webrtcvad_ok,
            "license": "MIT",
            "install_hint": None if webrtcvad_ok else INSTALL_CMD_WEBRTCVAD,
        },
        "websockets": {
            "available": websockets_ok,
            "license": "BSD-3-Clause",
            "install_hint": None if websockets_ok else INSTALL_CMD_WEBSOCKETS,
        },
    }


class LatencyBudgetTracker:
    """Thread-safe rolling tracker for Level-4 per-stage streaming latency budgets."""

    def __init__(
        self,
        *,
        max_samples: int = 500,
        budget_p95_ms: float = L4_BUDGET_P95_MS,
    ) -> None:
        if isinstance(max_samples, bool) or not isinstance(max_samples, int) or max_samples < 1:
            raise ValueError(f"max_samples must be a positive int, got {max_samples!r}")
        budget_val = _check_non_negative_ms("budget_p95_ms", budget_p95_ms)
        if budget_val <= 0.0:
            raise ValueError(f"budget_p95_ms must be > 0, got {budget_p95_ms!r}")

        self.max_samples = max_samples
        self.budget_p95_ms = budget_val
        self._lock = threading.Lock()
        self._stages: dict[LatencyStage, deque[float]] = {
            stage: deque(maxlen=max_samples) for stage in LATENCY_STAGES
        }
        self._totals: deque[float] = deque(maxlen=max_samples)
        self._complete: deque[bool] = deque(maxlen=max_samples)

    def record_stage(self, stage: LatencyStage, duration_ms: float) -> None:
        """Record a single stage timing sample in milliseconds."""
        if stage not in self._stages:
            raise ValueError(f"Unknown latency stage {stage!r}; expected one of {LATENCY_STAGES}")
        val = _check_non_negative_ms(stage, duration_ms)
        with self._lock:
            self._stages[stage].append(val)

    def record(
        self,
        *,
        vad_ms: float | None = None,
        asr_ms: float | None = None,
        buffer_ms: float | None = None,
        mt_ms: float | None = None,
        pose_ms: float | None = None,
        render_ms: float | None = None,
    ) -> float:
        """Record one end-to-end sample across any subset of stages and return its total ms."""
        entries: list[tuple[LatencyStage, float]] = []
        raw_map: dict[LatencyStage, float | None] = {
            "vad_ms": vad_ms,
            "asr_ms": asr_ms,
            "buffer_ms": buffer_ms,
            "mt_ms": mt_ms,
            "pose_ms": pose_ms,
            "render_ms": render_ms,
        }
        for stage in LATENCY_STAGES:
            raw_val = raw_map[stage]
            if raw_val is not None:
                entries.append((stage, _check_non_negative_ms(stage, raw_val)))

        total_ms = sum(val for _, val in entries)
        if entries:
            with self._lock:
                for stage, val in entries:
                    self._stages[stage].append(val)
                self._totals.append(total_ms)
                self._complete.append(len(entries) == len(LATENCY_STAGES))
        return round(total_ms, 3)

    def reset(self) -> None:
        """Clear all recorded latency samples."""
        with self._lock:
            for buf in self._stages.values():
                buf.clear()
            self._totals.clear()
            self._complete.clear()

    def stage_stats(self, stage: LatencyStage) -> dict[str, Any]:
        """Return P50/P95 summary and roadmap targets for a single stage."""
        if stage not in self._stages:
            raise ValueError(f"Unknown latency stage {stage!r}; expected one of {LATENCY_STAGES}")
        with self._lock:
            vals = list(self._stages[stage])
        target = L4_STAGE_TARGETS_MS[stage]
        return {
            "count": len(vals),
            "p50_ms": round(_percentile(vals, 50.0), 3),
            "p95_ms": round(_percentile(vals, 95.0), 3),
            "target_p50_ms": target["p50_ms"],
            "target_p95_ms": target["p95_ms"],
        }

    def summary(self) -> dict[str, Any]:
        """Compute per-stage P50/P95, end-to-end total_p95_ms, and L4 budget compliance."""
        with self._lock:
            stage_snapshots = {stage: list(buf) for stage, buf in self._stages.items()}
            totals_snapshot = list(self._totals)
            complete_totals = [total for total, complete in zip(totals_snapshot, self._complete) if complete]

        stages_out: dict[str, dict[str, Any]] = {}
        stage_p50_sum = 0.0
        stage_p95_sum = 0.0
        for stage in LATENCY_STAGES:
            vals = stage_snapshots[stage]
            p50 = _percentile(vals, 50.0)
            p95 = _percentile(vals, 95.0)
            stage_p50_sum += p50
            stage_p95_sum += p95
            target = L4_STAGE_TARGETS_MS[stage]
            stages_out[stage] = {
                "count": len(vals),
                "p50_ms": round(p50, 3),
                "p95_ms": round(p95, 3),
                "target_p50_ms": target["p50_ms"],
                "target_p95_ms": target["p95_ms"],
            }

        if totals_snapshot:
            total_p50 = _percentile(totals_snapshot, 50.0)
            total_p95 = _percentile(totals_snapshot, 95.0)
            sample_count = len(totals_snapshot)
        else:
            total_p50 = stage_p50_sum
            total_p95 = stage_p95_sum
            sample_count = max((len(v) for v in stage_snapshots.values()), default=0)

        return {
            "sample_count": sample_count,
            "budget_p95_ms": round(self.budget_p95_ms, 3),
            "stages": stages_out,
            "total_p50_ms": round(total_p50, 3),
            "total_p95_ms": round(total_p95, 3),
            # Only paired, complete samples establish glass-to-glass budget
            # compliance; partial-stage sums are diagnostic estimates.
            "complete_sample_count": len(complete_totals),
            "complete_p95_ms": round(_percentile(complete_totals, 95.0), 3) if complete_totals else None,
            "within_l4_budget": (
                _percentile(complete_totals, 95.0) <= self.budget_p95_ms
                if complete_totals else None
            ),
        }


@dataclass(frozen=True, slots=True)
class ASRChunk:
    """Single incremental transcription hypothesis produced by a streaming ASR engine."""

    text: str
    timestamp_sec: float
    is_final: bool = False
    language: str | None = None
    backend: str = ""
    latency_ms: float = 0.0


@runtime_checkable
class StreamingASREngine(Protocol):
    """Protocol implemented by optional commercial-safe streaming ASR adapters."""

    name: str
    license: str

    @property
    def is_available(self) -> bool:
        """Return True only when required optional packages and weights are available."""
        ...

    def transcribe_pcm(
        self,
        pcm16_bytes: bytes,
        *,
        sample_rate: int = 16000,
        language: str | None = None,
        timestamp_sec: float = 0.0,
    ) -> ASRChunk:
        """Transcribe a 16-bit mono PCM chunk or raise ImportError when unavailable."""
        ...

    def reset(self) -> None:
        """Clear any buffered audio or streaming decoder state."""
        ...


class FasterWhisperStreamAdapter:
    """Lazy MIT-licensed Faster-Whisper (CTranslate2) streaming ASR adapter."""

    name: str = "faster_whisper"
    license: str = "MIT"

    def __init__(
        self,
        model_size: str = "small",
        *,
        device: str = "auto",
        compute_type: str = "int8",
        model_dir: str | None = None,
    ) -> None:
        self.model_size = model_size
        self.device = device
        self.compute_type = compute_type
        self.model_dir = model_dir or os.environ.get(FASTER_WHISPER_ENV_VAR, "").strip() or None
        self._model: Any = None

    @property
    def is_available(self) -> bool:
        if not _is_module_available("faster_whisper"):
            return False
        if self.model_dir is not None:
            return _fw_local_ready(self.model_dir)
        return _fw_auto_repository(self.model_size) is not None

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        # An explicitly configured broken path must never trigger auto-download.
        repository = None if self.model_dir is not None else _fw_auto_repository(self.model_size)
        if not _fw_local_ready(self.model_dir) and repository is None:
            raise ImportError(_FW_LOCAL_ERROR)
        try:
            from faster_whisper import WhisperModel  # type: ignore[import-not-found]
        except ImportError:
            raise ImportError(
                f"Faster-Whisper dependencies unavailable. Install with: {INSTALL_CMD_FASTER_WHISPER}."
            ) from None

        try:
            # Fail closed for an older/incompatible installed loader instead of
            # passing the local directory to a fallback-prone constructor.
            if not {"files", "local_files_only"} <= set(inspect.signature(WhisperModel).parameters):
                raise TypeError("Unsupported local files loader")
            root = self.model_dir
            if repository is not None:
                from faster_whisper.utils import download_model  # type: ignore[import-not-found]
                # This opt-in is only for a fixed public model, never a caller-
                # chosen remote path. Do not transmit an ambient HF credential.
                root = download_model(repository, local_files_only=False, use_auth_token=False)
            if not _fw_local_ready(root):
                raise ValueError("Incomplete local model")
            with ExitStack() as stack:
                files = _fw_open_files(stack, Path(root))
                loaded = WhisperModel(
                    "signsaath-local-whisper", device=self.device, compute_type=self.compute_type,
                    files=files, local_files_only=True,
                )
        except Exception:
            # Native/library failures often include paths; do not expose them or
            # fall through to a model-name/tokenizer download on local failure.
            raise ImportError(_FW_LOCAL_ERROR) from None
        self._model = loaded
        return self._model

    def transcribe_pcm(
        self,
        pcm16_bytes: bytes,
        *,
        sample_rate: int = 16000,
        language: str | None = None,
        timestamp_sec: float = 0.0,
    ) -> ASRChunk:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        model = self._ensure_model()
        t0 = time.perf_counter()

        import io
        import wave

        wav_buf = io.BytesIO()
        with wave.open(wav_buf, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(sample_rate)
            wav_file.writeframes(pcm16_bytes)
        wav_buf.seek(0)

        try:
            segments, info = model.transcribe(wav_buf, language=language or None, vad_filter=False)
            text = " ".join(seg.text.strip() for seg in segments if getattr(seg, "text", "").strip()).strip()
            detected_lang = getattr(info, "language", language)
        except Exception:
            raise RuntimeError("Faster-Whisper local transcription failed; no text was produced.") from None
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return ASRChunk(
            text=text,
            timestamp_sec=max(0.0, float(timestamp_sec)),
            is_final=True,
            language=detected_lang,
            backend=self.name,
            latency_ms=latency_ms,
        )

    def reset(self) -> None:
        return None


class IndicConformerStreamAdapter:
    """Lazy MIT-licensed AI4Bharat IndicConformer streaming ASR adapter."""

    name: str = "indic_conformer"
    license: str = "MIT"

    def __init__(
        self,
        model_dir: str | None = None,
        *,
        device: str = "auto",
        decoder: Literal["ctc", "rnnt"] = "rnnt",
    ) -> None:
        if decoder not in ("ctc", "rnnt"):
            raise ValueError(f"decoder must be 'ctc' or 'rnnt', got {decoder!r}")
        self.model_dir = model_dir or os.environ.get(INDIC_CONFORMER_ENV_VAR, "").strip() or None
        self.device = device
        self.decoder = decoder
        self._model: Any = None

    @property
    def is_available(self) -> bool:
        # The advertised upstream checkpoint requires custom auto_map Python
        # code. Merely placing it locally does not make that code trusted.
        return False

    def _ensure_model(self) -> Any:
        # Do not import Transformers or execute/download model-repository code.
        # A separately reviewed, pinned local architecture is a future gate.
        raise ImportError(_INDIC_UNAVAILABLE)

    def transcribe_pcm(
        self,
        pcm16_bytes: bytes,
        *,
        sample_rate: int = 16000,
        language: str | None = None,
        timestamp_sec: float = 0.0,
    ) -> ASRChunk:
        if sample_rate <= 0:
            raise ValueError(f"sample_rate must be positive, got {sample_rate}")
        raise ImportError(_INDIC_UNAVAILABLE)

    def reset(self) -> None:
        return None

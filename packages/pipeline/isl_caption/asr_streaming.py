"""Level-4 real-time streaming ASR capability probes, latency tracker, and lazy engine stubs.

Pure Python standard library at import time with zero required ML dependencies.
Optional speech-to-text backends (Faster-Whisper, AI4Bharat IndicConformer) are
imported lazily only when explicitly invoked and never emit fabricated transcripts
or placeholder weights. All referenced packages and models use commercial-safe
permissive licenses (MIT / BSD-3-Clause).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import importlib.util
import math
import os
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
    faster_whisper_model_ready = _is_dir_configured(faster_whisper_model_dir)
    faster_whisper_auto_dl = os.environ.get(FASTER_WHISPER_AUTO_DOWNLOAD_ENV) == "1"
    faster_whisper_available = faster_whisper_pkg and (faster_whisper_model_ready or faster_whisper_auto_dl)

    if not faster_whisper_pkg:
        fw_hint: str | None = INSTALL_CMD_FASTER_WHISPER
    elif not faster_whisper_available:
        fw_hint = (
            f"Set {FASTER_WHISPER_ENV_VAR} to a local CTranslate2 Whisper model directory "
            f"(or set {FASTER_WHISPER_AUTO_DOWNLOAD_ENV}=1)."
        )
    else:
        fw_hint = None

    transformers_ok = _is_module_available("transformers")
    torch_ok = _is_module_available("torch")
    indic_packages_ok = transformers_ok and torch_ok
    indic_model_dir = os.environ.get(INDIC_CONFORMER_ENV_VAR, "").strip() or None
    indic_model_ready = _is_dir_configured(indic_model_dir)
    indic_available = indic_packages_ok and indic_model_ready

    if not indic_packages_ok:
        ic_hint: str | None = INSTALL_CMD_INDIC_CONFORMER
    elif not indic_model_ready:
        ic_hint = (
            f"Download {INDIC_CONFORMER_MODEL_ID} (MIT) and set {INDIC_CONFORMER_ENV_VAR} "
            "to the local model directory."
        )
    else:
        ic_hint = None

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
        if _is_dir_configured(self.model_dir):
            return True
        return os.environ.get(FASTER_WHISPER_AUTO_DOWNLOAD_ENV) == "1"

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            from faster_whisper import WhisperModel  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                f"Faster-Whisper is not installed. Install with: {INSTALL_CMD_FASTER_WHISPER} "
                "(MIT license; also requires a local model directory or "
                f"{FASTER_WHISPER_AUTO_DOWNLOAD_ENV}=1)."
            ) from exc

        if not _is_dir_configured(self.model_dir) and os.environ.get(FASTER_WHISPER_AUTO_DOWNLOAD_ENV) != "1":
            raise ImportError(
                "Faster-Whisper model weights are not configured locally. "
                f"Set {FASTER_WHISPER_ENV_VAR} to a local CTranslate2 Whisper directory "
                f"(or set {FASTER_WHISPER_AUTO_DOWNLOAD_ENV}=1 to allow download). "
                f"Install command: {INSTALL_CMD_FASTER_WHISPER}"
            )

        target = self.model_dir if _is_dir_configured(self.model_dir) else self.model_size
        self._model = WhisperModel(target, device=self.device, compute_type=self.compute_type)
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

        segments, info = model.transcribe(wav_buf, language=language or None, vad_filter=False)
        text = " ".join(seg.text.strip() for seg in segments if getattr(seg, "text", "").strip()).strip()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        detected_lang = getattr(info, "language", language)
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
        return (
            _is_module_available("transformers")
            and _is_module_available("torch")
            and _is_dir_configured(self.model_dir)
        )

    def _ensure_model(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            import torch  # type: ignore[import-not-found]
            from transformers import AutoModel  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                f"IndicConformer requires PyTorch and Transformers. Install with: "
                f"{INSTALL_CMD_INDIC_CONFORMER} (model: {INDIC_CONFORMER_MODEL_ID}, MIT license)."
            ) from exc

        if not _is_dir_configured(self.model_dir):
            raise ImportError(
                f"IndicConformer model weights are not configured locally. "
                f"Download {INDIC_CONFORMER_MODEL_ID} (MIT) and set {INDIC_CONFORMER_ENV_VAR} "
                f"to the local directory (or pass model_dir=...). "
                f"Optional deps install command: {INSTALL_CMD_INDIC_CONFORMER}"
            )

        target_device = self.device
        if target_device == "auto":
            target_device = "cuda" if torch.cuda.is_available() else "cpu"
        model = AutoModel.from_pretrained(self.model_dir, trust_remote_code=True)
        self._model = model.to(target_device).eval()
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

        import array
        import torch  # type: ignore[import-not-found]

        pcm = array.array("h")
        pcm.frombytes(pcm16_bytes[: len(pcm16_bytes) - (len(pcm16_bytes) % 2)])
        wav_tensor = torch.tensor(pcm, dtype=torch.float32) / 32768.0
        wav_tensor = wav_tensor.unsqueeze(0)
        lang_code = (language or "hi").split("_", 1)[0]
        with torch.inference_mode():
            text = str(model(wav_tensor, lang_code, self.decoder)).strip()
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return ASRChunk(
            text=text,
            timestamp_sec=max(0.0, float(timestamp_sec)),
            is_final=True,
            language=lang_code,
            backend=self.name,
            latency_ms=latency_ms,
        )

    def reset(self) -> None:
        return None

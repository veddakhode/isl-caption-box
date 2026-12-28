"""Optional FastAPI HTTP service wrapping the isl_caption pipeline."""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any

from .asr_streaming import (
    L4_BUDGET_P95_MS,
    L4_DEFAULT_MAX_BUFFER_SEC,
    L4_DEFAULT_MAX_WORDS,
    get_asr_capabilities,
)
from .gloss import gloss_for_translation, pose_preview_warnings
from .lexicon import Lexicon
from .pose_io import build_plan
from .schema import Cue, SCHEMA_VERSION
from .streaming import StreamingSessionManager
from .subtitles import parse_subtitles
from .translate import (
    is_neural_translation_available,
    list_languages,
    normalize_language_tag,
    translate_texts,
)

try:
    from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel, Field

    _FASTAPI_AVAILABLE = True

    class PlanRequest(BaseModel):
        text: str = Field(..., description="Plain script text, .srt, or .vtt content")
        source_lang: str | None = Field(default="auto", description="Flores-200 tag, alias, or 'auto'")
        format: str = Field(default="auto", description="'auto', 'srt', 'vtt', or 'text'")
        fps: int = Field(default=30, ge=1, le=120)
        wpm: int = Field(default=130, ge=30, le=320)
        prefer_neural: bool = Field(default=True)
        allow_non_commercial: bool | None = Field(default=None)

    class TranslateRequest(BaseModel):
        text: str = Field(..., description="Plain script text, .srt, or .vtt content")
        source_lang: str | None = Field(default="auto", description="Flores-200 tag, alias, or 'auto'")
        format: str = Field(default="auto", description="'auto', 'srt', 'vtt', or 'text'")
        wpm: int = Field(default=130, ge=30, le=320)
        prefer_neural: bool = Field(default=True)
        allow_non_commercial: bool | None = Field(default=None)

    class StreamChunkRequest(BaseModel):
        session_id: str = Field(..., min_length=1, max_length=128, description="Isolated stream session identifier")
        text: str = Field(default="", description="Partial or rolling caption text chunk")
        timestamp_sec: float | None = Field(default=None, ge=0.0, description="Optional stream timestamp in seconds")
        flush: bool = Field(default=False, description="Force-flush any buffered clause after ingesting text")
        reset: bool = Field(default=False, description="Clear session buffer and overlap history before processing")
        source_lang: str | None = Field(default="auto", description="Flores-200 tag, alias, or 'auto'")
        wpm: int = Field(default=130, ge=30, le=320)
        max_buffer_sec: float = Field(default=4.0, gt=0.0, le=60.0)
        max_words: int = Field(default=16, ge=2, le=80)
        prefer_neural: bool = Field(default=True)
        allow_non_commercial: bool | None = Field(default=None)
except ImportError:
    _FASTAPI_AVAILABLE = False


def _require_fastapi() -> None:
    if not _FASTAPI_AVAILABLE:
        raise ImportError(
            "FastAPI server dependencies are not installed. "
            "Install with: pip install -e '.[api]'"
        )


def create_app(
    *,
    lexicon_manifest: str | Path | None = None,
    allow_non_commercial: bool = False,
) -> Any:
    """Create and configure the FastAPI app for local/server caption planning."""
    _require_fastapi()

    lexicon = Lexicon(
        manifest_path=lexicon_manifest,
        allow_non_commercial=allow_non_commercial,
    )
    stream_sessions = StreamingSessionManager(max_sessions=256)

    def _resolve_lexicon(req_allow_nc: bool | None) -> Lexicon:
        effective = lexicon.allow_non_commercial if req_allow_nc is None else req_allow_nc
        if effective and not lexicon.allow_non_commercial:
            raise ValueError("Non-commercial assets require server startup in research mode.")
        if effective == lexicon.allow_non_commercial:
            return lexicon
        return Lexicon(
            manifest_path=lexicon_manifest,
            allow_non_commercial=effective,
        )

    api = FastAPI(
        title="isl-caption-box Pipeline API",
        version=SCHEMA_VERSION,
        description="Multilingual Indian Sign Language (ISL) caption planning API targeting CaptionPlan v1.0.0",
    )

    api.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:4173",
            "http://127.0.0.1:4173",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
        ],
        allow_origin_regex=r"^https?://(localhost|127\.0\.0\.1)(:\d+)?$",
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @api.get("/api/health")
    def health() -> dict[str, Any]:
        summary = lexicon.summary()
        return {
            "status": "ok",
            "schema_version": SCHEMA_VERSION,
            "lexicon_entries": summary["total_entries"],
            "local_lexicon_entries": summary["local_count"],
            "loaded_local_lexicon_entries": summary["loaded_local_count"],
            "translation_neural_available": is_neural_translation_available(),
        }

    @api.get("/api/languages")
    def languages() -> dict[str, Any]:
        langs = list_languages(include_alternates=True)
        return {
            "count": len(langs),
            "scheduled_count": len([item for item in langs if item["scheduled"] and item["is_primary_tag"]]),
            "languages": langs,
        }

    @api.get("/api/lexicon")
    def get_lexicon() -> dict[str, Any]:
        return lexicon.summary()

    @api.get("/api/lexicon/{gloss}")
    def get_lexicon_entry(gloss: str) -> dict[str, Any]:
        entry = lexicon.get_entry(gloss)
        if entry is None:
            raise HTTPException(
                status_code=404,
                detail=f"Lexicon entry not found for gloss: {gloss!r}",
            )
        meta = entry.to_metadata()
        meta["attribution"] = f"{entry.source_dataset} ({entry.license})"
        return meta

    @api.post("/api/translate")
    def translate_only(payload: TranslateRequest) -> dict[str, Any]:
        try:
            active_lex = _resolve_lexicon(payload.allow_non_commercial)
            _resolved_fmt, raw_cues = parse_subtitles(payload.text, fmt=payload.format, wpm=payload.wpm)
            tr = translate_texts(
                [cue.text for cue in raw_cues],
                source_lang=payload.source_lang,
                prefer_neural=payload.prefer_neural,
            )
            warnings: list[str] = list(tr.warnings)
            cues: list[Cue] = []
            for index, (raw_cue, eng_text) in enumerate(zip(raw_cues, tr.translations)):
                available = tr.can_gloss(index)
                gloss_res = gloss_for_translation(
                    eng_text,
                    available=available,
                    start_sec=raw_cue.start_sec,
                    end_sec=raw_cue.end_sec,
                    lexicon=active_lex,
                )
                cue = Cue(
                    id=f"cue-{raw_cue.index:04d}",
                    index=raw_cue.index,
                    start_sec=raw_cue.start_sec,
                    end_sec=raw_cue.end_sec,
                    source_text=raw_cue.text,
                    english_text=eng_text if available else "",
                    gloss_tokens=gloss_res.tokens,
                    nmm_markers=gloss_res.nmm_markers,
                )
                cue.validate()
                cues.append(cue)

            warnings.extend(active_lex.warnings)
            warnings.extend(pose_preview_warnings([token for cue in cues for token in cue.gloss_tokens]))
            warnings = list(dict.fromkeys(warnings))
            duration_sec = round(max((cue.end_sec for cue in cues), default=0.0), 4)
            return {
                "version": SCHEMA_VERSION,
                "source_language": tr.source_language,
                "source_language_label": tr.source_language_label,
                "detector_backend": tr.detector_backend,
                "translation_backend": tr.translation_backend,
                "duration_sec": duration_sec,
                "cues": [cue.to_dict() for cue in cues],
                "warnings": warnings,
            }
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    def _process_stream_chunk(
        *,
        session_id: str,
        text: str,
        timestamp_sec: float | None,
        flush: bool,
        reset: bool,
        source_lang: str | None,
        wpm: int,
        max_buffer_sec: float,
        max_words: int,
        prefer_neural: bool,
        allow_non_commercial_req: bool | None,
    ) -> dict[str, Any]:
        normalized_lang = normalize_language_tag(source_lang)
        active_lex = _resolve_lexicon(allow_non_commercial_req)
        buf = stream_sessions.get_or_create(
            session_id,
            source_lang=normalized_lang if normalized_lang is not None else "auto",
            wpm=wpm,
            max_buffer_sec=max_buffer_sec,
            max_words=max_words,
            prefer_neural=prefer_neural,
            lexicon=active_lex,
        )
        if reset:
            buf.reset()
            if not text.strip() and not flush:
                return {
                    "session_id": session_id,
                    "flushed": False,
                    "emitted": [],
                    "pending_text": "",
                    "pending_word_count": 0,
                    "deduplicated_words": 0,
                    "buffer_age_sec": 0.0,
                }

        update = buf.push(text, timestamp=timestamp_sec)
        if flush:
            flush_update = buf.flush(timestamp=timestamp_sec)
            merged = list(update.emitted) + list(flush_update.emitted)
            return {
                "session_id": session_id,
                "flushed": bool(merged),
                "emitted": [clause.to_dict() for clause in merged],
                "pending_text": flush_update.pending_text,
                "pending_word_count": flush_update.pending_word_count,
                "deduplicated_words": update.deduplicated_words,
                "buffer_age_sec": flush_update.buffer_age_sec,
            }
        return update.to_dict()

    @api.get("/api/streaming/capabilities")
    def streaming_capabilities() -> dict[str, Any]:
        caps = get_asr_capabilities()
        caps["default_max_buffer_sec"] = L4_DEFAULT_MAX_BUFFER_SEC
        caps["default_max_words"] = L4_DEFAULT_MAX_WORDS
        caps["l4_budget_p95_ms"] = L4_BUDGET_P95_MS
        return caps

    @api.post("/api/stream-chunk")
    def stream_chunk(payload: StreamChunkRequest) -> dict[str, Any]:
        try:
            return _process_stream_chunk(
                session_id=payload.session_id,
                text=payload.text,
                timestamp_sec=payload.timestamp_sec,
                flush=payload.flush,
                reset=payload.reset,
                source_lang=payload.source_lang,
                wpm=payload.wpm,
                max_buffer_sec=payload.max_buffer_sec,
                max_words=payload.max_words,
                prefer_neural=payload.prefer_neural,
                allow_non_commercial_req=payload.allow_non_commercial,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.websocket("/api/ws/stream")
    async def stream_websocket(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            while True:
                asr_available = bool(get_asr_capabilities()["asr_available"])
                t0 = time.perf_counter()
                try:
                    raw_msg = await websocket.receive_json()
                    if not isinstance(raw_msg, dict):
                        raise ValueError("WebSocket message must be a JSON object.")

                    raw_session_id = raw_msg.get("session_id")
                    if raw_session_id is None:
                        session_id = "ws-default"
                    elif isinstance(raw_session_id, str):
                        session_id = raw_session_id.strip()
                    else:
                        raise ValueError("session_id must be a string.")
                    if not session_id or len(session_id) > 128:
                        raise ValueError("session_id must be 1..128 characters.")

                    raw_text = raw_msg.get("text", "")
                    if raw_text is None:
                        text = ""
                    elif isinstance(raw_text, str):
                        text = raw_text
                    else:
                        raise ValueError("text must be a string.")

                    raw_ts = raw_msg.get("timestamp_sec", None)
                    if raw_ts is None:
                        timestamp_sec: float | None = None
                    elif isinstance(raw_ts, bool) or not isinstance(raw_ts, (int, float)):
                        raise ValueError("timestamp_sec must be a non-negative number.")
                    else:
                        timestamp_sec = float(raw_ts)
                        if not math.isfinite(timestamp_sec) or timestamp_sec < 0.0:
                            raise ValueError("timestamp_sec must be finite and >= 0.")

                    flush = bool(raw_msg.get("flush", False))
                    reset = bool(raw_msg.get("reset", False))

                    raw_lang = raw_msg.get("source_lang", "auto")
                    if raw_lang is not None and not isinstance(raw_lang, str):
                        raise ValueError("source_lang must be a string or null.")

                    raw_wpm = raw_msg.get("wpm", 130)
                    if isinstance(raw_wpm, bool) or not isinstance(raw_wpm, int) or not (30 <= raw_wpm <= 320):
                        raise ValueError("wpm must be an integer in [30, 320].")

                    raw_max_buf = raw_msg.get("max_buffer_sec", L4_DEFAULT_MAX_BUFFER_SEC)
                    if isinstance(raw_max_buf, bool) or not isinstance(raw_max_buf, (int, float)):
                        raise ValueError("max_buffer_sec must be a number in (0, 60].")
                    max_buffer_sec = float(raw_max_buf)
                    if not math.isfinite(max_buffer_sec) or not (0.0 < max_buffer_sec <= 60.0):
                        raise ValueError("max_buffer_sec must be in (0, 60].")

                    raw_max_words = raw_msg.get("max_words", L4_DEFAULT_MAX_WORDS)
                    if (
                        isinstance(raw_max_words, bool)
                        or not isinstance(raw_max_words, int)
                        or not (2 <= raw_max_words <= 80)
                    ):
                        raise ValueError("max_words must be an integer in [2, 80].")

                    prefer_neural = bool(raw_msg.get("prefer_neural", True))
                    raw_allow_nc = raw_msg.get("allow_non_commercial", None)
                    if raw_allow_nc is not None and not isinstance(raw_allow_nc, bool):
                        raise ValueError("allow_non_commercial must be a boolean or null.")

                    result = _process_stream_chunk(
                        session_id=session_id,
                        text=text,
                        timestamp_sec=timestamp_sec,
                        flush=flush,
                        reset=reset,
                        source_lang=raw_lang,
                        wpm=raw_wpm,
                        max_buffer_sec=max_buffer_sec,
                        max_words=raw_max_words,
                        prefer_neural=prefer_neural,
                        allow_non_commercial_req=raw_allow_nc,
                    )
                    result["processing_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
                    result["asr_available"] = asr_available
                    await websocket.send_json(result)
                except (ValueError, TypeError) as exc:
                    await websocket.send_json(
                        {
                            "error": str(exc),
                            "processing_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                            "asr_available": asr_available,
                        }
                    )
        except WebSocketDisconnect:
            return

    @api.post("/api/plan")
    def create_plan(payload: PlanRequest) -> dict[str, Any]:
        try:
            active_lex = _resolve_lexicon(payload.allow_non_commercial)
            plan = build_plan(
                payload.text,
                source_lang=payload.source_lang,
                fmt=payload.format,
                fps=payload.fps,
                wpm=payload.wpm,
                lexicon=active_lex,
                prefer_neural=payload.prefer_neural,
            )
            return plan.to_dict()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @api.post("/api/subtitles")
    async def upload_subtitles(
        file: UploadFile = File(...),
        source_lang: str = Form("auto"),
        fps: int = Form(30),
        wpm: int = Form(130),
        prefer_neural: bool = Form(True),
        allow_non_commercial_form: bool = Form(allow_non_commercial, alias="allow_non_commercial"),
    ) -> dict[str, Any]:
        raw_bytes = await file.read()
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HTTPException(status_code=400, detail="Uploaded file must be UTF-8 encoded text.") from exc

        suffix = Path(file.filename or "").suffix.lower().lstrip(".")
        fmt = suffix if suffix in {"srt", "vtt"} else "auto"
        try:
            active_lex = _resolve_lexicon(allow_non_commercial_form)
            plan = build_plan(
                text,
                source_lang=source_lang,
                fmt=fmt,
                fps=fps,
                wpm=wpm,
                lexicon=active_lex,
                prefer_neural=prefer_neural,
            )
            return plan.to_dict()
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return api


app = create_app() if _FASTAPI_AVAILABLE else None

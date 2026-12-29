"""Optional FastAPI HTTP service wrapping the isl_caption pipeline."""

from __future__ import annotations

import asyncio
from contextlib import contextmanager
import json
import logging
import math
from pathlib import Path
import threading
import time
from typing import Any, Literal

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
from .service_limits import (
    LocalRequestGuard, MAX_BODY_BYTES, MAX_STREAM_CHARS, MAX_TEXT_CHARS,
    MAX_WS_MESSAGE_BYTES, WS_IDLE_TIMEOUT_SEC, RequestLimitError,
    check_cue_budget, configured_hosts, configured_origins,
)
from .service_sessions import IssuedStreamSessions, SessionError
from .stream_plan import CACHE_TTL_SEC, MAX_CACHED_BYTES, MAX_CACHED_CLAUSES, StreamPlanLookupError, render_cached_clause
from .subtitles import parse_subtitles
from .translate import (
    is_neural_translation_available,
    list_languages,
    normalize_language_tag,
    translate_texts,
)

_LOGGER = logging.getLogger(__name__)
_SAFE_INPUT_MESSAGES = frozenset({
    "Non-commercial assets require server startup in research mode.",
    "chunk_id cannot accompany flush or reset.",
    "WebSocket message must be a JSON object.",
    "session_id must be a non-empty server-issued token.",
    "timestamp must be finite and non-negative",
    "Invalid chunk_kind.",
    "chunk_id requires nonempty final text and must be 1–128 characters.",
    "chunk_id was already used for different final text.",
    "Pending stream text too large; flush or reset before sending more.",
})


def _public_input_error(exc: Exception, *, stream: bool = False) -> str:
    message = str(exc)
    if message in _SAFE_INPUT_MESSAGES:
        return message
    if message.startswith("Unsupported language tag:"):
        return "Unsupported language tag. Use auto or a supported Flores-200 tag."
    if message.startswith("Unsupported subtitle format:"):
        return "Unsupported subtitle format. Use auto, srt, vtt, or text."
    if message.startswith(("Invalid subtitle timestamp:", "Out-of-range subtitle timestamp:",
                           "SRT cue end timestamp", "WebVTT cue end timestamp")):
        return "Invalid subtitle timestamp or cue order. Check the subtitle timing."
    _LOGGER.debug("Rejected API input: stream=%s exception_type=%s", stream, type(exc).__name__)
    return ("Invalid stream request. Check source language, timestamp and caption fields." if stream else
            "Invalid caption request. Check source language, format and subtitle timing.")


def _public_lexicon_entry(meta: dict[str, Any]) -> dict[str, Any]:
    # Keep fields for compatibility, but paths are operator-local, not URLs.
    return {**meta, "pose_path": None}


try:
    from fastapi import FastAPI, File, Form, HTTPException, Request, Response, UploadFile, WebSocket, WebSocketDisconnect
    from fastapi.middleware.cors import CORSMiddleware
    from fastapi.exceptions import RequestValidationError
    from fastapi.responses import JSONResponse
    from pydantic import BaseModel, Field, StrictBool, ValidationError, conint
    from starlette.concurrency import run_in_threadpool

    _FASTAPI_AVAILABLE = True

    class PlanRequest(BaseModel):
        text: str = Field(..., max_length=MAX_TEXT_CHARS, description="Plain script text, .srt, or .vtt content")
        source_lang: str | None = Field(default="auto", description="Flores-200 tag, alias, or 'auto'")
        format: str = Field(default="auto", description="'auto', 'srt', 'vtt', or 'text'")
        fps: int = Field(default=30, ge=1, le=120)
        wpm: int = Field(default=130, ge=30, le=320)
        prefer_neural: StrictBool = Field(default=True)
        allow_non_commercial: StrictBool | None = Field(default=None)

    class TranslateRequest(BaseModel):
        text: str = Field(..., max_length=MAX_TEXT_CHARS, description="Plain script text, .srt, or .vtt content")
        source_lang: str | None = Field(default="auto", description="Flores-200 tag, alias, or 'auto'")
        format: str = Field(default="auto", description="'auto', 'srt', 'vtt', or 'text'")
        wpm: int = Field(default=130, ge=30, le=320)
        prefer_neural: StrictBool = Field(default=True)
        allow_non_commercial: StrictBool | None = Field(default=None)

    class StreamChunkRequest(BaseModel):
        session_id: str = Field(..., min_length=1, max_length=128, description="Server-issued stream session capability")
        text: str = Field(default="", max_length=MAX_STREAM_CHARS, description="Partial or rolling caption text chunk")
        timestamp_sec: float | None = Field(default=None, ge=0.0, description="Optional stream timestamp in seconds")
        chunk_kind: Literal["rolling", "final"] = Field(default="rolling", description="Rolling caption revision or independent finalized text")
        chunk_id: str | None = Field(default=None, min_length=1, max_length=128, description="Optional final-chunk retry identifier")
        flush: StrictBool = Field(default=False, description="Force-flush any buffered clause after ingesting text")
        reset: StrictBool = Field(default=False, description="Clear session buffer and overlap history before processing")
        source_lang: str | None = Field(default="auto", description="Flores-200 tag, alias, or 'auto'")
        wpm: int = Field(default=130, ge=30, le=320)
        max_buffer_sec: float = Field(default=4.0, gt=0.0, le=60.0)
        max_words: int = Field(default=16, ge=2, le=80)
        prefer_neural: StrictBool = Field(default=True)
        allow_non_commercial: StrictBool | None = Field(default=None)

        # This is a text transport, not server-side audio ingestion. Reject
        # unknown fields instead of silently acknowledging dropped audio or
        # misspelled caption fields, including on the implicit-session WS path.
        if hasattr(BaseModel, "model_config"):  # Pydantic v2
            model_config = {"extra": "forbid"}
        else:
            class Config:
                extra = "forbid"

    class StreamPlanRequest(BaseModel):
        session_id: str = Field(..., min_length=1, max_length=128)
        stream_generation: conint(strict=True, ge=0, le=2_147_483_647)
        cue_index: conint(strict=True, ge=1, le=2_147_483_647)
        fps: conint(strict=True, ge=1, le=60) = 30

        if hasattr(BaseModel, "model_config"):  # Pydantic v2
            model_config = {"extra": "forbid"}
        else:  # Pydantic v1 compatibility
            class Config:
                extra = "forbid"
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
    allowed_origins: list[str] | None = None,
) -> Any:
    """Create and configure the FastAPI app for local/server caption planning."""
    _require_fastapi()

    lexicon = Lexicon(
        manifest_path=lexicon_manifest,
        allow_non_commercial=allow_non_commercial,
    )
    # Keep a stable per-policy lexicon within this process, so emitted
    # capture identities can be rechecked without retaining large assets
    # per cache entry. Runtime consent is checked again at render time.
    commercial_lexicon = (
        Lexicon(manifest_path=lexicon_manifest, allow_non_commercial=False)
        if lexicon.allow_non_commercial else lexicon
    )
    stream_sessions = IssuedStreamSessions(max_sessions=256)
    work_slots = threading.BoundedSemaphore(2)
    origins = configured_origins(allowed_origins or [])
    hosts = configured_hosts(origins)

    @contextmanager
    def _job():
        if not work_slots.acquire(blocking=False):
            raise SessionError("Server is busy; retry later.", status_code=429, code="capacity")
        try:
            yield
        finally:
            work_slots.release()

    def _stream_error(exc: SessionError) -> HTTPException:
        # Avoid exposing tokens or captions in HTTP validation messages.
        return HTTPException(status_code=exc.status_code, detail=str(exc))


    def _resolve_lexicon(req_allow_nc: bool | None) -> Lexicon:
        effective = lexicon.allow_non_commercial if req_allow_nc is None else req_allow_nc
        if effective and not lexicon.allow_non_commercial:
            raise ValueError("Non-commercial assets require server startup in research mode.")
        if effective == lexicon.allow_non_commercial:
            return lexicon
        return commercial_lexicon

    api = FastAPI(
        title="isl-caption-box Pipeline API",
        version=SCHEMA_VERSION,
        description="Multilingual Indian Sign Language (ISL) caption planning API targeting CaptionPlan v1.0.0",
    )

    api.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["Content-Type"],
    )
    # The outer guard also covers WebSockets (CORS middleware does not).
    api.add_middleware(LocalRequestGuard, origins=origins, hosts=hosts)

    @api.exception_handler(RequestValidationError)
    async def invalid_request(_request: Request, _exc: RequestValidationError) -> JSONResponse:
        # Pydantic's default details can echo submitted captions and session tokens.
        return JSONResponse(
            status_code=422,
            content={"detail": "Invalid request fields or input too long. Check the API limits and schema."},
            headers={"Cache-Control": "no-store"},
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
            "runtime_consent_mode": summary["runtime_consent_mode"],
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
        summary = lexicon.summary()
        return {**summary, "manifest_path": None,
                "manifest_configured": summary["manifest_path"] is not None,
                "entries": [_public_lexicon_entry(item) for item in summary["entries"]]}

    @api.get("/api/lexicon/{gloss}")
    def get_lexicon_entry(gloss: str) -> dict[str, Any]:
        try:
            with _job():
                entry = lexicon.get_entry(gloss)
        except SessionError as exc:
            raise _stream_error(exc) from exc
        if entry is None:
            raise HTTPException(
                status_code=404,
                detail=f"Lexicon entry not found for gloss: {gloss!r}",
            )
        meta = _public_lexicon_entry(entry.to_metadata())
        meta["attribution"] = f"{entry.source_dataset} ({entry.license})"
        return meta

    @api.post("/api/translate")
    def translate_only(payload: TranslateRequest) -> dict[str, Any]:
        try:
            with _job():
                active_lex = _resolve_lexicon(payload.allow_non_commercial)
                _resolved_fmt, raw_cues = parse_subtitles(payload.text, fmt=payload.format, wpm=payload.wpm)
                check_cue_budget(raw_cues)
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
                    "cue_language_routes": [
                        {**route.to_dict(), "cue_id": cue.id,
                         "translation_backend": tr.cue_translation_backends[index],
                         "translation_available": tr.can_gloss(index)}
                        for index, (cue, route) in enumerate(zip(cues, tr.cue_language_routes))
                    ],
                    "duration_sec": duration_sec,
                    "cues": [cue.to_dict() for cue in cues],
                    "warnings": warnings,
                }
        except RequestLimitError as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except SessionError as exc:
            raise _stream_error(exc) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_public_input_error(exc)) from exc

    def _process_stream_chunk(
        *,
        session_id: str,
        text: str,
        timestamp_sec: float | None,
        chunk_kind: Literal["rolling", "final"],
        chunk_id: str | None,
        flush: bool,
        reset: bool,
        source_lang: str | None,
        wpm: int,
        max_buffer_sec: float,
        max_words: int,
        prefer_neural: bool,
        allow_non_commercial_req: bool | None,
        origin: str | None,
    ) -> dict[str, Any]:
        if chunk_id is not None and (flush or reset):
            raise ValueError("chunk_id cannot accompany flush or reset.")
        normalized_lang = normalize_language_tag(source_lang)
        with stream_sessions.lease(session_id, origin=origin) as buf, _job():
            active_lex = _resolve_lexicon(allow_non_commercial_req)
            buf.source_lang = normalized_lang if normalized_lang is not None else "auto"
            buf.wpm = wpm
            buf.max_buffer_sec = max_buffer_sec
            buf.max_words = max_words
            buf.prefer_neural = prefer_neural
            buf.lexicon = active_lex
            if reset:
                buf.reset()
                if not text.strip() and not flush:
                    return {
                        "session_id": session_id,
                        "stream_generation": buf.plan_cache.generation,
                        "flushed": False,
                        "emitted": [],
                        "pending_text": "",
                        "pending_word_count": 0,
                        "deduplicated_words": 0,
                        "buffer_age_sec": 0.0,
                    }

            update = buf.push(text, timestamp=timestamp_sec, chunk_kind=chunk_kind, chunk_id=chunk_id)
            if flush:
                flush_update = buf.flush(timestamp=timestamp_sec)
                merged = list(update.emitted) + list(flush_update.emitted)
                return {
                    "session_id": session_id,
                    "stream_generation": buf.plan_cache.generation,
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
        caps["stream_plan"] = {
            "available": True, "captured_only": True, "max_cached_clauses": MAX_CACHED_CLAUSES,
            "max_cached_bytes": MAX_CACHED_BYTES, "cache_ttl_sec": CACHE_TTL_SEC,
            "max_duration_sec": 30.0, "max_fps": 60,
        }
        return caps

    @api.post("/api/stream-session", status_code=201)
    def create_stream_session(request: Request, response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        try:
            token = stream_sessions.create(origin=request.headers.get("origin"))
        except SessionError as exc:
            raise _stream_error(exc) from exc
        return {"session_id": token, "idle_timeout_sec": stream_sessions.ttl_sec}

    def _handle_stream_payload(payload: StreamChunkRequest, origin: str | None) -> dict[str, Any]:
        return _process_stream_chunk(
            session_id=payload.session_id,
            text=payload.text,
            timestamp_sec=payload.timestamp_sec,
            chunk_kind=payload.chunk_kind,
            chunk_id=payload.chunk_id,
            flush=payload.flush,
            reset=payload.reset,
            source_lang=payload.source_lang,
            wpm=payload.wpm,
            max_buffer_sec=payload.max_buffer_sec,
            max_words=payload.max_words,
            prefer_neural=payload.prefer_neural,
            allow_non_commercial_req=payload.allow_non_commercial,
            origin=origin,
        )

    @api.post("/api/stream-chunk")
    def stream_chunk(payload: StreamChunkRequest, request: Request, response: Response) -> dict[str, Any]:
        response.headers["Cache-Control"] = "no-store"
        try:
            return _handle_stream_payload(payload, request.headers.get("origin"))
        except SessionError as exc:
            raise _stream_error(exc) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_public_input_error(exc, stream=True)) from exc

    @api.post("/api/stream-plan")
    def stream_plan(payload: StreamPlanRequest, request: Request, response: Response) -> dict[str, Any]:
        """Read one previously emitted clause and expand its captured pose preview."""
        response.headers["Cache-Control"] = "no-store"
        origin = request.headers.get("origin")
        try:
            # Take an immutable, authorized snapshot under the session lease;
            # expensive pose generation happens outside it.
            with stream_sessions.lease(payload.session_id, origin=origin) as buf:
                snapshot = buf.plan_cache.get(payload.stream_generation, payload.cue_index)
            with _job():
                result = render_cached_clause(
                    snapshot, _resolve_lexicon(snapshot.allow_non_commercial), fps=payload.fps
                )
            # Reject a reset, eviction, or expiry while rendering rather than
            # release an old-generation response. A concurrent mutation may
            # yield 409; clients can retry with the same requested generation.
            with stream_sessions.lease(payload.session_id, origin=origin) as buf:
                if buf.plan_cache.get(payload.stream_generation, payload.cue_index) is not snapshot:
                    raise StreamPlanLookupError("Requested cue changed; discard stale response.", 409, "stale_cue")
            return {"stream_generation": payload.stream_generation, **result}
        except (SessionError, StreamPlanLookupError) as exc:
            raise HTTPException(status_code=exc.status_code, detail={"code": exc.code, "message": str(exc)},
                                headers={"Cache-Control": "no-store"}) from exc
        except RequestLimitError as exc:
            raise HTTPException(status_code=413, detail=str(exc), headers={"Cache-Control": "no-store"}) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Cannot build the requested captured preview.",
                                headers={"Cache-Control": "no-store"}) from exc

    @api.websocket("/api/ws/stream")
    async def stream_websocket(websocket: WebSocket) -> None:
        await websocket.accept()
        origin = websocket.headers.get("origin")
        bound_token: str | None = None
        try:
            while True:
                try:
                    received = await asyncio.wait_for(websocket.receive(), timeout=WS_IDLE_TIMEOUT_SEC)
                except TimeoutError:
                    await websocket.close(code=1000, reason="Idle timeout; reconnect with your session token.")
                    return
                if received["type"] == "websocket.disconnect":
                    return
                raw_text = received.get("text")
                if not isinstance(raw_text, str):
                    await websocket.close(code=1003, reason="Only JSON text is supported.")
                    return
                if len(raw_text.encode("utf-8")) > MAX_WS_MESSAGE_BYTES:
                    await websocket.close(code=1009, reason="Message too large.")
                    return
                # Measure processing time only after the client message arrives.
                t0 = time.perf_counter()
                asr_available = bool(get_asr_capabilities()["asr_available"])
                try:
                    raw_msg = json.loads(raw_text)
                    if not isinstance(raw_msg, dict):
                        raise ValueError("WebSocket message must be a JSON object.")
                    supplied = raw_msg.get("session_id")
                    if supplied is not None and (not isinstance(supplied, str) or not supplied):
                        raise ValueError("session_id must be a non-empty server-issued token.")
                    if bound_token is not None and supplied is not None and supplied != bound_token:
                        raise SessionError("A WebSocket cannot switch sessions; reconnect separately.",
                                           status_code=403, code="session_switch")
                    # Validate before allocating an implicit new connection session.
                    candidate = supplied or bound_token
                    payload = StreamChunkRequest(**{**raw_msg, "session_id": candidate or "new"})
                    if candidate is None:
                        candidate = stream_sessions.create(origin=origin)
                        payload.session_id = candidate
                    result = await run_in_threadpool(_handle_stream_payload, payload, origin)
                    bound_token = candidate
                    result["processing_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
                    result["asr_available"] = asr_available
                    await websocket.send_json(result)
                except (SessionError, ValidationError, ValueError, TypeError) as exc:
                    if isinstance(exc, ValidationError):
                        message, code = "Invalid stream message fields or chunk too long.", "invalid_request"
                    elif isinstance(exc, SessionError):
                        message, code = str(exc), exc.code
                    else:
                        message, code = _public_input_error(exc, stream=True), "invalid_request"
                    await websocket.send_json({
                        "error": message,
                        "error_code": code,
                        "processing_ms": round((time.perf_counter() - t0) * 1000.0, 3),
                        "asr_available": asr_available,
                    })
        except WebSocketDisconnect:
            return

    @api.post("/api/plan")
    def create_plan(payload: PlanRequest) -> dict[str, Any]:
        try:
            with _job():
                active_lex = _resolve_lexicon(payload.allow_non_commercial)
                plan = build_plan(
                    payload.text,
                    source_lang=payload.source_lang,
                    fmt=payload.format,
                    fps=payload.fps,
                    wpm=payload.wpm,
                    lexicon=active_lex,
                    prefer_neural=payload.prefer_neural,
                    enforce_service_limits=True,
                )
                return plan.to_dict()
        except RequestLimitError as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except SessionError as exc:
            raise _stream_error(exc) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=_public_input_error(exc)) from exc

    @api.post("/api/subtitles")
    async def upload_subtitles(
        file: UploadFile = File(...),
        source_lang: str = Form("auto"),
        fps: int = Form(30, ge=1, le=120),
        wpm: int = Form(130, ge=30, le=320),
        prefer_neural: bool = Form(True),
        allow_non_commercial_form: bool = Form(allow_non_commercial, alias="allow_non_commercial"),
    ) -> dict[str, Any]:
        try:
            raw_bytes = await file.read(MAX_BODY_BYTES + 1)
            filename = file.filename or ""
        finally:
            await file.close()
        if len(raw_bytes) > MAX_BODY_BYTES:
            raise HTTPException(status_code=413, detail="Uploaded subtitle file too large.")
        try:
            text = raw_bytes.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise HTTPException(status_code=400, detail="Uploaded file must be UTF-8 encoded text.") from exc
        if len(text) > MAX_TEXT_CHARS:
            raise HTTPException(status_code=413, detail="Subtitle text too long; split the clip.")
        suffix = Path(filename).suffix.lower().lstrip(".")
        fmt = suffix if suffix in {"srt", "vtt"} else "auto"
        payload = PlanRequest(text=text, source_lang=source_lang, format=fmt, fps=fps, wpm=wpm,
                              prefer_neural=prefer_neural, allow_non_commercial=allow_non_commercial_form)
        return await run_in_threadpool(create_plan, payload)

    return api


app = create_app() if _FASTAPI_AVAILABLE else None

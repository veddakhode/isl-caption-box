"""Bounded local HTTP/WebSocket request guard and caption planning budgets."""
from __future__ import annotations

import asyncio
import json
import math
import os
from typing import Any, Sequence
from urllib.parse import urlsplit

MAX_BODY_BYTES = 256_000
MAX_TEXT_CHARS = 16_000
MAX_STREAM_CHARS = 2_000
MAX_WS_MESSAGE_BYTES = 16_384
MAX_PLAN_CUES = 600
MAX_PLAN_SECONDS = 300
MAX_PLAN_FRAMES = 9_001
BODY_TIMEOUT_SEC = 15
WS_IDLE_TIMEOUT_SEC = 120

_LOCAL_HOSTS = ("localhost", "127.0.0.1", "[::1]", "pipeline", "testserver")
_LOCAL_PORTS = ("3000", "4173", "5173", "8000", "8080")


class RequestLimitError(ValueError):
    pass


def check_cue_budget(cues: Sequence[Any], *, fps: int | None = None) -> None:
    if len(cues) > MAX_PLAN_CUES:
        raise RequestLimitError(f"Too many subtitle cues (max {MAX_PLAN_CUES}); split the clip.")
    duration = max((cue.end_sec for cue in cues), default=0)
    if not math.isfinite(duration) or duration > MAX_PLAN_SECONDS:
        raise RequestLimitError(f"Plan exceeds {MAX_PLAN_SECONDS} seconds; split the clip.")
    if fps is not None and math.ceil(duration * fps) + 1 > MAX_PLAN_FRAMES:
        raise RequestLimitError(f"Plan exceeds {MAX_PLAN_FRAMES} frames; use lower FPS or split the clip.")


def configured_origins(extra: Sequence[str] = ()) -> list[str]:
    """Exact browser origins only. Never use '*' or a suffix match."""
    allowed = {f"http://{host}:{port}" for host in _LOCAL_HOSTS[:3] for port in _LOCAL_PORTS}
    allowed.update(f"http://{host}" for host in _LOCAL_HOSTS[:3])
    for origin in [*extra, *os.environ.get("ISL_ALLOWED_ORIGINS", "").split(",")]:
        origin = origin.strip().rstrip("/")
        if not origin:
            continue
        parsed = urlsplit(origin)
        if parsed.scheme not in {"http", "https", "chrome-extension"} or not parsed.hostname or parsed.username or parsed.password or parsed.path or parsed.query or parsed.fragment:
            raise ValueError("ISL_ALLOWED_ORIGINS entries must be exact HTTP(S) or Chrome extension origins.")
        allowed.add(origin)
    return sorted(allowed)


def configured_hosts(origins: Sequence[str]) -> list[str]:
    hosts = set(_LOCAL_HOSTS)
    for origin in origins:
        parsed = urlsplit(origin)
        if parsed.scheme in {"http", "https"}:
            hostname = parsed.hostname
            if hostname:
                hosts.add(f"[{hostname}]" if ":" in hostname else hostname)
    for host in os.environ.get("ISL_ALLOWED_HOSTS", "").split(","):
        host = host.strip()
        if host:
            if "*" in host or "/" in host or "@" in host:
                raise ValueError("ISL_ALLOWED_HOSTS requires exact host names.")
            hosts.add(host.lower())
    return sorted(hosts)


class LocalRequestGuard:
    """Reject hostile browser origins, invalid hosts, large/slow bodies before app parsing."""
    def __init__(self, app: Any, *, origins: Sequence[str], hosts: Sequence[str]):
        self.app = app
        self.origins = frozenset(origins)
        self.hosts = frozenset(hosts)

    async def _reject(self, scope, send, status: int, message: str) -> None:
        if scope["type"] == "websocket":
            await send({"type": "websocket.close", "code": 1008, "reason": message})
        else:
            body = json.dumps({"detail": message}).encode("utf-8")
            await send({"type": "http.response.start", "status": status,
                        "headers": [(b"content-type", b"application/json"),
                                    (b"cache-control", b"no-store")]})
            await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope, receive, send):
        if scope["type"] not in {"http", "websocket"}:
            return await self.app(scope, receive, send)
        headers = scope.get("headers", [])
        host_values = [v.decode("latin1") for k, v in headers if k.lower() == b"host"]
        try:
            raw_host = host_values[0].lower() if len(host_values) == 1 else ""
            parsed = urlsplit("//" + raw_host)
            hostname = parsed.hostname or ""
            normalized = f"[{hostname}]" if ":" in hostname else hostname
            if normalized not in self.hosts or parsed.username or parsed.password or parsed.path or parsed.query or parsed.fragment:
                return await self._reject(scope, send, 400, "Host is not allowed for this local service.")
        except ValueError:
            return await self._reject(scope, send, 400, "Invalid request host.")
        origin_values = [v.decode("latin1") for k, v in headers if k.lower() == b"origin"]
        if len(origin_values) > 1 or (origin_values and origin_values[0] not in self.origins):
            return await self._reject(scope, send, 403, "Browser origin not allowed. Configure an exact trusted origin.")
        if scope["type"] == "websocket" or scope.get("method") not in {"POST", "PUT", "PATCH", "DELETE"}:
            return await self.app(scope, receive, send)
        lengths = [v for k, v in headers if k.lower() == b"content-length"]
        if lengths:
            try:
                if len(lengths) != 1:
                    raise ValueError
                n = int(lengths[0])
                if n < 0:
                    raise ValueError
            except (ValueError, OverflowError):
                return await self._reject(scope, send, 400, "Invalid Content-Length.")
            if n > MAX_BODY_BYTES:
                return await self._reject(scope, send, 413, "Request body too large; split the input.")
        chunks = bytearray()
        try:
            async with asyncio.timeout(BODY_TIMEOUT_SEC):
                while True:
                    message = await receive()
                    if message["type"] == "http.disconnect":
                        return
                    chunk = message.get("body", b"")
                    if len(chunks) + len(chunk) > MAX_BODY_BYTES:
                        return await self._reject(scope, send, 413, "Request body too large; split the input.")
                    chunks.extend(chunk)
                    if not message.get("more_body", False):
                        break
        except TimeoutError:
            return await self._reject(scope, send, 408, "Request body timed out.")
        replayed = False
        async def replay():
            nonlocal replayed
            if not replayed:
                replayed = True
                return {"type": "http.request", "body": bytes(chunks), "more_body": False}
            return await receive()
        async def private_send(message):
            if message["type"] == "http.response.start":
                headers = [(k, v) for k, v in message.get("headers", []) if k.lower() != b"cache-control"]
                message = {**message, "headers": [*headers, (b"cache-control", b"no-store")]}
            await send(message)
        await self.app(scope, replay, private_send)

"""Server-issued, expiring bearer capabilities for local caption stream sessions.

No caller-chosen name creates a session. Tokens are secrets: keep them out of
URLs/logs, and share them only with the intended reconnecting client. This is
local-prototype isolation, not account authentication for a public service.
"""
from __future__ import annotations

from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
import secrets
import threading
import time
from typing import Iterator

from .streaming import StreamingClauseBuffer


class SessionError(ValueError):
    def __init__(self, message: str, *, status_code: int, code: str):
        super().__init__(message)
        self.status_code = status_code
        self.code = code


@dataclass(slots=True)
class _Session:
    buffer: StreamingClauseBuffer
    origin: str | None
    last_used: float
    busy: bool = False


class IssuedStreamSessions:
    """Bounded idle-expiring session store; atomic leases serialize mutations."""
    def __init__(self, *, max_sessions: int = 256, ttl_sec: float = 900):
        if max_sessions < 1 or ttl_sec <= 0:
            raise ValueError("Invalid session capacity or expiry.")
        self.max_sessions = max_sessions
        self.ttl_sec = ttl_sec
        self._lock = threading.Lock()
        self._sessions: OrderedDict[str, _Session] = OrderedDict()

    def _purge(self, now: float) -> None:
        for key, state in list(self._sessions.items()):
            if not state.busy and now - state.last_used >= self.ttl_sec:
                del self._sessions[key]

    def create(self, *, origin: str | None = None) -> str:
        with self._lock:
            now = time.monotonic()
            self._purge(now)
            if len(self._sessions) >= self.max_sessions:
                victim = next((k for k, v in self._sessions.items() if not v.busy), None)
                if victim is None:
                    raise SessionError("Streaming capacity reached; retry later.", status_code=429, code="capacity")
                del self._sessions[victim]
            token = secrets.token_urlsafe(32)
            while token in self._sessions:
                token = secrets.token_urlsafe(32)
            self._sessions[token] = _Session(StreamingClauseBuffer(session_id=token), origin, now)
            return token

    @contextmanager
    def lease(self, token: str, *, origin: str | None = None) -> Iterator[StreamingClauseBuffer]:
        with self._lock:
            now = time.monotonic()
            self._purge(now)
            state = self._sessions.get(token)
            if state is None:
                raise SessionError("Unknown or expired stream session. Create a new session.", status_code=404, code="session_expired")
            if state.origin is not None and state.origin != origin:
                raise SessionError("Stream session belongs to a different browser origin.", status_code=403, code="session_origin")
            if state.busy:
                raise SessionError("Stream session is processing another chunk; retry in order.", status_code=409, code="session_busy")
            state.busy = True
            self._sessions.move_to_end(token)
        try:
            yield state.buffer
        finally:
            with self._lock:
                state.busy = False
                state.last_used = time.monotonic()

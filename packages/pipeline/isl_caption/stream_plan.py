"""Bounded authoritative emitted-clause snapshots for live avatar preview.

Only server-emitted clauses can be expanded into frames. This cache retains
metadata, not frames, and never represents a capture as linguistically validated.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import json
import time
from typing import TYPE_CHECKING, Any

from .lexicon import Lexicon, _sample_keyframes
from .pose_io import _build_frames
from .schema import CaptionPlan, Cue
from .service_limits import RequestLimitError, check_cue_budget

if TYPE_CHECKING:
    from .streaming import StreamClause

MAX_CACHED_CLAUSES = 32
MAX_CACHED_BYTES = 128_000
CACHE_TTL_SEC = 180.0


class StreamPlanLookupError(ValueError):
    def __init__(self, message: str, status_code: int, code: str):
        super().__init__(message)
        self.status_code = status_code
        self.code = code


class _CaptureUnavailable(ValueError):
    pass


@dataclass(frozen=True, slots=True)
class CachedClause:
    payload: bytes
    allow_non_commercial: bool
    capture_ids: tuple[tuple[str, int], ...]
    expires_at: float

    @property
    def size(self) -> int:
        return len(self.payload) + sum(len(gloss.encode("utf-8")) + 8 for gloss, _ in self.capture_ids)


class StreamPlanCache:
    """Session-owned, capped FIFO metadata cache with reset generation fence."""

    def __init__(self, *, max_entries: int = MAX_CACHED_CLAUSES,
                 max_bytes: int = MAX_CACHED_BYTES, ttl_sec: float = CACHE_TTL_SEC):
        if max_entries < 1 or max_bytes < 1 or ttl_sec <= 0:
            raise ValueError("Invalid stream plan cache limits.")
        self.max_entries, self.max_bytes, self.ttl_sec = max_entries, max_bytes, ttl_sec
        self.generation = 0
        self.latest_index = 0
        self.retained_bytes = 0
        self._entries: OrderedDict[int, CachedClause] = OrderedDict()

    def _discard(self, index: int) -> None:
        self.retained_bytes -= self._entries.pop(index).size

    def _purge(self, now: float) -> None:
        for index, entry in list(self._entries.items()):
            if entry.expires_at <= now:
                self._discard(index)

    def remember(self, clause: StreamClause, lexicon: Any) -> None:
        now = time.monotonic()
        self._purge(now)
        if clause.cue_index <= self.latest_index:
            return
        self.latest_index = clause.cue_index
        capture_ids: dict[str, int] = {}
        if isinstance(lexicon, Lexicon):
            for token in clause.gloss_tokens:
                if token.pose_source == "lexicon":
                    entry = lexicon.get_entry(token.gloss)
                    if entry is not None and entry.pose_source == "lexicon":
                        capture_ids[token.gloss] = id(entry)
        snapshot = CachedClause(
            payload=json.dumps(clause.to_dict(), ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
            allow_non_commercial=bool(getattr(lexicon, "allow_non_commercial", False)),
            capture_ids=tuple(capture_ids.items()),
            expires_at=now + self.ttl_sec,
        )
        if snapshot.size > self.max_bytes:
            return
        self._entries[clause.cue_index] = snapshot
        self.retained_bytes += snapshot.size
        while len(self._entries) > self.max_entries or self.retained_bytes > self.max_bytes:
            self._discard(next(iter(self._entries)))

    def get(self, generation: int, cue_index: int) -> CachedClause:
        self._purge(time.monotonic())
        if generation != self.generation:
            raise StreamPlanLookupError("Stream generation changed; discard stale cue requests.", 409, "stale_generation")
        if cue_index > self.latest_index:
            raise StreamPlanLookupError("Cue has not been emitted in this stream generation.", 404, "cue_not_emitted")
        snapshot = self._entries.get(cue_index)
        if snapshot is None:
            raise StreamPlanLookupError("Emitted cue is no longer retained; use text fallback.", 410, "cue_not_retained")
        return snapshot

    def reset(self) -> None:
        self.generation += 1
        self.latest_index = 0
        self.retained_bytes = 0
        self._entries.clear()


class _PinnedCaptureSampler:
    """Verify the same currently permitted capture for every frame sample."""
    def __init__(self, snapshot: CachedClause, lexicon: Lexicon):
        self.expected = dict(snapshot.capture_ids)
        self.lexicon = lexicon

    def _entry(self, gloss: str):
        entry = self.lexicon.get_entry(gloss)
        if entry is None or entry.pose_source != "lexicon" or id(entry) != self.expected.get(gloss):
            raise _CaptureUnavailable
        return entry

    def sample_pose(self, gloss: str, progress: float):
        # Sample the authorized entry just checked, not a newly selected
        # procedural fallback or different capture on a second lookup.
        return _sample_keyframes(self._entry(gloss).keyframes, progress)

    def validate(self) -> None:
        for gloss in self.expected:
            self._entry(gloss)


def render_cached_clause(snapshot: CachedClause, lexicon: Lexicon, *, fps: int) -> dict[str, Any]:
    """Expand one exact authoritative clause, or explicitly return text-only.

    A mixed or unavailable clip does not animate procedural guesses. Captures
    are still only previews, pending native-signer validation.
    """
    payload = json.loads(snapshot.payload)
    start = payload["start_sec"]
    duration = round(payload["end_sec"] - start, 4)
    tokens = [
        {**token, "start_sec": round(token["start_sec"] - start, 4),
         "end_sec": round(token["end_sec"] - start, 4)}
        for token in payload["gloss_tokens"]
    ]
    cue = Cue.from_dict({
        "id": payload["cue_id"], "index": payload["cue_index"], "start_sec": 0.0,
        "end_sec": duration, "source_text": payload["source_text"], "english_text": payload["english_text"],
        "gloss_tokens": tokens, "nmm_markers": payload["nmm_markers"],
    })
    check_cue_budget([cue], fps=fps)
    # Live previews have tighter limits than full offline plans.
    if duration > 30.0:
        raise RequestLimitError("Live clause exceeds 30 seconds; use captions only.")
    result: dict[str, Any] = {
        "cue_index": payload["cue_index"], "cue_id": payload["cue_id"],
        "source_text": payload["source_text"], "english_text": payload["english_text"],
        "render_status": "text_only", "plan": None, "warnings": list(payload["warnings"]),
    }
    sampler = _PinnedCaptureSampler(snapshot, lexicon)
    if (not cue.gloss_tokens or any(token.pose_source != "lexicon" or
                                    token.pose_origin is not None or token.gloss not in sampler.expected
                                    for token in cue.gloss_tokens)):
        result["warnings"].append("Full clause lacks permitted captured poses; showing captions only.")
        return result
    if lexicon.allow_non_commercial != snapshot.allow_non_commercial:
        result["warnings"].append("Capture permission context changed; showing captions only.")
        return result
    try:
        sampler.validate()
        frames = _build_frames([cue], duration_sec=duration, fps=fps, lexicon=sampler)
        sampler.validate()
    except _CaptureUnavailable:
        result["warnings"].append("Originally selected capture is no longer available or permitted; showing captions only.")
        return result
    warnings = list(dict.fromkeys([*payload["warnings"],
        "Captured-pose preview only. ISL comprehension is not native-signer validated."]))
    if snapshot.allow_non_commercial:
        warnings.append("Research-mode capture policy; no commercial clearance inferred.")
    plan = CaptionPlan(
        source_language=payload["source_language"], source_language_label=payload["source_language_label"],
        translation_backend=payload["translation_backend"], fps=fps, duration_sec=duration,
        cues=[cue], frames=frames, warnings=warnings,
    )
    result.update(render_status="captured_preview", plan=plan.to_dict(), warnings=warnings)
    return result

"""SOV-aware clause-buffered streaming processor for live ASR and rolling captions.

Designed for incremental caption streams (YouTube auto-captions, Web Speech API,
streaming Whisper) where partial chunks arrive rapidly and may repeat trailing
words. Emits lightweight timed ISL gloss + NMM deltas without constructing full
30 fps pose frame arrays.

Pure Python standard library implementation with zero external dependencies.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import re
import math
import hashlib
import threading
import time
from typing import Any, Literal

from .gloss import LexiconLookup, gloss_for_translation, pose_preview_warnings
from .schema import GlossToken, NMMTag, _r
from .stream_plan import StreamPlanCache
from .subtitles import _ABBREVIATIONS, _WORD_TOKEN_RE
from .translate import translate_texts

ChunkKind = Literal["rolling", "final"]

FlushReason = Literal["sentence_boundary", "max_words", "max_buffer_sec", "manual_flush"]

_SENTENCE_END_CHARS: frozenset[str] = frozenset({".", "!", "?", "।", "॥", "؟", "۔", "！", "？"})
_STRIP_PUNCT_FOR_CMP_RE = re.compile(r"^[.,!?;:()\[\]{}\"'“”‘’।॥؟۔،；！？؛]+|[.,!?;:()\[\]{}\"'“”‘’।॥؟۔،；！？؛]+$")
_WS_RE = re.compile(r"\s+")


def _norm_token(word: str) -> str:
    return _STRIP_PUNCT_FOR_CMP_RE.sub("", word).strip().lower()


def _count_words(text: str) -> int:
    tokens = _WORD_TOKEN_RE.findall(text)
    if tokens:
        return len(tokens)
    return len([part for part in text.split() if part.strip()])


def _split_complete_sentences(text: str) -> tuple[list[str], str]:
    """Split complete sentence clauses from trailing incomplete buffer text."""
    cleaned = _WS_RE.sub(" ", text).strip()
    if not cleaned:
        return [], ""

    complete: list[str] = []
    buf: list[str] = []
    n = len(cleaned)
    i = 0
    while i < n:
        ch = cleaned[i]
        buf.append(ch)
        if ch in _SENTENCE_END_CHARS:
            while i + 1 < n and cleaned[i + 1] in _SENTENCE_END_CHARS:
                i += 1
                buf.append(cleaned[i])
            next_ch = cleaned[i + 1] if i + 1 < n else ""
            is_decimal = ch == "." and next_ch.isdigit()
            is_abbrev = False
            if ch == ".":
                prev_match = re.search(r"([A-Za-z.]+)\.$", "".join(buf))
                if prev_match:
                    tok = prev_match.group(1).lower().rstrip(".")
                    if tok in _ABBREVIATIONS or (len(tok) == 1 and tok.isalpha()):
                        is_abbrev = True
            if not is_decimal and not is_abbrev and (next_ch == "" or next_ch.isspace()):
                sentence = _WS_RE.sub(" ", "".join(buf)).strip()
                if sentence:
                    complete.append(sentence)
                buf = []
        i += 1

    remainder = _WS_RE.sub(" ", "".join(buf)).strip()
    return complete, remainder


def _is_sublist(needle: list[str], haystack: list[str]) -> bool:
    if not needle or len(needle) > len(haystack):
        return False
    limit = len(haystack) - len(needle) + 1
    for start in range(limit):
        if haystack[start : start + len(needle)] == needle:
            return True
    return False


@dataclass(slots=True)
class StreamClause:
    """Single flushed clause with timed ISL gloss tokens and cue-level NMM markers."""

    cue_index: int
    cue_id: str
    start_sec: float
    end_sec: float
    source_text: str
    english_text: str
    source_language: str
    source_language_label: str
    translation_backend: str
    gloss_tokens: list[GlossToken] = field(default_factory=list)
    nmm_markers: list[NMMTag] = field(default_factory=lambda: ["neutral"])
    flush_reason: FlushReason = "sentence_boundary"
    warnings: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "cue_index": self.cue_index,
            "cue_id": self.cue_id,
            "start_sec": _r(self.start_sec, 4),
            "end_sec": _r(self.end_sec, 4),
            "source_text": self.source_text,
            "english_text": self.english_text,
            "source_language": self.source_language,
            "source_language_label": self.source_language_label,
            "translation_backend": self.translation_backend,
            "gloss_tokens": [tok.to_dict() for tok in self.gloss_tokens],
            "nmm_markers": list(self.nmm_markers),
            "flush_reason": self.flush_reason,
            "warnings": list(self.warnings),
        }


@dataclass(slots=True)
class StreamUpdate:
    """Incremental response emitted on each streaming chunk or manual flush."""

    session_id: str
    emitted: list[StreamClause]
    pending_text: str
    pending_word_count: int
    deduplicated_words: int
    buffer_age_sec: float
    stream_generation: int = 0

    @property
    def flushed(self) -> bool:
        return bool(self.emitted)

    def to_dict(self) -> dict[str, Any]:
        return {
            "session_id": self.session_id,
            "stream_generation": self.stream_generation,
            "flushed": self.flushed,
            "emitted": [clause.to_dict() for clause in self.emitted],
            "pending_text": self.pending_text,
            "pending_word_count": self.pending_word_count,
            "deduplicated_words": self.deduplicated_words,
            "buffer_age_sec": _r(self.buffer_age_sec, 4),
        }


class StreamingClauseBuffer:
    """Clause-buffered SOV streaming processor for a single live caption session.

    Handles:
    - Rolling caption deduplication via suffix-prefix word overlap (plus exact
      containment suppression for multi-word rewinds).
    - Immediate flush on sentence boundaries (`.`, `!`, `?`, `।`, `॥`, `؟`, `۔`).
    - Bounded latency flush on ``max_words`` or ``max_buffer_sec`` window expiry.
    - Lightweight LID/MT + ISL SOV gloss + NMM timing without 30 fps frame arrays.
    """

    def __init__(
        self,
        *,
        session_id: str = "default",
        source_lang: str | None = "auto",
        wpm: int = 130,
        max_buffer_sec: float = 4.0,
        max_words: int = 16,
        min_cue_sec: float = 0.8,
        max_overlap_words: int = 24,
        prefer_neural: bool = True,
        lexicon: LexiconLookup | None = None,
    ) -> None:
        if wpm <= 0:
            raise ValueError(f"wpm must be positive, got {wpm}")
        if max_buffer_sec <= 0:
            raise ValueError(f"max_buffer_sec must be positive, got {max_buffer_sec}")
        if max_words < 2:
            raise ValueError(f"max_words must be >= 2, got {max_words}")
        if max_overlap_words < 1:
            raise ValueError("max_overlap_words must be positive")

        self.session_id = session_id
        self.source_lang = source_lang
        self.wpm = wpm
        self.max_buffer_sec = max_buffer_sec
        self.max_words = max_words
        self.min_cue_sec = min_cue_sec
        self.max_overlap_words = max_overlap_words
        self.prefer_neural = prefer_neural
        self.lexicon = lexicon

        self._origin_mono = time.monotonic()
        self._last_clock_mono = self._origin_mono
        self._pending_text: str = ""
        self._buffer_start_ts: float | None = None
        self._last_ts: float = 0.0
        self._next_cue_index: int = 1
        self._next_start_sec: float = 0.0
        self._recent_norm_words: list[str] = []
        self._final_ids: OrderedDict[str, str] = OrderedDict()
        self.plan_cache = StreamPlanCache()

    def _resolve_timestamp(self, timestamp: float | None) -> float:
        now = time.monotonic()
        if timestamp is not None:
            ts = float(timestamp)
            if not math.isfinite(ts) or ts < 0:
                raise ValueError("timestamp must be finite and non-negative")
            self._last_ts = max(self._last_ts, ts)
        else:
            # Continue from the last supplied stream timestamp, not from a
            # separate session clock that might never catch up to it.
            self._last_ts += max(0.0, now - self._last_clock_mono)
        self._last_clock_mono = now
        return self._last_ts

    def _remember_words(self, words: list[str]) -> None:
        self._recent_norm_words.extend(words)
        self._recent_norm_words = self._recent_norm_words[-self.max_overlap_words :]

    def _revise_pending_overlap(self, pairs: list[tuple[str, str]], overlap: int) -> None:
        """Apply revised surface punctuation only to un-emitted suffix words."""
        words = self._pending_text.split()
        pending = [(i, _norm_token(word)) for i, word in enumerate(words) if _norm_token(word)]
        count = min(len(pending), overlap)
        if not count:
            return
        suffix = pending[-count:]
        incoming = pairs[overlap - count : overlap]
        if [n for _, n in suffix] != [n for _, n in incoming]:
            return
        for (idx, norm), (raw, _) in zip(suffix, incoming):
            # Keep existing punctuation if an overlapping chunk omits it.
            if raw.lower() != norm:
                words[idx] = raw
        self._pending_text = " ".join(words)

    def _deduplicate_incoming(self, text: str) -> tuple[str, int]:
        raw_words = [w for w in _WS_RE.split(text.strip()) if w]
        if not raw_words:
            return "", 0

        incoming_norm = [_norm_token(w) for w in raw_words]
        valid_pairs = [(w, n) for w, n in zip(raw_words, incoming_norm) if n]
        if not valid_pairs:
            # A rolling caption may deliver its sentence punctuation separately.
            if self._pending_text and all(ch in _SENTENCE_END_CHARS or ch.isspace() for ch in text):
                if self._pending_text[-1] not in _SENTENCE_END_CHARS:
                    self._pending_text += "".join(text.split())
            return "", 0

        in_norm = [n for _, n in valid_pairs]
        max_k = min(len(self._recent_norm_words), len(in_norm), self.max_overlap_words)
        overlap = 0
        for k in range(max_k, 0, -1):
            if self._recent_norm_words[-k:] == in_norm[:k]:
                overlap = k
                break

        if overlap == 0 and len(in_norm) >= 2 and _is_sublist(in_norm, self._recent_norm_words):
            return "", len(in_norm)

        # Map retained normalized tokens back to original surface words (preserving punctuation).
        if overlap > 0:
            self._revise_pending_overlap(valid_pairs, overlap)
            # Find index in raw_words corresponding to the overlap-th non-empty normalized token.
            seen_norm = 0
            cut_idx = 0
            for idx, n in enumerate(incoming_norm):
                if n:
                    seen_norm += 1
                    if seen_norm == overlap:
                        cut_idx = idx + 1
                        break
            kept_words = raw_words[cut_idx:]
            kept_norm = [n for n in incoming_norm[cut_idx:] if n]
        else:
            kept_words = raw_words
            kept_norm = in_norm

        if kept_norm:
            self._remember_words(kept_norm)

        return " ".join(kept_words).strip(), overlap

    def _emit_clause(self, text: str, reason: FlushReason, start_hint: float) -> StreamClause:
        words = max(1, _count_words(text))
        duration = max(self.min_cue_sec, (words / float(self.wpm)) * 60.0)
        start_sec = round(max(self._next_start_sec, start_hint), 4)
        end_sec = round(start_sec + duration, 4)

        tr = translate_texts(
            [text],
            source_lang=self.source_lang,
            prefer_neural=self.prefer_neural,
        )
        eng_text = tr.translations[0] if tr.translations else text
        available = bool(tr.translations) and tr.can_gloss(0)
        gloss_res = gloss_for_translation(
            eng_text,
            available=available,
            start_sec=start_sec,
            end_sec=end_sec,
            lexicon=self.lexicon,
        )

        cue_index = self._next_cue_index
        self._next_cue_index += 1
        self._next_start_sec = end_sec

        return StreamClause(
            cue_index=cue_index,
            cue_id=f"stream-{cue_index:04d}",
            start_sec=start_sec,
            end_sec=end_sec,
            source_text=text,
            english_text=eng_text if available else "",
            source_language=tr.source_language,
            source_language_label=tr.source_language_label,
            translation_backend=tr.translation_backend,
            gloss_tokens=gloss_res.tokens,
            nmm_markers=gloss_res.nmm_markers,
            flush_reason=reason,
            warnings=list(dict.fromkeys([*tr.warnings, *getattr(self.lexicon, "warnings", []),
                                         *pose_preview_warnings(gloss_res.tokens)])),
        )

    def push(
        self, text: str, *, timestamp: float | None = None,
        chunk_kind: ChunkKind = "rolling", chunk_id: str | None = None,
    ) -> StreamUpdate:
        """Ingest rolling captions, explicit new finalized text, or an empty clock tick.

        Final chunks are independent additions, not revisions. A caller-supplied
        final chunk ID prevents mutations on retries within the bounded history.
        An empty rolling request advances the buffer window without adding text.
        """
        if chunk_kind not in ("rolling", "final"):
            raise ValueError("Invalid chunk_kind.")
        if timestamp is not None and (not math.isfinite(float(timestamp)) or float(timestamp) < 0):
            raise ValueError("timestamp must be finite and non-negative")
        if chunk_id is not None:
            if chunk_kind != "final" or not text.strip() or not isinstance(chunk_id, str) or not chunk_id.strip() or len(chunk_id) > 128:
                raise ValueError("chunk_id requires nonempty final text and must be 1–128 characters.")
            digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
            if chunk_id in self._final_ids:
                if digest != self._final_ids[chunk_id]:
                    raise ValueError("chunk_id was already used for different final text.")
                return StreamUpdate(
                    self.session_id, [], self._pending_text, _count_words(self._pending_text),
                    _count_words(text), max(0.0, self._last_ts - self._buffer_start_ts)
                    if self._buffer_start_ts is not None else 0.0,
                    self.plan_cache.generation,
                )
        # Bound a session's retained caption text even when a caller supplies
        # many tiny timestamped chunks without sentence boundaries.
        if len(self._pending_text) + len(text) > 8_000:
            raise ValueError("Pending stream text too large; flush or reset before sending more.")
        ts = self._resolve_timestamp(timestamp)
        if chunk_kind == "final":
            delta, dedup_count = _WS_RE.sub(" ", text).strip(), 0
            self._remember_words([n for word in delta.split() if (n := _norm_token(word))])
        else:
            delta, dedup_count = self._deduplicate_incoming(text)

        if delta:
            if self._buffer_start_ts is None:
                self._buffer_start_ts = ts
            self._pending_text = _WS_RE.sub(" ", f"{self._pending_text} {delta}").strip()

        emitted: list[StreamClause] = []
        if self._pending_text:
            complete, remainder = _split_complete_sentences(self._pending_text)
            if complete:
                clause_start = self._buffer_start_ts if self._buffer_start_ts is not None else ts
                for sentence in complete:
                    clause = self._emit_clause(sentence, "sentence_boundary", clause_start)
                    emitted.append(clause)
                    clause_start = clause.end_sec
                self._pending_text = remainder
                self._buffer_start_ts = ts if remainder else None

        if self._pending_text:
            buf_start = self._buffer_start_ts if self._buffer_start_ts is not None else ts
            age = max(0.0, ts - buf_start)
            pending_words = _count_words(self._pending_text)
            if pending_words >= self.max_words:
                emitted.append(self._emit_clause(self._pending_text, "max_words", buf_start))
                self._pending_text = ""
                self._buffer_start_ts = None
            elif age >= self.max_buffer_sec:
                emitted.append(self._emit_clause(self._pending_text, "max_buffer_sec", buf_start))
                self._pending_text = ""
                self._buffer_start_ts = None

        final_age = (
            max(0.0, ts - self._buffer_start_ts)
            if self._pending_text and self._buffer_start_ts is not None
            else 0.0
        )
        if chunk_id is not None:
            self._final_ids[chunk_id] = digest
            while len(self._final_ids) > 256:
                self._final_ids.popitem(last=False)
        for clause in emitted:
            self.plan_cache.remember(clause, self.lexicon)
        return StreamUpdate(
            session_id=self.session_id,
            stream_generation=self.plan_cache.generation,
            emitted=emitted,
            pending_text=self._pending_text,
            pending_word_count=_count_words(self._pending_text) if self._pending_text else 0,
            deduplicated_words=dedup_count,
            buffer_age_sec=final_age,
        )

    def flush(self, *, timestamp: float | None = None) -> StreamUpdate:
        """Force-flush any remaining buffered text (e.g. end-of-stream or pause)."""
        ts = self._resolve_timestamp(timestamp)
        emitted: list[StreamClause] = []
        if self._pending_text:
            buf_start = self._buffer_start_ts if self._buffer_start_ts is not None else ts
            emitted.append(self._emit_clause(self._pending_text, "manual_flush", buf_start))
            self._pending_text = ""
            self._buffer_start_ts = None
        for clause in emitted:
            self.plan_cache.remember(clause, self.lexicon)
        return StreamUpdate(
            session_id=self.session_id,
            stream_generation=self.plan_cache.generation,
            emitted=emitted,
            pending_text="",
            pending_word_count=0,
            deduplicated_words=0,
            buffer_age_sec=0.0,
        )

    def reset(self) -> None:
        """Clear buffered text, overlap history, and stream timing state."""
        self._origin_mono = time.monotonic()
        self._last_clock_mono = self._origin_mono
        self._pending_text = ""
        self._buffer_start_ts = None
        self._last_ts = 0.0
        self._next_cue_index = 1
        self._next_start_sec = 0.0
        self._recent_norm_words.clear()
        self._final_ids.clear()
        self.plan_cache.reset()


class StreamingSessionManager:
    """Thread-safe bounded LRU store isolating StreamingClauseBuffer per session_id."""

    def __init__(self, *, max_sessions: int = 256) -> None:
        if max_sessions < 1:
            raise ValueError("max_sessions must be >= 1")
        self.max_sessions = max_sessions
        self._lock = threading.Lock()
        self._sessions: OrderedDict[str, StreamingClauseBuffer] = OrderedDict()

    def get_or_create(
        self,
        session_id: str,
        *,
        source_lang: str | None = "auto",
        wpm: int = 130,
        max_buffer_sec: float = 4.0,
        max_words: int = 16,
        prefer_neural: bool = True,
        lexicon: LexiconLookup | None = None,
    ) -> StreamingClauseBuffer:
        with self._lock:
            buf = self._sessions.get(session_id)
            if buf is not None:
                self._sessions.move_to_end(session_id)
                buf.source_lang = source_lang
                buf.wpm = wpm
                buf.max_buffer_sec = max_buffer_sec
                buf.max_words = max_words
                buf.prefer_neural = prefer_neural
                buf.lexicon = lexicon
                return buf

            buf = StreamingClauseBuffer(
                session_id=session_id,
                source_lang=source_lang,
                wpm=wpm,
                max_buffer_sec=max_buffer_sec,
                max_words=max_words,
                prefer_neural=prefer_neural,
                lexicon=lexicon,
            )
            self._sessions[session_id] = buf
            while len(self._sessions) > self.max_sessions:
                self._sessions.popitem(last=False)
            return buf

    def reset(self, session_id: str) -> None:
        with self._lock:
            buf = self._sessions.get(session_id)
            if buf is not None:
                buf.reset()

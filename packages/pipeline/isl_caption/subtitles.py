"""Subtitle parsing (.srt, .vtt) and multilingual plain-text cue segmentation."""

from __future__ import annotations

from dataclasses import dataclass
import html
import re
from typing import Literal

SubtitleFormat = Literal["vtt", "srt", "text"]

_SRT_ARROW_RE = re.compile(
    r"^\s*(?P<start>\d{1,2}:\d{2}:\d{2}[,.]\d{1,3})\s*-->\s*"
    r"(?P<end>\d{1,2}:\d{2}:\d{2}[,.]\d{1,3})(?:\s+.*)?$"
)
_VTT_ARROW_RE = re.compile(
    r"^\s*(?P<start>(?:\d{1,2}:)?\d{2}:\d{2}[.,]\d{1,3})\s*-->\s*"
    r"(?P<end>(?:\d{1,2}:)?\d{2}:\d{2}[.,]\d{1,3})(?:\s+.*)?$"
)
_TIMESTAMP_RE = re.compile(
    r"^(?:(?P<h>\d{1,2}):)?(?P<m>\d{2}):(?P<s>\d{2})(?:[,.](?P<frac>\d{1,3}))?$"
)
_HTML_TAG_RE = re.compile(r"</?[^>]+>")
_ASS_TAG_RE = re.compile(r"\{\\[^}]*\}")
_WHITESPACE_RE = re.compile(r"\s+")
# Treat horizontal-whitespace-only lines as cue separators, too.
# Split only between lines; indentation on an actual caption line is not a separator.
_CUE_BLOCK_SEPARATOR_RE = re.compile(r"\n(?:[ \t]*\n)+")
_WORD_TOKEN_RE = re.compile(r"[\w\u0900-\u0DFF\u1C50-\u1C7F\uABC0-\uABFF\u0600-\u06FF]+", re.UNICODE)

_ABBREVIATIONS: frozenset[str] = frozenset(
    {
        "mr",
        "mrs",
        "ms",
        "dr",
        "prof",
        "sr",
        "jr",
        "st",
        "vs",
        "etc",
        "no",
        "e.g",
        "i.e",
        "u.s",
        "u.k",
    }
)


@dataclass(slots=True)
class RawCue:
    """Raw timed subtitle cue prior to translation and glossing."""

    index: int
    start_sec: float
    end_sec: float
    text: str


def _normalize_text_input(text: str) -> str:
    return text.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")


def _clean_cue_text(lines: list[str]) -> str:
    joined = " ".join(line.strip() for line in lines if line.strip())
    joined = _ASS_TAG_RE.sub("", joined)
    joined = _HTML_TAG_RE.sub("", joined)
    joined = html.unescape(joined)
    return _WHITESPACE_RE.sub(" ", joined).strip()


def parse_timestamp(ts: str) -> float:
    """Parse an SRT or WebVTT timestamp into seconds."""
    match = _TIMESTAMP_RE.match(ts.strip())
    if not match:
        raise ValueError(f"Invalid subtitle timestamp: {ts!r}")
    hours = int(match.group("h") or 0)
    minutes = int(match.group("m"))
    seconds = int(match.group("s"))
    frac = match.group("frac") or "0"
    if minutes >= 60 or seconds >= 60:
        raise ValueError(f"Out-of-range subtitle timestamp: {ts!r}")
    millis = float(f"0.{frac}")
    return round(hours * 3600 + minutes * 60 + seconds + millis, 4)


def detect_format(text: str) -> SubtitleFormat:
    """Detect whether input text is WebVTT, SRT, or plain script text."""
    normalized = _normalize_text_input(text)
    stripped = normalized.lstrip()
    if not stripped:
        return "text"
    first_line = stripped.split("\n", 1)[0]
    if re.match(r"^WEBVTT(?:$|[ \t])", first_line):
        return "vtt"
    for line in normalized.splitlines()[:25]:
        if _SRT_ARROW_RE.match(line):
            return "srt"
    return "text"


def parse_srt(text: str) -> list[RawCue]:
    """Parse SubRip (.srt) cues."""
    normalized = _normalize_text_input(text)
    blocks = _CUE_BLOCK_SEPARATOR_RE.split(normalized.strip())
    cues: list[RawCue] = []

    for block in blocks:
        lines = [ln for ln in block.split("\n") if ln.strip() != ""]
        if not lines:
            continue
        arrow_idx: int | None = None
        arrow_match: re.Match[str] | None = None
        for idx, line in enumerate(lines[:3]):
            m = _SRT_ARROW_RE.match(line)
            if m:
                arrow_idx = idx
                arrow_match = m
                break
        if arrow_match is None or arrow_idx is None:
            continue
        start_sec = parse_timestamp(arrow_match.group("start"))
        end_sec = parse_timestamp(arrow_match.group("end"))
        if end_sec < start_sec:
            raise ValueError(
                f"SRT cue end timestamp ({end_sec}) precedes start timestamp ({start_sec})"
            )
        cue_text = _clean_cue_text(lines[arrow_idx + 1 :])
        if not cue_text:
            continue
        if end_sec == start_sec:
            end_sec = round(start_sec + 0.2, 4)
        cues.append(
            RawCue(
                index=len(cues) + 1,
                start_sec=start_sec,
                end_sec=end_sec,
                text=cue_text,
            )
        )
    return cues


def parse_vtt(text: str) -> list[RawCue]:
    """Parse WebVTT (.vtt) cues, skipping headers, NOTE, STYLE, and REGION blocks."""
    normalized = _normalize_text_input(text)
    blocks = _CUE_BLOCK_SEPARATOR_RE.split(normalized.strip())
    cues: list[RawCue] = []

    for block_pos, block in enumerate(blocks):
        lines = [ln for ln in block.split("\n") if ln.strip() != ""]
        if not lines:
            continue
        first = lines[0].strip()
        if block_pos == 0 and re.match(r"^WEBVTT(?:$|[ \t])", first):
            # In case a malformed file omits the blank line after the header, check remaining lines.
            if not any(_VTT_ARROW_RE.match(ln) for ln in lines[1:]):
                continue
        if first == "NOTE" or first.startswith("NOTE ") or first.startswith("NOTE\t"):
            continue
        if first in {"STYLE", "REGION"}:
            continue

        arrow_idx: int | None = None
        arrow_match: re.Match[str] | None = None
        for idx, line in enumerate(lines[:3]):
            m = _VTT_ARROW_RE.match(line)
            if m:
                arrow_idx = idx
                arrow_match = m
                break
        if arrow_match is None or arrow_idx is None:
            continue

        start_sec = parse_timestamp(arrow_match.group("start"))
        end_sec = parse_timestamp(arrow_match.group("end"))
        if end_sec < start_sec:
            raise ValueError(
                f"WebVTT cue end timestamp ({end_sec}) precedes start timestamp ({start_sec})"
            )
        cue_text = _clean_cue_text(lines[arrow_idx + 1 :])
        if not cue_text:
            continue
        if end_sec == start_sec:
            end_sec = round(start_sec + 0.2, 4)
        cues.append(
            RawCue(
                index=len(cues) + 1,
                start_sec=start_sec,
                end_sec=end_sec,
                text=cue_text,
            )
        )
    return cues


def _split_sentences(text: str) -> list[str]:
    """Split script across English, Devanagari danda (।/॥), and Indic/Urdu punctuation."""
    normalized = _normalize_text_input(text)
    paragraphs = [p.strip() for p in re.split(r"\n+", normalized) if p.strip()]
    sentences: list[str] = []

    punct_set = {".", "!", "?", "।", "॥", "؟", "۔", "！", "？"}

    for paragraph in paragraphs:
        buf: list[str] = []
        n = len(paragraph)
        i = 0
        while i < n:
            ch = paragraph[i]
            buf.append(ch)
            if ch in punct_set:
                # Keep repeated punctuation (e.g. `!!`, `...`, `॥`, `?!`) together.
                while i + 1 < n and paragraph[i + 1] in punct_set:
                    i += 1
                    buf.append(paragraph[i])
                # Skip splitting on decimals like 3.14 or abbreviations like Dr. / e.g.
                next_ch = paragraph[i + 1] if i + 1 < n else ""
                prev_word_match = re.search(r"([A-Za-z.]+)\.$", "".join(buf))
                is_decimal = ch == "." and next_ch.isdigit()
                is_abbrev = False
                if ch == "." and prev_word_match:
                    token = prev_word_match.group(1).lower().rstrip(".")
                    if token in _ABBREVIATIONS or (len(token) == 1 and token.isalpha()):
                        is_abbrev = True
                if not is_decimal and not is_abbrev and (next_ch == "" or next_ch.isspace()):
                    sentence = _WHITESPACE_RE.sub(" ", "".join(buf)).strip()
                    if sentence:
                        sentences.append(sentence)
                    buf = []
            i += 1
        remainder = _WHITESPACE_RE.sub(" ", "".join(buf)).strip()
        if remainder:
            sentences.append(remainder)
    return sentences


def _count_words(text: str) -> int:
    tokens = _WORD_TOKEN_RE.findall(text)
    if tokens:
        return len(tokens)
    return len([part for part in text.split() if part.strip()])


def _chunk_sentence(sentence: str, max_words_per_cue: int) -> list[str]:
    if _count_words(sentence) <= max_words_per_cue:
        return [sentence]
    # First try splitting softly on clause punctuation.
    parts = [p.strip() for p in re.split(r"(?<=[,;:—–،؛])\s+", sentence) if p.strip()]
    chunks: list[str] = []
    current = ""
    for part in parts:
        candidate = f"{current} {part}".strip() if current else part
        if current and _count_words(candidate) > max_words_per_cue:
            chunks.append(current)
            current = part
        else:
            current = candidate
    if current:
        chunks.append(current)

    # Hard-split any single clause still exceeding max_words_per_cue.
    final_chunks: list[str] = []
    for chunk in chunks:
        words = chunk.split()
        if len(words) <= max_words_per_cue:
            final_chunks.append(chunk)
        else:
            for start in range(0, len(words), max_words_per_cue):
                final_chunks.append(" ".join(words[start : start + max_words_per_cue]))
    return final_chunks


def segment_plain_text(
    text: str,
    wpm: int = 130,
    start_offset: float = 0.0,
    pause_sec: float = 0.25,
    min_cue_sec: float = 1.2,
    max_words_per_cue: int = 14,
) -> list[RawCue]:
    """Auto-segment plain multilingual text into timed cues at configurable WPM."""
    if wpm <= 0:
        raise ValueError(f"wpm must be positive, got {wpm}")
    if start_offset < 0:
        raise ValueError(f"start_offset must be >= 0, got {start_offset}")
    if pause_sec < 0:
        raise ValueError(f"pause_sec must be >= 0, got {pause_sec}")

    raw_sentences = _split_sentences(text)
    if not raw_sentences:
        return []

    segments: list[str] = []
    for sentence in raw_sentences:
        segments.extend(_chunk_sentence(sentence, max_words_per_cue=max(4, max_words_per_cue)))

    cues: list[RawCue] = []
    cursor = round(float(start_offset), 4)
    for seg in segments:
        words = max(1, _count_words(seg))
        duration = max(min_cue_sec, (words / float(wpm)) * 60.0)
        start_sec = round(cursor, 4)
        end_sec = round(cursor + duration, 4)
        cues.append(
            RawCue(
                index=len(cues) + 1,
                start_sec=start_sec,
                end_sec=end_sec,
                text=seg,
            )
        )
        cursor = end_sec + pause_sec
    return cues


def parse_subtitles(
    text: str,
    fmt: str = "auto",
    wpm: int = 130,
) -> tuple[SubtitleFormat, list[RawCue]]:
    """Parse subtitle or plain-text input, returning (resolved_format, cues)."""
    normalized_fmt = fmt.lower().strip().lstrip(".")
    if normalized_fmt == "auto":
        resolved = detect_format(text)
    elif normalized_fmt in {"srt", "vtt", "text", "txt", "plain"}:
        resolved = "text" if normalized_fmt in {"text", "txt", "plain"} else normalized_fmt  # type: ignore[assignment]
    else:
        raise ValueError(f"Unsupported subtitle format: {fmt!r} (expected auto, srt, vtt, or text)")

    if resolved == "vtt":
        return resolved, parse_vtt(text)
    if resolved == "srt":
        return resolved, parse_srt(text)
    return "text", segment_plain_text(text, wpm=wpm)

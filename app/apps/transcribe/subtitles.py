"""Subtitle export primitives for completed transcription tasks."""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any

from pydantic import BaseModel

logger = logging.getLogger(__name__)

_TIMESTAMP = re.compile(r"\[(\d{2}):(\d{2}):(\d{2})\.(\d{3})\]")

# A cue ends at a sentence end, a long pause, or when it gets too long to read.
_SENTENCE_END = re.compile(r"[.!?؟。…]$")
_MAX_CUE_MS = 6000
_MAX_CUE_CHARS = 84
_MIN_SENTENCE_CHARS = 12
_PAUSE_MS = 1200
_DEFAULT_CUE_MS = 2500


@dataclass(frozen=True)
class SubtitleCue:
    """One timestamped line of subtitle text."""

    start_ms: int
    end_ms: int
    text: str


class StoredCue(BaseModel):
    """A subtitle cue as stored on a task (milliseconds from the media start)."""

    start_ms: int
    end_ms: int
    text: str


def to_stored(cues: Iterable[SubtitleCue]) -> list[StoredCue]:
    """Convert cues to their stored form."""
    return [StoredCue(start_ms=c.start_ms, end_ms=c.end_ms, text=c.text) for c in cues]


def from_stored(cues: Iterable[StoredCue | dict[str, Any]]) -> list[SubtitleCue]:
    """Read stored cues (models or raw Mongo dicts) back into cues."""
    out: list[SubtitleCue] = []
    for cue in cues:
        item = cue if isinstance(cue, StoredCue) else StoredCue.model_validate(cue)
        out.append(SubtitleCue(item.start_ms, item.end_ms, item.text))
    return out


def cues_from_tokens(tokens: Sequence[Any], offset_ms: int = 0) -> list[SubtitleCue]:
    """
    Group Soniox word tokens into readable cues.

    Tokens are sub-word pieces whose text carries its own leading space. Special
    tokens such as ``<end>`` and translation tokens are skipped. ``offset_ms``
    shifts a chunk's tokens to their place in the whole file.
    """
    cues: list[SubtitleCue] = []
    parts: list[str] = []
    start = end = 0

    def flush() -> None:
        content = " ".join("".join(parts).split())
        if content:
            cues.append(
                SubtitleCue(start + offset_ms, max(end, start + 1) + offset_ms, content)
            )
        parts.clear()

    for token in tokens:
        piece = str(getattr(token, "text", "") or "")
        bare = piece.strip()
        if not bare or (bare.startswith("<") and bare.endswith(">")):
            continue
        if getattr(token, "translation_status", None) == "translation":
            continue
        t_start = int(getattr(token, "start_ms", 0) or 0)
        t_end = max(int(getattr(token, "end_ms", 0) or 0), t_start)
        if parts:
            length = len("".join(parts)) + len(piece)
            too_long = t_end - start > _MAX_CUE_MS or length > _MAX_CUE_CHARS
            if t_start - end > _PAUSE_MS or (piece[:1].isspace() and too_long):
                flush()
        if not parts:
            start = end = t_start
        parts.append(piece)
        end = max(end, t_end)
        joined = "".join(parts).strip()
        if _SENTENCE_END.search(joined) and len(joined) >= _MIN_SENTENCE_CHARS:
            flush()
    flush()
    return cues


def cues_from_words(words: Sequence[dict[str, Any]]) -> list[SubtitleCue]:
    """
    Group the local engine's timed words into cues.

    Words are [{"word", "start", "end"}] in seconds, grouped by the same rules
    as Soniox tokens.
    """
    try:
        return cues_from_tokens([
            SimpleNamespace(
                text=f" {word.get('word') or ''}",
                start_ms=round(_seconds(word.get("start")) * 1000),
                end_ms=round(_seconds(word.get("end")) * 1000),
            )
            for word in words
        ])
    except Exception:
        logger.exception("transcribe.subtitle_cues_failed")
        return []


def cues_from_segments(segments: Sequence[Any]) -> list[SubtitleCue]:
    """
    Split stored speaker segments into cues.

    A segment can be 20 seconds long and has no word times, so each word gets a
    share of the segment's time by its length. Used for results saved without
    cues.
    """
    words: list[dict[str, Any]] = []
    for segment in segments:
        item = segment if isinstance(segment, dict) else segment.model_dump()
        parts = str(item.get("text") or "").split()
        if not parts:
            continue
        start = _seconds(item.get("start"))
        span = max(_seconds(item.get("end")) - start, 0.0)
        total = sum(len(part) for part in parts)
        done = 0
        for part in parts:
            begin = start + span * done / total
            done += len(part)
            words.append({
                "word": part,
                "start": begin,
                "end": start + span * done / total,
            })
    return cues_from_words(words)


def _seconds(value: object) -> float:
    if isinstance(value, bool):
        return 0.0
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value.strip())
        except ValueError:
            return 0.0
    return 0.0


def cues_from_youtube_tracks(tracks: Sequence[Any]) -> list[SubtitleCue]:
    """
    Read cues from the first youtube-transcript.io track that has any.

    Each item has ``start`` and ``dur`` (or ``duration``) in seconds. Only one
    track is used: other tracks are the same speech in other languages.
    """
    for track in tracks:
        items = track.get("transcript") if isinstance(track, dict) else None
        if not isinstance(items, list):
            continue
        cues: list[SubtitleCue] = []
        for item in items:
            if not isinstance(item, dict):
                continue
            content = " ".join(str(item.get("text") or "").split())
            if not content:
                continue
            start = round(_seconds(item.get("start")) * 1000)
            dur = _seconds(item.get("dur")) or _seconds(item.get("duration"))
            end = start + (round(dur * 1000) if dur > 0 else _DEFAULT_CUE_MS)
            cues.append(SubtitleCue(start, end, content))
        if cues:
            cues.sort(key=lambda c: c.start_ms)
            return _trim_overlaps(cues)
    return []


def _trim_overlaps(cues: list[SubtitleCue]) -> list[SubtitleCue]:
    """End each cue no later than the next one starts (auto captions overlap)."""
    out: list[SubtitleCue] = []
    for index, cue in enumerate(cues):
        end = cue.end_ms
        if index + 1 < len(cues):
            end = min(end, cues[index + 1].start_ms)
        out.append(SubtitleCue(cue.start_ms, max(end, cue.start_ms + 1), cue.text))
    return out


def parse_timestamp(value: str) -> int:
    """Parse Soniox [HH:MM:SS.mmm] timestamps to milliseconds."""
    match = _TIMESTAMP.fullmatch(value.strip())
    if not match:
        raise ValueError()
    hours, minutes, seconds, millis = (int(part) for part in match.groups())
    if minutes >= 60 or seconds >= 60:
        raise ValueError()
    return ((hours * 60 + minutes) * 60 + seconds) * 1000 + millis


def parse_timestamped_transcript(text: str) -> list[SubtitleCue]:
    """Convert Soniox timestamped lines '[HH:MM:SS.mmm] words' into cues."""
    entries: list[tuple[int, str]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        match = _TIMESTAMP.match(line)
        if not match:
            continue
        timestamp = match.group(0)
        content = line[match.end() :].strip()
        if not content:
            continue
        start = parse_timestamp(timestamp)
        if entries and start < entries[-1][0]:
            raise ValueError()
        entries.append((start, content))

    cues: list[SubtitleCue] = []
    for index, (start, content) in enumerate(entries):
        end = entries[index + 1][0] if index + 1 < len(entries) else start + 2500
        if end <= start:
            end = start + 500
        cues.append(SubtitleCue(start, end, content))
    return cues


def format_srt(cues: list[SubtitleCue]) -> str:
    """Format cues as SubRip; milliseconds are always three digits."""
    return "\n\n".join(
        f"{index}\n"
        f"{_format_time(cue.start_ms, ',')} --> {_format_time(cue.end_ms, ',')}\n"
        f"{cue.text}"
        for index, cue in enumerate(cues, 1)
    ) + ("\n" if cues else "")


def format_vtt(cues: list[SubtitleCue]) -> str:
    """Format cues as WebVTT."""
    body = "\n\n".join(
        f"{_format_time(cue.start_ms, '.')} --> "
        f"{_format_time(cue.end_ms, '.')}\n{cue.text}"
        for cue in cues
    )
    return "WEBVTT\n\n" + (body + "\n" if body else "")


def _format_time(milliseconds: int, separator: str) -> str:
    hours, rem = divmod(max(0, milliseconds), 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    seconds, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{seconds:02d}{separator}{millis:03d}"

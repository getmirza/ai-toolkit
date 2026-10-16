"""Subtitle export primitives for completed transcription tasks."""

from __future__ import annotations

import re
from dataclasses import dataclass

_TIMESTAMP = re.compile(r"\[(\d{2}):(\d{2}):(\d{2})\.(\d{3})\]")


@dataclass(frozen=True)
class SubtitleCue:
    """One timestamped line of subtitle text."""

    start_ms: int
    end_ms: int
    text: str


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

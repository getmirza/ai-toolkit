"""
Section times in notes (جزوه): the model picks a line, the code gives the time.

The model never writes a time. It sees numbered lines (``⟦17⟧ text``) and may
put the number of a section's first line at the end of that section's heading.
This module turns each valid number into the real time of that line and removes
every marker, so the reader never sees one. A bad number only loses its time.
"""

from __future__ import annotations

import re
from collections.abc import Sequence

MARKER = re.compile(r"⟦\s*(\d+)\s*⟧")
_STRAY = re.compile(r"[⟦⟧]")
_HEADING = re.compile(r"^\s{0,3}(?:#{2,6}|[-*])\s")


def _field(segment: object, name: str) -> object:
    if isinstance(segment, dict):
        return segment.get(name)
    return getattr(segment, name, None)


def _usable(segments: Sequence[object] | None) -> list[tuple[float, str]]:
    """Return (start seconds, text) of the segments that have both."""
    rows: list[tuple[float, str]] = []
    for segment in segments or ():
        start, text = _field(segment, "start"), _field(segment, "text")
        if isinstance(start, int | float) and isinstance(text, str) and text.strip():
            rows.append((float(start), " ".join(text.split())))
    return rows


def _usable_ends(segments: Sequence[object] | None) -> list[float]:
    """
    Return the end second of each usable segment, in the order of ``_usable``.

    A segment's own ``end`` when it has one, else the start of the next usable
    segment, else a few seconds after its start (the last line of a source).
    """
    rows: list[tuple[float, float | None]] = []
    for segment in segments or ():
        start, text = _field(segment, "start"), _field(segment, "text")
        if isinstance(start, int | float) and isinstance(text, str) and text.strip():
            end = _field(segment, "end")
            rows.append((float(start), float(end) if isinstance(end, int | float) else None))
    ends: list[float] = []
    for index, (start, end) in enumerate(rows):
        if end is None or end < start:
            end = rows[index + 1][0] if index + 1 < len(rows) else start + 3.0
        ends.append(end)
    return ends


def cues_as_segments(cues: Sequence[object] | None) -> list[dict]:
    """Return YouTube subtitle cues (``start_ms``, ``text``) as segments in seconds."""
    rows: list[dict] = []
    for cue in cues or ():
        start_ms, text = _field(cue, "start_ms"), _field(cue, "text")
        if isinstance(start_ms, int | float) and isinstance(text, str):
            rows.append({"start": start_ms / 1000, "text": text})
    return rows


def numbered_transcript(segments: Sequence[object] | None) -> str | None:
    """Return the transcript as ``⟦n⟧ text`` lines, or None if no times exist."""
    rows = _usable(segments)
    if not rows:
        return None
    return "\n".join(f"⟦{i}⟧ {text}" for i, (_, text) in enumerate(rows, 1))


def format_time(seconds: float) -> str:
    """Return ``m:ss`` or ``h:mm:ss`` (ASCII digits, so messengers can link it)."""
    total = max(0, int(seconds))
    hours, rest = divmod(total, 3600)
    minutes, secs = divmod(rest, 60)
    if hours:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def apply_times(
    notes: str, segments: Sequence[object] | None, *, spans: bool = False
) -> str:
    """
    Replace heading markers with times and remove every marker from the text.

    ``spans``: a line of key moments has two markers (its first and last line)
    and gets a start and an end; other prompts keep one time per line.
    """
    rows = _usable(segments)
    ends = _usable_ends(segments)
    last = 0
    out: list[str] = []
    for line in notes.splitlines():
        is_sub_heading = bool(_HEADING.match(line))
        found = [int(m.group(1)) for m in MARKER.finditer(line)]
        clean = _STRAY.sub("", MARKER.sub("", line)).rstrip()
        if spans:
            # The first marker is the start; an end marker is never a start.
            first = found[0] if found else None
            number = first if first and last <= first <= len(rows) else None
        else:
            number = next((n for n in found if last <= n <= len(rows) and n >= 1), None)
        if is_sub_heading and number is not None:
            last = number
            when = format_time(rows[number - 1][0])
            # A second marker after the first is the last line of the span (a
            # key moment): its end is where that line ends.
            after = found[1:] if spans else []
            closing = next((n for n in after if number <= n <= len(rows)), None)
            if closing is not None:
                when = f"{when} – {format_time(ends[closing - 1])}"
                last = closing
            clean = f"{clean} ({when})"
        out.append(clean)
    return "\n".join(out)


# Prompts whose result is notes with section headings.
NOTE_PROMPTS = frozenset({"structure", "format_notes", "outline", "highlights"})
# The notes source may be a cleaned copy of the transcript, so lengths differ a
# little; far apart means it is some other text (a translation, a summary).
_LENGTH_RATIO = (0.75, 1.33)


async def timed_source_segments(
    prompt_name: str, meta_data: dict | None, user_id: str, content: object
) -> list[object] | None:
    """
    Return the segments of the transcript a notes task is made from, or None.

    The bot names that transcript in ``meta_data["timed_source_uid"]``. Times are
    used only when the transcript is the same user's and ``content`` is still
    that text; otherwise the notes are made as before, without times.
    """
    from server.config import Settings

    uid = (meta_data or {}).get("timed_source_uid")
    if (
        prompt_name not in NOTE_PROMPTS
        or not Settings.transcribe_timed_notes_enabled
        or not uid
        or not isinstance(content, str)
        or not content.strip()
    ):
        return None
    from .models import TranscribeTask

    source = await TranscribeTask.find_one({"uid": str(uid), "is_deleted": False})
    segments = getattr(source, "segments", None)
    if source is None:
        # A YouTube link has its own task, with subtitle cues in milliseconds.
        from apps.youtube.models import YoutubeTranscriptTask

        source = await YoutubeTranscriptTask.find_one(
            {"uid": str(uid), "is_deleted": False}
        )
        segments = cues_as_segments(getattr(source, "subtitle_cues", None))
    if source is None or str(source.user_id) != str(user_id):
        return None
    rows = _usable(segments)
    size = sum(len(text) for _, text in rows)
    low, high = _LENGTH_RATIO
    if not rows or not low <= size / max(len(content), 1) <= high:
        return None
    return list(segments)

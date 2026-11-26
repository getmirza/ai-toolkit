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
_HEADING = re.compile(r"^\s{0,3}#{2,6}\s")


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


def apply_times(notes: str, segments: Sequence[object] | None) -> str:
    """Replace heading markers with times and remove every marker from the text."""
    rows = _usable(segments)
    last = 0
    out: list[str] = []
    for line in notes.splitlines():
        is_sub_heading = bool(_HEADING.match(line))
        found = [int(m.group(1)) for m in MARKER.finditer(line)]
        clean = _STRAY.sub("", MARKER.sub("", line)).rstrip()
        number = next((n for n in found if last <= n <= len(rows) and n >= 1), None)
        if is_sub_heading and number is not None:
            last = number
            clean = f"{clean} ({format_time(rows[number - 1][0])})"
        out.append(clean)
    return "\n".join(out)

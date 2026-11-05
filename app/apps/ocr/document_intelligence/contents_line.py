"""
A table-of-contents line: a title, a row of dots, a page number at the end.

Shared by the native reader (which side such a line starts from) and the
Word renderer (which draws the dots as one tab leader). Strict on purpose:
form blanks ("________"), an ellipsis in a sentence ("paused..... then") or
a range ("1.....10") are not contents lines and keep their typed text.
"""

from __future__ import annotations

import re

# Latin, Persian and Arabic digits.
_DIGITS = "0-9۰-۹٠-٩"  # ruff: ignore[ambiguous-unicode-character-string]
_CONTENTS_LINE = re.compile(
    rf"^(?P<title>.*?\S)\s*[.…·]{{4,}}\s*"
    rf"(?P<page>[{_DIGITS}]+(?:[-/.][{_DIGITS}]+)*|[ivxlcdmIVXLCDM]{{1,7}})\s*$"
)


def contents_line(text: str) -> re.Match[str] | None:
    """Return the title and page of a one-line contents entry; None otherwise."""
    if "\n" in text:
        return None
    match = _CONTENTS_LINE.match(text)
    if match is None or not any(ch.isalpha() for ch in match["title"]):
        return None
    return match

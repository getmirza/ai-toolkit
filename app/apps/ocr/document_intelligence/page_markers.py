"""
Marker lines in a page-mode transcription: pictures, running header, footer.

Page mode reads a whole page with one VLM call (page_reader.py). Text,
tables and lists come back as Markdown, but a Markdown transcription cannot
carry a chart, a logo or a stamp, and it cannot say which line is the
running header. So the comic prompt asks the model for these marker lines
(page mode gets its picture lines from a layout model instead, see
page_figures.py, and no longer asks for header or footer), and this module
takes them out of the text:

    @picture: 120,80,430,920      a picture; box as ymin,xmin,ymax,xmax (0-1000)
    @header: شرکت آرکان — گزارش   the running header line
    @footer: صفحه {PAGE}          the running footer; {PAGE} is the page number

A picture's line becomes a placeholder paragraph, so the picture keeps its
place in reading order; the pipeline swaps the placeholder for the cropped
image after parsing. Measured on the synthetic reconstruction set
(2026-10-30): page mode without markers kept 0 of 5 pictures and 0 of 2
running headers.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

_PICTURE_RE = re.compile(
    r"^\s*@picture:\s*\[?\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*,"
    r"\s*(\d+(?:\.\d+)?)\s*,\s*(\d+(?:\.\d+)?)\s*\]?\s*$",
    re.IGNORECASE,
)
# A picture box left inside other text (a table cell, a footer line): the
# picture cannot be placed there, so the box is dropped, not shown as text.
_INLINE_PICTURE_RE = re.compile(
    r"\*?@picture:\s*\[?\s*\d+(?:\.\d+)?(?:\s*,\s*\d+(?:\.\d+)?){3}\s*\]?\*?",
    re.IGNORECASE,
)
_EMPHASIS = "*_ "
_REGION_RE = re.compile(r"^\s*@(header|footer):\s*(.*?)\s*$", re.IGNORECASE)
_FENCE_RE = re.compile(r"^\s*```")
# A picture smaller than this share of the page side is noise, not a picture.
_MIN_SIDE = 0.01


def placeholder(index: int) -> str:
    """Return the paragraph text that stands in for picture ``index``."""
    return f"MIRZAPICTURE{index}"


@dataclass
class PictureBox:
    """A picture's box as fractions of the page (0..1): left, top, right, bottom."""

    left: float
    top: float
    right: float
    bottom: float


@dataclass
class PageMarkers:
    """A transcription with its marker lines taken out."""

    markdown: str
    pictures: list[PictureBox] = field(default_factory=list)
    headers: list[str] = field(default_factory=list)
    footers: list[str] = field(default_factory=list)


def _box(ymin: str, xmin: str, ymax: str, xmax: str) -> PictureBox | None:
    """Turn a 0-1000 box into page fractions; None when it is not a real box."""
    top, left, bottom, right = (
        min(1.0, max(0.0, float(v) / 1000)) for v in (ymin, xmin, ymax, xmax)
    )
    if bottom - top < _MIN_SIDE or right - left < _MIN_SIDE:
        return None
    return PictureBox(left=left, top=top, right=right, bottom=bottom)


def _is_marker(line: str) -> bool:
    return bool(_PICTURE_RE.match(line) or _REGION_RE.match(line))


def _drop_fences_around_markers(lines: list[str]) -> list[str]:
    """
    Remove the fence lines of a code block that holds marker lines.

    Models sometimes wrap the whole answer in "```text" or "```bubble". Real
    code never holds a marker line, so such a block is the page itself; left
    in, it became one code block and its pictures were never placed.
    """
    out = list(lines)
    opened: int | None = None
    has_marker = False
    for i, line in enumerate(lines):
        if _FENCE_RE.match(line):
            if opened is None:
                opened, has_marker = i, False
                continue
            if has_marker:
                out[opened] = out[i] = ""
            opened = None
        elif opened is not None and _is_marker(line):
            has_marker = True
    if opened is not None and has_marker:  # fence never closed (answer cut off)
        out[opened] = ""
    return _drop_prose_wrapper(out)


# Fence tags that mean "this is plain text", never a programming language.
_PROSE_FENCE_RE = re.compile(
    r"^\s*```\s*(markdown|md|text|txt|plain|plaintext|bubble)\s*$", re.IGNORECASE
)


def _drop_prose_wrapper(lines: list[str]) -> list[str]:
    """Unwrap an answer that is one "```text" (or "```markdown") block."""
    filled = [i for i, line in enumerate(lines) if line.strip()]
    if len(filled) < 2:
        return lines
    first, last = filled[0], filled[-1]
    if not _PROSE_FENCE_RE.match(lines[first]) or lines[last].strip() != "```":
        return lines
    if any(_FENCE_RE.match(lines[i]) for i in filled[1:-1]):
        return lines  # holds a real code block; leave it as the model wrote it
    out = list(lines)
    out[first] = out[last] = ""
    return out


def split_markers(markdown: str) -> PageMarkers:
    """Take the marker lines out of ``markdown``; see the module docstring."""
    result = PageMarkers(markdown="")
    lines: list[str] = []
    for line in _drop_fences_around_markers(markdown.split("\n")):
        picture = _PICTURE_RE.match(line.strip(_EMPHASIS))
        if picture:
            box = _box(*picture.groups())
            if box is not None:
                # Blank lines around the placeholder keep it a paragraph of its own.
                lines += ["", placeholder(len(result.pictures)), ""]
                result.pictures.append(box)
            continue
        region = _REGION_RE.match(line)
        if region:
            kind, text = region.group(1).lower(), region.group(2)
            if text:
                (result.headers if kind == "header" else result.footers).append(text)
            continue
        lines.append(_INLINE_PICTURE_RE.sub("", line))
    result.markdown = "\n".join(lines).strip()
    return result

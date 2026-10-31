"""
Cut very tall PDF pages into pages of normal proportions.

A manhwa or webtoon chapter is often a PDF of strips: the user's chapter on
2026-10-31 had 21 pages of 780x15000 pt, each 20 A4 pages tall. Read as one
page, such a strip runs out of memory (eight crashes in ten minutes) or comes
back as a handful of picture descriptions. Cut at the blank gaps between
panels, every piece is an ordinary page: the picture is placed in the Word
file and its speech-bubble text is read.

Reading guide:
1. ``split_tall_pages`` returns None when no page is tall; nothing changes.
2. Each tall page is scanned at low resolution for blank rows (gutters).
3. ``cut_points`` walks down the page and cuts near one A4 height each
   time, at the gutter nearest to that height (or at that height when the
   art runs on with no gutter).
4. Pieces with nothing on them (a long blank gutter) are dropped.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import pairwise

import numpy as np
import pymupdf

# A page taller than this many widths is a strip, not a page.
TALL_RATIO = 2.0
# Pieces aim at A4 proportions (height / width).
TARGET_RATIO = 1.414
# A cut lands between half and one and a half target heights from the last.
_WINDOW = 0.5
# Gutter scan: one row per ~3 pt; a row this uniform (grey-level spread) is blank.
_SCAN_DPI = 24
_BLANK_SPREAD = 4.0


@dataclass(frozen=True)
class TallSplit:
    """The cut PDF and, for each of its pages, the 1-based source page."""

    pdf_bytes: bytes
    source_pages: tuple[int, ...]

    def source_of(self, page_number: int) -> int:
        """Return the source page a cut page (1-based) came from."""
        return self.source_pages[page_number - 1]


def is_tall(rect: pymupdf.Rect) -> bool:
    """Tell whether a page is a strip that must be cut."""
    return rect.width > 0 and rect.height > TALL_RATIO * rect.width


def split_tall_pages(pdf_bytes: bytes) -> TallSplit | None:
    """Return the PDF with every tall page cut into normal pages, or None."""
    with pymupdf.open(stream=pdf_bytes, filetype="pdf") as src:
        if not any(is_tall(page.rect) for page in src):
            return None
        out = pymupdf.open()
        sources: list[int] = []
        for page in src:
            rect = page.rect
            pieces = _pieces(page) if is_tall(rect) else [(0.0, rect.height)]
            for top, bottom in pieces:
                clip = pymupdf.Rect(rect.x0, rect.y0 + top, rect.x1, rect.y0 + bottom)
                new = out.new_page(width=rect.width, height=bottom - top)
                new.show_pdf_page(new.rect, src, page.number, clip=clip)
                sources.append(page.number + 1)
        data = out.tobytes(garbage=3, deflate=True)
        out.close()
    return TallSplit(pdf_bytes=data, source_pages=tuple(sources))


def _pieces(page: pymupdf.Page) -> list[tuple[float, float]]:
    """Return the (top, bottom) of each non-blank piece of a tall page, in points."""
    blank = _blank_rows(page)
    row_height = page.rect.height / len(blank)
    gaps = [centre * row_height for centre in _gap_centres(blank)]
    cuts = cut_points(page.rect.height, page.rect.width * TARGET_RATIO, gaps)
    pieces = list(pairwise(cuts))
    kept = [
        (top, bottom)
        for top, bottom in pieces
        if not blank[int(top / row_height) : max(int(bottom / row_height), 1)].all()
    ]
    return kept or pieces[:1]


def cut_points(height: float, target: float, gaps: list[float]) -> list[float]:
    """
    Cut positions from 0 to ``height``, about ``target`` apart, at gaps when possible.

    The last piece is at most one and a half targets tall, so no sliver is
    left at the bottom.
    """
    cuts = [0.0]
    while height - cuts[-1] > (1 + _WINDOW) * target:
        top = cuts[-1]
        aim = top + target
        low, high = top + _WINDOW * target, top + (1 + _WINDOW) * target
        near = [g for g in gaps if low <= g <= high]
        cuts.append(min(near, key=lambda g: abs(g - aim)) if near else aim)
    cuts.append(height)
    return cuts


def _blank_rows(page: pymupdf.Page) -> np.ndarray:
    """One flag per scanned row: True where the row is a single flat tone."""
    pix = page.get_pixmap(dpi=_SCAN_DPI, colorspace=pymupdf.csGRAY, alpha=False)
    rows = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width)
    return rows.std(axis=1) < _BLANK_SPREAD


def _gap_centres(blank: np.ndarray) -> list[float]:
    """Centre row of each run of blank rows."""
    centres: list[float] = []
    start: int | None = None
    for index, is_blank in enumerate([*blank.tolist(), False]):
        if is_blank and start is None:
            start = index
        elif not is_blank and start is not None:
            centres.append((start + index) / 2)
            start = None
    return centres

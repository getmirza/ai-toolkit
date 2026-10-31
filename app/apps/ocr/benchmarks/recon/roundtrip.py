"""
Round trip: print the rebuilt Word file back to PDF and lay it over the source.

The owner's goal (2026-10-31): the layout must survive — fonts, structure,
paragraphs, and where text sits on an infographic or a comic. His check:
"take a PDF of the output again and compare". This module is that check.
It needs no reference answers, so it works on any real file.

Reading guide:
1. ``lines_of`` reads every text line of a PDF with its page, box (as page
   fractions), font, size and paragraph (block) number.
2. ``roundtrip_score`` matches each source line to the rebuilt line that
   holds its text and scores, all 0..1 (higher is better, None = not
   measurable on this file):
   - text_found  share of source text (by characters) found in the rebuild;
   - in_place    of the found lines, share on the same page within
                 PLACE_TOLERANCE of their source spot;
   - font, size  of the found lines, family match / within 1 pt;
   - paragraphs  agreement on whether two consecutive source lines share a
                 paragraph;
   - text_area   pages with no real text (scans, infographics, comics):
                 overlap of where text is on the source page (detected on
                 the picture) and where the rebuilt page has text;
   - pictures    mean overlap of the source pictures' boxes (style_check);
   - pages       rebuilt page count / source page count.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import cache
from itertools import pairwise

import numpy as np
import pymupdf

from .evaluator import _partial_ratio, norm
from .style_check import SIZE_TOLERANCE_PT, _iou, _pictures, family

# A line is in place when its centre moved less than this share of the page.
PLACE_TOLERANCE = 0.05
# Text similarity (0-100) for a rebuilt line to hold a source line.
MATCH_RATIO = 85
# Lines shorter than this (after normalising) are too ambiguous to match.
MIN_LINE_CHARS = 3
# A page with less real text than this is a picture (scan, infographic, comic).
TEXT_PAGE_CHARS = 20
# Grid cells across a page when comparing where text is.
_GRID = 120


@dataclass(frozen=True)
class Line:
    """One text line of a PDF."""

    page: int
    text: str
    box: tuple[float, float, float, float]  # x0, y0, x1, y1 as page fractions
    font: str
    size: float
    block: int  # paragraph number on its page

    @property
    def centre(self) -> tuple[float, float]:
        """Centre of the box."""
        return ((self.box[0] + self.box[2]) / 2, (self.box[1] + self.box[3]) / 2)


def lines_of(pdf: pymupdf.Document) -> list[Line]:
    """Read every non-empty text line with its place, font and paragraph."""
    out: list[Line] = []
    for page in pdf:
        w, h = page.rect.width, page.rect.height
        blocks = page.get_text("dict")["blocks"]
        for block_no, block in enumerate(blocks):
            for line in block.get("lines", []):
                spans = [s for s in line["spans"] if s["text"].strip()]
                if not spans:
                    continue
                main = max(spans, key=lambda s: len(s["text"]))
                x0, y0, x1, y1 = line["bbox"]
                out.append(
                    Line(
                        page=page.number,
                        text=norm("".join(s["text"] for s in spans)),
                        box=(x0 / w, y0 / h, x1 / w, y1 / h),
                        font=main["font"],
                        size=main["size"],
                        block=block_no,
                    )
                )
    return out


def _best_match(line: Line, rebuilt: list[Line]) -> Line | None:
    """Return the rebuilt line holding this line's text; the same page wins a tie."""
    best, best_key = None, (MATCH_RATIO - 1, False)
    for other in rebuilt:
        # A short rebuilt line ("12") is inside many long source lines; it may
        # hold a source line only when it is at least most of that line.
        if len(other.text) < max(MIN_LINE_CHARS, 0.6 * len(line.text)):
            continue
        ratio = _partial_ratio(line.text, other.text)
        key = (ratio, other.page == line.page)
        if key > best_key:
            best, best_key = other, key
    return best


def _in_place(source: Line, rebuilt: Line) -> bool:
    """
    Same page, same height, and the rebuilt line covers the source line across.

    A source PDF often stores one printed line as two pieces; the rebuilt
    line holds both, so its centre is compared across by overlap, not centre.
    """
    if source.page != rebuilt.page:
        return False
    if abs(source.centre[1] - rebuilt.centre[1]) > PLACE_TOLERANCE:
        return False
    s0, _, s1, _ = source.box
    r0, _, r1, _ = rebuilt.box
    overlap = max(0.0, min(s1, r1) - max(s0, r0))
    return overlap >= 0.5 * max(s1 - s0, 1e-6)


def _paragraph_agreement(pairs: list[tuple[Line, Line]]) -> float | None:
    """
    Share of consecutive source line pairs whose rebuilt lines agree.

    Both sides must say the same: the two lines share a paragraph, or a new
    paragraph starts between them.
    """
    votes = []
    for (s1, r1), (s2, r2) in pairwise(pairs):
        if s1.page != s2.page:
            continue
        same_source = s1.block == s2.block
        same_rebuilt = r1.page == r2.page and r1.block == r2.block
        votes.append(same_source == same_rebuilt)
    return sum(votes) / len(votes) if votes else None


def _mask(boxes: list[tuple[float, float, float, float]], rows: int) -> np.ndarray:
    grid = np.zeros((rows, _GRID), dtype=bool)
    for x0, y0, x1, y1 in boxes:
        c0, c1 = int(x0 * _GRID), max(int(x0 * _GRID) + 1, int(x1 * _GRID))
        r0, r1 = int(y0 * rows), max(int(y0 * rows) + 1, int(y1 * rows))
        grid[r0:r1, c0:c1] = True
    return grid


def text_area_overlap(
    source_boxes: list[tuple[float, float, float, float]],
    rebuilt_boxes: list[tuple[float, float, float, float]],
    aspect: float,
) -> float | None:
    """IoU of the page areas covered by text on both sides (boxes as fractions)."""
    if not source_boxes:
        return None
    rows = max(1, round(_GRID * aspect))
    a, b = _mask(source_boxes, rows), _mask(rebuilt_boxes, rows)
    union = np.logical_or(a, b).sum()
    return float(np.logical_and(a, b).sum() / union) if union else None


BoxDetector = Callable[[pymupdf.Page], list[tuple[float, float, float, float]]]


@cache
def _paddle_detector() -> object:
    from paddleocr import TextDetection  # heavy; only for picture pages

    return TextDetection(model_name="PP-OCRv5_mobile_det")


def detect_text_boxes(page: pymupdf.Page) -> list[tuple[float, float, float, float]]:
    """Where text is on a picture page (Paddle text detection), as page fractions."""
    pix = page.get_pixmap(dpi=110)
    image = np.frombuffer(pix.samples, dtype=np.uint8)
    image = image.reshape(pix.height, pix.width, pix.n)
    if pix.n == 4:
        image = image[:, :, :3]
    boxes = []
    for result in _paddle_detector().predict(image[:, :, ::-1].copy()):
        for poly in result["dt_polys"]:
            xs, ys = poly[:, 0], poly[:, 1]
            boxes.append((
                float(xs.min()) / pix.width,
                float(ys.min()) / pix.height,
                float(xs.max()) / pix.width,
                float(ys.max()) / pix.height,
            ))
    return boxes


def roundtrip_score(
    source_pdf: bytes,
    rebuilt_pdf: bytes,
    detect: BoxDetector = detect_text_boxes,
) -> dict:
    """Compare a source PDF with the rebuilt Word file printed to PDF."""
    source = pymupdf.open(stream=source_pdf, filetype="pdf")
    rebuilt = pymupdf.open(stream=rebuilt_pdf, filetype="pdf")
    rebuilt_lines = lines_of(rebuilt)
    text_pages = {
        page.number
        for page in source
        if len(page.get_text("text").strip()) >= TEXT_PAGE_CHARS
    }
    source_lines = [
        ln
        for ln in lines_of(source)
        if ln.page in text_pages and len(ln.text) >= MIN_LINE_CHARS
    ]

    pairs: list[tuple[Line, Line]] = []
    found_chars = 0
    for line in source_lines:
        match = _best_match(line, rebuilt_lines)
        if match is not None:
            pairs.append((line, match))
            found_chars += len(line.text)
    total_chars = sum(len(ln.text) for ln in source_lines)

    def share(values: list[bool]) -> float | None:
        return sum(values) / len(values) if values else None

    areas = []
    for page in source:
        if page.number in text_pages or page.number >= len(rebuilt):
            continue
        rebuilt_boxes = [ln.box for ln in rebuilt_lines if ln.page == page.number]
        overlap = text_area_overlap(
            detect(page), rebuilt_boxes, page.rect.height / page.rect.width
        )
        if overlap is not None:
            areas.append(overlap)

    wanted, got = _pictures(source), _pictures(rebuilt)
    picture_overlaps = [
        max((_iou(box, other) for page2, other in got if page2 == page), default=0.0)
        for page, box in wanted
    ]
    return {
        "text_found": found_chars / total_chars if total_chars else None,
        "in_place": share([_in_place(s, r) for s, r in pairs]),
        "font": share([
            family(r.font).startswith(family(s.font))
            or family(s.font).startswith(family(r.font))
            for s, r in pairs
        ]),
        "size": share([abs(s.size - r.size) <= SIZE_TOLERANCE_PT for s, r in pairs]),
        "paragraphs": _paragraph_agreement(pairs),
        "text_area": sum(areas) / len(areas) if areas else None,
        "pictures": (
            sum(picture_overlaps) / len(picture_overlaps) if picture_overlaps else None
        ),
        "pages": len(rebuilt) / len(source) if len(source) else None,
    }

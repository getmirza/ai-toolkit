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
   - text_found  share of source words found in the rebuild (by word, so a
                 line wrapped or split into table cells still counts);
   - in_place    of the found words, share on the same page within
                 PLACE_TOLERANCE of their source spot;
   - font, size  of the found lines, family match / within 1 pt;
   - paragraphs  agreement on whether two consecutive source lines share a
                 paragraph;
   - lost_words, broken_paragraphs, penalty  the owner's rule: each lost
                 word costs 1, each source paragraph cut apart 0.5 (text
                 first); penalty is that cost per 100 source words, lower
                 is better;
   - text_area   pages with no real text (scans, infographics, comics):
                 overlap of where text is on the source page (detected on
                 the picture) and where the rebuilt page has text;
   - pictures    mean overlap of the source pictures' boxes (style_check);
   - pages       rebuilt page count / source page count.
"""

from __future__ import annotations

import re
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


@dataclass(frozen=True)
class Word:
    """One word of a PDF and its centre (page fractions)."""

    page: int
    text: str
    centre: tuple[float, float]


_NOT_LETTERS = re.compile(r"[^\w]+")


def words_of(pdf: pymupdf.Document) -> list[Word]:
    """Read every word (letters and digits only, two or more) with its centre."""
    out: list[Word] = []
    for page in pdf:
        w, h = page.rect.width, page.rect.height
        for x0, y0, x1, y1, raw, *_ in page.get_text("words"):
            text = _NOT_LETTERS.sub("", norm(raw))
            if len(text) >= 2:
                centre = ((x0 + x1) / 2 / w, (y0 + y1) / 2 / h)
                out.append(Word(page.number, text, centre))
    return out


def match_words(source: list[Word], rebuilt: list[Word]) -> list[tuple[Word, Word]]:
    """Pair each source word with an unused equal rebuilt word, the nearest first."""
    pool: dict[str, list[Word]] = {}
    for word in rebuilt:
        pool.setdefault(word.text, []).append(word)

    def nearest(word: Word, candidates: list[Word]) -> Word:
        return min(
            candidates,
            key=lambda c: (
                c.page != word.page,
                abs(c.centre[0] - word.centre[0]) + abs(c.centre[1] - word.centre[1]),
            ),
        )

    pairs = []
    for word in source:
        candidates = pool.get(word.text)
        if candidates:
            best = nearest(word, candidates)
            candidates.remove(best)
            pairs.append((word, best))
            continue
        # Many source PDFs store one word in pieces ("ضو" + "ابط", a date in
        # three parts); the rebuild writes it whole. A piece inside a rebuilt
        # word on the same page counts as found.
        holders = [w for w in rebuilt if w.page == word.page and word.text in w.text]
        if holders:
            pairs.append((word, nearest(word, holders)))
    return pairs


def _word_in_place(source: Word, rebuilt: Word) -> bool:
    return (
        source.page == rebuilt.page
        and abs(source.centre[0] - rebuilt.centre[0]) <= PLACE_TOLERANCE
        and abs(source.centre[1] - rebuilt.centre[1]) <= PLACE_TOLERANCE
    )


def has_real_text(page: pymupdf.Page) -> bool:
    """
    Tell whether the page's text layer can be read back as the reader sees it.

    The same test production uses to choose native mode: a slide, a scan or
    a page in glyph-only fonts is judged as a picture (where text sits).
    """
    from apps.ocr.document_intelligence.native.page import is_native_page

    enough = len(page.get_text("text").strip()) >= TEXT_PAGE_CHARS
    return enough and is_native_page(page)


def _best_match(line: Line, rebuilt: list[Line]) -> Line | None:
    """Return the rebuilt line holding this line's text; the same page wins a tie."""
    best, best_key = None, (MATCH_RATIO - 1, False)
    for other in rebuilt:
        # A short rebuilt line ("12") is inside many long source lines; a
        # shorter rebuilt line (a wrapped piece, a table cell) counts only
        # when it is a real phrase.
        if len(other.text) < max(MIN_LINE_CHARS, min(8, 0.6 * len(line.text))):
            continue
        ratio = _partial_ratio(line.text, other.text)
        key = (ratio, other.page == line.page)
        if key > best_key:
            best, best_key = other, key
    return best


def _in_place(source: Line, rebuilt: Line) -> bool:
    """
    Tell whether the rebuilt line sits where the source line was.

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


def broken_paragraphs(
    pairs: list[tuple[Line, Line]],
    tables: dict[int, list[tuple[float, float, float, float]]] | None = None,
) -> int:
    """
    Count source paragraphs the rebuild cut apart.

    A source paragraph (two or more lines) is broken when its found lines
    land in more than one rebuilt paragraph: a text box per line, or a hard
    line break where the source text flowed. Lines inside a source table
    (``tables``: boxes per page, as page fractions) are left out: a PDF
    stores several cells as one block, and in Word each cell is rightly its
    own paragraph.
    """
    tables = tables or {}
    landed: dict[tuple[int, int], set[tuple[int, int]]] = {}
    for source, rebuilt in pairs:
        cx, cy = source.centre
        if any(
            x0 <= cx <= x1 and y0 <= cy <= y1
            for x0, y0, x1, y1 in tables.get(source.page, [])
        ):
            continue
        place = (rebuilt.page, rebuilt.block)
        landed.setdefault((source.page, source.block), set()).add(place)
    return sum(len(places) > 1 for places in landed.values())


def _table_boxes(
    pdf: pymupdf.Document, pages: set[int]
) -> dict[int, list[tuple[float, float, float, float]]]:
    """Drawn tables of each text page, as page fractions."""
    out: dict[int, list[tuple[float, float, float, float]]] = {}
    for number in pages:
        page = pdf[number]
        w, h = page.rect.width, page.rect.height
        try:
            found = page.find_tables(strategy="lines").tables
        except Exception:
            found = []
        out[number] = [
            (t.bbox[0] / w, t.bbox[1] / h, t.bbox[2] / w, t.bbox[3] / h) for t in found
        ]
    return out


# The owner's rule (2026-11-01): text first. A lost word costs 1, a broken
# paragraph half of that.
LOST_WORD_COST = 1.0
BROKEN_PARAGRAPH_COST = 0.5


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
    text_pages = {page.number for page in source if has_real_text(page)}
    source_lines = [
        ln
        for ln in lines_of(source)
        if ln.page in text_pages and len(ln.text) >= MIN_LINE_CHARS
    ]
    # Fonts and paragraphs by line; text and places by word, so a line the
    # rebuild wraps or splits into table cells still counts as found.
    pairs = [
        (line, match)
        for line in source_lines
        if (match := _best_match(line, rebuilt_lines)) is not None
    ]
    source_words = [w for w in words_of(source) if w.page in text_pages]
    word_pairs = match_words(source_words, words_of(rebuilt))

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
    lost = len(source_words) - len(word_pairs)
    broken = broken_paragraphs(pairs, _table_boxes(source, text_pages))
    penalty = LOST_WORD_COST * lost + BROKEN_PARAGRAPH_COST * broken
    return {
        "lost_words": lost if source_words else None,
        "broken_paragraphs": broken if source_words else None,
        # per 100 source words, so pages of any length compare; lower is better
        "penalty": 100 * penalty / len(source_words) if source_words else None,
        "text_found": len(word_pairs) / len(source_words) if source_words else None,
        "in_place": share([_word_in_place(s, r) for s, r in word_pairs]),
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

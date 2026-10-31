"""
Cross-page header/footer detection: position-aware, multi-slot, with fields.

Real PAGE/NUMPAGES field recognition and Different-First-Page support.
Text-repetition alone promoted only a single "most common" header/footer
per document, in effect discarding a second independent repeating element
(e.g. a logo box above a separate banner line, or a Different First Page
title) since only the single most-frequent template ever won. This module
also groups occurrences by their normalized vertical position on the page
("slot") -- each slot is checked for repetition independently, so multiple
simultaneously-recurring header/footer paragraphs are all promoted, not
just whichever one happens to be most frequent overall.

Digit runs are normalized before comparing text, so a footer like "صفحه 3
از 10" (different digits every page) is still recognized as one repeating
pattern rather than never matching at all -- see acceptance criterion #6
in the plan. Standalone ``page_number`` nodes (a bare digit block with no
surrounding footer text) are handled separately: if they form a clean 1:1
sequence with the page number, they get promoted to a footer paragraph
containing only a PAGE field.

Deliberately conservative throughout: a digit run is only ever treated as
PAGE/NUMPAGES when it matches on *every* occurrence, and "different first
page" is only inferred when pages 2..N have an independently-verified
repeating pattern that page 1 demonstrably doesn't match -- never guessed
from a partial or ambiguous signal.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from ..ast import DocumentAST
from ..layout import LayoutType

_DIGIT_RUN_RE = re.compile(r"\d+")

# Occurrences within this fraction of page height of each other are treated
# as the same recurring header/footer element (the same "slot"), so two
# genuinely distinct elements (e.g. a logo line and a banner line below it)
# are detected and promoted independently rather than only one winning.
_SLOT_BUCKET_RATIO = 0.08


@dataclass(frozen=True)
class RegionSegment:
    """
    One piece of a promoted header/footer paragraph.

    Either literal text, or a real PAGE/NUMPAGES field (``text`` then
    holds the cached display value).
    """

    kind: str  # "text" | "page" | "numpages"
    text: str = ""


@dataclass(frozen=True)
class PromotedRegion:
    """One paragraph's worth of a promoted header/footer."""

    segments: tuple[RegionSegment, ...]

    @property
    def plain_text(self) -> str:
        """Flattened text of all segments (fields shown as their cached value)."""
        return "".join(seg.text for seg in self.segments)

    @property
    def has_page_field(self) -> bool:
        """Whether any segment is a real PAGE field."""
        return any(seg.kind == "page" for seg in self.segments)


@dataclass(frozen=True)
class HeaderFooterPlan:
    """
    Everything needed to write a section's header or footer.

    ``regions`` are the regular (all-pages, or all-but-first-page when
    ``different_first_page``) paragraphs; ``first_page_regions`` is --
    only when genuinely detected -- a distinct set of paragraphs for page
    1 alone.
    """

    regions: tuple[PromotedRegion, ...] = field(default_factory=tuple)
    first_page_regions: tuple[PromotedRegion, ...] | None = None

    @property
    def promoted(self) -> bool:
        """Whether any regular header/footer region was detected."""
        return bool(self.regions)

    @property
    def different_first_page(self) -> bool:
        """Whether a genuine Different First Page variant was detected."""
        return self.first_page_regions is not None


@dataclass(frozen=True)
class _Occurrence:
    text: str
    page_number: int
    rel_y: float  # bbox top / page height -- for position-slot grouping
    marked: bool = False  # the page reader marked it (page mode)


def detect_header_footer_regions(
    ast: DocumentAST,
) -> tuple[HeaderFooterPlan, HeaderFooterPlan]:
    """Detect the header plan and footer plan for the whole document."""
    total_pages = len(ast.pages)
    header_occ = _collect_occurrences(ast, LayoutType.header)
    footer_occ = _collect_occurrences(ast, LayoutType.footer)
    header_plan = _marked_plan(header_occ) or _detect_plan(header_occ, total_pages)
    footer_plan = _marked_plan(footer_occ) or _detect_plan(footer_occ, total_pages)

    page_number_occ = _collect_occurrences(ast, LayoutType.page_number)
    page_number_region = _page_number_only_region(
        [(o.text, o.page_number) for o in page_number_occ], total_pages
    )
    already_has_page_field = any(r.has_page_field for r in footer_plan.regions)
    if page_number_region and not already_has_page_field:
        footer_plan = HeaderFooterPlan(
            regions=(*footer_plan.regions, page_number_region),
            first_page_regions=footer_plan.first_page_regions,
        )

    return header_plan, footer_plan


def _collect_occurrences(
    ast: DocumentAST, layout_type: LayoutType
) -> list[_Occurrence]:
    result: list[_Occurrence] = []
    for page in ast.pages:
        height = page.page_height or 0.0
        for node in page.nodes:
            if node.type != layout_type or not node.text.strip():
                continue
            rel_y = (node.bbox[1] / height) if height else 0.0
            result.append(
                _Occurrence(node.text.strip(), page.page_number, rel_y, node.marked)
            )
    return result


# Page mode writes the page number in a marked footer as {PAGE} and the page
# count as {PAGES} (prompts/page.prompt).
_PAGE_TOKEN_RE = re.compile(r"(\{PAGES?\})")


def _marked_plan(occurrences: list[_Occurrence]) -> HeaderFooterPlan | None:
    """
    Plan for lines the page reader marked as running header/footer.

    The reader saw the page, so no repetition across pages is needed (a
    one-page letter has a header too). Lines at the same height (boxes side
    by side) become one line. A printed page number that rises with the page
    ("1" on page 2, "40" on page 41) becomes a real page-number field; then
    the lines most pages share are kept. None when nothing was marked; the
    detection below then decides.
    """
    marked = [o for o in occurrences if o.marked]
    if not marked:
        return None
    offset = _page_number_offset(marked)
    by_page: dict[int, list[tuple[float, list[str]]]] = {}
    for occ in marked:
        text = _with_page_field(occ.text, occ.page_number, offset)
        lines = by_page.setdefault(occ.page_number, [])
        if lines and abs(lines[-1][0] - occ.rel_y) < _SAME_LINE:
            if text not in lines[-1][1]:
                lines[-1][1].append(text)
        else:
            lines.append((occ.rel_y, [text]))
    layouts = Counter(
        tuple("  |  ".join(parts) for _, parts in lines) for lines in by_page.values()
    )
    common = max(layouts.items(), key=lambda item: (item[1], -min(by_page)))[0]
    return HeaderFooterPlan(regions=tuple(_region_from_text(t) for t in common))


# A whole number: not part of a decimal, a date or a version ("3.1", "1404/08").
_NUMBER_RE = re.compile(r"(?<![0-9۰-۹٫٬.,/])[0-9۰-۹]+(?![0-9۰-۹٫٬.,/])")  # ruff: ignore[ambiguous-unicode-character-string]
_TO_ASCII = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")


def _page_number_offset(marked: list[_Occurrence]) -> int | None:
    """
    Return the constant between printed page numbers and page positions.

    A whole number that equals page position + the same offset on at least
    70% of the pages with marked lines (two or more) is the printed page
    number; None when there is none.
    """
    pages = {o.page_number for o in marked}
    if len(pages) < 2:
        return None
    seen: dict[int, set[int]] = {}
    for occ in marked:
        for match in _NUMBER_RE.finditer(occ.text):
            value = int(match.group(0).translate(_TO_ASCII))
            seen.setdefault(value - occ.page_number, set()).add(occ.page_number)
    best = max(seen.items(), key=lambda item: len(item[1]), default=None)
    if best is None or len(best[1]) < max(2, 0.7 * len(pages)):
        return None
    return best[0]


def _with_page_field(text: str, page_number: int, offset: int | None) -> str:
    """Replace the printed page number of this page with {PAGE}."""
    if offset is None:
        return text

    def swap(match: re.Match) -> str:
        value = int(match.group(0).translate(_TO_ASCII))
        return "{PAGE}" if value == page_number + offset else match.group(0)

    return _NUMBER_RE.sub(swap, text)


# Marked lines whose tops are this close (share of page height) sit side by side.
_SAME_LINE = 0.012


def _region_from_text(text: str) -> PromotedRegion:
    """One header/footer paragraph; {PAGE} and {PAGES} become real fields."""
    segments: list[RegionSegment] = []
    for part in _PAGE_TOKEN_RE.split(text):
        if part == "{PAGE}":
            segments.append(RegionSegment("page", "1"))
        elif part == "{PAGES}":
            segments.append(RegionSegment("numpages", "1"))
        elif part:
            segments.append(RegionSegment("text", part))
    return PromotedRegion(tuple(segments))


def _slot_key(rel_y: float) -> int:
    return round(rel_y / _SLOT_BUCKET_RATIO)


def _digit_template(text: str) -> str:
    return _DIGIT_RUN_RE.sub("\x00", text)


def _min_required(page_count: int) -> int:
    return max(2, round(page_count * 0.5))


def _detect_plan(occurrences: list[_Occurrence], total_pages: int) -> HeaderFooterPlan:
    if not occurrences or total_pages < 2:
        return HeaderFooterPlan()
    regular_regions = _promote_all_slots(occurrences, total_pages)
    first_page_regions = _detect_first_page_variant(
        occurrences, total_pages, regular_regions
    )
    return HeaderFooterPlan(
        regions=tuple(regular_regions), first_page_regions=first_page_regions
    )


def _promote_all_slots(
    occurrences: list[_Occurrence], total_pages: int
) -> list[PromotedRegion]:
    """
    Promote every vertical slot that clears the repetition bar.

    Occurrences are grouped by vertical slot and independently promoted,
    in top-to-bottom order.
    """
    slots: dict[int, list[_Occurrence]] = {}
    for occ in occurrences:
        slots.setdefault(_slot_key(occ.rel_y), []).append(occ)

    positioned: list[tuple[float, PromotedRegion]] = []
    for occs in slots.values():
        pairs = [(o.text, o.page_number) for o in occs]
        region = _build_region_if_repeated(pairs, total_pages)
        if region is not None:
            mean_y = sum(o.rel_y for o in occs) / len(occs)
            positioned.append((mean_y, region))
    positioned.sort(key=lambda item: item[0])
    return [region for _, region in positioned]


def _detect_first_page_variant(
    occurrences: list[_Occurrence],
    total_pages: int,
    regular_regions: list[PromotedRegion],
) -> tuple[PromotedRegion, ...] | None:
    """
    Detect a genuine Different First Page variant, or return None.

    Page 1 counts as a genuine "different first page" only when pages
    2..N already establish a verified regular pattern (``regular_regions``)
    *and* page 1's own header/footer text doesn't match that pattern.
    Without an established regular pattern there is nothing for page 1 to
    differ from, so no variant is reported (never invented from a single
    page alone).
    """
    if not regular_regions:
        return None
    page1_occs = [o for o in occurrences if o.page_number == 1]
    if not page1_occs:
        return None

    regular_templates = {_digit_template(r.plain_text) for r in regular_regions}
    page1_templates = {_digit_template(o.text) for o in page1_occs}
    if page1_templates & regular_templates:
        return None  # page 1 already matches the regular pattern

    slots: dict[int, list[_Occurrence]] = {}
    for occ in page1_occs:
        slots.setdefault(_slot_key(occ.rel_y), []).append(occ)

    positioned: list[tuple[float, PromotedRegion]] = []
    for occs in slots.values():
        region = _build_region([(o.text, o.page_number) for o in occs], total_pages)
        mean_y = sum(o.rel_y for o in occs) / len(occs)
        positioned.append((mean_y, region))
    positioned.sort(key=lambda item: item[0])
    return tuple(region for _, region in positioned)


def _build_region_if_repeated(
    occurrences: list[tuple[str, int]], total_pages: int
) -> PromotedRegion | None:
    if not occurrences:
        return None
    templates = [_digit_template(text) for text, _ in occurrences]
    template, count = Counter(templates).most_common(1)[0]
    if count < _min_required(total_pages):
        return None
    pairs = zip(occurrences, templates, strict=True)
    matching = [occ for occ, tmpl in pairs if tmpl == template]
    return _build_region(matching, total_pages)


def _build_region(
    occurrences: list[tuple[str, int]], total_pages: int
) -> PromotedRegion:
    occurrences = sorted(occurrences, key=lambda o: o[1])
    template_source = occurrences[0][0]
    parts = _DIGIT_RUN_RE.split(template_source)
    template_digits = _DIGIT_RUN_RE.findall(template_source)
    n_slots = len(template_digits)

    segments: list[RegionSegment] = []
    if parts[0]:
        segments.append(RegionSegment("text", parts[0]))

    for slot in range(n_slots):
        pairs: list[tuple[int, int]] = []
        for raw, page_num in occurrences:
            matches = _DIGIT_RUN_RE.findall(raw)
            if len(matches) == n_slots:
                pairs.append((int(matches[slot]), page_num))
        cached = template_digits[slot]
        if pairs and all(value == page_num for value, page_num in pairs):
            segments.append(RegionSegment("page", cached))
        elif pairs and all(value == total_pages for value, _ in pairs):
            segments.append(RegionSegment("numpages", cached))
        else:
            segments.append(RegionSegment("text", cached))
        if parts[slot + 1]:
            segments.append(RegionSegment("text", parts[slot + 1]))

    return PromotedRegion(tuple(segments))


def _page_number_only_region(
    occurrences: list[tuple[str, int]], total_pages: int
) -> PromotedRegion | None:
    if total_pages < 2:
        return None
    numeric = [
        (int(text), page_num) for text, page_num in occurrences if text.isdigit()
    ]
    if len(numeric) < _min_required(total_pages):
        return None
    if not all(value == page_num for value, page_num in numeric):
        return None  # not a clean 1:1 sequence -- don't guess at an offset
    return PromotedRegion((RegionSegment("page", str(numeric[0][0])),))

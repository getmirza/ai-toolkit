# ruff: file-ignore[ambiguous-unicode-character-string] -- Persian digits and dashes are matched on purpose
"""
Rebuild one page of a Word-made PDF from its own contents, without OCR.

A PDF exported from Word or LibreOffice still holds what made the page:
every character with its font, size and box, every picture with its box,
and the drawn lines of every table. Reading these gives exact text and
numbers and the real fonts, which no model reading the page image gives.

The page is rebuilt in five steps:

1. tables  - grids of drawn lines (pymupdf find_tables); their text is read
             per cell and kept out of the body text;
2. lines   - characters grouped into visual lines by height on the page,
             each line rebuilt in reading order (text.py);
3. blocks  - lines grouped into paragraphs by style and spacing, and
             classified: header/footer (page margins), title and headings
             (size against the body size), list items (bullet or number);
4. pictures- every picture cut out at its exact box;
5. order   - everything in reading order: top to bottom, and for a part of
             the page with two columns, the first column first.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field
from itertools import pairwise

import pymupdf
from PIL import Image

from ..assets import AssetManager
from ..ast import ASTNode
from ..contents_line import contents_line
from ..layout import LayoutType
from .formulas import FormulaRegion, find_formulas, formula_prompt
from .text import (
    font_name,
    is_bold,
    is_rtl_char,
    is_rtl_line,
    line_text,
)

# Share of the page height that counts as top/bottom margin (header/footer).
MARGIN = 0.07
# Size against the body size from which a paragraph is a title / a heading.
TITLE_RATIO = 1.35
HEADING_RATIO = 1.12
# A bold body-size paragraph this short, on one line, is a heading.
BOLD_HEADING_MAX_CHARS = 80
_BULLETS = "•●▪◦‣·-–"
_NUMBERED = re.compile(r"^[\(]?[0-9۰-۹]{1,3}[\.\)\-]\s+")
# Wingdings/Symbol bullets often come out as a letter: "o" (hollow circle),
# "§" (square). One of them alone before a Persian or Latin word is a bullet.
_LETTER_BULLET = re.compile(r"^[o§ü]\s+(?=\S)")
# A table-of-contents entry: title, a run of leader dots, page number.
_LEADER = re.compile(r"[.…·_]{5,}")
_PICTURE_MIN_SIDE = 12  # points; smaller boxes are rules and dots
_PERSIAN_DIGITS = str.maketrans("۰۱۲۳۴۵۶۷۸۹", "0123456789")


@dataclass
class Line:
    """One visual line: text in reading order and its dominant style."""

    text: str
    bbox: tuple[float, float, float, float]
    font: str
    size: float
    bold: bool
    bullet: bool = False
    # The PDF's characters for this line cannot be put in order (Nastaliq):
    # the line is read from its picture by the page model instead.
    unreliable: bool = False
    color: str = ""  # "RRGGBB" when not black


@dataclass
class Block:
    """Lines of one paragraph (or one table / picture), with a box."""

    kind: str  # "text" | "table" | "picture"
    bbox: tuple[float, float, float, float]
    lines: list[Line] = field(default_factory=list)
    node: ASTNode | None = None


# ── 1. tables ────────────────────────────────────────────────────────────


def _tables(page: pymupdf.Page) -> list[pymupdf.table.Table]:
    try:
        return list(page.find_tables(strategy="lines").tables)
    except Exception:
        return []


def _inside(
    box: tuple[float, ...], area: tuple[float, ...], slack: float = 1.0
) -> bool:
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    return (
        area[0] - slack <= cx <= area[2] + slack
        and area[1] - slack <= cy <= area[3] + slack
    )


# ── 2. lines ─────────────────────────────────────────────────────────────


def _spans(page: pymupdf.Page) -> list[dict]:
    return [
        span
        for block in page.get_text("rawdict")["blocks"]
        for line in block.get("lines", [])
        for span in line["spans"]
        if any(c["c"].strip() for c in span["chars"])
    ]


def _same_line(a: dict, b: dict) -> bool:
    """Two spans share a visual line when their heights overlap by half."""
    ay0, ay1, by0, by1 = a["bbox"][1], a["bbox"][3], b["bbox"][1], b["bbox"][3]
    overlap = min(ay1, by1) - max(ay0, by0)
    return overlap > 0.5 * min(ay1 - ay0, by1 - by0)


def _split_columns(spans: list[dict]) -> list[list[dict]]:
    """Split one height band where a wide gap separates two columns."""
    spans = sorted(spans, key=lambda s: s["bbox"][0])
    groups = [[spans[0]]]
    for span in spans[1:]:
        gap = span["bbox"][0] - max(s["bbox"][2] for s in groups[-1])
        if gap > 2.0 * span["size"]:
            groups.append([])
        groups[-1].append(span)
    return groups


def _make_line(spans: list[dict], rtl: bool) -> Line | None:
    chars = [c for s in spans for c in s["chars"]]
    main = Counter()
    for s in spans:
        main[s["font"], round(s["size"], 1), is_bold(s)] += len(s["chars"])
    font, size, bold = main.most_common(1)[0][0]
    text = line_text(chars, size, default_rtl=rtl)
    letter_bullet = _LETTER_BULLET.match(text)
    if letter_bullet:
        text = text[letter_bullet.end() :]
    if not text:
        return None
    first = _first_glyph(chars, text)
    return Line(
        text=text,
        bbox=(
            min(s["bbox"][0] for s in spans),
            min(s["bbox"][1] for s in spans),
            max(s["bbox"][2] for s in spans),
            max(s["bbox"][3] for s in spans),
        ),
        font=font_name(font),
        size=size,
        bold=bold,
        unreliable=any(_unreliable_font(s["font"]) for s in spans),
        color=_color(max(spans, key=lambda s: len(s["chars"]))),
        bullet=bool(letter_bullet)
        or (first is not None and (first in _BULLETS or "" <= first <= "")),
    )


def _unreliable_font(pdf_font: str) -> bool:
    """
    Tell whether a font's stored characters cannot be put back in order.

    Nastaliq letters stand diagonally over one another and the PDF stores
    them in pieces, some reversed ("انم" for "نام"); neither positions nor
    stored order give the text (owner's PDFs, 2026-10-30).
    """
    return "nastaliq" in pdf_font.lower()


TEXT_PROMPT = (
    "This image is one line or short block of text from a document. Write "
    "exactly the text it shows, in reading order, nothing else: no "
    "explanation, no Markdown. Keep the original language, spelling and digits."
)


def _read_from_picture(
    block: Block, page: pymupdf.Page, dpi: int, assets: AssetManager, element_id: str
) -> None:
    """Give a block's node its picture and the prompt to read it with."""
    x0, y0, x1, y1 = block.bbox
    pad = 2.0
    picture = _picture_node(
        page, (x0 - pad, y0 - pad, x1 + pad, y1 + pad), dpi, assets, element_id
    )
    block.node.asset_path = picture.asset_path
    stored = " ".join(line.text for line in block.lines)
    block.node.description = (
        f"{TEXT_PROMPT} The document stores these characters for it, possibly "
        f"out of order; use them for digits and Latin letters: {stored}"
    )


def _color(span: dict) -> str:
    """Return a span's text colour as RRGGBB; empty for black and near-black."""
    value = int(span.get("color", 0) or 0)
    red, green, blue = (value >> 16) & 255, (value >> 8) & 255, value & 255
    return "" if max(red, green, blue) < 40 else f"{value:06X}"


def _first_glyph(chars: list[dict], text: str) -> str | None:
    """Return the glyph at the line's reading start (rightmost on a Persian line)."""
    drawn = [c for c in chars if c["c"].strip()]
    if not drawn:
        return None
    rtl = any(is_rtl_char(ch) for ch in text[:3])
    pick = max if rtl else min
    return pick(drawn, key=lambda c: c["bbox"][0] if not rtl else c["bbox"][2])["c"]


def _lines(spans: list[dict], rtl: bool) -> list[Line]:
    bands: list[list[dict]] = []
    for span in sorted(spans, key=lambda s: (s["bbox"][1] + s["bbox"][3]) / 2):
        if bands and any(_same_line(span, other) for other in bands[-1]):
            bands[-1].append(span)
        else:
            bands.append([span])
    lines = []
    for band in bands:
        for group in _split_columns(band):
            line = _make_line(group, rtl)
            if line is not None:
                lines.append(line)
    return lines


# ── 3. blocks ────────────────────────────────────────────────────────────


def _continues(block: Block, line: Line) -> bool:
    """Tell whether a line continues a paragraph: same style, just below it."""
    last = block.lines[-1]
    gap = line.bbox[1] - last.bbox[3]
    overlap = min(last.bbox[2], line.bbox[2]) - max(last.bbox[0], line.bbox[0])
    return (
        not line.bullet
        and not _NUMBERED.match(line.text)
        and not _LEADER.search(line.text)
        and not _LEADER.search(last.text)
        and (line.font, line.size, line.bold) == (last.font, last.size, last.bold)
        and -0.3 * line.size < gap < 0.8 * line.size
        and overlap
        > 0.3 * min(last.bbox[2] - last.bbox[0], line.bbox[2] - line.bbox[0])
    )


def _paragraphs(lines: list[Line]) -> list[Block]:
    blocks: list[Block] = []
    for line in lines:
        target = next((b for b in reversed(blocks[-4:]) if _continues(b, line)), None)
        if target is None:
            blocks.append(Block(kind="text", bbox=line.bbox, lines=[line]))
            continue
        target.lines.append(line)
        x0, y0, x1, _ = target.bbox
        target.bbox = (min(x0, line.bbox[0]), y0, max(x1, line.bbox[2]), line.bbox[3])
    return blocks


def _body_size(blocks: list[Block]) -> float:
    sizes = Counter()
    for block in blocks:
        for line in block.lines:
            sizes[line.size] += len(line.text)
    return sizes.most_common(1)[0][0] if sizes else 11.0


def _body_size_of_spans(spans: list[dict]) -> float | None:
    """Return the size most characters on the page are set in (tables included)."""
    sizes = Counter()
    for span in spans:
        sizes[round(span["size"], 1)] += sum(1 for c in span["chars"] if c["c"].strip())
    return sizes.most_common(1)[0][0] if sizes else None


def _page_number_token(text: str, page_number: int) -> str:
    """Replace the page's own number in a footer with {PAGE}."""

    def swap(match: re.Match) -> str:
        value = match.group(0).translate(_PERSIAN_DIGITS)
        return "{PAGE}" if value == str(page_number) else match.group(0)

    return re.sub(r"[0-9۰-۹]+", swap, text)


def _classify(
    block: Block, page_height: float, body: float, top_size: float, page_number: int
) -> ASTNode:
    first = block.lines[0]
    text = " ".join(line.text for line in block.lines)
    style = {
        "font": first.font,
        "font_size": first.size,
        "bold": first.bold,
        "color": first.color,
    }
    if _LEADER.search(text):
        return ASTNode(type=LayoutType.paragraph, text=text, **style)
    if block.bbox[3] < page_height * MARGIN:
        return ASTNode(type=LayoutType.header, text=text, marked=True, **style)
    # A one-line block counts by its middle: a page number whose top pokes
    # just above the line (sadad-table: 2.5 pt) is still the footer. A longer
    # block keeps the top rule, so a body paragraph ending low on the page
    # never becomes footer (a promoted footer is not drawn in the body).
    top = block.bbox[1]
    if len(block.lines) == 1:
        top = (block.bbox[1] + block.bbox[3]) / 2
    if top > page_height * (1 - MARGIN):
        text = _page_number_token(text, page_number)
        return ASTNode(type=LayoutType.footer, text=text, marked=True, **style)
    looks_like_heading = first.size >= HEADING_RATIO * body or (
        first.bold and len(block.lines) == 1 and len(text) <= BOLD_HEADING_MAX_CHARS
    )
    numbered_heading = _NUMBERED.match(first.text) and looks_like_heading
    if first.bullet or (_NUMBERED.match(first.text) and not numbered_heading):
        item = ASTNode(
            type=LayoutType.paragraph,
            text=_NUMBERED.sub("", text),
            ordered=not first.bullet,
            **style,
        )
        return ASTNode(type=LayoutType.list, children=[item], **style)
    if first.size >= TITLE_RATIO * body and first.size >= top_size:
        return ASTNode(type=LayoutType.title, text=text, **style)
    short_bold = (
        first.bold and len(block.lines) == 1 and len(text) <= BOLD_HEADING_MAX_CHARS
    )
    if first.size >= HEADING_RATIO * body or short_bold:
        level = 0 if first.size >= HEADING_RATIO * body * 1.15 else 1
        return ASTNode(type=LayoutType.heading, text=text, level=level, **style)
    return ASTNode(type=LayoutType.paragraph, text=text, **style)


# ── 1b. table nodes ──────────────────────────────────────────────────────


def _row_bands(table: pymupdf.table.Table) -> list[tuple[float, float]]:
    """
    Return the table's real rows, as (top, bottom).

    The table finder can report rows inside other rows (cell shading drawn
    as extra rectangles): one wrapped cell then came out as several rows. A
    row overlapping the one before it by a third of its height is the same row.
    """
    bands: list[tuple[float, float]] = []
    for row in sorted(table.rows, key=lambda r: r.bbox[1]):
        top, bottom = row.bbox[1], row.bbox[3]
        if bands:
            last_top, last_bottom = bands[-1]
            if min(bottom, last_bottom) - top > (bottom - top) / 3:
                bands[-1] = (last_top, max(bottom, last_bottom))
                continue
        bands.append((top, bottom))
    return bands


def _column_edges(table: pymupdf.table.Table) -> list[tuple[float, float]]:
    """Return the columns, as (left, right), from the row with the most cells."""
    fullest = max(table.rows, key=lambda r: sum(c is not None for c in r.cells))
    return sorted((c[0], c[2]) for c in fullest.cells if c is not None)


def _join_continuation_rows(rows: list[list[str]]) -> list[list[str]]:
    """
    Join a row whose first cell is empty to the row above it.

    A long cell wrapping past the row's drawn line comes out as extra rows
    holding only that cell's next lines; they belong to the row above.
    """
    out: list[list[str]] = []
    for row in rows:
        if out and row and not row[0].strip():
            out[-1] = [
                " ".join(p for p in (a, b) if p)
                for a, b in zip(out[-1], row, strict=False)
            ]
        else:
            out.append(list(row))
    return out


def _table_node(table: pymupdf.table.Table, spans: list[dict], rtl: bool) -> ASTNode:
    """
    Build a table node: text per cell, rows as on the page, no empty columns.

    Cells are filled character by character (_spans_in), so text is never
    counted in two cells; columns empty in every row (an artefact of the
    finder) are dropped.
    """
    columns = _column_edges(table)
    rows: list[list[str]] = []
    style: Counter = Counter()
    for top, bottom in _row_bands(table):
        cells = []
        for left, right in columns:
            inside = _spans_in(spans, (left, top, right, bottom))
            for s in inside:
                style[font_name(s["font"]), round(s["size"], 1), is_bold(s)] += 1
            cells.append(
                " ".join(ln.text for ln in _lines(inside, rtl)) if inside else ""
            )
        rows.append(cells)
    keep = [i for i in range(len(columns)) if any(row[i] for row in rows)]
    rows = [[row[i] for i in keep] for row in rows]
    text = "".join("".join(r) for r in rows)
    if sum(is_rtl_char(c) for c in text) * 2 > sum(c.isalpha() for c in text):
        rows = [list(reversed(r)) for r in rows]  # reading order: rightmost first
    rows = _join_continuation_rows(rows)
    font, size, bold = style.most_common(1)[0][0] if style else ("", 0.0, False)
    return ASTNode(
        type=LayoutType.table, rows=rows, font=font, font_size=size, bold=bold
    )


def _spans_in(spans: list[dict], cell: tuple) -> list[dict]:
    """
    Return the parts of spans that fall in one cell, cut by character.

    Word sometimes stores a whole table row as one span; cutting by
    character keeps each cell's text in its cell.
    """
    out = []
    for span in spans:
        chars = [c for c in span["chars"] if _inside(c["bbox"], cell, slack=0.5)]
        if not any(c["c"].strip() for c in chars):
            continue
        boxes = [c["bbox"] for c in chars]
        bbox = (
            min(b[0] for b in boxes),
            min(b[1] for b in boxes),
            max(b[2] for b in boxes),
            max(b[3] for b in boxes),
        )
        out.append({**span, "chars": chars, "bbox": bbox})
    return out


# ── 4. pictures ──────────────────────────────────────────────────────────


def _pictures(page: pymupdf.Page) -> list[tuple[float, float, float, float]]:
    area = page.rect.width * page.rect.height
    boxes = []
    for info in page.get_image_info():
        x0, y0, x1, y1 = info["bbox"]
        if min(x1 - x0, y1 - y0) < _PICTURE_MIN_SIDE:
            continue
        if (x1 - x0) * (y1 - y0) > 0.9 * area:
            continue  # a full-page image is a scan, not a picture in the text
        boxes.append((x0, y0, x1, y1))
    return boxes


def _picture_node(
    page: pymupdf.Page, box: tuple, dpi: int, assets: AssetManager, element_id: str
) -> ASTNode:
    pixmap = page.get_pixmap(clip=pymupdf.Rect(box), dpi=dpi)
    image = (
        Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
        if pixmap.n < 4
        else (
            Image.frombytes(
                "RGBA", (pixmap.width, pixmap.height), pixmap.samples
            ).convert("RGB")
        )
    )
    asset = assets.save_image(image, element_id, asset_type="figure")
    return ASTNode(type=LayoutType.figure, asset_path=asset.path)


def _formula_node(
    page: pymupdf.Page,
    region: FormulaRegion,
    dpi: int,
    assets: AssetManager,
    element_id: str,
) -> ASTNode:
    """Make a formula node holding its picture; the pipeline asks for its LaTeX."""
    x0, y0, x1, y1 = region.bbox
    pad = 2.0
    node = _picture_node(
        page, (x0 - pad, y0 - pad, x1 + pad, y1 + pad), dpi, assets, element_id
    )
    node.type = LayoutType.formula
    node.description = formula_prompt(region)  # read by the pipeline, then cleared
    return node


# Top and bottom bands of the page where small pictures are decoration
# (a logo in the header, a page-number badge) and a table is header/footer.
DECORATION_BAND = 0.10
DECORATION_MAX_WIDTH = 0.4


def _in_margin(box: tuple, page_height: float) -> bool:
    _, y0, _, y1 = box
    top, bottom = page_height * DECORATION_BAND, page_height * (1 - DECORATION_BAND)
    return y1 <= top or y0 >= bottom


def _margin_decoration(box: tuple, rect: pymupdf.Rect) -> bool:
    """
    Tell whether a picture is header/footer decoration, not page content.

    A small picture inside the top or bottom tenth of the page (the owner's
    manual: hexagon logo and page-number badge) would otherwise sit in the
    body as a large picture, pushing the content down.
    """
    narrow = (box[2] - box[0]) < DECORATION_MAX_WIDTH * rect.width
    return narrow and _in_margin(box, rect.height)


def _table_as_chrome(block: Block, page_height: float, page_number: int) -> ASTNode:
    """Turn a table in the top or bottom margin into one header/footer line."""
    cells = [cell for row in block.node.rows for cell in row if cell.strip()]
    text = _page_number_token("  |  ".join(cells), page_number)
    kind = LayoutType.header if block.bbox[1] < page_height / 2 else LayoutType.footer
    return ASTNode(
        type=kind,
        text=text,
        marked=True,
        font=block.node.font,
        font_size=block.node.font_size,
        bold=block.node.bold,
    )


# ── 5. order ─────────────────────────────────────────────────────────────


def _columns(band: list[Block], rtl: bool) -> list[list[Block]]:
    """
    Group a band's blocks into columns by their horizontal extent.

    Blocks whose left-right extents overlap share a column. Columns come in
    reading order: right to left on a Persian page, left to right otherwise.
    """
    columns: list[tuple[float, float, list[Block]]] = []
    for block in sorted(band, key=lambda b: b.bbox[0]):
        x0, _, x1, _ = block.bbox
        if columns and x0 < columns[-1][1] - 2:
            left, right, members = columns[-1]
            columns[-1] = (left, max(right, x1), [*members, block])
        else:
            columns.append((x0, x1, [block]))
    ordered = [members for _, _, members in columns]
    return list(reversed(ordered)) if rtl else ordered


def _side_by_side(columns: list[list[Block]]) -> bool:
    """Tell whether two different columns share a height (real columns, not a stack)."""
    for i, first in enumerate(columns):
        for second in columns[i + 1 :]:
            for a in first:
                for b in second:
                    if min(a.bbox[3], b.bbox[3]) > max(a.bbox[1], b.bbox[1]):
                        return True
    return False


def _reading_order(blocks: list[Block], page_width: float, rtl: bool) -> list[Block]:
    """
    Top to bottom; where blocks sit side by side, column by column.

    The page is cut into bands at every block wider than 60% of the page.
    Inside a band, blocks that sit side by side are read column by column
    (any number of columns; the right one first on a Persian page), each
    column top to bottom. Blocks merely stacked (centred formulas) stay
    top to bottom.
    """
    ordered: list[Block] = []
    band: list[Block] = []

    def flush() -> None:
        columns = _columns(band, rtl)
        if len(columns) > 1 and _side_by_side(columns):
            for column in columns:
                ordered.extend(sorted(column, key=lambda b: b.bbox[1]))
        else:
            ordered.extend(sorted(band, key=lambda b: b.bbox[1]))
        band.clear()

    for block in sorted(blocks, key=lambda b: b.bbox[1]):
        if block.bbox[2] - block.bbox[0] > 0.6 * page_width:
            flush()
            ordered.append(block)
        else:
            band.append(block)
    flush()
    return ordered


# ── the page ─────────────────────────────────────────────────────────────


def read_native_page(
    page: pymupdf.Page, page_number: int, dpi: int, assets: AssetManager, page_id: str
) -> list[ASTNode]:
    """All nodes of one Word-made PDF page, in reading order, boxes in pixels."""
    scale = dpi / 72
    spans = _spans(page)
    tables = _tables(page)
    table_boxes = [tuple(t.bbox) for t in tables]
    body_spans = [
        s for s in spans if not any(_inside(s["bbox"], box) for box in table_boxes)
    ]
    formulas, body_spans = find_formulas(body_spans)

    rtl = is_rtl_line("".join(c["c"] for s in spans for c in s["chars"]))
    text_blocks = _paragraphs(_lines(body_spans, rtl))
    body = _body_size_of_spans(spans) or _body_size(text_blocks)
    top_size = max((b.lines[0].size for b in text_blocks), default=body)
    for block in text_blocks:
        block.node = _classify(block, page.rect.height, body, top_size, page_number)
        if any(line.unreliable for line in block.lines):
            _read_from_picture(block, page, dpi, assets, f"{page_id}_text{id(block)}")
    _add_paragraph_layout(text_blocks, page.rect.width, rtl)
    blocks: list[Block] = list(text_blocks)
    blocks.extend(
        Block(kind="table", bbox=tuple(t.bbox), node=_table_node(t, spans, rtl))
        for t in tables
    )
    blocks.extend(
        Block(
            kind="formula",
            bbox=region.bbox,
            node=_formula_node(page, region, dpi, assets, f"{page_id}_formula{i}"),
        )
        for i, region in enumerate(formulas)
    )
    for index, box in enumerate(_pictures(page)):
        if _margin_decoration(box, page.rect):
            continue
        node = _picture_node(page, box, dpi, assets, f"{page_id}_native{index}")
        blocks.append(Block(kind="picture", bbox=box, node=node))
    for block in blocks:
        if block.kind == "table" and _in_margin(block.bbox, page.rect.height):
            block.node = _table_as_chrome(block, page.rect.height, page_number)

    nodes = []
    for block in _reading_order(blocks, page.rect.width, rtl):
        node = block.node
        node.bbox = tuple(v * scale for v in block.bbox)
        node.page_number = page_number
        nodes.append(node)
    return _merge_list_items(nodes)


JUSTIFY_TOLERANCE_PT = 1.5


def _add_paragraph_layout(blocks: list[Block], page_width: float, rtl: bool) -> None:
    """
    Give each paragraph node its alignment and line spacing, read from its lines.

    The flowing Word file uses them (renderers/docx.py) so it lays out like
    the source without text boxes. The body area is where the page's body
    paragraphs reach, left and right; header and footer lines are left out.
    """
    body = [
        b
        for b in blocks
        if b.node is not None
        and b.node.type not in (LayoutType.header, LayoutType.footer)
    ]
    if not body:
        return
    area = (min(b.bbox[0] for b in body), max(b.bbox[2] for b in body))
    tolerance = max(3.0, 0.015 * page_width)
    for block in body:
        if contents_line(block.node.text):
            # A contents line: the renderer makes its dots one tab to the far
            # edge, so it starts on its own reading side.
            block.node.align = "right" if is_rtl_line(block.node.text) else "left"
        else:
            block.node.align = _alignment(block, area, tolerance, rtl)
        block.node.line_pitch_pt = _line_pitch(block.lines)


def _alignment(
    block: Block, area: tuple[float, float], tolerance: float, rtl: bool
) -> str:
    """
    Tell how a paragraph's lines sit: justify, center, right or left.

    Several lines: by their edges. One line: by where it sits in the page's
    body area.
    """
    if len(block.lines) > 1:
        return _lines_alignment(block, tolerance, rtl)
    x0, _, x1, _ = block.bbox
    left, right = area
    touches_left = abs(x0 - left) <= tolerance
    touches_right = abs(x1 - right) <= tolerance
    centred = abs((x0 + x1) / 2 - (left + right) / 2) <= tolerance
    if touches_left and touches_right:
        return "justify"
    if centred and not (touches_left or touches_right):
        return "center"
    if touches_right != touches_left:
        return "right" if touches_right else "left"
    return "right" if rtl else "left"


def _lines_alignment(block: Block, tolerance: float, rtl: bool) -> str:
    """
    Alignment of a paragraph of several lines, from where its lines start and end.

    At least two lines before the last end exactly at both edges: justified
    (ragged lines only roughly reach an edge, so that test is tighter). With
    two lines the box is the wider line itself, which proves nothing, so a
    two-line paragraph is judged by its edges and centres only.
    """
    lines = block.lines
    x0, _, x1, _ = block.bbox
    starts = [abs(ln.bbox[0] - x0) for ln in lines]
    ends = [abs(ln.bbox[2] - x1) for ln in lines]
    if (
        len(lines) >= 3
        and all(s <= JUSTIFY_TOLERANCE_PT for s in starts[:-1])
        and all(e <= JUSTIFY_TOLERANCE_PT for e in ends[:-1])
    ):
        return "justify"
    same_start = all(s <= tolerance for s in starts)
    same_end = all(e <= tolerance for e in ends)
    if same_end != same_start:
        return "right" if same_end else "left"
    centres = [(ln.bbox[0] + ln.bbox[2]) / 2 for ln in lines]
    if max(centres) - min(centres) <= 2 * tolerance:
        return "center"
    return "right" if rtl else "left"


def _line_pitch(lines: list[Line]) -> float:
    """Distance from one line's top to the next, in points; one line: its height."""
    tops = sorted(ln.bbox[1] for ln in lines)
    steps = sorted(b - a for a, b in pairwise(tops) if b - a > 1)
    if steps:
        return round(steps[len(steps) // 2], 1)
    _, y0, _, y1 = lines[0].bbox
    return round(y1 - y0, 1)


def _merge_list_items(nodes: list[ASTNode]) -> list[ASTNode]:
    """Consecutive one-item lists become one list."""
    out: list[ASTNode] = []
    for node in nodes:
        if node.type == LayoutType.list and out and out[-1].type == LayoutType.list:
            out[-1].children.extend(node.children)
            a, b = out[-1].bbox, node.bbox
            out[-1].bbox = (
                min(a[0], b[0]),
                min(a[1], b[1]),
                max(a[2], b[2]),
                max(a[3], b[3]),
            )
        else:
            out.append(node)
    return out


# Share of pages with real text from which a PDF is rebuilt natively. A Word
# file with a picture cover or a scanned appendix page still qualifies; its
# pages without text are read from their picture (owner's 117-page manual:
# 116 of 117 pages, the cover a picture; 2026-10-31).
NATIVE_SHARE = 0.8


def is_word_made_pdf(pdf_bytes: bytes) -> bool:
    """Tell whether most pages of a PDF hold real text (a Word-made file)."""
    try:
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
            if doc.page_count == 0:
                return False
            native = sum(1 for page in doc if is_native_page(page))
            return native >= NATIVE_SHARE * doc.page_count
    except Exception:
        return False


def _type3_share(page: pymupdf.Page) -> float:
    """
    Share of the page's characters set in Type3 fonts.

    Design tools (Canva, Keynote exports) draw each glyph as its own Type3
    shape; the stored text is broken into letters and cannot be rebuilt.
    """
    total = type3 = 0
    for block in page.get_text("dict")["blocks"]:
        for line in block.get("lines", []):
            for span in line["spans"]:
                count = len(span["text"].strip())
                total += count
                if span["font"].startswith("Type3"):
                    type3 += count
    return type3 / total if total else 0.0


def is_native_page(page: pymupdf.Page) -> bool:
    """
    Tell whether the page's text is real text, not a scan.

    A scan has no text, or invisible OCR text under one full-page image;
    a Word-made page has visible text and no image covering the page.
    """
    text = page.get_text("text").strip()
    if len(text) < 20:
        return False
    if _type3_share(page) > 0.2:
        return False  # design-tool glyph fonts: their text cannot be read back
    if page.rect.width > page.rect.height:
        # A landscape page is a slide or poster: cards, badges and drawn
        # timelines that a flowing Word page cannot hold (the owner's slide
        # lost its layout this way, 2026-10-30). It goes the usual way.
        return False
    area = page.rect.width * page.rect.height
    covered = any(
        (i["bbox"][2] - i["bbox"][0]) * (i["bbox"][3] - i["bbox"][1]) > 0.9 * area
        for i in page.get_image_info()
    )
    return not covered

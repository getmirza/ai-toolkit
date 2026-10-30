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

import pymupdf
from PIL import Image

from ..assets import AssetManager
from ..ast import ASTNode
from ..layout import LayoutType
from .formulas import FormulaRegion, find_formulas, formula_prompt
from .text import font_name, is_bold, is_rtl_char, is_rtl_line, line_text

# Share of the page height that counts as top/bottom margin (header/footer).
MARGIN = 0.07
# Size against the body size from which a paragraph is a title / a heading.
TITLE_RATIO = 1.35
HEADING_RATIO = 1.12
# A bold body-size paragraph this short, on one line, is a heading.
BOLD_HEADING_MAX_CHARS = 80
_BULLETS = "•●▪◦‣·-–"
_NUMBERED = re.compile(r"^[\(]?[0-9۰-۹]{1,3}[\.\)\-]\s+")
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
        bullet=first is not None and (first in _BULLETS or "" <= first <= ""),
    )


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
    style = {"font": first.font, "font_size": first.size, "bold": first.bold}
    if block.bbox[3] < page_height * MARGIN:
        return ASTNode(type=LayoutType.header, text=text, marked=True, **style)
    if block.bbox[1] > page_height * (1 - MARGIN):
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


def _table_node(table: pymupdf.table.Table, spans: list[dict], rtl: bool) -> ASTNode:
    rows: list[list[str]] = []
    style: Counter = Counter()
    for row in table.rows:
        cells = []
        for cell in row.cells:
            if cell is None:  # covered by a merged cell
                cells.append("")
                continue
            inside = _spans_in(spans, cell)
            for s in inside:
                style[font_name(s["font"]), round(s["size"], 1), is_bold(s)] += 1
            cells.append(
                " ".join(line.text for line in _lines(inside, rtl)) if inside else ""
            )
        rows.append(cells)
    text = "".join("".join(r) for r in rows)
    if sum(is_rtl_char(c) for c in text) * 2 > sum(c.isalpha() for c in text):
        rows = [
            list(reversed(r)) for r in rows
        ]  # reading order: rightmost column first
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


# ── 5. order ─────────────────────────────────────────────────────────────


def _reading_order(blocks: list[Block], page_width: float, rtl: bool) -> list[Block]:
    """
    Top to bottom; where narrow blocks sit side by side, column by column.

    The page is cut into bands at every block wider than 60% of the page.
    Inside a band, blocks are read column by column (right column first on a
    Persian page), each column top to bottom.
    """
    ordered: list[Block] = []
    band: list[Block] = []

    def flush() -> None:
        middle = page_width / 2
        first_side = (
            [b for b in band if (b.bbox[0] + b.bbox[2]) / 2 >= middle]
            if rtl
            else [b for b in band if (b.bbox[0] + b.bbox[2]) / 2 < middle]
        )
        second_side = [b for b in band if b not in first_side]
        side_by_side = any(
            min(a.bbox[3], b.bbox[3]) > max(a.bbox[1], b.bbox[1])
            for a in first_side
            for b in second_side
        )
        two_columns = side_by_side and (
            first_side
            and second_side
            and all(b.bbox[2] - b.bbox[0] < 0.55 * page_width for b in band)
        )
        if two_columns:
            ordered.extend(sorted(first_side, key=lambda b: b.bbox[1]))
            ordered.extend(sorted(second_side, key=lambda b: b.bbox[1]))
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
        node = _picture_node(page, box, dpi, assets, f"{page_id}_native{index}")
        blocks.append(Block(kind="picture", bbox=box, node=node))

    nodes = []
    for block in _reading_order(blocks, page.rect.width, rtl):
        node = block.node
        node.bbox = tuple(v * scale for v in block.bbox)
        node.page_number = page_number
        nodes.append(node)
    return _merge_list_items(nodes)


def _merge_list_items(nodes: list[ASTNode]) -> list[ASTNode]:
    """Consecutive one-item lists become one list."""
    out: list[ASTNode] = []
    for node in nodes:
        if node.type == LayoutType.list and out and out[-1].type == LayoutType.list:
            out[-1].children.extend(node.children)
        else:
            out.append(node)
    return out


def is_word_made_pdf(pdf_bytes: bytes) -> bool:
    """Tell whether every page of a PDF holds real text (none is a scan)."""
    try:
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as doc:
            return doc.page_count > 0 and all(is_native_page(page) for page in doc)
    except Exception:
        return False


def is_native_page(page: pymupdf.Page) -> bool:
    """
    Tell whether the page's text is real text, not a scan.

    A scan has no text, or invisible OCR text under one full-page image;
    a Word-made page has visible text and no image covering the page.
    """
    text = page.get_text("text").strip()
    if len(text) < 20:
        return False
    area = page.rect.width * page.rect.height
    covered = any(
        (i["bbox"][2] - i["bbox"][0]) * (i["bbox"][3] - i["bbox"][1]) > 0.9 * area
        for i in page.get_image_info()
    )
    return not covered

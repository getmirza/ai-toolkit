"""
Word Renderer — absolute layout, one floating text box per element.

The flow-based renderer (``docx.py``) lays elements out one after another
like normal typing, which reads fine but bears no visual resemblance to the
source page (no side-by-side boxes, no elements sitting where they actually
were). This renderer instead places every element in a VML floating text
box positioned at its real source-page bbox, so the output actually looks
like the original document.

VML (not the more modern DrawingML) is used deliberately: it has much wider
compatibility across Word and LibreOffice for simple absolutely-positioned
text boxes, and was verified end-to-end (RTL text, real tables, real OMML
formulas, real images, correct per-page position reset across page breaks)
by rendering prototypes through LibreOffice headless before writing this.

Trade-off accepted by the user: editing is less fluid (each box is a
separate floating shape, not one continuous flow), and decorative page
chrome (borders, background shapes) is not reconstructed — only the actual
detected content elements (text/table/formula/image) are positioned.
"""

from __future__ import annotations

import logging
import unicodedata
from dataclasses import replace
from io import BytesIO
from pathlib import Path
from typing import TypedDict

import docx
from docx.document import Document
from docx.oxml import parse_xml
from docx.oxml.ns import nsdecls
from docx.shared import Inches

from apps.ocr.docx_types import OxmlNode

from ..ast import ASTNode, DocumentAST, PageAST, TextLine
from ..latex_omml import LatexConversionError, latex_to_omml
from ..layout import LayoutType
from ..native.text import is_rtl_line
from .docx import (
    FONT_MATH,
    _collect_header_footer,
    _resolve_fonts,
    _resolve_margin,
    _resolve_page_size,
    _set_section_footer,
    _set_section_header,
)

logger = logging.getLogger(__name__)

_VML_NS = 'xmlns:v="urn:schemas-microsoft-com:vml"'
_O_NS = 'xmlns:o="urn:schemas-microsoft-com:office:office"'
_R_NS = 'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships"'
_M_NS = 'xmlns:m="http://schemas.openxmlformats.org/officeDocument/2006/math"'

_SHAPE_TYPE_XML = (
    '<v:shapetype id="_x0000_t202_di" coordsize="21600,21600" o:spt="202" '
    'path="m,l,21600r21600,l21600,xe"/>'
)

# Minimum box size so near-zero-height/width bboxes (bad detections) still
# render something visible instead of a collapsed, invisible shape.
MIN_BOX_WIDTH_IN = 0.3
MIN_BOX_HEIGHT_IN = 0.15


def render_docx_absolute(ast: DocumentAST, pdf_data: bytes | None = None) -> BytesIO:
    """
    Render DocumentAST to .docx with every element absolutely positioned.

    at its source-page bbox, reconstructing the original page layout.
    """
    font_cs, font_latin = _resolve_fonts(pdf_data)
    page_width_in, page_height_in = _resolve_page_size(ast)
    margin_in = _resolve_margin(page_width_in)

    doc: Document = docx.Document()
    _setup_minimal_style(doc, font_cs, font_latin)
    for section in doc.sections:
        section.page_width = Inches(page_width_in)
        section.page_height = Inches(page_height_in)
        section.top_margin = Inches(margin_in)
        section.bottom_margin = Inches(margin_in)
        section.left_margin = Inches(margin_in)
        section.right_margin = Inches(margin_in)

    if ast.title:
        doc.core_properties.title = ast.title

    header_text, footer_text = _collect_header_footer(_without_placed_chrome(ast))
    if header_text:
        _set_section_header(doc, header_text)
    if footer_text:
        _set_section_footer(doc, footer_text)

    _add_pages(
        doc,
        ast,
        font_cs,
        font_latin,
        header_promoted=bool(header_text),
        footer_promoted=bool(footer_text),
    )

    buf = BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf


def _placed(node: ASTNode) -> bool:
    """Tell whether a header/footer keeps its place (its source lines are known)."""
    return node.type in (LayoutType.header, LayoutType.footer) and bool(node.lines)


def _without_placed_chrome(ast: DocumentAST) -> DocumentAST:
    """Return the document minus placed headers/footers, for Word's own ones."""
    pages = [
        replace(page, nodes=[n for n in page.nodes if not _placed(n)])
        for page in ast.pages
    ]
    return replace(ast, pages=pages)


def _add_pages(
    doc: Document,
    ast: DocumentAST,
    font_cs: str,
    font_latin: str,
    *,
    header_promoted: bool,
    footer_promoted: bool,
) -> None:
    """Add each page as one paragraph of boxes, a page break between pages."""
    body = doc.element.body

    def add(element: OxmlNode) -> None:
        # The section settings must stay the body's last child.
        if body.sectPr is not None:
            body.sectPr.addprevious(element)
        else:
            body.append(element)

    shapetype_done = False
    prev_page = 0
    for page in ast.pages:
        if prev_page > 0 and page.page_number > prev_page:
            add(_page_break_xml())
        boxes = _page_boxes(
            doc,
            page,
            font_cs,
            font_latin,
            header_promoted=header_promoted,
            footer_promoted=footer_promoted,
        )
        if boxes:
            if not shapetype_done:
                boxes[0] = boxes[0].replace("<w:pict>", f"<w:pict>{_SHAPE_TYPE_XML}", 1)
                shapetype_done = True
            add(_anchor_xml(boxes))
        prev_page = page.page_number


def _setup_minimal_style(doc: Document, font_cs: str, font_latin: str) -> None:
    """
    Set the document's base font; per-box formatting is applied inline.

    since each box is independent XML, not a shared paragraph style.
    """
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn

    style = doc.styles["Normal"]
    rpr = style.element.get_or_add_rPr()
    rfonts = OxmlElement("w:rFonts")
    rfonts.set(qn("w:ascii"), font_latin)
    rfonts.set(qn("w:hAnsi"), font_latin)
    rfonts.set(qn("w:cs"), font_cs)
    rpr.append(rfonts)


def _page_break_xml() -> OxmlNode:
    return parse_xml(f'<w:p {nsdecls("w")}><w:r><w:br w:type="page"/></w:r></w:p>')


def _anchor_xml(boxes: list[str]) -> OxmlNode:
    """
    One paragraph holding all of a page's boxes.

    A paragraph per box takes a line each in the page flow; a page with many
    boxes then spills onto the next pages and takes its boxes along (a
    one-page source came out as five, 2026-11-01).
    """
    return parse_xml(
        f"<w:p {nsdecls('w')} {_VML_NS} {_O_NS} {_R_NS} {_M_NS}>"
        '<w:pPr><w:spacing w:before="0" w:after="0" w:line="20" '
        'w:lineRule="exact"/></w:pPr>'
        f"{''.join(boxes)}</w:p>"
    )


def _page_boxes(
    doc: Document,
    page: PageAST,
    font_cs: str,
    font_latin: str,
    *,
    header_promoted: bool = True,
    footer_promoted: bool = True,
) -> list[str]:
    """Every box of one page, each a run for the page's one paragraph."""
    boxes: list[str] = []
    for node in page.nodes:
        if not _placed(node):
            if node.type == LayoutType.header and header_promoted:
                continue  # promoted to real Word header, see _collect_header_footer
            if node.type == LayoutType.footer and footer_promoted:
                continue  # promoted to real Word footer, see _collect_header_footer
        boxes.extend(_node_boxes(doc, node, page, font_cs, font_latin))
    return boxes


def _bbox_to_inches(
    bbox: tuple[float, float, float, float], page: PageAST
) -> tuple[float, float, float, float]:
    dpi = page.page_dpi or 300.0
    x1, y1, x2, y2 = bbox
    left = x1 / dpi
    top = y1 / dpi
    width = max(MIN_BOX_WIDTH_IN, (x2 - x1) / dpi)
    height = max(MIN_BOX_HEIGHT_IN, (y2 - y1) / dpi)
    return left, top, width, height


def _node_boxes(
    doc: Document, node: ASTNode, page: PageAST, font_cs: str, font_latin: str
) -> list[str]:
    """
    Return the boxes of one node.

    A node whose source said its printed lines (a Word-made PDF) gets a box
    per line, at the line's place, in its font, size and direction: with a
    perfect reading this keeps 84% of the words in place against 31% for a
    box per paragraph (benchmarks/recon/ceiling.py).
    """
    if node.type in (LayoutType.figure, LayoutType.chart):
        box = _image_shape_xml(doc, node, page)
        return [box] if box else []
    if node.lines and node.type in _LINE_TYPES:
        return [_line_box(line, page, font_cs, font_latin) for line in node.lines]
    if node.lines and node.type == LayoutType.table:
        # Drawn cell by cell: the grid, then each cell's lines in place.
        cells = [_cell_rect_xml(box, page) for box in node.cell_boxes]
        texts = [_line_box(line, page, font_cs, font_latin) for line in node.lines]
        return cells + texts

    width_in, height_in = _bbox_to_inches(node.bbox, page)[2:]
    inner = _node_inner_xml(node, font_cs, font_latin, width_in, height_in)
    if inner is None:
        return []
    return [_textbox_shape_xml(node.bbox, page, inner)]


def _line_box(line: TextLine, page: PageAST, font_cs: str, font_latin: str) -> str:
    """One source line, unwrapped, at its own place and in its own style."""
    height_in = _bbox_to_inches(line.bbox, page)[3]
    paragraph = _paragraph_xml(
        line.text,
        bold=line.bold,
        size_pt=line.size,
        font_cs=line.font or font_cs,
        font_latin=line.font or font_latin,
        color=line.color,
        line_pt=height_in * 72,
    )
    return _textbox_shape_xml(line.bbox, page, paragraph, one_line=True)


class SimpleParagraphKwargs(TypedDict, total=False):
    """Optional bold/size overrides for simple absolutely-positioned paragraphs."""

    bold: bool
    size_pt: int


# Node types rendered as a plain paragraph box, keyed to the bold/size_pt
# overrides that distinguish them -- LayoutType.header/footer are only
# reached here when not promoted to a real section header/footer (see
# _page_boxes); page-specific text still needs a box.
_SIMPLE_PARAGRAPH_KWARGS: dict[LayoutType, SimpleParagraphKwargs] = {
    LayoutType.title: {"bold": True, "size_pt": 16},
    LayoutType.heading: {"bold": True, "size_pt": 13},
    LayoutType.paragraph: {},
    LayoutType.reference: {},
    LayoutType.header: {},
    LayoutType.footer: {},
    LayoutType.table_caption: {"size_pt": 9},
    LayoutType.table_footnote: {"size_pt": 9},
    LayoutType.figure_caption: {"size_pt": 9},
    LayoutType.unknown: {},
}
# Node types whose source lines, when known, each get their own box.
_LINE_TYPES = {*_SIMPLE_PARAGRAPH_KWARGS, LayoutType.list}


def _node_inner_xml(
    node: ASTNode, font_cs: str, font_latin: str, width_in: float, height_in: float
) -> str | None:
    if node.type in _SIMPLE_PARAGRAPH_KWARGS:
        style = _SIMPLE_PARAGRAPH_KWARGS[node.type]
        return _paragraph_xml(
            node.text,
            bold=node.bold or style.get("bold", False),
            # The source's own size is kept as is; a guessed one may shrink.
            size_pt=node.font_size or style.get("size_pt", 11),
            autofit=not node.font_size,
            font_cs=node.font or font_cs,
            font_latin=node.font or font_latin,
            color=node.color,
            width_in=width_in,
            height_in=height_in,
        )
    if node.type == LayoutType.list:
        items = node.children or [node]
        per_item_height = height_in / max(1, len(items))
        return "".join(
            _paragraph_xml(
                f"• {c.text}",
                font_cs=font_cs,
                font_latin=font_latin,
                width_in=width_in,
                height_in=per_item_height,
            )
            for c in items
        )
    if node.type == LayoutType.table:
        return _table_xml(node)
    if node.type == LayoutType.formula:
        return _formula_xml(node.latex, font_cs, font_latin)
    if node.type == LayoutType.code:
        return _paragraph_xml(
            node.text,
            font_latin="Courier New",
            font_cs="Courier New",
            size_pt=9,
            width_in=width_in,
            height_in=height_in,
        )
    return None


def _escape(text: str) -> str:
    return (text or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


_LANG_XML = '<w:lang w:val="fa-IR" w:bidi="fa-IR"/>'

_CHAR_WIDTH_FACTOR = 0.50  # rough avg glyph width ≈ factor * size(pt) / 72in
_LINE_HEIGHT_FACTOR = 1.25  # rough line height ≈ factor * size(pt) / 72in
MIN_AUTOFIT_SIZE_PT = 6


def _autofit_size_pt(
    text: str, width_in: float, height_in: float, base_size_pt: int
) -> int:
    """
    Shrink the font size so wrapped text is more likely to fit inside its.

    box height, reducing (not fully eliminating — this is a rough
    proportional-font estimate, not real text layout) overlap with
    neighboring boxes positioned right below/beside it.
    """
    if not text or width_in <= 0 or height_in <= 0:
        return base_size_pt
    for size in range(base_size_pt, MIN_AUTOFIT_SIZE_PT - 1, -1):
        char_width_in = _CHAR_WIDTH_FACTOR * size / 72
        line_height_in = _LINE_HEIGHT_FACTOR * size / 72
        chars_per_line = max(1, int(width_in / char_width_in))
        lines_needed = max(1, -(-len(text) // chars_per_line))  # ceil div
        if lines_needed * line_height_in <= height_in:
            return size
    return MIN_AUTOFIT_SIZE_PT


def _is_rtl(text: str) -> bool:
    """Right to left when Persian letters lead; text with no letters too."""
    if not any(unicodedata.bidirectional(ch) in ("L", "R", "AL") for ch in text):
        return True
    return is_rtl_line(text)


def _paragraph_xml(
    text: str,
    *,
    bold: bool = False,
    size_pt: float = 11,
    font_cs: str = "",
    font_latin: str = "",
    width_in: float = 0.0,
    height_in: float = 0.0,
    autofit: bool = True,
    color: str = "",
    line_pt: float | None = None,
) -> str:
    if autofit and width_in and height_in:
        size_pt = _autofit_size_pt(text, width_in, height_in, round(size_pt))
    half_points = round(size_pt * 2)
    rfonts = ""
    if font_cs or font_latin:
        rfonts = (
            f'<w:rFonts w:ascii="{font_latin}" w:hAnsi="{font_latin}" '
            f'w:cs="{font_cs}"/>'
        )
    bold_xml = "<w:b/><w:bCs/>" if bold else ""
    # No <w:rtl/> on the run — tested both ways via LibreOffice rendering and
    # it made no visible difference to the bidi-wrap ordering bug. The actual
    # fix is <w:lang w:val="fa-IR" w:bidi="fa-IR"/> on both pPr and rPr: it
    # tells the bidi algorithm the paragraph's/run's proofing language is
    # RTL, which resolves mixed Persian/English word ordering correctly on
    # wrap (verified word-by-word via PyMuPDF word positions after LibreOffice
    # render — matches hawzeh-tts's known-good docx_lang.py approach).
    # English text reads left to right from the left edge; forcing it right
    # moved every English word (test-en: 24% in place against 79%).
    rtl = _is_rtl(text)
    side = '<w:bidi/><w:jc w:val="right"/>' if rtl else '<w:jc w:val="left"/>'
    lang = _LANG_XML if rtl else ""
    spacing = (
        f'<w:spacing w:before="0" w:after="0" w:line="{round(line_pt * 20)}" '
        'w:lineRule="exact"/>'
        if line_pt
        else ""
    )
    color_xml = f'<w:color w:val="{color}"/>' if color else ""
    return (
        f"<w:p><w:pPr>{side}{spacing}{lang}</w:pPr>"
        f'<w:r><w:rPr>{rfonts}{bold_xml}{color_xml}<w:sz w:val="{half_points}"/>'
        f'<w:szCs w:val="{half_points}"/>{lang}</w:rPr>'
        f'<w:t xml:space="preserve">{_escape(text)}</w:t></w:r></w:p>'
    )


def _table_xml(node: ASTNode) -> str:
    if not node.rows:
        return ""
    cols = max(len(r) for r in node.rows)
    grid = "".join("<w:gridCol/>" for _ in range(cols))
    rows_xml = []
    for row in node.rows:
        cells = []
        for ci in range(cols):
            text = _escape(str(row[ci])) if ci < len(row) else ""
            cells.append(
                "<w:tc><w:tcPr><w:tcBorders>"
                '<w:top w:val="single" w:sz="4" w:color="999999"/>'
                '<w:bottom w:val="single" w:sz="4" w:color="999999"/>'
                '<w:left w:val="single" w:sz="4" w:color="999999"/>'
                '<w:right w:val="single" w:sz="4" w:color="999999"/>'
                "</w:tcBorders></w:tcPr>"
                f'<w:p><w:pPr><w:bidi/><w:jc w:val="right"/>{_LANG_XML}</w:pPr>'
                f'<w:r><w:rPr><w:sz w:val="18"/>{_LANG_XML}</w:rPr>'
                f'<w:t xml:space="preserve">{text}</w:t></w:r></w:p></w:tc>'
            )
        rows_xml.append(f"<w:tr>{''.join(cells)}</w:tr>")
    return (
        '<w:tbl><w:tblPr><w:tblW w:w="0" w:type="auto"/></w:tblPr>'
        f"<w:tblGrid>{grid}</w:tblGrid>{''.join(rows_xml)}</w:tbl>"
    )


def _formula_xml(latex: str, font_cs: str, font_latin: str) -> str:
    try:
        omath = latex_to_omml(latex)
    except LatexConversionError:
        logger.warning(
            "Formula LaTeX->OMML conversion failed, using text fallback: %r", latex
        )
        rfonts = f'<w:rFonts w:ascii="{FONT_MATH}" w:hAnsi="{FONT_MATH}"/>'
        return (
            '<w:p><w:pPr><w:jc w:val="center"/></w:pPr>'
            f"<w:r><w:rPr>{rfonts}<w:i/></w:rPr>"
            f'<w:t xml:space="preserve">{_escape(latex)}</w:t></w:r></w:p>'
        )
    else:
        return f'<w:p><w:pPr><w:jc w:val="center"/></w:pPr>{omath}</w:p>'


def _textbox_shape_xml(
    bbox: tuple[float, float, float, float],
    page: PageAST,
    inner_xml: str,
    *,
    one_line: bool = False,
) -> str:
    """
    Return a floating text box at a page position, as a run.

    ``one_line``: a source line in a box of its exact size, never wrapped,
    no padding; otherwise the box may grow to fit its text.
    """
    left, top, width, height = _bbox_to_inches(bbox, page)
    if one_line:
        no_wrap, textbox = "mso-wrap-style:none;", '<v:textbox inset="0,0,0,0">'
    else:
        no_wrap = ""
        textbox = '<v:textbox style="mso-fit-shape-to-text:t" inset="1pt,1pt,1pt,1pt">'
    return (
        "<w:r><w:pict>"
        f'<v:shape type="#_x0000_t202_di" style="position:absolute;'
        f"left:{left:.3f}in;top:{top:.3f}in;width:{width:.3f}in;height:{height:.3f}in;"
        f"{no_wrap}"
        'mso-position-horizontal-relative:page;mso-position-vertical-relative:page" '
        'filled="f" stroked="f">'
        f"{textbox}<w:txbxContent>{inner_xml}</w:txbxContent>"
        "</v:textbox></v:shape></w:pict></w:r>"
    )


def _cell_rect_xml(box: tuple[float, float, float, float], page: PageAST) -> str:
    """Return one table cell's border, a thin unfilled rectangle, as a run."""
    dpi = page.page_dpi or 300.0
    x0, y0, x1, y1 = (v / dpi for v in box)
    return (
        "<w:r><w:pict>"
        f'<v:rect style="position:absolute;left:{x0:.3f}in;top:{y0:.3f}in;'
        f"width:{x1 - x0:.3f}in;height:{y1 - y0:.3f}in;"
        'mso-position-horizontal-relative:page;mso-position-vertical-relative:page" '
        'filled="f" strokecolor="#999999" strokeweight="0.5pt"/>'
        "</w:pict></w:r>"
    )


def _image_shape_xml(doc: Document, node: ASTNode, page: PageAST) -> str | None:
    asset_path = node.asset_path
    if not asset_path or not Path(asset_path).exists():
        return None
    try:
        with open(asset_path, "rb") as f:
            rid, _image = doc.part.get_or_add_image(BytesIO(f.read()))
    except Exception:
        logger.exception("Failed to embed image %s", asset_path)
        return None

    left, top, width, height = _bbox_to_inches(node.bbox, page)
    return (
        "<w:r><w:pict>"
        f'<v:shape style="position:absolute;left:{left:.3f}in;top:{top:.3f}in;'
        f"width:{width:.3f}in;height:{height:.3f}in;"
        'mso-position-horizontal-relative:page;mso-position-vertical-relative:page" '
        'filled="f" stroked="f">'
        f'<v:imagedata r:id="{rid}" o:title=""/>'
        "</v:shape></w:pict></w:r>"
    )

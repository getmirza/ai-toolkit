"""
Layout Word ("visual" mode): every source line sits where it was, in its style.

The round trip (benchmarks/recon/ceiling.py, 2026-11-01) showed that with a
perfect reading a box per source line keeps 84% of the words in place, while
this renderer kept 31%: fixed font sizes, one font, everything right-aligned.
"""

import re
from io import BytesIO

import pymupdf
import pytest
from docx import Document as WordDocument
from docx.oxml.ns import qn

from apps.ocr.document_intelligence.ast import ASTNode, DocumentAST, PageAST, TextLine
from apps.ocr.document_intelligence.layout import LayoutType
from apps.ocr.document_intelligence.renderers.docx_absolute import render_docx_absolute


def _xml(*pages: PageAST) -> str:
    buf = render_docx_absolute(DocumentAST(pages=list(pages)))
    buf.seek(0)
    return WordDocument(BytesIO(buf.read())).element.xml


def _page(nodes: list[ASTNode], number: int = 1) -> PageAST:
    # 72 dpi: pixels are points, so 72 px = 1 inch
    return PageAST(
        page_number=number, nodes=nodes, page_width=595, page_height=842, page_dpi=72
    )


def _shapes(xml: str) -> list[str]:
    return re.findall(r"<v:shape [^>]*>.*?</v:shape>", xml, flags=re.S)


@pytest.mark.unit
def test_each_source_line_is_a_box_at_its_place_in_its_style() -> None:
    node = ASTNode(
        type=LayoutType.paragraph,
        text="خط اول خط دوم",
        bbox=(100, 72, 500, 110),
        lines=[
            TextLine("خط اول", (144, 72, 500, 90), "B Nazanin", 12.5, bold=True),
            TextLine("خط دوم", (300, 92, 500, 110), "B Nazanin", 12.5),
        ],
    )
    shapes = _shapes(_xml(_page([node])))

    assert len(shapes) == 2
    first, second = shapes
    assert "left:2.000in;top:1.000in" in first
    assert 'inset="0,0,0,0"' in first
    assert "mso-fit-shape-to-text:t" in first  # too wide: wraps, never cut
    assert 'w:cs="B Nazanin"' in first
    assert '<w:sz w:val="25"/>' in first
    assert "<w:b/>" in first
    assert "خط اول" in first
    assert "<w:b/>" not in second
    assert "خط دوم" in second


@pytest.mark.unit
def test_english_line_is_left_aligned_and_persian_right() -> None:
    node = ASTNode(
        type=LayoutType.paragraph,
        bbox=(72, 72, 500, 110),
        lines=[
            TextLine("Annual report", (72, 72, 300, 90), "Arial", 11),
            TextLine("گزارش سالانه", (300, 92, 500, 110), "B Zar", 11),
        ],
    )
    english, persian = _shapes(_xml(_page([node])))

    assert '<w:jc w:val="left"/>' in english
    assert "<w:bidi/>" not in english
    assert '<w:jc w:val="right"/>' in persian
    assert "<w:bidi/>" in persian


@pytest.mark.unit
def test_all_boxes_of_a_page_share_one_paragraph() -> None:
    """A paragraph per box fills a full page with empty lines and spills."""
    nodes = [
        ASTNode(
            type=LayoutType.paragraph,
            text=f"line {i}",
            bbox=(72, 20 * i, 300, 20 * i + 15),
        )
        for i in range(40)
    ]
    buf = render_docx_absolute(DocumentAST(pages=[_page(nodes, 1), _page(nodes, 2)]))
    body = WordDocument(buf).element.body
    shape = "{urn:schemas-microsoft-com:vml}shape"
    anchors = [
        p for p in body.iterchildren(qn("w:p")) if next(p.iter(shape), None) is not None
    ]

    assert len(_shapes(body.xml)) == 80
    assert len(anchors) == 2


@pytest.mark.unit
def test_box_without_lines_keeps_its_font_size_and_side() -> None:
    node = ASTNode(
        type=LayoutType.paragraph,
        text="Revenue grew this year.",
        bbox=(72, 72, 400, 100),
        font="Calibri",
        font_size=14,
    )
    (shape,) = _shapes(_xml(_page([node])))

    assert '<w:jc w:val="left"/>' in shape
    assert "<w:bidi/>" not in shape
    assert 'w:ascii="Calibri"' in shape
    assert '<w:sz w:val="28"/>' in shape


def _word_like_page() -> pymupdf.Document:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((60, 110), "Annual Report", fontsize=20, fontname="hebo")
    page.insert_text((60, 150), "Revenue grew by 14.2 percent this year.", fontsize=11)
    page.insert_text((60, 164), "Costs stayed where they were last year.", fontsize=11)
    return doc


@pytest.mark.unit
def test_native_page_keeps_each_line_with_its_box_in_pixels(tmp_path) -> None:
    from apps.ocr.document_intelligence.assets import AssetManager
    from apps.ocr.document_intelligence.native.page import read_native_page

    page = _word_like_page()[0]
    nodes = read_native_page(page, 1, 144, AssetManager(tmp_path), "p1")
    by_type = {n.type: n for n in nodes}

    title = by_type[LayoutType.title]
    assert [ln.text for ln in title.lines] == ["Annual Report"]
    assert title.lines[0].size == 20
    assert title.lines[0].bold
    x0, y0, _, y1 = title.lines[0].bbox
    assert x0 == pytest.approx(120, abs=4)  # 60 pt at 144 dpi
    assert y0 < 220 < y1  # baseline 110 pt -> 220 px

    body = by_type[LayoutType.paragraph]
    assert len(body.lines) == 2
    assert body.lines[1].bbox[1] > body.lines[0].bbox[1]


@pytest.mark.unit
def test_merged_paragraph_keeps_the_lines_of_both() -> None:
    from apps.ocr.document_intelligence.structure.paragraph_merge import _merge_nodes

    a = ASTNode(
        type=LayoutType.paragraph,
        text="first",
        bbox=(0, 0, 100, 10),
        lines=[TextLine("first", (0, 0, 100, 10), "Arial", 11)],
    )
    b = ASTNode(
        type=LayoutType.paragraph,
        text="second",
        bbox=(0, 12, 100, 22),
        lines=[TextLine("second", (0, 12, 100, 22), "Arial", 11)],
    )
    assert [ln.text for ln in _merge_nodes(a, b).lines] == ["first", "second"]


@pytest.mark.unit
def test_lines_survive_the_page_checkpoint() -> None:
    """A page resumed after a crash keeps its lines (pipeline checkpoints)."""
    from apps.ocr.document_intelligence.pipeline import (
        _node_from_dict,
        _node_to_dict,
    )

    node = ASTNode(
        type=LayoutType.paragraph,
        text="a",
        lines=[TextLine("a", (1, 2, 3, 4), "B Zar", 11.5, bold=True, color="FF0000")],
    )
    back = _node_from_dict(_node_to_dict(node))
    assert back.lines == node.lines


@pytest.mark.unit
def test_header_with_lines_stays_at_its_place() -> None:
    """A header the source placed (right edge) is not moved into Word's header."""
    node = ASTNode(
        type=LayoutType.footer,
        text="سند راهنمای کاربران",
        bbox=(450, 790, 520, 800),
        lines=[TextLine("سند راهنمای کاربران", (450, 790, 520, 800), "B Zar", 9)],
    )
    buf = render_docx_absolute(DocumentAST(pages=[_page([node])]))
    doc = WordDocument(buf)

    assert not any(p.text for p in doc.sections[0].footer.paragraphs)
    (shape,) = _shapes(doc.element.xml)
    assert "سند راهنمای کاربران" in shape
    assert "left:6.250in" in shape


def _table_page() -> pymupdf.Document:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    for y in (200, 230, 260):
        page.draw_line((60, y), (360, y))
    for x in (60, 210, 360):
        page.draw_line((x, 200), (x, 260))
    page.insert_text((70, 220), "Item", fontsize=11)
    page.insert_text((220, 220), "2025", fontsize=11)
    page.insert_text((70, 250), "Sales", fontsize=11)
    page.insert_text((220, 250), "43,445", fontsize=11)
    return doc


@pytest.mark.unit
def test_native_table_keeps_cell_lines_and_cell_boxes(tmp_path) -> None:
    from apps.ocr.document_intelligence.assets import AssetManager
    from apps.ocr.document_intelligence.native.page import read_native_page

    nodes = read_native_page(_table_page()[0], 1, 144, AssetManager(tmp_path), "p1")
    (table,) = [n for n in nodes if n.type == LayoutType.table]

    assert table.rows == [["Item", "2025"], ["Sales", "43,445"]]
    assert sorted(ln.text for ln in table.lines) == ["2025", "43,445", "Item", "Sales"]
    assert len(table.cell_boxes) == 4
    x0, y0, _, _ = min(table.cell_boxes)
    assert (x0, y0) == pytest.approx((120, 400), abs=2)  # 60, 200 pt at 144 dpi


@pytest.mark.unit
def test_table_with_lines_is_drawn_cell_by_cell() -> None:
    node = ASTNode(
        type=LayoutType.table,
        rows=[["Item"]],
        bbox=(72, 72, 216, 108),
        lines=[TextLine("Item", (80, 80, 120, 96), "Arial", 11)],
        cell_boxes=[(72, 72, 216, 108)],
    )
    xml = _xml(_page([node]))

    assert "<w:tbl>" not in xml
    assert xml.count("<v:rect ") == 1
    assert "left:1.000in;top:1.000in;width:2.000in;height:0.500in" in xml
    (shape,) = _shapes(xml)
    assert "Item" in shape

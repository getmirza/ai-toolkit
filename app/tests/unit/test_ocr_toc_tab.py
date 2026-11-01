"""
Table of contents: one tab with a dot leader, never a row of typed dots.

A typed row of dots is longer or shorter than the line in Word, wraps, and
pushes the page number (and part of the title) onto a line of its own. The
owner (2026-11-01): it shows, so make it a tab like Word's own contents.
"""

from io import BytesIO

import pytest
from docx import Document as WordDocument
from docx.enum.text import WD_TAB_ALIGNMENT, WD_TAB_LEADER
from docx.oxml.ns import qn

from apps.ocr.document_intelligence.ast import ASTNode, DocumentAST, PageAST
from apps.ocr.document_intelligence.layout import LayoutType
from apps.ocr.document_intelligence.renderers.docx import render_docx


def _paragraph(text: str, **layout: object):
    node = ASTNode(
        type=LayoutType.paragraph, text=text, bbox=(72, 100, 523, 115), **layout
    )
    page = PageAST(
        page_number=1, nodes=[node], page_width=595, page_height=842, page_dpi=72
    )
    doc = WordDocument(BytesIO(render_docx(DocumentAST(pages=[page])).getvalue()))
    return next(p for p in doc.paragraphs if p.text.strip())


@pytest.mark.unit
@pytest.mark.parametrize(
    ("text", "title", "number"),
    [
        ("Introduction" + "." * 60 + "12", "Introduction", "12"),
        ("3-14 پنل راهبری" + "." * 80 + "91", "3-14 پنل راهبری", "91"),
    ],
)
def test_dots_become_one_tab_with_a_dot_leader(
    text: str, title: str, number: str
) -> None:
    p = _paragraph(text)

    assert "....." not in p.text
    assert p.text == f"{title}\t{number}"
    assert len(p._element.findall(f".//{qn('w:tab')}")) >= 1
    (stop,) = p.paragraph_format.tab_stops
    assert stop.alignment == WD_TAB_ALIGNMENT.END
    assert stop.leader == WD_TAB_LEADER.DOTS


@pytest.mark.unit
def test_the_tab_stop_sits_at_the_end_of_the_line() -> None:
    p = _paragraph("Introduction" + "." * 60 + "12")
    (stop,) = p.paragraph_format.tab_stops
    section = p.part.document.sections[0]
    width = section.page_width - section.left_margin - section.right_margin
    assert abs(stop.position - width) < 914400 * 0.05  # within 0.05 inch


@pytest.mark.unit
def test_dots_inside_a_sentence_are_left_alone() -> None:
    p = _paragraph("Wait..... and then it went on for a while.")
    assert p.text == "Wait..... and then it went on for a while."
    assert not list(p.paragraph_format.tab_stops)


@pytest.mark.unit
def test_native_contents_line_reads_from_its_own_side(tmp_path) -> None:
    import pymupdf

    from apps.ocr.document_intelligence.assets import AssetManager
    from apps.ocr.document_intelligence.native.page import read_native_page

    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 120), "Introduction" + "." * 70 + "12", fontsize=11)
    page.insert_text((90, 140), "Scope" + "." * 70 + "13", fontsize=11)
    nodes = read_native_page(page, 1, 72, AssetManager(tmp_path), "p1")

    assert {n.align for n in nodes} == {"left"}


@pytest.mark.unit
def test_contents_lines_are_never_merged_into_one_paragraph() -> None:
    from apps.ocr.document_intelligence.structure.paragraph_merge import (
        merge_paragraphs,
    )

    lines = [
        ASTNode(
            type=LayoutType.paragraph,
            text=f"Section {i}" + "." * 60 + str(10 + i),
            bbox=(72, 100 + 20 * i, 523, 114 + 20 * i),
        )
        for i in range(5)
    ]
    page = PageAST(
        page_number=1, nodes=lines, page_width=595, page_height=842, page_dpi=72
    )
    merged = merge_paragraphs(DocumentAST(pages=[page]))
    assert len(merged.pages[0].nodes) == 5


@pytest.mark.unit
def test_a_merged_paragraph_keeps_the_source_layout_and_style() -> None:
    from apps.ocr.document_intelligence.structure.paragraph_merge import _merge_nodes

    a = ASTNode(
        type=LayoutType.paragraph,
        text="first half",
        bbox=(72, 100, 523, 114),
        font="B Zar",
        font_size=12,
        align="justify",
        line_pitch_pt=16,
    )
    b = ASTNode(type=LayoutType.paragraph, text="second half", bbox=(72, 116, 523, 130))
    merged = _merge_nodes(a, b)
    assert (merged.font, merged.font_size, merged.align, merged.line_pitch_pt) == (
        "B Zar",
        12,
        "justify",
        16,
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "text",
    [
        "امضا: ............ تاریخ",
        "He paused..... then went on.",
        "1.....10",
        "Total" + "." * 20 + " 12 items",
    ],
)
def test_lines_that_are_not_contents_keep_their_typed_text(text: str) -> None:
    p = _paragraph(text)
    assert p.text == text
    assert not list(p.paragraph_format.tab_stops)


@pytest.mark.unit
def test_a_formula_in_the_line_keeps_the_line_as_typed() -> None:
    p = _paragraph("Proof of $x^2$ is here" + "." * 30 + "12")
    assert "....." in p.text
    assert not list(p.paragraph_format.tab_stops)


@pytest.mark.unit
def test_the_title_keeps_its_own_formatting() -> None:
    p = _paragraph("**Chapter 1** Introduction" + "." * 40 + "5")
    assert p.text == "Chapter 1 Introduction\t5"
    bold = [r.text for r in p.runs if r.bold]
    assert bold == ["Chapter 1"]


@pytest.mark.unit
@pytest.mark.parametrize(
    "text",
    ["امضا: ________ تاریخ", "Price $12 and $15 today", "a **b** c"],
)
def test_text_from_a_word_made_pdf_is_kept_as_typed(text: str) -> None:
    """Native text is plain text: never read as Markdown, nothing eaten."""
    p = _paragraph(text, align="right", line_pitch_pt=14)
    assert p.text == text


@pytest.mark.unit
def test_model_read_text_still_reads_markdown() -> None:
    p = _paragraph("a **bold** word")
    assert p.text == "a bold word"
    assert [r.text for r in p.runs if r.bold] == ["bold"]

"""
The flowing Word file takes its layout from a Word-made source.

The owner's rule (2026-11-01): a text document stays real flowing text,
never text boxes. Its layout is matched through formatting only: page
margins, paragraph indents, alignment, space between paragraphs and line
spacing, all read from the source PDF.
"""

from io import BytesIO

import pymupdf
import pytest
from docx import Document as WordDocument
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING

from apps.ocr.document_intelligence.ast import ASTNode, DocumentAST, PageAST
from apps.ocr.document_intelligence.layout import LayoutType
from apps.ocr.document_intelligence.renderers.docx import render_docx

BODY = (
    "Revenue grew by fourteen percent this year while costs stayed where "
    "they were, so the margin improved for the third year running and the "
    "board approved a larger budget for research and new hires next year."
)


def _source_page() -> pymupdf.Page:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_textbox(
        pymupdf.Rect(150, 90, 445, 130), "Annual Report", fontsize=20, align=1
    )
    page.insert_textbox(pymupdf.Rect(72, 160, 523, 260), BODY, fontsize=11, align=3)
    page.insert_textbox(pymupdf.Rect(72, 300, 523, 400), BODY, fontsize=11, align=0)
    return page


def _read(tmp_path) -> list[ASTNode]:
    from apps.ocr.document_intelligence.assets import AssetManager
    from apps.ocr.document_intelligence.native.page import read_native_page

    return read_native_page(_source_page(), 1, 72, AssetManager(tmp_path), "p1")


@pytest.mark.unit
def test_native_reader_says_each_paragraphs_alignment_and_line_spacing(
    tmp_path,
) -> None:
    title, justified, left = _read(tmp_path)

    assert title.align == "center"
    assert justified.align == "justify"
    assert left.align == "left"
    assert justified.line_pitch_pt == pytest.approx(left.line_pitch_pt, abs=0.5)
    assert 11 < justified.line_pitch_pt < 18


def _word(tmp_path) -> WordDocument:
    nodes = _read(tmp_path)
    page = PageAST(
        page_number=1, nodes=nodes, page_width=595, page_height=842, page_dpi=72
    )
    buf = render_docx(DocumentAST(pages=[page]))
    return WordDocument(BytesIO(buf.getvalue()))


@pytest.mark.unit
def test_word_keeps_real_paragraphs_never_text_boxes(tmp_path) -> None:
    doc = _word(tmp_path)

    assert "txbxContent" not in doc.element.xml
    assert "position:absolute" not in doc.element.xml
    texts = [p.text for p in doc.paragraphs if p.text.strip()]
    assert texts[0] == "Annual Report"
    assert texts[1].startswith("Revenue grew") and texts[1].endswith("next year.")


@pytest.mark.unit
def test_word_takes_margins_alignment_spacing_from_the_source(tmp_path) -> None:
    doc = _word(tmp_path)
    section = doc.sections[0]
    paragraphs = [p for p in doc.paragraphs if p.text.strip()]
    title, justified, left = paragraphs[:3]

    # Body text spans x 72..523 pt: the page margins are the source's.
    assert section.left_margin.pt == pytest.approx(72, abs=3)
    assert section.right_margin.pt == pytest.approx(72, abs=3)
    assert section.top_margin.pt == pytest.approx(90, abs=6)

    assert title.alignment == WD_ALIGN_PARAGRAPH.CENTER
    assert justified.alignment == WD_ALIGN_PARAGRAPH.JUSTIFY
    assert left.alignment == WD_ALIGN_PARAGRAPH.LEFT

    pf = justified.paragraph_format
    assert pf.line_spacing_rule == WD_LINE_SPACING.EXACTLY
    assert 11 < pf.line_spacing.pt < 18
    # The source leaves about 42 pt between the title's text and the first
    # paragraph, and about 92 pt between the two paragraphs.
    assert justified.paragraph_format.space_before.pt == pytest.approx(42, abs=6)
    gap_between = left.paragraph_format.space_before.pt
    assert gap_between > justified.paragraph_format.space_before.pt
    assert (pf.space_after is None) or pf.space_after.pt == 0


@pytest.mark.unit
def test_indented_paragraph_keeps_its_indent() -> None:
    body = ASTNode(
        type=LayoutType.paragraph,
        text="wide body text",
        bbox=(72, 100, 523, 130),
        align="justify",
        line_pitch_pt=14,
    )
    quote = ASTNode(
        type=LayoutType.paragraph,
        text="an indented quote",
        bbox=(122, 140, 473, 170),
        align="justify",
        line_pitch_pt=14,
    )
    page = PageAST(
        page_number=1, nodes=[body, quote], page_width=595, page_height=842, page_dpi=72
    )
    doc = WordDocument(BytesIO(render_docx(DocumentAST(pages=[page])).getvalue()))
    quote_p = next(p for p in doc.paragraphs if p.text == "an indented quote")

    assert quote_p.paragraph_format.left_indent.pt == pytest.approx(50, abs=2)
    assert quote_p.paragraph_format.right_indent.pt == pytest.approx(50, abs=2)


@pytest.mark.unit
def test_nodes_without_source_layout_render_as_before() -> None:
    """Pages read by a model carry no layout; nothing about them changes."""
    node = ASTNode(
        type=LayoutType.paragraph, text="سلام دنیا", bbox=(72, 100, 523, 130)
    )
    page = PageAST(
        page_number=1, nodes=[node], page_width=595, page_height=842, page_dpi=72
    )
    doc = WordDocument(BytesIO(render_docx(DocumentAST(pages=[page])).getvalue()))
    p = next(p for p in doc.paragraphs if p.text == "سلام دنیا")

    assert p.paragraph_format.line_spacing_rule not in (
        WD_LINE_SPACING.EXACTLY,
        WD_LINE_SPACING.AT_LEAST,
    )
    assert p.paragraph_format.left_indent is None


@pytest.mark.unit
def test_page_number_just_above_the_footer_line_is_the_footer(tmp_path) -> None:
    from apps.ocr.document_intelligence.assets import AssetManager
    from apps.ocr.document_intelligence.native.page import read_native_page

    doc = pymupdf.open()
    page = doc.new_page(width=612, height=792)
    page.insert_text((72, 120), "Body text of the page sits up here.", fontsize=11)
    # Top at about 734, below the 736.6 footer line only by its middle.
    page.insert_text((303, 744), "3", fontsize=11)
    nodes = read_native_page(page, 3, 72, AssetManager(tmp_path), "p3")

    (number,) = [n for n in nodes if "PAGE" in n.text or n.text == "3"]
    assert number.type == LayoutType.footer


@pytest.mark.unit
def test_paragraph_ending_low_on_the_page_stays_body_text(tmp_path) -> None:
    """Only one-line blocks count as footer by their middle; nothing is lost."""
    from apps.ocr.document_intelligence.assets import AssetManager
    from apps.ocr.document_intelligence.native.page import read_native_page

    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 120), "Body text of the page sits up here.", fontsize=11)
    # Two lines whose middle is in the bottom band but whose top is above it.
    page.insert_text(
        (72, 780), "The last paragraph of the page starts here", fontsize=11
    )
    page.insert_text((72, 794), "and ends close to the bottom edge.", fontsize=11)
    nodes = read_native_page(page, 1, 72, AssetManager(tmp_path), "p1")

    (last,) = [n for n in nodes if "last paragraph" in n.text]
    assert last.type != LayoutType.footer


@pytest.mark.unit
def test_centred_two_line_heading_is_centred_not_justified(tmp_path) -> None:
    from apps.ocr.document_intelligence.assets import AssetManager
    from apps.ocr.document_intelligence.native.page import read_native_page

    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((72, 300), BODY[:80], fontsize=11)
    page.insert_textbox(
        pymupdf.Rect(150, 100, 445, 140),
        "A centred heading on two lines\nshorter second",
        fontsize=12,
        align=1,
    )
    nodes = read_native_page(page, 1, 72, AssetManager(tmp_path), "p1")

    (heading,) = [n for n in nodes if "centred heading" in n.text]
    assert heading.align == "center"


@pytest.mark.unit
def test_scanned_page_beside_word_pages_keeps_the_usual_margins() -> None:
    laid = ASTNode(
        type=LayoutType.paragraph,
        text="from the source",
        bbox=(120, 100, 475, 130),
        align="justify",
        line_pitch_pt=14,
    )
    read = ASTNode(
        type=LayoutType.paragraph, text="read by a model", bbox=(72, 100, 523, 130)
    )
    pages = [
        PageAST(
            page_number=1, nodes=[laid], page_width=595, page_height=842, page_dpi=72
        ),
        PageAST(
            page_number=2, nodes=[read], page_width=595, page_height=842, page_dpi=72
        ),
    ]
    alone = render_docx(
        DocumentAST(
            pages=[
                PageAST(
                    page_number=1,
                    nodes=[read],
                    page_width=595,
                    page_height=842,
                    page_dpi=72,
                )
            ]
        )
    )
    mixed = render_docx(DocumentAST(pages=pages))
    usual = WordDocument(BytesIO(alone.getvalue())).sections[0].left_margin
    assert WordDocument(BytesIO(mixed.getvalue())).sections[0].left_margin == usual


@pytest.mark.unit
def test_line_spacing_never_tighter_than_the_safety_floor() -> None:
    node = ASTNode(
        type=LayoutType.paragraph,
        text="tight lines",
        bbox=(72, 100, 523, 130),
        align="left",
        line_pitch_pt=10,
        font_size=12,
    )
    page = PageAST(
        page_number=1, nodes=[node], page_width=595, page_height=842, page_dpi=72
    )
    doc = WordDocument(BytesIO(render_docx(DocumentAST(pages=[page])).getvalue()))
    p = next(p for p in doc.paragraphs if p.text == "tight lines")

    assert p.paragraph_format.line_spacing.pt == pytest.approx(14.4, abs=0.1)

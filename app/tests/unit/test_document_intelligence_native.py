"""Native mode: rebuilding Word-made PDF pages from their own text, fonts and lines."""

import pymupdf
import pytest

from apps.ocr.document_intelligence.layout import LayoutType
from apps.ocr.document_intelligence.native.page import (
    _page_number_token,
    is_native_page,
    read_native_page,
)
from apps.ocr.document_intelligence.native.text import (
    _ltr_runs_back,
    font_name,
    line_text,
)


def _char(c: str, x0: float, x1: float) -> dict:
    return {"c": c, "bbox": (x0, 10.0, x1, 20.0)}


@pytest.mark.unit
def test_persian_line_is_read_right_to_left_by_position() -> None:
    # Stored order "ین ا" (as Word exports it); positions say "این".
    chars = [_char("ی", 35.8, 38.4), _char("ن", 28.3, 35.8), _char("ا", 38.4, 40.2)]
    assert line_text(chars, 11) == "این"


@pytest.mark.unit
def test_zero_width_alef_after_lam_is_the_lam_alef_ligature() -> None:
    # "اقلام" stored as ا ق ا ل م with a zero-width alef at the lam's right edge.
    chars = [
        _char("ا", 30.3, 32.0),
        _char("ق", 27.3, 30.3),
        _char("ا", 27.2, 27.2),
        _char("ل", 20.3, 27.2),
        _char("م", 15.5, 20.3),
    ]
    assert line_text(chars, 11) == "اقلام"


@pytest.mark.unit
def test_space_from_gap_and_oversized_stored_space_dropped() -> None:
    chars = [
        _char("ب", 50.0, 53.0),
        _char("ه", 46.0, 50.0),
        _char(" ", 20.0, 45.0),  # wider than the font size: a misplaced space
        _char("م", 38.0, 42.0),  # 4 pt gap before it: a real word break
        _char("ن", 34.0, 38.0),
    ]
    assert line_text(chars, 11) == "به من"


@pytest.mark.unit
def test_control_characters_from_a_broken_font_map_are_dropped() -> None:
    # A Word-made PDF (AI-TOOLKIT-15) stored Calibri's space glyph as "\x03":
    # a Word file cannot hold control characters, so building it failed.
    blank = [_char("\x03", 10.0 + 2.1 * i, 12.1 + 2.1 * i) for i in range(10)]
    assert line_text(blank, 9.3) == ""
    word = [_char("a", 10.0, 14.0), _char("\x03", 14.0, 16.1), _char("b", 16.1, 20.0)]
    assert line_text(word, 9.3) == "a b"  # its gap is still a space


@pytest.mark.unit
@pytest.mark.parametrize(
    ("visual", "logical"),
    [
        ("+٪۱٫۴۱", "+۱۴٫۱٪"),
        ("+۵٫۲", "+۲٫۵"),
        ("۷۰/۸۰/۴۰۴۱", "۱۴۰۴/۰۸/۰۷"),
        # a hyphen does not join digits: separate numbers, right one first
        ("۹-۱-۲", "۹-۱-۲"),
        ("9-1-2", "9-1-2"),
        ("۸۹-۰۱۲۲", "۹۸-۲۲۱۰"),
        ("PTTH locotorP", "Protocol HTTP"),
        ("مبلغ ۰۰۰٬۲۱۴ ریال", "مبلغ ۴۱۲٬۰۰۰ ریال"),
    ],
)
def test_number_and_latin_runs_turn_back_inside_persian_line(
    visual: str, logical: str
) -> None:
    assert _ltr_runs_back(visual) == logical


@pytest.mark.unit
def test_line_without_letters_follows_the_page_direction() -> None:
    chars = [_char("۱", 10.0, 13.0), _char("۲", 13.0, 16.0)]
    assert line_text(chars, 11, default_rtl=True) == "۱۲"
    assert line_text(chars, 11, default_rtl=False) == "۱۲"


@pytest.mark.unit
@pytest.mark.parametrize(
    ("pdf_name", "installed"),
    [
        ("ABCDEF+BNazaninBold", "B Nazanin"),
        ("BTitr", "B Titr"),
        ("BZar", "B Zar"),
        ("ArialMT", "Arial"),
        ("TimesNewRomanPSMT", "Times New Roman"),
        ("Vazirmatn-Regular", "Vazirmatn"),
    ],
)
def test_font_name_is_the_installed_name(pdf_name: str, installed: str) -> None:
    assert font_name(pdf_name) == installed


@pytest.mark.unit
def test_page_number_becomes_a_field_only_for_this_page() -> None:
    assert _page_number_token("صفحه ۳", 3) == "صفحه {PAGE}"
    assert _page_number_token("Page 3 of 12", 3) == "Page {PAGE} of 12"
    assert _page_number_token("سال ۱۴۰۴", 3) == "سال ۱۴۰۴"


def _word_like_page() -> pymupdf.Document:
    doc = pymupdf.open()
    page = doc.new_page(width=595, height=842)
    page.insert_text((60, 30), "Northwind Ltd - Internal", fontsize=9)
    page.insert_text((60, 110), "Annual Report", fontsize=20, fontname="hebo")
    page.insert_text((60, 150), "Revenue grew by 14.2 percent this year.", fontsize=11)
    # a 2 x 2 table drawn with lines
    for y in (200, 230, 260):
        page.draw_line((60, y), (360, y))
    for x in (60, 210, 360):
        page.draw_line((x, 200), (x, 260))
    page.insert_text((70, 220), "Item", fontsize=11)
    page.insert_text((220, 220), "2025", fontsize=11)
    page.insert_text((70, 250), "Sales", fontsize=11)
    page.insert_text((220, 250), "43,445", fontsize=11)
    page.insert_text((280, 820), "Page 1", fontsize=9)
    return doc


@pytest.mark.unit
def test_native_page_rebuilds_header_title_paragraph_table_footer(tmp_path) -> None:
    from apps.ocr.document_intelligence.assets import AssetManager

    doc = _word_like_page()
    page = doc[0]
    assert is_native_page(page)
    nodes = read_native_page(page, 1, 150, AssetManager(tmp_path), "p1")
    by_type = {n.type: n for n in nodes}
    assert by_type[LayoutType.header].text == "Northwind Ltd - Internal"
    assert by_type[LayoutType.title].text == "Annual Report"
    assert by_type[LayoutType.title].font_size == 20
    assert by_type[LayoutType.title].bold
    assert "14.2 percent" in by_type[LayoutType.paragraph].text
    assert by_type[LayoutType.table].rows == [["Item", "2025"], ["Sales", "43,445"]]
    assert by_type[LayoutType.footer].text == "Page {PAGE}"
    order = [n.type for n in nodes]
    assert order.index(LayoutType.title) < order.index(LayoutType.table)


@pytest.mark.unit
def test_scan_page_is_not_native() -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=200, height=200)
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 50, 50), False)
    page.insert_image(page.rect, pixmap=pix)
    assert not is_native_page(page)


@pytest.mark.unit
def test_number_with_separator_stays_one_number() -> None:
    # "ه ۱۸۵٬۰۰۰" as drawn: the number left to right (۱ leftmost), a wide gap
    # after the separator, and a stored space on top of the separator.
    chars = [
        _char("۱", 10.0, 14.0),
        _char("۸", 14.0, 18.0),
        _char("۵", 18.0, 22.0),
        _char("٬", 22.0, 23.0),
        _char(" ", 22.0, 23.0),
        _char("۰", 27.0, 31.0),
        _char("۰", 31.0, 35.0),
        _char("۰", 35.0, 39.0),
        _char("ه", 50.0, 54.0),
    ]
    assert line_text(chars, 11) == "ه ۱۸۵٬۰۰۰"


def _span(text: str, bbox: tuple, font: str = "Cambria", italic: bool = False) -> dict:
    x0, y0, x1, y1 = bbox
    step = (x1 - x0) / max(1, len(text))
    chars = [
        {"c": ch, "bbox": (x0 + i * step, y0, x0 + (i + 1) * step, y1)}
        for i, ch in enumerate(text)
    ]
    return {"chars": chars, "bbox": bbox, "font": font, "size": 12.0, "flags": 2 if italic else 0}


@pytest.mark.unit
def test_stacked_formulas_stay_apart_and_take_their_digits() -> None:
    from apps.ocr.document_intelligence.native.formulas import find_formulas

    spans = [
        # x = (-b ± ...) / 2a : numerator and denominator touch
        _span("x", (100, 30, 107, 45), italic=True),
        _span("=", (108, 30, 115, 45), font="BDavat"),
        _span("b±", (120, 22, 135, 37), italic=True),
        _span("2", (120, 36, 125, 50), font="BDavat"),
        _span("a", (126, 36, 133, 50), italic=True),
        # the next formula, 2 pt below
        _span("∫", (100, 52, 107, 67)),
        _span("x", (110, 52, 117, 67), italic=True),
        # a sentence
        _span("ریشه‌ها برابرند", (100, 90, 300, 105), font="BNazanin"),
    ]
    regions, text = find_formulas(spans)
    assert len(regions) == 2
    first = max(regions, key=lambda r: len(r.spans))
    assert {"".join(c["c"] for c in s["chars"]) for s in first.spans} >= {"=", "2"}
    assert [("".join(c["c"] for c in s["chars"])) for s in text] == ["ریشه‌ها برابرند"]


@pytest.mark.unit
def test_lone_italic_letter_in_a_sentence_is_text() -> None:
    from apps.ocr.document_intelligence.native.formulas import find_formulas

    regions, text = find_formulas([_span("x", (100, 30, 107, 45), italic=True)])
    assert regions == []
    assert len(text) == 1


@pytest.mark.unit
def test_clean_latex_strips_fences() -> None:
    from apps.ocr.document_intelligence.native.formulas import clean_latex

    assert clean_latex("```latex\nx^{2}\n```") == "x^{2}"
    assert clean_latex("$$\\frac{1}{3}$$") == "\\frac{1}{3}"


@pytest.mark.unit
def test_persian_table_is_laid_out_right_to_left() -> None:
    from io import BytesIO

    from docx import Document as WordDocument
    from docx.oxml.ns import qn

    from apps.ocr.document_intelligence.ast import ASTNode, DocumentAST, PageAST
    from apps.ocr.document_intelligence.renderers.docx import render_docx

    rows = [["شاخص", "بهار"], ["سفارش", "۴۸٬۲۱۰"]]
    nodes = [
        ASTNode(type=LayoutType.table, rows=rows),
        ASTNode(type=LayoutType.table, rows=[["Item", "2025"], ["Sales", "1"]]),
    ]
    ast = DocumentAST(title="t", pages=[PageAST(page_number=1, nodes=nodes)])
    tables = WordDocument(BytesIO(render_docx(ast).getvalue())).tables
    assert tables[0]._tbl.tblPr.find(qn("w:bidiVisual")) is not None
    assert tables[1]._tbl.tblPr.find(qn("w:bidiVisual")) is None
    assert tables[0].cell(0, 0).text == "شاخص"  # first in reading order


@pytest.mark.unit
def test_printed_page_numbers_become_a_page_field() -> None:
    from apps.ocr.document_intelligence.structure.header_footer import (
        _marked_plan,
        _Occurrence,
    )

    # Page 1 is a cover; page 2 prints "۱", page 3 prints "۲" ... (offset -1).
    occurrences = [
        _Occurrence(f"سند راهنمای کاربران  {printed}", page, 0.95, marked=True)
        for page, printed in ((2, "۱"), (3, "۲"), (4, "۳"), (5, "۴"))
    ]
    plan = _marked_plan(occurrences)
    assert plan is not None
    assert plan.regions[0].has_page_field
    assert "سند راهنمای کاربران" in plan.regions[0].plain_text


@pytest.mark.unit
def test_a_number_that_does_not_follow_the_page_stays_text() -> None:
    from apps.ocr.document_intelligence.structure.header_footer import (
        _marked_plan,
        _Occurrence,
    )

    occurrences = [_Occurrence("نسخه ۳٫۱", page, 0.95, marked=True) for page in (1, 2, 3)]
    plan = _marked_plan(occurrences)
    assert plan is not None
    assert not plan.regions[0].has_page_field


def _pdf_pages(kinds: list[str]) -> bytes:
    doc = pymupdf.open()
    for kind in kinds:
        page = doc.new_page(width=300, height=400)
        if kind == "text":
            page.insert_text((40, 80), "A page made by a word processor.", fontsize=11)
        else:
            pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 60, 80), False)
            page.insert_image(page.rect, pixmap=pix)
    return doc.tobytes()


@pytest.mark.unit
def test_a_word_file_with_a_picture_cover_is_still_native() -> None:
    from apps.ocr.document_intelligence.native.page import is_word_made_pdf

    assert is_word_made_pdf(_pdf_pages(["scan"] + ["text"] * 5))
    assert not is_word_made_pdf(_pdf_pages(["scan", "scan", "text"]))

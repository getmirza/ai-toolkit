"""Round-trip compare: the rebuilt file printed to PDF, laid over the source."""

import pymupdf
import pytest

from apps.ocr.benchmarks.recon.roundtrip import roundtrip_score, text_area_overlap

LINES = [
    "Quarterly report on water use",
    "The first paragraph starts here and",
    "goes on to a second line of it.",
    "A new paragraph after a gap.",
]


def _pdf(dy: float = 0, font: str = "helv", size: float = 11, gap: float = 40) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=500)
    y = 60 + dy
    for index, text in enumerate(LINES):
        if index == 3:
            y += gap
        page.insert_text((40, y), text, fontname=font, fontsize=size)
        y += 16
    return doc.tobytes()


def _no_detect(page: pymupdf.Page) -> list:
    return []


@pytest.mark.unit
def test_the_same_file_scores_full_marks() -> None:
    score = roundtrip_score(_pdf(), _pdf(), detect=_no_detect)
    assert score["text_found"] == 1
    assert score["in_place"] == 1
    assert score["font"] == 1
    assert score["size"] == 1
    assert score["pages"] == 1


@pytest.mark.unit
def test_moved_text_is_found_but_not_in_place() -> None:
    score = roundtrip_score(_pdf(), _pdf(dy=150), detect=_no_detect)
    assert score["text_found"] == 1
    assert score["in_place"] == 0


@pytest.mark.unit
def test_a_line_moved_sideways_is_not_in_place() -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=500)
    page.insert_text((40, 60), LINES[0])
    moved = pymupdf.open()
    moved.new_page(width=400, height=500).insert_text((230, 60), LINES[0])
    score = roundtrip_score(doc.tobytes(), moved.tobytes(), detect=_no_detect)
    assert score["text_found"] == 1
    assert score["in_place"] == 0


@pytest.mark.unit
def test_wrong_font_and_size_are_caught() -> None:
    score = roundtrip_score(_pdf(), _pdf(font="tiro", size=16), detect=_no_detect)
    assert score["text_found"] == 1
    assert score["font"] == 0
    assert score["size"] == 0


@pytest.mark.unit
def test_missing_text_lowers_text_found() -> None:
    doc = pymupdf.open()
    doc.new_page(width=400, height=500).insert_text((40, 60), LINES[0])
    score = roundtrip_score(_pdf(), doc.tobytes(), detect=_no_detect)
    assert 0.1 < score["text_found"] < 0.4


@pytest.mark.unit
def test_a_word_stored_in_pieces_counts_as_found() -> None:
    from apps.ocr.benchmarks.recon.roundtrip import Word, match_words

    source = [Word(0, "ضو", (0.5, 0.1)), Word(0, "ابط", (0.45, 0.1))]
    rebuilt = [Word(0, "ضوابط", (0.48, 0.1))]
    assert len(match_words(source, rebuilt)) == 2
    assert match_words([Word(1, "ضو", (0.5, 0.1))], rebuilt) == []


@pytest.mark.unit
def test_where_text_is_on_a_picture_page() -> None:
    box = (0.1, 0.1, 0.5, 0.2)
    assert text_area_overlap([box], [box], aspect=1.4) == 1
    assert text_area_overlap([box], [(0.1, 0.7, 0.5, 0.8)], aspect=1.4) == 0
    assert text_area_overlap([], [box], aspect=1.4) is None


@pytest.mark.unit
def test_picture_pages_use_the_detector() -> None:
    doc = pymupdf.open()
    page = doc.new_page(width=400, height=500)
    pix = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 40, 50), False)
    page.insert_image(page.rect, pixmap=pix)
    picture = doc.tobytes()
    rebuilt = pymupdf.open()
    rebuilt.new_page(width=400, height=500).insert_text((40, 60), "Hello there world")
    # The detector says the text sits where the rebuilt line is.
    score = roundtrip_score(
        picture, rebuilt.tobytes(), detect=lambda p: [(0.1, 0.09, 0.4, 0.13)]
    )
    assert score["text_found"] is None
    assert score["text_area"] > 0.3


@pytest.mark.unit
def test_owner_rule_lost_word_costs_one_broken_paragraph_half() -> None:
    same = roundtrip_score(_pdf(), _pdf(), detect=_no_detect)
    assert same["lost_words"] == 0
    assert same["broken_paragraphs"] == 0
    assert same["penalty"] == 0

    doc = pymupdf.open()
    doc.new_page(width=400, height=500).insert_text((40, 60), LINES[0])
    missing = roundtrip_score(_pdf(), doc.tobytes(), detect=_no_detect)
    assert missing["lost_words"] > 10
    assert missing["penalty"] > 50


@pytest.mark.unit
def test_lines_split_into_separate_paragraphs_are_broken() -> None:
    from apps.ocr.benchmarks.recon.roundtrip import Line, broken_paragraphs

    def line(block: int, text: str) -> Line:
        return Line(0, text, (0, 0, 1, 0.1), "Arial", 11, block)

    whole = [(line(1, "a"), line(5, "a")), (line(1, "b"), line(5, "b"))]
    cut = [(line(1, "a"), line(5, "a")), (line(1, "b"), line(6, "b"))]
    assert broken_paragraphs(whole) == 0
    assert broken_paragraphs(cut) == 1


@pytest.mark.unit
def test_lines_inside_a_source_table_never_count_as_broken() -> None:
    from apps.ocr.benchmarks.recon.roundtrip import Line, broken_paragraphs

    def line(block: int, y: float) -> Line:
        return Line(0, "cell", (0.1, y, 0.3, y + 0.02), "Arial", 11, block)

    cut = [(line(1, 0.2), line(5, 0.2)), (line(1, 0.25), line(6, 0.25))]
    assert broken_paragraphs(cut) == 1
    assert broken_paragraphs(cut, {0: [(0.05, 0.15, 0.5, 0.4)]}) == 0

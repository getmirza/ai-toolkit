"""Numbers keep their shape: thousands separators and decimals in OCR text."""

import pytest

from apps.ocr.document_intelligence.pipeline import DocumentIntelligencePipeline
from apps.ocr.pipeline.normalization import (
    normalize_persian,
    restore_thousands_separator,
)
from tests.unit.test_document_intelligence_page_figures import FakeClient, _pdf


@pytest.mark.parametrize(
    ("read", "expected"),
    [
        ("۴,۲۷۵ سفارش", "۴٬۲۷۵ سفارش"),
        ("| ۶۲,۰۰۰,۰۰۰ |", "| ۶۲٬۰۰۰٬۰۰۰ |"),
        ("۳۸۵,۰۰۰.", "۳۸۵٬۰۰۰."),
        # Readers mix in Arabic-Indic digits (U+0660-0669).
        ("۳۸\u0665,۰۰۰", "۳۸\u0665٬۰۰۰"),
        # Not digit grouping: left as read.
        ("صفحه‌های ۱,۲,۳", "صفحه‌های ۱,۲,۳"),
        ("۱۴۰۵,۱۰۰", "۱۴۰۵,۱۰۰"),
        ("۱,۲۰۰,۵", "۱,۲۰۰,۵"),
        ("Total 4,275", "Total 4,275"),
    ],
)
def test_thousands_separator_is_persian_only_inside_persian_numbers(
    read: str, expected: str
) -> None:
    assert restore_thousands_separator(read) == expected


def test_punctuation_spacing_does_not_split_numbers() -> None:
    assert normalize_persian("۴,۲۷۵ و ۳.۵ و 12:30") == "۴,۲۷۵ و ۳.۵ و 12:30"
    assert normalize_persian("سلام.خوبی") == "سلام. خوبی"
    assert normalize_persian("۵.سیب") == "۵. سیب"


async def test_page_mode_output_has_persian_thousands_separators() -> None:
    pipe = DocumentIntelligencePipeline(
        mode="page",
        page_models=["m1"],
        openrouter_client=FakeClient("مبلغ ۳۸۵,۰۰۰ تومان"),
    )
    try:
        result = await pipe.process(_pdf(), "doc.pdf")
        assert "۳۸۵٬۰۰۰" in result.markdown
    finally:
        pipe.cleanup()

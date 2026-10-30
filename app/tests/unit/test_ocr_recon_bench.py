"""The rebuild benchmark's own helpers: font names, prices, picture overlap."""

import pytest

from apps.ocr.benchmarks.recon.compare import price_usd
from apps.ocr.benchmarks.recon.style_check import _iou, family


@pytest.mark.unit
def test_family_ignores_subset_prefix_style_and_spacing() -> None:
    assert family("ABCDEF+BTitrBold") == family("B Titr") == "btitr"
    assert family("Vazirmatn-Regular") == family("Vazirmatn") == "vazirmatn"
    assert family("BNazanin") == family("B Nazanin")


@pytest.mark.unit
def test_price_uses_the_longest_matching_model_name() -> None:
    # flash-lite must not be priced as flash
    lite = price_usd("google/gemini-3.1-flash-lite", 1_000_000, 0)
    assert lite == pytest.approx(0.25)
    assert price_usd("antigravity/gemini-3.8-flash-low", 0, 1_000_000) == pytest.approx(4.125)
    assert price_usd("some/unknown-model", 10, 10) is None


@pytest.mark.unit
def test_iou_of_same_half_and_disjoint_boxes() -> None:
    box = (0.1, 0.1, 0.5, 0.5)
    assert _iou(box, box) == pytest.approx(1.0)
    assert _iou(box, (0.1, 0.1, 0.5, 0.3)) == pytest.approx(0.5)
    assert _iou(box, (0.6, 0.6, 0.9, 0.9)) == 0.0

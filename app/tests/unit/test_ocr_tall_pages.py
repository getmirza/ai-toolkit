"""Tall PDF pages (comic strips) are cut at panel gaps and read as comic pages."""

from io import BytesIO
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pymupdf
import pytest

from apps.ocr.document_intelligence.tall_pages import (
    TARGET_RATIO,
    cut_points,
    split_tall_pages,
)
from tests.unit.test_ocr_failed_pages import _task

WIDTH = 200.0
TARGET = WIDTH * TARGET_RATIO  # ~283 pt


def _strip(panels: list[tuple[float, float]], height: float) -> bytes:
    """One tall page with dark panels (top, bottom) on white, like a webtoon."""
    doc = pymupdf.open()
    page = doc.new_page(width=WIDTH, height=height)
    for top, bottom in panels:
        page.draw_rect(pymupdf.Rect(10, top, WIDTH - 10, bottom), color=(0, 0, 0), fill=(0.2, 0.3, 0.6))
        page.draw_line((20, (top + bottom) / 2), (WIDTH - 20, top + 15), color=(1, 1, 1), width=3)
    return doc.tobytes()


def _plain_pdf() -> bytes:
    doc = pymupdf.open()
    doc.new_page(width=595, height=842)
    return doc.tobytes()


@pytest.mark.unit
def test_cuts_land_on_the_gap_nearest_one_page_height() -> None:
    cuts = cut_points(1000, 280, gaps=[150, 260, 330, 600, 880])
    assert cuts[:3] == [0.0, 260, 600]
    assert cuts[-1] == 1000
    assert all(b - a <= 1.5 * 280 for a, b in pairwise(cuts))


@pytest.mark.unit
def test_art_with_no_gap_is_cut_at_page_height() -> None:
    # 440 pt would be left after 560: more than 1.5 pages, so one more cut.
    assert cut_points(1000, 280, gaps=[]) == [0.0, 280, 560, 840, 1000]
    assert cut_points(980, 280, gaps=[]) == [0.0, 280, 560, 980]


@pytest.mark.unit
def test_a_normal_pdf_is_left_alone() -> None:
    assert split_tall_pages(_plain_pdf()) is None


@pytest.mark.unit
def test_a_strip_is_cut_between_panels_never_through_one() -> None:
    panels = [(20, 250), (300, 560), (620, 880), (940, 1180)]
    split = split_tall_pages(_strip(panels, height=1200))
    assert split is not None
    with pymupdf.open(stream=split.pdf_bytes, filetype="pdf") as doc:
        heights = [page.rect.height for page in doc]
    assert len(heights) >= 3
    assert split.source_pages == (1,) * len(heights)
    cuts = [0.0]
    for height in heights:
        cuts.append(cuts[-1] + height)
    for cut in cuts[1:-1]:
        assert not any(top < cut < bottom for top, bottom in panels), cut


@pytest.mark.unit
def test_blank_pieces_are_dropped() -> None:
    # Art at the top only; the rest of the strip is a long white gap.
    split = split_tall_pages(_strip([(10, 260)], height=1400))
    assert split is not None
    assert len(split.source_pages) == 1


@pytest.mark.unit
def test_pages_keep_their_source_number() -> None:
    doc = pymupdf.open()
    doc.new_page(width=WIDTH, height=200)  # normal page
    tall = pymupdf.open(stream=_strip([(20, 250), (320, 560), (640, 900)], 920))
    doc.insert_pdf(tall)
    split = split_tall_pages(doc.tobytes())
    assert split is not None
    assert split.source_pages[0] == 1
    assert set(split.source_pages[1:]) == {2}
    assert split.source_of(len(split.source_pages)) == 2


async def _run(tmp_path: Path, pdf: bytes, failed: list[int]) -> SimpleNamespace:
    from apps.ocr import services as svc
    from apps.ocr.schemas import OcrEngineType

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    split = split_tall_pages(pdf)
    pieces = len(split.source_pages) if split else 1
    stats = SimpleNamespace(
        pages=[SimpleNamespace(page_number=n, failed=n in failed) for n in range(1, pieces + 1)]
    )
    result = SimpleNamespace(markdown="body", assets=[], output_dir=out_dir, stats=stats, docx_bytes=None)
    reports: list[str] = []

    async def process(content, filename, on_page_done, task_uid):
        for done in range(1, pieces + 1):
            await on_page_done(done, pieces)
        return result

    di = MagicMock()
    di.process = AsyncMock(side_effect=process)
    di.mode = "comic"
    di.model_label = "m"
    pipeline_cls = MagicMock(return_value=di)
    task = _task()
    task.update_and_emit = AsyncMock(side_effect=lambda **kw: reports.append(kw["task_report"]))
    estimate = MagicMock(return_value=1.0)
    with (
        patch("apps.ocr.services.finance.check_quota", AsyncMock(return_value=999)),
        patch("apps.ocr.document_intelligence.DocumentIntelligencePipeline", pipeline_cls),
        patch("apps.ocr.document_intelligence.summarize_stats", return_value={}),
        patch("apps.ocr.refine.Settings.ocr_refine", False),
        patch("apps.ocr.services._emit_markdown_artifact", AsyncMock(return_value="a")),
        patch("apps.ocr.services._docx_url_via_converter", AsyncMock(return_value="converted")),
        patch("apps.ocr.services.finance.estimate_ocr_cost", estimate),
        patch(
            "apps.ocr.services.finance.meter_cost",
            AsyncMock(return_value=SimpleNamespace(amount=1.0, uid="u")),
        ),
        patch("apps.ocr.services.texttools.normalize_text", side_effect=lambda s: s),
    ):
        output = await svc._process_with_document_intelligence(
            task, BytesIO(pdf), "application/pdf", OcrEngineType.document_intelligence
        )
    return SimpleNamespace(
        output=output, pipeline_cls=pipeline_cls, di=di, reports=reports, estimate=estimate, pieces=pieces
    )


def _two_strips() -> bytes:
    doc = pymupdf.open()
    for _ in range(2):
        doc.insert_pdf(pymupdf.open(stream=_strip([(20, 250), (320, 560), (640, 900), (960, 1180)], 1200)))
    return doc.tobytes()


@pytest.mark.unit
async def test_a_strip_pdf_is_read_in_comic_mode_and_billed_per_sent_page(tmp_path: Path) -> None:
    run = await _run(tmp_path, _two_strips(), failed=[])
    assert run.pieces > 2
    assert run.pipeline_cls.call_args.kwargs == {"mode": "comic"}
    sent = run.di.process.await_args.args[0].getvalue()
    with pymupdf.open(stream=sent, filetype="pdf") as doc:
        assert doc.page_count == run.pieces
    assert run.estimate.call_args.kwargs["pages"] == 2
    assert run.output.provider_meta["usage"] == {"pages": 2}
    assert run.reports[-1] == "2/2 pages processed"


@pytest.mark.unit
async def test_a_failed_piece_counts_as_its_source_page(tmp_path: Path) -> None:
    run = await _run(tmp_path, _two_strips(), failed=[1, 2])
    assert run.output.provider_meta["failed_pages"] == [1]
    assert run.estimate.call_args.kwargs["pages"] == 1


@pytest.mark.unit
async def test_normal_pdfs_are_not_cut(tmp_path: Path) -> None:
    run = await _run(tmp_path, _plain_pdf(), failed=[])
    assert run.pipeline_cls.call_args.kwargs.get("mode") != "comic"


@pytest.mark.unit
def test_comic_mode_reads_with_the_comic_prompt() -> None:
    from apps.ocr.document_intelligence.page_reader import _prompt
    from apps.ocr.document_intelligence.pipeline import DocumentIntelligencePipeline

    pipe = DocumentIntelligencePipeline(mode="comic")
    try:
        assert pipe.page_reader is not None
        assert pipe.page_reader.prompt == "comic"
        assert pipe.dpi == 120
        from PIL import Image

        asset = pipe.asset_manager.save_image(Image.new("RGB", (40, 60), "white"), "e")
        assert asset.path.endswith(".jpg")
        assert "speech bubbles" in _prompt("comic")
        assert "Do not describe the pictures" in _prompt("comic")
        assert "sound effects" in _prompt("comic")
    finally:
        pipe.cleanup()

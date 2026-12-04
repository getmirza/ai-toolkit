"""Failed OCR pages: retried, never checkpointed, never charged."""

import asyncio
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pymupdf
import pytest

from apps.ocr.document_intelligence.ast import PageAST
from apps.ocr.document_intelligence.pipeline import (
    DocumentIntelligencePipeline,
    PageStats,
)


def _pdf(pages: int) -> BytesIO:
    doc = pymupdf.open()
    for _ in range(pages):
        doc.new_page(width=300, height=400)
    buf = BytesIO(doc.tobytes())
    doc.close()
    return buf


def _ok(page) -> tuple[PageAST, PageStats]:
    return (
        PageAST(page_number=page.page_number, nodes=[]),
        PageStats(page_number=page.page_number, layout_time=0.0, vlm_time=0.0),
    )


@pytest.mark.document_intelligence
async def test_page_failing_once_is_read_in_the_second_pass() -> None:
    calls: dict[int, int] = {}

    async def flaky(_self, page):
        calls[page.page_number] = calls.get(page.page_number, 0) + 1
        if page.page_number == 2 and calls[2] == 1:
            error = RuntimeError("Failed to load page.")
            raise error
        return _ok(page)

    saved = AsyncMock()
    pipe = DocumentIntelligencePipeline()
    with (
        patch.object(DocumentIntelligencePipeline, "_process_page", flaky),
        patch(
            "apps.ocr.document_intelligence.pipeline.checkpoint_store.load_pages",
            AsyncMock(return_value={}),
        ),
        patch(
            "apps.ocr.document_intelligence.pipeline.checkpoint_store.save_page",
            saved,
        ),
    ):
        result = await pipe.process(_pdf(3), "doc.pdf", task_uid="t1")
    pipe.cleanup()
    assert [p.failed for p in result.stats.pages] == [False, False, False]
    assert calls == {1: 1, 2: 2, 3: 1}
    assert sorted(c.args[1] for c in saved.await_args_list) == [1, 2, 3]


@pytest.mark.document_intelligence
async def test_page_failing_twice_stays_failed_and_is_not_checkpointed() -> None:
    async def broken(_self, page):
        if page.page_number == 2:
            error = RuntimeError("Data format error")
            raise error
        return _ok(page)

    saved = AsyncMock()
    pipe = DocumentIntelligencePipeline()
    with (
        patch.object(DocumentIntelligencePipeline, "_process_page", broken),
        patch(
            "apps.ocr.document_intelligence.pipeline.checkpoint_store.load_pages",
            AsyncMock(return_value={}),
        ),
        patch(
            "apps.ocr.document_intelligence.pipeline.checkpoint_store.save_page",
            saved,
        ),
    ):
        result = await pipe.process(_pdf(3), "doc.pdf", task_uid="t1")
    pipe.cleanup()
    assert [p.failed for p in result.stats.pages] == [False, True, False]
    assert "Data format error" in result.stats.pages[1].error
    assert sorted(c.args[1] for c in saved.await_args_list) == [1, 3]


def _task(locale: str = "fa") -> SimpleNamespace:
    return SimpleNamespace(
        uid="t1",
        user_id="u1",
        tenant_id="tenant1",
        workspace_id=None,
        meta_data={"locale": locale},
        ocr_instruction=None,
        ocr_refine=None,
        save_report=AsyncMock(),
        result=None,
        task_status=None,
        usage_amount=None,
        usage_id=None,
        provider_meta=None,
    )


async def _run_di(
    tmp_path: Path,
    task,
    *,
    pages: int,
    failed: list[int],
    degraded: list[int] | None = None,
):
    from apps.ocr import services as svc
    from apps.ocr.schemas import OcrEngineType

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    stats = SimpleNamespace(
        pages=[
            SimpleNamespace(
                page_number=n, failed=n in failed, degraded=n in (degraded or [])
            )
            for n in range(1, pages + 1)
        ]
    )
    result = SimpleNamespace(
        markdown="body", assets=[], output_dir=out_dir, stats=stats
    )
    di = MagicMock()
    di.process = AsyncMock(return_value=result)
    di.cleanup = MagicMock()
    di.output_dir = tmp_path / "di"
    estimate = MagicMock(return_value=1.0)
    meter = AsyncMock(return_value=SimpleNamespace(amount=1.0, uid="usage1"))
    with (
        patch("apps.ocr.pipeline.renderer.count_pdf_bytes", return_value=pages),
        patch("apps.ocr.services.finance.check_quota", AsyncMock(return_value=999)),
        patch(
            "apps.ocr.document_intelligence.DocumentIntelligencePipeline",
            return_value=di,
        ),
        patch("apps.ocr.document_intelligence.summarize_stats", return_value={}),
        patch("apps.ocr.services.refine_ocr_markdown", AsyncMock()),
        patch("apps.ocr.refine.Settings.ocr_refine", False),
        patch("apps.ocr.services._emit_markdown_artifact", AsyncMock(return_value="a")),
        patch("apps.ocr.services._docx_url_via_converter", AsyncMock(return_value="d")),
        patch("apps.ocr.services.checkpoint_store.clear", AsyncMock()),
        patch("apps.ocr.services.finance.estimate_ocr_cost", estimate),
        patch("apps.ocr.services.finance.meter_cost", meter),
        patch("apps.ocr.services.texttools.normalize_text", side_effect=lambda s: s),
    ):
        output = await svc._process_with_document_intelligence(
            task,
            BytesIO(b"%PDF"),
            "application/pdf",
            OcrEngineType.document_intelligence,
        )
    return output, estimate, meter


@pytest.mark.unit
async def test_only_delivered_pages_are_charged_and_named(tmp_path: Path) -> None:
    output, estimate, meter = await _run_di(tmp_path, _task(), pages=4, failed=[3])
    assert estimate.call_args.kwargs["pages"] == 3
    meta = meter.await_args.kwargs["meta_data"]
    assert meta["pages"] == 3
    assert meta["pages_total"] == 4
    assert meta["failed_pages"] == [3]
    assert output.result.startswith("> ⚠️")
    assert "۳" in output.result.splitlines()[0]
    assert output.provider_meta["failed_pages"] == [3]


@pytest.mark.unit
async def test_english_notice_for_english_locale(tmp_path: Path) -> None:
    output, _, _ = await _run_di(tmp_path, _task("en"), pages=4, failed=[2, 4])
    assert output.result.splitlines()[0].endswith("not charged: 2, 4")


@pytest.mark.unit
async def test_mostly_failed_document_is_an_error_and_not_charged(
    tmp_path: Path,
) -> None:
    from fastapi_mongo_base.tasks import TaskStatusEnum

    output, _, meter = await _run_di(tmp_path, _task(), pages=4, failed=[2, 3, 4])
    meter.assert_not_awaited()
    assert output.task_status == TaskStatusEnum.error
    assert "3 of 4 pages" in output.save_report.await_args.args[0]


@pytest.mark.unit
async def test_no_failed_pages_keeps_result_and_charge_unchanged(
    tmp_path: Path,
) -> None:
    output, estimate, _ = await _run_di(tmp_path, _task(), pages=4, failed=[])
    assert estimate.call_args.kwargs["pages"] == 4
    assert output.result == "body"


@pytest.mark.unit
async def test_degraded_pages_are_named_and_not_charged(tmp_path: Path) -> None:
    task = _task()
    output, estimate, meter = await _run_di(
        tmp_path, task, pages=4, failed=[], degraded=[2]
    )
    assert estimate.call_args.kwargs["pages"] == 3
    assert meter.await_args.kwargs["meta_data"]["degraded_pages"] == [2]
    assert output.provider_meta["degraded_pages"] == [2]
    assert "کیفیت" in output.result.splitlines()[0]
    assert "۲" in output.result.splitlines()[0]


@pytest.mark.document_intelligence
async def test_page_saves_stay_within_the_page_limit() -> None:
    # 2026-11-30 (AI-TOOLKIT-31): a 116-page PDF read in native mode finished
    # pages faster than Redis saved them; ~100 saves ran at once and filled
    # the Redis connection pool ("Too many connections"), so no page was saved.
    in_flight = 0
    peak = 0

    async def slow_save(*_args) -> None:
        nonlocal in_flight, peak
        in_flight += 1
        peak = max(peak, in_flight)
        await asyncio.sleep(0.01)
        in_flight -= 1

    async def instant(_self, page):
        return _ok(page)

    pipe = DocumentIntelligencePipeline(max_concurrent_pages=2)
    with (
        patch.object(DocumentIntelligencePipeline, "_process_page", instant),
        patch(
            "apps.ocr.document_intelligence.pipeline.checkpoint_store.load_pages",
            AsyncMock(return_value={}),
        ),
        patch(
            "apps.ocr.document_intelligence.pipeline.checkpoint_store.save_page",
            slow_save,
        ),
    ):
        await pipe.process(_pdf(20), "doc.pdf", task_uid="t1")
    pipe.cleanup()
    assert peak <= 2

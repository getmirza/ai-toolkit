"""A page no cloud model could read is read by local PaddleOCR, and marked."""

from io import BytesIO
from unittest.mock import AsyncMock, patch

import pymupdf
import pytest

from apps.ocr.document_intelligence.ast import PageAST
from apps.ocr.document_intelligence.pipeline import (
    DocumentIntelligencePipeline,
    PageStats,
)
from server.config import Settings

_LOCAL = "apps.ocr.document_intelligence.pipeline._read_locally"


def _pdf(pages: int) -> BytesIO:
    doc = pymupdf.open()
    for _ in range(pages):
        doc.new_page(width=300, height=400)
    buf = BytesIO(doc.tobytes())
    doc.close()
    return buf


async def _cloud(_self, page):
    if page.page_number == 2:
        error = RuntimeError("VLM returned empty content")
        raise error
    return (
        PageAST(page_number=page.page_number, nodes=[]),
        PageStats(page_number=page.page_number, layout_time=0.0, vlm_time=0.0),
    )


async def _run(local: AsyncMock | None, *, enabled: bool = True):
    saved = AsyncMock()
    pipe = DocumentIntelligencePipeline()
    with (
        patch.object(DocumentIntelligencePipeline, "_process_page", _cloud),
        patch.object(Settings, "ocr_local_rescue", enabled),
        patch(
            "apps.ocr.document_intelligence.pipeline.checkpoint_store.load_pages",
            AsyncMock(return_value={}),
        ),
        patch(
            "apps.ocr.document_intelligence.pipeline.checkpoint_store.save_page",
            saved,
        ),
        patch(_LOCAL, local),
    ):
        result = await pipe.process(_pdf(3), "doc.pdf", task_uid="t1")
    pipe.cleanup()
    return result, saved


@pytest.mark.document_intelligence
async def test_unread_page_is_read_locally_and_marked_degraded() -> None:
    local = AsyncMock(return_value="متن محلی")

    result, saved = await _run(local)

    stats = result.stats.pages[1]
    assert (stats.failed, stats.degraded) == (False, True)
    assert "متن محلی" in result.markdown
    assert [p.degraded for p in result.stats.pages] == [False, True, False]
    local.assert_awaited_once()
    # A resumed task asks the cloud models again, never reloads the weak read.
    assert sorted(c.args[1] for c in saved.await_args_list) == [1, 3]


@pytest.mark.document_intelligence
async def test_page_stays_failed_when_local_ocr_finds_no_text() -> None:
    result, _ = await _run(AsyncMock(return_value=None))

    assert [p.failed for p in result.stats.pages] == [False, True, False]
    assert not result.stats.pages[1].degraded


@pytest.mark.document_intelligence
async def test_page_stays_failed_when_local_ocr_breaks() -> None:
    result, _ = await _run(AsyncMock(side_effect=RuntimeError("no paddle")))

    assert [p.failed for p in result.stats.pages] == [False, True, False]


@pytest.mark.document_intelligence
async def test_local_ocr_is_not_used_when_switched_off() -> None:
    local = AsyncMock(return_value="x")

    result, _ = await _run(local, enabled=False)

    local.assert_not_awaited()
    assert result.stats.pages[1].failed

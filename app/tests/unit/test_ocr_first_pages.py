"""A file can be processed only up to the pages the user's credit covers."""

import base64
from io import BytesIO

import pymupdf
import pytest

from apps.ocr.schemas import OcrTaskSchema, OcrTaskSchemaCreate


def pdf_url(pages: int) -> str:
    with pymupdf.open() as document:
        for _ in range(pages):
            document.new_page()
        data = document.tobytes()
    return "data:application/pdf;base64," + base64.b64encode(data).decode()


async def page_count(task: OcrTaskSchemaCreate) -> int:
    content = await task.file_content()
    with pymupdf.open(stream=BytesIO(content.getvalue()), filetype="pdf") as document:
        return document.page_count


@pytest.mark.unit
@pytest.mark.asyncio
async def test_only_the_first_pages_are_processed_even_when_read_twice() -> None:
    task = OcrTaskSchemaCreate(file_url=pdf_url(9), max_pages=4)
    assert await page_count(task) == 4
    assert await page_count(task) == 4


@pytest.mark.unit
@pytest.mark.asyncio
async def test_without_a_limit_or_with_a_short_file_nothing_is_cut() -> None:
    assert await page_count(OcrTaskSchemaCreate(file_url=pdf_url(3))) == 3
    assert await page_count(OcrTaskSchemaCreate(file_url=pdf_url(3), max_pages=50)) == 3


@pytest.mark.unit
@pytest.mark.asyncio
async def test_the_stored_task_reads_the_same_cut_file() -> None:
    task = OcrTaskSchema(
        user_id="u", tenant_id="t", file_url=pdf_url(9), max_pages=2
    )
    assert await page_count(task) == 2


@pytest.mark.unit
@pytest.mark.asyncio
async def test_the_balance_is_compared_with_the_price_not_the_page_count() -> None:
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, patch

    from apps.ocr import services

    task = SimpleNamespace(uid="t", user_id="u", workspace_id=None)
    with (
        patch.object(services.finance, "estimate_ocr_cost", return_value=273.6),
        patch.object(services.finance, "check_quota", AsyncMock(return_value=228)),
    ):
        report = await services._short_of_coins(task, 228, "pipeline")
    assert report == "insufficient_quota:228:273.6"
    with (
        patch.object(services.finance, "estimate_ocr_cost", return_value=273.6),
        patch.object(services.finance, "check_quota", AsyncMock(return_value=274)),
    ):
        assert await services._short_of_coins(task, 228, "pipeline") is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_a_balance_equal_to_the_price_is_enough() -> None:
    from decimal import Decimal
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, patch

    from apps.ocr import services

    task = SimpleNamespace(uid="t", user_id="u", workspace_id=None)
    balance = AsyncMock(return_value=Decimal("8.4"))
    with patch.object(services.finance, "check_quota", balance):
        assert await services._short_of_coins(task, 7, "pipeline") is None


@pytest.mark.unit
@pytest.mark.asyncio
async def test_too_few_coins_is_not_reported_as_a_code_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """
    Regression (AI-TOOLKIT-3M): one user sent several files with 31.4 coins
    left. Each refusal was logged at ERROR, which filed one Sentry issue per
    file, although the user was told the price and the balance correctly.
    """
    import logging
    from decimal import Decimal
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, patch

    from apps.ocr import services

    task = SimpleNamespace(uid="t", user_id="u", workspace_id=None)
    balance = AsyncMock(return_value=Decimal("31.4018040000000001188"))
    with (
        caplog.at_level(logging.INFO),
        patch.object(services.finance, "check_quota", balance),
    ):
        report = await services._short_of_coins(task, 43, "pipeline")

    assert report == "insufficient_quota:31.4018040000000001188:51.6"
    refusals = [r for r in caplog.records if "Insufficient quota" in r.getMessage()]
    assert [r.levelno for r in refusals] == [logging.WARNING]

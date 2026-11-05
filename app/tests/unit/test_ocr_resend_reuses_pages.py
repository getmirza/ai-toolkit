"""
A resent document pays only for the pages no earlier attempt finished.

2026-10-31: one manhwa PDF was resent seven times and every attempt started
again from page 1. Pages are now saved under the content (file, owner,
options), so a resend continues; only an explicit refresh starts over.
"""

import asyncio
from collections.abc import Iterator
from unittest.mock import AsyncMock, patch

import fakeredis
import pytest
from PIL import Image

from apps.ocr import checkpoint_store, services
from apps.ocr.models import OcrTask
from apps.ocr.pipeline.engine import DocumentPipeline
from utils import content_cache

PAGES = 3
LAYOUT = f"pipeline:{PAGES}"


@pytest.fixture
def redis() -> Iterator[fakeredis.FakeAsyncRedis]:
    fake = fakeredis.FakeAsyncRedis(decode_responses=True)
    with patch.object(checkpoint_store, "get_redis", return_value=fake):
        yield fake


async def _task(**fields: object) -> OcrTask:
    return await OcrTask.create_item({
        "user_id": "u1", "tenant_id": "t1", "file_url": "https://media/f.pdf",
        "content_cache_key": "same-file", **fields,
    })  # fmt: skip


class _Ocr:
    """Count paid OCR calls; die (like an OOM kill) or fail at one call."""

    def __init__(self, die_at: int | None = None, fail_at: int | None = None) -> None:
        self.calls = 0
        self.die_at = die_at
        self.fail_at = fail_at

    async def __call__(self, _image: object, _element: object = None) -> str:
        self.calls += 1
        if self.calls == self.die_at:
            raise asyncio.CancelledError  # the process went away mid-page
        if self.calls == self.fail_at:
            raise ConnectionError  # the provider failed this page
        return f"text {self.calls}"


async def _run(task: OcrTask, ocr: _Ocr, layout: str = LAYOUT) -> str:
    pipeline = DocumentPipeline(
        enable_preprocessing=False,
        enable_layout=False,
        enable_normalization=False,
        pipeline_ocr_fn=ocr,
    )
    images = [Image.new("RGB", (50, 50)) for _ in range(PAGES)]
    pages_id = await checkpoint_store.pages_id(task, layout)
    return await pipeline._process_images(images, task_uid=pages_id)


async def _interrupted_then_failed(redis: fakeredis.FakeAsyncRedis) -> None:
    """First attempt: two pages paid for, then the service dies; task fails."""
    first = await _task()
    with pytest.raises(asyncio.CancelledError):
        await _run(first, _Ocr(die_at=PAGES))
    await services.save_error(first, "interrupted_repeatedly")


async def test_resend_pays_only_for_the_missing_page(
    db: None, redis: fakeredis.FakeAsyncRedis
) -> None:
    await _interrupted_then_failed(redis)

    resend = await _task()  # a new task: new uid, same content
    ocr = _Ocr()
    result = await _run(resend, ocr)

    assert ocr.calls == 1  # only page 3 goes to the provider
    assert "text 1" in result  # pages 1-2 come from the first attempt
    assert "text 2" in result

    await services.save_result(resend, result)
    # Done: the whole result is cached now, so the saved pages are dropped.
    assert not await redis.exists("ocr:pages:content:same-file")


async def test_explicit_refresh_runs_every_page_again(db: None, redis: object) -> None:
    await _interrupted_then_failed(redis)

    fresh = await _task(content_cache_key=None)
    with patch.object(content_cache, "cache_key", AsyncMock(return_value="same-file")):
        await content_cache.reuse_or_register(fresh, refresh=True)
    assert (await OcrTask.find_one({"uid": fresh.uid})).cache_refresh is True
    ocr = _Ocr()
    await _run(fresh, ocr)

    assert ocr.calls == PAGES


async def test_pages_cut_another_way_are_not_reused(db: None, redis: object) -> None:
    await _interrupted_then_failed(redis)

    resend = await _task()
    ocr = _Ocr()
    # e.g. a deploy now splits tall pages into more strips
    await _run(resend, ocr, layout=f"pipeline:{PAGES + 1}")

    assert ocr.calls == PAGES


async def test_running_task_keeps_pages_saved_before_this_change(
    db: None, redis: object
) -> None:
    task = await _task()
    await checkpoint_store.save_page(task.uid, 1, {"text": "old page", "assets": []})
    ocr = _Ocr()
    result = await _run(task, ocr)

    assert ocr.calls == PAGES - 1
    assert "old page" in result


async def test_a_failed_page_is_tried_again_by_the_resend(
    db: None, redis: object
) -> None:
    first = await _task()

    await _run(first, _Ocr(fail_at=2))  # page 2 errors, the rest is saved
    await services.save_error(first, "pages failed")

    resend = await _task()
    ocr = _Ocr()
    await _run(resend, ocr)
    assert ocr.calls == 1  # page 2 only

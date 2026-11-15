"""Content reuse contracts: isolation, single flight, expiry and fresh delivery."""

import asyncio
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest

from apps.transcribe.models import TranscribeTask
from apps.webpage.models import WebpageTask
from utils import content_cache

pytestmark = pytest.mark.unit
URL = "https://x.com/0xkichiro/status/2111811360002564501?s=20"


@pytest.fixture
def owner():
    return {"tenant_id": "tenant", "user_id": str(uuid4()), "workspace_id": "ws"}


@pytest.fixture(autouse=True)
def signals(monkeypatch):
    emit = AsyncMock()
    monkeypatch.setattr(TranscribeTask, "emit_signals", emit)
    monkeypatch.setattr(WebpageTask, "emit_signals", emit)
    return emit


async def make_task(owner, **kwargs):
    return await TranscribeTask.create_item({**owner, "file_url": URL, **kwargs})


@pytest.mark.parametrize("url", [
    URL, "https://twitter.com/another/status/2111811360002564501",
    "https://mobile.twitter.com/another/status/2111811360002564501?s=20&t=abc",
])
def test_x_share_variants_have_one_identity(url):
    assert content_cache.canonical_source(url) == "x:2111811360002564501"


@pytest.mark.parametrize("url", [
    "https://x.com.evil.test/a/status/2111811360002564501",
    "https://example.test/file?signature=one",
    "https://example.test/#/article/1",
    "https://x.com/a/status/2111811360002564501/photo/1",
])
def test_unknown_urls_and_content_selectors_are_preserved(url):
    assert content_cache.canonical_source(url) == url


async def test_completed_result_has_fresh_delivery_context(db, owner, signals):
    source = await make_task(owner, meta_data={"chat_id": "old"})
    assert not await content_cache.reuse_or_register(source)
    # Social download replaces this field; the original identity must survive.
    source.file_url = "https://media.test/owned/audio.mp3"
    source.result = "already extracted"
    source.task_status = "completed"
    source.usage_amount = 10
    source.usage_id = "old-charge"
    await source.save()
    target = await make_task(owner, meta_data={"chat_id": "new", "user_prompt": "new question"})
    assert await content_cache.reuse_or_register(target)
    assert await content_cache.resolve_follower(target)
    saved = await TranscribeTask.get(target.id)
    assert saved.uid != source.uid
    assert saved.result == source.result
    assert saved.task_status == "completed"
    assert saved.meta_data["chat_id"] == "new"
    assert saved.meta_data["user_prompt"] == "new question"
    assert saved.usage_amount == 0
    assert saved.usage_id is None
    signals.assert_awaited_once()


@pytest.mark.parametrize("changes", [
    {"user_id": "other"}, {"tenant_id": "other"}, {"workspace_id": "other"},
    {"model": "other"}, {"provider": "other"},
])
async def test_access_scope_and_processing_options_never_share(db, owner, changes):
    source = await make_task(owner)
    assert not await content_cache.reuse_or_register(source)
    target = await make_task({**owner, **changes})
    assert not await content_cache.reuse_or_register(target)


async def test_concurrent_duplicates_have_one_producer_and_survive_restart(db, owner, signals):
    tasks = [await make_task(owner) for _ in range(8)]
    reused = await asyncio.gather(*(content_cache.reuse_or_register(t) for t in tasks))
    assert reused.count(False) == 1
    source = tasks[reused.index(False)]
    source.task_status = "completed"
    source.result = "one provider result"
    await source.save()
    # Reconcile from persisted rows, with no request-local state.
    await content_cache.reconcile_once()
    for task in tasks:
        saved = await TranscribeTask.get(task.id)
        assert saved.task_status == "completed"
        assert saved.result == source.result
    assert signals.await_count == 7
    await content_cache.reconcile_once()
    assert signals.await_count == 7


@pytest.mark.parametrize("status,result", [("error", "provider failed"), ("completed", "  ")])
async def test_failed_or_empty_results_are_not_cached(db, owner, status, result):
    source = await make_task(owner)
    await content_cache.reuse_or_register(source)
    source.task_status, source.result = status, result
    await source.save()
    target = await make_task(owner)
    assert not await content_cache.reuse_or_register(target)


async def test_free_tier_result_is_not_reused_later(db, owner):
    source = await make_task(owner)
    await content_cache.reuse_or_register(source)
    source.task_status, source.result = "completed", "weak engine text"
    source.is_free_fallback, source.fallback_state = True, "completed"
    await source.save()
    target = await make_task(owner)
    assert not await content_cache.reuse_or_register(target)


async def test_waiter_of_a_free_tier_run_keeps_the_notice(db, owner):
    source, target = await make_task(owner), await make_task(owner)
    await content_cache.reuse_or_register(source)
    assert await content_cache.reuse_or_register(target)
    source.task_status, source.result = "completed", "weak engine text"
    source.is_free_fallback, source.fallback_tier = True, "grace"
    source.fallback_state, source.fallback_notice = "completed", "top up"
    await source.save()
    assert await content_cache.resolve_follower(target)
    saved = await TranscribeTask.get(target.id)
    assert saved.result == "weak engine text"
    assert saved.is_free_fallback
    assert saved.fallback_tier == "grace"
    assert saved.fallback_state == "completed"
    assert saved.fallback_notice == "top up"
    assert saved.usage_amount == 0


async def test_waiter_gets_the_same_speakers_as_the_source(db, owner):
    from apps.transcribe import speakers

    source, target = await make_task(owner), await make_task(owner)
    await content_cache.reuse_or_register(source)
    assert await content_cache.reuse_or_register(target)
    info = speakers.build(
        [speakers.Segment(start=0, end=150, speaker=1, text="متن")],
        audio_seconds=150,
        engine="soniox:stt-async-v5",
    )
    source.task_status, source.result = "completed", "متن"
    source.segments, source.speakers = info.segments, info.speakers
    source.diarization = info.diarization
    await source.save()
    assert await content_cache.resolve_follower(target)
    saved = await TranscribeTask.get(target.id)
    assert saved.segments == info.segments
    assert saved.speakers == info.speakers
    assert saved.diarization == info.diarization


async def test_a_soniox_model_upgrade_keeps_reusing_saved_transcripts(
    db, owner, monkeypatch
):
    source = await make_task(owner)
    assert not await content_cache.reuse_or_register(source)
    source.task_status, source.result = "completed", "old model text"
    await source.save()
    monkeypatch.setattr(content_cache.Settings, "soniox_async_model", "stt-async-v6")
    target = await make_task(owner)
    assert await content_cache.reuse_or_register(target)
    assert (await TranscribeTask.get(target.id)).cache_source_uid == source.uid


async def test_a_row_made_with_another_key_is_skipped_not_looped(db, owner):
    source = await make_task(owner)
    assert not await content_cache.reuse_or_register(source)
    source.task_status, source.result = "completed", "text"
    source.content_cache_key = "a key from older settings"
    await source.save()
    target = await make_task(owner)
    # Before the fix this looped forever: the row was found again and again.
    reused = await asyncio.wait_for(content_cache.reuse_or_register(target), 5)
    assert not reused
    assert (await TranscribeTask.get(target.id)).cache_source_uid is None


async def test_waiter_fails_clearly_when_source_fails(db, owner):
    source, target = await make_task(owner), await make_task(owner)
    await content_cache.reuse_or_register(source)
    assert await content_cache.reuse_or_register(target)
    source.task_status = "error"
    await source.save()
    assert await content_cache.resolve_follower(target)
    saved = await TranscribeTask.get(target.id)
    assert saved.task_status == "error"
    assert saved.task_report == "Cached source processing failed; retry the request"


async def test_waiter_timeout_is_terminal(db, owner):
    source, target = await make_task(owner), await make_task(owner)
    await content_cache.reuse_or_register(source)
    await content_cache.reuse_or_register(target)
    assert await content_cache.resolve_follower(
        target, now=datetime.now(UTC) + timedelta(hours=25)
    )
    assert (await TranscribeTask.get(target.id)).task_status == "error"


async def test_refresh_and_expiry_start_new_processing(db, owner):
    source = await make_task(owner)
    await content_cache.reuse_or_register(source)
    source.task_status, source.result = "completed", "old"
    await source.save()
    target = await make_task(owner)
    assert not await content_cache.reuse_or_register(target, refresh=True)
    later = await make_task(owner)
    assert not await content_cache.reuse_or_register(
        later, now=datetime.now(UTC) + timedelta(days=31)
    )


async def test_legacy_successful_url_result_is_reused(db, owner):
    source = await make_task(owner, file_url=URL.split("?")[0], result="legacy", task_status="completed")
    target = await make_task(owner)
    assert await content_cache.reuse_or_register(target)
    await content_cache.resolve_follower(target)
    assert (await TranscribeTask.get(target.id)).result == source.result


async def test_webpage_expires_after_one_hour(db, owner):
    source = await WebpageTask.create_item({**owner, "url": "https://example.test/news"})
    await content_cache.reuse_or_register(source)
    source.task_status, source.result = "completed", "news"
    await source.save()
    target = await WebpageTask.create_item({**owner, "url": source.url})
    assert not await content_cache.reuse_or_register(
        target, now=datetime.now(UTC) + timedelta(hours=2)
    )


async def test_media_file_ids_with_same_sha256_share_cache_identity(db, owner, monkeypatch):
    monkeypatch.setattr(content_cache.Settings, "media_base_url", "http://media.test/api/media/v1/")
    monkeypatch.setattr(content_cache.Settings, "media_api_key", "test-key")

    class MediaHead:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def head(self, path, params):
            assert params == {"details": "true"}
            return MagicMock(status_code=200, headers={"etag": f'"{"a" * 64}"'})

    monkeypatch.setattr(content_cache.httpx, "AsyncClient", lambda **kwargs: MediaHead())
    first = await make_task(owner, file_url="http://media.test/api/media/v1/f/00000000-0000-0000-0000-000000000001/file.ogg")
    second = await make_task(owner, file_url="http://media.test/api/media/v1/f/00000000-0000-0000-0000-000000000002/file.ogg")
    assert await content_cache.cache_key(first) == await content_cache.cache_key(second)


async def test_media_hash_lookup_fails_open_to_normal_url_identity(db, owner, monkeypatch):
    monkeypatch.setattr(content_cache.Settings, "media_base_url", "http://media.test/api/media/v1/")
    monkeypatch.setattr(content_cache.Settings, "media_api_key", "test-key")

    class FailedHead:
        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def head(self, path, params):
            return MagicMock(status_code=403, headers={})

    monkeypatch.setattr(content_cache.httpx, "AsyncClient", lambda **kwargs: FailedHead())
    first = await make_task(owner, file_url="http://media.test/api/media/v1/f/00000000-0000-0000-0000-000000000001/file.ogg")
    second = await make_task(owner, file_url="http://media.test/api/media/v1/f/00000000-0000-0000-0000-000000000002/file.ogg")
    assert await content_cache.cache_key(first) != await content_cache.cache_key(second)


async def test_two_reconcilers_deliver_only_once(db, owner, signals):
    source, target = await make_task(owner), await make_task(owner)
    await content_cache.reuse_or_register(source)
    await content_cache.reuse_or_register(target)
    source.task_status, source.result = "completed", "done"
    await source.save()
    copies = [await TranscribeTask.get(target.id) for _ in range(2)]
    results = await asyncio.gather(*(content_cache.resolve_follower(t) for t in copies))
    assert results.count(True) == 1
    signals.assert_awaited_once()


async def test_hedged_result_is_not_reused_later(db, owner):
    source = await make_task(owner)
    await content_cache.reuse_or_register(source)
    source.task_status, source.result = "completed", "backup engine text"
    source.meta_data = {**(source.meta_data or {}), "hedged": True, "served_by": "shenava"}
    await source.save()
    target = await make_task(owner)
    assert not await content_cache.reuse_or_register(target)


async def test_waiter_of_a_hedged_run_gets_the_backup_note(db, owner):
    source, target = await make_task(owner), await make_task(owner, meta_data={"chat_id": 7})
    await content_cache.reuse_or_register(source)
    assert await content_cache.reuse_or_register(target)
    source.task_status, source.result = "completed", "backup engine text"
    source.meta_data = {**(source.meta_data or {}), "hedged": True, "served_by": "shenava"}
    await source.save()
    assert await content_cache.resolve_follower(target)
    saved = await TranscribeTask.get(target.id)
    assert saved.result == "backup engine text"
    assert saved.meta_data["hedged"] is True
    assert saved.meta_data["served_by"] == "shenava"
    assert saved.meta_data["chat_id"] == 7  # its own routing is kept


async def test_ocr_tasks_get_a_cache_key(db, owner):
    """Regression: the OCR key once read a removed setting and failed every OCR request."""
    from apps.ocr.models import OcrTask
    from apps.ocr.refine import refine_model_chain

    first = await OcrTask.create_item({**owner, "file_url": "https://media.test/f.pdf"})
    second = await OcrTask.create_item({**owner, "file_url": "https://media.test/f.pdf"})
    key = await content_cache.cache_key(first)
    assert key == await content_cache.cache_key(second)
    assert refine_model_chain().models


@pytest.mark.parametrize("state", ["needs_choice", "choosing", "declined"])
async def test_task_waiting_for_free_tier_choice_is_not_a_cache_source(db, owner, state):
    """A resend of the file after a top-up must not wait on a parked task."""
    source = await make_task(owner)
    await content_cache.reuse_or_register(source)
    source.task_status = "init"
    source.fallback_state = state
    await source.save()
    target = await make_task(owner)
    assert not await content_cache.reuse_or_register(target)

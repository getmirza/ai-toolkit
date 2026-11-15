"""A realtime task whose late audio upload never ended is settled."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from apps.transcribe import realtime
from apps.transcribe.models import TranscribeTask

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


async def _task(file_url: str) -> TranscribeTask:
    return await TranscribeTask.create_item({
        "tenant_id": "tenant",
        "user_id": str(uuid4()),
        "file_url": file_url,
        "result": "سلام",
        "task_status": realtime.TaskStatusEnum.completed,
        "meta_data": {"realtime": True, "audio_pending": True},
    })


async def test_pending_audio_is_settled_after_the_wait(db: None) -> None:
    lost = await _task(realtime.REALTIME_AUDIO_PENDING)
    saved = await _task("https://media.test/a.ogg")
    later = datetime.now(UTC) + timedelta(hours=1)

    assert await realtime.settle_pending_audio() == 0  # still fresh
    assert await realtime.settle_pending_audio(later) == 1

    got = await TranscribeTask.get_by_uid(lost.uid)
    assert got is not None
    assert got.file_url == "realtime://missing-audio"
    assert got.task_status == realtime.TaskStatusEnum.completed
    assert got.result == "سلام"
    assert got.meta_data["audio_saved"] is False
    assert "audio_pending" not in got.meta_data
    other = await TranscribeTask.get_by_uid(saved.uid)
    assert other is not None and other.file_url == "https://media.test/a.ogg"

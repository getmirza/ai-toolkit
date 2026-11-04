"""Live transcriptions: sentence times at once, our speakers in the background."""

import asyncio
from unittest.mock import AsyncMock, patch
from uuid import uuid4

import pytest

from apps.transcribe import diarizer, live_speakers
from apps.transcribe.models import TranscribeTask
from apps.transcribe.speakers import Turn

pytestmark = pytest.mark.unit

TOKENS = [
    {"text": " الو.", "start_ms": 0, "end_ms": 1500},
    {"text": "<end>"},  # no times: dropped
    {"text": " سلام.", "start_ms": 2500, "end_ms": 3500},
]
TWO_SPEAKERS = [Turn(0, 2000, 1), Turn(2000, 5000, 2)]


@pytest.fixture
def diarizer_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(diarizer.Settings, "diarizer_base_url", "http://diar")
    diarizer._running.clear()


@pytest.fixture(autouse=True)
def no_webhooks(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    emit = AsyncMock()
    monkeypatch.setattr(TranscribeTask, "emit_signals", emit)
    return emit


async def _live_task(seconds: float) -> TranscribeTask:
    return await TranscribeTask.create_item({
        "tenant_id": "tenant",
        "user_id": str(uuid4()),
        "file_url": f"http://media:8000/api/media/v1/f/{uuid4()}/live.ogg",
        "provider": "soniox",
        "model": "stt-rt-v5",
        "result": "الو. سلام.",
        "audio_duration_seconds": seconds,
        "task_status": "completed",
    })


def test_word_times_count_from_the_session_start() -> None:
    words = live_speakers.timed_words(TOKENS, offset_ms=60_000)

    assert [(w.text, w.start_ms, w.end_ms) for w in words] == [
        (" الو.", 60_000, 61_500),
        (" سلام.", 62_500, 63_500),
    ]


async def test_a_long_live_task_gets_times_now_and_speakers_later(
    db: None, diarizer_on: None, no_webhooks: AsyncMock
) -> None:
    task = await _live_task(600)
    words = live_speakers.timed_words(TOKENS, 0)
    turns = asyncio.Event()

    async def diarized(_: TranscribeTask) -> list[Turn]:
        await turns.wait()
        return TWO_SPEAKERS

    with patch.object(diarizer, "turns_for", diarized):
        await live_speakers.add(task, words, model="stt-rt-v5")

        first = await TranscribeTask.get_by_uid(task.uid)
        assert first is not None and first.diarization is not None
        assert first.diarization.status == "pending"
        assert [s.speaker for s in first.segments or []] == [1, 1]

        turns.set()
        await asyncio.gather(*diarizer._follow_ups)

    final = await TranscribeTask.get_by_uid(task.uid)
    assert final is not None and final.diarization is not None
    assert final.diarization.status == "done"
    assert final.diarization.engine == diarizer.ENGINE
    assert [s.speaker for s in final.segments or []] == [1, 2]
    no_webhooks.assert_not_awaited()


async def test_a_failed_diarizer_leaves_times_with_one_speaker(
    db: None, diarizer_on: None
) -> None:
    task = await _live_task(600)
    with patch.object(diarizer, "turns_for", AsyncMock(return_value=None)):
        await live_speakers.add(task, live_speakers.timed_words(TOKENS, 0), model="m")
        await asyncio.gather(*diarizer._follow_ups)

    final = await TranscribeTask.get_by_uid(task.uid)
    assert final is not None and final.diarization is not None
    assert final.diarization.status == "failed"
    assert final.diarization.reason == "diarizer_unavailable"
    assert len(final.segments or []) == 2


async def test_a_short_live_task_has_times_and_no_diarizer_run(
    db: None, diarizer_on: None
) -> None:
    task = await _live_task(40)
    with patch.object(diarizer, "turns_for", AsyncMock()) as run:
        await live_speakers.add(task, live_speakers.timed_words(TOKENS, 0), model="m")

    run.assert_not_awaited()
    saved = await TranscribeTask.get_by_uid(task.uid)
    assert saved is not None and saved.diarization is not None
    assert saved.diarization.status == "skipped"


async def test_a_save_failure_never_reaches_the_live_session(
    diarizer_on: None,
) -> None:
    task = AsyncMock(uid="t1", audio_duration=600.0)
    task.save.side_effect = RuntimeError("db down")

    await live_speakers.add(task, live_speakers.timed_words(TOKENS, 0), model="m")


async def test_start_runs_add_in_the_background(diarizer_on: None) -> None:
    task = AsyncMock(uid="t2", audio_duration=40.0)
    with patch.object(live_speakers, "add", AsyncMock()) as add:
        live_speakers.start(task, [], model="m")
        await asyncio.gather(*live_speakers._jobs)

    add.assert_awaited_once()

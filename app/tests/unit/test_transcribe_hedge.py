"""A slow Soniox job on a short voice is hedged with Shenava; one result wins."""

from io import BytesIO
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi_mongo_base.tasks import TaskStatusEnum

from apps.transcribe import hedge, services
from apps.transcribe.free_engine import SidecarResult, UnsupportedLanguageError
from apps.transcribe.models import TranscribeTask


@pytest.fixture
def hedge_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(hedge.Settings, "transcribe_hedge_after_seconds", 0.01)
    monkeypatch.setattr(hedge.Settings, "transcribe_hedge_max_audio_seconds", 120.0)
    monkeypatch.setattr(hedge.Settings, "free_stt_base_url", "http://stt")


async def _task(db: None, **extra: object) -> TranscribeTask:
    task = await TranscribeTask.create_item({
        "user_id": "u1", "tenant_id": "t1", "file_url": "https://media/v.ogg",
        "provider": "soniox", "audio_duration_seconds": 23.0, **extra,
    })  # fmt: skip
    task.task_status = TaskStatusEnum.processing
    task.transcription_job_id = "soniox-job"
    await task.save()
    return task


def test_only_short_standard_voices_are_hedged(hedge_on: None) -> None:
    def make(**attrs: object) -> MagicMock:
        t = MagicMock(provider="soniox", audio_duration=23.0)
        for k, v in attrs.items():
            setattr(t, k, v)
        return t

    assert hedge.wanted(make())
    assert not hedge.wanted(make(audio_duration=600.0))  # long audio
    assert not hedge.wanted(make(audio_duration=0.0))  # unknown length
    assert not hedge.wanted(make(provider="shenava"))  # already economy
    with patch.object(hedge.Settings, "transcribe_hedge_after_seconds", 0):
        assert not hedge.wanted(make())  # switched off


def test_needs_the_shenava_sidecar(hedge_on: None, monkeypatch) -> None:
    monkeypatch.setattr(hedge.Settings, "free_stt_base_url", None)
    assert not hedge.wanted(MagicMock(provider="soniox", audio_duration=23.0))


async def test_one_claim_wins(db: None) -> None:
    task = await _task(db)
    assert await hedge.claim(task.uid, hedge.SHENAVA)
    assert not await hedge.claim(task.uid, hedge.SONIOX)
    assert await hedge.claim(task.uid, hedge.SHENAVA)  # same winner may retry


async def test_finished_task_cannot_be_claimed(db: None) -> None:
    task = await _task(db)
    task.task_status = TaskStatusEnum.completed
    await task.save()
    assert not await hedge.claim(task.uid, hedge.SHENAVA)


def _engine(text: str = "سلام دنیا", duration: float = 23.5) -> MagicMock:
    engine = MagicMock(model="shenava-koochik-v1.0")
    engine.transcribe_result = AsyncMock(
        return_value=SidecarResult(text, duration, [], "fa", "shenava-koochik-v1.0")
    )
    return engine


async def test_shenava_wins_a_slow_soniox_and_bills_economy(db: None, hedge_on: None) -> None:
    task = await _task(db)
    meter = AsyncMock(return_value=MagicMock(amount=0.05, uid="usage-1"))
    with (
        patch("apps.transcribe.free_engine.get_engine", return_value=_engine()),
        patch.object(TranscribeTask, "file_content", AsyncMock(return_value=BytesIO(b"OGG"))),
        patch.object(hedge.finance, "meter_cost", meter),
        patch.object(services, "maybe_structure_long_transcript", AsyncMock(return_value=None)),
        patch.object(TranscribeTask, "emit_signals", AsyncMock()),  # no webhook
    ):
        await hedge._hedge(task.uid)
    assert meter.await_args.kwargs["meta_data"]["provider"] == "shenava"
    stored = await TranscribeTask.find_one({"uid": task.uid})
    assert stored.completion_claim == "shenava"
    assert stored.meta_data["served_by"] == "shenava"


async def test_soniox_finishing_first_leaves_hedge_unbilled(db: None, hedge_on: None) -> None:
    task = await _task(db)
    await hedge.claim(task.uid, hedge.SONIOX)  # Soniox webhook got there first
    meter = AsyncMock()
    with (
        patch("apps.transcribe.free_engine.get_engine", return_value=_engine()),
        patch.object(TranscribeTask, "file_content", AsyncMock(return_value=BytesIO(b"OGG"))),
        patch.object(hedge.finance, "meter_cost", meter),
    ):
        await hedge._hedge(task.uid)
    meter.assert_not_awaited()


async def test_late_soniox_webhook_after_hedge_bills_nothing(db: None) -> None:
    from soniox.types import TranscriptionJobStatus, TranscriptionWebhook

    task = await _task(db)
    await hedge.claim(task.uid, hedge.SHENAVA)
    task = await TranscribeTask.find_one({"uid": task.uid})
    meter = AsyncMock()
    with patch.object(services.finance, "meter_cost", meter):
        out = await services.process_transcription_webhook(
            task,
            TranscriptionWebhook(id="soniox-job", status=TranscriptionJobStatus.COMPLETED),
        )
    meter.assert_not_awaited()
    assert out.task_status != TaskStatusEnum.completed


async def test_soniox_error_waits_while_hedge_runs(db: None) -> None:
    task = await _task(db)
    hedge.running.add(task.uid)
    try:
        out = await services.process_error_webhook(task, "Transcription job status is error")
    finally:
        hedge.running.discard(task.uid)
    assert out.task_status != TaskStatusEnum.error
    stored = await TranscribeTask.find_one({"uid": task.uid})
    assert stored.meta_data["held_soniox_error"] == "Transcription job status is error"


async def test_failed_hedge_applies_the_held_soniox_error(db: None, hedge_on: None) -> None:
    task = await _task(db, meta_data={"held_soniox_error": "boom"})
    engine = _engine()
    engine.transcribe_result = AsyncMock(side_effect=RuntimeError)
    applied = AsyncMock()
    with (
        patch("apps.transcribe.free_engine.get_engine", return_value=engine),
        patch.object(TranscribeTask, "file_content", AsyncMock(return_value=BytesIO(b"OGG"))),
        patch.object(services, "process_error_webhook", applied),
    ):
        await hedge._hedge(task.uid)
    assert applied.await_args.args[1] == "boom"


async def test_hedge_on_another_language_leaves_the_task_to_soniox(
    db: None, hedge_on: None
) -> None:
    """Before 2026-10-31 the Persian model could win the race with nonsense."""
    task = await _task(db)
    engine = _engine()
    engine.transcribe_result = AsyncMock(side_effect=UnsupportedLanguageError("ar"))
    meter = AsyncMock()
    with (
        patch("apps.transcribe.free_engine.get_engine", return_value=engine),
        patch.object(TranscribeTask, "file_content", AsyncMock(return_value=BytesIO(b"OGG"))),
        patch.object(hedge.finance, "meter_cost", meter),
    ):
        await hedge._hedge(task.uid)
    meter.assert_not_awaited()
    stored = await TranscribeTask.find_one({"uid": task.uid})
    assert stored.completion_claim != "shenava"
    assert stored.task_status not in {TaskStatusEnum.completed, "completed"}

"""Unit tests for the webhook-independent transcription reconciler."""

from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from soniox.types import TranscriptionJobStatus

from apps.transcribe import reconciler

NOW = datetime(2026, 10, 16, 12, 0, tzinfo=UTC)


def _task(*, age_seconds: float = 600, uid: str = "t1") -> MagicMock:
    task = MagicMock()
    task.uid = uid
    task.transcription_job_id = f"job-{uid}"
    task.created_at = (NOW - timedelta(seconds=age_seconds)).replace(tzinfo=None)
    return task


def _job(status: TranscriptionJobStatus, error: str | None = None) -> MagicMock:
    job = MagicMock()
    job.id = "job-t1"
    job.status = status
    job.error_message = error
    return job


def _soniox(job: MagicMock) -> MagicMock:
    client = MagicMock()
    client.get_transcription_job_async = AsyncMock(return_value=job)
    return client


@pytest.mark.unit
class TestReconcileTask:
    """One stale task is settled from the Soniox job state."""

    async def test_completed_job_is_finished_without_webhook(self) -> None:
        task = _task()
        job = _job(TranscriptionJobStatus.COMPLETED)
        with (
            patch.object(
                reconciler.services, "get_soniox_client", return_value=_soniox(job)
            ),
            patch.object(
                reconciler.services, "process_transcription_webhook", AsyncMock()
            ) as finish,
        ):
            outcome = await reconciler.reconcile_task(task, now=NOW)

        assert outcome == "completed"
        webhook = finish.await_args.args[1]
        assert webhook.id == "job-t1"
        assert webhook.status == TranscriptionJobStatus.COMPLETED

    async def test_errored_job_is_saved_as_error(self) -> None:
        task = _task()
        job = _job(TranscriptionJobStatus.ERROR, error="bad audio")
        with (
            patch.object(
                reconciler.services, "get_soniox_client", return_value=_soniox(job)
            ),
            patch.object(reconciler.services, "save_error", AsyncMock()) as save,
        ):
            outcome = await reconciler.reconcile_task(task, now=NOW)

        assert outcome == "failed"
        save.assert_awaited_once_with(
            task, "transcription_job_failed", error_message="bad audio"
        )

    async def test_running_job_is_left_alone(self) -> None:
        task = _task(age_seconds=600)
        job = _job(TranscriptionJobStatus.PROCESSING)
        with (
            patch.object(
                reconciler.services, "get_soniox_client", return_value=_soniox(job)
            ),
            patch.object(reconciler.services, "save_error", AsyncMock()) as save,
        ):
            outcome = await reconciler.reconcile_task(task, now=NOW)

        assert outcome == "pending"
        save.assert_not_awaited()

    async def test_job_running_past_max_age_expires(self) -> None:
        task = _task(age_seconds=reconciler.Settings.transcribe_reconcile_max_age_seconds + 1)
        job = _job(TranscriptionJobStatus.PROCESSING)
        with (
            patch.object(
                reconciler.services, "get_soniox_client", return_value=_soniox(job)
            ),
            patch.object(reconciler.services, "save_error", AsyncMock()) as save,
        ):
            outcome = await reconciler.reconcile_task(task, now=NOW)

        assert outcome == "expired"
        save.assert_awaited_once_with(task, "transcription_timeout")


@pytest.mark.unit
class TestReconcileOnce:
    """A pass visits each stale task and survives per-task failures."""

    async def test_counts_outcomes_and_isolates_failures(self) -> None:
        tasks = [_task(uid="a"), _task(uid="b"), _task(uid="c")]
        query = MagicMock()
        query.limit.return_value.to_list = AsyncMock(return_value=tasks)

        async def fake_reconcile(task: MagicMock, *, now: datetime) -> str:
            if task.uid == "b":
                raise RuntimeError("soniox down")
            return "completed"

        with (
            patch.object(reconciler.TranscribeTask, "find", return_value=query),
            patch.object(reconciler, "reconcile_task", side_effect=fake_reconcile),
        ):
            counts = await reconciler.reconcile_once(now=NOW)

        assert counts == {"completed": 2, "pending": 1}

    async def test_query_only_selects_stale_processing_tasks_with_job(self) -> None:
        query = MagicMock()
        query.limit.return_value.to_list = AsyncMock(return_value=[])
        with patch.object(
            reconciler.TranscribeTask, "find", return_value=query
        ) as find:
            await reconciler.reconcile_once(now=NOW)

        flt = find.call_args.args[0]
        assert flt["task_status"] == "processing"
        assert flt["transcription_job_id"] == {"$nin": [None, ""]}
        assert flt["updated_at"]["$lt"] < NOW


@pytest.mark.unit
class TestRunner:
    """The lifespan worker honours the feature flag."""

    async def test_disabled_returns_immediately(self) -> None:
        with (
            patch.object(reconciler.Settings, "transcribe_reconcile_enabled", False),
            patch.object(reconciler, "reconcile_once", AsyncMock()) as run,
        ):
            await reconciler.run_transcribe_reconciler()

        run.assert_not_awaited()

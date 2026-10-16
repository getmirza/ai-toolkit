"""Toolkit task timing: success, failure, retry, duplicates, chains, webhook gaps."""

from __future__ import annotations

import logging
from collections.abc import Iterator
from datetime import UTC, datetime, timedelta
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi_mongo_base.tasks import TaskLogRecord, TaskStatusEnum
from pydantic import BaseModel

from utils import task_metrics as tm
from utils.prom import CONTENT_TYPE, REGISTRY
from utils.stored_task import StoredTaskMixin

TRACE = "0192f3a4-5b6c-7d8e-9f01-23456789abcd"
SECRET = "private prompt the user typed"


class OcrTask(StoredTaskMixin, BaseModel):
    """Stand-in task document; the class name selects the ``ocr`` label."""

    uid: str = "t-1"
    meta_data: dict | None = None
    created_at: datetime | None = None
    saves: int = 0

    async def save(self) -> None:
        self.saves += 1


class StrangeTask(OcrTask):
    """A class the metrics module does not know."""


def make(**kwargs: object) -> OcrTask:
    kwargs.setdefault("created_at", datetime.now(UTC) - timedelta(seconds=3))
    kwargs.setdefault("meta_data", {"trace_id": TRACE, "text": SECRET})
    return OcrTask(**kwargs)  # type: ignore[arg-type]


@pytest.fixture(autouse=True)
def fresh_metrics() -> Iterator[None]:
    REGISTRY.clear()
    tm._mono.clear()
    yield
    REGISTRY.clear()
    tm._mono.clear()


@pytest.fixture
def webhook() -> Iterator[AsyncMock]:
    """Replace the HTTP POST the library webhook sender uses."""
    post = AsyncMock(
        return_value=httpx.Response(200, json={"status": "accepted"}, request=httpx.Request("POST", "http://bot/hook"))
    )
    with patch.object(httpx.AsyncClient, "post", post):
        yield post


def count(stage: str, outcome: str, task_type: str = "ocr") -> float:
    return tm.STAGE_SECONDS.count(task_type=task_type, stage=stage, outcome=outcome)


async def test_success_records_queue_process_terminal_and_timeline(webhook: AsyncMock) -> None:
    task = make(webhook_url="http://bot/hook", meta_data={"trace_id": TRACE, "task_attempt": 1})
    await task.update_and_emit(task_status=TaskStatusEnum.processing)
    await task.update_and_emit(task_status=TaskStatusEnum.completed)

    assert count("queue", "ok") == 1
    assert 2.5 < tm.STAGE_SECONDS.total(task_type="ocr", stage="queue", outcome="ok") < 6
    assert count("process", "completed") == 1
    assert tm.TERMINAL_TOTAL.value(task_type="ocr", outcome="completed") == 1
    assert count("webhook_delivery", "ok") == 1
    assert tm.WEBHOOK_TOTAL.value(task_type="ocr", outcome="ok") >= 1
    line = task.task_timeline
    assert line is not None
    assert (line["task_uid"], line["trace_id"], line["attempt"]) == ("t-1", TRACE, "1")
    for key in ("created_utc", "started_utc", "terminal_utc"):
        assert line[key].endswith("+00:00")
    assert line["terminal_status"] == "completed"
    assert task.saves >= 2  # the timeline is persisted with the status


async def test_failure_counts_as_failed(webhook: AsyncMock) -> None:
    task = make(webhook_url="http://bot/hook")
    await task.update_and_emit(task_status=TaskStatusEnum.processing)
    await task.update_and_emit(task_status=TaskStatusEnum.error, task_report="boom")
    assert tm.TERMINAL_TOTAL.value(task_type="ocr", outcome="failed") == 1
    assert count("process", "failed") == 1


async def test_retry_attempt_and_restart_fallback_to_utc(webhook: AsyncMock) -> None:
    task = make(meta_data={"trace_id": TRACE, "task_attempt": 2})
    await task.update_and_emit(task_status=TaskStatusEnum.processing)
    assert task.task_timeline["attempt"] == "2"  # type: ignore[index]

    # Simulate a restart: monotonic marks are gone, the stored UTC start remains.
    tm._mono.clear()
    task.task_timeline["started_utc"] = (datetime.now(UTC) - timedelta(seconds=90)).isoformat()  # type: ignore[index]
    await task.update_and_emit(task_status=TaskStatusEnum.completed)
    assert 89 < tm.STAGE_SECONDS.total(task_type="ocr", stage="process", outcome="completed") < 95


async def test_process_uses_monotonic_clock_when_start_seen_here(webhook: AsyncMock) -> None:
    task = make()
    await task.update_and_emit(task_status=TaskStatusEnum.processing)
    # A wall-clock jump must not distort the duration.
    task.task_timeline["started_utc"] = (datetime.now(UTC) - timedelta(hours=5)).isoformat()  # type: ignore[index]
    await task.update_and_emit(task_status=TaskStatusEnum.completed)
    assert tm.STAGE_SECONDS.total(task_type="ocr", stage="process", outcome="completed") < 2


async def test_duplicate_terminal_emit_counts_once(webhook: AsyncMock) -> None:
    task = make(webhook_url="http://bot/hook")
    await task.update_and_emit(task_status=TaskStatusEnum.processing)
    await task.update_and_emit(task_status=TaskStatusEnum.completed)
    first = task.task_timeline["terminal_utc"]  # type: ignore[index]
    await task.save_and_emit()  # a redelivered provider callback re-emits
    assert tm.TERMINAL_TOTAL.value(task_type="ocr", outcome="completed") == 1
    assert count("process", "completed") == 1
    assert tm.DUPLICATE_TERMINAL_TOTAL.value(task_type="ocr") == 1
    assert task.task_timeline["terminal_utc"] == first  # type: ignore[index]


async def test_chained_task_records_parent_and_attempt(webhook: AsyncMock) -> None:
    child = make(
        uid="child-1",
        meta_data={"trace_id": TRACE, "task_uid": "parent-1", "task_attempt": 1},
    )
    await child.update_and_emit(task_status=TaskStatusEnum.processing)
    assert child.task_timeline["parent_task_uid"] == "parent-1"  # type: ignore[index]
    assert child.task_timeline["trace_id"] == TRACE  # type: ignore[index]


async def test_provider_stage_only_when_a_provider_job_was_registered(webhook: AsyncMock) -> None:
    plain = make(uid="plain")
    await plain.update_and_emit(task_status=TaskStatusEnum.processing)
    await plain.update_and_emit(task_status=TaskStatusEnum.completed)
    assert count("provider", "completed") == 0

    external = make(uid="ext")
    tm.mark_started(external, provider="soniox")
    external.task_status = TaskStatusEnum.processing
    await external.save()  # transcribe persists with a bare save()
    await external.update_and_emit(task_status=TaskStatusEnum.completed)
    assert count("provider", "completed") == 1
    assert count("process", "completed") == 2
    assert count("queue", "ok") == 2


async def test_missing_start_mark_is_a_gap_not_a_zero(webhook: AsyncMock) -> None:
    task = make()
    await task.update_and_emit(task_status=TaskStatusEnum.completed)
    assert count("process", "completed") == 0
    assert tm.GAPS_TOTAL.value(reason="no_start_mark") == 1
    assert tm.TERMINAL_TOTAL.value(task_type="ocr", outcome="completed") == 1


async def test_webhook_failure_is_visible(monkeypatch: pytest.MonkeyPatch) -> None:
    async def refuse(self: object, **kwargs: object) -> httpx.Response:
        raise httpx.ConnectError("bot down")

    monkeypatch.setattr(httpx.AsyncClient, "post", refuse)
    task = make(webhook_url="http://bot/hook")
    await task.update_and_emit(task_status=TaskStatusEnum.processing)
    await task.update_and_emit(task_status=TaskStatusEnum.completed)
    assert count("webhook_delivery", "error") == 1
    assert count("webhook_delivery", "ok") == 0
    assert tm.WEBHOOK_TOTAL.value(task_type="ocr", outcome="error") == 1
    assert any(isinstance(r, TaskLogRecord) and r.log_type == "webhook_error" for r in task.task_logs)


async def test_task_without_webhook_has_no_delivery_stage(webhook: AsyncMock) -> None:
    task = make()
    await task.update_and_emit(task_status=TaskStatusEnum.processing)
    await task.update_and_emit(task_status=TaskStatusEnum.completed)
    assert tm.WEBHOOK_TOTAL.value(task_type="ocr", outcome="none") == 1
    assert count("webhook_delivery", "ok") == 0
    webhook.assert_not_awaited()


async def test_progress_emits_do_not_record_terminal_or_webhook_time(webhook: AsyncMock) -> None:
    task = make(webhook_url="http://bot/hook")
    await task.update_and_emit(task_status=TaskStatusEnum.processing)
    await task.update_and_emit(task_progress=40)
    assert tm.TERMINAL_TOTAL.value(task_type="ocr", outcome="completed") == 0
    assert count("webhook_delivery", "ok") == 0


async def test_unknown_task_class_is_other_and_counted(webhook: AsyncMock) -> None:
    task = StrangeTask()
    task.created_at = datetime.now(UTC)
    await task.update_and_emit(task_status=TaskStatusEnum.processing)
    assert tm.GAPS_TOTAL.value(reason="unknown_task_type") >= 1
    assert 'task_type="other"' in REGISTRY.render()


async def test_metrics_failure_never_breaks_the_task(webhook: AsyncMock) -> None:
    task = make()
    with patch.object(tm, "_record", side_effect=RuntimeError("bug")):
        await task.update_and_emit(task_status=TaskStatusEnum.processing)
    assert task.task_status == TaskStatusEnum.processing
    assert task.saves >= 1


async def test_labels_and_logs_hold_no_ids_or_content(
    webhook: AsyncMock, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    task = make(uid="secret-task-uid", webhook_url="http://bot/hook")
    await task.update_and_emit(task_status=TaskStatusEnum.processing)
    await task.update_and_emit(task_status=TaskStatusEnum.completed)
    body = REGISTRY.render()
    for forbidden in ("secret-task-uid", SECRET, TRACE, "bot/hook"):
        assert forbidden not in body
        assert forbidden not in caplog.text


def test_every_stored_task_class_has_a_label_or_is_declared_unmeasured() -> None:
    """Fail when a new task type appears so nobody assumes it is measured."""
    from fastapi_mongo_base.utils.basic import get_all_subclasses

    import apps.converter.task_models  # ruff: ignore[F401]
    import apps.imagination.models  # ruff: ignore[F401]
    import apps.language.promptic.models  # ruff: ignore[F401]
    import apps.language.translate.models  # ruff: ignore[F401]
    import apps.ocr.models  # ruff: ignore[F401]
    import apps.texttospeech.models  # ruff: ignore[F401]
    import apps.transcribe.models  # ruff: ignore[F401]
    import apps.videogen.models  # ruff: ignore[F401]
    import apps.voicemorph.models  # ruff: ignore[F401]
    import apps.webpage.models  # ruff: ignore[F401]
    import apps.websearch.models  # ruff: ignore[F401]
    import apps.youtube.models  # ruff: ignore[F401]

    names = {c.__name__ for c in get_all_subclasses(StoredTaskMixin) if c.__module__.startswith("apps.")}
    names = {n for n in names if n.endswith("Task")}
    assert names, "no task classes found"
    assert names <= set(tm.TASK_TYPES_BY_CLASS), names - set(tm.TASK_TYPES_BY_CLASS)


async def test_metrics_endpoint_serves_exposition() -> None:
    from server.server import app

    tm.TERMINAL_TOTAL.inc(task_type="ocr", outcome="completed")
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://toolkit") as c:
        resp = await c.get("/metrics")
    assert resp.status_code == 200
    assert resp.headers["content-type"] == CONTENT_TYPE
    assert 'mirza_toolkit_task_terminal_total{task_type="ocr",outcome="completed"} 1' in resp.text


async def test_provider_registration_in_transcribe_single_job() -> None:
    """The transcribe path marks the provider job before its bare save()."""
    from apps.transcribe import services

    class TranscribeStub(OcrTask):
        file_url: str = "https://files.example/a.ogg"
        provider: str = "soniox"
        transcription_job_id: str | None = None

    task = TranscribeStub(created_at=datetime.now(UTC))
    seen: list[str | None] = []
    real = tm.mark_started

    def spy(t: object, *, provider: str | None = None) -> None:
        seen.append(provider)
        real(t, provider=provider)

    job = type("Job", (), {"id": "job-1"})()
    soniox = AsyncMock()
    soniox.transcribe_url_async.return_value = job
    with (
        patch.object(services.task_metrics, "mark_started", spy),
        patch.object(services, "get_soniox_client", return_value=soniox),
        patch.object(services, "_build_transcription_config", return_value=object()),
        patch.object(services, "is_gdrive_url", return_value=False),
    ):
        await services._process_single_job(task, sync=False)
    assert seen == ["soniox"]
    assert task.task_timeline and "provider_started_utc" in task.task_timeline

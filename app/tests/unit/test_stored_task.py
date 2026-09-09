"""Unit tests for StoredTaskMixin field copies and TaskMixin delegates."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi_mongo_base.tasks import TaskStatusEnum

from utils.stored_task import StoredTaskMixin, _as_task, _as_task_cls


class DummyStoredTask(StoredTaskMixin):
    """Minimal stored-task document for mixin coverage."""

    item_url: str = "https://example.test/items/1"


def _mixin_method(func: object) -> SimpleNamespace:
    return SimpleNamespace(__func__=func)


@pytest.mark.unit
class TestStoredTaskMixin:
    def test_as_task_helpers_return_the_same_object(self) -> None:
        task = DummyStoredTask()
        assert _as_task(task) is task
        assert _as_task_cls(DummyStoredTask) is DummyStoredTask

    def test_webhook_field_filters_default_to_none(self) -> None:
        task = DummyStoredTask()
        assert task.webhook_exclude_fields is None
        assert task.webhook_include_fields is None

    def test_queue_name_and_item_webhook_url(self) -> None:
        task = DummyStoredTask()
        assert DummyStoredTask.get_queue_name() == "dummystoredtask_queue"
        assert task.item_webhook_url == "https://example.test/items/1/webhook"

    def test_task_duration_without_start_is_zero(self) -> None:
        assert DummyStoredTask().task_duration == 0

    def test_task_duration_with_start_and_end(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        end = start + timedelta(seconds=12)
        task = DummyStoredTask(task_start_at=start, task_end_at=end)
        assert task.task_duration == timedelta(seconds=12)

    def test_task_duration_running_uses_now(self) -> None:
        start = datetime(2026, 1, 1, tzinfo=UTC)
        now = start + timedelta(seconds=5)
        fake_tz = MagicMock()
        fake_tz.tz = UTC
        with (
            patch("fastapi_mongo_base.utils.timezone", fake_tz),
            patch("utils.stored_task.datetime") as dt,
        ):
            dt.now.return_value = now
            duration = DummyStoredTask(task_start_at=start).task_duration
        assert duration == timedelta(seconds=5)

    def test_status_validator_and_serializer(self) -> None:
        task = DummyStoredTask(task_status="completed")
        assert task.task_status is TaskStatusEnum.completed
        assert task.serialize_task_status(TaskStatusEnum.error) == "error"
        assert task.serialize_task_status("processing") == "processing"

    def test_serialize_task_datetimes(self) -> None:
        task = DummyStoredTask()
        assert task.serialize_task_datetimes(None) is None
        stamp = datetime(2026, 2, 1, tzinfo=UTC)
        with patch(
            "utils.stored_task.serialize_response_datetime",
            return_value="serialized",
        ) as ser:
            assert task.serialize_task_datetimes(stamp) == "serialized"
            ser.assert_called_once_with(stamp)

    def test_signals_and_add_signal_delegate(self) -> None:
        signals_fn = MagicMock(return_value=["sig"])
        add_fn = MagicMock()
        with patch("utils.stored_task.TaskMixin") as mixin:
            mixin.__dict__["signals"] = _mixin_method(signals_fn)
            mixin.__dict__["add_signal"] = _mixin_method(add_fn)
            assert DummyStoredTask.signals() == ["sig"]
            DummyStoredTask.add_signal(lambda: None)
        signals_fn.assert_called_once()
        add_fn.assert_called_once()

    async def test_emit_signals_delegates_classmethod(self) -> None:
        emit_fn = AsyncMock()
        with patch("utils.stored_task.TaskMixin") as mixin:
            mixin.__dict__["emit_signals"] = _mixin_method(emit_fn)
            await DummyStoredTask.emit_signals(DummyStoredTask(), sync=True, extra=1)
        emit_fn.assert_awaited()

    async def test_async_delegates_call_task_mixin(self) -> None:
        task = DummyStoredTask()
        with (
            patch(
                "utils.stored_task.TaskMixin.save_status",
                new_callable=AsyncMock,
            ) as save_status,
            patch(
                "utils.stored_task.TaskMixin.add_reference",
                new_callable=AsyncMock,
            ) as add_reference,
            patch(
                "utils.stored_task.TaskMixin.save_report",
                new_callable=AsyncMock,
            ) as save_report,
            patch(
                "utils.stored_task.TaskMixin.add_log",
                new_callable=AsyncMock,
            ) as add_log,
            patch(
                "utils.stored_task.TaskMixin.start_processing",
                new_callable=AsyncMock,
            ) as start_processing,
            patch(
                "utils.stored_task.TaskMixin.push_to_queue",
                new_callable=AsyncMock,
            ) as push_to_queue,
            patch(
                "utils.stored_task.TaskMixin.save_and_emit",
                new_callable=AsyncMock,
            ) as save_and_emit,
            patch(
                "utils.stored_task.TaskMixin.update_and_emit",
                new_callable=AsyncMock,
            ) as update_and_emit,
        ):
            await task.save_status(TaskStatusEnum.processing)
            await task.add_reference("other")
            await task.save_report("ok")
            await task.add_log(MagicMock())
            await task.start_processing()
            await task.push_to_queue(MagicMock())
            await task.save_and_emit()
            await task.update_and_emit(task_status=TaskStatusEnum.completed)

        save_status.assert_awaited()
        add_reference.assert_awaited()
        save_report.assert_awaited()
        add_log.assert_awaited()
        start_processing.assert_awaited()
        push_to_queue.assert_awaited()
        save_and_emit.assert_awaited()
        update_and_emit.assert_awaited()

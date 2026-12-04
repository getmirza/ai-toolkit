"""A task that ends in "error" gives every coin it was charged back (owner, 2026-11-05)."""

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from uuid import uuid4

import pytest
from fastapi_mongo_base.tasks import TaskStatusEnum

from utils.billing import refunds

pytestmark = pytest.mark.unit


def _charge(amount: float = 2.4) -> SimpleNamespace:
    return SimpleNamespace(uid=str(uuid4()), amount=amount)


@pytest.fixture
def cancel(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    """Finance's cancel endpoint, recorded instead of called."""
    mock = AsyncMock()
    monkeypatch.setattr("utils.billing.finance.cancel_usage", mock)
    monkeypatch.setattr(refunds.Settings, "refund_failed_tasks_enabled", True)
    return mock


async def _ocr_task(status: TaskStatusEnum):
    from apps.ocr.models import OcrTask

    task = await OcrTask.create_item({
        "tenant_id": "tenant",
        "user_id": str(uuid4()),
        "workspace_id": "ws",
        "file_url": f"https://media.test/{uuid4()}.pdf",
    })
    task.task_status = status
    await task.save()
    return task


async def test_a_failed_task_gets_every_charge_back_once(
    db: None, cancel: AsyncMock
) -> None:
    # 2026-11-04: a PDF was read (and charged) twice, then failed at the last
    # step; the user paid for nothing.
    task = await _ocr_task(TaskStatusEnum.error)
    first, second = _charge(2.4), _charge(1.2)
    for usage in (first, second):
        await refunds.remember_charge(usage, {"service": "ocr", "task_uid": task.uid})

    await refunds.after_final(task)
    await refunds.after_final(task)  # a repeated final webhook refunds nothing more

    assert sorted(c.args[0] for c in cancel.await_args_list) == sorted([
        first.uid,
        second.uid,
    ])


async def test_a_finished_task_keeps_its_charge(db: None, cancel: AsyncMock) -> None:
    task = await _ocr_task(TaskStatusEnum.completed)
    usage = _charge()
    await refunds.remember_charge(usage, {"service": "ocr", "task_uid": task.uid})

    await refunds.after_final(task)
    later = datetime.now(UTC) + timedelta(minutes=10)
    counts = await refunds.sweep_once(later)

    # The sweep also meets charges other tests left in the shared database (a
    # failed one is rightly refunded); this task's own charge is never refunded.
    assert usage.uid not in [c.args[0] for c in cancel.await_args_list]
    assert counts["kept"] >= 1
    assert (await refunds.sweep_once(later))["kept"] == 0  # not checked again


async def test_the_sweep_refunds_a_failure_the_fast_path_missed(
    db: None, cancel: AsyncMock
) -> None:
    # A restart ended the task ("interrupted_by_restart") without the refund.
    task = await _ocr_task(TaskStatusEnum.error)
    usage = _charge()
    await refunds.remember_charge(usage, {"service": "ocr", "task_uid": task.uid})

    assert (await refunds.sweep_once())["refunded"] == 0  # still in its grace time
    counts = await refunds.sweep_once(datetime.now(UTC) + timedelta(minutes=10))

    assert counts["refunded"] == 1
    cancel.assert_awaited_once_with(usage.uid)


async def test_a_refund_that_fails_is_tried_again(db: None, cancel: AsyncMock) -> None:
    task = await _ocr_task(TaskStatusEnum.error)
    await refunds.remember_charge(_charge(), {"service": "ocr", "task_uid": task.uid})
    cancel.side_effect = [RuntimeError("finance down"), None]

    await refunds.after_final(task)  # logged, not raised
    counts = await refunds.sweep_once(datetime.now(UTC) + timedelta(minutes=10))

    # The failed row is a decided refund now, so the retry phase picks it up.
    assert counts["refunded"] + counts["retried"] == 1
    assert cancel.await_count == 2


async def test_charges_without_a_task_are_not_recorded(db: None) -> None:
    usage = _charge()
    await refunds.remember_charge(usage, {"service": "openai_compat"})
    await refunds.remember_charge(None, {"task_uid": "t"})

    assert await refunds._ledger().find_one({"_id": usage.uid}) is None


async def test_meter_cost_records_the_charge_under_its_task() -> None:
    from utils.billing import finance

    response = MagicMock()
    response.raise_for_status = MagicMock()
    response.json.return_value = {"uid": "u1", "amount": "2.4", "user_id": "x"}
    client = AsyncMock()
    client.post = AsyncMock(return_value=response)
    usage = SimpleNamespace(uid="u1", amount=2.4)
    with (
        patch.object(finance.Settings, "finance_api_key", "k"),
        patch.object(finance, "get_ufaas_client") as get_client,
        patch.object(finance.UsageSchema, "model_validate", return_value=usage),
        patch.object(refunds, "remember_charge", AsyncMock()) as remember,
    ):
        get_client.return_value.__aenter__ = AsyncMock(return_value=client)
        get_client.return_value.__aexit__ = AsyncMock(return_value=False)
        await finance.meter_cost("user", 2.4, {"service": "ocr", "task_uid": "t1"})

    remember.assert_awaited_once_with(usage, {"service": "ocr", "task_uid": "t1"})


async def test_turned_off_means_no_refund(
    db: None, cancel: AsyncMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(refunds.Settings, "refund_failed_tasks_enabled", False)
    task = await _ocr_task(TaskStatusEnum.error)
    await refunds.remember_charge(_charge(), {"service": "ocr", "task_uid": task.uid})

    await refunds.after_final(task)

    cancel.assert_not_awaited()

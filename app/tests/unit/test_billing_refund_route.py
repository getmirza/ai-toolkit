"""The bot can refund a finished result that never reached its user (2026-11-07)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest
from fastapi_mongo_base.tasks import TaskStatusEnum

from apps.insights import routes as insights_routes
from utils.billing import refunds

pytestmark = pytest.mark.unit

KEY = "test-events-key"
HEADERS = {"X-Mirza-Events-Key": KEY}


@pytest.fixture
def events_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        insights_routes,
        "get_settings",
        lambda: SimpleNamespace(mirza_events_api_key=KEY),
    )


@pytest.fixture
def cancel(monkeypatch: pytest.MonkeyPatch) -> AsyncMock:
    mock = AsyncMock()
    monkeypatch.setattr("utils.billing.finance.cancel_usage", mock)
    return mock


async def _ocr_task(task_status: TaskStatusEnum):
    from apps.ocr.models import OcrTask

    task = await OcrTask.create_item({
        "tenant_id": "tenant",
        "user_id": str(uuid4()),
        "workspace_id": "ws",
        "file_url": f"https://media.test/{uuid4()}.pdf",
    })
    task.task_status = task_status
    await task.save()
    return task


async def _charged(task) -> str:
    usage = SimpleNamespace(uid=str(uuid4()), amount=2.4)
    await refunds.remember_charge(usage, {"service": "ocr", "task_uid": task.uid})
    return usage.uid


async def test_undelivered_result_is_refunded_once(
    db: None, client: httpx.AsyncClient, events_key: None, cancel: AsyncMock
) -> None:
    # 2026-11-06: a user blocked the bot; the finished PDF was charged and
    # never arrived.
    task = await _ocr_task(TaskStatusEnum.completed)
    usage_uid = await _charged(task)
    # The sweep already decided "finished, keep the charge" before the bot
    # learned the result could not be sent.
    await refunds._ledger().update_many(
        {"task_uid": task.uid}, {"$set": {"kept": True}}
    )

    url = f"/billing/tasks/{task.uid}/refund"
    first = await client.post(url, json={"reason": "undelivered"}, headers=HEADERS)
    again = await client.post(url, json={"reason": "undelivered"}, headers=HEADERS)

    assert first.status_code == 200, first.text
    assert first.json()["refunded"] == 1 and first.json()["outcome"] == "refunded"
    assert again.json()["refunded"] == 0 and again.json()["outcome"] == "refunded"
    cancel.assert_awaited_once_with(usage_uid)
    row = await refunds._ledger().find_one({"_id": usage_uid})
    assert row["refund_reason"] == "undelivered"


async def test_refund_needs_the_internal_key(
    db: None, client: httpx.AsyncClient, events_key: None, cancel: AsyncMock
) -> None:
    task = await _ocr_task(TaskStatusEnum.completed)
    await _charged(task)
    url = f"/billing/tasks/{task.uid}/refund"
    assert (await client.post(url, json={"reason": "undelivered"})).status_code == 401
    bad = {"X-Mirza-Events-Key": "wrong"}
    response = await client.post(url, json={"reason": "undelivered"}, headers=bad)
    assert response.status_code == 401
    cancel.assert_not_awaited()


async def test_running_or_unknown_task_is_not_refunded(
    db: None, client: httpx.AsyncClient, events_key: None, cancel: AsyncMock
) -> None:
    running = await _ocr_task(TaskStatusEnum.processing)
    await _charged(running)
    body = {"reason": "undelivered"}
    busy = await client.post(
        f"/billing/tasks/{running.uid}/refund", json=body, headers=HEADERS
    )
    missing = await client.post(
        f"/billing/tasks/{uuid4()}/refund", json=body, headers=HEADERS
    )
    other = await client.post(
        f"/billing/tasks/{running.uid}/refund", json={"reason": "x"}, headers=HEADERS
    )
    assert (busy.status_code, missing.status_code, other.status_code) == (409, 404, 422)
    cancel.assert_not_awaited()


async def test_the_failure_path_still_skips_kept_charges(
    db: None, cancel: AsyncMock
) -> None:
    """Only an explicit undelivered refund reopens a charge the sweep kept."""
    task = await _ocr_task(TaskStatusEnum.completed)
    await _charged(task)
    await refunds._ledger().update_many(
        {"task_uid": task.uid}, {"$set": {"kept": True}}
    )
    assert await refunds.refund_task(task.uid, reason="sweep") == 0
    cancel.assert_not_awaited()

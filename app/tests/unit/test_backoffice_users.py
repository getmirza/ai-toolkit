"""Back-office users: list, detail, finance (saas mock), filters and reveal."""

from __future__ import annotations

from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock

import httpx
import pytest

from apps.backoffice import users as users_module
from server.config import Settings
from tests.unit.backoffice_support import (
    READ_SCOPE,
    as_caller,
    hours_ago,
    human,
    new_user,
    seed_charge,
    seed_insight,
    seed_task,
)
from utils.billing.saas import QuotaSchema

pytestmark = pytest.mark.unit


@pytest.fixture
def finance_on(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Settings, "finance_api_key", "test-finance-key")
    users_module._finance_cache.clear()
    yield
    users_module._finance_cache.clear()


def _quota(available: str = "7") -> QuotaSchema:
    return QuotaSchema(asset="coin", quota=Decimal("10"), available=Decimal(available))


async def _page(client: httpx.AsyncClient, **params: Any) -> dict:
    response = await client.get("/backoffice/users", params={"limit": 200, **params})
    assert response.status_code == 200, response.text
    return response.json()


@pytest.mark.usefixtures("cleanup")
class TestUserList:
    async def test_sorted_by_coins_used_then_filtered(
        self, client: httpx.AsyncClient
    ) -> None:
        big, small = new_user(), new_user()
        big_task = await seed_task(
            "TranscribeTask", big, meta_data={"platform": "bale"}
        )
        small_task = await seed_task("OcrTask", small)
        await seed_charge(big_task, 5.0)
        await seed_charge(small_task, 1.0)
        with as_caller(human(READ_SCOPE)):
            page = await _page(client, q="bo-")
            ids = [row["user_id"] for row in page["items"]]
            assert ids.index(big) < ids.index(small)
            bale_only = await _page(client, q="bo-", channel="bale")
            recent = await _page(
                client, q="bo-", active_since=hours_ago(0.5).isoformat()
            )
        assert [row["user_id"] for row in bale_only["items"]] == [big]
        assert recent["items"] == []
        big_row = next(row for row in page["items"] if row["user_id"] == big)
        assert big_row["coins_used"] == pytest.approx(5.0)
        assert big_row["channels"] == ["bale"]
        assert big_row["display_name"] is None

    async def test_refunded_charges_do_not_count(
        self, client: httpx.AsyncClient
    ) -> None:
        user = new_user()
        task = await seed_task("OcrTask", user)
        await seed_charge(task, 4.0, refunded=True)
        with as_caller(human(READ_SCOPE)):
            page = await _page(client, q=user)
        assert page["items"][0]["coins_used"] == pytest.approx(0.0)

    async def test_finance_comes_from_saas_client(
        self,
        client: httpx.AsyncClient,
        finance_on: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        user = new_user()
        await seed_task("OcrTask", user)
        fetch = AsyncMock(return_value=_quota("7"))
        monkeypatch.setattr("utils.billing.finance.get_quota_snapshot", fetch)
        with as_caller(human(READ_SCOPE)):
            page = await _page(client, q=user)
        row = page["items"][0]
        assert row["finance"] == {"balance": 7.0, "overdue": False, "purchased": None}
        assert row["finance_error"] is None
        fetch.assert_awaited_once_with(user)

    async def test_saas_failure_keeps_the_row(
        self,
        client: httpx.AsyncClient,
        finance_on: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        user = new_user()
        await seed_task("OcrTask", user)
        fetch = AsyncMock(side_effect=httpx.ConnectError("saas down"))
        monkeypatch.setattr("utils.billing.finance.get_quota_snapshot", fetch)
        with as_caller(human(READ_SCOPE)):
            page = await _page(client, q=user)
        row = page["items"][0]
        assert row["finance"] is None
        assert row["finance_error"] == "finance_unavailable:ConnectError"
        assert row["task_count"] == 1

    async def test_finance_is_cached_for_a_minute(
        self,
        client: httpx.AsyncClient,
        finance_on: None,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        user = new_user()
        await seed_task("OcrTask", user)
        fetch = AsyncMock(return_value=_quota())
        monkeypatch.setattr("utils.billing.finance.get_quota_snapshot", fetch)
        with as_caller(human(READ_SCOPE)):
            await _page(client, q=user)
            await _page(client, q=user)
        assert fetch.await_count == 1

    async def test_finance_not_configured_is_reported(
        self, client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        user = new_user()
        await seed_task("OcrTask", user)
        monkeypatch.setattr(Settings, "finance_api_key", None)
        with as_caller(human(READ_SCOPE)):
            page = await _page(client, q=user)
        assert page["items"][0]["finance"] is None
        assert page["items"][0]["finance_error"] == "finance_not_configured"


@pytest.mark.usefixtures("cleanup")
class TestUserDetail:
    async def test_detail_has_counts_and_recent_tasks(
        self, client: httpx.AsyncClient
    ) -> None:
        user = new_user()
        await seed_task("OcrTask", user, status="error")
        await seed_task("TranscribeTask", user)
        await seed_task("TranscribeTask", user)
        with as_caller(human(READ_SCOPE)):
            response = await client.get(f"/backoffice/users/{user}")
        body = response.json()
        assert response.status_code == 200
        assert body["task_count"] == 3
        assert body["failed_count"] == 1
        assert body["by_type"] == {"ocr": 1, "transcribe": 2}
        assert len(body["recent_tasks"]) == 3
        assert "phone" not in response.text

    async def test_unknown_user_is_404(self, client: httpx.AsyncClient) -> None:
        with as_caller(human(READ_SCOPE)):
            response = await client.get(f"/backoffice/users/{new_user()}")
        assert response.status_code == 404


@pytest.mark.usefixtures("cleanup")
class TestReveal:
    async def test_reveal_returns_known_ids(self, client: httpx.AsyncClient) -> None:
        user = new_user()
        await seed_insight(user, phone_number="+989120000003", telegram_user_id="77")
        await seed_task(
            "TranscribeTask",
            user,
            meta_data={"platform": "bale", "platform_user_id": "9001"},
        )
        with as_caller(human(READ_SCOPE)):
            response = await client.post(f"/backoffice/users/{user}/reveal-contact")
        assert response.json() == {
            "telegram_user_id": "77",
            "bale_user_id": "9001",
            "phone": "+989120000003",
            "username": None,
        }

    async def test_list_without_reveal_has_no_contact(
        self, client: httpx.AsyncClient
    ) -> None:
        user = new_user()
        await seed_insight(user, phone_number="+989120000004", telegram_user_id="88")
        with as_caller(human(READ_SCOPE)):
            page = await _page(client, q=user)
        assert "+989120000004" not in str(page)
        assert "telegram_user_id" not in page["items"][0]

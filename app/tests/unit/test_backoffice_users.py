"""Back-office users: list, detail, saas figures (coins, balance, purchases)."""

from __future__ import annotations

from decimal import Decimal
from typing import Any
from unittest.mock import AsyncMock
from uuid import uuid4

import httpx
import pytest

from apps.backoffice import users as users_module
from apps.backoffice.models import BackofficeAudit
from server.config import Settings
from tests.unit.backoffice_support import (
    ADMIN_SCOPE,
    READ_SCOPE,
    FakeSaas,
    api_key,
    as_caller,
    hours_ago,
    human,
    new_user,
    seed_insight,
    seed_task,
)
from utils.billing import finance
from utils.billing.saas import QuotaSchema

pytestmark = pytest.mark.unit


async def _page(client: httpx.AsyncClient, **params: Any) -> dict:
    response = await client.get("/backoffice/users", params={"limit": 200, **params})
    assert response.status_code == 200, response.text
    return response.json()


def _one(page: dict) -> dict:
    assert len(page["items"]) == 1, page
    return page["items"][0]


@pytest.mark.usefixtures("cleanup")
class TestCoinsFromSaas:
    async def test_net_coins_use_only_coin_usages_in_the_period(
        self, client: httpx.AsyncClient, saas: FakeSaas
    ) -> None:
        user = new_user()
        saas.add_usage(user, [(5.0, "e1")])
        saas.add_usage(user, [(-2.0, "e1")])  # reversal of a charge in period
        saas.add_usage(user, [(9.0, "e1")], asset="token")  # other asset
        saas.add_usage(user, [(100.0, "e1")], created=hours_ago(24 * 60))  # too old
        await seed_task("OcrTask", user)
        with as_caller(human(READ_SCOPE)):
            row = _one(await _page(client, q=user))
        assert row["coins_used"] == pytest.approx(3.0)
        assert row["finance_error"] is None

    async def test_reversed_charge_counts_zero(
        self, client: httpx.AsyncClient, saas: FakeSaas
    ) -> None:
        user = new_user()
        saas.add_usage(user, [(4.0, "e1")])
        saas.add_usage(user, [(-4.0, "e1")])
        await seed_task("OcrTask", user)
        with as_caller(human(READ_SCOPE)):
            row = _one(await _page(client, q=user))
        assert row["coins_used"] == pytest.approx(0.0)

    async def test_sorted_by_coins_used_from_saas(
        self, client: httpx.AsyncClient, saas: FakeSaas
    ) -> None:
        big, small = new_user(), new_user()
        saas.add_usage(big, [(5.0, "e1")])
        saas.add_usage(small, [(1.0, "e2")])
        await seed_task("TranscribeTask", big, meta_data={"platform": "bale"})
        await seed_task("OcrTask", small)
        with as_caller(human(READ_SCOPE)):
            page = await _page(client, q="bo-", sort="coins_used")
            ids = [row["user_id"] for row in page["items"]]
            assert ids.index(big) < ids.index(small)
            bale = await _page(client, q=big, channel="bale")
        assert _one(bale)["channels"] == ["bale"]

    async def test_paging_sums_every_page(
        self, client: httpx.AsyncClient, saas: FakeSaas
    ) -> None:
        user = new_user()
        for _ in range(250):  # three saas pages of at most 100 rows
            saas.add_usage(user, [(1.0, "e1")])
        await seed_task("OcrTask", user)
        with as_caller(human(READ_SCOPE)):
            row = _one(await _page(client, q=user))
        assert row["coins_used"] == pytest.approx(250.0)
        usage_calls = [c for c in saas.calls if c.endswith("/usages")]
        assert len(usage_calls) == 3

    async def test_list_longer_than_the_bound_is_an_error_not_a_partial_sum(
        self,
        client: httpx.AsyncClient,
        saas: FakeSaas,
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        user = new_user()
        for _ in range(250):
            saas.add_usage(user, [(1.0, "e1")])
        await seed_task("OcrTask", user)
        monkeypatch.setattr(finance, "SAAS_MAX_PAGES", 2)
        with as_caller(human(READ_SCOPE)):
            row = _one(await _page(client, q=user))
        assert row["coins_used"] is None
        assert row["finance_error"] == "finance_unavailable:SaasListIncompleteError"

    async def test_usage_cache_for_a_minute(
        self, client: httpx.AsyncClient, saas: FakeSaas
    ) -> None:
        user = new_user()
        saas.add_usage(user, [(1.0, "e1")])
        await seed_task("OcrTask", user)
        with as_caller(human(READ_SCOPE)):
            await _page(client, q=user)
            await _page(client, q=user)
        assert [c for c in saas.calls if c.endswith("/usages")] == [
            "/api/saas/v1/usages"
        ]


@pytest.mark.usefixtures("cleanup")
class TestBalanceAndPurchases:
    async def test_balance_and_purchased_come_from_saas(
        self, client: httpx.AsyncClient, saas: FakeSaas
    ) -> None:
        user = new_user()
        saas.quotas[user] = {"quota": "10", "available": "7"}
        saas.add_enrollment(user, "purchased", price=100)
        saas.add_enrollment(user, "purchased", price=50.5)
        saas.add_enrollment(user, "gifted", price=30)
        saas.add_enrollment(user, "trial")
        await seed_task("OcrTask", user)
        with as_caller(human(READ_SCOPE)):
            row = _one(await _page(client, q=user))
        assert row["finance"] == {
            "balance": 7.0,
            "overdue": False,
            "purchased": {"count": 2, "total_price": 150.5},
        }
        assert row["finance_error"] is None

    async def test_overdue_balance_is_spendable_zero(
        self, client: httpx.AsyncClient, saas: FakeSaas
    ) -> None:
        user = new_user()
        saas.quotas[user] = {"quota": "10", "available": "7", "overdue": True}
        await seed_task("OcrTask", user)
        with as_caller(human(READ_SCOPE)):
            row = _one(await _page(client, q=user))
        assert row["finance"]["balance"] == pytest.approx(0.0)
        assert row["finance"]["overdue"] is True

    async def test_enrollments_are_paged(
        self, client: httpx.AsyncClient, saas: FakeSaas
    ) -> None:
        user = new_user()
        for _ in range(120):
            saas.add_enrollment(user, "purchased", price=1)
        await seed_task("OcrTask", user)
        with as_caller(human(READ_SCOPE)):
            row = _one(await _page(client, q=user))
        assert row["finance"]["purchased"] == {"count": 120, "total_price": 120.0}

    async def test_saas_failure_keeps_the_row(
        self, client: httpx.AsyncClient, saas: FakeSaas
    ) -> None:
        user = new_user()
        await seed_task("OcrTask", user)
        saas.fail = True
        with as_caller(human(READ_SCOPE)):
            response = await client.get(
                "/backoffice/users", params={"q": user, "limit": 200}
            )
        assert response.status_code == 200
        row = _one(response.json())
        assert row["task_count"] == 1
        assert row["finance"] is None
        assert row["coins_used"] is None
        assert row["finance_error"] == "finance_unavailable:ConnectError"

    async def test_balance_is_cached_for_a_minute(
        self, client: httpx.AsyncClient, saas: FakeSaas
    ) -> None:
        user = new_user()
        saas.quotas[user] = {"quota": "3"}
        await seed_task("OcrTask", user)
        with as_caller(human(READ_SCOPE)):
            await _page(client, q=user)
            await _page(client, q=user)
        assert saas.calls.count("/api/saas/v1/enrollments/quotas") == 1

    async def test_finance_not_configured_is_reported(
        self, client: httpx.AsyncClient, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        user = new_user()
        await seed_task("OcrTask", user)
        monkeypatch.setattr(Settings, "finance_api_key", None)
        with as_caller(human(READ_SCOPE)):
            row = _one(await _page(client, q=user))
        assert row["finance"] is None
        assert row["finance_error"] == "finance_not_configured"

    async def test_direct_quota_helper_is_mocked_for_callers(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        # The helper used by the balance path returns the whole snapshot.
        quota = QuotaSchema(asset="coin", quota=Decimal(10), available=Decimal(4))
        monkeypatch.setattr(
            "utils.billing.finance.get_quota_snapshot", AsyncMock(return_value=quota)
        )
        assert (await finance.get_quota_snapshot("u")).spendable() == Decimal(4)


@pytest.mark.usefixtures("cleanup")
class TestUserListFilters:
    async def test_channel_and_q_and_active_since(
        self, client: httpx.AsyncClient, saas: FakeSaas
    ) -> None:
        user = new_user()
        await seed_task("TranscribeTask", user, meta_data={"platform": "bale"})
        with as_caller(human(READ_SCOPE)):
            by_channel = await _page(client, q=user, channel="telegram")
            by_bale = await _page(client, q=user, channel="bale")
            recent = await _page(
                client, q=user, active_since=hours_ago(0.5).isoformat()
            )
        assert by_channel["items"] == []
        assert _one(by_bale)["user_id"] == user
        assert recent["items"] == []


@pytest.mark.usefixtures("cleanup")
class TestUserDetail:
    async def test_detail_has_counts_recent_tasks_and_saas_figures(
        self, client: httpx.AsyncClient, saas: FakeSaas
    ) -> None:
        user = new_user()
        saas.add_usage(user, [(2.0, "e1")])
        saas.quotas[user] = {"quota": "5", "available": "5"}
        await seed_task("OcrTask", user, status="error")
        await seed_task("TranscribeTask", user)
        await seed_task("TranscribeTask", user)
        # Lack of credit is a task but not a failure.
        await seed_task(
            "OcrTask", user, status="error", task_report="insufficient_quota:1:9"
        )
        with as_caller(human(READ_SCOPE)):
            response = await client.get(f"/backoffice/users/{user}")
        body = response.json()
        assert response.status_code == 200
        assert body["task_count"] == 4
        assert body["failed_count"] == 1
        assert body["by_type"] == {"ocr": 2, "transcribe": 2}
        assert body["coins_used"] == pytest.approx(2.0)
        assert body["finance"]["balance"] == pytest.approx(5.0)
        assert len(body["recent_tasks"]) == 4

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
        self, client: httpx.AsyncClient, saas: FakeSaas
    ) -> None:
        user = new_user()
        await seed_insight(user, phone_number="+989120000004", telegram_user_id="88")
        with as_caller(human(READ_SCOPE)):
            page = await _page(client, q=user)
        assert "+989120000004" not in str(page)
        assert "telegram_user_id" not in page["items"][0]


@pytest.mark.usefixtures("cleanup")
class TestContactsForTaskList:
    async def test_batch_returns_best_handle_per_user(
        self, client: httpx.AsyncClient
    ) -> None:
        with_phone, telegram_only, bale_only, nothing = (new_user() for _ in range(4))
        await seed_insight(
            with_phone, phone_number="+989120000005", telegram_user_id="5"
        )
        await seed_insight(telegram_only, telegram_user_id="66")
        await seed_task(
            "TranscribeTask",
            bale_only,
            meta_data={"platform": "bale", "platform_user_id": "9002"},
        )
        ids = ",".join([with_phone, telegram_only, bale_only, nothing])
        with as_caller(human(READ_SCOPE)):
            response = await client.get(
                "/backoffice/contacts", params={"user_ids": ids}
            )
        assert response.status_code == 200
        items = response.json()["items"]
        assert items[with_phone]["best"] == {"kind": "phone", "value": "+989120000005"}
        assert items[telegram_only]["best"] == {"kind": "telegram", "value": "66"}
        assert items[bale_only]["best"] == {"kind": "bale", "value": "9002"}
        assert items[nothing]["best"] is None

    async def test_each_user_is_audited_without_values(
        self, client: httpx.AsyncClient
    ) -> None:
        user = new_user()
        await seed_insight(user, phone_number="+989120000006")
        caller = human(READ_SCOPE)
        with as_caller(caller):
            await client.get("/backoffice/contacts", params={"user_ids": user})
        row = await BackofficeAudit.find_one({"target": f"user:{user}"})
        assert row is not None
        assert row.action == "reveal_contact"
        assert "+989120000006" not in str(row.model_dump())

    async def test_api_key_is_refused(self, client: httpx.AsyncClient) -> None:
        with as_caller(api_key(ADMIN_SCOPE)):
            response = await client.get(
                "/backoffice/contacts", params={"user_ids": new_user()}
            )
        assert response.status_code == 403

    async def test_more_than_100_users_is_rejected(
        self, client: httpx.AsyncClient
    ) -> None:
        ids = ",".join(f"u{i}" for i in range(101))
        with as_caller(human(READ_SCOPE)):
            response = await client.get(
                "/backoffice/contacts", params={"user_ids": ids}
            )
        assert response.status_code == 422


@pytest.mark.usefixtures("cleanup")
class TestSaasBounds:
    async def test_default_sort_is_last_active(
        self, client: httpx.AsyncClient, saas: FakeSaas
    ) -> None:
        old, recent = new_user(), new_user()
        await seed_task("OcrTask", old, created=hours_ago(48))
        await seed_task("OcrTask", recent, created=hours_ago(1))
        with as_caller(human(READ_SCOPE)):
            page = await _page(client, q="bo-")
        ids = [row["user_id"] for row in page["items"]]
        assert ids.index(recent) < ids.index(old)

    async def test_saas_is_not_called_for_users_outside_the_page(
        self, client: httpx.AsyncClient, saas: FakeSaas
    ) -> None:
        users_seeded = [new_user() for _ in range(5)]
        for user in users_seeded:
            await seed_task("OcrTask", user)
        with as_caller(human(READ_SCOPE)):
            await _page(client, q="bo-", limit=1)
        assert len(saas.calls) <= 3  # one page row: coins, quota, enrollments

    async def test_one_client_per_request(
        self, client: httpx.AsyncClient, saas: FakeSaas
    ) -> None:
        for _ in range(5):
            await seed_task("OcrTask", new_user())
        with as_caller(human(READ_SCOPE)):
            await _page(client, q="bo-", sort="coins_used")
        assert saas.clients_opened == 1

    async def test_saas_failures_trip_a_breaker(
        self, client: httpx.AsyncClient, saas: FakeSaas
    ) -> None:
        users_seeded = [new_user() for _ in range(30)]
        for user in users_seeded:
            await seed_task("OcrTask", user)
        saas.fail = True
        with as_caller(human(READ_SCOPE)):
            page = await _page(client, q="bo-", limit=200)
        # Calls already in flight may finish; no new call starts after the limit.
        assert len(saas.calls) <= users_module.FINANCE_CONCURRENCY
        errors = {
            row["finance_error"]
            for row in page["items"]
            if row["user_id"] in users_seeded
        }
        assert "finance_skipped:saas_unavailable" in errors
        assert all(
            row["finance"] is None
            for row in page["items"]
            if row["user_id"] in users_seeded
        )

    async def test_activity_is_cached_for_a_minute(
        self, client: httpx.AsyncClient, saas: FakeSaas, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        await seed_task("OcrTask", new_user())
        reads: list[str] = []
        real = users_module.collection

        def counting(name: str):  # type: ignore[no-untyped-def]
            reads.append(name)
            return real(name)

        monkeypatch.setattr(users_module, "collection", counting)
        with as_caller(human(READ_SCOPE)):
            await _page(client, q="bo-")
            first = len(reads)
            await _page(client, q="bo-")
        assert first > 0
        assert len(reads) == first

    async def test_cut_activity_is_flagged_not_silent(
        self, client: httpx.AsyncClient, saas: FakeSaas, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for _ in range(3):
            await seed_task("OcrTask", new_user())
        monkeypatch.setattr(users_module, "MAX_ACTIVITY_GROUPS", 1)
        with as_caller(human(READ_SCOPE)):
            page = await _page(client, q="bo-")
        assert page["truncated"] is True

    async def test_coin_sort_asks_only_the_candidates(
        self, client: httpx.AsyncClient, saas: FakeSaas, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        for _ in range(4):
            await seed_task("OcrTask", new_user())
        monkeypatch.setattr(users_module, "COINS_CANDIDATES", 2)
        with as_caller(human(READ_SCOPE)):
            page = await _page(client, q="bo-", sort="coins_used")
        assert len(page["items"]) == 2
        assert page["total"] == 2
        assert page["truncated"] is True

    async def test_usages_of_another_user_are_a_scope_mismatch(
        self, client: httpx.AsyncClient, saas: FakeSaas
    ) -> None:
        user = new_user()
        saas.add_usage(user, [(2.0, "e1")])
        saas.leak_user = new_user()
        await seed_task("OcrTask", user)
        with as_caller(human(READ_SCOPE)):
            row = _one(await _page(client, q=user))
        assert row["finance_error"] == "scope_mismatch"
        assert row["coins_used"] is None
        assert row["finance"] is None

    async def test_balance_is_read_even_when_saas_echoes_the_caller(
        self, client: httpx.AsyncClient, saas: FakeSaas
    ) -> None:
        # saas answers every quota with the caller's uid as user_id: the balance
        # must still come through (the echoed id says nothing about the owner).
        user = new_user()
        saas.quotas[user] = {"quota": "9", "available": "6"}
        await seed_task("OcrTask", user)
        with as_caller(human(READ_SCOPE)):
            row = _one(await _page(client, q=user))
        assert saas.caller_uid != user
        assert row["finance"]["balance"] == pytest.approx(6.0)
        assert row["finance_error"] is None

    async def test_quota_uses_the_task_workspace_like_production(
        self, client: httpx.AsyncClient, saas: FakeSaas
    ) -> None:
        user, workspace = new_user(), f"bo-ws-{uuid4().hex[:8]}"
        saas.quotas[workspace] = {"quota": "20", "available": "4"}
        await seed_task("OcrTask", user, workspace_id=workspace)
        with as_caller(human(READ_SCOPE)):
            row = _one(await _page(client, q=user))
        assert row["finance"]["balance"] == pytest.approx(4.0)
        assert saas.quota_params[-1]["workspace_id"] == workspace

    async def test_user_without_a_workspace_is_asked_as_personal_scope(
        self, client: httpx.AsyncClient, saas: FakeSaas
    ) -> None:
        user = new_user()
        await seed_task("OcrTask", user)
        with as_caller(human(READ_SCOPE)):
            await _page(client, q=user)
        assert saas.quota_params[-1]["workspace_id"] == user


class TestLruCache:
    def test_least_recently_used_is_evicted_first(self) -> None:
        from apps.backoffice.cache import TTLCache

        cache: TTLCache[str, int] = TTLCache(maxsize=2, ttl=60)
        cache.set("a", 1)
        cache.set("b", 2)
        assert cache.get("a") == 1  # a is now the most recent
        cache.set("c", 3)
        assert cache.get("b") is None
        assert cache.get("a") == 1
        assert cache.get("c") == 3
        assert len(cache) == 2

    def test_expired_entries_are_dropped(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from apps.backoffice import cache as cache_module

        clock = [100.0]
        monkeypatch.setattr(cache_module.time, "monotonic", lambda: clock[0])
        cache: cache_module.TTLCache[str, int] = cache_module.TTLCache(
            maxsize=4, ttl=60
        )
        cache.set("a", 1)
        clock[0] = 161.0
        assert cache.get("a") is None
        assert len(cache) == 0

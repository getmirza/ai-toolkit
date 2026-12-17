"""``GET /dictation/subscription``: the hours left, shown in the keyboard app."""

from __future__ import annotations

from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from apps.dictation import routes
from utils.billing import finance

pytestmark = pytest.mark.unit


def _saas(
    monkeypatch: pytest.MonkeyPatch,
    answer: httpx.Response,
    packages: list[dict] | httpx.Response | None = None,
) -> list[httpx.Request]:
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.url.path.endswith("/enrollments"):
            if isinstance(packages, httpx.Response):
                return packages
            rows = packages or []
            return httpx.Response(200, json={"items": rows, "total": len(rows)})
        return answer

    @asynccontextmanager
    async def client() -> AsyncGenerator[httpx.AsyncClient]:
        async with httpx.AsyncClient(
            base_url="https://saas.test/api/saas/v1/",
            transport=httpx.MockTransport(handle),
        ) as fake:
            yield fake

    monkeypatch.setattr(finance, "get_ufaas_client", client)
    return seen


def _client(workspace_id: str | None = None) -> TestClient:
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[routes.auth] = lambda: SimpleNamespace(
        uid="user-1", workspace_id=workspace_id
    )
    return TestClient(app)


def test_hours_left_and_live_dictations(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _saas(
        monkeypatch,
        httpx.Response(
            200,
            json={
                "asset": "dictation_seconds",
                "units_left": "17999.6",
                "expire_at": "2026-12-16T10:00:00",
                "live_sessions": 1,
                "max_sessions": 2,
            },
        ),
    )

    response = _client(workspace_id="ws-1").get("/dictation/subscription")

    assert response.status_code == 200, response.text
    assert response.json() == {
        "active": True,
        "seconds_left": 17999,
        "expires_at": "2026-12-16T10:00:00",
        "active_sessions": 1,
        "max_sessions": 2,
        "trial": False,
    }
    request = seen[0]
    assert request.url.path.endswith("/sessions/summary")
    assert request.url.params["asset"] == "dictation_seconds"
    assert request.url.params["user_id"] == "user-1"
    assert request.url.params["workspace_id"] == "ws-1"


def test_no_subscription(monkeypatch: pytest.MonkeyPatch) -> None:
    _saas(
        monkeypatch,
        httpx.Response(
            200,
            json={
                "asset": "dictation_seconds",
                "units_left": "0",
                "expire_at": None,
                "live_sessions": 0,
                "max_sessions": 2,
            },
        ),
    )

    body = _client().get("/dictation/subscription").json()

    assert body["active"] is False
    assert body["seconds_left"] == 0
    assert body["expires_at"] is None
    assert body["trial"] is False


def test_the_free_week_is_flagged_as_trial(monkeypatch: pytest.MonkeyPatch) -> None:
    _saas(
        monkeypatch,
        httpx.Response(
            200,
            json={
                "asset": "dictation_seconds",
                "units_left": "3600",
                "expire_at": "2026-11-29T10:00:00",
                "live_sessions": 0,
                "max_sessions": 2,
                "trial": True,
            },
        ),
    )

    body = _client().get("/dictation/subscription").json()

    assert body["active"] is True
    assert body["trial"] is True


def test_a_trial_flag_with_no_hours_is_not_active_trial(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _saas(
        monkeypatch,
        httpx.Response(
            200,
            json={
                "asset": "dictation_seconds",
                "units_left": "0",
                "expire_at": None,
                "live_sessions": 0,
                "max_sessions": 2,
                "trial": True,
            },
        ),
    )

    assert _client().get("/dictation/subscription").json()["trial"] is False


def test_saas_down_is_503_not_zero(monkeypatch: pytest.MonkeyPatch) -> None:
    _saas(monkeypatch, httpx.Response(502, text="bad gateway"))

    response = _client().get("/dictation/subscription")

    assert response.status_code == 503
    assert "cannot be read now" in response.text


def _package(quota: str, expire_at: str, key: str = "shop:1") -> dict:
    return {
        "user_id": "user-1",
        "workspace_id": None,
        "expire_at": expire_at,
        "idempotency_key": key,
        "bundles": [{"asset": "dictation_seconds", "quota": quota}],
    }


def _summary(units: str, expire_at: str | None = None) -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "units_left": units,
            "expire_at": expire_at,
            "live_sessions": 0,
            "max_sessions": 2,
        },
    )


def test_with_seconds_left_the_package_size_comes_without_a_card(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Owner, 16 Dec 2026: «one hour bought, 59 minutes left» needs the size.
    _saas(
        monkeypatch,
        _summary("300", "2027-01-03T11:19:56"),
        [_package("3600", "2027-01-03T11:19:56")],
    )

    body = _client().get("/dictation/subscription").json()

    assert body["seconds_left"] == 300
    assert body["total_seconds"] == 3600
    assert "card" not in body


def test_a_used_up_package_asks_to_buy_one(monkeypatch: pytest.MonkeyPatch) -> None:
    # Owner, 16 Dec 2026: the app said «no subscription» and did not ask to buy.
    _saas(monkeypatch, _summary("0"), [_package("3600", "2027-01-03T11:19:56")])

    body = _client().get("/dictation/subscription").json()

    assert body["active"] is False
    assert body["seconds_left"] == 0
    assert body["period_ends_at"] == "2027-01-03T11:19:56"
    assert body["total_seconds"] == 3600
    assert body["card"]["kind"] == "ended"
    assert body["card"]["action"] == "buy"
    assert body["card"]["title"]["fa"] == "بسته تمام شد"


def test_a_used_up_gift_says_gift(monkeypatch: pytest.MonkeyPatch) -> None:
    _saas(
        monkeypatch,
        _summary("0"),
        [_package("3600", "2026-12-20T10:00:00", key="trial:dictation_seconds:user-1")],
    )

    body = _client().get("/dictation/subscription").json()

    assert body["card"]["title"]["fa"] == "هدیه تمام شد"


def test_never_bought_has_no_card(monkeypatch: pytest.MonkeyPatch) -> None:
    _saas(monkeypatch, _summary("0"), [])

    body = _client().get("/dictation/subscription").json()

    assert "card" not in body
    assert "total_seconds" not in body


def test_another_users_or_workspaces_package_is_not_counted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    other = {**_package("3600", "2027-01-03T11:19:56"), "workspace_id": "ws-other"}
    _saas(monkeypatch, _summary("0"), [other])

    body = _client().get("/dictation/subscription").json()

    assert "card" not in body


def test_an_unreadable_package_list_keeps_the_old_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _saas(monkeypatch, _summary("120", "2027-01-03T11:19:56"), httpx.Response(502))

    response = _client().get("/dictation/subscription")

    assert response.status_code == 200
    assert response.json()["seconds_left"] == 120
    assert "total_seconds" not in response.json()


def test_a_live_dictation_holding_the_last_seconds_is_not_used_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    live = httpx.Response(
        200, json={"units_left": "0", "live_sessions": 1, "max_sessions": 2}
    )
    _saas(monkeypatch, live, [_package("3600", "2027-01-03T11:19:56")])

    body = _client().get("/dictation/subscription").json()

    assert "card" not in body


def test_a_personal_package_is_not_used_up_in_a_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _saas(monkeypatch, _summary("0"), [_package("3600", "2027-01-03T11:19:56")])

    body = _client(workspace_id="ws-1").get("/dictation/subscription").json()

    assert "card" not in body


def test_a_used_up_package_asks_to_buy_one_in_the_personal_workspace(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Owner, 16 Dec 2026: the phone's sign-in names the personal workspace,
    # whose id is the user's id; the card did not come and the app said
    # «no subscription».
    _saas(monkeypatch, _summary("0"), [_package("3600", "2027-01-03T11:19:56")])

    body = _client(workspace_id="user-1").get("/dictation/subscription").json()

    assert body["card"]["kind"] == "ended"
    assert body["total_seconds"] == 3600


def test_a_used_up_older_package_does_not_count_in_the_size(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Owner, 16 Dec 2026: one hour used up, one hour bought, 59 minutes left:
    # the bar is of the new hour, not of two.
    _saas(
        monkeypatch,
        _summary("3540", "2027-01-15T12:55:58"),
        [
            _package("3600", "2027-01-03T11:19:56"),
            _package("3600", "2027-01-15T12:55:58", key="shop:2"),
        ],
    )

    body = _client().get("/dictation/subscription").json()

    assert body["total_seconds"] == 3600
    assert body["period_ends_at"] == "2027-01-15T12:55:58"


def test_two_unused_packages_make_one_size(monkeypatch: pytest.MonkeyPatch) -> None:
    _saas(
        monkeypatch,
        _summary("7200", "2027-01-15T12:55:58"),
        [
            _package("3600", "2027-01-03T11:19:56"),
            _package("3600", "2027-01-15T12:55:58", key="shop:2"),
        ],
    )

    body = _client().get("/dictation/subscription").json()

    assert body["total_seconds"] == 7200

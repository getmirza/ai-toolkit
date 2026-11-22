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
    monkeypatch: pytest.MonkeyPatch, answer: httpx.Response
) -> list[httpx.Request]:
    seen: list[httpx.Request] = []

    def handle(request: httpx.Request) -> httpx.Response:
        seen.append(request)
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
    [request] = seen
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

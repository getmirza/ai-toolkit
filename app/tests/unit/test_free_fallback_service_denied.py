"""
API-key / service callers with depleted quota get 402, never the free tier.

Source: CEO policy 2026-10-08. Free fallback is for human end-users (web
sessions) and official bots (API keys with admin on the AI service).
"""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi_mongo_base.core.exceptions import BaseHTTPException

from apps.ocr.schemas import OcrTaskSchema
from apps.openai_compat import services as openai_services
from server.config import Settings
from utils import auth, task_routes
from utils.billing.finance import _insufficient_funds_error
from utils.free_fallback import Capability, RouteResult, route_task, routing

_BODY = {"model": "m", "messages": [{"role": "user", "content": "x"}]}


class _Req:
    def __init__(self, headers: dict[str, str] | None = None) -> None:
        self.headers = headers or {}


def _user(*, sub_type: str | None = None, scopes: list[str] | None = None):
    claims = {"sub_type": sub_type} if sub_type else {}
    return SimpleNamespace(claims=claims, scopes=scopes or [])


API_KEY = _Req({"x-api-key": "uak-test"})
ADMIN = ["admin:ai/ai-toolkit"]


@pytest.mark.unit
class TestPolicy:
    def test_web_session_keeps_fallback(self) -> None:
        assert not auth.is_free_fallback_denied(request=_Req(), user=_user())

    def test_plain_api_key_request_is_denied(self) -> None:
        assert auth.is_free_fallback_denied(request=API_KEY, user=_user())

    def test_api_key_principal_without_header_is_denied(self) -> None:
        assert auth.is_free_fallback_denied(user=_user(sub_type="api_key"))

    def test_official_bot_with_admin_keeps_fallback(self) -> None:
        bot = _user(sub_type="api_key", scopes=ADMIN)
        assert not auth.is_free_fallback_denied(request=API_KEY, user=bot)


def _task(**attrs: object) -> MagicMock:
    task = MagicMock()
    task.uid, task.user_id, task.workspace_id = "t1", "u1", None
    task.is_free_fallback = False
    task.save_report = AsyncMock()
    for key, value in attrs.items():
        setattr(task, key, value)
    return task


@pytest.mark.unit
class TestRouteTask:
    async def test_denied_task_never_enters_queue(self) -> None:
        task = _task(fallback_denied=True)
        queue_admit = AsyncMock()
        with (
            patch.multiple(
                Settings,
                free_fallback_enabled=True,
                free_fallback_capabilities="ocr",
            ),
            patch.object(routing, "_admit", queue_admit),
        ):
            result = await route_task(task, Capability.ocr)
        assert result is RouteResult.disabled
        assert task.is_free_fallback is False
        queue_admit.assert_not_awaited()
        task.save_report.assert_not_awaited()

    async def test_human_task_still_queued(self) -> None:
        task = _task(fallback_denied=False)
        with (
            patch.multiple(
                Settings,
                free_fallback_enabled=True,
                free_fallback_capabilities="ocr",
            ),
            patch.object(routing, "_admit", AsyncMock()) as admit,
        ):
            result = await route_task(task, Capability.ocr)
        assert result is RouteResult.queued
        admit.assert_awaited_once()


@pytest.mark.unit
class TestTaskStamping:
    def test_fallback_capable_model_gets_flag(self) -> None:
        fields = task_routes._fallback_denied_fields(
            SimpleNamespace(model_fields={"fallback_denied": 1}), API_KEY, _user()
        )
        assert fields == {"fallback_denied": True}

    def test_human_request_flag_false(self) -> None:
        fields = task_routes._fallback_denied_fields(
            SimpleNamespace(model_fields={"fallback_denied": 1}), _Req(), _user()
        )
        assert fields == {"fallback_denied": False}

    def test_other_models_untouched(self) -> None:
        fields = task_routes._fallback_denied_fields(
            SimpleNamespace(model_fields={}), API_KEY, _user()
        )
        assert fields == {}

    def test_real_task_schema_declares_flag(self) -> None:
        assert "fallback_denied" in OcrTaskSchema.model_fields


@pytest.mark.unit
class TestBearerKeyWithoutHeader:
    """A key sent as Bearer is still a service caller."""

    @pytest.mark.parametrize(
        "user",
        [
            SimpleNamespace(claims={"claims": {"sub_type": "api_key"}}, scopes=[]),
            SimpleNamespace(claims={}, amr=["api_key"], scopes=[]),
        ],
    )
    def test_denied(self, user: SimpleNamespace) -> None:
        assert auth.is_free_fallback_denied(request=None, user=user)


class TestChatCompletions:
    """Denied callers hit the standard 402; the free engine is never called."""

    async def _call(self, fn, **kwargs):
        with (
            patch(
                "apps.openai_compat.services.free_engine.should_fallback",
                AsyncMock(return_value=True),
            ) as should,
            patch(
                "apps.openai_compat.services.free_engine.complete",
                new_callable=AsyncMock,
            ) as complete,
            patch(
                "apps.openai_compat.services.finance.check_quota",
                new_callable=AsyncMock,
                side_effect=_insufficient_funds_error("0 coins"),
            ),
            pytest.raises(BaseHTTPException) as exc,
        ):
            await fn(_BODY, user_id="u1", allow_free_fallback=False, **kwargs)
        should.assert_not_awaited()
        complete.assert_not_called()
        assert exc.value.status_code == 402
        assert exc.value.error_code == "insufficient_quota"

    async def test_non_stream_402(self) -> None:
        await self._call(openai_services.handle_non_stream_chat, model="m")

    async def test_stream_402(self) -> None:
        await self._call(openai_services.handle_stream_chat)

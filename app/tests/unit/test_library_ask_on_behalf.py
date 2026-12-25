"""The bot asks a user's library with the service key, never anyone else's."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi_mongo_base.core.exceptions import BaseHTTPException

from apps.library import routes
from apps.library.schemas import AskRequest

SERVICE = SimpleNamespace(uid="service", tenant_id="t1", workspace_id="ws-service")


def request(*, api_key: bool) -> SimpleNamespace:
    return SimpleNamespace(headers={"x-api-key": "k"} if api_key else {})


async def asked_as(*, api_key: bool, allowed: bool) -> tuple[str, str | None]:
    data = AskRequest(question="q", user_id="end-user", workspace_id="ws-user")
    with (
        patch.object(routes.ask, "run", AsyncMock()) as run,
        patch("utils.auth.can_act_on_behalf", return_value=allowed),
    ):
        await routes.ask_library(data, request(api_key=api_key), SERVICE)
    kwargs = run.await_args.kwargs
    assert kwargs["tenant_id"] == "t1"
    return kwargs["user_id"], kwargs["workspace_id"]


@pytest.mark.unit
@pytest.mark.asyncio
async def test_admin_service_key_asks_the_named_users_library() -> None:
    assert await asked_as(api_key=True, allowed=True) == ("end-user", "ws-user")


@pytest.mark.unit
@pytest.mark.asyncio
async def test_key_without_admin_cannot_name_another_user() -> None:
    with pytest.raises(BaseHTTPException) as error:
        await asked_as(api_key=True, allowed=False)
    assert error.value.status_code == 403


@pytest.mark.unit
@pytest.mark.asyncio
async def test_signed_in_person_only_reads_their_own_library() -> None:
    assert await asked_as(api_key=False, allowed=True) == ("service", "ws-service")

"""The bot asks a user's library with the service key, never anyone else's."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi_mongo_base.core.exceptions import BaseHTTPException

from apps.library import routes
from apps.library.schemas import AskRequest, SourceRename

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


async def edited_as(*, api_key: bool, allowed: bool, name: str | None) -> set[str]:
    """Delete and rename one source; return whose library was touched."""
    with (
        patch.object(routes.services, "delete_source", AsyncMock()) as delete,
        patch.object(routes.services, "rename_source", AsyncMock()) as rename,
        patch.object(routes.services, "source_view"),
        patch("utils.auth.can_act_on_behalf", return_value=allowed),
    ):
        ask = request(api_key=api_key)
        await routes.delete_source("s1", ask, name, SERVICE)
        await routes.rename_source("s1", SourceRename(title="t"), ask, name, SERVICE)
    return {delete.await_args.args[1], rename.await_args.args[1]}


@pytest.mark.unit
@pytest.mark.asyncio
async def test_only_the_admin_service_key_edits_a_named_users_library() -> None:
    assert await edited_as(api_key=True, allowed=True, name="end-user") == {"end-user"}
    assert await edited_as(api_key=False, allowed=True, name="end-user") == {"service"}
    assert await edited_as(api_key=True, allowed=True, name=None) == {"service"}
    with pytest.raises(BaseHTTPException) as error:
        await edited_as(api_key=True, allowed=False, name="end-user")
    assert error.value.status_code == 403

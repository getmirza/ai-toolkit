"""Unit tests for shared authorization helpers."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi_mongo_base.core.exceptions import BaseHTTPException

from utils.auth import (
    authorize_create_on_behalf,
    is_service_request,
    resolve_on_behalf_ids,
)


class DummyRequest:
    """Provide a minimal request object with headers."""

    def __init__(self, headers: dict[str, str] | None = None) -> None:
        """Initialize headers for a test request."""
        self.headers = headers or {}


class DummyData:
    """Provide minimal serializable task creation data."""

    def __init__(self, user_id: str | None = None) -> None:
        """Initialize optional target user data."""
        self.user_id = user_id

    def model_dump(self) -> dict[str, str | None]:
        """Return the task data in model-dump form."""
        return {"user_id": self.user_id}


class DummyWorkspaceData(DummyData):
    """
    DummyData variant whose schema also declares workspace_id.

    Mirrors the ~11 task apps' CreateSchema classes, which mix in
    WorkspaceScopedSchema -- unlike plain DummyData, which represents a
    payload with no workspace_id field at all.
    """

    def __init__(
        self, user_id: str | None = None, workspace_id: str | None = None
    ) -> None:
        """Initialize optional target user and workspace data."""
        super().__init__(user_id=user_id)
        self.workspace_id = workspace_id

    def model_dump(self) -> dict[str, str | None]:
        """Return the task data in model-dump form."""
        return {**super().model_dump(), "workspace_id": self.workspace_id}


def test_is_service_request_requires_api_key_header() -> None:
    """Verify only API-key requests are recognized as service requests."""
    assert is_service_request(DummyRequest({"x-api-key": "uak-test"})) is True
    assert is_service_request(DummyRequest()) is False


@pytest.mark.asyncio
async def test_authorize_create_on_behalf_allows_service_request() -> None:
    """Verify service requests can create tasks for another user."""
    router = SimpleNamespace(authorize=AsyncMock())
    user = SimpleNamespace(user_id="service-user", scopes=["admin:ai/*"])
    data = DummyData(user_id="end-user")

    await authorize_create_on_behalf(
        router,
        DummyRequest({"x-api-key": "uak-test"}),
        user,
        data,
    )

    router.authorize.assert_not_awaited()


@pytest.mark.asyncio
async def test_authorize_create_on_behalf_keeps_jwt_authorization() -> None:
    """Verify JWT requests retain create-on-behalf authorization checks."""
    router = SimpleNamespace(authorize=AsyncMock())
    user = SimpleNamespace(user_id="auth-user")
    data = DummyData(user_id="other-user")

    await authorize_create_on_behalf(router, DummyRequest(), user, data)

    router.authorize.assert_awaited_once_with(
        action="create",
        user=user,
        filter_data={"user_id": "other-user"},
    )


@pytest.mark.asyncio
async def test_authorize_create_on_behalf_defaults_to_authenticated_user() -> None:
    """Verify requests without a target user use the authenticated user."""
    router = SimpleNamespace(authorize=AsyncMock())
    user = SimpleNamespace(user_id="auth-user")
    data = DummyData()

    await authorize_create_on_behalf(router, DummyRequest(), user, data)

    assert data.user_id == "auth-user"
    router.authorize.assert_not_awaited()


@pytest.mark.asyncio
async def test_authorize_create_on_behalf_requires_self_auth_when_flagged() -> None:
    """Verify privileged create flows authorize JWT users even for themselves."""
    router = SimpleNamespace(authorize=AsyncMock())
    user = SimpleNamespace(user_id="auth-user")
    data = DummyData()

    await authorize_create_on_behalf(
        router,
        DummyRequest(),
        user,
        data,
        require_create_authorization=True,
    )

    assert data.user_id == "auth-user"
    router.authorize.assert_awaited_once_with(
        action="create",
        user=user,
        filter_data={"user_id": "auth-user"},
    )


@pytest.mark.asyncio
async def test_authorize_create_on_behalf_keeps_service_bypass_when_flagged() -> None:
    """Verify service requests bypass create authorization even when restricted."""
    router = SimpleNamespace(authorize=AsyncMock())
    user = SimpleNamespace(user_id="service-user", scopes=["admin:ai/*"])
    data = DummyData(user_id="end-user")

    await authorize_create_on_behalf(
        router,
        DummyRequest({"x-api-key": "uak-test"}),
        user,
        data,
        require_create_authorization=True,
    )

    router.authorize.assert_not_awaited()


@pytest.mark.asyncio
async def test_authorize_create_on_behalf_ignores_data_without_workspace_field() -> (
    None
):
    """Verify payloads with no workspace_id field are left untouched."""
    router = SimpleNamespace(authorize=AsyncMock())
    user = SimpleNamespace(user_id="auth-user", workspace_id="user-ws")
    data = DummyData(user_id="auth-user")

    await authorize_create_on_behalf(router, DummyRequest(), user, data)

    assert not hasattr(data, "workspace_id")


@pytest.mark.asyncio
async def test_authorize_create_on_behalf_service_request_defaults_workspace() -> None:
    """
    Verify a service request with no explicit workspace_id inherits the
    calling principal's own workspace_id.
    """
    router = SimpleNamespace(authorize=AsyncMock())
    user = SimpleNamespace(
        user_id="service-user", scopes=["admin:ai/*"], workspace_id="svc-ws"
    )
    data = DummyWorkspaceData(user_id="end-user", workspace_id=None)

    await authorize_create_on_behalf(
        router, DummyRequest({"x-api-key": "uak-test"}), user, data
    )

    assert data.workspace_id == "svc-ws"


@pytest.mark.asyncio
async def test_authorize_create_on_behalf_service_request_keeps_explicit_workspace() -> (
    None
):
    """
    Verify a service request's explicit workspace_id is honored, not
    overridden by the calling principal's own workspace -- this is the
    mechanism mirza-bot uses to bill a Telegram user's own workspace
    instead of the shared service account's.
    """
    router = SimpleNamespace(authorize=AsyncMock())
    user = SimpleNamespace(
        user_id="service-user", scopes=["admin:ai/*"], workspace_id="svc-ws"
    )
    data = DummyWorkspaceData(user_id="end-user", workspace_id="telegram-user-ws")

    await authorize_create_on_behalf(
        router, DummyRequest({"x-api-key": "uak-test"}), user, data
    )

    assert data.workspace_id == "telegram-user-ws"


@pytest.mark.asyncio
async def test_authorize_create_on_behalf_jwt_user_cannot_spoof_workspace() -> None:
    """
    Verify a JWT end-user can never claim a workspace other than their
    own, even if their payload tries to set a different workspace_id --
    prevents a browser client from spoofing membership in someone else's
    workspace.
    """
    router = SimpleNamespace(authorize=AsyncMock())
    user = SimpleNamespace(user_id="auth-user", workspace_id="real-ws")
    data = DummyWorkspaceData(user_id="auth-user", workspace_id="attacker-ws")

    await authorize_create_on_behalf(router, DummyRequest(), user, data)

    assert data.workspace_id == "real-ws"


@pytest.mark.asyncio
async def test_authorize_create_on_behalf_jwt_user_gets_own_workspace_when_unset() -> (
    None
):
    """
    Verify a JWT end-user with no workspace_id in their payload gets
    their own current workspace_id stamped on (or None, if they aren't
    in one).
    """
    router = SimpleNamespace(authorize=AsyncMock())
    user = SimpleNamespace(user_id="auth-user", workspace_id="real-ws")
    data = DummyWorkspaceData(user_id="auth-user", workspace_id=None)

    await authorize_create_on_behalf(router, DummyRequest(), user, data)

    assert data.workspace_id == "real-ws"


def test_resolve_on_behalf_ids_service_request_honors_override() -> None:
    """
    A service (API-key) caller acting for a specific end user gets that
    user's id/workspace, not the key's own -- e.g. mirza-bot billing the
    actual Telegram user instead of its own shared service-key identity.
    """
    request = DummyRequest(headers={"x-api-key": "uak-test"})

    user_id, workspace_id = resolve_on_behalf_ids(
        request,
        "service-key-uid",
        "service-key-ws",
        user=SimpleNamespace(scopes=["admin:ai/*"]),
        override_user_id="telegram-user-1",
        override_workspace_id="telegram-user-1-ws",
    )

    assert user_id == "telegram-user-1"
    assert workspace_id == "telegram-user-1-ws"


def test_resolve_on_behalf_ids_service_request_falls_back_without_override() -> None:
    """A service request with no explicit override keeps the key's own id."""
    request = DummyRequest(headers={"x-api-key": "uak-test"})

    user_id, workspace_id = resolve_on_behalf_ids(
        request,
        "service-key-uid",
        "service-key-ws",
        user=SimpleNamespace(scopes=[]),
        override_user_id=None,
        override_workspace_id=None,
    )

    assert user_id == "service-key-uid"
    assert workspace_id == "service-key-ws"


def test_resolve_on_behalf_ids_jwt_user_cannot_override() -> None:
    """A JWT end-user can never claim a different id via the request body."""
    request = DummyRequest()

    user_id, workspace_id = resolve_on_behalf_ids(
        request,
        "real-user",
        "real-ws",
        user=SimpleNamespace(scopes=[]),
        override_user_id="attacker-uid",
        override_workspace_id="attacker-ws",
    )

    assert user_id == "real-user"
    assert workspace_id == "real-ws"


def test_require_user_id_and_tenant_id_errors() -> None:
    """Missing identity fields raise BaseHTTPException, not a generic error."""
    from fastapi_mongo_base.core.exceptions import BaseHTTPException

    from utils.auth import require_tenant_id, require_user_id

    with pytest.raises(BaseHTTPException) as missing_user:
        require_user_id(SimpleNamespace())
    assert missing_user.value.error_code == "missing_user"

    with pytest.raises(BaseHTTPException) as missing_tenant:
        require_tenant_id(SimpleNamespace(tenant_id=None))
    assert missing_tenant.value.error_code == "missing_tenant"

    assert require_user_id(SimpleNamespace(uid="u1")) == "u1"
    assert require_tenant_id(SimpleNamespace(tenant_id="t1")) == "t1"


def test_is_service_request_rejects_objects_without_headers() -> None:
    with pytest.raises(TypeError):
        is_service_request(object())


@pytest.mark.asyncio
async def test_authorize_create_on_behalf_type_errors() -> None:
    with pytest.raises(TypeError):
        await authorize_create_on_behalf(
            object(),
            DummyRequest(),
            SimpleNamespace(uid="u"),
            DummyData(),
        )
    with pytest.raises(TypeError):
        await authorize_create_on_behalf(
            SimpleNamespace(authorize=AsyncMock()),
            DummyRequest(),
            SimpleNamespace(uid="u"),
            object(),
        )


API_KEY = DummyRequest({"x-api-key": "uak-test"})


@pytest.mark.parametrize(
    "scopes",
    [["admin:ai/*"], ["admin:ai/ai-toolkit/*"], ["*:*"], ["admin:*"]],
)
def test_on_behalf_allows_ai_admin_scopes(scopes: list[str]) -> None:
    """Service accounts with admin on the AI service may act for an end user."""
    assert resolve_on_behalf_ids(
        API_KEY,
        "svc",
        None,
        user=SimpleNamespace(scopes=scopes),
        override_user_id="end-user",
        override_workspace_id="end-ws",
    ) == ("end-user", "end-ws")


@pytest.mark.parametrize(
    "scopes",
    [[], ["manage:ai/*"], ["create:ai/ai-toolkit/*"], ["admin:sso/usso/user"], None],
)
@pytest.mark.parametrize(
    ("override_user", "override_ws"), [("victim", None), (None, "victim-ws")]
)
def test_on_behalf_rejects_keys_without_ai_admin(
    scopes: list[str] | None, override_user: str | None, override_ws: str | None
) -> None:
    """A user-issued key cannot bill another user or workspace."""
    with pytest.raises(BaseHTTPException) as exc:
        resolve_on_behalf_ids(
            API_KEY,
            "key-owner",
            "owner-ws",
            user=SimpleNamespace(scopes=scopes),
            override_user_id=override_user,
            override_workspace_id=override_ws,
        )
    assert exc.value.status_code == 403
    assert exc.value.error_code == "on_behalf_forbidden"


def test_on_behalf_allows_naming_own_identity_without_admin() -> None:
    """Sending the key owner's own ids is not acting for someone else."""
    assert resolve_on_behalf_ids(
        API_KEY,
        "key-owner",
        "owner-ws",
        user=SimpleNamespace(scopes=[]),
        override_user_id="key-owner",
        override_workspace_id="owner-ws",
    ) == ("key-owner", "owner-ws")


@pytest.mark.asyncio
async def test_create_on_behalf_rejects_user_key_for_other_user() -> None:
    """Task creation through a non-admin key cannot target another user."""
    router = SimpleNamespace(authorize=AsyncMock())
    user = SimpleNamespace(user_id="key-owner", scopes=["manage:ai/*"])
    with pytest.raises(BaseHTTPException) as exc:
        await authorize_create_on_behalf(
            router, API_KEY, user, DummyData(user_id="victim")
        )
    assert exc.value.status_code == 403


@pytest.mark.asyncio
async def test_create_on_behalf_rejects_user_key_for_other_workspace() -> None:
    router = SimpleNamespace(authorize=AsyncMock())
    user = SimpleNamespace(user_id="key-owner", workspace_id="own", scopes=[])
    data = DummyWorkspaceData(user_id="key-owner", workspace_id="victim-ws")
    with pytest.raises(BaseHTTPException):
        await authorize_create_on_behalf(router, API_KEY, user, data)


@pytest.mark.asyncio
async def test_create_on_behalf_user_key_for_self_is_allowed() -> None:
    router = SimpleNamespace(authorize=AsyncMock())
    user = SimpleNamespace(user_id="key-owner", workspace_id="own", scopes=[])
    data = DummyWorkspaceData(user_id=None, workspace_id=None)
    await authorize_create_on_behalf(router, API_KEY, user, data)
    assert (data.user_id, data.workspace_id) == ("key-owner", "own")
    router.authorize.assert_not_awaited()

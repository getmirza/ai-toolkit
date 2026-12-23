"""Shared authorization helpers for user-owned resource creation."""

from collections.abc import Awaitable, Mapping
from typing import Any, Protocol, cast, runtime_checkable

from fastapi_mongo_base.core.exceptions import BaseHTTPException
from usso import authorization

# Acting for another user or workspace needs admin on the AI service, i.e. a
# scope such as `admin:ai/*` held by service accounts (e.g. mirza-bot creating
# tasks for its users). Self-service user keys can only act as their owner, so a
# leaked or user-issued key cannot bill someone else.
ON_BEHALF_RESOURCE_PATHS = ("ai/ai-toolkit", "ai/ai-toolkit/on_behalf")


@runtime_checkable
class RequestWithHeaders(Protocol):
    """Minimal request interface needed to identify API-key requests."""

    headers: Mapping[str, str]


@runtime_checkable
class UserOwnedCreateData(Protocol):
    """Minimal object payload interface used for delegated creation."""

    user_id: str | None

    def model_dump(self) -> Mapping[str, object]:
        """Serialize the object payload for authorization."""


@runtime_checkable
class AuthorizingRouter(Protocol):
    """Minimal router authorization interface used for delegated creation."""

    def authorize(self, **kwargs: object) -> Awaitable[object]:
        """Authorize an action using the supplied request context."""


def require_user_id(user: object) -> str:
    """Return the authenticated user id or raise if it is missing."""
    uid = getattr(user, "uid", None) or getattr(user, "user_id", None)
    if not isinstance(uid, str) or not uid:
        raise BaseHTTPException(
            status_code=401,
            error_code="missing_user",
            detail="Authenticated user id is required",
            message={
                "en": "Authenticated user id is required",
                "fa": "شناسه کاربر الزامی است",
            },
        )
    return uid


def require_tenant_id(user: object) -> str:
    """Return the authenticated tenant id or raise if it is missing."""
    tenant_id = getattr(user, "tenant_id", None)
    if not isinstance(tenant_id, str) or not tenant_id:
        raise BaseHTTPException(
            status_code=400,
            error_code="missing_tenant",
            detail="tenant_id is required",
            message={
                "en": "tenant_id is required",
                "fa": "شناسه مستأجر الزامی است",
            },
        )
    return tenant_id


def is_service_request(request: object) -> bool:
    """Return True when the already-authenticated request used an API key."""
    if not isinstance(request, RequestWithHeaders):
        raise TypeError
    return bool(request.headers.get("x-api-key"))


CLIENT_HEADER = "x-mirza-client"
KNOWN_CLIENTS = frozenset({"bot", "qalam", "extension", "web", "dashboard"})


def request_client(request: object, user: object | None = None) -> str:
    """
    Name where a request came from, for its event log.

    A Mirza client names itself with ``X-Mirza-Client`` (bot, qalam,
    extension, web, dashboard). Otherwise the label only says how it
    authenticated: ``service`` (key that acts for users), ``api_key`` or
    ``user`` (a signed-in session) -- never a guess at the app.
    """
    headers = getattr(request, "headers", None) or {}
    named = str(headers.get(CLIENT_HEADER) or "").strip().lower()
    if named in KNOWN_CLIENTS:
        return named
    keyed = bool(headers.get("x-api-key")) or (
        user is not None and _is_service_principal(user)
    )
    if keyed:
        return "service" if user is not None and can_act_on_behalf(user) else "api_key"
    return "user"


def is_free_fallback_denied(
    *, request: object | None = None, user: object | None = None
) -> bool:
    """
    Return True when the caller must get a 402 instead of the free tier.

    Source: CEO policy 2026-10-08. The free fallback is for human end-users
    (web sessions) and official bots. A generic API-key / service caller with
    depleted quota is rejected. Official bots (e.g. mirza-bot) hold admin on
    the AI service and act for end users, so they keep the fallback.
    """
    headers = getattr(request, "headers", None) or {}
    service = bool(headers.get("x-api-key")) or (
        user is not None and _is_service_principal(user)
    )
    return service and not (user is not None and can_act_on_behalf(user))


def _is_service_principal(user: object) -> bool:
    claims = getattr(user, "claims", None) or {}
    # usso stores a verify response nested under "claims", and a key sent as
    # Bearer has no x-api-key header: check both places and the auth method.
    nested = claims.get("claims")
    sub_type = claims.get("sub_type") or (
        nested.get("sub_type") if isinstance(nested, dict) else None
    )
    methods = set(getattr(user, "amr", None) or [])
    return sub_type in ("agent", "api_key") or bool(
        methods & {"api_key", "client_credentials", "agent_jwt"}
    )


def can_act_on_behalf(user: object) -> bool:
    """Return True when the principal holds admin on the AI service."""
    scopes = getattr(user, "scopes", None) or []
    if isinstance(scopes, str):
        scopes = scopes.split()
    return any(
        authorization.check_access(
            user_scopes=list(scopes), resource_path=path, action="admin"
        )
        for path in ON_BEHALF_RESOURCE_PATHS
    )


def _require_on_behalf_access(user: object) -> None:
    if not can_act_on_behalf(user):
        raise BaseHTTPException(
            status_code=403,
            error_code="on_behalf_forbidden",
            detail=(
                "Acting for another user or workspace requires an API key "
                "with admin access to the AI service (e.g. admin:ai/*)"
            ),
            message={
                "en": "This API key cannot act for another user or workspace.",
                "fa": (
                    "این کلید API اجازهٔ انجام کار برای کاربر یا "
                    "فضای کاری دیگر را ندارد."
                ),
            },
        )


def resolve_on_behalf_ids(
    request: object,
    user_id: str,
    workspace_id: str | None,
    *,
    user: object,
    override_user_id: str | None,
    override_workspace_id: str | None,
) -> tuple[str, str | None]:
    """
    Let an AI-admin service (API-key) caller act on behalf of an end user.

    Without this, every request through a shared API key (e.g. mirza-bot,
    acting for many Telegram users through one key) bills and checks quota
    against the key's own identity instead of the actual end user. Only keys
    with admin on the AI service may switch identity; other keys (including
    self-service user keys) get 403 when they ask for another user/workspace.
    JWT end-users can never override this: always billed as themselves.
    """
    if not is_service_request(request):
        return user_id, workspace_id
    target_user = override_user_id or user_id
    target_workspace = override_workspace_id or workspace_id
    if target_user != user_id or target_workspace != workspace_id:
        _require_on_behalf_access(user)
    return target_user, target_workspace


def _resolve_workspace_id_on_behalf(
    request: object, user: object, data: object
) -> None:
    """
    Resolve workspace_id on a create payload that declares the field.

    Mirrors the user_id on-behalf pattern: service (API-key) requests may
    set an explicit workspace_id in the payload to attribute the created
    resource to a specific workspace (e.g. mirza-bot billing a Telegram
    user's own workspace instead of the shared service account's). JWT
    end-users can never claim a workspace other than their own -- always
    pinned to the requester's workspace_id, so a browser client can't
    spoof membership in someone else's workspace.

    No-op for payloads that don't declare a workspace_id field.
    """
    if not hasattr(data, "workspace_id"):
        return
    payload = cast(Any, data)
    user_workspace_id = getattr(user, "workspace_id", None)
    if is_service_request(request):
        payload.workspace_id = getattr(data, "workspace_id", None) or user_workspace_id
        return
    payload.workspace_id = user_workspace_id


async def authorize_create_on_behalf(
    router: object,
    request: object,
    user: object,
    data: object,
    *,
    require_create_authorization: bool = False,
) -> None:
    """
    Allow API-key service calls to create objects for an end user.

    JWT-authenticated users still need normal owner/scope authorization when
    they submit an object for a different user_id.

    When `require_create_authorization` is True, JWT users must pass create
    authorization even for their own user_id (e.g. billing or usage metering).
    Service requests authenticated via API key are still allowed through.
    """
    if not isinstance(router, AuthorizingRouter):
        raise TypeError
    if not isinstance(data, UserOwnedCreateData):
        raise TypeError
    owner_id = require_user_id(user)
    data.user_id = data.user_id or owner_id
    _resolve_workspace_id_on_behalf(request, user, data)
    if is_service_request(request):
        target_workspace = getattr(data, "workspace_id", None)
        own_workspace = getattr(user, "workspace_id", None)
        if data.user_id != owner_id or target_workspace not in (None, own_workspace):
            _require_on_behalf_access(user)
        return
    if not require_create_authorization and data.user_id == owner_id:
        return
    await router.authorize(action="create", user=user, filter_data=data.model_dump())


def is_service_principal(user: object) -> bool:
    """Return True for an API-key or agent principal (not a signed-in person)."""
    return _is_service_principal(user)

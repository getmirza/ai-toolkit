"""Who may use the back-office API, and how each request is attributed."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Literal

from fastapi import Depends, Request
from fastapi_mongo_base.core.exceptions import BaseHTTPException
from usso import UserData, authorization

from server.config import Settings
from utils.auth import can_act_on_behalf, is_service_request, require_user_id
from utils.usso import get_usso

auth = get_usso(raise_exception=True)

# Scope resource for humans on the back-office. Levels follow usso's table:
# ``read`` views; ``update`` writes notes. Do not use ``write``: usso maps
# unknown action words to ``read``, so ``read:`` would then allow writes.
BACKOFFICE_RESOURCE = "ai/backoffice"
Action = Literal["read", "update"]
# How a non-person principal shows itself: a claim ``sub_type`` (top level or
# nested, as usso stores verify responses) or an ``amr`` method (saas
# apps/usage/actor.py uses the same markers).
NON_HUMAN_SUB_TYPES = frozenset({"api_key", "agent"})
NON_HUMAN_METHODS = frozenset({"api_key", "client_credentials", "agent_jwt"})
# The token type usso enforces for JWTs (not a secret).
JWT_ACCESS_TYPE = "access"


@dataclass(frozen=True)
class Admin:
    """The authenticated back-office caller, for audit and logs."""

    user_id: str
    human: bool


def _forbidden(error_code: str, detail: str) -> BaseHTTPException:
    return BaseHTTPException(
        status_code=403,
        error_code=error_code,
        detail=detail,
        message={"en": detail},
    )


def _claim(user: UserData, name: str) -> object | None:
    """Read a claim at the top level or inside the nested ``claims`` object."""
    claims: dict[str, Any] = user.claims or {}
    value = claims.get(name)
    nested = claims.get("claims")
    if value is None and isinstance(nested, dict):
        value = nested.get(name)
    return value


def is_human(request: Request, user: UserData) -> bool:
    """
    Return True only for a person signed in with a JWT access token.

    Positive signal first: usso enforces ``token_type == access`` on JWTs, and
    an API-key verify response carries no such token type. Then refuse any key
    marker, so a key sent as ``Authorization: Bearer`` (no x-api-key header)
    is still not a person.
    """
    if is_service_request(request):
        return False
    if _claim(user, "sub_type") in NON_HUMAN_SUB_TYPES:
        return False
    if NON_HUMAN_METHODS & set(user.amr or []):
        return False
    return str(user.token_type or "") == JWT_ACCESS_TYPE


def _tenant_pinned(user: UserData) -> bool:
    """Return True only when the caller's tenant is the configured tenant."""
    configured = Settings.backoffice_tenant_id
    return bool(configured) and user.tenant_id == configured


def require_backoffice(
    action: Action, *, human_only: bool = False
) -> Callable[..., Admin]:
    """
    Build a dependency that admits back-office callers for ``action``.

    The caller's tenant must be BACKOFFICE_TENANT_ID (fail closed when unset).
    Then allowed: admin on the AI service (e.g. ``admin:ai/*``, which service
    accounts hold), or a scope on ``ai/backoffice`` at ``action`` or higher.
    ``human_only`` also refuses every API key and agent, even admin ones.
    Unauthenticated callers get 401 from usso before this runs.
    """

    def dependency(request: Request, user: UserData = Depends(auth)) -> Admin:
        if not _tenant_pinned(user):
            raise _forbidden(
                "backoffice_tenant_forbidden",
                "This account is outside the back-office tenant.",
            )
        human = is_human(request, user)
        if human_only and not human:
            raise _forbidden(
                "human_required",
                "This action needs a signed-in person, not an API key.",
            )
        scopes = list(user.scopes or [])
        allowed = can_act_on_behalf(user) or authorization.check_access(
            user_scopes=scopes, resource_path=BACKOFFICE_RESOURCE, action=action
        )
        if not allowed:
            raise _forbidden(
                "backoffice_forbidden",
                "This account has no back-office access.",
            )
        return Admin(user_id=require_user_id(user), human=human)

    return dependency

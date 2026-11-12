"""Who may use the back-office API, and how each request is attributed."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

from fastapi import Depends, Request
from fastapi_mongo_base.core.exceptions import BaseHTTPException
from usso import UserData, authorization

from utils.auth import (
    can_act_on_behalf,
    is_service_principal,
    is_service_request,
    require_user_id,
)
from utils.usso import get_usso

auth = get_usso(raise_exception=True)

# Scope resource for humans on the back-office. Levels follow usso's table:
# ``read`` views; ``update`` writes notes. Do not use ``write``: usso maps
# unknown action words to ``read``, so ``read:`` would then allow writes.
BACKOFFICE_RESOURCE = "ai/backoffice"
Action = Literal["read", "update"]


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


def is_human(request: Request, user: UserData) -> bool:
    """Return True for a person signed in with a JWT, False for an API key or agent."""
    return not is_service_request(request) and not is_service_principal(user)


def require_backoffice(
    action: Action, *, human_only: bool = False
) -> Callable[..., Admin]:
    """
    Build a dependency that admits back-office callers for ``action``.

    Allowed: admin on the AI service (e.g. ``admin:ai/*``, which service
    accounts hold), or a scope on ``ai/backoffice`` at ``action`` or higher.
    ``human_only`` also refuses API keys, even admin ones (contact reveal).
    Unauthenticated callers get 401 from usso before this runs.
    """

    def dependency(request: Request, user: UserData = Depends(auth)) -> Admin:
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

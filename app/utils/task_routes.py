"""
Combined task router with USSO authentication.

Syntactic sugar that merges ``AbstractTaskRouter`` (background-task CRUD
with ``/start``, ``/webhook``, ``draftable``, and ``blocking`` support)
and ``AbstractTenantUSSORouter`` (USSO JWT/API-key auth, owner + scope
authorisation, tenant-scoped queries) into a single base class so that
concrete task routers can use single inheritance.
"""

from collections.abc import Callable
from datetime import datetime
from typing import Any, Protocol

from fastapi import APIRouter, BackgroundTasks, Query, Request
from fastapi_mongo_base.models import BaseEntity
from fastapi_mongo_base.routes import AbstractTaskRouter, PaginatedResponse
from fastapi_mongo_base.utils.usso_routes import AbstractTenantUSSORouter
from pydantic import BaseModel

from server.config import Settings
from utils import auth
from utils.auth import require_tenant_id, require_user_id
from utils.inline_source import is_data_url, offload_data_url
from utils.tracing import stamp_meta


class HasRouter(Protocol):
    """Singleton router class that exposes a FastAPI router."""

    router: APIRouter


class AbstractTaskUSSORouter(AbstractTaskRouter, AbstractTenantUSSORouter):
    """
    Task router with USSO authentication.

    All task-based apps (OCR, transcribe, webpage, YouTube, translate,
    promptic) should inherit from this class instead of using multiple
    inheritance.

    Inherited method resolution order (C3 linearisation):

    ``AbstractTaskUSSORouter``
    → ``AbstractTaskRouter``  (task lifecycle: ``/start``, ``/webhook``,
       ``draftable``, ``blocking``, ``background_tasks``)
    → ``AbstractTenantUSSORouter``  (tenant-scoped, ``user_id`` ownership)
    → ``AbstractUSSORouterBase``  (auth, ``authorize()``, ``get_user()``)
    → ``AbstractBaseRouter``  (raw CRUD, ``config_routes``, ``config_schemas``)
    """

    router: APIRouter

    def config_routes(self, **kwargs: object) -> None:
        """Configure CRUD plus task ``/start`` and ``/webhook`` routes."""
        AbstractTaskRouter.config_routes(self, **kwargs)

    def add_typed_create_route(self, handler: Callable[..., object]) -> None:
        """Register POST / with a non-override create handler."""
        self.router.add_api_route(
            "",
            handler,
            methods=["POST"],
            response_model=self.create_response_schema,
            status_code=201,
        )

    async def list_items(
        self,
        request: Request,
        offset: int = Query(0, ge=0),
        limit: int = Query(10, ge=1, le=Settings.page_max_limit),
        created_at_from: datetime | None = None,
        created_at_to: datetime | None = None,
    ) -> PaginatedResponse[Any]:
        """List items; optional ``user_id`` is read from the query string."""
        return await self._list_items(
            request,
            offset,
            limit,
            created_at_from=created_at_from,
            created_at_to=created_at_to,
            user_id=request.query_params.get("user_id"),
        )


def bind_router[RouterT: HasRouter](router_cls: type[RouterT]) -> APIRouter:
    """Instantiate a singleton router class and return its FastAPI router."""
    instance = router_cls()
    return instance.router


def bind_instance[RouterT: HasRouter](router_cls: type[RouterT]) -> RouterT:
    """Instantiate a singleton router class with a typed instance result."""
    return router_cls()


def _fallback_denied_fields(
    model: type[BaseEntity], request: Request, user: object
) -> dict[str, bool]:
    """Record on fallback-capable tasks that the free tier is off-limits."""
    if "fallback_denied" not in model.model_fields:
        return {}
    return {"fallback_denied": auth.is_free_fallback_denied(request=request, user=user)}


async def create_and_start_task(
    router: AbstractTaskUSSORouter,
    request: Request,
    data: BaseModel,
    background_tasks: BackgroundTasks,
    *,
    blocking: bool = False,
    extra: dict[str, object] | None = None,
    refresh: bool = False,
) -> BaseEntity:
    """Authorize, persist, and start a task from a create schema."""
    user = await router.get_user(request)
    await auth.authorize_create_on_behalf(router, request, user, data)
    tenant_id = require_tenant_id(user)
    owner_id = getattr(data, "user_id", None) or require_user_id(user)
    item_data = data.model_dump(exclude_none=True)
    meta_data = stamp_meta(item_data.get("meta_data"))
    meta_data.setdefault("client", auth.request_client(request, user))
    item_data["meta_data"] = meta_data
    if getattr(router.model, "offload_inline_source", False) and is_data_url(
        item_data.get("file_url")
    ):
        item_data["file_url"] = await offload_data_url(
            item_data["file_url"],
            user_id=owner_id,
            workspace_id=getattr(data, "workspace_id", None),
        )
    item = await router.model.create_item({
        **item_data,
        "tenant_id": tenant_id,
        "user_id": owner_id,
        "workspace_id": getattr(data, "workspace_id", None),
        **(extra or {}),
        **_fallback_denied_fields(router.model, request, user),
    })
    from utils import content_cache

    if await content_cache.reuse_or_register(item, refresh=refresh):
        if blocking:
            await content_cache.resolve_follower(item)
        else:
            background_tasks.add_task(content_cache.resolve_follower, item)
        return item
    if blocking:
        hint = (
            {"blocking": True} if getattr(item, "accepts_blocking_hint", False) else {}
        )
        await item.start_processing(**hint)
    else:
        background_tasks.add_task(item.start_processing)
    return item

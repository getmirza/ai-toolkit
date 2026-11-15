"""
Combined task router with USSO authentication.

Syntactic sugar that merges ``AbstractTaskRouter`` (background-task CRUD
with ``/start``, ``/webhook``, ``draftable``, and ``blocking`` support)
and ``AbstractTenantUSSORouter`` (USSO JWT/API-key auth, owner + scope
authorisation, tenant-scoped queries) into a single base class so that
concrete task routers can use single inheritance.
"""

import hashlib
import logging
import re
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Protocol

from fastapi import APIRouter, BackgroundTasks, Query, Request
from fastapi_mongo_base.core.exceptions import BaseHTTPException
from fastapi_mongo_base.models import BaseEntity
from fastapi_mongo_base.routes import AbstractTaskRouter, PaginatedResponse
from fastapi_mongo_base.utils.usso_routes import AbstractTenantUSSORouter
from pydantic import BaseModel
from pymongo.errors import DuplicateKeyError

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


log = logging.getLogger(__name__)

# A caller that may send the same create twice (a timeout, a restarted worker) sends
# one stable key per job. A second create with that key returns the first task and
# starts or bills nothing. Only models with ``accepts_idempotency_key`` read it.
IDEMPOTENCY_HEADER = "Idempotency-Key"
REPLAY_HEADER = "Idempotent-Replayed"
_KEY_PATTERN = re.compile(r"[A-Za-z0-9._:-]{1,200}")


def _key_error(code: str, status_code: int) -> BaseHTTPException:
    return BaseHTTPException(
        status_code=status_code,
        error_code=code,
        detail=code,
        message={"en": code, "fa": code},
    )


def idempotency_key(request: Request | None) -> str | None:
    """Read the caller's key for this create; refuse a malformed one (400)."""
    raw = request.headers.get(IDEMPOTENCY_HEADER) if request is not None else None
    if not isinstance(raw, str):
        return None
    key = raw.strip()
    if not _KEY_PATTERN.fullmatch(key):
        raise _key_error("invalid_idempotency_key", 400)
    return key


def _fingerprint(item_data: dict[str, object]) -> str:
    """Hash the file the caller asked for; other fields may be resolved per deploy."""
    return hashlib.sha256(str(item_data.get("file_url")).encode()).hexdigest()


def scoped_key(tenant_id: str, user_id: str, key: str) -> str:
    """Scope the stored key so one user's key never matches another user's task."""
    return hashlib.sha256(f"{tenant_id}\x00{user_id}\x00{key}".encode()).hexdigest()


async def _earlier_task(model: type[BaseEntity], scoped: str) -> BaseEntity | None:
    return await model.find_one({"idempotency_key": scoped})


def _replay(
    request: Request, earlier: BaseEntity, fingerprint: str, key: str
) -> BaseEntity:
    """Return the first task for this key; refuse a different request under it."""
    if getattr(earlier, "idempotency_fingerprint", None) != fingerprint:
        log.warning("idempotency key %s reused for a different request", key)
        raise _key_error("idempotency_key_reused", 409)
    request.state.idempotent_replay = True
    log.info("idempotent replay: key %s -> task %s", key, earlier.uid)
    return earlier


# A replayed task still in "draft" this long after it was made was never started:
# the create that made it died first (models opt in, see can_restart_stale_draft).
STALE_DRAFT_SECONDS = 60


async def _start_if_never_started(
    model: type[BaseEntity], earlier: BaseEntity, background_tasks: BackgroundTasks
) -> None:
    """Start, exactly once, a task whose first create died before starting it."""
    restartable = getattr(model, "can_restart_stale_draft", None)
    if restartable is None or not restartable():
        return
    if getattr(earlier, "task_status", None) != "draft" or getattr(
        earlier, "cache_source_uid", None
    ):
        return
    now = datetime.now(UTC)
    created = earlier.created_at
    if created.tzinfo is None:
        created = created.replace(tzinfo=UTC)
    if (now - created).total_seconds() < STALE_DRAFT_SECONDS:
        return
    claimed = await model.get_pymongo_collection().find_one_and_update(
        {
            "uid": earlier.uid,
            "task_status": "draft",
            "meta_data.idempotent_restart_at": {"$exists": False},
        },
        {"$set": {"meta_data.idempotent_restart_at": now}},
    )
    if claimed is None:
        return  # another replay won the claim, or the task moved on
    log.warning(
        "idempotent replay: task %s was never started; starting it", earlier.uid
    )
    background_tasks.add_task(earlier.start_processing)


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
    key = (
        idempotency_key(request)
        if getattr(router.model, "accepts_idempotency_key", False)
        else None
    )
    fingerprint = _fingerprint(item_data) if key else None
    scoped = scoped_key(tenant_id, owner_id, key) if key else None
    if scoped:
        earlier = await _earlier_task(router.model, scoped)
        if earlier is not None:
            replay = _replay(request, earlier, fingerprint, key)
            await _start_if_never_started(router.model, replay, background_tasks)
            return replay
        item_data["idempotency_key"] = scoped
        item_data["idempotency_fingerprint"] = fingerprint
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
    try:
        item = await router.model.create_item({
            **item_data,
            "tenant_id": tenant_id,
            "user_id": owner_id,
            "workspace_id": getattr(data, "workspace_id", None),
            **(extra or {}),
            **_fallback_denied_fields(router.model, request, user),
        })
    except DuplicateKeyError:
        # Two creates with one key raced; the unique index let one through.
        earlier = await _earlier_task(router.model, scoped) if scoped else None
        if earlier is None:
            raise
        # The winner's create is alive and starts it; never restart here.
        return _replay(request, earlier, fingerprint, key)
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

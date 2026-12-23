"""Promptic API routes."""

import hashlib
from collections.abc import AsyncIterator
from datetime import datetime
from typing import Any

from fastapi import BackgroundTasks, Query, Request
from fastapi.responses import StreamingResponse
from fastapi_mongo_base.routes import PaginatedResponse
from fastapi_mongo_base.schemas import BaseEntitySchema
from fastapi_mongo_base.tasks import TaskStatusEnum

from server.config import Settings
from utils.auth import (
    authorize_create_on_behalf,
    is_free_fallback_denied,
    require_tenant_id,
    require_user_id,
)
from utils.task_routes import AbstractTaskUSSORouter, bind_router
from utils.tracing import stamp_meta

from . import services
from .models import PrompticTask
from .schemas import PrompticCreate, PrompticSchema


class PrompticRouter(AbstractTaskUSSORouter):
    """Router for promptic API endpoints."""

    model = PrompticTask
    schema = PrompticSchema

    def __init__(self) -> None:
        """Initialize the router."""
        super().__init__(
            user_dependency=None,
            draftable=False,
            prefix="/promptic",
            tags=["Promptic"],
        )

    def config_schemas(
        self, schema: type[BaseEntitySchema], **kwargs: object
    ) -> None:
        """Configure schemas using PrompticCreate for create requests."""
        super().config_schemas(schema, create_request_schema=PrompticCreate, **kwargs)

    def config_routes(self, **kwargs: object) -> None:
        """Configure routes for the router."""
        super().config_routes(
            create_route=False,
            update_route=False,
            webhook_route=False,
            **kwargs,
        )
        self.add_typed_create_route(self.create_promptic_item)

    async def list_items(
        self,
        request: Request,
        offset: int = Query(0, ge=0),
        limit: int = Query(10, ge=1, le=Settings.page_max_limit),
        created_at_from: datetime | None = None,
        created_at_to: datetime | None = None,
    ) -> PaginatedResponse[Any]:
        """List promptic runs for a prompt."""
        return await self._list_items(
            request,
            offset,
            limit,
            created_at_from=created_at_from,
            created_at_to=created_at_to,
            prompt_name=request.query_params.get("prompt_name"),
            user_id=request.query_params.get("user_id"),
        )

    async def create_promptic_item(
        self,
        request: Request,
        prompt_name: str,
        data: PrompticCreate,
        background_tasks: BackgroundTasks,
        blocking: bool = False,
        stream: bool = False,
    ) -> PrompticTask | StreamingResponse:
        """Create a new promptic run for a prompt."""
        user = await self.get_user(request)
        await authorize_create_on_behalf(self, request, user, data)
        tenant_id = require_tenant_id(user)

        services.check_schemas(prompt_name, data)

        data.input_variables.setdefault("language", "Persian")

        item_data = data.model_dump(exclude_none=True)
        if meta_data := stamp_meta(item_data.get("meta_data")):
            item_data["meta_data"] = meta_data
        item_data.setdefault(
            "idempotency_key",
            hashlib.sha256(
                f"{prompt_name}:{data.model_dump_json()}".encode()
            ).hexdigest(),
        )

        item: PrompticTask = await self.model.create_item({
            **item_data,
            "prompt_name": prompt_name,
            "user_id": data.user_id or require_user_id(user),
            "tenant_id": tenant_id,
            "workspace_id": data.workspace_id,
            # Raw API-key callers never get the free tier.
            "fallback_denied": is_free_fallback_denied(request=request, user=user),
        })

        item.task_status = TaskStatusEnum.processing
        await item.save()

        if stream:

            async def generate_stream() -> AsyncIterator[str]:
                import json

                yield item.model_dump_json(ensure_ascii=False) + "\n"
                async for chunk in services.invoke_stream(item):
                    yield json.dumps({"text": chunk}, ensure_ascii=False) + "\n"
                yield json.dumps({"type": "finish"}, ensure_ascii=False) + "\n"

            return StreamingResponse(generate_stream(), media_type="text/event-stream")

        if not blocking:
            background_tasks.add_task(item.start_processing)
            return item

        await item.start_processing()
        return item


router = bind_router(PrompticRouter)

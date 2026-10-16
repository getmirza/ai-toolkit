"""
Conversion task HTTP API.

Implemented:
  POST /conversions/from-media

Deferred (security review before enabling):
  POST /conversions/from-upload
  POST /conversions/from-base64
"""

from __future__ import annotations

from fastapi import BackgroundTasks, Request
from fastapi_mongo_base.errors import BadRequestError
from fastapi_mongo_base.schemas import BaseEntitySchema

from utils.auth import authorize_create_on_behalf, require_tenant_id, require_user_id
from utils.task_routes import AbstractTaskUSSORouter, bind_router
from utils.tracing import stamp_meta

from . import registry
from .media_source import normalize_media_source_uri
from .task_models import ConversionTask
from .task_schemas import ConversionTaskSchema, ConversionTaskSchemaCreate


class ConversionTaskRouter(AbstractTaskUSSORouter):
    """Async conversion tasks (from-media first)."""

    model = ConversionTask
    schema = ConversionTaskSchema
    resource = "conversions"

    def __init__(self) -> None:
        """Mount under /conversions."""
        super().__init__(
            user_dependency=None,
            draftable=False,
            prefix="/conversions",
            tags=["Conversions"],
        )

    def config_schemas(self, schema: type[BaseEntitySchema], **kwargs: object) -> None:
        """Use from-media create schema by default."""
        super().config_schemas(schema, **kwargs)
        self.create_request_schema = ConversionTaskSchemaCreate

    def config_routes(self, **kwargs: object) -> None:
        """Register task routes and the from-media create path."""
        super().config_routes(
            create_route=False,
            update_route=False,
            webhook_route=True,
            **kwargs,
        )
        self.router.add_api_route(
            "/from-media",
            self.create_from_media,
            methods=["POST"],
            response_model=ConversionTaskSchema,
            status_code=201,
        )

    async def create_from_media(
        self,
        request: Request,
        data: ConversionTaskSchemaCreate,
        background_tasks: BackgroundTasks,
    ) -> ConversionTask:
        """Create a conversion task from a Media URI and start processing."""
        user = await self.get_user(request)
        await authorize_create_on_behalf(self, request, user, data)

        # Fail fast: normalize URI + check registry edge before enqueue.
        normalize_media_source_uri(data.source_uri)
        registry.ensure_builtin_strategies()
        if registry.get_edge(data.source_format, data.target_format) is None:
            raise BadRequestError(
                error_code="unsupported_conversion",
                detail=(
                    f"No conversion edge for "
                    f"{data.source_format.value} → {data.target_format.value}"
                ),
                message={
                    "en": "Unsupported conversion",
                    "fa": "این تبدیل پشتیبانی نمی‌شود",
                },
            )

        item_data = data.model_dump(exclude_none=True)
        if meta_data := stamp_meta(item_data.get("meta_data")):
            item_data["meta_data"] = meta_data
        item = await self.model.create_item({
            **item_data,
            "tenant_id": require_tenant_id(user),
            "user_id": data.user_id or require_user_id(user),
            "workspace_id": data.workspace_id,
        })
        background_tasks.add_task(item.start_processing)
        return item


router = bind_router(ConversionTaskRouter)

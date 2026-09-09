"""USSO-authenticated Artifact CRUD (create + retrieve)."""

import logging

from fastapi import Request
from fastapi_mongo_base.errors import BadRequestError
from fastapi_mongo_base.schemas import BaseEntitySchema
from fastapi_mongo_base.utils import usso_routes
from usso.integrations.fastapi import USSOAuthentication

from utils.auth import (
    authorize_create_on_behalf,
    require_tenant_id,
    require_user_id,
)
from utils.task_routes import bind_router

from .enums import ArtifactFormat
from .models import Artifact
from .schemas import ArtifactCreate, ArtifactSchema
from .services import create_artifact_from_text

logger = logging.getLogger(__name__)


class ArtifactRouter(usso_routes.AbstractTenantUSSORouter):
    """Create and retrieve durable Artifacts."""

    model = Artifact
    schema = ArtifactSchema
    resource = "artifacts"

    def __init__(self) -> None:
        """Initialize Artifact router under /artifacts."""
        super().__init__(
            user_dependency=USSOAuthentication(),
            prefix="/artifacts",
            tags=["Artifacts"],
        )

    def config_schemas(self, schema: type[BaseEntitySchema], **kwargs: object) -> None:
        """Use ArtifactCreate for POST bodies."""
        super().config_schemas(schema, **kwargs)
        self.create_request_schema = ArtifactCreate

    def config_routes(
        self,
        *,
        prefix: str = "",
        list_route: bool = True,
        retrieve_route: bool = True,
        create_route: bool = True,
        update_route: bool = True,
        delete_route: bool = True,
        statistics_route: bool = False,
        mine_route: bool = False,
        **_kwargs: object,
    ) -> None:
        """Expose create + retrieve only in Phase 1."""
        super().config_routes(
            prefix=prefix,
            list_route=False,
            retrieve_route=True,
            create_route=False,
            update_route=False,
            delete_route=False,
            statistics_route=False,
            mine_route=False,
            **_kwargs,
        )
        self.router.add_api_route(
            "",
            self.create_artifact,
            methods=["POST"],
            response_model=self.create_response_schema,
            status_code=201,
        )

    async def create_artifact(self, request: Request, data: ArtifactCreate) -> Artifact:
        """Upload content to Media and persist Artifact metadata."""
        user = await self.get_user(request)
        await authorize_create_on_behalf(self, request, user, data)

        if data.content is None or data.content == "":
            raise BadRequestError(
                error_code="missing_content",
                detail="content is required to create an Artifact",
                message={
                    "en": "content is required",
                    "fa": "محتوا الزامی است",
                },
            )
        if data.format not in {ArtifactFormat.markdown, ArtifactFormat.html}:
            raise BadRequestError(
                error_code="unsupported_create_format",
                detail=(
                    "JSON create currently supports text formats "
                    "(markdown, html); use bytes ingest for binary formats"
                ),
            )

        artifact = await create_artifact_from_text(
            text=data.content,
            artifact_format=data.format,
            user_id=data.user_id or require_user_id(user),
            tenant_id=require_tenant_id(user),
            workspace_id=data.workspace_id or getattr(user, "workspace_id", None),
            artifact_type=data.type,
            title=data.title,
            original_name=data.original_name,
            language=data.language,
            source=data.source,
            parent_artifact_id=data.parent_artifact_id,
            meta_data=data.meta_data,
        )
        logger.info(
            "convert.manual_verify artifact_create id=%s format=%s source=%s "
            "storage_uri=%s",
            artifact.uid,
            artifact.format.value,
            artifact.source,
            artifact.storage_uri,
        )
        return artifact


router = bind_router(ArtifactRouter)

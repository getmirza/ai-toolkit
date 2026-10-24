"""USSO-authenticated Artifact conversion API."""

import logging

from fastapi import APIRouter, Depends, Request
from usso import UserData

from apps.artifacts.models import Artifact
from apps.artifacts.schemas import ArtifactSchema
from utils.auth import require_tenant_id, require_user_id, resolve_on_behalf_ids
from utils.usso import get_usso

from . import registry
from .errors import ConversionFailedError
from .schemas import ConversionFormatEdge, ConvertRequest
from .services import convert_artifact

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/convert", tags=["Converter"])
auth = get_usso(raise_exception=True)


@router.post("", response_model=ArtifactSchema, status_code=201)
async def convert(
    request: Request,
    data: ConvertRequest,
    user: UserData = Depends(auth),
) -> Artifact:
    """Convert an Artifact to ``target_format`` and return the derived Artifact."""
    owner_id = require_user_id(user)
    workspace_raw = getattr(user, "workspace_id", None)
    default_workspace = workspace_raw if isinstance(workspace_raw, str) else None
    user_id, workspace_id = resolve_on_behalf_ids(
        request,
        owner_id,
        data.workspace_id or default_workspace,
        user=user,
        override_user_id=data.user_id,
        override_workspace_id=data.workspace_id,
    )
    try:
        return await convert_artifact(
            artifact_id=data.artifact_id,
            target_format=data.target_format,
            user_id=user_id,
            tenant_id=require_tenant_id(user),
            workspace_id=workspace_id,
        )
    except ConversionFailedError:
        # Sentry records 5xx responses by itself, not this 422: log it here
        # once, with the renderer exception as the cause.
        logger.exception(
            "convert.conversion_failed artifact_id=%s target_format=%s",
            data.artifact_id,
            data.target_format.value,
        )
        raise


@router.get("/formats", response_model=list[ConversionFormatEdge])
async def list_conversion_formats(
    user: UserData = Depends(auth),
) -> list[ConversionFormatEdge]:
    """List registered conversion edges in the Artifact format graph."""
    del user  # auth-gated discovery; no user-specific filtering yet
    registry.ensure_builtin_strategies()
    return [
        ConversionFormatEdge(
            source_format=edge.source_format,
            target_format=edge.target_format,
            name=edge.name,
        )
        for edge in registry.list_edges()
    ]

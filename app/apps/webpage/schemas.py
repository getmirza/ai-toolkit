"""Webpage extraction task schemas."""

from fastapi_mongo_base.schemas import BaseEntitySchema
from fastapi_mongo_base.tasks import TaskCreateFieldsMixin
from pydantic import Field

from utils.stored_task import StoredTaskMixin
from utils.workspace import WorkspaceScopedSchema


class WebpageTaskSchemaCreate(TaskCreateFieldsMixin, WorkspaceScopedSchema):
    """Schema for creating a webpage extraction task."""

    url: str = Field(..., min_length=1, description="Public webpage URL to extract")
    webhook_custom_headers: dict | None = None


class WebpageTaskSchema(StoredTaskMixin, WorkspaceScopedSchema, BaseEntitySchema):
    """Complete webpage extraction task schema with result."""

    user_id: str
    tenant_id: str
    url: str = Field(..., min_length=1, description="Public webpage URL to extract")
    result: str | None = None
    usage_amount: float | None = None
    usage_id: str | None = None
    provider_meta: dict | None = None

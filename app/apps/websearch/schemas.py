"""Web search task schemas."""

from fastapi_mongo_base.schemas import BaseEntitySchema
from fastapi_mongo_base.tasks import TaskCreateFieldsMixin
from pydantic import Field

from utils.stored_task import StoredTaskMixin
from utils.workspace import WorkspaceScopedSchema


class WebSearchTaskSchemaCreate(TaskCreateFieldsMixin, WorkspaceScopedSchema):
    """Fields accepted when creating a web search task."""

    query: str = Field(..., min_length=1, description="Search query")
    num_results: int = Field(default=10, ge=1, le=50)
    include_domains: list[str] | None = None
    exclude_domains: list[str] | None = None


class WebSearchTaskSchema(StoredTaskMixin, WorkspaceScopedSchema, BaseEntitySchema):
    """Complete web search task schema with lifecycle tracking."""

    user_id: str
    tenant_id: str
    query: str = Field(..., min_length=1, description="Search query")
    num_results: int = Field(default=10, ge=1, le=50)
    include_domains: list[str] | None = None
    exclude_domains: list[str] | None = None
    result: dict | None = None
    search_provider: str = "exa"
    usage_amount: float | None = None
    usage_id: str | None = None
    provider_meta: dict | None = None

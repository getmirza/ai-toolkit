"""Translation task schemas and data models."""

from fastapi_mongo_base.schemas import BaseEntitySchema
from fastapi_mongo_base.tasks import TaskCreateFieldsMixin
from pydantic import Field

from utils.stored_task import StoredTaskMixin
from utils.workspace import WorkspaceScopedSchema


class TranslateSchemaCreate(TaskCreateFieldsMixin, WorkspaceScopedSchema):
    """Schema for creating a new translation task."""

    text: str
    language: str | None = Field(
        default="Persian",
        description="Target language for the translation",
    )


class TranslateSchema(StoredTaskMixin, WorkspaceScopedSchema, BaseEntitySchema):
    """Complete translation task schema including result and usage fields."""

    user_id: str
    tenant_id: str
    text: str
    language: str | None = Field(
        default="Persian",
        description="Target language for the translation",
    )
    result: str | None = None
    provider_meta: dict | None = None
    usage_amount: float | None = None
    usage_id: str | None = None

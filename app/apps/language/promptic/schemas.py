"""Schemas for promptic task management."""

from datetime import datetime

from fastapi_mongo_base.schemas import BaseEntitySchema
from fastapi_mongo_base.tasks import TaskCreateFieldsMixin
from pydantic import Field

from utils.free_fallback.policy import FreeFallbackFieldsMixin
from utils.stored_task import StoredTaskMixin
from utils.workspace import WorkspaceScopedSchema


class PrompticCreate(TaskCreateFieldsMixin, WorkspaceScopedSchema):
    """Schema for creating a promptic run."""

    input_variables: dict[str, object] = Field(
        default_factory=dict,
        description="Jinja2 variables for template rendering",
    )
    idempotency_key: str | None = Field(
        default=None,
        description="Custom idempotency key for deduplication",
    )
    ask_before_free_fallback: bool = Field(
        default=False,
        description=(
            "Without credit, fail with insufficient_quota:free_available instead "
            "of running free, so the client can ask the user first"
        ),
    )


class PrompticSchema(
    FreeFallbackFieldsMixin, StoredTaskMixin, WorkspaceScopedSchema, BaseEntitySchema
):
    """Complete promptic schema with lifecycle tracking."""

    ask_before_free_fallback: bool = Field(
        default=False,
        description=(
            "Without credit, fail with insufficient_quota:free_available instead "
            "of running free, so the client can ask the user first"
        ),
    )
    user_id: str
    tenant_id: str
    input_variables: dict[str, object] = Field(
        default_factory=dict,
        description="Jinja2 variables for template rendering",
    )
    prompt_name: str = Field(..., description="Name of the prompt template")
    idempotency_key: str = Field(
        ...,
        description="SHA256 hash for deduplication (auto-generated if not provided)",
    )
    result: str | None = Field(
        default=None,
        description="LLM response text",
    )
    provider_meta: dict[str, object] | None = Field(
        default=None,
        description="Raw provider/model usage metadata for later pay-as-you-go billing",
    )
    usage_amount: float | None = Field(
        default=None,
        description="Metered usage amount charged through finance",
    )
    usage_id: str | None = Field(
        default=None,
        description="Finance usage record uid",
    )
    error: str | None = Field(
        default=None,
        description="Error message if execution failed",
    )
    completed_at: datetime | None = Field(
        default=None,
        description="Timestamp when task completed",
    )
    webhook_failed: bool = Field(
        default=False,
        description="True if webhook delivery failed after all retries",
    )

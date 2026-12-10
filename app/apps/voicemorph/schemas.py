"""Voice morphing task schemas."""

import base64

from fastapi_mongo_base.schemas import BaseEntitySchema
from fastapi_mongo_base.tasks import TaskCreateFieldsMixin
from pydantic import Field, field_serializer

from utils.stored_task import StoredTaskMixin
from utils.workspace import WorkspaceScopedSchema


class VoiceMorphTaskSchemaCreate(TaskCreateFieldsMixin, WorkspaceScopedSchema):
    """Schema for creating a voice morph task."""

    audio_url: str = Field(..., description="Source audio URL to morph")
    voice_reference_url: str | None = Field(None, description="Reference voice URL")
    model: str = "openai/whisper-1"
    pitch_shift: float | None = None
    speed_factor: float | None = None


class VoiceMorphTaskSchema(StoredTaskMixin, WorkspaceScopedSchema, BaseEntitySchema):
    """Full voice morph task schema, including provider result fields."""

    user_id: str
    tenant_id: str
    audio_url: str = Field(..., description="Source audio URL to morph")
    voice_reference_url: str | None = Field(None, description="Reference voice URL")
    model: str = "openai/whisper-1"
    pitch_shift: float | None = None
    speed_factor: float | None = None
    result_url: str | None = None
    result_data: bytes | None = None
    provider: str = "replicate"
    usage_amount: float | None = None
    usage_id: str | None = None
    provider_meta: dict | None = None

    @field_serializer("result_data", when_used="json")
    def _result_data_base64(self, value: bytes | None) -> str | None:
        """Send audio bytes as base64 in JSON; raw MP3 is not valid UTF-8."""
        return base64.b64encode(value).decode() if value is not None else None

"""Text-to-speech task schemas."""

import base64

from fastapi_mongo_base.schemas import BaseEntitySchema
from fastapi_mongo_base.tasks import TaskCreateFieldsMixin
from pydantic import Field, field_serializer

from server.config import Settings
from utils.free_fallback.policy import FreeFallbackFieldsMixin
from utils.stored_task import StoredTaskMixin
from utils.workspace import WorkspaceScopedSchema


class TextToSpeechTaskSchemaCreate(TaskCreateFieldsMixin, WorkspaceScopedSchema):
    """Schema for creating a text-to-speech task."""

    text: str = Field(..., min_length=1, description="Text to convert to speech")
    model: str = Settings.default_tts_model
    voice: str = "Zephyr"
    response_format: str = "mp3"
    speed: float = 1.0


class TextToSpeechTaskSchema(
    FreeFallbackFieldsMixin, StoredTaskMixin, WorkspaceScopedSchema, BaseEntitySchema
):
    """Full text-to-speech task schema, including provider result fields."""

    user_id: str
    tenant_id: str
    text: str = Field(..., min_length=1, description="Text to convert to speech")
    model: str = Settings.default_tts_model
    voice: str = "Zephyr"
    response_format: str = "mp3"
    speed: float = 1.0
    result_url: str | None = None
    result_data: bytes | None = None
    provider: str = "openrouter"
    usage_amount: float | None = None
    usage_id: str | None = None
    provider_meta: dict | None = None

    @field_serializer("result_data", when_used="json")
    def _result_data_base64(self, value: bytes | None) -> str | None:
        """Send audio bytes as base64 in JSON; raw MP3 is not valid UTF-8."""
        return base64.b64encode(value).decode() if value is not None else None

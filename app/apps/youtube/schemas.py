"""YouTube transcription task schemas."""

from fastapi_mongo_base.schemas import BaseEntitySchema
from fastapi_mongo_base.tasks import TaskCreateFieldsMixin
from pydantic import Field, field_validator

from apps.transcribe.subtitles import StoredCue
from utils.stored_task import StoredTaskMixin
from utils.workspace import WorkspaceScopedSchema

from .video_id import YouTubeVideoIdTypeError, parse_youtube_video_id


class YoutubeTranscriptTaskSchemaCreate(TaskCreateFieldsMixin, WorkspaceScopedSchema):
    """Schema for creating a YouTube transcription task."""

    video_id: str = Field(
        ...,
        description="YouTube video id or full YouTube URL",
    )

    @field_validator("video_id", mode="before")
    @classmethod
    def validate_video_id(cls, v: str) -> str:
        """Normalize a YouTube video id or supported URL to a bare video id."""
        if not isinstance(v, str):
            raise YouTubeVideoIdTypeError
        return parse_youtube_video_id(v)


class YoutubeTranscriptTaskSchema(
    StoredTaskMixin, WorkspaceScopedSchema, BaseEntitySchema
):
    """Complete YouTube transcription task schema with result."""

    user_id: str
    tenant_id: str
    video_id: str = Field(
        ...,
        description="YouTube video id or full YouTube URL",
    )
    result: str | None = None
    usage_amount: float | None = None
    usage_id: str | None = None
    provider_meta: dict | None = None
    # Timed caption lines for subtitle export; kept out of webhooks.
    subtitle_cues: list[StoredCue] | None = None
    # Finished subtitle files by language ("orig" or a code).
    subtitle_exports: dict[str, str] | None = None

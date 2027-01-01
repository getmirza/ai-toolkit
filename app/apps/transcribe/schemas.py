"""Transcribe task schemas and data models."""

import base64
import binascii
import json
from datetime import datetime
from io import BytesIO

from fastapi import Form
from fastapi_mongo_base.core.exceptions import BaseHTTPException
from fastapi_mongo_base.schemas import BaseEntitySchema
from fastapi_mongo_base.tasks import TaskCreateFieldsMixin
from pydantic import BaseModel, Field, model_validator

from utils.downloaders import download_bytes
from utils.free_fallback.policy import FreeChoice, FreeFallbackFieldsMixin
from utils.inline_source import InlineSourceGuardMixin, is_media_reference
from utils.integrations.media import (
    download_by_storage_uri,
    internal_media_file_uid,
    media_storage_uri,
)
from utils.stored_task import StoredTaskMixin
from utils.workspace import WorkspaceScopedSchema

from . import lane as lanes
from . import model_names
from .speakers import Diarization, Segment, SpeakerSummary
from .subtitles import StoredCue

_LANGUAGE = (
    "Spoken language as a code (ar, tr, de, ...), used with model mirza-stt-tiny only; "
    "GET /openai/v1/models lists them. Left out: it is detected."
)


class TranscribeTaskSchemaCreate(TaskCreateFieldsMixin, WorkspaceScopedSchema):
    """Schema for creating a new transcription task."""

    file_url: str
    audio_duration_seconds: float | None = Field(
        default=None,
        ge=0,
        description="Known audio duration in seconds, if the client already has it.",
    )
    provider: str = "soniox"
    # A provider-style id or a Mirza name (see model_names.py).
    model: str | None = None
    language: str | None = Field(default=None, max_length=20, description=_LANGUAGE)
    # ``batch`` runs only while no fast task waits (see lane.py).
    lane: lanes.Lane = lanes.FAST
    # Opt-in (bot): an unfunded task waits for the user's choice instead of
    # moving to the free tier at once. Other clients keep the automatic path.
    ask_before_free_fallback: bool = Field(
        default=False,
        description="Ask the user before the free tier when credit is short.",
    )
    # Filled in on create: the stable public name and the batch start policy.
    mirza_model: str | None = None
    lane_note: str | None = None

    @model_validator(mode="after")
    def _apply_names_and_lane(self) -> "TranscribeTaskSchemaCreate":
        """Resolve a Mirza model name to its provider and set the lane note."""
        provider, model, name = model_names.resolve(self.provider, self.model)
        if (provider, model, name) != (self.provider, self.model, self.mirza_model):
            self.provider, self.model, self.mirza_model = provider, model, name
        note = lanes.start_note(self.lane)
        if note != self.lane_note:
            self.lane_note = note
        return self

    async def file_content(self) -> BytesIO:
        """Fetch and return audio file content from URL."""
        if hasattr(self, "_file_content"):
            return getattr(self, "_file_content", BytesIO())

        self._file_content = BytesIO()
        if self.file_url.startswith("data:"):
            _, _, encoded_payload = self.file_url.partition(",")
            try:
                self._file_content.write(base64.b64decode(encoded_payload))
            except binascii.Error:
                self._file_content.seek(0)
                return self._file_content
            self._file_content.seek(0)
            return self._file_content

        if is_media_reference(self.file_url):
            audio = await download_by_storage_uri(self.file_url)
            self._file_content = BytesIO(audio)
            return self._file_content

        file_uid = internal_media_file_uid(self.file_url)
        if file_uid:
            audio = await download_by_storage_uri(media_storage_uri(file_uid))
            self._file_content = BytesIO(audio)
            return self._file_content

        self._file_content = await download_bytes(self.file_url)
        return self._file_content

    async def file_content_base64(self) -> str:
        """Return audio file content encoded as base64 string."""
        content = await self.file_content()
        return base64.b64encode(content.getvalue()).decode("utf-8")


class TranscribeFreeFallbackChoice(BaseModel):
    """The user's answer to "run on the free tier?" for a waiting task."""

    choice: FreeChoice


class ChunkMetadata(BaseModel):
    """Metadata for a transcribed audio chunk."""

    chunk_id: int
    start_ms: int
    end_ms: int
    file_path: str
    job_id: str | None = None
    text: str | None = None


class TranscribeTaskUploadFormSchema(TaskCreateFieldsMixin):
    """Multipart form fields for direct transcription uploads."""

    audio_duration_seconds: float | None = Field(default=None, ge=0)
    provider: str = "soniox"
    model: str | None = None
    language: str | None = Field(default=None, max_length=20, description=_LANGUAGE)
    lane: lanes.Lane = lanes.FAST

    @classmethod
    def as_form(
        cls,
        audio_duration_seconds: float | None = Form(None),
        provider: str = Form("soniox"),
        model: str | None = Form(None),
        language: str | None = Form(None, max_length=20, description=_LANGUAGE),
        lane: str = Form(lanes.FAST),
        user_id: str | None = Form(None),
        webhook_url: str | None = Form(None),
        meta_data: str | None = Form(None),
    ) -> "TranscribeTaskUploadFormSchema":
        """Parse multipart form fields."""
        try:
            parsed_meta_data = (
                json.loads(meta_data)
                if isinstance(meta_data, str) and meta_data
                else None
            )
        except json.JSONDecodeError as exc:
            raise BaseHTTPException(
                status_code=422,
                error_code="invalid_json",
                detail="meta_data must be valid JSON.",
                message={"en": "meta_data must be valid JSON."},
            ) from exc

        parsed_lane = lanes.parse(lane)
        if parsed_lane is None:
            raise BaseHTTPException(
                status_code=422,
                error_code="invalid_lane",
                detail="lane must be fast or batch.",
                message={"en": "lane must be fast or batch."},
            )

        return cls(
            audio_duration_seconds=audio_duration_seconds,
            provider=provider,
            model=model,
            language=language if isinstance(language, str) else None,
            lane=parsed_lane,
            user_id=user_id,
            webhook_url=webhook_url,
            webhook_custom_headers=None,
            meta_data=parsed_meta_data,
        )


class TranscribeTaskBase64Schema(TaskCreateFieldsMixin):
    """Base64 upload payload for transcription tasks."""

    content_base64: str = Field(..., min_length=1)
    mime_type: str = "application/octet-stream"
    audio_duration_seconds: float | None = Field(default=None, ge=0)
    provider: str = "soniox"
    model: str | None = None
    language: str | None = Field(default=None, max_length=20, description=_LANGUAGE)
    lane: lanes.Lane = lanes.FAST

    def to_create_schema(self) -> TranscribeTaskSchemaCreate:
        """Transcribe create schema represented as a data URL."""
        encoded_payload = self.content_base64.strip()
        file_url = (
            encoded_payload
            if encoded_payload.startswith("data:")
            else f"data:{self.mime_type};base64,{encoded_payload}"
        )
        return TranscribeTaskSchemaCreate(
            file_url=file_url,
            audio_duration_seconds=self.audio_duration_seconds,
            provider=self.provider,
            model=self.model,
            language=self.language,
            lane=self.lane,
            user_id=self.user_id,
            webhook_url=self.webhook_url,
            webhook_custom_headers=self.webhook_custom_headers,
            meta_data=self.meta_data,
        )


class TranscribeTaskSchema(
    InlineSourceGuardMixin,
    FreeFallbackFieldsMixin,
    StoredTaskMixin,
    WorkspaceScopedSchema,
    BaseEntitySchema,
):
    """Complete transcription task schema including result and chunk metadata."""

    user_id: str
    tenant_id: str
    file_url: str
    # Set only from the Idempotency-Key header, scoped to tenant and user
    # (utils/task_routes.scoped_key); never from the request body.
    idempotency_key: str | None = None
    idempotency_fingerprint: str | None = None
    audio_duration_seconds: float | None = None
    provider: str = "soniox"
    model: str | None = None
    # The language asked for with ``mirza-stt-tiny``; None: it is heard.
    language: str | None = None
    # The stable public name of the tier ("mirza-stt" / "mirza-stt-economy"),
    # whichever provider ends up serving it; ``provider``/``model`` are internal.
    mirza_model: str | None = None
    # Queue lane ("fast" or "batch") and, for batch, when it starts.
    lane: str = lanes.FAST
    lane_note: str | None = None
    # Opt-in (bot): stop an unfunded task and ask the user before the free tier.
    ask_before_free_fallback: bool = False
    # Set when the task waits for that choice: coins it needs and coins held.
    fallback_choice_amount: float | None = None
    fallback_choice_balance: float | None = None
    # When the question was asked (expiry) and when a tap claimed it (recovery).
    fallback_asked_at: datetime | None = None
    fallback_choice_at: datetime | None = None
    result: str | None = None
    usage_amount: float | None = None
    usage_id: str | None = None
    provider_meta: dict | None = None
    transcription_job_id: str | None = None
    # Who may write the result ("soniox" or "shenava" when a slow Soniox job
    # is hedged); the first to claim it wins and the other is dropped.
    completion_claim: str | None = None
    # Current persisted work phase exposed to the bot poller and callbacks.
    processing_phase: str | None = None
    # Provider failure state is persisted for support/analytics, not only
    # collapsed into the generic task_report string.
    failure_stage: str | None = None
    failure_code: str | None = None
    failure_detail: str | None = None
    attempt_count: int = 0
    chunks: list[ChunkMetadata] | None = None
    # Shown to the user when the task is accepted (see eta.py for the model).
    estimated_seconds: int | None = None
    estimated_range_seconds: list[int] | None = None
    estimated_completion_at: datetime | None = None
    estimate_basis: str | None = None
    # Timed lines for subtitle export; kept out of webhooks (see models.py).
    subtitle_cues: list[StoredCue] | None = None
    # Finished subtitle files by language ("orig" or a code), so a repeat tap
    # is answered from here and never billed twice.
    subtitle_exports: dict[str, str] | None = None
    # Who said what and when (see speakers.py). All three stay None until the
    # task completes, and also when the engine gives no word times (economy
    # engine, X posts). ``segments`` is left out of webhooks (see models.py).
    segments: list[Segment] | None = None
    speakers: list[SpeakerSummary] | None = None
    diarization: Diarization | None = None

    async def file_content(self) -> BytesIO:
        """Fetch and return audio file content from URL."""
        if hasattr(self, "_file_content"):
            return getattr(self, "_file_content", BytesIO())

        self._file_content = BytesIO()
        if self.file_url.startswith("data:"):
            _, _, encoded_payload = self.file_url.partition(",")
            try:
                self._file_content.write(base64.b64decode(encoded_payload))
            except binascii.Error:
                self._file_content.seek(0)
                return self._file_content
            self._file_content.seek(0)
            return self._file_content

        if is_media_reference(self.file_url):
            audio = await download_by_storage_uri(self.file_url)
            self._file_content = BytesIO(audio)
            return self._file_content

        file_uid = internal_media_file_uid(self.file_url)
        if file_uid:
            audio = await download_by_storage_uri(media_storage_uri(file_uid))
            self._file_content = BytesIO(audio)
            return self._file_content

        self._file_content = await download_bytes(self.file_url)
        return self._file_content

    async def file_content_base64(self) -> str:
        """Return audio file content encoded as base64 string."""
        content = await self.file_content()
        return base64.b64encode(content.getvalue()).decode("utf-8")

    @property
    def audio_duration(self) -> float:
        """Known audio duration in seconds without network/file I/O."""
        if self.audio_duration_seconds is not None:
            return self.audio_duration_seconds

        if self.provider_meta:
            usage = self.provider_meta.get("usage")
            if isinstance(usage, dict):
                seconds = usage.get("audio_duration_seconds")
                if isinstance(seconds, int | float):
                    return float(seconds)

        if self.chunks:
            return max(chunk.end_ms for chunk in self.chunks) / 1000

        meta_data = self.meta_data or {}
        duration = meta_data.get("audio_duration_seconds")
        if isinstance(duration, int | float):
            return float(duration)

        duration_ms = meta_data.get("audio_duration_ms")
        if isinstance(duration_ms, int | float):
            return float(duration_ms) / 1000

        return 0.0

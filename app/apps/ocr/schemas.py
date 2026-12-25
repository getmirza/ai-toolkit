"""OCR task schemas and data models."""

import base64
import binascii
import json
from enum import StrEnum
from io import BytesIO

import pymupdf
from fastapi import Form
from fastapi_mongo_base.core.exceptions import BaseHTTPException
from fastapi_mongo_base.schemas import BaseEntitySchema
from fastapi_mongo_base.tasks import TaskCreateFieldsMixin
from pydantic import Field, field_validator

from utils.downloaders import download_bytes
from utils.free_fallback.policy import FreeFallbackFieldsMixin
from utils.inline_source import InlineSourceGuardMixin, is_media_reference
from utils.integrations.media import download_by_storage_uri
from utils.stored_task import StoredTaskMixin
from utils.workspace import WorkspaceScopedSchema

# Restarts a task survived by resuming (see services.resume_stuck_ocr_tasks).
# The count belongs to the task that was interrupted: a client resending a
# task copies its old meta_data, and a copied count would end the new task at
# its first restart (2026-10-31: a resent manhwa PDF, interrupted_repeatedly).
RESUME_COUNTER_KEY = "ocr_resumes"
RUNNING_KEY = "ocr_slot_held"  # set once a task got a slot (not just queued)


class OcrEngineType(StrEnum):
    """Supported OCR engine types."""

    llm = "llm"
    paddle = "paddle"
    paddleocr_vl_1_5 = "paddleocr_vl_1_5"
    pipeline = "pipeline"
    document_intelligence = "document_intelligence"


class OcrRefineMode(StrEnum):
    """Supported post-OCR refine modes."""

    off = "off"
    on = "on"


def _first_pages(content: BytesIO, pages: int) -> BytesIO:
    """Return a PDF of the first ``pages`` pages; anything else is unchanged."""
    data = content.getvalue()
    if not data.startswith(b"%PDF"):
        return content
    with pymupdf.open(stream=data, filetype="pdf") as document:
        if document.page_count <= pages:
            return content
        document.select(list(range(pages)))
        return BytesIO(document.tobytes(garbage=1))


class FirstPagesMixin:
    """Read the file to process: cut to ``max_pages`` when that is set."""

    max_pages: int | None

    async def file_content(self) -> BytesIO:
        """Return the file, or its first ``max_pages`` pages."""
        content = await self._source_content()
        if self.max_pages and not getattr(self, "_cut", False):
            self._file_content = content = _first_pages(content, self.max_pages)
            self._cut = True
        return content


class OcrTaskSchemaCreate(
    FirstPagesMixin, TaskCreateFieldsMixin, WorkspaceScopedSchema
):
    """Schema for creating a new OCR task."""

    file_url: str = Field(
        min_length=1,
        description="The URL of the file or base64 encoded data to be OCRed",
    )
    max_pages: int | None = Field(
        None,
        ge=1,
        description=(
            "Process only the first pages of a PDF (a user whose credit covers "
            "part of a file). Only those pages are read and charged."
        ),
    )
    webhook_custom_headers: dict | None = Field(
        None, description="Custom headers to send with the OCR result"
    )
    ocr_engine: OcrEngineType | None = Field(
        None,
        description=(
            "OCR engine: pipeline (default), llm, paddleocr_vl_1_5, or "
            "document_intelligence (AST-based pipeline with real DOCX tables/"
            "OMML equations/headers-footers). When omitted, server default is used."
        ),
    )
    ocr_refine: OcrRefineMode | None = Field(
        None,
        description=(
            "Optional post-OCR context-aware rewrite. Request overrides "
            "OCR_REFINE. Default off."
        ),
    )
    ocr_instruction: str | None = Field(
        None,
        description=(
            "Constrained correction applied only when refine is on "
            "(e.g. 'Amin is Amir everywhere'). Not a general caption prompt."
        ),
    )

    @field_validator("meta_data")
    @classmethod
    def _starts_with_no_resumes(cls, meta: dict | None) -> dict | None:
        """Start a new task at zero restarts, whatever the client copied."""
        if not meta or not ({RESUME_COUNTER_KEY, RUNNING_KEY} & meta.keys()):
            return meta
        return {
            k: v for k, v in meta.items() if k not in {RESUME_COUNTER_KEY, RUNNING_KEY}
        }

    @property
    def is_pdf(self) -> bool:
        """Check if the file URL points to a PDF file."""
        return self.file_url.endswith(".pdf")

    async def _source_content(self) -> BytesIO:
        """Fetch and return file content from URL or data URL."""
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
            self._file_content = BytesIO(await download_by_storage_uri(self.file_url))
            return self._file_content

        self._file_content = await download_bytes(self.file_url)
        return self._file_content

    async def file_content_base64(self) -> str:
        """Return file content encoded as base64 string."""
        content = await self.file_content()
        return base64.b64encode(content.getvalue()).decode("utf-8")


class OcrTaskUploadFormSchema(TaskCreateFieldsMixin):
    """Schema for multipart form upload of OCR tasks."""

    webhook_custom_headers: dict | None = None
    ocr_engine: OcrEngineType | None = None
    ocr_refine: OcrRefineMode | None = None
    ocr_instruction: str | None = None

    @classmethod
    def as_form(
        cls,
        user_id: str | None = Form(None),
        webhook_url: str | None = Form(None),
        webhook_custom_headers: str | None = Form(None),
        meta_data: str | None = Form(None),
        ocr_engine: str | None = Form(None),
        ocr_refine: str | None = Form(None),
        ocr_instruction: str | None = Form(None),
    ) -> "OcrTaskUploadFormSchema":
        """Parse form fields into a validated schema instance."""
        try:
            parsed_webhook_headers = (
                json.loads(webhook_custom_headers) if webhook_custom_headers else None
            )
            parsed_meta_data = json.loads(meta_data) if meta_data else None
        except json.JSONDecodeError as exc:
            msg = "webhook_custom_headers and meta_data must be valid JSON."
            raise BaseHTTPException(
                status_code=422,
                error_code="invalid_json",
                detail=msg,
                message={"en": msg},
            ) from exc

        return cls(
            user_id=user_id,
            webhook_url=webhook_url,
            webhook_custom_headers=parsed_webhook_headers,
            meta_data=parsed_meta_data,
            ocr_engine=(
                OcrEngineType(ocr_engine) if isinstance(ocr_engine, str) else None
            ),
            ocr_refine=(
                OcrRefineMode(ocr_refine) if isinstance(ocr_refine, str) else None
            ),
            ocr_instruction=(
                ocr_instruction if isinstance(ocr_instruction, str) else None
            ),
        )


class OcrTaskBase64Schema(TaskCreateFieldsMixin):
    """Base64 upload payload for OCR tasks."""

    content_base64: str = Field(..., min_length=1)
    mime_type: str = "application/octet-stream"
    webhook_custom_headers: dict | None = None
    ocr_engine: OcrEngineType | None = None
    ocr_refine: OcrRefineMode | None = None
    ocr_instruction: str | None = None

    def to_create_schema(self) -> OcrTaskSchemaCreate:
        """OCR create schema represented as a data URL."""
        encoded_payload = self.content_base64.strip()
        file_url = (
            encoded_payload
            if encoded_payload.startswith("data:")
            else f"data:{self.mime_type};base64,{encoded_payload}"
        )
        return OcrTaskSchemaCreate(
            file_url=file_url,
            user_id=self.user_id,
            webhook_url=self.webhook_url,
            webhook_custom_headers=self.webhook_custom_headers,
            meta_data=self.meta_data,
            ocr_engine=self.ocr_engine,
            ocr_refine=self.ocr_refine,
            ocr_instruction=self.ocr_instruction,
        )


class OcrTaskSchema(
    FirstPagesMixin,
    InlineSourceGuardMixin,
    FreeFallbackFieldsMixin,
    StoredTaskMixin,
    WorkspaceScopedSchema,
    BaseEntitySchema,
):
    """Complete OCR task schema including result and usage fields."""

    user_id: str
    tenant_id: str
    file_url: str = Field(
        min_length=1,
        description="The URL of the file or base64 encoded data to be OCRed",
    )
    ocr_engine: OcrEngineType | None = None
    ocr_refine: OcrRefineMode | None = None
    ocr_instruction: str | None = None
    max_pages: int | None = None
    result: str | None = None
    usage_amount: float | None = None
    usage_id: str | None = None
    provider_meta: dict | None = None

    @property
    def is_pdf(self) -> bool:
        """Check if the file URL points to a PDF file."""
        return self.file_url.endswith(".pdf")

    async def _source_content(self) -> BytesIO:
        """Fetch and return file content from URL or data URL."""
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
            self._file_content = BytesIO(await download_by_storage_uri(self.file_url))
            return self._file_content

        self._file_content = await download_bytes(self.file_url)
        return self._file_content

    async def file_content_base64(self) -> str:
        """Return file content encoded as base64 string."""
        content = await self.file_content()
        return base64.b64encode(content.getvalue()).decode("utf-8")

    @property
    def webhook_exclude_fields(self) -> set[str]:
        """Fields excluded from webhook payloads."""
        return {"result"} | self.inline_source_exclude()

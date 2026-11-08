"""OCR task model definition."""

from typing import ClassVar

from fastapi_mongo_base.models import TenantUserEntity

from .schemas import OcrTaskSchema


class OcrTask(TenantUserEntity, OcrTaskSchema):
    """OCR task entity for processing document text extraction."""

    # Base64 / data-URL input is moved to Media on create (utils/inline_source.py).
    offload_inline_source: ClassVar[bool] = True

    async def start_processing(self, **_kwargs: object) -> None:
        """Start processing the OCR task asynchronously."""
        from . import services

        await self.mark_processing()
        await services.process_ocr_limited(self)

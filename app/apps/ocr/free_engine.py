"""
Free OCR fallback: in-process PaddleOCR on local CPU.

Pages run one at a time: ``process_pages_with_paddle`` fans every page
out to threads at once, which would let one large PDF take all CPU cores
that the free worker slots are meant to bound. Grace-tier output is not
metered (zero cost).
"""

import asyncio
import logging
from io import BytesIO

from server.config import Settings
from utils.files import mime
from utils.free_fallback.routing import begin_processing

from . import services
from .models import OcrTask
from .ocr_services import prepare_pages
from .paddle_ocr_services import _predict_single_image

logger = logging.getLogger(__name__)

ENGINE = "paddleocr_local"


class PaddleLocalEngine:
    """Sequential PaddleOCR extraction for grace-tier tasks."""

    async def extract(self, file_content: BytesIO, file_type: str) -> list[str]:
        """Return the text of each page, in page order (empty for failures)."""
        pages = prepare_pages(file_content, file_type)
        texts: list[str] = []
        for page in pages:
            text = await asyncio.to_thread(_predict_single_image, page)
            texts.append(text or "")
        return texts


async def run_free_task(uid: str) -> None:
    """Worker handler: OCR a queued grace-tier task."""
    task = await OcrTask.get_by_uid(uid)
    if task is None or not await begin_processing(task):
        return
    try:
        async with asyncio.timeout(Settings.free_fallback_job_timeout_seconds):
            file_content = await task.file_content()
            file_type = mime.check_file_type(file_content)
            texts = await PaddleLocalEngine().extract(file_content, file_type)
        if not any(texts):
            msg = "no text extracted"
            raise ValueError(msg)  # ruff: ignore[raise-within-try] -- one failure path below
    except Exception as exc:
        logger.exception("free_fallback.ocr_failed task=%s", uid)
        task.fallback_state = "failed"
        await services.save_error(task, f"free_fallback_failed: {type(exc).__name__}")
        return

    task.fallback_state = "completed"
    await services.save_result(
        task,
        "\n\n".join(t for t in texts if t),
        usage_amount=0.0,
        provider_meta={
            "provider": "ocr",
            "engine": ENGINE,
            "free": True,
            "usage": {"pages": len(texts)},
        },
    )

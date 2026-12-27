"""OCR task processing services."""

import asyncio
import logging
from collections.abc import Awaitable, Callable
from decimal import Decimal
from io import BytesIO
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

from fastapi_mongo_base.tasks import TaskStatusEnum

from apps.library import hooks as library_hooks
from server.config import Settings
from utils import free_fallback, texttools
from utils.billing import finance
from utils.billing.saas import UsageSchema
from utils.files import mime
from utils.tracing import trace_scope

from . import checkpoint_store
from .archive_services import process_compressed_archive
from .file_processors import (
    is_compressed_file,
    is_ocr_required,
)
from .models import OcrTask
from .no_ocr_services import process_direct_file
from .ocr_services import prepare_pages, process_pages_batch
from .paddle_ocr_services import process_pages_with_paddle
from .refine import refine_ocr_markdown, resolve_ocr_refine
from .schemas import RESUME_COUNTER_KEY, RUNNING_KEY, OcrEngineType

if TYPE_CHECKING:
    from .document_intelligence.tall_pages import TallSplit

logger = logging.getLogger(__name__)

# Arabic script family (Persian/Arabic/Uyghur over Unicode blocks) ranges for
# the zero-network script classifier of the fast-lang routing (MIR-60/MIR-64).
_ARABIC_SCRIPT_RANGES: tuple[tuple[int, int], ...] = (
    (0x0600, 0x06FF),  # Arabic
    (0x0750, 0x077F),  # Arabic Supplement
    (0x08A0, 0x08FF),  # Arabic Extended-A
    (0xFB50, 0xFDFF),  # Arabic Presentation Forms-A
    (0xFE70, 0xFEFF),  # Arabic Presentation Forms-B
)
_SCRIPT_DOMINANCE_THRESHOLD = 0.30


def arabic_script_ratio(text: str) -> float:
    """
    Share of Arabic-script (Persian/Arabic) characters among text letters.

    Zero-network Unicode-range classifier; digits, whitespace and punctuation
    are ignored. Returns 0.0 for empty or letterless text. Used as the free
    Persian/Arabic script signal recorded by the fast-lang routing.
    """
    if not text:
        return 0.0
    letters = [char for char in text if char.isalpha()]
    if not letters:
        return 0.0
    arabic = sum(
        1
        for char in letters
        if any(low <= ord(char) <= high for low, high in _ARABIC_SCRIPT_RANGES)
    )
    return arabic / len(letters)


def _parse_fast_lang_engine(raw: object) -> tuple[OcrEngineType, str] | None:
    """
    Parse ``OCR_FAST_LANG_ENGINE`` ("<engine>:<model>" or bare "<model>").

    Only the plain ``llm`` engine is currently supported as the fast engine
    (MIR-60: single-page plain-text routing; structure stays with DI).
    Accepted raw values: ``llm:<model>``, ``llm``, or a bare ``<vendor>/<model>``
    OpenRouter model id. Any unusable value (wrong engine, unknown name,
    wrong type, missing model with no configured fallback) returns ``None``
    so routing stays disabled -- the safe default.
    """
    if not isinstance(raw, str) or not raw.strip():
        return None
    spec = raw.strip()
    engine_name, separator, model = spec.partition(":")
    engine_name = engine_name.strip().lower()
    if separator:
        if engine_name != OcrEngineType.llm.value:
            return None
        model = model.strip()
    elif spec == OcrEngineType.llm.value:
        model = ""
    elif "/" in spec:
        model = spec
    else:
        return None
    if not model:
        fallback = getattr(Settings, "ocr_vlm_model", None)
        model = fallback.strip() if isinstance(fallback, str) else ""
    if not model:
        return None
    return OcrEngineType.llm, model


def _input_is_single_page(file_content: BytesIO, file_type: str) -> bool:
    """
    Whether the input is a single page: any image, or a one-page PDF.

    Page counting must stay cheap (no rasterization); a counting failure
    returns False so routing never derails a task (safe default keeps the
    standard engine path).
    """
    if file_type != "application/pdf":
        return True
    try:
        from .pipeline.renderer import count_pdf_bytes

        return count_pdf_bytes(file_content) == 1
    except Exception:
        logger.exception("Failed counting PDF pages; skipping fast-lang routing")
        return False


class PipelineAssets(Protocol):
    """Pipeline surface used when uploading figure assets."""

    def get_assets(self) -> list[dict]:
        """Return uploaded/local figure assets from a finished pipeline run."""


async def _short_of_coins(task: OcrTask, pages: int, engine: str) -> str | None:
    """
    Return the error report when the balance does not cover ``pages``.

    Compares the balance with the price that will be metered, not with the
    number of pages: a page costs more than a coin.
    """
    # In Decimal like the balance: as a float 8.4 is above Decimal("8.4").
    estimate = finance.estimate_ocr_cost(pages=pages, engine=engine)
    cost = Decimal(str(round(estimate, 2)))
    quota = await finance.check_quota(
        task.user_id,
        cost,
        raise_exception=False,
        workspace_id=task.workspace_id,
    )
    if quota >= cost:
        return None
    # An expected refusal the user is told about, not a fault: at ERROR every
    # refused file would file its own Sentry issue.
    logging.warning("Insufficient quota for task %s", task.uid)
    return f"insufficient_quota:{quota}:{cost}"


async def _meter_usage(
    task: OcrTask, amount: float, meta_data: dict
) -> UsageSchema | None:
    """
    Record usage cost for a task; never let a billing failure erase a result.

    The OCR work (potentially many pages/minutes of VLM calls) has
    already happened by the time this runs -- a transient billing
    service outage must be logged, not allowed to propagate and mark an
    otherwise-successful task as failed.
    """
    try:
        return await finance.meter_cost(
            task.user_id,
            amount,
            meta_data={**meta_data, "task_uid": task.uid},
            workspace_id=task.workspace_id,
        )
    except Exception:
        logger.exception("Failed to meter OCR usage for task %s", task.uid)
        return None


def _resolve_ocr_engine(task: OcrTask) -> OcrEngineType:
    """Resolve the OCR engine type from task configuration."""
    engine = (task.ocr_engine or Settings.ocr_engine or "pipeline").lower().strip()
    aliases = {
        "paddle": "paddleocr_vl_1_5",
        "paddleocr": "paddleocr_vl_1_5",
        "paddleocr_v1.5": "paddleocr_vl_1_5",
        "paddleocr_vl_1_5": "paddleocr_vl_1_5",
        "paddleocr-vl-1.5": "paddleocr_vl_1_5",
        "modern": "pipeline",
        "layout": "pipeline",
        "di": "document_intelligence",
        "document-intelligence": "document_intelligence",
        "ast": "document_intelligence",
    }
    return OcrEngineType(aliases.get(engine, engine))


_EXTENSION_BY_MIME = {
    "application/pdf": ".pdf",
    "image/jpeg": ".jpg",
    "image/png": ".png",
    "image/tiff": ".tiff",
    "image/webp": ".webp",
}

_PROGRESS_REPORT_EVERY_PAGES = 10

# Asset uploads are pure I/O (HTTP PUT to media storage) -- bounded concurrency
# here matches the style of process_pages_batch's semaphore below, just applied
# to uploads instead of VLM calls.
_ASSET_UPLOAD_MAX_CONCURRENT = 10


def _make_progress_reporter(
    task: OcrTask, source_pages: int | None = None
) -> Callable[[int, int], Awaitable[None]]:
    """
    Build a per-page progress callback for a long-running OCR task.

    Reports every ``_PROGRESS_REPORT_EVERY_PAGES`` pages (and on the last
    page) via ``task.update_and_emit``, which persists progress and fires
    the task's webhook without touching ``task_status`` -- the caller (e.g.
    mirza-bot) can then edit its "processing..." message to show progress.
    A failure to report must never abort the document.

    With ``source_pages`` (a PDF whose tall pages were cut), progress is told
    in the pages the user sent, not in the pieces read.
    """
    last_reported = -1

    async def _report(completed: int, total: int) -> None:
        nonlocal last_reported
        if source_pages and total:
            completed, total = completed * source_pages // total, source_pages
            if completed == last_reported:
                return
        last_reported = completed
        if completed % _PROGRESS_REPORT_EVERY_PAGES != 0 and completed != total:
            return
        progress = int(completed / total * 100) if total else 0
        try:
            await task.update_and_emit(
                task_progress=progress,
                task_report=f"{completed}/{total} pages processed",
            )
        except Exception:
            logger.exception("Failed to report OCR progress for task %s", task.uid)

    return _report


def _script_routing_meta(text: str) -> dict:
    """Build provider_meta diagnostics for the fast-lang routing (MIR-60)."""
    ratio = arabic_script_ratio(text)
    return {
        "script_routing": {
            "arabic_script_ratio": round(ratio, 4),
            "dominant": ratio >= _SCRIPT_DOMINANCE_THRESHOLD,
        }
    }


async def _maybe_process_with_fast_lang(
    task: OcrTask, file_content: BytesIO, file_type: str
) -> OcrTask | None:
    """
    Persian-first fast routing for single-page, engine-unspecified traffic.

    Returns the completed task, or ``None`` whenever routing does not apply:
    ``OCR_FAST_LANG_ENGINE`` unset/unusable, multi-page input (keeps the
    standard default engine), or fast-engine processing failure (falls back
    to the standard engine path; the safe default per MIR-64).
    """
    spec = _parse_fast_lang_engine(Settings.ocr_fast_lang_engine)
    if spec is None:
        return None
    if not _input_is_single_page(file_content, file_type):
        return None
    return await _process_fast_single_page(task, file_content, file_type, spec)


async def _process_fast_single_page(
    task: OcrTask,
    file_content: BytesIO,
    file_type: str,
    spec: tuple[OcrEngineType, str],
) -> OcrTask | None:
    """
    Run one page on the fast engine and accept the result.

    CTO-approved MIR-64 design. The fast engine's OCR output is itself the
    cheapest and most accurate script signal: the Persian/Arabic share of the
    produced text is computed
    with a zero-network Unicode-range classifier and recorded in
    provider_meta. No extra VLM probe call. Any processing failure returns
    ``None`` so the caller falls back to the standard engine.
    """
    engine, model = spec
    try:
        pages = prepare_pages(file_content, file_type)
        if not pages:
            return None

        if short := await _short_of_coins(task, len(pages), engine.value):
            return await _route_unfunded(task, short)

        text_pages = await process_pages_batch(pages, max_concurrent=10, model=model)
        result = "\n\n".join([t for t in text_pages if t])
    except Exception:
        logger.exception("Fast-lang OCR failed for task %s; falling back", task.uid)
        return None

    ratio = arabic_script_ratio(result)
    logger.info(
        "ocr.fast_lang_routing task=%s engine=%s model=%s arabic_ratio=%.3f "
        "dominant=%s",
        task.uid,
        engine.value,
        model,
        ratio,
        ratio >= _SCRIPT_DOMINANCE_THRESHOLD,
    )
    amount = finance.estimate_ocr_cost(pages=len(pages), engine=engine.value)
    usage = await _meter_usage(
        task,
        amount,
        meta_data={
            "service": "ocr",
            "engine": engine.value,
            "model": model,
            "pages": len(pages),
        },
    )
    return await save_result(
        task,
        result,
        usage_amount=float(usage.amount) if usage else None,
        usage_id=usage.uid if usage else None,
        provider_meta={
            "provider": "ocr",
            "engine": engine.value,
            "usage": {"pages": len(pages)},
            **_script_routing_meta(result),
        },
    )


async def _run_legacy_engine_ocr(
    task: OcrTask,
    file_content: BytesIO,
    file_type: str,
    engine: OcrEngineType,
) -> OcrTask:
    """Legacy engine processing (LLM/Paddle) preserving pre-MIR-60 behavior."""
    pages = prepare_pages(file_content, file_type)
    if not pages:
        return await save_error(
            task, f"Failed to prepare pages for file type: {file_type}"
        )

    if short := await _short_of_coins(task, len(pages), engine.value):
        return await _route_unfunded(task, short)

    if engine in (OcrEngineType.paddle, OcrEngineType.paddleocr_vl_1_5):
        text_pages: list[str] | list[str | None] = await process_pages_with_paddle(
            pages
        )
    else:
        text_pages = await process_pages_batch(pages, max_concurrent=10)

    amount = finance.estimate_ocr_cost(pages=len(pages), engine=engine.value)
    usage = await _meter_usage(
        task,
        amount,
        meta_data={
            "service": "ocr",
            "engine": engine.value,
            "pages": len(pages),
        },
    )

    result = "\n\n".join([t for t in text_pages if t])
    return await save_result(
        task,
        result,
        usage_amount=float(usage.amount) if usage else None,
        usage_id=usage.uid if usage else None,
        provider_meta={
            "provider": "ocr",
            "engine": engine.value,
            "usage": {"pages": len(pages)},
        },
    )


async def process_ocr(task: OcrTask) -> OcrTask:
    """
    Process an OCR task and extract text from the uploaded file.

    Engine selection (request field wins, else ``Settings.ocr_engine``
    / ``OCR_ENGINE``):

    - ``pipeline`` — layout detection + VLM element extraction
    - ``document_intelligence`` — AST pipeline with DOCX/OMML output
    - legacy: ``llm``, ``paddle`` / ``paddleocr_vl_1_5``

    Persian-first fast routing (``OCR_FAST_LANG_ENGINE``, MIR-60/MIR-64):
    when enabled and the request left ``ocr_engine`` unspecified, single-page
    inputs (one image or one-page PDF) run the configured fast engine first;
    the Persian/Arabic share of its output text is recorded in
    ``provider_meta["script_routing"]`` and the result is accepted. Only a
    processing failure falls back to the standard engine path. Multi-page
    inputs keep the standard engine.
    """
    try:
        file_content = await task.file_content()
        file_type = mime.check_file_type(file_content)

        if is_compressed_file(file_type):
            return await process_compressed_archive(task, file_content, file_type)

        if not is_ocr_required(file_type):
            result = process_direct_file(file_content, file_type)
            return await save_result(task, result)

        engine = _resolve_ocr_engine(task)

        fast_task: OcrTask | None = None
        if task.ocr_engine is None:
            fast_task = await _maybe_process_with_fast_lang(
                task, file_content, file_type
            )
        if fast_task is not None:
            return fast_task

        dispatch = {
            OcrEngineType.pipeline: _process_with_pipeline,
            OcrEngineType.document_intelligence: _process_with_document_intelligence,
        }
        handler = dispatch.get(engine)
        if handler is not None:
            return await handler(task, file_content, file_type, engine)

        # Legacy engines (LLM, Paddle)
        return await _run_legacy_engine_ocr(task, file_content, file_type, engine)

    except Exception as exc:
        logging.exception("Error processing task %s", task.uid)
        return await save_error(task, f"OCR processing failed: {exc}")


_background_tasks: set[asyncio.Task] = set()
# Restarts an OCR task may survive by resuming; one more and it is ended.
MAX_OCR_RESUMES = 2


_slots: asyncio.Semaphore | None = None


def _ocr_slots() -> asyncio.Semaphore:
    """The service-wide cap on OCR files processed at once (first call builds it)."""
    global _slots  # noqa: PLW0603
    if _slots is None:
        _slots = asyncio.Semaphore(max(1, Settings.ocr_max_concurrent_tasks))
    return _slots


async def process_ocr_limited(task: OcrTask) -> OcrTask:
    """
    Process ``task`` once one of the service's OCR slots is free.

    Tasks beyond the cap wait in arrival order and are not yet "running": a
    restart never counts against a task that only waited (see
    ``resume_stuck_ocr_tasks``).
    """
    from utils import task_limits

    slots = _ocr_slots()
    limit, _source = await task_limits.resolve_limit(task)
    scope = task_limits.admission_scope(
        workspace_id=getattr(task, "workspace_id", None), user_id=str(task.user_id)
    )
    if slots.locked() or task_limits.is_full(scope, limit):
        meta = dict(task.meta_data or {})
        meta[RUNNING_KEY] = False  # waiting: a restart does not count against it
        task.meta_data = meta
        await task.save()
    async with task_limits.task_slot(task), slots:
        meta = dict(task.meta_data or {})
        if meta.get(RUNNING_KEY) is not True:
            meta[RUNNING_KEY] = True
            task.meta_data = meta
            await task.save()
        return await process_ocr(task)


async def _process_under_task_trace(task: OcrTask) -> None:
    """Resume a task under the trace it was created with (no request is active)."""
    with trace_scope((task.meta_data or {}).get("trace_id")):
        await process_ocr_limited(task)


async def resume_stuck_ocr_tasks() -> None:
    """
    Resume OCR tasks left mid-flight by a previous crash.

    Called once at process startup (see server/server.py's init_functions,
    run after Mongo/Redis are ready). OCR runs as an in-process background
    task, not a separate worker -- a task still marked "processing" when a
    fresh process starts up was never marked completed/error by whatever
    process handled it before, which only happens if that process died
    mid-job. Reprocessing it picks up from whatever pages were checkpointed
    to Redis instead of starting the document over.

    Assumes a single ai-toolkit instance. Running multiple replicas would
    need per-instance task ownership to avoid two processes resuming (and
    double-billing) the same task concurrently.
    """
    # Grace-tier tasks are recovered by the free fallback queue instead.
    stuck_tasks = await OcrTask.find({
        "task_status": TaskStatusEnum.processing.value,
        "is_free_fallback": {"$ne": True},
    }).to_list()
    for task in stuck_tasks:
        meta = dict(task.meta_data or {})
        # A task that only waited for a slot was never running: a restart is
        # not its fault and does not count. Running ones are counted as before.
        was_running = meta.get(RUNNING_KEY) is not False  # unknown (older task): assume running
        resumes = int(meta.get(RESUME_COUNTER_KEY) or 0)
        if was_running and resumes >= MAX_OCR_RESUMES:
            # A task that was mid-flight at every crash may be the crash:
            # resuming it again would restart-loop the whole service
            # (2026-10-29: a 117-page PDF, three restarts in a minute).
            logger.error(
                "OCR task %s was running at %d restarts; not resuming it",
                task.uid,
                resumes,
            )
            await save_error(task, "interrupted_repeatedly")
            continue
        meta[RESUME_COUNTER_KEY] = resumes + (1 if was_running else 0)
        meta.pop(RUNNING_KEY, None)  # runs again only after it gets a slot
        task.meta_data = meta
        await task.save()
        logger.warning(
            "Resuming OCR task %s stuck in 'processing' after restart", task.uid
        )
        bg_task = asyncio.create_task(_process_under_task_trace(task))
        _background_tasks.add(bg_task)
        bg_task.add_done_callback(_background_tasks.discard)


async def _emit_markdown_artifact(task: OcrTask, markdown: str) -> str | None:
    """Create an OCR markdown Artifact without failing the completed task."""
    from apps.artifacts.enums import ArtifactFormat
    from apps.artifacts.services import create_artifact_from_text

    raw_task_meta = getattr(task, "meta_data", None)
    task_meta = raw_task_meta if isinstance(raw_task_meta, dict) else {}
    try:
        artifact = await create_artifact_from_text(
            text=markdown,
            user_id=task.user_id,
            tenant_id=task.tenant_id,
            artifact_format=ArtifactFormat.markdown,
            workspace_id=task.workspace_id,
            title=task_meta.get("title"),
            original_name=task_meta.get("original_name"),
            source="ocr",
            meta_data={**task_meta, "task_uid": task.uid},
        )
    except Exception:
        logger.exception("Failed to emit markdown Artifact for OCR task %s", task.uid)
        return None
    return str(artifact.uid)


def _set_output_provider_meta(
    provider_meta: dict,
    *,
    artifact_id: str | None,
    docx_url: str | None,
) -> None:
    """Emit the Artifact ID and temporary mirza DOCX compatibility URL."""
    if artifact_id:
        provider_meta["artifact_id"] = artifact_id
    # Temporary dual-write until Phase 4 clients fully use convert(artifact_id).
    # URL comes from Converter (not OCR-owned DOCX render/upload).
    if docx_url:
        provider_meta["docx_url"] = docx_url
    logger.info(
        "convert.manual_verify ocr_output artifact_id=%s has_docx_url=%s",
        artifact_id,
        bool(docx_url),
    )


async def _docx_url_via_converter(
    *,
    artifact_id: str | None,
    user_id: str,
    tenant_id: str,
    workspace_id: str | None,
) -> str | None:
    """
    Derive a temporary DOCX URL via Converter from a markdown Artifact.

    OCR no longer owns DOCX render/upload; Converter owns the edge.
    """
    if not artifact_id:
        return None
    try:
        from apps.artifacts.enums import ArtifactFormat
        from apps.converter.services import convert_artifact
        from utils.integrations.media import media_https_url, parse_media_uid

        derived = await convert_artifact(
            artifact_id=artifact_id,
            target_format=ArtifactFormat.docx,
            user_id=user_id,
            tenant_id=tenant_id,
            workspace_id=workspace_id,
        )
        # Dual-write URL for bot keyboards must be Media-facing, not S3.
        return media_https_url(parse_media_uid(derived.storage_uri))
    except Exception:
        logger.exception(
            "Converter DOCX dual-write failed for artifact %s", artifact_id
        )
        return None


def public_media_links(text: str) -> str:
    """
    Point links on the internal Media host at the public one.

    Figures are uploaded under the internal base so the DOCX converter can
    fetch them inside the network; the text the user gets must use the
    public base (2026-11-26: page-mode results linked http://media:8000/...).
    """
    internal = (Settings.media_base_url or "").rstrip("/")
    public = (Settings.media_public_base_url or "").rstrip("/")
    if not text or not internal or not public or internal == public:
        return text
    return text.replace(internal + "/", public + "/")


async def _upload_pipeline_assets(
    pipeline: PipelineAssets,
    result: str,
    *,
    user_id: str,
    workspace_id: str | None,
) -> str:
    """
    Upload figure assets and rewrite markdown placeholders (no DOCX).

    Uploads block until Media has stored each figure (the Markdown and the DOCX
    converter fetch them right away), so run them with bounded concurrency.
    """
    from utils.integrations.media import upload_file

    upload_semaphore = asyncio.Semaphore(_ASSET_UPLOAD_MAX_CONCURRENT)

    async def _upload_one(asset: dict) -> tuple[str, str] | None:
        async with upload_semaphore:
            try:
                buf = BytesIO(asset["image_bytes"])
                buf.seek(0)
                url = await upload_file(buf, user_id=user_id, workspace_id=workspace_id)
            except Exception:
                logger.exception("Failed to upload asset %s", asset["id"])
                return None
        return (asset["id"], url) if url else None

    try:
        assets = pipeline.get_assets()
        uploaded = await asyncio.gather(*(_upload_one(asset) for asset in assets))
        uploaded_assets = dict(entry for entry in uploaded if entry is not None)

        if uploaded_assets:
            for asset_id, url in uploaded_assets.items():
                result = result.replace(f"({asset_id})", f"({url})")
    except Exception:
        logger.exception("Pipeline asset upload failed")
    return result


async def _process_with_pipeline(
    task: OcrTask,
    file_content: BytesIO,
    file_type: str,
    engine: OcrEngineType,
) -> OcrTask:
    """Process OCR using the modern document pipeline."""
    from .pipeline.engine import DocumentPipeline
    from .pipeline.layout_detector import LayoutBox
    from .pipeline.renderer import count_pdf_bytes

    async def ocr_fn(crop_bytes: BytesIO, element: LayoutBox) -> str:
        from .ocr_services import ocr_to_text

        return await ocr_to_text(crop_bytes, block_type=element.type.value)

    page_count = count_pdf_bytes(file_content) if file_type == "application/pdf" else 1
    if page_count < 1:
        return await save_error(task, "Document has no pages")
    if short := await _short_of_coins(task, page_count, engine.value):
        return await _route_unfunded(task, short)

    pipeline = DocumentPipeline(
        dpi=getattr(Settings, "ocr_pipeline_dpi", 300),
        enable_preprocessing=Settings.ocr_pipeline_enable_preprocessing,
        enable_layout=Settings.ocr_pipeline_enable_layout,
        enable_normalization=True,
        pipeline_ocr_fn=ocr_fn,
    )

    on_page_done = _make_progress_reporter(task)
    pages_id = await checkpoint_store.pages_id(task, f"pipeline:{page_count}")
    if file_type == "application/pdf":
        result = await pipeline.process_pdf(
            file_content, on_page_done=on_page_done, task_uid=pages_id
        )
    else:
        result = await pipeline.process_image_bytes(
            file_content, on_page_done=on_page_done, task_uid=pages_id
        )

    result = await _upload_pipeline_assets(
        pipeline,
        result,
        user_id=task.user_id,
        workspace_id=task.workspace_id,
    )
    artifact_id = await _emit_markdown_artifact(task, result)
    docx_url = await _docx_url_via_converter(
        artifact_id=artifact_id,
        user_id=task.user_id,
        tenant_id=task.tenant_id,
        workspace_id=task.workspace_id,
    )

    amount = finance.estimate_ocr_cost(pages=page_count, engine=engine.value)
    usage = await _meter_usage(
        task,
        amount,
        meta_data={
            "service": "ocr",
            "engine": engine.value,
            "pages": page_count,
        },
    )

    provider_meta = {
        "provider": "ocr",
        "engine": engine.value,
        "pipeline": "document_pipeline_v1",
        "model": Settings.ocr_vlm_model,
        "usage": {"pages": page_count},
    }
    _set_output_provider_meta(provider_meta, artifact_id=artifact_id, docx_url=docx_url)

    return await save_result(
        task,
        result,
        usage_amount=float(usage.amount) if usage else None,
        usage_id=usage.uid if usage else None,
        provider_meta=provider_meta,
    )


async def _refine_document_intelligence_markdown(
    task: OcrTask, raw: str
) -> tuple[str, dict, bool]:
    enabled = resolve_ocr_refine(task)
    if not enabled:
        return raw, {"enabled": False}, False
    try:
        refined, meta = await refine_ocr_markdown(
            raw,
            instruction=getattr(task, "ocr_instruction", None),
            user_id=task.user_id,
            workspace_id=task.workspace_id,
            task_uid=task.uid,
        )
    except Exception as exc:
        logger.exception("task.ocr_refine.failed task_uid=%s", task.uid)
        return raw, {"enabled": True, "error": type(exc).__name__}, True
    return refined, meta, True


# Task report of a file whose pages were all read and had no text; callers
# (the bot) show it as an answer, not as our failure.
OCR_NO_TEXT = "no_text"
_FA_DIGITS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")
_FAILED_PAGES_FA = "> ⚠️ این صفحه‌ها خوانده نشدند و هزینه‌ای برایشان کم نشد: {pages}\n\n"  # ruff: ignore[ambiguous-unicode-character-string]
_FAILED_PAGES_EN = "> ⚠️ These pages could not be read and were not charged: {pages}\n\n"


def _failed_pages(result: object) -> list[int]:
    """Return the numbers of the pages the pipeline could not read."""
    pages = getattr(getattr(result, "stats", None), "pages", None) or []
    return [p.page_number for p in pages if p.failed]


_DEGRADED_PAGES_FA = "> ⚠️ این صفحه‌ها با موتور محلی و کیفیت پایین‌تر (متن ساده، بدون جدول) خوانده شدند و هزینه‌ای برایشان کم نشد: {pages}\n\n"  # ruff: ignore[ambiguous-unicode-character-string]
_DEGRADED_PAGES_EN = "> ⚠️ These pages were read by the local engine at lower quality (plain text, no tables) and were not charged: {pages}\n\n"


def _degraded_pages(result: object, tall: "TallSplit | None" = None) -> list[int]:
    """Return the pages local OCR read after the cloud models failed (as sent)."""
    pages = getattr(getattr(result, "stats", None), "pages", None) or []
    numbers = [p.page_number for p in pages if getattr(p, "degraded", False)]
    if tall is None:
        return numbers
    return sorted({tall.source_of(number) for number in numbers})


def _degraded_pages_notice(pages: list[int], task: OcrTask) -> str:
    """Build the visible line naming lower-quality pages ("" when none)."""
    if not pages:
        return ""
    listed = ", ".join(str(p) for p in pages)
    locale = str((task.meta_data or {}).get("locale") or "fa").lower()
    if locale.startswith("fa"):
        return _DEGRADED_PAGES_FA.format(pages=listed.translate(_FA_DIGITS))
    return _DEGRADED_PAGES_EN.format(pages=listed)


def _failed_pages_notice(pages: list[int], task: OcrTask, total: int) -> str:
    """Build the visible first line naming unread pages ("" when none)."""
    if not pages:
        return ""
    logger.warning(
        "ocr.pages_failed task_uid=%s failed=%s of %d pages; charged for %d",
        task.uid,
        pages,
        total,
        total - len(pages),
    )
    listed = ", ".join(str(p) for p in pages)
    locale = str((task.meta_data or {}).get("locale") or "fa").lower()
    if locale.startswith("fa"):
        return _FAILED_PAGES_FA.format(pages=listed.translate(_FA_DIGITS))
    return _FAILED_PAGES_EN.format(pages=listed)


async def _save_mostly_failed(task: OcrTask, failed: int, total: int) -> OcrTask:
    """
    End a task most of whose pages failed: an error, and nothing charged.

    2026-10-29: 104 of 117 pages came back empty and the task was marked
    completed and charged for all 117. The user can retry an error.
    """
    logger.error(
        "ocr.pages_failed task_uid=%s failed=%d of %d pages; not charged",
        task.uid,
        failed,
        total,
    )
    return await save_error(task, f"OCR failed for {failed} of {total} pages")


async def _end_without_result(
    task: OcrTask,
    result: object,
    failed: list[int],
    degraded: list[int],
    total: int,
) -> OcrTask | None:
    """
    End a task with nothing to deliver, uncharged; None when there is a result.

    Most pages failed: an error. Every page was read and none had text (a
    photo or sticker, AI-TOOLKIT-3E): the fixed OCR_NO_TEXT report, so the
    caller can say so instead of getting an empty answer it is charged for.
    """
    markdown = str(getattr(result, "markdown", "") or "")
    no_text = not failed and not degraded and not markdown.strip()
    if len(failed) * 2 <= total and not no_text:
        return None
    import shutil

    shutil.rmtree(result.output_dir, ignore_errors=True)
    if no_text:
        logger.info("ocr.no_text task_uid=%s pages=%d; not charged", task.uid, total)
        return await save_error(task, OCR_NO_TEXT)
    return await _save_mostly_failed(task, len(failed), total)


def _failed_source_pages(result: object, tall: "TallSplit | None") -> list[int]:
    """Return the unread pages, numbered as the user sent them (not in pieces)."""
    failed = _failed_pages(result)
    if tall is None:
        return failed
    return sorted({tall.source_of(number) for number in failed})


def _pick_pipeline[P](
    pipeline_cls: Callable[..., P], *, tall: "TallSplit | None", native: bool
) -> P:
    """Return the pipeline for this file: comic strips, Word-made PDFs, or the rest."""
    if tall is not None:
        # Strips cut into normal pages: each piece read as panels and bubbles.
        return pipeline_cls(mode="comic")
    if native:
        # Formulas are the only part read by a model: the model OCR uses today.
        return pipeline_cls(
            mode="native", page_models=[Settings.ocr_vlm_model, *Settings.ocr_element_fallback_models]
        )
    return pipeline_cls()


def _split_tall_pages(file_content: BytesIO, file_type: str) -> "TallSplit | None":
    """
    Cut the PDF's very tall pages (comic strips) into normal pages, or None.

    None for every other file, and when cutting fails: the file is then
    read as it is, as before.
    """
    if file_type != "application/pdf":
        return None
    from .document_intelligence.tall_pages import split_tall_pages

    try:
        split = split_tall_pages(file_content.getvalue())
    except Exception:
        logger.exception("ocr.tall_pages split failed; reading the pages as they are")
        return None
    if split is not None:
        logger.info(
            "ocr.tall_pages cut %d source pages into %d pages",
            max(split.source_pages),
            len(split.source_pages),
        )
    return split


def _use_native(file_content: BytesIO, file_type: str) -> bool:
    """
    Tell whether to rebuild this file from its own contents (native mode).

    Only a PDF whose every page holds real text: a scan or a photo, or a PDF
    with any scanned page, goes the usual element way, unchanged.
    """
    if not Settings.ocr_native or file_type != "application/pdf":
        return False
    from .document_intelligence.native.page import is_word_made_pdf

    position = file_content.tell()
    try:
        return is_word_made_pdf(file_content.getvalue())
    finally:
        file_content.seek(position)


async def _upload_native_docx(task: OcrTask, docx_bytes: bytes | None) -> str | None:
    """
    Upload native mode's own Word file and return its link.

    That file keeps what the Markdown cannot carry: the source fonts and
    sizes, the real header and footer with page numbers, right-to-left
    tables. None on failure, so the usual converted file is used instead.
    """
    if not docx_bytes:
        return None
    try:
        from utils.integrations.media import upload_file

        return await upload_file(
            BytesIO(docx_bytes),
            user_id=task.user_id,
            workspace_id=task.workspace_id,
            filename="document.docx",
            content_type=(
                "application/vnd.openxmlformats-officedocument."
                "wordprocessingml.document"
            ),
        )
    except Exception:
        logger.exception("Native DOCX upload failed for task %s", task.uid)
        return None


async def _process_with_document_intelligence(
    task: OcrTask,
    file_content: BytesIO,
    file_type: str,
    engine: OcrEngineType,
) -> OcrTask:
    """
    Process OCR using the AST-based Document Intelligence pipeline.

    Real per-element extraction (layout -> VLM -> reading order -> AST),
    rendered into clean Markdown plus a DOCX with real tables, OMML
    equations, and Word header/footer sections.
    """
    import shutil

    from .document_intelligence import DocumentIntelligencePipeline, summarize_stats
    from .document_intelligence.assets import Asset
    from .document_intelligence.renderers.markdown import rewrite_asset_links
    from .pipeline.renderer import count_pdf_bytes

    page_count = count_pdf_bytes(file_content) if file_type == "application/pdf" else 1
    if page_count < 1:
        return await save_error(task, "Document has no pages")
    if short := await _short_of_coins(task, page_count, engine.value):
        return await _route_unfunded(task, short)

    filename = f"document{_EXTENSION_BY_MIME.get(file_type, '')}"
    tall = _split_tall_pages(file_content, file_type)
    native = tall is None and _use_native(file_content, file_type)
    di_pipeline = _pick_pipeline(DocumentIntelligencePipeline, tall=tall, native=native)
    cut_pages = len(tall.source_pages) if tall else page_count
    pages_id = await checkpoint_store.pages_id(
        task, f"di:{'native' if native else 'vlm'}:{cut_pages}"
    )
    try:
        result = await di_pipeline.process(
            BytesIO(tall.pdf_bytes) if tall else file_content,
            filename,
            on_page_done=_make_progress_reporter(
                task, source_pages=page_count if tall else None
            ),
            task_uid=pages_id,
        )
    except Exception as exc:
        di_pipeline.cleanup()
        shutil.rmtree(di_pipeline.output_dir, ignore_errors=True)
        logger.exception("Document Intelligence pipeline failed for task %s", task.uid)
        return await save_error(task, f"Document Intelligence pipeline failed: {exc}")
    di_pipeline.cleanup()

    failed_pages = _failed_source_pages(result, tall)
    degraded_pages = _degraded_pages(result, tall)
    delivered_pages = page_count - len(failed_pages) - len(degraded_pages)
    ended = await _end_without_result(
        task, result, failed_pages, degraded_pages, page_count
    )
    if ended is not None:
        return ended
    raw = (
        _failed_pages_notice(failed_pages, task, page_count)
        + _degraded_pages_notice(degraded_pages, task)
        + result.markdown
    )
    refined, refine_meta, refine_enabled = await _refine_document_intelligence_markdown(
        task, raw
    )

    raw_with_urls = raw
    refined_with_urls = refined
    try:
        from utils.integrations.media import upload_file

        upload_semaphore = asyncio.Semaphore(_ASSET_UPLOAD_MAX_CONCURRENT)

        async def _upload_one_asset(asset: Asset) -> tuple[str, str] | None:
            async with upload_semaphore:
                try:
                    content = await asyncio.to_thread(Path(asset.path).read_bytes)
                    url = await upload_file(
                        BytesIO(content),
                        user_id=task.user_id,
                        workspace_id=task.workspace_id,
                    )
                except Exception:
                    logger.exception("Failed to upload asset %s", asset.rel_path)
                    return None
                if not url:
                    return None
                return asset.rel_path, url

        uploaded = await asyncio.gather(
            *(_upload_one_asset(asset) for asset in result.assets)
        )
        url_map = dict(entry for entry in uploaded if entry is not None)
        if url_map:
            raw_with_urls = rewrite_asset_links(raw, url_map)
            refined_with_urls = (
                rewrite_asset_links(refined, url_map)
                if refine_enabled
                else raw_with_urls
            )
    except Exception:
        logger.exception("Asset upload failed for task %s", task.uid)
    finally:
        shutil.rmtree(result.output_dir, ignore_errors=True)

    raw_artifact_id = await _emit_markdown_artifact(task, raw_with_urls)
    artifact_id = (
        await _emit_markdown_artifact(task, refined_with_urls)
        if refined_with_urls != raw_with_urls
        else raw_artifact_id
    )
    docx_url = (
        await _upload_native_docx(task, result.docx_bytes) if native else None
    ) or await _docx_url_via_converter(
        artifact_id=raw_artifact_id,
        user_id=task.user_id,
        tenant_id=task.tenant_id,
        workspace_id=task.workspace_id,
    )

    # Only pages the user actually received are charged.
    amount = finance.estimate_ocr_cost(pages=delivered_pages, engine=engine.value)
    usage = await _meter_usage(
        task,
        amount,
        meta_data={
            "service": "ocr",
            "engine": engine.value,
            "pages": delivered_pages,
            "pages_total": page_count,
            "failed_pages": failed_pages,
            "degraded_pages": degraded_pages,
        },
    )

    provider_meta = {
        "provider": "ocr",
        "engine": engine.value,
        "pipeline": "document_intelligence_v1",
        "mode": di_pipeline.mode,
        "model": di_pipeline.model_label,
        "usage": {"pages": delivered_pages},
        "failed_pages": failed_pages,
        "degraded_pages": degraded_pages,
        "stats": summarize_stats(
            result.stats,
            include_elements=Settings.ocr_di_output_debug,
        ),
    }
    refine_meta["raw_artifact_id"] = raw_artifact_id
    provider_meta["refine"] = refine_meta
    _set_output_provider_meta(provider_meta, artifact_id=artifact_id, docx_url=docx_url)
    logger.info(
        "task.ocr_refine.manual_verify task_uid=%s enabled=%s skipped=%s "
        "chunk_count=%s usage_amount=%s raw_artifact_id=%s artifact_id=%s",
        task.uid,
        refine_meta.get("enabled"),
        refine_meta.get("skipped") or refine_meta.get("error"),
        refine_meta.get("chunk_count"),
        refine_meta.get("usage_amount"),
        raw_artifact_id,
        artifact_id,
    )

    return await save_result(
        task,
        public_media_links(refined_with_urls),
        usage_amount=float(usage.amount) if usage else None,
        usage_id=usage.uid if usage else None,
        provider_meta=provider_meta,
    )


async def _route_unfunded(task: OcrTask, report: str) -> OcrTask:
    """Queue an unfunded task on the free tier, else keep the quota error."""
    routed = await free_fallback.route_task(task, free_fallback.Capability.ocr)
    if routed is free_fallback.RouteResult.queued:
        return task
    return await save_error(task, report)


async def save_error(task: OcrTask, message: str) -> OcrTask:
    """Save error result for a task."""
    task.task_status = TaskStatusEnum.error
    await task.save_report(message)
    # Pages saved under the content stay (a day): a resend continues from them.
    await checkpoint_store.clear(task.uid)
    await library_hooks.settle_task("ocr", task, ok=False, reason=message)
    return task


async def save_result(
    task: OcrTask,
    result: str,
    usage_amount: float | None = None,
    usage_id: str | None = None,
    provider_meta: dict | None = None,
) -> OcrTask:
    """Save successful result for a task."""
    task.result = texttools.normalize_text(result)
    task.task_status = TaskStatusEnum.completed
    task.usage_amount = usage_amount
    task.usage_id = usage_id
    task.provider_meta = provider_meta
    await task.save_report("Task processed successfully")
    await checkpoint_store.clear_finished(task)
    await library_hooks.settle_task("ocr", task, ok=True)
    return task

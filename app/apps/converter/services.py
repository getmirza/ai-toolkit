"""Artifact→Artifact conversion orchestration."""

from __future__ import annotations

import asyncio
import contextvars
import functools
import logging
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import httpx
from fastapi_mongo_base.errors import BadRequestError

from apps.artifacts.enums import EXTENSION_BY_FORMAT, MIME_BY_FORMAT, ArtifactFormat
from apps.artifacts.models import Artifact
from apps.artifacts.services import (
    create_artifact_from_bytes,
    get_artifact_for_user,
    read_artifact_bytes,
)
from utils.integrations.media import (
    MediaDownloadError,
    MediaUploadError,
    is_transient_media_failure,
)

from . import registry
from .errors import (
    ArtifactContentUnavailableError,
    ArtifactContentUnreadableError,
    ArtifactStorageRejectedError,
    ArtifactStorageUnavailableError,
    ConversionFailedError,
)

logger = logging.getLogger(__name__)

# Strategies are synchronous: CPU work plus blocking Markdown image fetches of
# up to 15 s each. They get their own small pool, so a few slow conversions
# cannot use up the loop's default executor, which also resolves DNS for httpx.
CONVERT_MAX_WORKERS = 4
_convert_executor = ThreadPoolExecutor(
    max_workers=CONVERT_MAX_WORKERS, thread_name_prefix="convert"
)


def _output_filename(source: Artifact, target_format: ArtifactFormat) -> str:
    stem = (source.title or source.original_name or "document").strip() or "document"
    # strip a known extension from the stem
    lower = stem.lower()
    for ext in EXTENSION_BY_FORMAT.values():
        if lower.endswith(ext):
            stem = stem[: -len(ext)]
            break
    return f"{stem}{EXTENSION_BY_FORMAT[target_format]}"


async def _run_strategy(
    strategy: Callable[..., bytes], source_bytes: bytes, *, title: str
) -> bytes:
    """Run a conversion strategy on the conversion pool, off the event loop."""
    call = functools.partial(
        contextvars.copy_context().run, strategy, source_bytes, title=title
    )
    return await asyncio.get_running_loop().run_in_executor(_convert_executor, call)


async def _read_source_bytes(source: Artifact) -> bytes:
    """Read the source Artifact; a Media failure becomes a typed 503 or 502."""
    try:
        return await read_artifact_bytes(source)
    except MediaDownloadError as exc:
        # Recorded once: here for the log context, and by whoever handles the
        # typed error (Sentry for the HTTP 5xx, ``logger.exception`` in tasks).
        logger.warning(
            "convert.source_unavailable source_id=%s storage_uri=%s error=%s",
            source.uid,
            source.storage_uri,
            exc,
        )
        error_class = (
            ArtifactContentUnavailableError
            if exc.retryable
            else ArtifactContentUnreadableError
        )
        raise error_class(
            artifact_id=str(source.uid),
            reason=exc.code,
            media_status=exc.status,
        ) from exc


async def convert_artifact(
    *,
    artifact_id: str,
    target_format: ArtifactFormat,
    user_id: str,
    tenant_id: str,
    workspace_id: str | None = None,
) -> Artifact:
    """
    Convert a source Artifact into a derived Artifact of ``target_format``.

    Looks up a direct registry edge; unsupported pairs raise 400. Failures are
    typed: source content Media could not serve yet is 503
    ``artifact_content_unavailable``, a strategy error 422 ``conversion_failed``,
    an output Media could not store yet 503 ``artifact_storage_unavailable``
    (both 503s carry ``Retry-After``). When Media refuses for good (bad URI,
    unknown uid, 4xx) the answer is 502 ``artifact_content_unreadable`` or
    ``artifact_storage_rejected``, without ``Retry-After``.
    """
    registry.ensure_builtin_strategies()
    source = await get_artifact_for_user(
        artifact_id=artifact_id,
        user_id=user_id,
        tenant_id=tenant_id,
    )
    if source.format == target_format:
        raise BadRequestError(
            error_code="same_format",
            detail="source and target formats are identical",
            message={
                "en": "Already in the requested format",
                "fa": "آرتیفکت از قبل در همین فرمت است",
            },
        )

    edge = registry.get_edge(source.format, target_format)
    if edge is None:
        raise BadRequestError(
            error_code="unsupported_conversion",
            detail=(
                f"No conversion edge registered for "
                f"{source.format.value} → {target_format.value}"
            ),
            message={
                "en": "Unsupported conversion",
                "fa": "این تبدیل پشتیبانی نمی‌شود",
            },
        )

    source_bytes = await _read_source_bytes(source)
    try:
        out_bytes = await _run_strategy(
            edge.strategy, source_bytes, title=source.title or ""
        )
    except Exception as exc:
        raise ConversionFailedError(
            artifact_id=str(source.uid),
            strategy=edge.name,
            reason=type(exc).__name__,
        ) from exc
    filename = _output_filename(source, target_format)

    try:
        derived = await create_artifact_from_bytes(
            data=out_bytes,
            filename=filename,
            content_type=MIME_BY_FORMAT[target_format],
            artifact_format=target_format,
            user_id=user_id,
            tenant_id=tenant_id,
            workspace_id=workspace_id or source.workspace_id,
            artifact_type=source.type,
            title=source.title,
            original_name=filename,
            language=source.language,
            source="converter",
            parent_artifact_id=str(source.uid),
            meta_data={
                "conversion": {
                    "source_format": source.format.value,
                    "target_format": target_format.value,
                    "strategy": edge.name,
                }
            },
        )
    except (httpx.HTTPError, MediaUploadError) as exc:
        logger.warning(
            "convert.output_store_failed source_id=%s target_format=%s error=%s",
            source.uid,
            target_format.value,
            exc,
        )
        if is_transient_media_failure(exc):
            raise ArtifactStorageUnavailableError(
                artifact_id=str(source.uid), reason=type(exc).__name__
            ) from exc
        raise ArtifactStorageRejectedError(
            artifact_id=str(source.uid),
            reason=type(exc).__name__,
            media_status=(
                exc.response.status_code
                if isinstance(exc, httpx.HTTPStatusError)
                else None
            ),
        ) from exc
    logger.info(
        "convert.manual_verify source_id=%s source_format=%s "
        "target_format=%s derived_id=%s output_bytes=%d",
        source.uid,
        source.format.value,
        target_format.value,
        derived.uid,
        len(out_bytes),
    )
    return derived


def render_markdown_to_format(
    markdown: str,
    *,
    target_format: ArtifactFormat,
    title: str = "",
) -> bytes:
    """
    Sync helper for legacy streaming endpoints (document-convert).

    Uses the same registry strategies as Artifact conversion without
    persisting intermediate Artifacts.
    """
    registry.ensure_builtin_strategies()
    edge = registry.get_edge(ArtifactFormat.markdown, target_format)
    if edge is None:
        raise BadRequestError(
            error_code="unsupported_conversion",
            detail=(
                f"No conversion edge registered for markdown → {target_format.value}"
            ),
        )
    return edge.strategy(markdown.encode("utf-8"), title=title)

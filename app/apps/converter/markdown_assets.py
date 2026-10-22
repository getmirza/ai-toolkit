"""Safe in-memory image resolution for Markdown conversion."""

from __future__ import annotations

import concurrent.futures
import logging
import re

import anyio
import httpx

from utils.downloaders.url_safety import UnsafeUrlError, assert_safe_url
from utils.downloaders.web import download_bytes
from utils.redaction import redact_url

logger = logging.getLogger(__name__)

_IMAGE_LINE_RE = re.compile(r"^!\[([^\]]*)\]\(([^)]+)\)\s*$")


async def _download_async(url: str, http_timeout: float) -> bytes:
    buffer = await download_bytes(url, http_timeout=http_timeout)
    return buffer.getvalue()


def _download(url: str, timeout: float) -> bytes:
    """Download one already-validated URL using the shared async downloader."""
    return anyio.run(_download_async, url, timeout)


def fetch_http_image_bytes(
    url: str, *, timeout: float = 15.0, max_bytes: int = 15_000_000
) -> bytes | None:
    """
    Return safe HTTP image bytes, or ``None`` for any rejected fetch.

    Blocks the calling thread for up to ``timeout``: call it from a worker
    thread (``convert_artifact`` runs strategies via ``asyncio.to_thread``).
    A rejected image is left out of the document, so every rejection is
    logged as a warning with the URL minus its query string.
    """
    if not url.lower().startswith(("http://", "https://")):
        return None
    try:
        assert_safe_url(url, allow_data=False)
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            data = pool.submit(_download, url, timeout).result()
    except (
        UnsafeUrlError,
        httpx.HTTPError,
        OSError,
        TimeoutError,
        RuntimeError,
    ) as exc:
        status = getattr(getattr(exc, "response", None), "status_code", None)
        logger.warning(
            "task.convert.image_fetch_failed url=%s error=%s status=%s",
            redact_url(url),
            type(exc).__name__,
            status,
        )
        return None
    if len(data) > max_bytes:
        logger.warning(
            "task.convert.image_fetch_oversize url=%s bytes=%d max_bytes=%d",
            redact_url(url),
            len(data),
            max_bytes,
        )
        return None
    logger.info(
        "task.convert.manual_verify image_fetch_ok url_ok=%s bytes=%d",
        True,
        len(data),
    )
    return data


def resolve_markdown_images_to_bytes(markdown: str) -> dict[str, bytes]:
    """Resolve standalone HTTP(S) Markdown image sources into memory."""
    resolved: dict[str, bytes] = {}
    for line in markdown.splitlines():
        match = _IMAGE_LINE_RE.match(line)
        if not match:
            continue
        source = match.group(2).strip()
        if not source.lower().startswith(("http://", "https://")):
            continue
        image_bytes = fetch_http_image_bytes(source)
        if image_bytes is not None:
            resolved[source] = image_bytes
    return resolved

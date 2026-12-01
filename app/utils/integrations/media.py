"""Media service utilities for file upload via the media API."""

import asyncio
import logging
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from io import BytesIO
from typing import BinaryIO
from urllib.parse import quote, unquote, urlsplit

import httpx

from server.config import Settings

logger = logging.getLogger(__name__)

MEDIA_URI_PREFIX = "media:"
MEDIA_FILE_PATH_MARKER = "/api/media/v1/f/"

# Signing and metadata calls are quick. A blocking upload also waits for Media's
# S3 PUT (about 250 ms for 150 KB through rfs, seconds for long audio), so it
# needs far more than httpx's 5 s default.
MEDIA_API_TIMEOUT = httpx.Timeout(30.0, connect=10.0)
MEDIA_UPLOAD_TIMEOUT = httpx.Timeout(120.0, connect=10.0)
STORAGE_DOWNLOAD_TIMEOUT = 120

# Delays between download attempts (5.5 s in total). Every attempt asks Media
# to sign again, because the edge in front of rfs may cache a 404, and
# re-reading one URL could return it after the object exists. Media's
# presigned URLs carry ``Expires`` in whole seconds, so two signatures made in
# the same second are identical: the delays are at least 1 s so that each
# attempt really gets a different URL.
DOWNLOAD_RETRY_DELAYS: tuple[float, ...] = (1.0, 1.0, 1.5, 2.0)
# No retry may start later than this after the first attempt, so a hung
# storage read cannot multiply into minutes (mirza-bot waits 30 s for /convert).
DOWNLOAD_RETRY_DEADLINE_S = 10.0
_clock = time.monotonic
_TRANSIENT_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504})
# A 404 for a fresh signed URL means "not written yet" (Media stores in the
# background unless asked to block), so it is worth another try.
_RETRYABLE_STORAGE_STATUSES = _TRANSIENT_STATUSES | {404}


class MediaUploadError(RuntimeError):
    """Raised when Media service cannot return an owned temporary file URL."""


def is_transient_media_failure(exc: BaseException) -> bool:
    """Whether a failed Media call may succeed later (network, 408/429/5xx)."""
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in _TRANSIENT_STATUSES
    return isinstance(exc, httpx.TransportError)


class MediaDownloadError(RuntimeError):
    """
    Raised when Media content cannot be resolved from a durable URI.

    Carries the HTTP status, Media uid and storage key for callers and logs.
    Never carries the presigned URL or its query string.
    """

    def __init__(
        self,
        code: str,
        *,
        storage_uri: str | None = None,
        file_uid: str | None = None,
        storage_key: str | None = None,
        status: int | None = None,
        stage: str | None = None,
        error_type: str | None = None,
        retryable: bool = False,
    ) -> None:
        """Keep the stable ``code`` plus structured context."""
        super().__init__(code)
        self.code = code
        self.storage_uri = storage_uri
        self.file_uid = file_uid
        self.storage_key = storage_key
        self.status = status
        self.stage = stage
        self.error_type = error_type
        self.retryable = retryable
        self.attempts: int | None = None

    def __str__(self) -> str:
        """Render ``code`` followed by the known context as ``key=value``."""
        context = {
            "stage": self.stage,
            "status": self.status,
            "error": self.error_type,
            "uid": self.file_uid,
            "key": self.storage_key,
            "attempts": self.attempts,
        }
        details = " ".join(f"{k}={v}" for k, v in context.items() if v is not None)
        return f"{self.code} {details}" if details else self.code


@dataclass(frozen=True, slots=True)
class DurableUploadResult:
    """Durable Media identity plus optional ephemeral signed URL."""

    file_uid: str
    storage_uri: str
    signed_url: str | None = None


@asynccontextmanager
async def get_media_client(
    http_timeout: httpx.Timeout = MEDIA_API_TIMEOUT,
) -> AsyncGenerator[httpx.AsyncClient]:
    """
    Create an async HTTP client configured for the media API.

    Yields:
        Configured httpx.AsyncClient for media API calls.
    """
    async with httpx.AsyncClient(
        base_url=Settings.media_base_url or "https://getmirza.ir/api/media/v1/",
        headers={"x-api-key": Settings.media_api_key or ""},
        timeout=http_timeout,
    ) as client:
        yield client


def media_storage_uri(file_uid: str) -> str:
    """Build a durable ``media:{uid}`` storage URI."""
    return f"{MEDIA_URI_PREFIX}{file_uid}"


def media_https_url(file_uid: str, filename: str | None = None) -> str:
    """Build a Media-service HTTPS URL (never raw S3/RFS)."""
    base = (Settings.media_base_url or "https://getmirza.ir/api/media/v1/").rstrip("/")
    if filename:
        return f"{base}/f/{file_uid}/{filename}"
    return f"{base}/f/{file_uid}"


def public_media_url(url: str | None) -> str | None:
    """Rewrite an internal Media base (e.g. ``http://media:8000``) to the public one."""
    internal = (Settings.media_base_url or "").rstrip("/")
    if not url or not internal or not url.startswith(internal + "/"):
        return url
    public = Settings.media_public_base_url.rstrip("/")
    return public + url[len(internal) :]


def provider_safe_url(url: str) -> str:
    """
    Percent-encode characters a provider rejects in a URL (spaces, non-ASCII).

    Source: 2026-10-30 logs, Soniox 400 ``string_pattern_mismatch`` on
    ``body.payload.audio_url`` for Media links built from a file name with
    spaces (``.../f/<uid>/ضبط 2026-10-30 13.12.ogg``). Characters that are
    already URL syntax, and existing ``%XX`` escapes, are kept as they are, so
    an already-encoded URL comes back unchanged.
    """
    return quote(url.strip(), safe=":/?#[]@!$&'()*+,;=%~")


def is_media_file_url(url: str | None) -> bool:
    """Return whether ``url`` is a file on one of our own Media hosts."""
    if not url:
        return False
    try:
        parts = urlsplit(url)
        host = parts.hostname or ""
    except ValueError:
        return False
    if (
        parts.scheme not in {"http", "https"}
        or MEDIA_FILE_PATH_MARKER not in parts.path
    ):
        return False
    hosts = {
        urlsplit(Settings.media_base_url or "").hostname,
        urlsplit(Settings.media_public_base_url or "").hostname,
        Settings.root_url,
        "getmirza.ir",
    }
    return host in {known for known in hosts if known}


def internal_media_url(url: str | None) -> str | None:
    """
    Map a file URL on one of our Media hosts onto the internal Media base.

    Returns ``None`` for any other URL. A public Media URL goes through the
    proxy and Cloudflare, which cache a 404 (``max-age=14400``). A readiness
    probe there kept reading that stale 404 after the object existed (only the
    first of 5 probes reached Media on 2026-10-20), and it can leave the 404 in
    the cache for the provider that fetches the same URL next. The internal
    base reaches Media directly.
    """
    if url is None or not is_media_file_url(url):
        return None
    internal = (Settings.media_base_url or "").rstrip("/")
    if not internal:
        return url
    parts = urlsplit(url)
    suffix = parts.path.split(MEDIA_FILE_PATH_MARKER, 1)[1]
    # The URL may come from a client: stay under /f/ on the internal host.
    if any(unquote(segment) in {"", ".", ".."} for segment in suffix.split("/")):
        return None
    rewritten = f"{internal}/f/{suffix}"
    return f"{rewritten}?{parts.query}" if parts.query else rewritten


def internal_media_file_uid(url: str | None) -> str | None:
    """
    Return the file uid of ``url`` when it points at the internal Media base.

    Such files are read through Media (signed URL), not the public downloader:
    a bot upload carries the internal ``http://media:8000`` address, which the
    SSRF guard rightly refuses (2026-10-31: the diarizer got no audio). Public
    Media URLs keep using the downloader, whose 404 retries cover a fresh
    upload for longer.
    """
    internal = (Settings.media_base_url or "").rstrip("/")
    if not internal or not url or not url.startswith(internal + "/"):
        return None
    if internal_media_url(url) is None:
        return None
    suffix = urlsplit(url).path.split(MEDIA_FILE_PATH_MARKER, 1)[1]
    uid = unquote(suffix.split("/", 1)[0])
    return uid or None


def parse_media_uid(storage_uri: str) -> str:
    """Extract the Media file uid from a durable ``media:{uid}`` URI."""
    if not storage_uri.startswith(MEDIA_URI_PREFIX):
        raise MediaDownloadError("invalid_storage_uri")
    file_uid = storage_uri.removeprefix(MEDIA_URI_PREFIX).strip()
    if not file_uid:
        raise MediaDownloadError("invalid_storage_uri")
    return file_uid


async def _upload_raw(
    file: BinaryIO,
    *,
    user_id: str,
    workspace_id: str | None = None,
    filename: str | None = None,
    content_type: str | None = None,
    blocking: bool = True,
) -> str:
    """
    POST bytes to Media and return the owned file uid.

    With ``blocking`` Media answers only after the object is in storage. Without
    it Media answers first and writes in the background, so a read in the next
    few hundred ms gets 404 (MIRZA-BOT-D..H, AI-TOOLKIT-B, 2026-10-20/21).
    Media reads ``blocking`` from the query string only and drops a form field
    of that name, so it must be sent as a query parameter.
    """
    # A large file (a highlight video) needs longer than a voice note: two
    # seconds per megabyte, never less than the default.
    position = file.tell()
    megabytes = (file.seek(0, 2) - position) / (1024 * 1024)
    file.seek(position)
    timeout = httpx.Timeout(max(120.0, 2.0 * megabytes), connect=10.0)
    async with get_media_client(http_timeout=timeout) as media_client:
        data = {"user_id": user_id}
        if workspace_id:
            data["workspace_id"] = workspace_id
        files: dict[str, BinaryIO | tuple[str, BinaryIO, str]]
        if filename:
            files = {
                "file": (
                    filename,
                    file,
                    content_type or "application/octet-stream",
                )
            }
        else:
            files = {"file": file}
        upload_response = await media_client.post(
            "/f/upload",
            params={"blocking": "true" if blocking else "false"},
            files=files,
            data=data,
        )
        upload_response.raise_for_status()
        file_id = upload_response.json().get("uid")
        if not file_id:
            raise MediaUploadError("missing_file_uid")
        return str(file_id)


async def _fetch_signed_url(file_uid: str) -> str:
    """Resolve an ephemeral signed URL for a Media file uid."""
    async with get_media_client() as media_client:
        response = await media_client.get(f"/f/{file_uid}", params={"signed_url": True})
        # Media returns the signed URL in the Location header of a 307
        # response.  Do not follow it: the caller needs that URL itself.
        if not response.is_redirect:
            response.raise_for_status()
        signed_url = response.headers.get("location")
        if not signed_url:
            raise MediaUploadError("missing_signed_url")
        return signed_url


async def upload_file(
    file: BinaryIO,
    *,
    user_id: str,
    workspace_id: str | None = None,
    filename: str | None = None,
    content_type: str | None = None,
    blocking: bool = True,
) -> str:
    """
    Upload a private, owned file and return its Media HTTPS URL.

    Args:
        file: binary file object (BytesIO or an open file) with the data.
        user_id: USSO owner identifier attributed by Media service.
        workspace_id: Optional owning Workspace identifier.
        filename: Optional client filename sent to Media.
        content_type: Optional MIME type sent to Media.
        blocking: Wait until the object is stored, so the URL is readable as
            soon as it is returned. Every current caller hands the URL to a
            reader (bot, STT provider, Markdown, converter), so keep True.

    Returns:
        A Media-service URL suitable for embedding in Markdown / clients.
        Does not expose raw S3/RFS Location headers.
    """
    file_id = await _upload_raw(
        file,
        user_id=user_id,
        workspace_id=workspace_id,
        filename=filename,
        content_type=content_type,
        blocking=blocking,
    )
    return media_https_url(file_id)


async def upload_file_durable(
    file: BytesIO,
    *,
    user_id: str,
    workspace_id: str | None = None,
    filename: str | None = None,
    content_type: str | None = None,
    with_signed_url: bool = False,
    blocking: bool = True,
) -> DurableUploadResult:
    """
    Upload a file and return a durable ``media:{uid}`` storage URI.

    Unlike ``upload_file``, this does not require a signed URL for SoR
    persistence — Artifact.storage_uri must survive URL expiry.
    """
    file_uid = await _upload_raw(
        file,
        user_id=user_id,
        workspace_id=workspace_id,
        filename=filename,
        content_type=content_type,
        blocking=blocking,
    )
    signed_url = await _fetch_signed_url(file_uid) if with_signed_url else None
    return DurableUploadResult(
        file_uid=file_uid,
        storage_uri=media_storage_uri(file_uid),
        signed_url=signed_url,
    )


async def signed_url_for_storage_uri(storage_uri: str) -> str:
    """Resolve an ephemeral signed URL for a durable ``media:{uid}`` URI."""
    return await _fetch_signed_url(parse_media_uid(storage_uri))


def _storage_key(signed_url: str) -> str | None:
    """Return the bucket/key path of a signed URL, without its query string."""
    try:
        path = urlsplit(signed_url).path
    except ValueError:
        return None
    return path.lstrip("/") or None


async def _get_storage_object(
    signed_url: str,
) -> tuple[bytes | None, int | None, str | None]:
    """
    GET a presigned URL; return ``(content, status, error_type)``.

    Errors are returned, not raised, so neither the URL nor an httpx exception
    whose text contains it ends up in a traceback or a Sentry event.
    """
    try:
        async with httpx.AsyncClient(timeout=STORAGE_DOWNLOAD_TIMEOUT) as client:
            response = await client.get(signed_url)
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        return None, exc.response.status_code, None
    except (httpx.RequestError, httpx.InvalidURL) as exc:
        # Any other httpx failure (transport, decoding, redirects, a malformed
        # URL): its text may hold the URL, so only the type leaves here.
        return None, None, type(exc).__name__
    return response.content, None, None


async def _download_once(storage_uri: str, file_uid: str) -> bytes:
    """Download with a freshly signed URL (one attempt)."""
    try:
        signed_url = await _fetch_signed_url(file_uid)
    except httpx.HTTPStatusError as exc:
        status = exc.response.status_code
        raise MediaDownloadError(
            "media_sign_failed",
            storage_uri=storage_uri,
            file_uid=file_uid,
            status=status,
            stage="sign",
            retryable=status in _TRANSIENT_STATUSES,
        ) from exc
    except (httpx.RequestError, MediaUploadError) as exc:
        raise MediaDownloadError(
            "media_sign_failed",
            storage_uri=storage_uri,
            file_uid=file_uid,
            stage="sign",
            error_type=type(exc).__name__,
            retryable=True,
        ) from exc

    storage_key = _storage_key(signed_url)
    content, status, error_type = await _get_storage_object(signed_url)
    # Keep the presigned URL out of this frame's locals (Sentry frame vars).
    del signed_url
    if content is not None:
        return content
    raise MediaDownloadError(
        "media_object_unavailable",
        storage_uri=storage_uri,
        file_uid=file_uid,
        storage_key=storage_key,
        status=status,
        stage="fetch",
        error_type=error_type,
        retryable=status is None or status in _RETRYABLE_STORAGE_STATUSES,
    )


async def download_by_storage_uri(storage_uri: str) -> bytes:
    """
    Download file bytes for a durable ``media:{uid}`` URI.

    Transient failures (a 404 while Media still writes, 5xx, network errors)
    are retried with a new signed URL each time, until the attempts run out or
    the next one would start more than ``DOWNLOAD_RETRY_DEADLINE_S`` after the
    first. The final failure raises
    :class:`MediaDownloadError` with status, uid and storage key.
    """
    file_uid = parse_media_uid(storage_uri)
    max_attempts = len(DOWNLOAD_RETRY_DELAYS) + 1
    deadline = _clock() + DOWNLOAD_RETRY_DEADLINE_S
    attempt = 1
    while True:
        try:
            return await _download_once(storage_uri, file_uid)
        except MediaDownloadError as exc:
            exc.attempts = attempt
            if not exc.retryable or attempt == max_attempts:
                raise
            delay = DOWNLOAD_RETRY_DELAYS[attempt - 1]
            if _clock() + delay > deadline:
                raise
            logger.warning(
                "media.download_retry storage_uri=%s uid=%s stage=%s status=%s "
                "key=%s attempt=%d/%d next_delay_s=%.2f",
                storage_uri,
                file_uid,
                exc.stage,
                exc.status,
                exc.storage_key,
                attempt,
                max_attempts,
                delay,
            )
            await asyncio.sleep(delay)
        attempt += 1

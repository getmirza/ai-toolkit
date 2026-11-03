"""
Keep inline (base64 / data URL) task inputs out of the task document.

A client may send a file as ``data:<mime>;base64,<payload>``. Storing that in
``file_url`` put the whole file into Mongo and into every GET, list and webhook
(2026-11-03: 81 transcribe tasks, up to 11.6M characters in one document).

On create the bytes go to Media and ``file_url`` keeps only ``media:<uid>``.
Tasks read the bytes back through ``download_by_storage_uri``. The content-cache
key skips non-HTTP sources, so a ``media:`` reference is cached exactly as the
data URL was before: not at all.
"""

import base64
import binascii
import logging
from collections.abc import Iterator
from io import BytesIO

from pydantic import BaseModel, SerializationInfo, field_serializer

from utils.integrations.media import MEDIA_URI_PREFIX, upload_file_durable

logger = logging.getLogger(__name__)

DATA_URL_PREFIX = "data:"
DEFAULT_MIME = "application/octet-stream"


def is_data_url(value: object) -> bool:
    """Return whether ``value`` is an inline ``data:`` URL."""
    return isinstance(value, str) and value.startswith(DATA_URL_PREFIX)


def is_media_reference(value: object) -> bool:
    """Return whether ``value`` is a durable ``media:<uid>`` reference."""
    return isinstance(value, str) and value.startswith(MEDIA_URI_PREFIX)


def data_url_mime(url: str) -> str:
    """Return the MIME type named in a data URL."""
    header = url[len(DATA_URL_PREFIX) :].partition(",")[0]
    return header.split(";", 1)[0] or DEFAULT_MIME


def decode_data_url(url: str) -> bytes:
    """Decode the payload of a base64 data URL (``binascii.Error`` if invalid)."""
    return base64.b64decode(url.partition(",")[2])


def redact_file_url(value: str) -> str:
    """Replace a data URL with a short placeholder; other values pass through."""
    if not is_data_url(value):
        return value
    approx_bytes = len(value.partition(",")[2]) * 3 // 4
    return f"data-url-omitted ({approx_bytes} bytes)"


async def offload_data_url(
    url: str, *, user_id: str, workspace_id: str | None = None
) -> str:
    """
    Upload a data URL's bytes to Media and return ``media:<uid>``.

    The data URL is returned unchanged when it cannot be decoded or Media is
    unavailable, so the task is still accepted and processed as before; the
    output guard (``InlineSourceGuardMixin``) keeps the payload off responses.
    """
    try:
        payload = decode_data_url(url)
    except binascii.Error:
        return url
    try:
        uploaded = await upload_file_durable(
            BytesIO(payload),
            user_id=user_id,
            workspace_id=workspace_id,
            content_type=data_url_mime(url),
        )
    except Exception:
        logger.exception("inline_source.offload_failed bytes=%d", len(payload))
        return url
    return uploaded.storage_uri


class InlineSourceGuardMixin(BaseModel):
    """
    Never show a raw data URL in ``file_url`` (responses, webhooks, logs).

    JSON output (API responses, ``model_dump_json``) gets the placeholder.
    Python-mode dumps keep the value: saving a legacy row round-trips through
    them, and redacting there would overwrite the stored file with the
    placeholder. The webhook dump leaves ``file_url`` out instead.
    """

    @field_serializer("file_url", check_fields=False)
    def _serialize_file_url(self, value: str, info: SerializationInfo) -> str:
        return redact_file_url(value) if info.mode_is_json() else value

    def inline_source_exclude(self) -> set[str]:
        """Fields to leave out of a payload because they hold the raw file."""
        return {"file_url"} if is_data_url(getattr(self, "file_url", None)) else set()

    def __repr_args__(self) -> Iterator[tuple[str | None, object]]:
        """Keep a data URL out of ``repr`` (and so out of log lines)."""
        for name, value in super().__repr_args__():
            yield name, redact_file_url(value) if name == "file_url" else value

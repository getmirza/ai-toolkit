"""
Typed Artifact conversion failures with stable error codes.

Source: 2026-10-20 MIRZA-BOT-E/G and AI-TOOLKIT-9/A. A Media read 404 escaped
``convert_artifact`` as a raw ``HTTPStatusError``; the generic handler answered
an opaque 500 and logged it twice without the exception. Callers (mirza-bot)
could not tell a transient storage race from a broken document.
"""

from __future__ import annotations

from fastapi import Request
from fastapi.responses import JSONResponse
from fastapi_mongo_base.errors import BaseHTTPException, base_http_exception_handler

DEFAULT_RETRY_AFTER_SECONDS = 5


class RetryableConversionError(BaseHTTPException):
    """503 that the client may retry after ``retry_after_seconds``."""

    def __init__(
        self,
        *,
        error_code: str,
        detail: str,
        message: dict[str, str],
        retry_after_seconds: int = DEFAULT_RETRY_AFTER_SECONDS,
        **data: object,
    ) -> None:
        """Build a 503 whose JSON body and ``Retry-After`` header agree."""
        super().__init__(
            status_code=503,
            error_code=error_code,
            detail=detail,
            message=message,
            retry_after_seconds=retry_after_seconds,
            **data,
        )
        self.retry_after_seconds = retry_after_seconds
        self.headers = {"Retry-After": str(retry_after_seconds)}


class ArtifactContentUnavailableError(RetryableConversionError):
    """503: the source Artifact's bytes could not be read from Media."""

    def __init__(
        self,
        *,
        artifact_id: str,
        reason: str,
        media_status: int | None,
    ) -> None:
        """Name the Artifact and the Media failure code (never a signed URL)."""
        super().__init__(
            error_code="artifact_content_unavailable",
            detail=(
                f"Content of artifact {artifact_id} could not be read from "
                f"Media ({reason}, status={media_status})"
            ),
            message={
                "en": "The file is not ready yet. Please try again in a few seconds.",
                "fa": "فایل هنوز آماده نیست. چند ثانیه دیگر دوباره تلاش کنید.",
            },
            artifact_id=artifact_id,
            reason=reason,
            media_status=media_status,
        )


class ArtifactStorageUnavailableError(RetryableConversionError):
    """503: the converted file could not be stored in Media."""

    def __init__(self, *, artifact_id: str, reason: str) -> None:
        """Name the source Artifact and the storage failure type."""
        super().__init__(
            error_code="artifact_storage_unavailable",
            detail=(
                f"Converted output of artifact {artifact_id} could not be stored "
                f"in Media ({reason})"
            ),
            message={
                "en": "Could not store the converted file. Please try again shortly.",
                "fa": "ذخیرهٔ فایل تبدیل‌شده انجام نشد. کمی بعد دوباره تلاش کنید.",
            },
            artifact_id=artifact_id,
            reason=reason,
        )


class MediaRejectedError(BaseHTTPException):
    """
    502 without ``Retry-After``: Media refused for good.

    Examples: a malformed storage URI, an unknown uid, a 401/403 or a 413.
    Retrying will not help, so this is not a 503.
    """

    def __init__(
        self,
        *,
        error_code: str,
        detail: str,
        message: dict[str, str],
        **data: object,
    ) -> None:
        """Build a 502 with a stable error code."""
        super().__init__(
            status_code=502,
            error_code=error_code,
            detail=detail,
            message=message,
            **data,
        )


class ArtifactContentUnreadableError(MediaRejectedError):
    """502: Media permanently refused the source Artifact's bytes."""

    def __init__(
        self,
        *,
        artifact_id: str,
        reason: str,
        media_status: int | None,
    ) -> None:
        """Name the Artifact and the Media failure code (never a signed URL)."""
        super().__init__(
            error_code="artifact_content_unreadable",
            detail=(
                f"Content of artifact {artifact_id} was refused by Media "
                f"({reason}, status={media_status})"
            ),
            message={
                "en": "This file could not be read.",
                "fa": "خواندن این فایل ممکن نشد.",
            },
            artifact_id=artifact_id,
            reason=reason,
            media_status=media_status,
        )


class ArtifactStorageRejectedError(MediaRejectedError):
    """502: Media permanently refused to store the converted file."""

    def __init__(
        self, *, artifact_id: str, reason: str, media_status: int | None
    ) -> None:
        """Name the source Artifact, the failure type and Media's status."""
        super().__init__(
            error_code="artifact_storage_rejected",
            detail=(
                f"Converted output of artifact {artifact_id} was refused by Media "
                f"({reason}, status={media_status})"
            ),
            message={
                "en": "Could not store the converted file.",
                "fa": "ذخیرهٔ فایل تبدیل‌شده ممکن نشد.",
            },
            artifact_id=artifact_id,
            reason=reason,
            media_status=media_status,
        )


class ConversionFailedError(BaseHTTPException):
    """422: the conversion strategy could not render this document."""

    def __init__(self, *, artifact_id: str, strategy: str, reason: str) -> None:
        """Name the Artifact, the strategy and the exception type."""
        super().__init__(
            status_code=422,
            error_code="conversion_failed",
            detail=(
                f"Conversion of artifact {artifact_id} with {strategy} failed "
                f"({reason})"
            ),
            message={
                "en": "This document could not be converted.",
                "fa": "تبدیل این سند انجام نشد.",
            },
            artifact_id=artifact_id,
            strategy=strategy,
            reason=reason,
        )


def retryable_conversion_error_handler(
    request: Request, exc: Exception
) -> JSONResponse:
    """Render like every BaseHTTPException, plus the ``Retry-After`` header."""
    if not isinstance(exc, RetryableConversionError):  # pragma: no cover
        raise exc
    response = base_http_exception_handler(request, exc)
    response.headers["Retry-After"] = str(exc.retry_after_seconds)
    return response

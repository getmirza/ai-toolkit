"""
Regression tests for the Media read-after-write race (2026-10-20/21).

MIRZA-BOT-D/E/F/G/H, AI-TOOLKIT-9/A/B: ai-toolkit uploaded to Media without
``blocking``, read the object back ~150 ms later and got an rfs 404; /convert
then answered a generic 500 that was logged twice without the exception.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
import sentry_sdk
from fastapi import FastAPI
from fastapi_mongo_base.errors.handlers import EXCEPTION_HANDLERS
from pytest_httpx import HTTPXMock
from sentry_sdk.transport import Transport
from usso import UserData

from apps.artifacts.enums import ArtifactFormat
from apps.artifacts.services import create_artifact_from_bytes
from apps.converter import routes as convert_routes
from apps.converter.errors import (
    ArtifactContentUnavailableError,
    ArtifactContentUnreadableError,
    ArtifactStorageRejectedError,
    ArtifactStorageUnavailableError,
    ConversionFailedError,
    RetryableConversionError,
    retryable_conversion_error_handler,
)
from apps.converter.services import convert_artifact
from server.config import Settings
from utils import secret_scrub, sentry_filters, sentry_setup
from utils.integrations import media

MEDIA_BASE = "http://media.test/api/media/v1/"
UPLOAD_URL = f"{MEDIA_BASE}f/upload"
SOURCE_UID = "src-uid"
SIGN_URL = f"{MEDIA_BASE}f/{SOURCE_UID}?signed_url=true"
STORAGE_KEY = "bucket/media/u1/hash"
# Captured before the autouse fixture zeroes them for speed.
REAL_RETRY_DELAYS = media.DOWNLOAD_RETRY_DELAYS


def _signed(n: int) -> str:
    return (
        f"https://rfs.test/{STORAGE_KEY}?AWSAccessKeyId=AKIATESTKEY"
        f"&Signature=sig{n}secret&Expires=1700000000"
    )


def _no_secret(text: str) -> bool:
    return "AKIATESTKEY" not in text and "secret" not in text


@pytest.fixture(autouse=True)
def _media_settings() -> object:
    with (
        patch.object(Settings, "media_base_url", MEDIA_BASE),
        patch.object(Settings, "media_api_key", "test-only-key"),
        patch.object(media, "DOWNLOAD_RETRY_DELAYS", (0, 0, 0, 0)),
    ):
        yield


def _expect_sign(httpx_mock: HTTPXMock, n: int) -> None:
    httpx_mock.add_response(
        method="GET", url=SIGN_URL, status_code=307, headers={"location": _signed(n)}
    )


def _source(**overrides: object) -> SimpleNamespace:
    data = {
        "uid": "src-1",
        "format": ArtifactFormat.markdown,
        "title": "Notes",
        "original_name": "notes.md",
        "language": "fa",
        "type": "document",
        "workspace_id": None,
        "storage_uri": f"media:{SOURCE_UID}",
    }
    data.update(overrides)
    return SimpleNamespace(**data)


@pytest.mark.unit
class TestUploadsBlock:
    """Media reads ``blocking`` from the query string only (drops the form field)."""

    async def test_upload_file_sends_blocking_true_in_query(
        self, httpx_mock: HTTPXMock
    ) -> None:
        httpx_mock.add_response(
            method="POST", url=f"{UPLOAD_URL}?blocking=true", json={"uid": "f1"}
        )

        url = await media.upload_file(BytesIO(b"img"), user_id="u1")

        assert url == f"{MEDIA_BASE}f/f1"
        request = httpx_mock.get_request()
        assert request.url.params["blocking"] == "true"
        # A blocking upload includes Media's S3 PUT: the 5 s default is too short.
        assert request.extensions["timeout"]["read"] >= 120

    async def test_upload_file_durable_sends_blocking_true_in_query(
        self, httpx_mock: HTTPXMock
    ) -> None:
        httpx_mock.add_response(
            method="POST", url=f"{UPLOAD_URL}?blocking=true", json={"uid": "d1"}
        )

        result = await media.upload_file_durable(
            BytesIO(b"# md"),
            user_id="u1",
            filename="n.md",
            content_type="text/markdown",
        )

        assert result.storage_uri == "media:d1"
        assert httpx_mock.get_request().url.params["blocking"] == "true"

    async def test_non_blocking_upload_must_be_explicit(
        self, httpx_mock: HTTPXMock
    ) -> None:
        httpx_mock.add_response(
            method="POST", url=f"{UPLOAD_URL}?blocking=false", json={"uid": "f2"}
        )

        await media.upload_file(BytesIO(b"x"), user_id="u1", blocking=False)

        assert httpx_mock.get_request().url.params["blocking"] == "false"

    async def test_artifacts_always_block(self) -> None:
        uploaded = media.DurableUploadResult(file_uid="a1", storage_uri="media:a1")
        with (
            patch(
                "apps.artifacts.services.upload_file_durable",
                AsyncMock(return_value=uploaded),
            ) as upload,
            patch(
                "apps.artifacts.services.Artifact.create_item",
                AsyncMock(return_value=MagicMock()),
            ),
        ):
            await create_artifact_from_bytes(
                data=b"# x",
                filename="x.md",
                content_type="text/markdown",
                artifact_format=ArtifactFormat.markdown,
                user_id="u1",
                tenant_id="t1",
            )

        assert upload.await_args.kwargs["blocking"] is True


@pytest.mark.unit
class TestDownloadRetries:
    async def test_404_then_200_succeeds_with_a_new_signed_url_each_time(
        self, httpx_mock: HTTPXMock
    ) -> None:
        for n in (1, 2, 3):
            _expect_sign(httpx_mock, n)
        httpx_mock.add_response(url=_signed(1), status_code=404)
        httpx_mock.add_response(url=_signed(2), status_code=404)
        httpx_mock.add_response(url=_signed(3), content=b"# hello")

        data = await media.download_by_storage_uri(f"media:{SOURCE_UID}")

        assert data == b"# hello"
        fetched = [
            str(r.url) for r in httpx_mock.get_requests() if r.url.host == "rfs.test"
        ]
        # The edge caches 404s: never re-read the same signed URL.
        assert fetched == [_signed(1), _signed(2), _signed(3)]

    async def test_transport_error_is_retried(self, httpx_mock: HTTPXMock) -> None:
        for n in (1, 2):
            _expect_sign(httpx_mock, n)
        httpx_mock.add_exception(httpx.ConnectError("reset"), url=_signed(1))
        httpx_mock.add_response(url=_signed(2), content=b"ok")

        assert await media.download_by_storage_uri(f"media:{SOURCE_UID}") == b"ok"

    async def test_persistent_404_raises_typed_error_without_the_signed_url(
        self, httpx_mock: HTTPXMock, caplog: pytest.LogCaptureFixture
    ) -> None:
        for n in range(1, 6):
            _expect_sign(httpx_mock, n)
            httpx_mock.add_response(url=_signed(n), status_code=404)

        with (
            caplog.at_level(logging.WARNING, logger=media.logger.name),
            patch.object(media.logger, "disabled", False),
            pytest.raises(media.MediaDownloadError) as error,
        ):
            await media.download_by_storage_uri(f"media:{SOURCE_UID}")

        exc = error.value
        assert exc.code == "media_object_unavailable"
        assert exc.status == 404
        assert exc.file_uid == SOURCE_UID
        assert exc.storage_key == STORAGE_KEY
        assert exc.storage_uri == f"media:{SOURCE_UID}"
        assert exc.stage == "fetch"
        assert exc.attempts == 5
        assert str(exc) == (
            f"media_object_unavailable stage=fetch status=404 uid={SOURCE_UID} "
            f"key={STORAGE_KEY} attempts=5"
        )
        assert _no_secret(str(exc))
        assert exc.__cause__ is None
        assert exc.__suppress_context__ or exc.__context__ is None
        retries = [r for r in caplog.records if "media.download_retry" in r.msg]
        assert len(retries) == 4
        assert all(_no_secret(r.getMessage()) for r in caplog.records)

    def test_retries_are_spaced_so_each_gets_a_new_signature(self) -> None:
        """
        Media signs with ``Expires`` in whole seconds: two signatures made in
        the same second are the same URL, which an edge may answer with its
        cached 404. At least 1 s between attempts makes each URL new.
        """
        assert all(delay >= 1.0 for delay in REAL_RETRY_DELAYS)
        assert sum(REAL_RETRY_DELAYS) < media.DOWNLOAD_RETRY_DEADLINE_S

    async def test_no_retry_starts_after_the_deadline(self) -> None:
        """A hung storage read is not multiplied by the remaining attempts."""
        failure = media.MediaDownloadError(
            "media_object_unavailable", stage="fetch", retryable=True
        )
        once = AsyncMock(side_effect=failure)
        with (
            patch.object(media, "_download_once", once),
            patch.object(media, "_clock", side_effect=[0.0, 130.0]),
            pytest.raises(media.MediaDownloadError) as error,
        ):
            await media.download_by_storage_uri(f"media:{SOURCE_UID}")

        assert once.await_count == 1
        assert error.value.attempts == 1

    async def test_other_httpx_errors_are_typed_without_the_signed_url(
        self, httpx_mock: HTTPXMock
    ) -> None:
        """A DecodingError used to escape raw, with the URL in Sentry frames."""
        for n in range(1, 6):
            _expect_sign(httpx_mock, n)
            httpx_mock.add_exception(
                httpx.DecodingError(f"bad gzip from {_signed(n)}"), url=_signed(n)
            )

        with pytest.raises(media.MediaDownloadError) as error:
            await media.download_by_storage_uri(f"media:{SOURCE_UID}")

        assert error.value.error_type == "DecodingError"
        assert error.value.attempts == 5
        assert error.value.__cause__ is None
        assert _no_secret(str(error.value))

    async def test_unknown_uid_is_not_retried(self, httpx_mock: HTTPXMock) -> None:
        httpx_mock.add_response(method="GET", url=SIGN_URL, status_code=404)

        with pytest.raises(media.MediaDownloadError) as error:
            await media.download_by_storage_uri(f"media:{SOURCE_UID}")

        assert error.value.stage == "sign"
        assert error.value.status == 404
        assert error.value.attempts == 1
        assert len(httpx_mock.get_requests()) == 1

    async def test_signing_outage_is_retried(self, httpx_mock: HTTPXMock) -> None:
        httpx_mock.add_response(method="GET", url=SIGN_URL, status_code=503)
        _expect_sign(httpx_mock, 2)
        httpx_mock.add_response(url=_signed(2), content=b"ok")

        assert await media.download_by_storage_uri(f"media:{SOURCE_UID}") == b"ok"

    async def test_forbidden_object_is_not_retried(self, httpx_mock: HTTPXMock) -> None:
        _expect_sign(httpx_mock, 1)
        httpx_mock.add_response(url=_signed(1), status_code=403)

        with pytest.raises(media.MediaDownloadError) as error:
            await media.download_by_storage_uri(f"media:{SOURCE_UID}")

        assert error.value.status == 403
        assert error.value.attempts == 1


@pytest.mark.unit
class TestConvertArtifactRaceEndToEnd:
    async def test_late_object_is_read_and_derived_docx_upload_blocks(
        self, httpx_mock: HTTPXMock
    ) -> None:
        """Source read survives a 404 race; the DOCX is stored before it is used."""
        _expect_sign(httpx_mock, 1)
        _expect_sign(httpx_mock, 2)
        httpx_mock.add_response(url=_signed(1), status_code=404)
        httpx_mock.add_response(url=_signed(2), content=b"# Title\n\nBody")
        httpx_mock.add_response(
            method="POST", url=f"{UPLOAD_URL}?blocking=true", json={"uid": "docx-1"}
        )
        created = SimpleNamespace(uid="derived-1", storage_uri="media:docx-1")

        with (
            patch(
                "apps.converter.services.get_artifact_for_user",
                AsyncMock(return_value=_source()),
            ),
            patch(
                "apps.artifacts.services.Artifact.create_item",
                AsyncMock(return_value=created),
            ) as create_item,
        ):
            derived = await convert_artifact(
                artifact_id="src-1",
                target_format=ArtifactFormat.docx,
                user_id="u1",
                tenant_id="t1",
            )

        assert derived is created
        assert create_item.await_args.args[0]["storage_uri"] == "media:docx-1"
        upload = httpx_mock.get_request(method="POST")
        assert upload.url.params["blocking"] == "true"

    async def test_strategy_runs_off_the_event_loop(self) -> None:
        loop_thread = threading.get_ident()
        seen: list[int] = []
        names: list[str] = []

        def strategy(data: bytes, *, title: str = "") -> bytes:
            seen.append(threading.get_ident())
            names.append(threading.current_thread().name.split("_")[0])
            return b"PK"

        with (
            patch(
                "apps.converter.services.get_artifact_for_user",
                AsyncMock(return_value=_source()),
            ),
            patch(
                "apps.converter.services.read_artifact_bytes",
                AsyncMock(return_value=b"# x"),
            ),
            patch(
                "apps.converter.services.create_artifact_from_bytes",
                AsyncMock(return_value=MagicMock(uid="d")),
            ),
            patch(
                "apps.converter.registry.get_edge",
                return_value=SimpleNamespace(name="markdown_docx", strategy=strategy),
            ),
        ):
            await convert_artifact(
                artifact_id="src-1",
                target_format=ArtifactFormat.docx,
                user_id="u1",
                tenant_id="t1",
            )

        assert seen
        assert seen[0] != loop_thread
        # Its own pool, not the loop's default executor (DNS lookups use that).
        assert names == ["convert"]

    async def test_unreadable_source_is_typed_503(self) -> None:
        failure = media.MediaDownloadError(
            "media_object_unavailable",
            storage_uri="media:src-uid",
            file_uid="src-uid",
            status=404,
            stage="fetch",
            retryable=True,
        )
        with (
            patch(
                "apps.converter.services.get_artifact_for_user",
                AsyncMock(return_value=_source()),
            ),
            patch(
                "apps.converter.services.read_artifact_bytes",
                AsyncMock(side_effect=failure),
            ),
            pytest.raises(ArtifactContentUnavailableError) as error,
        ):
            await convert_artifact(
                artifact_id="src-1",
                target_format=ArtifactFormat.docx,
                user_id="u1",
                tenant_id="t1",
            )

        assert error.value.status_code == 503
        assert error.value.error_code == "artifact_content_unavailable"
        assert error.value.headers == {"Retry-After": "5"}
        assert error.value.data["media_status"] == 404
        assert error.value.__cause__ is failure

    async def test_permanent_media_refusal_is_502_without_retry_after(self) -> None:
        """A 403 or an unknown uid will not heal: no retryable 503 for it."""
        failure = media.MediaDownloadError(
            "media_object_unavailable", status=403, stage="fetch", retryable=False
        )
        with (
            patch(
                "apps.converter.services.get_artifact_for_user",
                AsyncMock(return_value=_source()),
            ),
            patch(
                "apps.converter.services.read_artifact_bytes",
                AsyncMock(side_effect=failure),
            ),
            pytest.raises(ArtifactContentUnreadableError) as error,
        ):
            await convert_artifact(
                artifact_id="src-1",
                target_format=ArtifactFormat.docx,
                user_id="u1",
                tenant_id="t1",
            )

        assert error.value.status_code == 502
        assert error.value.error_code == "artifact_content_unreadable"
        assert not isinstance(error.value, RetryableConversionError)
        assert not getattr(error.value, "headers", None)
        assert error.value.data["media_status"] == 403
        assert error.value.__cause__ is failure

    async def test_output_rejected_by_media_is_502(self) -> None:
        request = httpx.Request("POST", UPLOAD_URL)
        failure = httpx.HTTPStatusError(
            "too large", request=request, response=httpx.Response(413, request=request)
        )
        with (
            patch(
                "apps.converter.services.get_artifact_for_user",
                AsyncMock(return_value=_source()),
            ),
            patch(
                "apps.converter.services.read_artifact_bytes",
                AsyncMock(return_value=b"# x"),
            ),
            patch(
                "apps.converter.services.create_artifact_from_bytes",
                AsyncMock(side_effect=failure),
            ),
            patch(
                "apps.converter.registry.get_edge",
                return_value=SimpleNamespace(
                    name="markdown_docx", strategy=lambda data, title="": b"PK"
                ),
            ),
            pytest.raises(ArtifactStorageRejectedError) as error,
        ):
            await convert_artifact(
                artifact_id="src-1",
                target_format=ArtifactFormat.docx,
                user_id="u1",
                tenant_id="t1",
            )

        assert error.value.status_code == 502
        assert error.value.error_code == "artifact_storage_rejected"
        assert error.value.data["media_status"] == 413
        assert error.value.__cause__ is failure

    async def test_output_store_failure_is_typed_503(self) -> None:
        request = httpx.Request("POST", UPLOAD_URL)
        failure = httpx.HTTPStatusError(
            "boom", request=request, response=httpx.Response(500, request=request)
        )
        with (
            patch(
                "apps.converter.services.get_artifact_for_user",
                AsyncMock(return_value=_source()),
            ),
            patch(
                "apps.converter.services.read_artifact_bytes",
                AsyncMock(return_value=b"# x"),
            ),
            patch(
                "apps.converter.services.create_artifact_from_bytes",
                AsyncMock(side_effect=failure),
            ),
            patch(
                "apps.converter.registry.get_edge",
                return_value=SimpleNamespace(
                    name="markdown_docx", strategy=lambda data, title="": b"PK"
                ),
            ),
            pytest.raises(ArtifactStorageUnavailableError) as error,
        ):
            await convert_artifact(
                artifact_id="src-1",
                target_format=ArtifactFormat.docx,
                user_id="u1",
                tenant_id="t1",
            )

        assert error.value.error_code == "artifact_storage_unavailable"
        assert error.value.__cause__ is failure


def _convert_app() -> FastAPI:
    """Minimal app wired like ``server.server`` for the converter router."""
    app = FastAPI()
    for exc_class, handler in EXCEPTION_HANDLERS.items():
        app.add_exception_handler(exc_class, handler)
    app.add_exception_handler(
        RetryableConversionError, retryable_conversion_error_handler
    )
    app.include_router(convert_routes.router)
    app.dependency_overrides[convert_routes.auth] = lambda: UserData(
        sub="u1", tenant_id="t1"
    )
    return app


async def _post_convert(app: FastAPI, path: str = "/convert") -> httpx.Response:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://toolkit.test"
    ) as client:
        return await client.post(
            path, json={"artifact_id": "src-1", "target_format": "docx"}
        )


class RendererCrashError(RuntimeError):
    """Stand-in for a bug inside a conversion strategy."""


def _boom(data: bytes, *, title: str = "") -> bytes:
    raise RendererCrashError


@pytest.mark.unit
class TestConvertRoute:
    async def test_server_app_answers_503_with_retry_after(
        self, httpx_mock: HTTPXMock
    ) -> None:
        """The real app (server.server) maps a lasting 404 to a typed 503."""
        from server.server import app

        for n in range(1, 6):
            _expect_sign(httpx_mock, n)
            httpx_mock.add_response(url=_signed(n), status_code=404)
        app.dependency_overrides[convert_routes.auth] = lambda: UserData(
            sub="u1", tenant_id="t1"
        )
        try:
            with patch(
                "apps.converter.services.get_artifact_for_user",
                AsyncMock(return_value=_source()),
            ):
                response = await _post_convert(app, f"{Settings.base_path}/convert")
        finally:
            app.dependency_overrides.pop(convert_routes.auth, None)

        assert response.status_code == 503
        assert response.headers["retry-after"] == "5"
        body = response.json()
        assert body["error_code"] == "artifact_content_unavailable"
        assert body["artifact_id"] == "src-1"
        assert body["reason"] == "media_object_unavailable"
        assert body["media_status"] == 404
        assert body["message"]["fa"]
        assert _no_secret(response.text)

    async def test_strategy_failure_is_422_logged_once_with_cause(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        with (
            patch(
                "apps.converter.services.get_artifact_for_user",
                AsyncMock(return_value=_source()),
            ),
            patch(
                "apps.converter.services.read_artifact_bytes",
                AsyncMock(return_value=b"# x"),
            ),
            patch(
                "apps.converter.registry.get_edge",
                return_value=SimpleNamespace(name="markdown_docx", strategy=_boom),
            ),
            patch.object(convert_routes.logger, "disabled", False),
            caplog.at_level(logging.ERROR),
        ):
            response = await _post_convert(_convert_app())

        assert response.status_code == 422
        assert response.json()["error_code"] == "conversion_failed"
        assert response.json()["reason"] == "RendererCrashError"
        errors = [r for r in caplog.records if r.levelno >= logging.ERROR]
        assert len(errors) == 1
        exc = errors[0].exc_info[1]
        assert isinstance(exc, ConversionFailedError)
        assert isinstance(exc.__cause__, RendererCrashError)


class _CaptureTransport(Transport):
    """Collect Sentry events in memory instead of sending them."""

    def __init__(self) -> None:
        super().__init__()
        self.events: list[dict] = []

    def capture_envelope(self, envelope: object) -> None:
        for item in envelope.items:
            if item.type == "event":
                self.events.append(item.payload.json)


@pytest.fixture
def sentry_events(monkeypatch: pytest.MonkeyPatch) -> object:
    """Sentry configured like production (init_sentry: Starlette + FastAPI, hooks)."""
    capture = _CaptureTransport()
    scope = sentry_sdk.get_global_scope()
    processors = list(scope._event_processors)
    monkeypatch.setattr(sentry_filters, "_INSTALLED", False)
    monkeypatch.setattr(sentry_setup, "_state", None)
    state = sentry_setup.init_sentry(
        SimpleNamespace(sentry_environment="test"),
        argv=["main.py"],
        environ={"SENTRY_DSN": "https://public@sentry.invalid/1"},
        transport=capture,
        auto_enabling_integrations=False,
    )
    assert state.enabled
    try:
        yield capture
    finally:
        sentry_sdk.get_client().close()
        scope.set_client(None)
        scope._event_processors[:] = processors


@pytest.mark.unit
class TestConvertFailureIsOneSentryEvent:
    """AI-TOOLKIT-9 and -A were two message-only issues for one failure."""

    async def test_unreadable_source_is_one_event_with_its_cause(
        self, httpx_mock: HTTPXMock, sentry_events: _CaptureTransport
    ) -> None:
        for n in range(1, 6):
            _expect_sign(httpx_mock, n)
            httpx_mock.add_response(url=_signed(n), status_code=404)
        with patch(
            "apps.converter.services.get_artifact_for_user",
            AsyncMock(return_value=_source()),
        ):
            response = await _post_convert(_convert_app())

        assert response.status_code == 503
        assert len(sentry_events.events) == 1
        values = sentry_events.events[0]["exception"]["values"]
        types = [value["type"] for value in values]
        assert "ArtifactContentUnavailableError" in types
        assert "MediaDownloadError" in types
        cause = next(v for v in values if v["type"] == "MediaDownloadError")
        assert cause["stacktrace"]["frames"]
        assert _no_secret(json.dumps(sentry_events.events))

    async def test_strategy_failure_is_one_event_with_its_cause(
        self, sentry_events: _CaptureTransport
    ) -> None:
        with (
            patch(
                "apps.converter.services.get_artifact_for_user",
                AsyncMock(return_value=_source()),
            ),
            patch(
                "apps.converter.services.read_artifact_bytes",
                AsyncMock(return_value=b"# x"),
            ),
            patch(
                "apps.converter.registry.get_edge",
                return_value=SimpleNamespace(name="markdown_docx", strategy=_boom),
            ),
            patch.object(convert_routes.logger, "disabled", False),
        ):
            response = await _post_convert(_convert_app())

        assert response.status_code == 422
        assert len(sentry_events.events) == 1
        types = [v["type"] for v in sentry_events.events[0]["exception"]["values"]]
        assert "ConversionFailedError" in types
        assert "RendererCrashError" in types


@pytest.mark.unit
class TestPipelineAssetUploads:
    async def test_blocking_figure_uploads_run_concurrently(self) -> None:
        """~70 figures per OCR task: serial blocking uploads would add ~70 x 250 ms."""
        from apps.ocr import services as ocr_services

        pipeline = MagicMock()
        pipeline.get_assets.return_value = [
            {"id": f"asset:{i}", "image_bytes": b"img"} for i in range(12)
        ]
        state = {"active": 0, "peak": 0, "calls": 0}

        async def upload(buf: BytesIO, **_kwargs: object) -> str:
            state["calls"] += 1
            call = state["calls"]
            state["active"] += 1
            state["peak"] = max(state["peak"], state["active"])
            await asyncio.sleep(0.01)
            state["active"] -= 1
            return f"https://media/f/{call}"

        markdown = " ".join(f"({asset['id']})" for asset in pipeline.get_assets())
        with patch("utils.integrations.media.upload_file", side_effect=upload):
            result = await ocr_services._upload_pipeline_assets(
                pipeline, markdown, user_id="u1", workspace_id=None
            )

        assert state["calls"] == 12
        assert 1 < state["peak"] <= ocr_services._ASSET_UPLOAD_MAX_CONCURRENT
        assert "asset:" not in result


@pytest.mark.unit
class TestRedaction:
    """Presigned Media URLs never reach logs or Sentry (utils.secret_scrub)."""

    def test_redact_url_drops_query_userinfo_and_fragment(self) -> None:
        assert (
            secret_scrub.redact_url("https://user:pw@rfs.test:9000/b/k?Signature=s#f")
            == "https://rfs.test:9000/b/k?[REDACTED]"
        )
        assert secret_scrub.redact_url("https://h/p") == "https://h/p"
        assert secret_scrub.redact_url("not a url?x=1") == "not a url"
        # An unparsable port still loses the query.
        assert secret_scrub.redact_url("https://h:x/p?Signature=s") == "https://h:x/p"

    def test_httpx_request_log_is_redacted(self) -> None:
        record = logging.LogRecord(
            "httpx",
            logging.INFO,
            __file__,
            1,
            'HTTP Request: %s %s "%s %d %s"',
            ("GET", httpx.URL(_signed(1)), "HTTP/1.1", 404, "Not Found"),
            None,
        )

        assert secret_scrub.SecretScrubFilter().filter(record) is True
        message = record.getMessage()
        assert _no_secret(message)
        assert (
            f"https://rfs.test/{STORAGE_KEY}?AWSAccessKeyId=[REDACTED]"
            "&Signature=[REDACTED]&Expires=1700000000" in message
        )

    def test_httpx_logger_is_scrubbed_by_the_app(self) -> None:
        """server.server installs the scrubber on the httpx logger itself."""
        from server import server as app_server

        assert app_server.app is not None  # importing it installs log scrubbing
        httpx_filters = logging.getLogger("httpx").filters
        assert any(isinstance(f, secret_scrub.SecretScrubFilter) for f in httpx_filters)

    def test_preformatted_log_message_is_redacted(self) -> None:
        record = logging.LogRecord(
            "x", logging.INFO, __file__, 1, f"GET {_signed(1)} 404", None, None
        )

        secret_scrub.SecretScrubFilter().filter(record)

        assert _no_secret(record.getMessage())

    def test_sentry_breadcrumbs_and_spans_are_scrubbed(self) -> None:
        event = {
            "breadcrumbs": {
                "values": [
                    {
                        "type": "http",
                        "data": {
                            "url": f"https://rfs.test/{STORAGE_KEY}",
                            "http.query": _signed(1).split("?", 1)[1],
                        },
                    },
                    {"message": f"HTTP Request: GET {_signed(2)} 404"},
                ]
            },
        }
        transaction = {"spans": [{"data": {"http.query": _signed(3).split("?", 1)[1]}}]}
        crumb = {"type": "http", "data": {"url": _signed(4)}}

        scrubbed = sentry_filters.before_send(event, {})
        assert sentry_filters.before_send_transaction(transaction, {}) is transaction
        assert sentry_filters.before_breadcrumb(crumb, {}) is crumb

        assert scrubbed is not None
        assert _no_secret(json.dumps([scrubbed, transaction, crumb]))
        data = scrubbed["breadcrumbs"]["values"][0]["data"]
        assert data["url"] == f"https://rfs.test/{STORAGE_KEY}"


@pytest.mark.unit
class TestInternalMediaUrl:
    """The readiness probe must reach Media directly, never a caching edge."""

    @pytest.mark.parametrize(
        ("url", "expected"),
        [
            (
                "https://mirza.uln.me/api/media/v1/f/abc/a.mp3",
                f"{MEDIA_BASE}f/abc/a.mp3",
            ),
            ("https://getmirza.ir/api/media/v1/f/abc?x=1", f"{MEDIA_BASE}f/abc?x=1"),
            (f"{MEDIA_BASE}f/abc", f"{MEDIA_BASE}f/abc"),
            # Not one of our hosts: never probed server-side (SSRF).
            ("https://evil.example/api/media/v1/f/abc", None),
            # Our host, but the path would leave /f/ on the internal host.
            ("https://getmirza.ir/api/media/v1/f/../../admin", None),
            ("https://getmirza.ir/api/media/v1/f/%2e%2e/admin", None),
            (None, None),
        ],
    )
    def test_maps_only_our_media_files(
        self, url: str | None, expected: str | None
    ) -> None:
        with patch.object(Settings, "root_url", "mirza.uln.me"):
            assert media.internal_media_url(url) == expected


@pytest.mark.unit
class TestConversionTaskReport:
    async def test_media_failure_is_reported_by_code_without_the_storage_key(
        self,
    ) -> None:
        from apps.converter.task_services import process_conversion_from_media

        task = MagicMock()
        task.uid = "task-media"
        task.source_uri = f"media:{SOURCE_UID}"
        task.source_format = ArtifactFormat.markdown
        task.target_format = ArtifactFormat.docx
        task.save_status = AsyncMock()
        task.update_and_emit = AsyncMock()
        failure = media.MediaDownloadError(
            "media_object_unavailable",
            file_uid=SOURCE_UID,
            storage_key=STORAGE_KEY,
            status=404,
            stage="fetch",
        )

        with (
            patch(
                "apps.converter.task_services.download_by_storage_uri",
                AsyncMock(side_effect=failure),
            ),
            patch("apps.converter.task_services.registry.ensure_builtin_strategies"),
            patch(
                "apps.converter.task_services.registry.get_edge",
                return_value=SimpleNamespace(name="markdown_docx"),
            ),
        ):
            await process_conversion_from_media(task)

        report = task.update_and_emit.await_args.kwargs["task_report"]
        assert report == "media_object_unavailable status=404"
        assert STORAGE_KEY not in report

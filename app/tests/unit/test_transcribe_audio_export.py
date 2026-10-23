"""Unit tests for exporting the audio of a video task."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import fakeredis
import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from apps.transcribe import audio_export, audio_routes
from apps.transcribe.audio_export import AudioExportError
from apps.transcribe.x_media import XAudio, XMediaDownloadError
from server.config import Settings

MB = 1024 * 1024


def _write_file(path: str, size: int) -> None:
    Path(path).write_bytes(b"x" * size)


@pytest.mark.unit
class TestChooseBitrate:
    def test_short_audio_gets_the_ceiling(self) -> None:
        assert audio_export.choose_bitrate_kbps(600, 40 * MB) == 96

    def test_long_audio_gets_a_lower_bitrate_that_fits(self) -> None:
        duration = 83 * 60  # an 83 minute X video
        kbps = audio_export.choose_bitrate_kbps(duration, 40 * MB)

        assert 24 <= kbps < 96
        assert kbps * 1000 / 8 * duration <= 40 * MB

    def test_never_exceeds_the_cap_for_any_allowed_duration(self) -> None:
        for minutes in (1, 30, 83, 120, 180):
            kbps = audio_export.choose_bitrate_kbps(minutes * 60, 40 * MB)
            assert kbps * 1000 / 8 * minutes * 60 <= 40 * MB

    def test_too_long_audio_is_refused(self) -> None:
        with pytest.raises(AudioExportError) as error:
            audio_export.choose_bitrate_kbps(6 * 3600, 40 * MB)

        assert error.value.code == "too_long"

    @pytest.mark.parametrize("duration", [0, -5])
    def test_unknown_duration_is_refused(self, duration: float) -> None:
        with pytest.raises(AudioExportError) as error:
            audio_export.choose_bitrate_kbps(duration, 40 * MB)

        assert error.value.code == "unknown_duration"


@pytest.mark.unit
class TestIsMediaUrl:
    @pytest.mark.parametrize(
        "url",
        [
            "http://media:8000/api/media/v1/f/abc",
            "https://getmirza.ir/api/media/v1/f/abc/voice.ogg",
        ],
    )
    def test_accepts_our_media(self, url: str) -> None:
        with (
            patch.object(Settings, "media_base_url", "http://media:8000/api/media/v1/"),
            patch.object(
                Settings, "media_public_base_url", "https://getmirza.ir/api/media/v1/"
            ),
        ):
            assert audio_export.is_media_url(url)

    @pytest.mark.parametrize(
        "url",
        [
            "http://169.254.169.254/api/media/v1/f/abc",
            "http://redis:6379/api/media/v1/f/abc",
            "https://evil.example/api/media/v1/f/abc",
            "http://media:8000/other/path",
            "file:///etc/passwd",
        ],
    )
    def test_rejects_everything_else(self, url: str) -> None:
        with (
            patch.object(Settings, "media_base_url", "http://media:8000/api/media/v1/"),
            patch.object(
                Settings, "media_public_base_url", "https://getmirza.ir/api/media/v1/"
            ),
        ):
            assert not audio_export.is_media_url(url)


def _task(**attrs: object) -> MagicMock:
    task = MagicMock()
    task.uid = "01a14662-9b49"
    task.user_id = "user-1"
    task.workspace_id = "ws-1"
    task.file_url = "http://media:8000/api/media/v1/f/abc"
    task.video_id = "dQw4w9WgXcQ"
    task.meta_data = {}
    task.save = AsyncMock()
    for key, value in attrs.items():
        setattr(task, key, value)
    return task


@pytest.mark.unit
class TestExportTaskAudio:
    async def _run(self, task: MagicMock, task_type: str = "transcribe"):
        with (
            patch.object(Settings, "media_base_url", "http://media:8000/api/media/v1/"),
            patch.object(audio_export, "get_redis", return_value=None),
            patch.object(
                audio_export,
                "_fetch_media_bytes",
                AsyncMock(return_value=b"video-bytes"),
            ),
            patch.object(
                audio_export,
                "download_youtube_audio",
                AsyncMock(return_value=XAudio(content=b"yt", filename="a.mp3")),
            ),
            patch.object(
                audio_export,
                "compress",
                AsyncMock(return_value=(b"mp3-data", 125.4, 64)),
            ),
            patch.object(
                audio_export,
                "upload_file",
                AsyncMock(return_value="http://media:8000/api/media/v1/f/new"),
            ) as upload,
            patch.object(audio_export, "wait_until_readable", AsyncMock()) as ready,
        ):
            export = await audio_export.export_task_audio(task_type, task)
        self.ready = ready
        return export, upload

    async def test_url_is_returned_only_after_it_is_readable(self) -> None:
        task = _task()

        export, _ = await self._run(task)

        self.ready.assert_awaited_once_with(export.url)

    async def test_video_attachment_is_exported_and_cached_on_the_task(self) -> None:
        task = _task()

        export, upload = await self._run(task)

        assert export.url.endswith("/f/new")
        assert (export.size_bytes, export.duration_s, export.bitrate_kbps) == (
            8,
            125.4,
            64,
        )
        assert export.filename == "audio_01a14662-9b4.mp3"
        assert upload.await_args.kwargs["user_id"] == "user-1"
        assert upload.await_args.kwargs["content_type"] == "audio/mpeg"
        assert task.meta_data["audio_export"]["url"] == export.url
        task.save.assert_awaited_once()

    async def test_unreadable_upload_is_an_error_and_not_cached(self) -> None:
        from apps.transcribe.services import MediaNotReadableError

        task = _task()
        unreadable = MediaNotReadableError(
            "http://media:8000/api/media/v1/f/new",
            attempts=15,
            last_status=404,
            last_error=None,
        )
        with (
            patch.object(Settings, "media_base_url", "http://media:8000/api/media/v1/"),
            patch.object(audio_export, "get_redis", return_value=None),
            patch.object(
                audio_export, "_fetch_media_bytes", AsyncMock(return_value=b"video")
            ),
            patch.object(
                audio_export, "compress", AsyncMock(return_value=(b"mp3", 10.0, 64))
            ),
            patch.object(
                audio_export,
                "upload_file",
                AsyncMock(return_value="http://media:8000/api/media/v1/f/new"),
            ),
            patch.object(
                audio_export, "wait_until_readable", AsyncMock(side_effect=unreadable)
            ),
            pytest.raises(AudioExportError) as error,
        ):
            await audio_export.export_task_audio("transcribe", task)

        assert error.value.code == "media_unreadable"
        assert error.value.__cause__ is unreadable
        task.save.assert_not_awaited()

    async def test_second_request_uses_the_cache(self) -> None:
        task = _task()
        first, _ = await self._run(task)

        with patch.object(audio_export, "compress", AsyncMock()) as compress:
            second = await audio_export.export_task_audio("transcribe", task)

        assert second == first
        compress.assert_not_awaited()

    async def test_youtube_task_downloads_by_video_id(self) -> None:
        task = _task(file_url="")

        export, _ = await self._run(task, "youtube")

        assert export.bitrate_kbps == 64

    async def test_foreign_url_is_refused_without_any_download(self) -> None:
        task = _task(file_url="http://169.254.169.254/latest/meta-data")

        with (
            patch.object(audio_export, "get_redis", return_value=None),
            patch.object(audio_export, "_fetch_media_bytes", AsyncMock()) as fetch,
            pytest.raises(AudioExportError) as error,
        ):
            await audio_export.export_task_audio("transcribe", task)

        assert error.value.code == "unsupported_source"
        fetch.assert_not_awaited()

    async def test_unavailable_youtube_audio_is_reported(self) -> None:
        task = _task()

        with (
            patch.object(audio_export, "get_redis", return_value=None),
            patch.object(
                audio_export,
                "download_youtube_audio",
                AsyncMock(side_effect=XMediaDownloadError("youtube_unavailable")),
            ),
            pytest.raises(AudioExportError) as error,
        ):
            await audio_export.export_task_audio("youtube", task)

        assert error.value.code == "source_unavailable"


def _mock_client(handler):
    """Make ``httpx.AsyncClient(...)`` talk to ``handler`` instead of the network."""
    real = httpx.AsyncClient

    def factory(**kwargs: object) -> httpx.AsyncClient:
        return real(transport=httpx.MockTransport(handler), **kwargs)

    return patch.object(audio_export.httpx, "AsyncClient", factory)


@pytest.mark.unit
class TestFetchMediaBytes:
    """
    Source: 2026-10-17 first live call. The shared downloader refuses private
    addresses, which includes our own http://media:8000, so Media is read directly.
    """

    async def test_reads_the_file_without_following_redirects(self) -> None:
        seen: list[httpx.Request] = []

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(200, content=b"video-bytes")

        with _mock_client(handler):
            data = await audio_export._fetch_media_bytes("http://media:8000/f/1")

        assert data == b"video-bytes"
        assert seen[0].url.host == "media"

    async def test_redirect_is_not_followed(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(302, headers={"location": "http://169.254.169.254/"})

        with (
            _mock_client(handler),
            pytest.raises(AudioExportError) as error,
        ):
            await audio_export._fetch_media_bytes("http://media:8000/f/1")

        assert error.value.code == "source_unavailable"

    async def test_http_error_is_reported(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(404)

        with _mock_client(handler), pytest.raises(AudioExportError) as error:
            await audio_export._fetch_media_bytes("http://media:8000/f/1")

        assert error.value.code == "source_unavailable"

    async def test_network_error_is_reported(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            raise httpx.ConnectError("down")

        with _mock_client(handler), pytest.raises(AudioExportError) as error:
            await audio_export._fetch_media_bytes("http://media:8000/f/1")

        assert error.value.code == "source_unavailable"

    async def test_declared_size_over_the_cap_is_refused_early(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(
                200, content=b"x" * 10, headers={"content-length": "9999"}
            )

        with (
            _mock_client(handler),
            patch.object(Settings, "audio_export_max_source_bytes", 100),
            pytest.raises(AudioExportError) as error,
        ):
            await audio_export._fetch_media_bytes("http://media:8000/f/1")

        assert error.value.code == "source_too_large"

    async def test_streamed_size_over_the_cap_is_refused(self) -> None:
        def handler(request: httpx.Request) -> httpx.Response:
            return httpx.Response(200, content=b"x" * 500)

        with (
            _mock_client(handler),
            patch.object(Settings, "audio_export_max_source_bytes", 100),
            pytest.raises(AudioExportError) as error,
        ):
            await audio_export._fetch_media_bytes("http://media:8000/f/1")

        assert error.value.code == "source_too_large"


@pytest.mark.unit
class TestRateLimit:
    async def test_blocks_after_the_hourly_limit(self) -> None:
        redis = fakeredis.FakeAsyncRedis(decode_responses=True)
        with (
            patch.object(audio_export, "get_redis", return_value=redis),
            patch.object(Settings, "audio_export_per_hour", 2),
        ):
            await audio_export._check_rate("u1")
            await audio_export._check_rate("u1")
            with pytest.raises(AudioExportError) as error:
                await audio_export._check_rate("u1")
            await audio_export._check_rate("u2")  # other users are unaffected

        assert error.value.code == "rate_limited"
        assert await redis.ttl("audio_export:rate:u1") > 0

    async def test_redis_failure_does_not_block_the_export(self) -> None:
        redis = MagicMock()
        redis.incr = AsyncMock(side_effect=OSError("down"))
        with patch.object(audio_export, "get_redis", return_value=redis):
            await audio_export._check_rate("u1")


@pytest.mark.unit
class TestCompress:
    async def test_uses_the_bitrate_for_the_duration(self) -> None:
        calls: list[tuple[str, ...]] = []

        async def fake_run(*command: str) -> bytes:
            calls.append(command)
            if command[0] == "ffmpeg":
                _write_file(command[-1], 1000)
            return b""

        with (
            patch.object(audio_export, "_run", fake_run),
            patch.object(
                audio_export, "probe_duration_s", AsyncMock(return_value=3600.0)
            ),
            patch.object(Settings, "audio_export_max_bytes", 40 * MB),
        ):
            data, duration, kbps = await audio_export.compress(b"video")

        assert (len(data), duration) == (1000, 3600.0)
        assert kbps == audio_export.choose_bitrate_kbps(3600, 40 * MB)
        ffmpeg = next(c for c in calls if c[0] == "ffmpeg")
        assert f"{kbps}k" in ffmpeg and "-vn" in ffmpeg and "-ac" in ffmpeg

    async def test_output_over_the_cap_is_refused(self) -> None:
        async def fake_run(*command: str) -> bytes:
            if command[0] == "ffmpeg":
                _write_file(command[-1], 2000)
            return b""

        with (
            patch.object(audio_export, "_run", fake_run),
            patch.object(
                audio_export, "probe_duration_s", AsyncMock(return_value=60.0)
            ),
            patch.object(Settings, "audio_export_max_bytes", 1000),
            pytest.raises(AudioExportError) as error,
        ):
            await audio_export.compress(b"video")

        assert error.value.code in {"too_large", "too_long"}


@pytest.mark.unit
class TestRoute:
    def _client(self, user_id: str = "user-1") -> TestClient:
        app = FastAPI()
        from fastapi_mongo_base.core.exceptions import BaseHTTPException
        from fastapi_mongo_base.errors.handlers import base_http_exception_handler

        app.add_exception_handler(BaseHTTPException, base_http_exception_handler)
        app.include_router(audio_routes.router)
        app.dependency_overrides[audio_routes.auth] = lambda: SimpleNamespace(
            user_id=user_id, workspace_id="ws-1"
        )
        return TestClient(app)

    def _patches(self, task: object | None, export: object | None = None):
        model = MagicMock()
        model.find_one = AsyncMock(return_value=task)
        return (
            patch.dict(audio_routes._MODELS, {"transcribe": model}),
            patch.object(
                audio_routes.audio_export,
                "export_task_audio",
                AsyncMock(return_value=export),
            ),
        )

    def test_returns_the_export_for_the_owner(self) -> None:
        export = audio_export.AudioExport("http://m/f/1", 8, 10.0, 64, "a.mp3")
        models, exporter = self._patches(_task(), export)
        with models, exporter:
            response = self._client().post(
                "/audio-exports", json={"task_type": "transcribe", "task_uid": "t1"}
            )

        assert response.status_code == 200
        assert response.json()["url"] == "http://m/f/1"

    def test_other_users_task_looks_missing(self) -> None:
        models, exporter = self._patches(_task(user_id="someone-else"))
        with models, exporter:
            response = self._client().post(
                "/audio-exports", json={"task_type": "transcribe", "task_uid": "t1"}
            )

        assert response.status_code == 404

    def test_missing_task_is_404(self) -> None:
        models, exporter = self._patches(None)
        with models, exporter:
            response = self._client().post(
                "/audio-exports", json={"task_type": "transcribe", "task_uid": "nope"}
            )

        assert response.status_code == 404

    @pytest.mark.parametrize(
        ("code", "status"),
        [
            ("rate_limited", 429),
            ("too_long", 422),
            ("source_unavailable", 502),
            ("media_unreadable", 503),
        ],
    )
    def test_export_errors_map_to_http_status(self, code: str, status: int) -> None:
        models, _ = self._patches(_task())
        failing = patch.object(
            audio_routes.audio_export,
            "export_task_audio",
            AsyncMock(side_effect=AudioExportError(code)),
        )
        with models, failing:
            response = self._client().post(
                "/audio-exports", json={"task_type": "transcribe", "task_uid": "t1"}
            )

        assert response.status_code == status

    def test_rejects_unknown_task_type(self) -> None:
        response = self._client().post(
            "/audio-exports", json={"task_type": "ocr", "task_uid": "t1"}
        )

        assert response.status_code == 422

# Unit tests for OpenAI-compat audio routes and downloader/archive helpers.

from __future__ import annotations

import gzip
import json
import zipfile
from decimal import Decimal
from io import BytesIO
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi.responses import Response

from fastapi_mongo_base.core.exceptions import BaseHTTPException

from apps.openai_compat import audio as openai_audio
from apps.openai_compat import services as openai_services
from apps.youtube import services as youtube_services
from utils.downloaders import web as web_downloader
from utils.files import archive_utils


@pytest.mark.unit
class TestYoutubeDuration:
    def test_prefers_microformat_length_seconds(self) -> None:
        item = {
            "microformat": {"playerMicroformatRenderer": {"lengthSeconds": "612"}},
            "tracks": [
                {"transcript": [{"text": "hi", "start": 0, "dur": 2}]},
            ],
        }
        assert youtube_services.video_duration_seconds(
            item, item["tracks"]
        ) == pytest.approx(612.0)

    def test_falls_back_to_cue_end_times(self) -> None:
        tracks = [
            {
                "transcript": [
                    {"text": "a", "start": "10", "dur": "5"},
                    {"text": "b", "start": "100", "duration": "20"},
                ]
            }
        ]
        assert youtube_services.video_duration_seconds({}, tracks) == pytest.approx(
            120.0
        )


@pytest.mark.unit
class TestOpenAICompatServices:
    def test_openai_error_shape(self) -> None:
        err = openai_services.openai_error(400, "bad", "msg")
        assert err.status_code == 400
        assert err.error_code == "bad"

    def test_estimate_chat_cost_uses_model_pricing(self) -> None:
        body = {"model": "codex/gpt-6-luna", "messages": [{"content": "hello"}]}
        cost = openai_services.estimate_chat_cost(body)
        assert cost > 0

    async def test_handle_non_stream_chat_success(self) -> None:
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
            "model": "m",
            "usage": {"prompt_tokens": 1, "completion_tokens": 2, "total_tokens": 3},
        }
        with (
            patch(
                "apps.openai_compat.services.post_chat_completion_unchecked",
                new_callable=AsyncMock,
                return_value=mock_resp,
            ),
            patch(
                "apps.openai_compat.services.finance.check_quota",
                new_callable=AsyncMock,
            ),
            patch(
                "apps.openai_compat.services.finance.meter_cost",
                new_callable=AsyncMock,
            ),
        ):
            result = await openai_services.handle_non_stream_chat(
                {"model": "m", "messages": [{"role": "user", "content": "x"}]},
                user_id="u1",
                model="m",
            )
        assert result.status_code == 200
        assert b"chatcmpl-" in result.body

    async def test_handle_non_stream_chat_insufficient_funds_is_a_clean_402(
        self,
    ) -> None:
        """
        InsufficientFundsError must surface as a real 402, not a 500.

        Regression test: this exception isn't a BaseHTTPException, so
        letting it propagate straight out of finance.check_quota used to
        hit the generic exception handler and return 500 -- callers like
        mirza-bot's CompletionClient specifically check for status 402 to
        detect this case and can't distinguish it from a real server fault.
        """
        from fastapi_mongo_base.core.exceptions import BaseHTTPException

        from utils.billing.finance import _insufficient_funds_error

        with (
            patch(
                "apps.openai_compat.services.finance.check_quota",
                new_callable=AsyncMock,
                side_effect=_insufficient_funds_error("You have only 0 coins"),
            ),
            pytest.raises(BaseHTTPException) as exc_info,
        ):
            await openai_services.handle_non_stream_chat(
                {"model": "m", "messages": [{"role": "user", "content": "x"}]},
                user_id="u1",
                model="m",
            )
        assert exc_info.value.status_code == 402
        assert exc_info.value.error_code == "insufficient_quota"

    async def test_handle_non_stream_chat_openrouter_402_is_distinct(
        self,
    ) -> None:
        from fastapi_mongo_base.core.exceptions import BaseHTTPException

        upstream = MagicMock()
        upstream.status_code = 402
        upstream.json.return_value = {"error": {"message": "Insufficient credits"}}
        upstream.text = "Insufficient credits"

        with (
            patch(
                "apps.openai_compat.services.finance.check_quota_or_error",
                new_callable=AsyncMock,
            ),
            patch(
                "apps.openai_compat.services.post_chat_completion_unchecked",
                new_callable=AsyncMock,
                return_value=upstream,
            ),
            pytest.raises(BaseHTTPException) as exc_info,
        ):
            await openai_services.handle_non_stream_chat(
                {"model": "m", "messages": [{"role": "user", "content": "x"}]},
                user_id="u1",
                model="m",
            )
        assert exc_info.value.status_code == 402
        assert exc_info.value.error_code == "upstream_insufficient_credits"

    async def test_handle_non_stream_chat_context_length_exceeded(self) -> None:
        from fastapi_mongo_base.core.exceptions import BaseHTTPException

        upstream = MagicMock()
        upstream.status_code = 400
        upstream.json.return_value = {
            "error": {
                "message": "This model's maximum context length is 128000 tokens",
                "code": "context_length_exceeded",
            }
        }
        upstream.text = "maximum context length"

        with (
            patch(
                "apps.openai_compat.services.finance.check_quota_or_error",
                new_callable=AsyncMock,
            ),
            patch(
                "apps.openai_compat.services.post_chat_completion_unchecked",
                new_callable=AsyncMock,
                return_value=upstream,
            ),
            pytest.raises(BaseHTTPException) as exc_info,
        ):
            await openai_services.handle_non_stream_chat(
                {"model": "m", "messages": [{"role": "user", "content": "x" * 100}]},
                user_id="u1",
                model="m",
            )
        assert exc_info.value.status_code == 400
        assert exc_info.value.error_code == "context_length_exceeded"

    def test_is_context_length_error_markers(self) -> None:
        assert openai_services.is_context_length_error(
            400, {"error": {"code": "context_length_exceeded"}}
        )
        assert openai_services.is_context_length_error(
            413, "prompt is too long for this model"
        )
        assert not openai_services.is_context_length_error(400, "invalid_request")
        assert not openai_services.is_context_length_error(
            500, "context_length_exceeded"
        )

    async def test_list_models_requires_auth(self, client: httpx.AsyncClient) -> None:
        response = await client.get("/openai/v1/models")
        assert response.status_code in (401, 403)


@pytest.mark.unit
class TestOpenAICompatAudio:
    async def test_create_speech_rejects_missing_input(self) -> None:
        with pytest.raises(Exception) as exc:
            await openai_audio.create_speech({}, user_id="u1")
        assert exc.value.status_code == 400

    async def test_create_speech_proxies_openrouter(self) -> None:
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.content = b"audio-bytes"

        with (
            patch(
                "apps.openai_compat.audio.finance.check_quota_or_error",
                new_callable=AsyncMock,
            ),
            patch.object(openai_audio.Settings, "openrouter_api_key", "test-key"),
            patch.object(
                openai_audio.catalog_api,
                "list_models",
                AsyncMock(
                    return_value={
                        "data": [
                            {
                                "id": "openrouter/openai/tts-1",
                                "capabilities": ["speech"],
                            }
                        ]
                    }
                ),
            ),
            patch(
                "apps.openai_compat.audio.httpx.AsyncClient",
            ) as client_cls,
            patch(
                "apps.openai_compat.audio.finance.meter_cost",
                new_callable=AsyncMock,
            ),
        ):
            client = AsyncMock()
            client.__aenter__.return_value = client
            client.__aexit__.return_value = None
            client.post = AsyncMock(return_value=mock_resp)
            client_cls.return_value = client

            result = await openai_audio.create_speech(
                {
                    "input": "hello",
                    "model": "openrouter/openai/tts-1",
                    "response_format": "mp3",
                },
                user_id="u1",
            )

        assert isinstance(result, Response)
        assert result.body == b"audio-bytes"
        assert result.media_type == "audio/mpeg"

    async def test_create_transcription_requires_content(self) -> None:
        with pytest.raises(Exception) as exc:
            await openai_audio.create_transcription(b"", filename="a.wav", user_id="u1")
        assert exc.value.status_code == 400

    async def test_create_transcription_without_soniox_key(self) -> None:
        with (
            patch.object(openai_audio.Settings, "soniox_api_key", None),
            patch.object(
                openai_audio.catalog_api,
                "list_models",
                AsyncMock(return_value={"data": []}),
            ),
            patch(
                "apps.openai_compat.audio.finance.check_quota",
                new_callable=AsyncMock,
            ),
            pytest.raises(Exception) as exc,
        ):
            await openai_audio.create_transcription(
                b"abc", filename="a.wav", user_id="u1"
            )
        assert exc.value.status_code == 503


@pytest.mark.unit
class TestOpenAICompatRoutes:
    async def test_audio_speech_route_invalid_json(
        self, client: httpx.AsyncClient
    ) -> None:
        response = await client.post(
            "/openai/v1/audio/speech",
            content=b"{bad",
            headers={"Content-Type": "application/json", "x-api-key": "test"},
        )
        assert response.status_code in (400, 401, 403, 422)

    async def test_audio_transcriptions_route_without_auth(
        self, client: httpx.AsyncClient
    ) -> None:
        response = await client.post(
            "/openai/v1/audio/transcriptions",
            files={"file": ("a.wav", b"abc", "audio/wav")},
        )
        assert response.status_code in (401, 403)


@pytest.mark.unit
class TestWebDownloader:
    async def test_download_bytes_follows_redirect(self) -> None:
        first_req = httpx.Request("GET", "https://example.com/start")
        second_req = httpx.Request("GET", "https://example.com/final")
        first = httpx.Response(
            302,
            headers={"location": "https://example.com/final"},
            request=first_req,
        )
        second = httpx.Response(200, content=b"payload", request=second_req)

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(side_effect=[first, second])
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=None)

        with (
            patch("utils.downloaders.web.assert_safe_url"),
            patch("utils.downloaders.web.is_gdrive_url", return_value=False),
            patch(
                "utils.downloaders.web.httpx.AsyncClient",
                return_value=mock_client,
            ),
        ):
            buf = await web_downloader.download_bytes("https://example.com/start")

        assert buf.read() == b"payload"

    async def test_download_bytes_retries_503_and_incomplete_body(self) -> None:
        req = httpx.Request("GET", "https://media.example/file.pdf")
        unavailable = httpx.Response(
            503,
            headers={"retry-after": "0"},
            request=req,
        )
        truncated = httpx.Response(
            200,
            headers={"content-length": "10"},
            content=b"short",
            request=req,
        )
        complete = httpx.Response(
            200,
            headers={"content-length": "10"},
            content=b"0123456789",
            request=req,
        )

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(side_effect=[unavailable, truncated, complete])
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=None)

        with (
            patch("utils.downloaders.web.assert_safe_url"),
            patch("utils.downloaders.web.is_gdrive_url", return_value=False),
            patch(
                "utils.downloaders.web.httpx.AsyncClient",
                return_value=mock_client,
            ),
            patch("utils.downloaders.web.asyncio.sleep", new=AsyncMock()),
        ):
            buf = await web_downloader.download_bytes("https://media.example/file.pdf")

        assert buf.read() == b"0123456789"
        assert mock_client.get.await_count == 3

    async def test_download_bytes_waits_for_media_still_writing(self) -> None:
        """503 without Retry-After: 23 s of patience, not 3 s (file was being stored)."""
        req = httpx.Request("GET", "https://media.example/dictation.wav")
        unavailable = httpx.Response(503, request=req)
        complete = httpx.Response(
            200, headers={"content-length": "4"}, content=b"RIFF", request=req
        )
        mock_client = AsyncMock()
        mock_client.get = AsyncMock(side_effect=[unavailable] * 5 + [complete])
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=None)
        sleep = AsyncMock()
        with (
            patch("utils.downloaders.web.assert_safe_url"),
            patch("utils.downloaders.web.is_gdrive_url", return_value=False),
            patch("utils.downloaders.web.httpx.AsyncClient", return_value=mock_client),
            patch("utils.downloaders.web.asyncio.sleep", new=sleep),
        ):
            buf = await web_downloader.download_bytes(
                "https://media.example/dictation.wav"
            )
        assert buf.read() == b"RIFF"
        assert [c.args[0] for c in sleep.await_args_list] == [1, 2, 4, 8, 8]

    async def test_download_bytes_waits_out_a_slow_storage_write(self) -> None:
        """
        Production evidence 2026-12-03 (AI-TOOLKIT-33): media answered 503
        storage_not_ready (Retry-After: 1) while a voice note's storage write
        took 5.3s. The old loop slept 1+1+1 = 3s and failed the dictation.
        """
        req = httpx.Request("GET", "https://media.example/dictation.wav")
        clock = {"now": 0.0}
        write_done_at = 5.4

        async def media_get(_url: str) -> httpx.Response:
            if clock["now"] < write_done_at:
                return httpx.Response(
                    503,
                    headers={"retry-after": "1", "cache-control": "no-store"},
                    json={"error_code": "storage_not_ready"},
                    request=req,
                )
            return httpx.Response(
                200,
                headers={"content-length": "2"},
                content=b"ok",
                request=req,
            )

        async def advance_clock(seconds: float) -> None:
            clock["now"] += seconds

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(side_effect=media_get)
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=None)

        with (
            patch("utils.downloaders.web.assert_safe_url"),
            patch("utils.downloaders.web.is_gdrive_url", return_value=False),
            patch(
                "utils.downloaders.web.httpx.AsyncClient",
                return_value=mock_client,
            ),
            patch("utils.downloaders.web.asyncio.sleep", side_effect=advance_clock),
        ):
            buf = await web_downloader.download_bytes(
                "https://media.example/dictation.wav"
            )

        assert buf.read() == b"ok"

    async def test_download_bytes_gives_up_on_a_media_that_stays_503(self) -> None:
        req = httpx.Request("GET", "https://media.example/dictation.wav")
        mock_client = AsyncMock()
        mock_client.get = AsyncMock(
            side_effect=[httpx.Response(503, request=req) for _ in range(6)]
        )
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=None)
        with (
            patch("utils.downloaders.web.assert_safe_url"),
            patch("utils.downloaders.web.is_gdrive_url", return_value=False),
            patch("utils.downloaders.web.httpx.AsyncClient", return_value=mock_client),
            patch("utils.downloaders.web.asyncio.sleep", new=AsyncMock()),
            pytest.raises(httpx.HTTPStatusError),
        ):
            await web_downloader.download_bytes("https://media.example/dictation.wav")
        assert mock_client.get.await_count == 6

    async def test_download_bytes_ignores_odd_retry_after(self) -> None:
        req = httpx.Request("GET", "https://media.example/dictation.wav")
        odd = httpx.Response(503, headers=[(b"retry-after", "²".encode("latin-1"))], request=req)
        complete = httpx.Response(
            200, headers={"content-length": "4"}, content=b"RIFF", request=req
        )
        mock_client = AsyncMock()
        mock_client.get = AsyncMock(side_effect=[odd, complete])
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=None)
        sleep = AsyncMock()
        with (
            patch("utils.downloaders.web.assert_safe_url"),
            patch("utils.downloaders.web.is_gdrive_url", return_value=False),
            patch("utils.downloaders.web.httpx.AsyncClient", return_value=mock_client),
            patch("utils.downloaders.web.asyncio.sleep", new=sleep),
        ):
            buf = await web_downloader.download_bytes(
                "https://media.example/dictation.wav"
            )
        assert buf.read() == b"RIFF"
        assert [c.args[0] for c in sleep.await_args_list] == [1]

    async def test_download_bytes_retries_remote_protocol_error(self) -> None:
        req = httpx.Request("GET", "https://media.example/file.pdf")
        broken = httpx.Response(200, request=req)
        complete = httpx.Response(200, content=b"ok", request=req)

        async def aread_side_effect() -> None:
            if aread_side_effect.calls == 0:
                aread_side_effect.calls += 1
                raise httpx.RemoteProtocolError("peer closed connection")
            broken.content = b"ok"

        aread_side_effect.calls = 0
        broken.aread = aread_side_effect

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(side_effect=[broken, complete])
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=None)

        with (
            patch("utils.downloaders.web.assert_safe_url"),
            patch("utils.downloaders.web.is_gdrive_url", return_value=False),
            patch(
                "utils.downloaders.web.httpx.AsyncClient",
                return_value=mock_client,
            ),
            patch("utils.downloaders.web.asyncio.sleep", new=AsyncMock()),
        ):
            buf = await web_downloader.download_bytes("https://media.example/file.pdf")

        assert buf.read() == b"ok"
        assert mock_client.get.await_count == 2

    async def test_download_bytes_retries_404_until_media_ready(self) -> None:
        """Regression: media GET 404s briefly while upload storage catches up."""
        req = httpx.Request("GET", "https://media.example/file.pdf")
        missing = httpx.Response(404, request=req)
        ready = httpx.Response(
            200,
            headers={"content-length": "2"},
            content=b"ok",
            request=req,
        )

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(side_effect=[missing, missing, ready])
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=None)

        with (
            patch("utils.downloaders.web.assert_safe_url"),
            patch("utils.downloaders.web.is_gdrive_url", return_value=False),
            patch(
                "utils.downloaders.web.httpx.AsyncClient",
                return_value=mock_client,
            ),
            patch("utils.downloaders.web.asyncio.sleep", new=AsyncMock()),
        ):
            buf = await web_downloader.download_bytes("https://media.example/file.pdf")

        assert buf.read() == b"ok"
        assert mock_client.get.await_count == 3

    async def test_download_bytes_keeps_retrying_404_past_old_window(self) -> None:
        """
        Production evidence 2026-09-29: media object stayed 404 for >8s.

        The old 4-fetch window (sleeps 1+2+4 = 7s) gave up before the object
        appeared; the retry schedule must keep polling for ~90s.
        """
        req = httpx.Request("GET", "https://media.example/file.pdf")
        missing = httpx.Response(404, request=req)
        ready = httpx.Response(
            200,
            headers={"content-length": "2"},
            content=b"ok",
            request=req,
        )

        mock_client = AsyncMock()
        mock_client.get = AsyncMock(side_effect=[missing] * 5 + [ready])
        mock_client.__aenter__ = AsyncMock(return_value=mock_client)
        mock_client.__aexit__ = AsyncMock(return_value=None)

        sleeps: list[float] = []

        async def record_sleep(seconds: float) -> None:
            sleeps.append(seconds)

        with (
            patch("utils.downloaders.web.assert_safe_url"),
            patch("utils.downloaders.web.is_gdrive_url", return_value=False),
            patch(
                "utils.downloaders.web.httpx.AsyncClient",
                return_value=mock_client,
            ),
            patch("utils.downloaders.web.asyncio.sleep", side_effect=record_sleep),
        ):
            buf = await web_downloader.download_bytes("https://media.example/file.pdf")

        assert buf.read() == b"ok"
        assert mock_client.get.await_count == 6
        assert sleeps == [1, 2, 4, 8, 15.0]

    async def test_fetch_with_404_retries_window_at_least_90s(self) -> None:
        """The total 404 retry window must cover ~90s of storage lag."""
        total = sum(
            min(2**attempt, web_downloader._404_RETRY_MAX_SLEEP_SECONDS)
            for attempt in range(web_downloader._404_RETRY_ATTEMPTS)
        )
        assert total >= 90


@pytest.mark.unit
class TestArchiveUtilsExtended:
    def test_extract_zip_roundtrip(self, tmp_path) -> None:
        buf = BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("nested/a.txt", b"hello")
        buf.seek(0)
        result = archive_utils.extract_archive(buf, "application/zip")
        assert result is not None
        temp_dir, paths = result
        assert any(p.name == "a.txt" for p in paths)
        assert (temp_dir / "nested" / "a.txt").read_bytes() == b"hello"

    def test_extract_gzip(self) -> None:
        payload = gzip.compress(b"plain")
        buf = BytesIO(payload)
        result = archive_utils.extract_archive(buf, "application/gzip")
        assert result is not None
        _, paths = result
        assert paths[0].read_bytes() == b"plain"

    def test_compress_directory_to_zip(self, tmp_path) -> None:
        sample = tmp_path / "a.txt"
        sample.write_text("x", encoding="utf-8")
        out = archive_utils.compress_directory_to_zip(tmp_path)
        with zipfile.ZipFile(out) as zf:
            assert "a.txt" in zf.namelist()


@pytest.mark.unit
class TestYoutubeServices:
    async def test_youtube_oembed_title(self) -> None:
        response = MagicMock()
        response.json.return_value = {"title": "Resolved title"}
        response.raise_for_status = MagicMock()
        client = AsyncMock()
        client.__aenter__.return_value = client
        client.__aexit__.return_value = None
        client.get = AsyncMock(return_value=response)

        with patch("apps.youtube.services.httpx.AsyncClient", return_value=client):
            title = await youtube_services._youtube_oembed_title("abc123")

        assert title == "Resolved title"
        assert client.get.await_args.kwargs["params"]["format"] == "json"

    async def test_process_youtube_missing_api_key(self) -> None:
        task = MagicMock()
        task.video_id = "abc123"
        task.user_id = "u1"
        task.update_and_emit = AsyncMock(return_value=task)

        with patch.object(
            youtube_services.Settings, "youtube_transcript_api_key", None
        ):
            result = await youtube_services.process_youtube(task)

        task.update_and_emit.assert_awaited_once()
        assert result is task

    async def test_process_youtube_success(self) -> None:
        task = MagicMock()
        task.video_id = "https://youtu.be/abc123"
        task.user_id = "u1"
        task.update_and_emit = AsyncMock(return_value=task)

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = [
            {
                "title": "A useful video title",
                "tracks": [
                    {
                        "transcript": [
                            {"text": "hello", "start": "0", "dur": "1.5"},
                            {"text": "world", "start": "1.5", "dur": "2.0"},
                        ]
                    }
                ],
            }
        ]
        mock_response.raise_for_status = MagicMock()

        with (
            patch.object(
                youtube_services.Settings, "youtube_transcript_api_key", "key"
            ),
            patch(
                "apps.youtube.services.httpx.AsyncClient",
            ) as client_cls,
            patch(
                "apps.youtube.services.finance.estimate_youtube_cost",
                return_value=1.0,
            ),
            patch(
                "apps.youtube.services.finance.meter_cost",
                new_callable=AsyncMock,
                return_value=MagicMock(amount=1.0, uid="usage-1"),
            ),
        ):
            client = AsyncMock()
            client.__aenter__.return_value = client
            client.__aexit__.return_value = None
            client.post = AsyncMock(return_value=mock_response)
            client_cls.return_value = client

            result = await youtube_services.process_youtube(task)

        assert result is task
        task.update_and_emit.assert_awaited()
        assert (
            task.update_and_emit.await_args.kwargs["task_status"].value == "completed"
        )
        assert task.update_and_emit.await_args.kwargs["provider_meta"]["title"] == (
            "A useful video title"
        )
        assert task.update_and_emit.await_args.kwargs["provider_meta"]["usage"][
            "audio_duration_seconds"
        ] == pytest.approx(3.5)
        cues = task.update_and_emit.await_args.kwargs["subtitle_cues"]
        assert [(c.start_ms, c.end_ms, c.text) for c in cues] == [
            (0, 1500, "hello"),
            (1500, 3500, "world"),
        ]

    async def test_process_youtube_insufficient_quota_skips_the_request(self) -> None:
        """Regression check: no pre-flight quota check used to exist at all."""
        task = MagicMock()
        task.video_id = "https://youtu.be/abc123"
        task.user_id = "u1"
        task.update_and_emit = AsyncMock(return_value=task)

        with (
            patch.object(
                youtube_services.Settings, "youtube_transcript_api_key", "key"
            ),
            patch(
                "apps.youtube.services.finance.check_quota",
                new_callable=AsyncMock,
                return_value=Decimal("0"),
            ),
            patch(
                "apps.youtube.services.httpx.AsyncClient",
            ) as client_cls,
        ):
            result = await youtube_services.process_youtube(task)

        client_cls.assert_not_called()
        assert result is task
        kwargs = task.update_and_emit.await_args.kwargs
        assert kwargs["task_status"].value == "error"
        assert kwargs["result"] == "insufficient_quota"

    async def test_process_youtube_metering_failure_still_delivers_transcript(
        self,
    ) -> None:
        """
        Regression check.

        meter_cost failing used to propagate uncaught and discard an
        already-fetched transcript.
        """
        task = MagicMock()
        task.video_id = "https://youtu.be/abc123"
        task.user_id = "u1"
        task.update_and_emit = AsyncMock(return_value=task)

        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = [
            {
                "title": "A useful video title",
                "tracks": [
                    {
                        "transcript": [
                            {"text": "hello", "start": "0", "dur": "1.5"},
                            {"text": "world", "start": "1.5", "dur": "2.0"},
                        ]
                    }
                ],
            }
        ]
        mock_response.raise_for_status = MagicMock()

        with (
            patch.object(
                youtube_services.Settings, "youtube_transcript_api_key", "key"
            ),
            patch(
                "apps.youtube.services.httpx.AsyncClient",
            ) as client_cls,
            patch(
                "apps.youtube.services.finance.estimate_youtube_cost",
                return_value=1.0,
            ),
            patch(
                "apps.youtube.services.finance.meter_cost",
                new_callable=AsyncMock,
                side_effect=RuntimeError("billing service unreachable"),
            ),
        ):
            client = AsyncMock()
            client.__aenter__.return_value = client
            client.__aexit__.return_value = None
            client.post = AsyncMock(return_value=mock_response)
            client_cls.return_value = client

            await youtube_services.process_youtube(task)

        kwargs = task.update_and_emit.await_args.kwargs
        assert kwargs["task_status"].value == "completed"
        assert kwargs["result"] == "hello world"
        assert kwargs["usage_id"] is None


_GRACE_BODY = {"model": "m", "messages": [{"role": "user", "content": "x"}]}
_GRACE_FREE_JSON = {
    "model": "google/gemma-4-31b-it:free",
    "choices": [{"message": {"content": "سلام"}}],
}


@pytest.mark.unit
class TestOpenAICompatGraceTier:
    """Unfunded chat answers on the free model and carries grace markers."""

    def _patches(self, *, fallback: bool = True):
        return (
            patch(
                "apps.openai_compat.services.free_engine.should_fallback",
                AsyncMock(return_value=fallback),
            ),
            patch(
                "apps.openai_compat.services.free_engine.complete",
                AsyncMock(return_value=_GRACE_FREE_JSON),
            ),
            patch(
                "apps.openai_compat.services.finance.meter_cost",
                new_callable=AsyncMock,
            ),
        )

    async def test_non_stream_has_json_fields_and_headers(self) -> None:
        from urllib.parse import unquote

        p1, p2, p3 = self._patches()
        with p1, p2, p3 as meter:
            result = await openai_services.handle_non_stream_chat(
                _GRACE_BODY, user_id="u1", model="m"
            )
        data = json.loads(result.body)
        assert data["is_free_fallback"] is True
        assert data["fallback_tier"] == "grace"
        assert data["fallback_notice"]
        assert data["choices"][0]["message"]["content"] == "سلام"
        assert result.headers["x-mirza-fallback-tier"] == "grace"
        assert result.headers["x-mirza-free-fallback"] == "true"
        assert (
            unquote(result.headers["x-mirza-fallback-notice"])
            == (data["fallback_notice"])
        )
        meter.assert_not_called()

    async def test_stream_has_markers_and_done(self) -> None:
        p1, p2, p3 = self._patches()
        with p1, p2, p3:
            result = await openai_services.handle_stream_chat(_GRACE_BODY, user_id="u1")
            raw = b"".join([c async for c in result.body_iterator]).decode()
        assert result.headers["x-mirza-fallback-tier"] == "grace"
        assert "سلام" in raw
        assert '"fallback_tier": "grace"' in raw
        assert raw.endswith("data: [DONE]\n\n")

    async def test_failed_free_models_still_ask_for_a_top_up(self) -> None:
        p1, _, p3 = self._patches()
        with (
            p1,
            p3,
            patch(
                "apps.openai_compat.services.free_engine.complete",
                AsyncMock(side_effect=RuntimeError("free models exhausted")),
            ),
            patch(
                "apps.openai_compat.services.finance.check_quota_or_error",
                AsyncMock(side_effect=PermissionError("insufficient_quota")),
            ),
            pytest.raises(PermissionError),
        ):
            await openai_services.handle_non_stream_chat(
                _GRACE_BODY, user_id="u1", model="m"
            )

    async def test_client_that_asks_first_gets_free_available(self) -> None:
        p1, p2, p3 = self._patches()
        with p1, p2 as engine, p3, pytest.raises(BaseHTTPException) as exc:
            await openai_services.handle_non_stream_chat(
                _GRACE_BODY, user_id="u1", model="m", ask_before_free=True
            )
        assert exc.value.error_code == "insufficient_quota_free_available"
        engine.assert_not_called()

    async def test_paid_reply_has_no_markers(self) -> None:
        mock_resp = MagicMock(status_code=200)
        mock_resp.json.return_value = {
            "choices": [{"message": {"content": "hi"}}],
            "usage": {},
        }
        p1, p2, p3 = self._patches(fallback=False)
        with (
            p1,
            p2,
            p3,
            patch(
                "apps.openai_compat.services.finance.check_quota",
                new_callable=AsyncMock,
            ),
            patch(
                "apps.openai_compat.services.post_chat_completion_unchecked",
                new_callable=AsyncMock,
                return_value=mock_resp,
            ),
        ):
            result = await openai_services.handle_non_stream_chat(
                _GRACE_BODY, user_id="u1", model="m"
            )
        assert "is_free_fallback" not in json.loads(result.body)
        assert "x-mirza-fallback-tier" not in result.headers

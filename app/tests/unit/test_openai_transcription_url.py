"""POST /v1/audio/transcriptions accepts a public `url` instead of `file`."""

from __future__ import annotations

from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi_mongo_base.core.exceptions import BaseHTTPException

from apps.openai_compat import routes as oc

URL = "https://s3.example.ir/bucket/373/call-20261107-171637.mp3?sig=abc"


def _request() -> MagicMock:
    req = MagicMock()
    req.headers = {}
    return req


def _user() -> SimpleNamespace:
    return SimpleNamespace(uid="u1", user_id="u1", workspace_id=None)


async def _call(*, file=None, url=None):
    return await oc.audio_transcriptions(
        _request(),
        _user(),
        file,
        model="mirza-stt",
        language="fa",
        response_format="json",
        on_behalf_user_id=None,
        on_behalf_workspace_id=None,
        url=url,
    )


@pytest.mark.unit
class TestTranscriptionFromUrl:
    async def test_url_is_downloaded_and_transcribed(self) -> None:
        with (
            patch.object(
                oc, "download_bytes", AsyncMock(return_value=BytesIO(b"mp3-bytes"))
            ) as download,
            patch.object(
                oc.audio_api,
                "create_transcription",
                AsyncMock(return_value={"text": "سلام"}),
            ) as transcribe,
        ):
            result = await _call(url=URL)

        assert result == {"text": "سلام"}
        download.assert_awaited_once_with(URL)
        args, kwargs = transcribe.await_args
        assert args[0] == b"mp3-bytes"
        assert kwargs["filename"] == "call-20261107-171637.mp3"
        assert kwargs["language"] == "fa"

    async def test_file_still_works(self) -> None:
        upload = MagicMock()
        upload.read = AsyncMock(return_value=b"wav")
        upload.filename = "a.wav"
        with (
            patch.object(oc, "download_bytes", AsyncMock()) as download,
            patch.object(
                oc.audio_api,
                "create_transcription",
                AsyncMock(return_value={"text": "hi"}),
            ),
        ):
            assert await _call(file=upload) == {"text": "hi"}
        download.assert_not_awaited()

    async def test_neither_file_nor_url_is_a_clear_400(self) -> None:
        with pytest.raises(BaseHTTPException) as err:
            await _call()
        assert err.value.status_code == 400
        assert "url" in str(err.value.detail) or "url" in str(err.value.message)

    async def test_both_file_and_url_is_rejected(self) -> None:
        upload = MagicMock()
        upload.read = AsyncMock(return_value=b"wav")
        upload.filename = "a.wav"
        with pytest.raises(BaseHTTPException) as err:
            await _call(file=upload, url=URL)
        assert err.value.status_code == 400

    @pytest.mark.parametrize(
        "failure",
        [
            ValueError("URL resolves to a private address"),
            httpx.HTTPStatusError(
                "404",
                request=httpx.Request("GET", URL),
                response=httpx.Response(404, request=httpx.Request("GET", URL)),
            ),
            httpx.ConnectTimeout("timeout"),
        ],
    )
    async def test_unreachable_or_unsafe_url_is_a_400(self, failure: Exception) -> None:
        with (
            patch.object(oc, "download_bytes", AsyncMock(side_effect=failure)),
            patch.object(oc.audio_api, "create_transcription", AsyncMock()) as tr,
            pytest.raises(BaseHTTPException) as err,
        ):
            await _call(url=URL)
        assert err.value.status_code == 400
        tr.assert_not_awaited()

    async def test_non_http_url_is_rejected_without_download(self) -> None:
        with (
            patch.object(oc, "download_bytes", AsyncMock()) as download,
            pytest.raises(BaseHTTPException) as err,
        ):
            await _call(url="file:///etc/passwd")
        assert err.value.status_code == 400
        download.assert_not_awaited()

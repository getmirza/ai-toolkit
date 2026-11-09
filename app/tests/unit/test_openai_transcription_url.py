"""
The instant transcription endpoint also takes a public link instead of an upload.

A customer sent the link three ways (``url`` form field, the link as the ``file``
field, and a JSON body); all three got 422. Each must now download the link and
transcribe it exactly like an upload.
"""

from __future__ import annotations

from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from apps.openai_compat import routes
from utils.downloaders.url_safety import UnsafeUrlError

LINK = "https://s3.example.ir/bucket/call-20261107.mp3"


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[routes.auth] = lambda: SimpleNamespace(workspace_id="w1")
    with (
        patch.object(routes, "require_user_id", return_value="u1"),
        patch.object(
            routes,
            "resolve_on_behalf_ids",
            side_effect=lambda request, user_id, workspace_id, **_: (
                user_id,
                workspace_id,
            ),
        ),
    ):
        yield TestClient(app)


def _post(client: TestClient, **kwargs):
    return client.post(
        "/openai/v1/audio/transcriptions", headers={"x-api-key": "k"}, **kwargs
    )


@pytest.mark.unit
@pytest.mark.parametrize(
    "request_kwargs",
    [
        {"data": {"model": "m", "language": "fa", "url": LINK}},
        {"data": {"model": "m", "language": "fa", "file_url": LINK}},
        {
            "files": {
                "model": (None, "m"),
                "language": (None, "fa"),
                "file": (None, LINK),
            }
        },
        {"json": {"model": "m", "language": "fa", "url": LINK}},
        {"json": {"model": "m", "language": "fa", "file_url": LINK}},
    ],
    ids=[
        "form-url",
        "form-file_url",
        "file-field-is-link",
        "json-url",
        "json-file_url",
    ],
)
def test_link_is_downloaded_and_transcribed(client, request_kwargs) -> None:
    with (
        patch.object(
            routes.web_downloader,
            "download_bytes",
            AsyncMock(return_value=BytesIO(b"mp3")),
        ) as download,
        patch.object(
            routes.audio_api,
            "create_transcription",
            AsyncMock(return_value={"text": "سلام"}),
        ) as transcribe,
    ):
        response = _post(client, **request_kwargs)

    assert response.status_code == 200, response.text
    assert response.json() == {"text": "سلام"}
    download.assert_awaited_once_with(LINK)
    assert transcribe.await_args.args == (b"mp3",)
    kwargs = transcribe.await_args.kwargs
    assert kwargs["filename"] == "call-20261107.mp3"
    assert (kwargs["model"], kwargs["language"], kwargs["user_id"]) == ("m", "fa", "u1")


@pytest.mark.unit
def test_upload_still_works_and_does_not_download(client) -> None:
    with (
        patch.object(routes.web_downloader, "download_bytes", AsyncMock()) as download,
        patch.object(
            routes.audio_api,
            "create_transcription",
            AsyncMock(return_value={"text": "ok"}),
        ) as transcribe,
    ):
        response = _post(
            client, data={"model": "m"}, files={"file": ("a.wav", b"wav", "audio/wav")}
        )

    assert response.status_code == 200, response.text
    download.assert_not_awaited()
    assert transcribe.await_args.args == (b"wav",)
    assert transcribe.await_args.kwargs["filename"] == "a.wav"


@pytest.mark.unit
def test_neither_file_nor_link_is_a_clear_400(client) -> None:
    response = _post(client, data={"model": "m"})
    assert response.status_code == 400
    assert "url" in response.text and "file" in response.text


@pytest.mark.unit
def test_unsafe_link_is_rejected_without_transcribing(client) -> None:
    with (
        patch.object(
            routes.web_downloader,
            "download_bytes",
            AsyncMock(side_effect=UnsafeUrlError("Unable to resolve host")),
        ),
        patch.object(
            routes.audio_api, "create_transcription", AsyncMock()
        ) as transcribe,
    ):
        response = _post(client, data={"url": "http://169.254.169.254/latest"})

    assert response.status_code == 400
    transcribe.assert_not_awaited()


@pytest.mark.unit
def test_unreachable_link_is_a_400_that_names_the_problem(client) -> None:
    import httpx

    with (
        patch.object(
            routes.web_downloader,
            "download_bytes",
            AsyncMock(side_effect=httpx.ConnectTimeout("timed out")),
        ),
        patch.object(
            routes.audio_api, "create_transcription", AsyncMock()
        ) as transcribe,
    ):
        response = _post(client, data={"url": LINK})

    assert response.status_code == 400
    assert "download" in response.text.lower()
    transcribe.assert_not_awaited()

"""
Audio on our own Media is read through Media, not the public downloader.

Source: 2026-10-31 GlitchTip AI-TOOLKIT-I/T. A bot upload has
``file_url=http://media:8000/...``; the SSRF-safe downloader refuses that
private address, so the diarizer got no audio and the user got no speakers.
"""

from unittest.mock import AsyncMock, patch

import pytest

from apps.transcribe import schemas
from apps.transcribe.models import TranscribeTask
from server.config import Settings

pytestmark = pytest.mark.unit

INTERNAL = "http://media:8000/api/media/v1"


@pytest.fixture(autouse=True)
def _media_base() -> object:
    with patch.object(Settings, "media_base_url", INTERNAL):
        yield


def _task(url: str) -> TranscribeTask:
    return TranscribeTask.model_construct(file_url=url)


async def test_internal_media_file_is_read_through_media() -> None:
    url = f"{INTERNAL}/f/01a192d9-c3aa/voice.ogg"
    media_read = AsyncMock(return_value=b"OGG")
    public = AsyncMock(side_effect=AssertionError("public downloader used"))
    with (
        patch.object(schemas, "download_by_storage_uri", media_read),
        patch.object(schemas, "download_bytes", public),
    ):
        content = await _task(url).file_content()

    assert content.getvalue() == b"OGG"
    media_read.assert_awaited_once_with("media:01a192d9-c3aa")


@pytest.mark.parametrize(
    "url",
    [
        "https://example.com/a.mp3",
        # Public Media links keep the downloader's longer fresh-upload retries.
        "https://getmirza.ir/api/media/v1/f/01a192d9-c3aa/voice.ogg",
    ],
)
async def test_other_urls_still_use_the_safe_downloader(url: str) -> None:
    from io import BytesIO

    media_read = AsyncMock(side_effect=AssertionError("media used"))
    public = AsyncMock(return_value=BytesIO(b"MP3"))
    with (
        patch.object(schemas, "download_by_storage_uri", media_read),
        patch.object(schemas, "download_bytes", public),
    ):
        content = await _task(url).file_content()

    assert content.getvalue() == b"MP3"
    public.assert_awaited_once_with(url)


def test_a_path_escape_is_not_our_file() -> None:
    from utils.integrations.media import internal_media_file_uid

    assert internal_media_file_uid(f"{INTERNAL}/f/../admin") is None
    assert internal_media_file_uid("https://example.com/api/media/v1/f/x") is None

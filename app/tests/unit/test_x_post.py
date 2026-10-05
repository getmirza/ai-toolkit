"""Unit tests for reading public X posts as Markdown."""

from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi_mongo_base.tasks import TaskStatusEnum

from apps.transcribe import services
from apps.transcribe.x_post import (
    XPost,
    XPostUnavailableError,
    article_markdown,
    post_from_payload,
    x_status_id,
)

_ARTICLE = {
    "title": "Harness Engineering",
    "content": {
        "blocks": [
            {"type": "unstyled", "text": "Intro line.", "inlineStyleRanges": []},
            {"type": "header-one", "text": "Context", "inlineStyleRanges": []},
            {
                "type": "unstyled",
                "text": "That is the harness.",
                "inlineStyleRanges": [{"offset": 12, "length": 7, "style": "Bold"}],
            },
            {"type": "blockquote", "text": "Quoted.", "inlineStyleRanges": []},
            {"type": "atomic", "text": " ", "entityRanges": [{"key": 0}]},
            {"type": "atomic", "text": " ", "entityRanges": [{"key": 1}]},
            {"type": "atomic", "text": " ", "entityRanges": [{"key": 2}]},
            {"type": "unstyled", "text": "   ", "inlineStyleRanges": []},
        ],
        "entityMap": [
            {
                "key": "0",
                "value": {"type": "MARKDOWN", "data": {"markdown": "```\nx\n```"}},
            },
            {"key": "1", "value": {"type": "DIVIDER", "data": {}}},
            {"key": "2", "value": {"type": "MEDIA", "data": {"mediaItems": []}}},
        ],
    },
}


def _tweet(**overrides: object) -> dict:
    data: dict[str, object] = {
        "url": "https://x.com/someone/status/1",
        "text": "Plain post text https://t.co/x",
        "author": {"name": "Some One", "screen_name": "someone"},
    }
    data.update(overrides)
    return data


@pytest.mark.unit
class TestXPostParsing:
    def test_status_id(self) -> None:
        assert x_status_id("https://x.com/a/status/2104192305146032271?s=20") == (
            "2104192305146032271"
        )
        assert x_status_id("https://x.com/a") is None

    def test_article_to_markdown(self) -> None:
        markdown = article_markdown(_ARTICLE)

        assert markdown.startswith("# Harness Engineering\n\nIntro line.")
        assert "## Context" in markdown
        assert "That is the **harness**." in markdown
        assert "> Quoted." in markdown
        assert "```\nx\n```" in markdown
        assert "\n\n---" in markdown

    def test_article_post_uses_article_title(self) -> None:
        post = post_from_payload(_tweet(article=_ARTICLE))

        assert post.title == "Harness Engineering"
        assert post.has_video is False
        assert post.markdown.endswith(
            "Some One (@someone) — https://x.com/someone/status/1"
        )

    def test_plain_post_title_skips_links(self) -> None:
        post = post_from_payload(_tweet())

        assert post.title == "Plain post text"
        assert post.markdown.startswith("Plain post text")

    def test_video_post_is_flagged(self) -> None:
        post = post_from_payload(_tweet(media={"all": [{"type": "video"}]}))

        assert post.has_video is True

    def test_empty_post_raises(self) -> None:
        with pytest.raises(XPostUnavailableError):
            post_from_payload(_tweet(text=""))


def _task() -> MagicMock:
    task = MagicMock()
    task.uid = "task-1"
    task.user_id = "user-1"
    task.workspace_id = "ws-1"
    task.provider = "soniox"
    task.audio_duration = 0
    task.file_url = "https://x.com/someone/status/1"
    task.update_and_emit = AsyncMock()
    return task


@pytest.mark.unit
class TestXPostTranscribeRouting:
    @pytest.fixture(autouse=True)
    def _billing(self):
        usage = MagicMock(amount=1.0, uid="usage-1")
        with (
            patch.object(
                services.finance, "check_quota", new=AsyncMock(return_value=99)
            ),
            patch.object(
                services.finance, "meter_cost", new=AsyncMock(return_value=usage)
            ),
            patch.object(services.conditions, "get_conditions") as conditions,
        ):
            conditions.return_value.release_condition = AsyncMock()
            yield

    async def test_text_post_completes_without_audio(self) -> None:
        post = XPost(title="Title", markdown="Body", has_video=False)
        task = _task()
        with (
            patch.object(services, "fetch_x_post", new=AsyncMock(return_value=post)),
            patch.object(services, "download_x_audio", new=AsyncMock()) as audio,
        ):
            out = await services.process_transcribe(task)

        audio.assert_not_awaited()
        assert out.task_status == TaskStatusEnum.completed
        assert out.result == "Body"
        assert out.provider_meta["title"] == "Title"

    async def test_video_post_falls_back_to_text(self) -> None:
        from apps.transcribe.x_media import XMediaDownloadError

        post = XPost(title="Title", markdown="Body", has_video=True)
        task = _task()
        with (
            patch.object(services, "fetch_x_post", new=AsyncMock(return_value=post)),
            patch.object(
                services,
                "download_x_audio",
                new=AsyncMock(side_effect=XMediaDownloadError("recovery_exhausted")),
            ),
        ):
            out = await services.process_transcribe(task)

        assert out.task_status == TaskStatusEnum.completed
        assert out.result == "Body"

    async def test_unreadable_post_keeps_audio_error(self) -> None:
        from apps.transcribe.x_media import XMediaDownloadError

        task = _task()
        with (
            patch.object(
                services,
                "fetch_x_post",
                new=AsyncMock(side_effect=XPostUnavailableError("post_not_found")),
            ),
            patch.object(
                services,
                "download_x_audio",
                new=AsyncMock(side_effect=XMediaDownloadError("recovery_exhausted")),
            ),
            patch.object(
                services, "save_error", new=AsyncMock(return_value=task)
            ) as err,
        ):
            await services.process_transcribe(task)

        err.assert_awaited_once_with(task, "x_video_unavailable:recovery_exhausted")

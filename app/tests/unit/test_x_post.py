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
    with_photo_sections,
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

    def test_photo_post_extracts_photos_and_keeps_has_video_false(self) -> None:
        photo_url = "https://pbs.twimg.com/media/HXWNgXYXwAAww7v.jpg?name=orig"
        post = post_from_payload(
            _tweet(
                media={
                    "all": [{"type": "photo", "url": photo_url, "altText": "Chart"}],
                    "photos": [{"type": "photo", "url": photo_url, "altText": "Chart"}],
                }
            )
        )
        assert post.has_video is False
        assert post.photo_urls == (photo_url,)
        assert post.photo_alts == ("Chart",)

    def test_photo_only_post_does_not_raise_empty(self) -> None:
        photo_url = "https://pbs.twimg.com/media/ONLY_PHOTO.jpg"
        post = post_from_payload(
            _tweet(text="", media={"photos": [{"type": "photo", "url": photo_url}]})
        )
        assert post.photo_urls == (photo_url,)
        assert post.has_video is False

    def test_quoted_article_renders_article_body(self) -> None:
        post = post_from_payload(
            _tweet(
                text="Look at this article",
                quote={
                    "author": {"screen_name": "PaulKlayVC"},
                    "text": "https://x.com/i/article/123",
                    "article": _ARTICLE,
                },
            )
        )
        assert "> @PaulKlayVC:" in post.markdown
        assert "> # Harness Engineering" in post.markdown
        assert "> Intro line." in post.markdown

    def test_unknown_media_type_is_recorded_as_dropped(self) -> None:
        post = post_from_payload(
            _tweet(media={"all": [{"type": "poll_card", "url": "https://x.com/p"}]})
        )
        assert post.dropped_media_types == ("poll_card",)

    def test_with_photo_sections_inserts_before_byline_and_skips_no_text_boilerplate(
        self,
    ) -> None:
        url = "https://pbs.twimg.com/media/X.jpg"
        post = XPost(
            title="T",
            markdown="Post body\n\n---\n\nAuthor (@a) — https://x.com/a/status/1",
            has_video=False,
            photo_urls=(url,),
        )
        with_ocr = with_photo_sections(post, [(url, "", "Databricks\nAppLovin")])
        assert with_ocr.index("### متن تصویر") > with_ocr.index("Post body")
        assert with_ocr.index("AppLovin") < with_ocr.index("---")
        assert f"[مشاهده تصویر]({url})" in with_ocr

        no_text = with_photo_sections(
            post, [(url, "", "There is no text in the provided image.")]
        )
        assert "There is no text" not in no_text
        assert f"[تصویر پیوست]({url})" in no_text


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
        assert out.provider_meta["source"] == "x_post"
        assert out.provider_meta["has_video"] is False
        assert out.provider_meta["has_photos"] is False

    async def test_photo_post_ocrs_attached_image_and_records_meta(self) -> None:
        photo_url = "https://pbs.twimg.com/media/HXWNgXYXwAAww7v.jpg?name=orig"
        post = XPost(
            title="Persian founders",
            markdown="Intro\n\n---\n\nAuthor (@a) — https://x.com/a/status/1",
            has_video=False,
            photo_urls=(photo_url,),
            photo_alts=("",),
        )
        task = _task()
        fake_response = MagicMock(content=b"fake-jpg-bytes")
        fake_response.raise_for_status = MagicMock()
        fake_client = AsyncMock()
        fake_client.get = AsyncMock(return_value=fake_response)
        fake_client.__aenter__ = AsyncMock(return_value=fake_client)
        fake_client.__aexit__ = AsyncMock(return_value=None)
        with (
            patch.object(services, "fetch_x_post", new=AsyncMock(return_value=post)),
            patch.object(services.httpx, "AsyncClient", return_value=fake_client),
            patch(
                "apps.ocr.ocr_services.ocr_to_text",
                new=AsyncMock(return_value="AppLovin - Adam Foroughi"),
            ),
        ):
            out = await services.process_transcribe(task)

        assert out.task_status == TaskStatusEnum.completed
        assert "AppLovin - Adam Foroughi" in out.result
        assert f"[مشاهده تصویر]({photo_url})" in out.result
        assert out.provider_meta["has_video"] is False
        assert out.provider_meta["has_photos"] is True
        assert out.provider_meta["photo_count"] == 1
        assert out.provider_meta["photo_ocr_succeeded"] == 1
        assert out.provider_meta["photo_ocr_failed"] == 0

    async def test_unsafe_photo_url_is_skipped_and_recorded_as_gap(self) -> None:
        bad_url = "https://127.0.0.1/secret.jpg"
        post = XPost(
            title="Title",
            markdown="Body",
            has_video=False,
            photo_urls=(bad_url,),
        )
        task = _task()
        with patch.object(services, "fetch_x_post", new=AsyncMock(return_value=post)):
            out = await services.process_transcribe(task)

        assert out.task_status == TaskStatusEnum.completed
        assert out.provider_meta["photo_ocr_failed"] == 1
        assert out.provider_meta["photo_ocr_succeeded"] == 0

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

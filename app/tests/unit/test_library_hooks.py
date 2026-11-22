"""The library hooks: jobs from the app join the library; nothing here can fail a job."""

import uuid
from types import SimpleNamespace

import pytest
from fastapi_mongo_base.core.exceptions import BaseHTTPException

from apps.library import hooks, services
from apps.library.models import Source
from apps.library.schemas import SourceUpsert

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]


@pytest.fixture
def who() -> tuple[str, str]:
    """Give a user nobody else shares, so tests never see each other's rows."""
    suffix = uuid.uuid4().hex[:10]
    return f"tenant-{suffix}", f"user-{suffix}"


def job(who: tuple[str, str], **meta: object) -> SimpleNamespace:
    """Build a stand-in for a transcription job."""
    return SimpleNamespace(
        uid=f"job-{uuid.uuid4().hex[:8]}",
        tenant_id=who[0],
        user_id=who[1],
        file_url="http://media:8000/api/media/v1/f/abc",
        audio_duration_seconds=12.5,
        meta_data=meta,
    )


class DatabaseDownError(RuntimeError):
    """A stand-in for a database that is gone."""


def ref() -> str:
    return f"rec-0001-{uuid.uuid4().hex[:6]}"


class TestAttach:
    async def test_a_job_from_the_app_joins_the_main_library(
        self, db: None, who: tuple[str, str]
    ):
        r = ref()
        task = job(who, client_ref=r, source="mirza-qalam")
        await hooks.attach_task("transcribe", task)
        source = await Source.find_one({"user_id": who[1], "client_ref": r})
        assert source is not None
        assert source.kind == "recording"
        assert source.state == "text_pending"
        assert source.duration_ms == 12500
        assert [t.uid for t in source.task_refs] == [task.uid]
        assert source.media_ref == task.file_url
        main = await services.ensure_default_library(*who)
        assert source.library_id == main.uid

    async def test_an_ocr_job_makes_a_document(self, db: None, who: tuple[str, str]):
        r = ref()
        await hooks.attach_task("ocr", job(who, client_ref=r))
        source = await Source.find_one({"user_id": who[1], "client_ref": r})
        assert source is not None
        assert source.kind == "document"
        assert source.task_refs[0].kind == "ocr"

    async def test_a_job_without_client_ref_is_left_alone(
        self, db: None, who: tuple[str, str]
    ):
        await hooks.attach_task("transcribe", job(who, source="telegram"))
        assert await Source.find({"user_id": who[1]}).count() == 0

    async def test_process_only_keeps_it_out_of_the_library(
        self, db: None, who: tuple[str, str]
    ):
        await hooks.attach_task(
            "transcribe", job(who, client_ref=ref(), mode="process_only")
        )
        assert await Source.find({"user_id": who[1]}).count() == 0

    async def test_realtime_dictation_keeps_it_out_of_the_library(
        self, db: None, who: tuple[str, str]
    ):
        await hooks.attach_task("transcribe", job(who, client_ref=ref(), realtime=True))
        assert await Source.find({"user_id": who[1]}).count() == 0

    @pytest.mark.parametrize("platform", ["telegram", "bale"])
    async def test_bot_link_keeps_url_origin_and_forward_source(
        self, db: None, who: tuple[str, str], platform: str
    ):
        r = ref()
        forward_from = {
            "kind": "channel",
            "id": "-1007",
            "username": "news",
            "title": "News",
        }
        task = job(
            who,
            client_ref=r,
            source="mirza-bot",
            platform=platform,
            source_url="https://example.com/story",
            forward_from=forward_from,
        )

        await hooks.attach_task("transcribe", task)

        source = await Source.find_one({"user_id": who[1], "client_ref": r})
        assert source is not None
        assert source.kind == "link"
        assert source.url == "https://example.com/story"
        assert source.origin == platform
        assert source.forward_from.model_dump() == forward_from

    async def test_youtube_and_webpage_jobs_attach_as_links(
        self, db: None, who: tuple[str, str]
    ):
        youtube = job(who, client_ref=ref())
        youtube.video_id = "dQw4w9WgXcQ"
        webpage = job(who, client_ref=ref())
        webpage.url = "https://example.com/page"

        await hooks.attach_task("youtube", youtube)
        await hooks.attach_task("webpage", webpage)

        youtube_source = await Source.find_one({"task_refs.uid": youtube.uid})
        webpage_source = await Source.find_one({"task_refs.uid": webpage.uid})
        assert youtube_source is not None
        assert webpage_source is not None
        assert (youtube_source.kind, youtube_source.url) == (
            "link",
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
        )
        assert (webpage_source.kind, webpage_source.url) == (
            "link",
            "https://example.com/page",
        )
        assert youtube_source.task_refs[0].kind == "youtube"
        assert webpage_source.task_refs[0].kind == "webpage"

    async def test_a_resend_adds_a_job_to_the_same_source(
        self, db: None, who: tuple[str, str]
    ):
        r = ref()
        first, second = job(who, client_ref=r), job(who, client_ref=r)
        await hooks.attach_task("transcribe", first)
        await hooks.attach_task("transcribe", second)
        rows = await Source.find({"user_id": who[1], "client_ref": r}).to_list()
        assert len(rows) == 1
        assert {t.uid for t in rows[0].task_refs} == {first.uid, second.uid}

    async def test_reattach_does_not_demote_ready_text(
        self, db: None, who: tuple[str, str]
    ):
        r = ref()
        first, second = job(who, client_ref=r), job(who, client_ref=r)
        await hooks.attach_task("transcribe", first)
        await hooks.settle_task("transcribe", first, ok=True)

        await hooks.attach_task("transcribe", second)

        row = await Source.find_one({"user_id": who[1], "client_ref": r})
        assert row is not None
        assert row.state == "text_ready"
        assert {item.uid for item in row.task_refs} == {first.uid, second.uid}

    async def test_the_same_job_twice_is_still_one_job(
        self, db: None, who: tuple[str, str]
    ):
        r = ref()
        task = job(who, client_ref=r)
        await hooks.attach_task("transcribe", task)
        await hooks.attach_task("transcribe", task)
        row = await Source.find_one({"user_id": who[1], "client_ref": r})
        assert [t.uid for t in row.task_refs] == [task.uid]

    async def test_an_inline_payload_is_never_stored_as_an_address(
        self, db: None, who: tuple[str, str]
    ):
        r = ref()
        task = job(who, client_ref=r)
        task.file_url = "data:audio/ogg;base64," + "A" * 2000
        await hooks.attach_task("transcribe", task)
        row = await Source.find_one({"user_id": who[1], "client_ref": r})
        assert row.media_ref is None

    async def test_an_unknown_library_falls_back_to_the_main_one(
        self, db: None, who: tuple[str, str]
    ):
        r = ref()
        await hooks.attach_task("transcribe", job(who, client_ref=r, library_id="nope"))
        row = await Source.find_one({"user_id": who[1], "client_ref": r})
        main = await services.ensure_default_library(*who)
        assert row.library_id == main.uid

    async def test_a_bad_client_ref_is_ignored(self, db: None, who: tuple[str, str]):
        await hooks.attach_task("transcribe", job(who, client_ref="x"))
        assert await Source.find({"user_id": who[1]}).count() == 0

    async def test_nothing_here_can_fail_the_job(
        self, db: None, who: tuple[str, str], monkeypatch: pytest.MonkeyPatch
    ):
        async def boom(*args: object, **kwargs: object):
            raise DatabaseDownError

        monkeypatch.setattr(services, "upsert_by_ref", boom)
        await hooks.attach_task("transcribe", job(who, client_ref=ref()))  # no raise
        await hooks.settle_task("transcribe", job(who), ok=True)  # no raise


class TestSettle:
    async def test_text_ready_is_recorded_once(self, db: None, who: tuple[str, str]):
        r = ref()
        task = job(who, client_ref=r)
        await hooks.attach_task("transcribe", task)
        await hooks.settle_task("transcribe", task, ok=True)
        await hooks.settle_task("transcribe", task, ok=True)
        row = await Source.find_one({"user_id": who[1], "client_ref": r})
        assert row.state == "text_ready"
        types = [e.type for e in await services.list_events(*who, row.uid)]
        assert types == ["created", "text_ready"]

    async def test_a_failure_is_recorded_with_its_reason(
        self, db: None, who: tuple[str, str]
    ):
        r = ref()
        task = job(who, client_ref=r)
        await hooks.attach_task("transcribe", task)
        await hooks.settle_task("transcribe", task, ok=False, reason="download_timeout")
        row = await Source.find_one({"user_id": who[1], "client_ref": r})
        assert row.state == "failed"
        events = await services.list_events(*who, row.uid)
        assert (events[-1].type, events[-1].reason) == (
            "text_failed",
            "download_timeout",
        )

    async def test_a_later_failure_does_not_undo_a_text_that_exists(
        self, db: None, who: tuple[str, str]
    ):
        r = ref()
        good, bad = job(who, client_ref=r), job(who, client_ref=r)
        await hooks.attach_task("transcribe", good)
        await hooks.attach_task("transcribe", bad)
        await hooks.settle_task("transcribe", good, ok=True)
        await hooks.settle_task("transcribe", bad, ok=False, reason="late")
        row = await Source.find_one({"user_id": who[1], "client_ref": r})
        assert row.state == "text_ready"

    async def test_a_job_without_a_source_is_ignored(
        self, db: None, who: tuple[str, str]
    ):
        await hooks.settle_task("transcribe", job(who), ok=True)  # no raise, no rows
        assert await Source.find({"user_id": who[1]}).count() == 0

    @pytest.mark.parametrize("kind", ["youtube", "webpage"])
    async def test_link_job_settles(self, db: None, who: tuple[str, str], kind: str):
        task = job(who, client_ref=ref())
        task.video_id = "dQw4w9WgXcQ"
        task.url = "https://example.com/page"
        await hooks.attach_task(kind, task)

        await hooks.settle_task(kind, task, ok=True)

        source = await Source.find_one({"task_refs.uid": task.uid})
        assert source is not None
        assert source.state == "text_ready"

    async def test_the_app_can_still_read_the_state_in_the_feed(
        self, db: None, who: tuple[str, str]
    ):
        r = ref()
        task = job(who, client_ref=r)
        await hooks.attach_task("transcribe", task)
        await hooks.settle_task("transcribe", task, ok=True)
        page = await services.changes(*who)
        assert [i.state for i in page.items] == ["text_ready"]
        assert SourceUpsert  # the upsert shape stays importable for clients


class TestEdges:
    async def test_a_job_without_owner_is_left_alone(self, db: None):
        task = job(("t", "u"), client_ref=ref())
        task.user_id = None
        await hooks.attach_task("transcribe", task)
        assert (
            await Source.find({"client_ref": task.meta_data["client_ref"]}).count() == 0
        )

    async def test_a_job_without_duration_has_none(
        self, db: None, who: tuple[str, str]
    ):
        r = ref()
        task = job(who, client_ref=r)
        task.audio_duration_seconds = None
        await hooks.attach_task("transcribe", task)
        row = await Source.find_one({"user_id": who[1], "client_ref": r})
        assert row.duration_ms is None

    async def test_a_refusal_without_a_library_choice_is_swallowed(
        self, db: None, who: tuple[str, str], monkeypatch: pytest.MonkeyPatch
    ):
        async def refuse(*args: object, **kwargs: object):
            raise BaseHTTPException(
                status_code=409, error_code="x", detail="x", message={"en": "x"}
            )

        monkeypatch.setattr(services, "upsert_by_ref", refuse)
        await hooks.attach_task("transcribe", job(who, client_ref=ref()))  # no raise

    async def test_settle_swallows_a_database_error(
        self, db: None, who: tuple[str, str], monkeypatch: pytest.MonkeyPatch
    ):
        def broken(*args: object, **kwargs: object):
            raise DatabaseDownError

        monkeypatch.setattr(Source, "find_one", staticmethod(broken))
        await hooks.settle_task("transcribe", job(who), ok=True)  # no raise


class TestLinkTaskBoundary:
    """The shared task-creation and task-end boundary reaches YouTube and webpage jobs."""

    async def test_link_tasks_attach_and_settle_by_their_class(
        self, db: None, who: tuple[str, str]
    ):
        from apps.webpage.models import WebpageTask
        from apps.youtube.models import YoutubeTranscriptTask

        r1, r2 = ref(), ref()
        youtube = YoutubeTranscriptTask(
            tenant_id=who[0],
            user_id=who[1],
            video_id="dQw4w9WgXcQ",
            meta_data={"client_ref": r1, "source": "mirza-bot", "platform": "bale"},
        )
        webpage = WebpageTask(
            tenant_id=who[0],
            user_id=who[1],
            url="https://example.com/page",
            meta_data={"client_ref": r2, "source_url": "https://x.com/a/status/1"},
        )
        for task in (youtube, webpage):
            await hooks.attach_link_task(task)
            task.task_status = "completed"
            await hooks.settle_link_task(task)

        a = await Source.find_one({"user_id": who[1], "client_ref": r1})
        b = await Source.find_one({"user_id": who[1], "client_ref": r2})
        assert a is not None and b is not None
        assert (a.kind, a.origin, a.state) == ("link", "bale", "text_ready")
        assert a.url == "https://www.youtube.com/watch?v=dQw4w9WgXcQ"
        assert (b.kind, b.url, b.state) == (
            "link",
            "https://x.com/a/status/1",
            "text_ready",
        )

    async def test_other_task_classes_are_ignored(self, db: None, who: tuple[str, str]):
        await hooks.attach_link_task(job(who, client_ref=ref()))
        await hooks.settle_link_task(job(who, client_ref=ref()))
        assert await Source.find({"user_id": who[1]}).count() == 0

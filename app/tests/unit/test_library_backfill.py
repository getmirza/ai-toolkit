"""Backfill of old transcription and OCR jobs into the library: safe, repeatable, undoable."""

import argparse
import asyncio
import uuid
from datetime import UTC, datetime
from typing import Any
from unittest.mock import AsyncMock

import pytest

from apps.library import backfill, services
from apps.library.models import Library, Source, SourceEvent
from apps.library.schemas import SourceUpsert
from apps.ocr.models import OcrTask
from apps.transcribe.models import TranscribeTask
from apps.webpage.models import WebpageTask
from apps.youtube.models import YoutubeTranscriptTask

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]

WHEN = datetime(2026, 10, 1, 8, 30, tzinfo=UTC)


@pytest.fixture(autouse=True)
async def _no_client_ref_index(db: None) -> None:
    """
    Drop the client_ref unique index: mongomock ignores its partial filter.

    Without the filter, many sources with no client_ref would collide here.
    Real Mongo allows them; test_library covers the unique rule itself.
    """
    collection = Source.get_pymongo_collection()
    for name, spec in (await collection.index_information()).items():
        if any(key == "client_ref" for key, _ in spec["key"]):
            await collection.drop_index(name)


@pytest.fixture
def who() -> tuple[str, str]:
    """Give a user nobody else shares, so tests never see each other's rows."""
    suffix = uuid.uuid4().hex[:12]
    return f"tenant-{suffix}", f"user-{suffix}"


async def put(model: Any, who: tuple[str, str], **fields: object) -> str:
    """Insert a raw task row (the way old rows sit in the database)."""
    uid = str(fields.pop("uid", None) or uuid.uuid4())
    row = {
        "uid": uid,
        "tenant_id": who[0],
        "user_id": who[1],
        "file_url": f"media:{uid}",
        "task_status": "completed",
        "result": "متن",
        "created_at": WHEN,
        "is_deleted": False,
        **fields,
    }
    row = {k: v for k, v in row.items() if v is not ...}
    await model.get_pymongo_collection().insert_one(row)
    return uid


async def counts(who: tuple[str, str]) -> tuple[int, int, int]:
    """Return how many sources, libraries and events the user has."""
    q = {"tenant_id": who[0], "user_id": who[1]}
    return (
        await Source.find(q).count(),
        await Library.find(q).count(),
        await SourceEvent.find(q).count(),
    )


class TestPlan:
    async def test_a_dry_run_writes_nothing(self, db: None, who: tuple[str, str]):
        await put(TranscribeTask, who)
        await put(TranscribeTask, who)
        await put(OcrTask, who)
        report = await backfill.plan(tenant_id=who[0], user_id=who[1])
        assert report.dry_run is True
        assert report.sources_to_create == 3
        assert report.libraries_to_create == 1
        assert await counts(who) == (0, 0, 0)

    async def test_the_tasks_are_never_changed(self, db: None, who: tuple[str, str]):
        uid = await put(TranscribeTask, who)
        before = await TranscribeTask.get_pymongo_collection().find_one({"uid": uid})
        await backfill.run(tenant_id=who[0], user_id=who[1])
        after = await TranscribeTask.get_pymongo_collection().find_one({"uid": uid})
        assert before == after

    async def test_after_a_run_the_plan_has_nothing_left(
        self, db: None, who: tuple[str, str]
    ):
        await put(OcrTask, who)
        await backfill.run(tenant_id=who[0], user_id=who[1])
        report = await backfill.plan(tenant_id=who[0], user_id=who[1])
        assert (report.sources_to_create, report.already_present) == (0, 1)

    async def test_link_tasks_are_counted_as_links(
        self, db: None, who: tuple[str, str]
    ):
        await put(YoutubeTranscriptTask, who, video_id="dQw4w9WgXcQ")
        await put(WebpageTask, who, url="https://example.com/page")

        report = await backfill.plan(tenant_id=who[0], user_id=who[1])

        assert report.sources_to_create == 2
        assert dict(report.by_kind) == {"link": 2}
        assert dict(report.by_action) == {"create": 2}
        assert await counts(who) == (0, 0, 0)

    @pytest.mark.parametrize("excluded", [{"mode": "process_only"}, {"realtime": True}])
    async def test_process_only_and_realtime_tasks_are_excluded(
        self,
        db: None,
        who: tuple[str, str],
        excluded: dict[str, object],
    ):
        await put(
            TranscribeTask,
            who,
            meta_data={"client_ref": "telegram:42:7", **excluded},
        )

        report = await backfill.plan(tenant_id=who[0], user_id=who[1])

        assert report.sources_to_create == 0
        assert report.skipped_process_only == 1


class TestRun:
    async def test_each_job_becomes_one_source_in_the_main_library(
        self, db: None, who: tuple[str, str]
    ):
        t = await put(
            TranscribeTask,
            who,
            audio_duration_seconds=12.5,
            meta_data={"file_name": "جلسه.ogg"},
        )
        o = await put(OcrTask, who)
        report = await backfill.run(tenant_id=who[0], user_id=who[1])
        assert (report.sources_to_create, report.libraries_to_create) == (2, 1)
        main = await services.ensure_default_library(*who)

        rec = await Source.find_one({"task_refs.uid": t})
        doc = await Source.find_one({"task_refs.uid": o})
        assert rec is not None
        assert doc is not None
        assert (rec.kind, rec.origin, rec.library_id) == (
            "recording",
            "backfill",
            main.uid,
        )
        assert (doc.kind, doc.origin) == ("document", "backfill")
        assert rec.client_ref is None
        assert rec.title == "جلسه.ogg"
        assert rec.duration_ms == 12500
        assert rec.media_ref == f"media:{t}"
        assert rec.state == "text_ready"
        assert rec.trace_id is None
        assert [(r.kind, r.uid) for r in rec.task_refs] == [("transcribe", t)]
        assert [(r.kind, r.uid) for r in doc.task_refs] == [("ocr", o)]
        assert rec.created_at.replace(tzinfo=UTC) == WHEN

    async def test_each_source_gets_one_created_event_from_the_backfill(
        self, db: None, who: tuple[str, str]
    ):
        await put(TranscribeTask, who)
        await backfill.run(tenant_id=who[0], user_id=who[1])
        source = await Source.find_one({"user_id": who[1]})
        assert source is not None
        events = await services.list_events(*who, source.uid)
        assert [(e.type, e.channel, e.reason) for e in events] == [
            ("created", "backfill", "backfill")
        ]

    async def test_a_second_run_makes_nothing(self, db: None, who: tuple[str, str]):
        for _ in range(3):
            await put(TranscribeTask, who)
        first = await backfill.run(tenant_id=who[0], user_id=who[1])
        again = await backfill.run(tenant_id=who[0], user_id=who[1])
        assert first.sources_to_create == 3
        assert (again.sources_to_create, again.already_present) == (0, 3)
        assert again.libraries_to_create == 0
        assert await counts(who) == (3, 1, 3)

    async def test_youtube_and_webpage_rows_become_link_sources(
        self, db: None, who: tuple[str, str]
    ):
        youtube_uid = await put(YoutubeTranscriptTask, who, video_id="dQw4w9WgXcQ")
        webpage_uid = await put(WebpageTask, who, url="https://example.com/page")

        await backfill.run(tenant_id=who[0], user_id=who[1])

        youtube = await Source.find_one({"task_refs.uid": youtube_uid})
        webpage = await Source.find_one({"task_refs.uid": webpage_uid})
        assert youtube is not None
        assert webpage is not None
        assert (youtube.kind, youtube.url, youtube.task_refs[0].kind) == (
            "link",
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ",
            "youtube",
        )
        assert (webpage.kind, webpage.url, webpage.task_refs[0].kind) == (
            "link",
            "https://example.com/page",
            "webpage",
        )

    async def test_links_file_updates_existing_backfill_dry_run_and_idempotently(
        self, db: None, who: tuple[str, str]
    ):
        uid = await put(
            TranscribeTask,
            who,
            meta_data={
                "source": "mirza-bot",
                "platform": "telegram",
                "chat_id": 42,
                "message_id": 4443,
                "reply_to_message_id": 4442,
            },
        )
        await backfill.run(tenant_id=who[0], user_id=who[1])
        links = [
            {
                "platform": "telegram",
                "chat_id": "42",
                "message_id": "4442",
                "url": "https://example.com/original",
                "forward_from": {
                    "kind": "channel",
                    "id": "-1001",
                    "username": "news",
                    "title": "News",
                },
            }
        ]

        planned = await backfill.plan(tenant_id=who[0], user_id=who[1], links=links)
        unchanged = await Source.find_one({"task_refs.uid": uid})
        assert planned.sources_to_update == 1
        assert dict(planned.by_action) == {"update_link": 1}
        assert unchanged is not None and unchanged.kind == "recording"

        changed = await backfill.run(tenant_id=who[0], user_id=who[1], links=links)
        source = await Source.find_one({"task_refs.uid": uid})
        assert changed.sources_to_update == 1
        assert source is not None
        assert (source.kind, source.url, source.client_ref) == (
            "link",
            "https://example.com/original",
            "telegram:42:4442",
        )
        assert source.forward_from is not None
        assert source.forward_from.title == "News"

        again = await backfill.run(tenant_id=who[0], user_id=who[1], links=links)
        assert again.sources_to_update == 0
        assert again.already_present >= 1

    async def test_links_file_creates_a_link_on_the_first_run(
        self, db: None, who: tuple[str, str]
    ):
        uid = await put(
            TranscribeTask,
            who,
            meta_data={
                "source": "mirza-bot",
                "platform": "bale",
                "chat_id": "8",
                "reply_to_message_id": "91",
            },
        )
        links = [
            {
                "platform": "bale",
                "chat_id": "8",
                "message_id": "91",
                "url": "https://example.com/first",
            }
        ]

        report = await backfill.run(tenant_id=who[0], user_id=who[1], links=links)

        source = await Source.find_one({"task_refs.uid": uid})
        assert report.sources_to_create == 1
        assert source is not None
        assert (source.kind, source.url, source.client_ref) == (
            "link",
            "https://example.com/first",
            "bale:8:91",
        )

    async def test_an_existing_main_library_is_used(
        self, db: None, who: tuple[str, str]
    ):
        main = await services.ensure_default_library(*who)
        await put(OcrTask, who)
        report = await backfill.run(tenant_id=who[0], user_id=who[1])
        assert report.libraries_to_create == 0
        source = await Source.find_one({"user_id": who[1]})
        assert source is not None
        assert source.library_id == main.uid
        assert await Library.find({"user_id": who[1]}).count() == 1

    async def test_the_limit_stops_early(self, db: None, who: tuple[str, str]):
        for _ in range(5):
            await put(TranscribeTask, who)
        planned = await backfill.plan(tenant_id=who[0], user_id=who[1], limit=2)
        report = await backfill.run(tenant_id=who[0], user_id=who[1], limit=2)
        assert planned.sources_to_create == 2
        assert report.sources_to_create == 2
        assert await Source.find({"user_id": who[1]}).count() == 2
        rest = await backfill.run(tenant_id=who[0], user_id=who[1])
        assert (rest.sources_to_create, rest.already_present) == (3, 2)

    async def test_the_creation_time_of_the_job_is_kept_even_when_naive(
        self, db: None, who: tuple[str, str]
    ):
        await put(OcrTask, who, created_at=datetime(2026, 9, 1, 6, 0))
        await backfill.run(tenant_id=who[0], user_id=who[1])
        source = await Source.find_one({"user_id": who[1]})
        assert source is not None
        assert source.created_at.replace(tzinfo=UTC) == datetime(
            2026, 9, 1, 6, 0, tzinfo=UTC
        )

    async def test_a_missing_creation_time_falls_back_to_now(
        self, db: None, who: tuple[str, str]
    ):
        await put(OcrTask, who, created_at=...)
        await backfill.run(tenant_id=who[0], user_id=who[1])
        source = await Source.find_one({"user_id": who[1]})
        assert source is not None
        assert (
            abs(source.created_at.replace(tzinfo=UTC) - datetime.now(UTC)).seconds < 60
        )


class TestFieldsAndStates:
    @pytest.mark.parametrize(
        ("status", "result", "state"),
        [
            ("completed", "متن", "text_ready"),
            ("done", "متن", "text_ready"),
            ("completed", "", "text_pending"),
            ("completed", None, "text_pending"),
            ("error", "متن", "failed"),
            ("error", None, "failed"),
            ("processing", None, "text_pending"),
            ("draft", None, "text_pending"),
            ("init", None, "text_pending"),
            (None, None, "text_pending"),
        ],
    )
    async def test_state_mapping(
        self,
        db: None,
        who: tuple[str, str],
        status: str | None,
        result: str | None,
        state: str,
    ):
        await put(TranscribeTask, who, task_status=status, result=result)
        await backfill.run(tenant_id=who[0], user_id=who[1])
        source = await Source.find_one({"user_id": who[1]})
        assert source is not None
        assert source.state == state

    async def test_inline_content_is_never_kept_as_an_address(
        self, db: None, who: tuple[str, str]
    ):
        await put(TranscribeTask, who, file_url="data:audio/ogg;base64,AAAA")
        await put(OcrTask, who, file_url="https://x.example/" + "a" * 600)
        await backfill.run(tenant_id=who[0], user_id=who[1])
        rows = await Source.find({"user_id": who[1]}).to_list()
        assert [r.media_ref for r in rows] == [None, None]

    async def test_a_plain_url_is_kept_as_the_address(
        self, db: None, who: tuple[str, str]
    ):
        await put(OcrTask, who, file_url="https://getmirza.ir/api/media/v1/f/abc")
        await backfill.run(tenant_id=who[0], user_id=who[1])
        source = await Source.find_one({"user_id": who[1]})
        assert source is not None
        assert source.media_ref == "https://getmirza.ir/api/media/v1/f/abc"

    async def test_title_comes_from_meta_data_or_stays_empty(
        self, db: None, who: tuple[str, str]
    ):
        await put(TranscribeTask, who, meta_data={"title": "  عنوان  "})
        await put(TranscribeTask, who, meta_data={"title": 5})
        await put(TranscribeTask, who, meta_data=None)
        await put(TranscribeTask, who, meta_data={"file_name": "x" * 500})
        await backfill.run(tenant_id=who[0], user_id=who[1])
        titles = sorted(
            [r.title for r in await Source.find({"user_id": who[1]}).to_list()], key=len
        )
        assert titles == ["", "", "عنوان", "x" * 200]

    async def test_a_bad_duration_is_left_out(self, db: None, who: tuple[str, str]):
        await put(TranscribeTask, who, audio_duration_seconds=-3)
        await backfill.run(tenant_id=who[0], user_id=who[1])
        source = await Source.find_one({"user_id": who[1]})
        assert source is not None
        assert source.duration_ms is None


class TestSkips:
    async def test_deleted_tasks_are_skipped(self, db: None, who: tuple[str, str]):
        await put(TranscribeTask, who, is_deleted=True)
        await put(OcrTask, who, is_deleted=True)
        report = await backfill.run(tenant_id=who[0], user_id=who[1])
        assert (report.skipped_deleted, report.sources_to_create) == (2, 0)
        assert await counts(who) == (0, 0, 0)

    async def test_tasks_without_a_user_or_tenant_are_skipped(
        self, db: None, who: tuple[str, str]
    ):
        # Old rows may lack the owner; they cannot be filed anywhere, and must not stop the run.
        await put(TranscribeTask, who, user_id=None)
        await put(OcrTask, who, user_id="")
        await put(OcrTask, who, tenant_id=None)
        await put(OcrTask, who)
        report = await backfill.run(tenant_id=who[0])
        assert (
            report.skipped_no_user == 2
        )  # the row without a tenant is out of this query
        assert report.sources_to_create == 1

    async def test_the_count_of_ownerless_tasks_is_reported(self, db: None):
        marker = uuid.uuid4().hex
        await TranscribeTask.get_pymongo_collection().insert_one({
            "uid": marker,
            "file_url": "media:x",
            "is_deleted": False,
        })
        report = await backfill.plan()
        assert report.skipped_no_user >= 1
        await TranscribeTask.get_pymongo_collection().delete_one({"uid": marker})

    async def test_a_row_without_a_uid_is_skipped_as_invalid(
        self, db: None, who: tuple[str, str]
    ):
        await TranscribeTask.get_pymongo_collection().insert_one({
            "tenant_id": who[0],
            "user_id": who[1],
            "file_url": "media:x",
            "is_deleted": False,
        })
        report = await backfill.run(tenant_id=who[0], user_id=who[1])
        assert (report.skipped_invalid, report.sources_to_create) == (1, 0)


class TestReport:
    async def test_counts_by_kind_state_and_user(self, db: None, who: tuple[str, str]):
        other = (who[0], who[1] + "-b")
        await put(TranscribeTask, who)
        await put(TranscribeTask, who, task_status="error", result=None)
        await put(OcrTask, other)
        report = await backfill.plan(tenant_id=who[0])
        assert dict(report.by_kind) == {"recording": 2, "document": 1}
        assert dict(report.by_state) == {"text_ready": 2, "failed": 1}
        assert dict(report.per_user) == {who[1]: 2, other[1]: 1}
        assert report.libraries_to_create == 2

    async def test_render_cuts_user_ids_and_says_what_it_did(
        self, db: None, who: tuple[str, str]
    ):
        await put(TranscribeTask, who)
        text = backfill.render(await backfill.plan(tenant_id=who[0], user_id=who[1]))
        assert text.startswith("DRY RUN: nothing was written")
        assert "sources would be made:  1" in text
        assert who[1][-7:] in text
        assert who[1] not in text

        done = backfill.render(await backfill.run(tenant_id=who[0], user_id=who[1]))
        assert done.startswith("RUN: written")
        assert "sources were made:  1" in done

    async def test_render_of_an_empty_report(self):
        text = backfill.render(backfill.BackfillReport(dry_run=True))
        assert "by kind:              none" in text
        assert "users:                0" in text


class TestRollback:
    async def test_removes_only_the_backfill(self, db: None, who: tuple[str, str]):
        await backfill.rollback()  # start clean: the call is global
        own, _ = await services.upsert_by_ref(
            *who, "app-ref-0001", SourceUpsert(title="mine")
        )
        await put(TranscribeTask, who)
        await put(OcrTask, who)
        await backfill.run(tenant_id=who[0], user_id=who[1])
        assert await counts(who) == (3, 1, 3)

        removed = await backfill.rollback()

        assert removed == 2
        left = await Source.find({"user_id": who[1]}).to_list()
        assert [s.uid for s in left] == [own.uid]
        assert [e.type for e in await services.list_events(*who, own.uid)] == [
            "created"
        ]
        assert await SourceEvent.find({"channel": "backfill"}).count() == 0
        assert (
            await TranscribeTask.get_pymongo_collection().count_documents({
                "user_id": who[1]
            })
            == 1
        )

    async def test_nothing_to_remove_is_zero(self, db: None):
        await backfill.rollback()
        assert await backfill.rollback() == 0

    async def test_after_a_rollback_the_run_can_be_repeated(
        self, db: None, who: tuple[str, str]
    ):
        await put(OcrTask, who)
        await backfill.run(tenant_id=who[0], user_id=who[1])
        await backfill.rollback()
        again = await backfill.run(tenant_id=who[0], user_id=who[1])
        assert again.sources_to_create == 1


class TestCommandLine:
    async def test_dry_run_is_the_default(
        self,
        db: None,
        who: tuple[str, str],
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ):
        await put(OcrTask, who)
        init = AsyncMock()
        monkeypatch.setattr("fastapi_mongo_base.db.mongo.init_mongo_db", init)
        await backfill._cli(argparse.Namespace(run=False, user=who[1], limit=None))
        out = capsys.readouterr().out
        assert out.startswith("DRY RUN")
        init.assert_awaited_once()
        assert await counts(who) == (0, 0, 0)

    async def test_run_writes(
        self,
        db: None,
        who: tuple[str, str],
        monkeypatch: pytest.MonkeyPatch,
        capsys: pytest.CaptureFixture[str],
    ):
        await put(OcrTask, who)
        monkeypatch.setattr("fastapi_mongo_base.db.mongo.init_mongo_db", AsyncMock())
        await backfill._cli(argparse.Namespace(run=True, user=who[1], limit=None))
        assert capsys.readouterr().out.startswith("RUN")
        assert (await counts(who))[0] == 1

    async def test_flags_are_read(self, monkeypatch: pytest.MonkeyPatch):
        seen: list[argparse.Namespace] = []

        async def fake_cli(args: argparse.Namespace) -> None:
            seen.append(args)

        monkeypatch.setattr(backfill, "_cli", fake_cli)
        # main() starts its own event loop, so it runs in a thread here.
        await asyncio.to_thread(backfill.main, [])
        await asyncio.to_thread(
            backfill.main, ["--run", "--user", "u-1", "--limit", "5"]
        )
        assert [(a.run, a.user, a.limit) for a in seen] == [
            (False, None, None),
            (True, "u-1", 5),
        ]

    async def test_run_and_dry_run_cannot_be_combined(self):
        with pytest.raises(SystemExit):
            backfill.main(["--run", "--dry-run"])

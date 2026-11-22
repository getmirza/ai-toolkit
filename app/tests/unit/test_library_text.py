"""Reading a source's text from the job that made it (stage A, file detail)."""

import uuid
from datetime import UTC, datetime, timedelta
from typing import Any

import httpx
import pytest
from fastapi_mongo_base.core.exceptions import BaseHTTPException
from usso import UserData

from apps.library import routes, services, text
from apps.library.models import Source
from apps.library.schemas import SourceUpsert, TaskRef
from apps.ocr.models import OcrTask
from apps.transcribe.models import TranscribeTask
from apps.webpage.models import WebpageTask
from apps.youtube.models import YoutubeTranscriptTask
from server.server import app as fastapi_app

pytestmark = [pytest.mark.unit, pytest.mark.asyncio]

WHEN = datetime(2026, 11, 1, 8, 30, tzinfo=UTC)


@pytest.fixture
def who() -> tuple[str, str]:
    """Give a user nobody else shares."""
    suffix = uuid.uuid4().hex[:12]
    return f"tenant-{suffix}", f"user-{suffix}"


async def job(model: Any, who: tuple[str, str], **fields: object) -> str:
    """Insert a raw job row the way production rows sit in the database."""
    uid = str(fields.pop("uid", None) or uuid.uuid4())
    row = {
        "uid": uid,
        "tenant_id": who[0],
        "user_id": who[1],
        "file_url": f"media:{uid}",
        "task_status": "completed",
        "result": "متن کامل",
        "created_at": WHEN,
        "updated_at": WHEN,
        "is_deleted": False,
        **fields,
    }
    await model.get_pymongo_collection().insert_one(row)
    return uid


async def source_for(
    who: tuple[str, str], *refs: TaskRef, kind: str = "recording"
) -> Source:
    """Make a library source linked to the given jobs."""
    ref = f"rec-{uuid.uuid4().hex[:12]}"
    made, _ = await services.upsert_by_ref(
        *who,
        ref,
        SourceUpsert(
            kind=kind,  # type: ignore[arg-type]
            title="جلسه",
            duration_ms=60_000,
            task_refs=list(refs),
            state="text_ready",
        ),
    )
    return made


def segments(n: int) -> list[dict[str, object]]:
    return [
        {"start": float(i), "end": i + 0.9, "speaker": 1 + i % 2, "text": f"جمله {i}"}
        for i in range(n)
    ]


class TestChoosingTheJob:
    async def test_recording_comes_back_with_segments_and_speakers(
        self, db: None, who: tuple[str, str]
    ):
        uid = await job(
            TranscribeTask,
            who,
            segments=segments(3),
            speakers=[{"id": 1, "label": "گویندهٔ ۱", "seconds": 2.0}],
        )
        src = await source_for(who, TaskRef(kind="transcribe", uid=uid))
        page = await text.read_text(*who, src.uid)
        assert page.text_state == "ready"
        assert page.mode == "segments"
        assert [s.text for s in page.segments or []] == ["جمله 0", "جمله 1", "جمله 2"]
        assert page.speakers and page.speakers[0].label == "گویندهٔ ۱"
        assert page.text is None
        assert page.total == 3
        assert page.next_offset is None
        assert page.job and page.job.uid == uid
        assert page.title == "جلسه"

    async def test_recording_without_segments_falls_back_to_text(
        self, db: None, who: tuple[str, str]
    ):
        uid = await job(TranscribeTask, who, result="یک دو سه")
        src = await source_for(who, TaskRef(kind="transcribe", uid=uid))
        page = await text.read_text(*who, src.uid)
        assert (page.mode, page.text, page.segments) == ("text", "یک دو سه", None)

    async def test_ocr_text(self, db: None, who: tuple[str, str]):
        uid = await job(OcrTask, who, result="صفحه یک\n\nصفحه دو")
        src = await source_for(who, TaskRef(kind="ocr", uid=uid), kind="document")
        page = await text.read_text(*who, src.uid)
        assert page.mode == "text"
        assert page.text == "صفحه یک\n\nصفحه دو"
        assert page.total == len("صفحه یک\n\nصفحه دو")

    @pytest.mark.parametrize(
        ("model", "task_kind", "fields"),
        [
            (YoutubeTranscriptTask, "youtube", {"video_id": "dQw4w9WgXcQ"}),
            (WebpageTask, "webpage", {"url": "https://example.com/page"}),
        ],
    )
    async def test_link_task_text_is_read_from_its_job(
        self,
        db: None,
        who: tuple[str, str],
        model: Any,
        task_kind: str,
        fields: dict[str, object],
    ):
        uid = await job(model, who, result="متن پیوند", **fields)
        src = await source_for(
            who,
            TaskRef(kind=task_kind, uid=uid),  # type: ignore[arg-type]
            kind="link",
        )

        page = await text.read_text(*who, src.uid)

        assert (page.text_state, page.mode, page.text) == (
            "ready",
            "text",
            "متن پیوند",
        )
        assert page.job is not None
        assert (page.job.kind, page.job.uid) == (task_kind, uid)

    async def test_newest_finished_job_wins(self, db: None, who: tuple[str, str]):
        old = await job(
            TranscribeTask, who, result="قدیمی", updated_at=WHEN - timedelta(days=2)
        )
        new = await job(TranscribeTask, who, result="تازه", updated_at=WHEN)
        err = await job(
            TranscribeTask,
            who,
            task_status="error",
            result=None,
            updated_at=WHEN + timedelta(days=1),
        )
        src = await source_for(
            who,
            TaskRef(kind="transcribe", uid=old),
            TaskRef(kind="transcribe", uid=new),
            TaskRef(kind="transcribe", uid=err),
        )
        page = await text.read_text(*who, src.uid)
        assert (page.text_state, page.text, page.job.uid) == ("ready", "تازه", new)  # type: ignore[union-attr]


class TestOldRows:
    async def test_rows_without_timestamps_still_read(
        self, db: None, who: tuple[str, str]
    ):
        uid = await job(
            TranscribeTask, who, created_at=None, updated_at=None, result="قدیمی"
        )
        src = await source_for(who, TaskRef(kind="transcribe", uid=uid))
        page = await text.read_text(*who, src.uid)
        assert (page.text_state, page.text) == ("ready", "قدیمی")


class TestNotReady:
    async def test_running_job_is_pending(self, db: None, who: tuple[str, str]):
        uid = await job(TranscribeTask, who, task_status="processing", result=None)
        src = await source_for(who, TaskRef(kind="transcribe", uid=uid))
        page = await text.read_text(*who, src.uid)
        assert page.text_state == "pending"
        assert page.mode is None and page.text is None and page.segments is None

    async def test_failed_job_says_why(self, db: None, who: tuple[str, str]):
        uid = await job(
            TranscribeTask,
            who,
            task_status="error",
            result=None,
            failure_code="audio_unreadable",
            failure_detail="secret internal detail",
        )
        src = await source_for(who, TaskRef(kind="transcribe", uid=uid))
        page = await text.read_text(*who, src.uid)
        assert page.text_state == "failed"
        assert page.failure_reason == "audio_unreadable"
        assert "secret" not in page.model_dump_json()

    async def test_failed_job_without_code_has_a_generic_reason(
        self, db: None, who: tuple[str, str]
    ):
        uid = await job(OcrTask, who, task_status="error", result=None)
        src = await source_for(who, TaskRef(kind="ocr", uid=uid), kind="document")
        page = await text.read_text(*who, src.uid)
        assert (page.text_state, page.failure_reason) == ("failed", "failed")

    async def test_finished_but_empty_is_not_ready(
        self, db: None, who: tuple[str, str]
    ):
        uid = await job(OcrTask, who, result="")
        src = await source_for(who, TaskRef(kind="ocr", uid=uid), kind="document")
        assert (await text.read_text(*who, src.uid)).text_state == "failed"

    async def test_job_that_is_gone_is_missing(self, db: None, who: tuple[str, str]):
        src = await source_for(who, TaskRef(kind="transcribe", uid="not-there"))
        page = await text.read_text(*who, src.uid)
        assert (page.text_state, page.job) == ("missing", None)

    async def test_source_without_jobs_is_missing(self, db: None, who: tuple[str, str]):
        src = await source_for(who)
        assert (await text.read_text(*who, src.uid)).text_state == "missing"

    async def test_link_refs_are_not_jobs(self, db: None, who: tuple[str, str]):
        src = await source_for(who, TaskRef(kind="link", uid="x"), kind="link")
        assert (await text.read_text(*who, src.uid)).text_state == "missing"

    async def test_deleted_job_is_missing(self, db: None, who: tuple[str, str]):
        uid = await job(TranscribeTask, who, is_deleted=True)
        src = await source_for(who, TaskRef(kind="transcribe", uid=uid))
        assert (await text.read_text(*who, src.uid)).text_state == "missing"


class TestIsolation:
    async def test_other_users_source_is_404(self, db: None, who: tuple[str, str]):
        uid = await job(TranscribeTask, who)
        src = await source_for(who, TaskRef(kind="transcribe", uid=uid))
        with pytest.raises(BaseHTTPException) as caught:
            await text.read_text(who[0], who[1] + "-x", src.uid)
        assert caught.value.status_code == 404

    async def test_deleted_source_is_404(self, db: None, who: tuple[str, str]):
        uid = await job(TranscribeTask, who)
        src = await source_for(who, TaskRef(kind="transcribe", uid=uid))
        await services.delete_source(*who, src.uid)
        with pytest.raises(BaseHTTPException) as caught:
            await text.read_text(*who, src.uid)
        assert caught.value.status_code == 404

    async def test_a_job_of_another_user_is_never_read(
        self, db: None, who: tuple[str, str]
    ):
        other = (who[0], who[1] + "-other")
        uid = await job(TranscribeTask, other, result="خصوصی")
        src = await source_for(who, TaskRef(kind="transcribe", uid=uid))
        page = await text.read_text(*who, src.uid)
        assert page.text_state == "missing"
        assert "خصوصی" not in page.model_dump_json()


class TestPaging:
    async def test_segments_are_paged_and_cover_everything_once(
        self, db: None, who: tuple[str, str]
    ):
        uid = await job(TranscribeTask, who, segments=segments(7))
        src = await source_for(who, TaskRef(kind="transcribe", uid=uid))
        seen: list[str] = []
        offset: int | None = 0
        while offset is not None:
            page = await text.read_text(*who, src.uid, offset=offset, limit=3)
            seen += [s.text for s in page.segments or []]
            offset = page.next_offset
        assert seen == [f"جمله {i}" for i in range(7)]

    async def test_text_is_paged_by_characters(self, db: None, who: tuple[str, str]):
        uid = await job(OcrTask, who, result="abcdefghij")
        src = await source_for(who, TaskRef(kind="ocr", uid=uid), kind="document")
        first = await text.read_text(*who, src.uid, offset=0, limit=4)
        second = await text.read_text(
            *who, src.uid, offset=first.next_offset or 0, limit=4
        )
        last = await text.read_text(
            *who, src.uid, offset=second.next_offset or 0, limit=4
        )
        assert [first.text, second.text, last.text] == ["abcd", "efgh", "ij"]
        assert last.next_offset is None and first.total == 10

    async def test_offset_past_the_end_is_an_empty_last_page(
        self, db: None, who: tuple[str, str]
    ):
        uid = await job(TranscribeTask, who, segments=segments(2))
        src = await source_for(who, TaskRef(kind="transcribe", uid=uid))
        page = await text.read_text(*who, src.uid, offset=50)
        assert (page.segments, page.next_offset) == ([], None)

    async def test_limit_is_capped(self, db: None, who: tuple[str, str]):
        uid = await job(TranscribeTask, who, segments=segments(600))
        src = await source_for(who, TaskRef(kind="transcribe", uid=uid))
        page = await text.read_text(*who, src.uid, limit=10_000)
        assert len(page.segments or []) == text.SEGMENTS_MAX_LIMIT
        assert page.next_offset == text.SEGMENTS_MAX_LIMIT

    async def test_default_limit_is_applied(self, db: None, who: tuple[str, str]):
        uid = await job(TranscribeTask, who, segments=segments(300))
        src = await source_for(who, TaskRef(kind="transcribe", uid=uid))
        page = await text.read_text(*who, src.uid)
        assert len(page.segments or []) == text.SEGMENTS_DEFAULT_LIMIT

    async def test_broken_segments_are_skipped_not_fatal(
        self, db: None, who: tuple[str, str]
    ):
        uid = await job(
            TranscribeTask,
            who,
            segments=[{"text": "فقط متن"}, "garbage", {"start": 1, "text": "خوب"}],
        )
        src = await source_for(who, TaskRef(kind="transcribe", uid=uid))
        page = await text.read_text(*who, src.uid)
        assert [s.text for s in page.segments or []] == ["فقط متن", "خوب"]


class TestRoute:
    @pytest.fixture
    def as_user(self, who: tuple[str, str]):
        fastapi_app.dependency_overrides[routes.auth] = lambda: UserData(
            sub=who[1], tenant_id=who[0]
        )
        yield
        fastapi_app.dependency_overrides.pop(routes.auth, None)

    async def test_get_text(
        self, client: httpx.AsyncClient, who: tuple[str, str], as_user: None
    ):
        uid = await job(TranscribeTask, who, segments=segments(2))
        src = await source_for(who, TaskRef(kind="transcribe", uid=uid))
        r = await client.get(f"/library/sources/{src.uid}/text?limit=1")
        body = r.json()
        assert r.status_code == 200
        assert body["mode"] == "segments" and body["next_offset"] == 1
        assert body["segments"][0]["text"] == "جمله 0"

    async def test_unknown_source_is_404(
        self, client: httpx.AsyncClient, as_user: None
    ):
        r = await client.get("/library/sources/nope/text")
        assert r.status_code == 404

    async def test_bad_paging_is_422(self, client: httpx.AsyncClient, as_user: None):
        r = await client.get("/library/sources/x/text?offset=-1")
        assert r.status_code == 422

    async def test_login_is_required(self, client: httpx.AsyncClient):
        r = await client.get("/library/sources/x/text")
        assert r.status_code in {401, 403}

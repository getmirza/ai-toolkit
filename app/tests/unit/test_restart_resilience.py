"""A restart never leaves an in-process task waiting for ever."""

from unittest.mock import AsyncMock, patch

from fastapi_mongo_base.tasks import TaskStatusEnum

from apps.language.promptic.models import PrompticTask
from apps.ocr.models import OcrTask
from utils import interrupted
from utils.tracing import new_trace_id


async def _promptic(status: TaskStatusEnum, **extra: object) -> PrompticTask:
    task = await PrompticTask.create_item({
        "prompt_name": "summarize", "user_id": "u1", "tenant_id": "t1",
        "idempotency_key": new_trace_id(), **extra,
    })  # fmt: skip
    task.task_status = status
    await task.save()
    return task


async def test_processing_is_saved_before_work_starts(db: None) -> None:
    task = await OcrTask.create_item({
        "user_id": "u1", "tenant_id": "t1", "file_url": "https://media/f.pdf",
    })  # fmt: skip
    seen: list[str] = []

    async def process(t: OcrTask) -> OcrTask:
        stored = await OcrTask.find_one({"uid": t.uid})
        seen.append(str(getattr(stored.task_status, "value", stored.task_status)))
        return t

    with patch("apps.ocr.services.process_ocr", process):
        await task.start_processing()
    assert seen == ["processing"]
    assert (await OcrTask.find_one({"uid": task.uid})).task_timeline["started_utc"]


async def test_ocr_resumes_at_most_twice_then_errors(db: None) -> None:
    from apps.ocr import services

    task = await OcrTask.create_item({
        "user_id": "u1", "tenant_id": "t1", "file_url": "https://media/f.pdf",
    })  # fmt: skip
    task.task_status = TaskStatusEnum.processing
    await task.save()
    ran: list[str] = []

    async def fake_process(t: OcrTask) -> OcrTask:
        ran.append(t.uid)
        return t

    with patch.object(services, "process_ocr", fake_process):
        for _ in range(services.MAX_OCR_RESUMES):
            await services.resume_stuck_ocr_tasks()
            for bg in list(services._background_tasks):
                await bg
        await services.resume_stuck_ocr_tasks()  # one restart too many
    stored = await OcrTask.find_one({"uid": task.uid})
    assert ran.count(task.uid) == services.MAX_OCR_RESUMES
    assert stored.task_status == TaskStatusEnum.error
    assert stored.task_report == "interrupted_repeatedly"


async def test_resent_task_starts_with_no_resumes(db: None) -> None:
    """A resend copies the old meta_data; the new task still gets its restarts."""
    from types import SimpleNamespace

    from apps.ocr import services
    from apps.ocr.schemas import OcrTaskSchemaCreate
    from utils import content_cache, task_routes

    # What the bot sent on 2026-10-31: the failed task's meta_data, counter included.
    copied = {"chat_id": 7, "ocr_resumes": 2, "retry_of": "old", "task_attempt": 3}
    data = OcrTaskSchemaCreate(file_url="https://media/f.pdf", meta_data=copied)
    router = SimpleNamespace(
        model=OcrTask, get_user=AsyncMock(return_value=SimpleNamespace())
    )
    with (
        patch.object(task_routes.auth, "authorize_create_on_behalf", new=AsyncMock()),
        patch.object(task_routes, "require_tenant_id", return_value="t1"),
        patch.object(task_routes, "require_user_id", return_value="u1"),
        patch.object(task_routes, "_fallback_denied_fields", return_value={}),
        patch.object(
            content_cache, "reuse_or_register", new=AsyncMock(return_value=False)
        ),
    ):
        task = await task_routes.create_and_start_task(
            router, SimpleNamespace(), data, SimpleNamespace(add_task=lambda *_: None)
        )
    stored = await OcrTask.find_one({"uid": task.uid})
    assert "ocr_resumes" not in stored.meta_data
    assert stored.meta_data["retry_of"] == "old"  # the rest of the routing stays
    assert stored.meta_data["task_attempt"] == 3

    stored.task_status = TaskStatusEnum.processing  # a deploy restarts mid-run
    await stored.save()
    ran: list[str] = []

    async def fake_process(t: OcrTask) -> OcrTask:
        ran.append(t.uid)
        return t

    with patch.object(services, "process_ocr", fake_process):
        await services.resume_stuck_ocr_tasks()
        for bg in list(services._background_tasks):
            await bg
    resumed = await OcrTask.find_one({"uid": task.uid})
    assert ran == [task.uid]
    assert resumed.meta_data["ocr_resumes"] == 1
    assert resumed.task_report != "interrupted_repeatedly"


def test_every_ocr_create_path_drops_a_copied_resume_count() -> None:
    from apps.ocr.schemas import OcrTaskBase64Schema, OcrTaskSchemaCreate

    copied = {"chat_id": 7, "ocr_resumes": 2}
    by_url = OcrTaskSchemaCreate(file_url="https://media/f.pdf", meta_data=copied)
    by_base64 = OcrTaskBase64Schema(
        content_base64="aGk=", meta_data=copied
    ).to_create_schema()
    assert by_url.meta_data == {"chat_id": 7}
    assert by_base64.meta_data == {"chat_id": 7}
    assert copied == {"chat_id": 7, "ocr_resumes": 2}  # caller's dict untouched


def _pdf(pages: int) -> bytes:
    import pymupdf

    doc = pymupdf.open()
    for n in range(pages):
        doc.new_page(width=595, height=842).insert_text((72, 72), f"page {n + 1}")
    return doc.tobytes()


def test_pdf_pages_render_only_on_demand() -> None:
    from apps.ocr.document_intelligence.loader import _render_pdf

    pages = _render_pdf(_pdf(5), dpi=72)
    assert len(pages) == 5
    assert all(p.image is None for p in pages)  # nothing held up front
    assert (pages[0].width, pages[0].height) == (595, 842)
    image = pages[2].ensure_image()
    assert image.mode == "RGB" and pages[2].image is image
    pages[2].release_image()
    assert pages[2].image is None
    assert pages[2].ensure_image().size == (595, 842)  # renders again


def test_tall_page_renders_under_the_pixel_cap() -> None:
    import pymupdf

    from apps.ocr.document_intelligence.loader import MAX_PAGE_PIXELS, _render_pdf

    doc = pymupdf.open()
    doc.new_page(width=595, height=842)  # A4 keeps full quality
    doc.new_page(width=780, height=15000)  # one manhwa strip (2026-10-31)
    a4, tall = _render_pdf(doc.tobytes(), dpi=300)

    assert a4.dpi == 300
    assert tall.dpi < 300
    assert tall.width * tall.height <= MAX_PAGE_PIXELS
    image = tall.ensure_image()
    assert abs(image.height - tall.height) <= 1
    assert image.width * image.height <= MAX_PAGE_PIXELS * 1.01


async def test_interrupted_tasks_end_with_error_webhook(db: None) -> None:
    await PrompticTask.get_pymongo_collection().delete_many({})
    lost = await _promptic(TaskStatusEnum.processing)
    done = await _promptic(TaskStatusEnum.completed)
    grace = await _promptic(TaskStatusEnum.processing)
    # Grace-tier rows (types that have the flag) belong to the free queue.
    await PrompticTask.get_pymongo_collection().update_one(
        {"uid": grace.uid}, {"$set": {"is_free_fallback": True}}
    )
    emitted = AsyncMock()
    with patch.object(PrompticTask, "emit_signals", emitted):
        assert await interrupted.fail_interrupted_tasks() == 1
    rows = {
        t.uid: t
        for t in await PrompticTask.find({"uid": {"$in": [lost.uid, done.uid, grace.uid]}}).to_list()
    }
    assert rows[lost.uid].task_status == TaskStatusEnum.error
    assert rows[lost.uid].task_report == interrupted.REPORT
    assert rows[done.uid].task_status == TaskStatusEnum.completed
    assert rows[grace.uid].task_status == TaskStatusEnum.processing


def test_startup_sets_up_every_task_model():
    """
    The server registers discovered models only; the test database registers all.

    PrompticTask was skipped (it inherited the base's abstract flag). Beanie 2.4
    refuses such a model, so ``fail_interrupted_tasks`` stopped the whole server.
    """
    from fastapi_mongo_base.db.mongo import discover_beanie_document_models

    from utils import interrupted

    discovered = discover_beanie_document_models()

    assert [m for m in interrupted._models() if m not in discovered] == []


def test_prompt_tasks_stay_in_the_collection_that_holds_them():
    """Production rows are in TenantUserEntity; another name would hide them."""
    from apps.language.promptic.models import PrompticTask

    assert PrompticTask.Settings.name == "TenantUserEntity"

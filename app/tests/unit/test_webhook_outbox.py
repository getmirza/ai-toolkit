"""A failed customer webhook for a finished task is re-sent until it arrives."""

import json
from datetime import UTC, datetime, timedelta
from uuid import uuid4

import pytest

from apps.transcribe.models import TranscribeTask
from server.config import Settings
from utils import webhook_outbox

pytestmark = pytest.mark.unit
CUSTOMER = "https://customer.example/hooks/mirza"
BOT = "http://mirza-bot-app-1:8000/api/bot/v1/ai/transcribe/webhook/abc"
T0 = datetime(2026, 11, 3, 12, 0, tzinfo=UTC)


@pytest.fixture(autouse=True)
def enabled(monkeypatch):
    monkeypatch.setattr(Settings, "webhook_retry_enabled", True)


@pytest.fixture
async def db(db):
    """Each test starts with an empty outbox (the test database is shared)."""
    await outbox().delete_many({})
    return db


@pytest.fixture
def sent(monkeypatch):
    """Record every retry POST; answer with the next status in ``codes``."""
    calls: list[dict] = []
    codes: list[int] = []

    async def fake_post(url, headers, body):
        calls.append({"url": url, "headers": headers, "body": body})
        return codes.pop(0) if codes else 200

    monkeypatch.setattr(webhook_outbox, "post", fake_post)
    return calls, codes


def outbox():
    return webhook_outbox._collection(TranscribeTask)


async def finished_task(url=CUSTOMER, status="completed"):
    task = TranscribeTask(
        tenant_id="tenant", user_id=str(uuid4()), file_url="https://a.test/x.mp3",
        webhook_url=url, task_status=status, result="hello",
    )  # fmt: skip
    task.uid = str(uuid4())
    return task


async def rows(task):
    return await outbox().find({"task_uid": task.uid}).to_list(None)


async def test_failed_final_webhook_is_stored_with_the_same_body(db):
    task = await finished_task()
    await webhook_outbox.after_final_emit(task, failed=True, extra={})
    [row] = await rows(task)
    assert row["status"] == "pending"
    assert row["url"] == CUSTOMER
    assert row["event_id"] == f"{task.uid}:completed"
    body = json.loads(row["body"])
    assert body["result"] == "hello"
    assert body["task_type"] == "TranscribeTask"


async def test_bot_webhooks_are_never_retried(db):
    task = await finished_task(url=BOT)
    await webhook_outbox.after_final_emit(task, failed=True, extra={})
    assert await rows(task) == []


async def test_success_stores_nothing_and_cancels_an_old_retry(db):
    task = await finished_task()
    await webhook_outbox.after_final_emit(task, failed=False, extra={})
    assert await rows(task) == []

    await webhook_outbox.after_final_emit(task, failed=True, extra={})
    await webhook_outbox.after_final_emit(task, failed=False, extra={})
    [row] = await rows(task)
    assert row["status"] == "superseded"


async def test_a_second_failure_replaces_the_body_without_a_second_row(db):
    task = await finished_task(status="error")
    await webhook_outbox.after_final_emit(task, failed=True, extra={})
    task.task_status = "completed"
    await webhook_outbox.after_final_emit(task, failed=True, extra={})
    [row] = await rows(task)
    assert row["event_id"] == f"{task.uid}:completed"


async def test_switched_off_stores_nothing(db, monkeypatch):
    monkeypatch.setattr(Settings, "webhook_retry_enabled", False)
    task = await finished_task()
    await webhook_outbox.after_final_emit(task, failed=True, extra={})
    assert await rows(task) == []


async def test_retry_waits_then_delivers_with_event_id(db, sent):
    calls, codes = sent
    task = await finished_task()
    await webhook_outbox.after_final_emit(task, failed=True, extra={})
    await outbox().update_one(
        {"task_uid": task.uid},
        {"$set": {"created_at": T0, "next_attempt_at": T0 + timedelta(minutes=1)}},
    )

    # Not due yet: nothing is sent.
    await webhook_outbox.deliver_due(TranscribeTask, now=T0)
    assert calls == []

    # Due, customer answers 503: wait grows to 5 minutes.
    codes.append(503)
    await webhook_outbox.deliver_due(TranscribeTask, now=T0 + timedelta(minutes=1))
    [row] = await rows(task)
    assert row["status"] == "pending"
    assert row["attempts"] == 2
    assert webhook_outbox._utc(row["next_attempt_at"]) == T0 + timedelta(minutes=6)
    assert calls[0]["headers"]["X-Mirza-Event-Id"] == f"{task.uid}:completed"
    assert calls[0]["headers"]["X-Mirza-Delivery-Attempt"] == "2"

    # Next try works.
    await webhook_outbox.deliver_due(TranscribeTask, now=T0 + timedelta(minutes=6))
    [row] = await rows(task)
    assert row["status"] == "delivered"
    assert row["attempts"] == 3
    assert json.loads(calls[1]["body"])["result"] == "hello"


async def test_network_error_counts_as_a_failed_try(db, monkeypatch):
    async def broken(url, headers, body):
        raise ConnectionError("refused")

    monkeypatch.setattr(webhook_outbox, "post", broken)
    task = await finished_task()
    await webhook_outbox.after_final_emit(task, failed=True, extra={})
    await outbox().update_one(
        {"task_uid": task.uid}, {"$set": {"created_at": T0, "next_attempt_at": T0}}
    )
    await webhook_outbox.deliver_due(TranscribeTask, now=T0)
    [row] = await rows(task)
    assert row["status"] == "pending"
    assert "refused" in row["last_error"]


async def test_gives_up_after_24_hours(db, sent):
    _calls, codes = sent
    task = await finished_task()
    await webhook_outbox.after_final_emit(task, failed=True, extra={})
    late = T0 + timedelta(hours=24)
    await outbox().update_one(
        {"task_uid": task.uid}, {"$set": {"created_at": T0, "next_attempt_at": late}}
    )
    codes.append(500)
    await webhook_outbox.deliver_due(TranscribeTask, now=late)
    [row] = await rows(task)
    assert row["status"] == "failed"
    assert row["last_error"] == "HTTP 500"


@pytest.mark.parametrize(
    ("code", "level"),
    [(404, "warning"), (403, "warning"), (500, "error"), (429, "error")],
)
async def test_giving_up_is_an_error_event_only_for_our_side(
    db, sent, monkeypatch, code, level
):
    """A customer's 4xx refusal is a warning; outages and slow answers stay errors."""
    _calls, codes = sent
    task = await finished_task()
    await webhook_outbox.after_final_emit(task, failed=True, extra={})
    late = T0 + timedelta(hours=24)
    await outbox().update_one(
        {"task_uid": task.uid}, {"$set": {"created_at": T0, "next_attempt_at": late}}
    )
    codes.append(code)
    logged: list[str] = []
    monkeypatch.setattr(
        webhook_outbox.logger, "warning", lambda *a, **k: logged.append("warning")
    )
    monkeypatch.setattr(
        webhook_outbox.logger, "error", lambda *a, **k: logged.append("error")
    )

    await webhook_outbox.deliver_due(TranscribeTask, now=late)

    [row] = await rows(task)
    assert row["status"] == "failed"
    assert logged == [level]


def test_wait_grows_and_then_stays():
    waits = [webhook_outbox.next_wait(n).total_seconds() for n in range(1, 10)]
    assert waits[:6] == [60, 300, 900, 3600, 3 * 3600, 6 * 3600]
    assert waits[6:] == [6 * 3600] * 3


async def test_emit_signals_hands_failed_final_webhook_to_outbox(db, monkeypatch):
    """The hook in StoredTaskMixin: a webhook_error during the send means failed."""
    from fastapi_mongo_base.tasks import TaskLogRecord, TaskMixin

    async def library_send(cls, task, *, sync=False, **kwargs):
        task.task_logs.append(
            TaskLogRecord(
                message="boom", log_type="webhook_error", task_status=task.task_status
            )
        )

    monkeypatch.setattr(TaskMixin, "emit_signals", classmethod(library_send))
    seen = {}

    async def spy(task, *, failed, extra):
        seen.update(failed=failed, extra=extra)

    monkeypatch.setattr(webhook_outbox, "after_final_emit", spy)
    task = await finished_task()
    await TranscribeTask.emit_signals(task)
    assert seen == {"failed": True, "extra": {}}


async def test_real_post_sends_body_and_headers(httpx_mock):
    """The real sender (no fake): body and retry headers reach the customer."""
    httpx_mock.add_response(url=CUSTOMER, method="POST", status_code=202)
    status = await webhook_outbox.post(
        CUSTOMER, {"X-Mirza-Event-Id": "t:completed"}, '{"a": 1}'
    )
    assert status == 202
    request = httpx_mock.get_request()
    assert request.content == b'{"a": 1}'
    assert request.headers["X-Mirza-Event-Id"] == "t:completed"


# A customer once registered "http://127.0.0.1:8000/..." (their own machine).
# From our server that address is our own container, so every retry got 404
# for 24 h and then raised one error alert per task (AI-TOOLKIT-26..2A).
LOCAL = "http://127.0.0.1:8000/bchat/mirza/stt-webhook/secret"


@pytest.mark.parametrize(
    "url",
    [LOCAL, "http://localhost:8000/x", "http://[::1]/x", "http://0.0.0.0:80/x"],
)
async def test_local_address_webhooks_are_not_retried(db, url):
    task = await finished_task(url=url)
    await webhook_outbox.after_final_emit(task, failed=True, extra={})
    assert await rows(task) == []


async def test_old_local_address_row_is_closed_without_sending(db, sent, caplog):
    calls, _codes = sent
    task = await finished_task(url=LOCAL)
    await outbox().insert_one({
        "task_uid": task.uid, "url": LOCAL, "status": "pending", "body": "{}",
        "headers": {}, "event_id": f"{task.uid}:completed", "attempts": 3,
        "created_at": T0, "next_attempt_at": T0,
    })  # fmt: skip
    with caplog.at_level("WARNING", logger="utils.webhook_outbox"):
        await webhook_outbox.deliver_due(TranscribeTask, now=T0)
    assert calls == []
    [row] = await rows(task)
    assert row["status"] == "failed"
    assert row["last_error"] == "local address"
    assert not [r for r in caplog.records if r.levelname == "ERROR"]

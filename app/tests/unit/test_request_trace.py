"""Request event log: write, resolve, print, and the steps that feed it."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import httpx
import pytest

from apps.insights import routes as insights_routes
from apps.trace import services
from apps.trace.models import RequestEvent
from apps.trace.schemas import RequestEventCreate
from utils import auth, task_metrics
from utils.billing import finance
from utils.integrations import openrouter
from utils.tracing import new_trace_id, trace_scope

KEY = "test-events-key"


@pytest.fixture(autouse=True)
async def clean(db: None) -> None:
    await RequestEvent.get_pymongo_collection().delete_many({})


@pytest.fixture
def events_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        insights_routes,
        "get_settings",
        lambda: SimpleNamespace(mirza_events_api_key=KEY),
    )


async def _events(trace: str) -> list[dict]:
    await services.drain()
    return await services.events_for(trace)


# ------------------------------------------------------------------ emit


async def test_emit_writes_one_event_under_active_trace() -> None:
    trace = new_trace_id()
    with trace_scope(trace):
        services.emit("quota.check", status="ok", refs=["user:u1"], detail="x" * 500)
    rows = await _events(trace)
    assert [(r["service"], r["step"], r["status"]) for r in rows] == [
        ("ai-toolkit", "quota.check", "ok")
    ]
    assert len(rows[0]["detail"]) == 300


async def test_emit_without_trace_records_nothing() -> None:
    services.emit("quota.check", status="ok")
    await services.drain()
    assert await RequestEvent.get_pymongo_collection().count_documents({}) == 0


async def test_bad_client_label_is_dropped_but_event_kept() -> None:
    trace = new_trace_id()
    services.emit("promptic.start", trace_id=trace, client="Bad Label!")
    rows = await _events(trace)
    assert len(rows) == 1
    assert "client" not in rows[0] or rows[0]["client"] is None


async def test_invalid_event_never_raises() -> None:
    services.emit("Not A Step", trace_id=new_trace_id())
    await services.drain()


async def test_store_failure_is_swallowed(monkeypatch: pytest.MonkeyPatch) -> None:
    async def broken(_events: object) -> int:
        raise RuntimeError

    monkeypatch.setattr(services, "record", broken)
    services.emit("quota.check", trace_id=new_trace_id())
    await services.drain()  # no exception reaches the caller


def test_event_requires_uuid_trace() -> None:
    with pytest.raises(ValueError):
        RequestEventCreate(trace_id="nope", service="bot", step="x")


# ------------------------------------------------------- resolve and read


async def test_resolve_any_handle() -> None:
    trace, other = new_trace_id(), new_trace_id()
    uri = "msg:mirza://telegram/mirzabot/42/1001"
    await services.record([
        {"trace_id": trace, "service": "bot", "step": "message.received",
         "refs": [uri, "task:T1", "purchase:P9", "case:3"]},
        {"trace_id": other, "service": "bot", "step": "x", "refs": ["task:T2"]},
    ])  # fmt: skip
    ref8 = trace.replace("-", "")[-8:]
    assert await services.resolve(trace) == [trace]
    assert await services.resolve(ref8) == [trace]
    assert await services.resolve(ref8.upper()) == [trace]
    assert await services.resolve(uri) == [trace]
    assert await services.resolve("T1") == [trace]
    assert await services.resolve("P9") == [trace]
    assert await services.resolve("3") == [trace]
    assert await services.resolve("task:T2") == [other]
    assert await services.resolve("missing") == []


async def test_trace_includes_child_traces_in_time_order() -> None:
    parent, child = new_trace_id(), new_trace_id()
    t0 = datetime.now(UTC)
    await services.record([
        {"trace_id": parent, "service": "bot", "step": "message.received", "ts": t0},
        {"trace_id": child, "parent_trace_id": parent, "service": "bot",
         "step": "button.summarize", "ts": t0 + timedelta(seconds=5)},
        {"trace_id": parent, "service": "ai-toolkit", "step": "transcribe.done",
         "status": "ok", "ts": t0 + timedelta(seconds=2), "duration_ms": 1900},
    ])  # fmt: skip
    rows = await services.events_for(parent)
    assert [r["step"] for r in rows] == [
        "message.received",
        "transcribe.done",
        "button.summarize",
    ]
    text = services.render(rows)
    lines = text.splitlines()
    assert len(lines) == 3
    fields = lines[1].split(" ")
    assert fields[1] == parent.replace("-", "")[-8:]
    assert fields[2] == "+2.000s"
    assert fields[3:7] == ["ai-toolkit", "transcribe.done", "ok", "1900"]
    assert lines[2].split(" ")[1] == child.replace("-", "")[-8:]


def test_render_empty() -> None:
    assert services.render([]) == ""


def test_render_tokens_and_cost() -> None:
    row = {"ts": datetime(2026, 10, 29, 2, 7, 1, 123000), "trace_id": new_trace_id(),
           "service": "ai-toolkit", "step": "llm.call", "status": "ok",
           "model": "m", "tokens_in": 3, "tokens_out": None, "cost": 0.0125,
           "refs": [], "detail": "status=200 attempt=0"}  # fmt: skip
    line = services.render([row]).strip()
    assert line.startswith("2026-10-29T02:07:01.123Z ")
    assert " m 3/- 0.0125 - status=200 attempt=0" in line


# ------------------------------------------------------------------- API


async def test_api_requires_key(client: httpx.AsyncClient, events_key: None) -> None:
    trace = new_trace_id()
    response = await client.get(f"/trace/{trace}")
    assert response.status_code == 401
    response = await client.get(f"/trace/{trace}", headers={"X-Mirza-Events-Key": "x"})
    assert response.status_code == 401


async def test_api_write_read_resolve(
    client: httpx.AsyncClient, events_key: None
) -> None:
    headers = {"X-Mirza-Events-Key": KEY}
    trace = new_trace_id()
    body = [{"trace_id": trace, "service": "bot", "step": "message.received",
             "refs": ["msg:mirza://bale/mirzabot/7/8"], "client": "bot"}]  # fmt: skip
    response = await client.post("/trace/events", json=body, headers=headers)
    assert response.status_code == 202, response.text
    assert response.json() == {"written": 1}

    text = await client.get(f"/trace/{trace}", headers=headers)
    assert text.status_code == 200
    assert text.headers["content-type"].startswith("text/plain")
    assert " bot message.received info " in text.text

    data = await client.get(f"/trace/{trace}?format=json", headers=headers)
    assert data.json()["events"][0]["client"] == "bot"

    found = await client.get(
        "/trace/resolve", params={"handle": "msg:mirza://bale/mirzabot/7/8"},
        headers=headers,
    )  # fmt: skip
    assert found.json() == {"trace_ids": [trace]}

    bad = await client.get("/trace/not-a-uuid", headers=headers)
    assert bad.status_code == 422


async def test_api_rejects_content_shaped_events(
    client: httpx.AsyncClient, events_key: None
) -> None:
    headers = {"X-Mirza-Events-Key": KEY}
    body = [{"trace_id": new_trace_id(), "service": "bot", "step": "x",
             "refs": ["this has spaces in it"]}]  # fmt: skip
    response = await client.post("/trace/events", json=body, headers=headers)
    assert response.status_code == 422


# ------------------------------------------------------------- task steps


class PrompticTask:  # task_metrics labels tasks by class name
    def __init__(self, **meta: object) -> None:
        self.uid = "task-1"
        self.meta_data = meta
        self.task_timeline = None
        self.task_status = "processing"
        self.task_report = None
        self.task_logs: list = []
        self.created_at = datetime.now(UTC)
        self.webhook_url = None


async def test_task_start_done_and_webhook_events() -> None:
    trace, parent = new_trace_id(), new_trace_id()
    task = PrompticTask(trace_id=trace, parent_trace_id=parent, client="bot",
                        task_uid="transcribe-1")  # fmt: skip
    task_metrics.on_transition(task)
    task_metrics.on_transition(task)  # second processing mark: no new event
    task.task_status = "error"
    task.task_report = "download failed https://s3/f.mp3?token=abcdef1234567890 (403)"
    task_metrics.on_transition(task)
    task_metrics.record_webhook(task, 0.25, 0)
    rows = await _events(trace)
    assert [(r["step"], r["status"]) for r in rows] == [
        ("promptic.start", "start"),
        ("promptic.done", "fail"),
        ("promptic.webhook", "skip"),
    ]
    assert rows[0]["refs"] == ["task:task-1", "task:transcribe-1"]
    assert rows[0]["parent_trace_id"] == parent
    assert rows[0]["client"] == "bot"
    assert "abcdef1234567890" not in rows[1]["detail"]


async def test_task_webhook_ok_event() -> None:
    trace = new_trace_id()
    task = PrompticTask(trace_id=trace, webhook_url="http://mirza-bot/x")
    task.webhook_url = "http://mirza-bot/x"
    task.task_status = "completed"
    task_metrics.on_transition(task)
    task_metrics.record_webhook(task, 0.25, 0)
    rows = await _events(trace)
    assert [(r["step"], r["status"], r.get("duration_ms")) for r in rows][-1] == (
        "promptic.webhook",
        "ok",
        250,
    )


async def test_new_task_keeps_active_trace() -> None:
    from apps.language.promptic.models import PrompticTask as Stored

    trace = new_trace_id()
    with trace_scope(trace):
        task = await Stored.create_item({
            "prompt_name": "summarize", "user_id": "u1", "tenant_id": "t1",
            "idempotency_key": new_trace_id(),
            "meta_data": {"source": "dictation", "client": "qalam"},
        })  # fmt: skip
    assert task.meta_data["trace_id"] == trace
    assert task.meta_data["client"] == "qalam"

    own = new_trace_id()
    with trace_scope(trace):
        task = await Stored.create_item({
            "prompt_name": "summarize", "user_id": "u1", "tenant_id": "t1",
            "idempotency_key": new_trace_id(),
            "meta_data": {"trace_id": own},
        })  # fmt: skip
    assert task.meta_data["trace_id"] == own


async def test_loaded_task_is_not_restamped() -> None:
    from apps.language.promptic.models import PrompticTask as Stored

    task = await Stored.create_item({
        "prompt_name": "summarize", "user_id": "u1", "tenant_id": "t1",
        "idempotency_key": new_trace_id(), "meta_data": {"source": "old"},
    })  # fmt: skip
    assert "trace_id" not in task.meta_data  # created outside any request
    with trace_scope(new_trace_id()):
        loaded = await Stored.get_item(uid=task.uid, user_id="u1", tenant_id="t1")
    assert loaded is not None
    assert "trace_id" not in (loaded.meta_data or {})


# ------------------------------------------------------------- client


@pytest.mark.parametrize(
    ("headers", "user", "expected"),
    [
        ({"x-mirza-client": "Qalam"}, None, "qalam"),
        ({"x-mirza-client": "evil app"}, None, "user"),
        ({"x-api-key": "k"}, None, "api_key"),
        ({}, None, "user"),
    ],
)
def test_request_client(headers: dict, user: object, expected: str) -> None:
    assert auth.request_client(SimpleNamespace(headers=headers), user) == expected


def test_request_client_service_acting_for_users(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(auth, "can_act_on_behalf", lambda _user: True)
    request = SimpleNamespace(headers={"x-api-key": "k"})
    assert auth.request_client(request, object()) == "service"


# ------------------------------------------------------- LLM and billing


async def test_llm_call_event_has_model_tokens_and_cost() -> None:
    trace = new_trace_id()
    with trace_scope(trace):
        call = openrouter._LlmCall(requested_model="chain-a", url="http://omniroute/v1")
        call.observe_payload({"model": "served-b", "id": "r1",
                              "usage": {"prompt_tokens": 12, "completion_tokens": 30,
                                        "cost": 0.004}})  # fmt: skip
        call.status = 200
        call.finish()
        call.finish()  # logged once
    rows = await _events(trace)
    assert len(rows) == 1
    row = rows[0]
    assert (row["step"], row["status"], row["model"]) == ("llm.call", "ok", "served-b")
    assert (row["tokens_in"], row["tokens_out"], row["cost"]) == (12, 30, 0.004)
    assert row["detail"].startswith("status=200 ")


async def test_llm_call_failure_event() -> None:
    trace = new_trace_id()
    with trace_scope(trace):
        call = openrouter._LlmCall(requested_model="chain-a", url="http://omniroute/v1")
        call.finish(error=TimeoutError("slow"))
    rows = await _events(trace)
    assert (rows[0]["status"], rows[0]["model"]) == ("fail", "chain-a")
    assert "error=" in rows[0]["detail"]


def test_usage_ignores_bad_values() -> None:
    call = openrouter._LlmCall(requested_model="m", url="http://x/v1")
    call.observe_usage({"prompt_tokens": True, "completion_tokens": -1, "cost": "1"})
    call.observe_usage(None)
    assert (call.tokens_in, call.tokens_out, call.cost) == (None, None, None)


async def test_quota_check_events(monkeypatch: pytest.MonkeyPatch) -> None:
    from decimal import Decimal

    async def quota(*_a: object, **_k: object) -> Decimal:
        return Decimal("5")

    monkeypatch.setattr(finance, "get_quota", quota)
    trace = new_trace_id()
    with trace_scope(trace):
        await finance.check_quota("u1", 2.0)
        await finance.check_quota("u1", 9.0, raise_exception=False)
    rows = await _events(trace)
    assert [(r["step"], r["status"]) for r in rows] == [
        ("quota.check", "ok"),
        ("quota.check", "fail"),
    ]
    assert rows[1]["detail"] == "need=9 have=5"
    assert rows[1]["refs"] == ["user:u1"]

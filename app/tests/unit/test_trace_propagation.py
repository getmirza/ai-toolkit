"""
Trace-ID continuity in ai-toolkit: real app ingress, task creation, provider
webhook, queued worker, finance metering, and the realtime WebSocket.
Shared adapter behaviour lives in ``tests/test_tracing.py``.
"""

from __future__ import annotations

import logging
import re
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient
from pydantic import BaseModel
from starlette.websockets import WebSocketDisconnect

from apps.transcribe import realtime, routes as transcribe_routes
from server.config import Settings
from server.server import app as fastapi_app
from utils import task_routes
from utils.billing import finance
from utils.free_fallback import queue, worker
from utils.tracing import get_trace_id, trace_scope

UUID7 = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-7[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")
STORED = "0192f3a4-5b6c-7d8e-9f01-23456789abcd"
INBOUND = "0192f3a4-5b6c-7d8e-9f01-23456789eeee"


@pytest.fixture
def wire(monkeypatch: pytest.MonkeyPatch) -> list[httpx.Request]:
    calls: list[httpx.Request] = []

    async def handle(self: object, request: httpx.Request) -> httpx.Response:
        calls.append(request)
        return httpx.Response(200, json={}, request=request)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    return calls


@pytest.mark.unit
def test_real_app_mints_echoes_and_replaces() -> None:
    client = TestClient(fastapi_app)
    assert UUID7.match(client.get("/health").headers["X-Trace-ID"])
    assert client.get("/health", headers={"X-Trace-ID": INBOUND}).headers["X-Trace-ID"] == INBOUND
    bad = client.get("/health", headers={"X-Trace-ID": "x" * 300}).headers["X-Trace-ID"]
    assert UUID7.match(bad)


@pytest.mark.unit
def test_realtime_ws_unauthorized_close_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO)
    with patch.object(realtime, "authenticate_websocket", side_effect=realtime.USSOException(401, "no")):
        with pytest.raises(WebSocketDisconnect) as closed:
            with TestClient(fastapi_app).websocket_connect(
                "/api/ai/v1/transcribes/realtime", headers={"X-Trace-ID": INBOUND}
            ):
                pass
    assert closed.value.code == 4401 or "handshake rejected" in caplog.text
    assert "handshake rejected" in caplog.text


@pytest.mark.unit
def test_realtime_ws_accept_echoes_trace_and_errors_without_secrets(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    monkeypatch.setattr(Settings, "soniox_api_key", "", raising=False)
    with patch.object(realtime, "authenticate_websocket", return_value=SimpleNamespace(uid="user-1")):
        with TestClient(fastapi_app).websocket_connect(
            "/api/ai/v1/transcribes/realtime", headers={"X-Trace-ID": INBOUND}
        ) as ws:
            sent = {bytes(k).lower(): bytes(v).decode() for k, v in ws.extra_headers}
            assert sent[b"x-trace-id"] == INBOUND
            assert ws.receive_json()["type"] == "error"


class _Create(BaseModel):
    user_id: str | None = None
    workspace_id: str | None = None
    meta_data: dict | None = None


@pytest.mark.unit
async def test_created_task_stores_the_active_trace_in_meta_data() -> None:
    created = SimpleNamespace(start_processing=AsyncMock())
    model = SimpleNamespace(create_item=AsyncMock(return_value=created), model_fields={})
    router = SimpleNamespace(model=model, get_user=AsyncMock(return_value=SimpleNamespace()))
    with (
        patch.object(task_routes.auth, "authorize_create_on_behalf", new=AsyncMock()),
        patch.object(task_routes, "require_tenant_id", return_value="t1"),
        patch.object(task_routes, "require_user_id", return_value="u1"),
        trace_scope(STORED),
    ):
        await task_routes.create_and_start_task(
            router, SimpleNamespace(), _Create(meta_data={"chat_id": 7}), SimpleNamespace(add_task=lambda *_: None)
        )
    stored = model.create_item.await_args.args[0]["meta_data"]
    assert stored == {"chat_id": 7, "trace_id": STORED, "client": "user"}


@pytest.mark.unit
async def test_soniox_webhook_continues_the_trace_stored_on_the_task() -> None:
    task = SimpleNamespace(meta_data={"trace_id": STORED})
    with (
        patch.object(transcribe_routes.TranscribeTask, "find_one", new=AsyncMock(return_value=task)),
        trace_scope(INBOUND),  # ingress ID minted for the provider's request
    ):
        await transcribe_routes._get_task_for_webhook("uid-1")
        assert get_trace_id() == STORED


@pytest.mark.unit
async def test_queued_free_fallback_job_runs_under_its_creating_trace() -> None:
    with trace_scope(STORED):
        job = queue.FreeFallbackJob(capability="ocr", task_uid="t1", scope="u1")
    assert job.trace_id == STORED
    assert queue.FreeFallbackJob.model_validate_json(job.model_dump_json()).trace_id == STORED

    seen: list[str | None] = []

    async def handler(task_uid: str) -> None:
        seen.append(get_trace_id())

    fw = worker.FreeFallbackWorker(slots=1)
    with (
        patch.object(worker, "resolve_handler", return_value=handler),
        patch.object(worker.FreeFallbackWorker, "_ack", new=AsyncMock()),
        patch.object(queue, "parse_job", return_value=job),
    ):
        await fw._run_reserved(AsyncMock(), "raw")
    assert seen == [STORED]
    assert get_trace_id() is None


@pytest.mark.unit
async def test_legacy_queue_job_without_trace_still_parses() -> None:
    legacy = '{"capability":"ocr","task_uid":"t1","scope":"u1","enqueued_at":"2026-01-01T00:00:00Z"}'
    assert queue.FreeFallbackJob.model_validate_json(legacy).trace_id is None


@pytest.mark.unit
async def test_finance_metering_call_carries_trace_and_keeps_service_auth(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wire: list[httpx.Request] = []
    monkeypatch.setattr(Settings, "finance_api_key", "svc-secret-key")
    monkeypatch.setattr(Settings, "finance_base_url", "http://saas:8000/api/saas/v1/")
    usage = {
        "uid": "usage-1", "user_id": "u1", "amount": "1", "asset": "coin",
        "created_at": "2026-01-01T00:00:00Z", "updated_at": "2026-01-01T00:00:00Z",
    }

    async def handle(self: object, request: httpx.Request) -> httpx.Response:
        wire.append(request)
        return httpx.Response(200, json=usage, request=request)

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", handle)
    with trace_scope(STORED):
        try:
            await finance.meter_cost("u1", 1.0, {"service": "ocr", "task_uid": "t1"})
        except Exception:  # response schema details are not under test
            pass
    request = wire[0]
    assert request.url.host == "saas"
    assert request.headers["X-Trace-ID"] == STORED
    assert request.headers["x-api-key"] == "svc-secret-key"

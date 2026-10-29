"""Repeat real API submissions without fetching or billing the content twice."""

from types import SimpleNamespace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from apps.transcribe.models import TranscribeTask
from apps.transcribe.routes import TranscribeRouter
from utils.task_routes import AbstractTaskUSSORouter

pytestmark = pytest.mark.integration


async def test_duplicate_api_submission_preserves_each_callback(client, monkeypatch):
    owner = str(uuid4())
    user = SimpleNamespace(uid=owner, tenant_id="tenant", workspace_id="workspace")
    monkeypatch.setattr(AbstractTaskUSSORouter, "get_user", AsyncMock(return_value=user))
    monkeypatch.setattr(AbstractTaskUSSORouter, "authorize", AsyncMock())
    emit = AsyncMock()
    monkeypatch.setattr(TranscribeTask, "emit_signals", emit)
    starts = []

    async def process(task, **kwargs):
        starts.append(task.uid)
        task.result = "persisted transcript"
        task.task_status = "completed"
        await task.save()

    monkeypatch.setattr(TranscribeTask, "start_processing", process)
    monkeypatch.setattr("apps.transcribe.routes.eta.attach", AsyncMock())
    url = "https://x.com/user/status/2111811360002564501"
    first = await client.post("/transcribes", json={
        "file_url": url, "webhook_url": "https://callback.test/first",
        "meta_data": {"chat_id": "first"},
    })
    assert first.status_code == 201, first.text
    second = await client.post("/transcribes", json={
        "file_url": url + "?s=20", "webhook_url": "https://callback.test/second",
        "meta_data": {"chat_id": "second", "user_prompt": "summarize differently"},
    })
    assert second.status_code == 201, second.text
    assert len(starts) == 1
    first_id, second_id = first.json()["uid"], second.json()["uid"]
    assert first_id != second_id
    cached = await TranscribeTask.find_one({"uid": second_id})
    assert cached.task_status == "completed"
    assert cached.result == "persisted transcript"
    assert cached.webhook_url == "https://callback.test/second"
    assert cached.meta_data["chat_id"] == "second"
    assert cached.meta_data["user_prompt"] == "summarize differently"
    assert cached.usage_amount == 0
    emit.assert_awaited_once()
    blocking = await client.post("/transcribes?blocking=true", json={"file_url": url})
    assert blocking.status_code == 201, blocking.text
    assert blocking.json()["task_status"] == "completed"
    assert blocking.json()["result"] == "persisted transcript"
    assert len(starts) == 1
    refreshed = await client.post("/transcribes?refresh=true", json={"file_url": url})
    assert refreshed.status_code == 201, refreshed.text
    assert len(starts) == 2


async def test_unauthorized_duplicate_does_not_reveal_cached_content(client, monkeypatch):
    async def reject(*args, **kwargs):
        from fastapi import HTTPException

        raise HTTPException(status_code=401)

    monkeypatch.setattr(TranscribeRouter, "get_user", reject)
    response = await client.post("/transcribes", json={"file_url": "https://x.com/user/status/2111811360002564501"})
    assert response.status_code == 401

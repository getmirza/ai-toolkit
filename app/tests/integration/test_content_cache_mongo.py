"""Optional real-Mongo contention test; run against disposable test Mongo only."""

import asyncio
import os
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
import pytest_asyncio
from beanie import init_beanie
from pymongo import AsyncMongoClient

from apps.transcribe.models import TranscribeTask
from utils import content_cache

pytestmark = [
    pytest.mark.integration,
    pytest.mark.skipif(not os.getenv("CONTENT_CACHE_TEST_MONGO"), reason="requires disposable Mongo"),
]


@pytest_asyncio.fixture(scope="session", loop_scope="session")
async def cache_database():
    client = AsyncMongoClient(os.environ["CONTENT_CACHE_TEST_MONGO"])
    name = f"content_cache_check_{uuid4().hex}"
    await init_beanie(database=client[name], document_models=list(content_cache._models()))
    await content_cache.init_indexes()
    yield name
    await client.drop_database(name)
    await client.close()


@pytest.mark.asyncio(loop_scope="session")
async def test_real_mongo_elects_one_producer_and_completes_each_follower_once(
    cache_database, monkeypatch
):
    emit = AsyncMock()
    monkeypatch.setattr(TranscribeTask, "emit_signals", emit)
    tasks = await asyncio.gather(*(
        TranscribeTask.create_item({
            "tenant_id": "test", "user_id": "owner", "workspace_id": "workspace",
            "file_url": "https://x.com/user/status/2111811360002564501?s=20",
            "meta_data": {"chat_id": str(i)},
        }) for i in range(32)
    ))
    reused = await asyncio.gather(*(content_cache.reuse_or_register(task) for task in tasks))
    assert reused.count(False) == 1
    source = tasks[reused.index(False)]
    source.task_status, source.result = "completed", "shared content"
    await source.save()
    await asyncio.gather(content_cache.reconcile_once(), content_cache.reconcile_once())
    assert emit.await_count == 31
    for task in tasks:
        saved = await TranscribeTask.get(task.id)
        assert saved.result == "shared content"
        assert saved.task_status == "completed"
        assert saved.meta_data["chat_id"] == task.meta_data["chat_id"]

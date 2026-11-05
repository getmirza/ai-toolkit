"""The backfill script reports without changing anything unless told to."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from scripts import offload_inline_sources as script

pytestmark = pytest.mark.unit


class FakeCollection:
    def __init__(self, docs):
        self.docs = docs
        self.update_one = AsyncMock()

    async def aggregate(self, _pipeline):
        async def rows():
            for doc in self.docs:
                yield {"uid": doc["uid"], "chars": len(doc["file_url"])}

        return rows()

    async def find_one(self, query, _projection):
        return next((d for d in self.docs if d["uid"] == query["uid"]), None)


def fake_model(docs):
    collection = FakeCollection(docs)
    model = SimpleNamespace(__name__="Fake", get_pymongo_collection=lambda: collection)
    return model, collection


DOCS = [
    {"uid": "a", "user_id": "u", "file_url": "data:audio/wav;base64,QUJD"},
    {"uid": "b", "user_id": "u", "file_url": "data:audio/wav;base64,REVG"},
]


async def test_report_lists_sizes_and_writes_nothing():
    model, collection = fake_model(DOCS)

    rows = await script.report(model)

    assert [r["uid"] for r in rows] == ["a", "b"]
    collection.update_one.assert_not_called()


async def test_apply_replaces_with_reference_and_skips_failures(monkeypatch):
    model, collection = fake_model(DOCS)

    async def offload(url, **_kwargs):
        return "media:x" if url.endswith("QUJD") else url

    monkeypatch.setattr(script, "offload_data_url", offload)

    await script.apply(model, await script.report(model))

    collection.update_one.assert_awaited_once()
    query, change = collection.update_one.await_args.args
    assert query["uid"] == "a"
    assert change == {"$set": {"file_url": "media:x"}}

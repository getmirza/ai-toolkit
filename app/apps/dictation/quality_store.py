"""Private, content-free keyboard windows. No account or debug trace linkage."""

from datetime import UTC, datetime

from pymongo import AsyncMongoClient
from pymongo.asynchronous.collection import AsyncCollection

from server.config import Settings

from .quality import ProductTyping, ProductVoice

_client = None
_ready = False
RETENTION_DAYS = 35


async def collection() -> AsyncCollection:
    """Initialize the TTL index before allowing the first write."""
    global _client, _ready
    if _client is None:
        _client = AsyncMongoClient(
            Settings.mongo_uri, serverSelectionTimeoutMS=3000, timeoutMS=5000
        )
    coll = _client["keyboard_quality"]["windows"]
    if not _ready:
        await coll.create_index("created_at", expireAfterSeconds=RETENTION_DAYS * 86400)
        _ready = True
    return coll


async def persist(items: list[ProductTyping | ProductVoice]) -> None:
    """Atomic per item. A partial batch can safely be retried after a timeout."""
    coll = await collection()
    now = datetime.now(UTC)
    for item in items:
        doc = item.model_dump(by_alias=True, exclude={"id"})
        doc["created_at"] = now
        await coll.update_one(
            {"_id": item.id.lower()}, {"$setOnInsert": doc}, upsert=True
        )

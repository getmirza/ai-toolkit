"""MongoDB store for request events (expires after 14 days)."""

from typing import ClassVar

from fastapi_mongo_base.models import BaseEntity
from pymongo import ASCENDING, IndexModel

from .schemas import RETENTION_DAYS, RequestEventSchema


class RequestEvent(RequestEventSchema, BaseEntity):
    """Append-only; Mongo's TTL monitor deletes rows 14 days after ``ts``."""

    class Settings:
        """Lookup by trace, by child trace and by reference; TTL on ``ts``."""

        indexes: ClassVar[list[IndexModel]] = [
            *BaseEntity.Settings.indexes,
            IndexModel([("trace_id", ASCENDING), ("ts", ASCENDING)]),
            IndexModel([("parent_trace_id", ASCENDING)], sparse=True),
            IndexModel([("refs", ASCENDING)]),
            IndexModel(
                [("ts", ASCENDING)],
                expireAfterSeconds=RETENTION_DAYS * 86400,
                name="ts_ttl",
            ),
        ]

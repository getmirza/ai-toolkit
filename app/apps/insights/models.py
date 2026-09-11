"""MongoDB model for the append-only Mirza event stream."""

from typing import ClassVar

from fastapi_mongo_base.models import TenantUserEntity
from pymongo import ASCENDING, DESCENDING, IndexModel

from .schemas import InsightEventSchema


class InsightEvent(InsightEventSchema, TenantUserEntity):
    """Append-only event used by operations, support, and product learning."""

    class Settings:
        """Indexes for per-job diagnostics and reporting windows."""

        indexes: ClassVar[list[IndexModel]] = [
            *TenantUserEntity.Settings.indexes,
            IndexModel([("job_id", ASCENDING), ("occurred_at", DESCENDING)]),
            IndexModel([("event_type", ASCENDING), ("occurred_at", DESCENDING)]),
            IndexModel([("workspace_id", ASCENDING), ("occurred_at", DESCENDING)]),
        ]

"""Models for promptic task management."""

from typing import ClassVar

from fastapi_mongo_base.models import TenantUserEntity
from pymongo import ASCENDING, IndexModel

from .schemas import PrompticSchema


class PrompticTask(TenantUserEntity, PrompticSchema):
    """Promptic task for prompt template invocations."""

    class Settings(TenantUserEntity.Settings):
        """Beanie document settings with promptic indexes."""

        # The base Settings is abstract; inheriting that would drop this model from
        # the startup model discovery (fastapi_mongo_base.db.mongo).
        __abstract__ = False
        # Without discovery the model used its parent's collection, so production
        # tasks are stored there. Keep the name, or those tasks disappear.
        name = "TenantUserEntity"
        indexes: ClassVar[list[IndexModel]] = [
            *TenantUserEntity.Settings.indexes,
            IndexModel([("idempotency_key", ASCENDING)]),
            IndexModel([("task_status", ASCENDING)]),
        ]

    @property
    def webhook_exclude_fields(self) -> set[str]:
        """Exclude large fields from webhook payload."""
        return {"input_variables", "task_logs", "webhook_custom_headers"}

    async def start_processing(self, **_kwargs: object) -> None:
        """Start background processing of the prompt template."""
        from utils.task_limits import task_slot

        from . import services

        await self.mark_processing()
        async with task_slot(self):
            await services.process_promptic(
                self,
                force_restart=bool(_kwargs.get("force_restart")),
                sync=bool(_kwargs.get("sync")),
            )

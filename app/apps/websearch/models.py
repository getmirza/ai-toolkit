"""Web search task model."""

from fastapi_mongo_base.models import TenantUserEntity

from .schemas import WebSearchTaskSchema


class WebSearchTask(TenantUserEntity, WebSearchTaskSchema):
    """Beanie document for a web search task."""

    async def start_processing(self, **_kwargs: object) -> None:
        """Run the web search for this task."""
        from utils.task_limits import task_slot

        from . import services

        await self.mark_processing()
        async with task_slot(self):
            await services.process_search(self)

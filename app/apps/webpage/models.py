"""Webpage extraction task model."""

from fastapi_mongo_base.models import TenantUserEntity

from .schemas import WebpageTaskSchema


class WebpageTask(TenantUserEntity, WebpageTaskSchema):
    """Webpage extraction task entity."""

    async def start_processing(self, **_kwargs: object) -> None:
        """Start processing the webpage extraction task."""
        from utils.task_limits import task_slot

        from . import services

        await self.mark_processing()
        async with task_slot(self):
            await services.process_webpage(self)

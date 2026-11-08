"""Imagination task model."""

from fastapi_mongo_base.models import TenantUserEntity

from .schemas import ImaginationTaskSchema


class ImaginationTask(TenantUserEntity, ImaginationTaskSchema):
    """Beanie document for an image-generation task."""

    async def start_processing(self, **_kwargs: object) -> None:
        """Run image generation for this task."""
        from utils.task_limits import task_slot

        from . import services

        await self.mark_processing()
        async with task_slot(self):
            await services.process_imagination(self)

"""Conversion task Beanie model."""

from fastapi_mongo_base.models import TenantUserEntity
from fastapi_mongo_base.tasks import TaskStatusEnum

from .task_schemas import ConversionTaskSchema


class ConversionTask(TenantUserEntity, ConversionTaskSchema):
    """Background conversion: Media URI → Artifacts → webhook."""

    async def start_processing(self, **_kwargs: object) -> None:
        """Run from-media conversion pipeline."""
        from utils.task_limits import task_slot

        from . import task_services

        self.task_status = TaskStatusEnum.processing
        await self.save()
        async with task_slot(self):
            await task_services.process_conversion_from_media(self)

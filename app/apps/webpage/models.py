"""Webpage extraction task model."""

from fastapi_mongo_base.models import TenantUserEntity
from fastapi_mongo_base.tasks import TaskStatusEnum

from .schemas import WebpageTaskSchema


class WebpageTask(TenantUserEntity, WebpageTaskSchema):
    """Webpage extraction task entity."""

    async def start_processing(self, **_kwargs: object) -> None:
        """Start processing the webpage extraction task."""
        from . import services

        self.task_status = TaskStatusEnum.processing
        await services.process_webpage(self)

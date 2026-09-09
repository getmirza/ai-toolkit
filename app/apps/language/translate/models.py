"""Translation task model definition."""

from fastapi_mongo_base.models import TenantUserEntity
from fastapi_mongo_base.tasks import TaskStatusEnum

from .schemas import TranslateSchema


class TranslateTask(TenantUserEntity, TranslateSchema):
    """Translation task entity for converting text between languages."""

    async def start_processing(self, **_kwargs: object) -> None:
        """Start processing the translation task asynchronously."""
        from . import services

        self.task_status = TaskStatusEnum.processing
        await services.process_translate(self)

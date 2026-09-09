"""Transcribe task model definition."""

from fastapi_mongo_base.models import TenantUserEntity
from fastapi_mongo_base.tasks import TaskStatusEnum

from .schemas import TranscribeTaskSchema


class TranscribeTask(TenantUserEntity, TranscribeTaskSchema):
    """Transcription task entity for converting audio to text."""

    async def start_processing(self, **_kwargs: object) -> None:
        """Start processing the transcription task asynchronously."""
        from . import services

        self.task_status = TaskStatusEnum.processing
        await services.process_transcribe(
            self,
            force_restart=bool(_kwargs.get("force_restart")),
            sync=bool(_kwargs.get("sync")),
        )

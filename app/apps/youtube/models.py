"""YouTube transcription task model."""

from fastapi_mongo_base.models import TenantUserEntity

from .schemas import YoutubeTranscriptTaskSchema


class YoutubeTranscriptTask(TenantUserEntity, YoutubeTranscriptTaskSchema):
    """YouTube transcription task entity."""

    @property
    def webhook_exclude_fields(self) -> set[str]:
        """Keep subtitle data out of the webhook payload."""
        return {"subtitle_cues", "subtitle_exports"}

    async def start_processing(self, **_kwargs: object) -> None:
        """Start processing the YouTube transcription task."""
        from utils.task_limits import task_slot

        from . import services

        await self.mark_processing()
        async with task_slot(self):
            await services.process_youtube(self)

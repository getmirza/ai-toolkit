"""Text-to-speech task model."""

from fastapi_mongo_base.models import TenantUserEntity

from .schemas import TextToSpeechTaskSchema


class TextToSpeechTask(TenantUserEntity, TextToSpeechTaskSchema):
    """Text-to-speech task entity."""

    async def start_processing(self, **_kwargs: object) -> None:
        """Start processing the text-to-speech task."""
        from utils.task_limits import task_slot

        from . import services

        await self.mark_processing()
        async with task_slot(self):
            await services.process_tts(self)

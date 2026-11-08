"""Video generation task model."""

from fastapi_mongo_base.models import TenantUserEntity

from .schemas import VideoGenTaskSchema


class VideoGenTask(TenantUserEntity, VideoGenTaskSchema):
    """Video generation task entity."""

    async def start_processing(self, **_kwargs: object) -> None:
        """Start processing the video generation task."""
        from utils.task_limits import task_slot

        from . import services

        await self.mark_processing()
        async with task_slot(self):
            await services.process_video(self)

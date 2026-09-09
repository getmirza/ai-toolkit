"""Video generation API routes for video task management."""

from typing import cast

from fastapi import BackgroundTasks, Request

from utils.task_routes import (
    AbstractTaskUSSORouter,
    bind_router,
    create_and_start_task,
)

from .models import VideoGenTask
from .schemas import VideoGenTaskSchema, VideoGenTaskSchemaCreate


class VideoGenRouter(AbstractTaskUSSORouter):
    """Router for video generation task management endpoints."""

    model = VideoGenTask
    schema = VideoGenTaskSchema

    def __init__(self) -> None:
        """Initialize the video generation router with auth and configuration."""
        super().__init__(
            user_dependency=None,
            draftable=False,
            prefix="/video",
            tags=["Video Generation"],
        )

    def config_routes(self, **kwargs: object) -> None:
        """Configure video generation-specific API routes."""
        super().config_routes(
            create_route=False,
            update_route=False,
            webhook_route=False,
            **kwargs,
        )
        self.add_typed_create_route(self.create_videogen_item)

    async def create_videogen_item(
        self,
        request: Request,
        data: VideoGenTaskSchemaCreate,
        background_tasks: BackgroundTasks,
        blocking: bool = False,
    ) -> VideoGenTask:
        """Create a new video generation task."""
        item = await create_and_start_task(
            self, request, data, background_tasks, blocking=blocking
        )
        return cast(VideoGenTask, item)


router = bind_router(VideoGenRouter)

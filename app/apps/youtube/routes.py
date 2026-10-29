"""YouTube transcription API routes for transcript task management."""

import json
from typing import cast

from fastapi import BackgroundTasks, Request
from fastapi.responses import PlainTextResponse, Response

from utils.task_routes import (
    AbstractTaskUSSORouter,
    bind_router,
    create_and_start_task,
)

from .models import YoutubeTranscriptTask
from .schemas import YoutubeTranscriptTaskSchema, YoutubeTranscriptTaskSchemaCreate


class YoutubeRouter(AbstractTaskUSSORouter):
    """Router for YouTube transcription task management endpoints."""

    model = YoutubeTranscriptTask
    schema = YoutubeTranscriptTaskSchema

    def __init__(self) -> None:
        """Initialize the YouTube router with authentication and configuration."""
        super().__init__(
            user_dependency=None,
            draftable=False,
            prefix="/youtube",
            tags=["YouTube"],
        )

    def config_routes(self, **kwargs: object) -> None:
        """Configure YouTube-specific API routes."""
        super().config_routes(
            create_route=False,
            update_route=False,
            webhook_route=False,
            **kwargs,
        )
        self.add_typed_create_route(self.create_youtube_item)
        self.router.add_api_route("/{uid}/result", self.get_result, methods=["GET"])

    async def create_youtube_item(
        self,
        request: Request,
        data: YoutubeTranscriptTaskSchemaCreate,
        background_tasks: BackgroundTasks,
        blocking: bool = False,
        refresh: bool = False,
    ) -> YoutubeTranscriptTask:
        """Create a new YouTube transcription task."""
        item = await create_and_start_task(
            self, request, data, background_tasks, blocking=blocking, refresh=refresh
        )
        return cast(YoutubeTranscriptTask, item)

    async def get_result(self, request: Request, uid: str) -> Response:
        """Retrieve the result of a completed YouTube transcription task."""
        task: YoutubeTranscriptTask = await self.retrieve_item(request, uid)

        if task.task_status != "completed":
            return PlainTextResponse(
                "No result available, please wait for the task to complete.",
            )

        return Response(
            content=json.dumps({"video_id": task.video_id, "transcript": task.result}),
            media_type="application/json",
        )


router = bind_router(YoutubeRouter)

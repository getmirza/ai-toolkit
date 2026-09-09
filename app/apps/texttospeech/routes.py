"""Text-to-speech API routes for TTS task management."""

import base64
from typing import cast

from fastapi import BackgroundTasks, Request

from utils.task_routes import (
    AbstractTaskUSSORouter,
    bind_router,
    create_and_start_task,
)

from .models import TextToSpeechTask
from .schemas import TextToSpeechTaskSchema, TextToSpeechTaskSchemaCreate


class TextToSpeechRouter(AbstractTaskUSSORouter):
    """Router for text-to-speech task management endpoints."""

    model = TextToSpeechTask
    schema = TextToSpeechTaskSchema

    def __init__(self) -> None:
        """Initialize the text-to-speech router with auth and configuration."""
        super().__init__(
            user_dependency=None,
            draftable=False,
            prefix="/text-to-speech",
            tags=["Text to Speech"],
        )

    def config_routes(self, **kwargs: object) -> None:
        """Configure text-to-speech-specific API routes."""
        super().config_routes(
            create_route=False,
            update_route=False,
            webhook_route=False,
            **kwargs,
        )
        self.add_typed_create_route(self.create_tts_item)
        self.router.add_api_route("/{uid}/result", self.get_result, methods=["GET"])

    async def create_tts_item(
        self,
        request: Request,
        data: TextToSpeechTaskSchemaCreate,
        background_tasks: BackgroundTasks,
        blocking: bool = False,
    ) -> TextToSpeechTask:
        """Create a new text-to-speech task."""
        item = await create_and_start_task(
            self, request, data, background_tasks, blocking=blocking
        )
        return cast(TextToSpeechTask, item)

    async def get_result(self, request: Request, uid: str) -> dict:
        """Retrieve the result of a completed text-to-speech task."""
        task: TextToSpeechTask = await self.retrieve_item(request, uid)
        if task.task_status != "completed":
            return {"status": task.task_status, "message": "Not yet complete"}
        audio_data = task.result_data
        b64 = base64.b64encode(audio_data).decode() if audio_data else None
        return {
            "status": "completed",
            "text": task.text,
            "audio_base64": b64,
            "format": task.response_format,
        }


router = bind_router(TextToSpeechRouter)

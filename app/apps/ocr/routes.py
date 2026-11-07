"""OCR API routes for task management and file uploads."""

import base64
from io import BytesIO
from typing import cast

from fastapi import BackgroundTasks, Depends, File, Request, UploadFile
from fastapi.responses import PlainTextResponse, Response, StreamingResponse

from utils.task_routes import (
    AbstractTaskUSSORouter,
    bind_router,
    create_and_start_task,
)

from apps.library import hooks as library_hooks

from .models import OcrTask
from .schemas import (
    OcrTaskBase64Schema,
    OcrTaskSchema,
    OcrTaskSchemaCreate,
    OcrTaskUploadFormSchema,
)


class OCRRouter(AbstractTaskUSSORouter):
    """Router for OCR task management endpoints."""

    model = OcrTask
    schema = OcrTaskSchema

    def __init__(self) -> None:
        """Initialize the OCR router with authentication and configuration."""
        super().__init__(
            user_dependency=None,
            draftable=False,
            prefix="/ocrs",
            tags=["OCR"],
        )

    def config_routes(self, **kwargs: object) -> None:
        """Configure OCR-specific API routes."""
        super().config_routes(
            create_route=False,
            update_route=False,
            webhook_route=False,
            **kwargs,
        )
        self.router.add_api_route(
            "",
            self.create_ocr_item,
            methods=["POST"],
            response_model=self.create_response_schema,
            status_code=201,
        )
        self.router.add_api_route(
            "/{uid:str}/start",
            self.start_item,
            methods=["POST"],
            response_model=self.retrieve_response_schema,
        )
        self.router.add_api_route(
            "/{uid}/result",
            self.get_result,
            methods=["GET"],
        )
        self.router.add_api_route(
            "/upload",
            self.create_item_with_upload,
            methods=["POST"],
        )
        self.router.add_api_route(
            "/upload/base64",
            self.create_item_with_base64,
            methods=["POST"],
        )

    async def create_ocr_item(
        self,
        request: Request,
        data: OcrTaskSchemaCreate,
        background_tasks: BackgroundTasks,
        blocking: bool = False,
        refresh: bool = False,
    ) -> OcrTask:
        """Create a new OCR task from a file URL."""
        item = await create_and_start_task(
            self, request, data, background_tasks, blocking=blocking, refresh=refresh
        )
        task = cast(OcrTask, item)
        await library_hooks.attach_task("ocr", task)
        return task

    async def get_result(self, request: Request, uid: str) -> Response:
        """Retrieve the result of a completed OCR task."""
        task: OcrTask = await self.retrieve_item(request, uid)

        # Assuming the OCR result is stored in task.result or similar
        # Adjust the attribute as per your OcrTask model
        if task.task_status != "completed":
            return PlainTextResponse(
                "No result available, please wait for the task to complete.",
            )

        return StreamingResponse(
            BytesIO((task.result or "").encode("utf-8")),
            media_type="text/plain",
            headers={"Content-Disposition": 'attachment; filename="result.txt"'},
        )

    async def create_item_with_upload(
        self,
        request: Request,
        background_tasks: BackgroundTasks,
        file: UploadFile = File(...),
        data_form: OcrTaskUploadFormSchema = Depends(OcrTaskUploadFormSchema.as_form),
    ) -> OcrTask:
        """Create an OCR task by directly uploading a file."""
        file_content = await file.read()
        encoded_file = base64.b64encode(file_content).decode("utf-8")
        mime_type = file.content_type or "application/octet-stream"
        file_url = f"data:{mime_type};base64,{encoded_file}"

        data = OcrTaskSchemaCreate(
            file_url=file_url,
            user_id=data_form.user_id,
            webhook_url=data_form.webhook_url,
            webhook_custom_headers=data_form.webhook_custom_headers,
            meta_data=data_form.meta_data,
            ocr_engine=data_form.ocr_engine,
            ocr_refine=data_form.ocr_refine,
            ocr_instruction=data_form.ocr_instruction,
        )
        return await self.create_ocr_item(
            request=request,
            data=data,
            background_tasks=background_tasks,
        )

    async def create_item_with_base64(
        self,
        request: Request,
        data: OcrTaskBase64Schema,
        background_tasks: BackgroundTasks,
    ) -> OcrTask:
        """Create an OCR task from a base64 encoded payload."""
        return await self.create_ocr_item(
            request=request,
            data=data.to_create_schema(),
            background_tasks=background_tasks,
        )


router = bind_router(OCRRouter)

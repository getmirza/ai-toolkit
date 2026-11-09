"""OpenAI-compatible REST API under /openai/v1."""

from __future__ import annotations

import json
import time
from pathlib import PurePosixPath
from urllib.parse import urlsplit

import httpx
from fastapi import APIRouter, Depends, File, Form, Query, Request, UploadFile
from fastapi.responses import PlainTextResponse, Response
from usso import UserData

from server.config import Settings
from utils.auth import (
    is_free_fallback_denied,
    require_user_id,
    resolve_on_behalf_ids,
)
from utils.downloaders import UnsafeUrlError, download_bytes
from utils.usso import get_usso

from . import audio as audio_api
from . import catalog as catalog_api
from . import images as images_api
from . import services
from . import web_search as search_tool
from .websocket import (
    _MAX_FILE_BYTES,
    handle_openai_compat_websocket,
    handle_openai_realtime_websocket,
)


def _optional_str(value: object) -> str | None:
    """Keep string overrides; drop JSON non-strings."""
    return value if isinstance(value, str) else None


router = APIRouter(prefix="/openai/v1", tags=["OpenAI Compatible"])
auth = get_usso(raise_exception=True)

router.add_api_websocket_route("/ws", handle_openai_compat_websocket)
router.add_api_websocket_route("/realtime", handle_openai_realtime_websocket)


@router.get("/capabilities")
async def _compat_capabilities(user: UserData = Depends(auth)) -> dict[str, object]:
    return {
        "object": "openai_compat_capabilities",
        "models": "/openai/v1/models",
        "rest": [
            "POST /openai/v1/audio/transcriptions",
            "POST /openai/v1/audio/speech",
            "POST /openai/v1/images/generations",
            "POST /openai/v1/images/edits",
        ],
        "websocket": {
            "path": "/openai/v1/ws",
            "realtime_transcription_path": "/openai/v1/realtime?model=<model-id>",
            "realtime_path": "/openai/v1/realtime?model=<model-id>",
            "realtime_protocols": [
                "openai.realtime.transcription",
                "openai.realtime.speech",
                "openai.realtime.session",
                "openai.live.session",
                "google.live.transcription",
                "google.live.session",
            ],
            "request_type": "request.create",
            "request_fields": ["path", "body"],
            "response_types": [
                "response.completed",
                "response.created",
                "response.output_audio.delta",
                "response.output_audio.done",
                "response.done",
                "error",
            ],
            "file_encoding": "base64",
            "max_file_bytes": _MAX_FILE_BYTES,
        },
    }


AVAILABLE_MODELS = [
    {
        "id": Settings.default_model,
        "object": "model",
        "created": int(time.time()),
        "owned_by": "openrouter",
    },
]

MODELS_CONFIG_RAW = (getattr(Settings, "openai_compat_models", "") or "").strip()
if MODELS_CONFIG_RAW:
    extra_ids = [m.strip() for m in MODELS_CONFIG_RAW.split(",") if m.strip()]
    existing = {m["id"] for m in AVAILABLE_MODELS}
    for mid in extra_ids:
        if mid not in existing:
            existing.add(mid)
            AVAILABLE_MODELS.append({
                "id": mid,
                "object": "model",
                "created": int(time.time()),
                "owned_by": "openrouter",
            })


@router.get("/models")
async def list_models(
    capability: str | None = Query(default=None, max_length=40),
    provider: str | None = Query(default=None, max_length=80),
    transport: str | None = Query(default=None, max_length=20),
    search: str | None = Query(default=None, max_length=200),
    after: str | None = Query(default=None, max_length=300),
    limit: int = Query(default=100, ge=1, le=1000),
    user: UserData = Depends(auth),
) -> dict[str, object]:
    """List configured models with capability, provider, and cursor filters."""
    supported_capabilities = {"chat", "transcription", "speech", "image", "image_edit"}
    if capability is not None and capability not in supported_capabilities:
        raise services.openai_error(
            400,
            "invalid_request_error",
            "Unsupported capability. Choose one of: "
            f"{', '.join(sorted(supported_capabilities))}",
        )
    if provider is not None and (not provider.strip() or "/" in provider):
        raise services.openai_error(
            400, "invalid_request_error", "provider must be a provider ID"
        )
    if transport is not None and transport not in {"rest", "websocket", "realtime"}:
        raise services.openai_error(
            400,
            "invalid_request_error",
            "Unsupported transport. Choose one of: rest, websocket, realtime",
        )
    response = await catalog_api.list_models()
    rows = response.get("data", [])
    if not isinstance(rows, list):
        rows = []
    return catalog_api.filter_models(
        rows,
        capability=capability,
        provider=provider.strip().lower() if provider is not None else None,
        transport=transport,
        search=search.strip() if search is not None else None,
        after=after,
        limit=limit,
    )


@router.post("/chat/completions")
async def chat_completions(
    request: Request,
    user: UserData = Depends(auth),
) -> object:
    """Proxy OpenAI-compatible chat completions with metering."""
    try:
        body = await request.json()
    except json.JSONDecodeError as exc:
        raise services.openai_error(
            400, "invalid_request_error", "Invalid JSON body"
        ) from exc

    if not isinstance(body, dict):
        raise services.openai_error(
            400, "invalid_request_error", "Body must be a JSON object"
        )

    model = body.get("model", Settings.default_model)
    messages = body.get("messages", [])
    stream = body.get("stream", False)
    temperature = body.get("temperature", 0.7)
    max_tokens = body.get("max_tokens")
    top_p = body.get("top_p", 1.0)

    if not messages:
        raise services.openai_error(
            400, "invalid_request_error", "messages is required"
        )

    or_body: dict = {
        "model": model,
        "messages": messages,
        "temperature": temperature,
        "top_p": top_p,
    }
    if max_tokens is not None:
        or_body["max_tokens"] = max_tokens
    if stream:
        or_body["stream"] = True

    user_id = require_user_id(user)
    workspace_raw = getattr(user, "workspace_id", None)
    workspace_id = workspace_raw if isinstance(workspace_raw, str) else None
    user_id, workspace_id = resolve_on_behalf_ids(
        request,
        user_id,
        workspace_id,
        user=user,
        override_user_id=_optional_str(body.get("user_id")),
        override_workspace_id=_optional_str(body.get("workspace_id")),
    )

    allow_fallback = not is_free_fallback_denied(request=request, user=user)
    if stream:
        # Streamed answers know today's date; web search is non-stream only.
        or_body["messages"] = search_tool.with_date_note(
            messages, search_tool.tehran_now()
        )
        return await services.handle_stream_chat(
            or_body,
            user_id=user_id,
            workspace_id=workspace_id,
            allow_free_fallback=allow_fallback,
        )

    return await services.handle_non_stream_chat(
        or_body,
        user_id=user_id,
        model=model,
        workspace_id=workspace_id,
        allow_free_fallback=allow_fallback,
        web_search=True,
    )


@router.post("/audio/speech")
async def audio_speech(
    request: Request,
    user: UserData = Depends(auth),
) -> Response:
    """OpenAI-compatible TTS: POST /audio/speech → OpenRouter audio/speech."""
    try:
        body = await request.json()
    except json.JSONDecodeError as exc:
        raise services.openai_error(
            400, "invalid_request_error", "Invalid JSON body"
        ) from exc
    if not isinstance(body, dict):
        raise services.openai_error(
            400, "invalid_request_error", "Body must be a JSON object"
        )
    user_id = require_user_id(user)
    workspace_raw = getattr(user, "workspace_id", None)
    workspace_id = workspace_raw if isinstance(workspace_raw, str) else None
    user_id, workspace_id = resolve_on_behalf_ids(
        request,
        user_id,
        workspace_id,
        user=user,
        override_user_id=_optional_str(body.get("user_id")),
        override_workspace_id=_optional_str(body.get("workspace_id")),
    )
    return await audio_api.create_speech(
        body, user_id=user_id, workspace_id=workspace_id
    )


async def _transcription_input(
    file: UploadFile | None, url: str | None
) -> tuple[bytes, str]:
    """Return (audio bytes, filename) from exactly one of ``file`` or ``url``."""
    if file is not None and url:
        raise services.openai_error(
            400,
            "invalid_request_error",
            "Send either file or url, not both",
            param="url",
        )
    if file is not None:
        return await file.read(), file.filename or "audio.wav"
    if not url:
        raise services.openai_error(
            400,
            "invalid_request_error",
            "file is required (or send url: a public http(s) link to the audio)",
            param="file",
        )
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.netloc:
        raise services.openai_error(
            400,
            "invalid_request_error",
            "url must be a public http(s) link",
            param="url",
        )
    try:
        buffer = await download_bytes(url)
    except (UnsafeUrlError, ValueError, httpx.HTTPError) as exc:
        raise services.openai_error(
            400,
            "invalid_request_error",
            f"Could not download url ({type(exc).__name__})",
            param="url",
        ) from exc
    filename = PurePosixPath(parts.path).name or "audio"
    return buffer.getvalue(), filename


@router.post("/audio/transcriptions", response_model=None)
async def audio_transcriptions(
    request: Request,
    user: UserData = Depends(auth),
    file: UploadFile | None = File(None),
    model: str | None = Form(None),
    language: str | None = Form(None),
    response_format: str = Form("json"),
    on_behalf_user_id: str | None = Form(None, alias="user_id"),
    on_behalf_workspace_id: str | None = Form(None, alias="workspace_id"),
    url: str | None = Form(None),
) -> dict | PlainTextResponse:
    """
    OpenAI-compatible transcriptions backed by Soniox.

    Mirza extension: instead of uploading ``file``, a client may send ``url``,
    a public http(s) link to the audio; the server downloads it (SSRF-guarded).
    """
    user_id = require_user_id(user)
    workspace_raw = getattr(user, "workspace_id", None)
    workspace_id = workspace_raw if isinstance(workspace_raw, str) else None
    user_id, workspace_id = resolve_on_behalf_ids(
        request,
        user_id,
        workspace_id,
        user=user,
        override_user_id=on_behalf_user_id,
        override_workspace_id=on_behalf_workspace_id,
    )
    upload = file if hasattr(file, "read") else None
    content, filename = await _transcription_input(upload, _optional_str(url))
    result = await audio_api.create_transcription(
        content,
        filename=filename,
        user_id=user_id,
        model=model,
        language=language,
        response_format=response_format,
        workspace_id=workspace_id,
    )
    if response_format == "text":
        return PlainTextResponse(str(result["text"]))
    return result


@router.post("/images/generations")
async def image_generations(
    request: Request,
    user: UserData = Depends(auth),
) -> object:
    """OpenAI-compatible image generation via OpenRouter."""
    try:
        body = await request.json()
    except json.JSONDecodeError as exc:
        raise services.openai_error(
            400, "invalid_request_error", "Invalid JSON body"
        ) from exc
    if not isinstance(body, dict):
        raise services.openai_error(
            400, "invalid_request_error", "Body must be a JSON object"
        )
    user_id = require_user_id(user)
    workspace_raw = getattr(user, "workspace_id", None)
    workspace_id = workspace_raw if isinstance(workspace_raw, str) else None
    user_id, workspace_id = resolve_on_behalf_ids(
        request,
        user_id,
        workspace_id,
        user=user,
        override_user_id=_optional_str(body.get("user_id")),
        override_workspace_id=_optional_str(body.get("workspace_id")),
    )
    return await images_api.create_generation(
        body, user_id=user_id, workspace_id=workspace_id
    )


@router.post("/images/edits")
async def image_edits(
    request: Request,
    user: UserData = Depends(auth),
    image: UploadFile | None = File(None),
    image_list: list[UploadFile] | None = File(None, alias="image[]"),
    file: UploadFile | None = File(None),
    prompt: str = Form(...),
    mask: UploadFile | None = File(None),
    model: str | None = Form(None),
    n: int = Form(1),
    size: str = Form("1024x1024"),
    quality: str | None = Form(None),
    response_format: str | None = Form(None),
    stream: bool = Form(False),
    on_behalf_user_id: str | None = Form(None, alias="user_id"),
    on_behalf_workspace_id: str | None = Form(None, alias="workspace_id"),
) -> object:
    """OpenAI-compatible image edits via OpenRouter."""
    user_id = require_user_id(user)
    workspace_raw = getattr(user, "workspace_id", None)
    workspace_id = workspace_raw if isinstance(workspace_raw, str) else None
    user_id, workspace_id = resolve_on_behalf_ids(
        request,
        user_id,
        workspace_id,
        user=user,
        override_user_id=on_behalf_user_id,
        override_workspace_id=on_behalf_workspace_id,
    )
    # OpenAI SDKs send `image` (or `image[]`); `file` is kept for older clients.
    source = image or (image_list[0] if image_list else None) or file
    if source is None:
        raise services.openai_error(
            400, "invalid_request_error", "image is required", param="image"
        )
    image_bytes = await source.read()
    mask_bytes = await mask.read() if mask else None
    body = {
        "prompt": prompt,
        "model": model or "openai/dall-e-2",
        "n": n,
        "size": size,
    }
    if quality is not None:
        body["quality"] = quality
    if response_format is not None:
        body["response_format"] = response_format
    if stream:
        body["stream"] = True
    return await images_api.create_edit(
        body,
        user_id=user_id,
        image_bytes=image_bytes,
        mask_bytes=mask_bytes,
        workspace_id=workspace_id,
    )

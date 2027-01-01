"""OpenAI-compatible REST API under /openai/v1."""

from __future__ import annotations

import json
import time
from pathlib import Path
from urllib.parse import urlparse

import httpx
from fastapi import APIRouter, Depends, File, Form, Query, Request, UploadFile
from fastapi.responses import PlainTextResponse, Response
from starlette.datastructures import UploadFile as StarletteUploadFile
from usso import UserData

from server.config import Settings
from utils.auth import (
    is_free_fallback_denied,
    require_user_id,
    resolve_on_behalf_ids,
)
from utils.downloaders import web as web_downloader
from utils.downloaders.url_safety import UnsafeUrlError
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
        # For agents: where a speech model for a language is found.
        "speech_to_text": {
            "models": "/openai/v1/models?capability=transcription&provider=mirza",
            "languages_field": "supported_languages",
            "sync": "POST /openai/v1/audio/transcriptions",
            "tasks": "POST /api/ai/v1/transcribes",
        },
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


def _own_tools(body: dict) -> dict:
    """
    Return the own tools of Mirza's agent, which names the user it acts for.

    Other callers keep what they had: their tools are left out. The calls go
    back to the agent, so Mirza's date note, web search and the free tier (it
    has no tools) stay out of such a request.
    """
    if not (body.get("tools") and body.get("user_id")):
        return {}
    names = ("tools", "tool_choice", "parallel_tool_calls")
    return {name: body[name] for name in names if body.get(name) is not None}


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
    effort = body.get("reasoning_effort")
    if effort in ("none", "minimal", "low", "medium", "high"):
        or_body["reasoning_effort"] = effort
    tools = {} if stream else _own_tools(body)
    or_body.update(tools)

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
        allow_free_fallback=allow_fallback and not tools,
        web_search=not tools,
        ask_before_free=body.get("ask_before_free_fallback") is True,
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


_TRANSCRIPTION_FORM_SCHEMA = {
    "requestBody": {
        "content": {
            "multipart/form-data": {
                "schema": {
                    "type": "object",
                    "properties": {
                        "file": {
                            "type": "string",
                            "format": "binary",
                            "description": "The audio, or its public link as text.",
                        },
                        "url": {
                            "type": "string",
                            "description": "Public link to the audio, instead of file.",
                        },
                        "file_url": {"type": "string", "description": "Same as url."},
                        "model": {"type": "string"},
                        "language": {"type": "string"},
                        "response_format": {"type": "string", "default": "json"},
                    },
                }
            },
            "application/json": {
                "schema": {
                    "type": "object",
                    "required": ["url"],
                    "properties": {
                        "url": {"type": "string"},
                        "file_url": {"type": "string"},
                        "model": {"type": "string"},
                        "language": {"type": "string"},
                        "response_format": {"type": "string", "default": "json"},
                    },
                }
            },
        }
    }
}

# A link is fetched into memory for the instant endpoint; longer audio belongs on
# the background task API (/api/ai/v1/transcribes), which streams and chunks.
_MAX_LINK_BYTES = 200 * 1024 * 1024


def _link_filename(link: str) -> str:
    """Last path segment of the link (ffprobe and providers use the suffix)."""
    name = Path(urlparse(link).path).name
    return name or "audio"


async def _download_link(link: str) -> bytes:
    """Fetch a public audio link with the shared SSRF-safe downloader."""
    if not link.startswith(("http://", "https://")):
        raise services.openai_error(
            400, "invalid_request_error", "url must be an http(s) link", param="url"
        )
    try:
        buffer = await web_downloader.download_bytes(link)
    except UnsafeUrlError as exc:
        raise services.openai_error(
            400,
            "invalid_request_error",
            f"url is not allowed: {exc.detail}",
            param="url",
        ) from exc
    except httpx.HTTPStatusError as exc:
        raise services.openai_error(
            400,
            "invalid_request_error",
            f"Could not download url: the server answered {exc.response.status_code}",
            param="url",
        ) from exc
    except httpx.HTTPError as exc:
        raise services.openai_error(
            400,
            "invalid_request_error",
            f"Could not download url: {type(exc).__name__}",
            param="url",
        ) from exc
    content = buffer.getvalue()
    if len(content) > _MAX_LINK_BYTES:
        raise services.openai_error(
            413,
            "invalid_request_error",
            "The file at url is too large for the instant endpoint; "
            "use POST /api/ai/v1/transcribes with file_url",
            param="url",
        )
    return content


async def _transcription_input(request: Request) -> dict:
    """
    Read the request as an upload or a link.

    Multipart/form: ``file`` (upload, or the link as text), ``url`` or ``file_url``.
    JSON (not OpenAI, for clients without multipart): ``url`` or ``file_url``.
    """
    if request.headers.get("content-type", "").startswith("application/json"):
        try:
            raw = await request.json()
        except ValueError as exc:
            raise services.openai_error(
                400, "invalid_request_error", "Invalid JSON body"
            ) from exc
        fields = raw if isinstance(raw, dict) else {}
    else:
        fields = dict((await request.form()).items())

    upload = fields.get("file")
    link = next(
        (
            value.strip()
            for value in (fields.get("url"), fields.get("file_url"), upload)
            if isinstance(value, str) and value.strip()
        ),
        None,
    )
    if isinstance(upload, StarletteUploadFile):
        content = await upload.read()
        filename = upload.filename or "audio.wav"
    elif link:
        content = await _download_link(link)
        filename = _link_filename(link)
    else:
        raise services.openai_error(
            400,
            "invalid_request_error",
            "Send the audio as file (upload), or its public link as url",
            param="file",
        )
    return {
        "content": content,
        "filename": filename,
        "model": _optional_str(fields.get("model")),
        "language": _optional_str(fields.get("language")),
        "response_format": _optional_str(fields.get("response_format")) or "json",
        "user_id": _optional_str(fields.get("user_id")),
        "workspace_id": _optional_str(fields.get("workspace_id")),
    }


@router.post(
    "/audio/transcriptions",
    response_model=None,
    openapi_extra=_TRANSCRIPTION_FORM_SCHEMA,
)
async def audio_transcriptions(
    request: Request,
    user: UserData = Depends(auth),
) -> dict | PlainTextResponse:
    """
    OpenAI-compatible transcriptions backed by Soniox.

    Besides an uploaded ``file``, a public link works too: ``url``/``file_url``
    (form or JSON), or the link sent as the ``file`` field.
    """
    data = await _transcription_input(request)
    content, filename = data["content"], data["filename"]
    model, language = data["model"], data["language"]
    response_format = data["response_format"]
    on_behalf_user_id, on_behalf_workspace_id = data["user_id"], data["workspace_id"]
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

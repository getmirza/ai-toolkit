"""OpenAI-compatible image generation/edits proxied through OpenRouter."""

from __future__ import annotations

import base64
import json
import logging
import time
from collections.abc import AsyncGenerator, AsyncIterator
from dataclasses import dataclass

import httpx
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi_mongo_base.core.exceptions import BaseHTTPException

from server.config import Settings
from utils.billing import finance
from utils.integrations import fal as fal_api
from utils.integrations import replicate as replicate_api
from utils.integrations.openrouter import upstream_error_fields

from . import catalog as catalog_api
from .services import openai_error

logger = logging.getLogger(__name__)
_LOG_TEXT_LIMIT = 200


@dataclass(frozen=True, slots=True)
class _ImageGenerationOptions:
    count: int
    size: str
    quality: str
    response_format: str
    provider_parameters: tuple[tuple[str, object], ...]


def _provider_image_quality(
    provider: str, model: str, requested_quality: object
) -> str:
    quality = requested_quality or (
        "low" if model.startswith("gpt-image-") else "standard"
    )
    if provider == "openrouter" and quality not in {
        "auto",
        "low",
        "medium",
        "high",
    }:
        return "auto"
    return str(quality)


def _validated_n(value: object) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or not 1 <= value <= 10:
        raise openai_error(
            400, "invalid_request_error", "n must be an integer from 1 to 10"
        )
    return value


def _estimate_image_cost(body: dict, count: int | None = None) -> float:
    return finance.estimate_image_cost(
        count=count if count is not None else _validated_n(body.get("n", 1)),
        model=body.get("model"),
    )


def _upstream_error(
    status: int, detail: str, *, model: str | None = None
) -> BaseHTTPException:
    """
    Log a provider rejection with its model and cause, and map it for the caller.

    Auth/billing failures become 502 (they are not the caller's fault) and
    are logged without the provider message, which can echo key fragments.
    """
    error_type, code, message = upstream_error_fields(detail)
    if status in {401, 402, 403}:
        logger.error(
            "image_provider.rejected model=%s status=%s type=%s code=%s "
            "action=check_provider_credentials",
            model or "-",
            status,
            error_type or "-",
            code or "-",
        )
        return openai_error(502, "upstream_error", "Image provider request failed")
    logger.warning(
        "image_provider.rejected model=%s status=%s type=%s code=%s message=%s",
        model or "-",
        status,
        error_type or "-",
        code or "-",
        " ".join(message.split())[:_LOG_TEXT_LIMIT] or "-",
    )
    return openai_error(status, "upstream_error", detail[:500])


def _suggested_model(
    catalog: dict[str, object], model: str, capability: str
) -> str | None:
    """Return a served model id that ends with the requested id (or its source)."""
    rows = catalog.get("data")
    if not isinstance(rows, list):
        return None
    served = [
        row["id"]
        for row in rows
        if isinstance(row, dict)
        and isinstance(row.get("id"), str)
        and row["id"] != model
        and capability in (row.get("capabilities") or [])
    ]
    source = model.partition("/")[2]
    for suffix in (f"/{model}", f"/{source}"):
        match = next((model_id for model_id in served if model_id.endswith(suffix)), None)
        if match is not None:
            return match
    return None


def _unknown_model_error(
    model: str,
    catalog: dict[str, object],
    capability: str,
    *,
    user_id: str,
) -> BaseHTTPException:
    """
    Log and explain why a model id is not served, instead of a bare 400.

    Names the provider when its catalog credentials were rejected, and the
    served id that matches (e.g. ``openrouter/openai/gpt-5-image-mini`` for
    ``openai/gpt-5-image-mini``).
    """
    provider = model.partition("/")[0].lower()
    auth_status = catalog_api.provider_auth_failure(provider)
    suggestion = _suggested_model(catalog, model, capability)
    logger.warning(
        "image_model.rejected model=%s capability=%s provider_auth_status=%s "
        "suggestion=%s user_id=%s",
        model,
        capability,
        auth_status or "-",
        suggestion or "-",
        user_id,
    )
    message = (
        "Unknown or unavailable image model"
        if capability == "image"
        else "Selected model does not support image edits"
    )
    reasons = [f"{message}: {model}"]
    if auth_status is not None:
        reasons.append(f"provider {provider} is temporarily unavailable")
    if suggestion is not None:
        reasons.append(f"did you mean {suggestion}?")
    return openai_error(400, "invalid_request_error", "; ".join(reasons), param="model")


def _image_count(data: dict) -> int:
    rows = data.get("data")
    count = (
        sum(1 for row in rows if isinstance(row, dict)) if isinstance(rows, list) else 0
    )
    if count == 0:
        raise openai_error(502, "upstream_error", "Image provider returned no images")
    return count


def _validated_size(value: object) -> str:
    if isinstance(value, str):
        try:
            width, height = (int(part) for part in value.lower().split("x", 1))
            if width > 0 and height > 0:
                return value
        except ValueError:
            pass
    raise openai_error(
        400, "invalid_request_error", "size must use WIDTHxHEIGHT format"
    )


def _response_format(value: object, model: str = "") -> str:
    if value is None:
        # Match OpenAI: GPT image models return b64_json, which SDK clients
        # read when they omit response_format; older models default to url.
        return "b64_json" if model.startswith("gpt-image-") else "url"
    if isinstance(value, str) and value in {"url", "b64_json"}:
        return value
    raise openai_error(
        400, "invalid_request_error", "response_format must be url or b64_json"
    )


def _openai_image_response(data: dict, response_format: str) -> dict:
    if response_format not in {"url", "b64_json"}:
        raise openai_error(
            400, "invalid_request_error", "response_format must be url or b64_json"
        )
    rows = data.get("data")
    if not isinstance(rows, list):
        return data
    normalized = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        item = dict(row)
        encoded = item.get("b64_json")
        media_type = item.get("media_type", "image/png")
        if isinstance(encoded, str):
            if response_format == "url":
                item["url"] = f"data:{media_type};base64,{encoded}"
            item.pop("media_type", None)
            if response_format == "url":
                item.pop("b64_json", None)
        elif response_format == "b64_json" and isinstance(item.get("url"), str):
            raise openai_error(
                502,
                "upstream_error",
                "Image provider returned a URL but not base64 data",
            )
        normalized.append(item)
    data["data"] = normalized
    return data


def _stream_requested(body: dict) -> bool:
    stream = body.get("stream", False)
    if not isinstance(stream, bool):
        raise openai_error(
            400, "invalid_request_error", "stream must be a boolean", param="stream"
        )
    if stream and body.get("response_format") not in (None, "b64_json"):
        # Streamed image events carry base64 data only, as in OpenAI's API.
        raise openai_error(
            400,
            "invalid_request_error",
            "Streaming image responses support only response_format=b64_json",
            param="response_format",
        )
    return stream


def _require_streaming_model(provider: str, model_details: dict | None) -> None:
    if provider != "openrouter" or not (
        model_details and model_details.get("supports_streaming") is True
    ):
        raise openai_error(
            400,
            "invalid_request_error",
            "Selected model does not support streaming",
            param="stream",
        )


def _openrouter_key() -> str:
    key = Settings.openrouter_api_key
    if not key:
        raise openai_error(
            503, "service_unavailable", "openrouter credentials are not configured"
        )
    return key


def _parse_stream_line(line: str) -> dict | None:
    if not line.startswith("data:"):
        return None
    data = line[5:].strip()
    if not data or data == "[DONE]":
        return None
    try:
        event = json.loads(data)
    except ValueError:
        return None
    if not isinstance(event, dict) or not isinstance(event.get("type"), str):
        return None
    return event


async def _raise_for_stream_status(
    response: httpx.Response, *, model: str | None = None
) -> None:
    if response.status_code >= 400:
        detail = (await response.aread()).decode("utf-8", "replace")
        raise _upstream_error(response.status_code, detail, model=model)


class _OpenRouterImageStream:
    """
    One OpenRouter image SSE request.

    ``open`` sends the request and raises on an upstream HTTP error, so the error
    reaches the caller before any stream starts. ``events`` relays parsed events
    and always closes the connection, including when the consumer disconnects.
    """

    def __init__(self, request_body: dict) -> None:
        self._request_body = {**request_body, "stream": True}
        self._client: httpx.AsyncClient | None = None
        self._response: httpx.Response | None = None

    async def open(self) -> None:
        self._client = httpx.AsyncClient(timeout=httpx.Timeout(180.0, connect=20.0))
        try:
            self._response = await self._client.send(
                self._client.build_request(
                    "POST",
                    f"{Settings.openrouter_base_url.rstrip('/')}/images",
                    json=self._request_body,
                    headers={"Authorization": f"Bearer {_openrouter_key()}"},
                ),
                stream=True,
            )
            await _raise_for_stream_status(
                self._response,
                model=f"openrouter/{self._request_body.get('model')}",
            )
        except BaseException:
            await self.aclose()
            raise

    async def events(self) -> AsyncGenerator[dict]:
        try:
            if self._response is None:
                return
            async for line in self._response.aiter_lines():
                event = _parse_stream_line(line)
                if event is not None:
                    yield event
        finally:
            await self.aclose()

    async def aclose(self) -> None:
        if self._response is not None:
            await self._response.aclose()
        if self._client is not None:
            await self._client.aclose()


async def _metered_events(
    events: AsyncGenerator[dict],
    *,
    user_id: str,
    workspace_id: str | None,
    estimated: float,
    meta_data: dict[str, object],
) -> AsyncIterator[dict]:
    """Relay stream events and meter once, only after a completed image."""
    completed: dict | None = None
    try:
        async for event in events:
            if str(event.get("type", "")).endswith(".completed"):
                completed = event
            yield event
    finally:
        # Closing this generator (client disconnect) does not close the inner
        # one; close it so the upstream connection is released.
        await events.aclose()
        # Bill in finally: a client that drops right after `completed` must
        # still pay for the image that was generated.
        if completed is None:
            logger.warning("Image stream ended without a completed event")
        else:
            try:
                await finance.meter_cost(
                    user_id,
                    estimated,
                    meta_data={
                        **meta_data,
                        "stream": True,
                        "upstream_usage": completed.get("usage"),
                        "upstream_cost": _upstream_cost(completed),
                    },
                    workspace_id=workspace_id,
                )
            except Exception:
                logger.exception("Failed to meter streamed image usage")


async def _start_stream(
    request_body: dict,
    *,
    user_id: str,
    workspace_id: str | None,
    estimated: float,
    meta_data: dict[str, object],
) -> AsyncIterator[dict]:
    stream = _OpenRouterImageStream(request_body)
    try:
        await stream.open()
    except httpx.TimeoutException as exc:
        raise openai_error(504, "timeout", "Image provider timed out") from exc
    except httpx.HTTPError as exc:
        raise openai_error(
            502, "upstream_error", "Image provider request failed"
        ) from exc
    return _metered_events(
        stream.events(),
        user_id=user_id,
        workspace_id=workspace_id,
        estimated=estimated,
        meta_data=meta_data,
    )


async def _sse(events: AsyncIterator[dict]) -> AsyncIterator[str]:
    try:
        async for event in events:
            yield f"event: {event['type']}\ndata: {json.dumps(event)}\n\n"
    except (httpx.HTTPError, BaseHTTPException):
        logger.warning("Image stream interrupted")
        error = {
            "type": "error",
            "error": {
                "message": "Image stream interrupted",
                "type": "upstream_error",
                "code": "upstream_error",
            },
        }
        yield f"event: error\ndata: {json.dumps(error)}\n\n"
    yield "data: [DONE]\n\n"


def _sse_response(events: AsyncIterator[dict]) -> StreamingResponse:
    return StreamingResponse(
        _sse(events),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _stream_body(
    source_model: str, prompt: str, body: dict, model_details: dict
) -> dict[str, object]:
    request_body: dict[str, object] = {
        "model": source_model,
        "prompt": prompt,
        "n": body.get("n", 1),
        "size": _validated_size(body.get("size", "1024x1024")),
        "quality": _provider_image_quality(
            "openrouter", source_model, body.get("quality")
        ),
        **dict(_provider_parameters(body, model_details)),
    }
    partial_images = body.get("partial_images")
    if partial_images is not None:
        if (
            not isinstance(partial_images, int)
            or isinstance(partial_images, bool)
            or not 0 <= partial_images <= 3
        ):
            raise openai_error(
                400,
                "invalid_request_error",
                "partial_images must be an integer from 0 to 3",
                param="partial_images",
            )
        request_body["partial_images"] = partial_images
    return request_body


async def open_generation_stream(
    body: dict, *, user_id: str, workspace_id: str | None = None
) -> AsyncIterator[dict]:
    """Validate, quota-check and open a streamed image generation."""
    prompt = body.get("prompt")
    if not prompt or not isinstance(prompt, str):
        raise openai_error(400, "invalid_request_error", "prompt is required")
    model = body.get("model")
    if not isinstance(model, str) or "/" not in model:
        raise openai_error(
            400, "invalid_request_error", "model must use provider/model-id"
        )
    _stream_requested(body)
    _validated_n(body.get("n", 1))
    provider, source_model = model.split("/", 1)
    estimated = _estimate_image_cost(body)
    await finance.check_quota_or_error(user_id, estimated, workspace_id=workspace_id)
    available = await catalog_api.list_models()
    model_details = _catalog_model(available, model)
    if model_details is None:
        raise _unknown_model_error(model, available, "image", user_id=user_id)
    _require_streaming_model(provider.lower(), model_details)
    request_body = _stream_body(source_model, prompt, body, model_details or {})
    return await _start_stream(
        request_body,
        user_id=user_id,
        workspace_id=workspace_id,
        estimated=estimated,
        meta_data={
            "service": "openai_compat_image_generation",
            "model": model,
            "n": request_body["n"],
        },
    )


def _upstream_cost(data: dict) -> object:
    cost = data.get("cost")
    usage = data.get("usage")
    if cost is not None:
        return cost
    return usage.get("cost") if isinstance(usage, dict) else None


async def create_generation(
    body: dict, *, user_id: str, workspace_id: str | None = None
) -> JSONResponse | StreamingResponse:
    """Proxy image generation; ``stream: true`` returns OpenAI image SSE events."""
    if body.get("stream"):
        return _sse_response(
            await open_generation_stream(
                body, user_id=user_id, workspace_id=workspace_id
            )
        )
    return await _create_generation(body, user_id=user_id, workspace_id=workspace_id)


async def _create_generation(
    body: dict, *, user_id: str, workspace_id: str | None
) -> JSONResponse:
    prompt = body.get("prompt")
    if not prompt or not isinstance(prompt, str):
        raise openai_error(400, "invalid_request_error", "prompt is required")

    model = body.get("model", "openai/gpt-image-2")
    if not isinstance(model, str) or "/" not in model:
        raise openai_error(
            400, "invalid_request_error", "model must use provider/model-id"
        )
    provider, source_model = model.split("/", 1)
    provider = provider.lower()
    n = _validated_n(body.get("n", 1))
    size = _validated_size(body.get("size", "1024x1024"))
    response_format = _response_format(body.get("response_format"), source_model)

    estimated = _estimate_image_cost(body)
    await finance.check_quota_or_error(user_id, estimated, workspace_id=workspace_id)

    available = await catalog_api.list_models()
    model_details = _catalog_model(available, model)
    if model_details is None or not _catalog_has_capability(available, model, "image"):
        raise _unknown_model_error(model, available, "image", user_id=user_id)
    options = _ImageGenerationOptions(
        count=n,
        size=size,
        quality=_provider_image_quality(provider, source_model, body.get("quality")),
        response_format=response_format,
        provider_parameters=_provider_parameters(body, model_details),
    )
    try:
        data = await _generate_provider_image(provider, source_model, prompt, options)
    except httpx.TimeoutException as exc:
        raise openai_error(504, "timeout", "Image provider timed out") from exc
    except httpx.HTTPStatusError as exc:
        raise _upstream_error(
            exc.response.status_code, exc.response.text, model=model
        ) from exc
    except httpx.HTTPError as exc:
        raise openai_error(
            502, "upstream_error", "Image provider request failed"
        ) from exc
    except (replicate_api.ReplicateError, fal_api.FalError) as exc:
        raise openai_error(502, "upstream_error", str(exc)[:500]) from exc

    response = _openai_image_response(data, response_format)
    returned = _image_count(response)
    try:
        await finance.meter_cost(
            user_id,
            _estimate_image_cost(body, count=returned),
            meta_data={
                "service": "openai_compat_image_generation",
                "model": model,
                "n": returned,
                "upstream_usage": data.get("usage"),
                "upstream_cost": _upstream_cost(data),
            },
            workspace_id=workspace_id,
        )
    except Exception:
        logger.exception("Failed to meter image generation usage")

    return JSONResponse(content=response)


async def _generate_provider_image(
    provider: str,
    model: str,
    prompt: str,
    options: _ImageGenerationOptions,
) -> dict:
    if provider in {"openai", "openrouter", "xai"}:
        keys = {
            "openai": Settings.openai_direct_api_key,
            "openrouter": Settings.openrouter_api_key,
            "xai": Settings.xai_api_key,
        }
        roots = {
            "openai": "https://api.openai.com/v1",
            "openrouter": Settings.openrouter_base_url.rstrip("/"),
            "xai": Settings.xai_base_url.rstrip("/"),
        }
        key = keys[provider]
        if not key:
            raise openai_error(
                503, "service_unavailable", f"{provider} credentials are not configured"
            )
        request_body = {
            "model": model,
            "prompt": prompt,
            "n": options.count,
            "size": options.size,
        }
        if provider != "xai":
            request_body["quality"] = options.quality
        if provider == "openai" and not model.startswith("gpt-image-"):
            # GPT image models reject response_format and always return
            # b64_json; _openai_image_response applies the requested format.
            request_body["response_format"] = options.response_format
        if provider == "openrouter":
            request_body.update(dict(options.provider_parameters))
            endpoint = "images"
        else:
            endpoint = "images/generations"
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                f"{roots[provider]}/{endpoint}",
                json=request_body,
                headers={"Authorization": f"Bearer {key}"},
            )
            response.raise_for_status()
            return response.json()
    if provider == "gemini":
        return await _generate_gemini_image(model, prompt, options)
    if provider == "replicate":
        prediction = await replicate_api.create_prediction(
            model,
            {
                "prompt": prompt,
                "num_outputs": options.count,
                "width": int(options.size.split("x")[0]),
                "height": int(options.size.split("x")[-1]),
            },
        )
        urls = prediction.get("output", [])
        if isinstance(urls, str):
            urls = [urls]
        return {
            "created": int(time.time()),
            "data": [{"url": url} for url in urls if isinstance(url, str)],
            "usage": prediction.get("metrics"),
        }
    if provider == "fal":
        result = await fal_api.run_sync(
            f"/{model}",
            {
                "prompt": prompt,
                "num_images": options.count,
                "image_size": options.size,
            },
        )
        images = result.get("images", [])
        return {
            "created": int(time.time()),
            "data": [
                {"url": image["url"]}
                for image in images
                if isinstance(image, dict) and isinstance(image.get("url"), str)
            ],
            "usage": result.get("usage"),
            "cost": result.get("cost"),
        }
    raise openai_error(400, "invalid_request_error", "Unsupported image provider")


def _catalog_has_capability(
    catalog: dict[str, object], model_id: str, capability: str
) -> bool:
    rows = catalog.get("data")
    return isinstance(rows, list) and any(
        isinstance(row, dict)
        and row.get("id") == model_id
        and capability in row.get("capabilities", [])
        for row in rows
    )


def _catalog_model(
    catalog: dict[str, object], model_id: str
) -> dict[str, object] | None:
    rows = catalog.get("data")
    if not isinstance(rows, list):
        return None
    return next(
        (row for row in rows if isinstance(row, dict) and row.get("id") == model_id),
        None,
    )


def _provider_parameters(
    body: dict, model: dict[str, object]
) -> tuple[tuple[str, object], ...]:
    supported = model.get("supported_parameters")
    if isinstance(supported, dict):
        names = supported.keys()
    elif isinstance(supported, list):
        names = (name for name in supported if isinstance(name, str))
    else:
        return ()
    return tuple((name, body[name]) for name in names if name in body)


def _gemini_image_config(model: str, size: str) -> dict[str, object]:
    try:
        width, height = (int(value) for value in size.lower().split("x", 1))
    except (ValueError, TypeError):
        width, height = 1024, 1024
    ratio = width / height if width > 0 and height > 0 else 1.0
    aspect_ratio = (
        "16:9"
        if ratio >= 1.7
        else "3:2"
        if ratio >= 1.45
        else "4:3"
        if ratio >= 1.15
        else "9:16"
        if ratio <= 0.6
        else "2:3"
        if ratio <= 0.7
        else "3:4"
        if ratio <= 0.87
        else "1:1"
    )
    image_config: dict[str, str] = {"aspectRatio": aspect_ratio}
    if model.startswith("gemini-3"):
        resolution = max(width, height)
        image_config["imageSize"] = (
            "4K"
            if resolution > 2048
            else "2K"
            if resolution > 1024
            else "512"
            if resolution <= 512
            else "1K"
        )
    return {"responseModalities": ["TEXT", "IMAGE"], "imageConfig": image_config}


async def _generate_gemini_image(
    model: str, prompt: str, options: _ImageGenerationOptions
) -> dict:
    async with httpx.AsyncClient(timeout=120.0) as client:
        response = await client.post(
            f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
            headers={"x-goog-api-key": Settings.gemini_api_key or ""},
            json={
                "contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": _gemini_image_config(model, options.size),
            },
        )
        response.raise_for_status()
        payload = response.json()
    parts = payload.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    images = [
        {"b64_json": part["inlineData"]["data"]}
        for part in parts
        if isinstance(part, dict)
        and isinstance(part.get("inlineData"), dict)
        and isinstance(part["inlineData"].get("data"), str)
    ]
    return {"created": int(time.time()), "data": images}


def _reject_empty_image(image_bytes: bytes | None) -> None:
    # Fail before the quota check and upstream call; providers reject empty files.
    if image_bytes is not None and not image_bytes:
        raise openai_error(
            400, "invalid_request_error", "image must not be empty", param="image"
        )


async def create_edit(
    body: dict,
    *,
    user_id: str,
    image_bytes: bytes | None = None,
    mask_bytes: bytes | None = None,
    workspace_id: str | None = None,
) -> JSONResponse:
    """Edit an image with the provider selected by its catalog model ID."""
    if body.get("stream"):
        # OpenRouter rejects streaming for image-to-image requests, and no other
        # edit adapter streams; fail clearly instead of returning a normal body.
        raise openai_error(
            400,
            "invalid_request_error",
            "Streaming is supported for image generation only, not image edits",
            param="stream",
        )
    return await _create_edit(
        body,
        user_id=user_id,
        image_bytes=image_bytes,
        mask_bytes=mask_bytes,
        workspace_id=workspace_id,
    )


async def _create_edit(
    body: dict,
    *,
    user_id: str,
    image_bytes: bytes | None,
    mask_bytes: bytes | None,
    workspace_id: str | None,
) -> JSONResponse:
    prompt = body.get("prompt")
    if not prompt or not isinstance(prompt, str):
        raise openai_error(400, "invalid_request_error", "prompt is required")

    model = body.get("model", "openai/dall-e-2")
    if not isinstance(model, str) or "/" not in model:
        raise openai_error(
            400, "invalid_request_error", "model must use provider/model-id"
        )
    provider, source_model = model.split("/", 1)
    provider = provider.lower()
    n = _validated_n(body.get("n", 1))
    size = body.get("size", "1024x1024")
    response_format = _response_format(body.get("response_format"), source_model)
    _reject_empty_image(image_bytes)

    estimated = _estimate_image_cost(body)
    await finance.check_quota_or_error(user_id, estimated, workspace_id=workspace_id)

    available = await catalog_api.list_models()
    if not _catalog_has_capability(available, model, "image_edit"):
        raise _unknown_model_error(model, available, "image_edit", user_id=user_id)
    data = {
        "model": source_model,
        "prompt": prompt,
        "n": str(n),
        "size": size,
        "response_format": response_format,
        "quality": str(body.get("quality") or "low"),
    }

    try:
        data = await _post_image_edit(
            provider, source_model, data, image_bytes, mask_bytes
        )
    except httpx.TimeoutException as exc:
        raise openai_error(504, "timeout", "Image provider timed out") from exc
    except httpx.HTTPStatusError as exc:
        raise _upstream_error(
            exc.response.status_code, exc.response.text, model=model
        ) from exc
    except httpx.HTTPError as exc:
        raise openai_error(
            502, "upstream_error", "Image provider request failed"
        ) from exc
    except (replicate_api.ReplicateError, fal_api.FalError) as exc:
        raise openai_error(502, "upstream_error", str(exc)[:500]) from exc

    response = _openai_image_response(data, response_format)
    returned = _image_count(response)
    try:
        await finance.meter_cost(
            user_id,
            _estimate_image_cost(body, count=returned),
            meta_data={
                "service": "openai_compat_image_edit",
                "model": model,
                "n": returned,
                "upstream_usage": data.get("usage"),
                "upstream_cost": _upstream_cost(data),
            },
            workspace_id=workspace_id,
        )
    except Exception:
        logger.exception("Failed to meter image edit usage")

    return JSONResponse(content=response)


async def _post_image_edit(
    provider: str,
    model: str,
    data: dict[str, str],
    image_bytes: bytes | None,
    mask_bytes: bytes | None,
) -> dict:
    if provider == "gemini":
        if mask_bytes:
            raise openai_error(
                400,
                "invalid_request_error",
                "Gemini image edits do not support a separate mask",
            )
        if not image_bytes:
            raise openai_error(400, "invalid_request_error", "image is required")
        return await _post_gemini_image_edit(model, data["prompt"], image_bytes)
    return await _post_openai_compatible_image_edit(
        provider, model, data, image_bytes, mask_bytes
    )


async def _post_openai_compatible_image_edit(
    provider: str,
    model: str,
    data: dict[str, str],
    image_bytes: bytes | None,
    mask_bytes: bytes | None,
) -> dict:
    credentials = {
        "openai": Settings.openai_direct_api_key,
        "openrouter": Settings.openrouter_api_key,
    }
    roots = {
        "openai": "https://api.openai.com/v1",
        "openrouter": Settings.openrouter_base_url.rstrip("/"),
    }
    if provider not in roots:
        raise openai_error(
            400,
            "invalid_request_error",
            "Selected provider does not support image edits",
        )
    key = credentials[provider]
    if not key:
        raise openai_error(
            503, "service_unavailable", f"{provider} credentials are not configured"
        )
    if provider == "openrouter":
        return await _post_openrouter_image_edit(
            roots[provider], key, model, data, image_bytes, mask_bytes
        )
    if model.startswith("gpt-image-"):
        # GPT image models reject response_format. Low quality is the same default
        # as generation; high-quality edits can exceed the CDN timeout.
        data = {key: value for key, value in data.items() if key != "response_format"}
    else:
        data = {key: value for key, value in data.items() if key != "quality"}
    files: dict = {}
    if image_bytes:
        files["image"] = ("image.png", image_bytes, "image/png")
    if mask_bytes:
        files["mask"] = ("mask.png", mask_bytes, "image/png")
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                f"{roots[provider]}/images/edits",
                data={**data, "model": model},
                files=files,
                headers={"Authorization": f"Bearer {key}"},
            )
            response.raise_for_status()
            return response.json()
    except httpx.TimeoutException as exc:
        raise openai_error(504, "timeout", "Image provider timed out") from exc
    except httpx.HTTPStatusError as exc:
        raise _upstream_error(
            exc.response.status_code, exc.response.text, model=f"{provider}/{model}"
        ) from exc
    except httpx.HTTPError as exc:
        raise openai_error(
            502, "upstream_error", "Image provider request failed"
        ) from exc


async def _post_openrouter_image_edit(
    root: str,
    key: str,
    model: str,
    data: dict[str, str],
    image_bytes: bytes | None,
    mask_bytes: bytes | None,
) -> dict:
    if mask_bytes:
        raise openai_error(
            400,
            "invalid_request_error",
            "OpenRouter image edits do not support a separate mask",
        )
    if not image_bytes:
        raise openai_error(400, "invalid_request_error", "image is required")
    reference = "data:image/png;base64," + base64.b64encode(image_bytes).decode("ascii")
    request_body = {
        "model": model,
        "prompt": data["prompt"],
        "n": int(data["n"]),
        "size": data["size"],
        # Same low default as generation; high-quality edits can exceed the CDN
        # timeout after the upstream call has been charged.
        "quality": _provider_image_quality("openrouter", model, data.get("quality")),
        "input_references": [{"type": "image_url", "image_url": {"url": reference}}],
    }
    async with httpx.AsyncClient(timeout=120.0) as client:
        response = await client.post(
            f"{root}/images",
            json=request_body,
            headers={"Authorization": f"Bearer {key}"},
        )
        response.raise_for_status()
        return response.json()


async def _post_gemini_image_edit(model: str, prompt: str, image_bytes: bytes) -> dict:
    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
                headers={"x-goog-api-key": Settings.gemini_api_key or ""},
                json={
                    "contents": [
                        {
                            "parts": [
                                {"text": prompt},
                                {
                                    "inline_data": {
                                        "mime_type": "image/png",
                                        "data": base64.b64encode(image_bytes).decode(
                                            "ascii"
                                        ),
                                    }
                                },
                            ]
                        }
                    ],
                    "generationConfig": {"responseModalities": ["TEXT", "IMAGE"]},
                },
            )
            response.raise_for_status()
            payload = response.json()
    except httpx.TimeoutException as exc:
        raise openai_error(504, "timeout", "Image provider timed out") from exc
    except httpx.HTTPStatusError as exc:
        raise _upstream_error(
            exc.response.status_code, exc.response.text, model=f"gemini/{model}"
        ) from exc
    except httpx.HTTPError as exc:
        raise openai_error(
            502, "upstream_error", "Image provider request failed"
        ) from exc
    parts = payload.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    images = [
        {"b64_json": part["inlineData"]["data"]}
        for part in parts
        if isinstance(part, dict)
        and isinstance(part.get("inlineData"), dict)
        and isinstance(part["inlineData"].get("data"), str)
    ]
    return {"created": int(time.time()), "data": images}

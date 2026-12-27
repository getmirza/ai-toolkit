"""Shared OpenAI-compatible chat completion proxy + metering helpers."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import AsyncIterator
from urllib.parse import quote
from uuid import uuid4

from fastapi.responses import JSONResponse, StreamingResponse
from fastapi_mongo_base.core.exceptions import BaseHTTPException

from apps.language.chat import free_engine
from apps.openai_compat import search_budget
from apps.openai_compat import web_search as search_tool
from server.config import Settings
from utils.billing import finance
from utils.free_fallback import FREE_FALLBACK_NOTICE, FREE_FALLBACK_TIER
from utils.integrations.openrouter import (
    OpenRouterError,
    billed_model,
    extract_provider_meta,
    post_chat_completion_unchecked,
    stream_chat_completion_bytes,
)

logger = logging.getLogger(__name__)


def openai_error(
    status: int, code: str, message: str, *, param: str | None = None
) -> BaseHTTPException:
    """
    Build an OpenAI-shaped BaseHTTPException.

    The body keeps the platform envelope (message/error_code/detail) for existing
    clients and adds OpenAI's ``error`` object so OpenAI SDKs can parse it.
    """
    return BaseHTTPException(
        status_code=status,
        error_code=code,
        detail=message,
        message={"en": message},
        error={"message": message, "type": code, "param": param, "code": code},
    )


_CONTEXT_LIMIT_MARKERS = (
    "context_length_exceeded",
    "context length exceeded",
    "maximum context length",
    "maximum context size",
    "too many tokens",
    "prompt is too long",
    "prompt too long",
    "input is too long",
    "token limit",
)


def is_context_length_error(status_code: int, detail: object) -> bool:
    """Return True when an upstream rejection is a hard context-window limit."""
    if status_code not in {400, 413}:
        return False
    text = str(detail).lower()
    return any(marker in text for marker in _CONTEXT_LIMIT_MARKERS)


def openai_chat_id() -> str:
    """Return a chatcmpl-* response id."""
    return f"chatcmpl-{uuid4().hex[:12]}"


def estimate_chat_cost(body: dict) -> float:
    """Rough token estimate for quota pre-check."""
    total_chars = 0
    for msg in body.get("messages", []):
        content = msg.get("content", "")
        if isinstance(content, str):
            total_chars += len(content)
        elif isinstance(content, list):
            for part in content:
                if isinstance(part, dict):
                    total_chars += len(part.get("text", ""))
    estimated_tokens = max(100, total_chars // 4)
    pricing = finance.pricing_config()["text"]
    per_1k = finance._as_float(pricing.get("default_per_1k_tokens"), 1.0)
    markup = finance._as_float(pricing.get("markup"), 1.0)
    models = pricing.get("models", {})
    model_key = body.get("model", "")
    model_cfg = models.get(model_key, {}) if isinstance(models, dict) else {}
    if isinstance(model_cfg, dict):
        per_1k = finance._as_float(model_cfg.get("per_1k_tokens"), per_1k)
    return (estimated_tokens / 1000) * per_1k * markup


async def meter_chat_usage(
    *,
    user_id: str,
    model: str,
    usage: dict | None = None,
    provider_meta: dict | None = None,
    content: str | None = None,
    service: str = "openai_compat",
    workspace_id: str | None = None,
) -> None:
    """Meter chat usage from provider meta, usage dict, or content estimate."""
    meta = provider_meta or {}
    if usage and "usage" not in meta:
        meta = {**meta, "usage": usage}
    if not meta.get("model"):
        meta = {**meta, "model": model}

    raw = meta.get("raw_cost")
    raw_cost: float | int | str | None = (
        raw
        if isinstance(raw, int | float | str) and not isinstance(raw, bool)
        else None
    )
    usage_raw = meta.get("usage")
    amount = finance.estimate_text_cost(
        # The list entry that served (the router may report another name).
        model=billed_model(meta, model),
        usage=usage_raw if isinstance(usage_raw, dict) else usage,
        raw_cost=raw_cost,
    )
    if amount <= 0 and content:
        # Fallback estimate from streamed text when provider omitted usage.
        approx_tokens = max(50, len(content) // 4)
        pricing = finance.pricing_config()["text"]
        per_1k = finance._as_float(pricing.get("default_per_1k_tokens"), 1.0)
        markup = finance._as_float(pricing.get("markup"), 1.0)
        amount = (approx_tokens / 1000) * per_1k * markup

    await finance.meter_cost(
        user_id,
        amount,
        meta_data={"service": service, "provider_meta": meta},
        workspace_id=workspace_id,
    )


def grace_fields() -> dict[str, object]:
    """Grace-tier markers for the JSON body of a free-fallback reply."""
    return {
        "is_free_fallback": True,
        "fallback_tier": FREE_FALLBACK_TIER,
        "fallback_notice": FREE_FALLBACK_NOTICE,
    }


def grace_headers() -> dict[str, str]:
    """Grace-tier markers as headers (notice is percent-encoded: it is Persian)."""
    return {
        "X-Mirza-Free-Fallback": "true",
        "X-Mirza-Fallback-Tier": FREE_FALLBACK_TIER,
        "X-Mirza-Fallback-Notice": quote(FREE_FALLBACK_NOTICE, safe=""),
    }


async def _free_reply_text(body: dict) -> tuple[str, str]:
    """Run the free models; return (content, model)."""
    data = await free_engine.complete(body["messages"])
    choices = data.get("choices") or []
    content = (choices[0].get("message") or {}).get("content") or "" if choices else ""
    return content, str(data.get("model") or "free")


async def _grace_chat_response(
    body: dict, *, stream: bool
) -> JSONResponse | StreamingResponse:
    """Answer an unfunded chat call on the free model, unmetered, with markers."""
    content, model = await _free_reply_text(body)
    resp_id, created = openai_chat_id(), int(time.time())
    if not stream:
        return JSONResponse(
            content={
                "id": resp_id,
                "object": "chat.completion",
                "created": created,
                "model": model,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                },
                **grace_fields(),
            },
            headers=grace_headers(),
        )

    def _chunk(delta: dict, finish: str | None) -> bytes:
        payload = {
            "id": resp_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish}],
            **grace_fields(),
        }
        return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n".encode()

    async def _events() -> AsyncIterator[bytes]:  # ruff: ignore[unused-async]
        yield _chunk({"role": "assistant"}, None)
        if content:
            yield _chunk({"content": content}, None)
        yield _chunk({}, "stop")
        yield b"data: [DONE]\n\n"

    return StreamingResponse(
        _events(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
            **grace_headers(),
        },
    )


async def _post_chat(body: dict) -> dict:
    """Call the model router; turn an upstream error into an OpenAI error."""
    resp = await post_chat_completion_unchecked(body)
    if resp.status_code >= 400:
        try:
            detail = resp.json()
        except Exception:
            detail = resp.text
        # SaaS coin preflight already ran above. An upstream 402 here means
        # The upstream AI service rejected the call for provider credits.
        if resp.status_code == 402:
            raise openai_error(
                402,
                "upstream_insufficient_credits",
                str(detail),
            )
        if is_context_length_error(resp.status_code, detail):
            raise openai_error(
                400,
                "context_length_exceeded",
                "The conversation or document exceeds the model context limit.",
            )
        raise openai_error(resp.status_code, "upstream_error", str(detail))
    return resp.json()


async def _meter_reply(
    data: dict, *, user_id: str, model: str, service: str, workspace_id: str | None
) -> None:
    """Charge one model reply; a metering failure never fails the answer."""
    usage = data.get("usage", {})
    try:
        provider_meta = extract_provider_meta(data, provider="openrouter")
        await meter_chat_usage(
            user_id=user_id,
            model=str(provider_meta.get("model", model)),
            usage=usage if isinstance(usage, dict) else None,
            provider_meta=provider_meta,
            service=service,
            workspace_id=workspace_id,
        )
    except Exception:
        logger.exception("Failed to meter openai_compat non-stream usage")


async def handle_non_stream_chat(
    body: dict,
    *,
    user_id: str,
    model: str,
    service: str = "openai_compat",
    workspace_id: str | None = None,
    allow_free_fallback: bool = True,
    web_search: bool = False,
    ask_before_free: bool = False,
) -> JSONResponse:
    """
    Non-streaming completion with quota check + metering.

    With ``web_search`` the model knows today's date and may search the web
    (see ``apps.openai_compat.web_search``); every model call is charged,
    the searches are not.
    """
    estimated = estimate_chat_cost(body)
    if allow_free_fallback and await free_engine.should_fallback(
        user_id, estimated, workspace_id=workspace_id
    ):
        if ask_before_free:
            raise BaseHTTPException(
                status_code=402,
                error_code="insufficient_quota_free_available",
                detail="insufficient_quota:free_available",
                message={"en": "Not enough credit", "fa": "اعتبار کافی نیست"},
            )
        try:
            return await _grace_chat_response(body, stream=False)
        except Exception:
            # Fall through to the quota error, so the user can still top up.
            logger.exception("free_fallback.chat_failed")
    await finance.check_quota_or_error(user_id, estimated, workspace_id=workspace_id)

    meter = {
        "user_id": user_id,
        "model": model,
        "service": service,
        "workspace_id": workspace_id,
    }
    if web_search:
        # At the daily search cap the model gets the date but no tool.
        body = search_tool.with_search(body, available=await search_budget.has_room())
    data = await _post_chat(body)
    await _meter_reply(data, **meter)

    records: list[search_tool.SearchRecord] = []
    # Bounded: each round adds a search, and after MAX_SEARCHES the last
    # round asks for the answer without tools.
    for _ in range(search_tool.MAX_SEARCHES + 1):
        if not web_search or not search_tool.search_calls(data):
            break
        if len(records) >= search_tool.MAX_SEARCHES:
            body = search_tool.final_body(body, records)
        else:
            body = await search_tool.answer_search_calls(
                body, data, records, user_id=user_id
            )
        data = await _post_chat(body)
        await _meter_reply(data, **meter)

    choice = data.get("choices", [{}])[0]
    usage = data.get("usage", {})
    content: dict = {
        "id": openai_chat_id(),
        "object": "chat.completion",
        "created": int(time.time()),
        "model": data.get("model", model),
        "choices": [
            {
                "index": choice.get("index", 0),
                "message": {
                    "role": "assistant",
                    "content": (choice.get("message") or {}).get("content") or "",
                },
                "finish_reason": choice.get("finish_reason", "stop"),
            }
        ],
        "usage": {
            "prompt_tokens": usage.get("prompt_tokens", 0),
            "completion_tokens": usage.get("completion_tokens", 0),
            "total_tokens": usage.get("total_tokens", 0),
        },
    }
    if web_search:
        content["web_searches"] = [r.summary() for r in records]
    elif body.get("tools"):
        _add_tool_calls(content, choice.get("message") or {}, usage)
    return JSONResponse(content=content)


def _add_tool_calls(content: dict, message: dict, usage: dict) -> None:
    """Pass the model's calls of the caller's own tools, and the cached tokens."""
    if message.get("tool_calls"):
        content["choices"][0]["message"]["tool_calls"] = message["tool_calls"]
    if usage.get("prompt_tokens_details"):
        content["usage"]["prompt_tokens_details"] = usage["prompt_tokens_details"]


def _sse_data_payload(line: str) -> str | None:
    """Normalize one SSE line to a JSON payload string, or None to skip."""
    line = line.strip()
    if not line or line.startswith(":"):
        return None
    if line.startswith("data: "):
        line = line[6:]
    return line


def _openai_content_chunk(
    *,
    resp_id: str,
    created: int,
    model: str,
    chunk_data: dict,
) -> bytes | None:
    """Build an OpenAI SSE chunk from an upstream delta payload."""
    choices = chunk_data.get("choices", [])
    if not choices:
        return None
    delta = choices[0].get("delta", {}) or {}
    content = delta.get("content", "")
    openai_chunk = {
        "id": resp_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": chunk_data.get("model", model),
        "choices": [
            {
                "index": choices[0].get("index", 0),
                "delta": {"content": content} if content else {},
                "finish_reason": choices[0].get("finish_reason"),
            }
        ],
    }
    return f"data: {json.dumps(openai_chunk, ensure_ascii=False)}\n\n".encode()


def _update_usage_from_chunk(
    chunk_data: dict,
    full_content: list[str],
) -> tuple[dict | None, dict | None]:
    """Collect usage/meta and append streamed content deltas."""
    usage = None
    meta = None
    if isinstance(chunk_data.get("usage"), dict):
        usage = chunk_data["usage"]
        meta = extract_provider_meta(chunk_data, provider="openrouter")
    choices = chunk_data.get("choices", [])
    if choices:
        content = (choices[0].get("delta", {}) or {}).get("content", "")
        if content:
            full_content.append(content)
    return usage, meta


async def _iter_openai_sse_bytes(
    body: dict,
    *,
    resp_id: str,
    created: int,
    model: str,
    full_content: list[str],
) -> AsyncIterator[tuple[bytes, dict | None, dict | None]]:
    """Yield OpenAI SSE payloads plus latest usage/meta."""
    last_usage: dict | None = None
    last_meta: dict | None = None
    async for raw_bytes in stream_chat_completion_bytes(body):
        for raw_line in raw_bytes.decode(errors="replace").split("\n"):
            line = _sse_data_payload(raw_line)
            if line is None:
                continue
            if line == "[DONE]":
                return
            try:
                chunk_data = json.loads(line)
            except json.JSONDecodeError:
                continue
            usage, meta = _update_usage_from_chunk(chunk_data, full_content)
            if usage is not None:
                last_usage, last_meta = usage, meta
            out = _openai_content_chunk(
                resp_id=resp_id,
                created=created,
                model=model,
                chunk_data=chunk_data,
            )
            if out is not None:
                yield out, last_usage, last_meta


async def _stream_chat_events(
    body: dict,
    *,
    user_id: str,
    service: str,
    workspace_id: str | None = None,
) -> AsyncIterator[bytes]:
    """Yield OpenAI SSE bytes and meter usage when the stream ends."""
    resp_id = openai_chat_id()
    created = int(time.time())
    model = body.get("model", Settings.default_model)
    full_content: list[str] = []
    last_usage: dict | None = None
    last_provider_meta: dict | None = None

    role_chunk = {
        "id": resp_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}
        ],
    }
    yield f"data: {json.dumps(role_chunk, ensure_ascii=False)}\n\n".encode()

    try:
        async for out, usage, meta in _iter_openai_sse_bytes(
            body,
            resp_id=resp_id,
            created=created,
            model=model,
            full_content=full_content,
        ):
            last_usage, last_provider_meta = usage, meta
            yield out
    except OpenRouterError as e:
        err_type = (
            "context_length_exceeded"
            if is_context_length_error(e.status_code, e.detail)
            else "upstream_error"
        )
        err = {
            "id": resp_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": "error"}],
        }
        yield f"data: {json.dumps(err, ensure_ascii=False)}\n\n".encode()
        yield (
            "data: "
            + json.dumps(
                {"error": {"message": str(e), "type": err_type}},
                ensure_ascii=False,
            )
            + "\n\n"
        ).encode()
    finally:
        yield b"data: [DONE]\n\n"
        try:
            await meter_chat_usage(
                user_id=user_id,
                model=model,
                usage=last_usage,
                provider_meta=last_provider_meta,
                content="".join(full_content),
                service=service,
                workspace_id=workspace_id,
            )
        except Exception:
            logger.exception("Failed to meter openai_compat stream usage")


async def handle_stream_chat(
    body: dict,
    *,
    user_id: str,
    service: str = "openai_compat",
    workspace_id: str | None = None,
    allow_free_fallback: bool = True,
) -> StreamingResponse:
    """Streaming completion with quota pre-check and post-stream metering."""
    estimated = estimate_chat_cost(body)
    if allow_free_fallback and await free_engine.should_fallback(
        user_id, estimated, workspace_id=workspace_id
    ):
        try:
            return await _grace_chat_response(body, stream=True)
        except Exception:
            # Fall through to the quota error, so the user can still top up.
            logger.exception("free_fallback.chat_failed")
    await finance.check_quota_or_error(user_id, estimated, workspace_id=workspace_id)
    return StreamingResponse(
        _stream_chat_events(
            body, user_id=user_id, service=service, workspace_id=workspace_id
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )

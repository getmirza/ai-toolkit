"""OpenRouter proxy and chat completion helpers."""

import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass
from typing import Literal

from apps.language.promptic.engine import (
    PromptEngine,
    extract_model_config,
    load_data,
)
from apps.language.promptic.services import call_openrouter, prompt_model_chain
from apps.language.shared.exceptions import (
    OpenRouterHttpError,
    OpenRouterInsufficientCreditsError,
    OpenRouterNotConfiguredError,
    OpenRouterUpstreamError,
    ThreadHasNoMessagesError,
)
from server.config import Settings
from utils.billing import finance
from utils.integrations import openrouter as openrouter_client
from utils.integrations.openrouter import ModelChain, OpenRouterCreditsExhaustedError

from . import free_engine
from .models import ChatMessage, ChatSession, ChatThread

logger = logging.getLogger(__name__)

SESSION_TITLE_PROMPT = "chat_session_title.yaml"

# After this many messages with still no LLM-judged title, guarantee a
# fallback title (see maybe_apply_session_title_if_ready) instead of
# leaving the session untitled indefinitely.
_TITLE_FALLBACK_AFTER_MESSAGES = 4


@dataclass(frozen=True)
class SessionTitleSuggestion:
    """Result of the session-title prompt."""

    has_title: bool
    title: str | None = None


async def bootstrap_session(
    *,
    user_id: str,
    title: str | None = None,
    thread_title: str | None = None,
    chat_model: str | None = None,
    suggest_title: bool = True,
    workspace_id: str | None = None,
) -> tuple[ChatSession, ChatThread]:
    """Create a session and its first thread."""
    session = await ChatSession.create_item({
        "title": title,
        "suggest_title": suggest_title,
        "user_id": user_id,
        "workspace_id": workspace_id,
    })
    thread = await ChatThread.create_item({
        "session_uid": session.uid,
        "title": thread_title or "Thread 1",
        "chat_model": chat_model,
        "user_id": user_id,
        "workspace_id": workspace_id,
    })
    session.active_thread_uid = thread.uid
    await session.save()
    return session, thread


class SessionTitleFormatError(ValueError):
    """Raised when a title reply is not the expected JSON object."""


def _parse_session_title(raw_content: str) -> tuple[bool, str | None]:
    """Return ``(has_title, title)`` from a title reply; raise if not JSON."""
    parsed = json.loads(raw_content)
    block = parsed.get("session_title", parsed) if isinstance(parsed, dict) else None
    if not isinstance(block, dict):
        error = SessionTitleFormatError("session title reply is not a JSON object")
        raise error
    title = (block.get("title") or "").strip().strip("\"'") or None
    return bool(block.get("has_title")), title


async def _request_session_title(
    system_prompt: str,
    user_prompt: str,
    *,
    model: str,
    chain: ModelChain | None,
    temperature: float,
    max_tokens: int | None,
    response_format: dict | None,
) -> tuple[bool, str | None, dict]:
    """
    Ask for a session title; return ``(has_title, title, provider_meta)``.

    A fallback model may ignore response_format and answer in prose. Then
    the next model of the chain is asked, until one answers a JSON object
    or the chain ends (the last parse error is raised).
    """
    attempts = len(chain.models) if chain is not None else 1
    for attempt in range(1, attempts + 1):
        result = await call_openrouter(
            system_prompt,
            user_prompt,
            model=model,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
            fallback_models=chain,
            return_meta=True,
        )
        raw_content, provider_meta = (
            result if isinstance(result, tuple) else (result, {})
        )
        try:
            has_title, title = _parse_session_title(raw_content)
        except (ValueError, TypeError):
            if chain is None or attempt >= attempts or not chain.advance():
                raise
            logger.warning(
                "chat_session_title.unparsable model=%s next_model=%s",
                provider_meta.get("model") or "-",
                chain.current,
            )
        else:
            return has_title, title, provider_meta
    error = SessionTitleFormatError("no model answered a JSON title")
    raise error  # pragma: no cover - the loop returns or raises


async def evaluate_session_title(
    *,
    user_id: str,
    thread: ChatThread,
) -> SessionTitleSuggestion:
    """Use promptic to decide if the conversation warrants a session title."""
    messages = await messages_as_openrouter(thread)
    if not messages:
        return SessionTitleSuggestion(has_title=False)

    prompts_dir = Settings.prompts_dir
    prompt_path = prompts_dir / SESSION_TITLE_PROMPT
    if not prompt_path.exists():
        return SessionTitleSuggestion(has_title=False)

    conversation = "\n".join(
        f"{message['role'].capitalize()}: {message['content']}" for message in messages
    )

    try:
        meta = load_data(prompt_path)
        if not isinstance(meta, dict):
            return SessionTitleSuggestion(has_title=False)

        engine = PromptEngine(base_dir=prompts_dir)
        system_prompt, user_prompt, response_format = engine.generate(
            prompt_path,
            {"conversation": conversation},
        )

        model_cfg = extract_model_config(meta, source=prompt_path)
        model = model_cfg.get("model") or Settings.title_model
        chain = prompt_model_chain(model_cfg, "chat_session_title")
        temperature = float(meta.get("temperature", 0.3))
        max_tokens = meta.get("max_tokens")
        if max_tokens is not None:
            max_tokens = int(max_tokens)

        has_title, title, provider_meta = await _request_session_title(
            system_prompt,
            user_prompt,
            model=model,
            chain=chain,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
        )

        provider_usage = provider_meta.get("usage")
        raw_cost = provider_meta.get("raw_cost")
        amount = finance.estimate_text_cost(
            model=openrouter_client.billed_model(provider_meta, model),
            usage=provider_usage if isinstance(provider_usage, dict) else None,
            raw_cost=_text_cost_value(raw_cost),
        )
        try:
            await finance.meter_cost(
                user_id,
                amount,
                meta_data={
                    "service": "chat",
                    "kind": "session_title",
                    "prompt": SESSION_TITLE_PROMPT,
                    "provider_meta": provider_meta,
                },
                workspace_id=thread.workspace_id,
            )
        except Exception:
            logger.exception("Failed to meter session-title usage for %s", user_id)

        if not has_title or not title:
            return SessionTitleSuggestion(has_title=False)
        return SessionTitleSuggestion(has_title=True, title=title[:120])
    except (ValueError, RuntimeError, json.JSONDecodeError, TypeError, KeyError):
        return SessionTitleSuggestion(has_title=False)


async def maybe_apply_session_title_if_ready(
    *,
    session: ChatSession,
    thread: ChatThread,
    user_id: str,
) -> ChatSession:
    """
    Set session.title once the topic is clear -- guaranteed eventually.

    evaluate_session_title asks an LLM whether the conversation is
    specific enough yet, and is re-run on every message while
    session.title stays None -- by design, it keeps saying no for
    generic openers ("hi", "سلام"). Left alone, a short or ambiguous
    conversation could stay "بدون عنوان" (untitled) indefinitely. After
    a couple of exchanges without a natural title, fall back to the
    first user message itself so every session ends up with a real
    title, not just the ones the LLM judges "interesting enough."
    """
    if session.title is not None or not session.suggest_title:
        return session

    suggestion = await evaluate_session_title(user_id=user_id, thread=thread)
    if suggestion.has_title and suggestion.title:
        session.title = suggestion.title
        await session.save()
        return session

    messages = await messages_as_openrouter(thread)
    if len(messages) >= _TITLE_FALLBACK_AFTER_MESSAGES:
        first_user_message = next(
            (m["content"] for m in messages if m.get("role") == "user"), ""
        )
        fallback_title = first_user_message.strip()[:60]
        if fallback_title:
            session.title = fallback_title
            await session.save()

    return session


async def suggest_title_from_exchange(
    *,
    user_id: str,
    user_content: str,
    assistant_content: str | None = None,
    model: str | None = None,
    kind: Literal["session", "thread"] = "session",
    workspace_id: str | None = None,
) -> str | None:
    """Ask OpenRouter for a short title based on a single exchange."""
    model = model or Settings.title_model
    exchange = f"User: {user_content.strip()}"
    if assistant_content:
        exchange += f"\nAssistant: {assistant_content.strip()}"

    subject = "chat session" if kind == "session" else "chat thread"
    payload = {
        "model": model,
        "messages": [
            {
                "role": "system",
                "content": (
                    f"Suggest a very short {subject} title (max 6 words, no quotes). "
                    "Reply with only the title."
                ),
            },
            {"role": "user", "content": exchange},
        ],
        "temperature": 0.3,
        "max_tokens": 30,
    }

    try:
        raw_json = await openrouter_client.complete_chat_json(payload)
    except (ValueError, RuntimeError):
        return None

    choices = raw_json.get("choices") or []
    title = ""
    if choices:
        title = ((choices[0].get("message") or {}).get("content") or "").strip()
    title = title.strip("\"'").strip()
    if not title:
        return None

    provider_meta = openrouter_client.extract_provider_meta(
        raw_json,
        provider="openrouter",
    )
    provider_usage = provider_meta.get("usage")
    raw_cost = provider_meta.get("raw_cost")
    amount = finance.estimate_text_cost(
        model=openrouter_client.billed_model(provider_meta, model),
        usage=provider_usage if isinstance(provider_usage, dict) else None,
        raw_cost=_text_cost_value(raw_cost),
    )
    try:
        await finance.meter_cost(
            user_id,
            amount,
            meta_data={
                "service": "chat",
                "kind": f"{kind}_title",
                "provider_meta": provider_meta,
            },
            workspace_id=workspace_id,
        )
    except Exception:
        logger.exception("Failed to meter %s-title usage for %s", kind, user_id)
    return title[:120]


async def maybe_apply_suggested_thread_title(
    *,
    thread: ChatThread,
    user_id: str,
    user_content: str,
    assistant_content: str | None,
    title: str | None,
    suggest_title: bool,
    model: str | None = None,
) -> ChatThread:
    """Set thread.title from LLM when no explicit title was provided."""
    if title is not None:
        return thread
    if not suggest_title:
        return thread

    suggested = await suggest_title_from_exchange(
        user_id=user_id,
        user_content=user_content,
        assistant_content=assistant_content,
        model=model or Settings.title_model,
        kind="thread",
        workspace_id=thread.workspace_id,
    )
    if suggested:
        thread.title = suggested
        await thread.save()
    return thread


def openrouter_headers() -> dict[str, str]:
    """Return Authorization and content headers for OpenRouter."""
    try:
        return openrouter_client.build_headers()
    except ValueError as e:
        raise OpenRouterNotConfiguredError() from e


async def proxy_chat_completions(
    payload: dict,
) -> tuple[bytes, str | None, int]:
    """Forward a chat completion request to OpenRouter (non-streaming)."""
    try:
        resp = await openrouter_client.post_chat_completion_unchecked(payload)
    except ValueError:
        raise OpenRouterNotConfiguredError() from None
    ctype = resp.headers.get("content-type")
    return resp.content, ctype, resp.status_code


async def proxy_chat_completions_raw_stream(payload: dict) -> AsyncIterator[bytes]:
    """Forward streaming chat completions; yields raw SSE bytes from OpenRouter."""
    try:
        async for chunk in openrouter_client.stream_chat_completion_bytes(payload):
            yield chunk
    except ValueError:
        raise OpenRouterNotConfiguredError() from None
    except openrouter_client.OpenRouterError as e:
        raise OpenRouterHttpError(e.status_code, e.detail) from e


async def iter_openrouter_sse_deltas(payload: dict) -> AsyncIterator[str]:
    """Yield text deltas from an OpenRouter streaming chat completion."""
    try:
        async for delta in openrouter_client.stream_chat_deltas(payload):
            yield delta
    except ValueError:
        raise OpenRouterNotConfiguredError() from None
    except OpenRouterCreditsExhaustedError as e:
        raise OpenRouterInsufficientCreditsError() from e
    except RuntimeError as e:
        raise OpenRouterUpstreamError(str(e)) from e


def thread_model(thread: ChatThread) -> str:
    """Return the model ID for a thread, falling back to server default."""
    return thread.chat_model or Settings.default_model


def _estimate_reply_cost(msgs: list[dict[str, str]], model: str) -> float:
    """Rough pre-flight token estimate for a reply to the given thread messages."""
    return finance.estimate_text_cost(
        model=model,
        usage={"total_tokens": max(100, sum(len(m["content"]) for m in msgs) // 4)},
    )


async def iter_billed_reply_stream(
    *,
    thread: ChatThread,
    user_id: str,
) -> AsyncIterator[str]:
    """
    Stream an assistant reply's text deltas, gated and billed.

    Regression: a streamed reply used to be reachable for free -- no
    quota check, no metering -- just by the caller passing stream=true
    instead of waiting for a single JSON response.
    """
    msgs = await messages_as_openrouter(thread)
    if not msgs:
        raise ThreadHasNoMessagesError()

    model = thread_model(thread)
    payload = {"model": model, "messages": msgs, "temperature": 0.7}

    estimated = _estimate_reply_cost(msgs, model)
    await finance.check_quota_or_error(
        user_id, estimated, workspace_id=thread.workspace_id
    )

    last_usage: dict | None = None
    try:
        async for delta, usage in openrouter_client.stream_chat_deltas_with_usage(
            payload
        ):
            if usage is not None:
                last_usage = usage
            if delta:
                yield delta
    except ValueError:
        raise OpenRouterNotConfiguredError() from None
    except OpenRouterCreditsExhaustedError as e:
        raise OpenRouterInsufficientCreditsError() from e
    except RuntimeError as e:
        raise OpenRouterUpstreamError(str(e)) from e
    finally:
        # A billing-recording failure must never discard an
        # already-streamed reply -- see complete_assistant_message.
        if last_usage and openrouter_client.billed_model(last_usage):
            # The list entry that served, else the platform-fallback model.
            model = openrouter_client.billed_model(last_usage)
        amount = (
            finance.estimate_text_cost(model=model, usage=last_usage)
            if last_usage
            else estimated
        )
        try:
            await finance.meter_cost(
                user_id,
                amount,
                meta_data={
                    "service": "chat",
                    "thread_uid": thread.uid,
                    "provider_meta": {"model": model, "usage": last_usage},
                },
                workspace_id=thread.workspace_id,
            )
        except Exception:
            logger.exception(
                "Failed to meter chat stream usage for thread %s", thread.uid
            )


async def messages_as_openrouter(thread: ChatThread) -> list[dict[str, str]]:
    """Fetch thread messages formatted for OpenRouter API."""
    rows = await ChatMessage.list_items(
        user_id=thread.user_id,
        thread_uid=thread.uid,
        offset=0,
        limit=500,
        sort_field="created_at",
        sort_direction=1,
        is_deleted=False,
    )
    return [{"role": m.role, "content": m.content} for m in rows]


async def complete_assistant_message(
    *,
    thread: ChatThread,
    user_id: str,
    allow_free_fallback: bool = True,
) -> ChatMessage:
    """Call OpenRouter (non-stream), persist assistant reply."""
    msgs = await messages_as_openrouter(thread)
    if not msgs:
        raise ThreadHasNoMessagesError()

    model = thread_model(thread)
    payload = {
        "model": model,
        "messages": msgs,
        "temperature": 0.7,
    }

    estimated = _estimate_reply_cost(msgs, model)
    if allow_free_fallback and await free_engine.should_fallback(
        user_id, estimated, workspace_id=thread.workspace_id
    ):
        try:
            return await free_engine.complete_free_reply(
                thread=thread, user_id=user_id, msgs=msgs
            )
        except Exception:
            # Fall through to the quota error, so the user can still top up.
            logger.exception("free_fallback.chat_failed")
    await finance.check_quota_or_error(
        user_id, estimated, workspace_id=thread.workspace_id
    )

    try:
        raw_json = await openrouter_client.complete_chat_json(payload)
    except ValueError:
        raise OpenRouterNotConfiguredError() from None
    except OpenRouterCreditsExhaustedError as e:
        raise OpenRouterInsufficientCreditsError() from e
    except RuntimeError as e:
        raise OpenRouterUpstreamError(str(e)) from e

    choices = raw_json.get("choices") or []
    content = ""
    if choices:
        content = (choices[0].get("message") or {}).get("content") or ""
    provider_meta = openrouter_client.extract_provider_meta(
        raw_json,
        provider="openrouter",
    )
    provider_usage = provider_meta.get("usage")
    raw_cost = provider_meta.get("raw_cost")
    amount = finance.estimate_text_cost(
        model=openrouter_client.billed_model(provider_meta, payload["model"]),
        usage=provider_usage if isinstance(provider_usage, dict) else None,
        raw_cost=_text_cost_value(raw_cost),
    )
    try:
        usage = await finance.meter_cost(
            user_id,
            amount,
            meta_data={
                "service": "chat",
                "thread_uid": thread.uid,
                "provider_meta": provider_meta,
            },
            workspace_id=thread.workspace_id,
        )
    except Exception:
        logger.exception("Failed to meter chat usage for thread %s", thread.uid)
        usage = None

    return await ChatMessage.create_item({
        "thread_uid": thread.uid,
        "user_id": user_id,
        "role": "assistant",
        "content": content.strip(),
        "completion_extra": {
            "provider_meta": provider_meta,
            "usage_amount": float(usage.amount) if usage else amount,
            "usage_id": usage.uid if usage else None,
        },
    })


AfterReplyHook = Callable[[], Awaitable[None]]


def _text_cost_value(value: object) -> int | float | str | None:
    """Return a provider cost value accepted by the finance service."""
    if isinstance(value, (int, float, str)):
        return value
    return None

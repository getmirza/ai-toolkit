"""Shared OpenRouter HTTP client helpers (chat completions + SSE)."""

import asyncio
import json
import logging
from asyncio import Queue, create_task
from collections.abc import AsyncIterator, Callable
from contextlib import suppress

import httpx

from server.config import Settings

logger = logging.getLogger(__name__)


class OpenRouterError(Exception):
    """Non-success HTTP status before a streaming body is returned."""

    def __init__(self, status_code: int, detail: str) -> None:
        """Initialize the error with the provider status and detail."""
        self.status_code = status_code
        self.detail = detail
        super().__init__(detail)


class OpenRouterConfigurationError(ValueError):
    """Raised when an OpenRouter API key is not configured."""


class OpenRouterRequestError(RuntimeError):
    """Raised when an OpenRouter request fails."""


class OpenRouterCreditsExhaustedError(OpenRouterRequestError):
    """Raised when OpenRouter rejects a call for insufficient provider credits."""


class OpenRouterRetryableError(OpenRouterRequestError):
    """Raised for upstream statuses where retrying another platform route helps."""

    def __init__(self, status_code: int, detail: str) -> None:
        self.status_code = status_code
        super().__init__(detail)


def _raise_openrouter_http_error(exc: httpx.HTTPStatusError) -> None:
    """Map an upstream HTTP error to the right OpenRouter exception type."""
    if exc.response.status_code == 402:
        credits_error = OpenRouterCreditsExhaustedError(
            f"Upstream HTTP 402: {exc.response.text}"
        )
        raise credits_error from exc

    status = exc.response.status_code
    detail = exc.response.text
    identity_verification_required = status == 400 and (
        "identity verification is required" in detail.casefold()
    )
    retryable_status = status in {408, 429, 500, 502, 503, 504, 529}
    if retryable_status or identity_verification_required:
        raise OpenRouterRetryableError(
            status,
            f"Upstream HTTP {status}: {detail}",
        ) from exc

    raise OpenRouterRequestError(f"Upstream HTTP {status}: {detail}") from exc


def chat_completions_url(*, model: str | None = None) -> str:
    """Full URL for POST /chat/completions."""
    # Fast path for OpenRouter-native models
    if model and (
        model.startswith("google/")
        or model.startswith("meta-")
        or model.startswith("deepseek/")
        or model.startswith("openrouter/")
    ):
        return f"{Settings.openrouter_base_url}/chat/completions"
    return f"{Settings.openai_base_url}/chat/completions"


def resolve_api_key(explicit: str | None = None, *, model: str | None = None) -> str:
    """Return API key from argument or settings, or raise if missing."""
    if explicit:
        return explicit
    if model and (
        model.startswith("google/")
        or model.startswith("meta-")
        or model.startswith("deepseek/")
        or model.startswith("openrouter/")
    ):
        if Settings.openrouter_api_key:
            return Settings.openrouter_api_key
    key = Settings.openai_api_key
    if not key:
        error = OpenRouterConfigurationError("OpenAI API key not configured")
        raise error
    return key


def build_headers(*, api_key: str | None = None, model: str | None = None) -> dict[str, str]:
    """Build authorization and JSON headers for OpenRouter."""
    return {
        "Authorization": f"Bearer {resolve_api_key(api_key, model=model)}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://getmirza.ir",
        "X-Title": "Mirza",
    }


def platform_fallback_bodies(body: dict, *, api_key: str | None) -> list[dict]:
    """
    Return ``body`` re-targeted at fallbacks to try in order.

    Order of defense:
    1. First try Omniroute default tier (mirza-chat) if the primary model fails.
    2. DeepSeek v4.1 Flash (opencode-go/deepseek-v4.1-flash).
    3. Final free fallback on OpenRouter (openrouter/free).
    """
    if not Settings.platform_credits_fallback_enabled or api_key is not None:
        return []

    omni_fallback = Settings.default_model or "mirza-chat"
    candidates = [
        omni_fallback,
        Settings.free_chat_model,
        *Settings.platform_credits_fallback_models,
    ]
    seen = {body.get("model")}
    bodies = []
    for model in candidates:
        if model and model not in seen:
            seen.add(model)
            bodies.append({**body, "model": model})
    return bodies


def fallback_target_for_model(model: str | None = None) -> tuple[str, dict[str, str]]:
    """Return URL and headers appropriate for the specific fallback model."""
    url = chat_completions_url(model=model)
    headers = build_headers(model=model)
    return url, headers


def platform_fallback_target() -> tuple[str, dict[str, str]]:
    """URL and headers for fallback models."""
    return chat_completions_url(), build_headers()


def report_platform_credits_exhausted(body: dict, fallbacks: list[dict]) -> None:
    """
    Alert the admin that platform credits are empty; the user is still served.

    Logged at CRITICAL without ``exc_info``: the Sentry 402 filter
    (utils/sentry_filters.py) drops events that carry an HTTP 402
    exception, and this alert must reach Sentry.
    """
    logger.critical(
        "platform_credits.exhausted requested_model=%s fallback_models=%s "
        "action=serve_with_free_model",
        body.get("model"),
        ",".join(fallback["model"] for fallback in fallbacks),
    )


def _report_fallback_model_failed(fallback: dict, error: Exception) -> None:
    """Log one free model that could not serve; the next one is tried."""
    logger.warning(
        "platform_credits.fallback_model_failed model=%s error=%s",
        fallback["model"],
        str(error)[:300],
    )


def _report_fallback_exhausted(body: dict) -> None:
    """Alert that no free model could serve; the user gets the 402 error."""
    logger.critical(
        "platform_credits.fallback_failed requested_model=%s "
        "action=user_request_failed",
        body.get("model"),
    )


def extract_provider_meta(data: dict, *, provider: str) -> dict[str, object]:
    """Return normalized provider usage metadata from a completion response."""
    return {
        "provider": provider,
        "id": data.get("id"),
        "model": data.get("model"),
        "usage": data.get("usage"),
        "raw_cost": data.get("cost") or data.get("total_cost"),
    }


def parse_sse_delta_line(line: str) -> str | None:
    """Extract a text delta from one SSE line, or a stream sentinel."""
    if not line or line.startswith(":"):
        return None
    if line.startswith("data: "):
        line = line[6:]
    if line == "[DONE]":
        return "[DONE]"
    try:
        chunk_data = json.loads(line)
        return chunk_data.get("choices", [{}])[0].get("delta", {}).get("content")
    except json.JSONDecodeError:
        return None


async def _post_chat_json(
    body: dict, *, url: str, headers: dict[str, str], http_timeout: float
) -> dict:
    """POST one chat/completions request and return parsed JSON with automatic retry on disconnects."""
    max_retries = 2
    for attempt in range(max_retries + 1):
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    url, json=body, headers=headers, timeout=http_timeout
                )
                resp.raise_for_status()
                return resp.json()
        except httpx.HTTPStatusError as e:
            _raise_openrouter_http_error(e)
            raise
        except (httpx.RemoteProtocolError, httpx.ConnectError, httpx.ReadError) as e:
            if attempt < max_retries:
                logger.warning(
                    "LLM upstream connection dropped (%s), retrying attempt %d/%d...",
                    e,
                    attempt + 1,
                    max_retries,
                )
                await asyncio.sleep(0.3 * (attempt + 1))
                continue
            error = OpenRouterRetryableError(503, f"Upstream connection failed: {e}")
            raise error from e
        except httpx.RequestError as e:
            error = OpenRouterRetryableError(503, f"Upstream request failed: {e}")
            raise error from e


async def complete_chat_json(
    body: dict,
    *,
    api_key: str | None = None,
    http_timeout: float = 120.0,
) -> dict:
    """
    POST chat/completions and return parsed JSON (raises on HTTP errors).

    On platform credentials only, exhausted credits or retryable upstream
    failures (including provider account/identity errors returned as HTTP 400)
    can be served by the configured fallback route (see
    platform_fallback_bodies). Explicit caller API keys never receive a free
    platform fallback.
    """
    try:
        body_model = body.get("model")
        return await _post_chat_json(
            body,
            url=chat_completions_url(model=body_model),
            headers=build_headers(api_key=api_key, model=body_model),
            http_timeout=http_timeout,
        )
    except (OpenRouterCreditsExhaustedError, OpenRouterRetryableError) as error:
        fallbacks = platform_fallback_bodies(body, api_key=api_key)
        if not fallbacks:
            raise
        credits_error = error
    if isinstance(credits_error, OpenRouterCreditsExhaustedError):
        report_platform_credits_exhausted(body, fallbacks)
    else:
        logger.warning(
            "platform_provider.fallback_started requested_model=%s status=%s "
            "fallback_models=%s",
            body.get("model"),
            credits_error.status_code,
            ",".join(fallback["model"] for fallback in fallbacks),
        )
    for fallback in fallbacks:
        fb_model = fallback.get("model")
        url, headers = fallback_target_for_model(fb_model)
        try:
            return await _post_chat_json(
                fallback, url=url, headers=headers, http_timeout=http_timeout
            )
        except OpenRouterRequestError as error:
            _report_fallback_model_failed(fallback, error)
    _report_fallback_exhausted(body)
    raise credits_error


async def _iter_chat_chunks(
    body: dict,
    *,
    url: str,
    headers: dict[str, str],
    http_timeout: float,
) -> AsyncIterator[dict]:
    """Yield parsed JSON chunks from a successful OpenRouter streaming request."""
    queue: Queue[dict | Exception | None] = Queue()

    async def produce() -> None:
        try:
            async with (
                httpx.AsyncClient() as client,
                client.stream(
                    "POST",
                    url,
                    json={**body, "stream": True},
                    headers=headers,
                    timeout=http_timeout,
                ) as resp,
            ):
                resp.raise_for_status()
                async for line in resp.aiter_lines():
                    line = line.strip()
                    if not line or line.startswith(":"):
                        continue
                    if line.startswith("data: "):
                        line = line[6:]
                    if line == "[DONE]":
                        break
                    try:
                        await queue.put(json.loads(line))
                    except json.JSONDecodeError:
                        continue
        except Exception as error:
            await queue.put(error)
        finally:
            await queue.put(None)

    producer = create_task(produce())
    try:
        while (item := await queue.get()) is not None:
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        producer.cancel()
        with suppress(asyncio.CancelledError):
            await producer


async def stream_chat_deltas(
    body: dict,
    *,
    api_key: str | None = None,
    http_timeout: float = 120.0,
) -> AsyncIterator[str]:
    """Stream chat/completions and yield text content deltas."""
    async for delta, _usage in stream_chat_deltas_with_usage(
        body, api_key=api_key, http_timeout=http_timeout
    ):
        if delta:
            yield delta


async def stream_chat_deltas_with_usage(
    body: dict,
    *,
    api_key: str | None = None,
    http_timeout: float = 120.0,
) -> AsyncIterator[tuple[str, dict | None]]:
    """
    Stream chat/completions, yielding ``(text_delta, usage)`` per chunk.

    ``usage`` is ``None`` on every chunk except the terminal one, where
    OpenRouter includes a usage object by default (no ``stream_options``
    needed) -- callers that need to bill a streamed call for its real
    reported cost, not an estimate, should keep the last non-None usage
    seen across the iteration. Usage also carries ``model``: the model
    that served the reply, which differs after a platform-credits fallback.
    """
    async for pair in _stream_with_platform_fallback(
        _iter_chat_deltas,
        body,
        api_key=api_key,
        http_timeout=http_timeout,
        is_credits_error=lambda error: isinstance(
            error, OpenRouterCreditsExhaustedError
        ),
    ):
        yield pair


async def _stream_with_platform_fallback[T](
    open_stream: Callable[..., AsyncIterator[T]],
    body: dict,
    *,
    api_key: str | None,
    http_timeout: float,
    is_credits_error: Callable[[Exception], bool],
) -> AsyncIterator[T]:
    """
    Stream ``body``; on a credits error, stream the first free model that works.

    Status errors arrive before the first item, so a reply that started
    is never restarted on another model.
    """
    started = False
    try:
        async for item in open_stream(
            body,
            url=chat_completions_url(),
            headers=build_headers(api_key=api_key),
            http_timeout=http_timeout,
        ):
            started = True
            yield item
    except (OpenRouterError, OpenRouterRequestError) as error:
        fallbacks = (
            []
            if started or not is_credits_error(error)
            else platform_fallback_bodies(body, api_key=api_key)
        )
        if not fallbacks:
            raise
        credits_error = error
    else:
        return
    report_platform_credits_exhausted(body, fallbacks)
    for fallback in fallbacks:
        fb_model = fallback.get("model")
        url, headers = fallback_target_for_model(fb_model)
        started = False
        try:
            async for item in open_stream(
                fallback, url=url, headers=headers, http_timeout=http_timeout
            ):
                started = True
                yield item
        except (OpenRouterError, OpenRouterRequestError) as error:
            if started:
                raise
            _report_fallback_model_failed(fallback, error)
        else:
            return
    _report_fallback_exhausted(body)
    raise credits_error


async def _iter_chat_deltas(
    body: dict, *, url: str, headers: dict[str, str], http_timeout: float
) -> AsyncIterator[tuple[str, dict | None]]:
    """Yield ``(text_delta, usage)`` from one streaming request."""
    try:
        async for chunk_data in _iter_chat_chunks(
            body, url=url, headers=headers, http_timeout=http_timeout
        ):
            usage = chunk_data.get("usage")
            usage = usage if isinstance(usage, dict) else None
            choices = chunk_data.get("choices") or []
            content = ""
            if choices:
                content = (choices[0].get("delta") or {}).get("content") or ""
            if usage:
                # Name the model that served the call, so callers bill it.
                usage = {**usage, "model": body.get("model")}
            if content or usage:
                yield content, usage
    except httpx.HTTPStatusError as e:
        _raise_openrouter_http_error(e)
    except httpx.RequestError as e:
        error = OpenRouterRequestError(f"Upstream request failed: {e}")
        raise error from e


async def post_chat_completion_unchecked(
    body: dict,
    *,
    api_key: str | None = None,
    http_timeout: float = 120.0,
) -> httpx.Response:
    """POST chat/completions without raising on non-2xx (for proxies)."""
    async with httpx.AsyncClient() as client:
        resp = await client.post(
            chat_completions_url(),
            json=body,
            headers=build_headers(api_key=api_key),
            timeout=http_timeout,
        )
        if resp.status_code != 402:
            return resp
        fallbacks = platform_fallback_bodies(body, api_key=api_key)
        if not fallbacks:
            return resp
        report_platform_credits_exhausted(body, fallbacks)
        for fallback in fallbacks:
            fb_model = fallback.get("model")
            fb_url, fb_headers = fallback_target_for_model(fb_model)
            try:
                free = await client.post(
                    fb_url, json=fallback, headers=fb_headers, timeout=http_timeout
                )
            except httpx.RequestError as error:
                _report_fallback_model_failed(fallback, error)
                continue
            if free.is_success:
                return free
            _report_fallback_model_failed(
                fallback, OpenRouterError(free.status_code, free.text)
            )
        _report_fallback_exhausted(body)
        return resp


async def stream_chat_completion_bytes(
    body: dict,
    *,
    api_key: str | None = None,
    http_timeout: float = 120.0,
) -> AsyncIterator[bytes]:
    """Stream raw SSE bytes; raises OpenRouterError if the status is not OK."""
    async for chunk in _stream_with_platform_fallback(
        _iter_completion_bytes,
        body,
        api_key=api_key,
        http_timeout=http_timeout,
        is_credits_error=lambda error: getattr(error, "status_code", None) == 402,
    ):
        yield chunk


async def _iter_completion_bytes(
    body: dict, *, url: str, headers: dict[str, str], http_timeout: float
) -> AsyncIterator[bytes]:
    """Stream raw SSE bytes from one request."""
    queue: Queue[bytes | Exception | None] = Queue()

    async def produce() -> None:
        try:
            async with (
                httpx.AsyncClient(timeout=http_timeout) as client,
                client.stream(
                    "POST",
                    url,
                    json={**body, "stream": True},
                    headers=headers,
                ) as resp,
            ):
                if resp.status_code >= 400:
                    err = await resp.aread()
                    error = OpenRouterError(
                        resp.status_code, err.decode(errors="replace")
                    )
                    await queue.put(error)
                    return
                total_bytes = 0
                max_bytes = Settings.openai_stream_max_bytes
                async for chunk in resp.aiter_bytes():
                    if chunk:
                        total_bytes += len(chunk)
                        if total_bytes > max_bytes:
                            error = OpenRouterError(
                                413,
                                f"Stream response exceeded {max_bytes} bytes",
                            )
                            await queue.put(error)
                            return
                        await queue.put(chunk)
        except Exception as error:
            await queue.put(error)
        finally:
            await queue.put(None)

    producer = create_task(produce())
    try:
        while (item := await queue.get()) is not None:
            if isinstance(item, Exception):
                raise item
            yield item
    finally:
        producer.cancel()
        with suppress(asyncio.CancelledError):
            await producer

"""Shared OpenRouter HTTP client helpers (chat completions + SSE)."""

import asyncio
import json
import logging
import time
from asyncio import Queue, create_task
from collections.abc import AsyncGenerator, Callable, Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Final, NoReturn
from urllib.parse import urlsplit

import httpx

from server.config import Settings
from utils.tracing import get_trace_id

logger = logging.getLogger(__name__)
# One ``llm.call`` line per HTTP attempt; its own logger so it can be tuned.
call_logger = logging.getLogger(f"{__name__}.calls")

# Upstream statuses where another platform route can serve the call.
FAILOVER_STATUSES: Final = frozenset({408, 429})
# Router or provider errors that name a broken account, not a bad request.
# Omniroute: "[claude] All 1 connection(s) authentication expired — please
# reconnect in the dashboard" (HTTP 401), "all credentials cooling down".
# Anthropic through Omniroute: 400 "Identity verification is required".
_ACCOUNT_ERROR_MARKERS: Final = (
    "identity verification is required",
    "authentication expired",
    "please reconnect",
    "no active credentials",
    "credentials cooling down",
    "accounts cooling down",
    "banned by upstream",
)
_ACCOUNT_ERROR_TYPES: Final = frozenset({"authentication_error", "permission_error"})
_ACCOUNT_ERROR_CODES: Final = frozenset({
    "invalid_api_key",
    "model_cooldown",
    "provider_not_configured",
})
# Omniroute marks a 429 it answered from its own model cooldown, without an
# upstream call. Its combos skip a cooling model the same way.
ROUTER_COOLDOWN_HEADER: Final = "x-omniroute-local-cooldown"
# Router correlation ids, so an ``llm.call`` line can be matched to its logs.
_ROUTER_ID_HEADERS: Final = (
    "x-correlation-id",
    "x-omniroute-request-id",
    "x-request-id",
)
_SNIFF_LIMIT_BYTES: Final = 64 * 1024
_LOG_TEXT_LIMIT: Final = 200


@dataclass(frozen=True, slots=True)
class UpstreamFailure:
    """Why a platform-credential LLM call may be served by a fallback route."""

    status: int
    reason: str
    # The router answered from its own cooldown and will skip the model itself.
    router_cooldown: bool = False


_CREDITS_FAILURE: Final = UpstreamFailure(402, "credits")
_CONNECTION_FAILURE: Final = UpstreamFailure(503, "connection")


class OpenRouterError(Exception):
    """Non-success HTTP status before a streaming body is returned."""

    def __init__(
        self,
        status_code: int,
        detail: str,
        *,
        headers: Mapping[str, str] | None = None,
        failure: UpstreamFailure | None = None,
    ) -> None:
        """Initialize the error with the provider status and detail."""
        self.status_code = status_code
        self.detail = detail
        self.failure = failure or classify_upstream_failure(
            status_code, detail, headers
        )
        super().__init__(detail)


class OpenRouterConfigurationError(ValueError):
    """Raised when an OpenRouter API key is not configured."""


class OpenRouterRequestError(RuntimeError):
    """Raised when an OpenRouter request fails."""

    failure: UpstreamFailure | None = None


class OpenRouterCreditsExhaustedError(OpenRouterRequestError):
    """Raised when OpenRouter rejects a call for insufficient provider credits."""

    failure = _CREDITS_FAILURE


class OpenRouterRetryableError(OpenRouterRequestError):
    """Raised for upstream statuses where retrying another platform route helps."""

    def __init__(
        self,
        status_code: int,
        detail: str,
        *,
        failure: UpstreamFailure | None = None,
    ) -> None:
        """Keep the status and why another route may serve the call."""
        self.status_code = status_code
        self.failure = (
            failure
            or classify_upstream_failure(status_code, detail)
            or UpstreamFailure(status_code, "retryable")
        )
        super().__init__(detail)


def upstream_error_fields(detail: object) -> tuple[str, str, str]:
    """Return ``(type, code, message)`` from an upstream error body."""
    data: object = detail
    if isinstance(detail, bytes):
        detail = detail.decode(errors="replace")
    if isinstance(detail, str):
        try:
            data = json.loads(detail)
        except ValueError:
            return "", "", detail
    error = data.get("error") if isinstance(data, dict) else None
    if isinstance(error, dict):
        return (
            str(error.get("type") or ""),
            str(error.get("code") or ""),
            str(error.get("message") or ""),
        )
    if isinstance(error, str):
        return "", "", error
    if isinstance(data, dict):
        return "", "", str(data.get("message") or data.get("detail") or "")
    return "", "", str(detail)


def _header(headers: Mapping[str, str] | None, name: str) -> str | None:
    """Return one header value as a string (case-insensitive), or None."""
    if headers is None:
        return None
    try:
        value = headers.get(name)
    except AttributeError:
        return None
    return value if isinstance(value, str) and value else None


def _names_account_problem(detail: object) -> bool:
    """Return True when an error body names a provider account problem."""
    error_type, code, message = upstream_error_fields(detail)
    if error_type.casefold() in _ACCOUNT_ERROR_TYPES:
        return True
    if code.casefold() in _ACCOUNT_ERROR_CODES:
        return True
    text = f"{message} {detail if isinstance(detail, str) else ''}".casefold()
    return any(marker in text for marker in _ACCOUNT_ERROR_MARKERS)


def classify_upstream_failure(
    status: object,
    detail: object = "",
    headers: Mapping[str, str] | None = None,
) -> UpstreamFailure | None:
    """
    Return why another platform route may serve a failed call, or None.

    Fails over on 402 (credits), 408/429, any 5xx and 401 (router or provider
    authentication). A 400/403 fails over only when the body names an account
    problem (error type/code or a known router message) or the router set
    Retry-After (an account cooldown), never for a bad request of our own.
    """
    if not isinstance(status, int) or isinstance(status, bool):
        return None
    if status == 402:
        return _CREDITS_FAILURE
    if status == 429:
        _type, code, _message = upstream_error_fields(detail)
        cooldown = (
            _header(headers, ROUTER_COOLDOWN_HEADER) is not None
            or code == "model_cooldown"
        )
        return UpstreamFailure(status, "rate_limited", router_cooldown=cooldown)
    if status in FAILOVER_STATUSES:
        return UpstreamFailure(status, "timeout")
    if 500 <= status <= 599:
        return UpstreamFailure(status, "server_error")
    if status == 401:
        return UpstreamFailure(status, "account")
    if status in {400, 403}:
        if _names_account_problem(detail):
            return UpstreamFailure(status, "account")
        if status == 400 and _header(headers, "retry-after") is not None:
            return UpstreamFailure(status, "cooldown")
    return None


def _raise_openrouter_http_error(exc: httpx.HTTPStatusError) -> NoReturn:
    """Map an upstream HTTP error to the right OpenRouter exception type."""
    response = exc.response
    status = response.status_code
    try:
        detail = response.text
    except httpx.ResponseNotRead:  # a streamed body that was never read
        detail = ""
    if status == 402:
        credits_error = OpenRouterCreditsExhaustedError(f"Upstream HTTP 402: {detail}")
        raise credits_error from exc
    failure = classify_upstream_failure(status, detail, response.headers)
    if failure is not None:
        raise OpenRouterRetryableError(
            status,
            f"Upstream HTTP {status}: {detail}",
            failure=failure,
        ) from exc
    raise OpenRouterRequestError(f"Upstream HTTP {status}: {detail}") from exc


def _routes_to_openrouter(model: object) -> bool:
    """Return True for OpenRouter-native models when OpenRouter is configured."""
    return bool(
        isinstance(model, str)
        and Settings.openrouter_api_key
        and model.startswith(("google/", "meta-", "deepseek/", "openrouter/"))
    )


def chat_completions_url(*, model: str | None = None) -> str:
    """Full URL for POST /chat/completions."""
    # Fast path for OpenRouter-native models
    if _routes_to_openrouter(model):
        return f"{Settings.openrouter_base_url}/chat/completions"
    return f"{Settings.openai_base_url}/chat/completions"


def resolve_api_key(explicit: str | None = None, *, model: str | None = None) -> str:
    """Return API key from argument or settings, or raise if missing."""
    if explicit:
        return explicit
    if _routes_to_openrouter(model) and Settings.openrouter_api_key:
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


def _skipped_combo(model: str, failed_model: object, failure: UpstreamFailure | None) -> bool:
    """
    Return True when fallback ``model`` would only retry the model that failed.

    An Omniroute combo starts with its first step, so after that step failed
    the combo would call it again (2026-10-20: codex 502, then mirza-chat
    → codex 502 again, served after 14 s). A router cooldown is the exception:
    the router skips a cooling model without calling it.
    """
    if failure is not None and failure.router_cooldown:
        return False
    first_step = Settings.llm_combo_first_steps.get(model)
    return bool(first_step) and first_step == failed_model


def platform_fallback_bodies(
    body: dict,
    *,
    api_key: str | None,
    failure: UpstreamFailure | None = None,
) -> list[dict]:
    """
    Return ``body`` re-targeted at fallbacks to try in order.

    Order of defense:
    1. First try Omniroute default tier (mirza-chat) if the primary model fails.
    2. DeepSeek v4.1 Flash (opencode-go/deepseek-v4.1-flash).
    3. Final free fallback on OpenRouter (openrouter/free).

    The model that failed is never retried, also not as the first step of a
    combo (LLM_COMBO_FIRST_STEPS), unless the router reported a cooldown.
    """
    if not Settings.platform_credits_fallback_enabled or api_key is not None:
        return []

    failed_model = body.get("model")
    omni_fallback = Settings.default_model or "mirza-chat"
    candidates = [
        omni_fallback,
        Settings.free_chat_model,
        *Settings.platform_credits_fallback_models,
    ]
    seen = {failed_model}
    bodies = []
    for model in candidates:
        if not model or model in seen:
            continue
        seen.add(model)
        if _skipped_combo(model, failed_model, failure):
            logger.info(
                "platform_provider.fallback_skipped model=%s failed_model=%s "
                "reason=combo_first_step_failed",
                model,
                failed_model,
            )
            continue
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


def _report_fallback_started(
    body: dict, failure: UpstreamFailure, fallbacks: list[dict]
) -> None:
    """Log why the primary route failed and which fallbacks are tried next."""
    if failure.reason == "credits":
        report_platform_credits_exhausted(body, fallbacks)
        return
    logger.warning(
        "platform_provider.fallback_started requested_model=%s status=%s "
        "reason=%s fallback_models=%s",
        body.get("model"),
        failure.status,
        failure.reason,
        ",".join(fallback["model"] for fallback in fallbacks),
    )


def _report_fallback_served(body: dict, fallback: dict, step: int) -> None:
    """Record that a fallback model, not the requested one, answered."""
    logger.info(
        "platform_provider.fallback_served requested_model=%s served_by=%s step=%d",
        body.get("model"),
        fallback.get("model"),
        step,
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


def _error_summary(error: object) -> str:
    """Short, single-line description of a failed attempt (no request content)."""
    if isinstance(error, OpenRouterRequestError) and isinstance(
        error.__cause__, httpx.HTTPStatusError
    ):
        error = error.__cause__
    if isinstance(error, OpenRouterError):
        error_type, code, message = upstream_error_fields(error.detail)
        text = " ".join(part for part in (error_type, code, message) if part)
    elif isinstance(error, httpx.HTTPStatusError):
        try:
            error_type, code, message = upstream_error_fields(error.response.text)
        except httpx.ResponseNotRead:
            error_type, code, message = "", "", ""
        text = " ".join(part for part in (error_type, code, message) if part)
    elif isinstance(error, BaseException):
        text = f"{type(error).__name__}: {error}"
    else:
        text = str(error)
    return " ".join(text.split())[:_LOG_TEXT_LIMIT] or "-"


@dataclass(slots=True)
class _LlmCall:
    """One HTTP attempt at an LLM route, logged once as an ``llm.call`` line."""

    requested_model: object
    url: str
    step: int = 0
    stream: bool = False
    started_at: float = field(default_factory=time.monotonic)
    status: int | None = None
    served_model: str | None = None
    response_id: str | None = None
    router_request_id: str | None = None
    done: bool = False
    _sse_tail: bytes = b""
    _sniff_budget: int = _SNIFF_LIMIT_BYTES

    def observe_response(self, response: object) -> None:
        """Record the status and router correlation id of a response."""
        status = getattr(response, "status_code", None)
        if isinstance(status, int) and not isinstance(status, bool):
            self.status = status
        headers = getattr(response, "headers", None)
        for name in _ROUTER_ID_HEADERS:
            value = _header(headers, name)
            if value:
                self.router_request_id = value[:128]
                break

    def observe_payload(self, data: object) -> None:
        """Record the served model and response id from a completion body."""
        if not isinstance(data, dict):
            return
        model, response_id = data.get("model"), data.get("id")
        if self.served_model is None and isinstance(model, str) and model:
            self.served_model = model[:_LOG_TEXT_LIMIT]
        if self.response_id is None and isinstance(response_id, str) and response_id:
            self.response_id = response_id[:128]

    def observe_sse_bytes(self, chunk: bytes) -> None:
        """Read the served model from the first SSE events (bounded) of a stream."""
        if self.served_model is not None or self._sniff_budget <= 0:
            return
        self._sniff_budget -= len(chunk)
        *lines, rest = (self._sse_tail + chunk).split(b"\n")
        for line in lines:
            payload = line.strip().removeprefix(b"data:").strip()
            if not payload.startswith(b"{"):
                continue
            with suppress(ValueError):
                self.observe_payload(json.loads(payload))
            if self.served_model is not None:
                self._sse_tail = b""
                return
        self._sse_tail = rest[-_SNIFF_LIMIT_BYTES:]

    def finish(
        self,
        *,
        error: object = None,
        status: int | None = None,
        outcome: str | None = None,
    ) -> None:
        """Log this attempt once: INFO when it succeeded, WARNING otherwise."""
        if self.done:
            return
        self.done = True
        if status is not None:
            self.status = status
        elif isinstance(error, (OpenRouterError, OpenRouterRetryableError)):
            self.status = error.status_code
        elif isinstance(error, httpx.HTTPStatusError):
            self.status = error.response.status_code
        failed = error is not None
        outcome = outcome or ("error" if failed else "ok")
        call_logger.log(
            logging.WARNING if failed else logging.INFO,
            "llm.call trace_id=%s step=%d requested_model=%s served_model=%s "
            "status=%s latency_ms=%d stream=%s host=%s router_request_id=%s "
            "response_id=%s outcome=%s error=%s",
            get_trace_id() or "-",
            self.step,
            self.requested_model,
            self.served_model or "-",
            self.status if self.status is not None else "-",
            round((time.monotonic() - self.started_at) * 1000),
            str(self.stream).lower(),
            urlsplit(self.url).hostname or "-",
            self.router_request_id or "-",
            self.response_id or "-",
            outcome,
            _error_summary(error) if failed else "-",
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
    body: dict,
    *,
    url: str,
    headers: dict[str, str],
    http_timeout: float,
    step: int = 0,
) -> dict:
    """POST one chat/completions request; return its JSON, retrying disconnects."""
    max_retries = 2
    for attempt in range(max_retries + 1):
        call = _LlmCall(body.get("model"), url, step=step)
        try:
            async with httpx.AsyncClient() as client:
                resp = await client.post(
                    url, json=body, headers=headers, timeout=http_timeout
                )
                call.observe_response(resp)
                resp.raise_for_status()
                data = resp.json()
        except httpx.HTTPStatusError as e:
            call.finish(error=e)
            _raise_openrouter_http_error(e)
        except ValueError as e:  # a 2xx whose body is not JSON
            call.finish(error=e)
            raise
        except (httpx.RemoteProtocolError, httpx.ConnectError, httpx.ReadError) as e:
            call.finish(error=e)
            if attempt < max_retries:
                logger.warning(
                    "LLM upstream connection dropped (%s), retrying attempt %d/%d...",
                    e,
                    attempt + 1,
                    max_retries,
                )
                await asyncio.sleep(0.3 * (attempt + 1))
                continue
            error = OpenRouterRetryableError(
                503, f"Upstream connection failed: {e}", failure=_CONNECTION_FAILURE
            )
            raise error from e
        except httpx.RequestError as e:
            call.finish(error=e)
            error = OpenRouterRetryableError(
                503, f"Upstream request failed: {e}", failure=_CONNECTION_FAILURE
            )
            raise error from e
        call.observe_payload(data)
        call.finish()
        return data


async def complete_chat_json(
    body: dict,
    *,
    api_key: str | None = None,
    http_timeout: float = 120.0,
) -> dict:
    """
    POST chat/completions and return parsed JSON (raises on HTTP errors).

    On platform credentials only, exhausted credits or retryable upstream
    failures (see classify_upstream_failure: 408/429/5xx, connection errors
    and provider account errors) can be served by the configured fallback
    route (see platform_fallback_bodies). Explicit caller API keys never
    receive a free platform fallback.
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
        failure = error.failure or _CONNECTION_FAILURE
        fallbacks = platform_fallback_bodies(body, api_key=api_key, failure=failure)
        if not fallbacks:
            raise
        primary_error = error
    _report_fallback_started(body, failure, fallbacks)
    for step, fallback in enumerate(fallbacks, start=1):
        fb_model = fallback.get("model")
        url, headers = fallback_target_for_model(fb_model)
        try:
            data = await _post_chat_json(
                fallback, url=url, headers=headers, http_timeout=http_timeout, step=step
            )
        except OpenRouterRequestError as error:
            _report_fallback_model_failed(fallback, error)
        else:
            _report_fallback_served(body, fallback, step)
            return data
    _report_fallback_exhausted(body)
    raise primary_error


async def _check_stream_status(resp: httpx.Response, call: _LlmCall | None) -> None:
    """Record a streamed response and raise for its status with the body read."""
    if call is not None:
        call.observe_response(resp)
    try:
        resp.raise_for_status()
    except httpx.HTTPStatusError:
        # Read the error body so it can be classified (429 vs an account
        # error) after the stream is closed.
        await resp.aread()
        raise


async def _iter_chat_chunks(
    body: dict,
    *,
    url: str,
    headers: dict[str, str],
    http_timeout: float,
    call: _LlmCall | None = None,
) -> AsyncGenerator[dict, None]:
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
                await _check_stream_status(resp, call)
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
) -> AsyncGenerator[str, None]:
    """Stream chat/completions and yield text content deltas."""
    pairs = stream_chat_deltas_with_usage(
        body, api_key=api_key, http_timeout=http_timeout
    )
    try:
        async for delta, _usage in pairs:
            if delta:
                yield delta
    finally:
        await pairs.aclose()


async def stream_chat_deltas_with_usage(
    body: dict,
    *,
    api_key: str | None = None,
    http_timeout: float = 120.0,
) -> AsyncGenerator[tuple[str, dict | None], None]:
    """
    Stream chat/completions, yielding ``(text_delta, usage)`` per chunk.

    ``usage`` is ``None`` on every chunk except the terminal one, where
    OpenRouter includes a usage object by default (no ``stream_options``
    needed) -- callers that need to bill a streamed call for its real
    reported cost, not an estimate, should keep the last non-None usage
    seen across the iteration. Usage also carries ``model``: the model
    that served the reply, which differs after a platform-credits fallback.
    """
    pairs = _stream_with_platform_fallback(
        _iter_chat_deltas, body, api_key=api_key, http_timeout=http_timeout
    )
    try:
        async for pair in pairs:
            yield pair
    finally:
        # A consumer that stops early closes the upstream stream now, not
        # whenever the generator is garbage collected.
        await pairs.aclose()


async def _logged_stream[T](
    open_stream: Callable[..., AsyncGenerator[T, None]],
    body: dict,
    *,
    url: str,
    headers: dict[str, str],
    http_timeout: float,
    step: int,
) -> AsyncGenerator[T, None]:
    """Relay one streaming attempt and log it as one ``llm.call`` line."""
    call = _LlmCall(body.get("model"), url, step=step, stream=True)
    items = open_stream(
        body, url=url, headers=headers, http_timeout=http_timeout, call=call
    )
    completed = False
    try:
        async for item in items:
            yield item
        completed = True
    except Exception as error:
        call.finish(error=error)
        raise
    finally:
        # A consumer that stops early (client disconnect) closes the stream.
        await items.aclose()
        call.finish(outcome=None if completed else "aborted")


async def _stream_with_platform_fallback[T](
    open_stream: Callable[..., AsyncGenerator[T, None]],
    body: dict,
    *,
    api_key: str | None,
    http_timeout: float,
) -> AsyncGenerator[T, None]:
    """
    Stream ``body``; on a failover error, stream the first fallback that works.

    Fails over for the same errors as complete_chat_json (credits, 408/429,
    5xx, connection and account errors). Status errors arrive before the
    first item, so a reply that started is never restarted on another model.
    """
    model = body.get("model")
    started = False
    items = _logged_stream(
        open_stream,
        body,
        url=chat_completions_url(model=model),
        headers=build_headers(api_key=api_key, model=model),
        http_timeout=http_timeout,
        step=0,
    )
    try:
        async for item in items:
            started = True
            yield item
    except (OpenRouterError, OpenRouterRequestError) as error:
        failure = None if started else error.failure
        fallbacks = (
            platform_fallback_bodies(body, api_key=api_key, failure=failure)
            if failure is not None
            else []
        )
        if not fallbacks:
            raise
        primary_error = error
    else:
        return
    finally:
        await items.aclose()
    _report_fallback_started(body, failure, fallbacks)
    for step, fallback in enumerate(fallbacks, start=1):
        fb_model = fallback.get("model")
        url, headers = fallback_target_for_model(fb_model)
        started = False
        items = _logged_stream(
            open_stream,
            fallback,
            url=url,
            headers=headers,
            http_timeout=http_timeout,
            step=step,
        )
        try:
            async for item in items:
                started = True
                yield item
        except (OpenRouterError, OpenRouterRequestError) as error:
            if started:
                raise
            _report_fallback_model_failed(fallback, error)
        else:
            _report_fallback_served(body, fallback, step)
            return
        finally:
            await items.aclose()
    _report_fallback_exhausted(body)
    raise primary_error


def _delta_and_usage(
    chunk_data: dict, body: dict
) -> tuple[str, dict | None]:
    """Return the text delta and terminal usage of one parsed stream chunk."""
    usage = chunk_data.get("usage")
    usage = usage if isinstance(usage, dict) else None
    choices = chunk_data.get("choices") or []
    content = ""
    if choices:
        content = (choices[0].get("delta") or {}).get("content") or ""
    if usage:
        # Name the model that served the call, so callers bill it.
        usage = {**usage, "model": body.get("model")}
    return content, usage


async def _iter_chat_deltas(
    body: dict,
    *,
    url: str,
    headers: dict[str, str],
    http_timeout: float,
    call: _LlmCall | None = None,
) -> AsyncGenerator[tuple[str, dict | None], None]:
    """Yield ``(text_delta, usage)`` from one streaming request."""
    chunks = _iter_chat_chunks(
        body, url=url, headers=headers, http_timeout=http_timeout, call=call
    )
    try:
        async for chunk_data in chunks:
            if call is not None:
                call.observe_payload(chunk_data)
            content, usage = _delta_and_usage(chunk_data, body)
            if content or usage:
                yield content, usage
    except httpx.HTTPStatusError as e:
        _raise_openrouter_http_error(e)
    except httpx.RequestError as e:
        error = OpenRouterRetryableError(
            503, f"Upstream request failed: {e}", failure=_CONNECTION_FAILURE
        )
        raise error from e
    finally:
        await chunks.aclose()


async def _post_logged(
    client: httpx.AsyncClient,
    body: dict,
    *,
    url: str,
    headers: dict[str, str],
    http_timeout: float,
    step: int,
) -> httpx.Response:
    """POST one chat/completions request and log it as one ``llm.call`` line."""
    call = _LlmCall(body.get("model"), url, step=step)
    try:
        resp = await client.post(url, json=body, headers=headers, timeout=http_timeout)
    except httpx.RequestError as error:
        call.finish(error=error)
        raise
    call.observe_response(resp)
    status = resp.status_code
    if isinstance(status, int) and status >= 400:
        call.finish(
            error=OpenRouterError(status, _response_text(resp), headers=resp.headers)
        )
        return resp
    with suppress(ValueError):
        call.observe_payload(resp.json())
    call.finish()
    return resp


async def post_chat_completion_unchecked(
    body: dict,
    *,
    api_key: str | None = None,
    http_timeout: float = 120.0,
) -> httpx.Response:
    """
    POST chat/completions without raising on non-2xx (for proxies).

    Fails over like complete_chat_json (credits, 408/429, 5xx, connection and
    account errors) on platform credentials, and returns the first successful
    fallback response. When every fallback fails the primary response is
    returned (or its connection error raised) so the caller sees the cause.
    """
    model = body.get("model")
    async with httpx.AsyncClient() as client:
        resp: httpx.Response | None = None
        connection_error: httpx.RequestError | None = None
        try:
            resp = await _post_logged(
                client,
                body,
                url=chat_completions_url(model=model),
                headers=build_headers(api_key=api_key, model=model),
                http_timeout=http_timeout,
                step=0,
            )
        except httpx.RequestError as error:
            connection_error = error
            failure: UpstreamFailure | None = _CONNECTION_FAILURE
        else:
            failure = classify_upstream_failure(
                resp.status_code, _response_text(resp), resp.headers
            )
        fallbacks = (
            platform_fallback_bodies(body, api_key=api_key, failure=failure)
            if failure is not None
            else []
        )
        if failure is None or not fallbacks:
            if connection_error is not None:
                raise connection_error
            return resp
        _report_fallback_started(body, failure, fallbacks)
        for step, fallback in enumerate(fallbacks, start=1):
            fb_model = fallback.get("model")
            fb_url, fb_headers = fallback_target_for_model(fb_model)
            try:
                free = await _post_logged(
                    client,
                    fallback,
                    url=fb_url,
                    headers=fb_headers,
                    http_timeout=http_timeout,
                    step=step,
                )
            except httpx.RequestError as error:
                _report_fallback_model_failed(fallback, error)
                continue
            if free.is_success:
                _report_fallback_served(body, fallback, step)
                return free
            _report_fallback_model_failed(
                fallback, OpenRouterError(free.status_code, _response_text(free))
            )
        _report_fallback_exhausted(body)
        if connection_error is not None:
            raise connection_error
        return resp


def _response_text(resp: httpx.Response) -> str:
    """Return a response body as text, or '' when it cannot be read."""
    try:
        text = resp.text
    except httpx.ResponseNotRead:
        return ""
    return text if isinstance(text, str) else ""


async def stream_chat_completion_bytes(
    body: dict,
    *,
    api_key: str | None = None,
    http_timeout: float = 120.0,
) -> AsyncGenerator[bytes, None]:
    """Stream raw SSE bytes; raises OpenRouterError if the status is not OK."""
    chunks = _stream_with_platform_fallback(
        _iter_completion_bytes, body, api_key=api_key, http_timeout=http_timeout
    )
    try:
        async for chunk in chunks:
            yield chunk
    finally:
        await chunks.aclose()


async def _relay_completion_bytes(
    resp: httpx.Response,
    queue: Queue[bytes | Exception | None],
    call: _LlmCall | None,
) -> None:
    """Queue one streamed response's bytes, or the error that ends it."""
    if call is not None:
        call.observe_response(resp)
    if resp.status_code >= 400:
        err = await resp.aread()
        error = OpenRouterError(
            resp.status_code,
            err.decode(errors="replace"),
            headers=getattr(resp, "headers", None),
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
            if call is not None:
                call.observe_sse_bytes(chunk)
            await queue.put(chunk)


async def _iter_completion_bytes(
    body: dict,
    *,
    url: str,
    headers: dict[str, str],
    http_timeout: float,
    call: _LlmCall | None = None,
) -> AsyncGenerator[bytes, None]:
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
                await _relay_completion_bytes(resp, queue, call)
        except httpx.RequestError as error:
            # Same as complete_chat_json: a connection error before the first
            # byte is served by a fallback route; after it, the caller sees an
            # upstream error instead of a raw transport exception.
            await queue.put(
                OpenRouterError(
                    503,
                    f"Upstream request failed: {type(error).__name__}: {error}",
                    failure=_CONNECTION_FAILURE,
                )
            )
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

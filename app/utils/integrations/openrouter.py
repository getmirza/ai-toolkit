"""Shared OpenRouter HTTP client helpers (chat completions + SSE)."""

import asyncio
import json
import logging
import re
import time
from asyncio import Queue, create_task
from collections.abc import AsyncGenerator, Callable, Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field
from typing import Final, NoReturn, cast
from urllib.parse import urlsplit

import httpx
import yaml

from server.config import Settings
from utils.billing.free_models import is_free_model
from utils.integrations.direct_providers import (
    PROVIDERS as DIRECT_PROVIDERS,
)
from utils.integrations.direct_providers import (
    adapt_request,
    direct_target,
    is_direct,
    split_direct,
)
from utils.prom import REGISTRY, Counter
from utils.tracing import get_trace_id

logger = logging.getLogger(__name__)

# How each direct provider answered a chain attempt. The Groq rate-limit alert
# reads rate_limited / (ok + rate_limited + failed) (monitoring/host-alerts).
DIRECT_CALLS = REGISTRY.register(
    Counter(
        "mirza_toolkit_direct_calls_total",
        "Chain attempts on direct providers: served, rate limited (429) or failed.",
        {
            "provider": tuple(DIRECT_PROVIDERS),
            "outcome": ("ok", "rate_limited", "failed"),
        },
    )
)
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
    "subscription is required",
    # Antigravity through Omniroute: 403 "Verify your account to continue."
    "verify your account",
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
_LOG_TEXT_LIMIT: Final = 200
# Provider messages for these statuses can echo key fragments ("Incorrect API
# key provided: sk-..."), so only their type/code and known router markers are
# logged, as images._upstream_error does.
_KEY_ECHO_STATUSES: Final = frozenset({401, 403})

# Omniroute commits a stream that has no first byte after ~1 s to HTTP 200
# and sends keepalive chunks until its handler answers; a handler failure
# then arrives in-band as ``data: {"error": {...}}`` (open-sse/utils/
# earlyStreamKeepalive.ts: OPENAI_KEEPALIVE_FRAME, OPENAI_CHAT_ERROR_FRAME).
# OpenRouter reports a mid-stream failure the same way.
_KEEPALIVE_ID: Final = "chatcmpl-keepalive"
_KEEPALIVE_MODEL: Final = "keepalive"
# HTTP status of an in-band error by its code, then by its type (Omniroute
# config/errorConfig.ts ERROR_TYPES plus the OpenAI/OpenRouter names).
_IN_BAND_ERROR_STATUSES: Final = {
    "bad_request": 400,
    "context_length_exceeded": 400,
    "invalid_request_error": 400,
    "authentication_error": 401,
    "invalid_api_key": 401,
    "billing_error": 402,
    "payment_required": 402,
    "permission_error": 403,
    "permission_denied": 403,
    "model_not_found": 404,
    "rate_limit_error": 429,
    "rate_limit_exceeded": 429,
    "model_cooldown": 429,
    "internal_server_error": 500,
    "bad_gateway": 502,
    "service_unavailable": 503,
    "gateway_timeout": 504,
}
_SSE_EVENT_END: Final = re.compile(rb"\r\n\r\n|\n\n|\r\r")
# Deadline of one attempt at a free model (the last-resort tail of a
# prompt's chain), so a slow-to-fail free route cannot hold the request (a
# free OpenRouter model took ~40 s to answer 429) while long legitimate work
# still fits. It scales with the request (see free_tail_deadline):
#   clamp(BASE + PER_1K * (input tokens + max_tokens) / 1000, MIN, MAX)
# Input tokens are estimated as message characters / 4; a request without
# max_tokens counts FREE_TAIL_DEFAULT_MAX_TOKENS. PER_1K = 20 s allows
# ~50 output tokens/s, the slowest free route measured (routeway, ~16 s
# for a ~600-token translation) with headroom. Examples: a title (~300 in,
# 80 out) gets 60 s; a 12,000-character chunk with max_tokens 8000
# (~3,000 + 8,000 tokens) gets 250 s.
FREE_TAIL_TIMEOUT_S: Final = 60.0  # floor (MIN)
FREE_TAIL_BASE_S: Final = 30.0
FREE_TAIL_S_PER_1K_TOKENS: Final = 20.0
FREE_TAIL_MAX_TIMEOUT_S: Final = 600.0
FREE_TAIL_DEFAULT_MAX_TOKENS: Final = 4000
_CHARS_PER_TOKEN: Final = 4
# Key of the chain id that served a call, in its response and provider_meta.
CHAIN_MODEL_KEY: Final = "chain_model"
# A chain stops walking after this many consecutive attempts the router did
# not answer at all (connection error or our own deadline): the router is
# down and every further entry would wait the same way.
ROUTER_DOWN_AFTER: Final = 2
_ROUTER_SILENCE_REASONS: Final = frozenset({"connection", "no_answer", "deadline"})
# Connect-phase timeout for every LLM request: a router that is down is
# known in seconds, not after the full read timeout.
CONNECT_TIMEOUT_S: Final = 5.0
# A listed model the router does not know (or has no route for). The
# platform chain does not fail over on these: a proxy client's typo must
# get its 404. A per-prompt chain names its models itself, so it moves on.
_UNAVAILABLE_MODEL_STATUSES: Final = frozenset({400, 404, 422})
# Phrases that by themselves name an unknown or unavailable model.
_UNAVAILABLE_MODEL_MARKERS: Final = (
    "model_not_found",
    "model_not_available",
    "unknown model",
    "invalid model",
    "no such model",
    "not a valid model",
    "unsupported model",
    "model is not supported",
    # Omniroute 3.8.52, 2026-10-24: "Model 'x' is not available in the
    # active live catalog for provider 'codex'." (HTTP 400)
    "not available in the active live catalog",
)
# Generic phrases count only when they follow the word "model" on the same
# line, within 160 characters ("The model `gpt-6.1-sol` does not exist"), so
# "file does not exist" or a context-length / parameter error never fails
# over.
_UNAVAILABLE_MODEL_PATTERNS: Final = (
    re.compile(
        r"\bmodel\b[^\n]{0,160}?\b(?:not found|does not exist|doesn't exist"
        r"|is not available|not available|is unavailable|was not found)\b"
    ),
)


@dataclass(frozen=True, slots=True)
class UpstreamFailure:
    """Why a platform-credential LLM call may be served by a fallback route."""

    status: int
    reason: str
    # The router answered from its own cooldown and will skip the model itself.
    router_cooldown: bool = False


_CREDITS_FAILURE: Final = UpstreamFailure(402, "credits")
# Could not reach the endpoint at all (connect refused, connect timeout).
_CONNECTION_FAILURE: Final = UpstreamFailure(503, "connection")
# Reached it, but no (complete) answer: read timeout, dropped connection.
_NO_ANSWER_FAILURE: Final = UpstreamFailure(503, "no_answer")
# Our own per-attempt deadline ran out before any HTTP answer came back.
_DEADLINE_FAILURE: Final = UpstreamFailure(408, "deadline")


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
    # Upstream status and error body, when the failure came with them.
    status_code: int | None = None
    upstream_body: str | None = None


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


class RouterUnavailableError(OpenRouterRetryableError):
    """
    The router itself stopped answering: a chain gave up early.

    Raised after ROUTER_DOWN_AFTER consecutive attempts through the router
    ended in a connection error or our own deadline (no HTTP answer at
    all). The router normally answers an upstream failure with its own
    status, so silence means the router is down and the rest of the chain
    would only wait the same way.
    """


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


def names_unavailable_model(status: object, detail: object = "") -> bool:
    """
    Return True when an upstream error says the requested model is unknown.

    Any 404 from chat/completions names a missing model or route; a 400/422
    does only when its error type, code or message says so.
    """
    if not isinstance(status, int) or isinstance(status, bool):
        return False
    if status not in _UNAVAILABLE_MODEL_STATUSES:
        return False
    if status == 404:
        return True
    error_type, code, message = upstream_error_fields(detail)
    text = f"{error_type} {code} {message}".casefold()
    if any(marker in text for marker in _UNAVAILABLE_MODEL_MARKERS):
        return True
    return any(pattern.search(text) for pattern in _UNAVAILABLE_MODEL_PATTERNS)


def _transport_failure(error: BaseException) -> UpstreamFailure:
    """
    Return the failure of a transport error (no HTTP status came back).

    A connect error or connect timeout means the endpoint is unreachable;
    anything later (read timeout, dropped connection) means it was reached
    but did not answer, which a slow upstream also causes.
    """
    if isinstance(error, (httpx.ConnectError, httpx.ConnectTimeout)):
        return _CONNECTION_FAILURE
    return _NO_ANSWER_FAILURE


def _http_timeout(seconds: float) -> httpx.Timeout:
    """Return httpx timeouts: ``seconds`` per read, CONNECT_TIMEOUT_S to connect."""
    return httpx.Timeout(seconds, connect=min(CONNECT_TIMEOUT_S, seconds))


def _upstream_request_error(
    status: int,
    body: str,
    headers: Mapping[str, str] | None = None,
    *,
    source: str = "HTTP",
) -> OpenRouterRequestError:
    """Map an upstream failure to the right OpenRouter exception type."""
    message = f"Upstream {source} {status}: {body}"
    error: OpenRouterRequestError
    if status == 402:
        error = OpenRouterCreditsExhaustedError(message)
    else:
        failure = classify_upstream_failure(status, body, headers)
        error = (
            OpenRouterRetryableError(status, message, failure=failure)
            if failure is not None
            else OpenRouterRequestError(message)
        )
    error.status_code = status
    error.upstream_body = body
    return error


def _raise_openrouter_http_error(exc: httpx.HTTPStatusError) -> NoReturn:
    """Map an upstream HTTP error to the right OpenRouter exception type."""
    response = exc.response
    try:
        detail = response.text
    except httpx.ResponseNotRead:  # a streamed body that was never read
        detail = ""
    raise _upstream_request_error(
        response.status_code, detail, response.headers
    ) from exc


@dataclass(frozen=True, slots=True)
class _InBandError:
    """An error event inside a stream that the router committed to HTTP 200."""

    # The status the event stated, or the one its error code/type implies.
    status: int
    # ``{"error": {...}}`` as JSON, the shape of an HTTP error body.
    body: str
    stated: bool


def _http_error_status(value: object) -> int | None:
    """Return ``value`` when it is an HTTP error status (400-599), else None."""
    if isinstance(value, int) and not isinstance(value, bool) and 400 <= value <= 599:
        return value
    return None


def _in_band_error(data: dict) -> _InBandError | None:
    """
    Return the error carried by one parsed stream chunk, or None.

    An error without a known status, code or type is taken as a 502: the
    upstream failed after the router had committed to HTTP 200 (Omniroute's
    generic ``stream_error``), so another route may serve the call.
    """
    error = data.get("error")
    if not error:
        return None
    if not isinstance(error, dict):
        error = {"message": str(error)}
    body = json.dumps({"error": error}, ensure_ascii=False, default=str)
    for value in (
        data.get("status_code"),
        error.get("status_code"),
        error.get("status"),
        error.get("code"),
    ):
        status = _http_error_status(value)
        if status is not None:
            return _InBandError(status, body, stated=True)
    for name in (error.get("code"), error.get("type")):
        status = _IN_BAND_ERROR_STATUSES.get(str(name or "").casefold())
        if status is not None:
            return _InBandError(status, body, stated=False)
    return _InBandError(502, body, stated=False)


def _is_keepalive_chunk(data: dict) -> bool:
    """Return True for a router keepalive chunk: no content, usage or error."""
    if data.get("id") != _KEEPALIVE_ID and data.get("model") != _KEEPALIVE_MODEL:
        return False
    if data.get("usage") or data.get("error"):
        return False
    choices = data.get("choices")
    if not isinstance(choices, list):
        return choices is None
    return all(
        isinstance(choice, dict)
        and not choice.get("delta")
        and not choice.get("message")
        for choice in choices
    )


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


def build_headers(
    *, api_key: str | None = None, model: str | None = None
) -> dict[str, str]:
    """Build authorization and JSON headers for OpenRouter."""
    return {
        "Authorization": f"Bearer {resolve_api_key(api_key, model=model)}",
        "Content-Type": "application/json",
        "HTTP-Referer": "https://getmirza.ir",
        "X-Title": "Mirza",
    }


def _skipped_combo(
    model: str, failed_model: object, failure: UpstreamFailure | None
) -> bool:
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

    # The proxy passes the caller's "model" through, which may not be a string.
    requested = body.get("model")
    failed_model = requested if isinstance(requested, str) else None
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
                _log_text(failed_model),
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
        _log_text(body.get("model")),
        failure.status,
        failure.reason,
        ",".join(fallback["model"] for fallback in fallbacks),
    )


def _report_fallback_served(body: dict, fallback: dict, step: int) -> None:
    """Record that a fallback model, not the requested one, answered."""
    logger.info(
        "platform_provider.fallback_served requested_model=%s served_by=%s step=%d",
        _log_text(body.get("model")),
        fallback.get("model"),
        step,
    )


def _report_fallback_model_failed(fallback: dict, error: Exception) -> None:
    """Log one free model that could not serve; the next one is tried."""
    status = getattr(error, "status_code", None)
    logger.warning(
        "platform_credits.fallback_model_failed model=%s status=%s error=%s",
        fallback["model"],
        status if status is not None else "-",
        _error_summary(error, status=status),
    )


def _report_fallback_exhausted(body: dict) -> None:
    """Alert that no free model could serve; the user gets the 402 error."""
    logger.critical(
        "platform_credits.fallback_failed requested_model=%s "
        "action=user_request_failed",
        body.get("model"),
    )


def _log_text(value: object) -> str:
    """Return ``value`` as one bounded log token (it may come from a caller)."""
    return " ".join(str(value).split())[:_LOG_TEXT_LIMIT] or "-"


def _upstream_body(error: object) -> object:
    """Return the upstream error body that ``error`` carries, or None."""
    if isinstance(error, OpenRouterError):
        return error.detail
    if isinstance(error, OpenRouterRequestError):
        return error.upstream_body
    if isinstance(error, httpx.HTTPStatusError):
        try:
            return error.response.text
        except httpx.ResponseNotRead:
            return ""
    return None


def _error_summary(error: object, *, status: int | None = None) -> str:
    """
    Short, single-line description of a failed attempt (no request content).

    For 401/403 the upstream message is replaced by the router markers it
    names, since provider messages for those can echo key fragments.
    """
    body = _upstream_body(error)
    if body is not None:
        error_type, code, message = upstream_error_fields(body)
        if status in _KEY_ECHO_STATUSES:
            text = message.casefold()
            markers = [marker for marker in _ACCOUNT_ERROR_MARKERS if marker in text]
            message = f"({'; '.join(markers)})" if markers else ""
        summary = " ".join(part for part in (error_type, code, message) if part)
    elif isinstance(error, BaseException):
        summary = f"{type(error).__name__}: {error}"
    else:
        summary = str(error)
    return _log_text(summary)


class ModelChainError(ValueError):
    """Raised for an empty or malformed per-prompt model list."""


@dataclass(slots=True)
class ModelChain:
    """
    A prompt's ordered model list (primary first), shared by one job's calls.

    Only these models are tried, in this order; the platform chain
    (DEFAULT_MODEL, FREE_CHAT_MODEL, ...) is not appended. Once a model
    serves a call, later calls of the same job start at that model
    (``start``), so the parts of one chunked document are not written by a
    mix of models.
    """

    models: tuple[str, ...]
    name: str = "-"
    start: int = 0
    # Overall deadline of one call through the chain, all attempts included;
    # None means Settings.llm_chain_deadline_s (interactive calls).
    deadline_s: float | None = None
    # A list that stands in for a model that already failed: its first entry
    # is a replacement nobody asked for, so it moves on for any request
    # error, like every later entry (no bad-request stop).
    replaces_failed: bool = False
    # Seconds one attempt at a chain entry may take ("*": every other entry);
    # None: only the chain's budget and the model's own timeout apply.
    attempt_s: Mapping[str, float] | None = None
    # An empty reply the model ended normally (finish_reason "stop") is an
    # answer, not a failure: OCR of a picture with no text (AI-TOOLKIT-3E: a
    # photo sticker; every model answered "" and the user got an error).
    empty_ok: bool = False

    @property
    def budget_s(self) -> float:
        """Seconds one call through this chain may take in total."""
        return self.deadline_s or Settings.llm_chain_deadline_s

    def attempt_cap(self, model: str, remaining: float) -> float:
        """Return the time an attempt at ``model`` may take, at most ``remaining``."""
        if not self.attempt_s:
            return remaining
        cap = self.attempt_s.get(model, self.attempt_s.get("*"))
        return remaining if cap is None else min(cap, remaining)

    def __post_init__(self) -> None:
        """Reject an empty list, non-string entries and duplicates."""
        models = tuple(self.models)
        if not models:
            error = ModelChainError(f"{self.name}: model list is empty")
            raise error
        for model in models:
            if not isinstance(model, str) or not model.strip():
                error = ModelChainError(f"{self.name}: invalid model {model!r}")
                raise error
        if len(set(models)) != len(models):
            error = ModelChainError(f"{self.name}: duplicate model in {models}")
            raise error
        self.models = models

    @classmethod
    def of(
        cls, models: "ModelChain | Sequence[str] | None", *, name: str | None = None
    ) -> "ModelChain | None":
        """Return ``models`` as a chain; a plain list gets a fresh chain."""
        if models is None or isinstance(models, ModelChain):
            return models
        return cls(tuple(models), name=name or "-")

    @property
    def current(self) -> str:
        """The model the next call starts with."""
        return self.models[self.start]

    def advance(self) -> bool:
        """
        Move past the current model, which answered but unusably.

        For callers that validate the reply themselves (e.g. JSON a model
        returned as prose). Return False when there is no next model.
        """
        if self.start + 1 >= len(self.models):
            return False
        self.start += 1
        return True

    def served(self, model: str) -> None:
        """Make later calls start at ``model`` (never move back up the list)."""
        with suppress(ValueError):
            self.start = max(self.start, self.models.index(model))


# --- the automatic chat model ------------------------------------------------
# "mirza-chat" (DEFAULT_MODEL) is what the bot, the app and chat threads ask
# for. It is served by the ordered list in prompts/_chat.yaml, like a
# prompt's own list (owner, 2026-11-01: the cheap group's order).
AUTO_CHAT_MODEL: Final = "mirza-chat"
AUTO_CHAT_FILE: Final = "_chat.yaml"


def auto_chat_chain(model: object, *, api_key: str | None = None) -> ModelChain | None:
    """
    Return the model list that serves a request for ``model``, or None.

    Only the automatic chat model on platform credentials has one. The file
    is read on every call, so an edited order applies at once. A missing or
    broken file is logged and the request goes to the router as sent.
    """
    if model != AUTO_CHAT_MODEL or api_key is not None:
        return None
    path = Settings.prompts_dir / AUTO_CHAT_FILE
    try:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        return ModelChain(tuple(raw["models"]), name=AUTO_CHAT_MODEL)
    except (OSError, yaml.YAMLError, KeyError, TypeError, ModelChainError) as error:
        logger.exception(
            "llm.auto_chat_chain_unreadable path=%s error=%s action=send_as_is",
            path,
            type(error).__name__,
        )
        return None


def _chain_for(
    body: dict,
    fallback_models: "ModelChain | Sequence[str] | None",
    *,
    api_key: str | None,
) -> ModelChain | None:
    """Return the caller's list, else the automatic chat model's, else None."""
    chain = ModelChain.of(fallback_models)
    if chain is not None:
        return chain
    return _auto_chain_for(body, api_key=api_key)


def _fallback_chain(body: dict, *, api_key: str | None) -> ModelChain | None:
    """
    Return the list that serves a named model after it failed, or None.

    The automatic chat model's list without the model that failed (owner,
    2026-11-01: the general chain is the cheap group's order). None keeps
    the older platform chain (platform_fallback_bodies): a caller key,
    fallback switched off, an image (the list has text-only entries) or an
    unreadable list.
    """
    if (
        api_key is not None
        or not Settings.platform_credits_fallback_enabled
        or _has_image(body)
    ):
        return None
    chain = auto_chat_chain(AUTO_CHAT_MODEL)
    if chain is None:
        return None
    failed = body.get("model")
    models = tuple(model for model in chain.models if model != failed)
    if not models:
        return None
    return ModelChain(models, name=f"{AUTO_CHAT_MODEL}-fallback", replaces_failed=True)


async def _complete_fallback_chain(
    body: dict,
    chain: ModelChain,
    failure: UpstreamFailure,
    *,
    http_timeout: float,
) -> dict | None:
    """Serve a failed named-model call from ``chain``; None when none serves."""
    _report_fallback_started(body, failure, [{"model": m} for m in chain.models])
    try:
        data = await _complete_with_chain(
            body, chain, api_key=None, http_timeout=http_timeout
        )
    except (OpenRouterError, OpenRouterRequestError, ValueError):
        # ValueError: a reply body that is not JSON, or a malformed list
        # (ModelChainError). The caller gets the named model's own error.
        _report_fallback_exhausted(body)
        return None
    _report_fallback_served(body, {"model": chain.current}, chain.start + 1)
    return data


async def _stream_fallback_chain[T](
    open_stream: Callable[..., AsyncGenerator[T]],
    body: dict,
    chain: ModelChain,
    failure: UpstreamFailure,
    primary_error: Exception,
    *,
    http_timeout: float,
) -> AsyncGenerator[T]:
    """Stream a failed named-model call from ``chain``, else raise the first error."""
    _report_fallback_started(body, failure, [{"model": m} for m in chain.models])
    started = False
    pairs = usage_seen = False
    items = _stream_with_model_chain(
        open_stream, body, chain, api_key=None, http_timeout=http_timeout
    )
    try:
        async for item in items:
            started = started or _opens_reply(item)
            if isinstance(item, tuple) and len(item) == 2:
                pairs = True
                usage_seen = usage_seen or isinstance(item[1], dict)
            yield item
    except (OpenRouterError, OpenRouterRequestError, ModelChainError):
        if started:
            raise
        _report_fallback_exhausted(body)
        raise primary_error from None
    finally:
        await items.aclose()
    _report_fallback_served(body, {"model": chain.current}, chain.start + 1)
    if pairs and not usage_seen:
        # A (delta, usage) stream without a usage chunk still names the list
        # entry that served, so billing does not price it as the named model
        # (a free entry bills 0); see stream_chat_deltas_with_usage.
        yield cast("T", ("", {"model": chain.current, CHAIN_MODEL_KEY: chain.current}))


def _has_image(body: dict) -> bool:
    """Return True when a message of ``body`` carries an image part."""
    for message in body.get("messages") or []:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, list) and any(
            isinstance(part, dict) and part.get("type") == "image_url"
            for part in content
        ):
            return True
    return False


def _auto_chain_for(body: dict, *, api_key: str | None) -> ModelChain | None:
    """
    Return the automatic chat model's list for ``body``, or None.

    A request with an image keeps the router combo: every combo model reads
    images, while the list has text-only entries (DeepSeek, gpt-oss).
    """
    chain = auto_chat_chain(body.get("model"), api_key=api_key)
    if chain is not None and _has_image(body):
        logger.info("llm.auto_chat_chain_skipped reason=image model=%s", chain.name)
        return None
    return chain


def _error_response(error: Exception) -> httpx.Response:
    """Turn a failed chain walk into the response a proxy caller expects."""
    status = getattr(error, "status_code", None)
    if not isinstance(status, int) or status < 400:
        status = 503
    detail = getattr(error, "upstream_body", None) or getattr(error, "detail", None)
    if not isinstance(detail, str) or not detail:
        error_body = {"error": {"message": str(error), "type": "upstream_error"}}
        detail = json.dumps(error_body)
    return httpx.Response(
        status, content=detail.encode(), headers={"Content-Type": "application/json"}
    )


def chain_failure(error: object) -> UpstreamFailure | None:
    """
    Return why a per-prompt chain may try its next model after ``error``.

    The platform failover reasons (classify_upstream_failure) plus a model
    the router does not know (404, or 400/422 naming an unknown model).
    """
    failure = getattr(error, "failure", None)
    if isinstance(failure, UpstreamFailure):
        return failure
    status = getattr(error, "status_code", None)
    if names_unavailable_model(status, _upstream_body(error) or ""):
        return UpstreamFailure(status, "model_unavailable")
    return None


@dataclass(slots=True)
class _ChainReport:
    """Collects why chain models were skipped; logs one ``llm.chain`` line."""

    chain: ModelChain
    skipped: list[str] = field(default_factory=list)
    stopped: str | None = None
    # Consecutive attempts the router did not answer at all, and how many
    # of them could not even connect (only those open the breaker).
    router_silences: int = 0
    router_connect_failures: int = 0
    # When the walk switched to direct entries (loop time), for their reserve.
    bypass_since: float | None = None
    # Why Omniroute entries are skipped for direct ones ("breaker_open" or
    # "router_unreachable"); None while Omniroute is used.
    bypass: str | None = None

    def sticky(self) -> None:
        """Record the models a previous call of this job already moved past."""
        self.skipped.extend(
            f"{model}:sticky" for model in self.chain.models[: self.chain.start]
        )

    def failed(
        self, model: str, error: object, failure: UpstreamFailure | None
    ) -> None:
        """Record one model that could not serve the call."""
        status = getattr(error, "status_code", None)
        if failure is not None:
            reason = f"{failure.status}/{failure.reason}"
        elif status is not None:
            reason = f"{status}/request_error"
        else:
            reason = type(error).__name__
        self.skipped.append(f"{model}:{reason}")
        if is_direct(model):
            limited = failure is not None and failure.status == 429
            DIRECT_CALLS.inc(
                provider=split_direct(model)[0],
                outcome="rate_limited" if limited else "failed",
            )

    def skip(self, model: str, reason: str) -> None:
        """Record an entry that was not tried (router_down, no_key)."""
        self.skipped.append(f"{model}:{reason}")

    def combo_skipped(self, model: str) -> None:
        """Record a combo whose first step is the model that just failed."""
        self.skipped.append(f"{model}:combo_first_step_failed")

    def router_silent(self, model: str, failure: UpstreamFailure | None) -> bool:
        """
        Count an attempt the router did not answer; True when it looks down.

        Only connection errors and our own deadline count (no HTTP status
        came back), only through the gateway (not direct OpenRouter), and
        only ROUTER_DOWN_AFTER in a row; any HTTP answer resets the count.
        """
        silent = (
            failure is not None
            and failure.reason in _ROUTER_SILENCE_REASONS
            and not _routes_to_openrouter(model)
        )
        if silent:
            self.router_silences += 1
            if failure.reason == "connection":
                self.router_connect_failures += 1
        else:
            self.router_silences = 0
            self.router_connect_failures = 0
        return self.router_silences >= ROUTER_DOWN_AFTER

    def log(self, served_by: str | None) -> None:
        """Log the chain, the model that served and why earlier ones were skipped."""
        # A model a previous part of the same job moved past is expected,
        # not a failure of this call.
        only_sticky = all(entry.endswith(":sticky") for entry in self.skipped)
        if served_by and is_direct(served_by):
            DIRECT_CALLS.inc(provider=split_direct(served_by)[0], outcome="ok")
        level = logging.INFO if served_by and only_sticky else logging.WARNING
        logger.log(
            level,
            "llm.chain trace_id=%s prompt=%s chain=%s served_by=%s skipped=%s%s%s",
            get_trace_id() or "-",
            _log_text(self.chain.name),
            ">".join(self.chain.models),
            served_by or "-",
            ",".join(self.skipped) or "-",
            f" bypass={self.bypass}" if self.bypass else "",
            f" stopped={self.stopped}" if self.stopped else "",
        )
        _trace_event(
            "llm.chain",
            status="ok" if served_by else "fail",
            model=served_by,
            detail=(
                f"prompt={_log_text(self.chain.name)} "
                f"skipped={','.join(self.skipped) or '-'}"
                + (f" bypass={self.bypass}" if self.bypass else "")
                + (f" stopped={self.stopped}" if self.stopped else "")
            ),
        )

    def out_of_time(self, remaining: float) -> bool:
        """Return True (and record it) when the chain's deadline has passed."""
        if remaining > 0:
            return False
        self.stopped = "chain_deadline"
        return True


def _chain_candidates(chain: ModelChain, *, api_key: str | None) -> list[str]:
    """
    Models to try for one call: the chain from its sticky start.

    Like the platform chain, a caller-supplied API key or
    PLATFORM_CREDITS_FALLBACK_ENABLED=false keeps the call on one model.
    """
    candidates = list(chain.models[chain.start :])
    if api_key is not None or not Settings.platform_credits_fallback_enabled:
        return candidates[:1]
    return candidates


# A model that ran past its own attempt cap in a chain a person waits on
# (``attempt_s``) is skipped this long: a hung Groq would otherwise cost every
# keyboard cleanup its whole cap before the next entry (review 2026-12-01).
TIMEOUT_COOLDOWN_S: Final = 30.0


def _note_rate_limit(
    model: str, failure: UpstreamFailure | None, chain: ModelChain | None = None
) -> None:
    """Start ``model``'s cooldown when it answered 429, or hit a waiting chain's cap."""
    if failure is None:
        return
    if failure.reason == "rate_limited":
        MODEL_COOLDOWNS.start(model, Settings.llm_model_cooldown_s)
    elif failure is _DEADLINE_FAILURE and chain is not None and chain.attempt_s:
        MODEL_COOLDOWNS.start(model, TIMEOUT_COOLDOWN_S)


def _without_cooling(candidates: list[str], report: "_ChainReport") -> list[str]:
    """
    Return ``candidates`` with the models that answered 429 lately moved last.

    The ready models are asked first; the cooling ones stay as a last resort
    instead of being dropped, so a request is not failed while a model that
    may have recovered was never asked (AI-TOOLKIT-38: the only ready model
    refused the request as too large and the chain gave up).
    """
    ready = [model for model in candidates if not MODEL_COOLDOWNS.is_cooling(model)]
    if not ready or len(ready) == len(candidates):
        return candidates
    cooling = [model for model in candidates if model not in ready]
    for model in cooling:
        report.skip(model, "cooling")
    return ready + cooling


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
    tokens_in: int | None = None
    tokens_out: int | None = None
    cost: float | None = None

    def observe_usage(self, usage: object) -> None:
        """Record token counts and cost when the body reports them."""
        if not isinstance(usage, dict):
            return
        pairs = (("tokens_in", "prompt_tokens"), ("tokens_out", "completion_tokens"))
        for attr, key in pairs:
            value = usage.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                setattr(self, attr, value)
        cost = usage.get("cost")
        if isinstance(cost, (int, float)) and not isinstance(cost, bool):
            self.cost = float(cost)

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
        if not isinstance(data, dict) or _is_keepalive_chunk(data):
            # A router keepalive names no real model or response.
            return
        self.observe_usage(data.get("usage"))
        model, response_id = data.get("model"), data.get("id")
        if self.served_model is None and isinstance(model, str) and model:
            self.served_model = _log_text(model)
        if self.response_id is None and isinstance(response_id, str) and response_id:
            self.response_id = _log_text(response_id)[:128]

    def finish(
        self,
        *,
        error: object = None,
        outcome: str | None = None,
        in_band: _InBandError | None = None,
    ) -> None:
        """
        Log this attempt once: INFO when it succeeded, WARNING otherwise.

        An in-band stream error keeps the HTTP status the stream was sent
        with unless the error event stated its own.
        """
        if self.done:
            return
        self.done = True
        error_status: int | None = None
        if in_band is not None:
            error_status = in_band.status
            if in_band.stated:
                self.status = in_band.status
        elif isinstance(error, (OpenRouterError, OpenRouterRequestError)):
            error_status = error.status_code
        elif isinstance(error, httpx.HTTPStatusError):
            error_status = error.response.status_code
        if in_band is None and error_status is not None:
            self.status = error_status
        failed = error is not None
        outcome = outcome or ("error" if failed else "ok")
        summary = "-"
        if failed:
            summary = _error_summary(error, status=error_status or self.status)
            if in_band is not None:
                summary = f"in_band {summary}"
        call_logger.log(
            logging.WARNING if failed else logging.INFO,
            "llm.call trace_id=%s step=%d requested_model=%s served_model=%s "
            "status=%s latency_ms=%d stream=%s host=%s router_request_id=%s "
            "response_id=%s outcome=%s error=%s",
            get_trace_id() or "-",
            self.step,
            _log_text(self.requested_model),
            self.served_model or "-",
            self.status if self.status is not None else "-",
            round((time.monotonic() - self.started_at) * 1000),
            str(self.stream).lower(),
            urlsplit(self.url).hostname or "-",
            self.router_request_id or "-",
            self.response_id or "-",
            outcome,
            summary,
        )
        _trace_event(
            "llm.call",
            status="fail" if failed else ("ok" if outcome == "ok" else "skip"),
            duration_ms=round((time.monotonic() - self.started_at) * 1000),
            model=self.served_model or _log_text(self.requested_model),
            tokens_in=self.tokens_in,
            tokens_out=self.tokens_out,
            cost=self.cost,
            detail=(
                f"status={self.status if self.status is not None else '-'} "
                f"attempt={self.step} outcome={outcome}"
                + ("" if summary == "-" else f" error={summary}")
            ),
        )


def _trace_event(step: str, **fields: object) -> None:
    """Add a model step to the active request's event log (never raises)."""
    try:
        from apps.trace.services import emit

        emit(step, **fields)
    except Exception:
        logger.debug("llm trace event failed", exc_info=True)


def extract_provider_meta(data: dict, *, provider: str) -> dict[str, object]:
    """Return normalized provider usage metadata from a completion response."""
    meta: dict[str, object] = {
        "provider": provider,
        "id": data.get("id"),
        "model": data.get("model"),
        "usage": data.get("usage"),
        "raw_cost": data.get("cost") or data.get("total_cost"),
    }
    if data.get(CHAIN_MODEL_KEY):
        meta[CHAIN_MODEL_KEY] = data[CHAIN_MODEL_KEY]
    return meta


def billed_model(provider_meta: dict, default: object = "") -> str:
    """
    Return the model id a call is billed as.

    The chain id that served it when the call used a prompt's model list
    (the router may report another name), else the reported model.
    """
    return str(
        provider_meta.get(CHAIN_MODEL_KEY)
        or provider_meta.get("model")
        or default
        or ""
    )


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
                    url, json=body, headers=headers, timeout=_http_timeout(http_timeout)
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
                503, f"Upstream connection failed: {e}", failure=_transport_failure(e)
            )
            raise error from e
        except httpx.RequestError as e:
            call.finish(error=e)
            error = OpenRouterRetryableError(
                503, f"Upstream request failed: {e}", failure=_transport_failure(e)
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
    fallback_models: ModelChain | Sequence[str] | None = None,
) -> dict:
    """
    POST chat/completions and return parsed JSON (raises on HTTP errors).

    On platform credentials only, exhausted credits or retryable upstream
    failures (see classify_upstream_failure: 408/429/5xx, connection errors
    and provider account errors) can be served by the configured fallback
    route (see platform_fallback_bodies). Explicit caller API keys never
    receive a free platform fallback.

    With ``fallback_models`` (a prompt's ``models:`` list) only those
    models are tried, in order, and ``body["model"]`` is ignored; see
    _complete_with_chain. A request for the automatic chat model uses its
    own list the same way (auto_chat_chain).
    """
    chain = _chain_for(body, fallback_models, api_key=api_key)
    if chain is not None:
        return await _complete_with_chain(
            body, chain, api_key=api_key, http_timeout=http_timeout
        )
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
        fallback_chain = _fallback_chain(body, api_key=api_key)
        fallbacks = (
            []
            if fallback_chain is not None
            else platform_fallback_bodies(body, api_key=api_key, failure=failure)
        )
        if fallback_chain is None and not fallbacks:
            raise
        primary_error = error
    if fallback_chain is not None:
        data = await _complete_fallback_chain(
            body, fallback_chain, failure, http_timeout=http_timeout
        )
        if data is None:
            raise primary_error
        return data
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


def _request_tokens(body: dict) -> int:
    """Estimate input tokens + max_tokens of a chat request (no tokenizer)."""
    chars = 0
    for message in body.get("messages") or []:
        content = message.get("content") if isinstance(message, dict) else None
        if isinstance(content, str):
            chars += len(content)
        elif isinstance(content, list):
            chars += sum(
                len(part["text"])
                for part in content
                if isinstance(part, dict) and isinstance(part.get("text"), str)
            )
    max_tokens = body.get("max_tokens")
    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool):
        max_tokens = FREE_TAIL_DEFAULT_MAX_TOKENS
    return chars // _CHARS_PER_TOKEN + max(max_tokens, 0)


def free_tail_deadline(body: dict) -> float:
    """Return the overall deadline of one free-model attempt for ``body``."""
    scaled = FREE_TAIL_BASE_S + FREE_TAIL_S_PER_1K_TOKENS * (
        _request_tokens(body) / 1000
    )
    return min(FREE_TAIL_MAX_TIMEOUT_S, max(FREE_TAIL_TIMEOUT_S, scaled))


def _attempt_timeout(model: str, http_timeout: float, body: dict) -> float:
    """
    Return the time one chain attempt at ``model`` may take.

    A free model gets free_tail_deadline(body), which scales with the
    request and may exceed the caller's http_timeout, so a long free
    answer is not cut at the default 120 s. Others keep http_timeout.
    The chain's remaining budget caps both (see _post_with_deadline).
    """
    if is_free_model(model):
        return free_tail_deadline(body)
    return http_timeout


async def _post_with_deadline(
    body: dict,
    *,
    url: str,
    headers: dict[str, str],
    http_timeout: float,
    step: int,
    remaining: float,
    chain_model: str | None = None,
) -> dict:
    """
    Run _post_chat_json for one chain attempt under a hard deadline.

    The deadline is the attempt's own timeout (_attempt_timeout of the
    chain entry), capped by what is left of the chain's overall budget. The
    same value is the httpx timeout, and asyncio.wait_for enforces it over
    the whole attempt, retries included. When it runs out, the attempt
    fails as our own "deadline" (no HTTP answer), so the next model is tried.
    """
    model = chain_model or str(body.get("model"))
    deadline = min(_attempt_timeout(model, http_timeout, body), remaining)
    post = _post_chat_json(
        body, url=url, headers=headers, http_timeout=deadline, step=step
    )
    try:
        return await asyncio.wait_for(post, deadline)
    except TimeoutError as error:
        message = f"{model}: no reply within {deadline:g} s"
        raise OpenRouterRetryableError(
            408, message, failure=_DEADLINE_FAILURE
        ) from error


class _RouterBreaker:
    """
    Remembers that Omniroute could not be reached, process-wide.

    Opened when a chain's silent streak (ROUTER_DOWN_AFTER attempts without
    an HTTP answer) included a connect failure. A slow or hung answer alone
    (read timeout, our own deadline) does not open it, so two slow models
    never send the whole process to the paid direct providers. While open
    (ROUTER_BREAKER_COOLDOWN_S), new chains with usable direct entries start
    there. After the cooldown one chain at a time probes Omniroute (a lease
    of the same length); the others keep bypassing until it answers. Any
    HTTP answer from Omniroute closes the breaker.
    """

    def __init__(self) -> None:
        """Start closed."""
        self.open_until = 0.0
        self.probe_until = 0.0

    def is_open(self) -> bool:
        """Return True while the cooldown runs."""
        return time.monotonic() < self.open_until

    def should_bypass(self) -> bool:
        """Return True when a new chain should skip Omniroute right away."""
        if not self.open_until:
            return False
        now = time.monotonic()
        if now < self.open_until:
            return True
        if now >= self.probe_until:
            # Cooldown over: this chain probes Omniroute; others keep away.
            self.probe_until = now + Settings.router_breaker_cooldown_s
            logger.info("llm.router_breaker.probe")
            return False
        return True

    def open(self) -> None:
        """Open (or extend) the breaker for the configured cooldown."""
        cooldown = Settings.router_breaker_cooldown_s
        self.open_until = time.monotonic() + cooldown
        self.probe_until = 0.0
        logger.warning("llm.router_breaker.open cooldown_s=%g", cooldown)

    def close(self) -> None:
        """Close the breaker: Omniroute answered."""
        if self.open_until:
            logger.info("llm.router_breaker.closed")
        self.open_until = 0.0
        self.probe_until = 0.0

    def reset(self) -> None:
        """Forget all state (tests)."""
        self.open_until = 0.0
        self.probe_until = 0.0


ROUTER_BREAKER: Final = _RouterBreaker()


class _ModelCooldowns:
    """
    Remembers which models answered 429 lately, process-wide.

    A rate-limited model keeps refusing for a while (the router says "all
    credentials are cooling down"). Without this memory every call of a job,
    e.g. each page of an OCR file, asks that model first and waits for the
    same refusal before the next model of its list serves it. A walk skips a
    cooling model while another one is left, and asks it again once
    LLM_MODEL_COOLDOWN_S has passed.
    """

    def __init__(self) -> None:
        """Start with no model cooling."""
        self.until: dict[str, float] = {}
        self.clock: Callable[[], float] = time.monotonic

    def start(self, model: str, seconds: float) -> None:
        """Mark ``model`` as cooling for ``seconds``; a later end wins."""
        if seconds <= 0:
            return
        end = self.clock() + seconds
        if end > self.until.get(model, 0.0):
            self.until[model] = end

    def is_cooling(self, model: str) -> bool:
        """Return True while ``model``'s cooldown runs."""
        end = self.until.get(model)
        if end is None:
            return False
        if self.clock() >= end:
            del self.until[model]
            return False
        return True

    def reset(self) -> None:
        """Forget all state (tests)."""
        self.until.clear()


MODEL_COOLDOWNS: Final = _ModelCooldowns()
# A failure that is not an HTTP error: the reply had no content.
_EMPTY_REPLY_FAILURE: Final = UpstreamFailure(502, "empty_reply")


@dataclass(frozen=True, slots=True)
class _Route:
    """Where one chain entry is sent: Omniroute, or a direct provider."""

    model: str  # the chain entry
    body_model: str  # the model id the endpoint expects
    url: str
    headers: dict[str, str]
    provider: str | None = None  # the direct provider, None for Omniroute

    @property
    def direct(self) -> bool:
        """True for a direct provider (not Omniroute)."""
        return self.provider is not None

    def request(self, body: dict, *, stream: bool = False) -> dict:
        """Return ``body`` as this endpoint expects it."""
        if self.provider is None:
            return {**body, "model": self.body_model}
        return adapt_request(self.provider, self.body_model, body, stream=stream)


def _route_for(model: str, *, api_key: str | None) -> _Route | None:
    """Return the route of a chain entry, or None for an unusable direct one."""
    if not is_direct(model):
        return _Route(
            model,
            model,
            chat_completions_url(model=model),
            build_headers(api_key=api_key, model=model),
        )
    target = direct_target(model)
    if target is None:
        return None
    return _Route(model, target.model, target.url, target.headers, target.provider.name)


def _has_usable_direct(models: Sequence[str]) -> bool:
    """Return True when any of ``models`` is a direct entry with a key."""
    return any(is_direct(m) and direct_target(m) is not None for m in models)


def _next_route(
    report: "_ChainReport", model: str, *, api_key: str | None
) -> _Route | None:
    """Return the route of the next entry, or None (recorded) to skip it."""
    if report.bypass and not is_direct(model):
        report.skip(model, "router_down")
        return None
    route = _route_for(model, api_key=api_key)
    if route is None:
        report.skip(model, "no_key")
    return route


def _attempt_failure(error: object, route: _Route) -> UpstreamFailure | None:
    """
    Return why the chain may move on after ``error`` at ``route``, or None.

    A direct provider's 400/422 also moves on: providers differ in which
    parameters they accept, so one rejecting a request says nothing about
    the next. So does its 401/403: a revoked or restricted key of one
    provider must not stop the chain (the cleanup chain starts on Groq).
    A 413 (request too large for this provider, e.g. Groq's tokens-per-minute
    limit counting max_tokens) moves on from any route: the next model may
    take it.
    """
    failure = chain_failure(error)
    status = getattr(error, "status_code", None)
    if failure is None and status == 413:
        return UpstreamFailure(413, "too_large")
    if failure is None and route.direct and status in {400, 401, 403, 422}:
        return UpstreamFailure(status, "direct_rejected")
    return failure


def _attempt_remaining(
    report: "_ChainReport", route: _Route, ends_at: float, now: float
) -> float:
    """
    Return the time left for one attempt.

    Direct entries reached through the bypass keep at least
    LLM_CHAIN_DIRECT_RESERVE_S from the moment the bypass started, even when
    the hung Omniroute attempts spent the shared budget.
    """
    remaining = ends_at - now
    if route.direct and report.bypass_since is not None:
        reserve = report.bypass_since + Settings.llm_chain_direct_reserve_s - now
        return max(remaining, reserve)
    return remaining


def _after_failure(
    report: "_ChainReport",
    route: _Route,
    failure: UpstreamFailure | None,
    rest: Sequence[str],
    now: float,
) -> bool:
    """
    Track Omniroute's health after a failed attempt; True to give up.

    A silent streak of ROUTER_DOWN_AFTER switches the walk to the direct
    entries left in ``rest`` (with none, it gives up). The breaker opens
    only when the streak included a connect failure.
    """
    if route.direct:
        return False
    if not report.router_silent(route.model, failure):
        if failure is None or failure.reason not in _ROUTER_SILENCE_REASONS:
            ROUTER_BREAKER.close()  # Omniroute answered with a status
        return False
    if report.router_connect_failures:
        ROUTER_BREAKER.open()
    if _has_usable_direct(rest):
        report.bypass = "router_unreachable"
        report.bypass_since = now
        return False
    return True


def _router_unavailable(
    chain: ModelChain, report: "_ChainReport", failure: UpstreamFailure | None
) -> RouterUnavailableError:
    """Build the error that ends a chain whose router stopped answering."""
    report.stopped = "router_unreachable"
    report.log(None)
    message = f"{chain.name}: Omniroute did not answer and no direct entry served"
    return RouterUnavailableError(503, message, failure=failure)


def _chain_exhausted(
    chain: ModelChain,
    report: "_ChainReport",
    first_error: Exception | None,
    failure: UpstreamFailure | None,
) -> NoReturn:
    """
    Raise the error of a chain walk that found no model to serve it.

    No attempt at all (every entry skipped, e.g. missing keys):
    ModelChainError. Omniroute bypassed and the direct entries failed too:
    RouterUnavailableError. Otherwise the first model's error.
    """
    if first_error is None:
        report.log(None)
        error = ModelChainError(f"{chain.name}: no usable model (missing keys)")
        raise error
    if report.bypass:
        raise _router_unavailable(chain, report, failure) from first_error
    report.log(None)
    raise first_error


def _start_bypass(
    report: "_ChainReport", candidates: Sequence[str], now: float
) -> None:
    """Start at the direct entries while the breaker is open."""
    if _has_usable_direct(candidates) and ROUTER_BREAKER.should_bypass():
        report.bypass = "breaker_open"
        report.bypass_since = now


def _is_empty_reply(data: dict) -> bool:
    """Return True for a completion whose first choice has no message or content."""
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        return False
    message = choices[0].get("message") if isinstance(choices[0], dict) else None
    if not isinstance(message, dict):
        return True  # no message at all: nothing to serve
    return not message.get("content") and not message.get("tool_calls")


def _finished_empty(data: dict) -> bool:
    """Return True when the model ended its reply normally with no text."""
    choices = data.get("choices")
    if not isinstance(choices, list) or not choices:
        return False
    choice = choices[0]
    return (
        isinstance(choice, dict)
        and isinstance(choice.get("message"), dict)
        and choice.get("finish_reason") == "stop"
    )


async def _post_route(
    route: _Route,
    body: dict,
    *,
    http_timeout: float,
    step: int,
    remaining: float,
    empty_ok: bool = False,
) -> dict:
    """
    Run one chain attempt at ``route``; an empty reply counts as a failure.

    A reasoning model can spend its whole token budget thinking and return
    no content; the next entry is then tried instead of returning "".
    """
    data = await _post_with_deadline(
        route.request(body),
        url=route.url,
        headers=route.headers,
        http_timeout=http_timeout,
        step=step,
        remaining=remaining,
        chain_model=route.model,
    )
    if _is_empty_reply(data) and not (empty_ok and _finished_empty(data)):
        message = f"{route.model}: empty reply"
        raise OpenRouterRetryableError(502, message, failure=_EMPTY_REPLY_FAILURE)
    return data


async def _complete_with_chain(
    body: dict,
    chain: ModelChain,
    *,
    api_key: str | None,
    http_timeout: float,
) -> dict:
    """
    Serve ``body`` with the first model of ``chain`` that answers.

    The first model tried moves on only for a failover reason (chain_failure:
    credits, 408/429, 5xx, connection, account, unknown model); any other
    error is a bad request and is raised at once. A later model moves on
    for any request error, as the platform chain does. When all fail, the
    first model's error is raised.

    The whole walk is bounded by ``chain.budget_s``: no attempt starts
    after it, and the running one is cut at it. ``direct:`` entries go to
    their provider without Omniroute (entries without a key are skipped).
    After ROUTER_DOWN_AFTER consecutive attempts Omniroute did not answer at
    all, the remaining Omniroute entries are skipped for the direct ones;
    with none left the walk stops with RouterUnavailableError.
    """
    report = _ChainReport(chain)
    report.sticky()
    loop = asyncio.get_running_loop()
    ends_at = loop.time() + chain.budget_s
    candidates = _without_cooling(_chain_candidates(chain, api_key=api_key), report)
    _start_bypass(report, candidates, loop.time())
    first_error: OpenRouterRequestError | None = None
    failed_model: str | None = None
    failure: UpstreamFailure | None = None
    for step, model in enumerate(candidates):
        if failed_model is not None and _skipped_combo(model, failed_model, failure):
            report.combo_skipped(model)
            continue
        route = _next_route(report, model, api_key=api_key)
        if route is None:
            continue
        remaining = _attempt_remaining(report, route, ends_at, loop.time())
        # The first attempt always runs; later ones only within the budget.
        if first_error is not None and report.out_of_time(remaining):
            break
        remaining = chain.attempt_cap(model, remaining)
        try:
            data = await _post_route(
                route,
                body,
                http_timeout=http_timeout,
                step=step,
                remaining=remaining,
                empty_ok=chain.empty_ok,
            )
        except OpenRouterRequestError as error:
            failure = _attempt_failure(error, route)
            report.failed(model, error, failure)
            _note_rate_limit(model, failure, chain)
            if first_error is None:
                first_error = error
                if failure is None and not chain.replaces_failed:
                    report.log(None)
                    raise
            rest = candidates[step + 1 :]
            if _after_failure(report, route, failure, rest, loop.time()):
                raise _router_unavailable(chain, report, failure) from error
            failed_model = model
            continue
        if not route.direct:
            ROUTER_BREAKER.close()
        chain.served(model)
        report.log(model)
        # The router may name the upstream model (auto/best-free answers as
        # "openai/gpt-oss-120b"); billing needs the chain id that was asked.
        return {**data, CHAIN_MODEL_KEY: model}
    _chain_exhausted(chain, report, first_error, failure)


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
) -> AsyncGenerator[dict]:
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
                    timeout=_http_timeout(http_timeout),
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
    fallback_models: ModelChain | Sequence[str] | None = None,
) -> AsyncGenerator[str]:
    """Stream chat/completions and yield text content deltas."""
    pairs = stream_chat_deltas_with_usage(
        body,
        api_key=api_key,
        http_timeout=http_timeout,
        fallback_models=fallback_models,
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
    fallback_models: ModelChain | Sequence[str] | None = None,
) -> AsyncGenerator[tuple[str, dict | None]]:
    """
    Stream chat/completions, yielding ``(text_delta, usage)`` per chunk.

    ``usage`` is ``None`` on every chunk except the terminal one, where
    OpenRouter includes a usage object by default (no ``stream_options``
    needed) -- callers that need to bill a streamed call for its real
    reported cost, not an estimate, should keep the last non-None usage
    seen across the iteration. Usage also carries ``model``: the model
    that served the reply, which differs after a platform-credits fallback.

    With ``fallback_models`` only the prompt's own models are tried, in
    order (see _stream_with_model_chain); so is the automatic chat model's
    list (auto_chat_chain).
    """
    chain = _chain_for(body, fallback_models, api_key=api_key)
    pairs = (
        _stream_with_model_chain(
            _iter_chat_deltas,
            body,
            chain,
            api_key=api_key,
            http_timeout=http_timeout,
        )
        if chain is not None
        else _stream_with_platform_fallback(
            _iter_chat_deltas, body, api_key=api_key, http_timeout=http_timeout
        )
    )
    usage_seen = False
    try:
        async for delta, usage in pairs:
            if usage is not None and chain is not None:
                usage_seen = True
                # The chain entry that served (set per attempt; a direct
                # entry's body model is the provider's own id).
                chain_model = usage.get(CHAIN_MODEL_KEY) or usage.get("model")
                usage = {**usage, CHAIN_MODEL_KEY: chain_model}
            yield delta, usage
    finally:
        # A consumer that stops early closes the upstream stream now, not
        # whenever the generator is garbage collected.
        await pairs.aclose()
    if chain is not None and not usage_seen:
        # A stream without a usage chunk still names the model that served
        # it, so billing does not fall back to the primary model's price
        # (a free tail model must bill 0). No token counts: callers keep
        # their estimate for paid models.
        yield "", {"model": chain.current, CHAIN_MODEL_KEY: chain.current}


def usage_has_tokens(usage: dict | None) -> bool:
    """Return True when a stream usage dict carries real token counts."""
    if not usage:
        return False
    return any(
        isinstance(usage.get(key), int) and not isinstance(usage.get(key), bool)
        for key in ("total_tokens", "prompt_tokens", "completion_tokens")
    )


class KeepaliveBytes(bytes):
    """Raw stream bytes without reply content: keepalives, comments, [DONE]."""

    __slots__ = ()


def _opens_reply(item: object) -> bool:
    """
    Return True when a stream item is part of the reply.

    Not a router keepalive, and for ``(delta, usage)`` items not a usage-only
    item without text.
    """
    if isinstance(item, tuple) and len(item) == 2:
        return bool(item[0])
    return not isinstance(item, KeepaliveBytes)


def _raise_if_empty(route: "_Route", *, started: bool) -> None:
    """Fail a stream attempt that ended without any reply text."""
    if not started:
        message = f"{route.model}: empty reply"
        raise OpenRouterRetryableError(502, message, failure=_EMPTY_REPLY_FAILURE)


async def _logged_stream[T](
    open_stream: Callable[..., AsyncGenerator[T]],
    body: dict,
    *,
    url: str,
    headers: dict[str, str],
    http_timeout: float,
    step: int,
) -> AsyncGenerator[T]:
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
    open_stream: Callable[..., AsyncGenerator[T]],
    body: dict,
    *,
    api_key: str | None,
    http_timeout: float,
) -> AsyncGenerator[T]:
    """
    Stream ``body``; on a failover error, stream the first fallback that works.

    Fails over for the same errors as complete_chat_json (credits, 408/429,
    5xx, connection and account errors), whether they arrive as an HTTP
    status or in-band after Omniroute committed a slow stream to HTTP 200.
    Only failures before the first reply item fail over (router keepalives
    are not reply items), so a reply that started is never restarted on
    another model; a later failure is raised to the caller.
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
            started = started or _opens_reply(item)
            yield item
    except (OpenRouterError, OpenRouterRequestError) as error:
        failure = None if started else error.failure
        fallback_chain, fallbacks = _fallback_plan(
            body, api_key=api_key, failure=failure
        )
        if failure is None or (fallback_chain is None and not fallbacks):
            raise
        primary_error = error
    else:
        return
    finally:
        await items.aclose()
    rest = (
        _stream_fallback_chain(
            open_stream,
            body,
            fallback_chain,
            failure,
            primary_error,
            http_timeout=http_timeout,
        )
        if fallback_chain is not None
        else _stream_fallback_bodies(
            open_stream,
            body,
            failure,
            fallbacks,
            primary_error,
            http_timeout=http_timeout,
        )
    )
    try:
        async for item in rest:
            yield item
    finally:
        await rest.aclose()


def _fallback_plan(
    body: dict, *, api_key: str | None, failure: UpstreamFailure | None
) -> tuple[ModelChain | None, list[dict]]:
    """Return what serves a failed call: the list, the older platform chain, or none."""
    if failure is None:
        return None, []
    chain = _fallback_chain(body, api_key=api_key)
    if chain is not None:
        return chain, []
    return None, platform_fallback_bodies(body, api_key=api_key, failure=failure)


async def _stream_fallback_bodies[T](
    open_stream: Callable[..., AsyncGenerator[T]],
    body: dict,
    failure: UpstreamFailure,
    fallbacks: list[dict],
    primary_error: Exception,
    *,
    http_timeout: float,
) -> AsyncGenerator[T]:
    """Stream the first of the older platform fallbacks that works."""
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
                started = started or _opens_reply(item)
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


async def _stream_with_model_chain[T](
    open_stream: Callable[..., AsyncGenerator[T]],
    body: dict,
    chain: ModelChain,
    *,
    api_key: str | None,
    http_timeout: float,
) -> AsyncGenerator[T]:
    """
    Stream ``body`` with the first model of ``chain`` that starts a reply.

    Same rules as _complete_with_chain. Only failures before the first
    reply item move on (router keepalives are not reply items), so a reply
    that started is never restarted on another model.

    The chain budget bounds the time to the first reply: no attempt starts
    after it, and each attempt's httpx (per-read) timeout is capped by what
    is left. A reply that has started is not cut.
    """
    report = _ChainReport(chain)
    report.sticky()
    loop = asyncio.get_running_loop()
    ends_at = loop.time() + chain.budget_s
    candidates = _chain_candidates(chain, api_key=api_key)
    _start_bypass(report, candidates, loop.time())
    first_error: OpenRouterError | OpenRouterRequestError | None = None
    failed_model: str | None = None
    failure: UpstreamFailure | None = None
    for step, model in enumerate(candidates):
        if failed_model is not None and _skipped_combo(model, failed_model, failure):
            report.combo_skipped(model)
            continue
        route = _next_route(report, model, api_key=api_key)
        if route is None:
            continue
        remaining = _attempt_remaining(report, route, ends_at, loop.time())
        # The first attempt always runs; later ones only within the budget.
        if first_error is not None and report.out_of_time(remaining):
            break
        remaining = chain.attempt_cap(model, remaining)
        started = False
        items = _logged_stream(
            open_stream,
            route.request(body, stream=True),
            url=route.url,
            headers=route.headers,
            # httpx applies this per read: a model that goes silent fails
            # within it, a stream that keeps sending is not cut.
            http_timeout=min(_attempt_timeout(model, http_timeout, body), remaining),
            step=step,
        )
        try:
            async for item in items:
                started = started or _opens_reply(item)
                yield _tag_chain_model(item, model)
            _raise_if_empty(route, started=started)
        except (OpenRouterError, OpenRouterRequestError) as error:
            failure = None if started else _attempt_failure(error, route)
            report.failed(model, error, failure)
            if started or (
                first_error is None and failure is None and not chain.replaces_failed
            ):
                report.log(None)
                raise
            first_error = first_error or error
            rest = candidates[step + 1 :]
            if _after_failure(report, route, failure, rest, loop.time()):
                raise _router_unavailable(chain, report, failure) from error
            failed_model = model
            continue
        finally:
            await items.aclose()
        if not route.direct:
            ROUTER_BREAKER.close()
        chain.served(model)
        report.log(model)
        return
    _chain_exhausted(chain, report, first_error, failure)


def _tag_chain_model[T](item: T, model: str) -> T:
    """Name the chain entry on a ``(delta, usage)`` item that carries usage."""
    if isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], dict):
        return cast("T", (item[0], {**item[1], CHAIN_MODEL_KEY: model}))
    if isinstance(item, bytes) and not isinstance(item, KeepaliveBytes):
        return cast("T", _tag_sse_usage(item, model))
    return item


def _tag_sse_usage(data: bytes, model: str) -> bytes:
    """
    Name the chain entry in the SSE events of ``data`` that carry usage.

    Billing reads it (billed_model): the router may name another model, e.g.
    auto/best-free answers as "openai/gpt-oss-120b", which is not free.
    """
    if b'"usage"' not in data:
        return data
    events = data.split(b"\n\n")
    for index, event in enumerate(events):
        payload = _sse_data(event)
        if payload is None or b'"usage"' not in payload:
            continue
        try:
            parsed = json.loads(payload)
        except ValueError:
            continue
        if isinstance(parsed, dict) and isinstance(parsed.get("usage"), dict):
            parsed[CHAIN_MODEL_KEY] = model
            events[index] = b"data: " + json.dumps(parsed).encode()
    return b"\n\n".join(events)


def _delta_and_usage(chunk_data: dict, body: dict) -> tuple[str, dict | None]:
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
) -> AsyncGenerator[tuple[str, dict | None]]:
    """
    Yield ``(text_delta, usage)`` from one streaming request.

    Keepalive chunks yield nothing. An in-band error chunk raises like the
    same HTTP error would, so a stream that failed after HTTP 200 is not
    mistaken for an empty reply.
    """
    chunks = _iter_chat_chunks(
        body, url=url, headers=headers, http_timeout=http_timeout, call=call
    )
    try:
        async for chunk_data in chunks:
            if not isinstance(chunk_data, dict):
                continue
            in_band = _in_band_error(chunk_data)
            if in_band is not None:
                error = _upstream_request_error(
                    in_band.status, in_band.body, source="in-band stream error"
                )
                if call is not None:
                    call.finish(error=error, in_band=in_band)
                raise error
            if call is not None:
                call.observe_payload(chunk_data)
            content, usage = _delta_and_usage(chunk_data, body)
            if content or usage:
                yield content, usage
    except httpx.HTTPStatusError as e:
        _raise_openrouter_http_error(e)
    except httpx.RequestError as e:
        if call is not None:
            call.finish(error=e)  # the transport error, not a synthetic 503
        error = OpenRouterRetryableError(
            503, f"Upstream request failed: {e}", failure=_transport_failure(e)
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


async def _post_with_chain(
    body: dict, chain: ModelChain, *, http_timeout: float
) -> httpx.Response:
    """Serve a proxy request with ``chain``; a failure comes back as a response."""
    try:
        data = await _complete_with_chain(
            body, chain, api_key=None, http_timeout=http_timeout
        )
    except (OpenRouterError, OpenRouterRequestError, ModelChainError) as error:
        return _error_response(error)
    return httpx.Response(200, json=data)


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

    The automatic chat model walks its own list instead (auto_chat_chain);
    when no entry serves, the first entry's error comes back as a response.
    """
    model = body.get("model")
    chain = _auto_chain_for(body, api_key=api_key)
    if chain is not None:
        return await _post_with_chain(body, chain, http_timeout=http_timeout)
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
        fallback_chain, fallbacks = _fallback_plan(
            body, api_key=api_key, failure=failure
        )
        served: httpx.Response | None = None
        if failure is not None and fallback_chain is not None:
            data = await _complete_fallback_chain(
                body, fallback_chain, failure, http_timeout=http_timeout
            )
            served = None if data is None else httpx.Response(200, json=data)
        elif failure is not None and fallbacks:
            served = await _post_fallback_bodies(
                client, body, failure, fallbacks, http_timeout=http_timeout
            )
        if served is not None:
            return served
        if connection_error is not None:
            raise connection_error
        return resp


async def _post_fallback_bodies(
    client: httpx.AsyncClient,
    body: dict,
    failure: UpstreamFailure,
    fallbacks: list[dict],
    *,
    http_timeout: float,
) -> httpx.Response | None:
    """Return the first older platform fallback that answers, or None."""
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
    return None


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
) -> AsyncGenerator[bytes]:
    """
    Stream raw SSE bytes, re-framed into whole events.

    Raises OpenRouterError if the status is not OK or the stream carries an
    in-band error event (which is not forwarded). The automatic chat model
    walks its own list (auto_chat_chain); its errors are raised as
    OpenRouterError too, so callers handle one error type.
    """
    chain = _auto_chain_for(body, api_key=api_key)
    chunks = (
        _stream_with_model_chain(
            _iter_completion_bytes,
            body,
            chain,
            api_key=api_key,
            http_timeout=http_timeout,
        )
        if chain is not None
        else _stream_with_platform_fallback(
            _iter_completion_bytes, body, api_key=api_key, http_timeout=http_timeout
        )
    )
    try:
        async for chunk in chunks:
            yield bytes(chunk) if isinstance(chunk, KeepaliveBytes) else chunk
    except (OpenRouterRequestError, ModelChainError) as error:
        if chain is None:
            raise
        response = _error_response(error)
        raise OpenRouterError(response.status_code, response.text) from error
    finally:
        await chunks.aclose()


def _split_sse_events(data: bytes) -> tuple[list[bytes], bytes]:
    """Split ``data`` into whole SSE events (with terminators) and the rest."""
    events: list[bytes] = []
    start = 0
    for match in _SSE_EVENT_END.finditer(data):
        events.append(data[start : match.end()])
        start = match.end()
    return events, data[start:]


def _sse_data(event: bytes) -> bytes | None:
    """Return the data payload of one SSE event, or None when it has none."""
    lines = []
    for raw_line in event.splitlines():
        line = raw_line.strip()
        if line.startswith(b"data:"):
            lines.append(line[5:].strip())
        elif line.startswith(b"{"):  # a bare JSON line, as _iter_chat_chunks reads
            lines.append(line)
    return b"\n".join(lines) if lines else None


class _SseEventRelay:
    """
    Re-frame a raw SSE byte stream into whole events and inspect them.

    Bytes without reply content (router keepalives, comments, [DONE]) are
    marked as KeepaliveBytes so a failover is still possible after them, the
    served model is read from the first reply event, and an in-band
    ``{"error": ...}`` event becomes an OpenRouterError instead of being
    forwarded as if it were part of a successful reply.
    """

    def __init__(self, call: _LlmCall | None) -> None:
        self._call = call
        self._buffer = b""
        self._replied = False

    def feed(self, chunk: bytes) -> list[bytes | OpenRouterError]:
        """Return the items of the events that ``chunk`` completes."""
        events, self._buffer = _split_sse_events(self._buffer + chunk)
        return self._items(events)

    def flush(self) -> list[bytes | OpenRouterError]:
        """Return the items of an unterminated last event, if any."""
        rest, self._buffer = self._buffer, b""
        return self._items([rest]) if rest else []

    def _items(self, events: list[bytes]) -> list[bytes | OpenRouterError]:
        items: list[bytes | OpenRouterError] = []
        batch = b""
        batch_replies = False
        for event in events:
            kind = self._inspect(event)
            if isinstance(kind, _InBandError):
                if batch:
                    items.append(batch if batch_replies else KeepaliveBytes(batch))
                items.append(self._error(kind))
                return items
            batch += event
            if kind:
                batch_replies = self._replied = True
        if batch:
            items.append(batch if batch_replies else KeepaliveBytes(batch))
        return items

    def _inspect(self, event: bytes) -> bool | _InBandError:
        """Return True for a reply event, False for a keepalive, or its error."""
        payload = _sse_data(event)
        if not payload or payload == b"[DONE]":
            return False
        call = self._call
        known = call is None or call.served_model is not None
        if self._replied and known and b'"error"' not in payload:
            return True  # nothing left to learn from parsing this event
        try:
            data = json.loads(payload)
        except ValueError:
            return True
        if not isinstance(data, dict):
            return True
        in_band = _in_band_error(data)
        if in_band is not None:
            return in_band
        if _is_keepalive_chunk(data):
            return False
        if call is not None:
            call.observe_payload(data)
        return True

    def _error(self, in_band: _InBandError) -> OpenRouterError:
        error = OpenRouterError(in_band.status, in_band.body)
        if self._call is not None:
            self._call.finish(error=error, in_band=in_band)
        return error


async def _queue_items(
    queue: Queue[bytes | Exception | None], items: list[bytes | OpenRouterError]
) -> bool:
    """Queue stream items; return True when the last one ends the stream."""
    for item in items:
        await queue.put(item)
    return bool(items) and isinstance(items[-1], Exception)


async def _relay_completion_bytes(
    resp: httpx.Response,
    queue: Queue[bytes | Exception | None],
    call: _LlmCall | None,
) -> None:
    """Queue one streamed response's SSE events, or the error that ends it."""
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
    relay = _SseEventRelay(call)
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
            if await _queue_items(queue, relay.feed(chunk)):
                return
    await _queue_items(queue, relay.flush())


async def _iter_completion_bytes(
    body: dict,
    *,
    url: str,
    headers: dict[str, str],
    http_timeout: float,
    call: _LlmCall | None = None,
) -> AsyncGenerator[bytes]:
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
            # upstream error instead of a raw transport exception. The attempt
            # is logged as the transport error, not as a synthetic 503.
            if call is not None:
                call.finish(error=error)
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

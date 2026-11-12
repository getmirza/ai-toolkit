"""Financial utilities for quota management and configurable usage metering."""

import asyncio
import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from decimal import Decimal
from typing import Any

import httpx
from fastapi_mongo_base.core.exceptions import BaseHTTPException
from ufaas import exceptions

from server.config import Settings
from utils.prom import REGISTRY, Counter

from .free_models import is_free_model
from .saas import QuotaSchema, UsageCreateSchema, UsageSchema

# Why a usage was not recorded. saas error codes are kept as they are; any
# other refusal is grouped by its HTTP class.
METER_FAILURE_REASONS = (
    "overdue_debt",
    "insufficient_credit",
    "insufficient_enrollment",
    "http_4xx",
    "http_5xx",
    "transport",
    "cancelled",
    "invalid",
    "other",
)
METER_FAILURES = REGISTRY.register(
    Counter(
        "mirza_toolkit_billing_meter_failures_total",
        "Usages saas did not record after all retries (work may be unbilled).",
        {"reason": METER_FAILURE_REASONS},
    )
)

# Empty string must become None — SaaS treats "" as a concrete variant and
# breaks matching against universal (variant=null) enrollments / quotas.
_raw_resource_variant = getattr(Settings, "UFAAS_RESOURCE_VARIANT", None)
resource_variant: str | None = _raw_resource_variant or None
DEFAULT_MARKUP = 1.2


def _as_float(value: object, default: float = 0.0) -> float:
    """Coerce JSON/config values to float."""
    if isinstance(value, bool):
        return default
    if isinstance(value, int | float):
        return float(value)
    if isinstance(value, Decimal):
        return float(value)
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return default
    return default


def log_metering_failure(task_uid: str, exc: BaseException, *, kind: str) -> None:
    """Log metering failures; user 402 is expected and must not hit Sentry."""
    logger = logging.getLogger(__name__)
    if isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code == 402:
        logger.warning(
            "Insufficient quota while metering %s task %s",
            kind,
            task_uid,
        )
        return
    logger.exception("Failed to meter %s usage for task %s", kind, task_uid)


def _insufficient_funds_error(message: str) -> exceptions.InsufficientFundsError:
    """Build an InsufficientFundsError across compatible ufaas versions."""
    try:
        return exceptions.InsufficientFundsError(message)
    except TypeError:
        error = exceptions.InsufficientFundsError.__new__(
            exceptions.InsufficientFundsError
        )
        Exception.__init__(error, 402, message)
        error.status_code = 402
        error.error_code = "insufficient_funds"
        error.detail = message
        error.message = {"en": message}
        error.data = {}
        return error


PricingSection = dict[str, object]
PricingConfig = dict[str, PricingSection]

DEFAULT_PRICING: PricingConfig = {
    "text": {
        "markup": DEFAULT_MARKUP,
        "default_per_1k_tokens": 1.0,
        "models": {},
    },
    "speech": {
        "markup": DEFAULT_MARKUP,
        "default_per_1k_chars": 0.5,
        "providers": {},
        "models": {},
    },
    "ocr": {
        "markup": DEFAULT_MARKUP,
        "default_per_page": 1.0,
        "engines": {},
    },
    "transcribe": {
        "markup": DEFAULT_MARKUP,
        "providers": {
            "soniox": {"per_minute": 1.0},
            # Economy tier: local Shenava CPU model at one tenth of Soniox.
            "shenava": {"per_minute": 0.1},
        },
    },
    "youtube": {
        "markup": DEFAULT_MARKUP,
        "per_request": 1.0,
    },
    "webpage": {
        "markup": DEFAULT_MARKUP,
        "per_request": 1.0,
    },
    "image": {
        "markup": DEFAULT_MARKUP,
        "default_per_image": 1.0,
        "models": {},
    },
    "web_search": {
        "markup": DEFAULT_MARKUP,
        "default_per_search": 1.0,
    },
    "video": {
        "markup": DEFAULT_MARKUP,
        "default_per_video": 1.0,
    },
    "voice_morph": {
        "markup": DEFAULT_MARKUP,
        "default_per_request": 1.0,
    },
}


def _pricing_section(value: object) -> PricingSection:
    """Normalize an untrusted pricing section to string-keyed values."""
    if not isinstance(value, dict):
        return {}
    return {key: item for key, item in value.items() if isinstance(key, str)}


def pricing_config() -> PricingConfig:
    """Return configured pricing rules with safe defaults."""
    configured = getattr(Settings, "pricing", None)
    if isinstance(configured, dict):
        configured_sections = {
            key: _pricing_section(value)
            for key, value in configured.items()
            if isinstance(key, str)
        }
        return {
            key: {**default_section, **configured_sections.get(key, {})}
            for key, default_section in DEFAULT_PRICING.items()
        } | {
            key: section
            for key, section in configured_sections.items()
            if key not in DEFAULT_PRICING
        }
    return DEFAULT_PRICING


def estimate_text_cost(
    *,
    model: str | None = None,
    usage: dict | None = None,
    raw_cost: float | int | str | None = None,
) -> float:
    """Estimate text model cost from provider usage metadata."""
    # Free models cost the platform nothing, so their replies are not
    # billed, like the grace tier: OpenRouter ``:free`` models and router
    # (platform-credits fallback) and every $0 entry of the model price
    # table (the free tail of the per-prompt chains).
    if is_free_model(model):
        return 0.0
    pricing = pricing_config()["text"]
    markup = _as_float(pricing.get("markup"), 1.0)
    if raw_cost is not None:
        return float(raw_cost) * markup

    total_tokens = 0
    if usage:
        total_tokens = int(usage.get("total_tokens") or 0)
        if not total_tokens:
            total_tokens = int(usage.get("prompt_tokens") or 0) + int(
                usage.get("completion_tokens") or 0
            )
    model_pricing = _pricing_section(pricing.get("models")).get(model or "", {})
    model_pricing = _pricing_section(model_pricing)
    per_1k = _as_float(
        model_pricing.get("per_1k_tokens") or pricing.get("default_per_1k_tokens"),
        1.0,
    )
    return (total_tokens / 1000) * per_1k * markup


def estimate_ocr_cost(*, pages: int, engine: str | None = None) -> float:
    """Estimate OCR cost by page count and engine."""
    pricing = pricing_config()["ocr"]
    engine_pricing = _pricing_section(pricing.get("engines")).get(engine or "", {})
    engine_pricing = _pricing_section(engine_pricing)
    per_page = _as_float(
        engine_pricing.get("per_page") or pricing.get("default_per_page"), 1.0
    )
    markup = _as_float(pricing.get("markup"), 1.0)
    return max(0, pages) * per_page * markup


def estimate_transcribe_cost(
    *, minutes: float, provider: str = "soniox", model: str | None = None
) -> float:
    """Estimate transcription cost by duration and provider."""
    pricing = pricing_config()["transcribe"]
    providers = _pricing_section(pricing.get("providers"))
    # A configured price table without this provider (production sets
    # AI_TOOLKIT_PRICING) must not bill it at the 1.0 fallback.
    default_providers = _pricing_section(DEFAULT_PRICING["transcribe"]["providers"])
    provider_pricing = providers.get(provider) or default_providers.get(provider, {})
    provider_pricing = _pricing_section(provider_pricing)
    model_pricing = _pricing_section(provider_pricing.get("models")).get(
        model or "", {}
    )
    model_pricing = _pricing_section(model_pricing)
    per_minute = _as_float(
        model_pricing.get("per_minute") or provider_pricing.get("per_minute"), 1.0
    )
    markup = _as_float(pricing.get("markup"), 1.0)
    return max(0.0, minutes) * per_minute * markup


def estimate_youtube_cost() -> float:
    """Estimate one YouTube transcript API request cost."""
    pricing = pricing_config()["youtube"]
    return _as_float(pricing.get("per_request"), 1.0) * _as_float(
        pricing.get("markup"), 1.0
    )


def estimate_fixed_cost(section: str, price_key: str) -> float:
    """Estimate a fixed-price operation with its configured markup."""
    pricing = pricing_config().get(section) or {}
    return _as_float(pricing.get(price_key), 1.0) * _as_float(
        pricing.get("markup"), 1.0
    )


def estimate_speech_cost(
    *, chars: int, provider: str | None = None, model: str | None = None
) -> float:
    """Estimate text-to-speech cost from input character count."""
    pricing = pricing_config()["speech"]
    provider_pricing = _pricing_section(pricing.get("providers")).get(
        provider or "", {}
    )
    provider_pricing = _pricing_section(provider_pricing)
    model_pricing = _pricing_section(pricing.get("models")).get(model or "", {})
    model_pricing = _pricing_section(model_pricing)
    provider_models = _pricing_section(provider_pricing.get("models"))
    model_pricing = {
        **_pricing_section(provider_models.get(model or "")),
        **model_pricing,
    }
    per_1k_chars = (
        model_pricing.get("per_1k_chars")
        or provider_pricing.get("per_1k_chars")
        or pricing.get("default_per_1k_chars")
    )
    base = (max(0, chars) / 1000) * _as_float(per_1k_chars, 0.5)
    return max(0.01, base * _as_float(pricing.get("markup"), 1.0))


def estimate_image_cost(*, count: int = 1, model: str | None = None) -> float:
    """Estimate image generation/edit cost with model override and markup."""
    pricing = pricing_config()["image"]
    model_pricing = _pricing_section(pricing.get("models")).get(model or "", {})
    model_pricing = _pricing_section(model_pricing)
    per_image = _as_float(
        model_pricing.get("per_image") or pricing.get("default_per_image"), 1.0
    )
    return max(0, count) * per_image * _as_float(pricing.get("markup"), 1.0)


@asynccontextmanager
async def get_ufaas_client() -> AsyncGenerator[httpx.AsyncClient]:
    """
    Create an async HTTP client configured for the uFaaS API.

    Yields:
        Configured httpx.AsyncClient for uFaaS API calls.
    """
    async with httpx.AsyncClient(
        base_url=Settings.finance_base_url or "https://getmirza.ir/api/saas/v1/",
        headers={"x-api-key": Settings.finance_api_key or ""},
    ) as client:
        yield client


def _task_idempotency_key(meta_data: dict | None) -> str | None:
    """``ai-toolkit:<service>:<task_uid>`` when the metadata names both."""
    if not meta_data:
        return None
    service = meta_data.get("service")
    task_uid = meta_data.get("task_uid")
    if service and task_uid:
        return f"ai-toolkit:{service}:{task_uid}"
    return None


def _usage_request(context: dict) -> UsageCreateSchema:
    """Build the usage body; a bad amount or user id is a counted failure."""
    try:
        return UsageCreateSchema(
            user_id=context["user_id"],
            workspace_id=context["workspace_id"],
            asset="coin",
            amount=Decimal(str(context["amount"])),
            variant=resource_variant,
            meta_data=context["meta_data"],
            idempotency_key=context["idempotency_key"],
        )
    except Exception as exc:
        # Such a usage can never be recorded.
        _record_meter_failure(exc, reason="invalid", **context)
        raise


async def meter_cost(
    user_id: str,
    amount: float,
    meta_data: dict | None = None,
    *,
    workspace_id: str | None = None,
    idempotency_key: str | None = None,
) -> UsageSchema | None:
    """
    Record usage cost for a user.

    Args:
        user_id: The user's unique identifier.
        amount: The cost amount to meter.
        meta_data: Optional metadata to attach to the usage record.
        workspace_id: When set, the cost is drawn from the workspace's
            shared quota pool instead of the user's personal balance,
            while user_id still records who incurred it.
        idempotency_key: Stable operation key used by Finance to make retries safe.

    Returns:
        The created usage record schema.
    """
    if not Settings.finance_api_key:
        _warn_billing_disabled()
        return None
    if amount == 0:
        return None  # free model or grace tier: nothing to bill
    idempotency_key = idempotency_key or _task_idempotency_key(meta_data)
    failure_context = {
        "user_id": user_id,
        "workspace_id": workspace_id,
        "amount": amount,
        "meta_data": meta_data,
        "idempotency_key": idempotency_key,
    }
    usage_schema = _usage_request(failure_context)
    async with get_ufaas_client() as ufaas_client:
        attempts = 3 if idempotency_key else 1
        for attempt in range(attempts):
            try:
                usage_response = await ufaas_client.post(
                    "/usages", json=usage_schema.model_dump(mode="json")
                )
                usage_response.raise_for_status()
                usage = UsageSchema.model_validate(usage_response.json())
                logging.getLogger(__name__).info(
                    "task.1_4.manual_verify metered service=%s amount=%s "
                    "user_id=%s workspace_id=%s usage_id=%s idempotency_key=%s",
                    (meta_data or {}).get("service"),
                    usage.amount,
                    user_id,
                    workspace_id,
                    usage.uid,
                    idempotency_key,
                )
                _trace_event(
                    "billing.meter",
                    status="ok",
                    cost=float(usage.amount),
                    refs=[
                        f"usage:{usage.uid}",
                        *(
                            [f"task:{meta_data['task_uid']}"]
                            if (meta_data or {}).get("task_uid")
                            else []
                        ),
                    ],
                    detail=f"service={(meta_data or {}).get('service') or '-'}",
                )
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                retryable_status = not isinstance(exc, httpx.HTTPStatusError) or (
                    exc.response.status_code >= 500
                )
                if attempt + 1 >= attempts or not retryable_status:
                    _record_meter_failure(exc, **failure_context)
                    raise
                await asyncio.sleep(0.1 * (attempt + 1))
            except asyncio.CancelledError as exc:
                # Shutdown or a closed websocket mid-charge: saas may or may not
                # have recorded it; the idempotency key makes a replay safe.
                _record_meter_failure(exc, reason="cancelled", **failure_context)
                raise
            except Exception as exc:
                _record_meter_failure(exc, **failure_context)
                raise
            else:
                # Kept under its task, so a failed task gets it back.
                from utils.billing import refunds

                await refunds.remember_charge(usage, meta_data)
                return usage
    return None


def _meter_failure_reason(exc: BaseException) -> tuple[str, int | None]:
    if isinstance(exc, httpx.TransportError):
        return "transport", None
    if not isinstance(exc, httpx.HTTPStatusError):
        return "other", None
    status = exc.response.status_code
    try:
        body = exc.response.json()
    except ValueError:
        body = None
    error_code = body.get("error_code") if isinstance(body, dict) else None
    if error_code in METER_FAILURE_REASONS:
        return error_code, status
    return ("http_5xx" if status >= 500 else "http_4xx"), status


_warned_once: set[str] = set()


def _warn_billing_disabled() -> None:
    """Without a finance key nothing is billed; say so once per process."""

    if "billing_disabled" not in _warned_once:
        _warned_once.add("billing_disabled")
        logging.getLogger(__name__).warning(
            "finance API key is not set: usages are not recorded",
            extra={"event": "billing.disabled"},
        )


def _record_meter_failure(
    exc: BaseException,
    *,
    user_id: str,
    workspace_id: str | None,
    amount: object,
    meta_data: dict | None,
    idempotency_key: str | None,
    reason: str | None = None,
) -> None:
    """
    Count and log a usage saas did not record.

    This is the one place all usages pass through. Call sites may swallow
    the error (the work is already done); this keeps every such case visible
    to monitoring and support. It never raises, so it cannot hide ``exc``.
    """
    status: int | None = None
    if reason is None:
        reason, status = _meter_failure_reason(exc)
    METER_FAILURES.inc(reason=reason)
    meta = meta_data if isinstance(meta_data, dict) else {}
    fields = {
        "event": "billing.meter_failed",
        "reason": reason,
        "status_code": status,
        "service": meta.get("service"),
        "task_uid": meta.get("task_uid"),
        "user_id": user_id,
        "workspace_id": workspace_id,
        "amount": str(amount),
        "idempotency_key": idempotency_key,
    }
    logging.getLogger(__name__).warning(
        "usage not recorded: reason=%s status=%s service=%s task_uid=%s "
        "user_id=%s amount=%s idempotency_key=%s",
        reason,
        status,
        fields["service"],
        fields["task_uid"],
        user_id,
        fields["amount"],
        idempotency_key,
        extra=fields,
    )
    _trace_event(
        "billing.meter",
        status="fail",
        cost=_as_float(amount),
        refs=[f"task:{meta['task_uid']}"] if meta.get("task_uid") else [],
        detail=f"reason={reason} service={meta.get('service') or '-'}",
    )


async def get_quota(user_id: str, *, workspace_id: str | None = None) -> Decimal:
    """
    Retrieve the remaining quota for a user or a workspace.

    Args:
        user_id: The user's unique identifier.
        workspace_id: When set, the pooled quota of the workspace is
            returned instead of the user's personal quota.

    Returns:
        The remaining quota, or infinity if finance is disabled.
    """
    if not Settings.finance_api_key:
        return Decimal("inf")
    quotas = await get_quota_snapshot(user_id, workspace_id=workspace_id)
    return quotas.spendable()


@asynccontextmanager
async def ufaas_session(
    client: httpx.AsyncClient | None = None,
) -> AsyncGenerator[httpx.AsyncClient]:
    """Yield ``client`` when given (one client for many calls), else a new one."""
    if client is not None:
        yield client
        return
    async with get_ufaas_client() as ufaas_client:
        yield ufaas_client


async def get_quota_snapshot(
    user_id: str,
    *,
    workspace_id: str | None = None,
    client: httpx.AsyncClient | None = None,
) -> QuotaSchema:
    """
    Return the full quota snapshot (balance, overdue) from the finance API.

    Callers check ``Settings.finance_api_key`` first; this always calls finance.
    """
    params: dict[str, str] = {"user_id": user_id, "asset": "coin"}
    if resource_variant:
        params["variant"] = resource_variant
    if workspace_id:
        params["workspace_id"] = workspace_id
    async with ufaas_session(client) as ufaas_client:
        quotas_response = await ufaas_client.get("/enrollments/quotas", params=params)
        quotas_response.raise_for_status()
        return QuotaSchema.model_validate(quotas_response.json())


SAAS_PAGE_SIZE = 100
SAAS_MAX_PAGES = 100


class SaasListIncompleteError(RuntimeError):
    """A saas list is longer than the bound; a sum over it would be partial."""


async def list_all_rows(
    path: str, params: dict[str, str], *, client: httpx.AsyncClient | None = None
) -> list[dict[str, Any]]:
    """
    Every row of a saas list endpoint for one query, following ``offset``.

    Raises SaasListIncompleteError past SAAS_MAX_PAGES pages, so a caller never
    sums a partial list and reports it as complete.
    """
    rows: list[dict[str, Any]] = []
    async with ufaas_session(client) as ufaas_client:
        for _ in range(SAAS_MAX_PAGES):
            response = await ufaas_client.get(
                path,
                params={**params, "offset": len(rows), "limit": SAAS_PAGE_SIZE},
            )
            response.raise_for_status()
            body = response.json()
            page = body.get("items") or []
            rows.extend(page)
            if not page or len(rows) >= int(body.get("total") or 0):
                return rows
    raise SaasListIncompleteError(path)


async def cancel_usage(usage_id: str | None) -> None:
    """
    Cancel a previously recorded usage.

    Args:
        usage_id: The ID of the usage record to cancel.
    """
    if usage_id is None:
        return

    if not Settings.finance_api_key:
        return

    async with get_ufaas_client() as ufaas_client:
        await ufaas_client.post(f"/usages/{usage_id}/cancel")
    _trace_event("billing.refund", status="ok", refs=[f"usage:{usage_id}"])


def _trace_event(step: str, **fields: object) -> None:
    """Add a billing step to the active request's event log (never raises)."""
    try:
        from apps.trace.services import emit

        emit(step, **fields)
    except Exception:
        logging.getLogger(__name__).debug("billing trace event failed", exc_info=True)


async def check_quota(
    user_id: str,
    coin: float,
    *,
    raise_exception: bool = True,
    workspace_id: str | None = None,
) -> Decimal:
    """
    Check if a user (or their workspace) has sufficient quota.

    Args:
        user_id: The user's unique identifier.
        coin: The required coin amount.
        raise_exception: Whether to raise an exception on insufficient funds.
        workspace_id: When set, checks the workspace's pooled quota instead
            of the user's personal quota.

    Returns:
        The current quota.

    Raises:
        InsufficientFundsError: If quota is insufficient and raise_exception is True.
    """
    quota = await get_quota(user_id, workspace_id=workspace_id)
    enough = quota is not None and quota >= coin
    _trace_event(
        "quota.check",
        status="ok" if enough else "fail",
        refs=[f"user:{user_id}"],
        detail=f"need={coin:g} have={quota}"
        + (f" workspace={workspace_id}" if workspace_id else ""),
    )
    if raise_exception and (quota is None or quota < coin):
        error = _insufficient_funds_error(
            f"You have only {quota} coins, while you need {coin} coins."
        )
        raise error
    return quota


async def check_quota_or_error(
    user_id: str, coin: float, *, workspace_id: str | None = None
) -> Decimal:
    """
    Pre-flight quota check for direct request/response handlers.

    Raises a clean ``BaseHTTPException`` (402) instead of letting
    ``InsufficientFundsError`` propagate -- that exception isn't a
    ``BaseHTTPException``, so it isn't recognized by any registered
    handler and falls through to the generic 500 handler, which callers
    (e.g. mirza-bot's CompletionClient) can't tell apart from a real
    server fault.
    """
    try:
        return await check_quota(
            user_id, coin, raise_exception=True, workspace_id=workspace_id
        )
    except exceptions.InsufficientFundsError as exc:
        raise BaseHTTPException(
            status_code=402,
            error_code="insufficient_quota",
            detail=exc.detail,
            message={"en": exc.detail},
        ) from exc

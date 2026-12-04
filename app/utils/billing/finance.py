"""Financial utilities for quota management and configurable usage metering."""

import asyncio
import logging
import random
import re
import time
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from decimal import Decimal
from typing import Any
from uuid import uuid4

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
    # Highlight video: work done on our own servers, priced like the economy
    # transcription tier (local CPU, one tenth of the paid-service price per
    # minute of media), with a floor of one coin per video.
    "highlight_clip": {
        "markup": 1.0,  # owner: exactly 0.1 per minute, no extra 20%
        "per_minute": 0.1,
        "minimum": 1.0,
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


def estimate_highlight_clip_cost(source_minutes: float) -> float:
    """Price of one highlight video: per minute of the source, at least the floor."""
    pricing = pricing_config()["highlight_clip"]
    base = max(
        _as_float(pricing.get("per_minute"), 0.1) * max(source_minutes, 0.0),
        _as_float(pricing.get("minimum"), 1.0),
    )
    return round(base * _as_float(pricing.get("markup"), 1.0), 2)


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


_OPERATION_FIELDS = {"operation_key", "operation_asset", "units", "units_amount"}


def _task_idempotency_key(meta_data: dict | None) -> str | None:
    """``ai-toolkit:<service>:<task_uid>`` when the metadata names both."""
    if not meta_data:
        return None
    service = meta_data.get("service")
    task_uid = meta_data.get("task_uid")
    if service and task_uid:
        return f"ai-toolkit:{service}:{task_uid}"
    return None


# The asset saas sessions of a keyboard dictation meter (its subscription).
DICTATION_ASSET = "dictation_seconds"


def _audio_seconds(meta: dict) -> float:
    """Return the audio duration a charge names in its metadata, else 0."""
    seconds = _as_float(meta.get("audio_duration_seconds"))
    if seconds <= 0:
        seconds = _as_float(meta.get("audio_duration_ms")) / 1000.0
    return max(0.0, seconds)


# A coverage question that fails is asked again after these waits, then the
# charge fails (see ``_saas_operation``).
COVERAGE_TRIES = 3
COVERAGE_BACKOFF_SECONDS = 0.5


def _no_such_route(response: httpx.Response) -> bool:
    """
    Tell FastAPI's own 404 for a route the app does not have.

    That is exactly the JSON body ``{"detail": "Not Found"}``. The proxy in
    front of saas also answers 404 (plain text) while saas is restarting, and
    saas may already have charged this dictation's live link then: such a 404
    is a failure, never "saas keeps no operations".
    """
    if response.status_code != 404:
        return False
    try:
        return response.json() == {"detail": "Not Found"}
    except ValueError:
        return False


async def _operation_kept(user_id: str, attempt_id: str) -> bool:
    """
    Ask saas whether it keeps the attempt as an operation.

    Only saas's own "no such route" is the answer "this saas has no
    sessions" (it is older than the sessions): see ``_no_such_route``. Any
    other failure, also any other 404, is tried again, then raised.
    """
    for attempt in range(COVERAGE_TRIES):
        try:
            async with get_ufaas_client() as ufaas_client:
                response = await ufaas_client.get(
                    f"/operations/{attempt_id}/coverage",
                    params={"asset": DICTATION_ASSET, "user_id": user_id},
                )
            if _no_such_route(response):
                return False
            response.raise_for_status()
            return bool(response.json().get("exists"))
        except (httpx.TransportError, httpx.HTTPStatusError):
            if attempt + 1 >= COVERAGE_TRIES:
                raise
            await asyncio.sleep(COVERAGE_BACKOFF_SECONDS * (attempt + 1))
    return False  # pragma: no cover - the loop returns or raises


async def _saas_operation(
    user_id: str, workspace_id: str | None, meta_data: dict | None, key: str | None
) -> dict | None:
    """
    Return the fields that make a charge a part of its saas operation.

    One attempt has exactly one ledger:

    - an attempt this service's coin ledger already holds (``attempts``)
      stays there for all its later parts;
    - an attempt saas keeps as an *operation* (a keyboard dictation whose
      live link was a saas session, ``apps.transcribe.dictation_sub``) goes
      to saas for every later part: the charge is sent at its full price with
      the operation's fields, saas charges only the audio no part has paid
      yet, and this service's ledger is not used.

    saas is asked for a file charge of an attempt, and for the coin link of a
    declared dictation (``purpose``). When saas cannot answer, the charge
    fails as a meter failure (counted, logged, raised): charging it in this
    service's ledger instead could make a second ledger for the attempt.

    None, and everything stays as before, for: a charge without an attempt
    id, an idempotency key or an audio duration; a live link that declared no
    purpose (older apps); a meeting attempt (``segments``); an attempt in
    this service's ledger; an attempt saas does not keep. The chunked path of
    long files names no audio duration, so it is never an operation part.
    """
    meta = meta_data or {}
    if not key or "attempt_id" not in meta:
        return None
    if meta.get("realtime") and meta.get("purpose") != "dictation":
        return None
    attempt_id, _ = _attempt_of(meta_data)
    units = _audio_seconds(meta)
    if not attempt_id or meta.get("attempt_mode") == "segments" or units <= 0:
        return None
    from utils.billing import attempts

    if await attempts.find(user_id, attempt_id) is not None:
        return None
    try:
        kept = await _operation_kept(user_id, attempt_id)
    except Exception as exc:
        _record_meter_failure(
            exc,
            user_id=user_id,
            workspace_id=workspace_id,
            amount="?",
            meta_data=meta_data,
            idempotency_key=key,
        )
        raise
    if not kept:
        return None
    operation: dict[str, object] = {
        "operation_key": attempt_id,
        "operation_asset": DICTATION_ASSET,
        "units": Decimal(str(round(units, 3))),
    }
    if meta.get("transcription_cost") is not None:
        # Only the audio's price is lowered, not a translation in the charge.
        operation["units_amount"] = Decimal(str(meta["transcription_cost"]))
    return operation


# Metadata only this service reads; never sent to saas, so a usage that is
# no part of an operation has the same body as before.
_PRIVATE_META = ("transcription_cost", "purpose")


def _public_meta(meta_data: dict | None) -> dict | None:
    if not meta_data or not any(name in meta_data for name in _PRIVATE_META):
        return meta_data
    return {k: v for k, v in meta_data.items() if k not in _PRIVATE_META}


def _usage_of(body: dict, operation: dict | None, context: dict) -> UsageSchema:
    """Read saas's answer; a part its operation covers in full is a zero usage."""
    if operation is not None and body.get("uid") is None:
        logging.getLogger(__name__).info(
            "billing.operation_covered operation=%s task_uid=%s",
            operation["operation_key"],
            (context["meta_data"] or {}).get("task_uid"),
        )
        return _covered_usage(context["user_id"], context["workspace_id"])
    return UsageSchema.model_validate(body)


def _usage_request(context: dict, operation: dict | None = None) -> UsageCreateSchema:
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
            **(operation or {}),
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
    # One attempt is charged once (owner, 2026-11-12): by saas when it keeps
    # the dictation as an operation, else by this service's attempt ledger.
    operation = await _saas_operation(user_id, workspace_id, meta_data, idempotency_key)
    meta_data = _public_meta(meta_data)
    attempt_id, idempotency_key, amount, meta_data = await _attempt_part(
        user_id, workspace_id, amount, meta_data, idempotency_key, operation
    )
    if amount <= 0 and attempt_id:
        # An earlier part of the attempt already paid for this one: nothing is
        # charged, and the caller records 0 (not the full price) on its task.
        return _covered_usage(user_id, workspace_id)
    failure_context = {
        "user_id": user_id,
        "workspace_id": workspace_id,
        "amount": amount,
        "meta_data": meta_data,
        "idempotency_key": idempotency_key,
    }
    usage_schema = _usage_request(failure_context, operation)
    async with get_ufaas_client() as ufaas_client:
        attempts = 3 if idempotency_key else 1
        for attempt in range(attempts):
            try:
                usage_response = await ufaas_client.post(
                    "/usages",
                    json=usage_schema.model_dump(
                        mode="json",
                        # Sent only for a part of an operation: every other
                        # usage has the same body as before.
                        exclude=None if operation else _OPERATION_FIELDS,
                    ),
                )
                usage_response.raise_for_status()
                usage = _usage_of(usage_response.json(), operation, failure_context)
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
                    await _release_refused(exc, attempt_id, user_id, idempotency_key)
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
                await _remember_charge(
                    usage, meta_data, user_id, attempt_id, idempotency_key
                )
                return usage
    return None


async def _attempt_part(
    user_id: str,
    workspace_id: str | None,
    amount: float,
    meta_data: dict | None,
    key: str | None,
    operation: dict | None = None,
) -> tuple[str | None, str | None, float, dict | None]:
    """
    Return ``(attempt_id, key, amount to charge now, metadata)``.

    Without an attempt id nothing changes. With one, only what this part
    costs above the attempt's earlier charges is charged; 0 means an earlier
    part already paid for it. A part of a saas ``operation`` is not counted
    here: saas is the ledger of that dictation and gets its full price.
    """
    if operation is not None:
        return None, key, amount, meta_data
    attempt_id, meta_data = _attempt_of(meta_data)
    if not attempt_id:
        return None, key, amount, meta_data
    if amount < 0:
        return None, key, amount, meta_data  # not a charge: left as before
    from utils.billing import attempts

    key = key or f"ai-toolkit:attempt-part:{uuid4()}"
    meta = dict(meta_data or {})
    try:
        charge = await attempts.reserve(
            user_id=user_id,
            attempt_id=attempt_id,
            key=key,
            amount=amount,
            meta_data=meta,
        )
    except Exception as exc:
        _record_meter_failure(
            exc,
            reason="other",
            user_id=user_id,
            workspace_id=workspace_id,
            amount=amount,
            meta_data=meta,
            idempotency_key=key,
        )
        raise
    if charge is None:
        # The attempt is closed: this request is charged on its own.
        meta["attempt_closed"] = True
        return None, key, amount, meta
    if charge <= 0:
        _log_attempt_covered(attempt_id, amount, meta)
    meta["attempt_requested"] = amount
    return attempt_id, key, charge, meta


def _covered_usage(user_id: str, workspace_id: str | None) -> UsageSchema:
    """
    Return a zero usage for a part an earlier part already paid for.

    It is not sent to saas and has no id; the attempt record shows which
    usage paid (``attempt_charges``).
    """
    return UsageSchema.model_construct(
        uid=None,
        user_id=user_id,
        workspace_id=workspace_id,
        asset="coin",
        amount=Decimal(0),
        consumptions=[],
    )


async def _remember_charge(
    usage: UsageSchema,
    meta_data: dict | None,
    user_id: str,
    attempt_id: str | None,
    key: str | None,
) -> None:
    """Keep the charge under its task (refunds) and its attempt."""
    from utils.billing import refunds

    if not (attempt_id and key):
        await refunds.remember_charge(usage, meta_data)
        return
    from utils.billing import attempts

    await attempts.remember_usage(user_id, attempt_id, key, str(usage.uid))
    await refunds.remember_charge(usage, meta_data, user_id=user_id, charge_key=key)


def _attempt_of(meta_data: dict | None) -> tuple[str | None, dict | None]:
    """Return the valid attempt id of a charge; an invalid one is dropped."""
    if not meta_data or "attempt_id" not in meta_data:
        return None, meta_data
    from utils.billing import attempts

    attempt_id = attempts.clean_attempt_id(meta_data.get("attempt_id"))
    if attempt_id is None:
        meta_data = {k: v for k, v in meta_data.items() if k != "attempt_id"}
    return attempt_id, meta_data


async def _release_refused(
    exc: Exception, attempt_id: str | None, user_id: str, key: str | None
) -> None:
    """
    Give the attempt's part back when saas refused the usage (4xx).

    A 5xx or a lost connection may still have been recorded, so that part
    stays reserved: an attempt may be charged too little, never twice.
    """
    refused = isinstance(exc, httpx.HTTPStatusError) and exc.response.status_code < 500
    if refused and attempt_id and key:
        from utils.billing import attempts

        await attempts.release(user_id, attempt_id, key)


def _log_attempt_covered(attempt_id: str, requested: float, meta_data: dict) -> None:
    """Log a part of an attempt that an earlier part already paid for."""
    logging.getLogger(__name__).info(
        "billing.attempt_covered attempt=%s service=%s task_uid=%s requested=%s",
        attempt_id,
        meta_data.get("service"),
        meta_data.get("task_uid"),
        requested,
    )
    _trace_event(
        "billing.meter",
        status="ok",
        cost=0.0,
        refs=[f"task:{meta_data['task_uid']}"] if meta_data.get("task_uid") else [],
        detail=f"covered_by_attempt={attempt_id} requested={requested:g}",
    )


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


# One cancel call: tries, and the longest wait between two tries (seconds).
CANCEL_ATTEMPTS = 3
CANCEL_MAX_PAUSE = 10.0
CANCEL_BASE_PAUSE = 0.5
# Shared load control: after this many cancel requests in a row that saas
# did not answer (5xx, timeout, lost connection), no cancel is sent for the
# cool-down; the callers leave their rows pending.
BREAKER_THRESHOLD = 5
BREAKER_COOLDOWN = 60.0
# At most this many cancel requests are on the wire at once, so a burst of
# refunds cannot all be sent before the first answers can open the breaker.
# The breaker and this limit are per process (one worker in production).
CANCEL_IN_FLIGHT = 5
# A 503 with this code is saas's per-user lock, not an outage: it does not
# count towards the breaker (the row is retried later like any other).
_NOT_AN_OUTAGE = frozenset({"usage_busy"})
_gate_state: dict[str, Any] = {}
# Set when saas has answered with the refund contract at least once in this
# process: from then on saas is known to be new.
_contract_seen = {"seen": False}


def contract_seen() -> bool:
    """Return True once a saas answer with ``refund_contract == 1`` was read."""
    return _contract_seen["seen"]


_CODE_RE = re.compile(r"[A-Za-z0-9_.-]{1,64}")

REFUND_MISCONFIGURED = REGISTRY.register(
    Counter(
        "mirza_toolkit_billing_refund_misconfigured_total",
        "Refunds that could not be sent because ai-toolkit is not configured.",
        {"reason": ("finance_key_missing",)},
    )
)
_clock = time.monotonic
_breaker: dict[str, float] = {"fails": 0.0, "open_until": 0.0}


def reset_cancel_breaker() -> None:
    """Close the circuit breaker (tests, and a restart)."""
    _breaker.update(fails=0.0, open_until=0.0)
    _gate_state.clear()
    _contract_seen["seen"] = False


def _gate() -> asyncio.Semaphore:
    """Return the in-flight limit of the running event loop."""
    loop = asyncio.get_running_loop()
    if _gate_state.get("loop") is not loop:
        _gate_state.update(loop=loop, sem=asyncio.Semaphore(CANCEL_IN_FLIGHT))
    return _gate_state["sem"]


def cancel_breaker_wait() -> float:
    """Seconds left before cancels are sent again; 0 when the breaker is closed."""
    return max(0.0, _breaker["open_until"] - _clock())


def jitter(seconds: float) -> float:
    """Spread a wait over +0..25% so many callers do not retry together."""
    return seconds * random.uniform(1.0, 1.25)  # ruff: ignore[suspicious-non-cryptographic-random-usage]


def safe_code(value: object) -> str | None:
    """Return a saas error code if it is plain text; ``unknown`` if it is not."""
    if value is None:
        return None
    if isinstance(value, str) and _CODE_RE.fullmatch(value):
        return value
    return "unknown"


def _breaker_result(sent_ok: bool) -> None:
    """Count one cancel request that reached saas (True) or did not (False)."""
    if sent_ok:
        _breaker.update(fails=0.0)
        return
    _breaker["fails"] += 1
    if _breaker["fails"] >= BREAKER_THRESHOLD:
        _breaker.update(fails=0.0, open_until=_clock() + BREAKER_COOLDOWN)


class RefundNotDoneError(Exception):
    """
    saas did not accept a cancel, so the coins are NOT back yet.

    ``retryable`` is True for a busy or broken saas (503, other 5xx, timeout,
    lost connection): the same cancel can be sent again, saas answers a repeat
    with the existing reversal. It is False for an answer that will not change
    (409 ``refund_conflict``, 401/403, other 4xx): a person must look.
    """

    def __init__(
        self,
        usage_id: str,
        *,
        retryable: bool,
        status_code: int | None,
        error_code: str | None,
        retry_after: float | None = None,
        amounts: dict[str, str] | None = None,
    ) -> None:
        """Keep what the caller needs to decide: retry, or ask a person."""
        self.amounts = amounts
        self.usage_id = usage_id
        self.retryable = retryable
        self.status_code = status_code
        self.error_code = error_code
        self.retry_after = retry_after
        super().__init__(
            f"cancel of usage {usage_id} not done: status={status_code} "
            f"error_code={error_code} retryable={retryable}"
        )


async def _pause(seconds: float) -> None:
    await asyncio.sleep(seconds)


def _retry_after(response: httpx.Response) -> float | None:
    """Seconds from a numeric ``Retry-After`` header; None when absent or odd."""
    try:
        seconds = float(response.headers.get("Retry-After", ""))
    except ValueError:
        return None
    return seconds if 0 <= seconds < float("inf") else None


def _error_code(response: httpx.Response) -> str | None:
    try:
        body = response.json()
    except ValueError:
        return None
    if not isinstance(body, dict):
        return None
    code = body.get("error_code")
    if code is None and isinstance(body.get("detail"), dict):
        code = body["detail"].get("error_code")
    return safe_code(code)


# The answer of a cancel that saas PR #11 and later send (strict contract).
REFUND_CONTRACT = 1
_REVIEW_OUTCOMES = frozenset({"partial", "manual_credit", "unusable_fallback"})
_OUTCOMES = frozenset({"restored", "replay", *_REVIEW_OUTCOMES})


def _unverified(usage_id: str, status: int, code: str) -> RefundNotDoneError:
    """Build the error for an answer we cannot trust: wait, never "done"."""
    return RefundNotDoneError(
        usage_id, retryable=True, status_code=status, error_code=code
    )


def _coins(value: object) -> Decimal | None:
    """Return a coin amount from a string or number; None when it is not one."""
    if isinstance(value, bool) or not isinstance(value, str | int | float):
        return None
    try:
        number = Decimal(str(value))
    except (ArithmeticError, ValueError):
        return None
    return number if number.is_finite() and number >= 0 else None


def _read_contract(
    usage_id: str, response: httpx.Response
) -> RefundNotDoneError | None:
    """
    Check a 2xx cancel answer. Return None only when the coins are really back.

    The answer splits the refund amount in three parts that must add up to it:
    ``returned_coins`` (spendable value restored), ``manual_credit_coins`` (owed,
    a person must give them) and ``unusable_coins`` (written only to a pack that
    cannot be spent). ``usable`` is true exactly when ``unusable_coins`` is 0.

    A refund is done only if ``refund_contract == 1``, the outcome is
    ``restored`` (or ``replay`` whose ``replay_of`` is ``restored``), ``usable``
    is true, and ``manual_credit_coins`` and ``unusable_coins`` are 0. Then:

    - ``partial`` / ``manual_credit`` / ``unusable_fallback`` (or a replay of
      those, or a restored answer with something left over) -> a person must
      look (``retryable=False``), with the three amounts;
    - no contract (an old saas answers 200 even when nothing came back), an
      unknown contract version, or a malformed answer (also: the three parts do
      not add up to the refund amount) -> not trusted: the row stays pending and
      is asked again later (``retryable=True``).
    """
    status = response.status_code
    try:
        body = response.json()
    except ValueError:
        return _unverified(usage_id, status, "refund_contract_missing")
    version = body.get("refund_contract") if isinstance(body, dict) else None
    if isinstance(version, bool) or version != REFUND_CONTRACT:
        return _unverified(usage_id, status, "refund_contract_missing")
    _contract_seen["seen"] = True
    outcome = body.get("outcome")
    returned = _coins(body.get("returned_coins"))
    manual = _coins(body.get("manual_credit_coins"))
    unusable = _coins(body.get("unusable_coins"))
    total = _coins(body.get("amount"))
    usable = body.get("usable")
    # A replay stands for the outcome of the first success (``replay_of``).
    effective = body.get("replay_of") if outcome == "replay" else outcome
    if (
        outcome not in _OUTCOMES
        or effective not in _OUTCOMES - {"replay"}
        or None in (returned, manual, unusable, total)
        or not isinstance(usable, bool)
        or usable != (unusable == 0)
        or returned + manual + unusable != total
    ):
        return _unverified(usage_id, status, "refund_response_invalid")
    if effective == "restored" and manual == 0 and unusable == 0:
        return None
    if effective in _REVIEW_OUTCOMES:
        code = effective
    elif returned > 0:
        code = "partial"
    else:
        code = "manual_credit" if manual > 0 else "unusable_fallback"
    return RefundNotDoneError(
        usage_id,
        retryable=False,
        status_code=status,
        error_code=code,
        amounts={
            "total": _amount_text(total),
            "returned": _amount_text(returned),
            "manual": _amount_text(manual),
            "unusable": _amount_text(unusable),
        },
    )


def _amount_text(value: Decimal) -> str:
    return format(value.normalize(), "f") if value else "0"


def _refund_failure(usage_id: str, response: httpx.Response) -> RefundNotDoneError:
    status = response.status_code
    return RefundNotDoneError(
        usage_id,
        retryable=status >= 500,
        status_code=status,
        error_code=_error_code(response),
        retry_after=_retry_after(response),
    )


async def cancel_usage(usage_id: str | None) -> str | None:
    """
    Cancel a previously recorded usage; return only when saas accepted it.

    Returns the coins that came back (text), or None when no cancel was needed.

    A 2xx (also the repeat of an earlier cancel, which returns the existing
    reversal) is success. Anything else raises ``RefundNotDoneError``: a busy saas
    (503, other 5xx) or a lost connection is tried again a few times here,
    waiting ``Retry-After`` (or a short growing pause); the caller decides
    what to do with what is still not done.

    Args:
        usage_id: The ID of the usage record to cancel.
    """
    if not usage_id:
        return None

    if not Settings.finance_api_key:
        # Nothing was sent, so nothing was refunded: never report success.
        REFUND_MISCONFIGURED.inc(reason="finance_key_missing")
        logging.getLogger(__name__).error(
            "billing.refund_misconfigured reason=finance_key_missing usage=%s "
            "(the finance API key is not set; the refund stays pending)",
            usage_id,
        )
        raise RefundNotDoneError(
            usage_id, retryable=True, status_code=None, error_code="finance_key_missing"
        )

    async with get_ufaas_client() as ufaas_client:
        for attempt in range(CANCEL_ATTEMPTS):
            async with _gate():
                # Checked after the wait for a free slot: the answers of the
                # requests ahead may have opened the breaker meanwhile.
                if (wait := cancel_breaker_wait()) > 0:
                    raise RefundNotDoneError(
                        usage_id,
                        retryable=True,
                        status_code=None,
                        error_code="breaker_open",
                        retry_after=wait,
                    )
                try:
                    response = await ufaas_client.post(f"/usages/{usage_id}/cancel")
                except httpx.TransportError:
                    _breaker_result(False)
                    failure = RefundNotDoneError(
                        usage_id,
                        retryable=True,
                        status_code=None,
                        error_code="transport",
                    )
                else:
                    _breaker_result(
                        response.status_code < 500
                        or _error_code(response) in _NOT_AN_OUTAGE
                    )
                    if response.is_success:
                        if (problem := _read_contract(usage_id, response)) is None:
                            _trace_event(
                                "billing.refund",
                                status="ok",
                                refs=[f"usage:{usage_id}"],
                            )
                            return _amount_text(
                                _coins(response.json().get("returned_coins"))
                                or Decimal(0)
                            )
                        _trace_event(
                            "billing.refund",
                            status="fail",
                            refs=[f"usage:{usage_id}"],
                            detail=f"code={problem.error_code}",
                        )
                        raise problem
                    failure = _refund_failure(usage_id, response)
            if not failure.retryable or attempt + 1 >= CANCEL_ATTEMPTS:
                _trace_event(
                    "billing.refund",
                    status="fail",
                    refs=[f"usage:{usage_id}"],
                    detail=f"status={failure.status_code} code={failure.error_code}",
                )
                raise failure
            wait = (
                failure.retry_after
                if failure.retry_after is not None
                else CANCEL_BASE_PAUSE * 2**attempt
            )
            await _pause(min(jitter(wait), CANCEL_MAX_PAUSE))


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

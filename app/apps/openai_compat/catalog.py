"""Credential-backed model catalogs for OpenAI-compatible media APIs."""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Final
from urllib.parse import quote

import httpx

from apps.transcribe import model_names
from server.config import Settings
from utils.billing import finance

from . import gemini_live

Model = dict[str, object]
_TTL_SECONDS: Final = 900.0
_DETAIL_FIELDS: Final = (
    "description",
    "pricing",
    "supported_parameters",
    "supported_voices",
    "default_parameters",
    "supports_streaming",
    "context_length",
    "per_request_limits",
    "maximum_text_length_per_request",
    "max_characters_request_free_user",
    "max_characters_request_subscribed_user",
    "concurrency_group",
    "architecture",
)
_REQUEST_FIELDS: Final = {
    "transcription": ["file", "model", "language", "response_format"],
    "speech": ["input", "model", "voice", "response_format", "language"],
    "image": ["prompt", "model", "n", "size", "quality"],
}
_IMAGE_ENDPOINT_FIELDS: Final = (
    "provider_name",
    "provider_slug",
    "provider_tag",
    "supported_parameters",
    "allowed_passthrough_parameters",
    "supports_streaming",
    "pricing",
)
_IMAGE_DISCOVERY_CONCURRENCY: Final = 8
# A provider whose credentials were rejected is asked again after this long.
_AUTH_RETRY_SECONDS: Final = 60.0
_RAW_CACHE: dict[str, tuple[float, list[dict[str, object]]]] = {}
# Provider -> (HTTP status, monotonic expiry) of its last rejected credentials.
_AUTH_FAILURES: dict[str, tuple[int, float]] = {}
_LOGGER = logging.getLogger(__name__)


def provider_auth_failure(provider: str) -> int | None:
    """Return the HTTP status that rejected ``provider``'s credentials, if recent."""
    failure = _AUTH_FAILURES.get(provider.lower())
    if failure is None or failure[1] <= time.monotonic():
        return None
    return failure[0]


def _is_model_key(key: str) -> bool:
    """Return True for a per-model catalog key (OpenRouter image endpoints)."""
    return ":image-endpoints:" in key


def _auth_rejected(key: str, status: int, *, had_rows: bool) -> list[dict[str, object]]:
    """
    Stop advertising a provider whose catalog rejects our credentials.

    Its models cannot be served with those credentials, so cached rows are
    dropped instead of being served stale. Logged at WARNING once per provider
    per catalog TTL. A per-model key (the OpenRouter image catalog has one per
    model) only hides that model: one model refusing our key does not mean the
    provider rejects it, so it neither marks nor clears the provider.
    """
    provider = key.split(":", 1)[0]
    now = time.monotonic()
    _RAW_CACHE[key] = (now + _AUTH_RETRY_SECONDS, [])
    if _is_model_key(key):
        _LOGGER.info(
            "model_catalog.model_rejected provider=%s key=%s status=%s "
            "action=model_hidden",
            provider,
            key,
            status,
        )
        return []
    known = provider_auth_failure(provider) is not None
    if not known:
        _AUTH_FAILURES[provider] = (status, now + _TTL_SECONDS)
    _LOGGER.log(
        logging.DEBUG if known else logging.WARNING,
        "model_catalog.credentials_rejected provider=%s key=%s status=%s "
        "dropped_stale_rows=%s action=models_hidden_until_credentials_work",
        provider,
        key,
        status,
        str(had_rows).lower(),
    )
    return []


async def _get_rows(
    key: str,
    url: str,
    *,
    headers: dict[str, str],
    params: dict[str, str] | None = None,
    row_key: str = "data",
    timeout: float = 20.0,
) -> list[dict[str, object]]:
    cached = _RAW_CACHE.get(key)
    if cached is not None and cached[0] > time.monotonic():
        return cached[1]
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get(url, headers=headers, params=params)
        if response.status_code in (401, 403):
            return _auth_rejected(
                key, response.status_code, had_rows=bool(cached and cached[1])
            )
        response.raise_for_status()
        body = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        stale = _RAW_CACHE.get(key)
        if stale is not None:
            _LOGGER.warning("Model catalog refresh failed provider=%s", key)
            return stale[1]
        _LOGGER.warning(
            "Model catalog unavailable provider=%s error=%s", key, type(exc).__name__
        )
        return []
    rows: object
    if isinstance(body, dict):
        rows = body.get(row_key, [])
    elif isinstance(body, list):
        rows = body
    else:
        rows = []
    if not isinstance(rows, list):
        return []
    parsed = [row for row in rows if isinstance(row, dict)]
    _RAW_CACHE[key] = (time.monotonic() + _TTL_SECONDS, parsed)
    if (
        not _is_model_key(key)
        and _AUTH_FAILURES.pop(key.split(":", 1)[0], None) is not None
    ):
        _LOGGER.info("model_catalog.credentials_accepted key=%s", key)
    return parsed


def _model(
    provider: str,
    source_id: str,
    capability: str,
    *,
    name: str | None = None,
    editable: bool = False,
) -> Model:
    capabilities = [capability]
    if editable:
        capabilities.append("image_edit")
    modality = {
        "transcription": ("audio", "text"),
        "speech": ("text", "audio"),
        "image": ("text", "image"),
    }.get(capability, ("text", "text"))
    endpoints = {
        "transcription": ["/openai/v1/audio/transcriptions"],
        "speech": ["/openai/v1/audio/speech"],
        "image": ["/openai/v1/images/generations"],
    }.get(capability, [])
    transports = ["rest"]
    realtime_protocols: list[str] = []
    websocket_protocols: list[str] = []
    websocket_modes: list[str] = []
    request_fields = list(_REQUEST_FIELDS.get(capability, []))
    if capability in {"transcription", "speech", "image"}:
        transports.append("websocket")
        websocket_protocols.append("request.create")
        websocket_modes.append("request_response")
    openai_transcription_realtime = (
        provider == "openai"
        and capability == "transcription"
        and source_id in {"gpt-live-transcribe", "gpt-realtime-whisper"}
    )
    soniox_transcription_realtime = (
        provider == "soniox"
        and capability == "transcription"
        and source_id == "stt-rt-v5"
    )
    elevenlabs_transcription_realtime = (
        provider == "elevenlabs"
        and capability == "transcription"
        and source_id == "scribe_v2_realtime"
    )
    if (
        openai_transcription_realtime
        or soniox_transcription_realtime
        or elevenlabs_transcription_realtime
    ):
        transports = ["realtime"]
        endpoints = ["/openai/v1/realtime"]
        websocket_protocols.clear()
        websocket_modes.clear()
        realtime_protocols.append("openai.realtime.transcription")
    elif (
        provider == "openai"
        and capability == "transcription"
        and source_id == "gpt-transcribe"
    ):
        transports.append("realtime")
        endpoints.append("/openai/v1/realtime")
        realtime_protocols.append("openai.realtime.transcription")
    if editable:
        endpoints.append("/openai/v1/images/edits")
        request_fields = [*request_fields, "image", "mask"]
    return {
        "id": f"{provider}/{source_id}",
        "object": "model",
        "created": 0,
        "owned_by": provider,
        "name": name or source_id,
        "capabilities": capabilities,
        "request_fields": request_fields,
        "input_modalities": ["text", "image"] if editable else [modality[0]],
        "output_modalities": [modality[1]],
        "endpoints": endpoints,
        "transports": transports,
        "websocket_protocols": websocket_protocols,
        "websocket_modes": websocket_modes,
        "websocket_path": "/openai/v1/ws" if websocket_modes else None,
        "realtime_protocols": realtime_protocols,
    }


_ECONOMY_DESCRIPTION: Final = (
    "Economy transcription at one tenth of the standard price, Persian and "
    "English. Other languages are written on the standard tier at the standard "
    "price."
)


async def _tiny_models() -> list[Model]:
    """
    ``mirza-stt-tiny`` with the languages the speech engine has a model for.

    Asked of the engine itself, so the list is never more than it can do; an
    engine without the list (or none) hides the name.
    """
    if not Settings.free_stt_base_url:
        return []
    url = f"{Settings.free_stt_base_url.rstrip('/')}/languages"
    key = "local-stt:languages"
    rows = await _get_rows(key, url, headers={}, timeout=3.0)
    if key not in _RAW_CACHE or _RAW_CACHE[key][0] <= time.monotonic():
        # It failed: other models' callers read this list too, so a silent
        # engine is not asked again on each of their requests.
        _RAW_CACHE[key] = (time.monotonic() + 60.0, rows)
    languages = [row["id"] for row in rows if isinstance(row.get("id"), str)]
    if not languages:
        return []
    model = _model("mirza", "stt", "transcription")
    model["id"] = model["name"] = model_names.MIRZA_STT_TINY
    model["description"] = (
        f"Telegram's open TinyASR speech models on Mirza's own servers: {len(languages)} "
        "languages, one small model each, loaded on request. Send language (one of "
        "supported_languages); left out, it is detected, which can miss on a short clip. Returns word times in "
        "the task API. Cheapest tier; no move to another tier."
    )
    model["supported_languages"] = languages
    model["pricing"] = {
        "unit": "minute",
        "per_minute": finance.estimate_transcribe_cost(
            minutes=1, provider=model_names.ECONOMY_PROVIDER
        ),
        "currency": "coins",
    }
    return [model]


def _mirza_models() -> list[Model]:
    """Mirza's own transcription names; the provider behind each can change."""
    tiers = (
        (
            model_names.MIRZA_STT,
            model_names.STANDARD_PROVIDER,
            bool(Settings.soniox_api_key),
            "Standard transcription, all languages.",
            None,
        ),
        (
            model_names.MIRZA_STT_ECONOMY,
            model_names.ECONOMY_PROVIDER,
            bool(Settings.free_stt_base_url),
            _ECONOMY_DESCRIPTION,
            ["fa", "en"],
        ),
    )
    models: list[Model] = []
    for name, provider, available, description, languages in tiers:
        if not available:
            continue
        model = _model("mirza", "stt", "transcription")
        model["id"] = name
        model["name"] = name
        model["description"] = description
        model["pricing"] = {
            "unit": "minute",
            "per_minute": finance.estimate_transcribe_cost(
                minutes=1, provider=provider
            ),
            "currency": "coins",
        }
        if languages:
            model["supported_languages"] = languages
        # No realtime/websocket: the task API (/api/ai/v1/transcribes) is the
        # place for the batch lane; this name serves the sync endpoint.
        models.append(model)
    return models


def _apply_source_metadata(model: Model, source: dict[str, object]) -> Model:
    _apply_architecture_metadata(model, source)
    for field in _DETAIL_FIELDS:
        value = source.get(field)
        if value is not None:
            model[field] = value
    mapped_fields = {
        "languages": "supported_languages",
        "supportedGenerationMethods": "supported_generation_methods",
        "inputTokenLimit": "input_token_limit",
        "outputTokenLimit": "output_token_limit",
    }
    for source_field, model_field in mapped_fields.items():
        value = source.get(source_field)
        if value is not None:
            model[model_field] = value
    supported_voices = _supported_voice_ids(source)
    if supported_voices is not None:
        model["supported_voices"] = supported_voices
    supported = source.get("supported_parameters")
    if isinstance(supported, (dict, list)):
        supported_names = [name for name in supported if isinstance(name, str)]
    else:
        supported_names = []
    if supported_names:
        fields = model.get("request_fields", [])
        existing_fields = fields if isinstance(fields, list) else []
        model["request_fields"] = list(
            dict.fromkeys([
                *(field for field in existing_fields if isinstance(field, str)),
                *supported_names,
            ])
        )
    return model


def _apply_architecture_metadata(model: Model, source: dict[str, object]) -> None:
    architecture = source.get("architecture")
    if not isinstance(architecture, dict):
        return
    for field in ("input_modalities", "output_modalities"):
        value = architecture.get(field)
        if isinstance(value, list) and all(isinstance(item, str) for item in value):
            model[field] = value


def _supported_voice_ids(source: dict[str, object]) -> list[str] | None:
    voices = source.get("voices")
    if not isinstance(voices, list):
        return None
    return [
        voice["id"]
        for voice in voices
        if isinstance(voice, dict) and isinstance(voice.get("id"), str)
    ]


def _chat_model(model_id: str) -> Model:
    return {
        "id": model_id,
        "object": "model",
        "created": 0,
        "owned_by": "openrouter",
        "name": model_id,
        "capabilities": ["chat"],
        "input_modalities": ["text"],
        "output_modalities": ["text"],
        "endpoints": ["/openai/v1/chat/completions"],
        "transports": ["rest"],
        "websocket_protocols": [],
        "websocket_modes": [],
        "websocket_path": None,
        "realtime_protocols": [],
    }


def _ids(raw: str) -> list[str]:
    return [item.strip() for item in raw.split(",") if item.strip()]


def _matches(model_id: str, markers: tuple[str, ...]) -> bool:
    lowered = model_id.lower()
    return any(marker in lowered for marker in markers)


def _apply_image_streaming(model: Model, endpoints: list[dict[str, object]]) -> None:
    """
    Advertise SSE/WebSocket streaming for generation when an endpoint supports it.

    OpenRouter rejects streaming for image-to-image (edit) requests, so streaming
    applies to ``/images/generations`` only.
    """
    streaming = any(
        endpoint.get("supports_streaming") is True for endpoint in endpoints
    )
    model["supports_streaming"] = streaming
    if not streaming:
        return
    model["request_fields"] = [*model["request_fields"], "stream", "partial_images"]
    model["stream_protocols"] = ["sse"]
    model["stream_endpoints"] = ["/openai/v1/images/generations"]
    if "request_response" in model.get("websocket_modes", []):
        model["websocket_modes"] = [*model["websocket_modes"], "stream"]


async def _openrouter_models() -> list[Model]:
    if not Settings.openrouter_api_key:
        return []
    headers = {"Authorization": f"Bearer {Settings.openrouter_api_key}"}
    root = Settings.openrouter_base_url.rstrip("/")
    output: list[Model] = []
    for capability, modality in (
        ("transcription", "transcription"),
        ("speech", "speech"),
    ):
        key = f"openrouter:{capability}"
        rows = await _get_rows(
            key,
            f"{root}/models",
            headers=headers,
            params={"output_modalities": modality},
        )
        models = [
            _apply_source_metadata(
                _model(
                    "openrouter",
                    str(row["id"]),
                    capability,
                    name=str(row.get("name") or row["id"]),
                ),
                row,
            )
            for row in rows
            if isinstance(row.get("id"), str)
        ]
        output.extend(models)
    key = "openrouter:image"
    rows = await _get_rows(
        key,
        f"{root}/images/models",
        headers=headers,
        row_key="data",
    )
    semaphore = asyncio.Semaphore(_IMAGE_DISCOVERY_CONCURRENCY)

    async def get_endpoint_details(model_id: str) -> list[dict[str, object]]:
        async with semaphore:
            return await _get_rows(
                f"openrouter:image-endpoints:{model_id}",
                f"{root}/images/models/{quote(model_id, safe='/.-_:')}/endpoints",
                headers=headers,
                row_key="endpoints",
            )

    image_rows = [row for row in rows if isinstance(row.get("id"), str)]
    details = await asyncio.gather(
        *(get_endpoint_details(str(row["id"])) for row in image_rows)
    )
    models = []
    for row, endpoints in zip(image_rows, details, strict=True):
        model_id = row.get("id")
        if not isinstance(model_id, str):
            continue
        input_modalities = (
            row.get("architecture", {}).get("input_modalities", [])
            if isinstance(row.get("architecture"), dict)
            else []
        )
        supported_parameters = row.get("supported_parameters")
        editable = "image" in input_modalities or (
            isinstance(supported_parameters, dict)
            and "input_references" in supported_parameters
        )
        model = _apply_source_metadata(
            _model(
                "openrouter",
                model_id,
                "image",
                name=str(row.get("name") or model_id),
                editable=editable,
            ),
            row,
        )
        # Only endpoints with a published price are callable and billable; a model
        # with none (e.g. zero endpoints, or empty rates) is not offered.
        priced = [
            {
                field: endpoint[field]
                for field in _IMAGE_ENDPOINT_FIELDS
                if field in endpoint
            }
            for endpoint in endpoints
            if endpoint.get("pricing")
        ]
        if not priced:
            continue
        model["provider_endpoints"] = priced
        model["pricing"] = {
            "currency": "USD",
            "endpoints": [
                {
                    "provider_slug": endpoint.get("provider_slug"),
                    "rates": endpoint.get("pricing", []),
                }
                for endpoint in priced
            ],
        }
        _apply_image_streaming(model, priced)
        models.append(model)
    output.extend(models)
    return output


async def _openai_models() -> list[Model]:
    if not Settings.openai_direct_api_key:
        return []
    rows = await _get_rows(
        "openai",
        "https://api.openai.com/v1/models",
        headers={"Authorization": f"Bearer {Settings.openai_direct_api_key}"},
    )
    output: list[Model] = []
    categories = (
        ("transcription", ("transcribe", "whisper")),
        ("speech", ("tts", "text-to-speech")),
    )
    for row in rows:
        model_id = row.get("id")
        if not isinstance(model_id, str):
            continue
        if _matches(model_id, ("realtime", "live")) and model_id not in {
            "gpt-live-transcribe",
            "gpt-realtime-whisper",
        }:
            realtime = _model("openai", model_id, "speech")
            realtime["capabilities"] = ["transcription", "speech"]
            realtime["input_modalities"] = ["text", "audio"]
            realtime["output_modalities"] = ["text", "audio"]
            realtime["transports"] = ["realtime"]
            realtime["endpoints"] = ["/openai/v1/realtime"]
            realtime["websocket_protocols"] = []
            realtime["websocket_modes"] = []
            realtime["websocket_path"] = None
            realtime["realtime_protocols"] = [
                "openai.live.session"
                if model_id == "gpt-live-1"
                else "openai.realtime.session"
            ]
            _apply_source_metadata(realtime, row)
            output.append(realtime)
            continue
        for capability, markers in categories:
            realtime_transcription = model_id in {
                "gpt-live-transcribe",
                "gpt-realtime-whisper",
                "gpt-realtime-translate",
            }
            if _matches(model_id, markers) or (
                capability == "transcription" and realtime_transcription
            ):
                output.append(
                    _apply_source_metadata(_model("openai", model_id, capability), row)
                )
        if model_id.startswith(("gpt-image-", "dall-e")):
            editable = model_id == "dall-e-2" or model_id.startswith("gpt-image-")
            output.append(
                _apply_source_metadata(
                    _model("openai", model_id, "image", editable=editable),
                    row,
                )
            )
    return output


async def _groq_models() -> list[Model]:
    if not Settings.groq_api_key:
        return []
    rows = await _get_rows(
        "groq",
        "https://api.groq.com/openai/v1/models",
        headers={"Authorization": f"Bearer {Settings.groq_api_key}"},
    )
    return [
        _apply_source_metadata(_model("groq", model_id, "transcription"), row)
        for row in rows
        if isinstance((model_id := row.get("id")), str)
        and model_id in {"whisper-large-v3", "whisper-large-v3-turbo"}
    ]


async def _gemini_models() -> list[Model]:
    if not Settings.gemini_api_key:
        return []
    rows = await _get_rows(
        "gemini",
        "https://generativelanguage.googleapis.com/v1beta/models",
        headers={"x-goog-api-key": Settings.gemini_api_key},
        row_key="models",
    )
    output: list[Model] = []
    categories = (
        ("transcription", ("transcrib",)),
        ("speech", ("tts", "text-to-speech")),
        ("image", ("image", "imagen")),
    )
    for row in rows:
        name = row.get("name")
        if not isinstance(name, str):
            continue
        model_id = name.removeprefix("models/")
        for capability, markers in categories:
            if _matches(model_id, markers):
                if capability == "image" and model_id not in _ids(
                    Settings.gemini_image_models
                ):
                    continue
                output.append(
                    _apply_source_metadata(
                        _model(
                            "gemini",
                            model_id,
                            capability,
                            name=str(row.get("displayName") or model_id),
                            editable=(
                                capability == "image"
                                and "gemini" in model_id.lower()
                                and "image" in model_id.lower()
                            ),
                        ),
                        row,
                    )
                )
    output.extend(await gemini_live.discover_models(Settings.gemini_api_key))
    return output


async def _soniox_models() -> list[Model]:
    if not Settings.soniox_api_key:
        return []
    headers = {"Authorization": f"Bearer {Settings.soniox_api_key}"}
    stt_rows = await _get_rows(
        "soniox:transcription",
        "https://api.soniox.com/v1/models",
        headers=headers,
        row_key="models",
    )
    tts_rows = await _get_rows(
        "soniox:speech",
        "https://api.soniox.com/v1/tts-models",
        headers=headers,
        row_key="models",
    )
    output: list[Model] = []
    for row in stt_rows:
        model_id = row.get("id")
        if isinstance(model_id, str) and model_id in {"stt-async-v5", "stt-rt-v5"}:
            output.append(
                _apply_source_metadata(_model("soniox", model_id, "transcription"), row)
            )
    for row in tts_rows:
        model_id = row.get("id")
        if isinstance(model_id, str) and model_id == "tts-rt-v2":
            model = _apply_source_metadata(_model("soniox", model_id, "speech"), row)
            transports = model.get("transports")
            endpoints = model.get("endpoints")
            protocols = model.get("realtime_protocols")
            if isinstance(transports, list):
                transports.append("realtime")
            if isinstance(endpoints, list):
                endpoints.append("/openai/v1/realtime")
            if isinstance(protocols, list):
                protocols.append("openai.realtime.speech")
            output.append(model)
    return output


async def _elevenlabs_models() -> list[Model]:
    if not Settings.elevenlabs_api_key:
        return []
    headers = {"xi-api-key": Settings.elevenlabs_api_key}
    rows, voices = await asyncio.gather(
        _get_rows(
            "elevenlabs:models",
            "https://api.elevenlabs.io/v1/models",
            headers=headers,
            row_key="data",
        ),
        _get_rows(
            "elevenlabs:voices",
            "https://api.elevenlabs.io/v1/voices",
            headers=headers,
            row_key="voices",
        ),
    )
    available_voices = [
        str(voice["voice_id"])
        for voice in voices
        if voice.get("is_owner") is True and isinstance(voice.get("voice_id"), str)
    ]
    output = []
    for row in rows:
        model_id = row.get("model_id")
        if not isinstance(model_id, str):
            continue
        if row.get("can_do_text_to_speech") is True and available_voices:
            model = _apply_source_metadata(
                _model("elevenlabs", model_id, "speech"), row
            )
            model["supported_voices"] = available_voices
            output.append(model)
    if rows:
        output.extend(
            _model("elevenlabs", model_id, "transcription")
            for model_id in ("scribe_v2", "scribe_v2_medical")
        )
        realtime = _model("elevenlabs", "scribe_v2_realtime", "transcription")
        realtime["transports"] = ["realtime"]
        realtime["endpoints"] = ["/openai/v1/realtime"]
        realtime["realtime_protocols"] = ["elevenlabs.realtime.transcription"]
        output.append(realtime)
    return output


async def _xai_models() -> list[Model]:
    if not Settings.xai_api_key:
        return []
    rows = await _get_rows(
        "xai",
        f"{Settings.xai_base_url.rstrip('/')}/models",
        headers={"Authorization": f"Bearer {Settings.xai_api_key}"},
    )
    output = []
    for row in rows:
        model_id = row.get("id")
        if isinstance(model_id, str) and _matches(model_id, ("image", "imagine")):
            output.append(_model("xai", model_id, "image"))
    return output


def _configured_images(provider: str, raw: str) -> list[Model]:
    return [_model(provider, model_id, "image") for model_id in _ids(raw)]


def _configured_provider_images() -> list[Model]:
    models: list[Model] = []
    if Settings.replicate_api_key:
        models.extend(
            _configured_images(
                "replicate", Settings.openai_compat_replicate_image_models
            )
        )
    if Settings.fal_api_key:
        models.extend(
            _configured_images("fal", Settings.openai_compat_fal_image_models)
        )
    return models


async def list_models() -> dict[str, object]:
    """Return models available from configured providers."""
    tasks = [
        _openrouter_models(),
        _openai_models(),
        _groq_models(),
        _gemini_models(),
        _soniox_models(),
        _elevenlabs_models(),
        _xai_models(),
        _tiny_models(),
    ]
    results = await asyncio.gather(*tasks)
    models: dict[str, Model] = {}
    for group in [*results, _configured_provider_images()]:
        for model in group:
            model_id = model.get("id")
            if isinstance(model_id, str):
                models[model_id] = model
    if Settings.speechmatics_api_key:
        for model_id in ("standard", "enhanced", "melia-1"):
            model = _model("speechmatics", model_id, "transcription")
            if model_id == "melia-1":
                model["supports_streaming"] = False
                model["language_mode"] = "hint"
            models[str(model["id"])] = model
    for model in _mirza_models():
        models[str(model["id"])] = model
    for model_id in _ids(Settings.openai_compat_models):
        models.setdefault(model_id, _chat_model(model_id))
    default = Settings.default_model
    models.setdefault(default, _chat_model(default))
    return {"object": "list", "data": list(models.values())}


def _has_capability(model: Model, capability: str) -> bool:
    capabilities = model.get("capabilities")
    return isinstance(capabilities, list) and capability in capabilities


def _has_transport(model: Model, transport: str) -> bool:
    transports = model.get("transports")
    return isinstance(transports, list) and transport in [
        item for item in transports if isinstance(item, str)
    ]


def filter_models(
    models: list[Model],
    *,
    capability: str | None = None,
    provider: str | None = None,
    transport: str | None = None,
    search: str | None = None,
    after: str | None = None,
    limit: int = 100,
) -> dict[str, object]:
    """Filter and paginate model rows using stable OpenAI-compatible IDs."""
    rows = models
    if capability is not None:
        rows = [row for row in rows if _has_capability(row, capability)]
    if provider is not None:
        rows = [row for row in rows if row.get("owned_by") == provider]
    if transport is not None:
        rows = [row for row in rows if _has_transport(row, transport)]
    if search is not None:
        needle = search.casefold()
        rows = [
            row
            for row in rows
            if needle
            in " ".join(
                str(row.get(key, "")) for key in ("id", "name", "owned_by")
            ).casefold()
        ]
    if after is not None:
        ids = [row.get("id") for row in rows]
        rows = [] if after not in ids else rows[ids.index(after) + 1 :]
    page = rows[:limit]
    return {
        "object": "list",
        "data": page,
        "has_more": len(rows) > len(page),
        "first_id": page[0].get("id") if page else None,
        "last_id": page[-1].get("id") if page else None,
    }

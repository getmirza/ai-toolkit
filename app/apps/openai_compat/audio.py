"""OpenAI-compatible audio endpoints backed by OpenRouter TTS + Soniox."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import math
import mimetypes
import tempfile
from contextlib import suppress
from pathlib import Path
from urllib.parse import quote

import anyio
import httpx
from fastapi.responses import Response
from soniox.languages import Language
from soniox.types import TranscriptionConfig, TranscriptionJobStatus

from apps.openai_compat.services import openai_error
from apps.texttospeech.audio_format import (
    encode_tts_audio,
    is_gemini_tts_model,
)
from apps.transcribe import free_engine, model_names, soniox_files
from apps.transcribe import services as transcribe_services
from server.config import Settings
from utils.billing import finance

from . import catalog as catalog_api
from . import gemini_live

logger = logging.getLogger(__name__)

STANDARD_MODEL = "soniox/stt-async-v5"
# The names served by our own speech engine.
_LOCAL_NAMES = {model_names.MIRZA_STT_ECONOMY, model_names.MIRZA_STT_TINY}

_OPENAI_VOICE_ALIASES = {
    "alloy": "Zephyr",
    "ash": "Charon",
    "ballad": "Aoede",
    "coral": "Kore",
    "echo": "Puck",
    "fable": "Fenrir",
    "onyx": "Orus",
    "nova": "Autonoe",
    "shimmer": "Leda",
    "sage": "Achernar",
    "verse": "Sulafat",
}


def _estimate_speech_cost(
    text: str, provider: str = "openrouter", model: str = ""
) -> float:
    """Estimate TTS cost from character count."""
    return finance.estimate_speech_cost(chars=len(text), provider=provider, model=model)


def _language_hints(language: str | None) -> list:
    """Build Soniox language hints from an optional language code."""
    hints = [Language.PERSIAN, Language.ENGLISH]
    if not language:
        return hints
    with suppress(Exception):
        return [Language(language)]
    return hints


_FIRST_POLL_SECONDS = 0.25


async def _poll_transcription(job_id: str) -> object:
    """
    Poll Soniox until the job completes or fails.

    The first checks are quick and then back off to the configured interval. A
    5-second dictation is ready about 2 s after upload; a fixed 10 s interval
    made it wait 12.7 s instead of 2.8 s (measured 2026-11-22). Long files still
    end at the configured interval, and the time limit stays 120 intervals.
    """
    soniox = transcribe_services.get_soniox_client()
    ceiling = Settings.transcribe_poll_interval_seconds
    budget = 120 * ceiling
    delay = min(_FIRST_POLL_SECONDS, ceiling)
    waited = 0.0
    for _ in range(10_000):
        job_result = await soniox.get_transcription_job_async(job_id)
        if job_result.status == TranscriptionJobStatus.COMPLETED:
            return job_result
        if job_result.status == TranscriptionJobStatus.ERROR:
            raise openai_error(502, "upstream_error", "Transcription job failed")
        if waited >= budget:
            break
        await asyncio.sleep(delay)
        waited += delay
        delay = min(delay * 2, ceiling)
    raise openai_error(504, "timeout", "Transcription timed out")


def _reject_realtime_soniox(provider: str, source_model: str, requested: str) -> None:
    """Soniox serves realtime models only over its streaming socket, not for files."""
    if provider == "soniox" and "-rt-" in source_model:
        raise openai_error(
            400,
            "invalid_request_error",
            f"{requested} is a realtime model; use the realtime WebSocket, "
            "or soniox/stt-async-v5 for file transcription",
            param="model",
        )


async def create_speech(
    body: dict, *, user_id: str, workspace_id: str | None = None
) -> Response:
    """Generate speech with the provider selected by its catalog model ID."""
    text = body.get("input") or body.get("text")
    if not text or not isinstance(text, str):
        raise openai_error(400, "invalid_request_error", "input is required")

    available = await catalog_api.list_models()
    model = _resolve_speech_model(body.get("model"), available)
    if not isinstance(model, str):
        raise openai_error(400, "invalid_request_error", "model must be a string")
    if model.startswith("google/"):
        gemini_model = f"gemini/{model.partition('/')[2]}"
        if _has_capability(available, gemini_model, "speech"):
            model = gemini_model
    provider, source_model = _provider_model(model)
    provider = _canonical_provider(provider, source_model)
    if not _has_capability(available, model, "speech"):
        raise openai_error(
            400, "invalid_request_error", "Unknown or unavailable speech model"
        )
    voice = _resolve_voice(
        body.get("voice"),
        provider,
        model,
        _find_catalog_model(available, model),
    )
    model_details = _find_catalog_model(available, model)
    provider_parameters = _supported_parameters(body, model_details)
    response_format = body.get("response_format") or "mp3"

    estimated = _estimate_speech_cost(text, provider, source_model)
    await finance.check_quota_or_error(user_id, estimated, workspace_id=workspace_id)

    _provider_credential(provider, "speech")
    audio_content = await _request_speech_audio(
        provider,
        source_model,
        text,
        voice,
        response_format,
        str(body.get("language") or "fa"),
        provider_parameters,
    )

    try:
        await finance.meter_cost(
            user_id,
            estimated,
            meta_data={
                "service": "openai_compat_speech",
                "provider": provider,
                "model": source_model,
                "chars": len(text),
            },
            workspace_id=workspace_id,
        )
    except Exception:
        logger.exception("Failed to meter openai_compat speech usage")

    try:
        audio_bytes, output_format = await asyncio.to_thread(
            encode_tts_audio,
            audio_content,
            model=model,
            requested_format=response_format,
        )
    except Exception as exc:
        raise openai_error(
            500, "internal_error", f"Audio encoding failed: {exc}"
        ) from exc

    media = {
        "mp3": "audio/mpeg",
        "opus": "audio/opus",
        "aac": "audio/aac",
        "flac": "audio/flac",
        "wav": "audio/wav",
        "pcm": "audio/pcm",
    }.get(str(output_format), "application/octet-stream")
    if str(output_format) == "pcm":
        media = "audio/pcm;rate=24000;channels=1"
    return Response(content=audio_bytes, media_type=media)


def _has_capability(catalog: dict[str, object], model: str, capability: str) -> bool:
    rows = catalog.get("data", [])
    return isinstance(rows, list) and any(
        isinstance(row, dict)
        and row.get("id") == model
        and capability in row.get("capabilities", [])
        for row in rows
    )


def _find_catalog_model(
    catalog: dict[str, object], model: str
) -> catalog_api.Model | None:
    rows = catalog.get("data", [])
    if not isinstance(rows, list):
        return None
    return next(
        (row for row in rows if isinstance(row, dict) and row.get("id") == model),
        None,
    )


def _canonical_provider(provider: str, source_model: str) -> str:
    if provider == "google" and source_model.startswith("gemini-"):
        return "gemini"
    return provider


def _resolve_voice(
    voice: object,
    provider: str,
    model: str,
    model_details: catalog_api.Model | None = None,
) -> object:
    if provider in {"gemini", "soniox"}:
        return _resolve_provider_voice(voice, provider, model_details)
    if voice:
        return voice
    if provider == "elevenlabs":
        voices = (
            model_details.get("supported_voices") if model_details is not None else None
        )
        if isinstance(voices, list):
            default_voice = next(
                (item for item in voices if isinstance(item, str)), None
            )
            if default_voice is not None:
                return default_voice
        raise openai_error(
            400, "invalid_request_error", "voice is required for ElevenLabs"
        )
    if provider == "openrouter":
        return _openrouter_default_voice(model, model_details)
    return "Zephyr" if is_gemini_tts_model(model) else "alloy"


def _resolve_provider_voice(
    voice: object, provider: str, model_details: catalog_api.Model | None
) -> str:
    requested = voice if isinstance(voice, str) else None
    if provider == "gemini":
        resolved = gemini_live._provider_voice(requested or "Zephyr")
        if resolved is None:
            raise openai_error(400, "invalid_request_error", "Unsupported Gemini voice")
        return resolved
    voices = (
        model_details.get("supported_voices") if model_details is not None else None
    )
    if requested and isinstance(voices, list):
        match = next(
            (
                item
                for item in voices
                if isinstance(item, str) and item.casefold() == requested.casefold()
            ),
            None,
        )
        if match:
            return match
        if requested.casefold() not in _OPENAI_VOICE_ALIASES:
            raise openai_error(400, "invalid_request_error", "Unsupported Soniox voice")
    return "Adrian"


def _openrouter_default_voice(
    model: str, model_details: catalog_api.Model | None
) -> str | None:
    if model_details is not None:
        default_parameters = model_details.get("default_parameters")
        if isinstance(default_parameters, dict):
            default_voice = default_parameters.get("voice")
            if isinstance(default_voice, str) and default_voice:
                return default_voice
        supported_voices = model_details.get("supported_voices")
        if isinstance(supported_voices, list):
            first_voice = next(
                (item for item in supported_voices if isinstance(item, str)), None
            )
            if first_voice is not None:
                return first_voice
    normalized_model = model.lower()
    if "/deepgram/flux-tts" in normalized_model:
        return "flux-alexis-en"
    if "/deepgram/aura-2" in normalized_model:
        return "aura-2-asteria-en"
    return None


def _supported_parameters(
    body: dict, model_details: catalog_api.Model | None
) -> dict[str, object]:
    if model_details is None:
        return {}
    supported = model_details.get("supported_parameters")
    if isinstance(supported, dict):
        names = supported.keys()
    elif isinstance(supported, list):
        names = (name for name in supported if isinstance(name, str))
    else:
        return {}
    reserved = {"model", "input", "voice", "response_format"}
    return {name: body[name] for name in names if name in body and name not in reserved}


def _provider_credential(provider: str, capability: str) -> str:
    credentials = {
        "speech": {
            "openai": Settings.openai_direct_api_key,
            "openrouter": Settings.openrouter_api_key,
            "gemini": Settings.gemini_api_key,
            "elevenlabs": Settings.elevenlabs_api_key,
            "soniox": Settings.soniox_api_key,
        },
        "transcription": {
            "openai": Settings.openai_direct_api_key,
            "openrouter": Settings.openrouter_api_key,
            "groq": Settings.groq_api_key,
            "gemini": Settings.gemini_api_key,
            "soniox": Settings.soniox_api_key,
            "speechmatics": Settings.speechmatics_api_key,
            "elevenlabs": Settings.elevenlabs_api_key,
        },
    }
    provider_keys = credentials[capability]
    if provider not in provider_keys:
        raise openai_error(
            400,
            "invalid_request_error",
            f"Model does not support {capability}",
        )
    key = provider_keys[provider]
    if not key:
        raise openai_error(
            503, "service_unavailable", f"{provider} credentials are not configured"
        )
    return key


def _resolve_speech_model(requested: object, catalog: dict[str, object]) -> object:
    if requested:
        return requested
    default = getattr(Settings, "default_tts_model", "")
    if default.startswith("google/"):
        default = f"gemini/{default.partition('/')[2]}"
    if default and _has_capability(catalog, default, "speech"):
        return default
    rows = catalog.get("data", [])
    if isinstance(rows, list):
        return next(
            (
                row["id"]
                for row in rows
                if isinstance(row, dict)
                and "speech" in row.get("capabilities", [])
                and isinstance(row.get("id"), str)
            ),
            None,
        )
    return None


async def _request_speech_audio(
    provider: str,
    model: str,
    text: str,
    voice: object,
    response_format: str,
    language: str,
    provider_parameters: dict[str, object] | None = None,
) -> bytes:
    key_map = {
        "openai": Settings.openai_direct_api_key,
        "openrouter": Settings.openrouter_api_key,
        "gemini": Settings.gemini_api_key,
        "elevenlabs": Settings.elevenlabs_api_key,
        "soniox": Settings.soniox_api_key,
    }
    key = key_map.get(provider)
    if not key:
        raise openai_error(
            503, "service_unavailable", f"{provider} credentials are not configured"
        )
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(120.0, connect=20.0)
        ) as client:
            if provider in {"openai", "openrouter"}:
                root = (
                    "https://api.openai.com/v1"
                    if provider == "openai"
                    else Settings.openrouter_base_url.rstrip("/")
                )
                upstream_format = (
                    "pcm"
                    if provider == "openrouter" and is_gemini_tts_model(model)
                    else response_format
                )
                request_body = {
                    "model": model,
                    "input": text,
                    "response_format": upstream_format,
                }
                if voice is not None:
                    request_body["voice"] = voice
                _apply_openrouter_tts_parameters(
                    request_body, provider, provider_parameters
                )
                response = await client.post(
                    f"{root}/audio/speech",
                    json=request_body,
                    headers={"Authorization": f"Bearer {key}"},
                )
                response.raise_for_status()
                return response.content
            if provider == "gemini":
                return await _request_gemini_speech(client, model, text, str(voice))
            if provider == "elevenlabs":
                return await _request_elevenlabs_speech(
                    client, model, text, str(voice), response_format, key
                )
            if provider == "soniox":
                response = await client.post(
                    "https://tts-rt.soniox.com/tts",
                    headers={"Authorization": f"Bearer {key}"},
                    json={
                        "model": model,
                        "text": text,
                        "voice": voice,
                        "language": language,
                        "audio_format": response_format,
                    },
                )
                response.raise_for_status()
                return response.content
    except httpx.TimeoutException as exc:
        raise openai_error(504, "timeout", "Speech provider timed out") from exc
    except httpx.HTTPStatusError as exc:
        raise openai_error(
            exc.response.status_code, "upstream_error", exc.response.text[:500]
        ) from exc
    except httpx.HTTPError as exc:
        raise openai_error(
            502, "upstream_error", "Speech provider request failed"
        ) from exc
    raise openai_error(400, "invalid_request_error", "Unsupported speech provider")


def _apply_openrouter_tts_parameters(
    request_body: dict[str, object],
    provider: str,
    provider_parameters: dict[str, object] | None,
) -> None:
    if provider == "openrouter" and provider_parameters:
        request_body.update(provider_parameters)


async def _request_gemini_speech(
    client: httpx.AsyncClient, model: str, text: str, voice: str
) -> bytes:
    response = await client.post(
        f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent",
        headers={"x-goog-api-key": Settings.gemini_api_key or ""},
        json={
            "contents": [{"parts": [{"text": text}]}],
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {
                    "voiceConfig": {"prebuiltVoiceConfig": {"voiceName": voice}}
                },
            },
        },
    )
    response.raise_for_status()
    payload = response.json()
    parts = payload.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    encoded = next(
        (
            part.get("inlineData", {}).get("data")
            for part in parts
            if isinstance(part, dict) and isinstance(part.get("inlineData"), dict)
        ),
        None,
    )
    if not isinstance(encoded, str):
        raise openai_error(502, "upstream_error", "Gemini returned no audio")
    return base64.b64decode(encoded)


async def _request_elevenlabs_speech(
    client: httpx.AsyncClient,
    model: str,
    text: str,
    voice: str,
    response_format: str,
    key: str,
) -> bytes:
    output_format = {"mp3": "mp3_44100_128", "pcm": "pcm_16000"}.get(
        response_format, response_format
    )
    response = await client.post(
        f"https://api.elevenlabs.io/v1/text-to-speech/{quote(voice, safe='')}",
        params={"output_format": output_format},
        headers={"xi-api-key": key},
        json={"text": text, "model_id": model},
    )
    response.raise_for_status()
    return response.content


async def create_transcription(
    content: bytes,
    *,
    filename: str,
    user_id: str,
    model: str | None = None,
    language: str | None = None,
    response_format: str = "json",
    workspace_id: str | None = None,
) -> dict:
    """Transcribe uploaded audio and return OpenAI-shaped JSON."""
    if not content:
        raise openai_error(400, "invalid_request_error", "file is required")
    if response_format not in {"json", "text", "verbose_json"}:
        raise openai_error(400, "invalid_request_error", "Unsupported response_format")
    requested_model, mirza_name = _split_mirza_name(model)
    provider, source_model = _provider_model(requested_model)
    await _require_transcription_model(provider, requested_model, mirza_name)
    _reject_realtime_soniox(provider, source_model, requested_model)

    duration_seconds = await _probe_audio_duration(content, filename)
    estimated_minutes = max(duration_seconds / 60.0, 1.0 / 60.0)
    served = await _serve_economy(
        mirza_name,
        content,
        filename=filename,
        user_id=user_id,
        workspace_id=workspace_id,
        duration_seconds=duration_seconds,
        language=language,
        response_format=response_format,
    )
    if served is not None:
        return served
    estimated = finance.estimate_transcribe_cost(
        minutes=estimated_minutes, provider=provider, model=source_model
    )
    await finance.check_quota_or_error(user_id, estimated, workspace_id=workspace_id)

    if provider in {
        "openai",
        "openrouter",
        "groq",
        "elevenlabs",
        "speechmatics",
        "gemini",
    }:
        text, upstream_usage = await _transcribe_http(
            provider,
            source_model,
            content,
            filename,
            language,
        )
        actual_duration = duration_seconds
        if isinstance(upstream_usage, dict):
            usage_duration = upstream_usage.get("audio_duration_seconds")
            if (
                isinstance(usage_duration, int | float)
                and not isinstance(usage_duration, bool)
                and math.isfinite(usage_duration)
                and usage_duration > 0
            ):
                actual_duration = float(usage_duration)
        actual_minutes = max(actual_duration / 60.0, 1.0 / 60.0)
        actual_amount = finance.estimate_transcribe_cost(
            minutes=actual_minutes, provider=provider, model=source_model
        )
        try:
            await finance.meter_cost(
                user_id,
                actual_amount,
                meta_data={
                    "service": "openai_compat_transcriptions",
                    "provider": provider,
                    "model": source_model,
                    "estimated_minutes": estimated_minutes,
                    "actual_minutes": actual_minutes,
                    "audio_duration_seconds": actual_duration,
                    "upstream_usage": upstream_usage,
                },
                workspace_id=workspace_id,
            )
        except Exception:
            logger.exception("Failed to meter openai_compat transcription usage")
        return _transcription_response(
            text, response_format, language, actual_duration, mirza_name
        )

    suffix = Path(filename).suffix or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
        tmp.write(content)
        tmp.flush()

        config = TranscriptionConfig(
            model=source_model,
            context=None,
            language_hints=_language_hints(language),
            enable_language_identification=True,
            enable_speaker_diarization=False,
            client_reference_id=f"openai-compat:{user_id}",
            webhook_url=None,
            webhook_auth_header_name=None,
            webhook_auth_header_value=None,
        )
        soniox = transcribe_services.get_soniox_client()
        job = await soniox.transcribe_file_async(tmp.name, config)
        try:
            job_result = await _poll_transcription(job.id)
            result = await soniox.get_transcription_result_async(job.id)
        finally:
            # Soniox keeps uploads until deleted; this one is used up.
            await soniox_files.delete_job_file(job)

        text = getattr(result, "text", None) or ""
        if not text and hasattr(result, "tokens"):
            text = "".join(getattr(tok, "text", "") for tok in (result.tokens or []))

        duration_ms = getattr(job_result, "audio_duration_ms", None) or 0
        minutes = max(duration_ms / 60_000, 1 / 60)
        amount = finance.estimate_transcribe_cost(
            minutes=minutes, provider="soniox", model=source_model
        )
        try:
            await finance.meter_cost(
                user_id,
                amount,
                meta_data={
                    "service": "openai_compat_transcriptions",
                    "provider": provider,
                    "model": source_model,
                    "mirza_model": mirza_name,
                    "minutes": minutes,
                },
                workspace_id=workspace_id,
            )
        except Exception:
            logger.exception("Failed to meter openai_compat transcription usage")

        duration_seconds = duration_ms / 1000 if duration_ms else duration_seconds

    return _transcription_response(
        text, response_format, language, duration_seconds, mirza_name
    )


async def _probe_audio_duration(content: bytes, filename: str) -> float:
    suffix = Path(filename).suffix or ".audio"
    with tempfile.NamedTemporaryFile(suffix=suffix) as tmp:
        tmp.write(content)
        tmp.flush()
        try:
            with anyio.fail_after(15):
                result = await anyio.run_process(
                    (
                        "ffprobe",
                        "-v",
                        "error",
                        "-show_entries",
                        "format=duration",
                        "-of",
                        "default=noprint_wrappers=1:nokey=1",
                        tmp.name,
                    ),
                    check=False,
                    stdout=-1,
                    stderr=-1,
                )
        except FileNotFoundError as exc:
            raise openai_error(
                503, "service_unavailable", "Audio duration probe is unavailable"
            ) from exc
        except TimeoutError as exc:
            raise openai_error(
                400, "invalid_request_error", "Invalid audio file"
            ) from exc

    try:
        duration_seconds = float(result.stdout.decode().strip())
    except ValueError as exc:
        raise openai_error(400, "invalid_request_error", "Invalid audio file") from exc
    if (
        result.returncode != 0
        or not math.isfinite(duration_seconds)
        or duration_seconds <= 0
    ):
        raise openai_error(400, "invalid_request_error", "Invalid audio file")
    return duration_seconds


def _transcription_response(
    text: str,
    response_format: str,
    language: str | None,
    duration_seconds: float | None = None,
    model_name: str | None = None,
) -> dict:
    """Build the response; ``model`` appears only when a Mirza name was asked for."""
    fmt = (response_format or "json").lower()
    named = {"model": model_name} if model_name else {}
    if fmt == "text":
        return {"text": text}
    if fmt == "verbose_json":
        return {
            "task": "transcribe",
            "language": language,
            "duration": duration_seconds,
            "text": text,
            **named,
        }
    return {"text": text, **named}


def _split_mirza_name(model: str | None) -> tuple[str, str | None]:
    """
    Return ``(provider/model id, mirza name)`` for the ``model`` field.

    A Mirza name is served on Soniox (standard) or the local engine (economy);
    the response reports the name, not the provider.
    """
    requested = model or STANDARD_MODEL
    if not model_names.is_name(requested):
        return requested, None
    return STANDARD_MODEL, requested.strip().lower()


async def _require_transcription_model(
    provider: str, requested_model: str, mirza_name: str | None
) -> None:
    """Check the credential and the catalog (the economy name has its own engine)."""
    if mirza_name in _LOCAL_NAMES:
        return
    _provider_credential(provider, "transcription")
    available = await catalog_api.list_models()
    if not _has_capability(available, requested_model, "transcription"):
        raise openai_error(
            400, "invalid_request_error", "Unknown or unavailable transcription model"
        )


async def _serve_economy(
    mirza_name: str | None, content: bytes, **kwargs: object
) -> dict | None:
    """
    Serve a local name on our own engine; None to use the standard path.

    None also covers audio in another language: the caller then serves it on
    the standard tier at the standard price (``apps/transcribe/economy.py``).
    """
    if mirza_name not in _LOCAL_NAMES:
        return None
    served = await _transcribe_economy(content, mirza_name=mirza_name, **kwargs)
    if served is None:
        _provider_credential(model_names.STANDARD_PROVIDER, "transcription")
    return served


async def _transcribe_economy(
    content: bytes,
    *,
    filename: str,
    user_id: str,
    workspace_id: str | None,
    duration_seconds: float,
    language: str | None,
    response_format: str,
    mirza_name: str = model_names.MIRZA_STT_ECONOMY,
) -> dict | None:
    """
    Serve a local name on our own engine and meter it at the economy price.

    ``mirza-stt-tiny`` stays on Telegram's models: a language without one is
    refused. For ``mirza-stt-economy``, returns None when the engine hears another
    language than Persian or English: the caller then serves it on the standard tier at the standard price (the
    same rule as ``apps/transcribe/economy.py``). Billing happens only after a
    transcript exists.
    """
    if not Settings.free_stt_base_url:
        raise openai_error(
            503,
            "service_unavailable",
            f"{mirza_name} is not available right now; use mirza-stt",
        )
    economy = model_names.ECONOMY_PROVIDER
    estimated = finance.estimate_transcribe_cost(
        minutes=max(duration_seconds / 60.0, 1.0 / 60.0), provider=economy
    )
    await finance.check_quota_or_error(user_id, estimated, workspace_id=workspace_id)
    tiny = mirza_name == model_names.MIRZA_STT_TINY
    try:
        result = await free_engine.get_engine().transcribe_result(
            content,
            filename=filename,
            **({"tiny": True, "language": language} if tiny else {}),
        )
    except free_engine.UnsupportedLanguageError as exc:
        if not tiny:
            return None
        raise openai_error(
            400,
            "invalid_request_error",
            f"{mirza_name} has no model for language {exc.language}; see "
            "supported_languages in GET /openai/v1/models?provider=mirza, or use mirza-stt",
            param="language",
        ) from exc
    except free_engine.NoClearSpeechError as exc:
        raise openai_error(
            422, "invalid_request_error", "No clear speech was found in this audio"
        ) from exc
    except httpx.TimeoutException as exc:
        raise openai_error(504, "timeout", "Transcription timed out") from exc
    except Exception as exc:
        logger.exception("openai_compat economy transcription failed")
        raise openai_error(
            502, "upstream_error", "Transcription engine request failed"
        ) from exc

    duration = result.duration if result.duration > 0 else duration_seconds
    minutes = max(duration / 60.0, 1.0 / 60.0)
    try:
        await finance.meter_cost(
            user_id,
            finance.estimate_transcribe_cost(minutes=minutes, provider=economy),
            meta_data={
                "service": "openai_compat_transcriptions",
                "provider": economy,
                "model": result.model,
                "mirza_model": mirza_name,
                "minutes": minutes,
                "language": result.language,
            },
            workspace_id=workspace_id,
        )
    except Exception:
        logger.exception("Failed to meter openai_compat transcription usage")
    return _transcription_response(
        result.text,
        response_format,
        language if language and language != "auto" else result.language,
        duration,
        mirza_name,
    )


def _provider_model(model: str) -> tuple[str, str]:
    provider, separator, source_model = model.partition("/")
    if not separator:
        raise openai_error(
            400, "invalid_request_error", "Model must use provider/model-id"
        )
    return provider.lower(), source_model


async def _transcribe_http(
    provider: str,
    model: str,
    content: bytes,
    filename: str,
    language: str | None,
) -> tuple[str, dict[str, object] | None]:
    mime = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    timeout = httpx.Timeout(180.0, connect=20.0)
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            if provider in {"openai", "openrouter", "groq", "elevenlabs"}:
                text, usage = await _transcribe_multipart(
                    client, provider, model, content, filename, mime, language
                )
            elif provider == "gemini":
                text, usage = await _transcribe_gemini(
                    client, model, content, mime, language
                )
            elif provider == "speechmatics":
                text = await _transcribe_speechmatics(
                    client, model, content, filename, mime, language
                )
                usage = None
            else:
                raise openai_error(
                    400, "invalid_request_error", "Unsupported transcription provider"
                )
    except httpx.TimeoutException as exc:
        raise openai_error(504, "timeout", "Transcription provider timed out") from exc
    except httpx.HTTPStatusError as exc:
        raise openai_error(
            exc.response.status_code, "upstream_error", exc.response.text[:500]
        ) from exc
    except httpx.HTTPError as exc:
        raise openai_error(
            502, "upstream_error", "Transcription provider request failed"
        ) from exc
    if not isinstance(text, str) or not text.strip():
        raise openai_error(
            502, "upstream_error", "Transcription provider returned no text"
        )
    return text.strip(), usage


async def _transcribe_multipart(
    client: httpx.AsyncClient,
    provider: str,
    model: str,
    content: bytes,
    filename: str,
    mime: str,
    language: str | None,
) -> tuple[str, dict[str, object] | None]:
    if provider == "openai":
        url = "https://api.openai.com/v1/audio/transcriptions"
        headers = {"Authorization": f"Bearer {Settings.openai_direct_api_key}"}
        data = {"model": model, "response_format": "json"}
    elif provider == "groq":
        url = "https://api.groq.com/openai/v1/audio/transcriptions"
        headers = {"Authorization": f"Bearer {Settings.groq_api_key}"}
        data = {"model": model, "response_format": "json"}
    elif provider == "openrouter":
        url = f"{Settings.openrouter_base_url.rstrip('/')}/audio/transcriptions"
        headers = {"Authorization": f"Bearer {Settings.openrouter_api_key}"}
        data = {"model": model, "response_format": "json"}
    else:
        url = "https://api.elevenlabs.io/v1/speech-to-text"
        headers = {
            "xi-api-key": str(Settings.elevenlabs_api_key),
            "accept": "application/json",
        }
        data = {"model_id": model, "language_code": language or "fa"}
    if language and provider != "elevenlabs":
        data["language"] = language
    response = await client.post(
        url,
        headers=headers,
        data=data,
        files={"file": (filename, content, mime)},
    )
    response.raise_for_status()
    payload = response.json()
    text = payload.get("text") if isinstance(payload, dict) else None
    usage = payload.get("usage") if isinstance(payload, dict) else None
    return (
        text if isinstance(text, str) else "",
        usage if isinstance(usage, dict) else None,
    )


async def _transcribe_gemini(
    client: httpx.AsyncClient,
    model: str,
    content: bytes,
    mime: str,
    language: str | None,
) -> tuple[str, dict[str, object] | None]:
    key = Settings.gemini_api_key or ""
    upload = await client.post(
        "https://generativelanguage.googleapis.com/upload/v1beta/files",
        headers={
            "x-goog-api-key": key,
            "X-Goog-Upload-Protocol": "resumable",
            "X-Goog-Upload-Command": "start",
            "X-Goog-Upload-Header-Content-Length": str(len(content)),
            "X-Goog-Upload-Header-Content-Type": mime,
            "Content-Type": "application/json",
        },
        json={"file": {"display_name": "openai-compatible-transcription"}},
    )
    upload.raise_for_status()
    upload_url = upload.headers.get("x-goog-upload-url")
    if not upload_url:
        raise openai_error(502, "upstream_error", "Gemini did not return an upload URL")
    uploaded = await client.post(
        upload_url,
        headers={
            "Content-Length": str(len(content)),
            "X-Goog-Upload-Offset": "0",
            "X-Goog-Upload-Command": "upload, finalize",
        },
        content=content,
    )
    uploaded.raise_for_status()
    file = uploaded.json().get("file", {})
    file_uri = file.get("uri") if isinstance(file, dict) else None
    file_name = file.get("name") if isinstance(file, dict) else None
    if not isinstance(file_uri, str) or not isinstance(file_name, str):
        raise openai_error(
            502, "upstream_error", "Gemini returned invalid file metadata"
        )
    try:
        result = await client.post(
            "https://generativelanguage.googleapis.com/v1beta/interactions",
            headers={"x-goog-api-key": key},
            json={
                "model": model,
                "input": [{"type": "audio", "uri": file_uri, "mime_type": mime}],
                **(
                    {
                        "generation_config": {
                            "transcription_config": {"language_codes": [language]}
                        }
                    }
                    if language
                    else {}
                ),
            },
        )
        result.raise_for_status()
        payload = result.json()
        steps = payload.get("steps", [])
        parts = (
            [
                part
                for step in steps
                if isinstance(step, dict) and step.get("type") == "model_output"
                for part in step.get("content", [])
                if isinstance(part, dict)
            ]
            if isinstance(steps, list)
            else []
        )
        text = " ".join(
            part["text"] for part in parts if isinstance(part.get("text"), str)
        )
        usage = payload.get("usage")
        return text, usage if isinstance(usage, dict) else None
    finally:
        try:
            deleted = await client.delete(
                f"https://generativelanguage.googleapis.com/v1beta/{file_name}",
                headers={"x-goog-api-key": key},
            )
            deleted.raise_for_status()
        except httpx.HTTPError:
            logger.warning("Gemini temporary audio file cleanup failed")


async def _transcribe_speechmatics(
    client: httpx.AsyncClient,
    model: str,
    content: bytes,
    filename: str,
    mime: str,
    language: str | None,
) -> str:
    root = Settings.speechmatics_base_url.rstrip("/")
    headers = {"Authorization": f"Bearer {Settings.speechmatics_api_key}"}
    created = await client.post(
        f"{root}/jobs",
        headers=headers,
        files={
            "data_file": (filename, content, mime),
            "config": (
                None,
                json.dumps({
                    "type": "transcription",
                    "transcription_config": {
                        "model": model,
                        # Without a language, Speechmatics returns an empty
                        # transcript for non-Persian audio; let it detect.
                        "language": language or "auto",
                    },
                }),
                "application/json",
            ),
        },
    )
    created.raise_for_status()
    job_id = created.json().get("id")
    if not isinstance(job_id, str):
        raise openai_error(
            502, "upstream_error", "Speechmatics response did not contain job id"
        )
    for _ in range(90):
        await asyncio.sleep(2)
        status = await client.get(f"{root}/jobs/{job_id}", headers=headers)
        status.raise_for_status()
        job = status.json().get("job", {})
        state = str(job.get("status", status.json().get("status", ""))).lower()
        if state in {"done", "completed", "finished"}:
            transcript = await client.get(
                f"{root}/jobs/{job_id}/transcript",
                params={"format": "txt"},
                headers={**headers, "accept": "text/plain"},
            )
            transcript.raise_for_status()
            return transcript.text
        if state in {"failed", "rejected", "error"}:
            raise openai_error(
                502, "upstream_error", "Speechmatics transcription failed"
            )
    raise openai_error(504, "timeout", "Speechmatics transcription timed out")

"""Text-to-speech via OpenRouter's /audio/speech endpoint."""

import asyncio
import logging

import httpx
from fastapi_mongo_base.tasks import TaskStatusEnum

from server.config import Settings
from utils import free_fallback
from utils.billing import finance
from utils.integrations.openrouter import build_headers, resolve_api_key

from .audio_format import encode_tts_audio, upstream_response_format
from .models import TextToSpeechTask

logger = logging.getLogger(__name__)


async def process_tts(task: TextToSpeechTask) -> TextToSpeechTask:
    """Generate speech via OpenRouter, gated and billed by character count."""
    try:
        resolve_api_key()
    except Exception as exc:
        task.task_status = TaskStatusEnum.error
        await task.save_report(str(exc))
        return task

    amount = finance.estimate_speech_cost(chars=len(task.text))

    quota = await finance.check_quota(
        task.user_id, amount, raise_exception=False, workspace_id=task.workspace_id
    )
    if quota < amount:
        routed = await free_fallback.route_task(task, free_fallback.Capability.tts)
        if routed is free_fallback.RouteResult.queued:
            return task
        task.task_status = TaskStatusEnum.error
        await task.save_report("insufficient_quota")
        return task

    payload = {
        "model": task.model,
        "input": task.text,
        "voice": task.voice,
        "response_format": upstream_response_format(task.model, task.response_format),
        "speed": task.speed,
    }
    url = f"{Settings.openai_base_url.rstrip('/')}/audio/speech"

    try:
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(url, json=payload, headers=build_headers())
            resp.raise_for_status()
            audio_bytes = resp.content
    except Exception as exc:
        task.task_status = TaskStatusEnum.error
        await task.save_report(f"TTS failed: {exc}")
        return task

    try:
        audio_bytes, output_format = await asyncio.to_thread(
            encode_tts_audio,
            audio_bytes,
            model=task.model,
            requested_format=task.response_format,
        )
    except Exception as exc:
        task.task_status = TaskStatusEnum.error
        await task.save_report(f"TTS encode failed: {exc}")
        return task

    task.result_data = audio_bytes
    task.response_format = output_format

    usage = None
    try:
        usage = await finance.meter_cost(
            task.user_id,
            amount,
            meta_data={
                "service": "texttospeech",
                "provider": "openrouter",
                "model": task.model,
                "chars": len(task.text),
                "task_uid": task.uid,
            },
            workspace_id=task.workspace_id,
        )
    except Exception:
        logger.exception("Failed to meter TTS usage")

    task.usage_amount = float(usage.amount) if usage else amount
    task.usage_id = usage.uid if usage else None

    task.task_status = TaskStatusEnum.completed
    await task.save_report("Speech generated successfully")
    return task

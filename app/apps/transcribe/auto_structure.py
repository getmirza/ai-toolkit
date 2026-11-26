"""Auto-run the structure (جزوه) prompt on long transcriptions."""

from __future__ import annotations

import hashlib
import logging
from typing import TYPE_CHECKING

from fastapi_mongo_base.tasks import TaskStatusEnum

from server.config import Settings

from .timed_notes import apply_times, numbered_transcript

if TYPE_CHECKING:
    from apps.transcribe.models import TranscribeTask

logger = logging.getLogger(__name__)

AUTO_STRUCTURE_MIN_SECONDS = 600
STRUCTURE_PROMPT_NAME = "structure"
MANUAL_VERIFY_MARKER = "task.3_4.manual_verify"


def numeric_seconds(value: object) -> float:
    """Return a real duration in seconds; reject mocks and non-numbers."""
    if isinstance(value, bool) or not isinstance(value, int | float):
        return 0.0
    return float(value)


def known_duration_seconds(task: object) -> float:
    """Best-known audio duration without treating MagicMock as a number."""
    for attr in ("audio_duration_seconds", "audio_duration"):
        seconds = numeric_seconds(getattr(task, attr, None))
        if seconds > 0:
            return seconds
    meta = getattr(task, "meta_data", None) or {}
    if isinstance(meta, dict):
        seconds = numeric_seconds(meta.get("audio_duration_seconds"))
        if seconds > 0:
            return seconds
        seconds = numeric_seconds(meta.get("audio_duration_ms"))
        if seconds > 0:
            return seconds / 1000
    return 0.0


def _language_for_task(task: object) -> str:
    meta = getattr(task, "meta_data", None) or {}
    locale = str(meta.get("locale") or "fa").lower() if isinstance(meta, dict) else "fa"
    if locale.startswith("en"):
        return "English"
    return "Persian"


def _has_user_prompt(task: object) -> bool:
    meta = getattr(task, "meta_data", None) or {}
    if not isinstance(meta, dict):
        return False
    prompt = meta.get("user_prompt")
    return isinstance(prompt, str) and bool(prompt.strip())


def should_auto_structure(task: object, transcript: str) -> bool:
    """Return whether a completed transcript should become structured notes."""
    if not Settings.transcribe_auto_structure_enabled:
        return False
    if not transcript.strip():
        return False
    # Grace-tier transcripts must not trigger a paid structure LLM call.
    if getattr(task, "is_free_fallback", False) is True:
        return False
    if _has_user_prompt(task):
        return False
    return known_duration_seconds(task) >= AUTO_STRUCTURE_MIN_SECONDS


async def maybe_structure_long_transcript(
    task: TranscribeTask, transcript: str
) -> dict[str, object]:
    """
    Run promptic ``structure`` for long audio.

    The transcription ``result`` stays the raw transcript. Extra keys go on
    ``provider_meta`` so API clients keep a transcript while messengers can
    deliver notes first.
    """
    if not should_auto_structure(task, transcript):
        return {}

    duration = known_duration_seconds(task)
    segments = getattr(task, "segments", None)
    numbered = (
        numbered_transcript(segments)
        if Settings.transcribe_timed_notes_enabled
        else None
    )
    try:
        extras = await _run_structure_prompt(task, numbered or transcript)
    except Exception:
        logger.exception(
            "%s auto_structure_failed transcribe_uid=%s duration_s=%s",
            MANUAL_VERIFY_MARKER,
            getattr(task, "uid", None),
            duration,
        )
        return {}

    if not extras:
        logger.warning(
            "%s auto_structure_skipped transcribe_uid=%s duration_s=%s",
            MANUAL_VERIFY_MARKER,
            getattr(task, "uid", None),
            duration,
        )
        return {}

    notes = str(extras.get("structured_notes") or "")
    extras["structured_notes"] = apply_times(notes, segments if numbered else None)

    logger.info(
        "%s auto_structure transcribe_uid=%s duration_s=%s "
        "promptic_uid=%s notes_chars=%s",
        MANUAL_VERIFY_MARKER,
        getattr(task, "uid", None),
        duration,
        extras.get("promptic_uid"),
        len(str(extras.get("structured_notes") or "")),
    )
    return extras


async def _run_structure_prompt(
    task: TranscribeTask, transcript: str
) -> dict[str, object]:
    from apps.language.promptic.models import PrompticTask
    from apps.language.promptic.services import process_promptic

    item_data: dict[str, object] = {
        "user_id": task.user_id,
        "tenant_id": task.tenant_id,
        "prompt_name": STRUCTURE_PROMPT_NAME,
        "input_variables": {
            "content": transcript,
            "language": _language_for_task(task),
        },
        "idempotency_key": hashlib.sha256(
            f"auto-structure:{task.uid}".encode()
        ).hexdigest(),
        "meta_data": {
            "source": "transcribe_auto_structure",
            "transcribe_uid": str(task.uid),
            # Same request as the transcript it structures.
            "trace_id": (task.meta_data or {}).get("trace_id"),
            "client": (task.meta_data or {}).get("client"),
        },
    }
    workspace_id = getattr(task, "workspace_id", None)
    if workspace_id:
        item_data["workspace_id"] = workspace_id

    promptic = await PrompticTask.create_item(item_data)
    promptic.task_status = TaskStatusEnum.processing
    await promptic.save()
    await process_promptic(promptic)

    status = getattr(promptic, "task_status", None)
    if status not in (TaskStatusEnum.completed, "completed"):
        return {}
    notes = str(getattr(promptic, "result", None) or "").strip()
    if not notes:
        return {}
    return {
        "structured_notes": notes,
        "auto_structured": True,
        "promptic_uid": str(promptic.uid),
    }

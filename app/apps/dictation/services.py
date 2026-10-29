"""Mirza Qalam dictation services: vocabulary, cleanup, and feedback."""

from __future__ import annotations

import hashlib
import logging
from datetime import UTC, datetime
from typing import Any

from fastapi_mongo_base.errors import NotFoundError
from fastapi_mongo_base.tasks import TaskStatusEnum

from apps.language.promptic import services as promptic_services
from apps.language.promptic.models import PrompticTask

from .models import DictationVocabulary
from .schemas import normalize_terms

logger = logging.getLogger(__name__)

CLEANUP_PROMPT = "cleanup"


async def get_vocabulary_terms(*, tenant_id: str, user_id: str) -> list[str]:
    """Return the user's personal terms, or an empty list."""
    doc = await DictationVocabulary.find_one({
        "tenant_id": tenant_id,
        "user_id": user_id,
        "is_deleted": False,
    })
    return list(doc.terms) if doc else []


async def set_vocabulary_terms(
    *, tenant_id: str, user_id: str, terms: list[str]
) -> DictationVocabulary:
    """Create or replace the user's personal vocabulary."""
    terms = normalize_terms(terms)
    doc = await DictationVocabulary.find_one({
        "tenant_id": tenant_id,
        "user_id": user_id,
        "is_deleted": False,
    })
    if doc is None:
        return await DictationVocabulary.create_item({
            "tenant_id": tenant_id,
            "user_id": user_id,
            "terms": terms,
        })
    return await DictationVocabulary.update_item(doc, {"terms": terms})


def merge_context_terms(context: object, terms: list[str]) -> object:
    """Merge vocabulary terms into a Soniox ``context`` object."""
    if not terms:
        return context
    if isinstance(context, str):
        context = {"text": context}
    merged: dict[str, Any] = dict(context) if isinstance(context, dict) else {}
    existing = merged.get("terms")
    base = [str(t) for t in existing] if isinstance(existing, list) else []
    merged["terms"] = normalize_terms([*base, *terms])
    return merged


async def cleanup_dictation(
    *,
    text: str,
    tenant_id: str,
    user_id: str,
    workspace_id: str | None,
    transcribe_task_uid: str | None = None,
    mode: str = "speed",
) -> PrompticTask:
    """Run the ``cleanup`` prompt synchronously with the user's vocabulary."""
    # Strip trailing transcription artifacts such as end tokens
    import re
    cleaned_input = re.sub(r'(?i)\b(?:end|<end>|\[end\])\b[.\s]*$', '', text).strip()
    if not cleaned_input:
        cleaned_input = text

    terms = await get_vocabulary_terms(tenant_id=tenant_id, user_id=user_id)
    input_variables: dict[str, object] = {
        "content": cleaned_input,
        # PromptEngine stringifies lists as JSON, so pass a ready bullet list.
        "terms": "\n".join(f"- {term}" for term in terms),
        "language": "Persian",
    }
    idempotency_key = hashlib.sha256(
        f"{CLEANUP_PROMPT}:{user_id}:{mode}:{text}:{','.join(terms)}".encode()
    ).hexdigest()

    prompt_name = "cleanup_accuracy" if mode == "accuracy" else CLEANUP_PROMPT
    task = await PrompticTask.create_item({
        "prompt_name": prompt_name,
        "input_variables": input_variables,
        "idempotency_key": idempotency_key,
        "tenant_id": tenant_id,
        "user_id": user_id,
        "workspace_id": workspace_id,
        "meta_data": {
            "source": "dictation",
            "client": "qalam",
            "mode": mode,
            "transcribe_task_uid": transcribe_task_uid,
        },
    })
    task.task_status = TaskStatusEnum.processing
    await promptic_services.process_promptic(task, sync=True)
    return task


async def record_feedback(
    *,
    uid: str,
    tenant_id: str,
    user_id: str,
    rating: str,
    note: str | None,
) -> PrompticTask:
    """Attach a good/bad rating to a dictation cleanup task."""
    task = await PrompticTask.get_item(uid, tenant_id=tenant_id, user_id=user_id)
    if task is None or (task.meta_data or {}).get("source") != "dictation":
        raise NotFoundError()
    meta = dict(task.meta_data or {})
    meta["feedback"] = {
        "rating": rating,
        "note": note,
        "at": datetime.now(UTC).isoformat(),
    }
    task.meta_data = meta
    await task.save()
    logger.info("dictation.feedback task=%s rating=%s", uid, rating)
    return task

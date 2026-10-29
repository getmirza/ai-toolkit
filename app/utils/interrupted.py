"""
At startup, close in-process tasks that the previous process left running.

Prompt, webpage, YouTube and web-search tasks run inside the ai-toolkit
process. A restart (deploy, crash) kills them, and their rows stay
``processing`` forever: the caller waits for a webhook that never comes.
They are not resumed (a half-run prompt may have spent money; the caller
decides), but ended with ``interrupted_by_restart`` and the normal error
webhook, so the bot's one automatic retry runs them again. OCR has its own
page-checkpointed resume (``resume_stuck_ocr_tasks``); transcription jobs
live at the provider and are reconciled separately. Grace-tier tasks belong
to the free-fallback queue, which recovers them itself.
"""

from __future__ import annotations

import logging

from fastapi_mongo_base.tasks import TaskStatusEnum

logger = logging.getLogger(__name__)
REPORT = "interrupted_by_restart"


def _models() -> list[type]:
    from apps.language.promptic.models import PrompticTask
    from apps.webpage.models import WebpageTask
    from apps.websearch.models import WebSearchTask
    from apps.youtube.models import YoutubeTranscriptTask

    return [PrompticTask, WebpageTask, WebSearchTask, YoutubeTranscriptTask]


async def fail_interrupted_tasks() -> int:
    """End orphaned in-process tasks with an error webhook; return how many."""
    ended = 0
    for model in _models():
        rows = await model.find({
            "task_status": TaskStatusEnum.processing.value,
            "is_free_fallback": {"$ne": True},
        }).to_list()
        for task in rows:
            try:
                task.task_status = TaskStatusEnum.error
                await task.save_report(REPORT)
                ended += 1
                logger.warning(
                    "Ended %s %s: interrupted by restart", model.__name__, task.uid
                )
            except Exception:
                logger.exception("Could not end interrupted task %s", task.uid)
    return ended

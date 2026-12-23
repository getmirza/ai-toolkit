"""
Free / grace tier policy: when unfunded work may run on a free engine.

Source: docs/SPEC_FREE_FALLBACK.md (Mirza parent repo). A user with no
credit is never blocked with 402; their task is marked grace-tier and runs
on a zero-cost engine through a bounded queue instead.
"""

from enum import StrEnum
from typing import Literal

from pydantic import BaseModel

from server.config import Settings

FREE_FALLBACK_TIER = "grace"
FREE_FALLBACK_NOTICE = (
    "اعتبار شما به پایان رسیده است؛ درخواست شما در صف پردازش رایگان قرار گرفت"
    " و ممکن است با تأخیر و کیفیت پایه پاسخ داده شود."
    " برای استفاده از مدل اصلی، حسابتان را شارژ کنید."
)

FallbackState = Literal[
    "queued",
    "processing",
    "completed",
    "failed",
    # Opt-in callers: waiting for the user's choice (nothing processed yet).
    "needs_choice",
    # A tap won the claim and is being applied (free route being queued).
    "choosing",
    # The user declined the free tier; the task ended without processing.
    "declined",
]
PENDING_STATES: tuple[FallbackState, ...] = ("queued", "processing")
# Parked tasks: no result will come from them on their own (see content_cache).
PARKED_FALLBACK_STATES: frozenset[str] = frozenset({
    "needs_choice",
    "choosing",
    "declined",
})
FreeChoice = Literal["free", "decline"]


class Capability(StrEnum):
    """Services that have a free fallback engine."""

    chat = "chat"
    tts = "tts"
    stt = "stt"
    ocr = "ocr"
    text = "text"


class FreeFallbackFieldsMixin(BaseModel):
    """Task fields that expose grace-tier routing in the status response."""

    is_free_fallback: bool = False
    fallback_tier: str | None = None
    fallback_state: FallbackState | None = None
    fallback_notice: str | None = None
    # Set at creation for API-key callers that must get 402, never the free tier.
    fallback_denied: bool = False


def _engine_configured(capability: Capability) -> bool:
    """Return True when the free engine for ``capability`` can run."""
    if capability is Capability.chat:
        return bool(Settings.openrouter_api_key)
    if capability is Capability.tts:
        return bool(Settings.free_tts_base_url)
    if capability is Capability.stt:
        return bool(Settings.free_stt_base_url)
    if capability is Capability.text:
        return bool(Settings.free_text_models)
    return True  # OCR runs on the in-process PaddleOCR engine.


def is_enabled(capability: Capability) -> bool:
    """Return True when unfunded ``capability`` work should fall back."""
    if not Settings.free_fallback_enabled:
        return False
    enabled = {name.strip() for name in Settings.free_fallback_capabilities.split(",")}
    return capability.value in enabled and _engine_configured(capability)


# Owner directive (2026-10-08): one grace-tier task per workspace is in the
# shared free queue or running at a time; further tasks wait in line (FIFO)
# instead of failing with free_queue_full. The Redis slot is a single key,
# so this value documents the rule and is not configurable.
FREE_FALLBACK_MAX_PENDING_PER_WORKSPACE = 1
MAX_WORKERS_CEILING = 5


def max_workers() -> int:
    """Concurrent free jobs on this server, clamped to 1..MAX_WORKERS_CEILING."""
    return min(MAX_WORKERS_CEILING, max(1, Settings.free_fallback_max_workers))


def queued_stt_slots() -> int:
    """
    Return how many queued speech jobs may run at once.

    The local engine's capacity minus the part kept free for fast work, so a
    busy queue never makes a paying or standard-tier request wait. At least 1,
    so the queue always moves.
    """
    return max(1, Settings.local_stt_capacity - Settings.local_stt_reserved_fast)


def admission_scope(*, workspace_id: str | None, user_id: str) -> str:
    """
    Return the fair-use scope of a task: its workspace, else its user.

    The prefix keeps a workspace id and a user id with the same value apart.
    """
    if workspace_id:
        return f"workspace:{workspace_id}"
    return f"user:{user_id}"


def backlog_alerts(*, queue_depth: int, scope_waiting: int) -> list[str]:
    """
    Name the backlog thresholds that a new admission has reached.

    Args:
        queue_depth: Jobs in the shared free queue (one per active scope).
        scope_waiting: Jobs of this scope waiting behind its active job.

    Returns:
        Alert names to log as warnings; empty when the queue is healthy.
    """
    alerts = []
    if queue_depth >= Settings.free_fallback_queue_depth_warn:
        alerts.append("queue_depth_spike")
    if scope_waiting >= Settings.free_fallback_scope_backlog_warn:
        alerts.append("scope_backlog_spike")
    return alerts

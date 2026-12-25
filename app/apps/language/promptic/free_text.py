"""
Free text fallback: translation and notes for users without credit.

The same prompt runs on zero-priced models only (never the prompt's paid
chain), and nothing is metered. Source: owner request, 2026-12-23.
"""

from typing import TYPE_CHECKING

from server.config import Settings
from utils.free_fallback import (
    FREE_FALLBACK_NOTICE,
    FREE_FALLBACK_TIER,
    Capability,
)
from utils.free_fallback.routing import is_offered

if TYPE_CHECKING:
    from .models import PrompticTask

# Without credit, a client that asks its user first gets this instead of a run.
FREE_AVAILABLE_ERROR = "insufficient_quota:free_available"

# Actions a user asks for. Automatic passes (titles, keyboard cleanup) stay paid.
FREE_TEXT_PROMPTS = frozenset({
    "translate",
    "format_notes",
    "summarize",
    "minutes",
    "outline",
    "quiz",
})


def is_allowed(task: "PrompticTask") -> bool:
    """Tell whether this task may run on the free models."""
    return task.prompt_name in FREE_TEXT_PROMPTS and is_offered(task, Capability.text)


def free_config(model_cfg: dict) -> dict:
    """Return the prompt's config pinned to the free models, with no paid pass."""
    models = list(Settings.free_text_models)
    return {**model_cfg, "model": models[0], "models": models, "meaning_review": None}


def mark(task: "PrompticTask") -> None:
    """Flag the result as free, so clients say so and offer a top-up."""
    task.is_free_fallback = True
    task.fallback_tier = FREE_FALLBACK_TIER
    task.fallback_state = "completed"
    task.fallback_notice = FREE_FALLBACK_NOTICE

"""Plan provider recovery for social-media acquisition failures."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass

from server.config import Settings
from utils.integrations.openrouter import (
    OpenRouterConfigurationError,
    OpenRouterError,
    complete_chat_json,
)

logger = logging.getLogger(__name__)
_PROVIDERS = ("cobalt", "yt-dlp")


@dataclass(frozen=True, slots=True)
class RecoveryPlan:
    """Constrained execution plan returned by the recovery agent."""

    providers: tuple[str, ...]
    reason: str


def _default_plan() -> RecoveryPlan:
    return RecoveryPlan(providers=("yt-dlp",), reason="try_alternate_downloader")


def _parse_plan(response: dict) -> RecoveryPlan:
    content = response["choices"][0]["message"]["content"]
    data = json.loads(content)
    providers = tuple(
        provider for provider in data.get("providers", []) if provider in _PROVIDERS
    )
    return RecoveryPlan(
        providers=providers or _default_plan().providers,
        reason=str(data.get("reason") or "provider_recovery"),
    )


async def create_recovery_plan(url: str, failure: str) -> RecoveryPlan:
    """Ask the recovery agent for a safe provider order after a failure."""
    if not Settings.openai_api_key:
        return _default_plan()
    try:
        response = await complete_chat_json(
            {
                "model": Settings.default_model,
                "messages": [
                    {
                        "role": "system",
                        "content": (
                            "Create a minimal recovery plan for public social video "
                            "audio acquisition. Return JSON with providers, an "
                            "array containing only cobalt or yt-dlp, and reason."
                        ),
                    },
                    {
                        "role": "user",
                        "content": json.dumps({"url": url, "failure": failure}),
                    },
                ],
                "response_format": {"type": "json_object"},
            }
        )
        return _parse_plan(response)
    except (
        OpenRouterConfigurationError,
        OpenRouterError,
        KeyError,
        TypeError,
        json.JSONDecodeError,
    ) as exc:
        logger.warning("Recovery agent unavailable; using deterministic plan: %s", exc)
        return _default_plan()

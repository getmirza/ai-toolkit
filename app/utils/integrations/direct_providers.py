"""
OpenAI-compatible providers a prompt chain can call without Omniroute.

A chain entry ``direct:<provider>/<model>`` (``direct:gemini/gemini-3.8-flash``,
``direct:openrouter/openrouter/free``) goes straight to that provider with
its own API key, so prompts keep working while Omniroute is down. A provider
whose key is not configured is skipped (docs/per-prompt-model-chains.md).
"""

import logging
import os
from dataclasses import dataclass
from typing import Final

from server.config import Settings

logger = logging.getLogger(__name__)

DIRECT_PREFIX: Final = "direct:"


@dataclass(frozen=True, slots=True)
class DirectProvider:
    """One OpenAI-compatible endpoint and where its key comes from."""

    name: str
    base_url: str
    # Settings attribute that holds the key, and the env var that sets it.
    key_setting: str
    key_env: str

    @property
    def url(self) -> str:
        """The chat/completions URL (DIRECT_<NAME>_BASE_URL overrides)."""
        override = os.getenv(f"DIRECT_{self.name.upper()}_BASE_URL")
        base = override or self.base_url
        if not override and self.name == "openrouter":
            base = Settings.openrouter_base_url  # OPENROUTER_BASE_URL
        return f"{base.rstrip('/')}/chat/completions"

    def api_key(self) -> str | None:
        """Return the configured key, or None."""
        value = getattr(Settings, self.key_setting, None)
        return value if isinstance(value, str) and value else None


PROVIDERS: Final[dict[str, DirectProvider]] = {
    provider.name: provider
    for provider in (
        DirectProvider(
            "openrouter",
            "https://openrouter.ai/api/v1",
            "openrouter_api_key",
            "OPENROUTER_API_KEY",
        ),
        DirectProvider(
            "openai",
            "https://api.openai.com/v1",
            "openai_direct_api_key",
            "OPENAI_DIRECT_API_KEY",
        ),
        DirectProvider(
            "gemini",
            "https://generativelanguage.googleapis.com/v1beta/openai",
            "gemini_api_key",
            "GEMINI_API_KEY",
        ),
        DirectProvider(
            "groq", "https://api.groq.com/openai/v1", "groq_api_key", "GROQ_API_KEY"
        ),
        DirectProvider(
            "cerebras",
            "https://api.cerebras.ai/v1",
            "cerebras_api_key",
            "CEREBRAS_API_KEY",
        ),
        DirectProvider(
            "mistral", "https://api.mistral.ai/v1", "mistral_api_key", "MISTRAL_API_KEY"
        ),
        DirectProvider(
            "deepseek",
            "https://api.deepseek.com/v1",
            "deepseek_api_key",
            "DEEPSEEK_API_KEY",
        ),
    )
}

_warned_missing: set[str] = set()


@dataclass(frozen=True, slots=True)
class DirectTarget:
    """Where one direct chain entry is sent."""

    provider: DirectProvider
    model: str  # the provider's own model id
    url: str
    headers: dict[str, str]


def is_direct(entry: object) -> bool:
    """Return True for a ``direct:<provider>/<model>`` chain entry."""
    return isinstance(entry, str) and entry.startswith(DIRECT_PREFIX)


def split_direct(entry: str) -> tuple[str, str]:
    """Return ``(provider, model)`` of a direct entry ("" when malformed)."""
    rest = entry.removeprefix(DIRECT_PREFIX)
    provider, _, model = rest.partition("/")
    return provider, model


def direct_target(entry: str) -> DirectTarget | None:
    """
    Return where a direct entry goes, or None when it cannot be used.

    None for an unknown provider, an empty model or a missing key; a
    missing key is logged once per provider, not on every call.
    """
    name, model = split_direct(entry)
    provider = PROVIDERS.get(name)
    if provider is None or not model:
        return None
    key = provider.api_key()
    if key is None:
        if name not in _warned_missing:
            _warned_missing.add(name)
            logger.warning(
                "llm.direct.no_key provider=%s env=%s action=skip",
                name,
                provider.key_env,
            )
        return None
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}
    if name == "openrouter":
        headers |= {"HTTP-Referer": "https://getmirza.ir", "X-Title": "Mirza"}
    return DirectTarget(
        provider=provider, model=model, url=provider.url, headers=headers
    )

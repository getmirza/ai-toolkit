"""
OpenAI-compatible providers a prompt chain can call without Omniroute.

A chain entry ``direct:<provider>/<model>`` (``direct:gemini/gemini-3.8-flash``,
``direct:openrouter/openrouter/free``) goes straight to that provider with
its own API key, so prompts keep working while Omniroute is down. A provider
whose key is not configured is skipped (docs/per-prompt-model-chains.md).
"""

import logging
import os
import re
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


# OpenAI reasoning models (GPT-5/6 families, o-series) reject ``max_tokens``
# ("Use 'max_completion_tokens' instead") and any temperature but the
# default 1 (verified live against the OpenAI API, 2026-10-24).
_GROQ_QWEN = re.compile(r"^qwen/qwen3")
_GROQ_GPT_OSS = re.compile(r"^openai/gpt-oss-")
_OPENAI_REASONING = re.compile(r"^(?:gpt-5|gpt-6|o\d)")
# Of those, only the GPT-6 family takes reasoning_effort "none"; GPT-5 and
# the o-series answer 400 to it.
_OPENAI_REASONING_OFF = re.compile(r"^gpt-6")
# A reasoning model spends tokens thinking before it writes; a title's 80
# would leave nothing for the answer.
MIN_REASONING_COMPLETION_TOKENS: Final = 2048
# Providers that report usage in a stream only when asked.
_STREAM_USAGE_OPTION: Final = frozenset({"openai", "openrouter"})


def _groq_effort(request: dict, provider: str, model: str, effort: object) -> None:
    """Keep a caller's reasoning effort for Groq gpt-oss ("none" as "low")."""
    if provider == "groq" and effort and _GROQ_GPT_OSS.match(model):
        # gpt-oss always reasons; "low" is its least (the keyboard's cleanup,
        # lab/cleanup-speed/RESULTS-2026-12-01.md round 2).
        request["reasoning_effort"] = "low" if effort in {"none", "minimal"} else effort


def adapt_request(provider: str, model: str, body: dict, *, stream: bool) -> dict:
    """
    Return the chat request ``body`` as ``provider`` accepts it.

    - openai: ``max_tokens`` becomes ``max_completion_tokens``; reasoning
      models also drop a non-default temperature and get at least
      MIN_REASONING_COMPLETION_TOKENS; with tools they get
      ``reasoning_effort: none`` unless the caller set one.
    - streams to openai/openrouter ask for usage (``stream_options``).
    - groq qwen3: ``reasoning_effort: none`` (thinking off).
    - groq gpt-oss: a caller's ``reasoning_effort`` is kept, "none" as "low".
    - gemini, groq, openrouter, cerebras, mistral, deepseek: accepted as
      sent (OpenAI-compatible ``max_tokens``, ``temperature``,
      ``response_format``).
    """
    request = {**body, "model": model}
    effort = request.get("reasoning_effort")
    if provider != "openai":
        # OpenAI's values ("none") are not portable: Gemini 3.5 answers 400.
        request.pop("reasoning_effort", None)
    _groq_effort(request, provider, model, effort)
    if provider == "groq" and _GROQ_QWEN.match(model):
        # Qwen3 thinks by default; "none" is what the speed bench used (0.18 s).
        request["reasoning_effort"] = "none"
    if provider == "openai":
        max_tokens = request.pop("max_tokens", None)
        if _OPENAI_REASONING.match(model):
            if request.get("temperature") not in {None, 1}:
                request.pop("temperature")
            if isinstance(max_tokens, int) and not isinstance(max_tokens, bool):
                max_tokens = max(max_tokens, MIN_REASONING_COMPLETION_TOKENS)
            if request.get("tools") and _OPENAI_REASONING_OFF.match(model):
                # Chat completions refuse function tools with reasoning on
                # (400, live 2026-11-01 with the web_search tool).
                request.setdefault("reasoning_effort", "none")
        if max_tokens is not None:
            request.setdefault("max_completion_tokens", max_tokens)
    if stream and provider in _STREAM_USAGE_OPTION:
        request["stream_options"] = {"include_usage": True}
    return request

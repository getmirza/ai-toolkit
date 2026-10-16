"""
Free chat fallback: OpenRouter ``:free`` model for unfunded users.

Chat is request/response, so it is not queued: the reply comes from a
remote free model (no local CPU), called directly on OpenRouter with
polite backoff on HTTP 429. Grace-tier replies are not metered.
"""

import asyncio
import logging

import httpx

from server.config import Settings
from utils.billing import finance
from utils.free_fallback import (
    FREE_FALLBACK_NOTICE,
    FREE_FALLBACK_TIER,
    Capability,
    is_enabled,
)
from utils.integrations import openrouter as openrouter_client

from .models import ChatMessage, ChatThread

logger = logging.getLogger(__name__)

MAX_RETRY_DELAY_SECONDS = 10.0


def retry_delay(resp: httpx.Response, attempt: int) -> float:
    """Seconds to wait before retrying a 429: Retry-After, else 1, 2, 4..."""
    try:
        delay = float(resp.headers.get("retry-after", ""))
    except ValueError:
        delay = float(2**attempt)
    return min(MAX_RETRY_DELAY_SECONDS, max(0.0, delay))


class FreeChatEngine:
    """OpenRouter client pinned to the configured free model."""

    def __init__(
        self, *, base_url: str, api_key: str, model: str, max_retries: int
    ) -> None:
        """Bind the engine to OpenRouter credentials and the free model."""
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.max_retries = max_retries

    async def complete(self, messages: list[dict[str, str]]) -> dict:
        """Return the chat completion JSON, retrying politely on 429."""
        payload = {"model": self.model, "messages": messages, "temperature": 0.7}
        headers = {"Authorization": f"Bearer {self.api_key}"}
        url = f"{self.base_url}/chat/completions"
        async with httpx.AsyncClient(timeout=120.0) as client:
            resp = await client.post(url, json=payload, headers=headers)
            for attempt in range(self.max_retries):
                if resp.status_code != 429:
                    break
                await asyncio.sleep(retry_delay(resp, attempt))
                resp = await client.post(url, json=payload, headers=headers)
        resp.raise_for_status()
        return resp.json()


def get_engine() -> FreeChatEngine:
    """Build the engine from settings (policy guarantees the key is set)."""
    return FreeChatEngine(
        base_url=Settings.openrouter_base_url,
        api_key=Settings.openrouter_api_key or "",
        model=Settings.free_chat_model,
        max_retries=Settings.free_chat_max_retries,
    )


async def should_fallback(
    user_id: str, estimated: float, *, workspace_id: str | None
) -> bool:
    """Return True when chat fallback is on and the payer cannot cover the cost."""
    if not is_enabled(Capability.chat):
        return False
    quota = await finance.check_quota(
        user_id, estimated, raise_exception=False, workspace_id=workspace_id
    )
    return quota < estimated


async def complete_free_reply(
    *, thread: ChatThread, user_id: str, msgs: list[dict[str, str]]
) -> ChatMessage:
    """Answer with the free model and persist the grace-tier reply."""
    engine = get_engine()
    raw_json = await engine.complete(msgs)
    choices = raw_json.get("choices") or []
    content = ""
    if choices:
        content = (choices[0].get("message") or {}).get("content") or ""
    provider_meta = openrouter_client.extract_provider_meta(
        raw_json, provider="openrouter"
    )
    logger.info("free_fallback.chat_reply thread=%s model=%s", thread.uid, engine.model)
    return await ChatMessage.create_item({
        "thread_uid": thread.uid,
        "user_id": user_id,
        "role": "assistant",
        "content": content.strip(),
        "completion_extra": {
            "provider_meta": provider_meta,
            "usage_amount": 0.0,
            "usage_id": None,
            "free_fallback": {
                "tier": FREE_FALLBACK_TIER,
                "notice": FREE_FALLBACK_NOTICE,
            },
        },
    })

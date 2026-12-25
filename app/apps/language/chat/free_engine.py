"""
Free chat fallback: zero-priced models for unfunded users.

Chat is request/response, so it is not queued: the reply comes from the
same free model chain as the free text work. Grace-tier replies are not
metered.
"""

import logging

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

# The bot waits 120 s for a chat reply; give up well before that.
DEADLINE_SECONDS = 60


async def complete(messages: list[dict[str, str]]) -> dict:
    """Return a chat completion from the free models only, never a paid one."""
    models = tuple(Settings.free_text_models)
    return await openrouter_client.complete_chat_json(
        {"model": models[0], "messages": messages, "temperature": 0.7},
        fallback_models=openrouter_client.ModelChain(
            models,
            name="free_chat",
            deadline_s=DEADLINE_SECONDS,
            # A hung first model must leave time for the next one.
            attempt_s={"*": 25.0},
        ),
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
    raw_json = await complete(msgs)
    choices = raw_json.get("choices") or []
    content = ""
    if choices:
        content = (choices[0].get("message") or {}).get("content") or ""
    provider_meta = openrouter_client.extract_provider_meta(
        raw_json, provider="openrouter"
    )
    logger.info(
        "free_fallback.chat_reply thread=%s model=%s",
        thread.uid,
        raw_json.get("model"),
    )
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

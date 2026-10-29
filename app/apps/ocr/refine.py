"""Optional context-aware refinement for Document Intelligence OCR output."""

import asyncio
import logging
import time
from pathlib import Path
from typing import Protocol

from apps.language.promptic.engine import PromptEngine
from apps.language.promptic.engine.chunking import split_into_chunks
from apps.language.promptic.services import call_openrouter
from server.config import Settings
from utils.billing import finance
from utils.integrations.openrouter import ModelChain, billed_model

from .schemas import OcrRefineMode

logger = logging.getLogger(__name__)

_BRIEFING_MAX_TOKENS = 1500
_REWRITE_MAX_TOKENS = 12000
_REFINE_PROMPT = "ocr_refine.yaml"
_MAX_CONCURRENT_REWRITES = 8
_MAX_META_BRIEFING_CHARS = 800
_BRIEFING_SYSTEM = """Analyze this OCR markdown excerpt for a later correction pass.
Return a 2-3 sentence topic summary, followed by recurring OCR-sensitive terms.
Write each term on its own line as 'source -> canonical'.
Do not rewrite the document or include content beyond the summary and glossary."""


class _RefineTask(Protocol):
    ocr_refine: OcrRefineMode | str | None


def resolve_ocr_refine(task: _RefineTask) -> bool:
    """Resolve request-level refine mode before the server default."""
    requested = getattr(task, "ocr_refine", None)
    if requested is None or requested == "":
        return bool(Settings.ocr_refine)
    return str(requested) == OcrRefineMode.on.value


def _split_briefing(response: str) -> tuple[str, str]:
    topic_lines: list[str] = []
    glossary_lines: list[str] = []
    for line in response.splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if "->" in stripped:
            glossary_lines.append(stripped)
            continue
        if stripped.rstrip(":").lower() in {"topic", "glossary"}:
            continue
        topic_lines.append(stripped.removeprefix("Topic:").strip())
    briefing = " ".join(topic_lines)[:_MAX_META_BRIEFING_CHARS]
    return briefing, "\n".join(glossary_lines)


def _refine_prompt_path() -> Path:
    return Settings.prompts_dir / _REFINE_PROMPT


def refine_model_chain() -> ModelChain:
    """
    Return the model chain of ``ocr_refine.yaml`` (its ``models:`` list).

    The prompt file is the only source: OCR_REFINE_MODEL is no longer read,
    so refine cannot drift to a model (or combo) the file does not list.
    """
    model_cfg = PromptEngine().load_model_config(_refine_prompt_path())
    models = model_cfg.get("models") or [model_cfg.get("model")]
    return ModelChain(
        tuple(models),
        name="ocr_refine",
        deadline_s=Settings.llm_chain_background_deadline_s,
    )


def _provider_cost(provider_meta: dict[str, object], *, model: str) -> float:
    usage = provider_meta.get("usage")
    raw_cost = provider_meta.get("raw_cost")
    accepted_raw_cost = raw_cost if isinstance(raw_cost, (int, float, str)) else None
    return finance.estimate_text_cost(
        model=billed_model(provider_meta, model),
        usage=usage if isinstance(usage, dict) else None,
        raw_cost=accepted_raw_cost,
    )


async def _call_with_meta(
    system: str,
    user: str,
    *,
    max_tokens: int,
    chain: ModelChain,
) -> tuple[str, dict[str, object]]:
    result = await call_openrouter(
        system,
        user,
        model=chain.current,
        max_tokens=max_tokens,
        temperature=0.1,
        fallback_models=chain,
        return_meta=True,
    )
    if isinstance(result, tuple):
        return result
    return result, {}


async def refine_ocr_markdown(
    markdown: str,
    *,
    instruction: str | None = None,
    user_id: str,
    workspace_id: str | None,
    task_uid: str,
) -> tuple[str, dict]:
    """Refine OCR Markdown in chunks while failing open to the original text."""
    started = time.perf_counter()
    instruction_applied = bool(instruction)
    base_meta: dict[str, object] = {
        "enabled": True,
        "model": None,
        "instruction_applied": instruction_applied,
    }
    try:
        # One chain for the briefing and every chunk: the briefing runs
        # first, so the chunks start at the model that served it.
        chain = refine_model_chain()
        primary = chain.current
        base_meta["model"] = primary
        base_meta["models"] = list(chain.models)
        briefing_response, briefing_provider_meta = await _call_with_meta(
            _BRIEFING_SYSTEM,
            markdown[: Settings.ocr_refine_briefing_max_chars],
            max_tokens=_BRIEFING_MAX_TOKENS,
            chain=chain,
        )
        briefing, glossary = _split_briefing(briefing_response)

        approximate_tokens = int(len(markdown) / 4) * 2
        approximate_tokens = int(approximate_tokens * 1.2)
        estimated = finance.estimate_text_cost(
            model=primary,
            usage={"total_tokens": approximate_tokens},
        )
        quota = await finance.check_quota(
            user_id,
            estimated,
            raise_exception=False,
            workspace_id=workspace_id,
        )
        if quota < estimated:
            return markdown, {
                **base_meta,
                "skipped": "insufficient_quota",
                "duration_ms": int((time.perf_counter() - started) * 1000),
            }

        chunks = split_into_chunks(markdown, Settings.ocr_refine_chunk_max_chars)
        semaphore = asyncio.Semaphore(_MAX_CONCURRENT_REWRITES)

        async def _rewrite(chunk: str) -> tuple[str, dict[str, object]]:
            async with semaphore:
                system, user, _response_format = PromptEngine().generate(
                    _refine_prompt_path(),
                    {
                        "content": chunk,
                        "briefing": briefing,
                        "glossary": glossary,
                        "instruction": instruction or "",
                    },
                )
                return await _call_with_meta(
                    system,
                    user,
                    max_tokens=_REWRITE_MAX_TOKENS,
                    chain=chain,
                )

        rewritten = await asyncio.gather(*(_rewrite(chunk) for chunk in chunks))
        text = "\n\n".join(chunk_text for chunk_text, _meta in rewritten)
        provider_metas = [briefing_provider_meta, *(meta for _text, meta in rewritten)]
        actual_amount = sum(
            _provider_cost(meta, model=primary) for meta in provider_metas
        )
        amount = actual_amount if actual_amount > 0 else estimated
        try:
            metered = await finance.meter_cost(
                user_id,
                amount,
                meta_data={
                    "service": "ocr_refine",
                    "task_uid": task_uid,
                    "model": chain.current,
                    "chunk_count": len(chunks),
                    "instruction_applied": instruction_applied,
                },
                workspace_id=workspace_id,
            )
        except Exception:
            logger.exception(
                "task.ocr_refine.meter_failed task_uid=%s",
                task_uid,
            )
            metered = None

        return text, {
            **base_meta,
            "served_model": chain.current,
            "chunk_count": len(chunks),
            "briefing": briefing,
            "duration_ms": int((time.perf_counter() - started) * 1000),
            "usage_amount": float(metered.amount) if metered else amount,
        }
    except Exception as exc:
        return markdown, {
            **base_meta,
            "error": type(exc).__name__,
            "duration_ms": int((time.perf_counter() - started) * 1000),
        }

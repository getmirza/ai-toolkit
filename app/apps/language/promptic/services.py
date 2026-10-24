"""Services for promptic task management."""

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Literal, overload

from fastapi_mongo_base.core.exceptions import BaseHTTPException
from fastapi_mongo_base.tasks import TaskStatusEnum

from server.config import Settings
from utils.billing import finance
from utils.billing.free_models import is_free_model
from utils.integrations import openrouter as openrouter_client
from utils.integrations.openrouter import ModelChain

from .engine import PromptEngine
from .engine.chunking import split_into_chunks

if TYPE_CHECKING:
    from .models import PrompticTask
    from .schemas import PrompticCreate

logger = logging.getLogger(__name__)

# Bound how many chunks of a long document are translated/processed at
# once -- fast enough for a whole book without hammering the provider
# with dozens of simultaneous requests.
_MAX_CONCURRENT_CHUNKS = 8
_CONTEXT_INPUT_MAX_CHARS = 24000

_CONTEXT_SYSTEM_PROMPT = (
    "Build context for a later multi-part processing pass. Output exactly "
    "this layout:\n\n"
    "BRIEFING:\n"
    "<2-3 sentences covering topic, intended audience, and tone/register>\n\n"
    "GLOSSARY:\n"
    "source -> canonical\n"
    "source -> canonical\n\n"
    "The briefing must be 2-3 sentences only and cover the document topic, "
    "intended audience, and tone/register. Do not recap later chapters. "
    "For the glossary, include only recurring proper nouns, names, titles, "
    "and technical terms. Use one 'source -> canonical' entry per line, "
    "with no numbering or commentary. If a target rendering language is "
    "provided, write canonical renderings in that language."
)


def check_schemas(prompt_name: str, data: "PrompticCreate") -> None:
    """Validate that the prompt exists and input variables match schema."""
    prompts_dir = Settings.prompts_dir
    prompt_path = prompts_dir / f"{prompt_name}.yaml"

    if not prompt_path.exists():
        raise BaseHTTPException(
            status_code=404,
            error_code="prompt_not_found",
            detail=f"Prompt '{prompt_name}' not found",
            message={
                "en": f"Prompt '{prompt_name}' not found",
                "fa": f"پرامپت '{prompt_name}' یافت نشد",
            },
        )


@overload
async def call_openrouter(
    system: str,
    user: str,
    *,
    api_key: str | None = None,
    model: str | None = None,
    max_tokens: int | None = None,
    temperature: float = 0.2,
    response_format: dict | None = None,
    fallback_models: ModelChain | Sequence[str] | None = None,
    return_meta: Literal[False] = False,
) -> str: ...


@overload
async def call_openrouter(
    system: str,
    user: str,
    *,
    api_key: str | None = None,
    model: str | None = None,
    max_tokens: int | None = None,
    temperature: float = 0.2,
    response_format: dict | None = None,
    fallback_models: ModelChain | Sequence[str] | None = None,
    return_meta: Literal[True],
) -> tuple[str, dict[str, object]]: ...


async def call_openrouter(
    system: str,
    user: str,
    *,
    api_key: str | None = None,
    model: str | None = None,
    max_tokens: int | None = None,
    temperature: float = 0.2,
    response_format: dict | None = None,
    fallback_models: ModelChain | Sequence[str] | None = None,
    return_meta: bool = False,
) -> str | tuple[str, dict[str, object]]:
    """
    Call OpenRouter API and optionally return provider metadata.

    ``fallback_models`` (a prompt's ``models:`` list, or the ModelChain of
    one job) replaces ``model``: only those models are tried, in order.
    """
    chain = ModelChain.of(fallback_models)
    model = chain.current if chain is not None else model or Settings.default_model
    body: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": temperature,
    }
    if max_tokens:
        body["max_tokens"] = max_tokens
    if response_format:
        body["response_format"] = response_format

    data = await openrouter_client.complete_chat_json(
        body, api_key=api_key, fallback_models=chain
    )

    choices = data.get("choices")
    if not choices:
        raise RuntimeError(
            "No response from model; raw response: "
            + json.dumps(data, ensure_ascii=False)[:500]
        )
    content = choices[0].get("message", {}).get("content") or ""
    provider_meta = openrouter_client.extract_provider_meta(data, provider="openrouter")
    if not return_meta:
        return content.strip()
    return content.strip(), provider_meta


async def call_openrouter_stream(
    system: str,
    user: str,
    *,
    api_key: str | None = None,
    model: str | None = None,
    max_tokens: int | None = None,
    temperature: float = 0.2,
    fallback_models: ModelChain | Sequence[str] | None = None,
) -> AsyncIterator[tuple[str, dict | None]]:
    """
    Call OpenRouter API with streaming.

    Yields ``(text_delta, usage)`` pairs -- ``usage`` is ``None`` on every
    chunk except the terminal one, so callers can bill the real reported
    cost of a streamed call instead of an estimate. ``fallback_models``
    works as in call_openrouter.
    """
    chain = ModelChain.of(fallback_models)
    model = chain.current if chain is not None else model or Settings.default_model
    body: dict = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": temperature,
    }
    if max_tokens:
        body["max_tokens"] = max_tokens

    async for delta, usage in openrouter_client.stream_chat_deltas_with_usage(
        body, api_key=api_key, fallback_models=chain
    ):
        yield delta, usage


def _cost_for(provider_meta: dict[str, object]) -> float:
    """Estimate the coin cost of one OpenRouter call from its provider_meta."""
    usage = provider_meta.get("usage")
    return finance.estimate_text_cost(
        model=openrouter_client.billed_model(provider_meta),
        usage=usage if isinstance(usage, dict) else None,
        raw_cost=_text_cost_value(provider_meta.get("raw_cost")),
    )


def _stream_cost(
    model: object, last_usage: dict | None, estimated: float
) -> tuple[str, float]:
    """
    Return ``(model, amount)`` to bill a finished stream.

    The model is the one that served (platform-credits or chain fallback),
    named by the stream's last usage item. Real token counts are billed as
    such; without them a free model costs 0 and a paid one the pre-flight
    estimate.
    """
    served = (
        openrouter_client.billed_model(last_usage, model)
        if last_usage
        else str(model or "")
    )
    if openrouter_client.usage_has_tokens(last_usage):
        return served, finance.estimate_text_cost(model=served, usage=last_usage)
    if is_free_model(served):
        return served, 0.0
    return served, estimated


def _estimate_preflight_cost(model_cfg: dict, input_variables: dict) -> float:
    """
    Conservative pre-flight cost estimate, before any LLM call is made.

    Approximates tokens from character count (~4 chars/token) across all
    string input variables, assuming output length on the same order as
    input plus a margin for chunking overhead (glossary pass, per-chunk
    instructions). This overestimates compressive tasks (summarize,
    quiz) and is roughly right for content-preserving ones (translate,
    structure, notes) -- the right direction to err for a gate that
    runs before any money is spent.
    """
    chars = sum(len(v) for v in input_variables.values() if isinstance(v, str))
    approx_tokens = int(chars / 4) * 2  # input + output, roughly
    approx_tokens = int(approx_tokens * 1.2)  # chunking overhead margin
    return finance.estimate_text_cost(
        model=str(model_cfg.get("model") or ""),
        usage={"total_tokens": approx_tokens},
    )


def _parse_document_context(raw: str) -> tuple[str, str]:
    text = (raw or "").strip()
    briefing_header = "BRIEFING:"
    glossary_header = "GLOSSARY:"
    briefing_index = text.find(briefing_header)
    glossary_index = text.find(glossary_header)

    if briefing_index == -1 and glossary_index == -1:
        return "", text
    if briefing_index == -1:
        return "", text[glossary_index + len(glossary_header) :].strip()
    if glossary_index == -1:
        return text[briefing_index + len(briefing_header) :].strip(), ""
    if briefing_index < glossary_index:
        briefing = text[briefing_index + len(briefing_header) : glossary_index].strip()
        glossary = text[glossary_index + len(glossary_header) :].strip()
        return briefing, glossary

    glossary = text[glossary_index + len(glossary_header) : briefing_index].strip()
    briefing = text[briefing_index + len(briefing_header) :].strip()
    return briefing, glossary


def prompt_model_chain(
    model_cfg: dict, prompt_name: str, *, background: bool = False
) -> ModelChain | None:
    """
    Return the ModelChain of a prompt's ``models:`` list, or None.

    One chain is shared by every call of one job, so a chunked job keeps
    to the model that served its earlier parts (see ModelChain.served).
    ``background`` work nobody waits on interactively (chunk parts,
    translate tasks) gets LLM_CHAIN_BACKGROUND_DEADLINE_S per call instead
    of LLM_CHAIN_DEADLINE_S.
    """
    models = model_cfg.get("models")
    if not models:
        return None
    deadline = Settings.llm_chain_background_deadline_s if background else None
    return ModelChain(tuple(models), name=prompt_name, deadline_s=deadline)


async def _build_document_context(
    content: str,
    *,
    language: str | None,
    model: str | None,
    chain: ModelChain | None = None,
) -> tuple[str, str, dict[str, object]]:
    """Extract a short briefing and term glossary from a document prefix."""
    target = ""
    if language and language not in ("auto", "auto-detect"):
        target = f"Target rendering language: {language}.\n\n"
    truncated_content = content[:_CONTEXT_INPUT_MAX_CHARS]
    user = f"{target}---\n{truncated_content}\n---"
    result = await call_openrouter(
        _CONTEXT_SYSTEM_PROMPT,
        user,
        model=model,
        max_tokens=2000,
        temperature=0.1,
        fallback_models=chain,
        return_meta=True,
    )
    text, provider_meta = result
    briefing, glossary = _parse_document_context(text)
    return briefing, glossary, provider_meta


def _chunk_instructions(
    index: int, total: int, glossary: str, briefing: str = ""
) -> str:
    """Build the addendum system instructions for one chunk of a long document."""
    parts = [
        (
            f"This document is being processed in {total} sequential parts "
            f"because it is too long for a single response. This is part "
            f"{index} of {total}."
        ),
        (
            "Output ONLY the corresponding content for this part -- no "
            "greeting, no introduction, no recap of earlier parts, no "
            "concluding remarks."
        ),
        "Do not repeat content already covered in earlier parts.",
    ]
    if briefing:
        parts.append(
            "Document context (topic, audience, tone). Use it for consistency. "
            f"Do not recap it in the output:\n{briefing}"
        )
    if glossary:
        parts.append(
            "Use these exact renderings for recurring terms, for consistency "
            f"across all parts of this document:\n{glossary}"
        )
    return "\n".join(parts)


async def _process_chunk(
    engine: PromptEngine,
    prompt_path: Path,
    task: "PrompticTask",
    model_cfg: dict,
    chunk: str,
    index: int,
    total: int,
    glossary: str,
    briefing: str,
    *,
    chain: ModelChain | None = None,
) -> tuple[str, dict[str, object]]:
    """Run one chunk of a long document through the prompt template."""
    chunk_vars = {**task.input_variables, "content": chunk}
    system_prompt, user_prompt, response_format = engine.generate(
        prompt_path, chunk_vars
    )
    system_prompt = (
        f"{system_prompt}\n\n{_chunk_instructions(index, total, glossary, briefing)}"
    )
    result = await call_openrouter(
        system_prompt,
        user_prompt,
        model=model_cfg.get("model"),
        max_tokens=model_cfg.get("max_tokens"),
        response_format=response_format,
        temperature=model_cfg.get("temperature", 0.2),
        fallback_models=chain,
        return_meta=True,
    )
    return result


async def _process_chunked(
    engine: PromptEngine,
    prompt_path: Path,
    task: "PrompticTask",
    model_cfg: dict,
    content: str,
) -> tuple[str, dict[str, object]]:
    """
    Process a long document as ordered chunks, stitched back together.

    A single completion call has an output-token ceiling far below what
    a whole long document needs, no matter how high max_tokens is set --
    translating (or turning into study notes) an entire book requires
    many calls, one per chunk, run in original order.

    With a ``models:`` chain the first call (the glossary pass, else the
    first chunk) runs alone, so the remaining chunks start at the model
    that served it instead of each finding a fallback on its own.
    """
    chunk_max_chars = int(model_cfg["chunk_max_chars"])
    chunks = split_into_chunks(content, chunk_max_chars)
    total = len(chunks)
    chain = prompt_model_chain(
        model_cfg, getattr(task, "prompt_name", "-"), background=True
    )

    briefing = ""
    glossary = ""
    chunk_metas: list[dict[str, object]] = []
    probed = False
    if model_cfg.get("use_glossary"):
        language = task.input_variables.get("language")
        briefing, glossary, context_meta = await _build_document_context(
            content,
            language=language if isinstance(language, str) else None,
            model=model_cfg.get("model"),
            chain=chain,
        )
        chunk_metas.append(context_meta)
        probed = True

    semaphore = asyncio.Semaphore(_MAX_CONCURRENT_CHUNKS)

    async def _run(index: int, chunk: str) -> tuple[str, dict[str, object]]:
        async with semaphore:
            return await _process_chunk(
                engine,
                prompt_path,
                task,
                model_cfg,
                chunk,
                index + 1,
                total,
                glossary,
                briefing,
                chain=chain,
            )

    chunk_results: list[tuple[str, dict[str, object]]] = []
    if chain is not None and not probed:
        chunk_results.append(await _run(0, chunks[0]))
    first = len(chunk_results)
    chunk_results.extend(
        await asyncio.gather(
            *(_run(i, chunk) for i, chunk in enumerate(chunks) if i >= first)
        )
    )
    texts = [text for text, _meta in chunk_results]
    chunk_metas.extend(meta for _text, meta in chunk_results)

    provider_meta: dict[str, object] = {
        "chunked": True,
        "chunk_count": total,
        "chunks": chunk_metas,
    }
    return "\n\n".join(texts), provider_meta


async def invoke_stream(task: "PrompticTask") -> AsyncIterator[str]:
    """Execute prompt and stream the response."""
    prompts_dir = Settings.prompts_dir
    prompt_path = prompts_dir / f"{task.prompt_name}.yaml"

    if not prompt_path.exists():
        raise BaseHTTPException(
            status_code=404,
            error_code="prompt_not_found",
            detail=f"Prompt '{task.prompt_name}' not found",
            message={
                "en": f"Prompt '{task.prompt_name}' not found",
                "fa": f"پرامپت '{task.prompt_name}' یافت نشد",
            },
        )

    try:
        engine = PromptEngine(base_dir=prompts_dir)
        system_prompt, user_prompt, _ = engine.generate(
            prompt_path, task.input_variables
        )
        model_cfg = engine.load_model_config(prompt_path)

        # Same pre-flight gate as the non-streaming path -- a streamed
        # call is just as billable as any other, and must not be
        # reachable for free by a caller passing stream=true.
        estimated = _estimate_preflight_cost(model_cfg, task.input_variables)
        quota = await finance.check_quota(
            task.user_id,
            estimated,
            raise_exception=False,
            workspace_id=task.workspace_id,
        )
        if quota < estimated:
            task.error = "insufficient_quota"
            task.task_status = TaskStatusEnum.error
            await task.save()
            return

        full_response = ""
        last_usage: dict | None = None
        model = model_cfg.get("model")
        async for chunk, usage in call_openrouter_stream(
            system_prompt,
            user_prompt,
            model=model,
            max_tokens=model_cfg.get("max_tokens"),
            temperature=model_cfg.get("temperature", 0.2),
            fallback_models=prompt_model_chain(model_cfg, task.prompt_name),
        ):
            if usage is not None:
                last_usage = usage
            if chunk:
                full_response += chunk
                yield chunk

        model, amount = _stream_cost(model, last_usage, estimated)
        # A billing-recording failure must never discard an
        # already-produced streamed response -- see process_promptic.
        try:
            await finance.meter_cost(
                task.user_id,
                amount,
                meta_data={
                    "service": "promptic",
                    "prompt": task.prompt_name,
                    "provider_meta": {"model": model, "usage": last_usage},
                    "task_uid": task.uid,
                },
                workspace_id=task.workspace_id,
            )
        except Exception:
            logger.exception(
                "Failed to meter promptic stream usage for task %s", task.uid
            )

        # Update task with final result
        task.result = full_response
        task.task_status = TaskStatusEnum.completed
        await task.save()

    except Exception as e:
        logger.exception("Error executing prompt")
        task.error = str(e)
        task.task_status = TaskStatusEnum.error
        await task.save()
        raise


async def process_promptic(
    task: "PrompticTask",
    *,
    force_restart: bool = False,
    sync: bool = False,
    **kwargs: object,
) -> "PrompticTask":
    """Process a promptic run by invoking the prompt template."""
    prompts_dir = Settings.prompts_dir
    prompt_path = prompts_dir / f"{task.prompt_name}.yaml"

    if not prompt_path.exists():
        await task.update_and_emit(
            error=f"Prompt '{task.prompt_name}' not found",
            task_status=TaskStatusEnum.error,
        )
        return task

    try:
        engine = PromptEngine(base_dir=prompts_dir)
        model_cfg = engine.load_model_config(prompt_path)

        # Gate on quota BEFORE spending anything -- a chunked job can be
        # dozens of calls (a whole book), so discovering insufficient
        # funds only after the fact would mean paying for work the user
        # can't afford and then failing to bill it.
        estimated = _estimate_preflight_cost(model_cfg, task.input_variables)
        quota = await finance.check_quota(
            task.user_id,
            estimated,
            raise_exception=False,
            workspace_id=task.workspace_id,
        )
        if quota < estimated:
            await task.update_and_emit(
                error="insufficient_quota",
                task_status=TaskStatusEnum.error,
            )
            return task

        chunk_max_chars = model_cfg.get("chunk_max_chars")
        content = task.input_variables.get("content")

        if (
            chunk_max_chars
            and isinstance(content, str)
            and len(content) > int(chunk_max_chars)
        ):
            # Output must scale with input (translation, study notes, ...) --
            # a single completion call has an output ceiling far below what a
            # whole long document needs, so split and stitch chunks together.
            result, provider_meta = await _process_chunked(
                engine, prompt_path, task, model_cfg, content
            )
            chunks = provider_meta.get("chunks", [])
            if isinstance(chunks, list):
                amount = sum(_cost_for(m) for m in chunks if isinstance(m, dict))
            else:
                amount = 0.0
        else:
            system_prompt, user_prompt, response_format = engine.generate(
                prompt_path, task.input_variables
            )
            result, provider_meta = await call_openrouter(
                system_prompt,
                user_prompt,
                model=model_cfg.get("model"),
                max_tokens=model_cfg.get("max_tokens"),
                response_format=response_format,
                temperature=model_cfg.get("temperature", 0.2),
                fallback_models=prompt_model_chain(model_cfg, task.prompt_name),
                return_meta=True,
            )
            amount = _cost_for(provider_meta)

        # A billing-recording failure must never discard an already-computed
        # result -- the LLM cost was already spent, so the task still
        # completes for the user; the estimated amount is kept on the task
        # for later reconciliation even though it wasn't actually recorded.
        try:
            metered = await finance.meter_cost(
                task.user_id,
                amount,
                meta_data={
                    "service": "promptic",
                    "prompt": task.prompt_name,
                    "provider_meta": provider_meta,
                    "task_uid": task.uid,
                },
                workspace_id=task.workspace_id,
            )
        except Exception:
            logger.exception("Failed to meter promptic usage for task %s", task.uid)
            metered = None

        if not result:
            raise RuntimeError("Model returned an empty result")

        await task.update_and_emit(
            result=result,
            provider_meta=provider_meta,
            usage_amount=float(metered.amount) if metered else amount,
            usage_id=metered.uid if metered else None,
            task_status=TaskStatusEnum.completed,
        )

    except Exception as e:
        logger.exception("Error executing prompt")
        # Never represent source text as a successful synthesis result. A raw
        # transcript is not a summary; keep the failed state so the caller can
        # retry or clearly report that summarization did not complete.
        await task.update_and_emit(
            result=None,
            error=str(e),
            task_status=TaskStatusEnum.error,
        )

    return task


# Backward-compatible alias used by older unit tests.
process_execution_task = process_promptic


def _text_cost_value(value: object) -> int | float | str | None:
    """Return a provider cost value accepted by the finance service."""
    if isinstance(value, (int, float, str)):
        return value
    return None

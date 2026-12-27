"""Services for promptic task management."""

import asyncio
import json
import logging
from collections.abc import AsyncIterator, Iterator, Sequence
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import TYPE_CHECKING, Literal, overload

from fastapi_mongo_base.core.exceptions import BaseHTTPException
from fastapi_mongo_base.tasks import TaskStatusEnum
from jinja2 import Template

from apps.transcribe.timed_notes import (
    apply_times,
    numbered_transcript,
    timed_source_segments,
)
from server.config import Settings
from utils.billing import finance
from utils.billing.free_models import is_free_model
from utils.integrations import openrouter as openrouter_client
from utils.integrations.openrouter import ModelChain

from . import free_text, meaning_review
from .engine import PromptEngine
from .engine.chunking import overlap_tail, split_balanced, split_into_chunks
from .engine.output_language import (
    detect_source_language,
    resolve_language_variables,
)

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
    # "length" means the answer hit max_tokens and is cut; callers that must
    # return whole text read it (apps/dictation/services.py).
    provider_meta["finish_reason"] = choices[0].get("finish_reason")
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


def _sum_chunk_costs(provider_meta: dict[str, object]) -> float:
    """Bill a multi-call job: the sum of the cost of every call it made."""
    chunks = provider_meta.get("chunks", [])
    if not isinstance(chunks, list):
        return 0.0
    return sum(_cost_for(m) for m in chunks if isinstance(m, dict))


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
    if model_cfg.get("meaning_review"):
        # notes (source) and review (source + notes + draft) read it again
        approx_tokens = int(approx_tokens * 2.5)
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


# Set while a person waits for the answer (the keyboard after the stop tap):
# only then does a prompt's ``deadline_s``/``attempt_s`` apply. The bot runs the
# same ``cleanup`` prompt on whole transcripts and must not be cut at a
# keyboard's 12 s (review 2026-12-01).
_WAITING: ContextVar[bool] = ContextVar("promptic_waiting", default=False)


@contextmanager
def waiting() -> Iterator[None]:
    """Apply the prompt's time caps to calls made inside (a person waits)."""
    token = _WAITING.set(True)
    try:
        yield
    finally:
        _WAITING.reset(token)


# Set only in-process by the dictation service for a task the keyboard plan pays;
# never read from a request or from task metadata (a client can write those).
_PLAN_PAID: ContextVar[bool] = ContextVar("promptic_plan_paid", default=False)


@contextmanager
def plan_paid() -> Iterator[None]:
    """Run the prompts inside as paid by the keyboard plan: no coin gate, no charge."""
    token = _PLAN_PAID.set(True)
    try:
        yield
    finally:
        _PLAN_PAID.reset(token)


def prompt_model_chain(
    model_cfg: dict, prompt_name: str, *, background: bool = False
) -> ModelChain | None:
    """
    Return the ModelChain of a prompt's ``models:`` list, or None.

    One chain is shared by every call of one job, so a chunked job keeps
    to the model that served its earlier parts (see ModelChain.served).
    ``background`` work nobody waits on interactively (chunk parts,
    translate tasks) gets LLM_CHAIN_BACKGROUND_DEADLINE_S per call instead
    of LLM_CHAIN_DEADLINE_S. Inside ``waiting()`` (the keyboard's cleanup of
    today's apps) a call takes the prompt's own ``deadline_s`` and
    ``attempt_s`` caps; any other caller keeps the default budget.
    """
    models = model_cfg.get("models")
    if not models:
        return None
    if background:
        deadline = Settings.llm_chain_background_deadline_s
        return ModelChain(tuple(models), name=prompt_name, deadline_s=deadline)
    if not _WAITING.get():
        return ModelChain(tuple(models), name=prompt_name)
    return ModelChain(
        tuple(models),
        name=prompt_name,
        deadline_s=model_cfg.get("deadline_s"),
        attempt_s=model_cfg.get("attempt_s"),
    )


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

    per_part = _reviews_parts(model_cfg, content)
    context = "\n\n".join(part for part in (briefing, glossary) if part)
    reviews: list[dict[str, object]] = []

    async def _run(index: int, chunk: str) -> tuple[str, dict[str, object]]:
        async with semaphore:
            # A book: each part gets its own meaning review, its notes call
            # running while that part is translated.
            notes_job = (
                _start_meaning_notes(model_cfg, task, chunk, context, chain)
                if per_part
                else None
            )
            try:
                text, meta = await _process_chunk(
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
                if notes_job is not None:
                    text, review_meta = await _finish_meaning_review(
                        notes_job, model_cfg, task, chunk, text, chain
                    )
                    reviews.append(review_meta)
                    # every call the job made is billed (_sum_chunk_costs)
                    chunk_metas.extend(
                        m
                        for m in (
                            review_meta.get("notes_call"),
                            review_meta.get("call"),
                        )
                        if isinstance(m, dict)
                    )
                return text, meta
            finally:
                _settle(notes_job)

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
    if reviews:
        provider_meta["meaning_review"] = _parts_review_meta(reviews)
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
        model_cfg = engine.load_model_config(prompt_path)
        task.input_variables = resolve_language_variables(
            model_cfg, task.input_variables
        )
        system_prompt, user_prompt, _ = engine.generate(
            prompt_path, task.input_variables
        )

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

        if _uses_map_reduce(model_cfg, task.input_variables.get("content")):
            # Many calls, no single stream to relay: run the job, then send
            # the finished summary as one piece.
            yield await _map_reduce_for_stream(engine, prompt_path, task, model_cfg)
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

    notes_job: asyncio.Task | None = None
    unfunded = False
    try:
        engine = PromptEngine(base_dir=prompts_dir)
        model_cfg = engine.load_model_config(prompt_path)
        # Settle the output language before any call (summaries: the
        # source's own language unless the caller named one), so every
        # path below and the stored task see the same explicit value.
        task.input_variables = resolve_language_variables(
            model_cfg, task.input_variables
        )

        # Notes of a timed transcript: numbered lines in, section times out.
        timed_segments = await timed_source_segments(
            task.prompt_name,
            task.meta_data,
            task.user_id,
            task.input_variables.get("content"),
        )
        if timed_segments:
            task.input_variables["content"] = numbered_transcript(timed_segments)

        # Gate on quota BEFORE spending anything -- a chunked job can be
        # dozens of calls (a whole book), so discovering insufficient
        # funds only after the fact would mean paying for work the user
        # can't afford and then failing to bill it.
        # A task the keyboard plan pays (set by the dictation service only) has no coin gate.
        plan_paid = _PLAN_PAID.get()
        estimated = _estimate_preflight_cost(model_cfg, task.input_variables)
        quota = (
            estimated
            if plan_paid
            else await finance.check_quota(
                task.user_id,
                estimated,
                raise_exception=False,
                workspace_id=task.workspace_id,
            )
        )
        unfunded = quota < estimated
        if unfunded:
            if not free_text.is_allowed(task):
                await task.update_and_emit(
                    error="insufficient_quota",
                    task_status=TaskStatusEnum.error,
                )
                return task
            if task.ask_before_free_fallback is True:
                await task.update_and_emit(
                    error=free_text.FREE_AVAILABLE_ERROR,
                    task_status=TaskStatusEnum.error,
                )
                return task
            model_cfg = free_text.free_config(model_cfg)

        chunk_max_chars = model_cfg.get("chunk_max_chars")
        content = task.input_variables.get("content")
        notes_job = _start_meaning_notes(model_cfg, task, content)

        if _uses_map_reduce(model_cfg, content):
            # A summary of a source too long for one call: notes per part,
            # then one summary of the ordered notes (never concatenated gists).
            result, provider_meta = await _process_map_reduce(
                engine, prompt_path, task, model_cfg, str(content)
            )
            amount = _sum_chunk_costs(provider_meta)
        elif (
            _map_reduce_cfg(model_cfg) is None
            and chunk_max_chars
            and isinstance(content, str)
            and len(content) > int(chunk_max_chars)
        ):
            # Output must scale with input (translation, study notes, ...) --
            # a single completion call has an output ceiling far below what a
            # whole long document needs, so split and stitch chunks together.
            result, provider_meta = await _process_chunked(
                engine, prompt_path, task, model_cfg, content
            )
            amount = _sum_chunk_costs(provider_meta)
        else:
            result, provider_meta = await _process_single_or_map_reduce(
                engine, prompt_path, task, model_cfg
            )
            amount = (
                _sum_chunk_costs(provider_meta)
                if provider_meta.get("chunk_mode") == "map_reduce"
                else _cost_for(provider_meta)
            )

        result, amount = await _apply_meaning_review(
            notes_job, model_cfg, task, content, result, provider_meta, amount
        )

        # A billing-recording failure must never discard an already-computed
        # result -- the LLM cost was already spent, so the task still
        # completes for the user; the estimated amount is kept on the task
        # for later reconciliation even though it wasn't actually recorded.
        metered = None
        if plan_paid or unfunded:
            # The keyboard plan pays, or a free model ran: nothing is metered.
            amount = 0.0
        else:
            try:
                # Shielded: a caller that stops waiting (the keyboard's cleanup
                # wait) must not cut the charge from its ledger row; with the row
                # written, the refund sweep gives a failed task's charge back.
                metered = await asyncio.shield(
                    finance.meter_cost(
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
                )
            except Exception:
                logger.exception("Failed to meter promptic usage for task %s", task.uid)
                metered = None

        if not result:
            raise RuntimeError("Model returned an empty result")
        if timed_segments:
            result = apply_times(result, timed_segments, spans=task.prompt_name == "highlights")

        if unfunded:
            free_text.mark(task)
            logger.info(
                "free_fallback.text_served task=%s prompt=%s model=%s",
                task.uid,
                task.prompt_name,
                provider_meta.get("model"),
            )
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
            # Without credit a failed free run still has to offer a top-up.
            error="insufficient_quota" if unfunded else str(e),
            task_status=TaskStatusEnum.error,
        )
    finally:
        _settle(notes_job)

    return task


def _start_meaning_notes(
    model_cfg: dict,
    task: "PrompticTask",
    content: object,
    context: str = "",
    chain: ModelChain | None = None,
) -> asyncio.Task | None:
    """
    Start the meaning-notes pass of a ``meaning_review:`` prompt, or None.

    It runs while the translation runs, so a text with nothing tricky costs
    no extra time. A source over ``meaning_review.max_chars`` is not
    reviewed here: _process_chunked reviews it part by part.
    """
    review_cfg = model_cfg.get("meaning_review")
    if not isinstance(review_cfg, dict) or not isinstance(content, str):
        return None
    if not content.strip() or len(content) > int(review_cfg.get("max_chars", 0)):
        return None
    return asyncio.create_task(
        meaning_review.meaning_notes(
            call_openrouter,
            content,
            language=_review_language(task),
            chain=chain or _review_chain(model_cfg, task),
            context=context,
        )
    )


def _reviews_parts(model_cfg: dict, content: str) -> bool:
    """Tell whether a source is too long for one notes call (reviewed by part)."""
    review_cfg = model_cfg.get("meaning_review")
    return isinstance(review_cfg, dict) and len(content) > int(
        review_cfg.get("max_chars", 0)
    )


def _parts_review_meta(reviews: list[dict[str, object]]) -> dict[str, object]:
    """Sum the per-part reviews of a long document (counts only, no text)."""
    return {
        "depth": "per_part",
        "parts": len(reviews),
        "plain": sum(r.get("depth") == "plain" for r in reviews),
        "timeout": sum(r.get("depth") == "timeout" for r in reviews),
        "failed": sum("error" in r for r in reviews),
        **{
            key: sum(int(r.get(key, 0)) for r in reviews)  # type: ignore[call-overload]
            for key in ("patches", "applied", "missed")
        },
    }


def _review_chain(model_cfg: dict, task: "PrompticTask") -> ModelChain | None:
    return prompt_model_chain(model_cfg, task.prompt_name, background=True)


def _review_language(task: "PrompticTask") -> str:
    language = task.input_variables.get("language")
    return language if isinstance(language, str) and language.strip() else "Persian"


async def _finish_meaning_review(
    notes_job: asyncio.Task,
    model_cfg: dict,
    task: "PrompticTask",
    content: str,
    result: str,
    chain: ModelChain | None = None,
) -> tuple[str, dict[str, object]]:
    """Patch the word-for-word idioms in ``result``; never fails the job."""
    budget = float(model_cfg["meaning_review"].get("timeout_s", 180))
    try:
        notes, notes_meta = await asyncio.wait_for(notes_job, budget)
    except TimeoutError:
        logger.warning("meaning notes %s over %ss, keeping it", task.uid, budget)
        return result, {"depth": "timeout"}
    except Exception as error:
        logger.warning("meaning notes failed, keeping the translation: %s", error)
        return result, {"error": str(error)[:300]}
    meta: dict[str, object] = {"notes_call": notes_meta}
    if not result or not meaning_review.has_notes(notes):
        meta["depth"] = "plain"
        return result, meta
    try:
        reviewed, review_meta = await asyncio.wait_for(
            meaning_review.review(
                call_openrouter,
                content,
                notes,
                result,
                language=_review_language(task),
                chain=chain or _review_chain(model_cfg, task),
            ),
            budget,
        )
    except TimeoutError:
        logger.warning(
            "meaning review %s over %ss, keeping the translation", task.uid, budget
        )
        meta["depth"] = "timeout"
        return result, meta
    # The notes quote the user's text: keep only their size (provider_meta is
    # stored with the bill).
    meta.update(review_meta, depth="reviewed", notes_chars=len(notes))
    logger.info(
        "meaning review %s: %s patches, %s applied, %s missed",
        task.uid,
        review_meta.get("patches"),
        review_meta.get("applied"),
        review_meta.get("missed"),
    )
    return reviewed, meta


async def _apply_meaning_review(
    notes_job: asyncio.Task | None,
    model_cfg: dict,
    task: "PrompticTask",
    content: object,
    result: str,
    provider_meta: dict[str, object],
    amount: float,
) -> tuple[str, float]:
    """Return the reviewed result and the job's cost with the review calls."""
    if notes_job is None:
        return result, amount
    result, review_meta = await _finish_meaning_review(
        notes_job, model_cfg, task, str(content), result
    )
    provider_meta["meaning_review"] = review_meta
    return result, amount + _meaning_review_cost(review_meta)


def _settle(job: asyncio.Task | None) -> None:
    """Stop a notes call nobody will read; retrieve a failure so none leaks."""
    if job is None:
        return
    if not job.done():
        job.cancel()
    elif not job.cancelled():
        job.exception()


def _meaning_review_cost(review_meta: dict[str, object]) -> float:
    """Bill the notes and review calls like any other call of the job."""
    return sum(
        _cost_for(m)
        for m in (review_meta.get("notes_call"), review_meta.get("call"))
        if isinstance(m, dict)
    )


# Backward-compatible alias used by older unit tests.
process_execution_task = process_promptic


def _text_cost_value(value: object) -> int | float | str | None:
    """Return a provider cost value accepted by the finance service."""
    if isinstance(value, (int, float, str)):
        return value
    return None


# ---------- map -> reduce (summaries of very long sources) ----------

_MR_DEFAULTS = {
    "min_chars": 200000,
    "fallback_min_chars": 60000,
    "part_chars": 28000,
    "overlap_chars": 1500,
    "reduce_max_chars": 60000,
}
_PERSIAN_DIGITS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")


def _map_reduce_cfg(model_cfg: dict) -> dict | None:
    """Return the prompt's map/reduce settings, or None when it does not use them."""
    if model_cfg.get("chunk_mode") != "map_reduce":
        return None
    raw = model_cfg.get("map_reduce")
    if not isinstance(raw, dict):
        error = ValueError("chunk_mode map_reduce needs a map_reduce: block")
        raise error
    cfg = {**_MR_DEFAULTS, **raw}
    for key in _MR_DEFAULTS:
        cfg[key] = int(cfg[key])
    for key in ("map_system", "map_prompt", "merge_system", "merge_prompt"):
        if not isinstance(cfg.get(key), str) or not cfg[key].strip():
            error = ValueError(f"map_reduce: {key} is missing")
            raise error
    if cfg["part_chars"] <= cfg["overlap_chars"] or cfg["part_chars"] <= 0:
        error = ValueError("map_reduce: part_chars must exceed overlap_chars")
        raise error
    return cfg


def _uses_map_reduce(model_cfg: dict, content: object) -> bool:
    """Return True when this input takes the map -> reduce path."""
    cfg = _map_reduce_cfg(model_cfg)
    return (
        cfg is not None and isinstance(content, str) and len(content) > cfg["min_chars"]
    )


def _render(template: str, variables: dict) -> str:
    return Template(template).render(variables).strip()


def _missing_parts_notice(
    missing: list[int], total: int, language: object, source: str = ""
) -> str:
    """
    One fixed line telling the reader which parts of the source are not covered.

    It follows the summary's language: the requested one, or with "auto" the
    source's own language (a summary never switches language).
    """
    numbers = sorted(missing)
    lang = str(language or "").strip().lower()
    if lang in ("", "auto", "auto-detect"):
        lang = (detect_source_language(source) or "Persian").lower()
    if lang in ("english", "en"):
        which = ", ".join(str(n) for n in numbers)
        noun = "part" if len(numbers) == 1 else "parts"
        return (
            f"Note: {noun} {which} of {total} of the source could not be "
            "processed, so this summary does not cover them."
        )
    which = "، ".join(str(n) for n in numbers).translate(_PERSIAN_DIGITS)
    noun = "بخش" if len(numbers) == 1 else "بخش‌های"
    total_fa = str(total).translate(_PERSIAN_DIGITS)
    return (
        f"توجه: {noun} {which} از {total_fa} بخش متن پردازش نشد و این خلاصه "
        "آن را در بر نمی‌گیرد."
    )


async def _mr_call(
    system: str,
    user: str,
    model_cfg: dict,
    chain: ModelChain | None,
) -> tuple[str, dict[str, object]]:
    return await call_openrouter(
        system,
        user,
        model=model_cfg.get("model"),
        temperature=model_cfg.get("temperature", 0.2),
        fallback_models=chain,
        return_meta=True,
    )


async def _map_parts(
    parts: list[str],
    cfg: dict,
    model_cfg: dict,
    chain: ModelChain | None,
    metas: list[dict[str, object]],
) -> list[str | None]:
    """MAP: notes for every part, in order; None for a part that failed."""
    total = len(parts)
    semaphore = asyncio.Semaphore(_MAX_CONCURRENT_CHUNKS)

    async def _run(index: int) -> str | None:
        previous = overlap_tail(parts[index - 1], cfg["overlap_chars"]) if index else ""
        user = _render(
            cfg["map_prompt"],
            {
                "part": index + 1,
                "parts": total,
                "previous_context": previous,
                "content": parts[index],
            },
        )
        async with semaphore:
            try:
                text, meta = await _mr_call(cfg["map_system"], user, model_cfg, chain)
            except Exception:
                logger.exception("map part %s/%s failed", index + 1, total)
                return None
        metas.append(meta)
        return text.strip() or None

    # With a chain the first part runs alone, so the others start at the
    # model that served it instead of each finding a fallback on its own.
    first = [await _run(0)] if chain is not None else []
    rest = await asyncio.gather(*(_run(i) for i in range(len(first), total)))
    return [*first, *rest]


def _join_notes(notes: list[str | None], start: int = 1) -> str:
    blocks = []
    for offset, note in enumerate(notes):
        number = start + offset
        body = note if note else "- (this part could not be processed)"
        blocks.append(f"[part {number}]\n{body}")
    return "\n\n".join(blocks)


async def _merge_notes(
    blocks: list[str],
    cfg: dict,
    model_cfg: dict,
    chain: ModelChain | None,
    metas: list[dict[str, object]],
) -> str:
    """
    Hierarchical reduce: merge groups of note blocks until they fit one call.

    Groups are consecutive, so order is kept. A group whose merge fails on
    the whole chain keeps its notes unmerged; if a level shrinks nothing,
    the joined notes are returned as they are.
    """
    limit = cfg["reduce_max_chars"]
    joined = "\n\n".join(blocks)
    while len(joined) > limit and len(blocks) > 1:
        groups: list[list[str]] = [[]]
        size = 0
        for block in blocks:
            if groups[-1] and size + len(block) > limit:
                groups.append([])
                size = 0
            groups[-1].append(block)
            size += len(block) + 2
        if len(groups) == len(blocks):  # every block is alone: cannot merge
            break

        async def _merge(group: list[str]) -> str:
            text = "\n\n".join(group)
            if len(group) == 1:
                return text
            user = _render(cfg["merge_prompt"], {"content": text})
            try:
                merged, meta = await _mr_call(
                    cfg["merge_system"], user, model_cfg, chain
                )
            except Exception:
                logger.exception("merging %s note blocks failed", len(group))
                return text
            metas.append(meta)
            return merged.strip() or text

        merged_blocks = list(await asyncio.gather(*(_merge(g) for g in groups)))
        merged_joined = "\n\n".join(merged_blocks)
        if len(merged_joined) >= len(joined):
            break
        blocks, joined = merged_blocks, merged_joined
    return joined


async def _process_map_reduce(
    engine: PromptEngine,
    prompt_path: Path,
    task: "PrompticTask",
    model_cfg: dict,
    content: str,
) -> tuple[str, dict[str, object]]:
    """
    Summarize a very long source as map -> reduce.

    A one-call summary needs the whole source in the context window, which
    fails as soon as the chain falls back to a smaller-context model, and
    concatenated per-chunk outputs would be several separate gists. Instead
    each part becomes compact notes (MAP, in parallel), and the prompt's own
    template runs once over the ordered notes (REDUCE), with the length
    guidance of the original source length. All calls share one sticky
    model chain; billing is the sum of all calls (``chunks`` metas).
    """
    cfg = _map_reduce_cfg(model_cfg)
    if cfg is None:
        error = ValueError("prompt does not use chunk_mode map_reduce")
        raise error
    parts = split_balanced(content, cfg["part_chars"] - cfg["overlap_chars"])
    total = len(parts)
    chain = prompt_model_chain(
        model_cfg, getattr(task, "prompt_name", "-"), background=True
    )
    metas: list[dict[str, object]] = []

    notes = await _map_parts(parts, cfg, model_cfg, chain, metas)
    missing = [i + 1 for i, note in enumerate(notes) if note is None]
    if len(missing) * 2 > total:
        error = RuntimeError(
            f"map/reduce: {len(missing)} of {total} parts failed on every model"
        )
        raise error

    blocks = [_join_notes([note], start=i + 1) for i, note in enumerate(notes)]
    joined = await _merge_notes(blocks, cfg, model_cfg, chain, metas)

    reduce_vars = {
        **task.input_variables,
        "content": joined,
        "source_chars": len(content),
    }
    system_prompt, user_prompt, response_format = engine.generate(
        prompt_path, reduce_vars
    )
    reduce_system = cfg.get("reduce_system")
    if isinstance(reduce_system, str) and reduce_system.strip():
        addendum = _render(
            reduce_system, {"parts": total, "source_chars": len(content)}
        )
        system_prompt = f"{system_prompt}\n\n{addendum}"
    result, reduce_meta = await call_openrouter(
        system_prompt,
        user_prompt,
        model=model_cfg.get("model"),
        max_tokens=model_cfg.get("max_tokens"),
        response_format=response_format,
        temperature=model_cfg.get("temperature", 0.2),
        fallback_models=chain,
        return_meta=True,
    )
    metas.append(reduce_meta)
    result = result.strip()
    if missing and result:
        notice = _missing_parts_notice(
            missing, total, task.input_variables.get("language"), content
        )
        result = f"{result}\n\n{notice}"

    provider_meta: dict[str, object] = {
        "chunked": True,
        "chunk_mode": "map_reduce",
        "chunk_count": total,
        "failed_parts": missing,
        "notes_chars": len(joined),
        "model": reduce_meta.get("model"),
        "chunks": metas,
    }
    return result, provider_meta


async def _map_reduce_for_stream(
    engine: PromptEngine,
    prompt_path: Path,
    task: "PrompticTask",
    model_cfg: dict,
) -> str:
    """Run a map -> reduce job for invoke_stream: bill it, complete the task."""
    result, provider_meta = await _process_map_reduce(
        engine, prompt_path, task, model_cfg, str(task.input_variables["content"])
    )
    try:
        await finance.meter_cost(
            task.user_id,
            _sum_chunk_costs(provider_meta),
            meta_data={
                "service": "promptic",
                "prompt": task.prompt_name,
                "provider_meta": provider_meta,
                "task_uid": task.uid,
            },
            workspace_id=task.workspace_id,
        )
    except Exception:
        logger.exception("Failed to meter promptic stream usage for task %s", task.uid)
    if not result:
        error = RuntimeError("Model returned an empty result")
        raise error
    task.result = result
    task.task_status = TaskStatusEnum.completed
    await task.save()
    return result


def _map_reduce_fallback(model_cfg: dict, content: object) -> bool:
    """Return True when a failed single call may be retried as map -> reduce."""
    cfg = _map_reduce_cfg(model_cfg)
    return (
        cfg is not None
        and isinstance(content, str)
        and len(content) > cfg["fallback_min_chars"]
    )


async def _process_single_or_map_reduce(
    engine: PromptEngine,
    prompt_path: Path,
    task: "PrompticTask",
    model_cfg: dict,
) -> tuple[str, dict[str, object]]:
    """
    Run the prompt as one call; retry a long source as map -> reduce on failure.

    A long source that fits one call is summarized best in one call (blind
    test, lab/model-choice-2026-10/map_reduce). When that call fails on the
    whole chain -- typically a fallback model whose context window is too
    small for the source -- a source over ``fallback_min_chars`` is
    summarized as map -> reduce instead of failing the job.
    """
    system_prompt, user_prompt, response_format = engine.generate(
        prompt_path, task.input_variables
    )
    try:
        return await call_openrouter(
            system_prompt,
            user_prompt,
            model=model_cfg.get("model"),
            max_tokens=model_cfg.get("max_tokens"),
            response_format=response_format,
            temperature=model_cfg.get("temperature", 0.2),
            fallback_models=prompt_model_chain(model_cfg, task.prompt_name),
            return_meta=True,
        )
    except Exception as error:
        content = task.input_variables.get("content")
        if not _map_reduce_fallback(model_cfg, content):
            raise
        logger.warning(
            "promptic %s: one call failed on a %s-char source (%s); "
            "retrying as map/reduce",
            task.prompt_name,
            len(str(content)),
            str(error)[:200],
        )
        result, provider_meta = await _process_map_reduce(
            engine, prompt_path, task, model_cfg, str(content)
        )
        provider_meta["single_call_error"] = str(error)[:300]
        return result, provider_meta

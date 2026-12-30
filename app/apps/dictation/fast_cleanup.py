"""
The keyboard's plain cleanup, within 3 s of the stop tap (owner 2026-12-02).

A 10 s wait is not acceptable: the cleaned text must be in the keyboard
within 3 s (p90) of the stop tap, for any length. Speech-to-text alone takes 1.2-1.8 s
after the stop to send its last words, so the cleanup gets about 1.5 s.

How:
- The whole dictation is one unit (owner 2026-12-17): a later sentence can
  correct, cancel or organise an earlier one, so the model must see all of
  it in one call. ``part_chars`` in the ``keyboard:`` block of
  prompts/cleanup.yaml is the longest text the API takes; ``split_parts``
  cuts only a text past that (a live session that ran very long), and such
  parts are cleaned at once.
- Each part asks the first model and, when it is not back within
  ``hedge_s``, the next one too; the first good answer wins (``clean_part``).
  A long text gets more time and more room for its answer (``sized``).
- After the stop of a live session that asked for it (``cleanup: true`` in
  the session config), the cleanup starts as soon as the final words arrive
  (``Precleaner``), so it runs while the app still waits for the end of the
  speech-to-text and sends its request. During speech nothing of a text
  under ``part_chars`` is cleaned: an unfinished dictation is not a unit.
- Only a cleanup request naming the task of such a live session takes this
  path at all (``wants_parts``); every other request keeps the 0.1.183
  whole-text cleanup (owner 2026-12-02).
- At ``budget_s`` the answer is the parts cleaned so far and the raw text of
  the others. A part whose answer is cut, too short or drops a real word
  (services.output_failure) is also kept raw.

Bench: lab/cleanup-speed/RESULTS-2026-12-01.md (round 2).
"""

from __future__ import annotations

import asyncio
import dataclasses
import hashlib
import logging
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from apps.language.promptic.engine import PromptEngine
from server.config import Settings
from utils.integrations import openrouter as openrouter_client
from utils.integrations.openrouter import ModelChain

logger = logging.getLogger(__name__)

PROMPT = "cleanup"


def _keep_cerebras_effort() -> None:
    """
    Let ``reasoning_effort`` reach Cerebras (keyboard cleanup, 2026-12-14).

    ``adapt_request`` drops the field for every provider but OpenAI. Cerebras
    inkling-2-small thinks until max_tokens by default (empty answers); with
    "low" it answers in 0.5 s. This file is mounted; move the rule into
    ``utils.integrations.direct_providers.adapt_request`` at the next image build.
    """
    original = openrouter_client.adapt_request
    if getattr(original, "keeps_cerebras_effort", False):
        return

    def adapt(provider: str, model: str, body: dict, *, stream: bool) -> dict:
        request = original(provider, model, body, stream=stream)
        effort = body.get("reasoning_effort")
        if provider == "cerebras" and effort:
            request["reasoning_effort"] = "low" if effort == "none" else effort
        return request

    adapt.keeps_cerebras_effort = True  # type: ignore[attr-defined]
    openrouter_client.adapt_request = adapt


_keep_cerebras_effort()

# Prices the quota estimate of a parts cleanup (the keyboard block's first model).
KEYBOARD_PRICE_MODEL = "direct:cerebras/gpt-oss-120b"
# A word that ends a sentence: the only place a part may close (a closed part
# does not change when more speech follows; see split_parts).
_SENTENCE_END = re.compile(r"[.!?؟…]$")
_WORD = re.compile(r"\S+\s*")
# Kept this long after the last use; an unused entry is a part the person
# never sent for cleanup (cleanup off, or the dictation was cancelled).
CACHE_TTL_S = 600.0
CACHE_MAX = 2000
# A part cleaned during speech may take this long (nobody waits for it yet).
SPEECH_BUDGET_S = 8.0


@dataclass(frozen=True, slots=True)
class KeyboardConfig:
    """The ``keyboard:`` block of prompts/cleanup.yaml."""

    models: tuple[str, ...]
    attempt_s: dict[str, float]
    budget_s: float
    part_chars: int
    max_parallel: int
    reasoning_effort: str | None
    hedge_s: float
    max_tokens: int
    temperature: float
    # More time for each 1000 characters past the first 1000 (``sized``).
    budget_per_1000_chars_s: float = 0.0


def _positive(value: object) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0


def parse_config(raw: dict) -> KeyboardConfig:
    """Check and return a prompt's ``keyboard:`` block."""
    block = raw.get("keyboard")
    if not isinstance(block, dict):
        error = ValueError("cleanup.yaml: keyboard block missing")
        raise error
    models = block.get("models")
    attempts = block.get("attempt_s")
    if (
        not isinstance(models, list)
        or not models
        or not all(isinstance(m, str) for m in models)
        or len(set(models)) != len(models)
    ):
        error = ValueError("keyboard.models must be a list of distinct names")
        raise error
    if not isinstance(attempts, dict) or not all(
        isinstance(k, str) and _positive(v) for k, v in attempts.items()
    ):
        error = ValueError("keyboard.attempt_s must map entries to seconds")
        raise error
    for key in ("budget_s", "part_chars", "max_parallel", "hedge_s", "max_tokens"):
        if not _positive(block.get(key)):
            error = ValueError(f"keyboard.{key} must be a positive number")
            raise error
    effort = block.get("reasoning_effort")
    return KeyboardConfig(
        models=tuple(models),
        attempt_s={k: float(v) for k, v in attempts.items()},
        budget_s=float(block["budget_s"]),
        part_chars=int(block["part_chars"]),
        max_parallel=int(block["max_parallel"]),
        reasoning_effort=str(effort) if effort else None,
        hedge_s=float(block["hedge_s"]),
        max_tokens=int(block.get("max_tokens") or 1000),
        temperature=float(raw.get("temperature", 0.1)),
        budget_per_1000_chars_s=float(block.get("budget_per_1000_chars_s") or 0.0),
    )


# A text of this length fits the plain budget; a longer one gets more.
PLAIN_BUDGET_CHARS = 1000
# Room for the model's "low" reasoning beside the answer (bench 2026-12-14:
# 200 to 1000 tokens; 2026-12-17: up to one token per character with it).
REASONING_TOKENS = 2000


def sized(config: KeyboardConfig, chars: int) -> KeyboardConfig:
    """Return ``config`` with the time a text of ``chars`` characters may take."""
    extra = (
        config.budget_per_1000_chars_s * max(0, chars - PLAIN_BUDGET_CHARS) / 1000
    )
    if extra <= 0:
        return config
    return dataclasses.replace(
        config,
        budget_s=config.budget_s + extra,
        attempt_s={key: cap + extra for key, cap in config.attempt_s.items()},
    )


def answer_tokens(config: KeyboardConfig, chars: int) -> int:
    """Return max_tokens for a text of ``chars``: the answer is about as long."""
    return max(config.max_tokens, chars + REASONING_TOKENS)


_config_cache: dict[Path, tuple[float, KeyboardConfig]] = {}


def prompt_path() -> Path:
    """Return the cleanup prompt file (read from the shared prompts folder)."""
    return Settings.prompts_dir / f"{PROMPT}.yaml"


def load_config() -> KeyboardConfig:
    """Return the keyboard config, read again when the file changed."""
    path = prompt_path()
    mtime = path.stat().st_mtime
    cached = _config_cache.get(path)
    if cached is None or cached[0] != mtime:
        raw = yaml.safe_load(path.read_text(encoding="utf-8"))
        cached = (mtime, parse_config(raw))
        _config_cache[path] = cached
    return cached[1]


def split_parts(text: str, part_chars: int) -> list[str]:
    """
    Cut ``text`` into parts of about ``part_chars``, at sentence ends.

    A part closes after the first sentence end at or past ``part_chars``
    characters; a sentence with no end closes at twice that, after a word.
    The cut depends only on the text before it, so the parts of the start of
    a dictation stay the same while it grows: a part cleaned during speech is
    found again at the stop. ``"".join(parts) == text``.
    """
    lead = text[: len(text) - len(text.lstrip())]
    parts: list[str] = []
    current = lead
    for word in _WORD.findall(text):
        current += word
        size = len(current.strip())
        ends = _SENTENCE_END.search(word.rstrip()) is not None
        if (size >= part_chars and ends) or size >= 2 * part_chars:
            parts.append(current)
            current = ""
    if current:
        parts.append(current)
    return parts


def part_key(user_id: str, part: str) -> str:
    """Return the cache key of one part of one person's dictation."""
    normal = " ".join(part.split())
    return hashlib.sha256(f"{user_id}\n{normal}".encode()).hexdigest()


@dataclass(slots=True)
class PartResult:
    """One cleaned part: its text (None: keep it raw) and the call's meta."""

    text: str | None
    meta: dict[str, object] = field(default_factory=dict)
    reason: str | None = None
    seconds: float = 0.0


_SLOT = "\u0000PART\u0000"
_rendered: dict[tuple[float, tuple[str, ...]], tuple[str, str]] = {}


def _render(part: str, terms: list[str]) -> tuple[str, str]:
    """
    Return the (system, user) prompt for one part.

    The prompt file is read and rendered once per file version and
    vocabulary, with a slot where the part goes: a dictation of 32 parts does
    not render the template 32 times on the event loop.
    """
    path = prompt_path()
    key = (path.stat().st_mtime, tuple(terms))
    if key not in _rendered:
        if len(_rendered) > 256:
            _rendered.clear()
        variables = {
            "content": _SLOT,
            "terms": "\n".join(f"- {term}" for term in terms),
            "language": "Persian",
        }
        system, user, _ = PromptEngine().generate(path, variables)
        _rendered[key] = (system, user)
    system, user = _rendered[key]
    return system, user.replace(_SLOT, part)


def _cap(config: KeyboardConfig, model: str) -> float:
    return config.attempt_s.get(model, config.attempt_s.get("*", config.budget_s))


async def _ask(model: str, body: dict, config: KeyboardConfig) -> PartResult:
    """One model's answer to one part (text None on any failure)."""
    from . import services  # the layout rules live with the other cleanup rules

    chain = ModelChain(
        (model,),
        name="cleanup_keyboard",
        deadline_s=config.budget_s,
        attempt_s={model: _cap(config, model)},
    )
    request = {**body, "model": model}
    if model.startswith("direct:openrouter/") and config.reasoning_effort:
        # OpenRouter takes thinking effort in its own field; the direct adapter
        # drops "reasoning_effort" for every provider but OpenAI. Without it
        # glm/minimax flash think at length (bench 2026-12-14).
        request["reasoning"] = {
            "effort": "low" if config.reasoning_effort == "none" else config.reasoning_effort
        }
    try:
        data = await openrouter_client.complete_chat_json(
            request, fallback_models=chain
        )
    except openrouter_client.OpenRouterRequestError as error:
        status = getattr(error, "status_code", None) or "-"
        return PartResult(None, reason=f"{model}:error:{status}")
    except Exception as error:  # e.g. no key (ModelChainError): try the next model
        logger.warning("dictation.part model=%s failed: %r", model, error)
        return PartResult(None, reason=f"{model}:error:{type(error).__name__}")
    try:
        choices = data.get("choices") or [{}]
        message = choices[0].get("message") or {}
        content = services.tidy_layout(str(message.get("content") or ""))
    except (AttributeError, IndexError, TypeError):
        return PartResult(None, reason=f"{model}:bad_reply")
    meta = openrouter_client.extract_provider_meta(data, provider="openrouter")
    meta["finish_reason"] = choices[0].get("finish_reason")
    meta[openrouter_client.CHAIN_MODEL_KEY] = data.get(
        openrouter_client.CHAIN_MODEL_KEY, model
    )
    return PartResult(content, meta)


async def clean_part(part: str, terms: list[str], config: KeyboardConfig) -> PartResult:
    """
    Clean one part; never raises for a model failure.

    The models are hedged: the first starts at once, each next one after
    ``hedge_s`` more, or at once when the ones before failed. The first
    answer that passes the output checks wins; the other calls are stopped.
    """
    from . import services  # the output checks live with the other cleanup rules

    started = time.monotonic()
    system, user = _render(part.strip(), terms)
    body: dict = {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": config.temperature,
        "max_tokens": answer_tokens(config, len(part)),
    }
    if config.reasoning_effort:
        body["reasoning_effort"] = config.reasoning_effort
    waiting: set[asyncio.Task[PartResult]] = set()
    reasons: list[str] = []
    following = list(config.models)

    def start_next() -> None:
        model = following.pop(0)
        waiting.add(asyncio.create_task(_ask(model, body, config)))

    start_next()
    next_at = started + config.hedge_s
    try:
        while waiting:
            timeout = max(0.0, next_at - time.monotonic()) if following else None
            done, _ = await asyncio.wait(
                waiting, timeout=timeout, return_when=asyncio.FIRST_COMPLETED
            )
            for job in done:
                waiting.discard(job)
                answer = job.result()
                reason = answer.reason or services.part_failure(
                    part, answer.text or "", answer.meta
                )
                if reason is None:
                    answer.seconds = time.monotonic() - started
                    return answer
                reasons.append(reason)
                # Told now: when the budget ends first the part only says "late".
                logger.info("dictation.part refused reason=%s chars=%d", reason, len(part))
            if following and (not done or not waiting):
                start_next()
                next_at = time.monotonic() + config.hedge_s
    finally:
        for job in waiting:
            job.cancel()
    seconds = time.monotonic() - started
    return PartResult(None, reason=";".join(reasons), seconds=seconds)


class _Cache:
    """Cleanups of finished parts started during speech, by part_key."""

    def __init__(self) -> None:
        """Start empty."""
        self.items: OrderedDict[str, tuple[float, asyncio.Task[PartResult]]] = (
            OrderedDict()
        )

    def get(self, key: str) -> asyncio.Task[PartResult] | None:
        self._expire()
        item = self.items.get(key)
        return item[1] if item else None

    def put(self, key: str, job: asyncio.Task[PartResult]) -> None:
        self._expire()
        self.items[key] = (time.monotonic(), job)
        while len(self.items) > CACHE_MAX:
            _, (_, old) = self.items.popitem(last=False)
            old.cancel()

    def pop(self, key: str) -> None:
        self.items.pop(key, None)

    def _expire(self) -> None:
        limit = time.monotonic() - CACHE_TTL_S
        while self.items:
            key, (at, job) = next(iter(self.items.items()))
            if at >= limit:
                break
            self.items.pop(key)
            job.cancel()

    def clear(self) -> None:
        for _, job in self.items.values():
            job.cancel()
        self.items.clear()


CACHE = _Cache()


# Live sessions (their transcribe task uid) that sent ``cleanup: true``, until
# when (monotonic). Only a /dictation/cleanup that names such a task takes the
# parts path; every other request, from today's apps or from another app of the
# same person, keeps the 0.1.183 whole-text cleanup (owner 2026-12-02; review
# 2: per app session, not per user). One process (uvicorn workers: 1).
PARTS_TTL_S = 900.0
_PARTS_TASKS: dict[str, float] = {}


def mark_parts_task(task_uid: str) -> None:
    """Remember that the live session of ``task_uid`` asked for the parts cleanup."""
    now = time.monotonic()
    for key in [k for k, until in _PARTS_TASKS.items() if until < now]:
        del _PARTS_TASKS[key]
    _PARTS_TASKS[task_uid] = now + PARTS_TTL_S


def wants_parts(task_uid: str | None) -> bool:
    """Return True when ``task_uid`` is a live session that sent ``cleanup: true``."""
    until = _PARTS_TASKS.get(task_uid or "")
    return until is not None and until >= time.monotonic()


class Precleaner:
    """
    Starts the cleanup of one live dictation before the app asks for it.

    ``feed`` gets the final text so far. After the stop the text is whole and
    its cleanup starts at once, kept in CACHE for the cleanup request. During
    speech only a part already closed (a text past ``part_chars``) is cleaned:
    the last part can still grow and still change its meaning.
    """

    def __init__(self, user_id: str, terms: list[str]) -> None:
        """Clean for ``user_id`` with their vocabulary ``terms``."""
        self.user_id = user_id
        self.terms = list(terms)
        self.started: set[str] = set()
        self.tail: str | None = None

    def finished(self, task_uid: str) -> None:
        """Mark the session's task: its cleanup request takes the parts path."""
        mark_parts_task(task_uid)

    def feed(self, text: str, *, stopped: bool = False) -> int:
        """
        Start cleanups for the new closed parts of ``text``; return how many.

        After the stop (``stopped``) the last part is final too: it starts at
        once, before the app has the text and asks for its cleanup.
        """
        base = load_config()
        # Nobody waits yet: a slow model may finish (the stop retries a
        # failure), and the second model is asked only when the first is slow.
        speech = dataclasses.replace(
            base,
            budget_s=SPEECH_BUDGET_S,
            attempt_s={"*": SPEECH_BUDGET_S},
            hedge_s=SPEECH_BUDGET_S / 2,
        )
        # The person waits for the last part: the next model is asked as soon
        # as for a request (hedge_s). The call may outlive the request's own
        # budget; clean_text decides what is late.
        waited = dataclasses.replace(speech, hedge_s=base.hedge_s)
        new = 0
        parts = split_parts(text, base.part_chars)
        for index, part in enumerate(parts if stopped else parts[:-1]):
            last = stopped and index == len(parts) - 1
            key = part_key(self.user_id, part)
            if last and self.tail not in (None, key):
                # More final words came after the stop: the cleanup of the
                # shorter text is of no use.
                stale = CACHE.get(self.tail)
                CACHE.pop(self.tail)
                if stale is not None:
                    stale.cancel()
            if last:
                self.tail = key
            if key in self.started or not part.strip():
                continue
            self.started.add(key)
            if CACHE.get(key) is None:
                config = waited if last else speech
                job = asyncio.create_task(clean_part(part, self.terms, config))
                CACHE.put(key, job)
                new += 1
        return new


@dataclass(slots=True)
class Outcome:
    """The joined text and what made it."""

    text: str
    parts: list[PartResult]
    total: int
    cleaned: int
    precleaned: int


async def clean_text(user_id: str, text: str, terms: list[str]) -> Outcome:
    """
    Clean ``text`` within the keyboard budget; raw text for unfinished parts.

    Parts cleaned during speech are taken from CACHE; the others start now,
    at most ``max_parallel`` at once. Whatever is not back at ``budget_s``
    stays raw and its call is stopped.
    """
    config = sized(load_config(), len(text))
    started = time.monotonic()
    parts = split_parts(text, config.part_chars)
    gate = asyncio.Semaphore(config.max_parallel)

    async def run(part: str) -> PartResult:
        async with gate:
            return await clean_part(part, terms, config)

    jobs: list[asyncio.Task[PartResult] | None] = []
    own: list[asyncio.Task[PartResult]] = []
    precleaned = 0
    for part in parts:
        if not part.strip():
            jobs.append(None)
            continue
        key = part_key(user_id, part)
        job = CACHE.get(key)
        CACHE.pop(key)
        if job is not None and not _failed(job):
            precleaned += 1
        else:
            job = asyncio.create_task(run(part))
            own.append(job)
        jobs.append(job)
    pending = [job for job in jobs if job is not None]
    if pending:
        remaining = config.budget_s - (time.monotonic() - started)
        await asyncio.wait(pending, timeout=max(0.0, remaining))
    results = [_result_of(job) for job in jobs]
    pieces = [
        _joined_piece(part, result.text)
        for part, result in zip(parts, results, strict=True)
    ]
    for job in own:
        if not job.done():
            job.cancel()
    cleaned = sum(1 for r in results if r.text is not None)
    total = sum(1 for part in parts if part.strip())
    return Outcome("".join(pieces).strip(), results, total, cleaned, precleaned)


def _failed(job: asyncio.Task[PartResult]) -> bool:
    """Return True for a finished cleanup during speech that gave no text."""
    return job.done() and _result_of(job).text is None


def _result_of(job: asyncio.Task[PartResult] | None) -> PartResult:
    """Return a part's result: raw (text None) when it is empty, late or failed."""
    if job is None:
        return PartResult(None, reason="empty")
    if not job.done():
        return PartResult(None, reason="late")
    if job.cancelled() or job.exception() is not None:
        return PartResult(None, reason="error")
    return job.result()


def _joined_piece(part: str, cleaned: str | None) -> str:
    """Return the part's text for the answer, with the space that followed it."""
    if cleaned is None:
        return part
    tail = part[len(part.rstrip()) :]
    space = "\n" if "\n" in tail else " " if tail else ""
    return cleaned + space

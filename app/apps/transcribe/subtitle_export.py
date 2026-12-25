"""
Subtitle export: a finished task's timed lines as an SRT file, optionally translated.

Source: product request 2026-10-28 ("a subtitle output for videos, with translation,
as SRT"). Timing never goes through a model: only the text of each line is
translated, in numbered batches, and put back on its own timestamps. A line the
model drops keeps its original text, so the file always has every line.

The original-language file is free. A translation is billed like other text
work and stored on the task by language, so a repeated request is answered from
there and never billed twice.
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING
from weakref import WeakValueDictionary

from fastapi_mongo_base.tasks import TaskStatusEnum

from apps.language.promptic.engine import PromptEngine
from apps.language.promptic.services import (
    _cost_for,
    _estimate_preflight_cost,
    call_openrouter,
    prompt_model_chain,
)
from server.config import Settings
from utils.billing import finance

from .subtitles import (
    SubtitleCue,
    cues_from_segments,
    format_srt,
    from_stored,
    parse_timestamped_transcript,
)

if TYPE_CHECKING:
    from pathlib import Path

    from apps.youtube.models import YoutubeTranscriptTask
    from utils.integrations.openrouter import ModelChain

    from .models import TranscribeTask

    SubtitleTask = TranscribeTask | YoutubeTranscriptTask

logger = logging.getLogger(__name__)

ORIGINAL = "orig"
PROMPT_NAME = "translate_subtitles"
# Language codes the bot offers, with the name the model is given.
LANGUAGES = {
    "fa": "Persian",
    "en": "English",
    "ar": "Arabic",
    "tr": "Turkish",
    "de": "German",
    "fr": "French",
    "es": "Spanish",
    "ru": "Russian",
}
BATCH_SIZE = 40
MAX_CONCURRENT_BATCHES = 4
BATCH_ATTEMPTS = 2
_NUMBERED = re.compile(r"^\s*(\d+)\s*\|\s?(.*)$")
_UNSAFE_NAME = re.compile(r'[\\/:*?"<>|\x00-\x1f]+')
_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()


class SubtitleExportError(RuntimeError):
    """The file cannot be produced; ``code`` names the reason for the caller."""

    def __init__(self, code: str) -> None:
        """Keep the reason code."""
        super().__init__(code)
        self.code = code


@dataclass(frozen=True)
class SubtitleExport:
    """A finished subtitle file."""

    filename: str
    content: str
    language: str
    cue_count: int
    usage_amount: float = 0.0

    def as_dict(self) -> dict[str, object]:
        """Return the API response body."""
        return {
            "filename": self.filename,
            "content": self.content,
            "language": self.language,
            "cue_count": self.cue_count,
            "usage_amount": self.usage_amount,
        }


def task_cues(task: SubtitleTask) -> list[SubtitleCue]:
    """Return stored cues, else timestamped lines, else timed segments."""
    stored = getattr(task, "subtitle_cues", None)
    if stored:
        return from_stored(stored)
    try:
        parsed = parse_timestamped_transcript(getattr(task, "result", None) or "")
    except ValueError:
        parsed = []
    return parsed or cues_from_segments(getattr(task, "segments", None) or [])


def export_filename(task: SubtitleTask, language: str) -> str:
    """Name the file after the video title when known, else the task id."""
    meta = getattr(task, "provider_meta", None) or {}
    title = str(meta.get("title") or getattr(task, "video_id", "") or task.uid)
    base = " ".join(_UNSAFE_NAME.sub(" ", title).split())[:80].strip() or task.uid
    return f"{base}.{language}.srt"


async def export_subtitles(task: SubtitleTask, language: str | None) -> SubtitleExport:
    """Return the SRT of a completed task, translated into ``language`` if given."""
    key = language or ORIGINAL
    if language is not None and language not in LANGUAGES:
        raise SubtitleExportError("unsupported_language")
    if getattr(task, "task_status", None) != TaskStatusEnum.completed:
        raise SubtitleExportError("not_completed")
    filename = export_filename(task, key)
    cues = task_cues(task)
    if not cues:
        raise SubtitleExportError("no_timestamps")
    if language is None:
        return SubtitleExport(filename, format_srt(cues), key, len(cues))

    lock = _locks.setdefault(f"{task.uid}:{key}", asyncio.Lock())
    async with lock:
        cached = (getattr(task, "subtitle_exports", None) or {}).get(key)
        if cached:
            return SubtitleExport(filename, cached, key, len(cues))
        translated, amount = await translate_cues(task, cues, language)
        content = format_srt(translated)
        task.subtitle_exports = {**(task.subtitle_exports or {}), key: content}
        await task.save()
    return SubtitleExport(filename, content, key, len(cues), amount)


async def translate_cues(
    task: SubtitleTask, cues: list[SubtitleCue], language: str
) -> tuple[list[SubtitleCue], float]:
    """Translate cue texts in numbered batches; return new cues and the amount."""
    prompt_path = Settings.prompts_dir / f"{PROMPT_NAME}.yaml"
    engine = PromptEngine(base_dir=Settings.prompts_dir)
    model_cfg = engine.load_model_config(prompt_path)

    estimated = _estimate_preflight_cost(
        model_cfg, {"content": "\n".join(cue.text for cue in cues)}
    )
    quota = await finance.check_quota(
        task.user_id, estimated, raise_exception=False, workspace_id=task.workspace_id
    )
    if quota < estimated:
        raise SubtitleExportError("insufficient_quota")

    chain = prompt_model_chain(model_cfg, PROMPT_NAME, background=True)
    batches = [cues[i : i + BATCH_SIZE] for i in range(0, len(cues), BATCH_SIZE)]
    semaphore = asyncio.Semaphore(MAX_CONCURRENT_BATCHES)

    async def run(batch: list[SubtitleCue]) -> tuple[list[str], list[dict]]:
        async with semaphore:
            return await _translate_batch(
                engine, prompt_path, model_cfg, chain, batch, LANGUAGES[language]
            )

    try:
        # The first batch runs alone so the rest start on the model that served it.
        results = [await run(batches[0])]
        results.extend(await asyncio.gather(*(run(b) for b in batches[1:])))
    except Exception as exc:
        logger.exception("subtitle_export.translation_failed task=%s", task.uid)
        raise SubtitleExportError("translation_failed") from exc

    texts = [text for batch_texts, _ in results for text in batch_texts]
    metas = [meta for _, batch_metas in results for meta in batch_metas]
    amount = sum(_cost_for(meta) for meta in metas)
    try:
        await finance.meter_cost(
            task.user_id,
            amount,
            meta_data={
                "service": "subtitles",
                "prompt": PROMPT_NAME,
                "language": language,
                "cue_count": len(cues),
                "calls": len(metas),
                "task_uid": task.uid,
            },
            workspace_id=task.workspace_id,
        )
    except Exception as exc:
        finance.log_metering_failure(task.uid, exc, kind="subtitles")
    translated = [
        SubtitleCue(cue.start_ms, cue.end_ms, text)
        for cue, text in zip(cues, texts, strict=True)
    ]
    return translated, amount


async def _translate_batch(
    engine: PromptEngine,
    prompt_path: Path,
    model_cfg: dict,
    chain: ModelChain | None,
    batch: list[SubtitleCue],
    language_name: str,
) -> tuple[list[str], list[dict]]:
    """Translate one batch; a line still missing after retries keeps its text."""
    numbered = "\n".join(f"{n}|{cue.text}" for n, cue in enumerate(batch, 1))
    system, user, _ = engine.generate(
        prompt_path,
        {"language": language_name, "content": numbered, "count": len(batch)},
    )
    found: dict[int, str] = {}
    metas: list[dict] = []
    for _attempt in range(BATCH_ATTEMPTS):
        raw, meta = await call_openrouter(
            system,
            user,
            model=model_cfg.get("model"),
            max_tokens=model_cfg.get("max_tokens"),
            temperature=model_cfg.get("temperature", 0.2),
            fallback_models=chain,
            return_meta=True,
        )
        metas.append(meta)
        for number, text in parse_numbered(raw, len(batch)).items():
            found.setdefault(number, text)
        if len(found) == len(batch):
            break
    missing = len(batch) - len(found)
    if missing:
        logger.warning("subtitle_export.lines_kept_original count=%s", missing)
    return [found.get(n, cue.text) for n, cue in enumerate(batch, 1)], metas


def parse_numbered(raw: str, count: int) -> dict[int, str]:
    """Read ``n|text`` lines; the first non-empty text for each n in 1..count wins."""
    out: dict[int, str] = {}
    for line in (raw or "").splitlines():
        match = _NUMBERED.match(line)
        if not match:
            continue
        number = int(match.group(1))
        text = " ".join(match.group(2).split())
        if 1 <= number <= count and text and number not in out:
            out[number] = text
    return out

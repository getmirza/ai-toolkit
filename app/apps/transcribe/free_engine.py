"""
Free STT fallback: Shenava Koochik ASR sidecar on local CPU.

The sidecar (``stt-shenava`` in the root compose; Persian benchmark WER
0.28, RTF 0.047 with 4 threads on the i5-13500) exposes an OpenAI-compatible
``POST /audio/transcriptions`` and owns decoding and long-audio chunking.
Grace-tier output is not metered (zero cost).
"""

import asyncio
import logging
from dataclasses import dataclass

import httpx

from server.config import Settings
from utils import conditions
from utils.free_fallback.routing import begin_processing

from . import diarizer, services
from .models import TranscribeTask

logger = logging.getLogger(__name__)

PROVIDER = "shenava-koochik"

# Too little text for the audio length means the local model did not
# understand it (2026-10-31: an English X video gave "است است است است" for
# 171 s, 1.4 words a minute). Normal speech is 100+ words a minute; Soniox
# goes under 5 only for music or silence (3 of 360 recent tasks).
MIN_WORDS_PER_MINUTE = 5.0
MIN_SECONDS_FOR_SPEECH_CHECK = 30.0


class UnsupportedLanguageError(RuntimeError):
    """The sidecar heard a language its local models do not know."""

    def __init__(self, language: str, seconds: float = 0.0) -> None:
        """Keep the language the sidecar heard (e.g. "ar") and the audio length."""
        super().__init__(f"unsupported_language: {language}")
        self.language = language
        self.seconds = seconds


class NoClearSpeechError(RuntimeError):
    """The transcript is far too short for the audio: do not deliver it."""

    def __init__(self, words: int, seconds: float) -> None:
        """Keep how many words came back for how many seconds of audio."""
        super().__init__(f"no_clear_speech: {words} words in {seconds:.0f} s")


@dataclass(frozen=True)
class SidecarResult:
    """One sidecar transcription: text, seconds, timed words and its model."""

    text: str
    duration: float
    words: list[dict]
    language: str
    model: str


def check_enough_speech(text: str, duration: float) -> None:
    """Raise NoClearSpeechError when ``text`` is implausibly short for ``duration``."""
    if duration < MIN_SECONDS_FOR_SPEECH_CHECK:
        return
    words = len(text.split())
    if words / (duration / 60) < MIN_WORDS_PER_MINUTE:
        raise NoClearSpeechError(words, duration)


class SidecarAsrEngine:
    """HTTP client for the local OpenAI-compatible ASR sidecar."""

    def __init__(self, base_url: str, *, model: str) -> None:
        """Bind the engine to a sidecar base URL and model id."""
        self.base_url = base_url.rstrip("/")
        self.model = model

    async def transcribe(self, audio: bytes, *, filename: str = "audio") -> str:
        """Return the transcript text for ``audio``."""
        text, _ = await self.transcribe_with_duration(audio, filename=filename)
        return text

    async def transcribe_with_duration(
        self, audio: bytes, *, filename: str = "audio"
    ) -> tuple[str, float]:
        """Return the transcript text and the decoded audio length in seconds."""
        text, duration, _ = await self.transcribe_with_words(audio, filename=filename)
        return text, duration

    async def transcribe_with_words(
        self, audio: bytes, *, filename: str = "audio"
    ) -> tuple[str, float, list[dict]]:
        """
        Return the text, the audio length in seconds, and timed words.

        Words are [{"word", "start", "end"}]; an older sidecar without word
        times returns an empty list and everything else still works.
        """
        result = await self.transcribe_result(audio, filename=filename)
        return result.text, result.duration, result.words

    async def transcribe_result(
        self, audio: bytes, *, filename: str = "audio"
    ) -> SidecarResult:
        """
        Transcribe with the sidecar's language check (Persian or English).

        Raises UnsupportedLanguageError when the audio is in another
        language, and NoClearSpeechError when the text is far too short.
        """
        async with httpx.AsyncClient(
            timeout=Settings.free_fallback_job_timeout_seconds
        ) as client:
            resp = await client.post(
                f"{self.base_url}/audio/transcriptions",
                data={
                    "model": self.model,
                    "language": "auto",
                    "timestamp_granularities[]": "word",
                },
                files={"file": (filename, audio)},
            )
            if resp.status_code == 422:
                refusal = _unsupported_language(resp)
                if refusal:
                    raise UnsupportedLanguageError(*refusal)
            resp.raise_for_status()
            body = resp.json()
        try:
            duration = float(body.get("duration") or 0.0)
        except (TypeError, ValueError):
            duration = 0.0
        duration = max(0.0, duration)
        text = str(body.get("text") or "")
        check_enough_speech(text, duration)
        words = body.get("words")
        return SidecarResult(
            text=text,
            duration=duration,
            words=words if isinstance(words, list) else [],
            # An older sidecar sends neither: it was Persian-only.
            language=str(body.get("language") or "fa"),
            model=str(body.get("model") or self.model),
        )


def _unsupported_language(resp: httpx.Response) -> tuple[str, float] | None:
    """Return (language, audio seconds) of an ``unsupported_language`` 422."""
    try:
        detail = resp.json().get("detail")
    except ValueError:
        return None
    if not isinstance(detail, dict) or detail.get("code") != "unsupported_language":
        return None
    try:
        seconds = max(0.0, float(detail.get("seconds") or 0.0))
    except (TypeError, ValueError):
        seconds = 0.0
    return str(detail.get("language") or "unknown"), seconds


def get_engine() -> SidecarAsrEngine:
    """Build the engine from settings (policy guarantees the URL is set)."""
    return SidecarAsrEngine(
        Settings.free_stt_base_url or "", model=Settings.free_stt_model
    )


def failure_code(exc: BaseException) -> str | None:
    """Return a stable code for the two refusals users are told about."""
    if isinstance(exc, UnsupportedLanguageError):
        return "unsupported_language"
    if isinstance(exc, NoClearSpeechError):
        return "no_clear_speech"
    return None


async def _fail(task: TranscribeTask, exc: BaseException) -> None:
    task.fallback_state = "failed"
    code = failure_code(exc)
    if code is None:
        await services.save_error(task, f"free_fallback_failed: {type(exc).__name__}")
        return
    await services.save_error(task, code, error_message=str(exc))


async def run_free_task(uid: str) -> None:
    """Worker handler: transcribe a queued grace-tier task."""
    task = await TranscribeTask.get_by_uid(uid)
    if task is None or not await begin_processing(task):
        return
    engine = get_engine()
    try:
        async with asyncio.timeout(Settings.free_fallback_job_timeout_seconds):
            if services.is_social_video_url(task.file_url):
                await services._prepare_x_video(task)
            audio = (await task.file_content()).getvalue()
            diarizer.start(task, audio)  # runs while Shenava transcribes
            result = await engine.transcribe_result(audio)
    except Exception as exc:
        logger.exception("free_fallback.stt_failed task=%s", uid)
        await _fail(task, exc)
        return

    text, duration, words = result.text, result.duration, result.words
    task.provider = PROVIDER
    task.model = result.model
    task.fallback_state = "completed"
    if duration > 0 and not task.audio_duration_seconds:
        task.audio_duration_seconds = duration
    speaker_info, finish_speakers = services.sidecar_speakers(
        task, words, audio_seconds=task.audio_duration, engine=PROVIDER
    )
    saved = await services.save_result(
        task, text, usage_amount=0.0, speaker_info=speaker_info
    )
    diarizer.follow_up(saved, finish_speakers)
    await conditions.get_conditions().release_condition(task.uid)

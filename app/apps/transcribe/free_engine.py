"""
Free STT fallback: Shenava Koochik ASR sidecar on local CPU.

The sidecar (``stt-shenava`` in the root compose; Persian benchmark WER
0.28, RTF 0.047 with 4 threads on the i5-13500) exposes an OpenAI-compatible
``POST /audio/transcriptions`` and owns decoding and long-audio chunking.
Grace-tier output is not metered (zero cost).

Several sidecar instances (``FREE_STT_BASE_URLS``) share the load: each job
goes to the instance with the fewest jobs in flight from this process
(ai-toolkit runs as one process). An instance that cannot be reached, or
drops a job, is left out for ``UNAVAILABLE_SECONDS`` and the job is retried
once on another instance. Owner decision, 2026-11-11: up to three instances,
so a short file does not wait behind long ones (load test: a 3 min file took
186 s behind three 60 min files on one instance, 10 s alone).
"""

import asyncio
import logging
import time
from dataclasses import dataclass

import httpx

from server.config import Settings
from utils import conditions
from utils.free_fallback.routing import begin_processing

from . import diarizer, services
from .model_names import MIRZA_STT_TINY
from .models import TranscribeTask
from .subtitles import cues_from_words

logger = logging.getLogger(__name__)

PROVIDER = "shenava-koochik"

# Too little text for the audio length means the local model did not
# understand it (2026-10-31: an English X video gave "است است است است" for
# 171 s, 1.4 words a minute). Normal speech is 100+ words a minute; Soniox
# goes under 5 only for music or silence (3 of 360 recent tasks).
MIN_WORDS_PER_MINUTE = 5.0
MIN_SECONDS_FOR_SPEECH_CHECK = 30.0

# How long an instance that failed at the network level is left out.
UNAVAILABLE_SECONDS = 30.0
# A connection that does not open in this time means the instance is gone.
# Without it the whole job budget (900 s) would pass before the retry.
CONNECT_TIMEOUT_SECONDS = 10.0
# Errors that mean the instance is gone, not that the job is bad: retrying the
# job elsewhere is safe (nothing is billed before a transcript exists). A read
# timeout is not here: the job may still be running there.
_INSTANCE_DOWN = (httpx.NetworkError, httpx.RemoteProtocolError, httpx.ConnectTimeout)

_in_flight: dict[str, int] = {}
_down_until: dict[str, float] = {}


def reset_pool() -> None:
    """Forget all in-flight counts and unavailable marks (tests)."""
    _in_flight.clear()
    _down_until.clear()


def in_flight() -> dict[str, int]:
    """Return the jobs in flight per configured instance."""
    return {url: _in_flight.get(url, 0) for url in _instance_urls()}


def mark_unavailable(url: str) -> None:
    """Leave ``url`` out of the rotation for ``UNAVAILABLE_SECONDS``."""
    _down_until[url] = time.monotonic() + UNAVAILABLE_SECONDS


def _instance_urls() -> list[str]:
    """
    Return the instance URLs; ``free_stt_base_url`` stays the switch.

    The list is used only when it starts with that URL (config derives one
    from the other), so code that sets ``free_stt_base_url`` alone, as tests
    do, still gets exactly that one instance.
    """
    single = (Settings.free_stt_base_url or "").rstrip("/")
    if not single:
        return []
    urls = list(Settings.free_stt_base_urls)
    return urls if urls and urls[0] == single else [single]


def _choose(urls: list[str], tried: list[str]) -> str | None:
    """
    Return the least busy untried instance (ties: first listed), else None.

    Instances marked unavailable are skipped unless nothing else is left, so
    a job is never refused only because every instance failed recently.
    """
    candidates = [url for url in urls if url not in tried]
    if not candidates:
        return None
    now = time.monotonic()
    usable = [url for url in candidates if _down_until.get(url, 0.0) <= now]
    pool = usable or candidates
    # Equal load: prefer the instance that failed longest ago (or never).
    return min(
        pool,
        key=lambda url: (
            _in_flight.get(url, 0),
            _down_until.get(url, 0.0),
            urls.index(url),
        ),
    )


def _loads(urls: list[str]) -> str:
    return ",".join(f"{url}={_in_flight.get(url, 0)}" for url in urls)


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


def check_enough_speech(text: str, duration: float, pieces: int = 0) -> None:
    """
    Raise NoClearSpeechError when ``text`` is implausibly short for ``duration``.

    ``pieces`` is the number of timed words: Chinese or Khmer has no spaces, so
    its whole text counts as one word.
    """
    if duration < MIN_SECONDS_FOR_SPEECH_CHECK:
        return
    words = max(len(text.split()), pieces)
    if words / (duration / 60) < MIN_WORDS_PER_MINUTE:
        raise NoClearSpeechError(words, duration)


# What the sidecar calls the models of ``mirza-stt-tiny``.
TINY_MODEL_PREFIX = "telegram-tinyasr-"


class EngineTooOldError(RuntimeError):
    """The sidecar answered with another model than the one that was asked for."""


class SidecarAsrEngine:
    """HTTP client for the local OpenAI-compatible ASR sidecar."""

    def __init__(
        self, base_url: str, *, model: str, base_urls: list[str] | None = None
    ) -> None:
        """Bind the engine to sidecar instance URLs (first: ``base_url``)."""
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.base_urls = [url.rstrip("/") for url in base_urls or [self.base_url]]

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
        self,
        audio: bytes,
        *,
        filename: str = "audio",
        any_language: bool = False,
        tiny: bool = False,
        language: str | None = None,
    ) -> SidecarResult:
        """
        Transcribe with the sidecar's language check.

        Persian and English only, or with ``any_language`` every language the
        sidecar has a model for. ``tiny`` uses only Telegram's models, for
        ``language`` or the one it hears (``mirza-stt-tiny``).
        Raises UnsupportedLanguageError when the audio is in a language outside those, and NoClearSpeechError when the
        text is far too short.
        The job goes to the least busy instance; if that instance is gone,
        it is retried once on another one.
        """
        form = {
            "language": (language or "auto") if tiny else "auto",
            # An older sidecar ignores these and stays with "auto".
            "any_language": "true" if any_language else "false",
            "engine": "telegram" if tiny else "",
        }
        tried: list[str] = []
        while True:
            # Never None: base_urls is not empty and a retry is only made
            # when another instance is left.
            url = _choose(self.base_urls, tried) or self.base_urls[0]
            tried.append(url)
            try:
                return await self._run_on(url, audio, filename, form)
            except _INSTANCE_DOWN as exc:
                mark_unavailable(url)
                retry = len(tried) < 2 and _choose(self.base_urls, tried) is not None
                logger.warning(
                    "stt_engine.instance_skipped instance=%s error=%s retry=%s "
                    "in_flight=%s",
                    url, type(exc).__name__, retry, _loads(self.base_urls),
                )  # fmt: skip
                if not retry:
                    raise

    async def _run_on(
        self, url: str, audio: bytes, filename: str, form: dict[str, str]
    ) -> SidecarResult:
        """Transcribe on one instance, counting the job while it runs."""
        _in_flight[url] = _in_flight.get(url, 0) + 1
        started = time.monotonic()
        outcome = "error"
        audio_seconds = 0.0
        try:
            result = await self._post(url, audio, filename, form)
        except UnsupportedLanguageError as exc:
            outcome, audio_seconds = "unsupported_language", exc.seconds
            raise
        except NoClearSpeechError:
            outcome = "no_clear_speech"
            raise
        else:
            outcome, audio_seconds = "ok", result.duration
            return result
        finally:
            _in_flight[url] -= 1
            # Wait for a slot inside the instance is part of run_s: the
            # sidecar does not report it separately.
            logger.info(
                "stt_engine.job instance=%s outcome=%s audio_s=%.1f run_s=%.1f "
                "in_flight=%s",
                url, outcome, audio_seconds, time.monotonic() - started,
                _loads(self.base_urls),
            )  # fmt: skip

    async def _post(
        self, url: str, audio: bytes, filename: str, form: dict[str, str]
    ) -> SidecarResult:
        timeout = httpx.Timeout(
            Settings.free_fallback_job_timeout_seconds, connect=CONNECT_TIMEOUT_SECONDS
        )
        async with httpx.AsyncClient(timeout=timeout) as client:
            resp = await client.post(
                f"{url}/audio/transcriptions",
                data={
                    "model": self.model,
                    **form,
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
        words = body.get("words")
        words = words if isinstance(words, list) else []
        if form["engine"] and not str(body.get("model")).startswith(TINY_MODEL_PREFIX):
            # An older sidecar ignores "engine" and writes Persian: never
            # return (or bill) that as the language the caller asked for.
            raise EngineTooOldError(url)
        check_enough_speech(text, duration, len(words))
        return SidecarResult(
            text=text,
            duration=duration,
            words=words,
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


def chosen_models(task: TranscribeTask) -> dict[str, object]:
    """``transcribe_result`` options of a task that named ``mirza-stt-tiny``, else none."""
    if task.mirza_model != MIRZA_STT_TINY:
        return {}
    return {"tiny": True, "language": task.language}


def get_engine() -> SidecarAsrEngine:
    """Build the engine over every configured instance (policy checks one is set)."""
    urls = _instance_urls() or [""]
    return SidecarAsrEngine(urls[0], model=Settings.free_stt_model, base_urls=urls)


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
            # Nobody pays here, so there is no standard model to move to: write
            # every language there is a local model for (owner, 2026-12-31).
            options = chosen_models(task) or {"any_language": True}
            result = await engine.transcribe_result(audio, **options)
    except Exception as exc:
        if failure_code(exc) is None:
            logger.exception("free_fallback.stt_failed task=%s", uid)
        else:
            # An expected refusal (music only, other language): the user is
            # told why and is not charged, so it is not an error to alert on.
            logger.info("free_fallback.stt_refused task=%s reason=%s", uid, exc)
        await _fail(task, exc)
        return

    text, duration, words = result.text, result.duration, result.words
    task.provider = PROVIDER
    task.model = result.model
    task.meta_data = {**(task.meta_data or {}), "stt_language": result.language}
    task.fallback_state = "completed"
    if duration > 0 and not task.audio_duration_seconds:
        task.audio_duration_seconds = duration
    speaker_info, finish_speakers = services.sidecar_speakers(
        task, words, audio_seconds=task.audio_duration, engine=PROVIDER
    )
    saved = await services.save_result(
        task,
        text,
        usage_amount=0.0,
        cues=cues_from_words(words),
        speaker_info=speaker_info,
    )
    diarizer.follow_up(saved, finish_speakers)
    await conditions.get_conditions().release_condition(task.uid)

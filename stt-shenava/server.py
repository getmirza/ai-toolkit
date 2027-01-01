"""
Local CPU speech-to-text: Persian (Shenava Rizeh v1.5) and English (Parakeet).

ai-toolkit's economy tier, free tier and transcription hedge
(apps/transcribe/free_engine.py) post the whole file to
``POST /audio/transcriptions`` and expect ``{"text": ...}``. This server owns
decoding (ffmpeg, any container), long-audio chunking and, with
``language=auto``, the choice of model.

``language``:
- ``fa`` (default, the old contract): the Persian model, always.
- ``en``: the English model.
- ``auto``: a Whisper language check picks Persian or English; any other
  language is answered with HTTP 422 ``unsupported_language`` (nothing is
  transcribed), so the caller can use a model that knows it.
- ``any``: like ``auto``, but any language with a Telegram TinyASR pack is
  written too (see ``tiny_packs``); 422 is left for languages without one.

``engine=telegram`` uses only the Telegram packs, Persian and English too, for
the named ``language`` or, with ``auto``, the one it hears. ``GET /languages``
lists them. A pack is loaded for one job and leaves the memory with it.

Persian runs in ``rizeh-worker`` processes (tinyasr engine, GPL-3.0-or-later; it
cuts the audio at pauses itself, so Persian is not chunked here).

Benchmarks: Persian (benchmarks/persian-asr-2026-09-21, 20 samples) WER 0.252
(Koochik v1.0 had 0.281), RTF 0.022 with 4 threads on the i5-13500 (2026-12-03). English: a 171 s X video in 17 s on
2 threads (lab, 2026-10-31). Language check: see ``choose_language``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import queue
import subprocess
import tempfile
import threading
import time
from collections import Counter
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import sherpa_onnx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

SAMPLE_RATE = 16000
MODEL_DIR = Path(os.getenv("STT_MODEL_DIR", "/models/shenava-rizeh"))
MODEL_NAME = os.getenv("STT_MODEL_NAME", "shenava-rizeh-v1.5")
WORKER_BIN = os.getenv("STT_WORKER_BIN", "/usr/local/bin/rizeh-worker")
EN_MODEL_DIR = Path(os.getenv("STT_EN_MODEL_DIR", "/models/parakeet-tdt-0.6b-v2"))
EN_MODEL_NAME = os.getenv("STT_EN_MODEL_NAME", "parakeet-tdt-0.6b-v2")
LID_MODEL_DIR = Path(os.getenv("STT_LID_MODEL_DIR", "/models/whisper-small"))
# Jobs decoded at the same time, and CPU threads each job uses.
WORKERS = max(1, int(os.getenv("STT_WORKERS", "5")))
THREADS = max(1, int(os.getenv("STT_THREADS", "2")))
# The models run on whole chunks; cut long audio near a quiet point.
CHUNK_MAX_SECONDS = float(os.getenv("STT_CHUNK_MAX_SECONDS", "30"))
CHUNK_MIN_SECONDS = float(os.getenv("STT_CHUNK_MIN_SECONDS", "20"))
FFMPEG_TIMEOUT_SECONDS = float(os.getenv("STT_FFMPEG_TIMEOUT_SECONDS", "300"))
# Word times: a token is about one 80 ms model frame; a word may last at most
# this much longer than its last token before the next word or a pause.
TOKEN_SECONDS = 0.08
WORD_TAIL_SECONDS = 0.6

# Language check: Whisper small looks at up to three 30 s windows spread over
# the file. Lab, 2026-10-31, on 99 recent Mirza files (Soniox transcripts as
# truth): every Persian file with three windows had a Persian vote, all 17
# long English files and all 6 long Arabic files were right; but 9 of 37
# Persian clips under 20 s and a 23 s Persian clip (heard as French) were
# wrong. So a file is sent away from the local models only when all three
# windows were heard and most of them agree on another language.
LID_WINDOW_SECONDS = 29  # Whisper takes under 30 s; 30 logs a warning per window
LID_WINDOW_POSITIONS = (0.1, 0.45, 0.8)
LID_MIN_SAMPLES = SAMPLE_RATE  # one second
# Chunks shorter than this (a split can leave a few ms at the end) are skipped.
MIN_CHUNK_SAMPLES = SAMPLE_RATE // 5  # 0.2 s
SUPPORTED = ("fa", "en")
# English chosen by the check but almost no English text came back: the
# English model writes nothing or a few words on Persian (lab, 2026-10-31),
# so such a file is written again by the Persian model. Real English speech
# is over 100 words a minute.
EN_RECHECK_WORDS_PER_MINUTE = 30.0

# Every other language (language=any): Telegram TinyASR packs and its language
# check. 2026-12-31, FLEURS dev, 12 clips each: Arabic WER 5, Turkish 12,
# German 4, French 7, Russian 9, Urdu 15, Azerbaijani 8, Kurdish 21 (Uzbek 38).
TINY_DIR = Path(os.getenv("STT_TINY_DIR", "/models/tinyasr"))
TINY_BIN = os.getenv("STT_TINY_BIN", "/usr/local/bin/tiny-worker")
# With the language check still under the 900 s ai-toolkit waits for a job.
TINY_TIMEOUT_SECONDS = float(os.getenv("STT_TINY_TIMEOUT_SECONDS", "780"))
TINY_LID_TIMEOUT_SECONDS = 45.0
# 2026-12-31, 230 Persian clips (half cut to 4 s) and 207 FLEURS clips of 18 other languages: at 0.7 the check
# heard no Persian clip with two seconds of speech as another language; at 0.6 it also gave two of 12 Central
# Kurdish clips to Bosnian and Amharic. It rarely knows Central Kurdish or Pashto. A less sure answer goes to
# the Whisper check.
TINY_LID_MIN = 0.7
TINY_LID_MIN_SPEECH_SECONDS = 2.0
# English is in four packs; this one is also the keyboard's, and has Persian beside it.
TINY_ENGLISH_PACK = "en-fa"
# Other names callers use for a pack's language.
TINY_ALIASES = {"ku": "ku-Kurmanji", "kmr": "ku-Kurmanji", "ckb": "ku-Sorani", "nb": "no", "cmn": "zh"}
# Codes whose name in the pack is not the plain code of the language check.
TINY_CODES = {"uz": "uz-Latn", "zh": "zh-Hans", "no": "no-Bokm\u00e5l", "nn": "no-Nynorsk"}

logger = logging.getLogger("stt-shenava")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))

_recognizer: "RizehPool | None" = None
_en_recognizer: "RizehPool | None" = None
_detector: sherpa_onnx.SpokenLanguageIdentification | None = None
_slots = asyncio.Semaphore(WORKERS)


class UnsupportedLanguageError(Exception):
    """The audio is in a language neither local model knows."""

    def __init__(self, language: str, seconds: float) -> None:
        super().__init__(language)
        self.language = language
        self.seconds = seconds


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Load the models before accepting requests."""
    recognizer()
    if english_available():
        english_recognizer()
    if detector_available():
        language_detector()
    logger.info(
        "stt-shenava ready model=%s english=%s lid=%s workers=%s threads=%s",
        MODEL_NAME, english_available(), detector_available(), WORKERS, THREADS,
    )
    yield


app = FastAPI(title="stt-shenava", lifespan=lifespan)


class RizehPool:
    """
    ``WORKERS`` rizeh-worker processes (tinyasr), one job at a time each.

    A worker reads a raw 16 kHz mono s16le file path on stdin and answers one
    JSON line. A worker that died or answered badly is replaced.
    """

    def __init__(self, size: int) -> None:
        self._idle: queue.Queue[subprocess.Popen[str]] = queue.Queue()
        self._lock = threading.Lock()
        for _ in range(size):
            self._idle.put(self._start())

    @staticmethod
    def _start() -> subprocess.Popen[str]:
        proc = subprocess.Popen(  # noqa: S603 - fixed argv
            [WORKER_BIN, str(MODEL_DIR / "model.tzf"), str(MODEL_DIR / "silero_vad.onnx"), str(THREADS)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            encoding="utf-8",
        )
        if (proc.stdout.readline().strip() if proc.stdout else "") != "ready":
            proc.kill()
            raise RuntimeError("rizeh-worker did not start")
        return proc

    def transcribe(self, audio: np.ndarray) -> tuple[str, list[dict[str, object]]]:
        """Persian text and words (with times) for the whole audio."""
        pcm = np.clip(audio * 32768.0, -32768, 32767).astype("<i2")
        proc = self._idle.get()
        try:
            with tempfile.NamedTemporaryFile(suffix=".s16") as raw:
                raw.write(pcm.tobytes())
                raw.flush()
                assert proc.stdin is not None and proc.stdout is not None  # noqa: S101
                proc.stdin.write(raw.name + "\n")
                proc.stdin.flush()
                line = proc.stdout.readline()
            reply = json.loads(line)
            if "error" in reply:
                raise RuntimeError(reply["error"])
        except Exception:
            proc.kill()
            with self._lock:
                proc = self._start()
            raise
        finally:
            self._idle.put(proc)
        words = [{"word": w, "start": start, "end": end} for w, start, end in reply["words"]]
        return str(reply["text"]).strip(), words


def recognizer() -> RizehPool:
    """Start the Persian workers once."""
    global _recognizer
    if _recognizer is None:
        _recognizer = RizehPool(WORKERS)
    return _recognizer


def english_available() -> bool:
    """True when the English model is in the image."""
    return (EN_MODEL_DIR / "encoder.int8.onnx").is_file()


def english_recognizer() -> sherpa_onnx.OfflineRecognizer:
    """Load the English model (NeMo Parakeet TDT, int8) once."""
    global _en_recognizer
    if _en_recognizer is None:
        _en_recognizer = sherpa_onnx.OfflineRecognizer.from_transducer(
            encoder=str(EN_MODEL_DIR / "encoder.int8.onnx"),
            decoder=str(EN_MODEL_DIR / "decoder.int8.onnx"),
            joiner=str(EN_MODEL_DIR / "joiner.int8.onnx"),
            tokens=str(EN_MODEL_DIR / "tokens.txt"),
            num_threads=THREADS,
            sample_rate=SAMPLE_RATE,
            model_type="nemo_transducer",
        )
    return _en_recognizer


def detector_available() -> bool:
    """True when the language-check model is in the image."""
    return (LID_MODEL_DIR / "small-encoder.int8.onnx").is_file()


def language_detector() -> sherpa_onnx.SpokenLanguageIdentification:
    """Load the Whisper language check once."""
    global _detector
    if _detector is None:
        config = sherpa_onnx.SpokenLanguageIdentificationConfig(
            whisper=sherpa_onnx.SpokenLanguageIdentificationWhisperConfig(
                encoder=str(LID_MODEL_DIR / "small-encoder.int8.onnx"),
                decoder=str(LID_MODEL_DIR / "small-decoder.int8.onnx"),
            ),
            num_threads=THREADS,
        )
        _detector = sherpa_onnx.SpokenLanguageIdentification(config)
    return _detector


def tiny_packs() -> dict[str, Path]:
    """Language code to pack file; the file name lists the pack's languages."""
    packs: dict[str, Path] = {}
    for path in sorted(TINY_DIR.glob("*.tzf")):
        # "ku" holds both Kurdish variants, which the language check names apart.
        codes = ["ku-Kurmanji", "ku-Sorani"] if path.stem == "ku" else path.stem.split("-")
        packs.update(dict.fromkeys(codes, path))
    english = TINY_DIR / f"{TINY_ENGLISH_PACK}.tzf"
    if english.is_file():
        packs["en"] = english
    if "no" in packs:
        packs["nn"] = packs["no"]
    return packs


def run_tiny(args: list[str], clips: list[np.ndarray], timeout: float = TINY_TIMEOUT_SECONDS) -> list[dict]:
    """
    Run one tiny-worker over ``clips`` and return its JSON replies.

    A process per job: a pack loads in about half a second, so none of the 36
    packs has to stay in memory. ``_slots`` limits how many run at once.
    """
    with tempfile.TemporaryDirectory() as folder:
        paths = []
        for index, clip in enumerate(clips):
            path = Path(folder) / f"{index}.s16"
            path.write_bytes(np.clip(clip * 32768.0, -32768, 32767).astype("<i2").tobytes())
            paths.append(str(path))
        done = subprocess.run(  # noqa: S603 - fixed argv
            [TINY_BIN, *args],
            input="\n".join(paths) + "\n",
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=timeout,
            check=True,
        )
    try:
        replies = [json.loads(line) for line in done.stdout.splitlines()[1:]]  # after "ready"
    except ValueError as exc:  # our fault: a ValueError would be reported as a bad file
        raise RuntimeError("tiny-worker: reply is not JSON") from exc
    errors = [reply["error"] for reply in replies if "error" in reply]
    if errors or len(replies) != len(clips):
        raise RuntimeError(f"tiny-worker: {len(replies)} of {len(clips)} replies, errors={errors}")
    return replies


def transcribe_tiny(audio: np.ndarray, language: str) -> tuple[str, list[dict[str, object]]]:
    """Text and words of audio in a language with a TinyASR pack."""
    pack = tiny_packs()[language]
    args = [str(pack), str(TINY_DIR / "silero_vad.onnx"), str(THREADS), TINY_CODES.get(language, language)]
    reply = run_tiny(args, [audio])[0]
    words = [{"word": w.strip(), "start": start, "end": end} for w, start, end in reply["words"]]
    return str(reply["text"]).strip(), close_word_gaps([w for w in words if w["word"]])


def tiny_code(requested: str, packs: dict[str, Path]) -> str | None:
    """The pack language for what the caller wrote (``ar``, ``pt-BR``, ``ckb``); None without one."""
    wanted = requested.strip().replace("_", "-").lower()
    known = {code.lower(): code for code in packs} | {k: v for k, v in TINY_ALIASES.items() if v in packs}
    return known.get(wanted) or known.get(wanted.split("-")[0])


def tiny_likeliest(audio: np.ndarray) -> str | None:
    """
    The language Telegram's check finds likeliest over the whole file.

    ``resolve_language`` takes Persian when in doubt, which suits Mirza's own
    users; a caller of 75 languages wants the best guess (2027-01-01: a 6 s Romanian
    clip came back as Persian). It may be a language without a pack (Catalan),
    which the caller refuses; None when the check could not run.
    """
    if len(audio) < LID_MIN_SAMPLES:
        return None
    args = ["lid", str(TINY_DIR / "tinylid.bin"), str(TINY_DIR / "silero_vad.onnx"), str(THREADS)]
    try:
        replies = run_tiny(args, lid_windows(audio), TINY_LID_TIMEOUT_SECONDS)
    except Exception:
        logger.exception("language check failed, asking Whisper")
        _tiny_lid["failed"] += 1
        return None
    likely: Counter[str] = Counter()
    for reply in replies:
        for code, p in reply["top"]:
            likely[code] += p
    return likely.most_common(1)[0][0] if likely else None


def transcribe_telegram(data: bytes, language: str) -> tuple[str, float, list[dict[str, object]], str]:
    """As ``transcribe_bytes``, on the Telegram packs only, whatever the language."""
    packs = tiny_packs()
    named = (language or "auto").strip().lower()
    code = None if named in {"auto", "any"} else tiny_code(named, packs)
    if named not in {"auto", "any"} and code is None:
        raise UnsupportedLanguageError(named, 0.0)  # before the file is decoded
    audio = decode_audio(data)
    seconds = len(audio) / SAMPLE_RATE
    code = code or tiny_likeliest(audio) or resolve_language(audio, "any")[0]
    if code not in packs:
        raise UnsupportedLanguageError(code, seconds)
    if len(audio) < MIN_CHUNK_SAMPLES:
        return "", seconds, [], code
    text, words = transcribe_tiny(audio, code)
    return text, seconds, words, code


# Failed language checks since the start, shown by /health.
_tiny_lid = {"failed": 0}


def tiny_language(audio: np.ndarray) -> str | None:
    """
    The language Telegram's check is sure of; None when it is not.

    A window surely heard as Persian decides for Persian, as in
    ``choose_language``; one that may be Persian leaves it to Whisper.
    """
    if len(audio) < LID_MIN_SAMPLES:
        return None
    args = ["lid", str(TINY_DIR / "tinylid.bin"), str(TINY_DIR / "silero_vad.onnx"), str(THREADS)]
    try:
        replies = run_tiny(args, lid_windows(audio), TINY_LID_TIMEOUT_SECONDS)
    except Exception:  # Persian and English must not depend on this check
        logger.exception("language check failed, asking Whisper")
        _tiny_lid["failed"] += 1
        return None
    tops = [reply["top"][0] for reply in replies if reply["top"]]
    persian = max((p for code, p in tops if code == "fa"), default=None)
    if persian is not None:
        return "fa" if persian >= TINY_LID_MIN else None
    if sum(reply["speech"] for reply in replies) < TINY_LID_MIN_SPEECH_SECONDS:
        return None
    sure = [code for code, p in tops if p >= TINY_LID_MIN and code != "other"]
    if not sure:
        return None
    top, count = Counter(sure).most_common(1)[0]
    return top if count * 2 > len(tops) else None


def decode_audio(data: bytes) -> np.ndarray:
    """
    Decode any ffmpeg-readable input to 16 kHz mono float32.

    The input goes through a temporary file, not a pipe: phone recordings
    (.m4a, .mp4) often keep their index at the end, which ffmpeg reaches only
    by seeking. From a pipe it read them as empty audio (2026-10-31).
    """
    with tempfile.NamedTemporaryFile(suffix=".input") as source:
        source.write(data)
        source.flush()
        proc = subprocess.run(
            [
                "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
                "-i", source.name, "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
                "-f", "s16le", "pipe:1",
            ],
            capture_output=True,
            timeout=FFMPEG_TIMEOUT_SECONDS,
            check=False,
        )
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", "replace").strip()[-300:]
        raise ValueError(f"ffmpeg could not decode the input: {detail}")
    if not proc.stdout:
        raise ValueError("the input has no audio")
    return np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def lid_windows(audio: np.ndarray) -> list[np.ndarray]:
    """Up to three 30 s windows spread over the file (the whole file if short)."""
    window = LID_WINDOW_SECONDS * SAMPLE_RATE
    if len(audio) <= window * 1.5:
        return [audio[:window]]
    return [
        audio[start : start + window]
        for start in (int((len(audio) - window) * at) for at in LID_WINDOW_POSITIONS)
    ]


def detect_votes(audio: np.ndarray) -> list[str]:
    """
    The language Whisper hears in each window, e.g. ["fa", "fa", "en"].

    No votes for under a second of audio: sherpa-onnx crashes the whole
    process (SIGSEGV) on an empty input (lab, 2026-11-01, a file that
    decodes to zero samples).
    """
    if len(audio) < LID_MIN_SAMPLES:
        return []
    detector = language_detector()
    votes = []
    for window in lid_windows(audio):
        stream = detector.create_stream()
        stream.accept_waveform(SAMPLE_RATE, window)
        votes.append(str(detector.compute(stream)))
    return votes


def choose_language(votes: list[str]) -> str:
    """
    Pick the model language from the window votes.

    - Any Persian vote: Persian. Whisper hears Persian as another language
      far more often than the reverse, and Persian is most traffic.
    - Else a majority for English: English (rechecked after transcription,
      see ``transcribe_bytes``).
    - Else, when all three windows were heard, a language most of them agree
      on is returned as is (the caller then refuses it as unsupported).
    - Anything else (one window, split votes): Persian, the old behaviour.
    """
    if not votes or "fa" in votes:
        return "fa"
    top, count = Counter(votes).most_common(1)[0]
    if count * 2 <= len(votes):
        return "fa"
    if top == "en":
        return "en"
    if len(votes) >= len(LID_WINDOW_POSITIONS):
        return top
    return "fa"


def too_little_english(text: str, seconds: float) -> bool:
    """True when the English model wrote far too little for the audio."""
    minutes = max(seconds, 1.0) / 60
    return len(text.split()) / minutes < EN_RECHECK_WORDS_PER_MINUTE


def split_points(audio: np.ndarray) -> list[tuple[int, int]]:
    """
    Return (start, end) sample ranges of at most CHUNK_MAX_SECONDS.

    Each cut lands on the quietest 100 ms frame between CHUNK_MIN_SECONDS and
    CHUNK_MAX_SECONDS after the previous cut, so words are rarely split.
    """
    total = len(audio)
    max_len = int(CHUNK_MAX_SECONDS * SAMPLE_RATE)
    min_len = int(CHUNK_MIN_SECONDS * SAMPLE_RATE)
    frame = SAMPLE_RATE // 10
    ranges, start = [], 0
    while total - start > max_len:
        window = audio[start + min_len : start + max_len]
        frames = len(window) // frame
        energy = np.square(window[: frames * frame].reshape(frames, frame)).mean(axis=1)
        cut = start + min_len + int(np.argmin(energy)) * frame + frame // 2
        ranges.append((start, cut))
        start = cut
    if total - start > 0:
        ranges.append((start, total))
    return ranges


def transcribe_samples(
    audio: np.ndarray, language: str = "fa"
) -> tuple[str, list[dict[str, object]]]:
    """Transcribe in order; return the joined text and its words."""
    if language not in SUPPORTED:
        return transcribe_tiny(audio, language)
    if language != "en":
        pcm = audio if len(audio) >= MIN_CHUNK_SAMPLES else np.zeros(0, dtype=np.float32)
        if not len(pcm):
            return "", []
        text, words = recognizer().transcribe(pcm)
        return text, close_word_gaps(words)  # tinyasr word ends are short, like the old token times
    model = english_recognizer()
    parts = []
    words: list[dict[str, object]] = []
    for start, end in split_points(audio):
        if end - start < MIN_CHUNK_SAMPLES:
            continue  # nothing to hear, and near-empty input can crash sherpa-onnx
        stream = model.create_stream()
        stream.accept_waveform(SAMPLE_RATE, audio[start:end])
        model.decode_stream(stream)
        text = stream.result.text.strip()
        if text:
            parts.append(text)
        words.extend(chunk_words(stream.result, start / SAMPLE_RATE))
    return " ".join(parts), close_word_gaps(words)


def chunk_words(result: object, offset_seconds: float) -> list[dict[str, object]]:
    """
    Join one chunk's tokens into words with their start and end times.

    Both models give each token its start time; a token that begins with a
    space (or "▁") starts a new word. ``offset_seconds`` is where the chunk
    starts in the file.
    """
    words: list[dict[str, object]] = []
    tokens = getattr(result, "tokens", None) or []
    times = getattr(result, "timestamps", None) or []
    for token, start in zip(tokens, times, strict=False):
        piece = str(token).replace("▁", " ")
        at = round(offset_seconds + float(start), 2)
        if piece.startswith(" ") or not words:
            words.append({"word": piece.strip(), "start": at, "end": at})
        else:
            words[-1]["word"] = f"{words[-1]['word']}{piece}"
        words[-1]["end"] = round(at + TOKEN_SECONDS, 2)
    return [word for word in words if word["word"]]


def close_word_gaps(words: list[dict[str, object]]) -> list[dict[str, object]]:
    """
    Let each word last until the next one starts (at most WORD_TAIL_SECONDS).

    Token times mark where a token begins, so a word's true end is unknown;
    this keeps words touching inside a sentence and short before a pause.
    """
    for word, following in zip(words, words[1:], strict=False):
        tail = float(word["end"]) + WORD_TAIL_SECONDS
        word["end"] = round(max(float(word["end"]), min(float(following["start"]), tail)), 2)
    return words


def resolve_language(audio: np.ndarray, requested: str) -> tuple[str, list[str]]:
    """
    Turn the requested language into the model language, with the votes.

    Raises UnsupportedLanguageError when ``auto`` hears another language, or
    ``any`` one without a TinyASR pack.
    """
    requested = (requested or "fa").strip().lower()
    packs: dict[str, Path] = {}
    if requested == "any":
        packs = tiny_packs()
        sure = tiny_language(audio) if packs else None
        if sure in packs or sure in SUPPORTED:
            return ("fa" if sure == "en" and not english_available() else sure), [sure]
        requested = "auto"
    if requested == "en" and english_available():
        return "en", []
    if requested != "auto" or not detector_available():
        return "fa", []
    votes = detect_votes(audio)
    language = choose_language(votes)
    if language == "en" and not english_available():
        language = "fa"
    if language not in SUPPORTED and language not in packs:
        raise UnsupportedLanguageError(language, len(audio) / SAMPLE_RATE)
    return language, votes


def transcribe_bytes(
    data: bytes, language: str = "fa"
) -> tuple[str, float, list[dict[str, object]], str]:
    """Return (text, audio seconds, words with times, model language)."""
    audio = decode_audio(data)
    seconds = len(audio) / SAMPLE_RATE
    chosen, votes = resolve_language(audio, language)
    text, words = transcribe_samples(audio, chosen)
    if votes and chosen == "en" and too_little_english(text, seconds):
        logger.info("english recheck: %d words in %.0f s, writing as Persian", len(text.split()), seconds)
        chosen = "fa"
        text, words = transcribe_samples(audio, chosen)
    if votes:
        logger.info("language votes=%s chosen=%s", ",".join(votes), chosen)
    return text, seconds, words, chosen


def model_name(language: str) -> str:
    """The model id reported for a model language."""
    if language not in SUPPORTED:
        return f"telegram-tinyasr-{language}"
    return EN_MODEL_NAME if language == "en" else MODEL_NAME


@app.get("/health")
def health() -> dict[str, object]:
    """Liveness and the active settings."""
    return {
        "status": "ok",
        "model": MODEL_NAME,
        "english_model": EN_MODEL_NAME if english_available() else None,
        "language_check": detector_available(),
        "other_languages": len(tiny_packs()),
        "language_check_failures": _tiny_lid["failed"],
        "workers": WORKERS,
        "threads": THREADS,
    }


@app.get("/languages")
@app.get("/v1/languages")
def languages() -> dict[str, object]:
    """The languages of ``engine=telegram`` and the pack each one loads, on demand."""
    return {
        "object": "list",
        "data": [
            {"id": code, "pack": path.stem, "megabytes": round(path.stat().st_size / 1e6)}
            for code, path in sorted(tiny_packs().items())
        ],
    }


@app.post("/audio/transcriptions")
@app.post("/v1/audio/transcriptions")
async def transcriptions(
    file: UploadFile = File(...),
    model: str = Form(MODEL_NAME),  # noqa: ARG001 - accepted for API compatibility
    language: str = Form("fa"),
    any_language: bool = Form(False),  # a server without this field reads language alone
    engine: str = Form(""),  # "telegram": only its packs
    timestamp_granularities: list[str] | None = Form(
        None, alias="timestamp_granularities[]"
    ),
) -> dict[str, object]:
    """
    OpenAI-style transcription; waits for a free slot instead of failing.

    Send ``timestamp_granularities[]=word`` (as OpenAI does) to also get
    ``words``: [{"word", "start", "end"}] in seconds. The reply's
    ``language`` and ``model`` say which model wrote the text.
    """
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="empty file")
    async with _slots:
        started = time.perf_counter()
        try:
            if engine == "telegram":
                text, seconds, words, chosen = await asyncio.to_thread(transcribe_telegram, data, language)
            else:
                text, seconds, words, chosen = await asyncio.to_thread(
                    transcribe_bytes, data, "any" if any_language else language
                )
        except UnsupportedLanguageError as exc:
            logger.info("unsupported language=%s audio_seconds=%.1f", exc.language, exc.seconds)
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "unsupported_language",
                    "language": exc.language,
                    "seconds": round(exc.seconds, 3),
                },
            ) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    elapsed = time.perf_counter() - started
    logger.info(
        "transcribed language=%s engine=%s audio_seconds=%.1f elapsed=%.1f rtf=%.3f chars=%d",
        chosen, engine or "default", seconds, elapsed, elapsed / seconds if seconds else 0, len(text),
    )
    body: dict[str, object] = {
        "text": text,
        "duration": round(seconds, 3),
        "model": f"telegram-tinyasr-{chosen}" if engine == "telegram" else model_name(chosen),
        "language": chosen,
    }
    if "word" in (timestamp_granularities or []):
        body["words"] = words
    return body

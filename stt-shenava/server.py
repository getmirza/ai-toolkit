"""
Free STT engine: Shenava Koochik (Persian, CPU) behind an OpenAI-style API.

ai-toolkit's free tier (apps/transcribe/free_engine.py) posts the whole file to
``POST /audio/transcriptions`` and expects ``{"text": ...}``. This server owns
decoding (ffmpeg, any container) and long-audio chunking.

Benchmark (benchmarks/persian-asr-2026-09-21, 20 Persian samples): WER 0.28,
RTF 0.047 with 4 threads on the i5-13500.
"""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import numpy as np
import sherpa_onnx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile

SAMPLE_RATE = 16000
MODEL_DIR = Path(os.getenv("STT_MODEL_DIR", "/models/shenava-koochik"))
MODEL_NAME = os.getenv("STT_MODEL_NAME", "shenava-koochik-v1.0")
# Jobs decoded at the same time, and CPU threads each job uses.
WORKERS = max(1, int(os.getenv("STT_WORKERS", "5")))
THREADS = max(1, int(os.getenv("STT_THREADS", "2")))
# The CTC model runs on whole chunks; cut long audio near a quiet point.
CHUNK_MAX_SECONDS = float(os.getenv("STT_CHUNK_MAX_SECONDS", "30"))
CHUNK_MIN_SECONDS = float(os.getenv("STT_CHUNK_MIN_SECONDS", "20"))
FFMPEG_TIMEOUT_SECONDS = float(os.getenv("STT_FFMPEG_TIMEOUT_SECONDS", "300"))
# Word times: a token is about one 80 ms model frame; a word may last at most
# this much longer than its last token before the next word or a pause.
TOKEN_SECONDS = 0.08
WORD_TAIL_SECONDS = 0.6

logger = logging.getLogger("stt-shenava")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))

_recognizer: sherpa_onnx.OfflineRecognizer | None = None
_slots = asyncio.Semaphore(WORKERS)


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Load the model before accepting requests."""
    recognizer()
    logger.info("stt-shenava ready model=%s workers=%s threads=%s", MODEL_NAME, WORKERS, THREADS)
    yield


app = FastAPI(title="stt-shenava", lifespan=lifespan)


def recognizer() -> sherpa_onnx.OfflineRecognizer:
    """Load the model once; sessions are shared across worker threads."""
    global _recognizer
    if _recognizer is None:
        _recognizer = sherpa_onnx.OfflineRecognizer.from_nemo_ctc(
            model=str(MODEL_DIR / "model.onnx"),
            tokens=str(MODEL_DIR / "tokens.txt"),
            num_threads=THREADS,
            sample_rate=SAMPLE_RATE,
            feature_dim=80,
            decoding_method="greedy_search",
        )
    return _recognizer


def decode_audio(data: bytes) -> np.ndarray:
    """Decode any ffmpeg-readable input to 16 kHz mono float32."""
    proc = subprocess.run(
        [
            "ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error",
            "-i", "pipe:0", "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE),
            "-f", "s16le", "pipe:1",
        ],
        input=data,
        capture_output=True,
        timeout=FFMPEG_TIMEOUT_SECONDS,
        check=False,
    )
    if proc.returncode != 0:
        detail = proc.stderr.decode("utf-8", "replace").strip()[-300:]
        raise ValueError(f"ffmpeg could not decode the input: {detail}")
    return np.frombuffer(proc.stdout, dtype=np.int16).astype(np.float32) / 32768.0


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


def transcribe_samples(audio: np.ndarray) -> tuple[str, list[dict[str, object]]]:
    """Transcribe every chunk in order; return the joined text and its words."""
    model = recognizer()
    parts = []
    words: list[dict[str, object]] = []
    for start, end in split_points(audio):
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

    The CTC model gives each token its start time; a token that begins with a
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


def transcribe_bytes(data: bytes) -> tuple[str, float, list[dict[str, object]]]:
    """Return (text, audio seconds, words with times) for an encoded file."""
    audio = decode_audio(data)
    text, words = transcribe_samples(audio)
    return text, len(audio) / SAMPLE_RATE, words


@app.get("/health")
def health() -> dict[str, object]:
    """Liveness and the active settings."""
    return {"status": "ok", "model": MODEL_NAME, "workers": WORKERS, "threads": THREADS}


@app.post("/audio/transcriptions")
@app.post("/v1/audio/transcriptions")
async def transcriptions(
    file: UploadFile = File(...),
    model: str = Form(MODEL_NAME),  # noqa: ARG001 - accepted for API compatibility
    language: str = Form("fa"),  # noqa: ARG001 - the model is Persian-only
    timestamp_granularities: list[str] | None = Form(
        None, alias="timestamp_granularities[]"
    ),
) -> dict[str, object]:
    """
    OpenAI-style transcription; waits for a free slot instead of failing.

    Send ``timestamp_granularities[]=word`` (as OpenAI does) to also get
    ``words``: [{"word", "start", "end"}] in seconds.
    """
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="empty file")
    async with _slots:
        started = time.perf_counter()
        try:
            text, seconds, words = await asyncio.to_thread(transcribe_bytes, data)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    elapsed = time.perf_counter() - started
    logger.info(
        "transcribed audio_seconds=%.1f elapsed=%.1f rtf=%.3f chars=%d",
        seconds, elapsed, elapsed / seconds if seconds else 0, len(text),
    )
    body: dict[str, object] = {
        "text": text,
        "duration": round(seconds, 3),
        "model": MODEL_NAME,
    }
    if "word" in (timestamp_granularities or []):
        body["words"] = words
    return body

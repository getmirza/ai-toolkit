"""
Speaker diarization: who spoke when, on local CPU.

Model: NVIDIA Nemotron-3-Diarization (up to 8 speakers, OpenMDW licence,
commercial use allowed). ai-toolkit posts the whole audio file to
``POST /diarize`` and gets back speaker turns; it then gives each transcribed
word the speaker of the turn it falls in (apps/transcribe/speakers.py).

The audio runs through the model in 27-second chunks with the model's own
speaker cache, so memory stays flat for any file length and the same speaker
keeps the same number across the whole file.

Measured on the i5-13500 (docs/DIARIZATION_RESEARCH_2026-10.md): a 10-minute
file in about 25 s with 8 threads; on two Persian radio programs with three or
four guests it separated every speaker, where Soniox merged similar voices.
"""

from __future__ import annotations

import asyncio
import logging
import os
import subprocess
import tempfile
import time
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from transformers import AutoModelForAudioFrameClassification, AutoProcessor

SAMPLE_RATE = 16000
MODEL_DIR = Path(os.getenv("DIAR_MODEL_DIR", "/models/nemotron-3-diarization"))
MODEL_NAME = os.getenv("DIAR_MODEL_NAME", "nemotron-3-diarization")
# Files diarized at the same time, and CPU threads each one uses.
WORKERS = max(1, int(os.getenv("DIAR_WORKERS", "1")))
THREADS = max(1, int(os.getenv("DIAR_THREADS", "6")))
FFMPEG_TIMEOUT_SECONDS = float(os.getenv("DIAR_FFMPEG_TIMEOUT_SECONDS", "300"))

# Chunk sizes in 80 ms model frames: (chunk, right context). 340 + 40 frames is
# NVIDIA's "offline" preset (27.2 s chunks, 3.2 s look-ahead); the three small
# ones are the model card's live presets, kept for the coming WebSocket service.
STREAMING_MODES = {
    "file": [340, 40],
    "low_latency": [9, 4],
    "very_low_latency": [6, 2],
    "ultra_low_latency": [3, 1],
}

logger = logging.getLogger("stt-diarizer")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))

_model: Any = None
_slots = asyncio.Semaphore(WORKERS)


def load_model() -> tuple[Any, Any]:
    """Load the model once; it is read-only and shared by all requests."""
    global _model
    if _model is None:
        torch.set_num_threads(THREADS)
        processor = AutoProcessor.from_pretrained(
            str(MODEL_DIR), streaming_modes=STREAMING_MODES
        )
        model = AutoModelForAudioFrameClassification.from_pretrained(str(MODEL_DIR))
        _model = (processor, model.eval())
    return _model


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncIterator[None]:
    """Load the model before accepting requests."""
    load_model()
    logger.info(
        "stt-diarizer ready model=%s workers=%s threads=%s",
        MODEL_NAME,
        WORKERS,
        THREADS,
    )
    yield


app = FastAPI(title="stt-diarizer", lifespan=lifespan)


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
            ],  # fmt: skip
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


def chunk_inputs(processor: Any, audio: np.ndarray) -> Iterator[Any]:
    """
    Yield the model inputs of each chunk, in order.

    This is the model card's streaming loop: the processor decides where each
    chunk starts so the chunks overlap by exactly the look-ahead it needs.
    """
    yield processor(
        audio[: processor.num_samples_first_audio_chunk],
        sampling_rate=SAMPLE_RATE,
        is_streaming=True,
        is_first_audio_chunk=True,
    )
    mel_frame = processor.num_mel_frames_per_step
    start = processor.audio_chunk_start(mel_frame)
    while (end := start + processor.num_samples_per_audio_chunk) <= len(audio):
        yield processor(
            audio[start:end],
            sampling_rate=SAMPLE_RATE,
            is_streaming=True,
            is_first_audio_chunk=False,
        )
        mel_frame += processor.num_mel_frames_per_step
        start = processor.audio_chunk_start(mel_frame)
    yield processor(
        audio[start:],
        sampling_rate=SAMPLE_RATE,
        is_streaming=True,
        is_first_audio_chunk=False,
        is_last_audio_chunk=True,
    )


def raw_turns(audio: np.ndarray) -> list[dict[str, Any]]:
    """Run the model; returns its turns: [{"Start": s, "End": s, "Speaker": n}]."""
    processor, model = load_model()
    processor.set_streaming_mode("file")
    speaker_cache, logits = None, []
    with torch.inference_mode():
        for inputs in chunk_inputs(processor, audio):
            outputs = model(**inputs, speaker_cache=speaker_cache)
            logits.append(outputs.logits)
            speaker_cache = outputs.speaker_cache
    return processor.extract_speaker_dict(torch.cat(logits, dim=1))[0]


def number_speakers(turns: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """
    Sort turns by time and number speakers 1, 2, ... by first appearance.

    The model's own channel numbers start at 0 and are not in time order.
    """
    numbers: dict[int, int] = {}
    out = []
    for turn in sorted(turns, key=lambda t: (t["Start"], t["End"])):
        start, end = round(float(turn["Start"]), 2), round(float(turn["End"]), 2)
        if end <= start:
            continue
        speaker = numbers.setdefault(int(turn["Speaker"]), len(numbers) + 1)
        out.append({"start": start, "end": end, "speaker": speaker})
    return out


def diarize_bytes(data: bytes) -> tuple[list[dict[str, Any]], float]:
    """Return (turns, audio seconds) for an encoded file."""
    audio = decode_audio(data)
    seconds = len(audio) / SAMPLE_RATE
    if seconds < 0.5:  # too short for the model's first chunk to mean anything
        return [], seconds
    return number_speakers(raw_turns(audio)), seconds


@app.get("/health")
def health() -> dict[str, object]:
    """Liveness and the active settings."""
    return {"status": "ok", "model": MODEL_NAME, "workers": WORKERS, "threads": THREADS}


@app.post("/diarize")
async def diarize(file: UploadFile = File(...)) -> dict[str, object]:
    """Who spoke when; waits for a free slot instead of failing."""
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="empty file")
    async with _slots:
        started = time.perf_counter()
        try:
            turns, seconds = await asyncio.to_thread(diarize_bytes, data)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    elapsed = time.perf_counter() - started
    num_speakers = len({turn["speaker"] for turn in turns})
    logger.info(
        "diarized audio_seconds=%.1f elapsed=%.1f rtf=%.3f speakers=%d turns=%d",
        seconds,
        elapsed,
        elapsed / seconds if seconds else 0,
        num_speakers,
        len(turns),
    )
    return {
        "duration": round(seconds, 3),
        "num_speakers": num_speakers,
        "turns": turns,
        "model": MODEL_NAME,
    }

"""Shrink large downloaded media to speech-grade audio before the Soniox upload.

Soniox closes the upload connection of very large files (2026-11-03: a 1.37 GB
Drive video dropped after ~34 s). Speech needs a small fraction of that, so
files above ``LARGE_UPLOAD_BYTES`` are reduced to mono mp3 first.
"""

import asyncio
import logging
import tempfile
from io import BytesIO
from pathlib import Path

LARGE_UPLOAD_BYTES = 100 * 1024 * 1024
SPEECH_SAMPLE_RATE = "16000"
SPEECH_BITRATE = "48k"
FFMPEG_TIMEOUT_SECONDS = 900
_SLOTS = asyncio.Semaphore(2)


class AudioExtractError(RuntimeError):
    """ffmpeg could not extract audio from the download."""

logger = logging.getLogger(__name__)


def needs_extraction(size_bytes: int) -> bool:
    """Return whether a download is too big to upload to Soniox as is."""
    return size_bytes > LARGE_UPLOAD_BYTES


async def extract_speech_audio(source: BytesIO) -> BytesIO:
    """Return mono mp3 speech audio extracted from ``source`` (audio or video)."""
    with tempfile.TemporaryDirectory(prefix="stt-extract-") as directory:
        src = Path(directory) / "source"
        dst = Path(directory) / "speech.mp3"
        src.write_bytes(source.getbuffer())
        async with _SLOTS:
            await _ffmpeg(src, dst)
        data = dst.read_bytes()
    logger.info("Extracted speech audio %d -> %d bytes", source.getbuffer().nbytes, len(data))
    return BytesIO(data)


async def _ffmpeg(src: Path, dst: Path) -> None:
    process = await asyncio.create_subprocess_exec(
        "ffmpeg", "-y", "-v", "error", "-i", str(src), "-vn", "-ac", "1",
        "-ar", SPEECH_SAMPLE_RATE, "-c:a", "libmp3lame", "-b:a", SPEECH_BITRATE,
        str(dst),
        stdout=asyncio.subprocess.DEVNULL,
        stderr=asyncio.subprocess.PIPE,
    )  # fmt: skip
    try:
        _, stderr = await asyncio.wait_for(process.communicate(), FFMPEG_TIMEOUT_SECONDS)
    except TimeoutError:
        process.kill()
        raise AudioExtractError("ffmpeg timeout") from None
    if process.returncode != 0:
        logger.warning("ffmpeg failed: %s", stderr.decode(errors="replace")[-300:])
        raise AudioExtractError("ffmpeg failed")

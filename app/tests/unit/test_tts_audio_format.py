"""Unit tests for TTS audio format helpers (Gemini PCM + ffmpeg conversion)."""

from __future__ import annotations

from unittest.mock import patch

from apps.texttospeech.audio_format import (
    encode_tts_audio,
    is_gemini_tts_model,
    upstream_response_format,
)


def test_is_gemini_tts_model_true_for_preview() -> None:
    assert is_gemini_tts_model("google/gemini-3.1-flash-tts-preview") is True


def test_is_gemini_tts_model_case_insensitive() -> None:
    assert is_gemini_tts_model("Google/Gemini-3.1-Flash-TTS-Preview") is True


def test_is_gemini_tts_model_false_for_other_tts() -> None:
    assert is_gemini_tts_model("openai/gpt-5.6-luna-tts") is False


def test_upstream_format_gemini_always_pcm() -> None:
    for requested in ("mp3", "wav", "ogg", "opus", "pcm"):
        assert (
            upstream_response_format(
                "google/gemini-3.1-flash-tts-preview", requested
            )
            == "pcm"
        )


def test_upstream_format_non_gemini_unchanged() -> None:
    assert upstream_response_format("openai/gpt-5.6-luna-tts", "mp3") == "mp3"


def test_encode_gemini_pcm_passthrough() -> None:
    raw = b"\x00\x01\x02\x03"
    encoded, fmt = encode_tts_audio(
        raw,
        model="google/gemini-3.1-flash-tts-preview",
        requested_format="pcm",
    )
    assert encoded == raw
    assert fmt == "pcm"


def test_encode_gemini_mp3_converts_via_ffmpeg() -> None:
    with patch(
        "apps.texttospeech.audio_format._ffmpeg_pcm_to_container",
        return_value=b"MP3DATA",
    ) as convert:
        encoded, fmt = encode_tts_audio(
            b"\x00\x01",
            model="google/gemini-3.1-flash-tts-preview",
            requested_format="mp3",
        )

    convert.assert_called_once_with(
        b"\x00\x01",
        output_format="mp3",
        sample_rate=24000,
        channels=1,
    )
    assert encoded == b"MP3DATA"
    assert fmt == "mp3"


def test_encode_gemini_wav_converts_via_ffmpeg() -> None:
    with patch(
        "apps.texttospeech.audio_format._ffmpeg_pcm_to_container",
        return_value=b"WAVDATA",
    ) as convert:
        encoded, fmt = encode_tts_audio(
            b"\x00\x01",
            model="google/gemini-3.1-flash-tts-preview",
            requested_format="wav",
        )

    convert.assert_called_once_with(
        b"\x00\x01",
        output_format="wav",
        sample_rate=24000,
        channels=1,
    )
    assert encoded == b"WAVDATA"
    assert fmt == "wav"


def test_encode_non_gemini_passthrough() -> None:
    raw = b"mp3-bytes"
    with patch("apps.texttospeech.audio_format._ffmpeg_pcm_to_container") as convert:
        encoded, fmt = encode_tts_audio(
            raw,
            model="openai/gpt-5.6-luna-tts",
            requested_format="mp3",
        )

    convert.assert_not_called()
    assert encoded == raw
    assert fmt == "mp3"

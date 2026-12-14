"""Unit tests for TTS audio format helpers (Gemini PCM + ffmpeg conversion)."""

from __future__ import annotations

import array
import math
from unittest.mock import patch

from apps.texttospeech.audio_format import (
    encode_tts_audio,
    is_gemini_tts_model,
    trim_trailing_burst,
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


# --- trailing noise burst (Gemini 3.8 samples ended with a loud ~170 ms click) ---

_SR = 24000


def _tone(seconds: float, amp: float, freq: float = 220.0) -> array.array:
    n = int(_SR * seconds)
    return array.array(
        "h", (int(amp * 32767 * math.sin(2 * math.pi * freq * i / _SR)) for i in range(n))
    )


def _pcm(*parts: array.array) -> bytes:
    out = array.array("h")
    for p in parts:
        out.extend(p)
    return out.tobytes()


def _speech_then_decay() -> list[array.array]:
    # 1.5 s of speech (~-26 dB), then a 0.2 s quiet decay (~-50 dB).
    return [_tone(1.5, 0.05), _tone(0.2, 0.003)]


def _burst() -> list[array.array]:
    # Shape seen in the blog samples: 40 ms loud, 30 ms gap, 90 ms loud (~-6 dB).
    return [_tone(0.04, 0.5), _tone(0.03, 0.002), _tone(0.09, 0.45)]


def test_trim_trailing_burst_removes_loud_end_click() -> None:
    clean = _pcm(*_speech_then_decay())
    dirty = _pcm(*_speech_then_decay(), *_burst())
    out, trimmed = trim_trailing_burst(dirty, _SR)
    assert abs(trimmed - 0.16) < 0.011
    assert len(out) == len(clean)  # cut exactly where the burst starts


def test_trim_trailing_burst_keeps_clean_audio_untouched() -> None:
    clean = _pcm(*_speech_then_decay())
    out, trimmed = trim_trailing_burst(clean, _SR)
    assert out == clean
    assert trimmed == 0.0


def test_trim_trailing_burst_keeps_speech_that_ends_loud_without_gap() -> None:
    # A sentence cut off while still loud has no quiet gap before the end: keep it.
    loud_end = _pcm(_tone(2.0, 0.2))
    out, trimmed = trim_trailing_burst(loud_end, _SR)
    assert out == loud_end
    assert trimmed == 0.0


def test_trim_trailing_burst_keeps_real_last_word_after_long_pause() -> None:
    # Loud audio that starts more than 300 ms before the end is speech, not a click.
    pcm = _pcm(_tone(1.5, 0.05), _tone(0.3, 0.003), _tone(0.6, 0.4))
    out, trimmed = trim_trailing_burst(pcm, _SR)
    assert out == pcm
    assert trimmed == 0.0


def test_trim_trailing_burst_keeps_short_last_word_that_fades_out() -> None:
    # A short loud word after a pause, inside the last 300 ms, but fading to silence.
    word = _pcm(_tone(0.1, 0.3), _tone(0.05, 0.05), _tone(0.05, 0.002))
    pcm = _pcm(_tone(1.5, 0.05), _tone(0.15, 0.003), word)
    out, trimmed = trim_trailing_burst(pcm, _SR)
    assert out == pcm
    assert trimmed == 0.0


def test_trim_trailing_burst_removes_burst_after_loud_speech_tail() -> None:
    # Real case (2-mixed): the speech tail is quiet but not silent before the click.
    parts = [_tone(1.5, 0.12), _tone(0.1, 0.004), *_burst()]
    out, trimmed = trim_trailing_burst(_pcm(*parts), _SR)
    assert abs(trimmed - 0.16) < 0.011


def test_trim_trailing_burst_keeps_word_that_precedes_the_click() -> None:
    # Reviewer case: a real 100 ms word ends 200 ms before the end, then the click.
    parts = [_tone(1.5, 0.05), _tone(0.05, 0.003), _tone(0.1, 0.3), _tone(0.2, 0.003), *_burst()]
    out, trimmed = trim_trailing_burst(_pcm(*parts), _SR)
    assert abs(trimmed - 0.16) < 0.011
    assert len(out) == len(_pcm(*parts[:-3]))


def test_trim_trailing_burst_odd_length_and_other_rates() -> None:
    dirty = _pcm(*_speech_then_decay(), *_burst()) + b"\x01"
    out, trimmed = trim_trailing_burst(dirty, _SR)
    assert trimmed > 0.1
    assert trim_trailing_burst(dirty, 0) == (dirty, 0.0)


def test_encode_skips_trim_for_stereo_and_survives_guard_errors() -> None:
    dirty = _pcm(*_speech_then_decay(), *_burst())
    audio, _ = encode_tts_audio(
        dirty, model="google/gemini-3.8-flash-lite-tts", requested_format="pcm", channels=2
    )
    assert audio == dirty
    with patch("apps.texttospeech.audio_format.trim_trailing_burst", side_effect=RuntimeError("x")):
        audio, fmt = encode_tts_audio(
            dirty, model="google/gemini-3.8-flash-lite-tts", requested_format="pcm"
        )
    assert (audio, fmt) == (dirty, "pcm")


def test_trim_trailing_burst_handles_empty_and_tiny_input() -> None:
    assert trim_trailing_burst(b"", _SR) == (b"", 0.0)
    tiny = _pcm(_tone(0.1, 0.5))
    assert trim_trailing_burst(tiny, _SR) == (tiny, 0.0)


def test_trim_trailing_burst_never_trims_below_half_a_second() -> None:
    short = _pcm(_tone(0.2, 0.003), *_burst())  # 0.2 s quiet + click = 0.36 s
    out, trimmed = trim_trailing_burst(short, _SR)
    assert out == short
    assert trimmed == 0.0


def test_encode_gemini_pcm_trims_click_before_container() -> None:
    dirty = _pcm(*_speech_then_decay(), *_burst())
    with patch(
        "apps.texttospeech.audio_format._ffmpeg_pcm_to_container",
        return_value=b"mp3-bytes",
    ) as ffmpeg:
        audio, fmt = encode_tts_audio(
            dirty, model="google/gemini-3.8-flash-lite-tts", requested_format="mp3"
        )
    assert (audio, fmt) == (b"mp3-bytes", "mp3")
    sent = ffmpeg.call_args.args[0]
    assert len(sent) < len(dirty)
    assert len(sent) == len(_pcm(*_speech_then_decay()))


def test_encode_gemini_raw_pcm_request_is_also_trimmed() -> None:
    dirty = _pcm(*_speech_then_decay(), *_burst())
    audio, fmt = encode_tts_audio(
        dirty, model="google/gemini-3.8-flash-lite-tts", requested_format="pcm"
    )
    assert fmt == "pcm"
    assert len(audio) == len(_pcm(*_speech_then_decay()))

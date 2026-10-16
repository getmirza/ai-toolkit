"""Tests for timestamped transcript subtitle export."""

import pytest

from apps.transcribe.subtitles import (
    SubtitleCue,
    format_srt,
    format_vtt,
    parse_timestamp,
    parse_timestamped_transcript,
)


def test_parse_timestamp_to_milliseconds() -> None:
    assert parse_timestamp("[01:02:03.456]") == 3_723_456


def test_parse_soniox_transcript_and_generate_srt_vtt() -> None:
    transcript = """[00:00:01.200] سلام به همه
[00:00:02.450] جلسه را شروع می‌کنیم."""
    cues = parse_timestamped_transcript(transcript)

    assert cues == [
        SubtitleCue(1200, 2450, "سلام به همه"),
        SubtitleCue(2450, 4950, "جلسه را شروع می‌کنیم."),
    ]
    assert format_srt(cues) == (
        "1\n00:00:01,200 --> 00:00:02,450\nسلام به همه\n\n"
        "2\n00:00:02,450 --> 00:00:04,950\nجلسه را شروع می‌کنیم.\n"
    )
    assert format_vtt(cues) == (
        "WEBVTT\n\n"
        "00:00:01.200 --> 00:00:02.450\nسلام به همه\n\n"
        "00:00:02.450 --> 00:00:04.950\nجلسه را شروع می‌کنیم.\n"
    )


def test_parse_ignores_unstamped_lines_and_empty_segments() -> None:
    cues = parse_timestamped_transcript(
        "plain text\n[00:00:01.000] \n[00:00:02.000] جمله"
    )
    assert cues == [SubtitleCue(2000, 4500, "جمله")]


def test_parse_rejects_decreasing_timestamps() -> None:
    with pytest.raises(ValueError):
        parse_timestamped_transcript(
            "[00:00:02.000] دیرتر\n[00:00:01.000] زودتر"
        )


def test_parse_rejects_invalid_timestamp_values() -> None:
    with pytest.raises(ValueError):
        parse_timestamp("[00:61:00.000]")


def test_empty_transcript_returns_valid_empty_vtt_and_empty_srt() -> None:
    assert parse_timestamped_transcript("") == []
    assert format_srt([]) == ""
    assert format_vtt([]) == "WEBVTT\n\n"

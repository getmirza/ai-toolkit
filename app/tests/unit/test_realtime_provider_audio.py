"""Provider failover must preserve the declared realtime audio encoding."""

import pytest

from apps.transcribe.speechmatics_rt import build_speechmatics_start_config


@pytest.mark.parametrize(
    ("encoding", "rate", "channels"),
    [("pcm_s16le", 16000, 1), ("pcm_f32le", 48000, 2), ("mulaw", 8000, 1)],
)
def test_speechmatics_preserves_raw_encoding_and_rate(encoding, rate, channels):
    config = build_speechmatics_start_config(
        audio_format=encoding, sample_rate=rate, num_channels=channels
    )
    assert config["audio_format"] == {
        "type": "raw", "encoding": encoding, "sample_rate": rate,
        "channels": channels,
    }


@pytest.mark.parametrize("encoding", ["pcm_s16be", "unknown"])
def test_unsupported_raw_encoding_is_rejected_before_provider_io(encoding):
    with pytest.raises(ValueError, match="unsupported raw audio format"):
        build_speechmatics_start_config(audio_format=encoding, sample_rate=16000)


@pytest.mark.parametrize("sample_rate", [None, 0, -1, True, "16000"])
def test_invalid_raw_sample_rate_is_rejected_before_provider_io(sample_rate):
    with pytest.raises(ValueError, match="valid sample_rate"):
        build_speechmatics_start_config(
            audio_format="pcm_s16le", sample_rate=sample_rate
        )

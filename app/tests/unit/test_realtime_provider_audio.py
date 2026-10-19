"""Provider failover must preserve the declared realtime audio encoding."""

import pytest

from apps.transcribe.speechmatics_rt import build_speechmatics_start_config
from apps.transcribe.realtime import _update_progress


@pytest.mark.parametrize(
    ("encoding", "rate"),
    [("pcm_s16le", 16000), ("pcm_f32le", 48000), ("mulaw", 8000)],
)
def test_speechmatics_preserves_raw_encoding_and_rate(encoding, rate):
    config = build_speechmatics_start_config(
        audio_format=encoding, sample_rate=rate, num_channels=1
    )
    assert config["audio_format"] == {
        "type": "raw", "encoding": encoding, "sample_rate": rate,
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


def test_speechmatics_does_not_guess_default_webm_container():
    with pytest.raises(ValueError, match="cannot safely detect"):
        build_speechmatics_start_config(audio_format="auto")


def test_finalization_delay_is_not_misreported_as_stream_backlog(monkeypatch):
    class Breaker:
        def __init__(self):
            self.lags = []

        def record_latency_lag(self, provider, lag):
            self.lags.append((provider, lag))

    breaker = Breaker()
    monkeypatch.setattr("apps.transcribe.circuit_breaker.stt_circuit_breaker", breaker)
    progress = {"sent_audio_ms": 10_000}

    _update_progress(progress, {
        "final_audio_proc_ms": 8_000, "total_audio_proc_ms": 10_000,
    })

    assert breaker.lags == [("soniox", 0)]


def test_only_unprocessed_audio_backlog_counts_as_latency_lag(monkeypatch):
    class Breaker:
        def __init__(self):
            self.lags = []

        def record_latency_lag(self, provider, lag):
            self.lags.append(lag)

    breaker = Breaker()
    monkeypatch.setattr("apps.transcribe.circuit_breaker.stt_circuit_breaker", breaker)
    progress = {"sent_audio_ms": 12_000}

    _update_progress(progress, {"total_audio_proc_ms": 8_000})

    assert breaker.lags == [4_000]

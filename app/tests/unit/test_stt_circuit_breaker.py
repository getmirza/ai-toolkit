"""Test-driven suite for STT circuit breaker and Speechmatics fallback."""

import logging
import time

import pytest

from apps.transcribe.circuit_breaker import (
    BREAKER_OPEN,
    SUSTAINED_BACKLOG_TOTAL,
    TRIPS_TOTAL,
    BacklogMonitor,
    CircuitBreaker,
)


class _Clock:
    """Deterministic monotonic clock for backlog tests."""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now

    def advance(self, seconds: float) -> None:
        self.now += seconds


def _monitor(cb: CircuitBreaker, clock: _Clock, bps: float | None = 32000.0):
    return BacklogMonitor(
        provider="soniox",
        session_id="s1",
        bytes_per_second=bps,
        breaker=cb,
        clock=clock,
    )


@pytest.fixture(autouse=True)
def _breaker_logger_enabled(monkeypatch):
    """Settings.config_logger (dictConfig) disables loggers imported before it."""
    logger = logging.getLogger("apps.transcribe.circuit_breaker")
    monkeypatch.setattr(logger, "disabled", False)


def _enforcing(**kwargs) -> CircuitBreaker:
    params = {
        "lag_threshold_ms": 2500,
        "error_threshold": 3,
        "cooldown_seconds": 60,
        "latency_mode": "enforce",
        "lag_sustain_seconds": 5,
        "lag_min_sessions": 1,
    }
    params.update(kwargs)
    return CircuitBreaker(**params)


@pytest.mark.unit
class TestCircuitBreaker:
    def test_initial_state_is_healthy(self):
        cb = CircuitBreaker(
            lag_threshold_ms=2500, error_threshold=3, cooldown_seconds=60
        )
        assert cb.get_active_provider() == "soniox"
        assert cb.is_healthy("soniox")

    def test_consecutive_errors_trips_circuit(self):
        cb = CircuitBreaker(
            lag_threshold_ms=2500, error_threshold=3, cooldown_seconds=60
        )
        cb.record_error("soniox")
        cb.record_error("soniox")
        assert cb.get_active_provider() == "soniox"
        cb.record_error("soniox")
        # 3 errors -> tripped -> fallback to speechmatics
        assert cb.get_active_provider() == "speechmatics"
        assert not cb.is_healthy("soniox")

    def test_sustained_backlog_trips_in_enforce_mode(self):
        cb = _enforcing()
        assert cb.record_sustained_backlog("soniox", "s1", 4000) is True
        assert cb.get_active_provider() == "speechmatics"

    def test_backlog_needs_min_distinct_sessions(self):
        """One slow client network must not move every user to the backup."""
        cb = _enforcing(lag_min_sessions=2)
        assert cb.record_sustained_backlog("soniox", "s1", 4000) is False
        assert cb.record_sustained_backlog("soniox", "s1", 4000) is False
        assert cb.get_active_provider() == "soniox"
        assert cb.record_sustained_backlog("soniox", "s2", 4000) is True
        assert cb.get_active_provider() == "speechmatics"

    def test_backlog_sessions_outside_window_do_not_count(self):
        cb = _enforcing(lag_min_sessions=2, lag_window_seconds=60)
        cb.record_sustained_backlog("soniox", "s1", 4000)
        cb.providers["soniox"].backlog_sessions["s1"] -= 120
        assert cb.record_sustained_backlog("soniox", "s2", 4000) is False
        assert cb.get_active_provider() == "soniox"

    @pytest.mark.parametrize("mode", ["shadow", "off"])
    def test_shadow_and_off_modes_never_change_routing(self, mode, caplog):
        cb = _enforcing(latency_mode=mode)
        before = SUSTAINED_BACKLOG_TOTAL.value(provider="soniox", mode=mode)
        with caplog.at_level(logging.INFO):
            for sid in ("s1", "s2", "s3"):
                assert cb.record_sustained_backlog("soniox", sid, 9000) is False
        assert cb.get_active_provider() == "soniox"
        assert SUSTAINED_BACKLOG_TOTAL.value(provider="soniox", mode=mode) == before + 3
        assert f"would_trip={mode == 'shadow'}" in caplog.text

    def test_unknown_latency_mode_falls_back_to_shadow(self):
        assert CircuitBreaker(latency_mode="bogus").latency_mode == "shadow"
        assert CircuitBreaker(latency_mode=" ENFORCE ").latency_mode == "enforce"

    def test_success_resets_streak(self):
        cb = CircuitBreaker(
            lag_threshold_ms=2500, error_threshold=3, cooldown_seconds=60
        )
        cb.record_error("soniox")
        cb.record_error("soniox")
        cb.record_success("soniox")
        cb.record_error("soniox")
        # streak was reset, so 1 error now does not trip
        assert cb.get_active_provider() == "soniox"

    def test_events_while_tripped_do_not_extend_cooldown(self):
        """
        Source: 2026-10-16 logs showed 4-5 TRIPPED lines within seconds: sessions
        still on the tripped provider kept re-tripping it, pushing recovery out.
        """
        cb = _enforcing(error_threshold=2)
        cb.record_error("soniox")
        cb.record_error("soniox")
        tripped_at = cb.providers["soniox"].last_tripped_at
        cb.providers["soniox"].last_tripped_at = tripped_at - 30
        cb.record_error("soniox")
        assert cb.record_sustained_backlog("soniox", "s9", 4000) is False
        assert cb.providers["soniox"].last_tripped_at == tripped_at - 30

    def test_cooldown_recovery_attempt(self):
        cb = CircuitBreaker(
            lag_threshold_ms=2500, error_threshold=2, cooldown_seconds=0.1
        )
        cb.record_error("soniox")
        cb.record_error("soniox")
        assert cb.get_active_provider() == "speechmatics"
        assert BREAKER_OPEN.value(provider="soniox") == 1
        time.sleep(0.15)
        # After cooldown, should probe primary again
        assert cb.get_active_provider() == "soniox"
        assert BREAKER_OPEN.value(provider="soniox") == 0

    def test_trip_is_a_warning_with_metric_not_an_error(self, caplog):
        """
        Source: AI-TOOLKIT-6. Each trip was logged at ERROR and became an event,
        and the text claimed the live session failed over, which it never did.
        """
        cb = CircuitBreaker(error_threshold=1, cooldown_seconds=120)
        before = TRIPS_TOTAL.value(provider="speechmatics", reason="errors")
        with caplog.at_level(logging.DEBUG, logger="apps.transcribe.circuit_breaker"):
            cb.record_error("speechmatics", "invalid_audio_type")
        trips = [r for r in caplog.records if "TRIPPED" in r.getMessage()]
        assert len(trips) == 1
        assert trips[0].levelno == logging.WARNING
        assert "new sessions will use soniox for 120s" in trips[0].getMessage()
        assert not [r for r in caplog.records if r.levelno >= logging.ERROR]
        assert TRIPS_TOTAL.value(provider="speechmatics", reason="errors") == before + 1
        assert BREAKER_OPEN.value(provider="speechmatics") == 1

    def test_open_gauge_is_computed_at_scrape_time(self, monkeypatch):
        """
        The gauge was only reset by is_healthy(provider), which routing never
        calls for the backup while the primary is healthy, so it stayed at 1.
        """
        cb = CircuitBreaker(error_threshold=1, cooldown_seconds=0.1)
        monkeypatch.setattr(BREAKER_OPEN, "source", cb.is_open)
        cb.record_error("speechmatics")
        assert 'mirza_toolkit_stt_breaker_open{provider="speechmatics"} 1' in (
            "\n".join(BREAKER_OPEN.render())
        )
        time.sleep(0.15)
        assert cb.get_active_provider() == "soniox"  # never asks for speechmatics
        rendered = "\n".join(BREAKER_OPEN.render())
        assert 'mirza_toolkit_stt_breaker_open{provider="speechmatics"} 0' in rendered
        assert 'mirza_toolkit_stt_breaker_open{provider="soniox"} 0' in rendered

    def test_all_providers_open_names_the_provider_really_used(self, caplog):
        """Both open used to return 'gemini', which has no implementation."""
        cb = CircuitBreaker(error_threshold=1, cooldown_seconds=60)
        cb.record_error("soniox")
        cb.record_error("speechmatics")
        with caplog.at_level(logging.WARNING):
            assert cb.get_active_provider() == "soniox"
        assert "all realtime STT providers are open" in caplog.text
        assert cb.is_open("soniox")
        assert not cb.is_open("unknown")
        assert not cb.is_healthy("gemini")


# Soniox progress from production trace 01a15fca (2026-10-21): the old metric,
# total - final, ran in a 4080..6000 ms saw-tooth during normal dictation.
def _sonioxlike_progress(t_ms: float) -> tuple[float, float]:
    total = max(0.0, t_ms - 250.0)  # Soniox keeps pace with real time
    final = max(0.0, total - (4080.0 + (t_ms % 2000.0) * 0.96))
    return final, total


@pytest.mark.unit
class TestBacklogMonitor:
    def test_soniox_finalization_window_is_not_backlog(self):
        """
        Source: AI-TOOLKIT-3. 10 of 13 Soniox sessions tripped the breaker on
        total-final (4-6 s) although every one completed normally.
        """
        cb = _enforcing()
        clock = _Clock()
        monitor = _monitor(cb, clock)
        old_metric_over_threshold = 0
        for _ in range(300):  # 30 s of 100 ms frames, Soniox replying each one
            monitor.on_audio(3200)
            clock.advance(0.1)
            elapsed_ms = (clock.now - 1000.0) * 1000
            final, total = _sonioxlike_progress(elapsed_ms)
            old_metric_over_threshold += int(total - final >= 2500)
            monitor.on_message(total)
        assert old_metric_over_threshold > 200  # the data reproduces the incident
        assert monitor.sustained is False
        assert monitor.max_backlog_ms < 2500
        assert cb.get_active_provider() == "soniox"

    def test_frozen_progress_while_audio_flows_trips(self):
        cb = _enforcing()
        clock = _Clock()
        monitor = _monitor(cb, clock)
        for i in range(100):  # 10 s; Soniox stalls at 2 s but keeps replying
            monitor.on_audio(3200)
            clock.advance(0.1)
            monitor.on_message(min(2000.0, (i + 1) * 100.0))
        assert monitor.sustained is True
        assert cb.get_active_provider() == "speechmatics"
        assert monitor.summary()["sustained_backlog"] is True

    def test_queued_audio_flush_on_connect_is_not_backlog(self):
        """mirza-flow flushes ~2.5 s of queued audio when the socket opens."""
        cb = _enforcing()
        clock = _Clock()
        monitor = _monitor(cb, clock)
        monitor.on_audio(32000 * 3)  # 3 s burst at t=0
        for _ in range(100):
            monitor.on_audio(3200)
            clock.advance(0.1)
            monitor.on_message((clock.now - 1000.0) * 1000 - 300)
        assert monitor.sustained is False
        assert monitor.max_backlog_ms < 2500

    def test_silence_without_provider_messages_does_not_trip(self):
        """
        Soniox's progress reporting during silence is not documented. If it
        stays quiet, no sample is taken: a stale total is never compared with
        audio that keeps flowing.
        """
        cb = _enforcing()
        clock = _Clock()
        monitor = _monitor(cb, clock)
        for _ in range(20):  # 2 s of speech
            monitor.on_audio(3200)
            clock.advance(0.1)
            monitor.on_message((clock.now - 1000.0) * 1000 - 200)
        for _ in range(100):  # 10 s of silence: frames flow, no replies
            monitor.on_audio(3200)
            clock.advance(0.1)
        for _ in range(20):  # speech resumes; Soniox processed the silence too
            monitor.on_audio(3200)
            clock.advance(0.1)
            monitor.on_message((clock.now - 1000.0) * 1000 - 200)
        assert monitor.sustained is False
        assert monitor.summary()["max_msg_gap_ms"] >= 10_000

    def test_short_spike_below_sustain_window_does_not_trip(self):
        cb = _enforcing()
        clock = _Clock()
        monitor = _monitor(cb, clock)
        for i in range(100):
            monitor.on_audio(3200)
            clock.advance(0.1)
            lag = 3000.0 if 20 <= i < 50 else 100.0  # 3 s spike
            monitor.on_message((clock.now - 1000.0) * 1000 - lag)
        assert monitor.sustained is False
        assert monitor.max_backlog_ms >= 2500

    def test_container_audio_records_no_backlog(self):
        cb = _enforcing()
        clock = _Clock()
        monitor = _monitor(cb, clock, bps=None)
        for _ in range(100):
            monitor.on_audio(4000)
            clock.advance(0.1)
            monitor.on_message(0.0)
        summary = monitor.summary()
        assert monitor.enabled is False
        assert summary["backlog_samples"] == 0
        assert summary["provider_msgs"] == 100
        assert cb.get_active_provider() == "soniox"

    def test_summary_reports_p95_and_max(self):
        cb = _enforcing(latency_mode="shadow")
        clock = _Clock()
        monitor = _monitor(cb, clock)
        monitor.on_message(None)  # progress-less message before audio
        monitor.on_audio(0)
        for lag in range(0, 2000, 20):  # 100 samples
            monitor.on_audio(3200)
            clock.advance(0.1)
            monitor.on_message((clock.now - 1000.0) * 1000 - lag)
        summary = monitor.summary()
        assert summary["backlog_samples"] == 100
        assert summary["backlog_max_ms"] == 1980
        assert summary["backlog_p95_ms"] == 1880
        assert summary["provider_msgs"] == 101

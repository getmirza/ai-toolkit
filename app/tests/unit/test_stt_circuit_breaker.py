"""Test-driven suite for STT circuit breaker and Speechmatics fallback."""

import time
import pytest
from apps.transcribe.circuit_breaker import (
    CircuitBreaker,
    ProviderHealth,
)


@pytest.mark.unit
class TestCircuitBreaker:
    def test_initial_state_is_healthy(self):
        cb = CircuitBreaker(lag_threshold_ms=2500, error_threshold=3, cooldown_seconds=60)
        assert cb.get_active_provider() == "soniox"
        assert cb.is_healthy("soniox")

    def test_consecutive_errors_trips_circuit(self):
        cb = CircuitBreaker(lag_threshold_ms=2500, error_threshold=3, cooldown_seconds=60)
        cb.record_error("soniox")
        cb.record_error("soniox")
        assert cb.get_active_provider() == "soniox"
        cb.record_error("soniox")
        # 3 errors -> tripped -> fallback to speechmatics
        assert cb.get_active_provider() == "speechmatics"
        assert not cb.is_healthy("soniox")

    def test_high_latency_lag_trips_circuit(self):
        cb = CircuitBreaker(lag_threshold_ms=2500, error_threshold=3, cooldown_seconds=60)
        # Lag of 3000ms for 3 consecutive updates
        cb.record_latency_lag("soniox", 3000)
        cb.record_latency_lag("soniox", 2800)
        assert cb.get_active_provider() == "soniox"
        cb.record_latency_lag("soniox", 3100)
        # 3 high lags -> tripped -> fallback to speechmatics
        assert cb.get_active_provider() == "speechmatics"

    def test_success_resets_streak(self):
        cb = CircuitBreaker(lag_threshold_ms=2500, error_threshold=3, cooldown_seconds=60)
        cb.record_error("soniox")
        cb.record_error("soniox")
        cb.record_success("soniox")
        cb.record_error("soniox")
        # streak was reset, so 1 error now does not trip
        assert cb.get_active_provider() == "soniox"

    def test_cooldown_recovery_attempt(self):
        cb = CircuitBreaker(lag_threshold_ms=2500, error_threshold=2, cooldown_seconds=0.1)
        cb.record_error("soniox")
        cb.record_error("soniox")
        assert cb.get_active_provider() == "speechmatics"
        time.sleep(0.15)
        # After cooldown, should probe primary again
        assert cb.get_active_provider() == "soniox"

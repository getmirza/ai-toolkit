"""STT Circuit Breaker for Realtime Speech-to-Text Providers."""

import time
import logging
from dataclasses import dataclass, field
from typing import Literal

logger = logging.getLogger(__name__)

ProviderName = Literal["soniox", "speechmatics", "gemini"]


@dataclass
class ProviderHealth:
    consecutive_errors: int = 0
    consecutive_high_lags: int = 0
    last_tripped_at: float = 0.0
    last_latency_lag_ms: float = 0.0
    total_requests: int = 0


class CircuitBreaker:
    """Manages latency monitoring, failure thresholds, and failover across STT providers."""

    def __init__(
        self,
        lag_threshold_ms: float = 2500.0,
        error_threshold: int = 3,
        cooldown_seconds: float = 120.0,
    ) -> None:
        self.lag_threshold_ms = lag_threshold_ms
        self.error_threshold = error_threshold
        self.cooldown_seconds = cooldown_seconds
        self.providers: dict[str, ProviderHealth] = {
            "soniox": ProviderHealth(),
            "speechmatics": ProviderHealth(),
            "gemini": ProviderHealth(),
        }

    def is_healthy(self, provider: str) -> bool:
        health = self.providers.get(provider)
        if not health:
            return False
        if health.last_tripped_at > 0:
            elapsed = time.time() - health.last_tripped_at
            if elapsed < self.cooldown_seconds:
                return False
            # Cooldown passed -> Half-open trial
            health.last_tripped_at = 0.0
            health.consecutive_errors = 0
            health.consecutive_high_lags = 0
            logger.info("CircuitBreaker: Cooldown passed for %s, testing primary again", provider)
        return True

    def record_error(self, provider: str) -> None:
        health = self.providers.setdefault(provider, ProviderHealth())
        health.consecutive_errors += 1
        health.total_requests += 1
        logger.warning(
            "CircuitBreaker: Error recorded for %s (streak=%d)",
            provider,
            health.consecutive_errors,
        )
        if health.consecutive_errors >= self.error_threshold:
            self._trip(provider, reason="error_threshold_reached")

    def record_latency_lag(self, provider: str, lag_ms: float) -> None:
        health = self.providers.setdefault(provider, ProviderHealth())
        health.last_latency_lag_ms = lag_ms
        health.total_requests += 1

        if lag_ms >= self.lag_threshold_ms:
            health.consecutive_high_lags += 1
            logger.warning(
                "CircuitBreaker: High latency lag for %s: %.1fms (streak=%d)",
                provider,
                lag_ms,
                health.consecutive_high_lags,
            )
            if health.consecutive_high_lags >= self.error_threshold:
                self._trip(provider, reason="latency_lag_threshold_reached")
        else:
            health.consecutive_high_lags = 0

    def record_success(self, provider: str) -> None:
        health = self.providers.setdefault(provider, ProviderHealth())
        health.consecutive_errors = 0
        health.consecutive_high_lags = 0

    def _trip(self, provider: str, reason: str) -> None:
        health = self.providers[provider]
        if (
            health.last_tripped_at > 0
            and time.time() - health.last_tripped_at < self.cooldown_seconds
        ):
            return  # already open: late events must not restart the cooldown
        health.last_tripped_at = time.time()
        logger.error(
            "CircuitBreaker: TRIPPED for %s (reason=%s). Failing over to backup provider.",
            provider,
            reason,
        )

    def get_active_provider(self) -> ProviderName:
        """Return the highest priority healthy provider: soniox -> speechmatics -> gemini."""
        if self.is_healthy("soniox"):
            return "soniox"
        if self.is_healthy("speechmatics"):
            return "speechmatics"
        return "gemini"


# Singleton instance for ai-toolkit
stt_circuit_breaker = CircuitBreaker()

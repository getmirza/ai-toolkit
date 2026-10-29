"""
STT circuit breaker and stream-backlog monitor for realtime providers.

Source: AI-TOOLKIT-3 (2026-10). The old latency rule used
``total_audio_proc_ms - final_audio_proc_ms``, which is Soniox's normal
non-final token window (4-6 s during continuous speech), so nearly every real
dictation tripped the breaker and sent other users' sessions to the backup for
120 s. Backlog is now audio *sent* minus audio *processed*, must stay above the
threshold for a sustain window, and only changes routing in ``enforce`` mode.

State is in memory and per process; it resets on restart.
"""

from __future__ import annotations

import logging
import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Literal

from server.config import Settings
from utils.prom import REGISTRY, Counter, Gauge

logger = logging.getLogger(__name__)

ProviderName = Literal["soniox", "speechmatics"]
PROVIDERS: tuple[ProviderName, ...] = ("soniox", "speechmatics")
LATENCY_MODES = ("off", "shadow", "enforce")
TRIP_REASONS = ("errors", "backlog")
_MAX_BACKLOG_SAMPLES = 20_000

TRIPS_TOTAL = REGISTRY.register(
    Counter(
        "mirza_toolkit_stt_breaker_trips_total",
        "Realtime STT circuit-breaker trips (new sessions avoid the provider).",
        {"provider": PROVIDERS, "reason": TRIP_REASONS},
    )
)


class _BreakerOpenGauge(Gauge):
    """
    Breaker-open gauge recomputed from the breaker at scrape time.

    Routing only half-opens a provider it asks about, so a gauge updated on
    routing alone would stay at 1 for the backup long after its cooldown.
    """

    source: Callable[[str], bool] | None = None

    def _samples(self) -> list[str]:
        source = self.source
        if source is not None:
            for provider in PROVIDERS:
                self.set(int(source(provider)), provider=provider)
        return super()._samples()


BREAKER_OPEN = REGISTRY.register(
    _BreakerOpenGauge(
        "mirza_toolkit_stt_breaker_open",
        "1 while new realtime sessions avoid this provider (cooldown running).",
        {"provider": PROVIDERS},
    )
)
SUSTAINED_BACKLOG_TOTAL = REGISTRY.register(
    Counter(
        "mirza_toolkit_stt_sustained_backlog_total",
        "Sessions whose stream backlog stayed above the threshold for the "
        "sustain window, by latency mode.",
        {"provider": PROVIDERS, "mode": LATENCY_MODES},
    )
)


def _latency_mode(value: str) -> str:
    mode = (value or "").strip().lower()
    if mode in LATENCY_MODES:
        return mode
    logger.warning("Unknown STT_BREAKER_LATENCY_MODE=%r; using shadow", value)
    return "shadow"


@dataclass
class ProviderHealth:
    """Per-provider breaker state."""

    consecutive_errors: int = 0
    last_tripped_at: float = 0.0
    total_requests: int = 0
    backlog_sessions: dict[str, float] = field(default_factory=dict)


class CircuitBreaker:
    """Error and backlog thresholds that route new sessions away from a provider."""

    def __init__(
        self,
        lag_threshold_ms: float = 2500.0,
        error_threshold: int = 3,
        cooldown_seconds: float = 120.0,
        *,
        latency_mode: str = "shadow",
        lag_sustain_seconds: float = 5.0,
        lag_min_sessions: int = 2,
        lag_window_seconds: float = 300.0,
    ) -> None:
        """Configure thresholds; ``latency_mode`` is off, shadow or enforce."""
        self.lag_threshold_ms = lag_threshold_ms
        self.error_threshold = error_threshold
        self.cooldown_seconds = cooldown_seconds
        self.latency_mode = _latency_mode(latency_mode)
        self.lag_sustain_seconds = lag_sustain_seconds
        self.lag_min_sessions = max(1, lag_min_sessions)
        self.lag_window_seconds = lag_window_seconds
        self.providers: dict[str, ProviderHealth] = {
            provider: ProviderHealth() for provider in PROVIDERS
        }

    def is_open(self, provider: str) -> bool:
        """Return whether the provider is inside its cooldown (no side effects)."""
        health = self.providers.get(provider)
        if health is None or health.last_tripped_at <= 0:
            return False
        return time.time() - health.last_tripped_at < self.cooldown_seconds

    def is_healthy(self, provider: str) -> bool:
        """Return whether new sessions may use the provider (half-opens on expiry)."""
        health = self.providers.get(provider)
        if not health:
            return False
        if health.last_tripped_at > 0:
            if self.is_open(provider):
                return False
            # Cooldown passed -> half-open trial
            health.last_tripped_at = 0.0
            health.consecutive_errors = 0
            health.backlog_sessions.clear()
            BREAKER_OPEN.set(0, provider=provider)
            logger.info(
                "CircuitBreaker: Cooldown passed for %s, testing primary again",
                provider,
            )
        return True

    def record_error(self, provider: str, reason: str = "") -> None:
        """Count one failed session for the provider; trip at the threshold."""
        health = self.providers.setdefault(provider, ProviderHealth())
        health.consecutive_errors += 1
        health.total_requests += 1
        logger.warning(
            "CircuitBreaker: Error recorded for %s (streak=%d, reason=%s)",
            provider,
            health.consecutive_errors,
            reason or "-",
        )
        if health.consecutive_errors >= self.error_threshold:
            self._trip(provider, reason="errors")

    def record_sustained_backlog(
        self, provider: str, session_id: str, backlog_ms: float
    ) -> bool:
        """
        Report one session whose backlog stayed high for the sustain window.

        Only ``enforce`` mode can trip, and only once ``lag_min_sessions``
        distinct sessions reported within ``lag_window_seconds``, so one slow
        client network cannot move every user to the backup. Returns whether
        the breaker tripped.
        """
        mode = self.latency_mode
        if provider in PROVIDERS:
            SUSTAINED_BACKLOG_TOTAL.inc(provider=provider, mode=mode)
        if mode != "enforce":
            logger.info(
                "CircuitBreaker: sustained backlog for %s backlog_ms=%.0f "
                "session=%s would_trip=%s mode=%s",
                provider,
                backlog_ms,
                session_id,
                mode == "shadow",
                mode,
            )
            return False
        health = self.providers.setdefault(provider, ProviderHealth())
        now = time.time()
        health.backlog_sessions = {
            sid: at
            for sid, at in health.backlog_sessions.items()
            if now - at < self.lag_window_seconds
        }
        health.backlog_sessions[session_id] = now
        if len(health.backlog_sessions) < self.lag_min_sessions:
            logger.info(
                "CircuitBreaker: sustained backlog for %s backlog_ms=%.0f "
                "session=%s sessions=%d/%d",
                provider,
                backlog_ms,
                session_id,
                len(health.backlog_sessions),
                self.lag_min_sessions,
            )
            return False
        return self._trip(provider, reason="backlog")

    def record_success(self, provider: str) -> None:
        """Reset the provider's error streak after a completed session."""
        health = self.providers.setdefault(provider, ProviderHealth())
        health.consecutive_errors = 0

    def _backup_for(self, provider: str) -> str:
        return next((p for p in PROVIDERS if p != provider), provider)

    def _trip(self, provider: str, reason: str) -> bool:
        health = self.providers[provider]
        if self.is_open(provider):
            return False  # already open: late events must not restart the cooldown
        health.last_tripped_at = time.time()
        health.backlog_sessions.clear()
        if provider in PROVIDERS:
            TRIPS_TOTAL.inc(provider=provider, reason=reason)
            BREAKER_OPEN.set(1, provider=provider)
        logger.warning(
            "CircuitBreaker: TRIPPED for %s (reason=%s); new sessions will use "
            "%s for %.0fs",
            provider,
            reason,
            self._backup_for(provider),
            self.cooldown_seconds,
        )
        return True

    def get_active_provider(self) -> ProviderName:
        """Return the provider new sessions should use: soniox, then speechmatics."""
        if self.is_healthy("soniox"):
            return "soniox"
        if self.is_healthy("speechmatics"):
            return "speechmatics"
        # No third provider is implemented: say what will really serve the
        # session instead of naming one that does not exist.
        logger.warning(
            "CircuitBreaker: all realtime STT providers are open; using soniox"
        )
        return "soniox"


class BacklogMonitor:
    """
    Measure one session's real stream backlog: audio sent minus audio processed.

    Samples are taken only when the provider reports progress, so a provider
    that goes quiet while the user is silent produces no samples (the stale
    ``total`` is never compared with a growing ``sent``). The expected amount
    is capped at wall-clock time since the first frame, so a client flushing
    seconds of queued audio on connect is not counted as provider backlog.
    Raw PCM only: container bytes (auto/webm/ogg) cannot be converted to time.
    """

    def __init__(
        self,
        *,
        provider: ProviderName,
        session_id: str,
        bytes_per_second: float | None,
        breaker: CircuitBreaker,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        """Track backlog for ``provider``; disabled without ``bytes_per_second``."""
        self.provider = provider
        self.session_id = session_id
        self.bytes_per_second = bytes_per_second or None
        self.breaker = breaker
        self.clock = clock
        self.sent_ms = 0.0
        self.first_audio_at: float | None = None
        self.over_since: float | None = None
        self.sustained = False
        self.max_backlog_ms = 0.0
        self.samples: list[float] = []
        self.messages = 0
        self.last_message_at: float | None = None
        self.max_message_gap_ms = 0.0

    @property
    def enabled(self) -> bool:
        """Whether backlog can be measured for this audio format."""
        return self.bytes_per_second is not None

    def on_audio(self, nbytes: int) -> None:
        """Account for audio bytes forwarded to the provider."""
        if not self.enabled or nbytes <= 0:
            return
        if self.first_audio_at is None:
            self.first_audio_at = self.clock()
        self.sent_ms += nbytes * 1000.0 / float(self.bytes_per_second or 1)

    def on_message(self, total_audio_proc_ms: float | None) -> None:
        """Sample backlog when the provider reports how much audio it processed."""
        now = self.clock()
        if self.last_message_at is not None:
            gap = (now - self.last_message_at) * 1000.0
            self.max_message_gap_ms = max(self.max_message_gap_ms, gap)
        self.last_message_at = now
        self.messages += 1
        if (
            not self.enabled
            or self.first_audio_at is None
            or total_audio_proc_ms is None
        ):
            return
        elapsed_ms = (now - self.first_audio_at) * 1000.0
        expected_ms = min(self.sent_ms, elapsed_ms)
        backlog_ms = max(0.0, expected_ms - float(total_audio_proc_ms))
        self.max_backlog_ms = max(self.max_backlog_ms, backlog_ms)
        if len(self.samples) < _MAX_BACKLOG_SAMPLES:
            self.samples.append(backlog_ms)
        if backlog_ms < self.breaker.lag_threshold_ms:
            self.over_since = None
            return
        logger.debug(
            "Realtime backlog %s %.0fms session=%s",
            self.provider,
            backlog_ms,
            self.session_id,
        )
        if self.over_since is None:
            self.over_since = now
            return
        if (
            not self.sustained
            and now - self.over_since >= self.breaker.lag_sustain_seconds
        ):
            self.sustained = True
            self.breaker.record_sustained_backlog(
                self.provider, self.session_id, backlog_ms
            )

    def summary(self) -> dict[str, object]:
        """Per-session numbers for the session-end log line."""
        p95 = 0.0
        if self.samples:
            ordered = sorted(self.samples)
            p95 = ordered[min(len(ordered) - 1, math.ceil(0.95 * len(ordered)) - 1)]
        return {
            "backlog_samples": len(self.samples),
            "backlog_max_ms": round(self.max_backlog_ms),
            "backlog_p95_ms": round(p95),
            "sustained_backlog": self.sustained,
            "provider_msgs": self.messages,
            "max_msg_gap_ms": round(self.max_message_gap_ms),
        }


def _build_breaker() -> CircuitBreaker:
    return CircuitBreaker(
        lag_threshold_ms=Settings.stt_breaker_lag_threshold_ms,
        latency_mode=Settings.stt_breaker_latency_mode,
        lag_sustain_seconds=Settings.stt_breaker_lag_sustain_seconds,
        lag_min_sessions=Settings.stt_breaker_lag_min_sessions,
    )


# Singleton instance for ai-toolkit
stt_circuit_breaker = _build_breaker()
BREAKER_OPEN.source = stt_circuit_breaker.is_open

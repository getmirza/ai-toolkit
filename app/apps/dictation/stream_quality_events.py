"""
Single definition of the network and streaming quality events (draft 1).

Every event of a voice-typing path (client, relay, core, provider) uses this
shape. ``correlation_id`` is one id per user action (one hold-to-talk), passed
through client, relay, API and provider steps. Clock rule: ``*_ms`` durations
are measured on one machine's monotonic clock; a time that crosses machines is
never subtracted directly, the client estimates the offset per route and sends
it as ``clock_offset_ms`` with ``clock_offset_err_ms``.

Consent: the keyboard sends these events only while the user's quality
telemetry consent is on (the same switch as the keyboard quality reports); with
it off nothing is queued. The server also drops them when
QUALITY_TELEMETRY_ENABLED is off. Route selection itself never depends on
consent: the client keeps its own measurements on the device either way.

Friction: what the user did to work around the product is the operation
``user_friction`` with one ``friction`` value below, carrying the same
``correlation_id`` as the dictation it follows. Network and quality-of-text
causes are told apart later by joining on that id, never by this event alone.

Privacy: no audio, text, IP address, SSID or carrier name. Only counts,
durations, categories and the pseudonymous actor.
"""

from __future__ import annotations

from enum import StrEnum
from typing import TypedDict

SCHEMA_VERSION = 1


class Surface(StrEnum):
    KEYBOARD = "keyboard"
    RELAY = "relay"
    CORE = "core"


class Route(StrEnum):
    DIRECT = "direct"
    RELAY = "relay"  # edge id goes in ``edge``


class Operation(StrEnum):
    ROUTE_PROBE = "route_probe"  # one probe of one route
    ROUTE_SELECT = "route_select"  # decision, with reason and confidence
    ROUTE_SWITCH = "route_switch"  # mid-session failover
    STREAM_SESSION = "stream_session"  # one dictation, summary at the end
    RELAY_FORWARD = "relay_forward"  # relay-side hop timing
    CORE_RECEIVE = "core_receive"  # core-side arrival and provider timing
    USER_FRICTION = "user_friction"  # a workaround the user took, see Friction


class Friction(StrEnum):
    CANCEL = "cancel"
    ABANDON = "abandon"  # stopped waiting without a result
    RETRY = "retry"  # same dictation started again
    EARLY_STOP = "early_stop"  # recording ended before speech was done
    MANUAL_FALLBACK = "manual_fallback"  # typed instead of dictating
    RETYPE = "retype"  # corrected the inserted text
    LONG_WAIT = "long_wait"  # waited past the threshold after stopping


class Status(StrEnum):
    OK = "ok"
    DEGRADED = "degraded"
    FAILED = "failed"
    ABANDONED = "abandoned"


class StreamEvent(TypedDict, total=False):
    schema: int
    correlation_id: str
    actor: str  # pseudonymous, never a user id
    surface: str
    operation: str
    status: str
    failure_reason: str
    friction: str  # Friction value, only on operation user_friction
    version: str  # app or service version
    route: str
    edge: str
    network_type: str  # wifi | cellular | other; never carrier or SSID
    vpn_active: bool  # context only, never a routing rule
    measured: bool  # False when the value is an estimate
    # Timings, milliseconds. Name says which segment it measures.
    capture_to_send_ms: int
    queue_ms: int
    connect_ms: int
    dns_ms: int
    tcp_ms: int  # meaningless behind a VPN; keep with vpn_active
    tls_ms: int
    app_rtt_ms: int
    ack_latency_ms: int
    relay_ms: int
    core_queue_ms: int
    provider_ms: int
    first_partial_ms: int
    first_visible_ms: int
    finalize_ms: int
    render_ms: int
    lag_ms: int  # transcript behind audio timeline, when provider gives offsets
    # Audio in seconds (developer report and production use the same names).
    path: str  # live | phone | file: how the audio travelled, not the route
    audio_s: float  # recorded
    unsent_s: float  # not yet sent at release
    heard_s: float  # confirmed by the server at release
    # Counters.
    frames_sent: int
    frames_acked: int
    duplicates: int
    gaps: int
    queue_depth_max: int
    switches: int
    clock_offset_ms: int
    clock_offset_err_ms: int

"""
Single definition of the network and streaming quality events (draft 1).

Every event of a voice-typing path (client, relay, core, provider) uses this
shape. ``correlation_id`` is one id per user action (one hold-to-talk), passed
through client, relay, API and provider steps. Clock rule: ``*_ms`` durations
are measured on one machine's monotonic clock; a time that crosses machines is
never subtracted directly, the client estimates the offset per route and sends
it as ``clock_offset_ms`` with ``clock_offset_err_ms``.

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
    # Counters.
    frames_sent: int
    frames_acked: int
    duplicates: int
    gaps: int
    queue_depth_max: int
    switches: int
    clock_offset_ms: int
    clock_offset_err_ms: int

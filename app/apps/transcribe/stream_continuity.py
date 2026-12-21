"""
Sequenced audio frames for the realtime socket (protocol 2).

Protocol 1 sends bare audio; the server cannot tell a replayed chunk from a new
one, so a client that reconnects can lose or repeat audio. Protocol 2 puts an
8-byte header in front of every audio frame:

    uint32 seq          first frame is 0, +1 per frame, big endian
    uint32 capture_ms   client monotonic time since the session began

The client opts in with ``"proto": 2`` in its config message. Without it nothing
here is used, so existing apps keep working.

The gate answers one question per frame: new, duplicate, or a gap. A duplicate
(a replay after a reconnect) is dropped and counted; a gap means the client lost
frames it believed delivered, which the server reports instead of hiding.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from enum import Enum

HEADER = struct.Struct(">II")
HEADER_BYTES = HEADER.size
PROTO_SEQUENCED = 2


class FrameError(ValueError):
    """The frame is shorter than its header."""


class Verdict(Enum):
    NEW = "new"
    DUPLICATE = "duplicate"
    GAP = "gap"


@dataclass(frozen=True)
class Frame:
    seq: int
    capture_ms: int
    payload: bytes


def parse_frame(data: bytes) -> Frame:
    if len(data) < HEADER_BYTES:
        raise FrameError(f"frame has {len(data)} bytes, header needs {HEADER_BYTES}")
    seq, capture_ms = HEADER.unpack_from(data)
    return Frame(seq=seq, capture_ms=capture_ms, payload=data[HEADER_BYTES:])


def pack_frame(seq: int, capture_ms: int, payload: bytes) -> bytes:
    return HEADER.pack(seq & 0xFFFFFFFF, capture_ms & 0xFFFFFFFF) + payload


class SeqGate:
    """Admits each sequence number once, in order, and counts what it refused."""

    def __init__(self) -> None:
        self.next_seq = 0
        self.duplicates = 0
        self.gaps = 0

    @property
    def acked(self) -> int | None:
        """Highest sequence number taken in order; None before the first frame."""
        return self.next_seq - 1 if self.next_seq else None

    def admit(self, seq: int) -> Verdict:
        if seq < self.next_seq:
            self.duplicates += 1
            return Verdict.DUPLICATE
        if seq > self.next_seq:
            self.gaps += 1
            return Verdict.GAP
        self.next_seq += 1
        return Verdict.NEW

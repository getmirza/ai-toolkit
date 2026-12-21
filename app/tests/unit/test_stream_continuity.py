"""Protocol 2: sequenced audio frames are admitted once, in order."""

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest
from apps.transcribe import realtime, stream_continuity as sc
from types import SimpleNamespace


def test_frame_round_trip():
    raw = sc.pack_frame(7, 1234, b"\x01\x02")
    frame = sc.parse_frame(raw)
    assert (frame.seq, frame.capture_ms, frame.payload) == (7, 1234, b"\x01\x02")


def test_short_frame_is_rejected():
    with pytest.raises(sc.FrameError):
        sc.parse_frame(b"\x00" * (sc.HEADER_BYTES - 1))


def test_gate_orders_dedups_and_flags_gaps():
    gate = sc.SeqGate()
    assert gate.acked is None
    assert gate.admit(0) is sc.Verdict.NEW
    assert gate.admit(1) is sc.Verdict.NEW
    assert gate.admit(1) is sc.Verdict.DUPLICATE  # replay after reconnect
    assert gate.admit(0) is sc.Verdict.DUPLICATE
    assert gate.admit(3) is sc.Verdict.GAP  # frame 2 never arrived
    assert gate.acked == 1  # a gap does not advance the ack
    assert gate.admit(2) is sc.Verdict.NEW  # the resend fills it
    assert (gate.duplicates, gate.gaps, gate.acked) == (2, 1, 2)


def _session(**overrides):
    values = {
        "websocket": MagicMock(),
        "user": SimpleNamespace(uid="u", tenant_id="t", workspace_id="w"),
        "session_id": "s-test",
        "soniox_config": {},
        "audio_format": "pcm_s16le",
        "sample_rate": 16000,
        "num_channels": 1,
        "model": None,
        "save_audio": True,
        "language": "fa",
        "vocabulary": [],
        "audio_buffer": realtime.AudioBuffer(1_000_000),
        "replay_buffer": realtime.AudioBuffer(1_000_000, enabled=False),
        "bytes_per_second": 32000.0,
        "frame_bytes": 2,
    }
    values.update(overrides)
    return realtime._Session(**values)


def _drive(session, frames):
    queue: asyncio.Queue = asyncio.Queue()
    sent = []

    async def run():
        realtime._send_client = AsyncMock(side_effect=lambda s, p: sent.append(p))
        for data in frames:
            await realtime._on_client_audio(session, queue, data)

    original = realtime._send_client
    try:
        asyncio.run(run())
    finally:
        realtime._send_client = original
    return queue, sent


def test_replayed_frames_reach_the_provider_once():
    session = _session(seq_gate=sc.SeqGate())
    frames = [sc.pack_frame(i, i * 20, bytes([i]) * 4) for i in (0, 1, 2)]
    queue, sent = _drive(session, frames + frames[1:])  # reconnect replays 1, 2
    audio = [queue.get_nowait() for _ in range(queue.qsize())]
    assert [d for _, d in audio] == [bytes([i]) * 4 for i in (0, 1, 2)]
    assert session.received_bytes == 12
    assert session.seq_gate.duplicates == 2
    assert not [p for p in sent if p.get("type") == "error"]


def test_gap_is_reported_and_audio_not_spliced():
    session = _session(seq_gate=sc.SeqGate())
    frames = [sc.pack_frame(0, 0, b"aa"), sc.pack_frame(2, 40, b"cc")]
    queue, sent = _drive(session, frames)
    assert queue.qsize() == 1
    err = [p for p in sent if p.get("type") == "error"][0]
    assert (err["code"], err["expected"], err["got"]) == ("seq_gap", 1, 2)


def test_protocol_1_is_unchanged():
    session = _session()
    queue, _ = _drive(session, [b"\x00\x01\x02\x03"])
    assert queue.get_nowait() == ("audio", b"\x00\x01\x02\x03")

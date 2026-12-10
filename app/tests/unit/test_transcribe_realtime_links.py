"""
A live link of a meeting stores what it covered, and is not cut at 50 MiB.

Source: production, 2026-11-15. A 74-minute meeting had six live links; one
ended with ``audio_buffer_limit`` after about 27 minutes because the session
kept its audio on the server. The meeting's file task now uses what each link
covered (apps/transcribe/compose.py), so every link that names itself
(``attempt_id`` and ``link_id``) stores its words when it ends, however it
ends, also when the app sends ``save_audio: false``.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from apps.transcribe import live_timeline, realtime

from . import test_transcribe_realtime_bridge
from .test_transcribe_realtime_bridge import (
    FRAME,
    PCM_CONFIG,
    SONIOX_URL,
    SPEECHMATICS_RT_URL,
    FakeClient,
    FakeProviderWs,
    _session,
    frame,
    run,
    speechmatics_script,
)

# The patched bridge of the bridge tests, as a fixture of this module too.
bridge = test_transcribe_realtime_bridge.bridge

pytestmark = pytest.mark.unit


def timed_soniox(*, fail_on_frame: int | None = None) -> Callable:
    """Soniox that makes one timed word final for every 100 ms frame."""
    state = {"frames": 0}

    def script(ws: FakeProviderWs, data: object) -> None:
        if isinstance(data, bytes):
            state["frames"] += 1
            n = state["frames"]
            if n == fail_on_frame:
                ws.reply({"error_code": 503, "error_message": "Service unavailable"})
                ws.close(1011)
                return
            ws.reply({
                "tokens": [
                    {
                        "text": f" w{n}",
                        "start_ms": (n - 1) * 100,
                        "end_ms": n * 100 - 10,
                        "is_final": True,
                    }
                ],
                "final_audio_proc_ms": n * 100,
                "total_audio_proc_ms": n * 100,
            })
        elif data == "":
            ms = state["frames"] * 100
            ws.reply({
                "finished": True,
                "final_audio_proc_ms": ms,
                "total_audio_proc_ms": ms,
            })
            ws.close(1000)

    return script


def link_config(attempt_id: str, **extra: object) -> dict:
    return {
        **PCM_CONFIG,
        "attempt_id": attempt_id,
        "attempt_mode": "segments",
        "link_id": f"{attempt_id}:1",
        "save_audio": False,
        **extra,
    }


async def stored(attempt_id: str) -> list[dict]:
    return await live_timeline.find("user-1", attempt_id)


async def test_a_link_stores_its_words_without_saving_audio(db: None, bridge) -> None:
    attempt_id = f"att-{uuid4()}"
    soniox = FakeProviderWs(timed_soniox())
    bridge.providers[SONIOX_URL].append(soniox)
    client = (
        FakeClient()
        .config(**link_config(attempt_id))
        .audio(frame(1), frame(2), frame(3))
        .end()
    )

    await run(client)

    (row,) = await stored(attempt_id)
    assert row["link_id"] == f"{attempt_id}:1"
    assert (row["from_ms"], row["to_ms"]) == (0, 300)
    assert row["received_ms"] == pytest.approx(300)
    assert row["clean"] is True
    assert row["end_reason"] == "client_end"
    assert row["providers"] == ["soniox"]
    assert row["task_uid"] == "task-1"
    assert row["words"] == [
        {"t": " w1", "s": 0, "e": 90, "p": "soniox"},
        {"t": " w2", "s": 100, "e": 190, "p": "soniox"},
        {"t": " w3", "s": 200, "e": 290, "p": "soniox"},
    ]
    # The audio stays on the phone.
    assert bridge.persist.await_args.kwargs["save_audio"] is False
    assert bridge.persist.await_args.kwargs["audio"] == b""
    bridge.upload.assert_not_awaited()
    assert bridge.persist.await_args.kwargs["session_meta"]["link_id"] == (
        f"{attempt_id}:1"
    )
    # Ours only: never sent to the provider.
    assert all("link_id" not in sent for sent in soniox.json_sent())
    assert client.of_type("finished")


async def test_a_dropped_link_is_stored_as_not_clean(db: None, bridge) -> None:
    # Five of the six links of the reported meeting ended like this; such a
    # link never gets "finished", so the row is found by its attempt id.
    attempt_id = f"att-{uuid4()}"
    bridge.providers[SONIOX_URL].append(FakeProviderWs(timed_soniox()))
    client = (
        FakeClient()
        .config(**link_config(attempt_id))
        .audio(frame(1), frame(2))
        .disconnect()
    )

    await run(client)

    (row,) = await stored(attempt_id)
    assert row["clean"] is False
    assert row["end_reason"] == "client_disconnected"
    assert row["to_ms"] == 200
    assert [w["t"] for w in row["words"]] == [" w1", " w2"]


async def test_only_the_soniox_part_of_a_link_has_words(db: None, bridge) -> None:
    # Soniox fails on the third frame and Speechmatics takes over: its text
    # has no word times, so the link covers only what Soniox made final.
    attempt_id = f"att-{uuid4()}"
    bridge.providers[SONIOX_URL].append(FakeProviderWs(timed_soniox(fail_on_frame=3)))
    bridge.providers[SPEECHMATICS_RT_URL].append(FakeProviderWs(speechmatics_script()))
    client = (
        FakeClient()
        .config(**link_config(attempt_id))
        .audio(frame(1), frame(2), frame(3), frame(4))
        .end()
    )

    await run(client)

    (row,) = await stored(attempt_id)
    assert row["providers"] == ["soniox", "speechmatics"]
    assert (row["from_ms"], row["to_ms"]) == (0, 200)
    assert row["clean"] is False
    assert [w["t"] for w in row["words"]] == [" w1", " w2"]


async def test_a_failed_link_still_stores_what_it_covered(db: None, bridge) -> None:
    attempt_id = f"att-{uuid4()}"
    bridge.providers[SONIOX_URL].append(FakeProviderWs(timed_soniox(fail_on_frame=2)))
    bridge.providers[SPEECHMATICS_RT_URL].append(
        FakeProviderWs(speechmatics_script(start_error="not_authorised"))
    )
    client = (
        FakeClient().config(**link_config(attempt_id)).audio(frame(1), frame(2)).end()
    )

    await run(client)

    (row,) = await stored(attempt_id)
    assert row["clean"] is False
    assert row["to_ms"] == 100
    assert [w["t"] for w in row["words"]] == [" w1"]
    assert client.of_type("error")


@pytest.mark.parametrize(
    "config",
    [
        PCM_CONFIG,  # an old app
        {**PCM_CONFIG, "attempt_id": "att-old"},  # the keyboard
        {**PCM_CONFIG, "link_id": "att-x:1"},  # a link id without its attempt
        {**PCM_CONFIG, "attempt_id": "att-old", "link_id": "not valid!"},
    ],
)
async def test_a_session_that_names_no_link_stores_nothing(
    bridge, monkeypatch: pytest.MonkeyPatch, config: dict
) -> None:
    save = AsyncMock()
    monkeypatch.setattr(realtime.live_timeline, "save", save)
    bridge.providers[SONIOX_URL].append(FakeProviderWs(timed_soniox()))

    await run(FakeClient().config(**config).audio(frame(1)).end())

    save.assert_not_awaited()
    assert "link_id" not in bridge.persist.await_args.kwargs["session_meta"]


async def test_storing_the_link_never_fails_the_session(
    bridge, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken() -> None:
        raise RuntimeError

    monkeypatch.setattr(live_timeline, "_rows", broken)
    bridge.providers[SONIOX_URL].append(FakeProviderWs(timed_soniox()))
    client = FakeClient().config(**link_config("att-1")).audio(frame(1)).end()

    await run(client)

    assert client.of_type("finished")
    assert client.of_type("error") == []


# --- the 50 MiB cut ----------------------------------------------------------------


async def test_a_link_that_saves_no_audio_is_not_cut_at_the_buffer_limit(
    bridge, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The limit is 1.5 frames here; the reported link was cut at 50 MiB.
    monkeypatch.setattr(realtime.Settings, "soniox_rt_max_buffer_bytes", FRAME + 10)
    monkeypatch.setattr(realtime.live_timeline, "save", AsyncMock())
    soniox = FakeProviderWs(timed_soniox())
    bridge.providers[SONIOX_URL].append(soniox)
    frames = [frame(n) for n in range(1, 9)]
    client = FakeClient().config(**link_config("att-1")).audio(*frames).end()

    await run(client)

    assert client.of_type("error") == []
    assert soniox.audio() == b"".join(frames)
    assert bridge.persist.await_args.kwargs["session_meta"]["end_reason"] == (
        "client_end"
    )
    assert client.of_type("finished")[0]["final_audio_proc_ms"] == 800


def test_a_ring_keeps_the_newest_audio_and_counts_what_it_dropped() -> None:
    ring = realtime.AudioBuffer(10, ring=True)

    for chunk in (b"aaaa", b"bbbb", b"cccc", b"dddd"):
        ring.append(chunk)  # never raises

    assert ring.getvalue() == b"bbbbccccdddd"  # at least 10 bytes are kept
    assert ring.base == 4
    assert ring.base + len(ring.getvalue()) == 16


def test_the_saved_recording_still_ends_at_the_limit() -> None:
    buffer = realtime.AudioBuffer(10)
    buffer.append(b"12345678")

    with pytest.raises(realtime.AudioBufferError):
        buffer.append(b"123")


def _failure() -> realtime.RealtimeProviderError:
    return realtime.RealtimeProviderError("soniox", "error_503", "x")


def test_failover_replays_from_a_ring_that_dropped_old_audio() -> None:
    # 100 s of audio were sent, 95 s are final; the ring holds the last 90 s.
    second = 32000
    session = _session(
        save_audio=False,
        audio_buffer=realtime.AudioBuffer(0, enabled=False),
        replay_buffer=realtime.AudioBuffer(90 * second, ring=True),
    )
    for n in range(100):
        session.record_audio(bytes([n]) * second)
    session.finalized_ms = 95_000.0

    replay, offset_ms = realtime._failover_replay(
        session, asyncio.Queue(), _failure(), "speechmatics"
    )

    assert session.replay_buffer.base == 10 * second
    assert offset_ms == pytest.approx(95_000)
    assert replay == b"".join(bytes([n]) * second for n in range(95, 100))


def test_failover_is_skipped_when_the_ring_no_longer_has_the_audio() -> None:
    second = 32000
    session = _session(
        save_audio=False,
        audio_buffer=realtime.AudioBuffer(0, enabled=False),
        replay_buffer=realtime.AudioBuffer(20 * second, ring=True),
    )
    for n in range(100):
        session.record_audio(bytes([n]) * second)
    session.finalized_ms = 70_000.0  # 30 s are not final; the ring has 20 s

    assert (
        realtime._failover_replay(session, asyncio.Queue(), _failure(), "speechmatics")
        is None
    )


async def test_an_unsaved_raw_session_gets_a_ring_for_its_replay(bridge) -> None:
    websocket, user = FakeClient(), realtime.authenticate_websocket(None)

    unsaved = await realtime._open_session(
        websocket, user, {**PCM_CONFIG, "save_audio": False}
    )
    saved = await realtime._open_session(websocket, user, dict(PCM_CONFIG))
    container = await realtime._open_session(
        websocket, user, {"audio_format": "ogg", "save_audio": False}
    )

    assert unsaved.replay_buffer.ring
    # 90 s of 16 kHz 16-bit mono, but never more than the configured limit.
    assert unsaved.replay_buffer.max_bytes == min(1_000_000, 90 * 32000)
    assert not saved.replay_buffer.enabled
    assert saved.audio_buffer.enabled
    # A container stream cannot be cut: it is replayed whole or not at all.
    assert not container.replay_buffer.ring

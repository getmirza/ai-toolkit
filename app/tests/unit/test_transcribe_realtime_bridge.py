"""
Realtime STT bridge: provider failure handling, in-session failover, durability.

Sources: AI-TOOLKIT-4/5/6 (2026-10-18). Speechmatics sent an Error and closed
the socket without a status; the next audio send raised ConnectionClosedOK, the
session failed with a traceback, the user's recording was lost server-side,
and the client only got "Realtime session failed".
"""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import time
from collections.abc import Callable
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from websockets.datastructures import Headers
from websockets.exceptions import (
    ConnectionClosedError,
    ConnectionClosedOK,
    InvalidStatus,
)
from websockets.frames import Close
from websockets.http11 import Response

from apps.transcribe import realtime
from apps.transcribe.circuit_breaker import BacklogMonitor, CircuitBreaker
from apps.transcribe.speechmatics_rt import (
    SPEECHMATICS_RT_URL,
    SpeechmaticsChannelError,
    SpeechmaticsSampleRateError,
    build_speechmatics_start_config,
    normalize_speechmatics_message,
    speechmatics_supports,
)

SONIOX_URL = "wss://soniox.test/ws"
FRAME = 3200  # 100 ms of pcm_s16le, 16 kHz, mono
PCM_CONFIG = {"audio_format": "pcm_s16le", "sample_rate": 16000, "num_channels": 1}
USER = SimpleNamespace(uid="user-1", tenant_id="tenant-1", workspace_id="ws-1")
_CLOSED = object()


@pytest.fixture(autouse=True)
def _module_loggers_enabled(monkeypatch):
    """Settings.config_logger (dictConfig) disables loggers imported before it."""
    for name in (
        "apps.transcribe.realtime",
        "apps.transcribe.circuit_breaker",
        "apps.transcribe.speechmatics_rt",
    ):
        monkeypatch.setattr(logging.getLogger(name), "disabled", False)


def frame(n: int) -> bytes:
    return bytes([n]) * FRAME


class FakeProviderWs:
    """Provider socket whose replies are scripted from what the bridge sends."""

    def __init__(self, script: Callable[[FakeProviderWs, object], None]) -> None:
        self.sent: list[object] = []
        self.inbox: asyncio.Queue[object] = asyncio.Queue()
        self.script = script
        self.server_closed = False
        self.close_code: int | None = None

    async def __aenter__(self) -> FakeProviderWs:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    async def send(self, data: object) -> None:
        if self.server_closed:
            raise ConnectionClosedOK(None, None)
        self.sent.append(data)
        self.script(self, data)

    def reply(self, payload: object) -> None:
        self.inbox.put_nowait(
            payload if isinstance(payload, str) else json.dumps(payload)
        )

    def close(self, code: int = 1005, *, abnormal: bool = False) -> None:
        self.server_closed = True
        self.close_code = code
        if abnormal:
            self.inbox.put_nowait(ConnectionClosedError(Close(1011, "boom"), None))
        else:
            self.inbox.put_nowait(_CLOSED)

    def __aiter__(self) -> FakeProviderWs:
        return self

    async def __anext__(self) -> object:
        item = await self.inbox.get()
        if item is _CLOSED:
            self.inbox.put_nowait(_CLOSED)
            raise StopAsyncIteration
        if isinstance(item, Exception):
            raise item
        return item

    def audio(self) -> bytes:
        return b"".join(m for m in self.sent if isinstance(m, bytes))

    def json_sent(self) -> list[dict]:
        return [json.loads(m) for m in self.sent if isinstance(m, str) and m]


def soniox_script(
    *,
    final_text: str = "salam",
    error_on_frame: int | None = None,
    error_code: int = 503,
    abnormal_close_on_frame: int | None = None,
    final_on_frame: int | None = None,
    never_finish: bool = False,
    close_without_finish: bool = False,
    stalled: bool = False,
    finish_delay: float = 0.0,
) -> Callable[[FakeProviderWs, object], None]:
    """
    Scripted Soniox. ``stalled`` reports no processed audio until the end
    (a provider behind the stream); ``finish_delay`` delays the final result.
    """
    state = {"frames": 0, "ms": 0.0}

    def script(ws: FakeProviderWs, data: object) -> None:
        if isinstance(data, bytes):
            state["frames"] += 1
            state["ms"] += len(data) / 32
            if state["frames"] == error_on_frame:
                message = "Service unavailable" if error_code == 503 else "Bad request"
                ws.reply({"error_code": error_code, "error_message": message})
                ws.close(1011)
                return
            if state["frames"] == abnormal_close_on_frame:
                ws.close(1011, abnormal=True)
                return
            if state["frames"] == final_on_frame:
                ws.reply({
                    "tokens": [{"text": "early ", "is_final": True}],
                    "final_audio_proc_ms": 100,
                    "total_audio_proc_ms": state["ms"],
                })
                return
            ws.reply({
                "tokens": [{"text": "...", "is_final": False}],
                "final_audio_proc_ms": 0,
                "total_audio_proc_ms": 0 if stalled else state["ms"],
            })
        elif data == "" and close_without_finish:
            ws.close(1000)
        elif data == "" and not never_finish:

            def finish() -> None:
                ms = state["ms"]
                ws.reply({
                    "tokens": [{"text": final_text, "is_final": True}],
                    "final_audio_proc_ms": ms,
                    "total_audio_proc_ms": ms,
                })
                ws.reply({
                    "finished": True,
                    "final_audio_proc_ms": ms,
                    "total_audio_proc_ms": ms,
                })
                ws.close(1000)

            if finish_delay:
                asyncio.get_running_loop().call_later(finish_delay, finish)
            else:
                finish()

    return script


def with_idle_timeout(
    script: Callable[[FakeProviderWs, object], None], seconds: float
) -> Callable[[FakeProviderWs, object], None]:
    """Answer 408 to a message after ``seconds`` of silence, like Soniox."""
    state = {"last": time.monotonic()}

    def wrapped(ws: FakeProviderWs, data: object) -> None:
        now = time.monotonic()
        idle, state["last"] = now - state["last"], now
        if idle > seconds:
            ws.reply({"error_code": 408, "error_message": "Request timeout."})
            ws.close(1000)
            return
        script(ws, data)

    return wrapped


def speechmatics_script(
    *,
    final_text: str = "salam",
    error_on_frame: int | None = None,
    start_error: str | None = None,
    start_silent: bool = False,
    close_before_start: bool = False,
) -> Callable[[FakeProviderWs, object], None]:
    state = {"seq": 0, "seconds": 0.0}

    def script(ws: FakeProviderWs, data: object) -> None:
        if isinstance(data, bytes):
            state["seq"] += 1
            state["seconds"] += len(data) / 32000
            if state["seq"] == error_on_frame:
                ws.reply({
                    "message": "Error",
                    "type": "invalid_audio_type",
                    "reason": "Invalid audio type: Could not determine type of stream.",
                })
                ws.close(1005)
                return
            ws.reply({"message": "AudioAdded", "seq_no": state["seq"]})
            if state["seq"] == 1:
                ws.reply({"message": "Warning", "type": "duration_limit_exceeded"})
                ws.reply("not-json")
            return
        message = json.loads(str(data))
        if message["message"] == "StartRecognition":
            if close_before_start:
                ws.close(1005)
            elif start_error:
                ws.reply({"message": "Error", "type": start_error, "reason": "bad"})
                ws.close(1005)
            elif not start_silent:
                ws.reply({"message": "Warning", "type": "duration_limit_exceeded"})
                ws.reply("not-json")
                ws.reply("[1, 2]")
                ws.reply({"message": "RecognitionStarted", "id": "sm-1"})
        elif message["message"] == "EndOfStream":
            ws.reply({
                "message": "AddTranscript",
                "metadata": {
                    "transcript": final_text,
                    "start_time": 0.0,
                    "end_time": state["seconds"],
                },
            })
            ws.reply({"message": "EndOfTranscript"})
            ws.close(1000)

    return script


class FakeClient:
    """Client WebSocket fed from a queue; sends after disconnect raise."""

    def __init__(self) -> None:
        self.inbox: asyncio.Queue[dict] = asyncio.Queue()
        self.sent: list[dict] = []
        self.closed = False
        self.disconnected = False
        self.accept = AsyncMock()
        self.query_params: dict = {}

    async def receive(self) -> dict:
        message = await self.inbox.get()
        if message["type"] == "websocket.disconnect":
            self.disconnected = True
        return message

    async def send_text(self, text: str) -> None:
        if self.disconnected:
            raise RuntimeError("closed")
        self.sent.append(json.loads(text))

    async def close(self, code: int | None = None) -> None:
        if self.disconnected:
            raise RuntimeError("closed")
        self.closed = True

    def config(self, **config: object) -> FakeClient:
        self.inbox.put_nowait({"type": "websocket.receive", "text": json.dumps(config)})
        return self

    def audio(self, *frames: bytes) -> FakeClient:
        for data in frames:
            self.inbox.put_nowait({"type": "websocket.receive", "bytes": data})
        return self

    def text(self, text: str) -> FakeClient:
        self.inbox.put_nowait({"type": "websocket.receive", "text": text})
        return self

    def end(self) -> FakeClient:
        return self.text('{"type":"end"}')

    def disconnect(self) -> FakeClient:
        self.inbox.put_nowait({"type": "websocket.disconnect", "code": 1001})
        return self

    def of_type(self, kind: str) -> list[dict]:
        return [m for m in self.sent if m.get("type") == kind]


@pytest.fixture
def bridge(monkeypatch):
    """Patch credentials, providers, persistence and metering for the bridge."""
    breaker = CircuitBreaker(error_threshold=3, cooldown_seconds=120)
    providers: dict[str, list[object]] = {SONIOX_URL: [], SPEECHMATICS_RT_URL: []}
    connects: list[str] = []
    connect_kwargs: list[dict] = []

    def connect(url: str, **kwargs: object) -> object:
        connects.append(url)
        connect_kwargs.append(kwargs)
        assert "additional_headers" in kwargs
        item = providers[url].pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    persist = AsyncMock(
        return_value=(SimpleNamespace(uid="task-1"), "https://media/x.ogg", None)
    )
    meter = AsyncMock()
    upload = AsyncMock(return_value="https://media/x.ogg")
    vocabulary = AsyncMock(return_value=[])
    monkeypatch.setattr(realtime, "stt_circuit_breaker", breaker)
    monkeypatch.setattr(realtime.Settings, "soniox_api_key", "sk-test")
    monkeypatch.setattr(realtime.Settings, "speechmatics_api_key", "sm-test")
    monkeypatch.setattr(realtime.Settings, "soniox_ws_url", SONIOX_URL)
    monkeypatch.setattr(realtime.Settings, "soniox_rt_max_buffer_bytes", 1_000_000)
    monkeypatch.setattr(realtime, "authenticate_websocket", lambda ws: USER)
    monkeypatch.setattr("apps.dictation.services.get_vocabulary_terms", vocabulary)
    monkeypatch.setattr(realtime, "persist_realtime_session", persist)
    monkeypatch.setattr(realtime, "meter_realtime_session", meter)
    monkeypatch.setattr(realtime, "upload_realtime_audio", upload)
    monkeypatch.setattr(realtime, "REPLAY_SPEEDUP", 0.0)
    monkeypatch.setattr(realtime.websockets, "connect", connect)
    return SimpleNamespace(
        breaker=breaker,
        providers=providers,
        connects=connects,
        connect_kwargs=connect_kwargs,
        persist=persist,
        meter=meter,
        upload=upload,
        vocabulary=vocabulary,
    )


def open_soniox(breaker: CircuitBreaker) -> None:
    breaker.providers["soniox"].last_tripped_at = time.time()


async def run(client: FakeClient) -> None:
    await asyncio.wait_for(realtime.handle_realtime_session(client), timeout=5)
    await asyncio.wait_for(realtime.drain_after_finish(), timeout=5)


def errors_logged(caplog) -> list[logging.LogRecord]:
    return [r for r in caplog.records if r.levelno >= logging.ERROR]


@pytest.mark.unit
class TestProviderFailover:
    @pytest.mark.asyncio
    async def test_speechmatics_error_then_silent_close_recovers_on_soniox(
        self, bridge, caplog
    ) -> None:
        """AI-TOOLKIT-4/5: the user now gets text, not an error and a lost take."""
        open_soniox(bridge.breaker)
        sm = FakeProviderWs(speechmatics_script(error_on_frame=1))
        soniox = FakeProviderWs(soniox_script())
        bridge.providers[SPEECHMATICS_RT_URL].append(sm)
        bridge.providers[SONIOX_URL].append(soniox)
        client = (
            FakeClient().config(**PCM_CONFIG).audio(frame(1), frame(2), frame(3)).end()
        )
        before = realtime.FAILOVER_TOTAL.value(
            from_provider="speechmatics", to_provider="soniox"
        )

        with caplog.at_level(logging.INFO):
            await run(client)

        assert client.of_type("error") == []
        assert [m["text"] for m in client.of_type("final")] == ["salam"]
        assert client.of_type("finished")[0]["task_uid"] == "task-1"
        assert client.closed
        assert soniox.audio() == frame(1) + frame(2) + frame(3)
        kwargs = bridge.persist.await_args.kwargs
        assert kwargs["provider"] == "soniox"
        assert kwargs["failure_reason"] is None
        assert kwargs["audio"] == frame(1) + frame(2) + frame(3)
        assert kwargs["session_meta"]["providers"] == ["speechmatics", "soniox"]
        assert kwargs["session_meta"]["failover"] is True
        meter = bridge.meter.await_args.kwargs
        assert meter["provider"] == "soniox"
        assert meter["audio_duration_ms"] == pytest.approx(300)
        # invalid_audio_type rejects this session's request, not Speechmatics.
        assert bridge.breaker.providers["speechmatics"].consecutive_errors == 0
        assert "breaker_counted=False" in caplog.text
        assert errors_logged(caplog) == []
        assert "stt.session_failover" in caplog.text
        assert "invalid_audio_type" in caplog.text
        assert {kw["close_timeout"] for kw in bridge.connect_kwargs} == {
            realtime.UPSTREAM_CLOSE_TIMEOUT_SECONDS
        }
        assert (
            realtime.FAILOVER_TOTAL.value(
                from_provider="speechmatics", to_provider="soniox"
            )
            == before + 1
        )

    @pytest.mark.asyncio
    async def test_the_attempt_id_reaches_the_charge_and_the_record(
        self, bridge
    ) -> None:
        # One attempt is charged once: the live part must name its attempt.
        soniox = FakeProviderWs(soniox_script())
        bridge.providers[SONIOX_URL].append(soniox)
        client = (
            FakeClient().config(**PCM_CONFIG, attempt_id="op-42").audio(frame(1)).end()
        )

        await run(client)

        assert bridge.meter.await_args.kwargs["attempt_id"] == "op-42"
        assert bridge.persist.await_args.kwargs["session_meta"]["attempt_id"] == "op-42"
        # Never forwarded to the provider.
        assert all("op-42" not in str(item) for item in soniox.sent)

    async def test_the_qalam_segments_mode_reaches_the_charge(self, bridge) -> None:
        # The Qalam live text sends new audio on each reconnect: its live
        # links of one recording add up (owner, 2026-11-13).
        soniox = FakeProviderWs(soniox_script())
        bridge.providers[SONIOX_URL].append(soniox)
        client = (
            FakeClient()
            .config(**PCM_CONFIG, attempt_id="rec-7", attempt_mode="segments")
            .audio(frame(1))
            .end()
        )

        await run(client)

        assert bridge.meter.await_args.kwargs["attempt_mode"] == "segments"
        meta = bridge.persist.await_args.kwargs["session_meta"]
        assert meta["attempt_mode"] == "segments"
        assert all("segments" not in str(item) for item in soniox.sent)

    async def test_an_unknown_attempt_mode_is_dropped(self, bridge) -> None:
        bridge.providers[SONIOX_URL].append(FakeProviderWs(soniox_script()))
        client = (
            FakeClient()
            .config(**PCM_CONFIG, attempt_id="rec-7", attempt_mode="sum-all")
            .audio(frame(1))
            .end()
        )

        await run(client)

        assert bridge.meter.await_args.kwargs["attempt_mode"] is None
        assert "attempt_mode" not in bridge.persist.await_args.kwargs["session_meta"]

    async def test_without_attempt_id_the_session_is_charged_as_before(
        self, bridge
    ) -> None:
        bridge.providers[SONIOX_URL].append(FakeProviderWs(soniox_script()))
        client = FakeClient().config(**PCM_CONFIG).audio(frame(1)).end()

        await run(client)

        assert bridge.meter.await_args.kwargs["attempt_id"] is None
        assert bridge.meter.await_args.kwargs["attempt_mode"] is None
        assert "attempt_id" not in bridge.persist.await_args.kwargs["session_meta"]

    async def test_both_providers_fail_one_typed_error_and_recording_persisted(
        self, bridge, caplog
    ) -> None:
        open_soniox(bridge.breaker)
        bridge.providers[SPEECHMATICS_RT_URL].append(
            FakeProviderWs(speechmatics_script(start_error="not_authorised"))
        )
        bridge.providers[SONIOX_URL].append(
            FakeProviderWs(soniox_script(error_on_frame=1))
        )
        client = FakeClient().config(**PCM_CONFIG).audio(frame(1), frame(2)).end()

        with caplog.at_level(logging.INFO):
            await run(client)

        errors = client.of_type("error")
        assert errors == [
            {
                "type": "error",
                "code": "provider_error",
                "provider": "soniox",
                "reason": "error_503",
                "retryable": True,
                "detail": "Realtime session failed",
                "task_uid": "task-1",
            }
        ]
        assert client.of_type("finished") == []
        kwargs = bridge.persist.await_args.kwargs
        assert kwargs["failure_reason"] == "error_503"
        assert kwargs["failure_detail"] == "Service unavailable"
        assert kwargs["audio"] == frame(1) + frame(2)
        bridge.meter.assert_not_awaited()
        assert bridge.breaker.providers["speechmatics"].consecutive_errors == 1
        assert bridge.breaker.providers["soniox"].consecutive_errors == 1
        failed = errors_logged(caplog)
        assert len(failed) == 1
        assert "Realtime session failed session=" in failed[0].getMessage()
        assert failed[0].exc_info is None

    @pytest.mark.asyncio
    @pytest.mark.parametrize("client_stays", [True, False])
    async def test_a_session_without_audio_is_not_sent_and_not_an_error(
        self, bridge, caplog, client_stays: bool
    ) -> None:
        """2026-12-31: closed 2 s after the start, 0 bytes; it paged the owner."""
        soniox = FakeProviderWs(soniox_script())
        bridge.providers[SONIOX_URL].append(soniox)
        client = FakeClient().config(**PCM_CONFIG)
        client = client.end() if client_stays else client.disconnect()
        outcomes = realtime.SESSIONS_TOTAL
        before = outcomes.value(provider="soniox", outcome="no_audio")

        with caplog.at_level(logging.INFO):
            await run(client)

        assert "" not in soniox.sent  # no end of stream for an empty stream
        assert bridge.connects == [SONIOX_URL]  # no second provider
        assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []
        assert "outcome=no_audio" in caplog.text
        assert outcomes.value(provider="soniox", outcome="no_audio") == before + 1
        assert bridge.breaker.providers["soniox"].consecutive_errors == 0
        bridge.meter.assert_not_awaited()
        # A client that is still there may hold the sound itself: it is told
        # to try again, as before.
        errors = client.of_type("error")
        assert [e["reason"] for e in errors] == (["no_audio"] if client_stays else [])
        assert all(e["retryable"] for e in errors)

    @pytest.mark.asyncio
    async def test_no_audio_answer_of_soniox_is_not_an_error(
        self, bridge, caplog
    ) -> None:
        def script(ws: FakeProviderWs, data: object) -> None:
            ws.reply({"error_code": 400, "error_message": "No audio received."})
            ws.close(1000)

        bridge.providers[SONIOX_URL].append(FakeProviderWs(script))

        with caplog.at_level(logging.INFO):
            await run(FakeClient().config(**PCM_CONFIG))

        assert bridge.connects == [SONIOX_URL]
        assert [r for r in caplog.records if r.levelno >= logging.WARNING] == []

    @pytest.mark.asyncio
    async def test_no_audio_answer_after_real_audio_goes_to_the_next_provider(
        self, bridge
    ) -> None:
        def script(ws: FakeProviderWs, data: object) -> None:
            if data == "":
                ws.reply({"error_code": 400, "error_message": "No audio received."})
                ws.close(1000)

        sm = FakeProviderWs(speechmatics_script(final_text="salam"))
        bridge.providers[SONIOX_URL].append(FakeProviderWs(script))
        bridge.providers[SPEECHMATICS_RT_URL].append(sm)

        await run(FakeClient().config(**PCM_CONFIG).audio(frame(1), frame(2)).end())

        assert sm.audio() == frame(1) + frame(2)
        assert bridge.persist.await_args.kwargs["transcript"] == "salam"

    @pytest.mark.asyncio
    async def test_soniox_mid_session_error_replays_only_unfinalized_audio(
        self, bridge
    ) -> None:
        soniox = FakeProviderWs(soniox_script(final_on_frame=2, error_on_frame=3))
        sm = FakeProviderWs(speechmatics_script(final_text="dovom"))
        bridge.providers[SONIOX_URL].append(soniox)
        bridge.providers[SPEECHMATICS_RT_URL].append(sm)
        client = (
            FakeClient()
            .config(**PCM_CONFIG)
            .audio(frame(1), frame(2), frame(3), frame(4))
            .end()
        )

        await run(client)

        # Soniox finalized the first 100 ms; only the rest is replayed.
        assert sm.audio() == frame(2) + frame(3) + frame(4)
        assert [m["text"] for m in client.of_type("final")] == ["early ", "dovom"]
        assert client.of_type("error") == []
        kwargs = bridge.persist.await_args.kwargs
        assert kwargs["transcript"] == "early dovom"
        assert kwargs["provider"] == "speechmatics"
        assert bridge.meter.await_args.kwargs["audio_duration_ms"] == pytest.approx(400)
        eos = [m for m in sm.json_sent() if m.get("message") == "EndOfStream"]
        assert eos == [{"message": "EndOfStream", "last_seq_no": 3}]
        # Session-wide progress (100 ms by Soniox + 300 ms by Speechmatics),
        # not the failed Soniox attempt's counters (100/200).
        finished = client.of_type("finished")[0]
        assert (finished["final_audio_proc_ms"], finished["total_audio_proc_ms"]) == (
            400,
            400,
        )
        assert (kwargs["final_audio_proc_ms"], kwargs["total_audio_proc_ms"]) == (
            400,
            400,
        )

    @pytest.mark.asyncio
    async def test_abnormal_upstream_close_fails_over(self, bridge) -> None:
        bridge.providers[SONIOX_URL].append(
            FakeProviderWs(soniox_script(abnormal_close_on_frame=1))
        )
        bridge.providers[SPEECHMATICS_RT_URL].append(
            FakeProviderWs(speechmatics_script())
        )
        client = FakeClient().config(**PCM_CONFIG).audio(frame(1), frame(2)).end()

        await run(client)

        assert client.of_type("error") == []
        assert bridge.persist.await_args.kwargs["provider"] == "speechmatics"
        assert bridge.breaker.providers["soniox"].consecutive_errors == 1

    @pytest.mark.asyncio
    async def test_finish_timeout_fails_over(self, bridge, monkeypatch) -> None:
        monkeypatch.setattr(realtime, "FINISH_TIMEOUT_SECONDS", 0.05)
        bridge.providers[SONIOX_URL].append(
            FakeProviderWs(soniox_script(never_finish=True))
        )
        bridge.providers[SPEECHMATICS_RT_URL].append(
            FakeProviderWs(speechmatics_script())
        )
        client = FakeClient().config(**PCM_CONFIG).audio(frame(1)).end()

        await run(client)

        assert client.of_type("finished")
        assert bridge.persist.await_args.kwargs["session_meta"]["providers"] == [
            "soniox",
            "speechmatics",
        ]

    @pytest.mark.asyncio
    async def test_provider_behind_the_stream_gets_time_for_its_backlog(
        self, bridge, monkeypatch
    ) -> None:
        """
        A fixed finish timeout failed over (or failed) a provider that was
        still working through audio it had received; the wait now grows with
        the measured backlog.
        """
        monkeypatch.setattr(realtime, "FINISH_TIMEOUT_SECONDS", 0.05)
        soniox = FakeProviderWs(soniox_script(stalled=True, finish_delay=0.3))
        bridge.providers[SONIOX_URL].append(soniox)
        client = FakeClient().config(**PCM_CONFIG).audio(*map(frame, range(10))).end()

        await run(client)

        assert bridge.connects == [SONIOX_URL]
        assert [m["text"] for m in client.of_type("final")] == ["salam"]
        assert client.of_type("finished")
        assert bridge.persist.await_args.kwargs["failure_reason"] is None

    @pytest.mark.asyncio
    async def test_soniox_request_errors_fail_over_without_tripping_breaker(
        self, bridge, caplog
    ) -> None:
        """
        One user's bad request (e.g. a 400 for a too-long context) must not
        move every user to the backup, as AI-TOOLKIT-3/6 did with lag.
        """
        for _ in range(3):
            bridge.providers[SONIOX_URL].append(
                FakeProviderWs(soniox_script(error_on_frame=1, error_code=400))
            )
            bridge.providers[SPEECHMATICS_RT_URL].append(
                FakeProviderWs(speechmatics_script())
            )

        with caplog.at_level(logging.WARNING):
            for _ in range(3):
                client = FakeClient().config(**PCM_CONFIG).audio(frame(1)).end()
                await run(client)
                assert client.of_type("finished")
                assert client.of_type("error") == []

        assert bridge.breaker.providers["soniox"].consecutive_errors == 0
        assert not bridge.breaker.is_open("soniox")
        assert caplog.text.count("reason=error_400") >= 3
        assert "TRIPPED" not in caplog.text

    @pytest.mark.asyncio
    async def test_upstream_close_without_finish_fails_over(self, bridge) -> None:
        """A clean close before 'finished' used to count as a Soniox success."""
        bridge.providers[SONIOX_URL].append(
            FakeProviderWs(soniox_script(close_without_finish=True))
        )
        sm = FakeProviderWs(speechmatics_script())
        bridge.providers[SPEECHMATICS_RT_URL].append(sm)
        client = FakeClient().config(**PCM_CONFIG).audio(frame(1), frame(2)).end()

        await run(client)

        assert sm.audio() == frame(1) + frame(2)
        assert client.of_type("finished")
        assert bridge.breaker.providers["soniox"].consecutive_errors == 1

    @pytest.mark.asyncio
    async def test_container_audio_fails_over_before_any_final(self, bridge) -> None:
        ogg = b"OggS" + bytes(range(256)) * 80  # > one 16 KiB replay chunk
        bridge.providers[SONIOX_URL].append(
            FakeProviderWs(soniox_script(error_on_frame=1))
        )
        sm = FakeProviderWs(speechmatics_script())
        bridge.providers[SPEECHMATICS_RT_URL].append(sm)
        client = FakeClient().config(audio_format="ogg").audio(ogg).end()

        await run(client)

        assert sm.json_sent()[0]["audio_format"] == {"type": "file"}
        assert sm.audio() == ogg
        assert client.of_type("error") == []
        assert bridge.persist.await_args.kwargs["audio_duration_ms"] > 0

    @pytest.mark.asyncio
    async def test_failure_after_client_left_is_persisted_without_failover(
        self, bridge, monkeypatch
    ) -> None:
        monkeypatch.setattr(realtime, "FINISH_TIMEOUT_SECONDS", 0.05)
        bridge.providers[SONIOX_URL].append(
            FakeProviderWs(soniox_script(never_finish=True))
        )
        client = FakeClient().config(**PCM_CONFIG).audio(frame(1)).disconnect()

        await run(client)

        assert bridge.connects == [SONIOX_URL]
        kwargs = bridge.persist.await_args.kwargs
        assert kwargs["failure_reason"] == "finish_timeout"
        assert kwargs["audio"] == frame(1)
        bridge.meter.assert_not_awaited()
        assert [m for m in client.sent if m["type"] != "progress"] == []

    @pytest.mark.asyncio
    async def test_persist_problem_is_reported_before_finished(self, bridge) -> None:
        bridge.persist.return_value = (
            SimpleNamespace(uid="t-2"),
            None,
            "Failed to upload recorded audio",
        )
        bridge.providers[SONIOX_URL].append(FakeProviderWs(soniox_script()))
        client = FakeClient().config(**PCM_CONFIG).audio(frame(1)).end()

        await run(client)

        kinds = [m["type"] for m in client.sent if m["type"] in {"error", "finished"}]
        assert kinds == ["error", "finished"]
        assert client.of_type("error")[0]["detail"] == "Failed to upload recorded audio"

    @pytest.mark.parametrize(
        ("failure", "reason"),
        [
            (OSError("network unreachable"), "connect_failed"),
            (
                InvalidStatus(Response(401, "Unauthorized", Headers())),
                "connect_rejected",
            ),
        ],
    )
    @pytest.mark.asyncio
    async def test_connect_failure_fails_over(
        self, bridge, caplog, failure, reason
    ) -> None:
        bridge.providers[SONIOX_URL].append(failure)
        bridge.providers[SPEECHMATICS_RT_URL].append(
            FakeProviderWs(speechmatics_script())
        )
        client = FakeClient().config(**PCM_CONFIG).audio(frame(1)).end()

        with caplog.at_level(logging.WARNING):
            await run(client)

        assert client.of_type("finished")
        assert f"reason={reason}" in caplog.text

    @pytest.mark.parametrize(
        "script",
        [
            speechmatics_script(start_silent=True),
            speechmatics_script(close_before_start=True),
        ],
    )
    @pytest.mark.asyncio
    async def test_speechmatics_never_starting_fails_over(
        self, bridge, monkeypatch, script
    ) -> None:
        monkeypatch.setattr(realtime, "START_TIMEOUT_SECONDS", 0.05)
        open_soniox(bridge.breaker)
        bridge.providers[SPEECHMATICS_RT_URL].append(FakeProviderWs(script))
        bridge.providers[SONIOX_URL].append(FakeProviderWs(soniox_script()))
        client = FakeClient().config(**PCM_CONFIG).audio(frame(1)).end()

        await run(client)

        assert client.of_type("finished")
        assert bridge.persist.await_args.kwargs["provider"] == "soniox"


@pytest.mark.unit
class TestRoutingAndClientEdges:
    @pytest.mark.asyncio
    async def test_auto_format_never_routes_to_speechmatics(
        self, bridge, caplog
    ) -> None:
        """WebM from MediaRecorder is not a Speechmatics RT file format."""
        open_soniox(bridge.breaker)
        bridge.providers[SONIOX_URL].append(FakeProviderWs(soniox_script()))
        client = FakeClient().config(audio_format="auto").audio(b"webm-bytes").end()

        with caplog.at_level(logging.INFO):
            await run(client)

        assert bridge.connects == [SONIOX_URL]
        assert client.of_type("finished")
        assert "cannot use speechmatics" in caplog.text
        # Soniox-only sessions keep the Soniox progress billing rule.
        assert bridge.meter.await_args.kwargs["audio_duration_ms"] is None

    @pytest.mark.asyncio
    async def test_speechmatics_session_records_provider_language_and_vocabulary(
        self, bridge
    ) -> None:
        open_soniox(bridge.breaker)
        bridge.vocabulary.return_value = ["Mirza", "  ", "Kubernetes"]
        sm = FakeProviderWs(speechmatics_script())
        bridge.providers[SPEECHMATICS_RT_URL].append(sm)
        client = (
            FakeClient()
            .config(**PCM_CONFIG, language_hints=["en", "fa"])
            .audio(*(frame(i) for i in range(5)))
            .text('{"type":"keepalive"}')
            .end()
        )

        await run(client)

        start = sm.json_sent()[0]
        assert start["transcription_config"]["language"] == "en"
        assert start["transcription_config"]["additional_vocab"] == [
            {"content": "Mirza"},
            {"content": "Kubernetes"},
        ]
        assert start["audio_format"] == {
            "type": "raw",
            "encoding": "pcm_s16le",
            "sample_rate": 16000,
        }
        kwargs = bridge.persist.await_args.kwargs
        assert kwargs["provider"] == "speechmatics"
        assert kwargs["audio_duration_ms"] == pytest.approx(500)
        meter = bridge.meter.await_args.kwargs
        assert meter["provider"] == "speechmatics"
        assert meter["audio_duration_ms"] == pytest.approx(500)
        assert bridge.breaker.providers["speechmatics"].consecutive_errors == 0

    @pytest.mark.asyncio
    async def test_client_disconnect_on_speechmatics_sends_end_of_stream(
        self, bridge, caplog
    ) -> None:
        """A client leaving is not a provider fault and must not hang the bridge."""
        open_soniox(bridge.breaker)
        sm = FakeProviderWs(speechmatics_script())
        bridge.providers[SPEECHMATICS_RT_URL].append(sm)
        client = (
            FakeClient().config(**PCM_CONFIG).audio(frame(1), frame(2)).disconnect()
        )

        with caplog.at_level(logging.INFO):
            await run(client)

        eos = [m for m in sm.json_sent() if m.get("message") == "EndOfStream"]
        assert eos == [{"message": "EndOfStream", "last_seq_no": 2}]
        assert bridge.breaker.providers["speechmatics"].consecutive_errors == 0
        kwargs = bridge.persist.await_args.kwargs
        assert kwargs["failure_reason"] is None
        assert kwargs["session_meta"]["end_reason"] == "client_disconnected"
        bridge.meter.assert_awaited_once()
        assert [m for m in client.sent if m["type"] != "progress"] == []
        assert errors_logged(caplog) == []

    @pytest.mark.asyncio
    async def test_client_disconnect_on_soniox_does_not_log_failure(
        self, bridge, caplog
    ) -> None:
        """The old bridge sent 'finished' to the closed socket and logged a failure."""
        soniox = FakeProviderWs(soniox_script())
        bridge.providers[SONIOX_URL].append(soniox)
        client = FakeClient().config(**PCM_CONFIG).audio(frame(1)).disconnect()

        with caplog.at_level(logging.INFO):
            await run(client)

        assert "" in soniox.sent  # end of stream reached Soniox
        assert errors_logged(caplog) == []
        bridge.meter.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_silent_client_keeps_soniox_alive_until_it_leaves(
        self, bridge, monkeypatch, caplog
    ) -> None:
        """
        A client that stops sending audio but keeps its socket open (seen in
        production: 28-62 s idle, then a new dictation closed the old one)
        must not let Soniox's idle timeout end the stream with 408.
        """
        monkeypatch.setattr(realtime, "SONIOX_KEEPALIVE_SECONDS", 0.02)
        soniox = FakeProviderWs(with_idle_timeout(soniox_script(), 0.1))
        bridge.providers[SONIOX_URL].append(soniox)
        client = FakeClient().config(**PCM_CONFIG).audio(frame(1))
        asyncio.get_running_loop().call_later(0.3, client.disconnect)

        with caplog.at_level(logging.INFO):
            await run(client)

        assert {"type": "keepalive"} in soniox.json_sent()
        assert bridge.persist.await_args.kwargs["failure_reason"] is None
        assert bridge.connects == [SONIOX_URL]  # no failover was needed
        assert errors_logged(caplog) == []

    @pytest.mark.asyncio
    async def test_controls_and_invalid_messages(self, bridge) -> None:
        soniox = FakeProviderWs(soniox_script())
        bridge.providers[SONIOX_URL].append(soniox)
        client = (
            FakeClient()
            .config(**PCM_CONFIG)
            .text("not json")
            .text("[1]")
            .text('{"type":"bogus"}')
            .text('{"type":"finalize"}')
            .text('{"type":"keepalive"}')
            .audio(frame(1))
            .audio(b"")  # an empty binary frame ends the stream
            .audio(frame(2))  # audio after the end is dropped
        )

        await run(client)

        codes = [m.get("code") for m in client.of_type("error")]
        assert codes == ["invalid_control", "invalid_control"]
        assert {"type": "finalize"} in soniox.json_sent()
        assert {"type": "keepalive"} in soniox.json_sent()
        assert soniox.audio() == frame(1)
        assert client.of_type("finished")

    @pytest.mark.asyncio
    async def test_audio_buffer_limit_ends_stream_with_typed_error(
        self, bridge, monkeypatch
    ) -> None:
        monkeypatch.setattr(realtime.Settings, "soniox_rt_max_buffer_bytes", FRAME + 10)
        soniox = FakeProviderWs(soniox_script())
        bridge.providers[SONIOX_URL].append(soniox)
        client = FakeClient().config(**PCM_CONFIG).audio(frame(1), frame(2), frame(3))

        await run(client)

        errors = client.of_type("error")
        assert errors[0]["code"] == "audio_buffer_limit"
        assert errors[0]["retryable"] is False
        assert soniox.audio() == frame(1)
        assert bridge.persist.await_args.kwargs["session_meta"]["end_reason"] == (
            "audio_buffer_limit"
        )

    @pytest.mark.asyncio
    async def test_internal_error_persists_recording_without_charging_provider(
        self, bridge, caplog
    ) -> None:
        bridge.providers[SONIOX_URL].append(FakeProviderWs(soniox_script()))
        client = FakeClient().config(**PCM_CONFIG).audio(frame(1)).end()

        with (
            patch.object(
                realtime._SonioxStream, "on_message", side_effect=TypeError("bug")
            ),
            caplog.at_level(logging.INFO),
        ):
            await run(client)

        kwargs = bridge.persist.await_args.kwargs
        assert kwargs["failure_reason"] == "internal_error"
        assert kwargs["audio"] == frame(1)
        assert bridge.breaker.providers["soniox"].consecutive_errors == 0
        assert client.of_type("error")[0]["code"] == "internal_error"
        assert "Realtime session internal error" in caplog.text
        assert len(errors_logged(caplog)) == 1  # the traceback, not a duplicate

    @pytest.mark.asyncio
    async def test_client_reader_crash_ends_the_session(self, bridge, caplog) -> None:
        soniox = FakeProviderWs(soniox_script())
        bridge.providers[SONIOX_URL].append(soniox)
        client = FakeClient().config(**PCM_CONFIG)
        receive = client.receive
        calls = {"n": 0}

        async def flaky_receive() -> dict:
            calls["n"] += 1
            if calls["n"] == 1:
                return await receive()
            raise ValueError("bad-frame")

        client.receive = flaky_receive

        with caplog.at_level(logging.INFO):
            await run(client)

        assert "Realtime client reader failed" in caplog.text
        assert "" in soniox.sent
        assert bridge.persist.await_args.kwargs["session_meta"]["end_reason"] == (
            "client_reader_error"
        )

    @pytest.mark.asyncio
    async def test_unreachable_client_is_recorded_not_raised(
        self, bridge, caplog
    ) -> None:
        bridge.providers[SONIOX_URL].append(FakeProviderWs(soniox_script()))
        client = FakeClient().config(**PCM_CONFIG).audio(frame(1)).end()
        client.send_text = AsyncMock(side_effect=RuntimeError("gone"))

        with caplog.at_level(logging.INFO):
            await run(client)

        assert "Realtime client unreachable (RuntimeError)" in caplog.text
        assert errors_logged(caplog) == []

    @pytest.mark.asyncio
    async def test_no_provider_configured_fails_cleanly(
        self, bridge, monkeypatch
    ) -> None:
        monkeypatch.setattr(realtime.Settings, "speechmatics_api_key", None)
        monkeypatch.setattr(realtime, "_provider_plan", lambda session: [])
        client = FakeClient().config(**PCM_CONFIG).end()

        await run(client)

        assert bridge.persist.await_args.kwargs["failure_reason"] == "not_configured"
        assert client.of_type("error")[0]["reason"] == "not_configured"


def _session(**overrides: object) -> realtime._Session:
    values: dict = {
        "websocket": MagicMock(),
        "user": USER,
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


@pytest.mark.unit
class TestFailoverReplay:
    def _failure(self) -> realtime.RealtimeProviderError:
        return realtime.RealtimeProviderError("soniox", "error_503", "x")

    def test_container_audio_replays_everything_before_any_final(self) -> None:
        session = _session(audio_format="ogg", bytes_per_second=None, frame_bytes=1)
        session.record_audio(b"OggS-header-and-data")
        queue: asyncio.Queue = asyncio.Queue()
        queue.put_nowait(("audio", b"OggS-header-and-data"))
        queue.put_nowait(("keepalive", b""))

        replay = realtime._failover_replay(
            session, queue, self._failure(), "speechmatics"
        )

        assert replay == (b"OggS-header-and-data", 0.0)
        assert queue.get_nowait() == ("keepalive", b"")
        assert queue.empty()

    @pytest.mark.parametrize(
        "case", ["finals_sent", "client_gone", "buffer_full", "too_long"]
    )
    def test_failover_is_skipped_when_replay_is_unsafe(self, case, caplog) -> None:
        session = _session(audio_buffer=realtime.AudioBuffer(3_000_000))
        if case == "finals_sent":
            session = _session(audio_format="ogg", bytes_per_second=None)
            session.final_text_parts.append("salam")
        elif case == "client_gone":
            session.client_gone = True
        elif case == "buffer_full":
            session = _session(
                save_audio=False,
                audio_buffer=realtime.AudioBuffer(0, enabled=False),
                replay_buffer=realtime.AudioBuffer(4),
            )
        session.record_audio(b"x" * 8)
        if case == "too_long":
            session.record_audio(b"\0" * 32000 * 61)  # 61 s not final yet

        with caplog.at_level(logging.INFO):
            assert (
                realtime._failover_replay(
                    session, asyncio.Queue(), self._failure(), "speechmatics"
                )
                is None
            )
        assert "Realtime failover skipped" in caplog.text

    def test_unsaved_audio_still_replays_from_the_replay_buffer(self) -> None:
        session = _session(
            save_audio=False,
            audio_buffer=realtime.AudioBuffer(0, enabled=False),
            replay_buffer=realtime.AudioBuffer(100),
        )
        session.record_audio(b"\x01\x02" * 4)
        queue: asyncio.Queue = asyncio.Queue()
        session.end_requested = True

        replay, offset_ms = realtime._failover_replay(
            session, queue, self._failure(), "speechmatics"
        )

        assert replay == b"\x01\x02" * 4
        assert offset_ms == pytest.approx(0)
        assert queue.get_nowait() == ("end", b"")
        assert session.audio_buffer.getvalue() == b""

    @pytest.mark.asyncio
    async def test_replay_is_paced_for_raw_audio(self, monkeypatch) -> None:
        monkeypatch.setattr(realtime, "REPLAY_SPEEDUP", 4.0)
        sleeps: list[float] = []

        async def fake_sleep(seconds: float) -> None:
            sleeps.append(seconds)

        stream = SimpleNamespace(send_audio=AsyncMock())
        monkeypatch.setattr(realtime, "_replay_sleep", fake_sleep)
        await realtime._replay_audio(_session(), stream, MagicMock(), b"\0" * 8000)

        sizes = [len(call.args[1]) for call in stream.send_audio.await_args_list]
        assert sizes == [3200, 3200, 1600]
        assert sleeps == [pytest.approx(0.025)] * 3


@pytest.mark.unit
class TestRecordingAndBilling:
    @pytest.mark.asyncio
    async def test_ffmpeg_failure_is_logged_and_never_stored_as_ogg(
        self, caplog
    ) -> None:
        proc = SimpleNamespace(
            returncode=1,
            communicate=AsyncMock(return_value=(b"", b"Unknown encoder 'libopus'")),
        )
        with (
            patch(
                "apps.transcribe.realtime.asyncio.create_subprocess_exec",
                AsyncMock(return_value=proc),
            ),
            caplog.at_level(logging.WARNING),
        ):
            recording = await realtime._package_recording(
                b"\x00\x01" * 1600, "pcm_s16le", 16000, 1
            )

        assert recording.filename == "realtime.wav"
        assert recording.container == "wav"
        assert recording.data.startswith(b"RIFF")
        failures = [r for r in caplog.records if r.levelno == logging.ERROR]
        assert len(failures) == 1
        assert "rc=1" in failures[0].getMessage()
        assert "Unknown encoder" in failures[0].getMessage()

    @pytest.mark.asyncio
    async def test_ffmpeg_missing_keeps_other_raw_audio_unencoded(self, caplog) -> None:
        with (
            patch(
                "apps.transcribe.realtime.asyncio.create_subprocess_exec",
                AsyncMock(side_effect=FileNotFoundError("ffmpeg")),
            ),
            caplog.at_level(logging.WARNING),
        ):
            recording = await realtime._package_recording(b"\0" * 64, "mulaw", 8000, 1)

        assert recording.container == "raw"
        assert recording.filename == "realtime.pcm"
        assert "ffmpeg could not run" in caplog.text
        assert await realtime._encode_pcm_to_ogg_opus(b"") is None

    @pytest.mark.asyncio
    async def test_containers_are_stored_as_received(self) -> None:
        with patch("apps.transcribe.realtime.asyncio.create_subprocess_exec") as spawn:
            recording = await realtime._package_recording(b"webm", "auto", None, 1)
        spawn.assert_not_called()
        assert recording == realtime._Recording(b"webm", "realtime.webm", "auto")

    @pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")
    @pytest.mark.asyncio
    async def test_real_ffmpeg_encodes_pcm_to_ogg(self) -> None:
        encoded = await realtime._encode_pcm_to_ogg_opus(b"\0\0" * 8000, 16000)
        assert encoded is not None
        assert encoded.startswith(b"OggS")
        recording = await realtime._package_recording(
            b"\0\0" * 24000, "pcm_s16le", 48000, 1
        )
        assert recording.filename == "realtime.ogg"
        assert recording.data.startswith(b"OggS")

    @pytest.mark.asyncio
    async def test_failed_session_is_persisted_with_reason_and_audio(self) -> None:
        with (
            patch(
                "apps.transcribe.realtime.media.upload_file",
                AsyncMock(return_value="https://media/f.webm"),
            ) as upload,
            patch(
                "apps.transcribe.realtime.TranscribeTask.create_item",
                AsyncMock(return_value=SimpleNamespace(uid="t-9")),
            ) as create,
        ):
            task, url, err = await realtime.persist_realtime_session(
                user=USER,
                audio=b"webm-bytes",
                audio_format="webm",
                model="stt-rt-v5",
                transcript="partial",
                final_audio_proc_ms=None,
                total_audio_proc_ms=None,
                provider="speechmatics",
                failure_reason="invalid_audio_type",
                failure_detail="Could not determine type of stream.",
                audio_duration_ms=4200,
                session_meta={"session_id": "s1", "providers": ["speechmatics"]},
            )

        assert (task.uid, url, err) == ("t-9", "https://media/f.webm", None)
        assert upload.await_args.args[0].name == "realtime.webm"
        item = create.await_args.args[0]
        assert item["task_status"] == realtime.TaskStatusEnum.error
        assert item["provider"] == "speechmatics"
        assert item["failure_code"] == "invalid_audio_type"
        assert item["failure_stage"] == "realtime"
        assert item["result"] == "partial"
        assert item["audio_duration_seconds"] == pytest.approx(4.2)
        assert item["meta_data"]["providers"] == ["speechmatics"]
        assert item["meta_data"]["audio_container"] == "webm"

    @pytest.mark.asyncio
    async def test_backup_provider_is_priced_like_soniox_without_its_own_price(
        self,
    ) -> None:
        """Production pricing names only Soniox; billing must not change."""
        pricing = {
            "transcribe": {"markup": 1.2, "providers": {"soniox": {"per_minute": 1}}}
        }
        with (
            patch.object(realtime.finance.Settings, "pricing", pricing),
            patch("apps.transcribe.realtime.finance.meter_cost", AsyncMock()) as meter,
        ):
            await realtime.meter_realtime_session(
                user_id="u1",
                model=None,
                final_audio_proc_ms=None,
                total_audio_proc_ms=None,
                provider="speechmatics",
                audio_duration_ms=60_000,
            )
            soniox_amount = realtime.finance.estimate_transcribe_cost(
                minutes=1.0, provider="soniox"
            )

        amount = meter.await_args.args[1]
        meta = meter.await_args.kwargs["meta_data"]
        assert amount == pytest.approx(soniox_amount)
        assert meta["provider"] == "speechmatics"
        assert meta["priced_as"] == "soniox"
        assert meta["audio_duration_seconds"] == pytest.approx(60)

    def test_explicit_backup_price_is_used(self) -> None:
        pricing = {"transcribe": {"providers": {"speechmatics": {"per_minute": 2}}}}
        with patch.object(realtime.finance.Settings, "pricing", pricing):
            assert realtime._price_provider("speechmatics") == "speechmatics"
        assert realtime._price_provider("soniox") == "soniox"


@pytest.mark.unit
class TestSpeechmaticsConfig:
    def test_vocabulary_is_trimmed_and_capped(self) -> None:
        config = build_speechmatics_start_config(
            "fa",
            audio_format="wav",
            additional_vocab=["a", " ", 7, *[f"t{i}" for i in range(1200)]],
        )
        vocab = config["transcription_config"]["additional_vocab"]
        assert vocab[0] == {"content": "a"}
        assert len(vocab) == 1000
        empty = build_speechmatics_start_config("fa", audio_format="wav")
        assert "additional_vocab" not in empty["transcription_config"]

    def test_raw_audio_needs_rate_and_mono(self) -> None:
        with pytest.raises(SpeechmaticsSampleRateError):
            build_speechmatics_start_config(audio_format="pcm_s16le")
        with pytest.raises(SpeechmaticsChannelError):
            build_speechmatics_start_config(
                audio_format="pcm_s16le", sample_rate=16000, num_channels=2
            )

    @pytest.mark.parametrize(
        ("audio_format", "rate", "expected"),
        [
            ("pcm_s16le", 16000, True),
            ("pcm_s16le", None, False),
            ("mulaw", 8000, True),
            ("alaw", 8000, False),
            ("wav", None, True),
            ("auto", None, False),
            ("webm", None, False),
        ],
    )
    def test_supported_formats(self, audio_format, rate, expected) -> None:
        assert speechmatics_supports(audio_format, sample_rate=rate) is expected

    def test_error_event_is_a_warning_not_an_error(self, caplog) -> None:
        with caplog.at_level(logging.DEBUG):
            out = normalize_speechmatics_message({
                "message": "Error",
                "type": "invalid_audio_type",
                "reason": "bad",
            })
        assert out == [{"type": "error", "detail": "bad"}]
        assert errors_logged(caplog) == []

    def test_partial_and_empty_transcripts(self) -> None:
        partial = {"message": "AddPartialTranscript", "metadata": {"transcript": "sa"}}
        assert normalize_speechmatics_message(partial) == [
            {"type": "partial", "text": "sa"}
        ]
        empty = {"message": "AddTranscript", "metadata": {"transcript": ""}}
        assert normalize_speechmatics_message(empty) == []


@pytest.mark.unit
@pytest.mark.asyncio
async def test_soniox_stream_measures_backlog_not_finalization_window(caplog) -> None:
    """
    AI-TOOLKIT-3 regression at the stream level: final lagging total by 5 s
    (normal Soniox finalization) for 30 s must not trip an enforcing breaker.
    """
    breaker = CircuitBreaker(latency_mode="enforce", lag_min_sessions=1)
    clock = {"now": 0.0}
    monitor = BacklogMonitor(
        provider="soniox",
        session_id="s",
        bytes_per_second=32000.0,
        breaker=breaker,
        clock=lambda: clock["now"],
    )
    session = _session()
    stream = realtime._SonioxStream(session, monitor=monitor)
    ws = SimpleNamespace(send=AsyncMock())
    with caplog.at_level(logging.DEBUG):
        for i in range(1, 301):
            await stream.send_audio(ws, b"\0" * FRAME)
            clock["now"] += 0.1
            total = i * 100 - 250
            stream.on_message({
                "tokens": [{"text": "x", "is_final": False}],
                "final_audio_proc_ms": max(0, total - 5000),
                "total_audio_proc_ms": total,
            })
    assert breaker.get_active_provider() == "soniox"
    assert session.progress == {"final": 24750, "total": 29750}
    assert session.finalized_ms == 24750
    assert "TRIPPED" not in caplog.text
    assert "High latency lag" not in caplog.text


@pytest.mark.unit
def test_finish_timeout_grows_with_backlog_and_is_capped(monkeypatch) -> None:
    monkeypatch.setattr(realtime, "FINISH_TIMEOUT_SECONDS", 15.0)
    session = _session(audio_buffer=realtime.AudioBuffer(10_000_000))
    session.record_audio(b"\0" * 32000 * 40)  # 40 s received
    session.provider_audio_ms = 10_000.0
    assert realtime._finish_timeout(session) == pytest.approx(45.0)
    session.provider_audio_ms = 0.0
    assert realtime._finish_timeout(session) == pytest.approx(55.0)
    session.record_audio(b"\0" * 32000 * 40)  # 80 s behind: capped
    assert realtime._finish_timeout(session) == pytest.approx(
        15.0 + realtime.MAX_FINISH_BACKLOG_SECONDS
    )
    container = _session(audio_format="ogg", bytes_per_second=None)
    container.record_audio(b"OggS" * 100)
    assert realtime._finish_timeout(container) == pytest.approx(15.0)


@pytest.mark.unit
@pytest.mark.parametrize(
    ("payload", "request_fault"),
    [
        ({"error_code": 400, "error_message": "context too long"}, True),
        ({"error_code": "408", "error_message": "timeout"}, True),
        ({"error_code": 401, "error_message": "bad key"}, False),
        ({"error_code": 429, "error_message": "limit"}, False),
        ({"error_code": 503, "error_message": "down"}, False),
        ({"error_code": "x", "error_message": "?"}, False),
    ],
)
def test_soniox_request_errors_are_not_provider_faults(payload, request_fault) -> None:
    stream = realtime._SonioxStream(_session())
    with pytest.raises(realtime.RealtimeProviderError) as err:
        stream.on_message(payload)
    assert err.value.request_fault is request_fault


@pytest.mark.unit
@pytest.mark.parametrize(
    ("error_type", "request_fault"),
    [
        ("invalid_audio_type", True),
        ("invalid_config", True),
        ("protocol_error", True),
        ("not_authorised", False),
        ("quota_exceeded", False),
        ("job_error", False),
    ],
)
def test_speechmatics_request_errors_are_not_provider_faults(
    error_type, request_fault
) -> None:
    stream = realtime._SpeechmaticsStream(_session())
    with pytest.raises(realtime.RealtimeProviderError) as err:
        stream.on_message({"message": "Error", "type": error_type, "reason": "r"})
    assert err.value.reason == error_type
    assert err.value.request_fault is request_fault


@pytest.mark.unit
def test_raw_audio_bytes_per_second() -> None:
    assert realtime.raw_audio_bytes_per_second("pcm_s16le", 16000, 1) == 32000
    assert realtime.raw_audio_bytes_per_second("PCM_F32LE", 48000, 2) == 384000
    assert realtime.raw_audio_bytes_per_second("webm", 48000, 1) is None
    assert realtime.raw_audio_bytes_per_second("pcm_s16le", None, 1) is None
    assert realtime.raw_audio_bytes_per_second("pcm_s16le", 16000, 0) is None


def timed_soniox_script() -> Callable[[FakeProviderWs, object], None]:
    """Soniox that answers the end of stream with two timed words."""

    def script(ws: FakeProviderWs, data: object) -> None:
        if data == "":
            ws.reply({
                "tokens": [
                    {"text": " سلام", "is_final": True, "start_ms": 0, "end_ms": 400},
                    {"text": " خوبی", "is_final": True, "start_ms": 500, "end_ms": 900},
                ],
                "final_audio_proc_ms": 1000,
                "total_audio_proc_ms": 1000,
            })
            ws.reply({"finished": True, "final_audio_proc_ms": 1000})

    return script


@pytest.mark.unit
class TestLiveSpeakers:
    @pytest.mark.asyncio
    async def test_a_saved_soniox_session_gets_its_word_times(
        self, bridge, monkeypatch
    ) -> None:
        start = MagicMock()
        monkeypatch.setattr(realtime.live_speakers, "start", start)
        bridge.providers[SONIOX_URL].append(FakeProviderWs(timed_soniox_script()))
        client = FakeClient().config(**PCM_CONFIG).audio(frame(1)).end()

        await run(client)

        start.assert_called_once()
        words = start.call_args.args[1]
        assert [(w.text, w.start_ms, w.end_ms) for w in words] == [
            (" سلام", 0, 400),
            (" خوبی", 500, 900),
        ]

    @pytest.mark.asyncio
    async def test_no_saved_audio_no_speakers(self, bridge, monkeypatch) -> None:
        start = MagicMock()
        monkeypatch.setattr(realtime.live_speakers, "start", start)
        bridge.persist.return_value = (SimpleNamespace(uid="t-3"), None, None)
        bridge.upload.return_value = None
        bridge.providers[SONIOX_URL].append(FakeProviderWs(timed_soniox_script()))
        client = FakeClient().config(**PCM_CONFIG).audio(frame(1)).end()

        await run(client)

        start.assert_not_called()


@pytest.mark.unit
class TestFastFinish:
    """The client gets "finished" before the audio upload and the charge."""

    @pytest.mark.asyncio
    async def test_finished_is_sent_before_upload_and_charge_end(self, bridge) -> None:
        release = asyncio.Event()
        order: list[str] = []

        async def slow_upload(*args, **kwargs):
            await release.wait()
            order.append("upload")
            return "https://media/x.ogg"

        async def slow_meter(**kwargs):
            await release.wait()
            order.append("meter")

        bridge.persist.return_value = (SimpleNamespace(uid="task-1"), None, None)
        bridge.upload.side_effect = slow_upload
        bridge.meter.side_effect = slow_meter
        bridge.providers[SONIOX_URL].append(FakeProviderWs(soniox_script()))
        client = FakeClient().config(**PCM_CONFIG).audio(frame(1)).end()

        await asyncio.wait_for(realtime.handle_realtime_session(client), timeout=5)

        assert client.of_type("finished")[0]["task_uid"] == "task-1"
        assert "file_url" not in client.of_type("finished")[0]
        assert order == []
        release.set()
        await asyncio.wait_for(realtime.drain_after_finish(), timeout=5)
        assert sorted(order) == ["meter", "upload"]
        assert bridge.persist.await_args.kwargs["upload_later"] is True
        assert bridge.upload.await_args.args[0].uid == "task-1"
        assert bridge.meter.await_args.kwargs["task_uid"] == "task-1"

    @pytest.mark.asyncio
    async def test_a_failing_upload_still_charges_and_is_logged(
        self, bridge, caplog
    ) -> None:
        bridge.upload.side_effect = RuntimeError("media down")
        bridge.providers[SONIOX_URL].append(FakeProviderWs(soniox_script()))
        client = FakeClient().config(**PCM_CONFIG).audio(frame(1)).end()

        await run(client)

        assert client.of_type("finished")
        bridge.meter.assert_awaited_once()
        assert any(
            "after-finish step failed" in r.getMessage() for r in errors_logged(caplog)
        )

    @pytest.mark.asyncio
    async def test_charge_runs_when_the_client_left(self, bridge) -> None:
        bridge.providers[SONIOX_URL].append(FakeProviderWs(soniox_script()))
        client = FakeClient().config(**PCM_CONFIG).audio(frame(1)).end().disconnect()

        await run(client)

        bridge.meter.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_a_failed_session_keeps_its_audio_upload_in_line(
        self, bridge
    ) -> None:
        open_soniox(bridge.breaker)
        bridge.providers[SPEECHMATICS_RT_URL].append(
            FakeProviderWs(speechmatics_script(start_error="not_authorised"))
        )
        bridge.providers[SONIOX_URL].append(
            FakeProviderWs(soniox_script(error_on_frame=1))
        )
        client = FakeClient().config(**PCM_CONFIG).audio(frame(1), frame(2)).end()

        await run(client)

        assert client.of_type("error")
        assert not client.of_type("finished")
        assert bridge.persist.await_args.kwargs["upload_later"] is False
        bridge.upload.assert_not_awaited()
        bridge.meter.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_shutdown_waits_for_after_finish_jobs(self, monkeypatch) -> None:
        done = asyncio.Event()

        async def job() -> None:
            await asyncio.sleep(0.05)
            done.set()

        async def shutdown_now(seconds: float) -> bool:
            return True

        monkeypatch.setattr(realtime, "wait_for_shutdown", shutdown_now)
        realtime._spawn_after_finish(job())
        await asyncio.wait_for(realtime.run_after_finish_worker(), timeout=5)
        assert done.is_set()


@pytest.mark.unit
class TestUploadLater:
    @pytest.mark.asyncio
    async def test_the_task_is_made_without_upload_then_gets_its_audio(self) -> None:
        saved = AsyncMock()
        task = SimpleNamespace(
            uid="t-5",
            file_url=realtime.REALTIME_AUDIO_PENDING,
            meta_data={"audio_pending": True, "session_id": "s1"},
            task_status=realtime.TaskStatusEnum.completed,
            save=saved,
        )
        with (
            patch(
                "apps.transcribe.realtime.media.upload_file",
                AsyncMock(return_value="https://media/r.ogg"),
            ) as upload,
            patch(
                "apps.transcribe.realtime.TranscribeTask.create_item",
                AsyncMock(return_value=task),
            ) as create,
        ):
            made, url, err = await realtime.persist_realtime_session(
                user=USER,
                audio=frame(2),
                audio_format="pcm_s16le",
                model="stt-rt-v5",
                transcript="سلام",
                final_audio_proc_ms=200,
                total_audio_proc_ms=200,
                sample_rate=16000,
                upload_later=True,
            )
            upload.assert_not_awaited()
            item = create.await_args.args[0]
            assert item["file_url"] == realtime.REALTIME_AUDIO_PENDING
            assert item["task_status"] == realtime.TaskStatusEnum.completed
            assert item["result"] == "سلام"
            assert (made, url, err) == (task, None, None)

            url = await realtime.upload_realtime_audio(
                task,
                user=USER,
                audio=frame(2),
                audio_format="pcm_s16le",
                sample_rate=16000,
                num_channels=1,
            )

        assert url == "https://media/r.ogg"
        assert task.file_url == "https://media/r.ogg"
        assert task.meta_data["audio_saved"] is True
        assert "audio_pending" not in task.meta_data
        assert task.meta_data["session_id"] == "s1"
        assert task.task_status == realtime.TaskStatusEnum.completed
        saved.assert_awaited_once()

    @pytest.mark.asyncio
    async def test_a_failed_late_upload_marks_the_task_like_before(self) -> None:
        task = SimpleNamespace(
            uid="t-6",
            file_url=realtime.REALTIME_AUDIO_PENDING,
            meta_data={"audio_pending": True},
            task_status=realtime.TaskStatusEnum.completed,
            save=AsyncMock(),
        )
        with patch(
            "apps.transcribe.realtime.media.upload_file",
            AsyncMock(side_effect=OSError("down")),
        ):
            url = await realtime.upload_realtime_audio(
                task,
                user=USER,
                audio=frame(1),
                audio_format="pcm_s16le",
                sample_rate=16000,
                num_channels=1,
            )

        assert url is None
        assert task.file_url == "realtime://missing-audio"
        assert task.task_status == realtime.TaskStatusEnum.error
        assert task.meta_data["audio_upload_failed"] is True
        assert task.meta_data["audio_saved"] is False


@pytest.mark.unit
class TestInterruptedAfterFinish:
    @pytest.mark.asyncio
    async def test_a_job_cut_off_by_shutdown_is_logged(self, bridge, caplog) -> None:
        bridge.persist.return_value = (SimpleNamespace(uid="task-1"), None, None)
        never = asyncio.Event()

        async def stuck_upload(*args, **kwargs):
            await never.wait()

        bridge.upload.side_effect = stuck_upload
        bridge.providers[SONIOX_URL].append(FakeProviderWs(soniox_script()))
        client = FakeClient().config(**PCM_CONFIG).audio(frame(1)).end()
        await asyncio.wait_for(realtime.handle_realtime_session(client), timeout=5)

        jobs = list(realtime._AFTER_FINISH)
        assert jobs
        for _ in range(5):  # let the job reach its upload
            await asyncio.sleep(0)
        for job in jobs:
            job.cancel()
        await asyncio.gather(*jobs, return_exceptions=True)

        cut = [
            r for r in errors_logged(caplog) if "cut off by shutdown" in r.getMessage()
        ]
        assert len(cut) == 1
        assert "task_uid=task-1" in cut[0].getMessage()
        assert "upload_done=False" in cut[0].getMessage()


class TestSessionTimes:
    def test_tokens_after_a_failover_are_timed_from_the_session_start(self) -> None:
        message = {
            "type": "final",
            "text": "salam",
            "tokens": [{"text": "salam", "start_ms": 120, "end_ms": 480}],
        }
        sent = realtime._session_times(message, 2000.0)
        assert sent["tokens"] == [{"text": "salam", "start_ms": 2120, "end_ms": 2480}]
        # The stream's own copy keeps its times (live speakers adds the offset).
        assert message["tokens"][0]["start_ms"] == 120

    def test_first_stream_and_untimed_tokens_are_sent_as_they_are(self) -> None:
        timed = {"type": "final", "tokens": [{"text": "a", "start_ms": 5}]}
        assert realtime._session_times(timed, 0.0) is timed
        untimed = {"type": "partial", "tokens": [{"text": "a"}]}
        assert realtime._session_times(untimed, 900.0)["tokens"] == [{"text": "a"}]
        finished = {"type": "finished"}
        assert realtime._session_times(finished, 900.0) is finished


class TestProgress:
    @pytest.mark.asyncio
    async def test_client_hears_how_much_audio_arrived(
        self, bridge, monkeypatch
    ) -> None:
        monkeypatch.setattr(realtime, "PROGRESS_INTERVAL_S", 0.0)
        bridge.providers[SONIOX_URL].append(FakeProviderWs(soniox_script()))
        client = FakeClient().config(**PCM_CONFIG).audio(frame(1), frame(2)).end()

        await run(client)

        assert [m["received_ms"] for m in client.of_type("progress")] == [100, 200]

    @pytest.mark.asyncio
    async def test_progress_is_sent_at_most_every_half_second(self, bridge) -> None:
        bridge.providers[SONIOX_URL].append(FakeProviderWs(soniox_script()))
        client = (
            FakeClient()
            .config(**PCM_CONFIG)
            .audio(frame(1), frame(2), frame(3), frame(4))
            .end()
        )

        await run(client)

        assert [m["received_ms"] for m in client.of_type("progress")] == [100]

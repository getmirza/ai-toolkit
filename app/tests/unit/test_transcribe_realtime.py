"""Unit tests for realtime Soniox WebSocket proxy."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from usso.exceptions import USSOException

from apps.transcribe import realtime, ws_auth
from apps.transcribe.realtime import (
    AudioBuffer,
    audio_filename_for_format,
    build_soniox_config,
    duration_seconds_from_proc_ms,
    meter_realtime_session,
    normalize_soniox_message,
    persist_realtime_session,
)


@pytest.mark.unit
class TestWsAuth:
    """Tests for WebSocket USSO authentication helpers."""

    def test_query_token_injected_into_headers(self) -> None:
        """Browser query access_token should become Authorization Bearer."""
        websocket = MagicMock()
        websocket.query_params = {"access_token": "tok123"}
        websocket.headers = {"host": "example.com"}
        websocket.cookies = {}

        view = ws_auth.websocket_auth_view(websocket)

        assert view.headers.get("Authorization") == "Bearer tok123"

    def test_query_api_key_injected(self) -> None:
        """Query api_key should become x-api-key when header missing."""
        websocket = MagicMock()
        websocket.query_params = {"api_key": "key-1"}
        websocket.headers = {}
        websocket.cookies = {}

        view = ws_auth.websocket_auth_view(websocket)

        assert view.headers.get("x-api-key") == "key-1"

    def test_no_query_returns_websocket(self) -> None:
        """Without query credentials the raw websocket is used."""
        websocket = MagicMock()
        websocket.query_params = {}

        assert ws_auth.websocket_auth_view(websocket) is websocket

    def test_authenticate_websocket_calls_usso(self) -> None:
        """authenticate_websocket should delegate to jwt_access_security_ws."""
        websocket = MagicMock()
        websocket.query_params = {}
        user = SimpleNamespace(uid="u1", tenant_id="t1", workspace_id=None)
        usso = MagicMock()
        usso.jwt_access_security_ws.return_value = user

        with patch("apps.transcribe.ws_auth.get_usso", return_value=usso):
            result = ws_auth.authenticate_websocket(websocket)

        assert result is user
        usso.jwt_access_security_ws.assert_called_once()

    def test_authenticate_websocket_none_raises(self) -> None:
        """Missing user from USSO should raise unauthorized."""
        websocket = MagicMock()
        websocket.query_params = {}
        usso = MagicMock()
        usso.jwt_access_security_ws.return_value = None

        with (
            patch("apps.transcribe.ws_auth.get_usso", return_value=usso),
            pytest.raises(USSOException),
        ):
            ws_auth.authenticate_websocket(websocket)


@pytest.mark.unit
class TestRealtimeHelpers:
    """Pure helper coverage for realtime bridge."""

    def test_build_soniox_config_injects_api_key_and_strips_client_key(self) -> None:
        """Server api_key must win; client api_key must not pass through."""
        with (
            patch.object(realtime.Settings, "soniox_rt_model", "stt-rt-v5"),
            patch.object(realtime.Settings, "soniox_rt_language_hints", ["fa", "en"]),
        ):
            cfg = build_soniox_config(
                {"api_key": "leaked", "audio_format": "mp3", "model": "stt-rt-v5"},
                api_key="server-key",
                client_reference_id="user-1",
            )

        assert cfg["api_key"] == "server-key"
        assert cfg["client_reference_id"] == "user-1"
        assert cfg["audio_format"] == "mp3"
        assert "leaked" not in cfg.values()

    def test_normalize_partial_and_final(self) -> None:
        """Tokens should split into partial and final client messages."""
        messages = normalize_soniox_message({
            "tokens": [
                {"text": "Hi", "is_final": True},
                {"text": " there", "is_final": False},
            ],
            "final_audio_proc_ms": 100,
            "total_audio_proc_ms": 200,
        })

        assert messages[0] == {
            "type": "final",
            "text": "Hi",
            "tokens": [{"text": "Hi", "is_final": True}],
        }
        assert messages[1]["type"] == "partial"
        assert messages[1]["text"] == " there"

    def test_persian_question_gets_persian_mark(self) -> None:
        """A Persian question ends with ؟, not the Latin ? (card 82)."""
        messages = normalize_soniox_message({
            "tokens": [
                {"text": "خوبی", "is_final": True, "language": "fa"},
                {"text": "?", "is_final": True, "language": "fa"},
                {"text": " چطوری ?", "is_final": False},
            ],
        })
        assert messages[0]["text"] == "خوبی؟"
        assert messages[0]["tokens"][1]["text"] == "؟"
        assert messages[1]["text"] == " چطوری ؟"

    def test_english_question_keeps_latin_mark(self) -> None:
        """An English question keeps ?, even inside a Persian dictation."""
        messages = normalize_soniox_message({
            "tokens": [
                {"text": "گفت how are you", "is_final": True, "language": "en"},
                {"text": "?", "is_final": True, "language": "en"},
            ],
        })
        assert messages[0]["text"] == "گفت how are you?"

    def test_normalize_finished_and_error(self) -> None:
        """Finished and error payloads should map to client types."""
        finished = normalize_soniox_message({
            "finished": True,
            "final_audio_proc_ms": 1500,
            "total_audio_proc_ms": 1600,
        })
        assert finished == [
            {
                "type": "finished",
                "final_audio_proc_ms": 1500,
                "total_audio_proc_ms": 1600,
            },
        ]

        errors = normalize_soniox_message({
            "error_code": 400,
            "error_message": "bad",
        })
        assert errors[0]["type"] == "error"
        assert "400" in errors[0]["detail"]

    def test_audio_filename_and_duration(self) -> None:
        """Filename and metering duration helpers."""
        assert audio_filename_for_format("webm") == "realtime.webm"
        assert audio_filename_for_format("pcm_s16le") == "realtime.pcm"
        assert duration_seconds_from_proc_ms(500, None) == pytest.approx(1.0)
        assert duration_seconds_from_proc_ms(2500, 3000) == pytest.approx(2.5)

    def test_save_audio_flag_parsing(self) -> None:
        """Only an explicit boolean false disables saving; absent or odd values save."""
        assert realtime.parse_save_audio({}) is True
        assert realtime.parse_save_audio({"save_audio": True}) is True
        assert realtime.parse_save_audio({"save_audio": False}) is False
        assert realtime.parse_save_audio({"save_audio": "false"}) is True
        assert realtime.parse_save_audio({"save_audio": None}) is True

    def test_save_audio_never_reaches_upstream_config(self) -> None:
        """save_audio is ours; Soniox must never receive it."""
        cfg = build_soniox_config(
            {"save_audio": False, "model": "stt-rt-v5"},
            api_key="k",
            client_reference_id="u",
        )
        assert "save_audio" not in cfg

    def test_disabled_audio_buffer_keeps_nothing(self) -> None:
        """A disabled buffer ignores frames and never hits the size ceiling."""
        buf = AudioBuffer(4, enabled=False)
        buf.append(b"abcdefgh")
        assert buf.getvalue() == b""

    def test_audio_buffer_limit(self) -> None:
        """Buffer must reject frames that exceed the configured ceiling."""
        buf = AudioBuffer(4)
        buf.append(b"ab")
        with pytest.raises(realtime.AudioBufferError):
            buf.append(b"cdef")
        assert buf.getvalue() == b"ab"


@pytest.mark.unit
class TestPersistAndMeter:
    """Persistence and billing for realtime sessions."""

    @pytest.mark.asyncio
    async def test_persist_uploads_and_creates_task(self) -> None:
        """Successful persist should upload audio and create TranscribeTask."""
        user = SimpleNamespace(uid="u1", tenant_id="t1", workspace_id=None)
        task = SimpleNamespace(uid="task-1")

        with (
            patch(
                "apps.transcribe.realtime.media.upload_file",
                new_callable=AsyncMock,
                return_value="https://media.example/a.webm",
            ) as upload,
            patch(
                "apps.transcribe.realtime.TranscribeTask.create_item",
                new_callable=AsyncMock,
                return_value=task,
            ) as create,
        ):
            result, url, err = await persist_realtime_session(
                user=user,
                audio=b"audio-bytes",
                audio_format="webm",
                model="stt-rt-v5",
                transcript="hello",
                final_audio_proc_ms=2000,
                total_audio_proc_ms=2100,
            )

        assert result is task
        assert url == "https://media.example/a.webm"
        assert err is None
        upload.assert_awaited_once()
        create.assert_awaited_once()
        kwargs = create.await_args.args[0]
        assert kwargs["meta_data"]["realtime"] is True
        assert kwargs["result"] == "hello"
        assert kwargs["file_url"] == url

    @pytest.mark.asyncio
    async def test_persist_without_audio_creates_text_only_task(self) -> None:
        """save_audio=False skips upload and stores a completed text-only task."""
        user = SimpleNamespace(uid="u1", tenant_id="t1", workspace_id=None)
        task = SimpleNamespace(uid="task-2")

        with (
            patch(
                "apps.transcribe.realtime.media.upload_file",
                new_callable=AsyncMock,
            ) as upload,
            patch(
                "apps.transcribe.realtime.TranscribeTask.create_item",
                new_callable=AsyncMock,
                return_value=task,
            ) as create,
        ):
            result, url, err = await persist_realtime_session(
                user=user,
                audio=b"",
                audio_format="pcm_s16le",
                model="stt-rt-v5",
                transcript="salam",
                final_audio_proc_ms=2000,
                total_audio_proc_ms=2100,
                save_audio=False,
            )

        assert result is task
        assert url is None
        assert err is None
        upload.assert_not_awaited()
        data = create.await_args.args[0]
        assert data["file_url"].startswith("realtime://")
        assert data["task_status"] == realtime.TaskStatusEnum.completed
        assert data["result"] == "salam"
        assert data["meta_data"]["realtime"] is True
        assert data["meta_data"]["audio_saved"] is False

    @pytest.mark.asyncio
    async def test_persist_with_audio_marks_audio_saved(self) -> None:
        """Default path records audio_saved true."""
        user = SimpleNamespace(uid="u1", tenant_id="t1", workspace_id=None)
        with (
            patch(
                "apps.transcribe.realtime.media.upload_file",
                new_callable=AsyncMock,
                return_value="https://media.example/a.ogg",
            ),
            patch(
                "apps.transcribe.realtime.TranscribeTask.create_item",
                new_callable=AsyncMock,
                return_value=SimpleNamespace(uid="t"),
            ) as create,
        ):
            await persist_realtime_session(
                user=user,
                audio=b"x",
                audio_format="webm",
                model=None,
                transcript="a",
                final_audio_proc_ms=1,
                total_audio_proc_ms=1,
            )
        assert create.await_args.args[0]["meta_data"]["audio_saved"] is True

    @pytest.mark.asyncio
    async def test_persist_upload_failure_still_saves_the_transcript(self) -> None:
        """
        An upload failure used to return before create_item, so the session
        left no task and its transcript was lost with the recording.
        """
        user = SimpleNamespace(uid="u1", tenant_id="t1", workspace_id=None)
        task = SimpleNamespace(uid="task-3")

        with (
            patch(
                "apps.transcribe.realtime.media.upload_file",
                new_callable=AsyncMock,
                side_effect=RuntimeError("boom"),
            ),
            patch(
                "apps.transcribe.realtime.TranscribeTask.create_item",
                new_callable=AsyncMock,
                return_value=task,
            ) as create,
        ):
            result, url, err = await persist_realtime_session(
                user=user,
                audio=b"x",
                audio_format="auto",
                model=None,
                transcript="salam",
                final_audio_proc_ms=None,
                total_audio_proc_ms=None,
            )

        assert result is task
        assert url is None
        assert err == "Failed to upload recorded audio"
        item = create.await_args.args[0]
        assert item["file_url"] == "realtime://missing-audio"
        assert item["result"] == "salam"
        assert item["task_status"] == realtime.TaskStatusEnum.error
        assert item["meta_data"]["audio_saved"] is False
        assert item["meta_data"]["audio_upload_failed"] is True

    @pytest.mark.asyncio
    async def test_persist_upload_and_create_failure_reports_the_upload(self) -> None:
        user = SimpleNamespace(uid="u1", tenant_id="t1", workspace_id=None)
        with (
            patch(
                "apps.transcribe.realtime.media.upload_file",
                new_callable=AsyncMock,
                side_effect=RuntimeError("boom"),
            ),
            patch(
                "apps.transcribe.realtime.TranscribeTask.create_item",
                new_callable=AsyncMock,
                side_effect=RuntimeError("db"),
            ),
        ):
            result, url, err = await persist_realtime_session(
                user=user,
                audio=b"x",
                audio_format="auto",
                model=None,
                transcript="",
                final_audio_proc_ms=None,
                total_audio_proc_ms=None,
            )

        assert (result, url, err) == (None, None, "Failed to upload recorded audio")

    @pytest.mark.asyncio
    async def test_meter_realtime_session(self) -> None:
        """Metering should estimate cost from processed audio ms."""
        with (
            patch(
                "apps.transcribe.realtime.finance.estimate_transcribe_cost",
                return_value=1.5,
            ) as estimate,
            patch(
                "apps.transcribe.realtime.finance.meter_cost",
                new_callable=AsyncMock,
            ) as meter,
        ):
            await meter_realtime_session(
                user_id="u1",
                model="stt-rt-v5",
                final_audio_proc_ms=60000,
                total_audio_proc_ms=61000,
                task_uid="task-1",
            )

        estimate.assert_called_once()
        meter.assert_awaited_once()
        assert meter.await_args.args[0] == "u1"
        assert meter.await_args.args[1] == pytest.approx(1.5)


class _FakeSonioxWs:
    """Minimal async context manager mimicking Soniox WS."""

    def __init__(self, messages: list[str]) -> None:
        self.sent: list[object] = []
        self._messages = messages

    async def __aenter__(self) -> _FakeSonioxWs:
        return self

    async def __aexit__(self, *args: object) -> None:
        return None

    async def send(self, data: object) -> None:
        self.sent.append(data)

    def __aiter__(self) -> _FakeSonioxWs:
        self._iter = iter(self._messages)
        return self

    async def __anext__(self) -> str:
        try:
            return next(self._iter)
        except StopIteration as exc:
            raise StopAsyncIteration from exc


def _queued_receive(*messages: dict) -> AsyncMock:
    """Return an AsyncMock that yields messages then hangs until cancelled."""
    queue = list(messages)
    hang = asyncio.Event()

    async def _receive() -> dict:
        if queue:
            return queue.pop(0)
        await hang.wait()
        return {"type": "websocket.disconnect", "code": 1000}

    return AsyncMock(side_effect=_receive)


@pytest.mark.unit
class TestHandleRealtimeSession:
    """Orchestration tests for the WebSocket handler."""

    @pytest.mark.asyncio
    async def test_rejects_unauthorized(self) -> None:
        """Auth failure should close with 4401 and never accept."""
        websocket = MagicMock()
        websocket.close = AsyncMock()
        websocket.accept = AsyncMock()

        with patch(
            "apps.transcribe.realtime.authenticate_websocket",
            side_effect=USSOException(401, "unauthorized"),
        ):
            await realtime.handle_realtime_session(websocket)

        websocket.close.assert_awaited_once_with(code=4401)
        websocket.accept.assert_not_awaited()

    @pytest.mark.asyncio
    async def test_rejects_missing_soniox_key(self) -> None:
        """Missing SONIOX_API_KEY should accept then close 4403."""
        websocket = MagicMock()
        websocket.close = AsyncMock()
        websocket.accept = AsyncMock()
        websocket.send_text = AsyncMock()
        user = SimpleNamespace(uid="u1", tenant_id="t1", workspace_id=None)

        with (
            patch(
                "apps.transcribe.realtime.authenticate_websocket",
                return_value=user,
            ),
            patch.object(realtime.Settings, "soniox_api_key", None),
        ):
            await realtime.handle_realtime_session(websocket)

        websocket.accept.assert_awaited_once()
        websocket.close.assert_awaited_once_with(code=4403)
        sent = websocket.send_text.await_args.args[0]
        assert "SONIOX_API_KEY" in sent

    @pytest.mark.asyncio
    async def test_bridge_end_to_end_with_mocks(self) -> None:
        """Config + audio + Soniox finished should persist and meter."""
        websocket = MagicMock()
        websocket.accept = AsyncMock()
        websocket.close = AsyncMock()
        websocket.send_text = AsyncMock()
        websocket.receive = _queued_receive(
            {
                "type": "websocket.receive",
                "text": '{"audio_format":"webm","model":"stt-rt-v5"}',
            },
            {"type": "websocket.receive", "bytes": b"\x01\x02"},
            {"type": "websocket.receive", "text": '{"type":"end"}'},
        )

        fake_soniox = _FakeSonioxWs([
            (
                '{"tokens":[{"text":"hello","is_final":true}],'
                '"final_audio_proc_ms":1000,"total_audio_proc_ms":1100}'
            ),
            '{"finished":true,"final_audio_proc_ms":1200,"total_audio_proc_ms":1300}',
        ])
        user = SimpleNamespace(uid="user-1", tenant_id="tenant-1", workspace_id=None)
        task = SimpleNamespace(
            uid="task-99",
            file_url="realtime://audio-pending",
            meta_data={"audio_pending": True},
            task_status=None,
            save=AsyncMock(),
        )

        with (
            patch(
                "apps.transcribe.realtime.authenticate_websocket",
                return_value=user,
            ),
            patch.object(realtime.Settings, "soniox_api_key", "sk-test"),
            patch.object(realtime.Settings, "soniox_ws_url", "wss://example/ws"),
            patch.object(realtime.Settings, "soniox_rt_model", "stt-rt-v5"),
            patch.object(realtime.Settings, "soniox_rt_language_hints", ["fa", "en"]),
            patch.object(realtime.Settings, "soniox_rt_max_buffer_bytes", 1024),
            patch(
                "apps.transcribe.realtime.websockets.connect",
                return_value=fake_soniox,
            ) as mock_ws_connect,
            patch(
                "apps.transcribe.realtime.media.upload_file",
                new_callable=AsyncMock,
                return_value="https://media/x.webm",
            ),
            patch(
                "apps.transcribe.realtime.TranscribeTask.create_item",
                new_callable=AsyncMock,
                return_value=task,
            ),
            patch(
                "apps.transcribe.realtime.finance.estimate_transcribe_cost",
                return_value=0.1,
            ),
            patch(
                "apps.transcribe.realtime.finance.meter_cost",
                new_callable=AsyncMock,
            ) as meter,
        ):
            await realtime.handle_realtime_session(websocket)
            await realtime.drain_after_finish()

        # The audio reached its task after "finished", and was saved there.
        assert task.file_url == "https://media/x.webm"
        assert task.meta_data["audio_saved"] is True
        task.save.assert_awaited_once()
        mock_ws_connect.assert_called_once()
        assert mock_ws_connect.call_args.kwargs.get("additional_headers") == {
            "Authorization": "Bearer sk-test"
        }

        assert any(
            isinstance(item, str) and "sk-test" in item for item in fake_soniox.sent
        )
        assert b"\x01\x02" in fake_soniox.sent
        meter.assert_awaited_once()

        payloads = [call.args[0] for call in websocket.send_text.await_args_list]
        assert any('"type": "final"' in p or '"type":"final"' in p for p in payloads)
        assert any("task-99" in p for p in payloads)
        assert any("finished" in p for p in payloads)


@pytest.mark.unit
class TestSaveAudioFlagEndToEnd:
    """The first-message save_audio flag controls persistence, not upstream."""

    @staticmethod
    async def _run(first_message: str) -> tuple[AsyncMock, _FakeSonioxWs]:
        websocket = MagicMock()
        websocket.accept = AsyncMock()
        websocket.close = AsyncMock()
        websocket.send_text = AsyncMock()
        websocket.receive = _queued_receive(
            {"type": "websocket.receive", "text": first_message},
            {"type": "websocket.receive", "bytes": b"\x01\x02"},
            {"type": "websocket.receive", "text": '{"type":"end"}'},
        )
        fake = _FakeSonioxWs([
            '{"tokens":[{"text":"hi","is_final":true}]}',
            '{"finished":true,"final_audio_proc_ms":1,"total_audio_proc_ms":1}',
        ])
        user = SimpleNamespace(uid="u", tenant_id="t", workspace_id=None)
        persist = AsyncMock(return_value=(SimpleNamespace(uid="task-1"), None, None))
        meter = AsyncMock()
        with (
            patch("apps.transcribe.realtime.authenticate_websocket", return_value=user),
            patch.object(realtime.Settings, "soniox_api_key", "sk-test"),
            patch.object(realtime.Settings, "soniox_ws_url", "wss://example/ws"),
            patch.object(realtime.Settings, "soniox_rt_max_buffer_bytes", 1024),
            patch("apps.transcribe.realtime.websockets.connect", return_value=fake),
            patch("apps.transcribe.realtime.persist_realtime_session", persist),
            patch("apps.transcribe.realtime.meter_realtime_session", meter),
            patch(
                "apps.transcribe.realtime.upload_realtime_audio",
                AsyncMock(return_value=None),
            ),
        ):
            await realtime.handle_realtime_session(websocket)
            await realtime.drain_after_finish()
        meter.assert_awaited_once()
        return persist, fake

    @pytest.mark.asyncio
    async def test_absent_flag_saves_audio(self) -> None:
        persist, _ = await self._run('{"audio_format":"pcm_s16le"}')
        assert persist.await_args.kwargs["save_audio"] is True
        assert persist.await_args.kwargs["audio"] == b"\x01\x02"

    @pytest.mark.asyncio
    async def test_true_flag_saves_audio(self) -> None:
        persist, _ = await self._run('{"audio_format":"pcm_s16le","save_audio":true}')
        assert persist.await_args.kwargs["save_audio"] is True
        assert persist.await_args.kwargs["audio"] == b"\x01\x02"

    @pytest.mark.asyncio
    async def test_false_flag_skips_audio_and_hides_key_upstream(self) -> None:
        persist, fake = await self._run(
            '{"audio_format":"pcm_s16le","save_audio":false}'
        )
        assert persist.await_args.kwargs["save_audio"] is False
        assert persist.await_args.kwargs["audio"] == b""
        sent_text = [m for m in fake.sent if isinstance(m, str)]
        assert sent_text
        assert not any("save_audio" in m for m in sent_text)
        assert b"\x01\x02" in fake.sent  # transcription still gets the audio


@pytest.mark.unit
class TestSpeechmaticsFallback:
    """The Speechmatics branch runs when the circuit breaker trips Soniox."""

    def test_fallback_start_config_declares_recorded_file_audio(self) -> None:
        from apps.transcribe.speechmatics_rt import (
            UnsupportedSpeechmaticsAudioFormatError,
            build_speechmatics_start_config,
        )

        config = build_speechmatics_start_config(language="fa", audio_format="ogg")

        assert config["audio_format"] == {"type": "file"}
        # Browsers send "auto" for MediaRecorder WebM, which Speechmatics RT
        # does not list as a file format: never route it there.
        with pytest.raises(UnsupportedSpeechmaticsAudioFormatError):
            build_speechmatics_start_config(language="fa")

    @pytest.mark.asyncio
    async def test_fallback_buffers_audio_and_finishes(self) -> None:
        """Audio must reach Speechmatics and the buffer; the session must finish."""
        websocket = MagicMock()
        websocket.accept = AsyncMock()
        websocket.close = AsyncMock()
        websocket.send_text = AsyncMock()
        websocket.receive = _queued_receive(
            {
                "type": "websocket.receive",
                "text": '{"audio_format":"pcm_s16le","sample_rate":16000}',
            },
            {"type": "websocket.receive", "bytes": b"\x01\x02"},
            {"type": "websocket.receive", "bytes": b"\x03\x04"},
            {"type": "websocket.receive", "text": '{"type":"end"}'},
        )
        fake_sm = _FakeSonioxWs([
            '{"message":"RecognitionStarted"}',
            '{"message":"AddTranscript","metadata":{"transcript":"salam"}}',
            '{"message":"EndOfTranscript"}',
        ])
        user = SimpleNamespace(uid="user-1", tenant_id="tenant-1", workspace_id=None)
        persist = AsyncMock(return_value=(SimpleNamespace(uid="task-7"), None, None))

        with (
            patch("apps.transcribe.realtime.authenticate_websocket", return_value=user),
            patch.object(realtime.Settings, "soniox_api_key", "sk-test"),
            patch.object(realtime.Settings, "speechmatics_api_key", "sm-test"),
            patch.object(realtime.Settings, "soniox_rt_max_buffer_bytes", 1024),
            patch(
                "apps.transcribe.circuit_breaker.stt_circuit_breaker.get_active_provider",
                return_value="speechmatics",
            ),
            patch("apps.transcribe.realtime.websockets.connect", return_value=fake_sm),
            patch("apps.transcribe.realtime.persist_realtime_session", persist),
            patch(
                "apps.transcribe.realtime.meter_realtime_session",
                new_callable=AsyncMock,
            ),
        ):
            await realtime.handle_realtime_session(websocket)

        assert b"\x01\x02" in fake_sm.sent
        assert b"\x03\x04" in fake_sm.sent
        eos = next(
            json.loads(message)
            for message in fake_sm.sent
            if isinstance(message, str) and '"EndOfStream"' in message
        )
        assert eos["last_seq_no"] == 2
        assert persist.await_args.kwargs["audio"] == b"\x01\x02\x03\x04"
        payloads = [call.args[0] for call in websocket.send_text.await_args_list]
        assert not any("Realtime session failed" in p for p in payloads)
        assert any("task-7" in p for p in payloads)

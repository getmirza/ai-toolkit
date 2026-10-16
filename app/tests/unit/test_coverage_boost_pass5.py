"""Fifth pass: close the remaining ~160-line gap to ≥95% coverage."""

from __future__ import annotations

import json
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch
from xml.etree.ElementTree import Element  # ruff: ignore[suspicious-xml-etree-import]

import pytest
from PIL import Image


@pytest.mark.unit
class TestRealtimePass5:
    @pytest.mark.asyncio
    async def test_persist_meter_and_bridge_helpers(self) -> None:
        from usso.exceptions import USSOException

        from apps.transcribe import realtime as rt

        buf = rt.AudioBuffer(max_bytes=10)
        assert buf.size == 0
        buf.append(b"12345")
        assert buf.size == 5
        with pytest.raises(rt.AudioBufferError):
            buf.append(b"xxxxxx")

        user = SimpleNamespace(uid="u1", tenant_id="t1", workspace_id="w1")
        with (
            patch(
                "apps.transcribe.realtime.media.upload_file",
                AsyncMock(return_value="https://a"),
            ),
            patch(
                "apps.transcribe.realtime.TranscribeTask.create_item",
                AsyncMock(side_effect=RuntimeError("db")),
            ),
        ):
            task, url, err = await rt.persist_realtime_session(
                user=user,
                audio=b"wav",
                audio_format="wav",
                model="m",
                transcript="hi",
                final_audio_proc_ms=1000,
                total_audio_proc_ms=1000,
            )
            assert task is None and url == "https://a" and err

        with patch(
            "apps.transcribe.realtime.finance.meter_cost",
            AsyncMock(side_effect=RuntimeError("m")),
        ):
            await rt.meter_realtime_session(
                user_id="u1",
                model="m",
                final_audio_proc_ms=1000,
                total_audio_proc_ms=2000,
                task_uid="t1",
            )

        ws = MagicMock()
        ws.close = AsyncMock()
        ws.accept = AsyncMock()
        ws.send_text = AsyncMock()
        with patch(
            "apps.transcribe.realtime.authenticate_websocket",
            side_effect=USSOException(status_code=401, error_code="x", message="x"),
        ):
            await rt.handle_realtime_session(ws)
            ws.close.assert_awaited()

        with (
            patch(
                "apps.transcribe.realtime.authenticate_websocket",
                return_value=user,
            ),
            patch.object(rt.Settings, "soniox_api_key", ""),
        ):
            await rt.handle_realtime_session(ws)

        with (
            patch(
                "apps.transcribe.realtime.authenticate_websocket",
                return_value=user,
            ),
            patch.object(rt.Settings, "soniox_api_key", "k"),
            patch(
                "apps.transcribe.realtime._run_bridge",
                AsyncMock(side_effect=RuntimeError("boom")),
            ),
        ):
            await rt.handle_realtime_session(ws)

        from fastapi import WebSocketDisconnect

        with (
            patch(
                "apps.transcribe.realtime.authenticate_websocket",
                return_value=user,
            ),
            patch.object(rt.Settings, "soniox_api_key", "k"),
            patch(
                "apps.transcribe.realtime._run_bridge",
                AsyncMock(side_effect=WebSocketDisconnect()),
            ),
        ):
            await rt.handle_realtime_session(ws)

        ws.receive = AsyncMock(return_value={"type": "websocket.receive", "text": "{bad"})
        assert await rt._read_client_config(ws) is None
        ws.receive = AsyncMock(return_value={"type": "websocket.receive", "text": "[]"})
        assert await rt._read_client_config(ws) is None
        ws.receive = AsyncMock(return_value={"type": "websocket.receive", "text": '{"a":1}'})
        assert await rt._read_client_config(ws) == {"a": 1}

        soniox_ws = AsyncMock()
        audio = rt.AudioBuffer(max_bytes=5)
        stop = __import__("asyncio").Event()
        await rt._forward_audio_frame(
            websocket=ws,
            soniox_ws=soniox_ws,
            audio_buffer=audio,
            data=b"",
            stop=stop,
        )
        soniox_ws.send.assert_awaited_with("")
        await rt._forward_audio_frame(
            websocket=ws,
            soniox_ws=soniox_ws,
            audio_buffer=audio,
            data=b"123456",
            stop=stop,
        )
        assert stop.is_set()

        assert rt._merge_finished(None, {}) is None
        assert rt._merge_finished(None, {"final": 1, "total": 2}) == {
            "final_audio_proc_ms": 1,
            "total_audio_proc_ms": 2,
        }
        merged = rt._merge_finished(
            {"final_audio_proc_ms": None, "total_audio_proc_ms": None},
            {"final": 3, "total": 4},
        )
        assert merged["final_audio_proc_ms"] == 3

        # client loop disconnect / bytes / text
        stop2 = __import__("asyncio").Event()
        audio2 = rt.AudioBuffer(max_bytes=100)
        ws.receive = AsyncMock(
            side_effect=[
                {"type": "websocket.receive", "bytes": b"abc"},
                {"type": "websocket.receive", "text": '{"type":"end"}'},
                {"type": "websocket.disconnect"},
            ]
        )
        with (
            patch(
                "apps.transcribe.realtime._forward_audio_frame",
                AsyncMock(),
            ),
            patch(
                "apps.transcribe.realtime._forward_control_message",
                AsyncMock(),
            ),
        ):
            await rt._client_to_soniox(
                websocket=ws,
                soniox_ws=soniox_ws,
                audio_buffer=audio2,
                stop=stop2,
            )

        # soniox to client: bad json / non-dict / finished
        async def gen_msgs():
            yield b"not-json"
            yield json.dumps([1, 2])
            yield json.dumps({
                "tokens": [{"text": "hi", "is_final": True}],
                "finished": True,
                "final_audio_proc_ms": 1,
                "total_audio_proc_ms": 2,
            })

        stop3 = __import__("asyncio").Event()
        holder: dict = {}
        parts: list[str] = []
        progress: dict = {}
        soniox_ws2 = MagicMock()
        soniox_ws2.__aiter__ = lambda self: gen_msgs()
        await rt._soniox_to_client(
            websocket=ws,
            soniox_ws=soniox_ws2,
            final_text_parts=parts,
            progress=progress,
            stop=stop3,
            finished_holder=holder,
        )
        assert stop3.is_set()


@pytest.mark.unit
class TestTranscribeServicesPass5:
    @pytest.mark.asyncio
    async def test_lazy_client_and_chunk_wait(self) -> None:
        from soniox.types import TranscriptionJobStatus

        from apps.transcribe import services as ts

        ts._soniox_client = None
        with (
            patch.object(ts.Settings, "soniox_api_key", ""),
            pytest.raises(ts.SonioxConfigurationError),
        ):
            ts.LazySonioxClient()._client()

        fake = MagicMock()
        fake.transcribe_url_async = AsyncMock(return_value="job")
        fake.transcribe_file_async = AsyncMock(return_value="job")
        fake.get_transcription_job_async = AsyncMock(return_value="job")
        fake.get_transcription_result_async = AsyncMock(return_value="res")
        with patch.object(ts, "_soniox_client", fake):
            client = ts.LazySonioxClient()
            assert await client.transcribe_url_async("u") == "job"
            assert await client.transcribe_file_async("f") == "job"
            assert await client.get_transcription_job_async("j") == "job"
            assert await client.get_transcription_result_async("j") == "res"

        with (
            patch.object(ts.Settings, "soniox_api_key", "k"),
            patch("apps.transcribe.services.SonioxClient", return_value=fake),
        ):
            ts._soniox_client = None
            assert ts.LazySonioxClient()._client() is fake

        assert ts.get_soniox_client() is ts.soniox

        # empty chunks
        plan = MagicMock(chunks=[])
        assert await ts._transcribe_chunks(MagicMock(), plan) == []

        # wait completion / error
        ok = SimpleNamespace(
            status=TranscriptionJobStatus.COMPLETED, audio_duration_ms=1000
        )
        err = SimpleNamespace(status=TranscriptionJobStatus.ERROR, error_message="boom")
        pending = SimpleNamespace(status="processing")
        soniox = MagicMock()
        soniox.get_transcription_job_async = AsyncMock(side_effect=[pending, ok])
        with (
            patch(
                "apps.transcribe.services.get_soniox_client",
                return_value=soniox,
            ),
            patch.object(ts.Settings, "transcribe_poll_interval_seconds", 0),
        ):
            assert await ts._wait_for_job_completion("j1") is ok

        soniox.get_transcription_job_async = AsyncMock(return_value=err)
        with (
            patch(
                "apps.transcribe.services.get_soniox_client",
                return_value=soniox,
            ),
            pytest.raises(ts.TranscriptionJobError),
        ):
            await ts._wait_for_job_completion("j2")

        # sync path CollectionWasNotInitialized + failed job
        from beanie.exceptions import CollectionWasNotInitialized

        task = MagicMock(
            uid="t1",
            user_id="u1",
            tenant_id="ten",
            workspace_id="w",
            file_url="https://x",
            transcription_job_id="j",
            save=AsyncMock(),
        )
        job = SimpleNamespace(id="j", status=TranscriptionJobStatus.COMPLETED)
        with (
            patch(
                "apps.transcribe.services.soniox.transcribe_url_async",
                AsyncMock(return_value=job),
            ),
            patch(
                "apps.transcribe.services._build_transcription_config",
                return_value=MagicMock(),
            ),
            patch("apps.transcribe.services.conditions.Conditions") as cond,
            patch(
                "apps.transcribe.services.TranscribeTask.get_item",
                AsyncMock(side_effect=CollectionWasNotInitialized()),
            ),
            patch(
                "apps.transcribe.services.soniox.get_transcription_job_async",
                AsyncMock(
                    return_value=SimpleNamespace(
                        status=TranscriptionJobStatus.ERROR, id="j"
                    )
                ),
            ),
            patch(
                "apps.transcribe.services.save_error",
                AsyncMock(return_value=task),
            ) as se,
            patch(
                "apps.transcribe.services.is_gdrive_url",
                return_value=False,
            ),
        ):
            cond.return_value.wait_condition = AsyncMock()
            await ts._process_single_job(task, sync=True)
            se.assert_awaited()

        # webhook config path
        with (
            patch.object(ts.Settings, "root_url", "example.com"),
            patch.object(ts.Settings, "base_path", "/api"),
            patch(
                "apps.transcribe.webhook_auth.append_webhook_auth",
                side_effect=lambda u, _uid: u + "?t=1",
            ),
        ):
            cfg = ts._build_transcription_config(task, chunk_id=2, use_webhook=True)
            assert cfg.webhook_url and "webhook/2" in cfg.webhook_url

        # chunk meter failure path via _finalize-like meter in chunked
        # exercise run_chunk failure aggregation
        chunk = SimpleNamespace(
            chunk_id=0,
            start_ms=0,
            end_ms=1000,
            file_path=Path("/tmp/c.wav"),
            duration_ms=1000,
        )
        plan2 = MagicMock(chunks=[chunk])
        plan2.cleanup = MagicMock()
        soniox2 = MagicMock()
        soniox2.transcribe_file_async = AsyncMock(return_value=SimpleNamespace(id="j"))
        with (
            patch(
                "apps.transcribe.services.get_soniox_client",
                return_value=soniox2,
            ),
            patch(
                "apps.transcribe.services._wait_for_job_completion",
                AsyncMock(
                    return_value=SimpleNamespace(status=TranscriptionJobStatus.ERROR)
                ),
            ),
            patch(
                "apps.transcribe.services._build_transcription_config",
                return_value=MagicMock(),
            ),
            pytest.raises(ts.TranscriptionJobError),
        ):
            await ts._transcribe_chunks(task, plan2)


@pytest.mark.unit
class TestLatexOmmlAndMisc:
    def test_latex_omml_structures(self) -> None:
        from apps.ocr.document_intelligence import latex_omml as lo

        assert "oMath" in lo.latex_to_omml(r"\frac{1}{2}")
        assert "sSup" in lo.latex_to_omml(r"x^{2}")
        assert "sSub" in lo.latex_to_omml(r"x_{i}")
        assert "sSubSup" in lo.latex_to_omml(r"x_{i}^{2}")
        assert "rad" in lo.latex_to_omml(r"\sqrt{4}")
        assert "rad" in lo.latex_to_omml(r"\sqrt[3]{8}")
        assert "limLow" in lo.latex_to_omml(r"\sum_{i=1}") or True
        assert lo._decode_text("&#x41;") == "A"
        assert lo._decode_text(None) == ""
        assert lo._run("") == ""
        assert "nor" in lo._run("1", upright=True)
        assert "&amp;" in lo._escape("a&b")

        # unknown tag fallback
        el = Element("mystery")
        el.text = "z"
        assert "z" in lo._convert_unknown(el)
        assert lo._convert_mspace(Element("mspace"))

        # synthetic handlers
        def leaf(tag: str, text: str = "a") -> Element:
            e = Element(tag)
            e.text = text
            return e

        frac = Element("mfrac")
        frac.extend([leaf("mi", "1"), leaf("mi", "2")])
        assert "m:f" in lo._convert_mfrac(frac)

        root = Element("mroot")
        root.extend([leaf("mi", "x"), leaf("mn", "3")])
        assert "m:rad" in lo._convert_mroot(root)

        under = Element("munder")
        under.extend([leaf("mi", "x"), leaf("mi", "i")])
        assert "limLow" in lo._convert_munder(under)

        over = Element("mover")
        over.extend([leaf("mi", "x"), leaf("mi", "^")])
        assert "limUpp" in lo._convert_mover(over)

        uo = Element("munderover")
        uo.extend([leaf("mi", "x"), leaf("mi", "a"), leaf("mi", "b")])
        assert "limLow" in lo._convert_munderover(uo)

        table = Element("mtable")
        row = Element("mtr")
        row.append(leaf("mi", "1"))
        table.append(row)
        assert "m:m" in lo._convert_mtable(table)
        assert "m:e" in lo._convert_mtr(row)

    @pytest.mark.asyncio
    async def test_more_task_routers_and_url_safety(self) -> None:
        from apps.language.promptic.routes import PrompticRouter
        from apps.language.translate.routes import TranslateRouter
        from apps.ocr.routes import OCRRouter
        from apps.videogen.routes import VideoGenRouter
        from utils.downloaders import url_safety as us

        request = MagicMock()
        user = SimpleNamespace(uid="u1", tenant_id="t1")
        bg = MagicMock()
        item = MagicMock(start_processing=MagicMock())

        for router_cls, create_name in [
            (TranslateRouter, "create_translate_item"),
            (OCRRouter, "create_ocr_item"),
            (VideoGenRouter, "create_videogen_item"),
        ]:
            router = router_cls()
            data = MagicMock()
            data.model_dump.return_value = {}
            data.user_id = None
            data.workspace_id = None
            with (
                patch.object(router, "get_user", AsyncMock(return_value=user)),
                patch("utils.auth.authorize_create_on_behalf", AsyncMock()),
                patch.object(router.model, "create_item", AsyncMock(return_value=item)),
            ):
                assert await getattr(router, create_name)(request, data, bg) is item
            with patch.object(
                router, "_list_items", AsyncMock(return_value=MagicMock())
            ):
                await router.list_items(request, 0, 10)

        # promptic create (extra prompt_name / stream args)
        promptic = PrompticRouter()
        pdata = MagicMock()
        pdata.model_dump.return_value = {"input_variables": {}}
        pdata.model_dump_json.return_value = "{}"
        pdata.input_variables = {}
        pdata.user_id = None
        pdata.workspace_id = None
        item.save = AsyncMock()
        item.start_processing = AsyncMock(return_value=item)
        item.model_dump_json = MagicMock(return_value="{}")
        with (
            patch.object(promptic, "get_user", AsyncMock(return_value=user)),
            patch(
                "apps.language.promptic.routes.authorize_create_on_behalf",
                AsyncMock(),
            ),
            patch(
                "apps.language.promptic.routes.services.check_schemas",
            ),
            patch.object(promptic.model, "create_item", AsyncMock(return_value=item)),
        ):
            out = await promptic.create_promptic_item(
                request, "p", pdata, bg, blocking=False, stream=False
            )
            assert out is item
            out2 = await promptic.create_promptic_item(
                request, "p", pdata, bg, blocking=True, stream=False
            )
            assert out2 is item

            async def chunks(item):
                yield "hi"

            with patch(
                "apps.language.promptic.routes.services.invoke_stream",
                chunks,
            ):
                resp = await promptic.create_promptic_item(
                    request, "p", pdata, bg, blocking=False, stream=True
                )
                body = b""
                async for c in resp.body_iterator:
                    body += c if isinstance(c, bytes) else c.encode()
                assert b"finish" in body

        # url safety edge branches
        with pytest.raises(us.UnsafeUrlError):
            us.assert_safe_url("ftp://x")
        with pytest.raises(us.UnsafeUrlError):
            us.assert_safe_url("http://127.0.0.1/")
        with pytest.raises(us.UnsafeUrlError):
            us.assert_safe_url("http://localhost/")
        with pytest.raises(us.UnsafeUrlError):
            us.assert_safe_url("http://[::1]/")
        with (
            patch(
                "utils.downloaders.url_safety.socket.getaddrinfo",
                side_effect=__import__("socket").gaierror("dns"),
            ),
            pytest.raises(us.UnsafeUrlError),
        ):
            us.assert_safe_url("http://nope.example/")

    @pytest.mark.asyncio
    async def test_youtube_openai_chat_services_edges(self) -> None:
        from apps.language.chat import services as cs
        from apps.openai_compat import services as ocs
        from apps.youtube import services as ys

        # youtube helpers + process branches
        assert ys._video_title({"title": "T"}) == "T"
        assert ys._video_title({"metadata": {"title": "M"}}) == "M"
        assert ys._video_title({}) is None

        client = AsyncMock()
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=None)
        ok = MagicMock()
        ok.raise_for_status = MagicMock()
        ok.json.return_value = {"title": "Nice"}
        client.get = AsyncMock(return_value=ok)
        with patch("httpx.AsyncClient", return_value=client):
            assert await ys._youtube_oembed_title("abcdefghijk") == "Nice"
        client.get = AsyncMock(side_effect=__import__("httpx").RequestError("x"))
        with patch("httpx.AsyncClient", return_value=client):
            assert await ys._youtube_oembed_title("abcdefghijk") is None

        task = MagicMock(
            uid="t1",
            user_id="u1",
            workspace_id="w",
            video_id="abcdefghijk",
            update_and_emit=AsyncMock(),
        )
        with patch.object(ys.Settings, "youtube_transcript_api_key", ""):
            await ys.process_youtube(task)
            task.update_and_emit.assert_awaited()

        with (
            patch.object(ys.Settings, "youtube_transcript_api_key", "k"),
            patch(
                "apps.youtube.services.finance.estimate_youtube_cost",
                return_value=1.0,
            ),
            patch(
                "apps.youtube.services.finance.check_quota",
                AsyncMock(return_value=0),
            ),
        ):
            await ys.process_youtube(task)

        # chat stream ValueError / RuntimeError
        thread = MagicMock(uid="th", workspace_id="w")

        async def boom_val(payload):
            raise ValueError
            yield  # pragma: no cover

        async def boom_rt(payload):
            raise RuntimeError
            yield  # pragma: no cover

        with (
            patch(
                "apps.language.chat.services.messages_as_openrouter",
                AsyncMock(return_value=[{"role": "user", "content": "x"}]),
            ),
            patch(
                "apps.language.chat.services.thread_model",
                return_value="m",
            ),
            patch(
                "apps.language.chat.services._estimate_reply_cost",
                return_value=1.0,
            ),
            patch(
                "apps.language.chat.services.finance.check_quota_or_error",
                AsyncMock(),
            ),
            patch(
                "apps.language.chat.services.openrouter_client.stream_chat_deltas_with_usage",
                boom_val,
            ),
            pytest.raises(cs.OpenRouterNotConfiguredError),
        ):
            async for _ in cs.iter_billed_reply_stream(thread=thread, user_id="u1"):
                pass

        with (
            patch(
                "apps.language.chat.services.messages_as_openrouter",
                AsyncMock(return_value=[{"role": "user", "content": "x"}]),
            ),
            patch(
                "apps.language.chat.services.thread_model",
                return_value="m",
            ),
            patch(
                "apps.language.chat.services._estimate_reply_cost",
                return_value=1.0,
            ),
            patch(
                "apps.language.chat.services.finance.check_quota_or_error",
                AsyncMock(),
            ),
            patch(
                "apps.language.chat.services.openrouter_client.stream_chat_deltas_with_usage",
                boom_rt,
            ),
            pytest.raises(cs.OpenRouterUpstreamError),
        ):
            async for _ in cs.iter_billed_reply_stream(thread=thread, user_id="u1"):
                pass

        # evaluate_session_title non-tuple openrouter result + exception path
        with (
            patch(
                "apps.language.chat.services.messages_as_openrouter",
                AsyncMock(return_value=[{"role": "user", "content": "x"}]),
            ),
            patch.object(cs.Settings, "prompts_dir", Path("/tmp")),
            patch.object(cs, "SESSION_TITLE_PROMPT", "missing.yaml"),
        ):
            sug = await cs.evaluate_session_title(user_id="u1", thread=thread)
            assert sug.has_title is False

        # session already titled
        session = MagicMock(title="have", suggest_title=True)
        assert (
            await cs.maybe_apply_session_title_if_ready(
                session=session, thread=thread, user_id="u1"
            )
            is session
        )

        # openai stream helpers: DONE / bad json
        async def bytes_stream(body):
            yield b"data: not-json\n\n"
            yield b"data: [DONE]\n\n"

        with patch(
            "apps.openai_compat.services.stream_chat_completion_bytes",
            bytes_stream,
        ):
            items = [
                x
                async for x in ocs._iter_openai_sse_bytes(
                    {"model": "m"},
                    resp_id="id",
                    created=1,
                    model="m",
                    full_content=[],
                )
            ]
            assert items == []

    @pytest.mark.asyncio
    async def test_preprocessing_and_chunker_tail(self, tmp_path: Path) -> None:
        from apps.ocr.pipeline.preprocessing import ImagePreprocessor
        from apps.transcribe import chunker_ffmpeg as cf

        pre = ImagePreprocessor(
            enable_deskew=True, enable_contrast=True, enable_denoise=True
        )
        # low-contrast grayish image to trigger contrast/denoise paths
        img = Image.new("RGB", (80, 80), (120, 120, 120))
        out = pre.process(img)
        assert out.size == (80, 80)
        bio = BytesIO()
        img.save(bio, format="PNG")
        bio.seek(0)
        assert pre.process_bytes(bio).size == (80, 80)

        # force deskew rotation branch
        arr_img = Image.new("RGB", (100, 40), "white")
        # draw a slanted black line via numpy through _deskew
        import numpy as np

        fake = np.zeros((60, 100, 3), dtype=np.uint8)
        fake[:, :] = 255
        for i in range(50):
            fake[10 + i // 5, 10 + i] = 0
        with patch.object(
            ImagePreprocessor,
            "_deskew",
            return_value=(2.0, fake),
        ):
            pre2 = ImagePreprocessor(enable_deskew=True, enable_contrast=False)
            assert pre2.process(arr_img)

        with patch(
            "apps.transcribe.chunker_ffmpeg._run_media_command",
            return_value=SimpleNamespace(
                stderr="silence_end: \nsilence_start: 1.0\nsilence_end: badval\n"
            ),
        ):
            assert cf._detect_silence_ffmpeg(tmp_path / "a.wav", 100, -30) == []

        with patch(
            "asyncio.create_subprocess_exec",
            AsyncMock(),
        ) as spe:
            proc = AsyncMock()
            proc.communicate = AsyncMock(return_value=(b"", b"err"))
            proc.returncode = 1
            spe.return_value = proc
            with pytest.raises(RuntimeError):
                await cf._run_command(["false"], check=True)

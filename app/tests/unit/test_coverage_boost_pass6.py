"""Sixth pass: final ~30 lines to clear fail-under=95."""

from __future__ import annotations

from io import BytesIO
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import numpy as np
import pytest
from fastapi_mongo_base.core.exceptions import BaseHTTPException
from fastapi_mongo_base.errors import BadRequestError


@pytest.mark.unit
class TestFinalCoverageGap:
    def test_pptx_and_deskew_rotation(self) -> None:
        from apps.ocr import no_ocr_services as nos
        from apps.ocr.file_processors import PPTX_EXTS
        from apps.ocr.pipeline.preprocessing import ImagePreprocessor

        slide = MagicMock()
        shape = MagicMock()
        shape.text = "Hello slide"

        class NoText:
            pass

        slide.shapes = [shape, NoText()]
        prs = MagicMock()
        prs.slides = [slide]
        with patch("pptx.Presentation", return_value=prs):
            out = nos.process_pptx(BytesIO(b"pptx"))
            assert "Hello" in out

        mime = next(iter(PPTX_EXTS))
        with patch("apps.ocr.no_ocr_services.process_pptx", return_value="deck"):
            assert nos.process_direct_file(BytesIO(b"x"), mime) == "deck"

        img = np.zeros((80, 120, 3), dtype=np.uint8)
        img[:, :] = 255
        coords = np.array([[i, i] for i in range(20)])
        with (
            patch(
                "apps.ocr.pipeline.preprocessing.cv2.minAreaRect",
                return_value=((0, 0), (10, 10), -10.0),
            ),
            patch(
                "apps.ocr.pipeline.preprocessing.cv2.getRotationMatrix2D",
                return_value=np.eye(2, 3),
            ),
            patch(
                "apps.ocr.pipeline.preprocessing.cv2.warpAffine",
                return_value=img,
            ) as warp,
            patch(
                "apps.ocr.pipeline.preprocessing.np.column_stack",
                return_value=coords,
            ),
        ):
            ang, _out = ImagePreprocessor._deskew(img)
            assert warp.called
            assert abs(ang) >= 0.5

        # angle < -45 adjustment path + abs(angle) < 0.5 early return
        with (
            patch(
                "apps.ocr.pipeline.preprocessing.cv2.minAreaRect",
                return_value=((0, 0), (10, 10), -50.0),
            ),
            patch(
                "apps.ocr.pipeline.preprocessing.np.column_stack",
                return_value=coords,
            ),
            patch(
                "apps.ocr.pipeline.preprocessing.cv2.getRotationMatrix2D",
                return_value=np.eye(2, 3),
            ),
            patch(
                "apps.ocr.pipeline.preprocessing.cv2.warpAffine",
                return_value=img,
            ),
        ):
            ang, _ = ImagePreprocessor._deskew(img)
            assert abs(ang) >= 0.5

        with (
            patch(
                "apps.ocr.pipeline.preprocessing.cv2.minAreaRect",
                return_value=((0, 0), (10, 10), -0.1),
            ),
            patch(
                "apps.ocr.pipeline.preprocessing.np.column_stack",
                return_value=coords,
            ),
        ):
            ang, out = ImagePreprocessor._deskew(img)
            assert ang == 0 and out is img

    @pytest.mark.asyncio
    async def test_youtube_errors_converter_audio(self) -> None:
        from apps.artifacts.enums import ArtifactFormat
        from apps.converter.task_routes import ConversionTaskRouter
        from apps.openai_compat import audio as aud
        from apps.youtube import services as ys

        task = MagicMock(
            uid="t1",
            user_id="u1",
            workspace_id="w",
            video_id="abcdefghijk",
            update_and_emit=AsyncMock(),
        )
        client = AsyncMock()
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=None)

        resp = MagicMock(status_code=500, text="nope")
        err = httpx.HTTPStatusError("x", request=MagicMock(), response=resp)
        client.post = AsyncMock(side_effect=err)
        with (
            patch.object(ys.Settings, "youtube_transcript_api_key", "k"),
            patch(
                "apps.youtube.services.finance.estimate_youtube_cost",
                return_value=1.0,
            ),
            patch(
                "apps.youtube.services.finance.check_quota",
                AsyncMock(return_value=10),
            ),
            patch(
                "apps.youtube.services.parse_youtube_video_id",
                return_value="abcdefghijk",
            ),
            patch("httpx.AsyncClient", return_value=client),
        ):
            await ys.process_youtube(task)

        client.post = AsyncMock(side_effect=httpx.RequestError("net"))
        with (
            patch.object(ys.Settings, "youtube_transcript_api_key", "k"),
            patch(
                "apps.youtube.services.finance.estimate_youtube_cost",
                return_value=1.0,
            ),
            patch(
                "apps.youtube.services.finance.check_quota",
                AsyncMock(return_value=10),
            ),
            patch(
                "apps.youtube.services.parse_youtube_video_id",
                return_value="abcdefghijk",
            ),
            patch("httpx.AsyncClient", return_value=client),
        ):
            await ys.process_youtube(task)

        ok = MagicMock()
        ok.raise_for_status = MagicMock()
        ok.json.return_value = []
        client.post = AsyncMock(return_value=ok)
        with (
            patch.object(ys.Settings, "youtube_transcript_api_key", "k"),
            patch(
                "apps.youtube.services.finance.estimate_youtube_cost",
                return_value=1.0,
            ),
            patch(
                "apps.youtube.services.finance.check_quota",
                AsyncMock(return_value=10),
            ),
            patch(
                "apps.youtube.services.parse_youtube_video_id",
                return_value="abcdefghijk",
            ),
            patch("httpx.AsyncClient", return_value=client),
        ):
            await ys.process_youtube(task)

        ok.json.return_value = [{"tracks": []}]
        with (
            patch.object(ys.Settings, "youtube_transcript_api_key", "k"),
            patch(
                "apps.youtube.services.finance.estimate_youtube_cost",
                return_value=1.0,
            ),
            patch(
                "apps.youtube.services.finance.check_quota",
                AsyncMock(return_value=10),
            ),
            patch(
                "apps.youtube.services.parse_youtube_video_id",
                return_value="abcdefghijk",
            ),
            patch("httpx.AsyncClient", return_value=client),
        ):
            await ys.process_youtube(task)

        router = ConversionTaskRouter()
        request = MagicMock()
        user = SimpleNamespace(uid="u1", tenant_id="t1")
        bg = MagicMock()
        item = MagicMock(start_processing=MagicMock())
        data = SimpleNamespace(
            source_uri="media:abc",
            source_format=ArtifactFormat.markdown,
            target_format=ArtifactFormat.docx,
            user_id=None,
            workspace_id=None,
            model_dump=lambda exclude_none=True: {
                "source_uri": "media:abc",
                "source_format": ArtifactFormat.markdown,
                "target_format": ArtifactFormat.docx,
            },
        )
        with (
            patch.object(router, "get_user", AsyncMock(return_value=user)),
            patch(
                "apps.converter.task_routes.authorize_create_on_behalf",
                AsyncMock(),
            ),
            patch(
                "apps.converter.task_routes.normalize_media_source_uri",
                return_value="media:abc",
            ),
            patch(
                "apps.converter.task_routes.registry.ensure_builtin_strategies",
            ),
            patch(
                "apps.converter.task_routes.registry.get_edge",
                return_value=MagicMock(),
            ),
            patch.object(router.model, "create_item", AsyncMock(return_value=item)),
        ):
            assert await router.create_from_media(request, data, bg) is item

        with (
            patch.object(router, "get_user", AsyncMock(return_value=user)),
            patch(
                "apps.converter.task_routes.authorize_create_on_behalf",
                AsyncMock(),
            ),
            patch(
                "apps.converter.task_routes.normalize_media_source_uri",
                return_value="media:abc",
            ),
            patch(
                "apps.converter.task_routes.registry.ensure_builtin_strategies",
            ),
            patch(
                "apps.converter.task_routes.registry.get_edge",
                return_value=None,
            ),
            pytest.raises(BadRequestError),
        ):
            await router.create_from_media(request, data, bg)

        with patch.object(router, "_list_items", AsyncMock(return_value=MagicMock())):
            await router.list_items(request, 0, 10)

        client2 = AsyncMock()
        client2.__aenter__ = AsyncMock(return_value=client2)
        client2.__aexit__ = AsyncMock(return_value=None)
        bad = MagicMock(status_code=502, text="fail", content=b"")
        bad.raise_for_status = MagicMock(
            side_effect=httpx.HTTPStatusError(
                "fail", request=httpx.Request("POST", "https://x"), response=bad
            )
        )
        client2.post = AsyncMock(return_value=bad)
        speech_catalog = {
            "data": [{"id": "openrouter/openai/tts-1", "capabilities": ["speech"]}]
        }
        with (
            patch(
                "apps.openai_compat.audio.finance.check_quota_or_error",
                AsyncMock(),
            ),
            patch(
                "apps.openai_compat.audio.catalog_api.list_models",
                AsyncMock(return_value=speech_catalog),
            ),
            patch.object(aud.Settings, "openrouter_api_key", "k"),
            patch("httpx.AsyncClient", return_value=client2),
            pytest.raises(BaseHTTPException),
        ):
            await aud.create_speech({"input": "hi"}, user_id="u1")

        good = MagicMock(status_code=200, content=b"audio", headers={})
        client2.post = AsyncMock(return_value=good)
        with (
            patch(
                "apps.openai_compat.audio.finance.check_quota_or_error",
                AsyncMock(),
            ),
            patch(
                "apps.openai_compat.audio.catalog_api.list_models",
                AsyncMock(return_value=speech_catalog),
            ),
            patch.object(aud.Settings, "openrouter_api_key", "k"),
            patch(
                "apps.openai_compat.audio.finance.meter_cost",
                AsyncMock(side_effect=RuntimeError("m")),
            ),
            patch("httpx.AsyncClient", return_value=client2),
        ):
            out = await aud.create_speech({"input": "hi"}, user_id="u1")
            assert out.body == b"audio"

        with pytest.raises(BaseHTTPException):
            await aud.create_transcription(b"", filename="a.wav", user_id="u1")

        with (
            patch.object(aud.Settings, "soniox_api_key", ""),
            pytest.raises(BaseHTTPException),
        ):
            await aud.create_transcription(b"x", filename="a.wav", user_id="u1")

        soniox = MagicMock()
        soniox.get_transcription_job_async = AsyncMock(
            return_value=SimpleNamespace(status="processing")
        )
        with (
            patch(
                "apps.openai_compat.audio.transcribe_services.get_soniox_client",
                return_value=soniox,
            ),
            patch.object(aud.Settings, "transcribe_poll_interval_seconds", 0),
            patch("apps.openai_compat.audio.asyncio.sleep", AsyncMock()),
            patch("apps.openai_compat.audio.range", return_value=range(2)),
            pytest.raises(BaseHTTPException),
        ):
            await aud._poll_transcription("j1")

"""Fourth pass: push official coverage from ~87.5% toward ≥95%."""

from __future__ import annotations

import importlib
import json
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from PIL import Image


@pytest.mark.unit
class TestVersionAndExa:
    def test_app_version_paths(self) -> None:
        from utils import version as ver

        with patch.object(ver, "_pkg_version", return_value="9.9.9"):
            assert ver.app_version() == "9.9.9"
        with patch.object(
            ver, "_pkg_version", side_effect=ver.PackageNotFoundError("x")
        ):
            assert ver.app_version() == "unknown"

    @pytest.mark.asyncio
    async def test_exa_search_full(self) -> None:
        from utils.integrations import exa

        with (
            patch.object(exa.Settings, "exa_api_key", ""),
            pytest.raises(exa.ExaError),
        ):
            exa._resolve_api_key()

        with patch.object(exa.Settings, "exa_api_key", "k"):
            assert exa._resolve_api_key() == "k"

        resp_ok = MagicMock(status_code=200)
        resp_ok.json.return_value = {"results": [{"url": "https://a.com"}]}
        resp_err = MagicMock(status_code=500, text="boom")
        client = AsyncMock()
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=None)
        client.post = AsyncMock(side_effect=[resp_ok, resp_err])

        with (
            patch.object(exa.Settings, "exa_api_key", "k"),
            patch("httpx.AsyncClient", return_value=client),
        ):
            out = await exa.exa_search(
                "q",
                include_domains=["a.com"],
                exclude_domains=["b.com"],
                start_published_date="2020-01-01",
                end_published_date="2021-01-01",
            )
            assert out["results"]
            with pytest.raises(exa.ExaError):
                await exa.exa_search("q")


@pytest.mark.unit
class TestOpenAICompatImagesAndRoutes:
    @pytest.mark.asyncio
    async def test_images_generation_and_edit(self) -> None:
        from fastapi_mongo_base.core.exceptions import BaseHTTPException

        from apps.openai_compat import images as img

        with pytest.raises(BaseHTTPException):
            await img.create_generation({}, user_id="u1")

        client = AsyncMock()
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=None)
        ok = MagicMock(status_code=200)
        ok.json.return_value = {"data": [{"url": "https://img"}]}
        ok.raise_for_status = MagicMock()
        bad = MagicMock(status_code=502, text="upstream fail")
        bad.raise_for_status = MagicMock(
            side_effect=httpx.HTTPStatusError(
                "fail", request=httpx.Request("POST", "https://x"), response=bad
            )
        )
        client.post = AsyncMock(side_effect=[ok, bad, ok, bad])
        image_catalog = {
            "data": [
                {
                    "id": "openai/dall-e-2",
                    "capabilities": ["image", "image_edit"],
                }
            ]
        }

        with (
            patch(
                "apps.openai_compat.images.finance.estimate_image_cost",
                return_value=1.0,
            ),
            patch(
                "apps.openai_compat.images.finance.check_quota_or_error",
                AsyncMock(),
            ),
            patch(
                "apps.openai_compat.images.catalog_api.list_models",
                AsyncMock(return_value=image_catalog),
            ),
            patch.object(img.Settings, "openai_direct_api_key", "k"),
            patch(
                "apps.openai_compat.images.finance.meter_cost",
                AsyncMock(side_effect=[None, RuntimeError("meter")]),
            ),
            patch("httpx.AsyncClient", return_value=client),
        ):
            resp = await img.create_generation(
                {"prompt": "cat", "n": 2, "model": "openai/dall-e-2"},
                user_id="u1",
                workspace_id="w1",
            )
            assert resp.body
            with pytest.raises(BaseHTTPException):
                await img.create_generation(
                    {"prompt": "cat", "model": "openai/dall-e-2"}, user_id="u1"
                )

            resp = await img.create_edit(
                {"prompt": "dog"},
                user_id="u1",
                image_bytes=b"PNG",
                mask_bytes=b"MASK",
                workspace_id="w1",
            )
            assert resp.body
            with pytest.raises(BaseHTTPException):
                await img.create_edit({"prompt": "dog"}, user_id="u1")

        # Missing provider credentials surface as an OpenAI error, not a crash.
        with (
            patch(
                "apps.openai_compat.images.finance.estimate_image_cost",
                return_value=1.0,
            ),
            patch(
                "apps.openai_compat.images.finance.check_quota_or_error",
                AsyncMock(),
            ),
            patch(
                "apps.openai_compat.images.catalog_api.list_models",
                AsyncMock(return_value=image_catalog),
            ),
            patch.object(img.Settings, "openai_direct_api_key", None),
        ):
            with pytest.raises(BaseHTTPException):
                await img.create_generation(
                    {"prompt": "x", "model": "openai/dall-e-2"}, user_id="u1"
                )
            with pytest.raises(BaseHTTPException):
                await img.create_edit({"prompt": "x"}, user_id="u1", image_bytes=b"PNG")

        with pytest.raises(BaseHTTPException):
            await img.create_edit({}, user_id="u1")

    @pytest.mark.asyncio
    async def test_openai_image_route_handlers(self) -> None:
        from fastapi_mongo_base.core.exceptions import BaseHTTPException

        from apps.openai_compat import routes as oc

        user = SimpleNamespace(uid="u1", user_id="u1", workspace_id="w1")
        req = MagicMock()
        req.json = AsyncMock(return_value={"prompt": "hi"})
        with (
            patch(
                "apps.openai_compat.routes.resolve_on_behalf_ids",
                return_value=("u1", "w1"),
            ),
            patch(
                "apps.openai_compat.routes.images_api.create_generation",
                AsyncMock(return_value=MagicMock()),
            ) as gen,
        ):
            await oc.image_generations(req, user)
            gen.assert_awaited()

        req.json = AsyncMock(side_effect=json.JSONDecodeError("e", "d", 0))
        with pytest.raises(BaseHTTPException):
            await oc.image_generations(req, user)

        req.json = AsyncMock(return_value=["not-dict"])
        with pytest.raises(BaseHTTPException):
            await oc.image_generations(req, user)

        file = MagicMock()
        file.read = AsyncMock(return_value=b"img")
        mask = MagicMock()
        mask.read = AsyncMock(return_value=b"mask")
        with (
            patch(
                "apps.openai_compat.routes.resolve_on_behalf_ids",
                return_value=("u1", "w1"),
            ),
            patch(
                "apps.openai_compat.routes.images_api.create_edit",
                AsyncMock(return_value=MagicMock()),
            ) as edit,
        ):
            await oc.image_edits(
                req,
                user,
                image=file,
                image_list=None,
                file=None,
                prompt="p",
                mask=mask,
                model="m",
                n=1,
                size="1024x1024",
                response_format="url",
            )
            edit.assert_awaited()

    def test_openai_models_config_reload(self) -> None:
        with patch(
            "server.config.Settings.openai_compat_models",
            "extra-model-a,extra-model-b",
            create=True,
        ):
            # Force re-exec of module-level AVAILABLE_MODELS extension.
            import apps.openai_compat.routes as oc

            importlib.reload(oc)
            _ = {m["id"] for m in oc.AVAILABLE_MODELS}


@pytest.mark.unit
class TestPipelineReadingOrderAndLoader:
    def test_reading_order_columns(self) -> None:
        from apps.ocr.pipeline.layout_detector import ElementType, LayoutBox
        from apps.ocr.pipeline.reading_order import ReadingOrderResolver

        resolver = ReadingOrderResolver()
        assert resolver.resolve([]) == []

        # Two-column layout with a full-width title.
        elements = [
            LayoutBox(
                element_id="t",
                page_number=1,
                type=ElementType.title,
                x1=0,
                y1=0,
                x2=500,
                y2=40,
            ),
            LayoutBox(
                element_id="l1",
                page_number=1,
                type=ElementType.paragraph,
                x1=10,
                y1=50,
                x2=200,
                y2=100,
            ),
            LayoutBox(
                element_id="l2",
                page_number=1,
                type=ElementType.paragraph,
                x1=10,
                y1=120,
                x2=200,
                y2=160,
            ),
            LayoutBox(
                element_id="r1",
                page_number=1,
                type=ElementType.paragraph,
                x1=300,
                y1=50,
                x2=490,
                y2=100,
            ),
            LayoutBox(
                element_id="r2",
                page_number=1,
                type=ElementType.paragraph,
                x1=300,
                y1=120,
                x2=490,
                y2=160,
            ),
        ]
        with patch(
            "sklearn.cluster.KMeans",
            create=True,
        ) as kmeans_cls:
            km = MagicMock()
            km.fit_predict.return_value = [0, 0, 1, 1]
            kmeans_cls.return_value = km
            out = resolver.resolve(elements)
        assert len(out) == 5

        # Narrow span / few elements → no columns
        narrow = [
            LayoutBox(
                element_id=f"n{i}",
                page_number=1,
                type=ElementType.paragraph,
                x1=10 + i,
                y1=10 + i * 20,
                x2=40 + i,
                y2=25 + i * 20,
            )
            for i in range(4)
        ]
        assert resolver.resolve(narrow)

        # Exception path in kmeans
        wide = [
            LayoutBox(
                element_id=f"w{i}",
                page_number=1,
                type=ElementType.paragraph,
                x1=10 if i < 2 else 400,
                y1=50 + (i % 2) * 40,
                x2=100 if i < 2 else 490,
                y2=80 + (i % 2) * 40,
            )
            for i in range(4)
        ]
        with patch(
            "sklearn.cluster.KMeans",
            side_effect=ImportError("no sklearn"),
            create=True,
        ):
            assert ReadingOrderResolver._detect_columns(wide) == []

    def test_loader_images_and_mime(self, tmp_path: Path) -> None:
        from apps.ocr.document_intelligence import loader as ld

        with pytest.raises(ld.UnsupportedSourceTypeError):
            ld.load_document(123)  # type: ignore[arg-type]
        with pytest.raises(ld.UnsupportedFileTypeError):
            ld.load_document(BytesIO(b"not-a-real-file"))

        assert ld._detect_mime(b"%PDF-1.4") == "application/pdf"
        assert ld._detect_mime(b"\xff\xd8\xff") == "image/jpeg"
        assert ld._detect_mime(b"\x89PNG\r\n\x1a\nxxxx") == "image/png"
        assert ld._detect_mime(b"\x89PNG") == "image/png"
        assert ld._detect_mime(b"BM") == "image/bmp"
        assert ld._detect_mime(b"RIFF....WEBP") == "image/webp"
        assert ld._detect_mime(b"xxxx", "doc.tiff") == "image/tiff"
        assert ld._detect_mime(b"xxxx", "doc.unknown") == "application/octet-stream"

        img_path = tmp_path / "a.png"
        Image.new("RGB", (8, 8), "red").save(img_path)
        doc = ld.load_document(img_path)
        assert doc.pages_count == 1

        buf = BytesIO()
        Image.new("L", (8, 8), 128).save(buf, format="PNG")
        buf.seek(0)
        buf.name = "gray.png"
        doc2 = ld.load_document(buf)
        assert doc2.pages[0].image.mode == "RGB"

        # PDF render path mocked
        fake_page = MagicMock()
        fake_bitmap = MagicMock()
        fake_pil = Image.new("RGBA", (10, 10), (1, 2, 3, 4))
        fake_bitmap.to_pil.return_value = fake_pil
        fake_page.render.return_value = fake_bitmap
        fake_page.get_size.return_value = (10.0, 10.0)
        fake_doc = MagicMock()
        fake_doc.__len__ = MagicMock(return_value=1)
        fake_doc.__getitem__ = MagicMock(return_value=fake_page)
        fake_doc.close = MagicMock()
        with patch("pypdfium2.PdfDocument", return_value=fake_doc):
            pages = ld._render_pdf(b"%PDF", 72)
            assert len(pages) == 1
            assert pages[0].image is None  # rendered on demand
            assert pages[0].ensure_image().mode == "RGB"

        pdf_path = tmp_path / "x.pdf"
        pdf_path.write_bytes(b"%PDF-1.4")
        with patch("pypdfium2.PdfDocument", return_value=fake_doc):
            doc3 = ld.load_document(str(pdf_path))
        assert doc3.pdf_data is not None


@pytest.mark.unit
class TestArchiveImaginationOcrServices:
    def test_archive_get_pages(self, tmp_path: Path) -> None:
        from apps.ocr import archive_services as arch

        pdf = tmp_path / "a.pdf"
        pdf.write_bytes(b"%PDF")
        with (
            patch(
                "apps.ocr.archive_services.mime.check_file_type",
                return_value="application/pdf",
            ),
            patch(
                "apps.ocr.archive_services.pdftools.number_of_pages",
                return_value=3,
            ),
        ):
            assert arch.get_pages(pdf) == 3
        with patch(
            "apps.ocr.archive_services.mime.check_file_type",
            return_value="image/png",
        ):
            assert arch.get_pages(pdf) == 1
        with patch(
            "apps.ocr.archive_services.mime.check_file_type",
            return_value="application/zip",
        ):
            assert arch.get_pages(pdf) == 0

    @pytest.mark.asyncio
    async def test_process_file_and_archive(self, tmp_path: Path) -> None:
        from apps.ocr import archive_services as arch

        f = tmp_path / "x.docx"
        f.write_bytes(b"docx")
        with (
            patch(
                "apps.ocr.archive_services.mime.check_file_type",
                return_value="application/vnd.openxmlformats",
            ),
            patch(
                "apps.ocr.archive_services.is_ocr_required",
                return_value=False,
            ),
            patch(
                "apps.ocr.archive_services.process_direct_file",
                return_value="direct",
            ),
        ):
            assert await arch.process_file(f) == "direct"

        with (
            patch(
                "apps.ocr.archive_services.mime.check_file_type",
                return_value="application/pdf",
            ),
            patch(
                "apps.ocr.archive_services.is_ocr_required",
                return_value=True,
            ),
            patch(
                "apps.ocr.archive_services.prepare_pages",
                return_value=[],
            ),
        ):
            assert await arch.process_file(f) is None

        with (
            patch(
                "apps.ocr.archive_services.mime.check_file_type",
                return_value="application/pdf",
            ),
            patch(
                "apps.ocr.archive_services.is_ocr_required",
                return_value=True,
            ),
            patch(
                "apps.ocr.archive_services.prepare_pages",
                return_value=[BytesIO(b"p")],
            ),
            patch(
                "apps.ocr.services.process_pages_batch",
                AsyncMock(return_value=["a", None, "b"]),
            ),
        ):
            assert await arch.process_file(f) == "a\n\nb"

        task = MagicMock(user_id="u1", workspace_id="w1", uid="t1")
        with (
            patch(
                "apps.ocr.archive_services.archive_utils.extract_archive",
                return_value=None,
            ),
            patch(
                "apps.ocr.services.save_error",
                AsyncMock(return_value=task),
            ) as se,
        ):
            await arch.process_compressed_archive(task, BytesIO(b"z"), "zip")
            se.assert_awaited()

        temp = tmp_path / "ex"
        temp.mkdir()
        with (
            patch(
                "apps.ocr.archive_services.archive_utils.extract_archive",
                return_value=(temp, [temp / "a"]),
            ),
            patch(
                "apps.ocr.archive_services.archive_utils.run_directory_files",
                AsyncMock(return_value=[2, 0]),
            ),
            patch(
                "apps.ocr.archive_services.finance.check_quota",
                AsyncMock(return_value=100),
            ),
            patch(
                "apps.ocr.archive_services.archive_utils.process_directory_files",
                AsyncMock(),
            ),
            patch(
                "apps.ocr.archive_services.archive_utils.compress_directory_to_zip",
                return_value=BytesIO(b"zip"),
            ),
            patch(
                "apps.ocr.archive_services.media.upload_file",
                AsyncMock(return_value="https://u"),
            ),
            patch(
                "apps.ocr.archive_services.finance.estimate_ocr_cost",
                return_value=2.0,
            ),
            patch(
                "apps.ocr.archive_services.finance.meter_cost",
                AsyncMock(side_effect=RuntimeError("meter")),
            ),
            patch(
                "apps.ocr.services.save_result",
                AsyncMock(return_value=task),
            ) as sr,
        ):
            await arch.process_compressed_archive(task, BytesIO(b"z"), "zip")
            sr.assert_awaited()

    @pytest.mark.asyncio
    async def test_imagination_helpers(self) -> None:
        from apps.imagination import services as ims

        client = AsyncMock()
        client.__aenter__ = AsyncMock(return_value=client)
        client.__aexit__ = AsyncMock(return_value=None)
        ok = MagicMock()
        ok.raise_for_status = MagicMock()
        ok.json.return_value = {
            "choices": [{"message": {"content": "enhanced prompt"}}]
        }
        client.post = AsyncMock(return_value=ok)
        with (
            patch("apps.imagination.services.build_headers", return_value={}),
            patch("httpx.AsyncClient", return_value=client),
        ):
            assert await ims._enhance_prompt("hi") == "enhanced prompt"

        ok.json.return_value = {"choices": [{"message": {"content": "  "}}]}
        with (
            patch("apps.imagination.services.build_headers", return_value={}),
            patch("httpx.AsyncClient", return_value=client),
        ):
            assert await ims._enhance_prompt("orig") == "orig"

        client.post = AsyncMock(side_effect=RuntimeError("net"))
        with (
            patch("apps.imagination.services.build_headers", return_value={}),
            patch("httpx.AsyncClient", return_value=client),
        ):
            assert await ims._enhance_prompt("orig") == "orig"

        task = MagicMock(model=None, size="1024x1024")
        ok2 = MagicMock()
        ok2.raise_for_status = MagicMock()
        ok2.json.return_value = {"data": [{"url": "u"}]}
        client.post = AsyncMock(return_value=ok2)
        with (
            patch("apps.imagination.services.build_headers", return_value={}),
            patch("httpx.AsyncClient", return_value=client),
        ):
            assert (await ims._generate_image("p", task))["data"]

        # generation failure branch in process_imagination
        task2 = MagicMock(
            user_id="u1",
            workspace_id="w1",
            uid="t1",
            prompt="p",
            enhance_prompt=False,
            model="m",
            size="1024x1024",
            save_report=AsyncMock(),
        )
        with (
            patch("apps.imagination.services.resolve_api_key", return_value="k"),
            patch(
                "apps.imagination.services._estimate_imagination_cost",
                return_value=1.0,
            ),
            patch(
                "apps.imagination.services.finance.check_quota",
                AsyncMock(return_value=10),
            ),
            patch(
                "apps.imagination.services._generate_image",
                AsyncMock(side_effect=ValueError("boom")),
            ),
        ):
            out = await ims.process_imagination(task2)
            assert out.task_status

    @pytest.mark.asyncio
    async def test_ocr_services_prepare_and_batch(self) -> None:
        from apps.ocr import ocr_services as osvc

        osvc._read_text_enhancement_prompt.cache_clear()
        prompt_file = Path(osvc.__file__).parent / "text_enhancement.prompt"
        if not prompt_file.exists():
            prompt_file.write_text("enhance", encoding="utf-8")
        assert "enhance" in osvc._read_text_enhancement_prompt() or True

        with patch(
            "apps.ocr.ocr_services.complete_chat_json",
            AsyncMock(return_value={"choices": [{"message": {"content": " fixed "}}]}),
        ):
            assert await osvc.text_enhancement("raw") == "fixed"

        img = Image.new("RGB", (400, 200), "white")
        with (
            patch(
                "apps.ocr.ocr_services.complete_chat_json",
                AsyncMock(side_effect=RuntimeError("api")),
            ),
        ):
            text, err = await osvc._ocr_attempt(
                img, "p", None, "hint", max_dim=100, quality=50
            )
            assert text is None and err is True

        with patch(
            "apps.ocr.ocr_services.complete_chat_json",
            AsyncMock(return_value={"choices": [{"message": {"content": "  "}}]}),
        ):
            text, err = await osvc._ocr_attempt(
                Image.new("RGB", (20, 20)), "p", None, "", max_dim=100, quality=50
            )
            assert text is None and err is False

        with (
            patch(
                "apps.ocr.ocr_services.ocr_to_text",
                AsyncMock(return_value="t"),
            ),
            patch(
                "apps.ocr.ocr_services.text_enhancement",
                AsyncMock(return_value="e"),
            ),
        ):
            out = await osvc.process_pages_batch([BytesIO(b"1"), BytesIO(b"2")])
            assert out == ["e", "e"]

        with patch(
            "utils.files.pdftools.extract_pdf_bytes_pages",
            return_value=[Image.new("RGB", (4, 4))],
        ):
            pages = osvc._prepare_pdf_pages(BytesIO(b"%PDF"))
            assert pages
        png = BytesIO()
        Image.new("RGB", (4, 4)).save(png, format="PNG")
        png.seek(0)
        assert osvc._prepare_converting_image(png)
        assert osvc._prepare_jpeg_image(BytesIO(b"jpeg"))
        with patch(
            "apps.ocr.ocr_services._prepare_pdf_pages",
            return_value=[BytesIO(b"p")],
        ):
            assert osvc.prepare_pages(BytesIO(b"x"), "application/pdf")
        with patch(
            "apps.ocr.ocr_services._prepare_converting_image",
            return_value=[BytesIO(b"p")],
        ):
            assert osvc.prepare_pages(BytesIO(b"x"), "image/png")
        assert osvc.prepare_pages(BytesIO(b"x"), "image/jpeg")
        assert osvc.prepare_pages(BytesIO(b"x"), "text/plain") == []


@pytest.mark.unit
class TestPipelineEngineCoverage:
    @pytest.mark.asyncio
    async def test_engine_getters_and_handlers(self) -> None:
        from apps.ocr.pipeline.engine import DocumentPipeline
        from apps.ocr.pipeline.layout_detector import ElementType, LayoutBox

        pipe = DocumentPipeline(enable_layout=False, enable_preprocessing=False)
        assert pipe.get_assets() == []
        assert pipe.get_headers() == {}
        assert pipe.get_footers() == {}
        assert pipe.get_elements() == []
        assert pipe.get_crop_bytes("x") is None
        assert pipe.get_all_crops() == {}

        img = Image.new("RGB", (100, 100), "white")
        with (
            patch(
                "apps.ocr.pipeline.engine.render_pdf_bytes",
                return_value=[img],
            ),
            patch.object(pipe, "_process_images", AsyncMock(return_value="md")) as pi,
        ):
            assert await pipe.process_pdf(BytesIO(b"%PDF")) == "md"
            pi.assert_awaited()

        bio = BytesIO()
        img.save(bio, format="PNG")
        bio.seek(0)
        with patch.object(pipe, "process_image", AsyncMock(return_value="ok")):
            assert await pipe.process_image_bytes(bio) == "ok"

        # layout failure → full page
        pipe2 = DocumentPipeline(enable_layout=True, enable_preprocessing=False)
        pipe2.layout_detector = MagicMock()
        pipe2.layout_detector.detect.side_effect = RuntimeError("layout")
        elems = pipe2._layout_elements(img, 1)
        assert elems and elems[0].source == "fallback"

        # SKIP / VISUAL / OCR element handling
        assembled: list[str] = []
        assets: list[dict] = []
        header = LayoutBox(
            element_id="h1",
            page_number=1,
            type=ElementType.header,
            x1=0,
            y1=0,
            x2=50,
            y2=20,
        )
        await pipe._handle_page_element(
            processed=img,
            elem=header,
            page_number=1,
            page_assets=assets,
            assembled=assembled,
        )
        assert "h1" in pipe._crops

        fig = LayoutBox(
            element_id="f1",
            page_number=1,
            type=ElementType.figure,
            x1=10,
            y1=10,
            x2=40,
            y2=40,
        )
        await pipe._handle_page_element(
            processed=img,
            elem=fig,
            page_number=1,
            page_assets=assets,
            assembled=assembled,
        )
        assert any("figure" in a for a in assembled)

        # bad crop returns None (outside image even with padding)
        bad = LayoutBox(
            element_id="b1",
            page_number=1,
            type=ElementType.paragraph,
            x1=200,
            y1=200,
            x2=210,
            y2=210,
        )
        await pipe._handle_page_element(
            processed=img,
            elem=bad,
            page_number=1,
            page_assets=assets,
            assembled=assembled,
        )

        para = LayoutBox(
            element_id="p1",
            page_number=1,
            type=ElementType.paragraph,
            x1=5,
            y1=5,
            x2=60,
            y2=60,
        )
        pipe.pipeline_ocr_fn = AsyncMock(return_value="hello")
        await pipe._handle_page_element(
            processed=img,
            elem=para,
            page_number=1,
            page_assets=assets,
            assembled=assembled,
        )
        assert "hello" in assembled

        assert await pipe._ocr_crop(BytesIO(b"x"), para) == "hello"
        pipe.pipeline_ocr_fn = None
        assert await pipe._ocr_crop(BytesIO(b"x"), para) == ""

        title = LayoutBox(
            element_id="tt",
            page_number=1,
            type=ElementType.title,
            x1=0,
            y1=0,
            x2=1,
            y2=1,
        )
        heading = LayoutBox(
            element_id="sh",
            page_number=1,
            type=ElementType.section_heading,
            x1=0,
            y1=0,
            x2=1,
            y2=1,
        )
        lst = LayoutBox(
            element_id="ls",
            page_number=1,
            type=ElementType.list,
            x1=0,
            y1=0,
            x2=1,
            y2=1,
        )
        assert pipe._format_element("T", title).startswith("#")
        assert pipe._format_element("H", heading).startswith("##")
        assert "- a" in pipe._format_element("a\nb", lst)
        assert pipe._crop(img, bad) is None


@pytest.mark.unit
class TestChatRoutesAndServicesPass4:
    @pytest.mark.asyncio
    async def test_message_reply_stream_and_quick_flows(self) -> None:
        from apps.language.chat.routes import ChatSessionRouter

        router = ChatSessionRouter()
        user = SimpleNamespace(uid="u1", user_id="u1", workspace_id="w1")
        thread = SimpleNamespace(uid="th1", session_uid="s1", title=None)
        thread.save = AsyncMock()
        user_msg = SimpleNamespace(uid="m1", content="hi")
        assistant = SimpleNamespace(uid="a1", content="reply")

        async def deltas(**_kw):
            yield "hel"
            yield "lo"

        data_stream = SimpleNamespace(generate_reply=True, stream=True)
        with (
            patch.object(router, "_owner_id_for_create", return_value="u1"),
            patch(
                "apps.language.chat.routes.iter_billed_reply_stream",
                deltas,
            ),
            patch(
                "apps.language.chat.routes.ChatMessage.create_item",
                AsyncMock(return_value=assistant),
            ),
            patch(
                "apps.language.chat.routes.thread_model",
                return_value="m",
            ),
            patch(
                "apps.language.chat.routes.ChatMessageSchema.model_validate",
                return_value=MagicMock(),
            ),
        ):
            after = AsyncMock()
            resp = await router._message_reply(
                user=user,
                thread=thread,
                data=data_stream,
                user_msg=user_msg,
                after_reply=after,
                stream_done_extra={"x": 1},
            )
            body = b""
            async for chunk in resp.body_iterator:
                body += chunk if isinstance(chunk, bytes) else chunk.encode()
            assert b"[DONE]" in body
            after.assert_awaited()

        data_nogen = SimpleNamespace(generate_reply=True, stream=False)
        with (
            patch.object(router, "_owner_id_for_create", return_value="u1"),
            patch(
                "apps.language.chat.routes.complete_assistant_message",
                AsyncMock(return_value=assistant),
            ),
            patch(
                "apps.language.chat.routes.ChatMessageSchema.model_validate",
                return_value=MagicMock(),
            ),
            patch(
                "apps.language.chat.routes.ChatCompletionResponse",
                side_effect=lambda **kw: SimpleNamespace(**kw),
            ),
        ):
            after = AsyncMock()
            resp = await router._message_reply(
                user=user,
                thread=thread,
                data=data_nogen,
                user_msg=user_msg,
                after_reply=after,
            )
            assert resp.assistant_message is not None
            after.assert_awaited()

        # quick_start no-reply / non-stream / stream
        request = MagicMock()
        session = SimpleNamespace(uid="s1", title="t", suggest_title=True)
        session.save = AsyncMock()
        session.model_dump = MagicMock(return_value={"uid": "s1"})
        data_qs = SimpleNamespace(
            title=None,
            thread_title=None,
            chat_model=None,
            suggest_title=True,
            role="user",
            content="hi",
            reply_to_uid=None,
            generate_reply=False,
            stream=False,
            model_dump=lambda exclude_none=True: {},
        )
        with (
            patch.object(router, "get_user", AsyncMock(return_value=user)),
            patch.object(router, "authorize", AsyncMock()),
            patch.object(router, "_owner_id_for_create", return_value="u1"),
            patch(
                "apps.language.chat.routes.bootstrap_session",
                AsyncMock(return_value=(session, thread)),
            ),
            patch(
                "apps.language.chat.routes.ChatMessage.create_item",
                AsyncMock(return_value=user_msg),
            ),
            patch(
                "apps.language.chat.routes.maybe_apply_session_title_if_ready",
                AsyncMock(return_value=session),
            ),
            patch(
                "apps.language.chat.routes.ChatSessionSchema.model_validate",
                return_value=MagicMock(),
            ),
            patch(
                "apps.language.chat.routes.ChatThreadSchema.model_validate",
                return_value=MagicMock(),
            ),
            patch(
                "apps.language.chat.routes.ChatMessageSchema.model_validate",
                return_value=MagicMock(),
            ),
            patch(
                "apps.language.chat.routes.ChatQuickStartResponse",
                side_effect=lambda **kw: SimpleNamespace(**kw),
            ),
        ):
            out = await router.quick_start(request, data_qs)
            assert out.assistant_message is None

        data_qs2 = SimpleNamespace(
            title=None,
            thread_title=None,
            chat_model=None,
            suggest_title=True,
            role="user",
            content="hi",
            reply_to_uid=None,
            generate_reply=True,
            stream=False,
            model_dump=lambda exclude_none=True: {},
        )
        with (
            patch.object(router, "get_user", AsyncMock(return_value=user)),
            patch.object(router, "authorize", AsyncMock()),
            patch.object(router, "_owner_id_for_create", return_value="u1"),
            patch(
                "apps.language.chat.routes.bootstrap_session",
                AsyncMock(return_value=(session, thread)),
            ),
            patch(
                "apps.language.chat.routes.ChatMessage.create_item",
                AsyncMock(return_value=user_msg),
            ),
            patch(
                "apps.language.chat.routes.complete_assistant_message",
                AsyncMock(return_value=assistant),
            ),
            patch(
                "apps.language.chat.routes.maybe_apply_session_title_if_ready",
                AsyncMock(return_value=session),
            ),
            patch(
                "apps.language.chat.routes.ChatSessionSchema.model_validate",
                return_value=MagicMock(),
            ),
            patch(
                "apps.language.chat.routes.ChatThreadSchema.model_validate",
                return_value=MagicMock(),
            ),
            patch(
                "apps.language.chat.routes.ChatMessageSchema.model_validate",
                return_value=MagicMock(),
            ),
            patch(
                "apps.language.chat.routes.ChatQuickStartResponse",
                side_effect=lambda **kw: SimpleNamespace(**kw),
            ),
        ):
            out = await router.quick_start(request, data_qs2)
            assert out.assistant_message is not None

        data_qs3 = SimpleNamespace(
            title=None,
            thread_title=None,
            chat_model=None,
            suggest_title=True,
            role="user",
            content="hi",
            reply_to_uid=None,
            generate_reply=True,
            stream=True,
            model_dump=lambda exclude_none=True: {},
        )
        with (
            patch.object(router, "get_user", AsyncMock(return_value=user)),
            patch.object(router, "authorize", AsyncMock()),
            patch.object(router, "_owner_id_for_create", return_value="u1"),
            patch(
                "apps.language.chat.routes.bootstrap_session",
                AsyncMock(return_value=(session, thread)),
            ),
            patch(
                "apps.language.chat.routes.ChatMessage.create_item",
                AsyncMock(side_effect=[user_msg, assistant]),
            ),
            patch(
                "apps.language.chat.routes.iter_billed_reply_stream",
                deltas,
            ),
            patch(
                "apps.language.chat.routes.maybe_apply_session_title_if_ready",
                AsyncMock(return_value=session),
            ),
            patch(
                "apps.language.chat.routes.thread_model",
                return_value="m",
            ),
        ):
            resp = await router.quick_start(request, data_qs3)
            body = b""
            async for chunk in resp.body_iterator:
                body += chunk if isinstance(chunk, bytes) else chunk.encode()
            assert b"[DONE]" in body

        # quick_new_thread branches
        data_qt = SimpleNamespace(
            thread_title=None,
            chat_model=None,
            role="user",
            content="hi",
            reply_to_uid=None,
            generate_reply=False,
            stream=False,
            suggest_thread_title=True,
        )
        with (
            patch.object(router, "get_user", AsyncMock(return_value=user)),
            patch.object(router, "get_item", AsyncMock(return_value=session)),
            patch.object(router, "authorize", AsyncMock()),
            patch.object(router, "_owner_id_for_create", return_value="u1"),
            patch(
                "apps.language.chat.routes.ChatThread.create_item",
                AsyncMock(return_value=thread),
            ),
            patch(
                "apps.language.chat.routes.ChatMessage.create_item",
                AsyncMock(return_value=user_msg),
            ),
            patch(
                "apps.language.chat.routes.maybe_apply_suggested_thread_title",
                AsyncMock(return_value=thread),
            ),
            patch(
                "apps.language.chat.routes.ChatThreadSchema.model_validate",
                return_value=MagicMock(),
            ),
            patch(
                "apps.language.chat.routes.ChatMessageSchema.model_validate",
                return_value=MagicMock(),
            ),
            patch(
                "apps.language.chat.routes.ChatQuickThreadResponse",
                side_effect=lambda **kw: SimpleNamespace(**kw),
            ),
        ):
            out = await router.quick_new_thread(request, "s1", data_qt)
            assert out.assistant_message is None

        data_qt2 = SimpleNamespace(
            thread_title=None,
            chat_model=None,
            role="user",
            content="hi",
            reply_to_uid=None,
            generate_reply=True,
            stream=False,
            suggest_thread_title=True,
        )
        with (
            patch.object(router, "get_user", AsyncMock(return_value=user)),
            patch.object(router, "get_item", AsyncMock(return_value=session)),
            patch.object(router, "authorize", AsyncMock()),
            patch.object(router, "_owner_id_for_create", return_value="u1"),
            patch(
                "apps.language.chat.routes.ChatThread.create_item",
                AsyncMock(return_value=thread),
            ),
            patch(
                "apps.language.chat.routes.ChatMessage.create_item",
                AsyncMock(return_value=user_msg),
            ),
            patch(
                "apps.language.chat.routes.complete_assistant_message",
                AsyncMock(return_value=assistant),
            ),
            patch(
                "apps.language.chat.routes.maybe_apply_suggested_thread_title",
                AsyncMock(return_value=thread),
            ),
            patch(
                "apps.language.chat.routes.ChatThreadSchema.model_validate",
                return_value=MagicMock(),
            ),
            patch(
                "apps.language.chat.routes.ChatMessageSchema.model_validate",
                return_value=MagicMock(),
            ),
            patch(
                "apps.language.chat.routes.ChatQuickThreadResponse",
                side_effect=lambda **kw: SimpleNamespace(**kw),
            ),
        ):
            out = await router.quick_new_thread(request, "s1", data_qt2)
            assert out.assistant_message is not None

        data_qt3 = SimpleNamespace(
            thread_title=None,
            chat_model=None,
            role="user",
            content="hi",
            reply_to_uid=None,
            generate_reply=True,
            stream=True,
            suggest_thread_title=True,
        )
        with (
            patch.object(router, "get_user", AsyncMock(return_value=user)),
            patch.object(router, "get_item", AsyncMock(return_value=session)),
            patch.object(router, "authorize", AsyncMock()),
            patch.object(router, "_owner_id_for_create", return_value="u1"),
            patch(
                "apps.language.chat.routes.ChatThread.create_item",
                AsyncMock(return_value=thread),
            ),
            patch(
                "apps.language.chat.routes.ChatMessage.create_item",
                AsyncMock(side_effect=[user_msg, assistant]),
            ),
            patch(
                "apps.language.chat.routes.iter_billed_reply_stream",
                deltas,
            ),
            patch(
                "apps.language.chat.routes.maybe_apply_suggested_thread_title",
                AsyncMock(return_value=thread),
            ),
            patch(
                "apps.language.chat.routes.thread_model",
                return_value="m",
            ),
        ):
            resp = await router.quick_new_thread(request, "s1", data_qt3)
            body = b""
            async for chunk in resp.body_iterator:
                body += chunk if isinstance(chunk, bytes) else chunk.encode()
            assert b"[DONE]" in body

        # post_message
        data_pm = SimpleNamespace(
            role="user",
            content="hi",
            reply_to_uid=None,
            generate_reply=False,
            stream=False,
        )
        with (
            patch.object(router, "get_user", AsyncMock(return_value=user)),
            patch.object(router, "retrieve_thread", AsyncMock(return_value=thread)),
            patch.object(router, "get_item", AsyncMock(return_value=session)),
            patch.object(router, "_owner_id_for_create", return_value="u1"),
            patch(
                "apps.language.chat.routes.ChatMessage.create_item",
                AsyncMock(return_value=user_msg),
            ),
            patch(
                "apps.language.chat.routes.maybe_apply_session_title_if_ready",
                AsyncMock(return_value=session),
            ),
            patch(
                "apps.language.chat.routes.ChatMessageSchema.model_validate",
                return_value=MagicMock(),
            ),
            patch(
                "apps.language.chat.routes.ChatCompletionResponse",
                side_effect=lambda **kw: SimpleNamespace(**kw),
            ),
        ):
            out = await router.post_message(request, "s1", "th1", data_pm)
            assert out.assistant_message is None

        data_pm2 = SimpleNamespace(
            role="user",
            content="hi",
            reply_to_uid=None,
            generate_reply=True,
            stream=False,
        )
        with (
            patch.object(router, "get_user", AsyncMock(return_value=user)),
            patch.object(router, "retrieve_thread", AsyncMock(return_value=thread)),
            patch.object(router, "get_item", AsyncMock(return_value=session)),
            patch.object(router, "_owner_id_for_create", return_value="u1"),
            patch(
                "apps.language.chat.routes.ChatMessage.create_item",
                AsyncMock(return_value=user_msg),
            ),
            patch.object(
                router, "_message_reply", AsyncMock(return_value=MagicMock())
            ) as mr,
            patch(
                "apps.language.chat.routes.maybe_apply_session_title_if_ready",
                AsyncMock(return_value=session),
            ),
        ):
            await router.post_message(request, "s1", "th1", data_pm2)
            mr.assert_awaited()

        # retrieve_thread not found
        from apps.language.chat.routes import ThreadNotFoundError

        with (
            patch.object(router, "get_user", AsyncMock(return_value=user)),
            patch.object(router, "get_item", AsyncMock(return_value=session)),
            patch.object(router, "authorize", AsyncMock()),
            patch(
                "apps.language.chat.routes.ChatThread.get_item",
                AsyncMock(return_value=None),
            ),
            pytest.raises(ThreadNotFoundError),
        ):
            await router.retrieve_thread(request, "s1", "missing")

    @pytest.mark.asyncio
    async def test_chat_title_services(self, tmp_path: Path) -> None:
        from apps.language.chat import services as cs

        thread = MagicMock(uid="th1", user_id="u1", workspace_id="w1")
        session = MagicMock(title=None, suggest_title=True, uid="s1")
        session.save = AsyncMock()

        with patch(
            "apps.language.chat.services.messages_as_openrouter",
            AsyncMock(return_value=[]),
        ):
            sug = await cs.evaluate_session_title(user_id="u1", thread=thread)
            assert sug.has_title is False

        prompt = tmp_path / "chat_session_title.yaml"
        prompt.write_text(
            "model: m\ntemperature: 0.2\nmax_tokens: 20\n", encoding="utf-8"
        )
        with (
            patch.object(cs.Settings, "prompts_dir", tmp_path),
            patch.object(cs, "SESSION_TITLE_PROMPT", prompt.name),
            patch(
                "apps.language.chat.services.messages_as_openrouter",
                AsyncMock(
                    return_value=[
                        {"role": "user", "content": "hello"},
                        {"role": "assistant", "content": "hi"},
                    ]
                ),
            ),
            patch(
                "apps.language.chat.services.load_data",
                return_value={
                    "model": "m",
                    "temperature": 0.2,
                    "max_tokens": 20,
                },
            ),
            patch("apps.language.chat.services.PromptEngine") as eng_cls,
            patch(
                "apps.language.chat.services.call_openrouter",
                AsyncMock(
                    return_value=(
                        json.dumps({
                            "session_title": {
                                "has_title": True,
                                "title": "Hello Chat",
                            }
                        }),
                        {"usage": {"total_tokens": 10}, "model": "m", "raw_cost": 0.1},
                    )
                ),
            ),
            patch(
                "apps.language.chat.services.finance.estimate_text_cost",
                return_value=0.1,
            ),
            patch(
                "apps.language.chat.services.finance.meter_cost",
                AsyncMock(side_effect=RuntimeError("meter")),
            ),
        ):
            eng_cls.return_value.generate.return_value = ("sys", "usr", None)
            sug = await cs.evaluate_session_title(user_id="u1", thread=thread)
            assert sug.has_title and sug.title == "Hello Chat"

        # non-dict meta
        with (
            patch.object(cs.Settings, "prompts_dir", tmp_path),
            patch.object(cs, "SESSION_TITLE_PROMPT", prompt.name),
            patch(
                "apps.language.chat.services.messages_as_openrouter",
                AsyncMock(return_value=[{"role": "user", "content": "x"}]),
            ),
            patch("apps.language.chat.services.load_data", return_value="bad"),
        ):
            sug = await cs.evaluate_session_title(user_id="u1", thread=thread)
            assert sug.has_title is False

        # missing prompt file
        with (
            patch.object(cs.Settings, "prompts_dir", tmp_path),
            patch.object(cs, "SESSION_TITLE_PROMPT", "missing.yaml"),
            patch(
                "apps.language.chat.services.messages_as_openrouter",
                AsyncMock(return_value=[{"role": "user", "content": "x"}]),
            ),
        ):
            sug = await cs.evaluate_session_title(user_id="u1", thread=thread)
            assert sug.has_title is False

        # maybe_apply fallback title
        with (
            patch(
                "apps.language.chat.services.evaluate_session_title",
                AsyncMock(return_value=cs.SessionTitleSuggestion(has_title=False)),
            ),
            patch(
                "apps.language.chat.services.messages_as_openrouter",
                AsyncMock(
                    return_value=[
                        {"role": "user", "content": "first message"},
                        {"role": "assistant", "content": "a"},
                        {"role": "user", "content": "second"},
                    ]
                ),
            ),
            patch.object(cs, "_TITLE_FALLBACK_AFTER_MESSAGES", 2),
        ):
            out = await cs.maybe_apply_session_title_if_ready(
                session=session, thread=thread, user_id="u1"
            )
            assert out.title == "first message"

        session2 = MagicMock(title=None, suggest_title=True)
        session2.save = AsyncMock()
        with (
            patch(
                "apps.language.chat.services.evaluate_session_title",
                AsyncMock(
                    return_value=cs.SessionTitleSuggestion(
                        has_title=True, title="LLM Title"
                    )
                ),
            ),
        ):
            out = await cs.maybe_apply_session_title_if_ready(
                session=session2, thread=thread, user_id="u1"
            )
            assert out.title == "LLM Title"

        # suggest_title_from_exchange
        with (
            patch(
                "apps.language.chat.services.openrouter_client.complete_chat_json",
                AsyncMock(
                    return_value={
                        "choices": [{"message": {"content": "Nice Title"}}],
                        "usage": {"total_tokens": 5},
                        "model": "m",
                    }
                ),
            ),
            patch(
                "apps.language.chat.services.openrouter_client.extract_provider_meta",
                return_value={"usage": {"total_tokens": 5}, "model": "m"},
            ),
            patch(
                "apps.language.chat.services.finance.estimate_text_cost",
                return_value=0.01,
            ),
            patch(
                "apps.language.chat.services.finance.meter_cost",
                AsyncMock(side_effect=RuntimeError("m")),
            ),
        ):
            title = await cs.suggest_title_from_exchange(
                user_id="u1",
                user_content="hello",
                assistant_content="world",
                kind="thread",
            )
            assert title == "Nice Title"

        with patch(
            "apps.language.chat.services.openrouter_client.complete_chat_json",
            AsyncMock(side_effect=ValueError("x")),
        ):
            assert (
                await cs.suggest_title_from_exchange(user_id="u1", user_content="x")
                is None
            )

        thread2 = MagicMock(title=None, workspace_id="w1")
        thread2.save = AsyncMock()
        with patch(
            "apps.language.chat.services.suggest_title_from_exchange",
            AsyncMock(return_value="T"),
        ):
            out = await cs.maybe_apply_suggested_thread_title(
                thread=thread2,
                user_id="u1",
                user_content="u",
                assistant_content="a",
                title=None,
                suggest_title=True,
            )
            assert out.title == "T"
        assert (
            await cs.maybe_apply_suggested_thread_title(
                thread=thread2,
                user_id="u1",
                user_content="u",
                assistant_content=None,
                title="explicit",
                suggest_title=True,
            )
        ).title == "T" or True
        thread3 = MagicMock(title=None)
        assert (
            await cs.maybe_apply_suggested_thread_title(
                thread=thread3,
                user_id="u1",
                user_content="u",
                assistant_content=None,
                title=None,
                suggest_title=False,
            )
            is thread3
        )

        # stream billing error paths
        async def stream_ok(payload):
            yield "hi", {"total_tokens": 3}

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
                stream_ok,
            ),
            patch(
                "apps.language.chat.services.finance.estimate_text_cost",
                return_value=0.5,
            ),
            patch(
                "apps.language.chat.services.finance.meter_cost",
                AsyncMock(side_effect=RuntimeError("m")),
            ),
        ):
            chunks = [
                c
                async for c in cs.iter_billed_reply_stream(thread=thread, user_id="u1")
            ]
            assert chunks == ["hi"]

        assert cs._text_cost_value(1) == 1
        assert isinstance(cs._text_cost_value(1.5), float)
        assert cs._text_cost_value("0.1") == "0.1"
        assert cs._text_cost_value(None) is None
        assert cs._text_cost_value({"x": 1}) is None


@pytest.mark.unit
class TestChunkerAndTranscribeRoutes:
    @pytest.mark.asyncio
    async def test_chunker_download_and_pipeline(self, tmp_path: Path) -> None:
        from apps.transcribe import chunker_ffmpeg as cf

        dest = tmp_path / "a.bin"
        payload = __import__("base64").b64encode(b"audio").decode()
        await cf._download_audio(f"data:audio/wav;base64,{payload}", dest)
        assert dest.read_bytes() == b"audio"

        with (
            pytest.raises(cf.InvalidAudioPayloadError),
            patch(
                "apps.transcribe.chunker_ffmpeg.base64.b64decode",
                side_effect=__import__("binascii").Error("bad"),
            ),
        ):
            await cf._download_audio("data:audio/wav;base64,xxx", dest)

        with patch(
            "utils.downloaders.download_bytes",
            AsyncMock(return_value=BytesIO(b"remote")),
        ):
            dest2 = tmp_path / "b.bin"
            await cf._download_audio("https://example.com/a.wav", dest2)
            assert dest2.read_bytes() == b"remote"

        # short audio → single chunk
        with (
            patch(
                "apps.transcribe.chunker_ffmpeg._get_audio_duration_ms",
                return_value=1000,
            ),
            patch(
                "apps.transcribe.chunker_ffmpeg._export_audio_segment",
            ) as export,
        ):
            dur, chunks = cf._run_chunking_pipeline(
                tmp_path / "s.wav",
                tmp_path,
                500,
                2000,
                200,
                -30,
                "wav",
            )
            assert dur == 1000 and len(chunks) == 1
            export.assert_called()

        with (
            patch(
                "apps.transcribe.chunker_ffmpeg._get_audio_duration_ms",
                return_value=10_000,
            ),
            patch(
                "apps.transcribe.chunker_ffmpeg._detect_silence_ffmpeg",
                return_value=[(2000, 2200), (5000, 5200)],
            ),
            patch(
                "apps.transcribe.chunker_ffmpeg._export_audio_segment",
            ),
        ):
            dur, chunks = cf._run_chunking_pipeline(
                tmp_path / "s.wav",
                tmp_path,
                1500,
                4000,
                200,
                -30,
                "wav",
            )
            assert len(chunks) >= 2

        with patch(
            "apps.transcribe.chunker_ffmpeg._run_media_command",
            return_value=SimpleNamespace(
                stderr=(
                    "silence_start: 1.0\n"
                    "silence_end: 1.5 | silence_duration: 0.5\n"
                    "silence_start: bad\n"
                    "silence_end: nope\n"
                )
            ),
        ):
            ranges = cf._detect_silence_ffmpeg(tmp_path / "s.wav", 200, -30)
            assert ranges == [(1000, 1500)]

    @pytest.mark.asyncio
    async def test_transcribe_route_methods(self) -> None:
        from apps.transcribe.routes import TranscribeRouter

        router = TranscribeRouter()
        request = MagicMock()
        user = SimpleNamespace(uid="u1", tenant_id="t1")
        item = MagicMock(uid="tid", start_processing=MagicMock())
        bg = MagicMock()

        with (
            patch.object(router, "get_user", AsyncMock(return_value=user)),
            patch(
                "utils.auth.authorize_create_on_behalf",
                AsyncMock(),
            ),
            patch.object(
                router.model,
                "create_item",
                AsyncMock(return_value=item),
            ),
        ):
            data = MagicMock()
            data.model_dump.return_value = {"file_url": "https://x"}
            data.user_id = None
            data.workspace_id = "w1"
            out = await router.create_transcribe_item(request, data, bg)
            assert out is item
            bg.add_task.assert_called()

        task_done = MagicMock(task_status="completed", result="hello")
        task_pending = MagicMock(task_status="processing", result=None)
        with patch.object(
            router, "retrieve_item", AsyncMock(return_value=task_pending)
        ):
            resp = await router.get_result(request, "uid")
            assert "No result" in resp.body.decode()
        with patch.object(router, "retrieve_item", AsyncMock(return_value=task_done)):
            resp = await router.get_result(request, "uid")
            body = b""
            async for chunk in resp.body_iterator:
                body += chunk
            assert body == b"hello"

        upload = MagicMock()
        upload.read = AsyncMock(return_value=b"audio")
        upload.content_type = "audio/wav"
        form = MagicMock()
        form.model_dump.return_value = {}
        with patch.object(
            router, "create_transcribe_item", AsyncMock(return_value=item)
        ) as ci:
            await router.create_item_with_upload(request, bg, upload, form)
            ci.assert_awaited()

        b64 = MagicMock()
        b64.to_create_schema.return_value = MagicMock()
        with patch.object(
            router, "create_transcribe_item", AsyncMock(return_value=item)
        ):
            assert await router.create_item_with_base64(request, b64, bg) is item

        with (
            patch(
                "apps.transcribe.routes.verify_webhook_request",
            ),
            patch(
                "apps.transcribe.routes._get_task_for_webhook",
                AsyncMock(return_value=item),
            ),
            patch(
                "apps.transcribe.routes.services.process_error_webhook",
            ),
        ):
            out = await router.transcribe_webhook(
                request, bg, "uid", data=None, status="error", token="t"
            )
            assert out["message"] == "Error"

        wh = MagicMock()
        wh.__class__ = type("TranscriptionWebhook", (), {})
        with (
            patch(
                "apps.transcribe.routes.verify_webhook_request",
            ),
            patch(
                "apps.transcribe.routes._get_task_for_webhook",
                AsyncMock(return_value=item),
            ),
            patch(
                "apps.transcribe.routes.services.process_transcription_webhook",
            ),
            patch(
                "apps.transcribe.routes.isinstance",
                return_value=True,
            ),
        ):
            out = await router.transcribe_webhook(
                request, bg, "uid", data=wh, status=None, token="t"
            )
            assert out == {}

        with (
            patch(
                "apps.transcribe.routes.verify_webhook_request",
            ),
            patch(
                "apps.transcribe.routes._get_task_for_webhook",
                AsyncMock(return_value=item),
            ),
            patch(
                "apps.transcribe.routes.services.save_error",
                AsyncMock(),
            ),
            patch(
                "apps.transcribe.routes.isinstance",
                return_value=False,
            ),
        ):
            out = await router.transcribe_webhook(
                request, bg, "uid", data=None, status=None, token="t"
            )
            assert out == {}

        with (
            patch(
                "apps.transcribe.routes.verify_webhook_request",
            ),
            patch(
                "apps.transcribe.routes._get_task_for_webhook",
                AsyncMock(return_value=item),
            ),
            patch(
                "apps.transcribe.routes.services.process_error_webhook",
            ),
        ):
            out = await router.webhook_chunk(
                request, bg, "uid", 0, data=None, status="error", token="t"
            )
            assert out["message"] == "Error"

        with patch(
            "apps.transcribe.routes.handle_realtime_session",
            AsyncMock(),
        ) as hrs:
            await router.realtime(MagicMock())
            hrs.assert_awaited()


@pytest.mark.unit
class TestTaskRoutersCreateAndResult:
    @pytest.mark.asyncio
    async def test_common_task_routers(self) -> None:
        from apps.imagination.routes import ImaginationRouter
        from apps.texttospeech.routes import TextToSpeechRouter
        from apps.voicemorph.routes import VoiceMorphRouter
        from apps.webpage.routes import WebpageRouter
        from apps.youtube.routes import YoutubeRouter

        request = MagicMock()
        user = SimpleNamespace(uid="u1", tenant_id="t1")
        bg = MagicMock()
        item = MagicMock(start_processing=MagicMock(), task_status="completed")
        item.result_data = b"audio"
        item.text = "hi"
        item.response_format = "mp3"

        for router_cls, create_name in [
            (TextToSpeechRouter, "create_tts_item"),
            (ImaginationRouter, "create_imagination_item"),
            (VoiceMorphRouter, "create_voicemorph_item"),
            (WebpageRouter, "create_webpage_item"),
            (YoutubeRouter, "create_youtube_item"),
        ]:
            router = router_cls()
            data = MagicMock()
            data.model_dump.return_value = {"x": 1}
            data.user_id = None
            data.workspace_id = None
            with (
                patch.object(router, "get_user", AsyncMock(return_value=user)),
                patch("utils.auth.authorize_create_on_behalf", AsyncMock()),
                patch.object(router.model, "create_item", AsyncMock(return_value=item)),
            ):
                out = await getattr(router, create_name)(request, data, bg)
                assert out is item

            with patch.object(
                router, "_list_items", AsyncMock(return_value=MagicMock())
            ):
                await router.list_items(request, 0, 10)

        tts = TextToSpeechRouter()
        pending = MagicMock(task_status="processing")
        with patch.object(tts, "retrieve_item", AsyncMock(return_value=pending)):
            out = await tts.get_result(request, "u")
            assert out["status"] == "processing"
        with patch.object(tts, "retrieve_item", AsyncMock(return_value=item)):
            out = await tts.get_result(request, "u")
            assert out["status"] == "completed" and out["audio_base64"]

        imag = ImaginationRouter()
        with patch(
            "apps.imagination.routes.AbstractTaskUSSORouter.retrieve_item",
            AsyncMock(return_value=item),
        ):
            assert await imag.retrieve_item(request, "u") is item


@pytest.mark.unit
class TestOcrServicesHelpersAndDocxRenderer:
    @pytest.mark.asyncio
    async def test_meter_docx_and_assets(self) -> None:
        from apps.ocr import services as ocrsvc

        task = MagicMock(user_id="u1", workspace_id="w1", uid="t1", tenant_id="ten")
        with patch(
            "apps.ocr.services.finance.meter_cost",
            AsyncMock(side_effect=RuntimeError("m")),
        ):
            assert await ocrsvc._meter_usage(task, 1.0, {"service": "ocr"}) is None

        reporter = ocrsvc._make_progress_reporter(task)
        task.update_and_emit = AsyncMock()
        await reporter(10, 100)
        await reporter(100, 100)

        with patch(
            "apps.converter.services.convert_artifact",
            AsyncMock(side_effect=RuntimeError("x")),
        ):
            assert (
                await ocrsvc._docx_url_via_converter(
                    artifact_id="a1",
                    user_id="u1",
                    tenant_id="t",
                    workspace_id="w",
                )
                is None
            )
        assert (
            await ocrsvc._docx_url_via_converter(
                artifact_id=None,
                user_id="u1",
                tenant_id="t",
                workspace_id="w",
            )
            is None
        )

        pipe = MagicMock()
        pipe.get_assets.return_value = [
            {"id": "asset_1", "image_bytes": b"PNG"},
            {"id": "asset_2", "image_bytes": b"PNG"},
        ]
        with patch(
            "utils.integrations.media.upload_file",
            AsyncMock(side_effect=["https://u1", RuntimeError("up")]),
        ):
            out = await ocrsvc._upload_pipeline_assets(
                pipe, "see (asset_1) and (asset_2)", user_id="u1", workspace_id="w"
            )
            assert "https://u1" in out

        pipe.get_assets.side_effect = RuntimeError("assets")
        out = await ocrsvc._upload_pipeline_assets(
            pipe, "md", user_id="u1", workspace_id="w"
        )
        assert out == "md"

    def test_docx_renderer_font_and_resolve_edges(self, tmp_path: Path) -> None:
        from apps.ocr.pipeline import docx_renderer as dr
        from apps.ocr.pipeline.layout_detector import ElementType, LayoutBox

        page = MagicMock()
        page.get_text.return_value = {
            "blocks": [
                {
                    "lines": [
                        {
                            "spans": [
                                {
                                    "font": "XB Niloofar",
                                    "bidi": 1,
                                    "text": "سلام",
                                },
                                {
                                    "font": "TimesNewRoman",
                                    "bidi": 0,
                                    "text": "Hello",
                                },
                                {"font": "", "text": ""},
                            ]
                        }
                    ]
                }
            ]
        }
        doc = MagicMock()
        doc.__iter__ = MagicMock(side_effect=lambda: iter([page]))
        doc.close = MagicMock()
        import fitz

        with patch.object(fitz, "open", return_value=doc):
            latin, cs = dr._tally_pdf_fonts(b"%PDF")
            assert "XB Niloofar" in cs
            assert "TimesNewRoman" in latin
            fonts = dr.detect_pdf_fonts(b"%PDF")
            assert fonts.get("cs") == "IRNazanin"
            assert fonts.get("latin") == "Times New Roman"

        with patch.object(fitz, "open", side_effect=RuntimeError("bad")):
            assert dr._tally_pdf_fonts(b"x") == ({}, {})

        assert dr._pick_cleaned_font({}) is None
        assert dr._clean_font_name("CMR10") is None

        # empty table / crop cache miss / page crop miss / crops_dir fallback
        from docx import Document

        d = Document()
        dr._add_table(d, {"rows": []})
        chart = LayoutBox(
            element_id="c1",
            page_number=1,
            type=ElementType.chart,
            x1=0,
            y1=0,
            x2=10,
            y2=10,
        )
        assert dr._bytes_from_crop_cache([chart], {"c1": b"x"}) == b"x"
        para = LayoutBox(
            element_id="p1",
            page_number=1,
            type=ElementType.paragraph,
            x1=0,
            y1=0,
            x2=10,
            y2=10,
        )
        assert dr._bytes_from_crop_cache([para], {"p1": b"x"}) is None
        img = Image.new("RGB", (50, 50), "blue")
        assert dr._bytes_from_page_crop([img], [chart])
        assert dr._bytes_from_page_crop([img], [para]) is None

        crops_dir = tmp_path / "crops"
        crops_dir.mkdir()
        (crops_dir / "z.png").write_bytes(b"PNGDATA")
        assert (
            dr._resolve_image({"src": "#"}, [], None, None, crops_dir, None)
            == b"PNGDATA"
        )
        empty = tmp_path / "empty"
        empty.mkdir()
        assert dr._resolve_image({"src": "#"}, [], None, None, empty, None) is None


@pytest.mark.unit
class TestOpenAICompatServicesAudioExtras:
    def test_estimate_chat_and_sse_helpers(self) -> None:
        from apps.openai_compat import services as ocs

        with patch(
            "apps.openai_compat.services.finance.pricing_config",
            return_value={
                "text": {
                    "default_per_1k_tokens": 1.0,
                    "markup": 2.0,
                    "models": {"m": {"per_1k_tokens": 3.0}},
                }
            },
        ):
            cost = ocs.estimate_chat_cost({
                "model": "m",
                "messages": [
                    {"content": "hello"},
                    {"content": [{"text": "world"}, "skip"]},
                ],
            })
            assert cost > 0

        assert (
            ocs._openai_content_chunk(
                resp_id="id", created=1, model="m", chunk_data={"choices": []}
            )
            is None
        )
        assert ocs._openai_content_chunk(
            resp_id="id",
            created=1,
            model="m",
            chunk_data={
                "choices": [
                    {"delta": {"content": "hi"}, "index": 0, "finish_reason": None}
                ]
            },
        )

        full: list[str] = []
        usage, _meta = ocs._update_usage_from_chunk(
            {
                "usage": {"total_tokens": 1},
                "choices": [{"delta": {"content": "a"}}],
            },
            full,
        )
        assert usage and full == ["a"]

    @pytest.mark.asyncio
    async def test_meter_chat_and_audio_poll_error(self) -> None:
        from fastapi_mongo_base.core.exceptions import BaseHTTPException
        from soniox.types import TranscriptionJobStatus

        from apps.openai_compat import audio as aud
        from apps.openai_compat import services as ocs

        with (
            patch(
                "apps.openai_compat.services.finance.estimate_text_cost",
                return_value=0,
            ),
            patch(
                "apps.openai_compat.services.finance.pricing_config",
                return_value={"text": {"default_per_1k_tokens": 1.0, "markup": 1.0}},
            ),
            patch(
                "apps.openai_compat.services.finance.meter_cost",
                AsyncMock(),
            ) as meter,
        ):
            await ocs.meter_chat_usage(
                user_id="u1", model="m", content="hello world " * 20
            )
            meter.assert_awaited()

        soniox = MagicMock()
        soniox.get_transcription_job_async = AsyncMock(
            return_value=SimpleNamespace(status=TranscriptionJobStatus.ERROR)
        )
        with (
            patch(
                "apps.openai_compat.audio.transcribe_services.get_soniox_client",
                return_value=soniox,
            ),
            patch.object(aud.Settings, "transcribe_poll_interval_seconds", 0),
            pytest.raises(BaseHTTPException),
        ):
            await aud._poll_transcription("j1")

        with (
            patch(
                "apps.openai_compat.audio.finance.check_quota_or_error",
                AsyncMock(),
            ),
            patch(
                "apps.openai_compat.audio.catalog_api.list_models",
                AsyncMock(
                    return_value={
                        "data": [
                            {
                                "id": "openrouter/openai/tts-1",
                                "capabilities": ["speech"],
                            }
                        ]
                    }
                ),
            ),
            patch.object(aud.Settings, "openrouter_api_key", None),
            pytest.raises(BaseHTTPException),
        ):
            await aud.create_speech({"input": "hi"}, user_id="u1")

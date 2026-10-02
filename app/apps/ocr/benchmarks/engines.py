"""
Engine adapters for the OCR benchmark.

Each adapter runs one production OCR engine over a single page image and
reports the assembled text plus real provider usage captured from the
OpenRouter response (``usage`` with ``include: true`` so the provider cost
comes back per call).
"""

from __future__ import annotations

import shutil
import tempfile
import time
from collections.abc import Callable, Coroutine
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from types import TracebackType
from typing import TYPE_CHECKING, Any

from utils.integrations.openrouter import complete_chat_json

if TYPE_CHECKING:
    from apps.ocr.document_intelligence import DocumentIntelligencePipeline

# Fallback USD price per 1M tokens, used only when the provider response
# carries no explicit cost. Order-of-magnitude values; real cost always
# comes from the response when available.
FALLBACK_USD_PER_MTOK: dict[str, tuple[float, float]] = {
    "google/gemini-3.1-flash-lite": (0.10, 0.40),
    "google/gemini-3.1-flash": (0.30, 2.50),
    "google/gemini-2.5-flash": (0.30, 2.50),
    "qwen/qwen3-vl-235b-a22b-instruct": (0.20, 0.80),
}


@dataclass
class CallRecord:
    """One recorded provider call."""

    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    cost_usd: float | None
    cost_source: str  # "response" | "tokens_est"
    latency_s: float
    purpose: str


@dataclass
class EngineRunResult:
    """Outcome of one engine run over one page."""

    text: str
    calls: list[CallRecord] = field(default_factory=list)
    engine_stats: dict = field(default_factory=dict)
    error: str | None = None

    @property
    def prompt_tokens(self) -> int:
        """Sum of prompt tokens across recorded calls."""
        return sum(c.prompt_tokens for c in self.calls)

    @property
    def completion_tokens(self) -> int:
        """Sum of completion tokens across recorded calls."""
        return sum(c.completion_tokens for c in self.calls)

    @property
    def cost_usd(self) -> float:
        """Sum of provider-reported costs across recorded calls."""
        total = 0.0
        for call in self.calls:
            if call.cost_usd is not None:
                total += call.cost_usd
        return total

    @property
    def estimated_cost_usd(self) -> float:
        """Cost including token-based estimates for calls without one."""
        total = 0.0
        for call in self.calls:
            if call.cost_usd is not None:
                total += call.cost_usd
                continue
            pricing = FALLBACK_USD_PER_MTOK.get(call.model)
            if pricing:
                total += (
                    call.prompt_tokens / 1e6 * pricing[0]
                    + call.completion_tokens / 1e6 * pricing[1]
                )
        return total


class UsageRecorder:
    """Records provider usage for every OpenRouter call made through it."""

    def __init__(self, purpose: str = "") -> None:
        """Start an empty recording session tagged with ``purpose``."""
        self.calls: list[CallRecord] = []
        self._purpose = purpose

    def reset(self) -> None:
        """Drop recorded calls so each page-run reports only its own."""
        self.calls = []

    async def complete_chat_json(self, body: dict) -> dict:
        """Call the provider with usage reporting and record the result."""
        model = str(body.get("model", "unknown"))
        tagged = {**body, "usage": {"include": True}}
        started = time.perf_counter()
        data = await complete_chat_json(tagged)
        latency = time.perf_counter() - started
        raw_usage = data.get("usage")
        usage: dict = raw_usage if isinstance(raw_usage, dict) else {}
        prompt_tokens = int(usage.get("prompt_tokens") or 0)
        completion_tokens = int(usage.get("completion_tokens") or 0)
        total_tokens = int(usage.get("total_tokens") or 0)
        cost = usage.get("cost")
        cost_source = "response"
        if cost is None:
            cost = data.get("cost") or data.get("total_cost")
        if cost is None:
            cost = self._estimate(model, prompt_tokens, completion_tokens)
            cost_source = "tokens_est"
        self.calls.append(
            CallRecord(
                model=model,
                prompt_tokens=prompt_tokens,
                completion_tokens=completion_tokens,
                total_tokens=total_tokens or prompt_tokens + completion_tokens,
                cost_usd=float(cost) if cost is not None else None,
                cost_source=cost_source,
                latency_s=latency,
                purpose=self._purpose,
            )
        )
        return data

    @staticmethod
    def _estimate(model: str, prompt_tokens: int, completion_tokens: int) -> float:
        pricing = FALLBACK_USD_PER_MTOK.get(model)
        if not pricing:
            return 0.0
        return (
            prompt_tokens / 1e6 * pricing[0]
            + completion_tokens / 1e6 * pricing[1]
        )


class _PatchedChat:
    """Swap ``apps.ocr.ocr_services.complete_chat_json`` with a recorder."""

    def __init__(self, recorder: UsageRecorder) -> None:
        """Bind the recorder that will replace the production client."""
        self._recorder = recorder
        self._original: Callable[..., Coroutine[Any, Any, dict]] | None = None

    def __enter__(self) -> UsageRecorder:
        from apps.ocr import ocr_services

        original = ocr_services.complete_chat_json

        async def recorded(body: dict, **kwargs: object) -> dict:
            return await self._recorder.complete_chat_json(body)

        self._original = original
        ocr_services.complete_chat_json = recorded
        return self._recorder

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        from apps.ocr import ocr_services

        if self._original is None:
            msg = "_PatchedChat exited without entering"
            raise RuntimeError(msg)
        ocr_services.complete_chat_json = self._original


def _png_bytes(page_image_bytes: bytes) -> BytesIO:
    return BytesIO(page_image_bytes)


class LlmFullPageEngine:
    """Legacy ``llm`` engine: full-page VLM call + text enhancement."""

    name = "llm"

    def __init__(self) -> None:
        """Initialize the usage recorder."""
        self._recorder = UsageRecorder(purpose="llm_full_page")

    async def run_page(self, image_bytes: bytes, model: str | None) -> EngineRunResult:
        """Run this engine over one page and return text with usage."""
        self._recorder.reset()
        from apps.ocr import ocr_services

        with _PatchedChat(self._recorder):
            text = await ocr_services.ocr_to_text(
                _png_bytes(image_bytes), model=model
            )
            enhanced = await ocr_services.text_enhancement(text)
        return EngineRunResult(text=enhanced, calls=self._recorder.calls)

    async def close(self) -> None:
        """No persistent resources."""


class DocumentIntelligenceEngine:
    """
    AST-based ``document_intelligence`` pipeline.

    One pipeline instance is reused across pages so the PaddleX layout
    models load once (production keeps a warm predictor too).
    """

    name = "document_intelligence"

    def __init__(self) -> None:
        """Initialize the usage recorder."""
        self._recorder = UsageRecorder(purpose="di_element")
        self._pipeline: DocumentIntelligencePipeline | None = None
        self._output_dir: Path | None = None

    def _get_pipeline(self, model: str | None) -> DocumentIntelligencePipeline:
        if self._pipeline is None:
            from apps.ocr.document_intelligence import DocumentIntelligencePipeline

            self._output_dir = Path(tempfile.mkdtemp(prefix="bench_di_"))
            self._pipeline = DocumentIntelligencePipeline(
                vlm_model=model,
                openrouter_client=self._recorder,
                output_dir=self._output_dir,
            )
        return self._pipeline

    async def run_page(self, image_bytes: bytes, model: str | None) -> EngineRunResult:
        """Run this engine over one page and return text with usage."""
        self._recorder.reset()
        pipeline = self._get_pipeline(model)
        result = await pipeline.process(_png_bytes(image_bytes), "page.png")
        stats = result.stats
        page_stats = stats.pages[0] if stats.pages else None
        stats_dict: dict = {
            "layout_time": page_stats.layout_time if page_stats else None,
            "vlm_time": page_stats.vlm_time if page_stats else None,
            "render_time": stats.render_time,
            "element_count": len(page_stats.elements) if page_stats else 0,
            "page_failed": page_stats.failed if page_stats else None,
        }
        return EngineRunResult(
            text=result.markdown,
            calls=self._recorder.calls,
            engine_stats=stats_dict,
        )

    async def close(self) -> None:
        """Release the pipeline's temp directories."""
        if self._pipeline is not None:
            self._pipeline.cleanup()
            if self._output_dir:
                shutil.rmtree(self._output_dir, ignore_errors=True)
            self._pipeline = None


class PipelineEngine:
    """Element-level ``pipeline`` engine (layout + per-element VLM)."""

    name = "pipeline"

    def __init__(self) -> None:
        """Initialize the usage recorder."""
        self._recorder = UsageRecorder(purpose="pipeline_element")

    async def run_page(self, image_bytes: bytes, model: str | None) -> EngineRunResult:
        """Run this engine over one page and return text with usage."""
        self._recorder.reset()
        from apps.ocr import ocr_services
        from apps.ocr.pipeline.engine import DocumentPipeline

        with _PatchedChat(self._recorder):

            async def ocr_fn(crop: BytesIO, element) -> str:  # ruff: ignore[missing-type-function-argument]
                return await ocr_services.ocr_to_text(
                    crop, model=model, block_type=element.type.value
                )

            pipeline = DocumentPipeline(
                dpi=300,
                enable_preprocessing=True,
                enable_layout=True,
                enable_normalization=True,
                pipeline_ocr_fn=ocr_fn,
            )
            text = await pipeline.process_image_bytes(_png_bytes(image_bytes))
        return EngineRunResult(text=text, calls=self._recorder.calls)

    async def close(self) -> None:
        """No persistent resources."""


class PaddleLocalEngine:
    """Local ``paddleocr_vl_1_5`` engine, exactly as production extracts it."""

    name = "paddleocr_vl_1_5"

    def __init__(self) -> None:
        """Initialize the usage recorder."""
        self._recorder = UsageRecorder(purpose="paddle_local")

    async def run_page(self, image_bytes: bytes, model: str | None) -> EngineRunResult:
        """Run this engine over one page and return text with usage."""
        self._recorder.reset()
        from apps.ocr.paddle_ocr_services import process_pages_with_paddle

        pages = await process_pages_with_paddle([_png_bytes(image_bytes)])
        text = pages[0] or ""
        return EngineRunResult(text=text, calls=self._recorder.calls)

    async def close(self) -> None:
        """No persistent resources."""


class PaddleMarkdownProjectionEngine:
    """
    Local PaddleOCR-VL with correct markdown extraction.

    Production's ``paddle_ocr_services`` reads ``parsing_res_list[].text``
    but PaddleX 3.7+ emits ``block_content`` plus a result-level
    ``markdown.markdown_texts`` field, so the production path returns an
    empty page. This adapter reads the correct field to measure the
    quality the engine would deliver after that extraction fix.
    """

    name = "paddle_markdown_projection"

    def __init__(self) -> None:
        """Initialize the usage recorder."""
        self._recorder = UsageRecorder(purpose="paddle_markdown")

    async def run_page(self, image_bytes: bytes, model: str | None) -> EngineRunResult:
        """Run this engine over one page and return text with usage."""
        self._recorder.reset()
        import asyncio

        text = await asyncio.to_thread(self._predict_markdown, image_bytes)
        return EngineRunResult(text=text, calls=self._recorder.calls)

    @staticmethod
    def _predict_markdown(image_bytes: bytes) -> str:
        import tempfile

        from apps.ocr.paddle_ocr_services import _get_pipeline

        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp_file:
            tmp_file.write(image_bytes)
            tmp_path = Path(tmp_file.name)
        try:
            pipeline = _get_pipeline()
            result = next(iter(pipeline.predict(str(tmp_path))), None)
            if result is None:
                return ""
            markdown = getattr(result, "markdown", None)
            if isinstance(markdown, dict):
                texts = markdown.get("markdown_texts")
                if isinstance(texts, str):
                    return texts.strip()
            return ""
        finally:
            tmp_path.unlink(missing_ok=True)

    async def close(self) -> None:
        """No persistent resources."""


ENGINE_ALIASES: dict[str, str] = {
    "paddle": "paddleocr_vl_1_5",
    "paddleocr": "paddleocr_vl_1_5",
    "di": "document_intelligence",
}

ENGINES: dict[str, type] = {
    LlmFullPageEngine.name: LlmFullPageEngine,
    DocumentIntelligenceEngine.name: DocumentIntelligenceEngine,
    PipelineEngine.name: PipelineEngine,
    PaddleLocalEngine.name: PaddleLocalEngine,
    PaddleMarkdownProjectionEngine.name: PaddleMarkdownProjectionEngine,
}


def parse_engine_options(spec: str) -> list[tuple[str, str | None]]:
    """Parse ``llm@model-a,llm@model-b,di@model-a,paddle`` style specs."""
    options: list[tuple[str, str | None]] = []
    for chunk in spec.split(","):
        chunk = chunk.strip()
        if not chunk:
            continue
        engine, sep, model = chunk.partition("@")
        engine = ENGINE_ALIASES.get(engine.strip(), engine.strip())
        if engine not in ENGINES:
            msg = f"unknown engine: {engine} (known: {sorted(ENGINES)})"
            raise ValueError(msg)
        options.append((engine, model.strip() if sep and model.strip() else None))
    return options

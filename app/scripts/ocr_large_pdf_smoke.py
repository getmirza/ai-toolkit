"""
Run the real OCR pipeline on a generated large PDF without paying for OCR.

Layout detection, page rendering, checkpointing and the Word/markdown output
are the production code. Only the paid model call is replaced by a fake client
that answers instantly with fixed text, and the Redis page checkpoints are kept
in a JSON file so a killed run can be resumed by a second process.

What it checks:
- peak memory of the process for an N-page document (``--pages``);
- progress callbacks arrive once per page, in order, ending at N/N;
- crash recovery: ``--crash-after K`` kills the process (exit 137, like the
  OOM killer) after K pages; a second run with the same ``--state`` resumes
  from the checkpointed pages instead of starting over.

Usage (from ``app/``)::

    MALLOC_ARENA_MAX=2 uv run python scripts/ocr_large_pdf_smoke.py \
        --pages 200 --state /tmp/ocr-smoke --crash-after 60
    MALLOC_ARENA_MAX=2 uv run python scripts/ocr_large_pdf_smoke.py \
        --pages 200 --state /tmp/ocr-smoke

Each run prints one JSON line with the result.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import resource
import sys
import time
from io import BytesIO
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pymupdf

from apps.ocr import checkpoint_store
from apps.ocr.document_intelligence.pipeline import (
    DocumentIntelligencePipeline,
)

TASK_UID = "smoke-large-pdf"
PARAGRAPH = (
    "This is a generated paragraph used to exercise layout detection, "
    "cropping and rendering on a long document. It has several lines so the "
    "detector sees a real text block and not a single word. "
) * 3


def make_pdf(pages: int) -> bytes:
    """Build an A4 PDF with a heading and three paragraphs per page."""
    doc = pymupdf.open()
    for n in range(1, pages + 1):
        page = doc.new_page(width=595, height=842)
        page.insert_text((60, 80), f"Chapter {n}", fontsize=22)
        y = 120
        for _ in range(3):
            rect = pymupdf.Rect(60, y, 535, y + 170)
            page.insert_textbox(rect, PARAGRAPH, fontsize=11)
            y += 200
    data = doc.tobytes()
    doc.close()
    return data


class FakeClient:
    """Answers every model call with fixed text; counts the calls."""

    def __init__(self) -> None:
        """Start with no calls."""
        self.calls = 0

    async def complete_chat_json(self, body: dict) -> dict:
        """Return fixed text after a short simulated delay."""
        self.calls += 1
        await asyncio.sleep(0.01)
        return {
            "choices": [{"message": {"content": "Sample recognised text."}}],
            "usage": {"total_tokens": 1},
        }


class FileCheckpoints:
    """JSON-file stand-in for the Redis page checkpoints (survives a kill)."""

    def __init__(self, path: Path) -> None:
        """Keep checkpoints in ``path``."""
        self.path = path
        self.saved = 0

    def _read(self) -> dict[str, dict]:
        if self.path.exists():
            return json.loads(self.path.read_text())
        return {}

    async def load_pages(self, task_uid: str) -> dict[int, dict]:
        """Load every saved page, keyed by page number."""
        return {int(k): v for k, v in self._read().items()}

    async def save_page(self, task_uid: str, page_number: int, data: dict) -> None:
        """Save one page atomically."""
        pages = self._read()
        pages[str(page_number)] = data
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(pages))
        tmp.replace(self.path)  # atomic: a kill never leaves a half file
        self.saved += 1


def _say(text: str, flush: bool = True) -> None:
    """Write one line to stdout."""
    sys.stdout.write(text + "\n")
    if flush:
        sys.stdout.flush()


def rss_mb() -> float:
    """Return the current resident memory of this process in MB."""
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmRSS:"):
            return int(line.split()[1]) / 1024
    return 0.0


async def run(args: argparse.Namespace, state: Path, pdf_bytes: bytes) -> dict:
    """Run the pipeline once and return the measured result."""
    store = FileCheckpoints(state / "checkpoints.json")
    checkpoint_store.load_pages = store.load_pages
    checkpoint_store.save_page = store.save_page
    resumed_from = len(await store.load_pages(TASK_UID))

    client = FakeClient()
    pipeline = DocumentIntelligencePipeline(
        openrouter_client=client, output_dir=state / "out", mode="element"
    )

    progress: list[int] = []
    samples: list[float] = []
    started = time.time()

    async def on_page_done(done: int, total: int) -> None:  # ruff: ignore[unused-async]
        progress.append(done)
        samples.append(rss_mb())
        if done % 20 == 0 or done == total:
            _say(f"progress {done}/{total} rss={samples[-1]:.0f}MB", flush=True)
        if args.crash_after and done - resumed_from >= args.crash_after:
            _say(f"simulated crash after {done} pages", flush=True)
            os._exit(137)

    result = await pipeline.process(
        BytesIO(pdf_bytes),
        f"doc-{args.pages}.pdf",
        on_page_done=on_page_done,
        task_uid=TASK_UID,
    )
    failed = [p.page_number for p in result.stats.pages if p.failed]
    return {
        "pages": args.pages,
        "resumed_from_checkpoint": resumed_from,
        "pages_processed_now": store.saved,
        "model_calls": client.calls,
        "failed_pages": failed,
        "progress_calls": len(progress),
        "progress_in_order": progress == sorted(progress),
        "progress_last": progress[-1] if progress else None,
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
        "rss_first_page_mb": round(samples[0]) if samples else None,
        "rss_last_page_mb": round(samples[-1]) if samples else None,
        "seconds": round(time.time() - started, 1),
        "markdown_chars": len(result.markdown),
        "docx_bytes": len(result.docx_bytes),
        "malloc_arena_max": os.environ.get("MALLOC_ARENA_MAX"),
    }


def main() -> None:
    """Parse arguments, run, print one JSON line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pages", type=int, default=200)
    parser.add_argument("--state", required=True, help="folder kept between runs")
    parser.add_argument("--crash-after", type=int, default=0)
    args = parser.parse_args()
    state = Path(args.state)
    state.mkdir(parents=True, exist_ok=True)
    pdf_path = state / f"doc-{args.pages}.pdf"
    if not pdf_path.exists():
        pdf_path.write_bytes(make_pdf(args.pages))
    _say(json.dumps(asyncio.run(run(args, state, pdf_path.read_bytes()))))


if __name__ == "__main__":
    main()

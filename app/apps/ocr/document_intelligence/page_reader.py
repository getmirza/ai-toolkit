"""
Whole-page reading: one VLM call per page instead of one per layout element.

The element path (layout detection, then a VLM call per crop) costs about
eleven calls per page, reads screenshots and photos as "figures" (it
describes them instead of transcribing their text) and writes Persian table
columns in reverse. Measured on 33 real and synthetic Persian/English pages
(2026-10-29): element path CER 0.39 and 10% of real table rows right; page
mode CER 0.11 and 73% (the two references agree on 82%), at a fraction of
the cost. See apps/ocr/benchmarks/REPORT_2026-10.md.
"""

from __future__ import annotations

import base64
import logging
import re
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from functools import cache
from io import BytesIO
from pathlib import Path

from PIL import Image

from .elements import ChatJsonClient, ElementProcessor

logger = logging.getLogger(__name__)

_PROMPTS = Path(__file__).resolve().parent / "prompts"

# A model can loop on a dot leader or one line (seen: 130 KB of dots for a
# table of contents). A run of one character at least _LOOP_CHAR_RUN long is
# a loop and is cut to _KEPT_CHAR_RUN; shorter runs (an account number of
# zeros, a table rule) are text and stay.
_LOOP_CHAR_RUN = 32
_KEPT_CHAR_RUN = 8
_MAX_SAME_LINE = 2
_CHAR_RUN_RE = re.compile(rf"(.)\1{{{_LOOP_CHAR_RUN - 1},}}", re.DOTALL)
# Bullet glyphs models write instead of "- "; the Markdown parser only knows
# "-", "*" and "+", so these lines would merge into one paragraph.
_GLYPH_BULLET_RE = re.compile(
    r"^(\s*)[•●▪◦‣" + "\N{EN DASH}" + r"](?=\s)", re.MULTILINE
)


def normalize_bullets(text: str) -> str:
    """Turn line-leading bullet glyphs into Markdown "- " bullets."""
    return _GLYPH_BULLET_RE.sub(r"\1-", text)


@cache
def _prompt(name: str = "page") -> str:
    return (_PROMPTS / f"{name}.prompt").read_text().strip()


def collapse_repetition(text: str) -> str:
    """
    Cut model loops out of a page transcription.

    A run of one character of _LOOP_CHAR_RUN or more is cut to
    _KEPT_CHAR_RUN, and the same non-empty line repeated more than
    _MAX_SAME_LINE times in a row keeps only _MAX_SAME_LINE copies.
    """
    text = _CHAR_RUN_RE.sub(lambda m: m.group(1) * _KEPT_CHAR_RUN, text)
    out: list[str] = []
    run = 0
    for line in text.split("\n"):
        if line.strip() and out and line == out[-1]:
            run += 1
            if run >= _MAX_SAME_LINE:
                continue
        else:
            run = 0
        out.append(line)
    return "\n".join(out)


def _jpeg_data_url(image: Image.Image, max_side: int) -> str:
    img = image if image.mode == "RGB" else image.convert("RGB")
    if max(img.size) > max_side:
        img = img.copy()
        img.thumbnail((max_side, max_side))
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=88)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


@dataclass
class PageReading:
    """One page's transcription and what it took."""

    markdown: str
    model: str
    duration: float
    tokens: int


class PageReader:
    """Transcribe a whole page image to Markdown through a model chain."""

    def __init__(
        self,
        models: Sequence[str],
        client: ChatJsonClient | None = None,
        max_side: int = 2000,
        max_tokens: int = 8192,
        prompt: str = "page",
    ) -> None:
        """Keep the chain (primary first) and an optional client for tests."""
        self.prompt = prompt  # prompts/<name>.prompt: "page", or "comic"
        self.models = tuple(models)
        self.client = client
        self.max_side = max_side
        self.max_tokens = max_tokens

    async def read(self, image: Image.Image, prompt: str | None = None) -> PageReading:
        """Return the page as Markdown; raise after retries are exhausted."""
        reading = await self.ask(image, _prompt(prompt or self.prompt), self.max_tokens)
        text = reading.markdown
        collapsed = collapse_repetition(text)
        cleaned = normalize_bullets(collapsed)
        if len(collapsed) < len(text):
            logger.warning(
                "ocr.page_reader collapsed a repetition loop chars=%d->%d",
                len(text),
                len(cleaned),
            )
        reading.markdown = cleaned
        return reading

    async def ask(
        self, image: Image.Image, prompt: str, max_tokens: int
    ) -> PageReading:
        """Send one image with ``prompt`` through the chain; return the raw answer."""
        body = {
            "model": self.models[0],
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": _jpeg_data_url(image, self.max_side),
                                "detail": "high",
                            },
                        },
                    ],
                }
            ],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            # Transcription needs no thinking: gpt-6-luna took 5.6 s and
            # $0.00056 a page without it, 15 s and $0.00098 at "low".
            # Direct non-OpenAI providers get it removed (adapt_request).
            "reasoning_effort": "none",
        }
        call_fn = self._call_fn()

        async def _checked(request: dict) -> dict:
            data = await call_fn(request)
            choice = data["choices"][0]
            content = choice["message"].get("content")
            # A reply ended normally with no text is the prompt's answer for
            # a picture with no text ("output nothing"), not a failure to
            # retry (AI-TOOLKIT-3E). A cut-off or bare empty reply still is.
            if not (content or "").strip() and choice.get("finish_reason") != "stop":
                error = ValueError("VLM returned empty content")
                raise error
            return data

        t0 = time.time()
        data = await ElementProcessor._call_with_retry(_checked, body)
        text = (data["choices"][0]["message"].get("content") or "").strip()
        return PageReading(
            markdown=text,
            model=str(data.get("model") or self.models[0]),
            duration=time.time() - t0,
            tokens=int((data.get("usage") or {}).get("total_tokens") or 0),
        )

    def _call_fn(self) -> Callable[[dict], Awaitable[dict]]:
        if self.client is not None:
            return self.client.complete_chat_json
        from server.config import Settings
        from utils.integrations.openrouter import ModelChain, complete_chat_json

        chain = ModelChain(
            self.models,
            name="ocr_page",
            deadline_s=Settings.llm_chain_background_deadline_s,
            empty_ok=True,
        )

        async def _call(body: dict) -> dict:
            return await complete_chat_json(body, fallback_models=chain)

        return _call

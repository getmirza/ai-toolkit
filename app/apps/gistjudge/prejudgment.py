# ruff: file-ignore[ambiguous-unicode-character-string]
"""Blinded OCR and summary evidence for assistant proposals."""

from fastapi import HTTPException

from apps.backoffice.prejudgment import Evidence, images, text

from . import ranking
from .models import GistPair, GistSource
from .schemas import BatchKind


def build(
    kind: BatchKind, batch: str, source: GistSource, pairs: list[GistPair]
) -> Evidence:
    """Use the exact evidence revision and omit system identities."""
    if kind == "ocr" and not source.images:
        # Without the original page an OCR verdict would be a guess.
        raise HTTPException(422, "تصویر صفحهٔ اصلی موجود نیست؛ پیش‌داوری ممکن نیست.")
    candidates = ranking.candidates(pairs)
    ids = [candidate.id for candidate in candidates]
    media = [*source.images, *(img for c in candidates for img in c.images)]
    total_text = len(source.text) + sum(len(c.text) for c in candidates)
    content = []
    if (
        len(ids) <= 32
        and len(media) <= 60
        and sum(map(len, media)) <= 18_000_000
        and total_text <= 120_000
    ):
        content = [text(f"Original source:\n{source.text}"), *images(source.images)]
        for item in candidates:
            content.extend([
                text(f"Blind output {item.id}:\n{item.text}"),
                *images(item.images),
            ])
    return Evidence(kind, batch, source.sid, ranking.candidate_set(pairs), ids, content)

"""
Page pictures served one by one, so the browser can keep them.

Batches store pictures as data URLs. Sent inside the sample JSON they made one
OCR sample about 1.6 MB, downloaded again on every visit. With
``inline_images=false`` the JSON carries short addresses instead, and each
picture comes from its own address with a long cache time. The address holds a
short hash of the picture, so a re-imported picture gets a new address.
"""

from __future__ import annotations

import base64
import binascii
import re
from hashlib import sha1
from urllib.parse import quote

from fastapi import Response

from . import services

# private: only this judge's browser keeps it.
# immutable: the address changes whenever the picture does.
CACHE_CONTROL = "private, max-age=604800, immutable"
_DATA_URL = re.compile(r"^data:(image/(?:jpeg|png|webp));base64,(.+)$", re.DOTALL)


def _seg(value: str) -> str:
    return quote(value, safe="")


def source_base(batch: str, sid: str) -> str:
    """Address of a sample, relative to the API root."""
    return f"/backoffice/compare/batches/{_seg(batch)}/sources/{_seg(sid)}"


def candidate_base(batch: str, sid: str, candidate: str) -> str:
    """Address of one blind candidate of a sample."""
    return f"{source_base(batch, sid)}/candidates/{_seg(candidate)}"


def _short_hash(image: str) -> str:
    return sha1(image.encode(), usedforsecurity=False).hexdigest()[:12]


def addresses(base: str, images: list[str]) -> list[str]:
    """One address per picture; ``v`` changes whenever the picture changes."""
    return [
        f"{base}/images/{n}?v={_short_hash(image)}" for n, image in enumerate(images)
    ]


def picture(images: list[str], n: int) -> Response:
    """Return the n-th picture as image bytes; 404 when missing or not a picture."""
    match = _DATA_URL.match(images[n]) if 0 <= n < len(images) else None
    if match is None:
        services.raise_not_found(f"image {n}")
    try:
        body = base64.b64decode(match.group(2), validate=True)
    except (binascii.Error, ValueError):
        services.raise_not_found(f"image {n}")
    return Response(
        content=body,
        media_type=match.group(1),
        headers={"Cache-Control": CACHE_CONTROL},
    )

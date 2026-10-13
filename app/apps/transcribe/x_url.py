"""Recognize public social-media video URLs."""

from __future__ import annotations

import re
from urllib.parse import urlparse

_STATUS_PATH = re.compile(r"^/[^/]+/status/\d+(?:/|$)")
_X_HOSTS = frozenset({"x.com", "twitter.com"})
_INSTAGRAM_HOSTS = frozenset({"instagram.com", "instagr.am"})
_INSTAGRAM_PATH = re.compile(r"^/(?:reel|reels|p|tv|stories)/[^/]+(?:/|$)")


def is_x_video_url(value: str) -> bool:
    """Return whether a URL points to a public X status."""
    parsed = urlparse(value.strip())
    return (
        parsed.scheme in {"http", "https"}
        and (parsed.hostname or "").lower() in _X_HOSTS
        and bool(_STATUS_PATH.match(parsed.path))
    )


def is_social_video_url(value: str) -> bool:
    """Return whether a URL points to a public supported social video."""
    parsed = urlparse(value.strip())
    host = (parsed.hostname or "").lower().removeprefix("www.")
    return is_x_video_url(value) or (
        parsed.scheme in {"http", "https"}
        and host in _INSTAGRAM_HOSTS
        and bool(_INSTAGRAM_PATH.match(parsed.path))
    )

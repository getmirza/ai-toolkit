"""
Latest Mirza Qalam release, read from the public downloads manifest.

`mirza-flow/scripts/publish-release.sh` writes `latest.json` next to the APK
(served at https://getmirza.ir/app/). Reading it here means a new app release
needs no ai-toolkit deploy. The last good manifest is cached; if it was never
readable, the static fallback below is used.
"""

import logging
import os
import re
import time
from typing import Any

import httpx

logger = logging.getLogger(__name__)

MANIFEST_URL = os.getenv(
    "QALAM_RELEASE_MANIFEST_URL", "http://mirza-downloads/app/latest.json"
)
CACHE_SECONDS = 60
FIELDS = ("latest_version", "min_version", "update_url", "changelog", "sha256")
FALLBACK: dict[str, Any] = {
    "latest_version": "0.9.0",
    "min_version": "0.6.0",
    "update_url": "https://getmirza.ir/app/mirza-qalam.apk",
    "changelog": "",
}

_cache: dict[str, Any] = {"at": 0.0, "data": None}


def _valid(data: object) -> dict[str, Any] | None:
    """Keep only the update fields, and only if they look like a real release."""
    if not isinstance(data, dict):
        return None
    out = {k: data.get(k) for k in FIELDS}
    if not all(isinstance(out[k], str) for k in ("latest_version", "update_url")):
        return None
    if not out["update_url"].startswith("https://getmirza.ir/"):
        return None
    if not isinstance(out["min_version"], str):
        out["min_version"] = FALLBACK["min_version"]
    if not isinstance(out["changelog"], str):
        out["changelog"] = ""
    # Apps from keyboard alpha18 refuse an update without the file's checksum.
    sha = out["sha256"]
    valid = isinstance(sha, str) and re.fullmatch(r"[0-9a-fA-F]{64}", sha)
    if valid:
        out["sha256"] = sha.lower()
    else:
        del out["sha256"]
    return out


async def _fetch(client: httpx.AsyncClient | None) -> dict[str, Any] | None:
    if client is None:
        async with httpx.AsyncClient(timeout=3) as c:
            res = await c.get(MANIFEST_URL)
    else:
        res = await client.get(MANIFEST_URL)
    res.raise_for_status()
    return _valid(res.json())


async def latest_release(client: httpx.AsyncClient | None = None) -> dict[str, Any]:
    """Return the update fields for `/dictation/config`; never raises."""
    now = time.monotonic()
    if _cache["data"] is not None and now - _cache["at"] < CACHE_SECONDS:
        return _cache["data"]
    try:
        data = await _fetch(client)
    except Exception as exc:  # the app config must always answer
        logger.warning("Qalam release manifest unavailable: %s", exc)
        data = None
    _cache["at"] = now  # on failure, retry after CACHE_SECONDS, not every request
    if data is None:
        return _cache["data"] or dict(FALLBACK)
    _cache["data"] = data
    return data

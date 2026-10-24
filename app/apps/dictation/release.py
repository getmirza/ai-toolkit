"""Latest Mirza Qalam release, read from the public downloads manifest.

`mirza-flow/scripts/publish-release.sh` writes `latest.json` next to the APK
(served at https://getmirza.ir/app/). Reading it here means a new app release
needs no ai-toolkit deploy. The last good manifest is cached; if it was never
readable, the static fallback below is used.
"""

import logging
import os
import time
from typing import Any

import httpx

logger = logging.getLogger(__name__)

MANIFEST_URL = os.getenv("QALAM_RELEASE_MANIFEST_URL", "http://mirza-downloads/app/latest.json")
CACHE_SECONDS = 60
FIELDS = ("latest_version", "min_version", "update_url", "changelog")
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
    out["min_version"] = out["min_version"] if isinstance(out["min_version"], str) else FALLBACK["min_version"]
    out["changelog"] = out["changelog"] if isinstance(out["changelog"], str) else ""
    return out


async def latest_release(client: httpx.AsyncClient | None = None) -> dict[str, Any]:
    """Return the update fields for `/dictation/config`; never raises."""
    now = time.monotonic()
    if _cache["data"] is not None and now - _cache["at"] < CACHE_SECONDS:
        return _cache["data"]
    try:
        if client is None:
            async with httpx.AsyncClient(timeout=3) as c:
                res = await c.get(MANIFEST_URL)
        else:
            res = await client.get(MANIFEST_URL)
        res.raise_for_status()
        data = _valid(res.json())
        if data is None:
            raise ValueError("manifest has no valid latest_version/update_url")
        _cache.update(at=now, data=data)
        return data
    except Exception as exc:  # noqa: BLE001 - the app config must always answer
        logger.warning("Qalam release manifest unavailable: %s", exc)
        _cache["at"] = now  # retry after CACHE_SECONDS, not on every request
        return _cache["data"] or dict(FALLBACK)

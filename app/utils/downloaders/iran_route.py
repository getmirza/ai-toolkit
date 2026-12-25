"""
Second try through a server inside Iran when a link cannot be fetched.

Source: owner request 2026-12-25. Many Iranian sites (universities, classes)
drop connections from our server abroad. ``IRAN_PROXY_URL`` is a SOCKS tunnel
to a server in Iran; without it nothing here runs. The far end only lets the
tunnel reach public addresses on ports 80 and 443, so a name that resolves
differently there still cannot reach that server's own services.
"""

from __future__ import annotations

import asyncio
import logging
from urllib.parse import urljoin, urlparse

import httpx

from server.config import Settings
from utils.prom import REGISTRY, Counter

from .url_safety import assert_safe_url

logger = logging.getLogger(__name__)

MAX_BYTES = 200 * 1024 * 1024
TOTAL_SECONDS = 300.0
CONNECT_SECONDS = 15.0
MAX_PAGE_BYTES = 5 * 1024 * 1024
# A file is held in memory and passes through a small server: a few at a time.
_SLOTS = asyncio.Semaphore(3)
# Refusals that can depend on where the request comes from.
_RETRY_STATUS = frozenset({403, 451})
# Ours answer from anywhere; do not send our own files through Iran.
_OWN_DOMAINS = ("getmirza.ir", "uln.me")

ATTEMPTS = REGISTRY.register(
    Counter(
        "mirza_toolkit_iran_route_total",
        "Second tries through the Iran route, by what was fetched and how it ended.",
        {"kind": ("file", "webpage"), "outcome": ("ok", "failed", "busy", "login")},
    )
)


class BusyError(httpx.TransportError):
    """Every slot of the route is taken."""


class TooLargeError(httpx.TransportError):
    """The file is larger than what may pass through the Iran server."""


def enabled() -> bool:
    """Return whether an Iran route is configured."""
    return bool(Settings.iran_proxy_url)


def allowed_for(url: str) -> bool:
    """Return whether ``url`` may be tried through the Iran route."""
    host = (urlparse(url).hostname or "").lower()
    return enabled() and not any(
        host == domain or host.endswith(f".{domain}") for domain in _OWN_DOMAINS
    )


def worth_retrying(exc: httpx.HTTPError) -> bool:
    """Network failures and location refusals; a 404 or a login stays as is."""
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code in _RETRY_STATUS
    return isinstance(exc, httpx.TransportError)


async def fetch(
    url: str, *, max_bytes: int = MAX_BYTES, only_type: str = ""
) -> tuple[str, bytes]:
    """
    Return (content type, body) of ``url`` fetched from Iran.

    ``only_type`` must appear in the content type, checked before the body is
    read. When every slot is taken the call fails at once instead of queueing.
    """
    assert_safe_url(url, allow_data=False)
    if _SLOTS.locked():
        raise BusyError("Iran route busy")
    async with (
        _SLOTS,
        asyncio.timeout(TOTAL_SECONDS),
        httpx.AsyncClient(
            proxy=Settings.iran_proxy_url,
            trust_env=False,
            timeout=httpx.Timeout(60.0, connect=CONNECT_SECONDS),
        ) as client,
    ):
        for _ in range(6):
            async with client.stream("GET", url) as response:
                if response.is_redirect and response.headers.get("location"):
                    url = urljoin(url, response.headers["location"])
                    assert_safe_url(url, allow_data=False)
                    continue
                response.raise_for_status()
                content_type = response.headers.get("content-type", "")
                if only_type not in content_type:
                    raise httpx.TransportError("unwanted content type")
                body = bytearray()
                async for chunk in response.aiter_bytes():
                    body += chunk
                    if len(body) > max_bytes:
                        raise TooLargeError("too large for the Iran route")
                return content_type, bytes(body)
    raise httpx.TransportError("too many redirects")


async def try_fetch(
    url: str, kind: str, *, max_bytes: int = MAX_BYTES, only_type: str = ""
) -> tuple[str, bytes] | None:
    """``fetch`` that records the outcome and returns None on any failure."""
    host = urlparse(url).hostname
    try:
        result = await fetch(url, max_bytes=max_bytes, only_type=only_type)
    except Exception as exc:
        outcome = "busy" if isinstance(exc, BusyError) else "failed"
        ATTEMPTS.inc(kind=kind, outcome=outcome)
        logger.warning(
            "iran_route.failed kind=%s host=%s %s", kind, host, type(exc).__name__
        )
        return None
    ATTEMPTS.inc(kind=kind, outcome="ok")
    logger.info("iran_route.ok kind=%s host=%s bytes=%s", kind, host, len(result[1]))
    return result

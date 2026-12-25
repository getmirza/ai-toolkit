"""Download file bytes from web URLs."""

import asyncio
from collections.abc import Awaitable, Callable
from io import BytesIO

import httpx

from . import iran_route
from .gdrive import (
    gdrive_direct_download_url,
    is_gdrive_url,
    parse_confirm_download_form,
    parse_large_file_confirm_token,
    resolve_gdrive_download_url,
)
from .url_safety import assert_safe_url

# Incomplete body / protocol error: stop at attempt 4 (one counter is shared, so earlier 503s use it up). A 503 from Media means the file is still being
# written (2026-12-03: a 41 KB dictation took 5.3 s to store under load; 3 s of waiting failed
# the task): 6 attempts, waits 1+2+4+8+8 = 23 s.
_TRANSIENT_DOWNLOAD_ATTEMPTS = 4
_UNAVAILABLE_ATTEMPTS = 6
_UNAVAILABLE_MAX_WAIT_S = 8


class IncompleteDownloadError(httpx.RemoteProtocolError):
    """Raised when fewer bytes arrive than Content-Length advertises."""

    def __init__(self, response: httpx.Response, body: bytes) -> None:
        """Build a protocol error that mirrors httpx truncation wording."""
        expected_raw = response.headers.get("content-length")
        if expected_raw is not None:
            expected = int(expected_raw)
            message = (
                f"peer closed connection without sending complete message body "
                f"(received {len(body)} bytes, expected {expected})"
            )
        else:
            message = (
                "peer closed connection without sending complete message body "
                f"(received {len(body)} bytes)"
            )
        super().__init__(message)


class DownloadRetriesExhaustedError(httpx.RemoteProtocolError):
    """Raised when transient download retries are exhausted."""

    def __init__(self) -> None:
        """Signal that all retry attempts failed."""
        super().__init__("incomplete download retries exhausted")


async def _response_bytes(response: httpx.Response) -> bytes:
    await response.aread()
    return response.content


# Media storage is eventually consistent after an upload: GET can 404 while
# the object propagates. Production evidence (2026-09-29) showed an object
# still 404ing ~8s after upload, past the previous 1+2+4 = 7s window, so the
# schedule now spans ~91s: nine retries, sleeps 1..16 then capped at 15s.
_404_RETRY_ATTEMPTS = 9
_404_RETRY_MAX_SLEEP_SECONDS = 15.0


async def _fetch_with_404_retries(
    fetch: Callable[[str], Awaitable[httpx.Response]],
    target: str,
) -> httpx.Response:
    response = await fetch(target)
    for attempt in range(_404_RETRY_ATTEMPTS):
        if response.status_code != 404:
            break
        await asyncio.sleep(min(2**attempt, _404_RETRY_MAX_SLEEP_SECONDS))
        response = await fetch(target)
    return response


def _incomplete_body_error(
    response: httpx.Response,
    body: bytes,
) -> IncompleteDownloadError:
    return IncompleteDownloadError(response, body)


async def _download_with_retries(
    fetch: Callable[[str], Awaitable[httpx.Response]],
    download_url: str,
) -> tuple[httpx.Response, bytes]:
    for attempt in range(_UNAVAILABLE_ATTEMPTS):
        response = await _fetch_with_404_retries(fetch, download_url)

        if response.status_code == 503:
            if attempt + 1 >= _UNAVAILABLE_ATTEMPTS:
                response.raise_for_status()
            retry_after = response.headers.get("retry-after")
            hinted = (
                int(retry_after)
                if retry_after and retry_after.isascii() and retry_after.isdigit()
                else 0
            )
            # The hint may lengthen the backoff, never shorten it: Media always
            # sends "1", which would cut the whole window to 5 s.
            wait = min(max(hinted, 2**attempt), _UNAVAILABLE_MAX_WAIT_S)
            await asyncio.sleep(wait)
            continue

        try:
            response.raise_for_status()
            body = await _response_bytes(response)
        except httpx.RemoteProtocolError:
            if attempt + 1 >= _TRANSIENT_DOWNLOAD_ATTEMPTS:
                raise
            await asyncio.sleep(2**attempt)
            continue

        expected_raw = response.headers.get("content-length")
        if expected_raw is not None and len(body) < int(expected_raw):
            if attempt + 1 >= _TRANSIENT_DOWNLOAD_ATTEMPTS:
                raise _incomplete_body_error(response, body)
            await asyncio.sleep(2**attempt)
            continue

        return response, body

    raise DownloadRetriesExhaustedError()


async def _maybe_confirm_gdrive_download(
    client: httpx.AsyncClient,
    *,
    url: str,
    download_url: str,
    response: httpx.Response,
    body: bytes,
) -> bytes:
    if not is_gdrive_url(url):
        return body
    if "text/html" not in response.headers.get("content-type", ""):
        return body

    # Drive's "too large to scan" interstitial. Prefer the current
    # form-based page; fall back to the older confirm=-link format.
    confirm_url = parse_confirm_download_form(response.text)
    if not confirm_url:
        token = parse_large_file_confirm_token(response.text)
        if token:
            file_id = download_url.split("id=", 1)[-1]
            confirm_url = gdrive_direct_download_url(file_id) + f"&confirm={token}"
    if not confirm_url:
        return body

    assert_safe_url(confirm_url)
    confirmed = await client.get(confirm_url)
    confirmed.raise_for_status()
    return await _response_bytes(confirmed)


async def download_bytes(url: str, *, http_timeout: float | None = 120.0) -> BytesIO:
    """
    Download a URL into an in-memory bytes buffer with SSRF protection.

    A network failure or location refusal is tried once more from Iran; if that
    fails too, the first error is the one raised.
    """
    assert_safe_url(url)
    # Drive refuses Iran, so a second try there cannot help.
    second_try = not is_gdrive_url(url) and iran_route.allowed_for(url)
    try:
        return await _download_direct(url, http_timeout, short_connect=second_try)
    except httpx.HTTPError as exc:
        if second_try and iran_route.worth_retrying(exc):
            fetched = await iran_route.try_fetch(url, "file")
            if fetched is not None:
                return BytesIO(fetched[1])
        raise


async def _download_direct(
    url: str, http_timeout: float | None, *, short_connect: bool
) -> BytesIO:
    """Fetch from this server, with the retries our own storage needs."""
    download_url = resolve_gdrive_download_url(url) if is_gdrive_url(url) else url
    assert_safe_url(download_url)

    async with httpx.AsyncClient(
        follow_redirects=False,
        # A silent host should not use the whole timeout before the second try.
        timeout=httpx.Timeout(http_timeout, connect=iran_route.CONNECT_SECONDS)
        if short_connect
        else http_timeout,
    ) as client:
        # Media storage can be eventually consistent immediately after an
        # upload: the object may briefly 404 or return an empty/truncated
        # body while S3 visibility catches up.
        async def fetch(target: str) -> httpx.Response:
            result = await client.get(target)
            # Manually follow redirects so each hop is re-validated.
            redirects = 0
            while result.is_redirect and redirects < 5:
                location = result.headers.get("location")
                if not location:
                    break
                assert_safe_url(location)
                result = await client.get(location)
                redirects += 1
            return result

        response, body = await _download_with_retries(fetch, download_url)
        body = await _maybe_confirm_gdrive_download(
            client,
            url=url,
            download_url=download_url,
            response=response,
            body=body,
        )

    buffer = BytesIO(body)
    buffer.seek(0)
    return buffer

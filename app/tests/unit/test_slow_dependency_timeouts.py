"""
A loaded host must not turn a slow answer into a failure.

Regression (AI-TOOLKIT redis timeouts 185/354/355, saas ReadTimeout 693):
uln runs at several times its CPU count, and a 1 s redis deadline (connect
includes a DNS lookup on the thread pool OCR renders on) or httpx's default
5 s for saas expired although both servers were healthy.
"""

import asyncio

import pytest

from utils import redis_client
from utils.billing import finance


async def _slow_redis(
    reader: asyncio.StreamReader, writer: asyncio.StreamWriter
) -> None:
    """Answer every command with +OK; the reply to GET comes 1.5 s late."""
    while data := await reader.read(4096):
        if b"GET" in data:
            await asyncio.sleep(1.5)
        writer.write(b"+OK\r\n" * data.count(b"*"))
        await writer.drain()
    writer.close()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_redis_reply_after_more_than_a_second_is_still_used() -> None:
    server = await asyncio.start_server(_slow_redis, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    client = redis_client._build_redis_client(f"redis://127.0.0.1:{port}/0?protocol=2")
    assert client is not None
    try:
        assert await client.get("k") == "OK"
    finally:
        await client.aclose()
        server.close()


@pytest.mark.unit
@pytest.mark.asyncio
async def test_saas_calls_wait_longer_than_the_httpx_default() -> None:
    async with finance.get_ufaas_client() as client:
        assert client.timeout.read >= 15

"""Several stt-shenava instances: each job goes to the least busy one."""

import asyncio

import httpx
import pytest
from pytest_httpx import HTTPXMock

from apps.transcribe import free_engine
from server.config import Settings, parse_url_list

A, B, C = "http://stt-a", "http://stt-b", "http://stt-c"
OK = {"text": "سلام", "duration": 3.0, "language": "fa", "model": "m"}


@pytest.fixture(autouse=True)
def fresh_pool() -> None:
    free_engine.reset_pool()
    yield
    free_engine.reset_pool()


@pytest.fixture
def three(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(Settings, "free_stt_base_urls", [A, B, C])
    monkeypatch.setattr(Settings, "free_stt_base_url", A)


def _hosts(httpx_mock: HTTPXMock) -> list[str]:
    return [r.url.host for r in httpx_mock.get_requests()]


def test_url_list_setting_parses_and_falls_back() -> None:
    assert parse_url_list(" http://a/ , ,http://b ", None) == ["http://a", "http://b"]
    assert parse_url_list(None, "http://one/") == ["http://one"]
    assert parse_url_list("", None) == []


async def test_only_the_old_single_url_behaves_as_before(
    monkeypatch: pytest.MonkeyPatch, httpx_mock: HTTPXMock
) -> None:
    monkeypatch.setattr(Settings, "free_stt_base_urls", [])
    monkeypatch.setattr(Settings, "free_stt_base_url", "http://stt/")
    httpx_mock.add_response(url="http://stt/audio/transcriptions", json=OK)

    engine = free_engine.get_engine()
    result = await engine.transcribe_result(b"RIFF")

    assert engine.base_url == "http://stt"
    assert result.text == "سلام"
    assert _hosts(httpx_mock) == ["stt"]


def test_a_single_url_set_alone_wins_over_a_stale_list(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The env gives a list, but code (or a test) points the switch elsewhere.
    monkeypatch.setattr(Settings, "free_stt_base_urls", [A, B])
    monkeypatch.setattr(Settings, "free_stt_base_url", "http://other/")
    assert free_engine.get_engine().base_urls == ["http://other"]

    monkeypatch.setattr(Settings, "free_stt_base_url", None)
    assert free_engine.in_flight() == {}


async def test_connect_timeout_is_short_and_retried(
    three: None, httpx_mock: HTTPXMock
) -> None:
    seen: list[httpx.Request] = []

    def hang(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        message = "no answer"
        raise httpx.ConnectTimeout(message, request=request)

    httpx_mock.add_callback(hang, url=f"{A}/audio/transcriptions")
    httpx_mock.add_response(url=f"{B}/audio/transcriptions", json=OK)

    result = await free_engine.get_engine().transcribe_result(b"x")

    assert result.text == "سلام"
    assert (
        seen[0].extensions["timeout"]["connect"] == free_engine.CONNECT_TIMEOUT_SECONDS
    )
    assert (
        seen[0].extensions["timeout"]["read"]
        == Settings.free_fallback_job_timeout_seconds
    )


async def test_after_a_failure_the_never_failed_instance_is_preferred(
    three: None, httpx_mock: HTTPXMock, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A and B failed; their marks expired. With equal load, C (never failed) goes first.
    monkeypatch.setattr(free_engine, "_down_until", {A: 1.0, B: 2.0})
    httpx_mock.add_response(url=f"{C}/audio/transcriptions", json=OK)

    await free_engine.get_engine().transcribe_result(b"x")
    assert _hosts(httpx_mock) == ["stt-c"]


async def test_picks_the_least_busy_instance(
    three: None, httpx_mock: HTTPXMock
) -> None:
    release = asyncio.Event()
    arrived = asyncio.Queue()
    started: list[str] = []

    async def slow(request: httpx.Request) -> httpx.Response:
        started.append(request.url.host)
        arrived.put_nowait(request.url.host)
        await release.wait()
        return httpx.Response(200, json=OK)

    httpx_mock.add_callback(slow, is_reusable=True)
    engine = free_engine.get_engine()

    first = asyncio.create_task(engine.transcribe_result(b"1"))
    await asyncio.wait_for(arrived.get(), 5)  # the first job is in flight
    second = asyncio.create_task(free_engine.get_engine().transcribe_result(b"2"))
    await asyncio.wait_for(arrived.get(), 5)
    release.set()
    await asyncio.gather(first, second)

    # Tie at the start goes to the first in the list; the next to a free one.
    assert started == ["stt-a", "stt-b"]
    assert free_engine.in_flight() == {A: 0, B: 0, C: 0}


async def test_counter_is_released_when_the_call_fails(
    three: None, httpx_mock: HTTPXMock
) -> None:
    httpx_mock.add_response(url=f"{A}/audio/transcriptions", status_code=500)

    with pytest.raises(httpx.HTTPStatusError):
        await free_engine.get_engine().transcribe_result(b"x")

    assert free_engine.in_flight() == {A: 0, B: 0, C: 0}


async def test_unreachable_instance_is_skipped_and_the_job_retried(
    three: None, httpx_mock: HTTPXMock
) -> None:
    httpx_mock.add_exception(
        httpx.ConnectError("refused"), url=f"{A}/audio/transcriptions"
    )
    httpx_mock.add_response(url=f"{B}/audio/transcriptions", json=OK, is_reusable=True)

    result = await free_engine.get_engine().transcribe_result(b"x")
    assert result.text == "سلام"
    assert _hosts(httpx_mock) == ["stt-a", "stt-b"]

    # A stays out of the rotation for a while: the next job goes to B at once.
    await free_engine.get_engine().transcribe_result(b"y")
    assert _hosts(httpx_mock) == ["stt-a", "stt-b", "stt-b"]
    assert free_engine.in_flight() == {A: 0, B: 0, C: 0}


async def test_job_dropped_by_a_dying_instance_is_retried(
    three: None, httpx_mock: HTTPXMock
) -> None:
    httpx_mock.add_exception(
        httpx.RemoteProtocolError("server disconnected"),
        url=f"{A}/audio/transcriptions",
    )
    httpx_mock.add_response(url=f"{B}/audio/transcriptions", json=OK)

    result = await free_engine.get_engine().transcribe_result(b"x")
    assert result.text == "سلام"
    assert _hosts(httpx_mock) == ["stt-a", "stt-b"]


async def test_read_timeout_is_not_retried(three: None, httpx_mock: HTTPXMock) -> None:
    # The job may still be running there; a second copy would double the load.
    httpx_mock.add_exception(httpx.ReadTimeout("slow"), url=f"{A}/audio/transcriptions")

    with pytest.raises(httpx.ReadTimeout):
        await free_engine.get_engine().transcribe_result(b"x")
    assert _hosts(httpx_mock) == ["stt-a"]


async def test_single_instance_is_not_retried(
    monkeypatch: pytest.MonkeyPatch, httpx_mock: HTTPXMock
) -> None:
    monkeypatch.setattr(Settings, "free_stt_base_urls", [A])
    monkeypatch.setattr(Settings, "free_stt_base_url", A)
    httpx_mock.add_exception(
        httpx.ConnectError("refused"), url=f"{A}/audio/transcriptions"
    )

    with pytest.raises(httpx.ConnectError):
        await free_engine.get_engine().transcribe_result(b"x")
    assert _hosts(httpx_mock) == ["stt-a"]


async def test_retry_happens_only_once(three: None, httpx_mock: HTTPXMock) -> None:
    for url in (A, B):
        httpx_mock.add_exception(
            httpx.ConnectError("refused"), url=f"{url}/audio/transcriptions"
        )

    with pytest.raises(httpx.ConnectError):
        await free_engine.get_engine().transcribe_result(b"x")
    assert _hosts(httpx_mock) == ["stt-a", "stt-b"]


async def test_unsupported_language_is_not_retried(
    three: None, httpx_mock: HTTPXMock
) -> None:
    httpx_mock.add_response(
        url=f"{A}/audio/transcriptions",
        status_code=422,
        json={
            "detail": {"code": "unsupported_language", "language": "ar", "seconds": 40}
        },
    )

    with pytest.raises(free_engine.UnsupportedLanguageError) as caught:
        await free_engine.get_engine().transcribe_result(b"x")

    assert (caught.value.language, caught.value.seconds) == ("ar", 40.0)
    assert _hosts(httpx_mock) == ["stt-a"]


async def test_all_instances_down_still_tries_one(
    three: None, httpx_mock: HTTPXMock
) -> None:
    for url in (A, B, C):
        free_engine.mark_unavailable(url)
    httpx_mock.add_response(url=f"{A}/audio/transcriptions", json=OK)

    result = await free_engine.get_engine().transcribe_result(b"x")
    assert result.text == "سلام"

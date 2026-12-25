"""The second try through the Iran route for links our server cannot fetch."""

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest
from fastapi_mongo_base.tasks import TaskStatusEnum

from apps.webpage.models import WebpageTask
from apps.webpage.services import process_webpage
from server.config import Settings
from utils.downloaders import iran_route, web

URL = "https://example.ir/file.pdf"
PAGE = ("<html><title>درس</title><body><nav>منو</nav><p>"
        + "متن جلسه‌ی آزمایشی. " * 30 + "</p></body></html>").encode()
LOGIN = b'<html><body>Login <input type="password"></body></html>'


def _status(code: int) -> httpx.HTTPStatusError:
    response = httpx.Response(code, request=httpx.Request("GET", URL))
    return httpx.HTTPStatusError("x", request=response.request, response=response)


@pytest.fixture
def route(monkeypatch):
    monkeypatch.setattr(Settings, "iran_proxy_url", "socks5://tunnel:1080")
    monkeypatch.setattr(web, "assert_safe_url", lambda *a, **k: None)


@pytest.mark.unit
class TestPolicy:
    def test_only_network_failures_and_location_refusals(self) -> None:
        assert iran_route.worth_retrying(httpx.ConnectTimeout("t"))
        assert iran_route.worth_retrying(_status(403))
        assert iran_route.worth_retrying(_status(451))
        assert not iran_route.worth_retrying(_status(404))
        assert not iran_route.worth_retrying(_status(401))

    def test_off_without_a_proxy_and_never_for_our_own_files(self, monkeypatch) -> None:
        monkeypatch.setattr(Settings, "iran_proxy_url", None)
        assert not iran_route.allowed_for(URL)
        monkeypatch.setattr(Settings, "iran_proxy_url", "socks5://tunnel:1080")
        assert iran_route.allowed_for(URL)
        assert not iran_route.allowed_for("https://media.getmirza.ir/a")
        assert not iran_route.allowed_for("https://mirza.uln.me/a")

    async def test_a_private_address_is_refused(self, monkeypatch) -> None:
        monkeypatch.setattr(Settings, "iran_proxy_url", "socks5://tunnel:1080")
        with pytest.raises(Exception, match=r"rivate|locked"):
            await iran_route.fetch("http://127.0.0.1/")


@pytest.mark.unit
class TestLimits:
    @pytest.fixture
    def server(self, route, monkeypatch):
        monkeypatch.setattr(iran_route, "assert_safe_url", lambda *a, **k: None)
        transport = httpx.MockTransport(
            lambda _: httpx.Response(
                200, headers={"content-type": "video/mp4"}, content=b"x" * 100
            )
        )
        real = httpx.AsyncClient
        monkeypatch.setattr(
            iran_route.httpx,
            "AsyncClient",
            lambda **_: real(transport=transport),
        )

    async def test_size_and_type_are_bounded(self, server) -> None:
        assert (await iran_route.fetch(URL))[1] == b"x" * 100
        with pytest.raises(iran_route.TooLargeError):
            await iran_route.fetch(URL, max_bytes=10)
        with pytest.raises(httpx.TransportError, match="content type"):
            await iran_route.fetch(URL, only_type="html")

    async def test_a_full_route_fails_at_once(self, server, monkeypatch) -> None:
        monkeypatch.setattr(iran_route, "_SLOTS", asyncio.Semaphore(0))
        with pytest.raises(httpx.TransportError, match="busy"):
            await iran_route.fetch(URL)


@pytest.mark.unit
class TestFileDownload:
    async def test_a_timeout_is_fetched_through_iran(self, route) -> None:
        with (
            patch.object(httpx.AsyncClient, "get",
                         AsyncMock(side_effect=httpx.ConnectTimeout("t"))),
            patch.object(iran_route, "fetch",
                         AsyncMock(return_value=("application/pdf", b"%PDF"))),
        ):
            assert (await web.download_bytes(URL)).read() == b"%PDF"

    async def test_when_both_fail_the_first_error_stays(self, route) -> None:
        with (
            patch.object(httpx.AsyncClient, "get",
                         AsyncMock(side_effect=httpx.ConnectTimeout("direct"))),
            patch.object(iran_route, "fetch",
                         AsyncMock(side_effect=httpx.ConnectError("iran"))),
            pytest.raises(httpx.ConnectTimeout, match="direct"),
        ):
            await web.download_bytes(URL)


@pytest.mark.unit
class TestWebpage:
    @pytest.fixture(autouse=True)
    def _billing(self, route):
        with (
            patch("apps.webpage.services.finance.check_quota",
                  AsyncMock(return_value=100)),
            patch("apps.webpage.services.finance.meter_cost",
                  AsyncMock(return_value=SimpleNamespace(amount=1.2, uid="u"))),
        ):
            yield

    async def _run(self, page: bytes | None):
        task = MagicMock(spec=WebpageTask)
        task.url, task.uid = "https://example.ir/lesson", "w1"
        task.user_id, task.workspace_id = "u1", None
        task.save_report = AsyncMock()
        answer = AsyncMock(return_value=("text/html", page)) if page else AsyncMock(
            side_effect=httpx.ConnectError("x"))
        with (
            patch.object(httpx.AsyncClient, "get",
                         AsyncMock(side_effect=_status(422))),
            patch.object(iran_route, "fetch", answer),
        ):
            return await process_webpage(task)

    async def test_the_page_is_read_from_iran_when_the_reader_fails(self) -> None:
        task = await self._run(PAGE)
        assert task.task_status == TaskStatusEnum.completed
        assert "متن جلسه‌ی آزمایشی" in task.result and "منو" not in task.result
        assert task.result.startswith("Title: درس")
        assert task.provider_meta["provider"] == "iran-route"

    async def test_a_login_page_is_not_given_as_the_content(self) -> None:
        task = await self._run(LOGIN)
        assert task.task_status == TaskStatusEnum.error
        assert task.result == "link_login_required"

    @pytest.mark.parametrize(
        "page",
        [
            # A public article with a login pop-up in the header.
            "<header><div class='modal'><input type='password'></div></header>"
            "<p>" + "متن عمومی. " * 40 + "</p>",
            # ASP.NET: the whole page is one form, with a login box in it.
            "<form id='aspnetForm'><input type='password'><p>"
            + "متن عمومی. " * 300
            + "</p></form>",
        ],
    )
    async def test_a_public_page_with_a_login_box_is_read(self, page) -> None:
        task = await self._run(page.encode())
        assert task.task_status == TaskStatusEnum.completed
        assert "متن عمومی" in task.result

    async def test_an_unreachable_page_keeps_the_reader_error(self) -> None:
        task = await self._run(None)
        assert task.result == "Jina Reader error: 422"

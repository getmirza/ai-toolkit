"""Webpage extraction services: Jina Reader, then the Iran route."""

import asyncio
import logging
import re
from urllib.parse import urlparse

import httpx
from bs4 import BeautifulSoup
from fastapi_mongo_base.tasks import TaskStatusEnum

from utils.billing import finance
from utils.downloaders import iran_route

from .models import WebpageTask

logger = logging.getLogger(__name__)

JINA_READER_BASE = "https://r.jina.ai/"
_TITLE_RE = re.compile(r"^Title:\s*(.+?)\s*$", re.MULTILINE | re.IGNORECASE)


def _page_title(content: str, url: str) -> str:
    """Return Jina's page title, with a stable URL-derived fallback."""
    match = _TITLE_RE.search(content)
    if match and (title := match.group(1).strip()):
        return title
    parsed = urlparse(url)
    path_name = parsed.path.rstrip("/").rsplit("/", 1)[-1]
    return path_name.replace("-", " ").replace("_", " ").strip() or parsed.netloc


# Less text than this is an empty shell or an error page, not the content.
_MIN_PAGE_CHARS = 200
# A password box on a page shorter than this is a login wall, not an article.
_LOGIN_PAGE_CHARS = 2000


# Task error code the bot turns into "this link asks you to sign in".
LOGIN_REQUIRED_CODE = "link_login_required"


class LoginWallError(Exception):
    """The link leads to a sign-in page, not to content."""


def _readable_text(body: bytes) -> str | None:
    """Title and visible text of an HTML page; None for an empty shell."""
    soup = BeautifulSoup(body, "html.parser")
    title = soup.title.get_text(strip=True) if soup.title else ""
    # Side login boxes and pop-ups sit on public pages too; drop them first.
    # Forms stay: ASP.NET sites wrap the whole page in one.
    for tag in soup(["script", "style", "noscript", "template", "nav", "footer",
                     "header", "aside", "head"]):  # fmt: skip
        tag.decompose()
    for popup in soup.select("[class*=modal], [role=dialog]"):
        popup.decompose()
    asks_password = soup.find("input", {"type": "password"}) is not None
    lines = (line.strip() for line in soup.get_text("\n").splitlines())
    text = "\n".join(line for line in lines if line)
    if asks_password and len(text) < _LOGIN_PAGE_CHARS:
        iran_route.ATTEMPTS.inc(kind="webpage", outcome="login")
        raise LoginWallError
    if len(text) < _MIN_PAGE_CHARS:
        return None
    return f"Title: {title}\n\n{text}" if title else text


async def _read_from_iran(url: str) -> str | None:
    """Read the page ourselves from Iran, when the reader service cannot."""
    if not iran_route.allowed_for(url):
        return None
    fetched = await iran_route.try_fetch(
        url, "webpage", max_bytes=iran_route.MAX_PAGE_BYTES, only_type="html"
    )
    if fetched is None:
        return None
    # Parsing a large page takes seconds; keep it off the event loop.
    try:
        return await asyncio.to_thread(_readable_text, fetched[1])
    except LoginWallError:
        raise
    except Exception:
        # Hostile markup (very deep nesting) must not leave the task unfinished.
        logger.warning("iran_route.unreadable_page", exc_info=True)
        iran_route.ATTEMPTS.inc(kind="webpage", outcome="failed")
        return None


async def _read_page(url: str) -> tuple[str | None, str, str]:
    """Return (content, provider, error); content is None when both ways fail."""
    reader_url = f"{JINA_READER_BASE}{url}"
    retry = True
    try:
        async with httpx.AsyncClient(timeout=60, follow_redirects=True) as client:
            response = await client.get(reader_url)
            response.raise_for_status()
            content = response.text
    except httpx.HTTPStatusError as exc:
        error = f"Jina Reader error: {exc.response.status_code}"
        retry = exc.response.status_code != 404
    except httpx.RequestError as exc:
        error = f"Request failed: {exc}"
    else:
        if content.strip():
            return content, "jina-reader", ""
        error = "No content extracted from webpage"
    if retry:
        try:
            if content := await _read_from_iran(url):
                return content, "iran-route", ""
        except LoginWallError:
            return None, "", LOGIN_REQUIRED_CODE
    return None, "", error


async def process_webpage(task: WebpageTask) -> WebpageTask:
    """Fetch readable page content and save the result."""
    amount = finance.estimate_fixed_cost("webpage", "per_request")
    quota = await finance.check_quota(
        task.user_id,
        amount,
        raise_exception=False,
        workspace_id=task.workspace_id,
    )
    if quota < amount:
        task.task_status = TaskStatusEnum.error
        await task.save_report("insufficient_quota")
        return task

    content, provider, error = await _read_page(task.url)
    if content is None:
        task.task_status = TaskStatusEnum.error
        task.result = error
        await task.save_report(task.result)
        return task

    task.task_status = TaskStatusEnum.completed
    task.result = content
    usage = None
    try:
        usage = await finance.meter_cost(
            task.user_id,
            amount,
            meta_data={
                "service": "webpage",
                "provider": provider,
                "task_uid": task.uid,
            },
            workspace_id=task.workspace_id,
        )
    except Exception:
        logger.exception("Failed to meter webpage usage for task %s", task.uid)
    task.usage_amount = float(usage.amount) if usage else amount
    task.usage_id = usage.uid if usage else None
    task.provider_meta = {
        "provider": provider,
        "url": task.url,
        "title": _page_title(content, task.url),
        "usage": {"amount": amount},
    }
    await task.save_report("Task processed successfully")
    return task

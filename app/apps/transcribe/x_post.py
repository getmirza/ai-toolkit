"""Read public X/Twitter post text and articles as Markdown."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from urllib.parse import urlparse

import httpx

logger = logging.getLogger(__name__)

# FxTwitter exposes public posts (including long-form X Articles) as JSON
# without login. X itself only serves a JS shell, and Jina Reader is
# rate-blocked for x.com (verified 2026-10-05: 403 AbuseAlleviationError).
FXTWITTER_API_BASE = "https://api.fxtwitter.com/status/"
_HEADINGS = {
    "header-one": "## ",
    "header-two": "### ",
    "header-three": "#### ",
}
_LIST_ITEMS = {"unordered-list-item": "- ", "ordered-list-item": "1. "}


class XPostUnavailableError(RuntimeError):
    """Raised when a public X post cannot be read."""


@dataclass(frozen=True, slots=True)
class XPost:
    """Readable X post content."""

    title: str
    markdown: str
    has_video: bool


def x_status_id(url: str) -> str | None:
    """Return the numeric status id from an X/Twitter status URL."""
    parts = urlparse(url.strip()).path.strip("/").split("/")
    if len(parts) >= 3 and parts[1] == "status" and parts[2].isdigit():
        return parts[2]
    return None


def _apply_bold(text: str, styles: list[dict]) -> str:
    """Wrap Bold inline ranges in ``**`` (other styles are dropped)."""
    ranges = sorted(
        (
            (int(item.get("offset", 0)), int(item.get("length", 0)))
            for item in styles
            if item.get("style") == "Bold" and int(item.get("length", 0)) > 0
        ),
        reverse=True,
    )
    for offset, length in ranges:
        end = offset + length
        inner = text[offset:end]
        if not inner.strip():
            continue
        text = f"{text[:offset]}**{inner}**{text[end:]}"
    return text


def _entity_map(content: dict) -> dict[str, dict]:
    raw = content.get("entityMap") or []
    if isinstance(raw, dict):
        return {str(key): value for key, value in raw.items()}
    return {
        str(item.get("key")): item.get("value") or {}
        for item in raw
        if isinstance(item, dict)
    }


def _atomic_markdown(block: dict, entities: dict[str, dict]) -> str | None:
    """Render an atomic block: embedded Markdown or a divider; drop images."""
    for entity_range in block.get("entityRanges") or []:
        entity = entities.get(str(entity_range.get("key"))) or {}
        kind = entity.get("type")
        if kind == "MARKDOWN":
            value = (entity.get("data") or {}).get("markdown")
            return value.strip() if isinstance(value, str) and value.strip() else None
        if kind == "DIVIDER":
            return "---"
    return None


def article_markdown(article: dict) -> str:
    """Convert an X Article (Draft.js blocks) to Markdown."""
    content = article.get("content") or {}
    entities = _entity_map(content)
    lines: list[str] = []
    title = str(article.get("title") or "").strip()
    if title:
        lines.append(f"# {title}")
    for block in content.get("blocks") or []:
        kind = block.get("type") or "unstyled"
        if kind == "atomic":
            rendered = _atomic_markdown(block, entities)
            if rendered:
                lines.append(rendered)
            continue
        text = str(block.get("text") or "")
        if not text.strip():
            continue
        text = _apply_bold(text, block.get("inlineStyleRanges") or [])
        if kind in _HEADINGS:
            lines.append(f"{_HEADINGS[kind]}{text.strip()}")
        elif kind in _LIST_ITEMS:
            lines.append(f"{_LIST_ITEMS[kind]}{text.strip()}")
        elif kind == "blockquote":
            lines.append(f"> {text.strip()}")
        elif kind == "code-block":
            lines.append(f"```\n{text}\n```")
        else:
            lines.append(text.strip())
    return "\n\n".join(lines).strip()


def _short_title(text: str, max_words: int = 8) -> str:
    first_line = next((line for line in text.splitlines() if line.strip()), "")
    words = [word for word in first_line.split() if not word.startswith("http")]
    return " ".join(words[:max_words]).strip()


def post_from_payload(tweet: dict) -> XPost:
    """Build readable Markdown from an FxTwitter ``tweet`` object."""
    author = tweet.get("author") or {}
    byline = f"{author.get('name') or ''} (@{author.get('screen_name') or ''})"
    url = str(tweet.get("url") or "")
    media = (tweet.get("media") or {}).get("all") or []
    has_video = any(item.get("type") in {"video", "gif"} for item in media)

    article = tweet.get("article")
    if isinstance(article, dict) and article.get("content"):
        body = article_markdown(article)
        title = str(article.get("title") or "").strip()
    else:
        text = str(tweet.get("text") or "").strip()
        body = text
        title = _short_title(text)
        quote = tweet.get("quote")
        if isinstance(quote, dict) and quote.get("text"):
            quote_author = (quote.get("author") or {}).get("screen_name") or ""
            quoted = "\n".join(
                f"> {line}" for line in str(quote["text"]).strip().splitlines()
            )
            body = f"{body}\n\n> @{quote_author}:\n{quoted}".strip()

    if not body:
        raise XPostUnavailableError("empty_post")
    source = f"\n\n---\n\n{byline.strip()} — {url}" if url else ""
    return XPost(
        title=title or f"X post by @{author.get('screen_name') or 'unknown'}",
        markdown=f"{body}{source}",
        has_video=has_video,
    )


async def fetch_x_post(url: str) -> XPost:
    """Fetch a public X post (text, thread head, or Article) as Markdown."""
    status_id = x_status_id(url)
    if status_id is None:
        raise XPostUnavailableError("unsupported_url")
    try:
        async with httpx.AsyncClient(timeout=30, follow_redirects=True) as client:
            response = await client.get(
                f"{FXTWITTER_API_BASE}{status_id}",
                headers={"User-Agent": "MirzaBot/1.0 (+https://getmirza.ir)"},
            )
            response.raise_for_status()
            payload = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        raise XPostUnavailableError(f"fetch_failed:{exc}") from exc
    tweet = payload.get("tweet") if isinstance(payload, dict) else None
    if not isinstance(tweet, dict):
        raise XPostUnavailableError("post_not_found")
    return post_from_payload(tweet)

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
MAX_X_POST_PHOTOS = 4
_KNOWN_MEDIA_TYPES = frozenset({"photo", "video", "gif"})
_NO_TEXT_MARKERS = (
    "no text in the provided image",
    "no visible text",
    "no text found",
    "there is no text",
)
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
    photo_urls: tuple[str, ...] = ()
    photo_alts: tuple[str, ...] = ()
    dropped_media_types: tuple[str, ...] = ()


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


def _collect_media_photos(
    media_obj: object,
    seen: set[str],
    photos: list[tuple[str, str]],
    dropped_types: list[str],
) -> None:
    """Collect deduplicated photo URLs and alt texts from an FxTwitter media object."""
    if not isinstance(media_obj, dict):
        return
    for key in ("photos", "all"):
        items = media_obj.get(key)
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            item_type = str(item.get("type") or "").strip().lower()
            if item_type and item_type not in _KNOWN_MEDIA_TYPES:
                if item_type not in dropped_types:
                    dropped_types.append(item_type)
                continue
            if item_type != "photo" and key != "photos":
                continue
            url = str(item.get("url") or "").strip()
            if not url.startswith("https://") or url in seen:
                continue
            if len(photos) >= MAX_X_POST_PHOTOS:
                break
            seen.add(url)
            alt = str(item.get("altText") or item.get("alt_text") or "").strip()
            photos.append((url, alt))


def _collect_article_photos(
    article: object,
    seen: set[str],
    photos: list[tuple[str, str]],
) -> None:
    """Collect cover/embedded photo URLs from an FxTwitter X Article."""
    if not isinstance(article, dict):
        return
    candidates: list[dict] = []
    cover = article.get("cover_media")
    if isinstance(cover, dict):
        candidates.append(cover)
    entities = article.get("media_entities")
    if isinstance(entities, list):
        candidates.extend(item for item in entities if isinstance(item, dict))
    for item in candidates:
        if len(photos) >= MAX_X_POST_PHOTOS:
            break
        info = item.get("media_info") if isinstance(item.get("media_info"), dict) else {}
        url = str(
            info.get("original_img_url")
            or item.get("media_url_https")
            or item.get("url")
            or ""
        ).strip()
        if not url.startswith("https://") or url in seen:
            continue
        seen.add(url)
        photos.append((url, ""))


def _quote_markdown(quote: dict) -> str:
    """Render a quoted tweet or quoted X Article as Markdown."""
    quote_article = quote.get("article")
    if isinstance(quote_article, dict):
        if quote_article.get("content"):
            rendered = article_markdown(quote_article)
            if rendered:
                return rendered
        title = str(quote_article.get("title") or "").strip()
        preview = str(quote_article.get("preview_text") or "").strip()
        if title or preview:
            parts = [f"### {title}" if title else "", preview]
            return "\n\n".join(part for part in parts if part)
    return str(quote.get("text") or "").strip()


def _meaningful_ocr_text(text: str) -> str:
    """Drop empty or VLM boilerplate 'no text in image' answers."""
    cleaned = text.strip()
    if not cleaned:
        return ""
    lowered = cleaned.lower()
    if any(marker in lowered for marker in _NO_TEXT_MARKERS):
        return ""
    return cleaned


def with_photo_sections(
    post: XPost, photo_extractions: list[tuple[str, str, str]]
) -> str:
    """Insert OCR text and links for tweet photos before the byline footer."""
    if not photo_extractions:
        return post.markdown
    blocks: list[str] = []
    multiple = len(photo_extractions) > 1
    for idx, (url, alt_text, ocr_text) in enumerate(photo_extractions, start=1):
        label = f"تصویر {idx}" if multiple else "تصویر"
        extracted = _meaningful_ocr_text(ocr_text)
        if extracted:
            blocks.append(f"### متن {label}\n\n{extracted}\n\n[مشاهده {label}]({url})")
        elif alt_text.strip():
            blocks.append(
                f"### توضیح {label}\n\n{alt_text.strip()}\n\n[مشاهده {label}]({url})"
            )
        else:
            blocks.append(f"[{label} پیوست]({url})")
    photo_md = "\n\n".join(blocks)
    if "\n\n---\n\n" in post.markdown:
        head, footer = post.markdown.rsplit("\n\n---\n\n", 1)
        head = head.strip()
        combined = f"{head}\n\n{photo_md}" if head else photo_md
        return f"{combined}\n\n---\n\n{footer}"
    return f"{post.markdown.strip()}\n\n{photo_md}".strip()


def post_from_payload(tweet: dict) -> XPost:
    """Build readable Markdown from an FxTwitter ``tweet`` object."""
    author = tweet.get("author") or {}
    byline = f"{author.get('name') or ''} (@{author.get('screen_name') or ''})"
    url = str(tweet.get("url") or "")
    media_obj = tweet.get("media") or {}
    media = (media_obj.get("all") or []) if isinstance(media_obj, dict) else []
    has_video = any(
        isinstance(item, dict) and item.get("type") in {"video", "gif"}
        for item in media
    )

    seen_photos: set[str] = set()
    photos: list[tuple[str, str]] = []
    dropped_types: list[str] = []
    _collect_media_photos(media_obj, seen_photos, photos, dropped_types)

    article = tweet.get("article")
    if isinstance(article, dict) and article.get("content"):
        body = article_markdown(article)
        title = str(article.get("title") or "").strip()
        _collect_article_photos(article, seen_photos, photos)
    else:
        text = str(tweet.get("text") or "").strip()
        body = text
        title = _short_title(text)
        quote = tweet.get("quote")
        if isinstance(quote, dict):
            _collect_media_photos(
                quote.get("media"), seen_photos, photos, dropped_types
            )
            quote_body = _quote_markdown(quote)
            if quote_body:
                quote_author = (quote.get("author") or {}).get("screen_name") or ""
                quoted = "\n".join(f"> {line}" for line in quote_body.splitlines())
                body = f"{body}\n\n> @{quote_author}:\n{quoted}".strip()

    if not body and not photos:
        raise XPostUnavailableError("empty_post")
    source = f"\n\n---\n\n{byline.strip()} — {url}" if url else ""
    markdown = f"{body}{source}" if body else source.lstrip("\n")
    return XPost(
        title=title or f"X post by @{author.get('screen_name') or 'unknown'}",
        markdown=markdown,
        has_video=has_video,
        photo_urls=tuple(photo_url for photo_url, _ in photos),
        photo_alts=tuple(alt for _, alt in photos),
        dropped_media_types=tuple(dropped_types),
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

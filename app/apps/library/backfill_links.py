"""Validated messenger-link input for the library backfill."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, Field, TypeAdapter, field_validator, model_validator

from .schemas import LINK_URL_MAX_CHARS, ClientRef, ForwardFrom

LinkKey = tuple[str, str, str, str]
_UNSAFE = re.compile(r"[^A-Za-z0-9._-]")
BOT_PART_MAX = 24  # same cut as mirza-bot, so both sides make the same ref


class ConflictingLinkRowsError(ValueError):
    """Two export rows identify one message but disagree about its source."""


def bot_part(bot_name: object) -> str:
    """Make a bot name safe for a reference (same rule as mirza-bot)."""
    return _UNSAFE.sub("_", str(bot_name or ""))[:BOT_PART_MAX]


def url_hash(url: str) -> str:
    """Short stable id of one link (same rule as mirza-bot)."""
    return hashlib.sha1(url.encode(), usedforsecurity=False).hexdigest()[:8]  # noqa: S324


class BackfillLink(BaseModel):
    """One exported inbound messenger message containing a public link."""

    platform: Literal["telegram", "bale"]
    bot_name: str = Field(min_length=1)
    chat_id: str = Field(min_length=1)
    message_id: str = Field(min_length=1)
    url: str = Field(max_length=LINK_URL_MAX_CHARS)
    forward_from: ForwardFrom | None = None

    @field_validator("chat_id", "message_id", mode="before")
    @classmethod
    def stringify_id(cls, value: object) -> str:
        """Normalize numeric messenger ids to their stored string form."""
        return str(value)

    @field_validator("url")
    @classmethod
    def http_url(cls, value: str) -> str:
        """Accept only bounded public HTTP(S) addresses."""
        try:
            parsed = urlsplit(value)
        except ValueError as error:
            msg = "url must be an http or https address"
            raise ValueError(msg) from error
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            msg = "url must be an http or https address"
            raise ValueError(msg)
        return value

    @model_validator(mode="after")
    def valid_client_ref(self) -> BackfillLink:
        """Ensure the derived stable reference fits the library contract."""
        TypeAdapter(ClientRef).validate_python(self.client_ref)
        return self

    @property
    def key(self) -> LinkKey:
        """Identity of the message, shared by exported logs and task metadata."""
        return self.platform, bot_part(self.bot_name), self.chat_id, self.message_id

    @property
    def client_ref(self) -> str:
        """
        Stable library reference of this link, as mirza-bot makes it.

        ``platform:bot:chat:message:hash-of-url``: one message can hold several
        links, and each is its own source.
        """
        return ":".join((*self.key, url_hash(self.url)))


type LinkInput = BackfillLink | Mapping[str, object]


def parse_links(
    rows: Sequence[LinkInput] | None,
) -> dict[LinkKey, list[BackfillLink]]:
    """Validate and index rows by message; reject conflicting duplicates."""
    indexed: dict[LinkKey, list[BackfillLink]] = {}
    for raw in rows or ():
        row = raw if isinstance(raw, BackfillLink) else BackfillLink.model_validate(raw)
        bucket = indexed.setdefault(row.key, [])
        same = next((old for old in bucket if old.url == row.url), None)
        if same is not None:
            if same != row:
                msg = f"conflicting link rows for {row.client_ref}"
                raise ConflictingLinkRowsError(msg)
            continue
        bucket.append(row)
    return indexed


def load_links(path: Path) -> list[BackfillLink]:
    """Read and validate a JSON array exported by mirza-bot."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        msg = "links file must contain a JSON array"
        raise TypeError(msg)
    return [row for bucket in parse_links(raw).values() for row in bucket]


def task_link(
    meta: object,
    indexed: Mapping[LinkKey, Sequence[BackfillLink]],
    task_url: object = None,
) -> BackfillLink | None:
    """
    Match a bot link task to the inbound text message it replied to.

    Only tasks of ``content_type == "url"`` match: a voice or video whose
    caption holds a link is not a link. When the message holds several links,
    the one the task used wins (its ``source_url``, else ``task_url``); if the
    task does not say, the first link of the message is taken.
    """
    if not isinstance(meta, dict) or meta.get("source") != "mirza-bot":
        return None
    if meta.get("content_type") != "url":
        return None
    values = (
        meta.get("platform"),
        meta.get("bot_name"),
        meta.get("chat_id"),
        meta.get("reply_to_message_id"),
    )
    if any(value is None or not str(value) for value in values):
        return None
    key = (str(values[0]), bot_part(values[1]), str(values[2]), str(values[3]))
    candidates = indexed.get(key)
    if not candidates:
        return None
    used = {meta.get("source_url"), task_url} - {None, ""}
    return next((row for row in candidates if row.url in used), candidates[0])

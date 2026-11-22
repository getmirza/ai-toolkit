"""Validated messenger-link input for the library backfill."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Literal
from urllib.parse import urlsplit

from pydantic import BaseModel, Field, TypeAdapter, field_validator, model_validator

from .schemas import LINK_URL_MAX_CHARS, ClientRef, ForwardFrom

LinkKey = tuple[str, str, str]


class ConflictingLinkRowsError(ValueError):
    """Two export rows identify one message but disagree about its source."""


class BackfillLink(BaseModel):
    """One exported inbound messenger message containing a public link."""

    platform: Literal["telegram", "bale"]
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
        """Identity shared by exported logs and task metadata."""
        return self.platform, self.chat_id, self.message_id

    @property
    def client_ref(self) -> str:
        """Stable library reference for this inbound message."""
        return ":".join(self.key)


type LinkInput = BackfillLink | Mapping[str, object]


def parse_links(rows: Sequence[LinkInput] | None) -> dict[LinkKey, BackfillLink]:
    """Validate and index rows, rejecting conflicting duplicate identities."""
    indexed: dict[LinkKey, BackfillLink] = {}
    for raw in rows or ():
        row = raw if isinstance(raw, BackfillLink) else BackfillLink.model_validate(raw)
        previous = indexed.get(row.key)
        if previous is not None and previous != row:
            msg = f"conflicting link rows for {row.client_ref}"
            raise ConflictingLinkRowsError(msg)
        indexed[row.key] = row
    return indexed


def load_links(path: Path) -> list[BackfillLink]:
    """Read and validate a JSON array exported by mirza-bot."""
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        msg = "links file must contain a JSON array"
        raise TypeError(msg)
    return list(parse_links(raw).values())


def task_link(
    meta: object, indexed: Mapping[LinkKey, BackfillLink]
) -> BackfillLink | None:
    """Match a bot task to the inbound message it replied to."""
    if not isinstance(meta, dict) or meta.get("source") != "mirza-bot":
        return None
    values = (
        meta.get("platform"),
        meta.get("chat_id"),
        meta.get("reply_to_message_id"),
    )
    if any(value is None or not str(value) for value in values):
        return None
    key = str(values[0]), str(values[1]), str(values[2])
    return indexed.get(key)

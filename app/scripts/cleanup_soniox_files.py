"""
Delete old audio files left in our Soniox account.

Source: 2026-11-03, 252 uploaded files (1.6 GB) had piled up since
2026-10-05 because nothing ever deleted them. New uploads are now deleted when
their task is settled (``apps/transcribe/soniox_files.py``); this sweeps the
backlog and anything a crash left behind.

A file is kept when:
  * a queued or processing Soniox transcription still uses it, or
  * it is younger than ``--min-age-hours`` (default 6): its job may not have
    been created yet.

Dry run by default: it prints how many files would go and changes nothing.
With ``--apply`` each of those files is deleted (a missing one counts as gone).

Run inside the app container (same settings as the service)::

    python -m scripts.cleanup_soniox_files               # report only
    python -m scripts.cleanup_soniox_files --apply       # the owner approves this
"""

from __future__ import annotations

import argparse
import asyncio
import logging
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta

import httpx

logger = logging.getLogger("cleanup_soniox_files")
RUNNING = {"queued", "processing"}
PAGE_SIZE = 1000


def _created(item: dict) -> datetime | None:
    try:
        return datetime.fromisoformat(str(item["created_at"]).replace("Z", "+00:00"))
    except (KeyError, ValueError):
        return None


def pick_deletable(
    files: Iterable[dict],
    transcriptions: Iterable[dict],
    *,
    now: datetime,
    min_age: timedelta,
) -> tuple[list[dict], dict[str, int]]:
    """Split files into the ones safe to delete and counts of the kept ones."""
    in_use = {
        str(t["file_id"])
        for t in transcriptions
        if t.get("file_id") and t.get("status") in RUNNING
    }
    deletable: list[dict] = []
    kept = {"in_use": 0, "too_new": 0}
    for item in files:
        created = _created(item)
        if str(item.get("id")) in in_use:
            kept["in_use"] += 1
        elif created is None or now - created < min_age:
            # Unknown age counts as new: never guess in favour of deleting.
            kept["too_new"] += 1
        else:
            deletable.append(item)
    return deletable, kept


async def list_all(http: httpx.AsyncClient, path: str, key: str) -> list[dict]:
    """Read every page of a Soniox list endpoint."""
    items: list[dict] = []
    cursor: str | None = None
    while True:
        params: dict[str, object] = {"limit": PAGE_SIZE}
        if cursor:
            params["cursor"] = cursor
        response = await http.get(path, params=params)
        response.raise_for_status()
        page = response.json()
        items.extend(page.get(key) or [])
        cursor = page.get("next_page_cursor")
        if not cursor:
            return items


async def delete_all(http: httpx.AsyncClient, files: list[dict]) -> tuple[int, int]:
    """Delete each file; return (deleted, failed)."""
    deleted = failed = 0
    for item in files:
        try:
            response = await http.delete(f"/v1/files/{item['id']}")
            if response.status_code not in {200, 204, 404}:
                response.raise_for_status()
            deleted += 1
        except Exception as exc:
            failed += 1
            logger.warning("could not delete %s: %s", item.get("id"), exc)
    return deleted, failed


async def main(*, apply_changes: bool, min_age_hours: float) -> None:
    """Report (and optionally delete) Soniox files no job needs any more."""
    from apps.transcribe import services

    async with services.get_soniox_client()._client()._get_async_client() as http:
        files = await list_all(http, "/v1/files", "files")
        transcriptions = await list_all(http, "/v1/transcriptions", "transcriptions")
        deletable, kept = pick_deletable(
            files,
            transcriptions,
            now=datetime.now(UTC),
            min_age=timedelta(hours=min_age_hours),
        )
        size_mb = sum(int(f.get("size") or 0) for f in deletable) / 1e6
        dates = sorted(str(f.get("created_at", ""))[:10] for f in deletable)
        logger.info(
            "Soniox files: %d in total; keep %d in use and %d newer than %sh",
            len(files),
            kept["in_use"],
            kept["too_new"],
            min_age_hours,
        )
        logger.info(
            "To delete: %d files, %.0f MB, from %s to %s",
            len(deletable),
            size_mb,
            dates[0] if dates else "-",
            dates[-1] if dates else "-",
        )
        if not apply_changes:
            logger.info("Dry run: nothing was deleted. Use --apply to delete.")
            return
        deleted, failed = await delete_all(http, deletable)
        logger.info("Deleted %d files, %d failed", deleted, failed)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="really delete files")
    parser.add_argument("--min-age-hours", type=float, default=6.0)
    args = parser.parse_args()
    asyncio.run(main(apply_changes=args.apply, min_age_hours=args.min_age_hours))

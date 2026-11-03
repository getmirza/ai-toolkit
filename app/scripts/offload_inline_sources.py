"""
Move old inline (data URL) task inputs to Media.

Dry run by default: it lists how many tasks hold a ``data:`` URL in
``file_url`` and how many characters that is, and changes nothing. With
``--apply`` each file is uploaded to Media and the task keeps ``media:<uid>``.
A task whose upload fails is left as it is and reported.

Run inside the app container (same settings as the service)::

    python -m scripts.offload_inline_sources            # report only
    python -m scripts.offload_inline_sources --apply    # the owner approves this
"""

import argparse
import asyncio
import logging

from apps.ocr.models import OcrTask
from apps.transcribe.models import TranscribeTask
from server.config import Settings
from utils.inline_source import is_media_reference, offload_data_url

logger = logging.getLogger("offload_inline_sources")
MODELS = (TranscribeTask, OcrTask)
INLINE = {"file_url": {"$regex": "^data:"}}


async def report(model: type) -> list[dict]:
    """Return uid, owner and size of every inline task; no payload is read."""
    rows = [
        row
        async for row in await model.get_pymongo_collection().aggregate([
            {"$match": INLINE},
            {
                "$project": {
                    "uid": 1,
                    "user_id": 1,
                    "chars": {"$strLenCP": "$file_url"},
                }
            },
            {"$sort": {"chars": -1}},
        ])
    ]
    total = sum(row["chars"] for row in rows)
    largest = rows[0]["chars"] if rows else 0
    logger.info(
        "%s: %d inline tasks, %d characters in total, largest %d",
        model.__name__,
        len(rows),
        total,
        largest,
    )
    return rows


async def apply(model: type, rows: list[dict]) -> None:
    """Upload each file and replace its ``file_url`` with the Media reference."""
    collection = model.get_pymongo_collection()
    done = failed = 0
    for row in rows:
        doc = await collection.find_one(
            {"uid": row["uid"], **INLINE},
            {"file_url": 1, "user_id": 1, "workspace_id": 1},
        )
        if doc is None:
            continue
        reference = await offload_data_url(
            doc["file_url"],
            user_id=doc["user_id"],
            workspace_id=doc.get("workspace_id"),
        )
        if not is_media_reference(reference):
            failed += 1
            logger.warning("%s %s: left unchanged", model.__name__, row["uid"])
            continue
        await collection.update_one(
            {"uid": row["uid"], "file_url": doc["file_url"]},
            {"$set": {"file_url": reference}},
        )
        done += 1
    logger.info("%s: moved %d, left %d", model.__name__, done, failed)


async def main(*, apply_changes: bool) -> None:
    """Report (and optionally move) inline inputs of every task kind."""
    from fastapi_mongo_base.db.mongo import init_mongo_db

    await init_mongo_db(Settings(), document_models=list(MODELS))
    for model in MODELS:
        rows = await report(model)
        if apply_changes:
            await apply(model, rows)
    if not apply_changes:
        logger.info("Dry run: nothing was changed. Use --apply to move the files.")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--apply", action="store_true", help="really move the files")
    asyncio.run(main(apply_changes=parser.parse_args().apply))

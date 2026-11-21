"""Blind listening test: read-only samples under BACKOFFICE_LISTENING_DIR."""

from __future__ import annotations

import base64
import csv
import itertools
import logging
import re
from hashlib import sha256
from pathlib import Path
from typing import Any

from fastapi import HTTPException, status
from pymongo.errors import DuplicateKeyError

from . import prejudgment
from .models import BackofficeListeningRating

logger = logging.getLogger(__name__)
FORM = "listening_form.csv"
MAX_SAMPLES = 1000
MAX_FORM_BYTES = 1_000_000
_SAFE_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,99}$")


def _root(configured: str | None) -> Path | None:
    if not configured:
        return None
    root = Path(configured)
    return root if root.is_dir() else None


def _run_dir(configured: str | None, run_id: str) -> Path | None:
    root = _root(configured)
    if root is None or not _SAFE_NAME.match(run_id):
        return None
    run_dir = (root / run_id).resolve()
    if not run_dir.is_relative_to(root.resolve()) or not run_dir.is_dir():
        return None
    return run_dir


def _read_form(run_dir: Path) -> list[dict[str, str]]:
    """Return ``sample_id`` and ``text`` only; other columns and files are ignored."""
    form = run_dir / FORM
    try:
        if not form.is_file() or form.stat().st_size > MAX_FORM_BYTES:
            return []
        with form.open(encoding="utf-8", newline="") as handle:
            rows = itertools.islice(csv.DictReader(handle), MAX_SAMPLES)
            return [
                {"sample_id": row["sample_id"], "text": row.get("reference_text") or ""}
                for row in rows
                if _SAFE_NAME.match(row.get("sample_id") or "")
            ]
    except (OSError, ValueError):
        logger.warning("backoffice listening form unreadable run=%s", run_dir.name)
        return []


def read_samples(configured: str | None, run_id: str) -> list[dict[str, str]] | None:
    """Return the samples of one run in form order; None when the run is absent."""
    run_dir = _run_dir(configured, run_id)
    if run_dir is None:
        return None
    samples = _read_form(run_dir)
    return samples or None


def list_run_ids(configured: str | None) -> dict[str, list[dict[str, str]]]:
    """Every run that has a readable form, with its samples."""
    root = _root(configured)
    if root is None:
        return {}
    found: dict[str, list[dict[str, str]]] = {}
    for child in sorted(root.iterdir()):
        if child.is_dir() and _SAFE_NAME.match(child.name):
            samples = read_samples(configured, child.name)
            if samples:
                found[child.name] = samples
    return found


def audio_path(configured: str | None, run_id: str, sample_id: str) -> Path | None:
    """Path of a listed sample's mp3; None for anything else (even if it exists)."""
    run_dir = _run_dir(configured, run_id)
    if run_dir is None or not _SAFE_NAME.match(sample_id):
        return None
    if sample_id not in {s["sample_id"] for s in _read_form(run_dir)}:
        return None
    path = (run_dir / f"{sample_id}.mp3").resolve()
    if not path.is_relative_to(run_dir) or not path.is_file():
        return None
    return path


def is_done(row: BackofficeListeningRating | None) -> bool:
    """A sample is done with a one-click verdict, or (older way) both scores."""
    if row is None:
        return False
    return row.verdict is not None or (
        row.naturalness is not None and row.intelligibility is not None
    )


async def my_ratings(admin_user_id: str, run_id: str | None = None) -> list[Any]:
    """Return the caller's saved rows, for one run or all runs."""
    query: dict[str, Any] = {"admin_user_id": admin_user_id}
    if run_id is not None:
        query["run_id"] = run_id
    return await BackofficeListeningRating.find(query).to_list()


def progress(rows: list[Any], run_ids: list[str]) -> dict[str, int]:
    """Count the fully scored samples per run."""
    done = dict.fromkeys(run_ids, 0)
    for row in rows:
        if row.run_id in done and is_done(row):
            done[row.run_id] += 1
    return done


async def save_rating(
    admin_user_id: str,
    run_id: str,
    sample_id: str,
    *,
    naturalness: int | None,
    intelligibility: int | None,
    note: str | None,
    verdict: str | None = None,
    best: bool = False,
) -> BackofficeListeningRating:
    """Replace the caller's scores for one sample (insert on first save)."""
    where = {
        "admin_user_id": admin_user_id,
        "run_id": run_id,
        "sample_id": sample_id,
    }
    for _ in range(2):
        row = await BackofficeListeningRating.find_one(where)
        is_new = row is None
        if row is None:
            row = BackofficeListeningRating(
                admin_user_id=admin_user_id, run_id=run_id, sample_id=sample_id
            )
        row.naturalness = naturalness
        row.intelligibility = intelligibility
        row.note = note or None
        row.verdict = verdict
        row.best = best
        try:
            return await row.insert() if is_new else await row.save()
        except DuplicateKeyError:
            # Two saves of the same sample raced; the second one now updates.
            continue
    raise HTTPException(status.HTTP_409_CONFLICT, "rating is being saved, retry")


def assistant_evidence(
    configured: str | None, run_id: str, sample_id: str
) -> prejudgment.Evidence:
    """Load only the listed blind recording and its reference text."""
    sample = next(
        (
            s
            for s in read_samples(configured, run_id) or []
            if s["sample_id"] == sample_id
        ),
        None,
    )
    path = audio_path(configured, run_id, sample_id)
    if sample is None or path is None:
        raise HTTPException(404, "sample not found")
    with path.open("rb") as audio:
        payload = audio.read(8_000_001)
    if len(payload) > 8_000_000:
        raise HTTPException(422, "فایل صوتی برای پیش‌داوری بیش از حد بزرگ است.")
    fingerprint = sha256(payload + b"\x00" + sample["text"].encode()).hexdigest()
    return prejudgment.Evidence(
        "listening",
        run_id,
        sample_id,
        fingerprint,
        [sample_id],
        [
            prejudgment.text(
                f"Blind ID: {sample_id}\nReference text: {sample['text']}"
            ),
            {
                "type": "input_audio",
                "input_audio": {
                    "data": base64.b64encode(payload).decode(),
                    "format": "mp3",
                },
            },
        ],
    )

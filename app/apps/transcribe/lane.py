"""
Queue lanes for transcription tasks: ``fast`` (default) and ``batch``.

A batch task is processed only while no fast task is waiting, so interactive
work is never delayed by it. The lane says *when* a task runs; the price tier
(``mirza-stt`` or ``mirza-stt-economy``) says *what* runs and is independent.
A batch task that waited longer than the configured maximum competes as fast,
so it always starts eventually.
"""

from typing import Final, Literal

from server.config import Settings

Lane = Literal["fast", "batch"]
FAST: Final = "fast"
BATCH: Final = "batch"
LANES: Final = (FAST, BATCH)


def parse(value: object) -> Lane | None:
    """
    Return the lane named by ``value`` (case-insensitive), or None if unknown.

    Anything but a string means "not given" (a form default called directly
    arrives as a ``Form`` object), which is the fast lane.
    """
    lane = (value if isinstance(value, str) and value else FAST).strip().lower()
    if lane == FAST:
        return FAST
    if lane == BATCH:
        return BATCH
    return None


def start_note(lane: str) -> str | None:
    """
    Tell the client when a task in ``lane`` starts, without promising a time.

    Only the batch lane has a note. When the queue is off the batch lane has
    nothing to wait for, so the note says the task runs like any other.
    """
    if lane != BATCH:
        return None
    if not Settings.transcribe_queue_enabled:
        return "The batch lane is not active on this server; the task runs as usual."
    hours = Settings.transcribe_batch_max_wait_seconds / 3600
    return (
        "Batch task: it starts when processing capacity is free (no fast task is "
        f"waiting), with no fixed start time. It waits at most {hours:g} hours "
        "before it competes as a normal task."
    )

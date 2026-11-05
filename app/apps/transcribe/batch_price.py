"""
Half price for the batch (slow) lane.

Owner, 2026-11-03: the slow option costs half of its own base model.
Slow economy is half the economy (Shenava) price; slow standard is half the
standard (Soniox) price. ``lane.py`` decides *when* a task runs; this module
decides only how much a batch task's transcription minutes cost.

Rules:
- Only the transcription minutes are halved. Other parts of a bill (such as
  translation) keep their normal price.
- A batch task keeps its half price even after a long wait promotes it to
  compete as fast: the customer chose batch.
- Batch tasks get no Shenava hedge: they are in no hurry, and a hedge win
  would bill the economy price through a different path.
"""

from typing import Final

from . import lane as lanes

BATCH_PRICE_FACTOR: Final = 0.5


def is_batch(task: object) -> bool:
    """Tell whether the task was submitted on the batch lane."""
    return getattr(task, "lane", None) == lanes.BATCH


def transcription_cost(task: object, cost: float) -> float:
    """Return the transcription cost for this task's lane."""
    return cost * BATCH_PRICE_FACTOR if is_batch(task) else cost


def meter_meta(task: object) -> dict[str, object]:
    """Extra billing record fields, so a halved charge is traceable."""
    if not is_batch(task):
        return {}
    return {"lane": lanes.BATCH, "price_factor": BATCH_PRICE_FACTOR}

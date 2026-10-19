"""Time estimate endpoint, so clients can announce a wait before creating a task."""

from fastapi import APIRouter, Depends, Query
from usso import UserData

from utils.usso import get_usso

from . import eta

router = APIRouter(prefix="/estimates", tags=["Estimates"])
auth = get_usso(raise_exception=True)

MAX_AUDIO_SECONDS = 24 * 3600.0


@router.get("/transcribe")
async def transcribe_estimate(
    audio_seconds: float = Query(0.0, ge=0, le=MAX_AUDIO_SECONDS),
    source_url: str | None = Query(None, max_length=2048),
    _user: UserData = Depends(auth),
) -> dict[str, object]:
    """Return the expected seconds until a transcript is ready, with a range."""
    if audio_seconds <= 0:
        return {"estimated_seconds": None, "estimated_range_seconds": None,
                "basis": "unknown_duration"}
    value = await eta.estimate_now(audio_seconds, source_url)
    return {
        "estimated_seconds": value.seconds,
        "estimated_range_seconds": [value.low, value.high],
        "basis": value.basis,
    }

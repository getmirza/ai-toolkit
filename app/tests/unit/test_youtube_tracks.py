"""Track selection for youtube-transcript.io responses."""

import json
from pathlib import Path
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from apps.youtube import services as ys
from apps.youtube.tracks import (
    LANGUAGE_MISMATCH,
    NO_TRANSCRIPT,
    expected_script,
    select_track,
)

FA_TITLE = "گفت و گو درباره اقتصاد اسلامی"
FA_DESC = "گفت و گوی کامل درباره بانکداری که در سال ۹۶ ضبط شده است."
FIXTURE = Path(__file__).parent / "fixtures" / "youtube_jLR477cM4ig.json"


def _track(language: str, *texts: str) -> dict:
    return {
        "language": language,
        "transcript": [
            {"start": str(i), "dur": "1", "text": text} for i, text in enumerate(texts)
        ],
    }


EN = _track("en", "Sir, the IRGC itself has a bank", "operating like this system")
FA = _track("fa", "آقا خود سپاه هم بانک دارد", "دقیقا مثل همین سیستم کار می کند")


def test_persian_video_skips_english_track_listed_first():
    choice = select_track([EN, FA], title=FA_TITLE, description=FA_DESC)
    assert choice.track is FA
    assert choice.language == "fa"
    assert choice.error is None


def test_persian_video_with_only_english_track_is_rejected():
    choice = select_track([EN], title=FA_TITLE, description=FA_DESC)
    assert choice.track is None
    assert choice.error == LANGUAGE_MISMATCH


def test_single_matching_track():
    choice = select_track([FA], title=FA_TITLE, description=FA_DESC)
    assert choice.track is FA


def test_english_video_keeps_english_track():
    choice = select_track([EN], title="A talk about banks", description="Full talk")
    assert choice.track is EN
    assert choice.language == "en"


def test_unclear_title_takes_first_track_with_text():
    empty = _track("fa", " ", "")
    choice = select_track([empty, EN], title="1234", description=None)
    assert choice.track is EN


def test_persian_title_english_description_is_not_rejected():
    # Title and description disagree, so there is no reliable expectation.
    choice = select_track([EN], title=FA_TITLE, description="An English interview")
    assert choice.track is EN


def test_mixed_tracks_never_combined():
    choice = select_track([EN, FA, EN], title=FA_TITLE, description=FA_DESC)
    texts = [i["text"] for i in choice.track["transcript"]]
    assert all("Sir" not in text and "IRGC" not in text for text in texts)


@pytest.mark.parametrize("tracks", [[], [{"language": "fa"}], [_track("fa", " ")]])
def test_no_tracks_with_text(tracks):
    choice = select_track(tracks, title=FA_TITLE, description=FA_DESC)
    assert choice.track is None
    assert choice.error == NO_TRANSCRIPT


def test_expected_script_needs_agreement():
    assert expected_script(FA_TITLE, FA_DESC) == "arabic"
    assert expected_script("Hello world", None) == "other"
    assert expected_script(FA_TITLE, "Hello world") is None


async def _run(payload: list) -> MagicMock:
    task = MagicMock(
        uid="t1", user_id="u1", workspace_id="w", video_id="jLR477cM4ig"
    )
    task.update_and_emit = AsyncMock()
    response = MagicMock()
    response.json.return_value = payload
    client = AsyncMock()
    client.__aenter__.return_value = client
    client.post = AsyncMock(return_value=response)
    usage = MagicMock(amount=1.0, uid="usage")
    with (
        patch.object(ys.Settings, "youtube_transcript_api_key", "k"),
        patch("apps.youtube.services.finance.estimate_youtube_cost", return_value=1.0),
        patch(
            "apps.youtube.services.finance.check_quota", AsyncMock(return_value=10)
        ),
        patch(
            "apps.youtube.services.finance.meter_cost", AsyncMock(return_value=usage)
        ),
        patch("httpx.AsyncClient", return_value=client),
    ):
        await ys.process_youtube(task)
    return task


async def test_regression_real_response_is_not_handed_over_as_english():
    """Video jLR477cM4ig: Persian title, provider returned only English."""
    payload = [json.loads(FIXTURE.read_text(encoding="utf-8"))]
    task = await _run(payload)
    kwargs = task.update_and_emit.await_args.kwargs
    assert kwargs["task_status"] == "error"
    assert kwargs["result"] == LANGUAGE_MISMATCH


async def test_process_stores_language_and_only_chosen_track():
    item = json.loads(FIXTURE.read_text(encoding="utf-8"))
    item["tracks"] = [EN, FA]
    task = await _run([item])
    kwargs = task.update_and_emit.await_args.kwargs
    assert kwargs["task_status"] == "completed"
    assert kwargs["provider_meta"]["transcript_language"] == "fa"
    assert "Sir" not in kwargs["result"]
    assert kwargs["result"].startswith("آقا")

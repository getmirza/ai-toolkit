"""
Pick the one transcript track that matches the video's spoken language.

youtube-transcript.io can return tracks that are machine translations of the
real speech (for example only an English track for a Persian video). The
response has no auto-generated or translated flag, only ``language``, so the
check also looks at the script of the title and description.
"""

from dataclasses import dataclass
from typing import Any

NO_TRANSCRIPT = "no_transcript"
LANGUAGE_MISMATCH = "transcript_language_mismatch"

# Language codes written in Arabic script.
_ARABIC_SCRIPT_LANGUAGES = frozenset({"fa", "ar", "ur", "ps", "ckb", "ku", "sd", "ug"})
_MIN_LETTERS = 3


@dataclass(frozen=True)
class TrackChoice:
    """The chosen track, or the reason none is safe to hand over."""

    track: dict[str, Any] | None
    language: str | None
    error: str | None = None


def _letters(text: str) -> list[str]:
    return [char for char in text if char.isalpha()]


def _is_arabic_script(char: str) -> bool:
    return "؀" <= char <= "ۿ" or "ݐ" <= char <= "ݿ"


def script_of(text: str) -> str | None:
    """Return "arabic" or "other" for the dominant script, None if unclear."""
    letters = _letters(text)
    if len(letters) < _MIN_LETTERS:
        return None
    arabic = sum(1 for char in letters if _is_arabic_script(char))
    return "arabic" if arabic * 2 >= len(letters) else "other"


def track_language(track: dict[str, Any]) -> str | None:
    """Short lowercase language code of a track, e.g. "fa" or "en"."""
    raw = track.get("language") or track.get("languageCode") or track.get("lang")
    code = str(raw or "").strip().lower().replace("_", "-").split("-")[0]
    return code or None


def _track_text(track: dict[str, Any]) -> str:
    return " ".join(
        str(item.get("text") or "")
        for item in track.get("transcript") or []
        if isinstance(item, dict)
    )


def _has_cues(track: object) -> bool:
    return (
        isinstance(track, dict)
        and isinstance(track.get("transcript"), list)
        and any(
            isinstance(item, dict) and str(item.get("text") or "").strip()
            for item in track["transcript"]
        )
    )


def _track_script(track: dict[str, Any]) -> str | None:
    """Script of the transcript text; the language code only if text is unclear."""
    script = script_of(_track_text(track))
    if script:
        return script
    code = track_language(track)
    if code is None:
        return None
    return "arabic" if code in _ARABIC_SCRIPT_LANGUAGES else "other"


def expected_script(title: str | None, description: str | None) -> str | None:
    """Script the video is presented in; needs title and description to agree."""
    seen = {s for s in (script_of(title or ""), script_of(description or "")) if s}
    return seen.pop() if len(seen) == 1 else None


def select_track(
    tracks: list[Any], *, title: str | None = None, description: str | None = None
) -> TrackChoice:
    """
    Choose one track; never combine tracks of different languages.

    With a clear script on the title and description, only a track in that
    script is accepted. Otherwise the first track with text is used.
    """
    usable = [track for track in tracks if _has_cues(track)]
    if not usable:
        return TrackChoice(None, None, NO_TRANSCRIPT)

    wanted = expected_script(title, description)
    if wanted is None:
        return TrackChoice(usable[0], track_language(usable[0]))

    matching = [track for track in usable if _track_script(track) == wanted]
    if not matching:
        return TrackChoice(None, None, LANGUAGE_MISMATCH)
    # Prefer a track whose own language code agrees with the script.
    for track in matching:
        if (track_language(track) in _ARABIC_SCRIPT_LANGUAGES) == (wanted == "arabic"):
            return TrackChoice(track, track_language(track))
    return TrackChoice(matching[0], track_language(matching[0]))

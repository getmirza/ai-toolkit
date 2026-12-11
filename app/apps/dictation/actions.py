"""
The processing actions the apps offer on a file's text.

The apps read this list from ``/dictation/config`` and keep it, so a new action
is a server change only: a prompt file plus one entry here, no app update.
``icon`` is a name the app knows; an unknown one gets the default icon.
"""

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class ProcessAction:
    """One entry of the app's «پردازش» list."""

    id: str
    prompt: str
    label_fa: str
    label_en: str
    hint_fa: str
    hint_en: str
    icon: str = "text"
    uses_notes: bool = True


# ``id`` is also the ``template`` the app sends back; it must never change,
# because outputs saved in the user's files are named by it.
ACTIONS = (
    ProcessAction(
        "summary", "summarize", "خلاصه", "Summary",
        "چند جمله‌ی اصلی", "The main points in a few sentences", "sparkles",
    ),
    ProcessAction(
        "meeting_minutes", "minutes", "صورت‌جلسه", "Minutes",
        "تصمیم‌ها، کارها و مسئول هرکدام", "Decisions, tasks and who owns each",
    ),
    ProcessAction(
        "framework", "format_notes", "جزوه", "Study notes",
        "مرتب و درس‌وار، با تیتر و فهرست",
        "Tidy and lesson-like, with headings and lists", "note",
    ),
)

# Template -> prompt: the listed actions, the translation (the app has its own
# language picker for it) and the app's old names.
PROCESS_PROMPTS = {
    **{action.id: action.prompt for action in ACTIONS},
    "translate": "translate",
    "minutes": "minutes",
    "pamphlet": "format_notes",
}


def action_list() -> list[dict[str, str | bool]]:
    """Return the actions as the app reads them (the prompt stays private)."""
    return [
        {k: v for k, v in asdict(action).items() if k != "prompt"}
        for action in ACTIONS
    ]

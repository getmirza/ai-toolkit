"""The «پردازش» list the apps read from the server."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from apps.dictation import actions
from apps.dictation.schemas import MeetingProcessRequest
from apps.language import promptic


def test_every_listed_action_can_be_asked_for_and_has_a_prompt() -> None:
    prompts = Path(promptic.__file__).parent / "prompts"
    for action in actions.ACTIONS:
        MeetingProcessRequest(text="x", template=action.id)
        assert (prompts / f"{actions.PROCESS_PROMPTS[action.id]}.yaml").exists()


def test_list_keeps_the_prompt_name_private() -> None:
    listed = actions.action_list()
    assert [a["id"] for a in listed] == ["summary", "meeting_minutes", "framework"]
    assert all("prompt" not in a and a["label_fa"] for a in listed)


def test_old_names_still_work_and_unknown_is_refused() -> None:
    for name in ("minutes", "pamphlet"):
        MeetingProcessRequest(text="x", template=name)
    with pytest.raises(ValidationError):
        MeetingProcessRequest(text="x", template="no_such_action")

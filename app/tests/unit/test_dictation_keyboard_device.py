"""The phone and app a signed-in keyboard reports (dictation/device)."""

from unittest.mock import AsyncMock, patch

import pytest

from apps.dictation import routes

from .test_dictation_keyboard_sync import _client

BODY = {
    "install_id": "0f9d1c2e-1111-4222-8333-444455556666",
    "app_id": "app.getmirza.keyboard",
    "version": "1.2.10",
    "version_code": 270,
    "manufacturer": "samsung",
    "model": "SM-A225F",
    "android": "13",
    "sdk": 33,
}


@pytest.mark.unit
def test_report_is_kept_for_the_account_in_the_token() -> None:
    with patch.object(routes.services, "save_keyboard_device", AsyncMock()) as save:
        answer = _client().put("/dictation/device", json={**BODY, "user_id": "x"})
    assert answer.status_code == 204
    kept = save.await_args.kwargs
    assert (kept["tenant_id"], kept["user_id"]) == ("t1", "u1")
    assert kept["report"].model == "SM-A225F"


@pytest.mark.unit
@pytest.mark.parametrize(
    "bad",
    [{"install_id": "x"}, {"model": "m" * 61}, {"version": None}, {"sdk": -1}],
)
def test_odd_reports_are_refused(bad: dict) -> None:
    with patch.object(routes.services, "save_keyboard_device", AsyncMock()) as save:
        answer = _client().put("/dictation/device", json={**BODY, **bad})
    assert answer.status_code == 422
    save.assert_not_awaited()

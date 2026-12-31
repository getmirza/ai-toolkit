"""Keyboard pins and voice print kept on the account (dictation/keyboard-sync)."""

import base64
import struct
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError
from pymongo.errors import DuplicateKeyError

from apps.dictation import routes, services
from apps.dictation.schemas import (
    MAX_CLIP_PIN_CHARS,
    MAX_EMOJI_PINS,
    MAX_SETTING_TEXT_CHARS,
    MAX_SETTINGS,
    KeyboardSyncUpdate,
)

PRINT = base64.b64encode(struct.pack("<3f", 0.1, 0.2, 0.3)).decode()


def _user() -> SimpleNamespace:
    return SimpleNamespace(uid="u1", tenant_id="t1", workspace_id=None)


@pytest.mark.unit
class TestKeyboardSyncUpdate:
    def test_pins_drop_blanks_repeats_and_too_long_text(self) -> None:
        data = KeyboardSyncUpdate(
            clip_pins=["کد ملی", " ", "کد ملی", "x" * (MAX_CLIP_PIN_CHARS + 1)],
            emoji_pins=["😀", "😀", "❤️"],
        )
        assert data.clip_pins == ["کد ملی"]
        assert data.emoji_pins == ["😀", "❤️"]

    def test_too_many_emoji_pins_are_refused(self) -> None:
        with pytest.raises(ValidationError):
            KeyboardSyncUpdate(emoji_pins=[str(i) for i in range(MAX_EMOJI_PINS + 1)])

    def test_voice_print_must_be_float32_base64_with_its_model(self) -> None:
        assert KeyboardSyncUpdate(voice_print=PRINT, voice_model="campp").voice_print
        for bad in ("not base64!", base64.b64encode(b"abc").decode()):
            with pytest.raises(ValidationError):
                KeyboardSyncUpdate(voice_print=bad, voice_model="campp")
        with pytest.raises(ValidationError):
            KeyboardSyncUpdate(voice_print=PRINT)

    def test_settings_are_plain_values_under_short_names(self) -> None:
        settings = {
            "key_borders": True,
            "height": 115,
            "symbols_layout": "samsung",
            "languages": ["fa", "en"],
        }
        assert KeyboardSyncUpdate(settings=settings).settings == settings

    @pytest.mark.parametrize(
        "bad",
        [
            {"Key Borders": True},
            {"x" * 41: True},
            {"note": "x" * (MAX_SETTING_TEXT_CHARS + 1)},
            {"languages": ["x" * (MAX_SETTING_TEXT_CHARS + 1)]},
            {"languages": [1, 2]},
            {"nested": {"a": 1}},
            {"ratio": 1.5},
            {"nothing": None},
            {f"k{i}": True for i in range(MAX_SETTINGS + 1)},
        ],
    )
    def test_settings_refuse_free_text_and_odd_shapes(self, bad: dict) -> None:
        with pytest.raises(ValidationError):
            KeyboardSyncUpdate(settings=bad)

    def test_settings_left_out_are_not_a_change(self) -> None:
        assert "settings" not in KeyboardSyncUpdate(emoji_pins=[]).model_dump(
            exclude_unset=True
        )

    def test_the_vault_is_only_a_sealed_blob(self) -> None:
        sealed = base64.b64encode(b"MV1" + bytes(60)).decode()
        assert KeyboardSyncUpdate(vault=sealed).vault == sealed
        assert KeyboardSyncUpdate(vault=None).model_dump(exclude_unset=True) == {
            "vault": None
        }
        for bad in ("not base64!", base64.b64encode(b'{"password":"x"}').decode()):
            with pytest.raises(ValidationError):
                KeyboardSyncUpdate(vault=bad)

    def test_only_the_fields_sent_are_changes(self) -> None:
        data = KeyboardSyncUpdate(emoji_pins=["😀"])
        assert data.model_dump(exclude_unset=True) == {"emoji_pins": ["😀"]}


class _Query:
    """``find_one(filter)``: awaited it gives ``found``; ``.update`` records the update."""

    def __init__(self, found: object, updated: object) -> None:
        self.found = found
        self.update = AsyncMock(return_value=updated)

    def __await__(self):
        async def _found() -> object:
            return self.found

        return _found().__await__()


def _model(
    found: object = None, updated: object = None, insert_error: Exception | None = None
) -> tuple[MagicMock, list[tuple[dict, _Query]]]:
    """Stand in for DictationKeyboardSync: no database, every query recorded."""
    calls: list[tuple[dict, _Query]] = []
    model = MagicMock()

    def find_one(match: dict) -> _Query:
        query = _Query(found, updated)
        calls.append((match, query))
        return query

    model.find_one.side_effect = find_one
    model.return_value.insert = AsyncMock(side_effect=insert_error)
    return model, calls


@pytest.mark.unit
class TestKeyboardSyncServices:
    async def test_first_save_inserts_version_1_without_update_item(self) -> None:
        model, _ = _model(found=None)
        with patch.object(services, "DictationKeyboardSync", model):
            await services.set_keyboard_sync(
                tenant_id="t", user_id="u", changes={"clip_pins": ["a"]}
            )
        assert model.call_args.kwargs == {
            "tenant_id": "t",
            "user_id": "u",
            "clip_pins": ["a"],
            "version": 1,
        }
        model.update_item.assert_not_called()
        model.create_item.assert_not_called()

    async def test_racing_first_saves_give_409(self) -> None:
        model, _ = _model(found=None, insert_error=DuplicateKeyError("dup"))
        with (
            patch.object(services, "DictationKeyboardSync", model),
            pytest.raises(services.KeyboardSyncConflictError),
        ):
            await services.set_keyboard_sync(
                tenant_id="t", user_id="u", changes={"clip_pins": ["a"]}
            )

    async def test_write_is_one_conditional_update_on_the_version(self) -> None:
        saved = MagicMock(version=6)
        model, calls = _model(found=MagicMock(version=5), updated=saved)
        with patch.object(services, "DictationKeyboardSync", model):
            result = await services.set_keyboard_sync(
                tenant_id="t",
                user_id="u",
                changes={"emoji_pins": ["😀"]},
                base_version=5,
            )
        assert result is saved
        match, query = calls[-1]
        assert match["version"] == 5
        assert (match["tenant_id"], match["user_id"]) == ("t", "u")
        update = query.update.await_args.args[0]
        assert update["$inc"] == {"version": 1}
        assert update["$set"]["emoji_pins"] == ["😀"]
        model.update_item.assert_not_called()

    async def test_a_lost_race_on_the_version_gives_409_with_the_current_one(
        self,
    ) -> None:
        # Both writers read version 5; the other one's update landed first.
        model, _ = _model(found=MagicMock(version=6), updated=None)
        with (
            patch.object(services, "DictationKeyboardSync", model),
            pytest.raises(services.KeyboardSyncConflictError) as caught,
        ):
            await services.set_keyboard_sync(
                tenant_id="t", user_id="u", changes={"clip_pins": []}, base_version=5
            )
        assert caught.value.version == 6

    async def test_without_base_version_the_last_writer_wins(self) -> None:
        model, calls = _model(found=MagicMock(version=5), updated=MagicMock())
        with patch.object(services, "DictationKeyboardSync", model):
            await services.set_keyboard_sync(
                tenant_id="t", user_id="u", changes={"clip_pins": []}
            )
        assert "version" not in calls[-1][0]

    async def test_clearing_the_voice_print_clears_its_model(self) -> None:
        model, calls = _model(found=MagicMock(version=1), updated=MagicMock())
        with patch.object(services, "DictationKeyboardSync", model):
            await services.set_keyboard_sync(
                tenant_id="t", user_id="u", changes={"voice_print": None}
            )
        update = calls[-1][1].update.await_args.args[0]["$set"]
        assert update["voice_print"] is None
        assert update["voice_model"] is None

    async def test_delete_clears_only_the_pins_and_resets_the_version(self) -> None:
        model, calls = _model(found=MagicMock())
        with patch.object(services, "DictationKeyboardSync", model):
            await services.delete_keyboard_sync(tenant_id="t", user_id="u")
        update = calls[-1][1].update.await_args.args[0]["$set"]
        assert update["clip_pins"] == []
        assert update["emoji_pins"] == []
        assert update["version"] == 0
        assert "voice_print" not in update
        assert "voice_model" not in update
        assert "settings" not in update


@pytest.mark.unit
class TestKeyboardSyncRoutes:
    async def test_nothing_saved_gives_empty_state(self) -> None:
        with patch.object(
            routes.services, "get_keyboard_sync", AsyncMock(return_value=None)
        ):
            state = await routes.get_keyboard_sync(user=_user())
        assert state.clip_pins == []
        assert state.voice_print is None
        assert state.settings is None
        assert state.updated_at is None

    async def test_saved_settings_come_back(self) -> None:
        doc = _doc()
        doc.settings = {"key_borders": False}
        with patch.object(
            routes.services, "get_keyboard_sync", AsyncMock(return_value=doc)
        ):
            state = await routes.get_keyboard_sync(user=_user())
        assert state.settings == {"key_borders": False}

    def test_put_stores_the_settings_whole_and_logs_no_value(self) -> None:
        doc = _doc()
        doc.settings = {"symbols_layout": "google"}
        with (
            patch.object(
                routes.services, "set_keyboard_sync", AsyncMock(return_value=doc)
            ) as save,
            patch.object(routes.logger, "info") as log,
        ):
            answer = _client().put(
                "/dictation/keyboard-sync",
                json={"settings": {"symbols_layout": "google"}},
            )
        assert answer.status_code == 200
        assert save.await_args.kwargs["changes"] == {
            "settings": {"symbols_layout": "google"}
        }
        assert answer.json()["settings"] == {"symbols_layout": "google"}
        assert "google" not in str(log.call_args)

    async def test_put_sends_only_the_fields_given(self) -> None:
        with patch.object(
            routes.services, "set_keyboard_sync", AsyncMock(return_value=_doc())
        ) as save:
            answer = _client().put(
                "/dictation/keyboard-sync",
                json={"voice_print": PRINT, "voice_model": "campp"},
            )
        assert answer.status_code == 200
        assert save.await_args.kwargs == {
            "tenant_id": "t1",
            "user_id": "u1",
            "changes": {"voice_print": PRINT, "voice_model": "campp"},
            "base_version": None,
        }
        assert answer.json()["clip_pins"] == ["a"]
        assert answer.json()["version"] == 1


def _doc() -> SimpleNamespace:
    return SimpleNamespace(
        clip_pins=["a"],
        emoji_pins=["😀"],
        voice_print=None,
        voice_model=None,
        settings=None,
        version=1,
        updated_at=None,
    )


def _client() -> TestClient:
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[routes.auth] = _user
    return TestClient(app)


@pytest.mark.unit
class TestKeyboardSyncHttp:
    def test_the_account_comes_from_the_token_not_the_body(self) -> None:
        with patch.object(
            routes.services, "set_keyboard_sync", AsyncMock(return_value=_doc())
        ) as save:
            answer = _client().put(
                "/dictation/keyboard-sync",
                json={"clip_pins": ["a"], "user_id": "victim", "tenant_id": "x"},
            )
        assert answer.status_code == 200
        kwargs = save.await_args.kwargs
        assert (kwargs["tenant_id"], kwargs["user_id"]) == ("t1", "u1")
        assert kwargs["changes"] == {"clip_pins": ["a"]}

    def test_every_route_needs_a_signed_in_user(self) -> None:
        for route in routes.router.routes:
            if route.path.endswith("/keyboard-sync"):
                calls = [dep.call for dep in route.dependant.dependencies]
                assert routes.auth in calls, route.methods

    def test_bad_json_is_refused_and_nothing_is_saved(self) -> None:
        with patch.object(routes.services, "set_keyboard_sync", AsyncMock()) as save:
            client = _client()
            bad = [
                client.put(
                    "/dictation/keyboard-sync",
                    content=b"{not json",
                    headers={"content-type": "application/json"},
                ),
                client.put("/dictation/keyboard-sync", json={"clip_pins": "a"}),
                client.put("/dictation/keyboard-sync", json={"clip_pins": [1, {}]}),
                client.put("/dictation/keyboard-sync", json={"base_version": -1}),
            ]
        assert [r.status_code for r in bad] == [422, 422, 422, 422]
        save.assert_not_awaited()

    def test_too_large_body_is_refused(self) -> None:
        pins = ["x" * MAX_CLIP_PIN_CHARS] * 14
        with patch.object(routes.services, "set_keyboard_sync", AsyncMock()) as save:
            answer = _client().put("/dictation/keyboard-sync", json={"clip_pins": pins})
        assert answer.status_code == 413
        save.assert_not_awaited()

    def test_stale_base_version_gives_409_with_the_current_version(self) -> None:
        with patch.object(
            routes.services,
            "set_keyboard_sync",
            AsyncMock(side_effect=services.KeyboardSyncConflictError(5)),
        ):
            answer = _client().put(
                "/dictation/keyboard-sync",
                json={"clip_pins": ["a"], "base_version": 4},
            )
        assert answer.status_code == 409
        assert answer.json()["detail"] == {"version": 5}


@pytest.mark.unit
def test_developer_switch_is_on_only_for_listed_accounts(monkeypatch) -> None:
    client = _client()
    assert client.get("/dictation/developer").json() == {
        "developer": False,
        "alpha_updates": False,
        "spell_marks": False,
    }
    monkeypatch.setenv("DICTATION_DEVELOPER_USERS", "other, u1")
    assert client.get("/dictation/developer").json() == {
        "developer": True,
        "alpha_updates": False,
        "spell_marks": False,
    }
    monkeypatch.setenv("DICTATION_DEVELOPER_USERS", "other")
    monkeypatch.setenv("DICTATION_ALPHA_USERS", "u1,other")
    assert client.get("/dictation/developer").json() == {
        "developer": False,
        "alpha_updates": True,
        "spell_marks": False,
    }
    monkeypatch.setenv("DICTATION_SPELL_USERS", "u1")
    assert client.get("/dictation/developer").json()["spell_marks"] is True

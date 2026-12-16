"""Keyboard pins and voice print kept on the account (dictation/keyboard-sync)."""

import base64
import struct
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from pydantic import ValidationError

from apps.dictation import routes, services
from apps.dictation.schemas import (
    MAX_CLIP_PIN_CHARS,
    MAX_EMOJI_PINS,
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

    def test_only_the_fields_sent_are_changes(self) -> None:
        data = KeyboardSyncUpdate(emoji_pins=["😀"])
        assert data.model_dump(exclude_unset=True) == {"emoji_pins": ["😀"]}


@pytest.mark.unit
class TestKeyboardSyncServices:
    async def test_first_save_creates_the_document(self) -> None:
        created = MagicMock()
        with (
            patch.object(
                services.DictationKeyboardSync, "find_one", AsyncMock(return_value=None)
            ),
            patch.object(
                services.DictationKeyboardSync,
                "create_item",
                AsyncMock(return_value=created),
            ) as create_item,
        ):
            result = await services.set_keyboard_sync(
                tenant_id="t", user_id="u", changes={"clip_pins": ["a"]}
            )
        assert result is created
        assert create_item.await_args.args[0] == {
            "tenant_id": "t",
            "user_id": "u",
            "clip_pins": ["a"],
            "version": 1,
        }

    async def test_later_save_changes_only_the_fields_sent(self) -> None:
        existing = MagicMock(version=3)
        with (
            patch.object(
                services.DictationKeyboardSync,
                "find_one",
                AsyncMock(return_value=existing),
            ),
            patch.object(
                services.DictationKeyboardSync, "update_item", AsyncMock()
            ) as update_item,
        ):
            await services.set_keyboard_sync(
                tenant_id="t", user_id="u", changes={"emoji_pins": ["😀"]}
            )
        assert update_item.await_args.args == (
            existing,
            {"emoji_pins": ["😀"], "version": 4},
        )

    async def test_clearing_the_voice_print_clears_its_model(self) -> None:
        with (
            patch.object(
                services.DictationKeyboardSync,
                "find_one",
                AsyncMock(return_value=MagicMock(version=1)),
            ),
            patch.object(
                services.DictationKeyboardSync, "update_item", AsyncMock()
            ) as update_item,
        ):
            await services.set_keyboard_sync(
                tenant_id="t", user_id="u", changes={"voice_print": None}
            )
        assert update_item.await_args.args[1] == {
            "voice_print": None,
            "voice_model": None,
            "version": 2,
        }

    async def test_delete_removes_the_document(self) -> None:
        doc = MagicMock(delete=AsyncMock())
        with patch.object(
            services.DictationKeyboardSync, "find_one", AsyncMock(return_value=doc)
        ):
            await services.delete_keyboard_sync(tenant_id="t", user_id="u")
        doc.delete.assert_awaited_once()


@pytest.mark.unit
class TestKeyboardSyncRoutes:
    async def test_nothing_saved_gives_empty_state(self) -> None:
        with patch.object(
            routes.services, "get_keyboard_sync", AsyncMock(return_value=None)
        ):
            state = await routes.get_keyboard_sync(user=_user())
        assert state.clip_pins == []
        assert state.voice_print is None
        assert state.updated_at is None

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
class TestKeyboardSyncVersion:
    async def test_stale_base_version_is_refused_without_writing(self) -> None:
        with (
            patch.object(
                services.DictationKeyboardSync,
                "find_one",
                AsyncMock(return_value=MagicMock(version=5)),
            ),
            patch.object(
                services.DictationKeyboardSync, "update_item", AsyncMock()
            ) as update_item,
            pytest.raises(services.KeyboardSyncConflictError) as caught,
        ):
            await services.set_keyboard_sync(
                tenant_id="t", user_id="u", changes={"clip_pins": []}, base_version=4
            )
        assert caught.value.version == 5
        update_item.assert_not_awaited()

    async def test_matching_base_version_writes_the_next_version(self) -> None:
        existing = MagicMock(version=5)
        with (
            patch.object(
                services.DictationKeyboardSync,
                "find_one",
                AsyncMock(return_value=existing),
            ),
            patch.object(
                services.DictationKeyboardSync, "update_item", AsyncMock()
            ) as update_item,
        ):
            await services.set_keyboard_sync(
                tenant_id="t", user_id="u", changes={"clip_pins": []}, base_version=5
            )
        assert update_item.await_args.args[1]["version"] == 6

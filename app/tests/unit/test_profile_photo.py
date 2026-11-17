"""The profile photo set through Mirza's server (USSO refuses the apps' OAuth token on /profiles/mine)."""

import json

import httpx
import pytest
from fastapi_mongo_base.core.exceptions import BaseHTTPException

from apps.dictation import profile_photo

PHOTO = "https://getmirza.ir/api/media/v1/f/01a1e873/avatar.jpg"


class USSO:
    """A fake USSO profiles API, like the real one: a profile's uid is its user's id."""

    def __init__(self, profiles: list[dict], status: int = 200):
        self.profiles = {p["uid"]: p for p in profiles}
        self.status = status
        self.calls: list[tuple[str, str, dict | None, str | None]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content) if request.content else None
        self.calls.append((
            request.method,
            request.url.path,
            body,
            request.headers.get("x-api-key"),
        ))
        if self.status != 200:
            return httpx.Response(self.status, json={"detail": "no"})
        if request.method == "GET":
            uid = request.url.path.rsplit("/", 1)[-1]
            found = self.profiles.get(uid)
            return httpx.Response(200, json=found) if found else httpx.Response(404)
        # USSO answers a PATCH with the profile it wrote, for the user in the path.
        uid = request.url.path.rsplit("/", 1)[-1]
        return httpx.Response(200, json={"uid": uid, "user_id": uid, **(body or {})})


@pytest.fixture(autouse=True)
def key(monkeypatch):
    monkeypatch.setenv("USSO_PROFILE_API_KEY", "test-key")
    monkeypatch.setenv("USSO_BASE_URL", "https://sso.test")


async def test_the_photo_is_set_and_the_rest_of_the_profile_is_kept():
    usso = USSO([
        {
            "uid": "u1",
            "user_id": "u1",
            "profile_data": {
                "first_name": "مهدی",
                "meta_data": {"prompts": ["x"]},
                "legacy": 1,
            },
        }
    ])
    assert (
        await profile_photo.set_profile_photo("u1", PHOTO, httpx.MockTransport(usso))
        == PHOTO
    )
    method, path, body, api_key = usso.calls[-1]
    assert (method, path, api_key) == ("PATCH", "/api/sso/v1/profiles/u1", "test-key")
    # Name and saved prompts go back unchanged; a field USSO would refuse is left out.
    assert body == {
        "profile_data": {
            "first_name": "مهدی",
            "meta_data": {"prompts": ["x"]},
            "avatar_url": PHOTO,
        }
    }


async def test_a_user_without_a_profile_gets_one_through_patch_never_post():
    # USSO's PATCH makes a missing profile for that user; a POST with the service key
    # would give the profile to the key's own user.
    usso = USSO([])
    await profile_photo.set_profile_photo("u2", PHOTO, httpx.MockTransport(usso))
    assert [c[0] for c in usso.calls] == ["GET", "PATCH"]
    assert usso.calls[-1][1:3] == (
        "/api/sso/v1/profiles/u2",
        {"profile_data": {"avatar_url": PHOTO}},
    )


async def test_a_profile_of_another_user_is_never_changed():
    # If USSO ever answered with someone else's profile, nothing is written.
    usso = USSO([{"uid": "u4", "user_id": "someone-else", "profile_data": {}}])
    with pytest.raises(BaseHTTPException):
        await profile_photo.set_profile_photo("u4", PHOTO, httpx.MockTransport(usso))
    assert [c[0] for c in usso.calls] == ["GET"]


@pytest.mark.parametrize(
    "url",
    [
        "https://getmirza.ir/api/media/v1/../../dashboard/x.jpg",
        "https://getmirza.ir/api/media/v1/f/%2e%2e/%2e%2e/x.jpg",
        "https://getmirza.ir/api/media/v1/f/01a1e873/..",
        "https://getmirza.ir/api/media/v1/f/01a1e873/a.jpg?x=1",
        "https://getmirza.ir/api/media/v1/f/01a1e873/a.jpg#x",
        "https://getmirza.ir/api/media/v1/f/01a1e873/a\\b.jpg",
        "https://getmirza.ir.evil.example/api/media/v1/f/01a1e873/a.jpg",
        "https://getmirza.ir/api/media/v1/f/01a1e873/sub/a.jpg",
    ],
)
async def test_a_crafted_address_is_refused(url):
    with pytest.raises(BaseHTTPException) as e:
        await profile_photo.set_profile_photo("u1", url, httpx.MockTransport(USSO([])))
    assert e.value.status_code == 400


async def test_an_answer_that_is_not_json_is_a_clear_error_not_a_crash():
    def broken(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, text="<html>")

    with pytest.raises(BaseHTTPException) as e:
        await profile_photo.set_profile_photo("u1", PHOTO, httpx.MockTransport(broken))
    assert e.value.status_code == 503
    assert (
        await profile_photo.get_profile_photo("u1", httpx.MockTransport(broken)) is None
    )


@pytest.mark.parametrize(
    "url",
    [
        "https://evil.example/x.jpg",
        "http://getmirza.ir/api/media/v1/f/a.jpg",
        "javascript:alert(1)",
    ],
)
async def test_a_photo_from_elsewhere_is_refused(url):
    with pytest.raises(BaseHTTPException) as e:
        await profile_photo.set_profile_photo("u1", url, httpx.MockTransport(USSO([])))
    assert e.value.status_code == 400


async def test_without_the_key_it_says_not_available(monkeypatch):
    monkeypatch.delenv("USSO_PROFILE_API_KEY")
    with pytest.raises(BaseHTTPException) as e:
        await profile_photo.set_profile_photo(
            "u1", PHOTO, httpx.MockTransport(USSO([]))
        )
    assert e.value.status_code == 503


async def test_a_usso_refusal_is_a_clear_error_not_a_sign_out():
    with pytest.raises(BaseHTTPException) as e:
        await profile_photo.set_profile_photo(
            "u1", PHOTO, httpx.MockTransport(USSO([], status=403))
        )
    assert e.value.status_code == 502


async def test_the_photo_is_read_back_only_for_this_user():
    usso = USSO([
        {"uid": "u1", "user_id": "u1", "profile_data": {"avatar_url": PHOTO}},
        {"uid": "u3", "user_id": "other", "profile_data": {"avatar_url": PHOTO}},
    ])
    assert (
        await profile_photo.get_profile_photo("u1", httpx.MockTransport(usso)) == PHOTO
    )
    assert (
        await profile_photo.get_profile_photo("u2", httpx.MockTransport(usso)) is None
    )
    # A profile that says it belongs to someone else is not shown.
    assert (
        await profile_photo.get_profile_photo("u3", httpx.MockTransport(usso)) is None
    )


async def test_reading_the_photo_never_fails_the_page():
    usso = USSO([], status=500)
    assert (
        await profile_photo.get_profile_photo("u1", httpx.MockTransport(usso)) is None
    )

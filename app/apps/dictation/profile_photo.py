"""
The account's profile photo, set from the apps (owner, 17 Nov 2026).

USSO refuses an OAuth access token on its own routes ("issued to an OAuth
client"), so the keyboard and Qalam apps, which sign in with OAuth, cannot
change ``/profiles/mine`` themselves. They upload the photo to Mirza's file
service (that accepts their token) and send its address here; this service
writes it to the user's profile with its own USSO key, which holds only the
profile scope (``manage:sso/usso/profile``).

USSO replaces the whole ``profile_data`` on PATCH, so name, saved prompts and
the rest are read first and sent back with the new ``avatar_url``.
"""

import logging
import os
import re
from urllib.parse import urlsplit

import httpx
from fastapi_mongo_base.core.exceptions import BaseHTTPException

from server.config import Settings

logger = logging.getLogger(__name__)

# The fields USSO's ProfileDataUpdateSchema accepts (extra="forbid" there).
PROFILE_FIELDS = ("first_name", "last_name", "avatar_url", "meta_data")
TIMEOUT = httpx.Timeout(15.0)
# <file id>/<file name> after the media base path; the name may not hide a path.
MEDIA_FILE = r"/f/[0-9A-Za-z-]{8,64}/(?!\.{1,2}$)[^/\\%?#]{1,255}"


def _error(status: int, code: str, en: str, fa: str) -> BaseHTTPException:
    return BaseHTTPException(
        status_code=status, error_code=code, detail=en, message={"en": en, "fa": fa}
    )


def check_photo_url(url: str) -> str:
    """
    Only a file on Mirza's own file service may become a profile photo.

    The address must be exactly ``https://<media host>/api/media/v1/f/<id>/<name>``
    (the form the file service returns): no query or fragment, no ``..``, no
    escapes or backslashes that a client could turn into another path.
    """
    base = urlsplit(Settings.media_public_base_url)
    parts = urlsplit(url) if isinstance(url, str) and len(url) <= 2048 else None
    ok = (
        parts is not None
        and parts.scheme == "https"
        and parts.netloc == base.netloc
        and not parts.query
        and not parts.fragment
        and re.fullmatch(re.escape(base.path.rstrip("/")) + MEDIA_FILE, parts.path)
    )
    if not ok:
        raise _error(
            400,
            "photo_url_not_ours",
            "The photo must be a file uploaded to Mirza.",
            "عکس باید فایلی باشد که در میرزا بارگذاری شده است.",
        )
    return url


class ForeignProfileError(httpx.HTTPError):
    """USSO answered with a profile of another user."""

    def __init__(self) -> None:
        """Say whose profile it was not."""
        super().__init__("profile belongs to another user")


def _check_owner(profile: dict, user_id: str) -> None:
    if profile.get("user_id") != user_id:
        raise ForeignProfileError


def merged_profile_data(stored: dict | None, avatar_url: str) -> dict:
    """Return the stored data with the new photo, keeping fields USSO accepts."""
    data = {
        k: v for k, v in (stored or {}).items() if k in PROFILE_FIELDS and v is not None
    }
    data["avatar_url"] = avatar_url
    return data


async def set_profile_photo(
    user_id: str, url: str, transport: httpx.AsyncBaseTransport | None = None
) -> str:
    """Put the photo at [url] on the user's profile and return [url]."""
    check_photo_url(url)
    key = os.getenv("USSO_PROFILE_API_KEY")
    if not key:
        logger.error("profile_photo: USSO_PROFILE_API_KEY is not set")
        raise _error(
            503,
            "profile_photo_unavailable",
            "Setting a profile photo isn't available yet.",
            "گذاشتن عکس پروفایل هنوز فعال نیست.",
        )
    base = (os.getenv("USSO_BASE_URL") or "https://sso.getmirza.ir").rstrip(
        "/"
    ) + "/api/sso/v1/profiles"
    headers = {"x-api-key": key}
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT, transport=transport) as http:
            # A profile's uid is its user's id (as in USSO's /profiles/mine); the
            # list's user_id filter is not applied by USSO, so it is not used.
            found = await http.get(f"{base}/{user_id}", headers=headers)
            if found.status_code == 404:
                # No profile yet: USSO's PATCH makes it for this user (never
                # POST: USSO gives a created profile to the key's own user).
                stored: dict = {}
            else:
                found.raise_for_status()
                profile = found.json()
                _check_owner(profile, user_id)
                stored = profile.get("profile_data") or {}
            body = {"profile_data": merged_profile_data(stored, url)}
            res = await http.patch(f"{base}/{user_id}", json=body, headers=headers)
            res.raise_for_status()
            _check_owner(res.json(), user_id)
    except httpx.HTTPStatusError as e:
        # Status only: USSO's error text can echo the profile (name, prompts).
        logger.exception(
            "profile_photo: USSO answered %s for user %s",
            e.response.status_code,
            user_id,
        )
        raise _error(
            502,
            "profile_photo_failed",
            "The photo couldn't be saved on your profile.",
            "عکس روی پروفایل ذخیره نشد.",
        ) from e
    except (httpx.HTTPError, ValueError) as e:
        # ValueError: an answer that is not JSON.
        logger.exception("profile_photo: USSO not reachable for user %s", user_id)
        raise _error(
            503,
            "profile_photo_failed",
            "The account service isn't answering; try again.",
            "سرویس حساب جواب نمی‌دهد؛ دوباره امتحان کنید.",
        ) from e
    logger.info("profile_photo: set for user %s", user_id)
    return url


async def get_profile_photo(
    user_id: str, transport: httpx.AsyncBaseTransport | None = None
) -> str | None:
    """Return the photo on the user's profile, or None (no key or photo, USSO down)."""
    key = os.getenv("USSO_PROFILE_API_KEY")
    if not key:
        return None
    base = (os.getenv("USSO_BASE_URL") or "https://sso.getmirza.ir").rstrip("/")
    try:
        async with httpx.AsyncClient(timeout=TIMEOUT, transport=transport) as http:
            res = await http.get(
                f"{base}/api/sso/v1/profiles/{user_id}", headers={"x-api-key": key}
            )
            if res.status_code == 404:
                return None
            res.raise_for_status()
            p = res.json()
    except (httpx.HTTPError, ValueError):
        logger.warning("profile_photo: could not read the photo of user %s", user_id)
        return None
    if not isinstance(p, dict):
        return None
    if p.get("user_id") != user_id:
        return None
    url = (p.get("profile_data") or {}).get("avatar_url")
    return url if isinstance(url, str) and url.startswith("https://") else None

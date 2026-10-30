"""Media links with spaces must reach the transcription provider as a valid URL (2026-10-30)."""

import re

from utils.integrations.media import provider_safe_url

SONIOX_PATTERN = re.compile(r"^https?://[^\s]+$")


def test_spaces_and_persian_name_become_a_valid_url():
    url = "https://mirza.uln.me/api/media/v1/f/01a18c31/ضبط 2026-10-30 13.12.ogg"
    fixed = provider_safe_url(url)
    assert SONIOX_PATTERN.match(fixed)
    assert fixed.startswith("https://mirza.uln.me/api/media/v1/f/01a18c31/")
    assert "%202026-10-30%2013.12.ogg" in fixed


def test_an_already_encoded_url_is_unchanged():
    url = "https://getmirza.ir/api/media/v1/f/abc/a%20b.ogg?x=1&y=2"
    assert provider_safe_url(url) == url


def test_a_plain_url_is_unchanged():
    url = "https://example.com/audio/file-1.mp3"
    assert provider_safe_url(url) == url

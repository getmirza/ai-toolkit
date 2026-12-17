"""Mirza Qalam release manifest used by GET /dictation/config."""

import httpx
import pytest

from apps.dictation import release, routes

GOOD = {
    "latest_version": "0.9.32",
    "version_code": 71,
    "min_version": "0.6.0",
    "update_url": "https://getmirza.ir/app/mirza-qalam.apk",
    "changelog": "• fixes",
    "sha256": "ab",
}


@pytest.fixture(autouse=True)
def _fresh_cache(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(release, "_cache", {"at": 0.0, "data": None})


@pytest.mark.unit
@pytest.mark.asyncio
async def test_reads_manifest(httpx_mock) -> None:
    httpx_mock.add_response(url=release.MANIFEST_URL, json=GOOD)
    out = await release.latest_release()
    assert out == {
        "latest_version": "0.9.32",
        "min_version": "0.6.0",
        "update_url": "https://getmirza.ir/app/mirza-qalam.apk",
        "changelog": "• fixes",
    }


@pytest.mark.unit
@pytest.mark.asyncio
async def test_caches_manifest(httpx_mock) -> None:
    httpx_mock.add_response(url=release.MANIFEST_URL, json=GOOD)
    await release.latest_release()
    assert (await release.latest_release())["latest_version"] == "0.9.32"
    assert len(httpx_mock.get_requests()) == 1


@pytest.mark.unit
@pytest.mark.asyncio
async def test_falls_back_when_unreachable(httpx_mock) -> None:
    httpx_mock.add_exception(httpx.ConnectError("down"), url=release.MANIFEST_URL)
    assert await release.latest_release() == release.FALLBACK


@pytest.mark.unit
@pytest.mark.asyncio
async def test_keeps_last_good_when_manifest_breaks(
    httpx_mock, monkeypatch: pytest.MonkeyPatch
) -> None:
    httpx_mock.add_response(url=release.MANIFEST_URL, json=GOOD)
    await release.latest_release()
    monkeypatch.setitem(release._cache, "at", -1e9)  # expire
    httpx_mock.add_response(url=release.MANIFEST_URL, status_code=500)
    assert (await release.latest_release())["latest_version"] == "0.9.32"


@pytest.mark.unit
@pytest.mark.asyncio
async def test_rejects_foreign_update_url(httpx_mock) -> None:
    httpx_mock.add_response(
        url=release.MANIFEST_URL,
        json={**GOOD, "update_url": "https://evil.example/x.apk"},
    )
    assert await release.latest_release() == release.FALLBACK


@pytest.mark.unit
@pytest.mark.asyncio
async def test_config_endpoint_merges_release(httpx_mock) -> None:
    httpx_mock.add_response(url=release.MANIFEST_URL, json=GOOD)
    cfg = await routes.get_app_config()
    assert cfg["latest_version"] == "0.9.32"
    assert cfg["telemetry_enabled"] is True
    assert "sha256" not in cfg


def test_the_checksum_is_passed_on_only_when_valid():
    from apps.dictation.release import _valid

    base = {"latest_version": "1.0", "update_url": "https://getmirza.ir/app/x.apk"}
    good = "AB" * 32
    assert _valid({**base, "sha256": good})["sha256"] == good.lower()
    assert "sha256" not in _valid({**base, "sha256": "nothex"})
    assert "sha256" not in _valid(base)

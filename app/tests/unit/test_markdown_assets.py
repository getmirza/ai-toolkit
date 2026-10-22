from unittest.mock import patch

import pytest

from apps.converter.markdown_assets import (
    fetch_http_image_bytes,
    resolve_markdown_images_to_bytes,
)


@pytest.mark.unit
def test_fetch_http_image_bytes_rejects_local_file_url() -> None:
    assert fetch_http_image_bytes("file:///etc/passwd") is None


@pytest.mark.unit
def test_resolve_markdown_images_to_bytes_skips_failed_downloads() -> None:
    with patch(
        "apps.converter.markdown_assets.fetch_http_image_bytes",
        side_effect=[b"png", None],
    ):
        result = resolve_markdown_images_to_bytes(
            "![ok](https://example.com/ok.png)\n\n![bad](https://example.com/bad.png)"
        )

    assert result == {"https://example.com/ok.png": b"png"}


@pytest.mark.unit
def test_failed_image_fetch_is_logged_with_a_redacted_url(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A dropped image used to be logged as ``url_ok=False`` with no URL at all."""
    import logging

    import httpx

    from apps.converter import markdown_assets

    url = "https://img.example/fig.png?X-Amz-Signature=topsecret&X-Amz-Credential=k"
    with (
        patch("apps.converter.markdown_assets.assert_safe_url"),
        patch(
            "apps.converter.markdown_assets._download",
            side_effect=httpx.ConnectError("refused"),
        ),
        patch.object(markdown_assets.logger, "disabled", False),
        caplog.at_level(logging.WARNING, logger=markdown_assets.logger.name),
    ):
        assert fetch_http_image_bytes(url) is None

    messages = [r.getMessage() for r in caplog.records]
    assert any(
        "image_fetch_failed url=https://img.example/fig.png?<redacted>" in m
        and "error=ConnectError" in m
        for m in messages
    )
    assert all("topsecret" not in m for m in messages)

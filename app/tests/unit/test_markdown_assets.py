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

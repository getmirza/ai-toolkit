from unittest.mock import patch

import pytest

from apps.ocr.document_intelligence.layout import LayoutType
from apps.ocr.document_intelligence.markdown_parser import parse_markdown


@pytest.mark.unit
def test_standalone_markdown_image_becomes_byte_backed_figure() -> None:
    with patch(
        "apps.ocr.document_intelligence.markdown_parser.fetch_http_image_bytes",
        return_value=b"image",
    ):
        document = parse_markdown("![caption](https://example.com/image.png)")

    node = document.pages[0].nodes[0]
    assert node.type == LayoutType.figure
    assert node.caption == "caption"
    assert node.asset_bytes == b"image"
    assert node.asset_path == ""


@pytest.mark.unit
def test_non_http_markdown_image_never_becomes_a_local_asset() -> None:
    document = parse_markdown("![secret](/etc/passwd)")
    node = document.pages[0].nodes[0]

    assert node.type == LayoutType.figure
    assert node.asset_bytes is None
    assert node.asset_path == ""

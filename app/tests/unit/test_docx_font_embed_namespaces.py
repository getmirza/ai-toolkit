"""Rendered DOCX packages keep standard namespaces, so every reader opens them."""

import shutil
import subprocess  # ruff: ignore[suspicious-subprocess-import] -- runs LibreOffice on a test file
import zipfile
from io import BytesIO
from pathlib import Path

import pytest

from apps.ocr.document_intelligence.ast import ASTNode, DocumentAST, PageAST
from apps.ocr.document_intelligence.layout import LayoutType
from apps.ocr.document_intelligence.renderers.docx import render_docx

_CT_ROOT = '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"'
_SOFFICE = shutil.which("soffice")


def _docx() -> bytes:
    nodes = [
        ASTNode(type=LayoutType.title, text="گزارش آزمایشی"),
        ASTNode(type=LayoutType.paragraph, text="این یک پاراگراف فارسی است."),
    ]
    ast = DocumentAST(title="t", pages=[PageAST(page_number=1, nodes=nodes)])
    return render_docx(ast).getvalue()


@pytest.mark.unit
def test_package_parts_keep_their_namespace_prefixes() -> None:
    package = zipfile.ZipFile(BytesIO(_docx()))
    content_types = package.read("[Content_Types].xml").decode()
    assert "ns0:" not in content_types
    assert _CT_ROOT in content_types
    assert 'Extension="fntdata"' in content_types
    parts = (
        "word/fontTable.xml",
        "word/settings.xml",
        "word/_rels/fontTable.xml.rels",
    )
    for part in parts:
        xml = package.read(part).decode()
        assert "ns0:" not in xml
        assert "ns1:" not in xml
    settings = package.read("word/settings.xml").decode()
    assert "<w:embedTrueTypeFonts" in settings
    assert any(n.startswith("word/fonts/") for n in package.namelist())


@pytest.mark.unit
@pytest.mark.skipif(_SOFFICE is None, reason="LibreOffice not installed")
def test_libreoffice_opens_the_rendered_docx(tmp_path: Path) -> None:
    src = tmp_path / "out.docx"
    src.write_bytes(_docx())
    command = [
        str(_SOFFICE),
        f"-env:UserInstallation=file://{tmp_path}/profile",
        "--headless",
        "--convert-to",
        "pdf",
        "--outdir",
        str(tmp_path),
        str(src),
    ]
    result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
        command, capture_output=True, text=True, timeout=180, check=False
    )
    assert (tmp_path / "out.pdf").exists(), result.stdout + result.stderr

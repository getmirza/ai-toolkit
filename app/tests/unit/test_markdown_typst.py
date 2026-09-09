from pathlib import Path
from unittest.mock import patch

import pytest

from apps.converter.strategies.markdown_pdf import markdown_text_to_pdf
from apps.converter.typst.compiler import compile_typst
from apps.converter.typst.emitter import _is_rtl_paragraph, emit_markdown


@pytest.mark.unit
def test_emit_markdown_includes_structure_images_formulas_and_rtl() -> None:
    source = emit_markdown(
        "# Report\n\nسلام دنیا\n\n![cat](https://example.com/cat.png)\n\n"
        "| A | B |\n| --- | --- |\n| 1 | 2 |\n\n$ x^2 $\n\n$$\n\\frac{1}{2}\n$$",
        image_paths={"https://example.com/cat.png": Path("assets/cat.png")},
    )

    assert "= Report" in source
    assert '#image("assets/cat.png")' in source
    assert '#import "@preview/mitex:0.2.7": mitex' in source
    assert "0.2.4" not in source
    assert "#mitex(" in source
    assert "text(dir: rtl)" in source
    assert "#par(dir: rtl)" not in source
    assert "table(" in source


@pytest.mark.unit
def test_emit_markdown_raw_formulas_skips_mitex_import() -> None:
    source = emit_markdown("سلام $ x^2 $\n", raw_formulas=True)
    assert "@preview/mitex" not in source
    assert "#mitex(" not in source
    assert '#text(" x^2 ")' in source


@pytest.mark.unit
def test_emit_markdown_code_lists_and_multiline_paragraph() -> None:
    """Code fences, list markers, and wrapped paragraphs are Typst-native."""
    source = emit_markdown(
        "```\nprint(1)\n```\n\n"
        "- item one\n"
        "1. numbered\n\n"
        "line one\nline two continues\n"
    )

    assert "```\nprint(1)\n```" in source
    assert "- item one" in source
    assert "+ numbered" in source
    assert "line one line two continues" in source


@pytest.mark.unit
def test_rtl_paragraph_ignores_digit_only_text() -> None:
    assert _is_rtl_paragraph("123 456") is False
    assert _is_rtl_paragraph("") is False


@pytest.mark.unit
def test_compile_typst_uses_root_and_output(tmp_path: Path) -> None:
    typ = tmp_path / "doc.typ"
    output = tmp_path / "out.pdf"
    typ.write_text("= Test", encoding="utf-8")
    with patch("apps.converter.typst.compiler.subprocess.run") as run:
        run.return_value.returncode = 0
        compile_typst(typ, output, workdir=tmp_path)

    assert run.call_args.args[0] == [
        "typst",
        "compile",
        "--root",
        str(tmp_path),
        str(typ),
        str(output),
    ]


@pytest.mark.unit
def test_markdown_pdf_strategy_routes_through_typst(tmp_path: Path) -> None:
    with patch(
        "apps.converter.strategies.markdown_pdf.compile_markdown_to_pdf",
        return_value=b"%PDF-typst",
    ) as compile_pdf:
        result = markdown_text_to_pdf("# Report", title="Report")

    assert result == b"%PDF-typst"
    compile_pdf.assert_called_once()

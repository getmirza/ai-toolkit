import shutil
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
    assert '#text(dir: ltr, " x^2 ")' in source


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


@pytest.mark.unit
def test_plain_text_never_turns_into_typst_syntax() -> None:
    # 2026-11-04: a translated title held a "@Manhwa_Weebs" handle; Typst read
    # "@..." as a reference to a missing label and the PDF was never made.
    source = emit_markdown(
        "# ترجمه-[029] The Shepherd Wizard [@Manhwa_Weebs]\n\n"
        "price $5 for #1 <draft> `x` a~b\n\n"
        "| @a | b] |\n| --- | --- |\n| snake_case | c |\n"
    )

    assert r"\@Manhwa\_Weebs" in source
    assert r"\$5" in source
    assert r"\#1" in source
    assert r"\<draft\>" in source
    assert r"\`x\`" in source
    assert r"a\~b" in source
    assert r"[\@a]" in source
    assert r"[b\]]" in source
    assert r"snake\_case" in source


@pytest.mark.unit
def test_markdown_emphasis_and_formulas_still_work() -> None:
    source = emit_markdown("an _italic_ word and *bold* with $ x^2 $\n")

    assert "_italic_" in source
    assert "*bold*" in source
    assert "#mitex(" in source


@pytest.mark.unit
@pytest.mark.skipif(shutil.which("typst") is None, reason="needs the typst binary")
def test_a_title_with_a_handle_compiles_to_pdf(tmp_path: Path) -> None:
    typ = tmp_path / "doc.typ"
    out = tmp_path / "doc.pdf"
    typ.write_text(
        emit_markdown(
            "# ترجمه-[029] [MW] The Shepherd Wizard [@Manhwa_Weebs]\n\n"
            "price $5 for #1 <draft> a~b snake_case\n",
            raw_formulas=True,
        ),
        encoding="utf-8",
    )

    compile_typst(typ, out, workdir=tmp_path)

    assert out.read_bytes().startswith(b"%PDF")


# 2026-12-15 (MIRZA-BOT-27): a translated puzzle book had lines such as
# "*«مجاور» یعنی ..." where "*" is a footnote mark with no closing "*". Typst
# read it as an unclosed bold and the PDF was never made, on every retry.
UNPAIRED_STAR_LINES = (
    "*«مجاور» یعنی در سمت چپ، راست، بالا یا پایین، در همان اتاق\n\n"
    "- *«مجاور» = در همان اتاق\n\n"
    "a * b and a _ c\n\n"
    "# *heading\n\n"
    "| *cell | b |\n| --- | --- |\n| x | y |\n"
)


@pytest.mark.unit
def test_an_unpaired_emphasis_mark_stays_text() -> None:
    source = emit_markdown(UNPAIRED_STAR_LINES, raw_formulas=True)

    assert r"[\*«مجاور» یعنی" in source
    assert r"- \*«مجاور»" in source
    assert r"a \* b and a \_ c" in source
    assert r"= \*heading" in source
    assert r"[\*cell]" in source


@pytest.mark.unit
def test_paired_emphasis_next_to_an_unpaired_mark_is_kept() -> None:
    source = emit_markdown("*bold* and a lone * here, $x$ and *a $y$ b*\n")

    # The last "*" of an odd run is the unpaired one; earlier pairs stay
    # emphasis, also when a pair spans a formula.
    assert r"*bold* and a lone \* here" in source
    assert "*a #mitex(" in source
    assert ") b*" in source


@pytest.mark.unit
@pytest.mark.skipif(shutil.which("typst") is None, reason="needs the typst binary")
def test_an_unpaired_star_compiles_to_pdf(tmp_path: Path) -> None:
    typ = tmp_path / "doc.typ"
    out = tmp_path / "doc.pdf"
    typ.write_text(
        emit_markdown(UNPAIRED_STAR_LINES, raw_formulas=True), encoding="utf-8"
    )

    compile_typst(typ, out, workdir=tmp_path)

    assert out.read_bytes().startswith(b"%PDF")


@pytest.mark.unit
def test_persian_document_lists_and_headings_are_right_to_left() -> None:
    source = emit_markdown("## عنوان\n\n- انگل (Parasite): مهمان ناخوانده در بدن میزبان زندگی می‌کند\n\nHello world\n")
    assert source.index("#set text(dir: rtl") < source.index("== ")
    assert "#text(dir: ltr)[Hello world]" in source
    assert "#set text(dir: rtl" not in emit_markdown("- English item\n")


@pytest.mark.unit
def test_document_direction_follows_the_prose_not_code_or_a_title() -> None:
    code = "```\n" + "print(value)\n" * 40 + "```"
    assert "#set text(dir: rtl" in emit_markdown(f"متن فارسی است\n\n{code}\n")
    english = "# گزارش\n\n" + "This report is written in English. " * 5
    assert "#set text(dir: rtl" not in emit_markdown(english)


@pytest.mark.unit
def test_persian_document_with_code_compiles() -> None:
    pdf = markdown_text_to_pdf(
        "## نمونه\n\n- تابع `foo(bar);` را صدا بزن\n\n```\nfoo(bar);\n```\n"
    )
    assert pdf.startswith(b"%PDF")

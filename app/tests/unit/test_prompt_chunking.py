"""Unit tests for splitting long content into ordered chunks."""

import pytest

from apps.language.promptic.engine.chunking import split_into_chunks


@pytest.mark.unit
class TestSplitIntoChunks:
    """Tests for split_into_chunks."""

    def test_empty_content_returns_no_chunks(self) -> None:
        assert split_into_chunks("", max_chars=100) == []

    def test_short_content_returns_single_chunk(self) -> None:
        assert split_into_chunks("hello world", max_chars=100) == ["hello world"]

    def test_packs_multiple_short_paragraphs_into_one_chunk(self) -> None:
        content = "para one\n\npara two\n\npara three"
        chunks = split_into_chunks(content, max_chars=1000)
        assert chunks == [content]

    def test_splits_along_paragraph_boundaries_when_over_budget(self) -> None:
        para_a = "A" * 100
        para_b = "B" * 100
        para_c = "C" * 100
        content = f"{para_a}\n\n{para_b}\n\n{para_c}"

        chunks = split_into_chunks(content, max_chars=150)

        assert chunks == [para_a, para_b, para_c]

    def test_combines_paragraphs_that_fit_together(self) -> None:
        para_a = "A" * 100
        para_b = "B" * 100
        para_c = "C" * 100
        content = f"{para_a}\n\n{para_b}\n\n{para_c}"

        chunks = split_into_chunks(content, max_chars=250)

        assert chunks == [f"{para_a}\n\n{para_b}", para_c]

    def test_no_chunk_exceeds_max_chars_except_a_single_oversized_paragraph(
        self,
    ) -> None:
        content = "\n\n".join(f"paragraph {i} " + "x" * 50 for i in range(30))

        chunks = split_into_chunks(content, max_chars=200)

        assert all(len(c) <= 200 for c in chunks)

    def test_hard_splits_a_single_paragraph_larger_than_max_chars(self) -> None:
        huge_paragraph = "x" * 500

        chunks = split_into_chunks(huge_paragraph, max_chars=200)

        assert chunks == ["x" * 200, "x" * 200, "x" * 100]

    def test_oversized_paragraph_flushes_pending_chunk_first(self) -> None:
        small = "small paragraph"
        huge = "y" * 300
        content = f"{small}\n\n{huge}"

        chunks = split_into_chunks(content, max_chars=200)

        assert chunks[0] == small
        assert "".join(chunks[1:]) == huge

    def test_fenced_code_with_blank_lines_stays_in_one_chunk(self) -> None:
        fence = "```python\nfirst = 1\n\nsecond = 2\n```"
        content = f"introduction\n\n{fence}\n\nconclusion"

        chunks = split_into_chunks(content, max_chars=42)

        assert chunks == ["introduction", fence, "conclusion"]

    def test_oversized_fence_flushes_pending_chunk_before_hard_split(self) -> None:
        pending = "intro"
        fence = f"```text\n{'x' * 45}\n\n{'y' * 45}\n```"
        content = f"{pending}\n\n{fence}"

        chunks = split_into_chunks(content, max_chars=40)

        assert chunks[0] == pending
        assert "".join(chunks[1:]) == fence
        assert all(len(chunk) <= 40 for chunk in chunks)

    def test_does_not_mix_two_long_h1_sections(self) -> None:
        chapter_one = "# Ch1\n\n" + "a" * (8000 - len("# Ch1\n\n"))
        chapter_two = "# Ch2\n\n" + "b" * (8000 - len("# Ch2\n\n"))
        content = f"{chapter_one}\n\n{chapter_two}"

        chunks = split_into_chunks(content, max_chars=12000)

        assert chunks == [chapter_one, chapter_two]

    def test_packs_short_h1_sections_together(self) -> None:
        section_one = "# One\n\n" + "a" * 20
        section_two = "# Two\n\n" + "b" * 20
        section_three = "# Three\n\n" + "c" * 50
        content = "\n\n".join((section_one, section_two, section_three))

        chunks = split_into_chunks(content, max_chars=60)

        assert chunks == [f"{section_one}\n\n{section_two}", section_three]

    def test_splits_at_h2_when_it_does_not_fit_under_long_h1(self) -> None:
        h1_content = "# Main\n\n" + "a" * 70
        h2_section = "## Details\n\n" + "b" * 40
        content = f"{h1_content}\n\n{h2_section}"

        chunks = split_into_chunks(content, max_chars=100)

        assert chunks == [h1_content, h2_section]

    def test_mid_paragraph_heading_preserves_single_newline_when_packed(
        self,
    ) -> None:
        first_section = "lead text\n# Title\nbody text"
        next_section = "# Next\n\n" + "x" * 45
        content = f"{first_section}\n\n{next_section}"

        chunks = split_into_chunks(content, max_chars=55)

        assert chunks == [first_section, next_section]

    def test_mid_paragraph_heading_starts_next_chunk_when_section_does_not_fit(
        self,
    ) -> None:
        prefix = "a" * 35
        section = "# Title\n" + "b" * 30
        content = f"{prefix}\n{section}"

        chunks = split_into_chunks(content, max_chars=50)

        assert chunks == [prefix, section]

    def test_structured_chunks_never_exceed_max_chars(self) -> None:
        fence = f"```text\n{'x' * 80}\n```"
        content = f"# One\n\n{'a' * 45}\n\n## Code\n\n{fence}"

        chunks = split_into_chunks(content, max_chars=50)

        assert all(len(chunk) <= 50 for chunk in chunks)

    def test_reassembling_chunks_preserves_all_content(self) -> None:
        paragraphs = [f"paragraph number {i} with some text" for i in range(20)]
        content = "\n\n".join(paragraphs)

        chunks = split_into_chunks(content, max_chars=120)

        # every paragraph must appear intact in exactly one chunk
        joined = "\n\n".join(chunks)
        for para in paragraphs:
            assert para in joined

    def test_chunk_order_is_preserved(self) -> None:
        paragraphs = [f"p{i}" * 30 for i in range(10)]
        content = "\n\n".join(paragraphs)

        chunks = split_into_chunks(content, max_chars=100)

        # first paragraph must appear before the last one, across chunks
        joined = "".join(chunks)
        assert joined.index(paragraphs[0]) < joined.index(paragraphs[-1])

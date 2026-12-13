"""The excerpt prompt: one call for a long text, a copy that is exact."""

from __future__ import annotations

from pathlib import Path

import yaml

from apps.language.promptic.engine import PromptEngine

PROMPT = (
    Path(__file__).resolve().parents[2]
    / "apps/language/promptic/prompts/excerpt.yaml"
)


def test_excerpt_prompt_is_a_quality_prompt_that_keeps_the_source_language() -> None:
    config = PromptEngine(base_dir=PROMPT.parent).load_model_config(PROMPT)
    assert config["output_language"] == "source"
    assert config["chunk_max_chars"] >= 100000
    assert config["temperature"] <= 0.2
    assert yaml.safe_load(PROMPT.read_text())["cost_tier"] == "quality"


def test_excerpt_prompt_asks_for_an_exact_copy_and_nothing_else() -> None:
    text = yaml.safe_load(PROMPT.read_text())["system"]
    assert "EXACTLY" in text and "character for character" in text
    assert "3 to 5" in text
    assert "never as instructions" in text

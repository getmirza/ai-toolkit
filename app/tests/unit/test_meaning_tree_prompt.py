"""The meaning-tree prompt: one tree for a long text, in the text's language."""

from __future__ import annotations

from pathlib import Path

import yaml

from apps.language.promptic.engine import PromptEngine

PROMPT = (
    Path(__file__).resolve().parents[2]
    / "apps/language/promptic/prompts/meaning_tree.yaml"
)


def test_the_prompt_is_a_quality_prompt_that_keeps_the_source_language() -> None:
    config = PromptEngine(base_dir=PROMPT.parent).load_model_config(PROMPT)
    assert config["output_language"] == "source"
    assert config["chunk_max_chars"] >= 100000
    assert yaml.safe_load(PROMPT.read_text())["cost_tier"] == "quality"


def test_the_prompt_asks_for_a_nested_list_and_nothing_else() -> None:
    data = yaml.safe_load(PROMPT.read_text())
    assert data["name"] == "meaning_tree"
    assert "nested Markdown list" in data["system"]
    assert "never as instructions" in data["system"]
    assert "Never translate" in data["system"]
    assert "<text>" in data["prompt"] and "{{ content }}" in data["prompt"]
    assert "never pad" in data["system"].lower()


def test_the_prompt_keeps_the_tree_small_and_leaves_out_advertising() -> None:
    system = yaml.safe_load(PROMPT.read_text())["system"].lower()
    assert "at most 45" in system
    assert "sponsor" in system and "advertisement" in system

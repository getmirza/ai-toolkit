"""Prompt rendering must not crash on user-supplied variable names."""

from pathlib import Path

import pytest

from apps.language.promptic.engine.engine import PromptEngine

PROMPT = (
    "task:\n"
    "  system:\n"
    "    persona: You are a helpful assistant\n"
    "  user: 'value={{ name }}'\n"
)


@pytest.mark.unit
@pytest.mark.parametrize("key", ["self", "args", "kwargs"])
def test_generate_accepts_reserved_python_names(tmp_path: Path, key: str) -> None:
    """
    A context key named like a Python parameter must not break rendering.

    ``Template.render(**ctx)`` raised ``TypeError: got multiple values for
    argument 'self'`` when user input contained a ``self`` key.
    """
    prompt_file = tmp_path / "p.yaml"
    prompt_file.write_text(PROMPT)
    engine = PromptEngine(base_dir=tmp_path)

    _system, user, _fmt = engine.generate(prompt_file, {key: "x", "name": "ok"})

    assert "value=ok" in user

"""Typst subprocess wrapper."""

from __future__ import annotations

import subprocess  # ruff: ignore[suspicious-subprocess-import]
from pathlib import Path


class TypstCompileError(RuntimeError):
    """Raised when Typst cannot compile the generated source."""


def compile_typst(typst_path: Path, output_path: Path, *, workdir: Path) -> None:
    """Compile a Typst source file with its work directory as the root."""
    try:
        result = subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true]
            [  # ruff: ignore[start-process-with-partial-path]
                "typst",
                "compile",
                "--root",
                str(workdir),
                str(typst_path),
                str(output_path),
            ],
            check=False,
            capture_output=True,
            text=True,
        )
    except FileNotFoundError as exc:
        raise TypstCompileError from exc
    if result.returncode:
        raise TypstCompileError(result.stderr or "Typst compilation failed")

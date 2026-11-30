"""
Every ``Settings.<name>`` the app reads must exist on ``server.config.Settings``.

2026-11-30 (GlitchTip AI-TOOLKIT-30): the running image paired 0.1.177 code with
an older ``server/config.py`` that lacked ``transcribe_timed_notes_enabled``.
Every «جزوه» request then failed with AttributeError at run time. A missing
setting is only found when its code path runs, so check all of them here.
"""

import re
from pathlib import Path

from server.config import Settings

APP_DIR = Path(__file__).resolve().parents[2]
IMPORT = "from server.config import Settings"
# Not after a dot: ``BaseEntity.Settings.indexes`` is a model's own inner class.
ATTRIBUTE = re.compile(r"(?<![\w.])Settings\.([A-Za-z_]\w*)")


def _settings_reads() -> dict[str, list[str]]:
    """Map each attribute read on ``Settings`` to the files that read it."""
    reads: dict[str, list[str]] = {}
    for path in APP_DIR.rglob("*.py"):
        relative = path.relative_to(APP_DIR)
        if relative.parts[0] in {".venv", "tests"}:
            continue
        text = path.read_text(encoding="utf-8")
        # Only modules that use this Settings class (others may have their own).
        if IMPORT not in text:
            continue
        for name in ATTRIBUTE.findall(text):
            reads.setdefault(name, []).append(str(relative))
    return reads


def test_scan_finds_settings_reads():
    assert "transcribe_timed_notes_enabled" in _settings_reads()


def test_every_settings_read_is_defined():
    missing = {
        name: files
        for name, files in _settings_reads().items()
        if not hasattr(Settings, name)
    }
    assert missing == {}, f"Settings lacks attributes read by the app: {missing}"

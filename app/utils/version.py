"""Installed application version and build revision, for logs and Sentry."""

from __future__ import annotations

import os
import re
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _pkg_version

_PACKAGE_NAME = "ai-tools"
# Set at image build time: Dockerfile ``ARG GIT_SHA`` -> ``ENV APP_GIT_SHA``.
REVISION_ENV = "APP_GIT_SHA"
_REVISION_RE = re.compile(r"[0-9a-fA-F]{7,40}")


def app_version() -> str:
    """Return the installed ai-toolkit package version (pyproject.toml)."""
    try:
        return _pkg_version(_PACKAGE_NAME)
    except PackageNotFoundError:
        return "unknown"


def app_revision() -> str | None:
    """Return the git commit the image was built from, or None when unknown."""
    raw = os.environ.get(REVISION_ENV, "").strip()
    if not _REVISION_RE.fullmatch(raw):
        return None
    return raw.lower()[:12]


def release_name() -> str:
    """Return ``<version>+<revision>`` (or just the version without a revision)."""
    revision = app_revision()
    version = app_version()
    return f"{version}+{revision}" if revision else version

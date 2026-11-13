"""
Regression: tokens whose ``aud`` claim is a list must authenticate.

USSO issues tokens with ``aud = [client_id, "https://getmirza.ir/mcp"]`` for
dynamically registered MCP clients (Claude, ChatGPT connectors). usso < 0.33.6
only accepted a string ``aud``, so every connector call failed with 422.
"""

import base64
import importlib.metadata
import json
import time
from unittest.mock import patch

import pytest
import usso_jwt.schemas
from packaging.version import Version

from utils.usso import get_usso


def _b64(data: dict) -> str:
    raw = json.dumps(data).encode()
    return base64.urlsafe_b64encode(raw).rstrip(b"=").decode()


def _token(aud: object) -> str:
    now = int(time.time())
    payload = {
        "sub": "u_123",
        "iss": "https://sso.getmirza.ir",
        "aud": aud,
        "token_type": "access",
        "iat": now,
        "exp": now + 600,
        "tenant_id": "t_1",
    }
    header = {"alg": "EdDSA", "typ": "JWT", "kid": "test"}
    return f"{_b64(header)}.{_b64(payload)}.c2ln"


@pytest.mark.parametrize(
    "aud",
    [
        ["client_abc", "https://getmirza.ir/mcp"],
        "https://getmirza.ir/mcp",
    ],
)
def test_token_with_list_or_string_aud_is_accepted(aud: object) -> None:
    # This case is not flaky: it fails only in an environment with an old
    # usso (for example a .venv not synced since usso>=0.33.6 was required).
    # Say so plainly instead of a pydantic "string_type" error.
    installed = importlib.metadata.version("usso")
    assert not isinstance(aud, list) or Version(installed) >= Version("0.33.6"), (
        f"usso {installed} is installed; 0.33.6+ is required for a list aud. "
        "Run `uv sync --dev` in app/."
    )
    # Signature checking is usso_jwt's job; here we check that the claims
    # reach ai-toolkit as a user instead of failing validation.
    with patch.object(usso_jwt.schemas.JWT, "verify", return_value=True):
        user = get_usso(raise_exception=True).user_data_from_token(_token(aud))

    assert user is not None
    assert user.uid == "u_123"
    assert user.aud == aud

"""Test stacks share Docker networks with production, so their names must differ."""

from pathlib import Path

import pytest
import yaml

DEPLOY = Path(__file__).resolve().parents[3] / "deploy"
# Host names production services call each other by on the shared networks.
PRODUCTION_HOSTS = {
    "ai-toolkit",
    "ai-toolkit-app-1",
    "cobalt",
    "iran-egress",
    "media",
    "mirza-bot",
    "mirza-bot-app-1",
    "mongo",
    "redis",
    "saas",
    "shop",
    "stt-shenava",
    "stt-shenava-2",
    "stt-shenava-3",
    "usso-app",
    "usso-app-1",
}


def _hosts(stack: dict) -> set[str]:
    """Every DNS name Compose gives the stack: service keys, container names, aliases."""
    hosts = set()
    for key, service in stack["services"].items():
        hosts |= {key, service.get("container_name", key)}
        networks = service.get("networks") or {}
        if isinstance(networks, dict):
            for options in networks.values():
                hosts |= set((options or {}).get("aliases", []))
    return hosts


@pytest.mark.parametrize(
    "path", sorted(DEPLOY.glob("test-*/compose.yml")), ids=lambda p: p.parent.name
)
def test_test_stack_does_not_answer_to_a_production_name(path: Path) -> None:
    """MIRZA-BOT-2N: the production bot sent a user's audio to a test ai-toolkit."""
    clash = _hosts(yaml.safe_load(path.read_text())) & PRODUCTION_HOSTS
    assert not clash

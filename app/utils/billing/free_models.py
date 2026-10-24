"""Which text models cost nothing: the $0 entries of the model price table."""

import logging
from functools import cache
from pathlib import Path

import yaml

from server.config import Settings

logger = logging.getLogger(__name__)

# Ids that were free before the price table existed (platform-credits
# fallback): OpenRouter ``:free`` models and its free router.
_LEGACY_FREE_SUFFIX = ":free"
_LEGACY_FREE_IDS = frozenset({"openrouter/free"})


def price_table_path() -> Path:
    """Return the path of promptic's model price table (part of the image)."""
    return Path(Settings.base_dir) / "apps/language/promptic/model_prices.yaml"


def zero_priced_models(path: Path | None = None) -> frozenset[str]:
    """
    Return the ids listed at $0 input and $0 output in the price table.

    A missing or unreadable table yields an empty set (nothing extra is
    free), so billing never breaks on it.
    """
    return _zero_priced_models(path or price_table_path())


@cache
def _zero_priced_models(path: Path) -> frozenset[str]:
    try:
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError):
        logger.warning("model_prices.unreadable path=%s", path)
        return frozenset()
    models = data.get("models") if isinstance(data, dict) else None
    if not isinstance(models, dict):
        return frozenset()
    return frozenset(
        model
        for model, price in models.items()
        if isinstance(price, dict)
        and price.get("input") == 0
        and price.get("output") == 0
    )


def is_free_model(model: object) -> bool:
    """Return True for a model the platform pays nothing for."""
    if not isinstance(model, str) or not model:
        return False
    if model.endswith(_LEGACY_FREE_SUFFIX) or model in _LEGACY_FREE_IDS:
        return True
    return model in zero_priced_models()

"""
Mirza's own transcription model names, kept apart from the providers behind them.

Providers change behind the scenes (Soniox is hedged by Shenava after 60 s),
so a provider name in a response could be untrue. Clients pick a stable name:

* ``mirza-stt``: the standard tier, all languages (today ``soniox``).
* ``mirza-stt-economy``: the economy tier, Persian and English at one tenth of
  the price; other languages move to the standard tier at the standard price
  (see ``economy.py``).

* ``mirza-stt-tiny``: Telegram's open TinyASR models on our own servers, one
  small model for each of about 75 languages, at the economy price. The caller may name the
  ``language``; else it is heard. Nothing moves to another tier: a language
  without a model is refused (``GET /openai/v1/models`` lists them).

The old ``provider`` values and provider-style model ids keep working. The name
is independent of the queue lane (``lane.py``).
"""

from typing import Final

MIRZA_STT: Final = "mirza-stt"
MIRZA_STT_ECONOMY: Final = "mirza-stt-economy"
MIRZA_STT_TINY: Final = "mirza-stt-tiny"
STANDARD_PROVIDER: Final = "soniox"
ECONOMY_PROVIDER: Final = "shenava"

# Public name -> the provider (price tier) that serves it.
PROVIDER_OF_NAME: Final = {
    MIRZA_STT: STANDARD_PROVIDER,
    MIRZA_STT_ECONOMY: ECONOMY_PROVIDER,
    MIRZA_STT_TINY: ECONOMY_PROVIDER,
}
# The name of a request that gives only a provider.
NAME_OF_PROVIDER: Final = {
    STANDARD_PROVIDER: MIRZA_STT,
    ECONOMY_PROVIDER: MIRZA_STT_ECONOMY,
}


def is_name(model: str | None) -> bool:
    """Return True when ``model`` is one of the Mirza names."""
    return isinstance(model, str) and model.strip().lower() in PROVIDER_OF_NAME


def resolve(provider: str, model: str | None) -> tuple[str, str | None, str | None]:
    """
    Return ``(provider, model, mirza_name)`` for a task create request.

    A Mirza name in ``model`` picks the provider and is dropped from ``model``
    (the engine fills the real one in later). The default provider ``soniox``
    yields to the name; naming a different provider as well is a conflict.
    Without a name the request is unchanged and ``mirza_name`` is the name of
    the tier the provider serves (None for a provider we do not know).
    """
    if is_name(model):
        name = str(model).strip().lower()
        wanted = PROVIDER_OF_NAME[name]
        if provider not in {STANDARD_PROVIDER, wanted}:
            msg = f"model {name} cannot be combined with provider {provider}"
            raise ValueError(msg)
        return wanted, None, name
    return provider, model, NAME_OF_PROVIDER.get(provider)

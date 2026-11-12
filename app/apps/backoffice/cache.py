"""A small in-process cache: entries expire after ``ttl`` seconds, LRU-bounded."""

from __future__ import annotations

import time
from collections import OrderedDict


class TTLCache[K, V]:
    """Least-recently-used entries are dropped first when ``maxsize`` is passed."""

    def __init__(self, *, maxsize: int, ttl: float) -> None:
        """Create an empty cache holding at most ``maxsize`` entries."""
        self.maxsize = maxsize
        self.ttl = ttl
        self._data: OrderedDict[K, tuple[float, V]] = OrderedDict()

    def get(self, key: K) -> V | None:
        """Return the value while it is fresh, else None (expired entries go)."""
        entry = self._data.get(key)
        if entry is None:
            return None
        expires, value = entry
        if expires <= time.monotonic():
            del self._data[key]
            return None
        self._data.move_to_end(key)
        return value

    def set(self, key: K, value: V) -> V:
        """Store ``value``, evicting the least recently used entries if full."""
        self._data[key] = (time.monotonic() + self.ttl, value)
        self._data.move_to_end(key)
        while len(self._data) > self.maxsize:
            self._data.popitem(last=False)
        return value

    def clear(self) -> None:
        """Drop every entry (tests and explicit invalidation)."""
        self._data.clear()

    def __len__(self) -> int:
        """Return the number of stored entries, fresh or not."""
        return len(self._data)

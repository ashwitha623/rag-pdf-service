"""Async-safe in-memory LRU cache with per-entry TTL.

Used to cache final answers so a repeated question costs zero LLM / embedding calls.
Swap for Redis behind the same interface when running multiple replicas.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

V = TypeVar("V")


def make_cache_key(*parts: Any) -> str:
    """Stable, fixed-length key from arbitrary JSON-serialisable parts."""
    raw = json.dumps(parts, sort_keys=True, default=str, separators=(",", ":"))
    return hashlib.sha256(raw.encode()).hexdigest()


@dataclass
class CacheStats:
    hits: int = 0
    misses: int = 0
    evictions: int = 0

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return round(self.hits / total, 4) if total else 0.0


class AsyncTTLCache(Generic[V]):
    """LRU eviction (O(1) via OrderedDict) + lazy TTL expiry, guarded by an asyncio.Lock."""

    def __init__(
        self,
        max_entries: int,
        ttl_seconds: float,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        self._max_entries = max_entries
        self._ttl = ttl_seconds
        self._clock = clock
        self._data: OrderedDict[str, tuple[float, V]] = OrderedDict()
        self._lock = asyncio.Lock()
        self.stats = CacheStats()

    async def get(self, key: str) -> V | None:
        async with self._lock:
            item = self._data.get(key)
            if item is None:
                self.stats.misses += 1
                return None
            expires_at, value = item
            if expires_at <= self._clock():
                del self._data[key]
                self.stats.misses += 1
                return None
            self._data.move_to_end(key)  # mark as most recently used
            self.stats.hits += 1
            return value

    async def set(self, key: str, value: V) -> None:
        async with self._lock:
            self._data[key] = (self._clock() + self._ttl, value)
            self._data.move_to_end(key)
            while len(self._data) > self._max_entries:
                self._data.popitem(last=False)
                self.stats.evictions += 1

    async def clear(self) -> None:
        async with self._lock:
            self._data.clear()

    def __len__(self) -> int:
        return len(self._data)

    def snapshot(self) -> dict[str, Any]:
        return {
            "size": len(self._data),
            "max_entries": self._max_entries,
            "hits": self.stats.hits,
            "misses": self.stats.misses,
            "evictions": self.stats.evictions,
            "hit_rate": self.stats.hit_rate,
        }

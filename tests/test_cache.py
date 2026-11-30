from app.core.cache import AsyncTTLCache, make_cache_key


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


async def test_set_and_get_roundtrip():
    cache: AsyncTTLCache[str] = AsyncTTLCache(max_entries=10, ttl_seconds=60)
    await cache.set("k", "v")
    assert await cache.get("k") == "v"
    assert cache.stats.hits == 1


async def test_miss_is_counted():
    cache: AsyncTTLCache[str] = AsyncTTLCache(max_entries=10, ttl_seconds=60)
    assert await cache.get("absent") is None
    assert cache.stats.misses == 1


async def test_entries_expire_after_ttl():
    clock = FakeClock()
    cache: AsyncTTLCache[str] = AsyncTTLCache(max_entries=10, ttl_seconds=5, clock=clock)
    await cache.set("k", "v")
    clock.now = 4.9
    assert await cache.get("k") == "v"
    clock.now = 5.0
    assert await cache.get("k") is None
    assert len(cache) == 0


async def test_least_recently_used_entry_is_evicted():
    cache: AsyncTTLCache[int] = AsyncTTLCache(max_entries=2, ttl_seconds=60)
    await cache.set("a", 1)
    await cache.set("b", 2)
    await cache.get("a")  # "a" becomes most recently used
    await cache.set("c", 3)  # evicts "b"
    assert await cache.get("b") is None
    assert await cache.get("a") == 1
    assert await cache.get("c") == 3
    assert cache.stats.evictions == 1


async def test_clear_empties_cache():
    cache: AsyncTTLCache[int] = AsyncTTLCache(max_entries=2, ttl_seconds=60)
    await cache.set("a", 1)
    await cache.clear()
    assert len(cache) == 0


def test_cache_key_is_stable_and_order_sensitive():
    assert make_cache_key("q", 4, 1) == make_cache_key("q", 4, 1)
    assert make_cache_key("q", 4, 1) != make_cache_key("q", 4, 2)
    assert len(make_cache_key("anything")) == 64

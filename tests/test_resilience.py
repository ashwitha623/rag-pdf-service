import pytest

from app.core.metrics import MetricsRegistry
from app.core.resilience import retry_async, timed


async def test_retry_succeeds_after_transient_failures():
    calls = 0

    @retry_async(attempts=3, base_delay=0)
    async def flaky() -> str:
        nonlocal calls
        calls += 1
        if calls < 3:
            raise ConnectionError("blip")
        return "ok"

    assert await flaky() == "ok"
    assert calls == 3


async def test_retry_gives_up_and_reraises():
    calls = 0

    @retry_async(attempts=2, base_delay=0)
    async def always_fails() -> None:
        nonlocal calls
        calls += 1
        raise TimeoutError("slow")

    with pytest.raises(TimeoutError):
        await always_fails()
    assert calls == 2


async def test_retry_does_not_retry_unlisted_errors():
    calls = 0

    @retry_async(attempts=5, base_delay=0, retry_on=(ConnectionError,))
    async def bad_input() -> None:
        nonlocal calls
        calls += 1
        raise ValueError("permanent")

    with pytest.raises(ValueError):
        await bad_input()
    assert calls == 1


def test_retry_rejects_zero_attempts():
    with pytest.raises(ValueError):
        retry_async(attempts=0)


async def test_timed_records_latency_even_on_failure():
    metrics = MetricsRegistry()

    @timed(metrics, "op_ms")
    async def boom() -> None:
        raise RuntimeError

    with pytest.raises(RuntimeError):
        await boom()
    assert metrics.snapshot()["latency"]["op_ms"]["count"] == 1

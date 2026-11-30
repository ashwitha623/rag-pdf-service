"""Minimal in-process metrics: counters and latency summaries (p50/p95/max).

Exposed at GET /api/v1/metrics. In production you would export the same numbers
to Prometheus/OpenTelemetry; the call sites would not change.
"""

from __future__ import annotations

import threading
from collections import defaultdict, deque
from typing import Any


def _percentile(sorted_values: list[float], pct: float) -> float:
    if not sorted_values:
        return 0.0
    idx = min(len(sorted_values) - 1, round(pct / 100 * (len(sorted_values) - 1)))
    return sorted_values[idx]


class MetricsRegistry:
    def __init__(self, window: int = 1000) -> None:
        self._lock = threading.Lock()  # also touched from worker threads
        self._counters: dict[str, int] = defaultdict(int)
        self._latencies: dict[str, deque[float]] = defaultdict(lambda: deque(maxlen=window))
        self._latency_counts: dict[str, int] = defaultdict(int)

    def increment(self, name: str, value: int = 1) -> None:
        with self._lock:
            self._counters[name] += value

    def observe_ms(self, name: str, value_ms: float) -> None:
        with self._lock:
            self._latencies[name].append(value_ms)
            self._latency_counts[name] += 1

    def counter(self, name: str) -> int:
        with self._lock:
            return self._counters.get(name, 0)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            latencies = {}
            for name, values in self._latencies.items():
                ordered = sorted(values)
                latencies[name] = {
                    "count": self._latency_counts[name],
                    "p50_ms": round(_percentile(ordered, 50), 2),
                    "p95_ms": round(_percentile(ordered, 95), 2),
                    "max_ms": round(ordered[-1], 2) if ordered else 0.0,
                }
            return {"counters": dict(self._counters), "latency": latencies}

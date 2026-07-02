"""Runtime metrics registry for vibe-thinker.

A lightweight, dependency-free metrics system that tracks:
  - Verifier pass/fail counts (per verifier type)
  - Per-phase latency (routing, CLR, verification, cache lookup)
  - Cache hit/miss ratio
  - Sandbox failure/timeout counts

Metrics are stored in-process and can be:
  - Snapshotted as a dict (for JSON export / API endpoint)
  - Written to a CSV log file (for offline analysis)
  - Reset between runs (for per-request tracking)

This is NOT Prometheus or OpenTelemetry — it's a minimal stdlib-only
registry that works without any external service. The CSV log format
is designed to be easily ingested by any metrics tool.

Usage:
    from metrics import metrics

    metrics.increment("verifier_pass", tags={"verifier": "math"})
    metrics.timing("clr_phase", 42.5, tags={"route": "specialist"})
    metrics.increment("cache_hit")

    snapshot = metrics.snapshot()
    metrics.write_csv("gate_results/metrics.csv")
"""

from __future__ import annotations

import csv
import os
import threading
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional


@dataclass
class MetricsSnapshot:
    """Immutable snapshot of metrics at a point in time."""
    counters: Dict[str, int] = field(default_factory=dict)
    tagged_counters: Dict[str, Dict[str, Dict[str, int]]] = \
        field(default_factory=dict)
    timings: Dict[str, List[float]] = field(default_factory=dict)
    tagged_timings: Dict[str, Dict[str, Dict[str, List[float]]]] = \
        field(default_factory=dict)
    timestamp: str = ""

    def to_dict(self) -> Dict[str, Any]:
        """Convert to a JSON-serializable dict."""
        return {
            "timestamp": self.timestamp,
            "counters": dict(self.counters),
            "tagged_counters": {
                name: {
                    tag_key: dict(tag_vals)
                    for tag_key, tag_vals in tags.items()
                }
                for name, tags in self.tagged_counters.items()
            },
            "timings": {
                name: {
                    "count": len(vals),
                    "min_ms": min(vals) if vals else 0,
                    "max_ms": max(vals) if vals else 0,
                    "avg_ms": sum(vals) / len(vals) if vals else 0,
                    "last_ms": vals[-1] if vals else 0,
                }
                for name, vals in self.timings.items()
            },
            "tagged_timings": {
                name: {
                    tag_key: {
                        tag_val: {
                            "count": len(vals),
                            "avg_ms": sum(vals) / len(vals) if vals else 0,
                        }
                        for tag_val, vals in tag_dict.items()
                    }
                    for tag_key, tag_dict in tags.items()
                }
                for name, tags in self.tagged_timings.items()
            },
        }

    def cache_hit_rate(self) -> float:
        """Compute cache hit rate (0.0–1.0)."""
        hits = self.counters.get("cache_hit", 0)
        misses = self.counters.get("cache_miss", 0)
        total = hits + misses
        return hits / total if total > 0 else 0.0

    def verifier_pass_rate(self, verifier: Optional[str] = None) -> float:
        """Compute verifier pass rate (0.0–1.0)."""
        if verifier:
            passes = self.tagged_counters.get(
                "verifier_pass", {}).get("verifier", {}).get(verifier, 0)
            fails = self.tagged_counters.get(
                "verifier_fail", {}).get("verifier", {}).get(verifier, 0)
        else:
            passes = self.counters.get("verifier_pass_total", 0)
            fails = self.counters.get("verifier_fail_total", 0)
        total = passes + fails
        return passes / total if total > 0 else 0.0


class MetricsRegistry:
    """Thread-safe in-process metrics registry."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._counters: Dict[str, int] = defaultdict(int)
        self._tagged_counters: Dict[str, Dict[str, Dict[str, int]]] = \
            defaultdict(lambda: defaultdict(lambda: defaultdict(int)))
        self._timings: Dict[str, List[float]] = defaultdict(list)
        self._tagged_timings: Dict[str, Dict[str, Dict[str, List[float]]]] = \
            defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
        self._max_timings_per_name = 1000  # prevent unbounded memory

    def increment(
        self, name: str, value: int = 1,
        tags: Optional[Dict[str, str]] = None,
    ) -> None:
        """Increment a counter, optionally with tags."""
        with self._lock:
            self._counters[name] += value
            if tags:
                for tag_key, tag_val in tags.items():
                    self._tagged_counters[name][tag_key][tag_val] += value

    def timing(
        self, name: str, value_ms: float,
        tags: Optional[Dict[str, str]] = None,
    ) -> None:
        """Record a timing value (in milliseconds)."""
        with self._lock:
            vals = self._timings[name]
            vals.append(value_ms)
            if len(vals) > self._max_timings_per_name:
                # Keep last N — ring buffer behavior
                del vals[:-self._max_timings_per_name]
            if tags:
                for tag_key, tag_val in tags.items():
                    t_vals = self._tagged_timings[name][tag_key][tag_val]
                    t_vals.append(value_ms)
                    if len(t_vals) > self._max_timings_per_name:
                        del t_vals[:-self._max_timings_per_name]

    def measure(
        self, name: str,
        tags: Optional[Dict[str, str]] = None,
    ):
        """Context manager that measures wall-clock time in ms.

        Usage:
            with metrics.measure("clr_phase", tags={"route": "specialist"}):
                result = await run_clr(...)
        """
        return _Timer(self, name, tags)

    def snapshot(self) -> MetricsSnapshot:
        """Take an immutable snapshot of all metrics."""
        with self._lock:
            return MetricsSnapshot(
                counters=dict(self._counters),
                tagged_counters={
                    name: {
                        tag_key: dict(tag_vals)
                        for tag_key, tag_vals in tags.items()
                    }
                    for name, tags in self._tagged_counters.items()
                },
                timings={
                    name: list(vals)
                    for name, vals in self._timings.items()
                },
                tagged_timings={
                    name: {
                        tag_key: {
                            tag_val: list(vals)
                            for tag_val, vals in tag_dict.items()
                        }
                        for tag_key, tag_dict in tags.items()
                    }
                    for name, tags in self._tagged_timings.items()
                },
                timestamp=datetime.now(timezone.utc).isoformat(),
            )

    def reset(self) -> None:
        """Reset all metrics to zero (e.g. between requests)."""
        with self._lock:
            self._counters.clear()
            self._tagged_counters.clear()
            self._timings.clear()
            self._tagged_timings.clear()

    def write_csv(self, path: str) -> None:
        """Write a CSV summary of current metrics to ``path``.

        Format: metric_name, tag_key, tag_value, count, avg_ms, min_ms, max_ms
        """
        snap = self.snapshot()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                "metric", "tag_key", "tag_value",
                "count", "avg_ms", "min_ms", "max_ms",
            ])
            # Untagged counters
            for name, val in sorted(snap.counters.items()):
                writer.writerow([name, "", "", val, "", "", ""])
            # Tagged counters
            for name, tags in sorted(snap.tagged_counters.items()):
                for tag_key, tag_vals in sorted(tags.items()):
                    for tag_val, val in sorted(tag_vals.items()):
                        writer.writerow([
                            name, tag_key, tag_val, val, "", "", "",
                        ])
            # Untagged timings
            for name, vals in sorted(snap.timings.items()):
                if vals:
                    writer.writerow([
                        name, "", "",
                        len(vals),
                        f"{sum(vals) / len(vals):.2f}",
                        f"{min(vals):.2f}",
                        f"{max(vals):.2f}",
                    ])
            # Tagged timings
            for name, tags in sorted(snap.tagged_timings.items()):
                for tag_key, tag_dict in sorted(tags.items()):
                    for tag_val, vals in sorted(tag_dict.items()):
                        if vals:
                            writer.writerow([
                                name, tag_key, tag_val,
                                len(vals),
                                f"{sum(vals) / len(vals):.2f}",
                                f"{min(vals):.2f}",
                                f"{max(vals):.2f}",
                            ])

    def log_snapshot(self, path: str) -> None:
        """Append a JSON snapshot to a log file (one JSON per line)."""
        import json
        snap = self.snapshot()
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "a") as f:
            f.write(json.dumps(snap.to_dict()) + "\n")


class _Timer:
    """Context manager for measuring wall-clock time."""

    def __init__(
        self, registry: MetricsRegistry, name: str,
        tags: Optional[Dict[str, str]] = None,
    ) -> None:
        self._registry = registry
        self._name = name
        self._tags = tags
        self._start: float = 0.0

    def __enter__(self) -> "_Timer":
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        elapsed_ms = (time.perf_counter() - self._start) * 1000.0
        self._registry.timing(self._name, elapsed_ms, tags=self._tags)


# Global singleton — imported throughout the codebase
metrics = MetricsRegistry()

"""Circuit breaker for model backend and sandbox calls.

A simple fail-fast wrapper: after `failure_threshold` failures within
`window_seconds`, the breaker opens and all calls fail fast with
`CircuitBreakerOpen` until `recovery_seconds` pass and a probe succeeds.

Thread-safe via asyncio.Lock.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Coroutine, Optional

if TYPE_CHECKING:
    from .metrics import MetricsRegistry


class CircuitBreakerOpen(RuntimeError):
    """Raised when a circuit breaker is open and a call is rejected."""

    pass


@dataclass
class CircuitBreaker:
    """Track failures per backend and open the circuit when unhealthy.

    Args:
        name: Identifier for logging/metrics.
        failure_threshold: Number of failures in the window that opens the
            circuit. Must be >= 1.
        window_seconds: Sliding window for failure counting.
        recovery_seconds: Time before a half-open probe is allowed.
    """

    name: str
    failure_threshold: int = 5
    window_seconds: float = 60.0
    recovery_seconds: float = 30.0
    _failures: list[float] = field(default_factory=list, repr=False)
    _state: str = field(default="closed", repr=False)
    _opened_at: Optional[float] = field(default=None, repr=False)
    _lock: asyncio.Lock = field(default_factory=asyncio.Lock, repr=False)

    def _now(self) -> float:
        return time.monotonic()

    def _trim(self, now: float) -> None:
        cutoff = now - self.window_seconds
        self._failures = [t for t in self._failures if t > cutoff]

    @property
    def state(self) -> str:
        """Current breaker state: closed, open, or half_open."""
        return self._state

    def _should_open(self, now: float) -> bool:
        self._trim(now)
        return len(self._failures) >= self.failure_threshold

    def _record_failure(self, now: float) -> None:
        self._failures.append(now)
        self._trim(now)

    def _record_open(self) -> None:
        """Record a breaker-open event in the global metrics registry."""
        try:
            from .metrics import metrics
            metrics.increment("circuit_breaker_open", tags={"name": self.name})
        except Exception:
            pass

    async def call(self, coro: Callable[[], Coroutine[Any, Any, Any]]) -> Any:
        """Execute ``coro`` if the circuit is closed; otherwise fail fast.

        Successes while half-open close the circuit. Failures while half-open
        re-open it.
        """
        async with self._lock:
            now = self._now()
            if self._state == "open":
                assert self._opened_at is not None
                if now - self._opened_at < self.recovery_seconds:
                    raise CircuitBreakerOpen(
                        f"Circuit breaker '{self.name}' is OPEN"
                    )
                self._state = "half_open"
            elif self._state == "half_open":
                pass
            else:
                # closed
                pass

        try:
            result = await coro()
        except Exception as e:
            # Don't count failures that are already circuit-open.
            if isinstance(e, CircuitBreakerOpen):
                raise
            async with self._lock:
                now = self._now()
                self._record_failure(now)
                if self._state == "half_open":
                    self._state = "open"
                    self._opened_at = now
                    self._record_open()
                elif self._should_open(now):
                    self._state = "open"
                    self._opened_at = now
                    self._record_open()
            raise

        async with self._lock:
            if self._state == "half_open":
                self._state = "closed"
                self._failures.clear()
                self._opened_at = None
        return result

    async def force_close(self) -> None:
        """Manually reset the breaker to closed (for tests)."""
        async with self._lock:
            self._state = "closed"
            self._failures.clear()
            self._opened_at = None

    def metrics(self) -> dict[str, Any]:
        """Snapshot for operator visibility."""
        now = self._now()
        self._trim(now)
        return {
            "name": self.name,
            "state": self._state,
            "failures_in_window": len(self._failures),
            "threshold": self.failure_threshold,
            "opened_at": self._opened_at,
        }

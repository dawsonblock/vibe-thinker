"""Tests for the model backend circuit breaker."""
from __future__ import annotations

import asyncio

import pytest

from vibe_thinker.circuit_breaker import CircuitBreaker, CircuitBreakerOpen


class TestCircuitBreaker:
    """Circuit breaker fail-fast behavior."""

    @pytest.mark.asyncio
    async def test_closed_allows_success(self):
        cb = CircuitBreaker("test", failure_threshold=3)
        async def ok():
            return "ok"
        result = await cb.call(ok)
        assert result == "ok"
        assert cb.state == "closed"

    @pytest.mark.asyncio
    async def test_opens_after_threshold_failures(self):
        cb = CircuitBreaker("test", failure_threshold=2, window_seconds=10.0)
        async def fail():
            raise RuntimeError("boom")

        with pytest.raises(RuntimeError):
            await cb.call(fail)  # failure 1
        with pytest.raises(RuntimeError):
            await cb.call(fail)  # failure 2 -> should open
        assert cb.state == "open"

        with pytest.raises(CircuitBreakerOpen):
            await cb.call(fail)

    @pytest.mark.asyncio
    async def test_half_open_success_closes(self):
        cb = CircuitBreaker(
            "test", failure_threshold=1, window_seconds=10.0,
            recovery_seconds=0.0,
        )
        calls = 0
        async def fail_once():
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("boom")
            return "ok"

        with pytest.raises(RuntimeError):
            await cb.call(fail_once)
        assert cb.state == "open"
        # Wait for recovery window, then a success should close it.
        await asyncio.sleep(0.01)
        result = await cb.call(fail_once)
        assert result == "ok"
        assert cb.state == "closed"

    @pytest.mark.asyncio
    async def test_half_open_failure_reopens(self):
        cb = CircuitBreaker(
            "test", failure_threshold=1, window_seconds=10.0,
            recovery_seconds=0.0,
        )
        async def fail():
            raise RuntimeError("boom")

        with pytest.raises(RuntimeError):
            await cb.call(fail)
        await asyncio.sleep(0.01)
        with pytest.raises(RuntimeError):
            await cb.call(fail)
        assert cb.state == "open"

    @pytest.mark.asyncio
    async def test_metrics(self):
        cb = CircuitBreaker("test", failure_threshold=5)
        async def fail():
            raise RuntimeError("boom")

        with pytest.raises(RuntimeError):
            await cb.call(fail)
        m = cb.metrics()
        assert m["name"] == "test"
        assert m["state"] == "closed"
        assert m["failures_in_window"] == 1

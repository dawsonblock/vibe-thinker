"""Tests for model backend circuit breaker integration in the orchestrator."""
from __future__ import annotations

import asyncio

import pytest

from vibe_thinker.hybrid_orchestrator import HybridReasoningOrchestrator
from vibe_thinker.circuit_breaker import CircuitBreakerOpen


class _FailingResponse:
    """Async context manager that raises on enter."""
    async def __aenter__(self):
        raise RuntimeError("backend down")

    async def __aexit__(self, *args):
        return False


class _FailingSession:
    """ aiohttp-like session that always raises on post(). """
    closed = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *args):
        return False

    def post(self, *args, **kwargs):
        return _FailingResponse()

    async def json(self):
        return {}


class TestOrchestratorCircuitBreaker:
    """Breaker opens after repeated backend failures."""

    @pytest.mark.asyncio
    async def test_generalist_breaker_opens(self):
        orch = HybridReasoningOrchestrator(
            cb_failure_threshold=2,
            cb_window_seconds=60.0,
            cb_recovery_seconds=60.0,
        )
        orch._http_session = _FailingSession()

        # First two calls record failures and propagate the original error.
        with pytest.raises(RuntimeError):
            await orch._call_generalist("hello")
        with pytest.raises(RuntimeError):
            await orch._call_generalist("hello")

        # Third call should fail fast with CircuitBreakerOpen.
        with pytest.raises(CircuitBreakerOpen):
            await orch._call_generalist("hello")

    def test_breaker_metrics_initially_closed(self):
        orch = HybridReasoningOrchestrator()
        m = orch._cb_generalist.metrics()
        assert m["state"] == "closed"
        assert m["name"] == "generalist"

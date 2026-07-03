"""Regression test: AgentDBVectorStore._post() must not leak coroutines.

The bug: _post() created a coroutine object via `self._post_async(path, payload)`
BEFORE checking whether an event loop was already running. When asyncio.run()
raised RuntimeError (because a loop was running), the already-created coroutine
was abandoned and garbage-collected, producing:

    RuntimeWarning: coroutine '_post_async' was never awaited

The fix: pass a factory (lambda that creates the coroutine) instead of the
coroutine itself, so the coroutine is only instantiated inside the thread/
loop where it will actually be awaited.

This test calls AgentDBVectorStore.search() from inside an async test
(simulating the real migration path) and asserts no RuntimeWarning is emitted.
Coroutine warnings are treated as failures, not noise.
"""

import asyncio
import os
import sys
import warnings

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(ROOT))

from vector_store import AgentDBVectorStore


class TestAgentDBAsyncNoLeak:
    """Ensure _post() doesn't leak coroutines when called from async context."""

    @pytest.mark.asyncio
    async def test_search_from_async_no_runtime_warning(self):
        """Calling search() from inside an async context must not emit
        RuntimeWarning about un-awaited coroutines."""
        s = AgentDBVectorStore(
            base_url="http://127.0.0.1:1",  # invalid port — fail-closed
            collection="test",
            timeout=0.5,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            # search() calls _post() internally. _post() detects the
            # running loop and delegates to a thread. No coroutine leak.
            result = s.search([1.0, 0.0], top_k=1)
        # Fail-closed: returns empty list when sidecar is down.
        assert result == []

    @pytest.mark.asyncio
    async def test_upsert_from_async_no_runtime_warning(self):
        """Calling upsert() from inside an async context must not emit
        RuntimeWarning about un-awaited coroutines."""
        s = AgentDBVectorStore(
            base_url="http://127.0.0.1:1",
            collection="test",
            timeout=0.5,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            s.upsert("test-id", [1.0, 0.0], {"key": "value"})
        # No assertion on return — upsert is fire-and-forget when down.

    @pytest.mark.asyncio
    async def test_cluster_from_async_no_runtime_warning(self):
        """Calling cluster() from inside an async context must not emit
        RuntimeWarning about un-awaited coroutines."""
        s = AgentDBVectorStore(
            base_url="http://127.0.0.1:1",
            collection="test",
            timeout=0.5,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            result = s.cluster()
        assert result == []

    def test_search_from_sync_no_runtime_warning(self):
        """Calling search() from sync context (no running loop) must also
        not emit RuntimeWarning. This verifies the asyncio.run() path."""
        s = AgentDBVectorStore(
            base_url="http://127.0.0.1:1",
            collection="test",
            timeout=0.5,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("error", RuntimeWarning)
            result = s.search([1.0, 0.0], top_k=1)
        assert result == []

    @pytest.mark.asyncio
    async def test_multiple_calls_no_accumulating_warnings(self):
        """Multiple calls from async context must not accumulate warnings.
        Each call should cleanly create+await its coroutine in the thread."""
        s = AgentDBVectorStore(
            base_url="http://127.0.0.1:1",
            collection="test",
            timeout=0.5,
        )
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            for _ in range(5):
                s.search([1.0, 0.0], top_k=1)
        runtime_warnings = [
            w for w in caught if issubclass(w.category, RuntimeWarning)
        ]
        assert len(runtime_warnings) == 0, (
            f"Expected 0 RuntimeWarnings, got {len(runtime_warnings)}: "
            + "; ".join(str(w.message) for w in runtime_warnings)
        )

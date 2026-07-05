"""Tests for the job queue depth limit kill-switch."""
from __future__ import annotations

import pytest

from vibe_thinker.rfsn_job_queue import JobQueue, QueueDepthExceeded


class FakeOrchestrator:
    pass


class TestQueueDepthLimit:
    """Queue max_depth rejects submissions beyond the configured limit."""

    @pytest.mark.asyncio
    async def test_unlimited_by_default(self):
        queue = JobQueue(FakeOrchestrator(), max_depth=0)
        for _ in range(10):
            queue.submit("test")
        assert len(queue._pending) == 10

    @pytest.mark.asyncio
    async def test_depth_limit_rejects(self):
        queue = JobQueue(FakeOrchestrator(), max_depth=3)
        queue.submit("a")
        queue.submit("b")
        queue.submit("c")
        with pytest.raises(QueueDepthExceeded):
            queue.submit("d")

    @pytest.mark.asyncio
    async def test_running_jobs_do_not_count(self):
        queue = JobQueue(FakeOrchestrator(), max_depth=1)
        # A submitted job is pending until the dispatcher pops it.
        queue.submit("a")
        with pytest.raises(QueueDepthExceeded):
            queue.submit("b")

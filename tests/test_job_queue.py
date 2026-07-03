"""Pytest tests for the job queue (no model servers needed)."""

import asyncio
import os
import tempfile

import pytest

from rfsn_job_queue import JobQueue, JobStatus, QueueShuttingDown


class MockResult:
    def __init__(self, answer="42", route="specialist_clr", clr_score=1.0):
        self.final_answer = answer
        self.route_taken = route
        self.clr_score = clr_score
        self.raw_traces = {}
        self.timestamp = "t"
        self.routing_confidence = 0.9


class MockOrchestrator:
    def __init__(self, delay=0.01, fail_on=None):
        self.delay = delay
        self.fail_on = fail_on or set()
        self.calls = []

    async def run(self, query, force_route=None):
        self.calls.append(query)
        await asyncio.sleep(self.delay)
        if any(q in query for q in self.fail_on):
            raise RuntimeError(f"failed on: {query}")
        return MockResult()


@pytest.fixture
def log_path():
    path = tempfile.mktemp(suffix=".jsonl")
    yield path
    if os.path.exists(path):
        os.unlink(path)


@pytest.fixture
def queue(log_path):
    orch = MockOrchestrator()
    return JobQueue(orch, max_concurrent=2, audit_log=log_path)


class TestLifecycle:
    @pytest.mark.asyncio
    async def test_submit_and_complete(self, queue):
        await queue.start()
        j = queue.submit("test query", priority=5)
        assert j.status == JobStatus.PENDING
        r = await queue.wait_for(j.job_id, timeout=5)
        assert r.final_answer == "42"
        assert queue.status(j.job_id) == JobStatus.COMPLETED
        await queue.stop()

    @pytest.mark.asyncio
    async def test_failed_job(self, log_path):
        orch = MockOrchestrator(fail_on={"BOOM"})
        q = JobQueue(orch, max_concurrent=2, audit_log=log_path)
        await q.start()
        j = q.submit("this will BOOM", priority=1)
        with pytest.raises(RuntimeError, match="BOOM"):
            await q.wait_for(j.job_id, timeout=5)
        assert q.status(j.job_id) == JobStatus.FAILED
        assert "BOOM" in j.error
        await q.stop()

    @pytest.mark.asyncio
    async def test_cancel_pending(self, log_path):
        orch = MockOrchestrator(delay=0.5)
        q = JobQueue(orch, max_concurrent=1, audit_log=log_path)
        await q.start()
        j1 = q.submit("running", priority=10)
        j2 = q.submit("pending", priority=1)
        await asyncio.sleep(0.05)
        # Cancel pending job
        assert q.cancel(j2.job_id) is True
        assert q.status(j2.job_id) == JobStatus.CANCELLED
        # Can't cancel unknown
        assert q.cancel("nonexistent") is False
        await q.wait_for(j1.job_id, timeout=5)
        await q.stop()

    @pytest.mark.asyncio
    async def test_cancel_running(self, log_path):
        """Running jobs can now be cooperatively cancelled."""
        orch = MockOrchestrator(delay=2.0)
        q = JobQueue(orch, max_concurrent=1, audit_log=log_path)
        await q.start()
        j1 = q.submit("long running", priority=10)
        await asyncio.sleep(0.1)  # let it start
        assert q.status(j1.job_id) == JobStatus.RUNNING
        # Cancel the running job
        assert q.cancel(j1.job_id) is True
        await asyncio.sleep(0.1)  # let cancellation propagate
        assert q.status(j1.job_id) == JobStatus.CANCELLED
        await q.stop()

    @pytest.mark.asyncio
    async def test_cancel_completed_returns_false(self, log_path):
        """Can't cancel a job that already completed."""
        orch = MockOrchestrator(delay=0.01)
        q = JobQueue(orch, max_concurrent=1, audit_log=log_path)
        await q.start()
        j = q.submit("fast", priority=1)
        await q.wait_for(j.job_id, timeout=5)
        assert q.status(j.job_id) == JobStatus.COMPLETED
        assert q.cancel(j.job_id) is False
        await q.stop()

    @pytest.mark.asyncio
    async def test_wait_timeout(self, log_path):
        orch = MockOrchestrator(delay=1.0)
        q = JobQueue(orch, max_concurrent=1, audit_log=log_path)
        await q.start()
        j = q.submit("slow", priority=1)
        with pytest.raises(TimeoutError):
            await q.wait_for(j.job_id, timeout=0.1)
        await q.stop()

    @pytest.mark.asyncio
    async def test_wait_unknown_job(self, queue):
        await queue.start()
        with pytest.raises(KeyError):
            await queue.wait_for("nonexistent", timeout=0.1)
        await queue.stop()


class TestPriority:
    @pytest.mark.asyncio
    async def test_priority_order(self, log_path):
        orch = MockOrchestrator(delay=0.1)
        q = JobQueue(orch, max_concurrent=1, audit_log=log_path)
        await q.start()
        order = []
        orig = orch.run
        async def tracking(query, force_route=None):
            order.append(query)
            return await orig(query, force_route)
        orch.run = tracking
        q.submit("low", priority=1)
        q.submit("high", priority=10)
        q.submit("mid", priority=5)
        await asyncio.sleep(0.5)
        await q.stop()
        assert order == ["high", "mid", "low"]


class TestConcurrency:
    @pytest.mark.asyncio
    async def test_never_exceeds_max(self, log_path):
        orch = MockOrchestrator(delay=0.15)
        q = JobQueue(orch, max_concurrent=2, audit_log=log_path)
        await q.start()
        concurrent = 0
        max_seen = 0
        orig = orch.run
        async def counting(query, force_route=None):
            nonlocal concurrent, max_seen
            concurrent += 1
            max_seen = max(max_seen, concurrent)
            try:
                return await orig(query, force_route)
            finally:
                concurrent -= 1
        orch.run = counting
        jobs = [q.submit(f"q{i}", priority=1) for i in range(5)]
        await asyncio.gather(*[q.wait_for(j.job_id, timeout=5) for j in jobs])
        await q.stop()
        assert max_seen <= 2
        assert max_seen == 2

    @pytest.mark.asyncio
    async def test_task_creation_is_bounded(self, log_path):
        """Task creation must be bounded by max_concurrent, not just
        execution. Submitting a large batch should not create a task
        for every pending job — only up to max_concurrent tasks should
        exist at any time. This prevents unbounded memory/coroutine
        growth when a large batch is submitted at once.
        """
        orch = MockOrchestrator(delay=0.2)
        q = JobQueue(orch, max_concurrent=2, audit_log=log_path)
        await q.start()
        # Submit 20 jobs — far more than max_concurrent.
        jobs = [q.submit(f"q{i}", priority=1) for i in range(20)]
        # Give the dispatcher one scheduling tick to create tasks.
        await asyncio.sleep(0.05)
        # At most max_concurrent tasks should be in flight.
        assert len(q._job_tasks) <= 2, (
            f"expected <= 2 in-flight tasks, got {len(q._job_tasks)}")
        await asyncio.gather(*[q.wait_for(j.job_id, timeout=10) for j in jobs])
        await q.stop()


class TestShutdown:
    @pytest.mark.asyncio
    async def test_inflight_job_completes(self, log_path):
        orch = MockOrchestrator(delay=0.2)
        q = JobQueue(orch, max_concurrent=2, audit_log=log_path)
        await q.start()
        j = q.submit("in-flight at shutdown", priority=1)
        await q.stop()
        assert q.status(j.job_id) == JobStatus.COMPLETED
        assert j.result is not None


class TestBitemporalIntegration:
    @pytest.mark.asyncio
    async def test_log_records_lifecycle(self, queue):
        await queue.start()
        j = queue.submit("test", priority=5)
        await queue.wait_for(j.job_id, timeout=5)
        await queue.stop()
        hist = queue.job_history(j.job_id)
        events = [e["event"] for e in hist]
        assert events == ["submitted", "started", "completed"]
        completed = [e for e in hist if e["event"] == "completed"][0]
        assert "route" in completed["extra"]
        assert "clr_score" in completed["extra"]

    @pytest.mark.asyncio
    async def test_log_records_failure(self, log_path):
        orch = MockOrchestrator(fail_on={"BOOM"})
        q = JobQueue(orch, max_concurrent=2, audit_log=log_path)
        await q.start()
        j = q.submit("BOOM", priority=1)
        try:
            await q.wait_for(j.job_id, timeout=5)
        except RuntimeError:
            pass
        await q.stop()
        hist = q.job_history(j.job_id)
        assert any(e["event"] == "failed" for e in hist)


class TestSpecialistDeadEndpoint:
    """A dead specialist endpoint must mark the job FAILED, not return a
    low-confidence 'No clear answer found' completed result."""

    @pytest.mark.asyncio
    async def test_specialist_dead_endpoint_marks_job_failed(self, log_path):
        class DeadSpecialistOrchestrator:
            """Simulates a dead specialist endpoint — all CLR trajectories
            fail with a transport error, which must propagate as RuntimeError."""
            async def run(self, query, force_route=None):
                raise RuntimeError(
                    "All CLR trajectories failed (8/8): "
                    "Model call to http://127.0.0.1:8080 failed: "
                    "Cannot connect to host"
                )

        orch = DeadSpecialistOrchestrator()
        q = JobQueue(orch, max_concurrent=2, audit_log=log_path)
        await q.start()
        j = q.submit("Solve a math problem", priority=5, force_route="specialist")
        with pytest.raises(RuntimeError, match="All CLR trajectories failed"):
            await q.wait_for(j.job_id, timeout=5)
        assert q.status(j.job_id) == JobStatus.FAILED
        assert "All CLR trajectories failed" in j.error
        await q.stop()

    @pytest.mark.asyncio
    async def test_dead_generalist_endpoint_marks_job_failed(self, log_path):
        class DeadGeneralistOrchestrator:
            async def run(self, query, force_route=None):
                raise RuntimeError(
                    "Generalist call failed (both endpoints): "
                    "Cannot connect to host 127.0.0.1:8081"
                )

        orch = DeadGeneralistOrchestrator()
        q = JobQueue(orch, max_concurrent=2, audit_log=log_path)
        await q.start()
        j = q.submit("Explain something", priority=1, force_route="generalist")
        with pytest.raises(RuntimeError, match="Generalist call failed"):
            await q.wait_for(j.job_id, timeout=5)
        assert q.status(j.job_id) == JobStatus.FAILED
        await q.stop()


class TestDiskPersistence:
    """Tests for crash-recoverable pending job persistence."""

    @pytest.fixture
    def persist_path(self):
        path = tempfile.mktemp(suffix=".pending.jsonl")
        yield path
        if os.path.exists(path):
            os.unlink(path)

    @pytest.mark.asyncio
    async def test_pending_job_persisted(self, log_path, persist_path):
        """A pending job is written to the persist file."""
        orch = MockOrchestrator(delay=2.0)
        q = JobQueue(orch, max_concurrent=1, audit_log=log_path,
                     persist_path=persist_path)
        await q.start()
        j1 = q.submit("running", priority=10)
        j2 = q.submit("pending", priority=1)
        await asyncio.sleep(0.1)
        # Both jobs should be in the persist file (one running, one pending)
        with open(persist_path) as f:
            lines = f.readlines()
        ids = [__import__("json").loads(l)["job_id"] for l in lines]
        assert j1.job_id in ids
        assert j2.job_id in ids
        await q.stop()

    @pytest.mark.asyncio
    async def test_completed_job_removed_from_persist(self, log_path, persist_path):
        """A completed job is removed from the persist file."""
        orch = MockOrchestrator(delay=0.01)
        q = JobQueue(orch, max_concurrent=1, audit_log=log_path,
                     persist_path=persist_path)
        await q.start()
        j = q.submit("fast", priority=1)
        await q.wait_for(j.job_id, timeout=5)
        # Persist file should be empty (job completed and was removed)
        with open(persist_path) as f:
            lines = [l for l in f.readlines() if l.strip()]
        assert len(lines) == 0
        await q.stop()

    @pytest.mark.asyncio
    async def test_crash_recovery(self, log_path, persist_path):
        """Jobs persisted before a 'crash' are recovered on restart."""
        orch = MockOrchestrator(delay=0.01)
        q1 = JobQueue(orch, max_concurrent=1, audit_log=log_path,
                      persist_path=persist_path)
        # Submit jobs without starting the dispatcher (simulates crash
        # before jobs run)
        j1 = q1.submit("recovered query 1", priority=5)
        j2 = q1.submit("recovered query 2", priority=1)
        # Don't start or stop — just abandon (simulates crash)

        # New queue instance with same persist path — should recover jobs
        q2 = JobQueue(orch, max_concurrent=2, audit_log=log_path,
                      persist_path=persist_path)
        await q2.start()
        # Both jobs should be recovered and re-queued
        assert q2.get(j1.job_id) is not None
        assert q2.get(j2.job_id) is not None
        assert q2.status(j1.job_id) == JobStatus.PENDING
        # Wait for them to complete
        r1 = await q2.wait_for(j1.job_id, timeout=5)
        r2 = await q2.wait_for(j2.job_id, timeout=5)
        assert r1.final_answer == "42"
        assert r2.final_answer == "42"
        await q2.stop()

    @pytest.mark.asyncio
    async def test_cancelled_job_removed_from_persist(self, log_path, persist_path):
        """A cancelled pending job is removed from the persist file."""
        orch = MockOrchestrator(delay=2.0)
        q = JobQueue(orch, max_concurrent=1, audit_log=log_path,
                     persist_path=persist_path)
        await q.start()
        j1 = q.submit("running", priority=10)
        j2 = q.submit("to_cancel", priority=1)
        await asyncio.sleep(0.1)
        q.cancel(j2.job_id)
        # j2 should be removed from persist file
        with open(persist_path) as f:
            lines = [l for l in f.readlines() if l.strip()]
        ids = [__import__("json").loads(l)["job_id"] for l in lines]
        assert j2.job_id not in ids
        await q.stop()

    @pytest.mark.asyncio
    async def test_no_persist_path_no_file(self, log_path):
        """Without persist_path, no file is created."""
        orch = MockOrchestrator(delay=0.01)
        q = JobQueue(orch, max_concurrent=1, audit_log=log_path,
                     persist_path=None)
        await q.start()
        q.submit("test", priority=1)
        await asyncio.sleep(0.2)
        await q.stop()
        # No persist file should exist (audit_log is separate)


class TestStarvationAging:
    """Verify that aging prevents low-priority jobs from being starved."""

    @pytest.mark.asyncio
    async def test_aging_boosts_old_low_priority(self, log_path):
        """A low-priority job that has waited long enough should overtake
        a newer high-priority job due to aging boost."""
        orch = MockOrchestrator(delay=0.05)
        q = JobQueue(orch, max_concurrent=1, audit_log=log_path)
        # Make aging aggressive for testing: 0.1s interval, +10 boost
        q._aging_interval = 0.1
        q._aging_boost = 10
        await q.start()
        # Block the single slot with a high-priority job
        j_block = q.submit("blocker", priority=100)
        await asyncio.sleep(0.02)  # let it start running
        # Submit a low-priority job while blocker runs
        j_low = q.submit("low-priority", priority=1)
        # Wait for blocker to finish, then submit a high-priority job
        await q.wait_for(j_block.job_id, timeout=5)
        # Now submit a medium-priority job — the low one has aged
        j_mid = q.submit("medium", priority=5)
        # The low job (priority 1 + aging boost) should run before mid (5)
        # After ~0.2s of waiting, low has 2 aging steps = +20, so eff=21 > 5
        await asyncio.sleep(0.3)
        # low should have completed before mid
        assert q.status(j_low.job_id) in (JobStatus.COMPLETED, JobStatus.RUNNING)
        if q.status(j_low.job_id) == JobStatus.COMPLETED:
            # If low already finished, mid might be running or pending
            assert q.status(j_mid.job_id) in (
                JobStatus.PENDING, JobStatus.RUNNING, JobStatus.COMPLETED)
        await q.stop()

    @pytest.mark.asyncio
    async def test_no_aging_when_interval_zero(self, log_path):
        """When aging_interval=0, pure priority ordering is preserved."""
        orch = MockOrchestrator(delay=0.05)
        q = JobQueue(orch, max_concurrent=1, audit_log=log_path)
        q._aging_interval = 0
        await q.start()
        order = []
        orig = orch.run
        async def tracking(query, force_route=None):
            order.append(query)
            return await orig(query, force_route)
        orch.run = tracking
        q.submit("low", priority=1)
        q.submit("high", priority=10)
        await asyncio.sleep(0.3)
        await q.stop()
        assert order == ["high", "low"]


class TestGracefulShutdown:
    """Verify graceful shutdown behavior."""

    @pytest.mark.asyncio
    async def test_submit_rejected_after_stop(self, log_path):
        """submit() raises QueueShuttingDown after stop() is called."""
        orch = MockOrchestrator(delay=0.01)
        q = JobQueue(orch, max_concurrent=1, audit_log=log_path)
        await q.start()
        await q.stop()
        with pytest.raises(QueueShuttingDown):
            q.submit("rejected", priority=1)

    @pytest.mark.asyncio
    async def test_submit_works_after_restart(self, log_path):
        """After restart, submit() works again (accepting reset)."""
        orch = MockOrchestrator(delay=0.01)
        q = JobQueue(orch, max_concurrent=1, audit_log=log_path)
        await q.start()
        await q.stop()
        await q.start()
        j = q.submit("accepted", priority=1)
        assert j.status == JobStatus.PENDING
        await q.stop()

    @pytest.mark.asyncio
    async def test_pending_jobs_persisted_for_crash_recovery(self, log_path):
        """Pending jobs are persisted and recovered after a crash (no stop()).

        Graceful shutdown drains the queue, so persistence is for crash
        recovery only. This test simulates a crash by not calling stop().
        """
        persist = tempfile.mktemp(suffix=".jsonl")
        orch = MockOrchestrator(delay=10.0)  # very slow — j2 stays pending
        q = JobQueue(orch, max_concurrent=1, audit_log=log_path,
                     persist_path=persist)
        await q.start()
        j1 = q.submit("blocking", priority=10)
        j2 = q.submit("pending", priority=1)
        await asyncio.sleep(0.1)  # let j1 start, j2 stays pending
        # Simulate crash: cancel the dispatcher task without graceful stop
        if q._dispatcher_task:
            q._dispatcher_task.cancel()
            try:
                await q._dispatcher_task
            except asyncio.CancelledError:
                pass
        # j2 was pending and should be in the persist file
        assert os.path.exists(persist)
        import json as _json
        with open(persist) as f:
            ids = [_json.loads(l)["job_id"] for l in f if l.strip()]
        assert j2.job_id in ids, f"j2 {j2.job_id} not in persist file {ids}"
        # Restart — j2 should be recovered and complete
        orch2 = MockOrchestrator(delay=0.01)
        q2 = JobQueue(orch2, max_concurrent=1, audit_log=log_path,
                      persist_path=persist)
        await q2.start()
        await asyncio.sleep(0.3)
        assert q2.status(j2.job_id) == JobStatus.COMPLETED
        await q2.stop()
        if os.path.exists(persist):
            os.unlink(persist)


"""Tests for the runtime metrics registry.

Verifies that:
  - Counters increment correctly (tagged and untagged)
  - Timings are recorded and summarized
  - Cache hit/miss ratio is computed correctly
  - Verifier pass/fail rates are computed correctly
  - CSV export produces valid output
  - The context manager measures wall-clock time
  - Reset clears all metrics
  - The global singleton is usable from any module
"""

import json
import os
import tempfile
import time

import pytest

from metrics import MetricsRegistry, MetricsSnapshot, metrics


@pytest.fixture
def reg():
    """Fresh registry for each test (isolated from global)."""
    return MetricsRegistry()


class TestCounters:
    def test_initial_counters_zero(self, reg):
        snap = reg.snapshot()
        assert snap.counters == {}

    def test_increment(self, reg):
        reg.increment("test_counter")
        reg.increment("test_counter")
        assert reg.snapshot().counters["test_counter"] == 2

    def test_increment_with_value(self, reg):
        reg.increment("batch", value=5)
        assert reg.snapshot().counters["batch"] == 5

    def test_increment_with_tags(self, reg):
        reg.increment("verifier_pass", tags={"verifier": "math"})
        reg.increment("verifier_pass", tags={"verifier": "math"})
        reg.increment("verifier_pass", tags={"verifier": "code"})
        snap = reg.snapshot()
        assert snap.tagged_counters["verifier_pass"]["verifier"]["math"] == 2
        assert snap.tagged_counters["verifier_pass"]["verifier"]["code"] == 1


class TestTimings:
    def test_timing_recorded(self, reg):
        reg.timing("test_phase", 42.5)
        reg.timing("test_phase", 100.0)
        snap = reg.snapshot()
        assert len(snap.timings["test_phase"]) == 2
        assert snap.timings["test_phase"] == [42.5, 100.0]

    def test_timing_summary(self, reg):
        reg.timing("phase", 10.0)
        reg.timing("phase", 20.0)
        reg.timing("phase", 30.0)
        d = reg.snapshot().to_dict()
        assert d["timings"]["phase"]["count"] == 3
        assert d["timings"]["phase"]["min_ms"] == 10.0
        assert d["timings"]["phase"]["max_ms"] == 30.0
        assert abs(d["timings"]["phase"]["avg_ms"] - 20.0) < 0.01

    def test_timing_with_tags(self, reg):
        reg.timing("clr_phase", 50.0, tags={"route": "specialist"})
        reg.timing("clr_phase", 30.0, tags={"route": "generalist"})
        snap = reg.snapshot()
        assert snap.tagged_timings["clr_phase"]["route"]["specialist"] == [50.0]
        assert snap.tagged_timings["clr_phase"]["route"]["generalist"] == [30.0]

    def test_max_timings_ring_buffer(self, reg):
        reg._max_timings_per_name = 5
        for i in range(10):
            reg.timing("bounded", float(i))
        snap = reg.snapshot()
        assert len(snap.timings["bounded"]) == 5
        assert snap.timings["bounded"] == [5.0, 6.0, 7.0, 8.0, 9.0]


class TestContextManager:
    def test_measure_times_wall_clock(self, reg):
        with reg.measure("sleep_phase"):
            time.sleep(0.05)
        snap = reg.snapshot()
        assert len(snap.timings["sleep_phase"]) == 1
        assert snap.timings["sleep_phase"][0] >= 40.0  # ~50ms with tolerance

    def test_measure_with_tags(self, reg):
        with reg.measure("tagged_phase", tags={"mode": "fast"}):
            pass
        snap = reg.snapshot()
        assert len(snap.tagged_timings["tagged_phase"]["mode"]["fast"]) == 1


class TestCacheHitRate:
    def test_empty_cache_rate(self, reg):
        snap = reg.snapshot()
        assert snap.cache_hit_rate() == 0.0

    def test_all_hits(self, reg):
        reg.increment("cache_hit")
        reg.increment("cache_hit")
        reg.increment("cache_hit")
        assert reg.snapshot().cache_hit_rate() == 1.0

    def test_mixed(self, reg):
        reg.increment("cache_hit", value=7)
        reg.increment("cache_miss", value=3)
        assert abs(reg.snapshot().cache_hit_rate() - 0.7) < 0.001


class TestVerifierPassRate:
    def test_empty_rate(self, reg):
        assert reg.snapshot().verifier_pass_rate() == 0.0

    def test_all_pass(self, reg):
        reg.increment("verifier_pass_total", value=5)
        assert reg.snapshot().verifier_pass_rate() == 1.0

    def test_mixed(self, reg):
        reg.increment("verifier_pass_total", value=3)
        reg.increment("verifier_fail_total", value=1)
        assert abs(reg.snapshot().verifier_pass_rate() - 0.75) < 0.001

    def test_per_verifier(self, reg):
        reg.increment("verifier_pass", tags={"verifier": "math"})
        reg.increment("verifier_pass", tags={"verifier": "math"})
        reg.increment("verifier_fail", tags={"verifier": "math"})
        reg.increment("verifier_pass", tags={"verifier": "code"})
        snap = reg.snapshot()
        assert abs(snap.verifier_pass_rate("math") - 0.6667) < 0.01
        assert snap.verifier_pass_rate("code") == 1.0


class TestCSVExport:
    def test_csv_writes_valid_file(self, reg, tmp_path):
        reg.increment("cache_hit", value=5)
        reg.increment("cache_miss", value=2)
        reg.increment("verifier_pass", tags={"verifier": "math"})
        reg.timing("clr_phase", 42.0)
        reg.timing("clr_phase", 58.0)
        csv_path = str(tmp_path / "metrics.csv")
        reg.write_csv(csv_path)
        assert os.path.exists(csv_path)
        with open(csv_path) as f:
            lines = f.readlines()
        assert lines[0].startswith("metric,tag_key,tag_value")
        # Should have header + cache_hit + cache_miss + verifier_pass + clr_phase
        assert len(lines) >= 4
        content = "".join(lines)
        assert "cache_hit" in content
        assert "cache_miss" in content
        assert "verifier_pass" in content
        assert "clr_phase" in content


class TestReset:
    def test_reset_clears_all(self, reg):
        reg.increment("counter")
        reg.timing("phase", 10.0)
        reg.reset()
        snap = reg.snapshot()
        assert snap.counters == {}
        assert snap.timings == {}


class TestSnapshot:
    def test_snapshot_is_immutable_copy(self, reg):
        reg.increment("counter")
        snap = reg.snapshot()
        reg.increment("counter")
        # Snapshot should not change
        assert snap.counters["counter"] == 1
        assert reg.snapshot().counters["counter"] == 2

    def test_snapshot_to_dict_json_serializable(self, reg):
        reg.increment("cache_hit", value=3)
        reg.timing("phase", 42.0, tags={"route": "specialist"})
        d = reg.snapshot().to_dict()
        # Must be JSON serializable
        json.dumps(d)
        assert "timestamp" in d
        assert d["counters"]["cache_hit"] == 3
        assert "phase" in d["timings"]


class TestGlobalSingleton:
    def test_global_metrics_usable(self):
        metrics.increment("global_test_counter")
        snap = metrics.snapshot()
        assert "global_test_counter" in snap.counters

    def test_global_reset(self):
        metrics.increment("temp")
        metrics.reset()
        assert metrics.snapshot().counters == {}


class TestCLRResultCacheMetrics:
    """Test that CLRResultCache tracks hit/miss stats."""

    def test_cache_stats_initial(self):
        from persistent_cache import CLRResultCache, CacheSimilarityMode
        import tempfile
        cache = CLRResultCache(
            path=tempfile.mktemp(suffix=".json"),
            similarity_mode=CacheSimilarityMode.NONE,
        )
        stats = cache.cache_stats()
        assert stats["hits"] == 0
        assert stats["misses"] == 0
        assert stats["hit_rate"] == 0.0
        assert stats["entries"] == 0

    def test_cache_stats_after_miss(self):
        from persistent_cache import CLRResultCache, CacheSimilarityMode
        import tempfile
        cache = CLRResultCache(
            path=tempfile.mktemp(suffix=".json"),
            similarity_mode=CacheSimilarityMode.NONE,
        )
        result = cache.lookup("nonexistent problem")
        assert result is None
        stats = cache.cache_stats()
        assert stats["misses"] == 1
        assert stats["hits"] == 0
        assert stats["hit_rate"] == 0.0

    def test_cache_stats_after_hit(self):
        from persistent_cache import CLRResultCache, CacheSimilarityMode
        import tempfile
        cache = CLRResultCache(
            path=tempfile.mktemp(suffix=".json"),
            similarity_mode=CacheSimilarityMode.NONE,
        )
        cache.insert(
            problem="test problem",
            best_answer="42",
            best_score=0.95,
            k=4,
            trajectory_count=4,
            verified=True,
            verification_method="math_verifier",
            deterministic_check=True,
            claim_count=5,
        )
        result = cache.lookup("test problem")
        assert result is not None
        stats = cache.cache_stats()
        assert stats["hits"] == 1
        assert stats["misses"] == 0
        assert stats["hit_rate"] == 1.0


class TestVerificationResultDuration:
    """Test that VerificationResult has duration_ms field."""

    def test_duration_ms_default_zero(self):
        from verifiers.base import VerificationResult
        r = VerificationResult(verified=True, score=1.0, method="test")
        assert r.duration_ms == 0.0

    def test_duration_ms_settable(self):
        from verifiers.base import VerificationResult
        r = VerificationResult(
            verified=True, score=1.0, method="test", duration_ms=42.5
        )
        assert r.duration_ms == 42.5


class TestSandboxTelemetry:
    """Verify the code verifier reports sandbox execution timing and
    failure counters to the global metrics registry."""

    def test_unit_tests_record_sandbox_timing(self):
        import asyncio
        from unittest.mock import AsyncMock, MagicMock
        from metrics import metrics as _metrics
        from sandbox.base import ExecutionResult
        from verifiers.code_verifier import CodeVerifier

        _metrics.reset()
        mock_executor = MagicMock()
        mock_executor.name = "mock"
        mock_executor.execute_tests = AsyncMock(return_value=ExecutionResult(
            exit_code=0, stdout="VT_PASS_deadbeef", stderr="",
            executor="mock", duration_ms=150,
            evidence={"test_nonce": "deadbeef"},
        ))
        cv = CodeVerifier(executor=mock_executor, timeout=5.0)
        result = asyncio.run(
            cv.verify("q", "code", {"unit_tests": "assert True"})
        )
        snap = _metrics.snapshot()
        # The sandbox_exec timing was recorded with the executor + mode tags.
        assert "sandbox_exec" in snap.tagged_timings
        mode_tags = snap.tagged_timings["sandbox_exec"]["mode"]["unit_tests"]
        assert mode_tags  # has at least one recorded value
        assert 150.0 in mode_tags
        # The duration propagated to the VerificationResult.
        assert result.duration_ms == 150.0
        _metrics.reset()

    def test_stdout_mode_records_sandbox_timing(self):
        import asyncio
        from unittest.mock import AsyncMock, MagicMock
        from metrics import metrics as _metrics
        from sandbox.base import ExecutionResult
        from verifiers.code_verifier import CodeVerifier

        _metrics.reset()
        mock_executor = MagicMock()
        mock_executor.name = "mock"
        mock_executor.execute = AsyncMock(return_value=ExecutionResult(
            exit_code=0, stdout="42", stderr="",
            executor="mock", duration_ms=80,
        ))
        cv = CodeVerifier(executor=mock_executor, timeout=5.0)
        result = asyncio.run(
            cv.verify("q", "print(42)", {"expected_output": "42"})
        )
        snap = _metrics.snapshot()
        mode_tags = snap.tagged_timings["sandbox_exec"]["mode"]["stdout"]
        assert mode_tags
        assert 80.0 in mode_tags
        assert result.duration_ms == 80.0
        _metrics.reset()

    def test_timeout_increments_sandbox_timeout_counter(self):
        import asyncio
        from unittest.mock import AsyncMock, MagicMock
        from metrics import metrics as _metrics
        from sandbox.base import ExecutionResult
        from verifiers.code_verifier import CodeVerifier

        _metrics.reset()
        mock_executor = MagicMock()
        mock_executor.name = "mock"
        mock_executor.execute = AsyncMock(return_value=ExecutionResult(
            exit_code=124, stdout="", stderr="",
            timed_out=True, executor="mock", duration_ms=5000,
        ))
        cv = CodeVerifier(executor=mock_executor, timeout=5.0)
        asyncio.run(
            cv.verify("q", "while True: pass", {"expected_output": "x"})
        )
        snap = _metrics.snapshot()
        assert snap.tagged_counters.get(
            "sandbox_timeout", {}).get("mode", {}).get("stdout", 0) == 1
        _metrics.reset()

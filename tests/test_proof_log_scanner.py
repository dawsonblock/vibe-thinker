"""Proof log scanner — fails if gate_results/*.txt contains evidence
of bugs that were fixed but whose proof logs were not regenerated.

Checks for:
  1. RuntimeWarning (especially coroutine never awaited)
  2. Traceback (unhandled exception in proof output)
  3. Stale version strings (mismatch with pyproject.toml)
  4. "coroutine.*was never awaited" (the AgentDB async bug class)

This prevents shipping a proof bundle with stale evidence that
contradicts the current source state.
"""

import os
import re
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(ROOT))

GATE_RESULTS = os.path.join(ROOT, "gate_results")


def _pyproject_version():
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib
    with open(os.path.join(ROOT, "pyproject.toml"), "rb") as f:
        return tomllib.load(f)["project"]["version"]


def _gate_result_files():
    """List all .txt files in gate_results/."""
    if not os.path.isdir(GATE_RESULTS):
        return []
    return [
        os.path.join(GATE_RESULTS, f)
        for f in os.listdir(GATE_RESULTS)
        if f.endswith(".txt")
    ]


class TestProofLogScanner:
    """Scan gate_results/*.txt for evidence of unresolved bugs."""

    @pytest.fixture(autouse=True)
    def _skip_if_no_gate_results(self):
        if not os.path.isdir(GATE_RESULTS):
            pytest.skip("gate_results/ directory not found")
        files = _gate_result_files()
        if not files:
            pytest.skip("no .txt files in gate_results/")

    def test_no_runtime_warnings(self):
        """No gate_results/*.txt should contain RuntimeWarning."""
        offenders = []
        for fpath in _gate_result_files():
            with open(fpath, errors="replace") as f:
                content = f.read()
            if "RuntimeWarning" in content:
                # Extract the line for context
                for line in content.splitlines():
                    if "RuntimeWarning" in line:
                        offenders.append(
                            f"{os.path.basename(fpath)}: "
                            f"{line.strip()}"
                        )
                        break
        assert not offenders, (
            "gate_results/*.txt contains RuntimeWarning — "
            "proof logs are stale. Regenerate them:\n" +
            "\n".join(offenders)
        )

    def test_no_coroutine_never_awaited(self):
        """No gate_results/*.txt should contain
        'coroutine.*was never awaited'."""
        pattern = re.compile(
            r"coroutine.*was never awaited", re.IGNORECASE
        )
        offenders = []
        for fpath in _gate_result_files():
            with open(fpath, errors="replace") as f:
                content = f.read()
            if pattern.search(content):
                offenders.append(os.path.basename(fpath))
        assert not offenders, (
            "gate_results/*.txt contains 'coroutine was never "
            "awaited' — the AgentDB async bug is still in the "
            "proof logs. Regenerate them:\n" +
            "\n".join(offenders)
        )

    # Files that are explicitly allowlisted to contain Traceback text
    # (e.g. negative-test logs that demonstrate error handling). Add a
    # file here ONLY if it is a deliberate negative-test artifact, not
    # a stale proof log.
    ALLOWED_TRACEBACK_FILES: set = set()

    def test_no_tracebacks(self):
        """No gate_results/*.txt should contain 'Traceback (most recent
        call last)' unless explicitly allowlisted as a negative-test log.

        This is strict by design: a Traceback in a proof log means an
        unhandled exception occurred during the proof run. The old
        'contains PASSED somewhere' escape hatch was too weak — it
        allowed stale logs with exceptions to ship as long as the file
        also contained passing results elsewhere. That masked real bugs.
        """
        offenders = []
        for fpath in _gate_result_files():
            fname = os.path.basename(fpath)
            if fname in self.ALLOWED_TRACEBACK_FILES:
                continue
            with open(fpath, errors="replace") as f:
                content = f.read()
            if "Traceback (most recent call last)" in content:
                offenders.append(fname)
        assert not offenders, (
            "gate_results/*.txt contains 'Traceback (most recent call "
            "last)' — proof logs have unhandled exceptions. Regenerate "
            "them. If this is a deliberate negative-test log, add the "
            "filename to ALLOWED_TRACEBACK_FILES:\n" +
            "\n".join(offenders)
        )

    def test_no_stale_version_strings(self):
        """gate_results/*.txt should not contain old version strings.

        Checks that any version-like string (0.4.XaY format) matches
        the current pyproject.toml version.
        """
        current_version = _pyproject_version()
        # Extract version pattern like 0.4.6a9, 0.4.7a0, etc.
        version_pattern = re.compile(r"\d+\.\d+\.\d+a\d+")
        offenders = []
        for fpath in _gate_result_files():
            fname = os.path.basename(fpath)
            # Skip environment.txt — it may list multiple versions
            # for comparison purposes
            if fname == "environment.txt":
                continue
            with open(fpath, errors="replace") as f:
                content = f.read()
            found_versions = set(version_pattern.findall(content))
            stale = found_versions - {current_version}
            if stale:
                offenders.append(
                    f"{fname}: found {sorted(stale)}, "
                    f"expected {current_version}"
                )
        assert not offenders, (
            "gate_results/*.txt contains stale version strings — "
            "proof logs were not regenerated after version bump:\n" +
            "\n".join(offenders)
        )

    def test_no_failed_test_summaries(self):
        """No gate_results/*.txt should contain evidence of failed tests.

        Scans for pytest failure markers (FAILED, ERROR, "N failed"),
        interrupted/timeout evidence, and SECURITY assertions. These
        indicate a proof log captured a failing run but was shipped
        as if it passed.
        """
        fail_patterns = [
            re.compile(r"^FAILED\b", re.MULTILINE),
            re.compile(r"^ERROR\b", re.MULTILINE),
            re.compile(r"\b([1-9]\d*)\s+failed\b", re.IGNORECASE),
            re.compile(r"interrupted\b.*timeout", re.IGNORECASE),
            re.compile(r"Terminated:\s*\d+", re.IGNORECASE),
            re.compile(r"^TIMEOUT\b", re.MULTILINE),
            re.compile(r"SECURITY:\s", re.IGNORECASE),
        ]
        offenders = []
        for fpath in _gate_result_files():
            fname = os.path.basename(fpath)
            with open(fpath, errors="replace") as f:
                content = f.read()
            for pat in fail_patterns:
                m = pat.search(content)
                if m:
                    line_start = content.rfind("\n", 0, m.start()) + 1
                    line_end = content.find("\n", m.end())
                    if line_end == -1:
                        line_end = len(content)
                    line = content[line_start:line_end].strip()
                    offenders.append(f"{fname}: {line}")
                    break
        assert not offenders, (
            "gate_results/*.txt contains evidence of failed tests — "
            "proof logs captured a failing run. Regenerate them after "
            "fixing the failures:\n" +
            "\n".join(offenders)
        )

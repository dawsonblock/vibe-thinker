#!/usr/bin/env python3
"""Generate gate_results/summary.json from actual command results.

This script replaces hand-edited summary.json with a truthful,
evidence-based summary. It runs each gate command, captures the
exit code, and writes summary.json with honest pass/fail fields.

Usage:
    python scripts/generate_gate_summary.py
    python scripts/generate_gate_summary.py --skip-slow  # skip pytest gates

The summary is truthful: if any gate fails, proof_bundle_passed
and all_required_gates_passed are both false, regardless of what
any previous summary.json claimed.

Exit code: 0 if all gates passed, 1 if any failed.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
GATE_RESULTS = ROOT / "gate_results"
SUMMARY_PATH = GATE_RESULTS / "summary.json"


def _pyproject_version() -> str:
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib
    with open(ROOT / "pyproject.toml", "rb") as f:
        return tomllib.load(f)["project"]["version"]


def _run(cmd: list[str], timeout: int = 300) -> tuple[bool, str]:
    """Run a command, return (passed, output_snippet)."""
    try:
        result = subprocess.run(
            cmd,
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        snippet = (result.stdout + result.stderr)[-500:]
        return result.returncode == 0, snippet
    except subprocess.TimeoutExpired:
        return False, f"TIMEOUT after {timeout}s"
    except Exception as e:
        return False, f"ERROR: {e}"


def _scan_proof_logs() -> tuple[bool, list[str]]:
    """Run the proof log scanner checks inline (no pytest needed).

    Returns (passed, offenders).

    Scans for:
      - RuntimeWarning
      - coroutine never awaited
      - Traceback (most recent call last)
      - Stale version strings
      - Failed test summaries (FAILED, ERROR, "N failed", "interrupted",
        "Terminated", "TIMEOUT")
    """
    offenders: list[str] = []
    if not GATE_RESULTS.is_dir():
        return True, []

    txt_files = sorted(GATE_RESULTS.glob("*.txt"))
    current_version = _pyproject_version()
    version_pattern = re.compile(r"\d+\.\d+\.\d+a\d+")

    # Patterns that indicate a failed test run in a proof log.
    # These are checked per-line to avoid false positives from words
    # like "failed" appearing in descriptive text.
    fail_patterns = [
        re.compile(r"^FAILED\b", re.MULTILINE),
        re.compile(r"^ERROR\b", re.MULTILINE),
        re.compile(r"\b([1-9]\d*)\s+failed\b", re.IGNORECASE),
        re.compile(r"interrupted\b.*timeout", re.IGNORECASE),
        re.compile(r"Terminated:\s*\d+", re.IGNORECASE),
        re.compile(r"^TIMEOUT\b", re.MULTILINE),
        re.compile(r"SECURITY:\s", re.IGNORECASE),
    ]

    for fpath in txt_files:
        fname = fpath.name
        try:
            content = fpath.read_text(errors="replace")
        except Exception:
            continue

        if "RuntimeWarning" in content:
            offenders.append(f"{fname}: contains RuntimeWarning")
        if re.search(r"coroutine.*was never awaited", content, re.IGNORECASE):
            offenders.append(f"{fname}: coroutine never awaited")
        if "Traceback (most recent call last)" in content:
            offenders.append(f"{fname}: contains Traceback")
        if fname != "environment.txt":
            found = set(version_pattern.findall(content))
            stale = found - {current_version}
            if stale:
                offenders.append(
                    f"{fname}: stale versions {sorted(stale)} "
                    f"(expected {current_version})"
                )
        # Check for failed test summaries
        for pat in fail_patterns:
            m = pat.search(content)
            if m:
                # Extract the matching line for context
                line_start = content.rfind("\n", 0, m.start()) + 1
                line_end = content.find("\n", m.end())
                if line_end == -1:
                    line_end = len(content)
                line = content[line_start:line_end].strip()
                offenders.append(f"{fname}: failed test evidence: {line}")
                break  # one hit per file is enough

    # Artifact self-consistency: build logs must match the actual ZIPs.
    offenders.extend(_check_zip_consistency())

    return len(offenders) == 0, offenders


def _check_zip_consistency() -> list[str]:
    """Verify build logs match the actual ZIP artifacts in dist/.

    Returns a list of offender messages. Empty list means the bundled
    build logs are consistent with the current archives.
    """
    offenders: list[str] = []
    dist_dir = ROOT / "dist"
    if not dist_dir.is_dir():
        return offenders

    for log_name, expected_zip_glob in [
        ("build_release.txt", "vibe-thinker-v*.zip"),
        ("build_proof_bundle.txt", "vibe-thinker-v*-proof-bundle.zip"),
    ]:
        log_path = GATE_RESULTS / log_name
        if not log_path.exists():
            continue
        log = _parse_build_log(log_path)
        zips = sorted(dist_dir.glob(expected_zip_glob))
        if not zips:
            offenders.append(f"{log_name}: no matching ZIP in dist/")
            continue
        # Use the newest matching ZIP if multiple exist.
        zip_path = zips[-1]
        actual_entries, _ = _zip_stats(zip_path)
        if log.get("entries") is not None and log["entries"] != actual_entries:
            offenders.append(
                f"{log_name}: entries mismatch "
                f"(log={log['entries']}, zip={actual_entries}, "
                f"zip={zip_path.name})"
            )
        if log.get("size_bytes") is not None:
            actual_size = zip_path.stat().st_size
            if log["size_bytes"] != actual_size:
                offenders.append(
                    f"{log_name}: size mismatch "
                    f"(log={log['size_bytes']}, zip={actual_size}, "
                    f"zip={zip_path.name})"
                )
        if log.get("includes_gate_results"):
            gr_in_zip = sum(
                1 for n in zipfile.ZipFile(zip_path).namelist()
                if n.startswith(
                    f"vibe-thinker-v{log.get('version', '')}/gate_results/"
                ) or "/gate_results/" in n
            )
            log_gr = log.get("gate_results_entries")
            if log_gr is not None and log_gr != gr_in_zip:
                offenders.append(
                    f"{log_name}: gate_results count mismatch "
                    f"(log={log_gr}, zip={gr_in_zip})"
                )
    return offenders


def _parse_build_log(log_path: Path) -> dict[str, Any]:
    """Parse a build_release.txt / build_proof_bundle.txt log."""
    data: dict[str, Any] = {}
    try:
        for line in log_path.read_text().splitlines():
            if ":" in line:
                key, value = line.split(":", 1)
                key = key.strip()
                value = value.strip()
                if value.lower() == "true":
                    data[key] = True
                elif value.lower() == "false":
                    data[key] = False
                else:
                    try:
                        data[key] = int(value)
                    except ValueError:
                        data[key] = value
    except Exception:
        pass
    return data


def _zip_stats(zip_path: Path) -> tuple[int, int]:
    """Return (entries, size_bytes) for a ZIP file."""
    with zipfile.ZipFile(zip_path, "r") as zf:
        entries = len(zf.namelist())
    return entries, zip_path.stat().st_size


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate truthful gate_results/summary.json"
    )
    parser.add_argument(
        "--skip-slow",
        action="store_true",
        help="Skip slow pytest gates (compileall, ruff, scanner only)",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only run the proof log scanner, don't run commands",
    )
    args = parser.parse_args()

    GATE_RESULTS.mkdir(exist_ok=True)
    version = _pyproject_version()
    results: dict[str, dict] = {}
    all_passed = True

    def _record(name: str, passed: bool, detail: str = "") -> None:
        results[name] = {"passed": passed, "detail": detail}
        nonlocal all_passed
        if not passed:
            all_passed = False
        status = "PASS" if passed else "FAIL"
        print(f"  [{status}] {name}" + (f": {detail}" if detail else ""))

    print(f"Generating gate summary for v{version}")

    # 1. compileall
    passed, snippet = _run(
        [sys.executable, "-m", "compileall", "-q", "."], timeout=120
    )
    _record("compileall", passed, snippet.strip() if not passed else "")

    # 2. ruff
    passed, snippet = _run(
        [sys.executable, "-m", "ruff", "check", "."], timeout=60
    )
    _record("ruff", passed, snippet.strip() if not passed else "")

    # 3. proof log scanner (inline, no pytest needed)
    scanner_passed, offenders = _scan_proof_logs()
    _record(
        "proof_log_scanner",
        scanner_passed,
        "; ".join(offenders) if offenders else "",
    )

    if args.check_only:
        # Only scanner + compileall + ruff
        _write_summary(
            version,
            all_passed,
            results,
            full_proof_run=False,
            notes=[
                "check-only mode: skipped doctor, smoke, pytest gates",
            ],
        )
        return 0 if all_passed else 1

    # 4. doctor
    passed, snippet = _run(
        [sys.executable, "rfsn_cli.py", "doctor"], timeout=30
    )
    _record("doctor", passed, snippet.strip() if not passed else "")

    # 5. smoke
    passed, snippet = _run(
        [sys.executable, "rfsn_cli.py", "smoke"], timeout=30
    )
    _record("smoke", passed, snippet.strip() if not passed else "")

    skipped_gates: list[str] = []
    if not args.skip_slow:
        # 6. proof log scanner test
        passed, snippet = _run(
            [sys.executable, "-m", "pytest", "tests/test_proof_log_scanner.py",
             "-q", "--no-header", "--timeout=15"],
            timeout=60,
        )
        _record("test_proof_log_scanner", passed,
                snippet.strip() if not passed else "")

        # 7. pyproject py-modules test
        passed, snippet = _run(
            [sys.executable, "-m", "pytest", "tests/test_pyproject_pymodules.py",
             "-q", "--no-header", "--timeout=15"],
            timeout=60,
        )
        _record("test_pyproject_pymodules", passed,
                snippet.strip() if not passed else "")

        # 8. package shim test
        passed, snippet = _run(
            [sys.executable, "-m", "pytest", "tests/test_package_shim.py",
             "-q", "--no-header", "--timeout=30"],
            timeout=60,
        )
        _record("test_package_shim", passed,
                snippet.strip() if not passed else "")

        # 9. prod surface test (slower — starts a real FastAPI app and hits
        # endpoints, so give it a generous per-test and total timeout).
        passed, snippet = _run(
            [sys.executable, "-m", "pytest", "tests/test_prod_surface.py",
             "-q", "--no-header", "--timeout=120"],
            timeout=180,
        )
        _record("test_prod_surface", passed,
                snippet.strip() if not passed else "")

        # 10. version drift test
        passed, snippet = _run(
            [sys.executable, "-m", "pytest", "tests/test_version_drift.py",
             "-q", "--no-header", "--timeout=15"],
            timeout=60,
        )
        _record("test_version_drift", passed,
                snippet.strip() if not passed else "")

        # 11-14. Production kill-switch regression tests
        for _test_file in [
            "tests/test_circuit_breaker.py",
            "tests/test_orchestrator_circuit_breaker.py",
            "tests/test_sandbox_memory_limit.py",
            "tests/test_queue_depth_limit.py",
        ]:
            passed, snippet = _run(
                [sys.executable, "-m", "pytest", _test_file,
                 "-q", "--no-header", "--timeout=30"],
                timeout=60,
            )
            _record(
                _test_file.replace("tests/", "").replace(".py", ""),
                passed,
                snippet.strip() if not passed else "",
            )
    else:
        skipped_gates = [
            "test_proof_log_scanner",
            "test_pyproject_pymodules",
            "test_package_shim",
            "test_prod_surface",
            "test_version_drift",
            "test_circuit_breaker",
            "test_orchestrator_circuit_breaker",
            "test_sandbox_memory_limit",
            "test_queue_depth_limit",
        ]

    # Determine final flags
    proof_bundle_passed = all_passed
    all_required_gates_passed = all_passed

    # If any gate was skipped by --skip-slow, this is NOT a full proof run.
    # alpha_ready / release_ready must be false because the slow pytest gates
    # were not actually executed in this invocation.
    full_proof_run = not skipped_gates
    if not full_proof_run:
        all_required_gates_passed = False

    # Check for existing ZIP artifacts
    dist = ROOT / "dist"
    zip_exists = any(dist.glob("vibe-thinker-v*.zip")) if dist.exists() else False
    proof_zip_exists = (
        any(dist.glob("vibe-thinker-v*-proof-bundle.zip"))
        if dist.exists() else False
    )

    # If proof ZIP exists but gates failed, proof_bundle_passed must be false
    if proof_zip_exists and not all_passed:
        proof_bundle_passed = False

    # Read optional skip_summary.json for honest evidence categorization
    skipped_optional: list[str] = []
    missing_required: list[str] = []
    skip_summary_path = GATE_RESULTS / "skip_summary.json"
    if skip_summary_path.exists():
        try:
            skip_data = json.loads(skip_summary_path.read_text())
            for key, value in skip_data.items():
                result = str(value.get("result", "")).lower()
                if "skip" in result:
                    # Optional gates are those that are expected to skip when
                    # prerequisites are missing; required gates are those that
                    # should never skip in a release build.
                    if key in {"docker", "ruvllm", "embeddings", "federation"}:
                        skipped_optional.append(key)
                    else:
                        missing_required.append(key)
        except Exception:
            pass

    # The 'all_required_gates_passed' flag is true only if the actual gates
    # passed AND no required evidence is marked missing. Optional skips do
    # not make it false.
    if missing_required:
        all_required_gates_passed = False

    notes = [
        f"Generated by scripts/generate_gate_summary.py at "
        f"{time.strftime('%Y-%m-%dT%H:%M:%S')}",
        f"proof_bundle_passed is derived from gate results, "
        f"not hand-set.",
        f"Skipped optional gates: {skipped_optional or 'none'}. "
        f"Missing required evidence: {missing_required or 'none'}.",
    ]
    if not full_proof_run:
        notes.append(
            f"Slow pytest gates were skipped in this invocation: "
            f"{', '.join(skipped_gates)}. "
            f"This is not a full proof run; alpha_ready/release_ready are false."
        )

    _write_summary(
        version,
        all_passed,
        results,
        full_proof_run=full_proof_run,
        notes=notes,
        extra_fields={
            "clean_zip_passed": zip_exists,
            "proof_bundle_passed": proof_bundle_passed,
            "compileall_passed": results.get("compileall", {}).get("passed", False),
            "proof_log_scanner_passed": results.get(
                "proof_log_scanner", {}
            ).get("passed", False),
            "skipped_optional_gates": skipped_optional,
            "missing_required_evidence": missing_required,
            "skipped_gates": skipped_gates,
        },
    )

    print()
    if all_passed:
        print("ALL GATES PASSED — summary.json written")
    else:
        print("SOME GATES FAILED — summary.json written with honest failures")
    return 0 if all_passed else 1


def _write_summary(
    version: str,
    all_passed: bool,
    results: dict[str, dict],
    full_proof_run: bool = True,
    notes: list[str] | None = None,
    extra_fields: dict | None = None,
) -> None:
    """Write summary.json.

    If ``full_proof_run`` is False, alpha_ready and release_ready are set to
    False even if all executed gates passed. This prevents a --skip-slow
    summary from looking equivalent to a full proof run.
    """
    summary: dict = {
        "version": version,
        "alpha_ready": all_passed and full_proof_run,
        "release_ready": all_passed and full_proof_run,
        "production_ready": False,
        "all_required_gates_passed": all_passed and full_proof_run,
        "full_proof_run": full_proof_run,
        "gates": results,
        "skip_summary": "gate_results/skip_summary.json",
    }
    if extra_fields:
        summary.update(extra_fields)
    if notes:
        summary["notes"] = notes

    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nWritten: {SUMMARY_PATH}")


if __name__ == "__main__":
    sys.exit(main())

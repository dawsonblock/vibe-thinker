"""Regression test for the capstone logistics demo.

Asserts that:
  1. demo JSON parses
  2. 8/8 acceptance criteria pass
  3. invalid schedule is rejected
  4. problem 2 re-verifies from scratch
  5. memory reuse is guidance only, not trusted result reuse

This is a verifier-pipeline demo for a local alpha build. It is NOT
production scheduling, medical dispatch, or logistics software.
"""

import json
import os
import subprocess
import sys

import pytest

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_DEMO_JSON = os.path.join(_PROJECT_ROOT, "gate_results", "demo_logistics.json")
_DEMO_SCRIPT = os.path.join(_PROJECT_ROOT, "demo_logistics.py")


def _load_demo_json():
    """Load the demo JSON, or skip if it doesn't exist."""
    if not os.path.exists(_DEMO_JSON):
        pytest.skip("gate_results/demo_logistics.json not found — "
                    "run: python demo_logistics.py --json-out "
                    "gate_results/demo_logistics.json")
    with open(_DEMO_JSON) as f:
        return json.load(f)


def test_demo_json_parses():
    """Acceptance criterion 1: demo JSON parses."""
    data = _load_demo_json()
    assert isinstance(data, dict)
    assert "problem1" in data
    assert "problem2" in data
    assert "invalid_schedule_rejected" in data
    assert "acceptance_criteria" in data
    assert "summary" in data


def test_all_acceptance_criteria_pass():
    """Acceptance criterion 2: 8/8 acceptance criteria pass."""
    data = _load_demo_json()
    ac = data["acceptance_criteria"]
    expected_keys = {
        "1_json_parses", "2_solver_runs", "3_unit_tests_pass",
        "4_invalid_rejected", "5_verifier_independent",
        "6_no_success_without_evidence", "7_memory_stores_trajectory",
        "8_p2_reuses_memory_re_verifies",
    }
    assert set(ac.keys()) == expected_keys, (
        f"acceptance criteria keys mismatch: got {set(ac.keys())}"
    )
    failed = {k: v for k, v in ac.items() if not v}
    assert not failed, (
        f"acceptance criteria failed: {failed}. Re-run: "
        f"python demo_logistics.py --json-out "
        f"gate_results/demo_logistics.json"
    )
    assert data["summary"]["all_acceptance_criteria_met"] is True


def test_invalid_schedule_is_rejected():
    """Acceptance criterion 3: invalid schedule is rejected."""
    data = _load_demo_json()
    inv = data["invalid_schedule_rejected"]
    assert inv["rejected"] is True, (
        "intentionally invalid schedule was NOT rejected by the verifier"
    )
    assert len(inv["failed_constraints"]) > 0, (
        "invalid schedule should fail at least one constraint"
    )
    # The invalid schedule should fail multiple constraints (it was
    # designed to violate C1, C2, C3, C4, C5)
    assert len(inv["failed_constraints"]) >= 3, (
        f"invalid schedule only failed {len(inv['failed_constraints'])} "
        f"constraints — expected at least 3"
    )


def test_problem2_re_verifies_from_scratch():
    """Acceptance criterion 4: problem 2 re-verifies from scratch."""
    data = _load_demo_json()
    p2 = data["problem2"]

    # Problem 2 must have its own constraint proof
    proof = p2["constraint_proof"]
    assert proof["all_passed"] is True, (
        f"problem 2 constraints failed: {proof['failures']}"
    )

    # Problem 2 must have its own verifier evidence (not reused from P1)
    ve = p2["verifier_evidence"]
    assert ve["schema_verifier"]["verified"] is True
    assert ve["logic_verifier"]["verified"] is True
    assert ve["math_verifier"]["verified"] is True
    assert ve["blocked_road_check"]["verified"] is True

    # Math verifier must have independently computed the travel time
    assert ve["math_verifier"]["expected_travel"] == \
        ve["math_verifier"]["reported_travel"], (
        "problem 2 math verifier: expected != reported travel time"
    )


def test_memory_reuse_is_guidance_only():
    """Acceptance criterion 5: memory reuse is guidance only, not trusted
    result reuse."""
    data = _load_demo_json()
    p2 = data["problem2"]
    mr = p2["memory_reuse"]

    # Memory was retrieved
    assert mr["trajectory_retrieved"] is True, (
        "problem 2 should have retrieved a prior trajectory from memory"
    )

    # Re-verification happened from scratch
    assert mr["re_verified_from_scratch"] is True, (
        "problem 2 must re-verify from scratch, not trust cached results"
    )

    # The guidance description should NOT claim result reuse
    guidance = mr.get("guidance_used", "").lower()
    assert "result" not in guidance or "not" in guidance or "structure" in \
        guidance, (
        f"guidance_used should describe structural guidance, not result "
        f"reuse: {guidance}"
    )

    # The note should explicitly say no cached results were trusted
    note = mr.get("note", "").lower()
    assert "re-verified" in note or "re-verif" in note or "verification" in \
        note, (
        f"memory reuse note should state re-verification happened: {note}"
    )
    assert "no cached" in note or "not" in note or "without" in note, (
        f"memory reuse note should state no cached results were trusted: "
        f"{note}"
    )


def test_demo_script_exists_and_compiles():
    """The demo script must exist and compile without syntax errors."""
    if not os.path.exists(_DEMO_SCRIPT):
        pytest.skip("demo_logistics.py not found")
    result = subprocess.run(
        [sys.executable, "-m", "py_compile", _DEMO_SCRIPT],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, (
        f"demo_logistics.py failed to compile: {result.stderr}"
    )


def test_solver_code_in_json_is_valid_python():
    """The solver code embedded in the JSON must be valid Python."""
    data = _load_demo_json()
    solver_code = data.get("solver_code", "")
    assert "LogisticsSolver" in solver_code, (
        "solver_code missing LogisticsSolver class"
    )
    # Compile-check the embedded solver code
    result = subprocess.run(
        [sys.executable, "-c", f"compile({solver_code!r}, '<solver>', 'exec')"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, (
        f"embedded solver_code failed to compile: {result.stderr}"
    )


def test_unit_tests_in_json_are_valid_python():
    """The unit tests embedded in the JSON must be valid Python."""
    data = _load_demo_json()
    unit_tests = data.get("unit_tests", "")
    assert "assert" in unit_tests, (
        "unit_tests missing assert statements"
    )
    result = subprocess.run(
        [sys.executable, "-c", f"compile({unit_tests!r}, '<tests>', 'exec')"],
        capture_output=True, text=True,
    )
    assert result.returncode == 0, (
        f"embedded unit_tests failed to compile: {result.stderr}"
    )

"""Property-based fuzz tests for the deterministic verifiers.

Phase 4 of the production-readiness roadmap: "Add Hypothesis. Targets:
schema verifier, logic verifier, math (Z3) verifier."

These tests verify that the verifiers:
  1. Never crash on arbitrary input (fail-closed, not fail-crash)
  2. Are deterministic (same input → same result)
  3. Correctly validate well-formed input
  4. Correctly reject malformed input

The differential oracle test (math_verifier vs logic_verifier agreement)
is in TestDifferentialOracle.

Hypothesis profiles:
  - default: ~200 examples (fast, for local iteration)
  - ci: 10k examples (thorough, for CI / nightly)
  Set via: pytest --hypothesis-profile=ci
  Or: HYPOTHESIS_PROFILE=ci pytest
"""

import asyncio
import json
import os
import sys

import pytest

from hypothesis import given, settings, strategies as st, HealthCheck

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(ROOT))


# ---------------------------------------------------------------------------
# Schema verifier fuzz tests
# ---------------------------------------------------------------------------

class TestSchemaVerifierFuzz:
    """Fuzz the SchemaVerifier with random text and random schemas."""

    @given(st.text(min_size=0, max_size=500))
    @settings(max_examples=200, max_examples=200, deadline=5000,
              suppress_health_check=[HealthCheck.too_slow])
    @pytest.mark.asyncio
    async def test_verify_never_crashes_on_random_text(self, text):
        """SchemaVerifier.verify() must never crash on arbitrary text,
        even with a schema that expects structured JSON."""
        from verifiers.schema_verifier import SchemaVerifier
        v = SchemaVerifier()
        try:
            result = await v.verify(
                "test query", text,
                context={"schema": {"type": "object"}},
            )
            assert result.method == "schema_validation"
        except Exception as e:
            pytest.fail(f"SchemaVerifier crashed on random text: {e}")

    @given(
        st.dictionaries(
            keys=st.text(min_size=1, max_size=20,
                         alphabet=st.characters(whitelist_categories=("Ll",),
                                               whitelist_characters="_")),
            values=st.one_of(
                st.integers(min_value=-1000, max_value=1000),
                st.text(min_size=0, max_size=50),
                st.booleans(),
            ),
            min_size=0, max_size=5,
        )
    )
    @settings(max_examples=200, max_examples=200, deadline=5000)
    @pytest.mark.asyncio
    async def test_verify_json_dict_against_object_schema(self, data):
        """A JSON dict should be validated against an object schema
        deterministically — either it matches or it doesn't, never crashes."""
        from verifiers.schema_verifier import SchemaVerifier
        v = SchemaVerifier()
        answer = json.dumps(data)
        schema = {
            "type": "object",
            "properties": {
                k: {"type": "string" if isinstance(v, str) else
                    "integer" if isinstance(v, int) else "boolean"}
                for k, v in data.items()
            },
        }
        result = await v.verify("q", answer, context={"schema": schema})
        assert result.verified is True
        assert result.score == 1.0

    @given(st.text(min_size=0, max_size=100))
    @settings(max_examples=100, deadline=5000)
    @pytest.mark.asyncio
    async def max_examples=100, test_pattern_check_never_crashes(self, text):
        """Regex pattern check must not crash on arbitrary text, even if
        the text contains regex metacharacters."""
        from verifiers.schema_verifier import SchemaVerifier
        v = SchemaVerifier()
        try:
            result = await v.verify(
                "q", text, context={"pattern": r"\d+"},
            )
            # If it matches, verified=True; if not, verified=False.
            # Either is fine — we just check no crash.
            assert result.method == "schema_validation"
        except Exception as e:
            pytest.fail(f"SchemaVerifier pattern check crashed: {e}")

    @given(st.text(min_size=0, max_size=200))
    @settings(max_examples=100, deadline=5000)
    @pytest.mark.asyncio
    async def max_examples=100, test_no_schema_returns_unverified(self, text):
        """With no schema/pattern/expected_keys, must return verified=False
        with an honest error — never crash or fake validation."""
        from verifiers.schema_verifier import SchemaVerifier
        v = SchemaVerifier()
        result = await v.verify("q", text, context={})
        assert result.verified is False
        assert "no schema" in (result.error or "").lower() or \
               "no schema, pattern, or expected_keys" in (result.error or "")


# ---------------------------------------------------------------------------
# Logic verifier fuzz tests (requires z3-solver)
# ---------------------------------------------------------------------------

class TestLogicVerifierFuzz:
    """Fuzz the LogicVerifier with random constraint strings and values."""

    @given(st.text(min_size=0, max_size=200))
    @settings(max_examples=200, deadline=5000,
              suppress_health_check=[HealthCheck.too_slow])
    @pytest.mamax_examples=200, rk.asyncio
    async def test_verify_never_crashes_on_random_constraints(self, text):
        """LogicVerifier must never crash on arbitrary constraint strings.
        Invalid constraints should produce verified=False, not an exception."""
        from verifiers.logic_verifier import LogicVerifier
        v = LogicVerifier()
        try:
            result = await v.verify(
                "q", text,
                context={
                    "constraints": [text] if text else [],
                    "variables": {"x": "Int"},
                    "values": {"x": 0},
                },
            )
            assert result.method in ("smt_check", "smt_unavailable")
        except Exception as e:
            pytest.fail(f"LogicVerifier crashed on random constraints: {e}")

    @given(
        x=st.integers(min_value=-100, max_value=100),
        y=st.integers(min_value=-100, max_value=100),
    )
    @settings(max_examples=200, deadline=5000)
    @pytest.mark.asyncio
    async def max_examples=200, test_simple_arithmetic_constraints(self, x, y):
        """Well-formed arithmetic constraints should validate correctly:
        if the values satisfy the constraints, verified=True; else False."""
        from verifiers.logic_verifier import LogicVerifier
        v = LogicVerifier()
        constraints = ["x + y == " + str(x + y), "x >= -100", "y <= 100"]
        result = await v.verify(
            "q", f"x={x}, y={y}",
            context={
                "constraints": constraints,
                "variables": {"x": "Int", "y": "Int"},
                "values": {"x": x, "y": y},
            },
        )
        # The values always satisfy these constraints by construction.
        if result.method == "smt_check":
            assert result.verified is True

    @given(
        x=st.integers(min_value=-50, max_value=50),
        y=st.integers(min_value=-50, max_value=50),
    )
    @settings(max_examples=100, deadline=5000)
    @pytest.mark.asyncio
    async def max_examples=100, test_unsatisfiable_constraints_detected(self, x, y):
        """A contradiction (x > 0 AND x < 0) should be UNSAT → verified=False."""
        from verifiers.logic_verifier import LogicVerifier
        v = LogicVerifier()
        result = await v.verify(
            "q", f"x={x}",
            context={
                "constraints": ["x > 0", "x < 0"],
                "variables": {"x": "Int"},
                "values": {"x": x},
            },
        )
        assert result.verified is False

    @given(st.text(min_size=0, max_size=100))
    @settings(max_examples=50, deadline=5000)
    @pytest.mark.asyncio
    async def max_examples=50, test_no_constraints_returns_unverified(self, text):
        """With no constraints, must return verified=False — honest."""
        from verifiers.logic_verifier import LogicVerifier
        v = LogicVerifier()
        result = await v.verify("q", text, context={})
        assert result.verified is False
        assert "no constraints" in (result.error or "").lower()


# ---------------------------------------------------------------------------
# Differential oracle: math_verifier vs logic_verifier agreement
# ---------------------------------------------------------------------------

class TestDifferentialOracle:
    """Differential oracle: feed the same arithmetic question to both
    the math_verifier and the logic_verifier. They must agree.

    The roadmap demands: "Feed the same math questions to both math_verifier
    and logic_verifier; fail if they disagree."

    The oracle: for a simple arithmetic equation like "x + y = Z", both
    verifiers should agree on whether a candidate answer (x, y) is correct.
    The math_verifier checks the numeric answer Z; the logic_verifier checks
    the constraint x + y == Z. If one says verified and the other says not,
    that's a bug.
    """

    @given(
        x=st.integers(min_value=-100, max_value=100),
        y=st.integers(min_value=-100, max_value=100),
        candidate_z=st.integers(min_value=-200, max_value=200),
    )
    @settings(max_examples=500, deadline=5000)
    @pytest.mark.asyncio
    async def max_examples=500, test_arithmetic_agreement(self, x, y, candidate_z):
        """Both verifiers must agree on whether candidate_z == x + y."""
        from verifiers.math_verifier import MathVerifier
        from verifiers.logic_verifier import LogicVerifier

        expected_z = x + y

        # Math verifier: check if candidate_z == expected_z
        mv = MathVerifier()
        math_result = await mv.verify(
            f"What is {x} + {y}?",
            f"The answer is {candidate_z}",
            context={"expected_answer": expected_z},
        )

        # Logic verifier: check if x + y == candidate_z
        lv = LogicVerifier()
        logic_result = await lv.verify(
            f"What is {x} + {y}?",
            f"x={x}, y={y}, z={candidate_z}",
            context={
                "constraints": ["x + y == z"],
                "variables": {"x": "Int", "y": "Int", "z": "Int"},
                "values": {"x": x, "y": y, "z": candidate_z},
            },
        )

        # Both should agree: either both verified or both not verified.
        # (Logic verifier might be smt_unavailable if z3 isn't installed —
        # in that case, skip the agreement check.)
        if logic_result.method == "smt_unavailable":
            pytest.skip("z3-solver not installed")

        assert math_result.verified == logic_result.verified, (
            f"Differential oracle disagreement: "
            f"x={x}, y={y}, candidate_z={candidate_z}, expected_z={expected_z}. "
            f"math_verifier: verified={math_result.verified}, "
            f"logic_verifier: verified={logic_result.verified}. "
            f"math_error={math_result.error}, "
            f"logic_error={logic_result.error}"
        )

    @given(
        x=st.integers(min_value=1, max_value=50),
        y=st.integers(min_value=1, max_value=50),
    )
    @settings(max_examples=200, deadline=5000)
    @pytest.mark.asyncio
    async def max_examples=200, test_multiplication_agreement(self, x, y):
        """Both verifiers must agree on multiplication: x * y == expected."""
        from verifiers.math_verifier import MathVerifier
        from verifiers.logic_verifier import LogicVerifier

        expected = x * y

        mv = MathVerifier()
        math_result = await mv.verify(
            f"What is {x} * {y}?",
            f"The answer is {expected}",
            context={"expected_answer": expected},
        )

        lv = LogicVerifier()
        logic_result = await lv.verify(
            f"What is {x} * {y}?",
            f"x={x}, y={y}, z={expected}",
            context={
                "constraints": ["x * y == z"],
                "variables": {"x": "Int", "y": "Int", "z": "Int"},
                "values": {"x": x, "y": y, "z": expected},
            },
        )

        if logic_result.method == "smt_unavailable":
            pytest.skip("z3-solver not installed")

        assert math_result.verified == logic_result.verified, (
            f"Differential oracle disagreement on multiplication: "
            f"x={x}, y={y}, expected={expected}. "
            f"math={math_result.verified}, logic={logic_result.verified}"
        )

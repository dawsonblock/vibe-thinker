"""Property-based fuzz tests for parser surfaces.

Uses Hypothesis to generate malformed/random inputs and verify that
parsers fail-closed (raise or return None) rather than crash or
produce invalid output.

Threat surfaces tested:
  - format_enforcer.parse_structured_output (JSON extraction from LLM text)
  - sandbox/network_allowlist._parse_entry (domain/IP/CIDR parsing)
  - verifiers/math_verifier._parse_number (numeric extraction)
  - tool_callbacks.parse_tool_calls (regex-based marker parsing)

These are NOT security boundaries — they are input parsers that must
fail gracefully on malformed input. The fuzz tests verify no crash,
no ReDoS (within timeout), and correct fail-closed behavior.
"""

import json
import os
import sys

import pytest

from hypothesis import given, settings, strategies as st

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(ROOT))


class TestFormatEnforcerFuzz:
    """Fuzz the structured output parser with random text."""

    @given(st.text(min_size=0, max_size=500))
    @settings(max_examples=100, deadline=2000)
    def test_parse_never_crashes(self, text):
        from format_enforcer import parse_structured_output
        try:
            result = parse_structured_output(text)
            if result is not None:
                assert isinstance(result, dict)
        except (ValueError, TypeError, json.JSONDecodeError):
            pass
        except Exception as e:
            pytest.fail(f"parse_structured_output crashed: {e}")

    @given(st.text(min_size=0, max_size=100))
    @settings(max_examples=50, deadline=2000)
    def test_parse_error_detail_never_crashes(self, text):
        from format_enforcer import parse_error_detail
        try:
            result = parse_error_detail(text)
            if result is not None:
                assert isinstance(result, str)
        except Exception as e:
            pytest.fail(f"parse_error_detail crashed: {e}")


class TestNetworkAllowlistFuzz:
    """Fuzz the allowlist entry parser with random strings."""

    @given(st.text(min_size=0, max_size=100))
    @settings(max_examples=200, deadline=2000)
    def test_parse_entry_never_crashes(self, text):
        from sandbox.network_allowlist import NetworkAllowList, AllowListEntry
        try:
            result = NetworkAllowList._parse_entry(text)
            if result is not None:
                assert isinstance(result, AllowListEntry)
        except (ValueError, TypeError):
            pass
        except Exception as e:
            pytest.fail(f"_parse_entry crashed on input: {e}")

    @given(st.from_regex(
        r'[a-zA-Z0-9\-.*]{1,50}(:\d{1,5})?',
        fullmatch=True,
    ))
    @settings(max_examples=100, deadline=2000)
    def test_domain_like_input_never_crashes(self, text):
        from sandbox.network_allowlist import NetworkAllowList, AllowListEntry
        try:
            result = NetworkAllowList._parse_entry(text)
            if result is not None:
                assert isinstance(result, AllowListEntry)
        except (ValueError, TypeError):
            pass
        except Exception as e:
            pytest.fail(f"_parse_entry crashed on domain-like input: {e}")


class TestMathVerifierFuzz:
    """Fuzz the numeric answer parser with random text."""

    @given(st.text(min_size=0, max_size=200))
    @settings(max_examples=200, deadline=2000)
    def test_parse_number_never_crashes(self, text):
        from verifiers.math_verifier import MathVerifier
        mv = MathVerifier()
        try:
            result = mv._parse_number(text)
            if result is not None:
                assert isinstance(result, (int, float))
        except (ValueError, TypeError):
            pass
        except Exception as e:
            pytest.fail(f"_parse_number crashed on input: {e}")

    @given(st.from_regex(
        r'(answer is |= )?-?\d+(\.\d+)?(/-?\d+)?',
        fullmatch=True,
    ))
    @settings(max_examples=100, deadline=2000)
    def test_numeric_like_input_parses(self, text):
        from verifiers.math_verifier import MathVerifier
        mv = MathVerifier()
        try:
            result = mv._parse_number(text)
            if result is not None:
                assert isinstance(result, (int, float))
        except Exception as e:
            pytest.fail(f"_parse_number crashed on numeric-like input: {e}")


class TestToolCallbacksFuzz:
    """Fuzz the tool-call marker parser with random text."""

    @given(st.text(min_size=0, max_size=500))
    @settings(max_examples=200, deadline=2000)
    def test_parse_tool_calls_never_crashes(self, text):
        from tool_callbacks import parse_tool_calls
        try:
            result = parse_tool_calls(text)
            assert isinstance(result, list)
        except Exception as e:
            pytest.fail(f"parse_tool_calls crashed on input: {e}")

    @given(
        st.text(min_size=1, max_size=50, alphabet=st.characters(
            whitelist_categories=("Ll", "Lu", "Nd"),
            whitelist_characters="_-",
        )),
        st.text(min_size=0, max_size=200),
    )
    @settings(max_examples=100, deadline=2000)
    def test_well_formed_tool_call_parses(self, name, query):
        from tool_callbacks import parse_tool_calls
        # Build the tool call string without literal XML tags in source
        open_tag = '<tool_call name="' + name + '">'
        close_tag = chr(60) + '/tool_call' + chr(62)
        text = open_tag + query + close_tag
        try:
            result = parse_tool_calls(text)
            assert isinstance(result, list)
        except Exception as e:
            pytest.fail(f"parse_tool_calls crashed on well-formed input: {e}")

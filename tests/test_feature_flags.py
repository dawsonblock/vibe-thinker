"""Tests for the feature flags module (Phase 7).

T5-19: Standardized FEATURE_RUVLLM/FEATURE_FEDERATION/FEATURE_WEBUI env vars.
"""

import os
import sys
from unittest.mock import patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(ROOT))

from feature_flags import (  # noqa: E402
    is_ruvllm_enabled,
    is_federation_enabled,
    is_webui_enabled,
)


class TestFeatureRuvllm:
    """FEATURE_RUVLLM flag."""

    def test_default_disabled(self):
        with patch.dict(os.environ, {}, clear=True):
            assert not is_ruvllm_enabled()

    def test_feature_flag_true(self):
        with patch.dict(os.environ, {"FEATURE_RUVLLM": "true"}, clear=True):
            assert is_ruvllm_enabled()

    def test_feature_flag_1(self):
        with patch.dict(os.environ, {"FEATURE_RUVLLM": "1"}, clear=True):
            assert is_ruvllm_enabled()

    def test_feature_flag_yes(self):
        with patch.dict(os.environ, {"FEATURE_RUVLLM": "yes"}, clear=True):
            assert is_ruvllm_enabled()

    def test_feature_flag_false(self):
        with patch.dict(os.environ, {"FEATURE_RUVLLM": "false"}, clear=True):
            assert not is_ruvllm_enabled()

    def test_legacy_alias_vibe_ruvllm_enabled(self):
        with patch.dict(os.environ, {"VIBE_RUVLLM": "enabled"}, clear=True):
            assert is_ruvllm_enabled()

    def test_legacy_alias_vibe_ruvllm_disabled(self):
        with patch.dict(os.environ, {"VIBE_RUVLLM": "disabled"}, clear=True):
            assert not is_ruvllm_enabled()

    def test_feature_flag_takes_precedence_over_legacy(self):
        """FEATURE_RUVLLM takes precedence over VIBE_RUVLLM."""
        with patch.dict(os.environ, {
            "FEATURE_RUVLLM": "false",
            "VIBE_RUVLLM": "enabled",
        }, clear=True):
            assert not is_ruvllm_enabled()

    def test_case_insensitive(self):
        with patch.dict(os.environ, {"FEATURE_RUVLLM": "TRUE"}, clear=True):
            assert is_ruvllm_enabled()


class TestFeatureFederation:
    """FEATURE_FEDERATION flag."""

    def test_default_disabled(self):
        with patch.dict(os.environ, {}, clear=True):
            assert not is_federation_enabled()

    def test_feature_flag_true(self):
        with patch.dict(
            os.environ, {"FEATURE_FEDERATION": "true"}, clear=True
        ):
            assert is_federation_enabled()

    def test_implied_by_federation_url(self):
        with patch.dict(os.environ, {
            "FEDERATION_URL": "http://federation:8080",
        }, clear=True):
            assert is_federation_enabled()

    def test_feature_flag_overrides_federation_url(self):
        """FEATURE_FEDERATION=false overrides FEDERATION_URL being set."""
        with patch.dict(os.environ, {
            "FEATURE_FEDERATION": "false",
            "FEDERATION_URL": "http://federation:8080",
        }, clear=True):
            assert not is_federation_enabled()

    def test_empty_federation_url_does_not_imply(self):
        with patch.dict(os.environ, {
            "FEDERATION_URL": "",
        }, clear=True):
            assert not is_federation_enabled()


class TestFeatureWebui:
    """FEATURE_WEBUI flag."""

    def test_default_enabled(self):
        """Web UI is enabled by default (it's the primary interface)."""
        with patch.dict(os.environ, {}, clear=True):
            assert is_webui_enabled()

    def test_explicit_true(self):
        with patch.dict(os.environ, {"FEATURE_WEBUI": "true"}, clear=True):
            assert is_webui_enabled()

    def test_explicit_false(self):
        with patch.dict(os.environ, {"FEATURE_WEBUI": "false"}, clear=True):
            assert not is_webui_enabled()

    def test_explicit_0(self):
        with patch.dict(os.environ, {"FEATURE_WEBUI": "0"}, clear=True):
            assert not is_webui_enabled()

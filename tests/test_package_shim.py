"""Tests for the vibe_thinker package shim.

Verifies that both the legacy flat-root imports and the new package-
style imports work simultaneously, and that the re-exported modules
are the same objects (not copies).
"""

import importlib

import pytest


class TestPackageShim:
    """vibe_thinker/ package re-exports root modules correctly."""

    CORE_MODULES = [
        "hybrid_orchestrator",
        "bitemporal_log",
        "chain_verifier",
        "feature_flags",
        "signers",
        "scoring",
        "metrics",
        "vt_config",
    ]

    @pytest.mark.parametrize("modname", CORE_MODULES)
    def test_package_import_works(self, modname):
        """from vibe_thinker import <mod> should work."""
        mod = importlib.import_module(f"vibe_thinker.{modname}")
        assert mod is not None

    @pytest.mark.parametrize("modname", CORE_MODULES)
    def test_submodule_import_works(self, modname):
        """from vibe_thinker.<mod> import <something> should work."""
        # Import the module and check it's the same as the root module
        pkg_mod = importlib.import_module(f"vibe_thinker.{modname}")
        root_mod = importlib.import_module(modname)
        # The proxy replaces sys.modules entry, so they
        # should be the same object
        assert pkg_mod is root_mod

    def test_legacy_import_still_works(self):
        """Legacy flat-root import should still work (no breakage)."""
        from hybrid_orchestrator import HybridReasoningOrchestrator
        assert HybridReasoningOrchestrator is not None

    def test_package_has_version(self):
        """The vibe_thinker package should expose __version__."""
        import vibe_thinker
        assert hasattr(vibe_thinker, "__version__")
        assert isinstance(vibe_thinker.__version__, str)

    def test_package_all_lists_modules(self):
        """The vibe_thinker package should expose __all__."""
        import vibe_thinker
        assert hasattr(vibe_thinker, "__all__")
        assert "hybrid_orchestrator" in vibe_thinker.__all__
        assert "chain_verifier" in vibe_thinker.__all__

    def test_import_key_class_via_package(self):
        """Import a key class through the package namespace."""
        from vibe_thinker.hybrid_orchestrator import (
            HybridReasoningOrchestrator,
        )
        from vibe_thinker.chain_verifier import verify_chain_file
        from vibe_thinker.feature_flags import (
            is_ruvllm_enabled,
        )
        assert HybridReasoningOrchestrator is not None
        assert callable(verify_chain_file)
        assert callable(is_ruvllm_enabled)

    def test_real_module_lives_in_package(self):
        """The real implementation must be under vibe_thinker/, not the root."""
        import os
        pkg_file = os.path.join(
            os.path.dirname(__file__), "..", "vibe_thinker", "hybrid_orchestrator.py"
        )
        root_file = os.path.join(
            os.path.dirname(__file__), "..", "hybrid_orchestrator.py"
        )
        assert os.path.exists(pkg_file), "Real module missing in vibe_thinker/"
        # The root file should now be a small wrapper, not the 160KB implementation.
        assert os.path.getsize(root_file) < 1000, "Root file still contains real implementation"

    def test_optional_module_missing_is_silent(self):
        """Modules with missing optional deps should not crash the import."""
        # federation_server requires fastapi; if not installed, the
        # import in __init__.py should skip it silently.
        import vibe_thinker
        # The package should still load regardless of optional deps
        assert vibe_thinker is not None

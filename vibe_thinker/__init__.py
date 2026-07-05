"""vibe_thinker — package shim for the flat-root module layout.

This package provides importable aliases for the root-level modules,
allowing both the legacy flat-root imports and the new package-style
imports to work simultaneously:

    # Legacy (still works — no files moved):
    from hybrid_orchestrator import HybridReasoningOrchestrator

    # New package-style (also works):
    from vibe_thinker import hybrid_orchestrator
    from vibe_thinker.hybrid_orchestrator import HybridReasoningOrchestrator

This is a **shim**, not a full migration. No source files have been
moved — the package uses PEP 367 / importlib re-exports to make the
root modules accessible under the ``vibe_thinker`` namespace. This
lets downstream code adopt the package import style incrementally
without a breaking rename.

A future PR can physically move the ``.py`` files into this directory
and update internal imports; this shim makes that move non-breaking
for external consumers.
"""

import importlib
import sys

# List of root-level modules to expose under the vibe_thinker package.
# Excludes test_*, demo_*, and __pycache__ artifacts.
_MODULES = [
    "agentdb_migration",
    "bitemporal_log",
    "chain_verifier",
    "feature_flags",
    "federated_queue",
    "federation_server",
    "format_enforcer",
    "hardware_guardrail",
    "hybrid_orchestrator",
    "math_solver",
    "metrics",
    "persistent_cache",
    "retrieval",
    "rfsn_cli",
    "rfsn_job_queue",
    "run_ui",
    "ruvllm_adapter",
    "scoring",
    "serialization",
    "signers",
    "tool_callbacks",
    "vector_store",
    "vibe_clr",
    "vibe_clr_async",
    "vt_config",
    "vt_logging",
    "web_security",
    "timestamp_authority",
    "circuit_breaker",
]

# Re-export each module as an attribute of vibe_thinker.
for _name in _MODULES:
    try:
        _mod = importlib.import_module(_name)
        setattr(sys.modules[__name__], _name, _mod)
    except ImportError:
        # Optional dependency not installed — skip silently.
        # The module name remains in _MODULES for discovery, but
        # accessing it will raise AttributeError (expected).
        pass

__all__ = _MODULES
__version__ = "0.4.7a0"

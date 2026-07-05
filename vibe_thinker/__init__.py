"""vibe_thinker — real package with root-level compatibility wrappers.

The canonical implementation now lives under ``vibe_thinker/``. Each
root-level ``.py`` file is a thin compatibility wrapper that re-exports
the package module, so both import styles continue to work:

    # Legacy (still works via root wrapper):
    from hybrid_orchestrator import HybridReasoningOrchestrator

    # New package-style (preferred):
    from vibe_thinker import hybrid_orchestrator
    from vibe_thinker.hybrid_orchestrator import HybridReasoningOrchestrator

The root wrappers are intentionally small and import-only; the real
source, tests, and documentation live inside the ``vibe_thinker``
package. This preserves backward compatibility for flat-root imports
while making the project a normal, installable Python package.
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

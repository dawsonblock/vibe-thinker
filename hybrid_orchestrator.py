"""Compatibility wrapper — re-exports vibe_thinker.hybrid_orchestrator.

Keep this file at the root so legacy flat-root imports continue to work.
The real implementation now lives in `vibe_thinker/hybrid_orchestrator.py`.
"""

import importlib as _il
import sys as _sys

_mod = _il.import_module("vibe_thinker.hybrid_orchestrator")
_sys.modules[__name__] = _mod


def __getattr__(name):
    """Delegate attribute access for static analyzers."""
    return getattr(_mod, name)

if __name__ == "__main__":
    if hasattr(_mod, "main"):
        _mod.main()

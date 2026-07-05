"""Compatibility wrapper — re-exports vibe_thinker.run_ui.

Keep this file at the root so legacy flat-root imports continue to work.
The real implementation now lives in `vibe_thinker/run_ui.py`.
"""

import importlib as _il
import os as _os
import sys as _sys


def _early_version():
    """Print version from pyproject.toml without importing heavy deps."""
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib  # type: ignore
    root = _os.path.dirname(_os.path.abspath(__file__))
    with open(_os.path.join(root, "pyproject.toml"), "rb") as _f:
        data = tomllib.load(_f)
    print(data["project"]["version"])
    _sys.stdout.flush()
    _sys.exit(0)


def _early_help():
    """Print a minimal help message without importing heavy deps."""
    print("run_ui.py — launch the Vibe Thinker web UI")
    print("Usage: python run_ui.py [OPTIONS]")
    print("See python run_ui.py --full-help for all options.")
    _sys.stdout.flush()
    _sys.exit(0)


if __name__ == "__main__":
    if "--version" in _sys.argv:
        _early_version()
    if "--help" in _sys.argv:
        _early_help()

_mod = _il.import_module("vibe_thinker.run_ui")
_sys.modules[__name__] = _mod


def __getattr__(name):
    """Delegate attribute access for static analyzers."""
    return getattr(_mod, name)

if __name__ == "__main__":
    if hasattr(_mod, "main"):
        _mod.main()

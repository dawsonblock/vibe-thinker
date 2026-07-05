"""Compatibility wrapper — re-exports vibe_thinker.rfsn_cli.

Keep this file at the root so legacy flat-root imports continue to work.
The real implementation now lives in `vibe_thinker/rfsn_cli.py`.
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


# Handle --version before loading the heavy real module. This preserves the
# fast-path contract for `python rfsn_cli.py --version`.
if __name__ == "__main__" and "--version" in _sys.argv:
    _early_version()

_mod = _il.import_module("vibe_thinker.rfsn_cli")
_sys.modules[__name__] = _mod


def __getattr__(name):
    """Delegate attribute access for static analyzers."""
    return getattr(_mod, name)

if __name__ == "__main__":
    if hasattr(_mod, "main"):
        _mod.main()

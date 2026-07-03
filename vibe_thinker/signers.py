"""Proxy module — re-exports root-level signers.

This file exists so that from vibe_thinker.signers import X
works alongside the legacy from signers import X. Do not
edit directly; edit the root-level module instead.
"""

import importlib as _il
import sys as _sys

_mod = _il.import_module("signers")
_sys.modules[__name__] = _mod


def __getattr__(name):
    """Delegate attribute access to the root module.

    This exists for static analyzers (Pylint, Pyright, mypy) that
    cannot resolve the sys.modules replacement trick. At runtime,
    this function is never called because sys.modules already
    points to the root module.
    """
    return getattr(_mod, name)

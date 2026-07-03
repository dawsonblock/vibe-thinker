"""Auto-generated proxy module — re-exports the root-level serialization module.

This file exists so that ``from vibe_thinker.serialization import X`` works
alongside the legacy ``from serialization import X``. Do not edit directly;
edit the root-level module instead.
"""

import importlib as _il
import sys as _sys

_mod = _il.import_module("serialization")
_sys.modules[__name__] = _mod

"""Verify pyproject.toml py-modules includes all root-level .py modules.

This is a fast static check (no wheel build needed) that catches the
exact class of bug where a new root-level module is added but not
listed in py-modules — causing wheel installs to silently miss it
while source-tree tests pass.
"""

import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(ROOT))


def _pyproject_pymodules():
    """Extract the py-modules list from pyproject.toml."""
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib
    with open(os.path.join(ROOT, "pyproject.toml"), "rb") as f:
        data = tomllib.load(f)
    return set(data.get("tool", {}).get("setuptools", {})
               .get("py-modules", []))


def _root_python_modules():
    """List root-level .py files that should be in py-modules.

    Excludes demo/test scripts (which are not meant to be installed).
    """
    exclude_prefixes = ("demo", "test_", "test.", "tmp_")
    modules = []
    for fname in os.listdir(ROOT):
        if not fname.endswith(".py"):
            continue
        modname = fname[:-3]
        if any(modname.startswith(p) for p in exclude_prefixes):
            continue
        if modname == "__init__":
            continue
        modules.append(modname)
    return set(modules)


class TestPyprojectPymodules:
    """Every root-level module must be in py-modules."""

    def test_all_root_modules_listed(self):
        """All root .py files (except demos/tests) must be in py-modules."""
        root_mods = _root_python_modules()
        pyproject_mods = _pyproject_pymodules()
        missing = root_mods - pyproject_mods
        assert not missing, (
            f"Root modules not in py-modules (wheel install will "
            f"break): {sorted(missing)}"
        )

    @pytest.mark.parametrize("modname", [
        "chain_verifier",
        "feature_flags",
        "timestamp_authority",
    ])
    def test_new_modules_in_pymodules(self, modname):
        """The D1-D4 new modules must be in py-modules."""
        pyproject_mods = _pyproject_pymodules()
        assert modname in pyproject_mods, (
            f"{modname} not in py-modules — wheel install will break"
        )

    def test_no_phantom_modules(self):
        """py-modules should not list modules that don't exist."""
        root_mods = _root_python_modules()
        pyproject_mods = _pyproject_pymodules()
        # Allow py-modules to include modules that exist as packages
        # (e.g. if someone lists a package dir). But flag entries that
        # don't exist at all.
        phantom = pyproject_mods - root_mods
        # Filter out entries that exist as directories (packages)
        real_phantom = set()
        for mod in phantom:
            mod_path = os.path.join(ROOT, mod + ".py")
            pkg_path = os.path.join(ROOT, mod, "__init__.py")
            if not os.path.exists(mod_path) and \
               not os.path.exists(pkg_path):
                real_phantom.add(mod)
        assert not real_phantom, (
            f"py-modules lists non-existent modules: "
            f"{sorted(real_phantom)}"
        )

    def test_package_mirror_exists(self):
        """Every root wrapper in py-modules must have a real implementation
        under vibe_thinker/."""
        pyproject_mods = _pyproject_pymodules()
        missing_mirror = set()
        for mod in pyproject_mods:
            pkg_path = os.path.join(ROOT, "vibe_thinker", mod + ".py")
            if not os.path.exists(pkg_path):
                missing_mirror.add(mod)
        assert not missing_mirror, (
            f"Root wrappers without vibe_thinker/ mirror: "
            f"{sorted(missing_mirror)}"
        )

"""Version-drift test — ensures proof metadata matches the
actual package version.

The roadmap demands: "If any mismatch [between pyproject.toml version,
vibe-thinker --version, gate_results/summary.json, release/proof ZIP filename],
fail hard."

This test compares four sources of truth:
  1. pyproject.toml [project] version
  2. `vibe-thinker --version` (importlib.metadata)
  3. gate_results/summary.json "version" field
  4. dist/vibe-thinker-v*.zip filename (if any ZIPs exist)

If any pair disagrees, the test fails with a clear diff showing which
sources are stale. This prevents the exact bug that occurred: pyproject
was bumped to 0.4.7a0 but summary.json still said 0.4.6a9.
"""

import json
import os
import re
import subprocess
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(ROOT))


def _pyproject_version() -> str:
    """Extract the version from pyproject.toml."""
    try:
        import tomllib
    except ImportError:
        import tomli as tomllib
    with open(os.path.join(ROOT, "pyproject.toml"), "rb") as f:
        data = tomllib.load(f)
    return data["project"]["version"]


def _cli_version() -> str:
    """Get the version from `vibe-thinker --version`
    (or python rfsn_cli.py --version).

    Note: the process may hang after printing the version due to
    background threads in the orchestrator import. We use a short
    timeout and check the output — the version is printed immediately
    by argparse before any threads start.
    """
    try:
        result = subprocess.run(
            [sys.executable, "rfsn_cli.py", "--version"],
            capture_output=True, text=True, cwd=ROOT, timeout=10,
        )
        return result.stdout.strip()
    except subprocess.TimeoutExpired as e:
        # The version is printed before the hang — extract it from output.
        # With the early --version handler, this should not happen, but
        # we keep the fallback for robustness.
        if e.output:
            return e.output.strip()
        if e.stdout:
            return e.stdout.strip()
        raise


def _summary_version() -> str | None:
    """Get the version from gate_results/summary.json, or None if missing."""
    path = os.path.join(ROOT, "gate_results", "summary.json")
    if not os.path.exists(path):
        return None
    with open(path) as f:
        data = json.load(f)
    return data.get("version")


def _zip_versions() -> list[str]:
    """Extract version strings from dist/vibe-thinker-v*.zip filenames."""
    dist_dir = os.path.join(ROOT, "dist")
    if not os.path.isdir(dist_dir):
        return []
    versions = []
    pattern = re.compile(r"vibe-thinker-v(.+?)\.zip$")
    for fname in os.listdir(dist_dir):
        m = pattern.match(fname)
        if m:
            versions.append(m.group(1))
    return versions


class TestVersionDrift:
    """Ensure all version sources agree. Fail hard on any mismatch."""

    def test_pyproject_matches_cli(self):
        """pyproject.toml version must match `vibe-thinker --version`."""
        pyv = _pyproject_version()
        cliv = _cli_version()
        assert cliv, "`vibe-thinker --version` returned empty output"
        assert pyv == cliv, (
            f"Version drift: pyproject.toml says {pyv!r} but "
            f"`vibe-thinker --version` says {cliv!r}. "
            f"The installed package metadata is stale — re-install with "
            f"`pip install -e .` or rebuild the wheel."
        )

    def test_pyproject_matches_summary_json(self):
        """pyproject.toml version must match gate_results/summary.json."""
        pyv = _pyproject_version()
        sv = _summary_version()
        if sv is None:
            pytest.skip("gate_results/summary.json does not exist")
        assert pyv == sv, (
            f"Version drift: pyproject.toml says {pyv!r} but "
            f"gate_results/summary.json says {sv!r}. "
            f"Regenerate the proof metadata (summary.json, environment.txt) "
            f"to match the current package version."
        )

    def test_pyproject_matches_zip_filenames(self):
        """If dist/vibe-thinker-v*.zip exists, the filename version must
        match pyproject.toml."""
        pyv = _pyproject_version()
        zvs = _zip_versions()
        if not zvs:
            pytest.skip("no dist/vibe-thinker-v*.zip artifacts found")
        for zv in zvs:
            # Proof bundles have -proof-bundle suffix; strip it.
            clean = zv.replace("-proof-bundle", "")
            assert pyv == clean, (
                f"Version drift: pyproject.toml says {pyv!r} but "
                f"dist/vibe-thinker-v{zv}.zip filename says {clean!r}. "
                f"Rebuild the ZIP: bash scripts/release_zip.sh"
            )

    def test_all_sources_agree(self):
        """Cross-check all four version sources. This is the belt-and-
        suspenders test that catches any pairwise mismatch the individual
        tests might miss."""
        pyv = _pyproject_version()
        cliv = _cli_version()
        sv = _summary_version()
        zvs = _zip_versions()

        sources = {"pyproject.toml": pyv, "vibe-thinker --version": cliv}
        if sv is not None:
            sources["gate_results/summary.json"] = sv
        for zv in zvs:
            clean = zv.replace("-proof-bundle", "")
            sources[f"dist/vibe-thinker-v{zv}.zip"] = clean

        unique = set(sources.values())
        assert len(unique) == 1, (
            "Version drift detected — sources disagree:\n"
            + "\n".join(f"  {k}: {v!r}" for k, v in sorted(sources.items()))
            + "\nAll sources must agree. Regenerate stale proof metadata "
            "and rebuild ZIPs."
        )

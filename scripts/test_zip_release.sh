#!/usr/bin/env bash
# ZIP release self-test — verifies a release ZIP is clean and shippable.
# Usage: ./scripts/test_zip_release.sh path/to/release.zip
#
# Pip and build output is quieted so failures are easy to isolate. Set
# ZIP_TEST_VERBOSE=1 for full pip/build logs.
set -euo pipefail

ZIP_PATH="${1:?usage: scripts/test_zip_release.sh path/to/release.zip}"
VERBOSE="${ZIP_TEST_VERBOSE:-0}"
PIP_FLAGS="--quiet"
BUILD_FLAGS=""
if [ "$VERBOSE" = "1" ]; then
    PIP_FLAGS=""
    BUILD_FLAGS=""
fi

WORKDIR="$(mktemp -d)"
VENV_DIR="${HOME}/.cache/vibe-thinker-zip-test"

echo "Testing ZIP in $WORKDIR"
unzip -q "$ZIP_PATH" -d "$WORKDIR"
REPO_DIR="$(find "$WORKDIR" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
cd "$REPO_DIR"

# --- Script permissions ---
echo "=== Checking script permissions ==="
test -x scripts/test_core.sh
test -x scripts/release_gate.sh
test -x scripts/mac_setup.sh
test -x scripts/mac_smoke.sh
echo "All scripts executable: OK"

# --- Hygiene: no generated junk ---
echo "=== Checking for generated junk ==="
if find . \( -name "__pycache__" -o -name ".pytest_cache" -o -name "*.pyc" \
    -o -name "*.egg-info" -o -name "build" \) | grep .; then
  echo "Release ZIP contains generated junk"
  exit 1
fi
echo "No generated junk: OK"

# --- Install + test ---
echo "=== Installing in persistent venv (quiet) ==="
mkdir -p "$VENV_DIR"
if [ ! -d "$VENV_DIR/bin" ]; then
    python3 -m venv "$VENV_DIR"
    source "$VENV_DIR/bin/activate"
    python -m pip install --upgrade pip setuptools wheel build $PIP_FLAGS
    python -m pip install -e ".[dev,test]" $PIP_FLAGS
else
    source "$VENV_DIR/bin/activate"
fi

echo "=== Compile check ==="
python -m compileall -q .

echo "=== Build wheel (quiet) ==="
python -m build $BUILD_FLAGS > /dev/null

echo "=== CLI help ==="
vibe-thinker --help > /dev/null && echo "  --help: OK"

echo "=== Version ==="
vibe-thinker --version

echo "=== Doctor ==="
vibe-thinker doctor > /dev/null && echo "  doctor: OK"

echo "=== Smoke ==="
vibe-thinker smoke

echo "=== Core tests (via scripts/test_core.sh) ==="
# Actually run the shipped test_core.sh script — not just an equivalent
# pytest invocation — so we verify the script itself is correct and
# executable in the extracted ZIP. Use 'bash' prefix as a defensive
# fallback in case the +x bit was stripped by the extraction tool.
bash scripts/test_core.sh

deactivate
rm -rf "$WORKDIR"
echo ""
echo "ZIP release test PASSED."

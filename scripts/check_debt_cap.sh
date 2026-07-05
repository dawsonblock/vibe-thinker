#!/usr/bin/env bash
# Debt-cap CI check — ensures the core LOC / test LOC ratio stays healthy.
#
# The roadmap specifies: "core LOC / test LOC > 2 → fail". This means
# the test suite should be at least half the size of the core codebase.
# A ratio above 2 means we're adding code faster than tests — a debt
# signal.
#
# Current baseline: ~1.4:1 (healthy).
#
# Usage: bash scripts/check_debt_cap.sh
# Exit: 0 = ratio is healthy, 1 = ratio exceeds threshold
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

THRESHOLD="${DEBT_CAP_THRESHOLD:-2.0}"

# Count core LOC (root .py files, excluding tests/, excluding __pycache__).
CORE_LOC=$(find . -maxdepth 1 -name "*.py" -not -name "test_*" | \
    xargs wc -l 2>/dev/null | tail -1 | awk '{print $1}')

# Count test LOC (tests/ directory).
TEST_LOC=$(find tests/ -name "*.py" -not -path "*__pycache__*" | \
    xargs wc -l 2>/dev/null | tail -1 | awk '{print $1}')

if [ -z "$CORE_LOC" ] || [ "$CORE_LOC" -eq 0 ]; then
    echo "[debt-cap] ERROR: no core .py files found"
    exit 1
fi

if [ -z "$TEST_LOC" ] || [ "$TEST_LOC" -eq 0 ]; then
    echo "[debt-cap] ERROR: no test .py files found"
    exit 1
fi

# Calculate ratio (using bc for floating point).
RATIO=$(echo "scale=2; $CORE_LOC / $TEST_LOC" | bc)

echo "[debt-cap] Core LOC:   $CORE_LOC"
echo "[debt-cap] Test LOC:   $TEST_LOC"
echo "[debt-cap] Ratio:      $RATIO (core/test)"
echo "[debt-cap] Threshold:  $THRESHOLD"

# Compare: if ratio > threshold, fail.
IS_OVER=$(echo "$RATIO > $THRESHOLD" | bc)
if [ "$IS_OVER" -eq 1 ]; then
    echo "[debt-cap] FAIL: ratio $RATIO exceeds threshold $THRESHOLD"
    echo "[debt-cap] Add more tests or remove dead code."
    exit 1
fi

echo "[debt-cap] PASS: ratio $RATIO is within threshold $THRESHOLD"

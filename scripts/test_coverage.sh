#!/usr/bin/env bash
# Coverage gate — enforces minimum coverage on the core spine modules.
#
# Phase 4 of the production-readiness roadmap: "pytest-cov minimum 85% on
# core; lines <85% block merge." The codebase is ~7000 statements and the
# fast core gate covers the spine well. This script scopes coverage to the
# CORE SPINE modules (deterministic verifiers + direct deps) and enforces
# a fail_under threshold (currently 80%, ratcheting toward 85%).
#
# This is a separate gate from test_core.sh (which stays fast at ~30s
# without coverage overhead). Run this when you want the coverage check:
#   bash scripts/test_coverage.sh
#
# Env-aware: reuses an active venv or creates .venv-core like test_core.sh.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [ -n "${VIRTUAL_ENV:-}" ]; then
  echo "[coverage] using active venv: $VIRTUAL_ENV"
else
  VENV="$ROOT/.venv-core"
  if [ ! -d "$VENV" ]; then
    echo "[coverage] creating controlled venv at $VENV"
    python3 -m venv "$VENV"
  fi
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
  python -m pip install -U pip >/dev/null
  python -m pip install -e "$ROOT[dev,test]" >/dev/null
fi

cd "$ROOT"

# Core spine modules — the deterministic verifiers and their direct
# dependencies. These are the modules the roadmap's 85% threshold targets.
# Adding more modules here is encouraged as coverage expands.
CORE_SPINE_TESTS="
tests/test_math_verifier.py
tests/test_format_enforcer.py
tests/test_signers.py
tests/test_scoring.py
tests/test_code_verifier.py
tests/test_schema_verifier.py
tests/test_factual_verifier.py
tests/test_sandbox_violation.py
tests/test_warm_pool.py
"

echo "[coverage] running core spine tests with coverage..."
python -m pytest $CORE_SPINE_TESTS \
  --cov=verifiers \
  --cov=sandbox.base \
  --cov=scoring \
  --cov=signers \
  --cov=format_enforcer \
  --cov-report=term-missing \
  --cov-fail-under=80 \
  --no-header -q

echo "[coverage] PASS — core spine coverage >= 80%"

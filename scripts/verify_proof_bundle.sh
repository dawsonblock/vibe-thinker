#!/usr/bin/env bash
# Proof bundle verification gate — runs the critical-path test suite that
# every proof bundle must pass before creation. No pass, no proof bundle.
#
# This is stricter than test_core.sh: it includes tests for subsystems that
# the proof bundle claims work (AgentDB, migration, web security, job queue,
# vector store, network allowlist, runtime metrics, factual verifier, code
# verifier). These are the tests that constitute "proof" of the claims in
# gate_results/summary.json.
#
# Usage: bash scripts/verify_proof_bundle.sh
# Exit: 0 = all tests passed, 1 = any test failed
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

if [ -n "${VIRTUAL_ENV:-}" ]; then
  echo "[proof] using active venv: $VIRTUAL_ENV"
else
  VENV="$ROOT/.venv-proof"
  if [ ! -d "$VENV" ]; then
    echo "[proof] creating controlled venv at $VENV"
    python3 -m venv "$VENV"
  fi
  # shellcheck disable=SC1091
  source "$VENV/bin/activate"
  python -m pip install -U pip >/dev/null
  python -m pip install -e "$ROOT[dev,test,web,federation,sandbox,logic,embeddings]" >/dev/null
fi

cd "$ROOT"

echo "[proof] === compileall ==="
python -m compileall -q .

echo "[proof] === ruff check ==="
ruff check .

echo "[proof] === doctor ==="
python rfsn_cli.py doctor

echo "[proof] === smoke ==="
python rfsn_cli.py smoke

echo "[proof] === version-drift check ==="
python -m pytest tests/test_version_drift.py -q --no-header

echo "[proof] === pyproject py-modules check ==="
python -m pytest tests/test_pyproject_pymodules.py -q --no-header

echo "[proof] === proof log scanner ==="
python -m pytest tests/test_proof_log_scanner.py -q --no-header

echo "[proof] === package shim ==="
python -m pytest tests/test_package_shim.py -q --no-header

echo "[proof] === prod surface (real /ask) ==="
python -m pytest tests/test_prod_surface.py -q --no-header

echo "[proof] === wheel install ==="
python -m pytest tests/test_wheel_install.py -q --no-header

echo "[proof] === timestamp authority ==="
python -m pytest tests/test_timestamp_authority.py -q --no-header

echo "[proof] === chain verifier ==="
python -m pytest tests/test_chain_verifier.py -q --no-header

echo "[proof] === feature flags ==="
python -m pytest tests/test_feature_flags.py -q --no-header

echo "[proof] === seccomp profiles ==="
python -m pytest tests/test_seccomp_profiles.py -q --no-header

echo "[proof] === critical-path tests ==="
python -m pytest \
  tests/test_orchestrator_runtime_spine.py \
  tests/test_static_missing_self_methods.py \
  tests/test_static_unreachable_code.py \
  tests/test_scoring.py \
  tests/test_cache.py \
  tests/test_runtime_metrics.py \
  tests/test_factual_verifier.py \
  tests/test_code_verifier.py \
  tests/test_network_allowlist.py \
  tests/test_web_security.py \
  tests/test_job_queue.py \
  tests/test_vector_store.py \
  tests/test_agentdb_only.py \
  tests/test_migration.py \
  tests/test_agentdb_async.py \
  tests/test_version_drift.py \
  tests/test_fuzz_verifiers.py \
  tests/test_sandbox_violation.py \
  -q --no-header

echo "[proof] === generate truthful summary ==="
python scripts/generate_gate_summary.py --skip-slow

echo "[proof] === ALL PROOF-BUNDLE GATES PASSED ==="

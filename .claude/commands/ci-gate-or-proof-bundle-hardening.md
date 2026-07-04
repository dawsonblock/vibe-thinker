---
name: ci-gate-or-proof-bundle-hardening
description: Workflow command scaffold for ci-gate-or-proof-bundle-hardening in vibe-thinker.
allowed_tools: ["Bash", "Read", "Write", "Grep", "Glob"]
---

# /ci-gate-or-proof-bundle-hardening

Use this workflow when working on **ci-gate-or-proof-bundle-hardening** in `vibe-thinker`.

## Goal

Adds or strengthens CI gates, proof bundle verification, or release hygiene checks to ensure code and artifact integrity.

## Common Files

- `scripts/*.sh`
- `.github/workflows/*.yml`
- `gate_results/*`
- `tests/test_*.py`
- `AGENTS.md`
- `CHANGELOG.md`

## Suggested Sequence

1. Understand the current state and failure mode before editing.
2. Make the smallest coherent change that satisfies the workflow goal.
3. Run the most relevant verification for touched files.
4. Summarize what changed and what still needs review.

## Typical Commit Signals

- Add or update scripts for verification (e.g., scripts/verify_proof_bundle.sh, scripts/check_debt_cap.sh).
- Modify or add GitHub Actions workflow files to invoke new scripts.
- Update or add test files to cover new verification logic.
- Update gate_results/* and related output files.
- Update documentation to reflect new gates or checks.

## Notes

- Treat this as a scaffold, not a hard-coded script.
- Update the command if the workflow evolves materially.
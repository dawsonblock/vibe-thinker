---
name: feature-development-with-test-and-doc-update
description: Workflow command scaffold for feature-development-with-test-and-doc-update in vibe-thinker.
allowed_tools: ["Bash", "Read", "Write", "Grep", "Glob"]
---

# /feature-development-with-test-and-doc-update

Use this workflow when working on **feature-development-with-test-and-doc-update** in `vibe-thinker`.

## Goal

Implements a new feature or significant capability, accompanied by new or updated tests and documentation.

## Common Files

- `*.py`
- `tests/test_*.py`
- `AGENTS.md`
- `CHANGELOG.md`
- `README.md`
- `.env.example`

## Suggested Sequence

1. Understand the current state and failure mode before editing.
2. Make the smallest coherent change that satisfies the workflow goal.
3. Run the most relevant verification for touched files.
4. Summarize what changed and what still needs review.

## Typical Commit Signals

- Implement new feature in one or more core modules.
- Add or update integration/unit tests covering the new feature.
- Update or add documentation files describing the feature.
- Update .env.example and/or configuration as needed.
- Update CHANGELOG.md and/or AGENTS.md to document the change.

## Notes

- Treat this as a scaffold, not a hard-coded script.
- Update the command if the workflow evolves materially.
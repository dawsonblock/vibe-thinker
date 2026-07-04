```markdown
# vibe-thinker Development Patterns

> Auto-generated skill from repository analysis

## Overview

This skill teaches you the core development patterns, coding conventions, and collaborative workflows used in the `vibe-thinker` repository. The project is a Python backend built with Flask, following modern, conventional commit styles and a strong emphasis on code quality, testing, and CI/CD hygiene. You'll learn how to contribute features, enforce code standards, expand test coverage, and maintain packaging integrity using clear, repeatable processes.

## Coding Conventions

- **File Naming:**  
  Use `snake_case` for all Python files and modules.
  ```
  # Good
  user_profile.py

  # Bad
  UserProfile.py
  userProfile.py
  ```

- **Import Style:**  
  Prefer *relative imports* within the package.
  ```python
  # Good
  from .models import User
  from .utils import calculate_score

  # Bad
  import vibe_thinker.models
  ```

- **Export Style:**  
  Use *named exports* (explicitly define what is exported).
  ```python
  # In __init__.py
  from .core import Engine, Agent

  __all__ = ["Engine", "Agent"]
  ```

- **Commit Messages:**  
  Follow [Conventional Commits](https://www.conventionalcommits.org/) with prefixes like `feat` and `fix`.
  ```
  feat: add user authentication to login endpoint
  fix: correct typo in agent response handler
  ```

## Workflows

### Feature Development with Test and Doc Update
**Trigger:** When adding a new major feature or capability  
**Command:** `/new-feature`

1. Implement the new feature in one or more core modules (`*.py`).
2. Add or update integration/unit tests (`tests/test_*.py`) to cover the new feature.
3. Update or add documentation files (`README.md`, `AGENTS.md`) describing the feature.
4. Update `.env.example` and/or configuration as needed.
5. Update `CHANGELOG.md` and/or `AGENTS.md` to document the change.

**Example:**
```python
# Implement feature in vibe_thinker/agent.py
class SmartAgent:
    def act(self, input):
        # new logic here
        pass

# Add test in tests/test_agent.py
def test_smart_agent_act():
    agent = SmartAgent()
    assert agent.act("hello") == "expected output"
```

---

### CI Gate or Proof Bundle Hardening
**Trigger:** When enforcing stricter CI/release hygiene or adding new verification steps  
**Command:** `/add-ci-gate`

1. Add or update verification scripts (`scripts/*.sh`).
2. Modify or add GitHub Actions workflow files (`.github/workflows/*.yml`) to invoke new scripts.
3. Update or add test files to cover new verification logic (`tests/test_*.py`).
4. Update `gate_results/*` and related output files.
5. Update documentation (`AGENTS.md`, `CHANGELOG.md`) to reflect new gates or checks.

**Example:**
```bash
# scripts/verify_proof_bundle.sh
#!/bin/bash
set -e
echo "Verifying proof bundle..."
# verification logic
```

---

### Lint Fix and Static Analysis Hardening
**Trigger:** When ensuring the codebase is clean for lint/static analysis  
**Command:** `/lint-fix`

1. Run linter(s) (e.g., `flake8`, `ruff`) and static analyzers.
2. Fix reported errors and warnings across all affected files.
3. Add static analysis hints (e.g., `__getattr__` for proxy modules).
4. Verify all files pass lint and static analysis checks.

**Example:**
```python
# Add type hints and fix lint issues
def calculate_score(user: User) -> int:
    return user.points * 2
```

---

### Test Infrastructure Expansion
**Trigger:** When improving test coverage or adding new test methodologies  
**Command:** `/add-test-suite`

1. Create new test files for the new test type (e.g., fuzz, e2e, property-based) in `tests/`.
2. Add supporting scripts or configuration (e.g., `scripts/test_coverage.sh`, `cypress.config.js`).
3. Update CI workflows to include or document the new tests.
4. Document test usage in `AGENTS.md` or `tests/e2e/README.md`.

**Example:**
```python
# tests/test_property_based.py
from hypothesis import given, strategies as st

@given(st.integers())
def test_double_is_even(n):
    assert (n * 2) % 2 == 0
```

---

### Packaging and Installation Hardening
**Trigger:** When adding new modules or fixing packaging/installation issues  
**Command:** `/fix-packaging`

1. Update `pyproject.toml` to include new or missing modules.
2. Add or update tests that verify wheel installation and importability (`tests/test_wheel_install.py`).
3. Regenerate or update related test files and documentation.

**Example:**
```toml
# pyproject.toml
[tool.poetry]
packages = [
    { include = "vibe_thinker" }
]
```

## Testing Patterns

- **Test File Naming:**  
  All test files use the pattern `tests/test_*.py`.
- **Framework:**  
  The specific test framework is not detected, but typical Python projects use `pytest` or `unittest`.
- **Test Example:**
  ```python
  # tests/test_utils.py
  def test_add():
      assert add(2, 3) == 5
  ```
- **Other Test Types:**  
  For advanced testing (e.g., property-based, e2e), see `tests/e2e/` and related scripts.

## Commands

| Command        | Purpose                                                    |
|----------------|------------------------------------------------------------|
| /new-feature   | Start a new feature with tests and documentation           |
| /add-ci-gate   | Add or strengthen CI/release verification gates            |
| /lint-fix      | Run and fix lint/static analysis issues                    |
| /add-test-suite| Expand test infrastructure (e.g., fuzz, e2e, regression)   |
| /fix-packaging | Update packaging and installation tests                    |
```
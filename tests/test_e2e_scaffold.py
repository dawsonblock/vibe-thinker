"""Tests for the Cypress e2e scaffold (D3).

Validates that the Cypress config and spec files exist and are
syntactically valid. Does NOT run Cypress itself (that requires npm).
"""

import json
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
E2E_DIR = os.path.join(ROOT, "tests", "e2e")


class TestE2eScaffold:
    """Cypress e2e scaffold files exist and are valid."""

    def test_cypress_config_exists(self):
        path = os.path.join(E2E_DIR, "cypress.config.js")
        assert os.path.isfile(path), "cypress.config.js not found"

    def test_package_json_exists_and_valid(self):
        path = os.path.join(E2E_DIR, "package.json")
        assert os.path.isfile(path)
        with open(path) as f:
            data = json.load(f)
        assert data["name"] == "vibe-thinker-e2e"
        assert "cypress" in data["devDependencies"]

    def test_support_file_exists(self):
        path = os.path.join(E2E_DIR, "cypress", "support", "e2e.js")
        assert os.path.isfile(path)

    def test_spec_files_exist(self):
        specs_dir = os.path.join(E2E_DIR, "cypress", "e2e")
        specs = [f for f in os.listdir(specs_dir) if f.endswith(".cy.js")]
        assert len(specs) >= 3, f"Expected >= 3 spec files, found {len(specs)}"

    def test_readme_exists(self):
        path = os.path.join(E2E_DIR, "README.md")
        assert os.path.isfile(path)

    def test_config_has_baseurl(self):
        path = os.path.join(E2E_DIR, "cypress.config.js")
        with open(path) as f:
            content = f.read()
        assert "baseUrl" in content
        assert "localhost:8000" in content

    def test_specs_reference_cypress(self):
        """Each spec file should use Cypress commands."""
        specs_dir = os.path.join(E2E_DIR, "cypress", "e2e")
        for fname in os.listdir(specs_dir):
            if not fname.endswith(".cy.js"):
                continue
            with open(os.path.join(specs_dir, fname)) as f:
                content = f.read()
            assert "cy." in content or "Cypress" in content, \
                f"{fname} doesn't use Cypress commands"

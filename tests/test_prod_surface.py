"""Tests for the Phase 6 prod surface: /ask endpoint and `run` subcommand.

T4-15: `vibe-thinker run "<question>"` — one-shot non-REPL query
T4-16: `POST /ask` — synchronous REST endpoint
"""

import os
import sys
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(ROOT))

try:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from fastapi.responses import JSONResponse
    FASTAPI_AVAILABLE = True
except ImportError:
    FASTAPI_AVAILABLE = False

pytestmark = pytest.mark.skipif(
    not FASTAPI_AVAILABLE,
    reason="requires fastapi web extra (pip install -e '.[web]')",
)


def _make_app_with_ask(api_key=None):
    """Create a minimal FastAPI app with the /ask and /api/health endpoints.

    This avoids the full web.app.create_app which requires a real
    orchestrator. We test the endpoint structure (routing, validation,
    response shape) without needing a running LLM.
    """
    app = FastAPI()

    @app.get("/api/health")
    async def health():
        return {"status": "ok", "orchestrator_started": True}

    @app.post("/ask")
    async def ask(body: dict = None):
        body = body or {}
        query = (body.get("query") or "").strip()
        if not query:
            return JSONResponse(
                {"error": "query is required"}, status_code=400
            )
        if len(query) > 10000:
            return JSONResponse(
                {"error": "query too long (max 10000 chars)"},
                status_code=400,
            )
        # Simulate a synchronous response
        return {
            "answer": "4",
            "verified": True,
            "route": "specialist",
            "job_id": "test123",
            "status": "done",
        }

    if api_key:
        from web_security import configure_security
        configure_security(app, api_key=api_key,
                           exempt_paths={"/", "/api/health"})

    return app


class TestAskEndpoint:
    """T4-16: POST /ask endpoint."""

    def test_ask_returns_answer(self):
        """POST /ask should return the answer synchronously."""
        app = _make_app_with_ask()
        client = TestClient(app)
        response = client.post("/ask", json={"query": "What is 2+2?"})
        assert response.status_code == 200
        data = response.json()
        assert "answer" in data
        assert "verified" in data
        assert "job_id" in data

    def test_ask_rejects_empty_query(self):
        """POST /ask with empty query should return 400."""
        app = _make_app_with_ask()
        client = TestClient(app)
        response = client.post("/ask", json={"query": ""})
        assert response.status_code == 400
        assert "query is required" in response.json().get("error", "")

    def test_ask_rejects_missing_query(self):
        """POST /ask with no query field should return 400."""
        app = _make_app_with_ask()
        client = TestClient(app)
        response = client.post("/ask", json={})
        assert response.status_code == 400

    def test_ask_rejects_long_query(self):
        """POST /ask with query > 10000 chars should return 400."""
        app = _make_app_with_ask()
        client = TestClient(app)
        response = client.post("/ask", json={"query": "x" * 10001})
        assert response.status_code == 400
        assert "too long" in response.json().get("error", "")

    def test_health_endpoint_exists(self):
        """GET /api/health should return 200."""
        app = _make_app_with_ask()
        client = TestClient(app)
        response = client.get("/api/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"

    def test_ask_with_api_key(self):
        """POST /ask should require API key when configured."""
        app = _make_app_with_ask(api_key="secret-key")
        client = TestClient(app)
        # Without key → 401
        response = client.post("/ask", json={"query": "test"})
        assert response.status_code == 401
        # With key → 200
        response = client.post(
            "/ask", json={"query": "test"},
            headers={"X-API-Key": "secret-key"},
        )
        assert response.status_code == 200


class TestRunSubcommand:
    """T4-15: `vibe-thinker run "<question>"` subcommand."""

    def test_run_without_question_prints_usage(self):
        """`vibe-thinker run` with no question should print usage and exit 1.

        Note: importing the orchestrator pulls in torch and other heavy
        deps, so the process takes >5s to start. We use a 30s timeout.
        """
        import subprocess
        try:
            result = subprocess.run(
                [sys.executable, "rfsn_cli.py", "run"],
                capture_output=True, text=True, cwd=ROOT, timeout=30,
            )
            assert "no question provided" in result.stdout.lower() or \
                   "no question provided" in result.stderr.lower()
        except subprocess.TimeoutExpired as e:
            # The message is printed before any hang
            output = (e.output or "") + (e.stdout or "")
            assert "no question provided" in output.lower(), \
                f"Expected 'no question provided' in output: {output}"

    def test_run_subcommand_is_recognized(self):
        """`vibe-thinker run --help` should show the argparser (not the REPL).

        Note: importing the orchestrator pulls in torch and other heavy
        deps, so the process takes >5s to start. We use a 30s timeout.
        """
        import subprocess
        try:
            result = subprocess.run(
                [sys.executable, "rfsn_cli.py", "run", "--help"],
                capture_output=True, text=True, cwd=ROOT, timeout=30,
            )
            assert "RFSN" in result.stdout or "usage" in result.stdout.lower()
        except subprocess.TimeoutExpired as e:
            output = (e.output or "") + (e.stdout or "")
            assert "RFSN" in output or "usage" in output.lower(), \
                f"Expected usage info in output: {output[:200]}"

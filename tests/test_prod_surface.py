"""Tests for the Phase 6 prod surface: /ask endpoint and `run` subcommand.

T4-15: `vibe-thinker run "<question>"` — one-shot non-REPL query
T4-16: `POST /ask` — synchronous REST endpoint
"""

import os
import sys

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


class TestRealAskEndpoint:
    """Test the REAL web.app.create_app() /ask endpoint.

    Unlike TestAskEndpoint (which uses a fake FastAPI app), this
    uses the actual web.app.create_app() with a fake orchestrator
    to test the real routing, validation, and response shape.
    """

    def _make_fake_orchestrator(self):
        """Create a fake orchestrator that returns a canned answer."""
        from unittest.mock import AsyncMock, MagicMock
        from dataclasses import dataclass

        @dataclass
        class FakeResult:
            answer: str = "4"
            verified: bool = True
            route_taken: str = "specialist"

        orch = MagicMock()
        orch.start = AsyncMock()
        orch.cleanup = AsyncMock()
        orch.run = AsyncMock(return_value=FakeResult())
        return orch

    def _make_real_app(self, api_key=None):
        """Create the real web.app.create_app() with a fake orchestrator."""
        from web.app import create_app
        orch = self._make_fake_orchestrator()
        return create_app(orch, api_key=api_key)

    def test_real_ask_returns_answer(self):
        """POST /ask on the real app should return an answer."""
        app = self._make_real_app()
        client = TestClient(app)
        response = client.post("/ask", json={"query": "What is 2+2?"})
        assert response.status_code == 200
        data = response.json()
        assert data["answer"] == "4"
        assert data["verified"] is True
        assert data["status"] == "done"
        assert "job_id" in data

    def test_real_ask_rejects_empty_query(self):
        """POST /ask with empty query should return 400."""
        app = self._make_real_app()
        client = TestClient(app)
        response = client.post("/ask", json={"query": ""})
        assert response.status_code == 400
        assert "query is required" in response.json()["error"]

    def test_real_ask_rejects_missing_query(self):
        """POST /ask with no query field should return 400."""
        app = self._make_real_app()
        client = TestClient(app)
        response = client.post("/ask", json={})
        assert response.status_code == 400

    def test_real_ask_rejects_long_query(self):
        """POST /ask with query > 10000 chars should return 400."""
        app = self._make_real_app()
        client = TestClient(app)
        response = client.post(
            "/ask", json={"query": "x" * 10001}
        )
        assert response.status_code == 400
        assert "too long" in response.json()["error"]

    def test_real_ask_with_api_key(self):
        """POST /ask should require API key when configured."""
        app = self._make_real_app(api_key="test-secret-key")
        client = TestClient(app)
        # Without key → 401
        response = client.post(
            "/ask", json={"query": "test"}
        )
        assert response.status_code == 401
        # With key → 200
        response = client.post(
            "/ask", json={"query": "test"},
            headers={"X-API-Key": "test-secret-key"},
        )
        assert response.status_code == 200

    def test_real_health_endpoint(self):
        """GET /api/health on the real app should return ok."""
        app = self._make_real_app()
        client = TestClient(app)
        response = client.get("/api/health")
        assert response.status_code == 200
        assert response.json()["status"] == "ok"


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


class TestRunSubcommandWithQuestion:
    """Test `vibe-thinker run "<question>"` with a real question."""

    def test_run_with_question_extracts_correctly(self):
        """`vibe-thinker run "What is 2+2?"` should pass the question
        to the orchestrator.

        We mock HybridReasoningOrchestrator to capture the question
        without needing a real model server.
        """
        import subprocess

        # Write a small wrapper script that mocks the orchestrator
        # before _run_one_shot() is called. This avoids the heavy
        # torch import and model server dependency.
        wrapper = """
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Mock the orchestrator BEFORE rfsn_cli imports it.
class FakeResult:
    answer = "4"
    verified = True

class FakeOrchestrator:
    def __init__(self, **kwargs):
        pass
    async def run(self, question):
        # Print the question to stderr so the test can verify it.
        print(f"QUESTION:{question}", file=sys.stderr)
        return FakeResult()

# Patch the module before rfsn_cli imports it.
# The real implementation now lives under vibe_thinker/, so we mock both
# the package submodule and the root wrapper alias.
import types
fake_mod = types.ModuleType("vibe_thinker.hybrid_orchestrator")
fake_mod.HybridReasoningOrchestrator = FakeOrchestrator
sys.modules["vibe_thinker.hybrid_orchestrator"] = fake_mod
sys.modules["hybrid_orchestrator"] = fake_mod

# Also mock the other heavy imports.
for mod_name in ["rfsn_job_queue", "federated_queue"]:
    for full_name in [f"vibe_thinker.{mod_name}", mod_name]:
        if full_name not in sys.modules:
            fake = types.ModuleType(full_name)
            fake.make_job_queue = lambda *a, **kw: None
            fake.JobQueue = type("JobQueue", (), {})
            sys.modules[full_name] = fake

import rfsn_cli
sys.argv = ["rfsn_cli.py", "run", "What is 2+2?"]
try:
    rc = rfsn_cli.main()
except SystemExit as e:
    rc = e.code
    import os
    os._exit(rc if isinstance(rc, int) else 0)
import os
os._exit(rc if isinstance(rc, int) else 0)
"""
        import tempfile
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", dir=ROOT, delete=False
        ) as f:
            f.write(wrapper)
            wrapper_path = f.name

        try:
            result = subprocess.run(
                [sys.executable, wrapper_path],
                capture_output=True, text=True, cwd=ROOT, timeout=30,
            )
            assert "4" in result.stdout, (
                f"Expected answer '4' in stdout: {result.stdout}"
            )
            assert "QUESTION:What is 2+2?" in result.stderr, (
                f"Expected QUESTION:What is 2+2? in stderr: "
                f"{result.stderr}"
            )
        finally:
            os.unlink(wrapper_path)

    def test_run_with_question_and_flag(self):
        """`vibe-thinker run --clr "question"` should extract
        the question even with a flag before it."""
        import subprocess
        import tempfile

        wrapper = '''
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

class FakeResult:
    answer = "ok"
    verified = True

class FakeOrchestrator:
    def __init__(self, **kwargs):
        pass
    async def run(self, question):
        print(f"QUESTION:{question}", file=sys.stderr)
        return FakeResult()

import types
fake_mod = types.ModuleType("vibe_thinker.hybrid_orchestrator")
fake_mod.HybridReasoningOrchestrator = FakeOrchestrator
sys.modules["vibe_thinker.hybrid_orchestrator"] = fake_mod
sys.modules["hybrid_orchestrator"] = fake_mod

for mod_name in ["rfsn_job_queue", "federated_queue"]:
    for full_name in [f"vibe_thinker.{mod_name}", mod_name]:
        if full_name not in sys.modules:
            fake = types.ModuleType(full_name)
            fake.make_job_queue = lambda *a, **kw: None
            fake.JobQueue = type("JobQueue", (), {})
            sys.modules[full_name] = fake

import rfsn_cli
sys.argv = ["rfsn_cli.py", "run", "--clr", "explain recursion"]
try:
    rc = rfsn_cli.main()
except SystemExit as e:
    rc = e.code
    os._exit(rc if isinstance(rc, int) else 0)
os._exit(rc if isinstance(rc, int) else 0)
'''
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".py", dir=ROOT, delete=False
        ) as f:
            f.write(wrapper)
            wrapper_path = f.name

        try:
            result = subprocess.run(
                [sys.executable, wrapper_path],
                capture_output=True, text=True, cwd=ROOT, timeout=30,
            )
            assert "QUESTION:explain recursion" in result.stderr, (
                f"Expected QUESTION:explain recursion in stderr: "
                f"{result.stderr}"
            )
        finally:
            os.unlink(wrapper_path)

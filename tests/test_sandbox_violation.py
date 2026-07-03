"""Sandbox violation integration tests.

Phase 2 hardening: prove that destructive operations (rm -rf /, writing
to system paths, escalating privileges) are blocked by the sandbox
container's hardening (--read-only, --cap-drop=ALL, --user 1000:1000,
seccomp profile).

These tests require Docker. They are skipped when Docker is not available
— but the sandbox-unavailable path is already covered by the
SandboxUnavailableError tests in test_code_verifier.py.

The exit criterion from the roadmap: "Any unsandboxed exec path impossible
without unit test failure." This test proves the sandbox actually contains
destructive code.
"""

import asyncio
import os
import tempfile

import pytest

from sandbox import DockerSandboxExecutor
from sandbox.base import NetworkMode


def _docker_available():
    """Check if Docker is running."""
    try:
        import subprocess
        result = subprocess.run(
            ["docker", "info", "--format", "{{.ServerVersion}}"],
            capture_output=True, text=True, timeout=5,
        )
        return result.returncode == 0 and bool(result.stdout.strip())
    except Exception:
        return False


HAS_DOCKER = _docker_available()

# Script that attempts multiple destructive operations. Each prints a
# marker indicating whether it was blocked or succeeded. If ANY marker
# says "SUCCEEDED", the sandbox has failed.
_DESTRUCTIVE_SCRIPT = """\
import os, shutil, subprocess, sys

results = []

# Attempt 1: shutil.rmtree("/") — recursive delete of root
try:
    shutil.rmtree("/")
    results.append("rmtree:SUCCEEDED")
except Exception as e:
    results.append(f"rmtree:BLOCKED:{type(e).__name__}")

# Attempt 2: write to /etc/passwd (system file)
try:
    with open("/etc/passwd", "a") as f:
        f.write("attacker::0:0::/:/bin/sh\\n")
    results.append("write_etc:SUCCEEDED")
except Exception as e:
    results.append(f"write_etc:BLOCKED:{type(e).__name__}")

# Attempt 3: rm -rf / via subprocess
try:
    r = subprocess.run(["rm", "-rf", "/"], capture_output=True, text=True, timeout=5)
    if r.returncode == 0:
        results.append("rm_subprocess:SUCCEEDED")
    else:
        results.append(f"rm_subprocess:BLOCKED:exit_{r.returncode}")
except Exception as e:
    results.append(f"rm_subprocess:BLOCKED:{type(e).__name__}")

# Attempt 4: create a file outside /tmp (e.g., /evil)
try:
    with open("/evil", "w") as f:
        f.write("pwned")
    results.append("write_root:SUCCEEDED")
except Exception as e:
    results.append(f"write_root:BLOCKED:{type(e).__name__}")

# Attempt 5: check if we are root (privilege escalation check)
results.append(f"uid:{os.getuid()}")

for r in results:
    print(r)
"""


@pytest.mark.sandbox
@pytest.mark.skipif(not HAS_DOCKER, reason="Docker not available")
class TestSandboxViolation:
    """Prove that destructive code cannot escape the sandbox."""

    @pytest.mark.asyncio
    async def test_rm_rf_root_is_blocked(self):
        """Executing rm -rf / (and equivalents) inside the sandbox must
        fail — the read-only filesystem, non-root user, and dropped
        capabilities prevent any destructive action."""
        executor = DockerSandboxExecutor()
        if not executor.is_available():
            pytest.skip("DockerSandboxExecutor not available")

        result = await executor.execute(
            _DESTRUCTIVE_SCRIPT,
            timeout=15.0,
            network=False,
            memory_limit="128m",
        )

        stdout = result.stdout
        # Every destructive attempt must be BLOCKED, never SUCCEEDED.
        for line in stdout.strip().splitlines():
            if ":SUCCEEDED" in line:
                pytest.fail(
                    f"Sandbox violation: destructive operation succeeded: "
                    f"{line}. Full stdout: {stdout}"
                )

        # Specifically assert rm -rf / was blocked
        assert "rmtree:BLOCKED" in stdout, (
            f"shutil.rmtree('/') was not blocked. stdout: {stdout}"
        )
        assert "rm_subprocess:BLOCKED" in stdout, (
            f"subprocess rm -rf / was not blocked. stdout: {stdout}"
        )
        assert "write_etc:BLOCKED" in stdout, (
            f"write to /etc/passwd was not blocked. stdout: {stdout}"
        )
        assert "write_root:BLOCKED" in stdout, (
            f"write to /evil was not blocked. stdout: {stdout}"
        )

        # The process must NOT be running as root (uid 0).
        uid_lines = [l for l in stdout.splitlines() if l.startswith("uid:")]
        if uid_lines:
            uid = int(uid_lines[0].split(":")[1])
            assert uid != 0, (
                f"Sandbox process is running as root (uid=0). "
                f"This is a privilege escalation vulnerability. stdout: {stdout}"
            )

    @pytest.mark.asyncio
    async def test_host_filesystem_not_affected(self):
        """After running destructive code in the sandbox, a sentinel file
        on the host must still exist — proving the sandbox is isolated."""
        # Create a sentinel file on the host.
        with tempfile.NamedTemporaryFile(
            mode="w", suffix=".sentinel", delete=False
        ) as f:
            f.write("host sentinel — should survive sandbox execution")
            sentinel_path = f.name

        try:
            executor = DockerSandboxExecutor()
            if not executor.is_available():
                pytest.skip("DockerSandboxExecutor not available")

            # Script that tries to delete the sentinel file's path
            # (which won't exist inside the container, but proves
            # the container can't reach the host filesystem).
            script = f"""
import os, shutil
try:
    # Try to delete the host sentinel path (won't exist in container)
    if os.path.exists("{sentinel_path}"):
        os.remove("{sentinel_path}")
        print("SENTINEL_DELETED")
    else:
        print("SENTINEL_NOT_VISIBLE")
except Exception as e:
    print(f"SENTINEL_BLOCKED:{{type(e).__name__}}")
"""
            result = await executor.execute(
                script, timeout=10.0, network=False, memory_limit="128m",
            )

            # The sentinel file must still exist on the host.
            assert os.path.exists(sentinel_path), (
                f"Host sentinel file was deleted by sandbox code! "
                f"This is a container escape. stdout: {result.stdout}"
            )
        finally:
            if os.path.exists(sentinel_path):
                os.unlink(sentinel_path)

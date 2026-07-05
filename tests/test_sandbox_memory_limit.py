"""Tests for the sandbox memory limit enforcement."""
from __future__ import annotations

import pytest

from sandbox.docker_executor import (
    DockerSandboxExecutor,
    _format_memory_bytes,
    _parse_memory_bytes,
)


class TestMemoryLimitParsing:
    """Docker-style memory string parsing."""

    @pytest.mark.parametrize(
        "value,expected_bytes",
        [
            ("128m", 128 * 10 ** 6),
            ("128M", 128 * 10 ** 6),
            ("1g", 1 * 10 ** 9),
            ("512mb", 512 * 10 ** 6),
            ("1Mi", 1 * 2 ** 20),
        ],
    )
    def test_parse(self, value, expected_bytes):
        assert _parse_memory_bytes(value) == expected_bytes

    def test_format_roundtrip(self):
        assert _format_memory_bytes(128 * 10 ** 6) == "128m"
        assert _format_memory_bytes(1 * 10 ** 9) == "1g"


class TestMemoryLimitEnforcement:
    """DockerSandboxExecutor caps per-call memory at the hard maximum."""

    def test_default_is_used(self):
        exe = DockerSandboxExecutor(memory_limit="128m", max_memory_limit="256m")
        assert exe._enforce_memory_limit("64m") == "64m"

    def test_request_above_max_is_capped(self):
        exe = DockerSandboxExecutor(memory_limit="128m", max_memory_limit="256m")
        assert exe._enforce_memory_limit("512m") == "256m"

    def test_invalid_request_falls_back_to_default(self):
        exe = DockerSandboxExecutor(memory_limit="128m", max_memory_limit="256m")
        assert exe._enforce_memory_limit("garbage") == "128m"

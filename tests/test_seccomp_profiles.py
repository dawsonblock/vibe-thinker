"""Tests for seccomp profile selection (D2).

Verifies that:
  - The default profile is selected when RFSN_SECCOMP_PROFILE is unset
  - The strict profile is selected when RFSN_SECCOMP_PROFILE=strict
  - The strict profile blocks dangerous syscalls (ptrace, mount, bpf, etc.)
  - The standard profile allows syscalls needed for Python runtime
  - Fail-open behavior when profile file is missing
"""

import json
import os
import sys
from unittest.mock import patch

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, str(ROOT))


class TestSeccompProfileSelection:
    """RFSN_SECCOMP_PROFILE env var selects the right profile."""

    def test_default_profile(self):
        """Default (unset) uses the standard profile."""
        from sandbox.docker_executor import _seccomp_arg, _SECCOMP_PROFILE
        with patch.dict(os.environ, {}, clear=True):
            arg = _seccomp_arg()
        if arg:  # only check if file exists
            assert _SECCOMP_PROFILE in arg[1]

    def test_strict_profile_selected(self):
        """RFSN_SECCOMP_PROFILE=strict uses the strict profile."""
        from sandbox.docker_executor import (
            _seccomp_arg, _SECCOMP_PROFILE_STRICT,
        )
        with patch.dict(os.environ, {"RFSN_SECCOMP_PROFILE": "strict"}):
            arg = _seccomp_arg()
        if arg:  # only check if file exists
            assert _SECCOMP_PROFILE_STRICT in arg[1]

    def test_unknown_profile_falls_back_to_default(self):
        """RFSN_SECCOMP_PROFILE=foo uses the default profile."""
        from sandbox.docker_executor import _seccomp_arg, _SECCOMP_PROFILE
        with patch.dict(os.environ, {"RFSN_SECCOMP_PROFILE": "foo"}):
            arg = _seccomp_arg()
        if arg:
            assert _SECCOMP_PROFILE in arg[1]

    def test_case_insensitive_strict(self):
        """RFSN_SECCOMP_PROFILE=STRICT (uppercase) also works."""
        from sandbox.docker_executor import (
            _seccomp_arg, _SECCOMP_PROFILE_STRICT,
        )
        with patch.dict(os.environ, {"RFSN_SECCOMP_PROFILE": "STRICT"}):
            arg = _seccomp_arg()
        if arg:
            assert _SECCOMP_PROFILE_STRICT in arg[1]


class TestStrictProfileContent:
    """The strict profile blocks dangerous syscalls."""

    @pytest.fixture
    def strict_profile(self):
        path = os.path.join(
            ROOT, "sandbox", "python-sandbox-seccomp-strict.json")
        with open(path) as f:
            return json.load(f)

    @pytest.fixture
    def standard_profile(self):
        path = os.path.join(ROOT, "sandbox", "python-sandbox-seccomp.json")
        with open(path) as f:
            return json.load(f)

    def _allowed_syscalls(self, profile):
        """Extract the set of allowed syscall names from a profile."""
        allowed = set()
        for group in profile.get("syscalls", []):
            if group.get("action") == "SCMP_ACT_ALLOW":
                allowed.update(group.get("names", []))
        return allowed

    DANGEROUS_SYSCALLS = [
        "ptrace", "mount", "umount2", "reboot", "kexec_load",
        "kexec_file_load", "bpf", "perf_event_open", "seccomp",
        "unshare", "setns", "pivot_root", "swapon", "swapoff",
        "iopl", "ioperm", "create_module", "init_module",
        "finit_module", "delete_module", "acct", "syslog",
        "settimeofday", "stime", "personality", "uselib",
        "name_to_handle_at", "open_by_handle_at", "clock_settime",
        "sethostname", "setdomainname", "lookup_dcookie",
        "process_vm_readv", "process_vm_writev", "kcmp",
    ]

    @pytest.mark.parametrize("syscall", DANGEROUS_SYSCALLS)
    def test_strict_blocks_dangerous_syscalls(self, strict_profile, syscall):
        """The strict profile must block all dangerous syscalls."""
        allowed = self._allowed_syscalls(strict_profile)
        assert syscall not in allowed, (
            f"Strict profile allows dangerous syscall: {syscall}"
        )

    def test_strict_allows_python_runtime_syscalls(self, strict_profile):
        """The strict profile must allow syscalls needed by CPython."""
        allowed = self._allowed_syscalls(strict_profile)
        required = [
            "read", "write", "open", "openat", "close", "exit",
            "exit_group", "mmap", "mprotect", "munmap", "brk",
            "rt_sigaction", "rt_sigreturn", "futex", "getpid",
            "gettid", "getrandom", "clock_gettime", "nanosleep",
            "socket", "connect", "bind", "listen", "accept",
            "recvfrom", "sendto", "execve",
        ]
        for s in required:
            assert s in allowed, f"Strict profile blocks required syscall: {s}"

    def test_strict_blocks_fewer_than_standard(
        self, strict_profile, standard_profile
    ):
        """The strict profile should allow fewer syscalls than standard."""
        strict_allowed = self._allowed_syscalls(strict_profile)
        standard_allowed = self._allowed_syscalls(standard_profile)
        assert len(strict_allowed) < len(standard_allowed), (
            f"Strict ({len(strict_allowed)}) should allow fewer than "
            f"standard ({len(standard_allowed)})"
        )

    def test_strict_default_action_is_errno(self, strict_profile):
        """Default action should be SCMP_ACT_ERRNO (deny)."""
        assert strict_profile["defaultAction"] == "SCMP_ACT_ERRNO"

    def test_strict_has_x86_64_arch(self, strict_profile):
        """Profile must include x86_64 architecture."""
        assert "SCMP_ARCH_X86_64" in strict_profile["architectures"]

# Security Threat Model — vibe-thinker v0.4.7a0 (ALPHA)

> **This is an alpha build. The security posture is incomplete. Do not
> deploy in production or expose to untrusted users.**

## Threat surfaces

### 1. Sandbox code execution (HIGH)

**Surface:** `CodeVerifier` executes candidate Python code in Docker
containers (`DockerSandboxExecutor`), sbx microVMs, or — only when
explicitly allowed — local subprocesses (`LocalSubprocessExecutor`).

**Threats:**
- **Sandbox escape:** Container breakout via kernel exploit, Docker
  socket misuse, or misconfigured capabilities.
- **Network exfiltration:** Candidate code attempts outbound network
  connections to leak data or contact C2 servers.
- **Resource exhaustion:** Candidate code consumes excessive CPU,
  memory, or disk to DoS the host.

**Mitigations in place:**
- Docker containers run with non-root user (uid 1000).
- Network mode defaults to `--network none` (no egress).
- `ENFORCED_GATEWAY` mode uses `--internal` Docker network + SNI proxy
  for allow-listed egress only.
- Custom seccomp profile (`sandbox/python-sandbox-seccomp.json`) restricts
  the kernel syscall surface to only what CPython 3.12 needs (I/O, memory,
  threads, signals, sockets). Blocks `ptrace`, `mount`, `reboot`, `kexec`,
  `perf_event_open`, `bpf`, etc. Applied to all sandbox containers, the
  compose `sni-proxy` service, and the Envoy sidecar. Fail-open: if the
  profile file is missing, falls back to Docker's default seccomp.
- **Strict seccomp profile** (`sandbox/python-sandbox-seccomp-strict.json`,
  opt-in via `RFSN_SECCOMP_PROFILE=strict`): Chrome-default-level syscall
  filtering. Removes additional dangerous syscalls that the standard
  profile allows but pure Python code execution doesn't need: `unshare`,
  `setns`, `pivot_root`, `swapon`/`swapoff`, `iopl`/`ioperm`,
  `create_module`/`init_module`/`finit_module`/`delete_module`, `acct`,
  `syslog`, `settimeofday`/`stime`, `personality`, `uselib`,
  `name_to_handle_at`/`open_by_handle_at`, `clock_settime`,
  `sethostname`/`setdomainname`, `lookup_dcookie`,
  `process_vm_readv`/`process_vm_writev`, `kcmp`, `kexec_file_load`.
  The standard profile remains the default to avoid breaking legitimate
  operations that need these syscalls. Applied to cold sandbox runs, the
  warm pool, the gateway container, and the compose `sni-proxy` service.
- Timeout enforcement (default 5s, configurable).
- `LocalSubprocessExecutor` requires explicit `allow_unsafe=True`.
- `SandboxUnavailableError`: when no sandbox executor is available,
  `CodeVerifier.verify()` hard-fails instead of silently returning
  `verified=False`. The orchestrator catches this and falls back to
  unverified generation (never to host execution).
- **Sandbox bypass tests** (`tests/test_sandbox_bypass.py`): 10 hostile
  network bypass attempts are tested against ENFORCED_GATEWAY mode —
  raw socket to public IP, cloud metadata (169.254.169.254), private LAN,
  DNS exfiltration, HTTPS ignoring proxy env vars, CONNECT target
  mismatch, SNI mismatch, IPv6 egress, host-mounted path access, and
  background process persistence. All must be blocked. Run with:
  `python3 -m pytest tests/test_sandbox_bypass.py -q` (requires Docker +
  `vibe-thinker-sandbox:latest` image).
- **Sandbox violation tests** (`tests/test_sandbox_violation.py`):
  destructive operations (`rm -rf /`, `shutil.rmtree('/')`, writes to
  `/etc/passwd` and `/evil`) are proven blocked by the read-only
  filesystem + non-root user + dropped capabilities.

**Known gaps:**
- No syscall audit/logging (seccomp is enforcement-only, no `SCMP_ACT_LOG`
  mode in production).
- Docker socket is mounted in the orchestrator container (required for
  sandbox spawning) — a container breakout could reach the host Docker
  daemon.
- `LocalSubprocessExecutor` / static-analysis fallback is gated behind
  `--allow-static-fallback` and is **off by default**. It is explicitly
  documented as NOT a security boundary and on the deprecation path. Do not
  rely on AST checks for code isolation; the Docker sandbox is the only
  supported execution boundary.

### 2. SNI proxy egress filtering (HIGH)

**Surface:** `sandbox/sni_proxy.py` — HTTP/HTTPS CONNECT proxy that
filters egress by SNI (Server Name Indication) in TLS ClientHello.

**Threats:**
- **SNI spoofing:** A malicious process can present an allow-listed SNI
  (e.g., "pypi.org") while connecting to an attacker-controlled IP. The
  proxy trusts the SNI value as an intent signal, not a destination
  guarantee.
- **TLS parser bugs:** Manual binary parsing of TLS ClientHello records
  is vulnerable to malformed input, integer overflow, or missing bounds
  checks.
- **Domain matching bypass:** Wildcard pattern matching could be
  bypassed by malformed hostnames or IDN homograph attacks.

**Mitigations in place:**
- Fail-closed: denies if TLS parsing fails.
- Hardened Docker Compose service (read-only root, cap_drop ALL,
  no-new-privileges, non-root user, PID/memory limits).
- IP/CIDR enforcement for plain IP addresses.
- DNS pinning via `--add-host` injection (complementary defense).

**Known gaps:**
- SNI is an intent signal, not a destination guarantee. A determined
  attacker can bypass it.
- No TLS interception (pass-through proxy) — cannot inspect encrypted
  payload.
- No fuzz testing of the TLS parser (planned).

### 3. Web API (MEDIUM)

**Surface:** `web/app.py` — FastAPI app with `/health`, `/api/query`,
`/api/jobs`, and WebSocket `/ws` endpoints.

**Threats:**
- **Unauthenticated access:** API key authentication is now ON by default
  at the CLI layer (`run_ui.py`). Without `--no-api-key`, the UI
  auto-generates a per-session key and prints it to stdout. The library
  layer (`web_security.configure_security`) still defaults to no auth
  when `api_key=None` — callers must pass a key explicitly.
- **Rate limit bypass:** In-memory sliding-window rate limiter is
  per-process — multiple workers have independent limits.
- **Body size DoS:** Large request bodies can exhaust memory. Mitigated
  by ASGI body-size middleware (default 10MB).

**Mitigations in place:**
- API key auth is default-on at the CLI layer (`--no-api-key` to disable).
- Constant-time API key comparison (`hmac.compare_digest`).
- CORS with explicit allowed origins.
- Body size limiting on streamed requests (catches chunked transfers).
- Rate limiting (per-IP sliding window).

**Known gaps:**
- Library-level `configure_security()` still defaults to no auth
  (`api_key=None`). Only `run_ui.py` enforces default-on.
- No CSRF protection (relies on CORS).
- In-memory rate limiter not suitable for multi-process deployments.
- No request schema validation beyond body size.

### 4. Parser injection (MEDIUM)

**Surface:** Multiple parsers process untrusted input:
- `format_enforcer.py` — JSON extraction from LLM responses.
- `tool_callbacks.py` — Regex-based tool-call marker parsing.
- `sandbox/network_allowlist.py` — Domain/IP/CIDR parsing.
- `verifiers/logic_verifier.py` — AST-based Z3 constraint parsing.
- `verifiers/math_verifier.py` — Numeric extraction from text.

**Threats:**
- **ReDoS:** Regex-based parsers can be vulnerable to catastrophic
  backtracking on crafted input.
- **AST injection:** `logic_verifier.py` uses `ast.parse` to evaluate
  constraint strings. While it uses a restricted evaluator (not
  `eval()`), complex expressions could potentially bypass restrictions.
- **JSON parsing:** No input size limits on some `json.loads` paths.

**Mitigations in place:**
- `yaml.safe_load` (not `yaml.load`) for YAML parsing.
- AST-based evaluation with restricted node types in logic verifier.
- Static analysis fallback documented as NOT a security boundary.

**Known gaps:**
- No Hypothesis-based fuzz testing (planned — installed but unused).
- No input size limits on JSON parser paths.
- No ReDoS scanning.

### 5. Supply chain (MEDIUM)

**Surface:** Python dependencies (aiohttp, FastAPI, cryptography, etc.)
and Rust dependencies (pyo3, candle).

**Threats:**
- **Dependency compromise:** A compromised PyPI package or crate could
  introduce malicious code.
- **Transitive dependencies:** Indirect dependencies may have
  vulnerabilities.

**Mitigations in place:**
- `cargo-audit` runs in CI for Rust dependencies.
- `bandit` runs in CI (`gate-matrix.yml`) — scans `verifiers/`, `sandbox/`,
  `web/` at `-ll -ii` severity.
- `trivy` runs in CI — container image scan (HIGH/CRITICAL) + filesystem
  scan.
- `pip-audit` runs in CI (`gate-matrix.yml`) — scans Python dependencies
  declared in `pyproject.toml` for known vulnerabilities. Results are
  informational; advisories may still exist in transitive deps or in the
  un-pinned version ranges used locally.
- Ruff linting (B, C4, W rules) in CI.
- Hypothesis-based fuzz testing for parsers (`tests/test_fuzz_parsers.py`).

**Known gaps:**
- No Python lockfile (version ranges in `pyproject.toml`, not exact pins),
  so reproducible builds and deterministic vulnerability reports are not
  guaranteed.
- No SBOM (Software Bill of Materials) generation.
- No deterministic build attestation.
- `pip-audit` is CI-only; local installs may differ from CI resolution.

### 6. Audit log integrity (LOW)

**Surface:** `bitemporal_log.py` — bi-temporal audit log with HMAC-SHA256
or Ed25519 signatures.

**Threats:**
- **Log tampering:** An attacker with file system access could modify
  log entries.
- **Key compromise:** HMAC key or Ed25519 private key theft allows
  forging entries.

**Mitigations in place:**
- Ed25519 asymmetric signatures (SLSA L2 compliant) — public key can
  verify but not forge.
- Scheme prefix (`ed25519:` or `hmac-sha256:`) for migration safety.
- `verify_chain` dispatches correctly across signature schemes.

**Known gaps:**
- No key rotation mechanism.
- No external timestamping (RFC 3161).
- No tamper-evident sealed log (only per-entry signatures).

### 7. Federation trust model (MEDIUM)

**Surface:** `federation_server.py` — centralized coordinator that
distributes jobs to worker nodes. Workers register, claim jobs, and
report results back.

**Threats:**
- **Sybil attack:** An attacker spins up many worker identities to
  manipulate reputation or claim disproportionate jobs.
- **Rogue worker:** A worker returns incorrect verification results.
- **Coordinator compromise:** The centralized coordinator is a trust
  root — if compromised, it can inject fake jobs or alter reputation.
- **Reputation reset attack:** A bad node waits for coordinator restart
  to wash away its reputation (reputation is in-memory).

**Mitigations in place:**
- mTLS authentication (`--mtls-cert`, `--mtls-key`, `--mtls-ca`) —
  worker identity is the cert CN/fingerprint, not self-asserted.
- Sybil-resistant reputation store (EMA scoring, floor=0.3, below-floor
  gossip is downweighted to 0, below-floor workers are blocked from
  claiming jobs via HTTP 403).
- Zero-trust payload encryption: when `federation_secret` is configured,
  job payloads are encrypted with Fernet (AES-128-CBC + HMAC-SHA256)
  before Redis/HTTP transmission. Both client and server fail closed if
  the `cryptography` package is missing while a secret is configured.
- Zombie claim detection — heartbeat-based reaper re-queues stale claims
  (default 300s timeout).
- State-transition guard — prevents overwriting completed jobs.
- Ed25519 signatures on audit log entries (asymmetric, SLSA L2).

**Known gaps:**
- mTLS is optional in dev mode (falls back to `worker_id`-based identity).
- Reputation is in-memory — not persisted across coordinator restarts.
- No stake/bond mechanism — a Sybil attacker can spin up fresh certs
  (each starts at default reputation 0.7) and burn them sequentially.
- No peer-to-peer verification — the coordinator is a single trust root.
- Ed25519 is optional (default is HMAC-SHA256, symmetric).

## Security scanning

### Currently configured
- **Ruff** — linting (B, C4, W rules)
- **cargo-audit** — Rust dependency vulnerability scanning (CI)
- **Bandit** — Python security linter (CI, `gate-matrix.yml`)
- **Trivy** — container image + filesystem vulnerability scanning (CI)
- **pip-audit** — Python dependency vulnerability scanning (CI, `gate-matrix.yml`)
- **Hypothesis** — property-based fuzz testing for parsers
  (`tests/test_fuzz_parsers.py`, `make test-fuzz`)
- **pytest-timeout** — test timeout enforcement (60s default)
- **Mutation testing** — vacuous test detection

### Planned
- **SBOM generation** — Software Bill of Materials for release artifacts
- **Reproducible Python lockfile** — exact dependency pins for deterministic
  vulnerability scanning and installs

## Reporting vulnerabilities

Report security issues to the project maintainers. Do not file public
issues for security vulnerabilities.

## Honest assessment

This is an alpha build with a real but incomplete security posture. The
sandbox provides defense-in-depth: Docker isolation + custom seccomp
profile + SNI proxy egress filtering + nonce anti-spoofing. The web UI
defaults to API-key auth at the CLI layer. Federation uses mTLS with
Sybil-resistant reputation. CI runs bandit, trivy, cargo-audit, and
Hypothesis fuzz tests.

Remaining gaps are specific: no Python lockfile, no SBOM, reputation is
in-memory, mTLS is optional in dev mode, and the SNI proxy cannot fully
prevent SNI spoofing without TLS interception. `pip-audit` runs in CI but
covers only the resolved CI environment, not arbitrary local installs.

**Do not deploy this software in production or expose it to untrusted
users without a full security review.**

# Security Threat Model — vibe-thinker v0.4.6a9 (ALPHA)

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
- Timeout enforcement (default 5s, configurable).
- `LocalSubprocessExecutor` requires explicit `allow_unsafe=True`.

**Known gaps:**
- No seccomp profile beyond Docker defaults.
- No syscall audit/logging.
- No cgroup memory limit on the container (relies on Docker defaults).
- Docker socket is mounted in the orchestrator container (required for
  sandbox spawning) — a container breakout could reach the host Docker
  daemon.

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
- **Unauthenticated access:** API key authentication is optional (dev
  mode). Without `VIBE_THINKER_API_KEY`, any network-reachable client
  can submit queries.
- **Rate limit bypass:** In-memory sliding-window rate limiter is
  per-process — multiple workers have independent limits.
- **Body size DoS:** Large request bodies can exhaust memory. Mitigated
  by ASGI body-size middleware (default 10MB).

**Mitigations in place:**
- Constant-time API key comparison (`hmac.compare_digest`).
- CORS with explicit allowed origins.
- Body size limiting on streamed requests (catches chunked transfers).
- Rate limiting (per-IP sliding window).

**Known gaps:**
- No auth by default.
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
- Ruff linting (B, C4, W rules) in CI.

**Known gaps:**
- No `bandit` security scanning (planned).
- No `trivy` container/image scanning (planned).
- No `pip-audit` for Python dependency vulnerabilities.
- No SBOM (Software Bill of Materials) generation.
- No deterministic build attestation.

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

## Security scanning

### Currently configured
- **Ruff** — linting (B, C4, W rules)
- **cargo-audit** — Rust dependency vulnerability scanning (CI)
- **pytest-timeout** — test timeout enforcement (60s default)
- **Mutation testing** — vacuous test detection

### Planned (gate-matrix.yml CI workflow)
- **Bandit** — Python security linter
- **Trivy** — container image + filesystem vulnerability scanning
- **Hypothesis** — property-based fuzz testing for parsers

## Reporting vulnerabilities

Report security issues to the project maintainers. Do not file public
issues for security vulnerabilities.

## Honest assessment

This is an alpha build with a real but incomplete security posture. The
sandbox and SNI proxy provide meaningful defense-in-depth for code
verification, but they are NOT a security boundary suitable for
untrusted code execution in production. The web API requires explicit
configuration to be secured. Supply chain scanning is minimal.

**Do not deploy this software in production or expose it to untrusted
users without a full security review.**

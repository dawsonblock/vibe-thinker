# vibe-thinker

Verifier-driven local reasoning engine with adaptive compute. Routes
queries between a high-precision reasoning specialist and a generalist
model, with deterministic verifiers, bi-temporal audit logging, and an
interactive CLI.

## Current status: ALPHA (v0.4.7a0)

This is an alpha verifier/orchestration proof build.
It is not production-ready.
`demo_verified_swarm.py` is source-checkout-only.
Docker gates are required before trusting sandbox isolation.

**Not production-safe.** This is alpha software. See `docs/roadmap.md`
for the stabilization plan and frozen feature scope.

**Evidence files:** `gate_results/summary.json` lists the required gates
that passed; `gate_results/skip_summary.json` documents which optional
prerequisites were missing in the last run (e.g., Docker, Redis, Rust).
Optional skips do not block the alpha label; missing required evidence
does.

## Capstone demo: `demo_logistics.py`

A complex verifier-pipeline demo for local alpha. It solves a
constrained toy logistics problem (workers, patients, vehicles, time
windows) and checks the solution with the schema, logic, code, and math
verifiers, then reuses memory on a second problem while re-verifying
from scratch.

**This is NOT production scheduling, NOT a real care-worker dispatch
engine, and NOT medical/logistics software.** The narrow claim:
"verified pipeline can solve and check a complex constrained logistics
toy problem." It is proof-bundle-only (not in the clean release ZIP).
Regression test: `tests/test_demo_logistics.py`.

Core local profile is stable: clean install, `vibe-thinker doctor`,
`vibe-thinker smoke`, `vibe-thinker --version`, and the core test gate
all work with only the core dependencies installed.

Optional / experimental (require extra dependencies or external
services, and skip honestly when absent): trajectory synthesis,
embeddings, federation/web, Docker sandbox, RuvLLM.

Not production-safe: hostile code with network access, enforced egress,
autonomous production operation.

## What works

- adaptive CLR (Claim-Level Reliability)
- verifier scoring (math, schema, code, factual, logic)
- local JSON/SQLite cache
- bi-temporal audit log with HMAC/Ed25519 signatures
- interactive CLI (`vibe-thinker`)
- `vibe-thinker doctor` and `vibe-thinker smoke` health checks
- basic federation components (in-memory + Redis)

## What is experimental

- RuvLLM (Rust inference engine — requires `VIBE_RUVLLM=enabled`)
- Redis federation
- web PubSub dashboard
- Docker sandbox egress enforcement

## What is not safe yet

- hostile-code sandboxing (see Security status below)
- production autonomous operation
- real distributed trust

## Install profiles

```bash
# Core (minimal — aiohttp + python-dotenv only):
pip install -e .

# Dev/test:
pip install -e ".[dev,test]"

# Embeddings (semantic routing + CLR cache + trajectory synthesis):
pip install -e ".[dev,test,embeddings]"

# Logic (Z3/SMT constraint verification):
pip install -e ".[dev,test,logic]"

# Federation/web (FastAPI + Redis + web UI):
pip install -e ".[dev,test,federation,web]"

# Sandbox (wasmtime + Ed25519 signatures):
pip install -e ".[dev,test,sandbox]"

# Legacy full (everything at once):
pip install -r requirements-legacy-full.txt
```

Do NOT install the old giant blob unless you explicitly want legacy full.

## Quickstart: Mac local

```bash
# Ensure scripts are executable (some ZIP extraction tools drop the bit).
chmod +x scripts/*.sh

# Create a venv and install core deps (no Docker/Redis/Rust needed)
./scripts/mac_setup.sh

# Run the smoke test
source .venv/bin/activate
export $(grep -v '^#' profiles/mac-local.env | xargs)
vibe-thinker doctor
vibe-thinker smoke
```

Point at a local llama.cpp server:
```bash
llama-server -m /path/to/model.gguf -c 4096 --host 127.0.0.1 --port 8080
export VIBE_MODEL_BACKEND=http
export VIBE_MODEL_BASE_URL=http://127.0.0.1:8080
vibe-thinker
```

## Test layers

```bash
# Core tests — fully self-contained. Creates its own .venv-core, installs
# -e ".[dev]" (pins pytest<9, pytest-timeout, hypothesis, ruff, mypy), then
# runs compile + doctor + smoke + a fast curated pytest subset + CLI --help.
# No global deps assumed. ~30s. For the full ~1000+ test selection, use
# ./scripts/test_local.sh instead (same setup, broad marker selection).
./scripts/test_core.sh

# Optional tests — require an activated venv with the relevant extras.
# (test_optional.sh / test_all.sh run against the active interpreter, so
#  activate a venv first — e.g. the .venv from ./scripts/mac_setup.sh.)
source .venv/bin/activate
pip install -e ".[dev,test,logic,embeddings,federation,web,sandbox]"
./scripts/test_optional.sh

# Full suite + wheel build (also needs the activated venv above)
./scripts/test_all.sh
```

### Canonical from-zero validation

```bash
chmod +x scripts/*.sh        # ensure executable (ZIP extraction may drop the bit)
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -U pip
python -m pip install -e ".[dev]"
python rfsn_cli.py doctor    # Python >=3.11, package import, optional-dep report
python rfsn_cli.py smoke     # incl. the orchestrator run() -> CLR spine check
./scripts/test_core.sh       # self-contained core gate
```

### Release gate profiles

Each profile is a self-contained gate that creates its own isolated venv
(and installs its own extra) so a fresh clone passes without global deps.

```bash
./scripts/test_core.sh        # fast core (no optional deps) — compile, doctor, smoke, ~250 curated tests (~30s)
./scripts/test_local.sh       # broad local gate — full ~1000+ core-marker selection (~70s, pre-release)
./scripts/test_compose.sh     # compose: CPU sidecars start, sni-proxy HTTP/HTTPS allow/block smoke
./scripts/test_docker.sh      # sandbox: tests marked sandbox / requires_docker_gateway
./scripts/test_embeddings.sh  # embeddings: numpy + sklearn + sentence-transformers + faiss
./scripts/test_federation.sh  # federation + web: Redis/fakeredis + FastAPI/WebSocket
./scripts/check_ruvllm.sh     # RuvLLM: cargo check + maturin build + import (needs Rust)
./scripts/release_gate.sh     # full release: build wheel, clean-install smoke, fast core gate
```

The core Python gate never requires Rust. RuvLLM is opt-in: a stub build
(`import ruvllm_py` with `SUPPORTS_INFERENCE=False`) is validated by the
core gate's turboquant tests; the real build (candle / inference-metal) is
validated only by `check_ruvllm.sh`. An optional Rust failure does not
block the core Python gate.

## Docker Compose sidecars

The `docker-compose.yml` stack bundles the sidecars (Redis, AgentDB, and
SNI egress proxy) so you can run the orchestrator with a single
`docker compose --profile cpu up` command. The egress proxy is the
**Python SNI proxy** (`sandbox/sni_proxy.py`), not the Envoy sidecar.

- **Python `sni-proxy` service** — HTTP/HTTPS CONNECT proxy used for
  `HTTP_PROXY`/`HTTPS_PROXY` routing in compose. It is hardened with a
  read-only filesystem, dropped capabilities (`ALL`),
  `no-new-privileges`, a non-root user (`1000:1000`), a 64-process PID
  limit, 128 MB memory limit, and a 10 MB tmpfs `/tmp`. It is not
  published on a host port by default; only the internal compose
  network can reach port `8888`.
- **Envoy sidecar** — reserved for the standalone `--envoy-sidecar` CLI
  flag, which launches Envoy as a child process on the host for
  transparent-routing experiments. Envoy is **not** used as the HTTP
  proxy in the compose stack.

Validate the compose stack with `./scripts/test_compose.sh`.

## Minimal production deployment

For a single-node deployment that doesn't need federation, sandbox egress
filtering, or AgentDB, use the minimal production overlay:

```bash
# Point at your LLM endpoints
export VIBE_THINKER_URL=http://your-llm-server:8080
export GENERALIST_URL=http://your-generalist:8081

# Start the API on http://localhost:8000
docker compose -f docker-compose.prod.yml up
```

Endpoints:
- `POST /ask` — synchronous one-shot query (returns answer directly)
- `POST /api/query` — async query (returns job_id, result via WebSocket)
- `GET /api/health` — health check (used by Docker healthcheck)
- `GET /api/status` — operator state (circuit breakers, memory limits, job counts)
- `GET /` — web UI

### Production kill-switches

Fail-closed controls are built in so a degraded backend or runaway job
cannot take down the service:

- **Circuit breakers** — model backend calls (generalist, specialist,
  code-specialist) open after repeated transport failures and fail
  fast until a recovery probe succeeds. State is visible on `/api/status`
  and in `python rfsn_cli.py metrics`.
- **Sandbox memory limits** — every sandbox container gets a hard memory
  cap (default 512 MB, configurable via `--sandbox-memory-limit`; capped
  to 512 MB regardless). Per-task limits are also capped at this value.
- **Queue depth limit** — the job queue accepts `--max-depth`; submissions
  beyond the limit raise `QueueDepthExceeded` so the operator can shed
  load.
- **Per-query compute budgets** — `_suggest_compute_limits` bounds sandbox
  memory/timeout by task type and keyword density; the orchestrator
  enforces the global cap.

This overlay runs just the API container with SQLite-backed storage.
No Redis, no AgentDB, no SNI proxy. For the full-featured stack, use
`docker-compose.yml` with a profile (`--profile cpu`, `--profile gpu`,
or `--profile ruvllm`).

## Sandbox network status

The default safe mode is `DISABLED`, which runs candidate code with
Docker `--network none`. Network access is opt-in — it is never granted
unless you explicitly configure it.

Select the sandbox network mode explicitly with `--sandbox-network`
(env: `VIBE_NETWORK_MODE`):

```
--sandbox-network none               # no network access (safest; ignores any allow-list)
--sandbox-network best-effort-proxy  # HTTP_PROXY/HTTPS_PROXY env routing
--sandbox-network enforced-gateway   # Docker --internal network + gateway egress
--sandbox-network auto               # default: best-effort-proxy when an allow-list
                                     #          is present, else none
```

`BEST_EFFORT_PROXY` is **not a security boundary**. It only affects clients
that respect proxy environment variables. Code may bypass it with raw
sockets, direct IP connections, custom DNS, or clients that ignore
proxy variables. The mode is never silently promoted to enforcement from
an allow-list.

`ENFORCED_GATEWAY` is the **only** mode designed to be egress
enforcement, and it is validated by the 10 hostile bypass tests in
`tests/test_sandbox_bypass.py` (marked `requires_docker_gateway`). The
executor automatically starts a gateway container running the SNI egress
proxy, connected to both the default bridge (for internet access) and the
`--internal` network (for sandbox access). The sandbox routes traffic
through the gateway via `HTTP_PROXY`/`HTTPS_PROXY` env vars. Docker network
isolation is tested: `--network none` and `--internal` networks block
connections to the internet, cloud metadata, and host LAN. The allowlisted
gateway/proxy egress path is validated: allowlisted domains are reachable
through the proxy, non-allowlisted domains are blocked (403), and raw
socket egress (bypassing the proxy) is blocked by the `--internal` network.
It fail-closes to `--network none` if the gateway network or container
cannot be created, and requires Docker.

Do not run hostile code with network access enabled.

See `sandbox/sni_proxy.py` for the documented SNI spoofing limitation
and `sandbox/network_allowlist.py` for the IPv6 limitation.

- **Self-claim verification is capped at 0.65.** The model checking its own
  claims is a weak heuristic, not independent verification. The runtime
  enforces this cap in the active scoring path — `compute_confidence()` is
  called by `_calculate_reliability()`, not just defined in a module nobody
  imports. No code path returns >0.65 unless `verification_method` is not
  `self_claims_only`.
- **High confidence requires an independent verifier.** MathVerifier,
  CodeVerifier, or FactualVerifier must pass for the score to exceed 0.65.
  Verifiers are wired into the orchestrator path: `select_verifier()` picks
  the verifier based on `task_type`, and the CLR `run()` calls it against
  the best answer. A passing verifier blends 70% verifier weight + 30% claim
  consistency. A refuting verifier sets the score to 0.0.
- **Cache lookup rejects weak or legacy entries by default.** The cache
  enforces the same trust rules on lookup as on insertion.
  `is_cache_entry_trustworthy()` rejects entries with `schema_version < 3`,
  `self_claims_only` verification (unless `allow_weak_cache=True`), transport
  failures, low claim counts (<5), and sentinel failure answers. Old v0.1 /
  v0.2 / v0.3 cache entries are silently invalidated by the schema version
  bump.
- **Factual answers without retrieval are marked unsupported.**
  FactualVerifier returns `verified=False` with `method="unsupported_factual"`
  when no retrieval sources are provided. A factual answer without citations
  cannot enter the high-confidence cache.
- **Code answers require executable tests to be verified.** CodeVerifier
  refuses to verify code when no `unit_tests` or `expected_output` are
  provided. Running code without checking its output is not verification.
- **Model endpoint failures fail closed.** A dead model server raises a
  `RuntimeError` and marks the job FAILED — it does not return a fake
  "No clear answer found" completed result.
- **Routing does not send generalist tasks to specialist CLR.** The route
  is determined by `task_type`, not just the embedding router. "code of
  conduct" routes to generalist because its task type is conversation, not
  code. "sum of human knowledge" routes to generalist or hybrid, not
  specialist.

## Architecture

```
Query -> EmbeddingRouter -> specialist | generalist | hybrid
                                |
                    VibeThinkerCLRAsync
                    (k parallel trajectories)
                                |
                    extract claims -> verify claims -> score
                                |
                    best trajectory -> OrchestratorResult
                                |
                    JobQueue (priority, concurrency-limited)
                                |
                    BiTemporalAuditLog (valid_time + transaction_time)
```

## Requirements

- Python 3.11+
- A running llama-server for the specialist (default: `http://127.0.0.1:8080`)
- A running llama-server for the generalist (default: `http://127.0.0.1:8081`)
- *Optional:* a dedicated code-specialist server (default: `http://127.0.0.1:8082`).
  When configured via `CODE_SPECIALIST_URL` / `--code-specialist`, code tasks
  route here for fast plain generation (verified downstream by CodeVerifier)
  instead of the VibeThinker CLR path. Math/reasoning still uses the specialist.
- `pip install -r requirements.txt` (aiohttp is required; sentence-transformers
  is optional but enables semantic routing + CLR result caching)

## Quick start

```bash
pip install -r requirements.txt

# Start your model servers (e.g.):
# llama-server --model vibethinker-3b.gguf --port 8080
# llama-server --model llama-3.2-3b.gguf --port 8081
# Optional code specialist (e.g. ruvltra-claude-code-0.5b):
# llama-server --model ruvltra-claude-code-0.5b-q4_k_m.gguf --port 8082

# Run the interactive REPL (auto-loads .env, incl. CODE_SPECIALIST_URL):
python rfsn_cli.py

# Or run the full-stack integration test (needs live servers):
python test_full_stack.py
```

## Components

| File | Purpose |
|---|---|
| `vibe_clr_async.py` | Async parallel CLR wrapper (k trajectories, claim extraction, verification, scoring, fail-closed) |
| `vibe_clr.py` | Synchronous facade over the async CLR (single reliability engine) |
| `hybrid_orchestrator.py` | Routes between specialist, generalist, or hybrid path |
| `persistent_cache.py` | Disk-backed route cache + semantic CLR result cache + verified trajectory store |
| `rfsn_job_queue.py` | In-process async priority job queue with concurrency limit |
| `bitemporal_log.py` | Bi-temporal JSONL audit log (valid_time + transaction_time, hash-chain, strict verification, optional HMAC/Ed25519 signatures) |
| `signers.py` | Pluggable signer abstraction: HmacSigner (stdlib) + Ed25519Signer (optional cryptography dep, SLSA L2) |
| `vector_store.py` | Vector store abstraction: LocalVectorStore (in-memory) + AgentDBVectorStore (HTTP sidecar) |
| `ruvllm_adapter.py` | RuvLLM inference backend: HTTP sidecar docs + TurboQuant config + PyO3 binding contract |
| `federated_queue.py` | Federated job queue: BaseJobQueue protocol + LocalJobQueue + FederatedJobQueue (exo-federation over mTLS) |
| `rfsn_cli.py` | Interactive CLI/REPL over the job queue (env var + CLI flag support) |
| `scoring.py` | Separated confidence fields (model_confidence, claim_consistency, deterministic_verification) |
| `verifiers/` | Deterministic verifier adapters (math, code, factual) |
| `sandbox/` | Isolated code execution layer (Docker container, warm pool, sbx microVM, local subprocess) |
| `math_solver.py` | Deterministic solver for simple math (arithmetic, sums, recurrences) — derives expected_answer for MathVerifier |
| `test_demo.py` | Comprehensive test suite (no model servers needed) |
| `test_full_stack.py` | Full-stack integration test (needs live servers) |

## CLR scoring

The reliability score is fail-closed:

- No final answer -> score = 0
- Fewer than 5 meaningful claims -> score = 0
- Garbage/prompt-fragment claims are rejected before scoring
- Any unverified claim -> score capped at 0.3
- Only all-verified, meaningful trajectories can reach 1.0
- **All trajectories fail (dead endpoint) -> RuntimeError, job FAILED**
- **Partial trajectory failure -> continues with warning metadata**

## Confidence scoring

Confidence is split into separate fields to avoid conflating model
self-agreement with deterministic verification:

```json
{
  "model_confidence": 0.82,
  "claim_consistency": 0.74,
  "deterministic_verification": 1.0,
  "final_score": 0.92,
  "verified": true,
  "verification_method": "python_eval"
}
```

- With deterministic verification: `final_score = det * 0.7 + consistency * 0.3`
- Without deterministic verification: `final_score = min(consistency, 0.65)`
- Self-claims-only confidence is **hard-capped at 0.65**
- **Cross-trajectory consistency is NOT deterministic verification.**
  The model agreeing with itself is not proof of correctness.
  Consensus gives a small boost within the 0.65 cap (+0.05) but can
  NEVER exceed it. Only external verifiers can exceed 0.65.

## Adaptive compute (v0.3.2)

The CLR runtime uses adaptive compute (dynamic sampling / early exiting)
instead of brute-force trajectory generation:

**Phase 1 — Fast Path (System 1):**
- If a verifier exists: generate k=1 lightweight trajectory (answer
  extraction only, no claim verification — saves 6 LLM calls), verify
  immediately. If `verified=True`, exit early.
- If no verifier: generate k=2 full trajectories.

**Phase 2 — Consensus Check:**
- If no verifier confirmed, check if trajectories agree.
- If all `\boxed{}` answers match, exit early — more trajectories won't
  raise the score above 0.65 without a verifier.
- **Score is capped at 0.65.** Consensus saves compute, not trust.
- High-risk tasks (code, file modification, security, medical, legal,
  financial) cannot early-exit from self-consensus alone.

**Phase 3 — Branching (System 2):**
- If trajectories disagree, verifier refuted, or high-risk task without
  verifier: scale up to `max_k=6` trajectories.
- Aggregate all trajectories to find the most consistent answer.
- Self-only results still capped at 0.65.

**Decision table:**

| Condition | Action | Max score |
|---|---|---|
| Deterministic verifier passes | Early exit at k=1 | >0.65 allowed |
| Deterministic verifier refutes | Branch to max_k | 0 unless later verified |
| Verifier unsupported | Continue self-check | ≤0.65 |
| 2 trajectories agree, no verifier | Early exit at k=2 | ≤0.65 |
| 2 trajectories disagree | Branch to max_k | ≤0.65 unless verifier passes |
| No final answer | Branch; if still none, fail | 0 |
| Model/server error | Fail job if all attempts fail | 0 |
| High-risk task, no verifier | Branch to max_k (no consensus exit) | ≤0.65 |

**Queue-load-aware max_k:** When the job queue is under pressure,
max_k is automatically reduced to improve throughput:
- Queue load < 50% → max_k = 6 (full budget)
- Queue load 50–80% → max_k = 4
- Queue load > 80% → max_k = 2

**CLRResult metadata:** Every result includes adaptive compute metadata:
```json
{
  "best_answer": "42",
  "best_score": 0.65,
  "verified": false,
  "verification_method": "self_claims_only",
  "verification_status": "self_only",
  "adaptive": true,
  "trajectories_used": 2,
  "max_trajectories": 6,
  "early_exit_reason": "self_consensus_cap_reached",
  "agreement": true
}
```

## Multi-candidate code generation (v0.3.3)

When a dedicated code-specialist endpoint is configured (`CODE_SPECIALIST_URL`)
and a code verifier is available (default: `CodeVerifier` with Docker sandbox),
code tasks run through a sandbox-verified multi-candidate loop:

1. **Generalist writes tests** — the generalist model produces unit-test
   `assert` statements for the query (the "Software Architect" step).
2. **Code specialist generates N candidates** — ruvltra (or any configured
   code model) generates `CODE_CANDIDATES` (default 6) solutions in parallel
   with diverse temperatures. Higher is better for fast 0.5B models.
3. **Sandbox verification** — `CodeVerifier` runs each candidate against the
   test spec in a hardened Docker container (`--network=none`, `--read-only`,
   `--cap-drop=ALL`, `--security-opt=no-new-privileges`). Uses the warm Docker
   pool by default (2.5x faster than cold `docker run`).
4. **First passing candidate wins** — the first candidate that prints
   `ALL_TESTS_PASSED` is returned with `clr_score=1.0`, `verified=True`.
5. **Fail-closed** — if no candidate passes, the first candidate is returned
   with `clr_score=0.0`, `verified=False`. The system never fakes verification.

Requires Docker running + `python:3.12-slim` image. Without Docker, the
verifier fail-closes and the loop returns unverified best-effort (score 0.0).

## Verified trajectory store (v0.3.4)

Self-improving few-shot memory. When a deterministic verifier (MathVerifier,
CodeVerifier) confirms an answer, the `(query, verified_answer, method, score,
task_type)` tuple is stored semantically. On future similar queries, verified
trajectories are retrieved as few-shot context and prepended to the model
prompt — improving first-attempt success rate without weight updates.

This is RAG over verified solutions, not fake "self-learning" weight updates.
The system genuinely improves over time: each verified solution becomes a
retrievable example for similar future problems.

**Trust model (fail-closed):**
- Only `verified=True` with deterministic verifiers are stored
- `self_claims_only` and unverified results are **never** stored
- Entries re-checked for trustworthiness on retrieval
- `task_type` filtering prevents math examples polluting code queries
- The store provides **context, not answers** — the verifier still must confirm

Config: `RFSN_USE_TRAJECTORY_STORE` (default true), `TRAJECTORY_STORE_PATH`,
`--no-trajectory-store` CLI flag.

## Warm Docker pool (v0.3.4)

`WarmDockerPool` keeps N containers running and uses `docker exec` instead of
`docker run --rm` for each verification. Measured speedup: **2.5x** (0.494s →
0.197s per verification).

Same security hardening as cold runs: `--network=none`, `--read-only`,
`--security-opt=no-new-privileges`, `--cap-drop=ALL`, `--pids-limit=64`,
tmpfs `/tmp`. The `/tmp` directory is cleaned between executions via
`find -delete` to prevent state leakage. Containers are recycled after 50
uses to prevent resource accumulation.

`select_executor` prefers the warm pool by default. Disable with
`prefer_warm_pool=False`. The orchestrator manages the pool lifecycle via
`start()` / `cleanup()`.

## Grammar enforcement (v0.3.4)

GBNF grammar passed to llama-server's `/completion` endpoint for CLR claim
extraction. Forces valid JSON output: `{"claims": [...], "final_answer": "..."}`.
This prevents small models from producing malformed JSON that causes trajectory
scoring to fail — the main weakness of sub-3B models.

Applied to the VibeThinker-3B extraction path (where JSON parsing happens).
The existing regex fallback parser is retained as defense-in-depth. When the
in-process backend (below) is active, the same grammar is enforced natively via
`LlamaGrammar`.

## In-process specialist backend (v0.3.5, pool in v0.3.6)

For ultra-tiny specialists (e.g. ruvltra-claude-code-0.5b, ~398MB, ~100+ tok/s),
HTTP overhead to a separate llama-server dominates inference time. The
in-process backend loads the GGUF directly into the orchestrator's Python
process via `llama-cpp-python` and calls it through a thread executor — zero
network latency, zero JSON-serialization overhead.

Auto-preferred over HTTP when configured; falls back to HTTP if
`llama-cpp-python` is missing or the load fails.

**Pool mode (v0.3.6)**: `--local-specialist-pool-size N` loads N separate
`Llama` instances into a `queue.Queue` for true parallel inference. Each call
checks out one instance, runs it in a thread executor, and returns it. For a
0.5B model, 4 instances cost ~1.6GB and enable 4 concurrent trajectories —
fixing the serialization bottleneck of single-instance mode. Default is 1
(single instance + Lock, lowest memory).

```bash
# Install (Apple Silicon, Metal acceleration):
CMAKE_ARGS="-DGGML_METAL=on" pip install llama-cpp-python

# Run with 4 in-process instances + fast-specialist policy:
python rfsn_cli.py \
  --local-specialist-model ~/models/ruvltra-claude-code-0.5b-q4_k_m.gguf \
  --local-specialist-pool-size 4 \
  --fast-specialist \
  --generalist http://127.0.0.1:8081
```

| Flag / env | Default | Purpose |
|---|---|---|
| `--local-specialist-model` / `VIBE_THINKER_LOCAL_MODEL` | empty | `.gguf` path or `repo_id/filename.gguf` |
| `--local-specialist-n-ctx` / `VIBE_THINKER_LOCAL_N_CTX` | 4096 | context window |
| `--local-specialist-n-threads` / `VIBE_THINKER_LOCAL_N_THREADS` | 8 | CPU threads (divided across pool) |
| `--local-specialist-pool-size` / `VIBE_THINKER_LOCAL_POOL_SIZE` | 1 | N parallel Llama instances |

## Test-feedback loop (v0.3.6)

When ALL code candidates fail with `TEST_ERROR` (the test harness itself
crashed — not an assertion failure), the generalist gets one retry to rewrite
the tests with the error fed back as context. This distinguishes "bad tests"
from "bad code":

- `ASSERTION_FAILED` / `IMPORT_ERROR` → candidate is wrong, no retry
- `TEST_ERROR` → test spec is broken, retry once with error feedback

Max 2 attempts. If the retry also fails, returns best-effort unverified
(score 0.0, fail-closed).

## Fast-specialist adaptive profile (v0.3.5)

`make_fast_specialist_policy()` returns an `AdaptivePolicy` with
`initial_k_with_verifier=3`, `initial_k_without_verifier=5`, `max_k=15` (all
capped at `--clr-k`) — shotgun-sampling tuned for a 0.5B model where 15 parallel trajectories cost
roughly what 2 cost on a 3B model. The `self_claim_cap` stays 0.65: a fast
model agreeing with itself more often is NOT independent verification.

Gated behind `--fast-specialist` / `RFSN_FAST_SPECIALIST` (default off). **Do
not enable with a 3B+ specialist on 16GB RAM** — 15 parallel trajectories will
thrash or OOM. The default 1/2/6 policy is unchanged.

## TurboQuant+ (optional llama-server backend)

[TheTom/llama-cpp-turboquant](https://github.com/TheTom/llama-cpp-turboquant)
is a fork of llama.cpp that adds Walsh-Hadamard rotated polar quantization for
both KV cache (`turbo2`/`turbo3`/`turbo4`) and weights (`TQ3_1S`/`TQ4_1S`).
vibe-thinker uses it as a drop-in replacement for the `llama-server` binary —
no Python changes needed.

**What it helps with on 16GB**: long-context KV cache compression for models
that already fit in RAM (VibeThinker-3B with 32k context, Qwen 7B with large
codebases). It does NOT make Command R 35B fit — weights alone are ~19.7GB
even at `TQ4_1S` (~4.5 bits/param).

The core finding: **V tolerates aggressive compression, K does not**. Always
keep K at higher precision than V. Recommended default: `--cache-type-k q8_0
--cache-type-v turbo3` (~4.6× V compression, <1.5% PPL loss).

```bash
# Build (Apple Silicon / Metal)
git clone -b feature/turboquant-kv-cache https://github.com/TheTom/llama-cpp-turboquant.git
cd llama-cpp-turboquant
cmake -B build -DGGML_METAL=ON && cmake --build build -j

# VibeThinker-3B with 32k context (fits on 16GB with TurboQuant+ KV compression)
llama-server -m ~/models/vibethinker-3b-q4_k_m.gguf \
  --host 127.0.0.1 --port 8080 -c 32768 -t 6 --jinja \
  --cache-type-k q8_0 --cache-type-v turbo3
```

See AGENTS.md for the full config ladder and the asymmetric K/V compression
details.

## Security hardening (v0.3.8)

Ten fixes from a full codebase audit. All stdlib-only, no new dependencies.

- **Sandbox nonce anti-spoofing**: the test harness uses a per-execution
  nonce (`VT_PASS_<nonce>`) instead of a hardcoded `ALL_TESTS_PASSED`
  string. Candidate code cannot guess the nonce (it's passed via env
  var, not in the script source). The verifier requires both the nonce
  marker in stdout AND exit code 0.
- **Safe AST math evaluator**: `math_solver.py` no longer uses `eval()`.
  Replaced with a whitelisting AST evaluator (BinOp, UnaryOp, Constant,
  Name only).
- **Test-spec vacuity rejection**: `_validate_test_spec` rejects
  `assert True`, `assert 1 == 1`, etc. via AST check. Every assert must
  reference a Name or Call node. Retries once with feedback if the
  generalist produces a vacuous spec.
- **Bi-temporal log HMAC signatures**: optional `signing_key=` adds
  HMAC-SHA256 signatures to each entry. `verify_chain(strict=True)`
  with a key proves the log was written by a key-holder (tamper-proof,
  not just tamper-evident).
- **Factual verifier NLI judge + negation detection**: the orchestrator's
  generalist is wired as an NLI judge (ENTAILMENT/CONTRADICTION/NEUTRAL).
  The lexical fallback detects negation polarity mismatches.
- **Session init race fix**: `_get_session()` is async with a
  double-checked `asyncio.Lock`. The shared `aiohttp.ClientSession` is
  eagerly created in `start()`.
- **Warm pool zombie reaping**: before each execution, the warm pool
  kills all processes except PID 1 and the reaping shell.
- **Hardened Python block extraction**: handles `py` (abbreviated) and
  no-tag fences in addition to `python`.
- **LRU eviction by (access_count, score)**: rarely-retrieved entries
  are evicted before frequently-retrieved ones, even if their score is
  higher. Access counts are persisted to disk.
- **Job queue disk persistence**: `JobQueue(persist_path=)` persists
  pending/running jobs to JSONL. On restart, non-terminal jobs are
  recovered and re-queued (crash recovery without Redis).

## RuFlo integration abstractions

Four pluggable abstractions from the Vibe-Thinker + RuFlo Integration
Plan. All are opt-in with backward-compatible defaults — no behavior
change unless the new parameters/flags are used. External ruvnet repos
(ruflo/AgentDB, ruvllm, exo-federation) are NOT required; the
abstractions fail-closed to the existing local behavior when the
sidecars/bindings are absent.

### Ed25519 audit-log signatures (`signers.py`)

Upgrades the bi-temporal log from HMAC-SHA256 (symmetric, stdlib) to
Ed25519 (asymmetric, SLSA L2 compliant). The `Signer` protocol
abstracts the signature scheme so the log can use either without
coupling to a specific crypto library.

```bash
# Generate an Ed25519 keypair:
python3 -c "from signers import Ed25519Signer; s=Ed25519Signer.generate(); print('private:', s.private_key_hex); print('public:', s.public_key_hex)"

# Sign with the private key, verify with the public key:
python rfsn_cli.py --ed25519-private-key <hex> --audit-log rfsn_jobs.jsonl
# On a verify-only node:
python rfsn_cli.py --ed25519-public-key <hex> --audit-log rfsn_jobs.jsonl
```

| Flag / env | Default | Purpose |
|---|---|---|
| `--ed25519-private-key` / `RFSN_ED25519_PRIVATE_KEY` | empty | Ed25519 private key (hex) for asymmetric signing (SLSA L2) |
| `--ed25519-public-key` / `RFSN_ED25519_PUBLIC_KEY` | empty | Ed25519 public key (hex) for verify-only mode |
| `--signing-key` / `RFSN_SIGNING_KEY` | empty | HMAC-SHA256 shared secret (symmetric, stdlib) |

Ed25519 takes precedence over HMAC when both are set. Requires the
optional `cryptography` package. Without it, only HMAC-SHA256 is
available (the v0.3.8 default).

### Vector store abstraction (`vector_store.py`)

Abstracts the semantic similarity search behind a `VectorStore` protocol
so the embedding matrix can move out of the orchestrator process into a
purpose-built vector index (AgentDB):

```bash
# AgentDB-only mode: read from and write to AgentDB directly
python rfsn_cli.py --agentdb-url http://127.0.0.1:8088 --agentdb-only
```

| Flag / env | Default | Purpose |
|---|---|---|
| `--agentdb-url` / `AGENTDB_URL` | empty | RuFlo/AgentDB HTTP endpoint for vector search |
| `--agentdb-only` / `VIBE_THINKER_AGENTDB_ONLY` | false | Use AgentDB directly; do not fall back to local JSON |

When `--agentdb-url` and `--agentdb-only` are set, the semantic caches
use AgentDB directly for similarity search (fail-closed: searches return
empty if AgentDB is down). Run `finalize-migration` first to backfill
AgentDB and archive local JSON files.

### RuvLLM inference backend (`ruvllm_adapter.py`) — experimental

RuvLLM is a Rust inference engine with TurboQuant KV cache compression.
It is **experimental**: the default Rust build may be a stub, the main
Python wheel does not include `ruvllm_py`, and real inference requires
Rust + maturin + Candle/Metal features. It is used only when explicitly
installed and enabled.

It exposes the same OpenAI-compatible HTTP API as llama-server, so the
simplest integration is to point `--vibe` at the RuvLLM port:

```bash
# Start RuvLLM with TurboQuant (asymmetric KV: q8_0 K, turbo3 V):
ruvllm-server -m ~/models/vibethinker-3b-q4_k_m.gguf \
  --host 127.0.0.1 --port 8080 -c 32768 -t 6 --jinja \
  --cache-type-k q8_0 --cache-type-v turbo3

# Point vibe-thinker at it:
python rfsn_cli.py --ruvllm-url http://127.0.0.1:8080
```

| Flag / env | Default | Purpose |
|---|---|---|
| `--ruvllm-url` / `RUVLLM_URL` | empty | RuvLLM HTTP endpoint (overrides `--vibe`) |
| `--fast-code-specialist` / `RFSN_FAST_CODE_SPECIALIST` | false | Bump `CODE_CANDIDATES` to 15 for ultra-fast 0.5B code models |

When the `ruvllm_py` PyO3 binding is installed (not yet published; used
only when explicitly installed and enabled; experimental), the
in-process backend can use it over `llama-cpp-python` for zero-HTTP-
overhead inference with native TurboQuant compression.

### Federated job queue (`federated_queue.py`)

Abstracts the job queue behind a `BaseJobQueue` protocol, enabling
multi-node reasoning swarms via exo-federation:

```bash
# Run as a worker node in a federation swarm (mTLS authenticated):
python rfsn_cli.py \
  --federation-url https://swarm.local:7443 \
  --mtls-cert /path/to/node-cert.pem \
  --mtls-key /path/to/node-key.pem \
  --mtls-ca /path/to/ca.pem
```

| Flag / env | Default | Purpose |
|---|---|---|
| `--federation-url` / `FEDERATION_URL` | empty | exo-federation endpoint for multi-node job distribution |
| `--mtls-cert` / `FEDERATION_MTLS_CERT` | empty | mTLS client certificate (PEM) |
| `--mtls-key` / `FEDERATION_MTLS_KEY` | empty | mTLS client private key (PEM) |
| `--mtls-ca` / `FEDERATION_MTLS_CA` | empty | mTLS CA certificate (PEM) |

When the federation is unreachable (sidecar down, certs missing), the
queue fail-closed-fallbacks to local-only execution — jobs still run on
this node, just not distributed. The existing `JobQueue` satisfies the
`BaseJobQueue` protocol structurally (no changes needed to use it
directly).

## Cache promotion rules

Bad answers are never cached. The strict `should_cache()` policy rejects:

- No answer or sentinel failure strings ("No clear answer found", etc.)
- `self_claims_only` verification (unless `allow_weak_cache=True`)
- Transport failures (>0 failed trajectories)
- Low claim count (<5 meaningful claims)
- Low score (<0.75)
- Explicit failure results

## Testing

```bash
# Fast core gate (~250 curated tests, ~30s) — the iteration gate:
./scripts/test_core.sh

# Broad local gate (~1000+ core-marker tests, ~70s) — the pre-release gate:
./scripts/test_local.sh

# Full suite (all markers, needs all optional deps installed):
python3 -m pytest -q

# Specific subsystems:
python3 -m pytest tests/test_warm_pool.py -q          # warm Docker pool
python3 -m pytest tests/test_trajectory_store.py -q    # verified trajectory store
python3 -m pytest tests/test_clr_scoring.py -q         # CLR scoring + grammar
python3 -m pytest tests/test_routing.py -q             # routing + code specialist
python3 -m pytest tests/test_signers.py -q             # Ed25519 + HMAC signers
python3 -m pytest tests/test_vector_store.py -q        # vector store + AgentDB abstraction
python3 -m pytest tests/test_ruvllm_adapter.py -q      # RuvLLM adapter + CLI flags
python3 -m pytest tests/test_federated_queue.py -q     # federated job queue

# Full-stack test (needs live model servers):
python test_full_stack.py
```

## Known limitations

- Self-verification: the same model generates, extracts, and verifies claims.
  This is a weak heuristic, not independent verification. The runtime caps
  self-claims-only confidence at 0.65. Deterministic verifiers (math, code,
  factual) are wired into the orchestrator path and are the only way to
  exceed the cap.
- The factual verifier is an honest placeholder: without retrieval sources,
  it returns `verified=False` with `method="unsupported_factual"` rather than
  pretending to verify. A factual answer without citations cannot reach
  high confidence.
- The code verifier refuses to verify code without executable test
  specifications (`unit_tests` or `expected_output`). Running code without
  checking output is not verification.
- The code verifier runs in a sandbox executor, not raw subprocess. By
  default it uses the warm Docker pool (pre-started containers with `docker exec`
  for 2.5x speedup). Falls back to cold `docker run --rm`, then sbx microVMs.
  If none are available, it **refuses to verify** rather than running untrusted
  code on the host. See `sandbox/README.md` for the full isolation model.
- The job queue is in-process by default. For multi-node distribution, use
  `--federation-url` with mTLS certs (`FederatedJobQueue`, backed by
  a Python-native federation coordinator). Without a federation, jobs run locally only.
- The bi-temporal log has hash-chain integrity with strict verification
  (`verify_chain(strict=True)`). For audit-grade tamper-proofing, use
  `--signing-key` (HMAC-SHA256, stdlib) or `--ed25519-private-key`
  (Ed25519 asymmetric, SLSA L2, requires `cryptography`). Without a key,
  the log is tamper-evident only (an attacker can recompute the hash chain).
- Cache entries from v0.1/v0.2/v0.3 (schema_version < 3) are silently
  rejected on lookup. Delete `clr_result_cache.json` to start fresh.

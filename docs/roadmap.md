# Roadmap

> **Current version: v0.4.7a0 (alpha)**
> Last updated: 2026-07-02

## Stabilization — DONE

The "frozen until stabilization" phase is complete. All of these are
now green:

- [x] Wheel builds (`python -m build`, validated in CI `core.yml`)
- [x] Core tests pass (`scripts/test_core.sh`, 280 tests, ~30s)
- [x] Optional tests properly marked (markers: `sandbox`,
      `requires_docker_gateway`, `embeddings`, `federation`, `web`,
      `nli`, `logic`)
- [x] Mac local profile runs (`scripts/mac_setup.sh`, `scripts/demo_setup.sh`)
- [x] Sandbox security hardened (seccomp profile, read-only fs,
      `cap_drop ALL`, `no-new-privileges`, SNI proxy egress allow-list,
      threat model documented in `SECURITY.md`)
- [x] CI automation (5 workflows: core, test, optional, gate-matrix,
      release — all in `.github/workflows/`)
- [x] Two-artifact release split (`release_zip.sh --release` /
      `--proof-bundle`, CI builds + verifies + uploads both)
- [x] Runtime telemetry (`metrics.py` — counters, timings, CSV export,
      CLI `vibe-thinker metrics`)
- [x] API key auth default-on (web UI + federation server)
- [x] Job queue aging + graceful shutdown

> **Honest evidence note:** Optional gates that require external
> prerequisites (Docker, Redis, Rust, certain Python extras) are allowed
> to report `SKIP` in the gate matrix. `alpha_ready` only means the
> required core gates and the available optional gates passed; it does
> not mean every optional topology fixture was exercised. See
> `gate_results/skip_summary.json` for the per-prerequisite skip state.

## What works now (v0.4.7a0)

- Adaptive CLR (Claim-Level Reliability) with specialist/generalist routing
- Verifier stack: math, code (sandbox-executed), schema, logic (Z3),
  factual (NLI), HASH fallback
- Bi-temporal audit log with HMAC-SHA256 / Ed25519 signatures
- Local JSON + SQLite cache with cosine / hash / exact similarity
- Docker sandbox with seccomp, network isolation, warm pool
- SNI proxy egress with domain/IP/CIDR allow-listing
- Federation: in-memory + Redis, reputation (Sybil-resistant)
- Web UI with API key auth, rate limiting, body-size enforcement
- Interactive CLI (`vibe-thinker`) with REPL, doctor, smoke, metrics
- Runtime telemetry: per-phase latency, cache hit/miss, verifier
  pass/fail, sandbox exec timing + failure counters
- CI: 5 GitHub Actions workflows (core gate, lint, optional deps,
  full gate matrix, release build + tag)

## What is experimental

- RuvLLM (Rust inference engine — `VIBE_RUVLLM=enabled`, cargo build)
- AgentDB vector store sidecar (abstraction exists, fail-closed to
  local when absent)
- Redis federation (heartbeat + reaping tested, not HA-validated)
- Web PubSub dashboard (functional, not production-hardened)
- Docker sandbox ENFORCED_GATEWAY mode (validated by integration tests,
  not deployed at scale)
- Envoy sidecar (standalone transparent-routing experiments, not used
  in compose)

## What is not safe yet

- Hostile code with network access (even with gateway — defense in
  depth, not a guarantee)
- Autonomous production operation (circuit breakers, sandbox memory
  caps, and queue-depth limits are implemented, but per-tenant rate
  limits and automatic cost ceilings are not)
- Untrusted federation peers (reputation is Sybil-resistant, not
  Sybil-proof)
- Multi-tenant isolation (single-tenant assumptions throughout)

## Next milestones (post-stabilization)

### Tier 1 — Production readiness (next 1-2 releases)

1. **Telemetry dashboard**: Grafana/Prometheus exporter for the
   `metrics.py` registry. Currently CSV/JSON only — needs a live
   view for operators. Stub: `docs/grafana-dashboard.json`.

2. **Adaptive compute limits**: DONE — dynamic timeout/memory scaling
   is implemented in `hybrid_orchestrator._suggest_compute_limits()` based
   on task type and heavy-compute keywords. Hard caps are enforced by
   `--sandbox-memory-limit` (default 512m).

3. **Circuit breaker on model backends**: DONE — generalist, specialist,
   and code-specialist transports are wrapped in
   `vibe_thinker/circuit_breaker.py`. Breaker state is exposed on
   `/api/status` and in `metrics.py`.

4. **Sandbox memory limits**: DONE — hard per-container cap with a
   512m ceiling, applied to cold Docker executor and warm pool.

5. **Queue depth limit**: DONE — `--max-depth` rejects new submissions
   when the pending queue is full, shedding load before overload.

6. **Federation HA**: Redis sentinel/cluster support, peer health
   checks before job dispatch, zombie claim reaping at scale.
   Currently single-Redis-node.

7. **Fuzzy verifier matching**: partial-credit scoring for near-miss
   answers. Currently binary pass/fail — a 99%-correct answer gets
   the same score as a 0%-correct one. Add a confidence-weighted
   score band (e.g. 0.7-1.0 = "likely correct, needs review").

### Tier 2 — Capability expansion (after Tier 1)

8. **AgentDB as authoritative read index**: promote from
   shadow-write to primary read path (`--agentdb-only` after
   `finalize-migration`). Currently local JSON is primary.

9. **RuvLLM backend**: wire the Rust inference engine as a
   first-class specialist transport (not just a stub). Needs
   `VIBE_RUVLLM=enabled` + cargo build + maturin.

10. **Web dashboard hardening**: WebSocket live updates, auth
   refresh, session management. Currently basic PubSub.

11. **New verifier types**: SQL verifier (execute against test DB),
   API contract verifier (OpenAPI schema validation), regex
   verifier (pattern matching with named groups).

12. **Memory promotion**: automatic trajectory store pruning +
    quality-weighted retrieval. Currently all verified trajectories
    are kept indefinitely.

### Tier 3 — Research / future

13. **SONA / self-optimizing runtime**: adaptive routing based on
    historical success rates per task type per specialist. Currently
    static routing rules.

14. **DPO/SFT export pipeline**: export verified trajectories as
    preference pairs for fine-tuning. Exporter exists
    (`tests/test_export_dpo.py`), needs end-to-end pipeline.

15. **Multi-model specialist pool**: route to different specialists
    based on task type (code specialist for code, math specialist
    for math). Currently single specialist + generalist.

16. **Wasmtime sandbox**: WASM-based sandbox as an alternative to
    Docker (lighter weight, no daemon). Fuel-based compute limits
    already tested (`tests/test_static_analysis.py::TestWasmtimeFuel`).

## Reintroduction order

Features must be layered back in one at a time with proper gates,
not stacked:

1. ~~Core CLI + local model~~ — DONE
2. ~~Exact cache~~ — DONE
3. ~~Hash similarity~~ — DONE
4. ~~Embedding vector store~~ — DONE (local + AgentDB abstraction)
5. ~~Logic verifier with Z3~~ — DONE
6. ~~Docker sandbox without network~~ — DONE
7. ~~Docker sandbox with enforced gateway~~ — DONE (validated by 10 hostile bypass tests in `tests/test_sandbox_bypass.py`; still experimental / not deployed at scale)
8. ~~Redis federation~~ — DONE (experimental)
9. ~~Web dashboard/PubSub~~ — DONE (experimental)
10. RuvLLM backend — Tier 2
11. Advanced learning/memory promotion — Tier 2
12. Telemetry dashboard — Tier 1
13. Adaptive compute limits — Tier 1
14. Circuit breaker — Tier 1
15. Fuzzy verifier matching — Tier 1

Do not skip this order. Each feature must pass its gate before the
next is started.

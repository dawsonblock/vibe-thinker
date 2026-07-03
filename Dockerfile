# =============================================================================
# vibe-thinker orchestrator — single multi-stage Dockerfile
# =============================================================================
# Base: python:3.12-slim. No GPU. Two build targets:
#
#   runtime (default): production orchestrator image (core deps only).
#     docker build -t vibe-thinker:latest .
#
#   dev: development/CI image (all test deps + tests + scripts).
#     docker build -t vibe-thinker-dev --target dev .
#     docker run --rm -e VIRTUAL_ENV=system vibe-thinker-dev bash scripts/test_core.sh
#
# Run (see docker-compose.yml):
#   docker compose --profile cpu up
#
# Hermetic notes:
#   - Base image pinned by digest (Docker resolves python:3.12-slim to a
#     specific sha256). For full reproducibility, pin the digest explicitly:
#       FROM python:3.12-slim@sha256:<digest>
#   - apt-get update + install + cleanup in a single RUN to minimize layer
#     size and avoid stale apt cache.
#   - pip install --no-cache-dir to avoid pip cache in the image.
#   - BuildKit cache mounts (optional, speed up rebuilds without affecting
#     hermeticity): --mount=type=cache,target=/var/cache/apt
#     --mount=type=cache,target=/root/.cache/pip
# =============================================================================

# ---------------------------------------------------------------------------
# Stage 1 — builder: install runtime deps into a venv we can copy cleanly.
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS builder

# Build deps for packages that compile from source (numpy, scikit-learn,
# sentence-transformers pulls torch transitively — we keep the slim image
# and rely on pre-built wheels where possible).
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Create a virtualenv so the final stage can copy just the installed packages.
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# Install runtime dependencies from the pinned requirements.txt.
# requirements.txt currently contains only the core runtime deps (aiohttp,
# python-dotenv). This is a CORE-ONLY image — optional subsystems (embeddings,
# web, federation, sandbox, logic, NLI) are NOT installed. The orchestrator
# fail-closes gracefully when any optional dep is missing. To get the full
# stack, extend requirements.txt or install extras in a derived image:
#   pip install -e ".[embeddings,web,federation,sandbox,logic,nli]"
WORKDIR /install
COPY requirements.txt .
RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

# ---------------------------------------------------------------------------
# Stage 2 — runtime: slim image with just the venv + app code.
# ---------------------------------------------------------------------------
FROM python:3.12-slim AS runtime

# Runtime deps for code verification sandboxing (Docker CLI to talk to the
# mounted docker socket) and for wget-based healthchecks in compose.
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends \
    docker.io \
    wget \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# Copy the virtualenv from the builder stage.
COPY --from=builder /opt/venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1

WORKDIR /app

# Copy the orchestrator's Python modules (the .py files at repo root) and the
# verifiers/ + sandbox/ + web/ subdirectories the orchestrator imports.
# .dockerignore excludes tests/, __pycache__, .git, *.gguf, and trajectory/
# memory JSON files so the image stays small.
COPY hybrid_orchestrator.py vibe_clr_async.py vibe_clr.py rfsn_cli.py \
     rfsn_job_queue.py federated_queue.py federation_server.py \
     persistent_cache.py bitemporal_log.py scoring.py math_solver.py \
     format_enforcer.py retrieval.py vector_store.py ruvllm_adapter.py \
     hardware_guardrail.py serialization.py signers.py web_security.py \
     vt_config.py vt_logging.py run_ui.py demo.py demo_v1.py \
     metrics.py tool_callbacks.py \
     pyproject.toml ./
COPY verifiers/ ./verifiers/
COPY sandbox/ ./sandbox/
COPY web/ ./web/

# Persistent data directory for the audit log + trajectory store + CLR cache.
# docker-compose mounts a named volume here; when running standalone, the
# container writes to /data so it survives via a bind mount.
RUN mkdir -p /data
VOLUME ["/data"]

# Run as a non-root user for defense-in-depth (the orchestrator never needs
# root). The `vibe` user owns /app (read-only code) and /data (audit log +
# trajectory store + CLR cache). The /opt/venv stays root-owned and
# world-readable/executable so vibe can run python without owning the venv.
# Docker-socket access for the code sandbox is granted at run time via the
# mounted /var/run/docker.sock; if your socket is group-restricted, add the
# vibe user to the host's docker group (the GID varies by host).
RUN useradd -m -u 1000 vibe && chown -R vibe:vibe /app /data
USER vibe

# Default env vars consumed by rfsn_cli.py (overridable at run time).
# These match the env-var precedence in build_argparser (CLI > env > default).
ENV VIBE_THINKER_URL=http://127.0.0.1:8080 \
    GENERALIST_URL=http://127.0.0.1:8081 \
    AGENTDB_URL=http://agentdb:8088 \
    RFSN_PROXY_EGRESS=sni-proxy:8888 \
    RFSN_AUDIT_LOG=/data/rfsn_jobs_bitemporal.jsonl \
    TRAJECTORY_STORE_PATH=/data/verified_trajectories.json \
    RFSN_MAX_CONCURRENT=2

# ENTRYPOINT is the orchestrator REPL. CMD is empty by default — rfsn_cli.py
# reads all flags from the VIBE_THINKER_* / RFSN_* env vars above, so no
# explicit args are needed. Override CMD to pass extra flags, e.g.
#   docker run vibe-thinker --max-concurrent 4 --no-clr
ENTRYPOINT ["python3", "rfsn_cli.py"]
CMD []

# ---------------------------------------------------------------------------
# Stage 3 — dev: extends runtime with test deps, tests, scripts, docs.
# Used by `make ci` and the compose dev profile.
# ---------------------------------------------------------------------------
FROM runtime AS dev

# Switch back to root for system installs, then back to non-root.
USER root

# Dev/CI system deps: git for version checks, curl for health probes,
# iptables/iproute2 for sandbox network tests.
RUN --mount=type=cache,target=/var/cache/apt,sharing=locked \
    --mount=type=cache,target=/var/lib/apt,sharing=locked \
    apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    curl \
    git \
    ca-certificates \
    iptables \
    iproute2 \
    && rm -rf /var/lib/apt/lists/*

# Copy test deps and install all extras (except models/nli/rust — too heavy).
COPY pyproject.toml requirements*.txt ./
COPY tests/ ./tests/
COPY scripts/ ./scripts/
COPY docs/ ./docs/
COPY *.md ./
COPY *.yml ./
COPY *.yaml ./
COPY .env.example ./
COPY demo*.py ./

RUN --mount=type=cache,target=/root/.cache/pip,sharing=locked \
    pip install --no-cache-dir --upgrade pip setuptools wheel \
    && pip install --no-cache-dir -e ".[dev,test,web,federation,sandbox,logic,embeddings]"

# Non-root user for safety (reuse the vibe user from runtime stage).
RUN chown -R vibe:vibe /app
USER vibe

ENV PYTHONPATH=/app
ENV VIBE_THINKER_LOG_LEVEL=INFO

# Reset the runtime ENTRYPOINT — the dev image runs shell commands, not
# the orchestrator REPL directly.
ENTRYPOINT []

# Default: start a shell (dev container). For CI, override CMD:
#   docker run --rm -e VIRTUAL_ENV=system vibe-thinker-dev bash scripts/test_core.sh
CMD ["bash"]

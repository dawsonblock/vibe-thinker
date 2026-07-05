# vibe-thinker Makefile — convenience targets for dev/test/release.
#
# These wrap the existing shell scripts so newcomers can run `make test`
# instead of remembering `bash scripts/test_core.sh`.

.PHONY: help install dev test test-core test-local test-all test-docker \
        test-federation test-embeddings test-compose gate-matrix \
        demo demo-logistics lint build release proof-bundle \
        clean docker-dev docker-up docker-down ci

help: ## Show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN {FS = ":.*?## "}; {printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'

install: ## Install core deps in current venv
	python -m pip install -e ".[dev,test]"

install-all: ## Install all optional deps (except models/nli/rust)
	python -m pip install -e ".[dev,test,web,federation,sandbox,logic,embeddings]"

dev: ## Start dev container stack (redis + sni-proxy + dev shell)
	docker compose --profile dev up -d redis sni-proxy
	docker compose --profile dev run --rm dev

test: test-core ## Run fast core gate (~280 tests, ~30s)

test-core: ## Fast core gate (self-contained venv)
	bash scripts/test_core.sh

test-local: ## Broad local gate (~1000+ tests, ~70s)
	bash scripts/test_local.sh

test-all: ## Full suite (needs all optional deps)
	bash scripts/test_all.sh

test-docker: ## Docker sandbox gate
	bash scripts/test_docker.sh

test-federation: ## Federation/web gate
	bash scripts/test_federation.sh

test-embeddings: ## Embeddings gate
	bash scripts/test_embeddings.sh

test-compose: ## Compose sidecar gate
	bash scripts/test_compose.sh

test-metrics: ## Runtime metrics tests
	python -m pytest tests/test_runtime_metrics.py -q

test-fuzz: ## Parser fuzz tests (Hypothesis)
	python -m pytest tests/test_fuzz_parsers.py -q --timeout=60

test-demo: ## Capstone logistics demo regression tests
	python -m pytest tests/test_demo_logistics.py -q

test-hygiene: ## Release ZIP hygiene tests
	python -m pytest tests/test_release_zip_hygiene.py -q

gate-matrix: ## Full gate matrix (all gates, skip on missing prereqs)
	bash scripts/test_gate_matrix.sh --keep-going

demo: ## Run the verified swarm demo
	python demo_verified_swarm.py --verbose --json-out gate_results/demo_verified_swarm.json

demo-logistics: ## Run the capstone logistics demo
	python demo_logistics.py --json-out gate_results/demo_logistics.json

lint: ## Run ruff linter
	ruff check .

build: ## Build wheel + sdist
	python -m build

release: ## Build clean release ZIP + self-test
	bash scripts/release_zip.sh

proof-bundle: ## Build proof bundle ZIP (includes gate_results/)
	bash scripts/release_zip.sh --proof-bundle

clean: ## Remove build artifacts
	rm -rf dist/ build/ *.egg-info __pycache__ .pytest_cache
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true

docker-dev: ## Build dev container image (multi-stage dev target)
	docker build -t vibe-thinker-dev --target dev .

docker-up: ## Start dev stack (redis + sni-proxy + dev container)
	docker compose --profile dev up -d

docker-down: ## Stop dev stack
	docker compose --profile dev down

ci: ## Build Docker image and run core tests inside it (hermetic CI gate)
	docker build -t vibe-thinker-ci --target dev .
	docker run --rm -e VIRTUAL_ENV=system -e PYTHONPATH=/app \
		vibe-thinker-ci bash scripts/test_core.sh

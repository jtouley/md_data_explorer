.PHONY: help check-sprawl check-sprawl-ci check-sprawl-update check-sprawl-accept-new check-clones check-clones-update done-check mutation-changed check-eval-tokens check-complexity check-eval-token-replay pr-size accept accept-fellow accept-sql-arms accept-load smoke-installed fetch-embedding-model check-data check-spdx check-lock-platforms audit-held-back golden mutation mutation-module mutation-results install install-dev install-pre-commit test test-serial test-unit test-unit-serial test-integration test-integration-serial test-cov test-cov-serial test-cov-term test-cov-term-serial test-cov-check test-cov-diff coverage-baseline coverage-report lint format type-check check check-serial clean run run-api validate ensure-venv diff test-analysis test-analysis-serial test-core test-core-serial test-contracts test-datasets test-datasets-serial test-e2e test-e2e-serial electron-npm-ready test-electron-e2e test-electron-e2e-native test-electron-quality test-loader test-loader-serial test-storage test-storage-serial test-ui test-ui-serial test-fast-serial test-performance test-performance-serial git-log-first git-log-rest git-log-export git-log-latest git-log-recent checkpoint-create checkpoint-resume sync-cursor-skills sync-cursor-skills-force cursor-packaged-skills benchmark-cursor-skills

# Default target
.DEFAULT_GOAL := help

# Variables
PYTHON := python3
UV := uv
PYTEST := $(UV) run pytest
PYTEST_ARGS ?=
RUFF := $(UV) run ruff
MYPY := $(UV) run mypy
PYTHON_RUN := $(UV) run python

# Check if virtual environment exists
ensure-venv:
	@if [ ! -d ".venv" ]; then \
		echo "$(YELLOW)⚠ Virtual environment not found. Run 'make install-dev' first.$(NC)"; \
		exit 1; \
	fi

# Source and test directories
SRC_DIR := src/clinical_analytics
TEST_DIR := tests
COV_DIR := htmlcov

# Colors for output
GREEN := \033[0;32m
YELLOW := \033[1;33m
RED := \033[0;31m
NC := \033[0m # No Color

help: ## Show this help message
	@echo "$(GREEN)Clinical Analytics Platform - Makefile Commands$(NC)"
	@echo ""
	@echo "$(YELLOW)Setup:$(NC)"
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  $(GREEN)%-20s$(NC) %s\n", $$1, $$2}'
	@echo ""
	@echo "$(YELLOW)Examples:$(NC)"
	@echo "  make install-dev    # Install all dependencies including dev tools"
	@echo "  make check          # Run all checks (lint, type-check, test)"
	@echo "  make test-cov       # Run tests with coverage report"
	@echo "  make test-core      # Run tests for core module only"
	@echo "  make run            # Start the FastAPI backend"
	@echo "  make test-ui PYTEST_ARGS='-k mytest -x'  # Extra pytest flags (optional)"
	@echo "  make test-electron-e2e  # Playwright (electron/); needs: cd electron && npm ci"
	@echo "  make test-electron-e2e-native  # Native Electron-binary E2E harness"
	@echo "  make test-electron-quality  # Electron unit coverage + Playwright E2E"

install: ## Install production dependencies
	@echo "$(GREEN)Installing production dependencies...$(NC)"
	$(UV) sync --no-dev --no-group dev
	@# --no-sync: a plain `uv run` syncs first and would put the dev group back.
	$(UV) run --no-sync python scripts/fetch_embedding_model.py

install-dev: ## Install all dependencies including dev tools
	@echo "$(GREEN)Installing development dependencies...$(NC)"
	@echo "$(YELLOW)This will install:$(NC)"
	@echo "  • Dev tools: ruff, mypy, pytest, pytest-cov (from optional-dependencies)"
	@echo "  • Docs tools: mkdocs and related packages (from dependency-groups)"
	$(UV) sync --extra dev --group dev
	$(PYTHON_RUN) scripts/fetch_embedding_model.py

install-pre-commit: ensure-venv ## Install the pre-commit and pre-push hooks (run after install-dev)
	@echo "$(GREEN)Installing pre-commit hooks...$(NC)"
	@# pre-commit is a dev dependency (a uv venv has no pip). The config's default_install_hook_types
	@# installs both the pre-commit and the pre-push hook.
	$(PYTHON_RUN) -m pre_commit install
	@echo "$(GREEN)✓ Pre-commit and pre-push hooks installed$(NC)"
	@echo "$(YELLOW)Note: commit hooks run on git commit; git push runs make check-fast and make test-fast$(NC)"
	@echo "$(YELLOW)Run 'pre-commit run --all-files' to check all files now$(NC)"

test: ensure-venv ## Run all tests in parallel (default)
	@echo "$(GREEN)Running all tests in parallel...$(NC)"
	$(PYTEST) $(TEST_DIR) -v -n auto -m "not serial" $(PYTEST_ARGS)

test-serial: ensure-venv ## Run all tests serially (for debugging or deterministic results)
	@echo "$(GREEN)Running all tests serially...$(NC)"
	$(PYTEST) $(TEST_DIR) -v $(PYTEST_ARGS)

test-unit: ## Run unit tests only in parallel (default)
	@echo "$(GREEN)Running unit tests in parallel...$(NC)"
	$(PYTEST) $(TEST_DIR) -v -m "not integration and not serial" -n auto $(PYTEST_ARGS)

test-unit-serial: ## Run unit tests serially (for debugging)
	@echo "$(GREEN)Running unit tests serially...$(NC)"
	$(PYTEST) $(TEST_DIR) -v -m "not integration" $(PYTEST_ARGS)

test-integration: ## Run integration tests in parallel (default)
	@echo "$(GREEN)Running integration tests in parallel...$(NC)"
	$(PYTEST) $(TEST_DIR) -v -m "integration and not serial" -n auto $(PYTEST_ARGS)

test-integration-serial: ## Run integration tests serially (for debugging)
	@echo "$(GREEN)Running integration tests serially...$(NC)"
	$(PYTEST) $(TEST_DIR) -v -m "integration" $(PYTEST_ARGS)

test-fast: ## Run fast tests (skip slow tests) in parallel (default)
	@echo "$(GREEN)Running fast tests in parallel...$(NC)"
	$(PYTEST) $(TEST_DIR) -v -m "not slow and not serial" -n auto $(PYTEST_ARGS)

test-fast-serial: ## Run fast tests serially (for debugging)
	@echo "$(GREEN)Running fast tests serially...$(NC)"
	$(PYTEST) $(TEST_DIR) -v -m "not slow" $(PYTEST_ARGS)

# Module-specific test commands (parallel by default)
test-analysis: ensure-venv ## Run analysis module tests in parallel (default)
	@echo "$(GREEN)Running analysis module tests in parallel...$(NC)"
	$(PYTEST) $(TEST_DIR)/analysis -v -n auto -m "not serial" $(PYTEST_ARGS)

test-analysis-serial: ensure-venv ## Run analysis module tests serially (for debugging)
	@echo "$(GREEN)Running analysis module tests serially...$(NC)"
	$(PYTEST) $(TEST_DIR)/analysis -v $(PYTEST_ARGS)

test-core: ensure-venv ## Run core module tests in parallel (default)
	@echo "$(GREEN)Running core module tests in parallel...$(NC)"
	$(PYTEST) $(TEST_DIR)/core -v -n auto -m "not serial" $(PYTEST_ARGS)

test-core-serial: ensure-venv ## Run core module tests serially (for debugging)
	@echo "$(GREEN)Running core module tests serially...$(NC)"
	$(PYTEST) $(TEST_DIR)/core -v $(PYTEST_ARGS)

test-contracts: ensure-venv ## Run data-contract and data-quality tests in parallel (default)
	@echo "$(GREEN)Running contracts module tests in parallel...$(NC)"
	$(PYTEST) $(TEST_DIR)/contracts -v -n auto -m "not serial" $(PYTEST_ARGS)

test-datasets: ensure-venv ## Run datasets module tests in parallel (default)
	@echo "$(GREEN)Running datasets module tests in parallel...$(NC)"
	$(PYTEST) $(TEST_DIR)/datasets -v -n auto -m "not serial" $(PYTEST_ARGS)

test-datasets-serial: ensure-venv ## Run datasets module tests serially (for debugging)
	@echo "$(GREEN)Running datasets module tests serially...$(NC)"
	$(PYTEST) $(TEST_DIR)/datasets -v $(PYTEST_ARGS)

test-e2e: ensure-venv ## Run end-to-end tests in parallel (default)
	@echo "$(GREEN)Running end-to-end tests in parallel...$(NC)"
	$(PYTEST) $(TEST_DIR)/e2e -v -n auto -m "not serial" $(PYTEST_ARGS)

test-e2e-serial: ensure-venv ## Run end-to-end tests serially (for debugging)
	@echo "$(GREEN)Running end-to-end tests serially...$(NC)"
	$(PYTEST) $(TEST_DIR)/e2e -v $(PYTEST_ARGS)

electron-npm-ready:
	@if [ ! -f electron/package.json ]; then \
		echo "$(RED)electron/package.json not found$(NC)"; \
		exit 1; \
	fi
	@if [ ! -d electron/node_modules ]; then \
		echo "$(YELLOW)electron/node_modules missing. Run: cd electron && npm ci$(NC)"; \
		exit 1; \
	fi

test-electron-e2e: electron-npm-ready ## Playwright against Electron Vite renderer (Chromium); not the full Electron binary
	@echo "$(GREEN)Running Electron renderer Playwright suite...$(NC)"
	cd electron && npm run test:e2e

test-electron-e2e-native: electron-npm-ready ## Playwright against native Electron binary via CDP harness
	@echo "$(GREEN)Running native Electron-binary Playwright suite...$(NC)"
	cd electron && npm run test:e2e:native

test-electron-quality: electron-npm-ready ## Electron quality gate: Vitest coverage threshold + Playwright E2E
	@echo "$(GREEN)Running Electron JS quality gate (coverage + Chromium + native Electron E2E)...$(NC)"
	cd electron && npm run test:quality

test-loader: ensure-venv ## Run loader module tests in parallel (default)
	@echo "$(GREEN)Running loader module tests in parallel...$(NC)"
	$(PYTEST) $(TEST_DIR)/loader -v -n auto -m "not serial" $(PYTEST_ARGS)

test-loader-serial: ensure-venv ## Run loader module tests serially (for debugging)
	@echo "$(GREEN)Running loader module tests serially...$(NC)"
	$(PYTEST) $(TEST_DIR)/loader -v $(PYTEST_ARGS)

test-storage: ensure-venv ## Run storage module tests in parallel (default)
	@echo "$(GREEN)Running storage module tests in parallel...$(NC)"
	$(PYTEST) $(TEST_DIR)/storage -v -n auto -m "not serial" $(PYTEST_ARGS)

test-storage-serial: ensure-venv ## Run storage module tests serially (for debugging)
	@echo "$(GREEN)Running storage module tests serially...$(NC)"
	$(PYTEST) $(TEST_DIR)/storage -v $(PYTEST_ARGS)

test-ui: ensure-venv ## Run UI module tests in parallel (default)
	@echo "$(GREEN)Running UI module tests in parallel...$(NC)"
	$(PYTEST) $(TEST_DIR)/ui -v -n auto -m "not serial" $(PYTEST_ARGS)

test-ui-serial: ensure-venv ## Run UI module tests serially (for debugging)
	@echo "$(GREEN)Running UI module tests serially...$(NC)"
	$(PYTEST) $(TEST_DIR)/ui -v $(PYTEST_ARGS)

test-api: ensure-venv ## Run all API tests (unit + integration)
	@echo "$(GREEN)Running all API tests...$(NC)"
	$(PYTEST) $(TEST_DIR)/api -v --tb=short $(PYTEST_ARGS)

fetch-embedding-model: ensure-venv ## Build step: fetch the pinned ONNX embedding model (SHA-256 checked) into the package
	@echo "$(GREEN)Fetching embedding model...$(NC)"
	$(PYTHON_RUN) scripts/fetch_embedding_model.py

# Acceptance run on a public dataset (see src/clinical_analytics/eval/corpus/run.py). Fetches the
# checked upload ZIP into $$MDDE_BENCH_CACHE (default ~/.cache/mdde-bench), starts a fresh API
# with a temp data home, asks tests/eval/corpus/questions/$(DATASET).yaml and prints the grades.
# CI gates it: ACCEPT_ARGS="--fail-on WRONG,LEAK,ERROR --baseline tests/eval/corpus/baselines/covid_ms.none.json".
DATASET ?= covid_ms
MODEL ?= none
OLLAMA_BASE_URL ?= http://127.0.0.1:11434
ACCEPT_TIMEOUT ?= 600
ACCEPT_ARGS ?=
# One local-model user at a time (scripts/model_lock.py). Measurement commands queue with --wait;
# runs with MODEL=none use no model and skip the lock.
MODEL_LOCK_WAIT := $(PYTHON_RUN) scripts/model_lock.py --wait --
MODEL_LOCK_FOR = $(if $(filter none,$(1)),,$(MODEL_LOCK_WAIT))
accept: ensure-venv fetch-embedding-model ## Acceptance run: make accept DATASET=covid_ms MODEL=none|<ollama model> [OLLAMA_BASE_URL=...] [ACCEPT_ARGS="--llm-timeout 300"]
	@echo "$(GREEN)Acceptance run: $(DATASET), MODEL=$(MODEL)...$(NC)"
	$(call MODEL_LOCK_FOR,$(MODEL)) $(PYTHON_RUN) -m clinical_analytics.eval.corpus.run --dataset $(DATASET) --model $(MODEL) \
		--ollama-base-url $(OLLAMA_BASE_URL) --timeout $(ACCEPT_TIMEOUT) $(ACCEPT_ARGS)

# The ID fellows' case studies 1-4 as acceptance scenarios, on a synthetic hospital (generated from
# a seed, never downloaded; see eval/corpus/scenario.py and eval/corpus/synthetic_hospital.py).
# Each dataset is run on its own; every one runs even when an earlier one fails its gate.
FELLOW_DATASETS ?= fellow_cdiff fellow_hepb fellow_pneumonia fellow_measles
accept-fellow: ensure-venv fetch-embedding-model ## Fellow case-study scenarios through the app: make accept-fellow MODEL=none|<ollama model> [ACCEPT_ARGS=...]
	@echo "$(GREEN)Fellow scenarios: $(FELLOW_DATASETS), MODEL=$(MODEL)...$(NC)"
	@status=0; for dataset in $(FELLOW_DATASETS); do \
		$(call MODEL_LOCK_FOR,$(MODEL)) $(PYTHON_RUN) -m clinical_analytics.eval.corpus.run --dataset $$dataset --model $(MODEL) \
			--ollama-base-url $(OLLAMA_BASE_URL) --timeout $(ACCEPT_TIMEOUT) $(ACCEPT_ARGS) || status=$$?; \
	done; exit $$status

# Comparison arms (eval/corpus/sql_arm.py): the same questions answered by a model writing SQL,
# through the app's governed SQL path and through a raw SQL tool with no governance, next to the
# app as-is, all graded identically. On demand only: never in CI on pull requests.
# ARM_MODEL is any model the Ollama-compatible server at OLLAMA_BASE_URL (loopback only) serves.
ARM_MODEL ?= llama3.2:3b
ARM_MODES ?= app,governed,raw
ARM_DATASETS ?= $(FELLOW_DATASETS)
accept-sql-arms: ensure-venv fetch-embedding-model ## App vs model+governed SQL vs model+raw SQL: make accept-sql-arms ARM_MODEL=<model> [ARM_MODES=app,governed,raw] [ARM_DATASETS=...] [ARM_ARGS=...]
	@echo "$(GREEN)SQL arms ($(ARM_MODES)): $(ARM_DATASETS), ARM_MODEL=$(ARM_MODEL)...$(NC)"
	$(MODEL_LOCK_WAIT) $(PYTHON_RUN) -m clinical_analytics.eval.corpus.sql_arm $(foreach dataset,$(ARM_DATASETS),--dataset $(dataset)) \
		--model $(ARM_MODEL) --mode $(ARM_MODES) --ollama-base-url $(OLLAMA_BASE_URL) $(ARM_ARGS)

# CI upload check: upload each dataset into a fresh app and check status, rows and columns against
# corpus.yaml (no questions asked). List only datasets whose formats load on this branch; adding
# one is this one line.
ACCEPT_LOAD_DATASETS ?= covid_ms
accept-load: ensure-venv fetch-embedding-model ## Upload check: upload each corpus dataset to a fresh app; check rows/columns/status [ACCEPT_LOAD_DATASETS="covid_ms ..."]
	@echo "$(GREEN)Corpus upload check: $(ACCEPT_LOAD_DATASETS)...$(NC)"
	$(PYTHON_RUN) -m clinical_analytics.eval.corpus.run --load-only \
		$(foreach dataset,$(ACCEPT_LOAD_DATASETS),--dataset $(dataset)) $(ACCEPT_ARGS)

smoke-installed: ensure-venv fetch-embedding-model ## Default `uv build` (sdist, then wheel), install the wheel outside the repo and drive the API offline (slow)
	@echo "$(GREEN)Running installed-wheel smoke test...$(NC)"
	$(PYTEST) $(TEST_DIR)/install_smoke -v --tb=short -m "slow" $(PYTEST_ARGS)

test-api-integration: ensure-venv ## Run API integration tests (with real server)
	@echo "$(GREEN)Running API integration tests...$(NC)"
	$(PYTEST) $(TEST_DIR)/api/integration -v --tb=short -m integration $(PYTEST_ARGS)

test-performance: ensure-venv ## Run tests with performance tracking in parallel (default)
	@echo "$(GREEN)Running tests with performance tracking in parallel...$(NC)"
	$(PYTEST) $(TEST_DIR) -v --track-performance -n auto -m "not serial" $(PYTEST_ARGS)

test-performance-serial: ensure-venv ## Run tests with performance tracking serially (for baseline/deterministic results)
	@echo "$(GREEN)Running tests with performance tracking serially...$(NC)"
	$(PYTEST) $(TEST_DIR) -v --track-performance $(PYTEST_ARGS)

performance-report: ## Generate performance report
	@echo "$(GREEN)Generating performance report...$(NC)"
	$(PYTHON_RUN) scripts/generate_performance_report.py --format markdown

performance-update-docs: ## Update PERFORMANCE.md with current benchmarks
	@echo "$(GREEN)Updating PERFORMANCE.md...$(NC)"
	$(PYTHON_RUN) scripts/generate_performance_report.py --update-docs

performance-baseline: ## Create or update performance baseline
	@echo "$(GREEN)Creating performance baseline...$(NC)"
	@if [ ! -f tests/.performance_data.json ]; then \
		echo "$(RED)Error: No performance data found. Run 'make test-performance' first.$(NC)"; \
		exit 1; \
	fi
	$(PYTHON_RUN) scripts/generate_performance_report.py --create-baseline

performance-regression: ensure-venv ## Run performance regression tests
	@echo "$(GREEN)Running performance regression tests...$(NC)"
	$(PYTEST) tests/test_performance_regression.py -v $(PYTEST_ARGS)

test-cov: ## Run tests with coverage report in parallel (default)
	@echo "$(GREEN)Running tests with coverage in parallel...$(NC)"
	$(PYTEST) $(TEST_DIR) --cov=$(SRC_DIR) --cov-report=html --cov-report=term-missing -n auto -m "not serial" $(PYTEST_ARGS)
	@echo "$(GREEN)Coverage report generated in $(COV_DIR)/index.html$(NC)"

test-cov-serial: ## Run tests with coverage report serially (for deterministic coverage)
	@echo "$(GREEN)Running tests with coverage serially...$(NC)"
	$(PYTEST) $(TEST_DIR) --cov=$(SRC_DIR) --cov-report=html --cov-report=term-missing $(PYTEST_ARGS)
	@echo "$(GREEN)Coverage report generated in $(COV_DIR)/index.html$(NC)"

test-cov-term: ensure-venv ## Run tests with terminal coverage only in parallel (default)
	@echo "$(GREEN)Running tests with terminal coverage in parallel...$(NC)"
	$(PYTEST) $(TEST_DIR) --cov=$(SRC_DIR) --cov-report=term-missing -n auto -m "not serial" $(PYTEST_ARGS)

test-cov-term-serial: ensure-venv ## Run tests with terminal coverage serially (for deterministic coverage)
	@echo "$(GREEN)Running tests with terminal coverage serially...$(NC)"
	$(PYTEST) $(TEST_DIR) --cov=$(SRC_DIR) --cov-report=term-missing $(PYTEST_ARGS)

# Coverage enforcement commands (NEW)
test-cov-check: ensure-venv ## Run tests with coverage enforcement (67% minimum, target 95%)
	@echo "$(GREEN)Running tests with coverage enforcement (67% minimum)...$(NC)"
	$(PYTEST) $(TEST_DIR) --cov=$(SRC_DIR) --cov-report=term-missing --cov-fail-under=67 -n auto -m "not serial" $(PYTEST_ARGS)

test-cov-diff: ensure-venv ## Check coverage diff against baseline
	@echo "$(GREEN)Checking coverage against baseline...$(NC)"
	$(PYTEST) $(TEST_DIR) --cov=$(SRC_DIR) --cov-report=json:coverage.json -n auto -m "not serial" $(PYTEST_ARGS)
	@$(PYTHON_RUN) scripts/check_coverage_regression.py

coverage-baseline: ensure-venv ## Generate coverage baseline
	@echo "$(GREEN)Generating coverage baseline...$(NC)"
	$(PYTEST) $(TEST_DIR) --cov=$(SRC_DIR) --cov-report=json:coverage.json -n auto -m "not serial" $(PYTEST_ARGS)
	@cp coverage.json tests/.coverage_baseline.json
	@echo "$(GREEN)✓ Baseline saved to tests/.coverage_baseline.json$(NC)"

coverage-report: ensure-venv ## Generate detailed coverage HTML report
	@echo "$(GREEN)Generating coverage report...$(NC)"
	$(PYTEST) $(TEST_DIR) --cov=$(SRC_DIR) --cov-report=html --cov-report=term-missing -n auto $(PYTEST_ARGS)
	@echo "$(GREEN)Coverage report generated in $(COV_DIR)/index.html$(NC)"

# repo_context_mcp is not in this branch. Lint it only when the directory is present.
RUFF_PATHS := $(SRC_DIR) $(TEST_DIR)
ifneq ($(wildcard repo_context_mcp/.),)
RUFF_PATHS += repo_context_mcp
endif

lint: ensure-venv ## Run ruff linter
	@echo "$(GREEN)Running ruff linter...$(NC)"
	$(RUFF) check $(RUFF_PATHS)

lint-fix: ## Run ruff linter and auto-fix issues
	@echo "$(GREEN)Running ruff linter with auto-fix...$(NC)"
	$(RUFF) check --fix $(RUFF_PATHS)

format: ensure-venv ## Format code with ruff
	@echo "$(GREEN)Formatting code with ruff...$(NC)"
	$(RUFF) format $(RUFF_PATHS)

format-check: ## Check code formatting without making changes
	@echo "$(GREEN)Checking code formatting...$(NC)"
	$(RUFF) format --check $(RUFF_PATHS)

pre-commit-check: ensure-venv ## Run pre-commit checks (test fixture enforcement)
	@echo "$(GREEN)Running pre-commit checks...$(NC)"
	@$(PYTHON_RUN) scripts/check_test_fixtures.py $$(find $(TEST_DIR) -name "test_*.py" -type f) || (echo "$(RED)❌ Pre-commit checks failed$(NC)" && exit 1)
	@echo "$(GREEN)✓ Pre-commit checks passed$(NC)"

type-check: ensure-venv ## Run mypy on all of src (locked mypy; pre-commit pins the same rev but checks staged files only)
	@echo "$(GREEN)Running mypy type checker...$(NC)"
	$(MYPY) --ignore-missing-imports $(SRC_DIR)

type-check-strict: ## Run mypy in strict mode
	@echo "$(GREEN)Running mypy in strict mode...$(NC)"
	$(MYPY) --strict $(SRC_DIR)

check: ## Run all checks (lint, format-check, type-check, test) - tests run in parallel
	@echo "$(GREEN)Running all checks...$(NC)"
	@echo ""
	@echo "$(YELLOW)1. Linting...$(NC)"
	@$(MAKE) lint || (echo "$(RED)❌ Linting failed$(NC)" && exit 1)
	@echo ""
	@echo "$(YELLOW)2. Format check...$(NC)"
	@$(MAKE) format-check || (echo "$(RED)❌ Format check failed$(NC)" && exit 1)
	@echo ""
	@echo "$(YELLOW)3. Type checking...$(NC)"
	@$(MAKE) type-check || (echo "$(RED)❌ Type checking failed$(NC)" && exit 1)
	@echo ""
	@echo "$(YELLOW)4. Running tests (parallel)...$(NC)"
	@$(MAKE) test || (echo "$(RED)❌ Tests failed$(NC)" && exit 1)
	@echo ""
	@echo "$(GREEN)✅ All checks passed!$(NC)"

check-serial: ## Run all checks serially (for deterministic results)
	@echo "$(GREEN)Running all checks serially...$(NC)"
	@echo ""
	@echo "$(YELLOW)1. Linting...$(NC)"
	@$(MAKE) lint || (echo "$(RED)❌ Linting failed$(NC)" && exit 1)
	@echo ""
	@echo "$(YELLOW)2. Format check...$(NC)"
	@$(MAKE) format-check || (echo "$(RED)❌ Format check failed$(NC)" && exit 1)
	@echo ""
	@echo "$(YELLOW)3. Type checking...$(NC)"
	@$(MAKE) type-check || (echo "$(RED)❌ Type checking failed$(NC)" && exit 1)
	@echo ""
	@echo "$(YELLOW)4. Running tests (serial)...$(NC)"
	@$(MAKE) test-serial || (echo "$(RED)❌ Tests failed$(NC)" && exit 1)
	@echo ""
	@echo "$(GREEN)✅ All checks passed!$(NC)"

# Mutation testing (mutmut). Resumable: re-running continues where the last run stopped.
# Full run mutates all of src/clinical_analytics (~29k mutants); expect hours. Use mutation-module to scope.
MUTATION_JOBS ?= $(shell nproc 2>/dev/null || echo 4)
# mutmut forks workers after polars/numpy/torch start thread pools; multi-threaded native libs deadlock
# after fork(), so pin them to one thread. HF offline: tests needing model downloads skip instead of retrying.
MUTATION_ENV := POLARS_MAX_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1

mutation: ensure-venv ## Run mutation testing over all of src (long-running, resumable)
	@echo "$(GREEN)Running mutation testing ($(MUTATION_JOBS) workers)...$(NC)"
	$(MUTATION_ENV) $(UV) run mutmut run --max-children $(MUTATION_JOBS)

# FUNCS scopes a long module to some of its functions, by mutmut's mangled names (x_name for a
# function, xǁClassǁmethod for a method): make mutation-module MODULE=... FUNCS="x_a x__b"
# `mutation_changed.py run-args` adds a glob per function that picks its tests for mutmut's clean run.
mutation-module: ensure-venv ## Mutation test one module: make mutation-module MODULE=clinical_analytics.core.schema
	@if [ -z "$(MODULE)" ]; then echo "$(RED)MODULE is required$(NC)"; exit 1; fi
	@set -f; args=$$($(PYTHON_RUN) scripts/mutation_changed.py run-args \
		$(if $(FUNCS),$(foreach f,$(FUNCS),'$(MODULE).$(f)__mutmut_*'),'$(MODULE).*')) || exit 2; \
	echo "mutmut run" $$args; \
	$(MUTATION_ENV) $(UV) run mutmut run --max-children $(MUTATION_JOBS) $$args

mutation-results: ensure-venv ## Summarise surviving mutants from the last mutation run
	$(UV) run mutmut results

# Mutants of the src functions this branch added or changed against MUTATION_BASE (from the diff
# hunks; the same MODULE.<mangled>__mutmut_* patterns mutation-module's FUNCS= builds), then a
# summary that fails on any survivor (scripts/mutation_changed.py). A whole-module
# run takes days; MUTATION_SCOPE=modules restores it. The first run in a checkout also runs the fast
# suite once to map tests to functions; later runs reuse mutants/. `run-args` adds a test-selection
# glob per function (without one, mutmut's clean run is all of tests/). mutmut exits non-zero when
# no mutant matches any pattern, so its exit code and output go to the summary, which judges them.
MUTATION_BASE ?= origin/main
MUTATION_SCOPE ?= functions
mutation-changed: ensure-venv ## Mutation test only the src functions changed against origin/main; fails on survivors [MUTATION_BASE=... MUTATION_SCOPE=functions|modules]
	@set -f; case "$(MUTATION_SCOPE)" in functions) scope= ;; modules) scope=--whole-modules ;; \
		*) echo "$(RED)MUTATION_SCOPE must be functions or modules$(NC)"; exit 2 ;; esac; \
	patterns=$$($(PYTHON_RUN) scripts/mutation_changed.py patterns --base $(MUTATION_BASE) $$scope) || exit 2; \
	if [ -z "$$patterns" ]; then \
		echo "mutation-changed: SKIP: no mutable src function changed against $(MUTATION_BASE)"; exit 0; fi; \
	args=$$($(PYTHON_RUN) scripts/mutation_changed.py run-args $$patterns) || exit 2; \
	echo "$(GREEN)Mutating changed $(MUTATION_SCOPE) ($(MUTATION_JOBS) workers):$(NC) "$$patterns; \
	log=$$(mktemp) && rcfile=$$(mktemp) || exit 2; \
	{ $(MUTATION_ENV) $(UV) run mutmut run --max-children $(MUTATION_JOBS) $$args 2>&1; echo $$? >"$$rcfile"; } \
		| tee "$$log"; \
	rc=$$(cat "$$rcfile"); \
	$(UV) run mutmut results --all true | $(PYTHON_RUN) scripts/mutation_changed.py summary \
		--run-exit-code $$rc --run-log "$$log" $$patterns; \
	status=$$?; rm -f "$$log" "$$rcfile"; exit $$status


check-data: ensure-venv ## Fail if git tracks data files (patient data must stay out of the repo)
	$(PYTHON_RUN) scripts/check_no_data_files.py

check-push-tree: ensure-venv ## Fail unless the working tree is the commit being pushed (pre-push gate; no staged or untracked files)
	@$(PYTHON_RUN) scripts/check_push_tree.py

check-spdx: ensure-venv ## Fail if a src/**/*.py or electron/src/**/*.js file lacks an SPDX-License-Identifier line
	$(PYTHON_RUN) scripts/check_spdx_headers.py

# The macOS 13 floor (docs/development/packaging.md): every locked onnxruntime 1.23.x must ship these.
ONNXRUNTIME_MACOS_WHEELS := $(foreach py,311 312 313,$(foreach arch,arm64 x86_64,cp$(py)-cp$(py)-macosx_13_0_$(arch)))

check-lock-platforms: ## Fail if the locked onnxruntime lacks a macOS 13 arm64/x86_64 wheel for cp311-cp313 (offline)
	@versions=$$(grep -A1 -x 'name = "onnxruntime"' uv.lock | sed -n 's/^version = "\(.*\)"$$/\1/p'); \
	if [ "$$(printf '%s\n' "$$versions" | grep -c .)" -ne 1 ]; then \
		echo "$(RED)uv.lock: expected exactly one onnxruntime version, got: '$$versions'$(NC)"; exit 1; fi; \
	for tag in $(ONNXRUNTIME_MACOS_WHEELS); do \
		grep -qF "onnxruntime-$$versions-$$tag.whl" uv.lock || { \
			echo "$(RED)uv.lock: onnxruntime $$versions has no $$tag wheel; see docs/development/packaging.md$(NC)"; exit 1; }; \
	done; \
	echo "$(GREEN)onnxruntime $$versions: macOS 13 arm64 + x86_64 wheels locked for cp311-cp313$(NC)"

# Packages held below a release (pyproject.toml ceilings, .github/dependabot.yml ignore rules), so
# Dependabot security PRs cannot move them past it. pip-audit checks their locked versions instead.
# Markers are stripped: pip-audit would skip a line whose marker is false on this machine.
HELD_BACK_DEPS_RE := ^(onnxruntime|pandas)==
HELD_BACK_DEPS_COUNT := 2
PIP_AUDIT_VERSION := 2.10.1

audit-held-back: ## pip-audit the locked onnxruntime and pandas (held back from Dependabot); needs network
	@reqs=$$($(UV) export --frozen --all-extras --all-groups --no-hashes --no-emit-project --no-header --no-annotate \
		| grep -E '$(HELD_BACK_DEPS_RE)' | sed 's/ *;.*$$//'); \
	if [ "$$(printf '%s\n' "$$reqs" | grep -c .)" -ne $(HELD_BACK_DEPS_COUNT) ]; then \
		echo "$(RED)expected $(HELD_BACK_DEPS_COUNT) locked pins matching $(HELD_BACK_DEPS_RE), got: '$$reqs'$(NC)"; exit 1; fi; \
	printf '%s\n' "$$reqs"; \
	printf '%s\n' "$$reqs" | $(UV) tool run --from pip-audit==$(PIP_AUDIT_VERSION) \
		pip-audit --no-deps --disable-pip --progress-spinner off -r /dev/stdin

GOLDEN_TESTS := tests/scripts/test_make_synthetic_data.py tests/scripts/test_check_no_data_files.py tests/analysis/test_golden_statistics.py tests/eval/test_golden_questions.py \
	tests/eval/test_golden_headless.py tests/eval/test_hard_questions.py tests/eval/test_adversarial_probes.py \
	tests/eval/test_reviewer_probes.py tests/eval/test_reverse_accounting.py \
	tests/eval/test_presented_answers.py tests/eval/test_over_holding_probes.py tests/eval/test_negation_probes.py \
	tests/eval/test_question_path_equivalence.py tests/eval/test_question_path_concurrency.py

golden: ensure-venv ## Synthetic golden kit: regenerate in a temp dir, diff against committed fixtures, run golden + data-guard tests
	@echo "$(GREEN)Checking the synthetic kit against scripts/make_synthetic_data.py...$(NC)"
	$(PYTHON_RUN) scripts/make_synthetic_data.py --check
	@echo "$(GREEN)Running golden statistics and golden question tests (slow ones included)...$(NC)"
	$(PYTEST) $(GOLDEN_TESTS) -v -n auto $(PYTEST_ARGS)

# Evaluation identifiers must not leak into the repo: added lines are hashed against
# config/eval_token_hashes.txt (scripts/check_eval_tokens.py). Needs the base ref (git fetch origin main).
EVAL_TOKEN_BASE ?= origin/main
# The complexipy hook compares with the merge base of HEAD and COMPLEXITY_BASE (a base with none fails). Passed here
# so done-check's base reaches it, as it does the other base-relative steps (scripts/done_check.py, BASE_VARS).
COMPLEXITY_BASE ?= origin/main
check-complexity: ensure-venv ## Fail if a function new or worsened since the merge base with origin/main scores over 15 (complexipy) [COMPLEXITY_BASE=...]
	COMPLEXITY_BASE=$(COMPLEXITY_BASE) $(UV) run pre-commit run complexipy --all-files

check-eval-tokens: ensure-venv ## Fail if lines added since origin/main name a protected evaluation token [EVAL_TOKEN_BASE=...]
	$(PYTHON_RUN) scripts/check_eval_tokens.py --base $(EVAL_TOKEN_BASE)

# Replays the last 12 commits of main through the real hash list; each must pass. Needs full history,
# so it runs in the CI quality job (fetch-depth 0); tests-fast skips it on a shallow checkout.
check-eval-token-replay: ensure-venv ## Replay recent main commits through the eval-token list; none may match
	EVAL_TOKEN_REPLAY_REQUIRE_HISTORY=1 $(PYTEST) tests/scripts/test_check_eval_tokens.py -k replayRecentMainCommits -v $(PYTEST_ARGS)

PR_SIZE_BASE ?= origin/main
pr-size: ensure-venv ## Added non-test lines against origin/main: warn above 1500, fail above 3000 [PR_SIZE_BASE=...]
	@$(PYTHON_RUN) scripts/check_pr_size.py --base $(PR_SIZE_BASE)

# One base for every step: done_check.py passes MUTATION_BASE, PR_SIZE_BASE and EVAL_TOKEN_BASE to each.
done-check: ensure-venv ## Definition of done: check-fast, test-fast, mutation-changed, pr-size; prints a summary for the PR body [MUTATION_BASE=...]
	@$(PYTHON_RUN) scripts/done_check.py --make "$(MAKE)" --base $(MUTATION_BASE)

# Sprawl ratchet (scripts/check_sprawl.py, [tool.check_sprawl]): existing findings are listed in
# .sprawl-baseline.json; a new one fails, and so does a fixed one still listed (run check-sprawl-update).
# The baseline also holds a digest of [tool.check_sprawl], [tool.vulture] and .jscpd.json: changing them
# fails until check-sprawl-accept-new records it. Only check-sprawl-accept-new ever adds debt.
check-sprawl: ensure-venv ## Fail on new test-to-test imports or duplicate fixture names (AST only, about 2 s)
	@$(PYTHON_RUN) scripts/check_sprawl.py

check-sprawl-ci: ensure-venv ## check-sprawl plus dead code (vulture) and dead fixtures (pytest --dead-fixtures), about 15 s
	@$(PYTHON_RUN) scripts/check_sprawl.py --ci

check-sprawl-update: ensure-venv ## Drop fixed findings from .sprawl-baseline.json (never adds one)
	@$(PYTHON_RUN) scripts/check_sprawl.py --update

check-sprawl-accept-new: ensure-venv ## Add new findings to .sprawl-baseline.json and record the settings digest (prints NEW DEBT ACCEPTED per key)
	@$(PYTHON_RUN) scripts/check_sprawl.py --accept-new

# Clones are a ratchet too: .jscpd-baseline.json holds the fingerprints of the clones that exist; a new one fails.
# jscpd only fails on new clones; scripts/check_jscpd_baseline.py fails on a fixed clone still listed, so it only shrinks.
check-clones: ensure-venv ## Fail on copy-pasted code not in .jscpd-baseline.json, or a fixed clone still in it (jscpd, .jscpd.json; needs Node)
	npx -y jscpd@5.4.4 --baseline .jscpd-baseline.json --fail-on-new-clones --new-only
	@$(PYTHON_RUN) scripts/check_jscpd_baseline.py

check-clones-update: ## Rewrite .jscpd-baseline.json from the current tree (after removing clones)
	npx -y jscpd@5.4.4 --baseline .jscpd-baseline.json --update-baseline

check-fast: ## Run fast code quality checks (lint, format-check, tracked-data guard, SPDX headers, lock platforms, eval tokens, sprawl, complexity) - no tests
	@echo "$(GREEN)Running fast code quality checks...$(NC)"
	@$(MAKE) lint || exit 1
	@$(MAKE) format-check || exit 1
	@$(MAKE) check-data || exit 1
	@$(MAKE) check-spdx || exit 1
	@$(MAKE) check-lock-platforms || exit 1
	@$(MAKE) check-eval-tokens || exit 1
	@$(MAKE) check-sprawl || exit 1
	@$(MAKE) check-complexity || exit 1
	@echo "$(GREEN)✅ All fast checks passed!$(NC)"

run: run-api ## Start the application (FastAPI backend)

run-api: ensure-venv ## Start FastAPI backend in dev mode (no API token; never with real patient data)
	@echo "$(GREEN)Starting FastAPI on http://127.0.0.1:8000 ...$(NC)"
	@echo "$(YELLOW)Dev mode: requests are not authenticated. scripts/run_app.sh launches with a per-launch token.$(NC)"
	CLINICAL_ANALYTICS_DEV_NO_AUTH=1 CLINICAL_ANALYTICS_OLLAMA_AUTOINIT=1 $(UV) run python -m clinical_analytics.api.serve --reload --host 127.0.0.1 --port 8000

validate: ## Run platform validation (tests serve as validation)
	@echo "$(GREEN)Platform validation via test suite...$(NC)"
	@echo "Built-in dataset validation script removed - use 'make test' or 'make check' for validation"
	@$(MAKE) test-fast

clean: ## Clean generated files and caches
	@echo "$(GREEN)Cleaning generated files...$(NC)"
	find . -type d -name "__pycache__" -exec rm -r {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	find . -type f -name "*.pyo" -delete
	find . -type d -name "*.egg-info" -exec rm -r {} + 2>/dev/null || true
	rm -rf $(COV_DIR)
	rm -rf .pytest_cache
	rm -rf .mypy_cache
	rm -rf .ruff_cache
	@echo "$(GREEN)✓ Clean complete$(NC)"

clean-all: clean ## Clean everything including virtual environment
	@echo "$(GREEN)Cleaning virtual environment...$(NC)"
	rm -rf .venv
	@echo "$(GREEN)✓ Full clean complete$(NC)"

ci: ## Run CI checks (for GitHub Actions)
	@echo "$(GREEN)Running CI checks...$(NC)"
	@$(MAKE) lint
	@$(MAKE) format-check
	@$(MAKE) type-check
	@$(MAKE) test-cov-term

diff: ## Generate diff files for tracking changes
	@echo "$(GREEN)📝 Generating diff files...$(NC)"
	@mkdir -p .context/diffs
	@echo "  - Unstaged changes (working dir vs staged/HEAD)..."
	@git diff > .context/diffs/unstaged.diff || true
	@echo "  - Staged changes only..."
	@git diff --cached > .context/diffs/staged.diff || true
	@echo "  - Both unstaged + staged (working dir vs HEAD)..."
	@git diff HEAD > .context/diffs/lastcommit.diff || true
	@echo "  - Current branch vs main (committed only)..."
	@git diff main...HEAD > .context/diffs/currentbranch.diff || true
	@echo "  - Current state vs main (including uncommitted)..."
	@git diff main > .context/diffs/current.diff || true
	@echo "$(GREEN)✅ Diff files generated in .context/diffs/$(NC)"
	@echo "   - unstaged.diff: Unstaged changes"
	@echo "   - staged.diff: Staged changes only"
	@echo "   - lastcommit.diff: All uncommitted changes vs HEAD"
	@echo "   - currentbranch.diff: Current branch vs main (committed only)"
	@echo "   - current.diff: Current state vs main (including uncommitted)"

git-log-first: ## Show first 200 lines of commits since main branch
	@git log main..HEAD --format="%h %s%n%b" | head -200

git-log-rest: ## Show commits since main branch (from line 201 onwards)
	@git log main..HEAD --format="%h %s%n%b" | tail -n +201

git-log-export: ## Export full commit history since main branch to .context/commits/
	@echo "$(GREEN)📝 Exporting commit history...$(NC)"
	@mkdir -p .context/commits
	@BRANCH_NAME=$$(git rev-parse --abbrev-ref HEAD 2>/dev/null || echo "unknown"); \
	TIMESTAMP=$$(date +%Y%m%d_%H%M%S); \
	OUTPUT_FILE=".context/commits/$${BRANCH_NAME}_$${TIMESTAMP}.md"; \
	echo "# Commit History: $${BRANCH_NAME}" > "$$OUTPUT_FILE"; \
	echo "" >> "$$OUTPUT_FILE"; \
	echo "**Branch**: \`$${BRANCH_NAME}\`" >> "$$OUTPUT_FILE"; \
	echo "**Exported**: $$(date -u +"%Y-%m-%d %H:%M:%S UTC")" >> "$$OUTPUT_FILE"; \
	echo "" >> "$$OUTPUT_FILE"; \
	echo "## Commits Since Main" >> "$$OUTPUT_FILE"; \
	echo "" >> "$$OUTPUT_FILE"; \
	git log main..HEAD --format="### %h - %s%n%n**Date**: %ai%n**Author**: %an%n%n%b%n---" >> "$$OUTPUT_FILE" 2>/dev/null || echo "No commits since main branch." >> "$$OUTPUT_FILE"; \
	echo "$(GREEN)✅ Commit history exported to $${OUTPUT_FILE}$(NC)"

git-log-latest: ## Show latest commit history export
	@LATEST=$$(ls -t .context/commits/*.md 2>/dev/null | head -1); \
	if [ -z "$$LATEST" ]; then \
		echo "$(YELLOW)⚠ No commit history exports found. Run 'make git-log-export' first.$(NC)"; \
	else \
		echo "$(GREEN)Latest commit history: $${LATEST}$(NC)"; \
		head -50 "$$LATEST"; \
	fi

git-log-recent: ## Show last N commits (default: 10, override with N=20)
	@N=$${N:-10}; \
	echo "$(GREEN)Last $${N} commits:$(NC)"; \
	git log --oneline -$${N}

checkpoint-create: ## Create lightweight checkpoint template (requires TASK_ID="task_name")
	@if [ -z "$(TASK_ID)" ]; then \
		echo "$(RED)❌ Error: TASK_ID required. Usage: make checkpoint-create TASK_ID=\"task_name\"$(NC)"; \
		exit 1; \
	fi
	@mkdir -p .context/checkpoints
	@LAST_COMMIT=$$(git rev-parse --short HEAD 2>/dev/null || echo "none"); \
	FILE=".context/checkpoints/$(TASK_ID).md"; \
	echo "# $(TASK_ID)" > "$$FILE"; \
	echo "" >> "$$FILE"; \
	echo "**Status**: In progress (since last commit: $${LAST_COMMIT})" >> "$$FILE"; \
	echo "" >> "$$FILE"; \
	echo "**What I did since last commit**:\n- " >> "$$FILE"; \
	echo "" >> "$$FILE"; \
	echo "**Current state**:\n- " >> "$$FILE"; \
	echo "" >> "$$FILE"; \
	echo "**Next steps**:\n1. " >> "$$FILE"; \
	echo "" >> "$$FILE"; \
	echo "**Blockers/Notes**:\n- " >> "$$FILE"; \
	echo "$(GREEN)✅ Checkpoint created: $$FILE$(NC)"; \
	echo "$(YELLOW)💡 Edit it manually with what happened in this chat session$(NC)"

checkpoint-resume: ## Show checkpoint for resuming work (requires TASK_ID)
	@if [ -z "$(TASK_ID)" ]; then \
		echo "$(RED)❌ Error: TASK_ID required$(NC)"; \
		exit 1; \
	fi
	@FILE=".context/checkpoints/$(TASK_ID).md"; \
	if [ ! -f "$$FILE" ]; then \
		echo "$(RED)❌ Checkpoint not found: $$FILE$(NC)"; \
		exit 1; \
	fi; \
	cat "$$FILE"

sync-cursor-skills: ## Write mdde-* + mdde-context + mcp-workbench to ~/.cursor/skills/ (does not sync packaged subfolders)
	@echo "$(GREEN)Syncing Cursor skills to ~/.cursor/skills/ ...$(NC)"
	$(PYTHON_RUN) scripts/sync_volt_cursor_skills.py

sync-cursor-skills-force: ## Same as sync-cursor-skills but overwrites global even when global copy is newer
	@echo "$(GREEN)Syncing Cursor skills (force) to ~/.cursor/skills/ ...$(NC)"
	$(PYTHON_RUN) scripts/sync_volt_cursor_skills.py --force

# Default: diff repo .cursor/skills/<pkg>/ vs ~/.cursor/skills/. Override, e.g.:
#   make cursor-packaged-skills CURSOR_PACKAGED_ARGS="--pull-packaged-from-global"
#   make cursor-packaged-skills CURSOR_PACKAGED_ARGS="--push-packaged-to-global"
#   make cursor-packaged-skills CURSOR_PACKAGED_ARGS="--promote-packaged-to-global"
CURSOR_PACKAGED_ARGS ?= --diff-packaged
cursor-packaged-skills: ## Packaged skills vs global (~/.cursor/skills/); see CURSOR_PACKAGED_ARGS above
	$(PYTHON_RUN) scripts/sync_volt_cursor_skills.py $(CURSOR_PACKAGED_ARGS)

benchmark-cursor-skills: ## Validate every global Cursor skill (skill-creator-style YAML gate)
	@echo "$(GREEN)Benchmarking ~/.cursor/skills/ (validation only)...$(NC)"
	$(PYTHON_RUN) scripts/benchmark_cursor_skills_packaging.py

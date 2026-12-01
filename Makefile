# =============================================================================
# CITADEL-DoH — common task shortcuts
#
# Usage:
#   make install        — create venv and install all deps
#   make test           — full pytest suite
#   make test-fast      — unit tests only (skip slow)
#   make bench          — full benchmark (paper reproduction, ~30 min)
#   make bench-quick    — quick benchmark for CI (~90 s)
#   make ablation       — full ablation study (~45 min)
#   make attack         — full attack simulation (~10 min)
#   make hardware       — Eq. 14 sweeps (~5 s)
#   make dataset        — regenerate toy corpus (~10 s)
#   make all            — dataset + bench-quick + attack + hardware
#   make lint           — black + isort + flake8 + mypy
#   make format         — auto-format with black + isort
#   make clean          — remove build/cache artefacts
#   make clean-all      — clean + remove datasets and results
#   make docs           — open docs in browser (macOS) / list docs (other)
#   make cov            — pytest with coverage report
#   make release-check  — pre-release verification (lint + test + build)
#   make help           — print this list
# =============================================================================

PYTHON   ?= python
PYTEST   ?= pytest
PIP      ?= $(PYTHON) -m pip
CONFIG   ?= config/simulation_config.yaml
HWCONFIG ?= config/hardware_config.yaml
RESULTS  ?= results
DATASETS ?= datasets
SEED     ?= 42

# Detect colour output support
ifeq ($(shell tput colors 2>/dev/null),)
    BOLD :=
    GREEN :=
    YELLOW :=
    RED :=
    RESET :=
else
    BOLD := $(shell tput bold)
    GREEN := $(shell tput setaf 2)
    YELLOW := $(shell tput setaf 3)
    RED := $(shell tput setaf 1)
    RESET := $(shell tput sgr0)
endif

.PHONY: help
help:  ## Show this help
	@echo "$(BOLD)CITADEL-DoH — available tasks$(RESET)"
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| sort \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  $(GREEN)%-20s$(RESET) %s\n", $$1, $$2}'

# -----------------------------------------------------------------------------
# Setup
# -----------------------------------------------------------------------------
.PHONY: install
install:  ## Create venv and install all dependencies
	$(PYTHON) -m venv .venv
	. .venv/bin/activate && \
		$(PIP) install --upgrade pip && \
		$(PIP) install -e ".[dev]"
	@echo "$(GREEN)✓ Installed. Activate with: source .venv/bin/activate$(RESET)"

.PHONY: install-bare
install-bare:  ## Install into the current environment (no venv)
	$(PIP) install --upgrade pip
	$(PIP) install -e ".[dev]"
	@echo "$(GREEN)✓ Installed.$(RESET)"

.PHONY: install-tenseal
install-tenseal:  ## Add the production CKKS backend
	$(PIP) install "tenseal>=0.3.0"
	@echo "$(GREEN)✓ tenseal installed — CKKS will use it automatically.$(RESET)"

# -----------------------------------------------------------------------------
# Testing
# -----------------------------------------------------------------------------
.PHONY: test
test:  ## Full pytest suite (unit + integration)
	$(PYTEST) tests/ -v --durations=10

.PHONY: test-fast
test-fast:  ## Unit tests only (skip slow integration)
	$(PYTEST) tests/ -v -m "not slow" --durations=10

.PHONY: test-crypto
test-crypto:  ## Crypto module tests only
	$(PYTEST) tests/test_crypto.py -v

.PHONY: test-trust
test-trust:  ## Trust module tests only
	$(PYTEST) tests/test_trust.py -v

.PHONY: test-detection
test-detection:  ## Detection module tests only
	$(PYTEST) tests/test_detection.py -v

.PHONY: test-dns
test-dns:  ## DNS module tests only
	$(PYTEST) tests/test_dns.py -v

.PHONY: test-integrity
test-integrity:  ## Package integrity checks only
	$(PYTEST) tests/test_package_integrity.py -v

.PHONY: cov
cov:  ## Run tests with coverage report
	$(PYTEST) tests/ \
		--cov=src --cov=experiments --cov=datasets \
		--cov-report=term-missing \
		--cov-report=html:htmlcov \
		--cov-fail-under=85
	@echo "$(GREEN)✓ Coverage report: htmlcov/index.html$(RESET)"

# -----------------------------------------------------------------------------
# Data
# -----------------------------------------------------------------------------
.PHONY: dataset
dataset:  ## Regenerate the toy corpus (~10 s)
	$(PYTHON) datasets/generate_toy_dataset.py \
		--config $(CONFIG) \
		--output $(DATASETS) \
		--seed $(SEED)

.PHONY: dataset-small
dataset-small:  ## Generate a 400-sample corpus for quick iteration
	$(PYTHON) -c "import yaml; cfg=yaml.safe_load(open('$(CONFIG)')); \
		cfg['dataset']['total_samples']=400; \
		yaml.safe_dump(cfg, open('/tmp/sim_small.yaml','w'))"
	$(PYTHON) datasets/generate_toy_dataset.py \
		--config /tmp/sim_small.yaml \
		--output $(DATASETS) \
		--seed $(SEED)

# -----------------------------------------------------------------------------
# Experiments
# -----------------------------------------------------------------------------
.PHONY: bench
bench:  ## Full benchmark — paper reproduction (~30 min)
	$(PYTHON) experiments/run_benchmark.py \
		--config $(CONFIG) \
		--dataset-dir $(DATASETS) \
		--output-dir $(RESULTS) \
		--seed $(SEED) \
		--full

.PHONY: bench-quick
bench-quick:  ## Quick benchmark for CI (~90 s)
	$(PYTHON) experiments/run_benchmark.py \
		--config $(CONFIG) \
		--dataset-dir $(DATASETS) \
		--output-dir $(RESULTS) \
		--seed $(SEED) \
		--quick

.PHONY: ablation
ablation:  ## Full ablation study (~45 min)
	$(PYTHON) experiments/ablation_study.py \
		--config $(CONFIG) \
		--dataset-dir $(DATASETS) \
		--output-dir $(RESULTS) \
		--seed $(SEED)

.PHONY: ablation-quick
ablation-quick:  ## Quick ablation — CI-friendly
	$(PYTHON) experiments/ablation_study.py \
		--config $(CONFIG) \
		--dataset-dir $(DATASETS) \
		--output-dir $(RESULTS) \
		--seed $(SEED) \
		--quick

.PHONY: attack
attack:  ## Full attack simulation (~10 min)
	$(PYTHON) experiments/attack_simulation.py \
		--config $(CONFIG) \
		--dataset-dir $(DATASETS) \
		--output-dir $(RESULTS) \
		--seed $(SEED)

.PHONY: attack-quick
attack-quick:  ## Quick attack simulation — scenarios A,B,D,E only
	$(PYTHON) experiments/attack_simulation.py \
		--config $(CONFIG) \
		--dataset-dir $(DATASETS) \
		--output-dir $(RESULTS) \
		--seed $(SEED) \
		--quick --scenarios A,B,D,E

.PHONY: hardware
hardware:  ## Eq. 14 hardware sweeps (~5 s)
	$(PYTHON) experiments/hardware_simulation.py \
		--config $(HWCONFIG) \
		--output-dir $(RESULTS)

.PHONY: hardware-quick
hardware-quick:  ## Quick hardware sweeps — CI-friendly
	$(PYTHON) experiments/hardware_simulation.py \
		--config $(HWCONFIG) \
		--output-dir $(RESULTS) \
		--quick

.PHONY: all
all: dataset bench-quick attack-quick hardware  ## Dataset + all quick experiments
	@echo "$(GREEN)✓ Full CI-mode pipeline complete. Results in $(RESULTS)/$(RESET)"

.PHONY: all-full
all-full: dataset bench ablation attack hardware  ## Dataset + all full experiments
	@echo "$(GREEN)✓ Full paper-reproduction pipeline complete.$(RESET)"

# -----------------------------------------------------------------------------
# Code quality
# -----------------------------------------------------------------------------
.PHONY: lint
lint:  ## Run black --check, isort --check, flake8, mypy
	@echo "$(BOLD)Linting...$(RESET)"
	$(PYTHON) -m black --check src/ experiments/ datasets/ tests/
	$(PYTHON) -m isort --check-only src/ experiments/ datasets/ tests/
	$(PYTHON) -m flake8 src/ experiments/ datasets/ tests/
	$(PYTHON) -m mypy src/ --ignore-missing-imports
	@echo "$(GREEN)✓ Lint passed.$(RESET)"

.PHONY: format
format:  ## Auto-format with black + isort
	$(PYTHON) -m black src/ experiments/ datasets/ tests/
	$(PYTHON) -m isort src/ experiments/ datasets/ tests/
	@echo "$(GREEN)✓ Formatted.$(RESET)"

# -----------------------------------------------------------------------------
# Documentation
# -----------------------------------------------------------------------------
.PHONY: docs
docs:  ## Open docs (macOS) or list (other platforms)
	@if [ "$$(uname)" = "Darwin" ]; then \
		open docs/architecture.md; \
	else \
		echo "$(BOLD)Documentation:$(RESET)"; \
		ls -1 docs/*.md | sed 's/^/  /'; \
		echo ""; \
		echo "Read with: $(GREEN)less docs/architecture.md$(RESET)"; \
	fi

.PHONY: docs-check
docs-check:  ## Verify internal doc links resolve
	@command -v linkchecker >/dev/null 2>&1 || \
		{ echo "$(RED)linkchecker not installed. pip install linkchecker$(RESET)"; exit 1; }
	linkchecker --no-warnings --check-extern=false docs/ README.md
	@echo "$(GREEN)✓ Docs links valid.$(RESET)"

# -----------------------------------------------------------------------------
# Release
# -----------------------------------------------------------------------------
.PHONY: release-check
release-check: test test-integrity lint docs-check  ## Pre-release verification
	$(PYTHON) -m build --wheel --outdir dist/
	$(PYTHON) -m twine check dist/*
	@echo "$(GREEN)✓ Release check passed. Build in dist/.$(RESET)"

# -----------------------------------------------------------------------------
# Cleanup
# -----------------------------------------------------------------------------
.PHONY: clean
clean:  ## Remove build, cache, coverage artefacts
	rm -rf build/ dist/ *.egg-info/
	rm -rf .pytest_cache/ .mypy_cache/ .coverage coverage.xml
	rm -rf htmlcov/ .ruff_cache/
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	@echo "$(GREEN)✓ Cache and build artefacts removed.$(RESET)"

.PHONY: clean-all
clean-all: clean  ## clean + remove datasets and results
	rm -rf $(DATASETS)/*.npz $(DATASETS)/manifest.json
	rm -rf $(RESULTS)/
	@echo "$(GREEN)✓ Datasets and results removed.$(RESET)"

.PHONY: clean-venv
clean-venv:  ## Remove the virtualenv
	rm -rf .venv/
	@echo "$(GREEN)✓ Virtualenv removed.$(RESET)"

# -----------------------------------------------------------------------------
# Utilities
# -----------------------------------------------------------------------------
.PHONY: show-results
show-results:  ## Print the most recent benchmark summary
	@if [ -f $(RESULTS)/benchmark.json ]; then \
		$(PYTHON) -c "import json; \
b=json.load(open('$(RESULTS)/benchmark.json')); \
ens=b['detection']['metrics']['ensemble']; \
print(f'Accuracy: {ens[\"accuracy\"]:.4f}'); \
print(f'F1:       {ens[\"f1\"]:.4f}'); \
print(f'AUC-ROC:  {ens[\"auc_roc\"]:.4f}'); \
print(f'VDF:      {b[\"vdf\"][\"verify_latency_ms\"]:.4f} ms'); \
print(f'FBA:      {b[\"fba\"][\"finality_mean_ms\"]:.2f} ms')"; \
	else \
		echo "$(YELLOW)No benchmark.json found. Run 'make bench-quick' first.$(RESET)"; \
	fi

.PHONY: show-tree
show-tree:  ## Print the project tree
	@if command -v tree >/dev/null 2>&1; then \
		tree -I '.venv|__pycache__|*.pyc|htmlcov|results|datasets|.git' -L 3; \
	else \
		find . -type d -name '.venv' -prune -o \
		       -type d -name '__pycache__' -prune -o \
		       -type d -name '.git' -prune -o \
		       -type d -name 'results' -prune -o \
		       -type d -name 'datasets' -prune -o \
		       -type f -print | sort | head -100; \
	fi

.PHONY: doctor
doctor:  ## Check that the environment is healthy
	@echo "$(BOLD)Python:$(RESET) $$($(PYTHON) --version 2>&1)"
	@echo "$(BOLD)Platform:$(RESET) $$(uname -sm 2>/dev/null || echo unknown)"
	@echo ""
	@echo "$(BOLD)Optional dependencies:$(RESET)"
	@$(PYTHON) -c "import tenseal; print('  $(GREEN)✓$(RESET) tenseal (production CKKS)')" 2>/dev/null || \
		echo "  $(YELLOW)✗$(RESET) tenseal not installed (using numpy_toy fallback; \`make install-tenseal\` to add)"
	@$(PYTHON) -c "import ripser; print('  $(GREEN)✓$(RESET) ripser (TDA)')" 2>/dev/null || \
		echo "  $(YELLOW)✗$(RESET) ripser not installed (TDA will use MST fallback)"
	@$(PYTHON) -c "import persim; print('  $(GREEN)✓$(RESET) persim (Wasserstein)')" 2>/dev/null || \
		echo "  $(YELLOW)✗$(RESET) persim not installed (Wasserstein uses NumPy fallback)"
	@$(PYTHON) -c "import torch; print(f'  $(GREEN)✓$(RESET) torch {torch.__version__}')" 2>/dev/null || \
		echo "  $(RED)✗$(RESET) torch not installed"
	@$(PYTHON) -c "import py_ecc; print('  $(GREEN)✓$(RESET) py_ecc (BLS12-381)')" 2>/dev/null || \
		echo "  $(YELLOW)✗$(RESET) py_ecc not installed (BLS will use pedagogical mode)"
	@echo ""
	@echo "$(BOLD)Data:$(RESET)"
	@if [ -d $(DATASETS) ] && [ -f $(DATASETS)/train.npz ]; then \
		echo "  $(GREEN)✓$(RESET) dataset present ($(DATASETS)/)"; \
	else \
		echo "  $(YELLOW)✗$(RESET) dataset missing — run \`make dataset\`"; \
	fi
	@if [ -d $(RESULTS) ] && [ -f $(RESULTS)/benchmark.json ]; then \
		echo "  $(GREEN)✓$(RESET) results present ($(RESULTS)/)"; \
	else \
		echo "  $(YELLOW)✗$(RESET) no results yet — run \`make bench-quick\`"; \
	fi

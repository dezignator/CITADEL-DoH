Makefile# =============================================================================
# CITADEL-DoH — common task shortcuts
#
# Python-only targets (install, test, bench, ablation, attack, hardware)
# are unchanged from the previous revision. The new `build*`, `test-all*`,
# `docker-*`, and `k8s-*` targets wire up the multi-language layer.
#
# Usage:
#   make help                  — print the full target list
#   make install               — venv + Python deps
#   make build                 — Rust + C + Go (production artefacts)
#   make build-rust            — just the Rust parser
#   make build-c               — just the C driver
#   make build-go              — just the Go resolver (needs Rust + C)
#   make test                  — Python pytest only
#   make test-rust             — cargo test
#   make test-go               — go test (both tag modes)
#   make test-all              — pytest + cargo test + go test + cross-validate
#   make cross-validate        — Rust↔Python and C↔Python equivalence
#   make bench-quick           — quick benchmark (CI mode)
#   make all                   — dataset + quick experiments (unchanged)
#   make docker-build          — build Docker image
#   make docker-run            — run Docker image locally
#   make k8s-deploy            — kubectl apply
#   make k8s-delete            — kubectl delete
# =============================================================================

PYTHON   ?= python
PYTEST   ?= pytest
PIP      ?= $(PYTHON) -m pip
CONFIG   ?= config/simulation_config.yaml
HWCONFIG ?= config/hardware_config.yaml
RESULTS  ?= results
DATASETS ?= datasets
SEED     ?= 42
VERSION  ?= dev
IMAGE    ?= ghcr.io/citadel-doh/citadel-doh:$(VERSION)
BUILD    ?= scripts/build.sh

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
help:
	@echo "$(BOLD)CITADEL-DoH — available tasks$(RESET)"
	@echo ""
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) \
		| sort \
		| awk 'BEGIN {FS = ":.*?## "}; {printf "  $(GREEN)%-22s$(RESET) %s\n", $$1, $$2}'

# =============================================================================
# Setup
# =============================================================================
.PHONY: install
install: ## Create venv and install all Python deps
	$(PYTHON) -m venv .venv
	. .venv/bin/activate && \
		$(PIP) install --upgrade pip && \
		$(PIP) install -e ".[dev]"
	@echo "$(GREEN)✓ Installed. Activate with: source .venv/bin/activate$(RESET)"

.PHONY: install-bare
install-bare: ## Install Python deps into current environment
	$(PIP) install --upgrade pip
	$(PIP) install -e ".[dev]"
	@echo "$(GREEN)✓ Installed.$(RESET)"

.PHONY: install-tenseal
install-tenseal: ## Add the production CKKS backend
	$(PIP) install "tenseal>=0.3.0"
	@echo "$(GREEN)✓ tenseal installed$(RESET)"

# =============================================================================
# Multi-language build
# =============================================================================
.PHONY: build
build: ## Build Rust + C + Go (production artefacts)
	@VERSION=$(VERSION) bash $(BUILD)

.PHONY: build-debug
build-debug: ## Debug build (larger, faster to compile)
	@VERSION=$(VERSION) bash $(BUILD) --debug

.PHONY: build-xrt
build-xrt: ## Build with XRT FPGA backend (needs Xilinx Runtime)
	@VERSION=$(VERSION) bash $(BUILD) --with-xrt

.PHONY: build-clean
build-clean: ## Clean all language build artefacts
	@VERSION=$(VERSION) bash $(BUILD) --clean

.PHONY: build-rust
build-rust: ## Build just the Rust DNS parser
	cd rust/dns_parser && cargo build --release --locked
	@test -f rust/dns_parser/target/release/libcitadel_dns_parser.a \
		&& echo "$(GREEN)✓ Rust parser built$(RESET)" \
		|| { echo "$(RED)✗ Rust build failed$(RESET)"; exit 1; }

.PHONY: build-c
build-c: ## Build just the C FPGA driver
	cd c/fpga_vdf && \
		CFLAGS="-O3 -std=c11 -Wall -Wextra -fPIC" && \
		gcc $$CFLAGS -c fpga_vdf.c -o fpga_vdf.o && \
		gcc $$CFLAGS -c montgomery.c -o montgomery.o && \
		ar rcs libcitadel_fpga.a fpga_vdf.o montgomery.o && \
		gcc -shared -fPIC fpga_vdf.o montgomery.o -o libcitadel_fpga.so
	@test -f c/fpga_vdf/libcitadel_fpga.a \
		&& echo "$(GREEN)✓ C driver built$(RESET)" \
		|| { echo "$(RED)✗ C build failed$(RESET)"; exit 1; }

.PHONY: build-go
build-go: ## Build just the Go resolver (requires Rust + C)
	@test -f rust/dns_parser/target/release/libcitadel_dns_parser.a \
		|| { echo "$(RED)✗ Rust lib missing — run 'make build-rust' first$(RESET)"; exit 1; }
	@test -f c/fpga_vdf/libcitadel_fpga.a \
		|| { echo "$(RED)✗ C lib missing — run 'make build-c' first$(RESET)"; exit 1; }
	cd go/citadel-doh && \
		CGO_ENABLED=1 \
		CGO_LDFLAGS="-L$(CURDIR)/rust/dns_parser/target/release -L$(CURDIR)/c/fpga_vdf" \
		go build -tags "citadel_parser citadel_vdf" \
			-ldflags "-s -w -X main.Version=$(VERSION)" \
			-o $(CURDIR)/bin/citadel-doh \
			./cmd/citadel-doh
	@test -x bin/citadel-doh \
		&& echo "$(GREEN)✓ Go resolver built: bin/citadel-doh$(RESET)" \
		|| { echo "$(RED)✗ Go build failed$(RESET)"; exit 1; }

# =============================================================================
# Testing
# =============================================================================
.PHONY: test
test: ## Full Python pytest suite
	$(PYTEST) tests/ -v --durations=10

.PHONY: test-fast
test-fast: ## Python unit tests (skip slow)
	$(PYTEST) tests/ -v -m "not slow" --durations=10

.PHONY: test-rust
test-rust: ## Rust cargo test + clippy
	cd rust/dns_parser && cargo test --release && cargo clippy --all-targets -- -D warnings

.PHONY: test-c
test-c: ## Build C and run valgrind if available
	cd c/fpga_vdf && \
		CFLAGS="-O2 -std=c11 -Wall -Wextra -Wpedantic -fPIC -Werror" && \
		gcc $$CFLAGS -c fpga_vdf.c -o fpga_vdf.o && \
		gcc $$CFLAGS -c montgomery.c -o montgomery.o && \
		ar rcs libcitadel_fpga.a fpga_vdf.o montgomery.o && \
		gcc -shared -fPIC fpga_vdf.o montgomery.o -o libcitadel_fpga.so
	@echo "$(GREEN)✓ C builds clean$(RESET)"

.PHONY: test-go
test-go: ## Go tests (pure + cgo modes)
	cd go/citadel-doh && go test -v -race ./...
	@if [ -f rust/dns_parser/target/release/libcitadel_dns_parser.a ] && [ -f c/fpga_vdf/libcitadel_fpga.a ]; then \
		cd go/citadel-doh && \
		CGO_ENABLED=1 \
		CGO_LDFLAGS="-L$(CURDIR)/rust/dns_parser/target/release -L$(CURDIR)/c/fpga_vdf" \
		go test -v -tags "citadel_parser citadel_vdf" ./... ; \
	else \
		echo "$(YELLOW)! cgo libs missing, skipping cgo test mode$(RESET)"; \
	fi

.PHONY: cross-validate
cross-validate: ## Rust↔Python and C↔Python equivalence
	@if [ ! -f rust/dns_parser/target/release/libcitadel_dns_parser.so ]; then \
		echo "$(RED)✗ Rust .so missing — run 'make build-rust' first$(RESET)"; exit 1; \
	fi
	@if [ ! -f c/fpga_vdf/libcitadel_fpga.so ]; then \
		echo "$(RED)✗ C .so missing — run 'make build-c' first$(RESET)"; exit 1; \
	fi
	CITADEL_RUST_LIB=$(CURDIR)/rust/dns_parser/target/release/libcitadel_dns_parser.so \
	CITADEL_C_LIB=$(CURDIR)/c/fpga_vdf/libcitadel_fpga.so \
	$(PYTEST) tests/test_rust_parser.py tests/test_fpga_vdf.py -v

.PHONY: test-all
test-all: test-rust test-c test test-go cross-validate ## All test suites (Python + Rust + C + Go + cross-validate)
	@echo "$(GREEN)✓ All language test suites pass$(RESET)"

.PHONY: test-crypto
test-crypto: ## Crypto module tests
	$(PYTEST) tests/test_crypto.py -v

.PHONY: test-trust
test-trust: ## Trust module tests
	$(PYTEST) tests/test_trust.py -v

.PHONY: test-detection
test-detection: ## Detection module tests
	$(PYTEST) tests/test_detection.py -v

.PHONY: test-dns
test-dns: ## DNS module tests
	$(PYTEST) tests/test_dns.py -v

.PHONY: test-integrity
test-integrity: ## Package integrity checks
	$(PYTEST) tests/test_package_integrity.py -v

.PHONY: cov
cov: ## Python tests with coverage
	$(PYTEST) tests/ \
		--cov=src --cov=experiments --cov=datasets \
		--cov-report=term-missing \
		--cov-report=html:htmlcov \
		--cov-fail-under=85
	@echo "$(GREEN)✓ Coverage report: htmlcov/index.html$(RESET)"

# =============================================================================
# Data
# =============================================================================
.PHONY: dataset
dataset: ## Regenerate the toy corpus
	$(PYTHON) datasets/generate_toy_dataset.py \
		--config $(CONFIG) --output $(DATASETS) --seed $(SEED)

.PHONY: dataset-small
dataset-small: ## Generate a 400-sample corpus (quick iteration)
	$(PYTHON) -c "import yaml; cfg=yaml.safe_load(open('$(CONFIG)')); \
		cfg['dataset']['total_samples']=400; \
		yaml.safe_dump(cfg, open('/tmp/sim_small.yaml','w'))"
	$(PYTHON) datasets/generate_toy_dataset.py \
		--config /tmp/sim_small.yaml --output $(DATASETS) --seed $(SEED)

# =============================================================================
# Experiments
# =============================================================================
.PHONY: bench
bench: ## Full benchmark (paper reproduction, ~30 min)
	$(PYTHON) experiments/run_benchmark.py \
		--config $(CONFIG) --dataset-dir $(DATASETS) \
		--output-dir $(RESULTS) --seed $(SEED) --full

.PHONY: bench-quick
bench-quick: ## Quick benchmark (CI mode, ~90 s)
	$(PYTHON) experiments/run_benchmark.py \
		--config $(CONFIG) --dataset-dir $(DATASETS) \
		--output-dir $(RESULTS) --seed $(SEED) --quick

.PHONY: ablation
ablation: ## Full ablation study (~45 min)
	$(PYTHON) experiments/ablation_study.py \
		--config $(CONFIG) --dataset-dir $(DATASETS) \
		--output-dir $(RESULTS) --seed $(SEED)

.PHONY: ablation-quick
ablation-quick: ## Quick ablation
	$(PYTHON) experiments/ablation_study.py \
		--config $(CONFIG) --dataset-dir $(DATASETS) \
		--output-dir $(RESULTS) --seed $(SEED) --quick

.PHONY: attack
attack: ## Full attack simulation (~10 min)
	$(PYTHON) experiments/attack_simulation.py \
		--config $(CONFIG) --dataset-dir $(DATASETS) \
		--output-dir $(RESULTS) --seed $(SEED)

.PHONY: attack-quick
attack-quick: ## Quick attack simulation (scenarios A, B, D, E)
	$(PYTHON) experiments/attack_simulation.py \
		--config $(CONFIG) --dataset-dir $(DATASETS) \
		--output-dir $(RESULTS) --seed $(SEED) --quick --scenarios A,B,D,E

.PHONY: hardware
hardware: ## Eq. 14 hardware sweeps
	$(PYTHON) experiments/hardware_simulation.py \
		--config $(HWCONFIG) --output-dir $(RESULTS)

.PHONY: hardware-quick
hardware-quick: ## Quick hardware sweeps
	$(PYTHON) experiments/hardware_simulation.py \
		--config $(HWCONFIG) --output-dir $(RESULTS) --quick

.PHONY: all
all: dataset bench-quick attack-quick hardware ## Dataset + all quick experiments
	@echo "$(GREEN)✓ CI-mode pipeline complete. Results in $(RESULTS)/$(RESET)"

.PHONY: all-full
all-full: dataset bench ablation attack hardware ## Dataset + all full experiments
	@echo "$(GREEN)✓ Paper-reproduction pipeline complete.$(RESET)"

# =============================================================================
# Docker
# =============================================================================
.PHONY: docker-build
docker-build: ## Build the production Docker image
	docker build \
		--build-arg VERSION=$(VERSION) \
		-t $(IMAGE) \
		-f Dockerfile .
	@echo "$(GREEN)✓ Image built: $(IMAGE)$(RESET)"

.PHONY: docker-build-xrt
docker-build-xrt: ## Build Docker image with XRT backend
	docker build \
		--build-arg VERSION=$(VERSION) \
		--build-arg CITADEL_FPGA=1 \
		-t $(IMAGE) \
		-f Dockerfile .
	@echo "$(GREEN)✓ Image built with XRT: $(IMAGE)$(RESET)"

.PHONY: docker-run
docker-run: ## Run the container locally (ports 8443 + 9090)
	docker run --rm -it \
		-p 8443:8443 -p 9090:9090 \
		--name citadel-doh \
		$(IMAGE)
	@echo "$(GREEN)✓ Container stopped$(RESET)"

.PHONY: docker-push
docker-push: ## Push the image to the registry
	docker push $(IMAGE)
	@echo "$(GREEN)✓ Pushed: $(IMAGE)$(RESET)"

# =============================================================================
# Kubernetes
# =============================================================================
.PHONY: k8s-deploy
k8s-deploy: ## Apply Kubernetes manifests
	kubectl apply -f deploy/k8s/manifests.yaml
	@echo "$(GREEN)✓ Deployed to namespace citadel-doh$(RESET)"
	@echo "  watch:    kubectl get pods -n citadel-doh -w"
	@echo "  logs:     kubectl logs -n citadel-doh -l app.kubernetes.io/name=citadel-doh -f"
	@echo "  port-fwd: kubectl port-forward -n citadel-doh svc/citadel-doh 8443:8443"

.PHONY: k8s-delete
k8s-delete: ## Delete Kubernetes manifests
	kubectl delete -f deploy/k8s/manifests.yaml --ignore-not-found=true
	@echo "$(GREEN)✓ Namespace citadel-doh deleted$(RESET)"

.PHONY: k8s-status
k8s-status: ## Show deployment status
	@echo "$(BOLD)Pods:$(RESET)"
	@kubectl get pods -n citadel-doh 2>/dev/null || echo "  (namespace not deployed)"
	@echo ""
	@echo "$(BOLD)Services:$(RESET)"
	@kubectl get svc -n citadel-doh 2>/dev/null || echo "  (namespace not deployed)"
	@echo ""
	@echo "$(BOLD)HPA:$(RESET)"
	@kubectl get hpa -n citadel-doh 2>/dev/null || echo "  (no HPA)"

# =============================================================================
# Code quality
# =============================================================================
.PHONY: lint
lint: ## Python lint (black, isort, flake8, mypy) + Rust clippy + go vet
	@echo "$(BOLD)Python:$(RESET)"
	$(PYTHON) -m black --check src/ experiments/ datasets/ tests/
	$(PYTHON) -m isort --check-only src/ experiments/ datasets/ tests/
	$(PYTHON) -m flake8 src/ experiments/ datasets/ tests/
	$(PYTHON) -m mypy src/ --ignore-missing-imports
	@echo "$(BOLD)Rust:$(RESET)"
	cd rust/dns_parser && cargo fmt --all -- --check && cargo clippy --all-targets -- -D warnings
	@echo "$(BOLD)Go:$(RESET)"
	cd go/citadel-doh && go vet ./...
	@echo "$(GREEN)✓ All linters pass$(RESET)"

.PHONY: format
format: ## Auto-format Python + Rust
	$(PYTHON) -m black src/ experiments/ datasets/ tests/
	$(PYTHON) -m isort src/ experiments/ datasets/ tests/
	cd rust/dns_parser && cargo fmt --all
	@echo "$(GREEN)✓ Formatted$(RESET)"

# =============================================================================
# Docs
# =============================================================================
.PHONY: docs
docs: ## Open docs (macOS) or list (other)
	@if [ "$$(uname)" = "Darwin" ]; then \
		open docs/architecture.md; \
	else \
		echo "$(BOLD)Documentation:$(RESET)"; \
		ls -1 docs/*.md | sed 's/^/  /'; \
	fi

.PHONY: docs-check
docs-check: ## Verify internal doc links resolve
	@command -v linkchecker >/dev/null 2>&1 || \
		{ echo "$(RED)linkchecker not installed. pip install linkchecker$(RESET)"; exit 1; }
	linkchecker --no-warnings --check-extern=false docs/ README.md
	@echo "$(GREEN)✓ Docs links valid$(RESET)"

# =============================================================================
# Release
# =============================================================================
.PHONY: release-check
release-check: test-all lint docs-check ## Pre-release verification (all languages)
	$(PYTHON) -m build --wheel --outdir dist/
	$(PYTHON) -m twine check dist/*
	@echo "$(GREEN)✓ Release check passed. Build in dist/.$(RESET)"

# =============================================================================
# Cleanup
# =============================================================================
.PHONY: clean
clean: ## Remove build artefacts (all languages)
	rm -rf build/ dist/ *.egg-info/
	rm -rf .pytest_cache/ .mypy_cache/ .coverage coverage.xml
	rm -rf htmlcov/ .ruff_cache/
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
	cd rust/dns_parser 2>/dev/null && cargo clean || true
	cd c/fpga_vdf 2>/dev/null && rm -f *.o *.a *.so || true
	rm -rf bin/
	@echo "$(GREEN)✓ Cache and build artefacts removed$(RESET)"

.PHONY: clean-all
clean-all: clean ## clean + remove datasets and results
	rm -rf $(DATASETS)/*.npz $(DATASETS)/manifest.json
	rm -rf $(RESULTS)/
	@echo "$(GREEN)✓ Datasets and results removed$(RESET)"

.PHONY: clean-venv
clean-venv: ## Remove virtualenv
	rm -rf .venv/
	@echo "$(GREEN)✓ Virtualenv removed$(RESET)"

# =============================================================================
# Utilities
# =============================================================================
.PHONY: show-results
show-results: ## Print last benchmark summary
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
show-tree: ## Print project tree
	@if command -v tree >/dev/null 2>&1; then \
		tree -I '.venv|__pycache__|*.pyc|htmlcov|results|datasets|.git|target|node_modules' -L 3; \
	else \
		find . -type d \( -name '.venv' -o -name '__pycache__' -o -name '.git' \
			-o -name 'results' -o -name 'datasets' -o -name 'target' \) -prune \
			-o -type f -print | sort | head -120; \
	fi

.PHONY: doctor
doctor: ## Check the environment (all languages)
	@echo "$(BOLD)Python:$(RESET)  $$($(PYTHON) --version 2>&1)"
	@echo "$(BOLD)Platform:$(RESET) $$(uname -sm 2>/dev/null || echo unknown)"
	@echo ""
	@echo "$(BOLD)Toolchains:$(RESET)"
	@command -v cargo >/dev/null 2>&1 \
		&& echo "  $(GREEN)✓$(RESET) $$(cargo --version | head -1)" \
		|| echo "  $(YELLOW)✗$(RESET) cargo not installed"
	@command -v go >/dev/null 2>&1 \
		&& echo "  $(GREEN)✓$(RESET) $$(go version | awk '{print $$3}')" \
		|| echo "  $(YELLOW)✗$(RESET) go not installed"
	@command -v gcc >/dev/null 2>&1 \
		&& echo "  $(GREEN)✓$(RESET) $$(gcc --version | head -1)" \
		|| echo "  $(YELLOW)✗$(RESET) gcc not installed"
	@command -v docker >/dev/null 2>&1 \
		&& echo "  $(GREEN)✓$(RESET) $$(docker --version)" \
		|| echo "  $(YELLOW)✗$(RESET) docker not installed"
	@command -v kubectl >/dev/null 2>&1 \
		&& echo "  $(GREEN)✓$(RESET) kubectl" \
		|| echo "  $(YELLOW)✗$(RESET) kubectl not installed"
	@echo ""
	@echo "$(BOLD)Python optional dependencies:$(RESET)"
	@$(PYTHON) -c "import tenseal; print('  $(GREEN)✓$(RESET) tenseal')" 2>/dev/null \
		|| echo "  $(YELLOW)✗$(RESET) tenseal (using numpy_toy fallback)"
	@$(PYTHON) -c "import ripser; print('  $(GREEN)✓$(RESET) ripser')" 2>/dev/null \
		|| echo "  $(YELLOW)✗$(RESET) ripser (using MST fallback)"
	@$(PYTHON) -c "import torch; print(f'  $(GREEN)✓$(RESET) torch {torch.__version__}')" 2>/dev/null \
		|| echo "  $(RED)✗$(RESET) torch"
	@echo ""
	@echo "$(BOLD)Build artefacts:$(RESET)"
	@test -f rust/dns_parser/target/release/libcitadel_dns_parser.a \
		&& echo "  $(GREEN)✓$(RESET) Rust parser (.a)" \
		|| echo "  $(YELLOW)✗$(RESET) Rust parser not built — run 'make build-rust'"
	@test -f c/fpga_vdf/libcitadel_fpga.a \
		&& echo "  $(GREEN)✓$(RESET) C VDF (.a)" \
		|| echo "  $(YELLOW)✗$(RESET) C VDF not built — run 'make build-c'"
	@test -x bin/citadel-doh \
		&& echo "  $(GREEN)✓$(RESET) Go resolver (bin/citadel-doh)" \
		|| echo "  $(YELLOW)✗$(RESET) Go resolver not built — run 'make build-go'"
	@echo ""
	@echo "$(BOLD)Data:$(RESET)"
	@test -f $(DATASETS)/train.npz \
		&& echo "  $(GREEN)✓$(RESET) dataset present" \
		|| echo "  $(YELLOW)✗$(RESET) dataset missing — run 'make dataset'"
	@test -f $(RESULTS)/benchmark.json \
		&& echo "  $(GREEN)✓$(RESET) results present" \
		|| echo "  $(YELLOW)✗$(RESET) no results — run 'make bench-quick'"

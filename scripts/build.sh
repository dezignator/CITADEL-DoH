#!/usr/bin/env bash
#
# build.sh — build all CITADEL-DoH artifacts across languages.
#
# Order matters: Rust must build before Go (Go links the static lib),
# C must build before Go (Go links the FPGA driver), and Python must
# be installed before the sidecar's smoke test runs.
#
# Idempotent: re-running after a code change rebuilds only what changed
# (Rust and Go do incremental builds; C is rebuilt unconditionally
# because it's fast).
#
# Usage:
#   ./scripts/build.sh                 # full build (release)
#   ./scripts/build.sh --debug         # debug build (larger, faster to compile)
#   ./scripts/build.sh --with-xrt      # also try to link XRT (needs FPGA SDK)
#   ./scripts/build.sh --skip-python   # skip the Python install/verify step
#   ./scripts/build.sh --clean         # clean before building
#
# Outputs:
#   bin/citadel-doh                    # Go resolver (production artifact)
#   rust/dns_parser/target/release/    # Rust static + dynamic lib
#   c/fpga_vdf/*.o                     # C object files
#   c/fpga_vdf/libcitadel_fpga.a       # C static lib

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$REPO_ROOT"

# -----------------------------------------------------------------------------
# Colour output
# -----------------------------------------------------------------------------
if [ -t 1 ]; then
    BOLD=$'\033[1m'; GREEN=$'\033[32m'; YELLOW=$'\033[33m'; RED=$'\033[31m'; RESET=$'\033[0m'
else
    BOLD=''; GREEN=''; YELLOW=''; RED=''; RESET=''
fi

log_info()  { printf '%s[build]%s %s\n' "$BOLD" "$RESET" "$*"; }
log_ok()    { printf '%s✓%s %s\n' "$GREEN" "$RESET" "$*"; }
log_warn()  { printf '%s!%s %s\n' "$YELLOW" "$RESET" "$*" >&2; }
log_error() { printf '%s✗%s %s\n' "$RED" "$RESET" "$*" >&2; }

die() { log_error "$*"; exit 1; }

# -----------------------------------------------------------------------------
# Parse arguments
# -----------------------------------------------------------------------------
DEBUG=0
WITH_XRT=0
SKIP_PYTHON=0
CLEAN=0
for arg in "$@"; do
    case "$arg" in
        --debug)       DEBUG=1 ;;
        --with-xrt)    WITH_XRT=1 ;;
        --skip-python) SKIP_PYTHON=1 ;;
        --clean)       CLEAN=1 ;;
        -h|--help)
            sed -n '2,26p' "$0" | sed 's/^# \{0,1\}//'
            exit 0
            ;;
        *) die "unknown argument: $arg (try --help)" ;;
    esac
done

if [ "$DEBUG" = "1" ]; then
    BUILD_PROFILE="debug"
    RUST_FLAGS=""
    GO_FLAGS="-gcflags=all=-N -l"
else
    BUILD_PROFILE="release"
    RUST_FLAGS="--release"
    GO_FLAGS="-ldflags=-s -w"
fi

# -----------------------------------------------------------------------------
# Clean
# -----------------------------------------------------------------------------
if [ "$CLEAN" = "1" ]; then
    log_info "cleaning build artifacts"
    rm -rf "$REPO_ROOT/bin"
    rm -rf "$REPO_ROOT/rust/dns_parser/target"
    rm -f  "$REPO_ROOT/c/fpga_vdf"/*.o "$REPO_ROOT/c/fpga_vdf"/*.a
    rm -rf "$REPO_ROOT/go/citadel-doh/bin"
fi

# -----------------------------------------------------------------------------
# Toolchain check
# -----------------------------------------------------------------------------
log_info "checking toolchains"

command -v cargo >/dev/null 2>&1 || die "cargo not found; install Rust from https://rustup.rs"
command -v go    >/dev/null 2>&1 || die "go not found; install Go 1.21+ from https://go.dev/dl"
command -v gcc   >/dev/null 2>&1 || die "gcc not found; install build-essential or clang"
if [ "$SKIP_PYTHON" = "0" ]; then
    command -v python >/dev/null 2>&1 || command -v python3 >/dev/null 2>&1 \
        || die "python not found"
fi

log_ok "cargo: $(cargo --version | head -1)"
log_ok "go:    $(go version | awk '{print $3}')"
log_ok "gcc:   $(gcc --version | head -1)"

# -----------------------------------------------------------------------------
# Python (optional)
# -----------------------------------------------------------------------------
if [ "$SKIP_PYTHON" = "0" ]; then
    log_info "installing Python package (editable)"
    python -m pip install -e "$REPO_ROOT" --quiet
    log_ok "Python package installed"
fi

# -----------------------------------------------------------------------------
# Rust DNS parser
# -----------------------------------------------------------------------------
log_info "building Rust DNS parser ($BUILD_PROFILE)"
mkdir -p "$REPO_ROOT/bin"
(
    cd "$REPO_ROOT/rust/dns_parser"
    cargo build $RUST_FLAGS 2>&1 | tail -5
)
RUST_TARGET_DIR="$REPO_ROOT/rust/dns_parser/target/$BUILD_PROFILE"
[ -f "$RUST_TARGET_DIR/libcitadel_dns_parser.a" ] \
    || die "Rust static lib not produced at $RUST_TARGET_DIR"
[ -f "$RUST_TARGET_DIR/libcitadel_dns_parser.so" ] \
    || log_warn "Rust cdylib not produced (was crate-type modified?)"
log_ok "Rust parser built ($(wc -c < "$RUST_TARGET_DIR/libcitadel_dns_parser.a") bytes)"

# -----------------------------------------------------------------------------
# C FPGA driver
# -----------------------------------------------------------------------------
log_info "building C FPGA driver"
CFLAGS="-O3 -std=c11 -Wall -Wextra -Wpedantic -fPIC"
if [ "$DEBUG" = "1" ]; then
    CFLAGS="-O0 -g -std=c11 -Wall -Wextra -fPIC"
fi
if [ "$WITH_XRT" = "1" ]; then
    XRT_INC="/opt/xilinx/xrt/include"
    if [ ! -d "$XRT_INC" ]; then
        die "XRT requested but $XRT_INC not found; install Xilinx Runtime"
    fi
    CFLAGS="$CFLAGS -DHAVE_XRT -I$XRT_INC"
    log_ok "XRT backend enabled"
fi

pushd "$REPO_ROOT/c/fpga_vdf" >/dev/null
    gcc $CFLAGS -c fpga_vdf.c  -o fpga_vdf.o
    gcc $CFLAGS -c montgomery.c -o montgomery.o
    ar rcs libcitadel_fpga.a fpga_vdf.o montgomery.o
    [ -f libcitadel_fpga.a ] || die "C static lib not produced"
log_ok "C driver built ($(wc -c < libcitadel_fpga.a) bytes)"
popd >/dev/null

# -----------------------------------------------------------------------------
# Go resolver (with cgo linking both static libs)
# -----------------------------------------------------------------------------
log_info "building Go resolver"
(
    cd "$REPO_ROOT/go/citadel-doh"
    CGO_LDFLAGS="-L$RUST_TARGET_DIR -L$REPO_ROOT/c/fpga_vdf" \
    CGO_CFLAGS="-I$REPO_ROOT/rust/dns_parser/include -I$REPO_ROOT/c/fpga_vdf" \
    go build -tags "citadel_parser citadel_vdf" $GO_FLAGS \
        -o "$REPO_ROOT/bin/citadel-doh" \
        ./cmd/citadel-doh
)
[ -x "$REPO_ROOT/bin/citadel-doh" ] || die "Go binary not produced"
log_ok "Go resolver built ($(wc -c < "$REPO_ROOT/bin/citadel-doh") bytes)"

# -----------------------------------------------------------------------------
# Smoke test
# -----------------------------------------------------------------------------
log_info "running smoke tests"
"$REPO_ROOT/bin/citadel-doh" --version 2>/dev/null || die "citadel-doh --version failed"
log_ok "citadel-doh --version OK"

# -----------------------------------------------------------------------------
# Summary
# -----------------------------------------------------------------------------
printf '\n'
log_ok "build complete"
printf '  %-40s %s\n' "bin/citadel-doh" "$(du -h "$REPO_ROOT/bin/citadel-doh" | cut -f1)"
printf '  %-40s %s\n' "rust/dns_parser/target/$BUILD_PROFILE/" "(static + dynamic)"
printf '  %-40s %s\n' "c/fpga_vdf/libcitadel_fpga.a" "$(du -h "$REPO_ROOT/c/fpga_vdf/libcitadel_fpga.a" | cut -f1)"
printf '\n'
log_info "next steps:"
printf '  - run tests:   pytest tests/ && (cd go/citadel-doh && go test ./...)\n'
printf '  - deploy:      docker build -t citadel-doh:dev . && kubectl apply -f deploy/k8s/\n'
printf '  - dev server:  ./bin/citadel-doh --config config/default_config.yaml\n'

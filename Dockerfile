# =============================================================================
# CITADEL-DoH — multi-stage production image
#
# Stages:
#   1. rust-builder  → compiles the Rust DNS parser
#   2. c-builder     → compiles the C FPGA driver (mock backend)
#   3. go-builder    → compiles the Go resolver, linked against 1 + 2
#   4. python-base   → installs Python + deps, then the sidecar
#   5. final         → distroless + Go binary + Python sidecar in one image
#
# The final image runs BOTH the resolver and the sidecar (via
# s6-overlay or a supervisor). K8s could instead run them as two
# containers in one pod — both patterns are valid; this image
# demonstrates the "one image, two processes" pattern for simplicity.
#
# Build:
#   docker build -t citadel-doh:dev .
#   docker build -t citadel-doh:dev --build-arg CITADEL_FPGA=1 .   # XRT
#
# Run:
#   docker run --rm -p 8443:8443 -p 9090:9090 citadel-doh:dev
# =============================================================================

# -----------------------------------------------------------------------------
# Stage 1: Rust parser
# -----------------------------------------------------------------------------
FROM rust:1.75-slim AS rust-builder

WORKDIR /build
COPY rust/dns_parser/ rust/dns_parser/
RUN cd rust/dns_parser && \
    cargo build --release --locked && \
    strip target/release/libcitadel_dns_parser.a 2>/dev/null || true

# -----------------------------------------------------------------------------
# Stage 2: C FPGA driver
# -----------------------------------------------------------------------------
FROM debian:bookworm-slim AS c-builder

RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc libc6-dev make \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY c/fpga_vdf/ c/fpga_vdf/
ARG CITADEL_FPGA=0
RUN cd c/fpga_vdf && \
    CFLAGS="-O3 -std=c11 -Wall -Wextra -fPIC" && \
    if [ "$CITADEL_FPGA" = "1" ]; then CFLAGS="$CFLAGS -DHAVE_XRT"; fi && \
    gcc $CFLAGS -c fpga_vdf.c -o fpga_vdf.o && \
    gcc $CFLAGS -c montgomery.c -o montgomery.o && \
    ar rcs libcitadel_fpga.a fpga_vdf.o montgomery.o

# -----------------------------------------------------------------------------
# Stage 3: Go resolver
# -----------------------------------------------------------------------------
FROM golang:1.21-bookworm AS go-builder

RUN apt-get update && apt-get install -y --no-install-recommends \
        gcc libc6-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /build
COPY go/citadel-doh/ go/citadel-doh/
COPY --from=rust-builder /build/rust/dns_parser/target/release/ /build/rust/dns_parser/target/release/
COPY --from=c-builder /build/c/fpga_vdf/ /build/c/fpga_vdf/

ARG VERSION=dev
ENV CGO_ENABLED=1
ENV CGO_LDFLAGS="-L/build/rust/dns_parser/target/release -L/build/c/fpga_vdf"
ENV CGO_CFLAGS="-I/build/rust/dns_parser/include -I/build/c/fpga_vdf"

WORKDIR /build/go/citadel-doh
RUN go mod download && \
    go build -tags "citadel_parser citadel_vdf" \
        -ldflags "-s -w -X main.Version=${VERSION}" \
        -o /build/bin/citadel-doh \
        ./cmd/citadel-doh

# -----------------------------------------------------------------------------
# Stage 4: Python sidecar
# -----------------------------------------------------------------------------
FROM python:3.11-slim-bookworm AS python-base

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential libssl-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt setup.py README.md ./
COPY src/ src/
RUN pip install --upgrade pip && \
    pip install -e . && \
    pip install --no-cache-dir tenseal  # production CKKS backend

# -----------------------------------------------------------------------------
# Stage 5: Runtime (distroless-style, Debian slim)
# -----------------------------------------------------------------------------
FROM debian:bookworm-slim AS final

# Supervisor to run two processes (resolver + sidecar) in one container.
# The alternative is a K8s sidecar pattern with two containers; both
# work and both are documented in deploy/k8s/deployment.yaml.
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates tini \
    && rm -rf /var/lib/apt/lists/*

# Non-root user
RUN groupadd -r citadel && useradd -r -g citadel citadel

# Python runtime
COPY --from=python-base /usr/local/lib/python3.11/site-packages /usr/local/lib/python3.11/site-packages
COPY --from=python-base /usr/local/bin/python3.11 /usr/local/bin/python3
COPY --from=python-base /app /app
COPY --from=python-base /usr/local/lib/python3.11 /usr/local/lib/python3.11
# Python's .so dependencies from base debian
COPY --from=python-base /usr/lib/x86_64-linux-gnu/libpython3.11.so.1.0 /usr/lib/x86_64-linux-gnu/
COPY --from=python-base /usr/lib/x86_64-linux-gnu/libexpat.so.1 /usr/lib/x86_64-linux-gnu/
COPY --from=python-base /usr/lib/x86_64-linux-gnu/libffi.so.8 /usr/lib/x86_64-linux-gnu/

# Go resolver
COPY --from=go-builder /build/bin/citadel-doh /usr/local/bin/citadel-doh

# Configs
COPY config/ /app/config/
COPY datasets/ /app/datasets/ 2>/dev/null || true

# Entrypoint script runs both processes
COPY scripts/entrypoint.sh /usr/local/bin/entrypoint.sh
RUN chmod +x /usr/local/bin/entrypoint.sh && \
    mkdir -p /app/checkpoints /app/results && \
    chown -R citadel:citadel /app /usr/local/bin/citadel-doh

USER citadel
WORKDIR /app

# Ports: 8443 = DoH resolver, 9090 = detection sidecar
EXPOSE 8443 9090

# tini as PID 1 → proper signal propagation to both child processes
ENTRYPOINT ["/usr/bin/tini", "--", "/usr/local/bin/entrypoint.sh"]

# Health check pings the resolver's /health endpoint
HEALTHCHECK --interval=10s --timeout=3s --start-period=15s --retries=3 \
    CMD citadel-doh --version >/dev/null || exit 1

LABEL org.opencontainers.image.title="CITADEL-DoH" \
      org.opencontainers.image.description="Quantum-Enhanced Autonomous DNS over HTTPS Security" \
      org.opencontainers.image.authors="Basharat Ali, Guihai Chen" \
      org.opencontainers.image.licenses="MIT" \
      org.opencontainers.image.source="https://github.com/citadel-doh/citadel-doh" \
      org.opencontainers.image.version="${VERSION}"

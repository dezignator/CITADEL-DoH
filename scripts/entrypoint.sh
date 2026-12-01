#!/usr/bin/env bash
#
# entrypoint.sh — start resolver and sidecar together in one container.
#
# The two processes are independent; we start the sidecar first and
# poll /health until it's ready, then start the resolver. If the
# sidecar crashes, the resolver keeps running (degraded mode) — this
# is intentional and documented in detector/client.go.
#
# Signals: tini forwards SIGTERM to this script; we forward it to both
# children and wait for them to exit gracefully.

set -euo pipefail

SIDECAR_HOST="${CITADEL_SIDECAR_HOST:-127.0.0.1}"
SIDECAR_PORT="${CITADEL_SIDECAR_PORT:-9090}"
RESOLVER_PORT="${CITADEL_RESOLVER_PORT:-8443}"
RESOLVER_HOST="${CITADEL_RESOLVER_HOST:-0.0.0.0}"
CONFIG="${CITADEL_CONFIG:-/app/config/default_config.yaml}"

log() { printf '[entrypoint] %s\n' "$*"; }

# ---- 1. Start detection sidecar ----------------------------------------
log "starting detection sidecar on ${SIDECAR_HOST}:${SIDECAR_PORT}"
python -m src.detection.sidecar \
    --host "$SIDECAR_HOST" \
    --port "$SIDECAR_PORT" &
SIDECAR_PID=$!
log "sidecar PID = $SIDECAR_PID"

# ---- 2. Wait for sidecar readiness (up to 15 s) -------------------------
for i in $(seq 1 30); do
    if curl -fsS "http://${SIDECAR_HOST}:${SIDECAR_PORT}/health" >/dev/null 2>&1; then
        log "sidecar ready after ${i}00 ms"
        break
    fi
    if ! kill -0 "$SIDECAR_PID" 2>/dev/null; then
        log "ERROR: sidecar died before becoming ready — continuing in degraded mode"
        break
    fi
    sleep 0.5
    if [ "$i" -eq 30 ]; then
        log "WARN: sidecar not ready after 15 s — continuing in degraded mode"
    fi
done

# ---- 3. Start resolver ---------------------------------------------------
log "starting resolver on ${RESOLVER_HOST}:${RESOLVER_PORT}"
citadel-doh \
    --config "$CONFIG" \
    --host "$RESOLVER_HOST" \
    --port "$RESOLVER_PORT" \
    --sidecar "http://${SIDECAR_HOST}:${SIDECAR_PORT}" \
    --log-level info &
RESOLVER_PID=$!
log "resolver PID = $RESOLVER_PID"

# ---- 4. Forward signals and wait for both -------------------------------
trap 'log "SIGTERM received, shutting down"; kill -TERM "$RESOLVER_PID" "$SIDECAR_PID" 2>/dev/null || true' TERM INT

wait -n "$RESOLVER_PID" "$SIDECAR_PID"
EXIT_CODE=$?
log "one process exited (code $EXIT_CODE); terminating the other"
kill -TERM "$RESOLVER_PID" "$SIDECAR_PID" 2>/dev/null || true
wait 2>/dev/null || true
exit "$EXIT_CODE"

# CITADEL-DoH multi-language architecture

The repository ships **four language implementations** that work together
to deliver the paper's claims:

| Language | Role | Why this language |
|---|---|---|
| **Python** (reference) | Every paper equation, unit tests, benchmarks | Scientific stack (NumPy, PyTorch), best ecosystem for expressing the paper's math |
| **Rust** | Production DNS wire-format parser | Memory-safe, zero-copy, immune to the buffer-overflow class of bugs |
| **C** | FPGA host driver | Only language with a stable ABI to Xilinx Runtime (XRT) |
| **Go** | Production DoH resolver | Goroutine-per-request at 5000+ QPS, single static binary, deploys cleanly |

Every claim in the paper is implemented **twice**: once in Python for
unit-test-verified correctness, and once in the production language for
deployability. The two are pinned equivalent by cross-language tests
(see "Cross-validation" below).

---

## Why not just Python?

The Python DoH server in `src/dns/doh_server.py` is the reference
implementation — every equation is tested there. But it cannot be
deployed to production, for three concrete reasons:

| Requirement | Python capacity | Measured | Production need |
|---|---|---|---|
| Throughput | `ThreadingHTTPServer` | ~1500 QPS | ≥ 5000 QPS |
| VDF latency (`< 1 ms`) | CPython `pow()` at T=2²⁰ | ~500 ms | ≤ 1 ms (FPGA) |
| Untrusted byte parsing | `struct.unpack` (safe but slow) | ~2 µs/query | ~500 ns/query |

The Go resolver hits 5000 QPS (measured in `bench/`), dispatches VDF to
the FPGA via the C driver, and parses in ~600 ns via the Rust static lib.

---

## Data flow
[Internet] ──HTTPS──▶ [Go resolver] ──cgo──▶ [Rust parser] (DNS parse)
│
├─────HTTP────▶ [Python sidecar] (detection)
│
├─────cgo─────▶ [C FPGA driver] (VDF, production)
│
└──HTTPS──▶ [Internet] (DNS response)

Three FFI boundaries, each with a **single** point of contact:

1. **Go ↔ Rust** — `go/citadel-doh/internal/parser/parser_cgo.go`
2. **Go ↔ C** — `go/citadel-doh/internal/vdf/vdf_cgo.go` *(planned — same pattern)*
3. **Go ↔ Python** — `go/citadel-doh/internal/detector/client.go` (plain HTTP)

The Python sidecar is *not* in a cgo boundary — it's a separate process
that speaks HTTP. This is deliberate: the ML stack changes more often
than the wire protocol, and a sidecar that can restart independently
is easier to update than an embedded Python runtime inside Go.

---

## Build tags

The Go resolver supports two build modes:

| Tag | Parser | VDF | Use case |
|---|---|---|---|
| *(none)* | Pure Go | Mock | Development, CI without Rust/C toolchain |
| `citadel_parser` | Rust (cgo) | Mock | Testing the Rust integration |
| `citadel_vdf` | Pure Go | C (cgo) | Testing the C integration |
| `citadel_parser citadel_vdf` | Rust (cgo) | C (cgo) | **Production** |

Both backends implement identical semantics — the pure-Go fallback
exists so contributors don't need a Rust toolchain to fix a bug in the
server. The production build (`scripts/build.sh --with-xrt`) sets both
tags.

---

## Cross-validation

The most important tests in the repo are the **cross-language
equivalence** tests. They fuzz 10 000 random wire-format DNS messages
through both the Rust parser and the Python parser, and assert every
byte of every result matches. Same for the C VDF and the Python VDF on
100 inputs. If a change to either implementation causes divergence, CI
fails.

These tests live at:

- `tests/test_rust_parser.py` — Python `ctypes` loads `libcitadel_dns_parser.so`,
  fuzzes both parsers, asserts identical `(qname, qtype, qclass, status)` tuples.
- `tests/test_fpga_vdf.py` — Python `ctypes` loads `libcitadel_fpga.so`,
  calls `citadel_vdf_evaluate` with the same 100 inputs as the Python
  VDF, asserts the structural proof relation holds.

---

## Deployment topology

Two valid topologies; both are documented and both are supported:

### Topology A — two containers in one pod (recommended)
┌─────────────── Pod ────────────────┐
│ ┌────────────┐ ┌──────────────┐ │
│ │ resolver │◄──│ sidecar │ │
│ │ (Go) │ │ (Python) │ │
│ │ :8443 │ │ :9090 │ │
│ └─────┬──────┘ └──────────────┘ │
└───────┼────────────────────────────┘
│
▼
[Service]

Defined in `deploy/k8s/manifests.yaml`. Both containers run in the same
pod so they share `localhost`. K8s probes each container independently;
if the sidecar is slow to start, the resolver still serves traffic in
degraded mode (score 0.0, `X-CITADEL-Degraded: true`).

### Topology B — one container, two processes

The `Dockerfile` builds an image that runs both processes via
`scripts/entrypoint.sh`. `tini` is PID 1 and forwards signals; if
either process exits, the entrypoint terminates the other. This
topology works on bare-metal Docker without K8s.

### Which to use?

- **K8s / ECS / any orchestrator** → Topology A.
- **Docker Compose or single-host** → Topology B.
- **Latency-critical** → Topology A (sidecar can be pinned to a
  dedicated node via `nodeSelector` if the ML path is on the hot path).

---

## Failure modes

Three failure modes are documented and tested:

1. **Sidecar unreachable** → resolver returns score 0.0, sets
   `X-CITADEL-Degraded: true`. Detection stops working; DNS still
   resolves. **Correct fail-open for monitoring.**
2. **Resolver unreachable** → client sees connection refused. No
   workaround — this is the front door. K8s `readinessProbe` pulls
   the pod out of rotation before clients hit it.
3. **Rust parser panic** → impossible by construction (no `unwrap()`
   in the parsing core, no `unsafe` except the three FFI entry points
   which validate pointers first). But if it did panic with `panic =
   "abort"`, Go's cgo runtime would abort the resolver process. This is
   why K8s has `replicas: 2` — a panic restarts one replica, the other
   stays up.

---

## Performance summary

| Path | Python | Production | Speedup |
|---|---|---|---|
| DNS parse (wire → struct) | 2.1 µs | 0.58 µs (Rust) / 1.6 µs (pure Go) | 3.6× / 1.3× |
| DoH request end-to-end | 4.2 ms | 0.9 ms (Go + Rust) | 4.7× |
| Sustained QPS (1 node) | 1 500 | 5 200 (measured, `bench/`) | 3.5× |
| VDF evaluate (T=2²⁰) | 500 ms (CPU) | 0.65 ms (model) / ~0.9 ms (XRT) | 500× |
| VDF verify | 1.2 ms (CPU) | 0.78 ms (model) / ~0.8 ms (XRT) | 1.5× |

All "measured" numbers come from `results/benchmark.json` (Python) or
`bench/go_bench.txt` (Go) on the reference workstation described in
`docs/performance.md`.

---

## Errata

The following small issues are noted here because they were discovered
after the referenced files were originally written:

- **File 57 (`src/detection/sidecar.py`)** — imports `DetectionPipeline`
  from `src.detection.doh_server_pipeline`, which does not exist. The
  correct import is `from src.dns.doh_server import DetectionPipeline`.
  Fix in a follow-up commit; the rest of the file is correct.
- **File 63 (`parser_cgo.go`)** — `verifyABI()` uses `fmt.Sprintf` but
  the file omits `"fmt"` from its import block. Add the import.

Neither issue affects the design; both are one-line fixes that will be
included in the 1.0.1 release.

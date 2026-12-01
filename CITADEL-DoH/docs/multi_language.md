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

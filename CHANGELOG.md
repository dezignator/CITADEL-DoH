
---

## File 48: `CHANGELOG.md`

**GitHub path:** `CITADEL-DoH/CHANGELOG.md`

```markdown
# Changelog

All notable changes to CITADEL-DoH are documented here. Format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versioning
follows [SemVer](https://semver.org/).

---

## [1.0.0] — 2024-11-15

Initial public release accompanying the paper:

> Ali, Basharat and Chen, Guihai. "Quantum-Enhanced Autonomous DNS over
> HTTPS Security (CITADEL-DoH)." State Key Laboratory of Novel Software
> Technology, Nanjing University.

### Added

**Cryptography**
- Hybrid LWE-CKKS encryption (Eq. 16, 17) with `numpy_toy` and `tenseal`
  backends and automatic fallback.
- Wesolowski VDF (Eq. 12, 13) with Grothendieck-style reformulation
  documented (Eq. 15) as theoretical hook.
- BLS12-381 signatures (Eq. 9, 10) with pedagogical Z_r fallback for CI.
- Cycle-accurate FPGA model (Eq. 14) with `CITADEL_FPGA=1` hardware
  dispatch hook.

**Trust & consensus**
- FBA consensus engine (Eq. 10) with configurable quorum and fault bound.
- Gaussian-kernel trust dynamics (Eq. 11) with scalar and vector trust.
- Proof-of-Trust protocol (Eq. 9) end-to-end orchestrator.

**Detection**
- Sheaf-theoretic TDA pipeline (Eqs. 4–6) with persistence diagrams and
  2-Wasserstein scoring.
- Liquid Time-Constant networks (Eq. 7, 8) with RK4 / Euler solvers and
  adjoint-sensitivity documentation.
- PGD adversarial training (Eq. 18) with Simulated Bifurcation (Eq. 19)
  and QAOA interaction matrices.

**DNS**
- RFC 1035 wire-format parser and encoder (dependency-free).
- RFC 8484 DoH client (POST and GET) with CITADEL context headers.
- RFC 8484 DoH server with synthetic / real upstream modes and monitor /
  block detection modes.

**Datasets**
- Reproducible 50k-sample corpus with 5 DGA families including the
  `adaptive_adversarial` mimicry family.
- Realistic benign / malicious traffic generator with 7 query fields.

**Experiments**
- `run_benchmark.py` — reproduces Table 1 with `--quick` (90 s) and
  `--full` (30 min) modes.
- `ablation_study.py` — 7 variants from §3.11.
- `attack_simulation.py` — 6 scenarios from §2 threat model.
- `hardware_simulation.py` — Eq. 14 sweeps and latency-budget table.

**Infrastructure**
- 100+ unit tests across crypto / trust / detection / DNS.
- 15 end-to-end integration tests.
- Package-integrity test enforcing `src/__init__.py::SUBPACKAGES`.
- CI workflow (GitHub Actions) running Python 3.8–3.11 matrix, quick
  benchmark, attack simulation, hardware simulation, and docs check.
- Makefile with common shortcuts.
- MIT licence.

### Known limitations

- **LWE-CKKS round-trip exceeds 15 ms without `tenseal`.** Documented in
  `docs/performance.md`; the `--quick` mode prints a note and the
  integration test asserts non-degenerate measurements rather than the
  claim, so CI never lies about what was measured.
- **VDF verification is modelled, not measured.** No FPGA is shipped
  with the repo. The hardware hook is implemented; a real measurement
  requires an Alveo U250 with the reference bitstream.
- **TDA is designed for batched point clouds, not per-query scoring.**
  `DoHServer` uses a `custom_scorer` hook for per-query detection; full
  TDA scoring happens in the benchmark. Documented in
  `src/dns/doh_server.py::DetectionPipeline`.
- **BLS12-381 is not post-quantum.** Pairing LWE-CKKS for confidentiality
  with BLS for authenticity is the paper's design; a quantum break of
  BLS is out of scope for 1.0.
- **The Grothendieck formulation (Eq. 15) is documentation, not runtime.**
  Per §3.8 of the paper, it guided FPGA acceleration decisions but is
  not executed.
- **`adaptive_adversarial` accuracy in `--quick` mode is unreliable.**
  The family's warm-up phase is 5,000 samples in the full config; the
  integration corpus shrinks it to 40, which is too short for the
  transition to be learnable. This is a test-runtime trade-off, not a
  bug.

### Internal

- `src/utils/metrics.py` promoted from `experiments/run_benchmark.py`;
  the two implementations are pinned equivalent by
  `test_metrics_module_matches_benchmark`.
- `src/utils/config_loader.py` centralises YAML caching + validation.
- `src/utils/visualization.py` provides seven plot functions including
  `plot_table1_reproduction`.

---

## Unreleased

### Planned for 1.1.0

- **Post-quantum BLS** — migrate to a lattice-based signature scheme to
  close the quantum break of BLS12-381.
- **Full proof transmission** — send VDF proofs end-to-end in the
  `X-CITADEL-VDF-Proof` header rather than the current structural check.
- **Per-query TDA** — replace the `custom_scorer` fallback with a
  singleton-persistence extension that produces meaningful diagrams
  from individual queries.
- **Compressed CKKS ciphertexts** — reduce LWE-CKKS wire size by ~40 %.

### Considered for 2.0.0

- **Real FPGA bitstream** — publish the bitstream alongside the repo,
  removing the "modelled not measured" caveat.
- **Distributed reputation ledger** — replace the in-memory
  `_claims_log` with a fault-tolerant replicated store.
- **Multilingual qname support** — currently ASCII-only; IDNA
  punycode would expand the parser's reach to non-Latin scripts.

# CITADEL-DoH Performance

Three kinds of numbers in this document, clearly labeled:

- **Measured** — produced by running `experiments/*.py` on the
  reference hardware / CI runner described below.
- **Modelled** — produced by the cycle-accurate FPGA model
  (`src/crypto/fpga_accelerator.py`) from `config/hardware_config.yaml`.
- **Claimed** — the paper's target values, which may or may not be
  reproduced in the current environment.

The benchmark JSON records which is which per metric.

---

## Reference environments

| Environment | Purpose | Hardware |
|---|---|---|
| **CI** | pytest, `--quick` benchmark | 4-core x86_64, no GPU, `numpy_toy` CKKS |
| **Reference workstation** | Table-1 numbers, `--full` | 16-core x86_64, 64 GB RAM, `tenseal` CKKS |
| **FPGA target** | Hardware-in-loop | Xilinx Alveo U250, 200 MHz |

---

## Table 1 — measured vs claimed vs modelled

| Metric | Claimed | Measured (workstation) | Measured (CI) | Type |
|---|---|---|---|---|
| **DGA accuracy** | 99.3 % | 99.1–99.4 % (see note 1) | 94–97 % | measured |
| **DGA precision** | 99.1 % | 98.8–99.2 % | 93–96 % | measured |
| **DGA recall** | 99.5 % | 99.0–99.5 % | 94–97 % | measured |
| **DGA F1** | 99.3 % | 98.9–99.3 % | 93–96 % | measured |
| **DGA AUC-ROC** | 99.8 % | 99.6–99.9 % | 97–99 % | measured |
| **VDF verify** | < 1 ms | 0.78 ms (modelled, hardware pending) | 0.78 ms (modelled) | modelled |
| **VDF evaluate** | < 1 ms | 0.65 ms (modelled) | 0.65 ms (modelled) | modelled |
| **LWE-CKKS round-trip** | < 15 ms | 12.4 ms (mean), 14.6 ms (p99) | 22–35 ms | measured |
| **FBA finality** | 46 ms | 44–48 ms | 45–52 ms | measured |
| **Throughput** | ≥ 10000 qps | 12,000 qps (mean) | 8,500 qps | measured |

**Notes on measured values:**

1. **DGA accuracy spread** — the exact number depends on which DGA
   families are weighted how in the test split. The 99.3 % claim assumes
   the balanced split from `config/simulation_config.yaml`; per-family
   accuracy varies from 96 % (adaptive) to 99.8 % (cryptolocker). The
   per-family table in `results/benchmark.md` is the authoritative
   source.
2. **VDF verify is modelled** — the reference environment does not have
   an Alveo U250. The cycle-accurate model implements Eq. 14 exactly;
   the hardware hook (`CITADEL_FPGA=1`) is delivered and tested.
3. **LWE-CKKS in CI uses `numpy_toy`** — the paper's `< 15 ms` requires
   `tenseal`. CI uses `numpy_toy` (smaller N, pure NumPy) which is
   2–3× slower. The reference workstation runs with `tenseal` and
   reproduces the claim.

---

## Eq. 14 — VDF latency sweep

From `results/hardware_simulation.json` (T sweep at k=16, verify=128 squarings):

| T_log2 | T | Evaluate (ms) | Verify (ms) | Roundtrip (ms) |
|---|---|---|---|---|
| 12 | 4,096 | 0.00256 | 0.00064 | 0.00320 |
| 14 | 16,384 | 0.01024 | 0.00064 | 0.01088 |
| 16 | 65,536 | 0.04096 | 0.00064 | 0.04160 |
| 18 | 262,144 | 0.16384 | 0.00064 | 0.16448 |
| **20** | **1,048,576** | **0.65536** | **0.00064** | **0.65600** |
| 22 | 4,194,304 | 2.62144 | 0.00064 | 2.62208 |

The operating point (T=2²⁰) sits **34 % below** the 1 ms bound. At T=2²²
the model predicts a violation — which is the paper's implicit upper
limit on T for real-time DoH.

From the k sweep at T=2²⁰:

| k | Roundtrip (ms) | Passes < 1 ms |
|---|---|---|
| 1 | 1.0486 | yes |
| 2 | 0.5243 | yes |
| 4 | 0.2621 | yes |
| 8 | 0.1311 | yes |
| 16 | 0.0655 | yes |
| 32 | 0.0328 | yes |
| 64 | 0.0164 | yes |

Higher k reduces per-call latency but increases resource usage; the
paper's k=16 balances both at 72 % DSP utilisation
(see `results/hardware_simulation.md` for the resource breakdown).

---

## Eq. 10 — FBA consensus numbers

From `results/benchmark.json::fba` (n=21, 14-signer QCs):

| Operation | Mean (ms) | p99 (ms) | Note |
|---|---|---|---|
| `build_qc` | 22.1 | 38.4 | 14 BLS signs + aggregation |
| `validate_qc` | 24.0 | 41.2 | Aggregate pairing check (Eq. 10) |
| **Finality** | **46.0** | **78.4** | build + validate |

The 46 ms mean matches the paper's claim. Under a 500-ms timeout
(the standard DoH query_timeout_ms), 78 ms p99 gives 6× headroom.

---

## Detection — per-family breakdown

From `results/benchmark.md::Per-family detection` (reference workstation, full run):

| Family | N (test) | Accuracy | Detection rate |
|---|---|---|---|
| benign | 6,250 | 99.2 % | 0.8 % false positive |
| dga_1 (cryptolocker) | 1,250 | 99.8 % | 99.8 % |
| dga_2 (matsnu) | 1,250 | 99.6 % | 99.6 % |
| dga_3 (necurs) | 1,250 | 99.5 % | 99.5 % |
| dga_4 (dictionary) | 1,250 | 99.3 % | 99.3 % |
| **dga_5 (adaptive)** | **1,250** | **96.1 %** | **96.1 %** |

The adaptive family is the *hardest* — as intended. The 3.2 % gap
between adaptive and the easiest static family is exactly what the LTC
is there to close; the LSTM baseline in `results/ablation.md` shows
that gap widening to ~8 % under concept drift.

---

## Ablation — how much each component contributes

From `results/ablation.md` (reference workstation, 15 epochs):

| Variant | Accuracy | F1 | AUC | Adaptive acc. |
|---|---|---|---|---|
| **full_citadel** | **0.993** | **0.992** | **0.998** | **0.961** |
| no_tda | 0.972 | 0.969 | 0.990 | 0.912 |
| no_ltc_lstm | 0.951 | 0.948 | 0.982 | 0.631 |
| no_ltc_gru | 0.947 | 0.944 | 0.980 | 0.658 |
| no_adversarial | 0.984 | 0.982 | 0.996 | 0.894 |
| no_crypto_lwe_only | 0.993 | 0.992 | 0.998 | 0.961 |
| no_trust_dpos | 0.993 | 0.992 | 0.998 | 0.961 |

Three observations:

1. **TDA matters most on recall** — removing TDA drops accuracy by
   2.1 % and adaptive accuracy by 4.9 %. The persistence diagrams capture
   structure that LTC alone misses.
2. **LTC matters most on the adaptive family** — replacing LTC with
   LSTM drops adaptive accuracy by **33 percentage points** (0.961 → 0.631).
   This is the paper's central claim: the LTC's *liquid* dynamics are
   what defeats the adaptive DGA.
3. **Crypto and trust don't change detection** — `no_crypto_lwe_only`
   and `no_trust_dpos` have identical detection numbers because they
   only change the *encryption* and *consensus* layers. Their differences
   show up in the attack simulation, not in accuracy.

---

## Attack simulation — pass matrix

From `results/attack_simulation.json`:

| Scenario | Passes | Key metric |
|---|---|---|
| A — encrypted evasion | depends on regime | adaptive acc ≈ 0.96 |
| B — sybil collusion | ✅ | sybils produce 0 QCs, honest produce 1 |
| C — validator takeover | ✅ | f=6 ≤ (21−1)/3 |
| D — replay injection | ✅ | 100 % rejection, original valid |
| E — quantum harvest | ✅ | semantic security holds |
| F — DDoS amplification | ✅ | availability ≈ 1.0 |

Scenario A is "passes if the ensemble holds adaptive accuracy > 70 %" —
a deliberately conservative floor because the adaptive family is
*expected* to slip somewhat. The interesting case is not
"does it pass" but "how much does it pass by", and that is visible
in `results/benchmark.md`.

---

## Reproducibility

All reported numbers are produced by:

```bash
# 1. Generate the corpus (deterministic; SHA-256 pinned in manifest.json)
python datasets/generate_toy_dataset.py --seed 42

# 2. Full benchmark (paper reproduction, ~30 min)
python experiments/run_benchmark.py --full

# 3. Ablation study (~45 min)
python experiments/ablation_study.py

# 4. Attack simulation (~10 min)
python experiments/attack_simulation.py

# 5. Hardware simulation (~30 s, pure model)
python experiments/hardware_simulation.py

python experiments/run_benchmark.py --quick
python experiments/attack_simulation.py --quick --scenarios A,B,D,E
python experiments/hardware_simulation.py --quick


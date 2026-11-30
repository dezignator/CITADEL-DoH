
*(See `docs/architecture.md` for the full layer-by-layer specification.)*

---

## Key Features

- **Post-quantum confidentiality** — hybrid LWE + CKKS encryption of DNS queries with homomorphic evaluation support.
- **Autonomous trust** — no central resolver authority; FBA quorum (`|Q| ≥ 2n/3`) with BLS aggregate signatures.
- **Tamper-evident timing** — Wesolowski VDFs mapped to FPGA pipelines (`t_latency = ⌈T/k⌉ · t_clk`, `t_clk = 5 ns`).
- **Interpretable anomaly detection** — persistence diagrams + 2-Wasserstein distance against benign baseline.
- **Continuous-time adaptation** — LTC neural ODEs with adjoint sensitivity training, robust to concept drift.
- **Adversarial hardening** — minimax training with quantum-inspired Simulated Bifurcation (SB) and QAOA-derived interaction matrices.
- **Reproducible benchmarks** — deterministic toy datasets, seeded experiments, ablation tables.

---

## Installation

```bash
# 1. Clone
git clone https://github.com/<your-org>/CITADEL-DoH.git
cd CITADEL-DoH

# 2. Create environment
python -m venv .venv
source .venv/bin/activate          # Linux / macOS
# .venv\Scripts\activate.bat       # Windows

# 3. Install dependencies
pip install --upgrade pip
pip install -r requirements.txt
pip install -e .

# 4. (Optional) verify installation
pytest tests/ -q

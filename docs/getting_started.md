# Getting started with CITADEL-DoH

This is the "I just cloned the repo, what do I type?" guide. It walks
through the shortest path from clone to a working DoH server + client
round-trip, then to the full benchmark. For deeper material see
[`architecture.md`](architecture.md) and [`performance.md`](performance.md).

---

## 1. Requirements

- Python 3.8 or newer (tested on 3.8, 3.9, 3.10, 3.11)
- 16 GB RAM (8 GB will work for `--quick`)
- Linux or macOS (Windows WSL2 works)

Optional:

- `tenseal` for production CKKS (auto-detected; falls back to `numpy_toy`)
- `cupy` for GPU-accelerated LTC training (auto-detected; falls back to CPU)

---

## 2. Installation

```bash
git clone https://github.com/<your-org>/CITADEL-DoH.git
cd CITADEL-DoH

python -m venv .venv
source .venv/bin/activate        # Linux / macOS
# .venv\Scripts\activate.bat     # Windows

pip install --upgrade pip
pip install -e ".[dev]"

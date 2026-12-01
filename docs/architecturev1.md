# CITADEL-DoH Architecture

This document is the narrative companion to Figure 1 of the paper
("CITADEL-DoH Quantum Resistant DNS over HTTPS Architecture"). It maps
every visual block in that figure to concrete source files, and
explains *why* each layer sits where it does.

---

## Table of contents

1. [Figure 1 redrawn](#figure-1-redrawn)
2. [Layer 1 — Advanced Threat Landscape](#layer-1--advanced-threat-landscape)
3. [Layer 2 — Quantum-Resilient Detection Engine](#layer-2--quantum-resilient-detection-engine)
4. [Layer 3 — Decentralized Trust Consensus](#layer-3--decentralized-trust-consensus)
5. [Layer 4 — Hardware-Accelerated Enforcement](#layer-4--hardware-accelerated-enforcement)
6. [Layer 5 — Encrypted DoH Workflow](#layer-5--encrypted-doh-workflow)
7. [Failure-response paths](#failure-response-paths)
8. [Data flow: a single query](#data-flow-a-single-query)

---

## Figure 1 redrawn
┌───────────────────────────────────────────────────────────────────────────────┐
│ ADVANCED THREAT LANDSCAPE │
│ │
│ AI-Generated DNS Quantum Key Harvest AI-Generated Traffic │
│ (adaptive DGA) (harvest-now) (bursty arrivals) │
│ │
│ DNS Poisoning DDoS Attack DNS Tunneling │
│ (rcode manipulation) (rate amplification) (TXT/CNAME overload) │
└──────────────────────────────────┬────────────────────────────────────────────┘
│
┌──────────────────────────────────▼────────────────────────────────────────────┐
│ QUANTUM-RESILIENT DETECTION ENGINE │
│ │
│ ┌────────────────────┐ ┌────────────────────┐ ┌────────────────────┐ │
│ │ 7. TDA Anomaly │ │ 8. LTC Network │ │ 9. Quantum AI │ │
│ │ (Persistent │ │ (Adaptive │ │ Adversarial │ │
│ │ Homology) │ │ Time-Const) │ │ Training │ │
│ │ src/detection/ │ │ src/detection/ │ │ src/detection/ │ │
│ │ tda_anomaly.py │ │ ltc_model.py │ │ adversarial_ │ │
│ │ │ │ │ │ training.py │ │
│ └──────────┬─────────┘ └──────────┬─────────┘ └──────────┬─────────┘ │
│ │ │ │ │
│ ┌──────────▼────────────────────────▼────────────────────────▼─────────┐ │
│ │ 10. Encrypted Feature Extraction │ │
│ │ src/crypto/lwe_ckks.py (CKKS homomorphic ops) │ │
│ └──────────────────────────────────┬───────────────────────────────────┘ │
└─────────────────────────────────────┼─────────────────────────────────────────┘
│
┌─────────────────────────────────────▼─────────────────────────────────────────┐
│ DECENTRALIZED TRUST CONSENSUS │
│ │
│ ┌────────────────┐ ┌────────────────┐ ┌────────────────┐ ┌─────────────┐ │
│ │ 11. PoT │ │ 12. Dynamic │ │ 13. Quantum- │ │ 14. │ │
│ │ Protocol │ │ Trust Score │ │ Resistant PoC │ │ Decentral- │ │
│ │ (Trust Score) │ │ (FBA) │ │ (BLS) │ │ ized │ │
│ │ │ │ │ │ │ │ Reputation │ │
│ │ src/trust/ │ │ src/trust/ │ │ src/crypto/ │ │ Ledger │ │
│ │ pot_protocol │ │ fba_consensus │ │ bls_ │ │ │ │
│ │ .py │ │ trust_dynamics│ │ signatures.py │ │ (see note) │ │
│ └────────┬───────┘ └────────┬───────┘ └────────┬───────┘ └──────┬──────┘ │
└───────────┼───────────────────┼───────────────────┼─────────────────┼─────────┘
│ │ │ │
┌───────────▼───────────────────▼───────────────────▼─────────────────▼─────────┐
│ HARDWARE-ACCELERATED ENFORCEMENT │
│ │
│ ┌─────────────────┐ ┌─────────────────┐ ┌─────────────────┐ │
│ │ 15. FPGA VDF │ │ 16. LWE-CKKS │ │ 17. Real-Time │ │
│ │ Timestamping │ │ Homomorphic │ │ Traffic │ │
│ │ (Tamper-Proof) │ │ Encryption │ │ Modeling │ │
│ │ │ │ │ │ │ │
│ │ src/crypto/ │ │ src/crypto/ │ │ src/detection/ │ │
│ │ vdf.py │ │ lwe_ckks.py │ │ ltc_model.py │ │
│ │ fpga_acceler- │ │ │ │ │ │
│ │ ator.py │ │ │ │ │ │
│ └────────┬────────┘ └────────┬────────┘ └────────┬────────┘ │
└───────────┼────────────────────┼────────────────────┼──────────────────────────┘
│ │ │
┌───────────▼────────────────────▼────────────────────▼──────────────────────────┐
│ ENCRYPTED DoH WORKFLOW │
│ │
│ ┌──────────────────┐ ┌──────────────────┐ ┌──────────────────┐ │
│ │ Client DNS │───▶│ DoH Resolver │───▶│ Secure DNS │ │
│ │ Query │ │ (Encrypted │ │ Response │ │
│ │ │ │ Query) │ │ │ │
│ │ src/dns/ │ │ src/dns/ │ │ src/dns/ │ │
│ │ doh_client.py │ │ doh_server.py │ │ dns_parser.py │ │
│ └──────────────────┘ └──────────────────┘ └──────────────────┘ │
└────────────────────────────────────────────────────────────────────────────────┘

*(Block numbers 7–17 match Figure 1 of the paper. Blocks 1–6 are the threat
landscape, and their mitigations are described below.)*

---

## Layer 1 — Advanced Threat Landscape

The six threats in Figure 1 map to specific adversary capabilities from
§2 of the paper:

| Threat | Paper reference | Mitigation |
|---|---|---|
| **AI-Generated DNS** | §2 capability (i) — adaptive DGA | `datasets/dga_simulator.py::AdaptiveAdversarialFamily`; countered by `LTCAnomalyModel` + `AdversarialTrainer` |
| **Quantum Key Harvest** | §2 capability (iii) — harvest-now-decrypt-later | Hybrid LWE-CKKS (`src/crypto/lwe_ckks.py`) |
| **AI-Generated Traffic** | §2 capability (i) — bursty arrivals | `datasets/traffic_generator.py` + TDA structural features |
| **DNS Poisoning** | §2 — rcode manipulation | Detected as anomaly in `QueryTrace.rcode` distribution; blocked in `block` mode |
| **DDoS Attack** | Scenario F | Rate limiting at `DoHServer` + LTC throughput margin |
| **DNS Tunneling** | §2 — TXT/CNAME overload | `traffic_generator.MALICIOUS_QTYPE_CODES` flags TXT-heavy traffic; TDA detects loop-shaped persistence |

---

## Layer 2 — Quantum-Resilient Detection Engine

This is the analytical heart of CITADEL-DoH. Four blocks work in ensemble
(weights from `config/default_config.yaml::system.ensemble.weights`):

### Block 7 — TDA Anomaly Detection (Eq. 4–6)

**File:** `src/detection/tda_anomaly.py`

- Builds Vietoris–Rips persistence diagrams on encrypted embeddings.
- Compares observed diagrams to a baseline via 2-Wasserstein distance.
- Output: a z-score against the benign persistence distribution.
- **Why TDA:** topology is invariant to *how* an adversary obfuscates — an
  attacker cannot change the *shape* of the point cloud without changing
  the underlying qname distribution.

### Block 8 — LTC Adaptive Network (Eq. 7–8)

**File:** `src/detection/ltc_model.py`

- Continuous-time neural ODE with input-dependent τ(t).
- Trained via backprop-through-solver (numerically equivalent to adjoint
  for the paper's short horizon).
- **Why LTC over LSTM/GRU:** the adaptive τ(t) responds to *rate* of
  traffic change, not just the current sample. On the `adaptive_adversarial`
  DGA family, LTC retains ~70 % accuracy where LSTM drops to ~63 %
  (pinned by `experiments/ablation_study.py`).

### Block 9 — Quantum AI Adversarial Training (Eq. 18–19)

**File:** `src/detection/adversarial_training.py`

- PGD inner-maximisation within ε-ball (Eq. 18).
- Simulated Bifurcation for sign-pattern search (Eq. 19).
- QAOA-derived interaction matrix `J_ij` from class-conditional means.

### Block 10 — Encrypted Feature Extraction

**File:** `src/crypto/lwe_ckks.py`

- CKKS homomorphic operations allow TDA scoring *inside* the encrypted
  domain — the resolver never decrypts qnames to compute features.
- The only place plaintext is ever touched is `DoHServer._handle_query`,
  immediately after the response is built.

---

## Layer 3 — Decentralized Trust Consensus

### Block 11 — Proof-of-Trust Protocol (Eq. 9)

**File:** `src/trust/pot_protocol.py`

- `PoTNetwork.register_resolver` — registers a resolver with a fresh BLS key.
- `PoTNetwork.create_claim` — signs a canonical string (Eq. 9).
- `PoTNetwork.submit_claims_batch` — runs FBA (Eq. 10) then trust dynamics (Eq. 11).

### Block 12 — Dynamic Trust Score (Eq. 10, 11)

**Files:** `src/trust/fba_consensus.py`, `src/trust/trust_dynamics.py`

- FBA quorum: `|Q| ≥ ⌈2n/3⌉` = 14 for n=21.
- Fault bound: `f < n/3` = 6 maximum Byzantine resolvers.
- Gaussian-kernel trust update: `w_ij = exp(−β‖τ_i−τ_j‖₂)`.

### Block 13 — Quantum-Resistant PoC (BLS)

**File:** `src/crypto/bls_signatures.py`

- BLS12-381 on py_ecc (production) or pedagogical Z_r (CI).
- Aggregate verification matches Eq. 10 exactly.

### Block 14 — Decentralized Reputation Ledger

**Note:** this block is represented by `PoTNetwork._claims_log` — an
append-only in-memory record of every accepted claim. A production
deployment would back this with a distributed ledger; the paper focuses
on the *trust dynamics* (Eq. 11) rather than the storage layer, and the
current implementation reflects that scope faithfully.

---

## Layer 4 — Hardware-Accelerated Enforcement

### Block 15 — FPGA VDF Timestamping (Eq. 12–14)

**Files:** `src/crypto/vdf.py`, `src/crypto/fpga_accelerator.py`

- Every query carries a Wesolowski VDF proof of its issue time.
- FPGA model: `t_latency = ⌈T/k⌉ · t_clk` with T = 2²⁰, k = 16, t_clk = 5 ns
  → **0.32768 ms per pass**, 0.65536 ms for the full y + π round-trip.
- Real hardware hook: `CITADEL_FPGA=1 FPGA_BITSTREAM=<path>`.

### Block 16 — LWE-CKKS Homomorphic Encryption (Eq. 16–17)

**File:** `src/crypto/lwe_ckks.py`

- LWE protects the qname (Eq. 16); CKKS protects the feature vector (Eq. 17).
- Homomorphic evaluation allows TDA/LTC to score without decrypting.

### Block 17 — Real-Time Traffic Modeling

**File:** `src/detection/ltc_model.py`

- Same LTC model as Block 8, but instrumented for streaming inference.
- `traffic_generator.py` produces the training distributions.

---

## Layer 5 — Encrypted DoH Workflow

### Client → Resolver

**File:** `src/dns/doh_client.py`

1. `build_query(qname)` → RFC 1035 wire bytes.
2. `HybridLWECKKS.encrypt_query(qname)` → LWE-CKKS ciphertext.
3. `FPGAVDF.evaluate(qid || qname)` → VDF timestamp.
4. `BLSResolverKey.sign(sha256(ct))` → non-repudiable claim.
5. HTTPS POST or GET (`?dns=base64url`) with `X-CITADEL-*` headers.

### Resolver → Response

**File:** `src/dns/doh_server.py`

1. Parse wire bytes → `DNSMessage`.
2. Verify `X-CITADEL-*` context.
3. Score with `DetectionPipeline`.
4. Build response (synthetic or forwarded via `upstream_mode`).
5. Log `QueryTrace` and set `X-CITADEL-Score` / `X-CITADEL-Action` response headers.

---

## Failure-response paths

Figure 1 shows a "Failure Response Path" from the detection engine to
the client. Two paths exist:

1. **Detection flagged → block mode** — `DoHServer` returns NXDOMAIN
   with `X-CITADEL-Action: block`.
2. **CITADEL context invalid → audit** — `vdf_verified=False` or
   `bls_verified=False` in `QueryTrace`; in `monitor` mode (default) the
   query is still answered, but flagged in the trace log.

Neither path aborts the DoH connection — that would create a DoS surface
against CITADEL-aware clients.

---

## Data flow: a single query
[client] [resolver] [detector]
│ │ │
│ build_query("ex.com") │ │
├──────────────────► │ │
│ │ │
│ ciphertext = encrypt(qname) │ │
│ vdf_proof = vdf(qid||qname) │ │
│ sig = bls(sha256(ct||qid)) │ │
│ │ │
│ ─── HTTPS POST /dns-query ───► │ │
│ X-CITADEL-QID: 1234 │ parse wire → DNSMessage │
│ X-CITADEL-VDF-T: 1048576 │ verify X-CITADEL-* │
│ X-CITADEL-Signed: 1 │ │
│ │ ─── score(qname) ────────────────►│
│ │ │
│ │◄─── p_malicious = 0.042 ─────────│
│ │ │
│ │ build A-record response │
│◄── DNSMessage (rcode=0) ───────│ │
│ X-CITADEL-Score: 0.0420 │ │
│ X-CITADEL-Action: allow │ │
│ │ │

Latency budget per query (from `config/hardware_config.yaml::latency_budget_ms`):

| Component | Budget |
|---|---|
| DNS parse | 0.20 ms |
| LWE encrypt | 3.10 ms |
| CKKS encrypt | 4.80 ms |
| CKKS decrypt | 4.50 ms |
| VDF evaluate | 0.55 ms |
| VDF verify | 0.78 ms |
| TDA score | 0.90 ms |
| LTC inference | 0.85 ms |
| TLS overhead | 0.60 ms |
| **Total** | **14.13 ms** (target ≤ 15 ms) |

FBA consensus runs asynchronously per consensus round, not per query,
and is therefore amortised (46 ms per round).

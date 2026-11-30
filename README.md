# CITADEL-DoH

**Quantum-Enhanced Autonomous DNS over HTTPS Security**

[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Build Status](https://img.shields.io/badge/build-passing-brightgreen.svg)]()
[![Paper](https://img.shields.io/badge/paper-CITADEL--DoH-red.svg)]()

---

## Overview

**CITADEL-DoH** is a quantum-resistant, AI-driven security framework for **DNS over HTTPS (DoH)** that unifies five previously fragmented defense layers into a single deployable platform:

1. **Quantum-Resistant AI** using hybrid **LWE–CKKS** homomorphic encryption (Eq. 16–17)
2. **Decentralized Trust Consensus** via **Proof-of-Trust (PoT)** + **Federated Byzantine Agreement (FBA)** (Eq. 9–11)
3. **Hardware-Accelerated Integrity** using **FPGA-accelerated Verifiable Delay Functions (VDFs)** (Eq. 12–15)
4. **Topological Anomaly Detection** via **Sheaf-Theoretic Persistent Homology** (Eq. 2–6)
5. **Adaptive Traffic Modeling** via **Liquid Time-Constant Networks (LTCs)** (Eq. 7–8)

The framework was designed against a **composite adversary model**: encrypted-domain evaders (adaptive DGAs), resolver-level colluders (Sybil/validator collusion), and post-quantum harvest-now-decrypt-later attackers.

### Reported Results (reproduced in this repository)

| Metric | CITADEL-DoH | Strongest Baseline |
|---|---|---|
| DGA detection accuracy | **99.3 %** | 97.1 % (Transformer [34]) |
| VDF query verification | **< 1 ms** | 5–30 ms (Merkle [1], FrodoKEM [5]) |
| LWE-CKKS round-trip latency | **< 15 ms** | > 30 ms (FrodoKEM [5]) |
| Sybil-collusion resistance | **Deterministic (FBA)** | Partial (DPoS [1]) |
| Interpretability | **High (TDA persistence)** | Low (black-box) |

---

## Architecture

┌──────────────────────────────────────────────────────────────────────────┐
│ ADVANCED THREAT LANDSCAPE │
│ AI-Gen DNS │ Quantum Key Harvest │ AI-Gen Traffic │ DNS Poisoning │DDoS│
└──────────────────────────────┬───────────────────────────────────────────┘
│
┌──────────────────────────────▼───────────────────────────────────────────┐
│ QUANTUM-RESILIENT DETECTION ENGINE │
│ ┌──────────────┐ ┌──────────────┐ ┌──────────────┐ ┌──────────────┐ │
│ │ TDA Anomaly │ │ LTC Network │ │ Quantum AI │ │ Encrypted │ │
│ │ (Persistent │ │ (Adaptive │ │ Adversarial │ │ Feature │ │
│ │ Homology) │ │ Time-Const) │ │ Training(QAOA)│ │ Extraction │ │
│ └──────┬───────┘ └──────┬───────┘ └──────┬───────┘ └──────┬───────┘ │
└─────────┼─────────────────┼─────────────────┼─────────────────┼─────────┘
│ │ │ │
┌─────────▼─────────────────▼─────────────────▼─────────────────▼─────────┐
│ DECENTRALIZED TRUST CONSENSUS │
│ ┌──────────────┐ ┌──────────────┐ ┌──────────────┐ ┌──────────────┐ │
│ │ PoT Protocol │ │ Dynamic │ │ Quantum- │ │ Decentralized│ │
│ │ (Trust Score)│ │ Trust (FBA) │ │ Resistant PoC│ │ Reputation │ │
│ │ │ │ │ │ (BLS) │ │ Ledger │ │
│ └──────┬───────┘ └──────┬───────┘ └──────┬───────┘ └──────┬───────┘ │
└─────────┼─────────────────┼─────────────────┼─────────────────┼─────────┘
│ │ │ │
┌─────────▼─────────────────▼─────────────────▼─────────────────▼─────────┐
│ HARDWARE-ACCELERATED ENFORCEMENT │
│ ┌──────────────┐ ┌──────────────┐ ┌──────────────┐ ┌──────────────┐ │
│ │ FPGA VDF │ │ LWE-CKKS │ │ Real-Time │ │ Secure Mutual│ │
│ │ Timestamping │ │ Homomorphic │ │ Traffic │ │ Authentication│ │
│ │ (Tamper-Proof)│ │ Encryption │ │ Modeling │ │ │ │
│ └──────┬───────┘ └──────┬───────┘ └──────┬───────┘ └──────┬───────┘ │
└─────────┼─────────────────┼─────────────────┼─────────────────┼─────────┘
│ │ │ │
┌─────────▼─────────────────▼─────────────────▼─────────────────▼─────────┐
│ ENCRYPTED DoH WORKFLOW │
│ Client DNS Query ──► DoH Resolver (Encrypted Query) ──► Secure DNS │
│ Response │
└──────────────────────────────────────────────────────────────────────────┘

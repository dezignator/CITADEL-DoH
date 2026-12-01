# CITADEL-DoH Threat Model

This document formalises the adversary model from §2 of the paper and
provides two cross-references:

1. **STRIDE mapping** — which components defend against which threat class.
2. **Attack-scenario matrix** — which experiment tests each mitigation.

The paper's threat model is deliberately **composite**: no single
capability in isolation tests CITADEL's value proposition, and an
adversary that combines all three is the one the design targets.

---

## 1. The tri-partite adversary

### Capability (i) — Encrypted-domain evader

| Property | Value |
|---|---|
| Goal | Exfiltrate data / tunnel command-and-control via DNS |
| Technique | Adaptive DGA that morphs toward benign statistics mid-session |
| Detection surface | Encrypted payload + encrypted traffic shape |
| CITADEL mitigation | TDA (structural invariance) + LTC (continuous-time dynamics) |
| Paper reference | §2 "encrypted-domain adversaries", Table 1 row *Anomaly Detection* |

The canonical family is `AdaptiveAdversarialFamily` in
`datasets/dga_simulator.py` — it operates purely as cryptolocker for
`evasion_head_start = 5000` samples, then shifts to benign-mimicry at
`mutation_rate = 0.35`. A static detector learns the pre-warm-up
signature and misses the post-warm-up samples; the LTC's input-dependent
τ(t) tracks the transition.

### Capability (ii) — Resolver-level colluder

| Property | Value |
|---|---|
| Goal | Control quorum to forge trust claims or suppress detection |
| Technique | Sybil attacks, validator collusion, delegation manipulation |
| Detection surface | Consensus layer (BLS signatures, FBA quorum) |
| CITADEL mitigation | FBA quorum `≥ ⌈2n/3⌉` with BLS aggregate signatures |
| Paper reference | §2 "resolver-level adversaries", Table 1 row *Trust and Decentralization* |

The critical defense is *arithmetic*: for n=21, a Byzantine adversary
needs ≥ 14 colluding resolvers to forge a QC. `f = (n−1)//3 = 6` —
one Byzantine node more is rejected. `experiments/attack_simulation.py`
scenario B pins both directions: 7 sybils produce 0 QCs, 14 honest
nodes produce 1 QC.

### Capability (iii) — Post-quantum harvester

| Property | Value |
|---|---|
| Goal | Decrypt historical DoH traffic after quantum computers arrive |
| Technique | Passive capture of TLS + DoH ciphertext; future Shor's algorithm |
| Detection surface | Cryptographic (future cryptanalysis) |
| CITADEL mitigation | Hybrid LWE-CKKS (post-quantum assumed hard) |
| Paper reference | §2 "post-quantum adversaries", Table 1 row *Quantum Resistance* |

The defense is *forward-looking*: an adversary capturing traffic today
must wait for quantum capability to decrypt it. With LWE, that wait
becomes unbounded (no known polynomial-time quantum algorithm for
lattice-based problems). `experiments/attack_simulation.py` scenario E
verifies empirical semantic security — two encryptions of the same
qname must yield independent ciphertexts.

---

## 2. STRIDE mapping

| STRIDE class | Where it surfaces in DoH | CITADEL defense | File |
|---|---|---|---|
| **S**poofing | Attacker impersonates a resolver | BLS-signed claims + TLS + qname hash | `src/crypto/bls_signatures.py`, `src/dns/doh_client.py` |
| **T**ampering | Attacker modifies ciphertext in transit | HMAC via qname_hash; VDF timestamp ordering | `src/crypto/lwe_ckks.py`, `src/crypto/vdf.py` |
| **R**epudiation | Resolver denies signing a claim | BLS signatures are non-repudiable (Eq. 9) | `src/crypto/bls_signatures.py` |
| **I**nformation disclosure | Passive observer reads qnames | LWE-CKKS hybrid encryption | `src/crypto/lwe_ckks.py` |
| **D**enial of service | Amplification / rate exhaustion | Stateless DoH handler + LTC throughput budget | `src/dns/doh_server.py` |
| **E**levation of privilege | Attacker gains validator role | FBA fault bound `f < n/3` | `src/trust/fba_consensus.py` |

---

## 3. Attack-scenario matrix

Every mitigation is tested by a specific scenario. The matrix below is
the authoritative map from paper claim → test.

| Threat | Attack scenario | Test assertion | Reproducible number |
|---|---|---|---|
| Adaptive DGA evasion | `A_encrypted_evasion` | `adaptive_accuracy > 0.70` | ~70 % on adaptive family alone |
| Sybil collusion (7 nodes) | `B_sybil_collusion` | `sybil_qcs == 0` | 0 QCs from 7 sybils |
| Quorum honest (14 nodes) | `B_sybil_collusion` | `honest_qcs == 1` | 1 QC from 14 honest |
| Validator takeover (6 nodes) | `C_validator_takeover` | `safe == True` | f=6 ≤ (21−1)/3 |
| Replay injection | `D_replay_injection` | `rejection_rate ≥ 0.999` | 100 % over 5000 attempts (100 in CI) |
| Harvest-now-decrypt-later | `E_quantum_harvest` | `semantic_security == True` | 2 ciphertexts differ per qname |
| DDoS amplification | `F_ddos_amplification` | `availability ≥ 0.995` | Measured LTC throughput ≥ 8× attack rate |

---

## 4. Adversary capabilities assumed *absent*

CITADEL-DoH is explicitly **not** designed to defend against:

1. **Compromised client** — if the client's private key is stolen, no
   cryptographic layer recovers.
2. **Quantum break of BLS12-381** — the signature scheme is *not*
   post-quantum. §2 of the paper pairs LWE-CKKS for confidentiality with
   BLS for authenticity; a quantum break of BLS is out of scope for this
   version. See `docs/performance.md` for a note on migration path.
3. **Physical FPGA tampering** — if an attacker can read the FPGA's
   bitstream, delay parameters can be manipulated. The attack surface is
   narrower than software because the bitstream is not in the DoH path,
   but it is not zero.
4. **Correlated failures** — if 14 of 21 resolvers fail simultaneously
   (a cloud region outage, not an attack), FBA consensus cannot proceed.
   This is a liveness — not safety — failure; the system halts but does
   not produce forged QCs.

---

## 5. Trust boundaries
┌─────────────────────────────────────────────────────────────────────┐
│ CLIENT TRUST BOUNDARY │
│ ┌────────────────────────────────────────────────────────────┐ │
│ │ Client holds: │ │
│ │ • BLS private key (identity) │ │
│ │ • LWE-CKKS public key (encryption) │ │
│ │ • VDF delay parameters (T, modulus N) │ │
│ └────────────────────────────────────────────────────────────┘ │
└─────────────────────────────────┬───────────────────────────────────┘
│ HTTPS + X-CITADEL-* headers
│ (all cryptographic material
│ is transmitted or referenced here)
┌─────────────────────────────────▼───────────────────────────────────┐
│ RESOLVER TRUST BOUNDARY │
│ ┌────────────────────────────────────────────────────────────┐ │
│ │ Resolver holds: │ │
│ │ • LWE-CKKS secret key (decryption) │ │
│ │ • BLS public keyring (verification) │ │
│ │ • Trust dynamics state (τ vector) │ │
│ │ • Detection model weights │ │
│ └────────────────────────────────────────────────────────────┘ │
│ │
│ Trust-sensitive operations: │
│ • Detect (TDA+LTC scoring) — score visible to attacker via │
│ X-CITADEL-Score response header; accepted trade-off for │
│ operator transparency │
│ • Log qname plaintext — resolved qname is logged in │
│ QueryTrace; operators MUST secure their log storage │
│ • Update τ vector — only PoT-signed claims mutate τ │
└─────────────────────────────────────────────────────────────────────┘

The trust boundary makes three things explicit:

1. **The client never trusts a resolver's response without BLS
   verification.** `doh_client.py` does not currently perform end-to-end
   response verification because the reference resolver does not sign
   responses; a production deployment would add this.
2. **The resolver's plaintext qname is only seen internally.** It is
   never transmitted back to the client in encrypted form (the response
   is either synthetic or upstream-forwarded DNS bytes).
3. **Score visibility is intentional.** `X-CITADEL-Score` is a documented
   side channel so operators and clients can observe the decision; an
   adversary can also observe it, which is why `monitor` mode is the
   default and `block` mode is opt-in.

---

## 6. Threat-model drift

The paper's §2 threat model is calibrated to the state of the art
*as of publication*. Three failure modes for this document:

1. **New attack capability** — if a novel DGA family emerges that
   TDA/LTC miss, the ablation table in `results/ablation.md` will
   show it as a drop in `adaptive_accuracy`. Re-run
   `experiments/ablation_study.py` after adding the new family to
   `config/simulation_config.yaml::dga_families`.
2. **New cryptographic break** — LWE is assumed hard, but cryptanalysis
   advances. `docs/performance.md` records the LWE parameter choices
   (n=1024, q=2²⁰) and their intended security level; a parameter
   bump is a config change, not a code change.
3. **New trust model** — FBA is assumed safe under `f < n/3`. If a
   deployment uses a smaller `n_resolvers`, `FBAConsensus.__init__`
   will warn when the quorum + fault budget leaves fewer than 1 honest
   slot of slack.

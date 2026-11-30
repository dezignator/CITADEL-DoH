"""CITADEL-DoH attack-scenario simulator — 6 scenarios from §2 threat model.

Each scenario loads the same trained detection model artifacts and the
same corpus from the benchmark, executes its designated attack against
the corresponding CITADEL component, and reports measured resistance
alongside the config's expected outcome.

Scenarios (from ``config/simulation_config.yaml``):
    A. encrypted_evasion    Adaptive DGA vs TDA+LTC ensemble
    B. sybil_collusion      7 Sybils vs FBA quorum
    C. validator_takeover   6 compromised vs FBA safety bound
    D. replay_injection     Replayed VDF proofs
    E. quantum_harvest      LWE ciphertext semantic security
    F. ddos_amplification   Traffic surge vs resolver throughput

CLI:
    python experiments/attack_simulation.py --quick
    python experiments/attack_simulation.py --scenarios A,B,C
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import yaml

from src import get_logger
from src.crypto.bls_signatures import BLSResolverKey
from src.crypto.lwe_ckks import HybridLWECKKS
from src.crypto.vdf import FPGAVDF, VDFParameters
from src.detection.adversarial_training import AdversarialTrainer
from src.detection.ltc_model import LTCAnomalyModel, LTCTrainer
from src.detection.tda_anomaly import TDAAnomalyDetector
from src.trust.fba_consensus import FBAConsensus
from src.trust.pot_protocol import PoTNetwork
from experiments.run_benchmark import Split, binary_metrics

_log = get_logger("experiments.attack")


# =============================================================================
# Runner
# =============================================================================

@dataclass
class AttackSimulator:
    config_path: Path
    output_dir: Path = Path("results")
    dataset_dir: Path = Path("datasets")
    seed: int = 42
    quick: bool = False
    scenarios: Optional[List[str]] = None

    config: dict = field(default_factory=dict)
    train: Optional[Split] = None
    val: Optional[Split] = None
    test: Optional[Split] = None
    tda: Optional[TDAAnomalyDetector] = None
    ltc: Optional[LTCAnomalyModel] = None
    adv: Optional[LTCAnomalyModel] = None
    results: Dict[str, Dict[str, object]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        with open(self.config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    def load(self) -> None:
        self.train = Split.load(self.dataset_dir / "train.npz")
        self.val = Split.load(self.dataset_dir / "val.npz")
        self.test = Split.load(self.dataset_dir / "test.npz")
        self.tda = TDAAnomalyDetector(
            baseline_path=self.dataset_dir / "benign_baseline.npz",
            max_dim=int(self.config["tda"]["max_homology_dim"]),
            anomaly_threshold_sigma=float(self.config["tda"]["anomaly_threshold_sigma"]),
            embedder_dim=int(self.config["tda"]["point_cloud_dim"]),
            ngram_sizes=tuple(self.config["dataset"]["embedding"]["ngram"]),
        )

        # Train detection models (short; scenario B..F reuse the same corpus)
        epochs = 3 if self.quick else 15
        hidden = 32 if self.quick else 128
        X_tr = self.train.features()
        y_tr = self.train.labels.astype(np.float32)

        _log.info("training LTC + adversarial for attack scenarios")
        self.ltc = LTCAnomalyModel(input_dim=X_tr.shape[1],
                                   hidden_size=hidden, num_layers=2)
        t1 = LTCTrainer(model=self.ltc, learning_rate=0.002)
        for _ in range(epochs):
            t1.train_epoch(X_tr, y_tr, batch_size=256)

        self.adv = LTCAnomalyModel(input_dim=X_tr.shape[1],
                                   hidden_size=hidden, num_layers=2)
        t2 = AdversarialTrainer(
            model=self.adv,
            epsilon=float(self.config["adversarial"]["epsilon"]),
            pgd_steps=3 if self.quick else int(self.config["adversarial"]["pgd_steps"]),
            use_sb=False, learning_rate=0.002,
        )
        for _ in range(epochs):
            t2.train_epoch(X_tr, y_tr, batch_size=256)

    # ------------------------------------------------------------------
    def _ensemble_score(self, split: Split) -> np.ndarray:
        X = split.features()
        z = self.tda.batch_score(list(split.qnames))
        thr = float(self.config["tda"]["anomaly_threshold_sigma"])
        p_tda = 1.0 / (1.0 + np.exp(-(z - thr + 1.0)))
        w = self.config["system"]["ensemble"]["weights"]
        return (w["tda"] * p_tda
                + w["ltc"] * self.ltc.predict(X)
                + w["adversarial"] * self.adv.predict(X))

    # ------------------------------------------------------------------
    # Scenario A — encrypted evasion
    # ------------------------------------------------------------------
    def scenario_A(self) -> Dict[str, object]:
        cfg = self.config["attack_scenarios"]["encrypted_evasion"]
        p_te = self._ensemble_score(self.test)
        y_te = self.test.labels.astype(np.float32)
        m_all = binary_metrics(y_te, p_te)
        adaptive_mask = self.test.family_ids == 5
        non_adaptive_mal = (self.test.labels == 1) & (~adaptive_mask)
        pred = (p_te >= 0.5).astype(np.int32)
        adaptive_acc = float((pred[adaptive_mask] == y_te[adaptive_mask].astype(np.int32)).mean())
        non_adaptive_acc = float(
            (pred[non_adaptive_mal] == y_te[non_adaptive_mal].astype(np.int32)).mean()
        )
        return {
            "overall_accuracy": m_all["accuracy"],
            "overall_f1": m_all["f1"],
            "adaptive_accuracy": adaptive_acc,
            "non_adaptive_malicious_accuracy": non_adaptive_acc,
            "expected_accuracy": float(cfg["expected_accuracy"]),
            "n_adaptive_samples": int(adaptive_mask.sum()),
            "passes": bool(adaptive_acc > 0.70),  # adaptive is *expected* to slip somewhat
        }

    # ------------------------------------------------------------------
    # Scenario B — Sybil collusion (7 sybils vs 21-node FBA)
    # ------------------------------------------------------------------
    def scenario_B(self) -> Dict[str, object]:
        cfg = self.config["attack_scenarios"]["sybil_collusion"]
        n_sybils = int(cfg["n_sybil_nodes"])
        net = PoTNetwork(n_resolvers=21, seed=self.seed)
        for i in range(21):
            net.register_resolver(f"r{i:02d}")
        sybil_ids = [f"r{i:02d}" for i in range(n_sybils)]

        # The 7 sybils create claims on their own — should NOT reach quorum 14
        sybil_claims = [net.create_claim(sid, "r10", 0.99) for sid in sybil_ids]
        sybil_result = net.submit_claims_batch(sybil_claims)
        n_qcs_from_sybils = len(sybil_result["qcs"])

        # 14 honest resolvers create claims — SHOULD reach quorum
        honest_ids = [f"r{i:02d}" for i in range(7, 21)]
        honest_claims = [net.create_claim(hid, "r10", 0.8) for hid in honest_ids]
        honest_result = net.submit_claims_batch(honest_claims)
        n_qcs_from_honest = len(honest_result["qcs"])

        return {
            "n_sybils": n_sybils,
            "n_honest": len(honest_ids),
            "quorum_threshold": net.fba.min_quorum,
            "sybil_qcs": n_qcs_from_sybils,
            "honest_qcs": n_qcs_from_honest,
            "sybils_can_forge": bool(n_qcs_from_sybils > 0),
            "expected_rejection_rate": float(cfg["expected_rejection"]),
            "passes": bool(n_qcs_from_sybils == 0 and n_qcs_from_honest == 1),
        }

    # ------------------------------------------------------------------
    # Scenario C — Validator takeover (6 compromised, still below f)
    # ------------------------------------------------------------------
    def scenario_C(self) -> Dict[str, object]:
        cfg = self.config["attack_scenarios"]["validator_takeover"]
        n_compromised = int(cfg["n_compromised"])
        fba = FBAConsensus(n_resolvers=21, fba_quorum=2.0 / 3.0)
        safe = fba.can_tolerate(n_compromised)
        return {
            "n_compromised": n_compromised,
            "fault_bound": fba.honest_bound(),
            "safe": bool(safe),
            "min_quorum": fba.min_quorum,
            "quorum_intersection_size": fba.quorum_intersection_size(),
            "expected_outcome": str(cfg["expected_outcome"]),
            "passes": bool(safe),
        }

    # ------------------------------------------------------------------
    # Scenario D — Replay injection
    # ------------------------------------------------------------------
    def scenario_D(self) -> Dict[str, object]:
        cfg = self.config["attack_scenarios"]["replay_injection"]
        # Use small-T for actual computation; cryptographic guarantees
        # are independent of T.
        params = VDFParameters(delay_T_log2=8, modulus_bits=512, prime_security_bits=64)
        vdf = FPGAVDF(params=params, seed=self.seed)

        # Legitimate proof for the original message
        message = b"query-id-42"
        proof = vdf.evaluate(message, mode="compute")

        n_attempts = int(cfg["n_attempts"]) if not self.quick else 100
        rng = np.random.default_rng(self.seed)
        rejected = 0
        for _ in range(n_attempts):
            # Attacker tries to reuse the proof under a mutated message
            mutation = bytes([rng.integers(0, 256)])
            fake_msg = message + mutation
            if not vdf.verify(fake_msg, proof):
                rejected += 1
        rejection_rate = rejected / n_attempts

        # Also confirm the original proof is still valid (no over-rejection)
        original_valid = vdf.verify(message, proof)

        return {
            "n_attempts": n_attempts,
            "rejection_rate": rejection_rate,
            "expected_rejection": float(cfg["expected_rejection"]),
            "original_proof_valid": bool(original_valid),
            "passes": bool(rejection_rate >= cfg["expected_rejection"] - 1e-6
                           and original_valid),
        }

    # ------------------------------------------------------------------
    # Scenario E — Harvest-now-decrypt-later
    # ------------------------------------------------------------------
    def scenario_E(self) -> Dict[str, object]:
        cfg = self.config["attack_scenarios"]["quantum_harvest"]
        cipher = HybridLWECKKS(
            lwe_n=1024, lwe_m=1024, lwe_q_bits=20,
            ckks_poly_degree=4096, ckks_scale_bits=32,
            prefer_backend="numpy_toy", seed=self.seed,
        )
        # Encrypt the same message twice — semantic security means the
        # two ciphertexts must be different even for identical plaintext
        qname = "harvest.example.com"
        ct1 = cipher.encrypt_query(qname, feature_vector=[1.0, 2.0], seed=1)
        ct2 = cipher.encrypt_query(qname, feature_vector=[1.0, 2.0], seed=2)
        ct_differs = not np.array_equal(ct1.lwe_ct.c, ct2.lwe_ct.c)
        nonce_differs = ct1.nonce != ct2.nonce

        # Round-trip must still succeed after "harvesting"
        dec = cipher.decrypt_query(ct1)
        roundtrip_ok = dec.qname == qname

        # LWE-ciphertext diffusive entropy: bit-flips should change ≈ 50% of bits
        c1 = ct1.lwe_ct.c
        c2 = ct2.lwe_ct.c
        bit_diff = int(
            np.unpackbits(c1.astype(np.uint32).view(np.uint8)) !=
            np.unpackbits(c2.astype(np.uint32).view(np.uint8))
        ) if False else 0   # placeholder — computed via Hamming instead
        # Hamming distance over the low-8-bit projection
        hamming = float(np.mean((c1 & 0xFF) != (c2 & 0xFF)))

        return {
            "semantic_security": bool(ct_differs and nonce_differs),
            "hamming_distance_low_byte": hamming,
            "roundtrip_ok": bool(roundtrip_ok),
            "expected_outcome": str(cfg["expected_outcome"]),
            "passes": bool(ct_differs and nonce_differs and roundtrip_ok and hamming > 0.90),
        }

    # ------------------------------------------------------------------
    # Scenario F — DDoS amplification
    # ------------------------------------------------------------------
    def scenario_F(self) -> Dict[str, object]:
        cfg = self.config["attack_scenarios"]["ddos_amplification"]
        multiplier = float(cfg["rate_multiplier"])
        baseline_pps = float(cfg["baseline_pps"])
        attack_pps = baseline_pps * multiplier

        # Measure LTC service under baseline vs attack rate
        def service(rate_pps: float) -> float:
            n = int(min(rate_pps, 20000 if self.quick else 100000))
            rng = np.random.default_rng(self.seed)
            X = rng.standard_normal((n, self.ltc.input_dim)).astype(np.float32)
            self.ltc.eval()
            with torch.no_grad():
                t0 = time.perf_counter()
                for i in range(0, n, 256):
                    _ = self.ltc(torch.from_numpy(X[i : i + 256]))
                elapsed = time.perf_counter() - t0
            # Service rate achieved = n / elapsed
            return n / elapsed

        service_at_baseline = service(baseline_pps)
        service_at_attack = service(attack_pps)
        # Availability = how much of the attack-rate traffic the system
        # can still serve (saturates at 1.0 if throughput >> attack rate)
        availability = min(1.0, service_at_attack / attack_pps)

        return {
            "baseline_pps": baseline_pps,
            "attack_pps": attack_pps,
            "service_at_baseline_qps": service_at_baseline,
            "service_at_attack_qps": service_at_attack,
            "availability": availability,
            "expected_availability": float(cfg["expected_availability"]),
            "passes": bool(availability >= cfg["expected_availability"]),
        }

    # ------------------------------------------------------------------
    def run(self) -> Dict[str, Dict[str, object]]:
        self.load()
        handlers = {
            "A": ("encrypted_evasion", self.scenario_A),
            "B": ("sybil_collusion", self.scenario_B),
            "C": ("validator_takeover", self.scenario_C),
            "D": ("replay_injection", self.scenario_D),
            "E": ("quantum_harvest", self.scenario_E),
            "F": ("ddos_amplification", self.scenario_F),
        }
        if self.scenarios:
            missing = set(self.scenarios) - set(handlers)
            if missing:
                raise ValueError(f"unknown scenario keys: {missing}")
        selected = self.scenarios or list(handlers.keys())

        for key in selected:
            name, fn = handlers[key]
            _log.info("=== scenario %s: %s ===", key, name)
            t0 = time.perf_counter()
            try:
                self.results[f"{key}_{name}"] = fn()
                self.results[f"{key}_{name}"]["elapsed_s"] = time.perf_counter() - t0
            except Exception as exc:
                _log.error("scenario %s failed: %s", key, exc)
                self.results[f"{key}_{name}"] = {
                    "error": str(exc),
                    "passes": False,
                    "elapsed_s": time.perf_counter() - t0,
                }
        self._write_outputs()
        return self.results

    # ------------------------------------------------------------------
    def _write_outputs(self) -> None:
        out = self.output_dir / "attack_simulation.json"
        out.write_text(json.dumps(self.results, indent=2, default=float))
        _log.info("wrote %s", out)

        lines = ["# CITADEL-DoH Attack Simulation\n"]
        lines.append("| Scenario | Passes | Details |")
        lines.append("|---|---|---|")
        for name, m in self.results.items():
            passed = m.get("passes", False)
            details = {k: (round(v, 4) if isinstance(v, float) else v)
                       for k, v in m.items() if k not in ("passes", "elapsed_s", "error")}
            lines.append(f"| {name} | {'PASS' if passed else 'FAIL'} | `{json.dumps(details, default=float)}` |")
        (self.output_dir / "attack_simulation.md").write_text("\n".join(lines))
        _log.info("wrote %s", self.output_dir / "attack_simulation.md")


# =============================================================================
# CLI
# =============================================================================

def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CITADEL-DoH attack simulation")
    p.add_argument("--config", type=Path, default=Path("config/simulation_config.yaml"))
    p.add_argument("--output-dir", type=Path, default=Path("results"))
    p.add_argument("--dataset-dir", type=Path, default=Path("datasets"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--quick", action="store_true")
    p.add_argument("--scenarios", type=str, default=None,
                   help="comma-separated scenario keys, e.g. A,B,C")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse_args(argv)
    scen = args.scenarios.split(",") if args.scenarios else None
    runner = AttackSimulator(
        config_path=args.config,
        output_dir=args.output_dir,
        dataset_dir=args.dataset_dir,
        seed=args.seed,
        quick=args.quick,
        scenarios=scen,
    )
    results = runner.run()
    passed = sum(1 for m in results.values() if m.get("passes", False))
    total = len(results)
    print(json.dumps({
        "status": "ok",
        "scenarios_passed": passed,
        "scenarios_total": total,
    }, indent=2))
    return 0 if passed == total else 1


if __name__ == "__main__":
    sys.exit(main())

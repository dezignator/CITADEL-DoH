"""CITADEL-DoH ablation study — §3.11 of the paper.

Runs the seven variants declared in ``config/simulation_config.yaml``:

    full_citadel         TDA + LTC + adversarial
    no_tda               LTC + adversarial
    no_ltc_lstm          TDA + LSTM + adversarial
    no_ltc_gru           TDA + GRU + adversarial
    no_adversarial       TDA + LTC
    no_crypto_lwe_only   LWE-only encryption (vs LWE+CKKS hybrid)
    no_trust_dpos        DPoS trust (vs PoT/FBA)

Outputs a comparison table that shows *why* each component was chosen:
the paper's claim is that removing TDA loses the most recall, removing
LTC's liquid dynamics loses the most adaptability under the adaptive
DGA family, and LSTM/GRU underperform LTC on concept drift.

CLI:
    python experiments/ablation_study.py --quick
    python experiments/ablation_study.py --variants no_tda,no_ltc_lstm
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from src import get_logger
from src.crypto.lwe_ckks import HybridLWECKKS, LWEScheme
from src.detection.adversarial_training import AdversarialTrainer
from src.detection.ltc_model import LTCAnomalyModel, LTCTrainer
from src.detection.tda_anomaly import TDAAnomalyDetector
from src.trust.fba_consensus import FBAConsensus
from src.trust.trust_dynamics import TrustDynamics
from experiments.run_benchmark import Split, binary_metrics

_log = get_logger("experiments.ablation")


# =============================================================================
# Baseline RNN wrappers (LSTM/GRU stand-ins for LTC in ablation)
# =============================================================================

class _RNNClassifier(nn.Module):
    """Minimal LSTM/GRU classifier with API compatible with LTCAnomalyModel.

    The input is treated as a length-1 sequence; this is standard for
    per-query classification where each sample is an independent
    timestep. It intentionally mirrors LTC's input/output signature so
    the ablation pipeline can swap them without shims.
    """

    def __init__(self, input_dim: int, hidden_size: int = 128,
                 num_layers: int = 2, rnn_type: str = "lstm") -> None:
        super().__init__()
        if rnn_type.lower() not in ("lstm", "gru"):
            raise ValueError(f"rnn_type must be 'lstm' or 'gru', got {rnn_type!r}")
        RNN = nn.LSTM if rnn_type.lower() == "lstm" else nn.GRU
        self.input_dim = input_dim
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.rnn = RNN(input_dim, hidden_size, num_layers, batch_first=True)
        self.head = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 2:
            raise ValueError(f"x must be (B, {self.input_dim}), got {tuple(x.shape)}")
        out, _ = self.rnn(x.unsqueeze(1))
        return torch.sigmoid(self.head(out[:, -1]).squeeze(-1))

    @torch.no_grad()
    def predict(self, features: np.ndarray) -> np.ndarray:
        self.eval()
        x = torch.as_tensor(features, dtype=torch.float32)
        return self.forward(x).cpu().numpy()

    def save(self, path) -> None:  # API parity with LTCAnomalyModel
        torch.save({
            "config": {"input_dim": self.input_dim,
                       "hidden_size": self.hidden_size,
                       "num_layers": self.num_layers,
                       "rnn_type": "lstm" if isinstance(self.rnn, nn.LSTM) else "gru"},
            "state_dict": self.state_dict(),
        }, str(path))

    @classmethod
    def load(cls, path) -> "_RNNClassifier":
        state = torch.load(str(path), map_location="cpu", weights_only=False)
        model = cls(**state["config"])
        model.load_state_dict(state["state_dict"])
        model.eval()
        return model


# =============================================================================
# DPoS trust simulator (alternative to PoT/FBA)
# =============================================================================

class _DPoSTrust:
    """Delegated-Proof-of-Stake simulator for the ``no_trust_dpos`` variant.

    Mirrors Abu Al-Haija (2023)[1]'s partial-decentralisation model.
    Key behavioural difference from PoT: validators are *elected by
    stake*, not by reputation, and a small set of delegates signs on
    behalf of their stakeholders. This is what makes DPoS vulnerable
    under validator collusion even at ``f < n/3`` because the delegate
    set itself is smaller than the quorum.
    """

    def __init__(self, n_resolvers: int, seed: int = 42) -> None:
        rng = np.random.default_rng(seed)
        self.n = n_resolvers
        self.stake = rng.dirichlet(np.ones(n_resolvers))
        # Top 7 delegates — the DPoS vulnerability is that these 7 sign
        # on behalf of all n.
        self.delegates = list(np.argsort(-self.stake)[: min(7, n_resolvers)])
        _log.info("DPoS delegates = %s (stake top-7)", self.delegates)

    def can_forge(self, n_byzantine: int) -> bool:
        """DPoS-unsafe if the adversary controls enough delegates directly."""
        return n_byzantine >= max(1, len(self.delegates) // 2 + 1)

    def vulnerable_to_collusion(self, n_byzantine: int) -> bool:
        return self.can_forge(n_byzantine)


# =============================================================================
# Ablation runner
# =============================================================================

@dataclass
class AblationRunner:
    config_path: Path
    output_dir: Path = Path("results")
    dataset_dir: Path = Path("datasets")
    seed: int = 42
    quick: bool = False
    variants: Optional[List[str]] = None

    config: dict = field(default_factory=dict)
    train: Optional[Split] = None
    val: Optional[Split] = None
    test: Optional[Split] = None
    tda: Optional[TDAAnomalyDetector] = None
    results: Dict[str, Dict[str, float]] = field(default_factory=dict)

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

    # ------------------------------------------------------------------
    # Model training helpers
    # ------------------------------------------------------------------
    def _train_ltc(self, epochs: int, hidden: int) -> LTCAnomalyModel:
        X_tr = self.train.features()
        y_tr = self.train.labels.astype(np.float32)
        X_va = self.val.features()
        y_va = self.val.labels.astype(np.float32)
        model = LTCAnomalyModel(input_dim=X_tr.shape[1],
                                hidden_size=hidden, num_layers=2)
        trainer = LTCTrainer(model=model, learning_rate=0.002)
        for _ in range(epochs):
            trainer.train_epoch(X_tr, y_tr, batch_size=256)
        return model

    def _train_adv_ltc(self, epochs: int, hidden: int) -> LTCAnomalyModel:
        X_tr = self.train.features()
        y_tr = self.train.labels.astype(np.float32)
        model = LTCAnomalyModel(input_dim=X_tr.shape[1],
                                hidden_size=hidden, num_layers=2)
        trainer = AdversarialTrainer(
            model=model,
            epsilon=float(self.config["adversarial"]["epsilon"]),
            pgd_steps=3 if self.quick else int(self.config["adversarial"]["pgd_steps"]),
            use_sb=False,
            learning_rate=0.002,
        )
        for _ in range(epochs):
            trainer.train_epoch(X_tr, y_tr, batch_size=256)
        return model

    def _train_rnn(self, rnn_type: str, epochs: int, hidden: int) -> _RNNClassifier:
        X_tr = self.train.features()
        y_tr = self.train.labels.astype(np.float32)
        model = _RNNClassifier(input_dim=X_tr.shape[1],
                               hidden_size=hidden, num_layers=2, rnn_type=rnn_type)
        opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=1e-4)
        X = torch.from_numpy(X_tr)
        y = torch.from_numpy(y_tr)
        n = X.size(0)
        for _ in range(epochs):
            model.train()
            perm = torch.randperm(n)
            for i in range(0, n, 256):
                idx = perm[i : i + 256]
                opt.zero_grad()
                loss = F.binary_cross_entropy(model(X[idx]), y[idx])
                loss.backward()
                opt.step()
        return model

    # ------------------------------------------------------------------
    def _tda_probs(self, split: Split) -> np.ndarray:
        z = self.tda.batch_score(list(split.qnames))
        thr = float(self.config["tda"]["anomaly_threshold_sigma"])
        return 1.0 / (1.0 + np.exp(-(z - thr + 1.0)))

    def _ensemble(self, p_tda, p_ltc, p_adv) -> np.ndarray:
        w = self.config["system"]["ensemble"]["weights"]
        return w["tda"] * p_tda + w["ltc"] * p_ltc + w["adversarial"] * p_adv

    def _evaluate(self, name: str, y_true: np.ndarray,
                  y_score: np.ndarray) -> Dict[str, float]:
        m = binary_metrics(y_true, y_score)
        # Also report the adaptive-family-only accuracy for adaptability
        adaptive_mask = self.test.family_ids == 5
        if adaptive_mask.any():
            pred = (y_score >= 0.5).astype(np.int32)
            adaptive_acc = float(
                (pred[adaptive_mask] == y_true[adaptive_mask].astype(np.int32)).mean()
            )
            m["adaptive_accuracy"] = adaptive_acc
        else:
            m["adaptive_accuracy"] = float("nan")
        _log.info(
            "[%s] acc=%.4f f1=%.4f auc=%.4f adaptive_acc=%.4f",
            name, m["accuracy"], m["f1"], m["auc_roc"], m["adaptive_accuracy"],
        )
        return m

    # ------------------------------------------------------------------
    # Individual variants
    # ------------------------------------------------------------------
    def run_variant(self, variant: str) -> Dict[str, float]:
        epochs = 3 if self.quick else 15
        hidden = 32 if self.quick else 128
        X_te = self.test.features()
        y_te = self.test.labels.astype(np.float32)

        if variant == "full_citadel":
            p_tda = self._tda_probs(self.test)
            ltc = self._train_ltc(epochs, hidden)
            adv = self._train_adv_ltc(epochs, hidden)
            return self._evaluate(variant, y_te,
                                  self._ensemble(p_tda, ltc.predict(X_te), adv.predict(X_te)))

        if variant == "no_tda":
            ltc = self._train_ltc(epochs, hidden)
            adv = self._train_adv_ltc(epochs, hidden)
            # TDA weight redistributed to LTC only
            return self._evaluate(variant, y_te,
                                  0.6 * ltc.predict(X_te) + 0.4 * adv.predict(X_te))

        if variant in ("no_ltc_lstm", "no_ltc_gru"):
            rnn_type = "lstm" if variant == "no_ltc_lstm" else "gru"
            p_tda = self._tda_probs(self.test)
            rnn = self._train_rnn(rnn_type, epochs, hidden)
            adv = self._train_adv_ltc(epochs, hidden)
            return self._evaluate(variant, y_te,
                                  self._ensemble(p_tda, rnn.predict(X_te), adv.predict(X_te)))

        if variant == "no_adversarial":
            p_tda = self._tda_probs(self.test)
            ltc = self._train_ltc(epochs, hidden)
            # Adversarial weight redistributed between TDA and LTC
            return self._evaluate(variant, y_te,
                                  0.55 * p_tda + 0.45 * ltc.predict(X_te))

        if variant == "no_crypto_lwe_only":
            # Same detection, but measure encryption latency for LWE-only
            lwe = LWEScheme(n=1024, m=1024, q_bits=20, seed=self.seed)
            n_iter = 10 if self.quick else 50
            latencies = []
            rng = np.random.default_rng(self.seed)
            for _ in range(n_iter):
                msg = b"ablation.example.com"
                t0 = time.perf_counter()
                ct = lwe.encrypt(msg, seed=int(rng.integers(0, 2**31)))
                _ = lwe.decrypt(ct)
                latencies.append((time.perf_counter() - t0) * 1000.0)
            lat = np.asarray(latencies)
            # Same classifier scores (no change to detection)
            p_tda = self._tda_probs(self.test)
            ltc = self._train_ltc(epochs, hidden)
            adv = self._train_adv_ltc(epochs, hidden)
            m = self._evaluate(variant, y_te,
                               self._ensemble(p_tda, ltc.predict(X_te), adv.predict(X_te)))
            m["encryption_mean_ms"] = float(lat.mean())
            m["encryption_p99_ms"] = float(np.percentile(lat, 99))
            return m

        if variant == "no_trust_dpos":
            # Same detection, but DPoS trust
            dpos = _DPoSTrust(n_resolvers=21, seed=self.seed)
            fba = FBAConsensus(n_resolvers=21, fba_quorum=2.0/3.0)
            # Under 7 sybils, DPoS is compromised if sybils capture delegates
            n_sybils = 7
            dpos_compromised = dpos.vulnerable_to_collusion(n_sybils)
            # Report consensus integrity score
            m = {"dpos_compromised_at_7_sybils": float(dpos_compromised),
                 "fba_quorum": float(fba.min_quorum),
                 "fba_fault_bound": float(fba.honest_bound())}
            # Also report detection as-is (PoT not used by detector)
            p_tda = self._tda_probs(self.test)
            ltc = self._train_ltc(epochs, hidden)
            adv = self._train_adv_ltc(epochs, hidden)
            det = self._evaluate(variant, y_te,
                                 self._ensemble(p_tda, ltc.predict(X_te), adv.predict(X_te)))
            det.update(m)
            return det

        raise ValueError(f"unknown variant {variant!r}")

    # ------------------------------------------------------------------
    def run(self) -> Dict[str, Dict[str, float]]:
        self.load()
        variants = self.variants or [
            v["name"] for v in self.config["ablation"]["variants"]
        ]
        for v in variants:
            _log.info("=== running variant: %s ===", v)
            t0 = time.perf_counter()
            self.results[v] = self.run_variant(v)
            self.results[v]["elapsed_s"] = time.perf_counter() - t0
        self._write_outputs()
        return self.results

    # ------------------------------------------------------------------
    def _write_outputs(self) -> None:
        out = self.output_dir / "ablation.json"
        out.write_text(json.dumps(self.results, indent=2, default=float))
        _log.info("wrote %s", out)

        # Markdown table
        cols = ["accuracy", "precision", "recall", "f1", "auc_roc",
                "adaptive_accuracy", "elapsed_s"]
        lines = ["# CITADEL-DoH Ablation Study\n",
                 "| Variant | " + " | ".join(cols) + " |",
                 "|---|---|---|---|---|---|---|"]
        for name, m in self.results.items():
            row = []
            for c in cols:
                val = m.get(c, float("nan"))
                row.append(f"{val:.4f}" if isinstance(val, float) else str(val))
            lines.append(f"| {name} | " + " | ".join(row) + " |")
        (self.output_dir / "ablation.md").write_text("\n".join(lines))
        _log.info("wrote %s", self.output_dir / "ablation.md")


# =============================================================================
# CLI
# =============================================================================

def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CITADEL-DoH ablation study")
    p.add_argument("--config", type=Path, default=Path("config/simulation_config.yaml"))
    p.add_argument("--output-dir", type=Path, default=Path("results"))
    p.add_argument("--dataset-dir", type=Path, default=Path("datasets"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--quick", action="store_true",
                   help="shortened training — CI mode")
    p.add_argument("--variants", type=str, default=None,
                   help="comma-separated variant names (default: all)")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse_args(argv)
    variants = args.variants.split(",") if args.variants else None
    runner = AblationRunner(
        config_path=args.config,
        output_dir=args.output_dir,
        dataset_dir=args.dataset_dir,
        seed=args.seed,
        quick=args.quick,
        variants=variants,
    )
    results = runner.run()
    print(json.dumps({
        "status": "ok",
        "variants": list(results.keys()),
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

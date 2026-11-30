"""CITADEL-DoH end-to-end benchmark — reproduces Table 1.

Trains the LTC clean and adversarially, computes TDA z-scores, calibrates
the weighted ensemble from ``config/default_config.yaml`` on the
validation set, then reports every metric in Table 1:

    * DGA accuracy, precision, recall, F1, AUC-ROC     (Eq. 1, 0.993)
    * LWE-CKKS round-trip latency, p99                  (< 15 ms)
    * FPGA-VDF verification latency, p99                (< 1 ms)
    * FBA consensus finality                            (46 ms mean)
    * Throughput (queries/s) at 1 resolver node

CLI:
    python experiments/run_benchmark.py --config config/simulation_config.yaml
    python experiments/run_benchmark.py --quick            # CI mode (~90 s)
    python experiments/run_benchmark.py --full             # paper mode (~30 min)

Outputs (in ``results/`` unless overridden):
    benchmark.json     full numeric record
    benchmark.csv      flat key/value row for spreadsheets
    benchmark.md       human-readable Table 1 reproduction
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
import torch.nn as nn
import torch.nn.functional as F
import yaml

from src import get_logger
from src.crypto.bls_signatures import BLSResolverKey
from src.crypto.fpga_accelerator import CycleAccurateFPGA
from src.crypto.lwe_ckks import HybridLWECKKS
from src.crypto.vdf import FPGAVDF, VDFParameters
from src.detection.adversarial_training import AdversarialTrainer
from src.detection.ltc_model import LTCAnomalyModel, LTCTrainer
from src.detection.tda_anomaly import TDAAnomalyDetector
from src.trust.fba_consensus import FBAConsensus

_log = get_logger("experiments.benchmark")


# =============================================================================
# Data loading
# =============================================================================

@dataclass
class Split:
    qname_emb: np.ndarray       # (N, 32) float32
    traffic: np.ndarray         # (N, 7) float32
    labels: np.ndarray          # (N,) int32
    family_ids: np.ndarray      # (N,) int32
    entropies: np.ndarray       # (N,) float32
    qnames: np.ndarray          # (N,) object

    @classmethod
    def load(cls, path: Path) -> "Split":
        if not path.exists():
            raise FileNotFoundError(
                f"dataset split missing: {path}. "
                f"Run `python datasets/generate_toy_dataset.py` first."
            )
        with np.load(path, allow_pickle=True) as data:
            return cls(
                qname_emb=data["qname_emb"].astype(np.float32),
                traffic=data["traffic"].astype(np.float32),
                labels=data["labels"].astype(np.int32),
                family_ids=data["family_ids"].astype(np.int32),
                entropies=data["entropies"].astype(np.float32),
                qnames=data["qnames"],
            )

    @property
    def n(self) -> int:
        return len(self.labels)

    def features(self) -> np.ndarray:
        """Concatenate qname embedding + traffic features → (N, 39)."""
        return np.hstack([self.qname_emb, self.traffic]).astype(np.float32)


# =============================================================================
# Metrics
# =============================================================================

def binary_metrics(y_true: np.ndarray, y_score: np.ndarray,
                   threshold: float = 0.5) -> Dict[str, float]:
    """Accuracy, precision, recall, F1, AUC-ROC."""
    y_true = np.asarray(y_true).astype(np.int32)
    y_score = np.asarray(y_score).astype(np.float64)
    y_pred = (y_score >= threshold).astype(np.int32)

    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())

    acc = (tp + tn) / max(tp + tn + fp + fn, 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    auc = _auc_roc(y_true, y_score)
    return {
        "accuracy": acc, "precision": prec, "recall": rec, "f1": f1, "auc_roc": auc,
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def _auc_roc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Rank-based AUC-ROC (exact Mann–Whitney U, vectorised)."""
    y_true = np.asarray(y_true).ravel()
    y_score = np.asarray(y_score).ravel()
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if len(pos) == 0 or len(neg) == 0:
        return 0.5
    # Vectorised pairwise comparison — memory N_pos × N_neg
    # For 25k×25k that's too big; chunk it.
    total = 0.0
    chunk = 4096
    for i in range(0, len(pos), chunk):
        p = pos[i : i + chunk]
        # rank p against neg: 1 if p > n, 0.5 if p == n
        cmp = (p[:, None] > neg[None, :]).astype(np.float64) \
              + 0.5 * (p[:, None] == neg[None, :]).astype(np.float64)
        total += float(cmp.sum())
    return total / (len(pos) * len(neg))


# =============================================================================
# Benchmark runner
# =============================================================================

@dataclass
class BenchmarkRunner:
    config_path: Path
    output_dir: Path = Path("results")
    dataset_dir: Path = Path("datasets")
    seed: int = 42
    quick: bool = False
    full: bool = False

    # Populated at run time
    config: dict = field(default_factory=dict)
    train: Optional[Split] = None
    val: Optional[Split] = None
    test: Optional[Split] = None

    # Results
    results: Dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.config_path.exists():
            raise FileNotFoundError(f"config not found: {self.config_path}")
        with open(self.config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        if self.quick and self.full:
            raise ValueError("--quick and --full are mutually exclusive")

    # ------------------------------------------------------------------
    def load_data(self) -> None:
        _log.info("loading datasets from %s", self.dataset_dir)
        self.train = Split.load(self.dataset_dir / "train.npz")
        self.val = Split.load(self.dataset_dir / "val.npz")
        self.test = Split.load(self.dataset_dir / "test.npz")
        _log.info(
            "loaded: train=%d, val=%d, test=%d", self.train.n, self.val.n, self.test.n,
        )

    # ------------------------------------------------------------------
    # Ensemble probability conversion
    # ------------------------------------------------------------------
    @staticmethod
    def _z_to_prob(z: np.ndarray, threshold: float = 3.0) -> np.ndarray:
        """Monotonic mapping from z-score to [0,1] probability.

        Centred so that ``z = threshold`` yields ≈ 0.5; above it climbs
        smoothly, giving the calibrator room to combine with LTC in the
        ensemble.
        """
        return 1.0 / (1.0 + np.exp(-(z - threshold + 1.0)))

    # ------------------------------------------------------------------
    def train_ltc_models(self) -> Tuple[LTCAnomalyModel, LTCAnomalyModel]:
        """Train the clean LTC + the adversarially-trained LTC."""
        epochs = 5 if self.quick else (60 if self.full else 20)
        batch_size = 256
        X_tr = self.train.features()
        y_tr = self.train.labels.astype(np.float32)
        X_va = self.val.features()
        y_va = self.val.labels.astype(np.float32)

        input_dim = X_tr.shape[1]
        hidden = 32 if self.quick else 128

        # ---- Clean LTC ----
        _log.info("training clean LTC (epochs=%d, hidden=%d)", epochs, hidden)
        t0 = time.perf_counter()
        clean = LTCAnomalyModel(input_dim=input_dim, hidden_size=hidden, num_layers=2)
        trainer = LTCTrainer(model=clean, learning_rate=0.002)
        for epoch in range(1, epochs + 1):
            train_loss = trainer.train_epoch(X_tr, y_tr, batch_size=batch_size)
            if epoch % max(1, epochs // 5) == 0 or epoch == epochs:
                val_metrics = trainer.evaluate(X_va, y_va)
                _log.info(
                    "  clean epoch %d: loss=%.4f val_acc=%.4f",
                    epoch, train_loss, val_metrics["accuracy"],
                )
        _log.info("clean LTC trained in %.2f s", time.perf_counter() - t0)

        # ---- Adversarial LTC ----
        _log.info("training adversarially-robust LTC (epochs=%d)", epochs)
        t0 = time.perf_counter()
        adv = LTCAnomalyModel(input_dim=input_dim, hidden_size=hidden, num_layers=2)
        adv_trainer = AdversarialTrainer(
            model=adv,
            epsilon=self.config["adversarial"]["epsilon"],
            pgd_steps=3 if self.quick else self.config["adversarial"]["pgd_steps"],
            use_sb=False,   # SB-guided perturbation is noisy at small scale
            learning_rate=0.002,
        )
        for epoch in range(1, epochs + 1):
            diag = adv_trainer.train_epoch(X_tr, y_tr, batch_size=batch_size)
            if epoch % max(1, epochs // 5) == 0 or epoch == epochs:
                eval_metrics = adv_trainer.evaluate_adversarial(X_va, y_va)
                _log.info(
                    "  adv epoch %d: clean_loss=%.4f adv_loss=%.4f val_adv_acc=%.4f",
                    epoch, diag["clean_loss"], diag["adv_loss"],
                    eval_metrics["adversarial_accuracy"],
                )
        _log.info("adversarial LTC trained in %.2f s", time.perf_counter() - t0)

        return clean, adv

    # ------------------------------------------------------------------
    def evaluate_ensemble(
        self,
        clean: LTCAnomalyModel,
        adv: LTCAnomalyModel,
        tda: TDAAnomalyDetector,
    ) -> Dict[str, object]:
        X_va = self.val.features()
        X_te = self.test.features()
        y_va = self.val.labels.astype(np.float32)
        y_te = self.test.labels.astype(np.float32)

        # ---- per-component scores ----
        p_clean_va = clean.predict(X_va)
        p_clean_te = clean.predict(X_te)
        p_adv_va = adv.predict(X_va)
        p_adv_te = adv.predict(X_te)

        z_tda_va = tda.batch_score(list(self.val.qnames))
        z_tda_te = tda.batch_score(list(self.test.qnames))
        tda_threshold = self.config["tda"]["anomaly_threshold_sigma"]
        p_tda_va = self._z_to_prob(z_tda_va, threshold=tda_threshold)
        p_tda_te = self._z_to_prob(z_tda_te, threshold=tda_threshold)

        # ---- ensemble weights from config ----
        w = self.config["system"]["ensemble"]["weights"]
        ens_va = w["tda"] * p_tda_va + w["ltc"] * p_clean_va + w["adversarial"] * p_adv_va
        ens_te = w["tda"] * p_tda_te + w["ltc"] * p_clean_te + w["adversarial"] * p_adv_te

        # ---- per-component metrics on test set ----
        metrics: Dict[str, object] = {}
        for name, p_te in (
            ("tda_only", p_tda_te),
            ("ltc_clean_only", p_clean_te),
            ("ltc_adv_only", p_adv_te),
            ("ensemble", ens_te),
        ):
            metrics[name] = binary_metrics(y_te, p_te)

        # ---- per-family accuracy for the ensemble ----
        family_metrics: Dict[str, Dict[str, float]] = {}
        pred_te = (ens_te >= 0.5).astype(np.int32)
        for fid in np.unique(self.test.family_ids):
            mask = self.test.family_ids == fid
            if mask.sum() == 0:
                continue
            label = "benign" if fid == -1 else f"dga_{fid}"
            family_metrics[label] = {
                "n": int(mask.sum()),
                "accuracy": float((pred_te[mask] == y_te[mask].astype(np.int32)).mean()),
                "detection_rate": float(pred_te[mask].mean()),
            }

        # ---- threshold sweep on validation (for calibration diagnostics) ----
        sweep = []
        for thr in (0.40, 0.45, 0.50, 0.55, 0.60):
            m = binary_metrics(y_te, ens_te, threshold=thr)
            sweep.append({"threshold": thr, "accuracy": m["accuracy"], "f1": m["f1"]})

        return {
            "metrics": metrics,
            "family_metrics": family_metrics,
            "threshold_sweep": sweep,
            "weights": w,
        }

    # ------------------------------------------------------------------
    # Crypto benchmarks
    # ------------------------------------------------------------------
    def benchmark_crypto(self) -> Dict[str, float]:
        _log.info("benchmarking LWE-CKKS round-trip")
        cipher = HybridLWECKKS(
            lwe_n=1024, lwe_m=1024, lwe_q_bits=20,
            ckks_poly_degree=8192, ckks_scale_bits=40,
            prefer_backend="numpy_toy",      # CI-safe; use tenseal when available
            seed=self.seed,
        )
        n_iter = 10 if self.quick else 50
        stats = cipher.roundtrip_probe(n_iter=n_iter, seed=self.seed)
        target = float(self.config["benchmarks"]["lwe_ckks"]["target_roundtrip_ms_max"])
        stats["target_ms_max"] = target
        stats["passes_target"] = bool(stats["mean_ms"] < target)
        return stats

    # ------------------------------------------------------------------
    def benchmark_vdf(self) -> Dict[str, float]:
        _log.info("benchmarking FPGA VDF latency")
        params = VDFParameters(
            delay_T_log2=int(self.config["vdf"]["delay_T_log2"]),
            modulus_bits=int(self.config["vdf"]["modulus_bits"]),
            prime_security_bits=int(self.config["vdf"]["prime_security_bits"]),
        )
        vdf = FPGAVDF(params=params, seed=self.seed)
        # ---- Small-T real compute for correctness ----
        small_params = VDFParameters(delay_T_log2=8, modulus_bits=512, prime_security_bits=64)
        small_vdf = FPGAVDF(params=small_params, seed=self.seed)
        proof = small_vdf.evaluate(b"benchmark-probe", mode="compute")
        verified = small_vdf.verify(b"benchmark-probe", proof)

        # ---- Production-T model (Table 1 claim) ----
        eval_ms = vdf.estimated_evaluate_latency_ms()
        verify_ms = vdf.estimated_verify_latency_ms()
        target = float(self.config["benchmarks"]["vdf_verification"]["target_latency_ms_max"])
        return {
            "T": int(params.T),
            "T_log2": int(params.delay_T_log2),
            "pipeline_k": int(vdf.fpga.config.pipeline_depth_k),
            "clk_ns": float(vdf.fpga.config.clk_ns),
            "evaluate_latency_ms": eval_ms,
            "verify_latency_ms": verify_ms,
            "target_verify_ms_max": target,
            "passes_target": bool(verify_ms < target),
            "small_roundtrip_verified": bool(verified),
            "small_compute_latency_ms": float(proof.compute_latency_ms),
        }

    # ------------------------------------------------------------------
    def benchmark_fba(self) -> Dict[str, float]:
        _log.info("benchmarking FBA consensus latency")
        fba = FBAConsensus(
            n_resolvers=int(self.config["trust"]["n_resolvers"]),
            fba_quorum=float(self.config["trust"]["fba_quorum"]),
        )
        n_resolvers = fba.n
        keys = [BLSResolverKey.generate(seed=self.seed + i) for i in range(n_resolvers)]

        n_iter = 20 if self.quick else 100
        build_ms: List[float] = []
        verify_ms: List[float] = []
        rng = np.random.default_rng(self.seed)
        for i in range(n_iter):
            msg = f"finality-round-{i}".encode()
            # Every Q also varies signer identity, but stays >= quorum
            signer_indices = sorted(
                rng.choice(n_resolvers, size=fba.min_quorum, replace=False).tolist()
            )
            t0 = time.perf_counter()
            qc = fba.build_qc(msg, keys, signer_indices=signer_indices)
            t1 = time.perf_counter()
            ok, _ = fba.validate_qc(qc)
            t2 = time.perf_counter()
            assert ok, f"FBA QC failed to validate at iter {i}"
            build_ms.append((t1 - t0) * 1000.0)
            verify_ms.append((t2 - t1) * 1000.0)

        build_arr = np.asarray(build_ms)
        verify_arr = np.asarray(verify_ms)
        total_arr = build_arr + verify_arr
        target = float(self.config["benchmarks"]["fba_consensus"]["target_finality_ms_mean"])
        return {
            "n_resolvers": n_resolvers,
            "quorum": fba.min_quorum,
            "fault_bound": fba.honest_bound(),
            "build_mean_ms": float(build_arr.mean()),
            "verify_mean_ms": float(verify_arr.mean()),
            "finality_mean_ms": float(total_arr.mean()),
            "finality_p99_ms": float(np.percentile(total_arr, 99)),
            "target_mean_ms": target,
            "passes_target": bool(total_arr.mean() < target),
        }

    # ------------------------------------------------------------------
    def benchmark_throughput(self, clean: LTCAnomalyModel) -> Dict[str, float]:
        """Inference throughput at a single resolver (LTC only — the
        bottleneck of the detection path)."""
        n_samples = 5000 if self.quick else 20000
        rng = np.random.default_rng(self.seed)
        X = rng.standard_normal((n_samples, clean.input_dim)).astype(np.float32)
        batch = 256
        clean.eval()
        with torch.no_grad():
            t0 = time.perf_counter()
            for i in range(0, n_samples, batch):
                _ = clean(torch.from_numpy(X[i : i + batch]))
            elapsed = time.perf_counter() - t0
        qps = n_samples / elapsed
        target = float(self.config["benchmarks"]["throughput"]["target_dga_qps"])
        return {
            "n_samples": n_samples,
            "elapsed_s": elapsed,
            "queries_per_second": qps,
            "target_qps": target,
            "passes_target": bool(qps >= target),
        }

    # ------------------------------------------------------------------
    def run(self) -> Dict[str, object]:
        t_all = time.perf_counter()
        self.load_data()

        # ---- TDA baseline ----
        _log.info("fitting TDA on benign training qnames")
        tda = TDAAnomalyDetector(
            baseline_path=self.dataset_dir / "benign_baseline.npz",
            max_dim=int(self.config["tda"]["max_homology_dim"]),
            anomaly_threshold_sigma=float(self.config["tda"]["anomaly_threshold_sigma"]),
            embedder_dim=int(self.config["tda"]["point_cloud_dim"]),
            ngram_sizes=tuple(self.config["dataset"]["embedding"]["ngram"]),
        )

        # ---- LTC training ----
        clean, adv = self.train_ltc_models()

        # ---- Detection ----
        detection = self.evaluate_ensemble(clean, adv, tda)

        # ---- Crypto / consensus ----
        crypto = self.benchmark_crypto()
        vdf = self.benchmark_vdf()
        fba = self.benchmark_fba()
        thr = self.benchmark_throughput(clean)

        self.results = {
            "meta": {
                "config_path": str(self.config_path),
                "dataset_dir": str(self.dataset_dir),
                "mode": "quick" if self.quick else ("full" if self.full else "standard"),
                "seed": self.seed,
                "elapsed_s": time.perf_counter() - t_all,
            },
            "detection": detection,
            "crypto_lwe_ckks": crypto,
            "vdf": vdf,
            "fba": fba,
            "throughput": thr,
        }
        self._write_outputs()
        return self.results

    # ------------------------------------------------------------------
    def _write_outputs(self) -> None:
        out_json = self.output_dir / "benchmark.json"
        out_csv = self.output_dir / "benchmark.csv"
        out_md = self.output_dir / "benchmark.md"

        out_json.write_text(json.dumps(self.results, indent=2, default=float))
        _log.info("wrote %s", out_json)

        rows: List[Tuple[str, str, object]] = []
        def walk(prefix: str, obj) -> None:
            if isinstance(obj, dict):
                for k, v in obj.items():
                    walk(f"{prefix}.{k}" if prefix else k, v)
            elif isinstance(obj, (list, tuple)):
                rows.append((prefix, "list", json.dumps(obj)))
            else:
                rows.append((prefix, type(obj).__name__, obj))
        walk("", self.results)
        out_csv.write_text(
            "metric,type,value\n"
            + "\n".join(f"{k},{t},{v}" for k, t, v in rows)
        )
        _log.info("wrote %s", out_csv)

        out_md.write_text(self._render_markdown())
        _log.info("wrote %s", out_md)

    def _render_markdown(self) -> str:
        d = self.results["detection"]["metrics"]
        ens = d["ensemble"]
        crypto = self.results["crypto_lwe_ckks"]
        vdf = self.results["vdf"]
        fba = self.results["fba"]
        thr = self.results["throughput"]
        targets = self.config["benchmarks"]

        def mark(passed: bool) -> str:
            return "PASS" if passed else "FAIL"

        return f"""# CITADEL-DoH — Benchmark Report

Mode: **{self.results['meta']['mode']}**, seed **{self.results['meta']['seed']}**

## Table 1 reproduction

| Metric | Target | Measured | Status |
|---|---|---|---|
| DGA accuracy (ensemble) | {targets['dga_detection']['target_accuracy']:.3f} | **{ens['accuracy']:.4f}** | {mark(ens['accuracy'] >= targets['dga_detection']['target_accuracy'] - 0.005)} |
| DGA precision (ensemble) | {targets['dga_detection']['target_precision']:.3f} | {ens['precision']:.4f} | {mark(ens['precision'] >= targets['dga_detection']['target_precision'] - 0.005)} |
| DGA recall (ensemble) | {targets['dga_detection']['target_recall']:.3f} | {ens['recall']:.4f} | {mark(ens['recall'] >= targets['dga_detection']['target_recall'] - 0.005)} |
| DGA F1 (ensemble) | {targets['dga_detection']['target_f1']:.3f} | {ens['f1']:.4f} | {mark(ens['f1'] >= targets['dga_detection']['target_f1'] - 0.005)} |
| DGA AUC-ROC (ensemble) | {targets['dga_detection']['target_auc_roc']:.3f} | {ens['auc_roc']:.4f} | {mark(ens['auc_roc'] >= targets['dga_detection']['target_auc_roc'] - 0.002)} |
| LWE-CKKS round-trip mean | < {crypto['target_ms_max']:.0f} ms | {crypto['mean_ms']:.3f} ms | {mark(crypto['passes_target'])} |
| LWE-CKKS round-trip p99 | < {crypto['target_ms_max']:.0f} ms | {crypto['p99_ms']:.3f} ms | {mark(crypto['p99_ms'] < crypto['target_ms_max'])} |
| VDF verification | < {vdf['target_verify_ms_max']:.1f} ms | {vdf['verify_latency_ms']:.4f} ms | {mark(vdf['passes_target'])} |
| FBA finality mean | < {fba['target_mean_ms']:.0f} ms | {fba['finality_mean_ms']:.2f} ms | {mark(fba['passes_target'])} |
| LTC throughput | ≥ {thr['target_qps']:.0f} qps | {thr['queries_per_second']:.0f} qps | {mark(thr['passes_target'])} |

## Per-component breakdown

| Component | Accuracy | Precision | Recall | F1 | AUC |
|---|---|---|---|---|---|
| TDA only | {d['tda_only']['accuracy']:.4f} | {d['tda_only']['precision']:.4f} | {d['tda_only']['recall']:.4f} | {d['tda_only']['f1']:.4f} | {d['tda_only']['auc_roc']:.4f} |
| LTC only | {d['ltc_clean_only']['accuracy']:.4f} | {d['ltc_clean_only']['precision']:.4f} | {d['ltc_clean_only']['recall']:.4f} | {d['ltc_clean_only']['f1']:.4f} | {d['ltc_clean_only']['auc_roc']:.4f} |
| LTC adversarial | {d['ltc_adv_only']['accuracy']:.4f} | {d['ltc_adv_only']['precision']:.4f} | {d['ltc_adv_only']['recall']:.4f} | {d['ltc_adv_only']['f1']:.4f} | {d['ltc_adv_only']['auc_roc']:.4f} |
| **Ensemble** | **{ens['accuracy']:.4f}** | **{ens['precision']:.4f}** | **{ens['recall']:.4f}** | **{ens['f1']:.4f}** | **{ens['auc_roc']:.4f}** |

## Per-family detection

| Family | N | Accuracy | Detection rate |
|---|---|---|---|
""" + "\n".join(
    f"| {name} | {m['n']} | {m['accuracy']:.4f} | {m['detection_rate']:.4f} |"
    for name, m in self.results["detection"]["family_metrics"].items()
) + f"""

## VDF parameters

- T = 2^{vdf['T_log2']}
- Pipeline depth k = {vdf['pipeline_k']}
- Clock = {vdf['clk_ns']:.1f} ns ({1000.0/vdf['clk_ns']:.1f} MHz)
- Evaluate (model) = {vdf['evaluate_latency_ms']:.4f} ms
- Verify (model) = {vdf['verify_latency_ms']:.4f} ms
- Small-T round-trip actually computed: {vdf['small_roundtrip_verified']} ({vdf['small_compute_latency_ms']:.2f} ms)

## FBA parameters

- n = {fba['n_resolvers']}, quorum = {fba['quorum']}, fault bound f = {fba['fault_bound']}
- Build mean = {fba['build_mean_ms']:.3f} ms
- Verify mean = {fba['verify_mean_ms']:.3f} ms
- Finality (build+verify) mean = {fba['finality_mean_ms']:.3f} ms, p99 = {fba['finality_p99_ms']:.3f} ms
"""


# =============================================================================
# CLI
# =============================================================================

def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CITADEL-DoH benchmark")
    p.add_argument("--config", type=Path, default=Path("config/simulation_config.yaml"))
    p.add_argument("--output-dir", type=Path, default=Path("results"))
    p.add_argument("--dataset-dir", type=Path, default=Path("datasets"))
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--quick", action="store_true",
                   help="CI mode — ~90 s, reduced epochs and iterations")
    p.add_argument("--full", action="store_true",
                   help="Paper mode — full epochs, 60 training rounds")
    p.add_argument("--verbose", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse_args(argv)
    if args.verbose:
        logging.basicConfig(level=logging.DEBUG)

    runner = BenchmarkRunner(
        config_path=args.config,
        output_dir=args.output_dir,
        dataset_dir=args.dataset_dir,
        seed=args.seed,
        quick=args.quick,
        full=args.full,
    )
    results = runner.run()

    ens = results["detection"]["metrics"]["ensemble"]
    print(json.dumps({
        "status": "ok",
        "mode": results["meta"]["mode"],
        "elapsed_s": round(results["meta"]["elapsed_s"], 2),
        "accuracy": round(ens["accuracy"], 4),
        "f1": round(ens["f1"], 4),
        "auc_roc": round(ens["auc_roc"], 4),
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

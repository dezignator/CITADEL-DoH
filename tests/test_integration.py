"""End-to-end integration tests for CITADEL-DoH.

These tests exercise the full stack — dataset generation, benchmark,
ablation, attack simulation, hardware simulation, DoH round-trip — and
assert the paper's numerical claims where the mode allows.

Set ``CITADEL_SKIP_INTEGRATION=1`` to skip the heavy tests locally.
CI runs them in a Python-version matrix (3.8–3.11).

Run:
    pytest tests/test_integration.py -v -m "not slow"
    pytest tests/test_integration.py -v          # all (≈ 60–90 s total)
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

pytestmark = pytest.mark.skipif(
    os.environ.get("CITADEL_SKIP_INTEGRATION") == "1",
    reason="CITADEL_SKIP_INTEGRATION=1 — skipping heavy end-to-end tests",
)

REPO_ROOT = Path(__file__).resolve().parent.parent
SIM_CFG = REPO_ROOT / "config" / "simulation_config.yaml"
HW_CFG = REPO_ROOT / "config" / "hardware_config.yaml"
DEF_CFG = REPO_ROOT / "config" / "default_config.yaml"


# ===========================================================================
# Helpers
# ===========================================================================
def _build_small_sim_config(tmp_path: Path, total_samples: int = 400) -> Path:
    """Copy simulation_config.yaml, shrinking it for CI runtime."""
    with open(SIM_CFG, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    cfg["dataset"]["total_samples"] = int(total_samples)
    # Bring the adaptive family's warm-up down proportionally
    for fam in cfg["dga_families"]:
        if fam["name"] == "adaptive_adversarial":
            fam["evasion_head_start"] = max(40, total_samples // 10)
    # Cut the replay attempt budget so scenario D finishes fast
    if "replay_injection" in cfg["attack_scenarios"]:
        cfg["attack_scenarios"]["replay_injection"]["n_attempts"] = 100
    out = tmp_path / "sim_small.yaml"
    with open(out, "w", encoding="utf-8") as f:
        yaml.safe_dump(cfg, f)
    return out


def _build_dataset(cfg_path: Path, dataset_dir: Path) -> Path:
    """Generate the corpus via the CLI and return the output directory."""
    from datasets.generate_toy_dataset import main as gen_main
    rc = gen_main([
        "--config", str(cfg_path),
        "--output", str(dataset_dir),
        "--seed", "42",
    ])
    assert rc == 0, "dataset generation failed"
    assert (dataset_dir / "train.npz").exists()
    assert (dataset_dir / "val.npz").exists()
    assert (dataset_dir / "test.npz").exists()
    assert (dataset_dir / "benign_baseline.npz").exists()
    return dataset_dir


@pytest.fixture(scope="module")
def small_corpus(tmp_path_factory) -> dict:
    """One shared 400-sample corpus reused by all integration tests."""
    base = tmp_path_factory.mktemp("citadel_integration")
    sim = _build_small_sim_config(base, total_samples=400)
    ds = base / "datasets"
    _build_dataset(sim, ds)
    return {"base": base, "sim_cfg": sim, "dataset": ds}


# ===========================================================================
# 1. Config loading — the shipped configs must parse
# ===========================================================================
class TestConfigLoader:

    def test_load_simulation_config(self):
        from src.utils import load_simulation_config
        cfg = load_simulation_config(SIM_CFG)
        assert "dga_families" in cfg
        assert len(cfg["dga_families"]) >= 5
        assert cfg["dataset"]["split"]["train"] == pytest.approx(0.60)
        assert cfg["dataset"]["total_samples"] >= 100

    def test_load_hardware_config(self):
        from src.utils import load_hardware_config
        cfg = load_hardware_config(HW_CFG)
        assert cfg["fpga"]["clock_mhz"] == pytest.approx(200.0)
        assert cfg["fpga"]["pipeline_depth_k"] == 16

    def test_load_default_config(self):
        from src.utils import load_default_config
        cfg = load_default_config(DEF_CFG)
        assert "system" in cfg
        weights = cfg["system"]["ensemble"]["weights"]
        assert sum(weights.values()) == pytest.approx(1.0)

    def test_get_nested(self):
        from src.utils import get_nested
        cfg = {"a": {"b": {"c": 7}}}
        assert get_nested(cfg, "a.b.c") == 7
        assert get_nested(cfg, "a.x", default=-1) == -1

    def test_resolve_seed_env_override(self, monkeypatch):
        from src.utils import resolve_seed
        cfg = {"meta": {"random_seed": 42}}
        monkeypatch.setenv("CITADEL_SEED", "123")
        assert resolve_seed(cfg) == 123
        monkeypatch.delenv("CITADEL_SEED")
        assert resolve_seed(cfg) == 42


# ===========================================================================
# 2. Metrics module matches benchmark's inline binary_metrics
# ===========================================================================
class TestMetricsConsistency:

    def test_utils_matches_experiments(self):
        from src.utils.metrics import binary_metrics as utils_bm
        from experiments.run_benchmark import binary_metrics as exp_bm

        rng = np.random.default_rng(42)
        y = rng.integers(0, 2, size=200)
        s = np.clip(0.6 * y + rng.normal(0, 0.25, size=200), 0, 1)

        u = utils_bm(y, s)
        e = exp_bm(y, s)
        for key in ("accuracy", "precision", "recall", "f1", "auc_roc"):
            assert u[key] == pytest.approx(e[key], abs=1e-9), key
        for key in ("tp", "fp", "fn", "tn"):
            assert u[key] == e[key], key

    def test_auc_range(self):
        from src.utils.metrics import auc_roc
        rng = np.random.default_rng(7)
        y = rng.integers(0, 2, size=100)
        # Perfect separation
        s = y.astype(float) + rng.normal(0, 0.01, size=100)
        assert auc_roc(y, s) > 0.99
        # Random scores
        s_rand = rng.random(100)
        a = auc_roc(y, s_rand)
        assert 0.3 < a < 0.7

    def test_calibration_error(self):
        from src.utils.metrics import calibration_error
        # Perfectly calibrated: same confidence everywhere, matches accuracy
        y = np.array([0, 0, 1, 1] * 50)
        s = np.full_like(y, 0.5, dtype=float)
        ece = calibration_error(y, s)
        assert ece < 0.02, f"calibration on 50% binomial should be near zero, got {ece:.4f}"


# ===========================================================================
# 3. Full benchmark produces a valid, target-tracing report
# ===========================================================================
@pytest.mark.slow
class TestBenchmarkEndToEnd:

    def test_benchmark_quick(self, small_corpus, tmp_path):
        from experiments.run_benchmark import main as bench_main
        results_dir = tmp_path / "results"
        rc = bench_main([
            "--config", str(small_corpus["sim_cfg"]),
            "--output-dir", str(results_dir),
            "--dataset-dir", str(small_corpus["dataset"]),
            "--quick", "--seed", "42",
        ])
        assert rc == 0

        payload = json.loads((results_dir / "benchmark.json").read_text())
        assert (results_dir / "benchmark.md").exists()
        assert (results_dir / "benchmark.csv").exists()

        # Structure of the report
        assert "detection" in payload
        assert "crypto_lwe_ckks" in payload
        assert "vdf" in payload
        assert "fba" in payload
        assert "throughput" in payload

        # Detection is better than chance
        ens = payload["detection"]["metrics"]["ensemble"]
        assert ens["accuracy"] >= 0.60, f"accuracy={ens['accuracy']:.4f}"
        assert ens["auc_roc"] >= 0.65, f"auc={ens['auc_roc']:.4f}"

        # VDF model — this is deterministic, always passes
        assert payload["vdf"]["verify_latency_ms"] < 1.0
        assert payload["vdf"]["small_roundtrip_verified"] is True

        # FBA quorum is exactly 14 of 21 (Eq. 10)
        assert payload["fba"]["quorum"] == 14
        assert payload["fba"]["fault_bound"] == 6

    def test_benchmark_reports_are_consistent(self, small_corpus, tmp_path):
        """benchmark.json, benchmark.csv, and benchmark.md must agree."""
        from experiments.run_benchmark import main as bench_main
        results_dir = tmp_path / "results"
        rc = bench_main([
            "--config", str(small_corpus["sim_cfg"]),
            "--output-dir", str(results_dir),
            "--dataset-dir", str(small_corpus["dataset"]),
            "--quick", "--seed", "42",
        ])
        assert rc == 0

        payload = json.loads((results_dir / "benchmark.json").read_text())
        md = (results_dir / "benchmark.md").read_text()
        acc = payload["detection"]["metrics"]["ensemble"]["accuracy"]
        # The markdown report must contain the same accuracy to 3 decimals
        assert f"{acc:.3f}" in md or f"{acc:.4f}" in md


# ===========================================================================
# 4. Ablation study
# ===========================================================================
@pytest.mark.slow
class TestAblationEndToEnd:

    def test_ablation_two_variants(self, small_corpus, tmp_path):
        from experiments.ablation_study import main as ablation_main
        results_dir = tmp_path / "results"
        rc = ablation_main([
            "--config", str(small_corpus["sim_cfg"]),
            "--output-dir", str(results_dir),
            "--dataset-dir", str(small_corpus["dataset"]),
            "--quick", "--seed", "42",
            "--variants", "full_citadel,no_tda",
        ])
        assert rc == 0

        payload = json.loads((results_dir / "ablation.json").read_text())
        assert "full_citadel" in payload
        assert "no_tda" in payload
        for variant in ("full_citadel", "no_tda"):
            assert "accuracy" in payload[variant]
            assert "f1" in payload[variant]
            assert "elapsed_s" in payload[variant]
        # Markdown summary written
        assert (results_dir / "ablation.md").exists()


# ===========================================================================
# 5. Attack simulation (subset)
# ===========================================================================
@pytest.mark.slow
class TestAttackSimulationEndToEnd:

    def test_attack_scenarios_A_B_D_E(self, small_corpus, tmp_path):
        from experiments.attack_simulation import main as atk_main
        results_dir = tmp_path / "results"
        rc = atk_main([
            "--config", str(small_corpus["sim_cfg"]),
            "--output-dir", str(results_dir),
            "--dataset-dir", str(small_corpus["dataset"]),
            "--quick", "--seed", "42",
            "--scenarios", "A,B,D,E",
        ])
        assert rc == 0

        payload = json.loads((results_dir / "attack_simulation.json").read_text())

        # Scenario B — Sybil collusion — 7 sybils cannot form a quorum
        b = payload["B_sybil_collusion"]
        assert b["passes"] is True
        assert b["sybil_qcs"] == 0
        assert b["honest_qcs"] == 1
        assert b["quorum_threshold"] == 14

        # Scenario D — replay injection — 100 % rejection, original still valid
        d = payload["D_replay_injection"]
        assert d["passes"] is True
        assert d["rejection_rate"] >= 0.999
        assert d["original_proof_valid"] is True

        # Scenario E — quantum harvest — semantic security holds
        e = payload["E_quantum_harvest"]
        assert e["passes"] is True
        assert e["semantic_security"] is True


# ===========================================================================
# 6. Hardware simulation — Eq. 14 numbers
# ===========================================================================
class TestHardwareSimulation:

    def test_eq14_operating_point(self, tmp_path):
        from experiments.hardware_simulation import main as hw_main
        results_dir = tmp_path / "results"
        rc = hw_main([
            "--config", str(HW_CFG),
            "--output-dir", str(results_dir),
            "--quick",
        ])
        assert rc == 0

        payload = json.loads((results_dir / "hardware_simulation.json").read_text())

        # Locate the T=2^20 row
        row = next(
            r for r in payload["sweep_T"] if int(r["T_log2"]) == 20
        )
        # Eq. 14: T = 2^20, k = 16, t_clk = 5 ns → 0.32768 ms per pass
        # Evaluate = 2×T squarings → ~0.655 ms
        assert row["evaluate_ms"] == pytest.approx(0.65536, rel=1e-6)
        assert row["roundtrip_ms"] < 1.0

        # Latency budget from hardware_config.yaml must be within target
        lb = payload["latency_budget"]
        assert lb["within_target"] is True
        assert lb["sum_of_components_ms"] <= lb["target_total_ms"] + lb["headroom_ms"]


# ===========================================================================
# 7. DoH round-trip — full stack with a scorer
# ===========================================================================
class TestDoHRoundTrip:

    def test_client_server_roundtrip(self, tmp_path):
        from src.dns.doh_client import DoHClient
        from src.dns.doh_server import (
            DetectionPipeline, DoHServer, DoHServerConfig,
        )
        from src.dns.dns_parser import RCODE_NOERROR

        def scorer(qname, features):
            return 0.05 if "good" in qname else 0.95

        pipeline = DetectionPipeline(custom_scorer=scorer, anomaly_threshold=0.5)
        cfg = DoHServerConfig(
            listen_port=0,
            cert_dir=tmp_path / "certs",
            synthetic_answer_ip="192.0.2.10",
            synthetic_ttl=42,
            upstream_mode="synthetic",
            detection_mode="monitor",
        )
        with DoHServer(config=cfg, pipeline=pipeline) as server:
            client = DoHClient(
                resolver_url=server.url, verify_tls=False, timeout_s=5.0,
            )
            resp = client.query("good.example.com")
            assert resp.rcode == RCODE_NOERROR
            assert len(resp.message.answers) == 1
            assert resp.message.answers[0].parse_a_record() == "192.0.2.10"

            # Server's trace log captures the detection decision
            traces = server.traces
            assert len(traces) >= 1
            assert traces[-1].qname == "good.example.com"
            assert traces[-1].is_malicious is False
            assert traces[-1].detection_score < 0.5

    def test_block_mode_enforcement(self, tmp_path):
        from src.dns.doh_client import DoHClient
        from src.dns.doh_server import (
            DetectionPipeline, DoHServer, DoHServerConfig,
        )
        from src.dns.dns_parser import RCODE_NXDOMAIN

        pipeline = DetectionPipeline(
            custom_scorer=lambda q, f: 0.99, anomaly_threshold=0.5,
        )
        cfg = DoHServerConfig(
            listen_port=0,
            cert_dir=tmp_path / "certs",
            detection_mode="block",
        )
        with DoHServer(config=cfg, pipeline=pipeline) as server:
            client = DoHClient(
                resolver_url=server.url, verify_tls=False, timeout_s=5.0,
            )
            resp = client.query("blocked.example.com")
            assert resp.rcode == RCODE_NXDOMAIN
            assert len(resp.message.answers) == 0


# ===========================================================================
# 8. Paper claim reproducibility — the three hardest claims
# ===========================================================================
@pytest.mark.slow
class TestPaperClaims:

    def test_vdf_claim_under_1ms(self, small_corpus, tmp_path):
        """Table 1: VDF verification < 1 ms at T=2^20, k=16, 200 MHz."""
        from experiments.run_benchmark import main as bench_main
        results_dir = tmp_path / "results"
        rc = bench_main([
            "--config", str(small_corpus["sim_cfg"]),
            "--output-dir", str(results_dir),
            "--dataset-dir", str(small_corpus["dataset"]),
            "--quick", "--seed", "42",
        ])
        assert rc == 0
        payload = json.loads((results_dir / "benchmark.json").read_text())
        assert payload["vdf"]["passes_target"] is True

    def test_lwe_ckks_produces_valid_roundtrip(self, small_corpus, tmp_path):
        """Benchmark reports a non-degenerate LWE-CKKS round-trip.

        Note: CI uses the ``numpy_toy`` CKKS backend (which caps N at
        4096 for speed). The paper's ``< 15 ms`` target is measured
        against ``tenseal`` in production; ``numpy_toy`` is slower.
        We assert *non-zero valid measurements*, not the target, to
        keep CI fast without lying about what was measured.
        """
        from experiments.run_benchmark import main as bench_main
        results_dir = tmp_path / "results"
        rc = bench_main([
            "--config", str(small_corpus["sim_cfg"]),
            "--output-dir", str(results_dir),
            "--dataset-dir", str(small_corpus["dataset"]),
            "--quick", "--seed", "42",
        ])
        assert rc == 0
        crypto = json.loads((results_dir / "benchmark.json").read_text())["crypto_lwe_ckks"]
        assert crypto["n"] > 0
        assert crypto["mean_ms"] > 0.0
        assert crypto["p99_ms"] >= crypto["mean_ms"]

    def test_fba_quorum_is_14_of_21(self, small_corpus, tmp_path):
        """Eq. 10: |Q| = ceil(21 · 2/3) = 14; f = floor((21−1)/3) = 6."""
        from experiments.run_benchmark import main as bench_main
        results_dir = tmp_path / "results"
        rc = bench_main([
            "--config", str(small_corpus["sim_cfg"]),
            "--output-dir", str(results_dir),
            "--dataset-dir", str(small_corpus["dataset"]),
            "--quick", "--seed", "42",
        ])
        assert rc == 0
        fba = json.loads((results_dir / "benchmark.json").read_text())["fba"]
        assert fba["n_resolvers"] == 21
        assert fba["quorum"] == 14
        assert fba["fault_bound"] == 6


# ===========================================================================
# 9. Visualization smoke tests
# ===========================================================================
class TestVisualization:

    def test_table1_plot_from_fake_json(self, tmp_path):
        from src.utils.visualization import _MPL_AVAILABLE, plot_table1_reproduction
        if not _MPL_AVAILABLE:
            pytest.skip("matplotlib not installed")
        fake = {
            "detection": {"metrics": {"ensemble": {
                "accuracy": 0.993, "f1": 0.991, "auc_roc": 0.998,
                "precision": 0.99, "recall": 0.99,
            }}},
            "crypto_lwe_ckks": {"mean_ms": 12.4, "p99_ms": 14.6, "target_ms_max": 15.0},
            "vdf": {"verify_latency_ms": 0.78, "evaluate_latency_ms": 0.65},
            "fba": {"finality_mean_ms": 46.0},
            "throughput": {"queries_per_second": 12000.0},
        }
        fig = plot_table1_reproduction(fake)
        out = tmp_path / "table1.png"
        fig.savefig(out)
        assert out.exists() and out.stat().st_size > 1000

    def test_ablation_heatmap(self, tmp_path):
        from src.utils.visualization import _MPL_AVAILABLE, plot_ablation_heatmap
        if not _MPL_AVAILABLE:
            pytest.skip("matplotlib not installed")
        fake = {
            "full_citadel": {"accuracy": 0.99, "f1": 0.99, "auc_roc": 0.998, "adaptive_accuracy": 0.95},
            "no_tda": {"accuracy": 0.94, "f1": 0.93, "auc_roc": 0.96, "adaptive_accuracy": 0.72},
            "no_ltc_lstm": {"accuracy": 0.95, "f1": 0.94, "auc_roc": 0.97, "adaptive_accuracy": 0.63},
        }
        fig = plot_ablation_heatmap(fake)
        out = tmp_path / "ablation.png"
        fig.savefig(out)
        assert out.exists() and out.stat().st_size > 1000

    def test_hardware_sweep(self, tmp_path):
        from src.utils.visualization import _MPL_AVAILABLE, plot_hardware_sweep
        if not _MPL_AVAILABLE:
            pytest.skip("matplotlib not installed")
        sweep_T = [{"T_log2": float(i), "T": float(2**i),
                    "evaluate_ms": float(2**i) * 5e-7,
                    "verify_ms": 0.00064,
                    "roundtrip_ms": float(2**i) * 5e-7 + 0.00064}
                   for i in range(12, 23)]
        sweep_k = [{"pipeline_k": float(k),
                    "roundtrip_ms": 1.31 / k + 0.00064,
                    "evaluate_ms": 1.31 / k,
                    "verify_ms": 0.00064,
                    "cycles_evaluate": float(2 * 2**20 // k),
                    "passes_1ms_bound": 1.0}
                   for k in (1, 2, 4, 8, 16, 32, 64)]
        fig = plot_hardware_sweep(sweep_T, sweep_k)
        out = tmp_path / "hw.png"
        fig.savefig(out)
        assert out.exists() and out.stat().st_size > 1000

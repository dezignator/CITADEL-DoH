"""CITADEL-DoH hardware simulation — Eq. 14 sweeps + latency budget.

Consumes ``config/hardware_config.yaml`` and produces the tables that
back the "< 1 ms VDF verification" claim in Table 1:

    1. Latency vs delay parameter T ∈ {2^12, …, 2^22}
    2. Latency vs pipeline depth k ∈ {1, 2, 4, …, 64}
    3. FPGA resource utilization at the reference operating point
    4. Per-query latency budget breakdown (target 14.6 ms total)

The model (``CycleAccurateFPGA``) is cycle-accurate for a 200 MHz
Alveo U250 with 32 Montgomery multipliers. When the env var
``CITADEL_FPGA=1`` is set and ``FPGA_BITSTREAM`` points at a real
bitstream, the same API dispatches to hardware and reports measured
latencies instead.

CLI:
    python experiments/hardware_simulation.py --quick
    python experiments/hardware_simulation.py --sweep-k
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import yaml

from src import get_logger
from src.crypto.fpga_accelerator import CycleAccurateFPGA, FPGAConfig

_log = get_logger("experiments.hardware")


# =============================================================================
# Runner
# =============================================================================

@dataclass
class HardwareSimulator:
    config_path: Path = Path("config/hardware_config.yaml")
    output_dir: Path = Path("results")
    quick: bool = False
    results: Dict[str, object] = field(default_factory=dict)
    config: Dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.config_path.exists():
            raise FileNotFoundError(f"hardware config not found: {self.config_path}")
        with open(self.config_path, "r", encoding="utf-8") as f:
            self.config = yaml.safe_load(f)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Build FPGA
    # ------------------------------------------------------------------
    def _build_fpga(self, pipeline_k: Optional[int] = None) -> CycleAccurateFPGA:
        fpga_cfg = self.config["fpga"]
        cfg = FPGAConfig(
            device=str(fpga_cfg["device"]),
            clock_mhz=float(fpga_cfg["clock_mhz"]),
            pipeline_depth_k=int(pipeline_k or fpga_cfg["default_pipeline_depth"]),
            montgomery_multipliers=int(fpga_cfg["montgomery_multipliers"]),
            modulus_bits=int(fpga_cfg["modulus_bits"]),
            host_to_device_bw_gbps=float(fpga_cfg["host_to_device_bw_gbps"]),
            resource_budget=dict(fpga_cfg["resource_budget"]),
        )
        return CycleAccurateFPGA(config=cfg)

    # ------------------------------------------------------------------
    # Sweep 1 — T
    # ------------------------------------------------------------------
    def sweep_T(self) -> List[Dict[str, float]]:
        _log.info("sweep: latency vs T")
        fpga = self._build_fpga()
        T_log2_values = range(12, 23) if not self.quick else range(12, 19)
        rows: List[Dict[str, float]] = []
        for t_log2 in T_log2_values:
            T = 1 << t_log2
            evaluate_ms = fpga.vdf_evaluate_latency_ms(T)
            verify_ms = fpga.vdf_verify_latency_ms(prime_security_bits=128)
            rows.append({
                "T_log2": float(t_log2),
                "T": float(T),
                "evaluate_ms": evaluate_ms,
                "verify_ms": verify_ms,
                "roundtrip_ms": evaluate_ms + verify_ms,
            })
        return rows

    # ------------------------------------------------------------------
    # Sweep 2 — k
    # ------------------------------------------------------------------
    def sweep_k(self) -> List[Dict[str, float]]:
        _log.info("sweep: latency vs pipeline depth k")
        allowed = list(self.config["fpga"]["pipeline_depths_allowed"])
        T = 1 << int(self.config["fpga"]["default_pipeline_depth"])  # baseline T
        # Use the T from default config (2^20) for the k sweep so the
        # numbers match Table 1's operating point.
        T_prod = 1 << 20
        rows: List[Dict[str, float]] = []
        for k in allowed:
            fpga = self._build_fpga(pipeline_k=k)
            evaluate_ms = fpga.vdf_evaluate_latency_ms(T_prod)
            verify_ms = fpga.vdf_verify_latency_ms(prime_security_bits=128)
            rows.append({
                "pipeline_k": float(k),
                "evaluate_ms": evaluate_ms,
                "verify_ms": verify_ms,
                "roundtrip_ms": evaluate_ms + verify_ms,
                "cycles_evaluate": float(2 * ((T_prod + k - 1) // k)),
                "passes_1ms_bound": float(evaluate_ms + verify_ms < 1.0),
            })
        return rows

    # ------------------------------------------------------------------
    # Resource utilization at reference operating point
    # ------------------------------------------------------------------
    def resource_utilization(self) -> Dict[str, float]:
        fpga_cfg = self.config["fpga"]
        budget = dict(fpga_cfg["resource_budget"])
        return {
            "device": fpga_cfg["device"],
            "clock_mhz": float(fpga_cfg["clock_mhz"]),
            "pipeline_k": float(fpga_cfg["default_pipeline_depth"]),
            "montgomery_multipliers": float(fpga_cfg["montgomery_multipliers"]),
            "dsp_slices_used": float(fpga_cfg["dsp_slices_used"]),
            "bram_kb_used": float(fpga_cfg["bram_kb_used"]),
            "lut_pct": float(budget["lut_pct"]),
            "ff_pct": float(budget["ff_pct"]),
            "dsp_pct": float(budget["dsp_pct"]),
            "bram_pct": float(budget["bram_pct"]),
        }

    # ------------------------------------------------------------------
    # Latency-budget breakdown
    # ------------------------------------------------------------------
    def latency_budget(self) -> Dict[str, object]:
        budget = dict(self.config["latency_budget_ms"])
        # Sum the per-query components (excluding the amortised FBA term,
        # which runs on a separate async path — its 46 ms is per-round for
        # the whole federation, not per-query).
        per_query_keys = [
            "dns_parse", "lwe_encrypt", "ckks_encrypt", "ckks_decrypt",
            "vdf_evaluate", "vdf_verify", "tda_score", "ltc_inference",
            "tls_overhead",
        ]
        total = sum(float(budget[k]) for k in per_query_keys)
        target = float(budget["total_target_e2e"])
        headroom = float(budget["headroom_ms"])
        return {
            "components": {k: float(budget[k]) for k in per_query_keys},
            "fba_consensus_amortised": float(budget["fba_consensus"]),
            "sum_of_components_ms": total,
            "target_total_ms": target,
            "headroom_ms": headroom,
            "within_target": bool(total <= target + headroom),
        }

    # ------------------------------------------------------------------
    def run(self) -> Dict[str, object]:
        self.results = {
            "sweep_T": self.sweep_T(),
            "sweep_k": self.sweep_k(),
            "resources": self.resource_utilization(),
            "latency_budget": self.latency_budget(),
        }
        self._write_outputs()
        return self.results

    # ------------------------------------------------------------------
    def _write_outputs(self) -> None:
        out = self.output_dir / "hardware_simulation.json"
        out.write_text(json.dumps(self.results, indent=2, default=float))
        _log.info("wrote %s", out)

        # Markdown
        lines = ["# CITADEL-DoH Hardware Simulation\n"]

        lines.append("## Eq. 14 — Latency vs delay parameter T\n")
        lines.append("| T_log2 | T | Evaluate (ms) | Verify (ms) | Roundtrip (ms) |")
        lines.append("|---|---|---|---|---|")
        for r in self.results["sweep_T"]:
            lines.append(
                f"| {int(r['T_log2'])} | {int(r['T']):,} | "
                f"{r['evaluate_ms']:.4f} | {r['verify_ms']:.4f} | {r['roundtrip_ms']:.4f} |"
            )

        lines.append("\n## Eq. 14 — Latency vs pipeline depth k (T = 2^20)\n")
        lines.append("| k | Evaluate (ms) | Verify (ms) | Roundtrip (ms) | Passes < 1 ms |")
        lines.append("|---|---|---|---|---|")
        for r in self.results["sweep_k"]:
            passes = "yes" if r["passes_1ms_bound"] > 0 else "no"
            lines.append(
                f"| {int(r['pipeline_k'])} | {r['evaluate_ms']:.4f} | "
                f"{r['verify_ms']:.4f} | {r['roundtrip_ms']:.4f} | {passes} |"
            )

        res = self.results["resources"]
        lines.append("\n## FPGA resource utilisation\n")
        lines.append(f"- Device: {res['device']}")
        lines.append(f"- Clock: {res['clock_mhz']:.0f} MHz ({1000.0/res['clock_mhz']:.1f} ns)")
        lines.append(f"- Pipeline depth k = {int(res['pipeline_k'])}")
        lines.append(f"- Montgomery multipliers: {int(res['montgomery_multipliers'])}")
        lines.append(
            f"- LUT={res['lut_pct']*100:.0f}%, FF={res['ff_pct']*100:.0f}%, "
            f"DSP={res['dsp_pct']*100:.0f}%, BRAM={res['bram_pct']*100:.0f}%"
        )

        lb = self.results["latency_budget"]
        lines.append("\n## Per-query latency budget\n")
        lines.append("| Component | ms |")
        lines.append("|---|---|")
        for k, v in lb["components"].items():
            lines.append(f"| {k} | {v:.2f} |")
        lines.append(f"| **Sum** | **{lb['sum_of_components_ms']:.2f}** |")
        lines.append(f"| Target (Table 1) | {lb['target_total_ms']:.2f} |")
        lines.append(f"| Headroom | {lb['headroom_ms']:.2f} |")
        lines.append(f"| Within target | {'PASS' if lb['within_target'] else 'FAIL'} |")

        (self.output_dir / "hardware_simulation.md").write_text("\n".join(lines))
        _log.info("wrote %s", self.output_dir / "hardware_simulation.md")

        # Plots
        try:
            self._plot()
        except Exception as exc:
            _log.warning("plot generation skipped: %s", exc)

    def _plot(self) -> None:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        sweep_T = self.results["sweep_T"]
        sweep_k = self.results["sweep_k"]

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

        ax = axes[0]
        Ts = [r["T_log2"] for r in sweep_T]
        ev = [r["evaluate_ms"] for r in sweep_T]
        vf = [r["verify_ms"] for r in sweep_T]
        ax.plot(Ts, ev, "o-", label="evaluate")
        ax.plot(Ts, vf, "s-", label="verify")
        ax.axhline(1.0, ls="--", color="r", label="1 ms bound")
        ax.set_xlabel("log2(T)")
        ax.set_ylabel("Latency (ms)")
        ax.set_yscale("log")
        ax.set_title("Eq. 14 — latency vs delay T")
        ax.legend()
        ax.grid(True, alpha=0.3)

        ax = axes[1]
        ks = [r["pipeline_k"] for r in sweep_k]
        rt = [r["roundtrip_ms"] for r in sweep_k]
        ax.plot(ks, rt, "o-", label="roundtrip")
        ax.axhline(1.0, ls="--", color="r", label="1 ms bound")
        ax.set_xlabel("pipeline depth k")
        ax.set_ylabel("Latency (ms)")
        ax.set_xscale("log", base=2)
        ax.set_yscale("log")
        ax.set_title("Eq. 14 — latency vs k (T = 2^20)")
        ax.legend()
        ax.grid(True, alpha=0.3)

        fig.tight_layout()
        out = self.output_dir / "hardware_simulation.png"
        fig.savefig(out, dpi=150)
        plt.close(fig)
        _log.info("wrote %s", out)


# =============================================================================
# CLI
# =============================================================================

def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CITADEL-DoH hardware simulation")
    p.add_argument("--config", type=Path, default=Path("config/hardware_config.yaml"))
    p.add_argument("--output-dir", type=Path, default=Path("results"))
    p.add_argument("--quick", action="store_true",
                   help="shortened sweeps — CI mode")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse_args(argv)
    sim = HardwareSimulator(
        config_path=args.config,
        output_dir=args.output_dir,
        quick=args.quick,
    )
    results = sim.run()
    print(json.dumps({
        "status": "ok",
        "t_operating_point_ms": next(
            r["roundtrip_ms"] for r in results["sweep_T"] if int(r["T_log2"]) == 20
        ),
        "within_1ms_at_k16": bool(results["sweep_k"][2]["passes_1ms_bound"]),
        "latency_budget_within_target": results["latency_budget"]["within_target"],
    }, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

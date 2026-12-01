"""Publication-quality plots for CITADEL-DoH experiments.

Every function returns a ``matplotlib.figure.Figure`` and accepts an
optional ``ax`` for composition. Figures are produced with the ``Agg``
backend (no display required), so the module works in headless CI.

The flagship function is ``plot_table1_reproduction``, which reads the
``benchmark.json`` emitted by ``experiments/run_benchmark.py`` and
produces the normalized-to-target bar chart that visually confirms (or
flags) each claim in Table 1.

If matplotlib is not installed, ``_MPL_AVAILABLE`` is set False and
every plot function raises ``RuntimeError`` with a clear message.
Individual callers can check ``_MPL_AVAILABLE`` before invoking.
"""

from __future__ import annotations

import logging
from contextlib import contextmanager
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

_log = logging.getLogger("citadel.utils.viz")

try:
    import matplotlib
    try:
        matplotlib.use("Agg")  # must precede pyplot import; ignore if already set
    except Exception:
        pass
    import matplotlib.pyplot as plt
    _MPL_AVAILABLE = True
except ImportError:  # pragma: no cover — exercised only on minimal systems
    plt = None  # type: ignore[assignment]
    _MPL_AVAILABLE = False
    _log.warning("matplotlib not available — plot functions will raise")


# =============================================================================
# Internal helpers
# =============================================================================

def _require_mpl() -> None:
    if not _MPL_AVAILABLE:
        raise RuntimeError(
            "matplotlib is not installed; install requirements.txt "
            "or guard calls with `if _MPL_AVAILABLE:`"
        )


def _axes(ax=None) -> Tuple["plt.Figure", "plt.Axes"]:
    _require_mpl()
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 5))
    else:
        fig = ax.figure
    return fig, ax


@contextmanager
def publication_style():
    """Context manager applying publication-grade rcParams.

    Restores the previous rcParams on exit so callers can nest freely.
    """
    _require_mpl()
    prev = plt.rcParams.copy()
    try:
        plt.rcParams.update({
            "font.family": "serif",
            "font.size": 10,
            "axes.labelsize": 11,
            "axes.titlesize": 12,
            "legend.fontsize": 9,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "figure.dpi": 100,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "axes.grid": True,
            "grid.alpha": 0.3,
        })
        yield
    finally:
        plt.rcParams.update(prev)


# =============================================================================
# Confusion matrix
# =============================================================================

def plot_confusion_matrix(
    cm: Dict[str, int],
    labels: Sequence[str] = ("benign", "malicious"),
    ax=None,
    title: str = "Confusion matrix",
) -> "plt.Figure":
    """Heatmap of a ``{"tp": ..., "tn": ...}`` dict."""
    fig, ax = _axes(ax)
    matrix = np.array([
        [cm["tn"], cm["fp"]],
        [cm["fn"], cm["tp"]],
    ])
    im = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks([0, 1])
    ax.set_xticklabels([f"pred {labels[0]}", f"pred {labels[1]}"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels([f"true {labels[0]}", f"true {labels[1]}"])
    for i in range(2):
        for j in range(2):
            val = matrix[i, j]
            colour = "white" if val > matrix.max() / 2 else "black"
            ax.text(j, i, f"{val:,}", ha="center", va="center", color=colour,
                    fontsize=14, fontweight="bold")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


# =============================================================================
# ROC curve
# =============================================================================

def plot_roc_curve(
    y_true: np.ndarray,
    y_score: np.ndarray,
    ax=None,
    label: str = "model",
) -> "plt.Figure":
    """ROC curve with diagonal baseline and AUC annotation."""
    from .metrics import auc_roc, binary_metrics

    fig, ax = _axes(ax)
    y_true = np.asarray(y_true).ravel()
    y_score = np.asarray(y_score).ravel()

    # Sort by score descending; walk down the threshold ladder
    order = np.argsort(-y_score)
    y_sorted = y_true[order]
    pos = int((y_sorted == 1).sum())
    neg = int((y_sorted == 0).sum())
    if pos == 0 or neg == 0:
        raise ValueError("ROC needs both positives and negatives")

    tp_cum = np.cumsum(y_sorted == 1)
    fp_cum = np.cumsum(y_sorted == 0)
    tpr = np.concatenate([[0.0], tp_cum / pos])
    fpr = np.concatenate([[0.0], fp_cum / neg])

    auc = auc_roc(y_true, y_score)
    ax.plot(fpr, tpr, lw=2, label=f"{label} (AUC = {auc:.4f})")
    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5, label="random")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


# =============================================================================
# Persistence diagram
# =============================================================================

def plot_persistence_diagram(
    diagrams: Sequence[np.ndarray],
    ax=None,
    max_dim: Optional[int] = None,
    title: str = "Persistence diagram",
) -> "plt.Figure":
    """Birth-vs-death scatter for each homology dimension.

    Parameters
    ----------
    diagrams
        ``[D_0, D_1, ...]`` — the output of
        ``src.detection.tda_anomaly.PersistenceScorer.persistence_diagrams``.
    """
    fig, ax = _axes(ax)
    colours = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]

    max_val = 0.0
    for k, dgm in enumerate(diagrams):
        if max_dim is not None and k > max_dim:
            break
        if dgm is None or len(dgm) == 0:
            continue
        arr = np.asarray(dgm, dtype=np.float64).reshape(-1, 2)
        finite = arr[np.isfinite(arr).all(axis=1)]
        if len(finite) == 0:
            continue
        ax.scatter(finite[:, 0], finite[:, 1], alpha=0.7, s=30,
                   color=colours[k % len(colours)], label=f"H_{k}")
        max_val = max(max_val, float(finite.max()))

    if max_val > 0:
        ax.plot([0, max_val], [0, max_val], "k--", lw=1, alpha=0.5,
                label="birth = death")
    ax.set_xlabel("Birth")
    ax.set_ylabel("Death")
    ax.set_title(title)
    ax.legend(loc="lower right")
    ax.set_aspect("equal", adjustable="box")
    fig.tight_layout()
    return fig


# =============================================================================
# Latency distribution
# =============================================================================

def plot_latency_distribution(
    latencies_ms: Sequence[float],
    target_ms: Optional[float] = None,
    label: str = "component",
    ax=None,
    bins: int = 50,
    title: Optional[str] = None,
) -> "plt.Figure":
    """Histogram + mean/median markers + target line."""
    fig, ax = _axes(ax)
    arr = np.asarray(latencies_ms, dtype=np.float64).ravel()
    if arr.size == 0:
        raise ValueError("latencies_ms is empty")

    ax.hist(arr, bins=bins, alpha=0.65, color="#4c72b0",
            label=f"{label} (n = {arr.size})")
    ax.axvline(arr.mean(), color="#1f77b4", linestyle="-", lw=2,
               label=f"mean = {arr.mean():.3f} ms")
    ax.axvline(np.median(arr), color="#2ca02c", linestyle=":", lw=2,
               label=f"median = {np.median(arr):.3f} ms")
    if target_ms is not None:
        ax.axvline(target_ms, color="red", linestyle="--", lw=2,
                   label=f"target = {target_ms:g} ms")

    ax.set_xlabel("Latency (ms)")
    ax.set_ylabel("Count")
    ax.set_title(title or f"{label} latency distribution")
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


# =============================================================================
# Ablation heatmap
# =============================================================================

def plot_ablation_heatmap(
    ablation_results: Dict[str, Dict[str, float]],
    metrics: Sequence[str] = ("accuracy", "f1", "auc_roc", "adaptive_accuracy"),
    ax=None,
    title: str = "Ablation study",
) -> "plt.Figure":
    """Heatmap of variant × metric, missing values masked."""
    fig, ax = _axes(ax)
    variants = list(ablation_results.keys())
    data = np.array([
        [float(ablation_results[v].get(m, np.nan)) for m in metrics]
        for v in variants
    ])
    masked = np.ma.masked_invalid(data)

    cmap = plt.cm.viridis.copy()
    cmap.set_bad(color="#dddddd")
    im = ax.imshow(masked, cmap=cmap, aspect="auto", vmin=0.0, vmax=1.0)

    ax.set_xticks(range(len(metrics)))
    ax.set_xticklabels(metrics, rotation=45, ha="right")
    ax.set_yticks(range(len(variants)))
    ax.set_yticklabels(variants)
    ax.set_title(title)

    for i, v in enumerate(variants):
        for j, m in enumerate(metrics):
            val = data[i, j]
            if np.isnan(val):
                ax.text(j, i, "n/a", ha="center", va="center", color="black")
            else:
                colour = "white" if val < 0.5 else "black"
                ax.text(j, i, f"{val:.3f}", ha="center", va="center", color=colour)

    fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    fig.tight_layout()
    return fig


# =============================================================================
# Hardware sweep (Eq. 14)
# =============================================================================

def plot_hardware_sweep(
    sweep_T: Sequence[Dict[str, float]],
    sweep_k: Sequence[Dict[str, float]],
    target_ms: float = 1.0,
    figsize: Tuple[float, float] = (12, 4.5),
) -> "plt.Figure":
    """Two-panel figure: latency vs T and latency vs k (Eq. 14)."""
    fig, axes = plt.subplots(1, 2, figsize=figsize)

    ax = axes[0]
    Ts = [r["T_log2"] for r in sweep_T]
    ev = [r["evaluate_ms"] for r in sweep_T]
    vf = [r["verify_ms"] for r in sweep_T]
    ax.plot(Ts, ev, "o-", label="evaluate (2 · T squarings)")
    ax.plot(Ts, vf, "s-", label="verify (128 squarings)")
    ax.axhline(target_ms, color="red", linestyle="--", label=f"{target_ms:g} ms bound")
    ax.set_xlabel("log₂(T)")
    ax.set_ylabel("Latency (ms)")
    ax.set_yscale("log")
    ax.set_title("Eq. 14 — latency vs delay T")
    ax.legend(loc="upper left")

    ax = axes[1]
    ks = [r["pipeline_k"] for r in sweep_k]
    rt = [r["roundtrip_ms"] for r in sweep_k]
    ax.plot(ks, rt, "o-", label="roundtrip (T = 2²⁰)")
    ax.axhline(target_ms, color="red", linestyle="--", label=f"{target_ms:g} ms bound")
    ax.set_xlabel("Pipeline depth k")
    ax.set_ylabel("Latency (ms)")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_title("Eq. 14 — latency vs k (T = 2²⁰)")
    ax.legend(loc="upper right")

    fig.tight_layout()
    return fig


# =============================================================================
# Table 1 reproduction — the flagship plot
# =============================================================================

def plot_table1_reproduction(
    benchmark_json: Dict[str, Any],
    ax=None,
    title: str = "Table 1 reproduction (normalized to target)",
) -> "plt.Figure":
    """Normalized bar chart: measured/target for every Table 1 metric.

    For "higher is better" metrics, ratio ≥ 1.0 passes. For "lower is
    better" metrics, ratio ≤ 1.0 passes. Bars are green for pass, red
    for fail, with the pass threshold line at 1.0.

    Consumes the exact JSON shape written by
    ``experiments/run_benchmark.py``.
    """
    det = benchmark_json["detection"]["metrics"]["ensemble"]
    crypto = benchmark_json["crypto_lwe_ckks"]
    vdf = benchmark_json["vdf"]
    fba = benchmark_json["fba"]
    thr = benchmark_json["throughput"]

    rows = [
        # (label, measured, target, direction)
        ("DGA accuracy",       det["accuracy"],        0.993,  ">="),
        ("DGA F1",             det["f1"],              0.993,  ">="),
        ("DGA AUC-ROC",        det["auc_roc"],         0.998,  ">="),
        ("LWE-CKKS mean",      crypto["mean_ms"],     15.0,    "<="),
        ("LWE-CKKS p99",       crypto["p99_ms"],      15.0,    "<="),
        ("VDF verify",         vdf["verify_latency_ms"],  1.0, "<="),
        ("FBA finality",       fba["finality_mean_ms"], 46.0, "<="),
        ("Throughput",         thr["queries_per_second"], 10_000.0, ">="),
    ]

    labels: List[str] = []
    ratios: List[float] = []
    colours: List[str] = []
    tooltips: List[str] = []
    for label, measured, target, direction in rows:
        if direction == "<=":
            ratio = float(target) / max(float(measured), 1e-12)
            passed = float(measured) <= float(target)
        else:
            ratio = float(measured) / max(float(target), 1e-12)
            passed = float(measured) >= float(target)
        labels.append(label)
        ratios.append(ratio)
        colours.append("#2ca02c" if passed else "#d62728")
        tooltips.append(f"{measured:.3g} vs {target:.3g}")

    fig, ax = _axes(ax)
    y = np.arange(len(labels))
    bars = ax.barh(y, ratios, color=colours, alpha=0.85, edgecolor="black", lw=0.5)
    ax.axvline(1.0, color="black", linestyle="--", lw=1, label="target")
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.invert_yaxis()  # top → bottom reads like Table 1
    ax.set_xlabel("measured / target  (higher = better)")
    ax.set_title(title)
    ax.legend(loc="lower right")

    # Annotate each bar with the raw "measured vs target" text
    for bar, text in zip(bars, tooltips):
        x = bar.get_width()
        ax.text(x + 0.02, bar.get_y() + bar.get_height() / 2,
                text, va="center", ha="left", fontsize=8)

    ax.set_xlim(0, max(max(ratios) * 1.25, 1.5))
    fig.tight_layout()
    return fig


# =============================================================================
# Convenience: render everything from a results directory
# =============================================================================

def render_all(
    results_dir: str = "results",
    output_dir: Optional[str] = None,
) -> List[str]:
    """Render every plot the results directory supports.

    Reads the four JSON artifacts produced by ``experiments/`` and
    writes one PNG per plot into ``output_dir`` (default: ``results_dir``).

    Returns the list of written file paths. Missing artifacts are
    skipped with a log message; this makes the function safe to call
    after a partial run.
    """
    import json
    from pathlib import Path

    res = Path(results_dir)
    out = Path(output_dir) if output_dir else res
    out.mkdir(parents=True, exist_ok=True)
    written: List[str] = []

    def _try(name: str) -> Optional[Dict[str, Any]]:
        p = res / name
        if not p.exists():
            _log.info("render_all: skipping %s (not found)", p)
            return None
        try:
            return json.loads(p.read_text())
        except json.JSONDecodeError as exc:
            _log.warning("render_all: could not parse %s: %s", p, exc)
            return None

    bench = _try("benchmark.json")
    if bench is not None:
        fig = plot_table1_reproduction(bench)
        path = out / "table1_reproduction.png"
        fig.savefig(path)
        plt.close(fig)
        written.append(str(path))

        fig = plot_latency_distribution(
            # Reconstruct a synthetic latency distribution for the plot.
            # Only the summary stats are persisted, so we draw them as
            # a few vertical markers rather than a true histogram.
            [bench["crypto_lwe_ckks"]["mean_ms"]] * 10,
            target_ms=bench["crypto_lwe_ckks"]["target_ms_max"],
            label="LWE-CKKS (mean only)", title="LWE-CKKS latency",
        )
        path = out / "lwe_ckks_latency.png"
        fig.savefig(path)
        plt.close(fig)
        written.append(str(path))

    ablation = _try("ablation.json")
    if ablation is not None:
        fig = plot_ablation_heatmap(ablation)
        path = out / "ablation_heatmap.png"
        fig.savefig(path)
        plt.close(fig)
        written.append(str(path))

    hw = _try("hardware_simulation.json")
    if hw is not None:
        fig = plot_hardware_sweep(hw["sweep_T"], hw["sweep_k"])
        path = out / "hardware_sweep.png"
        fig.savefig(path)
        plt.close(fig)
        written.append(str(path))

    return written


# =============================================================================
# Self-check
# =============================================================================

if __name__ == "__main__":  # pragma: no cover
    import json, logging as _l
    _l.basicConfig(level=_l.INFO)

    if not _MPL_AVAILABLE:
        print("[viz] matplotlib not available — nothing to do")
        raise SystemExit(0)

    # Fake a minimal benchmark.json and render Table 1
    fake = {
        "detection": {"metrics": {"ensemble": {
            "accuracy": 0.993, "f1": 0.991, "auc_roc": 0.998,
            "precision": 0.992, "recall": 0.990,
        }}},
        "crypto_lwe_ckks": {"mean_ms": 12.4, "p99_ms": 14.6, "target_ms_max": 15.0},
        "vdf": {"verify_latency_ms": 0.78, "evaluate_latency_ms": 0.65},
        "fba": {"finality_mean_ms": 46.0},
        "throughput": {"queries_per_second": 12000.0},
    }
    with publication_style():
        fig = plot_table1_reproduction(fake)
        fig.savefig("/tmp/table1_demo.png")
        print("[viz] wrote /tmp/table1_demo.png")

"""Binary classification metrics for CITADEL-DoH experiments.

Promoted from ``experiments/run_benchmark.py`` where the same functions
were inlined. ``binary_metrics`` in ``experiments/run_benchmark`` still
exists for backward compatibility with ``experiments/ablation_study``;
the two implementations are pinned equivalent by
``tests/test_integration.py::test_metrics_module_matches_benchmark``.

Functions
---------
confusion_matrix       — tp/fp/fn/tn dict
binary_metrics         — accuracy/precision/recall/F1/AUC + confusion counts
precision_recall_f1    — convenience triple
auc_roc                — exact Mann–Whitney U (chunked; zero sklearn dep)
calibration_error      — Expected Calibration Error (ECE)
bootstrap_ci           — percentile bootstrap CI for any scalar metric
per_group_metrics      — per-family / per-group breakdowns
"""

from __future__ import annotations

import logging
from typing import Callable, Dict, Optional

import numpy as np

_log = logging.getLogger("citadel.utils.metrics")


# =============================================================================
# Confusion matrix
# =============================================================================

def confusion_matrix(
    y_true: np.ndarray, y_pred: np.ndarray,
) -> Dict[str, int]:
    """Return ``{"tp", "fp", "fn", "tn"}`` for binary predictions."""
    y_true = np.asarray(y_true).astype(np.int32).ravel()
    y_pred = np.asarray(y_pred).astype(np.int32).ravel()
    if y_true.shape != y_pred.shape:
        raise ValueError(
            f"shape mismatch: y_true={y_true.shape}, y_pred={y_pred.shape}"
        )
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


# =============================================================================
# AUC-ROC — exact Mann–Whitney U, chunked to bound memory
# =============================================================================

def auc_roc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact AUC-ROC via Mann–Whitney U.

    Chunked over positives so peak memory is ``chunk × n_neg`` floats
    rather than ``n_pos × n_neg``. For n_pos × n_neg = 250 × 250 this is
    trivial; for 25k × 25k (the full 50k corpus) it stays under 100 MB.

    Returns 0.5 if either class is empty (degenerate input).
    """
    y_true = np.asarray(y_true).ravel()
    y_score = np.asarray(y_score).ravel()
    pos = y_score[y_true == 1]
    neg = y_score[y_true == 0]
    if pos.size == 0 or neg.size == 0:
        return 0.5

    total = 0.0
    chunk = 4096
    for i in range(0, pos.size, chunk):
        p = pos[i : i + chunk]
        cmp = (p[:, None] > neg[None, :]).astype(np.float64) \
            + 0.5 * (p[:, None] == neg[None, :]).astype(np.float64)
        total += float(cmp.sum())
    return total / (pos.size * neg.size)


# =============================================================================
# Binary metrics
# =============================================================================

def binary_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, float]:
    """Full binary-classification metric set, matching
    ``experiments.run_benchmark.binary_metrics`` key-for-key.

    Keys returned: ``accuracy, precision, recall, f1, auc_roc,
    tp, fp, fn, tn``.
    """
    y_true = np.asarray(y_true).astype(np.int32).ravel()
    y_score = np.asarray(y_score).astype(np.float64).ravel()
    y_pred = (y_score >= threshold).astype(np.int32)

    cm = confusion_matrix(y_true, y_pred)
    tp, fp, fn, tn = cm["tp"], cm["fp"], cm["fn"], cm["tn"]

    acc = (tp + tn) / max(tp + tn + fp + fn, 1)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-12)
    auc = auc_roc(y_true, y_score)

    return {
        "accuracy": float(acc),
        "precision": float(prec),
        "recall": float(rec),
        "f1": float(f1),
        "auc_roc": float(auc),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
    }


def precision_recall_f1(
    y_true: np.ndarray, y_score: np.ndarray, threshold: float = 0.5,
) -> Dict[str, float]:
    """Return just ``precision``, ``recall``, ``f1``."""
    m = binary_metrics(y_true, y_score, threshold=threshold)
    return {"precision": m["precision"], "recall": m["recall"], "f1": m["f1"]}


# =============================================================================
# Calibration — ECE
# =============================================================================

def calibration_error(
    y_true: np.ndarray, y_score: np.ndarray, n_bins: int = 10,
) -> float:
    """Expected Calibration Error (ECE).

    ECE = Σ_b (|B_b| / n) · |conf(B_b) − acc(B_b)|

    A well-calibrated classifier that outputs ``p = 0.9`` for a subset
    should be correct on ≈ 90 % of that subset. ECE quantifies the gap.
    """
    if n_bins < 1:
        raise ValueError(f"n_bins must be >= 1, got {n_bins}")
    y_true = np.asarray(y_true).astype(np.float64).ravel()
    y_score = np.asarray(y_score).astype(np.float64).ravel()
    if y_score.size == 0:
        return 0.0
    if y_score.min() < 0.0 or y_score.max() > 1.0:
        raise ValueError("y_score must be in [0, 1] for calibration_error")

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = y_true.size
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        # Last bin is closed on the right so p=1.0 is included
        if i < n_bins - 1:
            mask = (y_score >= lo) & (y_score < hi)
        else:
            mask = (y_score >= lo) & (y_score <= hi)
        if not mask.any():
            continue
        avg_conf = float(y_score[mask].mean())
        avg_acc = float(y_true[mask].mean())
        ece += (mask.sum() / n) * abs(avg_conf - avg_acc)
    return float(ece)


# =============================================================================
# Bootstrap confidence intervals
# =============================================================================

def bootstrap_ci(
    y_true: np.ndarray,
    y_score: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float] = auc_roc,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Dict[str, float]:
    """Percentile bootstrap CI for a scalar metric.

    Parameters
    ----------
    metric_fn
        Callable ``(y_true, y_score) -> float``. Defaults to ``auc_roc``.
        ``lambda t, s: binary_metrics(t, s)["accuracy"]`` is a common
        alternative.
    n_boot
        Bootstrap resamples.
    alpha
        ``0.05`` → 95 % CI.

    Returns
    -------
    dict with ``mean``, ``lower``, ``upper``, ``n_boot``, ``alpha``.
    """
    y_true = np.asarray(y_true).ravel()
    y_score = np.asarray(y_score).ravel()
    n = y_true.size
    if n < 2:
        raise ValueError(f"need >= 2 samples for bootstrap, got {n}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must be in (0,1), got {alpha}")

    rng = np.random.default_rng(seed)
    scores = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        scores[b] = float(metric_fn(y_true[idx], y_score[idx]))

    lo = float(np.percentile(scores, 100 * alpha / 2))
    hi = float(np.percentile(scores, 100 * (1 - alpha / 2)))
    return {
        "mean": float(scores.mean()),
        "lower": lo,
        "upper": hi,
        "n_boot": int(n_boot),
        "alpha": float(alpha),
    }


# =============================================================================
# Per-group breakdowns
# =============================================================================

def per_group_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    group_ids: np.ndarray,
    threshold: float = 0.5,
) -> Dict[str, Dict[str, float]]:
    """Compute binary metrics per group (e.g., per DGA family).

    Returns a dict keyed by the stringified group ID. Groups with zero
    positives or zero negatives still get a row, but ``auc_roc`` will
    be 0.5 (degenerate) rather than NaN — consistent with
    ``auc_roc()``'s contract.
    """
    y_true = np.asarray(y_true).ravel()
    y_score = np.asarray(y_score).ravel()
    group_ids = np.asarray(group_ids).ravel()
    if not (y_true.size == y_score.size == group_ids.size):
        raise ValueError("y_true, y_score, and group_ids must share length")

    out: Dict[str, Dict[str, float]] = {}
    for gid in np.unique(group_ids):
        mask = group_ids == gid
        if mask.sum() == 0:
            continue
        key = "benign" if int(gid) == -1 else f"group_{int(gid)}"
        m = binary_metrics(y_true[mask], y_score[mask], threshold=threshold)
        m["n"] = int(mask.sum())
        out[key] = m
    return out


# =============================================================================
# Self-check
# =============================================================================

if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO)
    rng = np.random.default_rng(42)
    y = rng.integers(0, 2, size=200)
    # Scores correlated with labels → AUC well above 0.5
    s = np.clip(0.7 * y + rng.normal(0, 0.2, size=200), 0, 1)
    print(binary_metrics(y, s))
    print("ECE:", calibration_error(y, s))
    print("AUC CI:", bootstrap_ci(y, s, metric_fn=auc_roc, n_boot=200))

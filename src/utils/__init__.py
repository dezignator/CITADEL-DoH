"""CITADEL-DoH shared utilities.

Consolidates three concerns that were previously inlined in experiment
scripts:

    config_loader  — canonical YAML loading + env overrides + validation
    metrics        — binary metrics, AUC-ROC, calibration, bootstrap CIs
    visualization  — publication-quality plots for Table 1, TDA, latency

Everything here is dependency-light: config_loader needs only PyYAML,
metrics only NumPy, and visualization degrades gracefully when
matplotlib is unavailable.
"""

from .config_loader import (
    ConfigError,
    clear_cache,
    get_nested,
    load_default_config,
    load_hardware_config,
    load_simulation_config,
    load_yaml,
    resolve_seed,
)
from .metrics import (
    auc_roc,
    binary_metrics,
    bootstrap_ci,
    calibration_error,
    confusion_matrix,
    per_group_metrics,
    precision_recall_f1,
)

__all__ = [
    # config_loader
    "ConfigError", "clear_cache", "get_nested",
    "load_default_config", "load_hardware_config",
    "load_simulation_config", "load_yaml", "resolve_seed",
    # metrics
    "auc_roc", "binary_metrics", "bootstrap_ci",
    "calibration_error", "confusion_matrix",
    "per_group_metrics", "precision_recall_f1",
]

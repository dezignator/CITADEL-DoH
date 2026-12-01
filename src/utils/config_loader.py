"""Canonical YAML loading for CITADEL-DoH configurations.

Every downstream module that reads a config from disk goes through this
module, for four reasons:

1. **Caching.** Parsing YAML is slow for large configs. We cache by
   ``(path, mtime_ns)`` so edits are picked up but repeated reads are
   free.
2. **Validation.** Configs are checked against a small schema so a
   missing ``meta`` or ``attack_scenarios`` section fails loudly at load
   time, not three hundred lines into an experiment.
3. **Env override.** ``CITADEL_SEED``, ``CITADEL_OUTPUT_DIR``, and
   ``CITADEL_DATASET_DIR`` let CI / docker / a developer shell override
   specific fields without editing the YAML.
4. **Dotted access.** ``get_nested(cfg, "system.ensemble.weights.tda")``
   reads naturally at call sites without repeating ``["a"]["b"]["c"]``.

The loader is idempotent: loading the same unchanged file twice returns
the identical ``dict`` object (from cache), so mutation *must* be done
on a copy. ``load_*`` functions return deep copies of the cached
payload; callers that want to mutate must do so on the returned object.
"""

from __future__ import annotations

import copy
import logging
import os
from pathlib import Path
from typing import Any, Dict, Optional, Union

import yaml

_log = logging.getLogger("citadel.utils.config")

_SUPPORTED_SCHEMA_VERSION = 1

# path → (mtime_ns, parsed dict)
_YAML_CACHE: Dict[Path, tuple] = {}


# =============================================================================
# Errors
# =============================================================================

class ConfigError(Exception):
    """Raised when a config is missing, malformed, or fails validation."""


# =============================================================================
# Base loader with caching
# =============================================================================

def load_yaml(path: Union[str, Path]) -> Dict[str, Any]:
    """Load a YAML file with mtime-based caching. Returns a deep copy."""
    p = Path(path).expanduser().resolve()
    if not p.exists():
        raise ConfigError(f"config file not found: {p}")
    try:
        mtime_ns = p.stat().st_mtime_ns
    except OSError as exc:
        raise ConfigError(f"cannot stat config file {p}: {exc}") from exc

    cached = _YAML_CACHE.get(p)
    if cached is not None and cached[0] == mtime_ns:
        return copy.deepcopy(cached[1])

    try:
        with open(p, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    except yaml.YAMLError as exc:
        raise ConfigError(f"YAML parse error in {p}: {exc}") from exc
    except OSError as exc:
        raise ConfigError(f"cannot read config file {p}: {exc}") from exc

    if not isinstance(data, dict):
        raise ConfigError(
            f"top-level YAML in {p} must be a mapping, got {type(data).__name__}"
        )

    _YAML_CACHE[p] = (mtime_ns, data)
    return copy.deepcopy(data)


def clear_cache() -> None:
    """Clear the YAML cache (used by tests after rewriting a file)."""
    _YAML_CACHE.clear()


# =============================================================================
# Env overrides
# =============================================================================

def _apply_env_overrides(config: Dict[str, Any]) -> Dict[str, Any]:
    """Apply CITADEL_* env-var overrides to a freshly loaded config."""
    seed = os.environ.get("CITADEL_SEED")
    if seed is not None:
        try:
            config.setdefault("meta", {})["random_seed"] = int(seed)
            _log.debug("env override: meta.random_seed = %s", seed)
        except ValueError as exc:
            raise ConfigError(
                f"CITADEL_SEED must be an integer, got {seed!r}"
            ) from exc

    out_dir = os.environ.get("CITADEL_OUTPUT_DIR")
    if out_dir:
        config.setdefault("meta", {})["output_dir_override"] = out_dir
        _log.debug("env override: output_dir = %s", out_dir)

    ds_dir = os.environ.get("CITADEL_DATASET_DIR")
    if ds_dir:
        config.setdefault("meta", {})["dataset_dir_override"] = ds_dir
        _log.debug("env override: dataset_dir = %s", ds_dir)

    return config


# =============================================================================
# Schema validation — light, but catches the common breakages
# =============================================================================

def _validate_common(config: Dict[str, Any], source: Path) -> None:
    if "meta" not in config:
        raise ConfigError(f"{source} missing required section 'meta'")
    meta = config["meta"]
    if not isinstance(meta, dict):
        raise ConfigError(f"{source} 'meta' section must be a mapping")
    schema_ver = int(meta.get("schema_version", _SUPPORTED_SCHEMA_VERSION))
    if schema_ver > _SUPPORTED_SCHEMA_VERSION:
        _log.warning(
            "config %s schema_version=%d > supported=%d; some fields may be ignored",
            source, schema_ver, _SUPPORTED_SCHEMA_VERSION,
        )


def _validate_simulation(config: Dict[str, Any], source: Path) -> None:
    for section in ("dataset", "dga_families", "attack_scenarios", "benchmarks"):
        if section not in config:
            raise ConfigError(f"{source} missing required section {section!r}")

    ds = config["dataset"]
    if "total_samples" not in ds:
        raise ConfigError(f"{source} dataset.total_samples is required")
    if int(ds["total_samples"]) < 100:
        raise ConfigError(
            f"{source} dataset.total_samples must be >= 100, "
            f"got {ds['total_samples']}"
        )

    split = ds.get("split", {})
    s = sum(float(split.get(k, 0.0)) for k in ("train", "val", "test"))
    if abs(s - 1.0) > 1e-6:
        raise ConfigError(
            f"{source} dataset.split must sum to 1.0, got {s:.6f}"
        )

    fams = config["dga_families"]
    if not isinstance(fams, list) or not fams:
        raise ConfigError(f"{source} dga_families must be a non-empty list")
    ids = set()
    for fam in fams:
        for key in ("name", "family_id", "seed_length", "alphabet",
                    "tld", "entropy_target"):
            if key not in fam:
                raise ConfigError(
                    f"{source} dga_families[{fam.get('name', '?')}] "
                    f"missing {key!r}"
                )
        fid = int(fam["family_id"])
        if fid in ids:
            raise ConfigError(f"{source} duplicate dga family_id: {fid}")
        ids.add(fid)


def _validate_hardware(config: Dict[str, Any], source: Path) -> None:
    for section in ("fpga", "latency_budget_ms"):
        if section not in config:
            raise ConfigError(f"{source} missing required section {section!r}")

    fpga = config["fpga"]
    for key in ("clock_mhz", "pipeline_depth_k", "default_pipeline_depth",
                "modulus_bits"):
        if key not in fpga:
            raise ConfigError(f"{source} fpga.{key} is required")
    if float(fpga["clock_mhz"]) <= 0:
        raise ConfigError(f"{source} fpga.clock_mhz must be > 0")
    if int(fpga["pipeline_depth_k"]) <= 0:
        raise ConfigError(f"{source} fpga.pipeline_depth_k must be > 0")


def _validate_default(config: Dict[str, Any], source: Path) -> None:
    # The "master" config — checked loosely; only require the sections
    # consumed by src.crypto / src.trust / src.detection.
    for section in ("crypto", "trust", "vdf", "tda", "ltc", "system"):
        if section not in config:
            _log.warning(
                "%s missing section %r — downstream code reading it "
                "via get_nested() will see None", source, section,
            )


# =============================================================================
# Typed loaders
# =============================================================================

def load_simulation_config(
    path: Union[str, Path] = "config/simulation_config.yaml",
) -> Dict[str, Any]:
    """Load and validate ``simulation_config.yaml``."""
    p = Path(path)
    cfg = load_yaml(p)
    _validate_common(cfg, p)
    _validate_simulation(cfg, p)
    return _apply_env_overrides(cfg)


def load_hardware_config(
    path: Union[str, Path] = "config/hardware_config.yaml",
) -> Dict[str, Any]:
    """Load and validate ``hardware_config.yaml``."""
    p = Path(path)
    cfg = load_yaml(p)
    _validate_common(cfg, p)
    _validate_hardware(cfg, p)
    return _apply_env_overrides(cfg)


def load_default_config(
    path: Union[str, Path] = "config/default_config.yaml",
) -> Dict[str, Any]:
    """Load and validate ``default_config.yaml``."""
    p = Path(path)
    cfg = load_yaml(p)
    _validate_common(cfg, p)
    _validate_default(cfg, p)
    return _apply_env_overrides(cfg)


# =============================================================================
# Convenience helpers
# =============================================================================

def get_nested(
    config: Dict[str, Any], dotted: str, default: Any = None,
) -> Any:
    """Read ``dotted.key.path`` from ``config``; return ``default`` if absent.

    >>> get_nested({"a": {"b": {"c": 42}}}, "a.b.c")
    42
    >>> get_nested({"a": {}}, "a.b.c", default=0)
    0
    """
    if not dotted:
        return config
    node: Any = config
    for part in dotted.split("."):
        if not isinstance(node, dict):
            return default
        if part not in node:
            return default
        node = node[part]
    return node


def resolve_seed(config: Dict[str, Any], fallback: int = 42) -> int:
    """Return the effective random seed for a config.

    Resolution order (first non-None wins):
        1. ``CITADEL_SEED`` env var (applied by ``_apply_env_overrides``)
        2. ``config["meta"]["random_seed"]``
        3. ``fallback``
    """
    env = os.environ.get("CITADEL_SEED")
    if env is not None:
        try:
            return int(env)
        except ValueError:
            pass
    seed = get_nested(config, "meta.random_seed")
    if seed is not None:
        try:
            return int(seed)
        except (TypeError, ValueError):
            pass
    return int(fallback)


# =============================================================================
# Self-check
# =============================================================================

if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO)
    cfg = load_simulation_config()
    print(f"[sim] sections = {list(cfg.keys())}")
    print(f"[sim] total_samples = {get_nested(cfg, 'dataset.total_samples')}")
    print(f"[sim] seed = {resolve_seed(cfg)}")

    hw = load_hardware_config()
    print(f"[hw] fpga.device = {get_nested(hw, 'fpga.device')}")
    print(f"[hw] clk_ns = {1000.0 / float(get_nested(hw, 'fpga.clock_mhz')):.2f}")

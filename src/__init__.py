"""CITADEL-DoH — Quantum-Enhanced Autonomous DNS over HTTPS Security.

Top-level package initialiser.

Public API surface:

    from src.crypto.lwe_ckks import HybridLWECKKS
    from src.crypto.vdf import FPGAVDF
    from src.crypto.bls_signatures import BLSResolverKey
    from src.trust.pot_protocol import PoTNetwork
    from src.trust.fba_consensus import FBAConsensus
    from src.detection.tda_anomaly import TDAAnomalyDetector
    from src.detection.ltc_model import LTCAnomalyModel

This module deliberately keeps side effects to a minimum: import-time work
is limited to version resolution and configuring the root logger.
"""

from __future__ import annotations

import logging
import os
import sys

__version__ = "1.0.0"
__paper__ = "Ali & Chen — Quantum-Enhanced Autonomous DNS over HTTPS Security"

# --- Root logger ----------------------------------------------------------
_LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)-32s | %(message)s"
_DEFAULT_LEVEL = os.environ.get("CITADEL_LOG_LEVEL", "INFO").upper()

_logger = logging.getLogger("citadel")
if not _logger.handlers:
    _handler = logging.StreamHandler(sys.stdout)
    _handler.setFormatter(logging.Formatter(_LOG_FORMAT, datefmt="%Y-%m-%d %H:%M:%S"))
    _logger.addHandler(_handler)
_logger.setLevel(_DEFAULT_LEVEL)
_logger.propagate = False

# --- Public subpackage list -----------------------------------------------
_SUBPACKAGES = (
    "crypto",
    "trust",
    "detection",
    "dns",
    "utils",
)

__all__ = [
    "__version__",
    "__paper__",
    "__logger__",
    "get_logger",
    "SUBPACKAGES",
    "VERSION",
]

# Backwards-compatible alias (some downstream scripts use VERSION).
VERSION = __version__

# Expose the subpackage tuple for introspection / CI checks.
SUBPACKAGES = _SUBPACKAGES

__logger__ = _logger


def get_logger(name: str | None = None) -> logging.Logger:
    """Return a child logger namespaced under ``citadel``.

    Parameters
    ----------
    name : str | None
        Suffix appended to ``citadel.``. When ``None``, returns the root
        CITADEL logger.

    Examples
    --------
    >>> log = get_logger("crypto.lwe")
    >>> log.name
    'citadel.crypto.lwe'
    """
    if not name:
        return _logger
    return _logger.getChild(name)


def _verify_subpackages() -> None:
    """Emit a warning if an expected subpackage is missing.

    This is intentionally non-fatal: partial installs (e.g. crypto-only
    containers) must remain functional. CI additionally runs a strict
    variant of this check in tests/test_package_integrity.py.
    """
    import importlib

    for sub in _SUBPACKAGES:
        try:
            importlib.import_module(f"src.{sub}")
        except ImportError as exc:  # noqa: BLE001
            _logger.warning("subpackage src.%s not importable: %s", sub, exc)


# Do not import subpackages eagerly — keep __init__ cheap for CLI tools.

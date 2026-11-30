"""Pytest suite for src/crypto — pins every claim made in Section 3.

Run:
    pytest tests/test_crypto.py -v --cov=src/crypto --cov-report=term-missing

The test matrix mirrors the three cryptographic pillars of the paper:
    1. Hybrid LWE-CKKS (Eq. 16, 17)       — correctness, tamper detection,
                                            homomorphic eval, < 15 ms bound.
    2. Wesolowski VDF (Eq. 12–14)          — evaluate/verify round-trip,
                                            tamper rejection, FPGA latency.
    3. BLS12-381 (Eq. 9, 10)               — single + aggregate signature,
                                            quorum, tamper rejection.
"""

from __future__ import annotations

import math
import time

import numpy as np
import pytest

from src.crypto.fpga_accelerator import CycleAccurateFPGA, FPGAConfig
from src.crypto.bls_signatures import (
    BLS_AVAILABLE,
    BLSAggregateSignature,
    BLSResolverKey,
)
from src.crypto.lwe_ckks import (
    HybridLWECKKS,
    LWEScheme,
    _NumpyToyCKKS,
)
from src.crypto.vdf import FPGAVDF, VDFParameters


# ---------------------------------------------------------------------------
# Small parameters keep the suite under ~30 s.
# ---------------------------------------------------------------------------
LWE

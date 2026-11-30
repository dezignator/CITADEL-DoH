"""CITADEL-DoH cryptographic primitives.

This subpackage implements the three cryptographic pillars described in
Section 3 of the paper:

    1. ``lwe_ckks``       — hybrid LWE + CKKS encryption (Eq. 16, 17)
    2. ``vdf``            — FPGA-accelerated Wesolowski VDF (Eq. 12–15)
    3. ``bls_signatures`` — BLS12-381 threshold signatures (Eq. 9, 10)
    4. ``fpga_accelerator``— cycle-accurate FPGA model (Eq. 14)

The public classes intentionally share a *functional* programming style
where possible: inputs are not mutated, and secrets live in dedicated
dataclass fields rather than global state.
"""

from __future__ import annotations

from .lwe_ckks import (
    HybridLWECKKS,
    LWECiphertext,
    CKKSBackend,
    HybridCiphertext,
    HybridDecryptionResult,
)
from .vdf import (
    FPGAVDF,
    VDFProof,
    VDFParameters,
)
from .bls_signatures import (
    BLSResolverKey,
    BLSAggregateSignature,
    BLS_AVAILABLE,
)
from .fpga_accelerator import (
    FPGAConfig,
    CycleAccurateFPGA,
)

__all__ = [
    # Hybrid LWE-CKKS
    "HybridLWECKKS",
    "LWECiphertext",
    "CKKSBackend",
    "HybridCiphertext",
    "HybridDecryptionResult",
    # VDF
    "FPGAVDF",
    "VDFProof",
    "VDFParameters",
    # BLS
    "BLSResolverKey",
    "BLSAggregateSignature",
    "BLS_AVAILABLE",
    # FPGA
    "FPGAConfig",
    "CycleAccurateFPGA",
]

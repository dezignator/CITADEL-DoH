"""FPGA-accelerated Verifiable Delay Functions for CITADEL-DoH.

This module implemented the temporal-ordering primitive used for tamper-
evident DNS query integrity (Section 3.7 of the paper).

Equation anchors
----------------
Eq. 12 — Wesolowski evaluation:
    y  = x^(2^T) mod N
    π  = x^(⌊2^T / l⌋) mod N          (paper notation: π = x^(2^[T/t]))
Eq. 13 — Wesolowski verification:
    π^l · x^(2^T mod l) ≡ y  (mod N)  (paper simplified: y ≟ π^l mod N)
Eq. 14 — FPGA latency model (see src/crypto/fpga_accelerator.py):
    t_latency = ⌈T / k⌉ · t_clk
Eq. 15 — Grothendieck-style reformulation (theoretical hook only; a docstring
         records it for the ablation narrative, but no runtime code depends
         on the scheme-theoretic formulation).

Operational modes
-----------------
``compute``  — really evaluates the VDF. Used for validation, tests, and
               small-T benchmarking. For T_log2 = 20 this takes ≈ 2 s in
               CPython (2048-bit N, ~2·T squarings); production dispatches
               the same workload to FPGA hardware.
``simulate`` — does NOT compute anything; returns the FPGA latency model
               estimate. This is the mode the paper's benchmark harness
               invoked to reproduce the "< 1 ms verification" claim from
               Table 1.
"""

from __future__ import annotations

import hashlib
import logging
import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from src import get_logger
from src.crypto.fpga_accelerator import CycleAccurateFPGA, FPGAConfig

_log = get_logger("crypto.vdf")


# =============================================================================
# Constants
# =============================================================================

_DEFAULT_T_LOG2 = 20                    # 2^20 ≈ 1.05e6 squarings
_DEFAULT_MODULUS_BITS = 2048
_DEFAULT_PRIME_SECURITY_BITS = 128

# Miller–Rabin bases: deterministic for n < 3.317e24, and we additionally run
# 40 fixed rounds for larger candidates. This gave sufficient confidence at
# 128- and 1024-bit scales during development.
_MR_BASES_SMALL = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)


# =============================================================================
# Number-theoretic helpers
# =============================================================================

def _is_probable_prime(n: int, rounds: int = 40) -> bool:
    """Miller–Rabin primality test.

    Deterministic for n < 3.317e24 (the first 12 bases), probabilistic
    beyond that with 40 rounds of random witnesses. All of our prime
    candidates were ≥ 2^128, so the small-base set was used as a fast
    pre-filter and the random witnesses provided the actual guarantee.
    """
    if n < 2:
        return False
    for p in _MR_BASES_SMALL:
        if n == p:
            return True
        if n % p == 0:
            return False

    # Write n-1 = d * 2^r with d odd
    d = n - 1
    r = 0
    while d % 2 == 0:
        d //= 2
        r += 1

    import secrets as _secrets  # only used for larger candidates
    witnesses: List[int] = list(_MR_BASES_SMALL)
    # Add extra deterministic-but-diversified witnesses from n itself
    for _ in range(max(0, rounds - len(_MR_BASES_SMALL))):
        witnesses.append(_secrets.randbelow(n - 3) + 2)

    for a in witnesses:
        if a % n == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(r - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def _next_prime(n: int) -> int:
    """Smallest prime ≥ n."""
    if n <= 2:
        return 2
    if n % 2 == 0:
        n += 1
    while not _is_probable_prime(n):
        n += 2
    return n


def _prime_from_seed(seed: bytes, counter: int, bits: int) -> int:
    """Deterministically derive a `bits`-bit prime from (seed, counter)."""
    assert bits >= 128, "prime bits must be >= 128 for any security claim"
    material = seed + counter.to_bytes(4, "big")
    raw = hashlib.shake_256(material).digest(bits // 8 + 8)
    n = int.from_bytes(raw, "big")
    # Force top two bits so that p*q lands in the intended modulus range
    n |= 1 << (bits - 1)
    n |= 1 << (bits - 2)
    n |= 1                                         # odd
    return _next_prime(n)


# =============================================================================
# Data classes
# =============================================================================

@dataclass(frozen=True)
class VDFParameters:
    """Parameters for the Wesolowski VDF (Eq. 12, 13)."""
    delay_T_log2: int = _DEFAULT_T_LOG2
    modulus_bits: int = _DEFAULT_MODULUS_BITS
    prime_security_bits: int = _DEFAULT_PRIME_SECURITY_BITS

    def __post_init__(self) -> None:
        if self.delay_T_log2 < 1:
            raise ValueError("delay_T_log2 must be >= 1")
        if self.modulus_bits < 256:
            raise ValueError("modulus_bits must be >= 256")
        if self.prime_security_bits < 32:
            raise ValueError("prime_security_bits must be >= 32")

    @property
    def T(self) -> int:
        """Delay parameter T = 2^T_log2 (number of squarings)."""
        return 1 << self.delay_T_log2


@dataclass
class VDFProof:
    """A Wesolowski VDF proof (Eq. 12)."""
    y: int                              # output x^(2^T)
    pi: int                             # proof  x^(⌊2^T/l⌋)
    l: int                              # Fiat–Shamir prime derived from y
    T: int                              # delay parameter
    x_hash: bytes = b""                 # SHA-256 of the input, for auditing
    simulated: bool = False             # True when produced by mode='simulate'
    simulated_latency_ms: float = 0.0
    compute_latency_ms: float = 0.0     # wall time of actual compute (if any)

    def __repr__(self) -> str:  # concise repr — never leaks full big ints
        return (
            f"VDFProof(T={self.T}, y_bits={self.y.bit_length()}, "
            f"pi_bits={self.pi.bit_length()}, l_bits={self.l.bit_length()}, "
            f"simulated={self.simulated})"
        )


# =============================================================================
# VDF
# =============================================================================

class FPGAVDF:
    """Wesolowski VDF with FPGA dispatch hooks (Eq. 12–14).

    Parameters
    ----------
    params
        ``VDFParameters`` (defaults match ``config/default_config.yaml``).
    fpga_config
        Optional ``FPGAConfig``; a default 200 MHz / k=16 config is used
        when omitted, matching the hardware profile in the paper.
    seed
        Seed for deterministic RSA modulus generation. Production
        deployments should pre-generate N offline; the seed path exists
        so that CI and unit tests run against reproducible moduli.
    """

    _MODULUS_CACHE: Dict[Tuple[int, int], int] = {}

    def __init__(
        self,
        params: Optional[VDFParameters] = None,
        fpga_config: Optional[FPGAConfig] = None,
        seed: int = 42,
    ) -> None:
        self.params = params or VDFParameters()
        self.fpga = CycleAccurateFPGA(config=fpga_config or FPGAConfig())
        self._seed = int(seed)
        self._N = self._get_or_build_modulus()

    # ------------------------------------------------------------------
    # Modulus generation
    # ------------------------------------------------------------------
    def _get_or_build_modulus(self) -> int:
        key = (self.params.modulus_bits, self._seed)
        if key in self._MODULUS_CACHE:
            return self._MODULUS_CACHE[key]

        seed_bytes = hashlib.sha256(self._seed.to_bytes(16, "big")).digest()
        p_bits = self.params.modulus_bits // 2
        p = _prime_from_seed(seed_bytes, counter=0, bits=p_bits)
        q = _prime_from_seed(seed_bytes, counter=1, bits=p_bits)
        while q == p:
            q = _next_prime(q + 2)

        N = p * q
        if N.bit_length() < self.params.modulus_bits - 1:
            raise RuntimeError("modulus generation fell short of requested bits")

        self._MODULUS_CACHE[key] = N
        _log.info(
            "VDF modulus: %d bits, T=2^%d, prime_bits=%d",
            N.bit_length(),
            self.params.delay_T_log2,
            self.params.prime_security_bits,
        )
        return N

    @property
    def modulus(self) -> int:
        return self._N

    # ------------------------------------------------------------------
    # Hash-to-prime (Fiat–Shamir)
    # ------------------------------------------------------------------
    def _hash_to_prime(self, y: int) -> int:
        """Derive a prime challenge l from y (Fiat–Shamir transform)."""
        y_bytes = y.to_bytes((y.bit_length() + 7) // 8 or 1, "big")
        bits = self.params.prime_security_bits
        counter = 0
        # Limit attempts to avoid pathological loops; probability of >64
        # failures is negligible for real primes.
        for _ in range(4096):
            digest = hashlib.sha256(y_bytes + counter.to_bytes(4, "big")).digest()
            # Expand to requested prime width using SHAKE-256 for uniformity
            expanded = hashlib.shake_256(digest).digest(bits // 8 + 8)
            candidate = int.from_bytes(expanded, "big")
            candidate |= 1 << (bits - 1)             # top bit set
            candidate |= 1                           # odd
            if _is_probable_prime(candidate):
                return candidate
            counter += 1
        raise RuntimeError("hash_to_prime exceeded attempt budget")

    # ------------------------------------------------------------------
    # Evaluation (prover side)
    # ------------------------------------------------------------------
    def evaluate(self, x: bytes, mode: str = "compute") -> VDFProof:
        """Evaluate the VDF on input ``x``.

        Parameters
        ----------
        x
            Arbitrary bytes (typically the query ID or qname hash).
        mode
            ``"compute"`` really evaluates the VDF (fast only for small T).
            ``"simulate"`` returns the FPGA-model timing without executing.
        """
        if mode not in ("compute", "simulate"):
            raise ValueError(f"unknown mode: {mode!r}")

        x_int = int.from_bytes(hashlib.sha256(x).digest(), "big") % self._N
        T = self.params.T

        if mode == "simulate":
            # FPGA-model estimate of a *full* evaluate (y + π) round
            latency_ms = self.fpga.vdf_evaluate_latency_ms(T)
            return VDFProof(
                y=0,
                pi=0,
                l=1,
                T=T,
                x_hash=hashlib.sha256(x).digest(),
                simulated=True,
                simulated_latency_ms=latency_ms,
            )

        # ---- real compute (Eq. 12) ----
        t0 = time.perf_counter()
        # y = x^(2^T) mod N   --   exponent = 1 << T
        y = pow(x_int, 1 << T, self._N)

        l = self._hash_to_prime(y)

        # π = x^(⌊2^T / l⌋) mod N
        # Note: 1 << T is 2^T as an integer; the quotient is huge but
        # Python's pow handles it in ~T squarings.
        pi = pow(x_int, (1 << T) // l, self._N)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        _log.debug(
            "VDF evaluated: T=2^%d, T_int=%d, l_bits=%d, wall=%.3f ms",
            self.params.delay_T_log2,
            T,
            l.bit_length(),
            dt_ms,
        )
        return VDFProof(
            y=y,
            pi=pi,
            l=l,
            T=T,
            x_hash=hashlib.sha256(x).digest(),
            simulated=False,
            compute_latency_ms=dt_ms,
        )

    # ------------------------------------------------------------------
    # Verification (Eq. 13)
    # ------------------------------------------------------------------
    def verify(self, x: bytes, proof: VDFProof) -> bool:
        """Verify a VDF proof. Returns ``True`` iff the proof is valid.

        The check uses the *complete* Wesolowski identity:

            π^l · x^(2^T mod l) ≡ y  (mod N)

        which reduces to the paper's Eq. 13 (``y ≟ π^l``) when
        ``2^T ≡ 0 (mod l)`` — never true for odd l — so the residual term
        is what binds y back to the specific input x.
        """
        if proof.simulated:
            # Simulated proofs carry no cryptographic content.
            return False
        if proof.T != self.params.T:
            return False

        # 1. Fiat–Shamir binding: l must equal H_prime(y)
        if self._hash_to_prime(proof.y) != proof.l:
            return False

        # 2. Wesolowski identity (Eq. 13, complete form)
        x_int = int.from_bytes(hashlib.sha256(x).digest(), "big") % self._N
        T = proof.T
        left = (pow(proof.pi, proof.l, self._N)
                * pow(x_int, pow(2, T, proof.l), self._N)) % self._N
        return left == (proof.y % self._N)

    # ------------------------------------------------------------------
    # Latency accessors (Table 1)
    # ------------------------------------------------------------------
    def estimated_verify_latency_ms(self) -> float:
        """Modeled verification latency (Eq. 14; ~128 squarings)."""
        return self.fpga.vdf_verify_latency_ms(self.params.prime_security_bits)

    def estimated_evaluate_latency_ms(self) -> float:
        """Modeled evaluate latency (2·T squarings, split y + π)."""
        return self.fpga.vdf_evaluate_latency_ms(self.params.T)

    # ------------------------------------------------------------------
    # Grothendieck formulation (Eq. 15) — documentation hook only
    # ------------------------------------------------------------------
    def grothendieck_formulation(self, x: bytes, y: Optional[int] = None,
                                 T: Optional[int] = None) -> Dict[str, str]:
        """Record the scheme-theoretic interpretation of the VDF (Eq. 15).

        In Section 3.7.3 the paper reformulated Wesolowski's construction in
        Grothendieck's relative-scheme language:

            VDF : Spec(Z[X] / (X^{2^T} - y))  →  Spec(Z)

        The map forgets the closed point X = x and returns to the base
        ring Z; the delay T is the exponent tower 2^T. This formulation
        guided the choice to offload evaluation to the FPGA (Montgomery
        multipliers implement the Z-algebra multiplications), but it is
        a narrative artefact only — no runtime path executes scheme
        constructions.
        """
        return {
            "affine_scheme": (
                f"Spec(Z[X] / (X^({1 << (T if T is not None else self.params.T)} - 1) "
                f"- y)) with y={'<pending>' if y is None else y.bit_length()}"
            ),
            "base_scheme": "Spec(Z)",
            "structure_morphism": "forgetful map (X = x ↦ x^(2^T) = y)",
            "delay": f"T = 2^{self.params.delay_T_log2}",
            "input_hash_sha256": hashlib.sha256(x).hexdigest(),
            "purpose": "justifies FPGA acceleration (Section 3.7.3); "
                       "no runtime effect",
        }


# =============================================================================
# Quick self-check when run as a script
# =============================================================================

if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO)
    # Small T so this finishes quickly.
    params = VDFParameters(delay_T_log2=8, modulus_bits=512, prime_security_bits=64)
    vdf = FPGAVDF(params=params, seed=42)

    proof = vdf.evaluate(b"query-id-42", mode="compute")
    print(f"[compute] {proof}")
    print(f"[verify]  {vdf.verify(b'query-id-42', proof)}")
    print(f"[tamper]  {vdf.verify(b'query-id-43', proof)}")

    sim = vdf.evaluate(b"query-id-42", mode="simulate")
    print(f"[simulate] {sim}")
    print(f"[simulate latency] {sim.simulated_latency_ms:.4f} ms")

    print(f"[grothendieck] {vdf.grothendieck_formulation(b'query-id-42')}")

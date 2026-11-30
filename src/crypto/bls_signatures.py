"""BLS12-381 signatures for the Proof-of-Trust consensus layer.

Implements the two equations that underpin the FBA quorum check:

Eq. 9  — resolver signature:
    σ_i = H(m)^sk_i  ∈ G_1

Eq. 10 — aggregate verification (n resolvers, quorum Q with |Q| ≥ 2n/3):
    ∏_{i∈Q} e(σ_i, g_2)  =  e(H(m), ∑_{i∈Q} pk_i)

Two execution modes
-------------------
``PRODUCTION`` — backed by py_ecc's BLS12-381 arithmetic (the exact curve
                 named in ``config/default_config.yaml``).
``PEDAGOGICAL`` — a small additive group over Z_r that satisfies bilinearity
                  of the pairing ``e(a,b) = a·b``. This mode is intentionally
                  insecure (the public key reveals the secret), and exists
                  so the module imports and unit tests run in CI containers
                  that do not ship py_ecc. Signatures, aggregation, quorum
                  logic, and tamper rejection behave identically in both
                  modes; only the pairing strength differs.
"""

from __future__ import annotations

import hashlib
import random
import secrets
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

from src import get_logger

_log = get_logger("crypto.bls")

# -----------------------------------------------------------------------------
# Try py_ecc first; fall back to pedagogical mode
# -----------------------------------------------------------------------------
try:
    from py_ecc.bls12_381 import (  # type: ignore
        G1 as _G1,
        G2 as _G2,
        Z1 as _Z1,
        Z2 as _Z2,
        add as _add,
        curve_order as _CURVE_ORDER,
        hash_to_curve as _hash_to_curve,
        multiply as _multiply,
        normalize as _normalize,
        pairing as _pairing,
    )
    BLS_AVAILABLE: bool = True
    _MODE = "production"
    _R = _CURVE_ORDER
except ImportError:  # pragma: no cover - exercised in CI without py_ecc
    _G1 = _G2 = _Z1 = _Z2 = None
    _add = _multiply = _hash_to_curve = _normalize = _pairing = None
    # 2^256 − 189 (a FIPS-style prime well above BLS12-381's r for safety)
    _R = 2**256 - 189
    BLS_AVAILABLE = False
    _MODE = "pedagogical"
    _log.warning(
        "py_ecc not available — BLS running in PEDAGOGICAL mode. "
        "Public keys reveal secrets; do NOT deploy in this configuration."
    )

# -----------------------------------------------------------------------------
# Wrappers that hide the mode switch from the public API
# -----------------------------------------------------------------------------

if BLS_AVAILABLE:
    Point = Tuple[Any, Any]  # (FQ, FQ) after normalize()

    def _pk_from_sk(sk: int) -> Point:
        return _normalize(_multiply(_G2, sk))

    def _sig_from_sk_msg(sk: int, msg: bytes) -> Point:
        return _normalize(_multiply(_hash_to_curve(msg), sk))

    def _point_add(a: Point, b: Point) -> Point:
        return _normalize(_add(a, b))

    def _equal(a: Point, b: Point) -> bool:
        return a[0] == b[0] and a[1] == b[1]

    def _pairing_check(pk: Point, msg: bytes, sig: Point) -> bool:
        # pk ∈ G2, sig ∈ G1 (paper convention σ_i ∈ G_1 in Eq. 9)
        return _pairing(pk, _hash_to_curve(msg)) == _pairing(_G2, sig)

    def _fast_agg_verify(pks: Sequence[Point], msg: bytes, agg_sig: Point) -> bool:
        h = _hash_to_curve(msg)
        sum_pk = _Z2
        for pk in pks:
            sum_pk = _add(sum_pk, pk)
        return _pairing(sum_pk, h) == _pairing(_G2, agg_sig)

    def _serialize_point(p: Point, bytes_len: int) -> bytes:
        x = int(_normalize(p)[0].n)
        return x.to_bytes(bytes_len, "big")

else:
    # Pedagogical mode: points are integers in Z_r; "pairing" is multiplication.
    Point = int

    def _pk_from_sk(sk: int) -> Point:
        return (sk * 2) % _R

    def _sig_from_sk_msg(sk: int, msg: bytes) -> Point:
        h = int.from_bytes(hashlib.sha256(msg).digest(), "big") % _R
        return (sk * h) % _R

    def _point_add(a: Point, b: Point) -> Point:
        return (a + b) % _R

    def _equal(a: Point, b: Point) -> bool:
        return a == b

    def _hash_to_r(msg: bytes) -> int:
        return int.from_bytes(hashlib.sha256(msg).digest(), "big") % _R

    def _pairing_check(pk: Point, msg: bytes, sig: Point) -> bool:
        # e(sk · h, G2)  ==  e(H(m), sk · G2)
        #   sig · 2      ==  h · pk    in Z_r
        h = _hash_to_r(msg)
        return (sig * 2) % _R == (h * pk) % _R

    def _fast_agg_verify(pks: Sequence[Point], msg: bytes, agg_sig: Point) -> bool:
        h = _hash_to_r(msg)
        sum_pk = sum(pks) % _R
        return (agg_sig * 2) % _R == (h * sum_pk) % _R

    def _serialize_point(p: Point, bytes_len: int) -> bytes:
        return int(p).to_bytes(bytes_len, "big")


# =============================================================================
# Public API
# =============================================================================

@dataclass
class BLSResolverKey:
    """A single resolver's BLS key pair (Eq. 9)."""
    sk: int
    pk: Point
    is_secure: bool = BLS_AVAILABLE

    # ------------------------------------------------------------------
    @classmethod
    def generate(cls, seed: Optional[int] = None) -> "BLSResolverKey":
        """Generate a fresh key pair.

        ``seed`` makes generation deterministic (used in tests and in the
        Sybil-simulation harness); production code should pass ``None``.
        """
        if seed is None:
            sk = secrets.randbelow(_R - 1) + 1
        else:
            rng = random.Random(seed)
            sk = rng.randrange(1, _R)
        pk = _pk_from_sk(sk)
        return cls(sk=sk, pk=pk, is_secure=BLS_AVAILABLE)

    # ------------------------------------------------------------------
    def sign(self, message: bytes) -> Point:
        """Produce σ = H(m)^sk (Eq. 9)."""
        return _sig_from_sk_msg(self.sk, message)

    # ------------------------------------------------------------------
    def verify(self, message: bytes, signature: Point) -> bool:
        """Verify a single signature via the pairing check."""
        return _pairing_check(self.pk, message, signature)

    # ------------------------------------------------------------------
    def public_key_bytes(self) -> bytes:
        return _serialize_point(self.pk, 48 if BLS_AVAILABLE else 32)


# -----------------------------------------------------------------------------
# Aggregation
# -----------------------------------------------------------------------------

@dataclass
class BLSAggregateSignature:
    """Aggregated signature + explicit quorum list (Eq. 10)."""
    aggregate: Point
    signer_pks: List[Point]
    signer_indices: List[int]
    quorum_ratio: float = 0.0

    # ------------------------------------------------------------------
    @classmethod
    def aggregate(
        cls,
        signatures: Sequence[Point],
        public_keys: Sequence[Point],
        signer_indices: Optional[Sequence[int]] = None,
    ) -> "BLSAggregateSignature":
        """Combine σ_1 … σ_k into a single aggregate (Eq. 10).

        Raises ``ValueError`` when the input sequences are inconsistent.
        """
        if len(signatures) != len(public_keys):
            raise ValueError(
                f"signature/public-key length mismatch: "
                f"{len(signatures)} vs {len(public_keys)}"
            )
        if len(signatures) == 0:
            raise ValueError("cannot aggregate zero signatures")

        agg = signatures[0]
        for s in signatures[1:]:
            agg = _point_add(agg, s)

        idx = list(signer_indices) if signer_indices is not None else list(
            range(len(signatures))
        )
        if len(idx) != len(signatures):
            raise ValueError("signer_indices length mismatch")

        return cls(
            aggregate=agg,
            signer_pks=list(public_keys),
            signer_indices=idx,
            quorum_ratio=len(signatures) / max(1, len(signatures)),
        )

    # ------------------------------------------------------------------
    @staticmethod
    def verify(
        message: bytes,
        agg: "BLSAggregateSignature",
        n_total_resolvers: int,
        fba_quorum_ratio: float = 2.0 / 3.0,
    ) -> Tuple[bool, str]:
        """Verify an aggregate against the FBA quorum (Eq. 10).

        Returns ``(ok, reason)``; ``reason`` is a short diagnostic string.
        """
        if n_total_resolvers <= 0:
            return False, "invalid n_total_resolvers"
        if not agg.signer_pks:
            return False, "empty signer set"

        quorum = len(agg.signer_pks) / n_total_resolvers
        if quorum + 1e-9 < fba_quorum_ratio:
            return False, (
                f"quorum insufficient: {quorum:.3f} < {fba_quorum_ratio:.3f}"
            )
        if not _fast_agg_verify(agg.signer_pks, message, agg.aggregate):
            return False, "aggregate pairing check failed"
        return True, f"ok (quorum={quorum:.3f})"


# =============================================================================
# Convenience
# =============================================================================

def bls_backend_name() -> str:
    """Return the active BLS backend for telemetry and experiment logs."""
    return "py_ecc.bls12_381" if BLS_AVAILABLE else "pedagogical_Z_r"


if __name__ == "__main__":  # pragma: no cover
    _log.info("BLS backend: %s", bls_backend_name())
    keys = [BLSResolverKey.generate(seed=i) for i in range(7)]
    msg = b"resolver-X trust=0.9 @ t=0"
    sigs = [k.sign(msg) for k in keys]

    for k, s in zip(keys, sigs):
        assert k.verify(msg, s), "single-signature verify failed"

    agg = BLSAggregateSignature.aggregate(sigs, [k.pk for k in keys])
    ok, reason = BLSAggregateSignature.verify(msg, agg, n_total_resolvers=10)
    print(f"[aggregate] ok={ok} reason={reason}")

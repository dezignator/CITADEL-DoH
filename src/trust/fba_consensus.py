"""Federated Byzantine Agreement (FBA) consensus for CITADEL-DoH.

Equation 10 anchor
------------------
For ``n`` resolvers, consensus requires a quorum set ``Q``:

    ∃Q ⊆ {1,…,n}, |Q| ≥ 2n/3,
    s.t.  ∏_{i∈Q} e(σ_i, g_2) = e(H(m), Σ_{i∈Q} pk_i)

Fault-tolerance bound (Section 3.6.4)
-------------------------------------
FBA safety holds iff  n ≥ 3f + 1, i.e. f < n/3, where f is the maximum
number of Byzantine resolvers the network can tolerate. For the
reference deployment ``n = 21``, ``f_max = 6`` — the exact boundary that
``config/simulation_config.yaml`` exercises (``n_sybil_nodes = 7`` is
deliberately one above the bound to demonstrate rejection).

Design notes
------------
* A ``QuorumCertificate`` (QC) is the signed object that attests:
  "at least ⌈2n/3⌉ resolvers endorsed ``message``."  It is *not* a proof
  of truth — it is a proof of *supermajority agreement*, which is what
  the PoT protocol consumes to elevate a resolver's trust score.
* Duplicate signer indices are rejected outright (a Sybil's easiest
  attack is submitting the same signature twice).
* The QC does *not* pin a height by itself — ``height`` and ``fba_round``
  are metadata so the calling layer (``pot_protocol``) can order QCs.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

from src import get_logger
from src.crypto.bls_signatures import (
    BLS_AVAILABLE,
    BLSAggregateSignature,
    BLSResolverKey,
)

_log = get_logger("trust.fba")


# =============================================================================
# QuorumCertificate
# =============================================================================

@dataclass
class QuorumCertificate:
    """Signed attestation that ≥ ⌈2n/3⌉ resolvers endorsed ``message``."""
    message: bytes
    signer_indices: List[int]
    aggregate: BLSAggregateSignature
    height: int
    fba_round: int
    timestamp_ns: int

    def quorum_ratio(self, n_resolvers: int) -> float:
        return len(self.signer_indices) / float(n_resolvers)

    def __repr__(self) -> str:
        return (
            f"QuorumCertificate(height={self.height}, round={self.fba_round}, "
            f"n_signers={len(self.signer_indices)}, "
            f"msg_len={len(self.message)})"
        )


# =============================================================================
# FBA consensus engine
# =============================================================================

class FBAConsensus:
    """FBA quorum engine implementing Eq. 10.

    Parameters
    ----------
    n_resolvers
        Total number of resolvers in the federation (n in Eq. 10).
    fba_quorum
        Fraction required for a valid quorum; paper fixes this at 2/3.
    trust_threshold
        Reserved for the PoT layer; kept here for symmetry with
        ``config/default_config.yaml``.
    """

    def __init__(
        self,
        n_resolvers: int,
        fba_quorum: float = 2.0 / 3.0,
        trust_threshold: float = 0.4,
    ) -> None:
        if n_resolvers < 4:
            raise ValueError(
                f"n_resolvers must be >= 4 (need at least 1 fault + 2 honest), "
                f"got {n_resolvers}"
            )
        if not (0.5 < fba_quorum < 1.0):
            raise ValueError(
                f"fba_quorum must be in (0.5, 1.0) for meaningful agreement, "
                f"got {fba_quorum}"
            )
        if not (0.0 <= trust_threshold <= 1.0):
            raise ValueError(
                f"trust_threshold must be in [0,1], got {trust_threshold}"
            )

        self.n = int(n_resolvers)
        self.q = float(fba_quorum)
        self.min_quorum = math.ceil(self.n * self.q)   # e.g. 14 for n=21
        self.max_faults = (self.n - 1) // 3            # f < n/3
        self.trust_threshold = float(trust_threshold)

        # Sanity: the quorum + fault budget must leave ≥1 honest node.
        if self.min_quorum + self.max_faults < self.n:
            _log.warning(
                "n=%d, quorum=%d, max_faults=%d — only %d honest slot(s) "
                "of slack remain before FBA safety is compromised",
                self.n, self.min_quorum, self.max_faults,
                self.n - self.min_quorum - self.max_faults,
            )

        _log.info(
            "FBA initialized: n=%d, q=%.4f, min_quorum=%d, max_faults=%d (f < n/3)",
            self.n, self.q, self.min_quorum, self.max_faults,
        )

    # ------------------------------------------------------------------
    # QC construction — Eq. 9 + Eq. 10
    # ------------------------------------------------------------------
    def build_qc(
        self,
        message: bytes,
        all_keys: Sequence[BLSResolverKey],
        signer_indices: Sequence[int],
        height: int = 0,
        fba_round: int = 0,
    ) -> QuorumCertificate:
        """Construct a QC by aggregating signatures from ``signer_indices``.

        Steps
        -----
        1. Enforce ``|Q| ≥ ⌈2n/3⌉`` (Eq. 10 precondition).
        2. Compute ``σ_i = H(message)^{sk_i}`` for each signer (Eq. 9).
        3. Aggregate into a single ``BLSAggregateSignature``.
        """
        if len(signer_indices) < self.min_quorum:
            raise ValueError(
                f"insufficient signers: {len(signer_indices)} < "
                f"min_quorum {self.min_quorum}"
            )
        if len(set(signer_indices)) != len(signer_indices):
            raise ValueError("duplicate signer indices are not permitted")
        for idx in signer_indices:
            if not 0 <= idx < len(all_keys):
                raise IndexError(
                    f"signer index {idx} out of range [0, {len(all_keys)})"
                )

        sigs = [all_keys[i].sign(message) for i in signer_indices]
        pks = [all_keys[i].pk for i in signer_indices]
        agg = BLSAggregateSignature.aggregate(
            sigs, pks, signer_indices=list(signer_indices)
        )
        return QuorumCertificate(
            message=message,
            signer_indices=list(signer_indices),
            aggregate=agg,
            height=height,
            fba_round=fba_round,
            timestamp_ns=time.perf_counter_ns(),
        )

    # ------------------------------------------------------------------
    # QC validation
    # ------------------------------------------------------------------
    def validate_qc(
        self,
        qc: QuorumCertificate,
        expected_message: Optional[bytes] = None,
    ) -> Tuple[bool, str]:
        """Verify a QC against Eq. 10. Returns ``(ok, reason)``."""
        if expected_message is not None and qc.message != expected_message:
            return False, "message mismatch against expected"
        if len(qc.signer_indices) < self.min_quorum:
            return False, (
                f"signer count {len(qc.signer_indices)} < "
                f"min_quorum {self.min_quorum}"
            )
        if len(set(qc.signer_indices)) != len(qc.signer_indices):
            return False, "duplicate signer indices"
        ok, reason = BLSAggregateSignature.verify(
            qc.message,
            qc.aggregate,
            n_total_resolvers=self.n,
            fba_quorum_ratio=self.q,
        )
        if not ok:
            return False, reason
        return True, f"ok (quorum={qc.quorum_ratio(self.n):.4f})"

    # ------------------------------------------------------------------
    # Fault-tolerance helpers
    # ------------------------------------------------------------------
    def honest_bound(self) -> int:
        """Largest ``f`` such that ``n ≥ 3f + 1``."""
        return (self.n - 1) // 3

    def can_tolerate(self, n_byzantine: int) -> bool:
        """``True`` iff the system can tolerate ``n_byzantine`` faults."""
        return int(n_byzantine) <= self.honest_bound()

    def quorum_intersection_size(self) -> int:
        """Lower bound on honest nodes in any two quorum-intersection sets.

        For quorum size ``q`` and total ``n``, two quorums ``Q1, Q2`` satisfy
        ``|Q1 ∩ Q2| ≥ 2q − n``. With ``q = ⌈2n/3⌉``, the intersection
        contains at least ``⌈n/3⌉ − 1`` nodes. When ``f < n/3``, at least one
        of those is honest — this is the standard FBA safety argument.
        """
        return max(1, 2 * self.min_quorum - self.n)

    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        return (
            f"FBAConsensus(n={self.n}, q={self.q:.4f}, "
            f"min_quorum={self.min_quorum}, max_faults={self.max_faults}, "
            f"bls={'py_ecc' if BLS_AVAILABLE else 'pedagogical'})"
        )


# =============================================================================
# Self-check
# =============================================================================

if __name__ == "__main__":  # pragma: no cover
    fba = FBAConsensus(n_resolvers=21, fba_quorum=2.0 / 3.0)
    print(repr(fba))
    print(f"honest_bound={fba.honest_bound()}")
    print(f"quorum_intersection_size={fba.quorum_intersection_size()}")
    print(f"can_tolerate(6)={fba.can_tolerate(6)}")
    print(f"can_tolerate(7)={fba.can_tolerate(7)}")

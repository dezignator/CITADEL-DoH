"""Proof-of-Trust (PoT) protocol orchestrator.

Binds the three trust-layer equations into one runnable protocol:

    1. **Eq. 9** — every claim is a BLS signature σ_i = H(m)^sk_i
    2. **Eq. 10** — claims are batched; FBA builds a QC when ≥ 2n/3 signers
    3. **Eq. 11** — trust is updated with Gaussian-kernel averaging over
       the peer graph

The class is designed to be *stateful but predictable*:

* ``register_resolver`` is the only constructor of nodes.
* ``create_claim`` / ``verify_claim`` operate on a single claim.
* ``submit_claims_batch`` is the only method that mutates trust.
* ``simulate_sybil_collusion`` is experiment-only and never invoked from
  the production DoH path.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from src import get_logger
from src.crypto.bls_signatures import BLSResolverKey
from src.trust.fba_consensus import FBAConsensus, QuorumCertificate
from src.trust.trust_dynamics import TrustDynamics

_log = get_logger("trust.pot")


# =============================================================================
# Data classes
# =============================================================================

@dataclass
class ResolverNode:
    """A resolver known to the PoT network."""
    node_id: str
    key: BLSResolverKey
    trust: float = 0.5
    is_honest: bool = True
    peers: Set[str] = field(default_factory=set)

    def __repr__(self) -> str:
        return (
            f"ResolverNode(id={self.node_id!r}, trust={self.trust:.3f}, "
            f"honest={self.is_honest}, peers={len(self.peers)})"
        )


@dataclass
class TrustClaim:
    """A single signed trust claim (Eq. 9).

    The signature is over the canonical byte encoding of
    ``(claimant_id, target_id, trust_value, timestamp_ns)`` — see
    ``PoTNetwork._canonical_message`` for the exact format. Any mutation
    of the claim's fields invalidates the signature by construction.
    """
    claimant_id: str
    target_id: str
    trust_value: float
    timestamp_ns: int
    signature: object            # BLS point (opaque)
    message_bytes: bytes

    def __repr__(self) -> str:
        return (
            f"TrustClaim({self.claimant_id!r}→{self.target_id!r}, "
            f"value={self.trust_value:.3f}, ts={self.timestamp_ns})"
        )


# =============================================================================
# PoTNetwork
# =============================================================================

class PoTNetwork:
    """Federated trust network (Section 3.6).

    Parameters
    ----------
    n_resolvers
        Size of the federation; must match ``FBAConsensus``'s n.
    fba_quorum
        Fraction required for a valid QC (paper: 2/3).
    alpha, beta
        Trust-dynamics parameters (Eq. 11).
    min_trust_threshold
        Trust score above which a resolver is considered "validated".
    seed
        Deterministic seed for reproducibility of the peer graph and the
        sybil-simulation harness.
    """

    def __init__(
        self,
        n_resolvers: int = 21,
        fba_quorum: float = 2.0 / 3.0,
        alpha: float = 0.7,
        beta: float = 2.0,
        min_trust_threshold: float = 0.4,
        seed: int = 42,
    ) -> None:
        self.n = int(n_resolvers)
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.min_trust_threshold = float(min_trust_threshold)

        self.nodes: Dict[str, ResolverNode] = {}
        self._index_of: Dict[str, int] = {}

        self.fba = FBAConsensus(
            n_resolvers=self.n,
            fba_quorum=fba_quorum,
            trust_threshold=self.min_trust_threshold,
        )
        self.dynamics = TrustDynamics(
            n_resolvers=self.n, alpha=alpha, beta=beta, seed=self.seed,
        )
        self._claims_log: List[TrustClaim] = []

    # ------------------------------------------------------------------
    # Registration
    # ------------------------------------------------------------------
    def register_resolver(self, node_id: str, is_honest: bool = True) -> ResolverNode:
        if len(self.nodes) >= self.n:
            raise RuntimeError(
                f"network full: {self.n} resolvers already registered"
            )
        if node_id in self.nodes:
            raise ValueError(f"resolver {node_id!r} already registered")

        # Deterministic key derivation from node_id (avoids Python's
        # nondeterministic ``hash`` for string objects).
        seed_material = hashlib.sha256(node_id.encode("utf-8")).digest()
        key_seed = int.from_bytes(seed_material[:4], "big") % (2**31)
        key = BLSResolverKey.generate(seed=key_seed)

        node = ResolverNode(node_id=node_id, key=key, is_honest=is_honest)
        idx = len(self.nodes)
        self.nodes[node_id] = node
        self._index_of[node_id] = idx
        return node

    def connect_peers(self, node_id: str, peers: Sequence[str]) -> None:
        """Register a peer set for ``node_id``."""
        if node_id not in self.nodes:
            raise ValueError(f"unknown node {node_id!r}")
        for p in peers:
            if p not in self.nodes:
                raise ValueError(f"unknown peer {p!r}")
            if p == node_id:
                continue
            self.nodes[node_id].peers.add(p)
            self.nodes[p].peers.add(node_id)

    def build_adjacency(self) -> np.ndarray:
        """Build the ``(n, n)`` adjacency matrix from ``node.peers``."""
        A = np.zeros((self.n, self.n), dtype=np.float64)
        for node_id, node in self.nodes.items():
            i = self._index_of[node_id]
            for peer_id in node.peers:
                j = self._index_of.get(peer_id)
                if j is not None:
                    A[i, j] = 1.0
        return A

    # ------------------------------------------------------------------
    # Eq. 9 — canonical message + signed claim
    # ------------------------------------------------------------------
    @staticmethod
    def _canonical_message(
        claimant: str, target: str, value: float, ts: int,
    ) -> bytes:
        return (
            f"PoT/v1|claimant={claimant}|target={target}"
            f"|value={value:.6f}|ts={ts}"
        ).encode("utf-8")

    def create_claim(
        self, claimant_id: str, target_id: str, trust_value: float,
    ) -> TrustClaim:
        """Sign a trust claim as ``σ = H(m)^sk`` (Eq. 9)."""
        if claimant_id not in self.nodes:
            raise ValueError(f"unknown claimant {claimant_id!r}")
        if target_id not in self.nodes:
            raise ValueError(f"unknown target {target_id!r}")
        if not (0.0 <= trust_value <= 1.0):
            raise ValueError(
                f"trust_value must be in [0,1], got {trust_value}"
            )

        ts = time.perf_counter_ns()
        msg = self._canonical_message(
            claimant_id, target_id, float(trust_value), ts,
        )
        sig = self.nodes[claimant_id].key.sign(msg)
        return TrustClaim(
            claimant_id=claimant_id,
            target_id=target_id,
            trust_value=float(trust_value),
            timestamp_ns=ts,
            signature=sig,
            message_bytes=msg,
        )

    def verify_claim(self, claim: TrustClaim) -> Tuple[bool, str]:
        """Verify a single claim's BLS signature."""
        if claim.claimant_id not in self.nodes:
            return False, f"unknown claimant {claim.claimant_id!r}"
        expected = self._canonical_message(
            claim.claimant_id, claim.target_id,
            claim.trust_value, claim.timestamp_ns,
        )
        if expected != claim.message_bytes:
            return False, "message mismatch (fields tampered)"
        pk = self.nodes[claim.claimant_id].key
        if not pk.verify(expected, claim.signature):
            return False, "invalid BLS signature (Eq. 9)"
        return True, "ok"

    # ------------------------------------------------------------------
    # Eq. 10 + Eq. 11 — batch submission
    # ------------------------------------------------------------------
    def submit_claims_batch(self, claims: Sequence[TrustClaim]) -> dict:
        """Validate a batch of claims, run FBA, update trust.

        Returns a summary dict with:
            n_submitted, n_valid, n_rejected,
            qcs (list of ``(target_id, QuorumCertificate)``),
            trust_updated (list of new trust values).
        """
        # 1. Verify each claim's signature (Eq. 9)
        valid: List[TrustClaim] = []
        rejected: List[Tuple[TrustClaim, str]] = []
        for c in claims:
            ok, reason = self.verify_claim(c)
            if ok:
                valid.append(c)
            else:
                rejected.append((c, reason))

        # 2. Group claims by target and build QCs where quorum is met (Eq. 10)
        by_target: Dict[str, List[TrustClaim]] = {}
        for c in valid:
            by_target.setdefault(c.target_id, []).append(c)

        all_keys = self._key_by_index()
        qcs: List[Tuple[str, QuorumCertificate]] = []
        for target, tclaims in by_target.items():
            if len(tclaims) < self.fba.min_quorum:
                _log.debug(
                    "target=%s: %d claims < quorum %d — no QC",
                    target, len(tclaims), self.fba.min_quorum,
                )
                continue
            combined_msg = hashlib.sha256(
                b"".join(sorted(c.message_bytes for c in tclaims))
            ).digest()
            signer_indices = [self._index_of[c.claimant_id] for c in tclaims]
            try:
                qc = self.fba.build_qc(
                    message=combined_msg,
                    all_keys=all_keys,
                    signer_indices=signer_indices,
                )
                ok, reason = self.fba.validate_qc(qc)
                if ok:
                    qcs.append((target, qc))
                else:
                    _log.warning(
                        "target=%s: QC validation failed (%s)", target, reason,
                    )
            except (ValueError, IndexError) as exc:
                _log.warning(
                    "target=%s: QC build failed (%s)", target, exc,
                )

        # 3. Trust dynamics step (Eq. 11)
        A = self.build_adjacency()
        if A.sum() == 0:
            # No peer graph configured → fall back to complete graph for
            # benchmarking. Production deployments configure peers explicitly.
            A = np.ones((self.n, self.n)) - np.eye(self.n)
        new_tau = self.dynamics.step(A, self.dynamics.tau)

        # 4. Apply QC-driven trust elevations (target trust ≥ mean claim)
        for target, _qc in qcs:
            idx = self._index_of[target]
            claim_values = [c.trust_value for c in by_target[target]]
            avg_claim = float(np.mean(claim_values))
            new_tau[idx] = min(1.0, max(float(new_tau[idx]), avg_claim))

        self.dynamics.commit(new_tau)
        for node_id, idx in self._index_of.items():
            self.nodes[node_id].trust = float(new_tau[idx])

        self._claims_log.extend(valid)

        return {
            "n_submitted": len(claims),
            "n_valid": len(valid),
            "n_rejected": len(rejected),
            "qcs": qcs,
            "trust_updated": new_tau.tolist(),
        }

    # ------------------------------------------------------------------
    def _key_by_index(self) -> List[BLSResolverKey]:
        keys: List[Optional[BLSResolverKey]] = [None] * self.n
        for node_id, idx in self._index_of.items():
            keys[idx] = self.nodes[node_id].key
        if any(k is None for k in keys):
            raise RuntimeError(
                f"only {len(self._index_of)}/{self.n} resolvers registered; "
                f"cannot build global key table"
            )
        return [k for k in keys if k is not None]  # type: ignore[misc]

    # ------------------------------------------------------------------
    # Public query
    # ------------------------------------------------------------------
    def validate_resolver(self, resolver_id: str) -> Tuple[bool, float]:
        """Return ``(is_valid, trust)`` for the given resolver."""
        if resolver_id not in self.nodes:
            return False, 0.0
        trust = self.nodes[resolver_id].trust
        return trust >= self.min_trust_threshold, trust

    def detect_sybil(self, threshold: float = 0.85, z_threshold: float = 3.0) -> List[str]:
        """Heuristic Sybil flagger based on trust outliers.

        Returns resolver IDs whose trust is either:
        * above ``threshold`` (suspiciously high); or
        * more than ``z_threshold`` standard deviations from the mean.
        """
        tau = self.dynamics.tau
        if tau.ndim > 1:
            tau = tau.mean(axis=1)
        mean = float(np.mean(tau))
        std = float(np.std(tau)) or 1e-9
        suspicious: List[str] = []
        for node_id, idx in self._index_of.items():
            z = (float(tau[idx]) - mean) / std
            if float(tau[idx]) > threshold or abs(z) > z_threshold:
                suspicious.append(node_id)
        return suspicious

    # ------------------------------------------------------------------
    # Experiment-only
    # ------------------------------------------------------------------
    def simulate_sybil_collusion(
        self, n_sybil: int, target_trust: float = 0.95,
    ) -> List[str]:
        """Designate ``n_sybil`` resolvers as colluding adversaries.

        Raises ``ValueError`` if ``n_sybil`` exceeds the FBA fault bound
        ``f = (n−1)//3`` — anything above that violates the safety
        assumption and is *not* a meaningful attack to simulate.
        """
        if not self.fba.can_tolerate(n_sybil):
            raise ValueError(
                f"n_sybil={n_sybil} exceeds FBA fault bound "
                f"f={self.fba.honest_bound()}; simulation out of scope"
            )
        if n_sybil > len(self.nodes):
            raise ValueError(
                f"n_sybil={n_sybil} exceeds registered resolvers "
                f"{len(self.nodes)}"
            )

        indices = list(self.rng.choice(len(self.nodes), size=n_sybil, replace=False))
        node_list = list(self.nodes.values())
        for i in indices:
            node_list[i].is_honest = False
            node_list[i].trust = float(target_trust)

        tau = self.dynamics.tau.copy()
        for i in indices:
            if tau.ndim == 1:
                tau[i] = float(target_trust)
            else:
                tau[i, :] = float(target_trust)
        self.dynamics.commit(tau)

        sybil_ids = [node_list[i].node_id for i in indices]
        _log.info("simulated %d sybil resolvers: %s", n_sybil, sybil_ids)
        return sybil_ids

    # ------------------------------------------------------------------
    def __repr__(self) -> str:
        return (
            f"PoTNetwork(n={self.n}, registered={len(self.nodes)}, "
            f"quorum={self.fba.min_quorum}, f={self.fba.honest_bound()}, "
            f"claims_logged={len(self._claims_log)})"
        )


# =============================================================================
# Self-check
# =============================================================================

if __name__ == "__main__":  # pragma: no cover
    import logging
    logging.basicConfig(level=logging.INFO)

    net = PoTNetwork(n_resolvers=21, seed=42)
    for i in range(21):
        net.register_resolver(f"resolver-{i:02d}")
    print(repr(net))

    # 14 resolvers attest to resolver-10
    claims = [net.create_claim(f"resolver-{i:02d}", "resolver-10", 0.9)
              for i in range(14)]
    result = net.submit_claims_batch(claims)
    print(f"[batch] submitted={result['n_submitted']} valid={result['n_valid']}")
    print(f"[batch] QCs = {[(t, qc) for t, qc in result['qcs']]}")
    ok, trust = net.validate_resolver("resolver-10")
    print(f"[validate] resolver-10: ok={ok} trust={trust:.3f}")
    print(f"[sybil] {net.detect_sybil()}")

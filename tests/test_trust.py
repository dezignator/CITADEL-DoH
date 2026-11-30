"""Pytest suite for src/trust — pins Eqs. 9, 10, and 11.

Run:
    pytest tests/test_trust.py -v --cov=src/trust --cov-report=term-missing

Coverage targets (Section 3.6):
    * FBA quorum arithmetic at n=21 (min_quorum = 14, f_max = 6)
    * QC construction / rejection at the boundary
    * Duplicate-signer rejection
    * Eq. 11 single-step numeric verification
    * Trust-dynamics convergence and Sybil decay
    * End-to-end PoT: batch submission elevates trust via QC
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.crypto.bls_signatures import BLSResolverKey
from src.trust.fba_consensus import FBAConsensus, QuorumCertificate
from src.trust.trust_dynamics import TrustDynamics
from src.trust.pot_protocol import PoTNetwork


# ===========================================================================
# 1. FBAConsensus  (Eq. 10)
# ===========================================================================
class TestFBAConsensus:

    def test_quorum_arithmetic(self):
        fba = FBAConsensus(n_resolvers=21, fba_quorum=2.0 / 3.0)
        assert fba.n == 21
        assert fba.min_quorum == math.ceil(21 * 2.0 / 3.0)  # 14
        assert fba.min_quorum == 14
        assert fba.honest_bound() == (21 - 1) // 3           # 6
        assert fba.max_faults == 6

    def test_can_tolerate_boundary(self):
        fba = FBAConsensus(n_resolvers=21)
        assert fba.can_tolerate(0)
        assert fba.can_tolerate(6)
        assert not fba.can_tolerate(7)
        assert not fba.can_tolerate(8)

    def test_quorum_intersection(self):
        fba = FBAConsensus(n_resolvers=21)
        # 2·14 − 21 = 7 (guaranteed common signers in any two quorums)
        assert fba.quorum_intersection_size() == 7

    def test_invalid_parameters(self):
        with pytest.raises(ValueError):
            FBAConsensus(n_resolvers=3)
        with pytest.raises(ValueError):
            FBAConsensus(n_resolvers=21, fba_quorum=0.4)
        with pytest.raises(ValueError):
            FBAConsensus(n_resolvers=21, fba_quorum=1.5)
        with pytest.raises(ValueError):
            FBAConsensus(n_resolvers=21, trust_threshold=-0.1)

    def test_build_qc_at_quorum_boundary(self):
        fba = FBAConsensus(n_resolvers=21)
        keys = [BLSResolverKey.generate(seed=i) for i in range(21)]
        msg = b"resolver-X trust=0.9"
        qc = fba.build_qc(msg, keys, signer_indices=list(range(14)))
        ok, reason = fba.validate_qc(qc)
        assert ok, reason
        assert qc.quorum_ratio(21) >= 2.0 / 3.0

    def test_build_qc_below_quorum_rejected(self):
        fba = FBAConsensus(n_resolvers=21)
        keys = [BLSResolverKey.generate(seed=i) for i in range(21)]
        with pytest.raises(ValueError):
            fba.build_qc(b"msg", keys, signer_indices=list(range(13)))

    def test_build_qc_duplicate_signer_rejected(self):
        fba = FBAConsensus(n_resolvers=21)
        keys = [BLSResolverKey.generate(seed=i) for i in range(21)]
        with pytest.raises(ValueError, match="duplicate"):
            fba.build_qc(b"msg", keys, signer_indices=[0, 0] + list(range(14)))

    def test_build_qc_out_of_range(self):
        fba = FBAConsensus(n_resolvers=21)
        keys = [BLSResolverKey.generate(seed=i) for i in range(21)]
        with pytest.raises(IndexError):
            fba.build_qc(b"msg", keys, signer_indices=list(range(100, 114)))

    def test_validate_qc_message_mismatch(self):
        fba = FBAConsensus(n_resolvers=21)
        keys = [BLSResolverKey.generate(seed=i) for i in range(21)]
        qc = fba.build_qc(b"msg-A", keys, signer_indices=list(range(14)))
        ok, reason = fba.validate_qc(qc, expected_message=b"msg-B")
        assert not ok
        assert "mismatch" in reason

    def test_validate_qc_tampered_aggregate(self):
        fba = FBAConsensus(n_resolvers=21)
        keys = [BLSResolverKey.generate(seed=i) for i in range(21)]
        qc = fba.build_qc(b"msg", keys, signer_indices=list(range(14)))
        # Corrupt the aggregate signature
        agg = qc.aggregate.aggregate
        if isinstance(agg, int):
            qc.aggregate.aggregate = (agg + 1) % (2**256 - 189)
        else:
            qc.aggregate.aggregate = (
                type(agg[0])(agg[0].n + 1), agg[1],
            )
        ok, _ = fba.validate_qc(qc)
        assert not ok


# ===========================================================================
# 2. TrustDynamics  (Eq. 11)
# ===========================================================================
class TestTrustDynamics:

    def test_constructor_validation(self):
        with pytest.raises(ValueError):
            TrustDynamics(n_resolvers=1)
        with pytest.raises(ValueError):
            TrustDynamics(n_resolvers=5, alpha=-0.1)
        with pytest.raises(ValueError):
            TrustDynamics(n_resolvers=5, alpha=1.1)
        with pytest.raises(ValueError):
            TrustDynamics(n_resolvers=5, beta=-1.0)

    def test_gaussian_kernel_uniform(self):
        td = TrustDynamics(n_resolvers=3, beta=2.0)
        W = td.gaussian_kernel_weights(np.array([0.5, 0.5, 0.5]))
        assert np.allclose(W, np.ones((3, 3)))

    def test_gaussian_kernel_manual(self):
        td = TrustDynamics(n_resolvers=3, beta=1.0)
        W = td.gaussian_kernel_weights(np.array([0.0, 0.5, 1.0]))
        assert abs(W[0, 0] - 1.0) < 1e-9
        assert abs(W[0, 1] - np.exp(-0.5)) < 1e-9
        assert abs(W[0, 2] - np.exp(-1.0)) < 1e-9
        assert abs(W[1, 2] - np.exp(-0.5)) < 1e-9

    def test_eq11_single_step_numeric(self):
        """Eq. 11 hand-computed for a fully-connected 3-node graph."""
        td = TrustDynamics(n_resolvers=3, alpha=0.7, beta=0.0)
        A = np.ones((3, 3)) - np.eye(3)
        tau = np.array([0.2, 0.5, 0.8])
        new_tau = td.step(A, tau)
        # Node 0: w=1 for neighbours 1,2 → nbr_avg = (0.5 + 0.8)/2 = 0.65
        # new = 0.7·0.2 + 0.3·0.65 = 0.14 + 0.195 = 0.335
        assert abs(new_tau[0] - 0.335) < 1e-9
        # Node 1: nbr_avg = (0.2 + 0.8)/2 = 0.5
        # new = 0.7·0.5 + 0.3·0.5 = 0.5
        assert abs(new_tau[1] - 0.5) < 1e-9
        # Node 2: nbr_avg = (0.2 + 0.5)/2 = 0.35
        # new = 0.7·0.8 + 0.3·0.35 = 0.56 + 0.105 = 0.665
        assert abs(new_tau[2] - 0.665) < 1e-9

    def test_isolated_node_keeps_trust(self):
        td = TrustDynamics(n_resolvers=3, alpha=0.7, beta=2.0)
        # Node 2 has no incoming edges; nodes 0 and 1 connected
        A = np.array([[0.0, 1.0, 0.0],
                      [1.0, 0.0, 0.0],
                      [0.0, 0.0, 0.0]])
        tau = np.array([0.2, 0.8, 0.4])
        new_tau = td.step(A, tau)
        assert abs(new_tau[2] - 0.4) < 1e-9, "isolated node must not change"

    def test_convergence_variance_decreases(self):
        td = TrustDynamics(n_resolvers=10, alpha=0.7, beta=2.0, seed=42)
        A = np.ones((10, 10)) - np.eye(10)
        rng = np.random.default_rng(7)
        tau = rng.uniform(0.0, 1.0, size=10)
        _, history = td.evolve(A, n_steps=50, tau=tau)
        var_start = float(np.var(history[0]))
        var_end = float(np.var(history[-1]))
        assert var_end < var_start * 0.5, (
            f"variance did not contract enough: {var_start:.4f} → {var_end:.4f}"
        )

    def test_sybil_decays_toward_neighbours(self):
        """A single compromised node in a 5-honest ring decays over time."""
        td = TrustDynamics(n_resolvers=5, alpha=0.7, beta=2.0, seed=42)
        A = np.ones((5, 5)) - np.eye(5)
        tau = np.array([0.5, 0.5, 0.5, 0.5, 0.95])
        final, _ = td.evolve(A, n_steps=30, tau=tau)
        assert final[4] < 0.95, "compromised trust must decrease"
        assert final[4] > 0.5,  "but the honest majority cannot fully suppress it"

    def test_commit_validation(self):
        td = TrustDynamics(n_resolvers=4)
        with pytest.raises(ValueError):
            td.commit(np.array([0.1, 0.2]))  # wrong shape

    def test_vector_trust(self):
        td = TrustDynamics(n_resolvers=3, trust_dim=3, beta=1.0)
        tau = np.array([[0.2, 0.3, 0.4],
                        [0.5, 0.5, 0.5],
                        [0.8, 0.7, 0.6]])
        W = td.gaussian_kernel_weights(tau)
        # W[0,1] = exp(-||[0.2-0.5, 0.3-0.5, 0.4-0.5]||) = exp(-sqrt(0.14))
        expected = math.exp(-math.sqrt(0.09 + 0.04 + 0.01))
        assert abs(W[0, 1] - expected) < 1e-9


# ===========================================================================
# 3. PoTNetwork  (Eq. 9 + 10 + 11 integrated)
# ===========================================================================
class TestPoTNetwork:

    def _make_network(self, n: int = 21) -> PoTNetwork:
        net = PoTNetwork(n_resolvers=n, seed=42)
        for i in range(n):
            net.register_resolver(f"r{i:02d}")
        return net

    def test_register_and_overflow(self):
        net = PoTNetwork(n_resolvers=3, seed=42)
        for i in range(3):
            net.register_resolver(f"r{i}")
        assert len(net.nodes) == 3
        with pytest.raises(RuntimeError):
            net.register_resolver("r3")
        with pytest.raises(ValueError):
            net.register_resolver("r0")  # duplicate

    def test_claim_roundtrip(self):
        net = self._make_network()
        claim = net.create_claim("r00", "r05", 0.8)
        ok, reason = net.verify_claim(claim)
        assert ok, reason

    def test_tampered_claim_rejected(self):
        net = self._make_network()
        claim = net.create_claim("r00", "r05", 0.8)
        claim.trust_value = 0.95   # signature was over the original value
        ok, reason = net.verify_claim(claim)
        assert not ok
        assert "mismatch" in reason or "signature" in reason

    def test_unknown_claimant(self):
        net = self._make_network()
        claim = net.create_claim("r00", "r05", 0.8)
        claim.claimant_id = "ghost"
        ok, reason = net.verify_claim(claim)
        assert not ok
        assert "unknown claimant" in reason

    def test_batch_with_quorum_elevates_trust(self):
        net = self._make_network()
        claims = [net.create_claim(f"r{i:02d}", "r10", 0.9) for i in range(14)]
        result = net.submit_claims_batch(claims)
        assert result["n_valid"] == 14
        assert result["n_rejected"] == 0
        assert len(result["qcs"]) == 1
        target, qc = result["qcs"][0]
        assert target == "r10"
        assert qc.quorum_ratio(21) >= 2.0 / 3.0
        # Target's trust should be elevated to at least the mean claim
        ok, trust = net.validate_resolver("r10")
        assert ok
        assert trust >= 0.85

    def test_batch_below_quorum_no_qc(self):
        net = self._make_network()
        claims = [net.create_claim(f"r{i:02d}", "r10", 0.9) for i in range(13)]
        result = net.submit_claims_batch(claims)
        assert result["n_valid"] == 13
        assert len(result["qcs"]) == 0

    def test_batch_mixed_valid_invalid(self):
        net = self._make_network()
        good = [net.create_claim(f"r{i:02d}", "r10", 0.9) for i in range(14)]
        bad = [net.create_claim(f"r{i:02d}", "r11", 0.9) for i in range(14, 18)]
        for c in bad:
            c.trust_value = 0.99   # invalidate signatures
        result = net.submit_claims_batch(good + bad)
        assert result["n_valid"] == 14
        assert result["n_rejected"] == 4

    def test_validate_resolver_initial(self):
        net = self._make_network()
        ok, trust = net.validate_resolver("r00")
        assert ok
        assert abs(trust - 0.5) < 1e-9

    def test_validate_resolver_unknown(self):
        net = self._make_network()
        ok, trust = net.validate_resolver("ghost")
        assert not ok
        assert trust == 0.0

    def test_simulate_sybil_exceeds_bound(self):
        net = self._make_network()
        with pytest.raises(ValueError, match="exceeds FBA fault bound"):
            net.simulate_sybil_collusion(n_sybil=7)

    def test_simulate_sybil_within_bound(self):
        net = self._make_network()
        sybils = net.simulate_sybil_collusion(n_sybil=6, target_trust=0.95)
        assert len(sybils) == 6
        # Trust vector now reflects the attack
        for sid in sybils:
            idx = net._index_of[sid]
            assert abs(net.dynamics.tau[idx] - 0.95) < 1e-9

    def test_connect_peers_and_adjacency(self):
        net = PoTNetwork(n_resolvers=4, seed=42)
        for i in range(4):
            net.register_resolver(f"r{i}")
        net.connect_peers("r0", ["r1", "r2"])
        A = net.build_adjacency()
        assert A[0, 1] == 1.0
        assert A[0, 2] == 1.0
        assert A[1, 0] == 1.0   # symmetric
        assert A[0, 3] == 0.0

    def test_connect_unknown_peer(self):
        net = PoTNetwork(n_resolvers=4, seed=42)
        for i in range(3):
            net.register_resolver(f"r{i}")
        with pytest.raises(ValueError):
            net.connect_peers("r0", ["r1", "ghost"])


# ===========================================================================
# 4. End-to-end: Sybil attack + trust decay
# ===========================================================================
class TestEndToEndSybil:

    def test_sybil_trust_decays_after_dynamics(self):
        net = PoTNetwork(n_resolvers=21, seed=42)
        for i in range(21):
            net.register_resolver(f"r{i:02d}")
        sybils = net.simulate_sybil_collusion(n_sybil=6, target_trust=0.95)

        # Evolve the trust graph for 30 steps via Eq. 11
        A = net.build_adjacency()
        if A.sum() == 0:
            A = np.ones((21, 21)) - np.eye(21)
        final, _ = net.dynamics.evolve(A, n_steps=30, tau=net.dynamics.tau)

        for sid in sybils:
            idx = net._index_of[sid]
            assert final[idx] < 0.95, (
                f"sybil {sid} trust did not decay ({final[idx]:.4f} ≥ 0.95)"
            )

    def test_fba_still_rejects_below_quorum_with_sybils(self):
        """Even if all 6 sybils collude, they alone cannot form a quorum."""
        net = PoTNetwork(n_resolvers=21, seed=42)
        for i in range(21):
            net.register_resolver(f"r{i:02d}")
        sybils = net.simulate_sybil_collusion(n_sybil=6, target_trust=0.95)

        # Only the 6 sybils claim
        claims = [net.create_claim(sid, "r00", 0.95) for sid in sybils]
        result = net.submit_claims_batch(claims)
        # 6 < 14 → no QC
        assert len(result["qcs"]) == 0
        # Target's trust should NOT have been elevated to 0.95 by the QC path
        ok, trust = net.validate_resolver("r00")
        assert trust < 0.95

    def test_quorum_met_by_honest_majority(self):
        """14 honest resolvers outvote the 6 sybils."""
        net = PoTNetwork(n_resolvers=21, seed=42)
        for i in range(21):
            net.register_resolver(f"r{i:02d}")
        # Honest subset: 0..13 (14 nodes)
        honest_claims = [net.create_claim(f"r{i:02d}", "r05", 0.8) for i in range(14)]
        result = net.submit_claims_batch(honest_claims)
        assert len(result["qcs"]) == 1
        ok, trust = net.validate_resolver("r05")
        assert ok
        assert trust >= 0.75

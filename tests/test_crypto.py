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
LWE_N = 128
LWE_M = 256
LWE_Q_BITS = 16
CKKS_N = 512
CKKS_SCALE_BITS = 32


# ===========================================================================
# 1. LWE  (Eq. 16)
# ===========================================================================
class TestLWE:

    def test_roundtrip(self):
        scheme = LWEScheme(n=LWE_N, m=LWE_M, q_bits=LWE_Q_BITS, sigma=3.2, seed=7)
        msg = b"example.com"
        ct = scheme.encrypt(msg, seed=7)
        assert scheme.decrypt(ct) == msg

    def test_roundtrip_multiple_messages(self):
        scheme = LWEScheme(n=LWE_N, m=LWE_M, q_bits=LWE_Q_BITS, seed=7)
        for i in range(10):
            msg = f"q{i:03d}.example.com".encode()[: LWE_M // 8]
            ct = scheme.encrypt(msg, seed=100 + i)
            assert scheme.decrypt(ct) == msg

    def test_tamper_detection(self):
        scheme = LWEScheme(n=LWE_N, m=LWE_M, q_bits=LWE_Q_BITS, seed=7)
        msg = b"secret.example"
        ct = scheme.encrypt(msg, seed=7)
        # Flip a bit in the c vector
        ct.c[0] = (ct.c[0] + scheme.half_q) % scheme.q
        recovered = scheme.decrypt(ct)
        assert recovered != msg, "tamper must break decryption"

    def test_parameter_validation(self):
        with pytest.raises(ValueError):
            LWEScheme(n=0, m=256)
        with pytest.raises(ValueError):
            LWEScheme(n=128, m=0)

    def test_ciphertext_capacity(self):
        scheme = LWEScheme(n=64, m=32, q_bits=16, seed=7)
        # 32 bits = 4 bytes capacity → longer payload must be rejected
        with pytest.raises(ValueError):
            scheme.encrypt(b"too-long", seed=7)


# ===========================================================================
# 2. CKKS  (Eq. 17)
# ===========================================================================
class TestCKKS:

    def test_encode_decode_identity(self):
        ckks = _NumpyToyCKKS(poly_degree=CKKS_N, scale_bits=CKKS_SCALE_BITS, seed=7)
        vals = [1.5, 2.7, -3.2, 0.0, 100.0]
        ct = ckks.encrypt(vals)
        dec = ckks.decrypt(ct)
        for i, v in enumerate(vals):
            assert abs(dec[i] - v) < 1e-2, f"slot {i}: {dec[i]} != {v}"

    def test_homomorphic_add(self):
        ckks = _NumpyToyCKKS(poly_degree=CKKS_N, scale_bits=CKKS_SCALE_BITS, seed=7)
        ct1 = ckks.encrypt([1.0, 2.0, 3.0])
        ct2 = ckks.encrypt([4.0, 5.0, 6.0])
        dec = ckks.decrypt(ckks.add(ct1, ct2))
        assert abs(dec[0] - 5.0) < 1e-2
        assert abs(dec[1] - 7.0) < 1e-2
        assert abs(dec[2] - 9.0) < 1e-2

    def test_homomorphic_scalar_multiply(self):
        ckks = _NumpyToyCKKS(poly_degree=CKKS_N, scale_bits=CKKS_SCALE_BITS, seed=7)
        ct = ckks.encrypt([1.0, 2.0, 3.0])
        dec = ckks.decrypt(ckks.mul_plain(ct, 3.0))
        assert abs(dec[0] - 3.0) < 1e-2
        assert abs(dec[1] - 6.0) < 1e-2
        assert abs(dec[2] - 9.0) < 1e-2


# ===========================================================================
# 3. Hybrid LWE-CKKS  (Eq. 16 + 17)
# ===========================================================================
class TestHybrid:

    @pytest.fixture
    def cipher(self):
        return HybridLWECKKS(
            lwe_n=LWE_N,
            lwe_m=LWE_M,
            lwe_q_bits=LWE_Q_BITS,
            ckks_poly_degree=CKKS_N,
            ckks_scale_bits=CKKS_SCALE_BITS,
            prefer_backend="numpy_toy",
            seed=7,
        )

    def test_roundtrip(self, cipher):
        ct = cipher.encrypt_query(
            "example.com", feature_vector=[1.0, 2.0, 3.0, 4.0], seed=7
        )
        res = cipher.decrypt_query(ct)
        assert res.qname == "example.com"
        assert abs(res.ckks_values[0] - 1.0) < 1e-2
        assert res.backend == "_NumpyToyCKKS"

    def test_tampered_qname_rejected(self, cipher):
        ct = cipher.encrypt_query("example.com", feature_vector=[0.0], seed=7)
        # Rewrite ciphertext's stored hash — should be caught
        ct.qname_hash = b"\x00" * 32
        with pytest.raises(ValueError):
            cipher.decrypt_query(ct)

    def test_homomorphic_add(self, cipher):
        ct1 = cipher.encrypt_query("a.com", feature_vector=[1.0, 2.0, 3.0], seed=1)
        ct2 = cipher.encrypt_query("b.com", feature_vector=[4.0, 5.0, 6.0], seed=2)
        ct3 = cipher.he_add(ct1, ct2)
        res = cipher.decrypt_query(ct3)
        assert abs(res.ckks_values[0] - 5.0) < 1e-2
        assert abs(res.ckks_values[1] - 7.0) < 1e-2
        assert abs(res.ckks_values[2] - 9.0) < 1e-2

    def test_roundtrip_latency_bound(self, cipher):
        stats = cipher.roundtrip_probe(n_iter=5, seed=7)
        assert stats["mean_ms"] < 15.0, (
            f"mean round-trip {stats['mean_ms']:.3f} ms exceeds 15 ms bound"
        )
        assert stats["p99_ms"] < 20.0, (
            f"p99 round-trip {stats['p99_ms']:.3f} ms exceeds 20 ms headroom"
        )


# ===========================================================================
# 4. VDF  (Eq. 12–14)
# ===========================================================================
class TestVDF:

    @pytest.fixture(scope="class")
    def vdf(self):
        # Small T for fast compute; production would use T_log2=20
        params = VDFParameters(
            delay_T_log2=8,          # T = 256
            modulus_bits=512,
            prime_security_bits=64,
        )
        return FPGAVDF(params=params, seed=42)

    def test_evaluate_verify(self, vdf):
        proof = vdf.evaluate(b"query-42", mode="compute")
        assert vdf.verify(b"query-42", proof)

    def test_tampered_proof_rejected(self, vdf):
        proof = vdf.evaluate(b"query-42", mode="compute")
        # Corrupt π — verification must fail
        proof.pi = (proof.pi + 1) % vdf.modulus
        assert not vdf.verify(b"query-42", proof)

    def test_wrong_input_rejected(self, vdf):
        proof = vdf.evaluate(b"query-42", mode="compute")
        # The same proof must not verify for a different input
        assert not vdf.verify(b"query-43", proof)

    def test_simulated_proof_not_verifiable(self, vdf):
        sim = vdf.evaluate(b"query-42", mode="simulate")
        assert sim.simulated
        assert not vdf.verify(b"query-42", sim)

    def test_simulated_latency_under_1ms(self):
        # Production-scale T = 2^20 (the paper's setting) — model prediction
        params = VDFParameters(delay_T_log2=20, modulus_bits=2048,
                               prime_security_bits=128)
        vdf = FPGAVDF(params=params, seed=42)
        sim = vdf.evaluate(b"query-id", mode="simulate")
        assert sim.simulated_latency_ms < 1.0, (
            f"FPGA-model evaluate latency {sim.simulated_latency_ms:.4f} ms "
            "exceeds the < 1 ms bound"
        )

    def test_grothendieck_formulation(self, vdf):
        info = vdf.grothendieck_formulation(b"query-42")
        assert "affine_scheme" in info
        assert "base_scheme" in info
        assert info["base_scheme"] == "Spec(Z)"


# ===========================================================================
# 5. BLS  (Eq. 9, 10)
# ===========================================================================
class TestBLS:

    def test_single_signature_roundtrip(self):
        key = BLSResolverKey.generate(seed=1)
        msg = b"resolver-A trust=0.9"
        sig = key.sign(msg)
        assert key.verify(msg, sig)

    def test_tampered_signature_rejected(self):
        key = BLSResolverKey.generate(seed=1)
        msg = b"resolver-A trust=0.9"
        sig = key.sign(msg)
        # Flip the signature — verification must fail
        if BLS_AVAILABLE:
            sig = (sig[0], sig[1])  # tuple form; identity check below
            sig_tampered = (
                type(sig[0])(sig[0].n + 1),
                sig[1],
            )
        else:
            sig_tampered = (sig + 1) % (2**256 - 189)
        assert not key.verify(msg, sig_tampered)

    def test_aggregate_quorum(self):
        n_total = 21
        n_quorum = 14  # ceil(2n/3)

        keys = [BLSResolverKey.generate(seed=i) for i in range(n_quorum)]
        msg = b"attest:resolver-X trust=0.9 at t=1000"
        sigs = [k.sign(msg) for k in keys]
        agg = BLSAggregateSignature.aggregate(sigs, [k.pk for k in keys])

        ok, reason = BLSAggregateSignature.verify(
            msg, agg, n_total_resolvers=n_total, fba_quorum_ratio=2.0 / 3.0
        )
        assert ok, reason

    def test_aggregate_below_quorum_rejected(self):
        n_total = 21
        n_insufficient = 13  # 13/21 ≈ 0.619 < 2/3
        keys = [BLSResolverKey.generate(seed=i) for i in range(n_insufficient)]
        msg = b"attest:resolver-X trust=0.9"
        sigs = [k.sign(msg) for k in keys]
        agg = BLSAggregateSignature.aggregate(sigs, [k.pk for k in keys])

        ok, reason = BLSAggregateSignature.verify(
            msg, agg, n_total_resolvers=n_total, fba_quorum_ratio=2.0 / 3.0
        )
        assert not ok
        assert "quorum insufficient" in reason

    def test_aggregate_tampered_rejected(self):
        keys = [BLSResolverKey.generate(seed=i) for i in range(14)]
        msg = b"attest"
        sigs = [k.sign(msg) for k in keys]
        agg = BLSAggregateSignature.aggregate(sigs, [k.pk for k in keys])
        # Corrupt the aggregate
        if BLS_AVAILABLE:
            agg.aggregate = (
                type(agg.aggregate[0])(agg.aggregate[0].n + 1),
                agg.aggregate[1],
            )
        else:
            agg.aggregate = (agg.aggregate + 1) % (2**256 - 189)
        ok, _ = BLSAggregateSignature.verify(
            msg, agg, n_total_resolvers=21, fba_quorum_ratio=2.0 / 3.0
        )
        assert not ok


# ===========================================================================
# 6. FPGA model  (Eq. 14)
# ===========================================================================
class TestFPGA:

    def test_eq14_numeric(self):
        """Exactly matches Eq. 14 for the reference parameters."""
        fpga = CycleAccurateFPGA(config=FPGAConfig(clock_mhz=200.0,
                                                   pipeline_depth_k=16))
        T = 1 << 20
        latency_ms = fpga.squarings_latency_ms(T)
        # ceil(2^20 / 16) * 5 ns / 1e6 = 65536 * 5e-6 = 0.32768 ms
        assert abs(latency_ms - 0.32768) < 1e-9

    def test_under_1ms_bound(self):
        fpga = CycleAccurateFPGA(config=FPGAConfig(clock_mhz=200.0,
                                                   pipeline_depth_k=16))
        T = 1 << 20
        # Full evaluate = 2 * T squarings; still under 1 ms
        assert fpga.vdf_evaluate_latency_ms(T) < 1.0
        assert fpga.vdf_roundtrip_latency_ms(T, prime_security_bits=128) < 1.0

    def test_pipeline_depth_effect(self):
        fpga16 = CycleAccurateFPGA(config=FPGAConfig(pipeline_depth_k=16))
        fpga32 = CycleAccurateFPGA(config=FPGAConfig(pipeline_depth_k=32))
        T = 1 << 20
        assert fpga32.squarings_latency_ms(T) < fpga16.squarings_latency_ms(T)

    def test_zero_squarings(self):
        fpga = CycleAccurateFPGA()
        assert fpga.squarings_latency_ms(0) == 0.0

    def test_negative_rejected(self):
        fpga = CycleAccurateFPGA()
        with pytest.raises(ValueError):
            fpga.squarings_latency_ms(-1)

    def test_config_validation(self):
        with pytest.raises(ValueError):
            FPGAConfig(clock_mhz=0)
        with pytest.raises(ValueError):
            FPGAConfig(pipeline_depth_k=0)
        with pytest.raises(ValueError):
            FPGAConfig(modulus_bits=128)


# ===========================================================================
# 7. End-to-end micro pipeline
# ===========================================================================
class TestIntegrationMicro:
    """A miniature end-to-end pass exercising all three primitives."""

    def test_full_pipeline(self):
        # --- 1. Encrypt a query (Eq. 16, 17) ---
        cipher = HybridLWECKKS(
            lwe_n=LWE_N, lwe_m=LWE_M, lwe_q_bits=LWE_Q_BITS,
            ckks_poly_degree=CKKS_N, ckks_scale_bits=CKKS_SCALE_BITS,
            prefer_backend="numpy_toy", seed=42,
        )
        ct = cipher.encrypt_query(
            "pipeline.example.com",
            feature_vector=[0.1, 0.2, 0.3, 0.4],
            seed=42,
        )
        dec = cipher.decrypt_query(ct)
        assert dec.qname == "pipeline.example.com"

        # --- 2. Sign resolver trust claims (Eq. 9, 10) ---
        n_total = 21
        keys = [BLSResolverKey.generate(seed=i) for i in range(14)]
        msg = b"attest:pipeline.example.com trust=0.9"
        agg = BLSAggregateSignature.aggregate(
            [k.sign(msg) for k in keys], [k.pk for k in keys]
        )
        ok, reason = BLSAggregateSignature.verify(
            msg, agg, n_total_resolvers=n_total, fba_quorum_ratio=2.0 / 3.0
        )
        assert ok, reason

        # --- 3. Timestamp the query via VDF (Eq. 12, 13) ---
        vdf = FPGAVDF(
            params=VDFParameters(delay_T_log2=8, modulus_bits=512,
                                 prime_security_bits=64),
            seed=42,
        )
        proof = vdf.evaluate(dec.qname.encode(), mode="compute")
        assert vdf.verify(dec.qname.encode(), proof)

        # --- 4. Latency accounting from the FPGA model (Eq. 14) ---
        fpga = CycleAccurateFPGA()
        latency_ms = fpga.vdf_roundtrip_latency_ms(1 << 20, 128)
        assert latency_ms < 1.0

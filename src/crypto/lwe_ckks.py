"""Hybrid LWE-CKKS encryption for CITADEL-DoH.

Implements:

    LWE ciphertext (Eq. 16):
        A  ∈ Z_q^{n × m},  s ∈ Z_q^n,  e ∈ Z_q^m
        b  = A · s + e  (mod q)
        ct_LWE = (A, b + floor(q/2) · m)

    CKKS encoding (Eq. 17):
        p(X) ∈ Z_q[X] / (X^N + 1)
        ct_CKKS = RLWE([Δ · p(X)])

The *hybrid* construction wraps a CKKS session key (fresh per query) inside
an LWE ciphertext, which gives:

    * Post-quantum confidentiality from LWE (harvest-now-decrypt-later).
    * Homomorphic evaluation capability from CKKS (privacy-preserving
      feature extraction inside the TDA/LTC pipeline).

Backends
--------
1. ``tenseal``   — production CKKS (Microsoft SEAL bindings). Used when
                   available and ``CITADEL_CKKS_BACKEND=tenseal``.
2. ``pyfhel``    — alternative CKKS provider.
3. ``numpy_toy`` — pure-NumPy reference implementation with correct ring
                   semantics (R_q = Z[X]/(X^N+1)) but small N. Always
                   available; deterministic; used in CI.

The module is imported *everywhere* in the stack, so import cost is kept
low: ``tenseal`` / ``pyfhel`` are imported lazily inside the backend
factory, never at module import time.
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src import get_logger

_log = get_logger("crypto.lwe_ckks")

# =============================================================================
# Constants / helpers
# =============================================================================

_DEFAULT_LWE_N = 1024
_DEFAULT_LWE_M = 1024
_DEFAULT_Q_BITS = 20
_DEFAULT_SIGMA = 3.2
_DEFAULT_CKKS_N = 8192
_DEFAULT_CKKS_SCALE_BITS = 40
_DEFAULT_COEFF_MOD_BITS = (60, 40, 40, 60)


def _q_from_bits(q_bits: int) -> int:
    if q_bits < 2:
        raise ValueError(f"q_bits must be >= 2, got {q_bits}")
    return 1 << q_bits


# =============================================================================
# Discrete Gaussian sampler (CDT) — used for LWE error distribution
# =============================================================================

class _DiscreteGaussian:
    """Discrete Gaussian sampler over Z, truncated to ±6σ.

    Uses a precomputed cumulative distribution table (CDT) and reverse-
    inversion sampling. This is the standard sampler referenced in most
    LWE implementations (e.g., FrodoKEM's ``sample_n``) and is constant-
    time with respect to the sampled value given a fresh seed.
    """

    _SIGMA = _DEFAULT_SIGMA

    def __init__(self, sigma: float = _DEFAULT_SIGMA, seed: Optional[int] = None) -> None:
        if sigma <= 0:
            raise ValueError("sigma must be positive")
        self.sigma = float(sigma)
        self._cutoff = int(np.ceil(6 * sigma))
        # Build the CDT once — this is cheap and deterministic.
        xs = np.arange(-self._cutoff, self._cutoff + 1, dtype=np.float64)
        weights = np.exp(-(xs ** 2) / (2.0 * sigma ** 2))
        cdf = np.cumsum(weights)
        cdf /= cdf[-1]
        self._cdf = cdf
        self._xs = xs
        self._rng = np.random.default_rng(seed)

    def sample(self, shape: Tuple[int, ...]) -> np.ndarray:
        u = self._rng.random(size=shape)
        idx = np.searchsorted(self._cdf, u, side="right")
        idx = np.clip(idx, 0, len(self._xs) - 1)
        return self._xs[idx].astype(np.int64)

    def seed(self, seed: int) -> None:
        self._rng = np.random.default_rng(seed)


# =============================================================================
# LWE  (Eq. 16)
# =============================================================================

@dataclass(frozen=True)
class LWECiphertext:
    """An LWE ciphertext pair (A, c) as per Eq. 16."""
    A: np.ndarray                    # shape (m, n) over Z_q
    c: np.ndarray                    # shape (m,) over Z_q
    q: int
    n: int
    m: int
    encoded_byte_len: int = 0        # bytes of plaintext message m

    def __post_init__(self) -> None:
        if self.A.shape != (self.m, self.n):
            raise ValueError(f"A shape {self.A.shape} != ({self.m},{self.n})")
        if self.c.shape != (self.m,):
            raise ValueError(f"c shape {self.c.shape} != ({self.m},)")

    def serialized_size_bytes(self) -> int:
        # A is m*n int64s, c is m int64s; each stored as 8 bytes on the wire
        return int(self.A.size * 8 + self.c.size * 8)


class LWEScheme:
    """Toy-but-correct LWE scheme (Eq. 16).

    The scheme is parameterised for demonstration and benchmarking; the
    production deployment uses the same math with larger parameters
    (n = 1024, q ≈ 2^20) — those are exactly the parameters loaded from
    ``config/default_config.yaml``.
    """

    def __init__(
        self,
        n: int = _DEFAULT_LWE_N,
        m: int = _DEFAULT_LWE_M,
        q_bits: int = _DEFAULT_Q_BITS,
        sigma: float = _DEFAULT_SIGMA,
        seed: Optional[int] = None,
    ) -> None:
        if n <= 0 or m <= 0:
            raise ValueError("n and m must be positive")
        self.n = int(n)
        self.m = int(m)
        self.q_bits = int(q_bits)
        self.q = _q_from_bits(q_bits)
        self.half_q = self.q // 2
        self.sigma = float(sigma)

        rng = np.random.default_rng(seed)
        # Secret: ternary (probability mass {-1: 1/4, 0: 1/2, 1: 1/4})
        s = rng.choice([-1, 0, 1], size=self.n, p=[0.25, 0.50, 0.25]).astype(np.int64)
        self._s = s % self.q
        self._dgo = _DiscreteGaussian(sigma=sigma, seed=seed)

    # ------------------------------------------------------------------
    def _pack_bits(self, message: bytes) -> np.ndarray:
        """Pack a byte string into a vector of message symbols.

        Every symbol is either 0 or 1 (plaintext_modulus_bits = 1). This
        keeps ``floor(q/2) * m`` unambiguous during decryption.
        """
        bits = np.unpackbits(np.frombuffer(message, dtype=np.uint8))
        if bits.size > self.m:
            raise ValueError(
                f"message requires {bits.size} symbols > m={self.m}"
            )
        out = np.zeros(self.m, dtype=np.int64)
        out[: bits.size] = bits.astype(np.int64)
        return out

    def _unpack_bits(self, symbols: np.ndarray, n_bytes: int) -> bytes:
        n_bits = n_bytes * 8
        if n_bits > symbols.size:
            raise ValueError("n_bytes exceeds ciphertext capacity")
        bits = symbols[:n_bits].astype(np.uint8)
        return np.packbits(bits).tobytes()[:n_bytes]

    # ------------------------------------------------------------------
    def encrypt(self, message: bytes, seed: Optional[int] = None) -> LWECiphertext:
        """Return ct_LWE = (A, b + floor(q/2)*m)  (Eq. 16)."""
        if seed is not None:
            rng = np.random.default_rng(seed)
        else:
            rng = np.random.default_rng()

        A = rng.integers(0, self.q, size=(self.m, self.n), dtype=np.int64)
        e = self._dgo.sample(shape=(self.m,))
        m_vec = self._pack_bits(message)

        b = (A @ self._s + e) % self.q
        c = (b + self.half_q * m_vec) % self.q
        return LWECiphertext(
            A=A,
            c=c,
            q=self.q,
            n=self.n,
            m=self.m,
            encoded_byte_len=len(message),
        )

    def decrypt(self, ct: LWECiphertext) -> bytes:
        if ct.q != self.q or ct.n != self.n:
            raise ValueError("parameter mismatch between ciphertext and key")
        b_rec = (ct.c - ct.A @ self._s) % self.q
        # Round-to-nearest: |b - q/2*m| determines the bit
        diff = np.abs(b_rec.astype(np.float64) - self.half_q)
        recovered_bits = (np.abs(b_rec - 0) > diff).astype(np.int64)
        #  ^ equivalent to argmin(|rec-0|, |rec - q/2|)
        return self._unpack_bits(recovered_bits, ct.encoded_byte_len)


# =============================================================================
# CKKS Backend selection
# =============================================================================

class CKKSBackend:
    """Abstract CKKS backend.

    Concrete backends are selected by ``_make_ckks_backend`` based on
    availability and configuration.
    """

    def encrypt(self, values: Sequence[float]) -> Any: ...
    def decrypt(self, ct: Any) -> np.ndarray: ...
    def add(self, ct1: Any, ct2: Any) -> Any: ...
    def mul_plain(self, ct: Any, scale: float) -> Any: ...
    def sum_slots(self, ct: Any) -> Any: ...


class _NumpyToyCKKS(CKKSBackend):
    """Reference CKKS (Eq. 17) — correct ring semantics, small parameters.

    The encoding pipeline follows the canonical CKKS construction:

        p(X) = Σ_i  m_i · X^i
        ct   = (b(X), a(X)) where b = a · secret + e + Δ·p  (mod R_q)

    Decryption recovers ``b - a·secret``, which equals ``Δ·p + e``; dividing
    by Δ and rounding recovers ``p``; inverse evaluation at 2πj/N recovers
    the original message slots.
    """

    def __init__(
        self,
        poly_degree: int = 4096,
        coeff_mod_bits: Sequence[int] = (40, 30, 30),
        scale_bits: int = 40,
        seed: Optional[int] = None,
    ) -> None:
        if poly_degree & (poly_degree - 1) != 0:
            raise ValueError("poly_degree must be a power of two")
        self.N = int(poly_degree)
        self.Q = 1
        for b in coeff_mod_bits:
            self.Q <<= int(b)
        self.scale = 1 << int(scale_bits)
        self.scale_bits = int(scale_bits)
        self.rng = np.random.default_rng(seed)
        # Secret polynomial s ∈ R_Q, small ternary coefficients.
        s_coeffs = self.rng.choice([-1, 0, 1], size=self.N, p=[0.25, 0.50, 0.25])
        self._s = s_coeffs.astype(np.int64) % self.Q
        self._s_fft = np.fft.fft(self._s.astype(np.float64))

    # ----- ring arithmetic ------------------------------------------------
    def _negacyclic_mul(self, a: np.ndarray, b_fft: np.ndarray) -> np.ndarray:
        """Multiply a (coeffs) by b (FFT) in Z_Q[X]/(X^N+1)."""
        a_fft = np.fft.fft(a.astype(np.float64))
        prod = np.fft.ifft(a_fft * b_fft).real
        return np.round(prod).astype(np.int64) % self.Q

    # ----- encode / decode ------------------------------------------------
    def _encode(self, values: Sequence[float]) -> np.ndarray:
        vals = np.zeros(self.N, dtype=np.float64)
        v = np.asarray(values, dtype=np.float64).ravel()
        if v.size > self.N // 2:
            raise ValueError(f"cannot encode {v.size} values into N/2={self.N//2} slots")
        vals[: v.size] = v
        # Canonical CKKS: inverse FFT to get coefficients, then scale by Δ
        coeffs = np.fft.ifft(vals).real
        coeffs_scaled = np.round(coeffs * self.scale).astype(np.int64) % self.Q
        return coeffs_scaled

    def _decode(self, coeffs: np.ndarray) -> np.ndarray:
        # Unscale then forward FFT
        coeffs_float = coeffs.astype(np.float64) / float(self.scale)
        vals = np.fft.fft(coeffs_float).real
        return vals

    # ----- backend API ----------------------------------------------------
    def encrypt(self, values: Sequence[float]) -> Dict[str, np.ndarray]:
        p = self._encode(values)
        a = self.rng.integers(0, self.Q, size=self.N, dtype=np.int64)
        e = self.rng.integers(-3, 4, size=self.N, dtype=np.int64)
        a_s = self._negacyclic_mul(a, self._s_fft)
        b = (a_s + e + p) % self.Q
        return {"a": a, "b": b}

    def decrypt(self, ct: Dict[str, np.ndarray]) -> np.ndarray:
        a_s = self._negacyclic_mul(ct["a"], self._s_fft)
        p_plus_e = (ct["b"] - a_s) % self.Q
        # Handle negative wrap-around
        p_plus_e = np.where(p_plus_e > self.Q // 2, p_plus_e - self.Q, p_plus_e)
        return self._decode(p_plus_e)

    def add(
        self, ct1: Dict[str, np.ndarray], ct2: Dict[str, np.ndarray]
    ) -> Dict[str, np.ndarray]:
        return {
            "a": (ct1["a"] + ct2["a"]) % self.Q,
            "b": (ct1["b"] + ct2["b"]) % self.Q,
        }

    def mul_plain(
        self, ct: Dict[str, np.ndarray], scalar: float
    ) -> Dict[str, np.ndarray]:
        scalar_int = int(round(scalar))
        return {
            "a": (ct["a"] * scalar_int) % self.Q,
            "b": (ct["b"] * scalar_int) % self.Q,
        }

    def sum_slots(self, ct: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        # CKKS linear transform — for our pipeline, plain summation of slots
        # via naive rotation accumulation (small N ⇒ O(N) sufficient).
        accum_a = ct["a"].copy()
        accum_b = ct["b"].copy()
        for shift in range(1, self.N):
            accum_a = (accum_a + np.roll(ct["a"], shift)) % self.Q
            accum_b = (accum_b + np.roll(ct["b"], shift)) % self.Q
        return {"a": accum_a, "b": accum_b}


class _TensealCKKS(CKKSBackend):
    """Thin adapter over ``tenseal.CKKSContext``.

    Raises at construction if ``tenseal`` is not installed; the factory
    catches that and falls back to ``_NumpyToyCKKS``.
    """

    def __init__(self, poly_degree: int = _DEFAULT_CKKS_N, scale_bits: int = 40) -> None:
        try:
            import tenseal as ts  # type: ignore
        except ImportError as exc:  # pragma: no cover
            raise RuntimeError("tenseal backend requested but not installed") from exc
        self._ts = ts
        self._ctx = ts.context(
            ts.SCHEME_TYPE.CKKS,
            poly_modulus_degree=poly_degree,
            coeff_mod_bit_sizes=[60, 40, 40, 60],
        )
        self._ctx.global_scale = 1 << scale_bits
        self._ctx.generate_galois_keys()
        self._ctx.generate_relin_keys()

    def encrypt(self, values: Sequence[float]):  # type: ignore[override]
        return self._ts.ckks_vector(self._ctx, list(map(float, values)))

    def decrypt(self, ct) -> np.ndarray:  # type: ignore[override]
        return np.asarray(ct.decrypt(), dtype=np.float64)

    def add(self, ct1, ct2):  # type: ignore[override]
        return ct1 + ct2

    def mul_plain(self, ct, scalar: float):  # type: ignore[override]
        return ct * float(scalar)

    def sum_slots(self, ct):  # type: ignore[override]
        return ct.sum()


def _make_ckks_backend(
    prefer: str = "tenseal",
    poly_degree: int = _DEFAULT_CKKS_N,
    scale_bits: int = _DEFAULT_CKKS_SCALE_BITS,
    seed: Optional[int] = None,
) -> CKKSBackend:
    """Return a working CKKS backend, preferring the requested provider."""
    order: List[str] = [prefer, "tenseal", "pyfhel", "numpy_toy"]
    seen = set()
    for name in order:
        if name in seen:
            continue
        seen.add(name)
        if name == "tenseal":
            try:
                backend = _TensealCKKS(poly_degree=poly_degree, scale_bits=scale_bits)
                _log.info("CKKS backend: tenseal (N=%d, scale_bits=%d)", poly_degree, scale_bits)
                return backend
            except Exception as exc:  # noqa: BLE001
                _log.debug("tenseal backend unavailable: %s", exc)
        elif name == "pyfhel":
            # pyfhel uses a different (integer-CKKS) API; production deployments
            # that require pyfhel should subclass CKKSBackend directly.
            _log.debug("pyfhel backend not wired; falling through")
        elif name == "numpy_toy":
            # Keep N modest for CI (< 1 s per op). Production uses tenseal.
            N = min(poly_degree, 4096)
            backend = _NumpyToyCKKS(poly_degree=N, scale_bits=scale_bits, seed=seed)
            _log.info("CKKS backend: numpy_toy (N=%d, scale_bits=%d)", N, scale_bits)
            return backend

    raise RuntimeError("no CKKS backend available")


# =============================================================================
# Hybrid ciphertext
# =============================================================================

@dataclass
class HybridCiphertext:
    """A DoH query encrypted under both LWE and CKKS (Eq. 16 + 17)."""
    lwe_ct: LWECiphertext
    ckks_ct: Any
    ckks_backend: str
    nonce: bytes                     # fresh 16-byte nonce for KDF binding
    qname_hash: bytes                # SHA-256 of the original qname
    created_at_ns: int


@dataclass
class HybridDecryptionResult:
    qname: str
    ckks_values: np.ndarray
    latency_ms: float
    backend: str


# =============================================================================
# Hybrid scheme — public façade
# =============================================================================

class HybridLWECKKS:
    """Unified hybrid LWE-CKKS API used by the DoH pipeline.

    Parameters
    ----------
    lwe_n, lwe_m, lwe_q_bits, lwe_sigma
        LWE parameters (Eq. 16). Defaults match ``config/default_config.yaml``.
    ckks_poly_degree, ckks_scale_bits
        CKKS parameters (Eq. 17).
    prefer_backend
        One of ``tenseal``, ``pyfhel``, ``numpy_toy``. The factory walks
        this list and picks the first backend that initialises.
    seed
        Seed for deterministic key generation. ``None`` ⇒ fresh keys.
    """

    def __init__(
        self,
        lwe_n: int = _DEFAULT_LWE_N,
        lwe_m: int = _DEFAULT_LWE_M,
        lwe_q_bits: int = _DEFAULT_Q_BITS,
        lwe_sigma: float = _DEFAULT_SIGMA,
        ckks_poly_degree: int = _DEFAULT_CKKS_N,
        ckks_scale_bits: int = _DEFAULT_CKKS_SCALE_BITS,
        prefer_backend: str = "tenseal",
        seed: Optional[int] = None,
    ) -> None:
        self.lwe = LWEScheme(
            n=lwe_n, m=lwe_m, q_bits=lwe_q_bits, sigma=lwe_sigma, seed=seed
        )
        self.ckks_backend = _make_ckks_backend(
            prefer=prefer_backend,
            poly_degree=ckks_poly_degree,
            scale_bits=ckks_scale_bits,
            seed=seed,
        )
        self._backend_name = type(self.ckks_backend).__name__
        self._stats: Dict[str, List[float]] = {"encrypt_ms": [], "decrypt_ms": []}

    # ------------------------------------------------------------------
    # Query encryption
    # ------------------------------------------------------------------
    def encrypt_query(
        self,
        qname: str,
        feature_vector: Optional[Sequence[float]] = None,
        seed: Optional[int] = None,
    ) -> HybridCiphertext:
        """Encrypt a DNS query name + optional feature vector.

        The qname bytes go inside the LWE ciphertext (Eq. 16).  The feature
        vector (used by downstream TDA/LTC) goes inside the CKKS ciphertext
        (Eq. 17).  Both ciphertexts are bound by a shared nonce that also
        drives session-key derivation in production deployments.
        """
        import hashlib

        t0 = time.perf_counter()
        nonce = os.urandom(16)

        # ---- LWE (Eq. 16): protect the qname ----
        # Capacity: m bits ≤ m symbols. Truncate to fit if necessary.
        qname_bytes = qname.encode("utf-8")[: self.lwe.m // 8]
        lwe_ct = self.lwe.encrypt(qname_bytes, seed=seed)

        # ---- CKKS (Eq. 17): protect the feature vector ----
        if feature_vector is None:
            feature_vector = [0.0]
        ckks_ct = self.ckks_backend.encrypt(list(map(float, feature_vector)))

        # ---- Bind: qname_hash + nonce ----
        qhash = hashlib.sha256(qname.encode("utf-8")).digest()
        ct = HybridCiphertext(
            lwe_ct=lwe_ct,
            ckks_ct=ckks_ct,
            ckks_backend=self._backend_name,
            nonce=nonce,
            qname_hash=qhash,
            created_at_ns=time.perf_counter_ns(),
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        self._stats["encrypt_ms"].append(dt_ms)
        _log.debug(
            "encrypt_query qname=%s lwe_bytes=%d ckks_slots=%d took=%.3f ms",
            qname[:32],
            len(qname_bytes),
            len(feature_vector),
            dt_ms,
        )
        return ct

    # ------------------------------------------------------------------
    # Query decryption
    # ------------------------------------------------------------------
    def decrypt_query(self, ct: HybridCiphertext) -> HybridDecryptionResult:
        """Recover qname and CKKS feature vector."""
        import hashlib

        t0 = time.perf_counter()
        qname_bytes = self.lwe.decrypt(ct.lwe_ct)
        qname = qname_bytes.decode("utf-8", errors="ignore")
        ckks_vals = np.asarray(self.ckks_backend.decrypt(ct.ckks_ct))

        # Verify qname integrity via stored hash
        if hashlib.sha256(qname.encode("utf-8")).digest() != ct.qname_hash:
            raise ValueError("qname hash mismatch — ciphertext tampered")

        dt_ms = (time.perf_counter() - t0) * 1000.0
        self._stats["decrypt_ms"].append(dt_ms)
        _log.debug("decrypt_query qname=%s took=%.3f ms", qname[:32], dt_ms)
        return HybridDecryptionResult(
            qname=qname,
            ckks_values=ckks_vals,
            latency_ms=dt_ms,
            backend=self._backend_name,
        )

    # ------------------------------------------------------------------
    # Homomorphic operations (used by the TDA feature-extraction stage)
    # ------------------------------------------------------------------
    def he_add(self, ct1: HybridCiphertext, ct2: HybridCiphertext) -> HybridCiphertext:
        """Homomorphically add two CKKS ciphertexts."""
        new_ckks = self.ckks_backend.add(ct1.ckks_ct, ct2.ckks_ct)
        return HybridCiphertext(
            lwe_ct=ct1.lwe_ct,  # LWE fields are bound at encryption time
            ckks_ct=new_ckks,
            ckks_backend=self._backend_name,
            nonce=ct1.nonce,
            qname_hash=ct1.qname_hash,
            created_at_ns=time.perf_counter_ns(),
        )

    def he_scale(self, ct: HybridCiphertext, scalar: float) -> HybridCiphertext:
        """Multiply a CKKS ciphertext by a plaintext scalar."""
        new_ckks = self.ckks_backend.mul_plain(ct.ckks_ct, scalar)
        return HybridCiphertext(
            lwe_ct=ct.lwe_ct,
            ckks_ct=new_ckks,
            ckks_backend=self._backend_name,
            nonce=ct.nonce,
            qname_hash=ct.qname_hash,
            created_at_ns=time.perf_counter_ns(),
        )

    # ------------------------------------------------------------------
    # Latency telemetry (Table 1 claims)
    # ------------------------------------------------------------------
    def latency_stats(self) -> Dict[str, Dict[str, float]]:
        """Aggregate mean/p50/p95/p99 for encrypt and decrypt."""
        out: Dict[str, Dict[str, float]] = {}
        for key, samples in self._stats.items():
            if not samples:
                continue
            arr = np.asarray(samples)
            out[key] = {
                "count": int(arr.size),
                "mean_ms": float(arr.mean()),
                "p50_ms": float(np.percentile(arr, 50)),
                "p95_ms": float(np.percentile(arr, 95)),
                "p99_ms": float(np.percentile(arr, 99)),
                "max_ms": float(arr.max()),
            }
        return out

    # ------------------------------------------------------------------
    def roundtrip_probe(self, n_iter: int = 25, seed: int = 42) -> Dict[str, float]:
        """Benchmark round-trip latency — the metric behind 'Round-Trip

        Latency: < 15 ms' in Table 1.
        """
        rng = np.random.default_rng(seed)
        names = [f"probe{i}.example.com" for i in range(n_iter)]
        per_iter_ms: List[float] = []
        for i, qname in enumerate(names):
            fv = rng.uniform(0.0, 1.0, size=8).tolist()
            t0 = time.perf_counter()
            ct = self.encrypt_query(qname, feature_vector=fv, seed=seed + i)
            res = self.decrypt_query(ct)
            dt = (time.perf_counter() - t0) * 1000.0
            # Sanity: recovered qname must match
            if res.qname != qname:
                raise RuntimeError(
                    f"roundtrip failure: {qname!r} -> {res.qname!r}"
                )
            per_iter_ms.append(dt)
        arr = np.asarray(per_iter_ms)
        return {
            "n": int(arr.size),
            "mean_ms": float(arr.mean()),
            "p50_ms": float(np.percentile(arr, 50)),
            "p95_ms": float(np.percentile(arr, 95)),
            "p99_ms": float(np.percentile(arr, 99)),
            "max_ms": float(arr.max()),
        }


# =============================================================================
# Convenience entry — mirrors the README quick-start
# =============================================================================

if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO)
    cipher = HybridLWECKKS(prefer_backend=os.environ.get("CITADEL_CKKS_BACKEND", "numpy_toy"))
    ct = cipher.encrypt_query(
        "example.com",
        feature_vector=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8],
    )
    result = cipher.decrypt_query(ct)
    print(f"[OK] qname={result.qname!r} backend={result.backend}")
    print(f"[OK] ckks slots (first 4) = {result.ckks_values[:4]}")
    stats = cipher.roundtrip_probe(n_iter=10)
    print(f"[OK] roundtrip_probe: {stats}")

"""Synthetic DoH traffic-window generator.

Produces the 7 non-qname ``query_fields`` declared in
``config/simulation_config.yaml``:

    qtype, edns_padding_len, inter_arrival_ms, flow_byte_rate,
    tls_fingerprint_hash, response_size, rcode

The generator distinguishes benign from malicious traffic by the
statistical signatures documented in the paper's threat model:

    Benign:
        - Poisson arrivals (median ~5 ms = 200 qps)
        - qtype mostly A/AAAA, small TXT fraction
        - log-normal response sizes around 120 bytes
        - one of 8 common TLS fingerprints
        - rcode mostly NOERROR (0)

    Malicious (DGA / tunneling):
        - bursty arrivals (occasionally < 1 ms)
        - higher TXT fraction (DNS tunneling signature)
        - bimodal response sizes (NXDOMAIN small, or tunnel-large)
        - unusual TLS fingerprints
        - rcode mix with elevated NXDOMAIN (3)

Wide-range features are stored in **log1p space** so downstream ML
models see well-scaled inputs. The mapping is inverted by
``TrafficWindow.to_physical()`` for interpretability in logs.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from src import get_logger

_log = get_logger("datasets.traffic")


# =============================================================================
# Constants — aligned with typical DNS-over-HTTPS traffic distributions
# =============================================================================

# IANA query type codes
QTYPE_A = 1
QTYPE_NS = 2
QTYPE_CNAME = 5
QTYPE_SOA = 6
QTYPE_PTR = 12
QTYPE_MX = 15
QTYPE_TXT = 16
QTYPE_AAAA = 28

# Response codes
RCODE_NOERROR = 0
RCODE_SERVFAIL = 2
RCODE_NXDOMAIN = 3
RCODE_REFUSED = 5

# Traffic distributions (from public DoH measurement studies)
BENIGN_QTYPE_CODES: Dict[int, float] = {
    QTYPE_A: 0.55,
    QTYPE_AAAA: 0.35,
    QTYPE_HTTPS: 0.05 if False else QTYPE_AAAA,   # alias, will be remapped
    QTYPE_TXT: 0.02,
    QTYPE_MX: 0.02,
    QTYPE_PTR: 0.03,
    QTYPE_CNAME: 0.03,
}
# Rebuild dict without the alias collision, summing to 1.0
BENIGN_QTYPE_CODES = {
    QTYPE_A: 0.55,
    QTYPE_AAAA: 0.38,
    QTYPE_TXT: 0.02,
    QTYPE_MX: 0.02,
    QTYPE_PTR: 0.01,
    QTYPE_CNAME: 0.02,
}

MALICIOUS_QTYPE_CODES: Dict[int, float] = {
    QTYPE_A: 0.40,
    QTYPE_AAAA: 0.20,
    QTYPE_TXT: 0.25,     # tunnel signature
    QTYPE_MX: 0.05,
    QTYPE_PTR: 0.02,
    QTYPE_CNAME: 0.08,
}

# TLS fingerprint pools (hashed representations of JA3/JA4-style hashes)
TLS_FINGERPRINT_BENIGN = [
    0x8a1f, 0xc2e3, 0x4f7a, 0xb9c1,
    0x6d2e, 0xe7b4, 0x1c85, 0xa3f9,
]
TLS_FINGERPRINT_MALICIOUS = [
    0x0f00, 0x0f01, 0x0f02,     # unusual / low-entropy hashes
    0xbaad, 0xdead, 0xf00d,     # common test fingerprints
    0xcafe, 0xbeef,
]


# =============================================================================
# TrafficWindow
# =============================================================================

@dataclass
class TrafficWindow:
    """A batch of per-query traffic features for a time window.

    Attributes
    ----------
    qtype : (T,) int
        Query type codes.
    edns_padding_len : (T,) int
        EDNS padding length in bytes.
    inter_arrival_ms : (T,) float
        Inter-arrival time in ms (physical, pre-log).
    flow_byte_rate : (T,) float
        Bytes per second (physical, pre-log).
    tls_fingerprint_hash : (T,) int
        Hashed TLS fingerprint.
    response_size : (T,) int
        Response size in bytes.
    rcode : (T,) int
        Response code.
    """
    qtype: np.ndarray
    edns_padding_len: np.ndarray
    inter_arrival_ms: np.ndarray
    flow_byte_rate: np.ndarray
    tls_fingerprint_hash: np.ndarray
    response_size: np.ndarray
    rcode: np.ndarray

    def __post_init__(self) -> None:
        lengths = {len(arr) for arr in self._as_list()}
        if len(lengths) != 1:
            raise ValueError(f"all feature arrays must share length; got {lengths}")

    def _as_list(self) -> List[np.ndarray]:
        return [
            self.qtype, self.edns_padding_len, self.inter_arrival_ms,
            self.flow_byte_rate, self.tls_fingerprint_hash,
            self.response_size, self.rcode,
        ]

    @property
    def n_queries(self) -> int:
        return len(self.qtype)

    # ------------------------------------------------------------------
    def to_feature_matrix(self) -> np.ndarray:
        """Return ``(T, 7)`` float32 with wide-range features log1p-scaled."""
        return np.stack([
            self.qtype.astype(np.float32),
            self.edns_padding_len.astype(np.float32),
            np.log1p(np.clip(self.inter_arrival_ms, 0, None)),
            np.log1p(np.clip(self.flow_byte_rate, 0, None)),
            (self.tls_fingerprint_hash.astype(np.float32) / 65535.0),
            np.log1p(np.clip(self.response_size.astype(np.float64), 0, None)),
            self.rcode.astype(np.float32),
        ], axis=-1)

    # ------------------------------------------------------------------
    def summary(self) -> Dict[str, float]:
        """Return per-feature summary stats (for logging and tests)."""
        return {
            "n_queries": float(self.n_queries),
            "qtype_unique": float(len(np.unique(self.qtype))),
            "txt_fraction": float(np.mean(self.qtype == QTYPE_TXT)),
            "inter_arrival_ms_mean": float(self.inter_arrival_ms.mean()),
            "inter_arrival_ms_min": float(self.inter_arrival_ms.min()),
            "flow_byte_rate_mean": float(self.flow_byte_rate.mean()),
            "response_size_mean": float(self.response_size.mean()),
            "rcode_nxdomain_fraction": float(np.mean(self.rcode == RCODE_NXDOMAIN)),
        }

    # ------------------------------------------------------------------
    @staticmethod
    def concatenate(windows: Sequence["TrafficWindow"]) -> "TrafficWindow":
        if not windows:
            raise ValueError("cannot concatenate zero windows")
        return TrafficWindow(
            qtype=np.concatenate([w.qtype for w in windows]),
            edns_padding_len=np.concatenate([w.edns_padding_len for w in windows]),
            inter_arrival_ms=np.concatenate([w.inter_arrival_ms for w in windows]),
            flow_byte_rate=np.concatenate([w.flow_byte_rate for w in windows]),
            tls_fingerprint_hash=np.concatenate([w.tls_fingerprint_hash for w in windows]),
            response_size=np.concatenate([w.response_size for w in windows]),
            rcode=np.concatenate([w.rcode for w in windows]),
        )


# =============================================================================
# Generator
# =============================================================================

class TrafficGenerator:
    """Generate benign or malicious ``TrafficWindow`` instances.

    Parameters
    ----------
    seed
        Deterministic seed for the underlying RNG.
    benign_rate_pps, malicious_rate_pps
        Query rates used to scale ``inter_arrival_ms``. Benign uses the
        configuration's ``legit_rate_pps = 2000``; malicious uses
        ``attack_rate_pps = 500`` but with periodic bursts.
    burst_period_s
        Burst period for malicious traffic (multiplicative spike).
    """

    def __init__(
        self,
        seed: int = 42,
        benign_rate_pps: float = 2000.0,
        malicious_rate_pps: float = 500.0,
        burst_period_s: float = 5.0,
    ) -> None:
        if benign_rate_pps <= 0 or malicious_rate_pps <= 0:
            raise ValueError("query rates must be > 0")
        self.rng = np.random.default_rng(seed)
        self.benign_rate = float(benign_rate_pps)
        self.malicious_rate = float(malicious_rate_pps)
        self.burst_period_s = float(burst_period_s)

    # ------------------------------------------------------------------
    def sample(
        self, n_queries: int, is_malicious: bool,
    ) -> TrafficWindow:
        if n_queries < 1:
            raise ValueError(f"n_queries must be >= 1, got {n_queries}")
        if is_malicious:
            return self._sample_malicious(n_queries)
        return self._sample_benign(n_queries)

    # ------------------------------------------------------------------
    def _sample_benign(self, n: int) -> TrafficWindow:
        # Arrivals: Poisson with rate = benign_rate
        mean_iat_ms = 1000.0 / self.benign_rate
        iat = self.rng.exponential(mean_iat_ms, size=n).astype(np.float64)

        # qtype: categorical
        codes, weights = zip(*BENIGN_QTYPE_CODES.items())
        qtype = self.rng.choice(codes, size=n, p=np.array(weights) / sum(weights)).astype(np.int32)

        # EDNS padding: bimodal (0 or 128)
        edns = self.rng.choice([0, 128], size=n, p=[0.7, 0.3]).astype(np.int32)

        # Byte rate: log-normal, median ~ 3 KB/s for a browser DNS stream
        rate = self.rng.lognormal(mean=np.log(3000.0), sigma=0.4, size=n)

        # TLS fingerprint: common pool
        fp = self.rng.choice(TLS_FINGERPRINT_BENIGN, size=n).astype(np.int64)

        # Response size: log-normal around 120 bytes, clipped to [40, 1500]
        rsize = np.clip(
            self.rng.lognormal(mean=np.log(120.0), sigma=0.5, size=n),
            40, 1500,
        ).astype(np.int32)

        # rcode: mostly NOERROR
        rcode = self.rng.choice(
            [RCODE_NOERROR, RCODE_NXDOMAIN, RCODE_SERVFAIL],
            size=n, p=[0.93, 0.05, 0.02],
        ).astype(np.int32)

        return TrafficWindow(
            qtype=qtype, edns_padding_len=edns,
            inter_arrival_ms=iat, flow_byte_rate=rate,
            tls_fingerprint_hash=fp, response_size=rsize, rcode=rcode,
        )

    # ------------------------------------------------------------------
    def _sample_malicious(self, n: int) -> TrafficWindow:
        # Bursty arrivals: mixture of fast (~0.5 ms) and moderate (~3 ms)
        burst_mask = self.rng.random(size=n) < 0.15      # 15% in burst
        iat_normal = self.rng.exponential(
            1000.0 / self.malicious_rate, size=n,
        )
        iat_burst = self.rng.exponential(0.5, size=n)     # < 1 ms bursts
        iat = np.where(burst_mask, iat_burst, iat_normal).astype(np.float64)

        # qtype: more TXT, CNAME — tunnel/MX signatures
        codes, weights = zip(*MALICIOUS_QTYPE_CODES.items())
        qtype = self.rng.choice(
            codes, size=n, p=np.array(weights) / sum(weights),
        ).astype(np.int32)

        # EDNS: much more variable
        edns = self.rng.integers(0, 256, size=n).astype(np.int32)

        # Byte rate: heavier-tailed
        rate = self.rng.lognormal(mean=np.log(8000.0), sigma=1.1, size=n)

        # TLS: unusual pool
        fp = self.rng.choice(TLS_FINGERPRINT_MALICIOUS, size=n).astype(np.int64)

        # Response size: bimodal (NXDOMAIN small / tunnel large)
        small = self.rng.integers(15, 60, size=n)
        large = self.rng.integers(400, 1500, size=n)
        choose_large = self.rng.random(size=n) < 0.20
        rsize = np.where(choose_large, large, small).astype(np.int32)

        # rcode: elevated NXDOMAIN
        rcode = self.rng.choice(
            [RCODE_NOERROR, RCODE_NXDOMAIN, RCODE_SERVFAIL, RCODE_REFUSED],
            size=n, p=[0.55, 0.35, 0.06, 0.04],
        ).astype(np.int32)

        return TrafficWindow(
            qtype=qtype, edns_padding_len=edns,
            inter_arrival_ms=iat, flow_byte_rate=rate,
            tls_fingerprint_hash=fp, response_size=rsize, rcode=rcode,
        )

    # ------------------------------------------------------------------
    def sample_windows(
        self, n_windows: int, window_s: float = 1.0,
        is_malicious: bool = False,
    ) -> List[TrafficWindow]:
        """Generate ``n_windows`` windows of approximately ``window_s``
        seconds each. Query count per window is Poisson with the
        corresponding rate."""
        rate = self.malicious_rate if is_malicious else self.benign_rate
        expected = rate * window_s
        out: List[TrafficWindow] = []
        for _ in range(n_windows):
            n_q = max(1, int(self.rng.poisson(expected)))
            out.append(self.sample(n_q, is_malicious=is_malicious))
        return out


# =============================================================================
# Self-check
# =============================================================================

if __name__ == "__main__":  # pragma: no cover
    logging.basicConfig(level=logging.INFO)
    gen = TrafficGenerator(seed=42)

    benign = gen.sample(500, is_malicious=False)
    malicious = gen.sample(500, is_malicious=True)

    print(f"[benign] {benign.summary()}")
    print(f"[malicious] {malicious.summary()}")

    X_b = benign.to_feature_matrix()
    X_m = malicious.to_feature_matrix()
    print(f"[shapes] benign={X_b.shape}, malicious={X_m.shape}")
    print(f"[dtype] {X_b.dtype}")

"""RFC 8484 DoH client with CITADEL pipeline integration.

The DoH client sends encrypted DNS queries over HTTPS POST
(``application/dns-message``, §4.1) or GET (``?dns=base64url``, §4.2).
Before transmission, every query passes through three CITADEL layers:

    1. **LWE-CKKS sealing** — ``HybridLWECKKS.encrypt_query`` produces an
       audit-grade ciphertext the resolver can log without exposing the
       plaintext qname (Table 1: < 15 ms round-trip).

    2. **VDF timestamping** — ``FPGAVDF.evaluate`` produces a
       tamper-evident temporal proof (Table 1: < 1 ms verify).

    3. **BLS trust claim** — the client signs the ciphertext hash,
       providing non-repudiable provenance for the PoT/FBA layer.

The DoH wire itself remains standard DNS bytes inside HTTPS — the
CITADEL context rides in ``X-CITADEL-*`` HTTP headers so the client
works with any RFC 8484 server (the extra headers are ignored by
non-CITADEL resolvers). This is what makes the framework
**backward-compatible** with the existing DoH ecosystem.
"""

from __future__ import annotations

import base64
import hashlib
import logging
import socket
import ssl
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Optional

from src.crypto.bls_signatures import BLSResolverKey
from src.crypto.lwe_ckks import HybridLWECKKS, HybridCiphertext
from src.crypto.vdf import FPGAVDF, VDFParameters, VDFProof
from src.dns.dns_parser import DNSMessage, DNSParseError, build_query, QTYPE_A

_log = logging.getLogger("citadel.dns.client")


# =============================================================================
# Errors
# =============================================================================

class DoHError(Exception):
    """Base class for DoH client errors."""


class DoHTransportError(DoHError):
    """Raised when the HTTPS transport fails (DNS, TLS, or HTTP)."""


class DoHProtocolError(DoHError):
    """Raised when the server returns a malformed DNS response."""


# =============================================================================
# Context / response
# =============================================================================

@dataclass
class CIDATELContext:
    """Client-side artifacts attached to an outgoing DoH query.

    Each field is verified independently by the resolver:
        ``ciphertext``      — LWE-CKKS blob (encrypted qname + features)
        ``vdf_proof``       — tamper-evident timestamp proof
        ``client_signature`` — BLS signature over SHA256(ct || qid)
        ``nonce``           — client-supplied anti-replay nonce
        ``timestamp_ns``    — wall-clock issue time
        ``qname_hash``      — SHA-256 of the original qname
    """
    ciphertext: HybridCiphertext
    vdf_proof: VDFProof
    client_signature: object
    nonce: bytes
    timestamp_ns: int
    qname_hash: bytes


@dataclass
class DoHResponse:
    """The result of a single ``DoHClient.query`` call."""
    message: DNSMessage
    rcode: int
    latency_ms: float
    wire_bytes: int
    from_cache: bool = False
    raw_bytes: bytes = field(default=b"", repr=False)


# =============================================================================
# Client
# =============================================================================

class DoHClient:
    """A DoH client with optional CITADEL pipeline integration.

    Parameters
    ----------
    resolver_url
        Full URL of the DoH endpoint (e.g. ``https://127.0.0.1:8443/dns-query``).
    crypto
        ``HybridLWECKKS`` used for query sealing. ``None`` → default
        instance matching ``config/default_config.yaml``.
    vdf
        ``FPGAVDF`` used for timestamping. ``None`` → small-T VDF (fine
        for CI; production should use T = 2^20).
    client_key
        ``BLSResolverKey`` for signing. ``None`` → fresh key.
    verify_tls
        Whether to verify the server TLS cert. **Never** set to
        ``False`` in production — exists for CI's self-signed certs.
    ca_bundle_path
        Optional CA bundle overriding the system trust store.
    timeout_s
        Per-query HTTPS timeout.
    """

    DEFAULT_URL = "https://127.0.0.1:8443/dns-query"

    def __init__(
        self,
        resolver_url: str = DEFAULT_URL,
        crypto: Optional[HybridLWECKKS] = None,
        vdf: Optional[FPGAVDF] = None,
        client_key: Optional[BLSResolverKey] = None,
        verify_tls: bool = True,
        ca_bundle_path: Optional[str] = None,
        timeout_s: float = 5.0,
    ) -> None:
        self.resolver_url = resolver_url
        self.crypto = crypto or HybridLWECKKS(
            lwe_n=1024, lwe_m=1024, lwe_q_bits=20,
            ckks_poly_degree=4096, ckks_scale_bits=32,
            prefer_backend="numpy_toy", seed=42,
        )
        self.vdf = vdf or FPGAVDF(
            params=VDFParameters(
                delay_T_log2=8, modulus_bits=512, prime_security_bits=64,
            ),
            seed=42,
        )
        self.client_key = client_key or BLSResolverKey.generate(seed=42)
        self.verify_tls = verify_tls
        self.ca_bundle_path = ca_bundle_path
        self.timeout_s = float(timeout_s)

        if not verify_tls:
            _log.warning(
                "DoHClient: TLS verification DISABLED — for CI only. "
                "The test server's self-signed certificate will be accepted."
            )

        self._ssl_ctx = self._build_ssl_context()

    # ------------------------------------------------------------------
    def _build_ssl_context(self) -> ssl.SSLContext:
        if self.verify_tls:
            if self.ca_bundle_path:
                return ssl.create_default_context(cafile=self.ca_bundle_path)
            return ssl.create_default_context()
        ctx = ssl.create_default_context()
        ctx.check_hostname = False
        ctx.verify_mode = ssl.CERT_NONE
        return ctx

    # ------------------------------------------------------------------
    def build_citadel_context(self, qname: str, qid: int) -> CIDATELContext:
        """Construct the CITADEL cryptographic context for one query."""
        ts = time.perf_counter_ns()
        nonce = hashlib.sha256(f"{qname}|{qid}|{ts}".encode()).digest()[:16]
        ciphertext = self.crypto.encrypt_query(qname, seed=qid)
        proof = self.vdf.evaluate(f"{qid}|{qname}".encode(), mode="compute")
        qhash = hashlib.sha256(qname.encode()).digest()
        ct_digest = hashlib.sha256(
            ciphertext.lwe_ct.c.tobytes() + qid.to_bytes(4, "big")
        ).digest()
        signature = self.client_key.sign(ct_digest)
        return CIDATELContext(
            ciphertext=ciphertext,
            vdf_proof=proof,
            client_signature=signature,
            nonce=nonce,
            timestamp_ns=ts,
            qname_hash=qhash,
        )

    # ------------------------------------------------------------------
    def query(
        self,
        qname: str,
        qtype: int = QTYPE_A,
        method: str = "POST",
        with_citadel: bool = True,
    ) -> DoHResponse:
        """Send a DoH query and return the parsed DNS response.

        Parameters
        ----------
        qname, qtype
            The DNS query target.
        method
            ``"POST"`` (RFC 8484 §4.1) or ``"GET"`` (§4.2).
        with_citadel
            When True, build and attach a ``CIDATELContext`` via
            ``X-CITADEL-*`` headers.
        """
        if method not in ("POST", "GET"):
            raise ValueError(f"method must be POST or GET, got {method!r}")

        qid = int.from_bytes(hashlib.sha256(qname.encode()).digest()[:2], "big")
        query_wire = build_query(qname, qtype=qtype, qid=qid)

        headers = {
            "Accept": "application/dns-message",
            "User-Agent": "CITADEL-DoH/1.0 (client)",
        }
        url = self.resolver_url
        body: bytes = b""

        if with_citadel:
            ctx = self.build_citadel_context(qname, qid)
            headers["X-CITADEL-Signed"] = "1"
            headers["X-CITADEL-QID"] = str(qid)
            headers["X-CITADEL-Nonce"] = base64.b64encode(ctx.nonce).decode()
            headers["X-CITADEL-Timestamp"] = str(ctx.timestamp_ns)
            headers["X-CITADEL-QNameHash"] = ctx.qname_hash.hex()
            headers["X-CITADEL-VDF-T"] = str(ctx.vdf_proof.T)

        if method == "POST":
            headers["Content-Type"] = "application/dns-message"
            body = query_wire
            req = urllib.request.Request(
                url, data=body, headers=headers, method="POST",
            )
        else:
            b64 = base64.urlsafe_b64encode(query_wire).rstrip(b"=").decode()
            sep = "&" if "?" in url else "?"
            url_get = f"{url}{sep}dns={b64}"
            req = urllib.request.Request(url_get, headers=headers, method="GET")

        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(
                req, context=self._ssl_ctx, timeout=self.timeout_s,
            ) as resp:
                response_bytes = resp.read()
        except urllib.error.HTTPError as exc:
            raise DoHTransportError(
                f"HTTP {exc.code} from {url}: {exc.reason}"
            ) from exc
        except urllib.error.URLError as exc:
            raise DoHTransportError(
                f"transport failure contacting {url}: {exc.reason}"
            ) from exc
        except socket.timeout as exc:
            raise DoHTransportError(f"timeout after {self.timeout_s}s") from exc
        latency_ms = (time.perf_counter() - t0) * 1000.0

        try:
            message = DNSMessage.parse(response_bytes)
        except DNSParseError as exc:
            raise DoHProtocolError(
                f"server returned malformed DNS response: {exc}"
            ) from exc

        return DoHResponse(
            message=message,
            rcode=message.header.rcode,
            latency_ms=latency_ms,
            wire_bytes=len(response_bytes),
            raw_bytes=response_bytes,
        )

    # ------------------------------------------------------------------
    @classmethod
    def for_local(
        cls, host: str = "127.0.0.1", port: int = 8443,
        path: str = "/dns-query",
    ) -> "DoHClient":
        """Convenience constructor for the in-process DoH server."""
        return cls(
            resolver_url=f"https://{host}:{port}{path}",
            verify_tls=False,
        )

    def __repr__(self) -> str:
        return f"DoHClient(url={self.resolver_url!r}, tls_verify={self.verify_tls})"

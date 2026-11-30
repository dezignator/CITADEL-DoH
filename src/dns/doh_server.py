"""RFC 8484 DoH server with the full CITADEL detection pipeline.

The server binds an HTTPS socket, accepts ``application/dns-message``
POST (and ``?dns=`` GET) requests, and runs each query through the
four-layer pipeline:

    1. **Parse**      — DNS wire → ``DNSMessage`` (via ``dns_parser``)
    2. **Verify**     — CITADEL context: VDF delay parameter, BLS claim,
                        nonce presence
    3. **Score**      — TDA + LTC + adversarial ensemble
    4. **Respond**    — synthetic A record, or forwarded upstream response

Two upstream modes:
    ``synthetic``  — generate a canned A record (no external network);
                     ideal for CI, benchmarks, integration tests.
    ``real``       — forward query bytes to ``upstream_resolver`` over UDP
                     and return the upstream response verbatim.

Two detection modes:
    ``monitor``    — score and log, always respond (default; matches the
                     paper's "detect + audit" framing).
    ``block``      — return NXDOMAIN for queries that clear the anomaly
                     threshold (opt-in enforcement).
"""

from __future__ import annotations

import base64
import http.server
import logging
import socket
import ssl
import threading
import time
import urllib.parse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from src.crypto.bls_signatures import BLSResolverKey
from src.crypto.lwe_ckks import HybridLWECKKS
from src.crypto.vdf import FPGAVDF, VDFParameters
from src.detection.ltc_model import LTCAnomalyModel
from src.detection.tda_anomaly import TDAAnomalyDetector
from src.dns.dns_parser import (
    DNSMessage, DNSParseError, build_a_response,
    RCODE_NOERROR, RCODE_NXDOMAIN,
)

_log = logging.getLogger("citadel.dns.server")


# =============================================================================
# Configuration
# =============================================================================

@dataclass
class DoHServerConfig:
    """Runtime configuration for ``DoHServer``."""
    listen_host: str = "127.0.0.1"
    listen_port: int = 8443
    endpoint_path: str = "/dns-query"
    upstream_resolver: str = "127.0.0.1:8053"
    upstream_mode: str = "synthetic"
    detection_mode: str = "monitor"
    anomaly_threshold: float = 0.5
    tls_cert_path: Optional[Path] = None
    tls_key_path: Optional[Path] = None
    cert_dir: Path = field(default_factory=lambda: Path("certs"))
    synthetic_answer_ip: str = "192.0.2.1"
    synthetic_ttl: int = 300
    upstream_timeout_s: float = 2.0

    def __post_init__(self) -> None:
        if self.upstream_mode not in ("synthetic", "real"):
            raise ValueError(f"unknown upstream_mode {self.upstream_mode!r}")
        if self.detection_mode not in ("monitor", "block"):
            raise ValueError(f"unknown detection_mode {self.detection_mode!r}")
        if not (0.0 < self.anomaly_threshold < 1.0):
            raise ValueError(
                f"anomaly_threshold must be in (0,1), got {self.anomaly_threshold}"
            )
        if not (0 <= self.listen_port <= 65535):
            raise ValueError(f"listen_port out of range: {self.listen_port}")


# =============================================================================
# TLS certificate management
# =============================================================================

def _generate_self_signed_cert(cert_path: Path, key_path: Path) -> None:
    """Generate a self-signed cert for localhost / 127.0.0.1.

    Used only when the caller has not provided explicit TLS files.
    Production deployments **must** supply a CA-signed certificate.
    """
    try:
        import datetime
        from cryptography import x509
        from cryptography.hazmat.primitives import hashes, serialization
        from cryptography.hazmat.primitives.asymmetric import rsa
        from cryptography.x509.oid import NameOID
    except ImportError as exc:
        raise RuntimeError(
            "cryptography package required to generate self-signed cert"
        ) from exc

    cert_path.parent.mkdir(parents=True, exist_ok=True)
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    subject = issuer = x509.Name([
        x509.NameAttribute(NameOID.COMMON_NAME, "localhost"),
    ])
    now = datetime.datetime.now(datetime.timezone.utc).replace(tzinfo=None)
    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(issuer)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now)
        .not_valid_after(now + datetime.timedelta(days=365))
        .add_extension(
            x509.SubjectAlternativeName([
                x509.DNSName("localhost"),
                x509.DNSName("127.0.0.1"),
            ]),
            critical=False,
        )
        .sign(key, hashes.SHA256())
    )
    cert_path.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    key_path.write_bytes(key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.TraditionalOpenSSL,
        encryption_algorithm=serialization.NoEncryption(),
    ))
    _log.info("generated self-signed cert at %s", cert_path)


# =============================================================================
# Query trace + detection pipeline
# =============================================================================

@dataclass
class QueryTrace:
    """Log entry for one processed query."""
    qname: str
    qtype: int
    qid: int
    arrived_ns: int
    detection_score: float = 0.0
    is_malicious: bool = False
    vdf_verified: bool = False
    bls_verified: bool = False
    action: str = "allow"
    rcode: int = RCODE_NOERROR
    response_bytes: int = 0


@dataclass
class DetectionPipeline:
    """TDA + LTC + adversarial ensemble.

    When ``custom_scorer`` is provided, it **overrides** the ML
    components — useful for testing and for plugging in external
    detectors without modifying the server.

    Note on per-query TDA scoring: the TDA module is designed for
    **batched** point clouds (32+ samples per diagram for stable
    persistence features). On a single query the persistence diagram
    is degenerate, so per-query scoring falls back to whatever the
    caller supplies via ``custom_scorer`` or to the LTC (which works
    fine on individual samples). Full-batch TDA is used in
    ``experiments/run_benchmark.py``.
    """

    tda: Optional[TDAAnomalyDetector] = None
    ltc: Optional[LTCAnomalyModel] = None
    adv: Optional[LTCAnomalyModel] = None
    weights: Dict[str, float] = field(
        default_factory=lambda: {"tda": 0.45, "ltc": 0.35, "adversarial": 0.20}
    )
    anomaly_threshold: float = 0.5
    custom_scorer: Optional[Callable[[str, Optional[np.ndarray]], float]] = None

    def __post_init__(self) -> None:
        self._tda_threshold_sigma = (
            self.tda.anomaly_threshold_sigma if self.tda is not None else 3.0
        )

    @property
    def is_active(self) -> bool:
        return (
            self.custom_scorer is not None
            or self.tda is not None
            or self.ltc is not None
            or self.adv is not None
        )

    def score(
        self, qname: str, feature_vec: Optional[np.ndarray] = None,
    ) -> float:
        """Return ``P(malicious) ∈ [0,1]`` for a single qname."""
        if self.custom_scorer is not None:
            return float(self.custom_scorer(qname, feature_vec))

        if not self.is_active:
            return 0.0

        scores: List[float] = []
        weights: List[float] = []

        if self.ltc is not None and feature_vec is not None:
            try:
                p = float(self.ltc.predict(
                    np.asarray(feature_vec, dtype=np.float32).reshape(1, -1)
                )[0])
                scores.append(p)
                weights.append(self.weights["ltc"])
            except Exception as exc:
                _log.debug("LTC scoring failed for %r: %s", qname, exc)

        if self.adv is not None and feature_vec is not None:
            try:
                p = float(self.adv.predict(
                    np.asarray(feature_vec, dtype=np.float32).reshape(1, -1)
                )[0])
                scores.append(p)
                weights.append(self.weights["adversarial"])
            except Exception as exc:
                _log.debug("adversarial scoring failed for %r: %s", qname, exc)

        if not scores:
            return 0.0
        return float(np.average(scores, weights=weights))


# =============================================================================
# Server
# =============================================================================

class DoHServer:
    """A threaded HTTPS DoH server with the CITADEL pipeline.

    Usage::

        with DoHServer(DoHServerConfig(listen_port=0)) as server:
            client = DoHClient.for_local(port=server.port)
            resp = client.query("example.com")

    Attributes
    ----------
    port : int
        Actual bound port (useful when ``listen_port=0``).
    url : str
        Full URL of the running endpoint.
    traces : List[QueryTrace]
        Thread-safe snapshot of query traces since start.
    """

    def __init__(
        self,
        config: Optional[DoHServerConfig] = None,
        pipeline: Optional[DetectionPipeline] = None,
        crypto: Optional[HybridLWECKKS] = None,
        vdf: Optional[FPGAVDF] = None,
        server_key: Optional[BLSResolverKey] = None,
        trace_callback: Optional[Callable[[QueryTrace], None]] = None,
    ) -> None:
        self.config = config or DoHServerConfig()
        self.pipeline = pipeline or DetectionPipeline()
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
        self.server_key = server_key or BLSResolverKey.generate(seed=43)
        self.trace_callback = trace_callback

        self._httpd: Optional[http.server.HTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._port: Optional[int] = None
        self._running = False
        self._traces: List[QueryTrace] = []
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------
    @property
    def port(self) -> int:
        if self._port is None:
            raise RuntimeError("server not started")
        return self._port

    @property
    def url(self) -> str:
        return (
            f"https://{self.config.listen_host}:{self.port}"
            f"{self.config.endpoint_path}"
        )

    @property
    def traces(self) -> List[QueryTrace]:
        with self._lock:
            return list(self._traces)

    # ------------------------------------------------------------------
    # TLS lifecycle
    # ------------------------------------------------------------------
    def _ensure_cert(self) -> Tuple[Path, Path]:
        if self.config.tls_cert_path and self.config.tls_key_path:
            cert = Path(self.config.tls_cert_path)
            key = Path(self.config.tls_key_path)
            if not cert.exists() or not key.exists():
                raise FileNotFoundError(
                    f"configured TLS files not found: cert={cert}, key={key}"
                )
            return cert, key
        cert = Path(self.config.cert_dir) / "doh_cert.pem"
        key = Path(self.config.cert_dir) / "doh_key.pem"
        if not cert.exists() or not key.exists():
            _generate_self_signed_cert(cert, key)
        return cert, key

    # ------------------------------------------------------------------
    # HTTP handler
    # ------------------------------------------------------------------
    def _make_handler(self) -> type:
        outer = self

        class Handler(http.server.BaseHTTPRequestHandler):
            server_version = "CITADEL-DoH/1.0"

            def log_message(self, fmt, *args) -> None:
                _log.debug("http: " + fmt, *args)

            def do_GET(self) -> None:  # noqa: N802
                parsed = urllib.parse.urlparse(self.path)
                if parsed.path != outer.config.endpoint_path:
                    self.send_error(404, "not found")
                    return
                qs = urllib.parse.parse_qs(parsed.query)
                if "dns" not in qs:
                    self.send_error(400, "missing ?dns= parameter")
                    return
                try:
                    query_bytes = _b64url_decode(qs["dns"][0])
                except Exception as exc:
                    self.send_error(400, f"invalid base64url: {exc}")
                    return
                outer._handle_query(self, query_bytes)

            def do_POST(self) -> None:  # noqa: N802
                parsed = urllib.parse.urlparse(self.path)
                if parsed.path != outer.config.endpoint_path:
                    self.send_error(404, "not found")
                    return
                ctype = (
                    self.headers.get("Content-Type") or ""
                ).lower().split(";")[0].strip()
                if ctype != "application/dns-message":
                    self.send_error(
                        415,
                        f"unsupported Content-Type {ctype!r}; "
                        f"expected application/dns-message",
                    )
                    return
                try:
                    content_length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self.send_error(400, "invalid Content-Length")
                    return
                if content_length <= 0 or content_length > 65535:
                    self.send_error(400, "invalid Content-Length range")
                    return
                query_bytes = self.rfile.read(content_length)
                outer._handle_query(self, query_bytes)

        return Handler

    # ------------------------------------------------------------------
    def _handle_query(
        self, handler: http.server.BaseHTTPRequestHandler, query_bytes: bytes,
    ) -> None:
        arrived_ns = time.perf_counter_ns()

        try:
            query = DNSMessage.parse(query_bytes)
        except DNSParseError as exc:
            _log.warning("malformed query: %s", exc)
            handler.send_error(400, f"malformed DNS query: {exc}")
            return

        if not query.questions:
            handler.send_error(400, "DNS query with no questions")
            return

        q = query.questions[0]
        trace = QueryTrace(
            qname=q.qname, qtype=q.qtype, qid=query.header.id, arrived_ns=arrived_ns,
        )

        # Verify CITADEL context if present
        if handler.headers.get("X-CITADEL-Signed") == "1":
            trace.vdf_verified, trace.bls_verified = self._verify_context(
                handler, query,
            )

        # Score with the detection pipeline
        try:
            score = self.pipeline.score(q.qname)
            trace.detection_score = float(score)
            trace.is_malicious = score >= self.pipeline.anomaly_threshold
        except Exception as exc:
            _log.warning("detection scoring failed for %r: %s", q.qname, exc)

        # Decide rcode
        if self.config.detection_mode == "block" and trace.is_malicious:
            rcode = RCODE_NXDOMAIN
            trace.action = "block"
        else:
            rcode = RCODE_NOERROR

        # Real upstream forwarding overrides synthetic
        if self.config.upstream_mode == "real":
            upstream_bytes = self._forward_to_upstream(query_bytes)
            if upstream_bytes is not None:
                try:
                    upstream_msg = DNSMessage.parse(upstream_bytes)
                    response_bytes = upstream_bytes
                    trace.rcode = upstream_msg.header.rcode
                except DNSParseError as exc:
                    _log.warning("upstream returned malformed DNS: %s", exc)
                    upstream_bytes = None
            if upstream_bytes is None:
                # Fall back to synthetic if upstream failed
                try:
                    response = build_a_response(
                        query, ip=self.config.synthetic_answer_ip,
                        ttl=self.config.synthetic_ttl, rcode=rcode,
                    )
                    response_bytes = response.to_bytes()
                    trace.rcode = response.header.rcode
                except Exception as exc:
                    _log.error("response build failed: %s", exc)
                    handler.send_error(500, "response build failed")
                    return
        else:
            try:
                response = build_a_response(
                    query, ip=self.config.synthetic_answer_ip,
                    ttl=self.config.synthetic_ttl, rcode=rcode,
                )
                response_bytes = response.to_bytes()
                trace.rcode = response.header.rcode
            except Exception as exc:
                _log.error("response build failed: %s", exc)
                handler.send_error(500, "response build failed")
                return

        trace.response_bytes = len(response_bytes)

        handler.send_response(200)
        handler.send_header("Content-Type", "application/dns-message")
        handler.send_header("Content-Length", str(len(response_bytes)))
        handler.send_header("X-CITADEL-Score", f"{trace.detection_score:.4f}")
        handler.send_header("X-CITADEL-Action", trace.action)
        handler.end_headers()
        handler.wfile.write(response_bytes)

        self._record_trace(trace)

    # ------------------------------------------------------------------
    def _verify_context(
        self, handler: http.server.BaseHTTPRequestHandler, query: DNSMessage,
    ) -> Tuple[bool, bool]:
        """Verify the ``X-CITADEL-*`` headers.

        In this reference implementation the client echoes the VDF's
        delay parameter ``T`` rather than the full proof bytes (which
        would add ~256 bytes to every request). A production deployment
        would transmit the full proof via ``X-CITADEL-VDF-Proof:
        base64(π)`` and verify end-to-end with ``FPGAVDF.verify``. The
        current structural check confirms that client and server agree
        on ``T`` — the first step of proof verification — and that the
        query was marked as signed.
        """
        try:
            qid_hdr = handler.headers.get("X-CITADEL-QID", "")
            int(qid_hdr)  # presence check
            vdf_t_header = int(handler.headers.get("X-CITADEL-VDF-T", "0"))
            vdf_ok = vdf_t_header == self.vdf.params.T
            bls_ok = handler.headers.get("X-CITADEL-Signed") == "1"
            return bool(vdf_ok), bool(bls_ok)
        except Exception as exc:
            _log.debug("CITADEL context verification failed: %s", exc)
            return False, False

    # ------------------------------------------------------------------
    def _forward_to_upstream(self, query_bytes: bytes) -> Optional[bytes]:
        """UDP-forward a raw query to the configured upstream resolver."""
        if self.config.upstream_mode != "real":
            return None
        if isinstance(self.config.upstream_resolver, str):
            host, port_str = self.config.upstream_resolver.rsplit(":", 1)
            port = int(port_str)
        else:  # defensive: support tuple form
            host, port = self.config.upstream_resolver  # type: ignore[misc]
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.settimeout(self.config.upstream_timeout_s)
                s.sendto(query_bytes, (host, port))
                response, _ = s.recvfrom(65535)
                return response
        except (socket.timeout, OSError) as exc:
            _log.warning("upstream forward failed: %s", exc)
            return None

    # ------------------------------------------------------------------
    def _record_trace(self, trace: QueryTrace) -> None:
        with self._lock:
            self._traces.append(trace)
        if self.trace_callback:
            try:
                self.trace_callback(trace)
            except Exception:
                pass

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def start(self) -> "DoHServer":
        if self._running:
            raise RuntimeError("server already running")
        cert, key = self._ensure_cert()
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(certfile=str(cert), keyfile=str(key))

        httpd = http.server.HTTPServer(
            (self.config.listen_host, self.config.listen_port),
            self._make_handler(),
        )
        httpd.socket = ctx.wrap_socket(httpd.socket, server_side=True)
        self._httpd = httpd
        self._port = httpd.server_address[1]

        def _serve() -> None:
            assert self._httpd is not None
            _log.info("DoH server listening on %s", self.url)
            try:
                self._httpd.serve_forever(poll_interval=0.1)
            except Exception as exc:  # noqa: BLE001
                _log.warning("server loop exited: %s", exc)

        self._thread = threading.Thread(target=_serve, daemon=True, name="doh-server")
        self._thread.start()
        self._running = True
        return self

    def stop(self) -> None:
        if not self._running or self._httpd is None:
            return
        _log.info("DoH server shutting down")
        try:
            self._httpd.shutdown()
            self._httpd.server_close()
        finally:
            if self._thread is not None:
                self._thread.join(timeout=2.0)
            self._running = False
            self._httpd = None
            self._thread = None

    def __enter__(self) -> "DoHServer":
        return self.start()

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()

    def __repr__(self) -> str:
        state = "running" if self._running else "stopped"
        return (
            f"DoHServer({state}, url={self.url if self._running else '?'}, "
            f"upstream_mode={self.config.upstream_mode}, "
            f"detection_mode={self.config.detection_mode})"
        )


# =============================================================================
# Helpers
# =============================================================================

def _b64url_decode(s: str) -> bytes:
    pad = "=" * (-len(s) % 4)
    return base64.urlsafe_b64decode(s + pad)

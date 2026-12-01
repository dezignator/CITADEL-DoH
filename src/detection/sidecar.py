"""HTTP detection sidecar — exposes the Python detection pipeline to Go.

The Go resolver (Files 58–61) calls this sidecar over localhost HTTP.
The sidecar wraps the existing ``DetectionPipeline`` so the ML logic is
identical to what the Python DoH server uses — no duplicated detection
code across languages.

Wire protocol
-------------
``POST /detect`` with body::

    {
        "qname": "example.com",
        "features": [0.1, 0.2, ...]     # optional, 39-dim float vector
    }

Response (200 OK)::

    {
        "score": 0.042,
        "is_malicious": false,
        "backend": "tda+ltc+adversarial",
        "latency_ms": 0.83
    }

``GET /health`` returns ``{"status": "ok", "uptime_s": ...}``.

The server is deliberately stdlib-only (``http.server``) so the sidecar
has no dependencies beyond what the main package already imports. For
production at >5000 QPS, this sidecar should be replaced with a
gRPC/ASGI implementation — but for the resolver to work end-to-end in
the K8s deployment, stdlib is sufficient and eliminates a layer of
dependency risk.

Run standalone::

    python -m src.detection.sidecar --port 9090 --host 127.0.0.1

Or programmatically::

    from src.detection.sidecar import DetectionSidecar
    sidecar = DetectionSidecar(port=9090).start()
    ...
    sidecar.stop()
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from src import get_logger
from src.detection.ltc_model import LTCAnomalyModel
from src.detection.tda_anomaly import TDAAnomalyDetector
from src.detection.doh_server_pipeline import DetectionPipeline  # type: ignore[import]

_log = get_logger("detection.sidecar")


# =============================================================================
# Sidecar
# =============================================================================

class DetectionSidecar:
    """HTTP wrapper around ``DetectionPipeline``.

    Parameters
    ----------
    pipeline
        The detection pipeline. When ``None``, the sidecar builds a
        default pipeline from the checkpoints in ``checkpoints/``; if
        those don't exist, it falls back to a dummy scorer that returns
        0.0 (useful for wire-format testing of the Go resolver without
        trained ML artifacts).
    host, port
        Bind address. Production uses ``127.0.0.1:9090`` (pod-local).
    """

    def __init__(
        self,
        pipeline: Optional[Any] = None,
        host: str = "127.0.0.1",
        port: int = 9090,
    ) -> None:
        self.host = host
        self.port = int(port)
        if pipeline is None:
            pipeline = self._build_default_pipeline()
        self.pipeline = pipeline
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None
        self._start_ns = 0
        self._requests = 0
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    def _build_default_pipeline(self) -> Any:
        """Build a pipeline from checkpoints if available, else a dummy."""
        ckpt = Path("checkpoints/ltc.pt")
        baseline = Path("datasets/benign_baseline.npz")
        tda = None
        ltc = None
        if baseline.exists():
            tda = TDAAnomalyDetector(
                baseline_path=baseline, max_dim=2, anomaly_threshold_sigma=3.0,
            )
            _log.info("sidecar: loaded TDA baseline from %s", baseline)
        if ckpt.exists():
            try:
                ltc = LTCAnomalyModel.load(ckpt)
                _log.info("sidecar: loaded LTC from %s", ckpt)
            except Exception as exc:
                _log.warning("sidecar: LTC load failed (%s); using dummy", exc)

        if tda is None and ltc is None:
            _log.warning(
                "sidecar: no checkpoints found — using dummy scorer that "
                "returns 0.0. Detection semantics are NOT exercised; this "
                "is only adequate for wire-format tests of the Go resolver."
            )
            return _DummyPipeline()

        return DetectionPipeline(tda=tda, ltc=ltc, adv=None, anomaly_threshold=0.5)

    # ------------------------------------------------------------------
    def start(self) -> "DetectionSidecar":
        handler = self._make_handler()
        self._httpd = ThreadingHTTPServer((self.host, self.port), handler)
        # Update self.port to the OS-assigned port if we asked for 0
        self.port = self._httpd.server_address[1]
        self._start_ns = time.perf_counter_ns()

        def _serve() -> None:
            assert self._httpd is not None
            _log.info("detection sidecar listening on %s:%d", self.host, self.port)
            self._httpd.serve_forever(poll_interval=0.1)

        self._thread = threading.Thread(target=_serve, daemon=True, name="detector-sidecar")
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None

    # ------------------------------------------------------------------
    def _make_handler(self) -> type:
        outer = self

        class Handler(BaseHTTPRequestHandler):
            server_version = "CITADEL-DoH-Sidecar/1.0"

            def log_message(self, fmt, *args) -> None:
                _log.debug("sidecar http: " + fmt, *args)

            def do_GET(self) -> None:  # noqa: N802
                if self.path == "/health":
                    self._respond(200, {
                        "status": "ok",
                        "uptime_s": (time.perf_counter_ns() - outer._start_ns) / 1e9,
                    })
                else:
                    self.send_error(404, "not found")

            def do_POST(self) -> None:  # noqa: N802
                if self.path != "/detect":
                    self.send_error(404, "not found")
                    return
                try:
                    content_length = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    self.send_error(400, "invalid Content-Length")
                    return
                if content_length <= 0 or content_length > 65536:
                    self.send_error(400, "invalid Content-Length range")
                    return
                body = self.rfile.read(content_length)
                try:
                    payload = json.loads(body)
                except json.JSONDecodeError as exc:
                    self.send_error(400, f"invalid JSON: {exc}")
                    return

                qname = payload.get("qname")
                if not isinstance(qname, str) or not qname:
                    self.send_error(400, "missing or invalid qname")
                    return

                features: Optional[np.ndarray] = None
                if "features" in payload:
                    try:
                        features = np.asarray(payload["features"], dtype=np.float32)
                    except (TypeError, ValueError) as exc:
                        self.send_error(400, f"invalid features: {exc}")
                        return

                t0 = time.perf_counter()
                try:
                    score = float(outer.pipeline.score(qname, features))
                except Exception as exc:
                    _log.warning("detection error for %r: %s", qname, exc)
                    self._respond(500, {"error": str(exc)})
                    return
                latency_ms = (time.perf_counter() - t0) * 1000.0

                with outer._lock:
                    outer._requests += 1

                threshold = float(getattr(outer.pipeline, "anomaly_threshold", 0.5))
                self._respond(200, {
                    "score": score,
                    "is_malicious": score >= threshold,
                    "backend": type(outer.pipeline).__name__,
                    "latency_ms": latency_ms,
                })

            def _respond(self, code: int, payload: Dict[str, Any]) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        return Handler

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def request_count(self) -> int:
        with self._lock:
            return self._requests

    def __repr__(self) -> str:
        return f"DetectionSidecar(url={self.url!r})"


# =============================================================================
# Fallback when no checkpoints exist
# =============================================================================

class _DummyPipeline:
    """Minimal ``DetectionPipeline`` substitute for wire-format testing."""
    anomaly_threshold: float = 0.5
    weights: Dict[str, float] = {}

    def score(self, qname: str, features=None) -> float:
        # Simple heuristic so tests see variance: dictionary-ish names → 0
        return 0.0 if "example" in qname or len(qname) < 12 else 0.9


# =============================================================================
# CLI
# =============================================================================

def _parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="CITADEL-DoH detection sidecar")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=9090)
    p.add_argument("--verbose", action="store_true")
    return p.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    args = _parse_args(argv)
    if args.verbose:
        logging.basicConfig(level=logging.DEBUG)

    sidecar = DetectionSidecar(host=args.host, port=args.port)
    try:
        sidecar.start()
        print(f"detection sidecar listening on {sidecar.url}")
        print("press Ctrl-C to stop")
        while True:
            time.sleep(3600)
    except KeyboardInterrupt:
        print()
        _log.info("sidecar stopping")
    finally:
        sidecar.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())

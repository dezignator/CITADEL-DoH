"""Pytest suite for src/dns — wire format, client, server, end-to-end.

Run:
    pytest tests/test_dns.py -v --cov=src/dns --cov-report=term-missing

Coverage targets:
    * RFC 1035 wire-format parse/encode round-trip
    * Compression pointer handling + loop detection + jump budget
    * Query builders (A, AAAA, CNAME, MX, NS, PTR, SOA, TXT)
    * Resource record RDATA decoding (A, AAAA, TXT)
    * DoH client construction + CITADEL context generation
    * DoH server lifecycle (port assignment, start/stop)
    * End-to-end client → server → response (POST + GET)
    * Detection pipeline integration (custom scorer path)
    * Detection enforcement (block mode → NXDOMAIN)
    * Non-CITADEL requests handled transparently
"""

from __future__ import annotations

import hashlib
import socket

import numpy as np
import pytest

from src.dns.dns_parser import (
    DNSEncodeError,
    DNSHeader,
    DNSMessage,
    DNSParseError,
    DNSQuestion,
    DNSResourceRecord,
    QCLASS_IN,
    QTYPE_A,
    QTYPE_AAAA,
    QTYPE_CNAME,
    QTYPE_MX,
    QTYPE_NS,
    QTYPE_PTR,
    QTYPE_SOA,
    QTYPE_TXT,
    RCODE_NOERROR,
    RCODE_NXDOMAIN,
    build_a_response,
    build_query,
    decode_name,
    encode_name,
)
from src.dns.doh_client import (
    CIDATELContext,
    DoHClient,
    DoHProtocolError,
    DoHTransportError,
)
from src.dns.doh_server import (
    DetectionPipeline,
    DoHServer,
    DoHServerConfig,
    QueryTrace,
)


# ===========================================================================
# 1. Name encoding / decoding
# ===========================================================================
class TestNameEncoding:

    def test_simple_roundtrip(self):
        for name in ("example.com", "a.b.c.d.e", "localhost", "www.example.co.uk"):
            encoded = encode_name(name)
            decoded, consumed = decode_name(encoded, 0)
            assert decoded == name, f"roundtrip failed for {name!r}"
            assert consumed == len(encoded)

    def test_trailing_dot_stripped(self):
        assert encode_name("example.com.") == encode_name("example.com")

    def test_empty_name(self):
        encoded = encode_name("")
        assert encoded == b"\x00"
        decoded, consumed = decode_name(encoded, 0)
        assert decoded == ""
        assert consumed == 1

    def test_wire_format_exact(self):
        """Pin the exact wire bytes so accidental format changes break a test."""
        assert encode_name("example.com") == b"\x07example\x03com\x00"
        assert encode_name("a.b") == b"\x01a\x01b\x00"

    def test_label_too_long(self):
        with pytest.raises(DNSEncodeError):
            encode_name("a" * 64 + ".com")

    def test_compression_pointer(self):
        """A pointer back to a prior name must resolve correctly."""
        prefix = encode_name("example.com")
        www_label = b"\x03www"
        pointer = b"\xc0\x00"
        data = prefix + www_label + pointer
        decoded, consumed = decode_name(data, len(prefix))
        assert decoded == "www.example.com"
        assert consumed == len(www_label) + len(pointer)

    def test_compression_loop_detected(self):
        with pytest.raises(DNSParseError, match="loop"):
            decode_name(b"\xc0\x00", 0)

    def test_truncated_name(self):
        with pytest.raises(DNSParseError):
            decode_name(b"\x07abc", 0)  # claims 7 bytes but only 3 present

    def test_non_ascii_label(self):
        with pytest.raises(DNSEncodeError):
            encode_name("café.com")

    def test_invalid_label_length_bits(self):
        # 0x40 prefix → not a valid label length and not a pointer
        with pytest.raises(DNSParseError, match="invalid label length"):
            decode_name(b"\x40abc\x00", 0)


# ===========================================================================
# 2. Header
# ===========================================================================
class TestHeader:

    def test_roundtrip(self):
        h = DNSHeader(
            id=0x1234, qr=0, opcode=0, aa=0, tc=0, rd=1, ra=0,
            z=0, rcode=0, qdcount=1, ancount=2, nscount=3, arcount=4,
        )
        encoded = h.to_bytes()
        assert len(encoded) == 12
        decoded, consumed = DNSHeader.parse(encoded)
        assert consumed == 12
        assert decoded.id == 0x1234
        assert decoded.rd == 1
        assert decoded.qdcount == 1
        assert decoded.ancount == 2
        assert decoded.nscount == 3
        assert decoded.arcount == 4

    def test_qr_flag(self):
        h = DNSHeader(qr=1)
        decoded, _ = DNSHeader.parse(h.to_bytes())
        assert decoded.qr == 1

    def test_truncated_header(self):
        with pytest.raises(DNSParseError):
            DNSHeader.parse(b"\x00" * 11)

    def test_rcode_roundtrip(self):
        for rcode in (RCODE_NOERROR, RCODE_NXDOMAIN, 2, 5):
            h = DNSHeader(rcode=rcode)
            decoded, _ = DNSHeader.parse(h.to_bytes())
            assert decoded.rcode == rcode

    def test_flags_exact_wire(self):
        """Header with RD=1, QR=0 → flags bytes 0x01 0x00."""
        h = DNSHeader(id=0, qr=0, rd=1)
        encoded = h.to_bytes()
        # Bytes 2-3 of the header are the flags
        assert encoded[2:4] == b"\x01\x00"


# ===========================================================================
# 3. Question
# ===========================================================================
class TestQuestion:

    def test_roundtrip(self):
        q = DNSQuestion(qname="example.com", qtype=QTYPE_A, qclass=QCLASS_IN)
        encoded = q.to_bytes()
        decoded, consumed = DNSQuestion.parse(encoded, 0)
        assert consumed == len(encoded)
        assert decoded.qname == "example.com"
        assert decoded.qtype == QTYPE_A
        assert decoded.qclass == QCLASS_IN

    @pytest.mark.parametrize("qtype", [
        QTYPE_A, QTYPE_AAAA, QTYPE_CNAME, QTYPE_MX,
        QTYPE_NS, QTYPE_PTR, QTYPE_SOA, QTYPE_TXT,
    ])
    def test_all_common_qtypes(self, qtype):
        q = DNSQuestion(qname="example.com", qtype=qtype)
        decoded, _ = DNSQuestion.parse(q.to_bytes(), 0)
        assert decoded.qtype == qtype


# ===========================================================================
# 4. Resource record
# ===========================================================================
class TestResourceRecord:

    def test_a_record_roundtrip(self):
        rr = DNSResourceRecord(
            name="example.com", rtype=QTYPE_A, rclass=QCLASS_IN,
            ttl=300, rdata=bytes([192, 0, 2, 1]),
        )
        encoded = rr.to_bytes()
        decoded, consumed = DNSResourceRecord.parse(encoded, 0)
        assert consumed == len(encoded)
        assert decoded.name == "example.com"
        assert decoded.rtype == QTYPE_A
        assert decoded.ttl == 300
        assert decoded.parse_a_record() == "192.0.2.1"

    def test_aaaa_record(self):
        # ::1 = 15 zero bytes + 1
        rdata = b"\x00" * 15 + b"\x01"
        rr = DNSResourceRecord(
            name="example.com", rtype=QTYPE_AAAA, rclass=QCLASS_IN,
            ttl=300, rdata=rdata,
        )
        decoded, _ = DNSResourceRecord.parse(rr.to_bytes(), 0)
        assert decoded.parse_aaaa_record() == "0000:0000:0000:0000:0000:0000:0000:0001"

    def test_txt_record(self):
        rdata = b"\x05hello\x05world"
        rr = DNSResourceRecord(
            name="example.com", rtype=QTYPE_TXT, rclass=QCLASS_IN,
            ttl=60, rdata=rdata,
        )
        decoded, _ = DNSResourceRecord.parse(rr.to_bytes(), 0)
        assert decoded.parse_txt_record() == ["hello", "world"]

    def test_invalid_a_record(self):
        rr = DNSResourceRecord(
            name="x", rtype=QTYPE_A, rclass=QCLASS_IN, ttl=60, rdata=b"\x01",
        )
        with pytest.raises(DNSParseError):
            rr.parse_a_record()

    def test_wrong_record_type_raises(self):
        rr = DNSResourceRecord(
            name="x", rtype=QTYPE_AAAA, rclass=QCLASS_IN,
            ttl=60, rdata=b"\x00" * 16,
        )
        with pytest.raises(DNSParseError):
            rr.parse_a_record()


# ===========================================================================
# 5. Full message round-trip
# ===========================================================================
class TestMessage:

    def test_query_roundtrip(self):
        wire = build_query("example.com", qtype=QTYPE_A, qid=0x1234)
        msg = DNSMessage.parse(wire)
        assert msg.header.id == 0x1234
        assert msg.header.qdcount == 1
        assert len(msg.questions) == 1
        assert msg.questions[0].qname == "example.com"
        assert msg.questions[0].qtype == QTYPE_A

    def test_response_roundtrip(self):
        wire_q = build_query("example.com", qtype=QTYPE_A, qid=0x5678)
        query = DNSMessage.parse(wire_q)
        response = build_a_response(query, ip="203.0.113.42", ttl=600)
        wire_r = response.to_bytes()
        parsed = DNSMessage.parse(wire_r)
        assert parsed.header.id == 0x5678
        assert parsed.header.qr == 1
        assert len(parsed.answers) == 1
        assert parsed.answers[0].parse_a_record() == "203.0.113.42"
        assert parsed.answers[0].ttl == 600

    def test_nxdomain_response(self):
        wire_q = build_query("doesnotexist.example", qtype=QTYPE_A)
        query = DNSMessage.parse(wire_q)
        response = build_a_response(query, rcode=RCODE_NXDOMAIN)
        assert response.header.rcode == RCODE_NXDOMAIN
        assert len(response.answers) == 0

    def test_empty_question_message(self):
        header = DNSHeader(id=0, qdcount=0)
        msg = DNSMessage(header=header)
        parsed = DNSMessage.parse(msg.to_bytes())
        assert len(parsed.questions) == 0
        assert parsed.qname is None

    def test_trailing_bytes_still_parse(self):
        wire = build_query("example.com", qid=1) + b"\xff\xff"
        msg = DNSMessage.parse(wire)
        assert msg.header.id == 1

    def test_truncated_message(self):
        wire = build_query("example.com", qid=1)
        with pytest.raises(DNSParseError):
            DNSMessage.parse(wire[:10])

    def test_wrong_answer_count_truncation(self):
        """Header claims 1 answer but body has none → parse must fail."""
        wire = build_query("x.com", qid=1)
        # Manually bump ancount from 0 to 1 in the header
        wire_bytes = bytearray(wire)
        wire_bytes[6:8] = b"\x00\x01"  # ancount = 1
        with pytest.raises(DNSParseError):
            DNSMessage.parse(bytes(wire_bytes))


# ===========================================================================
# 6. Client construction
# ===========================================================================
class TestClient:

    def test_construction(self):
        client = DoHClient.for_local()
        assert "127.0.0.1" in client.resolver_url
        assert client.verify_tls is False

    def test_default_client_has_tls_verify(self):
        client = DoHClient()
        assert client.verify_tls is True

    def test_build_citadel_context(self):
        client = DoHClient.for_local()
        ctx = client.build_citadel_context("example.com", qid=0x1234)
        assert isinstance(ctx, CIDATELContext)
        assert len(ctx.nonce) == 16
        assert ctx.qname_hash == hashlib.sha256(b"example.com").digest()
        # Ciphertext round-trips through the hybrid scheme
        dec = client.crypto.decrypt_query(ctx.ciphertext)
        assert dec.qname == "example.com"

    def test_query_transport_error(self):
        client = DoHClient(
            resolver_url="https://127.0.0.1:1/dns-query",
            verify_tls=False, timeout_s=0.5,
        )
        with pytest.raises(DoHTransportError):
            client.query("example.com")

    def test_invalid_method(self):
        client = DoHClient.for_local()
        with pytest.raises(ValueError):
            client.query("example.com", method="PUT")


# ===========================================================================
# 7. Server lifecycle
# ===========================================================================
class TestServer:

    def test_construction(self):
        server = DoHServer(config=DoHServerConfig(listen_port=0))
        assert server._running is False
        with pytest.raises(RuntimeError):
            _ = server.port

    def test_start_stop(self, tmp_path):
        cfg = DoHServerConfig(listen_port=0, cert_dir=tmp_path / "certs")
        server = DoHServer(config=cfg)
        server.start()
        try:
            assert server._running is True
            assert server.port > 0
            assert "127.0.0.1" in server.url
        finally:
            server.stop()
        assert server._running is False

    def test_context_manager(self, tmp_path):
        cfg = DoHServerConfig(listen_port=0, cert_dir=tmp_path / "certs")
        with DoHServer(config=cfg) as server:
            assert server._running
            assert server.port > 0

    def test_invalid_config(self):
        with pytest.raises(ValueError):
            DoHServerConfig(upstream_mode="bogus")
        with pytest.raises(ValueError):
            DoHServerConfig(detection_mode="bogus")
        with pytest.raises(ValueError):
            DoHServerConfig(anomaly_threshold=1.5)
        with pytest.raises(ValueError):
            DoHServerConfig(listen_port=99999)


# ===========================================================================
# 8. End-to-end client → server
# ===========================================================================
class TestEndToEnd:

    @pytest.fixture
    def running_server(self, tmp_path):
        def scorer(qname, features):
            return 0.95 if "malicious" in qname else 0.05

        pipeline = DetectionPipeline(custom_scorer=scorer, anomaly_threshold=0.5)
        cfg = DoHServerConfig(
            listen_port=0,
            cert_dir=tmp_path / "certs",
            synthetic_answer_ip="198.51.100.42",
            synthetic_ttl=42,
        )
        server = DoHServer(config=cfg, pipeline=pipeline).start()
        yield server
        server.stop()

    def test_post_query(self, running_server):
        client = DoHClient(
            resolver_url=running_server.url, verify_tls=False, timeout_s=5.0,
        )
        response = client.query("example.com", qtype=QTYPE_A, method="POST")
        assert response.rcode == RCODE_NOERROR
        assert len(response.message.answers) == 1
        assert response.message.answers[0].parse_a_record() == "198.51.100.42"
        assert response.message.answers[0].ttl == 42
        assert response.latency_ms > 0

    def test_get_query(self, running_server):
        client = DoHClient(
            resolver_url=running_server.url, verify_tls=False, timeout_s=5.0,
        )
        response = client.query("example.org", qtype=QTYPE_A, method="GET")
        assert response.rcode == RCODE_NOERROR
        assert len(response.message.answers) == 1

    def test_citadel_headers_flow(self, running_server):
        client = DoHClient(
            resolver_url=running_server.url, verify_tls=False, timeout_s=5.0,
        )
        response = client.query("example.net", with_citadel=True)
        assert response.rcode == RCODE_NOERROR
        traces = running_server.traces
        assert len(traces) >= 1
        last = traces[-1]
        assert last.qname == "example.net"
        assert last.vdf_verified is True
        assert last.bls_verified is True

    def test_query_without_citadel(self, running_server):
        """Non-CITADEL requests must still work — backward compatibility."""
        client = DoHClient(
            resolver_url=running_server.url, verify_tls=False, timeout_s=5.0,
        )
        response = client.query("plain.example", with_citadel=False)
        assert response.rcode == RCODE_NOERROR
        last = running_server.traces[-1]
        assert last.vdf_verified is False
        assert last.bls_verified is False

    def test_multiple_queries_logged(self, running_server):
        client = DoHClient(
            resolver_url=running_server.url, verify_tls=False, timeout_s=5.0,
        )
        for name in ("a.example.com", "b.example.com", "c.example.com"):
            client.query(name)
        qnames = [t.qname for t in running_server.traces]
        assert "a.example.com" in qnames
        assert "b.example.com" in qnames
        assert "c.example.com" in qnames

    def test_detection_scores_recorded(self, running_server):
        client = DoHClient(
            resolver_url=running_server.url, verify_tls=False, timeout_s=5.0,
        )
        client.query("good.example.com")
        client.query("malicious.biz")
        traces = running_server.traces
        assert len(traces) == 2
        assert traces[0].detection_score < 0.5
        assert traces[1].detection_score > 0.5


# ===========================================================================
# 9. Block-mode enforcement
# ===========================================================================
class TestBlockMode:

    def test_block_mode_returns_nxdomain_for_malicious(self, tmp_path):
        def scorer(qname, features):
            return 0.95  # everything flagged malicious

        pipeline = DetectionPipeline(custom_scorer=scorer, anomaly_threshold=0.5)
        cfg = DoHServerConfig(
            listen_port=0,
            cert_dir=tmp_path / "certs",
            detection_mode="block",
        )
        with DoHServer(config=cfg, pipeline=pipeline) as server:
            client = DoHClient(
                resolver_url=server.url, verify_tls=False, timeout_s=5.0,
            )
            response = client.query("blocked.example")
            assert response.rcode == RCODE_NXDOMAIN
            assert len(response.message.answers) == 0
            last = server.traces[-1]
            assert last.action == "block"
            assert last.is_malicious is True

    def test_monitor_mode_always_responds(self, tmp_path):
        def scorer(qname, features):
            return 0.95

        pipeline = DetectionPipeline(custom_scorer=scorer, anomaly_threshold=0.5)
        cfg = DoHServerConfig(
            listen_port=0,
            cert_dir=tmp_path / "certs",
            detection_mode="monitor",  # default
        )
        with DoHServer(config=cfg, pipeline=pipeline) as server:
            client = DoHClient(
                resolver_url=server.url, verify_tls=False, timeout_s=5.0,
            )
            response = client.query("flagged.example")
            # Monitor mode: still returns NOERROR with an answer
            assert response.rcode == RCODE_NOERROR
            assert len(response.message.answers) == 1
            last = server.traces[-1]
            assert last.action == "allow"
            assert last.is_malicious is True


# ===========================================================================
# 10. Detection pipeline unit tests
# ===========================================================================
class TestDetectionPipeline:

    def test_inactive_pipeline_returns_zero(self):
        pipe = DetectionPipeline()
        assert pipe.is_active is False
        assert pipe.score("example.com") == 0.0

    def test_custom_scorer_overrides(self):
        def scorer(qname, features):
            return 0.9 if "dga" in qname else 0.1

        pipe = DetectionPipeline(custom_scorer=scorer, anomaly_threshold=0.5)
        assert pipe.is_active
        assert pipe.score("dga.biz") > 0.5
        assert pipe.score("shop.example.com") < 0.5

    def test_scorer_receives_features(self):
        captured = {}

        def scorer(qname, features):
            captured["qname"] = qname
            captured["features"] = features
            return 0.5

        pipe = DetectionPipeline(custom_scorer=scorer)
        feat = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        pipe.score("x.com", feat)
        assert captured["qname"] == "x.com"
        assert captured["features"] is feat

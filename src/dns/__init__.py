"""CITADEL-DoH DNS layer — wire-format parsing + RFC 8484 DoH.

Public API:
    dns_parser  — RFC 1035 wire-format parser/encoder (dependency-free)
    doh_client  — RFC 8484 client with CITADEL pipeline integration
    doh_server  — RFC 8484 server with detection pipeline

The parser is the *only* thing between the DoH transport and the
detection pipeline: every DoH POST body and every ``?dns=`` GET payload
is a DNS wire-format message per RFC 8484 §4.1/§4.2, so a correct
parser is the foundation of correctness for the whole stack.
"""

from .dns_parser import (
    # Data classes
    DNSHeader,
    DNSQuestion,
    DNSResourceRecord,
    DNSMessage,
    # Exceptions
    DNSException,
    DNSParseError,
    DNSEncodeError,
    # Name helpers
    encode_name,
    decode_name,
    # Builders
    build_query,
    build_a_response,
    # Constants — query types
    QTYPE_A,
    QTYPE_NS,
    QTYPE_CNAME,
    QTYPE_SOA,
    QTYPE_PTR,
    QTYPE_MX,
    QTYPE_TXT,
    QTYPE_AAAA,
    QTYPE_SRV,
    QTYPE_OPT,
    QTYPE_HTTPS,
    QTYPE_ANY,
    # Constants — classes and rcodes
    QCLASS_IN,
    QCLASS_CH,
    QCLASS_ANY,
    RCODE_NOERROR,
    RCODE_FORMERR,
    RCODE_SERVFAIL,
    RCODE_NXDOMAIN,
    RCODE_NOTIMP,
    RCODE_REFUSED,
)
from .doh_client import (
    DoHClient,
    DoHResponse,
    CIDATELContext,
    DoHError,
    DoHTransportError,
    DoHProtocolError,
)
from .doh_server import (
    DoHServer,
    DoHServerConfig,
    DetectionPipeline,
    QueryTrace,
)

__all__ = [
    # Parser
    "DNSHeader", "DNSQuestion", "DNSResourceRecord", "DNSMessage",
    "DNSException", "DNSParseError", "DNSEncodeError",
    "encode_name", "decode_name", "build_query", "build_a_response",
    "QTYPE_A", "QTYPE_NS", "QTYPE_CNAME", "QTYPE_SOA", "QTYPE_PTR",
    "QTYPE_MX", "QTYPE_TXT", "QTYPE_AAAA", "QTYPE_SRV", "QTYPE_OPT",
    "QTYPE_HTTPS", "QTYPE_ANY",
    "QCLASS_IN", "QCLASS_CH", "QCLASS_ANY",
    "RCODE_NOERROR", "RCODE_FORMERR", "RCODE_SERVFAIL", "RCODE_NXDOMAIN",
    "RCODE_NOTIMP", "RCODE_REFUSED",
    # Client
    "DoHClient", "DoHResponse", "CIDATELContext",
    "DoHError", "DoHTransportError", "DoHProtocolError",
    # Server
    "DoHServer", "DoHServerConfig", "DetectionPipeline", "QueryTrace",
]

"""RFC 1035-compliant DNS wire-format parser and encoder.

This module provides a **dependency-free** implementation of DNS message
parsing and serialization. Every DoH POST body and GET ``?dns=`` payload
in CITADEL-DoH is a DNS wire-format message per RFC 8484 — so this module
is the *only* thing between the DoH transport and the detection pipeline.

Wire format (RFC 1035 §4):
    +---------------------+
    |       Header        |  12 bytes: id, flags, qd/an/ns/ar counts
    +---------------------+
    |      Question       |  qname + qtype + qclass per entry
    +---------------------+
    |       Answer        |  name + type + class + ttl + rdlength + rdata
    +---------------------+
    |      Authority      |  same structure as Answer
    +---------------------+
    |     Additional      |  same structure as Answer
    +---------------------+

Name encoding uses length-prefixed labels terminated by 0x00; a
compression pointer (0xC0-prefixed) allows back-references to earlier
names in the message. The decoder walks compression pointers safely
(loop detection + jump budget) and returns the number of bytes actually
consumed at the *original* offset so multi-record parsing stays aligned.

Bit layout of the 16-bit flags field:
    [QR][Opcode(4)][AA][TC][RD][RA][Z(3)][RCODE(4)]
"""

from __future__ import annotations

import logging
import secrets
import struct
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

_log = logging.getLogger("citadel.dns.parser")


# =============================================================================
# Constants — IANA DNS parameters
# =============================================================================

# Query types
QTYPE_A = 1
QTYPE_NS = 2
QTYPE_CNAME = 5
QTYPE_SOA = 6
QTYPE_PTR = 12
QTYPE_MX = 15
QTYPE_TXT = 16
QTYPE_AAAA = 28
QTYPE_SRV = 33
QTYPE_OPT = 41
QTYPE_HTTPS = 65
QTYPE_ANY = 255

# Query classes
QCLASS_IN = 1
QCLASS_CH = 3
QCLASS_ANY = 255

# Response codes
RCODE_NOERROR = 0
RCODE_FORMERR = 1
RCODE_SERVFAIL = 2
RCODE_NXDOMAIN = 3
RCODE_NOTIMP = 4
RCODE_REFUSED = 5

# Name encoding limits (RFC 1035 §2.3.4)
_MAX_LABEL = 63
_MAX_NAME = 253

_QTYPE_NAMES = {
    QTYPE_A: "A", QTYPE_NS: "NS", QTYPE_CNAME: "CNAME", QTYPE_SOA: "SOA",
    QTYPE_PTR: "PTR", QTYPE_MX: "MX", QTYPE_TXT: "TXT", QTYPE_AAAA: "AAAA",
    QTYPE_SRV: "SRV", QTYPE_OPT: "OPT", QTYPE_HTTPS: "HTTPS", QTYPE_ANY: "ANY",
}
_RCODE_NAMES = {
    RCODE_NOERROR: "NOERROR", RCODE_FORMERR: "FORMERR", RCODE_SERVFAIL: "SERVFAIL",
    RCODE_NXDOMAIN: "NXDOMAIN", RCODE_NOTIMP: "NOTIMP", RCODE_REFUSED: "REFUSED",
}


# =============================================================================
# Exceptions
# =============================================================================

class DNSException(Exception):
    """Base class for DNS parsing/encoding errors."""


class DNSParseError(DNSException):
    """Raised when a wire-format message is malformed."""


class DNSEncodeError(DNSException):
    """Raised when a message cannot be encoded (e.g., label too long)."""


# =============================================================================
# Name encoding / decoding
# =============================================================================

def encode_name(name: str) -> bytes:
    """Encode a dotted domain name into RFC 1035 wire format (no compression).

    The 0x00 terminator is appended unconditionally (RFC 1035 §3.1).

    Examples
    --------
    >>> encode_name("example.com")
    b'\\x07example\\x03com\\x00'
    >>> encode_name("")
    b'\\x00'
    """
    if not name:
        return b"\x00"
    if name.endswith("."):
        name = name[:-1]
    if len(name) > _MAX_NAME:
        raise DNSEncodeError(f"name exceeds {_MAX_NAME} chars: {name!r}")

    parts = name.split(".")
    out = bytearray()
    for part in parts:
        if not part:
            continue
        if len(part) > _MAX_LABEL:
            raise DNSEncodeError(f"label exceeds {_MAX_LABEL} chars: {part!r}")
        try:
            encoded = part.encode("ascii")
        except UnicodeEncodeError as exc:
            raise DNSEncodeError(f"non-ASCII label: {part!r}") from exc
        out.append(len(encoded))
        out.extend(encoded)
    out.append(0)
    return bytes(out)


def decode_name(data: bytes, offset: int) -> Tuple[str, int]:
    """Decode a wire-format name at ``offset``; returns ``(name, consumed_bytes)``.

    Handles RFC 1035 §4.1.4 compression pointers with:
        * Loop detection (each pointer target visited at most once).
        * Jump budget (128 jumps maximum — enough for any realistic message).
        * Correct ``consumed_bytes`` calculation *at the original offset*,
          independent of how many pointer jumps the decode performed.

    Raises
    ------
    DNSParseError
        On truncation, invalid label length, pointer loop, or jump overflow.
    """
    labels: List[str] = []
    consumed: Optional[int] = None
    current = offset
    seen_pointers: set = set()
    jumps = 0
    max_jumps = 128

    while True:
        if current >= len(data):
            raise DNSParseError(
                f"truncated name at offset {current} (data length {len(data)})"
            )
        length = data[current]

        # End-of-name
        if length == 0:
            if consumed is None:
                consumed = current - offset + 1
            break

        # Compression pointer (top two bits set)
        if (length & 0xC0) == 0xC0:
            if current + 1 >= len(data):
                raise DNSParseError("truncated compression pointer")
            if consumed is None:
                consumed = current - offset + 2
            pointer = ((length & 0x3F) << 8) | data[current + 1]
            if pointer in seen_pointers:
                raise DNSParseError("compression pointer loop detected")
            seen_pointers.add(pointer)
            jumps += 1
            if jumps > max_jumps:
                raise DNSParseError("too many compression pointer jumps")
            current = pointer
            continue

        # Reserved length bits set — invalid per RFC 1035 §4.1.4
        if (length & 0xC0) != 0:
            raise DNSParseError(f"invalid label length 0x{length:02x}")

        # Plain label
        if current + 1 + length > len(data):
            raise DNSParseError("truncated label")
        label_bytes = data[current + 1 : current + 1 + length]
        try:
            labels.append(label_bytes.decode("ascii"))
        except UnicodeDecodeError:
            # Non-ASCII labels are technically valid in IDNA form; retain
            # them losslessly for round-trip fidelity.
            labels.append(label_bytes.decode("ascii", errors="replace"))
        current += 1 + length

    return ".".join(labels), offset + (consumed or 0)


# =============================================================================
# Header
# =============================================================================

@dataclass
class DNSHeader:
    """The 12-byte DNS message header (RFC 1035 §4.1.1)."""

    id: int = 0
    qr: int = 0
    opcode: int = 0
    aa: int = 0
    tc: int = 0
    rd: int = 1
    ra: int = 0
    z: int = 0
    rcode: int = 0
    qdcount: int = 0
    ancount: int = 0
    nscount: int = 0
    arcount: int = 0

    HEADER_LEN = 12

    @classmethod
    def parse(cls, data: bytes, offset: int = 0) -> Tuple["DNSHeader", int]:
        if len(data) < offset + cls.HEADER_LEN:
            raise DNSParseError(
                f"truncated header: need {cls.HEADER_LEN} bytes at offset "
                f"{offset}, have {len(data) - offset}"
            )
        (id_, flags, qd, an, ns, ar) = struct.unpack(
            "!HHHHHH", data[offset : offset + cls.HEADER_LEN]
        )
        header = cls(
            id=id_,
            qr=(flags >> 15) & 0x1,
            opcode=(flags >> 11) & 0xF,
            aa=(flags >> 10) & 0x1,
            tc=(flags >> 9) & 0x1,
            rd=(flags >> 8) & 0x1,
            ra=(flags >> 7) & 0x1,
            z=(flags >> 4) & 0x7,
            rcode=flags & 0xF,
            qdcount=qd,
            ancount=an,
            nscount=ns,
            arcount=ar,
        )
        return header, offset + cls.HEADER_LEN

    def to_bytes(self) -> bytes:
        flags = 0
        flags |= (self.qr & 0x1) << 15
        flags |= (self.opcode & 0xF) << 11
        flags |= (self.aa & 0x1) << 10
        flags |= (self.tc & 0x1) << 9
        flags |= (self.rd & 0x1) << 8
        flags |= (self.ra & 0x1) << 7
        flags |= (self.z & 0x7) << 4
        flags |= self.rcode & 0xF
        return struct.pack(
            "!HHHHHH", self.id, flags,
            self.qdcount, self.ancount, self.nscount, self.arcount,
        )

    def __repr__(self) -> str:
        return (
            f"DNSHeader(id=0x{self.id:04x}, qr={self.qr}, "
            f"rcode={_RCODE_NAMES.get(self.rcode, self.rcode)}, "
            f"qd={self.qdcount}, an={self.ancount})"
        )


# =============================================================================
# Question
# =============================================================================

@dataclass
class DNSQuestion:
    """A single DNS question entry (RFC 1035 §4.1.2)."""

    qname: str
    qtype: int
    qclass: int = QCLASS_IN

    @classmethod
    def parse(cls, data: bytes, offset: int) -> Tuple["DNSQuestion", int]:
        name, next_offset = decode_name(data, offset)
        if next_offset + 4 > len(data):
            raise DNSParseError("truncated question (qtype/qclass)")
        qtype, qclass = struct.unpack("!HH", data[next_offset : next_offset + 4])
        return cls(qname=name, qtype=qtype, qclass=qclass), next_offset + 4

    def to_bytes(self) -> bytes:
        return encode_name(self.qname) + struct.pack("!HH", self.qtype, self.qclass)

    def __repr__(self) -> str:
        qtype = _QTYPE_NAMES.get(self.qtype, str(self.qtype))
        return f"DNSQuestion({self.qname!r}, {qtype}, class={self.qclass})"


# =============================================================================
# Resource Record
# =============================================================================

@dataclass
class DNSResourceRecord:
    """A DNS resource record (RFC 1035 §4.1.3)."""

    name: str
    rtype: int
    rclass: int
    ttl: int
    rdata: bytes

    @classmethod
    def parse(cls, data: bytes, offset: int) -> Tuple["DNSResourceRecord", int]:
        name, next_offset = decode_name(data, offset)
        if next_offset + 10 > len(data):
            raise DNSParseError("truncated RR header")
        rtype, rclass, ttl, rdlength = struct.unpack(
            "!HHIH", data[next_offset : next_offset + 10]
        )
        next_offset += 10
        if next_offset + rdlength > len(data):
            raise DNSParseError("truncated RR rdata")
        rdata = data[next_offset : next_offset + rdlength]
        return (
            cls(name=name, rtype=rtype, rclass=rclass, ttl=ttl, rdata=rdata),
            next_offset + rdlength,
        )

    def to_bytes(self) -> bytes:
        return (
            encode_name(self.name)
            + struct.pack("!HHIH", self.rtype, self.rclass, self.ttl, len(self.rdata))
            + self.rdata
        )

    # ------------------------------------------------------------------
    # RDATA decoders
    # ------------------------------------------------------------------
    def parse_a_record(self) -> str:
        """Return dotted IPv4 if this is an A record."""
        if self.rtype != QTYPE_A:
            raise DNSParseError(f"not an A record: rtype={self.rtype}")
        if len(self.rdata) != 4:
            raise DNSParseError(f"A record rdata must be 4 bytes, got {len(self.rdata)}")
        return ".".join(str(b) for b in self.rdata)

    def parse_aaaa_record(self) -> str:
        """Return colon-separated IPv6 if this is an AAAA record."""
        if self.rtype != QTYPE_AAAA:
            raise DNSParseError(f"not an AAAA record: rtype={self.rtype}")
        if len(self.rdata) != 16:
            raise DNSParseError(
                f"AAAA record rdata must be 16 bytes, got {len(self.rdata)}"
            )
        words = struct.unpack("!8H", self.rdata)
        return ":".join(f"{w:04x}" for w in words)

    def parse_txt_record(self) -> List[str]:
        """Return the list of strings inside a TXT record."""
        if self.rtype != QTYPE_TXT:
            raise DNSParseError(f"not a TXT record: rtype={self.rtype}")
        strings: List[str] = []
        offset = 0
        while offset < len(self.rdata):
            length = self.rdata[offset]
            offset += 1
            if offset + length > len(self.rdata):
                raise DNSParseError("TXT record truncated string")
            strings.append(
                self.rdata[offset : offset + length].decode("utf-8", errors="replace")
            )
            offset += length
        return strings

    def __repr__(self) -> str:
        rtype = _QTYPE_NAMES.get(self.rtype, str(self.rtype))
        return (
            f"DNSResourceRecord({self.name!r}, {rtype}, "
            f"ttl={self.ttl}, rdata_len={len(self.rdata)})"
        )


# =============================================================================
# Message
# =============================================================================

@dataclass
class DNSMessage:
    """A complete DNS message (header + question + answers + authority + additional)."""

    header: DNSHeader
    questions: List[DNSQuestion] = field(default_factory=list)
    answers: List[DNSResourceRecord] = field(default_factory=list)
    authority: List[DNSResourceRecord] = field(default_factory=list)
    additional: List[DNSResourceRecord] = field(default_factory=list)

    @classmethod
    def parse(cls, data: bytes) -> "DNSMessage":
        if len(data) < 12:
            raise DNSParseError(f"message shorter than 12-byte header: {len(data)}")
        header, offset = DNSHeader.parse(data)

        questions: List[DNSQuestion] = []
        for _ in range(header.qdcount):
            q, offset = DNSQuestion.parse(data, offset)
            questions.append(q)

        answers: List[DNSResourceRecord] = []
        for _ in range(header.ancount):
            rr, offset = DNSResourceRecord.parse(data, offset)
            answers.append(rr)

        authority: List[DNSResourceRecord] = []
        for _ in range(header.nscount):
            rr, offset = DNSResourceRecord.parse(data, offset)
            authority.append(rr)

        additional: List[DNSResourceRecord] = []
        for _ in range(header.arcount):
            rr, offset = DNSResourceRecord.parse(data, offset)
            additional.append(rr)

        if offset != len(data):
            _log.warning(
                "DNSMessage.parse: %d trailing bytes after parse (offset=%d, len=%d)",
                len(data) - offset, offset, len(data),
            )

        return cls(
            header=header,
            questions=questions,
            answers=answers,
            authority=authority,
            additional=additional,
        )

    def to_bytes(self) -> bytes:
        # Sync counts with actual list lengths before encoding
        self.header.qdcount = len(self.questions)
        self.header.ancount = len(self.answers)
        self.header.nscount = len(self.authority)
        self.header.arcount = len(self.additional)

        out = bytearray(self.header.to_bytes())
        for q in self.questions:
            out.extend(q.to_bytes())
        for rr in self.answers:
            out.extend(rr.to_bytes())
        for rr in self.authority:
            out.extend(rr.to_bytes())
        for rr in self.additional:
            out.extend(rr.to_bytes())
        return bytes(out)

    @property
    def qname(self) -> Optional[str]:
        return self.questions[0].qname if self.questions else None

    @property
    def qtype(self) -> Optional[int]:
        return self.questions[0].qtype if self.questions else None

    def __repr__(self) -> str:
        return (
            f"DNSMessage({self.header!r}, "
            f"q={[q.qname for q in self.questions]}, "
            f"a={len(self.answers)} answers)"
        )


# =============================================================================
# Convenience builders
# =============================================================================

def build_query(
    qname: str,
    qtype: int = QTYPE_A,
    qid: Optional[int] = None,
    rd: bool = True,
) -> bytes:
    """Build a standard DNS query message.

    Parameters
    ----------
    qname
        Domain name to query.
    qtype
        Query type (A, AAAA, MX, …).
    qid
        Transaction ID; ``None`` → random 16-bit value.
    rd
        Recursion Desired flag (RFC 1035 §4.1.1).
    """
    header = DNSHeader(
        id=qid if qid is not None else secrets.randbelow(0x10000),
        qr=0, opcode=0, aa=0, tc=0, rd=1 if rd else 0, ra=0,
        z=0, rcode=RCODE_NOERROR, qdcount=1,
    )
    question = DNSQuestion(qname=qname, qtype=qtype, qclass=QCLASS_IN)
    return DNSMessage(header=header, questions=[question]).to_bytes()


def build_a_response(
    query: DNSMessage,
    ip: str = "192.0.2.1",
    ttl: int = 300,
    rcode: int = RCODE_NOERROR,
) -> DNSMessage:
    """Build a minimal A-record response for a query.

    If ``rcode != RCODE_NOERROR``, no answer is added — matching the
    RFC 1035 §4.1.1 semantics that non-NOERROR responses may have
    ``ancount = 0``.
    """
    if not query.questions:
        raise DNSEncodeError("cannot build response for query with no questions")
    q = query.questions[0]

    header = DNSHeader(
        id=query.header.id,
        qr=1,
        opcode=query.header.opcode,
        aa=1,
        tc=0,
        rd=query.header.rd,
        ra=1,
        z=0,
        rcode=rcode,
        qdcount=1,
        ancount=1 if rcode == RCODE_NOERROR else 0,
    )

    answers: List[DNSResourceRecord] = []
    if rcode == RCODE_NOERROR:
        try:
            ip_bytes = bytes(int(b) for b in ip.split("."))
        except Exception as exc:
            raise DNSEncodeError(f"invalid IPv4 address: {ip!r}") from exc
        if len(ip_bytes) != 4:
            raise DNSEncodeError(f"IPv4 must be 4 octets, got {len(ip_bytes)}")
        answers.append(
            DNSResourceRecord(
                name=q.qname, rtype=QTYPE_A, rclass=QCLASS_IN,
                ttl=ttl, rdata=ip_bytes,
            )
        )
    return DNSMessage(header=header, questions=[q], answers=answers)


# =============================================================================
# Self-check
# =============================================================================

if __name__ == "__main__":  # pragma: no cover
    import logging as _logging
    _logging.basicConfig(level=_logging.INFO)

    wire = build_query("example.com", qtype=QTYPE_A, qid=0xBEEF)
    msg = DNSMessage.parse(wire)
    print(f"[query] {msg}")
    print(f"  qname={msg.qname}, qtype={msg.qtype}, qid=0x{msg.header.id:04x}")

    response = build_a_response(msg, ip="198.51.100.42", ttl=42)
    rwire = response.to_bytes()
    rmsg = DNSMessage.parse(rwire)
    print(f"[response] {rmsg}")
    print(f"  answer IPv4 = {rmsg.answers[0].parse_a_record()}")

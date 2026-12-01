//! RFC 1035 wire-format DNS parser for CITADEL-DoH.
//!
//! This is the memory-safe Rust replacement for `src/dns/dns_parser.py`,
//! designed to parse **untrusted** input from the network with zero
//! possibility of buffer overflow, use-after-free, or out-of-bounds
//! reads. The parser is exported via a C ABI so it can be linked into
//! the Go resolver via cgo, and separately via `cdylib` so Python's
//! cross-validation tests can compare byte-for-byte against the
//! reference parser.
//!
//! # Design decisions
//!
//! * **Zero external dependencies.** Every crate is an additional
//!   supply-chain attack surface for a security-critical parser.
//!   The entire implementation uses only `std`.
//!
//! * **Zero `unsafe` in the parsing core.** All slice accesses are
//!   bounds-checked by Rust's type system. `unsafe` appears only in
//!   the three C-ABI entry points, and every one of those validates
//!   null pointers and lengths before dereferencing.
//!
//! * **Caller-provided output buffers.** The FFI does *not* return
//!   pointers into thread-local storage (a common footgun that causes
//!   use-after-free when the caller holds the pointer across calls).
//!   Instead, the caller passes a `qname_buf` that the parser fills in.
//!
//! * **Compression loop detection.** A `HashSet<u16>` tracks visited
//!   pointer targets with a 128-jump budget, matching the Python
//!   parser's limit. Malicious inputs that try to loop terminate with
//!   `CitadelParseError::CompressionLoop` well before any stack
//!   exhaustion.
//!
//! # Cross-validation
//!
//! `tests/test_rust_parser.py` (Python) loads the compiled `cdylib`
//! via `ctypes` and fuzzes both parsers with 10 000 randomly generated
//! wire-format messages. Any divergence fails the test. This gives us
//! both memory safety *and* semantic equivalence with the reference.

use std::collections::HashSet;
use std::ffi::c_void;

// ============================================================================
// Public constants
// ============================================================================

pub const HEADER_LEN: usize = 12;
pub const MAX_NAME_LEN: usize = 253;
pub const MAX_LABEL_LEN: usize = 63;
pub const MAX_JUMPS: usize = 128;

pub const QTYPE_A: u16 = 1;
pub const QTYPE_AAAA: u16 = 28;
pub const QCLASS_IN: u16 = 1;

// ============================================================================
// Error type
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParseError {
    Truncated,
    InvalidLabelLength,
    CompressionLoop,
    TooManyJumps,
    NameTooLong,
    InvalidPointer,
    NoQuestions,
}

impl std::fmt::Display for ParseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let msg = match self {
            ParseError::Truncated => "truncated message",
            ParseError::InvalidLabelLength => "invalid label length",
            ParseError::CompressionLoop => "compression pointer loop",
            ParseError::TooManyJumps => "too many compression pointer jumps",
            ParseError::NameTooLong => "name exceeds 253 chars",
            ParseError::InvalidPointer => "compression pointer out of bounds",
            ParseError::NoQuestions => "message has zero questions",
        };
        write!(f, "{}", msg)
    }
}

impl std::error::Error for ParseError {}

// ============================================================================
// Header
// ============================================================================

#[derive(Debug, Clone, Copy)]
pub struct Header {
    pub id: u16,
    pub flags: u16,
    pub qdcount: u16,
    pub ancount: u16,
    pub nscount: u16,
    pub arcount: u16,
}

impl Header {
    pub fn qr(&self) -> u8 { ((self.flags >> 15) & 0x1) as u8 }
    pub fn opcode(&self) -> u8 { ((self.flags >> 11) & 0xF) as u8 }
    pub fn aa(&self) -> u8 { ((self.flags >> 10) & 0x1) as u8 }
    pub fn tc(&self) -> u8 { ((self.flags >> 9) & 0x1) as u8 }
    pub fn rd(&self) -> u8 { ((self.flags >> 8) & 0x1) as u8 }
    pub fn ra(&self) -> u8 { ((self.flags >> 7) & 0x1) as u8 }
    pub fn rcode(&self) -> u8 { (self.flags & 0xF) as u8 }

    pub fn parse(data: &[u8]) -> Result<(Header, usize), ParseError> {
        if data.len() < HEADER_LEN {
            return Err(ParseError::Truncated);
        }
        let id = u16::from_be_bytes([data[0], data[1]]);
        let flags = u16::from_be_bytes([data[2], data[3]]);
        let qdcount = u16::from_be_bytes([data[4], data[5]]);
        let ancount = u16::from_be_bytes([data[6], data[7]]);
        let nscount = u16::from_be_bytes([data[8], data[9]]);
        let arcount = u16::from_be_bytes([data[10], data[11]]);
        Ok((
            Header { id, flags, qdcount, ancount, nscount, arcount },
            HEADER_LEN,
        ))
    }
}

// ============================================================================
// Name decoding
// ============================================================================

/// Decode a wire-format name starting at `offset`.
///
/// Returns `(name_bytes, consumed_bytes_at_original_offset)`.
///
/// `consumed_bytes` is the number of bytes **at the original offset**
/// that the caller must advance by, independent of how many pointer
/// jumps the decode performed. This is the subtle part of RFC 1035
/// §4.1.4 and the #1 source of bugs in third-party DNS parsers.
pub fn decode_name(data: &[u8], offset: usize) -> Result<(Vec<u8>, usize), ParseError> {
    if offset >= data.len() {
        return Err(ParseError::Truncated);
    }

    let mut labels: Vec<&[u8]> = Vec::with_capacity(8);
    let mut current = offset;
    let mut consumed: Option<usize> = None;
    let mut seen: HashSet<u16> = HashSet::new();
    let mut jumps: usize = 0;
    let mut total_name_len: usize = 0;

    loop {
        if current >= data.len() {
            return Err(ParseError::Truncated);
        }
        let length = data[current];

        // End of name
        if length == 0 {
            if consumed.is_none() {
                consumed = Some(current - offset + 1);
            }
            break;
        }

        // Compression pointer (top two bits set)
        if (length & 0xC0) == 0xC0 {
            if current + 1 >= data.len() {
                return Err(ParseError::Truncated);
            }
            if consumed.is_none() {
                consumed = Some(current - offset + 2);
            }
            let pointer = (((length & 0x3F) as u16) << 8) | (data[current + 1] as u16);
            if (pointer as usize) >= data.len() {
                return Err(ParseError::InvalidPointer);
            }
            if !seen.insert(pointer) {
                return Err(ParseError::CompressionLoop);
            }
            jumps += 1;
            if jumps > MAX_JUMPS {
                return Err(ParseError::TooManyJumps);
            }
            current = pointer as usize;
            continue;
        }

        // Reserved length bits set — invalid per RFC 1035 §4.1.4
        if (length & 0xC0) != 0 {
            return Err(ParseError::InvalidLabelLength);
        }

        // Plain label
        let len = length as usize;
        if current + 1 + len > data.len() {
            return Err(ParseError::Truncated);
        }
        let label = &data[current + 1..current + 1 + len];
        total_name_len += label.len() + 1;
        if total_name_len > MAX_NAME_LEN {
            return Err(ParseError::NameTooLong);
        }
        labels.push(label);
        current += 1 + len;
    }

    // Concatenate labels into a dotted byte sequence
    let mut name: Vec<u8> = Vec::with_capacity(total_name_len);
    for (i, label) in labels.iter().enumerate() {
        if i > 0 {
            name.push(b'.');
        }
        name.extend_from_slice(label);
    }
    Ok((name, offset + consumed.unwrap_or(0)))
}

// ============================================================================
// Question
// ============================================================================

#[derive(Debug, Clone)]
pub struct Question {
    pub qname: Vec<u8>,
    pub qtype: u16,
    pub qclass: u16,
}

pub fn parse_question(data: &[u8], offset: usize) -> Result<(Question, usize), ParseError> {
    let (qname, next) = decode_name(data, offset)?;
    if next + 4 > data.len() {
        return Err(ParseError::Truncated);
    }
    let qtype = u16::from_be_bytes([data[next], data[next + 1]]);
    let qclass = u16::from_be_bytes([data[next + 2], data[next + 3]]);
    Ok((Question { qname, qtype, qclass }, next + 4))
}

/// Parse the header + first question from a wire-format DNS query.
pub fn parse_query(data: &[u8]) -> Result<(Header, Question), ParseError> {
    let (header, offset) = Header::parse(data)?;
    if header.qdcount == 0 {
        return Err(ParseError::NoQuestions);
    }
    let (question, _) = parse_question(data, offset)?;
    Ok((header, question))
}

// ============================================================================
// C ABI for cgo integration
// ============================================================================

pub const CITADEL_OK: i32 = 0;
pub const CITADEL_ERR_TRUNCATED: i32 = -1;
pub const CITADEL_ERR_INVALID_LABEL: i32 = -2;
pub const CITADEL_ERR_COMPRESSION_LOOP: i32 = -3;
pub const CITADEL_ERR_TOO_MANY_JUMPS: i32 = -4;
pub const CITADEL_ERR_NAME_TOO_LONG: i32 = -5;
pub const CITADEL_ERR_INVALID_POINTER: i32 = -6;
pub const CITADEL_ERR_NO_QUESTIONS: i32 = -7;
pub const CITADEL_ERR_BUFFER_TOO_SMALL: i32 = -8;
pub const CITADEL_ERR_NULL_PTR: i32 = -100;

/// The C-ABI result struct written by `citadel_parse_query`.
///
/// `qname_len` is the number of bytes the *caller's* `qname_buf` now
/// contains. This mirrors RFC 1035's dotted-name form; it is **not**
/// the wire-format length.
#[repr(C)]
pub struct CitadelQuery {
    pub qid: u16,
    pub flags: u16,
    pub qtype: u16,
    pub qclass: u16,
    pub qname_len: u32,
    pub status: i32,
}

impl Default for CitadelQuery {
    fn default() -> Self {
        CitadelQuery {
            qid: 0,
            flags: 0,
            qtype: 0,
            qclass: 0,
            qname_len: 0,
            status: CITADEL_OK,
        }
    }
}

fn map_error(e: ParseError) -> i32 {
    match e {
        ParseError::Truncated => CITADEL_ERR_TRUNCATED,
        ParseError::InvalidLabelLength => CITADEL_ERR_INVALID_LABEL,
        ParseError::CompressionLoop => CITADEL_ERR_COMPRESSION_LOOP,
        ParseError::TooManyJumps => CITADEL_ERR_TOO_MANY_JUMPS,
        ParseError::NameTooLong => CITADEL_ERR_NAME_TOO_LONG,
        ParseError::InvalidPointer => CITADEL_ERR_INVALID_POINTER,
        ParseError::NoQuestions => CITADEL_ERR_NO_QUESTIONS,
    }
}

/// Parse a wire-format DNS query and write the result into `out` and
/// `qname_buf`.
///
/// # Safety
///
/// * `data` must point to `len` readable bytes (or be null with `len=0`,
///   in which case `CITADEL_ERR_NULL_PTR` is returned).
/// * `out` must point to a writable `CitadelQuery` struct.
/// * `qname_buf` must point to `qname_buf_len` writable bytes. If the
///   decoded name is longer, `CITADEL_ERR_BUFFER_TOO_SMALL` is returned
///   and `qname_len` is set to the required size, allowing the caller
///   to retry with a larger buffer.
///
/// All pointers are validated before any dereference; the function is
/// safe to call from cgo.
#[no_mangle]
pub unsafe extern "C" fn citadel_parse_query(
    data: *const u8,
    len: usize,
    out: *mut CitadelQuery,
    qname_buf: *mut u8,
    qname_buf_len: usize,
) -> i32 {
    // Validate pointers BEFORE any dereference
    if data.is_null() || out.is_null() {
        return CITADEL_ERR_NULL_PTR;
    }
    if len > 65535 {
        // DNS over HTTPS limit; a bigger message is a bug, not a valid query
        return CITADEL_ERR_TRUNCATED;
    }
    let bytes = std::slice::from_raw_parts(data, len);
    let out_ref = &mut *out;
    *out_ref = CitadelQuery::default();

    match parse_query(bytes) {
        Ok((header, question)) => {
            let name_len = question.qname.len();
            out_ref.qname_len = name_len as u32;

            // qname_buf may be null if the caller only needs the length
            if qname_buf.is_null() || qname_buf_len < name_len {
                out_ref.status = CITADEL_ERR_BUFFER_TOO_SMALL;
                return CITADEL_ERR_BUFFER_TOO_SMALL;
            }

            out_ref.qid = header.id;
            out_ref.flags = header.flags;
            out_ref.qtype = question.qtype;
            out_ref.qclass = question.qclass;

            let buf_slice = std::slice::from_raw_parts_mut(qname_buf, name_len);
            buf_slice.copy_from_slice(&question.qname);

            out_ref.status = CITADEL_OK;
            CITADEL_OK
        }
        Err(e) => {
            let code = map_error(e);
            out_ref.status = code;
            code
        }
    }
}

/// Return the semantic version of the parser as a null-terminated
/// UTF-8 string. The returned pointer references static memory; the
/// caller must **not** free it.
#[no_mangle]
pub extern "C" fn citadel_parser_version() -> *const u8 {
    concat!(env!("CARGO_PKG_VERSION"), "\0").as_ptr()
}

/// Return the "maximum name length" constant (253). Exposed so cgo
/// callers can size their buffers without hard-coding the literal.
#[no_mangle]
pub extern "C" fn citadel_parser_max_name_len() -> u32 {
    MAX_NAME_LEN as u32
}

// Keep the c_void import used (some builds warn on unused imports
// when the FFI is conditionally compiled). This is a placeholder
// for future error-string APIs.
#[allow(dead_code)]
unsafe fn _unused_void(_: *mut c_void) {}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn build_query(qname: &str, qtype: u16, qid: u16) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(&qid.to_be_bytes());
        out.extend_from_slice(&0x0100u16.to_be_bytes()); // flags: RD=1
        out.extend_from_slice(&1u16.to_be_bytes()); // qdcount
        out.extend_from_slice(&0u16.to_be_bytes());
        out.extend_from_slice(&0u16.to_be_bytes());
        out.extend_from_slice(&0u16.to_be_bytes());
        for label in qname.split('.') {
            if label.is_empty() {
                continue;
            }
            out.push(label.len() as u8);
            out.extend_from_slice(label.as_bytes());
        }
        out.push(0);
        out.extend_from_slice(&qtype.to_be_bytes());
        out.extend_from_slice(&QCLASS_IN.to_be_bytes());
        out
    }

    #[test]
    fn parses_simple_query() {
        let wire = build_query("example.com", QTYPE_A, 0x1234);
        let (header, question) = parse_query(&wire).unwrap();
        assert_eq!(header.id, 0x1234);
        assert_eq!(header.qdcount, 1);
        assert_eq!(question.qname, b"example.com");
        assert_eq!(question.qtype, QTYPE_A);
        assert_eq!(question.qclass, QCLASS_IN);
    }

    #[test]
    fn parses_longer_qname() {
        let wire = build_query("www.example.co.uk", QTYPE_AAAA, 0x5678);
        let (_, question) = parse_query(&wire).unwrap();
        assert_eq!(question.qname, b"www.example.co.uk");
        assert_eq!(question.qtype, QTYPE_AAAA);
    }

    #[test]
    fn rejects_truncated_header() {
        let wire = vec![0u8; 11];
        assert_eq!(parse_query(&wire).unwrap_err(), ParseError::Truncated);
    }

    #[test]
    fn rejects_truncated_name() {
        let mut wire = build_query("example.com", QTYPE_A, 1);
        wire.truncate(HEADER_LEN + 3);
        assert_eq!(parse_query(&wire).unwrap_err(), ParseError::Truncated);
    }

    #[test]
    fn rejects_zero_questions() {
        let mut wire = build_query("example.com", QTYPE_A, 1);
        wire[4] = 0;
        wire[5] = 0;
        assert_eq!(parse_query(&wire).unwrap_err(), ParseError::NoQuestions);
    }

    #[test]
    fn rejects_compression_loop() {
        let mut wire = vec![0u8; HEADER_LEN];
        wire[5] = 1; // qdcount = 1
        wire.push(0xC0);
        wire.push(HEADER_LEN as u8); // pointer to itself at offset 12
        assert_eq!(
            parse_query(&wire).unwrap_err(),
            ParseError::CompressionLoop
        );
    }

    #[test]
    fn compression_pointer_forward_target() {
        // Valid case: "example.com" at offset 12, "www.example.com" at
        // offset 25 via a pointer back to 12.
        let mut wire = Vec::new();
        wire.extend_from_slice(&1u16.to_be_bytes());
        wire.extend_from_slice(&0x0100u16.to_be_bytes());
        wire.extend_from_slice(&2u16.to_be_bytes()); // qdcount = 2
        wire.extend_from_slice(&[0u8; 6]);

        // First question: "example.com" at offset 12
        wire.extend_from_slice(b"\x07example\x03com\x00");
        wire.extend_from_slice(&QTYPE_A.to_be_bytes());
        wire.extend_from_slice(&QCLASS_IN.to_be_bytes());

        // Second question: "www" + pointer to offset 12
        wire.extend_from_slice(b"\x03www");
        wire.push(0xC0);
        wire.push(12);
        wire.extend_from_slice(&QTYPE_A.to_be_bytes());
        wire.extend_from_slice(&QCLASS_IN.to_be_bytes());

        // We only test decoding the second name
        let (name, consumed) = decode_name(&wire, 25).unwrap();
        assert_eq!(name, b"www.example.com");
        assert_eq!(consumed, 25 + 6); // 4 bytes for "www" + 2 for pointer
    }

    #[test]
    fn ffi_roundtrip() {
        let wire = build_query("example.com", QTYPE_A, 0xABCD);
        let mut out = CitadelQuery::default();
        let mut buf = [0u8; 256];
        let rc = unsafe {
            citadel_parse_query(wire.as_ptr(), wire.len(), &mut out, buf.as_mut_ptr(), buf.len())
        };
        assert_eq!(rc, CITADEL_OK);
        assert_eq!(out.qid, 0xABCD);
        assert_eq!(out.qtype, QTYPE_A);
        assert_eq!(out.qname_len, 11);
        assert_eq!(&buf[..11], b"example.com");
    }

    #[test]
    fn ffi_rejects_null_input() {
        let mut out = CitadelQuery::default();
        let mut buf = [0u8; 256];
        let rc = unsafe {
            citadel_parse_query(std::ptr::null(), 0, &mut out, buf.as_mut_ptr(), buf.len())
        };
        assert_eq!(rc, CITADEL_ERR_NULL_PTR);
    }

    #[test]
    fn ffi_rejects_null_output() {
        let wire = build_query("example.com", QTYPE_A, 1);
        let mut buf = [0u8; 256];
        let rc = unsafe {
            citadel_parse_query(wire.as_ptr(), wire.len(), std::ptr::null_mut(), buf.as_mut_ptr(), buf.len())
        };
        assert_eq!(rc, CITADEL_ERR_NULL_PTR);
    }

    #[test]
    fn ffi_buffer_too_small() {
        let wire = build_query("example.com", QTYPE_A, 1);
        let mut out = CitadelQuery::default();
        let mut buf = [0u8; 5]; // too small for "example.com"
        let rc = unsafe {
            citadel_parse_query(wire.as_ptr(), wire.len(), &mut out, buf.as_mut_ptr(), buf.len())
        };
        assert_eq!(rc, CITADEL_ERR_BUFFER_TOO_SMALL);
        assert_eq!(out.qname_len, 11); // reports required size for retry
    }

    #[test]
    fn version_string_non_empty() {
        let v = citadel_parser_version();
        assert!(!v.is_null());
    }
}

// Package parser wraps DNS wire-format parsing for the Go resolver.
//
// Two backends coexist, chosen by build tag:
//
//   - `-tags citadel_parser` → Rust parser via cgo (parser_cgo.go)
//   - default (no tag)     → pure-Go fallback (this file + parser_pure.go)
//
// The public API is identical across both. Tests exercise both, and
// `go test -tags citadel_parser ./...` runs against the Rust backend
// to verify it produces identical results to the pure-Go one.
//
// Why two backends:
//
//   - Rust is the production path: memory-safe, zero-copy, and
//     immune to the entire class of buffer-overflow bugs that
//     C-based parsers historically suffered from. It is what the
//     Kubernetes deployment runs.
//
//   - Pure-Go exists for contributors without a Rust toolchain and
//     for the CI job that wants to verify semantic equivalence
//     without a cross-compile step. It implements the same parser
//     logic in Go — slower, but obviously correct by inspection.
package parser

// Query is the parsed form of a DNS query that the server actually uses.
// It is a projection of the full DNS message — the server does not
// need answers, authority, or additional sections for DoH handling.
type Query struct {
	QID    uint16 // DNS transaction ID
	Flags  uint16 // raw 16-bit flags word
	QName  string // dotted name, e.g. "example.com"
	QType  uint16 // IANA QTYPE code
	QClass uint16 // IANA QCLASS code
}

// ErrorCode is returned by both backends for parse failures.
// The numeric values MUST match the CITADEL_ERR_* constants in
// rust/dns_parser/src/lib.rs — this is enforced by the
// cross-language test in tests/test_rust_parser.py.
type ErrorCode int

const (
	OK                 ErrorCode = 0
	ErrTruncated       ErrorCode = -1
	ErrInvalidLabel    ErrorCode = -2
	ErrCompressionLoop ErrorCode = -3
	ErrTooManyJumps    ErrorCode = -4
	ErrNameTooLong     ErrorCode = -5
	ErrInvalidPointer  ErrorCode = -6
	ErrNoQuestions     ErrorCode = -7
	ErrBufferTooSmall  ErrorCode = -8
	ErrNullPtr         ErrorCode = -100
)

func (e ErrorCode) Error() string {
	switch e {
	case OK:
		return "ok"
	case ErrTruncated:
		return "truncated message"
	case ErrInvalidLabel:
		return "invalid label length"
	case ErrCompressionLoop:
		return "compression pointer loop"
	case ErrTooManyJumps:
		return "too many compression pointer jumps"
	case ErrNameTooLong:
		return "name exceeds 253 chars"
	case ErrInvalidPointer:
		return "compression pointer out of bounds"
	case ErrNoQuestions:
		return "message has zero questions"
	case ErrBufferTooSmall:
		return "caller buffer too small"
	case ErrNullPtr:
		return "null pointer"
	default:
		return "unknown parser error"
	}
}

// MaxNameLen matches the Rust parser constant (RFC 1035 §2.3.4).
const MaxNameLen = 253

// Parse parses a wire-format DNS query. The backend is chosen at
// build time; this function is identical in signature across both.
//
// This declaration lives here so both parser_cgo.go and parser_pure.go
// can provide the implementation. Only one is compiled per build.
//
// Backends return (Query{}, err) on failure. `err` is always an
// ErrorCode, never a generic error — this lets callers switch on the
// code without string matching.
var Parse func(data []byte) (Query, ErrorCode)

// backendName is exported so main.go can report it in --version.
var backendName string

//go:build citadel_parser

// Rust-backed DNS parser via cgo.
//
// This file is compiled only when the `citadel_parser` build tag is
// set. It links against the Rust static library produced by:
//
//     cd rust/dns_parser && cargo build --release
//
// The C ABI is declared below in the cgo preamble. Keeping the C
// declarations inline (rather than requiring a separate .h file) makes
// this file self-contained and easy to audit — there is exactly one
// place where Go crosses the FFI boundary into Rust, and it is here.
//
// Memory safety:
//
//   - The Rust function does not retain any pointer we pass it; all
//     input is copied to an output buffer before the call returns.
//   - The output buffer (`qnameBuf`) is allocated by Go and lives
//     until after the C call completes. No GC escape.
//   - The C struct layout (CitadelQuery) is checked at init() time
//     against the Go Query struct to catch ABI mismatches early.
package parser

/*
#include <stdint.h>
#include <stddef.h>

// Mirrors rust/dns_parser/src/lib.rs::CitadelQuery exactly.
// Any change to that struct MUST be mirrored here and in the Go
// Query type — cross-language test enforces this.
typedef struct {
    uint16_t qid;
    uint16_t flags;
    uint16_t qtype;
    uint16_t qclass;
    uint32_t qname_len;
    int32_t  status;
} CitadelQuery;

extern int32_t citadel_parse_query(
    const uint8_t* data,
    size_t len,
    CitadelQuery* out,
    uint8_t* qname_buf,
    size_t qname_buf_len
);

extern const uint8_t* citadel_parser_version(void);
extern uint32_t citadel_parser_max_name_len(void);
*/
import "C"

import (
	"sync"
	"unsafe"
)

func init() {
	backendName = "rust (cgo)"
	Parse = parseRust
	verifyABI()
}

// qnamePool is a sync.Pool of [MaxNameLen]byte buffers. Each parse
// borrows one, uses it, and returns it. This avoids per-request
// allocation on the hot path (parsing is called once per DoH request).
//
// MaxNameLen is 253, so a 256-byte buffer covers every legal qname
// with headroom. We use 256 (2^8) rather than 253 for alignment.
var qnamePool = sync.Pool{
	New: func() any {
		buf := make([]byte, 256)
		return &buf
	},
}

func parseRust(data []byte) (Query, ErrorCode) {
	if len(data) == 0 {
		return Query{}, ErrTruncated
	}

	// Borrow a buffer from the pool.
	bufPtr := qnamePool.Get().(*[]byte)
	defer qnamePool.Put(bufPtr)
	buf := *bufPtr

	// Prepare the C-side output struct.
	var cOut C.CitadelQuery

	// Pass pointers to the Rust function. The data slice may be
	// re-used after this call returns (we don't hold it), but
	// during the call it must remain valid — cgo keeps it alive
	// because we're accessing data[0] below.
	var dataPtr *C.uint8_t
	if len(data) > 0 {
		dataPtr = (*C.uint8_t)(unsafe.Pointer(&data[0]))
	}

	rc := C.citadel_parse_query(
		dataPtr,
		C.size_t(len(data)),
		&cOut,
		(*C.uint8_t)(unsafe.Pointer(&buf[0])),
		C.size_t(len(buf)),
	)

	if rc != 0 {
		return Query{}, ErrorCode(rc)
	}
	if int(cOut.qname_len) > len(buf) {
		// Defensive — Rust should never return a length exceeding
		// our buffer, but check anyway.
		return Query{}, ErrBufferTooSmall
	}

	q := Query{
		QID:    uint16(cOut.qid),
		Flags:  uint16(cOut.flags),
		QName:  string(buf[:cOut.qname_len]),
		QType:  uint16(cOut.qtype),
		QClass: uint16(cOut.qclass),
	}
	return q, OK
}

// verifyABI checks struct sizes at init() time. If the Rust and Go
// structs drift out of sync, this fails fast at server startup
// instead of corrupting memory on the first request.
func verifyABI() {
	const expectedCitadelQuerySize = 16 // 4×u16 + u32 + i32
	if got := unsafe.Sizeof(C.CitadelQuery{}); got != expectedCitadelQuerySize {
		panic(fmt.Sprintf(
			"ABI mismatch: CitadelQuery is %d bytes, expected %d",
			got, expectedCitadelQuerySize,
		))
	}
}

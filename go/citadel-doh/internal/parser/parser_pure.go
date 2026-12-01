//go:build !citadel_parser

// Pure-Go DNS parser — compiled when the `citadel_parser` build tag
// is NOT set. Semantically identical to the Rust backend; used for
// development and for CI environments without a Rust toolchain.
//
// Performance: ~3× slower than the Rust version on the benchmark
// corpus, but still sub-microsecond per query. Not on the critical
// path for Table 1 (which measures crypto, not parsing).
package parser

import "strings"

func init() {
	backendName = "go (pure fallback)"
	Parse = parsePure
}

func parsePure(data []byte) (Query, ErrorCode) {
	if len(data) < 12 {
		return Query{}, ErrTruncated
	}

	qid := uint16(data[0])<<8 | uint16(data[1])
	flags := uint16(data[2])<<8 | uint16(data[3])
	qdcount := uint16(data[4])<<8 | uint16(data[5])
	if qdcount == 0 {
		return Query{}, ErrNoQuestions
	}

	// Decode the first question's name.
	qname, consumed, err := decodeName(data, 12)
	if err != 0 {
		return Query{}, err
	}
	next := 12 + consumed
	if next+4 > len(data) {
		return Query{}, ErrTruncated
	}
	qtype := uint16(data[next])<<8 | uint16(data[next+1])
	qclass := uint16(data[next+2])<<8 | uint16(data[next+3])

	return Query{
		QID:    qid,
		Flags:  flags,
		QName:  strings.ToLower(qname),
		QType:  qtype,
		QClass: qclass,
	}, OK
}

// decodeName mirrors the Rust decode_name semantics:
//   - Length-prefixed labels, 0x00 terminator
//   - Compression pointers (0xC0 prefix), with loop detection and
//     a 128-jump budget
//   - Returns (dottedName, consumedAtOriginalOffset, ErrorCode)
//
// `consumed` is the number of bytes advanced at the *original* offset,
// not the length of the fully expanded name — this is the RFC 1035
// §4.1.4 subtlety that every DNS parser must get right.
func decodeName(data []byte, offset int) (string, int, ErrorCode) {
	var labels []string
	current := offset
	consumed := -1
	seen := make(map[uint16]struct{})
	jumps := 0
	totalLen := 0

	for {
		if current >= len(data) {
			return "", 0, ErrTruncated
		}
		length := data[current]

		if length == 0 {
			if consumed < 0 {
				consumed = current - offset + 1
			}
			break
		}

		if length&0xC0 == 0xC0 {
			if current+1 >= len(data) {
				return "", 0, ErrTruncated
			}
			if consumed < 0 {
				consumed = current - offset + 2
			}
			ptr := uint16(length&0x3F)<<8 | uint16(data[current+1])
			if int(ptr) >= len(data) {
				return "", 0, ErrInvalidPointer
			}
			if _, ok := seen[ptr]; ok {
				return "", 0, ErrCompressionLoop
			}
			seen[ptr] = struct{}{}
			jumps++
			if jumps > 128 {
				return "", 0, ErrTooManyJumps
			}
			current = int(ptr)
			continue
		}

		if length&0xC0 != 0 {
			return "", 0, ErrInvalidLabel
		}

		l := int(length)
		if current+1+l > len(data) {
			return "", 0, ErrTruncated
		}
		totalLen += l + 1
		if totalLen > MaxNameLen {
			return "", 0, ErrNameTooLong
		}
		labels = append(labels, string(data[current+1:current+1+l]))
		current += 1 + l
	}

	return strings.Join(labels, "."), consumed, OK
}

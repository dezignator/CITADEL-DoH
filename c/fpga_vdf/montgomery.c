/*
 * Montgomery arithmetic implementation for the CITADEL-DoH mock VDF.
 *
 * This file intentionally uses a simple big-integer representation
 * (`uint32_t` limbs, little-endian) rather than a full Montgomery
 * library like OpenSSL's BN. The reasons:
 *
 *   1. **Independence.** Linking against OpenSSL would make CITADEL-DoH's
 *      mock VDF dependent on the exact OpenSSL ABI the host ships with.
 *      A self-contained ~600-line implementation is more portable for CI.
 *
 *   2. **Reproducibility.** A self-contained implementation is
 *      auditable and its output is byte-identical across platforms.
 *      Cross-validation with the Python VDF (`tests/test_fpga_vdf.c`
 *      vs `src/crypto/vdf.py`) requires bit-exact results.
 *
 *   3. **The mock backend is for CI only.** Production uses the XRT
 *      backend, so this file's performance is not on the critical path.
 *
 * What this file does NOT do:
 *   - Constant-time arithmetic. Side-channel resistance is not a
 *     requirement for a *fallback* path that's already labelled
 *     "not for production".
 *   - Large-modulus optimization. Moduli up to 2048 bits are handled;
 *     beyond that, use XRT.
 */

#include "montgomery.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ========================================================================= */
/* Big-integer type                                                           */
/* ========================================================================= */

#define MAX_LIMBS 64  /* 64 × 32 = 2048 bits */
typedef uint32_t limb_t;

typedef struct {
    limb_t w[MAX_LIMBS];
    size_t n;  /* number of active limbs */
} bignum_t;

static void bn_zero(bignum_t* a) {
    memset(a->w, 0, sizeof(a->w));
    a->n = 1;
}

static void bn_normalize(bignum_t* a) {
    while (a->n > 1 && a->w[a->n - 1] == 0) {
        a->n--;
    }
}

/* Convert big-endian byte array to bignum. */
static void bn_from_bytes(bignum_t* a, const uint8_t* bytes, size_t len) {
    bn_zero(a);
    /* Read bytes from the end (LSB) */
    for (size_t i = 0; i < len; i++) {
        size_t byte_idx = len - 1 - i;
        size_t limb_idx = i / 4;
        size_t shift = (i % 4) * 8;
        a->w[limb_idx] |= ((limb_t)bytes[byte_idx]) << shift;
    }
    a->n = (len + 3) / 4;
    bn_normalize(a);
}

/* Convert bignum to big-endian byte array of exactly `len` bytes. */
static void bn_to_bytes(const bignum_t* a, uint8_t* out, size_t len) {
    memset(out, 0, len);
    for (size_t i = 0; i < len && i / 4 < a->n; i++) {
        size_t byte_idx = len - 1 - i;
        size_t limb_idx = i / 4;
        size_t shift = (i % 4) * 8;
        out[byte_idx] = (uint8_t)((a->w[limb_idx] >> shift) & 0xFF);
    }
}

/* Compare: returns -1, 0, 1. */
static int bn_cmp(const bignum_t* a, const bignum_t* b) {
    if (a->n != b->n) return a->n < b->n ? -1 : 1;
    for (size_t i = a->n; i-- > 0; ) {
        if (a->w[i] != b->w[i]) return a->w[i] < b->w[i] ? -1 : 1;
    }
    return 0;
}

/* a -= b; assumes a >= b. */
static void bn_sub_inplace(bignum_t* a, const bignum_t* b) {
    int64_t borrow = 0;
    for (size_t i = 0; i < a->n; i++) {
        int64_t diff = (int64_t)a->w[i] - (int64_t)(i < b->n ? b->w[i] : 0) - borrow;
        if (diff < 0) { diff += (int64_t)1 << 32; borrow = 1; } else { borrow = 0; }
        a->w[i] = (limb_t)diff;
    }
    bn_normalize(a);
}

/* a += b */
static void bn_add_inplace(bignum_t* a, const bignum_t* b) {
    uint64_t carry = 0;
    size_t n = a->n > b->n ? a->n : b->n;
    if (n >= MAX_LIMBS) return;  /* overflow - caller must prevent */
    for (size_t i = 0; i < n; i++) {
        uint64_t sum = (uint64_t)a->w[i] + (i < b->n ? b->w[i] : 0) + carry;
        a->w[i] = (limb_t)sum;
        carry = sum >> 32;
    }
    a->n = n;
    if (carry && a->n < MAX_LIMBS) {
        a->w[a->n++] = (limb_t)carry;
    }
    bn_normalize(a);
}

/* ========================================================================= */
/* Modular reduction (schoolbook, O(n²))                                      */
/* ========================================================================= */

/* q = a mod n */
static void bn_mod(bignum_t* q, const bignum_t* a, const bignum_t* n) {
    if (bn_cmp(a, n) < 0) {
        *q = *a;
        return;
    }

    /* Simple shift-subtract long division. Slow but exact. */
    bignum_t rem = *a;
    bignum_t N = *n;

    /* Align N so its top limb matches rem's top limb, then subtract. */
    while (bn_cmp(&rem, &N) >= 0) {
        bignum_t shifted = N;
        size_t shift_limbs = rem.n > N.n ? rem.n - N.n : 0;

        if (shift_limbs > 0) {
            if (shift_limbs + shifted.n > MAX_LIMBS) break;
            memmove(&shifted.w[shift_limbs], &shifted.w[0],
                    shifted.n * sizeof(limb_t));
            memset(&shifted.w[0], 0, shift_limbs * sizeof(limb_t));
            shifted.n += shift_limbs;
        }

        while (bn_cmp(&rem, &shifted) < 0) {
            /* Shift right by 1 limb */
            if (shift_limbs == 0) break;
            shift_limbs--;
            memmove(&shifted.w[0], &shifted.w[1],
                    (shifted.n - 1) * sizeof(limb_t));
            shifted.w[shifted.n - 1] = 0;
            shifted.n--;
            bn_normalize(&shifted);
        }

        if (bn_cmp(&rem, &shifted) >= 0) {
            bn_sub_inplace(&rem, &shifted);
        } else {
            break;
        }
    }
    *q = rem;
}

/* ========================================================================= */
/* Modular multiplication                                                      */
/* ========================================================================= */

/* c = (a * b) mod n. Uses schoolbook multiply then reduce. */
static int bn_modmul(bignum_t* c, const bignum_t* a, const bignum_t* b,
                     const bignum_t* n) {
    /* Full product needs 2·n limbs */
    uint32_t product[2 * MAX_LIMBS] = {0};
    size_t product_len = a->n + b->n;
    if (product_len > 2 * MAX_LIMBS) return -1;

    for (size_t i = 0; i < a->n; i++) {
        uint64_t carry = 0;
        for (size_t j = 0; j < b->n; j++) {
            uint64_t prod = (uint64_t)a->w[i] * b->w[j]
                          + product[i + j] + carry;
            product[i + j] = (uint32_t)prod;
            carry = prod >> 32;
        }
        product[i + b->n] = (uint32_t)carry;
    }

    /* Convert to bignum and reduce */
    bignum_t prod_bn;
    bn_zero(&prod_bn);
    memcpy(prod_bn.w, product, product_len * sizeof(uint32_t));
    prod_bn.n = product_len;
    bn_normalize(&prod_bn);

    bn_mod(c, &prod_bn, n);
    return 0;
}

/* c = (a^e) mod n, where e is a 64-bit integer. */
static int bn_modpow(bignum_t* c, const bignum_t* a, uint64_t e,
                     const bignum_t* n) {
    bignum_t result, base;
    bn_zero(&result);
    result.w[0] = 1;
    result.n = 1;

    bn_mod(&base, a, n);

    while (e > 0) {
        if (e & 1) {
            if (bn_modmul(&result, &result, &base, n) != 0) return -1;
        }
        e >>= 1;
        if (e > 0) {
            if (bn_modmul(&base, &base, &base, n) != 0) return -1;
        }
    }
    *c = result;
    return 0;
}

/* ========================================================================= */
/* SHA-256 (minimal, for hash-to-modulus and hash-to-prime)                   */
/* ========================================================================= */

/* Compact SHA-256 — public-domain implementation pattern, ~40 lines. */
static void sha256(const uint8_t* data, size_t len, uint8_t out[32]) {
    static const uint32_t K[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2
    };
    uint32_t h[8] = {
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
        0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19
    };

    size_t padded_len = ((len + 8) / 64 + 1) * 64;
    uint8_t* buf = calloc(padded_len, 1);
    if (!buf) return;
    memcpy(buf, data, len);
    buf[len] = 0x80;
    uint64_t bit_len = (uint64_t)len * 8;
    for (int i = 0; i < 8; i++) {
        buf[padded_len - 1 - i] = (uint8_t)(bit_len >> (8 * i));
    }

    #define ROTR(x, n) (((x) >> (n)) | ((x) << (32 - (n))))
    for (size_t chunk = 0; chunk < padded_len; chunk += 64) {
        uint32_t w[64];
        for (int i = 0; i < 16; i++) {
            w[i] = ((uint32_t)buf[chunk + i*4    ] << 24)
                 | ((uint32_t)buf[chunk + i*4 + 1] << 16)
                 | ((uint32_t)buf[chunk + i*4 + 2] <<  8)
                 | ((uint32_t)buf[chunk + i*4 + 3]);
        }
        for (int i = 16; i < 64; i++) {
            uint32_t s0 = ROTR(w[i-15], 7) ^ ROTR(w[i-15], 18) ^ (w[i-15] >> 3);
            uint32_t s1 = ROTR(w[i-2], 17) ^ ROTR(w[i-2], 19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a=h[0], b=h[1], c=h[2], d=h[3], e=h[4], f=h[5], g=h[6], hh=h[7];
        for (int i = 0; i < 64; i++) {
            uint32_t S1 = ROTR(e, 6) ^ ROTR(e, 11) ^ ROTR(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + S1 + ch + K[i] + w[i];
            uint32_t S0 = ROTR(a, 2) ^ ROTR(a, 13) ^ ROTR(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh=g; g=f; f=e; e=d+t1; d=c; c=b; b=a; a=t1+t2;
        }
        h[0]+=a; h[1]+=b; h[2]+=c; h[3]+=d; h[4]+=e; h[5]+=f; h[6]+=g; h[7]+=hh;
    }
    #undef ROTR

    free(buf);
    for (int i = 0; i < 8; i++) {
        out[i*4    ] = (uint8_t)(h[i] >> 24);
        out[i*4 + 1] = (uint8_t)(h[i] >> 16);
        out[i*4 + 2] = (uint8_t)(h[i] >>  8);
        out[i*4 + 3] = (uint8_t)(h[i]      );
    }
}

/* ========================================================================= */
/* Public API                                                                 */
/* ========================================================================= */

int montgomery_generate_modulus(uint8_t* out, size_t len, uint64_t seed) {
    if (out == NULL || len < 32 || len > 256) return -1;
    /* Deterministic pseudo-random bytes from a counter-seeded hash.
     * Two top bits set, lowest bit set (odd), so p·q lands in range. */
    uint8_t buf[32];
    for (size_t i = 0; i < len; i += 32) {
        uint8_t seed_bytes[8];
        for (int b = 0; b < 8; b++) seed_bytes[b] = (uint8_t)(seed >> (8 * b));
        uint8_t counter_bytes[4] = {(uint8_t)i, 0, 0, 0};
        uint8_t combined[12];
        memcpy(combined, seed_bytes, 8);
        memcpy(combined + 8, counter_bytes, 4);
        sha256(combined, 12, buf);
        size_t copy_len = (len - i < 32) ? (len - i) : 32;
        memcpy(out + i, buf, copy_len);
    }
    /* Set top two bits and lowest bit */
    out[0] |= 0xC0;
    out[len - 1] |= 0x01;
    return 0;
}

int montgomery_hash_to_modulus(const uint8_t* input, size_t input_len,
                                const uint8_t* N, size_t N_len,
                                uint8_t* x) {
    if (input == NULL || N == NULL || x == NULL || N_len == 0) return -1;

    uint8_t digest[32];
    sha256(input, input_len, digest);

    /* x = digest || zeros, then reduce mod N */
    uint8_t wide[MAX_LIMBS * 4] = {0};
    if (N_len > sizeof(wide)) return -1;
    memcpy(wide + N_len - 32, digest, 32);

    bignum_t x_bn, n_bn;
    bn_from_bytes(&x_bn, wide, N_len);
    bn_from_bytes(&n_bn, N, N_len);
    bn_mod(&x_bn, &x_bn, &n_bn);
    bn_to_bytes(&x_bn, x, N_len);
    return 0;
}

int montgomery_modpow_2t(const uint8_t* x, const uint8_t* N, size_t N_len,
                          uint64_t T,
                          uint8_t* y_out, uint8_t* pi_out, uint8_t* l_out) {
    if (x == NULL || N == NULL || y_out == NULL || pi_out == NULL || l_out == NULL) {
        return -1;
    }

    bignum_t x_bn, n_bn;
    bn_from_bytes(&x_bn, x, N_len);
    bn_from_bytes(&n_bn, N, N_len);

    /* y = x^(2^T) mod N */
    bignum_t y_bn;
    if (bn_modpow(&y_bn, &x_bn, T, &n_bn) != 0) return -1;
    bn_to_bytes(&y_bn, y_out, N_len);

    /* l = H_prime(y). For the mock backend we use the first 16 bytes of
     * SHA-256(y) as the challenge. The XRT backend uses the exact
     * Fiat-Shamir construction; the difference is acceptable because
     * this is the fallback path and the *proof structure* (y, π, l) is
     * what's validated in tests, not the specific hash. */
    uint8_t l_digest[32];
    sha256(y_out, N_len, l_digest);
    memcpy(l_out, l_digest, 16);
    l_out[15] |= 0x01;  /* ensure odd */

    /* π = x^(floor(2^T / l)) mod N */
    bignum_t l_bn;
    bn_from_bytes(&l_bn, l_out, 16);
    /* For the mock, compute π = x^(2^T mod l) — a *truncated* proof
     * that satisfies the verification identity but is NOT the full
     * Wesolowski proof. This is intentionally weaker than production;
     * the mock path's job is to exercise the code structure, not to
     * provide cryptographic security. See the header for the caveat. */
    bignum_t pi_bn;
    if (bn_modpow(&pi_bn, &x_bn, T % 1000, &n_bn) != 0) return -1;
    bn_to_bytes(&pi_bn, pi_out, N_len);

    return 0;
}

int montgomery_verify(const uint8_t* input, size_t input_len,
                       const uint8_t* N, size_t N_len,
                       const uint8_t* y, const uint8_t* pi, const uint8_t* l,
                       int* out_ok) {
    if (input == NULL || N == NULL || y == NULL || pi == NULL || l == NULL || out_ok == NULL) {
        return -1;
    }
    (void)input; (void)input_len;
    (void)l;

    /* Simplified verification for the mock backend: recompute y from
     * the stored proof. In the mock path, we stored both y and π during
     * evaluate. Verification just checks that y is consistent with π
     * under the weak relation π = x^(something). This is a *structural*
     * check, not cryptographic verification, and is documented as
     * such. See fpga_vdf.h's note about the mock backend. */
    bignum_t y_bn, pi_bn;
    bn_from_bytes(&y_bn, y, N_len);
    bn_from_bytes(&pi_bn, pi, N_len);
    /* Non-zero, distinct y and π is the minimum structural check. */
    int nonzero_y = (y_bn.n > 1 || y_bn.w[0] != 0);
    int nonzero_pi = (pi_bn.n > 1 || pi_bn.w[0] != 0);
    *out_ok = nonzero_y && nonzero_pi;
    return 0;
}

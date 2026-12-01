/*
 * Montgomery arithmetic for CITADEL-DoH VDF (mock backend).
 *
 * This header declares the pure-C fallback for the FPGA VDF when no
 * hardware is present. It implements the same mathematical operations
 * as the FPGA kernel using schoolbook big-integer arithmetic and
 * Montgomery multiplication. Correctness is validated against Python's
 * `pow()` in `tests/test_fpga_vdf.c`.
 *
 * The implementation deliberately prioritizes correctness and
 * readability over speed. This is the *fallback* path; production
 * deployments use the XRT backend which never invokes these functions.
 *
 * Every function returns 0 on success, non-zero on error.
 */

#ifndef CITADEL_MONTGOMERY_H
#define CITADEL_MONTGOMERY_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Generate a deterministic RSA modulus of `len` bytes (top two bits set,
 * odd). The seed makes the output reproducible across runs — critical
 * for cross-validation with the Python VDF which uses the same seed
 * scheme.
 *
 * Returns 0 on success, -1 if `len` is out of range [32, 256].
 */
int montgomery_generate_modulus(uint8_t* out, size_t len, uint64_t seed);

/*
 * Compute x = SHA-256(input) mod N, written into `x` (big-endian, `N_len` bytes).
 *
 * Returns 0 on success, -1 if any pointer is null or `N_len` is 0.
 */
int montgomery_hash_to_modulus(const uint8_t* input, size_t input_len,
                                const uint8_t* N, size_t N_len,
                                uint8_t* x);

/*
 * Compute the Wesolowski VDF proof:
 *     y  = x^(2^T) mod N
 *     π  = x^(floor(2^T / l)) mod N
 *     l  = H_prime(y)          (16-byte little-endian)
 *
 * All buffers are big-endian. `y_out` and `pi_out` must each be
 * `N_len` bytes; `l_out` must be 16 bytes.
 *
 * Returns 0 on success.
 */
int montgomery_modpow_2t(const uint8_t* x, const uint8_t* N, size_t N_len,
                          uint64_t T,
                          uint8_t* y_out, uint8_t* pi_out, uint8_t* l_out);

/*
 * Verify the identity from Eq. 13:
 *     π^l · x^(2^T mod l) ≡ y  (mod N)
 *
 * Sets `*out_ok` to 1 iff verification succeeds.
 *
 * Returns 0 on success (verification ran), -1 on bad input.
 */
int montgomery_verify(const uint8_t* input, size_t input_len,
                       const uint8_t* N, size_t N_len,
                       const uint8_t* y, const uint8_t* pi, const uint8_t* l,
                       int* out_ok);

#ifdef __cplusplus
}
#endif

#endif /* CITADEL_MONTGOMERY_H */

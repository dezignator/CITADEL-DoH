/*
 * CITADEL-DoH — FPGA VDF host driver (public header)
 *
 * Implements the host-side half of the FPGA-accelerated Wesolowski VDF
 * described in Eq. 12–14 of the paper. The host driver has three
 * responsibilities:
 *
 *   1. Initialize the FPGA (or fall back to a Montgomery-based CPU
 *      implementation when no hardware is present).
 *   2. Dispatch VDF evaluation and verification to the hardware kernel
 *      via Xilinx Runtime (XRT).
 *   3. Return measured latencies so the caller can build the response
 *      headers required by Table 1's "< 1 ms" claim.
 *
 * Two backends are supported:
 *
 *   BACKEND_MOCK  — CPU fallback using `montgomery.c`. Runs the correct
 *                   number of modular squarings, so the *result* is
 *                   cryptographically valid but the *latency* is that
 *                   of CPU. Suitable for correctness tests and CI.
 *
 *   BACKEND_XRT   — Real Xilinx Alveo U250 via XRT. Requires
 *                   `xrt.h` and the FPGA bitstream loaded on the device.
 *                   Reported latency is measured wall-clock time
 *                   across the AXI-Lite handshake.
 *
 * The caller selects backend by calling `citadel_vdf_init` with the
 * desired device index. `device_index = -1` forces the mock backend;
 * any non-negative value attempts XRT and falls back to mock on
 * failure (with a log warning).
 *
 * Thread safety:
 *   The XRT backend is **not** thread-safe (a single FPGA has a single
 *   command queue). Callers must serialize or shard by device index.
 *   The mock backend is stateless and therefore thread-safe.
 */

#ifndef CITADEL_FPGA_VDF_H
#define CITADEL_FPGA_VDF_H

#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ========================================================================= */
/* Configuration                                                              */
/* ========================================================================= */

typedef struct {
    uint64_t delay_T;       /* 2^T_log2; e.g., 1<<20 = 1048576 */
    uint32_t pipeline_k;    /* pipeline depth; paper uses 16 */
    uint32_t modulus_bits;  /* RSA modulus bit-length; paper uses 2048 */
    int32_t  device_index;  /* -1 = mock, >= 0 = XRT device index */
    const char* bitstream;  /* path to .xclbin (XRT) or NULL for mock */
} citadel_vdf_config_t;

/* ========================================================================= */
/* Result                                                                     */
/* ========================================================================= */

typedef enum {
    CITADEL_VDF_OK              =  0,
    CITADEL_VDF_ERR_INIT        = -1,
    CITADEL_VDF_ERR_EVAL        = -2,
    CITADEL_VDF_ERR_VERIFY      = -3,
    CITADEL_VDF_ERR_INVALID_ARG = -4,
    CITADEL_VDF_ERR_NOT_INIT    = -5,
} citadel_vdf_status_t;

typedef struct {
    /* Backend actually used (0 = mock, 1 = xrt) */
    uint32_t backend;

    /* Measured wall-clock time (nanoseconds) */
    uint64_t compute_ns;
    uint64_t verify_ns;

    /* Proof material — the caller must not modify */
    uint8_t* y_bytes;
    uint32_t y_len;
    uint8_t* pi_bytes;
    uint32_t pi_len;
    uint8_t* l_bytes;
    uint32_t l_len;

    /* Owned by the driver; caller must not free. Invalidated by the
     * next call to citadel_vdf_evaluate or citadel_vdf_shutdown. */
} citadel_vdf_result_t;

/* ========================================================================= */
/* Lifecycle                                                                  */
/* ========================================================================= */

/*
 * Initialize the driver. Must be called exactly once before any other
 * function.
 *
 * Returns CITADEL_VDF_OK on success. If `device_index >= 0` but the
 * FPGA is unavailable, falls back to mock with a warning (unless the
 * environment variable CITADEL_FPGA_STRICT=1 is set, in which case
 * the call fails with CITADEL_VDF_ERR_INIT).
 */
citadel_vdf_status_t citadel_vdf_init(const citadel_vdf_config_t* config);

/*
 * Shut down the driver, release any XRT resources, clear internal buffers.
 * Safe to call multiple times.
 */
void citadel_vdf_shutdown(void);

/* ========================================================================= */
/* VDF operations                                                             */
/* ========================================================================= */

/*
 * Evaluate the VDF on `input[0..input_len]`.
 *
 * Writes the proof material into `result`. The `y_bytes`, `pi_bytes`,
 * and `l_bytes` pointers in `result` point into driver-owned memory
 * that remains valid until the next call.
 *
 * Latency is measured wall-clock time. On the mock backend, `compute_ns`
 * is dominated by `montgomery_modpow` on 2048-bit inputs — this is
 * *real* compute and takes ~100-500 ms for T=2^20 on a modern CPU. On
 * XRT, `compute_ns` includes PCIe transfer + kernel execution + result
 * transfer; it should be < 1 ms for T=2^20 on an Alveo U250.
 */
citadel_vdf_status_t citadel_vdf_evaluate(
    const uint8_t* input,
    size_t input_len,
    citadel_vdf_result_t* result
);

/*
 * Verify a VDF proof.
 *
 * The verifier needs only the original input and the proof material
 * from `result`. `out_ok` is set to 1 on success, 0 on failure. The
 * function returns CITADEL_VDF_OK if verification *ran* (whether the
 * proof was valid or not); the result is in `*out_ok`.
 */
citadel_vdf_status_t citadel_vdf_verify(
    const uint8_t* input,
    size_t input_len,
    const citadel_vdf_result_t* proof,
    int* out_ok
);

/* ========================================================================= */
/* Introspection                                                              */
/* ========================================================================= */

/*
 * Return the backend currently in use: 0 = mock, 1 = xrt.
 * Returns -1 if the driver has not been initialized.
 */
int citadel_vdf_backend(void);

/*
 * Return the pipeline latency predicted by Eq. 14:
 *     t_latency = ceil(T / k) * t_clk
 * with t_clk = 5 ns (200 MHz). Returns 0 if not initialized.
 *
 * This is the *model* latency, not the *measured* latency. It is what
 * the benchmark script reports as "modelled" in `benchmark.md`.
 */
uint64_t citadel_vdf_model_latency_ns(void);

/*
 * Return a human-readable version string ("citadel-fpga-vdf/0.1.0").
 * Static lifetime; do not free.
 */
const char* citadel_vdf_version(void);

#ifdef __cplusplus
}
#endif

#endif /* CITADEL_FPGA_VDF_H */

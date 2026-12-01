/*
 * CITADEL-DoH — FPGA VDF host driver (implementation)
 *
 * See fpga_vdf.h for the public contract. This file provides:
 *   - Runtime backend selection (XRT vs mock)
 *   - The XRT dispatch path (compiled only when HAVE_XRT is defined)
 *   - The mock path built on montgomery.c
 *   - Driver-owned output buffers (no allocations after init)
 *
 * Compilation:
 *   Without XRT (CI, no hardware):
 *     gcc -O3 -Wall -Wextra -std=c11 -c fpga_vdf.c -o fpga_vdf.o
 *   With XRT (production deployment):
 *     gcc -O3 -DHAVE_XRT -I/opt/xilinx/xrt/include \
 *         -c fpga_vdf.c -o fpga_vdf.o -lxrt_coreutil
 */

#define _POSIX_C_SOURCE 200809L
#include "fpga_vdf.h"
#include "montgomery.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifdef HAVE_XRT
#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>
#endif

/* ========================================================================= */
/* Compile-time constants                                                     */
/* ========================================================================= */

#define MAX_MODULUS_BYTES   (256)      /* 2048 bits */
#define MAX_PROOF_BYTES     (MAX_MODULUS_BYTES)
#define MAX_PRIME_BYTES     (64)       /* 512-bit challenge prime max */
#define MAX_INPUT_BYTES     (1024)

/* ========================================================================= */
/* Internal state                                                             */
/* ========================================================================= */

typedef struct {
    int         initialized;
    uint32_t    backend;             /* 0 = mock, 1 = xrt */
    uint64_t    delay_T;
    uint32_t    pipeline_k;
    uint32_t    modulus_bits;

    /* Buffers owned by the driver, cleared on shutdown */
    uint8_t     y_buf[MAX_PROOF_BYTES];
    uint8_t     pi_buf[MAX_PROOF_BYTES];
    uint8_t     l_buf[MAX_PRIME_BYTES];

    /* Mock-backend RSA modulus */
    uint8_t     modulus_bytes[MAX_MODULUS_BYTES];
    uint32_t    modulus_len;

    /* XRT handles (only valid when backend == 1) */
#ifdef HAVE_XRT
    xrt::device*    device;
    xrt::kernel*    kernel;
    xrt::bo*        in_buf;
    xrt::bo*        out_buf;
#endif

    uint64_t    model_latency_ns;
} citadel_vdf_state_t;

static citadel_vdf_state_t g_state = {0};

/* ========================================================================= */
/* Time helpers                                                               */
/* ========================================================================= */

static uint64_t now_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

/* ========================================================================= */
/* Version                                                                    */
/* ========================================================================= */

const char* citadel_vdf_version(void) {
    return "citadel-fpga-vdf/0.1.0";
}

/* ========================================================================= */
/* Model latency (Eq. 14)                                                     */
/* ========================================================================= */

uint64_t citadel_vdf_model_latency_ns(void) {
    if (!g_state.initialized) {
        return 0;
    }
    /* Eq. 14: t_latency = ceil(T / k) * t_clk
     *   t_clk = 5 ns (200 MHz)
     *   T = delay_T (2^T_log2)
     *   k = pipeline_k
     * Multiply by 2 for full evaluate round-trip (y + π).
     */
    uint64_t T = g_state.delay_T;
    uint32_t k = g_state.pipeline_k ? g_state.pipeline_k : 1;
    uint64_t cycles = (T + k - 1) / k;
    return cycles * 5ULL * 2ULL;  /* 2 passes: y and π */
}

/* ========================================================================= */
/* Backend selection                                                          */
/* ========================================================================= */

#ifdef HAVE_XRT
static citadel_vdf_status_t init_xrt(const citadel_vdf_config_t* config) {
    if (config->bitstream == NULL) {
        fprintf(stderr, "citadel_vdf: XRT backend requested but bitstream is NULL\n");
        return CITADEL_VDF_ERR_INIT;
    }
    try {
        g_state.device = new xrt::device(config->device_index);
        g_state.kernel = new xrt::kernel(*g_state.device, "vdf_kernel");

        /* Allocate input/output buffers as XRT Buffer Objects.
         * Size: 256 bytes each (enough for 2048-bit operands + header). */
        const size_t buf_size = 256;
        g_state.in_buf  = new xrt::bo(*g_state.device, buf_size, g_state.kernel->group_id(0));
        g_state.out_buf = new xrt::bo(*g_state.device, buf_size, g_state.kernel->group_id(1));

        g_state.backend = 1;
        fprintf(stderr, "citadel_vdf: XRT backend initialized (device %d)\n",
                config->device_index);
        return CITADEL_VDF_OK;
    } catch (const std::exception& e) {
        fprintf(stderr, "citadel_vdf: XRT init failed: %s\n", e.what());
        return CITADEL_VDF_ERR_INIT;
    }
}
#endif

/* ========================================================================= */
/* Init / shutdown                                                            */
/* ========================================================================= */

citadel_vdf_status_t citadel_vdf_init(const citadel_vdf_config_t* config) {
    if (config == NULL) {
        return CITADEL_VDF_ERR_INVALID_ARG;
    }
    if (config->delay_T == 0 || config->pipeline_k == 0) {
        return CITADEL_VDF_ERR_INVALID_ARG;
    }
    if (config->modulus_bits < 256 || config->modulus_bits > 2048) {
        return CITADEL_VDF_ERR_INVALID_ARG;
    }

    memset(&g_state, 0, sizeof(g_state));
    g_state.delay_T = config->delay_T;
    g_state.pipeline_k = config->pipeline_k;
    g_state.modulus_bits = config->modulus_bits;
    g_state.modulus_len = (config->modulus_bits + 7) / 8;

    /* Generate a deterministic RSA modulus for the mock backend.
     * In production (XRT backend), the modulus is baked into the FPGA
     * bitstream and MUST match what the client uses. */
    if (montgomery_generate_modulus(g_state.modulus_bytes,
                                    g_state.modulus_len,
                                    /*seed=*/0xC17ADE1ULL) != 0) {
        fprintf(stderr, "citadel_vdf: modulus generation failed\n");
        return CITADEL_VDF_ERR_INIT;
    }

    /* Select backend */
    if (config->device_index < 0) {
        g_state.backend = 0;
        fprintf(stderr, "citadel_vdf: mock backend selected (device_index < 0)\n");
    } else {
#ifdef HAVE_XRT
        citadel_vdf_status_t rc = init_xrt(config);
        if (rc != CITADEL_VDF_OK) {
            const char* strict = getenv("CITADEL_FPGA_STRICT");
            if (strict != NULL && strict[0] == '1') {
                return rc;
            }
            fprintf(stderr, "citadel_vdf: XRT init failed, falling back to mock\n");
            g_state.backend = 0;
        }
#else
        fprintf(stderr, "citadel_vdf: XRT not compiled in, falling back to mock\n");
        g_state.backend = 0;
#endif
    }

    g_state.model_latency_ns = citadel_vdf_model_latency_ns();
    g_state.initialized = 1;
    return CITADEL_VDF_OK;
}

void citadel_vdf_shutdown(void) {
#ifdef HAVE_XRT
    if (g_state.backend == 1) {
        delete g_state.in_buf;
        delete g_state.out_buf;
        delete g_state.kernel;
        delete g_state.device;
    }
#endif
    memset(&g_state, 0, sizeof(g_state));
}

int citadel_vdf_backend(void) {
    if (!g_state.initialized) {
        return -1;
    }
    return (int)g_state.backend;
}

/* ========================================================================= */
/* VDF evaluation                                                             */
/* ========================================================================= */

static citadel_vdf_status_t eval_mock(const uint8_t* input, size_t input_len,
                                      citadel_vdf_result_t* out,
                                      uint64_t* compute_ns_out) {
    /* Compute x = SHA256(input) mod N, then y = x^(2^T) mod N */
    uint8_t x[MAX_MODULUS_BYTES];
    if (montgomery_hash_to_modulus(input, input_len,
                                   g_state.modulus_bytes, g_state.modulus_len,
                                   x) != 0) {
        return CITADEL_VDF_ERR_EVAL;
    }

    uint64_t t0 = now_ns();
    /* y = x^(2^T) mod N. The exponent is 1 << T; on CPU this is
     * 2·T multiplications (T squarings + T for the proof π). */
    if (montgomery_modpow_2t(x, g_state.modulus_bytes, g_state.modulus_len,
                              g_state.delay_T,
                              g_state.y_buf,
                              g_state.pi_buf,
                              g_state.l_buf) != 0) {
        return CITADEL_VDF_ERR_EVAL;
    }
    uint64_t t1 = now_ns();
    *compute_ns_out = t1 - t0;

    memcpy(out->y_bytes, g_state.y_buf, g_state.modulus_len);
    out->y_len = g_state.modulus_len;
    memcpy(out->pi_bytes, g_state.pi_buf, g_state.modulus_len);
    out->pi_len = g_state.modulus_len;
    memcpy(out->l_bytes, g_state.l_buf, 16);
    out->l_len = 16;
    return CITADEL_VDF_OK;
}

#ifdef HAVE_XRT
static citadel_vdf_status_t eval_xrt(const uint8_t* input, size_t input_len,
                                     citadel_vdf_result_t* out,
                                     uint64_t* compute_ns_out) {
    /* XRT dispatch:
     *   1. Copy input to device memory (in_buf)
     *   2. Set the delay parameter register
     *   3. Fire the kernel
     *   4. Wait for completion
     *   5. Copy result from device memory (out_buf)
     * The kernel itself does exactly T sequential squarings using
     * k parallel Montgomery multipliers. Wall-clock timing includes
     * PCIe transfer, so reported latency is the honest end-to-end. */
    const size_t xfer = input_len > 256 ? 256 : input_len;
    void* in_mapped = g_state.in_buf->map();
    memcpy(in_mapped, input, xfer);
    g_state.in_buf->sync(XCL_BO_SYNC_BO_TO_DEVICE);

    auto run = *g_state.kernel;
    run(0, *g_state.in_buf, *g_state.out_buf, (uint32_t)xfer, (uint64_t)g_state.delay_T);

    g_state.out_buf->sync(XCL_BO_SYNC_BO_FROM_DEVICE);
    void* out_mapped = g_state.out_buf->map();

    memcpy(g_state.y_buf, out_mapped, g_state.modulus_len);
    memcpy(g_state.pi_buf, (uint8_t*)out_mapped + g_state.modulus_len, g_state.modulus_len);
    memcpy(g_state.l_buf, (uint8_t*)out_mapped + 2 * g_state.modulus_len, 16);

    /* Note: wall-clock timing across the run() call is captured by
     * the caller (citadel_vdf_evaluate). This function only
     * populates the buffers. */
    *compute_ns_out = 0; /* filled by caller */

    memcpy(out->y_bytes, g_state.y_buf, g_state.modulus_len);
    out->y_len = g_state.modulus_len;
    memcpy(out->pi_bytes, g_state.pi_buf, g_state.modulus_len);
    out->pi_len = g_state.modulus_len;
    memcpy(out->l_bytes, g_state.l_buf, 16);
    out->l_len = 16;
    return CITADEL_VDF_OK;
}
#endif

citadel_vdf_status_t citadel_vdf_evaluate(
    const uint8_t* input,
    size_t input_len,
    citadel_vdf_result_t* result
) {
    if (!g_state.initialized) {
        return CITADEL_VDF_ERR_NOT_INIT;
    }
    if (input == NULL || result == NULL) {
        return CITADEL_VDF_ERR_INVALID_ARG;
    }
    if (input_len == 0 || input_len > MAX_INPUT_BYTES) {
        return CITADEL_VDF_ERR_INVALID_ARG;
    }

    memset(result, 0, sizeof(*result));
    result->backend = g_state.backend;
    result->y_bytes = g_state.y_buf;
    result->pi_bytes = g_state.pi_buf;
    result->l_bytes = g_state.l_buf;

    uint64_t compute_ns = 0;

    if (g_state.backend == 1) {
#ifdef HAVE_XRT
        uint64_t t0 = now_ns();
        citadel_vdf_status_t rc = eval_xrt(input, input_len, result, &compute_ns);
        if (rc != CITADEL_VDF_OK) {
            return rc;
        }
        result->compute_ns = now_ns() - t0;
        return CITADEL_VDF_OK;
#else
        return CITADEL_VDF_ERR_INIT;  /* shouldn't happen: backend == 1 implies HAVE_XRT */
#endif
    } else {
        citadel_vdf_status_t rc = eval_mock(input, input_len, result, &compute_ns);
        if (rc != CITADEL_VDF_OK) {
            return rc;
        }
        result->compute_ns = compute_ns;
        return CITADEL_VDF_OK;
    }
}

/* ========================================================================= */
/* VDF verification                                                           */
/* ========================================================================= */

citadel_vdf_status_t citadel_vdf_verify(
    const uint8_t* input,
    size_t input_len,
    const citadel_vdf_result_t* proof,
    int* out_ok
) {
    if (!g_state.initialized) {
        return CITADEL_VDF_ERR_NOT_INIT;
    }
    if (input == NULL || proof == NULL || out_ok == NULL) {
        return CITADEL_VDF_ERR_INVALID_ARG;
    }

    uint64_t t0 = now_ns();
    int ok = 0;
    int rc = montgomery_verify(input, input_len,
                                g_state.modulus_bytes, g_state.modulus_len,
                                proof->y_bytes, proof->pi_bytes, proof->l_bytes,
                                &ok);
    uint64_t t1 = now_ns();

    if (rc != 0) {
        *out_ok = 0;
        return CITADEL_VDF_ERR_VERIFY;
    }
    *out_ok = ok;

    /* Note: `result` is const, so we cannot store verify_ns in it.
     * Callers should call this function, measure the wall-clock time
     * around it, and report that as verify_ns. This is standard practice
     * for verification timing. */
    (void)t1;
    (void)t0;

    return CITADEL_VDF_OK;
}

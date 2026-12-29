#pragma once

// Included at the end of tests/test-backend-ops/common.h: what the fork's test cases share.

#include "ggml-alloc.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

// a fork test that lives in the file of group G, whatever its output op is (test-backend-ops --check-groups)
template <test_group G>
struct fork_test_case : public test_case {
    test_group group(ggml_tensor *) override { return G; }
};

// Count of runs of the CUDA Q8_0 SoA path `name` on backend, or -1 when the backend has
// no enabled SoA path (not CUDA, GGML_CUDA_Q8_0_SOA=0, more than one CUDA device, devices other than sm_120 and GB10).
inline int64_t soa_path_counter(ggml_backend_t backend, const char * name) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg == nullptr) {
        return -1;
    }
    using soa_counter_t = int64_t (*)(ggml_backend_t, const char *);
    auto fn = (soa_counter_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_soa_counter");
    return fn ? fn(backend, name) : -1;
}

// Count of runs of the CUDA int8 Q4_K GEMM path `name` ("gemm", "ffn", "ffn_f16", "swiglu"), or -1 when the backend
// has no enabled int8 Q4_K GEMM (not CUDA, not GB10 or sm_120, or GGML_CUDA_Q4K_SOA=0).
inline int64_t q4k_path_counter(ggml_backend_t backend, const char * name) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg == nullptr) {
        return -1;
    }
    using q4k_counter_t = int64_t (*)(ggml_backend_t, const char *);
    auto fn = (q4k_counter_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_q4k_counter");
    return fn ? fn(backend, name) : -1;
}

// The fused Q4_K/Q6_K f16 GEMM's minimum batch on GB10 (kqf16.cu ggml_cuda_kqf16_min_ne11), hard-coded so that a
// gate regression fails the route cases: Q6_K from 256 tokens for 2048+ weight rows and from 1536 below, Q4_K from 2048.
inline int64_t kqf16_gb10_min_ne11(ggml_type type, int64_t rows) {
    return type == GGML_TYPE_Q6_K ? (rows >= 2048 ? 256 : 1536) : 2048;
}

// The int8 Q4_K GEMM's minimum batch (mmq-q4k-gemm.cu ggml_cuda_q4k_gemm_shape_ok).
inline int64_t q4k_min_ne11() {
    const char * env = getenv("GGML_CUDA_Q4K_SOA_MIN_NE11");
    return env ? std::max<int64_t>(std::atoll(env), 128) : 256;
}

// 1 when a t-token batch on an n x k Q8_0 weight takes the CUDA SoA GEMM on backend (the minimum batch and the
// ragged-batch rule are per device), 0 when it does not, -1 when the backend has no enabled SoA path.
inline int64_t soa_gemm_takes(ggml_backend_t backend, int64_t n, int64_t k, int64_t t) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg == nullptr) {
        return -1;
    }
    using soa_takes_t = int64_t (*)(ggml_backend_t, int64_t, int64_t, int64_t);
    auto fn = (soa_takes_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_soa_gemm_takes");
    return fn ? fn(backend, n, k, t) : -1;
}

// CUDA K-quant MUL_MAT route counter `name` on backend (ggml_backend_cuda_kq_route_counter: "mmq", "kqf16", "dequant",
// "gb10", "sm120", "kqf16_on", "nsm", "q8soa_build", "kqf16_build"), or -1 when the backend is not CUDA.
inline int64_t cuda_kq_route_counter(ggml_backend_t backend, const char * name) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg == nullptr) {
        return -1;
    }
    using kq_route_counter_t = int64_t (*)(ggml_backend_t, const char *);
    auto fn = (kq_route_counter_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_kq_route_counter");
    return fn ? fn(backend, name) : -1;
}

// Tiles the CUDA fused gate/up MMQ would launch for a t-token batch on an n-row weight of `type`
// (ggml_backend_cuda_mmq_fusion_tiles), 0 when no tile width fits, or -1 when the backend is not CUDA.
inline int64_t cuda_mmq_fusion_tiles(ggml_backend_t backend, ggml_type type, int64_t n, int64_t t) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg == nullptr) {
        return -1;
    }
    using mmq_fusion_tiles_t = int64_t (*)(ggml_backend_t, int, int64_t, int64_t);
    auto fn = (mmq_fusion_tiles_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_mmq_fusion_tiles");
    return fn ? fn(backend, (int) type, n, t) : -1;
}

// The fused gate/up MMQ runs one block per tile with no stream-k split, so the CUDA dispatch takes it only when its
// tiles fill whole waves of the device's SMs to at least 90% (ggml_cuda_mmq_fusion_is_efficient); otherwise gate and
// up run as two plain MMQs. Hard-coded so that a change of the rule fails the route checks.
inline constexpr bool mmq_fusion_fills_waves(int64_t ntiles, int64_t nsm) {
    return ntiles > 0 && nsm > 0 && 100 * ntiles / (nsm * ((ntiles + nsm - 1) / nsm)) >= 90;
}
// The test_mul_mat_q8_0_soa_ffn cases on the sm_120 SKUs (RTX PRO 4000 70 SMs, RTX 5080 84, RTX 5090 170,
// RTX PRO 6000 188), with 64-row tiles: n_ff = 4096 at t = 2044 (128-token tiles) is 16 x 64 = 1024 tiles,
// n_ff = 12032 and 8960 at t = 64 (one token tile) are 188 and 140.
static_assert( mmq_fusion_fills_waves(1024,  70) &&  mmq_fusion_fills_waves(1024,  84) &&
              !mmq_fusion_fills_waves(1024, 170) &&  mmq_fusion_fills_waves(1024, 188), "1024 tiles: 97/93/86/90%");
static_assert(!mmq_fusion_fills_waves( 188,  70) && !mmq_fusion_fills_waves( 188,  84) &&
              !mmq_fusion_fills_waves( 188, 170) &&  mmq_fusion_fills_waves( 188, 188), "188 tiles: 89/74/55/100%");
static_assert( mmq_fusion_fills_waves( 140,  70) && !mmq_fusion_fills_waves( 140,  84) &&
              !mmq_fusion_fills_waves( 140, 170) && !mmq_fusion_fills_waves( 140, 188), "140 tiles: 100/83/82/74%");

// GGML_TEST_Q4K_REQUIRED set and backend on GB10 or sm_120 (the GEMM's default archs): a case that checks the int8
// Q4_K GEMM fails, instead of being not supported, when the GEMM is disabled, so a ctest that sets it cannot pass with
// the path off.
inline bool q4k_required(ggml_backend_t backend) {
    return getenv("GGML_TEST_Q4K_REQUIRED") != nullptr &&
        (cuda_kq_route_counter(backend, "gb10") == 1 || cuda_kq_route_counter(backend, "sm120") == 1);
}

// Whether the int8 Q4_K GEMM takes a t-token batch on backend, weight shape aside: t >= q4k_min_ne11() and, on
// sm_120, every 2048-token launch whole (t a multiple of 2048), so a ragged tail such as the 952 tokens of a
// 3000-token batch keeps the batch on master's route. GGML_CUDA_Q4K_SOA_MIN_SLICE (a non-negative decimal integer)
// replaces the smallest launch allowed: 2048 on sm_120, 0 elsewhere. Hard-coded here (not read from
// gemm-ring-gate.h) so a gate regression fails the route cases.
inline bool q4k_takes_batch(ggml_backend_t backend, int64_t t) {
    if (t < q4k_min_ne11()) {
        return false;
    }
    int64_t min_slice = cuda_kq_route_counter(backend, "sm120") == 1 ? 2048 : 0;
    if (const char * env = getenv("GGML_CUDA_Q4K_SOA_MIN_SLICE"); env != nullptr && env[0] != '\0') {
        char * end = nullptr;
        const long long v = std::strtoll(env, &end, 10);
        if (end != env && *end == '\0' && v >= 0) {
            min_slice = v;
        }
    }
    return (t % 2048 == 0 ? 2048 : t % 2048) >= min_slice;
}

// How often the CUDA graph fusion `name` ran on backend (ggml_backend_cuda_fusion_counter), or -1 when the backend is
// not CUDA.
inline int64_t cuda_fusion_counter(ggml_backend_t backend, const char * name) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg == nullptr) {
        return -1;
    }
    using fusion_counter_t = int64_t (*)(ggml_backend_t, const char *);
    auto fn = (fusion_counter_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_fusion_counter");
    return fn ? fn(backend, name) : -1;
}

// Whether a t-token batch on an n x k Q8_0 weight must take the CUDA SoA GEMM: -1 when the backend has no enabled SoA
// path, otherwise 0 below one 128-token tile on every device, and without a GGML_CUDA_Q8_0_SOA_GEMM_*_NE11 override
// the rule each default ships, hard-coded so that a gating regression fails the route checks instead of moving their
// expectation: on GB10 from 256 tokens on weights of 2048+ rows, from 2048 below, any t padded to whole tiles; on
// sm_120 from 2048 tokens in whole 128-token tiles. Elsewhere it is the device's gate.
inline int64_t soa_gemm_expected(ggml_backend_t backend, int64_t n, int64_t k, int64_t t) {
    const int64_t takes = soa_gemm_takes(backend, n, k, t);
    if (takes < 0) {
        return takes;
    }
    if (t < 128) {
        return 0;
    }
    const bool gb10 = cuda_kq_route_counter(backend, "gb10") == 1;
    const bool sm120 = cuda_kq_route_counter(backend, "sm120") == 1;
    if ((!gb10 && !sm120) || getenv("GGML_CUDA_Q8_0_SOA_GEMM_MIN_NE11") != nullptr ||
            getenv("GGML_CUDA_Q8_0_SOA_GEMM_MAX_NE11") != nullptr) {
        return takes;
    }
    const bool shape_ok = k % 512 == 0 && n % 256 == 0 && k / 32 <= 1024;
    if (sm120) {
        return shape_ok && t >= 2048 && t % 128 == 0 ? 1 : 0;
    }
    return shape_ok && t >= (n >= 2048 ? 256 : 2048) ? 1 : 0;
}

// True when the backend is the only CUDA device and is sm_120 or GB10, the build can run the default-on path there
// (route counter `build`: no FORCE_CUBLAS, no FORCE_MMQ for the fused GEMM, an sm_80+ image) and the environment
// leaves the path at its default (`env` unset or empty): the path must then be enabled, and a case that needs it
// fails instead of being reported as not supported.
inline bool cuda_default_on_expected(ggml_backend_t backend, const char * env, const char * build) {
    const char * v = getenv(env);
    if (v != nullptr && v[0] != '\0') {
        return false;
    }
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg == nullptr || ggml_backend_reg_dev_count(reg) != 1) {
        return false;
    }
    if (cuda_kq_route_counter(backend, build) != 1) {
        return false;
    }
    return cuda_kq_route_counter(backend, "gb10") == 1 || cuda_kq_route_counter(backend, "sm120") == 1;
}

// Encode count of the Metal decode fusion `name` on backend (ggml_backend_metal_fusion_counter: "mm_add", "add_rms",
// "add_rms_mul"), or -1 when backend is not Metal or GGML_METAL_FUSION_DISABLE is set.
inline int64_t metal_fusion_counter(ggml_backend_t backend, const char * name) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg == nullptr) {
        return -1;
    }
    using fusion_counter_t = int64_t (*)(ggml_backend_t, const char *);
    auto fn = (fusion_counter_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_fusion_counter");
    return fn ? fn(backend, name) : -1;
}

// Encode count of the Metal int8 Q8_0 path `name` on backend (ggml_backend_metal_q8i_counter: "gemm", "glu",
// "glu_size", "glu_overlap"), or -1 when the path is disabled (not Metal, GGML_METAL_Q8_0_INT8 unset, self-test
// failed, or GGML_METAL_Q8_0_INT8_GLU=0 for the glu counters).
inline int64_t metal_q8i_counter(ggml_backend_t backend, const char * name) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg == nullptr) {
        return -1;
    }
    using q8i_counter_t = int64_t (*)(ggml_backend_t, const char *);
    auto fn = (q8i_counter_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_q8i_counter");
    return fn ? fn(backend, name) : -1;
}

// Encode count of the Metal Q4_K/Q6_K/Q8_0 tensor GEMM for weight type on backend (ggml_backend_metal_q4kt_counter),
// or -1 when that path is off (not Metal, no tensor API, or GGML_METAL_Q4K_TENSOR / GGML_METAL_Q8_0_TENSOR = 0).
inline int64_t metal_q4kt_counter(ggml_backend_t backend, ggml_type type) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg == nullptr) {
        return -1;
    }
    using q4kt_counter_t = int64_t (*)(ggml_backend_t, ggml_type);
    auto fn = (q4kt_counter_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_metal_q4kt_counter");
    return fn ? fn(backend, type) : -1;
}

// 1 when the backend routes such a MUL_MAT to the kernel, 0 when not, -1 off CUDA.
inline int64_t cuda_mmq_few_routed(ggml_backend_t backend, ggml_type type, int64_t k, int64_t m, int64_t n) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg == nullptr) {
        return -1;
    }
    using routed_t = int64_t (*)(ggml_backend_t, int, int64_t, int64_t, int64_t);
    auto fn = (routed_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_mmq_few_routed");
    return fn ? fn(backend, (int) type, k, m, n) : -1;
}

// Overrides the kernel's mode on the CUDA backend (0 off, -1 back to the environment); returns the previous override.
inline int cuda_mmq_few_set_mode(ggml_backend_t backend, int mode) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    using set_mode_t = int (*)(int);
    auto fn = reg ? (set_mode_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_mmq_few_set_mode") : nullptr;
    return fn ? fn(mode) : -1;
}

inline int cuda_prefer_fp32_acc_set(ggml_backend_t backend, int mode) {
    ggml_backend_dev_t dev = ggml_backend_get_device(backend);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    using set_mode_t = int (*)(int);
    auto fn = reg ? (set_mode_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cuda_prefer_fp32_acc_set") : nullptr;
    return fn ? fn(mode) : -1;
}

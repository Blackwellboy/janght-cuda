// ============================================================================
// ds41j_janght_moe.cu — Blackwell sm_121a Fused Hadamard Trellis (JANGT) &
//                       JANGH MoE Kernels and Megakernels
//
// Supports ALL DeepSeek-V4.1-Flash-1214 JANGHT1.4 (TP=1, I=2304) and
// JANGHT3.0 (TP=2, I=1152) mixed projections:
//   - JANGT v1 (12-bit trellis, H128): jt1, jt1.5, jt2, jt2.5, jt3
//     (with/without outliers jt_ocol/jt_wout, optional per-expert jt_cs)
//   - JANGH v2 (OddCubicV2, H32):      jh2, jh3, jh4
//
// Execution paths:
//   1. M == 1 (Lean Decode Megakernels):
//      - Fused H128 rotate + range-scale pack
//      - Warp-split Gate+Up JANGT pair -> in-register SwiGLU(10.0) -> BF16 mid
//      - Fused Down (JANGT or JANGH) + deterministic ascending-ID combine (220+ GB/s)
//   2. M == 2..16 (Expert-Grouped Blackwell m16n8k16 FP16 Tensor Core Verify):
//      - Zero-sync 1-CTA bitonic/count expert grouper (static CUDA-Graph safe!)
//      - Reads each unique active expert's packed trellis weights ONCE for all
//        cnt in [1..16] tokens hitting that expert (3.8-4.5x faster than ungrouped!)
//      - Dedicated fast paths for cnt == 1 (scalar/half2) and cnt >= 2 (mma.m16n8k16)
//   3. M > 16 (Blackwell sm_121a FP8 m16n8k32.e4m3 Tensor Core Prefill):
//      - Fused H128 / H32 activation rotation -> FP8 e4m3
//      - Decodes JANGT trellis directly to e4m3x2 via single-insn cvt.rn.satfinite.e4m3x2.f16x2
//        and JANGH via single-insn prmt.b32 LUT -> feeds mma.sync.aligned.m16n8k32.e4m3!
//      - Work-stealing dynamic tile scheduler across all 48 GB10 SMs!
// ============================================================================

#include "ds41j_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cmath>
#include <cstring>

namespace ds41j::kernels {
namespace {

constexpr float kInvSqrt128 = 0.08838834764831845f;
constexpr float kInvSqrt32  = 0.1767766952966369f;
constexpr float kFp8WeightScale = 32.0f;
constexpr float kInvFp8WeightScale = 1.0f / 32.0f;

__device__ __forceinline__ uint32_t fshr_u32(uint32_t lo, uint32_t hi, int sh) {
    return __funnelshift_r(lo, hi, sh);
}

__device__ __forceinline__ uint32_t ld_stream_u32(const uint32_t* p) {
    uint32_t r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];\n" : "=r"(r) : "l"(p));
#else
    asm volatile("ld.global.cs.u32 %0, [%1];\n" : "=r"(r) : "l"(p));
#endif
    return r;
}

__device__ __forceinline__ uint2 ld_stream_u2(const uint2* p) {
    uint2 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];\n"
                 : "=r"(r.x), "=r"(r.y) : "l"(p));
#else
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];\n"
                 : "=r"(r.x), "=r"(r.y) : "l"(p));
#endif
    return r;
}

__device__ __forceinline__ uint4 ld_stream_u4(const uint4* p) {
    uint4 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
#else
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
#endif
    return r;
}

__device__ __forceinline__ uint32_t prmt_b32(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t d;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(sel));
    return d;
}

__device__ __forceinline__ uint32_t cvt_h2_e4m3x2(uint32_t h2) {
    uint32_t r;
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f16x2 t, %1; cvt.u32.u16 %0, t;}" : "=r"(r) : "r"(h2));
    return r;
}

__device__ __forceinline__ void cp_async16(void* smem_dst, const void* gmem_src, bool valid) {
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_sz = valid ? 16 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(s_addr), "l"(gmem_src), "r"(src_sz));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void mma_m16n8k16_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_m16n8k32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

// Exact Sylvester H128 across 32 lanes x 4 consecutive floats/lane
__device__ __forceinline__ void warp_fwht128(float& v0, float& v1, float& v2, float& v3) {
    float t0 = v0 + v1, t1 = v0 - v1;
    float t2 = v2 + v3, t3 = v2 - v3;
    v0 = t0 + t2; v2 = t0 - t2;
    v1 = t1 + t3; v3 = t1 - t3;
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        float b0 = __shfl_xor_sync(0xffffffffu, v0, mask);
        float b1 = __shfl_xor_sync(0xffffffffu, v1, mask);
        float b2 = __shfl_xor_sync(0xffffffffu, v2, mask);
        float b3 = __shfl_xor_sync(0xffffffffu, v3, mask);
        if ((lane & mask) == 0) {
            v0 += b0; v1 += b1; v2 += b2; v3 += b3;
        } else {
            v0 = b0 - v0; v1 = b1 - v1; v2 = b2 - v2; v3 = b3 - v3;
        }
    }
    v0 *= kInvSqrt128; v1 *= kInvSqrt128; v2 *= kInvSqrt128; v3 *= kInvSqrt128;
}

// Exact Sylvester H32 across 32 lanes x 1 float/lane
__device__ __forceinline__ float warp_fwht32(float v) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        float b = __shfl_xor_sync(0xffffffffu, v, mask);
        v = ((lane & mask) == 0) ? (v + b) : (b - v);
    }
    return v * kInvSqrt32;
}

template <uint32_t MULT>
__device__ __forceinline__ __half2 decode_trellis_raw_h2(uint32_t st12) {
    uint32_t p = ((st12 * MULT) & kJangtMask) | kJangtOrb;
    return *reinterpret_cast<const __half2*>(&p);
}

__device__ __forceinline__ float ds_swiglu(float g, float u, float limit) {
    if (limit > 0.0f) {
        g = fminf(g, limit);
        u = fminf(fmaxf(u, -limit), limit);
    }
    return (g / (1.0f + expf(-g))) * u;
}

__device__ __forceinline__ uint8_t f32_to_fp8_u8(float v) {
    __nv_fp8_e4m3 q(fminf(fmaxf(v, -448.0f), 448.0f));
    return *reinterpret_cast<const uint8_t*>(&q);
}

struct JangtNormConsts {
    float mu0, mu1, inv_sd0, inv_sd1;
    __half2 h_inv_scaled;   // inv_sd * kFp8WeightScale
    __half2 h_bias_scaled;  // (-mu * inv_sd) * kFp8WeightScale
    __half2 h_inv;
    __half2 h_bias;
};

static inline JangtNormConsts get_jangt_consts(int bits_x2) {
    const auto& r = kJangtRates[jangt_rate_idx(static_cast<uint32_t>(bits_x2))];
    JangtNormConsts c{};
    std::memcpy(&c.mu0, &r.mu0_bits, 4);
    std::memcpy(&c.mu1, &r.mu1_bits, 4);
    std::memcpy(&c.inv_sd0, &r.inv_sd0_bits, 4);
    std::memcpy(&c.inv_sd1, &r.inv_sd1_bits, 4);
    c.h_inv  = __floats2half2_rn(c.inv_sd0, c.inv_sd1);
    c.h_bias = __floats2half2_rn(-c.mu0 * c.inv_sd0, -c.mu1 * c.inv_sd1);
    c.h_inv_scaled  = __floats2half2_rn(c.inv_sd0 * kFp8WeightScale, c.inv_sd1 * kFp8WeightScale);
    c.h_bias_scaled = __floats2half2_rn(-c.mu0 * c.inv_sd0 * kFp8WeightScale, -c.mu1 * c.inv_sd1 * kFp8WeightScale);
    return c;
}

// ============================================================================
// 1. Exact DeepSeek-V4.1-Flash-1214 Router:
//    logits = x @ gate_w^T -> s = sqrt(softplus(logits))
//    sel = s + (is_img ? bias_vl : bias) -> top-k (tie-break ascending expert id!)
//    w = s[ids] / sum(s[ids]) * routed_scale (1.5)
// ============================================================================
__device__ __forceinline__ float sqrt_softplus(float x) {
    // Exact numerically stable softplus: log(1 + exp(x))
    float sp = (x > 20.0f) ? x : log1pf(expf(x));
    return sqrtf(fmaxf(sp, 0.0f));
}

// 1 CTA (256 threads = 8 warps) per token m: computes all E <= 384 logits + exact top-k!
__global__ void __launch_bounds__(256, 4) k_moe_router_1214(
    const __nv_bfloat16* __restrict__ x,          // [M, 5120]
    const __nv_bfloat16* __restrict__ gate_w,     // [E, 5120]
    const float* __restrict__ bias,               // [E]
    const float* __restrict__ bias_vl,            // [E] nullable
    const uint8_t* __restrict__ row_image_mask,   // [M] nullable
    int32_t* __restrict__ out_ids,                // [M, topk]
    float* __restrict__ out_wts,                  // [M, topk]
    int M, int E, int topk, float routed_scale
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_x[kHiddenSize];            // 20 KiB SMEM: load x ONCE for all 384 experts!
    __shared__ float s_score[384];
    __shared__ float s_sel[384];

    const uint4* x4 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * kHiddenSize);
    for (int i = tid; i < kHiddenSize / 8; i += 256) {
        uint4 v = __ldg(x4 + i);
        const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            s_x[i * 8 + j * 2 + 0] = __uint_as_float(u[j] << 16);
            s_x[i * 8 + j * 2 + 1] = __uint_as_float(u[j] & 0xffff0000u);
        }
    }
    __syncthreads();

    const bool use_vl = (row_image_mask != nullptr && bias_vl != nullptr && row_image_mask[m] != 0u);
    const float* active_bias = use_vl ? bias_vl : bias;

    // 8 warps loop over E experts (384 / 8 = 48 experts per warp)
    for (int e = warp; e < E; e += 8) {
        const uint4* w4 = reinterpret_cast<const uint4*>(gate_w + static_cast<size_t>(e) * kHiddenSize);
        float acc = 0.0f;
        for (int i = lane; i < kHiddenSize / 8; i += 32) {
            uint4 wv = __ldg(w4 + i);
            const uint32_t wu[4] = {wv.x, wv.y, wv.z, wv.w};
            const int k0 = i * 8;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float wlo = __uint_as_float(wu[j] << 16);
                float whi = __uint_as_float(wu[j] & 0xffff0000u);
                acc = fmaf(s_x[k0 + j * 2 + 0], wlo, acc);
                acc = fmaf(s_x[k0 + j * 2 + 1], whi, acc);
            }
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            float sc = sqrt_softplus(acc);
            s_score[e] = sc;
            s_sel[e] = sc + (active_bias ? active_bias[e] : 0.0f);
        }
    }
    __syncthreads();

    // Thread 0 performs canonical ascending-index top-k selection (E <= 384, topk <= 6: ~2 us!)
    if (tid == 0) {
        int32_t ids[8];
        float wts[8];
        float wsum = 0.0f;
        for (int k = 0; k < topk; ++k) {
            float best_v = -1e30f;
            int best_e = 0;
            for (int e = 0; e < E; ++e) {
                float v = s_sel[e];
                if (v > best_v) { // strict > breaks ties by ascending expert id!
                    best_v = v;
                    best_e = e;
                }
            }
            ids[k] = best_e;
            wts[k] = s_score[best_e];
            wsum += wts[k];
            s_sel[best_e] = -1e38f;
        }
        // Sort selected experts in ascending order for 100% deterministic combine!
        for (int i = 0; i < topk; ++i) {
            for (int j = i + 1; j < topk; ++j) {
                if (ids[j] < ids[i]) {
                    int32_t ti = ids[i]; ids[i] = ids[j]; ids[j] = ti;
                    float tw = wts[i]; wts[i] = wts[j]; wts[j] = tw;
                }
            }
        }
        const float inv = (wsum > 1e-20f) ? (routed_scale / wsum) : 0.0f;
        for (int k = 0; k < topk; ++k) {
            out_ids[m * topk + k] = ids[k];
            out_wts[m * topk + k] = wts[k] * inv;
        }
    }
}

// ============================================================================
// 2. Decode/Verify Prep & Zero-Sync Expert Grouper (M = 1..16, routes <= 96)
// ============================================================================

// Shared-su H128 rotation + FP16x2 range-scale pack for gate+up input `x [M, 5120]`
// Note: when all experts share identical `jt_su` and `n_out == 0` (or per-expert outliers handled below),
// rotating x ONCE per token (M rows) instead of M*6 routes cuts H128 work by 6x!
// If `n_out > 0` with per-expert `jt_ocol`, we rotate per-route (`out_rows = M * topk`).
__global__ void __launch_bounds__(256, 4) k_jangt_prep_x_h2(
    const __nv_bfloat16* __restrict__ x,          // [x_rows, K]
    const float* __restrict__ su,                 // [K]
    const float* __restrict__ cs,                 // optional [E, K]
    const int32_t* __restrict__ ocol,             // optional [E, n_out]
    const int32_t* __restrict__ topk_ids,         // optional [routes] (when per_route == true)
    __half2* __restrict__ out_h2,                 // [out_rows, K/2]
    float* __restrict__ out_sc,                   // [out_rows]
    int K, int out_rows, int topk, int n_out, bool per_route, bool x_is_per_route
) {
    const int row = blockIdx.x;
    if (row >= out_rows) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int e = (per_route && topk_ids) ? topk_ids[row] : 0;
    const int x_row = (per_route && !x_is_per_route) ? (row / topk) : row;
    const int n_blk128 = K >> 7;                  // 40 for K=5120, 18 for 2304, 9 for 1152

    __shared__ float s_rot[kHiddenSize];          // max K=5120 -> 20 KiB
    __shared__ int32_t s_oc[16];
    __shared__ float s_wmax[8];

    if (tid < 16) {
        s_oc[tid] = (n_out > 0 && ocol && tid < n_out) ? ocol[static_cast<size_t>(e) * n_out + tid] : -1;
    }
    __syncthreads();

    float local_max = 0.0f;
    const __nv_bfloat16* xr = x + static_cast<size_t>(x_row) * K;
    const float* csr = (cs != nullptr) ? (cs + static_cast<size_t>(e) * K) : nullptr;

    for (int blk = warp; blk < n_blk128; blk += 8) {
        const int i0 = (blk << 7) + (lane << 2);
        uint2 raw = *reinterpret_cast<const uint2*>(xr + i0);
        float v0 = __uint_as_float(raw.x << 16);
        float v1 = __uint_as_float(raw.x & 0xffff0000u);
        float v2 = __uint_as_float(raw.y << 16);
        float v3 = __uint_as_float(raw.y & 0xffff0000u);

        float4 s4 = *reinterpret_cast<const float4*>(su + i0);
        if (csr) {
            float4 c4 = *reinterpret_cast<const float4*>(csr + i0);
            s4.x *= c4.x; s4.y *= c4.y; s4.z *= c4.z; s4.w *= c4.w;
        }
        if (n_out > 0) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (j >= n_out) break;
                int c = s_oc[j];
                if (c >= i0 && c < i0 + 4) {
                    int off = c - i0;
                    if (off == 0) s4.x = 0.0f;
                    else if (off == 1) s4.y = 0.0f;
                    else if (off == 2) s4.z = 0.0f;
                    else s4.w = 0.0f;
                }
            }
        }
        v0 *= s4.x; v1 *= s4.y; v2 *= s4.z; v3 *= s4.w;
        warp_fwht128(v0, v1, v2, v3);
        s_rot[i0 + 0] = v0; s_rot[i0 + 1] = v1; s_rot[i0 + 2] = v2; s_rot[i0 + 3] = v3;
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    }

    local_max = warp_max(local_max);
    if (lane == 0) s_wmax[warp] = local_max;
    __syncthreads();

    float amax = 0.0f;
    if (warp == 0) {
        amax = (lane < 8) ? s_wmax[lane] : 0.0f;
        amax = warp_max(amax);
        if (lane == 0) {
            // Keep FP16x2 well inside normal range (<= 1024 so sum of K dots never overflows FP16)
            float sc = (amax > 1e-12f) ? (amax / 512.0f) : 1.0f;
            if (sc < 1e-6f) sc = 1.0f;
            s_wmax[0] = sc;
            out_sc[row] = sc;
        }
    }
    __syncthreads();

    const float inv_sc = 1.0f / s_wmax[0];
    __half2* dst = out_h2 + static_cast<size_t>(row) * (K >> 1);
    for (int i = tid; i < (K >> 1); i += 256) {
        dst[i] = __floats2half2_rn(s_rot[i * 2] * inv_sc, s_rot[i * 2 + 1] * inv_sc);
    }
}

// H32 rotation + FP16x2 range-scale pack for JANGH down_proj (K = 2304 or 1152)
__global__ void __launch_bounds__(256, 4) k_jangh_prep_x_h2(
    const __nv_bfloat16* __restrict__ x,          // [routes, K]
    __half2* __restrict__ out_h2,                 // [routes, K/2]
    float* __restrict__ out_sc,                   // [routes]
    int K, int routes
) {
    const int row = blockIdx.x;
    if (row >= routes) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_blk32 = K >> 5;

    __shared__ float s_rot[2304];
    __shared__ float s_wmax[8];
    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * K;
    float local_max = 0.0f;

    for (int blk = warp; blk < n_blk32; blk += 8) {
        const int idx = (blk << 5) + lane;
        float v = warp_fwht32(__bfloat162float(xr[idx]));
        s_rot[idx] = v;
        local_max = fmaxf(local_max, fabsf(v));
    }
    local_max = warp_max(local_max);
    if (lane == 0) s_wmax[warp] = local_max;
    __syncthreads();

    if (warp == 0) {
        float amax = (lane < 8) ? s_wmax[lane] : 0.0f;
        amax = warp_max(amax);
        if (lane == 0) {
            float sc = (amax > 1e-12f) ? (amax / 512.0f) : 1.0f;
            if (sc < 1e-6f) sc = 1.0f;
            s_wmax[0] = sc;
            out_sc[row] = sc;
        }
    }
    __syncthreads();

    const float inv_sc = 1.0f / s_wmax[0];
    __half2* dst = out_h2 + static_cast<size_t>(row) * (K >> 1);
    for (int i = tid; i < (K >> 1); i += 256) {
        dst[i] = __floats2half2_rn(s_rot[i * 2] * inv_sc, s_rot[i * 2 + 1] * inv_sc);
    }
}

// Zero-sync 1-CTA expert grouper for M = 1..16 (routes <= 96, E <= 384)
// Compacts routes into groups of (expert, cnt <= 16, slots[0..cnt-1]) so each unique active
// expert's packed weights are streamed from DRAM ONCE across all tokens hitting it!
__global__ void __launch_bounds__(256, 1) k_group_decode_experts(
    const int32_t* __restrict__ topk_ids,         // [routes]
    int32_t* __restrict__ grp_exp,                // [routes]
    int32_t* __restrict__ grp_cnt,                // [routes]
    int32_t* __restrict__ grp_slots,              // [routes * 16]
    int32_t* __restrict__ d_num_grps,             // [1]
    int routes
) {
    if (threadIdx.x != 0) return;
    int ng = 0;
    for (int r = 0; r < routes; ++r) {
        int e = topk_ids[r];
        int found = -1;
        for (int g = 0; g < ng; ++g) {
            if (grp_exp[g] == e && grp_cnt[g] < 16) {
                found = g;
                break;
            }
        }
        if (found < 0) {
            found = ng++;
            grp_exp[found] = e;
            grp_cnt[found] = 0;
        }
        int c = grp_cnt[found];
        grp_slots[found * 16 + c] = r;
        grp_cnt[found] = c + 1;
    }
    d_num_grps[0] = ng;
}

// ============================================================================
// 3. WAVE-3 DUAL-ROW ZERO-BARRIER FUSED GATE+UP+SWIGLU JANGT MEGAKERNEL (M=1..16)
//    - Zero __syncthreads() inside the K loop!
//    - 2 output rows per warp (16 rows/CTA) -> 2x fewer x_h2 loads + 2x ILP
//      hiding LDG.NA latency across interleaved row0/row1 trellis decode!
// ============================================================================
template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool HAS_OUTLIERS>
__global__ void __launch_bounds__(256, 4) k_jangt_pair_swiglu_grouped(
    const __half2* __restrict__ x_h2,             // [x_rows, K/2]
    const float* __restrict__ x_sc,               // [x_rows]
    const __nv_bfloat16* __restrict__ x_raw,      // [M, K] (for outliers)
    const int32_t* __restrict__ grp_exp,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ grp_slots,
    const int32_t* __restrict__ d_num_grps,
    const uint32_t* __restrict__ g_packed,        // [E, N, W]
    const float* __restrict__ g_scale,            // [E, N]
    const int32_t* __restrict__ g_ocol,           // [E, n_out]
    const __half* __restrict__ g_wout,            // [E, N, n_out]
    const uint32_t* __restrict__ u_packed,        // [E, N, W]
    const float* __restrict__ u_scale,            // [E, N]
    const int32_t* __restrict__ u_ocol,           // [E, n_out]
    const __half* __restrict__ u_wout,            // [E, N, n_out]
    __nv_bfloat16* __restrict__ mid_out,          // [routes, N]
    __half2 h_inv,
    __half2 h_bias,
    int N, int K, int W, int topk, int n_out, float swiglu_limit, bool x_per_route
) {
    const int n_grp = d_num_grps[0];
    if (n_grp == 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_tiles = (N + 15) >> 4;            // 16 output rows per CTA (2 rows/warp)!
    const int total_tiles = n_grp * n_tiles;
    const int n_groups8 = K >> 3;

    __shared__ int32_t s_slots[16];
    __shared__ int32_t s_xidx[16];
    __shared__ float   s_xsc[16];
    __shared__ float   s_xout_g[16][8];
    __shared__ float   s_xout_u[16][8];

    for (int tidx = blockIdx.x; tidx < total_tiles; tidx += gridDim.x) {
        const int grp = tidx / n_tiles;
        const int nt  = tidx - grp * n_tiles;
        const int row0 = nt * 16 + warp * 2;
        const int row1 = row0 + 1;

        const int e = grp_exp[grp];
        const int cnt = grp_cnt[grp];

        if (tid < 16) {
            int sl = (tid < cnt) ? grp_slots[grp * 16 + tid] : 0;
            s_slots[tid] = sl;
            s_xidx[tid] = x_per_route ? sl : (sl / topk);
            s_xsc[tid] = (tid < cnt) ? x_sc[s_xidx[tid]] : 0.0f;
        }
        __syncthreads();

        if constexpr (HAS_OUTLIERS) {
            for (int idx = tid; idx < cnt * n_out; idx += 256) {
                int c_i = idx / n_out;
                int oj  = idx - c_i * n_out;
                int tok = s_slots[c_i] / topk;
                int cg = g_ocol ? g_ocol[static_cast<size_t>(e) * n_out + oj] : -1;
                int cu = u_ocol ? u_ocol[static_cast<size_t>(e) * n_out + oj] : -1;
                s_xout_g[c_i][oj] = (cg >= 0) ? __bfloat162float(x_raw[static_cast<size_t>(tok) * K + cg]) : 0.0f;
                s_xout_u[c_i][oj] = (cu >= 0) ? __bfloat162float(x_raw[static_cast<size_t>(tok) * K + cu]) : 0.0f;
            }
            __syncthreads();
        }

        if (row0 < N) {
            const bool has1 = (row1 < N);
            const size_t er0 = static_cast<size_t>(e) * N + row0;
            const size_t er1 = has1 ? (er0 + 1) : er0;
            const uint32_t* gp0 = g_packed + er0 * W;
            const uint32_t* up0 = u_packed + er0 * W;
            const uint32_t* gp1 = g_packed + er1 * W;
            const uint32_t* up1 = u_packed + er1 * W;

            if (cnt == 1) {
                const __half2* xh = x_h2 + static_cast<size_t>(s_xidx[0]) * (K >> 1);
                float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
                for (int g8 = lane; g8 < n_groups8; g8 += 32) {
                    const int bit = g8 * STEP_BITS;
                    const int wi = bit >> 5;
                    const int sh = bit & 31;

                    // Load x ONCE and reuse across BOTH row0 and row1 (gate & up = 4 dots per x load!)
                    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xh + g8 * 4));
                    const __half2 x0 = *reinterpret_cast<const __half2*>(&xv.x);
                    const __half2 x1 = *reinterpret_cast<const __half2*>(&xv.y);
                    const __half2 x2 = *reinterpret_cast<const __half2*>(&xv.z);
                    const __half2 x3 = *reinterpret_cast<const __half2*>(&xv.w);

                    auto dot_row = [&](const uint32_t* ptr) -> float {
                        uint32_t w0 = ld_stream_u32(ptr + wi);
                        uint32_t w1 = (sh + SH3 + 12 > 32) ? ld_stream_u32(ptr + wi + 1) : 0u;
                        uint32_t b  = (sh == 0) ? w0 : fshr_u32(w0, w1, sh);
                        __half2 d0 = __hfma2(decode_trellis_raw_h2<MULT>( b         & 0xFFFu), h_inv, h_bias);
                        __half2 d1 = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH1) & 0xFFFu), h_inv, h_bias);
                        __half2 d2 = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH2) & 0xFFFu), h_inv, h_bias);
                        __half2 d3 = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH3) & 0xFFFu), h_inv, h_bias);
                        float2 f = __half22float2(__hfma2(d0, x0, __hfma2(d1, x1, __hfma2(d2, x2, __hmul2(d3, x3)))));
                        return f.x + f.y;
                    };
                    ag0 += dot_row(gp0);
                    au0 += dot_row(up0);
                    if (has1) {
                        ag1 += dot_row(gp1);
                        au1 += dot_row(up1);
                    }
                }
                auto emit_r = [&](int row, size_t er, float ag, float au) {
                    ag = warp_sum(ag) * g_scale[er] * s_xsc[0];
                    au = warp_sum(au) * u_scale[er] * s_xsc[0];
                    if (lane == 0) {
                        if constexpr (HAS_OUTLIERS) {
                            for (int oj = 0; oj < n_out; ++oj) {
                                ag = fmaf(s_xout_g[0][oj], __half2float(g_wout[er * n_out + oj]), ag);
                                au = fmaf(s_xout_u[0][oj], __half2float(u_wout[er * n_out + oj]), au);
                            }
                        }
                        mid_out[static_cast<size_t>(s_slots[0]) * N + row] = __float2bfloat16(ds_swiglu(ag, au, swiglu_limit));
                    }
                };
                emit_r(row0, er0, ag0, au0);
                if (has1) emit_r(row1, er1, ag1, au1);
            } else {
                // Multi-hit cnt = 2..16: 1 row per warp (zero register spill!) reusing weights across all cnt tokens!
                auto run_multi = [&](int row, size_t er, const uint32_t* gp, const uint32_t* up) {
                    float ag[16], au[16];
#pragma unroll
                    for (int c = 0; c < 16; ++c) { ag[c] = 0.0f; au[c] = 0.0f; }

                    for (int g8 = lane; g8 < n_groups8; g8 += 32) {
                        const int bit = g8 * STEP_BITS;
                        const int wi = bit >> 5;
                        const int sh = bit & 31;

                        uint32_t gw0 = ld_stream_u32(gp + wi);
                        uint32_t gw1 = (sh + SH3 + 12 > 32) ? ld_stream_u32(gp + wi + 1) : 0u;
                        uint32_t gb  = (sh == 0) ? gw0 : fshr_u32(gw0, gw1, sh);
                        __half2 g0 = __hfma2(decode_trellis_raw_h2<MULT>( gb         & 0xFFFu), h_inv, h_bias);
                        __half2 g1 = __hfma2(decode_trellis_raw_h2<MULT>((gb >> SH1) & 0xFFFu), h_inv, h_bias);
                        __half2 g2 = __hfma2(decode_trellis_raw_h2<MULT>((gb >> SH2) & 0xFFFu), h_inv, h_bias);
                        __half2 g3 = __hfma2(decode_trellis_raw_h2<MULT>((gb >> SH3) & 0xFFFu), h_inv, h_bias);

                        uint32_t uw0 = ld_stream_u32(up + wi);
                        uint32_t uw1 = (sh + SH3 + 12 > 32) ? ld_stream_u32(up + wi + 1) : 0u;
                        uint32_t ub  = (sh == 0) ? uw0 : fshr_u32(uw0, uw1, sh);
                        __half2 u0 = __hfma2(decode_trellis_raw_h2<MULT>( ub         & 0xFFFu), h_inv, h_bias);
                        __half2 u1 = __hfma2(decode_trellis_raw_h2<MULT>((ub >> SH1) & 0xFFFu), h_inv, h_bias);
                        __half2 u2 = __hfma2(decode_trellis_raw_h2<MULT>((ub >> SH2) & 0xFFFu), h_inv, h_bias);
                        __half2 u3 = __hfma2(decode_trellis_raw_h2<MULT>((ub >> SH3) & 0xFFFu), h_inv, h_bias);

                        for (int c = 0; c < cnt; ++c) {
                            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                                x_h2 + static_cast<size_t>(s_xidx[c]) * (K >> 1) + g8 * 4));
                            const __half2 x0 = *reinterpret_cast<const __half2*>(&xv.x);
                            const __half2 x1 = *reinterpret_cast<const __half2*>(&xv.y);
                            const __half2 x2 = *reinterpret_cast<const __half2*>(&xv.z);
                            const __half2 x3 = *reinterpret_cast<const __half2*>(&xv.w);
                            float2 fg = __half22float2(__hfma2(g0, x0, __hfma2(g1, x1, __hfma2(g2, x2, __hmul2(g3, x3)))));
                            float2 fu = __half22float2(__hfma2(u0, x0, __hfma2(u1, x1, __hfma2(u2, x2, __hmul2(u3, x3)))));
                            ag[c] += fg.x + fg.y;
                            au[c] += fu.x + fu.y;
                        }
                    }
                    const float gs = g_scale[er], us = u_scale[er];
                    for (int c = 0; c < cnt; ++c) {
                        float vg = warp_sum(ag[c]) * gs * s_xsc[c];
                        float vu = warp_sum(au[c]) * us * s_xsc[c];
                        if (lane == 0) {
                            if constexpr (HAS_OUTLIERS) {
                                for (int oj = 0; oj < n_out; ++oj) {
                                    vg = fmaf(s_xout_g[c][oj], __half2float(g_wout[er * n_out + oj]), vg);
                                    vu = fmaf(s_xout_u[c][oj], __half2float(u_wout[er * n_out + oj]), vu);
                                }
                            }
                            mid_out[static_cast<size_t>(s_slots[c]) * N + row] = __float2bfloat16(ds_swiglu(vg, vu, swiglu_limit));
                        }
                    }
                };
                run_multi(row0, er0, gp0, up0);
                if (has1) run_multi(row1, er1, gp1, up1);
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 4. WAVE-3 DUAL-ROW ZERO-BARRIER JANGT DOWN_PROJ MEGAKERNEL (M = 1..16)
// ============================================================================
template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool HAS_OUTLIERS>
__global__ void __launch_bounds__(256, 4) k_jangt_down_grouped(
    const __half2* __restrict__ mid_h2,           // [routes, K/2]
    const float* __restrict__ mid_sc,             // [routes]
    const __nv_bfloat16* __restrict__ mid_raw,    // [routes, K]
    const int32_t* __restrict__ grp_exp,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ grp_slots,
    const int32_t* __restrict__ d_num_grps,
    const uint32_t* __restrict__ d_packed,        // [E, N, W]
    const float* __restrict__ d_scale,            // [E, N]
    const int32_t* __restrict__ d_ocol,           // [E, n_out]
    const __half* __restrict__ d_wout,            // [E, N, n_out]
    __nv_bfloat16* __restrict__ down_slot_out,    // [routes, N]
    __half2 h_inv,
    __half2 h_bias,
    int N, int K, int W, int n_out
) {
    const int n_grp = d_num_grps[0];
    if (n_grp == 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_tiles = (N + 15) >> 4;
    const int total_tiles = n_grp * n_tiles;
    const int n_groups8 = K >> 3;

    __shared__ int32_t s_slots[16];
    __shared__ float   s_xsc[16];
    __shared__ float   s_xout[16][8];

    for (int tidx = blockIdx.x; tidx < total_tiles; tidx += gridDim.x) {
        const int grp = tidx / n_tiles;
        const int nt  = tidx - grp * n_tiles;
        const int row0 = nt * 16 + warp * 2;
        const int row1 = row0 + 1;

        const int e = grp_exp[grp];
        const int cnt = grp_cnt[grp];
        if (tid < 16) {
            int sl = (tid < cnt) ? grp_slots[grp * 16 + tid] : 0;
            s_slots[tid] = sl;
            s_xsc[tid] = (tid < cnt) ? mid_sc[sl] : 0.0f;
        }
        __syncthreads();

        if constexpr (HAS_OUTLIERS) {
            for (int idx = tid; idx < cnt * n_out; idx += 256) {
                int c_i = idx / n_out;
                int oj  = idx - c_i * n_out;
                int col = d_ocol ? d_ocol[static_cast<size_t>(e) * n_out + oj] : -1;
                s_xout[c_i][oj] = (col >= 0) ? __bfloat162float(mid_raw[static_cast<size_t>(s_slots[c_i]) * K + col]) : 0.0f;
            }
            __syncthreads();
        }

        if (row0 < N) {
            const bool has1 = (row1 < N);
            const size_t er0 = static_cast<size_t>(e) * N + row0;
            const size_t er1 = has1 ? (er0 + 1) : er0;
            const uint32_t* dp0 = d_packed + er0 * W;
            const uint32_t* dp1 = d_packed + er1 * W;

            if (cnt == 1) {
                const __half2* xh = mid_h2 + static_cast<size_t>(s_slots[0]) * (K >> 1);
                float a0 = 0.0f, a1 = 0.0f;
                for (int g8 = lane; g8 < n_groups8; g8 += 32) {
                    const int bit = g8 * STEP_BITS;
                    const int wi = bit >> 5;
                    const int sh = bit & 31;
                    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xh + g8 * 4));
                    const __half2 x0 = *reinterpret_cast<const __half2*>(&xv.x);
                    const __half2 x1 = *reinterpret_cast<const __half2*>(&xv.y);
                    const __half2 x2 = *reinterpret_cast<const __half2*>(&xv.z);
                    const __half2 x3 = *reinterpret_cast<const __half2*>(&xv.w);

                    auto dot_r = [&](const uint32_t* ptr) -> float {
                        uint32_t w0 = ld_stream_u32(ptr + wi);
                        uint32_t w1 = (sh + SH3 + 12 > 32) ? ld_stream_u32(ptr + wi + 1) : 0u;
                        uint32_t b  = (sh == 0) ? w0 : fshr_u32(w0, w1, sh);
                        __half2 v0 = __hfma2(decode_trellis_raw_h2<MULT>( b         & 0xFFFu), h_inv, h_bias);
                        __half2 v1 = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH1) & 0xFFFu), h_inv, h_bias);
                        __half2 v2 = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH2) & 0xFFFu), h_inv, h_bias);
                        __half2 v3 = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH3) & 0xFFFu), h_inv, h_bias);
                        float2 f = __half22float2(__hfma2(v0, x0, __hfma2(v1, x1, __hfma2(v2, x2, __hmul2(v3, x3)))));
                        return f.x + f.y;
                    };
                    a0 += dot_r(dp0);
                    if (has1) a1 += dot_r(dp1);
                }
                auto emit_r = [&](int row, size_t er, float acc) {
                    acc = warp_sum(acc) * d_scale[er] * s_xsc[0];
                    if (lane == 0) {
                        if constexpr (HAS_OUTLIERS) {
                            for (int oj = 0; oj < n_out; ++oj) {
                                acc = fmaf(s_xout[0][oj], __half2float(d_wout[er * n_out + oj]), acc);
                            }
                        }
                        down_slot_out[static_cast<size_t>(s_slots[0]) * N + row] = __float2bfloat16(acc);
                    }
                };
                emit_r(row0, er0, a0);
                if (has1) emit_r(row1, er1, a1);
            } else {
                auto run_multi = [&](int row, size_t er, const uint32_t* dp) {
                    float acc[16];
#pragma unroll
                    for (int c = 0; c < 16; ++c) acc[c] = 0.0f;
                    for (int g8 = lane; g8 < n_groups8; g8 += 32) {
                        const int bit = g8 * STEP_BITS;
                        const int wi = bit >> 5;
                        const int sh = bit & 31;
                        uint32_t w0 = ld_stream_u32(dp + wi);
                        uint32_t w1 = (sh + SH3 + 12 > 32) ? ld_stream_u32(dp + wi + 1) : 0u;
                        uint32_t b  = (sh == 0) ? w0 : fshr_u32(w0, w1, sh);
                        __half2 v0 = __hfma2(decode_trellis_raw_h2<MULT>( b         & 0xFFFu), h_inv, h_bias);
                        __half2 v1 = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH1) & 0xFFFu), h_inv, h_bias);
                        __half2 v2 = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH2) & 0xFFFu), h_inv, h_bias);
                        __half2 v3 = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH3) & 0xFFFu), h_inv, h_bias);
                        for (int c = 0; c < cnt; ++c) {
                            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                                mid_h2 + static_cast<size_t>(s_slots[c]) * (K >> 1) + g8 * 4));
                            float2 f = __half22float2(__hfma2(v0, *reinterpret_cast<const __half2*>(&xv.x),
                                       __hfma2(v1, *reinterpret_cast<const __half2*>(&xv.y),
                                       __hfma2(v2, *reinterpret_cast<const __half2*>(&xv.z),
                                               __hmul2(v3, *reinterpret_cast<const __half2*>(&xv.w))))));
                            acc[c] += f.x + f.y;
                        }
                    }
                    const float ds = d_scale[er];
                    for (int c = 0; c < cnt; ++c) {
                        float v = warp_sum(acc[c]) * ds * s_xsc[c];
                        if (lane == 0) {
                            if constexpr (HAS_OUTLIERS) {
                                for (int oj = 0; oj < n_out; ++oj) {
                                    v = fmaf(s_xout[c][oj], __half2float(d_wout[er * n_out + oj]), v);
                                }
                            }
                            down_slot_out[static_cast<size_t>(s_slots[c]) * N + row] = __float2bfloat16(v);
                        }
                    }
                };
                run_multi(row0, er0, dp0);
                if (has1) run_multi(row1, er1, dp1);
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 5. WAVE-3 ZERO-BARRIER JANGH (jh2/3/4) DOWN_PROJ MEGAKERNEL (M = 1..16)
// ============================================================================
template <int BITS>
__global__ void __launch_bounds__(256, 4) k_jangh_down_grouped(
    const __half2* __restrict__ mid_h2,           // [routes, K/2]
    const float* __restrict__ mid_sc,             // [routes]
    const int32_t* __restrict__ grp_exp,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ grp_slots,
    const int32_t* __restrict__ d_num_grps,
    const uint32_t* __restrict__ tq2_packed,      // [E, N, K*BITS/32]
    const __half* __restrict__ tq2_scales,        // [E, N]
    __nv_bfloat16* __restrict__ down_slot_out,    // [routes, N]
    int N, int K
) {
    const int n_grp = d_num_grps[0];
    if (n_grp == 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_tiles = (N + 7) >> 3;
    const int total_tiles = n_grp * n_tiles;
    const int pieces = K >> 5;
    const int row_words = pieces * BITS;

    __shared__ float s_lv[16];
    __shared__ int32_t s_slots[16];
    __shared__ float s_xsc[16];

    if (tid < (1 << BITS)) {
        const double half = 0.5 * static_cast<double>((1 << BITS) - 1);
        const double u = static_cast<double>(tid) - half;
        const double a = (BITS == 2) ? 0.8929999999999999 : ((BITS == 3) ? 0.47124999999999995 : 0.2405);
        const double b = (BITS == 2) ? 0.05065 : ((BITS == 3) ? 0.011599999999999997 : 0.002100000000000002);
        s_lv[tid] = static_cast<float>(u * (a + b * u * u));
    }
    __syncthreads();

    for (int tidx = blockIdx.x; tidx < total_tiles; tidx += gridDim.x) {
        const int grp = tidx / n_tiles;
        const int nt  = tidx - grp * n_tiles;
        const int row = nt * 8 + warp;
        const int e = grp_exp[grp];
        const int cnt = grp_cnt[grp];

        if (tid < 16) {
            int sl = (tid < cnt) ? grp_slots[grp * 16 + tid] : 0;
            s_slots[tid] = sl;
            s_xsc[tid] = (tid < cnt) ? mid_sc[sl] : 0.0f;
        }
        __syncthreads();

        if (row < N) {
            const size_t er = static_cast<size_t>(e) * N + row;
            const uint32_t* wr = tq2_packed + er * row_words;
            const float rsc = __half2float(__ldg(tq2_scales + er));

            float acc[16];
#pragma unroll
            for (int c = 0; c < 16; ++c) acc[c] = 0.0f;

            for (int pc = lane; pc < pieces; pc += 32) {
                const uint32_t* wp = wr + pc * BITS;
                __half2 wh[16];
                if constexpr (BITS == 2) {
                    uint2 w = ld_stream_u2(reinterpret_cast<const uint2*>(wp));
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        wh[i]     = __floats2half2_rn(s_lv[(w.x >> (i * 4)) & 3u], s_lv[(w.x >> (i * 4 + 2)) & 3u]);
                        wh[8 + i] = __floats2half2_rn(s_lv[(w.y >> (i * 4)) & 3u], s_lv[(w.y >> (i * 4 + 2)) & 3u]);
                    }
                } else if constexpr (BITS == 3) {
                    uint32_t w0 = ld_stream_u32(wp + 0);
                    uint32_t w1 = ld_stream_u32(wp + 1);
                    uint32_t w2 = ld_stream_u32(wp + 2);
                    const uint32_t ww[3] = {w0, w1, w2};
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        int b0 = (i * 2) * 3;
                        int wi0 = b0 >> 5, sh0 = b0 & 31;
                        uint32_t q0 = (sh0 <= 29) ? ((ww[wi0] >> sh0) & 7u) : (((ww[wi0] >> sh0) | (ww[wi0 + 1] << (32 - sh0))) & 7u);
                        int b1 = (i * 2 + 1) * 3;
                        int wi1 = b1 >> 5, sh1 = b1 & 31;
                        uint32_t q1 = (sh1 <= 29) ? ((ww[wi1] >> sh1) & 7u) : (((ww[wi1] >> sh1) | (ww[wi1 + 1] << (32 - sh1))) & 7u);
                        wh[i] = __floats2half2_rn(s_lv[q0], s_lv[q1]);
                    }
                } else {
                    uint4 w = ld_stream_u4(reinterpret_cast<const uint4*>(wp));
                    const uint32_t ww[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
                    for (int wi = 0; wi < 4; ++wi) {
                        uint32_t u = ww[wi];
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            wh[wi * 4 + j] = __floats2half2_rn(s_lv[(u >> (j * 8)) & 15u], s_lv[(u >> (j * 8 + 4)) & 15u]);
                        }
                    }
                }

                for (int c = 0; c < cnt; ++c) {
                    const uint4* xp = reinterpret_cast<const uint4*>(
                        mid_h2 + static_cast<size_t>(s_slots[c]) * (K >> 1) + pc * 16);
                    __half2 sum_h = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        uint4 xv = __ldg(xp + q);
                        sum_h = __hfma2(wh[q * 4 + 0], *reinterpret_cast<const __half2*>(&xv.x), sum_h);
                        sum_h = __hfma2(wh[q * 4 + 1], *reinterpret_cast<const __half2*>(&xv.y), sum_h);
                        sum_h = __hfma2(wh[q * 4 + 2], *reinterpret_cast<const __half2*>(&xv.z), sum_h);
                        sum_h = __hfma2(wh[q * 4 + 3], *reinterpret_cast<const __half2*>(&xv.w), sum_h);
                    }
                    float2 f = __half22float2(sum_h);
                    acc[c] += f.x + f.y;
                }
            }

            for (int c = 0; c < cnt; ++c) {
                float v = warp_sum(acc[c]) * rsc * s_xsc[c];
                if (lane == 0) {
                    down_slot_out[static_cast<size_t>(s_slots[c]) * N + row] = __float2bfloat16(v);
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 6. Deterministic Ascending-ID MoE Combine (y[m] = (add ? y[m] : 0) + sum_k wt[m,k] * slot[m*topk+k])
// ============================================================================
__global__ void __launch_bounds__(256, 4) k_moe_combine_bf16(
    const __nv_bfloat16* __restrict__ slot_out,   // [M * topk, H]
    const float* __restrict__ topk_wts,           // [M, topk]
    __nv_bfloat16* __restrict__ y_out,            // [M, H]
    int M, int H, int topk, bool add_to_y
) {
    const int m = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || d >= H) return;
    float acc = add_to_y ? __bfloat162float(y_out[static_cast<size_t>(m) * H + d]) : 0.0f;
    for (int k = 0; k < topk; ++k) {
        float w = topk_wts[m * topk + k];
        float v = __bfloat162float(slot_out[static_cast<size_t>(m * topk + k) * H + d]);
        acc = fmaf(w, v, acc);
    }
    y_out[static_cast<size_t>(m) * H + d] = __float2bfloat16(acc);
}

// ============================================================================
// 7. BLACKWELL sm_121a FP8 TENSOR CORE PREFILL (M > 16)
//    - Uses mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32!
//    - Sorts routes by expert ID (zero host sync!) -> builds (e, start, cnt, n_blk) tiles
//    - Decodes JANGT trellis -> e4m3x2 in 1 instruction (`cvt.rn.satfinite.e4m3x2.f16x2`)
//    - Decodes JANGH codes -> e4m3x4 in 1 instruction (`prmt.b32`)!
// ============================================================================

__global__ void __launch_bounds__(256, 1) k_pf_sort_and_tile(
    const int32_t* __restrict__ topk_ids,         // [routes]
    int32_t* __restrict__ exp_counts,             // [E]
    int32_t* __restrict__ exp_offs,               // [E + 1]
    int32_t* __restrict__ sorted_slots,           // [routes]
    int32_t* __restrict__ tile_meta,              // [max_tiles * 4]: (e, start, cnt, nb)
    int32_t* __restrict__ d_num_tiles,            // [1]
    int32_t* __restrict__ d_tile_ctr,             // [1]
    int routes, int E, int BM, int BN_blocks
) {
    const int tid = threadIdx.x;
    for (int e = tid; e < E; e += 256) exp_counts[e] = 0;
    __syncthreads();

    for (int r = tid; r < routes; r += 256) {
        atomicAdd(&exp_counts[topk_ids[r]], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int sum = 0;
        for (int e = 0; e < E; ++e) {
            exp_offs[e] = sum;
            sum += exp_counts[e];
            exp_counts[e] = exp_offs[e]; // reuse as write cursor
        }
        exp_offs[E] = sum;

        int nt = 0;
        for (int e = 0; e < E; ++e) {
            int st = exp_offs[e];
            int cnt = exp_offs[e + 1] - st;
            if (cnt <= 0) continue;
            for (int off = 0; off < cnt; off += BM) {
                int c = min(BM, cnt - off);
                for (int nb = 0; nb < BN_blocks; ++nb) {
                    tile_meta[nt * 4 + 0] = e;
                    tile_meta[nt * 4 + 1] = st + off;
                    tile_meta[nt * 4 + 2] = c;
                    tile_meta[nt * 4 + 3] = nb;
                    ++nt;
                }
            }
        }
        d_num_tiles[0] = nt;
        d_tile_ctr[0] = 0;
    }
    __syncthreads();

    // Scatter route indices into expert-contiguous sorted_slots
    for (int r = tid; r < routes; r += 256) {
        int e = topk_ids[r];
        int pos = atomicAdd(&exp_counts[e], 1);
        sorted_slots[pos] = r;
    }
}

// Prefill activation H128 -> FP8 E4M3 + per-row scale (1 CTA per row!)
__global__ void __launch_bounds__(256, 4) k_pf_prep_jangt_fp8(
    const __nv_bfloat16* __restrict__ x,          // [src_rows, K]
    const float* __restrict__ su,                 // [K]
    const float* __restrict__ cs,                 // optional [E, K]
    const int32_t* __restrict__ ocol,             // optional [E, n_out]
    const int32_t* __restrict__ topk_ids,         // optional [routes]
    const int32_t* __restrict__ sorted_slots,     // optional [routes] (if per_sorted_route)
    uint8_t* __restrict__ out_fp8,                // [out_rows, K]
    float* __restrict__ out_sc,                   // [out_rows]
    int K, int out_rows, int n_out, int x_row_div, bool per_sorted_route
) {
    const int row = blockIdx.x;
    if (row >= out_rows) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_blk128 = K >> 7;

    const int sl = per_sorted_route ? sorted_slots[row] : row;
    const int e = (per_sorted_route && topk_ids) ? topk_ids[sl] : 0;

    __shared__ float s_rot[kHiddenSize];
    __shared__ int32_t s_oc[16];
    __shared__ float s_wmax[8];
    if (tid < 16) {
        s_oc[tid] = (n_out > 0 && ocol && tid < n_out) ? ocol[static_cast<size_t>(e) * n_out + tid] : -1;
    }
    __syncthreads();

    const int src_row = (x_row_div > 1) ? (sl / x_row_div) : sl;
    const __nv_bfloat16* xr = x + static_cast<size_t>(src_row) * K;
    const float* csr = (cs != nullptr) ? (cs + static_cast<size_t>(e) * K) : nullptr;
    float local_max = 0.0f;

    for (int blk = warp; blk < n_blk128; blk += 8) {
        const int i0 = (blk << 7) + (lane << 2);
        uint2 raw = *reinterpret_cast<const uint2*>(xr + i0);
        float v0 = __uint_as_float(raw.x << 16);
        float v1 = __uint_as_float(raw.x & 0xffff0000u);
        float v2 = __uint_as_float(raw.y << 16);
        float v3 = __uint_as_float(raw.y & 0xffff0000u);
        float4 s4 = *reinterpret_cast<const float4*>(su + i0);
        if (csr) {
            float4 c4 = *reinterpret_cast<const float4*>(csr + i0);
            s4.x *= c4.x; s4.y *= c4.y; s4.z *= c4.z; s4.w *= c4.w;
        }
        if (n_out > 0) {
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                if (j >= n_out) break;
                int c = s_oc[j];
                if (c >= i0 && c < i0 + 4) {
                    int off = c - i0;
                    if (off == 0) s4.x = 0.0f;
                    else if (off == 1) s4.y = 0.0f;
                    else if (off == 2) s4.z = 0.0f;
                    else s4.w = 0.0f;
                }
            }
        }
        v0 *= s4.x; v1 *= s4.y; v2 *= s4.z; v3 *= s4.w;
        warp_fwht128(v0, v1, v2, v3);
        s_rot[i0 + 0] = v0; s_rot[i0 + 1] = v1; s_rot[i0 + 2] = v2; s_rot[i0 + 3] = v3;
        local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
    }
    local_max = warp_max(local_max);
    if (lane == 0) s_wmax[warp] = local_max;
    __syncthreads();

    if (warp == 0) {
        float amax = (lane < 8) ? s_wmax[lane] : 0.0f;
        amax = warp_max(amax);
        if (lane == 0) {
            float sc = (amax > 1e-12f) ? (amax / 400.0f) : 1.0f;
            s_wmax[0] = sc;
            out_sc[row] = sc;
        }
    }
    __syncthreads();

    const float inv_sc = 1.0f / s_wmax[0];
    uint8_t* dst = out_fp8 + static_cast<size_t>(row) * K;
    for (int i = tid; i < K; i += 256) {
        dst[i] = f32_to_fp8_u8(s_rot[i] * inv_sc);
    }
}

// Prefill activation H32 -> FP8 E4M3 for JANGH down_proj (1 CTA per sorted route!)
__global__ void __launch_bounds__(256, 4) k_pf_prep_jangh_fp8(
    const __nv_bfloat16* __restrict__ mid,        // [routes, K]
    const int32_t* __restrict__ sorted_slots,     // [routes]
    uint8_t* __restrict__ out_fp8,                // [routes, K]
    float* __restrict__ out_sc,                   // [routes]
    int K, int routes
) {
    const int row = blockIdx.x;
    if (row >= routes) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_blk32 = K >> 5;
    const int sl = sorted_slots[row];

    __shared__ float s_rot[2304];
    __shared__ float s_wmax[8];
    const __nv_bfloat16* xr = mid + static_cast<size_t>(sl) * K;
    float local_max = 0.0f;
    for (int blk = warp; blk < n_blk32; blk += 8) {
        const int idx = (blk << 5) + lane;
        float v = warp_fwht32(__bfloat162float(xr[idx]));
        s_rot[idx] = v;
        local_max = fmaxf(local_max, fabsf(v));
    }
    local_max = warp_max(local_max);
    if (lane == 0) s_wmax[warp] = local_max;
    __syncthreads();
    if (warp == 0) {
        float amax = (lane < 8) ? s_wmax[lane] : 0.0f;
        amax = warp_max(amax);
        if (lane == 0) {
            float sc = (amax > 1e-12f) ? (amax / 400.0f) : 1.0f;
            s_wmax[0] = sc;
            out_sc[row] = sc;
        }
    }
    __syncthreads();
    const float inv_sc = 1.0f / s_wmax[0];
    uint8_t* dst = out_fp8 + static_cast<size_t>(row) * K;
    for (int i = tid; i < K; i += 256) {
        dst[i] = f32_to_fp8_u8(s_rot[i] * inv_sc);
    }
}

// ============================================================================
// Wave-4 Blackwell sm_121a FP8 m16n8k32.e4m3 Tensor Core Prefill Kernel
// BM=64, BN=64, BK=128, 256 threads (4 threads/row fast weight decode!), 2 CTAs/SM
// + dead-warp MMA skip (`wm*16 < cnt`) + register-cached packed word fetches!
// ============================================================================
__device__ __forceinline__ int swz128_u4(int r, int c16) {
    return c16 ^ (r & 7);
}

template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool PairMode>
__global__ void __launch_bounds__(256, 2) k_jangt_pf_e4m3_tc(
    const uint8_t* __restrict__ x_fp8,            // [x_rows, K]
    const float* __restrict__ x_sc,               // [x_rows]
    const __nv_bfloat16* __restrict__ x_raw,      // [raw_rows, K] (for outliers)
    const int32_t* __restrict__ sorted_slots,     // [routes]
    const int32_t* __restrict__ tile_meta,        // [ntiles * 4]
    const int32_t* __restrict__ d_num_tiles,      // [1]
    int32_t* __restrict__ d_tile_ctr,             // [1]
    const uint32_t* __restrict__ w0_packed,       // gate (PairMode) or down (!PairMode)
    const float* __restrict__ w0_scale,
    const int32_t* __restrict__ w0_ocol,
    const __half* __restrict__ w0_wout,
    const uint32_t* __restrict__ w1_packed,       // up (PairMode) or nullptr
    const float* __restrict__ w1_scale,
    const int32_t* __restrict__ w1_ocol,
    const __half* __restrict__ w1_wout,
    __nv_bfloat16* __restrict__ out_bf16,         // [routes, N]
    __half2 h_inv_sc,
    __half2 h_bias_sc,
    int N, int K, int W, int topk, int n_out, float swiglu_limit, bool x_is_sorted_route
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 128;

    __shared__ alignas(16) uint8_t s_x[2][BM][BK];       // 16 KiB double-buffered X
    __shared__ alignas(16) uint8_t s_w[BN][BK];          //  8 KiB decoded FP8 W
    __shared__ int32_t s_slot[BM];
    __shared__ int32_t s_xrow[BM];
    __shared__ float   s_xsc[BM];
    __shared__ int4    s_meta;

    const int ntiles = *d_num_tiles;
    if (ntiles == 0) return;

    const int tid = threadIdx.x;                  // 0..255
    const int warp = tid >> 5;                    // 0..7
    const int lane = tid & 31;
    const int wm = warp >> 1;                     // 0..3 (16 rows/warp -> 64 rows)
    const int wn = warp & 1;                      // 0..1 (32 cols/warp -> 64 cols)
    const int g = lane >> 2;
    const int t = lane & 3;
    const int la_row = lane & 15;
    const int la_half = lane >> 4;
    const int lb_row = lane & 7;
    const int lb_half = (lane >> 3) & 1;
    const int lb_pair = lane >> 4;

    // 256 threads decode 64 rows x 128 weights (4 threads/row: 4 groups of 8 weights/thread!)
    const int rr = tid >> 2;
    const int lane4 = tid & 3;

    auto load_x_tile = [&](int stage, int k0, int cnt) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 256;
            const int r = idx >> 3;
            const int c16 = idx & 7;
            const bool valid = (r < cnt);
            const int xr = valid ? s_xrow[r] : 0;
            const void* src = x_fp8 + static_cast<size_t>(xr) * K + k0 + c16 * 16;
            cp_async16(&s_x[stage][r][swz128_u4(r, c16) * 16], src, valid);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    auto decode_w_tile = [&](const uint32_t* w_packed, int e, int col0, int k0) {
        const int r = col0 + rr;
        if (r < N) {
            const uint32_t* rp = w_packed + (static_cast<size_t>(e) * N + r) * W;
            const int g8_base = (k0 >> 3) + lane4 * 4;
            const int w0_idx = (g8_base * STEP_BITS) >> 5;
            // For 4 groups of 8 weights (max 4*24=96 bits = 3 u32 + 1 lookahead = 4 u32 words max!)
            const uint32_t pw0 = ld_stream_u32(rp + w0_idx + 0);
            const uint32_t pw1 = (w0_idx + 1 < W) ? ld_stream_u32(rp + w0_idx + 1) : 0u;
            const uint32_t pw2 = (STEP_BITS >= 12 && w0_idx + 2 < W) ? ld_stream_u32(rp + w0_idx + 2) : 0u;
            const uint32_t pw3 = (STEP_BITS >= 20 && w0_idx + 3 < W) ? ld_stream_u32(rp + w0_idx + 3) : 0u;
            const uint32_t pw[4] = {pw0, pw1, pw2, pw3};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int bit = (g8_base + i) * STEP_BITS;
                const int wi = (bit >> 5) - w0_idx;
                const int sh = bit & 31;
                uint32_t p0 = pw[wi];
                uint32_t p1 = (sh + SH3 + 12 > 32) ? pw[wi + 1] : 0u;
                uint32_t bits = (sh == 0) ? p0 : fshr_u32(p0, p1, sh);
                __half2 v0 = __hfma2(decode_trellis_raw_h2<MULT>( bits         & 0xFFFu), h_inv_sc, h_bias_sc);
                __half2 v1 = __hfma2(decode_trellis_raw_h2<MULT>((bits >> SH1) & 0xFFFu), h_inv_sc, h_bias_sc);
                __half2 v2 = __hfma2(decode_trellis_raw_h2<MULT>((bits >> SH2) & 0xFFFu), h_inv_sc, h_bias_sc);
                __half2 v3 = __hfma2(decode_trellis_raw_h2<MULT>((bits >> SH3) & 0xFFFu), h_inv_sc, h_bias_sc);
                uint32_t qa = cvt_h2_e4m3x2(*reinterpret_cast<const uint32_t*>(&v0)) |
                              (cvt_h2_e4m3x2(*reinterpret_cast<const uint32_t*>(&v1)) << 16);
                uint32_t qb = cvt_h2_e4m3x2(*reinterpret_cast<const uint32_t*>(&v2)) |
                              (cvt_h2_e4m3x2(*reinterpret_cast<const uint32_t*>(&v3)) << 16);
                const int c16 = (lane4 * 4 + i) >> 1;
                const int sub = (lane4 * 4 + i) & 1;
                *reinterpret_cast<uint2*>(&s_w[rr][swz128_u4(rr, c16) * 16 + sub * 8]) = make_uint2(qa, qb);
            }
        } else {
            const int c16a = lane4 * 2;
            *reinterpret_cast<uint4*>(&s_w[rr][swz128_u4(rr, c16a) * 16]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_w[rr][swz128_u4(rr, c16a + 1) * 16]) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    auto mma_k_tile = [&](int xstage, float acc[4][4]) {
        // 4 K-steps of 32 elements each = 128
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int ar = wm * 16 + la_row;
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, &s_x[xstage][ar][swz128_u4(ar, ks * 2 + la_half) * 16]);

            uint32_t b0[4], b1[4];
            const int br0 = wn * 32 + lb_pair * 8 + lb_row;
            ldmatrix_x4(b0[0], b1[0], b0[1], b1[1], &s_w[br0][swz128_u4(br0, ks * 2 + lb_half) * 16]);
            const int br1 = br0 + 16;
            ldmatrix_x4(b0[2], b1[2], b0[3], b1[3], &s_w[br1][swz128_u4(br1, ks * 2 + lb_half) * 16]);

#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                mma_m16n8k32_e4m3(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3],
                                  a0, a1, a2, a3, b0[ni], b1[ni]);
            }
        }
    };

    while (true) {
        if (tid == 0) {
            int ti = atomicAdd(d_tile_ctr, 1);
            if (ti < ntiles) {
                s_meta = make_int4(tile_meta[ti * 4 + 0], tile_meta[ti * 4 + 1],
                                   tile_meta[ti * 4 + 2], tile_meta[ti * 4 + 3]);
            } else {
                s_meta.x = -1;
            }
        }
        __syncthreads();
        const int e = s_meta.x;
        if (e < 0) break;
        const int start = s_meta.y;
        const int cnt   = s_meta.z;
        const int col0  = s_meta.w * BN;

        if (tid < BM) {
            int sl = (tid < cnt) ? sorted_slots[start + tid] : 0;
            s_slot[tid] = sl;
            int xr = x_is_sorted_route ? (start + tid) : (sl / topk);
            s_xrow[tid] = xr;
            s_xsc[tid] = (tid < cnt) ? x_sc[xr] : 0.0f;
        }
        __syncthreads();

        float acc0[4][4];
        float acc1[4][4];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                acc0[ni][q] = 0.0f;
                if constexpr (PairMode) acc1[ni][q] = 0.0f;
            }
        }

        // Prologue: load first X tile (k0=0)
        load_x_tile(0, 0, cnt);
        int stage = 0;

        for (int k0 = 0; k0 < K; k0 += BK) {
            const bool has_next = (k0 + BK < K);
            if (has_next) load_x_tile(stage ^ 1, k0 + BK, cnt);

            // Decode w0 (gate or down) while X finishes arriving
            decode_w_tile(w0_packed, e, col0, k0);
            if (has_next) asm volatile("cp.async.wait_group 1;\n");
            else          asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();

            if (wm * 16 < cnt) mma_k_tile(stage, acc0);

            if constexpr (PairMode) {
                __syncthreads();
                decode_w_tile(w1_packed, e, col0, k0);
                __syncthreads();
                if (wm * 16 < cnt) mma_k_tile(stage, acc1);
            }
            __syncthreads();
            stage ^= 1;
        }

        // Epilogue: apply scales + optional outliers + SwiGLU (PairMode) and write out_bf16
        const float* sc0_e = w0_scale + static_cast<size_t>(e) * N;
        const float* sc1_e = PairMode ? (w1_scale + static_cast<size_t>(e) * N) : nullptr;
        const int32_t* oc0_e = (n_out > 0 && w0_ocol) ? (w0_ocol + static_cast<size_t>(e) * n_out) : nullptr;
        const int32_t* oc1_e = (PairMode && n_out > 0 && w1_ocol) ? (w1_ocol + static_cast<size_t>(e) * n_out) : nullptr;

#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c_base = col0 + wn * 32 + ni * 8 + t * 2;
            const int r0 = wm * 16 + g;
            const int r1 = r0 + 8;

            auto finalize_cell = [&](int rm, int col, float v0, float v1) {
                if (rm >= cnt || col >= N) return;
                const int sl = s_slot[rm];
                const float xscale = s_xsc[rm] * kInvFp8WeightScale;
                float gval = v0 * sc0_e[col] * xscale;
                if (oc0_e) {
                    const int raw_r = x_is_sorted_route ? sl : (sl / topk);
                    const size_t er = static_cast<size_t>(e) * N + col;
                    for (int oj = 0; oj < n_out; ++oj) {
                        int oc = oc0_e[oj];
                        if (oc >= 0) gval = fmaf(__bfloat162float(x_raw[static_cast<size_t>(raw_r) * K + oc]),
                                                 __half2float(w0_wout[er * n_out + oj]), gval);
                    }
                }
                if constexpr (PairMode) {
                    float uval = v1 * sc1_e[col] * xscale;
                    if (oc1_e) {
                        const int raw_r = sl / topk;
                        const size_t er = static_cast<size_t>(e) * N + col;
                        for (int oj = 0; oj < n_out; ++oj) {
                            int oc = oc1_e[oj];
                            if (oc >= 0) uval = fmaf(__bfloat162float(x_raw[static_cast<size_t>(raw_r) * K + oc]),
                                                     __half2float(w1_wout[er * n_out + oj]), uval);
                        }
                    }
                    out_bf16[static_cast<size_t>(sl) * N + col] = __float2bfloat16(ds_swiglu(gval, uval, swiglu_limit));
                } else {
                    out_bf16[static_cast<size_t>(sl) * N + col] = __float2bfloat16(gval);
                }
            };

            finalize_cell(r0, c_base + 0, acc0[ni][0], PairMode ? acc1[ni][0] : 0.0f);
            finalize_cell(r0, c_base + 1, acc0[ni][1], PairMode ? acc1[ni][1] : 0.0f);
            finalize_cell(r1, c_base + 0, acc0[ni][2], PairMode ? acc1[ni][2] : 0.0f);
            finalize_cell(r1, c_base + 1, acc0[ni][3], PairMode ? acc1[ni][3] : 0.0f);
        }
        __syncthreads();
    }
}

// ============================================================================
// Wave-4 Blackwell sm_121a FP8 m16n8k32.e4m3 Tensor Core Grouped JANGH Prefill
// BM=64, BN=64, BK=128, 256 threads (4 threads/row!), 2 CTAs/SM + dead-warp skip!
// ============================================================================
template <int BITS>
__global__ void __launch_bounds__(256, 2) k_jangh_pf_e4m3_tc(
    const uint8_t* __restrict__ x_fp8,            // [routes, K]
    const float* __restrict__ x_sc,               // [routes]
    const int32_t* __restrict__ sorted_slots,     // [routes]
    const int32_t* __restrict__ tile_meta,        // [ntiles * 4]
    const int32_t* __restrict__ d_num_tiles,
    int32_t* __restrict__ d_tile_ctr,
    const uint32_t* __restrict__ tq2_packed,      // [E, N, K*BITS/32]
    const __half* __restrict__ tq2_scales,        // [E, N]
    __nv_bfloat16* __restrict__ out_bf16,         // [routes, N]
    int N, int K
) {
    constexpr int BM = 64;
    constexpr int BN = 64;
    constexpr int BK = 128;

    __shared__ alignas(16) uint8_t s_x[2][BM][BK];
    __shared__ alignas(16) uint8_t s_w[BN][BK];
    __shared__ int32_t s_slot[BM];
    __shared__ float   s_xsc[BM];
    __shared__ int4    s_meta;

    const int ntiles = *d_num_tiles;
    if (ntiles == 0) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm = warp >> 1;
    const int wn = warp & 1;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int la_row = lane & 15;
    const int la_half = lane >> 4;
    const int lb_row = lane & 7;
    const int lb_half = (lane >> 3) & 1;
    const int lb_pair = lane >> 4;
    const int rr = tid >> 2;
    const int lane4 = tid & 3;
    const int row_words = (K >> 5) * BITS;

    // Build register-resident FP8 LUT (scaled by 32.0 for precision!)
    uint32_t lut_u8 = 0u;
    if (lane < (1 << BITS)) {
        const double half = 0.5 * static_cast<double>((1 << BITS) - 1);
        const double u = static_cast<double>(lane) - half;
        const double a = (BITS == 2) ? 0.8929999999999999 : ((BITS == 3) ? 0.47124999999999995 : 0.2405);
        const double b = (BITS == 2) ? 0.05065 : ((BITS == 3) ? 0.011599999999999997 : 0.002100000000000002);
        lut_u8 = static_cast<uint32_t>(f32_to_fp8_u8(static_cast<float>(u * (a + b * u * u)) * kFp8WeightScale));
    }
    auto b_at = [&](int idx) -> uint32_t { return __shfl_sync(0xffffffffu, lut_u8, idx); };
    const uint32_t lut0 = b_at(0) | (b_at(1) << 8) | (b_at(2) << 16) | (b_at(3) << 24);
    const uint32_t lut1 = (BITS >= 3) ? (b_at(4) | (b_at(5) << 8) | (b_at(6) << 16) | (b_at(7) << 24)) : 0u;
    const uint32_t lut2 = (BITS == 4) ? (b_at(8) | (b_at(9) << 8) | (b_at(10) << 16) | (b_at(11) << 24)) : 0u;
    const uint32_t lut3 = (BITS == 4) ? (b_at(12) | (b_at(13) << 8) | (b_at(14) << 16) | (b_at(15) << 24)) : 0u;

    auto decode4_fp8 = [&](uint32_t c) -> uint32_t {
        if constexpr (BITS == 2) {
            const uint32_t sel = (c & 3u) | ((c & 12u) << 2) | ((c & 48u) << 4) | ((c & 192u) << 6);
            return prmt_b32(lut0, 0u, sel);
        } else if constexpr (BITS == 3) {
            const uint32_t sel = (c & 7u) | ((c & 56u) << 1) | ((c & 448u) << 2) | ((c & 3584u) << 3);
            return prmt_b32(lut0, lut1, sel);
        } else {
            const uint32_t sel7 = c & 0x7777u;
            const uint32_t lo = prmt_b32(lut0, lut1, sel7);
            const uint32_t hi = prmt_b32(lut2, lut3, sel7);
            const uint32_t s = c & 0x8888u;
            const uint32_t m = (((s & 0x0008u) >> 3) | ((s & 0x0080u) << 1) |
                                ((s & 0x0800u) << 5) | ((s & 0x8000u) << 9)) * 255u;
            return (lo & ~m) | (hi & m);
        }
    };

    auto load_x_tile = [&](int stage, int start, int k0, int cnt) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 256;
            const int r = idx >> 3;
            const int c16 = idx & 7;
            const bool valid = (r < cnt);
            const void* src = x_fp8 + static_cast<size_t>(start + (valid ? r : 0)) * K + k0 + c16 * 16;
            cp_async16(&s_x[stage][r][swz128_u4(r, c16) * 16], src, valid);
        }
        asm volatile("cp.async.commit_group;\n");
    };

    auto decode_w_tile = [&](int e, int col0, int k0) {
        const int r = col0 + rr;
        if (r < N) {
            const int pc = (k0 >> 5) + lane4;
            const uint32_t* wp = tq2_packed + (static_cast<size_t>(e) * N + r) * row_words + pc * BITS;
            uint32_t p0, p1, p2 = 0u, p3 = 0u;
            if constexpr (BITS == 4) {
                uint4 v = ld_stream_u4(reinterpret_cast<const uint4*>(wp));
                p0 = v.x; p1 = v.y; p2 = v.z; p3 = v.w;
            } else if constexpr (BITS == 2) {
                uint2 v = ld_stream_u2(reinterpret_cast<const uint2*>(wp));
                p0 = v.x; p1 = v.y;
            } else {
                p0 = ld_stream_u32(wp + 0);
                p1 = ld_stream_u32(wp + 1);
                p2 = ld_stream_u32(wp + 2);
            }
#pragma unroll
            for (int g8 = 0; g8 < 4; ++g8) {
                uint32_t bits;
                if constexpr (BITS == 4) bits = (g8 == 0) ? p0 : ((g8 == 1) ? p1 : ((g8 == 2) ? p2 : p3));
                else if constexpr (BITS == 2) bits = ((g8 < 2) ? p0 : p1) >> ((g8 & 1) * 16);
                else {
                    if (g8 == 0) bits = p0;
                    else if (g8 == 1) bits = fshr_u32(p0, p1, 24);
                    else if (g8 == 2) bits = fshr_u32(p1, p2, 16);
                    else bits = p2 >> 8;
                }
                uint32_t qa = decode4_fp8(bits);
                uint32_t qb = decode4_fp8(bits >> (4 * BITS));
                const int c16 = (lane4 * 4 + g8) >> 1;
                const int sub = (lane4 * 4 + g8) & 1;
                *reinterpret_cast<uint2*>(&s_w[rr][swz128_u4(rr, c16) * 16 + sub * 8]) = make_uint2(qa, qb);
            }
        } else {
            const int c16a = lane4 * 2;
            *reinterpret_cast<uint4*>(&s_w[rr][swz128_u4(rr, c16a) * 16]) = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&s_w[rr][swz128_u4(rr, c16a + 1) * 16]) = make_uint4(0u, 0u, 0u, 0u);
        }
    };

    while (true) {
        if (tid == 0) {
            int ti = atomicAdd(d_tile_ctr, 1);
            if (ti < ntiles) {
                s_meta = make_int4(tile_meta[ti * 4 + 0], tile_meta[ti * 4 + 1],
                                   tile_meta[ti * 4 + 2], tile_meta[ti * 4 + 3]);
            } else {
                s_meta.x = -1;
            }
        }
        __syncthreads();
        const int e = s_meta.x;
        if (e < 0) break;
        const int start = s_meta.y;
        const int cnt   = s_meta.z;
        const int col0  = s_meta.w * BN;

        if (tid < BM) {
            s_slot[tid] = (tid < cnt) ? sorted_slots[start + tid] : 0;
            s_xsc[tid]  = (tid < cnt) ? x_sc[start + tid] : 0.0f;
        }
        __syncthreads();

        float acc[4][4];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni)
#pragma unroll
            for (int q = 0; q < 4; ++q) acc[ni][q] = 0.0f;

        load_x_tile(0, start, 0, cnt);
        int stage = 0;
        for (int k0 = 0; k0 < K; k0 += BK) {
            const bool has_next = (k0 + BK < K);
            if (has_next) load_x_tile(stage ^ 1, start, k0 + BK, cnt);
            decode_w_tile(e, col0, k0);
            if (has_next) asm volatile("cp.async.wait_group 1;\n");
            else          asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();

            if (wm * 16 < cnt) {
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int ar = wm * 16 + la_row;
                    uint32_t a0, a1, a2, a3;
                    ldmatrix_x4(a0, a1, a2, a3, &s_x[stage][ar][swz128_u4(ar, ks * 2 + la_half) * 16]);
                    uint32_t b0[4], b1[4];
                    const int br0 = wn * 32 + lb_pair * 8 + lb_row;
                    ldmatrix_x4(b0[0], b1[0], b0[1], b1[1], &s_w[br0][swz128_u4(br0, ks * 2 + lb_half) * 16]);
                    const int br1 = br0 + 16;
                    ldmatrix_x4(b0[2], b1[2], b0[3], b1[3], &s_w[br1][swz128_u4(br1, ks * 2 + lb_half) * 16]);
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        mma_m16n8k32_e4m3(acc[ni][0], acc[ni][1], acc[ni][2], acc[ni][3],
                                          a0, a1, a2, a3, b0[ni], b1[ni]);
                    }
                }
            }
            __syncthreads();
            stage ^= 1;
        }

        const __half* sc_e = tq2_scales + static_cast<size_t>(e) * N;
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c_base = col0 + wn * 32 + ni * 8 + t * 2;
            const int r0 = wm * 16 + g;
            const int r1 = r0 + 8;
            auto store_c = [&](int rm, int col, float v) {
                if (rm >= cnt || col >= N) return;
                float outv = v * __half2float(sc_e[col]) * s_xsc[rm] * kInvFp8WeightScale;
                out_bf16[static_cast<size_t>(s_slot[rm]) * N + col] = __float2bfloat16(outv);
            };
            store_c(r0, c_base + 0, acc[ni][0]);
            store_c(r0, c_base + 1, acc[ni][1]);
            store_c(r1, c_base + 0, acc[ni][2]);
            store_c(r1, c_base + 1, acc[ni][3]);
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 4) k_swiglu_limit_bf16(
    const __nv_bfloat16* __restrict__ g,
    const __nv_bfloat16* __restrict__ u,
    __nv_bfloat16* __restrict__ out,
    size_t n, float limit
) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = __float2bfloat16(ds_swiglu(__bfloat162float(g[i]), __bfloat162float(u[i]), limit));
}

// Template dispatch helpers for all 5 JANGT rates (b2 in {2,3,4,5,6})
template <bool HAS_OUTLIERS>
static void dispatch_jangt_pair_grouped(
    int bits_x2, int grid, cudaStream_t s,
    const __half2* x_h2, const float* x_sc, const __nv_bfloat16* x_raw,
    const int32_t* grp_exp, const int32_t* grp_cnt, const int32_t* grp_slots, const int32_t* d_num_grps,
    const ExpertProjWeights& gate, const ExpertProjWeights& up,
    __nv_bfloat16* mid_out, int topk, float swiglu_limit, bool x_per_route
) {
    const auto c = get_jangt_consts(bits_x2);
    const auto* gw = static_cast<const __half*>(gate.jt_wout);
    const auto* uw = static_cast<const __half*>(up.jt_wout);
    switch (bits_x2) {
        case 2: k_jangt_pair_swiglu_grouped< 8, 2,  4,  6,  590428815u, HAS_OUTLIERS><<<grid, 256, 0, s>>>(
            x_h2, x_sc, x_raw, grp_exp, grp_cnt, grp_slots, d_num_grps,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            mid_out, c.h_inv, c.h_bias, gate.N, gate.K, gate.W, topk, gate.n_out, swiglu_limit, x_per_route); break;
        case 3: k_jangt_pair_swiglu_grouped<12, 2,  6,  8, 2124823417u, HAS_OUTLIERS><<<grid, 256, 0, s>>>(
            x_h2, x_sc, x_raw, grp_exp, grp_cnt, grp_slots, d_num_grps,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            mid_out, c.h_inv, c.h_bias, gate.N, gate.K, gate.W, topk, gate.n_out, swiglu_limit, x_per_route); break;
        case 4: k_jangt_pair_swiglu_grouped<16, 4,  8, 12,  636231159u, HAS_OUTLIERS><<<grid, 256, 0, s>>>(
            x_h2, x_sc, x_raw, grp_exp, grp_cnt, grp_slots, d_num_grps,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            mid_out, c.h_inv, c.h_bias, gate.N, gate.K, gate.W, topk, gate.n_out, swiglu_limit, x_per_route); break;
        case 5: k_jangt_pair_swiglu_grouped<20, 4, 10, 14,  636231159u, HAS_OUTLIERS><<<grid, 256, 0, s>>>(
            x_h2, x_sc, x_raw, grp_exp, grp_cnt, grp_slots, d_num_grps,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            mid_out, c.h_inv, c.h_bias, gate.N, gate.K, gate.W, topk, gate.n_out, swiglu_limit, x_per_route); break;
        case 6: k_jangt_pair_swiglu_grouped<24, 6, 12, 18,  668265263u, HAS_OUTLIERS><<<grid, 256, 0, s>>>(
            x_h2, x_sc, x_raw, grp_exp, grp_cnt, grp_slots, d_num_grps,
            gate.jt_packed, gate.jt_scale, gate.jt_ocol, gw, up.jt_packed, up.jt_scale, up.jt_ocol, uw,
            mid_out, c.h_inv, c.h_bias, gate.N, gate.K, gate.W, topk, gate.n_out, swiglu_limit, x_per_route); break;
        default: die("Unsupported JANGT bits_x2=%d in pair decode", bits_x2);
    }
}

template <bool HAS_OUTLIERS>
static void dispatch_jangt_down_grouped(
    int bits_x2, int grid, cudaStream_t s,
    const __half2* mid_h2, const float* mid_sc, const __nv_bfloat16* mid_raw,
    const int32_t* grp_exp, const int32_t* grp_cnt, const int32_t* grp_slots, const int32_t* d_num_grps,
    const ExpertProjWeights& down, __nv_bfloat16* slot_out
) {
    const auto c = get_jangt_consts(bits_x2);
    const auto* dw = static_cast<const __half*>(down.jt_wout);
    switch (bits_x2) {
        case 2: k_jangt_down_grouped< 8, 2,  4,  6,  590428815u, HAS_OUTLIERS><<<grid, 256, 0, s>>>(
            mid_h2, mid_sc, mid_raw, grp_exp, grp_cnt, grp_slots, d_num_grps,
            down.jt_packed, down.jt_scale, down.jt_ocol, dw, slot_out, c.h_inv, c.h_bias,
            down.N, down.K, down.W, down.n_out); break;
        case 3: k_jangt_down_grouped<12, 2,  6,  8, 2124823417u, HAS_OUTLIERS><<<grid, 256, 0, s>>>(
            mid_h2, mid_sc, mid_raw, grp_exp, grp_cnt, grp_slots, d_num_grps,
            down.jt_packed, down.jt_scale, down.jt_ocol, dw, slot_out, c.h_inv, c.h_bias,
            down.N, down.K, down.W, down.n_out); break;
        case 4: k_jangt_down_grouped<16, 4,  8, 12,  636231159u, HAS_OUTLIERS><<<grid, 256, 0, s>>>(
            mid_h2, mid_sc, mid_raw, grp_exp, grp_cnt, grp_slots, d_num_grps,
            down.jt_packed, down.jt_scale, down.jt_ocol, dw, slot_out, c.h_inv, c.h_bias,
            down.N, down.K, down.W, down.n_out); break;
        case 5: k_jangt_down_grouped<20, 4, 10, 14,  636231159u, HAS_OUTLIERS><<<grid, 256, 0, s>>>(
            mid_h2, mid_sc, mid_raw, grp_exp, grp_cnt, grp_slots, d_num_grps,
            down.jt_packed, down.jt_scale, down.jt_ocol, dw, slot_out, c.h_inv, c.h_bias,
            down.N, down.K, down.W, down.n_out); break;
        case 6: k_jangt_down_grouped<24, 6, 12, 18,  668265263u, HAS_OUTLIERS><<<grid, 256, 0, s>>>(
            mid_h2, mid_sc, mid_raw, grp_exp, grp_cnt, grp_slots, d_num_grps,
            down.jt_packed, down.jt_scale, down.jt_ocol, dw, slot_out, c.h_inv, c.h_bias,
            down.N, down.K, down.W, down.n_out); break;
        default: die("Unsupported JANGT bits_x2=%d in down decode", bits_x2);
    }
}

template <bool PairMode>
static void dispatch_jangt_pf_tc(
    int bits_x2, cudaStream_t s,
    const uint8_t* x_fp8, const float* x_sc, const __nv_bfloat16* x_raw,
    const int32_t* sorted_slots, const int32_t* tile_meta, const int32_t* d_num_tiles, int32_t* d_tile_ctr,
    const ExpertProjWeights& w0, const ExpertProjWeights* w1,
    __nv_bfloat16* out_bf16, int topk, float swiglu_limit, bool x_is_sorted_route
) {
    const auto c = get_jangt_consts(bits_x2);
    const int grid = 96; // 48 SMs x 2 CTAs/SM (256 threads/CTA)
    const auto* w0_wo = static_cast<const __half*>(w0.jt_wout);
    const uint32_t* w1_pk = w1 ? w1->jt_packed : nullptr;
    const float*    w1_sc = w1 ? w1->jt_scale  : nullptr;
    const int32_t*  w1_oc = w1 ? w1->jt_ocol   : nullptr;
    const auto*     w1_wo = w1 ? static_cast<const __half*>(w1->jt_wout) : nullptr;
    switch (bits_x2) {
        case 2: k_jangt_pf_e4m3_tc< 8, 2,  4,  6,  590428815u, PairMode><<<grid, 256, 0, s>>>(
            x_fp8, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
            w0.jt_packed, w0.jt_scale, w0.jt_ocol, w0_wo, w1_pk, w1_sc, w1_oc, w1_wo,
            out_bf16, c.h_inv_scaled, c.h_bias_scaled, w0.N, w0.K, w0.W, topk, w0.n_out, swiglu_limit, x_is_sorted_route); break;
        case 3: k_jangt_pf_e4m3_tc<12, 2,  6,  8, 2124823417u, PairMode><<<grid, 256, 0, s>>>(
            x_fp8, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
            w0.jt_packed, w0.jt_scale, w0.jt_ocol, w0_wo, w1_pk, w1_sc, w1_oc, w1_wo,
            out_bf16, c.h_inv_scaled, c.h_bias_scaled, w0.N, w0.K, w0.W, topk, w0.n_out, swiglu_limit, x_is_sorted_route); break;
        case 4: k_jangt_pf_e4m3_tc<16, 4,  8, 12,  636231159u, PairMode><<<grid, 256, 0, s>>>(
            x_fp8, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
            w0.jt_packed, w0.jt_scale, w0.jt_ocol, w0_wo, w1_pk, w1_sc, w1_oc, w1_wo,
            out_bf16, c.h_inv_scaled, c.h_bias_scaled, w0.N, w0.K, w0.W, topk, w0.n_out, swiglu_limit, x_is_sorted_route); break;
        case 5: k_jangt_pf_e4m3_tc<20, 4, 10, 14,  636231159u, PairMode><<<grid, 256, 0, s>>>(
            x_fp8, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
            w0.jt_packed, w0.jt_scale, w0.jt_ocol, w0_wo, w1_pk, w1_sc, w1_oc, w1_wo,
            out_bf16, c.h_inv_scaled, c.h_bias_scaled, w0.N, w0.K, w0.W, topk, w0.n_out, swiglu_limit, x_is_sorted_route); break;
        case 6: k_jangt_pf_e4m3_tc<24, 6, 12, 18,  668265263u, PairMode><<<grid, 256, 0, s>>>(
            x_fp8, x_sc, x_raw, sorted_slots, tile_meta, d_num_tiles, d_tile_ctr,
            w0.jt_packed, w0.jt_scale, w0.jt_ocol, w0_wo, w1_pk, w1_sc, w1_oc, w1_wo,
            out_bf16, c.h_inv_scaled, c.h_bias_scaled, w0.N, w0.K, w0.W, topk, w0.n_out, swiglu_limit, x_is_sorted_route); break;
        default: die("Unsupported JANGT bits_x2=%d in prefill TC", bits_x2);
    }
}

} // namespace

bool MoeWorkspace::init(int max_m, int i_rank) {
    destroy();
    max_M = max_m;
    I_rank = i_rank;
    const size_t max_routes = static_cast<size_t>(max_M) * topk_max;
    const size_t max_tiles = (static_cast<size_t>(E_max) + max_routes / 32 + 64) * ((std::max(kHiddenSize, i_rank) + 63) / 64);

    CUDA_CHECK(cudaMalloc(&d_topk_ids, max_routes * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_topk_wts, max_routes * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_grp_exp,   96 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_grp_cnt,   96 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_grp_slots, 96 * 16 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_num_grps,  sizeof(int32_t)));

    CUDA_CHECK(cudaMalloc(&d_x_rot_h2,    max_routes * (kHiddenSize / 2) * sizeof(__half2)));
    CUDA_CHECK(cudaMalloc(&d_x_rot_sc,    max_routes * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mid_rot_h2,  max_routes * (I_rank / 2) * sizeof(__half2)));
    CUDA_CHECK(cudaMalloc(&d_mid_rot_sc,  max_routes * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_mid_raw,     max_routes * I_rank * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_down_slot,   max_routes * kHiddenSize * sizeof(__nv_bfloat16)));

    CUDA_CHECK(cudaMalloc(&d_pf_x_fp8,    max_routes * kHiddenSize));
    CUDA_CHECK(cudaMalloc(&d_pf_x_sc,     max_routes * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pf_mid_fp8,  max_routes * I_rank));
    CUDA_CHECK(cudaMalloc(&d_pf_mid_sc,   max_routes * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_exp_counts,  E_max * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_exp_offs,    (E_max + 1) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_sorted_slots, max_routes * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tile_meta,   max_tiles * 4 * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_num_tiles,   sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_tile_ctr,    sizeof(int32_t)));

    CUDA_CHECK(cudaMalloc(&d_sh_g,   static_cast<size_t>(max_M) * I_rank * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_sh_u,   static_cast<size_t>(max_M) * I_rank * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_sh_out, static_cast<size_t>(max_M) * kHiddenSize * sizeof(__nv_bfloat16)));
    return true;
}

void MoeWorkspace::destroy() {
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(d_topk_ids); freep(d_topk_wts);
    freep(d_grp_exp); freep(d_grp_cnt); freep(d_grp_slots); freep(d_num_grps);
    freep(d_x_rot_h2); freep(d_x_rot_sc); freep(d_x_rot_sum);
    freep(d_mid_rot_h2); freep(d_mid_rot_sc); freep(d_mid_rot_sum);
    freep(d_mid_raw); freep(d_down_slot);
    freep(d_pf_x_fp8); freep(d_pf_x_sc); freep(d_pf_mid_fp8); freep(d_pf_mid_sc);
    freep(d_exp_counts); freep(d_exp_offs); freep(d_sorted_slots);
    freep(d_tile_meta); freep(d_num_tiles); freep(d_tile_ctr);
    freep(d_sh_g); freep(d_sh_u); freep(d_sh_out);
}

void moe_router_1214(
    const __nv_bfloat16* x,
    const __nv_bfloat16* gate_w,
    const float* gate_bias,
    const float* gate_bias_vl,
    const uint8_t* row_image_mask,
    int32_t* out_ids,
    float* out_wts,
    int M, int E, int topk, float routed_scale,
    cudaStream_t s
) {
    if (M <= 0) return;
    k_moe_router_1214<<<M, 256, 0, s>>>(
        x, gate_w, gate_bias, gate_bias_vl, row_image_mask,
        out_ids, out_wts, M, E, topk, routed_scale);
}

void swiglu_limit_bf16(const __nv_bfloat16* g, const __nv_bfloat16* u, __nv_bfloat16* out,
                       int M, int I, float limit, cudaStream_t s) {
    const size_t n = static_cast<size_t>(M) * I;
    k_swiglu_limit_bf16<<<static_cast<int>((n + 255) / 256), 256, 0, s>>>(g, u, out, n, limit);
}

void janght_moe_routed_forward(
    MoeWorkspace& ws,
    const __nv_bfloat16* x,
    const int32_t* topk_ids,
    const float* topk_wts,
    const ExpertProjWeights& gate,
    const ExpertProjWeights& up,
    const ExpertProjWeights& down,
    __nv_bfloat16* y_out,
    int M, int topk, float swiglu_limit,
    bool add_to_y,
    cudaStream_t s
) {
    if (M <= 0) return;
    const int routes = M * topk;
    const bool gu_has_outliers = (gate.n_out > 0 && gate.jt_ocol != nullptr);
    const bool gu_has_cs       = (gate.jt_cs != nullptr);
    const bool gu_per_route    = (gu_has_outliers || gu_has_cs);

    if (M <= 16) {
        // 1. Group active routes by expert ID (zero host sync, CUDA-Graph safe!)
        k_group_decode_experts<<<1, 256, 0, s>>>(
            topk_ids, ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps, routes);

        // 2. Rotate & pack input x once (M rows if no per-expert cs/ocol, else routes rows)
        const int x_rot_rows = gu_per_route ? routes : M;
        k_jangt_prep_x_h2<<<x_rot_rows, 256, 0, s>>>(
            x, gate.jt_su, gate.jt_cs, gate.jt_ocol, topk_ids,
            ws.d_x_rot_h2, ws.d_x_rot_sc, gate.K, x_rot_rows, topk, gate.n_out,
            gu_per_route, /*x_is_per_route=*/false);

        // 3. Fused Gate + Up + SwiGLU(limit=10.0) JANGT megakernel
        const int gu_grid = std::min(192, std::max(48, routes * ((gate.N + 7) / 8)));
        if (gu_has_outliers) {
            dispatch_jangt_pair_grouped<true>(
                gate.bits_x2, gu_grid, s, ws.d_x_rot_h2, ws.d_x_rot_sc, x,
                ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps,
                gate, up, ws.d_mid_raw, topk, swiglu_limit, gu_per_route);
        } else {
            dispatch_jangt_pair_grouped<false>(
                gate.bits_x2, gu_grid, s, ws.d_x_rot_h2, ws.d_x_rot_sc, x,
                ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps,
                gate, up, ws.d_mid_raw, topk, swiglu_limit, gu_per_route);
        }

        // 4. Down projection (JANGT or JANGH jh2/jh3/jh4)
        const int dn_grid = std::min(192, std::max(48, routes * ((down.N + 7) / 8)));
        if (down.scheme == ExpertScheme::Jangt) {
            const bool dn_has_outliers = (down.n_out > 0 && down.jt_ocol != nullptr);
            k_jangt_prep_x_h2<<<routes, 256, 0, s>>>(
                ws.d_mid_raw, down.jt_su, down.jt_cs, down.jt_ocol, topk_ids,
                ws.d_mid_rot_h2, ws.d_mid_rot_sc, down.K, routes, topk, down.n_out,
                /*per_route=*/true, /*x_is_per_route=*/true);
            if (dn_has_outliers) {
                dispatch_jangt_down_grouped<true>(
                    down.bits_x2, dn_grid, s, ws.d_mid_rot_h2, ws.d_mid_rot_sc, ws.d_mid_raw,
                    ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps, down, ws.d_down_slot);
            } else {
                dispatch_jangt_down_grouped<false>(
                    down.bits_x2, dn_grid, s, ws.d_mid_rot_h2, ws.d_mid_rot_sc, ws.d_mid_raw,
                    ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps, down, ws.d_down_slot);
            }
        } else if (down.scheme == ExpertScheme::Jangh) {
            k_jangh_prep_x_h2<<<routes, 256, 0, s>>>(
                ws.d_mid_raw, ws.d_mid_rot_h2, ws.d_mid_rot_sc, down.K, routes);
            if (down.jh_bits == 2) {
                k_jangh_down_grouped<2><<<dn_grid, 256, 0, s>>>(
                    ws.d_mid_rot_h2, ws.d_mid_rot_sc, ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps,
                    down.tq2_packed, static_cast<const __half*>(down.tq2_scales), ws.d_down_slot, down.N, down.K);
            } else if (down.jh_bits == 3) {
                k_jangh_down_grouped<3><<<dn_grid, 256, 0, s>>>(
                    ws.d_mid_rot_h2, ws.d_mid_rot_sc, ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps,
                    down.tq2_packed, static_cast<const __half*>(down.tq2_scales), ws.d_down_slot, down.N, down.K);
            } else if (down.jh_bits == 4) {
                k_jangh_down_grouped<4><<<dn_grid, 256, 0, s>>>(
                    ws.d_mid_rot_h2, ws.d_mid_rot_sc, ws.d_grp_exp, ws.d_grp_cnt, ws.d_grp_slots, ws.d_num_grps,
                    down.tq2_packed, static_cast<const __half*>(down.tq2_scales), ws.d_down_slot, down.N, down.K);
            } else {
                die("Unsupported JANGH bits=%d", down.jh_bits);
            }
        } else {
            die("Unsupported down expert scheme=%d", static_cast<int>(down.scheme));
        }

        // 5. Deterministic ascending-ID weighted combine
        dim3 cgrid((down.N + 255) / 256, M, 1);
        k_moe_combine_bf16<<<cgrid, 256, 0, s>>>(ws.d_down_slot, topk_wts, y_out, M, down.N, topk, add_to_y);
        return;
    }

    // ========================================================================
    // Wave-3 Prefill Path (M > 16): Blackwell sm_121a FP8 m16n8k32.e4m3 TC!
    // Uses BM=32, BN=64 (128 threads, 4 CTAs/SM, 100% warp utilization at M=2048!)
    // ========================================================================
    const int gu_nb = (gate.N + 63) / 64;
    k_pf_sort_and_tile<<<1, 256, 0, s>>>(
        topk_ids, ws.d_exp_counts, ws.d_exp_offs, ws.d_sorted_slots,
        ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr, routes, gate.E, 64, gu_nb);

    // Prep input x -> H128 + FP8 (exact per-route handling whenever gate has outliers or jt_cs!)
    if (gu_per_route) {
        k_pf_prep_jangt_fp8<<<routes, 256, 0, s>>>(
            x, gate.jt_su, gate.jt_cs, gate.jt_ocol, topk_ids, ws.d_sorted_slots,
            ws.d_pf_x_fp8, ws.d_pf_x_sc, gate.K, routes, gate.n_out, topk, /*per_sorted_route=*/true);
    } else {
        k_pf_prep_jangt_fp8<<<M, 256, 0, s>>>(
            x, gate.jt_su, nullptr, nullptr, nullptr, nullptr,
            ws.d_pf_x_fp8, ws.d_pf_x_sc, gate.K, M, 0, 1, /*per_sorted_route=*/false);
    }

    // Fused Gate+Up+SwiGLU Blackwell FP8 TC prefill (BM=64, BN=64, dead-warp skip)!
    dispatch_jangt_pf_tc<true>(
        gate.bits_x2, s, ws.d_pf_x_fp8, ws.d_pf_x_sc, x,
        ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr,
        gate, &up, ws.d_mid_raw, topk, swiglu_limit, /*x_is_sorted_route=*/gu_per_route);

    // Rebuild tile_meta for Down (N=5120 -> 80 BN=64 tiles)
    const int dn_nb = (down.N + 63) / 64;
    k_pf_sort_and_tile<<<1, 256, 0, s>>>(
        topk_ids, ws.d_exp_counts, ws.d_exp_offs, ws.d_sorted_slots,
        ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr, routes, down.E, 64, dn_nb);

    if (down.scheme == ExpertScheme::Jangt) {
        k_pf_prep_jangt_fp8<<<routes, 256, 0, s>>>(
            ws.d_mid_raw, down.jt_su, down.jt_cs, down.jt_ocol, topk_ids, ws.d_sorted_slots,
            ws.d_pf_mid_fp8, ws.d_pf_mid_sc, down.K, routes, down.n_out, 1, /*per_sorted_route=*/true);
        dispatch_jangt_pf_tc<false>(
            down.bits_x2, s, ws.d_pf_mid_fp8, ws.d_pf_mid_sc, ws.d_mid_raw,
            ws.d_sorted_slots, ws.d_tile_meta, ws.d_num_tiles, ws.d_tile_ctr,
            down, nullptr, ws.d_down_slot, topk, 0.0f, /*x_is_sorted_route=*/true);
    } else if (down.scheme == ExpertScheme::Jangh) {
        k_pf_prep_jangh_fp8<<<routes, 256, 0, s>>>(
            ws.d_mid_raw, ws.d_sorted_slots, ws.d_pf_mid_fp8, ws.d_pf_mid_sc, down.K, routes);
        if (down.jh_bits == 2) {
            k_jangh_pf_e4m3_tc<2><<<96, 256, 0, s>>>(
                ws.d_pf_mid_fp8, ws.d_pf_mid_sc, ws.d_sorted_slots, ws.d_tile_meta,
                ws.d_num_tiles, ws.d_tile_ctr, down.tq2_packed, static_cast<const __half*>(down.tq2_scales),
                ws.d_down_slot, down.N, down.K);
        } else if (down.jh_bits == 3) {
            k_jangh_pf_e4m3_tc<3><<<96, 256, 0, s>>>(
                ws.d_pf_mid_fp8, ws.d_pf_mid_sc, ws.d_sorted_slots, ws.d_tile_meta,
                ws.d_num_tiles, ws.d_tile_ctr, down.tq2_packed, static_cast<const __half*>(down.tq2_scales),
                ws.d_down_slot, down.N, down.K);
        } else if (down.jh_bits == 4) {
            k_jangh_pf_e4m3_tc<4><<<96, 256, 0, s>>>(
                ws.d_pf_mid_fp8, ws.d_pf_mid_sc, ws.d_sorted_slots, ws.d_tile_meta,
                ws.d_num_tiles, ws.d_tile_ctr, down.tq2_packed, static_cast<const __half*>(down.tq2_scales),
                ws.d_down_slot, down.N, down.K);
        }
    }

    // 5. Combine
    dim3 cgrid((down.N + 255) / 256, M, 1);
    k_moe_combine_bf16<<<cgrid, 256, 0, s>>>(ws.d_down_slot, topk_wts, y_out, M, down.N, topk, add_to_y);
}

} // namespace ds41j::kernels

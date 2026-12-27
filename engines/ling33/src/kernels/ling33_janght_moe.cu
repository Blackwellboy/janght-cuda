// ============================================================================
// ling33_janght_moe.cu — Blackwell sm_121a JANGT v1 (H128, 1.0..3.0 bpw) &
//                        JANGH v2 (H32, 2b/3b/4b OddCubicV2) MoE Kernels
//
// Supports BOTH:
//   - Ling-3.3-flash Backbone: E = 512, top-8, hidden = 4096, inter_loc = 1280/640
//   - Bundled DSpark:          E = 128, top-4, hidden = 4096, inter_loc = 1280/640
//
// 3 Regimes (0 warnings, 0 spills, 0 odd-UR LDGSTS, 0 STL/LDL):
//   1. M == 1 Ultra-Fast Streaming Decode (0 atomics, exact FP32 activation dots)
//   2. M == 2..16 Weight-Reusing Exact Grouped Verify (32 rows/CTA, NB={1,2,4},
//      100% BITWISE 0-ULP identical to M == 1!)
//   3. M > 16 Extreme Cold Prefill: Persistent BM=64xBN=64 work-stealing Blackwell
//      FP8 Tensor Core (mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32)!
// ============================================================================

#define LING33_WITH_CUDA 1
#include "ling33_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace ling33::kernels {
namespace {

constexpr float kInvSqrt128 = 0.08838834764831845f;
constexpr float kInvSqrt32  = 0.1767766952966369f;
constexpr float kFp8WScale  = 32.0f;
constexpr float kInvFp8WScale = 1.0f / 32.0f;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, m));
    return v;
}

// Exact BailingMoeV3MLP Clamped SwiGLU: silu(g) FIRST, then min(s, lim) * clamp(u, -lim, lim)
__device__ __forceinline__ float bailing_swiglu_f32(float g, float u, float limit) {
    float s = g / (1.0f + expf(-g));
    if (limit > 0.0f) {
        if (s > limit) s = limit;
        if (u > limit) u = limit;
        if (u < -limit) u = -limit;
    }
    return s * u;
}

__device__ __forceinline__ uint32_t cvt_h2_e4m3x2(uint32_t h2) {
    uint32_t r;
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f16x2 t, %1; cvt.u32.u16 %0, t;}" : "=r"(r) : "r"(h2));
    return r;
}

__device__ __forceinline__ uint32_t f32x2_to_e4m3x2_u16(float lo, float hi) {
    uint32_t r;
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; cvt.u32.u16 %0, t;}"
        : "=r"(r) : "f"(lo), "f"(hi));
    return r;
}

__device__ __forceinline__ uint8_t f32_to_fp8_u8(float v) {
    __nv_fp8_e4m3 q(fminf(fmaxf(v, -448.0f), 448.0f));
    return *reinterpret_cast<const uint8_t*>(&q);
}

__device__ __forceinline__ uint32_t swz64(uint32_t row, uint32_t c16) {
    return ((c16 ^ (row & 3u)) << 4);
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&d)[4], const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(addr));
}

__device__ __forceinline__ void mma_e4m3_acc(
    float& d0, float& d1, float& d2, float& d3,
    const uint32_t (&a)[4], uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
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
        const float b0 = __shfl_xor_sync(0xFFFFFFFFu, v0, mask);
        const float b1 = __shfl_xor_sync(0xFFFFFFFFu, v1, mask);
        const float b2 = __shfl_xor_sync(0xFFFFFFFFu, v2, mask);
        const float b3 = __shfl_xor_sync(0xFFFFFFFFu, v3, mask);
        if ((lane & mask) == 0) { v0 += b0; v1 += b1; v2 += b2; v3 += b3; }
        else                    { v0 = b0 - v0; v1 = b1 - v1; v2 = b2 - v2; v3 = b3 - v3; }
    }
    v0 *= kInvSqrt128; v1 *= kInvSqrt128; v2 *= kInvSqrt128; v3 *= kInvSqrt128;
}

// Exact Sylvester H32 across 32 lanes x 1 float/lane
__device__ __forceinline__ float warp_fwht32(float v) {
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int mask = 1; mask <= 16; mask <<= 1) {
        const float b = __shfl_xor_sync(0xFFFFFFFFu, v, mask);
        v = ((lane & mask) == 0) ? (v + b) : (b - v);
    }
    return v * kInvSqrt32;
}

// Register-only OddCubicV2 2-bit / 3-bit / 4-bit codebooks (0 local memory!)
template <int BITS>
__device__ __forceinline__ float jangh_val(uint32_t c) {
    if constexpr (BITS == 2) {
        const float mag = (((c ^ (c >> 1)) & 1u) ? 0.45283125f : 1.51044375f);
        return __int_as_float(__float_as_int(mag) ^ ((~c & 2u) << 30));
    } else if constexpr (BITS == 3) {
        const float u = static_cast<float>(c) - 3.5f;
        return u * fmaf(0.011599999999999997f, u * u, 0.47124999999999995f);
    } else {
        const float u = static_cast<float>(c) - 7.5f;
        return u * fmaf(0.002100000000000002f, u * u, 0.2405f);
    }
}

struct JangtDeviceConsts {
    uint32_t step_bits, sh1, sh2, sh3, mult;
    float bias0, bias1, inv_sd0, inv_sd1;
    __half2 h_inv_scaled, h_bias_scaled;
};

static inline JangtDeviceConsts make_jangt_consts(int bits_x2) {
    const auto& r = kJangtRates[jangt_rate_idx(static_cast<uint32_t>(bits_x2))];
    JangtDeviceConsts c{};
    c.step_bits = r.step_bits;
    c.sh1 = r.sh1; c.sh2 = r.sh2; c.sh3 = r.sh3; c.mult = r.mult;
    float mu0 = 0.0f, mu1 = 0.0f;
    std::memcpy(&mu0, &r.mu0_bits, 4);
    std::memcpy(&mu1, &r.mu1_bits, 4);
    std::memcpy(&c.inv_sd0, &r.inv_sd0_bits, 4);
    std::memcpy(&c.inv_sd1, &r.inv_sd1_bits, 4);
    c.bias0 = -mu0 * c.inv_sd0;
    c.bias1 = -mu1 * c.inv_sd1;
    c.h_inv_scaled  = __floats2half2_rn(c.inv_sd0 * kFp8WScale, c.inv_sd1 * kFp8WScale);
    c.h_bias_scaled = __floats2half2_rn(c.bias0 * kFp8WScale, c.bias1 * kFp8WScale);
    return c;
}

__device__ __forceinline__ float2 jangt_decode_pair_f32(uint32_t st12, const JangtDeviceConsts& jc) {
    const uint32_t p = ((st12 * jc.mult) & kJangtMask) | kJangtOrb;
    const float2 raw = __half22float2(*reinterpret_cast<const __half2*>(&p));
    return make_float2(fmaf(raw.x, jc.inv_sd0, jc.bias0), fmaf(raw.y, jc.inv_sd1, jc.bias1));
}

__device__ __forceinline__ uint32_t jangt_decode_pair_e4m3x2(uint32_t st12, const JangtDeviceConsts& jc) {
    const uint32_t p = ((st12 * jc.mult) & kJangtMask) | kJangtOrb;
    const __half2 raw = *reinterpret_cast<const __half2*>(&p);
    const __half2 sc  = __hfma2(raw, jc.h_inv_scaled, jc.h_bias_scaled);
    return cvt_h2_e4m3x2(*reinterpret_cast<const uint32_t*>(&sc));
}

// ============================================================================
// 0. Expert Grouper, Work-Stealing Tile Builder, & Deterministic Combine
// ============================================================================
__global__ __launch_bounds__(256)
void k_lmoe_group_pairs(
    const int32_t* __restrict__ route_ids,
    int32_t*       __restrict__ exp_counts,
    int32_t*       __restrict__ exp_offsets,
    int32_t*       __restrict__ sorted_pairs,
    int32_t*       __restrict__ active_exps,
    int32_t*       __restrict__ num_active,
    int E, int total_pairs)
{
    __shared__ int32_t s_cnt[kNumRoutedExperts];
    __shared__ int32_t s_off[kNumRoutedExperts + 1];
    __shared__ int32_t s_cur[kNumRoutedExperts];
    const int tid = threadIdx.x;
    for (int e = tid; e < E; e += 256) s_cnt[e] = 0;
    __syncthreads();
    for (int p = tid; p < total_pairs; p += 256) {
        const int e = route_ids[p];
        if (e >= 0 && e < E) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int sum = 0, act = 0;
        for (int e = 0; e < E; ++e) {
            s_off[e] = sum; s_cur[e] = sum;
            const int c = s_cnt[e];
            if (c > 0) active_exps[act++] = e;
            sum += c;
        }
        s_off[E] = sum;
        *num_active = act;
    }
    __syncthreads();
    for (int e = tid; e < E; e += 256) { exp_counts[e] = s_cnt[e]; exp_offsets[e] = s_off[e]; }
    if (tid == 0) exp_offsets[E] = s_off[E];
    __syncthreads();
    for (int p = tid; p < total_pairs; p += 256) {
        const int e = route_ids[p];
        if (e >= 0 && e < E) sorted_pairs[atomicAdd(&s_cur[e], 1)] = p;
    }
}

__global__ __launch_bounds__(256)
void k_lmoe_hist_mcta(const int32_t* __restrict__ route_ids, int32_t* __restrict__ exp_counts, int E, int total_pairs) {
    __shared__ int32_t s_cnt[kNumRoutedExperts];
    for (int e = threadIdx.x; e < E; e += 256) s_cnt[e] = 0;
    __syncthreads();
    const int stride = gridDim.x * 256;
    for (int p = blockIdx.x * 256 + threadIdx.x; p < total_pairs; p += stride) {
        const int e = route_ids[p];
        if (e >= 0 && e < E) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();
    for (int e = threadIdx.x; e < E; e += 256) if (s_cnt[e] > 0) atomicAdd(&exp_counts[e], s_cnt[e]);
}

__global__ __launch_bounds__(256)
void k_lmoe_prefix_mcta(
    int32_t* __restrict__ exp_counts, int32_t* __restrict__ exp_offsets,
    int32_t* __restrict__ active_exps, int32_t* __restrict__ num_active, int E)
{
    if (threadIdx.x == 0) {
        int sum = 0, act = 0;
        for (int e = 0; e < E; ++e) {
            const int c = exp_counts[e];
            exp_offsets[e] = sum;
            if (c > 0) active_exps[act++] = e;
            sum += c;
        }
        exp_offsets[E] = sum;
        *num_active = act;
    }
}

__global__ __launch_bounds__(256)
void k_lmoe_scatter_mcta(
    const int32_t* __restrict__ route_ids, int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_offsets, int32_t* __restrict__ sorted_pairs,
    int E, int total_pairs)
{
    const int stride = gridDim.x * 256;
    for (int p = blockIdx.x * 256 + threadIdx.x; p < total_pairs; p += stride) {
        const int e = route_ids[p];
        if (e >= 0 && e < E) sorted_pairs[exp_offsets[e] + atomicSub(&exp_counts[e], 1) - 1] = p;
    }
}

template <int BM, int BN, int N_GRP = 0>
__global__ __launch_bounds__(256)
void k_lmoe_build_tiles(
    const int32_t* __restrict__ exp_offsets, const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ num_active, int32_t* __restrict__ tile_meta,
    int32_t* __restrict__ tile_cnt, int32_t* __restrict__ tile_ctr,
    int N_cols, int max_tiles)
{
    __shared__ int32_t s_cnt[kNumRoutedExperts];
    __shared__ int32_t s_off[kNumRoutedExperts + 1];
    const int tid = threadIdx.x;
    const int nact = *num_active;
    const int n_tiles = (N_cols + BN - 1) / BN;

    for (int a = tid; a < nact; a += 256) {
        const int e = active_exps[a];
        const int cnt_tot = exp_offsets[e + 1] - exp_offsets[e];
        const int mt = (cnt_tot + BM - 1) / BM;
        s_cnt[a] = (N_GRP > 0) ? mt : (mt * n_tiles);
    }
    __syncthreads();

    if (tid == 0) {
        int sum = 0;
        for (int a = 0; a < nact; ++a) {
            s_off[a] = sum;
            sum += s_cnt[a];
        }
        s_off[nact] = sum;
        const int tot = (N_GRP > 0) ? (sum * n_tiles) : sum;
        *tile_cnt = (tot < max_tiles) ? tot : max_tiles;
        *tile_ctr = 0;
    }
    __syncthreads();

    if constexpr (N_GRP > 0) {
        // L2-pinned N-group outer ordering for Down projection:
        // Keeps dst_f32 atomicAdd working set at M * (N_GRP * BN) * 4B (~8.4 MiB <= 24 MiB L2!)
        // while preserving N_GRP-way (8x) L1/L2 reuse of x_fp8_sorted per expert!
        const int m_tot = s_off[nact];
        for (int nt_beg = 0; nt_beg < n_tiles; nt_beg += N_GRP) {
            const int ng = (n_tiles - nt_beg < N_GRP) ? (n_tiles - nt_beg) : N_GRP;
            const int grp_base = nt_beg * m_tot;
            for (int a = tid; a < nact; a += 256) {
                const int e = active_exps[a];
                const int off0 = exp_offsets[e];
                const int cnt_tot = exp_offsets[e + 1] - off0;
                int out_t = grp_base + s_off[a] * ng;
                for (int m0 = 0; m0 < cnt_tot; m0 += BM) {
                    const int mc = (cnt_tot - m0 < BM) ? (cnt_tot - m0) : BM;
                    for (int ni = 0; ni < ng; ++ni) {
                        if (out_t < max_tiles) {
                            const int idx4 = out_t * 4;
                            tile_meta[idx4 + 0] = e;
                            tile_meta[idx4 + 1] = off0 + m0;
                            tile_meta[idx4 + 2] = mc;
                            tile_meta[idx4 + 3] = (nt_beg + ni) * BN;
                        }
                        ++out_t;
                    }
                }
            }
        }
    } else {
        for (int a = tid; a < nact; a += 256) {
            const int e = active_exps[a];
            const int off0 = exp_offsets[e];
            const int cnt_tot = exp_offsets[e + 1] - off0;
            int out_t = s_off[a];
            for (int m0 = 0; m0 < cnt_tot; m0 += BM) {
                const int mc = (cnt_tot - m0 < BM) ? (cnt_tot - m0) : BM;
                for (int nt = 0; nt < n_tiles; ++nt) {
                    if (out_t < max_tiles) {
                        const int idx4 = out_t * 4;
                        tile_meta[idx4 + 0] = e;
                        tile_meta[idx4 + 1] = off0 + m0;
                        tile_meta[idx4 + 2] = mc;
                        tile_meta[idx4 + 3] = nt * BN;
                    }
                    ++out_t;
                }
            }
        }
    }
}

__global__ __launch_bounds__(256)
void k_lmoe_det_sum(
    const float*   __restrict__ pair_out,
    const int32_t* __restrict__ route_ids,
    __nv_bfloat16* __restrict__ out_bf16,
    int M, int E, int top_k)
{
    const int d = blockIdx.x * 256 + threadIdx.x;
    const int m = blockIdx.y;
    if (m >= M || d >= kHidden) return;
    float sum = 0.0f;
    const size_t base = static_cast<size_t>(m) * top_k * kHidden + d;
    const int pbase = m * top_k;
    for (int k = 0; k < top_k; ++k) {
        const int e = route_ids[pbase + k];
        if (e >= 0 && e < E) sum = __fadd_rn(sum, pair_out[base + static_cast<size_t>(k) * kHidden]);
    }
    out_bf16[static_cast<size_t>(m) * kHidden + d] = __float2bfloat16_rn(sum);
}

// Down weights in the FP8 dot include a factor of 32. In unscaled
// units the JANGT LUT and every 2/3/4-bit JANGH code are bounded by 3.
// Use the actual quantized activation after rotation, plus the unrotated
// outlier terms. Store by original pair so scatter order cannot affect a step.
__global__ void k_lmoe_pair_bounds(
    const int* offsets, const int* pairs, const float* route_w,
    const uint8_t* fp8, const float* xs, const __nv_bfloat16* mid,
    const float* scales, const __half* hsc, const int* oc, const __half* wo,
    int width, int K, bool sorted, float* bounds)
{
    const int e = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int begin = offsets[e], end = offsets[e + 1];
    if (begin == end) return;
    float a = 0, b = 0;
    for (int i = tid; i < kHidden; i += 256) {
        const int j = e * kHidden + i;
        a = fmaxf(a, fabsf(scales ? scales[j] : __half2float(hsc[j])));
    }
    if (wo && oc) {
        for (int i = tid; i < kHidden * width; i += 256)
            b = fmaxf(b, fabsf(__half2float(wo[e * kHidden * width + i])));
    }
    __shared__ float2 maxima[8];
    a = warp_max(a); b = warp_max(b);
    if (!lane) maxima[warp] = make_float2(a, b);
    __syncthreads();
    a = warp_max(maxima[lane & 7].x);
    b = warp_max(maxima[lane & 7].y);
    for (int j = begin + warp; j < end; j += 8) {
        const int p = pairs[j], row = sorted ? j : p;
        float sum = 0;
        for (int i = lane; i < K; i += 32) {
            __nv_fp8_e4m3 v;
            v.__x = fp8[static_cast<size_t>(row) * K + i] & 127;
            sum += static_cast<float>(v);
        }
        sum = warp_sum(sum);
        if (!lane) {
            float extra = 0;
            if (oc && wo) for (int i = 0; i < width; ++i) {
                const int col = oc[e * width + i];
                if (col >= 0) extra += fabsf(__bfloat162float(mid[static_cast<size_t>(row) * K + col]));
            }
            bounds[p] = (sum * xs[row] * (3.f * a) + extra * b) * fabsf(route_w[p]);
        }
    }
}

__global__ void k_lmoe_sum_steps(const float* bounds, const int* ids, int E,
                                 int M, int top_k, float2* steps) {
    const int m = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    float total = 0;
    for (int k = 0; k < top_k; ++k) {
        const int p = m * top_k + k;
        if (static_cast<unsigned>(ids[p]) < static_cast<unsigned>(E)) total += bounds[p];
    }
    // Reserve 1/1024 for FP32 arithmetic and up to eight half-step errors.
    // Even the absolute sum in step units fits in 24 bits. Both powers are
    // normal. If the bound overflows, 2^108 covers eight finite FP32 values.
    const int exp = int(__float_as_uint(total * 1.0009765625f) >> 23);
    const int s = exp >= 255 ? 235 : max(1, exp - 23);
    steps[m] = make_float2(__uint_as_float(unsigned(s) << 23),
                           __uint_as_float(unsigned(254 - s) << 23));
}

__global__ __launch_bounds__(256)
void k_lmoe_cast_f32_bf16(const float* __restrict__ in_f32, __nv_bfloat16* __restrict__ out_bf16,
                          size_t n, const float2* steps) {
    const size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) out_bf16[i] = __float2bfloat16_rn(in_f32[i] * steps[i / kHidden].x);
}

// ============================================================================
// 1. EXACT-ACTIVATION WARP DOT HELPERS (SHARED BY M == 1 AND M == 2..16 -> 0-ULP!)
//    Prepares x_rot inside CTA SMEM [NB, K] (exact H128/H32 + su + cs + ocol zeroing!)
//    so EVERY token executes the EXACT same per-lane reduction order as M == 1!
// ============================================================================

// Helper: prepare 1 rotated token into s_x[K] (FP32) inside a CTA of nthreads (multiple of 32)
__device__ __forceinline__ void cta_prep_jangt_x_smem(
    const __nv_bfloat16* __restrict__ x_raw,
    const float*         __restrict__ su,
    const float*         __restrict__ cs_e,   // nullptr if !has_cs
    const int32_t*       __restrict__ ocol_e, // nullptr if ocol_w == 0
    int ocol_w, int K,
    float* __restrict__ s_x, int tid, int nthreads)
{
    const int n_blks  = K >> 7; // 32 for K=4096, 10 for K=1280, 5 for K=640
    const int n_warps = nthreads >> 5;
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    for (int blk = warp; blk < n_blks; blk += n_warps) {
        const int i0 = (blk << 7) + (lane << 2);
        const uint2 raw = *reinterpret_cast<const uint2*>(x_raw + i0);
        float v0 = __uint_as_float(raw.x << 16);
        float v1 = __uint_as_float(raw.x & 0xFFFF0000u);
        float v2 = __uint_as_float(raw.y << 16);
        float v3 = __uint_as_float(raw.y & 0xFFFF0000u);
        float4 s4 = *reinterpret_cast<const float4*>(su + i0);
        if (cs_e) {
            const float4 c4 = *reinterpret_cast<const float4*>(cs_e + i0);
            s4.x *= c4.x; s4.y *= c4.y; s4.z *= c4.z; s4.w *= c4.w;
        }
        for (int oj = 0; oj < ocol_w; ++oj) {
            const int oc = ocol_e[oj];
            if (oc >= i0 && oc < i0 + 4) {
                const int d = oc - i0;
                if (d == 0) s4.x = 0.0f;
                else if (d == 1) s4.y = 0.0f;
                else if (d == 2) s4.z = 0.0f;
                else s4.w = 0.0f;
            }
        }
        v0 *= s4.x; v1 *= s4.y; v2 *= s4.z; v3 *= s4.w;
        warp_fwht128(v0, v1, v2, v3);
        *reinterpret_cast<float4*>(s_x + i0) = make_float4(v0, v1, v2, v3);
    }
}

__device__ __forceinline__ void cta_prep_jangh_x_smem(
    const __nv_bfloat16* __restrict__ x_raw,
    int K, float* __restrict__ s_x, int tid, int nthreads)
{
    const int n_blks  = K >> 5;
    const int n_warps = nthreads >> 5;
    const int warp    = tid >> 5;
    const int lane    = tid & 31;
    for (int blk = warp; blk < n_blks; blk += n_warps) {
        const int idx = (blk << 5) + lane;
        s_x[idx] = warp_fwht32(__bfloat162float(x_raw[idx]));
    }
}

// Compile-time BITS_X2 (2..6) Warp-dot 1 JANGT weight row against NB rotated tokens in FP32 SMEM!
// Zero runtime shifts/branches/funnelshifts: all rates satisfy bo0 + sh3 + 12 <= 54 <= 64!
template <int BITS_X2, int NB>
__device__ __forceinline__ void warp_dot_jangt_row_nb(
    const uint32_t*      __restrict__ w_row,
    int wpr,
    float row_scale,
    const __nv_bfloat16* const (&x_raw_ptrs)[NB],
    const int32_t*       __restrict__ ocol_e,
    const __half*        __restrict__ wout_row,
    int ocol_w,
    const float*         __restrict__ s_x,
    int x_stride, int nb_valid, int K,
    const JangtDeviceConsts& jc, int lane,
    float (&out)[NB])
{
    const uint32_t step = (BITS_X2 > 0) ? kJangtRates[(BITS_X2 > 0 ? BITS_X2 - 2 : 0)].step_bits : jc.step_bits;
    const uint32_t sh1  = (BITS_X2 > 0) ? kJangtRates[(BITS_X2 > 0 ? BITS_X2 - 2 : 0)].sh1       : jc.sh1;
    const uint32_t sh2  = (BITS_X2 > 0) ? kJangtRates[(BITS_X2 > 0 ? BITS_X2 - 2 : 0)].sh2       : jc.sh2;
    const uint32_t sh3  = (BITS_X2 > 0) ? kJangtRates[(BITS_X2 > 0 ? BITS_X2 - 2 : 0)].sh3       : jc.sh3;

    float acc[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[b] = 0.0f;

    const int n_grp = K >> 3;
    for (int g = lane; g < n_grp; g += 32) {
        const uint32_t bit0 = static_cast<uint32_t>(g) * step;
        const uint32_t wi0  = bit0 >> 5;
        const uint32_t bo0  = bit0 & 31u;
        const uint32_t w0   = __ldg(w_row + wi0);
        const uint32_t w1   = ((bo0 + sh3 + 12u) > 32u && static_cast<int>(wi0 + 1u) < wpr) ? __ldg(w_row + wi0 + 1u) : 0u;
        const uint64_t sh   = ((static_cast<uint64_t>(w1) << 32) | static_cast<uint64_t>(w0)) >> bo0;

        const float2 p0 = jangt_decode_pair_f32(static_cast<uint32_t>( sh        & 0xFFFu), jc);
        const float2 p1 = jangt_decode_pair_f32(static_cast<uint32_t>((sh >> sh1) & 0xFFFu), jc);
        const float2 p2 = jangt_decode_pair_f32(static_cast<uint32_t>((sh >> sh2) & 0xFFFu), jc);
        const float2 p3 = jangt_decode_pair_f32(static_cast<uint32_t>((sh >> sh3) & 0xFFFu), jc);
        const int k0 = g << 3;
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            if (b < nb_valid) {
                const float4 v0 = *reinterpret_cast<const float4*>(s_x + b * x_stride + k0);
                const float4 v1 = *reinterpret_cast<const float4*>(s_x + b * x_stride + k0 + 4);
                float d = fmaf(p0.x, v0.x, 0.0f);
                d = fmaf(p0.y, v0.y, d); d = fmaf(p1.x, v0.z, d); d = fmaf(p1.y, v0.w, d);
                d = fmaf(p2.x, v1.x, d); d = fmaf(p2.y, v1.y, d); d = fmaf(p3.x, v1.z, d); d = fmaf(p3.y, v1.w, d);
                acc[b] = __fadd_rn(acc[b], d);
            }
        }
    }

#pragma unroll
    for (int b = 0; b < NB; ++b) {
        float y = __fmul_rn(warp_sum(acc[b]), row_scale);
        if (lane == 0 && b < nb_valid && ocol_w > 0 && ocol_e && wout_row) {
            for (int oj = 0; oj < ocol_w; ++oj) {
                const int oc = ocol_e[oj];
                if (oc >= 0) y = fmaf(__bfloat162float(x_raw_ptrs[b][oc]), __half2float(wout_row[oj]), y);
            }
        }
        out[b] = y;
    }
}

// Warp-dot 1 JANGH (2/3/4-bit OddCubicV2) row against NB H32-rotated tokens in FP32 SMEM
// Uses 1-cycle register warp-shuffle codebook LUT for 3-bit & 4-bit (0 cubic ALU, 0 bank conflicts, 0-ULP!)
template <int BITS, int NB>
__device__ __forceinline__ void warp_dot_jangh_row_nb(
    const uint32_t* __restrict__ w_row,
    float row_scale,
    const float*    __restrict__ s_x,
    int x_stride, int nb_valid, int K, int lane,
    float (&out)[NB])
{
    float acc[NB];
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[b] = 0.0f;

    if constexpr (BITS == 2) {
        const int n_words = K >> 4;
        for (int wi = lane; wi < n_words; wi += 32) {
            const uint32_t word = __ldg(w_row + wi);
            const int k0 = wi << 4;
            float wv[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) wv[i] = jangh_val<2>((word >> (i * 2)) & 3u);
#pragma unroll
            for (int b = 0; b < NB; ++b) {
                if (b < nb_valid) {
                    const float4 v0 = *reinterpret_cast<const float4*>(s_x + b * x_stride + k0 + 0);
                    const float4 v1 = *reinterpret_cast<const float4*>(s_x + b * x_stride + k0 + 4);
                    const float4 v2 = *reinterpret_cast<const float4*>(s_x + b * x_stride + k0 + 8);
                    const float4 v3 = *reinterpret_cast<const float4*>(s_x + b * x_stride + k0 + 12);
                    acc[b] = fmaf(wv[0],  v0.x, acc[b]); acc[b] = fmaf(wv[1],  v0.y, acc[b]);
                    acc[b] = fmaf(wv[2],  v0.z, acc[b]); acc[b] = fmaf(wv[3],  v0.w, acc[b]);
                    acc[b] = fmaf(wv[4],  v1.x, acc[b]); acc[b] = fmaf(wv[5],  v1.y, acc[b]);
                    acc[b] = fmaf(wv[6],  v1.z, acc[b]); acc[b] = fmaf(wv[7],  v1.w, acc[b]);
                    acc[b] = fmaf(wv[8],  v2.x, acc[b]); acc[b] = fmaf(wv[9],  v2.y, acc[b]);
                    acc[b] = fmaf(wv[10], v2.z, acc[b]); acc[b] = fmaf(wv[11], v2.w, acc[b]);
                    acc[b] = fmaf(wv[12], v3.x, acc[b]); acc[b] = fmaf(wv[13], v3.y, acc[b]);
                    acc[b] = fmaf(wv[14], v3.z, acc[b]); acc[b] = fmaf(wv[15], v3.w, acc[b]);
                }
            }
        }
    } else if constexpr (BITS == 3) {
        const float lut3    = jangh_val<3>(lane & 7);
        const int n_blks    = K >> 5;
        const int q_idx     = lane >> 3;
        const int sub       = lane & 7;
        const int shfl_base = lane & 24;
        const int wi0       = (sub * 12) >> 5;
        const int wi1       = (wi0 < 2) ? (wi0 + 1) : 2;
        const int sh        = (sub * 12) & 31;
        for (int b0 = 0; b0 < n_blks; b0 += 4) {
            const int blk = b0 + q_idx;
            const bool active = (blk < n_blks);
            const uint32_t word = (active && sub < 3) ? __ldg(w_row + blk * 3 + sub) : 0u;
            const uint32_t wlo  = __shfl_sync(0xFFFFFFFFu, word, shfl_base + wi0);
            const uint32_t whi  = __shfl_sync(0xFFFFFFFFu, word, shfl_base + wi1);
            const uint32_t bits12 = active ? __funnelshift_r(wlo, whi, sh) : 0u;
            const float w0 = __shfl_sync(0xFFFFFFFFu, lut3,  bits12       & 7u);
            const float w1 = __shfl_sync(0xFFFFFFFFu, lut3, (bits12 >> 3) & 7u);
            const float w2 = __shfl_sync(0xFFFFFFFFu, lut3, (bits12 >> 6) & 7u);
            const float w3 = __shfl_sync(0xFFFFFFFFu, lut3, (bits12 >> 9) & 7u);
            if (active) {
                const int k0 = (blk << 5) + (sub << 2);
#pragma unroll
                for (int b = 0; b < NB; ++b) {
                    if (b < nb_valid) {
                        const float4 v0 = *reinterpret_cast<const float4*>(s_x + b * x_stride + k0);
                        acc[b] = fmaf(w0, v0.x, acc[b]); acc[b] = fmaf(w1, v0.y, acc[b]);
                        acc[b] = fmaf(w2, v0.z, acc[b]); acc[b] = fmaf(w3, v0.w, acc[b]);
                    }
                }
            }
        }
    } else {
        const float lut4 = jangh_val<4>(lane & 15);
        const int n_words     = K >> 3;
        const int n_words_pad = (n_words + 31) & ~31;
        for (int wi = lane; wi < n_words_pad; wi += 32) {
            const bool valid = (wi < n_words);
            const uint32_t word = valid ? __ldg(w_row + wi) : 0u;
            const float w0 = __shfl_sync(0xFFFFFFFFu, lut4,  word        & 15u);
            const float w1 = __shfl_sync(0xFFFFFFFFu, lut4, (word >>  4) & 15u);
            const float w2 = __shfl_sync(0xFFFFFFFFu, lut4, (word >>  8) & 15u);
            const float w3 = __shfl_sync(0xFFFFFFFFu, lut4, (word >> 12) & 15u);
            const float w4 = __shfl_sync(0xFFFFFFFFu, lut4, (word >> 16) & 15u);
            const float w5 = __shfl_sync(0xFFFFFFFFu, lut4, (word >> 20) & 15u);
            const float w6 = __shfl_sync(0xFFFFFFFFu, lut4, (word >> 24) & 15u);
            const float w7 = __shfl_sync(0xFFFFFFFFu, lut4, (word >> 28) & 15u);
            if (valid) {
                const int k0 = wi << 3;
#pragma unroll
                for (int b = 0; b < NB; ++b) {
                    if (b < nb_valid) {
                        const float4 v0 = *reinterpret_cast<const float4*>(s_x + b * x_stride + k0);
                        const float4 v1 = *reinterpret_cast<const float4*>(s_x + b * x_stride + k0 + 4);
                        acc[b] = fmaf(w0, v0.x, acc[b]); acc[b] = fmaf(w1, v0.y, acc[b]);
                        acc[b] = fmaf(w2, v0.z, acc[b]); acc[b] = fmaf(w3, v0.w, acc[b]);
                        acc[b] = fmaf(w4, v1.x, acc[b]); acc[b] = fmaf(w5, v1.y, acc[b]);
                        acc[b] = fmaf(w6, v1.z, acc[b]); acc[b] = fmaf(w7, v1.w, acc[b]);
                    }
                }
            }
        }
    }
#pragma unroll
    for (int b = 0; b < NB; ++b) out[b] = __fmul_rn(warp_sum(acc[b]), row_scale);
}

// ============================================================================
// 2. HOISTED H128 / H32 INPUT PREP + M == 1 ULTRA-FAST 32-ROW/CTA DECODE!
//    Runs H128/H32 ONCE per active (token, expert) slot (8 CTAs for M=1, 40 for M=5)
//    instead of repeating 13,000+ times across every output-row CTA!
//    100% BITWISE IDENTICAL FP32 x_rot -> GUARANTEED diff(M5) == 0!
// ============================================================================
__global__ __launch_bounds__(256, 3)
void k_lmoe_prep_gu_jangt_f32(
    const __nv_bfloat16* __restrict__ x_in,
    const int32_t*       __restrict__ route_ids,
    const float*         __restrict__ g_su, const float* __restrict__ g_cs, const int32_t* __restrict__ g_ocol, int g_ocol_w,
    const float*         __restrict__ u_su, const float* __restrict__ u_cs, const int32_t* __restrict__ u_ocol, int u_ocol_w,
    float*               __restrict__ x_rot_g,
    float*               __restrict__ x_rot_u,
    int E, int M, int top_k, int total_pairs, bool g_per_pair, bool u_per_pair)
{
    const int p = blockIdx.x;
    const int tid = threadIdx.x;
    const bool do_g = g_per_pair ? (p < total_pairs) : (p < M);
    const bool do_u = u_per_pair ? (p < total_pairs) : (p < M);
    if (!do_g && !do_u) return;

    __shared__ alignas(16) float s_buf[kHidden]; // 16 KiB
    const float4* sb = reinterpret_cast<const float4*>(s_buf);

    if (do_g) {
        const int m = g_per_pair ? (p / top_k) : p;
        const int e = g_per_pair ? route_ids[p] : 0;
        if (!g_per_pair || (e >= 0 && e < E)) {
            const __nv_bfloat16* xr = x_in + static_cast<size_t>(m) * kHidden;
            const int32_t* goc = (g_per_pair && g_ocol_w > 0 && g_ocol) ? (g_ocol + static_cast<size_t>(e) * g_ocol_w) : nullptr;
            const float*   gcs = (g_per_pair && g_cs) ? (g_cs + static_cast<size_t>(e) * kHidden) : nullptr;
            cta_prep_jangt_x_smem(xr, g_su, gcs, goc, goc ? g_ocol_w : 0, kHidden, s_buf, tid, 256);
            __syncthreads();
            float4* dg = reinterpret_cast<float4*>(x_rot_g + static_cast<size_t>(p) * kHidden);
            for (int i = tid; i < (kHidden >> 2); i += 256) dg[i] = sb[i];
            __syncthreads();
        }
    }

    if (do_u) {
        const int m = u_per_pair ? (p / top_k) : p;
        const int e = u_per_pair ? route_ids[p] : 0;
        if (!u_per_pair || (e >= 0 && e < E)) {
            const __nv_bfloat16* xr = x_in + static_cast<size_t>(m) * kHidden;
            const int32_t* uoc = (u_per_pair && u_ocol_w > 0 && u_ocol) ? (u_ocol + static_cast<size_t>(e) * u_ocol_w) : nullptr;
            const float*   ucs = (u_per_pair && u_cs) ? (u_cs + static_cast<size_t>(e) * kHidden) : nullptr;
            cta_prep_jangt_x_smem(xr, u_su, ucs, uoc, uoc ? u_ocol_w : 0, kHidden, s_buf, tid, 256);
            __syncthreads();
            float4* du = reinterpret_cast<float4*>(x_rot_u + static_cast<size_t>(p) * kHidden);
            for (int i = tid; i < (kHidden >> 2); i += 256) du[i] = sb[i];
        }
    }
}

__global__ __launch_bounds__(256, 4)
void k_lmoe_prep_down_jangt_f32(
    const __nv_bfloat16* __restrict__ mid_in,
    const int32_t*       __restrict__ route_ids,
    const float*         __restrict__ d_su, const float* __restrict__ d_cs, const int32_t* __restrict__ d_ocol, int d_ocol_w,
    float*               __restrict__ x_rot_d,
    int E, int inter_loc, int total_pairs)
{
    const int p = blockIdx.x;
    if (p >= total_pairs) return;
    const int tid = threadIdx.x;
    const int e   = route_ids[p];
    if (e < 0 || e >= E) return;

    __shared__ alignas(16) float s_buf[kMoeInter]; // 5 KiB
    const __nv_bfloat16* mr = mid_in + static_cast<size_t>(p) * inter_loc;
    const int32_t* doc = (d_ocol_w > 0 && d_ocol) ? (d_ocol + static_cast<size_t>(e) * d_ocol_w) : nullptr;
    const float*   dcs = d_cs ? (d_cs + static_cast<size_t>(e) * inter_loc) : nullptr;
    cta_prep_jangt_x_smem(mr, d_su, dcs, doc, d_ocol_w, inter_loc, s_buf, tid, 256);
    __syncthreads();
    float4* dd = reinterpret_cast<float4*>(x_rot_d + static_cast<size_t>(p) * inter_loc);
    const float4* sb = reinterpret_cast<const float4*>(s_buf);
    for (int i = tid; i < (inter_loc >> 2); i += 256) dd[i] = sb[i];
}

__global__ __launch_bounds__(256, 3)
void k_lmoe_prep_jangh_f32(
    const __nv_bfloat16* __restrict__ x_in,
    float*               __restrict__ x_rot_out,
    int rows, int K)
{
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    __shared__ alignas(16) float s_buf[kHidden];
    cta_prep_jangh_x_smem(x_in + static_cast<size_t>(r) * K, K, s_buf, tid, 256);
    __syncthreads();
    float4* dst = reinterpret_cast<float4*>(x_rot_out + static_cast<size_t>(r) * K);
    const float4* sb = reinterpret_cast<const float4*>(s_buf);
    for (int i = tid; i < (K >> 2); i += 256) dst[i] = sb[i];
}

// Gate+Up+SwiGLU M == 1 (Balanced 48-SM Grid-Strided: 96 CTAs on TP=2, 160 CTAs on TP=1!)
template <int BX2>
__global__ __launch_bounds__(256, 4)
void k_lmoe_m1_gu_jangt(
    const __nv_bfloat16* __restrict__ x_in,
    const float*         __restrict__ x_rot_g,
    const float*         __restrict__ x_rot_u,
    const int32_t*       __restrict__ route_ids,
    const uint32_t*      __restrict__ g_packed, const float* __restrict__ g_scale,
    const int32_t*       __restrict__ g_ocol,   const __half* __restrict__ g_wout,
    int g_wpr, int g_ocol_w, JangtDeviceConsts g_jc,
    const uint32_t*      __restrict__ u_packed, const float* __restrict__ u_scale,
    const int32_t*       __restrict__ u_ocol,   const __half* __restrict__ u_wout,
    int u_wpr, int u_ocol_w, JangtDeviceConsts u_jc,
    __nv_bfloat16*       __restrict__ mid_out,
    int E, int inter_loc, int top_k, float swiglu_limit, bool g_per_pair, bool u_per_pair)
{
    __shared__ alignas(16) float s_x[kHidden]; // 16 KiB (reused for gate, then up!)
    __shared__ float s_gv[64];                 // 256 B (up to 8 rows/warp)

    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int j_stride = gridDim.x * 8;
    const int j0       = blockIdx.x * 8 + warp;
    const int k        = blockIdx.y;
    if (k >= top_k) return;

    const int e = route_ids[k];
    if (e < 0 || e >= E) {
        if (lane == 0) {
            for (int j = j0; j < inter_loc; j += j_stride) {
                mid_out[static_cast<size_t>(k) * inter_loc + j] = __float2bfloat16_rn(0.0f);
            }
        }
        return;
    }

    const int32_t* goc = (g_ocol_w > 0 && g_ocol) ? (g_ocol + static_cast<size_t>(e) * g_ocol_w) : nullptr;
    const int32_t* uoc = (u_ocol_w > 0 && u_ocol) ? (u_ocol + static_cast<size_t>(e) * u_ocol_w) : nullptr;
    const __nv_bfloat16* xptrs[1] = {x_in};

    // Pass 1: Gate (load pre-rotated x_rot_g via 128-bit L2 burst)
    const float4* sg = reinterpret_cast<const float4*>(x_rot_g + static_cast<size_t>(g_per_pair ? k : 0) * kHidden);
    float4* sx4      = reinterpret_cast<float4*>(s_x);
    for (int i = tid; i < (kHidden >> 2); i += 256) sx4[i] = sg[i];
    __syncthreads();

    int r = 0;
#pragma unroll 1
    for (int j = j0; j < inter_loc; j += j_stride, ++r) {
        const size_t row = static_cast<size_t>(e) * inter_loc + j;
        float gv[1];
        warp_dot_jangt_row_nb<BX2, 1>(
            g_packed + row * g_wpr, g_wpr, g_scale[row], xptrs, goc,
            (g_ocol_w > 0 && g_wout) ? (g_wout + row * g_ocol_w) : nullptr,
            g_ocol_w, s_x, kHidden, 1, kHidden, g_jc, lane, gv);
        if (lane == 0) s_gv[r * 8 + warp] = gv[0];
    }
    __syncthreads();

    // Pass 2: Up + SwiGLU (reuse the SAME 16 KiB s_x!)
    const float4* su = reinterpret_cast<const float4*>(x_rot_u + static_cast<size_t>(u_per_pair ? k : 0) * kHidden);
    for (int i = tid; i < (kHidden >> 2); i += 256) sx4[i] = su[i];
    __syncthreads();

    r = 0;
#pragma unroll 1
    for (int j = j0; j < inter_loc; j += j_stride, ++r) {
        const size_t row = static_cast<size_t>(e) * inter_loc + j;
        float uv[1];
        warp_dot_jangt_row_nb<BX2, 1>(
            u_packed + row * u_wpr, u_wpr, u_scale[row], xptrs, uoc,
            (u_ocol_w > 0 && u_wout) ? (u_wout + row * u_ocol_w) : nullptr,
            u_ocol_w, s_x, kHidden, 1, kHidden, u_jc, lane, uv);
        if (lane == 0) {
            mid_out[static_cast<size_t>(k) * inter_loc + j] =
                __float2bfloat16_rn(bailing_swiglu_f32(s_gv[r * 8 + warp], uv[0], swiglu_limit));
        }
    }
}

template <int GBITS, int UBITS>
__global__ __launch_bounds__(256, 4)
void k_lmoe_m1_gu_jangh(
    const float*         __restrict__ x_rot,
    const int32_t*       __restrict__ route_ids,
    const uint32_t*      __restrict__ g_packed, const __half* __restrict__ g_sc,
    const uint32_t*      __restrict__ u_packed, const __half* __restrict__ u_sc,
    __nv_bfloat16*       __restrict__ mid_out,
    int E, int inter_loc, int top_k, float swiglu_limit)
{
    __shared__ alignas(16) float s_x[kHidden]; // 16 KiB
    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int j_stride = gridDim.x * 8;
    const int j0       = blockIdx.x * 8 + warp;
    const int k        = blockIdx.y;
    if (k >= top_k) return;

    const float4* sr = reinterpret_cast<const float4*>(x_rot);
    float4* sx4      = reinterpret_cast<float4*>(s_x);
    for (int i = tid; i < (kHidden >> 2); i += 256) sx4[i] = sr[i];
    __syncthreads();

    const int e = route_ids[k];
    if (e < 0 || e >= E) {
        if (lane == 0) {
            for (int j = j0; j < inter_loc; j += j_stride) {
                mid_out[static_cast<size_t>(k) * inter_loc + j] = __float2bfloat16_rn(0.0f);
            }
        }
        return;
    }
    constexpr int gw = (kHidden >> 5) * GBITS;
    constexpr int uw = (kHidden >> 5) * UBITS;
#pragma unroll 1
    for (int j = j0; j < inter_loc; j += j_stride) {
        const size_t row = static_cast<size_t>(e) * inter_loc + j;
        float gv[1], uv[1];
        warp_dot_jangh_row_nb<GBITS, 1>(g_packed + row * gw, __half2float(__ldg(&g_sc[row])), s_x, kHidden, 1, kHidden, lane, gv);
        warp_dot_jangh_row_nb<UBITS, 1>(u_packed + row * uw, __half2float(__ldg(&u_sc[row])), s_x, kHidden, 1, kHidden, lane, uv);
        if (lane == 0) {
            mid_out[static_cast<size_t>(k) * inter_loc + j] = __float2bfloat16_rn(bailing_swiglu_f32(gv[0], uv[0], swiglu_limit));
        }
    }
}

// Down M == 1 (EXACT 1-wave 96 CTAs = 2 CTAs/SM on 48 SMs, 0 tail waste, 1 SMEM fill!)
template <int BX2>
__global__ __launch_bounds__(256, 2)
void k_lmoe_m1_down_jangt(
    const __nv_bfloat16* __restrict__ mid_in,
    const float*         __restrict__ x_rot_d,
    const int32_t*       __restrict__ route_ids,
    const float*         __restrict__ route_w,
    const uint32_t*      __restrict__ d_packed, const float* __restrict__ d_scale,
    const int32_t*       __restrict__ d_ocol,   const __half* __restrict__ d_wout,
    int d_wpr, int d_ocol_w, JangtDeviceConsts d_jc,
    __nv_bfloat16*       __restrict__ out_bf16,
    int E, int inter_loc, int top_k)
{
    __shared__ alignas(16) float s_x[kTopK * kMoeInter]; // 40 KiB max (20 KiB on TP=2)
    __shared__ int32_t s_e[kTopK];
    __shared__ float   s_rw[kTopK];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid < top_k) { s_e[tid] = route_ids[tid]; s_rw[tid] = route_w[tid]; }
    const int tot_f4 = (top_k * inter_loc) >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(x_rot_d);
    float4* dst4       = reinterpret_cast<float4*>(s_x);
    for (int i = tid; i < tot_f4; i += 256) dst4[i] = src4[i];
    __syncthreads();

    const int w_stride = gridDim.x * 8;
#pragma unroll 1
    for (int d = blockIdx.x * 8 + warp; d < kHidden; d += w_stride) {
        float tot = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const int e = s_e[k];
            if (e >= 0 && e < E) {
                const __nv_bfloat16* mk = mid_in + static_cast<size_t>(k) * inter_loc;
                const int32_t* doc = (d_ocol_w > 0 && d_ocol) ? (d_ocol + static_cast<size_t>(e) * d_ocol_w) : nullptr;
                const size_t row = static_cast<size_t>(e) * kHidden + d;
                const __nv_bfloat16* xptrs[1] = {mk};
                float val[1];
                warp_dot_jangt_row_nb<BX2, 1>(
                    d_packed + row * d_wpr, d_wpr, d_scale[row], xptrs, doc,
                    (d_ocol_w > 0 && d_wout) ? (d_wout + row * d_ocol_w) : nullptr,
                    d_ocol_w, s_x + k * inter_loc, inter_loc, 1, inter_loc, d_jc, lane, val);
                if (lane == 0) tot = __fadd_rn(tot, __fmul_rn(val[0], s_rw[k]));
            }
        }
        if (lane == 0) out_bf16[d] = __float2bfloat16_rn(tot);
    }
}

template <int BITS>
__global__ __launch_bounds__(256, 2)
void k_lmoe_m1_down_jangh(
    const float*         __restrict__ x_rot_d,
    const int32_t*       __restrict__ route_ids,
    const float*         __restrict__ route_w,
    const uint32_t*      __restrict__ d_packed, const __half* __restrict__ d_sc,
    __nv_bfloat16*       __restrict__ out_bf16,
    int E, int inter_loc, int top_k)
{
    __shared__ alignas(16) float s_x[kTopK * kMoeInter];
    __shared__ int32_t s_e[kTopK];
    __shared__ float   s_rw[kTopK];

    const int tid      = threadIdx.x;
    const int warp     = tid >> 5;
    const int lane     = tid & 31;
    const int w_stride = gridDim.x * 8;
    const int words    = (inter_loc >> 5) * BITS;

    if (tid < top_k) { s_e[tid] = route_ids[tid]; s_rw[tid] = route_w[tid]; }
    const int tot_f4 = (top_k * inter_loc) >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(x_rot_d);
    float4* dst4       = reinterpret_cast<float4*>(s_x);
    for (int i = tid; i < tot_f4; i += 256) dst4[i] = src4[i];
    __syncthreads();

#pragma unroll 1
    for (int d = blockIdx.x * 8 + warp; d < kHidden; d += w_stride) {
        float tot = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const int e = s_e[k];
            if (e >= 0 && e < E) {
                const size_t row = static_cast<size_t>(e) * kHidden + d;
                float val[1];
                warp_dot_jangh_row_nb<BITS, 1>(d_packed + row * words, __half2float(__ldg(&d_sc[row])), s_x + k * inter_loc, inter_loc, 1, inter_loc, lane, val);
                if (lane == 0) tot = __fadd_rn(tot, __fmul_rn(val[0], s_rw[k]));
            }
        }
        if (lane == 0) out_bf16[d] = __float2bfloat16_rn(tot);
    }
}

// ============================================================================
// 3. M == 2..16 WEIGHT-REUSING EXACT GROUPED VERIFY (100% BITWISE 0-ULP == M == 1!)
//    NB=2 weight reuse in JANGT Gate+Up (32.5 KiB SMEM = 3 CTAs/SM!) -> halves DRAM on collisions!
// ============================================================================
template <int BX2>
__global__ __launch_bounds__(256, 3)
void k_lmoe_grp_gu_jangt(
    const __nv_bfloat16* __restrict__ x_in,
    const float*         __restrict__ x_rot_g,
    const float*         __restrict__ x_rot_u,
    const int32_t*       __restrict__ exp_counts,
    const int32_t*       __restrict__ exp_offsets,
    const int32_t*       __restrict__ sorted_pairs,
    const int32_t*       __restrict__ active_exps,
    const int32_t*       __restrict__ num_active,
    const uint32_t*      __restrict__ g_packed, const float* __restrict__ g_scale,
    const int32_t*       __restrict__ g_ocol,   const __half* __restrict__ g_wout,
    int g_wpr, int g_ocol_w, JangtDeviceConsts g_jc,
    const uint32_t*      __restrict__ u_packed, const float* __restrict__ u_scale,
    const int32_t*       __restrict__ u_ocol,   const __half* __restrict__ u_wout,
    int u_wpr, int u_ocol_w, JangtDeviceConsts u_jc,
    __nv_bfloat16*       __restrict__ mid_out,
    int inter_loc, int top_k, float swiglu_limit, bool g_per_pair, bool u_per_pair)
{
    const int act_idx = blockIdx.y;
    if (act_idx >= *num_active) return;
    const int e    = active_exps[act_idx];
    const int cnt  = exp_counts[e];
    const int off0 = exp_offsets[e];

    const int tid    = threadIdx.x;
    const int warp   = tid >> 5;
    const int lane   = tid & 31;
    const int j_base = blockIdx.x * 64 + warp;

    __shared__ alignas(16) float s_x[2 * kHidden]; // 32 KiB -> 3 CTAs/SM!
    __shared__ float   s_gv[2 * 64];               // 512 B
    __shared__ int32_t s_p[2];
    __shared__ int32_t s_tok[2];

    const int32_t* goc = (g_ocol_w > 0 && g_ocol) ? (g_ocol + static_cast<size_t>(e) * g_ocol_w) : nullptr;
    const int32_t* uoc = (u_ocol_w > 0 && u_ocol) ? (u_ocol + static_cast<size_t>(e) * u_ocol_w) : nullptr;

    for (int ci0 = 0; ci0 < cnt; ci0 += 2) {
        const int nb = (cnt - ci0 < 2) ? (cnt - ci0) : 2;
        if (tid < 2) {
            const int p = (tid < nb) ? sorted_pairs[off0 + ci0 + tid] : -1;
            s_p[tid]   = p;
            s_tok[tid] = (p >= 0) ? (p / top_k) : 0;
        }
        __syncthreads();

        // Pass 1: Gate (load 1 or 2 pre-rotated tokens into s_x)
        for (int b = 0; b < nb; ++b) {
            const int xrg = g_per_pair ? s_p[b] : s_tok[b];
            const float4* sg = reinterpret_cast<const float4*>(x_rot_g + static_cast<size_t>(xrg) * kHidden);
            float4* sx4      = reinterpret_cast<float4*>(s_x + b * kHidden);
            for (int i = tid; i < (kHidden >> 2); i += 256) sx4[i] = sg[i];
        }
        __syncthreads();

        if (nb == 1) {
            const __nv_bfloat16* xptrs[1] = {x_in + static_cast<size_t>(s_tok[0]) * kHidden};
#pragma unroll 1
            for (int r = 0; r < 8; ++r) {
                const int j = j_base + r * 8;
                if (j >= inter_loc) continue;
                const size_t row = static_cast<size_t>(e) * inter_loc + j;
                float gv[1];
                warp_dot_jangt_row_nb<BX2, 1>(g_packed + row * g_wpr, g_wpr, g_scale[row], xptrs, goc,
                    (g_ocol_w > 0 && g_wout) ? (g_wout + row * g_ocol_w) : nullptr,
                    g_ocol_w, s_x, kHidden, 1, kHidden, g_jc, lane, gv);
                if (lane == 0) s_gv[r * 8 + warp] = gv[0];
            }
            __syncthreads();

            // Pass 2: Up + SwiGLU
            const int xru = u_per_pair ? s_p[0] : s_tok[0];
            const float4* su = reinterpret_cast<const float4*>(x_rot_u + static_cast<size_t>(xru) * kHidden);
            float4* sx4 = reinterpret_cast<float4*>(s_x);
            for (int i = tid; i < (kHidden >> 2); i += 256) sx4[i] = su[i];
            __syncthreads();

            const size_t dst0 = static_cast<size_t>(s_p[0]) * inter_loc;
#pragma unroll 1
            for (int r = 0; r < 8; ++r) {
                const int j = j_base + r * 8;
                if (j >= inter_loc) continue;
                const size_t row = static_cast<size_t>(e) * inter_loc + j;
                float uv[1];
                warp_dot_jangt_row_nb<BX2, 1>(u_packed + row * u_wpr, u_wpr, u_scale[row], xptrs, uoc,
                    (u_ocol_w > 0 && u_wout) ? (u_wout + row * u_ocol_w) : nullptr,
                    u_ocol_w, s_x, kHidden, 1, kHidden, u_jc, lane, uv);
                if (lane == 0) {
                    mid_out[dst0 + j] = __float2bfloat16_rn(bailing_swiglu_f32(s_gv[r * 8 + warp], uv[0], swiglu_limit));
                }
            }
        } else {
            const __nv_bfloat16* xptrs[2] = {
                x_in + static_cast<size_t>(s_tok[0]) * kHidden,
                x_in + static_cast<size_t>(s_tok[1]) * kHidden
            };
#pragma unroll 1
            for (int r = 0; r < 8; ++r) {
                const int j = j_base + r * 8;
                if (j >= inter_loc) continue;
                const size_t row = static_cast<size_t>(e) * inter_loc + j;
                float gv[2];
                warp_dot_jangt_row_nb<BX2, 2>(g_packed + row * g_wpr, g_wpr, g_scale[row], xptrs, goc,
                    (g_ocol_w > 0 && g_wout) ? (g_wout + row * g_ocol_w) : nullptr,
                    g_ocol_w, s_x, kHidden, 2, kHidden, g_jc, lane, gv);
                if (lane == 0) {
                    s_gv[0 * 64 + r * 8 + warp] = gv[0];
                    s_gv[1 * 64 + r * 8 + warp] = gv[1];
                }
            }
            __syncthreads();

            for (int b = 0; b < 2; ++b) {
                const int xru = u_per_pair ? s_p[b] : s_tok[b];
                const float4* su = reinterpret_cast<const float4*>(x_rot_u + static_cast<size_t>(xru) * kHidden);
                float4* sx4      = reinterpret_cast<float4*>(s_x + b * kHidden);
                for (int i = tid; i < (kHidden >> 2); i += 256) sx4[i] = su[i];
            }
            __syncthreads();

            const size_t dst0 = static_cast<size_t>(s_p[0]) * inter_loc;
            const size_t dst1 = static_cast<size_t>(s_p[1]) * inter_loc;
#pragma unroll 1
            for (int r = 0; r < 8; ++r) {
                const int j = j_base + r * 8;
                if (j >= inter_loc) continue;
                const size_t row = static_cast<size_t>(e) * inter_loc + j;
                float uv[2];
                warp_dot_jangt_row_nb<BX2, 2>(u_packed + row * u_wpr, u_wpr, u_scale[row], xptrs, uoc,
                    (u_ocol_w > 0 && u_wout) ? (u_wout + row * u_ocol_w) : nullptr,
                    u_ocol_w, s_x, kHidden, 2, kHidden, u_jc, lane, uv);
                if (lane == 0) {
                    mid_out[dst0 + j] = __float2bfloat16_rn(bailing_swiglu_f32(s_gv[0 * 64 + r * 8 + warp], uv[0], swiglu_limit));
                    mid_out[dst1 + j] = __float2bfloat16_rn(bailing_swiglu_f32(s_gv[1 * 64 + r * 8 + warp], uv[1], swiglu_limit));
                }
            }
        }
        __syncthreads();
    }
}

template <int GBITS, int UBITS>
__global__ __launch_bounds__(256, 2)
void k_lmoe_grp_gu_jangh(
    const float*         __restrict__ x_rot,
    const int32_t*       __restrict__ exp_counts,
    const int32_t*       __restrict__ exp_offsets,
    const int32_t*       __restrict__ sorted_pairs,
    const int32_t*       __restrict__ active_exps,
    const int32_t*       __restrict__ num_active,
    const uint32_t*      __restrict__ g_packed, const __half* __restrict__ g_sc,
    const uint32_t*      __restrict__ u_packed, const __half* __restrict__ u_sc,
    __nv_bfloat16*       __restrict__ mid_out,
    int inter_loc, int top_k, float swiglu_limit)
{
    const int act_idx = blockIdx.y;
    if (act_idx >= *num_active) return;
    const int e    = active_exps[act_idx];
    const int cnt  = exp_counts[e];
    const int off0 = exp_offsets[e];
    const int tid  = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int j_base = blockIdx.x * 32 + warp;

    __shared__ alignas(16) float s_x[2 * kHidden]; // 32 KiB
    __shared__ int32_t s_p[2];
    constexpr int gw = (kHidden >> 5) * GBITS;
    constexpr int uw = (kHidden >> 5) * UBITS;

    for (int ci0 = 0; ci0 < cnt; ci0 += 2) {
        const int nb = (cnt - ci0 < 2) ? (cnt - ci0) : 2;
        if (tid < 2) s_p[tid] = (tid < nb) ? sorted_pairs[off0 + ci0 + tid] : -1;
        __syncthreads();
        for (int b = 0; b < nb; ++b) {
            const float4* src = reinterpret_cast<const float4*>(x_rot + static_cast<size_t>(s_p[b] / top_k) * kHidden);
            float4*       dst = reinterpret_cast<float4*>(s_x + b * kHidden);
            for (int i = tid; i < (kHidden >> 2); i += 256) dst[i] = src[i];
        }
        __syncthreads();
        if (nb == 1) {
            const size_t dst0 = static_cast<size_t>(s_p[0]) * inter_loc;
#pragma unroll 1
            for (int r = 0; r < 4; ++r) {
                const int j = j_base + r * 8;
                if (j >= inter_loc) continue;
                const size_t row = static_cast<size_t>(e) * inter_loc + j;
                float gv[1], uv[1];
                warp_dot_jangh_row_nb<GBITS, 1>(g_packed + row * gw, __half2float(__ldg(&g_sc[row])), s_x, kHidden, 1, kHidden, lane, gv);
                warp_dot_jangh_row_nb<UBITS, 1>(u_packed + row * uw, __half2float(__ldg(&u_sc[row])), s_x, kHidden, 1, kHidden, lane, uv);
                if (lane == 0) mid_out[dst0 + j] = __float2bfloat16_rn(bailing_swiglu_f32(gv[0], uv[0], swiglu_limit));
            }
        } else {
            const size_t dst0 = static_cast<size_t>(s_p[0]) * inter_loc;
            const size_t dst1 = static_cast<size_t>(s_p[1]) * inter_loc;
#pragma unroll 1
            for (int r = 0; r < 4; ++r) {
                const int j = j_base + r * 8;
                if (j >= inter_loc) continue;
                const size_t row = static_cast<size_t>(e) * inter_loc + j;
                float gv[2], uv[2];
                warp_dot_jangh_row_nb<GBITS, 2>(g_packed + row * gw, __half2float(__ldg(&g_sc[row])), s_x, kHidden, 2, kHidden, lane, gv);
                warp_dot_jangh_row_nb<UBITS, 2>(u_packed + row * uw, __half2float(__ldg(&u_sc[row])), s_x, kHidden, 2, kHidden, lane, uv);
                if (lane == 0) {
                    mid_out[dst0 + j] = __float2bfloat16_rn(bailing_swiglu_f32(gv[0], uv[0], swiglu_limit));
                    mid_out[dst1 + j] = __float2bfloat16_rn(bailing_swiglu_f32(gv[1], uv[1], swiglu_limit));
                }
            }
        }
        __syncthreads();
    }
}

template <int BX2>
__global__ __launch_bounds__(256, 2)
void k_lmoe_grp_down_jangt(
    const __nv_bfloat16* __restrict__ mid_in,
    const float*         __restrict__ x_rot_d,
    const float*         __restrict__ route_w,
    const int32_t*       __restrict__ exp_counts,
    const int32_t*       __restrict__ exp_offsets,
    const int32_t*       __restrict__ sorted_pairs,
    const int32_t*       __restrict__ active_exps,
    const int32_t*       __restrict__ num_active,
    const uint32_t*      __restrict__ d_packed, const float* __restrict__ d_scale,
    const int32_t*       __restrict__ d_ocol,   const __half* __restrict__ d_wout,
    int d_wpr, int d_ocol_w, JangtDeviceConsts d_jc,
    float*               __restrict__ pair_out,
    int inter_loc)
{
    const int act_idx = blockIdx.y;
    if (act_idx >= *num_active) return;
    const int e    = active_exps[act_idx];
    const int cnt  = exp_counts[e];
    const int off0 = exp_offsets[e];
    const int tid  = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int d_base = blockIdx.x * 128 + warp;

    __shared__ alignas(16) float s_x[4 * kMoeInter]; // 20 KiB
    __shared__ int32_t s_p[4];
    __shared__ float   s_rw[4];

    const int32_t* doc = (d_ocol_w > 0 && d_ocol) ? (d_ocol + static_cast<size_t>(e) * d_ocol_w) : nullptr;

    for (int ci0 = 0; ci0 < cnt; ci0 += 4) {
        const int nb = (cnt - ci0 < 4) ? (cnt - ci0) : 4;
        if (tid < 4) {
            const int p = (tid < nb) ? sorted_pairs[off0 + ci0 + tid] : -1;
            s_p[tid]  = p;
            s_rw[tid] = (p >= 0) ? route_w[p] : 0.0f;
        }
        __syncthreads();
        for (int b = 0; b < nb; ++b) {
            const float4* src = reinterpret_cast<const float4*>(x_rot_d + static_cast<size_t>(s_p[b]) * inter_loc);
            float4*       dst = reinterpret_cast<float4*>(s_x + b * inter_loc);
            for (int i = tid; i < (inter_loc >> 2); i += 256) dst[i] = src[i];
        }
        __syncthreads();

        if (nb == 1) {
            const __nv_bfloat16* xptrs[1] = {mid_in + static_cast<size_t>(s_p[0]) * inter_loc};
            const size_t dst0 = static_cast<size_t>(s_p[0]) * kHidden;
            const float rw0 = s_rw[0];
#pragma unroll 1
            for (int r = 0; r < 16; ++r) {
                const int d = d_base + r * 8;
                if (d >= kHidden) continue;
                const size_t row = static_cast<size_t>(e) * kHidden + d;
                float val[1];
                warp_dot_jangt_row_nb<BX2, 1>(d_packed + row * d_wpr, d_wpr, d_scale[row], xptrs, doc,
                    (d_ocol_w > 0 && d_wout) ? (d_wout + row * d_ocol_w) : nullptr,
                    d_ocol_w, s_x, inter_loc, 1, inter_loc, d_jc, lane, val);
                if (lane == 0) pair_out[dst0 + d] = __fmul_rn(val[0], rw0);
            }
        } else if (nb == 2) {
            const __nv_bfloat16* xptrs[2] = {
                mid_in + static_cast<size_t>(s_p[0]) * inter_loc,
                mid_in + static_cast<size_t>(s_p[1]) * inter_loc
            };
            const size_t dst0 = static_cast<size_t>(s_p[0]) * kHidden;
            const size_t dst1 = static_cast<size_t>(s_p[1]) * kHidden;
            const float rw0 = s_rw[0], rw1 = s_rw[1];
#pragma unroll 1
            for (int r = 0; r < 16; ++r) {
                const int d = d_base + r * 8;
                if (d >= kHidden) continue;
                const size_t row = static_cast<size_t>(e) * kHidden + d;
                float val[2];
                warp_dot_jangt_row_nb<BX2, 2>(d_packed + row * d_wpr, d_wpr, d_scale[row], xptrs, doc,
                    (d_ocol_w > 0 && d_wout) ? (d_wout + row * d_ocol_w) : nullptr,
                    d_ocol_w, s_x, inter_loc, 2, inter_loc, d_jc, lane, val);
                if (lane == 0) {
                    pair_out[dst0 + d] = __fmul_rn(val[0], rw0);
                    pair_out[dst1 + d] = __fmul_rn(val[1], rw1);
                }
            }
        } else {
            const __nv_bfloat16* xptrs[4] = {
                mid_in + static_cast<size_t>(s_p[0]) * inter_loc,
                mid_in + static_cast<size_t>(s_p[1]) * inter_loc,
                (nb > 2) ? (mid_in + static_cast<size_t>(s_p[2]) * inter_loc) : mid_in,
                (nb > 3) ? (mid_in + static_cast<size_t>(s_p[3]) * inter_loc) : mid_in
            };
#pragma unroll 1
            for (int r = 0; r < 16; ++r) {
                const int d = d_base + r * 8;
                if (d >= kHidden) continue;
                const size_t row = static_cast<size_t>(e) * kHidden + d;
                float val[4];
                warp_dot_jangt_row_nb<BX2, 4>(d_packed + row * d_wpr, d_wpr, d_scale[row], xptrs, doc,
                    (d_ocol_w > 0 && d_wout) ? (d_wout + row * d_ocol_w) : nullptr,
                    d_ocol_w, s_x, inter_loc, nb, inter_loc, d_jc, lane, val);
                if (lane == 0) {
                    for (int b = 0; b < nb; ++b)
                        pair_out[static_cast<size_t>(s_p[b]) * kHidden + d] = __fmul_rn(val[b], s_rw[b]);
                }
            }
        }
        __syncthreads();
    }
}

template <int BITS>
__global__ __launch_bounds__(256, 2)
void k_lmoe_grp_down_jangh(
    const float*         __restrict__ x_rot_d,
    const float*         __restrict__ route_w,
    const int32_t*       __restrict__ exp_counts,
    const int32_t*       __restrict__ exp_offsets,
    const int32_t*       __restrict__ sorted_pairs,
    const int32_t*       __restrict__ active_exps,
    const int32_t*       __restrict__ num_active,
    const uint32_t*      __restrict__ d_packed, const __half* __restrict__ d_sc,
    float*               __restrict__ pair_out,
    int inter_loc)
{
    const int act_idx = blockIdx.y;
    if (act_idx >= *num_active) return;
    const int e    = active_exps[act_idx];
    const int cnt  = exp_counts[e];
    const int off0 = exp_offsets[e];
    const int tid  = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int d_base = blockIdx.x * 128 + warp;
    const int words  = (inter_loc >> 5) * BITS;

    __shared__ alignas(16) float s_x[4 * kMoeInter];
    __shared__ int32_t s_p[4];
    __shared__ float   s_rw[4];

    for (int ci0 = 0; ci0 < cnt; ci0 += 4) {
        const int nb = (cnt - ci0 < 4) ? (cnt - ci0) : 4;
        if (tid < 4) {
            const int p = (tid < nb) ? sorted_pairs[off0 + ci0 + tid] : -1;
            s_p[tid]  = p;
            s_rw[tid] = (p >= 0) ? route_w[p] : 0.0f;
        }
        __syncthreads();
        for (int b = 0; b < nb; ++b) {
            const float4* src = reinterpret_cast<const float4*>(x_rot_d + static_cast<size_t>(s_p[b]) * inter_loc);
            float4*       dst = reinterpret_cast<float4*>(s_x + b * inter_loc);
            for (int i = tid; i < (inter_loc >> 2); i += 256) dst[i] = src[i];
        }
        __syncthreads();
        if (nb == 1) {
            const size_t dst0 = static_cast<size_t>(s_p[0]) * kHidden;
            const float rw0 = s_rw[0];
#pragma unroll 1
            for (int r = 0; r < 16; ++r) {
                const int d = d_base + r * 8;
                if (d >= kHidden) continue;
                const size_t row = static_cast<size_t>(e) * kHidden + d;
                float val[1];
                warp_dot_jangh_row_nb<BITS, 1>(d_packed + row * words, __half2float(__ldg(&d_sc[row])), s_x, inter_loc, 1, inter_loc, lane, val);
                if (lane == 0) pair_out[dst0 + d] = __fmul_rn(val[0], rw0);
            }
        } else {
#pragma unroll 1
            for (int r = 0; r < 16; ++r) {
                const int d = d_base + r * 8;
                if (d >= kHidden) continue;
                const size_t row = static_cast<size_t>(e) * kHidden + d;
                float val[4];
                warp_dot_jangh_row_nb<BITS, 4>(d_packed + row * words, __half2float(__ldg(&d_sc[row])), s_x, inter_loc, nb, inter_loc, lane, val);
                if (lane == 0) {
                    for (int b = 0; b < nb; ++b)
                        pair_out[static_cast<size_t>(s_p[b]) * kHidden + d] = __fmul_rn(val[b], s_rw[b]);
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 4. M > 16 EXTREME BLACKWELL FP8 TENSOR CORE PREFILL (BM=64, BN=64, 8 WARPS!)
//    mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 + work-stealing CTAs!
// ============================================================================

// Bit-exact precomputed E4M3x2 LUT initializer (5 JANGT rates x 4096 12-bit states = 40 KiB total!)
__global__ __launch_bounds__(256)
void k_init_jangt_fp8_luts(uint16_t* __restrict__ lut_all,
                           JangtDeviceConsts c0, JangtDeviceConsts c1, JangtDeviceConsts c2,
                           JangtDeviceConsts c3, JangtDeviceConsts c4)
{
    const int st = blockIdx.x * 256 + threadIdx.x;
    if (st >= 4096) return;
    lut_all[0 * 4096 + st] = static_cast<uint16_t>(jangt_decode_pair_e4m3x2(static_cast<uint32_t>(st), c0));
    lut_all[1 * 4096 + st] = static_cast<uint16_t>(jangt_decode_pair_e4m3x2(static_cast<uint32_t>(st), c1));
    lut_all[2 * 4096 + st] = static_cast<uint16_t>(jangt_decode_pair_e4m3x2(static_cast<uint32_t>(st), c2));
    lut_all[3 * 4096 + st] = static_cast<uint16_t>(jangt_decode_pair_e4m3x2(static_cast<uint32_t>(st), c3));
    lut_all[4 * 4096 + st] = static_cast<uint16_t>(jangt_decode_pair_e4m3x2(static_cast<uint32_t>(st), c4));
}

// Prep M tokens OR sorted total_pairs for JANGT prefill -> FP8 E4M3 + scale
// Templated on NTHR (256 for K=4096/1280, 160 = 5 warps = 100% warp efficiency for K=640!)
template <int NTHR, int SMAX_K>
__global__ __launch_bounds__(NTHR, 4)
void k_lmoe_pf_prep_jangt_fp8(
    const __nv_bfloat16* __restrict__ x_in,
    const int32_t*       __restrict__ route_ids,    // [total_pairs]
    const int32_t*       __restrict__ sorted_pairs, // optional [total_pairs]
    const float*         __restrict__ su,
    const float*         __restrict__ cs,           // nullable [E, K]
    const int32_t*       __restrict__ ocol,         // nullable [E, ocol_w]
    uint8_t*             __restrict__ out_fp8,      // [rows, K]
    float*               __restrict__ out_sc,       // [rows]
    int rows, int K, int top_k, int ocol_w, bool per_pair, bool x_is_sorted)
{
    constexpr int NW = NTHR >> 5;
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int p     = (per_pair && sorted_pairs) ? sorted_pairs[row] : row;
    const int x_row = per_pair ? (x_is_sorted ? row : (p / top_k)) : row;
    const int e     = per_pair ? route_ids[p] : 0;

    __shared__ alignas(16) float s_buf[SMAX_K];
    __shared__ float s_wmax[NW];
    const int32_t* oc_e = (per_pair && ocol_w > 0 && ocol) ? (ocol + static_cast<size_t>(e) * ocol_w) : nullptr;
    const float*   cs_e = (per_pair && cs) ? (cs + static_cast<size_t>(e) * K) : nullptr;
    cta_prep_jangt_x_smem(x_in + static_cast<size_t>(x_row) * K, su, cs_e, oc_e, oc_e ? ocol_w : 0, K, s_buf, tid, NTHR);
    __syncthreads();

    float lmax = 0.0f;
    for (int i = tid; i < K; i += NTHR) lmax = fmaxf(lmax, fabsf(s_buf[i]));
    lmax = warp_max(lmax);
    if (lane == 0) s_wmax[warp] = lmax;
    __syncthreads();
    float gmax = (lane < NW) ? s_wmax[lane] : 0.0f;
    gmax = warp_max(gmax);
    if (tid == 0) s_wmax[0] = gmax;
    __syncthreads();
    gmax = s_wmax[0];

    const float sc  = (gmax > 1e-8f) ? (gmax * (1.0f / 448.0f)) : 1.0f;
    const float inv = (gmax > 1e-8f) ? (448.0f / gmax) : 0.0f;
    if (tid == 0) out_sc[row] = sc;
    uint32_t* dst4 = reinterpret_cast<uint32_t*>(out_fp8 + static_cast<size_t>(row) * K);
    const float4* src4 = reinterpret_cast<const float4*>(s_buf);
    for (int i = tid; i < (K >> 2); i += NTHR) {
        const float4 v = src4[i];
        const uint32_t lo = f32x2_to_e4m3x2_u16(v.x * inv, v.y * inv);
        const uint32_t hi = f32x2_to_e4m3x2_u16(v.z * inv, v.w * inv);
        dst4[i] = lo | (hi << 16);
    }
}

__global__ __launch_bounds__(256, 3)
void k_lmoe_pf_prep_jangh_fp8(
    const __nv_bfloat16* __restrict__ x_in,
    uint8_t*             __restrict__ out_fp8,
    float*               __restrict__ out_sc,
    int rows, int K)
{
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ alignas(16) float s_buf[kHidden];
    __shared__ float s_wmax[8];
    cta_prep_jangh_x_smem(x_in + static_cast<size_t>(row) * K, K, s_buf, tid, 256);
    __syncthreads();

    float lmax = 0.0f;
    for (int i = tid; i < K; i += 256) lmax = fmaxf(lmax, fabsf(s_buf[i]));
    lmax = warp_max(lmax);
    if (lane == 0) s_wmax[warp] = lmax;
    __syncthreads();
    float gmax = (lane < 8) ? s_wmax[lane] : 0.0f;
    gmax = warp_max(gmax);
    if (tid == 0) s_wmax[0] = gmax;
    __syncthreads();
    gmax = s_wmax[0];

    const float sc  = (gmax > 1e-8f) ? (gmax * (1.0f / 448.0f)) : 1.0f;
    const float inv = (gmax > 1e-8f) ? (448.0f / gmax) : 0.0f;
    if (tid == 0) out_sc[row] = sc;
    uint32_t* dst4 = reinterpret_cast<uint32_t*>(out_fp8 + static_cast<size_t>(row) * K);
    const float4* src4 = reinterpret_cast<const float4*>(s_buf);
    for (int i = tid; i < (K >> 2); i += 256) {
        const float4 v = src4[i];
        const uint32_t lo = f32x2_to_e4m3x2_u16(v.x * inv, v.y * inv);
        const uint32_t hi = f32x2_to_e4m3x2_u16(v.z * inv, v.w * inv);
        dst4[i] = lo | (hi << 16);
    }
}

// Fused Gate+Up FP8 prep when neither gate nor up has per-pair ocol/cs (59/63 JANGHT3.0 layers!)
// Reads x_in[row] ONCE from DRAM instead of twice!
__global__ __launch_bounds__(256, 3)
void k_lmoe_pf_prep_gu_jangt_fp8(
    const __nv_bfloat16* __restrict__ x_in,
    const float*         __restrict__ g_su,
    const float*         __restrict__ u_su,
    uint8_t*             __restrict__ out_fp8_g, float* __restrict__ out_sc_g,
    uint8_t*             __restrict__ out_fp8_u, float* __restrict__ out_sc_u,
    int rows, int K)
{
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    __shared__ alignas(16) float s_buf[kHidden]; // 16 KiB
    __shared__ float s_wmax[8];

    auto do_one = [&](const float* su, uint8_t* out_fp8, float* out_sc) {
        cta_prep_jangt_x_smem(x_in + static_cast<size_t>(row) * K, su, nullptr, nullptr, 0, K, s_buf, tid, 256);
        __syncthreads();
        float lmax = 0.0f;
        for (int i = tid; i < K; i += 256) lmax = fmaxf(lmax, fabsf(s_buf[i]));
        lmax = warp_max(lmax);
        if (lane == 0) s_wmax[warp] = lmax;
        __syncthreads();
        float gmax = (lane < 8) ? s_wmax[lane] : 0.0f;
        gmax = warp_max(gmax);
        if (tid == 0) s_wmax[0] = gmax;
        __syncthreads();
        gmax = s_wmax[0];
        const float sc  = (gmax > 1e-8f) ? (gmax * (1.0f / 448.0f)) : 1.0f;
        const float inv = (gmax > 1e-8f) ? (448.0f / gmax) : 0.0f;
        if (tid == 0) out_sc[row] = sc;
        uint32_t* dst4 = reinterpret_cast<uint32_t*>(out_fp8 + static_cast<size_t>(row) * K);
        const float4* src4 = reinterpret_cast<const float4*>(s_buf);
        for (int i = tid; i < (K >> 2); i += 256) {
            const float4 v = src4[i];
            const uint32_t lo = f32x2_to_e4m3x2_u16(v.x * inv, v.y * inv);
            const uint32_t hi = f32x2_to_e4m3x2_u16(v.z * inv, v.w * inv);
            dst4[i] = lo | (hi << 16);
        }
        __syncthreads();
    };
    do_one(g_su, out_fp8_g, out_sc_g);
    do_one(u_su, out_fp8_u, out_sc_u);
}

// 4-Register __byte_perm FP8 E4M3 LUT for JANGH 2b/3b/4b (0 cubic ALU, 0 SMEM bank conflicts, 0-ULP!)
template <int BITS>
struct JanghFp8RegLut {
    uint32_t l0, l1, l2, l3;
    __device__ __forceinline__ void init() {
        auto pack4 = [](int base) -> uint32_t {
            constexpr int mask = (1 << BITS) - 1;
            uint32_t v0 = f32_to_fp8_u8(jangh_val<BITS>((base + 0) & mask) * kFp8WScale);
            uint32_t v1 = f32_to_fp8_u8(jangh_val<BITS>((base + 1) & mask) * kFp8WScale);
            uint32_t v2 = f32_to_fp8_u8(jangh_val<BITS>((base + 2) & mask) * kFp8WScale);
            uint32_t v3 = f32_to_fp8_u8(jangh_val<BITS>((base + 3) & mask) * kFp8WScale);
            return v0 | (v1 << 8) | (v2 << 16) | (v3 << 24);
        };
        l0 = pack4(0);
        l1 = (BITS >= 3) ? pack4(4)  : 0u;
        l2 = (BITS >= 4) ? pack4(8)  : 0u;
        l3 = (BITS >= 4) ? pack4(12) : 0u;
    }
    __device__ __forceinline__ uint32_t lookup4(uint32_t q0, uint32_t q1, uint32_t q2, uint32_t q3) const {
        if constexpr (BITS == 2) {
            const uint32_t sel = q0 | (q1 << 4) | (q2 << 8) | (q3 << 12);
            return __byte_perm(l0, 0u, sel);
        } else if constexpr (BITS == 3) {
            const uint32_t sel = q0 | (q1 << 4) | (q2 << 8) | (q3 << 12);
            return __byte_perm(l0, l1, sel);
        } else {
            auto one = [&](uint32_t q) -> uint32_t {
                const uint32_t s = q & 7u;
                return ((q & 8u) ? __byte_perm(l2, l3, s) : __byte_perm(l0, l1, s)) & 0xFFu;
            };
            return one(q0) | (one(q1) << 8) | (one(q2) << 16) | (one(q3) << 24);
        }
    }
};

// Split DRAM-Fetch / Register-ALU Decode for JANGT (hides DRAM latency behind Tensor Core MMA!)
struct RawW3 { uint32_t w0, w1, w2; };

template <int RATE>
__device__ __forceinline__ RawW3 fetch_jangt_words(
    const uint32_t* __restrict__ w_packed,
    size_t row_idx, int wpr, int k0, int c16, bool valid_row,
    const JangtDeviceConsts& jc)
{
    RawW3 pw{0u, 0u, 0u};
    if (!valid_row) return pw;
    const uint32_t* wr = w_packed + row_idx * wpr;
    const int g0 = (k0 >> 3) + c16 * 2;
    if constexpr (RATE == 0) {
        const uint32_t bit0 = static_cast<uint32_t>(g0) * 8u;
        const uint32_t wi0 = bit0 >> 5, bo0 = bit0 & 31u;
        pw.w0 = __ldg(wr + wi0);
        pw.w1 = (bo0 != 0u && static_cast<int>(wi0 + 1u) < wpr) ? __ldg(wr + wi0 + 1u) : 0u;
    } else if constexpr (RATE == 1) {
        const uint32_t bit0 = static_cast<uint32_t>(g0) * 12u;
        const uint32_t wi0 = bit0 >> 5;
        pw.w0 = __ldg(wr + wi0);
        pw.w1 = (static_cast<int>(wi0 + 1u) < wpr) ? __ldg(wr + wi0 + 1u) : 0u;
    } else if constexpr (RATE == 2) {
        const uint32_t wi0 = static_cast<uint32_t>(g0) >> 1;
        pw.w0 = __ldg(wr + wi0);
        pw.w1 = (static_cast<int>(wi0 + 1u) < wpr) ? __ldg(wr + wi0 + 1u) : 0u;
    } else if constexpr (RATE == 3) {
        const uint32_t bit0 = static_cast<uint32_t>(g0) * 20u;
        const uint32_t wi0 = bit0 >> 5, bo0 = bit0 & 31u;
        pw.w0 = __ldg(wr + wi0);
        pw.w1 = (static_cast<int>(wi0 + 1u) < wpr) ? __ldg(wr + wi0 + 1u) : 0u;
        pw.w2 = (bo0 == 24u && static_cast<int>(wi0 + 2u) < wpr) ? __ldg(wr + wi0 + 2u) : 0u;
    } else if constexpr (RATE == 4) {
        const uint32_t bit0 = static_cast<uint32_t>(g0) * 24u;
        const uint32_t wi0 = bit0 >> 5, bo0 = bit0 & 31u;
        pw.w0 = __ldg(wr + wi0);
        pw.w1 = (static_cast<int>(wi0 + 1u) < wpr) ? __ldg(wr + wi0 + 1u) : 0u;
        pw.w2 = (bo0 != 0u && static_cast<int>(wi0 + 2u) < wpr) ? __ldg(wr + wi0 + 2u) : 0u;
    } else {
        const uint32_t bit0 = static_cast<uint32_t>(g0) * jc.step_bits;
        const uint32_t wi0 = bit0 >> 5;
        pw.w0 = __ldg(wr + wi0);
        pw.w1 = (static_cast<int>(wi0 + 1u) < wpr) ? __ldg(wr + wi0 + 1u) : 0u;
        pw.w2 = (static_cast<int>(wi0 + 2u) < wpr) ? __ldg(wr + wi0 + 2u) : 0u;
    }
    return pw;
}

template <int RATE>
__device__ __forceinline__ uint4 decode_jangt_words_fp8(
    const RawW3& pw, int k0, int c16, bool valid_row,
    const JangtDeviceConsts& jc)
{
    if (!valid_row) return make_uint4(0u, 0u, 0u, 0u);
    auto dec2 = [&](uint32_t st) -> uint32_t { return jangt_decode_pair_e4m3x2(st, jc); };
    const int g0 = (k0 >> 3) + c16 * 2;
    if constexpr (RATE == 0) {
        const uint32_t bo0 = (static_cast<uint32_t>(g0) * 8u) & 31u;
        const uint64_t sh = ((static_cast<uint64_t>(pw.w1) << 32) | static_cast<uint64_t>(pw.w0)) >> bo0;
        const uint32_t q0 = dec2(static_cast<uint32_t>( sh        & 0xFFFu));
        const uint32_t q1 = dec2(static_cast<uint32_t>((sh >>  2) & 0xFFFu));
        const uint32_t q2 = dec2(static_cast<uint32_t>((sh >>  4) & 0xFFFu));
        const uint32_t q3 = dec2(static_cast<uint32_t>((sh >>  6) & 0xFFFu));
        const uint32_t q4 = dec2(static_cast<uint32_t>((sh >>  8) & 0xFFFu));
        const uint32_t q5 = dec2(static_cast<uint32_t>((sh >> 10) & 0xFFFu));
        const uint32_t q6 = dec2(static_cast<uint32_t>((sh >> 12) & 0xFFFu));
        const uint32_t q7 = dec2(static_cast<uint32_t>((sh >> 14) & 0xFFFu));
        return make_uint4(q0 | (q1 << 16), q2 | (q3 << 16), q4 | (q5 << 16), q6 | (q7 << 16));
    } else if constexpr (RATE == 1) {
        const uint32_t bo0 = (static_cast<uint32_t>(g0) * 12u) & 31u;
        const uint64_t sh = ((static_cast<uint64_t>(pw.w1) << 32) | static_cast<uint64_t>(pw.w0)) >> bo0;
        const uint32_t q0 = dec2(static_cast<uint32_t>( sh        & 0xFFFu));
        const uint32_t q1 = dec2(static_cast<uint32_t>((sh >>  2) & 0xFFFu));
        const uint32_t q2 = dec2(static_cast<uint32_t>((sh >>  6) & 0xFFFu));
        const uint32_t q3 = dec2(static_cast<uint32_t>((sh >>  8) & 0xFFFu));
        const uint32_t q4 = dec2(static_cast<uint32_t>((sh >> 12) & 0xFFFu));
        const uint32_t q5 = dec2(static_cast<uint32_t>((sh >> 14) & 0xFFFu));
        const uint32_t q6 = dec2(static_cast<uint32_t>((sh >> 18) & 0xFFFu));
        const uint32_t q7 = dec2(static_cast<uint32_t>((sh >> 20) & 0xFFFu));
        return make_uint4(q0 | (q1 << 16), q2 | (q3 << 16), q4 | (q5 << 16), q6 | (q7 << 16));
    } else if constexpr (RATE == 2) {
        const uint32_t w0 = pw.w0, w1 = pw.w1;
        const uint32_t q0 = dec2( w0        & 0xFFFu);
        const uint32_t q1 = dec2((w0 >>  4) & 0xFFFu);
        const uint32_t q2 = dec2((w0 >>  8) & 0xFFFu);
        const uint32_t q3 = dec2((w0 >> 12) & 0xFFFu);
        const uint32_t q4 = dec2((w0 >> 16) & 0xFFFu);
        const uint32_t q5 = dec2((w0 >> 20) & 0xFFFu);
        const uint32_t q6 = dec2(((w0 >> 24) | (w1 << 8)) & 0xFFFu);
        const uint32_t q7 = dec2(((w0 >> 28) | (w1 << 4)) & 0xFFFu);
        return make_uint4(q0 | (q1 << 16), q2 | (q3 << 16), q4 | (q5 << 16), q6 | (q7 << 16));
    } else if constexpr (RATE == 3) {
        const uint32_t bo0 = (static_cast<uint32_t>(g0) * 20u) & 31u;
        const uint64_t s0 = ((static_cast<uint64_t>(pw.w1) << 32) | static_cast<uint64_t>(pw.w0)) >> bo0;
        const uint64_t s1 = (bo0 <= 16u) ? (s0 >> 20) : (((static_cast<uint64_t>(pw.w2) << 32) | static_cast<uint64_t>(pw.w1)) >> 12);
        const uint32_t q0 = dec2(static_cast<uint32_t>( s0        & 0xFFFu));
        const uint32_t q1 = dec2(static_cast<uint32_t>((s0 >>  4) & 0xFFFu));
        const uint32_t q2 = dec2(static_cast<uint32_t>((s0 >> 10) & 0xFFFu));
        const uint32_t q3 = dec2(static_cast<uint32_t>((s0 >> 14) & 0xFFFu));
        const uint32_t q4 = dec2(static_cast<uint32_t>( s1        & 0xFFFu));
        const uint32_t q5 = dec2(static_cast<uint32_t>((s1 >>  4) & 0xFFFu));
        const uint32_t q6 = dec2(static_cast<uint32_t>((s1 >> 10) & 0xFFFu));
        const uint32_t q7 = dec2(static_cast<uint32_t>((s1 >> 14) & 0xFFFu));
        return make_uint4(q0 | (q1 << 16), q2 | (q3 << 16), q4 | (q5 << 16), q6 | (q7 << 16));
    } else if constexpr (RATE == 4) {
        const uint32_t bo0 = (static_cast<uint32_t>(g0) * 24u) & 31u;
        const uint64_t s0 = ((static_cast<uint64_t>(pw.w1) << 32) | static_cast<uint64_t>(pw.w0)) >> bo0;
        const uint64_t s1 = (bo0 == 0u) ? (s0 >> 24) : (((static_cast<uint64_t>(pw.w2) << 32) | static_cast<uint64_t>(pw.w1)) >> 8);
        const uint32_t q0 = dec2(static_cast<uint32_t>( s0        & 0xFFFu));
        const uint32_t q1 = dec2(static_cast<uint32_t>((s0 >>  6) & 0xFFFu));
        const uint32_t q2 = dec2(static_cast<uint32_t>((s0 >> 12) & 0xFFFu));
        const uint32_t q3 = dec2(static_cast<uint32_t>((s0 >> 18) & 0xFFFu));
        const uint32_t q4 = dec2(static_cast<uint32_t>( s1        & 0xFFFu));
        const uint32_t q5 = dec2(static_cast<uint32_t>((s1 >>  6) & 0xFFFu));
        const uint32_t q6 = dec2(static_cast<uint32_t>((s1 >> 12) & 0xFFFu));
        const uint32_t q7 = dec2(static_cast<uint32_t>((s1 >> 18) & 0xFFFu));
        return make_uint4(q0 | (q1 << 16), q2 | (q3 << 16), q4 | (q5 << 16), q6 | (q7 << 16));
    } else {
        const uint32_t bo0 = (static_cast<uint32_t>(g0) * jc.step_bits) & 31u;
        const uint64_t s0 = ((static_cast<uint64_t>(pw.w1) << 32) | static_cast<uint64_t>(pw.w0)) >> bo0;
        const uint32_t bo1 = bo0 + jc.step_bits;
        const uint64_t s1 = (bo1 < 32u)
            ? (((static_cast<uint64_t>(pw.w1) << 32) | static_cast<uint64_t>(pw.w0)) >> bo1)
            : (((static_cast<uint64_t>(pw.w2) << 32) | static_cast<uint64_t>(pw.w1)) >> (bo1 - 32u));
        const uint32_t q0 = dec2(static_cast<uint32_t>( s0           & 0xFFFu));
        const uint32_t q1 = dec2(static_cast<uint32_t>((s0 >> jc.sh1) & 0xFFFu));
        const uint32_t q2 = dec2(static_cast<uint32_t>((s0 >> jc.sh2) & 0xFFFu));
        const uint32_t q3 = dec2(static_cast<uint32_t>((s0 >> jc.sh3) & 0xFFFu));
        const uint32_t q4 = dec2(static_cast<uint32_t>( s1           & 0xFFFu));
        const uint32_t q5 = dec2(static_cast<uint32_t>((s1 >> jc.sh1) & 0xFFFu));
        const uint32_t q6 = dec2(static_cast<uint32_t>((s1 >> jc.sh2) & 0xFFFu));
        const uint32_t q7 = dec2(static_cast<uint32_t>((s1 >> jc.sh3) & 0xFFFu));
        return make_uint4(q0 | (q1 << 16), q2 | (q3 << 16), q4 | (q5 << 16), q6 | (q7 << 16));
    }
}

template <int BITS>
__device__ __forceinline__ RawW3 fetch_jangh_words(
    const uint32_t* __restrict__ w_packed,
    size_t row_idx, int wpr, int k0, int c16, bool valid_row)
{
    RawW3 pw{0u, 0u, 0u};
    if (!valid_row) return pw;
    const uint32_t* wr = w_packed + row_idx * wpr;
    if constexpr (BITS == 2) {
        pw.w0 = __ldg(wr + ((k0 + (c16 << 4)) >> 4));
    } else if constexpr (BITS == 3) {
        const int blk = (k0 + (c16 << 4)) >> 5;
        pw.w0 = __ldg(wr + blk * 3 + 0);
        pw.w1 = __ldg(wr + blk * 3 + 1);
        pw.w2 = __ldg(wr + blk * 3 + 2);
    } else {
        const int wi = (k0 + (c16 << 4)) >> 3;
        pw.w0 = __ldg(wr + wi);
        pw.w1 = __ldg(wr + wi + 1);
    }
    return pw;
}

template <int BITS>
__device__ __forceinline__ uint4 decode_jangh_words_fp8(
    const RawW3& pw, int c16, bool valid_row,
    const JanghFp8RegLut<BITS>& jlut)
{
    if (!valid_row) return make_uint4(0u, 0u, 0u, 0u);
    if constexpr (BITS == 2) {
        const uint32_t w = pw.w0;
        return make_uint4(
            jlut.lookup4( w        & 3u, (w >>  2) & 3u, (w >>  4) & 3u, (w >>  6) & 3u),
            jlut.lookup4((w >>  8) & 3u, (w >> 10) & 3u, (w >> 12) & 3u, (w >> 14) & 3u),
            jlut.lookup4((w >> 16) & 3u, (w >> 18) & 3u, (w >> 20) & 3u, (w >> 22) & 3u),
            jlut.lookup4((w >> 24) & 3u, (w >> 26) & 3u, (w >> 28) & 3u, (w >> 30) & 3u));
    } else if constexpr (BITS == 3) {
        const int half = c16 & 1;
        auto gq = [&](int i) -> uint32_t {
            const int bit = (half * 16 + i) * 3;
            const uint32_t lo = (bit < 32) ? pw.w0 : ((bit < 64) ? pw.w1 : pw.w2);
            const uint32_t hi = (bit < 32) ? pw.w1 : pw.w2;
            return __funnelshift_r(lo, hi, bit & 31) & 7u;
        };
        return make_uint4(
            jlut.lookup4(gq(0),  gq(1),  gq(2),  gq(3)),
            jlut.lookup4(gq(4),  gq(5),  gq(6),  gq(7)),
            jlut.lookup4(gq(8),  gq(9),  gq(10), gq(11)),
            jlut.lookup4(gq(12), gq(13), gq(14), gq(15)));
    } else {
        const uint32_t w0 = pw.w0, w1 = pw.w1;
        return make_uint4(
            jlut.lookup4( w0        & 15u, (w0 >>  4) & 15u, (w0 >>  8) & 15u, (w0 >> 12) & 15u),
            jlut.lookup4((w0 >> 16) & 15u, (w0 >> 20) & 15u, (w0 >> 24) & 15u, (w0 >> 28) & 15u),
            jlut.lookup4( w1        & 15u, (w1 >>  4) & 15u, (w1 >>  8) & 15u, (w1 >> 12) & 15u),
            jlut.lookup4((w1 >> 16) & 15u, (w1 >> 20) & 15u, (w1 >> 24) & 15u, (w1 >> 28) & 15u));
    }
}

// Persistent BM={64,128} x BN=64 Software-Pipelined FP8 TC JANGT Gate+Up+SwiGLU prefill kernel!
// Hides x_fp8 & w_packed DRAM fetch latency behind Tensor Core MMA + skips empty half-tile (mc <= 64)!
template <int RATE, int BM, int MIN_CTAS>
__global__ __launch_bounds__(256, MIN_CTAS)
void k_lmoe_pf_fp8_gu_jangt(
    const uint8_t*       __restrict__ x_fp8_g, const float* __restrict__ x_sc_g,
    const uint8_t*       __restrict__ x_fp8_u, const float* __restrict__ x_sc_u,
    const __nv_bfloat16* __restrict__ x_raw,
    const int32_t*       __restrict__ sorted_pairs,
    const int32_t*       __restrict__ tile_meta,
    const int32_t*       __restrict__ tile_cnt,
    int32_t*             __restrict__ tile_ctr,
    const uint32_t*      __restrict__ g_packed, const float* __restrict__ g_scale,
    const int32_t*       __restrict__ g_ocol,   const __half* __restrict__ g_wout,
    int g_wpr, int g_ocol_w, JangtDeviceConsts g_jc,
    const uint32_t*      __restrict__ u_packed, const float* __restrict__ u_scale,
    const int32_t*       __restrict__ u_ocol,   const __half* __restrict__ u_wout,
    int u_wpr, int u_ocol_w, JangtDeviceConsts u_jc,
    __nv_bfloat16*       __restrict__ mid_sorted,
    int inter_loc, int top_k, float swiglu_limit, bool g_per_pair, bool u_per_pair)
{
    constexpr int M_TILES = BM / 64;
    struct AccTile { float v[M_TILES][4][4]; };
    __shared__ alignas(16) uint8_t sA[BM * 64];     // 4 or 8 KiB
    __shared__ alignas(16) uint8_t sB[64 * 64];     // 4 KiB
    __shared__ alignas(16) float   s_gate[BM * 64]; // 16 or 32 KiB
    __shared__ int32_t s_tok[BM];
    __shared__ int32_t s_tidx;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 1, wn = warp & 1;
    const int gid = lane >> 2, t4 = lane & 3;
    const int br = tid >> 2, c16 = tid & 3;
    const int total_tiles = *tile_cnt;

    for (;;) {
        if (tid == 0) s_tidx = atomicAdd(tile_ctr, 1);
        __syncthreads();
        const int ti = s_tidx;
        if (ti >= total_tiles) break;

        const int e = tile_meta[ti * 4 + 0], off0 = tile_meta[ti * 4 + 1];
        const int mc = tile_meta[ti * 4 + 2], n0 = tile_meta[ti * 4 + 3];
        const bool has_m1 = (M_TILES > 1 && mc > 64);
        if (tid < BM) s_tok[tid] = (tid < mc) ? (sorted_pairs[off0 + tid] / top_k) : -1;
        __syncthreads();

        const int n_col = n0 + br;
        const bool valid_b = (n_col < inter_loc);
        const size_t w_row_idx = static_cast<size_t>(e) * inter_loc + n_col;
        const int tok0 = s_tok[br];
        const int tok1 = (M_TILES > 1 && has_m1) ? s_tok[64 + br] : -1;

        auto run_gemm = [&](const uint8_t* x_fp8, const uint32_t* w_packed, int wpr,
                            const JangtDeviceConsts& jc,
                            bool per_pair, AccTile& acc) {
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
#pragma unroll
                for (int ni = 0; ni < 4; ++ni)
#pragma unroll
                    for (int k = 0; k < 4; ++k) acc.v[mt][ni][k] = 0.0f;

            const size_t xa0 = (tok0 >= 0) ? (static_cast<size_t>(per_pair ? (off0 + br) : tok0) * kHidden + (c16 << 4)) : 0ULL;
            const size_t xa1 = (tok1 >= 0) ? (static_cast<size_t>(per_pair ? (off0 + 64 + br) : tok1) * kHidden + (c16 << 4)) : 0ULL;

            // Prologue: load k0 = 0
            {
                uint4 a0 = (tok0 >= 0) ? __ldg(reinterpret_cast<const uint4*>(x_fp8 + xa0)) : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(sA + br * 64 + swz64(br, c16)) = a0;
                if constexpr (M_TILES > 1) {
                    if (has_m1) {
                        uint4 a1 = (tok1 >= 0) ? __ldg(reinterpret_cast<const uint4*>(x_fp8 + xa1)) : make_uint4(0u, 0u, 0u, 0u);
                        *reinterpret_cast<uint4*>(sA + (64 + br) * 64 + swz64(64 + br, c16)) = a1;
                    }
                }
                const RawW3 pw0 = fetch_jangt_words<RATE>(w_packed, w_row_idx, wpr, 0, c16, valid_b, jc);
                *reinterpret_cast<uint4*>(sB + br * 64 + swz64(br, c16)) = decode_jangt_words_fp8<RATE>(pw0, 0, c16, valid_b, jc);
                __syncthreads();
            }

            for (int k0 = 0; k0 < kHidden; k0 += 64) {
                const int kn = k0 + 64;
                uint4 na0 = make_uint4(0u, 0u, 0u, 0u), na1 = make_uint4(0u, 0u, 0u, 0u);
                RawW3 npw{0u, 0u, 0u};
                if (kn < kHidden) {
                    if (tok0 >= 0) na0 = __ldg(reinterpret_cast<const uint4*>(x_fp8 + xa0 + kn));
                    if constexpr (M_TILES > 1) {
                        if (has_m1 && tok1 >= 0) na1 = __ldg(reinterpret_cast<const uint4*>(x_fp8 + xa1 + kn));
                    }
                    npw = fetch_jangt_words<RATE>(w_packed, w_row_idx, wpr, kn, c16, valid_b, jc);
                }

#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int a_c16 = ks * 2 + ((lane >> 4) & 1);
                    uint32_t rb0[4], rb1[4];
                    const int b_r0 = wn * 32 + 0  + (lane & 15);
                    const int b_r1 = wn * 32 + 16 + (lane & 15);
                    ldmatrix_x4(rb0, sB + b_r0 * 64 + swz64(b_r0, a_c16));
                    ldmatrix_x4(rb1, sB + b_r1 * 64 + swz64(b_r1, a_c16));
                    {
                        uint32_t ra[4];
                        const int a_row = wm * 16 + (lane & 15);
                        ldmatrix_x4(ra, sA + a_row * 64 + swz64(a_row, a_c16));
                        mma_e4m3_acc(acc.v[0][0][0], acc.v[0][0][1], acc.v[0][0][2], acc.v[0][0][3], ra, rb0[0], rb0[2]);
                        mma_e4m3_acc(acc.v[0][1][0], acc.v[0][1][1], acc.v[0][1][2], acc.v[0][1][3], ra, rb0[1], rb0[3]);
                        mma_e4m3_acc(acc.v[0][2][0], acc.v[0][2][1], acc.v[0][2][2], acc.v[0][2][3], ra, rb1[0], rb1[2]);
                        mma_e4m3_acc(acc.v[0][3][0], acc.v[0][3][1], acc.v[0][3][2], acc.v[0][3][3], ra, rb1[1], rb1[3]);
                    }
                    if constexpr (M_TILES > 1) {
                        if (has_m1) {
                            uint32_t ra[4];
                            const int a_row = 64 + wm * 16 + (lane & 15);
                            ldmatrix_x4(ra, sA + a_row * 64 + swz64(a_row, a_c16));
                            mma_e4m3_acc(acc.v[1][0][0], acc.v[1][0][1], acc.v[1][0][2], acc.v[1][0][3], ra, rb0[0], rb0[2]);
                            mma_e4m3_acc(acc.v[1][1][0], acc.v[1][1][1], acc.v[1][1][2], acc.v[1][1][3], ra, rb0[1], rb0[3]);
                            mma_e4m3_acc(acc.v[1][2][0], acc.v[1][2][1], acc.v[1][2][2], acc.v[1][2][3], ra, rb1[0], rb1[2]);
                            mma_e4m3_acc(acc.v[1][3][0], acc.v[1][3][1], acc.v[1][3][2], acc.v[1][3][3], ra, rb1[1], rb1[3]);
                        }
                    }
                }
                __syncthreads();
                if (kn < kHidden) {
                    *reinterpret_cast<uint4*>(sA + br * 64 + swz64(br, c16)) = na0;
                    if constexpr (M_TILES > 1) {
                        if (has_m1) *reinterpret_cast<uint4*>(sA + (64 + br) * 64 + swz64(64 + br, c16)) = na1;
                    }
                    *reinterpret_cast<uint4*>(sB + br * 64 + swz64(br, c16)) = decode_jangt_words_fp8<RATE>(npw, kn, c16, valid_b, jc);
                    __syncthreads();
                }
            }
        };

        AccTile acc;

        // Pass 1: Gate -> scale + ocol -> s_gate[r * 64 + lc]
        run_gemm(x_fp8_g, g_packed, g_wpr, g_jc, g_per_pair, acc);
        const int32_t* goc = (g_ocol_w > 0 && g_ocol) ? (g_ocol + static_cast<size_t>(e) * g_ocol_w) : nullptr;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            if (mt > 0 && !has_m1) break;
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r   = mt * 64 + wm * 16 + gid + mi * 8;
                const int tok = s_tok[r];
                if (tok >= 0) {
                    const float xsg = x_sc_g[g_per_pair ? (off0 + r) : tok] * kInvFp8WScale;
                    const __nv_bfloat16* xr = x_raw + static_cast<size_t>(tok) * kHidden;
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const int lc0 = wn * 32 + ni * 8 + t4 * 2;
#pragma unroll
                        for (int ci = 0; ci < 2; ++ci) {
                            const int lc  = lc0 + ci;
                            const int col = n0 + lc;
                            if (col < inter_loc) {
                                const size_t wrow = static_cast<size_t>(e) * inter_loc + col;
                                float gv = acc.v[mt][ni][mi * 2 + ci] * xsg * __ldg(&g_scale[wrow]);
                                if (goc && g_wout) {
                                    const __half* wo = g_wout + wrow * g_ocol_w;
                                    for (int oj = 0; oj < g_ocol_w; ++oj)
                                        if (goc[oj] >= 0) gv = fmaf(__bfloat162float(xr[goc[oj]]), __half2float(wo[oj]), gv);
                                }
                                s_gate[r * 64 + lc] = gv;
                            }
                        }
                    }
                }
            }
        }

        // Pass 2: Up -> scale + ocol + Clamped SwiGLU in-place in s_gate -> 128B coalesced BF16 store to mid_sorted!
        run_gemm(x_fp8_u, u_packed, u_wpr, u_jc, u_per_pair, acc);
        const int32_t* uoc = (u_ocol_w > 0 && u_ocol) ? (u_ocol + static_cast<size_t>(e) * u_ocol_w) : nullptr;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            if (mt > 0 && !has_m1) break;
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r   = mt * 64 + wm * 16 + gid + mi * 8;
                const int tok = s_tok[r];
                if (tok >= 0) {
                    const float xsu = x_sc_u[u_per_pair ? (off0 + r) : tok] * kInvFp8WScale;
                    const __nv_bfloat16* xr = x_raw + static_cast<size_t>(tok) * kHidden;
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const int lc0 = wn * 32 + ni * 8 + t4 * 2;
#pragma unroll
                        for (int ci = 0; ci < 2; ++ci) {
                            const int lc  = lc0 + ci;
                            const int col = n0 + lc;
                            if (col < inter_loc) {
                                const size_t wrow = static_cast<size_t>(e) * inter_loc + col;
                                float uv = acc.v[mt][ni][mi * 2 + ci] * xsu * __ldg(&u_scale[wrow]);
                                if (uoc && u_wout) {
                                    const __half* wo = u_wout + wrow * u_ocol_w;
                                    for (int oj = 0; oj < u_ocol_w; ++oj)
                                        if (uoc[oj] >= 0) uv = fmaf(__bfloat162float(xr[uoc[oj]]), __half2float(wo[oj]), uv);
                                }
                                s_gate[r * 64 + lc] = bailing_swiglu_f32(s_gate[r * 64 + lc], uv, swiglu_limit);
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
        for (int idx = tid; idx < mc * 8; idx += 256) {
            const int r  = idx >> 3;
            const int c8 = idx & 7;
            if (n0 + c8 * 8 < inter_loc) {
                const float4 f0 = *reinterpret_cast<const float4*>(s_gate + r * 64 + c8 * 8 + 0);
                const float4 f1 = *reinterpret_cast<const float4*>(s_gate + r * 64 + c8 * 8 + 4);
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(f0.z, f0.w);
                const __nv_bfloat162 b2 = __floats2bfloat162_rn(f1.x, f1.y);
                const __nv_bfloat162 b3 = __floats2bfloat162_rn(f1.z, f1.w);
                uint4 packed;
                packed.x = *reinterpret_cast<const uint32_t*>(&b0);
                packed.y = *reinterpret_cast<const uint32_t*>(&b1);
                packed.z = *reinterpret_cast<const uint32_t*>(&b2);
                packed.w = *reinterpret_cast<const uint32_t*>(&b3);
                *reinterpret_cast<uint4*>(mid_sorted + static_cast<size_t>(off0 + r) * inter_loc + n0 + c8 * 8) = packed;
            }
        }
        __syncthreads();
    }
}

// Persistent BM={64,128} x BN=64 Software-Pipelined FP8 TC JANGT Down + Weighted Combine prefill kernel!
template <int RATE, bool DET_OUT, int BM, int MIN_CTAS>
__global__ __launch_bounds__(256, MIN_CTAS)
void k_lmoe_pf_fp8_down_jangt(
    const uint8_t*       __restrict__ x_fp8_sorted, const float* __restrict__ x_sc_sorted,
    const __nv_bfloat16* __restrict__ mid_sorted,
    const float*         __restrict__ route_w,
    const int32_t*       __restrict__ sorted_pairs,
    const int32_t*       __restrict__ tile_meta,
    const int32_t*       __restrict__ tile_cnt,
    int32_t*             __restrict__ tile_ctr,
    const uint32_t*      __restrict__ d_packed, const float* __restrict__ d_scale,
    const int32_t*       __restrict__ d_ocol,   const __half* __restrict__ d_wout,
    int d_wpr, int d_ocol_w, JangtDeviceConsts d_jc,
    float*               __restrict__ dst_f32,
    int inter_loc, int top_k, const float2* steps = nullptr)
{
    constexpr int M_TILES = BM / 64;
    __shared__ alignas(16) uint8_t sA[BM * 64];
    __shared__ alignas(16) uint8_t sB[64 * 64];
    __shared__ alignas(16) float   s_ep[32 * 64];
    __shared__ int32_t s_pair[BM];
    __shared__ float   s_inv[BM];
    __shared__ float   s_sc[BM];
    __shared__ int32_t s_tidx;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 1, wn = warp & 1;
    const int gid = lane >> 2, t4 = lane & 3;
    const int br = tid >> 2, c16 = tid & 3;
    const int total_tiles = *tile_cnt;

    for (;;) {
        if (tid == 0) s_tidx = atomicAdd(tile_ctr, 1);
        __syncthreads();
        const int ti = s_tidx;
        if (ti >= total_tiles) break;

        const int e = tile_meta[ti * 4 + 0], off0 = tile_meta[ti * 4 + 1];
        const int mc = tile_meta[ti * 4 + 2], n0 = tile_meta[ti * 4 + 3];
        const bool has_m1 = (M_TILES > 1 && mc > 64);
        if (tid < BM) {
            if (tid < mc) {
                const int p = sorted_pairs[off0 + tid];
                s_pair[tid] = p;
                if constexpr (!DET_OUT) s_inv[tid] = steps[p / top_k].y;
                s_sc[tid]   = x_sc_sorted[off0 + tid] * kInvFp8WScale;
            } else {
                s_pair[tid] = -1;
                s_sc[tid]   = 0.0f;
            }
        }
        __syncthreads();

        float acc[M_TILES][4][4];
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
#pragma unroll
            for (int ni = 0; ni < 4; ++ni)
#pragma unroll
                for (int k = 0; k < 4; ++k) acc[mt][ni][k] = 0.0f;

        const int n_col = n0 + br;
        const bool valid_b = (n_col < kHidden);
        const size_t w_row_idx = static_cast<size_t>(e) * kHidden + n_col;
        const bool v0 = (br < mc);
        const bool v1 = (M_TILES > 1 && has_m1 && (64 + br) < mc);
        const size_t xa0 = static_cast<size_t>(off0 + br) * inter_loc + (c16 << 4);
        const size_t xa1 = static_cast<size_t>(off0 + 64 + br) * inter_loc + (c16 << 4);

        // Prologue: k0 = 0
        {
            uint4 a0 = v0 ? __ldg(reinterpret_cast<const uint4*>(x_fp8_sorted + xa0)) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(sA + br * 64 + swz64(br, c16)) = a0;
            if constexpr (M_TILES > 1) {
                if (has_m1) {
                    uint4 a1 = v1 ? __ldg(reinterpret_cast<const uint4*>(x_fp8_sorted + xa1)) : make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(sA + (64 + br) * 64 + swz64(64 + br, c16)) = a1;
                }
            }
            const RawW3 pw0 = fetch_jangt_words<RATE>(d_packed, w_row_idx, d_wpr, 0, c16, valid_b, d_jc);
            *reinterpret_cast<uint4*>(sB + br * 64 + swz64(br, c16)) = decode_jangt_words_fp8<RATE>(pw0, 0, c16, valid_b, d_jc);
            __syncthreads();
        }

        for (int k0 = 0; k0 < inter_loc; k0 += 64) {
            const int kn = k0 + 64;
            uint4 na0 = make_uint4(0u, 0u, 0u, 0u), na1 = make_uint4(0u, 0u, 0u, 0u);
            RawW3 npw{0u, 0u, 0u};
            if (kn < inter_loc) {
                if (v0) na0 = __ldg(reinterpret_cast<const uint4*>(x_fp8_sorted + xa0 + kn));
                if constexpr (M_TILES > 1) {
                    if (v1) na1 = __ldg(reinterpret_cast<const uint4*>(x_fp8_sorted + xa1 + kn));
                }
                npw = fetch_jangt_words<RATE>(d_packed, w_row_idx, d_wpr, kn, c16, valid_b, d_jc);
            }

#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int a_c16 = ks * 2 + ((lane >> 4) & 1);
                uint32_t rb0[4], rb1[4];
                const int b_r0 = wn * 32 + 0  + (lane & 15);
                const int b_r1 = wn * 32 + 16 + (lane & 15);
                ldmatrix_x4(rb0, sB + b_r0 * 64 + swz64(b_r0, a_c16));
                ldmatrix_x4(rb1, sB + b_r1 * 64 + swz64(b_r1, a_c16));
                {
                    uint32_t ra[4];
                    const int a_row = wm * 16 + (lane & 15);
                    ldmatrix_x4(ra, sA + a_row * 64 + swz64(a_row, a_c16));
                    mma_e4m3_acc(acc[0][0][0], acc[0][0][1], acc[0][0][2], acc[0][0][3], ra, rb0[0], rb0[2]);
                    mma_e4m3_acc(acc[0][1][0], acc[0][1][1], acc[0][1][2], acc[0][1][3], ra, rb0[1], rb0[3]);
                    mma_e4m3_acc(acc[0][2][0], acc[0][2][1], acc[0][2][2], acc[0][2][3], ra, rb1[0], rb1[2]);
                    mma_e4m3_acc(acc[0][3][0], acc[0][3][1], acc[0][3][2], acc[0][3][3], ra, rb1[1], rb1[3]);
                }
                if constexpr (M_TILES > 1) {
                    if (has_m1) {
                        uint32_t ra[4];
                        const int a_row = 64 + wm * 16 + (lane & 15);
                        ldmatrix_x4(ra, sA + a_row * 64 + swz64(a_row, a_c16));
                        mma_e4m3_acc(acc[1][0][0], acc[1][0][1], acc[1][0][2], acc[1][0][3], ra, rb0[0], rb0[2]);
                        mma_e4m3_acc(acc[1][1][0], acc[1][1][1], acc[1][1][2], acc[1][1][3], ra, rb0[1], rb0[3]);
                        mma_e4m3_acc(acc[1][2][0], acc[1][2][1], acc[1][2][2], acc[1][2][3], ra, rb1[0], rb1[2]);
                        mma_e4m3_acc(acc[1][3][0], acc[1][3][1], acc[1][3][2], acc[1][3][3], ra, rb1[1], rb1[3]);
                    }
                }
            }
            __syncthreads();
            if (kn < inter_loc) {
                *reinterpret_cast<uint4*>(sA + br * 64 + swz64(br, c16)) = na0;
                if constexpr (M_TILES > 1) {
                    if (has_m1) *reinterpret_cast<uint4*>(sA + (64 + br) * 64 + swz64(64 + br, c16)) = na1;
                }
                *reinterpret_cast<uint4*>(sB + br * 64 + swz64(br, c16)) = decode_jangt_words_fp8<RATE>(npw, kn, c16, valid_b, d_jc);
                __syncthreads();
            }
        }

        const int32_t* doc = (d_ocol_w > 0 && d_ocol) ? (d_ocol + static_cast<size_t>(e) * d_ocol_w) : nullptr;
        for (int mt = 0; mt < M_TILES; ++mt) {
            if (mt * 64 >= mc) break;
            for (int half = 0; half < 2; ++half) {
                if (mt * 64 + half * 32 >= mc) break;
                if ((wm >> 1) == half) {
                    const int lr_base = (wm & 1) * 16 + gid;
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        const int lr = lr_base + mi * 8;
                        const int r  = mt * 64 + half * 32 + lr;
                        const int p  = s_pair[r];
                        if (p >= 0) {
                            const float xs = s_sc[r];
                            const float rw = route_w[p];
                            const __nv_bfloat16* mr = mid_sorted + static_cast<size_t>(off0 + r) * inter_loc;
#pragma unroll
                            for (int ni = 0; ni < 4; ++ni) {
                                const int lc0 = wn * 32 + ni * 8 + t4 * 2;
#pragma unroll
                                for (int ci = 0; ci < 2; ++ci) {
                                    const int lc  = lc0 + ci;
                                    const int col = n0 + lc;
                                    float v = 0.0f;
                                    if (col < kHidden) {
                                        const size_t wrow = static_cast<size_t>(e) * kHidden + col;
                                        v = acc[mt][ni][mi * 2 + ci] * xs * __ldg(&d_scale[wrow]);
                                        if (doc && d_wout) {
                                            const __half* wo = d_wout + wrow * d_ocol_w;
                                            for (int oj = 0; oj < d_ocol_w; ++oj)
                                                if (doc[oj] >= 0) v = fmaf(__bfloat162float(mr[doc[oj]]), __half2float(wo[oj]), v);
                                        }
                                        v *= rw;
                                    }
                                    s_ep[lr * 64 + lc] = v;
                                }
                            }
                        }
                    }
                }
                __syncthreads();
                for (int lr = warp; lr < 32; lr += 8) {
                    const int r = mt * 64 + half * 32 + lr;
                    const int p = s_pair[r];
                    if (p >= 0) {
                        if constexpr (DET_OUT) {
                            float* dst_row = dst_f32 + static_cast<size_t>(p) * kHidden + n0;
                            if (n0 + lane < kHidden)      dst_row[lane]      = s_ep[lr * 64 + lane];
                            if (n0 + lane + 32 < kHidden) dst_row[lane + 32] = s_ep[lr * 64 + lane + 32];
                        } else {
                            float* dst_row = dst_f32 + static_cast<size_t>(p / top_k) * kHidden + n0;
                            if (n0 + lane < kHidden)      atomicAdd(dst_row + lane, rintf(s_ep[lr * 64 + lane] * s_inv[r]));
                            if (n0 + lane + 32 < kHidden) atomicAdd(dst_row + lane + 32, rintf(s_ep[lr * 64 + lane + 32] * s_inv[r]));
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
}

// Persistent BM={64,128} x BN=64 Software-Pipelined FP8 TC JANGH Gate+Up+SwiGLU prefill kernel!
template <int GBITS, int UBITS, int BM, int MIN_CTAS>
__global__ __launch_bounds__(256, MIN_CTAS)
void k_lmoe_pf_fp8_gu_jangh(
    const uint8_t*  __restrict__ x_fp8, const float* __restrict__ x_sc,
    const int32_t*  __restrict__ sorted_pairs,
    const int32_t*  __restrict__ tile_meta,
    const int32_t*  __restrict__ tile_cnt,
    int32_t*        __restrict__ tile_ctr,
    const uint32_t* __restrict__ g_packed, const __half* __restrict__ g_sc,
    const uint32_t* __restrict__ u_packed, const __half* __restrict__ u_sc,
    __nv_bfloat16*  __restrict__ mid_sorted,
    int inter_loc, int top_k, float swiglu_limit)
{
    constexpr int M_TILES = BM / 64;
    struct AccTile { float v[M_TILES][4][4]; };
    __shared__ alignas(16) uint8_t sA[BM * 64];
    __shared__ alignas(16) uint8_t sB[64 * 64];
    __shared__ alignas(16) float   s_gate[BM * 64];
    __shared__ int32_t s_tok[BM];
    __shared__ int32_t s_tidx;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 1, wn = warp & 1;
    const int gid = lane >> 2, t4 = lane & 3;
    const int br = tid >> 2, c16 = tid & 3;
    const int total_tiles = *tile_cnt;
    constexpr int g_wpr = (kHidden >> 5) * GBITS;
    constexpr int u_wpr = (kHidden >> 5) * UBITS;

    JanghFp8RegLut<GBITS> g_jlut; g_jlut.init();
    JanghFp8RegLut<UBITS> u_jlut; u_jlut.init();

    for (;;) {
        if (tid == 0) s_tidx = atomicAdd(tile_ctr, 1);
        __syncthreads();
        const int ti = s_tidx;
        if (ti >= total_tiles) break;

        const int e = tile_meta[ti * 4 + 0], off0 = tile_meta[ti * 4 + 1];
        const int mc = tile_meta[ti * 4 + 2], n0 = tile_meta[ti * 4 + 3];
        const bool has_m1 = (M_TILES > 1 && mc > 64);
        if (tid < BM) s_tok[tid] = (tid < mc) ? (sorted_pairs[off0 + tid] / top_k) : -1;
        __syncthreads();

        const int n_col = n0 + br;
        const bool valid_b = (n_col < inter_loc);
        const size_t w_row_idx = static_cast<size_t>(e) * inter_loc + n_col;
        const int tok0 = s_tok[br];
        const int tok1 = (M_TILES > 1 && has_m1) ? s_tok[64 + br] : -1;
        const size_t xa0 = (tok0 >= 0) ? (static_cast<size_t>(tok0) * kHidden + (c16 << 4)) : 0ULL;
        const size_t xa1 = (tok1 >= 0) ? (static_cast<size_t>(tok1) * kHidden + (c16 << 4)) : 0ULL;

        auto run_gemm = [&](auto bits_tag, const uint32_t* w_packed, int wpr, const auto& jlut, AccTile& acc) {
            constexpr int B = decltype(bits_tag)::value;
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt)
#pragma unroll
                for (int ni = 0; ni < 4; ++ni)
#pragma unroll
                    for (int k = 0; k < 4; ++k) acc.v[mt][ni][k] = 0.0f;

            {
                uint4 a0 = (tok0 >= 0) ? __ldg(reinterpret_cast<const uint4*>(x_fp8 + xa0)) : make_uint4(0u, 0u, 0u, 0u);
                *reinterpret_cast<uint4*>(sA + br * 64 + swz64(br, c16)) = a0;
                if constexpr (M_TILES > 1) {
                    if (has_m1) {
                        uint4 a1 = (tok1 >= 0) ? __ldg(reinterpret_cast<const uint4*>(x_fp8 + xa1)) : make_uint4(0u, 0u, 0u, 0u);
                        *reinterpret_cast<uint4*>(sA + (64 + br) * 64 + swz64(64 + br, c16)) = a1;
                    }
                }
                const RawW3 pw0 = fetch_jangh_words<B>(w_packed, w_row_idx, wpr, 0, c16, valid_b);
                *reinterpret_cast<uint4*>(sB + br * 64 + swz64(br, c16)) = decode_jangh_words_fp8<B>(pw0, c16, valid_b, jlut);
                __syncthreads();
            }

            for (int k0 = 0; k0 < kHidden; k0 += 64) {
                const int kn = k0 + 64;
                uint4 na0 = make_uint4(0u, 0u, 0u, 0u), na1 = make_uint4(0u, 0u, 0u, 0u);
                RawW3 npw{0u, 0u, 0u};
                if (kn < kHidden) {
                    if (tok0 >= 0) na0 = __ldg(reinterpret_cast<const uint4*>(x_fp8 + xa0 + kn));
                    if constexpr (M_TILES > 1) {
                        if (has_m1 && tok1 >= 0) na1 = __ldg(reinterpret_cast<const uint4*>(x_fp8 + xa1 + kn));
                    }
                    npw = fetch_jangh_words<B>(w_packed, w_row_idx, wpr, kn, c16, valid_b);
                }

#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const int a_c16 = ks * 2 + ((lane >> 4) & 1);
                    uint32_t rb0[4], rb1[4];
                    const int b_r0 = wn * 32 + 0  + (lane & 15);
                    const int b_r1 = wn * 32 + 16 + (lane & 15);
                    ldmatrix_x4(rb0, sB + b_r0 * 64 + swz64(b_r0, a_c16));
                    ldmatrix_x4(rb1, sB + b_r1 * 64 + swz64(b_r1, a_c16));
                    {
                        uint32_t ra[4];
                        const int a_row = wm * 16 + (lane & 15);
                        ldmatrix_x4(ra, sA + a_row * 64 + swz64(a_row, a_c16));
                        mma_e4m3_acc(acc.v[0][0][0], acc.v[0][0][1], acc.v[0][0][2], acc.v[0][0][3], ra, rb0[0], rb0[2]);
                        mma_e4m3_acc(acc.v[0][1][0], acc.v[0][1][1], acc.v[0][1][2], acc.v[0][1][3], ra, rb0[1], rb0[3]);
                        mma_e4m3_acc(acc.v[0][2][0], acc.v[0][2][1], acc.v[0][2][2], acc.v[0][2][3], ra, rb1[0], rb1[2]);
                        mma_e4m3_acc(acc.v[0][3][0], acc.v[0][3][1], acc.v[0][3][2], acc.v[0][3][3], ra, rb1[1], rb1[3]);
                    }
                    if constexpr (M_TILES > 1) {
                        if (has_m1) {
                            uint32_t ra[4];
                            const int a_row = 64 + wm * 16 + (lane & 15);
                            ldmatrix_x4(ra, sA + a_row * 64 + swz64(a_row, a_c16));
                            mma_e4m3_acc(acc.v[1][0][0], acc.v[1][0][1], acc.v[1][0][2], acc.v[1][0][3], ra, rb0[0], rb0[2]);
                            mma_e4m3_acc(acc.v[1][1][0], acc.v[1][1][1], acc.v[1][1][2], acc.v[1][1][3], ra, rb0[1], rb0[3]);
                            mma_e4m3_acc(acc.v[1][2][0], acc.v[1][2][1], acc.v[1][2][2], acc.v[1][2][3], ra, rb1[0], rb1[2]);
                            mma_e4m3_acc(acc.v[1][3][0], acc.v[1][3][1], acc.v[1][3][2], acc.v[1][3][3], ra, rb1[1], rb1[3]);
                        }
                    }
                }
                __syncthreads();
                if (kn < kHidden) {
                    *reinterpret_cast<uint4*>(sA + br * 64 + swz64(br, c16)) = na0;
                    if constexpr (M_TILES > 1) {
                        if (has_m1) *reinterpret_cast<uint4*>(sA + (64 + br) * 64 + swz64(64 + br, c16)) = na1;
                    }
                    *reinterpret_cast<uint4*>(sB + br * 64 + swz64(br, c16)) = decode_jangh_words_fp8<B>(npw, c16, valid_b, jlut);
                    __syncthreads();
                }
            }
        };

        AccTile acc;
        run_gemm(std::integral_constant<int, GBITS>{}, g_packed, g_wpr, g_jlut, acc);
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            if (mt > 0 && !has_m1) break;
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r   = mt * 64 + wm * 16 + gid + mi * 8;
                const int tok = s_tok[r];
                if (tok >= 0) {
                    const float xs = x_sc[tok] * kInvFp8WScale;
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const int lc0 = wn * 32 + ni * 8 + t4 * 2;
#pragma unroll
                        for (int ci = 0; ci < 2; ++ci) {
                            const int lc  = lc0 + ci;
                            const int col = n0 + lc;
                            if (col < inter_loc) {
                                const size_t wrow = static_cast<size_t>(e) * inter_loc + col;
                                s_gate[r * 64 + lc] = acc.v[mt][ni][mi * 2 + ci] * xs * __half2float(__ldg(&g_sc[wrow]));
                            }
                        }
                    }
                }
            }
        }

        run_gemm(std::integral_constant<int, UBITS>{}, u_packed, u_wpr, u_jlut, acc);
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            if (mt > 0 && !has_m1) break;
#pragma unroll
            for (int mi = 0; mi < 2; ++mi) {
                const int r   = mt * 64 + wm * 16 + gid + mi * 8;
                const int tok = s_tok[r];
                if (tok >= 0) {
                    const float xs = x_sc[tok] * kInvFp8WScale;
#pragma unroll
                    for (int ni = 0; ni < 4; ++ni) {
                        const int lc0 = wn * 32 + ni * 8 + t4 * 2;
#pragma unroll
                        for (int ci = 0; ci < 2; ++ci) {
                            const int lc  = lc0 + ci;
                            const int col = n0 + lc;
                            if (col < inter_loc) {
                                const size_t wrow = static_cast<size_t>(e) * inter_loc + col;
                                const float uv = acc.v[mt][ni][mi * 2 + ci] * xs * __half2float(__ldg(&u_sc[wrow]));
                                s_gate[r * 64 + lc] = bailing_swiglu_f32(s_gate[r * 64 + lc], uv, swiglu_limit);
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
        for (int idx = tid; idx < mc * 8; idx += 256) {
            const int r  = idx >> 3;
            const int c8 = idx & 7;
            if (n0 + c8 * 8 < inter_loc) {
                const float4 f0 = *reinterpret_cast<const float4*>(s_gate + r * 64 + c8 * 8 + 0);
                const float4 f1 = *reinterpret_cast<const float4*>(s_gate + r * 64 + c8 * 8 + 4);
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(f0.z, f0.w);
                const __nv_bfloat162 b2 = __floats2bfloat162_rn(f1.x, f1.y);
                const __nv_bfloat162 b3 = __floats2bfloat162_rn(f1.z, f1.w);
                uint4 packed;
                packed.x = *reinterpret_cast<const uint32_t*>(&b0);
                packed.y = *reinterpret_cast<const uint32_t*>(&b1);
                packed.z = *reinterpret_cast<const uint32_t*>(&b2);
                packed.w = *reinterpret_cast<const uint32_t*>(&b3);
                *reinterpret_cast<uint4*>(mid_sorted + static_cast<size_t>(off0 + r) * inter_loc + n0 + c8 * 8) = packed;
            }
        }
        __syncthreads();
    }
}

// Persistent BM={64,128} x BN=64 Software-Pipelined FP8 TC JANGH Down + Weighted Combine prefill kernel!
template <int BITS, bool DET_OUT, int BM, int MIN_CTAS>
__global__ __launch_bounds__(256, MIN_CTAS)
void k_lmoe_pf_fp8_down_jangh(
    const uint8_t* __restrict__ x_fp8, const float* __restrict__ x_sc,
    const float*   __restrict__ route_w,
    const int32_t* __restrict__ sorted_pairs,
    const int32_t* __restrict__ tile_meta,
    const int32_t* __restrict__ tile_cnt,
    int32_t*       __restrict__ tile_ctr,
    const uint32_t* __restrict__ d_packed, const __half* __restrict__ d_sc,
    float*         __restrict__ dst_f32,
    int inter_loc, int top_k, bool x_is_sorted, const float2* steps = nullptr)
{
    constexpr int M_TILES = BM / 64;
    __shared__ alignas(16) uint8_t sA[BM * 64];
    __shared__ alignas(16) uint8_t sB[64 * 64];
    __shared__ alignas(16) float   s_ep[32 * 64];
    __shared__ int32_t s_pair[BM];
    __shared__ float   s_inv[BM];
    __shared__ float   s_sc[BM];
    __shared__ int32_t s_tidx;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 1, wn = warp & 1;
    const int gid = lane >> 2, t4 = lane & 3;
    const int br = tid >> 2, c16 = tid & 3;
    const int total_tiles = *tile_cnt;
    const int wpr = (inter_loc >> 5) * BITS;
    JanghFp8RegLut<BITS> d_jlut; d_jlut.init();

    for (;;) {
        if (tid == 0) s_tidx = atomicAdd(tile_ctr, 1);
        __syncthreads();
        const int ti = s_tidx;
        if (ti >= total_tiles) break;

        const int e = tile_meta[ti * 4 + 0], off0 = tile_meta[ti * 4 + 1];
        const int mc = tile_meta[ti * 4 + 2], n0 = tile_meta[ti * 4 + 3];
        const bool has_m1 = (M_TILES > 1 && mc > 64);
        if (tid < BM) {
            if (tid < mc) {
                const int p = sorted_pairs[off0 + tid];
                s_pair[tid] = p;
                if constexpr (!DET_OUT) s_inv[tid] = steps[p / top_k].y;
                s_sc[tid]   = x_sc[x_is_sorted ? (off0 + tid) : p] * kInvFp8WScale * route_w[p];
            } else {
                s_pair[tid] = -1;
                s_sc[tid]   = 0.0f;
            }
        }
        __syncthreads();

        float acc[M_TILES][4][4];
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt)
#pragma unroll
            for (int ni = 0; ni < 4; ++ni)
#pragma unroll
                for (int k = 0; k < 4; ++k) acc[mt][ni][k] = 0.0f;

        const int n_col = n0 + br;
        const bool valid_b = (n_col < kHidden);
        const size_t w_row_idx = static_cast<size_t>(e) * kHidden + n_col;
        const int p0 = s_pair[br];
        const int p1 = (M_TILES > 1 && has_m1) ? s_pair[64 + br] : -1;
        const size_t xa0 = (p0 >= 0) ? (static_cast<size_t>(x_is_sorted ? (off0 + br) : p0) * inter_loc + (c16 << 4)) : 0ULL;
        const size_t xa1 = (p1 >= 0) ? (static_cast<size_t>(x_is_sorted ? (off0 + 64 + br) : p1) * inter_loc + (c16 << 4)) : 0ULL;

        {
            uint4 a0 = (p0 >= 0) ? __ldg(reinterpret_cast<const uint4*>(x_fp8 + xa0)) : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(sA + br * 64 + swz64(br, c16)) = a0;
            if constexpr (M_TILES > 1) {
                if (has_m1) {
                    uint4 a1 = (p1 >= 0) ? __ldg(reinterpret_cast<const uint4*>(x_fp8 + xa1)) : make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(sA + (64 + br) * 64 + swz64(64 + br, c16)) = a1;
                }
            }
            const RawW3 pw0 = fetch_jangh_words<BITS>(d_packed, w_row_idx, wpr, 0, c16, valid_b);
            *reinterpret_cast<uint4*>(sB + br * 64 + swz64(br, c16)) = decode_jangh_words_fp8<BITS>(pw0, c16, valid_b, d_jlut);
            __syncthreads();
        }

        for (int k0 = 0; k0 < inter_loc; k0 += 64) {
            const int kn = k0 + 64;
            uint4 na0 = make_uint4(0u, 0u, 0u, 0u), na1 = make_uint4(0u, 0u, 0u, 0u);
            RawW3 npw{0u, 0u, 0u};
            if (kn < inter_loc) {
                if (p0 >= 0) na0 = __ldg(reinterpret_cast<const uint4*>(x_fp8 + xa0 + kn));
                if constexpr (M_TILES > 1) {
                    if (has_m1 && p1 >= 0) na1 = __ldg(reinterpret_cast<const uint4*>(x_fp8 + xa1 + kn));
                }
                npw = fetch_jangh_words<BITS>(d_packed, w_row_idx, wpr, kn, c16, valid_b);
            }

#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int a_c16 = ks * 2 + ((lane >> 4) & 1);
                uint32_t rb0[4], rb1[4];
                const int b_r0 = wn * 32 + 0  + (lane & 15);
                const int b_r1 = wn * 32 + 16 + (lane & 15);
                ldmatrix_x4(rb0, sB + b_r0 * 64 + swz64(b_r0, a_c16));
                ldmatrix_x4(rb1, sB + b_r1 * 64 + swz64(b_r1, a_c16));
                {
                    uint32_t ra[4];
                    const int a_row = wm * 16 + (lane & 15);
                    ldmatrix_x4(ra, sA + a_row * 64 + swz64(a_row, a_c16));
                    mma_e4m3_acc(acc[0][0][0], acc[0][0][1], acc[0][0][2], acc[0][0][3], ra, rb0[0], rb0[2]);
                    mma_e4m3_acc(acc[0][1][0], acc[0][1][1], acc[0][1][2], acc[0][1][3], ra, rb0[1], rb0[3]);
                    mma_e4m3_acc(acc[0][2][0], acc[0][2][1], acc[0][2][2], acc[0][2][3], ra, rb1[0], rb1[2]);
                    mma_e4m3_acc(acc[0][3][0], acc[0][3][1], acc[0][3][2], acc[0][3][3], ra, rb1[1], rb1[3]);
                }
                if constexpr (M_TILES > 1) {
                    if (has_m1) {
                        uint32_t ra[4];
                        const int a_row = 64 + wm * 16 + (lane & 15);
                        ldmatrix_x4(ra, sA + a_row * 64 + swz64(a_row, a_c16));
                        mma_e4m3_acc(acc[1][0][0], acc[1][0][1], acc[1][0][2], acc[1][0][3], ra, rb0[0], rb0[2]);
                        mma_e4m3_acc(acc[1][1][0], acc[1][1][1], acc[1][1][2], acc[1][1][3], ra, rb0[1], rb0[3]);
                        mma_e4m3_acc(acc[1][2][0], acc[1][2][1], acc[1][2][2], acc[1][2][3], ra, rb1[0], rb1[2]);
                        mma_e4m3_acc(acc[1][3][0], acc[1][3][1], acc[1][3][2], acc[1][3][3], ra, rb1[1], rb1[3]);
                    }
                }
            }
            __syncthreads();
            if (kn < inter_loc) {
                *reinterpret_cast<uint4*>(sA + br * 64 + swz64(br, c16)) = na0;
                if constexpr (M_TILES > 1) {
                    if (has_m1) *reinterpret_cast<uint4*>(sA + (64 + br) * 64 + swz64(64 + br, c16)) = na1;
                }
                *reinterpret_cast<uint4*>(sB + br * 64 + swz64(br, c16)) = decode_jangh_words_fp8<BITS>(npw, c16, valid_b, d_jlut);
                __syncthreads();
            }
        }

        for (int mt = 0; mt < M_TILES; ++mt) {
            if (mt * 64 >= mc) break;
            for (int half = 0; half < 2; ++half) {
                if (mt * 64 + half * 32 >= mc) break;
                if ((wm >> 1) == half) {
                    const int lr_base = (wm & 1) * 16 + gid;
#pragma unroll
                    for (int mi = 0; mi < 2; ++mi) {
                        const int lr = lr_base + mi * 8;
                        const int r  = mt * 64 + half * 32 + lr;
                        const float xs = s_sc[r];
#pragma unroll
                        for (int ni = 0; ni < 4; ++ni) {
                            const int lc0 = wn * 32 + ni * 8 + t4 * 2;
#pragma unroll
                            for (int ci = 0; ci < 2; ++ci) {
                                const int lc  = lc0 + ci;
                                const int col = n0 + lc;
                                const float sc_w = (col < kHidden) ? __half2float(__ldg(&d_sc[static_cast<size_t>(e) * kHidden + col])) : 0.0f;
                                s_ep[lr * 64 + lc] = acc[mt][ni][mi * 2 + ci] * xs * sc_w;
                            }
                        }
                    }
                }
                __syncthreads();
                for (int lr = warp; lr < 32; lr += 8) {
                    const int r = mt * 64 + half * 32 + lr;
                    const int p = s_pair[r];
                    if (p >= 0) {
                        if constexpr (DET_OUT) {
                            float* dst_row = dst_f32 + static_cast<size_t>(p) * kHidden + n0;
                            if (n0 + lane < kHidden)      dst_row[lane]      = s_ep[lr * 64 + lane];
                            if (n0 + lane + 32 < kHidden) dst_row[lane + 32] = s_ep[lr * 64 + lane + 32];
                        } else {
                            float* dst_row = dst_f32 + static_cast<size_t>(p / top_k) * kHidden + n0;
                            if (n0 + lane < kHidden)      atomicAdd(dst_row + lane, rintf(s_ep[lr * 64 + lane] * s_inv[r]));
                            if (n0 + lane + 32 < kHidden) atomicAdd(dst_row + lane + 32, rintf(s_ep[lr * 64 + lane + 32] * s_inv[r]));
                        }
                    }
                }
                __syncthreads();
            }
        }
    }
}

static void ensure_moe_smem_attrs() {}

} // namespace

bool MoeScratch::alloc(int max_m, int moe_loc) {
    destroy();
    max_tokens = max_m;
    max_pairs  = max_m * kTopK;
    max_tiles  = std::max(65536, max_pairs * 8);
    auto ok = [](cudaError_t e) { return e == cudaSuccess; };
    if (!ok(cudaMalloc(&d_router_logits, static_cast<size_t>(max_m) * kNumRoutedExperts * sizeof(float)))) return false;
    if (!ok(cudaMalloc(&d_route_ids,    static_cast<size_t>(max_pairs) * sizeof(int32_t)))) return false;
    if (!ok(cudaMalloc(&d_route_w,      static_cast<size_t>(max_pairs) * sizeof(float)))) return false;
    if (!ok(cudaMalloc(&d_exp_counts,   kNumRoutedExperts * sizeof(int32_t)))) return false;
    if (!ok(cudaMalloc(&d_exp_offsets,  (kNumRoutedExperts + 1) * sizeof(int32_t)))) return false;
    if (!ok(cudaMalloc(&d_sorted_pairs, static_cast<size_t>(max_pairs) * sizeof(int32_t)))) return false;
    if (!ok(cudaMalloc(&d_active_exps,  kNumRoutedExperts * sizeof(int32_t)))) return false;
    if (!ok(cudaMalloc(&d_num_active,   sizeof(int32_t)))) return false;
    if (!ok(cudaMalloc(&d_tile_meta,    static_cast<size_t>(max_tiles) * 4 * sizeof(int32_t)))) return false;
    if (!ok(cudaMalloc(&d_tile_cnt,     sizeof(int32_t)))) return false;
    if (!ok(cudaMalloc(&d_tile_ctr,     sizeof(int32_t)))) return false;
    if (!ok(cudaMalloc(&d_mid,          static_cast<size_t>(max_pairs) * moe_loc * sizeof(__nv_bfloat16)))) return false;
    // Hoisted pre-rotated FP32 inputs for M <= 16 (4.64 MiB total — 100% L2-resident!)
    if (!ok(cudaMalloc(&d_x_rot_g,      16ULL * kTopK * kHidden * sizeof(float)))) return false;
    if (!ok(cudaMalloc(&d_x_rot_u,      16ULL * kTopK * kHidden * sizeof(float)))) return false;
    if (!ok(cudaMalloc(&d_x_rot_d,      16ULL * kTopK * moe_loc * sizeof(float)))) return false;
    // Double buffer for Gate & Up prefill FP8 activations (when per-pair ocol/cs differ!)
    const size_t fp8_sz = std::max<size_t>(
        2ULL * static_cast<size_t>(max_pairs) * kHidden,
        static_cast<size_t>(max_pairs) * moe_loc);
    if (!ok(cudaMalloc(&d_x_fp8,        fp8_sz))) return false;
    if (!ok(cudaMalloc(&d_x_sc,         2ULL * static_cast<size_t>(max_pairs) * sizeof(float)))) return false;
    const int det_m = std::min(256, max_m);
    if (!ok(cudaMalloc(&d_pair_out,     static_cast<size_t>(det_m) * kTopK * kHidden * sizeof(float)))) return false;
    if (!ok(cudaMalloc(&d_out_f32,      static_cast<size_t>(max_m) * kHidden * sizeof(float)))) return false;
    if (!ok(cudaMalloc(&d_jangt_lut,    5ULL * 4096ULL * sizeof(uint16_t)))) return false;
    k_init_jangt_fp8_luts<<<16, 256>>>(
        d_jangt_lut,
        make_jangt_consts(2), make_jangt_consts(3), make_jangt_consts(4),
        make_jangt_consts(5), make_jangt_consts(6));
    cudaDeviceSynchronize();
    return true;
}

void MoeScratch::destroy() {
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(d_jangt_lut);
    freep(d_out_f32); freep(d_pair_out); freep(d_x_sc); freep(d_x_fp8);
    freep(d_x_rot_d); freep(d_x_rot_u); freep(d_x_rot_g);
    freep(d_rot_mid); freep(d_rot_in); freep(d_mid);
    freep(d_tile_ctr); freep(d_tile_cnt); freep(d_tile_meta);
    freep(d_num_active); freep(d_active_exps); freep(d_sorted_pairs);
    freep(d_exp_offsets); freep(d_exp_counts); freep(d_route_w); freep(d_route_ids); freep(d_router_logits);
}

void launch_ling33_moe(
    const __nv_bfloat16*  d_x,
    const int32_t*        d_route_ids,
    const float*          d_route_w,
    const MoeProjWeights& w_gate,
    const MoeProjWeights& w_up,
    const MoeProjWeights& w_down,
    __nv_bfloat16*        d_out,
    MoeScratch&           sc,
    int M, int top_k, float swiglu_limit,
    cudaStream_t stream)
{
    if (M <= 0) return;
    ensure_moe_smem_attrs();
    const int E = w_gate.E;
    const int inter_loc = w_gate.N;

    // ------------------------------------------------------------------------
    // REGIME 1: M == 1 ULTRA-FAST HOISTED BALANCED-WAVE DECODE (0 ATOMICS!)
    // ------------------------------------------------------------------------
    if (M == 1) {
        const int gu_gx = (inter_loc <= 640) ? 12 : ((inter_loc + 63) / 64); // 96 CTAs on TP=2 (2 CTAs/SM), 160 on TP=1!
        if (w_gate.meta.kind == kMoeJangt && w_up.meta.kind == kMoeJangt) {
            const dim3 gu_grid(gu_gx, top_k);
            const bool g_pp = (w_gate.cs != nullptr || w_gate.meta.ocol_w > 0);
            const bool u_pp = (w_up.cs != nullptr || w_up.meta.ocol_w > 0);
            const int prep_ctas = (g_pp || u_pp) ? top_k : 1;
            k_lmoe_prep_gu_jangt_f32<<<prep_ctas, 256, 0, stream>>>(
                d_x, d_route_ids,
                w_gate.su, w_gate.cs, w_gate.ocol, w_gate.meta.ocol_w,
                w_up.su, w_up.cs, w_up.ocol, w_up.meta.ocol_w,
                sc.d_x_rot_g, sc.d_x_rot_u, E, 1, top_k, top_k, g_pp, u_pp);
            const auto g_jc = make_jangt_consts(w_gate.meta.bits_x2);
            const auto u_jc = make_jangt_consts(w_up.meta.bits_x2);
            const int bx2 = (w_gate.meta.bits_x2 == w_up.meta.bits_x2) ? static_cast<int>(w_gate.meta.bits_x2) : 0;
            auto launch_m1_gu = [&](auto btag) {
                constexpr int B = decltype(btag)::value;
                k_lmoe_m1_gu_jangt<B><<<gu_grid, 256, 0, stream>>>(
                    d_x, sc.d_x_rot_g, sc.d_x_rot_u, d_route_ids,
                    w_gate.packed, w_gate.scale, w_gate.ocol,
                    reinterpret_cast<const __half*>(w_gate.wout), w_gate.words_per_row, w_gate.meta.ocol_w, g_jc,
                    w_up.packed, w_up.scale, w_up.ocol,
                    reinterpret_cast<const __half*>(w_up.wout), w_up.words_per_row, w_up.meta.ocol_w, u_jc,
                    sc.d_mid, E, inter_loc, top_k, swiglu_limit, g_pp, u_pp);
            };
            if (bx2 == 2)      launch_m1_gu(std::integral_constant<int, 2>{});
            else if (bx2 == 3) launch_m1_gu(std::integral_constant<int, 3>{});
            else if (bx2 == 4) launch_m1_gu(std::integral_constant<int, 4>{});
            else if (bx2 == 5) launch_m1_gu(std::integral_constant<int, 5>{});
            else if (bx2 == 6) launch_m1_gu(std::integral_constant<int, 6>{});
            else               launch_m1_gu(std::integral_constant<int, 0>{});
        } else {
            const dim3 gu_grid(gu_gx, top_k);
            k_lmoe_prep_jangh_f32<<<1, 256, 0, stream>>>(d_x, sc.d_x_rot_g, 1, kHidden);
            const int gb = w_gate.meta.bits_x2 / 2, ub = w_up.meta.bits_x2 / 2;
            const auto* gs = reinterpret_cast<const __half*>(w_gate.scale_f16);
            const auto* us = reinterpret_cast<const __half*>(w_up.scale_f16);
            if (gb == 2 && ub == 2)      k_lmoe_m1_gu_jangh<2, 2><<<gu_grid, 256, 0, stream>>>(sc.d_x_rot_g, d_route_ids, w_gate.packed, gs, w_up.packed, us, sc.d_mid, E, inter_loc, top_k, swiglu_limit);
            else if (gb == 3 && ub == 3) k_lmoe_m1_gu_jangh<3, 3><<<gu_grid, 256, 0, stream>>>(sc.d_x_rot_g, d_route_ids, w_gate.packed, gs, w_up.packed, us, sc.d_mid, E, inter_loc, top_k, swiglu_limit);
            else                         k_lmoe_m1_gu_jangh<4, 4><<<gu_grid, 256, 0, stream>>>(sc.d_x_rot_g, d_route_ids, w_gate.packed, gs, w_up.packed, us, sc.d_mid, E, inter_loc, top_k, swiglu_limit);
        }

        if (w_down.meta.kind == kMoeJangt) {
            k_lmoe_prep_down_jangt_f32<<<top_k, 256, 0, stream>>>(
                sc.d_mid, d_route_ids, w_down.su, w_down.cs, w_down.ocol, w_down.meta.ocol_w,
                sc.d_x_rot_d, E, inter_loc, top_k);
            const auto d_jc = make_jangt_consts(w_down.meta.bits_x2);
            const int bx2 = static_cast<int>(w_down.meta.bits_x2);
            auto launch_m1_dn = [&](auto btag) {
                constexpr int B = decltype(btag)::value;
                k_lmoe_m1_down_jangt<B><<<96, 256, 0, stream>>>(
                    sc.d_mid, sc.d_x_rot_d, d_route_ids, d_route_w,
                    w_down.packed, w_down.scale, w_down.ocol,
                    reinterpret_cast<const __half*>(w_down.wout), w_down.words_per_row, w_down.meta.ocol_w, d_jc,
                    d_out, E, inter_loc, top_k);
            };
            if (bx2 == 2)      launch_m1_dn(std::integral_constant<int, 2>{});
            else if (bx2 == 3) launch_m1_dn(std::integral_constant<int, 3>{});
            else if (bx2 == 4) launch_m1_dn(std::integral_constant<int, 4>{});
            else if (bx2 == 5) launch_m1_dn(std::integral_constant<int, 5>{});
            else if (bx2 == 6) launch_m1_dn(std::integral_constant<int, 6>{});
            else               launch_m1_dn(std::integral_constant<int, 0>{});
        } else {
            k_lmoe_prep_jangh_f32<<<top_k, 256, 0, stream>>>(sc.d_mid, sc.d_x_rot_d, top_k, inter_loc);
            const int db = w_down.meta.bits_x2 / 2;
            const auto* ds = reinterpret_cast<const __half*>(w_down.scale_f16);
            if (db == 2)      k_lmoe_m1_down_jangh<2><<<96, 256, 0, stream>>>(sc.d_x_rot_d, d_route_ids, d_route_w, w_down.packed, ds, d_out, E, inter_loc, top_k);
            else if (db == 3) k_lmoe_m1_down_jangh<3><<<96, 256, 0, stream>>>(sc.d_x_rot_d, d_route_ids, d_route_w, w_down.packed, ds, d_out, E, inter_loc, top_k);
            else              k_lmoe_m1_down_jangh<4><<<96, 256, 0, stream>>>(sc.d_x_rot_d, d_route_ids, d_route_w, w_down.packed, ds, d_out, E, inter_loc, top_k);
        }
        return;
    }

    const int total_pairs = M * top_k;
    if (M <= 256) {
        k_lmoe_group_pairs<<<1, 256, 0, stream>>>(
            d_route_ids, sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs,
            sc.d_active_exps, sc.d_num_active, E, total_pairs);
    } else {
        cudaMemsetAsync(sc.d_exp_counts, 0, static_cast<size_t>(E) * sizeof(int32_t), stream);
        k_lmoe_hist_mcta<<<64, 256, 0, stream>>>(d_route_ids, sc.d_exp_counts, E, total_pairs);
        k_lmoe_prefix_mcta<<<1, 256, 0, stream>>>(sc.d_exp_counts, sc.d_exp_offsets, sc.d_active_exps, sc.d_num_active, E);
        k_lmoe_scatter_mcta<<<64, 256, 0, stream>>>(d_route_ids, sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs, E, total_pairs);
    }

    // ------------------------------------------------------------------------
    // REGIME 2: M == 2..16 HOISTED WEIGHT-REUSING VERIFY (100% 0-ULP == M == 1!)
    // ------------------------------------------------------------------------
    if (M <= 16) {
        const int max_act = std::min(total_pairs, E);
        if (w_gate.meta.kind == kMoeJangt && w_up.meta.kind == kMoeJangt) {
            const dim3 gu_grid((inter_loc + 63) / 64, max_act);
            const bool g_pp = (w_gate.cs != nullptr || w_gate.meta.ocol_w > 0);
            const bool u_pp = (w_up.cs != nullptr || w_up.meta.ocol_w > 0);
            const int prep_ctas = (g_pp || u_pp) ? total_pairs : M;
            k_lmoe_prep_gu_jangt_f32<<<prep_ctas, 256, 0, stream>>>(
                d_x, d_route_ids,
                w_gate.su, w_gate.cs, w_gate.ocol, w_gate.meta.ocol_w,
                w_up.su, w_up.cs, w_up.ocol, w_up.meta.ocol_w,
                sc.d_x_rot_g, sc.d_x_rot_u, E, M, top_k, total_pairs, g_pp, u_pp);
            const auto g_jc = make_jangt_consts(w_gate.meta.bits_x2);
            const auto u_jc = make_jangt_consts(w_up.meta.bits_x2);
            const int bx2 = (w_gate.meta.bits_x2 == w_up.meta.bits_x2) ? static_cast<int>(w_gate.meta.bits_x2) : 0;
            auto launch_grp_gu = [&](auto btag) {
                constexpr int B = decltype(btag)::value;
                k_lmoe_grp_gu_jangt<B><<<gu_grid, 256, 0, stream>>>(
                    d_x, sc.d_x_rot_g, sc.d_x_rot_u,
                    sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs, sc.d_active_exps, sc.d_num_active,
                    w_gate.packed, w_gate.scale, w_gate.ocol,
                    reinterpret_cast<const __half*>(w_gate.wout), w_gate.words_per_row, w_gate.meta.ocol_w, g_jc,
                    w_up.packed, w_up.scale, w_up.ocol,
                    reinterpret_cast<const __half*>(w_up.wout), w_up.words_per_row, w_up.meta.ocol_w, u_jc,
                    sc.d_mid, inter_loc, top_k, swiglu_limit, g_pp, u_pp);
            };
            if (bx2 == 2)      launch_grp_gu(std::integral_constant<int, 2>{});
            else if (bx2 == 3) launch_grp_gu(std::integral_constant<int, 3>{});
            else if (bx2 == 4) launch_grp_gu(std::integral_constant<int, 4>{});
            else if (bx2 == 5) launch_grp_gu(std::integral_constant<int, 5>{});
            else if (bx2 == 6) launch_grp_gu(std::integral_constant<int, 6>{});
            else               launch_grp_gu(std::integral_constant<int, 0>{});
        } else {
            const dim3 gu_grid((inter_loc + 31) / 32, max_act);
            k_lmoe_prep_jangh_f32<<<M, 256, 0, stream>>>(d_x, sc.d_x_rot_g, M, kHidden);
            const int gb = w_gate.meta.bits_x2 / 2, ub = w_up.meta.bits_x2 / 2;
            const auto* gs = reinterpret_cast<const __half*>(w_gate.scale_f16);
            const auto* us = reinterpret_cast<const __half*>(w_up.scale_f16);
            if (gb == 2 && ub == 2)      k_lmoe_grp_gu_jangh<2, 2><<<gu_grid, 256, 0, stream>>>(sc.d_x_rot_g, sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs, sc.d_active_exps, sc.d_num_active, w_gate.packed, gs, w_up.packed, us, sc.d_mid, inter_loc, top_k, swiglu_limit);
            else if (gb == 3 && ub == 3) k_lmoe_grp_gu_jangh<3, 3><<<gu_grid, 256, 0, stream>>>(sc.d_x_rot_g, sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs, sc.d_active_exps, sc.d_num_active, w_gate.packed, gs, w_up.packed, us, sc.d_mid, inter_loc, top_k, swiglu_limit);
            else                         k_lmoe_grp_gu_jangh<4, 4><<<gu_grid, 256, 0, stream>>>(sc.d_x_rot_g, sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs, sc.d_active_exps, sc.d_num_active, w_gate.packed, gs, w_up.packed, us, sc.d_mid, inter_loc, top_k, swiglu_limit);
        }

        const dim3 dn_grid((kHidden + 127) / 128, max_act);
        if (w_down.meta.kind == kMoeJangt) {
            k_lmoe_prep_down_jangt_f32<<<total_pairs, 256, 0, stream>>>(
                sc.d_mid, d_route_ids, w_down.su, w_down.cs, w_down.ocol, w_down.meta.ocol_w,
                sc.d_x_rot_d, E, inter_loc, total_pairs);
            const auto d_jc = make_jangt_consts(w_down.meta.bits_x2);
            const int bx2 = static_cast<int>(w_down.meta.bits_x2);
            auto launch_grp_dn = [&](auto btag) {
                constexpr int B = decltype(btag)::value;
                k_lmoe_grp_down_jangt<B><<<dn_grid, 256, 0, stream>>>(
                    sc.d_mid, sc.d_x_rot_d, d_route_w,
                    sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs, sc.d_active_exps, sc.d_num_active,
                    w_down.packed, w_down.scale, w_down.ocol,
                    reinterpret_cast<const __half*>(w_down.wout), w_down.words_per_row, w_down.meta.ocol_w, d_jc,
                    sc.d_pair_out, inter_loc);
            };
            if (bx2 == 2)      launch_grp_dn(std::integral_constant<int, 2>{});
            else if (bx2 == 3) launch_grp_dn(std::integral_constant<int, 3>{});
            else if (bx2 == 4) launch_grp_dn(std::integral_constant<int, 4>{});
            else if (bx2 == 5) launch_grp_dn(std::integral_constant<int, 5>{});
            else if (bx2 == 6) launch_grp_dn(std::integral_constant<int, 6>{});
            else               launch_grp_dn(std::integral_constant<int, 0>{});
        } else {
            k_lmoe_prep_jangh_f32<<<total_pairs, 256, 0, stream>>>(sc.d_mid, sc.d_x_rot_d, total_pairs, inter_loc);
            const int db = w_down.meta.bits_x2 / 2;
            const auto* ds = reinterpret_cast<const __half*>(w_down.scale_f16);
            if (db == 2)      k_lmoe_grp_down_jangh<2><<<dn_grid, 256, 0, stream>>>(sc.d_x_rot_d, d_route_w, sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs, sc.d_active_exps, sc.d_num_active, w_down.packed, ds, sc.d_pair_out, inter_loc);
            else if (db == 3) k_lmoe_grp_down_jangh<3><<<dn_grid, 256, 0, stream>>>(sc.d_x_rot_d, d_route_w, sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs, sc.d_active_exps, sc.d_num_active, w_down.packed, ds, sc.d_pair_out, inter_loc);
            else              k_lmoe_grp_down_jangh<4><<<dn_grid, 256, 0, stream>>>(sc.d_x_rot_d, d_route_w, sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs, sc.d_active_exps, sc.d_num_active, w_down.packed, ds, sc.d_pair_out, inter_loc);
        }
        k_lmoe_det_sum<<<dim3(kHidden / 256, M), 256, 0, stream>>>(sc.d_pair_out, d_route_ids, d_out, M, E, top_k);
        return;
    }

    // ------------------------------------------------------------------------
    // REGIME 3: M > 16 EXTREME BLACKWELL FP8 TENSOR CORE PREFILL (JANGT + JANGH!)
    //   Adaptive BM=64 or BM=128 x BN=64 persistent work-stealing CTAs,
    //   0 SMEM LUT bank conflicts, 0 scalar fallbacks, 0 spills!
    // ------------------------------------------------------------------------
    const bool use_det   = (M <= 256 && sc.d_pair_out != nullptr);
    const bool use_bm128 = (!use_det) && (total_pairs > E * 32);
    if (use_bm128) {
        k_lmoe_build_tiles<128, 64><<<1, 256, 0, stream>>>(
            sc.d_exp_offsets, sc.d_active_exps, sc.d_num_active,
            sc.d_tile_meta, sc.d_tile_cnt, sc.d_tile_ctr, inter_loc, sc.max_tiles);
    } else {
        k_lmoe_build_tiles<64, 64><<<1, 256, 0, stream>>>(
            sc.d_exp_offsets, sc.d_active_exps, sc.d_num_active,
            sc.d_tile_meta, sc.d_tile_cnt, sc.d_tile_ctr, inter_loc, sc.max_tiles);
    }

    constexpr bool mid_is_sorted = true;
    const int gu_ctas = use_bm128 ? 96 : 144;
    if (w_gate.meta.kind == kMoeJangt && w_up.meta.kind == kMoeJangt) {
        const bool g_pp = (w_gate.cs != nullptr || w_gate.meta.ocol_w > 0);
        const bool u_pp = (w_up.cs != nullptr || w_up.meta.ocol_w > 0);
        const int g_rows = g_pp ? total_pairs : M;
        const int u_rows = u_pp ? total_pairs : M;
        uint8_t* x_fp8_g = sc.d_x_fp8;
        uint8_t* x_fp8_u = sc.d_x_fp8 + static_cast<size_t>(g_rows) * kHidden;
        float*   x_sc_g  = sc.d_x_sc;
        float*   x_sc_u  = sc.d_x_sc + g_rows;

        if (!g_pp && !u_pp) {
            k_lmoe_pf_prep_gu_jangt_fp8<<<M, 256, 0, stream>>>(
                d_x, w_gate.su, w_up.su, x_fp8_g, x_sc_g, x_fp8_u, x_sc_u, M, kHidden);
        } else {
            k_lmoe_pf_prep_jangt_fp8<256, kHidden><<<g_rows, 256, 0, stream>>>(
                d_x, d_route_ids, g_pp ? sc.d_sorted_pairs : nullptr,
                w_gate.su, g_pp ? w_gate.cs : nullptr, g_pp ? w_gate.ocol : nullptr,
                x_fp8_g, x_sc_g, g_rows, kHidden, top_k, g_pp ? w_gate.meta.ocol_w : 0, g_pp, false);
            k_lmoe_pf_prep_jangt_fp8<256, kHidden><<<u_rows, 256, 0, stream>>>(
                d_x, d_route_ids, u_pp ? sc.d_sorted_pairs : nullptr,
                w_up.su, u_pp ? w_up.cs : nullptr, u_pp ? w_up.ocol : nullptr,
                x_fp8_u, x_sc_u, u_rows, kHidden, top_k, u_pp ? w_up.meta.ocol_w : 0, u_pp, false);
        }

        const auto g_jc = make_jangt_consts(w_gate.meta.bits_x2);
        const auto u_jc = make_jangt_consts(w_up.meta.bits_x2);
        const int gu_rate = (w_gate.meta.bits_x2 == w_up.meta.bits_x2) ? jangt_rate_idx(w_gate.meta.bits_x2) : 5;
        auto launch_gu = [&](auto rtag) {
            constexpr int R = decltype(rtag)::value;
            if (use_bm128) {
                k_lmoe_pf_fp8_gu_jangt<R, 128, 2><<<gu_ctas, 256, 0, stream>>>(
                    x_fp8_g, x_sc_g, x_fp8_u, x_sc_u, d_x, sc.d_sorted_pairs,
                    sc.d_tile_meta, sc.d_tile_cnt, sc.d_tile_ctr,
                    w_gate.packed, w_gate.scale, w_gate.ocol, reinterpret_cast<const __half*>(w_gate.wout),
                    w_gate.words_per_row, w_gate.meta.ocol_w, g_jc,
                    w_up.packed, w_up.scale, w_up.ocol, reinterpret_cast<const __half*>(w_up.wout),
                    w_up.words_per_row, w_up.meta.ocol_w, u_jc,
                    sc.d_mid, inter_loc, top_k, swiglu_limit, g_pp, u_pp);
            } else {
                k_lmoe_pf_fp8_gu_jangt<R, 64, 3><<<gu_ctas, 256, 0, stream>>>(
                    x_fp8_g, x_sc_g, x_fp8_u, x_sc_u, d_x, sc.d_sorted_pairs,
                    sc.d_tile_meta, sc.d_tile_cnt, sc.d_tile_ctr,
                    w_gate.packed, w_gate.scale, w_gate.ocol, reinterpret_cast<const __half*>(w_gate.wout),
                    w_gate.words_per_row, w_gate.meta.ocol_w, g_jc,
                    w_up.packed, w_up.scale, w_up.ocol, reinterpret_cast<const __half*>(w_up.wout),
                    w_up.words_per_row, w_up.meta.ocol_w, u_jc,
                    sc.d_mid, inter_loc, top_k, swiglu_limit, g_pp, u_pp);
            }
        };
        if (gu_rate == 0)      launch_gu(std::integral_constant<int, 0>{});
        else if (gu_rate == 1) launch_gu(std::integral_constant<int, 1>{});
        else if (gu_rate == 2) launch_gu(std::integral_constant<int, 2>{});
        else if (gu_rate == 3) launch_gu(std::integral_constant<int, 3>{});
        else if (gu_rate == 4) launch_gu(std::integral_constant<int, 4>{});
        else                   launch_gu(std::integral_constant<int, 5>{});
    } else {
        k_lmoe_pf_prep_jangh_fp8<<<M, 256, 0, stream>>>(d_x, sc.d_x_fp8, sc.d_x_sc, M, kHidden);
        const int gb = w_gate.meta.bits_x2 / 2;
        const auto* gs = reinterpret_cast<const __half*>(w_gate.scale_f16);
        const auto* us = reinterpret_cast<const __half*>(w_up.scale_f16);
        auto launch_jh_gu = [&](auto btag) {
            constexpr int B = decltype(btag)::value;
            if (use_bm128) {
                k_lmoe_pf_fp8_gu_jangh<B, B, 128, 2><<<gu_ctas, 256, 0, stream>>>(
                    sc.d_x_fp8, sc.d_x_sc, sc.d_sorted_pairs, sc.d_tile_meta, sc.d_tile_cnt, sc.d_tile_ctr,
                    w_gate.packed, gs, w_up.packed, us, sc.d_mid, inter_loc, top_k, swiglu_limit);
            } else {
                k_lmoe_pf_fp8_gu_jangh<B, B, 64, 3><<<gu_ctas, 256, 0, stream>>>(
                    sc.d_x_fp8, sc.d_x_sc, sc.d_sorted_pairs, sc.d_tile_meta, sc.d_tile_cnt, sc.d_tile_ctr,
                    w_gate.packed, gs, w_up.packed, us, sc.d_mid, inter_loc, top_k, swiglu_limit);
            }
        };
        if (gb == 2)      launch_jh_gu(std::integral_constant<int, 2>{});
        else if (gb == 3) launch_jh_gu(std::integral_constant<int, 3>{});
        else              launch_jh_gu(std::integral_constant<int, 4>{});
    }

    // 3b. Down Projection + Weighted Combine (L2-pinned N_GRP=8 tile ordering: 8.4 MiB dst_f32 L2 working set + 8x x_fp8 reuse!)
    if (use_bm128) {
        k_lmoe_build_tiles<128, 64, 8><<<1, 256, 0, stream>>>(
            sc.d_exp_offsets, sc.d_active_exps, sc.d_num_active,
            sc.d_tile_meta, sc.d_tile_cnt, sc.d_tile_ctr, kHidden, sc.max_tiles);
    } else {
        k_lmoe_build_tiles<64, 64, 8><<<1, 256, 0, stream>>>(
            sc.d_exp_offsets, sc.d_active_exps, sc.d_num_active,
            sc.d_tile_meta, sc.d_tile_cnt, sc.d_tile_ctr, kHidden, sc.max_tiles);
    }

    float* dst_f32 = use_det ? sc.d_pair_out : sc.d_out_f32;
    if (!use_det) cudaMemsetAsync(sc.d_out_f32, 0, static_cast<size_t>(M) * kHidden * sizeof(float), stream);

    // Gate/up finished on this stream. Down uses at most max_pairs*K
    // bytes at the start of the double FP8 buffer. Reuse the tail for a
    // float2 per token and a float per pair. No new device allocation.
    static_assert(kMoeInter + sizeof(float2) + sizeof(float) <= 2 * kHidden);
    auto* steps = reinterpret_cast<float2*>(sc.d_x_fp8 + static_cast<size_t>(sc.max_pairs) * kMoeInter);
    auto prepare_steps = [&](bool sorted) {
        float* bounds = reinterpret_cast<float*>(steps + M);
        k_lmoe_pair_bounds<<<E, 256, 0, stream>>>(
            sc.d_exp_offsets, sc.d_sorted_pairs, d_route_w, sc.d_x_fp8, sc.d_x_sc, sc.d_mid,
            w_down.scale, reinterpret_cast<const __half*>(w_down.scale_f16), w_down.ocol,
            reinterpret_cast<const __half*>(w_down.wout), w_down.meta.ocol_w, inter_loc, sorted, bounds);
        k_lmoe_sum_steps<<<(M + 255) / 256, 256, 0, stream>>>(bounds, d_route_ids, E, M, top_k, steps);
    };

    const int dn_ctas = (use_bm128 || use_det) ? 96 : 144;
    if (w_down.meta.kind == kMoeJangt) {
        if (inter_loc <= 640) {
            k_lmoe_pf_prep_jangt_fp8<160, 640><<<total_pairs, 160, 0, stream>>>(
                sc.d_mid, d_route_ids, sc.d_sorted_pairs,
                w_down.su, w_down.cs, w_down.ocol,
                sc.d_x_fp8, sc.d_x_sc, total_pairs, inter_loc, 1, w_down.meta.ocol_w, true, mid_is_sorted);
        } else {
            k_lmoe_pf_prep_jangt_fp8<256, kHidden><<<total_pairs, 256, 0, stream>>>(
                sc.d_mid, d_route_ids, sc.d_sorted_pairs,
                w_down.su, w_down.cs, w_down.ocol,
                sc.d_x_fp8, sc.d_x_sc, total_pairs, inter_loc, 1, w_down.meta.ocol_w, true, mid_is_sorted);
        }
        const auto d_jc = make_jangt_consts(w_down.meta.bits_x2);
        const int dn_rate = jangt_rate_idx(w_down.meta.bits_x2);
        auto launch_dn = [&](auto rtag) {
            constexpr int R = decltype(rtag)::value;
            if (use_det) {
                k_lmoe_pf_fp8_down_jangt<R, true, 64, 2><<<dn_ctas, 256, 0, stream>>>(
                    sc.d_x_fp8, sc.d_x_sc, sc.d_mid, d_route_w, sc.d_sorted_pairs,
                    sc.d_tile_meta, sc.d_tile_cnt, sc.d_tile_ctr,
                    w_down.packed, w_down.scale, w_down.ocol, reinterpret_cast<const __half*>(w_down.wout),
                    w_down.words_per_row, w_down.meta.ocol_w, d_jc, dst_f32, inter_loc, top_k);
            } else if (use_bm128) {
                prepare_steps(true);
                k_lmoe_pf_fp8_down_jangt<R, false, 128, 2><<<dn_ctas, 256, 0, stream>>>(
                    sc.d_x_fp8, sc.d_x_sc, sc.d_mid, d_route_w, sc.d_sorted_pairs,
                    sc.d_tile_meta, sc.d_tile_cnt, sc.d_tile_ctr,
                    w_down.packed, w_down.scale, w_down.ocol, reinterpret_cast<const __half*>(w_down.wout),
                    w_down.words_per_row, w_down.meta.ocol_w, d_jc, dst_f32, inter_loc, top_k, steps);
            } else {
                prepare_steps(true);
                k_lmoe_pf_fp8_down_jangt<R, false, 64, 3><<<dn_ctas, 256, 0, stream>>>(
                    sc.d_x_fp8, sc.d_x_sc, sc.d_mid, d_route_w, sc.d_sorted_pairs,
                    sc.d_tile_meta, sc.d_tile_cnt, sc.d_tile_ctr,
                    w_down.packed, w_down.scale, w_down.ocol, reinterpret_cast<const __half*>(w_down.wout),
                    w_down.words_per_row, w_down.meta.ocol_w, d_jc, dst_f32, inter_loc, top_k, steps);
            }
        };
        if (dn_rate == 0)      launch_dn(std::integral_constant<int, 0>{});
        else if (dn_rate == 1) launch_dn(std::integral_constant<int, 1>{});
        else if (dn_rate == 2) launch_dn(std::integral_constant<int, 2>{});
        else if (dn_rate == 3) launch_dn(std::integral_constant<int, 3>{});
        else if (dn_rate == 4) launch_dn(std::integral_constant<int, 4>{});
        else                   launch_dn(std::integral_constant<int, 5>{});
    } else {
        k_lmoe_pf_prep_jangh_fp8<<<total_pairs, 256, 0, stream>>>(
            sc.d_mid, sc.d_x_fp8, sc.d_x_sc, total_pairs, inter_loc);
        const int db = w_down.meta.bits_x2 / 2;
        const auto* ds = reinterpret_cast<const __half*>(w_down.scale_f16);
        auto launch_jh = [&](auto bits_tag) {
            constexpr int B = decltype(bits_tag)::value;
            if (use_det) {
                k_lmoe_pf_fp8_down_jangh<B, true, 64, 3><<<dn_ctas, 256, 0, stream>>>(
                    sc.d_x_fp8, sc.d_x_sc, d_route_w, sc.d_sorted_pairs,
                    sc.d_tile_meta, sc.d_tile_cnt, sc.d_tile_ctr,
                    w_down.packed, ds, dst_f32, inter_loc, top_k, mid_is_sorted);
            } else if (use_bm128) {
                prepare_steps(mid_is_sorted);
                k_lmoe_pf_fp8_down_jangh<B, false, 128, 2><<<dn_ctas, 256, 0, stream>>>(
                    sc.d_x_fp8, sc.d_x_sc, d_route_w, sc.d_sorted_pairs,
                    sc.d_tile_meta, sc.d_tile_cnt, sc.d_tile_ctr,
                    w_down.packed, ds, dst_f32, inter_loc, top_k, mid_is_sorted, steps);
            } else {
                prepare_steps(mid_is_sorted);
                k_lmoe_pf_fp8_down_jangh<B, false, 64, 3><<<dn_ctas, 256, 0, stream>>>(
                    sc.d_x_fp8, sc.d_x_sc, d_route_w, sc.d_sorted_pairs,
                    sc.d_tile_meta, sc.d_tile_cnt, sc.d_tile_ctr,
                    w_down.packed, ds, dst_f32, inter_loc, top_k, mid_is_sorted, steps);
            }
        };
        if (db == 2)      launch_jh(std::integral_constant<int, 2>{});
        else if (db == 3) launch_jh(std::integral_constant<int, 3>{});
        else              launch_jh(std::integral_constant<int, 4>{});
    }

    if (use_det) {
        k_lmoe_det_sum<<<dim3(kHidden / 256, M), 256, 0, stream>>>(sc.d_pair_out, d_route_ids, d_out, M, E, top_k);
    } else {
        const size_t n_out = static_cast<size_t>(M) * kHidden;
        k_lmoe_cast_f32_bf16<<<static_cast<unsigned>((n_out + 255) / 256), 256, 0, stream>>>(sc.d_out_f32, d_out, n_out, steps);
    }
}

} // namespace ling33::kernels

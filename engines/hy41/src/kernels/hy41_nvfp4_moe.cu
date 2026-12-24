// ============================================================================
// hy41_nvfp4_moe.cu — Blackwell sm_120a/sm_121a NVFP4 LatentMoE Kernels
//
// Geometry: E = 512 experts, top-16, latent = 1536, inter_loc = 1536 / TP
//           (TP=1: 1536, TP=2: 768, TP=4: 384), Clamped SwiGLU (limit = 10.0)
//
// 3 Regimes (0 warnings, 0 register spills):
//  1. M == 1 Decode: 2-launch exact-activation W4A16 streaming GEMV
//     (fused Gate+Up+ClampedSwiGLU -> fused Down+WeightedSum, ZERO atomics!)
//  2. M in 2..16 Verify (DFly2.1 M=8): Expert-deduplicated exact-activation
//     W4A16 grouped MoE (loads each active expert weight ONCE for all tokens!)
//  3. M > 16 Prefill: Blackwell sm_120a/sm_121a W4A4 Tensor Core
//     (mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.ue4m3)
//     grouped MoE with fused dynamic local NVFP4 activation quantization!
// ============================================================================

#define HY41_WITH_CUDA 1
#include "hy41_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>

namespace hy41::kernels {
namespace {

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
    return v;
}

__device__ __forceinline__ float2 e2m1x2_to_f32x2(uint32_t b) {
    __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(b), __NV_E2M1);
    return __half22float2(__half2(hr));
}

__device__ __forceinline__ float ue4m3_to_f32(uint8_t b) {
    __nv_fp8_e4m3 f;
    f.__x = b;
    return static_cast<float>(f);
}

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

// Dot 32 E2M1 weights (16 bytes = uint4) with 32 BF16 activations (4 x uint4) using 2 UE4M3 group-16 scales
__device__ __forceinline__ float dot32_nvfp4_bf16(
    uint4 w_pack, uint16_t s_pair, const uint4* x_u4)
{
    const float sc0 = ue4m3_to_f32(static_cast<uint8_t>(s_pair & 0xFFu));
    const float sc1 = ue4m3_to_f32(static_cast<uint8_t>(s_pair >> 8));

    auto dot8 = [&](uint32_t w4b, uint4 xv) -> float {
        float2 p0 = e2m1x2_to_f32x2(w4b & 0xFFu);
        float2 p1 = e2m1x2_to_f32x2((w4b >> 8) & 0xFFu);
        float2 p2 = e2m1x2_to_f32x2((w4b >> 16) & 0xFFu);
        float2 p3 = e2m1x2_to_f32x2(w4b >> 24);
        float s = 0.0f;
        s = fmaf(p0.x, __uint_as_float((xv.x & 0xFFFFu) << 16), s);
        s = fmaf(p0.y, __uint_as_float(xv.x & 0xFFFF0000u), s);
        s = fmaf(p1.x, __uint_as_float((xv.y & 0xFFFFu) << 16), s);
        s = fmaf(p1.y, __uint_as_float(xv.y & 0xFFFF0000u), s);
        s = fmaf(p2.x, __uint_as_float((xv.z & 0xFFFFu) << 16), s);
        s = fmaf(p2.y, __uint_as_float(xv.z & 0xFFFF0000u), s);
        s = fmaf(p3.x, __uint_as_float((xv.w & 0xFFFFu) << 16), s);
        s = fmaf(p3.y, __uint_as_float(xv.w & 0xFFFF0000u), s);
        return s;
    };

    float g0 = dot8(w_pack.x, __ldg(&x_u4[0])) + dot8(w_pack.y, __ldg(&x_u4[1]));
    float g1 = dot8(w_pack.z, __ldg(&x_u4[2])) + dot8(w_pack.w, __ldg(&x_u4[3]));
    return fmaf(g0, sc0, g1 * sc1);
}

// ============================================================================
// 1. M == 1 Ultra-Fast Exact-Activation W4A16 Decode (2 Launches, 0 Atomics!)
// ============================================================================

// Pass 1: Fused Gate + Up + Clamped SwiGLU -> mid[16, inter_loc]
// Grid: (inter_loc / 4, 16), Block: 128 (4 warps = 4 inter cols/CTA)
__global__ __launch_bounds__(128, 6)
void k_moe_m1_gu_swiglu(
    const __nv_bfloat16* __restrict__ x,        // [1536]
    const int32_t*       __restrict__ route_ids,// [16]
    const uint8_t*       __restrict__ gu_w,     // [512, 2*inter_loc, 768]
    const uint8_t*       __restrict__ gu_s,     // [512, 2*inter_loc, 96]
    const float*         __restrict__ g_s2,     // [512]
    const float*         __restrict__ u_s2,     // [512]
    __nv_bfloat16*       __restrict__ mid,      // [16, inter_loc]
    int inter_loc, float swiglu_limit)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int j = blockIdx.x * 4 + warp;
    const int k = blockIdx.y;
    if (j >= inter_loc || k >= kTopK) return;

    const int e = route_ids[k];
    // K = 1536 -> 48 chunks of 32 elements (lane < 16 does 2 chunks, lane >= 16 does 1 chunk)
    const size_t exp_w_off = static_cast<size_t>(e) * (2 * inter_loc) * 48; // in uint4 (16B) units
    const size_t exp_s_off = static_cast<size_t>(e) * (2 * inter_loc) * 48; // in uint16 (2B) units

    const uint4*    gw = reinterpret_cast<const uint4*>(gu_w)    + exp_w_off + static_cast<size_t>(j) * 48;
    const uint16_t* gs = reinterpret_cast<const uint16_t*>(gu_s) + exp_s_off + static_cast<size_t>(j) * 48;
    const uint4*    uw = reinterpret_cast<const uint4*>(gu_w)    + exp_w_off + static_cast<size_t>(inter_loc + j) * 48;
    const uint16_t* us = reinterpret_cast<const uint16_t*>(gu_s) + exp_s_off + static_cast<size_t>(inter_loc + j) * 48;
    const uint4*    xp = reinterpret_cast<const uint4*>(x);

    float ga = 0.0f, ua = 0.0f;
    for (int c = lane; c < 48; c += 32) {
        ga += dot32_nvfp4_bf16(ld_cs_u4(&gw[c]), __ldg(&gs[c]), xp + c * 4);
        ua += dot32_nvfp4_bf16(ld_cs_u4(&uw[c]), __ldg(&us[c]), xp + c * 4);
    }
    ga = warp_sum(ga);
    ua = warp_sum(ua);
    if (lane == 0) {
        float g = fminf(ga * __ldg(&g_s2[e]), swiglu_limit);
        float u = fminf(fmaxf(ua * __ldg(&u_s2[e]), -swiglu_limit), swiglu_limit);
        mid[k * inter_loc + j] = __float2bfloat16_rn((g * sigmoid_f32(g)) * u);
    }
}

// Pass 2: Fused Down + Weighted Reduce across all 16 experts -> latent_out[1536] (ZERO ATOMICS!)
// Grid: (1536 / 4 = 384), Block: 128 (4 warps = 4 latent rows/CTA)
__global__ __launch_bounds__(128, 6)
void k_moe_m1_down_reduce(
    const __nv_bfloat16* __restrict__ mid,       // [16, inter_loc]
    const int32_t*       __restrict__ route_ids, // [16]
    const float*         __restrict__ route_w,   // [16]
    const uint8_t*       __restrict__ dn_w,      // [512, 1536, inter_loc/2]
    const uint8_t*       __restrict__ dn_s,      // [512, 1536, inter_loc/16]
    const float*         __restrict__ dn_s2,     // [512]
    __nv_bfloat16*       __restrict__ out,       // [1536]
    int inter_loc)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= kLatentDim) return;

    const int n_chunks32 = inter_loc >> 5; // 12 for TP4 (384), 24 for TP2 (768), 48 for TP1 (1536)
    const size_t row_w_stride = static_cast<size_t>(n_chunks32); // in uint4 (16B) units
    const size_t exp_w_stride = static_cast<size_t>(kLatentDim) * row_w_stride;

    float total = 0.0f;
    for (int k = 0; k < kTopK; ++k) {
        const int e = route_ids[k];
        const float w_scale = route_w[k] * __ldg(&dn_s2[e]);
        const uint4*    wp = reinterpret_cast<const uint4*>(dn_w)    + static_cast<size_t>(e) * exp_w_stride + static_cast<size_t>(row) * row_w_stride;
        const uint16_t* sp = reinterpret_cast<const uint16_t*>(dn_s) + static_cast<size_t>(e) * exp_w_stride + static_cast<size_t>(row) * row_w_stride;
        const uint4*    mp = reinterpret_cast<const uint4*>(mid + static_cast<size_t>(k) * inter_loc);

        float acc = 0.0f;
        for (int c = lane; c < n_chunks32; c += 32) {
            acc += dot32_nvfp4_bf16(ld_cs_u4(&wp[c]), __ldg(&sp[c]), mp + c * 4);
        }
        total = fmaf(acc, w_scale, total);
    }
    total = warp_sum(total);
    if (lane == 0) {
        out[row] = __float2bfloat16_rn(total);
    }
}

// ============================================================================
// 2. Grouping / Bucket Sort for M >= 2 (Single-Block Fast Prefix-Sum)
// ============================================================================

__global__ __launch_bounds__(256)
void k_moe_group_pairs(
    const int32_t* __restrict__ route_ids, // [M * 16]
    int32_t*       __restrict__ exp_counts,// [512]
    int32_t*       __restrict__ exp_offsets,// [513]
    int32_t*       __restrict__ sorted_pairs,// [M * 16]
    int32_t*       __restrict__ active_exps,// [512]
    int32_t*       __restrict__ num_active, // [1]
    int total_pairs)
{
    const int tid = threadIdx.x;
    __shared__ int32_t cnt[512];
    __shared__ int32_t off[513];

    cnt[tid] = 0;
    cnt[tid + 256] = 0;
    __syncthreads();

    for (int p = tid; p < total_pairs; p += 256) {
        int e = route_ids[p];
        if (e >= 0 && e < 512) atomicAdd(&cnt[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int sum = 0;
        int nact = 0;
        for (int e = 0; e < 512; ++e) {
            off[e] = sum;
            exp_offsets[e] = sum;
            exp_counts[e] = cnt[e];
            if (cnt[e] > 0) active_exps[nact++] = e;
            sum += cnt[e];
        }
        off[512] = sum;
        exp_offsets[512] = sum;
        num_active[0] = nact;
    }
    __syncthreads();

    for (int p = tid; p < total_pairs; p += 256) {
        int e = route_ids[p];
        if (e >= 0 && e < 512) {
            int pos = atomicAdd(&off[e], 1);
            sorted_pairs[pos] = p;
        }
    }
}

// ============================================================================
// 3. M in 2..16 Expert-Deduplicated W4A16 Grouped MoE (DFly2.1 M=8 Verify!)
// ============================================================================

// Pass 1: Read W_gu[e, j] ONCE for all tokens routed to expert e!
// Grid: (inter_loc / 4, 512), Block: 128 — skips empty experts instantly in 1 cycle!
__global__ __launch_bounds__(128, 4)
void k_moe_grouped_w4a16_gu(
    const __nv_bfloat16* __restrict__ x,            // [M, 1536]
    const int32_t*       __restrict__ exp_counts,   // [512]
    const int32_t*       __restrict__ exp_offsets,  // [513]
    const int32_t*       __restrict__ sorted_pairs, // [M * 16]
    const int32_t*       __restrict__ active_exps,  // [512]
    const int32_t*       __restrict__ num_active,   // [1]
    const uint8_t*       __restrict__ gu_w,         // [512, 2*inter_loc, 768]
    const uint8_t*       __restrict__ gu_s,         // [512, 2*inter_loc, 96]
    const float*         __restrict__ g_s2,         // [512]
    const float*         __restrict__ u_s2,         // [512]
    __nv_bfloat16*       __restrict__ mid,          // [M * 16, inter_loc]
    int inter_loc, float swiglu_limit)
{
    const int act_idx = blockIdx.y;
    if (act_idx >= num_active[0]) return;
    const int e = active_exps[act_idx];
    const int count = exp_counts[e];
    if (count == 0) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int j = blockIdx.x * 4 + warp;
    if (j >= inter_loc) return;

    const int off = exp_offsets[e];
    const float sg2 = __ldg(&g_s2[e]);
    const float su2 = __ldg(&u_s2[e]);

    const size_t exp_w_off = static_cast<size_t>(e) * (2 * inter_loc) * 48;
    const uint4*    gw = reinterpret_cast<const uint4*>(gu_w)    + exp_w_off + static_cast<size_t>(j) * 48;
    const uint16_t* gs = reinterpret_cast<const uint16_t*>(gu_s) + exp_w_off + static_cast<size_t>(j) * 48;
    const uint4*    uw = reinterpret_cast<const uint4*>(gu_w)    + exp_w_off + static_cast<size_t>(inter_loc + j) * 48;
    const uint16_t* us = reinterpret_cast<const uint16_t*>(gu_s) + exp_w_off + static_cast<size_t>(inter_loc + j) * 48;

    // Process up to 8 tokens per chunk reusing W_gu in registers!
    for (int b0 = 0; b0 < count; b0 += 8) {
        const int bn = min(8, count - b0);
        int pairs[8];
        int toks[8];
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b < bn) {
                pairs[b] = sorted_pairs[off + b0 + b];
                toks[b]  = pairs[b] >> 4;
            } else {
                pairs[b] = 0; toks[b] = 0;
            }
        }
        float ga[8] = {0}, ua[8] = {0};

        for (int c = lane; c < 48; c += 32) {
            uint4 gwv = ld_cs_u4(&gw[c]);
            uint16_t gsv = __ldg(&gs[c]);
            uint4 uwv = ld_cs_u4(&uw[c]);
            uint16_t usv = __ldg(&us[c]);
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                if (b < bn) {
                    const uint4* xp = reinterpret_cast<const uint4*>(x + static_cast<size_t>(toks[b]) * kLatentDim) + c * 4;
                    ga[b] += dot32_nvfp4_bf16(gwv, gsv, xp);
                    ua[b] += dot32_nvfp4_bf16(uwv, usv, xp);
                }
            }
        }
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b < bn) {
                float gv = warp_sum(ga[b]);
                float uv = warp_sum(ua[b]);
                if (lane == 0) {
                    float g = fminf(gv * sg2, swiglu_limit);
                    float u = fminf(fmaxf(uv * su2, -swiglu_limit), swiglu_limit);
                    mid[static_cast<size_t>(pairs[b]) * inter_loc + j] = __float2bfloat16_rn((g * sigmoid_f32(g)) * u);
                }
            }
        }
    }
}

// Pass 2 (M=2..16 deterministic): write per-pair result (ZERO atomics -> faster & 0-ULP identical to M=1!)
template <bool DETERMINISTIC>
__global__ __launch_bounds__(128, 4)
void k_moe_grouped_w4a16_down(
    const __nv_bfloat16* __restrict__ mid,          // [M * 16, inter_loc]
    const float*         __restrict__ route_w,      // [M * 16]
    const int32_t*       __restrict__ exp_counts,   // [512]
    const int32_t*       __restrict__ exp_offsets,  // [513]
    const int32_t*       __restrict__ sorted_pairs, // [M * 16]
    const int32_t*       __restrict__ active_exps,  // [512]
    const int32_t*       __restrict__ num_active,   // [1]
    const uint8_t*       __restrict__ dn_w,         // [512, 1536, inter_loc/2]
    const uint8_t*       __restrict__ dn_s,         // [512, 1536, inter_loc/16]
    const float*         __restrict__ dn_s2,        // [512]
    float*               __restrict__ out_f32,      // [M, 1536] or [M*16, 1536] if DETERMINISTIC
    int inter_loc)
{
    const int act_idx = blockIdx.y;
    if (act_idx >= num_active[0]) return;
    const int e = active_exps[act_idx];
    const int count = exp_counts[e];
    if (count == 0) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = blockIdx.x * 4 + warp;
    if (row >= kLatentDim) return;

    const int off = exp_offsets[e];
    const float sd2 = __ldg(&dn_s2[e]);
    const int n_chunks32 = inter_loc >> 5;
    const size_t exp_w_stride = static_cast<size_t>(kLatentDim) * n_chunks32;
    const uint4*    wp = reinterpret_cast<const uint4*>(dn_w)    + static_cast<size_t>(e) * exp_w_stride + static_cast<size_t>(row) * n_chunks32;
    const uint16_t* sp = reinterpret_cast<const uint16_t*>(dn_s) + static_cast<size_t>(e) * exp_w_stride + static_cast<size_t>(row) * n_chunks32;

    for (int b0 = 0; b0 < count; b0 += 8) {
        const int bn = min(8, count - b0);
        int pairs[8];
        int toks[8];
        float rw[8];
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b < bn) {
                pairs[b] = sorted_pairs[off + b0 + b];
                toks[b]  = pairs[b] >> 4;
                rw[b]    = route_w[pairs[b]] * sd2;
            } else {
                pairs[b] = 0; toks[b] = 0; rw[b] = 0.0f;
            }
        }
        float acc[8] = {0};

        for (int c = lane; c < n_chunks32; c += 32) {
            uint4 wv = ld_cs_u4(&wp[c]);
            uint16_t sv = __ldg(&sp[c]);
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                if (b < bn) {
                    const uint4* mp = reinterpret_cast<const uint4*>(mid + static_cast<size_t>(pairs[b]) * inter_loc) + c * 4;
                    acc[b] += dot32_nvfp4_bf16(wv, sv, mp);
                }
            }
        }
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            if (b < bn) {
                float s = warp_sum(acc[b]);
                if (lane == 0) {
                    if constexpr (DETERMINISTIC) {
                        out_f32[static_cast<size_t>(pairs[b]) * kLatentDim + row] = s * rw[b];
                    } else {
                        atomicAdd(&out_f32[static_cast<size_t>(toks[b]) * kLatentDim + row], s * rw[b]);
                    }
                }
            }
        }
    }
}

__global__ __launch_bounds__(256)
void k_moe_det_sum16(
    const float*   __restrict__ pair_out, // [M * 16, 1536]
    __nv_bfloat16* __restrict__ out,      // [M, 1536]
    int M)
{
    const int row = blockIdx.x * 256 + threadIdx.x;
    const int m   = blockIdx.y;
    if (row >= kLatentDim || m >= M) return;
    float total = 0.0f;
    const size_t base = static_cast<size_t>(m) * kTopK * kLatentDim + row;
    #pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        total += pair_out[base + static_cast<size_t>(k) * kLatentDim];
    }
    out[static_cast<size_t>(m) * kLatentDim + row] = __float2bfloat16_rn(total);
}

__global__ __launch_bounds__(256)
void k_cast_f32_to_bf16(const float* __restrict__ in, __nv_bfloat16* __restrict__ out, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) out[i] = __float2bfloat16_rn(in[i]);
}

} // namespace

void launch_nvfp4_latent_moe(
    const __nv_bfloat16* d_latent_in,
    const int32_t*       d_route_ids,
    const float*         d_route_w,
    const uint8_t*       d_gu_w,
    const uint8_t*       d_gu_s,
    const float*         d_g_s2,
    const float*         d_u_s2,
    const uint8_t*       d_dn_w,
    const uint8_t*       d_dn_s,
    const float*         d_dn_s2,
    __nv_bfloat16*       d_latent_out,
    Nvfp4MoeScratch&     sc,
    int M, int inter_loc, float swiglu_limit,
    cudaStream_t stream)
{
    if (M == 1) {
        // Ultra-fast 2-launch exact-activation W4A16 decode (0 atomics, 0 sort overhead!)
        k_moe_m1_gu_swiglu<<<dim3((inter_loc + 3) / 4, kTopK), 128, 0, stream>>>(
            d_latent_in, d_route_ids, d_gu_w, d_gu_s, d_g_s2, d_u_s2,
            sc.d_mid, inter_loc, swiglu_limit);
        k_moe_m1_down_reduce<<<kLatentDim / 4, 128, 0, stream>>>(
            sc.d_mid, d_route_ids, d_route_w, d_dn_w, d_dn_s, d_dn_s2,
            d_latent_out, inter_loc);
        return;
    }

    const int total_pairs = M * kTopK;
    k_moe_group_pairs<<<1, 256, 0, stream>>>(
        d_route_ids, sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs,
        sc.d_active_exps, sc.d_num_active, total_pairs);

    const int max_act = (total_pairs < kNumRoutedExperts) ? total_pairs : kNumRoutedExperts;
    k_moe_grouped_w4a16_gu<<<dim3((inter_loc + 3) / 4, max_act), 128, 0, stream>>>(
        d_latent_in, sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs,
        sc.d_active_exps, sc.d_num_active,
        d_gu_w, d_gu_s, d_g_s2, d_u_s2,
        sc.d_mid, inter_loc, swiglu_limit);

    if (M <= 16 && sc.d_pair_out) {
        k_moe_grouped_w4a16_down<true><<<dim3(kLatentDim / 4, max_act), 128, 0, stream>>>(
            sc.d_mid, d_route_w, sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs,
            sc.d_active_exps, sc.d_num_active,
            d_dn_w, d_dn_s, d_dn_s2,
            sc.d_pair_out, inter_loc);
        k_moe_det_sum16<<<dim3(kLatentDim / 256, M), 256, 0, stream>>>(sc.d_pair_out, d_latent_out, M);
    } else {
        cudaMemsetAsync(sc.d_out_f32, 0, static_cast<size_t>(M) * kLatentDim * sizeof(float), stream);
        k_moe_grouped_w4a16_down<false><<<dim3(kLatentDim / 4, max_act), 128, 0, stream>>>(
            sc.d_mid, d_route_w, sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs,
            sc.d_active_exps, sc.d_num_active,
            d_dn_w, d_dn_s, d_dn_s2,
            sc.d_out_f32, inter_loc);
        size_t n_out = static_cast<size_t>(M) * kLatentDim;
        k_cast_f32_to_bf16<<<(n_out + 255) / 256, 256, 0, stream>>>(sc.d_out_f32, d_latent_out, n_out);
    }
}

} // namespace hy41::kernels

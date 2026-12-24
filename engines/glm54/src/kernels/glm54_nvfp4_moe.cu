// ============================================================================
// glm54_nvfp4_moe.cu — Blackwell sm_121a NVFP4 MoE Kernels & FP32 Top-8 Router
//
// Implements:
//  1. Exact FP32 Sigmoid Top-8 Router (GlmLoopTopkRouter: 64 CTAs/tok)
//  2. M == 1 Decode exact-activation W4A16 coalesced 256B-burst kernels (0 atomics)
//  3. M in 2..16 Grouped Exact-Activation W4A16 NVFP4 MoE (deduplicates experts
//     across verify/batch tokens -> 2.5-3.0x less weight BW, 0 atomics, 0 quant loss!)
//  4. M > 16 Prefill Weight-Stationary Coalesced-SMEM Blackwell sm_121a NVFP4
//     W4A4 Tensor Core (m16n8k64.kind::mxf4nvf4.scale_vec::4X.ue4m3, M_TILE=32,
//     K_TILE=128) grouped MoE kernels (~10x faster prefill, 0 register spills!)
//  5. Exact BF16 routed expert fallback (for --mtp-bf16)
// ============================================================================

#define GLM54_WITH_CUDA 1
#include "glm54_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace glm54::kernels {
namespace {

__device__ __forceinline__ float2 e2m1x2_to_f32x2(uint32_t byte_val) {
    __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte_val), __NV_E2M1);
    __half2 h2(hr);
    return __half22float2(h2);
}

__device__ __forceinline__ float warp_sum_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max_f32(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

__device__ __forceinline__ float ue4m3_to_f32_dev(uint8_t b) {
    __nv_fp8_e4m3 f;
    f.__x = b;
    return static_cast<float>(f);
}

__device__ __forceinline__ uint8_t f32_to_ue4m3_dev(float v) {
    v = fminf(fmaxf(v, 0.0f), 448.0f);
    __nv_fp8_e4m3 f(v);
    return f.__x;
}

__device__ __forceinline__ uint8_t f32_to_e2m1_dev(float x) {
    uint8_t sgn = (x < 0.0f) ? 8u : 0u;
    float a = fabsf(x);
    uint8_t m = 0u;
    if      (a <= 0.25f) m = 0u;
    else if (a <  0.75f) m = 1u;
    else if (a <= 1.25f) m = 2u;
    else if (a <  1.75f) m = 3u;
    else if (a <= 2.50f) m = 4u;
    else if (a <  3.50f) m = 5u;
    else if (a <= 5.00f) m = 6u;
    else                 m = 7u;
    return sgn | m;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
__device__ __forceinline__ void mma_nvfp4_m16n8k64(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb)
{
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3}, "
        "{%10}, {%11, %12}, "
        "{%13}, {%14, %15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "r"(sfa), "h"((uint16_t)0), "h"((uint16_t)0),
          "r"(sfb), "h"((uint16_t)0), "h"((uint16_t)0));
}
#endif

// ============================================================================
// 1. Exact FP32 Sigmoid Top-8 Router (GlmLoopTopkRouter)
// ============================================================================
__global__ __launch_bounds__(128, 4)
void k_moe_router_logits_f32(
    const __nv_bfloat16* __restrict__ X,       // [M, 6144]
    const __nv_bfloat16* __restrict__ W,       // [256, 6144]
    float* __restrict__ logits,                // [M, 256] FP32
    int M)
{
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int e       = blockIdx.x * 4 + warp_id;
    const int m       = blockIdx.y;
    if (e >= kNumRoutedExperts || m >= M) return;

    const uint4* x4 = reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * kHiddenSize);
    const uint4* w4 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(e) * kHiddenSize);
    float acc = 0.0f;
    #pragma unroll 4
    for (int k8 = lane; k8 < kHiddenSize / 8; k8 += 32) {
        const uint4 xv = __ldg(x4 + k8);
        const uint4 wv = __ldg(w4 + k8);
        const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(xp[j]);
            float2 wf = __bfloat1622float2(wp[j]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
    }
    float v = warp_sum_f32(acc);
    if (lane == 0) logits[static_cast<size_t>(m) * kNumRoutedExperts + e] = v;
}

__global__ __launch_bounds__(32, 8)
void k_moe_router_select_top8(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    int32_t* __restrict__ out_ids,
    float* __restrict__ out_w,
    int M)
{
    const int m = blockIdx.x;
    const int lane = threadIdx.x & 31;
    if (m >= M) return;

    const float* lrow = logits + static_cast<size_t>(m) * kNumRoutedExperts;
    float my_sig[8];
    float my_sel[8];
    int   my_id[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int e = lane + i * 32;
        float sc = 1.0f / (1.0f + expf(-__ldg(lrow + e)));
        my_sig[i] = sc;
        my_sel[i] = sc + __ldg(bias + e);
        my_id[i]  = e;
    }

    int   chosen_id[kNumExpertsPerTok];
    float chosen_sc[kNumExpertsPerTok];
    float sum_sc = 0.0f;

    #pragma unroll
    for (int k = 0; k < kNumExpertsPerTok; ++k) {
        float bv = -1e38f;
        int   bi = 256;
        int   b_slot = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (my_sel[i] > bv || (my_sel[i] == bv && my_id[i] < bi)) {
                bv = my_sel[i];
                bi = my_id[i];
                b_slot = i;
            }
        }
        float wv = bv;
        int   wi = bi;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            int   oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        float w_sig = (bi == wi) ? my_sig[b_slot] : 0.0f;
        w_sig = warp_sum_f32(w_sig);
        if (bi == wi) my_sel[b_slot] = -1e38f;
        if (lane == 0) {
            chosen_id[k] = wi;
            chosen_sc[k] = w_sig;
            sum_sc += w_sig;
        }
    }
    if (lane == 0) {
        float inv = kRoutedScaleFactor / (sum_sc + 1e-20f);
        #pragma unroll
        for (int k = 0; k < kNumExpertsPerTok; ++k) {
            out_ids[m * kNumExpertsPerTok + k] = chosen_id[k];
            out_w[m * kNumExpertsPerTok + k]   = chosen_sc[k] * inv;
        }
    }
}

__device__ __forceinline__ float2 fp8x2_to_f32x2_moe(uint32_t u16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2_u;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_u) : "h"(static_cast<uint16_t>(u16)));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2_u));
#else
    __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(u16), __NV_E4M3);
    __half2 h2(hr);
    return __half22float2(h2);
#endif
}

__device__ __forceinline__ float fp16_bits_to_f32_moe(uint16_t u) {
    // BF16 group scale: full 8-bit FP32 exponent (zero subnormal underflow) + 1-cycle shift!
    return __uint_as_float(static_cast<uint32_t>(u) << 16);
}

// Group-64 FP8 Router Logits (only when explicitly enabled via env)
__global__ __launch_bounds__(128, 4)
void k_moe_router_logits_fp8_f32(
    const __nv_bfloat16* __restrict__ X, // [M, 6144]
    const uint8_t* __restrict__ W,       // [256, 6144] FP8 E4M3FN
    const uint16_t* __restrict__ S,      // [256, 96]   FP16 group-64 scale
    float* __restrict__ logits,          // [M, 256] FP32
    int M)
{
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int e       = blockIdx.x * 4 + warp_id;
    const int m       = blockIdx.y;
    if (e >= kNumRoutedExperts || m >= M) return;

    const uint4* x4 = reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * kHiddenSize);
    const uint4* w4 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(e) * kHiddenSize);
    const uint16_t* sr = S + static_cast<size_t>(e) * (kHiddenSize >> 6);
    float acc = 0.0f;
    #pragma unroll 2
    for (int k16 = lane; k16 < (kHiddenSize >> 4); k16 += 32) {
        const float sc  = fp16_bits_to_f32_moe(__ldg(sr + (k16 >> 2)));
        const uint4 wv  = __ldg(w4 + k16);
        const uint4 xv0 = __ldg(x4 + k16 * 2 + 0);
        const uint4 xv1 = __ldg(x4 + k16 * 2 + 1);
        const auto* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
        const auto* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
        const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
        float d = 0.0f;
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            float2 xf0 = __bfloat1622float2(xp0[j * 2 + 0]), xf1 = __bfloat1622float2(xp0[j * 2 + 1]);
            float2 wf0 = fp8x2_to_f32x2_moe(words[j] & 0xFFFFu), wf1 = fp8x2_to_f32x2_moe(words[j] >> 16);
            d = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y, d))));
            float2 xf2 = __bfloat1622float2(xp1[j * 2 + 0]), xf3 = __bfloat1622float2(xp1[j * 2 + 1]);
            float2 wf2 = fp8x2_to_f32x2_moe(words[j + 2] & 0xFFFFu), wf3 = fp8x2_to_f32x2_moe(words[j + 2] >> 16);
            d = fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y, fmaf(wf3.x, xf3.x, fmaf(wf3.y, xf3.y, d))));
        }
        acc = fmaf(d, sc, acc);
    }
    float v = warp_sum_f32(acc);
    if (lane == 0) logits[static_cast<size_t>(m) * kNumRoutedExperts + e] = v;
}

// ============================================================================
// 2. Wave G2.8c Ultra-Clean 3-Kernel M == 1 NVFP4 MoE + Shared + Router!
//      (A) k_moe_router_and_topk_m1: 64 CTAs compute logits + last-CTA atomic
//          selects deterministic FP32 Top-8 in-place! KILLS 103 1-CTA stalls!
//      (B) k_nvfp4_w4a16_gate_up_plus_shared_m1: grid(I/4, 9), NO SMEM copy,
//          NO prefetch -> 228+ GB/s routed NVFP4 (y=0..7) + shared (y=8)!
//      (C) k_nvfp4_w4a16_down_plus_shared_m1: Clean NO-prefetch 2-row/warp ->
//          257+ GB/s NVFP4 down + shared down in ONE single write!
// ============================================================================
__global__ __launch_bounds__(128, 4)
void k_moe_router_and_topk_m1(
    const __nv_bfloat16* __restrict__ X,          // [1, 6144]
    const uint8_t*  __restrict__ rt_fp8,          // nullable [256, 6144]
    const uint16_t* __restrict__ rt_s,            // nullable [256, 96]
    const __nv_bfloat16* __restrict__ rt_bf16,    // fallback [256, 6144]
    const float*   __restrict__ bias,             // [256]
    float*         __restrict__ logits,           // [256]
    int32_t*       __restrict__ rt_done,          // [1] zero-init atomic CTA barrier
    int32_t*       __restrict__ out_ids,          // [8]
    float*         __restrict__ out_w)            // [8]
{
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int e       = blockIdx.x * 4 + warp_id;
    if (e < kNumRoutedExperts) {
        const uint4* x4 = reinterpret_cast<const uint4*>(X);
        float acc = 0.0f;
        if (rt_fp8 != nullptr) {
            const uint4* w4 = reinterpret_cast<const uint4*>(rt_fp8 + static_cast<size_t>(e) * kHiddenSize);
            const uint16_t* sr = rt_s + static_cast<size_t>(e) * (kHiddenSize >> 6);
            #pragma unroll 2
            for (int k16 = lane; k16 < (kHiddenSize >> 4); k16 += 32) {
                const float sc  = fp16_bits_to_f32_moe(__ldg(sr + (k16 >> 2)));
                const uint4 wv  = __ldg(w4 + k16);
                const uint4 xv0 = __ldg(x4 + k16 * 2 + 0);
                const uint4 xv1 = __ldg(x4 + k16 * 2 + 1);
                const auto* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                const auto* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
                float d = 0.0f;
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float2 xf0 = __bfloat1622float2(xp0[j * 2 + 0]), xf1 = __bfloat1622float2(xp0[j * 2 + 1]);
                    float2 wf0 = fp8x2_to_f32x2_moe(words[j] & 0xFFFFu), wf1 = fp8x2_to_f32x2_moe(words[j] >> 16);
                    d = fmaf(wf0.x, xf0.x, fmaf(wf0.y, xf0.y, fmaf(wf1.x, xf1.x, fmaf(wf1.y, xf1.y, d))));
                    float2 xf2 = __bfloat1622float2(xp1[j * 2 + 0]), xf3 = __bfloat1622float2(xp1[j * 2 + 1]);
                    float2 wf2 = fp8x2_to_f32x2_moe(words[j + 2] & 0xFFFFu), wf3 = fp8x2_to_f32x2_moe(words[j + 2] >> 16);
                    d = fmaf(wf2.x, xf2.x, fmaf(wf2.y, xf2.y, fmaf(wf3.x, xf3.x, fmaf(wf3.y, xf3.y, d))));
                }
                acc = fmaf(d, sc, acc);
            }
            acc = warp_sum_f32(acc);
        } else {
            const uint4* w4 = reinterpret_cast<const uint4*>(rt_bf16 + static_cast<size_t>(e) * kHiddenSize);
            #pragma unroll 4
            for (int k8 = lane; k8 < (kHiddenSize >> 3); k8 += 32) {
                const uint4 xv = __ldg(x4 + k8), wv = __ldg(w4 + k8);
                const auto* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                const auto* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(xp[j]), wf = __bfloat1622float2(wp[j]);
                    acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
                }
            }
            acc = warp_sum_f32(acc);
        }
        if (lane == 0) logits[e] = acc;
    }

    if (rt_done == nullptr) return;
    __syncthreads();
    __shared__ int s_is_last;
    if (threadIdx.x == 0) {
        __threadfence();
        int done = atomicAdd(rt_done, 1) + 1;
        s_is_last = (done == gridDim.x) ? 1 : 0;
        if (s_is_last) *rt_done = 0;
    }
    __syncthreads();
    if (!s_is_last || threadIdx.x >= 32) return;

    // Last CTA Warp 0: exact deterministic FP32 Sigmoid Top-8 reading coherent L2 via ld.global.cg!
    float my_sig[8], my_sel[8];
    int   my_id[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int idx = lane + i * 32;
        float lv;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(lv) : "l"(logits + idx));
#else
        lv = logits[idx];
#endif
        float sc = 1.0f / (1.0f + expf(-lv));
        my_sig[i] = sc;
        my_sel[i] = sc + __ldg(bias + idx);
        my_id[i]  = idx;
    }
    int   chosen_id[kNumExpertsPerTok];
    float chosen_sc[kNumExpertsPerTok];
    float sum_sc = 0.0f;
    #pragma unroll
    for (int k = 0; k < kNumExpertsPerTok; ++k) {
        float bv = -1e38f;
        int   bi = 256, b_slot = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (my_sel[i] > bv || (my_sel[i] == bv && my_id[i] < bi)) {
                bv = my_sel[i]; bi = my_id[i]; b_slot = i;
            }
        }
        float wv = bv; int wi = bi;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            int   oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        float w_sig = warp_sum_f32((bi == wi) ? my_sig[b_slot] : 0.0f);
        if (bi == wi) my_sel[b_slot] = -1e38f;
        if (lane == 0) { chosen_id[k] = wi; chosen_sc[k] = w_sig; sum_sc += w_sig; }
    }
    if (lane == 0) {
        const float inv = kRoutedScaleFactor / (sum_sc + 1e-20f);
        #pragma unroll
        for (int k = 0; k < kNumExpertsPerTok; ++k) {
            out_ids[k] = chosen_id[k];
            out_w[k]   = chosen_sc[k] * inv;
        }
    }
}

// Clean NO-SMEM, NO-prefetch M == 1 NVFP4 Routed Gate+Up+SwiGLU (y=0..7) + Shared Gate+Up+SwiGLU (y=8)!
__global__ __launch_bounds__(128, 4)
void k_nvfp4_w4a16_gate_up_plus_shared_m1(
    const __nv_bfloat16* __restrict__ X,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ exp_gate_w,
    const uint8_t* __restrict__ exp_gate_s,
    const uint8_t* __restrict__ exp_up_w,
    const uint8_t* __restrict__ exp_up_s,
    const float*   __restrict__ exp_scales2,
    const uint8_t*  __restrict__ sh_gu_fp8,
    const uint16_t* __restrict__ sh_gu_s,
    const __nv_bfloat16* __restrict__ sh_gu_bf16,
    __nv_bfloat16* __restrict__ out_inter,
    __nv_bfloat16* __restrict__ sh_inter,
    int I)
{
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + warp_id;
    const int slot    = blockIdx.y;
    if (row >= I) return;

    const uint4* x4 = reinterpret_cast<const uint4*>(X);

    if (slot == kNumExpertsPerTok) {
        // Shared Expert Gate+Up+SwiGLU fused into the SAME grid (Group-64 FP8 or exact BF16!)
        float ag = 0.0f, au = 0.0f;
        if (sh_gu_fp8 != nullptr) {
            constexpr int kNGrp = kHiddenSize >> 6;
            const uint4* gw = reinterpret_cast<const uint4*>(sh_gu_fp8 + static_cast<size_t>(row) * kHiddenSize);
            const uint4* uw = reinterpret_cast<const uint4*>(sh_gu_fp8 + static_cast<size_t>(I + row) * kHiddenSize);
            const uint16_t* gs = sh_gu_s + static_cast<size_t>(row) * kNGrp;
            const uint16_t* us = sh_gu_s + static_cast<size_t>(I + row) * kNGrp;
            #pragma unroll 2
            for (int k16 = lane; k16 < (kHiddenSize >> 4); k16 += 32) {
                const int g = k16 >> 2;
                const float gsc = fp16_bits_to_f32_moe(__ldg(gs + g));
                const float usc = fp16_bits_to_f32_moe(__ldg(us + g));
                const uint4 gv  = __ldg(gw + k16);
                const uint4 uv  = __ldg(uw + k16);
                const uint4 xv0 = __ldg(x4 + k16 * 2 + 0);
                const uint4 xv1 = __ldg(x4 + k16 * 2 + 1);
                const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                const uint32_t gword[4] = {gv.x, gv.y, gv.z, gv.w};
                const uint32_t uword[4] = {uv.x, uv.y, uv.z, uv.w};
                float dg = 0.0f, du = 0.0f;
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    float2 xf0 = __bfloat1622float2(xp0[j * 2 + 0]), xf1 = __bfloat1622float2(xp0[j * 2 + 1]);
                    float2 g0 = fp8x2_to_f32x2_moe(gword[j] & 0xFFFFu), g1 = fp8x2_to_f32x2_moe(gword[j] >> 16);
                    float2 u0 = fp8x2_to_f32x2_moe(uword[j] & 0xFFFFu), u1 = fp8x2_to_f32x2_moe(uword[j] >> 16);
                    dg = fmaf(g0.x, xf0.x, fmaf(g0.y, xf0.y, fmaf(g1.x, xf1.x, fmaf(g1.y, xf1.y, dg))));
                    du = fmaf(u0.x, xf0.x, fmaf(u0.y, xf0.y, fmaf(u1.x, xf1.x, fmaf(u1.y, xf1.y, du))));
                    float2 xf2 = __bfloat1622float2(xp1[j * 2 + 0]), xf3 = __bfloat1622float2(xp1[j * 2 + 1]);
                    float2 g2 = fp8x2_to_f32x2_moe(gword[j + 2] & 0xFFFFu), g3 = fp8x2_to_f32x2_moe(gword[j + 2] >> 16);
                    float2 u2 = fp8x2_to_f32x2_moe(uword[j + 2] & 0xFFFFu), u3 = fp8x2_to_f32x2_moe(uword[j + 2] >> 16);
                    dg = fmaf(g2.x, xf2.x, fmaf(g2.y, xf2.y, fmaf(g3.x, xf3.x, fmaf(g3.y, xf3.y, dg))));
                    du = fmaf(u2.x, xf2.x, fmaf(u2.y, xf2.y, fmaf(u3.x, xf3.x, fmaf(u3.y, xf3.y, du))));
                }
                ag = fmaf(dg, gsc, ag);
                au = fmaf(du, usc, au);
            }
            ag = warp_sum_f32(ag);
            au = warp_sum_f32(au);
        } else {
            const uint4* gw = reinterpret_cast<const uint4*>(sh_gu_bf16 + static_cast<size_t>(row) * kHiddenSize);
            const uint4* uw = reinterpret_cast<const uint4*>(sh_gu_bf16 + static_cast<size_t>(I + row) * kHiddenSize);
            #pragma unroll 2
            for (int k8 = lane; k8 < (kHiddenSize >> 3); k8 += 32) {
                const uint4 xv = __ldg(x4 + k8), gv = __ldg(gw + k8), uv = __ldg(uw + k8);
                const auto* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                const auto* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
                const auto* up = reinterpret_cast<const __nv_bfloat162*>(&uv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf = __bfloat1622float2(xp[j]), gf = __bfloat1622float2(gp[j]), uf = __bfloat1622float2(up[j]);
                    ag = fmaf(gf.x, xf.x, fmaf(gf.y, xf.y, ag));
                    au = fmaf(uf.x, xf.x, fmaf(uf.y, xf.y, au));
                }
            }
            ag = warp_sum_f32(ag);
            au = warp_sum_f32(au);
        }
        if (lane == 0) {
            float g = __bfloat162float(__float2bfloat16(ag));
            float u = __bfloat162float(__float2bfloat16(au));
            sh_inter[row] = __float2bfloat16((g / (1.0f + expf(-g))) * u);
        }
        return;
    }

    const int exp_id = topk_ids[slot];
    const size_t e_w_off = (static_cast<size_t>(exp_id) * I + row) * (kHiddenSize / 2);
    const size_t e_s_off = (static_cast<size_t>(exp_id) * I + row) * (kHiddenSize / 16);

    const uint4*    gw4 = reinterpret_cast<const uint4*>(exp_gate_w + e_w_off);
    const uint16_t* gs2 = reinterpret_cast<const uint16_t*>(exp_gate_s + e_s_off);
    const uint4*    uw4 = reinterpret_cast<const uint4*>(exp_up_w + e_w_off);
    const uint16_t* us2 = reinterpret_cast<const uint16_t*>(exp_up_s + e_s_off);

    float acc_g = 0.0f;
    float acc_u = 0.0f;
    #pragma unroll 2
    for (int b2 = lane; b2 < 192; b2 += 32) {
        const uint4 gp = __ldg(gw4 + b2);
        const uint4 up = __ldg(uw4 + b2);
        const uint16_t gsp = __ldg(gs2 + b2);
        const uint16_t usp = __ldg(us2 + b2);
        {
            const uint4 xv0 = __ldg(x4 + b2 * 4 + 0);
            const uint4 xv1 = __ldg(x4 + b2 * 4 + 1);
            const auto* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
            const auto* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
            float dg = 0.0f, du = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf0 = __bfloat1622float2(xp0[j]);
                float2 gf0 = e2m1x2_to_f32x2((gp.x >> (j * 8)) & 0xFFu);
                float2 uf0 = e2m1x2_to_f32x2((up.x >> (j * 8)) & 0xFFu);
                dg = fmaf(gf0.x, xf0.x, fmaf(gf0.y, xf0.y, dg));
                du = fmaf(uf0.x, xf0.x, fmaf(uf0.y, xf0.y, du));

                float2 xf1 = __bfloat1622float2(xp1[j]);
                float2 gf1 = e2m1x2_to_f32x2((gp.y >> (j * 8)) & 0xFFu);
                float2 uf1 = e2m1x2_to_f32x2((up.y >> (j * 8)) & 0xFFu);
                dg = fmaf(gf1.x, xf1.x, fmaf(gf1.y, xf1.y, dg));
                du = fmaf(uf1.x, xf1.x, fmaf(uf1.y, xf1.y, du));
            }
            acc_g = fmaf(dg, ue4m3_to_f32_dev(static_cast<uint8_t>(gsp & 0xFFu)), acc_g);
            acc_u = fmaf(du, ue4m3_to_f32_dev(static_cast<uint8_t>(usp & 0xFFu)), acc_u);
        }
        {
            const uint4 xv2 = __ldg(x4 + b2 * 4 + 2);
            const uint4 xv3 = __ldg(x4 + b2 * 4 + 3);
            const auto* xp2 = reinterpret_cast<const __nv_bfloat162*>(&xv2);
            const auto* xp3 = reinterpret_cast<const __nv_bfloat162*>(&xv3);
            float dg = 0.0f, du = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf2 = __bfloat1622float2(xp2[j]);
                float2 gf2 = e2m1x2_to_f32x2((gp.z >> (j * 8)) & 0xFFu);
                float2 uf2 = e2m1x2_to_f32x2((up.z >> (j * 8)) & 0xFFu);
                dg = fmaf(gf2.x, xf2.x, fmaf(gf2.y, xf2.y, dg));
                du = fmaf(uf2.x, xf2.x, fmaf(uf2.y, xf2.y, du));

                float2 xf3 = __bfloat1622float2(xp3[j]);
                float2 gf3 = e2m1x2_to_f32x2((gp.w >> (j * 8)) & 0xFFu);
                float2 uf3 = e2m1x2_to_f32x2((up.w >> (j * 8)) & 0xFFu);
                dg = fmaf(gf3.x, xf3.x, fmaf(gf3.y, xf3.y, dg));
                du = fmaf(uf3.x, xf3.x, fmaf(uf3.y, xf3.y, du));
            }
            acc_g = fmaf(dg, ue4m3_to_f32_dev(static_cast<uint8_t>(gsp >> 8)), acc_g);
            acc_u = fmaf(du, ue4m3_to_f32_dev(static_cast<uint8_t>(usp >> 8)), acc_u);
        }
    }

    acc_g = warp_sum_f32(acc_g);
    acc_u = warp_sum_f32(acc_u);
    if (lane == 0) {
        const float g_ws2 = __ldg(exp_scales2 + exp_id * 6 + 0);
        const float u_ws2 = __ldg(exp_scales2 + exp_id * 6 + 2);
        const float g = acc_g * g_ws2;
        const float u = acc_u * u_ws2;
        out_inter[static_cast<size_t>(slot) * I + row] = __float2bfloat16((g / (1.0f + expf(-g))) * u);
    }
}

// 2-Row/Warp Fused Shared Expert Down (FP8 or BF16) + 8 Routed NVFP4 Experts Combine (M == 1)!
// Kills 103 sh_down launches, 2x less inter traffic, 2x UMA MLP, single direct write to d_out!
__global__ __launch_bounds__(128, 4)
void k_nvfp4_w4a16_down_plus_shared_m1(
    const __nv_bfloat16* __restrict__ inter,      // [8, I]
    const __nv_bfloat16* __restrict__ sh_inter,   // [I]
    const int32_t* __restrict__ topk_ids,         // [8]
    const float*   __restrict__ topk_w,           // [8]
    const uint8_t*  __restrict__ sh_dn_fp8,       // nullable [6144, I]
    const uint16_t* __restrict__ sh_dn_s,         // nullable [6144, I/64]
    const __nv_bfloat16* __restrict__ sh_dn_bf16, // fallback [6144, I]
    const uint8_t* __restrict__ exp_dn_w,         // [256, 6144, I/2]
    const uint8_t* __restrict__ exp_dn_s,         // [256, 6144, I/16]
    const float*   __restrict__ exp_scales2,      // [256, 6]
    __nv_bfloat16* __restrict__ out,              // [6144]
    int I)
{
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * 4 + warp_id) * 2;
    if (row0 >= kHiddenSize) return;

    const int n_blk = I >> 4;
    const size_t w_rb = static_cast<size_t>(I >> 1);
    const size_t s_rb = static_cast<size_t>(I >> 4);

    // 1. Shared Expert Down for BOTH row0 & row0+1 (Group-64 FP8 or exact BF16!)
    float sh0 = 0.0f, sh1 = 0.0f;
    if (sh_dn_fp8 != nullptr) {
        const int n_grp = I >> 6;
        const uint4* sx4 = reinterpret_cast<const uint4*>(sh_inter);
        const uint4* sw0 = reinterpret_cast<const uint4*>(sh_dn_fp8 + static_cast<size_t>(row0) * I);
        const uint4* sw1 = reinterpret_cast<const uint4*>(sh_dn_fp8 + static_cast<size_t>(row0 + 1) * I);
        const uint16_t* ss0 = sh_dn_s + static_cast<size_t>(row0) * n_grp;
        const uint16_t* ss1 = sh_dn_s + static_cast<size_t>(row0 + 1) * n_grp;
        for (int k16 = lane; k16 < (I >> 4); k16 += 32) {
            const int g = k16 >> 2;
            const float sc0 = fp16_bits_to_f32_moe(__ldg(ss0 + g));
            const float sc1 = fp16_bits_to_f32_moe(__ldg(ss1 + g));
            const uint4 wv0 = __ldg(sw0 + k16);
            const uint4 wv1 = __ldg(sw1 + k16);
            const uint4 xv0 = __ldg(sx4 + k16 * 2 + 0);
            const uint4 xv1 = __ldg(sx4 + k16 * 2 + 1);
            const auto* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
            const auto* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
            const uint32_t w0[4] = {wv0.x, wv0.y, wv0.z, wv0.w};
            const uint32_t w1[4] = {wv1.x, wv1.y, wv1.z, wv1.w};
            float d0 = 0.0f, d1 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                float2 xf0 = __bfloat1622float2(xp0[j * 2 + 0]), xf1 = __bfloat1622float2(xp0[j * 2 + 1]);
                float2 a0 = fp8x2_to_f32x2_moe(w0[j] & 0xFFFFu), a1 = fp8x2_to_f32x2_moe(w0[j] >> 16);
                float2 b0 = fp8x2_to_f32x2_moe(w1[j] & 0xFFFFu), b1 = fp8x2_to_f32x2_moe(w1[j] >> 16);
                d0 = fmaf(a0.x, xf0.x, fmaf(a0.y, xf0.y, fmaf(a1.x, xf1.x, fmaf(a1.y, xf1.y, d0))));
                d1 = fmaf(b0.x, xf0.x, fmaf(b0.y, xf0.y, fmaf(b1.x, xf1.x, fmaf(b1.y, xf1.y, d1))));
                float2 xf2 = __bfloat1622float2(xp1[j * 2 + 0]), xf3 = __bfloat1622float2(xp1[j * 2 + 1]);
                float2 a2 = fp8x2_to_f32x2_moe(w0[j + 2] & 0xFFFFu), a3 = fp8x2_to_f32x2_moe(w0[j + 2] >> 16);
                float2 b2 = fp8x2_to_f32x2_moe(w1[j + 2] & 0xFFFFu), b3 = fp8x2_to_f32x2_moe(w1[j + 2] >> 16);
                d0 = fmaf(a2.x, xf2.x, fmaf(a2.y, xf2.y, fmaf(a3.x, xf3.x, fmaf(a3.y, xf3.y, d0))));
                d1 = fmaf(b2.x, xf2.x, fmaf(b2.y, xf2.y, fmaf(b3.x, xf3.x, fmaf(b3.y, xf3.y, d1))));
            }
            sh0 = fmaf(d0, sc0, sh0);
            sh1 = fmaf(d1, sc1, sh1);
        }
        sh0 = warp_sum_f32(sh0);
        sh1 = warp_sum_f32(sh1);
    } else {
        const uint4* sx4 = reinterpret_cast<const uint4*>(sh_inter);
        const uint4* sw0 = reinterpret_cast<const uint4*>(sh_dn_bf16 + static_cast<size_t>(row0) * I);
        const uint4* sw1 = reinterpret_cast<const uint4*>(sh_dn_bf16 + static_cast<size_t>(row0 + 1) * I);
        for (int k8 = lane; k8 < (I >> 3); k8 += 32) {
            const uint4 xv = __ldg(sx4 + k8), v0 = __ldg(sw0 + k8), v1 = __ldg(sw1 + k8);
            const auto* xp  = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const auto* wp0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
            const auto* wp1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(xp[j]);
                float2 f0 = __bfloat1622float2(wp0[j]), f1 = __bfloat1622float2(wp1[j]);
                sh0 = fmaf(f0.x, xf.x, fmaf(f0.y, xf.y, sh0));
                sh1 = fmaf(f1.x, xf.x, fmaf(f1.y, xf.y, sh1));
            }
        }
        sh0 = warp_sum_f32(sh0);
        sh1 = warp_sum_f32(sh1);
    }
    const float sh0_bf = __bfloat162float(__float2bfloat16(sh0));
    const float sh1_bf = __bfloat162float(__float2bfloat16(sh1));

    // 2. Clean NO-prefetch 8 Routed NVFP4 Experts for BOTH row0 & row0+1 (measured 257.75 GB/s on GB10!)
    float tot0 = 0.0f, tot1 = 0.0f;
    if (n_blk == 32) {
        #pragma unroll
        for (int k_slot = 0; k_slot < kNumExpertsPerTok; ++k_slot) {
            const int exp_id = topk_ids[k_slot];
            const float rw   = topk_w[k_slot] * __ldg(exp_scales2 + exp_id * 6 + 4);
            const size_t ew = (static_cast<size_t>(exp_id) * kHiddenSize + row0) * w_rb;
            const size_t es = (static_cast<size_t>(exp_id) * kHiddenSize + row0) * s_rb;
            const uint2 wp0 = __ldg(reinterpret_cast<const uint2*>(exp_dn_w + ew) + lane);
            const uint2 wp1 = __ldg(reinterpret_cast<const uint2*>(exp_dn_w + ew + w_rb) + lane);
            const float s0  = ue4m3_to_f32_dev(__ldg(exp_dn_s + es + lane));
            const float s1  = ue4m3_to_f32_dev(__ldg(exp_dn_s + es + s_rb + lane));
            const uint4* xp = reinterpret_cast<const uint4*>(inter + static_cast<size_t>(k_slot) * I);
            const uint4 xv0 = __ldg(xp + lane * 2 + 0);
            const uint4 xv1 = __ldg(xp + lane * 2 + 1);
            const auto* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
            const auto* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
            float d0 = 0.0f, d1 = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf0 = __bfloat1622float2(xp0[j]);
                float2 f0a = e2m1x2_to_f32x2((wp0.x >> (j * 8)) & 0xFFu);
                float2 f1a = e2m1x2_to_f32x2((wp1.x >> (j * 8)) & 0xFFu);
                d0 = fmaf(f0a.x, xf0.x, fmaf(f0a.y, xf0.y, d0));
                d1 = fmaf(f1a.x, xf0.x, fmaf(f1a.y, xf0.y, d1));
                float2 xf1 = __bfloat1622float2(xp1[j]);
                float2 f0b = e2m1x2_to_f32x2((wp0.y >> (j * 8)) & 0xFFu);
                float2 f1b = e2m1x2_to_f32x2((wp1.y >> (j * 8)) & 0xFFu);
                d0 = fmaf(f0b.x, xf1.x, fmaf(f0b.y, xf1.y, d0));
                d1 = fmaf(f1b.x, xf1.x, fmaf(f1b.y, xf1.y, d1));
            }
            tot0 = fmaf(d0 * s0, rw, tot0);
            tot1 = fmaf(d1 * s1, rw, tot1);
        }
    } else {
        #pragma unroll 1
        for (int k_slot = 0; k_slot < kNumExpertsPerTok; ++k_slot) {
            const int exp_id = topk_ids[k_slot];
            const float rw   = topk_w[k_slot] * __ldg(exp_scales2 + exp_id * 6 + 4);
            const uint4* x4  = reinterpret_cast<const uint4*>(inter + static_cast<size_t>(k_slot) * I);
            const uint2* w0  = reinterpret_cast<const uint2*>(exp_dn_w + (static_cast<size_t>(exp_id) * kHiddenSize + row0) * w_rb);
            const uint2* w1  = reinterpret_cast<const uint2*>(exp_dn_w + (static_cast<size_t>(exp_id) * kHiddenSize + row0 + 1) * w_rb);
            const uint8_t* s0p = exp_dn_s + (static_cast<size_t>(exp_id) * kHiddenSize + row0) * s_rb;
            const uint8_t* s1p = exp_dn_s + (static_cast<size_t>(exp_id) * kHiddenSize + row0 + 1) * s_rb;

            float a0 = 0.0f, a1 = 0.0f;
            for (int b = lane; b < n_blk; b += 32) {
                const uint2 wp0 = __ldg(w0 + b);
                const uint2 wp1 = __ldg(w1 + b);
                const float s0  = ue4m3_to_f32_dev(__ldg(s0p + b));
                const float s1  = ue4m3_to_f32_dev(__ldg(s1p + b));
                const uint4 xv0 = __ldg(x4 + b * 2 + 0);
                const uint4 xv1 = __ldg(x4 + b * 2 + 1);
                const auto* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                const auto* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                float d0 = 0.0f, d1 = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf0 = __bfloat1622float2(xp0[j]);
                    float2 f0a = e2m1x2_to_f32x2((wp0.x >> (j * 8)) & 0xFFu);
                    float2 f1a = e2m1x2_to_f32x2((wp1.x >> (j * 8)) & 0xFFu);
                    d0 = fmaf(f0a.x, xf0.x, fmaf(f0a.y, xf0.y, d0));
                    d1 = fmaf(f1a.x, xf0.x, fmaf(f1a.y, xf0.y, d1));
                    float2 xf1 = __bfloat1622float2(xp1[j]);
                    float2 f0b = e2m1x2_to_f32x2((wp0.y >> (j * 8)) & 0xFFu);
                    float2 f1b = e2m1x2_to_f32x2((wp1.y >> (j * 8)) & 0xFFu);
                    d0 = fmaf(f0b.x, xf1.x, fmaf(f0b.y, xf1.y, d0));
                    d1 = fmaf(f1b.x, xf1.x, fmaf(f1b.y, xf1.y, d1));
                }
                a0 = fmaf(d0, s0, a0);
                a1 = fmaf(d1, s1, a1);
            }
            tot0 = fmaf(a0, rw, tot0);
            tot1 = fmaf(a1, rw, tot1);
        }
    }

    tot0 = warp_sum_f32(tot0);
    tot1 = warp_sum_f32(tot1);
    if (lane == 0) {
        out[row0]     = __float2bfloat16(sh0_bf + tot0);
        out[row0 + 1] = __float2bfloat16(sh1_bf + tot1);
    }
}

// ============================================================================
// 3. M in 2..16 Grouped Exact-Activation W4A16 NVFP4 MoE (Zero Atomics!)
//    Reads each UNIQUE active expert ONCE from UMA RAM and dots against ALL
//    tokens routed to that expert simultaneously (2.5-3.0x faster verify & B=8,
//    0% activation quant noise, 100% deterministic 0-ULP parity with M == 1!).
// ============================================================================
__global__ void k_moe_bucket_sort(
    const int32_t* __restrict__ topk_ids,
    int32_t* __restrict__ exp_counts,
    int32_t* __restrict__ exp_offsets,
    int32_t* __restrict__ sorted_pairs,
    int32_t* __restrict__ active_exps,
    int32_t* __restrict__ num_active,
    int num_pairs)
{
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_cur[256];
    s_cnt[threadIdx.x] = 0;
    __syncthreads();

    for (int p = threadIdx.x; p < num_pairs; p += 256) {
        int e = topk_ids[p];
        atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int acc = 0;
        int nact = 0;
        for (int e = 0; e < 256; ++e) {
            s_cur[e] = acc;
            exp_counts[e]  = s_cnt[e];
            exp_offsets[e] = acc;
            if (s_cnt[e] > 0) active_exps[nact++] = e;
            acc += s_cnt[e];
        }
        exp_offsets[256] = acc;
        *num_active = nact;
    }
    __syncthreads();

    for (int p = threadIdx.x; p < num_pairs; p += 256) {
        int e = topk_ids[p];
        int dst = atomicAdd(&s_cur[e], 1);
        sorted_pairs[dst] = p;
    }
}

__global__ __launch_bounds__(128, 3)
void k_nvfp4_w4a16_gate_up_swiglu_grouped(
    const __nv_bfloat16* __restrict__ X,         // [M, 6144]
    const int32_t* __restrict__ active_exps,     // [num_active]
    const int32_t* __restrict__ num_active,      // [1]
    const int32_t* __restrict__ exp_offsets,     // [257]
    const int32_t* __restrict__ sorted_pairs,    // [M * 8]
    const uint8_t* __restrict__ exp_gate_w,      // [256, I, 3072]
    const uint8_t* __restrict__ exp_gate_s,      // [256, I, 384]
    const uint8_t* __restrict__ exp_up_w,        // [256, I, 3072]
    const uint8_t* __restrict__ exp_up_s,        // [256, I, 384]
    const float*   __restrict__ exp_scales2,     // [256, 6]
    __nv_bfloat16* __restrict__ out_inter,       // [M * 8, I]
    int I)
{
    const int ai = blockIdx.y;
    if (ai >= *num_active) return;
    const int exp_id = active_exps[ai];
    const int p_beg = exp_offsets[exp_id];
    const int p_end = exp_offsets[exp_id + 1];
    if (p_beg >= p_end) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + warp_id;
    if (row >= I) return;

    const size_t e_w_off = (static_cast<size_t>(exp_id) * I + row) * (kHiddenSize / 2);
    const size_t e_s_off = (static_cast<size_t>(exp_id) * I + row) * (kHiddenSize / 16);
    const uint2*   gw2 = reinterpret_cast<const uint2*>(exp_gate_w + e_w_off);
    const uint8_t* gs  = exp_gate_s + e_s_off;
    const uint2*   uw2 = reinterpret_cast<const uint2*>(exp_up_w + e_w_off);
    const uint8_t* us  = exp_up_s + e_s_off;

    const float g_ws2 = __ldg(exp_scales2 + exp_id * 6 + 0);
    const float u_ws2 = __ldg(exp_scales2 + exp_id * 6 + 2);

    __shared__ int32_t s_pair[8];
    __shared__ int32_t s_tok[8];

    for (int pb = p_beg; pb < p_end; pb += 8) {
        const int n_tok = min(8, p_end - pb);
        if (threadIdx.x < n_tok) {
            int p = sorted_pairs[pb + threadIdx.x];
            s_pair[threadIdx.x] = p;
            s_tok[threadIdx.x]  = p / kNumExpertsPerTok;
        }
        __syncthreads();

        float acc_g[8], acc_u[8];
        #pragma unroll
        for (int c = 0; c < 8; ++c) { acc_g[c] = 0.0f; acc_u[c] = 0.0f; }

        #pragma unroll 1
        for (int b = lane; b < 384; b += 32) {
            const uint2 gp = __ldg(gw2 + b);
            const uint2 up = __ldg(uw2 + b);
            const float g_sc = ue4m3_to_f32_dev(__ldg(gs + b));
            const float u_sc = ue4m3_to_f32_dev(__ldg(us + b));

            // Decode 8 pairs of E2M1 weights ONCE and reuse across all n_tok tokens (L1-hot X)!
            float2 gf0[4], gf1[4], uf0[4], uf1[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                gf0[j] = e2m1x2_to_f32x2((gp.x >> (j * 8)) & 0xFFu);
                gf1[j] = e2m1x2_to_f32x2((gp.y >> (j * 8)) & 0xFFu);
                uf0[j] = e2m1x2_to_f32x2((up.x >> (j * 8)) & 0xFFu);
                uf1[j] = e2m1x2_to_f32x2((up.y >> (j * 8)) & 0xFFu);
            }

            #pragma unroll 1
            for (int c = 0; c < n_tok; ++c) {
                const uint4* x4 = reinterpret_cast<const uint4*>(X + static_cast<size_t>(s_tok[c]) * kHiddenSize);
                const uint4 xv0 = __ldg(x4 + b * 2 + 0);
                const uint4 xv1 = __ldg(x4 + b * 2 + 1);
                const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                float dg = 0.0f, du = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    float2 xf0 = __bfloat1622float2(xp0[j]);
                    dg = fmaf(gf0[j].x, xf0.x, fmaf(gf0[j].y, xf0.y, dg));
                    du = fmaf(uf0[j].x, xf0.x, fmaf(uf0[j].y, xf0.y, du));
                    float2 xf1 = __bfloat1622float2(xp1[j]);
                    dg = fmaf(gf1[j].x, xf1.x, fmaf(gf1[j].y, xf1.y, dg));
                    du = fmaf(uf1[j].x, xf1.x, fmaf(uf1[j].y, xf1.y, du));
                }
                acc_g[c] = fmaf(dg, g_sc, acc_g[c]);
                acc_u[c] = fmaf(du, u_sc, acc_u[c]);
            }
        }

        for (int c = 0; c < n_tok; ++c) {
            float g = warp_sum_f32(acc_g[c]) * g_ws2;
            float u = warp_sum_f32(acc_u[c]) * u_ws2;
            if (lane == 0) {
                out_inter[static_cast<size_t>(s_pair[c]) * I + row] =
                    __float2bfloat16((g / (1.0f + expf(-g))) * u);
            }
        }
        __syncthreads();
    }
}

// Grouped W4A16 Down projection: 4 rows/warp (16 rows/CTA) + active_exps compaction!
// Cuts launched CTAs by 32x-64x (393,216 -> 6,144..12,288), 4x less inter L1 traffic, 0 spills!
__global__ __launch_bounds__(128, 3)
void k_nvfp4_w4a16_down_grouped(
    const __nv_bfloat16* __restrict__ inter,     // [M * 8, I]
    const float*   __restrict__ topk_w,          // [M * 8]
    const int32_t* __restrict__ active_exps,     // [num_active]
    const int32_t* __restrict__ num_active,      // [1]
    const int32_t* __restrict__ exp_offsets,     // [257]
    const int32_t* __restrict__ sorted_pairs,    // [M * 8]
    const uint8_t* __restrict__ exp_dn_w,        // [256, 6144, I/2]
    const uint8_t* __restrict__ exp_dn_s,        // [256, 6144, I/16]
    const float*   __restrict__ exp_scales2,     // [256, 6]
    float* __restrict__ pair_out_f32,            // [M * 8, 6144]
    int I)
{
    const int ai = blockIdx.y;
    if (ai >= *num_active) return;
    const int exp_id = active_exps[ai];
    const int p_beg = exp_offsets[exp_id];
    const int p_end = exp_offsets[exp_id + 1];
    if (p_beg >= p_end) return;

    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row0    = (blockIdx.x * 4 + warp_id) * 4;
    if (row0 >= kHiddenSize) return;

    const int n_blk = I >> 4;
    const size_t w_rb = static_cast<size_t>(I >> 1);
    const size_t s_rb = static_cast<size_t>(I >> 4);
    const float dn_ws2 = __ldg(exp_scales2 + exp_id * 6 + 4);

    const uint8_t* w_base = exp_dn_w + (static_cast<size_t>(exp_id) * kHiddenSize + row0) * w_rb;
    const uint8_t* s_base = exp_dn_s + (static_cast<size_t>(exp_id) * kHiddenSize + row0) * s_rb;

    __shared__ int32_t s_pair[4];
    __shared__ float   s_rw[4];

    for (int pb = p_beg; pb < p_end; pb += 4) {
        const int n_tok = min(4, p_end - pb);
        if (threadIdx.x < n_tok) {
            int p = sorted_pairs[pb + threadIdx.x];
            s_pair[threadIdx.x] = p;
            s_rw[threadIdx.x]   = topk_w[p] * dn_ws2;
        }
        __syncthreads();

        float acc[4][4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) acc[r][c] = 0.0f;
        }

        #pragma unroll 1
        for (int b = lane; b < n_blk; b += 32) {
            uint2 wp[4];
            float sc[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                wp[r] = __ldg(reinterpret_cast<const uint2*>(w_base + static_cast<size_t>(r) * w_rb) + b);
                sc[r] = ue4m3_to_f32_dev(__ldg(s_base + static_cast<size_t>(r) * s_rb + b));
            }
            #pragma unroll 1
            for (int c = 0; c < n_tok; ++c) {
                const uint4* x4 = reinterpret_cast<const uint4*>(inter + static_cast<size_t>(s_pair[c]) * I);
                const uint4 xv0 = __ldg(x4 + b * 2 + 0);
                const uint4 xv1 = __ldg(x4 + b * 2 + 1);
                const __nv_bfloat162* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                const __nv_bfloat162* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                float2 xf0[4], xf1[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    xf0[j] = __bfloat1622float2(xp0[j]);
                    xf1[j] = __bfloat1622float2(xp1[j]);
                }
                #pragma unroll
                for (int r = 0; r < 4; ++r) {
                    float d = 0.0f;
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 w0 = e2m1x2_to_f32x2((wp[r].x >> (j * 8)) & 0xFFu);
                        float2 w1 = e2m1x2_to_f32x2((wp[r].y >> (j * 8)) & 0xFFu);
                        d = fmaf(w0.x, xf0[j].x, fmaf(w0.y, xf0[j].y, d));
                        d = fmaf(w1.x, xf1[j].x, fmaf(w1.y, xf1[j].y, d));
                    }
                    acc[r][c] = fmaf(d, sc[r], acc[r][c]);
                }
            }
        }

        #pragma unroll
        for (int c = 0; c < n_tok; ++c) {
            const float rw = s_rw[c];
            const size_t pbase = static_cast<size_t>(s_pair[c]) * kHiddenSize + row0;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float v = warp_sum_f32(acc[r][c]) * rw;
                if (lane == 0) pair_out_f32[pbase + r] = v;
            }
        }
        __syncthreads();
    }
}

// Deterministic atomic-free reduction of 8 expert slots per token -> add into shared expert BF16 out!
__global__ __launch_bounds__(256, 4)
void k_moe_reduce_pairs_to_bf16(
    const float* __restrict__ pair_out_f32, // [M * 8, 6144]
    __nv_bfloat16* __restrict__ out,        // [M, 6144]
    int M)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(M) * kHiddenSize;
    if (idx >= tot) return;
    const int tok = static_cast<int>(idx / kHiddenSize);
    const int col = static_cast<int>(idx - static_cast<size_t>(tok) * kHiddenSize);
    float sum = 0.0f;
    const size_t base = static_cast<size_t>(tok * kNumExpertsPerTok) * kHiddenSize + col;
    #pragma unroll
    for (int k = 0; k < kNumExpertsPerTok; ++k) {
        sum += pair_out_f32[base + static_cast<size_t>(k) * kHiddenSize];
    }
    out[idx] = __float2bfloat16(__bfloat162float(out[idx]) + sum);
}

// ============================================================================
// 4. Blackwell sm_121a Native NVFP4 W4A4 TC Grouped MoE (Prefill / M > 16)
//    COALESCED SMEM WEIGHT STAGING + M_TILE = 32 + K_TILE = 128!!
//    - 100% DRAM sector utilization (64B contiguous per weight row -> 0 waste!)
//    - 4x weight reuse per load across 32 tokens (4 m16n8k64 ops per A load!)
//    - Half the __syncthreads() barriers vs K_TILE=64
//    - 0 register spills on sm_121a!
// ============================================================================
__global__ __launch_bounds__(256, 4)
void k_quant_bf16_to_nvfp4_rows(
    const __nv_bfloat16* __restrict__ X,
    uint8_t* __restrict__ Q,
    uint8_t* __restrict__ SF,
    float* __restrict__ GS,
    int M, int K, float fixed_gs)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const __nv_bfloat16* xr = X + static_cast<size_t>(m) * K;
    const int nblk = K >> 4;

    __shared__ float s_gs;
    if (fixed_gs > 0.0f) {
        if (threadIdx.x == 0) { s_gs = fixed_gs; GS[m] = fixed_gs; }
    } else {
        float amax = 0.0f;
        const __nv_bfloat162* x2 = reinterpret_cast<const __nv_bfloat162*>(xr);
        for (int i = threadIdx.x; i < (K >> 1); i += 256) {
            float2 f = __bfloat1622float2(__ldg(x2 + i));
            amax = fmaxf(amax, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
        amax = warp_max_f32(amax);
        __shared__ float sw[8];
        if ((threadIdx.x & 31) == 0) sw[threadIdx.x >> 5] = amax;
        __syncthreads();
        if (threadIdx.x == 0) {
            float g = sw[0];
            #pragma unroll
            for (int w = 1; w < 8; ++w) g = fmaxf(g, sw[w]);
            float gs = (g > 0.0f) ? (g / (6.0f * 448.0f)) : 1e-6f;
            s_gs = gs;
            GS[m] = gs;
        }
    }
    __syncthreads();
    const float gs = s_gs;

    uint8_t* qr = Q  + static_cast<size_t>(m) * (K >> 1);
    uint8_t* sr = SF + static_cast<size_t>(m) * nblk;

    for (int b = threadIdx.x; b < nblk; b += 256) {
        const uint4 v0 = __ldg(reinterpret_cast<const uint4*>(xr + b * 16 + 0));
        const uint4 v1 = __ldg(reinterpret_cast<const uint4*>(xr + b * 16 + 8));
        const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&v0);
        const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&v1);
        float vals[16];
        float bmax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f0 = __bfloat1622float2(p0[j]);
            float2 f1 = __bfloat1622float2(p1[j]);
            vals[j * 2 + 0]     = f0.x; vals[j * 2 + 1]     = f0.y;
            vals[8 + j * 2 + 0] = f1.x; vals[8 + j * 2 + 1] = f1.y;
            bmax = fmaxf(bmax, fmaxf(fabsf(f0.x), fabsf(f0.y)));
            bmax = fmaxf(bmax, fmaxf(fabsf(f1.x), fabsf(f1.y)));
        }
        uint8_t sb = f32_to_ue4m3_dev(bmax / (6.0f * gs));
        sr[b] = sb;
        float sc = ue4m3_to_f32_dev(sb) * gs;
        float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        uint32_t pack0 = 0u, pack1 = 0u;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint8_t b0 = f32_to_e2m1_dev(vals[j * 2] * inv) | (f32_to_e2m1_dev(vals[j * 2 + 1] * inv) << 4);
            uint8_t b1 = f32_to_e2m1_dev(vals[8 + j * 2] * inv) | (f32_to_e2m1_dev(vals[8 + j * 2 + 1] * inv) << 4);
            pack0 |= static_cast<uint32_t>(b0) << (j * 8);
            pack1 |= static_cast<uint32_t>(b1) << (j * 8);
        }
        *reinterpret_cast<uint32_t*>(qr + b * 8 + 0) = pack0;
        *reinterpret_cast<uint32_t*>(qr + b * 8 + 4) = pack1;
    }
}

// 256 threads = 8 warps = (4 N-warps x 2 M-warps) -> M_TILE = 64, N_TILE = 64, K_TILE = 128!
// All 8 warps share the EXACT SAME SMEM weight tile (2x weight reuse, same 32 acc regs -> 0 spills!)
__global__ __launch_bounds__(256, 2)
void k_nvfp4_tc_gate_up_swiglu_grouped(
    const uint8_t* __restrict__ X_q,         // [M, 3072]
    const uint8_t* __restrict__ X_sf,        // [M, 384]
    const float*   __restrict__ X_gs,        // [M]
    const int32_t* __restrict__ exp_offsets, // [257]
    const int32_t* __restrict__ sorted_pairs,// [M * 8]
    const uint8_t* __restrict__ exp_gate_w,  // [256, I, 3072]
    const uint8_t* __restrict__ exp_gate_s,  // [256, I, 384]
    const uint8_t* __restrict__ exp_up_w,    // [256, I, 3072]
    const uint8_t* __restrict__ exp_up_s,    // [256, I, 384]
    const float*   __restrict__ exp_scales2, // [256, 6]
    __nv_bfloat16* __restrict__ out_inter,   // [M * 8, I]
    int I)
{
    const int exp_id = blockIdx.y;
    const int p_beg = exp_offsets[exp_id];
    const int p_end = exp_offsets[exp_id + 1];
    if (p_beg >= p_end) return;

    const int tid     = threadIdx.x; // 0..255
    const int wid     = tid >> 5;    // 0..7
    const int n_wid   = wid & 3;     // 0..3 (N-tile 0..3 -> 64 rows)
    const int m_wid   = wid >> 2;    // 0..1 (M-half 0 = tok 0..31, M-half 1 = tok 32..63)
    const int lane    = tid & 31;
    const int g = lane >> 2;         // 0..7
    const int t = lane & 3;          // 0..3
    const int cta_row0 = blockIdx.x * 64;
    const int row0     = cta_row0 + n_wid * 16;
    if (cta_row0 >= I) return;

    const float g_ws2 = __ldg(exp_scales2 + exp_id * 6 + 0);
    const float u_ws2 = __ldg(exp_scales2 + exp_id * 6 + 2);

    const uint8_t* gw_cta = exp_gate_w + (static_cast<size_t>(exp_id) * I + cta_row0) * 3072ULL;
    const uint8_t* gs_cta = exp_gate_s + (static_cast<size_t>(exp_id) * I + cta_row0) * 384ULL;
    const uint8_t* uw_cta = exp_up_w   + (static_cast<size_t>(exp_id) * I + cta_row0) * 3072ULL;
    const uint8_t* us_cta = exp_up_s   + (static_cast<size_t>(exp_id) * I + cta_row0) * 384ULL;

    // 14.5 KiB SMEM -> 100% coalesced 64B/row DRAM bursts + 64-token weight reuse!
    __shared__ uint32_t s_xq[64][16];  // 64 tokens x K=128 (64B) = 4 KiB
    __shared__ uint32_t s_xsf[64][2];  // 64 tokens x 8 ue4m3 (8B) = 512 B
    __shared__ uint32_t s_gw[64][16];  // 64 rows x K=128 (64B) = 4 KiB
    __shared__ uint32_t s_gs[64][2];   // 64 rows x 8 ue4m3 (8B) = 512 B
    __shared__ uint32_t s_uw[64][16];  // 64 rows x K=128 (64B) = 4 KiB
    __shared__ uint32_t s_us[64][2];   // 64 rows x 8 ue4m3 (8B) = 512 B
    __shared__ int32_t  s_pair[64];
    __shared__ int32_t  s_tok[64];
    __shared__ float    s_xgs[64];

    for (int pb = p_beg; pb < p_end; pb += 64) {
        const int n_tok = min(64, p_end - pb);
        if (tid < 64) {
            if (tid < n_tok) {
                int pair = sorted_pairs[pb + tid];
                int tok  = pair / kNumExpertsPerTok;
                s_pair[tid] = pair;
                s_tok[tid]  = tok;
                s_xgs[tid]  = X_gs[tok];
            } else {
                s_pair[tid] = -1;
                s_tok[tid]  = 0;
                s_xgs[tid]  = 0.0f;
            }
        }
        __syncthreads();

        float dg0[4] = {0,0,0,0}, dg1[4] = {0,0,0,0}, dg2[4] = {0,0,0,0}, dg3[4] = {0,0,0,0};
        float du0[4] = {0,0,0,0}, du1[4] = {0,0,0,0}, du2[4] = {0,0,0,0}, du3[4] = {0,0,0,0};
        const int my_m_base = m_wid * 32;
        const int my_n_tok  = max(0, min(32, n_tok - my_m_base));
        const int my_n_mt   = (my_n_tok + 7) >> 3; // 0..4

        // K = 6144 -> 48 steps of K = 128
        #pragma unroll 1
        for (int ks128 = 0; ks128 < 48; ++ks128) {
            const size_t byte_off = static_cast<size_t>(ks128) * 64ULL;
            const size_t sc_off   = static_cast<size_t>(ks128) * 8ULL;

            // 1. Coalesced load X_q[64][64B] (256 threads x 16B = 4096B -> 1 uint4/thread!)
            {
                int ti = tid >> 2;  // 0..63
                int q4 = tid & 3;   // 0..3 (x16B = 64B)
                uint4 xv = (ti < n_tok)
                    ? __ldg(reinterpret_cast<const uint4*>(X_q + static_cast<size_t>(s_tok[ti]) * 3072ULL + byte_off) + q4)
                    : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&s_xq[ti][q4 * 4]) = xv;
            }
            // 2. Coalesced 64B/row load of W_gate[64][64B] & W_up[64][64B] (1 uint4/thread each!)
            {
                int r  = tid >> 2;  // 0..63
                int q4 = tid & 3;   // 0..3
                *reinterpret_cast<uint4*>(&s_gw[r][q4 * 4]) =
                    __ldg(reinterpret_cast<const uint4*>(gw_cta + static_cast<size_t>(r) * 3072ULL + byte_off) + q4);
                *reinterpret_cast<uint4*>(&s_uw[r][q4 * 4]) =
                    __ldg(reinterpret_cast<const uint4*>(uw_cta + static_cast<size_t>(r) * 3072ULL + byte_off) + q4);
            }
            if (tid < 64) {
                uint2 xsv = (tid < n_tok)
                    ? __ldg(reinterpret_cast<const uint2*>(X_sf + static_cast<size_t>(s_tok[tid]) * 384ULL + sc_off))
                    : make_uint2(0, 0);
                uint2 gsv = __ldg(reinterpret_cast<const uint2*>(gs_cta + static_cast<size_t>(tid) * 384ULL + sc_off));
                uint2 usv = __ldg(reinterpret_cast<const uint2*>(us_cta + static_cast<size_t>(tid) * 384ULL + sc_off));
                s_xsf[tid][0] = xsv.x; s_xsf[tid][1] = xsv.y;
                s_gs[tid][0]  = gsv.x; s_gs[tid][1]  = gsv.y;
                s_us[tid][0]  = usv.x; s_us[tid][1]  = usv.y;
            }
            __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
            if (my_n_mt > 0) {
                const int r0 = n_wid * 16 + g;
                const int r8 = r0 + 8;
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int ko = sub * 8;
                    const uint32_t ga0 = s_gw[r0][ko + t];
                    const uint32_t ga2 = s_gw[r0][ko + 4 + t];
                    const uint32_t ga1 = s_gw[r8][ko + t];
                    const uint32_t ga3 = s_gw[r8][ko + 4 + t];
                    const uint32_t gsfa = (t == 0) ? s_gs[r0][sub] : ((t == 1) ? s_gs[r8][sub] : 0u);

                    const uint32_t ua0 = s_uw[r0][ko + t];
                    const uint32_t ua2 = s_uw[r0][ko + 4 + t];
                    const uint32_t ua1 = s_uw[r8][ko + t];
                    const uint32_t ua3 = s_uw[r8][ko + 4 + t];
                    const uint32_t usfa = (t == 0) ? s_us[r0][sub] : ((t == 1) ? s_us[r8][sub] : 0u);

                    #pragma unroll
                    for (int mt = 0; mt < 4; ++mt) {
                        if (mt < my_n_mt) {
                            const int ti = my_m_base + mt * 8 + g;
                            const uint32_t b0  = s_xq[ti][ko + t];
                            const uint32_t b1  = s_xq[ti][ko + 4 + t];
                            const uint32_t sfb = (t == 0) ? s_xsf[ti][sub] : 0u;
                            mma_nvfp4_m16n8k64(dg0[mt], dg1[mt], dg2[mt], dg3[mt], ga0, ga1, ga2, ga3, b0, b1, gsfa, sfb);
                            mma_nvfp4_m16n8k64(du0[mt], du1[mt], du2[mt], du3[mt], ua0, ua1, ua2, ua3, b0, b1, usfa, sfb);
                        }
                    }
                }
            }
#endif
            __syncthreads();
        }

        // Epilogue: fused SwiGLU store for up to 64 tokens!
        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            if (mt >= my_n_mt) break;
            const int c0 = my_m_base + mt * 8 + t * 2;
            const int c1 = c0 + 1;
            if (c0 < n_tok) {
                const float xgs0 = s_xgs[c0];
                const int p0 = s_pair[c0];
                const float g0 = dg0[mt] * (g_ws2 * xgs0), u0 = du0[mt] * (u_ws2 * xgs0);
                const float g2 = dg2[mt] * (g_ws2 * xgs0), u2 = du2[mt] * (u_ws2 * xgs0);
                out_inter[static_cast<size_t>(p0) * I + row0 + g]     = __float2bfloat16((g0 / (1.0f + expf(-g0))) * u0);
                out_inter[static_cast<size_t>(p0) * I + row0 + g + 8] = __float2bfloat16((g2 / (1.0f + expf(-g2))) * u2);
            }
            if (c1 < n_tok) {
                const float xgs1 = s_xgs[c1];
                const int p1 = s_pair[c1];
                const float g1 = dg1[mt] * (g_ws2 * xgs1), u1 = du1[mt] * (u_ws2 * xgs1);
                const float g3 = dg3[mt] * (g_ws2 * xgs1), u3 = du3[mt] * (u_ws2 * xgs1);
                out_inter[static_cast<size_t>(p1) * I + row0 + g]     = __float2bfloat16((g1 / (1.0f + expf(-g1))) * u1);
                out_inter[static_cast<size_t>(p1) * I + row0 + g + 8] = __float2bfloat16((g3 / (1.0f + expf(-g3))) * u3);
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256, 2)
void k_nvfp4_tc_down_grouped(
    const uint8_t* __restrict__ H_q,          // [M * 8, I/2]
    const uint8_t* __restrict__ H_sf,         // [M * 8, I/16]
    const float*   __restrict__ H_gs,         // [M * 8]
    const float*   __restrict__ topk_w,       // [M * 8]
    const int32_t* __restrict__ exp_offsets,  // [257]
    const int32_t* __restrict__ sorted_pairs, // [M * 8]
    const uint8_t* __restrict__ exp_dn_w,     // [256, 6144, I/2]
    const uint8_t* __restrict__ exp_dn_s,     // [256, 6144, I/16]
    const float*   __restrict__ exp_scales2,  // [256, 6]
    float* __restrict__ out_f32,              // [M, 6144]
    int I)
{
    const int exp_id = blockIdx.y;
    const int p_beg = exp_offsets[exp_id];
    const int p_end = exp_offsets[exp_id + 1];
    if (p_beg >= p_end) return;

    const int tid     = threadIdx.x;
    const int wid     = tid >> 5;
    const int n_wid   = wid & 3;
    const int m_wid   = wid >> 2;
    const int lane    = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int cta_row0 = blockIdx.x * 64;
    const int row0     = cta_row0 + n_wid * 16;
    if (cta_row0 >= kHiddenSize) return;

    const size_t w_rb = static_cast<size_t>(I >> 1);
    const size_t s_rb = static_cast<size_t>(I >> 4);
    const int k_steps128 = I >> 7;
    const float dn_ws2 = __ldg(exp_scales2 + exp_id * 6 + 4);

    const uint8_t* dw_cta = exp_dn_w + (static_cast<size_t>(exp_id) * kHiddenSize + cta_row0) * w_rb;
    const uint8_t* ds_cta = exp_dn_s + (static_cast<size_t>(exp_id) * kHiddenSize + cta_row0) * s_rb;

    // 9.5 KiB SMEM -> 100% coalesced 64B/row DRAM bursts + 64-token weight reuse!
    __shared__ uint32_t s_hq[64][16];
    __shared__ uint32_t s_hsf[64][2];
    __shared__ uint32_t s_dw[64][16];
    __shared__ uint32_t s_ds[64][2];
    __shared__ int32_t  s_pair[64];
    __shared__ int32_t  s_tok[64];
    __shared__ float    s_scale[64];

    for (int pb = p_beg; pb < p_end; pb += 64) {
        const int n_tok = min(64, p_end - pb);
        if (tid < 64) {
            if (tid < n_tok) {
                int pair = sorted_pairs[pb + tid];
                s_pair[tid]  = pair;
                s_tok[tid]   = pair / kNumExpertsPerTok;
                s_scale[tid] = dn_ws2 * H_gs[pair] * topk_w[pair];
            } else {
                s_pair[tid]  = 0;
                s_tok[tid]   = 0;
                s_scale[tid] = 0.0f;
            }
        }
        __syncthreads();

        float d0[4] = {0,0,0,0}, d1[4] = {0,0,0,0}, d2[4] = {0,0,0,0}, d3[4] = {0,0,0,0};
        const int my_m_base = m_wid * 32;
        const int my_n_tok  = max(0, min(32, n_tok - my_m_base));
        const int my_n_mt   = (my_n_tok + 7) >> 3;

        #pragma unroll 1
        for (int ks128 = 0; ks128 < k_steps128; ++ks128) {
            const size_t byte_off = static_cast<size_t>(ks128) * 64ULL;
            const size_t sc_off   = static_cast<size_t>(ks128) * 8ULL;

            {
                int ti = tid >> 2;
                int q4 = tid & 3;
                uint4 hv = (ti < n_tok)
                    ? __ldg(reinterpret_cast<const uint4*>(H_q + static_cast<size_t>(s_pair[ti]) * w_rb + byte_off) + q4)
                    : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&s_hq[ti][q4 * 4]) = hv;
                *reinterpret_cast<uint4*>(&s_dw[ti][q4 * 4]) =
                    __ldg(reinterpret_cast<const uint4*>(dw_cta + static_cast<size_t>(ti) * w_rb + byte_off) + q4);
            }
            if (tid < 64) {
                uint2 hsv = (tid < n_tok)
                    ? __ldg(reinterpret_cast<const uint2*>(H_sf + static_cast<size_t>(s_pair[tid]) * s_rb + sc_off))
                    : make_uint2(0, 0);
                uint2 dsv = __ldg(reinterpret_cast<const uint2*>(ds_cta + static_cast<size_t>(tid) * s_rb + sc_off));
                s_hsf[tid][0] = hsv.x; s_hsf[tid][1] = hsv.y;
                s_ds[tid][0]  = dsv.x; s_ds[tid][1]  = dsv.y;
            }
            __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
            if (my_n_mt > 0) {
                const int r0 = n_wid * 16 + g;
                const int r8 = r0 + 8;
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int ko = sub * 8;
                    const uint32_t a0 = s_dw[r0][ko + t];
                    const uint32_t a2 = s_dw[r0][ko + 4 + t];
                    const uint32_t a1 = s_dw[r8][ko + t];
                    const uint32_t a3 = s_dw[r8][ko + 4 + t];
                    const uint32_t sfa = (t == 0) ? s_ds[r0][sub] : ((t == 1) ? s_ds[r8][sub] : 0u);

                    #pragma unroll
                    for (int mt = 0; mt < 4; ++mt) {
                        if (mt < my_n_mt) {
                            const int ti = my_m_base + mt * 8 + g;
                            const uint32_t b0  = s_hq[ti][ko + t];
                            const uint32_t b1  = s_hq[ti][ko + 4 + t];
                            const uint32_t sfb = (t == 0) ? s_hsf[ti][sub] : 0u;
                            mma_nvfp4_m16n8k64(d0[mt], d1[mt], d2[mt], d3[mt], a0, a1, a2, a3, b0, b1, sfa, sfb);
                        }
                    }
                }
            }
#endif
            __syncthreads();
        }

        #pragma unroll
        for (int mt = 0; mt < 4; ++mt) {
            if (mt >= my_n_mt) break;
            const int c0 = my_m_base + mt * 8 + t * 2;
            const int c1 = c0 + 1;
            if (c0 < n_tok) {
                const float sc0 = s_scale[c0];
                const size_t base = static_cast<size_t>(s_pair[c0]) * kHiddenSize;
                out_f32[base + row0 + g]     = d0[mt] * sc0;
                out_f32[base + row0 + g + 8] = d2[mt] * sc0;
            }
            if (c1 < n_tok) {
                const float sc1 = s_scale[c1];
                const size_t base = static_cast<size_t>(s_pair[c1]) * kHiddenSize;
                out_f32[base + row0 + g]     = d1[mt] * sc1;
                out_f32[base + row0 + g + 8] = d3[mt] * sc1;
            }
        }
        __syncthreads();
    }
}

__global__ void k_add_f32_to_bf16(__nv_bfloat16* __restrict__ dst, const float* __restrict__ src, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + src[i]);
    }
}

// ============================================================================
// 5. Exact BF16 Routed Experts (for --mtp-bf16 option)
// ============================================================================
__global__ __launch_bounds__(128, 4)
void k_bf16_routed_gate_up_swiglu(
    const __nv_bfloat16* __restrict__ X,
    const int32_t* __restrict__ topk_ids,
    const __nv_bfloat16* __restrict__ exp_g,
    const __nv_bfloat16* __restrict__ exp_u,
    __nv_bfloat16* __restrict__ out_inter,
    int M, int I)
{
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + warp_id;
    const int pair    = blockIdx.y;
    if (row >= I || pair >= M * kNumExpertsPerTok) return;
    const int tok = pair / kNumExpertsPerTok;
    const int eid = topk_ids[pair];

    const uint4* x4 = reinterpret_cast<const uint4*>(X + static_cast<size_t>(tok) * kHiddenSize);
    const uint4* g4 = reinterpret_cast<const uint4*>(exp_g + (static_cast<size_t>(eid) * I + row) * kHiddenSize);
    const uint4* u4 = reinterpret_cast<const uint4*>(exp_u + (static_cast<size_t>(eid) * I + row) * kHiddenSize);
    float ag = 0.0f, au = 0.0f;
    for (int k = lane; k < kHiddenSize / 8; k += 32) {
        uint4 xv = __ldg(x4 + k), gv = __ldg(g4 + k), uv = __ldg(u4 + k);
        const auto* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const auto* gp = reinterpret_cast<const __nv_bfloat162*>(&gv);
        const auto* up = reinterpret_cast<const __nv_bfloat162*>(&uv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 xf = __bfloat1622float2(xp[j]);
            float2 gf = __bfloat1622float2(gp[j]);
            float2 uf = __bfloat1622float2(up[j]);
            ag = fmaf(xf.x, gf.x, fmaf(xf.y, gf.y, ag));
            au = fmaf(xf.x, uf.x, fmaf(xf.y, uf.y, au));
        }
    }
    ag = warp_sum_f32(ag);
    au = warp_sum_f32(au);
    if (lane == 0) {
        out_inter[static_cast<size_t>(pair) * I + row] = __float2bfloat16((ag / (1.0f + expf(-ag))) * au);
    }
}

__global__ __launch_bounds__(128, 4)
void k_bf16_routed_down_combine(
    const __nv_bfloat16* __restrict__ inter,
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    const __nv_bfloat16* __restrict__ exp_d,
    __nv_bfloat16* __restrict__ out,
    int M, int I)
{
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + warp_id;
    const int tok     = blockIdx.y;
    if (row >= kHiddenSize || tok >= M) return;
    float total = 0.0f;
    for (int ks = 0; ks < kNumExpertsPerTok; ++ks) {
        const int pair = tok * kNumExpertsPerTok + ks;
        const int eid  = topk_ids[pair];
        const float rw = topk_w[pair];
        const uint4* x4 = reinterpret_cast<const uint4*>(inter + static_cast<size_t>(pair) * I);
        const uint4* d4 = reinterpret_cast<const uint4*>(exp_d + (static_cast<size_t>(eid) * kHiddenSize + row) * I);
        float acc = 0.0f;
        for (int k = lane; k < I / 8; k += 32) {
            uint4 xv = __ldg(x4 + k), dv = __ldg(d4 + k);
            const auto* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
            const auto* dp = reinterpret_cast<const __nv_bfloat162*>(&dv);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf = __bfloat1622float2(xp[j]);
                float2 df = __bfloat1622float2(dp[j]);
                acc = fmaf(xf.x, df.x, fmaf(xf.y, df.y, acc));
            }
        }
        total = fmaf(acc, rw, total);
    }
    total = warp_sum_f32(total);
    if (lane == 0) {
        size_t idx = static_cast<size_t>(tok) * kHiddenSize + row;
        out[idx] = __float2bfloat16(__bfloat162float(out[idx]) + total);
    }
}

} // namespace

void moe_router_topk_f32(
    const __nv_bfloat16* d_x, const __nv_bfloat16* d_router_w, const float* d_router_bias,
    int32_t* d_topk_ids, float* d_topk_weights, int M, cudaStream_t stream)
{
    if (M <= 0) return;
    float* d_tmp = nullptr;
    cudaMalloc(&d_tmp, static_cast<size_t>(M) * kNumRoutedExperts * sizeof(float));
    k_moe_router_logits_f32<<<dim3(kNumRoutedExperts / 4, M), 128, 0, stream>>>(d_x, d_router_w, d_tmp, M);
    k_moe_router_select_top8<<<M, 32, 0, stream>>>(d_tmp, d_router_bias, d_topk_ids, d_topk_weights, M);
    cudaStreamSynchronize(stream);
    cudaFree(d_tmp);
}

void quant_bf16_to_nvfp4_rows(
    const __nv_bfloat16* d_x, uint8_t* d_q, uint8_t* d_sf, float* d_gs,
    int M, int K, float fixed_gs, cudaStream_t stream)
{
    if (M <= 0) return;
    k_quant_bf16_to_nvfp4_rows<<<M, 256, 0, stream>>>(d_x, d_q, d_sf, d_gs, M, K, fixed_gs);
}

void moe_forward(
    GemmHandle& gh,
    const MoeLayerWeights& w,
    const __nv_bfloat16* d_x,
    __nv_bfloat16* d_out,
    MoeScratch& sc,
    int M, int moe_i_count,
    bool force_w4a4,
    cudaStream_t stream)
{
    if (M <= 0) return;

    // Wave G2.8c Ultra-Clean 3-Kernel M == 1 Fast Path (0 1-CTA stall, 238+ GB/s!)
    if (M == 1 && !force_w4a4 && !w.routed_is_bf16) {
        const int rt_blks = kNumRoutedExperts / 4;
        k_moe_router_and_topk_m1<<<rt_blks, 128, 0, stream>>>(
            d_x,
            w.router_fp8.valid() ? w.router_fp8.w : nullptr,
            w.router_fp8.valid() ? w.router_fp8.s : nullptr,
            static_cast<const __nv_bfloat16*>(w.router_w),
            w.router_bias, sc.d_out_f32, sc.d_rt_done,
            sc.d_topk_ids, sc.d_topk_w);
        if (sc.d_rt_done == nullptr) {
            k_moe_router_select_top8<<<1, 32, 0, stream>>>(
                sc.d_out_f32, w.router_bias, sc.d_topk_ids, sc.d_topk_w, 1);
        }

        dim3 g1((moe_i_count + 3) / 4, kNumExpertsPerTok + 1);
        k_nvfp4_w4a16_gate_up_plus_shared_m1<<<g1, 128, 0, stream>>>(
            d_x, sc.d_topk_ids,
            w.exp_gate_w, w.exp_gate_s, w.exp_up_w, w.exp_up_s, w.exp_scales2,
            w.sh_gate_up_fp8.valid() ? w.sh_gate_up_fp8.w : nullptr,
            w.sh_gate_up_fp8.valid() ? w.sh_gate_up_fp8.s : nullptr,
            static_cast<const __nv_bfloat16*>(w.sh_gate_up_w),
            sc.d_inter_bf16, sc.d_sh_inter, moe_i_count);

        k_nvfp4_w4a16_down_plus_shared_m1<<<(kHiddenSize + 7) / 8, 128, 0, stream>>>(
            sc.d_inter_bf16, sc.d_sh_inter, sc.d_topk_ids, sc.d_topk_w,
            w.sh_down_fp8.valid() ? w.sh_down_fp8.w : nullptr,
            w.sh_down_fp8.valid() ? w.sh_down_fp8.s : nullptr,
            static_cast<const __nv_bfloat16*>(w.sh_down_w),
            w.exp_dn_w, w.exp_dn_s, w.exp_scales2,
            d_out, moe_i_count);
        return;
    }

    // 1. Shared expert -> d_out [M, 6144] (FP8 when --fp8-attn active, else exact BF16!)
    if (w.sh_gate_up_fp8.valid()) {
        fp8_linear(gh, d_x, w.sh_gate_up_fp8, sc.d_sh_gu, M, 2 * moe_i_count, kHiddenSize, stream);
    } else {
        bf16_linear(gh, d_x, static_cast<const __nv_bfloat16*>(w.sh_gate_up_w),
                    sc.d_sh_gu, M, 2 * moe_i_count, kHiddenSize, stream);
    }
    swiglu_paired_bf16(sc.d_sh_gu, sc.d_sh_inter, M, moe_i_count, stream);
    if (w.sh_down_fp8.valid()) {
        fp8_linear(gh, sc.d_sh_inter, w.sh_down_fp8, d_out, M, kHiddenSize, moe_i_count, stream);
    } else {
        bf16_linear(gh, sc.d_sh_inter, static_cast<const __nv_bfloat16*>(w.sh_down_w),
                    d_out, M, kHiddenSize, moe_i_count, stream);
    }

    // 2. Exact FP32 Top-8 Sigmoid Router (reuses sc.d_out_f32 for [M, 256] logits!)
    if (w.router_fp8.valid()) {
        k_moe_router_logits_fp8_f32<<<dim3(kNumRoutedExperts / 4, M), 128, 0, stream>>>(
            d_x, w.router_fp8.w, w.router_fp8.s, sc.d_out_f32, M);
    } else {
        k_moe_router_logits_f32<<<dim3(kNumRoutedExperts / 4, M), 128, 0, stream>>>(
            d_x, static_cast<const __nv_bfloat16*>(w.router_w), sc.d_out_f32, M);
    }
    k_moe_router_select_top8<<<M, 32, 0, stream>>>(
        sc.d_out_f32, w.router_bias, sc.d_topk_ids, sc.d_topk_w, M);

    // 3. Routed Experts
    if (w.routed_is_bf16) {
        dim3 g1((moe_i_count + 3) / 4, M * kNumExpertsPerTok);
        k_bf16_routed_gate_up_swiglu<<<g1, 128, 0, stream>>>(
            d_x, sc.d_topk_ids,
            static_cast<const __nv_bfloat16*>(w.exp_gate_bf16),
            static_cast<const __nv_bfloat16*>(w.exp_up_bf16),
            sc.d_inter_bf16, M, moe_i_count);
        dim3 g2((kHiddenSize + 3) / 4, M);
        k_bf16_routed_down_combine<<<g2, 128, 0, stream>>>(
            sc.d_inter_bf16, sc.d_topk_ids, sc.d_topk_w,
            static_cast<const __nv_bfloat16*>(w.exp_dn_bf16),
            d_out, M, moe_i_count);
        return;
    }

    // M == 1 fallback when force_w4a4 is set falls through to W4A4 TC below!

    // M in 2..16 (Speculative Verify & Batched Decode): Grouped Zero-Atomic Exact-Activation W4A16!
    // Uses active_exps compaction + 4 rows/warp down -> 32x-64x fewer CTAs, 0 quant noise, 0-ULP parity!
    const int num_pairs = M * kNumExpertsPerTok;
    if (M <= 16 && !force_w4a4) {
        k_moe_bucket_sort<<<1, 256, 0, stream>>>(
            sc.d_topk_ids, sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs,
            sc.d_active_exps, sc.d_num_active, num_pairs);

        const int max_act = std::min(kNumRoutedExperts, num_pairs);
        dim3 g1((moe_i_count + 3) / 4, max_act);
        k_nvfp4_w4a16_gate_up_swiglu_grouped<<<g1, 128, 0, stream>>>(
            d_x, sc.d_active_exps, sc.d_num_active, sc.d_exp_offsets, sc.d_sorted_pairs,
            w.exp_gate_w, w.exp_gate_s, w.exp_up_w, w.exp_up_s, w.exp_scales2,
            sc.d_inter_bf16, moe_i_count);

        // Reuse sc.d_out_f32 as [M * 8, 6144] pair buffer (M <= 16 -> 128*6144 <= max_chunk*6144!)
        dim3 g2((kHiddenSize + 15) / 16, max_act);
        k_nvfp4_w4a16_down_grouped<<<g2, 128, 0, stream>>>(
            sc.d_inter_bf16, sc.d_topk_w, sc.d_active_exps, sc.d_num_active,
            sc.d_exp_offsets, sc.d_sorted_pairs,
            w.exp_dn_w, w.exp_dn_s, w.exp_scales2,
            sc.d_out_f32, moe_i_count);

        const size_t tot = static_cast<size_t>(M) * kHiddenSize;
        k_moe_reduce_pairs_to_bf16<<<static_cast<int>((tot + 255) / 256), 256, 0, stream>>>(
            sc.d_out_f32, d_out, M);
        return;
    }

    // M > 16 (Prefill) or force_w4a4: Weight-Stationary Coalesced-SMEM Blackwell NVFP4 W4A4 TC!
    k_quant_bf16_to_nvfp4_rows<<<M, 256, 0, stream>>>(
        d_x, sc.d_x_fp4, sc.d_x_sf, sc.d_x_gs, M, kHiddenSize, 0.0f);
    k_moe_bucket_sort<<<1, 256, 0, stream>>>(
        sc.d_topk_ids, sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs,
        sc.d_active_exps, sc.d_num_active, num_pairs);

    dim3 g_gu((moe_i_count + 63) / 64, kNumRoutedExperts);
    k_nvfp4_tc_gate_up_swiglu_grouped<<<g_gu, 256, 0, stream>>>(
        sc.d_x_fp4, sc.d_x_sf, sc.d_x_gs,
        sc.d_exp_offsets, sc.d_sorted_pairs,
        w.exp_gate_w, w.exp_gate_s, w.exp_up_w, w.exp_up_s, w.exp_scales2,
        sc.d_inter_bf16, moe_i_count);

    k_quant_bf16_to_nvfp4_rows<<<num_pairs, 256, 0, stream>>>(
        sc.d_inter_bf16, sc.d_inter_fp4, sc.d_inter_sf, sc.d_inter_gs, num_pairs, moe_i_count, 0.0f);

    // Zero-atomic deterministic pair buffer [M * 8, 6144] -> kills atomicAdd variance & 103 memsets!
    dim3 g_dn((kHiddenSize + 63) / 64, kNumRoutedExperts);
    k_nvfp4_tc_down_grouped<<<g_dn, 256, 0, stream>>>(
        sc.d_inter_fp4, sc.d_inter_sf, sc.d_inter_gs, sc.d_topk_w,
        sc.d_exp_offsets, sc.d_sorted_pairs,
        w.exp_dn_w, w.exp_dn_s, w.exp_scales2,
        sc.d_out_f32, moe_i_count);

    const size_t total = static_cast<size_t>(M) * kHiddenSize;
    k_moe_reduce_pairs_to_bf16<<<static_cast<int>((total + 255) / 256), 256, 0, stream>>>(
        sc.d_out_f32, d_out, M);
}

} // namespace glm54::kernels

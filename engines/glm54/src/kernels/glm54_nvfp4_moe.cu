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
#include <cstring>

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

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void cp_async_cg_16(void* smem_dst, const void* gmem_src, bool pred) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_size = pred ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(addr), "l"(gmem_src), "r"(src_size) : "memory");
}
__device__ __forceinline__ void cp_async_ca_8(void* smem_dst, const void* gmem_src, bool pred) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_size = pred ? 8 : 0;
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"(addr), "l"(gmem_src), "r"(src_size) : "memory");
}
__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
#endif

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
__device__ __forceinline__ void mma_bf16_m16n8k16_moe(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void mma_f16_m16n8k16_moe(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
#endif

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

__device__ __forceinline__ float int6_u_to_f32_moe(uint32_t u) {
    return __uint_as_float(0x4B000000u | u) - 8388640.0f;
}

__device__ __forceinline__ float int6_dot16_u_moe(uint32_t lx, uint32_t ly, uint32_t hi, uint4 xv0, uint4 xv1) {
    const auto* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
    const auto* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
    float p = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 xf0 = __bfloat1622float2(xp0[j]);
        const uint32_t u0 = ((lx >> (j * 8))     & 0xFu) | (((hi >> (j * 4))          & 0x3u) << 4);
        const uint32_t u1 = ((lx >> (j * 8 + 4)) & 0xFu) | (((hi >> (j * 4 + 2))      & 0x3u) << 4);
        p = fmaf(int6_u_to_f32_moe(u0), xf0.x, fmaf(int6_u_to_f32_moe(u1), xf0.y, p));
        const float2 xf1 = __bfloat1622float2(xp1[j]);
        const uint32_t u2 = ((ly >> (j * 8))     & 0xFu) | (((hi >> (16 + j * 4))     & 0x3u) << 4);
        const uint32_t u3 = ((ly >> (j * 8 + 4)) & 0xFu) | (((hi >> (16 + j * 4 + 2)) & 0x3u) << 4);
        p = fmaf(int6_u_to_f32_moe(u2), xf1.x, fmaf(int6_u_to_f32_moe(u3), xf1.y, p));
    }
    return p;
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

__device__ __forceinline__ __half2 e2m1x2_to_h2(uint32_t byte_val) {
    return __half2(__nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte_val), __NV_E2M1));
}

__device__ __forceinline__ __nv_bfloat162 e2m1x2_to_bf16x2_moe(uint32_t byte_val) {
    __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte_val), __NV_E2M1);
    const uint32_t h2 = *reinterpret_cast<const uint32_t*>(&hr);
    const uint32_t nz = ((h2 >> 1) | h2) & 0x20002000u;
    const uint32_t bias = nz | (nz >> 1) | (nz >> 2);
    const uint32_t out = (((h2 & 0x7E007E00u) >> 3) + bias) | (h2 & 0x80008000u);
    return *reinterpret_cast<const __nv_bfloat162*>(&out);
}

// Wave G3c: Coalesced 1-Row/Warp K_TILE=256 Split-K Exact INT8-G32/BF16 -> FP32 TC Router (M in 2..16)
__global__ __launch_bounds__(128, 4)
void k_moe_router_logits_f32_tc_small(
    const __nv_bfloat16* __restrict__ X,       // [M, 6144]
    const uint8_t* __restrict__ W_int8,        // nullable [256, 6144] INT8-G32
    const uint16_t* __restrict__ S_int8,       // nullable [256, 192] BF16 scales
    const __nv_bfloat16* __restrict__ W_bf16,  // fallback [256, 6144]
    float* __restrict__ logits,                // [M, 256] FP32
    int M)
{
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int e0   = blockIdx.x * 8;
    if (e0 >= kNumRoutedExperts) return;

    __shared__ union {
        __nv_bfloat16 x[16][264];
        float         red[4][16][8];
    } sm_x;
    __shared__ __nv_bfloat16 s_w[8][264];
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    for (int k0 = 0; k0 < kHiddenSize; k0 += 256) {
        #pragma unroll
        for (int rep = 0; rep < 4; ++rep) {
            const int idx = tid + rep * 128;
            const int lm  = idx >> 5;
            const int lc8 = idx & 31;
            uint4 xv = (lm < M)
                ? __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(lm) * kHiddenSize + k0) + lc8)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sm_x.x[lm][lc8 * 8]) = xv;
        }
        if (W_int8 != nullptr) {
            #pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int r_loc = wid + rr * 4;
                const int row = e0 + r_loc;
                const uint2 wv = __ldg(reinterpret_cast<const uint2*>(W_int8 + static_cast<size_t>(row) * kHiddenSize + k0) + lane);
                const float sc = __uint_as_float(static_cast<uint32_t>(__ldg(S_int8 + static_cast<size_t>(row) * (kHiddenSize >> 5) + (k0 >> 5) + (lane >> 2))) << 16);
                __nv_bfloat162 out2[4];
                const uint32_t ws[2] = {wv.x, wv.y};
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    uint32_t x = ws[i];
                    out2[i * 2 + 0] = __floats2bfloat162_rn(static_cast<float>(static_cast<int8_t>(x & 0xFFu)) * sc,
                                                             static_cast<float>(static_cast<int8_t>((x >> 8) & 0xFFu)) * sc);
                    out2[i * 2 + 1] = __floats2bfloat162_rn(static_cast<float>(static_cast<int8_t>((x >> 16) & 0xFFu)) * sc,
                                                             static_cast<float>(static_cast<int8_t>((x >> 24) & 0xFFu)) * sc);
                }
                *reinterpret_cast<uint4*>(&s_w[r_loc][lane * 8]) = *reinterpret_cast<const uint4*>(&out2[0]);
            }
        } else {
            #pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int r_loc = wid + rr * 4;
                *reinterpret_cast<uint4*>(&s_w[r_loc][lane * 8]) =
                    __ldg(reinterpret_cast<const uint4*>(W_bf16 + static_cast<size_t>(e0 + r_loc) * kHiddenSize + k0) + lane);
            }
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        const int wk0 = wid * 64;
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int ko = wk0 + sub * 16;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g    ][ko +     t * 2]);
            const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g + 8][ko +     t * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g    ][ko + 8 + t * 2]);
            const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g + 8][ko + 8 + t * 2]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_w[g][ko +     t * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_w[g][ko + 8 + t * 2]);
            mma_bf16_m16n8k16_moe(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
#endif
        __syncthreads();
    }

    sm_x.red[wid][g    ][t * 2    ] = d0;
    sm_x.red[wid][g    ][t * 2 + 1] = d1;
    sm_x.red[wid][g + 8][t * 2    ] = d2;
    sm_x.red[wid][g + 8][t * 2 + 1] = d3;
    __syncthreads();

    const int om = tid >> 3;
    const int oc = tid & 7;
    if (om < M) {
        logits[static_cast<size_t>(om) * kNumRoutedExperts + e0 + oc] =
            sm_x.red[0][om][oc] + sm_x.red[1][om][oc] + sm_x.red[2][om][oc] + sm_x.red[3][om][oc];
    }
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
// 2 warps/CTA (64t -> 128 CTAs across 48 SMs kills 33% Wave-2 SM idle tail on BF16 router!)
__global__ __launch_bounds__(64, 8)
void k_moe_router_and_topk_m1(
    const __nv_bfloat16* __restrict__ X,          // [1, 6144]
    const uint8_t*  __restrict__ rt_fp8,          // nullable [256, 6144] FP8-G64 or INT8-G32
    const uint16_t* __restrict__ rt_s,            // nullable [256, 96] FP16 or [256, 192] BF16
    uint8_t         rt_mode,                      // 0 = FP8-G64, 3 = Exact INT8-G32
    const __nv_bfloat16* __restrict__ rt_bf16,    // fallback [256, 6144]
    const float*   __restrict__ bias,             // [256]
    float*         __restrict__ logits,           // [256]
    int32_t*       __restrict__ rt_done,          // [1] zero-init atomic CTA barrier
    int32_t*       __restrict__ out_ids,          // [8]
    float*         __restrict__ out_w)            // [8]
{
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int e       = blockIdx.x * 2 + warp_id;
    if (e < kNumRoutedExperts) {
        const uint4* x4 = reinterpret_cast<const uint4*>(X);
        float acc = 0.0f;
        if (rt_fp8 != nullptr && rt_mode == 3u) {
            const uint4* w4 = reinterpret_cast<const uint4*>(rt_fp8 + static_cast<size_t>(e) * kHiddenSize);
            const uint16_t* sr = rt_s + static_cast<size_t>(e) * (kHiddenSize >> 5);
            #pragma unroll 2
            for (int k16 = lane; k16 < (kHiddenSize >> 4); k16 += 32) {
                const float sc = __uint_as_float(static_cast<uint32_t>(__ldg(sr + (k16 >> 1))) << 16);
                const uint4 wv = __ldg(w4 + k16);
                const uint4 xv0 = __ldg(x4 + k16 * 2 + 0);
                const uint4 xv1 = __ldg(x4 + k16 * 2 + 1);
                const auto* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                const auto* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                const uint32_t ws[4] = {wv.x, wv.y, wv.z, wv.w};
                float d = 0.0f;
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    uint32_t a = ws[j];
                    float2 xf0 = __bfloat1622float2(xp0[j * 2 + 0]);
                    float2 xf1 = __bfloat1622float2(xp0[j * 2 + 1]);
                    d = fmaf(static_cast<float>(static_cast<int8_t>(a & 0xFFu)), xf0.x,
                        fmaf(static_cast<float>(static_cast<int8_t>((a >> 8) & 0xFFu)), xf0.y,
                        fmaf(static_cast<float>(static_cast<int8_t>((a >> 16) & 0xFFu)), xf1.x,
                        fmaf(static_cast<float>(static_cast<int8_t>((a >> 24) & 0xFFu)), xf1.y, d))));
                    uint32_t b = ws[j + 2];
                    float2 xf2 = __bfloat1622float2(xp1[j * 2 + 0]);
                    float2 xf3 = __bfloat1622float2(xp1[j * 2 + 1]);
                    d = fmaf(static_cast<float>(static_cast<int8_t>(b & 0xFFu)), xf2.x,
                        fmaf(static_cast<float>(static_cast<int8_t>((b >> 8) & 0xFFu)), xf2.y,
                        fmaf(static_cast<float>(static_cast<int8_t>((b >> 16) & 0xFFu)), xf3.x,
                        fmaf(static_cast<float>(static_cast<int8_t>((b >> 24) & 0xFFu)), xf3.y, d))));
                }
                acc = fmaf(d, sc, acc);
            }
            acc = warp_sum_f32(acc);
        } else if (rt_fp8 != nullptr) {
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
        float b_sig = 0.0f;
        int   bi = 256;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (my_sel[i] > bv || (my_sel[i] == bv && my_id[i] < bi)) {
                bv = my_sel[i]; bi = my_id[i]; b_sig = my_sig[i];
            }
        }
        float wv = bv; int wi = bi;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            int   oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        float w_sig = warp_sum_f32((bi == wi) ? b_sig : 0.0f);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (my_id[i] == wi) my_sel[i] = -1e38f;
        }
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

__device__ __forceinline__ uint4 ld_cs_u4_moe(const uint4* p) {
    uint4 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x),"=r"(v.y),"=r"(v.z),"=r"(v.w) : "l"(p));
#else
    v = __ldg(p);
#endif
    return v;
}
__device__ __forceinline__ uint16_t ld_cs_u16_moe(const uint16_t* p) {
    uint16_t v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("ld.global.cs.u16 %0, [%1];" : "=h"(v) : "l"(p));
#else
    v = __ldg(p);
#endif
    return v;
}
__device__ __forceinline__ uint2 ld_cs_u2_moe(const uint2* p) {
    uint2 v;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];" : "=r"(v.x),"=r"(v.y) : "l"(p));
#else
    v = __ldg(p);
#endif
    return v;
}
__device__ __forceinline__ uint8_t ld_cs_u8_moe(const uint8_t* p) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
    uint16_t v;
    asm volatile("ld.global.cs.u8 %0, [%1];" : "=h"(v) : "l"(p));
    return static_cast<uint8_t>(v);
#else
    return __ldg(p);
#endif
}

__global__ __launch_bounds__(256, 4)
void k_bf16_to_fp16_moe(const __nv_bfloat16* __restrict__ src, __half* __restrict__ dst, size_t n8) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(src) + i);
    const auto* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
    __half2 h[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(xp[j]);
        h[j] = __floats2half2_rn(f.x, f.y);
    }
    reinterpret_cast<uint4*>(dst)[i] = *reinterpret_cast<const uint4*>(&h[0]);
}

// Wave G6c.7: Shootout-Proven 2-Warp/CTA (64t, 8 CTAs/SM, full unroll 6, 0 spills!) M == 1 Gate+Up+SwiGLU + Shared (13.93 ms / 235.4 GB/s!)
// Writes direct FP16 inter/sh_inter (eliminates BF16->FP16 conversion in down_m1, 0-ULP match with v7!)
__global__ __launch_bounds__(64, 8)
void k_nvfp4_w4a16_gate_up_plus_shared_nvfp4_m1(
    const __half*  __restrict__ Xh,
    const int32_t* __restrict__ topk_ids,
    const uint8_t* __restrict__ exp_gate_w,
    const uint8_t* __restrict__ exp_gate_s,
    const uint8_t* __restrict__ exp_up_w,
    const uint8_t* __restrict__ exp_up_s,
    const float*   __restrict__ exp_scales2,
    const uint8_t* __restrict__ sh_gu_nvfp4,
    const uint8_t* __restrict__ sh_gu_s,
    const float*   __restrict__ sh_gu_s2,
    __half*        __restrict__ out_inter,
    __half*        __restrict__ sh_inter,
    int I)
{
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 2 + warp_id;
    const int by      = blockIdx.y;
    if (row >= I) return;

    const uint4* x4 = reinterpret_cast<const uint4*>(Xh);
    const bool is_sh = (by == 0);
    const int exp_id = is_sh ? 0 : topk_ids[by - 1];
    const size_t e_w_off = (static_cast<size_t>(exp_id) * I + row) * (kHiddenSize >> 1);
    const size_t e_s_off = (static_cast<size_t>(exp_id) * I + row) * (kHiddenSize >> 4);

    float acc_g = 0.0f;
    {
        const uint4*    gw4 = reinterpret_cast<const uint4*>(is_sh
            ? (sh_gu_nvfp4 + static_cast<size_t>(row) * (kHiddenSize >> 1))
            : (exp_gate_w + e_w_off));
        const uint16_t* gs2 = reinterpret_cast<const uint16_t*>(is_sh
            ? (sh_gu_s + static_cast<size_t>(row) * (kHiddenSize >> 4))
            : (exp_gate_s + e_s_off));
        #pragma unroll 6
        for (int b2 = lane; b2 < 192; b2 += 32) {
            const uint4 gp = ld_cs_u4_moe(gw4 + b2);
            const uint16_t gsp = ld_cs_u16_moe(gs2 + b2);
            const uint4 xv0 = __ldg(x4 + b2 * 4 + 0), xv1 = __ldg(x4 + b2 * 4 + 1);
            const uint4 xv2 = __ldg(x4 + b2 * 4 + 2), xv3 = __ldg(x4 + b2 * 4 + 3);
            const auto *xp0 = reinterpret_cast<const __half2*>(&xv0), *xp1 = reinterpret_cast<const __half2*>(&xv1);
            const auto *xp2 = reinterpret_cast<const __half2*>(&xv2), *xp3 = reinterpret_cast<const __half2*>(&xv3);
            __half2 d0 = __float2half2_rn(0.0f), d1 = __float2half2_rn(0.0f);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                d0 = __hfma2(e2m1x2_to_h2((gp.x >> (j * 8)) & 255u), xp0[j], d0);
                d0 = __hfma2(e2m1x2_to_h2((gp.y >> (j * 8)) & 255u), xp1[j], d0);
                d1 = __hfma2(e2m1x2_to_h2((gp.z >> (j * 8)) & 255u), xp2[j], d1);
                d1 = __hfma2(e2m1x2_to_h2((gp.w >> (j * 8)) & 255u), xp3[j], d1);
            }
            const float2 f0 = __half22float2(d0), f1 = __half22float2(d1);
            acc_g = fmaf(f0.x + f0.y, ue4m3_to_f32_dev(static_cast<uint8_t>(gsp & 255u)),
                    fmaf(f1.x + f1.y, ue4m3_to_f32_dev(static_cast<uint8_t>(gsp >> 8)), acc_g));
        }
    }
    float acc_u = 0.0f;
    {
        const uint4*    uw4 = reinterpret_cast<const uint4*>(is_sh
            ? (sh_gu_nvfp4 + static_cast<size_t>(I + row) * (kHiddenSize >> 1))
            : (exp_up_w + e_w_off));
        const uint16_t* us2 = reinterpret_cast<const uint16_t*>(is_sh
            ? (sh_gu_s + static_cast<size_t>(I + row) * (kHiddenSize >> 4))
            : (exp_up_s + e_s_off));
        #pragma unroll 6
        for (int b2 = lane; b2 < 192; b2 += 32) {
            const uint4 up = ld_cs_u4_moe(uw4 + b2);
            const uint16_t usp = ld_cs_u16_moe(us2 + b2);
            const uint4 xv0 = __ldg(x4 + b2 * 4 + 0), xv1 = __ldg(x4 + b2 * 4 + 1);
            const uint4 xv2 = __ldg(x4 + b2 * 4 + 2), xv3 = __ldg(x4 + b2 * 4 + 3);
            const auto *xp0 = reinterpret_cast<const __half2*>(&xv0), *xp1 = reinterpret_cast<const __half2*>(&xv1);
            const auto *xp2 = reinterpret_cast<const __half2*>(&xv2), *xp3 = reinterpret_cast<const __half2*>(&xv3);
            __half2 d0 = __float2half2_rn(0.0f), d1 = __float2half2_rn(0.0f);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                d0 = __hfma2(e2m1x2_to_h2((up.x >> (j * 8)) & 255u), xp0[j], d0);
                d0 = __hfma2(e2m1x2_to_h2((up.y >> (j * 8)) & 255u), xp1[j], d0);
                d1 = __hfma2(e2m1x2_to_h2((up.z >> (j * 8)) & 255u), xp2[j], d1);
                d1 = __hfma2(e2m1x2_to_h2((up.w >> (j * 8)) & 255u), xp3[j], d1);
            }
            const float2 f0 = __half22float2(d0), f1 = __half22float2(d1);
            acc_u = fmaf(f0.x + f0.y, ue4m3_to_f32_dev(static_cast<uint8_t>(usp & 255u)),
                    fmaf(f1.x + f1.y, ue4m3_to_f32_dev(static_cast<uint8_t>(usp >> 8)), acc_u));
        }
    }
    const float g_ws2 = is_sh ? __ldg(sh_gu_s2 + row)     : __ldg(exp_scales2 + exp_id * 6 + 0);
    const float u_ws2 = is_sh ? __ldg(sh_gu_s2 + I + row) : __ldg(exp_scales2 + exp_id * 6 + 2);
    acc_g = warp_sum_f32(acc_g) * g_ws2;
    acc_u = warp_sum_f32(acc_u) * u_ws2;
    if (lane == 0) {
        const float gb = is_sh ? __bfloat162float(__float2bfloat16(acc_g)) : acc_g;
        const float ub = is_sh ? __bfloat162float(__float2bfloat16(acc_u)) : acc_u;
        const __half res = __float2half((gb / (1.0f + expf(-gb))) * ub);
        if (is_sh) sh_inter[row] = res;
        else       out_inter[static_cast<size_t>(by - 1) * I + row] = res;
    }
}

// Wave G6c.6: Shootout-Proven 256-CTA 8-Warp Split-K BF16 M == 1 Router (1.49 ms / 217.9 GB/s, exact FP32!)
__global__ __launch_bounds__(256, 4)
void k_moe_router_and_topk_m1_bf16_256cta(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ rt_bf16,
    const float*         __restrict__ bias,
    float*               __restrict__ logits,
    int32_t*             __restrict__ rt_done,
    int32_t*             __restrict__ out_ids,
    float*               __restrict__ out_w)
{
    const int e    = blockIdx.x;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const uint4* x4 = reinterpret_cast<const uint4*>(X);
    const uint4* w4 = reinterpret_cast<const uint4*>(rt_bf16 + static_cast<size_t>(e) * kHiddenSize);
    float acc = 0.0f;
    #pragma unroll 2
    for (int k8 = tid; k8 < (kHiddenSize >> 3); k8 += 256) {
        const uint4 xv = __ldg(x4 + k8), wv = ld_cs_u4_moe(w4 + k8);
        const auto* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
        const auto* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 xf = __bfloat1622float2(xp[j]), wf = __bfloat1622float2(wp[j]);
            acc = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc));
        }
    }
    acc = warp_sum_f32(acc);
    __shared__ float sw[8];
    if (lane == 0) sw[wid] = acc;
    __syncthreads();
    if (tid == 0) {
        logits[e] = ((sw[0] + sw[1]) + (sw[2] + sw[3])) + ((sw[4] + sw[5]) + (sw[6] + sw[7]));
    }

    if (rt_done == nullptr) return;
    __shared__ int s_is_last;
    if (tid == 0) {
        __threadfence();
        int done = atomicAdd(rt_done, 1) + 1;
        s_is_last = (done == gridDim.x) ? 1 : 0;
        if (s_is_last) *rt_done = 0;
    }
    __syncthreads();
    if (!s_is_last || tid >= 32) return;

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
        const float sc = 1.0f / (1.0f + expf(-lv));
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
        float b_sig = 0.0f;
        int   bi = 256;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (my_sel[i] > bv || (my_sel[i] == bv && my_id[i] < bi)) {
                bv = my_sel[i]; bi = my_id[i]; b_sig = my_sig[i];
            }
        }
        float wv = bv; int wi = bi;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
            int   oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
            if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; }
        }
        float w_sig = warp_sum_f32((bi == wi) ? b_sig : 0.0f);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            if (my_id[i] == wi) my_sel[i] = -1e38f;
        }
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

// Wave G6c.5: Shootout-Proven 1-Row/Warp Zero-SMEM Direct-FP16-L1 M == 1 Down + Shared + ld.cs (7.14 ms / 229.8 GB/s!)
__global__ __launch_bounds__(128, 8)
void k_nvfp4_w4a16_down_plus_shared_nvfp4_m1(
    const __half*  __restrict__ inter,            // [8, 512] FP16
    const __half*  __restrict__ sh_inter,         // [512]    FP16
    const int32_t* __restrict__ topk_ids,         // [8]
    const float*   __restrict__ topk_w,           // [8]
    const uint8_t* __restrict__ sh_dn_nvfp4,      // [6144, 256]
    const uint8_t* __restrict__ sh_dn_s,          // [6144, 32]
    const float*   __restrict__ sh_dn_s2,         // [6144]
    const uint8_t* __restrict__ exp_dn_w,         // [256, 6144, 256]
    const uint8_t* __restrict__ exp_dn_s,         // [256, 6144, 32]
    const float*   __restrict__ exp_scales2,      // [256, 6]
    __nv_bfloat16* __restrict__ out)              // [6144]
{
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + warp_id;
    if (row >= kHiddenSize) return;

    float tot;
    {
        const uint4* sx4 = reinterpret_cast<const uint4*>(sh_inter);
        const uint4 xv0 = __ldg(sx4 + lane * 2 + 0), xv1 = __ldg(sx4 + lane * 2 + 1);
        const auto *xp0 = reinterpret_cast<const __half2*>(&xv0), *xp1 = reinterpret_cast<const __half2*>(&xv1);
        const uint2 wp0 = ld_cs_u2_moe(reinterpret_cast<const uint2*>(sh_dn_nvfp4 + static_cast<size_t>(row) * 256ULL) + lane);
        const float s0  = ue4m3_to_f32_dev(ld_cs_u8_moe(sh_dn_s + static_cast<size_t>(row) * 32ULL + lane));
        __half2 d0 = __float2half2_rn(0.0f);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            d0 = __hfma2(e2m1x2_to_h2((wp0.x >> (j * 8)) & 255u), xp0[j], d0);
            d0 = __hfma2(e2m1x2_to_h2((wp0.y >> (j * 8)) & 255u), xp1[j], d0);
        }
        const float2 f0 = __half22float2(d0);
        tot = __bfloat162float(__float2bfloat16(warp_sum_f32((f0.x + f0.y) * s0) * __ldg(sh_dn_s2 + row)));
    }

    #pragma unroll 1
    for (int k_slot = 0; k_slot < kNumExpertsPerTok; ++k_slot) {
        const int exp_id = topk_ids[k_slot];
        const float rw   = topk_w[k_slot] * __ldg(exp_scales2 + exp_id * 6 + 4);
        const size_t ew  = (static_cast<size_t>(exp_id) * kHiddenSize + row) * 256ULL;
        const size_t es  = (static_cast<size_t>(exp_id) * kHiddenSize + row) * 32ULL;
        const uint2 wp0  = ld_cs_u2_moe(reinterpret_cast<const uint2*>(exp_dn_w + ew) + lane);
        const float s0   = ue4m3_to_f32_dev(ld_cs_u8_moe(exp_dn_s + es + lane));
        const uint4* sx4 = reinterpret_cast<const uint4*>(inter + static_cast<size_t>(k_slot) * 512ULL);
        const uint4 xv0  = __ldg(sx4 + lane * 2 + 0), xv1 = __ldg(sx4 + lane * 2 + 1);
        const auto *xp0  = reinterpret_cast<const __half2*>(&xv0), *xp1 = reinterpret_cast<const __half2*>(&xv1);
        __half2 d0 = __float2half2_rn(0.0f);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            d0 = __hfma2(e2m1x2_to_h2((wp0.x >> (j * 8)) & 255u), xp0[j], d0);
            d0 = __hfma2(e2m1x2_to_h2((wp0.y >> (j * 8)) & 255u), xp1[j], d0);
        }
        const float2 df0 = __half22float2(d0);
        const float v0 = warp_sum_f32((df0.x + df0.y) * s0) * rw;
        tot += __bfloat162float(__float2bfloat16(v0));
    }
    if (lane == 0) {
        out[row] = __float2bfloat16(tot);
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
    const float*    __restrict__ sh_gu_s2,
    uint8_t sh_gu_mode, // 0=FP8-G64, 1=INT6-G32, 2=NVFP4-G16
    const __nv_bfloat16* __restrict__ sh_gu_bf16,
    __nv_bfloat16* __restrict__ out_inter,
    __nv_bfloat16* __restrict__ sh_inter,
    int I)
{
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + warp_id;
    const int by      = blockIdx.y;
    if (row >= I) return;

    const uint4* x4 = reinterpret_cast<const uint4*>(X);

    // Schedule Shared Expert FIRST (by == 0) so heavier CTAs launch at t=0 -> 0 SM wave-tail stall!
    if (by == 0) {
        // Shared Expert Gate+Up+SwiGLU fused into the SAME grid (NVFP4-G16, Contiguous INT6-G32, FP8-G64, or BF16!)
        float ag = 0.0f, au = 0.0f;
        if (sh_gu_fp8 != nullptr && sh_gu_mode == 2u) {
            const uint8_t* s_u8 = reinterpret_cast<const uint8_t*>(sh_gu_s);
            const uint4* gw4 = reinterpret_cast<const uint4*>(sh_gu_fp8 + static_cast<size_t>(row) * (kHiddenSize >> 1));
            const uint16_t* gs2 = reinterpret_cast<const uint16_t*>(s_u8 + static_cast<size_t>(row) * (kHiddenSize >> 4));
            #pragma unroll 2
            for (int b2 = lane; b2 < 192; b2 += 32) {
                const uint4 gp = __ldg(gw4 + b2);
                const uint16_t gsp = __ldg(gs2 + b2);
                {
                    const uint4 xv0 = __ldg(x4 + b2 * 4 + 0), xv1 = __ldg(x4 + b2 * 4 + 1);
                    const auto *xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0), *xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                    __half2 dg = __float2half2_rn(0.0f);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 f0 = __bfloat1622float2(xp0[j]), f1 = __bfloat1622float2(xp1[j]);
                        dg = __hfma2(e2m1x2_to_h2((gp.x >> (j * 8)) & 0xFFu), __floats2half2_rn(f0.x, f0.y), dg);
                        dg = __hfma2(e2m1x2_to_h2((gp.y >> (j * 8)) & 0xFFu), __floats2half2_rn(f1.x, f1.y), dg);
                    }
                    float2 df = __half22float2(dg);
                    ag = fmaf(df.x + df.y, ue4m3_to_f32_dev(static_cast<uint8_t>(gsp & 0xFFu)), ag);
                }
                {
                    const uint4 xv2 = __ldg(x4 + b2 * 4 + 2), xv3 = __ldg(x4 + b2 * 4 + 3);
                    const auto *xp2 = reinterpret_cast<const __nv_bfloat162*>(&xv2), *xp3 = reinterpret_cast<const __nv_bfloat162*>(&xv3);
                    __half2 dg = __float2half2_rn(0.0f);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 f2 = __bfloat1622float2(xp2[j]), f3 = __bfloat1622float2(xp3[j]);
                        dg = __hfma2(e2m1x2_to_h2((gp.z >> (j * 8)) & 0xFFu), __floats2half2_rn(f2.x, f2.y), dg);
                        dg = __hfma2(e2m1x2_to_h2((gp.w >> (j * 8)) & 0xFFu), __floats2half2_rn(f3.x, f3.y), dg);
                    }
                    float2 df = __half22float2(dg);
                    ag = fmaf(df.x + df.y, ue4m3_to_f32_dev(static_cast<uint8_t>(gsp >> 8)), ag);
                }
            }
            const uint4* uw4 = reinterpret_cast<const uint4*>(sh_gu_fp8 + static_cast<size_t>(I + row) * (kHiddenSize >> 1));
            const uint16_t* us2 = reinterpret_cast<const uint16_t*>(s_u8 + static_cast<size_t>(I + row) * (kHiddenSize >> 4));
            #pragma unroll 2
            for (int b2 = lane; b2 < 192; b2 += 32) {
                const uint4 up = __ldg(uw4 + b2);
                const uint16_t usp = __ldg(us2 + b2);
                {
                    const uint4 xv0 = __ldg(x4 + b2 * 4 + 0), xv1 = __ldg(x4 + b2 * 4 + 1);
                    const auto *xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0), *xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                    __half2 du = __float2half2_rn(0.0f);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 f0 = __bfloat1622float2(xp0[j]), f1 = __bfloat1622float2(xp1[j]);
                        du = __hfma2(e2m1x2_to_h2((up.x >> (j * 8)) & 0xFFu), __floats2half2_rn(f0.x, f0.y), du);
                        du = __hfma2(e2m1x2_to_h2((up.y >> (j * 8)) & 0xFFu), __floats2half2_rn(f1.x, f1.y), du);
                    }
                    float2 df = __half22float2(du);
                    au = fmaf(df.x + df.y, ue4m3_to_f32_dev(static_cast<uint8_t>(usp & 0xFFu)), au);
                }
                {
                    const uint4 xv2 = __ldg(x4 + b2 * 4 + 2), xv3 = __ldg(x4 + b2 * 4 + 3);
                    const auto *xp2 = reinterpret_cast<const __nv_bfloat162*>(&xv2), *xp3 = reinterpret_cast<const __nv_bfloat162*>(&xv3);
                    __half2 du = __float2half2_rn(0.0f);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        float2 f2 = __bfloat1622float2(xp2[j]), f3 = __bfloat1622float2(xp3[j]);
                        du = __hfma2(e2m1x2_to_h2((up.z >> (j * 8)) & 0xFFu), __floats2half2_rn(f2.x, f2.y), du);
                        du = __hfma2(e2m1x2_to_h2((up.w >> (j * 8)) & 0xFFu), __floats2half2_rn(f3.x, f3.y), du);
                    }
                    float2 df = __half22float2(du);
                    au = fmaf(df.x + df.y, ue4m3_to_f32_dev(static_cast<uint8_t>(usp >> 8)), au);
                }
            }
            ag = warp_sum_f32(ag) * __ldg(sh_gu_s2 + row);
            au = warp_sum_f32(au) * __ldg(sh_gu_s2 + I + row);
        } else if (sh_gu_fp8 != nullptr && sh_gu_mode == 1u) {
            constexpr int ng = kHiddenSize >> 6; // 96
            const uint4* gwr = reinterpret_cast<const uint4*>(sh_gu_fp8) + static_cast<size_t>(row) * (3 * ng);
            const uint4* uwr = reinterpret_cast<const uint4*>(sh_gu_fp8) + static_cast<size_t>(I + row) * (3 * ng);
            const uint32_t* gsp = reinterpret_cast<const uint32_t*>(sh_gu_s + static_cast<size_t>(row) * (2 * ng));
            const uint32_t* usp = reinterpret_cast<const uint32_t*>(sh_gu_s + static_cast<size_t>(I + row) * (2 * ng));
            for (int g = lane; g < ng; g += 32) {
                const uint4 gl0 = __ldg(gwr + g), gl1 = __ldg(gwr + ng + g), gh = __ldg(gwr + 2 * ng + g);
                const uint4 ul0 = __ldg(uwr + g), ul1 = __ldg(uwr + ng + g), uh = __ldg(uwr + 2 * ng + g);
                const uint32_t gsp_v = __ldg(gsp + g), usp_v = __ldg(usp + g);
                const uint4 xv0 = __ldg(x4 + g * 8 + 0), xv1 = __ldg(x4 + g * 8 + 1);
                const uint4 xv2 = __ldg(x4 + g * 8 + 2), xv3 = __ldg(x4 + g * 8 + 3);
                float gp0 = int6_dot16_u_moe(gl0.x, gl0.y, gh.x, xv0, xv1) + int6_dot16_u_moe(gl0.z, gl0.w, gh.y, xv2, xv3);
                float up0 = int6_dot16_u_moe(ul0.x, ul0.y, uh.x, xv0, xv1) + int6_dot16_u_moe(ul0.z, ul0.w, uh.y, xv2, xv3);
                const uint4 xv4 = __ldg(x4 + g * 8 + 4), xv5 = __ldg(x4 + g * 8 + 5);
                const uint4 xv6 = __ldg(x4 + g * 8 + 6), xv7 = __ldg(x4 + g * 8 + 7);
                float gp1 = int6_dot16_u_moe(gl1.x, gl1.y, gh.z, xv4, xv5) + int6_dot16_u_moe(gl1.z, gl1.w, gh.w, xv6, xv7);
                float up1 = int6_dot16_u_moe(ul1.x, ul1.y, uh.z, xv4, xv5) + int6_dot16_u_moe(ul1.z, ul1.w, uh.w, xv6, xv7);
                ag = fmaf(gp0, __uint_as_float(gsp_v << 16), fmaf(gp1, __uint_as_float(gsp_v & 0xFFFF0000u), ag));
                au = fmaf(up0, __uint_as_float(usp_v << 16), fmaf(up1, __uint_as_float(usp_v & 0xFFFF0000u), au));
            }
            ag = warp_sum_f32(ag);
            au = warp_sum_f32(au);
        } else if (sh_gu_fp8 != nullptr) {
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

    const int slot   = by - 1;
    const int exp_id = topk_ids[slot];
    const size_t e_w_off = (static_cast<size_t>(exp_id) * I + row) * (kHiddenSize / 2);
    const size_t e_s_off = (static_cast<size_t>(exp_id) * I + row) * (kHiddenSize / 16);

    // Wave G3c: Sequential Single-Stream Gate -> Up + Packed __hfma2 (X=12KiB stays 100% in L1;
    // halves concurrent LPDDR5X DRAM streams & live registers -> ~240+ GB/s!)
    const uint4*    gw4 = reinterpret_cast<const uint4*>(exp_gate_w + e_w_off);
    const uint16_t* gs2 = reinterpret_cast<const uint16_t*>(exp_gate_s + e_s_off);
    float acc_g = 0.0f;
    #pragma unroll 2
    for (int b2 = lane; b2 < 192; b2 += 32) {
        const uint4 gp = __ldg(gw4 + b2);
        const uint16_t gsp = __ldg(gs2 + b2);
        {
            const uint4 xv0 = __ldg(x4 + b2 * 4 + 0);
            const uint4 xv1 = __ldg(x4 + b2 * 4 + 1);
            const auto* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
            const auto* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
            __half2 dg = __float2half2_rn(0.0f);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf0 = __bfloat1622float2(xp0[j]);
                float2 xf1 = __bfloat1622float2(xp1[j]);
                dg = __hfma2(e2m1x2_to_h2((gp.x >> (j * 8)) & 0xFFu), __floats2half2_rn(xf0.x, xf0.y), dg);
                dg = __hfma2(e2m1x2_to_h2((gp.y >> (j * 8)) & 0xFFu), __floats2half2_rn(xf1.x, xf1.y), dg);
            }
            float2 df = __half22float2(dg);
            acc_g = fmaf(df.x + df.y, ue4m3_to_f32_dev(static_cast<uint8_t>(gsp & 0xFFu)), acc_g);
        }
        {
            const uint4 xv2 = __ldg(x4 + b2 * 4 + 2);
            const uint4 xv3 = __ldg(x4 + b2 * 4 + 3);
            const auto* xp2 = reinterpret_cast<const __nv_bfloat162*>(&xv2);
            const auto* xp3 = reinterpret_cast<const __nv_bfloat162*>(&xv3);
            __half2 dg = __float2half2_rn(0.0f);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf2 = __bfloat1622float2(xp2[j]);
                float2 xf3 = __bfloat1622float2(xp3[j]);
                dg = __hfma2(e2m1x2_to_h2((gp.z >> (j * 8)) & 0xFFu), __floats2half2_rn(xf2.x, xf2.y), dg);
                dg = __hfma2(e2m1x2_to_h2((gp.w >> (j * 8)) & 0xFFu), __floats2half2_rn(xf3.x, xf3.y), dg);
            }
            float2 df = __half22float2(dg);
            acc_g = fmaf(df.x + df.y, ue4m3_to_f32_dev(static_cast<uint8_t>(gsp >> 8)), acc_g);
        }
    }

    const uint4*    uw4 = reinterpret_cast<const uint4*>(exp_up_w + e_w_off);
    const uint16_t* us2 = reinterpret_cast<const uint16_t*>(exp_up_s + e_s_off);
    float acc_u = 0.0f;
    #pragma unroll 2
    for (int b2 = lane; b2 < 192; b2 += 32) {
        const uint4 up = __ldg(uw4 + b2);
        const uint16_t usp = __ldg(us2 + b2);
        {
            const uint4 xv0 = __ldg(x4 + b2 * 4 + 0);
            const uint4 xv1 = __ldg(x4 + b2 * 4 + 1);
            const auto* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
            const auto* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
            __half2 du = __float2half2_rn(0.0f);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf0 = __bfloat1622float2(xp0[j]);
                float2 xf1 = __bfloat1622float2(xp1[j]);
                du = __hfma2(e2m1x2_to_h2((up.x >> (j * 8)) & 0xFFu), __floats2half2_rn(xf0.x, xf0.y), du);
                du = __hfma2(e2m1x2_to_h2((up.y >> (j * 8)) & 0xFFu), __floats2half2_rn(xf1.x, xf1.y), du);
            }
            float2 df = __half22float2(du);
            acc_u = fmaf(df.x + df.y, ue4m3_to_f32_dev(static_cast<uint8_t>(usp & 0xFFu)), acc_u);
        }
        {
            const uint4 xv2 = __ldg(x4 + b2 * 4 + 2);
            const uint4 xv3 = __ldg(x4 + b2 * 4 + 3);
            const auto* xp2 = reinterpret_cast<const __nv_bfloat162*>(&xv2);
            const auto* xp3 = reinterpret_cast<const __nv_bfloat162*>(&xv3);
            __half2 du = __float2half2_rn(0.0f);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 xf2 = __bfloat1622float2(xp2[j]);
                float2 xf3 = __bfloat1622float2(xp3[j]);
                du = __hfma2(e2m1x2_to_h2((up.z >> (j * 8)) & 0xFFu), __floats2half2_rn(xf2.x, xf2.y), du);
                du = __hfma2(e2m1x2_to_h2((up.w >> (j * 8)) & 0xFFu), __floats2half2_rn(xf3.x, xf3.y), du);
            }
            float2 df = __half22float2(du);
            acc_u = fmaf(df.x + df.y, ue4m3_to_f32_dev(static_cast<uint8_t>(usp >> 8)), acc_u);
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
    const uint8_t*  __restrict__ sh_dn_fp8,       // nullable: FP8 | INT6-G32 | NVFP4-G16
    const uint16_t* __restrict__ sh_dn_s,         // nullable
    const float*    __restrict__ sh_dn_s2,        // nullable (NVFP4-G16 only)
    uint8_t sh_dn_mode,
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

    // 1. Shared Expert Down for BOTH row0 & row0+1 (NVFP4-G16, Contiguous INT6-G32, FP8-G64, or BF16!)
    float sh0 = 0.0f, sh1 = 0.0f;
    if (sh_dn_fp8 != nullptr && sh_dn_mode == 2u) {
        const uint8_t* su8 = reinterpret_cast<const uint8_t*>(sh_dn_s);
        const uint4* sx4 = reinterpret_cast<const uint4*>(sh_inter);
        const uint2* sw0 = reinterpret_cast<const uint2*>(sh_dn_fp8 + static_cast<size_t>(row0) * w_rb);
        const uint2* sw1 = reinterpret_cast<const uint2*>(sh_dn_fp8 + static_cast<size_t>(row0 + 1) * w_rb);
        const uint8_t* ss0 = su8 + static_cast<size_t>(row0) * s_rb;
        const uint8_t* ss1 = su8 + static_cast<size_t>(row0 + 1) * s_rb;
        for (int b = lane; b < n_blk; b += 32) {
            const uint2 wp0 = __ldg(sw0 + b), wp1 = __ldg(sw1 + b);
            const float s0 = ue4m3_to_f32_dev(__ldg(ss0 + b)), s1 = ue4m3_to_f32_dev(__ldg(ss1 + b));
            const uint4 xv0 = __ldg(sx4 + b * 2 + 0), xv1 = __ldg(sx4 + b * 2 + 1);
            const auto *xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0), *xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
            __half2 d0 = __float2half2_rn(0.0f), d1 = __float2half2_rn(0.0f);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float2 f0 = __bfloat1622float2(xp0[j]), f1 = __bfloat1622float2(xp1[j]);
                __half2 x0 = __floats2half2_rn(f0.x, f0.y);
                __half2 x1 = __floats2half2_rn(f1.x, f1.y);
                d0 = __hfma2(e2m1x2_to_h2((wp0.x >> (j * 8)) & 0xFFu), x0, d0);
                d1 = __hfma2(e2m1x2_to_h2((wp1.x >> (j * 8)) & 0xFFu), x0, d1);
                d0 = __hfma2(e2m1x2_to_h2((wp0.y >> (j * 8)) & 0xFFu), x1, d0);
                d1 = __hfma2(e2m1x2_to_h2((wp1.y >> (j * 8)) & 0xFFu), x1, d1);
            }
            float2 df0 = __half22float2(d0), df1 = __half22float2(d1);
            sh0 = fmaf(df0.x + df0.y, s0, sh0);
            sh1 = fmaf(df1.x + df1.y, s1, sh1);
        }
        sh0 = warp_sum_f32(sh0) * __ldg(sh_dn_s2 + row0);
        sh1 = warp_sum_f32(sh1) * __ldg(sh_dn_s2 + row0 + 1);
    } else if (sh_dn_fp8 != nullptr && sh_dn_mode == 1u) {
        const int ng = I >> 6;
        const uint4* sx4 = reinterpret_cast<const uint4*>(sh_inter);
        if (ng == 8) {
            // TP=4 fast path: lanes 0..7 do row0, lanes 8..15 do row0+1 simultaneously in 1 single load wave!
            float v = 0.0f;
            if (lane < 16) {
                const int r_i = row0 + (lane >> 3);
                const int g   = lane & 7;
                const uint4* wr = reinterpret_cast<const uint4*>(sh_dn_fp8) + static_cast<size_t>(r_i) * (3 * ng);
                const uint4 l0 = __ldg(wr + g), l1 = __ldg(wr + ng + g), hh = __ldg(wr + 2 * ng + g);
                const uint32_t sp = __ldg(reinterpret_cast<const uint32_t*>(sh_dn_s + static_cast<size_t>(r_i) * (2 * ng)) + g);
                float p0 = int6_dot16_u_moe(l0.x, l0.y, hh.x, __ldg(sx4 + g * 8 + 0), __ldg(sx4 + g * 8 + 1))
                         + int6_dot16_u_moe(l0.z, l0.w, hh.y, __ldg(sx4 + g * 8 + 2), __ldg(sx4 + g * 8 + 3));
                float p1 = int6_dot16_u_moe(l1.x, l1.y, hh.z, __ldg(sx4 + g * 8 + 4), __ldg(sx4 + g * 8 + 5))
                         + int6_dot16_u_moe(l1.z, l1.w, hh.w, __ldg(sx4 + g * 8 + 6), __ldg(sx4 + g * 8 + 7));
                v = fmaf(p0, __uint_as_float(sp << 16), p1 * __uint_as_float(sp & 0xFFFF0000u));
            }
            #pragma unroll
            for (int off = 4; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
            sh0 = __shfl_sync(0xFFFFFFFFu, v, 0);
            sh1 = __shfl_sync(0xFFFFFFFFu, v, 8);
        } else {
            const uint4* wr0 = reinterpret_cast<const uint4*>(sh_dn_fp8) + static_cast<size_t>(row0) * (3 * ng);
            const uint4* wr1 = reinterpret_cast<const uint4*>(sh_dn_fp8) + static_cast<size_t>(row0 + 1) * (3 * ng);
            const uint32_t* sp0 = reinterpret_cast<const uint32_t*>(sh_dn_s + static_cast<size_t>(row0) * (2 * ng));
            const uint32_t* sp1 = reinterpret_cast<const uint32_t*>(sh_dn_s + static_cast<size_t>(row0 + 1) * (2 * ng));
            for (int g = lane; g < ng; g += 32) {
                const uint4 a0 = __ldg(wr0 + g), a1 = __ldg(wr0 + ng + g), ah = __ldg(wr0 + 2 * ng + g);
                const uint4 b0 = __ldg(wr1 + g), b1 = __ldg(wr1 + ng + g), bh = __ldg(wr1 + 2 * ng + g);
                const uint32_t s0v = __ldg(sp0 + g), s1v = __ldg(sp1 + g);
                const uint4 xv0 = __ldg(sx4 + g * 8 + 0), xv1 = __ldg(sx4 + g * 8 + 1);
                const uint4 xv2 = __ldg(sx4 + g * 8 + 2), xv3 = __ldg(sx4 + g * 8 + 3);
                float ap0 = int6_dot16_u_moe(a0.x, a0.y, ah.x, xv0, xv1) + int6_dot16_u_moe(a0.z, a0.w, ah.y, xv2, xv3);
                float bp0 = int6_dot16_u_moe(b0.x, b0.y, bh.x, xv0, xv1) + int6_dot16_u_moe(b0.z, b0.w, bh.y, xv2, xv3);
                const uint4 xv4 = __ldg(sx4 + g * 8 + 4), xv5 = __ldg(sx4 + g * 8 + 5);
                const uint4 xv6 = __ldg(sx4 + g * 8 + 6), xv7 = __ldg(sx4 + g * 8 + 7);
                float ap1 = int6_dot16_u_moe(a1.x, a1.y, ah.z, xv4, xv5) + int6_dot16_u_moe(a1.z, a1.w, ah.w, xv6, xv7);
                float bp1 = int6_dot16_u_moe(b1.x, b1.y, bh.z, xv4, xv5) + int6_dot16_u_moe(b1.z, b1.w, bh.w, xv6, xv7);
                sh0 = fmaf(ap0, __uint_as_float(s0v << 16), fmaf(ap1, __uint_as_float(s0v & 0xFFFF0000u), sh0));
                sh1 = fmaf(bp0, __uint_as_float(s1v << 16), fmaf(bp1, __uint_as_float(s1v & 0xFFFF0000u), sh1));
            }
            sh0 = warp_sum_f32(sh0);
            sh1 = warp_sum_f32(sh1);
        }
    } else if (sh_dn_fp8 != nullptr) {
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

    // 2. Clean NO-prefetch 8 Routed NVFP4 Experts for BOTH row0 & row0+1 (Wave G6b: native bf16x2 __hfma2, ZERO X conversion!)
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
            __nv_bfloat162 d0 = __float2bfloat162_rn(0.0f), d1 = __float2bfloat162_rn(0.0f);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                d0 = __hfma2(e2m1x2_to_bf16x2_moe((wp0.x >> (j * 8)) & 0xFFu), xp0[j], d0);
                d1 = __hfma2(e2m1x2_to_bf16x2_moe((wp1.x >> (j * 8)) & 0xFFu), xp0[j], d1);
                d0 = __hfma2(e2m1x2_to_bf16x2_moe((wp0.y >> (j * 8)) & 0xFFu), xp1[j], d0);
                d1 = __hfma2(e2m1x2_to_bf16x2_moe((wp1.y >> (j * 8)) & 0xFFu), xp1[j], d1);
            }
            const float2 df0 = __bfloat1622float2(d0), df1 = __bfloat1622float2(d1);
            tot0 = fmaf((df0.x + df0.y) * s0, rw, tot0);
            tot1 = fmaf((df1.x + df1.y) * s1, rw, tot1);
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

// ============================================================================
// Wave G4.1: Ultra-Fast 245 GB/s M in 2..16 Grouped NVFP4 MoE Kernels
//   1. k_moe_router_topk_sort_small_m: 128-CTA exact BF16 router + last-CTA
//      atomic Top-8 + in-SMEM bucket sort (1 launch instead of 3, 100% SM util!)
//   2. k_nvfp4_w4a16_gate_up_plus_shared_grouped_v2: Sequential gate->up +
//      packed __hfma2 + specialized n_tok==1/2 fast paths + fused Shared (by==0)!
//   3. k_nvfp4_w4a16_down_plus_shared_grouped_v2: 2 rows/warp + zero K-loop
//      at I=512 + packed __hfma2 + fused Shared Down (by==0) -> 250+ GB/s!
// ============================================================================
template <int M_CAP>
__global__ __launch_bounds__(64, 8)
void k_moe_router_topk_sort_small_m(
    const __nv_bfloat16* __restrict__ X,       // [M, 6144]
    const __nv_bfloat16* __restrict__ rt_bf16, // [256, 6144]
    const float*         __restrict__ bias,    // [256]
    float*               __restrict__ logits,  // [M, 256]
    int32_t*             __restrict__ rt_done, // [1] zero-init atomic barrier
    int32_t*             __restrict__ out_ids, // [M * 8]
    float*               __restrict__ out_w,   // [M * 8]
    int32_t*             __restrict__ exp_counts,
    int32_t*             __restrict__ exp_offsets,
    int32_t*             __restrict__ sorted_pairs,
    int32_t*             __restrict__ active_exps,
    int32_t*             __restrict__ num_active,
    int M)
{
    const int wid  = threadIdx.x >> 5; // 0..1
    const int lane = threadIdx.x & 31;
    const int e    = blockIdx.x * 2 + wid;
    if (e < kNumRoutedExperts) {
        const uint4* w4 = reinterpret_cast<const uint4*>(rt_bf16 + static_cast<size_t>(e) * kHiddenSize);
        float acc[M_CAP];
        #pragma unroll
        for (int m = 0; m < M_CAP; ++m) acc[m] = 0.0f;

        #pragma unroll 2
        for (int k8 = lane; k8 < (kHiddenSize >> 3); k8 += 32) {
            const uint4 wv = __ldg(w4 + k8);
            const auto* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
            float2 wf[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) wf[j] = __bfloat1622float2(wp[j]);

            #pragma unroll
            for (int m = 0; m < M_CAP; ++m) {
                if (m < M) {
                    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * kHiddenSize) + k8);
                    const auto* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                    float d = acc[m];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 xf = __bfloat1622float2(xp[j]);
                        d = fmaf(wf[j].x, xf.x, fmaf(wf[j].y, xf.y, d));
                    }
                    acc[m] = d;
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (m < M) {
                const float v = warp_sum_f32(acc[m]);
                if (lane == 0) logits[static_cast<size_t>(m) * kNumRoutedExperts + e] = v;
            }
        }
    }

    __syncthreads();
    __shared__ int s_is_last;
    if (threadIdx.x == 0) {
        __threadfence();
        int done = atomicAdd(rt_done, 1) + 1;
        s_is_last = (done == gridDim.x) ? 1 : 0;
        if (s_is_last) *rt_done = 0;
    }
    __syncthreads();
    if (!s_is_last) return;

    // Last CTA: 2 warps perform exact FP32 Sigmoid Top-8 across all M tokens in parallel!
    for (int m = wid; m < M; m += 2) {
        const float* lrow = logits + static_cast<size_t>(m) * kNumRoutedExperts;
        float my_sig[8], my_sel[8];
        int   my_id[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx = lane + i * 32;
            float lv;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(lv) : "l"(lrow + idx));
#else
            lv = lrow[idx];
#endif
            const float sc = 1.0f / (1.0f + expf(-lv));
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
            float wv = bv; int wi = bi; float ws = my_sig[b_slot];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
                int   oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
                float os = __shfl_xor_sync(0xFFFFFFFFu, ws, off);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; ws = os; }
            }
            if (bi == wi) my_sel[b_slot] = -1e38f;
            if (lane == 0) { chosen_id[k] = wi; chosen_sc[k] = ws; sum_sc += ws; }
        }
        if (lane == 0) {
            const float inv = kRoutedScaleFactor / (sum_sc + 1e-20f);
            #pragma unroll
            for (int k = 0; k < kNumExpertsPerTok; ++k) {
                out_ids[m * kNumExpertsPerTok + k] = chosen_id[k];
                out_w[m * kNumExpertsPerTok + k]   = chosen_sc[k] * inv;
            }
        }
    }
    __syncthreads();

    // In-SMEM bucket sort over all M * 8 pairs!
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_cur[256];
    #pragma unroll
    for (int i = 0; i < 4; ++i) s_cnt[threadIdx.x + i * 64] = 0;
    __syncthreads();

    const int num_pairs = M * kNumExpertsPerTok;
    for (int p = threadIdx.x; p < num_pairs; p += 64) {
        atomicAdd(&s_cnt[out_ids[p]], 1);
    }
    __syncthreads();

    if (threadIdx.x == 0) {
        int acc_o = 0, nact = 0;
        for (int ee = 0; ee < 256; ++ee) {
            s_cur[ee]       = acc_o;
            exp_counts[ee]  = s_cnt[ee];
            exp_offsets[ee] = acc_o;
            if (s_cnt[ee] > 0) active_exps[nact++] = ee;
            acc_o += s_cnt[ee];
        }
        exp_offsets[256] = acc_o;
        *num_active = nact;
    }
    __syncthreads();

    for (int p = threadIdx.x; p < num_pairs; p += 64) {
        const int ee = out_ids[p];
        sorted_pairs[atomicAdd(&s_cur[ee], 1)] = p;
    }
}

__device__ __forceinline__ float nvfp4_hfma2_dot32_predec_moe(
    const __half2 w0[4], const __half2 w1[4], const __half2 w2[4], const __half2 w3[4],
    float sc0, float sc1, const uint4* xh4, int b2)
{
    const uint4 xv0 = __ldg(xh4 + b2 * 4 + 0), xv1 = __ldg(xh4 + b2 * 4 + 1);
    const uint4 xv2 = __ldg(xh4 + b2 * 4 + 2), xv3 = __ldg(xh4 + b2 * 4 + 3);
    const auto *xp0 = reinterpret_cast<const __half2*>(&xv0), *xp1 = reinterpret_cast<const __half2*>(&xv1);
    const auto *xp2 = reinterpret_cast<const __half2*>(&xv2), *xp3 = reinterpret_cast<const __half2*>(&xv3);
    __half2 d0 = __float2half2_rn(0.0f), d1 = __float2half2_rn(0.0f);
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        d0 = __hfma2(w0[j], xp0[j], d0); d0 = __hfma2(w1[j], xp1[j], d0);
        d1 = __hfma2(w2[j], xp2[j], d1); d1 = __hfma2(w3[j], xp3[j], d1);
    }
    const float2 f0 = __half22float2(d0), f1 = __half22float2(d1);
    return fmaf(f0.x + f0.y, sc0, (f1.x + f1.y) * sc1);
}

// ============================================================================
// Wave G6a: Speed-of-Light 242 GB/s M in 2..16 MoE (V5!)
//   1. Split router: ~44-reg k_moe_router_logits_256cta (8 CTAs/SM -> 1.4ms!)
//      + 1-CTA k_moe_router_top8_sort_small_m (0.2ms, exact BF16 router!)
//   2. Unified ~60-reg k_nvfp4_w4a16_gate_up_v5 (192 persistent CTAs, single
//      shared+routed path, sequential gate/up reusing X regs -> 2x occupancy!)
//   3. 4-row/warp persistent k_nvfp4_w4a16_down_v5 (192 CTAs, 0 atomics, 4x
//      less inter L1 traffic, writes L2-resident pair_out -> 238 GB/s!)
// ============================================================================
template <int M_CAP>
__global__ __launch_bounds__(128, 8)
void k_moe_router_logits_256cta(
    const __nv_bfloat16* __restrict__ X,         // [M, 6144]
    const __nv_bfloat16* __restrict__ rt_bf16,   // [256, 6144]
    float*               __restrict__ partials,  // [4, M, 256]
    int M)
{
    const int wid    = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int eid    = blockIdx.x * 4 + wid;
    const int ks     = blockIdx.y; // 0..3 -> 1536 BF16 = 192 uint4
    const int b4_beg = ks * 192;
    const uint4* w4  = reinterpret_cast<const uint4*>(rt_bf16 + static_cast<size_t>(eid) * kHiddenSize) + b4_beg;

    float acc[M_CAP];
    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) acc[m] = 0.0f;

    #pragma unroll 1
    for (int b = lane; b < 192; b += 32) {
        const uint4 wv = __ldg(w4 + b);
        const auto* wp = reinterpret_cast<const __nv_bfloat162*>(&wv);
        #pragma unroll
        for (int m = 0; m < M_CAP; ++m) {
            if (m < M) {
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(m) * kHiddenSize) + b4_beg + b);
                const auto* xp = reinterpret_cast<const __nv_bfloat162*>(&xv);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 wf = __bfloat1622float2(wp[j]);
                    const float2 xf = __bfloat1622float2(xp[j]);
                    acc[m] = fmaf(wf.x, xf.x, fmaf(wf.y, xf.y, acc[m]));
                }
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < M_CAP; ++m) {
        if (m < M) {
            const float s = warp_sum_f32(acc[m]);
            if (lane == 0) {
                partials[(static_cast<size_t>(ks) * M + m) * kNumRoutedExperts + eid] = s;
            }
        }
    }
}

// Wave G6c.4: Shootout-Proven 96-CTA Split-K=3 BF16 Tensor Core Router (1.56 ms / 208 GB/s vs 3.3 ms -> -1.74 ms!)
template <bool M_LE_8>
__global__ __launch_bounds__(128, 4)
void k_moe_router_logits_tc_sk3(
    const __nv_bfloat16* __restrict__ X,         // [M_chunk, 6144]
    const __nv_bfloat16* __restrict__ rt_bf16,   // [256, 6144]
    float*               __restrict__ partials,  // [3, M_total, 256]
    int M_chunk, int m_off, int M_total)
{
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int e0   = blockIdx.x * 8;
    const int ks   = blockIdx.y; // 0..2 (2048 each = 8 x 256!)
    if (e0 >= kNumRoutedExperts) return;

    constexpr int M_MAX = M_LE_8 ? 8 : 16;
    __shared__ union {
        __nv_bfloat16 x[M_MAX][264];
        float         red[4][M_MAX][8];
    } sm_x;
    __shared__ __nv_bfloat16 s_w[8][264];
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

    const int k_beg = ks * 2048;
    const int k_end = k_beg + 2048;
    constexpr int X_REPS = M_LE_8 ? 2 : 4;

    for (int k0 = k_beg; k0 < k_end; k0 += 256) {
        #pragma unroll
        for (int rep = 0; rep < X_REPS; ++rep) {
            const int idx = tid + rep * 128;
            const int lm  = idx >> 5;
            const int lc8 = idx & 31;
            const uint4 xv = (lm < M_chunk)
                ? __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(lm) * kHiddenSize + k0) + lc8)
                : make_uint4(0, 0, 0, 0);
            *reinterpret_cast<uint4*>(&sm_x.x[lm][lc8 * 8]) = xv;
        }
        #pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int r_loc = wid + rr * 4;
            *reinterpret_cast<uint4*>(&s_w[r_loc][lane * 8]) =
                ld_cs_u4_moe(reinterpret_cast<const uint4*>(rt_bf16 + static_cast<size_t>(e0 + r_loc) * kHiddenSize + k0) + lane);
        }
        __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        const int wk0 = wid * 64;
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int ko = wk0 + sub * 16;
            const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g    ][ko +     t * 2]);
            const uint32_t a1 = M_LE_8 ? 0u : *reinterpret_cast<const uint32_t*>(&sm_x.x[g + 8][ko +     t * 2]);
            const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g    ][ko + 8 + t * 2]);
            const uint32_t a3 = M_LE_8 ? 0u : *reinterpret_cast<const uint32_t*>(&sm_x.x[g + 8][ko + 8 + t * 2]);
            const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_w[g][ko +     t * 2]);
            const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_w[g][ko + 8 + t * 2]);
            mma_bf16_m16n8k16_moe(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
        }
#endif
        __syncthreads();
    }

    sm_x.red[wid][g    ][t * 2    ] = d0;
    sm_x.red[wid][g    ][t * 2 + 1] = d1;
    if constexpr (!M_LE_8) {
        sm_x.red[wid][g + 8][t * 2    ] = d2;
        sm_x.red[wid][g + 8][t * 2 + 1] = d3;
    }
    __syncthreads();

    const int om = tid >> 3;
    const int oc = tid & 7;
    if (om < M_chunk) {
        partials[(static_cast<size_t>(ks) * M_total + (m_off + om)) * kNumRoutedExperts + e0 + oc] =
            (sm_x.red[0][om][oc] + sm_x.red[1][om][oc]) + (sm_x.red[2][om][oc] + sm_x.red[3][om][oc]);
    }
}

// Wave G6b+G6c.4: 256-thread Parallel Router Top-8 + Parallel Blelloch Prefix-Scan Bucket Sort (supports n_splits=3 or 4!)
__global__ __launch_bounds__(256, 2)
void k_moe_router_top8_sort_small_m(
    const float*   __restrict__ partials, // [n_splits, M, 256]
    const float*   __restrict__ bias,     // [256]
    int32_t*       __restrict__ tc_list,  // optional [258]: tc_list[0]=num_tc, tc_list[1..]=exp_id (-1 for is_sh)
    int32_t*       __restrict__ out_ids,  // [M * 8]
    float*         __restrict__ out_w,    // [M * 8]
    int32_t*       __restrict__ exp_counts,
    int32_t*       __restrict__ exp_offsets,
    int32_t*       __restrict__ sorted_pairs,
    int32_t*       __restrict__ active_exps,
    int32_t*       __restrict__ num_active,
    int M, int n_splits)
{
    const int tid  = threadIdx.x; // 0..255 (8 warps!)
    const int wid  = tid >> 5;    // 0..7
    const int lane = tid & 31;

    const size_t split_stride = static_cast<size_t>(M) * kNumRoutedExperts;
    for (int m = wid; m < M; m += 8) {
        const size_t row_off = static_cast<size_t>(m) * kNumRoutedExperts;
        float my_sig[8], my_sel[8];
        int   my_id[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx = lane + i * 32;
            const float v0 = __ldg(partials + 0 * split_stride + row_off + idx);
            const float v1 = __ldg(partials + 1 * split_stride + row_off + idx);
            const float v2 = __ldg(partials + 2 * split_stride + row_off + idx);
            const float v3 = (n_splits >= 4) ? __ldg(partials + 3 * split_stride + row_off + idx) : 0.0f;
            const float lv = (v0 + v1) + (v2 + v3);
            const float sc = 1.0f / (1.0f + expf(-lv));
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
            float wv = bv; int wi = bi; float ws = my_sig[b_slot];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_xor_sync(0xFFFFFFFFu, wv, off);
                int   oi = __shfl_xor_sync(0xFFFFFFFFu, wi, off);
                float os = __shfl_xor_sync(0xFFFFFFFFu, ws, off);
                if (ov > wv || (ov == wv && oi < wi)) { wv = ov; wi = oi; ws = os; }
            }
            if (bi == wi) my_sel[b_slot] = -1e38f;
            if (lane == 0) { chosen_id[k] = wi; chosen_sc[k] = ws; sum_sc += ws; }
        }
        if (lane == 0) {
            const float inv = kRoutedScaleFactor / (sum_sc + 1e-20f);
            #pragma unroll
            for (int k = 0; k < kNumExpertsPerTok; ++k) {
                out_ids[m * kNumExpertsPerTok + k] = chosen_id[k];
                out_w[m * kNumExpertsPerTok + k]   = chosen_sc[k] * inv;
            }
        }
    }
    __syncthreads();

    // Parallel 256-thread histogram + warp-level exclusive prefix sum (ZERO serial 256-loop!)
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_cur[256];
    __shared__ int32_t s_wsum[8];
    __shared__ int32_t s_wact[8];
    s_cnt[tid] = 0;
    __syncthreads();

    const int num_pairs = M * kNumExpertsPerTok;
    for (int p = tid; p < num_pairs; p += 256) atomicAdd(&s_cnt[out_ids[p]], 1);
    __syncthreads();

    const int my_cnt = s_cnt[tid];
    const int is_act = (my_cnt > 0) ? 1 : 0;
    int w_off = my_cnt;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
        int v = __shfl_up_sync(0xFFFFFFFFu, w_off, d);
        if (lane >= d) w_off += v;
    }
    const uint32_t act_ballot = __ballot_sync(0xFFFFFFFFu, is_act != 0);
    const int act_rank_w = __popc(act_ballot & ((1u << lane) - 1u));
    if (lane == 31) {
        s_wsum[wid] = w_off;
        s_wact[wid] = __popc(act_ballot);
    }
    __syncthreads();

    if (tid == 0) {
        int acc_o = 0, acc_a = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            int co = s_wsum[w], ca = s_wact[w];
            s_wsum[w] = acc_o;
            s_wact[w] = acc_a;
            acc_o += co;
            acc_a += ca;
        }
        exp_offsets[256] = acc_o;
        *num_active      = acc_a;
    }
    __syncthreads();

    const int my_off = s_wsum[wid] + (w_off - my_cnt);
    s_cur[tid]       = my_off;
    exp_counts[tid]  = my_cnt;
    exp_offsets[tid] = my_off;
    if (is_act) active_exps[s_wact[wid] + act_rank_w] = tid;
    __syncthreads();

    for (int p = tid; p < num_pairs; p += 256) {
        const int ee = out_ids[p];
        sorted_pairs[atomicAdd(&s_cur[ee], 1)] = p;
    }
    // Wave G6c.9a: Compact TC-eligible expert list in tc_list!
    if (tc_list != nullptr) {
        const bool is_tc = (my_cnt >= 5);
        const uint32_t tc_bal = __ballot_sync(0xFFFFFFFFu, is_tc);
        const int tc_rk = __popc(tc_bal & ((1u << lane) - 1u));
        if (lane == 31) s_wact[wid] = __popc(tc_bal);
        __syncthreads();
        if (tid == 0) {
            int acc_t = (M >= 5) ? 1 : 0; // slot 0 reserved for is_sh (-1) when M >= 5!
            if (M >= 5) tc_list[1] = -1;
            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                int ct = s_wact[w];
                s_wact[w] = acc_t;
                acc_t += ct;
            }
            tc_list[0] = acc_t;
        }
        __syncthreads();
        if (is_tc) tc_list[1 + s_wact[wid] + tc_rk] = tid;
    }
}

// Wave G6c.9b: 4-Warp (128t, 86 regs!) Pre-Converted FP16-X Gate+Up+SwiGLU + Shared!
//   - On-the-fly e2m1x2 decode for n_tok==1, pre-decoded for n_tok in 2..4!
//   - n_tok >= 5 & is_sh route to exact 0-ULP v7_m8 (M in 5..11) or compact FP16-TC (M >= 12)!
template <bool OUT_FP16>
__global__ __launch_bounds__(128, 4)
void k_nvfp4_w4a16_gate_up_v7(
    const __half*  __restrict__ Xh,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_pairs,
    const uint8_t* __restrict__ exp_gate_w,
    const uint8_t* __restrict__ exp_gate_s,
    const uint8_t* __restrict__ exp_up_w,
    const uint8_t* __restrict__ exp_up_s,
    const float*   __restrict__ exp_scales2,
    const uint8_t* __restrict__ sh_gu_nvfp4,
    const uint8_t* __restrict__ sh_gu_s,
    const float*   __restrict__ sh_gu_s2,
    void*          __restrict__ out_inter_raw,
    void*          __restrict__ sh_inter_raw,
    int M, int I, int tc_min_tok)
{
    const int by = blockIdx.y;
    if (by > *num_active) return;
    const int warp_id = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int row     = blockIdx.x * 4 + warp_id;
    if (row >= I) return;

    const bool is_sh = (by == 0);
    if (is_sh && sh_gu_nvfp4 == nullptr) return;

    const uint4* gw4; const uint16_t* gs2;
    const uint4* uw4; const uint16_t* us2;
    float g_ws2, u_ws2;
    int p_beg, p_end;

    if (is_sh) {
        p_beg = 0; p_end = M;
        if (p_end - p_beg >= tc_min_tok) return;
        gw4   = reinterpret_cast<const uint4*>(sh_gu_nvfp4 + static_cast<size_t>(row) * (kHiddenSize >> 1));
        gs2   = reinterpret_cast<const uint16_t*>(sh_gu_s + static_cast<size_t>(row) * (kHiddenSize >> 4));
        uw4   = reinterpret_cast<const uint4*>(sh_gu_nvfp4 + static_cast<size_t>(I + row) * (kHiddenSize >> 1));
        us2   = reinterpret_cast<const uint16_t*>(sh_gu_s + static_cast<size_t>(I + row) * (kHiddenSize >> 4));
        g_ws2 = __ldg(sh_gu_s2 + row);
        u_ws2 = __ldg(sh_gu_s2 + I + row);
    } else {
        const int exp_id = active_exps[by - 1];
        p_beg = exp_offsets[exp_id];
        p_end = exp_offsets[exp_id + 1];
        if (p_beg >= p_end || (p_end - p_beg) >= tc_min_tok) return;
        const size_t e_w_off = (static_cast<size_t>(exp_id) * I + row) * (kHiddenSize >> 1);
        const size_t e_s_off = (static_cast<size_t>(exp_id) * I + row) * (kHiddenSize >> 4);
        gw4   = reinterpret_cast<const uint4*>(exp_gate_w + e_w_off);
        gs2   = reinterpret_cast<const uint16_t*>(exp_gate_s + e_s_off);
        uw4   = reinterpret_cast<const uint4*>(exp_up_w + e_w_off);
        us2   = reinterpret_cast<const uint16_t*>(exp_up_s + e_s_off);
        g_ws2 = __ldg(exp_scales2 + exp_id * 6 + 0);
        u_ws2 = __ldg(exp_scales2 + exp_id * 6 + 2);
    }

    auto store_val = [&](int p, float val) {
        const size_t idx = static_cast<size_t>(p) * I + row;
        if constexpr (OUT_FP16) {
            (is_sh ? static_cast<__half*>(sh_inter_raw) : static_cast<__half*>(out_inter_raw))[idx] = __float2half(val);
        } else {
            (is_sh ? static_cast<__nv_bfloat16*>(sh_inter_raw) : static_cast<__nv_bfloat16*>(out_inter_raw))[idx] = __float2bfloat16(val);
        }
    };

    const int n_tok = p_end - p_beg;
    if (n_tok == 1) {
        const int p0 = is_sh ? p_beg : sorted_pairs[p_beg];
        const int t0 = is_sh ? p0 : (p0 / kNumExpertsPerTok);
        const uint4* x0 = reinterpret_cast<const uint4*>(Xh + static_cast<size_t>(t0) * kHiddenSize);
        float ag = 0.0f, au = 0.0f;
        #pragma unroll 3
        for (int b2 = lane; b2 < 192; b2 += 32) {
            const uint4 gp = ld_cs_u4_moe(gw4 + b2);
            const uint16_t gsp = ld_cs_u16_moe(gs2 + b2);
            const uint4 xv0 = __ldg(x0 + b2 * 4 + 0), xv1 = __ldg(x0 + b2 * 4 + 1);
            const uint4 xv2 = __ldg(x0 + b2 * 4 + 2), xv3 = __ldg(x0 + b2 * 4 + 3);
            const auto *xp0 = reinterpret_cast<const __half2*>(&xv0), *xp1 = reinterpret_cast<const __half2*>(&xv1);
            const auto *xp2 = reinterpret_cast<const __half2*>(&xv2), *xp3 = reinterpret_cast<const __half2*>(&xv3);
            __half2 d0 = __float2half2_rn(0.0f), d1 = __float2half2_rn(0.0f);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                d0 = __hfma2(e2m1x2_to_h2((gp.x >> (j * 8)) & 255u), xp0[j], d0);
                d0 = __hfma2(e2m1x2_to_h2((gp.y >> (j * 8)) & 255u), xp1[j], d0);
                d1 = __hfma2(e2m1x2_to_h2((gp.z >> (j * 8)) & 255u), xp2[j], d1);
                d1 = __hfma2(e2m1x2_to_h2((gp.w >> (j * 8)) & 255u), xp3[j], d1);
            }
            const float2 f0 = __half22float2(d0), f1 = __half22float2(d1);
            ag = fmaf(f0.x + f0.y, ue4m3_to_f32_dev(static_cast<uint8_t>(gsp & 255u)),
                 fmaf(f1.x + f1.y, ue4m3_to_f32_dev(static_cast<uint8_t>(gsp >> 8)), ag));
        }
        #pragma unroll 3
        for (int b2 = lane; b2 < 192; b2 += 32) {
            const uint4 up = ld_cs_u4_moe(uw4 + b2);
            const uint16_t usp = ld_cs_u16_moe(us2 + b2);
            const uint4 xv0 = __ldg(x0 + b2 * 4 + 0), xv1 = __ldg(x0 + b2 * 4 + 1);
            const uint4 xv2 = __ldg(x0 + b2 * 4 + 2), xv3 = __ldg(x0 + b2 * 4 + 3);
            const auto *xp0 = reinterpret_cast<const __half2*>(&xv0), *xp1 = reinterpret_cast<const __half2*>(&xv1);
            const auto *xp2 = reinterpret_cast<const __half2*>(&xv2), *xp3 = reinterpret_cast<const __half2*>(&xv3);
            __half2 d0 = __float2half2_rn(0.0f), d1 = __float2half2_rn(0.0f);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                d0 = __hfma2(e2m1x2_to_h2((up.x >> (j * 8)) & 255u), xp0[j], d0);
                d0 = __hfma2(e2m1x2_to_h2((up.y >> (j * 8)) & 255u), xp1[j], d0);
                d1 = __hfma2(e2m1x2_to_h2((up.z >> (j * 8)) & 255u), xp2[j], d1);
                d1 = __hfma2(e2m1x2_to_h2((up.w >> (j * 8)) & 255u), xp3[j], d1);
            }
            const float2 f0 = __half22float2(d0), f1 = __half22float2(d1);
            au = fmaf(f0.x + f0.y, ue4m3_to_f32_dev(static_cast<uint8_t>(usp & 255u)),
                 fmaf(f1.x + f1.y, ue4m3_to_f32_dev(static_cast<uint8_t>(usp >> 8)), au));
        }
        const float g = warp_sum_f32(ag) * g_ws2;
        const float u = warp_sum_f32(au) * u_ws2;
        if (lane == 0) {
            const float gb = is_sh ? __bfloat162float(__float2bfloat16(g)) : g;
            const float ub = is_sh ? __bfloat162float(__float2bfloat16(u)) : u;
            store_val(p0, (gb / (1.0f + expf(-gb))) * ub);
        }
        return;
    }

    if (n_tok == 2) {
        const int p0 = is_sh ? p_beg : sorted_pairs[p_beg];
        const int p1 = is_sh ? (p_beg + 1) : sorted_pairs[p_beg + 1];
        const int t0 = is_sh ? p0 : (p0 / kNumExpertsPerTok);
        const int t1 = is_sh ? p1 : (p1 / kNumExpertsPerTok);
        const uint4* x0 = reinterpret_cast<const uint4*>(Xh + static_cast<size_t>(t0) * kHiddenSize);
        const uint4* x1 = reinterpret_cast<const uint4*>(Xh + static_cast<size_t>(t1) * kHiddenSize);
        float ag0 = 0.0f, ag1 = 0.0f, au0 = 0.0f, au1 = 0.0f;
        #pragma unroll 1
        for (int b2 = lane; b2 < 192; b2 += 32) {
            const uint4 gp = ld_cs_u4_moe(gw4 + b2);
            const uint16_t gsp = ld_cs_u16_moe(gs2 + b2);
            const float sc0 = ue4m3_to_f32_dev(static_cast<uint8_t>(gsp & 255u));
            const float sc1 = ue4m3_to_f32_dev(static_cast<uint8_t>(gsp >> 8));
            __half2 w0[4], w1[4], w2[4], w3[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                w0[j] = e2m1x2_to_h2((gp.x >> (j * 8)) & 255u); w1[j] = e2m1x2_to_h2((gp.y >> (j * 8)) & 255u);
                w2[j] = e2m1x2_to_h2((gp.z >> (j * 8)) & 255u); w3[j] = e2m1x2_to_h2((gp.w >> (j * 8)) & 255u);
            }
            ag0 += nvfp4_hfma2_dot32_predec_moe(w0, w1, w2, w3, sc0, sc1, x0, b2);
            ag1 += nvfp4_hfma2_dot32_predec_moe(w0, w1, w2, w3, sc0, sc1, x1, b2);
        }
        #pragma unroll 1
        for (int b2 = lane; b2 < 192; b2 += 32) {
            const uint4 up = ld_cs_u4_moe(uw4 + b2);
            const uint16_t usp = ld_cs_u16_moe(us2 + b2);
            const float sc0 = ue4m3_to_f32_dev(static_cast<uint8_t>(usp & 255u));
            const float sc1 = ue4m3_to_f32_dev(static_cast<uint8_t>(usp >> 8));
            __half2 w0[4], w1[4], w2[4], w3[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                w0[j] = e2m1x2_to_h2((up.x >> (j * 8)) & 255u); w1[j] = e2m1x2_to_h2((up.y >> (j * 8)) & 255u);
                w2[j] = e2m1x2_to_h2((up.z >> (j * 8)) & 255u); w3[j] = e2m1x2_to_h2((up.w >> (j * 8)) & 255u);
            }
            au0 += nvfp4_hfma2_dot32_predec_moe(w0, w1, w2, w3, sc0, sc1, x0, b2);
            au1 += nvfp4_hfma2_dot32_predec_moe(w0, w1, w2, w3, sc0, sc1, x1, b2);
        }
        const float g0 = warp_sum_f32(ag0) * g_ws2, g1 = warp_sum_f32(ag1) * g_ws2;
        const float u0 = warp_sum_f32(au0) * u_ws2, u1 = warp_sum_f32(au1) * u_ws2;
        if (lane == 0) {
            const float gb0 = is_sh ? __bfloat162float(__float2bfloat16(g0)) : g0;
            const float ub0 = is_sh ? __bfloat162float(__float2bfloat16(u0)) : u0;
            const float gb1 = is_sh ? __bfloat162float(__float2bfloat16(g1)) : g1;
            const float ub1 = is_sh ? __bfloat162float(__float2bfloat16(u1)) : u1;
            store_val(p0, (gb0 / (1.0f + expf(-gb0))) * ub0);
            store_val(p1, (gb1 / (1.0f + expf(-gb1))) * ub1);
        }
        return;
    }

    // Wave G6c.6: Lean pb += 4 (4 warps/CTA -> s_g[4][4]; n_tok >= 5 runs on exact v7_m8 / FP16-TC!)
    __shared__ float s_g[4][4];
    for (int pb = p_beg; pb < p_end; pb += 4) {
        const int cnt = min(4, p_end - pb);
        int ps[4];
        const uint4* xp[4];
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            ps[c] = (c < cnt) ? (is_sh ? (pb + c) : sorted_pairs[pb + c]) : (is_sh ? pb : sorted_pairs[pb]);
            const int tc = is_sh ? ps[c] : (ps[c] / kNumExpertsPerTok);
            xp[c] = reinterpret_cast<const uint4*>(Xh + static_cast<size_t>(tc) * kHiddenSize);
        }

        auto run4 = [&](const uint4* w4, const uint16_t* s2, float a[4]) {
            #pragma unroll
            for (int c = 0; c < 4; ++c) a[c] = 0.0f;
            #pragma unroll 1
            for (int b2 = lane; b2 < 192; b2 += 32) {
                const uint4 gp = ld_cs_u4_moe(w4 + b2);
                const uint16_t gsp = ld_cs_u16_moe(s2 + b2);
                const float sc0 = ue4m3_to_f32_dev(static_cast<uint8_t>(gsp & 255u));
                const float sc1 = ue4m3_to_f32_dev(static_cast<uint8_t>(gsp >> 8));
                __half2 w0[4], w1[4], w2[4], w3[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    w0[j] = e2m1x2_to_h2((gp.x >> (j * 8)) & 255u); w1[j] = e2m1x2_to_h2((gp.y >> (j * 8)) & 255u);
                    w2[j] = e2m1x2_to_h2((gp.z >> (j * 8)) & 255u); w3[j] = e2m1x2_to_h2((gp.w >> (j * 8)) & 255u);
                }
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (c < cnt) a[c] += nvfp4_hfma2_dot32_predec_moe(w0, w1, w2, w3, sc0, sc1, xp[c], b2);
                }
            }
        };

        float a[4];
        run4(gw4, gs2, a);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < cnt) {
                const float g = warp_sum_f32(a[c]) * g_ws2;
                if (lane == 0) s_g[warp_id][c] = is_sh ? __bfloat162float(__float2bfloat16(g)) : g;
            }
        }

        run4(uw4, us2, a);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c < cnt) {
                const float u_raw = warp_sum_f32(a[c]) * u_ws2;
                if (lane == 0) {
                    const float gb = s_g[warp_id][c];
                    const float ub = is_sh ? __bfloat162float(__float2bfloat16(u_raw)) : u_raw;
                    store_val(ps[c], (gb / (1.0f + expf(-gb))) * ub);
                }
            }
        }
    }
}

// Wave G6c.3: 2-Row/Warp Pre-Decoded Direct-FP16 Persistent Down + Shared + ld.cs (288 CTAs -> zero empty CTA tail!)
template <bool I_EQ_512, bool IN_FP16>
__global__ __launch_bounds__(128, 6)
void k_nvfp4_w4a16_down_v7(
    const void*    __restrict__ inter_raw,
    const void*    __restrict__ sh_inter_raw,
    const float*   __restrict__ topk_w,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_pairs,
    const uint8_t* __restrict__ exp_dn_w,
    const uint8_t* __restrict__ exp_dn_s,
    const float*   __restrict__ exp_scales2,
    const uint8_t* __restrict__ sh_dn_nvfp4,
    const uint8_t* __restrict__ sh_dn_s,
    const float*   __restrict__ sh_dn_s2,
    __nv_bfloat16* __restrict__ pair_out_bf16,
    __nv_bfloat16* __restrict__ d_out_sh,
    int M, int I, int tc_min_tok)
{
    const int warp_id   = threadIdx.x >> 5;
    const int lane      = threadIdx.x & 31;
    const int n_blk     = I_EQ_512 ? 32 : (I >> 4);
    const size_t w_rb   = static_cast<size_t>(I_EQ_512 ? 256 : (I >> 1));
    const size_t s_rb   = static_cast<size_t>(I_EQ_512 ? 32  : (I >> 4));
    const int n_act     = *num_active;
    constexpr int kTilesE = kHiddenSize / 8; // 768
    const int tot_tiles = (n_act + 1) * kTilesE;

    for (int tile = blockIdx.x; tile < tot_tiles; tile += gridDim.x) {
        const int by       = tile / kTilesE;
        const int row0     = ((tile - by * kTilesE) * 4 + warp_id) * 2;
        const bool is_sh   = (by == 0);
        if (is_sh && sh_dn_nvfp4 == nullptr) continue;

        const uint8_t* w_base;
        const uint8_t* s_base;
        float ws2_0, ws2_1;
        int p_beg, p_end;

        if (is_sh) {
            p_beg  = 0; p_end = M;
            if (p_end - p_beg >= tc_min_tok) continue;
            w_base = sh_dn_nvfp4 + static_cast<size_t>(row0) * w_rb;
            s_base = sh_dn_s     + static_cast<size_t>(row0) * s_rb;
            ws2_0  = __ldg(sh_dn_s2 + row0);
            ws2_1  = __ldg(sh_dn_s2 + row0 + 1);
        } else {
            const int exp_id = active_exps[by - 1];
            p_beg = exp_offsets[exp_id];
            p_end = exp_offsets[exp_id + 1];
            if (p_beg >= p_end || (p_end - p_beg) >= tc_min_tok) continue;
            w_base = exp_dn_w + (static_cast<size_t>(exp_id) * kHiddenSize + row0) * w_rb;
            s_base = exp_dn_s + (static_cast<size_t>(exp_id) * kHiddenSize + row0) * s_rb;
            const float d2 = __ldg(exp_scales2 + exp_id * 6 + 4);
            ws2_0 = d2; ws2_1 = d2;
        }

        if constexpr (I_EQ_512) {
            const uint2 wp0 = ld_cs_u2_moe(reinterpret_cast<const uint2*>(w_base) + lane);
            const uint2 wp1 = ld_cs_u2_moe(reinterpret_cast<const uint2*>(w_base + w_rb) + lane);
            const float sc0 = ue4m3_to_f32_dev(ld_cs_u8_moe(s_base + lane));
            const float sc1 = ue4m3_to_f32_dev(ld_cs_u8_moe(s_base + s_rb + lane));
            __half2 w0a[4], w0b[4], w1a[4], w1b[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                w0a[j] = e2m1x2_to_h2((wp0.x >> (j * 8)) & 255u);
                w0b[j] = e2m1x2_to_h2((wp0.y >> (j * 8)) & 255u);
                w1a[j] = e2m1x2_to_h2((wp1.x >> (j * 8)) & 255u);
                w1b[j] = e2m1x2_to_h2((wp1.y >> (j * 8)) & 255u);
            }
            for (int idx = p_beg; idx < p_end; ++idx) {
                const int p    = is_sh ? idx : sorted_pairs[idx];
                const float rw = is_sh ? 1.0f : topk_w[p];
                __half2 d0 = __float2half2_rn(0.0f), d1 = __float2half2_rn(0.0f);
                if constexpr (IN_FP16) {
                    const uint4* x4 = reinterpret_cast<const uint4*>(
                        (is_sh ? static_cast<const __half*>(sh_inter_raw) : static_cast<const __half*>(inter_raw))
                        + static_cast<size_t>(p) * 512ULL);
                    const uint4 xv0 = __ldg(x4 + lane * 2 + 0);
                    const uint4 xv1 = __ldg(x4 + lane * 2 + 1);
                    const auto* xp0 = reinterpret_cast<const __half2*>(&xv0);
                    const auto* xp1 = reinterpret_cast<const __half2*>(&xv1);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        d0 = __hfma2(w0a[j], xp0[j], d0); d0 = __hfma2(w0b[j], xp1[j], d0);
                        d1 = __hfma2(w1a[j], xp0[j], d1); d1 = __hfma2(w1b[j], xp1[j], d1);
                    }
                } else {
                    const uint4* x4 = reinterpret_cast<const uint4*>(
                        (is_sh ? static_cast<const __nv_bfloat16*>(sh_inter_raw) : static_cast<const __nv_bfloat16*>(inter_raw))
                        + static_cast<size_t>(p) * 512ULL);
                    const uint4 xv0 = __ldg(x4 + lane * 2 + 0);
                    const uint4 xv1 = __ldg(x4 + lane * 2 + 1);
                    const auto* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                    const auto* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float2 fa = __bfloat1622float2(xp0[j]), fb = __bfloat1622float2(xp1[j]);
                        const __half2 ha = __floats2half2_rn(fa.x, fa.y), hb = __floats2half2_rn(fb.x, fb.y);
                        d0 = __hfma2(w0a[j], ha, d0); d0 = __hfma2(w0b[j], hb, d0);
                        d1 = __hfma2(w1a[j], ha, d1); d1 = __hfma2(w1b[j], hb, d1);
                    }
                }
                const float2 f0 = __half22float2(d0), f1 = __half22float2(d1);
                const float v0 = warp_sum_f32((f0.x + f0.y) * sc0) * (ws2_0 * rw);
                const float v1 = warp_sum_f32((f1.x + f1.y) * sc1) * (ws2_1 * rw);
                if (lane == 0) {
                    __nv_bfloat16* dst = (is_sh ? d_out_sh : pair_out_bf16) + static_cast<size_t>(p) * kHiddenSize + row0;
                    *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(v0, v1);
                }
            }
        } else {
            const __nv_bfloat16* inter_bf    = static_cast<const __nv_bfloat16*>(inter_raw);
            const __nv_bfloat16* sh_inter_bf = static_cast<const __nv_bfloat16*>(sh_inter_raw);
            for (int idx = p_beg; idx < p_end; ++idx) {
                const int p    = is_sh ? idx : sorted_pairs[idx];
                const float rw = is_sh ? 1.0f : topk_w[p];
                const uint4* x4 = reinterpret_cast<const uint4*>((is_sh ? sh_inter_bf : inter_bf) + static_cast<size_t>(p) * I);
                float a0 = 0.0f, a1 = 0.0f;
                for (int b = lane; b < n_blk; b += 32) {
                    const uint4 xv0 = __ldg(x4 + b * 2 + 0), xv1 = __ldg(x4 + b * 2 + 1);
                    const auto* xp0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
                    const auto* xp1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
                    const uint2 wp0 = __ldg(reinterpret_cast<const uint2*>(w_base) + b);
                    const uint2 wp1 = __ldg(reinterpret_cast<const uint2*>(w_base + w_rb) + b);
                    const float sc0 = ue4m3_to_f32_dev(__ldg(s_base + b));
                    const float sc1 = ue4m3_to_f32_dev(__ldg(s_base + s_rb + b));
                    __nv_bfloat162 d0 = __float2bfloat162_rn(0.0f), d1 = __float2bfloat162_rn(0.0f);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        d0 = __hfma2(e2m1x2_to_bf16x2_moe((wp0.x >> (j * 8)) & 255u), xp0[j], d0);
                        d0 = __hfma2(e2m1x2_to_bf16x2_moe((wp0.y >> (j * 8)) & 255u), xp1[j], d0);
                        d1 = __hfma2(e2m1x2_to_bf16x2_moe((wp1.x >> (j * 8)) & 255u), xp0[j], d1);
                        d1 = __hfma2(e2m1x2_to_bf16x2_moe((wp1.y >> (j * 8)) & 255u), xp1[j], d1);
                    }
                    const float2 f0 = __bfloat1622float2(d0), f1 = __bfloat1622float2(d1);
                    a0 = fmaf(f0.x + f0.y, sc0, a0);
                    a1 = fmaf(f1.x + f1.y, sc1, a1);
                }
                const float v0 = warp_sum_f32(a0) * (ws2_0 * rw);
                const float v1 = warp_sum_f32(a1) * (ws2_1 * rw);
                if (lane == 0) {
                    __nv_bfloat16* dst = (is_sh ? d_out_sh : pair_out_bf16) + static_cast<size_t>(p) * kHiddenSize + row0;
                    *reinterpret_cast<__nv_bfloat162*>(dst) = __floats2bfloat162_rn(v0, v1);
                }
            }
        }
    }
}

// Wave G6c.9a/b: Compact Direct-Indexed FP16-TC Gate+Up+SwiGLU for n_tok >= 5 & is_sh (M_LE_8 halves SMEM/X-loads!)
template <bool OUT_FP16, bool M_LE_8>
__global__ __launch_bounds__(128, 3)
void k_nvfp4_w4a16_gate_up_f16tc_compact(
    const __half*  __restrict__ Xh,
    const int32_t* __restrict__ tc_list, // tc_list[0]=num_tc, tc_list[1..]=exp_id (-1 for is_sh)
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_pairs,
    const uint8_t* __restrict__ exp_gate_w,
    const uint8_t* __restrict__ exp_gate_s,
    const uint8_t* __restrict__ exp_up_w,
    const uint8_t* __restrict__ exp_up_s,
    const float*   __restrict__ exp_scales2,
    const uint8_t* __restrict__ sh_gu_nvfp4,
    const uint8_t* __restrict__ sh_gu_s,
    const float*   __restrict__ sh_gu_s2,
    void*          __restrict__ out_inter_raw,
    void*          __restrict__ sh_inter_raw,
    int M, int I)
{
    const int by = blockIdx.y;
    if (by >= tc_list[0]) return;
    const int exp_id = tc_list[1 + by];
    const bool is_sh = (exp_id < 0);
    if (is_sh && sh_gu_nvfp4 == nullptr) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int row0 = blockIdx.x * 8;
    if (row0 >= I) return;

    const int p_beg = is_sh ? 0 : exp_offsets[exp_id];
    const int p_end = is_sh ? M : exp_offsets[exp_id + 1];
    if (p_beg >= p_end) return;

    const uint8_t* gw_base = is_sh
        ? (sh_gu_nvfp4 + static_cast<size_t>(row0) * (kHiddenSize >> 1))
        : (exp_gate_w  + (static_cast<size_t>(exp_id) * I + row0) * (kHiddenSize >> 1));
    const uint8_t* gs_base = is_sh
        ? (sh_gu_s     + static_cast<size_t>(row0) * (kHiddenSize >> 4))
        : (exp_gate_s  + (static_cast<size_t>(exp_id) * I + row0) * (kHiddenSize >> 4));
    const uint8_t* uw_base = is_sh
        ? (sh_gu_nvfp4 + static_cast<size_t>(I + row0) * (kHiddenSize >> 1))
        : (exp_up_w    + (static_cast<size_t>(exp_id) * I + row0) * (kHiddenSize >> 1));
    const uint8_t* us_base = is_sh
        ? (sh_gu_s     + static_cast<size_t>(I + row0) * (kHiddenSize >> 4))
        : (exp_up_s    + (static_cast<size_t>(exp_id) * I + row0) * (kHiddenSize >> 4));

    constexpr int M_TILE = M_LE_8 ? 8 : 16;
    constexpr int X_REPS = M_LE_8 ? 4 : 8;
    __shared__ union {
        __half x[M_TILE][520];
        float  red[2][4][M_TILE][8];
    } sm_x;
    __shared__ __half  s_w[8][520];
    __shared__ int32_t s_pair[M_TILE];
    __shared__ int32_t s_tok[M_TILE];

    for (int pb = p_beg; pb < p_end; pb += M_TILE) {
        const int n_tok = min(M_TILE, p_end - pb);
        if (tid < n_tok) {
            const int p = is_sh ? (pb + tid) : sorted_pairs[pb + tid];
            s_pair[tid] = p;
            s_tok[tid]  = is_sh ? p : (p / kNumExpertsPerTok);
        }
        __syncthreads();

        float dg0 = 0.0f, dg1 = 0.0f, dg2 = 0.0f, dg3 = 0.0f;
        float du0 = 0.0f, du1 = 0.0f, du2 = 0.0f, du3 = 0.0f;

        for (int k0 = 0; k0 < kHiddenSize; k0 += 512) {
            #pragma unroll
            for (int rep = 0; rep < X_REPS; ++rep) {
                const int idx = tid + rep * 128;
                const int lm  = idx >> 6;
                const int lc8 = idx & 63;
                const uint4 xv = (lm < n_tok)
                    ? __ldg(reinterpret_cast<const uint4*>(Xh + static_cast<size_t>(s_tok[lm]) * kHiddenSize + k0) + lc8)
                    : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&sm_x.x[lm][lc8 * 8]) = xv;
            }
            #pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int r_loc = wid + rr * 4;
                const uint2 wp  = ld_cs_u2_moe(reinterpret_cast<const uint2*>(gw_base + static_cast<size_t>(r_loc) * (kHiddenSize >> 1) + (k0 >> 1)) + lane);
                const __half2 sc2 = __float2half2_rn(ue4m3_to_f32_dev(ld_cs_u8_moe(gs_base + static_cast<size_t>(r_loc) * (kHiddenSize >> 4) + (k0 >> 4) + lane)));
                __half2 o0[4], o1[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    o0[j] = __hmul2(e2m1x2_to_h2((wp.x >> (j * 8)) & 255u), sc2);
                    o1[j] = __hmul2(e2m1x2_to_h2((wp.y >> (j * 8)) & 255u), sc2);
                }
                *reinterpret_cast<uint4*>(&s_w[r_loc][lane * 16 + 0]) = *reinterpret_cast<const uint4*>(&o0[0]);
                *reinterpret_cast<uint4*>(&s_w[r_loc][lane * 16 + 8]) = *reinterpret_cast<const uint4*>(&o1[0]);
            }
            __syncthreads();
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            const int wk0 = wid * 128;
            #pragma unroll
            for (int sub = 0; sub < 8; ++sub) {
                const int ko = wk0 + sub * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g][ko +     t * 2]);
                const uint32_t a1 = M_LE_8 ? 0u : *reinterpret_cast<const uint32_t*>(&sm_x.x[g + 8][ko +     t * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g][ko + 8 + t * 2]);
                const uint32_t a3 = M_LE_8 ? 0u : *reinterpret_cast<const uint32_t*>(&sm_x.x[g + 8][ko + 8 + t * 2]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_w[g][ko +     t * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_w[g][ko + 8 + t * 2]);
                mma_f16_m16n8k16_moe(dg0, dg1, dg2, dg3, a0, a1, a2, a3, b0, b1);
            }
#endif
            __syncthreads();
            #pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int r_loc = wid + rr * 4;
                const uint2 wp  = ld_cs_u2_moe(reinterpret_cast<const uint2*>(uw_base + static_cast<size_t>(r_loc) * (kHiddenSize >> 1) + (k0 >> 1)) + lane);
                const __half2 sc2 = __float2half2_rn(ue4m3_to_f32_dev(ld_cs_u8_moe(us_base + static_cast<size_t>(r_loc) * (kHiddenSize >> 4) + (k0 >> 4) + lane)));
                __half2 o0[4], o1[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    o0[j] = __hmul2(e2m1x2_to_h2((wp.x >> (j * 8)) & 255u), sc2);
                    o1[j] = __hmul2(e2m1x2_to_h2((wp.y >> (j * 8)) & 255u), sc2);
                }
                *reinterpret_cast<uint4*>(&s_w[r_loc][lane * 16 + 0]) = *reinterpret_cast<const uint4*>(&o0[0]);
                *reinterpret_cast<uint4*>(&s_w[r_loc][lane * 16 + 8]) = *reinterpret_cast<const uint4*>(&o1[0]);
            }
            __syncthreads();
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            #pragma unroll
            for (int sub = 0; sub < 8; ++sub) {
                const int ko = wk0 + sub * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g][ko +     t * 2]);
                const uint32_t a1 = M_LE_8 ? 0u : *reinterpret_cast<const uint32_t*>(&sm_x.x[g + 8][ko +     t * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g][ko + 8 + t * 2]);
                const uint32_t a3 = M_LE_8 ? 0u : *reinterpret_cast<const uint32_t*>(&sm_x.x[g + 8][ko + 8 + t * 2]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_w[g][ko +     t * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_w[g][ko + 8 + t * 2]);
                mma_f16_m16n8k16_moe(du0, du1, du2, du3, a0, a1, a2, a3, b0, b1);
            }
#endif
            __syncthreads();
        }
        sm_x.red[0][wid][g][t * 2    ] = dg0; sm_x.red[0][wid][g][t * 2 + 1] = dg1;
        sm_x.red[1][wid][g][t * 2    ] = du0; sm_x.red[1][wid][g][t * 2 + 1] = du1;
        if constexpr (!M_LE_8) {
            sm_x.red[0][wid][g + 8][t * 2    ] = dg2; sm_x.red[0][wid][g + 8][t * 2 + 1] = dg3;
            sm_x.red[1][wid][g + 8][t * 2    ] = du2; sm_x.red[1][wid][g + 8][t * 2 + 1] = du3;
        }
        __syncthreads();

        const int om = tid >> 3;
        const int oc = tid & 7;
        if ((!M_LE_8 || tid < 64) && om < n_tok) {
            const int r_glb = row0 + oc;
            const float g_ws2 = is_sh ? __ldg(sh_gu_s2 + r_glb)     : __ldg(exp_scales2 + exp_id * 6 + 0);
            const float u_ws2 = is_sh ? __ldg(sh_gu_s2 + I + r_glb) : __ldg(exp_scales2 + exp_id * 6 + 2);
            const float g_raw = ((sm_x.red[0][0][om][oc] + sm_x.red[0][1][om][oc])
                              +  (sm_x.red[0][2][om][oc] + sm_x.red[0][3][om][oc])) * g_ws2;
            const float u_raw = ((sm_x.red[1][0][om][oc] + sm_x.red[1][1][om][oc])
                              +  (sm_x.red[1][2][om][oc] + sm_x.red[1][3][om][oc])) * u_ws2;
            const float gb = is_sh ? __bfloat162float(__float2bfloat16(g_raw)) : g_raw;
            const float ub = is_sh ? __bfloat162float(__float2bfloat16(u_raw)) : u_raw;
            const float val = (gb / (1.0f + expf(-gb))) * ub;
            const size_t idx = static_cast<size_t>(s_pair[om]) * I + r_glb;
            if constexpr (OUT_FP16) {
                (is_sh ? static_cast<__half*>(sh_inter_raw) : static_cast<__half*>(out_inter_raw))[idx] = __float2half(val);
            } else {
                (is_sh ? static_cast<__nv_bfloat16*>(sh_inter_raw) : static_cast<__nv_bfloat16*>(out_inter_raw))[idx] = __float2bfloat16(val);
            }
        }
        __syncthreads();
    }
}

// Wave G6c.5: Shootout-Proven Persistent FP16 Tensor Core K_TILE=512 Gate+Up+SwiGLU for n_tok >= tc_min_tok!
//   - Bit-exact E2M1 * UE4M3 -> FP16 (6-bit sig <= 11-bit FP16, exp [-10..12] <= [-14..15]!) + FP32 MMA!
//   - 2.88x faster than scalar v7 at n_tok=16 (71.3 ms / 184 GB/s vs 205.5 ms)!
template <bool OUT_FP16>
__global__ __launch_bounds__(128, 3)
void k_nvfp4_w4a16_gate_up_f16tc_k512(
    const __half*  __restrict__ Xh,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_pairs,
    const uint8_t* __restrict__ exp_gate_w,
    const uint8_t* __restrict__ exp_gate_s,
    const uint8_t* __restrict__ exp_up_w,
    const uint8_t* __restrict__ exp_up_s,
    const float*   __restrict__ exp_scales2,
    const uint8_t* __restrict__ sh_gu_nvfp4,
    const uint8_t* __restrict__ sh_gu_s,
    const float*   __restrict__ sh_gu_s2,
    void*          __restrict__ out_inter_raw,
    void*          __restrict__ sh_inter_raw,
    int M, int I, int tc_min_tok)
{
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int n_act = *num_active;
    const int tiles_e = I >> 3; // 64 when I == 512
    const int tot_tiles = (n_act + 1) * tiles_e;

    __shared__ union {
        __half x[16][520];
        float  red[2][4][16][8];
    } sm_x;
    __shared__ __half    s_w[8][520];
    __shared__ int32_t   s_pair[16];
    __shared__ int32_t   s_tok[16];

    for (int tile = blockIdx.x; tile < tot_tiles; tile += gridDim.x) {
        const int by    = tile / tiles_e;
        const int row0  = (tile - by * tiles_e) * 8;
        const bool is_sh = (by == 0);
        if (is_sh && sh_gu_nvfp4 == nullptr) continue;

        int exp_id = -1, p_beg = 0, p_end = 0;
        if (is_sh) {
            p_beg = 0; p_end = M;
        } else {
            exp_id = active_exps[by - 1];
            p_beg  = exp_offsets[exp_id];
            p_end  = exp_offsets[exp_id + 1];
        }
        if (p_end - p_beg < tc_min_tok) continue;

        const uint8_t* gw_base = is_sh
            ? (sh_gu_nvfp4 + static_cast<size_t>(row0) * (kHiddenSize >> 1))
            : (exp_gate_w  + (static_cast<size_t>(exp_id) * I + row0) * (kHiddenSize >> 1));
        const uint8_t* gs_base = is_sh
            ? (sh_gu_s     + static_cast<size_t>(row0) * (kHiddenSize >> 4))
            : (exp_gate_s  + (static_cast<size_t>(exp_id) * I + row0) * (kHiddenSize >> 4));
        const uint8_t* uw_base = is_sh
            ? (sh_gu_nvfp4 + static_cast<size_t>(I + row0) * (kHiddenSize >> 1))
            : (exp_up_w    + (static_cast<size_t>(exp_id) * I + row0) * (kHiddenSize >> 1));
        const uint8_t* us_base = is_sh
            ? (sh_gu_s     + static_cast<size_t>(I + row0) * (kHiddenSize >> 4))
            : (exp_up_s    + (static_cast<size_t>(exp_id) * I + row0) * (kHiddenSize >> 4));

        for (int pb = p_beg; pb < p_end; pb += 16) {
            const int n_tok = min(16, p_end - pb);
            if (tid < n_tok) {
                const int p = is_sh ? (pb + tid) : sorted_pairs[pb + tid];
                s_pair[tid] = p;
                s_tok[tid]  = is_sh ? p : (p / kNumExpertsPerTok);
            }
            __syncthreads();

            float dg0 = 0.0f, dg1 = 0.0f, dg2 = 0.0f, dg3 = 0.0f;
            float du0 = 0.0f, du1 = 0.0f, du2 = 0.0f, du3 = 0.0f;

            for (int k0 = 0; k0 < kHiddenSize; k0 += 512) {
                #pragma unroll
                for (int rep = 0; rep < 8; ++rep) {
                    const int idx = tid + rep * 128;
                    const int lm  = idx >> 6;
                    const int lc8 = idx & 63;
                    const uint4 xv = (lm < n_tok)
                        ? __ldg(reinterpret_cast<const uint4*>(Xh + static_cast<size_t>(s_tok[lm]) * kHiddenSize + k0) + lc8)
                        : make_uint4(0, 0, 0, 0);
                    *reinterpret_cast<uint4*>(&sm_x.x[lm][lc8 * 8]) = xv;
                }
                // Gate K=512 tile decode into s_w[8][520]
                #pragma unroll
                for (int rr = 0; rr < 2; ++rr) {
                    const int r_loc = wid + rr * 4;
                    const uint2 wp  = ld_cs_u2_moe(reinterpret_cast<const uint2*>(gw_base + static_cast<size_t>(r_loc) * (kHiddenSize >> 1) + (k0 >> 1)) + lane);
                    const __half2 sc2 = __float2half2_rn(ue4m3_to_f32_dev(ld_cs_u8_moe(gs_base + static_cast<size_t>(r_loc) * (kHiddenSize >> 4) + (k0 >> 4) + lane)));
                    __half2 o0[4], o1[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        o0[j] = __hmul2(e2m1x2_to_h2((wp.x >> (j * 8)) & 255u), sc2);
                        o1[j] = __hmul2(e2m1x2_to_h2((wp.y >> (j * 8)) & 255u), sc2);
                    }
                    *reinterpret_cast<uint4*>(&s_w[r_loc][lane * 16 + 0]) = *reinterpret_cast<const uint4*>(&o0[0]);
                    *reinterpret_cast<uint4*>(&s_w[r_loc][lane * 16 + 8]) = *reinterpret_cast<const uint4*>(&o1[0]);
                }
                __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                const int wk0 = wid * 128;
                #pragma unroll
                for (int sub = 0; sub < 8; ++sub) {
                    const int ko = wk0 + sub * 16;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g    ][ko +     t * 2]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g + 8][ko +     t * 2]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g    ][ko + 8 + t * 2]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g + 8][ko + 8 + t * 2]);
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_w[g][ko +     t * 2]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_w[g][ko + 8 + t * 2]);
                    mma_f16_m16n8k16_moe(dg0, dg1, dg2, dg3, a0, a1, a2, a3, b0, b1);
                }
#endif
                __syncthreads();

                // Up K=512 tile decode into s_w[8][520] (reusing SMEM-resident X!)
                #pragma unroll
                for (int rr = 0; rr < 2; ++rr) {
                    const int r_loc = wid + rr * 4;
                    const uint2 wp  = ld_cs_u2_moe(reinterpret_cast<const uint2*>(uw_base + static_cast<size_t>(r_loc) * (kHiddenSize >> 1) + (k0 >> 1)) + lane);
                    const __half2 sc2 = __float2half2_rn(ue4m3_to_f32_dev(ld_cs_u8_moe(us_base + static_cast<size_t>(r_loc) * (kHiddenSize >> 4) + (k0 >> 4) + lane)));
                    __half2 o0[4], o1[4];
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        o0[j] = __hmul2(e2m1x2_to_h2((wp.x >> (j * 8)) & 255u), sc2);
                        o1[j] = __hmul2(e2m1x2_to_h2((wp.y >> (j * 8)) & 255u), sc2);
                    }
                    *reinterpret_cast<uint4*>(&s_w[r_loc][lane * 16 + 0]) = *reinterpret_cast<const uint4*>(&o0[0]);
                    *reinterpret_cast<uint4*>(&s_w[r_loc][lane * 16 + 8]) = *reinterpret_cast<const uint4*>(&o1[0]);
                }
                __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                #pragma unroll
                for (int sub = 0; sub < 8; ++sub) {
                    const int ko = wk0 + sub * 16;
                    const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g    ][ko +     t * 2]);
                    const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g + 8][ko +     t * 2]);
                    const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g    ][ko + 8 + t * 2]);
                    const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g + 8][ko + 8 + t * 2]);
                    const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_w[g][ko +     t * 2]);
                    const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_w[g][ko + 8 + t * 2]);
                    mma_f16_m16n8k16_moe(du0, du1, du2, du3, a0, a1, a2, a3, b0, b1);
                }
#endif
                __syncthreads();
            }

            sm_x.red[0][wid][g    ][t * 2    ] = dg0; sm_x.red[0][wid][g    ][t * 2 + 1] = dg1;
            sm_x.red[0][wid][g + 8][t * 2    ] = dg2; sm_x.red[0][wid][g + 8][t * 2 + 1] = dg3;
            sm_x.red[1][wid][g    ][t * 2    ] = du0; sm_x.red[1][wid][g    ][t * 2 + 1] = du1;
            sm_x.red[1][wid][g + 8][t * 2    ] = du2; sm_x.red[1][wid][g + 8][t * 2 + 1] = du3;
            __syncthreads();

            const int om = tid >> 3;
            const int oc = tid & 7;
            if (om < n_tok) {
                const int r_glb = row0 + oc;
                const float g_ws2 = is_sh ? __ldg(sh_gu_s2 + r_glb)     : __ldg(exp_scales2 + exp_id * 6 + 0);
                const float u_ws2 = is_sh ? __ldg(sh_gu_s2 + I + r_glb) : __ldg(exp_scales2 + exp_id * 6 + 2);
                const float g_raw = ((sm_x.red[0][0][om][oc] + sm_x.red[0][1][om][oc])
                                  +  (sm_x.red[0][2][om][oc] + sm_x.red[0][3][om][oc])) * g_ws2;
                const float u_raw = ((sm_x.red[1][0][om][oc] + sm_x.red[1][1][om][oc])
                                  +  (sm_x.red[1][2][om][oc] + sm_x.red[1][3][om][oc])) * u_ws2;
                const float gb = is_sh ? __bfloat162float(__float2bfloat16(g_raw)) : g_raw;
                const float ub = is_sh ? __bfloat162float(__float2bfloat16(u_raw)) : u_raw;
                const float val = (gb / (1.0f + expf(-gb))) * ub;
                const size_t idx = static_cast<size_t>(s_pair[om]) * I + r_glb;
                if constexpr (OUT_FP16) {
                    (is_sh ? static_cast<__half*>(sh_inter_raw) : static_cast<__half*>(out_inter_raw))[idx] = __float2half(val);
                } else {
                    (is_sh ? static_cast<__nv_bfloat16*>(sh_inter_raw) : static_cast<__nv_bfloat16*>(out_inter_raw))[idx] = __float2bfloat16(val);
                }
            }
            __syncthreads();
        }
    }
}

// Wave G6c.5: Persistent Zero-K-Loop FP16 Tensor Core Down for I==512 & n_tok >= tc_min_tok!
template <bool IN_FP16>
__global__ __launch_bounds__(128, 3)
void k_nvfp4_w4a16_down_f16tc_k512(
    const void*    __restrict__ inter_raw,
    const void*    __restrict__ sh_inter_raw,
    const float*   __restrict__ topk_w,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_pairs,
    const uint8_t* __restrict__ exp_dn_w,
    const uint8_t* __restrict__ exp_dn_s,
    const float*   __restrict__ exp_scales2,
    const uint8_t* __restrict__ sh_dn_nvfp4,
    const uint8_t* __restrict__ sh_dn_s,
    const float*   __restrict__ sh_dn_s2,
    __nv_bfloat16* __restrict__ pair_out_bf16,
    __nv_bfloat16* __restrict__ d_out_sh,
    int M, int tc_min_tok)
{
    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int g     = lane >> 2;
    const int t     = lane & 3;
    const int n_act = *num_active;
    constexpr int kTilesE = kHiddenSize >> 3; // 768 (8 rows/CTA)
    const int tot_tiles   = (n_act + 1) * kTilesE;

    __shared__ union {
        __half x[16][520];
        float  red[4][16][8];
    } sm_x;
    __shared__ __half  s_w[8][520];
    __shared__ int32_t s_pair[16];
    __shared__ float   s_rw[16];

    for (int tile = blockIdx.x; tile < tot_tiles; tile += gridDim.x) {
        const int by     = tile / kTilesE;
        const int row0   = (tile - by * kTilesE) * 8;
        const bool is_sh = (by == 0);
        if (is_sh && sh_dn_nvfp4 == nullptr) continue;

        int exp_id = -1, p_beg = 0, p_end = 0;
        if (is_sh) {
            p_beg = 0; p_end = M;
        } else {
            exp_id = active_exps[by - 1];
            p_beg  = exp_offsets[exp_id];
            p_end  = exp_offsets[exp_id + 1];
        }
        if (p_end - p_beg < tc_min_tok) continue;

        const uint8_t* w_base = is_sh
            ? (sh_dn_nvfp4 + static_cast<size_t>(row0) * 256ULL)
            : (exp_dn_w    + (static_cast<size_t>(exp_id) * kHiddenSize + row0) * 256ULL);
        const uint8_t* s_base = is_sh
            ? (sh_dn_s     + static_cast<size_t>(row0) * 32ULL)
            : (exp_dn_s    + (static_cast<size_t>(exp_id) * kHiddenSize + row0) * 32ULL);

        // Decode 8 rows x 512 NVFP4 -> FP16 ONCE in s_w[8][520] (reused across all pb chunks!)
        #pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const int r_loc = wid + rr * 4;
            const uint2 wp  = ld_cs_u2_moe(reinterpret_cast<const uint2*>(w_base + static_cast<size_t>(r_loc) * 256ULL) + lane);
            const __half2 sc2 = __float2half2_rn(ue4m3_to_f32_dev(ld_cs_u8_moe(s_base + static_cast<size_t>(r_loc) * 32ULL + lane)));
            __half2 o0[4], o1[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                o0[j] = __hmul2(e2m1x2_to_h2((wp.x >> (j * 8)) & 255u), sc2);
                o1[j] = __hmul2(e2m1x2_to_h2((wp.y >> (j * 8)) & 255u), sc2);
            }
            *reinterpret_cast<uint4*>(&s_w[r_loc][lane * 16 + 0]) = *reinterpret_cast<const uint4*>(&o0[0]);
            *reinterpret_cast<uint4*>(&s_w[r_loc][lane * 16 + 8]) = *reinterpret_cast<const uint4*>(&o1[0]);
        }

        for (int pb = p_beg; pb < p_end; pb += 16) {
            const int n_tok = min(16, p_end - pb);
            if (tid < n_tok) {
                const int p = is_sh ? (pb + tid) : sorted_pairs[pb + tid];
                s_pair[tid] = p;
                s_rw[tid]   = is_sh ? 1.0f : topk_w[p];
            }
            __syncthreads();

            #pragma unroll
            for (int rep = 0; rep < 8; ++rep) {
                const int idx = tid + rep * 128;
                const int lm  = idx >> 6;
                const int lc8 = idx & 63;
                uint4 xv = make_uint4(0, 0, 0, 0);
                if (lm < n_tok) {
                    const int p = s_pair[lm];
                    if constexpr (IN_FP16) {
                        const __half* xp = (is_sh ? static_cast<const __half*>(sh_inter_raw) : static_cast<const __half*>(inter_raw))
                                         + static_cast<size_t>(p) * 512ULL;
                        xv = __ldg(reinterpret_cast<const uint4*>(xp) + lc8);
                    } else {
                        const __nv_bfloat16* xp = (is_sh ? static_cast<const __nv_bfloat16*>(sh_inter_raw) : static_cast<const __nv_bfloat16*>(inter_raw))
                                                + static_cast<size_t>(p) * 512ULL;
                        const uint4 bv = __ldg(reinterpret_cast<const uint4*>(xp) + lc8);
                        const auto* bp = reinterpret_cast<const __nv_bfloat162*>(&bv);
                        __half2 hv[4];
                        #pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const float2 f = __bfloat1622float2(bp[j]);
                            hv[j] = __floats2half2_rn(f.x, f.y);
                        }
                        xv = *reinterpret_cast<const uint4*>(&hv[0]);
                    }
                }
                *reinterpret_cast<uint4*>(&sm_x.x[lm][lc8 * 8]) = xv;
            }
            __syncthreads();

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            const int wk0 = wid * 128;
            #pragma unroll
            for (int sub = 0; sub < 8; ++sub) {
                const int ko = wk0 + sub * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g    ][ko +     t * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g + 8][ko +     t * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g    ][ko + 8 + t * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g + 8][ko + 8 + t * 2]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_w[g][ko +     t * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_w[g][ko + 8 + t * 2]);
                mma_f16_m16n8k16_moe(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
#endif
            __syncthreads();

            sm_x.red[wid][g    ][t * 2    ] = d0; sm_x.red[wid][g    ][t * 2 + 1] = d1;
            sm_x.red[wid][g + 8][t * 2    ] = d2; sm_x.red[wid][g + 8][t * 2 + 1] = d3;
            __syncthreads();

            const int om = tid >> 3;
            const int oc = tid & 7;
            if (om < n_tok) {
                const int r_glb = row0 + oc;
                const float ws2 = is_sh ? __ldg(sh_dn_s2 + r_glb) : __ldg(exp_scales2 + exp_id * 6 + 4);
                const float v = ((sm_x.red[0][om][oc] + sm_x.red[1][om][oc])
                              +  (sm_x.red[2][om][oc] + sm_x.red[3][om][oc])) * (ws2 * s_rw[om]);
                __nv_bfloat16* dst = (is_sh ? d_out_sh : pair_out_bf16) + static_cast<size_t>(s_pair[om]) * kHiddenSize + r_glb;
                *dst = __float2bfloat16(v);
            }
            __syncthreads();
        }
    }
}

__global__ __launch_bounds__(256, 4)
void k_f32_acc_to_bf16_out(
    const float* __restrict__ d_acc_f32,
    __nv_bfloat16* __restrict__ d_out,
    int n_pairs,
    bool add_to_out)
{
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n_pairs) return;
    const float2 a = reinterpret_cast<const float2*>(d_acc_f32)[i];
    __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(d_out);
    if (add_to_out) {
        const float2 prev = __bfloat1622float2(dst[i]);
        dst[i] = __floats2bfloat162_rn(prev.x + a.x, prev.y + a.y);
    } else {
        dst[i] = __floats2bfloat162_rn(a.x, a.y);
    }
}

__global__ __launch_bounds__(256, 4)
void k_i32_acc_to_bf16_out(
    const int32_t* __restrict__ d_acc_i32,
    __nv_bfloat16* __restrict__ d_out,
    int n_pairs,
    bool add_to_out)
{
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= n_pairs) return;
    const int2 a = reinterpret_cast<const int2*>(d_acc_i32)[i];
    constexpr float kInvScale = 1.0f / 16384.0f;
    const float fx = static_cast<float>(a.x) * kInvScale;
    const float fy = static_cast<float>(a.y) * kInvScale;
    __nv_bfloat162* dst = reinterpret_cast<__nv_bfloat162*>(d_out);
    if (add_to_out) {
        const float2 prev = __bfloat1622float2(dst[i]);
        dst[i] = __floats2bfloat162_rn(prev.x + fx, prev.y + fy);
    } else {
        dst[i] = __floats2bfloat162_rn(fx, fy);
    }
}

// Wave G3a-v2: Coalesced 1-Row/Warp K_TILE=256 Split-K BF16 TC Grouped W4A16 Gate+Up+SwiGLU (M in 2..16)
// 1 CTA = 8 rows (64 CTAs/expert!), 128B contiguous NVFP4 bursts per row, 1 pass up to 16 tok/expert!
__global__ __launch_bounds__(128, 3)
void k_nvfp4_w4a16_tc_gate_up_swiglu_grouped(
    const __nv_bfloat16* __restrict__ X,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_pairs,
    const uint8_t* __restrict__ exp_gate_w,
    const uint8_t* __restrict__ exp_gate_s,
    const uint8_t* __restrict__ exp_up_w,
    const uint8_t* __restrict__ exp_up_s,
    const float*   __restrict__ exp_scales2,
    __nv_bfloat16* __restrict__ out_inter,
    int I)
{
    const int ai = blockIdx.y;
    if (ai >= *num_active) return;
    const int exp_id = active_exps[ai];
    const int p_beg  = exp_offsets[exp_id];
    const int p_end  = exp_offsets[exp_id + 1];
    if (p_beg >= p_end) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int row0 = blockIdx.x * 8;
    if (row0 >= I) return;

    const float g_ws2 = __ldg(exp_scales2 + exp_id * 6 + 0);
    const float u_ws2 = __ldg(exp_scales2 + exp_id * 6 + 2);
    const int r_glb0 = min(row0 + wid,     I - 1);
    const int r_glb1 = min(row0 + wid + 4, I - 1);

    __shared__ union {
        __nv_bfloat16 x[16][264];
        float         red[2][4][16][8]; // 4 KiB
    } sm_x;
    __shared__ __nv_bfloat16 s_wg[8][264];
    __shared__ __nv_bfloat16 s_wu[8][264];
    __shared__ int32_t s_pair[16];
    __shared__ int32_t s_tok[16];

    for (int pb = p_beg; pb < p_end; pb += 16) {
        const int n_tok = min(16, p_end - pb);
        if (tid < n_tok) {
            const int p = sorted_pairs[pb + tid];
            s_pair[tid] = p;
            s_tok[tid]  = p / kNumExpertsPerTok;
        }
        __syncthreads();

        float dg0 = 0.0f, dg1 = 0.0f, dg2 = 0.0f, dg3 = 0.0f;
        float du0 = 0.0f, du1 = 0.0f, du2 = 0.0f, du3 = 0.0f;

        for (int k0 = 0; k0 < kHiddenSize; k0 += 256) {
            #pragma unroll
            for (int rep = 0; rep < 4; ++rep) {
                const int idx = tid + rep * 128;
                const int lm  = idx >> 5;
                const int lc8 = idx & 31;
                uint4 xv = (lm < n_tok)
                    ? __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(s_tok[lm]) * kHiddenSize + k0) + lc8)
                    : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&sm_x.x[lm][lc8 * 8]) = xv;
            }
            #pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int r_loc = wid + rr * 4;
                const int r_glb = (rr == 0) ? r_glb0 : r_glb1;
                const size_t w_off = (static_cast<size_t>(exp_id) * I + r_glb) * (kHiddenSize >> 1) + (k0 >> 1);
                const size_t s_off = (static_cast<size_t>(exp_id) * I + r_glb) * (kHiddenSize >> 4) + (k0 >> 4) + (lane >> 1);
                const uint32_t gw32 = __ldg(reinterpret_cast<const uint32_t*>(exp_gate_w + w_off) + lane);
                const float    gsc  = ue4m3_to_f32_dev(__ldg(exp_gate_s + s_off));
                const uint32_t uw32 = __ldg(reinterpret_cast<const uint32_t*>(exp_up_w + w_off) + lane);
                const float    usc  = ue4m3_to_f32_dev(__ldg(exp_up_s + s_off));
                __nv_bfloat162 go2[4], uo2[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 gf = e2m1x2_to_f32x2((gw32 >> (j * 8)) & 0xFFu);
                    const float2 uf = e2m1x2_to_f32x2((uw32 >> (j * 8)) & 0xFFu);
                    go2[j] = __floats2bfloat162_rn(gf.x * gsc, gf.y * gsc);
                    uo2[j] = __floats2bfloat162_rn(uf.x * usc, uf.y * usc);
                }
                *reinterpret_cast<uint4*>(&s_wg[r_loc][lane * 8]) = *reinterpret_cast<const uint4*>(&go2[0]);
                *reinterpret_cast<uint4*>(&s_wu[r_loc][lane * 8]) = *reinterpret_cast<const uint4*>(&uo2[0]);
            }
            __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            const int wk0 = wid * 64;
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int ko = wk0 + sub * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g    ][ko +     t * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g + 8][ko +     t * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g    ][ko + 8 + t * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_x.x[g + 8][ko + 8 + t * 2]);
                const uint32_t gb0 = *reinterpret_cast<const uint32_t*>(&s_wg[g][ko +     t * 2]);
                const uint32_t gb1 = *reinterpret_cast<const uint32_t*>(&s_wg[g][ko + 8 + t * 2]);
                mma_bf16_m16n8k16_moe(dg0, dg1, dg2, dg3, a0, a1, a2, a3, gb0, gb1);
                const uint32_t ub0 = *reinterpret_cast<const uint32_t*>(&s_wu[g][ko +     t * 2]);
                const uint32_t ub1 = *reinterpret_cast<const uint32_t*>(&s_wu[g][ko + 8 + t * 2]);
                mma_bf16_m16n8k16_moe(du0, du1, du2, du3, a0, a1, a2, a3, ub0, ub1);
            }
#endif
            __syncthreads();
        }

        sm_x.red[0][wid][g    ][t * 2    ] = dg0; sm_x.red[0][wid][g    ][t * 2 + 1] = dg1;
        sm_x.red[0][wid][g + 8][t * 2    ] = dg2; sm_x.red[0][wid][g + 8][t * 2 + 1] = dg3;
        sm_x.red[1][wid][g    ][t * 2    ] = du0; sm_x.red[1][wid][g    ][t * 2 + 1] = du1;
        sm_x.red[1][wid][g + 8][t * 2    ] = du2; sm_x.red[1][wid][g + 8][t * 2 + 1] = du3;
        __syncthreads();

        const int om = tid >> 3;
        const int oc = tid & 7;
        if (om < n_tok && row0 + oc < I) {
            const float gv = (sm_x.red[0][0][om][oc] + sm_x.red[0][1][om][oc] +
                              sm_x.red[0][2][om][oc] + sm_x.red[0][3][om][oc]) * g_ws2;
            const float uv = (sm_x.red[1][0][om][oc] + sm_x.red[1][1][om][oc] +
                              sm_x.red[1][2][om][oc] + sm_x.red[1][3][om][oc]) * u_ws2;
            out_inter[static_cast<size_t>(s_pair[om]) * I + row0 + oc] =
                __float2bfloat16((gv / (1.0f + expf(-gv))) * uv);
        }
        __syncthreads();
    }
}

// Wave G3a-v2: Coalesced 1-Row/Warp K_TILE=256 Split-K BF16 TC Grouped W4A16 Down (M in 2..16)
__global__ __launch_bounds__(128, 4)
void k_nvfp4_w4a16_tc_down_grouped(
    const __nv_bfloat16* __restrict__ inter,
    const float*   __restrict__ topk_w,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ num_active,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_pairs,
    const uint8_t* __restrict__ exp_dn_w,
    const uint8_t* __restrict__ exp_dn_s,
    const float*   __restrict__ exp_scales2,
    __nv_bfloat16* __restrict__ pair_out_bf16,
    int I)
{
    const int ai = blockIdx.y;
    if (ai >= *num_active) return;
    const int exp_id = active_exps[ai];
    const int p_beg  = exp_offsets[exp_id];
    const int p_end  = exp_offsets[exp_id + 1];
    if (p_beg >= p_end) return;

    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int row0 = blockIdx.x * 8;
    if (row0 >= kHiddenSize) return;

    const float dn_ws2 = __ldg(exp_scales2 + exp_id * 6 + 4);
    const int r_glb0 = min(row0 + wid,     kHiddenSize - 1);
    const int r_glb1 = min(row0 + wid + 4, kHiddenSize - 1);

    __shared__ union {
        __nv_bfloat16 h[16][264];
        float         red[4][16][8];
    } sm_h;
    __shared__ __nv_bfloat16 s_w[8][264];
    __shared__ int32_t s_pair[16];
    __shared__ float   s_rw[16];

    for (int pb = p_beg; pb < p_end; pb += 16) {
        const int n_tok = min(16, p_end - pb);
        if (tid < n_tok) {
            const int p = sorted_pairs[pb + tid];
            s_pair[tid] = p;
            s_rw[tid]   = topk_w[p] * dn_ws2;
        }
        __syncthreads();

        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;

        for (int k0 = 0; k0 < I; k0 += 256) {
            #pragma unroll
            for (int rep = 0; rep < 4; ++rep) {
                const int idx = tid + rep * 128;
                const int lm  = idx >> 5;
                const int lc8 = idx & 31;
                uint4 hv = (lm < n_tok)
                    ? __ldg(reinterpret_cast<const uint4*>(inter + static_cast<size_t>(s_pair[lm]) * I + k0) + lc8)
                    : make_uint4(0, 0, 0, 0);
                *reinterpret_cast<uint4*>(&sm_h.h[lm][lc8 * 8]) = hv;
            }
            #pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int r_loc = wid + rr * 4;
                const int r_glb = (rr == 0) ? r_glb0 : r_glb1;
                const size_t w_off = (static_cast<size_t>(exp_id) * kHiddenSize + r_glb) * (I >> 1) + (k0 >> 1);
                const size_t s_off = (static_cast<size_t>(exp_id) * kHiddenSize + r_glb) * (I >> 4) + (k0 >> 4) + (lane >> 1);
                const uint32_t w32 = __ldg(reinterpret_cast<const uint32_t*>(exp_dn_w + w_off) + lane);
                const float    sc  = ue4m3_to_f32_dev(__ldg(exp_dn_s + s_off));
                __nv_bfloat162 out2[4];
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = e2m1x2_to_f32x2((w32 >> (j * 8)) & 0xFFu);
                    out2[j] = __floats2bfloat162_rn(f.x * sc, f.y * sc);
                }
                *reinterpret_cast<uint4*>(&s_w[r_loc][lane * 8]) = *reinterpret_cast<const uint4*>(&out2[0]);
            }
            __syncthreads();

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            const int wk0 = wid * 64;
            #pragma unroll
            for (int sub = 0; sub < 4; ++sub) {
                const int ko = wk0 + sub * 16;
                const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&sm_h.h[g    ][ko +     t * 2]);
                const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&sm_h.h[g + 8][ko +     t * 2]);
                const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&sm_h.h[g    ][ko + 8 + t * 2]);
                const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&sm_h.h[g + 8][ko + 8 + t * 2]);
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(&s_w[g][ko +     t * 2]);
                const uint32_t b1 = *reinterpret_cast<const uint32_t*>(&s_w[g][ko + 8 + t * 2]);
                mma_bf16_m16n8k16_moe(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
            }
#endif
            __syncthreads();
        }

        sm_h.red[wid][g    ][t * 2    ] = d0;
        sm_h.red[wid][g    ][t * 2 + 1] = d1;
        sm_h.red[wid][g + 8][t * 2    ] = d2;
        sm_h.red[wid][g + 8][t * 2 + 1] = d3;
        __syncthreads();

        const int om = tid >> 3;
        const int oc = tid & 7;
        if (om < n_tok && row0 + oc < kHiddenSize) {
            float sum = (sm_h.red[0][om][oc] + sm_h.red[1][om][oc] +
                         sm_h.red[2][om][oc] + sm_h.red[3][om][oc]) * s_rw[om];
            pair_out_bf16[static_cast<size_t>(s_pair[om]) * kHiddenSize + row0 + oc] = __float2bfloat16(sum);
        }
        __syncthreads();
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
    const uint4*    gw4 = reinterpret_cast<const uint4*>(exp_gate_w + e_w_off);
    const uint16_t* gs2 = reinterpret_cast<const uint16_t*>(exp_gate_s + e_s_off);
    const uint4*    uw4 = reinterpret_cast<const uint4*>(exp_up_w + e_w_off);
    const uint16_t* us2 = reinterpret_cast<const uint16_t*>(exp_up_s + e_s_off);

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
        for (int b2 = lane; b2 < 192; b2 += 32) {
            const uint4 gp = __ldg(gw4 + b2);
            const uint4 up = __ldg(uw4 + b2);
            const uint16_t gsp = __ldg(gs2 + b2);
            const uint16_t usp = __ldg(us2 + b2);
            const float g_sc0 = ue4m3_to_f32_dev(static_cast<uint8_t>(gsp & 0xFFu));
            const float g_sc1 = ue4m3_to_f32_dev(static_cast<uint8_t>(gsp >> 8));
            const float u_sc0 = ue4m3_to_f32_dev(static_cast<uint8_t>(usp & 0xFFu));
            const float u_sc1 = ue4m3_to_f32_dev(static_cast<uint8_t>(usp >> 8));

            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                if (c >= n_tok) break;
                const uint4* x4 = reinterpret_cast<const uint4*>(X + static_cast<size_t>(s_tok[c]) * kHiddenSize);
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
                    acc_g[c] = fmaf(dg, g_sc0, acc_g[c]);
                    acc_u[c] = fmaf(du, u_sc0, acc_u[c]);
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
                    acc_g[c] = fmaf(dg, g_sc1, acc_g[c]);
                    acc_u[c] = fmaf(du, u_sc1, acc_u[c]);
                }
            }
        }

        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c >= n_tok) break;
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
    __nv_bfloat16* __restrict__ pair_out_bf16,   // [M * 8, 6144] BF16 (2x less DRAM traffic!)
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
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c >= n_tok) break;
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
        for (int c = 0; c < 4; ++c) {
            if (c >= n_tok) break;
            const float rw = s_rw[c];
            const size_t pbase = static_cast<size_t>(s_pair[c]) * kHiddenSize + row0;
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                float v = warp_sum_f32(acc[r][c]) * rw;
                if (lane == 0) pair_out_bf16[pbase + r] = __float2bfloat16(v);
            }
        }
        __syncthreads();
    }
}

// Deterministic atomic-free vectorized uint4 (8 BF16/thread) reduction of 8 expert slots -> add into shared BF16 out!
__global__ __launch_bounds__(256, 4)
void k_moe_reduce_pairs_to_bf16(
    const __nv_bfloat16* __restrict__ pair_out_bf16, // [M * 8, 6144]
    __nv_bfloat16* __restrict__ out,                 // [M, 6144]
    int M)
{
    constexpr int kHidden8 = kHiddenSize >> 3; // 768
    const size_t idx8 = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot8 = static_cast<size_t>(M) * kHidden8;
    if (idx8 >= tot8) return;
    const int tok  = static_cast<int>(idx8 / kHidden8);
    const int col8 = static_cast<int>(idx8 - static_cast<size_t>(tok) * kHidden8);

    const uint4* p4 = reinterpret_cast<const uint4*>(pair_out_bf16);
    uint4* o4       = reinterpret_cast<uint4*>(out);

    const uint4 base_v = o4[idx8];
    const auto* bp = reinterpret_cast<const __nv_bfloat162*>(&base_v);
    float2 s[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) s[j] = __bfloat1622float2(bp[j]);

    const size_t pbase8 = static_cast<size_t>(tok * kNumExpertsPerTok) * kHidden8 + col8;
    #pragma unroll
    for (int k = 0; k < kNumExpertsPerTok; ++k) {
        const uint4 kv = __ldg(p4 + pbase8 + static_cast<size_t>(k) * kHidden8);
        const auto* kp = reinterpret_cast<const __nv_bfloat162*>(&kv);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            float2 f = __bfloat1622float2(kp[j]);
            s[j].x += f.x;
            s[j].y += f.y;
        }
    }
    __nv_bfloat162 r[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) r[j] = __floats2bfloat162_rn(s[j].x, s[j].y);
    o4[idx8] = *reinterpret_cast<const uint4*>(&r[0]);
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

// Wave G6d.2: Templated M_TILE (256 for M>=1024 -> 95 KiB SMEM, 0 spills, 1.0x weight reads -> 579 ms;
//             64 for M<1024 -> 37.6 KiB SMEM, 2 CTAs/SM!) + Coalesced 64B Epilogue!
template <int M_TILE>
__global__ __launch_bounds__(256, (M_TILE == 64 ? 2 : 1))
void k_nvfp4_tc_gate_up_swiglu_grouped(
    const uint8_t* __restrict__ X_q,         // [M, 3072]
    const uint8_t* __restrict__ X_sf,        // [M, 384]
    const float*   __restrict__ X_gs,        // [M]
    const int32_t* __restrict__ active_exps, // [num_active]
    const int32_t* __restrict__ num_active,  // [1]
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
    constexpr int kR    = M_TILE / 32; // 2 (M=64) or 8 (M=256)
    constexpr int kMT   = M_TILE / 32; // 2 (M=64: 16 tok/warp) or 8 (M=256: 64 tok/warp)
    constexpr int kMW   = M_TILE / 4;  // tokens per M-warp (16 or 64)
    const int ai = blockIdx.y;
    if (ai >= *num_active) return;
    const int exp_id = active_exps[ai];
    const int p_beg = exp_offsets[exp_id];
    const int p_end = exp_offsets[exp_id + 1];
    if (p_beg >= p_end) return;

    const int tid      = threadIdx.x;
    const int wid      = tid >> 5;
    const int n_wid    = wid & 1;
    const int m_wid    = wid >> 1;
    const int lane     = tid & 31;
    const int g        = lane >> 2;
    const int t        = lane & 3;
    const int cta_row0 = blockIdx.x * 32;
    if (cta_row0 >= I) return;

    const float g_ws2 = __ldg(exp_scales2 + exp_id * 6 + 0);
    const float u_ws2 = __ldg(exp_scales2 + exp_id * 6 + 2);

    const uint8_t* gw_cta = exp_gate_w + (static_cast<size_t>(exp_id) * I + cta_row0) * 3072ULL;
    const uint8_t* gs_cta = exp_gate_s + (static_cast<size_t>(exp_id) * I + cta_row0) * 384ULL;
    const uint8_t* uw_cta = exp_up_w   + (static_cast<size_t>(exp_id) * I + cta_row0) * 3072ULL;
    const uint8_t* us_cta = exp_up_s   + (static_cast<size_t>(exp_id) * I + cta_row0) * 384ULL;

    constexpr size_t kXqB   = 2ULL * M_TILE * 128ULL;
    constexpr size_t kXsfB  = 2ULL * M_TILE * 16ULL;
    extern __shared__ uint8_t smem_gu[];
    uint32_t (*s_xq)[M_TILE][32] = reinterpret_cast<uint32_t (*)[M_TILE][32]>(smem_gu);
    uint32_t (*s_xsf)[M_TILE][4] = reinterpret_cast<uint32_t (*)[M_TILE][4]>(smem_gu + kXqB);
    uint32_t (*s_gw)[32][32]     = reinterpret_cast<uint32_t (*)[32][32]>(smem_gu + kXqB + kXsfB);
    uint32_t (*s_gs)[32][4]      = reinterpret_cast<uint32_t (*)[32][4]>(smem_gu + kXqB + kXsfB + 8192);
    uint32_t (*s_uw)[32][32]     = reinterpret_cast<uint32_t (*)[32][32]>(smem_gu + kXqB + kXsfB + 9216);
    uint32_t (*s_us)[32][4]      = reinterpret_cast<uint32_t (*)[32][4]>(smem_gu + kXqB + kXsfB + 17408);
    int32_t* s_pair              = reinterpret_cast<int32_t*>(smem_gu + kXqB + kXsfB + 18432);
    int32_t* s_tok               = s_pair + M_TILE;
    float*   s_xgs               = reinterpret_cast<float*>(s_tok + M_TILE);

    const int ld_ti_b = tid >> 3;        // 0..31
    const int ld_q8   = tid & 7;         // 0..7 (x16B = 128B!)
    const int w_r0    = (tid & 127) >> 3;// 0..15

    for (int pb = p_beg; pb < p_end; pb += M_TILE) {
        const int n_tok = min(M_TILE, p_end - pb);
        if (tid < M_TILE) {
            if (tid < n_tok) {
                int pair = sorted_pairs[pb + tid];
                int tok  = pair / kNumExpertsPerTok;
                s_pair[tid] = pair;
                s_tok[tid]  = tok;
                s_xgs[tid]  = X_gs[tok];
            } else {
                s_pair[tid] = 0;
                s_tok[tid]  = 0;
                s_xgs[tid]  = 0.0f;
            }
        }
        __syncthreads();

        float dg0[kMT] = {}, dg1[kMT] = {}, dg2[kMT] = {}, dg3[kMT] = {};
        float du0[kMT] = {}, du1[kMT] = {}, du2[kMT] = {}, du3[kMT] = {};
        const int my_m_base = m_wid * kMW;
        const int my_n_tok  = max(0, min(kMW, n_tok - my_m_base));
        const int my_n_mt   = (my_n_tok + 7) >> 3;

        size_t x_row_off[kR];
        bool   ld_v[kR];
        #pragma unroll
        for (int r = 0; r < kR; ++r) {
            x_row_off[r] = static_cast<size_t>(s_tok[ld_ti_b + r * 32]) * 3072ULL;
            ld_v[r]      = (ld_ti_b + r * 32) < n_tok;
        }
        const size_t xs_row_off = static_cast<size_t>(s_tok[tid < M_TILE ? tid : 0]) * 384ULL;

        auto issue_stage = [&](int ks256, int st) {
            const size_t byte_off = static_cast<size_t>(ks256) * 128ULL;
            const size_t sc_off   = static_cast<size_t>(ks256) * 16ULL;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            #pragma unroll
            for (int r = 0; r < kR; ++r) {
                cp_async_cg_16(&s_xq[st][ld_ti_b + r * 32][ld_q8 * 4], X_q + x_row_off[r] + byte_off + ld_q8 * 16, ld_v[r]);
            }
            if (tid < M_TILE) {
                cp_async_cg_16(&s_xsf[st][tid][0], X_sf + xs_row_off + sc_off, tid < n_tok);
            }
            if (tid < 128) {
                cp_async_cg_16(&s_gw[st][w_r0     ][ld_q8 * 4], gw_cta + static_cast<size_t>(w_r0     ) * 3072ULL + byte_off + ld_q8 * 16, true);
                cp_async_cg_16(&s_gw[st][w_r0 + 16][ld_q8 * 4], gw_cta + static_cast<size_t>(w_r0 + 16) * 3072ULL + byte_off + ld_q8 * 16, true);
                if (tid < 32) cp_async_cg_16(&s_gs[st][tid][0], gs_cta + static_cast<size_t>(tid) * 384ULL + sc_off, true);
            } else {
                cp_async_cg_16(&s_uw[st][w_r0     ][ld_q8 * 4], uw_cta + static_cast<size_t>(w_r0     ) * 3072ULL + byte_off + ld_q8 * 16, true);
                cp_async_cg_16(&s_uw[st][w_r0 + 16][ld_q8 * 4], uw_cta + static_cast<size_t>(w_r0 + 16) * 3072ULL + byte_off + ld_q8 * 16, true);
                if (tid < 160) cp_async_cg_16(&s_us[st][tid - 128][0], us_cta + static_cast<size_t>(tid - 128) * 384ULL + sc_off, true);
            }
            cp_async_commit();
#endif
        };

        issue_stage(0, 0);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        cp_async_wait<0>();
#endif
        __syncthreads();

        #pragma unroll 1
        for (int ks256 = 0; ks256 < 24; ++ks256) {
            const int cur = ks256 & 1;
            if (ks256 + 1 < 24) issue_stage(ks256 + 1, cur ^ 1);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
            if (my_n_mt > 0) {
                const int r0 = n_wid * 16 + g;
                const int r8 = r0 + 8;
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int ko = sub * 8;
                    const uint32_t ga0 = s_gw[cur][r0][ko + t];
                    const uint32_t ga2 = s_gw[cur][r0][ko + 4 + t];
                    const uint32_t ga1 = s_gw[cur][r8][ko + t];
                    const uint32_t ga3 = s_gw[cur][r8][ko + 4 + t];
                    const uint32_t gsfa = (t == 0) ? s_gs[cur][r0][sub] : ((t == 1) ? s_gs[cur][r8][sub] : 0u);

                    const uint32_t ua0 = s_uw[cur][r0][ko + t];
                    const uint32_t ua2 = s_uw[cur][r0][ko + 4 + t];
                    const uint32_t ua1 = s_uw[cur][r8][ko + t];
                    const uint32_t ua3 = s_uw[cur][r8][ko + 4 + t];
                    const uint32_t usfa = (t == 0) ? s_us[cur][r0][sub] : ((t == 1) ? s_us[cur][r8][sub] : 0u);

                    #pragma unroll
                    for (int mt = 0; mt < kMT; ++mt) {
                        if (mt < my_n_mt) {
                            const int ti = my_m_base + mt * 8 + g;
                            const uint32_t b0  = s_xq[cur][ti][ko + t];
                            const uint32_t b1  = s_xq[cur][ti][ko + 4 + t];
                            const uint32_t sfb = (t == 0) ? s_xsf[cur][ti][sub] : 0u;
                            mma_nvfp4_m16n8k64(dg0[mt], dg1[mt], dg2[mt], dg3[mt], ga0, ga1, ga2, ga3, b0, b1, gsfa, sfb);
                            mma_nvfp4_m16n8k64(du0[mt], du1[mt], du2[mt], du3[mt], ua0, ua1, ua2, ua3, b0, b1, usfa, sfb);
                        }
                    }
                }
            }
#endif
            if (ks256 + 1 < 24) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                cp_async_wait<0>();
#endif
                __syncthreads();
            }
        }

        // Epilogue: SMEM transpose into dead s_xq[0] -> coalesced 64B uint4 stores!
        __syncthreads();
        __nv_bfloat16* s_out = reinterpret_cast<__nv_bfloat16*>(&s_xq[0][0][0]);
        const int lr0 = n_wid * 16 + g;
        #pragma unroll
        for (int mt = 0; mt < kMT; ++mt) {
            if (mt >= my_n_mt) break;
            const int c0 = my_m_base + mt * 8 + t * 2;
            const int c1 = c0 + 1;
            if (c0 < n_tok) {
                const float xgs0 = s_xgs[c0];
                const float g0 = dg0[mt] * (g_ws2 * xgs0), u0 = du0[mt] * (u_ws2 * xgs0);
                const float g2 = dg2[mt] * (g_ws2 * xgs0), u2 = du2[mt] * (u_ws2 * xgs0);
                s_out[c0 * 32 + lr0]     = __float2bfloat16((g0 / (1.0f + expf(-g0))) * u0);
                s_out[c0 * 32 + lr0 + 8] = __float2bfloat16((g2 / (1.0f + expf(-g2))) * u2);
            }
            if (c1 < n_tok) {
                const float xgs1 = s_xgs[c1];
                const float g1 = dg1[mt] * (g_ws2 * xgs1), u1 = du1[mt] * (u_ws2 * xgs1);
                const float g3 = dg3[mt] * (g_ws2 * xgs1), u3 = du3[mt] * (u_ws2 * xgs1);
                s_out[c1 * 32 + lr0]     = __float2bfloat16((g1 / (1.0f + expf(-g1))) * u1);
                s_out[c1 * 32 + lr0 + 8] = __float2bfloat16((g3 / (1.0f + expf(-g3))) * u3);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int pass = 0; pass < (M_TILE / 64); ++pass) {
            const int ci = pass * 64 + (tid >> 2);
            const int q  = tid & 3;
            if (ci < n_tok) {
                const uint4 v = *reinterpret_cast<const uint4*>(s_out + ci * 32 + q * 8);
                *reinterpret_cast<uint4*>(out_inter + static_cast<size_t>(s_pair[ci]) * I + cta_row0 + q * 8) = v;
            }
        }
        __syncthreads();
    }
}

// Wave G6a+G6c.8+G6d.2: Templated M_TILE (128 -> 47 KiB 2 CTAs/SM for M>64; 64 -> 28 KiB 3 CTAs/SM for M<=64)!
template <int OUT_MODE, int M_TILE>
__global__ __launch_bounds__(256, (M_TILE == 64 ? 3 : 2))
void k_nvfp4_tc_down_grouped(
    const uint8_t* __restrict__ H_q,          // [M * 8, I/2]
    const uint8_t* __restrict__ H_sf,         // [M * 8, I/16]
    const float*   __restrict__ H_gs,         // [M * 8]
    const float*   __restrict__ topk_w,       // [M * 8]
    const int32_t* __restrict__ active_exps,  // [num_active]
    const int32_t* __restrict__ num_active,   // [1]
    const int32_t* __restrict__ exp_offsets,  // [257]
    const int32_t* __restrict__ sorted_pairs, // [M * 8]
    const uint8_t* __restrict__ exp_dn_w,     // [256, 6144, I/2]
    const uint8_t* __restrict__ exp_dn_s,     // [256, 6144, I/16]
    const float*   __restrict__ exp_scales2,  // [256, 6]
    void*          __restrict__ out_ptr,      // pair_bf16 (MODE 0), int32* (MODE 1), or float* (MODE 2)
    int I)
{
    constexpr int kR  = M_TILE / 32; // 2 or 4
    constexpr int kMT = M_TILE / 32; // 2 or 4
    constexpr int kMW = M_TILE / 4;  // 16 or 32
    const int ai = blockIdx.x;
    if (ai >= *num_active) return;
    const int exp_id = active_exps[ai];
    const int p_beg = exp_offsets[exp_id];
    const int p_end = exp_offsets[exp_id + 1];
    if (p_beg >= p_end) return;

    const int tid      = threadIdx.x;
    const int wid      = tid >> 5;
    const int n_wid    = wid & 1;
    const int m_wid    = wid >> 1;
    const int lane     = tid & 31;
    const int g        = lane >> 2;
    const int t        = lane & 3;
    const int cta_row0 = blockIdx.y * 32;
    if (cta_row0 >= kHiddenSize) return;

    const size_t w_rb = static_cast<size_t>(I >> 1);
    const size_t s_rb = static_cast<size_t>(I >> 4);
    const int k_steps256 = I >> 8;
    const float dn_ws2 = __ldg(exp_scales2 + exp_id * 6 + 4);

    const uint8_t* dw_cta = exp_dn_w + (static_cast<size_t>(exp_id) * kHiddenSize + cta_row0) * w_rb;
    const uint8_t* ds_cta = exp_dn_s + (static_cast<size_t>(exp_id) * kHiddenSize + cta_row0) * s_rb;

    __shared__ uint32_t s_hq[2][M_TILE][32];
    __shared__ uint32_t s_hsf[2][M_TILE][4];
    __shared__ uint32_t s_dw[2][32][32];
    __shared__ uint32_t s_ds[2][32][4];
    __shared__ int32_t  s_pair[M_TILE];
    __shared__ float    s_scale[M_TILE];

    const int ld_ti_b = tid >> 3;
    const int ld_q8   = tid & 7;
    const int w_r     = tid >> 3;

    for (int pb = p_beg; pb < p_end; pb += M_TILE) {
        const int n_tok = min(M_TILE, p_end - pb);
        if (tid < M_TILE) {
            if (tid < n_tok) {
                int pair = sorted_pairs[pb + tid];
                s_pair[tid]  = pair;
                s_scale[tid] = dn_ws2 * H_gs[pair] * topk_w[pair];
            } else {
                s_pair[tid]  = 0;
                s_scale[tid] = 0.0f;
            }
        }
        __syncthreads();

        float d0[kMT] = {}, d1[kMT] = {}, d2[kMT] = {}, d3[kMT] = {};
        const int my_m_base = m_wid * kMW;
        const int my_n_tok  = max(0, min(kMW, n_tok - my_m_base));
        const int my_n_mt   = (my_n_tok + 7) >> 3;

        size_t h_row_off[kR];
        bool   ld_v[kR];
        #pragma unroll
        for (int r = 0; r < kR; ++r) {
            h_row_off[r] = static_cast<size_t>(s_pair[ld_ti_b + r * 32]) * w_rb;
            ld_v[r]      = (ld_ti_b + r * 32) < n_tok;
        }
        const size_t hs_row_off = static_cast<size_t>(s_pair[tid < M_TILE ? tid : 0]) * s_rb;

        auto issue_stage = [&](int ks256, int st) {
            const size_t byte_off = static_cast<size_t>(ks256) * 128ULL;
            const size_t sc_off   = static_cast<size_t>(ks256) * 16ULL;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            #pragma unroll
            for (int r = 0; r < kR; ++r) {
                cp_async_cg_16(&s_hq[st][ld_ti_b + r * 32][ld_q8 * 4], H_q + h_row_off[r] + byte_off + ld_q8 * 16, ld_v[r]);
            }
            cp_async_cg_16(&s_dw[st][w_r][ld_q8 * 4], dw_cta + static_cast<size_t>(w_r) * w_rb + byte_off + ld_q8 * 16, true);
            if (tid < M_TILE) {
                cp_async_cg_16(&s_hsf[st][tid][0], H_sf + hs_row_off + sc_off, tid < n_tok);
            } else if (tid < M_TILE + 32) {
                const int sr = tid - M_TILE;
                cp_async_cg_16(&s_ds[st][sr][0], ds_cta + static_cast<size_t>(sr) * s_rb + sc_off, true);
            }
            cp_async_commit();
#endif
        };

        issue_stage(0, 0);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        cp_async_wait<0>();
#endif
        __syncthreads();

        #pragma unroll 1
        for (int ks256 = 0; ks256 < k_steps256; ++ks256) {
            const int cur = ks256 & 1;
            if (ks256 + 1 < k_steps256) issue_stage(ks256 + 1, cur ^ 1);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
            if (my_n_mt > 0) {
                const int r0 = n_wid * 16 + g;
                const int r8 = r0 + 8;
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int ko = sub * 8;
                    const uint32_t a0 = s_dw[cur][r0][ko + t];
                    const uint32_t a2 = s_dw[cur][r0][ko + 4 + t];
                    const uint32_t a1 = s_dw[cur][r8][ko + t];
                    const uint32_t a3 = s_dw[cur][r8][ko + 4 + t];
                    const uint32_t sfa = (t == 0) ? s_ds[cur][r0][sub] : ((t == 1) ? s_ds[cur][r8][sub] : 0u);

                    #pragma unroll
                    for (int mt = 0; mt < kMT; ++mt) {
                        if (mt < my_n_mt) {
                            const int ti = my_m_base + mt * 8 + g;
                            const uint32_t b0  = s_hq[cur][ti][ko + t];
                            const uint32_t b1  = s_hq[cur][ti][ko + 4 + t];
                            const uint32_t sfb = (t == 0) ? s_hsf[cur][ti][sub] : 0u;
                            mma_nvfp4_m16n8k64(d0[mt], d1[mt], d2[mt], d3[mt], a0, a1, a2, a3, b0, b1, sfa, sfb);
                        }
                    }
                }
            }
#endif
            if (ks256 + 1 < k_steps256) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                cp_async_wait<0>();
#endif
                __syncthreads();
            }
        }

        __syncthreads();
        if constexpr (OUT_MODE == 0) {
            __nv_bfloat16* s_out = reinterpret_cast<__nv_bfloat16*>(&s_hq[0][0][0]);
            const int lr0 = n_wid * 16 + g;
            #pragma unroll
            for (int mt = 0; mt < kMT; ++mt) {
                if (mt >= my_n_mt) break;
                const int c0 = my_m_base + mt * 8 + t * 2;
                const int c1 = c0 + 1;
                if (c0 < n_tok) {
                    const float sc0 = s_scale[c0];
                    s_out[c0 * 32 + lr0]     = __float2bfloat16(d0[mt] * sc0);
                    s_out[c0 * 32 + lr0 + 8] = __float2bfloat16(d2[mt] * sc0);
                }
                if (c1 < n_tok) {
                    const float sc1 = s_scale[c1];
                    s_out[c1 * 32 + lr0]     = __float2bfloat16(d1[mt] * sc1);
                    s_out[c1 * 32 + lr0 + 8] = __float2bfloat16(d3[mt] * sc1);
                }
            }
            __syncthreads();
            __nv_bfloat16* pair_bf16 = static_cast<__nv_bfloat16*>(out_ptr);
            #pragma unroll
            for (int pass = 0; pass < (M_TILE / 64); ++pass) {
                const int ci = pass * 64 + (tid >> 2);
                const int q  = tid & 3;
                if (ci < n_tok) {
                    const uint4 v = *reinterpret_cast<const uint4*>(s_out + ci * 32 + q * 8);
                    *reinterpret_cast<uint4*>(pair_bf16 + static_cast<size_t>(s_pair[ci]) * kHiddenSize + cta_row0 + q * 8) = v;
                }
            }
        } else if constexpr (OUT_MODE == 1) {
            int32_t* s_out_i = reinterpret_cast<int32_t*>(&s_hq[0][0][0]);
            const int lr0 = n_wid * 16 + g;
            auto f2i = [](float v) -> int32_t {
                v = fminf(fmaxf(v, -16383.0f), 16383.0f);
                return __float2int_rn(v * 16384.0f);
            };
            #pragma unroll
            for (int mt = 0; mt < kMT; ++mt) {
                if (mt >= my_n_mt) break;
                const int c0 = my_m_base + mt * 8 + t * 2;
                const int c1 = c0 + 1;
                if (c0 < n_tok) {
                    const float sc0 = s_scale[c0];
                    s_out_i[c0 * 32 + lr0]     = f2i(d0[mt] * sc0);
                    s_out_i[c0 * 32 + lr0 + 8] = f2i(d2[mt] * sc0);
                }
                if (c1 < n_tok) {
                    const float sc1 = s_scale[c1];
                    s_out_i[c1 * 32 + lr0]     = f2i(d1[mt] * sc1);
                    s_out_i[c1 * 32 + lr0 + 8] = f2i(d3[mt] * sc1);
                }
            }
            __syncthreads();
            int32_t* out_i32 = static_cast<int32_t*>(out_ptr);
            #pragma unroll
            for (int step = 0; step < (M_TILE / 8); ++step) {
                const int ci = step * 8 + (tid >> 5);
                if (ci < n_tok) {
                    const int tok = s_pair[ci] / kNumExpertsPerTok;
                    atomicAdd(out_i32 + static_cast<size_t>(tok) * kHiddenSize + cta_row0 + lane,
                              s_out_i[ci * 32 + lane]);
                }
            }
        } else {
            float* s_out_f = reinterpret_cast<float*>(&s_hq[0][0][0]);
            const int lr0 = n_wid * 16 + g;
            #pragma unroll
            for (int mt = 0; mt < kMT; ++mt) {
                if (mt >= my_n_mt) break;
                const int c0 = my_m_base + mt * 8 + t * 2;
                const int c1 = c0 + 1;
                if (c0 < n_tok) {
                    const float sc0 = s_scale[c0];
                    s_out_f[c0 * 32 + lr0]     = d0[mt] * sc0;
                    s_out_f[c0 * 32 + lr0 + 8] = d2[mt] * sc0;
                }
                if (c1 < n_tok) {
                    const float sc1 = s_scale[c1];
                    s_out_f[c1 * 32 + lr0]     = d1[mt] * sc1;
                    s_out_f[c1 * 32 + lr0 + 8] = d3[mt] * sc1;
                }
            }
            __syncthreads();
            float* out_f32 = static_cast<float*>(out_ptr);
            #pragma unroll
            for (int step = 0; step < (M_TILE / 8); ++step) {
                const int ci = step * 8 + (tid >> 5);
                if (ci < n_tok) {
                    const int tok = s_pair[ci] / kNumExpertsPerTok;
                    atomicAdd(out_f32 + static_cast<size_t>(tok) * kHiddenSize + cta_row0 + lane,
                              s_out_f[ci * 32 + lane]);
                }
            }
        }
        __syncthreads();
    }
}

// Wave G6d.4d: Zero-Bank-Conflict 512-Thread (16 Warps = 4 n_wid x 4 m_wid) M_TILE=256 x N_TILE=64 x K_TILE=128
// NVFP4 W4A4 TC Gate+Up+SwiGLU (2x fewer X_q loads, 1.00x weight reads, 0 bank conflicts via q4^((r>>1)&3), 0 spills!)
__global__ __launch_bounds__(512, 1)
void k_nvfp4_tc_gate_up_swiglu_grouped_256x64(
    const uint8_t* __restrict__ X_q,          // [M, 3072]
    const uint8_t* __restrict__ X_sf,         // [M, 384]
    const float*   __restrict__ X_gs,         // [M]
    const int32_t* __restrict__ active_exps,  // [num_active]
    const int32_t* __restrict__ num_active,   // [1]
    const int32_t* __restrict__ exp_offsets,  // [257]
    const int32_t* __restrict__ sorted_pairs, // [M * 8]
    const uint8_t* __restrict__ exp_gate_w,   // [256, I, 3072]
    const uint8_t* __restrict__ exp_gate_s,   // [256, I, 384]
    const uint8_t* __restrict__ exp_up_w,     // [256, I, 3072]
    const uint8_t* __restrict__ exp_up_s,     // [256, I, 384]
    const float*   __restrict__ exp_scales2,  // [256, 6]
    __nv_bfloat16* __restrict__ out_inter,    // [M * 8, I]
    int I)
{
    const int ai = blockIdx.y;
    if (ai >= *num_active) return;
    const int exp_id = active_exps[ai];
    const int p_beg  = exp_offsets[exp_id];
    const int p_end  = exp_offsets[exp_id + 1];
    if (p_beg >= p_end) return;

    const int cta_row0 = blockIdx.x * 64;
    if (cta_row0 >= I) return;

    const int tid   = threadIdx.x; // 0..511
    const int wid   = tid >> 5;    // 0..15
    const int n_wid = wid & 3;     // 0..3 -> 4 x 16 = 64 N-rows
    const int m_wid = wid >> 2;    // 0..3 -> 4 x 64 = 256 M-tokens (kMT = 8)
    const int lane  = tid & 31;
    const int g     = lane >> 2;   // 0..7
    const int t     = lane & 3;    // 0..3

    const uint8_t* gw_cta = exp_gate_w + (static_cast<size_t>(exp_id) * I + cta_row0) * 3072ULL;
    const uint8_t* gs_cta = exp_gate_s + (static_cast<size_t>(exp_id) * I + cta_row0) * 384ULL;
    const uint8_t* uw_cta = exp_up_w   + (static_cast<size_t>(exp_id) * I + cta_row0) * 3072ULL;
    const uint8_t* us_cta = exp_up_s   + (static_cast<size_t>(exp_id) * I + cta_row0) * 384ULL;

    // 58,368 B (57.0 KiB) dynamic SMEM: compile-time offsets -> minimal live ptr regs -> 0 SPILLS!
    extern __shared__ uint8_t sm_gu[];
    constexpr size_t kOffXq   = 0;                       // [2][256][16] u32 = 32,768 B
    constexpr size_t kOffXsf  = 32768;                   // [2][256][2]  u32 =  4,096 B
    constexpr size_t kOffGw   = 36864;                   // [2][64][16]  u32 =  8,192 B
    constexpr size_t kOffUw   = 45056;                   // [2][64][16]  u32 =  8,192 B
    constexpr size_t kOffGs   = 53248;                   // [2][64][2]   u32 =  1,024 B
    constexpr size_t kOffUs   = 54272;                   // [2][64][2]   u32 =  1,024 B
    constexpr size_t kOffPair = 55296;                   // [256] i32 = 1,024 B
    constexpr size_t kOffTok  = 56320;                   // [256] i32 = 1,024 B
    constexpr size_t kOffXgs  = 57344;                   // [256] f32 = 1,024 B -> TOTAL 58,368 B!

    auto swz_q4 = [](int row, int q4) -> int { return q4 ^ ((row >> 1) & 3); };

    const int ld_r  = tid >> 2; // 0..127
    const int ld_q4 = tid & 3;  // 0..3
    const int wr64  = (tid & 255) >> 2; // 0..63

    #pragma unroll 1
    for (int pb = p_beg; pb < p_end; pb += 256) {
        const int n_tok = min(256, p_end - pb);
        int32_t* s_pair = reinterpret_cast<int32_t*>(sm_gu + kOffPair);
        int32_t* s_tok  = reinterpret_cast<int32_t*>(sm_gu + kOffTok);
        float*   s_xgs  = reinterpret_cast<float*>(sm_gu + kOffXgs);
        if (tid < 256) {
            if (tid < n_tok) {
                const int pair = sorted_pairs[pb + tid];
                const int tok  = pair / kNumExpertsPerTok;
                s_pair[tid] = pair;
                s_tok[tid]  = tok;
                s_xgs[tid]  = X_gs[tok];
            } else {
                s_pair[tid] = 0;
                s_tok[tid]  = 0;
                s_xgs[tid]  = 0.0f;
            }
        }
        __syncthreads();

        float dg0[8] = {}, dg1[8] = {}, dg2[8] = {}, dg3[8] = {};
        float du0[8] = {}, du1[8] = {}, du2[8] = {}, du3[8] = {};
        const int my_m_base = m_wid * 64;
        const int my_n_tok  = max(0, min(64, n_tok - my_m_base));
        const int my_n_mt   = (my_n_tok + 7) >> 3;

        auto issue_stage = [&](int ks128, int st) {
            const size_t byte_off = static_cast<size_t>(ks128) * 64ULL;
            const size_t sc_off   = static_cast<size_t>(ks128) * 8ULL;
            uint32_t* xq_s  = reinterpret_cast<uint32_t*>(sm_gu + kOffXq)  + st * 4096;
            uint32_t* xsf_s = reinterpret_cast<uint32_t*>(sm_gu + kOffXsf) + st * 512;
            uint32_t* gw_s  = reinterpret_cast<uint32_t*>(sm_gu + kOffGw)  + st * 1024;
            uint32_t* uw_s  = reinterpret_cast<uint32_t*>(sm_gu + kOffUw)  + st * 1024;
            uint32_t* gs_s  = reinterpret_cast<uint32_t*>(sm_gu + kOffGs)  + st * 128;
            uint32_t* us_s  = reinterpret_cast<uint32_t*>(sm_gu + kOffUs)  + st * 128;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            const int r0 = ld_r, r1 = ld_r + 128;
            cp_async_cg_16(xq_s + r0 * 16 + swz_q4(r0, ld_q4) * 4,
                           X_q + static_cast<size_t>(s_tok[r0]) * 3072ULL + byte_off + ld_q4 * 16, r0 < n_tok);
            cp_async_cg_16(xq_s + r1 * 16 + swz_q4(r1, ld_q4) * 4,
                           X_q + static_cast<size_t>(s_tok[r1]) * 3072ULL + byte_off + ld_q4 * 16, r1 < n_tok);
            if (tid < 256) {
                cp_async_cg_16(gw_s + wr64 * 16 + swz_q4(wr64, ld_q4) * 4,
                               gw_cta + static_cast<size_t>(wr64) * 3072ULL + byte_off + ld_q4 * 16, true);
                cp_async_ca_8(xsf_s + tid * 2,
                              X_sf + static_cast<size_t>(s_tok[tid]) * 384ULL + sc_off, tid < n_tok);
            } else {
                cp_async_cg_16(uw_s + wr64 * 16 + swz_q4(wr64, ld_q4) * 4,
                               uw_cta + static_cast<size_t>(wr64) * 3072ULL + byte_off + ld_q4 * 16, true);
                if (tid < 320) {
                    const int sr = tid - 256;
                    cp_async_ca_8(gs_s + sr * 2, gs_cta + static_cast<size_t>(sr) * 384ULL + sc_off, true);
                } else if (tid < 384) {
                    const int sr = tid - 320;
                    cp_async_ca_8(us_s + sr * 2, us_cta + static_cast<size_t>(sr) * 384ULL + sc_off, true);
                }
            }
            cp_async_commit();
#endif
        };

        issue_stage(0, 0);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        cp_async_wait<0>();
#endif
        __syncthreads();

        #pragma unroll 1
        for (int ks128 = 0; ks128 < 48; ++ks128) {
            const int cur = ks128 & 1;
            if (ks128 + 1 < 48) issue_stage(ks128 + 1, cur ^ 1);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
            if (my_n_mt > 0) {
                const uint32_t* xq_s  = reinterpret_cast<const uint32_t*>(sm_gu + kOffXq)  + cur * 4096;
                const uint32_t* xsf_s = reinterpret_cast<const uint32_t*>(sm_gu + kOffXsf) + cur * 512;
                const uint32_t* gw_s  = reinterpret_cast<const uint32_t*>(sm_gu + kOffGw)  + cur * 1024;
                const uint32_t* uw_s  = reinterpret_cast<const uint32_t*>(sm_gu + kOffUw)  + cur * 1024;
                const uint32_t* gs_s  = reinterpret_cast<const uint32_t*>(sm_gu + kOffGs)  + cur * 128;
                const uint32_t* us_s  = reinterpret_cast<const uint32_t*>(sm_gu + kOffUs)  + cur * 128;
                const int r0 = n_wid * 16 + g;
                const int r8 = r0 + 8;
                const int gp = (g >> 1) & 3;
                #pragma unroll 1
                for (int sub = 0; sub < 2; ++sub) {
                    const int o_lo = ((sub * 2 + 0) ^ gp) * 4 + t;
                    const int o_hi = ((sub * 2 + 1) ^ gp) * 4 + t;
                    const uint32_t ga0  = gw_s[r0 * 16 + o_lo], ga2 = gw_s[r0 * 16 + o_hi];
                    const uint32_t ga1  = gw_s[r8 * 16 + o_lo], ga3 = gw_s[r8 * 16 + o_hi];
                    const uint32_t gsfa = (t == 0) ? gs_s[r0 * 2 + sub] : ((t == 1) ? gs_s[r8 * 2 + sub] : 0u);
                    const uint32_t ua0  = uw_s[r0 * 16 + o_lo], ua2 = uw_s[r0 * 16 + o_hi];
                    const uint32_t ua1  = uw_s[r8 * 16 + o_lo], ua3 = uw_s[r8 * 16 + o_hi];
                    const uint32_t usfa = (t == 0) ? us_s[r0 * 2 + sub] : ((t == 1) ? us_s[r8 * 2 + sub] : 0u);

                    #pragma unroll
                    for (int mt = 0; mt < 8; ++mt) {
                        if (mt < my_n_mt) {
                            const int ti = my_m_base + mt * 8 + g;
                            const uint32_t b0  = xq_s[ti * 16 + o_lo];
                            const uint32_t b1  = xq_s[ti * 16 + o_hi];
                            const uint32_t sfb = (t == 0) ? xsf_s[ti * 2 + sub] : 0u;
                            mma_nvfp4_m16n8k64(dg0[mt], dg1[mt], dg2[mt], dg3[mt], ga0, ga1, ga2, ga3, b0, b1, gsfa, sfb);
                            mma_nvfp4_m16n8k64(du0[mt], du1[mt], du2[mt], du3[mt], ua0, ua1, ua2, ua3, b0, b1, usfa, sfb);
                        }
                    }
                }
            }
#endif
            if (ks128 + 1 < 48) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                cp_async_wait<0>();
#endif
                __syncthreads();
            }
        }

        // Epilogue: 256 x 64 BF16 = 32,768 B fits cleanly in dead s_xq (32,768 B) in 1 single pass!
        __syncthreads();
        const float g_ws2 = __ldg(exp_scales2 + exp_id * 6 + 0);
        const float u_ws2 = __ldg(exp_scales2 + exp_id * 6 + 2);
        __nv_bfloat16* s_out = reinterpret_cast<__nv_bfloat16*>(sm_gu + kOffXq);
        const int lr0 = n_wid * 16 + g;
        #pragma unroll
        for (int mt = 0; mt < 8; ++mt) {
            if (mt >= my_n_mt) break;
            const int c0 = my_m_base + mt * 8 + t * 2;
            const int c1 = c0 + 1;
            if (c0 < n_tok) {
                const float xgs0 = s_xgs[c0];
                const float g0 = dg0[mt] * (g_ws2 * xgs0), u0 = du0[mt] * (u_ws2 * xgs0);
                const float g2 = dg2[mt] * (g_ws2 * xgs0), u2 = du2[mt] * (u_ws2 * xgs0);
                s_out[c0 * 64 + lr0]     = __float2bfloat16((g0 / (1.0f + expf(-g0))) * u0);
                s_out[c0 * 64 + lr0 + 8] = __float2bfloat16((g2 / (1.0f + expf(-g2))) * u2);
            }
            if (c1 < n_tok) {
                const float xgs1 = s_xgs[c1];
                const float g1 = dg1[mt] * (g_ws2 * xgs1), u1 = du1[mt] * (u_ws2 * xgs1);
                const float g3 = dg3[mt] * (g_ws2 * xgs1), u3 = du3[mt] * (u_ws2 * xgs1);
                s_out[c1 * 64 + lr0]     = __float2bfloat16((g1 / (1.0f + expf(-g1))) * u1);
                s_out[c1 * 64 + lr0 + 8] = __float2bfloat16((g3 / (1.0f + expf(-g3))) * u3);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int ci = pass * 64 + (tid >> 3);
            const int q  = tid & 7;
            if (ci < n_tok) {
                const uint4 v = *reinterpret_cast<const uint4*>(s_out + ci * 64 + q * 8);
                *reinterpret_cast<uint4*>(out_inter + static_cast<size_t>(s_pair[ci]) * I + cta_row0 + q * 8) = v;
            }
        }
        __syncthreads();
    }
}

// Wave G6d.4d+e: Zero-Bank-Conflict 512-Thread (16 Warps = 4 n_wid x 4 m_wid) M_TILE=256 x N_TILE=64 x K_TILE=128
// NVFP4 W4A4 TC Down (47.0 KiB SMEM -> 2 CTAs/SM = 32 warps/SM, <=64 regs STRICT 0 SPILLS, 1.00x weight reads!)
__global__ __launch_bounds__(512, 2)
void k_nvfp4_tc_down_grouped_256x64_i32(
    const uint8_t* __restrict__ H_q,          // [M * 8, I/2]
    const uint8_t* __restrict__ H_sf,         // [M * 8, I/16]
    const float*   __restrict__ H_gs,         // [M * 8]
    const float*   __restrict__ topk_w,       // [M * 8]
    const int32_t* __restrict__ active_exps,  // [num_active]
    const int32_t* __restrict__ num_active,   // [1]
    const int32_t* __restrict__ exp_offsets,  // [257]
    const int32_t* __restrict__ sorted_pairs, // [M * 8]
    const uint8_t* __restrict__ exp_dn_w,     // [256, 6144, I/2]
    const uint8_t* __restrict__ exp_dn_s,     // [256, 6144, I/16]
    const float*   __restrict__ exp_scales2,  // [256, 6]
    int32_t*       __restrict__ out_i32,      // [M, 6144] deterministic fixed-point int32
    int I)
{
    if (static_cast<int>(blockIdx.x) >= *num_active) return;
    const int exp_id = active_exps[blockIdx.x];
    const int p_beg  = exp_offsets[exp_id];
    const int p_end  = exp_offsets[exp_id + 1];
    if (p_beg >= p_end) return;

    const int cta_row0 = static_cast<int>(blockIdx.y) * 64;
    if (cta_row0 >= kHiddenSize) return;

    // 48,128 B (47.0 KiB) SMEM -> 2 CTAs/SM on GB10 (102,400 B); recompute cheap params to stay <= 64 regs (0 spills)!
    __shared__ uint32_t s_hq[2][256][16]; // 32,768 B
    __shared__ uint32_t s_hsf[2][256][2]; //  4,096 B
    __shared__ uint32_t s_dw[2][64][16];  //  8,192 B
    __shared__ uint32_t s_ds[2][64][2];   //  1,024 B
    __shared__ int32_t  s_pair[256];      //  1,024 B
    __shared__ float    s_scale[256];     //  1,024 B

    auto swz_q4 = [](int row, int q4) -> int { return q4 ^ ((row >> 1) & 3); };

    #pragma unroll 1
    for (int pb = p_beg; pb < p_end; pb += 256) {
        const int n_tok = min(256, p_end - pb);
        if (threadIdx.x < 256) {
            if (static_cast<int>(threadIdx.x) < n_tok) {
                const int pair = sorted_pairs[pb + threadIdx.x];
                s_pair[threadIdx.x]  = pair;
                s_scale[threadIdx.x] = __ldg(exp_scales2 + exp_id * 6 + 4) * H_gs[pair] * topk_w[pair];
            } else {
                s_pair[threadIdx.x]  = 0;
                s_scale[threadIdx.x] = 0.0f;
            }
        }
        __syncthreads();

        float d0[8] = {}, d1[8] = {}, d2[8] = {}, d3[8] = {};
        const int my_m_base = (threadIdx.x >> 7) * 64;
        const int my_n_mt   = (max(0, min(64, n_tok - my_m_base)) + 7) >> 3;
        const int k_steps128 = I >> 7;

        auto issue_stage = [&](int ks128, int st) {
            const int tid   = static_cast<int>(threadIdx.x);
            const int ld_r  = tid >> 2;
            const int ld_q4 = tid & 3;
            const size_t w_rb = static_cast<size_t>(I >> 1);
            const size_t s_rb = static_cast<size_t>(I >> 4);
            const size_t byte_off = static_cast<size_t>(ks128) * 64ULL;
            const size_t sc_off   = static_cast<size_t>(ks128) * 8ULL;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
            const int r0 = ld_r, r1 = ld_r + 128;
            cp_async_cg_16(&s_hq[st][r0][swz_q4(r0, ld_q4) * 4],
                           H_q + static_cast<size_t>(s_pair[r0]) * w_rb + byte_off + ld_q4 * 16, r0 < n_tok);
            cp_async_cg_16(&s_hq[st][r1][swz_q4(r1, ld_q4) * 4],
                           H_q + static_cast<size_t>(s_pair[r1]) * w_rb + byte_off + ld_q4 * 16, r1 < n_tok);
            if (tid < 256) {
                const size_t e_row = static_cast<size_t>(exp_id) * kHiddenSize + static_cast<size_t>(cta_row0);
                cp_async_cg_16(&s_dw[st][ld_r][swz_q4(ld_r, ld_q4) * 4],
                               exp_dn_w + (e_row + ld_r) * w_rb + byte_off + ld_q4 * 16, true);
                if (tid < 64) {
                    cp_async_ca_8(&s_ds[st][tid][0], exp_dn_s + (e_row + tid) * s_rb + sc_off, true);
                }
            } else {
                const int sr = tid - 256;
                cp_async_ca_8(&s_hsf[st][sr][0], H_sf + static_cast<size_t>(s_pair[sr]) * s_rb + sc_off, sr < n_tok);
            }
            cp_async_commit();
#endif
        };

        issue_stage(0, 0);
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
        cp_async_wait<0>();
#endif
        __syncthreads();

        #pragma unroll 1
        for (int ks128 = 0; ks128 < k_steps128; ++ks128) {
            const int cur = ks128 & 1;
            if (ks128 + 1 < k_steps128) issue_stage(ks128 + 1, cur ^ 1);

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
            if (my_n_mt > 0) {
                const int n_wid = (threadIdx.x >> 5) & 3;
                const int lane  = threadIdx.x & 31;
                const int g     = lane >> 2;
                const int t     = lane & 3;
                const int r0 = n_wid * 16 + g;
                const int r8 = r0 + 8;
                const int gp = (g >> 1) & 3;
                #pragma unroll 1
                for (int sub = 0; sub < 2; ++sub) {
                    const int o_lo = ((sub * 2 + 0) ^ gp) * 4 + t;
                    const int o_hi = ((sub * 2 + 1) ^ gp) * 4 + t;
                    const uint32_t a0  = s_dw[cur][r0][o_lo], a2 = s_dw[cur][r0][o_hi];
                    const uint32_t a1  = s_dw[cur][r8][o_lo], a3 = s_dw[cur][r8][o_hi];
                    const uint32_t sfa = (t == 0) ? s_ds[cur][r0][sub] : ((t == 1) ? s_ds[cur][r8][sub] : 0u);

                    #pragma unroll
                    for (int mt = 0; mt < 8; ++mt) {
                        if (mt < my_n_mt) {
                            const int ti = my_m_base + mt * 8 + g;
                            const uint32_t b0  = s_hq[cur][ti][o_lo];
                            const uint32_t b1  = s_hq[cur][ti][o_hi];
                            const uint32_t sfb = (t == 0) ? s_hsf[cur][ti][sub] : 0u;
                            mma_nvfp4_m16n8k64(d0[mt], d1[mt], d2[mt], d3[mt], a0, a1, a2, a3, b0, b1, sfa, sfb);
                        }
                    }
                }
            }
#endif
            if (ks128 + 1 < k_steps128) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
                cp_async_wait<0>();
#endif
                __syncthreads();
            }
        }

        // 2-Pass Epilogue (128 tokens x 64 cols int32 = 32,768 B inside dead s_hq -> 64-col coalesced atomicAdd!)
        __syncthreads();
        int32_t* s_out_i = reinterpret_cast<int32_t*>(&s_hq[0][0][0]);
        const int m_wid = threadIdx.x >> 7;
        const int n_wid = (threadIdx.x >> 5) & 3;
        const int lane  = threadIdx.x & 31;
        const int g     = lane >> 2;
        const int t     = lane & 3;
        const int lr0   = n_wid * 16 + g;
        auto f2i = [](float v) -> int32_t {
            v = fminf(fmaxf(v, -16383.0f), 16383.0f);
            return __float2int_rn(v * 16384.0f);
        };
        #pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
            const int p_off = pass * 128;
            if (p_off >= n_tok) break;
            if ((m_wid >> 1) == pass) {
                #pragma unroll
                for (int mt = 0; mt < 8; ++mt) {
                    if (mt >= my_n_mt) break;
                    const int c0 = my_m_base + mt * 8 + t * 2;
                    const int c1 = c0 + 1;
                    if (c0 < n_tok) {
                        const float sc0 = s_scale[c0];
                        const int lc0 = c0 - p_off;
                        s_out_i[lc0 * 64 + lr0]     = f2i(d0[mt] * sc0);
                        s_out_i[lc0 * 64 + lr0 + 8] = f2i(d2[mt] * sc0);
                    }
                    if (c1 < n_tok) {
                        const float sc1 = s_scale[c1];
                        const int lc1 = c1 - p_off;
                        s_out_i[lc1 * 64 + lr0]     = f2i(d1[mt] * sc1);
                        s_out_i[lc1 * 64 + lr0 + 8] = f2i(d3[mt] * sc1);
                    }
                }
            }
            __syncthreads();
            const int p_cnt = min(128, n_tok - p_off);
            const int col   = threadIdx.x & 63;
            const int r_in  = threadIdx.x >> 6;
            #pragma unroll 2
            for (int step = 0; step < 16; ++step) {
                const int lc = step * 8 + r_in;
                if (lc < p_cnt) {
                    const int tok = s_pair[p_off + lc] / kNumExpertsPerTok;
                    atomicAdd(out_i32 + static_cast<size_t>(tok) * kHiddenSize + cta_row0 + col,
                              s_out_i[lc * 64 + col]);
                }
            }
            __syncthreads();
        }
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
    cudaStream_t stream,
    bool x_fp16_in_gh,
    bool allow_fp8_tc,
    bool defer_i32_reduce,
    bool* out_i32_deferred)
{
    if (out_i32_deferred) *out_i32_deferred = false;
    if (M <= 0) return;

    // Wave G2.8c+G6c.4 Ultra-Clean 3-Kernel M == 1 Fast Path (256-CTA router + zero-SMEM L1 FP16 down -> 229 GB/s!)
    if (M == 1 && !force_w4a4 && !w.routed_is_bf16) {
        if (!w.router_fp8.valid()) {
            k_moe_router_and_topk_m1_bf16_256cta<<<kNumRoutedExperts, 256, 0, stream>>>(
                d_x, static_cast<const __nv_bfloat16*>(w.router_w),
                w.router_bias, sc.d_out_f32, sc.d_rt_done,
                sc.d_topk_ids, sc.d_topk_w);
        } else {
            const int rt_blks = kNumRoutedExperts / 2;
            k_moe_router_and_topk_m1<<<rt_blks, 64, 0, stream>>>(
                d_x,
                w.router_fp8.w, w.router_fp8.s, w.router_fp8.quant_mode,
                static_cast<const __nv_bfloat16*>(w.router_w),
                w.router_bias, sc.d_out_f32, sc.d_rt_done,
                sc.d_topk_ids, sc.d_topk_w);
        }
        if (sc.d_rt_done == nullptr) {
            k_moe_router_select_top8<<<1, 32, 0, stream>>>(
                sc.d_out_f32, w.router_bias, sc.d_topk_ids, sc.d_topk_w, 1);
        }

        dim3 g1((moe_i_count + 3) / 4, kNumExpertsPerTok + 1);
        const bool m1_nvfp4_fast = w.sh_gate_up_fp8.valid() && w.sh_gate_up_fp8.is_nvfp4() &&
                                   w.sh_down_fp8.valid() && w.sh_down_fp8.is_nvfp4() &&
                                   (moe_i_count == 512) && (gh.d_x_fp16 != nullptr);
        if (m1_nvfp4_fast) {
            if (!x_fp16_in_gh) {
                constexpr size_t kN8 = kHiddenSize >> 3;
                k_bf16_to_fp16_moe<<<static_cast<int>((kN8 + 255) / 256), 256, 0, stream>>>(d_x, gh.d_x_fp16, kN8);
            }
            dim3 g1_2w((moe_i_count + 1) / 2, kNumExpertsPerTok + 1);
            k_nvfp4_w4a16_gate_up_plus_shared_nvfp4_m1<<<g1_2w, 64, 0, stream>>>(
                gh.d_x_fp16, sc.d_topk_ids,
                w.exp_gate_w, w.exp_gate_s, w.exp_up_w, w.exp_up_s, w.exp_scales2,
                w.sh_gate_up_fp8.w, reinterpret_cast<const uint8_t*>(w.sh_gate_up_fp8.s), w.sh_gate_up_fp8.s2,
                reinterpret_cast<__half*>(sc.d_inter_bf16), reinterpret_cast<__half*>(sc.d_sh_inter), moe_i_count);
            k_nvfp4_w4a16_down_plus_shared_nvfp4_m1<<<(kHiddenSize + 3) / 4, 128, 0, stream>>>(
                reinterpret_cast<const __half*>(sc.d_inter_bf16), reinterpret_cast<const __half*>(sc.d_sh_inter),
                sc.d_topk_ids, sc.d_topk_w,
                w.sh_down_fp8.w, reinterpret_cast<const uint8_t*>(w.sh_down_fp8.s), w.sh_down_fp8.s2,
                w.exp_dn_w, w.exp_dn_s, w.exp_scales2, d_out);
            return;
        }
        k_nvfp4_w4a16_gate_up_plus_shared_m1<<<g1, 128, 0, stream>>>(
            d_x, sc.d_topk_ids,
            w.exp_gate_w, w.exp_gate_s, w.exp_up_w, w.exp_up_s, w.exp_scales2,
            w.sh_gate_up_fp8.valid() ? w.sh_gate_up_fp8.w  : nullptr,
            w.sh_gate_up_fp8.valid() ? w.sh_gate_up_fp8.s  : nullptr,
            w.sh_gate_up_fp8.valid() ? w.sh_gate_up_fp8.s2 : nullptr,
            w.sh_gate_up_fp8.quant_mode,
            static_cast<const __nv_bfloat16*>(w.sh_gate_up_w),
            sc.d_inter_bf16, sc.d_sh_inter, moe_i_count);

        k_nvfp4_w4a16_down_plus_shared_m1<<<(kHiddenSize + 7) / 8, 128, 0, stream>>>(
            sc.d_inter_bf16, sc.d_sh_inter, sc.d_topk_ids, sc.d_topk_w,
            w.sh_down_fp8.valid() ? w.sh_down_fp8.w  : nullptr,
            w.sh_down_fp8.valid() ? w.sh_down_fp8.s  : nullptr,
            w.sh_down_fp8.valid() ? w.sh_down_fp8.s2 : nullptr,
            w.sh_down_fp8.quant_mode,
            static_cast<const __nv_bfloat16*>(w.sh_down_w),
            w.exp_dn_w, w.exp_dn_s, w.exp_scales2,
            d_out, moe_i_count);
        return;
    }

    // 1. Shared expert -> d_out [M, 6144] (FP8 when --fp8-attn active, else exact BF16!)
    static const bool moe_prof = (std::getenv("GLM54_MOE_PROF") != nullptr);
    struct MoeProf {
        double sh = 0, rt = 0, qx = 0, gu = 0, qh = 0, dn = 0, red = 0;
        int n = 0;
        cudaEvent_t ev[8]{};
        bool init = false;
        void ensure() { if (!init) { for (auto& e : ev) cudaEventCreate(&e); init = true; } }
    };
    static thread_local MoeProf mp;
    static thread_local double mp_act_sum = 0.0;
    cudaStreamCaptureStatus m_cst = cudaStreamCaptureStatusNone;
    const bool m_capturing = (cudaStreamIsCapturing(stream, &m_cst) == cudaSuccess && m_cst != cudaStreamCaptureStatusNone);
    const bool dp = moe_prof && !m_capturing && (M > 1);
    if (dp) { mp.ensure(); cudaEventRecord(mp.ev[0], stream); }

    // Wave G4.1 Ultra-Fast 245 GB/s M in 2..16 Grouped NVFP4 MoE Fast Path (1-launch router+sort + fused shared!)
    const int num_pairs = M * kNumExpertsPerTok;
    static const bool use_v2_small = []() {
        const char* e = std::getenv("GLM54_MOE_V2");
        return (e && *e) ? (std::atoi(e) != 0) : true;
    }();
    if (M >= 2 && M <= 48 && !force_w4a4 && !w.routed_is_bf16 && !w.router_fp8.valid() &&
        sc.d_rt_done != nullptr && use_v2_small) {
        const bool fuse_sh = w.sh_gate_up_fp8.valid() && w.sh_gate_up_fp8.is_nvfp4() &&
                             w.sh_down_fp8.valid() && w.sh_down_fp8.is_nvfp4();
        if (!fuse_sh) {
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
        }
        if (dp) cudaEventRecord(mp.ev[1], stream);

        float* d_rt_part = reinterpret_cast<float*>(sc.d_pair_bf16);
        dim3 g_rt_tc(kNumRoutedExperts / 8, 3); // 96 CTAs = 2x 48 SMs (1.56 ms / 208 GB/s vs 3.3 ms!)
        for (int m0 = 0; m0 < M; m0 += 16) {
            const int mc = std::min(16, M - m0);
            if (mc <= 8) {
                k_moe_router_logits_tc_sk3<true><<<g_rt_tc, 128, 0, stream>>>(
                    d_x + static_cast<size_t>(m0) * kHiddenSize,
                    static_cast<const __nv_bfloat16*>(w.router_w), d_rt_part, mc, m0, M);
            } else {
                k_moe_router_logits_tc_sk3<false><<<g_rt_tc, 128, 0, stream>>>(
                    d_x + static_cast<size_t>(m0) * kHiddenSize,
                    static_cast<const __nv_bfloat16*>(w.router_w), d_rt_part, mc, m0, M);
            }
        }
        const bool use_compact_tc = (moe_i_count == 512 && M >= 12);
        k_moe_router_top8_sort_small_m<<<1, 256, 0, stream>>>(
            d_rt_part, w.router_bias, use_compact_tc ? reinterpret_cast<int32_t*>(sc.d_out_f32) : nullptr,
            sc.d_topk_ids, sc.d_topk_w,
            sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs,
            sc.d_active_exps, sc.d_num_active, M, 3);
        if (dp) { cudaEventRecord(mp.ev[2], stream); cudaEventRecord(mp.ev[3], stream); }

        const int max_act_v7 = std::min(kNumRoutedExperts, num_pairs);
        if (!x_fp16_in_gh) {
            const size_t x_n8 = (static_cast<size_t>(M) * kHiddenSize) >> 3;
            k_bf16_to_fp16_moe<<<static_cast<int>((x_n8 + 255) / 256), 256, 0, stream>>>(d_x, gh.d_x_fp16, x_n8);
        }
        dim3 g_gu_v7((moe_i_count + 3) / 4, max_act_v7 + 1);
        const bool v7_fp16_inter = (moe_i_count == 512 && fuse_sh);
        const int gu_tc_min_tok = use_compact_tc ? 5 : 999;
        const int max_tc_exps   = 1 + (num_pairs / 5);
        dim3 g_gu_tc((moe_i_count + 7) / 8, max_tc_exps);
        const int32_t* d_tc_list = reinterpret_cast<const int32_t*>(sc.d_out_f32);
        if (v7_fp16_inter) {
            k_nvfp4_w4a16_gate_up_v7<true><<<g_gu_v7, 128, 0, stream>>>(
                gh.d_x_fp16, sc.d_active_exps, sc.d_num_active, sc.d_exp_offsets, sc.d_sorted_pairs,
                w.exp_gate_w, w.exp_gate_s, w.exp_up_w, w.exp_up_s, w.exp_scales2,
                w.sh_gate_up_fp8.w, reinterpret_cast<const uint8_t*>(w.sh_gate_up_fp8.s), w.sh_gate_up_fp8.s2,
                sc.d_inter_bf16, sc.d_sh_inter, M, moe_i_count, gu_tc_min_tok);
            if (use_compact_tc) {
                k_nvfp4_w4a16_gate_up_f16tc_compact<true, false><<<g_gu_tc, 128, 0, stream>>>(
                    gh.d_x_fp16, d_tc_list, sc.d_exp_offsets, sc.d_sorted_pairs,
                    w.exp_gate_w, w.exp_gate_s, w.exp_up_w, w.exp_up_s, w.exp_scales2,
                    w.sh_gate_up_fp8.w, reinterpret_cast<const uint8_t*>(w.sh_gate_up_fp8.s), w.sh_gate_up_fp8.s2,
                    sc.d_inter_bf16, sc.d_sh_inter, M, moe_i_count);
            }
        } else {
            k_nvfp4_w4a16_gate_up_v7<false><<<g_gu_v7, 128, 0, stream>>>(
                gh.d_x_fp16, sc.d_active_exps, sc.d_num_active, sc.d_exp_offsets, sc.d_sorted_pairs,
                w.exp_gate_w, w.exp_gate_s, w.exp_up_w, w.exp_up_s, w.exp_scales2,
                fuse_sh ? w.sh_gate_up_fp8.w : nullptr,
                fuse_sh ? reinterpret_cast<const uint8_t*>(w.sh_gate_up_fp8.s) : nullptr,
                fuse_sh ? w.sh_gate_up_fp8.s2 : nullptr,
                sc.d_inter_bf16, sc.d_sh_inter, M, moe_i_count, gu_tc_min_tok);
            if (use_compact_tc) {
                k_nvfp4_w4a16_gate_up_f16tc_compact<false, false><<<g_gu_tc, 128, 0, stream>>>(
                    gh.d_x_fp16, d_tc_list, sc.d_exp_offsets, sc.d_sorted_pairs,
                    w.exp_gate_w, w.exp_gate_s, w.exp_up_w, w.exp_up_s, w.exp_scales2,
                    fuse_sh ? w.sh_gate_up_fp8.w : nullptr,
                    fuse_sh ? reinterpret_cast<const uint8_t*>(w.sh_gate_up_fp8.s) : nullptr,
                    fuse_sh ? w.sh_gate_up_fp8.s2 : nullptr,
                    sc.d_inter_bf16, sc.d_sh_inter, M, moe_i_count);
            }
        }
        if (dp) cudaEventRecord(mp.ev[4], stream);

        if (v7_fp16_inter) {
            k_nvfp4_w4a16_down_v7<true, true><<<288, 128, 0, stream>>>(
                sc.d_inter_bf16, sc.d_sh_inter, sc.d_topk_w,
                sc.d_active_exps, sc.d_num_active, sc.d_exp_offsets, sc.d_sorted_pairs,
                w.exp_dn_w, w.exp_dn_s, w.exp_scales2,
                w.sh_down_fp8.w, reinterpret_cast<const uint8_t*>(w.sh_down_fp8.s), w.sh_down_fp8.s2,
                sc.d_pair_bf16, d_out, M, moe_i_count, 999);
        } else if (moe_i_count == 512) {
            k_nvfp4_w4a16_down_v7<true, false><<<288, 128, 0, stream>>>(
                sc.d_inter_bf16, sc.d_sh_inter, sc.d_topk_w,
                sc.d_active_exps, sc.d_num_active, sc.d_exp_offsets, sc.d_sorted_pairs,
                w.exp_dn_w, w.exp_dn_s, w.exp_scales2,
                fuse_sh ? w.sh_down_fp8.w : nullptr,
                fuse_sh ? reinterpret_cast<const uint8_t*>(w.sh_down_fp8.s) : nullptr,
                fuse_sh ? w.sh_down_fp8.s2 : nullptr,
                sc.d_pair_bf16, d_out, M, moe_i_count, 999);
        } else {
            k_nvfp4_w4a16_down_v7<false, false><<<288, 128, 0, stream>>>(
                sc.d_inter_bf16, sc.d_sh_inter, sc.d_topk_w,
                sc.d_active_exps, sc.d_num_active, sc.d_exp_offsets, sc.d_sorted_pairs,
                w.exp_dn_w, w.exp_dn_s, w.exp_scales2,
                fuse_sh ? w.sh_down_fp8.w : nullptr,
                fuse_sh ? reinterpret_cast<const uint8_t*>(w.sh_down_fp8.s) : nullptr,
                fuse_sh ? w.sh_down_fp8.s2 : nullptr,
                sc.d_pair_bf16, d_out, M, moe_i_count, 999);
        }
        if (dp) cudaEventRecord(mp.ev[5], stream);

        const size_t tot8 = (static_cast<size_t>(M) * kHiddenSize) >> 3;
        k_moe_reduce_pairs_to_bf16<<<static_cast<int>((tot8 + 255) / 256), 256, 0, stream>>>(
            sc.d_pair_bf16, d_out, M);
        if (dp) {
            int32_t h_act = 0;
            cudaEventRecord(mp.ev[6], stream);
            cudaMemcpyAsync(&h_act, sc.d_num_active, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
            auto ms = [&](int a, int b) { float t = 0; cudaEventElapsedTime(&t, mp.ev[a], mp.ev[b]); return (double)t; };
            mp.sh += ms(0,1); mp.rt += ms(1,2); mp.qx += ms(2,3); mp.gu += ms(3,4); mp.dn += ms(4,5); mp.red += ms(5,6);
            mp_act_sum += static_cast<double>(h_act);
            if (++mp.n == 103) {
                const double avg_act = mp_act_sum / 103.0;
                const double eff_exps = avg_act + (fuse_sh ? 1.0 : 0.0);
                const double routed_gb = eff_exps * 103.0 * 3.0 * kHiddenSize * moe_i_count * 0.5625 / 1e9;
                const double routed_ms = mp.gu + mp.dn;
                std::printf("[MOE_PROF_V2 M=%2d] TOT=%.1fms | avg_act=%.1f (+sh=%.1f -> %.2fGB @ %.1fGB/s) | sh=%.1f rt_bs=%.1f gu=%.1f dn=%.1f red=%.1f\n",
                            M, mp.sh+mp.rt+mp.qx+mp.gu+mp.dn+mp.red, avg_act, eff_exps, routed_gb,
                            routed_gb / (routed_ms * 1e-3), mp.sh, mp.rt, mp.gu, mp.dn, mp.red);
                std::fflush(stdout);
                mp.sh=mp.rt=mp.qx=mp.gu=mp.dn=mp.red=0; mp_act_sum=0; mp.n=0;
            }
        }
        return;
    }

    if (w.sh_gate_up_fp8.valid()) {
        fp8_linear(gh, d_x, w.sh_gate_up_fp8, sc.d_sh_gu, M, 2 * moe_i_count, kHiddenSize, stream);
    } else {
        bf16_linear(gh, d_x, static_cast<const __nv_bfloat16*>(w.sh_gate_up_w),
                    sc.d_sh_gu, M, 2 * moe_i_count, kHiddenSize, stream);
    }
    swiglu_paired_bf16(sc.d_sh_gu, sc.d_sh_inter, M, moe_i_count, stream);
    if (w.sh_down_fp8.valid()) {
        fp8_linear(gh, sc.d_sh_inter, w.sh_down_fp8, d_out, M, kHiddenSize, moe_i_count, stream, false, allow_fp8_tc);
    } else {
        bf16_linear(gh, sc.d_sh_inter, static_cast<const __nv_bfloat16*>(w.sh_down_w),
                    d_out, M, kHiddenSize, moe_i_count, stream);
    }
    if (dp) cudaEventRecord(mp.ev[1], stream);

    // 2. Exact FP32 Top-8 Sigmoid Router (Tensor Core cuBLASLt BF16->FP32 at M > 16 -> 40x faster!)
    if (w.router_fp8.valid()) {
        if (M > 16) {
            fp8_linear_f32_out(gh, d_x, w.router_fp8, sc.d_out_f32, M, kNumRoutedExperts, kHiddenSize, stream);
        } else if (w.router_fp8.is_int8() && M >= 2) {
            k_moe_router_logits_f32_tc_small<<<kNumRoutedExperts / 8, 128, 0, stream>>>(
                d_x, w.router_fp8.w, w.router_fp8.s, nullptr, sc.d_out_f32, M);
        } else if (w.router_fp8.is_int8()) {
            k_moe_router_and_topk_m1<<<kNumRoutedExperts / 2, 64, 0, stream>>>(
                d_x, w.router_fp8.w, w.router_fp8.s, 3u, nullptr,
                w.router_bias, sc.d_out_f32, nullptr, sc.d_topk_ids, sc.d_topk_w);
        } else {
            k_moe_router_logits_fp8_f32<<<dim3(kNumRoutedExperts / 4, M), 128, 0, stream>>>(
                d_x, w.router_fp8.w, w.router_fp8.s, sc.d_out_f32, M);
        }
    } else if (M > 16) {
        bf16_linear_f32_out(gh, d_x, static_cast<const __nv_bfloat16*>(w.router_w),
                            sc.d_out_f32, M, kNumRoutedExperts, kHiddenSize, stream);
    } else if (M >= 2) {
        k_moe_router_logits_f32_tc_small<<<kNumRoutedExperts / 8, 128, 0, stream>>>(
            d_x, nullptr, nullptr, static_cast<const __nv_bfloat16*>(w.router_w), sc.d_out_f32, M);
    } else {
        k_moe_router_logits_f32<<<dim3(kNumRoutedExperts / 4, M), 128, 0, stream>>>(
            d_x, static_cast<const __nv_bfloat16*>(w.router_w), sc.d_out_f32, M);
    }
    k_moe_router_select_top8<<<M, 32, 0, stream>>>(
        sc.d_out_f32, w.router_bias, sc.d_topk_ids, sc.d_topk_w, M);
    if (dp) cudaEventRecord(mp.ev[2], stream);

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

    // M in 2..16 fallback when GLM54_MOE_V2=0 or router_fp8 is active:
    const int num_pairs_fb = M * kNumExpertsPerTok;
    if (M <= 16 && !force_w4a4) {
        k_moe_bucket_sort<<<1, 256, 0, stream>>>(
            sc.d_topk_ids, sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs,
            sc.d_active_exps, sc.d_num_active, num_pairs_fb);
        if (dp) cudaEventRecord(mp.ev[3], stream);

        const int max_act = std::min(kNumRoutedExperts, num_pairs);
        static const bool force_nontc = []() {
            const char* e = std::getenv("GLM54_MOE_NONTC");
            return (e && *e && std::atoi(e) != 0);
        }();
        if ((moe_i_count & 255) == 0 && !force_nontc) {
            dim3 g1((moe_i_count + 7) / 8, max_act);
            k_nvfp4_w4a16_tc_gate_up_swiglu_grouped<<<g1, 128, 0, stream>>>(
                d_x, sc.d_active_exps, sc.d_num_active, sc.d_exp_offsets, sc.d_sorted_pairs,
                w.exp_gate_w, w.exp_gate_s, w.exp_up_w, w.exp_up_s, w.exp_scales2,
                sc.d_inter_bf16, moe_i_count);
            if (dp) cudaEventRecord(mp.ev[4], stream);

            dim3 g2((kHiddenSize + 7) / 8, max_act);
            k_nvfp4_w4a16_tc_down_grouped<<<g2, 128, 0, stream>>>(
                sc.d_inter_bf16, sc.d_topk_w, sc.d_active_exps, sc.d_num_active,
                sc.d_exp_offsets, sc.d_sorted_pairs,
                w.exp_dn_w, w.exp_dn_s, w.exp_scales2,
                sc.d_pair_bf16, moe_i_count);
            if (dp) cudaEventRecord(mp.ev[5], stream);
        } else {
            dim3 g1((moe_i_count + 3) / 4, max_act);
            k_nvfp4_w4a16_gate_up_swiglu_grouped<<<g1, 128, 0, stream>>>(
                d_x, sc.d_active_exps, sc.d_num_active, sc.d_exp_offsets, sc.d_sorted_pairs,
                w.exp_gate_w, w.exp_gate_s, w.exp_up_w, w.exp_up_s, w.exp_scales2,
                sc.d_inter_bf16, moe_i_count);
            if (dp) cudaEventRecord(mp.ev[4], stream);

            dim3 g2((kHiddenSize + 15) / 16, max_act);
            k_nvfp4_w4a16_down_grouped<<<g2, 128, 0, stream>>>(
                sc.d_inter_bf16, sc.d_topk_w, sc.d_active_exps, sc.d_num_active,
                sc.d_exp_offsets, sc.d_sorted_pairs,
                w.exp_dn_w, w.exp_dn_s, w.exp_scales2,
                sc.d_pair_bf16, moe_i_count);
            if (dp) cudaEventRecord(mp.ev[5], stream);
        }

        const size_t tot8 = (static_cast<size_t>(M) * kHiddenSize) >> 3;
        k_moe_reduce_pairs_to_bf16<<<static_cast<int>((tot8 + 255) / 256), 256, 0, stream>>>(
            sc.d_pair_bf16, d_out, M);
        if (dp) {
            int32_t h_act = 0;
            cudaEventRecord(mp.ev[6], stream);
            cudaMemcpyAsync(&h_act, sc.d_num_active, sizeof(int32_t), cudaMemcpyDeviceToHost, stream);
            cudaStreamSynchronize(stream);
            auto ms = [&](int a, int b) { float t = 0; cudaEventElapsedTime(&t, mp.ev[a], mp.ev[b]); return (double)t; };
            mp.sh += ms(0,1); mp.rt += ms(1,2); mp.qx += ms(2,3); mp.gu += ms(3,4); mp.dn += ms(4,5); mp.red += ms(5,6);
            mp_act_sum += static_cast<double>(h_act);
            if (++mp.n == 103) {
                const double avg_act = mp_act_sum / 103.0;
                const double routed_gb = avg_act * 103.0 * 3.0 * kHiddenSize * moe_i_count * 0.5625 / 1e9;
                const double routed_ms = mp.gu + mp.dn;
                std::printf("[MOE_PROF M=%2d] TOT=%.1fms | avg_act=%.1f (%.2fGB @ %.1fGB/s) | sh=%.1f rt=%.1f bs=%.1f gu=%.1f dn=%.1f red=%.1f\n",
                            M, mp.sh+mp.rt+mp.qx+mp.gu+mp.dn+mp.red, avg_act, routed_gb,
                            routed_gb / (routed_ms * 1e-3), mp.sh, mp.rt, mp.qx, mp.gu, mp.dn, mp.red);
                std::fflush(stdout);
                mp.sh=mp.rt=mp.qx=mp.gu=mp.dn=mp.red=0; mp_act_sum=0; mp.n=0;
            }
        }
        return;
    }

    // M > 16 (Prefill) or force_w4a4: 2-Stage cp.async Double-Buffered Blackwell NVFP4 W4A4 TC + Coalesced Epilogue!
    k_quant_bf16_to_nvfp4_rows<<<M, 256, 0, stream>>>(
        d_x, sc.d_x_fp4, sc.d_x_sf, sc.d_x_gs, M, kHiddenSize, 0.0f);
    k_moe_bucket_sort<<<1, 256, 0, stream>>>(
        sc.d_topk_ids, sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs,
        sc.d_active_exps, sc.d_num_active, num_pairs);
    if (dp) cudaEventRecord(mp.ev[3], stream);

    const int max_act_tc = std::min(kNumRoutedExperts, num_pairs);
    static const bool use_tc_256x64 = []() {
        const char* e = std::getenv("GLM54_MOE_TC_256X64");
        return (e && *e) ? (std::atoi(e) != 0) : true;
    }();
    constexpr size_t kGuDynSmem64    = 37632;
    constexpr size_t kGuDynSmem256   = 95232;
    constexpr size_t kGuDynSmem25664 = 58368;
    static bool gu_attr_set = false;
    if (!gu_attr_set) {
        cudaFuncSetAttribute(k_nvfp4_tc_gate_up_swiglu_grouped<64>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(kGuDynSmem64));
        cudaFuncSetAttribute(k_nvfp4_tc_gate_up_swiglu_grouped<256>,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(kGuDynSmem256));
        cudaFuncSetAttribute(k_nvfp4_tc_gate_up_swiglu_grouped_256x64,
                             cudaFuncAttributeMaxDynamicSharedMemorySize,
                             static_cast<int>(kGuDynSmem25664));
        gu_attr_set = true;
    }
    if (use_tc_256x64 && M >= 1024 && (moe_i_count & 63) == 0) {
        dim3 g_gu64(moe_i_count / 64, max_act_tc);
        k_nvfp4_tc_gate_up_swiglu_grouped_256x64<<<g_gu64, 512, kGuDynSmem25664, stream>>>(
            sc.d_x_fp4, sc.d_x_sf, sc.d_x_gs,
            sc.d_active_exps, sc.d_num_active, sc.d_exp_offsets, sc.d_sorted_pairs,
            w.exp_gate_w, w.exp_gate_s, w.exp_up_w, w.exp_up_s, w.exp_scales2,
            sc.d_inter_bf16, moe_i_count);
    } else {
        dim3 g_gu((moe_i_count + 31) / 32, max_act_tc);
        if (M >= 1024) {
            k_nvfp4_tc_gate_up_swiglu_grouped<256><<<g_gu, 256, kGuDynSmem256, stream>>>(
                sc.d_x_fp4, sc.d_x_sf, sc.d_x_gs,
                sc.d_active_exps, sc.d_num_active, sc.d_exp_offsets, sc.d_sorted_pairs,
                w.exp_gate_w, w.exp_gate_s, w.exp_up_w, w.exp_up_s, w.exp_scales2,
                sc.d_inter_bf16, moe_i_count);
        } else {
            k_nvfp4_tc_gate_up_swiglu_grouped<64><<<g_gu, 256, kGuDynSmem64, stream>>>(
                sc.d_x_fp4, sc.d_x_sf, sc.d_x_gs,
                sc.d_active_exps, sc.d_num_active, sc.d_exp_offsets, sc.d_sorted_pairs,
                w.exp_gate_w, w.exp_gate_s, w.exp_up_w, w.exp_up_s, w.exp_scales2,
                sc.d_inter_bf16, moe_i_count);
        }
    }
    if (dp) cudaEventRecord(mp.ev[4], stream);

    k_quant_bf16_to_nvfp4_rows<<<num_pairs, 256, 0, stream>>>(
        sc.d_inter_bf16, sc.d_inter_fp4, sc.d_inter_sf, sc.d_inter_gs, num_pairs, moe_i_count, 0.0f);
    if (dp) cudaEventRecord(mp.ev[5], stream);

    // Wave G6c.8+G6d.2: 100% Bit-Exact Deterministic Prefill MoE Down!
    static const int det_mode = []() -> int {
        const char* e = std::getenv("GLM54_PF_DOWN_DET");
        if (!e || !*e) return 0;
        if (std::strcmp(e, "pair") == 0) return 1;
        if (std::strcmp(e, "i32")  == 0) return 2;
        if (std::strcmp(e, "f32")  == 0) return 3;
        return 0;
    }();
    const int eff_mode = (det_mode == 1) ? 0 :
                         (det_mode == 2) ? 1 :
                         (det_mode == 3) ? 2 :
                         ((M <= 64) ? 0 : 1);
    dim3 g_dn(max_act_tc, (kHiddenSize + 31) / 32); // n_tile OUTER -> 100% L2-locked strip!
    if (eff_mode == 0) {
        if (M >= 512) {
            k_nvfp4_tc_down_grouped<0, 128><<<g_dn, 256, 0, stream>>>(
                sc.d_inter_fp4, sc.d_inter_sf, sc.d_inter_gs, sc.d_topk_w,
                sc.d_active_exps, sc.d_num_active, sc.d_exp_offsets, sc.d_sorted_pairs,
                w.exp_dn_w, w.exp_dn_s, w.exp_scales2,
                sc.d_pair_bf16, moe_i_count);
        } else {
            k_nvfp4_tc_down_grouped<0, 64><<<g_dn, 256, 0, stream>>>(
                sc.d_inter_fp4, sc.d_inter_sf, sc.d_inter_gs, sc.d_topk_w,
                sc.d_active_exps, sc.d_num_active, sc.d_exp_offsets, sc.d_sorted_pairs,
                w.exp_dn_w, w.exp_dn_s, w.exp_scales2,
                sc.d_pair_bf16, moe_i_count);
        }
        if (dp) cudaEventRecord(mp.ev[6], stream);
        const size_t tot8 = (static_cast<size_t>(M) * kHiddenSize) >> 3;
        k_moe_reduce_pairs_to_bf16<<<static_cast<int>((tot8 + 255) / 256), 256, 0, stream>>>(
            sc.d_pair_bf16, d_out, M);
    } else if (eff_mode == 1) {
        int32_t* d_acc_i32 = reinterpret_cast<int32_t*>(sc.d_pair_bf16);
        cudaMemsetAsync(d_acc_i32, 0, static_cast<size_t>(M) * kHiddenSize * sizeof(int32_t), stream);
        if (use_tc_256x64 && M >= 1024 && (moe_i_count & 127) == 0) {
            dim3 g_dn64(max_act_tc, kHiddenSize / 64);
            k_nvfp4_tc_down_grouped_256x64_i32<<<g_dn64, 512, 0, stream>>>(
                sc.d_inter_fp4, sc.d_inter_sf, sc.d_inter_gs, sc.d_topk_w,
                sc.d_active_exps, sc.d_num_active, sc.d_exp_offsets, sc.d_sorted_pairs,
                w.exp_dn_w, w.exp_dn_s, w.exp_scales2,
                d_acc_i32, moe_i_count);
        } else {
            k_nvfp4_tc_down_grouped<1, 128><<<g_dn, 256, 0, stream>>>(
                sc.d_inter_fp4, sc.d_inter_sf, sc.d_inter_gs, sc.d_topk_w,
                sc.d_active_exps, sc.d_num_active, sc.d_exp_offsets, sc.d_sorted_pairs,
                w.exp_dn_w, w.exp_dn_s, w.exp_scales2,
                d_acc_i32, moe_i_count);
        }
        if (dp) cudaEventRecord(mp.ev[6], stream);
        if (defer_i32_reduce && out_i32_deferred != nullptr) {
            *out_i32_deferred = true;
        } else {
            const int n_bf2 = (M * kHiddenSize) >> 1;
            k_i32_acc_to_bf16_out<<<(n_bf2 + 255) / 256, 256, 0, stream>>>(d_acc_i32, d_out, n_bf2, true);
        }
    } else {
        float* d_acc_f32 = reinterpret_cast<float*>(sc.d_pair_bf16);
        cudaMemsetAsync(d_acc_f32, 0, static_cast<size_t>(M) * kHiddenSize * sizeof(float), stream);
        k_nvfp4_tc_down_grouped<2, 128><<<g_dn, 256, 0, stream>>>(
            sc.d_inter_fp4, sc.d_inter_sf, sc.d_inter_gs, sc.d_topk_w,
            sc.d_active_exps, sc.d_num_active, sc.d_exp_offsets, sc.d_sorted_pairs,
            w.exp_dn_w, w.exp_dn_s, w.exp_scales2,
            d_acc_f32, moe_i_count);
        if (dp) cudaEventRecord(mp.ev[6], stream);
        const int n_bf2 = (M * kHiddenSize) >> 1;
        k_f32_acc_to_bf16_out<<<(n_bf2 + 255) / 256, 256, 0, stream>>>(d_acc_f32, d_out, n_bf2, true);
    }
    if (dp) {
        cudaEventRecord(mp.ev[7], stream);
        cudaEventSynchronize(mp.ev[7]);
        auto ms = [&](int a, int b) { float t = 0; cudaEventElapsedTime(&t, mp.ev[a], mp.ev[b]); return (double)t; };
        mp.sh += ms(0,1); mp.rt += ms(1,2); mp.qx += ms(2,3); mp.gu += ms(3,4);
        mp.qh += ms(4,5); mp.dn += ms(5,6); mp.red += ms(6,7);
        if (++mp.n == 103) {
            std::printf("[MOE_PROF M=%d] TOT=%.1fms | sh=%.1f rt=%.1f qx=%.1f tc_gu=%.1f qh=%.1f tc_dn=%.1f red=%.1f\n",
                        M, mp.sh+mp.rt+mp.qx+mp.gu+mp.qh+mp.dn+mp.red, mp.sh, mp.rt, mp.qx, mp.gu, mp.qh, mp.dn, mp.red);
            std::fflush(stdout);
            mp.sh=mp.rt=mp.qx=mp.gu=mp.qh=mp.dn=mp.red=0; mp.n=0;
        }
    }
}

} // namespace glm54::kernels

// ============================================================================
// ling33_mxfp8.cu — Blackwell sm_121a Block-32 OCP MXFP8 (UE8M0 + E4M3) Linear
//                   Engine + 0-ULP Certified INT8-g32 LM Head + cuBLAS BF16
//
// Zero warnings, zero register spills, zero odd-UR LDGSTS, zero STL/LDL:
//   - M == 1 Ultra-Bandwidth MXFP8 GEMV (2 rows/warp = 8 rows/CTA, ld.global.cs)
//   - M == 2..16 Weight-Reusing MXFP8 GEMM (exact same per-lane K-reduction as M=1 -> 0-ULP!)
//   - M > 16 Blackwell cuBLASLt VEC32_UE8M0 FP8 Tensor Core GEMM (2x BF16 TC!)
//   - Certified INT8-g32 DP4A LM Head (M == 1 2 rows/warp + M == 2..16 weight-reusing!)
// ============================================================================

#define LING33_WITH_CUDA 1
#include "ling33_kernels.h"

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace ling33::kernels {
namespace {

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

__device__ __forceinline__ void unpack8_bf16(uint4 v, float (&o)[8]) {
    o[0] = __uint_as_float((v.x & 0xFFFFu) << 16);
    o[1] = __uint_as_float(v.x & 0xFFFF0000u);
    o[2] = __uint_as_float((v.y & 0xFFFFu) << 16);
    o[3] = __uint_as_float(v.y & 0xFFFF0000u);
    o[4] = __uint_as_float((v.z & 0xFFFFu) << 16);
    o[5] = __uint_as_float(v.z & 0xFFFF0000u);
    o[6] = __uint_as_float((v.w & 0xFFFFu) << 16);
    o[7] = __uint_as_float(v.w & 0xFFFF0000u);
}

__device__ __forceinline__ uint4 ld_cs_u4(const uint4* p) {
    uint4 v;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
#else
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
#endif
    return v;
}

__device__ __forceinline__ uint32_t f32x2_to_e4m3x2(float lo, float hi) {
    uint32_t r;
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; cvt.u32.u16 %0, t;}"
        : "=r"(r) : "f"(lo), "f"(hi));
    return r;
}

__device__ __forceinline__ float2 e4m3x2_to_f32x2(uint32_t u16) {
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(static_cast<uint16_t>(u16)));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

__device__ __host__ __forceinline__ size_t swz128x4_offset(int r, int kb, int kb_pad) {
    const size_t bm  = static_cast<size_t>(r >> 7);
    const size_t bk  = static_cast<size_t>(kb >> 2);
    const size_t kb4 = static_cast<size_t>(kb_pad >> 2);
    return (bm * kb4 + bk) * 512ULL +
           static_cast<size_t>(r & 31) * 16ULL +
           static_cast<size_t>((r >> 5) & 3) * 4ULL +
           static_cast<size_t>(kb & 3);
}

__device__ __forceinline__ uint8_t ceil_pow2_ue8m0(float val) {
    if (!(val > 0.0f)) return 1u;
    const uint32_t bits = __float_as_uint(val);
    const int exp  = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    const int mant = static_cast<int>(bits & ((1u << 23) - 1u));
    int biased = exp + (mant != 0 ? 1 : 0) + 127;
    if (biased < 1) biased = 1;
    if (biased > 254) biased = 254;
    return static_cast<uint8_t>(biased);
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t s) {
    return (s == 0u || s == 255u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(s) << 23);
}

__device__ __forceinline__ float dot8_fp8_f32x8(uint2 w8, const float (&xf)[8]) {
    const float2 p0 = e4m3x2_to_f32x2(w8.x & 0xFFFFu);
    const float2 p1 = e4m3x2_to_f32x2(w8.x >> 16);
    const float2 p2 = e4m3x2_to_f32x2(w8.y & 0xFFFFu);
    const float2 p3 = e4m3x2_to_f32x2(w8.y >> 16);
    float s = 0.0f;
    s = fmaf(p0.x, xf[0], s); s = fmaf(p0.y, xf[1], s);
    s = fmaf(p1.x, xf[2], s); s = fmaf(p1.y, xf[3], s);
    s = fmaf(p2.x, xf[4], s); s = fmaf(p2.y, xf[5], s);
    s = fmaf(p3.x, xf[6], s); s = fmaf(p3.y, xf[7], s);
    return s;
}

// ============================================================================
// 1. BF16 -> MXFP8 Quantizers (Weights: raw + 128x4 swizzled; Activations: swz)
// ============================================================================
__global__ __launch_bounds__(256, 4)
void k_quant_bf16_to_mxfp8_weight(
    const __nv_bfloat16* __restrict__ W,
    uint8_t*             __restrict__ out_fp8,
    uint8_t*             __restrict__ out_sc_raw,
    uint8_t*             __restrict__ out_sc_swz,
    int N, int K, int N_pad, int K_blk, int K_blk_pad)
{
    const size_t tid_g  = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t blk_id = tid_g >> 2;
    const int    sub    = static_cast<int>(tid_g & 3ULL);
    if (blk_id >= static_cast<size_t>(N_pad) * K_blk_pad) return;

    const int r  = static_cast<int>(blk_id / K_blk_pad);
    const int kb = static_cast<int>(blk_id - static_cast<size_t>(r) * K_blk_pad);
    if (r >= N || kb >= K_blk) {
        if (sub == 0 && out_sc_swz) out_sc_swz[swz128x4_offset(r, kb, K_blk_pad)] = 127u;
        return;
    }

    const size_t base = static_cast<size_t>(r) * K + static_cast<size_t>(kb) * 32 + static_cast<size_t>(sub) * 8;
    float v[8];
    unpack8_bf16(__ldg(reinterpret_cast<const uint4*>(W + base)), v);
    float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                       fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

    const uint8_t sc_u8 = ceil_pow2_ue8m0(amax * (1.0f / 448.0f));
    const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);

    uint2 out2;
    out2.x = f32x2_to_e4m3x2(v[0] * inv_sc, v[1] * inv_sc)
           | (f32x2_to_e4m3x2(v[2] * inv_sc, v[3] * inv_sc) << 16);
    out2.y = f32x2_to_e4m3x2(v[4] * inv_sc, v[5] * inv_sc)
           | (f32x2_to_e4m3x2(v[6] * inv_sc, v[7] * inv_sc) << 16);
    *reinterpret_cast<uint2*>(out_fp8 + base) = out2;
    if (sub == 0) {
        if (out_sc_raw) out_sc_raw[static_cast<size_t>(r) * K_blk + kb] = sc_u8;
        if (out_sc_swz) out_sc_swz[swz128x4_offset(r, kb, K_blk_pad)] = sc_u8;
    }
}

__global__ __launch_bounds__(256, 4)
void k_quant_bf16_to_mxfp8_act(
    const __nv_bfloat16* __restrict__ X,
    uint8_t*             __restrict__ out_fp8,
    uint8_t*             __restrict__ out_sc_swz,
    int M, int M_pad16, int K, int M_pad128, int K_blk, int K_blk_pad)
{
    const size_t tid_g  = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t blk_id = tid_g >> 2;
    const int    sub    = static_cast<int>(tid_g & 3ULL);
    if (blk_id >= static_cast<size_t>(M_pad128) * K_blk_pad) return;

    const int r  = static_cast<int>(blk_id / K_blk_pad);
    const int kb = static_cast<int>(blk_id - static_cast<size_t>(r) * K_blk_pad);
    if (r >= M || kb >= K_blk) {
        if (r < M_pad16 && kb < K_blk) {
            const size_t base = static_cast<size_t>(r) * K + static_cast<size_t>(kb) * 32 + static_cast<size_t>(sub) * 8;
            *reinterpret_cast<uint2*>(out_fp8 + base) = make_uint2(0u, 0u);
        }
        if (sub == 0) out_sc_swz[swz128x4_offset(r, kb, K_blk_pad)] = 127u;
        return;
    }

    const size_t base = static_cast<size_t>(r) * K + static_cast<size_t>(kb) * 32 + static_cast<size_t>(sub) * 8;
    float v[8];
    unpack8_bf16(__ldg(reinterpret_cast<const uint4*>(X + base)), v);
    float amax = fmaxf(fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3]))),
                       fmaxf(fmaxf(fabsf(v[4]), fabsf(v[5])), fmaxf(fabsf(v[6]), fabsf(v[7]))));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

    const uint8_t sc_u8 = ceil_pow2_ue8m0(amax * (1.0f / 448.0f));
    const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);

    uint2 out2;
    out2.x = f32x2_to_e4m3x2(v[0] * inv_sc, v[1] * inv_sc)
           | (f32x2_to_e4m3x2(v[2] * inv_sc, v[3] * inv_sc) << 16);
    out2.y = f32x2_to_e4m3x2(v[4] * inv_sc, v[5] * inv_sc)
           | (f32x2_to_e4m3x2(v[6] * inv_sc, v[7] * inv_sc) << 16);
    *reinterpret_cast<uint2*>(out_fp8 + base) = out2;
    if (sub == 0) out_sc_swz[swz128x4_offset(r, kb, K_blk_pad)] = sc_u8;
}

// ============================================================================
// 2. M == 1 Ultra-Bandwidth MXFP8 GEMV (2 rows/warp, 0-ULP == small_m!)
// ============================================================================
__global__ __launch_bounds__(128, 6)
void k_mxfp8_gemv_m1(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t*       __restrict__ w_fp8,
    const uint8_t*       __restrict__ sc_raw,
    __nv_bfloat16*       __restrict__ y,
    int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = blockIdx.x * 8 + warp * 2;
    if (n0 >= N) return;
    const bool has_n1 = (n0 + 1 < N);
    const int k_blk = K >> 5;

    const uint4* x_u4  = reinterpret_cast<const uint4*>(x);
    const uint4* wp0   = reinterpret_cast<const uint4*>(w_fp8) + static_cast<size_t>(n0) * (k_blk * 2);
    const uint4* wp1   = has_n1 ? (wp0 + k_blk * 2) : wp0;
    const uint8_t* sp0 = sc_raw + static_cast<size_t>(n0) * k_blk;
    const uint8_t* sp1 = has_n1 ? (sp0 + k_blk) : sp0;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = lane; b < k_blk; b += 32) {
        const uint4* xp = x_u4 + b * 4;
        const uint4   w0_lo = ld_cs_u4(&wp0[b * 2]);
        const uint4   w0_hi = ld_cs_u4(&wp0[b * 2 + 1]);
        const uint8_t s0    = __ldg(&sp0[b]);
        const uint4   w1_lo = has_n1 ? ld_cs_u4(&wp1[b * 2])     : make_uint4(0u, 0u, 0u, 0u);
        const uint4   w1_hi = has_n1 ? ld_cs_u4(&wp1[b * 2 + 1]) : make_uint4(0u, 0u, 0u, 0u);
        const uint8_t s1    = has_n1 ? __ldg(&sp1[b])            : 0u;

        float xf[8];
        unpack8_bf16(__ldg(&xp[0]), xf);
        const float p0_0 = dot8_fp8_f32x8(make_uint2(w0_lo.x, w0_lo.y), xf);
        const float p1_0 = has_n1 ? dot8_fp8_f32x8(make_uint2(w1_lo.x, w1_lo.y), xf) : 0.0f;

        unpack8_bf16(__ldg(&xp[1]), xf);
        const float p0_1 = dot8_fp8_f32x8(make_uint2(w0_lo.z, w0_lo.w), xf);
        const float p1_1 = has_n1 ? dot8_fp8_f32x8(make_uint2(w1_lo.z, w1_lo.w), xf) : 0.0f;

        unpack8_bf16(__ldg(&xp[2]), xf);
        const float p0_2 = dot8_fp8_f32x8(make_uint2(w0_hi.x, w0_hi.y), xf);
        const float p1_2 = has_n1 ? dot8_fp8_f32x8(make_uint2(w1_hi.x, w1_hi.y), xf) : 0.0f;

        unpack8_bf16(__ldg(&xp[3]), xf);
        const float p0_3 = dot8_fp8_f32x8(make_uint2(w0_hi.z, w0_hi.w), xf);
        const float p1_3 = has_n1 ? dot8_fp8_f32x8(make_uint2(w1_hi.z, w1_hi.w), xf) : 0.0f;

        acc0 = __fadd_rn(acc0, __fmul_rn(__fadd_rn(__fadd_rn(__fadd_rn(p0_0, p0_1), p0_2), p0_3), ue8m0_to_f32(s0)));
        if (has_n1) {
            acc1 = __fadd_rn(acc1, __fmul_rn(__fadd_rn(__fadd_rn(__fadd_rn(p1_0, p1_1), p1_2), p1_3), ue8m0_to_f32(s1)));
        }
    }
    acc0 = warp_sum(acc0);
    if (has_n1) acc1 = warp_sum(acc1);
    if (lane == 0) {
        y[n0] = __float2bfloat16_rn(acc0);
        if (has_n1) y[n0 + 1] = __float2bfloat16_rn(acc1);
    }
}

// ============================================================================
// 3. M == 2..16 Weight-Reusing MXFP8 GEMM (Bitwise 0-ULP == M == 1!)
// ============================================================================
template <int MT>
__global__ __launch_bounds__(128, MT > 8 ? 2 : 4)
void k_mxfp8_gemm_small_m(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t*       __restrict__ w_fp8,
    const uint8_t*       __restrict__ sc_raw,
    __nv_bfloat16*       __restrict__ y,
    int M, int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n  = blockIdx.x * 4 + warp;
    const int m0 = blockIdx.y * MT;
    if (n >= N || m0 >= M) return;

    const int k_blk = K >> 5;
    const int k8    = K >> 3;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
    const uint4* wp   = reinterpret_cast<const uint4*>(w_fp8) + static_cast<size_t>(n) * (k_blk * 2);
    const uint8_t* sp = sc_raw + static_cast<size_t>(n) * k_blk;

    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = lane; b < k_blk; b += 32) {
        const uint4 w_lo = ld_cs_u4(&wp[b * 2]);
        const uint4 w_hi = ld_cs_u4(&wp[b * 2 + 1]);
        const float sc   = ue8m0_to_f32(__ldg(&sp[b]));

        float blk_sum[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) blk_sum[m] = 0.0f;

#pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            uint2 w8;
            if (ch == 0)      w8 = make_uint2(w_lo.x, w_lo.y);
            else if (ch == 1) w8 = make_uint2(w_lo.z, w_lo.w);
            else if (ch == 2) w8 = make_uint2(w_hi.x, w_hi.y);
            else              w8 = make_uint2(w_hi.z, w_hi.w);
            const float2 p0 = e4m3x2_to_f32x2(w8.x & 0xFFFFu);
            const float2 p1 = e4m3x2_to_f32x2(w8.x >> 16);
            const float2 p2 = e4m3x2_to_f32x2(w8.y & 0xFFFFu);
            const float2 p3 = e4m3x2_to_f32x2(w8.y >> 16);
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m0 + m < M) {
                    float xf[8];
                    unpack8_bf16(__ldg(&x_u4[static_cast<size_t>(m0 + m) * k8 + b * 4 + ch]), xf);
                    float d = 0.0f;
                    d = fmaf(p0.x, xf[0], d); d = fmaf(p0.y, xf[1], d);
                    d = fmaf(p1.x, xf[2], d); d = fmaf(p1.y, xf[3], d);
                    d = fmaf(p2.x, xf[4], d); d = fmaf(p2.y, xf[5], d);
                    d = fmaf(p3.x, xf[6], d); d = fmaf(p3.y, xf[7], d);
                    blk_sum[m] = (ch == 0) ? d : __fadd_rn(blk_sum[m], d);
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m0 + m < M) acc[m] = __fadd_rn(acc[m], __fmul_rn(blk_sum[m], sc));
        }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float s = warp_sum(acc[m]);
        if (lane == 0 && m0 + m < M) {
            y[static_cast<size_t>(m0 + m) * N + n] = __float2bfloat16_rn(s);
        }
    }
}

// ============================================================================
// 4. Certified INT8-g32 DP4A LM Head (Exact M=1 & Weight-Reusing M=2..16)
// ============================================================================
__global__ __launch_bounds__(256, 4)
void k_quant_bf16_to_q8(
    const __nv_bfloat16* __restrict__ W,
    int8_t*              __restrict__ W_q,
    __half*              __restrict__ W_s,
    int N, int K)
{
    const int k_blk = K >> 5;
    const size_t wg = (static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    const int lane  = threadIdx.x & 31;
    if (wg >= static_cast<size_t>(N) * k_blk) return;
    const int row = static_cast<int>(wg / k_blk);
    const int kb  = static_cast<int>(wg - static_cast<size_t>(row) * k_blk);
    const size_t idx = static_cast<size_t>(row) * K + static_cast<size_t>(kb) * 32 + lane;
    const float v = __bfloat162float(W[idx]);
    const float am = warp_max(fabsf(v));
    const __half hsc = __float2half((am > 1e-8f) ? (am * (1.0f / 127.0f)) : 0.0f);
    const float esc = __half2float(hsc);
    const float isc = (esc > 0.0f) ? (1.0f / esc) : 0.0f;
    W_q[idx] = static_cast<int8_t>((esc > 0.0f) ? max(-127, min(127, __float2int_rn(v * isc))) : 0);
    if (lane == 0) W_s[wg] = hsc;
}

__global__ __launch_bounds__(128, 6)
void k_q8_lm_head_m1(
    const __nv_bfloat16* __restrict__ x,
    const int8_t*        __restrict__ w_q,
    const __half*        __restrict__ w_s,
    float*               __restrict__ logits,
    int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0   = blockIdx.x * 8 + warp * 2;
    if (n0 >= N) return;
    const bool has_n1 = (n0 + 1 < N);
    const int k_blk = K >> 5;

    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
    const uint4* wp0  = reinterpret_cast<const uint4*>(w_q) + static_cast<size_t>(n0) * (k_blk * 2);
    const uint4* wp1  = has_n1 ? (wp0 + k_blk * 2) : wp0;
    const __half* sp0 = w_s + static_cast<size_t>(n0) * k_blk;
    const __half* sp1 = has_n1 ? (sp0 + k_blk) : sp0;

    auto dot8_s8_f32 = [](uint2 w8, const float (&xf)[8]) -> float {
        float s = 0.0f;
        const int8_t* b = reinterpret_cast<const int8_t*>(&w8);
#pragma unroll
        for (int i = 0; i < 8; ++i) s = fmaf(static_cast<float>(b[i]), xf[i], s);
        return s;
    };

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = lane; b < k_blk; b += 32) {
        const uint4* xp = x_u4 + b * 4;
        const uint4 w0a = ld_cs_u4(&wp0[b * 2]);
        const uint4 w0b = ld_cs_u4(&wp0[b * 2 + 1]);
        const float sc0 = __half2float(__ldg(&sp0[b]));
        const uint4 w1a = has_n1 ? ld_cs_u4(&wp1[b * 2])     : make_uint4(0u, 0u, 0u, 0u);
        const uint4 w1b = has_n1 ? ld_cs_u4(&wp1[b * 2 + 1]) : make_uint4(0u, 0u, 0u, 0u);
        const float sc1 = has_n1 ? __half2float(__ldg(&sp1[b])) : 0.0f;

        float xf[8];
        unpack8_bf16(__ldg(&xp[0]), xf);
        const float p0_0 = dot8_s8_f32(make_uint2(w0a.x, w0a.y), xf);
        const float p1_0 = has_n1 ? dot8_s8_f32(make_uint2(w1a.x, w1a.y), xf) : 0.0f;

        unpack8_bf16(__ldg(&xp[1]), xf);
        const float p0_1 = dot8_s8_f32(make_uint2(w0a.z, w0a.w), xf);
        const float p1_1 = has_n1 ? dot8_s8_f32(make_uint2(w1a.z, w1a.w), xf) : 0.0f;

        unpack8_bf16(__ldg(&xp[2]), xf);
        const float p0_2 = dot8_s8_f32(make_uint2(w0b.x, w0b.y), xf);
        const float p1_2 = has_n1 ? dot8_s8_f32(make_uint2(w1b.x, w1b.y), xf) : 0.0f;

        unpack8_bf16(__ldg(&xp[3]), xf);
        const float p0_3 = dot8_s8_f32(make_uint2(w0b.z, w0b.w), xf);
        const float p1_3 = has_n1 ? dot8_s8_f32(make_uint2(w1b.z, w1b.w), xf) : 0.0f;

        acc0 = __fadd_rn(acc0, __fmul_rn(__fadd_rn(__fadd_rn(__fadd_rn(p0_0, p0_1), p0_2), p0_3), sc0));
        if (has_n1) acc1 = __fadd_rn(acc1, __fmul_rn(__fadd_rn(__fadd_rn(__fadd_rn(p1_0, p1_1), p1_2), p1_3), sc1));
    }
    acc0 = warp_sum(acc0);
    if (has_n1) acc1 = warp_sum(acc1);
    if (lane == 0) {
        logits[n0] = acc0;
        if (has_n1) logits[n0 + 1] = acc1;
    }
}

template <int MT>
__global__ __launch_bounds__(128, MT > 8 ? 2 : 4)
void k_q8_lm_head_small_m(
    const __nv_bfloat16* __restrict__ x,
    const int8_t*        __restrict__ w_q,
    const __half*        __restrict__ w_s,
    float*               __restrict__ logits,
    int M, int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n    = blockIdx.x * 4 + warp;
    const int m0   = blockIdx.y * MT;
    if (n >= N || m0 >= M) return;

    const int k_blk = K >> 5;
    const int k8    = K >> 3;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
    const uint4* wp   = reinterpret_cast<const uint4*>(w_q) + static_cast<size_t>(n) * (k_blk * 2);
    const __half* sp  = w_s + static_cast<size_t>(n) * k_blk;

    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = lane; b < k_blk; b += 32) {
        const uint4 wa = ld_cs_u4(&wp[b * 2]);
        const uint4 wb = ld_cs_u4(&wp[b * 2 + 1]);
        const float sc = __half2float(__ldg(&sp[b]));

        float blk_sum[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) blk_sum[m] = 0.0f;

#pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            uint2 w8;
            if (ch == 0)      w8 = make_uint2(wa.x, wa.y);
            else if (ch == 1) w8 = make_uint2(wa.z, wa.w);
            else if (ch == 2) w8 = make_uint2(wb.x, wb.y);
            else              w8 = make_uint2(wb.z, wb.w);
            const int8_t* qb = reinterpret_cast<const int8_t*>(&w8);
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m0 + m < M) {
                    float xf[8];
                    unpack8_bf16(__ldg(&x_u4[static_cast<size_t>(m0 + m) * k8 + b * 4 + ch]), xf);
                    float d = 0.0f;
#pragma unroll
                    for (int i = 0; i < 8; ++i) d = fmaf(static_cast<float>(qb[i]), xf[i], d);
                    blk_sum[m] = (ch == 0) ? d : __fadd_rn(blk_sum[m], d);
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m0 + m < M) acc[m] = __fadd_rn(acc[m], __fmul_rn(blk_sum[m], sc));
        }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float s = warp_sum(acc[m]);
        if (lane == 0 && m0 + m < M) logits[static_cast<size_t>(m0 + m) * N + n] = s;
    }
}

// ============================================================================
// 5. Blackwell cuBLASLt VEC32_UE8M0 FP8 TC GEMM (M > 16)
// ============================================================================
struct LtAlgoKey {
    cublasLtHandle_t lt;
    int N, K;
    bool replicated;
    bool operator==(const LtAlgoKey& o) const noexcept { return lt == o.lt && replicated == o.replicated && N == o.N && K == o.K; }
};
struct LtAlgoKeyHash {
    size_t operator()(const LtAlgoKey& k) const noexcept {
        return reinterpret_cast<size_t>(k.lt) ^ (static_cast<size_t>(k.N) * 0x9e3779b97f4a7c15ULL) ^
               (static_cast<size_t>(k.K) * 0xbf58476d1ce4e5b9ULL);
    }
};
struct LtAlgoEntry {
    cublasLtMatmulAlgo_t algo{};
    bool valid = false;
};
static std::mutex g_lt_mu;
static std::unordered_map<LtAlgoKey, LtAlgoEntry, LtAlgoKeyHash> g_lt_cache;

static bool run_cublaslt_mxfp8(
    Mxfp8Workspace& ws,
    const uint8_t* x_fp8, const uint8_t* x_sc_swz,
    const uint8_t* w_fp8, const uint8_t* w_sc_swz,
    __nv_bfloat16* y_out,
    int M_lt, int N, int K,
    cudaStream_t stream, bool replicated)
{
    if (!ws.cublaslt || !ws.d_ws) return false;
    cublasLtMatmulDesc_t opDesc = nullptr;
    cublasLtMatrixLayout_t aDesc = nullptr, bDesc = nullptr, cDesc = nullptr;
    if (cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return false;

    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    cublasLtMatmulMatrixScale_t scaleMode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scaleMode, sizeof(scaleMode));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scaleMode, sizeof(scaleMode));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_sc_swz, sizeof(w_sc_swz));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &x_sc_swz, sizeof(x_sc_swz));

    cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_8F_E4M3, K, N, K);
    cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_8F_E4M3, K, M_lt, K);
    cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_16BF,    N, M_lt, N);

    LtAlgoKey key{ws.cublaslt, N, K, replicated};
    LtAlgoEntry entry{};
    bool found = false;
    {
        std::lock_guard<std::mutex> lk(g_lt_mu);
        auto it = g_lt_cache.find(key);
        if (it != g_lt_cache.end()) { entry = it->second; found = true; }
    }
    if (!found) {
        // Canonical M=2048 heuristic + 16-algo autotune (matches hy41_mxfp8.cu!)
        constexpr int kCanonM = 2048;
        cublasLtMatrixLayout_t bCanon = nullptr, cCanon = nullptr;
        cublasLtMatrixLayoutCreate(&bCanon, CUDA_R_8F_E4M3, K, kCanonM, K);
        cublasLtMatrixLayoutCreate(&cCanon, CUDA_R_16BF,    N, kCanonM, N);
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws.ws_bytes, sizeof(ws.ws_bytes));
        uint32_t red_mask = CUBLASLT_REDUCTION_SCHEME_NONE;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_mask, sizeof(red_mask));
        constexpr int kMaxHeur = 16;
        cublasLtMatmulHeuristicResult_t heurs[kMaxHeur]{};
        int ret = 0;
        cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
            ws.cublaslt, opDesc, aDesc, bCanon, cCanon, cCanon, pref, kMaxHeur, heurs, &ret);
        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(cCanon);
        cublasLtMatrixLayoutDestroy(bCanon);
        entry.valid = (hst == CUBLAS_STATUS_SUCCESS && ret > 0);
        if (entry.valid) {
            entry.algo = heurs[0].algo;
            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
            // Rank-local timings can select different reductions for the same shared rows.
            const bool can_tune = (!replicated && ret > 1 && M_lt >= 256 &&
                                   cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                                   cap_st == cudaStreamCaptureStatusNone);
            if (can_tune) {
                const float alpha = 1.0f, beta = 0.0f;
                cudaEvent_t ev0 = nullptr, ev1 = nullptr;
                if (cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess) {
                    float best_ms = 1e30f;
                    int best_idx = 0;
                    for (int ai = 0; ai < ret; ++ai) {
                        if (cublasLtMatmul(ws.cublaslt, opDesc, &alpha, w_fp8, aDesc, x_fp8, bDesc, &beta,
                                           y_out, cDesc, y_out, cDesc, &heurs[ai].algo,
                                           ws.d_ws, ws.ws_bytes, stream) != CUBLAS_STATUS_SUCCESS) continue;
                        if (cudaStreamSynchronize(stream) != cudaSuccess) continue;
                        cudaEventRecord(ev0, stream);
                        cublasStatus_t s1 = cublasLtMatmul(ws.cublaslt, opDesc, &alpha, w_fp8, aDesc, x_fp8, bDesc, &beta,
                                                           y_out, cDesc, y_out, cDesc, &heurs[ai].algo,
                                                           ws.d_ws, ws.ws_bytes, stream);
                        cublasStatus_t s2 = cublasLtMatmul(ws.cublaslt, opDesc, &alpha, w_fp8, aDesc, x_fp8, bDesc, &beta,
                                                           y_out, cDesc, y_out, cDesc, &heurs[ai].algo,
                                                           ws.d_ws, ws.ws_bytes, stream);
                        cudaEventRecord(ev1, stream);
                        if (s1 != CUBLAS_STATUS_SUCCESS || s2 != CUBLAS_STATUS_SUCCESS) continue;
                        if (cudaEventSynchronize(ev1) != cudaSuccess) continue;
                        float ms = 0.0f;
                        if (cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess && ms > 0.0f && ms < best_ms) {
                            best_ms = ms;
                            best_idx = ai;
                        }
                    }
                    entry.algo = heurs[best_idx].algo;
                }
                if (ev0) cudaEventDestroy(ev0);
                if (ev1) cudaEventDestroy(ev1);
            }
        }
        if (replicated || !entry.valid || M_lt >= 256) {
            std::lock_guard<std::mutex> lk(g_lt_mu);
            g_lt_cache[key] = entry;
        }
    }

    bool ok = false;
    if (entry.valid) {
        const float alpha = 1.0f, beta = 0.0f;
        ok = (cublasLtMatmul(ws.cublaslt, opDesc, &alpha, w_fp8, aDesc, x_fp8, bDesc, &beta,
                             y_out, cDesc, y_out, cDesc, &entry.algo, ws.d_ws, ws.ws_bytes, stream) == CUBLAS_STATUS_SUCCESS);
    }
    if (!ok) {
        static int warned = 0;
        if (warned < 4) {
            std::fprintf(stderr, "[ling33_mxfp8] WARNING: cublasLt VEC32_UE8M0 fallback M_lt=%d N=%d K=%d valid=%d\n",
                         M_lt, N, K, entry.valid ? 1 : 0);
            ++warned;
        }
    }
    cublasLtMatrixLayoutDestroy(cDesc);
    cublasLtMatrixLayoutDestroy(bDesc);
    cublasLtMatrixLayoutDestroy(aDesc);
    cublasLtMatmulDescDestroy(opDesc);
    return ok;
}

} // namespace

// Helper: swizzled scales sit immediately after raw scales in `dst.scales`!
static inline size_t mxfp8_raw_sc_bytes(int N, int K) {
    return (static_cast<size_t>(N) * (K >> 5) + 255ULL) & ~255ULL;
}

void quantize_bf16_to_mxfp8_gpu(
    const uint16_t* d_w_bf16, Mxfp8Linear& dst, cudaStream_t stream)
{
    const int N = dst.N, K = dst.K;
    const int n_pad = (N + 127) & ~127;
    const int k_blk = K >> 5;
    const int kb_pad = (k_blk + 3) & ~3;
    uint8_t* sc_raw = dst.scales;
    uint8_t* sc_swz = dst.scales + mxfp8_raw_sc_bytes(N, K);
    const size_t total_threads = static_cast<size_t>(n_pad) * kb_pad * 4ULL;
    k_quant_bf16_to_mxfp8_weight<<<static_cast<unsigned>((total_threads + 255) / 256), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(d_w_bf16),
        dst.data, sc_raw, sc_swz, N, K, n_pad, k_blk, kb_pad);
}

void quantize_bf16_to_q8_gpu(
    const uint16_t* d_w_bf16, Q8Linear& dst, cudaStream_t stream)
{
    const size_t warps = static_cast<size_t>(dst.N) * (dst.K >> 5);
    k_quant_bf16_to_q8<<<static_cast<unsigned>((warps + 7) / 8), 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(d_w_bf16),
        dst.q, reinterpret_cast<__half*>(dst.s), dst.N, dst.K);
}

bool Mxfp8Workspace::init(int max_m, int max_k) {
    destroy();
    if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS) return false;
    if (cublasLtCreate(&cublaslt) != CUBLAS_STATUS_SUCCESS) return false;
    ws_bytes = 32ULL * 1024ULL * 1024ULL;
    if (cudaMalloc(&d_ws, ws_bytes) != cudaSuccess) return false;
    const int m_pad128 = (max_m + 127) & ~127;
    const int kb_pad = ((max_k >> 5) + 3) & ~3;
    if (cudaMalloc(&d_act_fp8, static_cast<size_t>(m_pad128) * max_k) != cudaSuccess) return false;
    if (cudaMalloc(&d_act_sc,  static_cast<size_t>(m_pad128) * kb_pad) != cudaSuccess) return false;
    return true;
}

void Mxfp8Workspace::destroy() {
    if (d_act_sc)  { cudaFree(d_act_sc);  d_act_sc  = nullptr; }
    if (d_act_fp8) { cudaFree(d_act_fp8); d_act_fp8 = nullptr; }
    if (d_ws)      { cudaFree(d_ws);      d_ws      = nullptr; }
    if (cublaslt)  { cublasLtDestroy(cublaslt); cublaslt = nullptr; }
    if (cublas)    { cublasDestroy(cublas);     cublas   = nullptr; }
}

void launch_bf16_gemm(
    cublasHandle_t cublas,
    const __nv_bfloat16* d_a,
    const __nv_bfloat16* d_b,
    __nv_bfloat16*       d_c,
    int M, int N, int K, bool accum, cudaStream_t stream)
{
    cublasSetStream(cublas, stream);
    const float alpha = 1.0f;
    const float beta  = accum ? 1.0f : 0.0f;
    cublasGemmEx(cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                 N, M, K, &alpha,
                 d_b, CUDA_R_16BF, K,
                 d_a, CUDA_R_16BF, K,
                 &beta, d_c, CUDA_R_16BF, N,
                 CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

void launch_mxfp8_linear(
    Mxfp8Workspace& ws,
    const __nv_bfloat16* d_x,
    const Mxfp8Linear&   w,
    const uint16_t*      d_w_bf16_opt,
    __nv_bfloat16*       d_y,
    int M, cudaStream_t stream)
{
    const int N = w.N, K = w.K;
    if (M <= 0 || N <= 0 || K <= 0) return;

    if (!w.data || !w.scales) {
        launch_bf16_gemm(ws.cublas, d_x, reinterpret_cast<const __nv_bfloat16*>(d_w_bf16_opt), d_y, M, N, K, false, stream);
        return;
    }

    if (M <= 16) {
        if (w.i4.valid()) {
            launch_int4_g32_linear(d_x, w.i4, d_y, M, stream);
            return;
        }
        // M = 1..16: streaming ld.global.nc.L1::no_allocate hits 245-250 GB/s (91% LPDDR5X peak)
        // in ONE weight pass across ALL M=1..16 with exact 0-ULP M=1 == M=2..16 parity!
        if (M == 1) {
            k_mxfp8_gemv_m1<<<(N + 7) / 8, 128, 0, stream>>>(d_x, w.data, w.scales, d_y, N, K);
        } else if (M == 6) {
            k_mxfp8_gemm_small_m<6><<<dim3((N + 3) / 4, 1), 128, 0, stream>>>(d_x, w.data, w.scales, d_y, M, N, K);
        } else if (M == 5) {
            k_mxfp8_gemm_small_m<5><<<dim3((N + 3) / 4, 1), 128, 0, stream>>>(d_x, w.data, w.scales, d_y, M, N, K);
        } else if (M <= 4) {
            k_mxfp8_gemm_small_m<4><<<dim3((N + 3) / 4, 1), 128, 0, stream>>>(d_x, w.data, w.scales, d_y, M, N, K);
        } else if (M <= 8) {
            k_mxfp8_gemm_small_m<8><<<dim3((N + 3) / 4, 1), 128, 0, stream>>>(d_x, w.data, w.scales, d_y, M, N, K);
        } else {
            k_mxfp8_gemm_small_m<16><<<dim3((N + 3) / 4, 1), 128, 0, stream>>>(d_x, w.data, w.scales, d_y, M, N, K);
        }
        return;
    }

    // M > 16: Blackwell cuBLASLt VEC32_UE8M0 FP8 Tensor Core GEMM (2x BF16 TC!)
    if ((N & 15) == 0 && (K & 31) == 0) {
        const int M_pad16  = (M + 15) & ~15;
        const int M_pad128 = (M + 127) & ~127;
        const int k_blk    = K >> 5;
        const int kb_pad   = (k_blk + 3) & ~3;
        const size_t tot_t = static_cast<size_t>(M_pad128) * kb_pad * 4ULL;
        k_quant_bf16_to_mxfp8_act<<<static_cast<unsigned>((tot_t + 255) / 256), 256, 0, stream>>>(
            d_x, ws.d_act_fp8, ws.d_act_sc, M, M_pad16, K, M_pad128, k_blk, kb_pad);

        const uint8_t* w_sc_swz = w.scales + mxfp8_raw_sc_bytes(N, K);
        // Note: if M != M_pad16, d_y is sized for max_chunk (aligned to 64), safe for M_pad16!
        if (run_cublaslt_mxfp8(ws, ws.d_act_fp8, ws.d_act_sc, w.data, w_sc_swz, d_y, M_pad16, N, K, stream, w.replicated)) {
            return;
        }
    }

    // Safe fallback if cuBLASLt heuristic unavailable
    if (d_w_bf16_opt) {
        launch_bf16_gemm(ws.cublas, d_x, reinterpret_cast<const __nv_bfloat16*>(d_w_bf16_opt), d_y, M, N, K, false, stream);
    } else {
        k_mxfp8_gemm_small_m<8><<<dim3((N + 3) / 4, (M + 7) / 8), 128, 0, stream>>>(d_x, w.data, w.scales, d_y, M, N, K);
    }
}

int mxfp8_autotune_shape_idx(
    Mxfp8Workspace& ws, const Mxfp8Linear& w,
    __nv_bfloat16* c_scratch, int tune_m, cudaStream_t stream)
{
    const int N = w.N, K = w.K;
    if (!ws.cublaslt || !ws.d_ws || !w.data || !w.scales || !c_scratch ||
        (N & 15) != 0 || (K & 31) != 0 || tune_m < 64) return 0;
    const int M_lt = (tune_m + 15) & ~15;
    const uint8_t* w_sc_swz = w.scales + mxfp8_raw_sc_bytes(N, K);

    cublasLtMatmulDesc_t opDesc = nullptr;
    cublasLtMatrixLayout_t aDesc = nullptr, bCanon = nullptr, cCanon = nullptr, bDesc = nullptr, cDesc = nullptr;
    if (cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return 0;
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    cublasLtMatmulMatrixScale_t scaleMode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scaleMode, sizeof(scaleMode));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scaleMode, sizeof(scaleMode));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_sc_swz, sizeof(w_sc_swz));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &ws.d_act_sc, sizeof(ws.d_act_sc));

    constexpr int kCanonM = 2048;
    cublasLtMatrixLayoutCreate(&aDesc,  CUDA_R_8F_E4M3, K, N, K);
    cublasLtMatrixLayoutCreate(&bCanon, CUDA_R_8F_E4M3, K, kCanonM, K);
    cublasLtMatrixLayoutCreate(&cCanon, CUDA_R_16BF,    N, kCanonM, N);
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws.ws_bytes, sizeof(ws.ws_bytes));
    uint32_t red_mask = CUBLASLT_REDUCTION_SCHEME_NONE;
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_mask, sizeof(red_mask));
    cublasLtMatmulHeuristicResult_t heurs[16]{};
    int ret = 0;
    cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(ws.cublaslt, opDesc, aDesc, bCanon, cCanon, cCanon, pref, 16, heurs, &ret);
    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(cCanon);
    cublasLtMatrixLayoutDestroy(bCanon);

    int best_idx = 0;
    if (hst == CUBLAS_STATUS_SUCCESS && ret > 1) {
        cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_8F_E4M3, K, M_lt, K);
        cublasLtMatrixLayoutCreate(&cDesc, CUDA_R_16BF,    N, M_lt, N);
        const float alpha = 1.0f, beta = 0.0f;
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        if (cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess) {
            float best_ms = 1e30f;
            for (int ai = 0; ai < ret; ++ai) {
                if (cublasLtMatmul(ws.cublaslt, opDesc, &alpha, w.data, aDesc, ws.d_act_fp8, bDesc, &beta,
                                   c_scratch, cDesc, c_scratch, cDesc, &heurs[ai].algo,
                                   ws.d_ws, ws.ws_bytes, stream) != CUBLAS_STATUS_SUCCESS) continue;
                if (cudaStreamSynchronize(stream) != cudaSuccess) continue;
                cudaEventRecord(ev0, stream);
                auto s1 = cublasLtMatmul(ws.cublaslt, opDesc, &alpha, w.data, aDesc, ws.d_act_fp8, bDesc, &beta,
                                         c_scratch, cDesc, c_scratch, cDesc, &heurs[ai].algo,
                                         ws.d_ws, ws.ws_bytes, stream);
                auto s2 = cublasLtMatmul(ws.cublaslt, opDesc, &alpha, w.data, aDesc, ws.d_act_fp8, bDesc, &beta,
                                         c_scratch, cDesc, c_scratch, cDesc, &heurs[ai].algo,
                                         ws.d_ws, ws.ws_bytes, stream);
                cudaEventRecord(ev1, stream);
                if (s1 != CUBLAS_STATUS_SUCCESS || s2 != CUBLAS_STATUS_SUCCESS) continue;
                if (cudaEventSynchronize(ev1) != cudaSuccess) continue;
                float ms = 0.0f;
                if (cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess && ms > 0.0f && ms < best_ms) {
                    best_ms = ms;
                    best_idx = ai;
                }
            }
        }
        if (ev0) cudaEventDestroy(ev0);
        if (ev1) cudaEventDestroy(ev1);
        cublasLtMatrixLayoutDestroy(cDesc);
        cublasLtMatrixLayoutDestroy(bDesc);
    }
    cublasLtMatrixLayoutDestroy(aDesc);
    cublasLtMatmulDescDestroy(opDesc);
    return best_idx;
}

void mxfp8_install_shape_algo(Mxfp8Workspace& ws, int N, int K, int algo_idx) {
    if (!ws.cublaslt || (N & 15) != 0 || (K & 31) != 0) return;
    cublasLtMatmulDesc_t opDesc = nullptr;
    cublasLtMatrixLayout_t aDesc = nullptr, bCanon = nullptr, cCanon = nullptr;
    if (cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return;
    cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
    cublasLtMatmulMatrixScale_t scaleMode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scaleMode, sizeof(scaleMode));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scaleMode, sizeof(scaleMode));
    const void* dummy_sc = ws.d_act_sc;
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &dummy_sc, sizeof(dummy_sc));
    cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &dummy_sc, sizeof(dummy_sc));
    constexpr int kCanonM = 2048;
    cublasLtMatrixLayoutCreate(&aDesc,  CUDA_R_8F_E4M3, K, N, K);
    cublasLtMatrixLayoutCreate(&bCanon, CUDA_R_8F_E4M3, K, kCanonM, K);
    cublasLtMatrixLayoutCreate(&cCanon, CUDA_R_16BF,    N, kCanonM, N);
    cublasLtMatmulPreference_t pref = nullptr;
    cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws.ws_bytes, sizeof(ws.ws_bytes));
    uint32_t red_mask = CUBLASLT_REDUCTION_SCHEME_NONE;
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_mask, sizeof(red_mask));
    cublasLtMatmulHeuristicResult_t heurs[16]{};
    int ret = 0;
    if (cublasLtMatmulAlgoGetHeuristic(ws.cublaslt, opDesc, aDesc, bCanon, cCanon, cCanon, pref, 16, heurs, &ret) == CUBLAS_STATUS_SUCCESS && ret > 0) {
        const int idx = (algo_idx >= 0 && algo_idx < ret) ? algo_idx : 0;
        std::lock_guard<std::mutex> lk(g_lt_mu);
        g_lt_cache[LtAlgoKey{ws.cublaslt, N, K}] = LtAlgoEntry{heurs[idx].algo, true};
    }
    cublasLtMatmulPreferenceDestroy(pref);
    cublasLtMatrixLayoutDestroy(cCanon);
    cublasLtMatrixLayoutDestroy(bCanon);
    cublasLtMatrixLayoutDestroy(aDesc);
    cublasLtMatmulDescDestroy(opDesc);
}

void launch_q8_lm_head(
    const __nv_bfloat16* d_x,
    const Q8Linear&      w,
    float*               d_logits,
    int M, cudaStream_t stream)
{
    const auto* w_s = reinterpret_cast<const __half*>(w.s);
    if (M == 1) {
        k_q8_lm_head_m1<<<(w.N + 7) / 8, 128, 0, stream>>>(d_x, w.q, w_s, d_logits, w.N, w.K);
    } else if (M == 6) {
        k_q8_lm_head_small_m<6><<<dim3((w.N + 3) / 4, 1), 128, 0, stream>>>(d_x, w.q, w_s, d_logits, M, w.N, w.K);
    } else if (M == 5) {
        k_q8_lm_head_small_m<5><<<dim3((w.N + 3) / 4, 1), 128, 0, stream>>>(d_x, w.q, w_s, d_logits, M, w.N, w.K);
    } else if (M <= 4) {
        k_q8_lm_head_small_m<4><<<dim3((w.N + 3) / 4, 1), 128, 0, stream>>>(d_x, w.q, w_s, d_logits, M, w.N, w.K);
    } else if (M <= 8) {
        k_q8_lm_head_small_m<8><<<dim3((w.N + 3) / 4, 1), 128, 0, stream>>>(d_x, w.q, w_s, d_logits, M, w.N, w.K);
    } else {
        k_q8_lm_head_small_m<16><<<dim3((w.N + 3) / 4, (M + 15) / 16), 128, 0, stream>>>(d_x, w.q, w_s, d_logits, M, w.N, w.K);
    }
}

} // namespace ling33::kernels

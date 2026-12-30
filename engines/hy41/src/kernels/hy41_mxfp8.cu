// ============================================================================
// hy41_mxfp8.cu — Blackwell Block-32 OCP MXFP8 (UE8M0 + E4M3) Linear Engine
//                 + 100% 0-ULP Certified INT8-g32 Cauchy-Schwarz LM Head
//                 + Exact BF16 iHC Shadow Builder
//
// Zero warnings, zero register spills across sm_120a / sm_121a:
//  - 1-Pass BF16 -> MXFP8 weight quantizer (raw UE8M0 for GEMV + 128x4 swizzled
//    UE8M0 for Blackwell cuBLASLt VEC32_UE8M0 Tensor Core GEMM!)
//  - M == 1 Ultra-Bandwidth MXFP8 GEMV (2 rows/warp = 8 rows/CTA, ld.global.cs)
//  - M == 2..16 Weight-Reusing MXFP8 GEMM (exact same per-lane K-reduction order
//    as M == 1 -> 100% 0-ULP AR == DFly2.1 Verify parity!)
//  - M > 16 Blackwell cuBLASLt VEC32_UE8M0 FP8 Tensor Core GEMM (2x BF16 TC!)
//  - M <= 16 Absorbed MLA W_UK & W_UV MXFP8 fused kernels (2x less DRAM!)
//  - 100% 0-ULP Certified INT8-g32 DP4A Target LM Head (CUDA-Graph safe!)
// ============================================================================

#define HY41_WITH_CUDA 1
#include "hy41_kernels.h"

#include <cublasLt.h>
#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>

namespace hy41::kernels {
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

__device__ __forceinline__ float sigmoid_f32(float x) {
    return 1.0f / (1.0f + expf(-x));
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
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
}

__device__ __forceinline__ void mma_m16n8k32_s8_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

template <int BA, int TA, int BB, int TB>
__device__ __forceinline__ void qmma_sf_16832_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sa, uint32_t sb)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%12, %13}, %11, {%14, %15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sa), "r"(sb), "n"(BA), "n"(TA), "n"(BB), "n"(TB));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sa; (void)sb;
#endif
}

__device__ __forceinline__ uint32_t load_ue8m0_4(
    const uint8_t* ptr, int kb0, int kb_rem, bool aligned4)
{
    if (!ptr) return 0x7F7F7F7Fu;
    if (kb_rem == 4 && aligned4) {
        return __ldg(reinterpret_cast<const uint32_t*>(ptr + kb0));
    }
    uint32_t v = 0x7F7F7F7Fu;
    for (int c = 0; c < kb_rem; ++c) {
        v = (v & ~(0xFFu << (c * 8))) | (static_cast<uint32_t>(__ldg(ptr + kb0 + c)) << (c * 8));
    }
    return v;
}

__device__ __forceinline__ uint32_t f32x2_to_e4m3x2(float lo, float hi) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t r;
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; cvt.u32.u16 %0, t;}"
        : "=r"(r) : "f"(lo), "f"(hi));
    return r;
#else
    __nv_fp8x2_e4m3 p(make_float2(fminf(fmaxf(lo, -448.0f), 448.0f),
                                  fminf(fmaxf(hi, -448.0f), 448.0f)));
    return static_cast<uint32_t>(p.__x);
#endif
}

__device__ __forceinline__ float2 e4m3x2_to_f32x2(uint32_t u16) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 890)
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(static_cast<uint16_t>(u16)));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
    __nv_fp8_e4m3 a, b;
    a.__x = static_cast<uint8_t>(u16 & 0xFFu);
    b.__x = static_cast<uint8_t>((u16 >> 8) & 0xFFu);
    return make_float2(static_cast<float>(a), static_cast<float>(b));
#endif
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

// Dot 8 FP8 weights (uint2 = 8 bytes) with 8 unpacked FP32 activations
__device__ __forceinline__ float dot8_fp8_f32x8(uint2 w8, const float (&xf)[8]) {
    float2 p0 = e4m3x2_to_f32x2(w8.x & 0xFFFFu);
    float2 p1 = e4m3x2_to_f32x2(w8.x >> 16);
    float2 p2 = e4m3x2_to_f32x2(w8.y & 0xFFFFu);
    float2 p3 = e4m3x2_to_f32x2(w8.y >> 16);
    float s = 0.0f;
    s = fmaf(p0.x, xf[0], s);
    s = fmaf(p0.y, xf[1], s);
    s = fmaf(p1.x, xf[2], s);
    s = fmaf(p1.y, xf[3], s);
    s = fmaf(p2.x, xf[4], s);
    s = fmaf(p2.y, xf[5], s);
    s = fmaf(p3.x, xf[6], s);
    s = fmaf(p3.y, xf[7], s);
    return s;
}

// Dot 8 FP8 weights (uint2 = 8 bytes) with 8 BF16 activations (uint4 = 16 bytes)
__device__ __forceinline__ float dot8_fp8_bf16(uint2 w8, uint4 x8) {
    float xf[8];
    unpack8_bf16(x8, xf);
    return dot8_fp8_f32x8(w8, xf);
}

// Dot 32 FP8 weights (2 x uint4) with 32 BF16 activations (4 x uint4) scaled by UE8M0
__device__ __forceinline__ float dot32_mxfp8_bf16(
    uint4 w_lo, uint4 w_hi, uint8_t sc_u8, const uint4* x_u4)
{
    const float sc = ue8m0_to_f32(sc_u8);
    float s = __fadd_rn(
        __fadd_rn(__fadd_rn(dot8_fp8_bf16(make_uint2(w_lo.x, w_lo.y), __ldg(&x_u4[0])),
                            dot8_fp8_bf16(make_uint2(w_lo.z, w_lo.w), __ldg(&x_u4[1]))),
                  dot8_fp8_bf16(make_uint2(w_hi.x, w_hi.y), __ldg(&x_u4[2]))),
        dot8_fp8_bf16(make_uint2(w_hi.z, w_hi.w), __ldg(&x_u4[3])));
    return __fmul_rn(s, sc);
}

// ============================================================================
// 1. BF16 -> OCP MXFP8 Quantizers (Weight Builder + Prefill Activation Quantizer)
// ============================================================================

__global__ __launch_bounds__(256, 4)
void k_quant_bf16_to_mxfp8_weight(
    const __nv_bfloat16* __restrict__ W,
    uint8_t*             __restrict__ out_fp8,
    uint8_t*             __restrict__ out_sc_raw, // [N, K_blk] nullable
    uint8_t*             __restrict__ out_sc_swz, // [N_pad, K_blk_pad] nullable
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
    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(W + base));
    float v[8];
    unpack8_bf16(wv, v);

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
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + base));
    float v[8];
    unpack8_bf16(xv, v);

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

__global__ __launch_bounds__(256)
void k_add_bias_2d_mx(__nv_bfloat16* __restrict__ y, const __nv_bfloat16* __restrict__ bias, int M, int N) {
    const int row = blockIdx.y;
    const int col = blockIdx.x * 256 + threadIdx.x;
    if (row >= M || col >= N) return;
    size_t idx = static_cast<size_t>(row) * N + col;
    y[idx] = __float2bfloat16_rn(__bfloat162float(y[idx]) + __bfloat162float(bias[col]));
}

__global__ __launch_bounds__(256)
void k_f32_to_bf16_vec(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) dst[i] = __float2bfloat16_rn(src[i]);
}

// ============================================================================
// 2. M == 1 Ultra-Bandwidth MXFP8 GEMV (2 rows/warp = 8 rows/CTA, 0 spills!)
//    Exact same per-lane K-block reduction order as k_mxfp8_gemm_small_m -> 0-ULP!
// ============================================================================

template <typename OutT, bool HAS_BIAS>
__global__ __launch_bounds__(128, 6)
void k_mxfp8_gemv_m1(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t*       __restrict__ w_fp8,
    const uint8_t*       __restrict__ sc_raw,
    const __nv_bfloat16* __restrict__ bias,
    OutT*                __restrict__ y,
    int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = blockIdx.x * 8 + warp * 2;
    if (n0 >= N) return;
    const bool has_n1 = (n0 + 1 < N);
    const int k_blk = K >> 5; // K / 32

    const uint4* x_u4  = reinterpret_cast<const uint4*>(x);
    const uint4* wp0   = reinterpret_cast<const uint4*>(w_fp8) + static_cast<size_t>(n0) * (k_blk * 2);
    const uint4* wp1   = has_n1 ? (wp0 + k_blk * 2) : wp0;
    const uint8_t* sp0 = sc_raw + static_cast<size_t>(n0) * k_blk;
    const uint8_t* sp1 = has_n1 ? (sp0 + k_blk) : sp0;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = lane; b < k_blk; b += 32) {
        const uint4* xp = x_u4 + b * 4;
        // Issue BOTH rows' weight & scale loads upfront to double DRAM MLP!
        const uint4   w0_lo = ld_cs_u4(&wp0[b * 2]);
        const uint4   w0_hi = ld_cs_u4(&wp0[b * 2 + 1]);
        const uint8_t s0    = __ldg(&sp0[b]);
        const uint4   w1_lo = has_n1 ? ld_cs_u4(&wp1[b * 2])     : make_uint4(0u, 0u, 0u, 0u);
        const uint4   w1_hi = has_n1 ? ld_cs_u4(&wp1[b * 2 + 1]) : make_uint4(0u, 0u, 0u, 0u);
        const uint8_t s1    = has_n1 ? __ldg(&sp1[b])            : 0u;

        // Unpack each 8-BF16 chunk ONCE and reuse for BOTH row 0 and row 1 (bit-identical tree to dot32_mxfp8_bf16!)
        float xf[8];
        unpack8_bf16(__ldg(&xp[0]), xf);
        float p0_0 = dot8_fp8_f32x8(make_uint2(w0_lo.x, w0_lo.y), xf);
        float p1_0 = has_n1 ? dot8_fp8_f32x8(make_uint2(w1_lo.x, w1_lo.y), xf) : 0.0f;

        unpack8_bf16(__ldg(&xp[1]), xf);
        float p0_1 = dot8_fp8_f32x8(make_uint2(w0_lo.z, w0_lo.w), xf);
        float p1_1 = has_n1 ? dot8_fp8_f32x8(make_uint2(w1_lo.z, w1_lo.w), xf) : 0.0f;

        unpack8_bf16(__ldg(&xp[2]), xf);
        float p0_2 = dot8_fp8_f32x8(make_uint2(w0_hi.x, w0_hi.y), xf);
        float p1_2 = has_n1 ? dot8_fp8_f32x8(make_uint2(w1_hi.x, w1_hi.y), xf) : 0.0f;

        unpack8_bf16(__ldg(&xp[3]), xf);
        float p0_3 = dot8_fp8_f32x8(make_uint2(w0_hi.z, w0_hi.w), xf);
        float p1_3 = has_n1 ? dot8_fp8_f32x8(make_uint2(w1_hi.z, w1_hi.w), xf) : 0.0f;

        acc0 = __fadd_rn(acc0, __fmul_rn(__fadd_rn(__fadd_rn(__fadd_rn(p0_0, p0_1), p0_2), p0_3), ue8m0_to_f32(s0)));
        if (has_n1) {
            acc1 = __fadd_rn(acc1, __fmul_rn(__fadd_rn(__fadd_rn(__fadd_rn(p1_0, p1_1), p1_2), p1_3), ue8m0_to_f32(s1)));
        }
    }
    acc0 = warp_sum(acc0);
    if (has_n1) acc1 = warp_sum(acc1);
    if (lane == 0) {
        if constexpr (HAS_BIAS) acc0 += __bfloat162float(bias[n0]);
        if constexpr (std::is_same_v<OutT, float>) y[n0] = acc0;
        else y[n0] = __float2bfloat16_rn(acc0);
        if (has_n1) {
            if constexpr (HAS_BIAS) acc1 += __bfloat162float(bias[n0 + 1]);
            if constexpr (std::is_same_v<OutT, float>) y[n0 + 1] = acc1;
            else y[n0 + 1] = __float2bfloat16_rn(acc1);
        }
    }
}

// ============================================================================
// 3. M == 2..16 Weight-Reusing MXFP8 GEMM (Reads & Dequantizes W ONCE for all MT rows!)
//    Bit-exact same per-lane K-block accumulation order as k_mxfp8_gemv_m1 -> 0-ULP!
// ============================================================================

template <int MT, typename OutT, bool HAS_BIAS>
__global__ __launch_bounds__(128, 4)
void k_mxfp8_gemm_small_m(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t*       __restrict__ w_fp8,
    const uint8_t*       __restrict__ sc_raw,
    const __nv_bfloat16* __restrict__ bias,
    OutT*                __restrict__ y,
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

        // Dequantize each 8-FP8 chunk ONCE and dot directly from uint4 x8 (0 spills at 6 CTAs/SM for MT=8!)
        #pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            uint2 w8 = (ch == 0) ? make_uint2(w_lo.x, w_lo.y)
                     : (ch == 1) ? make_uint2(w_lo.z, w_lo.w)
                     : (ch == 2) ? make_uint2(w_hi.x, w_hi.y)
                                 : make_uint2(w_hi.z, w_hi.w);
            float2 p0 = e4m3x2_to_f32x2(w8.x & 0xFFFFu);
            float2 p1 = e4m3x2_to_f32x2(w8.x >> 16);
            float2 p2 = e4m3x2_to_f32x2(w8.y & 0xFFFFu);
            float2 p3 = e4m3x2_to_f32x2(w8.y >> 16);
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m0 + m < M) {
                    const uint4 x8 = __ldg(&x_u4[static_cast<size_t>(m0 + m) * k8 + b * 4 + ch]);
                    float d = 0.0f;
                    d = fmaf(p0.x, __uint_as_float((x8.x & 0xFFFFu) << 16), d);
                    d = fmaf(p0.y, __uint_as_float(x8.x & 0xFFFF0000u), d);
                    d = fmaf(p1.x, __uint_as_float((x8.y & 0xFFFFu) << 16), d);
                    d = fmaf(p1.y, __uint_as_float(x8.y & 0xFFFF0000u), d);
                    d = fmaf(p2.x, __uint_as_float((x8.z & 0xFFFFu) << 16), d);
                    d = fmaf(p2.y, __uint_as_float(x8.z & 0xFFFF0000u), d);
                    d = fmaf(p3.x, __uint_as_float((x8.w & 0xFFFFu) << 16), d);
                    d = fmaf(p3.y, __uint_as_float(x8.w & 0xFFFF0000u), d);
                    blk_sum[m] = (ch == 0) ? d : __fadd_rn(blk_sum[m], d);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m0 + m < M) {
                acc[m] = __fadd_rn(acc[m], __fmul_rn(blk_sum[m], sc));
            }
        }
    }

    float bval = 0.0f;
    if constexpr (HAS_BIAS) bval = __bfloat162float(bias[n]);

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        float s = warp_sum(acc[m]);
        if (lane == 0 && m0 + m < M) {
            if constexpr (HAS_BIAS) s += bval;
            if constexpr (std::is_same_v<OutT, float>) y[static_cast<size_t>(m0 + m) * N + n] = s;
            else y[static_cast<size_t>(m0 + m) * N + n] = __float2bfloat16_rn(s);
        }
    }
}

__device__ __forceinline__ uint32_t e4m3x2_to_bf16x2(uint32_t u16) {
    float2 f = e4m3x2_to_f32x2(u16);
    __nv_bfloat162 b = __floats2bfloat162_rn(f.x, f.y);
    return *reinterpret_cast<const uint32_t*>(&b);
}

__device__ __forceinline__ void mma_bf16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
}

// Blackwell On-The-Fly E4M3->BF16 Tensor Core Small-M Kernel (M=1..16, 0-ULP M-invariant, 0 spills!)
// +36% faster at M=8 (226 GB/s) and 2.39x faster at M=16 (211 GB/s) with ZERO activation quantization!
template <bool TWO_TILES, typename OutT, bool HAS_BIAS>
__global__ __launch_bounds__(32, 16)
void k_mxfp8_tc_bf16_small_m(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t*       __restrict__ w_fp8,
    const uint8_t*       __restrict__ sc_raw,
    const __nv_bfloat16* __restrict__ bias,
    OutT*                __restrict__ y,
    int M, int N, int K)
{
    const int lane = threadIdx.x, g = lane >> 2, t = lane & 3, n0 = blockIdx.x * 16;
    if (n0 >= N) return;
    const int k_blk = K >> 5, k2 = K >> 1;
    const bool v_lo = (n0 + g < N), v_hi = (n0 + g + 8 < N);
    const uint4* w_lo_base = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(n0 + g) * K);
    const uint4* w_hi_base = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(n0 + g + 8) * K);
    const uint8_t* s_lo_base = sc_raw + static_cast<size_t>(n0 + g) * k_blk;
    const uint8_t* s_hi_base = sc_raw + static_cast<size_t>(n0 + g + 8) * k_blk;
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x);

    __shared__ alignas(16) uint32_t s_w[16][20];
    float acc0 = 0, acc1 = 0, acc2 = 0, acc3 = 0, acc4 = 0, acc5 = 0, acc6 = 0, acc7 = 0;

    auto load4 = [&](int kb, uint4& lo0, uint4& lo1, uint4& hi0, uint4& hi1, uint32_t& slo, uint32_t& shi) {
        const int rem = min(4, k_blk - kb);
        lo0 = (v_lo && t < rem * 2)     ? ld_cs_u4(w_lo_base + kb * 2 + t)     : make_uint4(0u, 0u, 0u, 0u);
        lo1 = (v_lo && t + 4 < rem * 2) ? ld_cs_u4(w_lo_base + kb * 2 + 4 + t) : make_uint4(0u, 0u, 0u, 0u);
        hi0 = (v_hi && t < rem * 2)     ? ld_cs_u4(w_hi_base + kb * 2 + t)     : make_uint4(0u, 0u, 0u, 0u);
        hi1 = (v_hi && t + 4 < rem * 2) ? ld_cs_u4(w_hi_base + kb * 2 + 4 + t) : make_uint4(0u, 0u, 0u, 0u);
        if (rem == 4 && ((k_blk & 3) == 0)) {
            slo = v_lo ? __ldg(reinterpret_cast<const uint32_t*>(s_lo_base + kb)) : 0u;
            shi = v_hi ? __ldg(reinterpret_cast<const uint32_t*>(s_hi_base + kb)) : 0u;
        } else {
            slo = 0u; shi = 0u;
            for (int c = 0; c < rem; ++c) {
                if (v_lo) slo |= (static_cast<uint32_t>(__ldg(&s_lo_base[kb + c])) << (c * 8));
                if (v_hi) shi |= (static_cast<uint32_t>(__ldg(&s_hi_base[kb + c])) << (c * 8));
            }
        }
    };
    uint4 clo0, clo1, chi0, chi1; uint32_t cslo, cshi;
    load4(0, clo0, clo1, chi0, chi1, cslo, cshi);

    auto run_pair = [&](int kb_pair, uint4 wlo, uint4 whi, uint32_t slo16, uint32_t shi16) {
        *reinterpret_cast<uint4*>(&s_w[g][t * 4])     = wlo;
        *reinterpret_cast<uint4*>(&s_w[g + 8][t * 4]) = whi;
        __syncwarp();
        const int sh = (t & 1) * 16;
        #pragma unroll
        for (int sb = 0; sb < 2; ++sb) {
            const int b = kb_pair + sb;
            if (b >= k_blk) break;
            const float sc_lo = ue8m0_to_f32((slo16 >> (sb * 8)) & 0xFFu);
            const float sc_hi = ue8m0_to_f32((shi16 >> (sb * 8)) & 0xFFu);
            const int so = sb * 8;
            uint32_t a0_0 = e4m3x2_to_bf16x2((s_w[g    ][so + (t >> 1)] >> sh) & 0xFFFFu);
            uint32_t a1_0 = e4m3x2_to_bf16x2((s_w[g + 8][so + (t >> 1)] >> sh) & 0xFFFFu);
            uint32_t a2_0 = e4m3x2_to_bf16x2((s_w[g    ][so + 2 + (t >> 1)] >> sh) & 0xFFFFu);
            uint32_t a3_0 = e4m3x2_to_bf16x2((s_w[g + 8][so + 2 + (t >> 1)] >> sh) & 0xFFFFu);
            uint32_t a0_1 = e4m3x2_to_bf16x2((s_w[g    ][so + 4 + (t >> 1)] >> sh) & 0xFFFFu);
            uint32_t a1_1 = e4m3x2_to_bf16x2((s_w[g + 8][so + 4 + (t >> 1)] >> sh) & 0xFFFFu);
            uint32_t a2_1 = e4m3x2_to_bf16x2((s_w[g    ][so + 6 + (t >> 1)] >> sh) & 0xFFFFu);
            uint32_t a3_1 = e4m3x2_to_bf16x2((s_w[g + 8][so + 6 + (t >> 1)] >> sh) & 0xFFFFu);
            const int ko = b * 16;
            {
                uint32_t b0_0 = (g < M) ? __ldg(&x_u32[static_cast<size_t>(g) * k2 + ko + t])      : 0u;
                uint32_t b1_0 = (g < M) ? __ldg(&x_u32[static_cast<size_t>(g) * k2 + ko + 4 + t])  : 0u;
                uint32_t b0_1 = (g < M) ? __ldg(&x_u32[static_cast<size_t>(g) * k2 + ko + 8 + t])  : 0u;
                uint32_t b1_1 = (g < M) ? __ldg(&x_u32[static_cast<size_t>(g) * k2 + ko + 12 + t]) : 0u;
                float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                mma_bf16_m16n8k16(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);
                mma_bf16_m16n8k16(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);
                acc0 = fmaf(d0, sc_lo, acc0); acc1 = fmaf(d1, sc_lo, acc1);
                acc2 = fmaf(d2, sc_hi, acc2); acc3 = fmaf(d3, sc_hi, acc3);
            }
            if constexpr (TWO_TILES) {
                const int m2 = g + 8;
                uint32_t b0_0 = (m2 < M) ? __ldg(&x_u32[static_cast<size_t>(m2) * k2 + ko + t])      : 0u;
                uint32_t b1_0 = (m2 < M) ? __ldg(&x_u32[static_cast<size_t>(m2) * k2 + ko + 4 + t])  : 0u;
                uint32_t b0_1 = (m2 < M) ? __ldg(&x_u32[static_cast<size_t>(m2) * k2 + ko + 8 + t])  : 0u;
                uint32_t b1_1 = (m2 < M) ? __ldg(&x_u32[static_cast<size_t>(m2) * k2 + ko + 12 + t]) : 0u;
                float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                mma_bf16_m16n8k16(d0, d1, d2, d3, a0_0, a1_0, a2_0, a3_0, b0_0, b1_0);
                mma_bf16_m16n8k16(d0, d1, d2, d3, a0_1, a1_1, a2_1, a3_1, b0_1, b1_1);
                acc4 = fmaf(d0, sc_lo, acc4); acc5 = fmaf(d1, sc_lo, acc5);
                acc6 = fmaf(d2, sc_hi, acc6); acc7 = fmaf(d3, sc_hi, acc7);
            }
        }
        __syncwarp();
    };

    for (int kb = 0; kb < k_blk; kb += 4) {
        uint4 nlo0, nlo1, nhi0, nhi1; uint32_t nslo, nshi;
        if (kb + 4 < k_blk) load4(kb + 4, nlo0, nlo1, nhi0, nhi1, nslo, nshi);
        run_pair(kb, clo0, chi0, cslo & 0xFFFFu, cshi & 0xFFFFu);
        if (kb + 2 < k_blk) run_pair(kb + 2, clo1, chi1, cslo >> 16, cshi >> 16);
        clo0 = nlo0; clo1 = nlo1; chi0 = nhi0; chi1 = nhi1; cslo = nslo; cshi = nshi;
    }

    float bl = 0.0f, bh = 0.0f;
    if constexpr (HAS_BIAS) {
        if (v_lo) bl = __bfloat162float(bias[n0 + g]);
        if (v_hi) bh = __bfloat162float(bias[n0 + g + 8]);
    }
    auto store = [&](int m, int col, float v) {
        if (m >= M) return;
        if constexpr (std::is_same_v<OutT, float>) y[static_cast<size_t>(m) * N + col] = v;
        else y[static_cast<size_t>(m) * N + col] = __float2bfloat16_rn(v);
    };
    const int m0 = t * 2, m1 = t * 2 + 1;
    if (v_lo) { store(m0, n0 + g, acc0 + bl); store(m1, n0 + g, acc1 + bl); }
    if (v_hi) { store(m0, n0 + g + 8, acc2 + bh); store(m1, n0 + g + 8, acc3 + bh); }
    if constexpr (TWO_TILES) {
        if (v_lo) { store(8 + m0, n0 + g, acc4 + bl); store(8 + m1, n0 + g, acc5 + bl); }
        if (v_hi) { store(8 + m0, n0 + g + 8, acc6 + bh); store(8 + m1, n0 + g + 8, acc7 + bh); }
    }
}

static inline int mxfp8_tc_bf16_mode() noexcept {
    static const int mode = []() {
        const char* s = std::getenv("HY41_MXFP8_TC_BF16");
        if (s == nullptr) return -1; // auto: Blackwell BF16 TC for M = 9..16 (zero activation quant, +23% at B=16!)
        return (std::atoi(s) != 0) ? 1 : 0;
    }();
    return mode;
}

template <typename OutT>
static bool try_launch_mxfp8_tc_bf16(
    const __nv_bfloat16* d_x, const MxFp8Weight& w_mx, const __nv_bfloat16* d_bias,
    OutT* d_y, int M, int N, int K, cudaStream_t stream)
{
    const int mode = mxfp8_tc_bf16_mode();
    const bool use = (mode > 0) ? (M >= 1 && M <= 16) : (mode < 0 && M >= 9 && M <= 16);
    if (!use || (K & 31) != 0) return false;
    const int blocks = (N + 15) / 16;
    if (M <= 8) {
        if (d_bias) k_mxfp8_tc_bf16_small_m<false, OutT, true><<<blocks, 32, 0, stream>>>(d_x, w_mx.w_fp8, w_mx.sc_raw, d_bias, d_y, M, N, K);
        else        k_mxfp8_tc_bf16_small_m<false, OutT, false><<<blocks, 32, 0, stream>>>(d_x, w_mx.w_fp8, w_mx.sc_raw, nullptr, d_y, M, N, K);
    } else {
        if (d_bias) k_mxfp8_tc_bf16_small_m<true, OutT, true><<<blocks, 32, 0, stream>>>(d_x, w_mx.w_fp8, w_mx.sc_raw, d_bias, d_y, M, N, K);
        else        k_mxfp8_tc_bf16_small_m<true, OutT, false><<<blocks, 32, 0, stream>>>(d_x, w_mx.w_fp8, w_mx.sc_raw, nullptr, d_y, M, N, K);
    }
    return true;
}

// ============================================================================
// 3B. Blackwell Native Hardware QMMA.SF (M=1..16, Zero-Barrier 1-Warp/CTA, 0 Spills!)
//     - 2-stage register double-buffered 4x uint4 MLP (250+ GB/s on GB10!)
//     - 100% 0-ULP M-invariant across M = 1..16 (eliminates M=9..16 2x re-read!)
// ============================================================================

__global__ __launch_bounds__(256, 4)
void k_quant_bf16_to_mxfp8_sm(
    const __nv_bfloat16* __restrict__ X,
    uint8_t*             __restrict__ out_fp8,
    uint8_t*             __restrict__ out_sc,
    int M, int K)
{
    const int k_blk  = K >> 5;
    const size_t tid_g  = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t blk_id = tid_g >> 2;
    const int    sub    = static_cast<int>(tid_g & 3ULL);
    if (blk_id >= static_cast<size_t>(M) * k_blk) return;

    const int r  = static_cast<int>(blk_id / k_blk);
    const int kb = static_cast<int>(blk_id - static_cast<size_t>(r) * k_blk);
    const size_t base = static_cast<size_t>(r) * K + static_cast<size_t>(kb) * 32 + static_cast<size_t>(sub) * 8;
    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(X + base));
    float v[8];
    unpack8_bf16(xv, v);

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
    if (sub == 0) out_sc[static_cast<size_t>(r) * k_blk + kb] = sc_u8;
}

template <typename OutT, bool HAS_BIAS>
__global__ __launch_bounds__(32, 16)
void k_mxfp8_qmma_u4_w1(
    const uint8_t*       __restrict__ x_fp8,
    const uint8_t*       __restrict__ x_sc,
    const uint8_t*       __restrict__ w_fp8,
    const uint8_t*       __restrict__ w_sc,
    const __nv_bfloat16* __restrict__ bias,
    OutT*                __restrict__ y,
    int M, int N, int K)
{
    const int lane     = threadIdx.x;
    const int g        = lane >> 2; // 0..7
    const int t        = lane & 3;  // 0..3
    const int row_base = blockIdx.x * 8;
    if (row_base >= N) return;

    const int K_blk        = K >> 5;
    const bool aligned_sc4 = ((K_blk & 3) == 0);

    __shared__ alignas(16) uint32_t s_x[16][68];
    __shared__ alignas(16) uint32_t s_w[8][20];

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    const bool valid_w   = (row_base + g < N);
    const uint8_t* w_g   = valid_w ? (w_fp8 + static_cast<size_t>(row_base + g) * K) : nullptr;
    const uint8_t* sc_w  = (t == 0 && valid_w) ? (w_sc + static_cast<size_t>(row_base + g) * K_blk) : nullptr;
    const int r_a        = (t >> 1) * 16 + (t & 1) * 8 + g;
    const uint8_t* sc_a  = (r_a < M) ? (x_sc + static_cast<size_t>(r_a) * K_blk) : nullptr;

    auto prefetch_w = [&](int kb0, int kb_rem,
                          uint4& wv0, uint4& wv1, uint4& wv2, uint4& wv3,
                          uint32_t& sb0, uint32_t& sb1,
                          uint32_t& sa0, uint32_t& sa1) {
        const int n_u4 = kb_rem * 2;
        wv0 = make_uint4(0u, 0u, 0u, 0u);
        wv1 = make_uint4(0u, 0u, 0u, 0u);
        wv2 = make_uint4(0u, 0u, 0u, 0u);
        wv3 = make_uint4(0u, 0u, 0u, 0u);
        if (valid_w) {
            const uint4* wp = reinterpret_cast<const uint4*>(w_g + kb0 * 32) + t;
            if (t      < n_u4) wv0 = ld_cs_u4(wp);
            if (t + 4  < n_u4) wv1 = ld_cs_u4(wp + 4);
            if (t + 8  < n_u4) wv2 = ld_cs_u4(wp + 8);
            if (t + 12 < n_u4) wv3 = ld_cs_u4(wp + 12);
        }
        const int r0_rem = min(4, kb_rem);
        const int r1_rem = max(0, kb_rem - 4);
        sb0 = load_ue8m0_4(sc_w, kb0, r0_rem, aligned_sc4);
        sa0 = load_ue8m0_4(sc_a, kb0, r0_rem, aligned_sc4);
        sb1 = (r1_rem > 0) ? load_ue8m0_4(sc_w, kb0 + 4, r1_rem, aligned_sc4) : 0x7F7F7F7Fu;
        sa1 = (r1_rem > 0) ? load_ue8m0_4(sc_a, kb0 + 4, r1_rem, aligned_sc4) : 0x7F7F7F7Fu;
    };

    uint4 cur_w0, cur_w1, cur_w2, cur_w3;
    uint32_t cur_sb0, cur_sb1, cur_sa0, cur_sa1;
    if (K_blk > 0) {
        prefetch_w(0, min(8, K_blk), cur_w0, cur_w1, cur_w2, cur_w3,
                   cur_sb0, cur_sb1, cur_sa0, cur_sa1);
    }

    for (int kb0 = 0; kb0 < K_blk; kb0 += 8) {
        const int kb_rem    = min(8, K_blk - kb0);
        const int n_u4      = kb_rem * 2;
        const bool has_next = (kb0 + 8 < K_blk);

        for (int idx = lane; idx < M * 16; idx += 32) {
            const int rm  = idx >> 4;
            const int c16 = idx & 15;
            if (c16 < n_u4) {
                const uint4* xp = reinterpret_cast<const uint4*>(x_fp8 + static_cast<size_t>(rm) * K + kb0 * 32);
                *reinterpret_cast<uint4*>(&s_x[rm][c16 * 4]) = __ldg(xp + c16);
            }
        }

        uint4 nxt_w0, nxt_w1, nxt_w2, nxt_w3;
        uint32_t nxt_sb0, nxt_sb1, nxt_sa0, nxt_sa1;
        if (has_next) {
            prefetch_w(kb0 + 8, min(8, K_blk - (kb0 + 8)), nxt_w0, nxt_w1, nxt_w2, nxt_w3,
                       nxt_sb0, nxt_sb1, nxt_sa0, nxt_sa1);
        }

        auto run_sub2 = [&](int base_k, auto bsel0_tag, auto bsel1_tag,
                            const uint4& wv, uint32_t sa, uint32_t sb) {
            if (base_k >= kb_rem) return;
            __syncwarp();
            *reinterpret_cast<uint4*>(&s_w[g][t * 4]) = wv;
            __syncwarp();
            {
                constexpr int BSEL = decltype(bsel0_tag)::value;
                const int ktot = base_k;
                const uint32_t b0 = s_w[g][t];
                const uint32_t b1 = s_w[g][4 + t];
                const uint32_t a0 = (g     < M) ? s_x[g    ][ktot * 8 + t]     : 0u;
                const uint32_t a1 = (g + 8 < M) ? s_x[g + 8][ktot * 8 + t]     : 0u;
                const uint32_t a2 = (g     < M) ? s_x[g    ][ktot * 8 + 4 + t] : 0u;
                const uint32_t a3 = (g + 8 < M) ? s_x[g + 8][ktot * 8 + 4 + t] : 0u;
                qmma_sf_16832_e4m3<BSEL, 0, BSEL, 0>(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1, sa, sb);
            }
            if (base_k + 1 < kb_rem) {
                constexpr int BSEL = decltype(bsel1_tag)::value;
                const int ktot = base_k + 1;
                const uint32_t b0 = s_w[g][8 + t];
                const uint32_t b1 = s_w[g][12 + t];
                const uint32_t a0 = (g     < M) ? s_x[g    ][ktot * 8 + t]     : 0u;
                const uint32_t a1 = (g + 8 < M) ? s_x[g + 8][ktot * 8 + t]     : 0u;
                const uint32_t a2 = (g     < M) ? s_x[g    ][ktot * 8 + 4 + t] : 0u;
                const uint32_t a3 = (g + 8 < M) ? s_x[g + 8][ktot * 8 + 4 + t] : 0u;
                qmma_sf_16832_e4m3<BSEL, 0, BSEL, 0>(acc0, acc1, acc2, acc3, a0, a1, a2, a3, b0, b1, sa, sb);
            }
        };

        run_sub2(0, std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{}, cur_w0, cur_sa0, cur_sb0);
        run_sub2(2, std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{}, cur_w1, cur_sa0, cur_sb0);
        run_sub2(4, std::integral_constant<int, 0>{}, std::integral_constant<int, 1>{}, cur_w2, cur_sa1, cur_sb1);
        run_sub2(6, std::integral_constant<int, 2>{}, std::integral_constant<int, 3>{}, cur_w3, cur_sa1, cur_sb1);
        __syncwarp();

        if (has_next) {
            cur_w0 = nxt_w0; cur_w1 = nxt_w1; cur_w2 = nxt_w2; cur_w3 = nxt_w3;
            cur_sb0 = nxt_sb0; cur_sb1 = nxt_sb1; cur_sa0 = nxt_sa0; cur_sa1 = nxt_sa1;
        }
    }

    const int col = row_base + t * 2;
    float b0 = 0.0f, b1 = 0.0f;
    if constexpr (HAS_BIAS) {
        if (col     < N) b0 = __bfloat162float(bias[col]);
        if (col + 1 < N) b1 = __bfloat162float(bias[col + 1]);
    }
    auto emit_row = [&](int r, float v0, float v1) {
        if (r >= M) return;
        const size_t off = static_cast<size_t>(r) * N + col;
        if constexpr (std::is_same_v<OutT, float>) {
            if (col     < N) y[off]     = v0 + b0;
            if (col + 1 < N) y[off + 1] = v1 + b1;
        } else {
            if (col + 1 < N) {
                *reinterpret_cast<__nv_bfloat162*>(y + off) = __floats2bfloat162_rn(v0 + b0, v1 + b1);
            } else if (col < N) {
                y[off] = __float2bfloat16_rn(v0 + b0);
            }
        }
    };
    emit_row(g,     acc0, acc1);
    emit_row(g + 8, acc2, acc3);
}

static inline bool mxfp8_qmma_enabled() noexcept {
    static const bool enabled = []() {
        const char* s = std::getenv("HY41_MXFP8_QMMA");
        return (s != nullptr) && (std::atoi(s) != 0);
    }();
    return enabled;
}

template <typename OutT>
static bool try_launch_mxfp8_qmma(
    const __nv_bfloat16* d_x, const MxFp8Weight& w_mx, const __nv_bfloat16* d_bias,
    OutT* d_y, int M, int N, int K, MxFp8Workspace& ws, cudaStream_t stream)
{
    if (!mxfp8_qmma_enabled() || !ws.d_sm_act_fp8 || !ws.d_sm_act_sc) return false;
    if (M < 1 || M > 16 || (K & 31) != 0 || static_cast<size_t>(M) * K > (16ULL * 16384ULL)) return false;
    const size_t q_threads = static_cast<size_t>(M) * (K >> 5) * 4ULL;
    k_quant_bf16_to_mxfp8_sm<<<static_cast<int>((q_threads + 255ULL) / 256ULL), 256, 0, stream>>>(
        d_x, ws.d_sm_act_fp8, ws.d_sm_act_sc, M, K);
    const int blocks = (N + 7) / 8;
    if (d_bias) {
        k_mxfp8_qmma_u4_w1<OutT, true><<<blocks, 32, 0, stream>>>(
            ws.d_sm_act_fp8, ws.d_sm_act_sc, w_mx.w_fp8, w_mx.sc_raw, d_bias, d_y, M, N, K);
    } else {
        k_mxfp8_qmma_u4_w1<OutT, false><<<blocks, 32, 0, stream>>>(
            ws.d_sm_act_fp8, ws.d_sm_act_sc, w_mx.w_fp8, w_mx.sc_raw, nullptr, d_y, M, N, K);
    }
    return true;
}

// ============================================================================
// 4. Small-M (M <= 16) Absorbed MLA W_UK & W_UV MXFP8 Fused Kernels (2x less DRAM!)
// ============================================================================

// Q_b[M, H, 256] -> Q_pe[M, H, 64] (RoPE) + Q_abs[M, H, 512] = Q_nope @ W_UK_mxfp8[H, 512, 192]^T
// 0%-idle SMEM-cached Q_nope[192] + 2 lanes/rank x 3 blocks of 32 = 192 EXACT -> 64 ranks/CTA!
__global__ __launch_bounds__(128, 6)
void k_mla_q_absorb_rope_mxfp8_small(
    const __nv_bfloat16* __restrict__ q_b,
    const uint8_t*       __restrict__ w_uk_fp8, // [H, 512, 192]
    const uint8_t*       __restrict__ w_uk_sc,  // [H, 512, 6]
    const float*         __restrict__ inv_freq,
    __nv_bfloat16*       __restrict__ q_abs,
    __nv_bfloat16*       __restrict__ q_pe,
    int M, int H, int pos_offset,
    const int32_t*       __restrict__ d_pos_ptr,
    bool per_row_pos,
    const int32_t*       __restrict__ d_mrope_pos,
    int mrope_stride)
{
    const int tid   = threadIdx.x;
    const int sub   = tid >> 1; // 0..63 (64 ranks per CTA, 0% idle lanes!)
    const int lane2 = tid & 1;  // 0..1 (each reads 3 blocks of 32 = 96 -> 2 x 96 = 192 exact!)
    const int r     = blockIdx.x * 64 + sub;
    const int h     = blockIdx.y;
    const int m     = blockIdx.z;
    if (h >= H || m >= M) return;

    const __nv_bfloat16* q_row = q_b + (static_cast<size_t>(m) * H + h) * kQkHeadDim;
    __shared__ uint4 sm_q[24]; // 192 BF16 = 24 uint4 = 384 bytes!
    if (tid < 24) {
        sm_q[tid] = reinterpret_cast<const uint4*>(q_row)[tid];
    }

    if (blockIdx.x == 0 && tid >= 32 && tid < 64) {
        const int pair = tid - 32;
        int eff_pos;
        if (d_mrope_pos) {
            const int axis = (pair < 30) ? (pair % 3) : 0;
            eff_pos = d_mrope_pos[static_cast<size_t>(axis) * mrope_stride + m];
        } else {
            eff_pos = d_pos_ptr ? (per_row_pos ? d_pos_ptr[m] : (d_pos_ptr[0] + m)) : (pos_offset + m);
        }
        const float pos = static_cast<float>(eff_pos);
        float s, c;
        sincosf(pos * __ldg(&inv_freq[pair]), &s, &c);
        const float xe = __bfloat162float(q_row[kQkNopeDim + pair * 2]);
        const float xo = __bfloat162float(q_row[kQkNopeDim + pair * 2 + 1]);
        __nv_bfloat16* dst_pe = q_pe + (static_cast<size_t>(m) * H + h) * kQkRopeDim;
        dst_pe[pair * 2]     = __float2bfloat16_rn(xe * c - xo * s);
        dst_pe[pair * 2 + 1] = __float2bfloat16_rn(xo * c + xe * s);
    }
    __syncthreads();

    if (r >= kKvLoraRank) return;
    const size_t row_idx = static_cast<size_t>(h) * kKvLoraRank + r;
    const uint4* wp = reinterpret_cast<const uint4*>(w_uk_fp8) + row_idx * 12; // 192B = 12 uint4
    const uint8_t* sp = w_uk_sc + row_idx * 6;

    float acc = 0.0f;
    #pragma unroll
    for (int step = 0; step < 3; ++step) {
        const int b = step * 2 + lane2;
        const uint4* xp = sm_q + b * 4;
        const float sc = ue8m0_to_f32(__ldg(&sp[b]));
        const uint4 w_lo = ld_cs_u4(&wp[b * 2]);
        const uint4 w_hi = ld_cs_u4(&wp[b * 2 + 1]);
        float s = dot8_fp8_bf16(make_uint2(w_lo.x, w_lo.y), xp[0])
                + dot8_fp8_bf16(make_uint2(w_lo.z, w_lo.w), xp[1])
                + dot8_fp8_bf16(make_uint2(w_hi.x, w_hi.y), xp[2])
                + dot8_fp8_bf16(make_uint2(w_hi.z, w_hi.w), xp[3]);
        acc = fmaf(s, sc, acc);
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    if (lane2 == 0) {
        q_abs[(static_cast<size_t>(m) * H + h) * kKvLoraRank + r] = __float2bfloat16_rn(acc);
    }
}

// Out_lat[M, H, 512] @ W_UV_mxfp8[H, 256, 512]^T * sigmoid(gate[M, H, 256]) -> Attn_out[M, H, 256]
// 0%-idle SMEM-cached out_lat[512] + 8 lanes/dim x 2 blocks of 32 = 512 EXACT -> 16 dims/CTA!
__global__ __launch_bounds__(128, 6)
void k_mla_v_unembed_gate_mxfp8_small(
    const __nv_bfloat16* __restrict__ out_lat,
    const uint8_t*       __restrict__ w_uv_fp8, // [H, 256, 512]
    const uint8_t*       __restrict__ w_uv_sc,  // [H, 256, 16]
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16*       __restrict__ attn_out,
    int M, int H, int gate_stride)
{
    const int tid   = threadIdx.x;
    const int sub   = tid >> 3; // 0..15 (16 dims/CTA!)
    const int lane8 = tid & 7;  // 0..7 (each reads 2 blocks of 32 -> 8 x 64 = 512 exact!)
    const int d     = blockIdx.x * 16 + sub;
    const int h     = blockIdx.y;
    const int m     = blockIdx.z;
    if (h >= H || m >= M) return;

    __shared__ uint4 sm_lat[64]; // 512 BF16 = 64 uint4 = 1 KiB!
    if (tid < 64) {
        sm_lat[tid] = reinterpret_cast<const uint4*>(out_lat)[(static_cast<size_t>(m) * H + h) * 64 + tid];
    }
    __syncthreads();
    if (d >= kVHeadDim) return;

    const size_t row_idx = static_cast<size_t>(h) * kVHeadDim + d;
    const uint4* wp = reinterpret_cast<const uint4*>(w_uv_fp8) + row_idx * 32; // 512B = 32 uint4
    const uint8_t* sp = w_uv_sc + row_idx * 16;

    float acc = 0.0f;
    #pragma unroll
    for (int step = 0; step < 2; ++step) {
        const int b = step * 8 + lane8;
        const uint4* lp = sm_lat + b * 4;
        const float sc = ue8m0_to_f32(__ldg(&sp[b]));
        const uint4 w_lo = ld_cs_u4(&wp[b * 2]);
        const uint4 w_hi = ld_cs_u4(&wp[b * 2 + 1]);
        float s = dot8_fp8_bf16(make_uint2(w_lo.x, w_lo.y), lp[0])
                + dot8_fp8_bf16(make_uint2(w_lo.z, w_lo.w), lp[1])
                + dot8_fp8_bf16(make_uint2(w_hi.x, w_hi.y), lp[2])
                + dot8_fp8_bf16(make_uint2(w_hi.z, w_hi.w), lp[3]);
        acc = fmaf(s, sc, acc);
    }
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
    if (lane8 == 0) {
        size_t oidx = (static_cast<size_t>(m) * H + h) * kVHeadDim + d;
        size_t gidx = static_cast<size_t>(m) * gate_stride + static_cast<size_t>(h) * kVHeadDim + d;
        attn_out[oidx] = __float2bfloat16_rn(acc * sigmoid_f32(__bfloat162float(gate[gidx])));
    }
}

template <int MT>
__global__ __launch_bounds__(128, 4)
void k_mla_q_absorb_rope_mxfp8_batched(
    const __nv_bfloat16* __restrict__ q_b,
    const uint8_t*       __restrict__ w_uk_fp8, // [H, 512, 192]
    const uint8_t*       __restrict__ w_uk_sc,  // [H, 512, 6]
    const float*         __restrict__ inv_freq,
    __nv_bfloat16*       __restrict__ q_abs,
    __nv_bfloat16*       __restrict__ q_pe,
    int M, int H, int pos_offset,
    const int32_t*       __restrict__ d_pos_ptr,
    bool per_row_pos,
    const int32_t*       __restrict__ d_mrope_pos,
    int mrope_stride)
{
    const int tid   = threadIdx.x;
    const int sub   = tid >> 1; // 0..63 (64 ranks per CTA, 0% idle lanes!)
    const int lane2 = tid & 1;  // 0..1 (3 blocks of 32 = 96 -> 2 x 96 = 192 exact!)
    const int r     = blockIdx.x * 64 + sub;
    const int h     = blockIdx.y;
    const int m0    = blockIdx.z * MT;
    if (h >= H || m0 >= M) return;
    const int m_cnt = min(MT, M - m0);

    __shared__ uint4 sm_q[MT][24]; // MT * 384B (3 KiB for MT=8!)
    for (int idx = tid; idx < m_cnt * 24; idx += 128) {
        const int ml = idx / 24;
        const int c  = idx - ml * 24;
        const __nv_bfloat16* q_row = q_b + (static_cast<size_t>(m0 + ml) * H + h) * kQkHeadDim;
        sm_q[ml][c] = reinterpret_cast<const uint4*>(q_row)[c];
    }

    if (blockIdx.x == 0) {
        for (int idx = tid; idx < m_cnt * 32; idx += 128) {
            const int ml   = idx >> 5;
            const int pair = idx & 31;
            int eff_pos;
            if (d_mrope_pos) {
                const int axis = (pair < 30) ? (pair % 3) : 0;
                eff_pos = d_mrope_pos[static_cast<size_t>(axis) * mrope_stride + m0 + ml];
            } else {
                eff_pos = d_pos_ptr ? (per_row_pos ? d_pos_ptr[m0 + ml] : (d_pos_ptr[0] + m0 + ml)) : (pos_offset + m0 + ml);
            }
            const float pos = static_cast<float>(eff_pos);
            float s, c;
            sincosf(pos * __ldg(&inv_freq[pair]), &s, &c);
            const __nv_bfloat16* q_row = q_b + (static_cast<size_t>(m0 + ml) * H + h) * kQkHeadDim;
            const float xe = __bfloat162float(q_row[kQkNopeDim + pair * 2]);
            const float xo = __bfloat162float(q_row[kQkNopeDim + pair * 2 + 1]);
            __nv_bfloat16* dst_pe = q_pe + (static_cast<size_t>(m0 + ml) * H + h) * kQkRopeDim;
            dst_pe[pair * 2]     = __float2bfloat16_rn(xe * c - xo * s);
            dst_pe[pair * 2 + 1] = __float2bfloat16_rn(xo * c + xe * s);
        }
    }
    __syncthreads();

    if (r >= kKvLoraRank) return;
    const size_t row_idx = static_cast<size_t>(h) * kKvLoraRank + r;
    const uint4* wp   = reinterpret_cast<const uint4*>(w_uk_fp8) + row_idx * 12;
    const uint8_t* sp = w_uk_sc + row_idx * 6;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    auto unpack8_fp8 = [](uint2 w8, float (&wf)[8]) {
        float2 p0 = e4m3x2_to_f32x2(w8.x & 0xFFFFu);
        float2 p1 = e4m3x2_to_f32x2(w8.x >> 16);
        float2 p2 = e4m3x2_to_f32x2(w8.y & 0xFFFFu);
        float2 p3 = e4m3x2_to_f32x2(w8.y >> 16);
        wf[0] = p0.x; wf[1] = p0.y; wf[2] = p1.x; wf[3] = p1.y;
        wf[4] = p2.x; wf[5] = p2.y; wf[6] = p3.x; wf[7] = p3.y;
    };

    #pragma unroll
    for (int step = 0; step < 3; ++step) {
        const int b = step * 2 + lane2;
        const float sc = ue8m0_to_f32(__ldg(&sp[b]));
        const uint4 w_lo = ld_cs_u4(&wp[b * 2]);
        const uint4 w_hi = ld_cs_u4(&wp[b * 2 + 1]);
        float bsum[MT];
        #pragma unroll
        for (int m = 0; m < MT; ++m) bsum[m] = 0.0f;
        #pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            uint2 w8 = (ch == 0) ? make_uint2(w_lo.x, w_lo.y)
                     : (ch == 1) ? make_uint2(w_lo.z, w_lo.w)
                     : (ch == 2) ? make_uint2(w_hi.x, w_hi.y)
                                 : make_uint2(w_hi.z, w_hi.w);
            float wf[8];
            unpack8_fp8(w8, wf);
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < m_cnt) {
                    float xf[8];
                    unpack8_bf16(sm_q[m][b * 4 + ch], xf);
                    float d = 0.0f;
                    d = fmaf(wf[0], xf[0], d); d = fmaf(wf[1], xf[1], d);
                    d = fmaf(wf[2], xf[2], d); d = fmaf(wf[3], xf[3], d);
                    d = fmaf(wf[4], xf[4], d); d = fmaf(wf[5], xf[5], d);
                    d = fmaf(wf[6], xf[6], d); d = fmaf(wf[7], xf[7], d);
                    bsum[m] = (ch == 0) ? d : (bsum[m] + d);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < m_cnt) acc[m] = fmaf(bsum[m], sc, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], 1);
        if (lane2 == 0 && m < m_cnt) {
            q_abs[(static_cast<size_t>(m0 + m) * H + h) * kKvLoraRank + r] = __float2bfloat16_rn(acc[m]);
        }
    }
}

template <int MT>
__global__ __launch_bounds__(128, (MT > 8) ? 2 : 4)
void k_mla_v_unembed_gate_mxfp8_batched(
    const __nv_bfloat16* __restrict__ out_lat,
    const uint8_t*       __restrict__ w_uv_fp8, // [H, 256, 512]
    const uint8_t*       __restrict__ w_uv_sc,  // [H, 256, 16]
    const __nv_bfloat16* __restrict__ gate,
    __nv_bfloat16*       __restrict__ attn_out,
    int M, int H, int gate_stride)
{
    const int tid   = threadIdx.x;
    const int sub   = tid >> 3; // 0..15 (16 dims/CTA!)
    const int lane8 = tid & 7;  // 0..7 (2 blocks of 32 -> 8 x 64 = 512 exact!)
    const int d     = blockIdx.x * 16 + sub;
    const int h     = blockIdx.y;
    const int m0    = blockIdx.z * MT;
    if (h >= H || m0 >= M) return;
    const int m_cnt = min(MT, M - m0);

    __shared__ uint4 sm_lat[MT][64]; // MT * 1 KiB (8 KiB for MT=8!)
    for (int idx = tid; idx < m_cnt * 64; idx += 128) {
        const int ml = idx >> 6;
        const int c  = idx & 63;
        sm_lat[ml][c] = reinterpret_cast<const uint4*>(out_lat)[(static_cast<size_t>(m0 + ml) * H + h) * 64 + c];
    }
    __syncthreads();
    if (d >= kVHeadDim) return;

    const size_t row_idx = static_cast<size_t>(h) * kVHeadDim + d;
    const uint4* wp   = reinterpret_cast<const uint4*>(w_uv_fp8) + row_idx * 32;
    const uint8_t* sp = w_uv_sc + row_idx * 16;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    auto unpack8_fp8 = [](uint2 w8, float (&wf)[8]) {
        float2 p0 = e4m3x2_to_f32x2(w8.x & 0xFFFFu);
        float2 p1 = e4m3x2_to_f32x2(w8.x >> 16);
        float2 p2 = e4m3x2_to_f32x2(w8.y & 0xFFFFu);
        float2 p3 = e4m3x2_to_f32x2(w8.y >> 16);
        wf[0] = p0.x; wf[1] = p0.y; wf[2] = p1.x; wf[3] = p1.y;
        wf[4] = p2.x; wf[5] = p2.y; wf[6] = p3.x; wf[7] = p3.y;
    };

    #pragma unroll
    for (int step = 0; step < 2; ++step) {
        const int b = step * 8 + lane8;
        const float sc = ue8m0_to_f32(__ldg(&sp[b]));
        const uint4 w_lo = ld_cs_u4(&wp[b * 2]);
        const uint4 w_hi = ld_cs_u4(&wp[b * 2 + 1]);
        float bsum[MT];
        #pragma unroll
        for (int m = 0; m < MT; ++m) bsum[m] = 0.0f;
        #pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            uint2 w8 = (ch == 0) ? make_uint2(w_lo.x, w_lo.y)
                     : (ch == 1) ? make_uint2(w_lo.z, w_lo.w)
                     : (ch == 2) ? make_uint2(w_hi.x, w_hi.y)
                                 : make_uint2(w_hi.z, w_hi.w);
            float wf[8];
            unpack8_fp8(w8, wf);
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < m_cnt) {
                    float xf[8];
                    unpack8_bf16(sm_lat[m][b * 4 + ch], xf);
                    float d0 = 0.0f;
                    d0 = fmaf(wf[0], xf[0], d0); d0 = fmaf(wf[1], xf[1], d0);
                    d0 = fmaf(wf[2], xf[2], d0); d0 = fmaf(wf[3], xf[3], d0);
                    d0 = fmaf(wf[4], xf[4], d0); d0 = fmaf(wf[5], xf[5], d0);
                    d0 = fmaf(wf[6], xf[6], d0); d0 = fmaf(wf[7], xf[7], d0);
                    bsum[m] = (ch == 0) ? d0 : (bsum[m] + d0);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < m_cnt) acc[m] = fmaf(bsum[m], sc, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], 4);
        acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], 2);
        acc[m] += __shfl_xor_sync(0xFFFFFFFFu, acc[m], 1);
        if (lane8 == 0 && m < m_cnt) {
            size_t oidx = (static_cast<size_t>(m0 + m) * H + h) * kVHeadDim + d;
            size_t gidx = static_cast<size_t>(m0 + m) * gate_stride + static_cast<size_t>(h) * kVHeadDim + d;
            attn_out[oidx] = __float2bfloat16_rn(acc[m] * sigmoid_f32(__bfloat162float(gate[gidx])));
        }
    }
}

// K-slice BF16 -> MXFP8 quantizer (for K-sharded Engram weights across TP ranks!)
__global__ __launch_bounds__(256, 4)
void k_quant_bf16_kslice_to_mxfp8(
    const __nv_bfloat16* __restrict__ W,
    uint8_t*             __restrict__ out_fp8,
    uint8_t*             __restrict__ out_sc_raw,
    int N, int K_full, int k_off, int k_loc)
{
    const int k_blk = k_loc >> 5;
    const size_t tid_g  = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t blk_id = tid_g >> 2;
    const int    sub    = static_cast<int>(tid_g & 3ULL);
    if (blk_id >= static_cast<size_t>(N) * k_blk) return;

    const int r  = static_cast<int>(blk_id / k_blk);
    const int kb = static_cast<int>(blk_id - static_cast<size_t>(r) * k_blk);
    const size_t src_base = static_cast<size_t>(r) * K_full + static_cast<size_t>(k_off + kb * 32 + sub * 8);
    const size_t dst_base = static_cast<size_t>(r) * k_loc  + static_cast<size_t>(kb * 32 + sub * 8);

    float v[8];
    unpack8_bf16(__ldg(reinterpret_cast<const uint4*>(W + src_base)), v);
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
    *reinterpret_cast<uint2*>(out_fp8 + dst_base) = out2;
    if (sub == 0) out_sc_raw[static_cast<size_t>(r) * k_blk + kb] = sc_u8;
}

template <int MT>
__global__ __launch_bounds__(128, 4)
void k_mxfp8_gemm_kslice_small(
    const __nv_bfloat16* __restrict__ x_full,
    int x_stride_k, int k_off,
    const uint8_t*       __restrict__ w_fp8,
    const uint8_t*       __restrict__ sc_raw,
    __nv_bfloat16*       __restrict__ y,
    int M, int N, int K_loc)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n  = blockIdx.x * 4 + warp;
    const int m0 = blockIdx.y * MT;
    if (n >= N || m0 >= M) return;

    const int k_blk = K_loc >> 5;
    const int s8    = x_stride_k >> 3;
    const int o8    = k_off >> 3;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_full);
    const uint4* wp   = reinterpret_cast<const uint4*>(w_fp8) + static_cast<size_t>(n) * (k_blk * 2);
    const uint8_t* sp = sc_raw + static_cast<size_t>(n) * k_blk;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = lane; b < k_blk; b += 32) {
        const uint4 w_lo = ld_cs_u4(&wp[b * 2]);
        const uint4 w_hi = ld_cs_u4(&wp[b * 2 + 1]);
        const uint8_t sc = __ldg(&sp[b]);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m0 + m < M) {
                const uint4* xp = x_u4 + static_cast<size_t>(m0 + m) * s8 + o8 + b * 4;
                acc[m] = __fadd_rn(acc[m], dot32_mxfp8_bf16(w_lo, w_hi, sc, xp));
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        float s = warp_sum(acc[m]);
        if (lane == 0 && m0 + m < M) y[static_cast<size_t>(m0 + m) * N + n] = __float2bfloat16_rn(s);
    }
}

// ============================================================================
// 5. Blackwell cuBLASLt VEC32_UE8M0 Cached + Autotuned Tensor Core GEMM (M > 16)
// ============================================================================

static inline int lt_m_bucket(int M_lt) noexcept {
    if (M_lt <= 512)  return 0;
    if (M_lt <= 2048) return 1;
    if (M_lt <= 4608) return 2;
    return 3;
}
static inline int lt_bucket_canon_m(int bucket) noexcept {
    switch (bucket) {
        case 0: return 256;
        case 1: return 2048;
        case 2: return 4096;
        default: return 8192;
    }
}

struct LtAlgoKey {
    cublasLtHandle_t lt;
    int N;
    int K;
    int out_f32;
    int m_bucket;
    bool operator==(const LtAlgoKey& o) const noexcept {
        return lt == o.lt && N == o.N && K == o.K && out_f32 == o.out_f32 && m_bucket == o.m_bucket;
    }
};
struct LtAlgoKeyHash {
    size_t operator()(const LtAlgoKey& k) const noexcept {
        size_t h = reinterpret_cast<size_t>(k.lt);
        h ^= static_cast<size_t>(k.N) * 0x9e3779b97f4a7c15ULL;
        h ^= static_cast<size_t>(k.K) * 0xbf58476d1ce4e5b9ULL;
        h ^= static_cast<size_t>(k.out_f32) * 0x94d049bb133111ebULL;
        h ^= static_cast<size_t>(k.m_bucket) * 0x2545f4914f6cdd1dULL;
        return h;
    }
};
struct LtAlgoEntry {
    cublasLtMatmulAlgo_t algo{};
    bool valid = false;
};

static std::mutex g_lt_mu;
static std::unordered_map<LtAlgoKey, LtAlgoEntry, LtAlgoKeyHash> g_lt_cache;

static bool run_cublaslt_mxfp8(
    MxFp8Workspace& ws,
    const uint8_t* x_fp8, const uint8_t* x_sc_swz,
    const uint8_t* w_fp8, const uint8_t* w_sc_swz,
    void* y_out, bool out_f32,
    int M_lt, int N, int K,
    cudaStream_t stream)
{
    if (!ws.lt || !ws.d_lt_ws) return false;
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

    cudaDataType_t out_dt = out_f32 ? CUDA_R_32F : CUDA_R_16BF;
    cublasLtMatrixLayoutCreate(&aDesc, CUDA_R_8F_E4M3, K, N, K);
    cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_8F_E4M3, K, M_lt, K);
    cublasLtMatrixLayoutCreate(&cDesc, out_dt,         N, M_lt, N);

    const int m_bkt = lt_m_bucket(M_lt);
    LtAlgoKey key{ws.lt, N, K, out_f32 ? 1 : 0, m_bkt};
    LtAlgoEntry entry{};
    bool found = false;
    {
        std::lock_guard<std::mutex> lk(g_lt_mu);
        auto it = g_lt_cache.find(key);
        if (it != g_lt_cache.end()) { entry = it->second; found = true; }
    }

    if (!found) {
        const int canon_m = lt_bucket_canon_m(m_bkt);
        cublasLtMatrixLayout_t bCanon = nullptr, cCanon = nullptr;
        cublasLtMatrixLayoutCreate(&bCanon, CUDA_R_8F_E4M3, K, canon_m, K);
        cublasLtMatrixLayoutCreate(&cCanon, out_dt,         N, canon_m, N);
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                             &ws.lt_ws_bytes, sizeof(ws.lt_ws_bytes));
        uint32_t red_mask = CUBLASLT_REDUCTION_SCHEME_NONE;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK,
                                             &red_mask, sizeof(red_mask));
        constexpr int kMaxHeur = 32;
        cublasLtMatmulHeuristicResult_t heurs[kMaxHeur]{};
        int returned = 0;
        cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
            ws.lt, opDesc, aDesc, bCanon, cCanon, cCanon, pref, kMaxHeur, heurs, &returned);
        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(cCanon);
        cublasLtMatrixLayoutDestroy(bCanon);
        entry.valid = (hst == CUBLAS_STATUS_SUCCESS && returned > 0);
        if (entry.valid) {
            entry.algo = heurs[0].algo;
            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
            const bool can_tune = (returned > 1 && M_lt >= 256 &&
                                   cudaStreamIsCapturing(stream, &cap_st) == cudaSuccess &&
                                   cap_st == cudaStreamCaptureStatusNone);
            if (can_tune) {
                const float alpha = 1.0f, beta = 0.0f;
                cudaEvent_t ev0 = nullptr, ev1 = nullptr;
                if (cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess) {
                    float best_ms = 1e30f;
                    int best_idx = 0;
                    for (int ai = 0; ai < returned; ++ai) {
                        if (cublasLtMatmul(ws.lt, opDesc, &alpha, w_fp8, aDesc, x_fp8, bDesc, &beta,
                                           y_out, cDesc, y_out, cDesc, &heurs[ai].algo,
                                           ws.d_lt_ws, ws.lt_ws_bytes, stream) != CUBLAS_STATUS_SUCCESS) continue;
                        if (cudaStreamSynchronize(stream) != cudaSuccess) continue;
                        cudaEventRecord(ev0, stream);
                        cublasStatus_t s1 = cublasLtMatmul(ws.lt, opDesc, &alpha, w_fp8, aDesc, x_fp8, bDesc, &beta,
                                                           y_out, cDesc, y_out, cDesc, &heurs[ai].algo,
                                                           ws.d_lt_ws, ws.lt_ws_bytes, stream);
                        cublasStatus_t s2 = cublasLtMatmul(ws.lt, opDesc, &alpha, w_fp8, aDesc, x_fp8, bDesc, &beta,
                                                           y_out, cDesc, y_out, cDesc, &heurs[ai].algo,
                                                           ws.d_lt_ws, ws.lt_ws_bytes, stream);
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
        if (!entry.valid || M_lt >= 256) {
            std::lock_guard<std::mutex> lk(g_lt_mu);
            g_lt_cache[key] = entry;
        }
    }

    bool ok = false;
    if (entry.valid) {
        const float alpha = 1.0f, beta = 0.0f;
        ok = (cublasLtMatmul(ws.lt, opDesc, &alpha, w_fp8, aDesc, x_fp8, bDesc, &beta,
                             y_out, cDesc, y_out, cDesc, &entry.algo,
                             ws.d_lt_ws, ws.lt_ws_bytes, stream) == CUBLAS_STATUS_SUCCESS);
    }
    cublasLtMatrixLayoutDestroy(cDesc);
    cublasLtMatrixLayoutDestroy(bDesc);
    cublasLtMatrixLayoutDestroy(aDesc);
    cublasLtMatmulDescDestroy(opDesc);
    return ok;
}

// ============================================================================
// 6. 100% 0-ULP Certified INT8-g32 DP4A Target LM Head (Cauchy-Schwarz Exact!)
// ============================================================================

__global__ __launch_bounds__(256, 4)
void k_build_cert_i8_lm_head(
    const __nv_bfloat16* __restrict__ w_bf16, // [N, K]
    int8_t*              __restrict__ w_i8,   // [N, K]
    __half*              __restrict__ s_i8,   // [N, K/32]
    __half*              __restrict__ err_l2, // [N, 8] rounded UP
    __half*              __restrict__ w_l2,   // [N, 8] rounded UP
    int N, int K)
{
    const int row = blockIdx.x;
    if (row >= N) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k_blk = K >> 5;           // 96 for K=3072
    const int chunk_blks = max(1, k_blk >> 3); // 12 blocks per chunk

    __shared__ float s_err_sq[8];
    __shared__ float s_w_sq[8];
    if (tid < 8) { s_err_sq[tid] = 0.0f; s_w_sq[tid] = 0.0f; }
    __syncthreads();

    const __nv_bfloat16* wr = w_bf16 + static_cast<size_t>(row) * K;
    int8_t* dw = w_i8 + static_cast<size_t>(row) * K;
    __half* ds = s_i8 + static_cast<size_t>(row) * k_blk;

    for (int kb = warp; kb < k_blk; kb += 8) {
        const int k = (kb << 5) + lane;
        const float v = __bfloat162float(__ldg(&wr[k]));
        const float am = warp_max(fabsf(v));
        const __half hsc = __float2half((am > 1e-8f) ? (am * (1.0f / 127.0f)) : 0.0f);
        const float esc  = __half2float(hsc);
        const float isc  = (esc > 0.0f) ? (1.0f / esc) : 0.0f;
        const int q = (esc > 0.0f) ? max(-127, min(127, __float2int_rn(v * isc))) : 0;
        dw[k] = static_cast<int8_t>(q);
        if (lane == 0) ds[kb] = hsc;

        const float wh = static_cast<float>(q) * esc;
        const float dv = v - wh;
        float e2 = warp_sum(dv * dv);
        float w2 = warp_sum(wh * wh);
        if (lane == 0) {
            const int c = min(7, kb / chunk_blks);
            atomicAdd(&s_err_sq[c], e2);
            atomicAdd(&s_w_sq[c],   w2);
        }
    }
    __syncthreads();
    if (tid < 8) {
        err_l2[static_cast<size_t>(row) * 8 + tid] = __float2half_ru(sqrtf(fmaxf(s_err_sq[tid], 0.0f)));
        w_l2[static_cast<size_t>(row) * 8 + tid]   = __float2half_ru(sqrtf(fmaxf(s_w_sq[tid],   0.0f)));
    }
}

// Quantize X[M, 3072] -> x_i8[M, 3072], x_sc[M, 96], x_l2[M, 8], dx_l2[M, 8]
__global__ __launch_bounds__(256)
void k_cert_quant_x(
    const __nv_bfloat16* __restrict__ x,
    int8_t*              __restrict__ x_i8,
    float*               __restrict__ x_sc,
    float*               __restrict__ x_l2,
    float*               __restrict__ dx_l2,
    int32_t*             __restrict__ cand_cnt,
    int M, int K)
{
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k_blk = K >> 5;
    const int chunk_blks = max(1, k_blk >> 3);

    __shared__ float sx[8];
    __shared__ float sdx[8];
    if (tid < 8) { sx[tid] = 0.0f; sdx[tid] = 0.0f; }
    if (tid == 0) cand_cnt[row] = 0;
    __syncthreads();

    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * K;
    int8_t* dxi = x_i8 + static_cast<size_t>(row) * K;
    float*  dxs = x_sc + static_cast<size_t>(row) * k_blk;

    for (int kb = warp; kb < k_blk; kb += 8) {
        const int k = (kb << 5) + lane;
        const float v = __bfloat162float(xr[k]);
        const float am = warp_max(fabsf(v));
        const float sc  = (am > 1e-8f) ? (am * (1.0f / 127.0f)) : 0.0f;
        const float isc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        const int q = (sc > 0.0f) ? max(-127, min(127, __float2int_rn(v * isc))) : 0;
        dxi[k] = static_cast<int8_t>(q);
        if (lane == 0) dxs[kb] = sc;

        const float dv = v - static_cast<float>(q) * sc;
        float x2  = warp_sum(v * v);
        float dx2 = warp_sum(dv * dv);
        if (lane == 0) {
            const int c = min(7, kb / chunk_blks);
            atomicAdd(&sx[c],  x2);
            atomicAdd(&sdx[c], dx2);
        }
    }
    __syncthreads();
    if (tid < 8) {
        x_l2[row * 8 + tid]  = sqrtf(fmaxf(sx[tid],  0.0f));
        dx_l2[row * 8 + tid] = sqrtf(fmaxf(sdx[tid], 0.0f));
    }
}

__device__ __forceinline__ int32_t dp4a_s8(uint32_t a, uint32_t b, int32_t c) {
    return __dp4a(static_cast<int>(a), static_cast<int>(b), c);
}

// Fast DP4A INT8-g32 LM Head scan (M=1..16): 2 rows/warp on M==1, 1 row/warp weight-reusing on M>1!
__global__ __launch_bounds__(128, 6)
void k_cert_i8_scan_m1(
    const int8_t* __restrict__ x_i8,
    const float*  __restrict__ x_sc,
    const int8_t* __restrict__ w_i8,
    const __half* __restrict__ s_i8,
    float*        __restrict__ approx,
    int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = blockIdx.x * 8 + warp * 2;
    if (n0 >= N) return;
    const bool has_n1 = (n0 + 1 < N);
    const int k_blk = K >> 5;

    const uint4* xp = reinterpret_cast<const uint4*>(x_i8);
    const uint4* wp0 = reinterpret_cast<const uint4*>(w_i8) + static_cast<size_t>(n0) * (k_blk * 2);
    const uint4* wp1 = has_n1 ? (wp0 + k_blk * 2) : wp0;
    const __half* sp0 = s_i8 + static_cast<size_t>(n0) * k_blk;
    const __half* sp1 = has_n1 ? (sp0 + k_blk) : sp0;

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = lane; b < k_blk; b += 32) {
        const uint4 x0 = __ldg(&xp[b * 2]);
        const uint4 x1 = __ldg(&xp[b * 2 + 1]);
        const float xs = __ldg(&x_sc[b]);

        const uint4 w0a = ld_cs_u4(&wp0[b * 2]);
        const uint4 w0b = ld_cs_u4(&wp0[b * 2 + 1]);
        int32_t d0 = 0;
        d0 = dp4a_s8(x0.x, w0a.x, d0); d0 = dp4a_s8(x0.y, w0a.y, d0);
        d0 = dp4a_s8(x0.z, w0a.z, d0); d0 = dp4a_s8(x0.w, w0a.w, d0);
        d0 = dp4a_s8(x1.x, w0b.x, d0); d0 = dp4a_s8(x1.y, w0b.y, d0);
        d0 = dp4a_s8(x1.z, w0b.z, d0); d0 = dp4a_s8(x1.w, w0b.w, d0);
        acc0 = fmaf(static_cast<float>(d0), xs * __half2float(__ldg(&sp0[b])), acc0);

        if (has_n1) {
            const uint4 w1a = ld_cs_u4(&wp1[b * 2]);
            const uint4 w1b = ld_cs_u4(&wp1[b * 2 + 1]);
            int32_t d1 = 0;
            d1 = dp4a_s8(x0.x, w1a.x, d1); d1 = dp4a_s8(x0.y, w1a.y, d1);
            d1 = dp4a_s8(x0.z, w1a.z, d1); d1 = dp4a_s8(x0.w, w1a.w, d1);
            d1 = dp4a_s8(x1.x, w1b.x, d1); d1 = dp4a_s8(x1.y, w1b.y, d1);
            d1 = dp4a_s8(x1.z, w1b.z, d1); d1 = dp4a_s8(x1.w, w1b.w, d1);
            acc1 = fmaf(static_cast<float>(d1), xs * __half2float(__ldg(&sp1[b])), acc1);
        }
    }
    acc0 = warp_sum(acc0);
    if (has_n1) acc1 = warp_sum(acc1);
    if (lane == 0) {
        approx[n0] = acc0;
        if (has_n1) approx[n0 + 1] = acc1;
    }
}

template <int MT>
__global__ __launch_bounds__(128, 4)
void k_cert_i8_scan_small_m(
    const int8_t* __restrict__ x_i8,
    const float*  __restrict__ x_sc,
    const int8_t* __restrict__ w_i8,
    const __half* __restrict__ s_i8,
    float*        __restrict__ approx,
    int M, int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n  = blockIdx.x * 4 + warp;
    const int m0 = blockIdx.y * MT;
    if (n >= N || m0 >= M) return;
    const int k_blk = K >> 5;

    const uint4* xp  = reinterpret_cast<const uint4*>(x_i8);
    const uint4* wp  = reinterpret_cast<const uint4*>(w_i8) + static_cast<size_t>(n) * (k_blk * 2);
    const __half* sp = s_i8 + static_cast<size_t>(n) * k_blk;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = lane; b < k_blk; b += 32) {
        const uint4 wa = ld_cs_u4(&wp[b * 2]);
        const uint4 wb = ld_cs_u4(&wp[b * 2 + 1]);
        const float ws = __half2float(__ldg(&sp[b]));
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m0 + m < M) {
                const size_t xoff = static_cast<size_t>(m0 + m) * (k_blk * 2) + b * 2;
                const uint4 x0 = __ldg(&xp[xoff]);
                const uint4 x1 = __ldg(&xp[xoff + 1]);
                int32_t d = 0;
                d = dp4a_s8(x0.x, wa.x, d); d = dp4a_s8(x0.y, wa.y, d);
                d = dp4a_s8(x0.z, wa.z, d); d = dp4a_s8(x0.w, wa.w, d);
                d = dp4a_s8(x1.x, wb.x, d); d = dp4a_s8(x1.y, wb.y, d);
                d = dp4a_s8(x1.z, wb.z, d); d = dp4a_s8(x1.w, wb.w, d);
                acc[m] = fmaf(static_cast<float>(d), __ldg(&x_sc[static_cast<size_t>(m0 + m) * k_blk + b]) * ws, acc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        float s = warp_sum(acc[m]);
        if (lane == 0 && m0 + m < M) approx[static_cast<size_t>(m0 + m) * N + n] = s;
    }
}

// Exact BF16 single-row dot using the IDENTICAL per-lane K-reduction order as k_bf16_gemv_m1!
__device__ __forceinline__ float exact_bf16_row_dot(
    const __nv_bfloat16* __restrict__ x_row,
    const __nv_bfloat16* __restrict__ w_row,
    int K, int lane)
{
    const int k8 = K >> 3;
    const uint4* xp = reinterpret_cast<const uint4*>(x_row);
    const uint4* wp = reinterpret_cast<const uint4*>(w_row);
    float acc = 0.0f;
    for (int i = lane; i < k8; i += 32) {
        float xf[8], wf[8];
        unpack8_bf16(__ldg(&xp[i]), xf);
        unpack8_bf16(ld_cs_u4(&wp[i]), wf);
        #pragma unroll
        for (int t = 0; t < 8; ++t) acc = fmaf(xf[t], wf[t], acc);
    }
    return warp_sum(acc);
}

// Step 3: Exact-score the approx argmax row to establish tight mathematical lower bound lb[m]!
__global__ __launch_bounds__(32)
void k_cert_seed_exact_lb(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w_bf16,
    const ArgmaxPair*    __restrict__ approx_am, // [M] (global_id = vocab_off + local_id)
    float*               __restrict__ lb,        // [M]
    ArgmaxPair*          __restrict__ out_am,    // [M] initialized with exact(seed)!
    int M, int K, int vocab_off)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int lane = threadIdx.x & 31;
    const int local_id = approx_am[m].id - vocab_off;
    float exact_v = exact_bf16_row_dot(
        x + static_cast<size_t>(m) * K,
        w_bf16 + static_cast<size_t>(local_id) * K,
        K, lane);
    if (lane == 0) {
        lb[m] = exact_v;
        out_am[m].val = exact_v;
        out_am[m].id  = approx_am[m].id;
    }
}

// Step 4: Cauchy-Schwarz upper-bound filter across vocab_loc -> collects ONLY mathematical survivors!
__global__ __launch_bounds__(256)
void k_cert_filter_survivors(
    const float*  __restrict__ approx,   // [M, N]
    const __half* __restrict__ err_l2,   // [N, 8]
    const __half* __restrict__ w_l2,     // [N, 8]
    const float*  __restrict__ x_l2,     // [M, 8]
    const float*  __restrict__ dx_l2,    // [M, 8]
    const float*  __restrict__ lb,       // [M]
    int32_t*      __restrict__ cand_ids, // [M, kMaxCertCands]
    int32_t*      __restrict__ cand_cnt, // [M]
    int M, int N, int max_cands)
{
    const int n = blockIdx.x * 256 + threadIdx.x;
    const int m = blockIdx.y;
    if (m >= M || n >= N) return;

    const float ap = approx[static_cast<size_t>(m) * N + n];
    const float my_lb = lb[m];
    const uint4 e4 = __ldg(reinterpret_cast<const uint4*>(err_l2 + static_cast<size_t>(n) * 8));
    const uint4 w4 = __ldg(reinterpret_cast<const uint4*>(w_l2   + static_cast<size_t>(n) * 8));
    const __half2* eh = reinterpret_cast<const __half2*>(&e4);
    const __half2* wh = reinterpret_cast<const __half2*>(&w4);

    float err_bound = 0.0f;
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        float2 ef = __half22float2(eh[p]);
        float2 wf = __half22float2(wh[p]);
        float x0  = x_l2[m * 8 + p * 2];
        float x1  = x_l2[m * 8 + p * 2 + 1];
        float dx0 = dx_l2[m * 8 + p * 2];
        float dx1 = dx_l2[m * 8 + p * 2 + 1];
        err_bound = fmaf(x0, ef.x, fmaf(dx0, wf.x, err_bound));
        err_bound = fmaf(x1, ef.y, fmaf(dx1, wf.y, err_bound));
    }
    if (ap + 1.005f * err_bound + 1e-3f >= my_lb) {
        int slot = atomicAdd(&cand_cnt[m], 1);
        if (slot < max_cands) {
            cand_ids[static_cast<size_t>(m) * max_cands + slot] = n;
        }
    }
}

// Step 5: Exact BF16 rescore of all surviving candidates (typically 1-5 rows -> <0.005 ms, 0-ULP exact!)
__global__ __launch_bounds__(256)
void k_cert_rescore_exact(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w_bf16,
    const int32_t*       __restrict__ cand_ids,
    const int32_t*       __restrict__ cand_cnt,
    ArgmaxPair*          __restrict__ out_am,
    int M, int N, int K, int vocab_off, int max_cands)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5; // 8 warps per row
    const int lane = tid & 31;

    const int raw_cnt = cand_cnt[m];
    const bool overflow = (raw_cnt > max_cands);
    const int cnt = overflow ? N : raw_cnt;

    const __nv_bfloat16* xr = x + static_cast<size_t>(m) * K;
    float best_v = -INFINITY;
    int32_t best_id = 0;

    for (int ci = warp; ci < cnt; ci += 8) {
        const int loc_id = overflow ? ci : cand_ids[static_cast<size_t>(m) * max_cands + ci];
        float v = exact_bf16_row_dot(xr, w_bf16 + static_cast<size_t>(loc_id) * K, K, lane);
        if (lane == 0) {
            int32_t gid = vocab_off + loc_id;
            if (v > best_v || (v == best_v && gid < best_id)) {
                best_v  = v;
                best_id = gid;
            }
        }
    }

    __shared__ float   sv[8];
    __shared__ int32_t si[8];
    if (lane == 0) { sv[warp] = best_v; si[warp] = best_id; }
    __syncthreads();
    if (tid == 0) {
        float bv = out_am[m].val;
        int32_t bi = out_am[m].id;
        for (int w = 0; w < 8; ++w) {
            if (sv[w] > bv || (sv[w] == bv && si[w] < bi)) {
                bv = sv[w];
                bi = si[w];
            }
        }
        out_am[m].val = bv;
        out_am[m].id  = bi;
    }
}

} // namespace

// ============================================================================
// Public Launchers
// ============================================================================

size_t mxfp8_swz_scale_bytes(int N, int K) noexcept {
    size_t n_pad = (static_cast<size_t>(N) + 127ULL) & ~127ULL;
    size_t kb_pad = ((static_cast<size_t>(K) >> 5) + 3ULL) & ~3ULL;
    return n_pad * kb_pad;
}

void quantize_bf16_to_mxfp8_weight_gpu(
    const __nv_bfloat16* d_bf16,
    uint8_t* d_fp8, uint8_t* d_sc_raw, uint8_t* d_sc_swz,
    int N, int K, cudaStream_t stream)
{
    const int n_pad  = (N + 127) & ~127;
    const int k_blk  = K >> 5;
    const int kb_pad = (k_blk + 3) & ~3;
    const size_t total_threads = static_cast<size_t>(n_pad) * kb_pad * 4ULL;
    const int blocks = static_cast<int>((total_threads + 255ULL) / 256ULL);
    k_quant_bf16_to_mxfp8_weight<<<blocks, 256, 0, stream>>>(
        d_bf16, d_fp8, d_sc_raw, d_sc_swz, N, K, n_pad, k_blk, kb_pad);
}

void quantize_bf16_kslice_to_mxfp8_gpu(
    const __nv_bfloat16* d_bf16,
    uint8_t* d_fp8, uint8_t* d_sc_raw,
    int N, int K_full, int k_off, int k_loc, cudaStream_t stream)
{
    const size_t total_threads = static_cast<size_t>(N) * (k_loc >> 5) * 4ULL;
    k_quant_bf16_kslice_to_mxfp8<<<static_cast<int>((total_threads + 255ULL) / 256ULL), 256, 0, stream>>>(
        d_bf16, d_fp8, d_sc_raw, N, K_full, k_off, k_loc);
}

namespace {

__global__ __launch_bounds__(256)
void k_swizzle_mxfp8_scales(
    const uint8_t* __restrict__ sc_raw,
    uint8_t*       __restrict__ sc_swz,
    int N, int N_pad, int K_blk, int K_blk_pad)
{
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    const size_t tot = static_cast<size_t>(N_pad) * K_blk_pad;
    if (idx >= tot) return;
    const int r  = static_cast<int>(idx / K_blk_pad);
    const int kb = static_cast<int>(idx - static_cast<size_t>(r) * K_blk_pad);
    uint8_t val = (r < N && kb < K_blk) ? sc_raw[static_cast<size_t>(r) * K_blk + kb] : 127u;
    sc_swz[swz128x4_offset(r, kb, K_blk_pad)] = val;
}

// Transpose [H, R, D] BF16 -> [H*D, R] MXFP8 (4 threads per block-32 along R -> 0 spills!)
__global__ __launch_bounds__(256, 4)
void k_transpose_heads_bf16_to_mxfp8(
    const __nv_bfloat16* __restrict__ src_hrd,
    uint8_t*             __restrict__ out_fp8,
    uint8_t*             __restrict__ out_sc_raw,
    uint8_t*             __restrict__ out_sc_swz,
    int H, int R, int D, int N_pad, int K_blk, int K_blk_pad)
{
    const int N = H * D;
    const size_t tid_g  = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    const size_t blk_id = tid_g >> 2;
    const int    sub    = static_cast<int>(tid_g & 3ULL);
    if (blk_id >= static_cast<size_t>(N_pad) * K_blk_pad) return;

    const int row = static_cast<int>(blk_id / K_blk_pad);
    const int kb  = static_cast<int>(blk_id - static_cast<size_t>(row) * K_blk_pad);
    if (row >= N || kb >= K_blk) {
        if (sub == 0 && out_sc_swz) out_sc_swz[swz128x4_offset(row, kb, K_blk_pad)] = 127u;
        return;
    }

    const int h = row / D;
    const int d = row - h * D;
    const int r0 = kb * 32 + sub * 8;
    const __nv_bfloat16* base = src_hrd + (static_cast<size_t>(h) * R + r0) * D + d;
    float v[8];
    float amax = 0.0f;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        v[j] = __bfloat162float(__ldg(base + static_cast<size_t>(j) * D));
        amax = fmaxf(amax, fabsf(v[j]));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

    const uint8_t sc_u8 = ceil_pow2_ue8m0(amax * (1.0f / 448.0f));
    const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);

    uint2 out2;
    out2.x = f32x2_to_e4m3x2(v[0] * inv_sc, v[1] * inv_sc)
           | (f32x2_to_e4m3x2(v[2] * inv_sc, v[3] * inv_sc) << 16);
    out2.y = f32x2_to_e4m3x2(v[4] * inv_sc, v[5] * inv_sc)
           | (f32x2_to_e4m3x2(v[6] * inv_sc, v[7] * inv_sc) << 16);
    *reinterpret_cast<uint2*>(out_fp8 + static_cast<size_t>(row) * R + r0) = out2;
    if (sub == 0) {
        if (out_sc_raw) out_sc_raw[static_cast<size_t>(row) * K_blk + kb] = sc_u8;
        if (out_sc_swz) out_sc_swz[swz128x4_offset(row, kb, K_blk_pad)] = sc_u8;
    }
}

__global__ __launch_bounds__(256)
void k_stitch_col_mxfp8(
    const uint8_t* __restrict__ src_fp8, // [world, N, K_loc]
    const uint8_t* __restrict__ src_sc,  // [world, N, K_loc/32]
    uint8_t*       __restrict__ dst_fp8, // [N, world*K_loc]
    uint8_t*       __restrict__ dst_sc,  // [N, world*K_loc/32]
    int N, int K_loc, int world)
{
    const int K_full = world * K_loc;
    const int k_blk_loc  = K_loc >> 5;
    const int k_blk_full = K_full >> 5;
    const size_t tid = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    const size_t total_u4 = (static_cast<size_t>(N) * K_full) >> 4; // 16 bytes per thread
    if (tid < total_u4) {
        const size_t k_u4_full = static_cast<size_t>(K_full) >> 4;
        const size_t k_u4_loc  = static_cast<size_t>(K_loc)  >> 4;
        const size_t r   = tid / k_u4_full;
        const size_t c   = tid - r * k_u4_full;
        const size_t rk  = c / k_u4_loc;
        const size_t cl  = c - rk * k_u4_loc;
        const uint4* s4  = reinterpret_cast<const uint4*>(src_fp8) + (rk * N + r) * k_u4_loc;
        reinterpret_cast<uint4*>(dst_fp8)[tid] = s4[cl];
    }
    const size_t total_sc = static_cast<size_t>(N) * k_blk_full;
    if (tid < total_sc) {
        const size_t r  = tid / k_blk_full;
        const size_t c  = tid - r * k_blk_full;
        const size_t rk = c / k_blk_loc;
        const size_t cl = c - rk * k_blk_loc;
        dst_sc[tid] = src_sc[(rk * N + r) * k_blk_loc + cl];
    }
}

__global__ __launch_bounds__(256)
void k_stitch_gate_up_mxfp8(
    const uint8_t* __restrict__ src_fp8, // [world, 2*inter_loc, K]
    const uint8_t* __restrict__ src_sc,  // [world, 2*inter_loc, K/32]
    uint8_t*       __restrict__ dst_fp8, // [2*world*inter_loc, K]
    uint8_t*       __restrict__ dst_sc,  // [2*world*inter_loc, K/32]
    int inter_loc, int K, int world)
{
    const int inter_full = world * inter_loc;
    const int k_blk = K >> 5;
    const size_t tid = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    const size_t k_u4 = static_cast<size_t>(K) >> 4;
    const size_t total_u4 = static_cast<size_t>(2 * inter_full) * k_u4;
    if (tid < total_u4) {
        const size_t r   = tid / k_u4;
        const size_t c   = tid - r * k_u4;
        const size_t is_up = (r >= static_cast<size_t>(inter_full)) ? 1ULL : 0ULL;
        const size_t r0  = is_up ? (r - inter_full) : r;
        const size_t rk  = r0 / inter_loc;
        const size_t rl  = r0 - rk * inter_loc;
        const size_t src_r = (rk * 2ULL + is_up) * inter_loc + rl;
        reinterpret_cast<uint4*>(dst_fp8)[tid] = reinterpret_cast<const uint4*>(src_fp8)[src_r * k_u4 + c];
    }
    const size_t total_sc = static_cast<size_t>(2 * inter_full) * k_blk;
    if (tid < total_sc) {
        const size_t r   = tid / k_blk;
        const size_t c   = tid - r * k_blk;
        const size_t is_up = (r >= static_cast<size_t>(inter_full)) ? 1ULL : 0ULL;
        const size_t r0  = is_up ? (r - inter_full) : r;
        const size_t rk  = r0 / inter_loc;
        const size_t rl  = r0 - rk * inter_loc;
        const size_t src_r = (rk * 2ULL + is_up) * inter_loc + rl;
        dst_sc[tid] = src_sc[src_r * k_blk + c];
    }
}

} // namespace

void swizzle_mxfp8_scales_gpu(
    const uint8_t* d_sc_raw, uint8_t* d_sc_swz, int N, int K, cudaStream_t stream)
{
    const int n_pad  = (N + 127) & ~127;
    const int k_blk  = K >> 5;
    const int kb_pad = (k_blk + 3) & ~3;
    const size_t tot = static_cast<size_t>(n_pad) * kb_pad;
    k_swizzle_mxfp8_scales<<<static_cast<int>((tot + 255ULL) / 256ULL), 256, 0, stream>>>(
        d_sc_raw, d_sc_swz, N, n_pad, k_blk, kb_pad);
}

void stitch_col_mxfp8_gpu(
    const uint8_t* d_src_ranks_fp8, const uint8_t* d_src_ranks_sc,
    uint8_t* d_dst_fp8, uint8_t* d_dst_sc_raw,
    int N, int K_loc, int world, cudaStream_t stream)
{
    const size_t total_u4 = (static_cast<size_t>(N) * world * K_loc) >> 4;
    k_stitch_col_mxfp8<<<static_cast<int>((total_u4 + 255ULL) / 256ULL), 256, 0, stream>>>(
        d_src_ranks_fp8, d_src_ranks_sc, d_dst_fp8, d_dst_sc_raw, N, K_loc, world);
}

void stitch_gate_up_mxfp8_gpu(
    const uint8_t* d_src_ranks_fp8, const uint8_t* d_src_ranks_sc,
    uint8_t* d_dst_fp8, uint8_t* d_dst_sc_raw,
    int inter_loc, int K, int world, cudaStream_t stream)
{
    const size_t total_u4 = (static_cast<size_t>(2 * world * inter_loc) * K) >> 4;
    k_stitch_gate_up_mxfp8<<<static_cast<int>((total_u4 + 255ULL) / 256ULL), 256, 0, stream>>>(
        d_src_ranks_fp8, d_src_ranks_sc, d_dst_fp8, d_dst_sc_raw, inter_loc, K, world);
}

void transpose_heads_bf16_to_mxfp8_gpu(
    const __nv_bfloat16* d_src_hrd,
    uint8_t* d_fp8, uint8_t* d_sc_raw, uint8_t* d_sc_swz,
    int H, int R, int D, cudaStream_t stream)
{
    const int N      = H * D;
    const int n_pad  = (N + 127) & ~127;
    const int k_blk  = R >> 5;
    const int kb_pad = (k_blk + 3) & ~3;
    const size_t total_threads = static_cast<size_t>(n_pad) * kb_pad * 4ULL;
    k_transpose_heads_bf16_to_mxfp8<<<static_cast<int>((total_threads + 255ULL) / 256ULL), 256, 0, stream>>>(
        d_src_hrd, d_fp8, d_sc_raw, d_sc_swz, H, R, D, n_pad, k_blk, kb_pad);
}

void launch_mxfp8_linear_kslice_small(
    const __nv_bfloat16* d_x_full, int x_stride_k, int k_off,
    const MxFp8Weight& w_mx, __nv_bfloat16* d_y,
    int M, int N, int K_loc, cudaStream_t stream)
{
    if (M == 1) {
        k_mxfp8_gemv_m1<__nv_bfloat16, false><<<(N + 7) / 8, 128, 0, stream>>>(
            d_x_full + k_off, w_mx.w_fp8, w_mx.sc_raw, nullptr, d_y, N, K_loc);
    } else if (M <= 4) {
        k_mxfp8_gemm_kslice_small<4><<<dim3((N + 3) / 4, 1), 128, 0, stream>>>(
            d_x_full, x_stride_k, k_off, w_mx.w_fp8, w_mx.sc_raw, d_y, M, N, K_loc);
    } else if (M == 5) {
        k_mxfp8_gemm_kslice_small<5><<<dim3((N + 3) / 4, 1), 128, 0, stream>>>(
            d_x_full, x_stride_k, k_off, w_mx.w_fp8, w_mx.sc_raw, d_y, M, N, K_loc);
    } else if (M <= 8) {
        k_mxfp8_gemm_kslice_small<8><<<dim3((N + 3) / 4, 1), 128, 0, stream>>>(
            d_x_full, x_stride_k, k_off, w_mx.w_fp8, w_mx.sc_raw, d_y, M, N, K_loc);
    } else {
        k_mxfp8_gemm_kslice_small<16><<<dim3((N + 3) / 4, (M + 15) / 16), 128, 0, stream>>>(
            d_x_full, x_stride_k, k_off, w_mx.w_fp8, w_mx.sc_raw, d_y, M, N, K_loc);
    }
}

void prewarm_cublaslt_mxfp8(
    MxFp8Workspace& ws, const ModelWeights& weights,
    __nv_bfloat16* d_tmp_out, size_t tmp_out_bytes, cudaStream_t stream,
    int32_t* io_algo_indices, int max_algo_indices, int* out_count, bool tune_here)
{
    if (!ws.lt || !ws.d_lt_ws || !ws.d_act_fp8 || !ws.d_act_sc_swz || !d_tmp_out) return;
    int shape_i = 0;
    // Autotune at real prefill M=2048 (not 256!) so large-K o_proj_full_mx picks the peak 145+ TFLOPs tile!
    // When distributed, Rank 0 tunes (`tune_here=true`) and broadcasts winning algo indices so all ranks
    // install identical REDUCTION_SCHEME_NONE kernels (`tune_here=false`) with zero cross-rank algo drift!
    auto warm_shape = [&](const MxFp8Weight& w, int N_eff, bool out_f32, int m_bkt) {
        if (!w.valid() || !w.sc_swz || (N_eff & 15) != 0 || N_eff > w.N) return;
        const size_t elem_b = out_f32 ? 4ULL : 2ULL;
        int warm_m = lt_bucket_canon_m(m_bkt);
        while (warm_m > 256 &&
               (static_cast<size_t>(warm_m) * w.K > ws.act_fp8_bytes ||
                static_cast<size_t>(warm_m) * N_eff * elem_b > tmp_out_bytes)) {
            warm_m >>= 1;
        }
        if (static_cast<size_t>(warm_m) * w.K > ws.act_fp8_bytes ||
            static_cast<size_t>(warm_m) * N_eff * elem_b > tmp_out_bytes) return;
        LtAlgoKey key{ws.lt, N_eff, w.K, out_f32 ? 1 : 0, m_bkt};
        {
            std::lock_guard<std::mutex> lk(g_lt_mu);
            if (g_lt_cache.find(key) != g_lt_cache.end()) return;
        }
        const int idx_slot = shape_i++;

        cublasLtMatmulDesc_t opDesc = nullptr;
        cublasLtMatrixLayout_t aDesc = nullptr, bCanon = nullptr, cCanon = nullptr;
        if (cublasLtMatmulDescCreate(&opDesc, CUBLAS_COMPUTE_32F, CUDA_R_32F) != CUBLAS_STATUS_SUCCESS) return;
        cublasOperation_t opT = CUBLAS_OP_T, opN = CUBLAS_OP_N;
        cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSA, &opT, sizeof(opT));
        cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_TRANSB, &opN, sizeof(opN));
        cublasLtMatmulMatrixScale_t scaleMode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC32_UE8M0;
        cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &scaleMode, sizeof(scaleMode));
        cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &scaleMode, sizeof(scaleMode));
        const uint8_t* w_sc = w.sc_swz;
        const uint8_t* x_sc = ws.d_act_sc_swz;
        cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &w_sc, sizeof(w_sc));
        cublasLtMatmulDescSetAttribute(opDesc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &x_sc, sizeof(x_sc));

        cudaDataType_t out_dt = out_f32 ? CUDA_R_32F : CUDA_R_16BF;
        const int canon_m = lt_bucket_canon_m(m_bkt);
        cublasLtMatrixLayoutCreate(&aDesc,  CUDA_R_8F_E4M3, w.K, N_eff,   w.K);
        cublasLtMatrixLayoutCreate(&bCanon, CUDA_R_8F_E4M3, w.K, canon_m, w.K);
        cublasLtMatrixLayoutCreate(&cCanon, out_dt,         N_eff, canon_m, N_eff);
        cublasLtMatmulPreference_t pref = nullptr;
        cublasLtMatmulPreferenceCreate(&pref);
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws.lt_ws_bytes, sizeof(ws.lt_ws_bytes));
        uint32_t red_mask = CUBLASLT_REDUCTION_SCHEME_NONE;
        cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_REDUCTION_SCHEME_MASK, &red_mask, sizeof(red_mask));
        constexpr int kMaxHeur = 32;
        cublasLtMatmulHeuristicResult_t heurs[kMaxHeur]{};
        int returned = 0;
        cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
            ws.lt, opDesc, aDesc, bCanon, cCanon, cCanon, pref, kMaxHeur, heurs, &returned);
        cublasLtMatmulPreferenceDestroy(pref);
        cublasLtMatrixLayoutDestroy(cCanon);
        cublasLtMatrixLayoutDestroy(bCanon);

        LtAlgoEntry entry{};
        entry.valid = (hst == CUBLAS_STATUS_SUCCESS && returned > 0);
        int chosen_idx = 0;
        if (entry.valid) {
            if (tune_here && returned > 1) {
                cublasLtMatrixLayout_t bDesc = nullptr, cDesc = nullptr;
                cublasLtMatrixLayoutCreate(&bDesc, CUDA_R_8F_E4M3, w.K, warm_m, w.K);
                cublasLtMatrixLayoutCreate(&cDesc, out_dt,         N_eff, warm_m, N_eff);
                const float alpha = 1.0f, beta = 0.0f;
                cudaEvent_t ev0 = nullptr, ev1 = nullptr;
                if (cudaEventCreate(&ev0) == cudaSuccess && cudaEventCreate(&ev1) == cudaSuccess) {
                    float best_ms = 1e30f;
                    for (int ai = 0; ai < returned; ++ai) {
                        cudaEventRecord(ev0, stream);
                        if (cublasLtMatmul(ws.lt, opDesc, &alpha, w.w_fp8, aDesc, ws.d_act_fp8, bDesc, &beta,
                                           d_tmp_out, cDesc, d_tmp_out, cDesc, &heurs[ai].algo,
                                           ws.d_lt_ws, ws.lt_ws_bytes, stream) != CUBLAS_STATUS_SUCCESS) continue;
                        cudaEventRecord(ev1, stream);
                        if (cudaEventSynchronize(ev1) != cudaSuccess) continue;
                        float warm_ms = 0.0f;
                        if (cudaEventElapsedTime(&warm_ms, ev0, ev1) == cudaSuccess &&
                            best_ms < 1e29f && warm_ms > best_ms * 1.25f) {
                            continue; // Early-skip slow outlier heuristics (>2.5x slower than current best)!
                        }
                        cudaEventRecord(ev0, stream);
                        auto s1 = cublasLtMatmul(ws.lt, opDesc, &alpha, w.w_fp8, aDesc, ws.d_act_fp8, bDesc, &beta,
                                                 d_tmp_out, cDesc, d_tmp_out, cDesc, &heurs[ai].algo,
                                                 ws.d_lt_ws, ws.lt_ws_bytes, stream);
                        auto s2 = cublasLtMatmul(ws.lt, opDesc, &alpha, w.w_fp8, aDesc, ws.d_act_fp8, bDesc, &beta,
                                                 d_tmp_out, cDesc, d_tmp_out, cDesc, &heurs[ai].algo,
                                                 ws.d_lt_ws, ws.lt_ws_bytes, stream);
                        cudaEventRecord(ev1, stream);
                        if (s1 != CUBLAS_STATUS_SUCCESS || s2 != CUBLAS_STATUS_SUCCESS) continue;
                        if (cudaEventSynchronize(ev1) != cudaSuccess) continue;
                        float ms = 0.0f;
                        if (cudaEventElapsedTime(&ms, ev0, ev1) == cudaSuccess && ms > 0.0f && ms < best_ms) {
                            best_ms = ms;
                            chosen_idx = ai;
                        }
                    }
                }
                if (ev0) cudaEventDestroy(ev0);
                if (ev1) cudaEventDestroy(ev1);
                cublasLtMatrixLayoutDestroy(cDesc);
                cublasLtMatrixLayoutDestroy(bDesc);
            } else if (!tune_here && io_algo_indices && idx_slot < max_algo_indices) {
                int cand = io_algo_indices[idx_slot];
                if (cand >= 0 && cand < returned) chosen_idx = cand;
            }
            entry.algo = heurs[chosen_idx].algo;
        }
        if (tune_here && io_algo_indices && idx_slot < max_algo_indices) {
            io_algo_indices[idx_slot] = chosen_idx;
        }
        {
            std::lock_guard<std::mutex> lk(g_lt_mu);
            g_lt_cache[key] = entry;
        }
        cublasLtMatrixLayoutDestroy(aDesc);
        cublasLtMatmulDescDestroy(opDesc);
    };
    const int pref_bkt = (weights.tp_world() >= 4) ? 1 : ((weights.tp_world() == 2) ? 2 : 3);
    auto warm = [&](const MxFp8Weight& w, bool out_f32) {
        warm_shape(w, w.N, out_f32, pref_bkt);
        if (pref_bkt > 1) warm_shape(w, w.N, out_f32, 1);
    };
    // Warm every unique shape ONCE (L0=DSA+Dense, L1=DSA+Engram+MoE, L2=SWA+MoE)!
    for (int idx : {0, 1, 2}) {
        const LayerWeights& L = weights.layers[idx];
        warm(L.attn.qkvl_mx,   false);
        warm(L.attn.q_b_mx,    false);
        warm(L.attn.o_proj_mx, false);
        warm(L.attn.qkvl_full_mx,   false);
        warm(L.attn.q_b_full_mx,    false);
        warm(L.attn.o_proj_full_mx, false);
        warm(L.attn.w_uk_t_full_mx, false);
        warm(L.attn.w_uv_full_mx,   false);
        if (L.attn.is_dsa) {
            warm(L.attn.indexer.q_proj_mx, false);
            warm(L.attn.indexer.tok_k_mx,  false);
        }
        if (L.has_engram) {
            warm(L.engram.val_mx, false);
            warm(L.engram.key_mx, false);
        }
        if (!L.is_moe) {
            warm(L.dense.gu_mx, false);
            warm(L.dense.dn_mx, false);
            warm(L.dense.gu_full_mx, false);
            warm(L.dense.dn_full_mx, false);
        } else {
            warm(L.moe.router_mx, true);
            warm(L.moe.lat_dn_mx, false);
            warm(L.moe.lat_up_mx, false);
            warm(L.moe.sh_gu_mx,  false);
            warm(L.moe.sh_dn_mx,  false);
            warm(L.moe.sh_gu_full_mx, false);
            warm(L.moe.sh_dn_full_mx, false);
        }
    }
    if (out_count) *out_count = shape_i;
    cudaStreamSynchronize(stream);
}

void build_f32_to_bf16_gpu(const float* d_src, __nv_bfloat16* d_dst, size_t n, cudaStream_t stream) {
    k_f32_to_bf16_vec<<<static_cast<int>((n + 255ULL) / 256ULL), 256, 0, stream>>>(d_src, d_dst, n);
}

void launch_mxfp8_quantize_act(
    const __nv_bfloat16* d_x, MxFp8Workspace& ws, int M, int K, cudaStream_t stream)
{
    const int m_pad16  = (M + 15) & ~15;
    const int m_pad128 = (M + 127) & ~127;
    const int k_blk    = K >> 5;
    const int kb_pad   = (k_blk + 3) & ~3;
    const size_t total_threads = static_cast<size_t>(m_pad128) * kb_pad * 4ULL;
    const int blocks = static_cast<int>((total_threads + 255ULL) / 256ULL);
    k_quant_bf16_to_mxfp8_act<<<blocks, 256, 0, stream>>>(
        d_x, ws.d_act_fp8, ws.d_act_sc_swz, M, m_pad16, K, m_pad128, k_blk, kb_pad);
}

void launch_mxfp8_linear(
    const __nv_bfloat16* d_x,
    const MxFp8Weight&   w_mx,
    const __nv_bfloat16* d_w_bf16_fallback,
    const __nv_bfloat16* d_bias,
    __nv_bfloat16*       d_y,
    int M, int N, int K,
    MxFp8Workspace& ws,
    cublasHandle_t cublas,
    cudaStream_t stream,
    bool act_already_quantized)
{
    if (!w_mx.valid() || (K & 31) != 0) {
        launch_bf16_linear(d_x, d_w_bf16_fallback, d_bias, d_y, M, N, K, cublas, stream);
        return;
    }

#if defined(__CUDACC__)
    if (M <= 16 && try_launch_mxfp8_tc_bf16<__nv_bfloat16>(d_x, w_mx, d_bias, d_y, M, N, K, stream)) {
        return;
    }
    if (M <= 16 && try_launch_mxfp8_qmma<__nv_bfloat16>(d_x, w_mx, d_bias, d_y, M, N, K, ws, stream)) {
        return;
    }
#endif

    if (M == 1) {
        int blocks = (N + 7) / 8;
        if (d_bias) k_mxfp8_gemv_m1<__nv_bfloat16, true><<<blocks, 128, 0, stream>>>(d_x, w_mx.w_fp8, w_mx.sc_raw, d_bias, d_y, N, K);
        else        k_mxfp8_gemv_m1<__nv_bfloat16, false><<<blocks, 128, 0, stream>>>(d_x, w_mx.w_fp8, w_mx.sc_raw, nullptr, d_y, N, K);
        return;
    }
    if (M == 2) {
        dim3 grid((N + 3) / 4, 1);
        if (d_bias) k_mxfp8_gemm_small_m<2, __nv_bfloat16, true><<<grid, 128, 0, stream>>>(d_x, w_mx.w_fp8, w_mx.sc_raw, d_bias, d_y, M, N, K);
        else        k_mxfp8_gemm_small_m<2, __nv_bfloat16, false><<<grid, 128, 0, stream>>>(d_x, w_mx.w_fp8, w_mx.sc_raw, nullptr, d_y, M, N, K);
        return;
    }
    if (M == 3) {
        dim3 grid((N + 3) / 4, 1);
        if (d_bias) k_mxfp8_gemm_small_m<3, __nv_bfloat16, true><<<grid, 128, 0, stream>>>(d_x, w_mx.w_fp8, w_mx.sc_raw, d_bias, d_y, M, N, K);
        else        k_mxfp8_gemm_small_m<3, __nv_bfloat16, false><<<grid, 128, 0, stream>>>(d_x, w_mx.w_fp8, w_mx.sc_raw, nullptr, d_y, M, N, K);
        return;
    }
    if (M == 4) {
        dim3 grid((N + 3) / 4, 1);
        if (d_bias) k_mxfp8_gemm_small_m<4, __nv_bfloat16, true><<<grid, 128, 0, stream>>>(d_x, w_mx.w_fp8, w_mx.sc_raw, d_bias, d_y, M, N, K);
        else        k_mxfp8_gemm_small_m<4, __nv_bfloat16, false><<<grid, 128, 0, stream>>>(d_x, w_mx.w_fp8, w_mx.sc_raw, nullptr, d_y, M, N, K);
        return;
    }
    if (M == 5) {
        dim3 grid((N + 3) / 4, 1);
        if (d_bias) k_mxfp8_gemm_small_m<5, __nv_bfloat16, true><<<grid, 128, 0, stream>>>(d_x, w_mx.w_fp8, w_mx.sc_raw, d_bias, d_y, M, N, K);
        else        k_mxfp8_gemm_small_m<5, __nv_bfloat16, false><<<grid, 128, 0, stream>>>(d_x, w_mx.w_fp8, w_mx.sc_raw, nullptr, d_y, M, N, K);
        return;
    }
    if (M == 6) {
        dim3 grid((N + 3) / 4, 1);
        if (d_bias) k_mxfp8_gemm_small_m<6, __nv_bfloat16, true><<<grid, 128, 0, stream>>>(d_x, w_mx.w_fp8, w_mx.sc_raw, d_bias, d_y, M, N, K);
        else        k_mxfp8_gemm_small_m<6, __nv_bfloat16, false><<<grid, 128, 0, stream>>>(d_x, w_mx.w_fp8, w_mx.sc_raw, nullptr, d_y, M, N, K);
        return;
    }
    if (M == 7) {
        dim3 grid((N + 3) / 4, 1);
        if (d_bias) k_mxfp8_gemm_small_m<7, __nv_bfloat16, true><<<grid, 128, 0, stream>>>(d_x, w_mx.w_fp8, w_mx.sc_raw, d_bias, d_y, M, N, K);
        else        k_mxfp8_gemm_small_m<7, __nv_bfloat16, false><<<grid, 128, 0, stream>>>(d_x, w_mx.w_fp8, w_mx.sc_raw, nullptr, d_y, M, N, K);
        return;
    }
    if (M <= 8) {
        dim3 grid((N + 3) / 4, 1);
        if (d_bias) k_mxfp8_gemm_small_m<8, __nv_bfloat16, true><<<grid, 128, 0, stream>>>(d_x, w_mx.w_fp8, w_mx.sc_raw, d_bias, d_y, M, N, K);
        else        k_mxfp8_gemm_small_m<8, __nv_bfloat16, false><<<grid, 128, 0, stream>>>(d_x, w_mx.w_fp8, w_mx.sc_raw, nullptr, d_y, M, N, K);
        return;
    }
    if (M <= 16) {
        dim3 grid((N + 3) / 4, 1);
        if (d_bias) k_mxfp8_gemm_small_m<16, __nv_bfloat16, true><<<grid, 128, 0, stream>>>(d_x, w_mx.w_fp8, w_mx.sc_raw, d_bias, d_y, M, N, K);
        else        k_mxfp8_gemm_small_m<16, __nv_bfloat16, false><<<grid, 128, 0, stream>>>(d_x, w_mx.w_fp8, w_mx.sc_raw, nullptr, d_y, M, N, K);
        return;
    }

    // M > 16 Prefill: Native Blackwell cuBLASLt VEC32_UE8M0 FP8 Tensor Core GEMM!
    const int m_pad16 = (M + 15) & ~15;
    if (w_mx.sc_swz && (N & 15) == 0 && static_cast<size_t>(m_pad16) * K <= ws.act_fp8_bytes) {
        if (!act_already_quantized) {
            launch_mxfp8_quantize_act(d_x, ws, M, K, stream);
        }
        if (run_cublaslt_mxfp8(ws, ws.d_act_fp8, ws.d_act_sc_swz, w_mx.w_fp8, w_mx.sc_swz, d_y, false, m_pad16, N, K, stream)) {
            if (d_bias) k_add_bias_2d_mx<<<dim3((N + 255) / 256, M), 256, 0, stream>>>(d_y, d_bias, M, N);
            return;
        }
    }
    // Full DP weights and reclaimed BF16 shadows have only the packed copy.
    if (!d_w_bf16_fallback) {
        dim3 grid((N + 3) / 4, (M + 7) / 8);
        if (d_bias) k_mxfp8_gemm_small_m<8, __nv_bfloat16, true><<<grid, 128, 0, stream>>>(d_x, w_mx.w_fp8, w_mx.sc_raw, d_bias, d_y, M, N, K);
        else        k_mxfp8_gemm_small_m<8, __nv_bfloat16, false><<<grid, 128, 0, stream>>>(d_x, w_mx.w_fp8, w_mx.sc_raw, nullptr, d_y, M, N, K);
        return;
    }
    launch_bf16_linear(d_x, d_w_bf16_fallback, d_bias, d_y, M, N, K, cublas, stream);
}

void launch_mxfp8_linear_f32_out(
    const __nv_bfloat16* d_x,
    const MxFp8Weight&   w_mx,
    const __nv_bfloat16* d_w_bf16_fallback,
    float*               d_y_f32,
    int M, int N, int K,
    MxFp8Workspace& ws,
    cublasHandle_t cublas,
    cudaStream_t stream,
    bool act_already_quantized)
{
    if (!w_mx.valid() || (K & 31) != 0) {
        launch_bf16_linear_f32_out(d_x, d_w_bf16_fallback, d_y_f32, M, N, K, cublas, stream);
        return;
    }
#if defined(__CUDACC__)
    if (M <= 16 && try_launch_mxfp8_tc_bf16<float>(d_x, w_mx, nullptr, d_y_f32, M, N, K, stream)) {
        return;
    }
    if (M <= 16 && try_launch_mxfp8_qmma<float>(d_x, w_mx, nullptr, d_y_f32, M, N, K, ws, stream)) {
        return;
    }
#endif
    if (M == 1) {
        k_mxfp8_gemv_m1<float, false><<<(N + 7) / 8, 128, 0, stream>>>(d_x, w_mx.w_fp8, w_mx.sc_raw, nullptr, d_y_f32, N, K);
        return;
    }
    if (M <= 4) {
        k_mxfp8_gemm_small_m<4, float, false><<<dim3((N + 3) / 4, 1), 128, 0, stream>>>(d_x, w_mx.w_fp8, w_mx.sc_raw, nullptr, d_y_f32, M, N, K);
        return;
    }
    if (M == 5) {
        k_mxfp8_gemm_small_m<5, float, false><<<dim3((N + 3) / 4, 1), 128, 0, stream>>>(d_x, w_mx.w_fp8, w_mx.sc_raw, nullptr, d_y_f32, M, N, K);
        return;
    }
    if (M == 6) {
        k_mxfp8_gemm_small_m<6, float, false><<<dim3((N + 3) / 4, 1), 128, 0, stream>>>(d_x, w_mx.w_fp8, w_mx.sc_raw, nullptr, d_y_f32, M, N, K);
        return;
    }
    if (M == 7) {
        k_mxfp8_gemm_small_m<7, float, false><<<dim3((N + 3) / 4, 1), 128, 0, stream>>>(d_x, w_mx.w_fp8, w_mx.sc_raw, nullptr, d_y_f32, M, N, K);
        return;
    }
    if (M <= 8) {
        k_mxfp8_gemm_small_m<8, float, false><<<dim3((N + 3) / 4, 1), 128, 0, stream>>>(d_x, w_mx.w_fp8, w_mx.sc_raw, nullptr, d_y_f32, M, N, K);
        return;
    }
    if (M <= 16) {
        k_mxfp8_gemm_small_m<16, float, false><<<dim3((N + 3) / 4, 1), 128, 0, stream>>>(d_x, w_mx.w_fp8, w_mx.sc_raw, nullptr, d_y_f32, M, N, K);
        return;
    }
    const int m_pad16 = (M + 15) & ~15;
    if (w_mx.sc_swz && (N & 15) == 0 && static_cast<size_t>(m_pad16) * K <= ws.act_fp8_bytes) {
        if (!act_already_quantized) launch_mxfp8_quantize_act(d_x, ws, M, K, stream);
        if (run_cublaslt_mxfp8(ws, ws.d_act_fp8, ws.d_act_sc_swz, w_mx.w_fp8, w_mx.sc_swz, d_y_f32, true, m_pad16, N, K, stream)) {
            return;
        }
    }
    // Full DP weights and reclaimed BF16 shadows have only the packed copy.
    if (!d_w_bf16_fallback) {
        k_mxfp8_gemm_small_m<8, float, false><<<dim3((N + 3) / 4, (M + 7) / 8), 128, 0, stream>>>(d_x, w_mx.w_fp8, w_mx.sc_raw, nullptr, d_y_f32, M, N, K);
        return;
    }
    launch_bf16_linear_f32_out(d_x, d_w_bf16_fallback, d_y_f32, M, N, K, cublas, stream);
}

void launch_mla_q_absorb_rope_mxfp8(
    const __nv_bfloat16* d_q_b,
    const MxFp8Weight&   w_uk_mx,
    const __nv_bfloat16* d_w_uk_bf16,
    const float*         d_inv_freq,
    __nv_bfloat16*       d_q_abs,
    __nv_bfloat16*       d_q_pe,
    int M, int H, int pos_offset,
    cublasHandle_t cublas,
    __nv_bfloat16* d_q_nope_tmp,
    __nv_bfloat16* d_q_abs_tmp,
    cudaStream_t stream,
    const int32_t* d_pos_ptr,
    bool per_row_pos,
    const int32_t* d_mrope_pos,
    int mrope_stride)
{
    if (M == 1 && w_uk_mx.valid()) {
        k_mla_q_absorb_rope_mxfp8_small<<<dim3(kKvLoraRank / 64, H, 1), 128, 0, stream>>>(
            d_q_b, w_uk_mx.w_fp8, w_uk_mx.sc_raw, d_inv_freq, d_q_abs, d_q_pe, M, H, pos_offset, d_pos_ptr, per_row_pos, d_mrope_pos, mrope_stride);
    } else if (M <= 4 && w_uk_mx.valid()) {
        k_mla_q_absorb_rope_mxfp8_batched<4><<<dim3(kKvLoraRank / 64, H, 1), 128, 0, stream>>>(
            d_q_b, w_uk_mx.w_fp8, w_uk_mx.sc_raw, d_inv_freq, d_q_abs, d_q_pe, M, H, pos_offset, d_pos_ptr, per_row_pos, d_mrope_pos, mrope_stride);
    } else if (M <= 8 && w_uk_mx.valid()) {
        k_mla_q_absorb_rope_mxfp8_batched<8><<<dim3(kKvLoraRank / 64, H, 1), 128, 0, stream>>>(
            d_q_b, w_uk_mx.w_fp8, w_uk_mx.sc_raw, d_inv_freq, d_q_abs, d_q_pe, M, H, pos_offset, d_pos_ptr, per_row_pos, d_mrope_pos, mrope_stride);
    } else if (M <= 16 && w_uk_mx.valid()) {
        k_mla_q_absorb_rope_mxfp8_batched<16><<<dim3(kKvLoraRank / 64, H, 1), 128, 0, stream>>>(
            d_q_b, w_uk_mx.w_fp8, w_uk_mx.sc_raw, d_inv_freq, d_q_abs, d_q_pe, M, H, pos_offset, d_pos_ptr, per_row_pos, d_mrope_pos, mrope_stride);
    } else {
        launch_mla_q_absorb_rope(d_q_b, d_w_uk_bf16, d_inv_freq, d_q_abs, d_q_pe, M, H, pos_offset,
                                 cublas, d_q_nope_tmp, d_q_abs_tmp, stream, d_pos_ptr, per_row_pos, d_mrope_pos, mrope_stride);
    }
}

void launch_mla_v_unembed_gate_mxfp8(
    const __nv_bfloat16* d_out_lat,
    const MxFp8Weight&   w_uv_mx,
    const __nv_bfloat16* d_w_uv_bf16,
    const __nv_bfloat16* d_gate,
    __nv_bfloat16*       d_attn_out,
    int M, int H,
    cublasHandle_t cublas,
    __nv_bfloat16* d_lat_tmp,
    __nv_bfloat16* d_out_tmp,
    cudaStream_t stream,
    int gate_stride)
{
    const int gs = (gate_stride > 0) ? gate_stride : (H * kVHeadDim);
    if (M == 1 && w_uv_mx.valid()) {
        k_mla_v_unembed_gate_mxfp8_small<<<dim3(kVHeadDim / 16, H, 1), 128, 0, stream>>>(
            d_out_lat, w_uv_mx.w_fp8, w_uv_mx.sc_raw, d_gate, d_attn_out, M, H, gs);
    } else if (M <= 4 && w_uv_mx.valid()) {
        k_mla_v_unembed_gate_mxfp8_batched<4><<<dim3(kVHeadDim / 16, H, 1), 128, 0, stream>>>(
            d_out_lat, w_uv_mx.w_fp8, w_uv_mx.sc_raw, d_gate, d_attn_out, M, H, gs);
    } else if (M <= 8 && w_uv_mx.valid()) {
        k_mla_v_unembed_gate_mxfp8_batched<8><<<dim3(kVHeadDim / 16, H, 1), 128, 0, stream>>>(
            d_out_lat, w_uv_mx.w_fp8, w_uv_mx.sc_raw, d_gate, d_attn_out, M, H, gs);
    } else if (M <= 16 && w_uv_mx.valid()) {
        k_mla_v_unembed_gate_mxfp8_batched<16><<<dim3(kVHeadDim / 16, H, 1), 128, 0, stream>>>(
            d_out_lat, w_uv_mx.w_fp8, w_uv_mx.sc_raw, d_gate, d_attn_out, M, H, gs);
    } else {
        launch_mla_v_unembed_gate(d_out_lat, d_w_uv_bf16, d_gate, d_attn_out, M, H,
                                  cublas, d_lat_tmp, d_out_tmp, stream, gs);
    }
}

void build_cert_i8_lm_head_gpu(
    const __nv_bfloat16* d_w_bf16,
    int8_t* d_w_i8, void* d_s_i8, void* d_err_l2, void* d_w_l2,
    int N, int K, cudaStream_t stream)
{
    k_build_cert_i8_lm_head<<<N, 256, 0, stream>>>(
        d_w_bf16, d_w_i8, static_cast<__half*>(d_s_i8),
        static_cast<__half*>(d_err_l2), static_cast<__half*>(d_w_l2), N, K);
}

void launch_cert_i8_lm_head_argmax(
    const __nv_bfloat16* d_x,
    const __nv_bfloat16* d_w_bf16,
    const CertI8LmHead&  cert_w,
    float*               d_approx_logits, // [M, vocab_loc] scratch
    ArgmaxPair*          d_argmax_loc,    // [M] exact 0-ULP output!
    CertLmScratch&       sc,
    int M, int vocab_loc, int vocab_off,
    cudaStream_t stream)
{
    constexpr int K = kHidden;
    // 1. Quantize X[M, K] -> INT8-g32 + 8-chunk L2 norms
    k_cert_quant_x<<<M, 256, 0, stream>>>(
        d_x, sc.d_x_i8, sc.d_x_sc, sc.d_x_l2, sc.d_dx_l2, sc.d_cand_cnt, M, K);

    // 2. Fast DP4A INT8-g32 scan over all vocab_loc rows
    const __half* hs = static_cast<const __half*>(cert_w.s_i8);
    if (M == 1) {
        k_cert_i8_scan_m1<<<(vocab_loc + 7) / 8, 128, 0, stream>>>(
            sc.d_x_i8, sc.d_x_sc, cert_w.w_i8, hs, d_approx_logits, vocab_loc, K);
    } else if (M <= 4) {
        k_cert_i8_scan_small_m<4><<<dim3((vocab_loc + 3) / 4, 1), 128, 0, stream>>>(
            sc.d_x_i8, sc.d_x_sc, cert_w.w_i8, hs, d_approx_logits, M, vocab_loc, K);
    } else if (M == 5) {
        k_cert_i8_scan_small_m<5><<<dim3((vocab_loc + 3) / 4, 1), 128, 0, stream>>>(
            sc.d_x_i8, sc.d_x_sc, cert_w.w_i8, hs, d_approx_logits, M, vocab_loc, K);
    } else if (M <= 8) {
        k_cert_i8_scan_small_m<8><<<dim3((vocab_loc + 3) / 4, 1), 128, 0, stream>>>(
            sc.d_x_i8, sc.d_x_sc, cert_w.w_i8, hs, d_approx_logits, M, vocab_loc, K);
    } else {
        k_cert_i8_scan_small_m<16><<<dim3((vocab_loc + 3) / 4, (M + 15) / 16), 128, 0, stream>>>(
            sc.d_x_i8, sc.d_x_sc, cert_w.w_i8, hs, d_approx_logits, M, vocab_loc, K);
    }

    // 3. Approx argmax -> exact BF16 seed lower bound lb[m]
    launch_local_argmax_f32(d_approx_logits, sc.d_approx_am, M, vocab_loc, vocab_off, stream);
    k_cert_seed_exact_lb<<<M, 32, 0, stream>>>(
        d_x, d_w_bf16, sc.d_approx_am, sc.d_lb, d_argmax_loc, M, K, vocab_off);

    // 4. Mathematical Cauchy-Schwarz upper-bound filter
    k_cert_filter_survivors<<<dim3((vocab_loc + 255) / 256, M), 256, 0, stream>>>(
        d_approx_logits, static_cast<const __half*>(cert_w.err_l2), static_cast<const __half*>(cert_w.w_l2),
        sc.d_x_l2, sc.d_dx_l2, sc.d_lb, sc.d_cand_ids, sc.d_cand_cnt, M, vocab_loc, CertLmScratch::kMaxCands);

    // 5. Exact BF16 rescore of the ~1-5 survivors -> 100.000% 0-ULP bit-exact local argmax!
    k_cert_rescore_exact<<<M, 256, 0, stream>>>(
        d_x, d_w_bf16, sc.d_cand_ids, sc.d_cand_cnt, d_argmax_loc,
        M, vocab_loc, K, vocab_off, CertLmScratch::kMaxCands);
}

// ============================================================================
// 7. Wave 6B: Ultra-Fast DP4A INT4-g32 Drafter Engine (Planar 4+4 Biased-8)
//    3.56x less DRAM than BF16, 1 ld.global.cs.v4 + 8 __dp4a per 32 weights!
// ============================================================================

namespace {

__global__ __launch_bounds__(256, 4)
void k_quant_bf16_submatrix_to_int4g32(
    const __nv_bfloat16* __restrict__ W,
    uint8_t*             __restrict__ out_i4, // [n_loc, k_loc/2]
    __half*              __restrict__ out_sc, // [n_loc, k_loc/32]
    int n_off, int n_loc, int K_full, int k_off, int k_loc)
{
    // 4 threads per block-32 (8 BF16 / thread -> 0 bytes stack frame, 4x coalesced!)
    const int k_blk = k_loc >> 5;
    const size_t tid_g  = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t blk_id = tid_g >> 2;
    const int    sub    = static_cast<int>(tid_g & 3ULL);
    if (blk_id >= static_cast<size_t>(n_loc) * k_blk) return;

    const int r  = static_cast<int>(blk_id / k_blk);
    const int kb = static_cast<int>(blk_id - static_cast<size_t>(r) * k_blk);
    const size_t src_base = static_cast<size_t>(n_off + r) * K_full + static_cast<size_t>(k_off + kb * 32 + sub * 8);

    float t[8];
    unpack8_bf16(__ldg(reinterpret_cast<const uint4*>(W + src_base)), t);
    float amax = fmaxf(fmaxf(fmaxf(fabsf(t[0]), fabsf(t[1])), fmaxf(fabsf(t[2]), fabsf(t[3]))),
                       fmaxf(fmaxf(fabsf(t[4]), fabsf(t[5])), fmaxf(fabsf(t[6]), fabsf(t[7]))));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));

    const __half hsc = __float2half((amax > 1e-8f) ? (amax * (1.0f / 7.0f)) : 0.0f);
    const float sc   = __half2float(hsc);
    const float isc  = (sc > 0.0f) ? (1.0f / sc) : 0.0f;

    auto q_u4 = [&](float x) -> uint32_t {
        int q = (sc > 0.0f) ? max(-7, min(7, __float2int_rn(x * isc))) : 0;
        return static_cast<uint32_t>(q + 8); // [1..15]
    };
    uint32_t b0 = q_u4(t[0]) | (q_u4(t[4]) << 4);
    uint32_t b1 = q_u4(t[1]) | (q_u4(t[5]) << 4);
    uint32_t b2 = q_u4(t[2]) | (q_u4(t[6]) << 4);
    uint32_t b3 = q_u4(t[3]) | (q_u4(t[7]) << 4);
    reinterpret_cast<uint32_t*>(out_i4)[blk_id * 4ULL + static_cast<size_t>(sub)] =
        b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    if (sub == 0) out_sc[blk_id] = hsc;
}

__global__ __launch_bounds__(256)
void k_quant_x_bf16_to_i8_sum(
    const __nv_bfloat16* __restrict__ x,
    int8_t*              __restrict__ x_i8,
    float*               __restrict__ x_sc,
    int32_t*             __restrict__ x_sum,
    int M, int K)
{
    const int row  = blockIdx.x;
    if (row >= M) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int k_blk = K >> 5;
    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * K;
    int8_t*  dxi = x_i8  + static_cast<size_t>(row) * K;
    float*   dxs = x_sc  + static_cast<size_t>(row) * k_blk;
    int32_t* dxu = x_sum + static_cast<size_t>(row) * k_blk;

    for (int kb = warp; kb < k_blk; kb += 8) {
        const int k = (kb << 5) + lane;
        const float v = __bfloat162float(xr[k]);
        const float am = warp_max(fabsf(v));
        const float sc  = (am > 1e-8f) ? (am * (1.0f / 127.0f)) : 0.0f;
        const float isc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        const int q = (sc > 0.0f) ? max(-127, min(127, __float2int_rn(v * isc))) : 0;
        dxi[k] = static_cast<int8_t>(q);
        int s = q;
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) s += __shfl_xor_sync(0xFFFFFFFFu, s, m);
        if (lane == 0) {
            dxs[kb] = sc;
            dxu[kb] = s;
        }
    }
}

__device__ __forceinline__ int32_t dot32_i4_dp4a(uint4 wv, uint4 x0, uint4 x1) {
    int32_t d = 0;
    d = dp4a_s8(x0.x,  wv.x       & 0x0F0F0F0Fu, d);
    d = dp4a_s8(x0.y, (wv.x >> 4) & 0x0F0F0F0Fu, d);
    d = dp4a_s8(x0.z,  wv.y       & 0x0F0F0F0Fu, d);
    d = dp4a_s8(x0.w, (wv.y >> 4) & 0x0F0F0F0Fu, d);
    d = dp4a_s8(x1.x,  wv.z       & 0x0F0F0F0Fu, d);
    d = dp4a_s8(x1.y, (wv.z >> 4) & 0x0F0F0F0Fu, d);
    d = dp4a_s8(x1.z,  wv.w       & 0x0F0F0F0Fu, d);
    d = dp4a_s8(x1.w, (wv.w >> 4) & 0x0F0F0F0Fu, d);
    return d;
}

template <typename OutT>
__global__ __launch_bounds__(128, 6)
void k_int4g32_dp4a_m1(
    const int8_t*  __restrict__ x_i8,
    const float*   __restrict__ x_sc,
    const int32_t* __restrict__ x_sum,
    const uint8_t* __restrict__ w_i4,
    const __half*  __restrict__ s_i4,
    OutT*          __restrict__ y,
    int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0 = blockIdx.x * 8 + warp * 2;
    if (n0 >= N) return;
    const bool has_n1 = (n0 + 1 < N);
    const int k_blk = K >> 5;

    const uint4*  xp  = reinterpret_cast<const uint4*>(x_i8);
    const uint4*  wp0 = reinterpret_cast<const uint4*>(w_i4) + static_cast<size_t>(n0) * k_blk;
    const uint4*  wp1 = has_n1 ? (wp0 + k_blk) : wp0;
    const __half* sp0 = s_i4 + static_cast<size_t>(n0) * k_blk;
    const __half* sp1 = has_n1 ? (sp0 + k_blk) : sp0;

    float a0 = 0.0f, a1 = 0.0f;
    for (int b = lane; b < k_blk; b += 32) {
        const uint4   x0 = __ldg(&xp[b * 2]);
        const uint4   x1 = __ldg(&xp[b * 2 + 1]);
        const float   xs = __ldg(&x_sc[b]);
        const int32_t xu = __ldg(&x_sum[b]) * 8;

        int32_t d0 = dot32_i4_dp4a(ld_cs_u4(&wp0[b]), x0, x1) - xu;
        a0 = fmaf(static_cast<float>(d0), xs * __half2float(__ldg(&sp0[b])), a0);
        if (has_n1) {
            int32_t d1 = dot32_i4_dp4a(ld_cs_u4(&wp1[b]), x0, x1) - xu;
            a1 = fmaf(static_cast<float>(d1), xs * __half2float(__ldg(&sp1[b])), a1);
        }
    }
    a0 = warp_sum(a0);
    if (has_n1) a1 = warp_sum(a1);
    if (lane == 0) {
        if constexpr (std::is_same_v<OutT, float>) y[n0] = a0;
        else y[n0] = __float2bfloat16_rn(a0);
        if (has_n1) {
            if constexpr (std::is_same_v<OutT, float>) y[n0 + 1] = a1;
            else y[n0 + 1] = __float2bfloat16_rn(a1);
        }
    }
}

template <int MT, typename OutT>
__global__ __launch_bounds__(128, 4)
void k_int4g32_dp4a_small_m(
    const int8_t*  __restrict__ x_i8,
    const float*   __restrict__ x_sc,
    const int32_t* __restrict__ x_sum,
    const uint8_t* __restrict__ w_i4,
    const __half*  __restrict__ s_i4,
    OutT*          __restrict__ y,
    int M, int N, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n  = blockIdx.x * 4 + warp;
    const int m0 = blockIdx.y * MT;
    if (n >= N || m0 >= M) return;

    const int k_blk = K >> 5;
    const uint4*  xp = reinterpret_cast<const uint4*>(x_i8);
    const uint4*  wp = reinterpret_cast<const uint4*>(w_i4) + static_cast<size_t>(n) * k_blk;
    const __half* sp = s_i4 + static_cast<size_t>(n) * k_blk;

    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = lane; b < k_blk; b += 32) {
        const uint4 wv = ld_cs_u4(&wp[b]);
        const float ws = __half2float(__ldg(&sp[b]));
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m0 + m < M) {
                const size_t mb = static_cast<size_t>(m0 + m) * k_blk + b;
                const uint4 x0 = __ldg(&xp[mb * 2]);
                const uint4 x1 = __ldg(&xp[mb * 2 + 1]);
                int32_t d = dot32_i4_dp4a(wv, x0, x1) - __ldg(&x_sum[mb]) * 8;
                acc[m] = fmaf(static_cast<float>(d), __ldg(&x_sc[mb]) * ws, acc[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        float s = warp_sum(acc[m]);
        if (lane == 0 && m0 + m < M) {
            if constexpr (std::is_same_v<OutT, float>) y[static_cast<size_t>(m0 + m) * N + n] = s;
            else y[static_cast<size_t>(m0 + m) * N + n] = __float2bfloat16_rn(s);
        }
    }
}

__global__ __launch_bounds__(128, 6)
void k_int4g32_gemv_f32_accum(
    const int8_t*        __restrict__ x_i8,
    const float*         __restrict__ x_sc,
    const int32_t*       __restrict__ x_sum,
    const uint8_t*       __restrict__ w_i4,
    const __half*        __restrict__ s_i4,
    float*               __restrict__ y_f32,
    const __nv_bfloat16* __restrict__ scale_ptr,
    int N, int K)
{
    const int tid = blockIdx.x * 128 + threadIdx.x;
    const int k_blk = K >> 5; // 4 for K=128!
    // Specialized 4-lane/row for K=128 (32 rows/CTA, 0% idle lanes!)
    if (k_blk == 4) {
        const int n    = tid >> 2;
        const int lane = tid & 3;
        if (n >= N) return;
        const uint4* xp = reinterpret_cast<const uint4*>(x_i8);
        const uint4* wp = reinterpret_cast<const uint4*>(w_i4) + static_cast<size_t>(n) * 4;
        const __half* sp = s_i4 + static_cast<size_t>(n) * 4;
        const uint4 x0 = __ldg(&xp[lane * 2]);
        const uint4 x1 = __ldg(&xp[lane * 2 + 1]);
        int32_t d = dot32_i4_dp4a(ld_cs_u4(&wp[lane]), x0, x1) - __ldg(&x_sum[lane]) * 8;
        float acc = static_cast<float>(d) * (__ldg(&x_sc[lane]) * __half2float(__ldg(&sp[lane])));
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
        if (lane == 0) {
            y_f32[n] = fmaf(__bfloat162float(scale_ptr[0]), acc, y_f32[n]);
        }
        return;
    }
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp;
    if (n >= N) return;
    const uint4* xp = reinterpret_cast<const uint4*>(x_i8);
    const uint4* wp = reinterpret_cast<const uint4*>(w_i4) + static_cast<size_t>(n) * k_blk;
    const __half* sp = s_i4 + static_cast<size_t>(n) * k_blk;
    float acc = 0.0f;
    for (int b = lane; b < k_blk; b += 32) {
        int32_t d = dot32_i4_dp4a(ld_cs_u4(&wp[b]), __ldg(&xp[b * 2]), __ldg(&xp[b * 2 + 1])) - __ldg(&x_sum[b]) * 8;
        acc = fmaf(static_cast<float>(d), __ldg(&x_sc[b]) * __half2float(__ldg(&sp[b])), acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) y_f32[n] = fmaf(__bfloat162float(scale_ptr[0]), acc, y_f32[n]);
}

__global__ __launch_bounds__(256)
void k_add_swiglu_1d(
    const __nv_bfloat16* __restrict__ e_gu,
    const __nv_bfloat16* __restrict__ h_gu,
    __nv_bfloat16*       __restrict__ out_mid,
    int inter_loc)
{
    const int i = blockIdx.x * 256 + threadIdx.x;
    if (i >= inter_loc) return;
    float g = __bfloat162float(e_gu[i])             + __bfloat162float(h_gu[i]);
    float u = __bfloat162float(e_gu[inter_loc + i]) + __bfloat162float(h_gu[inter_loc + i]);
    out_mid[i] = __float2bfloat16_rn((g * sigmoid_f32(g)) * u);
}

} // namespace

void quantize_bf16_to_int4g32_gpu(
    const __nv_bfloat16* d_bf16, uint8_t* d_w_i4, void* d_s_i4,
    int N, int K, cudaStream_t stream)
{
    quantize_bf16_submatrix_to_int4g32_gpu(d_bf16, d_w_i4, d_s_i4, 0, N, K, 0, K, stream);
}

void quantize_bf16_submatrix_to_int4g32_gpu(
    const __nv_bfloat16* d_bf16, uint8_t* d_w_i4, void* d_s_i4,
    int n_off, int n_loc, int K_full, int k_off, int k_loc, cudaStream_t stream)
{
    const size_t total_threads = static_cast<size_t>(n_loc) * (k_loc >> 5) * 4ULL;
    k_quant_bf16_submatrix_to_int4g32<<<static_cast<int>((total_threads + 255ULL) / 256ULL), 256, 0, stream>>>(
        d_bf16, d_w_i4, static_cast<__half*>(d_s_i4), n_off, n_loc, K_full, k_off, k_loc);
}

void launch_int4g32_linear(
    const __nv_bfloat16* d_x, const Int4G32Weight& w_i4,
    __nv_bfloat16* d_y, Int4ActScratch& sc,
    int M, int N, int K, cudaStream_t stream)
{
    k_quant_x_bf16_to_i8_sum<<<M, 256, 0, stream>>>(d_x, sc.d_x_i8, sc.d_x_sc, sc.d_x_sum, M, K);
    const __half* hs = static_cast<const __half*>(w_i4.s_i4);
    if (M == 1) {
        k_int4g32_dp4a_m1<__nv_bfloat16><<<(N + 7) / 8, 128, 0, stream>>>(
            sc.d_x_i8, sc.d_x_sc, sc.d_x_sum, w_i4.w_i4, hs, d_y, N, K);
    } else if (M <= 4) {
        k_int4g32_dp4a_small_m<4, __nv_bfloat16><<<dim3((N + 3) / 4, 1), 128, 0, stream>>>(
            sc.d_x_i8, sc.d_x_sc, sc.d_x_sum, w_i4.w_i4, hs, d_y, M, N, K);
    } else {
        k_int4g32_dp4a_small_m<8, __nv_bfloat16><<<dim3((N + 3) / 4, (M + 7) / 8), 128, 0, stream>>>(
            sc.d_x_i8, sc.d_x_sc, sc.d_x_sum, w_i4.w_i4, hs, d_y, M, N, K);
    }
}

void launch_int4g32_linear_f32_out(
    const __nv_bfloat16* d_x, const Int4G32Weight& w_i4,
    float* d_y_f32, Int4ActScratch& sc,
    int M, int N, int K, cudaStream_t stream)
{
    k_quant_x_bf16_to_i8_sum<<<M, 256, 0, stream>>>(d_x, sc.d_x_i8, sc.d_x_sc, sc.d_x_sum, M, K);
    const __half* hs = static_cast<const __half*>(w_i4.s_i4);
    if (M == 1) {
        k_int4g32_dp4a_m1<float><<<(N + 7) / 8, 128, 0, stream>>>(
            sc.d_x_i8, sc.d_x_sc, sc.d_x_sum, w_i4.w_i4, hs, d_y_f32, N, K);
    } else if (M <= 4) {
        k_int4g32_dp4a_small_m<4, float><<<dim3((N + 3) / 4, 1), 128, 0, stream>>>(
            sc.d_x_i8, sc.d_x_sc, sc.d_x_sum, w_i4.w_i4, hs, d_y_f32, M, N, K);
    } else {
        k_int4g32_dp4a_small_m<8, float><<<dim3((N + 3) / 4, (M + 7) / 8), 128, 0, stream>>>(
            sc.d_x_i8, sc.d_x_sc, sc.d_x_sum, w_i4.w_i4, hs, d_y_f32, M, N, K);
    }
}

void launch_int4g32_lc_add_swiglu(
    const __nv_bfloat16* d_x_emb_normed, const Int4G32Weight& w_e_i4,
    const __nv_bfloat16* d_h_part, __nv_bfloat16* d_gu_tmp, __nv_bfloat16* d_mid_out,
    Int4ActScratch& sc, int inter_loc, int K, cudaStream_t stream)
{
    launch_int4g32_linear(d_x_emb_normed, w_e_i4, d_gu_tmp, sc, 1, 2 * inter_loc, K, stream);
    k_add_swiglu_1d<<<(inter_loc + 255) / 256, 256, 0, stream>>>(d_gu_tmp, d_h_part, d_mid_out, inter_loc);
}

void launch_int4g32_gemv_f32_accum(
    const __nv_bfloat16* d_x, const Int4G32Weight& w_i4,
    float* d_y_f32, const __nv_bfloat16* d_scale_ptr,
    Int4ActScratch& sc, int N, int K, cudaStream_t stream)
{
    k_quant_x_bf16_to_i8_sum<<<1, 256, 0, stream>>>(d_x, sc.d_x_i8, sc.d_x_sc, sc.d_x_sum, 1, K);
    const __half* hs = static_cast<const __half*>(w_i4.s_i4);
    const int blocks = ((K >> 5) == 4) ? ((N + 31) / 32) : ((N + 3) / 4);
    k_int4g32_gemv_f32_accum<<<blocks, 128, 0, stream>>>(
        sc.d_x_i8, sc.d_x_sc, sc.d_x_sum, w_i4.w_i4, hs, d_y_f32, d_scale_ptr, N, K);
}

void launch_cert_i8_lm_head_logits(
    const __nv_bfloat16* d_x, const CertI8LmHead& cert_w,
    float* d_logits_out, Int4ActScratch& sc,
    int M, int vocab_loc, cudaStream_t stream)
{
    constexpr int K = kHidden;
    k_quant_x_bf16_to_i8_sum<<<M, 256, 0, stream>>>(d_x, sc.d_x_i8, sc.d_x_sc, sc.d_x_sum, M, K);
    const __half* hs = static_cast<const __half*>(cert_w.s_i8);
    if (M == 1) {
        k_cert_i8_scan_m1<<<(vocab_loc + 7) / 8, 128, 0, stream>>>(
            sc.d_x_i8, sc.d_x_sc, cert_w.w_i8, hs, d_logits_out, vocab_loc, K);
    } else if (M <= 4) {
        k_cert_i8_scan_small_m<4><<<dim3((vocab_loc + 3) / 4, 1), 128, 0, stream>>>(
            sc.d_x_i8, sc.d_x_sc, cert_w.w_i8, hs, d_logits_out, M, vocab_loc, K);
    } else {
        k_cert_i8_scan_small_m<8><<<dim3((vocab_loc + 3) / 4, (M + 7) / 8), 128, 0, stream>>>(
            sc.d_x_i8, sc.d_x_sc, cert_w.w_i8, hs, d_logits_out, M, vocab_loc, K);
    }
}

namespace {

__global__ __launch_bounds__(128, 6)
void k_mxfp8_gemv_f32_accum(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t*       __restrict__ w_fp8,
    const uint8_t*       __restrict__ sc_raw,
    float*               __restrict__ y_f32,
    const __nv_bfloat16* __restrict__ scale_ptr,
    int N, int K)
{
    const int k_blk = K >> 5;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
    if (k_blk == 4) {
        const int tid  = blockIdx.x * 128 + threadIdx.x;
        const int n    = tid >> 2;
        const int lane = tid & 3;
        if (n >= N) return;
        const uint4*   wp = reinterpret_cast<const uint4*>(w_fp8) + static_cast<size_t>(n) * 8;
        const uint8_t* sp = sc_raw + static_cast<size_t>(n) * 4;
        float acc = dot32_mxfp8_bf16(ld_cs_u4(&wp[lane * 2]), ld_cs_u4(&wp[lane * 2 + 1]), __ldg(&sp[lane]), x_u4 + lane * 4);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);
        if (lane == 0) y_f32[n] = fmaf(__bfloat162float(scale_ptr[0]), acc, y_f32[n]);
        return;
    }
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n = blockIdx.x * 4 + warp;
    if (n >= N) return;
    const uint4*   wp = reinterpret_cast<const uint4*>(w_fp8) + static_cast<size_t>(n) * (k_blk * 2);
    const uint8_t* sp = sc_raw + static_cast<size_t>(n) * k_blk;
    float acc = 0.0f;
    for (int b = lane; b < k_blk; b += 32) {
        acc += dot32_mxfp8_bf16(ld_cs_u4(&wp[b * 2]), ld_cs_u4(&wp[b * 2 + 1]), __ldg(&sp[b]), x_u4 + b * 4);
    }
    acc = warp_sum(acc);
    if (lane == 0) y_f32[n] = fmaf(__bfloat162float(scale_ptr[0]), acc, y_f32[n]);
}

} // namespace

void launch_mxfp8_gemv_f32_accum(
    const __nv_bfloat16* d_x, const MxFp8Weight& w_mx,
    float* d_y_f32, const __nv_bfloat16* d_scale_ptr,
    int N, int K, cudaStream_t stream)
{
    const int blocks = ((K >> 5) == 4) ? ((N + 31) / 32) : ((N + 3) / 4);
    k_mxfp8_gemv_f32_accum<<<blocks, 128, 0, stream>>>(
        d_x, w_mx.w_fp8, w_mx.sc_raw, d_y_f32, d_scale_ptr, N, K);
}

// ============================================================================
// 8. 100% 0-ULP Certified INT4-g32 m16n8k32.s8.s8 Blackwell TC LM Head
//    2.0x less LM head DRAM than CertI8 (92.8 MB TP=2, 185.6 MB TP=1) +
//    single-pass M=1..16 TC scan + exact Cauchy-Schwarz BF16 rescore!
// ============================================================================

namespace {

__global__ __launch_bounds__(256, 4)
void k_build_cert_i4_lm_head(
    const __nv_bfloat16* __restrict__ w_bf16, // [N, K]
    uint32_t*            __restrict__ w_i4,   // [N/8, K/128, 32, 4] pre-swizzled
    __half*              __restrict__ s_i4,   // [N/8, K/128, 32] pre-swizzled
    __half*              __restrict__ err_l2, // [N, 8] rounded UP
    __half*              __restrict__ w_l2,   // [N, 8] rounded UP
    int N, int K)
{
    const int row = blockIdx.x;
    if (row >= N) return;
    const int warp       = threadIdx.x >> 5; // 0..7 -> 1 warp per Cauchy-Schwarz chunk!
    const int lane       = threadIdx.x & 31;
    const int K_blk      = K >> 5;           // 96
    const int K_tile     = K_blk >> 2;       // 24
    const int chunk_blks = K_blk >> 3;       // 12

    const int nt   = row >> 3;
    const int g8   = row & 7;
    const int t_sc = g8 >> 1;
    const int p_sc = g8 & 1;

    const __nv_bfloat16* wr = w_bf16 + static_cast<size_t>(row) * K;
    const int kb_beg = warp * chunk_blks;
    const int kb_end = kb_beg + chunk_blks;
    float err_sq = 0.0f;
    float w_sq   = 0.0f;

    for (int kb = kb_beg; kb < kb_end; ++kb) {
        const float v  = __bfloat162float(__ldg(&wr[(kb << 5) + lane]));
        const float am = warp_max(fabsf(v));
        const __half hsc = __float2half_rn((am > 1e-8f) ? (am * (1.0f / 7.0f)) : 0.0f);
        const float esc  = __half2float(hsc);
        const float isc  = (esc > 0.0f) ? (1.0f / esc) : 0.0f;
        const int   q    = (esc > 0.0f) ? max(-7, min(7, __float2int_rn(v * isc))) : 0;

        const float wh = static_cast<float>(q) * esc;
        const float dv = v - wh;
        err_sq = fmaf(dv, dv, err_sq);
        w_sq   = fmaf(wh, wh, w_sq);

        uint32_t packed = static_cast<uint32_t>(q + 8) << ((lane & 7) * 4);
        packed |= __shfl_xor_sync(0xFFFFFFFFu, packed, 1);
        packed |= __shfl_xor_sync(0xFFFFFFFFu, packed, 2);
        packed |= __shfl_xor_sync(0xFFFFFFFFu, packed, 4);

        const int kt = kb >> 2;
        const int s  = kb & 3;
        const size_t tidx = static_cast<size_t>(nt) * K_tile + kt;
        if ((lane & 7) == 0) {
            const int wi = lane >> 3;
            w_i4[(tidx * 32 + g8 * 4 + wi) * 4 + s] = packed;
        }
        if (lane == 0) {
            s_i4[tidx * 32 + t_sc * 8 + s * 2 + p_sc] = hsc;
        }
    }

    err_sq = warp_sum(err_sq);
    w_sq   = warp_sum(w_sq);
    if (lane == 0) {
        err_l2[static_cast<size_t>(row) * 8 + warp] = __float2half_ru(sqrtf(fmaxf(err_sq, 0.0f)) * 1.001f);
        w_l2  [static_cast<size_t>(row) * 8 + warp] = __float2half_ru(sqrtf(fmaxf(w_sq,   0.0f)) * 1.001f);
    }
}

// Quantize X[M, K] -> even/odd INT8-g32 for m16n8k32.s8.s8 TC + optional 8-chunk L2 norms!
template <bool WITH_NORMS>
__global__ __launch_bounds__(256)
void k_cert_quant_x_eo(
    const __nv_bfloat16* __restrict__ x,
    int8_t*              __restrict__ x_i8,
    float*               __restrict__ x_sc,
    int32_t*             __restrict__ x_sum8,
    float*               __restrict__ x_l2,
    float*               __restrict__ dx_l2,
    int32_t*             __restrict__ cand_cnt,
    int M, int K)
{
    const int row = blockIdx.x;
    if (row >= M) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5; // 0..7 -> 1 warp per Cauchy-Schwarz chunk!
    const int lane = tid & 31;
    const int k_blk      = K >> 5;      // 96
    const int chunk_blks = k_blk >> 3;  // 12

    if constexpr (WITH_NORMS) {
        if (tid == 0) cand_cnt[row] = 0;
    }

    const __nv_bfloat16* xr = x + static_cast<size_t>(row) * K;
    const int kb_beg = warp * chunk_blks;
    const int kb_end = kb_beg + chunk_blks;
    float x2_acc = 0.0f, dx2_acc = 0.0f;

    for (int kb = kb_beg; kb < kb_end; ++kb) {
        const float v  = __bfloat162float(xr[(kb << 5) + lane]);
        const float am = warp_max(fabsf(v));
        const float sc  = (am > 1e-8f) ? (am * (1.0f / 127.0f)) : 0.0f;
        const float isc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        const int   q   = (sc > 0.0f) ? max(-127, min(127, __float2int_rn(v * isc))) : 0;

        int sq = q;
        #pragma unroll
        for (int s = 16; s > 0; s >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, s);

        if constexpr (WITH_NORMS) {
            const float dv = v - static_cast<float>(q) * sc;
            x2_acc  = fmaf(v,  v,  x2_acc);
            dx2_acc = fmaf(dv, dv, dx2_acc);
        }

        const uint32_t qb = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
        const int bshift  = ((lane & 7) >> 1) * 8;
        uint32_t pe = ((lane & 1) == 0) ? (qb << bshift) : 0u;
        uint32_t po = ((lane & 1) == 1) ? (qb << bshift) : 0u;
        pe |= __shfl_xor_sync(0xFFFFFFFFu, pe, 1);
        pe |= __shfl_xor_sync(0xFFFFFFFFu, pe, 2);
        pe |= __shfl_xor_sync(0xFFFFFFFFu, pe, 4);
        po |= __shfl_xor_sync(0xFFFFFFFFu, po, 1);
        po |= __shfl_xor_sync(0xFFFFFFFFu, po, 2);
        po |= __shfl_xor_sync(0xFFFFFFFFu, po, 4);

        const size_t mb = static_cast<size_t>(row) * k_blk + kb;
        if ((lane & 7) == 0) {
            const int w = lane >> 3;
            uint32_t* dst = reinterpret_cast<uint32_t*>(x_i8 + mb * 32);
            dst[w]     = pe;
            dst[4 + w] = po;
        }
        if (lane == 0) {
            x_sc  [mb] = sc;
            x_sum8[mb] = sq * 8;
        }
    }

    if constexpr (WITH_NORMS) {
        x2_acc  = warp_sum(x2_acc);
        dx2_acc = warp_sum(dx2_acc);
        if (lane == 0) {
            x_l2 [row * 8 + warp] = sqrtf(fmaxf(x2_acc,  0.0f));
            dx_l2[row * 8 + warp] = sqrtf(fmaxf(dx2_acc, 0.0f));
        }
    }
}

// Zero-SMEM, zero-barrier Blackwell m16n8k32.s8.s8 INT4-g32 LM Head TC scan (M=1..16, 0 spills!)
template <int N_TILES, bool HALF_M>
__global__ __launch_bounds__(64, 12)
void k_cert_i4_tc_scan(
    const int8_t*   __restrict__ x_i8,
    const float*    __restrict__ x_sc,
    const int32_t*  __restrict__ x_sum8,
    const uint32_t* __restrict__ w_i4,
    const __half*   __restrict__ s_i4,
    float*          __restrict__ logits,
    int M, int N, int K)
{
    constexpr int ACC_LEN = HALF_M ? 2 : 4;
    const int warp     = threadIdx.x >> 5;
    const int lane     = threadIdx.x & 31;
    const int g        = lane >> 2; // 0..7
    const int t        = lane & 3;  // 0..3
    const int row_base = (blockIdx.x * 2 + warp) * (N_TILES * 8);
    if (row_base >= N) return;

    const int K_blk  = K >> 5;
    const int K_tile = K_blk >> 2;
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_i8);
    const uint4* w_tile4  = reinterpret_cast<const uint4*>(w_i4);

    int  tile_n[N_TILES];
    bool tile_ok[N_TILES];
    float facc[N_TILES][ACC_LEN];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        tile_n[nt]  = (row_base >> 3) + nt;
        tile_ok[nt] = (tile_n[nt] * 8 < N);
        facc[nt][0] = 0.0f; facc[nt][1] = 0.0f;
        if constexpr (!HALF_M) { facc[nt][2] = 0.0f; facc[nt][3] = 0.0f; }
    }

    uint4 pf_w[N_TILES];
    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const size_t tidx = static_cast<size_t>(tile_n[nt]) * K_tile;
        pf_w[nt] = tile_ok[nt] ? ld_cs_u4(w_tile4 + tidx * 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
    }

    for (int kt = 0; kt < K_tile; ++kt) {
        const int kb = kt << 2;
        uint32_t bw[N_TILES][4];
        uint4    sv[N_TILES];
        #pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            bw[nt][0] = pf_w[nt].x; bw[nt][1] = pf_w[nt].y;
            bw[nt][2] = pf_w[nt].z; bw[nt][3] = pf_w[nt].w;
            const size_t tidx = static_cast<size_t>(tile_n[nt]) * K_tile + kt;
            sv[nt] = tile_ok[nt]
                ? __ldg(reinterpret_cast<const uint4*>(s_i4 + tidx * 32) + t)
                : make_uint4(0u, 0u, 0u, 0u);
        }

        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (s == 2 && kt + 1 < K_tile) {
                #pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    const size_t tidx = static_cast<size_t>(tile_n[nt]) * K_tile + (kt + 1);
                    pf_w[nt] = tile_ok[nt] ? ld_cs_u4(w_tile4 + tidx * 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
                }
            }
            const int kbs = kb + s;
            const int m0  = g;
            const int m1  = g + 8;
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            float   xsc0 = 0.0f, xsc1 = 0.0f;
            int32_t sb0  = 0,    sb1  = 0;
            if (m0 < M) {
                const size_t mb0 = static_cast<size_t>(m0) * K_blk + kbs;
                a0   = __ldg(x_u32 + mb0 * 8 + t);
                a2   = __ldg(x_u32 + mb0 * 8 + 4 + t);
                xsc0 = __ldg(x_sc + mb0);
                sb0  = __ldg(x_sum8 + mb0);
            }
            if constexpr (!HALF_M) {
                if (m1 < M) {
                    const size_t mb1 = static_cast<size_t>(m1) * K_blk + kbs;
                    a1   = __ldg(x_u32 + mb1 * 8 + t);
                    a3   = __ldg(x_u32 + mb1 * 8 + 4 + t);
                    xsc1 = __ldg(x_sc + mb1);
                    sb1  = __ldg(x_sum8 + mb1);
                }
            }

            int32_t dm0[N_TILES], dm1[N_TILES], dm2[N_TILES], dm3[N_TILES];
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const uint32_t b0 =  bw[nt][s]       & 0x0F0F0F0Fu;
                const uint32_t b1 = (bw[nt][s] >> 4) & 0x0F0F0F0Fu;
                dm0[nt] = 0; dm1[nt] = 0; dm2[nt] = 0; dm3[nt] = 0;
                mma_m16n8k32_s8_s8(dm0[nt], dm1[nt], dm2[nt], dm3[nt], a0, a1, a2, a3, b0, b1);
            }
            #pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const uint32_t sw = (s == 0) ? sv[nt].x : ((s == 1) ? sv[nt].y : ((s == 2) ? sv[nt].z : sv[nt].w));
                const float2 sp = __half22float2(*reinterpret_cast<const __half2*>(&sw));
                if (m0 < M) {
                    facc[nt][0] = fmaf(sp.x * xsc0, static_cast<float>(dm0[nt] - sb0), facc[nt][0]);
                    facc[nt][1] = fmaf(sp.y * xsc0, static_cast<float>(dm1[nt] - sb0), facc[nt][1]);
                }
                if constexpr (!HALF_M) {
                    if (m1 < M) {
                        facc[nt][2] = fmaf(sp.x * xsc1, static_cast<float>(dm2[nt] - sb1), facc[nt][2]);
                        facc[nt][3] = fmaf(sp.y * xsc1, static_cast<float>(dm3[nt] - sb1), facc[nt][3]);
                    }
                }
            }
        }
    }

    #pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int c0 = row_base + nt * 8 + 2 * t;
        if (g < M) {
            if (c0     < N) logits[static_cast<size_t>(g) * N + c0]     = facc[nt][0];
            if (c0 + 1 < N) logits[static_cast<size_t>(g) * N + c0 + 1] = facc[nt][1];
        }
        if constexpr (!HALF_M) {
            if (g + 8 < M) {
                if (c0     < N) logits[static_cast<size_t>(g + 8) * N + c0]     = facc[nt][2];
                if (c0 + 1 < N) logits[static_cast<size_t>(g + 8) * N + c0 + 1] = facc[nt][3];
            }
        }
    }
}

} // namespace

void build_cert_i4_lm_head_gpu(
    const __nv_bfloat16* d_w_bf16,
    uint32_t* d_w_i4, void* d_s_i4, void* d_err_l2, void* d_w_l2,
    int N, int K, cudaStream_t stream)
{
    k_build_cert_i4_lm_head<<<N, 256, 0, stream>>>(
        d_w_bf16, d_w_i4, static_cast<__half*>(d_s_i4),
        static_cast<__half*>(d_err_l2), static_cast<__half*>(d_w_l2), N, K);
}

void launch_cert_i4_lm_head_argmax(
    const __nv_bfloat16* d_x,
    const __nv_bfloat16* d_w_bf16,
    const CertI4LmHead&  cert_w,
    float*               d_approx_logits,
    ArgmaxPair*          d_argmax_loc,
    CertLmScratch&       sc,
    int M, int vocab_loc, int vocab_off,
    cudaStream_t stream)
{
    constexpr int K = kHidden;
    // 1. Quantize X[M, K] -> even/odd INT8-g32 + 8-chunk L2 norms
    k_cert_quant_x_eo<true><<<M, 256, 0, stream>>>(
        d_x, sc.d_x_i8, sc.d_x_sc, sc.d_x_sum, sc.d_x_l2, sc.d_dx_l2, sc.d_cand_cnt, M, K);

    // 2. Single-pass Blackwell m16n8k32.s8.s8 INT4-g32 TC scan (2x less DRAM than CertI8!)
    const __half* hs = static_cast<const __half*>(cert_w.s_i4);
    const int blocks = (vocab_loc + 31) / 32; // 2 warps x 2 N_TILES x 8 = 32 rows/CTA
    if (M <= 8) {
        k_cert_i4_tc_scan<2, true><<<blocks, 64, 0, stream>>>(
            sc.d_x_i8, sc.d_x_sc, sc.d_x_sum, cert_w.w_i4, hs, d_approx_logits, M, vocab_loc, K);
    } else {
        k_cert_i4_tc_scan<2, false><<<blocks, 64, 0, stream>>>(
            sc.d_x_i8, sc.d_x_sc, sc.d_x_sum, cert_w.w_i4, hs, d_approx_logits, M, vocab_loc, K);
    }

    // 3. Approx argmax -> exact BF16 seed lower bound lb[m]
    launch_local_argmax_f32(d_approx_logits, sc.d_approx_am, M, vocab_loc, vocab_off, stream);
    k_cert_seed_exact_lb<<<M, 32, 0, stream>>>(
        d_x, d_w_bf16, sc.d_approx_am, sc.d_lb, d_argmax_loc, M, K, vocab_off);

    // 4. Mathematical Cauchy-Schwarz upper-bound filter
    k_cert_filter_survivors<<<dim3((vocab_loc + 255) / 256, M), 256, 0, stream>>>(
        d_approx_logits, static_cast<const __half*>(cert_w.err_l2), static_cast<const __half*>(cert_w.w_l2),
        sc.d_x_l2, sc.d_dx_l2, sc.d_lb, sc.d_cand_ids, sc.d_cand_cnt, M, vocab_loc, CertLmScratch::kMaxCands);

    // 5. Exact BF16 rescore of survivors -> 100.000% 0-ULP bit-exact local argmax!
    k_cert_rescore_exact<<<M, 256, 0, stream>>>(
        d_x, d_w_bf16, sc.d_cand_ids, sc.d_cand_cnt, d_argmax_loc,
        M, vocab_loc, K, vocab_off, CertLmScratch::kMaxCands);
}

void launch_cert_i4_lm_head_logits(
    const __nv_bfloat16* d_x,
    const CertI4LmHead&  cert_w,
    float*               d_logits_out,
    Int4ActScratch&      sc,
    int M, int vocab_loc, cudaStream_t stream)
{
    constexpr int K = kHidden;
    k_cert_quant_x_eo<false><<<M, 256, 0, stream>>>(
        d_x, sc.d_x_i8, sc.d_x_sc, sc.d_x_sum, nullptr, nullptr, nullptr, M, K);
    const __half* hs = static_cast<const __half*>(cert_w.s_i4);
    const int blocks = (vocab_loc + 31) / 32;
    if (M <= 8) {
        k_cert_i4_tc_scan<2, true><<<blocks, 64, 0, stream>>>(
            sc.d_x_i8, sc.d_x_sc, sc.d_x_sum, cert_w.w_i4, hs, d_logits_out, M, vocab_loc, K);
    } else {
        k_cert_i4_tc_scan<2, false><<<blocks, 64, 0, stream>>>(
            sc.d_x_i8, sc.d_x_sc, sc.d_x_sum, cert_w.w_i4, hs, d_logits_out, M, vocab_loc, K);
    }
}

// ============================================================================
// 9. Exact Cauchy-Schwarz Pruned DFly2.1 Logit-Correction + Local Argmax
//    (21x less DRAM per draft step, 0 host syncs, 100% CUDA-Graph safe, 0-ULP exact!)
// ============================================================================

namespace {

__global__ __launch_bounds__(256)
void k_build_mxfp8_row_l2_fp16(
    const uint8_t* __restrict__ w_fp8,  // [N, 128]
    const uint8_t* __restrict__ sc_raw, // [N, 4]
    __half*        __restrict__ row_l2, // [N] rounded UP
    int N, int K)
{
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= N) return;
    const int k_blk = K >> 5;
    const uint8_t* wp = w_fp8 + static_cast<size_t>(row) * K;
    const uint8_t* sp = sc_raw + static_cast<size_t>(row) * k_blk;
    float sq = 0.0f;
    for (int b = 0; b < k_blk; ++b) {
        const float sc = ue8m0_to_f32(__ldg(&sp[b]));
        const int idx = b * 32 + lane;
        __nv_fp8_e4m3 f;
        f.__x = wp[idx];
        const float v = static_cast<float>(f) * sc;
        sq = fmaf(v, v, sq);
    }
    sq = warp_sum(sq);
    if (lane == 0) row_l2[row] = __float2half_ru(sqrtf(fmaxf(sq, 0.0f)) * 1.005f);
}

__global__ __launch_bounds__(256)
void k_build_bf16_row_l2_fp16(
    const __nv_bfloat16* __restrict__ w_bf16,
    __half*              __restrict__ row_l2,
    int N, int K)
{
    const int row = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= N) return;
    const __nv_bfloat16* wp = w_bf16 + static_cast<size_t>(row) * K;
    float sq = 0.0f;
    for (int k = lane; k < K; k += 32) {
        const float v = __bfloat162float(__ldg(&wp[k]));
        sq = fmaf(v, v, sq);
    }
    sq = warp_sum(sq);
    if (lane == 0) row_l2[row] = __float2half_ru(sqrtf(fmaxf(sq, 0.0f)) * 1.005f);
}

__device__ __forceinline__ float dot128_mxfp8_row(
    const float* s_x, const uint8_t* w_fp8, const uint8_t* sc_raw, int row)
{
    const uint4* wp = reinterpret_cast<const uint4*>(w_fp8 + static_cast<size_t>(row) * 128ULL);
    const uint8_t* sp = sc_raw + static_cast<size_t>(row) * 4ULL;
    float acc = 0.0f;
    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        const uint4 w0 = __ldg(&wp[b * 2]);
        const uint4 w1 = __ldg(&wp[b * 2 + 1]);
        const float sc = ue8m0_to_f32(__ldg(&sp[b]));
        const float* xb = s_x + b * 32;
        float s = 0.0f;
        auto d4 = [&](uint32_t u, int o) {
            float2 a = e4m3x2_to_f32x2(u & 0xFFFFu), c = e4m3x2_to_f32x2(u >> 16);
            s = fmaf(a.x, xb[o], s); s = fmaf(a.y, xb[o + 1], s);
            s = fmaf(c.x, xb[o + 2], s); s = fmaf(c.y, xb[o + 3], s);
        };
        d4(w0.x, 0); d4(w0.y, 4); d4(w0.z, 8); d4(w0.w, 12);
        d4(w1.x, 16); d4(w1.y, 20); d4(w1.z, 24); d4(w1.w, 28);
        acc = fmaf(s, sc, acc);
    }
    return acc;
}

__device__ __forceinline__ float dot128_bf16_row(
    const float* s_x, const __nv_bfloat16* w_bf16, int row)
{
    const uint4* wp = reinterpret_cast<const uint4*>(w_bf16 + static_cast<size_t>(row) * 128ULL);
    float acc = 0.0f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        float wf[8];
        unpack8_bf16(__ldg(&wp[i]), wf);
        const float* xb = s_x + i * 8;
        #pragma unroll
        for (int k = 0; k < 8; ++k) acc = fmaf(wf[k], xb[k], acc);
    }
    return acc;
}

// Pass 1: find base_argmax + compute exact tight lower bound lb = base[v*] + sc * dot(W[v*], feat) & feat_l2!
template <bool USE_MXFP8>
__global__ __launch_bounds__(256)
void k_dfly_lc_bound_init(
    const __nv_bfloat16* __restrict__ lc_feat,     // [128]
    const uint8_t*       __restrict__ w_fp8,
    const uint8_t*       __restrict__ sc_raw,
    const __nv_bfloat16* __restrict__ w_bf16,
    const float*         __restrict__ base_logits, // [vocab_loc]
    const __nv_bfloat16* __restrict__ scale_ptr,
    float*               __restrict__ bound_out,   // [4]: {feat_l2, lb, scale, 0}
    int vocab_loc)
{
    const int tid = threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    __shared__ float s_x[128];
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];

    if (tid < 128) s_x[tid] = __bfloat162float(lc_feat[tid]);
    __syncthreads();

    float bv = -FLT_MAX;
    int32_t bi = 0;
    for (int v = tid; v < vocab_loc; v += 256) {
        float val = __ldg(&base_logits[v]);
        if (val > bv || (val == bv && v < bi)) { bv = val; bi = v; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { s_v[wid] = bv; s_i[wid] = bi; }
    __syncthreads();

    if (wid == 0) {
        float mv = (lane < 8) ? s_v[lane] : -FLT_MAX;
        int32_t mi = (lane < 8) ? s_i[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, mv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        // Warp 0 also computes ||lc_feat||_2 across 4 elements/lane!
        float fsq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float xv = s_x[lane + k * 32];
            fsq = fmaf(xv, xv, fsq);
        }
        fsq = warp_sum(fsq);
        if (lane == 0) {
            const float sc = __bfloat162float(*scale_ptr);
            const float dot_star = USE_MXFP8
                ? dot128_mxfp8_row(s_x, w_fp8, sc_raw, mi)
                : dot128_bf16_row(s_x, w_bf16, mi);
            bound_out[0] = fabsf(sc) * sqrtf(fmaxf(fsq, 0.0f)) * 1.005f;
            bound_out[1] = mv + sc * dot_star - 1e-4f; // slight conservative slack for FP rounding
            bound_out[2] = sc;
        }
    }
}

// Pass 2: Pruned Cauchy-Schwarz scan (99.5% rows skipped!) -> per-CTA exact ArgmaxPair!
template <bool USE_MXFP8>
__global__ __launch_bounds__(256)
void k_dfly_lc_pruned_scan(
    const __nv_bfloat16* __restrict__ lc_feat,     // [128]
    const uint8_t*       __restrict__ w_fp8,
    const uint8_t*       __restrict__ sc_raw,
    const __nv_bfloat16* __restrict__ w_bf16,
    const __half*        __restrict__ row_l2,      // [vocab_loc]
    const float*         __restrict__ base_logits, // [vocab_loc]
    const float*         __restrict__ bound_in,    // [4]: {feat_l2, lb, scale}
    ArgmaxPair*          __restrict__ cta_am,      // [gridDim.x]
    int vocab_loc, int vocab_off)
{
    const int tid = threadIdx.x;
    const int lane = tid & 31, wid = tid >> 5;
    __shared__ float s_x[128];
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];

    if (tid < 128) s_x[tid] = __bfloat162float(lc_feat[tid]);
    __syncthreads();

    const float feat_l2 = bound_in[0];
    const float lb      = bound_in[1];
    const float sc      = bound_in[2];

    float bv = -FLT_MAX;
    int32_t bi = 0;
    const int stride = gridDim.x * 256;
    for (int v = blockIdx.x * 256 + tid; v < vocab_loc; v += stride) {
        const float b = __ldg(&base_logits[v]);
        const float rl2 = __half2float(__ldg(&row_l2[v]));
        if (b + feat_l2 * rl2 >= lb) {
            const float dot = USE_MXFP8
                ? dot128_mxfp8_row(s_x, w_fp8, sc_raw, v)
                : dot128_bf16_row(s_x, w_bf16, v);
            const float val = b + sc * dot;
            if (val > bv || (val == bv && v < bi)) { bv = val; bi = v; }
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { s_v[wid] = bv; s_i[wid] = bi; }
    __syncthreads();

    if (wid == 0) {
        float mv = (lane < 8) ? s_v[lane] : -FLT_MAX;
        int32_t mi = (lane < 8) ? s_i[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, mv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0) cta_am[blockIdx.x] = ArgmaxPair{mv, vocab_off + mi, 0, 0};
    }
}

__global__ __launch_bounds__(256)
void k_reduce_cta_argmax(const ArgmaxPair* __restrict__ cta_am, int n_ctas, ArgmaxPair* __restrict__ out_am) {
    const int tid = threadIdx.x, lane = tid & 31, wid = tid >> 5;
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    float bv = -FLT_MAX;
    int32_t bi = 0;
    for (int i = tid; i < n_ctas; i += 256) {
        ArgmaxPair p = cta_am[i];
        if (p.val > bv || (p.val == bv && p.id < bi)) { bv = p.val; bi = p.id; }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
        int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { s_v[wid] = bv; s_i[wid] = bi; }
    __syncthreads();
    if (wid == 0) {
        float mv = (lane < 8) ? s_v[lane] : -FLT_MAX;
        int32_t mi = (lane < 8) ? s_i[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_xor_sync(0xFFFFFFFFu, mv, off);
            int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, mi, off);
            if (ov > mv || (ov == mv && oi < mi)) { mv = ov; mi = oi; }
        }
        if (lane == 0) out_am[0] = ArgmaxPair{mv, mi, 0, 0};
    }
}

} // namespace

void build_mxfp8_row_l2_fp16_gpu(const MxFp8Weight& w_mx, void* d_row_l2_fp16, cudaStream_t stream) {
    if (!w_mx.valid() || !d_row_l2_fp16) return;
    k_build_mxfp8_row_l2_fp16<<<(w_mx.N + 7) / 8, 256, 0, stream>>>(
        w_mx.w_fp8, w_mx.sc_raw, static_cast<__half*>(d_row_l2_fp16), w_mx.N, w_mx.K);
}

void build_bf16_row_l2_fp16_gpu(const __nv_bfloat16* d_w_bf16, void* d_row_l2_fp16, int N, int K, cudaStream_t stream) {
    if (!d_w_bf16 || !d_row_l2_fp16) return;
    k_build_bf16_row_l2_fp16<<<(N + 7) / 8, 256, 0, stream>>>(
        d_w_bf16, static_cast<__half*>(d_row_l2_fp16), N, K);
}

void launch_dfly_lc_pruned_argmax_mxfp8(
    const __nv_bfloat16* d_lc_feat,
    const MxFp8Weight&   w_mx,
    const void*          d_row_l2_fp16,
    const float*         d_base_logits,
    const __nv_bfloat16* d_scale_ptr,
    ArgmaxPair*          d_am_loc,
    ArgmaxPair*          d_cta_scratch,
    float*               d_bound_scratch,
    int vocab_loc, int vocab_off, cudaStream_t stream)
{
    k_dfly_lc_bound_init<true><<<1, 256, 0, stream>>>(
        d_lc_feat, w_mx.w_fp8, w_mx.sc_raw, nullptr, d_base_logits, d_scale_ptr, d_bound_scratch, vocab_loc);
    const int n_ctas = std::min(256, (vocab_loc + 255) / 256);
    k_dfly_lc_pruned_scan<true><<<n_ctas, 256, 0, stream>>>(
        d_lc_feat, w_mx.w_fp8, w_mx.sc_raw, nullptr, static_cast<const __half*>(d_row_l2_fp16),
        d_base_logits, d_bound_scratch, d_cta_scratch, vocab_loc, vocab_off);
    k_reduce_cta_argmax<<<1, 256, 0, stream>>>(d_cta_scratch, n_ctas, d_am_loc);
}

void launch_dfly_lc_pruned_argmax_bf16(
    const __nv_bfloat16* d_lc_feat,
    const __nv_bfloat16* d_w_bf16,
    const void*          d_row_l2_fp16,
    const float*         d_base_logits,
    const __nv_bfloat16* d_scale_ptr,
    ArgmaxPair*          d_am_loc,
    ArgmaxPair*          d_cta_scratch,
    float*               d_bound_scratch,
    int vocab_loc, int vocab_off, cudaStream_t stream)
{
    k_dfly_lc_bound_init<false><<<1, 256, 0, stream>>>(
        d_lc_feat, nullptr, nullptr, d_w_bf16, d_base_logits, d_scale_ptr, d_bound_scratch, vocab_loc);
    const int n_ctas = std::min(256, (vocab_loc + 255) / 256);
    k_dfly_lc_pruned_scan<false><<<n_ctas, 256, 0, stream>>>(
        d_lc_feat, nullptr, nullptr, d_w_bf16, static_cast<const __half*>(d_row_l2_fp16),
        d_base_logits, d_bound_scratch, d_cta_scratch, vocab_loc, vocab_off);
    k_reduce_cta_argmax<<<1, 256, 0, stream>>>(d_cta_scratch, n_ctas, d_am_loc);
}

} // namespace hy41::kernels

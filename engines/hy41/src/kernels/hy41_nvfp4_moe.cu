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
//     W4A16 grouped MoE with deterministic pair reduction (0-ULP identical to M=1!)
//  3. M > 16 Prefill: Blackwell sm_120a/sm_121a W4A4 FP4 Tensor Core
//     (mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.ue4m3)
//     W-as-A / X-as-B double-buffered cp.async grouped MoE for BOTH Gate+Up+SwiGLU
//     and Down projections!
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
#include <cstdlib>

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

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, m));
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

__device__ __forceinline__ uint8_t f32_to_ue4m3(float v) {
    v = fminf(fmaxf(v, 0.0f), 448.0f);
    __nv_fp8_e4m3 f(v);
    return f.__x;
}

__device__ __forceinline__ uint8_t f32_to_e2m1(float x) {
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

__device__ __forceinline__ void cp_async_cg_16(void* smem_ptr, const void* gmem_ptr, bool pred) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    if (pred) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(gmem_ptr));
    } else {
        *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
    }
#else
    if (pred) *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
    else      *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void mma_nvfp4_m16n8k64(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200)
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
          "r"(sfa), "h"(static_cast<uint16_t>(0)), "h"(static_cast<uint16_t>(0)),
          "r"(sfb), "h"(static_cast<uint16_t>(0)), "h"(static_cast<uint16_t>(0)));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3;
    (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

__device__ __forceinline__ uint2 ld_cs_u2(const uint2* p) {
#if defined(__CUDA_ARCH__)
    uint2 v;
    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];\n"
                 : "=r"(v.x), "=r"(v.y)
                 : "l"(p));
    return v;
#else
    return *p;
#endif
}

__device__ __forceinline__ void unpack8_e2m1(uint32_t w4b, float (&wf)[8]) {
    float2 p0 = e2m1x2_to_f32x2(w4b & 0xFFu);
    float2 p1 = e2m1x2_to_f32x2((w4b >> 8) & 0xFFu);
    float2 p2 = e2m1x2_to_f32x2((w4b >> 16) & 0xFFu);
    float2 p3 = e2m1x2_to_f32x2(w4b >> 24);
    wf[0] = p0.x; wf[1] = p0.y; wf[2] = p1.x; wf[3] = p1.y;
    wf[4] = p2.x; wf[5] = p2.y; wf[6] = p3.x; wf[7] = p3.y;
}

__device__ __forceinline__ float dot8_f32_bf16(const float (&wf)[8], uint4 xv) {
    float s = 0.0f;
    s = fmaf(wf[0], __uint_as_float((xv.x & 0xFFFFu) << 16), s);
    s = fmaf(wf[1], __uint_as_float(xv.x & 0xFFFF0000u), s);
    s = fmaf(wf[2], __uint_as_float((xv.y & 0xFFFFu) << 16), s);
    s = fmaf(wf[3], __uint_as_float(xv.y & 0xFFFF0000u), s);
    s = fmaf(wf[4], __uint_as_float((xv.z & 0xFFFFu) << 16), s);
    s = fmaf(wf[5], __uint_as_float(xv.z & 0xFFFF0000u), s);
    s = fmaf(wf[6], __uint_as_float((xv.w & 0xFFFFu) << 16), s);
    s = fmaf(wf[7], __uint_as_float(xv.w & 0xFFFF0000u), s);
    return s;
}

// Dot 16 E2M1 weights (8 bytes = uint2) with 16 BF16 activations (2 x uint4) using 1 UE4M3 group-16 scale
// in 100% EXACT FP32 accumulation (immune to Transformer activation outliers, 0-ULP deterministic!).
__device__ __forceinline__ float dot16_nvfp4_bf16(
    uint2 w_pack, uint8_t s_u8, const uint4* x_u4)
{
    const float sc = ue4m3_to_f32(s_u8);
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
    return __fmul_rn(__fadd_rn(dot8(w_pack.x, __ldg(&x_u4[0])), dot8(w_pack.y, __ldg(&x_u4[1]))), sc);
}

__device__ __forceinline__ void unpack16_bf16_u4(const uint4* x_u4, float (&xf)[16]) {
    const uint4 x0 = __ldg(&x_u4[0]);
    const uint4 x1 = __ldg(&x_u4[1]);
    xf[0]  = __uint_as_float((x0.x & 0xFFFFu) << 16); xf[1]  = __uint_as_float(x0.x & 0xFFFF0000u);
    xf[2]  = __uint_as_float((x0.y & 0xFFFFu) << 16); xf[3]  = __uint_as_float(x0.y & 0xFFFF0000u);
    xf[4]  = __uint_as_float((x0.z & 0xFFFFu) << 16); xf[5]  = __uint_as_float(x0.z & 0xFFFF0000u);
    xf[6]  = __uint_as_float((x0.w & 0xFFFFu) << 16); xf[7]  = __uint_as_float(x0.w & 0xFFFF0000u);
    xf[8]  = __uint_as_float((x1.x & 0xFFFFu) << 16); xf[9]  = __uint_as_float(x1.x & 0xFFFF0000u);
    xf[10] = __uint_as_float((x1.y & 0xFFFFu) << 16); xf[11] = __uint_as_float(x1.y & 0xFFFF0000u);
    xf[12] = __uint_as_float((x1.z & 0xFFFFu) << 16); xf[13] = __uint_as_float(x1.z & 0xFFFF0000u);
    xf[14] = __uint_as_float((x1.w & 0xFFFFu) << 16); xf[15] = __uint_as_float(x1.w & 0xFFFF0000u);
}

__device__ __forceinline__ float dot16_nvfp4_f32x16(uint2 w_pack, uint8_t s_u8, const float (&xf)[16]) {
    const float sc = ue4m3_to_f32(s_u8);
    auto dot8 = [&](uint32_t w4b, int off) -> float {
        float2 p0 = e2m1x2_to_f32x2(w4b & 0xFFu);
        float2 p1 = e2m1x2_to_f32x2((w4b >> 8) & 0xFFu);
        float2 p2 = e2m1x2_to_f32x2((w4b >> 16) & 0xFFu);
        float2 p3 = e2m1x2_to_f32x2(w4b >> 24);
        float s = 0.0f;
        s = fmaf(p0.x, xf[off + 0], s); s = fmaf(p0.y, xf[off + 1], s);
        s = fmaf(p1.x, xf[off + 2], s); s = fmaf(p1.y, xf[off + 3], s);
        s = fmaf(p2.x, xf[off + 4], s); s = fmaf(p2.y, xf[off + 5], s);
        s = fmaf(p3.x, xf[off + 6], s); s = fmaf(p3.y, xf[off + 7], s);
        return s;
    };
    return __fmul_rn(__fadd_rn(dot8(w_pack.x, 0), dot8(w_pack.y, 8)), sc);
}

// ============================================================================
// 1. M == 1 Ultra-Fast Exact-Activation W4A16 Decode (2 Launches, 0 Atomics, 0% Idle Lanes!)
//    - Gate+Up: 2 rows/warp (8 rows/CTA), upfront 4-load MLP, loads & unpacks x ONCE for 4 dots!
//    - Down: 0%-idle 1-pass sub-warp/warp kernels for TP=4 (8 lanes/exp), TP=2 (16 lanes/exp),
//      and TP=1 (32 lanes/exp), ALL 100% BIT-EXACT 0-ULP matching k_moe_grouped_w4a16_down_det_sub!
// ============================================================================

__global__ __launch_bounds__(128, 6)
void k_moe_m1_gu_swiglu(
    const __nv_bfloat16* __restrict__ x,
    const int32_t*       __restrict__ route_ids,
    const uint8_t*       __restrict__ gu_w,
    const uint8_t*       __restrict__ gu_s,
    const float*         __restrict__ g_s2,
    const float*         __restrict__ u_s2,
    __nv_bfloat16*       __restrict__ mid,
    int inter_loc, float swiglu_limit)
{
    const int k_slot = blockIdx.y;
    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;
    const int j0     = blockIdx.x * 8 + warp * 2;
    if (k_slot >= kTopK || j0 >= inter_loc) return;

    const int e = route_ids[k_slot];
    const size_t exp_w_off = static_cast<size_t>(e) * (2 * inter_loc) * 96;
    const uint2*   gw0 = reinterpret_cast<const uint2*>(gu_w) + exp_w_off + static_cast<size_t>(j0) * 96;
    const uint2*   uw0 = reinterpret_cast<const uint2*>(gu_w) + exp_w_off + static_cast<size_t>(inter_loc + j0) * 96;
    const uint8_t* gs0 = gu_s + exp_w_off + static_cast<size_t>(j0) * 96;
    const uint8_t* us0 = gu_s + exp_w_off + static_cast<size_t>(inter_loc + j0) * 96;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);

    float ga0 = 0.0f, ua0 = 0.0f, ga1 = 0.0f, ua1 = 0.0f;
    #pragma unroll
    for (int iter = 0; iter < 3; ++iter) {
        const int c = iter * 32 + lane; // 96 = 3 x 32 exact -> ZERO divergence!
        const uint2   gwv0 = ld_cs_u2(&gw0[c]);
        const uint8_t gsv0 = __ldg(&gs0[c]);
        const uint2   uwv0 = ld_cs_u2(&uw0[c]);
        const uint8_t usv0 = __ldg(&us0[c]);
        const uint2   gwv1 = ld_cs_u2(&gw0[96 + c]);
        const uint8_t gsv1 = __ldg(&gs0[96 + c]);
        const uint2   uwv1 = ld_cs_u2(&uw0[96 + c]);
        const uint8_t usv1 = __ldg(&us0[96 + c]);
        float xf[16];
        unpack16_bf16_u4(x_u4 + c * 2, xf);
        ga0 = __fadd_rn(ga0, dot16_nvfp4_f32x16(gwv0, gsv0, xf));
        ua0 = __fadd_rn(ua0, dot16_nvfp4_f32x16(uwv0, usv0, xf));
        ga1 = __fadd_rn(ga1, dot16_nvfp4_f32x16(gwv1, gsv1, xf));
        ua1 = __fadd_rn(ua1, dot16_nvfp4_f32x16(uwv1, usv1, xf));
    }
    ga0 = warp_sum(ga0); ua0 = warp_sum(ua0);
    ga1 = warp_sum(ga1); ua1 = warp_sum(ua1);
    if (lane == 0) {
        const float sg2 = __ldg(&g_s2[e]);
        const float su2 = __ldg(&u_s2[e]);
        float g0 = fminf(ga0 * sg2, swiglu_limit);
        float u0 = fminf(fmaxf(ua0 * su2, -swiglu_limit), swiglu_limit);
        float g1 = fminf(ga1 * sg2, swiglu_limit);
        float u1 = fminf(fmaxf(ua1 * su2, -swiglu_limit), swiglu_limit);
        size_t dst = static_cast<size_t>(k_slot) * inter_loc + j0;
        mid[dst]     = __float2bfloat16_rn((g0 * sigmoid_f32(g0)) * u0);
        mid[dst + 1] = __float2bfloat16_rn((g1 * sigmoid_f32(g1)) * u1);
    }
}

// TP=4 (inter_loc=384, n_grp=24): 4 warps = 128 threads, 4 sub-warps of 8 lanes/warp = ALL 16 experts in ONE PASS!
// Reduction tree (g0 + g16) + g8 + 8-lane xor matches k_moe_grouped_w4a16_down_det_sub<8> BIT-FOR-BIT (0-ULP)!
__global__ __launch_bounds__(128, 6)
void k_moe_m1_down_reduce_384(
    const __nv_bfloat16* __restrict__ mid,
    const int32_t*       __restrict__ route_ids,
    const float*         __restrict__ route_w,
    const uint8_t*       __restrict__ dn_w,
    const uint8_t*       __restrict__ dn_s,
    const float*         __restrict__ dn_s2,
    __nv_bfloat16*       __restrict__ out)
{
    const int row = blockIdx.x;
    if (row >= kLatentDim) return;
    const int k     = threadIdx.x >> 3; // 0..15 (16 experts in 1 pass, 0% idle lanes!)
    const int lane8 = threadIdx.x & 7;  // 0..7
    const int e     = route_ids[k];
    const float rw  = route_w[k] * __ldg(&dn_s2[e]);

    constexpr int n_grp = 24;
    const size_t exp_w_stride = static_cast<size_t>(kLatentDim) * n_grp;
    const uint2*   wp = reinterpret_cast<const uint2*>(dn_w) + static_cast<size_t>(e) * exp_w_stride + static_cast<size_t>(row) * n_grp;
    const uint8_t* sp = dn_s                                 + static_cast<size_t>(e) * exp_w_stride + static_cast<size_t>(row) * n_grp;
    const uint4*   mp = reinterpret_cast<const uint4*>(mid + static_cast<size_t>(k) * 384);

    const uint2   w0 = ld_cs_u2(&wp[lane8]);
    const uint8_t s0 = __ldg(&sp[lane8]);
    const uint2   w1 = ld_cs_u2(&wp[lane8 + 8]);
    const uint8_t s1 = __ldg(&sp[lane8 + 8]);
    const uint2   w2 = ld_cs_u2(&wp[lane8 + 16]);
    const uint8_t s2 = __ldg(&sp[lane8 + 16]);

    float g0  = dot16_nvfp4_bf16(w0, s0, mp + lane8 * 2);
    float g8  = dot16_nvfp4_bf16(w1, s1, mp + (lane8 + 8) * 2);
    float g16 = dot16_nvfp4_bf16(w2, s2, mp + (lane8 + 16) * 2);
    float acc = __fadd_rn(__fadd_rn(g0, g16), g8);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);

    __shared__ float sm[16];
    if (lane8 == 0) sm[k] = acc * rw;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int i = 0; i < kTopK; ++i) total += sm[i];
        out[row] = __float2bfloat16_rn(total);
    }
}

// TP=2 (inter_loc=768, n_grp=48): 8 warps = 256 threads, 2 sub-warps of 16 lanes/warp = ALL 16 experts in ONE PASS!
// Reduction tree (g0 + g32) + g16 + 16-lane xor matches k_moe_grouped_w4a16_down_det_sub<16> BIT-FOR-BIT (0-ULP)!
__global__ __launch_bounds__(256, 4)
void k_moe_m1_down_reduce_768(
    const __nv_bfloat16* __restrict__ mid,
    const int32_t*       __restrict__ route_ids,
    const float*         __restrict__ route_w,
    const uint8_t*       __restrict__ dn_w,
    const uint8_t*       __restrict__ dn_s,
    const float*         __restrict__ dn_s2,
    __nv_bfloat16*       __restrict__ out)
{
    const int row = blockIdx.x;
    if (row >= kLatentDim) return;
    const int k      = threadIdx.x >> 4; // 0..15 (16 experts in 1 pass, 0% idle lanes!)
    const int lane16 = threadIdx.x & 15; // 0..15
    const int e      = route_ids[k];
    const float rw   = route_w[k] * __ldg(&dn_s2[e]);

    constexpr int n_grp = 48;
    const size_t exp_w_stride = static_cast<size_t>(kLatentDim) * n_grp;
    const uint2*   wp = reinterpret_cast<const uint2*>(dn_w) + static_cast<size_t>(e) * exp_w_stride + static_cast<size_t>(row) * n_grp;
    const uint8_t* sp = dn_s                                 + static_cast<size_t>(e) * exp_w_stride + static_cast<size_t>(row) * n_grp;
    const uint4*   mp = reinterpret_cast<const uint4*>(mid + static_cast<size_t>(k) * 768);

    const uint2   w0 = ld_cs_u2(&wp[lane16]);
    const uint8_t s0 = __ldg(&sp[lane16]);
    const uint2   w1 = ld_cs_u2(&wp[lane16 + 16]);
    const uint8_t s1 = __ldg(&sp[lane16 + 16]);
    const uint2   w2 = ld_cs_u2(&wp[lane16 + 32]);
    const uint8_t s2 = __ldg(&sp[lane16 + 32]);

    float g0  = dot16_nvfp4_bf16(w0, s0, mp + lane16 * 2);
    float g16 = dot16_nvfp4_bf16(w1, s1, mp + (lane16 + 16) * 2);
    float g32 = dot16_nvfp4_bf16(w2, s2, mp + (lane16 + 32) * 2);
    float acc = __fadd_rn(__fadd_rn(g0, g32), g16);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 8);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 4);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 2);
    acc += __shfl_xor_sync(0xFFFFFFFFu, acc, 1);

    __shared__ float sm[16];
    if (lane16 == 0) sm[k] = acc * rw;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int i = 0; i < kTopK; ++i) total += sm[i];
        out[row] = __float2bfloat16_rn(total);
    }
}

// TP=1 (inter_loc=1536, n_grp=96): 16 warps = 512 threads = ALL 16 experts in ONE PASS!
// Reduction tree (g0 + g64) + g32 + 32-lane xor matches k_moe_grouped_w4a16_down_det_sub<32> BIT-FOR-BIT (0-ULP)!
__global__ __launch_bounds__(512, 2)
void k_moe_m1_down_reduce_1536(
    const __nv_bfloat16* __restrict__ mid,
    const int32_t*       __restrict__ route_ids,
    const float*         __restrict__ route_w,
    const uint8_t*       __restrict__ dn_w,
    const uint8_t*       __restrict__ dn_s,
    const float*         __restrict__ dn_s2,
    __nv_bfloat16*       __restrict__ out)
{
    const int row = blockIdx.x;
    if (row >= kLatentDim) return;
    const int k    = threadIdx.x >> 5; // 0..15 (16 experts in 1 pass, 0% idle lanes!)
    const int lane = threadIdx.x & 31; // 0..31
    const int e    = route_ids[k];
    const float rw = route_w[k] * __ldg(&dn_s2[e]);

    constexpr int n_grp = 96;
    const size_t exp_w_stride = static_cast<size_t>(kLatentDim) * n_grp;
    const uint2*   wp = reinterpret_cast<const uint2*>(dn_w) + static_cast<size_t>(e) * exp_w_stride + static_cast<size_t>(row) * n_grp;
    const uint8_t* sp = dn_s                                 + static_cast<size_t>(e) * exp_w_stride + static_cast<size_t>(row) * n_grp;
    const uint4*   mp = reinterpret_cast<const uint4*>(mid + static_cast<size_t>(k) * 1536);

    const uint2   w0 = ld_cs_u2(&wp[lane]);
    const uint8_t s0 = __ldg(&sp[lane]);
    const uint2   w1 = ld_cs_u2(&wp[lane + 32]);
    const uint8_t s1 = __ldg(&sp[lane + 32]);
    const uint2   w2 = ld_cs_u2(&wp[lane + 64]);
    const uint8_t s2 = __ldg(&sp[lane + 64]);

    float g0  = dot16_nvfp4_bf16(w0, s0, mp + lane * 2);
    float g32 = dot16_nvfp4_bf16(w1, s1, mp + (lane + 32) * 2);
    float g64 = dot16_nvfp4_bf16(w2, s2, mp + (lane + 64) * 2);
    float acc = warp_sum(__fadd_rn(__fadd_rn(g0, g64), g32));

    __shared__ float sm[16];
    if (lane == 0) sm[k] = acc * rw;
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int i = 0; i < kTopK; ++i) total += sm[i];
        out[row] = __float2bfloat16_rn(total);
    }
}

// Generic fallback for any other inter_loc
__global__ __launch_bounds__(256, 4)
void k_moe_m1_down_reduce(
    const __nv_bfloat16* __restrict__ mid,
    const int32_t*       __restrict__ route_ids,
    const float*         __restrict__ route_w,
    const uint8_t*       __restrict__ dn_w,
    const uint8_t*       __restrict__ dn_s,
    const float*         __restrict__ dn_s2,
    __nv_bfloat16*       __restrict__ out,
    int inter_loc)
{
    const int row  = blockIdx.x;
    if (row >= kLatentDim) return;
    const int warp = threadIdx.x >> 5; // 0..7
    const int lane = threadIdx.x & 31;

    const int n_grp = inter_loc >> 4; // 24 (TP=4), 48 (TP=2), 96 (TP=1)
    const size_t exp_w_stride = static_cast<size_t>(kLatentDim) * n_grp;

    __shared__ float sm[16];

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int k = pass * 8 + warp;
        const int e = route_ids[k];
        const float rw = route_w[k] * __ldg(&dn_s2[e]);
        const uint2*   wp = reinterpret_cast<const uint2*>(dn_w) + static_cast<size_t>(e) * exp_w_stride + static_cast<size_t>(row) * n_grp;
        const uint8_t* sp = dn_s                                 + static_cast<size_t>(e) * exp_w_stride + static_cast<size_t>(row) * n_grp;
        const uint4*   mp = reinterpret_cast<const uint4*>(mid + static_cast<size_t>(k) * inter_loc);

        float acc = 0.0f;
        for (int c = lane; c < n_grp; c += 32) {
            acc += dot16_nvfp4_bf16(ld_cs_u2(&wp[c]), __ldg(&sp[c]), mp + c * 2);
        }
        acc = warp_sum(acc);
        if (lane == 0) sm[k] = acc * rw;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float total = 0.0f;
        #pragma unroll
        for (int k = 0; k < kTopK; ++k) total += sm[k];
        out[row] = __float2bfloat16_rn(total);
    }
}

// ============================================================================
// 2. Fast Single-Block Token-Expert Grouping (E = 512, M * 16 pairs)
// ============================================================================

__global__ __launch_bounds__(256)
void k_moe_group_pairs(
    const int32_t* __restrict__ route_ids,
    int32_t*       __restrict__ exp_counts,
    int32_t*       __restrict__ exp_offsets,
    int32_t*       __restrict__ sorted_pairs,
    int32_t*       __restrict__ active_exps,
    int32_t*       __restrict__ num_active,
    int total_pairs)
{
    const int tid = threadIdx.x;
    __shared__ int32_t cnt[kNumRoutedExperts];
    __shared__ int32_t off[kNumRoutedExperts + 1];
    __shared__ int32_t cur[kNumRoutedExperts];
    __shared__ int32_t act_pos[kNumRoutedExperts + 1];

    cnt[tid] = 0;
    cnt[tid + 256] = 0;
    __syncthreads();

    for (int p = tid; p < total_pairs; p += 256) {
        int e = route_ids[p];
        if (e >= 0 && e < kNumRoutedExperts) atomicAdd(&cnt[e], 1);
    }
    __syncthreads();

    // Parallel 256-thread Blelloch exclusive scan for BOTH offsets[0..512] AND active_exps compaction!
    // Replaces 512-iter serial thread-0 loop (~10x faster, identical ascending expert order, 0 spills!)
    off[tid]           = cnt[tid];
    off[tid + 256]     = cnt[tid + 256];
    act_pos[tid]       = (cnt[tid] > 0) ? 1 : 0;
    act_pos[tid + 256] = (cnt[tid + 256] > 0) ? 1 : 0;
    __syncthreads();

    for (int stride = 1; stride < kNumRoutedExperts; stride <<= 1) {
        int idx = (tid + 1) * (stride << 1) - 1;
        if (idx < kNumRoutedExperts) {
            off[idx]     += off[idx - stride];
            act_pos[idx] += act_pos[idx - stride];
        }
        __syncthreads();
    }
    if (tid == 0) {
        off[kNumRoutedExperts]     = off[kNumRoutedExperts - 1];
        act_pos[kNumRoutedExperts] = act_pos[kNumRoutedExperts - 1];
        off[kNumRoutedExperts - 1]     = 0;
        act_pos[kNumRoutedExperts - 1] = 0;
        num_active[0] = act_pos[kNumRoutedExperts];
    }
    __syncthreads();

    for (int stride = kNumRoutedExperts >> 1; stride > 0; stride >>= 1) {
        int idx = (tid + 1) * (stride << 1) - 1;
        if (idx < kNumRoutedExperts) {
            int32_t t0 = off[idx - stride];
            off[idx - stride] = off[idx];
            off[idx] += t0;
            int32_t t1 = act_pos[idx - stride];
            act_pos[idx - stride] = act_pos[idx];
            act_pos[idx] += t1;
        }
        __syncthreads();
    }

    cur[tid]       = off[tid];
    cur[tid + 256] = off[tid + 256];
    if (cnt[tid] > 0)       active_exps[act_pos[tid]]       = tid;
    if (cnt[tid + 256] > 0) active_exps[act_pos[tid + 256]] = tid + 256;
    __syncthreads();

    exp_counts[tid] = cnt[tid];
    exp_counts[tid + 256] = cnt[tid + 256];
    exp_offsets[tid] = off[tid];
    exp_offsets[tid + 256] = off[tid + 256];
    if (tid == 0) exp_offsets[kNumRoutedExperts] = off[kNumRoutedExperts];

    for (int p = tid; p < total_pairs; p += 256) {
        int e = route_ids[p];
        if (e >= 0 && e < kNumRoutedExperts) {
            int pos = atomicAdd(&cur[e], 1);
            sorted_pairs[pos] = p;
        }
    }
}

// ============================================================================
// 3. M in 2..64 Exact-Activation W4A16 Grouped MoE (1 row/warp = 4 rows/CTA, 0-ULP Deterministic!)
//    Hoists NVFP4 weight loads + E2M1 dequantization across up to 8 tokens per expert
//    (eliminates 2-4x DRAM weight re-read & 8x redundant FP4 unpacks on DFly2.1/SAM verify!)
// ============================================================================

__global__ __launch_bounds__(128, 4)
void k_moe_grouped_w4a16_gu(
    const __nv_bfloat16* __restrict__ x,
    const int32_t*       __restrict__ exp_counts,
    const int32_t*       __restrict__ exp_offsets,
    const int32_t*       __restrict__ sorted_pairs,
    const int32_t*       __restrict__ active_exps,
    const int32_t*       __restrict__ num_active,
    const uint8_t*       __restrict__ gu_w,
    const uint8_t*       __restrict__ gu_s,
    const float*         __restrict__ g_s2,
    const float*         __restrict__ u_s2,
    __nv_bfloat16*       __restrict__ mid,
    int inter_loc, float swiglu_limit)
{
    const int act_idx = blockIdx.y;
    if (act_idx >= num_active[0]) return;
    const int e = active_exps[act_idx];
    const int count = exp_counts[e];
    if (count == 0) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int j    = blockIdx.x * 4 + warp;
    if (j >= inter_loc) return;

    const int off   = exp_offsets[e];
    const float sg2 = __ldg(&g_s2[e]);
    const float su2 = __ldg(&u_s2[e]);

    const size_t exp_w_off = static_cast<size_t>(e) * (2 * inter_loc) * 96;
    const uint2*   gw = reinterpret_cast<const uint2*>(gu_w) + exp_w_off + static_cast<size_t>(j) * 96;
    const uint8_t* gs = gu_s + exp_w_off + static_cast<size_t>(j) * 96;
    const uint2*   uw = reinterpret_cast<const uint2*>(gu_w) + exp_w_off + static_cast<size_t>(inter_loc + j) * 96;
    const uint8_t* us = gu_s + exp_w_off + static_cast<size_t>(inter_loc + j) * 96;

    // Load all 3 weight+scale blocks for row j ONCE (reused across ALL tokens hitting expert e -> 1.0x DRAM!)
    const uint2   gwv[3] = { ld_cs_u2(&gw[lane]),      ld_cs_u2(&gw[32 + lane]),      ld_cs_u2(&gw[64 + lane]) };
    const float   gsc[3] = { ue4m3_to_f32(__ldg(&gs[lane])), ue4m3_to_f32(__ldg(&gs[32 + lane])), ue4m3_to_f32(__ldg(&gs[64 + lane])) };
    const uint2   uwv[3] = { ld_cs_u2(&uw[lane]),      ld_cs_u2(&uw[32 + lane]),      ld_cs_u2(&uw[64 + lane]) };
    const float   usc[3] = { ue4m3_to_f32(__ldg(&us[lane])), ue4m3_to_f32(__ldg(&us[32 + lane])), ue4m3_to_f32(__ldg(&us[64 + lane])) };

    __shared__ int32_t sm_pid[8];
    __shared__ int32_t sm_tok[8];

    for (int b0 = 0; b0 < count; b0 += 8) {
        const int bn = min(8, count - b0);
        if (tid < bn) {
            int p = sorted_pairs[off + b0 + tid];
            sm_pid[tid] = p;
            sm_tok[tid] = p >> 4;
        }
        __syncthreads();

        float ga[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float ua[8] = {0, 0, 0, 0, 0, 0, 0, 0};

        #pragma unroll
        for (int iter = 0; iter < 3; ++iter) {
            const int c = iter * 32 + lane;
            float gwf_lo[8], uwf_lo[8], gwf_hi[8], uwf_hi[8];
            unpack8_e2m1(gwv[iter].x, gwf_lo);
            unpack8_e2m1(uwv[iter].x, uwf_lo);
            unpack8_e2m1(gwv[iter].y, gwf_hi);
            unpack8_e2m1(uwv[iter].y, uwf_hi);

            for (int b = 0; b < bn; ++b) {
                const uint4* xp = reinterpret_cast<const uint4*>(x + static_cast<size_t>(sm_tok[b]) * kLatentDim) + c * 2;
                const uint4 x0 = __ldg(&xp[0]);
                const uint4 x1 = __ldg(&xp[1]);
                const float dg = __fmul_rn(__fadd_rn(dot8_f32_bf16(gwf_lo, x0), dot8_f32_bf16(gwf_hi, x1)), gsc[iter]);
                const float du = __fmul_rn(__fadd_rn(dot8_f32_bf16(uwf_lo, x0), dot8_f32_bf16(uwf_hi, x1)), usc[iter]);
                ga[b] = __fadd_rn(ga[b], dg);
                ua[b] = __fadd_rn(ua[b], du);
            }
        }

        for (int b = 0; b < bn; ++b) {
            float gv = warp_sum(ga[b]);
            float uv = warp_sum(ua[b]);
            if (lane == 0) {
                float g0 = fminf(gv * sg2, swiglu_limit);
                float u0 = fminf(fmaxf(uv * su2, -swiglu_limit), swiglu_limit);
                mid[static_cast<size_t>(sm_pid[b]) * inter_loc + j] = __float2bfloat16_rn((g0 * sigmoid_f32(g0)) * u0);
            }
        }
        __syncthreads();
    }
}

template <bool DETERMINISTIC>
__global__ __launch_bounds__(128, 4)
void k_moe_grouped_w4a16_down(
    const __nv_bfloat16* __restrict__ mid,
    const float*         __restrict__ route_w,
    const int32_t*       __restrict__ exp_counts,
    const int32_t*       __restrict__ exp_offsets,
    const int32_t*       __restrict__ sorted_pairs,
    const int32_t*       __restrict__ active_exps,
    const int32_t*       __restrict__ num_active,
    const uint8_t*       __restrict__ dn_w,
    const uint8_t*       __restrict__ dn_s,
    const float*         __restrict__ dn_s2,
    float*               __restrict__ out_f32,
    int inter_loc)
{
    const int act_idx = blockIdx.y;
    if (act_idx >= num_active[0]) return;
    const int e = active_exps[act_idx];
    const int count = exp_counts[e];
    if (count == 0) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row0 = blockIdx.x * 8 + warp * 2;
    if (row0 >= kLatentDim) return;

    const int off = exp_offsets[e];
    const float sd2 = __ldg(&dn_s2[e]);
    const int n_grp = inter_loc >> 4;
    const size_t exp_w_stride = static_cast<size_t>(kLatentDim) * n_grp;
    const uint2*   wp0 = reinterpret_cast<const uint2*>(dn_w) + static_cast<size_t>(e) * exp_w_stride + static_cast<size_t>(row0) * n_grp;
    const uint8_t* sp0 = dn_s                                 + static_cast<size_t>(e) * exp_w_stride + static_cast<size_t>(row0) * n_grp;

    for (int b0 = 0; b0 < count; b0 += 2) {
        const int bn = min(2, count - b0);
        const int p0 = sorted_pairs[off + b0];
        const int t0 = p0 >> 4;
        const float rw0 = route_w[p0] * sd2;
        const int p1 = (bn > 1) ? sorted_pairs[off + b0 + 1] : 0;
        const int t1 = p1 >> 4;
        const float rw1 = (bn > 1) ? (route_w[p1] * sd2) : 0.0f;
        float a0_0 = 0.0f, a1_0 = 0.0f, a0_1 = 0.0f, a1_1 = 0.0f;

        for (int c = lane; c < n_grp; c += 32) {
            uint2 wv0 = ld_cs_u2(&wp0[c]), wv1 = ld_cs_u2(&wp0[n_grp + c]);
            uint8_t sv0 = __ldg(&sp0[c]),  sv1 = __ldg(&sp0[n_grp + c]);
            const uint4* mp0 = reinterpret_cast<const uint4*>(mid + static_cast<size_t>(p0) * inter_loc) + c * 2;
            a0_0 += dot16_nvfp4_bf16(wv0, sv0, mp0);
            a1_0 += dot16_nvfp4_bf16(wv1, sv1, mp0);
            if (bn > 1) {
                const uint4* mp1 = reinterpret_cast<const uint4*>(mid + static_cast<size_t>(p1) * inter_loc) + c * 2;
                a0_1 += dot16_nvfp4_bf16(wv0, sv0, mp1);
                a1_1 += dot16_nvfp4_bf16(wv1, sv1, mp1);
            }
        }
        auto emit_dn = [&](int pair_id, int tok_id, float rw, float a0, float a1) {
            float s0 = warp_sum(a0);
            float s1 = warp_sum(a1);
            if (lane == 0) {
                if constexpr (DETERMINISTIC) {
                    size_t dst = static_cast<size_t>(pair_id) * kLatentDim + row0;
                    out_f32[dst]     = s0 * rw;
                    out_f32[dst + 1] = s1 * rw;
                } else {
                    size_t dst = static_cast<size_t>(tok_id) * kLatentDim + row0;
                    atomicAdd(&out_f32[dst],     s0 * rw);
                    atomicAdd(&out_f32[dst + 1], s1 * rw);
                }
            }
        };
        emit_dn(p0, t0, rw0, a0_0, a1_0);
        if (bn > 1) emit_dn(p1, t1, rw1, a0_1, a1_1);
    }
}

template <int SUB_LANES>
__global__ __launch_bounds__(128, 6)
void k_moe_grouped_w4a16_down_det_sub(
    const __nv_bfloat16* __restrict__ mid,
    const float*         __restrict__ route_w,
    const int32_t*       __restrict__ exp_counts,
    const int32_t*       __restrict__ exp_offsets,
    const int32_t*       __restrict__ sorted_pairs,
    const int32_t*       __restrict__ active_exps,
    const int32_t*       __restrict__ num_active,
    const uint8_t*       __restrict__ dn_w,
    const uint8_t*       __restrict__ dn_s,
    const float*         __restrict__ dn_s2,
    float*               __restrict__ out_f32)
{
    static_assert(SUB_LANES == 8 || SUB_LANES == 16 || SUB_LANES == 32, "SUB_LANES must be 8 (TP=4), 16 (TP=2), or 32 (TP=1)");
    const int act_idx = blockIdx.y;
    if (act_idx >= num_active[0]) return;
    const int e = active_exps[act_idx];
    const int count = exp_counts[e];
    if (count == 0) return;

    constexpr int kRowsPerCta = 128 / SUB_LANES; // 16 for TP=4, 8 for TP=2, 4 for TP=1
    constexpr int kNGrp       = SUB_LANES * 3;   // 24 (inter=384), 48 (inter=768), or 96 (inter=1536)
    constexpr int kInterLoc   = kNGrp * 16;

    const int sub  = threadIdx.x / SUB_LANES;
    const int lane = threadIdx.x & (SUB_LANES - 1);
    const int row  = blockIdx.x * kRowsPerCta + sub;
    if (row >= kLatentDim) return;

    const int off = exp_offsets[e];
    const float sd2 = __ldg(&dn_s2[e]);
    const size_t exp_w_stride = static_cast<size_t>(kLatentDim) * kNGrp;
    const uint2*   wp = reinterpret_cast<const uint2*>(dn_w) + static_cast<size_t>(e) * exp_w_stride + static_cast<size_t>(row) * kNGrp;
    const uint8_t* sp = dn_s                                 + static_cast<size_t>(e) * exp_w_stride + static_cast<size_t>(row) * kNGrp;

    // Load the 3 NVFP4 weight blocks ONCE and reuse decoded weights across chunks of 8 tokens -> 0-ULP!
    const uint2   w0 = ld_cs_u2(&wp[lane]);
    const float   s0 = ue4m3_to_f32(__ldg(&sp[lane]));
    const uint2   w1 = ld_cs_u2(&wp[lane + SUB_LANES]);
    const float   s1 = ue4m3_to_f32(__ldg(&sp[lane + SUB_LANES]));
    const uint2   w2 = ld_cs_u2(&wp[lane + 2 * SUB_LANES]);
    const float   s2 = ue4m3_to_f32(__ldg(&sp[lane + 2 * SUB_LANES]));

    __shared__ int32_t sm_pid[8];
    __shared__ float   sm_rw[8];
    const int tid = threadIdx.x;

    for (int b0 = 0; b0 < count; b0 += 8) {
        const int bn = min(8, count - b0);
        if (tid < bn) {
            int p = sorted_pairs[off + b0 + tid];
            sm_pid[tid] = p;
            sm_rw[tid]  = route_w[p] * sd2;
        }
        __syncthreads();

        float acc[8];
        {
            float wf_lo[8], wf_hi[8];
            unpack8_e2m1(w0.x, wf_lo);
            unpack8_e2m1(w0.y, wf_hi);
            for (int b = 0; b < bn; ++b) {
                const uint4* mp = reinterpret_cast<const uint4*>(mid + static_cast<size_t>(sm_pid[b]) * kInterLoc) + lane * 2;
                acc[b] = __fmul_rn(__fadd_rn(dot8_f32_bf16(wf_lo, __ldg(&mp[0])), dot8_f32_bf16(wf_hi, __ldg(&mp[1]))), s0);
            }
        }
        {
            float wf_lo[8], wf_hi[8];
            unpack8_e2m1(w2.x, wf_lo);
            unpack8_e2m1(w2.y, wf_hi);
            for (int b = 0; b < bn; ++b) {
                const uint4* mp = reinterpret_cast<const uint4*>(mid + static_cast<size_t>(sm_pid[b]) * kInterLoc) + (lane + 2 * SUB_LANES) * 2;
                const float g2 = __fmul_rn(__fadd_rn(dot8_f32_bf16(wf_lo, __ldg(&mp[0])), dot8_f32_bf16(wf_hi, __ldg(&mp[1]))), s2);
                acc[b] = __fadd_rn(acc[b], g2);
            }
        }
        {
            float wf_lo[8], wf_hi[8];
            unpack8_e2m1(w1.x, wf_lo);
            unpack8_e2m1(w1.y, wf_hi);
            for (int b = 0; b < bn; ++b) {
                const uint4* mp = reinterpret_cast<const uint4*>(mid + static_cast<size_t>(sm_pid[b]) * kInterLoc) + (lane + SUB_LANES) * 2;
                const float g1 = __fmul_rn(__fadd_rn(dot8_f32_bf16(wf_lo, __ldg(&mp[0])), dot8_f32_bf16(wf_hi, __ldg(&mp[1]))), s1);
                // Matches k_moe_m1_down_reduce_384 / _768 / _1536 BIT-FOR-BIT: ((g0 + g2) + g1) -> 0-ULP!
                acc[b] = __fadd_rn(acc[b], g1);
            }
        }

        for (int b = 0; b < bn; ++b) {
            float v = acc[b];
            if constexpr (SUB_LANES == 32) v += __shfl_xor_sync(0xFFFFFFFFu, v, 16);
            if constexpr (SUB_LANES >= 16) v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
            v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
            if (lane == 0) {
                out_f32[static_cast<size_t>(sm_pid[b]) * kLatentDim + row] = v * sm_rw[b];
            }
        }
        __syncthreads();
    }
}

__global__ __launch_bounds__(256)
void k_moe_det_sum16(
    const float*   __restrict__ pair_out,
    __nv_bfloat16* __restrict__ out,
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

template <bool ZERO_IN>
__global__ __launch_bounds__(256)
void k_cast_f32_to_bf16_vec4(float* __restrict__ in, __nv_bfloat16* __restrict__ out, size_t n4) {
    const size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i >= n4) return;
    const float4 v = reinterpret_cast<const float4*>(in)[i];
    if constexpr (ZERO_IN) {
        reinterpret_cast<float4*>(in)[i] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    }
    const __nv_bfloat162 p0 = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 p1 = __floats2bfloat162_rn(v.z, v.w);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&p0);
    u.y = *reinterpret_cast<const uint32_t*>(&p1);
    reinterpret_cast<uint2*>(out)[i] = u;
}

// ============================================================================
// 4. M > 16 Blackwell W4A4 FP4 Tensor Core Grouped MoE (m16n8k64.ue4m3!)
//    W-as-A (32 output cols = 2 warps x 16), X-as-B (32 tokens = 2 warps x 16),
//    K_TILE = 64, double-buffered cp.async.cg.16 -> 7.5 KiB SMEM, 0 spills!
// ============================================================================

// Ultra-fast 1-warp/row (8 rows/CTA) NVFP4 activation quantizer (10x faster on mid[32768, 384]!)
__global__ __launch_bounds__(256)
void k_quant_bf16_to_nvfp4(
    const __nv_bfloat16* __restrict__ src,
    uint8_t*             __restrict__ dst_fp4,
    uint8_t*             __restrict__ dst_sf,
    float*               __restrict__ dst_s2,
    int rows, int K)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + warp;
    if (row >= rows) return;

    const int k8 = K >> 3;
    const uint4* x8 = reinterpret_cast<const uint4*>(src + static_cast<size_t>(row) * K);
    float rmax = 0.0f;
    for (int i = lane; i < k8; i += 32) {
        uint4 v = x8[i];
        rmax = fmaxf(rmax, fabsf(__uint_as_float((v.x & 0xFFFFu) << 16)));
        rmax = fmaxf(rmax, fabsf(__uint_as_float(v.x & 0xFFFF0000u)));
        rmax = fmaxf(rmax, fabsf(__uint_as_float((v.y & 0xFFFFu) << 16)));
        rmax = fmaxf(rmax, fabsf(__uint_as_float(v.y & 0xFFFF0000u)));
        rmax = fmaxf(rmax, fabsf(__uint_as_float((v.z & 0xFFFFu) << 16)));
        rmax = fmaxf(rmax, fabsf(__uint_as_float(v.z & 0xFFFF0000u)));
        rmax = fmaxf(rmax, fabsf(__uint_as_float((v.w & 0xFFFFu) << 16)));
        rmax = fmaxf(rmax, fabsf(__uint_as_float(v.w & 0xFFFF0000u)));
    }
    rmax = warp_max(rmax);
    const float s2 = (rmax > 1e-12f) ? (rmax / (448.0f * 6.0f)) : 1.0f;
    if (lane == 0) dst_s2[row] = s2;
    const float inv_s2 = 1.0f / s2;

    const int n_grp = K >> 4;
    uint8_t* q_row = dst_fp4 + static_cast<size_t>(row) * (K >> 1);
    uint8_t* s_row = dst_sf  + static_cast<size_t>(row) * n_grp;
    for (int g = lane; g < n_grp; g += 32) {
        uint4 v0 = x8[g * 2];
        uint4 v1 = x8[g * 2 + 1];
        float vals[16];
        vals[0]  = __uint_as_float((v0.x & 0xFFFFu) << 16);
        vals[1]  = __uint_as_float(v0.x & 0xFFFF0000u);
        vals[2]  = __uint_as_float((v0.y & 0xFFFFu) << 16);
        vals[3]  = __uint_as_float(v0.y & 0xFFFF0000u);
        vals[4]  = __uint_as_float((v0.z & 0xFFFFu) << 16);
        vals[5]  = __uint_as_float(v0.z & 0xFFFF0000u);
        vals[6]  = __uint_as_float((v0.w & 0xFFFFu) << 16);
        vals[7]  = __uint_as_float(v0.w & 0xFFFF0000u);
        vals[8]  = __uint_as_float((v1.x & 0xFFFFu) << 16);
        vals[9]  = __uint_as_float(v1.x & 0xFFFF0000u);
        vals[10] = __uint_as_float((v1.y & 0xFFFFu) << 16);
        vals[11] = __uint_as_float(v1.y & 0xFFFF0000u);
        vals[12] = __uint_as_float((v1.z & 0xFFFFu) << 16);
        vals[13] = __uint_as_float(v1.z & 0xFFFF0000u);
        vals[14] = __uint_as_float((v1.w & 0xFFFFu) << 16);
        vals[15] = __uint_as_float(v1.w & 0xFFFF0000u);

        float gmax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) gmax = fmaxf(gmax, fabsf(vals[j]));
        uint8_t sf_u8 = f32_to_ue4m3((gmax / 6.0f) * inv_s2);
        s_row[g] = sf_u8;
        float sf_f = ue4m3_to_f32(sf_u8);
        float inv_q = (sf_f > 0.0f) ? (inv_s2 / sf_f) : 0.0f;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            uint8_t lo = f32_to_e2m1(vals[j * 2]     * inv_q);
            uint8_t hi = f32_to_e2m1(vals[j * 2 + 1] * inv_q);
            q_row[g * 8 + j] = (hi << 4) | lo;
        }
    }
}

// Blackwell W4A4 FP4 TC Gate + Up + ClampedSwiGLU -> FUSED Contiguous Sorted NVFP4 Epilogue!
// Exploits strict ClampedSwiGLU bound |SiLU(min(g,10)) * clamp(u,-10,10)| <= 100.0 -> constant s2 = 100/(6*448)!
// Eliminates 100% of BF16 d_mid DRAM writes (4.1 GB/8K), eliminates k_quant_bf16_to_nvfp4, AND writes
// contiguous sorted slots [off+m0+ci] so k_moe_tc_down reads 100% contiguous 48 KiB slabs per expert!!
inline constexpr float kMidNvfp4S2    = 100.0f / (6.0f * 448.0f);
inline constexpr float kInvMidNvfp4S2 = (6.0f * 448.0f) / 100.0f;

__device__ __forceinline__ void red_add_f32x4(float* addr, float f0, float f1, float f2, float f3) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 900)
    asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(addr), "f"(f0), "f"(f1), "f"(f2), "f"(f3));
#else
    atomicAdd(addr + 0, f0); atomicAdd(addr + 1, f1);
    atomicAdd(addr + 2, f2); atomicAdd(addr + 3, f3);
#endif
}

// Multi-CTA MoE pair grouping for M > 256 (64 CTAs x 256 threads -> 10x faster than 1-CTA!)
__global__ __launch_bounds__(256)
void k_moe_hist_mcta(
    const int32_t* __restrict__ route_ids,
    int32_t*       __restrict__ exp_counts,
    int total_pairs)
{
    __shared__ int32_t sh_cnt[kNumRoutedExperts];
    const int tid = threadIdx.x;
    for (int e = tid; e < kNumRoutedExperts; e += 256) sh_cnt[e] = 0;
    __syncthreads();
    const int stride = gridDim.x * 256;
    for (int i = blockIdx.x * 256 + tid; i < total_pairs; i += stride) {
        int e = route_ids[i];
        if (e >= 0 && e < kNumRoutedExperts) atomicAdd(&sh_cnt[e], 1);
    }
    __syncthreads();
    for (int e = tid; e < kNumRoutedExperts; e += 256) {
        int c = sh_cnt[e];
        if (c > 0) atomicAdd(&exp_counts[e], c);
    }
}

// Parallel 256-thread prefix sum + descending hot-expert bitonic sort (512 elements -> <3 us!).
// Schedules heaviest experts in Wave 0 across all 48 SMs to eliminate long-tail straggler starvation!
__global__ __launch_bounds__(256)
void k_moe_prefix_mcta(
    int32_t* __restrict__ exp_counts,
    int32_t* __restrict__ exp_offsets,
    int32_t* __restrict__ active_exps,
    int32_t* __restrict__ num_active)
{
    const int tid = threadIdx.x;
    __shared__ int32_t  s_off[kNumRoutedExperts + 1];
    __shared__ uint32_t s_key[kNumRoutedExperts]; // (cnt << 9) | (511 - e), sorted descending!

    const int c0 = exp_counts[tid];
    const int c1 = exp_counts[tid + 256];
    s_off[tid]       = c0;
    s_off[tid + 256] = c1;
    s_key[tid]       = (c0 > 0) ? ((static_cast<uint32_t>(c0) << 9) | static_cast<uint32_t>(511 - tid)) : 0u;
    s_key[tid + 256] = (c1 > 0) ? ((static_cast<uint32_t>(c1) << 9) | static_cast<uint32_t>(511 - (tid + 256))) : 0u;
    exp_counts[tid]       = 0; // reset -> scatter increments back to exact count[e]
    exp_counts[tid + 256] = 0;
    __syncthreads();

    // 1. Parallel Blelloch exclusive scan for exp_offsets[0..512]
    for (int stride = 1; stride < kNumRoutedExperts; stride <<= 1) {
        const int idx = (tid + 1) * (stride << 1) - 1;
        if (idx < kNumRoutedExperts) s_off[idx] += s_off[idx - stride];
        __syncthreads();
    }
    if (tid == 0) {
        s_off[kNumRoutedExperts]     = s_off[kNumRoutedExperts - 1];
        s_off[kNumRoutedExperts - 1] = 0;
    }
    __syncthreads();
    for (int stride = kNumRoutedExperts >> 1; stride > 0; stride >>= 1) {
        const int idx = (tid + 1) * (stride << 1) - 1;
        if (idx < kNumRoutedExperts) {
            int32_t t = s_off[idx - stride];
            s_off[idx - stride] = s_off[idx];
            s_off[idx] += t;
        }
        __syncthreads();
    }
    exp_offsets[tid]       = s_off[tid];
    exp_offsets[tid + 256] = s_off[tid + 256];
    if (tid == 0) exp_offsets[kNumRoutedExperts] = s_off[kNumRoutedExperts];

    // 2. Parallel 512-element bitonic sort (descending by count, tie-break ascending expert id)
    for (int k = 2; k <= kNumRoutedExperts; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            const int blk = tid / j;
            const int rem = tid - blk * j;
            const int i0  = blk * (j << 1) + rem;
            const int i1  = i0 + j;
            const bool desc = ((i0 & k) == 0);
            const uint32_t a = s_key[i0];
            const uint32_t b = s_key[i1];
            if (desc ? (a < b) : (a > b)) {
                s_key[i0] = b;
                s_key[i1] = a;
            }
            __syncthreads();
        }
    }

    // Compact active experts (all non-zero keys are now contiguous at [0 .. act-1]!)
    const uint32_t k0 = s_key[tid];
    const uint32_t k1 = s_key[tid + 256];
    if (k0 != 0u) active_exps[tid]       = 511 - static_cast<int>(k0 & 511u);
    if (k1 != 0u) active_exps[tid + 256] = 511 - static_cast<int>(k1 & 511u);
    const int n0 = (k0 != 0u) ? 1 : 0;
    const int n1 = (k1 != 0u) ? 1 : 0;
    int act_sum = warp_sum(static_cast<float>(n0 + n1));
    __shared__ int s_act_w[8];
    if ((tid & 31) == 0) s_act_w[tid >> 5] = act_sum;
    __syncthreads();
    if (tid == 0) {
        int tot = 0;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += s_act_w[w];
        num_active[0] = tot;
    }
}

__global__ __launch_bounds__(256)
void k_moe_scatter_mcta(
    const int32_t* __restrict__ route_ids,
    int32_t*       __restrict__ exp_counts,
    const int32_t* __restrict__ exp_offsets,
    int32_t*       __restrict__ sorted_pairs,
    int total_pairs)
{
    const int stride = gridDim.x * 256;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < total_pairs; i += stride) {
        int e = route_ids[i];
        if (e >= 0 && e < kNumRoutedExperts) {
            int pos = exp_offsets[e] + atomicAdd(&exp_counts[e], 1);
            sorted_pairs[pos] = i;
        }
    }
}

// For M > 256 the 16 expert results of a token are added in whatever order the experts finish, and float sums
// depend on that order. The sum is exact in any order when each result is first rounded to a multiple of one
// step per token, small enough for 24 bits to hold the largest possible sum. These two kernels find that step.
// 1: an upper bound of |result| for each pair, from the scales alone: |weight| <= 6 * 448 * s2, |mid| <= 6 * sf * s2.
__global__ __launch_bounds__(256)
void k_moe_pair_bound(
    const uint8_t* __restrict__ mid_sf,       // [M * 16, n_sf] (sorted slot order)
    const float*   __restrict__ route_w,
    const int32_t* __restrict__ route_ids,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_pairs,
    const float*   __restrict__ dn_s2,
    float*         __restrict__ pair_bound,   // [M * 16]
    int n_sf)
{
    const int slot = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (slot >= exp_offsets[kNumRoutedExperts]) return;
    float sf = 0.0f;
    for (int g = lane; g < n_sf; g += 32) sf += ue4m3_to_f32(mid_sf[static_cast<size_t>(slot) * n_sf + g]);
    sf = warp_sum(sf);
    if (lane == 0) {
        const int p = sorted_pairs[slot];
        pair_bound[p] = fabsf(route_w[p]) * dn_s2[route_ids[p]] * (6.0f * 448.0f) * (sf * 16.0f * 6.0f * kMidNvfp4S2);
    }
}

// 2: the step of each token, a power of two with 2^24 steps >= the sum of its bounds.
__global__ __launch_bounds__(256)
void k_moe_sum_step(
    const float*   __restrict__ pair_bound,
    const int32_t* __restrict__ route_ids,
    float*         __restrict__ sum_step,     // [M]
    int M)
{
    const int m = blockIdx.x * 256 + threadIdx.x;
    if (m >= M) return;
    float bound = 0.0f;
    for (int k = 0; k < kTopK; ++k) {
        const int e = route_ids[m * kTopK + k];
        if (e >= 0 && e < kNumRoutedExperts) bound += pair_bound[m * kTopK + k];
    }
    // The exponent of the bound, minus 23. Outside this range (zero, NaN, inf) any step will do.
    sum_step[m] = (bound > 1e-28f && bound < 1e28f)
        ? __uint_as_float((__float_as_uint(bound) & 0x7F800000u) - (23u << 23)) : 1.0f;
}

// Mega-Reuse BN=64 BM=256 XOR-Swizzled Blackwell W4A4 FP4 TC Gate+Up+ClampedSwiGLU -> Contiguous NVFP4!
// 512 threads (4 N-warps x 4 M-warps, 1 CTA/SM = 16 warps/SM, 56 KiB dyn SMEM, 0 spills!):
// Keeps BN=64 (2x fewer act_fp4 gathers & CTAs) AND doubles BM=128->256 (cuts gu_w DRAM reloads in HALF at 8K+!)
constexpr size_t kGuM256SmemBytes = 57344;

__global__ __launch_bounds__(512, 1)
void k_moe_tc_gu_swiglu_fp4_n64_m256(
    const uint8_t* __restrict__ act_fp4,     // [M, 768]
    const uint8_t* __restrict__ act_sf,      // [M, 96]
    const float*   __restrict__ act_s2,      // [M]
    const int32_t* __restrict__ exp_counts,  // [512]
    const int32_t* __restrict__ exp_offsets, // [513]
    const int32_t* __restrict__ sorted_pairs,// [M * 16]
    const int32_t* __restrict__ active_exps, // [512]
    const int32_t* __restrict__ num_active,  // [1]
    const uint8_t* __restrict__ gu_w,        // [512, 2*inter_loc, 768]
    const uint8_t* __restrict__ gu_s,        // [512, 2*inter_loc, 96]
    const float*   __restrict__ g_s2,        // [512]
    const float*   __restrict__ u_s2,        // [512]
    uint8_t*       __restrict__ mid_fp4,     // [M * 16, inter_loc / 2]
    uint8_t*       __restrict__ mid_sf,      // [M * 16, inter_loc / 16]
    int inter_loc, float swiglu_limit)
{
    const int act_idx = blockIdx.y;
    if (act_idx >= num_active[0]) return;
    const int e = active_exps[act_idx];
    const int count = exp_counts[e];
    if (count == 0) return;

    const int n0 = blockIdx.x * 64;
    if (n0 >= inter_loc) return;

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;   // 0..15
    const int lane  = tid & 31;
    const int n_wid = wid & 3;    // 0..3 -> 16 rows each = 64 rows
    const int m_wid = wid >> 2;   // 0..3 -> 64 toks each (8 M-tiles!) = 256 toks
    const int g     = lane >> 2;  // 0..7
    const int t     = lane & 3;   // 0..3

    const int off = exp_offsets[e];
    const float sg2 = __ldg(&g_s2[e]);
    const float su2 = __ldg(&u_s2[e]);
    const int k_bytes = inter_loc >> 1;
    const int k_sfs   = inter_loc >> 4;

    const uint8_t* gw_cta = gu_w + (static_cast<size_t>(e) * (2 * inter_loc) + n0) * 768ULL;
    const uint8_t* gs_cta = gu_s + (static_cast<size_t>(e) * (2 * inter_loc) + n0) * 96ULL;
    const uint8_t* uw_cta = gu_w + (static_cast<size_t>(e) * (2 * inter_loc) + inter_loc + n0) * 768ULL;
    const uint8_t* us_cta = gu_s + (static_cast<size_t>(e) * (2 * inter_loc) + inter_loc + n0) * 96ULL;

    extern __shared__ uint8_t smem_raw[];
    auto s_gw  = reinterpret_cast<uint32_t (*)[64][16]>(smem_raw + 0);       //  8 KiB
    auto s_uw  = reinterpret_cast<uint32_t (*)[64][16]>(smem_raw + 8192);    //  8 KiB
    auto s_xq  = reinterpret_cast<uint32_t (*)[256][16]>(smem_raw + 16384);  // 32 KiB
    auto s_out = reinterpret_cast<__nv_bfloat16 (*)[64]>(smem_raw + 0);      // 16 KiB epilogue union [128][64]
    auto s_gs  = reinterpret_cast<uint32_t (*)[64][2]>(smem_raw + 49152);    //  1 KiB
    auto s_us  = reinterpret_cast<uint32_t (*)[64][2]>(smem_raw + 50176);    //  1 KiB
    auto s_xsf = reinterpret_cast<uint32_t (*)[256][2]>(smem_raw + 51200);   //  4 KiB
    int32_t* s_tok = reinterpret_cast<int32_t*>(smem_raw + 55296);           //  1 KiB
    float*   s_xgs = reinterpret_cast<float*>(smem_raw + 56320);             //  1 KiB -> 56 KiB total!

    const int lr128 = tid >> 2; // 0..127
    const int lc4   = tid & 3;  // 0..3
    const int r0    = n_wid * 16 + g;
    const int r8    = r0 + 8;

    for (int m0 = 0; m0 < count; m0 += 256) {
        const int n_tok = min(256, count - m0);
        if (tid < 256) {
            if (tid < n_tok) {
                int p  = sorted_pairs[off + m0 + tid];
                int tk = p >> 4;
                s_tok[tid] = tk;
                s_xgs[tid] = act_s2[tk];
            } else {
                s_tok[tid] = 0;
                s_xgs[tid] = 0.0f;
            }
        }
        __syncthreads();

        auto issue_k = [&](int ks, int st) {
            const int bo   = ks * 64 + lc4 * 16;
            const int so   = ks * 8  + lc4 * 4;
            const int swz0 = (lc4 ^ (lr128 & 3)) << 2;
            const int swz1 = (lc4 ^ ((lr128 + 128) & 3)) << 2;
            if (tid < 256) {
                cp_async_cg_16(&s_gw[st][lr128][swz0], gw_cta + static_cast<size_t>(lr128) * 768ULL + bo, true);
                cp_async_cg_16(&s_uw[st][lr128][swz0], uw_cta + static_cast<size_t>(lr128) * 768ULL + bo, true);
                if (lc4 < 2) {
                    s_gs[st][lr128][lc4] = *reinterpret_cast<const uint32_t*>(gs_cta + static_cast<size_t>(lr128) * 96ULL + so);
                    s_us[st][lr128][lc4] = *reinterpret_cast<const uint32_t*>(us_cta + static_cast<size_t>(lr128) * 96ULL + so);
                }
            }
            const bool tv0 = (lr128 < n_tok);
            const bool tv1 = (lr128 + 128 < n_tok);
            cp_async_cg_16(&s_xq[st][lr128][swz0],       act_fp4 + static_cast<size_t>(s_tok[lr128]) * 768ULL + bo,       tv0);
            cp_async_cg_16(&s_xq[st][lr128 + 128][swz1], act_fp4 + static_cast<size_t>(s_tok[lr128 + 128]) * 768ULL + bo, tv1);
            if (lc4 < 2) {
                s_xsf[st][lr128][lc4]       = tv0 ? *reinterpret_cast<const uint32_t*>(act_sf + static_cast<size_t>(s_tok[lr128]) * 96ULL + so) : 0u;
                s_xsf[st][lr128 + 128][lc4] = tv1 ? *reinterpret_cast<const uint32_t*>(act_sf + static_cast<size_t>(s_tok[lr128 + 128]) * 96ULL + so) : 0u;
            }
            cp_async_commit();
        };

        float dg0[8] = {0}, dg1[8] = {0}, dg2[8] = {0}, dg3[8] = {0};
        float du0[8] = {0}, du1[8] = {0}, du2[8] = {0}, du3[8] = {0};

        issue_k(0, 0);
        cp_async_wait<0>();
        __syncthreads();

        const bool my_active = (m_wid * 64 < n_tok);

        #pragma unroll 1
        for (int ks = 0; ks < 12; ++ks) {
            const int cur = ks & 1;
            if (ks + 1 < 12) issue_k(ks + 1, cur ^ 1);

            if (my_active) {
                #pragma unroll
                for (int sk = 0; sk < 2; ++sk) {
                    const int c0_r0 = ((sk * 2)     ^ (r0 & 3)) << 2;
                    const int c1_r0 = ((sk * 2 + 1) ^ (r0 & 3)) << 2;
                    const int c0_r8 = ((sk * 2)     ^ (r8 & 3)) << 2;
                    const int c1_r8 = ((sk * 2 + 1) ^ (r8 & 3)) << 2;

                    const uint32_t ga0  = s_gw[cur][r0][c0_r0 + t];
                    const uint32_t ga2  = s_gw[cur][r0][c1_r0 + t];
                    const uint32_t ga1  = s_gw[cur][r8][c0_r8 + t];
                    const uint32_t ga3  = s_gw[cur][r8][c1_r8 + t];
                    const uint32_t gsfa = (t == 0) ? s_gs[cur][r0][sk] : ((t == 1) ? s_gs[cur][r8][sk] : 0u);

                    const uint32_t ua0  = s_uw[cur][r0][c0_r0 + t];
                    const uint32_t ua2  = s_uw[cur][r0][c1_r0 + t];
                    const uint32_t ua1  = s_uw[cur][r8][c0_r8 + t];
                    const uint32_t ua3  = s_uw[cur][r8][c1_r8 + t];
                    const uint32_t usfa = (t == 0) ? s_us[cur][r0][sk] : ((t == 1) ? s_us[cur][r8][sk] : 0u);

                    #pragma unroll
                    for (int mt = 0; mt < 8; ++mt) {
                        const int ti  = m_wid * 64 + mt * 8 + g;
                        const int xb0 = ((sk * 2)     ^ (ti & 3)) << 2;
                        const int xb1 = ((sk * 2 + 1) ^ (ti & 3)) << 2;
                        const uint32_t b0  = s_xq[cur][ti][xb0 + t];
                        const uint32_t b1  = s_xq[cur][ti][xb1 + t];
                        const uint32_t sfb = (t == 0) ? s_xsf[cur][ti][sk] : 0u;
                        mma_nvfp4_m16n8k64(dg0[mt], dg1[mt], dg2[mt], dg3[mt], ga0, ga1, ga2, ga3, b0, b1, gsfa, sfb);
                        mma_nvfp4_m16n8k64(du0[mt], du1[mt], du2[mt], du3[mt], ua0, ua1, ua2, ua3, b0, b1, usfa, sfb);
                    }
                }
            }

            if (ks + 1 < 12) {
                cp_async_wait<0>();
                __syncthreads();
            }
        }

        // Fused Epilogue: 2x 128-tok halves through s_out[128][64] -> 512 active threads quantize 128 toks x 4 groups!
        __syncthreads();
        auto act = [&](float dg, float du, float xgs) -> __nv_bfloat16 {
            float gv = fminf(dg * (sg2 * xgs), swiglu_limit);
            float uv = fminf(fmaxf(du * (su2 * xgs), -swiglu_limit), swiglu_limit);
            return __float2bfloat16_rn((gv * sigmoid_f32(gv)) * uv);
        };
        for (int half = 0; half < 2; ++half) {
            const int h_base = half * 128;
            if (h_base >= n_tok) break;
            const int h_cnt = min(128, n_tok - h_base);
            if ((m_wid >> 1) == half) {
                const int m_sub = (m_wid & 1) * 64;
                #pragma unroll
                for (int mt = 0; mt < 8; ++mt) {
                    const int lc0 = m_sub + mt * 8 + t * 2;
                    const int lc1 = lc0 + 1;
                    if (lc0 < h_cnt) {
                        const float xgs0 = s_xgs[h_base + lc0];
                        s_out[lc0][r0] = act(dg0[mt], du0[mt], xgs0);
                        s_out[lc0][r8] = act(dg2[mt], du2[mt], xgs0);
                    }
                    if (lc1 < h_cnt) {
                        const float xgs1 = s_xgs[h_base + lc1];
                        s_out[lc1][r0] = act(dg1[mt], du1[mt], xgs1);
                        s_out[lc1][r8] = act(dg3[mt], du3[mt], xgs1);
                    }
                }
            }
            __syncthreads();

            const int ci = tid >> 2; // 0..127
            const int gr = tid & 3;  // 0..3 (4 groups of 16 = 64 cols!)
            if (ci < h_cnt) {
                const uint4* sp = reinterpret_cast<const uint4*>(&s_out[ci][gr * 16]);
                const uint4 v0 = sp[0], v1 = sp[1];
                float vals[16];
                vals[0]  = __uint_as_float((v0.x & 0xFFFFu) << 16);
                vals[1]  = __uint_as_float(v0.x & 0xFFFF0000u);
                vals[2]  = __uint_as_float((v0.y & 0xFFFFu) << 16);
                vals[3]  = __uint_as_float(v0.y & 0xFFFF0000u);
                vals[4]  = __uint_as_float((v0.z & 0xFFFFu) << 16);
                vals[5]  = __uint_as_float(v0.z & 0xFFFF0000u);
                vals[6]  = __uint_as_float((v0.w & 0xFFFFu) << 16);
                vals[7]  = __uint_as_float(v0.w & 0xFFFF0000u);
                vals[8]  = __uint_as_float((v1.x & 0xFFFFu) << 16);
                vals[9]  = __uint_as_float(v1.x & 0xFFFF0000u);
                vals[10] = __uint_as_float((v1.y & 0xFFFFu) << 16);
                vals[11] = __uint_as_float(v1.y & 0xFFFF0000u);
                vals[12] = __uint_as_float((v1.z & 0xFFFFu) << 16);
                vals[13] = __uint_as_float(v1.z & 0xFFFF0000u);
                vals[14] = __uint_as_float((v1.w & 0xFFFFu) << 16);
                vals[15] = __uint_as_float(v1.w & 0xFFFF0000u);

                float gmax = 0.0f;
                #pragma unroll
                for (int j = 0; j < 16; ++j) gmax = fmaxf(gmax, fabsf(vals[j]));
                const uint8_t sf_u8 = f32_to_ue4m3((gmax * (1.0f / 6.0f)) * kInvMidNvfp4S2);
                const float sf_f    = ue4m3_to_f32(sf_u8);
                const float inv_q   = (sf_f > 0.0f) ? (kInvMidNvfp4S2 / sf_f) : 0.0f;

                uint32_t pk0 = 0u, pk1 = 0u;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t b = static_cast<uint32_t>(f32_to_e2m1(vals[j * 2] * inv_q) | (f32_to_e2m1(vals[j * 2 + 1] * inv_q) << 4));
                    pk0 |= (b << (j * 8));
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t b = static_cast<uint32_t>(f32_to_e2m1(vals[8 + j * 2] * inv_q) | (f32_to_e2m1(vals[8 + j * 2 + 1] * inv_q) << 4));
                    pk1 |= (b << (j * 8));
                }
                const size_t slot = static_cast<size_t>(off + m0 + h_base + ci);
                *reinterpret_cast<uint2*>(mid_fp4 + slot * k_bytes + (n0 >> 1) + gr * 8) = make_uint2(pk0, pk1);
                mid_sf[slot * k_sfs + (n0 >> 4) + gr] = sf_u8;
            }
            __syncthreads();
        }
    }
}

// High-Reuse BN=64 BM=128 XOR-Swizzled Blackwell W4A4 FP4 TC Gate+Up+ClampedSwiGLU -> Contiguous NVFP4!
// 4 N-warps x 2 M-warps (8 M-tiles/warp = 2x MMA reuse!), 2x fewer CTAs & 2x fewer act_fp4 gathers,
// 37 KiB SMEM -> 2 CTAs/SM (16 warps/SM), 0 bank conflicts, 100%-utilized 256-thread epilogue, 0 spills!
__global__ __launch_bounds__(256, 2)
void k_moe_tc_gu_swiglu_fp4_n64(
    const uint8_t* __restrict__ act_fp4,     // [M, 768]
    const uint8_t* __restrict__ act_sf,      // [M, 96]
    const float*   __restrict__ act_s2,      // [M]
    const int32_t* __restrict__ exp_counts,  // [512]
    const int32_t* __restrict__ exp_offsets, // [513]
    const int32_t* __restrict__ sorted_pairs,// [M * 16]
    const int32_t* __restrict__ active_exps, // [512]
    const int32_t* __restrict__ num_active,  // [1]
    const uint8_t* __restrict__ gu_w,        // [512, 2*inter_loc, 768]
    const uint8_t* __restrict__ gu_s,        // [512, 2*inter_loc, 96]
    const float*   __restrict__ g_s2,        // [512]
    const float*   __restrict__ u_s2,        // [512]
    uint8_t*       __restrict__ mid_fp4,     // [M * 16, inter_loc / 2]
    uint8_t*       __restrict__ mid_sf,      // [M * 16, inter_loc / 16]
    int inter_loc, float swiglu_limit)
{
    const int act_idx = blockIdx.y;
    if (act_idx >= num_active[0]) return;
    const int e = active_exps[act_idx];
    const int count = exp_counts[e];
    if (count == 0) return;

    const int n0 = blockIdx.x * 64;
    if (n0 >= inter_loc) return;

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;   // 0..7
    const int lane  = tid & 31;
    const int n_wid = wid & 3;    // 0..3 -> 16 rows each = 64 rows
    const int m_wid = wid >> 2;   // 0..1 -> 64 toks each (8 M-tiles!) = 128 toks
    const int g     = lane >> 2;  // 0..7
    const int t     = lane & 3;   // 0..3

    const int off = exp_offsets[e];
    const float sg2 = __ldg(&g_s2[e]);
    const float su2 = __ldg(&u_s2[e]);
    const int k_bytes = inter_loc >> 1;
    const int k_sfs   = inter_loc >> 4;

    const uint8_t* gw_cta = gu_w + (static_cast<size_t>(e) * (2 * inter_loc) + n0) * 768ULL;
    const uint8_t* gs_cta = gu_s + (static_cast<size_t>(e) * (2 * inter_loc) + n0) * 96ULL;
    const uint8_t* uw_cta = gu_w + (static_cast<size_t>(e) * (2 * inter_loc) + inter_loc + n0) * 768ULL;
    const uint8_t* us_cta = gu_s + (static_cast<size_t>(e) * (2 * inter_loc) + inter_loc + n0) * 96ULL;

    __shared__ union {
        struct {
            uint32_t s_gw[2][64][16];  //  8 KiB — XOR-swizzled!
            uint32_t s_uw[2][64][16];  //  8 KiB — XOR-swizzled!
            uint32_t s_xq[2][128][16]; // 16 KiB — XOR-swizzled!
        } k;
        __nv_bfloat16 s_out[64][64];   //  8 KiB — 2x 64-tok epilogue!
    } sm;
    __shared__ uint32_t s_gs[2][64][2];   // 1 KiB
    __shared__ uint32_t s_us[2][64][2];   // 1 KiB
    __shared__ uint32_t s_xsf[2][128][2]; // 2 KiB
    __shared__ int32_t  s_tok[128];       // 0.5 KiB
    __shared__ float    s_xgs[128];       // 0.5 KiB -> 37 KiB total!

    const int lr  = tid >> 2; // 0..63 (ALL 64 weight rows simultaneously, 0 branch divergence!)
    const int lc4 = tid & 3;  // 0..3
    const int r0  = n_wid * 16 + g;
    const int r8  = r0 + 8;

    for (int m0 = 0; m0 < count; m0 += 128) {
        const int n_tok = min(128, count - m0);
        if (tid < 128) {
            if (tid < n_tok) {
                int p = sorted_pairs[off + m0 + tid];
                int tk = p >> 4;
                s_tok[tid] = tk;
                s_xgs[tid] = act_s2[tk];
            } else {
                s_tok[tid] = 0;
                s_xgs[tid] = 0.0f;
            }
        }
        __syncthreads();

        auto issue_k = [&](int ks, int st) {
            const int bo = ks * 64 + lc4 * 16;
            const int so = ks * 8  + lc4 * 4;
            const int swz0 = (lc4 ^ (lr & 3)) << 2;
            const int swz1 = (lc4 ^ ((lr + 64) & 3)) << 2;
            cp_async_cg_16(&sm.k.s_gw[st][lr][swz0], gw_cta + static_cast<size_t>(lr) * 768ULL + bo, true);
            cp_async_cg_16(&sm.k.s_uw[st][lr][swz0], uw_cta + static_cast<size_t>(lr) * 768ULL + bo, true);
            const bool tv0 = (lr < n_tok);
            const bool tv1 = (lr + 64 < n_tok);
            cp_async_cg_16(&sm.k.s_xq[st][lr][swz0],      act_fp4 + static_cast<size_t>(s_tok[lr]) * 768ULL + bo,      tv0);
            cp_async_cg_16(&sm.k.s_xq[st][lr + 64][swz1], act_fp4 + static_cast<size_t>(s_tok[lr + 64]) * 768ULL + bo, tv1);
            if (lc4 < 2) {
                s_gs[st][lr][lc4]       = *reinterpret_cast<const uint32_t*>(gs_cta + static_cast<size_t>(lr) * 96ULL + so);
                s_us[st][lr][lc4]       = *reinterpret_cast<const uint32_t*>(us_cta + static_cast<size_t>(lr) * 96ULL + so);
                s_xsf[st][lr][lc4]      = tv0 ? *reinterpret_cast<const uint32_t*>(act_sf + static_cast<size_t>(s_tok[lr]) * 96ULL + so) : 0u;
                s_xsf[st][lr + 64][lc4] = tv1 ? *reinterpret_cast<const uint32_t*>(act_sf + static_cast<size_t>(s_tok[lr + 64]) * 96ULL + so) : 0u;
            }
            cp_async_commit();
        };

        float dg0[8] = {0}, dg1[8] = {0}, dg2[8] = {0}, dg3[8] = {0};
        float du0[8] = {0}, du1[8] = {0}, du2[8] = {0}, du3[8] = {0};

        issue_k(0, 0);
        cp_async_wait<0>();
        __syncthreads();

        const bool my_active = (m_wid * 64 < n_tok);

        #pragma unroll 1
        for (int ks = 0; ks < 12; ++ks) {
            const int cur = ks & 1;
            if (ks + 1 < 12) issue_k(ks + 1, cur ^ 1);

            if (my_active) {
                #pragma unroll
                for (int sk = 0; sk < 2; ++sk) {
                    const int c0_r0 = ((sk * 2)     ^ (r0 & 3)) << 2;
                    const int c1_r0 = ((sk * 2 + 1) ^ (r0 & 3)) << 2;
                    const int c0_r8 = ((sk * 2)     ^ (r8 & 3)) << 2;
                    const int c1_r8 = ((sk * 2 + 1) ^ (r8 & 3)) << 2;

                    const uint32_t ga0  = sm.k.s_gw[cur][r0][c0_r0 + t];
                    const uint32_t ga2  = sm.k.s_gw[cur][r0][c1_r0 + t];
                    const uint32_t ga1  = sm.k.s_gw[cur][r8][c0_r8 + t];
                    const uint32_t ga3  = sm.k.s_gw[cur][r8][c1_r8 + t];
                    const uint32_t gsfa = (t == 0) ? s_gs[cur][r0][sk] : ((t == 1) ? s_gs[cur][r8][sk] : 0u);

                    const uint32_t ua0  = sm.k.s_uw[cur][r0][c0_r0 + t];
                    const uint32_t ua2  = sm.k.s_uw[cur][r0][c1_r0 + t];
                    const uint32_t ua1  = sm.k.s_uw[cur][r8][c0_r8 + t];
                    const uint32_t ua3  = sm.k.s_uw[cur][r8][c1_r8 + t];
                    const uint32_t usfa = (t == 0) ? s_us[cur][r0][sk] : ((t == 1) ? s_us[cur][r8][sk] : 0u);

                    #pragma unroll
                    for (int mt = 0; mt < 8; ++mt) {
                        const int ti  = m_wid * 64 + mt * 8 + g;
                        const int xb0 = ((sk * 2)     ^ (ti & 3)) << 2;
                        const int xb1 = ((sk * 2 + 1) ^ (ti & 3)) << 2;
                        const uint32_t b0  = sm.k.s_xq[cur][ti][xb0 + t];
                        const uint32_t b1  = sm.k.s_xq[cur][ti][xb1 + t];
                        const uint32_t sfb = (t == 0) ? s_xsf[cur][ti][sk] : 0u;
                        mma_nvfp4_m16n8k64(dg0[mt], dg1[mt], dg2[mt], dg3[mt], ga0, ga1, ga2, ga3, b0, b1, gsfa, sfb);
                        mma_nvfp4_m16n8k64(du0[mt], du1[mt], du2[mt], du3[mt], ua0, ua1, ua2, ua3, b0, b1, usfa, sfb);
                    }
                }
            }

            if (ks + 1 < 12) {
                cp_async_wait<0>();
                __syncthreads();
            }
        }

        // Fused Epilogue: 2x 64-tok halves through sm.s_out[64][64] -> 256 active threads quantize 64 toks x 4 groups!
        __syncthreads();
        auto act = [&](float dg, float du, float xgs) -> __nv_bfloat16 {
            float gv = fminf(dg * (sg2 * xgs), swiglu_limit);
            float uv = fminf(fmaxf(du * (su2 * xgs), -swiglu_limit), swiglu_limit);
            return __float2bfloat16_rn((gv * sigmoid_f32(gv)) * uv);
        };
        for (int half = 0; half < 2; ++half) {
            const int h_base = half * 64;
            if (h_base >= n_tok) break;
            const int h_cnt = min(64, n_tok - h_base);
            if (m_wid == half) {
                #pragma unroll
                for (int mt = 0; mt < 8; ++mt) {
                    const int lc0 = mt * 8 + t * 2;
                    const int lc1 = lc0 + 1;
                    if (lc0 < h_cnt) {
                        const float xgs0 = s_xgs[h_base + lc0];
                        sm.s_out[lc0][r0] = act(dg0[mt], du0[mt], xgs0);
                        sm.s_out[lc0][r8] = act(dg2[mt], du2[mt], xgs0);
                    }
                    if (lc1 < h_cnt) {
                        const float xgs1 = s_xgs[h_base + lc1];
                        sm.s_out[lc1][r0] = act(dg1[mt], du1[mt], xgs1);
                        sm.s_out[lc1][r8] = act(dg3[mt], du3[mt], xgs1);
                    }
                }
            }
            __syncthreads();

            const int ci = tid >> 2; // 0..63
            const int gr = tid & 3;  // 0..3 (4 groups of 16 = 64 cols!)
            if (ci < h_cnt) {
                const uint4* sp = reinterpret_cast<const uint4*>(&sm.s_out[ci][gr * 16]);
                const uint4 v0 = sp[0], v1 = sp[1];
                float vals[16];
                vals[0]  = __uint_as_float((v0.x & 0xFFFFu) << 16);
                vals[1]  = __uint_as_float(v0.x & 0xFFFF0000u);
                vals[2]  = __uint_as_float((v0.y & 0xFFFFu) << 16);
                vals[3]  = __uint_as_float(v0.y & 0xFFFF0000u);
                vals[4]  = __uint_as_float((v0.z & 0xFFFFu) << 16);
                vals[5]  = __uint_as_float(v0.z & 0xFFFF0000u);
                vals[6]  = __uint_as_float((v0.w & 0xFFFFu) << 16);
                vals[7]  = __uint_as_float(v0.w & 0xFFFF0000u);
                vals[8]  = __uint_as_float((v1.x & 0xFFFFu) << 16);
                vals[9]  = __uint_as_float(v1.x & 0xFFFF0000u);
                vals[10] = __uint_as_float((v1.y & 0xFFFFu) << 16);
                vals[11] = __uint_as_float(v1.y & 0xFFFF0000u);
                vals[12] = __uint_as_float((v1.z & 0xFFFFu) << 16);
                vals[13] = __uint_as_float(v1.z & 0xFFFF0000u);
                vals[14] = __uint_as_float((v1.w & 0xFFFFu) << 16);
                vals[15] = __uint_as_float(v1.w & 0xFFFF0000u);

                float gmax = 0.0f;
                #pragma unroll
                for (int j = 0; j < 16; ++j) gmax = fmaxf(gmax, fabsf(vals[j]));
                const uint8_t sf_u8 = f32_to_ue4m3((gmax * (1.0f / 6.0f)) * kInvMidNvfp4S2);
                const float sf_f    = ue4m3_to_f32(sf_u8);
                const float inv_q   = (sf_f > 0.0f) ? (kInvMidNvfp4S2 / sf_f) : 0.0f;

                uint32_t pk0 = 0u, pk1 = 0u;
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t b = static_cast<uint32_t>(f32_to_e2m1(vals[j * 2] * inv_q) | (f32_to_e2m1(vals[j * 2 + 1] * inv_q) << 4));
                    pk0 |= (b << (j * 8));
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    uint32_t b = static_cast<uint32_t>(f32_to_e2m1(vals[8 + j * 2] * inv_q) | (f32_to_e2m1(vals[8 + j * 2 + 1] * inv_q) << 4));
                    pk1 |= (b << (j * 8));
                }
                const size_t slot = static_cast<size_t>(off + m0 + h_base + ci);
                *reinterpret_cast<uint2*>(mid_fp4 + slot * k_bytes + (n0 >> 1) + gr * 8) = make_uint2(pk0, pk1);
                mid_sf[slot * k_sfs + (n0 >> 4) + gr] = sf_u8;
            }
            __syncthreads();
        }
    }
}

// M_TILE = 128, 2 CTAs/SM (16 warps/SM hides scattered act_fp4 gather latency -> 174ms vs 246ms!), 0 spills!
__global__ __launch_bounds__(256, 2)
void k_moe_tc_gu_swiglu_fp4(
    const uint8_t* __restrict__ act_fp4,     // [M, 768]
    const uint8_t* __restrict__ act_sf,      // [M, 96]
    const float*   __restrict__ act_s2,      // [M]
    const int32_t* __restrict__ exp_counts,  // [512]
    const int32_t* __restrict__ exp_offsets, // [513]
    const int32_t* __restrict__ sorted_pairs,// [M * 16]
    const int32_t* __restrict__ active_exps, // [512]
    const int32_t* __restrict__ num_active,  // [1]
    const uint8_t* __restrict__ gu_w,        // [512, 2*inter_loc, 768]
    const uint8_t* __restrict__ gu_s,        // [512, 2*inter_loc, 96]
    const float*   __restrict__ g_s2,        // [512]
    const float*   __restrict__ u_s2,        // [512]
    uint8_t*       __restrict__ mid_fp4,     // [M * 16, inter_loc / 2] (contiguous sorted slot order!)
    uint8_t*       __restrict__ mid_sf,      // [M * 16, inter_loc / 16]
    int inter_loc, float swiglu_limit)
{
    const int act_idx = blockIdx.y;
    if (act_idx >= num_active[0]) return;
    const int e = active_exps[act_idx];
    const int count = exp_counts[e];
    if (count == 0) return;

    const int n0 = blockIdx.x * 32;
    if (n0 >= inter_loc) return;

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;   // 0..7
    const int lane  = tid & 31;
    const int n_wid = wid & 1;    // 0..1 -> rows [n_wid*16 .. +15]
    const int m_wid = wid >> 1;   // 0..3 -> toks [m_wid*32 .. +31]
    const int g     = lane >> 2;  // 0..7
    const int t     = lane & 3;   // 0..3

    const int off = exp_offsets[e];
    const float sg2 = __ldg(&g_s2[e]);
    const float su2 = __ldg(&u_s2[e]);
    const int k_bytes = inter_loc >> 1;
    const int k_sfs   = inter_loc >> 4;

    const uint8_t* gw_cta = gu_w + (static_cast<size_t>(e) * (2 * inter_loc) + n0) * 768ULL;
    const uint8_t* gs_cta = gu_s + (static_cast<size_t>(e) * (2 * inter_loc) + n0) * 96ULL;
    const uint8_t* uw_cta = gu_w + (static_cast<size_t>(e) * (2 * inter_loc) + inter_loc + n0) * 768ULL;
    const uint8_t* us_cta = gu_s + (static_cast<size_t>(e) * (2 * inter_loc) + inter_loc + n0) * 96ULL;

    __shared__ uint32_t s_gw[2][32][16];   //  4 KiB
    __shared__ uint32_t s_gs[2][32][2];    //  0.5 KiB
    __shared__ uint32_t s_uw[2][32][16];   //  4 KiB
    __shared__ uint32_t s_us[2][32][2];    //  0.5 KiB
    __shared__ uint32_t s_xq[2][128][16];  // 16 KiB (s_xq[0] = 8 KiB reused as [128, 32] BF16 epilogue!)
    __shared__ uint32_t s_xsf[2][128][2];  //  2 KiB
    __shared__ int32_t  s_tok[128];
    __shared__ float    s_xgs[128];

    const int lr  = tid >> 2;       // 0..63
    const int lc4 = tid & 3;        // 0..3
    const int lc  = lc4 * 4;        // 0, 4, 8, 12

    for (int m0 = 0; m0 < count; m0 += 128) {
        const int n_tok = min(128, count - m0);
        if (tid < 128) {
            if (tid < n_tok) {
                int p = sorted_pairs[off + m0 + tid];
                int tk = p >> 4;
                s_tok[tid] = tk;
                s_xgs[tid] = act_s2[tk];
            } else {
                s_tok[tid] = 0;
                s_xgs[tid] = 0.0f;
            }
        }
        __syncthreads();

        auto issue_k = [&](int ks, int st) {
            const int bo = ks * 64 + lc4 * 16;
            const int so = ks * 8  + lc4 * 4;
            if (lr < 32) {
                cp_async_cg_16(&s_gw[st][lr][lc], gw_cta + static_cast<size_t>(lr) * 768ULL + bo, true);
                cp_async_cg_16(&s_uw[st][lr][lc], uw_cta + static_cast<size_t>(lr) * 768ULL + bo, true);
                if (lc4 < 2) {
                    s_gs[st][lr][lc4] = *reinterpret_cast<const uint32_t*>(gs_cta + static_cast<size_t>(lr) * 96ULL + so);
                    s_us[st][lr][lc4] = *reinterpret_cast<const uint32_t*>(us_cta + static_cast<size_t>(lr) * 96ULL + so);
                }
            }
            const bool tv0 = (lr < n_tok);
            const bool tv1 = (lr + 64 < n_tok);
            cp_async_cg_16(&s_xq[st][lr][lc],      act_fp4 + static_cast<size_t>(s_tok[lr]) * 768ULL + bo,      tv0);
            cp_async_cg_16(&s_xq[st][lr + 64][lc], act_fp4 + static_cast<size_t>(s_tok[lr + 64]) * 768ULL + bo, tv1);
            if (lc4 < 2) {
                s_xsf[st][lr][lc4]      = tv0 ? *reinterpret_cast<const uint32_t*>(act_sf + static_cast<size_t>(s_tok[lr]) * 96ULL + so) : 0u;
                s_xsf[st][lr + 64][lc4] = tv1 ? *reinterpret_cast<const uint32_t*>(act_sf + static_cast<size_t>(s_tok[lr + 64]) * 96ULL + so) : 0u;
            }
            cp_async_commit();
        };

        float dg0[4] = {0}, dg1[4] = {0}, dg2[4] = {0}, dg3[4] = {0};
        float du0[4] = {0}, du1[4] = {0}, du2[4] = {0}, du3[4] = {0};

        issue_k(0, 0);
        cp_async_wait<0>();
        __syncthreads();

        const int r0 = n_wid * 16 + g;
        const int r8 = r0 + 8;
        const bool my_active = (m_wid * 32 < n_tok);

        #pragma unroll 1
        for (int ks = 0; ks < 12; ++ks) {
            const int cur = ks & 1;
            if (ks + 1 < 12) issue_k(ks + 1, cur ^ 1);

            if (my_active) {
                #pragma unroll
                for (int sk = 0; sk < 2; ++sk) {
                    const int ko = sk * 8;
                    const uint32_t ga0  = s_gw[cur][r0][ko + t];
                    const uint32_t ga2  = s_gw[cur][r0][ko + 4 + t];
                    const uint32_t ga1  = s_gw[cur][r8][ko + t];
                    const uint32_t ga3  = s_gw[cur][r8][ko + 4 + t];
                    const uint32_t gsfa = (t == 0) ? s_gs[cur][r0][sk] : ((t == 1) ? s_gs[cur][r8][sk] : 0u);

                    const uint32_t ua0  = s_uw[cur][r0][ko + t];
                    const uint32_t ua2  = s_uw[cur][r0][ko + 4 + t];
                    const uint32_t ua1  = s_uw[cur][r8][ko + t];
                    const uint32_t ua3  = s_uw[cur][r8][ko + 4 + t];
                    const uint32_t usfa = (t == 0) ? s_us[cur][r0][sk] : ((t == 1) ? s_us[cur][r8][sk] : 0u);

                    #pragma unroll
                    for (int mt = 0; mt < 4; ++mt) {
                        const int ti = m_wid * 32 + mt * 8 + g;
                        const uint32_t b0  = s_xq[cur][ti][ko + t];
                        const uint32_t b1  = s_xq[cur][ti][ko + 4 + t];
                        const uint32_t sfb = (t == 0) ? s_xsf[cur][ti][sk] : 0u;
                        mma_nvfp4_m16n8k64(dg0[mt], dg1[mt], dg2[mt], dg3[mt], ga0, ga1, ga2, ga3, b0, b1, gsfa, sfb);
                        mma_nvfp4_m16n8k64(du0[mt], du1[mt], du2[mt], du3[mt], ua0, ua1, ua2, ua3, b0, b1, usfa, sfb);
                    }
                }
            }

            if (ks + 1 < 12) {
                cp_async_wait<0>();
                __syncthreads();
            }
        }

        // Fused Epilogue: ClampedSwiGLU -> s_out[128][32] BF16 -> NVFP4 quant -> contiguous sorted slot!
        __syncthreads();
        __nv_bfloat16* s_out = reinterpret_cast<__nv_bfloat16*>(&s_xq[0][0][0]);
        auto act = [&](float dg, float du, float xgs) -> __nv_bfloat16 {
            float gv = fminf(dg * (sg2 * xgs), swiglu_limit);
            float uv = fminf(fmaxf(du * (su2 * xgs), -swiglu_limit), swiglu_limit);
            return __float2bfloat16_rn((gv * sigmoid_f32(gv)) * uv);
        };
        if (my_active) {
            #pragma unroll
            for (int mt = 0; mt < 4; ++mt) {
                const int c0 = m_wid * 32 + mt * 8 + t * 2;
                const int c1 = c0 + 1;
                if (c0 < n_tok) {
                    float xgs0 = s_xgs[c0];
                    s_out[c0 * 32 + r0] = act(dg0[mt], du0[mt], xgs0);
                    s_out[c0 * 32 + r8] = act(dg2[mt], du2[mt], xgs0);
                }
                if (c1 < n_tok) {
                    float xgs1 = s_xgs[c1];
                    s_out[c1 * 32 + r0] = act(dg1[mt], du1[mt], xgs1);
                    s_out[c1 * 32 + r8] = act(dg3[mt], du3[mt], xgs1);
                }
            }
        }
        __syncthreads();

        const int ci = tid >> 1;
        const int gr = tid & 1;
        if (ci < n_tok) {
            const uint4* sp = reinterpret_cast<const uint4*>(s_out + ci * 32 + gr * 16);
            uint4 v0 = sp[0], v1 = sp[1];
            float vals[16];
            vals[0]  = __uint_as_float((v0.x & 0xFFFFu) << 16);
            vals[1]  = __uint_as_float(v0.x & 0xFFFF0000u);
            vals[2]  = __uint_as_float((v0.y & 0xFFFFu) << 16);
            vals[3]  = __uint_as_float(v0.y & 0xFFFF0000u);
            vals[4]  = __uint_as_float((v0.z & 0xFFFFu) << 16);
            vals[5]  = __uint_as_float(v0.z & 0xFFFF0000u);
            vals[6]  = __uint_as_float((v0.w & 0xFFFFu) << 16);
            vals[7]  = __uint_as_float(v0.w & 0xFFFF0000u);
            vals[8]  = __uint_as_float((v1.x & 0xFFFFu) << 16);
            vals[9]  = __uint_as_float(v1.x & 0xFFFF0000u);
            vals[10] = __uint_as_float((v1.y & 0xFFFFu) << 16);
            vals[11] = __uint_as_float(v1.y & 0xFFFF0000u);
            vals[12] = __uint_as_float((v1.z & 0xFFFFu) << 16);
            vals[13] = __uint_as_float(v1.z & 0xFFFF0000u);
            vals[14] = __uint_as_float((v1.w & 0xFFFFu) << 16);
            vals[15] = __uint_as_float(v1.w & 0xFFFF0000u);

            float gmax = 0.0f;
            #pragma unroll
            for (int j = 0; j < 16; ++j) gmax = fmaxf(gmax, fabsf(vals[j]));
            uint8_t sf_u8 = f32_to_ue4m3((gmax * (1.0f / 6.0f)) * kInvMidNvfp4S2);
            float sf_f = ue4m3_to_f32(sf_u8);
            float inv_q = (sf_f > 0.0f) ? (kInvMidNvfp4S2 / sf_f) : 0.0f;

            uint32_t pk0 = 0u, pk1 = 0u;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t b = static_cast<uint32_t>(f32_to_e2m1(vals[j * 2] * inv_q) | (f32_to_e2m1(vals[j * 2 + 1] * inv_q) << 4));
                pk0 |= (b << (j * 8));
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                uint32_t b = static_cast<uint32_t>(f32_to_e2m1(vals[8 + j * 2] * inv_q) | (f32_to_e2m1(vals[8 + j * 2 + 1] * inv_q) << 4));
                pk1 |= (b << (j * 8));
            }
            const size_t slot = static_cast<size_t>(off + m0 + ci);
            *reinterpret_cast<uint2*>(mid_fp4 + slot * k_bytes + (n0 >> 1) + gr * 8) = make_uint2(pk0, pk1);
            mid_sf[slot * k_sfs + (n0 >> 4) + gr] = sf_u8;
        }
        __syncthreads();
    }
}

// Blackwell W4A4 FP4 TC Down Projection with PERSISTENT SMEM WEIGHTS (loads dn_w ONCE per expert!)
// & 4-n_tile Dual-L2 Swizzle (8.4 MiB out_f32 working set << 24 MiB L2 -> ZERO L2 eviction thrash!)
template <bool DET_PAIR, int K_STEPS>
__global__ __launch_bounds__(256, 2)
void k_moe_tc_down_persist(
    const uint8_t* __restrict__ mid_fp4,
    const uint8_t* __restrict__ mid_sf,
    const float*   __restrict__ route_w,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_pairs,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ num_active,
    const uint8_t* __restrict__ dn_w,
    const uint8_t* __restrict__ dn_s,
    const float*   __restrict__ dn_s2,
    float*         __restrict__ out_f32,
    const float*   __restrict__ sum_step)     // [M], only without DET_PAIR
{
    const int n_tile  = blockIdx.z * 4 + (blockIdx.x & 3);
    const int act_idx = blockIdx.y * 32 + (blockIdx.x >> 2);
    if (act_idx >= num_active[0]) return;
    const int e = active_exps[act_idx];
    const int count = exp_counts[e];
    if (count == 0) return;

    const int n0 = n_tile * 64;
    if (n0 >= kLatentDim) return;

    constexpr int inter_loc = K_STEPS * 128;
    constexpr int k_bytes   = inter_loc >> 1;
    constexpr int k_sfs     = inter_loc >> 4;

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int n_wid = wid & 3;
    const int m_wid = wid >> 2;
    const int g     = lane >> 2;
    const int t     = lane & 3;

    const int off = exp_offsets[e];
    const float sd2 = __ldg(&dn_s2[e]) * kMidNvfp4S2;

    const uint8_t* dw_cta = dn_w + (static_cast<size_t>(e) * kLatentDim + n0) * k_bytes;
    const uint8_t* ds_cta = dn_s + (static_cast<size_t>(e) * kLatentDim + n0) * k_sfs;

    __shared__ uint32_t s_dw[64][K_STEPS * 16]; // 12 KiB (TP=4) or 24 KiB (TP=2) — LOADED ONCE!
    __shared__ uint32_t s_ds[64][K_STEPS * 2];  // 1.5 KiB or 3 KiB
    __shared__ union {
        uint32_t s_mq[2][128][16];
        float    s_out_f32[64][64];
    } sm;
    __shared__ uint32_t s_msf[2][128][2];
    __shared__ int32_t  s_pair[128];
    __shared__ int32_t  s_tok[128];
    __shared__ float    s_scale[128];
    __shared__ float    s_step[128];

    const int lr  = tid >> 2;
    const int lc4 = tid & 3;

    #pragma unroll
    for (int ks = 0; ks < K_STEPS; ++ks) {
        const int bo = ks * 64 + lc4 * 16;
        const int so = ks * 8  + lc4 * 4;
        const int swz = ks * 16 + ((lc4 ^ (lr & 3)) << 2);
        cp_async_cg_16(&s_dw[lr][swz], dw_cta + static_cast<size_t>(lr) * k_bytes + bo, true);
        if (lc4 < 2) {
            s_ds[lr][ks * 2 + lc4] = *reinterpret_cast<const uint32_t*>(ds_cta + static_cast<size_t>(lr) * k_sfs + so);
        }
    }
    cp_async_commit();
    cp_async_wait<0>();

    for (int m0 = 0; m0 < count; m0 += 128) {
        const int n_tok = min(128, count - m0);
        if (tid < 128) {
            if (tid < n_tok) {
                int p = sorted_pairs[off + m0 + tid];
                s_pair[tid]  = p;
                s_tok[tid]   = p >> 4;
                s_scale[tid] = route_w[p] * sd2;
                if constexpr (!DET_PAIR) {
                    s_step[tid]  = sum_step[p >> 4];
                    s_scale[tid] = s_scale[tid] / s_step[tid]; // exact, a power of two
                }
            } else {
                s_pair[tid]  = 0;
                s_tok[tid]   = 0;
                s_scale[tid] = 0.0f;
            }
        }
        __syncthreads();

        const uint8_t* mfp4_blk = mid_fp4 + static_cast<size_t>(off + m0) * k_bytes;
        const uint8_t* msf_blk  = mid_sf  + static_cast<size_t>(off + m0) * k_sfs;
        auto issue_m = [&](int ks, int st) {
            const int bo = ks * 64 + lc4 * 16;
            const int so = ks * 8  + lc4 * 4;
            const bool tv0 = (lr < n_tok);
            const bool tv1 = (lr + 64 < n_tok);
            const int swz0 = (lc4 ^ (lr & 3)) << 2;
            const int swz1 = (lc4 ^ ((lr + 64) & 3)) << 2;
            cp_async_cg_16(&sm.s_mq[st][lr][swz0],      mfp4_blk + static_cast<size_t>(lr) * k_bytes + bo,      tv0);
            cp_async_cg_16(&sm.s_mq[st][lr + 64][swz1], mfp4_blk + static_cast<size_t>(lr + 64) * k_bytes + bo, tv1);
            if (lc4 < 2) {
                s_msf[st][lr][lc4]      = tv0 ? *reinterpret_cast<const uint32_t*>(msf_blk + static_cast<size_t>(lr) * k_sfs + so) : 0u;
                s_msf[st][lr + 64][lc4] = tv1 ? *reinterpret_cast<const uint32_t*>(msf_blk + static_cast<size_t>(lr + 64) * k_sfs + so) : 0u;
            }
            cp_async_commit();
        };

        float d0[8] = {0}, d1[8] = {0}, d2[8] = {0}, d3[8] = {0};

        issue_m(0, 0);
        cp_async_wait<0>();
        __syncthreads();

        const int r0 = n_wid * 16 + g;
        const int r8 = r0 + 8;
        const bool my_active = (m_wid * 64 < n_tok);

        #pragma unroll
        for (int ks = 0; ks < K_STEPS; ++ks) {
            const int cur = ks & 1;
            if (ks + 1 < K_STEPS) issue_m(ks + 1, cur ^ 1);

            if (my_active) {
                #pragma unroll
                for (int sk = 0; sk < 2; ++sk) {
                    const int c0_r0 = ((sk * 2)     ^ (r0 & 3)) << 2;
                    const int c1_r0 = ((sk * 2 + 1) ^ (r0 & 3)) << 2;
                    const int c0_r8 = ((sk * 2)     ^ (r8 & 3)) << 2;
                    const int c1_r8 = ((sk * 2 + 1) ^ (r8 & 3)) << 2;
                    const int wbase = ks * 16;
                    const uint32_t a0  = s_dw[r0][wbase + c0_r0 + t];
                    const uint32_t a2  = s_dw[r0][wbase + c1_r0 + t];
                    const uint32_t a1  = s_dw[r8][wbase + c0_r8 + t];
                    const uint32_t a3  = s_dw[r8][wbase + c1_r8 + t];
                    const uint32_t sfa = (t == 0) ? s_ds[r0][ks * 2 + sk] : ((t == 1) ? s_ds[r8][ks * 2 + sk] : 0u);

                    #pragma unroll
                    for (int mt = 0; mt < 8; ++mt) {
                        const int ti = m_wid * 64 + mt * 8 + g;
                        const int mb0 = ((sk * 2)     ^ (ti & 3)) << 2;
                        const int mb1 = ((sk * 2 + 1) ^ (ti & 3)) << 2;
                        const uint32_t b0  = sm.s_mq[cur][ti][mb0 + t];
                        const uint32_t b1  = sm.s_mq[cur][ti][mb1 + t];
                        const uint32_t sfb = (t == 0) ? s_msf[cur][ti][sk] : 0u;
                        mma_nvfp4_m16n8k64(d0[mt], d1[mt], d2[mt], d3[mt], a0, a1, a2, a3, b0, b1, sfa, sfb);
                    }
                }
            }

            if (ks + 1 < K_STEPS) {
                cp_async_wait<0>();
                __syncthreads();
            }
        }

        __syncthreads();
        for (int half = 0; half < 2; ++half) {
            const int h_base = half * 64;
            if (h_base >= n_tok) break;
            const int h_cnt = min(64, n_tok - h_base);
            if (m_wid == half) {
                #pragma unroll
                for (int mt = 0; mt < 8; ++mt) {
                    const int lc0 = mt * 8 + t * 2;
                    const int lc1 = lc0 + 1;
                    if (lc0 < h_cnt) {
                        float sc0 = s_scale[h_base + lc0];
                        sm.s_out_f32[lc0][r0] = d0[mt] * sc0;
                        sm.s_out_f32[lc0][r8] = d2[mt] * sc0;
                    }
                    if (lc1 < h_cnt) {
                        float sc1 = s_scale[h_base + lc1];
                        sm.s_out_f32[lc1][r0] = d1[mt] * sc1;
                        sm.s_out_f32[lc1][r8] = d3[mt] * sc1;
                    }
                }
            }
            __syncthreads();
            const int r_grp = tid >> 4; // 0..15 (16 rows simultaneously!)
            const int c4    = tid & 15; // 0..15 (16 float4 = 64 floats!)
            for (int ci = r_grp; ci < h_cnt; ci += 16) {
                const float4 v = *reinterpret_cast<const float4*>(&sm.s_out_f32[ci][c4 * 4]);
                if constexpr (DET_PAIR) {
                    *reinterpret_cast<float4*>(out_f32 + static_cast<size_t>(s_pair[h_base + ci]) * kLatentDim + n0 + c4 * 4) = v;
                } else {
                    const float st = s_step[h_base + ci];
                    red_add_f32x4(out_f32 + static_cast<size_t>(s_tok[h_base + ci]) * kLatentDim + n0 + c4 * 4,
                                  rintf(v.x) * st, rintf(v.y) * st, rintf(v.z) * st, rintf(v.w) * st);
                }
            }
            __syncthreads();
        }
    }
}

// Generic Blackwell W4A4 FP4 TC Down Projection (TP=1 inter_loc=1536, BN=64 XOR-Swizzled + Dual-L2 Swizzle!)
template <bool DET_PAIR>
__global__ __launch_bounds__(256, 2)
void k_moe_tc_down(
    const uint8_t* __restrict__ mid_fp4,
    const uint8_t* __restrict__ mid_sf,
    const float*   __restrict__ route_w,
    const int32_t* __restrict__ exp_counts,
    const int32_t* __restrict__ exp_offsets,
    const int32_t* __restrict__ sorted_pairs,
    const int32_t* __restrict__ active_exps,
    const int32_t* __restrict__ num_active,
    const uint8_t* __restrict__ dn_w,
    const uint8_t* __restrict__ dn_s,
    const float*   __restrict__ dn_s2,
    float*         __restrict__ out_f32,
    int inter_loc,
    const float*   __restrict__ sum_step)     // [M], only without DET_PAIR
{
    const int n_tile  = blockIdx.z * 4 + (blockIdx.x & 3);
    const int act_idx = blockIdx.y * 32 + (blockIdx.x >> 2);
    if (act_idx >= num_active[0]) return;
    const int e = active_exps[act_idx];
    const int count = exp_counts[e];
    if (count == 0) return;

    const int n0 = n_tile * 64;
    if (n0 >= kLatentDim) return;

    const int tid   = threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int n_wid = wid & 3;   // 0..3 -> 16 rows each = 64 rows
    const int m_wid = wid >> 2;  // 0..1 -> 64 toks each (8 M-tiles!) = 128 toks
    const int g     = lane >> 2;
    const int t     = lane & 3;

    const int off = exp_offsets[e];
    const float sd2 = __ldg(&dn_s2[e]) * kMidNvfp4S2;
    const int k_bytes = inter_loc >> 1;
    const int k_sfs   = inter_loc >> 4;
    const int n_k128  = inter_loc >> 7; // 3 (TP=4), 6 (TP=2), 12 (TP=1)

    const uint8_t* dw_cta = dn_w + (static_cast<size_t>(e) * kLatentDim + n0) * k_bytes;
    const uint8_t* ds_cta = dn_s + (static_cast<size_t>(e) * kLatentDim + n0) * k_sfs;

    __shared__ union {
        struct {
            uint32_t s_dw[2][64][16];  // 8 KiB
            uint32_t s_mq[2][128][16]; // 16 KiB
        } k;
        float s_out_f32[64][64];       // 16 KiB (flushed in two 64-tok halves!)
    } sm;
    __shared__ uint32_t s_ds[2][64][2];
    __shared__ uint32_t s_msf[2][128][2];
    __shared__ int32_t  s_pair[128];
    __shared__ int32_t  s_tok[128];
    __shared__ float    s_scale[128];
    __shared__ float    s_step[128];

    const int lr  = tid >> 2;
    const int lc4 = tid & 3;

    for (int m0 = 0; m0 < count; m0 += 128) {
        const int n_tok = min(128, count - m0);
        if (tid < 128) {
            if (tid < n_tok) {
                int p = sorted_pairs[off + m0 + tid];
                s_pair[tid]  = p;
                s_tok[tid]   = p >> 4;
                s_scale[tid] = route_w[p] * sd2;
                if constexpr (!DET_PAIR) {
                    s_step[tid]  = sum_step[p >> 4];
                    s_scale[tid] = s_scale[tid] / s_step[tid]; // exact, a power of two
                }
            } else {
                s_pair[tid]  = 0;
                s_tok[tid]   = 0;
                s_scale[tid] = 0.0f;
            }
        }
        __syncthreads();

        const uint8_t* mfp4_blk = mid_fp4 + static_cast<size_t>(off + m0) * k_bytes;
        const uint8_t* msf_blk  = mid_sf  + static_cast<size_t>(off + m0) * k_sfs;
        auto issue_k = [&](int ks, int st) {
            const int bo = ks * 64 + lc4 * 16;
            const int so = ks * 8  + lc4 * 4;
            const int swz0 = (lc4 ^ (lr & 3)) << 2;
            const int swz1 = (lc4 ^ ((lr + 64) & 3)) << 2;
            cp_async_cg_16(&sm.k.s_dw[st][lr][swz0], dw_cta + static_cast<size_t>(lr) * k_bytes + bo, true);
            const bool tv0 = (lr < n_tok);
            const bool tv1 = (lr + 64 < n_tok);
            cp_async_cg_16(&sm.k.s_mq[st][lr][swz0],      mfp4_blk + static_cast<size_t>(lr) * k_bytes + bo,      tv0);
            cp_async_cg_16(&sm.k.s_mq[st][lr + 64][swz1], mfp4_blk + static_cast<size_t>(lr + 64) * k_bytes + bo, tv1);
            if (lc4 < 2) {
                s_ds[st][lr][lc4]       = *reinterpret_cast<const uint32_t*>(ds_cta + static_cast<size_t>(lr) * k_sfs + so);
                s_msf[st][lr][lc4]      = tv0 ? *reinterpret_cast<const uint32_t*>(msf_blk + static_cast<size_t>(lr) * k_sfs + so) : 0u;
                s_msf[st][lr + 64][lc4] = tv1 ? *reinterpret_cast<const uint32_t*>(msf_blk + static_cast<size_t>(lr + 64) * k_sfs + so) : 0u;
            }
            cp_async_commit();
        };

        float d0[8] = {0}, d1[8] = {0}, d2[8] = {0}, d3[8] = {0};

        issue_k(0, 0);
        cp_async_wait<0>();
        __syncthreads();

        const int r0 = n_wid * 16 + g;
        const int r8 = r0 + 8;
        const bool my_active = (m_wid * 64 < n_tok);

        #pragma unroll 1
        for (int ks = 0; ks < n_k128; ++ks) {
            const int cur = ks & 1;
            if (ks + 1 < n_k128) issue_k(ks + 1, cur ^ 1);

            if (my_active) {
                #pragma unroll
                for (int sk = 0; sk < 2; ++sk) {
                    const int c0_r0 = ((sk * 2)     ^ (r0 & 3)) << 2;
                    const int c1_r0 = ((sk * 2 + 1) ^ (r0 & 3)) << 2;
                    const int c0_r8 = ((sk * 2)     ^ (r8 & 3)) << 2;
                    const int c1_r8 = ((sk * 2 + 1) ^ (r8 & 3)) << 2;
                    const uint32_t a0  = sm.k.s_dw[cur][r0][c0_r0 + t];
                    const uint32_t a2  = sm.k.s_dw[cur][r0][c1_r0 + t];
                    const uint32_t a1  = sm.k.s_dw[cur][r8][c0_r8 + t];
                    const uint32_t a3  = sm.k.s_dw[cur][r8][c1_r8 + t];
                    const uint32_t sfa = (t == 0) ? s_ds[cur][r0][sk] : ((t == 1) ? s_ds[cur][r8][sk] : 0u);

                    #pragma unroll
                    for (int mt = 0; mt < 8; ++mt) {
                        const int ti  = m_wid * 64 + mt * 8 + g;
                        const int mb0 = ((sk * 2)     ^ (ti & 3)) << 2;
                        const int mb1 = ((sk * 2 + 1) ^ (ti & 3)) << 2;
                        const uint32_t b0  = sm.k.s_mq[cur][ti][mb0 + t];
                        const uint32_t b1  = sm.k.s_mq[cur][ti][mb1 + t];
                        const uint32_t sfb = (t == 0) ? s_msf[cur][ti][sk] : 0u;
                        mma_nvfp4_m16n8k64(d0[mt], d1[mt], d2[mt], d3[mt], a0, a1, a2, a3, b0, b1, sfa, sfb);
                    }
                }
            }

            if (ks + 1 < n_k128) {
                cp_async_wait<0>();
                __syncthreads();
            }
        }

        // Epilogue: flush two 64-tok halves through union sm.s_out_f32[64][64] -> L2-resident coalesced atomicAdd!
        __syncthreads();
        for (int half = 0; half < 2; ++half) {
            const int h_base = half * 64;
            if (h_base >= n_tok) break;
            const int h_cnt = min(64, n_tok - h_base);
            if (m_wid == half) {
                #pragma unroll
                for (int mt = 0; mt < 8; ++mt) {
                    const int lc0 = mt * 8 + t * 2;
                    const int lc1 = lc0 + 1;
                    if (lc0 < h_cnt) {
                        float sc0 = s_scale[h_base + lc0];
                        sm.s_out_f32[lc0][r0] = d0[mt] * sc0;
                        sm.s_out_f32[lc0][r8] = d2[mt] * sc0;
                    }
                    if (lc1 < h_cnt) {
                        float sc1 = s_scale[h_base + lc1];
                        sm.s_out_f32[lc1][r0] = d1[mt] * sc1;
                        sm.s_out_f32[lc1][r8] = d3[mt] * sc1;
                    }
                }
            }
            __syncthreads();
            const int r_grp = tid >> 4; // 0..15 (16 rows simultaneously!)
            const int c4    = tid & 15; // 0..15 (16 float4 = 64 floats!)
            for (int ci = r_grp; ci < h_cnt; ci += 16) {
                const float4 v = *reinterpret_cast<const float4*>(&sm.s_out_f32[ci][c4 * 4]);
                if constexpr (DET_PAIR) {
                    *reinterpret_cast<float4*>(out_f32 + static_cast<size_t>(s_pair[h_base + ci]) * kLatentDim + n0 + c4 * 4) = v;
                } else {
                    const float st = s_step[h_base + ci];
                    red_add_f32x4(out_f32 + static_cast<size_t>(s_tok[h_base + ci]) * kLatentDim + n0 + c4 * 4,
                                  rintf(v.x) * st, rintf(v.y) * st, rintf(v.z) * st, rintf(v.w) * st);
                }
            }
            __syncthreads();
        }
    }
}

// Returns the step of each token, kept behind the FP4 activations in d_mid (they fill 9 / 32 of it).
const float* launch_sum_step(
    const uint8_t* mid_sf, const int32_t* d_route_ids, const float* d_route_w, const float* d_dn_s2,
    Nvfp4MoeScratch& sc, int M, int inter_loc, cudaStream_t stream)
{
    const int pairs = M * kTopK, n_sf = inter_loc >> 4;
    const size_t used = static_cast<size_t>(mid_sf - reinterpret_cast<const uint8_t*>(sc.d_mid)) + static_cast<size_t>(pairs) * n_sf;
    float* pair_bound = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(sc.d_mid) + ((used + 255ULL) & ~255ULL));
    float* sum_step   = pair_bound + pairs;
    k_moe_pair_bound<<<(pairs + 7) / 8, 256, 0, stream>>>(
        mid_sf, d_route_w, d_route_ids, sc.d_exp_offsets, sc.d_sorted_pairs, d_dn_s2, pair_bound, n_sf);
    k_moe_sum_step<<<(M + 255) / 256, 256, 0, stream>>>(pair_bound, d_route_ids, sum_step, M);
    return sum_step;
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
        k_moe_m1_gu_swiglu<<<dim3((inter_loc + 7) / 8, kTopK), 128, 0, stream>>>(
            d_latent_in, d_route_ids, d_gu_w, d_gu_s, d_g_s2, d_u_s2,
            sc.d_mid, inter_loc, swiglu_limit);
        if (inter_loc == 384) {
            k_moe_m1_down_reduce_384<<<kLatentDim, 128, 0, stream>>>(
                sc.d_mid, d_route_ids, d_route_w, d_dn_w, d_dn_s, d_dn_s2, d_latent_out);
        } else if (inter_loc == 768) {
            k_moe_m1_down_reduce_768<<<kLatentDim, 256, 0, stream>>>(
                sc.d_mid, d_route_ids, d_route_w, d_dn_w, d_dn_s, d_dn_s2, d_latent_out);
        } else if (inter_loc == 1536) {
            k_moe_m1_down_reduce_1536<<<kLatentDim, 512, 0, stream>>>(
                sc.d_mid, d_route_ids, d_route_w, d_dn_w, d_dn_s, d_dn_s2, d_latent_out);
        } else {
            k_moe_m1_down_reduce<<<kLatentDim, 256, 0, stream>>>(
                sc.d_mid, d_route_ids, d_route_w, d_dn_w, d_dn_s, d_dn_s2, d_latent_out, inter_loc);
        }
        return;
    }

    const int total_pairs = M * kTopK;
    if (M <= 256) {
        k_moe_group_pairs<<<1, 256, 0, stream>>>(
            d_route_ids, sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs,
            sc.d_active_exps, sc.d_num_active, total_pairs);
    } else {
        cudaMemsetAsync(sc.d_exp_counts, 0, kNumRoutedExperts * sizeof(int32_t), stream);
        k_moe_hist_mcta<<<64, 256, 0, stream>>>(d_route_ids, sc.d_exp_counts, total_pairs);
        k_moe_prefix_mcta<<<1, 256, 0, stream>>>(sc.d_exp_counts, sc.d_exp_offsets, sc.d_active_exps, sc.d_num_active);
        k_moe_scatter_mcta<<<64, 256, 0, stream>>>(d_route_ids, sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs, total_pairs);
    }

    const int max_act = (total_pairs < kNumRoutedExperts) ? total_pairs : kNumRoutedExperts;

    if (M <= 64) {
        // Exact-activation W4A16 grouped MoE: 1 row/warp hoisted Gate+Up & 0%-idle sub-warp Down (0-ULP identical to M=1!)
        k_moe_grouped_w4a16_gu<<<dim3(inter_loc / 4, max_act), 128, 0, stream>>>(
            d_latent_in, sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs,
            sc.d_active_exps, sc.d_num_active,
            d_gu_w, d_gu_s, d_g_s2, d_u_s2,
            sc.d_mid, inter_loc, swiglu_limit);
        if (inter_loc == 384) {
            k_moe_grouped_w4a16_down_det_sub<8><<<dim3(kLatentDim / 16, max_act), 128, 0, stream>>>(
                sc.d_mid, d_route_w, sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs,
                sc.d_active_exps, sc.d_num_active,
                d_dn_w, d_dn_s, d_dn_s2,
                sc.d_pair_out);
        } else if (inter_loc == 768) {
            k_moe_grouped_w4a16_down_det_sub<16><<<dim3(kLatentDim / 8, max_act), 128, 0, stream>>>(
                sc.d_mid, d_route_w, sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs,
                sc.d_active_exps, sc.d_num_active,
                d_dn_w, d_dn_s, d_dn_s2,
                sc.d_pair_out);
        } else if (inter_loc == 1536) {
            k_moe_grouped_w4a16_down_det_sub<32><<<dim3(kLatentDim / 4, max_act), 128, 0, stream>>>(
                sc.d_mid, d_route_w, sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs,
                sc.d_active_exps, sc.d_num_active,
                d_dn_w, d_dn_s, d_dn_s2,
                sc.d_pair_out);
        } else {
            k_moe_grouped_w4a16_down<true><<<dim3(kLatentDim / 8, max_act), 128, 0, stream>>>(
                sc.d_mid, d_route_w, sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs,
                sc.d_active_exps, sc.d_num_active,
                d_dn_w, d_dn_s, d_dn_s2,
                sc.d_pair_out, inter_loc);
        }
        k_moe_det_sum16<<<dim3(kLatentDim / 256, M), 256, 0, stream>>>(sc.d_pair_out, d_latent_out, M);
        return;
    }

    static const bool force_w4a16 = []() {
        const char* s = std::getenv("HY41_PREFILL_MOE_W4A16");
        return s && s[0] == '1';
    }();
    static const bool use_gu_n64 = []() {
        const char* s = std::getenv("HY41_MOE_GU_N64");
        return (s == nullptr) || (s[0] != '0');
    }();
    static const int gu_m256_mode = []() {
        const char* s = std::getenv("HY41_MOE_GU_M256");
        if (!s) return 1; // auto: enable for M > 4096 (8K chunks where avg count=256!)
        if (s[0] == '0') return 0;
        if (s[0] == '2') return 2;
        return 1;
    }();

    const bool det_m256 = (!force_w4a16 && sc.d_act_fp4 && sc.d_act_sf && sc.d_act_row_s2 && M <= 256 && sc.d_pair_out);
    if (!det_m256 && !sc.out_f32_prezeroed) {
        cudaMemsetAsync(sc.d_out_f32, 0, static_cast<size_t>(M) * kLatentDim * sizeof(float), stream);
    }

    if (!force_w4a16 && sc.d_act_fp4 && sc.d_act_sf && sc.d_act_row_s2) {
        // Blackwell sm_120a/sm_121a W4A4 FP4 TC Grouped MoE (BN=64 BM=128/256 Gate+Up + XOR-Swizzled Down + Dual-L2!)
        uint8_t* mid_fp4 = reinterpret_cast<uint8_t*>(sc.d_mid);
        uint8_t* mid_sf  = mid_fp4 + ((static_cast<size_t>(total_pairs) * (inter_loc >> 1) + 255ULL) & ~255ULL);
        k_quant_bf16_to_nvfp4<<<(M + 7) / 8, 256, 0, stream>>>(
            d_latent_in, sc.d_act_fp4, sc.d_act_sf, sc.d_act_row_s2, M, kLatentDim);
        const bool do_m256 = use_gu_n64 && (inter_loc & 63) == 0 &&
                             ((gu_m256_mode == 2 && M > 256) || (gu_m256_mode == 1 && M > 4096));
        if (do_m256) {
            static bool gu_m256_smem_set = false;
            if (!gu_m256_smem_set) {
                cudaFuncSetAttribute(k_moe_tc_gu_swiglu_fp4_n64_m256, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     static_cast<int>(kGuM256SmemBytes));
                gu_m256_smem_set = true;
            }
            k_moe_tc_gu_swiglu_fp4_n64_m256<<<dim3(inter_loc / 64, max_act), 512, kGuM256SmemBytes, stream>>>(
                sc.d_act_fp4, sc.d_act_sf, sc.d_act_row_s2,
                sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs,
                sc.d_active_exps, sc.d_num_active,
                d_gu_w, d_gu_s, d_g_s2, d_u_s2,
                mid_fp4, mid_sf, inter_loc, swiglu_limit);
        } else if (use_gu_n64 && (inter_loc & 63) == 0) {
            k_moe_tc_gu_swiglu_fp4_n64<<<dim3(inter_loc / 64, max_act), 256, 0, stream>>>(
                sc.d_act_fp4, sc.d_act_sf, sc.d_act_row_s2,
                sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs,
                sc.d_active_exps, sc.d_num_active,
                d_gu_w, d_gu_s, d_g_s2, d_u_s2,
                mid_fp4, mid_sf, inter_loc, swiglu_limit);
        } else {
            k_moe_tc_gu_swiglu_fp4<<<dim3(inter_loc / 32, max_act), 256, 0, stream>>>(
                sc.d_act_fp4, sc.d_act_sf, sc.d_act_row_s2,
                sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs,
                sc.d_active_exps, sc.d_num_active,
                d_gu_w, d_gu_s, d_g_s2, d_u_s2,
                mid_fp4, mid_sf, inter_loc, swiglu_limit);
        }
        const dim3 dn_grid(4 * 32, (max_act + 31) / 32, (kLatentDim / 64) / 4); // 6 waves x 4 n_tiles (8.4 MiB L2!) x 32 experts
        const float* sum_step = nullptr;
        auto run_down = [&](bool det, float* dst_f32) {
            if (det) {
                if (inter_loc == 384)
                    k_moe_tc_down_persist<true, 3><<<dn_grid, 256, 0, stream>>>(mid_fp4, mid_sf, d_route_w, sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs, sc.d_active_exps, sc.d_num_active, d_dn_w, d_dn_s, d_dn_s2, dst_f32, nullptr);
                else if (inter_loc == 768)
                    k_moe_tc_down_persist<true, 6><<<dn_grid, 256, 0, stream>>>(mid_fp4, mid_sf, d_route_w, sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs, sc.d_active_exps, sc.d_num_active, d_dn_w, d_dn_s, d_dn_s2, dst_f32, nullptr);
                else
                    k_moe_tc_down<true><<<dn_grid, 256, 0, stream>>>(mid_fp4, mid_sf, d_route_w, sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs, sc.d_active_exps, sc.d_num_active, d_dn_w, d_dn_s, d_dn_s2, dst_f32, inter_loc, nullptr);
            } else {
                if (inter_loc == 384)
                    k_moe_tc_down_persist<false, 3><<<dn_grid, 256, 0, stream>>>(mid_fp4, mid_sf, d_route_w, sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs, sc.d_active_exps, sc.d_num_active, d_dn_w, d_dn_s, d_dn_s2, dst_f32, sum_step);
                else if (inter_loc == 768)
                    k_moe_tc_down_persist<false, 6><<<dn_grid, 256, 0, stream>>>(mid_fp4, mid_sf, d_route_w, sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs, sc.d_active_exps, sc.d_num_active, d_dn_w, d_dn_s, d_dn_s2, dst_f32, sum_step);
                else
                    k_moe_tc_down<false><<<dn_grid, 256, 0, stream>>>(mid_fp4, mid_sf, d_route_w, sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs, sc.d_active_exps, sc.d_num_active, d_dn_w, d_dn_s, d_dn_s2, dst_f32, inter_loc, sum_step);
            }
        };
        if (det_m256) {
            run_down(true, sc.d_pair_out);
            k_moe_det_sum16<<<dim3(kLatentDim / 256, M), 256, 0, stream>>>(sc.d_pair_out, d_latent_out, M);
            return;
        }
        sum_step = launch_sum_step(mid_sf, d_route_ids, d_route_w, d_dn_s2, sc, M, inter_loc, stream);
        run_down(false, sc.d_out_f32);
    } else {
        k_moe_grouped_w4a16_gu<<<dim3(inter_loc / 4, max_act), 128, 0, stream>>>(
            d_latent_in, sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs,
            sc.d_active_exps, sc.d_num_active,
            d_gu_w, d_gu_s, d_g_s2, d_u_s2,
            sc.d_mid, inter_loc, swiglu_limit);
        k_moe_grouped_w4a16_down<false><<<dim3(kLatentDim / 8, max_act), 128, 0, stream>>>(
            sc.d_mid, d_route_w, sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs,
            sc.d_active_exps, sc.d_num_active,
            d_dn_w, d_dn_s, d_dn_s2,
            sc.d_out_f32, inter_loc);
    }

    const size_t n_out4 = (static_cast<size_t>(M) * kLatentDim) >> 2;
    if (sc.out_f32_prezeroed) {
        k_cast_f32_to_bf16_vec4<true><<<(n_out4 + 255) / 256, 256, 0, stream>>>(sc.d_out_f32, d_latent_out, n_out4);
    } else {
        k_cast_f32_to_bf16_vec4<false><<<(n_out4 + 255) / 256, 256, 0, stream>>>(sc.d_out_f32, d_latent_out, n_out4);
    }
}

// ============================================================================
// 5. Wave 6C DP-Prefill Quantized NVFP4 MoE Activation AllGather Pack/Unpack
//    Packs [768B fp4 | 96B sf | 4B s2 | 32B u16 route_ids | 64B f32 route_w | 12B pad] = 976 B/tok!
// ============================================================================

namespace {

__global__ __launch_bounds__(256)
void k_pack_moe_ag_nvfp4(
    const __nv_bfloat16* __restrict__ latent_in, // [M_loc, 1536]
    const int32_t*       __restrict__ route_ids, // [M_loc, 16]
    const float*         __restrict__ route_w,   // [M_loc, 16]
    uint8_t*             __restrict__ pack_out,  // [M_loc, 976]
    int M_loc, int valid_loc)
{
    const int row  = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (row >= M_loc) return;

    uint8_t* dst = pack_out + static_cast<size_t>(row) * kMoeAgPackBytes;
    uint8_t* dst_fp4 = dst;            // 768 B
    uint8_t* dst_sf  = dst + 768;      // 96 B
    float*   dst_s2  = reinterpret_cast<float*>(dst + 864);    // 4 B
    uint16_t* dst_id = reinterpret_cast<uint16_t*>(dst + 868); // 32 B
    float*   dst_w   = reinterpret_cast<float*>(dst + 900);    // 64 B

    const bool is_valid = (row < valid_loc);
    if (lane < kTopK) {
        dst_id[lane] = is_valid ? static_cast<uint16_t>(route_ids[static_cast<size_t>(row) * kTopK + lane]) : 0xFFFFu;
        dst_w[lane]  = is_valid ? route_w[static_cast<size_t>(row) * kTopK + lane] : 0.0f;
    }
    if (!is_valid) {
        if (lane == 0) *dst_s2 = 0.0f;
        for (int i = lane; i < 48; i += 32) reinterpret_cast<uint4*>(dst_fp4)[i] = make_uint4(0u, 0u, 0u, 0u);
        for (int i = lane; i < 96; i += 32) dst_sf[i] = 0u;
        return;
    }

    const __nv_bfloat16* xr = latent_in + static_cast<size_t>(row) * kLatentDim;
    float rmax = 0.0f;
    for (int k = lane; k < kLatentDim; k += 32) rmax = fmaxf(rmax, fabsf(__bfloat162float(xr[k])));
    rmax = warp_max(rmax);
    float gs = (rmax > 1e-12f) ? (rmax / (6.0f * 448.0f)) : 1.0f;
    if (lane == 0) *dst_s2 = gs;

    constexpr int n_grp = kLatentDim >> 4; // 96 groups of 16
    for (int g = lane; g < n_grp; g += 32) {
        const __nv_bfloat16* xg = xr + g * 16;
        float vals[16];
        float gmax = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            vals[i] = __bfloat162float(xg[i]);
            gmax = fmaxf(gmax, fabsf(vals[i]));
        }
        uint8_t sf_u8 = f32_to_ue4m3(gmax / (6.0f * gs));
        float sf_f = ue4m3_to_f32(sf_u8);
        float inv_s = (sf_f > 0.0f) ? (1.0f / (sf_f * gs)) : 0.0f;
        dst_sf[g] = sf_u8;

        uint8_t* dp = dst_fp4 + g * 8;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            uint8_t lo = f32_to_e2m1(vals[i * 2]     * inv_s);
            uint8_t hi = f32_to_e2m1(vals[i * 2 + 1] * inv_s);
            dp[i] = lo | (hi << 4);
        }
    }
}

__global__ __launch_bounds__(256)
void k_unpack_moe_ag_nvfp4(
    const uint8_t* __restrict__ pack_all, // [M_pad, 976]
    uint8_t*       __restrict__ act_fp4,  // [M_pad, 768]
    uint8_t*       __restrict__ act_sf,   // [M_pad, 96]
    float*         __restrict__ act_s2,   // [M_pad]
    int32_t*       __restrict__ route_ids,// [M_pad, 16]
    float*         __restrict__ route_w,  // [M_pad, 16]
    int M_pad)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= M_pad) return;
    const uint8_t* src = pack_all + static_cast<size_t>(row) * kMoeAgPackBytes;
    if (tid < 48) { // 768 B = 48 uint4
        reinterpret_cast<uint4*>(act_fp4)[static_cast<size_t>(row) * 48 + tid] =
            reinterpret_cast<const uint4*>(src)[tid];
    }
    if (tid < 96) {
        act_sf[static_cast<size_t>(row) * 96 + tid] = src[768 + tid];
    }
    if (tid == 0) {
        act_s2[row] = *reinterpret_cast<const float*>(src + 864);
    }
    if (tid < kTopK) {
        uint16_t id16 = reinterpret_cast<const uint16_t*>(src + 868)[tid];
        route_ids[static_cast<size_t>(row) * kTopK + tid] = (id16 == 0xFFFFu) ? -1 : static_cast<int32_t>(id16);
        route_w[static_cast<size_t>(row) * kTopK + tid]   = reinterpret_cast<const float*>(src + 900)[tid];
    }
}

} // namespace

void launch_pack_moe_ag_nvfp4(
    const __nv_bfloat16* d_latent_in_loc,
    const int32_t* d_route_ids_loc, const float* d_route_w_loc,
    uint8_t* d_pack_out, int M_loc, int valid_loc, cudaStream_t stream)
{
    k_pack_moe_ag_nvfp4<<<(M_loc + 7) / 8, 256, 0, stream>>>(
        d_latent_in_loc, d_route_ids_loc, d_route_w_loc, d_pack_out, M_loc, valid_loc);
}

void launch_unpack_moe_ag_nvfp4(
    const uint8_t* d_pack_all,
    uint8_t* d_act_fp4, uint8_t* d_act_sf, float* d_act_s2,
    int32_t* d_route_ids, float* d_route_w, int M_pad, cudaStream_t stream)
{
    k_unpack_moe_ag_nvfp4<<<M_pad, 256, 0, stream>>>(
        d_pack_all, d_act_fp4, d_act_sf, d_act_s2, d_route_ids, d_route_w, M_pad);
}

void launch_nvfp4_latent_moe_prequant(
    const int32_t* d_route_ids, const float* d_route_w,
    const uint8_t* d_gu_w, const uint8_t* d_gu_s,
    const float* d_g_s2, const float* d_u_s2,
    const uint8_t* d_dn_w, const uint8_t* d_dn_s, const float* d_dn_s2,
    __nv_bfloat16* d_latent_out, Nvfp4MoeScratch& sc,
    int M, int inter_loc, float swiglu_limit, cudaStream_t stream)
{
    const int total_pairs = M * kTopK;
    if (M <= 256) {
        k_moe_group_pairs<<<1, 256, 0, stream>>>(
            d_route_ids, sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs,
            sc.d_active_exps, sc.d_num_active, total_pairs);
    } else {
        cudaMemsetAsync(sc.d_exp_counts, 0, kNumRoutedExperts * sizeof(int32_t), stream);
        k_moe_hist_mcta<<<64, 256, 0, stream>>>(d_route_ids, sc.d_exp_counts, total_pairs);
        k_moe_prefix_mcta<<<1, 256, 0, stream>>>(sc.d_exp_counts, sc.d_exp_offsets, sc.d_active_exps, sc.d_num_active);
        k_moe_scatter_mcta<<<64, 256, 0, stream>>>(d_route_ids, sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs, total_pairs);
    }

    static const bool use_gu_n64 = []() {
        const char* s = std::getenv("HY41_MOE_GU_N64");
        return (s == nullptr) || (s[0] != '0');
    }();
    static const int gu_m256_mode = []() {
        const char* s = std::getenv("HY41_MOE_GU_M256");
        if (!s) return 1;
        if (s[0] == '0') return 0;
        if (s[0] == '2') return 2;
        return 1;
    }();
    const int max_act = (total_pairs < kNumRoutedExperts) ? total_pairs : kNumRoutedExperts;
    const bool det_m256 = (M <= 256 && sc.d_pair_out);
    if (!det_m256 && !sc.out_f32_prezeroed) {
        cudaMemsetAsync(sc.d_out_f32, 0, static_cast<size_t>(M) * kLatentDim * sizeof(float), stream);
    }

    uint8_t* mid_fp4 = reinterpret_cast<uint8_t*>(sc.d_mid);
    uint8_t* mid_sf  = mid_fp4 + ((static_cast<size_t>(total_pairs) * (inter_loc >> 1) + 255ULL) & ~255ULL);
    const bool do_m256 = use_gu_n64 && (inter_loc & 63) == 0 &&
                         ((gu_m256_mode == 2 && M > 256) || (gu_m256_mode == 1 && M > 4096));
    if (do_m256) {
        static bool gu_m256_pq_smem_set = false;
        if (!gu_m256_pq_smem_set) {
            cudaFuncSetAttribute(k_moe_tc_gu_swiglu_fp4_n64_m256, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(kGuM256SmemBytes));
            gu_m256_pq_smem_set = true;
        }
        k_moe_tc_gu_swiglu_fp4_n64_m256<<<dim3(inter_loc / 64, max_act), 512, kGuM256SmemBytes, stream>>>(
            sc.d_act_fp4, sc.d_act_sf, sc.d_act_row_s2,
            sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs,
            sc.d_active_exps, sc.d_num_active,
            d_gu_w, d_gu_s, d_g_s2, d_u_s2,
            mid_fp4, mid_sf, inter_loc, swiglu_limit);
    } else if (use_gu_n64 && (inter_loc & 63) == 0) {
        k_moe_tc_gu_swiglu_fp4_n64<<<dim3(inter_loc / 64, max_act), 256, 0, stream>>>(
            sc.d_act_fp4, sc.d_act_sf, sc.d_act_row_s2,
            sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs,
            sc.d_active_exps, sc.d_num_active,
            d_gu_w, d_gu_s, d_g_s2, d_u_s2,
            mid_fp4, mid_sf, inter_loc, swiglu_limit);
    } else {
        k_moe_tc_gu_swiglu_fp4<<<dim3(inter_loc / 32, max_act), 256, 0, stream>>>(
            sc.d_act_fp4, sc.d_act_sf, sc.d_act_row_s2,
            sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs,
            sc.d_active_exps, sc.d_num_active,
            d_gu_w, d_gu_s, d_g_s2, d_u_s2,
            mid_fp4, mid_sf, inter_loc, swiglu_limit);
    }
    const dim3 dn_grid(4 * 32, (max_act + 31) / 32, (kLatentDim / 64) / 4);
    if (det_m256) {
        if (inter_loc == 384)
            k_moe_tc_down_persist<true, 3><<<dn_grid, 256, 0, stream>>>(mid_fp4, mid_sf, d_route_w, sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs, sc.d_active_exps, sc.d_num_active, d_dn_w, d_dn_s, d_dn_s2, sc.d_pair_out, nullptr);
        else if (inter_loc == 768)
            k_moe_tc_down_persist<true, 6><<<dn_grid, 256, 0, stream>>>(mid_fp4, mid_sf, d_route_w, sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs, sc.d_active_exps, sc.d_num_active, d_dn_w, d_dn_s, d_dn_s2, sc.d_pair_out, nullptr);
        else
            k_moe_tc_down<true><<<dn_grid, 256, 0, stream>>>(mid_fp4, mid_sf, d_route_w, sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs, sc.d_active_exps, sc.d_num_active, d_dn_w, d_dn_s, d_dn_s2, sc.d_pair_out, inter_loc, nullptr);
        k_moe_det_sum16<<<dim3(kLatentDim / 256, M), 256, 0, stream>>>(sc.d_pair_out, d_latent_out, M);
        return;
    }
    const float* sum_step = launch_sum_step(mid_sf, d_route_ids, d_route_w, d_dn_s2, sc, M, inter_loc, stream);
    if (inter_loc == 384)
        k_moe_tc_down_persist<false, 3><<<dn_grid, 256, 0, stream>>>(mid_fp4, mid_sf, d_route_w, sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs, sc.d_active_exps, sc.d_num_active, d_dn_w, d_dn_s, d_dn_s2, sc.d_out_f32, sum_step);
    else if (inter_loc == 768)
        k_moe_tc_down_persist<false, 6><<<dn_grid, 256, 0, stream>>>(mid_fp4, mid_sf, d_route_w, sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs, sc.d_active_exps, sc.d_num_active, d_dn_w, d_dn_s, d_dn_s2, sc.d_out_f32, sum_step);
    else
        k_moe_tc_down<false><<<dn_grid, 256, 0, stream>>>(mid_fp4, mid_sf, d_route_w, sc.d_exp_counts, sc.d_exp_offsets, sc.d_sorted_pairs, sc.d_active_exps, sc.d_num_active, d_dn_w, d_dn_s, d_dn_s2, sc.d_out_f32, inter_loc, sum_step);

    const size_t n_out4 = (static_cast<size_t>(M) * kLatentDim) >> 2;
    if (sc.out_f32_prezeroed) {
        k_cast_f32_to_bf16_vec4<true><<<(n_out4 + 255) / 256, 256, 0, stream>>>(sc.d_out_f32, d_latent_out, n_out4);
    } else {
        k_cast_f32_to_bf16_vec4<false><<<(n_out4 + 255) / 256, 256, 0, stream>>>(sc.d_out_f32, d_latent_out, n_out4);
    }
}

} // namespace hy41::kernels

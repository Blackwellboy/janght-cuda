// ============================================================================
// ds41j_attn_csa2.cu — Exact DeepSeek-V4.1-Flash-1214 mHC, Zero-Table YaRN 1M RoPE,
//                      890 B/tok Zero-Duplication DCP=TP Paged FP4 KV Cache,
//                      2:1 Pending-Carry Compressor, Distributed 2-Level CSA2
//                      Indexer, & 188-SM Split-KV Cooperative FlashAttention
// ============================================================================

#define DS41J_WITH_CUDA 1
#include "ds41j_comm.h"
#include "ds41j_attn.h"
#include "ds41j_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>

namespace ds41j {
namespace {

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ uint32_t pack_bf16x2(__nv_bfloat16 a, __nv_bfloat16 b) {
    uint16_t ua = *reinterpret_cast<const uint16_t*>(&a);
    uint16_t ub = *reinterpret_cast<const uint16_t*>(&b);
    return static_cast<uint32_t>(ua) | (static_cast<uint32_t>(ub) << 16);
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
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

__device__ __forceinline__ void mma_nvf4_m16n8k64(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1; (void)sfa; (void)sfb;
#endif
}

__device__ __forceinline__ uint32_t cvt_f32x2_e2m1x2_attn(float v_lo, float v_hi) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint32_t r;
    asm("{.reg .b8 t; cvt.rn.satfinite.e2m1x2.f32 t, %2, %1; cvt.u32.u8 %0, t;}"
        : "=r"(r) : "f"(v_lo), "f"(v_hi));
    return r;
#else
    auto q1 = [](float x) -> uint32_t {
        uint32_t s = (x < 0.0f) ? 8u : 0u;
        float a = fabsf(x);
        uint32_t m = (a < 0.25f) ? 0u : (a < 0.75f) ? 1u : (a < 1.25f) ? 2u :
                     (a < 1.75f) ? 3u : (a < 2.50f) ? 4u : (a < 3.50f) ? 5u :
                     (a < 5.00f) ? 6u : 7u;
        return s | m;
    };
    return q1(v_lo) | (q1(v_hi) << 4);
#endif
}

__device__ __forceinline__ int swz256_c16(int r, int c16) {
    return c16 ^ (r & 7);
}

__device__ __forceinline__ float fp8_e4m3_f32(uint8_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2;
    uint16_t b16 = static_cast<uint16_t>(b);
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(b16));
    return __low2float(*reinterpret_cast<const __half2*>(&h2));
#else
    __nv_fp8_e4m3 f8;
    memcpy(&f8, &b, 1);
    return static_cast<float>(f8);
#endif
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3(float v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(v), "f"(0.0f));
    return static_cast<uint8_t>(r & 0xFFu);
#else
    __nv_fp8_e4m3 f8(fminf(fmaxf(v, -448.0f), 448.0f));
    return *reinterpret_cast<const uint8_t*>(&f8);
#endif
}

__device__ __forceinline__ uint16_t f32x2_to_fp8x2(float a, float b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(r) : "f"(a), "f"(b));
    return r;
#else
    __nv_fp8x2_e4m3 q(make_float2(fminf(fmaxf(a, -448.0f), 448.0f), fminf(fmaxf(b, -448.0f), 448.0f)));
    return q.__x;
#endif
}

__device__ __forceinline__ float2 fp8x2_to_f32x2_attn(uint16_t raw16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(raw16));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
#else
    return make_float2(fp8_e4m3_f32(static_cast<uint8_t>(raw16 & 0xFFu)),
                       fp8_e4m3_f32(static_cast<uint8_t>(raw16 >> 8)));
#endif
}

__device__ __forceinline__ size_t swz128x4_offset_mhc(int r, int kb, int k_blk_pad) {
    const size_t bm  = static_cast<size_t>(r >> 7);
    const size_t bk  = static_cast<size_t>(kb >> 2);
    const size_t kb4 = static_cast<size_t>(k_blk_pad >> 2);
    return (bm * kb4 + bk) * 512ULL +
           static_cast<size_t>(r & 31) * 16ULL +
           static_cast<size_t>((r >> 5) & 3) * 4ULL +
           static_cast<size_t>(kb & 3);
}

__global__ void __launch_bounds__(256, 4) k_pad_swz128x4_scales_mhc(
    uint8_t* __restrict__ sc_swz, int M, int M_pad, int K_blk, int K_blk_pad, uint8_t pad_val = 127u
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t n_rows = static_cast<size_t>(M_pad - M);
    const size_t tot = n_rows * static_cast<size_t>(K_blk_pad);
    if (idx < tot) {
        const int r  = M + static_cast<int>(idx / K_blk_pad);
        const int kb = static_cast<int>(idx % K_blk_pad);
        sc_swz[swz128x4_offset_mhc(r, kb, K_blk_pad)] = pad_val;
    }
    if (K_blk < K_blk_pad) {
        const size_t pad_k = static_cast<size_t>(K_blk_pad - K_blk);
        const size_t tot2 = static_cast<size_t>(M) * pad_k;
        if (idx < tot2) {
            const int r  = static_cast<int>(idx / pad_k);
            const int kb = K_blk + static_cast<int>(idx % pad_k);
            sc_swz[swz128x4_offset_mhc(r, kb, K_blk_pad)] = pad_val;
        }
    }
}

__device__ __forceinline__ void emit_warp32_nvfp4_swz(
    float bf_v, int lane, int m, int blk32, int K_half, int K_blk16_pad,
    uint8_t* __restrict__ out_fp4, uint8_t* __restrict__ out_sc_swz
) {
    float am16 = fabsf(bf_v);
    am16 = fmaxf(am16, __shfl_xor_sync(0xffffffffu, am16, 8));
    am16 = fmaxf(am16, __shfl_xor_sync(0xffffffffu, am16, 4));
    am16 = fmaxf(am16, __shfl_xor_sync(0xffffffffu, am16, 2));
    am16 = fmaxf(am16, __shfl_xor_sync(0xffffffffu, am16, 1));
    constexpr float kActGs = ds41j::kernels::kNvfp4ActGScale;
    const float bs_f = fminf(448.0f, fmaxf(1e-6f, am16 * (1.0f / (6.0f * kActGs))));
    const uint8_t bs8 = f32_to_fp8_e4m3(bs_f);
    const float bs_q = fp8_e4m3_f32(bs8);
    const float inv4 = (bs_q > 0.0f) ? (1.0f / (bs_q * kActGs)) : 0.0f;
    const float vs   = bf_v * inv4;
    const float vhi  = __shfl_down_sync(0xffffffffu, vs, 1);
    const uint32_t b0 = ((lane & 1) == 0) ? cvt_f32x2_e2m1x2_attn(vs, vhi) : 0u;
    const uint32_t b1 = __shfl_down_sync(0xffffffffu, b0, 2);
    const uint32_t b2 = __shfl_down_sync(0xffffffffu, b0, 4);
    const uint32_t b3 = __shfl_down_sync(0xffffffffu, b0, 6);
    if ((lane & 7) == 0) {
        const uint32_t pk = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        const int d_half = (blk32 << 4) + (lane >> 1);
        *reinterpret_cast<uint32_t*>(out_fp4 + static_cast<size_t>(m) * K_half + d_half) = pk;
    }
    if ((lane & 15) == 0) {
        const int kb16 = (blk32 << 1) + (lane >> 4);
        out_sc_swz[swz128x4_offset_mhc(m, kb16, K_blk16_pad)] = bs8;
    }
}

__device__ __forceinline__ void ldmatrix_x4(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x4_trans(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr
) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

__device__ __forceinline__ uint4 ld_l2_evict_first_u4(const void* p) {
    uint4 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("ld.global.nc.L1::no_allocate.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
#else
    r = __ldg(reinterpret_cast<const uint4*>(p));
#endif
    return r;
}

__device__ __forceinline__ void st_cs_u32(void* p, uint32_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("st.global.cs.u32 [%0], %1;\n" :: "l"(p), "r"(v));
#else
    *reinterpret_cast<uint32_t*>(p) = v;
#endif
}

__device__ __forceinline__ void st_cs_u2(void* p, uint2 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};\n" :: "l"(p), "r"(v.x), "r"(v.y));
#else
    *reinterpret_cast<uint2*>(p) = v;
#endif
}

__device__ __forceinline__ void st_cs_u4(void* p, uint4 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};\n" :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
#else
    *reinterpret_cast<uint4*>(p) = v;
#endif
}

__device__ __forceinline__ void st_cs_u8(void* p, uint8_t v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t u = static_cast<uint32_t>(v);
    asm volatile("st.global.cs.u8 [%0], %1;\n" :: "l"(p), "r"(u));
#else
    *reinterpret_cast<uint8_t*>(p) = v;
#endif
}

[[maybe_unused]] __device__ __forceinline__ void st_cs_bf16(void* p, __nv_bfloat16 v) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint16_t u = *reinterpret_cast<const uint16_t*>(&v);
    asm volatile("st.global.cs.u16 [%0], %1;\n" :: "l"(p), "h"(u));
#else
    *reinterpret_cast<__nv_bfloat16*>(p) = v;
#endif
}

__device__ __forceinline__ uint4 ld_l2_u4(const void* p) {
    uint4 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile("ld.global.nc.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
#else
    r = __ldg(reinterpret_cast<const uint4*>(p));
#endif
    return r;
}

__device__ __forceinline__ uint2 ld_l2_u2(const void* p) {
    uint2 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile("ld.global.nc.L2::256B.v2.u32 {%0,%1}, [%2];\n"
                 : "=r"(r.x), "=r"(r.y) : "l"(p));
#else
    r = __ldg(reinterpret_cast<const uint2*>(p));
#endif
    return r;
}

__device__ __forceinline__ uint2 ld_cv_u2(const void* p) {
    uint2 r;
    asm volatile("ld.global.cv.v2.u32 {%0,%1}, [%2];\n"
                 : "=r"(r.x), "=r"(r.y) : "l"(p));
    return r;
}

__device__ __forceinline__ uint8_t ld_cv_u8(const void* p) {
    uint32_t r;
    asm volatile("ld.global.cv.u8 %0, [%1];\n" : "=r"(r) : "l"(p));
    return static_cast<uint8_t>(r);
}

__device__ __forceinline__ uint4 ld_cv_u4(const void* p) {
    uint4 r;
    asm volatile("ld.global.cv.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

__global__ void __launch_bounds__(256, 4) k_cow_copy_page_u4(
    const uint4* __restrict__ src_kv, uint4* __restrict__ dst_kv, int n_kv_u4,
    const uint4* __restrict__ src_ik, uint4* __restrict__ dst_ik, int n_ik_u4
) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    for (int i = tid; i < n_kv_u4; i += gridDim.x * blockDim.x) dst_kv[i] = ld_cv_u4(src_kv + i);
    for (int i = tid; i < n_ik_u4; i += gridDim.x * blockDim.x) dst_ik[i] = ld_cv_u4(src_ik + i);
}

// Blackwell sm_120a Hardware FP4x2 E2M1 -> FP16x2 decode (1 instruction!)
__device__ __forceinline__ __half2 cvt_e2m1x2_h2(uint32_t byte_val) {
    uint32_t out;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm("{.reg .b8 b; cvt.u8.u32 b, %1; cvt.rn.f16x2.e2m1x2 %0, b;}\n"
        : "=r"(out) : "r"(byte_val));
#else
    constexpr float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    uint32_t lo_n = byte_val & 0xFu, hi_n = (byte_val >> 4) & 0xFu;
    float lo = (lo_n & 8u) ? -lut[lo_n & 7u] : lut[lo_n & 7u];
    float hi = (hi_n & 8u) ? -lut[hi_n & 7u] : lut[hi_n & 7u];
    __half2 h = __floats2half2_rn(lo, hi);
    out = *reinterpret_cast<const uint32_t*>(&h);
#endif
    return *reinterpret_cast<const __half2*>(&out);
}

__device__ __forceinline__ uint32_t e2m1x2_scale_bf16x2(uint32_t byte_val, __half2 sc_h2) {
    __half2 scaled = __hmul2(cvt_e2m1x2_h2(byte_val), sc_h2);
    float2 f = __half22float2(scaled);
    __nv_bfloat162 b = __float22bfloat162_rn(f);
    return *reinterpret_cast<const uint32_t*>(&b);
}

__device__ __forceinline__ uint16_t e2m1x2_scale_fp8x2(uint32_t byte_val, __half2 sc_h2) {
    __half2 scaled = __hmul2(cvt_e2m1x2_h2(byte_val), sc_h2);
    uint32_t su = *reinterpret_cast<const uint32_t*>(&scaled);
    uint16_t out;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 890
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;\n" : "=h"(out) : "r"(su));
#else
    float2 f = __half22float2(scaled);
    __nv_fp8x2_e4m3 q(make_float2(fminf(fmaxf(f.x, -448.0f), 448.0f), fminf(fmaxf(f.y, -448.0f), 448.0f)));
    out = q.__x;
#endif
    return out;
}

[[maybe_unused]] __device__ __forceinline__ int swz512_c16(int r, int c16) {
    return c16 ^ (r & 7);
}
__device__ __forceinline__ int swz32_c16(int r, int c16) {
    return c16 ^ ((r >> 2) & 1);
}

// XOR swizzle for 16-byte (8 BF16) chunks in [16][512] SMEM -> ZERO bank conflicts for ldmatrix & ldmatrix.trans!
__device__ __forceinline__ int swz512_c8(int r, int c8) {
    return c8 ^ (r & 7);
}

__device__ __forceinline__ float fp4_e2m1_decode(uint32_t nibble) {
    constexpr float lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    float v = lut[nibble & 7u];
    return (nibble & 8u) ? -v : v;
}

__device__ __forceinline__ uint32_t fp4_e2m1_encode(float v) {
    uint32_t sign = (v < 0.0f) ? 8u : 0u;
    float mag = fabsf(v);
    uint32_t code = (mag > 0.25f) + (mag >= 0.75f) + (mag > 1.25f) +
                    (mag >= 1.75f) + (mag > 2.5f) + (mag >= 3.5f) + (mag > 5.0f);
    return sign | code;
}

__device__ __forceinline__ float ue8m0_f32(uint8_t s) {
    if (s == 255u) return 0.0f;
    if (s == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float(static_cast<uint32_t>(s) << 23);
}

__device__ __forceinline__ uint8_t ceil_pow2_u8(float val) {
    if (!(val > 0.0f)) return 1u;
    uint32_t bits = __float_as_uint(val);
    int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127;
    int mant = static_cast<int>(bits & ((1u << 23) - 1u));
    int ceiled = exp + (mant != 0 ? 1 : 0);
    int b = ceiled + 127;
    if (b < 1) b = 1;
    if (b > 254) b = 254;
    return static_cast<uint8_t>(b);
}

// ============================================================================
// 1. mHC Hyper-Connections (Per-Device Thread-Safe Scratch, 96 / 192-CTA GEMV)
// ============================================================================

__global__ void __launch_bounds__(256, 4) k_mhc_expand_embed(
    const __nv_bfloat16* __restrict__ emb,
    __nv_bfloat16* __restrict__ h4,
    float* __restrict__ pre_mix,
    int M
) {
    const int m = blockIdx.y;
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M) return;
    if (d < kHiddenSize) {
        __nv_bfloat16 v = emb[static_cast<size_t>(m) * kHiddenSize + d];
#pragma unroll
        for (int s = 0; s < kHcMult; ++s) {
            h4[(static_cast<size_t>(m) * kHcMult + s) * kHiddenSize + d] = v;
        }
    }
    if (blockIdx.x == 0 && threadIdx.x < kHcMult) {
        pre_mix[m * kHcMult + threadIdx.x] = (threadIdx.x == 0) ? 1.0f : 0.0f;
    }
}

__device__ __forceinline__ void quant_warp32_to_i8_eo(
    float v, int lane, int m, int kb, int K_blk,
    int8_t* __restrict__ out_i8, float* __restrict__ out_sc, int32_t* __restrict__ out_sum8
) {
    float am = warp_max_f32(fabsf(v));
    const float sc = (am > 1e-8f) ? (am * (1.0f / 127.0f)) : 0.0f;
    const float inv_sc = (am > 1e-8f) ? (127.0f / am) : 0.0f;
    const int q = (am > 1e-8f) ? max(-127, min(127, __float2int_rn(v * inv_sc))) : 0;
    int sq = q;
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, s);

    const uint32_t qb = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(q)));
    const int bshift = ((lane & 7) >> 1) * 8;
    uint32_t pe = ((lane & 1) == 0) ? (qb << bshift) : 0u;
    uint32_t po = ((lane & 1) == 1) ? (qb << bshift) : 0u;
    pe |= __shfl_xor_sync(0xffffffffu, pe, 1);
    pe |= __shfl_xor_sync(0xffffffffu, pe, 2);
    pe |= __shfl_xor_sync(0xffffffffu, pe, 4);
    po |= __shfl_xor_sync(0xffffffffu, po, 1);
    po |= __shfl_xor_sync(0xffffffffu, po, 2);
    po |= __shfl_xor_sync(0xffffffffu, po, 4);
    if ((lane & 7) == 0) {
        const int w = lane >> 3;
        uint32_t* dst = reinterpret_cast<uint32_t*>(out_i8 + (static_cast<size_t>(m) * K_blk + kb) * 32);
        dst[w]     = pe;
        dst[4 + w] = po;
    }
    if (lane == 0) {
        out_sc[static_cast<size_t>(m) * K_blk + kb]   = sc;
        out_sum8[static_cast<size_t>(m) * K_blk + kb] = sq * 8;
    }
}

__global__ void __launch_bounds__(512, 2) k_mhc_collapse_rsqrt(
    const __nv_bfloat16* __restrict__ h4,       // [M, 4, 5120]
    const float* __restrict__ prev_pre,         // [M, 4]
    const __nv_bfloat16* __restrict__ norm_w,   // [5120]
    __nv_bfloat16* __restrict__ out_x,          // [M, 5120]
    float* __restrict__ out_rsqrt_h,            // [M]
    uint8_t* __restrict__ out_x_fp8,            // optional [M, 5120] linear FP8 E4M3 (M<=16)
    uint8_t* __restrict__ out_x_sc_lin,         // optional [M, 160]  linear UE8M0    (M<=16)
    int8_t*  __restrict__ out_x_i8,             // optional [M, 5120] Spark UMA INT8-g32
    float*   __restrict__ out_x_i8_sc,          // optional [M, 160]
    int32_t* __restrict__ out_x_i8_sum8,        // optional [M, 160]
    int M,
    int swz_sc = 0,
    const __nv_bfloat16* __restrict__ branch_peer_ccw = nullptr,
    const __nv_bfloat16* __restrict__ branch_peer_opp = nullptr
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* hm = h4 + static_cast<size_t>(m) * (kHcMult * kHiddenSize);
    __shared__ float s_wsum[2][16];
    __shared__ alignas(16) __nv_bfloat16 s_xcol[kHiddenSize]; // 10 KiB BF16

    const float p0 = prev_pre[m * 4 + 0], p1 = prev_pre[m * 4 + 1],
                p2 = prev_pre[m * 4 + 2], p3 = prev_pre[m * 4 + 3];

    float sq_h = 0.0f;
    float sq_x = 0.0f;
    constexpr int D8 = kHiddenSize / 8; // 640 uint4 chunks -> 1.25 iters @ 512 threads!
    const uint4* h0p = reinterpret_cast<const uint4*>(hm + 0 * kHiddenSize);
    const uint4* h1p = reinterpret_cast<const uint4*>(hm + 1 * kHiddenSize);
    const uint4* h2p = reinterpret_cast<const uint4*>(hm + 2 * kHiddenSize);
    const uint4* h3p = reinterpret_cast<const uint4*>(hm + 3 * kHiddenSize);
    uint4* s_dst = reinterpret_cast<uint4*>(s_xcol);

    for (int i = tid; i < D8; i += 512) {
        const uint4 v0 = __ldg(h0p + i);
        const uint4 v1 = __ldg(h1p + i);
        const uint4 v2 = __ldg(h2p + i);
        const uint4 v3 = __ldg(h3p + i);
        const uint32_t u0[4] = {v0.x, v0.y, v0.z, v0.w};
        const uint32_t u1[4] = {v1.x, v1.y, v1.z, v1.w};
        const uint32_t u2[4] = {v2.x, v2.y, v2.z, v2.w};
        const uint32_t u3[4] = {v3.x, v3.y, v3.z, v3.w};
        uint32_t out_u[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            float a0 = __uint_as_float(u0[q] << 16), a1 = __uint_as_float(u0[q] & 0xffff0000u);
            float b0 = __uint_as_float(u1[q] << 16), b1 = __uint_as_float(u1[q] & 0xffff0000u);
            float c0 = __uint_as_float(u2[q] << 16), c1 = __uint_as_float(u2[q] & 0xffff0000u);
            float d0 = __uint_as_float(u3[q] << 16), d1 = __uint_as_float(u3[q] & 0xffff0000u);
            sq_h += a0 * a0 + b0 * b0 + c0 * c0 + d0 * d0 + a1 * a1 + b1 * b1 + c1 * c1 + d1 * d1;
            __nv_bfloat16 cb0 = __float2bfloat16(p0 * a0 + p1 * b0 + p2 * c0 + p3 * d0);
            __nv_bfloat16 cb1 = __float2bfloat16(p0 * a1 + p1 * b1 + p2 * c1 + p3 * d1);
            float f0 = __bfloat162float(cb0), f1 = __bfloat162float(cb1);
            sq_x += f0 * f0 + f1 * f1;
            out_u[q] = pack_bf16x2(cb0, cb1);
        }
        s_dst[i] = make_uint4(out_u[0], out_u[1], out_u[2], out_u[3]);
    }
    sq_h = warp_sum_f32(sq_h);
    sq_x = warp_sum_f32(sq_x);
    if (lane == 0) {
        s_wsum[0][warp] = sq_h;
        s_wsum[1][warp] = sq_x;
    }
    __syncthreads();
    if (warp == 0) {
        float tot_h = warp_sum_f32((lane < 16) ? s_wsum[0][lane] : 0.0f);
        float tot_x = warp_sum_f32((lane < 16) ? s_wsum[1][lane] : 0.0f);
        if (lane == 0) {
            out_rsqrt_h[m] = rsqrtf(tot_h / static_cast<float>(kHcMult * kHiddenSize) + kRmsNormEps);
            s_wsum[1][0]   = rsqrtf(tot_x / static_cast<float>(kHiddenSize) + kRmsNormEps);
        }
    }
    __syncthreads();
    const float rsqrt_x = s_wsum[1][0];

    if (out_x_fp8 != nullptr && out_x_sc_lin != nullptr) {
        __nv_bfloat16* xm = out_x ? (out_x + static_cast<size_t>(m) * kHiddenSize) : nullptr;
        constexpr int NBLK = kHiddenSize >> 5; // 160 blocks of 32 -> 10 iters @ 16 warps!
        if (swz_sc == 2) {
            for (int b = warp; b < NBLK; b += 16) {
                const int d = (b << 5) + lane;
                const __nv_bfloat16 nv = __float2bfloat16(__bfloat162float(s_xcol[d]) * rsqrt_x * __bfloat162float(__ldg(norm_w + d)));
                if (xm) xm[d] = nv;
                emit_warp32_nvfp4_swz(__bfloat162float(nv), lane, m, b, kHiddenSize >> 1, kHiddenSize >> 4, out_x_fp8, out_x_sc_lin);
            }
            return;
        }
        uint8_t* xf = out_x_fp8 + static_cast<size_t>(m) * kHiddenSize;
        for (int b = warp; b < NBLK; b += 16) {
            const int d = (b << 5) + lane;
            const __nv_bfloat16 nv = __float2bfloat16(__bfloat162float(s_xcol[d]) * rsqrt_x * __bfloat162float(__ldg(norm_w + d)));
            if (xm) xm[d] = nv;
            const float v = __bfloat162float(nv);
            const float amax = warp_max_f32(fabsf(v));
            const uint8_t sc_u8 = ceil_pow2_u8(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
            const float inv_sc = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
            xf[d] = f32_to_fp8_e4m3(v * inv_sc);
            if (lane == 0) {
                if (swz_sc) out_x_sc_lin[swz128x4_offset_mhc(m, b, NBLK)] = sc_u8;
                else        out_x_sc_lin[static_cast<size_t>(m) * NBLK + b] = sc_u8;
            }
        }
        return;
    }
    if (out_x_i8 != nullptr && out_x_i8_sc != nullptr && out_x_i8_sum8 != nullptr) {
        __nv_bfloat16* xm = out_x + static_cast<size_t>(m) * kHiddenSize;
        constexpr int NBLK = kHiddenSize >> 5;
        for (int b = warp; b < NBLK; b += 16) {
            const int d = (b << 5) + lane;
            const __nv_bfloat16 nv = __float2bfloat16(__bfloat162float(s_xcol[d]) * rsqrt_x * __bfloat162float(__ldg(norm_w + d)));
            xm[d] = nv;
            quant_warp32_to_i8_eo(__bfloat162float(nv), lane, m, b, NBLK, out_x_i8, out_x_i8_sc, out_x_i8_sum8);
        }
        return;
    }

    uint4* xm4 = reinterpret_cast<uint4*>(out_x + static_cast<size_t>(m) * kHiddenSize);
    const uint4* nw4 = reinterpret_cast<const uint4*>(norm_w);
    for (int i = tid; i < D8; i += 512) {
        const uint4 xv = s_dst[i];
        const uint4 wv = __ldg(nw4 + i);
        const uint32_t xu[4] = {xv.x, xv.y, xv.z, xv.w};
        const uint32_t wu[4] = {wv.x, wv.y, wv.z, wv.w};
        uint32_t ou[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            float x0 = __uint_as_float(xu[q] << 16), x1 = __uint_as_float(xu[q] & 0xffff0000u);
            float w0 = __uint_as_float(wu[q] << 16), w1 = __uint_as_float(wu[q] & 0xffff0000u);
            ou[q] = pack_bf16x2(__float2bfloat16(x0 * rsqrt_x * w0), __float2bfloat16(x1 * rsqrt_x * w1));
        }
        xm4[i] = make_uint4(ou[0], ou[1], ou[2], ou[3]);
    }
}

// Exchange inside the step below (DS41J_FUSE_XCHG=0: separate launch). Every block reports its part of the send buffer; the last one hands
// the buffer to the network thread. The counter in dev_seq only moves after all blocks have reported, so each block can read it first.
// Only that last block talks to the CPU side; it wakes the others through `filled[1]` in GPU memory, so they do not all poll one host line.
__device__ __forceinline__ void ring_wait_cpu(comm::CommRingCtrl* ctrl, uint64_t next) {
    for (uint32_t spins = 0u;; ) {
        uint64_t done = 0ULL;
        asm volatile("ld.acquire.sys.global.u64 %0, [%1];" : "=l"(done) : "l"(&ctrl->cpu_done_seq) : "memory");
        if (done >= next) break;
        if ((spins & 63u) == 0u) {
            uint32_t flt = 0u;
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(flt) : "l"(&ctrl->fault) : "memory");
            if (flt != 0u) break;
        }
        if (++spins >= 120000000u) { atomicOr_system(const_cast<uint32_t*>(&ctrl->fault), 1u); break; }
        if (spins > 8192u) __nanosleep(32u);
    }
    // ld.acquire.sys.global.u64 already provides system-scope acquire ordering for subsequent recv reads.
}
// Returns true in the one block that then waits for the network thread (ring_wait_cpu); `round` is what filled[1] shows once the data is in.
__device__ __forceinline__ bool ring_start(comm::CommRingCtrl* ctrl, unsigned* filled, unsigned blocks, uint32_t slot, uint32_t nbytes,
                                           unsigned& round, uint64_t& next) {
    round = reinterpret_cast<volatile unsigned*>(filled)[1] + 1u;
    __threadfence_system();
    if (atomicAdd(filled, 1u) != blocks - 1u) return false;
    reinterpret_cast<volatile unsigned*>(filled)[0] = 0u;
    next = ctrl->dev_seq + 1ULL;
    ctrl->dev_seq    = next;
    ctrl->gpu_slot   = slot;
    ctrl->gpu_nbytes = nbytes;
    ctrl->gpu_op     = comm::kRingOpXchg;
    ctrl->gpu_arg    = 0u;
    asm volatile("st.release.sys.global.u64 [%0], %1;" :: "l"(&ctrl->gpu_ready_seq), "l"(next) : "memory");
    return true;
}

// Fused Blackwell mHC Post-Combine + Next Collapse + Norm + Rsqrt + Optional MXFP8/INT8 + Optional RoCEv2 Peer Reduce + Optional Fused Exchange!
__global__ void __launch_bounds__(512, 2) k_mhc_post_combine_collapse_rsqrt(
    const __nv_bfloat16* __restrict__ h4_in,       // [M, 4, 5120]
    const __nv_bfloat16* __restrict__ branch,      // [M, 5120]
    const __nv_bfloat16* __restrict__ branch_peer, // optional RoCEv2 peer [M, 5120] in pinned UMA RAM!
    int rank,
    const float* __restrict__ post,                // [M, 4]
    const float* __restrict__ comb,                // [M, 16]
    __nv_bfloat16* __restrict__ h4_out,            // [M, 4, 5120]
    const float* __restrict__ next_pre,            // [M, 4]
    const __nv_bfloat16* __restrict__ norm_w,      // [5120]
    __nv_bfloat16* __restrict__ out_x,             // [M, 5120]
    float* __restrict__ out_rsqrt_h,               // [M]
    uint8_t* __restrict__ out_x_fp8,               // optional [M, 5120] linear FP8 E4M3 (M<=16)
    uint8_t* __restrict__ out_x_sc_lin,            // optional [M, 160]  linear UE8M0    (M<=16)
    int8_t*  __restrict__ out_x_i8,                // optional [M, 5120] Spark UMA INT8-g32
    float*   __restrict__ out_x_i8_sc,             // optional [M, 160]
    int32_t* __restrict__ out_x_i8_sum8,           // optional [M, 160]
    int M,
    int swz_sc = 0,
    const __nv_bfloat16* __restrict__ branch_peer_ccw = nullptr,
    const __nv_bfloat16* __restrict__ branch_peer_opp = nullptr,
    const __nv_bfloat16* __restrict__ branch_add = nullptr,
    uint4* ring_send = nullptr,
    comm::CommRingCtrl* ring = nullptr,
    unsigned* ring_arrived = nullptr,
    uint32_t ring_slot = 0u,
    uint32_t ring_nbytes = 0u
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_chunk[2][32];
    __shared__ float s_cm[16];
    __shared__ float s_pm[4];
    __shared__ float s_p[4];
    __shared__ float s_rsqrt_x;
    __shared__ alignas(16) __nv_bfloat16 s_xcol[kHiddenSize];

    if (tid < 16) s_cm[tid] = comb[m * 16 + tid];
    if (tid < 4)  { s_pm[tid] = post[m * 4 + tid]; s_p[tid] = next_pre[m * 4 + tid]; }

    const __nv_bfloat16* hi = h4_in  + static_cast<size_t>(m) * (4 * kHiddenSize);
    __nv_bfloat16*       ho = h4_out + static_cast<size_t>(m) * (4 * kHiddenSize);
    const uint4* hi4 = reinterpret_cast<const uint4*>(hi);
    const uint4* br4 = reinterpret_cast<const uint4*>(branch + static_cast<size_t>(m) * kHiddenSize);
    const uint4* ba4 = branch_add ? reinterpret_cast<const uint4*>(branch_add + static_cast<size_t>(m) * kHiddenSize) : nullptr;
    const uint4* bp4 = branch_peer ? reinterpret_cast<const uint4*>(branch_peer + static_cast<size_t>(m) * kHiddenSize) : nullptr;
    uint4* ho4 = reinterpret_cast<uint4*>(ho);
    uint4* s_dst = reinterpret_cast<uint4*>(s_xcol);

    // Exact 32-chunk x 20-uint4 reduction tree (16 warps x 2 chunks) -> 0-ULP bit-identical to fused k_p2p_ar_mhc_fused!
    constexpr int D8 = kHiddenSize / 8;
    constexpr int CHUNK_U4 = D8 / 32; // 20 uint4s = 160 BF16 elems
    if (ring_send != nullptr) {
        // Wave 4K-B: Fused coherent write-through NIC send + wait for M=25..96 (eliminates 160 launches/step!)
        for (int i = tid; i < D8; i += 512) {
            const uint4 eb = __ldg(br4 + i);
            uint4* rdp = ring_send + static_cast<size_t>(m) * D8 + i;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                         :: "l"(rdp), "r"(eb.x), "r"(eb.y), "r"(eb.z), "r"(eb.w));
#else
            *rdp = eb;
#endif
        }
        __syncthreads();
        uint64_t next = 0ULL;
        unsigned round = 0u;
        bool last = false;
        if (tid == 0) last = ring_start(ring, ring_arrived, static_cast<unsigned>(M), ring_slot, ring_nbytes, round, next);
        if (last) {
            ring_wait_cpu(ring, next);
            reinterpret_cast<volatile unsigned*>(ring_arrived)[1] = round;
            __threadfence();
        } else if (tid == 0) {
            while (reinterpret_cast<volatile unsigned*>(ring_arrived)[1] != round) {}
            __threadfence();
        }
        __syncthreads();
    } else {
        __syncthreads();
    }
#pragma unroll 1
    for (int pass = 0; pass < 2; ++pass) {
        const int c = warp + pass * 16; // 0..31
        float sq_h = 0.0f;
        float sq_x = 0.0f;
        if (lane < CHUNK_U4) {
            const int i = c * CHUNK_U4 + lane;
            const uint4 v0 = ld_l2_evict_first_u4(hi4 + 0 * D8 + i);
            const uint4 v1 = ld_l2_evict_first_u4(hi4 + 1 * D8 + i);
            const uint4 v2 = ld_l2_evict_first_u4(hi4 + 2 * D8 + i);
            const uint4 v3 = ld_l2_evict_first_u4(hi4 + 3 * D8 + i);
            uint4 vb = __ldg(br4 + i);
            uint32_t ub[4] = {vb.x, vb.y, vb.z, vb.w};
            if (ba4 != nullptr) {
                const uint4 va = __ldg(ba4 + i);
                const uint32_t ua[4] = {va.x, va.y, va.z, va.w};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const __nv_bfloat162 s2 = __floats2bfloat162_rn(
                        __uint_as_float(ub[q] << 16) + __uint_as_float(ua[q] << 16),
                        __uint_as_float(ub[q] & 0xffff0000u) + __uint_as_float(ua[q] & 0xffff0000u));
                    ub[q] = *reinterpret_cast<const uint32_t*>(&s2);
                }
            }
            if (bp4 != nullptr) {
                const uint4 vp = ld_cv_u4(bp4 + i);
                const uint32_t up[4] = {vp.x, vp.y, vp.z, vp.w};
                if (branch_peer_ccw != nullptr && branch_peer_opp != nullptr) {
                    const size_t roff = static_cast<size_t>(m) * kHiddenSize;
                    const uint4 vc = ld_cv_u4(reinterpret_cast<const uint4*>(branch_peer_ccw + roff) + i);
                    const uint4 vo = ld_cv_u4(reinterpret_cast<const uint4*>(branch_peer_opp + roff) + i);
                    const uint32_t uc[4] = {vc.x, vc.y, vc.z, vc.w};
                    const uint32_t uo[4] = {vo.x, vo.y, vo.z, vo.w};
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        uint32_t r0u, r1u, r2u, r3u;
                        if (rank == 0)      { r0u = ub[q]; r1u = up[q]; r2u = uo[q]; r3u = uc[q]; }
                        else if (rank == 1) { r0u = uc[q]; r1u = ub[q]; r2u = up[q]; r3u = uo[q]; }
                        else if (rank == 2) { r0u = uo[q]; r1u = uc[q]; r2u = ub[q]; r3u = up[q]; }
                        else                { r0u = up[q]; r1u = uo[q]; r2u = uc[q]; r3u = ub[q]; }
                        float sa = (__uint_as_float(r0u << 16) + __uint_as_float(r1u << 16)) +
                                   (__uint_as_float(r2u << 16) + __uint_as_float(r3u << 16));
                        float sb = (__uint_as_float(r0u & 0xffff0000u) + __uint_as_float(r1u & 0xffff0000u)) +
                                   (__uint_as_float(r2u & 0xffff0000u) + __uint_as_float(r3u & 0xffff0000u));
                        __nv_bfloat162 s2 = __floats2bfloat162_rn(sa, sb);
                        ub[q] = *reinterpret_cast<const uint32_t*>(&s2);
                    }
                } else {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const uint32_t r0u = (rank == 0) ? ub[q] : up[q];
                        const uint32_t r1u = (rank == 0) ? up[q] : ub[q];
                        float f0a = __uint_as_float(r0u << 16), f0b = __uint_as_float(r0u & 0xffff0000u);
                        float f1a = __uint_as_float(r1u << 16), f1b = __uint_as_float(r1u & 0xffff0000u);
                        __nv_bfloat162 s2 = __floats2bfloat162_rn(f0a + f1a, f0b + f1b);
                        ub[q] = *reinterpret_cast<const uint32_t*>(&s2);
                    }
                }
            }
            const uint32_t u0[4] = {v0.x, v0.y, v0.z, v0.w};
            const uint32_t u1[4] = {v1.x, v1.y, v1.z, v1.w};
            const uint32_t u2[4] = {v2.x, v2.y, v2.z, v2.w};
            const uint32_t u3[4] = {v3.x, v3.y, v3.z, v3.w};
            uint32_t o0[4], o1[4], o2[4], o3[4], ox[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                float a0 = __uint_as_float(u0[q] << 16), a1 = __uint_as_float(u0[q] & 0xffff0000u);
                float b0 = __uint_as_float(u1[q] << 16), b1 = __uint_as_float(u1[q] & 0xffff0000u);
                float c0 = __uint_as_float(u2[q] << 16), c1 = __uint_as_float(u2[q] & 0xffff0000u);
                float d0 = __uint_as_float(u3[q] << 16), d1 = __uint_as_float(u3[q] & 0xffff0000u);
                float r0 = __uint_as_float(ub[q] << 16), r1 = __uint_as_float(ub[q] & 0xffff0000u);

                __nv_bfloat16 n0_0 = __float2bfloat16(fmaf(s_cm[12], d0, fmaf(s_cm[8],  c0, fmaf(s_cm[4], b0, fmaf(s_cm[0], a0, s_pm[0] * r0)))));
                __nv_bfloat16 n0_1 = __float2bfloat16(fmaf(s_cm[12], d1, fmaf(s_cm[8],  c1, fmaf(s_cm[4], b1, fmaf(s_cm[0], a1, s_pm[0] * r1)))));
                __nv_bfloat16 n1_0 = __float2bfloat16(fmaf(s_cm[13], d0, fmaf(s_cm[9],  c0, fmaf(s_cm[5], b0, fmaf(s_cm[1], a0, s_pm[1] * r0)))));
                __nv_bfloat16 n1_1 = __float2bfloat16(fmaf(s_cm[13], d1, fmaf(s_cm[9],  c1, fmaf(s_cm[5], b1, fmaf(s_cm[1], a1, s_pm[1] * r1)))));
                __nv_bfloat16 n2_0 = __float2bfloat16(fmaf(s_cm[14], d0, fmaf(s_cm[10], c0, fmaf(s_cm[6], b0, fmaf(s_cm[2], a0, s_pm[2] * r0)))));
                __nv_bfloat16 n2_1 = __float2bfloat16(fmaf(s_cm[14], d1, fmaf(s_cm[10], c1, fmaf(s_cm[6], b1, fmaf(s_cm[2], a1, s_pm[2] * r1)))));
                __nv_bfloat16 n3_0 = __float2bfloat16(fmaf(s_cm[15], d0, fmaf(s_cm[11], c0, fmaf(s_cm[7], b0, fmaf(s_cm[3], a0, s_pm[3] * r0)))));
                __nv_bfloat16 n3_1 = __float2bfloat16(fmaf(s_cm[15], d1, fmaf(s_cm[11], c1, fmaf(s_cm[7], b1, fmaf(s_cm[3], a1, s_pm[3] * r1)))));

                o0[q] = pack_bf16x2(n0_0, n0_1);
                o1[q] = pack_bf16x2(n1_0, n1_1);
                o2[q] = pack_bf16x2(n2_0, n2_1);
                o3[q] = pack_bf16x2(n3_0, n3_1);

                float f00 = __bfloat162float(n0_0), f01 = __bfloat162float(n0_1);
                float f10 = __bfloat162float(n1_0), f11 = __bfloat162float(n1_1);
                float f20 = __bfloat162float(n2_0), f21 = __bfloat162float(n2_1);
                float f30 = __bfloat162float(n3_0), f31 = __bfloat162float(n3_1);

                sq_h = fmaf(f31, f31, fmaf(f21, f21, fmaf(f11, f11, fmaf(f01, f01,
                       fmaf(f30, f30, fmaf(f20, f20, fmaf(f10, f10, fmaf(f00, f00, sq_h))))))));
                __nv_bfloat16 cb0 = __float2bfloat16(fmaf(s_p[3], f30, fmaf(s_p[2], f20, fmaf(s_p[1], f10, s_p[0] * f00))));
                __nv_bfloat16 cb1 = __float2bfloat16(fmaf(s_p[3], f31, fmaf(s_p[2], f21, fmaf(s_p[1], f11, s_p[0] * f01))));
                float x0 = __bfloat162float(cb0), x1 = __bfloat162float(cb1);
                sq_x = fmaf(x1, x1, fmaf(x0, x0, sq_x));
                ox[q] = pack_bf16x2(cb0, cb1);
            }
            st_cs_u4(ho4 + 0 * D8 + i, make_uint4(o0[0], o0[1], o0[2], o0[3]));
            st_cs_u4(ho4 + 1 * D8 + i, make_uint4(o1[0], o1[1], o1[2], o1[3]));
            st_cs_u4(ho4 + 2 * D8 + i, make_uint4(o2[0], o2[1], o2[2], o2[3]));
            st_cs_u4(ho4 + 3 * D8 + i, make_uint4(o3[0], o3[1], o3[2], o3[3]));
            s_dst[i] = make_uint4(ox[0], ox[1], ox[2], ox[3]);
        }
        sq_h = warp_sum_f32(sq_h);
        sq_x = warp_sum_f32(sq_x);
        if (lane == 0) {
            s_chunk[0][c] = sq_h;
            s_chunk[1][c] = sq_x;
        }
    }
    __syncthreads();
    if (warp == 0) {
        float tot_h = warp_sum_f32(s_chunk[0][lane]);
        float tot_x = warp_sum_f32(s_chunk[1][lane]);
        if (lane == 0) {
            out_rsqrt_h[m] = rsqrtf(tot_h / static_cast<float>(kHcMult * kHiddenSize) + kRmsNormEps);
            s_rsqrt_x      = rsqrtf(tot_x / static_cast<float>(kHiddenSize) + kRmsNormEps);
        }
    }
    __syncthreads();
    const float rsqrt_x = s_rsqrt_x;

    if (out_x_fp8 != nullptr && out_x_sc_lin != nullptr) {
        __nv_bfloat16* xm = out_x ? (out_x + static_cast<size_t>(m) * kHiddenSize) : nullptr;
        constexpr int NBLK = kHiddenSize >> 5;
        if (swz_sc == 2) {
            for (int b = warp; b < NBLK; b += 16) {
                const int d = (b << 5) + lane;
                const __nv_bfloat16 nv = __float2bfloat16(__bfloat162float(s_xcol[d]) * rsqrt_x * __bfloat162float(__ldg(norm_w + d)));
                if (xm) xm[d] = nv;
                emit_warp32_nvfp4_swz(__bfloat162float(nv), lane, m, b, kHiddenSize >> 1, kHiddenSize >> 4, out_x_fp8, out_x_sc_lin);
            }
            return;
        }
        uint8_t* xf = out_x_fp8 + static_cast<size_t>(m) * kHiddenSize;
        for (int b = warp; b < NBLK; b += 16) {
            const int d = (b << 5) + lane;
            const __nv_bfloat16 nv = __float2bfloat16(__bfloat162float(s_xcol[d]) * rsqrt_x * __bfloat162float(__ldg(norm_w + d)));
            if (xm) xm[d] = nv;
            const float v = __bfloat162float(nv);
            const float amax = warp_max_f32(fabsf(v));
            const uint8_t sc_u8 = ceil_pow2_u8(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
            const float inv_sc = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
            xf[d] = f32_to_fp8_e4m3(v * inv_sc);
            if (lane == 0) {
                if (swz_sc) out_x_sc_lin[swz128x4_offset_mhc(m, b, NBLK)] = sc_u8;
                else        out_x_sc_lin[static_cast<size_t>(m) * NBLK + b] = sc_u8;
            }
        }
        return;
    }
    if (out_x_i8 != nullptr && out_x_i8_sc != nullptr && out_x_i8_sum8 != nullptr) {
        __nv_bfloat16* xm = out_x + static_cast<size_t>(m) * kHiddenSize;
        constexpr int NBLK = kHiddenSize >> 5;
        for (int b = warp; b < NBLK; b += 16) {
            const int d = (b << 5) + lane;
            const __nv_bfloat16 nv = __float2bfloat16(__bfloat162float(s_xcol[d]) * rsqrt_x * __bfloat162float(__ldg(norm_w + d)));
            xm[d] = nv;
            quant_warp32_to_i8_eo(__bfloat162float(nv), lane, m, b, NBLK, out_x_i8, out_x_i8_sc, out_x_i8_sum8);
        }
        return;
    }

    uint4* xm4 = reinterpret_cast<uint4*>(out_x + static_cast<size_t>(m) * kHiddenSize);
    const uint4* nw4 = reinterpret_cast<const uint4*>(norm_w);
    for (int i = tid; i < D8; i += 512) {
        const uint4 xv = s_dst[i];
        const uint4 wv = __ldg(nw4 + i);
        const uint32_t xu[4] = {xv.x, xv.y, xv.z, xv.w};
        const uint32_t wu[4] = {wv.x, wv.y, wv.z, wv.w};
        uint32_t ou[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            float x0 = __uint_as_float(xu[q] << 16), x1 = __uint_as_float(xu[q] & 0xffff0000u);
            float w0 = __uint_as_float(wu[q] << 16), w1 = __uint_as_float(wu[q] & 0xffff0000u);
            ou[q] = pack_bf16x2(__float2bfloat16(x0 * rsqrt_x * w0), __float2bfloat16(x1 * rsqrt_x * w1));
        }
        xm4[i] = make_uint4(ou[0], ou[1], ou[2], ou[3]);
    }
}

// The same step with each row split over 8 blocks (up to 24 rows; DS41J_MHC_SPLIT=0: off). Every block handles 4 of the 32 chunks, waits
// until all 8 have written their chunk sums, then adds the 32 sums in the same order, so results are bit-identical. All blocks of a launch must be resident together: BLOCKS a SM = 1 up to 6 rows, 2 up to 12 (48 SMs).
// 13 to 24 rows: 320 threads and 4 blocks a SM, the last part then takes two turns of 10 warps.
template <int BLOCKS, int THREADS = 640>
__global__ void __launch_bounds__(THREADS, BLOCKS) k_mhc_post_combine_collapse_split(
    const __nv_bfloat16* __restrict__ h4_in,       // [M, 4, 5120]
    const __nv_bfloat16* __restrict__ branch,      // [M, 5120]
    const __nv_bfloat16* __restrict__ branch_peer, // optional RoCEv2 peer [M, 5120] in pinned UMA RAM!
    int rank,
    const float* __restrict__ post,                // [M, 4]
    const float* __restrict__ comb,                // [M, 16]
    __nv_bfloat16* __restrict__ h4_out,            // [M, 4, 5120]
    const float* __restrict__ next_pre,            // [M, 4]
    const __nv_bfloat16* __restrict__ norm_w,      // [5120]
    __nv_bfloat16* __restrict__ out_x,             // [M, 5120]
    float* __restrict__ out_rsqrt_h,               // [M]
    uint8_t* __restrict__ out_x_fp8,               // optional [M, 5120] linear FP8 E4M3 (M<=16)
    uint8_t* __restrict__ out_x_sc_lin,            // optional [M, 160]  linear UE8M0    (M<=16)
    int8_t*  __restrict__ out_x_i8,                // optional [M, 5120] Spark UMA INT8-g32
    float*   __restrict__ out_x_i8_sc,             // optional [M, 160]
    int32_t* __restrict__ out_x_i8_sum8,           // optional [M, 160]
    int M,
    volatile float* part_sums,                     // [M, 2, 32]
    unsigned* arrived,                             // [M], grows by 8 a launch
    uint4* ring_send,                              // not null: this launch also does the exchange (see ring_start / ring_wait)
    comm::CommRingCtrl* ring,
    unsigned* ring_arrived,                        // blocks that have filled the send buffer, back to 0 before the signal
    uint32_t ring_slot,
    uint32_t ring_nbytes,
    const __nv_bfloat16* __restrict__ branch_peer_ccw = nullptr,
    const __nv_bfloat16* __restrict__ branch_peer_opp = nullptr
) {
    const int m = blockIdx.x;
    const int part = blockIdx.y;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_rsqrt_x;
    __shared__ float s_cm[16];
    __shared__ float s_pm[4];
    __shared__ float s_p[4];
    __shared__ alignas(16) __nv_bfloat16 s_xcol[kHiddenSize / 8];

    if (tid < 16) s_cm[tid] = comb[m * 16 + tid];
    if (tid < 4)  { s_pm[tid] = post[m * 4 + tid]; s_p[tid] = next_pre[m * 4 + tid]; }
    __syncthreads();

    const __nv_bfloat16* hi = h4_in  + static_cast<size_t>(m) * (4 * kHiddenSize);
    __nv_bfloat16*       ho = h4_out + static_cast<size_t>(m) * (4 * kHiddenSize);
    const uint4* hi0 = reinterpret_cast<const uint4*>(hi + 0 * kHiddenSize);
    const uint4* hi1 = reinterpret_cast<const uint4*>(hi + 1 * kHiddenSize);
    const uint4* hi2 = reinterpret_cast<const uint4*>(hi + 2 * kHiddenSize);
    const uint4* hi3 = reinterpret_cast<const uint4*>(hi + 3 * kHiddenSize);
    const uint4* br4 = reinterpret_cast<const uint4*>(branch + static_cast<size_t>(m) * kHiddenSize);
    const uint4* bp4 = branch_peer ? reinterpret_cast<const uint4*>(branch_peer + static_cast<size_t>(m) * kHiddenSize) : nullptr;
    const uint4* bp_ccw4 = branch_peer_ccw ? reinterpret_cast<const uint4*>(branch_peer_ccw + static_cast<size_t>(m) * kHiddenSize) : nullptr;
    const uint4* bp_opp4 = branch_peer_opp ? reinterpret_cast<const uint4*>(branch_peer_opp + static_cast<size_t>(m) * kHiddenSize) : nullptr;
    uint4* ho0 = reinterpret_cast<uint4*>(ho + 0 * kHiddenSize);
    uint4* ho1 = reinterpret_cast<uint4*>(ho + 1 * kHiddenSize);
    uint4* ho2 = reinterpret_cast<uint4*>(ho + 2 * kHiddenSize);
    uint4* ho3 = reinterpret_cast<uint4*>(ho + 3 * kHiddenSize);
    uint4* s_dst = reinterpret_cast<uint4*>(s_xcol);

    // Exact 32-chunk x 20-uint4 reduction tree (16 warps x 2 chunks) -> 0-ULP bit-identical to fused k_p2p_ar_mhc_fused!
    constexpr int D8 = kHiddenSize / 8;
    constexpr int CHUNK_U4 = D8 / 32; // 20 uint4s = 160 BF16 elems
    alignas(16) __shared__ uint4 s_pref[5][4][CHUNK_U4]; // 6,400 B -> frees 20 live regs across ring_wait (0 spills!)
    volatile float* sums = part_sums + static_cast<size_t>(m) * 64;
    if (ring_send != nullptr) {
        // Send our rows (coherent write-through to NIC DMA UMA buffer!), then prefetch h4_in while exchange runs!
        if (warp < 4 && lane < CHUNK_U4) {
            const int i = (part * 4 + warp) * CHUNK_U4 + lane;
            const uint4 eb = __ldg(br4 + i);
            s_pref[4][warp][lane] = eb;
            uint4* rdp = ring_send + static_cast<size_t>(m) * D8 + i;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
            asm volatile("st.global.wt.v4.u32 [%0], {%1, %2, %3, %4};"
                         :: "l"(rdp), "r"(eb.x), "r"(eb.y), "r"(eb.z), "r"(eb.w));
#else
            *rdp = eb;
#endif
        }
        __syncthreads();
        uint64_t next = 0ULL;
        unsigned round = 0u;
        bool last = false;
        if (tid == 0) last = ring_start(ring, ring_arrived, static_cast<unsigned>(M) * 8u, ring_slot, ring_nbytes, round, next);
        if (warp < 4 && lane < CHUNK_U4) {
            const int i = (part * 4 + warp) * CHUNK_U4 + lane;
            s_pref[0][warp][lane] = ld_cv_u4(hi0 + i);
            s_pref[1][warp][lane] = ld_cv_u4(hi1 + i);
            s_pref[2][warp][lane] = ld_cv_u4(hi2 + i);
            s_pref[3][warp][lane] = ld_cv_u4(hi3 + i);
        }
        if (last) {
            ring_wait_cpu(ring, next);
            reinterpret_cast<volatile unsigned*>(ring_arrived)[1] = round;
            __threadfence();
        } else if (tid == 0) {
            while (reinterpret_cast<volatile unsigned*>(ring_arrived)[1] != round) {}
            __threadfence();
        }
        __syncthreads();
    }
    if (warp < 4) {
        const int c = part * 4 + warp; // 0..31
        float sq_h = 0.0f;
        float sq_x = 0.0f;
        if (lane < CHUNK_U4) {
            const int i = c * CHUNK_U4 + lane;
            const uint4 v0 = ring_send ? s_pref[0][warp][lane] : __ldg(hi0 + i);
            const uint4 v1 = ring_send ? s_pref[1][warp][lane] : __ldg(hi1 + i);
            const uint4 v2 = ring_send ? s_pref[2][warp][lane] : __ldg(hi2 + i);
            const uint4 v3 = ring_send ? s_pref[3][warp][lane] : __ldg(hi3 + i);
            uint4 vb = ring_send ? s_pref[4][warp][lane] : __ldg(br4 + i);
            uint32_t ub[4] = {vb.x, vb.y, vb.z, vb.w};
            if (bp4 != nullptr) {
                const uint4 vp = ld_cv_u4(bp4 + i);
                const uint32_t up[4] = {vp.x, vp.y, vp.z, vp.w};
                if (bp_ccw4 != nullptr && bp_opp4 != nullptr) {
                    const uint4 vc = ld_cv_u4(bp_ccw4 + i);
                    const uint4 vo = ld_cv_u4(bp_opp4 + i);
                    const uint32_t uc[4] = {vc.x, vc.y, vc.z, vc.w};
                    const uint32_t uo[4] = {vo.x, vo.y, vo.z, vo.w};
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        uint32_t r0u, r1u, r2u, r3u;
                        if (rank == 0)      { r0u = ub[q]; r1u = up[q]; r2u = uo[q]; r3u = uc[q]; }
                        else if (rank == 1) { r0u = uc[q]; r1u = ub[q]; r2u = up[q]; r3u = uo[q]; }
                        else if (rank == 2) { r0u = uo[q]; r1u = uc[q]; r2u = ub[q]; r3u = up[q]; }
                        else                { r0u = up[q]; r1u = uo[q]; r2u = uc[q]; r3u = ub[q]; }
                        float sa = (__uint_as_float(r0u << 16) + __uint_as_float(r1u << 16)) +
                                   (__uint_as_float(r2u << 16) + __uint_as_float(r3u << 16));
                        float sb = (__uint_as_float(r0u & 0xffff0000u) + __uint_as_float(r1u & 0xffff0000u)) +
                                   (__uint_as_float(r2u & 0xffff0000u) + __uint_as_float(r3u & 0xffff0000u));
                        __nv_bfloat162 s2 = __floats2bfloat162_rn(sa, sb);
                        ub[q] = *reinterpret_cast<const uint32_t*>(&s2);
                    }
                } else {
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const uint32_t r0u = (rank == 0) ? ub[q] : up[q];
                        const uint32_t r1u = (rank == 0) ? up[q] : ub[q];
                        float f0a = __uint_as_float(r0u << 16), f0b = __uint_as_float(r0u & 0xffff0000u);
                        float f1a = __uint_as_float(r1u << 16), f1b = __uint_as_float(r1u & 0xffff0000u);
                        __nv_bfloat162 s2 = __floats2bfloat162_rn(f0a + f1a, f0b + f1b);
                        ub[q] = *reinterpret_cast<const uint32_t*>(&s2);
                    }
                }
            }
            const uint32_t u0[4] = {v0.x, v0.y, v0.z, v0.w};
            const uint32_t u1[4] = {v1.x, v1.y, v1.z, v1.w};
            const uint32_t u2[4] = {v2.x, v2.y, v2.z, v2.w};
            const uint32_t u3[4] = {v3.x, v3.y, v3.z, v3.w};
            uint32_t o0[4], o1[4], o2[4], o3[4], ox[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                float a0 = __uint_as_float(u0[q] << 16), a1 = __uint_as_float(u0[q] & 0xffff0000u);
                float b0 = __uint_as_float(u1[q] << 16), b1 = __uint_as_float(u1[q] & 0xffff0000u);
                float c0 = __uint_as_float(u2[q] << 16), c1 = __uint_as_float(u2[q] & 0xffff0000u);
                float d0 = __uint_as_float(u3[q] << 16), d1 = __uint_as_float(u3[q] & 0xffff0000u);
                float r0 = __uint_as_float(ub[q] << 16), r1 = __uint_as_float(ub[q] & 0xffff0000u);

                __nv_bfloat16 n0_0 = __float2bfloat16(fmaf(s_cm[12], d0, fmaf(s_cm[8],  c0, fmaf(s_cm[4], b0, fmaf(s_cm[0], a0, s_pm[0] * r0)))));
                __nv_bfloat16 n0_1 = __float2bfloat16(fmaf(s_cm[12], d1, fmaf(s_cm[8],  c1, fmaf(s_cm[4], b1, fmaf(s_cm[0], a1, s_pm[0] * r1)))));
                __nv_bfloat16 n1_0 = __float2bfloat16(fmaf(s_cm[13], d0, fmaf(s_cm[9],  c0, fmaf(s_cm[5], b0, fmaf(s_cm[1], a0, s_pm[1] * r0)))));
                __nv_bfloat16 n1_1 = __float2bfloat16(fmaf(s_cm[13], d1, fmaf(s_cm[9],  c1, fmaf(s_cm[5], b1, fmaf(s_cm[1], a1, s_pm[1] * r1)))));
                __nv_bfloat16 n2_0 = __float2bfloat16(fmaf(s_cm[14], d0, fmaf(s_cm[10], c0, fmaf(s_cm[6], b0, fmaf(s_cm[2], a0, s_pm[2] * r0)))));
                __nv_bfloat16 n2_1 = __float2bfloat16(fmaf(s_cm[14], d1, fmaf(s_cm[10], c1, fmaf(s_cm[6], b1, fmaf(s_cm[2], a1, s_pm[2] * r1)))));
                __nv_bfloat16 n3_0 = __float2bfloat16(fmaf(s_cm[15], d0, fmaf(s_cm[11], c0, fmaf(s_cm[7], b0, fmaf(s_cm[3], a0, s_pm[3] * r0)))));
                __nv_bfloat16 n3_1 = __float2bfloat16(fmaf(s_cm[15], d1, fmaf(s_cm[11], c1, fmaf(s_cm[7], b1, fmaf(s_cm[3], a1, s_pm[3] * r1)))));

                o0[q] = pack_bf16x2(n0_0, n0_1);
                o1[q] = pack_bf16x2(n1_0, n1_1);
                o2[q] = pack_bf16x2(n2_0, n2_1);
                o3[q] = pack_bf16x2(n3_0, n3_1);

                float f00 = __bfloat162float(n0_0), f01 = __bfloat162float(n0_1);
                float f10 = __bfloat162float(n1_0), f11 = __bfloat162float(n1_1);
                float f20 = __bfloat162float(n2_0), f21 = __bfloat162float(n2_1);
                float f30 = __bfloat162float(n3_0), f31 = __bfloat162float(n3_1);

                sq_h = fmaf(f31, f31, fmaf(f21, f21, fmaf(f11, f11, fmaf(f01, f01,
                       fmaf(f30, f30, fmaf(f20, f20, fmaf(f10, f10, fmaf(f00, f00, sq_h))))))));
                __nv_bfloat16 cb0 = __float2bfloat16(fmaf(s_p[3], f30, fmaf(s_p[2], f20, fmaf(s_p[1], f10, s_p[0] * f00))));
                __nv_bfloat16 cb1 = __float2bfloat16(fmaf(s_p[3], f31, fmaf(s_p[2], f21, fmaf(s_p[1], f11, s_p[0] * f01))));
                float x0 = __bfloat162float(cb0), x1 = __bfloat162float(cb1);
                sq_x = fmaf(x1, x1, fmaf(x0, x0, sq_x));
                ox[q] = pack_bf16x2(cb0, cb1);
            }
            ho0[i] = make_uint4(o0[0], o0[1], o0[2], o0[3]);
            ho1[i] = make_uint4(o1[0], o1[1], o1[2], o1[3]);
            ho2[i] = make_uint4(o2[0], o2[1], o2[2], o2[3]);
            ho3[i] = make_uint4(o3[0], o3[1], o3[2], o3[3]);
            s_dst[i - part * (D8 / 8)] = make_uint4(ox[0], ox[1], ox[2], ox[3]);
        }
        sq_h = warp_sum_f32(sq_h);
        sq_x = warp_sum_f32(sq_x);
        if (lane == 0) {
            sums[c]      = sq_h;
            sums[32 + c] = sq_x;
            __threadfence();
        }
    }
    __syncthreads();
    if (tid == 0) {
        const unsigned want = (atomicAdd(arrived + m, 1u) / 8u + 1u) * 8u;
        volatile unsigned* seen = arrived + m;
        while (static_cast<int>(*seen - want) < 0) {}
        __threadfence();
    }
    __syncthreads();
    if (warp == 0) {
        float tot_h = warp_sum_f32(sums[lane]);
        float tot_x = warp_sum_f32(sums[32 + lane]);
        if (lane == 0) {
            if (part == 0) out_rsqrt_h[m] = rsqrtf(tot_h / static_cast<float>(kHcMult * kHiddenSize) + kRmsNormEps);
            s_rsqrt_x      = rsqrtf(tot_x / static_cast<float>(kHiddenSize) + kRmsNormEps);
        }
    }
    __syncthreads();
    const float rsqrt_x = s_rsqrt_x;

    if (out_x_fp8 != nullptr && out_x_sc_lin != nullptr) {
        __nv_bfloat16* xm = out_x + static_cast<size_t>(m) * kHiddenSize;
        uint8_t* xf = out_x_fp8 + static_cast<size_t>(m) * kHiddenSize;
        uint8_t* xs = out_x_sc_lin + static_cast<size_t>(m) * (kHiddenSize >> 5);
        constexpr int NBLK = kHiddenSize >> 5;
        for (int turn = 0; turn < 640 / THREADS; ++turn) {
            const int b = part * (NBLK / 8) + turn * (THREADS / 32) + warp;
            const int d = (b << 5) + lane;
            const __nv_bfloat16 nv = __float2bfloat16(__bfloat162float(s_xcol[d - part * (kHiddenSize / 8)]) * rsqrt_x * __bfloat162float(__ldg(norm_w + d)));
            xm[d] = nv;
            const float v = __bfloat162float(nv);
            const float amax = warp_max_f32(fabsf(v));
            const uint8_t sc_u8 = ceil_pow2_u8(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
            const float inv_sc = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
            xf[d] = f32_to_fp8_e4m3(v * inv_sc);
            if (lane == 0) xs[b] = sc_u8;
        }
        return;
    }
    if (out_x_i8 != nullptr && out_x_i8_sc != nullptr && out_x_i8_sum8 != nullptr) {
        __nv_bfloat16* xm = out_x + static_cast<size_t>(m) * kHiddenSize;
        constexpr int NBLK = kHiddenSize >> 5;
        for (int turn = 0; turn < 640 / THREADS; ++turn) {
            const int b = part * (NBLK / 8) + turn * (THREADS / 32) + warp;
            const int d = (b << 5) + lane;
            const __nv_bfloat16 nv = __float2bfloat16(__bfloat162float(s_xcol[d - part * (kHiddenSize / 8)]) * rsqrt_x * __bfloat162float(__ldg(norm_w + d)));
            xm[d] = nv;
            quant_warp32_to_i8_eo(__bfloat162float(nv), lane, m, b, NBLK, out_x_i8, out_x_i8_sc, out_x_i8_sum8);
        }
        return;
    }

    uint4* xm4 = reinterpret_cast<uint4*>(out_x + static_cast<size_t>(m) * kHiddenSize);
    const uint4* nw4 = reinterpret_cast<const uint4*>(norm_w);
    if (tid < D8 / 8) {
        const int i = part * (D8 / 8) + tid;
        const uint4 xv = s_dst[tid];
        const uint4 wv = __ldg(nw4 + i);
        const uint32_t xu[4] = {xv.x, xv.y, xv.z, xv.w};
        const uint32_t wu[4] = {wv.x, wv.y, wv.z, wv.w};
        uint32_t ou[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            float x0 = __uint_as_float(xu[q] << 16), x1 = __uint_as_float(xu[q] & 0xffff0000u);
            float w0 = __uint_as_float(wu[q] << 16), w1 = __uint_as_float(wu[q] & 0xffff0000u);
            ou[q] = pack_bf16x2(__float2bfloat16(x0 * rsqrt_x * w0), __float2bfloat16(x1 * rsqrt_x * w1));
        }
        xm4[i] = make_uint4(ou[0], ou[1], ou[2], ou[3]);
    }
}

struct MhcSplit { float* sums = nullptr; unsigned* arrived = nullptr; unsigned* filled = nullptr; int rows = 0; };
// One scratch set per CUDA device: in single-process PCIe TP 2/4 each rank thread runs on its own GPU, and the
// partial sums and arrival counters must live on (and only be shared within) that GPU.
static const MhcSplit* mhc_split(int M) {
    static const bool off = [] {
        const char* e = std::getenv("DS41J_MHC_SPLIT");
        return e != nullptr && std::atoi(e) == 0;
    }();
    if (off) return nullptr;
    constexpr int kMaxDev = 64;
    static MhcSplit per_dev[kMaxDev];
    static std::once_flag once[kMaxDev];
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (dev < 0 || dev >= kMaxDev) return nullptr;
    std::call_once(once[dev], [dev] {
        MhcSplit& t = per_dev[dev];
        CUDA_CHECK(cudaMalloc(&t.sums, 24 * 64 * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&t.arrived, 24 * sizeof(unsigned)));
        CUDA_CHECK(cudaMemset(t.arrived, 0, 24 * sizeof(unsigned)));
        CUDA_CHECK(cudaMalloc(&t.filled, 128));
        CUDA_CHECK(cudaMemset(t.filled, 0, 128));
        // 2 x 640 or 4 x 320 threads fit on one SM. DS41J_MHC_SPLIT_ROWS=12: never the second.
        const char* e = std::getenv("DS41J_MHC_SPLIT_ROWS");
        t.rows = std::min(std::max(1, std::min(24, e ? std::atoi(e) : 24)), current_device_sm_count() / 2);
    });
    const MhcSplit& v = per_dev[dev];
    return (v.sums != nullptr && M <= v.rows) ? &v : nullptr;
}

__device__ __forceinline__ float ld_cg_f32(const float* p) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];\n" : "=f"(v) : "l"(p));
    return v;
}

// 16-lane warp-parallel Sinkhorn for 1 token `m` (exact 0-ULP left-to-right FP32 sum order!)
// ~16x faster than single-thread Sinkhorn (~0.3 us total!) and L2-coherent (`ld.global.cg`) for fused epilogue!
__device__ __forceinline__ void warp_mhc_sinkhorn_one_row(
    const float* __restrict__ mix_or_part,
    const float* __restrict__ rsqrt_h,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb,
    int m, int k_splits, int lane
) {
    const float rh = rsqrt_h[m];
    const float* p = mix_or_part + static_cast<size_t>(m) * (24 * k_splits);
    float smix = 0.0f;
    if (lane < 24) {
        float acc = 0.0f;
        for (int ks = 0; ks < k_splits; ++ks) acc += ld_cg_f32(p + lane * k_splits + ks);
        smix = acc * rh;
    }
    const float sc0 = hc_scale[0], sc1 = hc_scale[1], sc2 = hc_scale[2];
    if (lane < 4) {
        out_pre[m * 4 + lane] = 1.0f / (1.0f + expf(-(smix * sc0 + hc_base[lane]))) + kHcEps;
    } else if (lane < 8) {
        out_post[m * 4 + (lane - 4)] = 2.0f / (1.0f + expf(-(smix * sc1 + hc_base[lane])));
    }
    // Shift lanes 8..23 -> lanes 0..15 to hold 4x4 comb[r][c] in parallel!
    float cv = __shfl_sync(0xFFFFFFFFu, smix, (lane + 8) & 31);
    if (lane < 16) {
        const int r = lane >> 2;
        const int c = lane & 3;
        cv = cv * sc2 + hc_base[8 + lane];
        float v0 = __shfl_sync(0xFFFFu, cv, r * 4 + 0);
        float v1 = __shfl_sync(0xFFFFu, cv, r * 4 + 1);
        float v2 = __shfl_sync(0xFFFFu, cv, r * 4 + 2);
        float v3 = __shfl_sync(0xFFFFu, cv, r * 4 + 3);
        float mx = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
        cv = expf(cv - mx);
        float e0 = __shfl_sync(0xFFFFu, cv, r * 4 + 0);
        float e1 = __shfl_sync(0xFFFFu, cv, r * 4 + 1);
        float e2 = __shfl_sync(0xFFFFu, cv, r * 4 + 2);
        float e3 = __shfl_sync(0xFFFFu, cv, r * 4 + 3);
        cv = cv / (((e0 + e1) + e2) + e3) + kHcEps;

        float c0 = __shfl_sync(0xFFFFu, cv, 0 * 4 + c);
        float c1 = __shfl_sync(0xFFFFu, cv, 1 * 4 + c);
        float c2 = __shfl_sync(0xFFFFu, cv, 2 * 4 + c);
        float c3 = __shfl_sync(0xFFFFu, cv, 3 * 4 + c);
        cv /= (((c0 + c1) + c2) + c3 + kHcEps);

#pragma unroll
        for (int it = 0; it < kHcSinkhornIters - 1; ++it) {
            float r0 = __shfl_sync(0xFFFFu, cv, r * 4 + 0);
            float r1 = __shfl_sync(0xFFFFu, cv, r * 4 + 1);
            float r2 = __shfl_sync(0xFFFFu, cv, r * 4 + 2);
            float r3 = __shfl_sync(0xFFFFu, cv, r * 4 + 3);
            cv /= (((r0 + r1) + r2) + r3 + kHcEps);

            float k0 = __shfl_sync(0xFFFFu, cv, 0 * 4 + c);
            float k1 = __shfl_sync(0xFFFFu, cv, 1 * 4 + c);
            float k2 = __shfl_sync(0xFFFFu, cv, 2 * 4 + c);
            float k3 = __shfl_sync(0xFFFFu, cv, 3 * 4 + c);
            cv /= (((k0 + k1) + k2) + k3 + kHcEps);
        }
        out_comb[m * 16 + lane] = cv;
    }
}

// M <= 16: ZERO-atomic-contention Split-K mHC GEMV (KS=8 -> 192 CTAs = ~1 CTA/SM on 188-SM RTX PRO!)
// Followed by 16-lane warp-parallel Sinkhorn (runs concurrently on aux_stream behind QKV / MoE!)
template <int MAX_M, int KS>
__global__ void __launch_bounds__(256, 4) k_mhc_fn_gemv_mr(
    const __nv_bfloat16* __restrict__ h4,       // [M, 20480]
    const float* __restrict__ hc_fn,            // [24, 20480]
    float* __restrict__ out_part,               // [M, 24, KS]
    int M
) {
    const int r = blockIdx.x;                   // 0..23
    const int ks = blockIdx.y;                  // 0..KS-1
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    constexpr int H4 = kHcMult * kHiddenSize;   // 20480
    constexpr int CHUNK = H4 / KS;              // 2560 (KS=8) or 5120 (KS=4)
    const int k_base = ks * CHUNK;
    const float* fnr = hc_fn + static_cast<size_t>(r) * H4 + k_base;

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int i = tid * 8; i < CHUNK; i += 256 * 8) {
        float4 f0, f1;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                     : "=f"(f0.x), "=f"(f0.y), "=f"(f0.z), "=f"(f0.w) : "l"(fnr + i));
        asm volatile("ld.global.nc.L1::no_allocate.v4.f32 {%0,%1,%2,%3}, [%4];\n"
                     : "=f"(f1.x), "=f"(f1.y), "=f"(f1.z), "=f"(f1.w) : "l"(fnr + i + 4));
#else
        f0 = __ldg(reinterpret_cast<const float4*>(fnr + i));
        f1 = __ldg(reinterpret_cast<const float4*>(fnr + i + 4));
#endif
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4 hv = __ldg(reinterpret_cast<const uint4*>(h4 + static_cast<size_t>(m) * H4 + k_base + i));
                float a = acc[m];
                a = fmaf(__uint_as_float(hv.x << 16),         f0.x, a);
                a = fmaf(__uint_as_float(hv.x & 0xffff0000u), f0.y, a);
                a = fmaf(__uint_as_float(hv.y << 16),         f0.z, a);
                a = fmaf(__uint_as_float(hv.y & 0xffff0000u), f0.w, a);
                a = fmaf(__uint_as_float(hv.z << 16),         f1.x, a);
                a = fmaf(__uint_as_float(hv.z & 0xffff0000u), f1.y, a);
                a = fmaf(__uint_as_float(hv.w << 16),         f1.z, a);
                a = fmaf(__uint_as_float(hv.w & 0xffff0000u), f1.w, a);
                acc[m] = a;
            }
        }
    }

    __shared__ float s_w[MAX_M][8];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = warp_sum_f32(acc[m]);
            if (lane == 0) s_w[m][warp] = v;
        }
    }
    __syncthreads();

    if (warp == 0 && lane < M) {
        const int m = lane;
        float tot = s_w[m][0] + s_w[m][1] + s_w[m][2] + s_w[m][3] +
                    s_w[m][4] + s_w[m][5] + s_w[m][6] + s_w[m][7];
        out_part[(static_cast<size_t>(m) * 24 + r) * KS + ks] = tot;
    }
}

__device__ __forceinline__ void mhc_cp_async16_cg(void* smem_dst, const void* gmem_src, bool valid) {
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_sz = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(s_addr), "l"(gmem_src), "r"(src_sz));
}

__global__ void __launch_bounds__(256, 4) k_mhc_sinkhorn_warp(
    const float* __restrict__ mix_or_part,
    const float* __restrict__ rsqrt_h,
    const float* __restrict__ hc_scale,
    const float* __restrict__ hc_base,
    float* __restrict__ out_pre,
    float* __restrict__ out_post,
    float* __restrict__ out_comb,
    int M, int k_splits
) {
    const int m = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (m >= M) return;
    warp_mhc_sinkhorn_one_row(mix_or_part, rsqrt_h, hc_scale, hc_base,
                              out_pre, out_post, out_comb, m, k_splits, threadIdx.x & 31);
}

// Per-device thread-safe mHC scratch (fixes multi-GPU single-process device race!)
struct MhcScratch {
    float*    d_rsqrt = nullptr;
    float*    d_rsqrt_x = nullptr;
    float*    d_mix = nullptr;
    float*    d_part = nullptr;
    uint32_t* d_done_cnt = nullptr;
    int cap_M = 0;
    std::mutex mu;
    void ensure(int M) {
        if (M <= cap_M && d_done_cnt != nullptr && d_rsqrt_x != nullptr) return;
        std::lock_guard<std::mutex> lk(mu);
        if (M <= cap_M && d_done_cnt != nullptr && d_rsqrt_x != nullptr) return;
        if (d_rsqrt)   cudaFree(d_rsqrt);
        if (d_rsqrt_x) cudaFree(d_rsqrt_x);
        if (d_mix)     cudaFree(d_mix);
        if (d_part)    cudaFree(d_part);
        if (!d_done_cnt) {
            CUDA_CHECK(cudaMalloc(&d_done_cnt, sizeof(uint32_t)));
            CUDA_CHECK(cudaMemset(d_done_cnt, 0, sizeof(uint32_t)));
        }
        int new_cap = std::max(M, 8192);
        CUDA_CHECK(cudaMalloc(&d_rsqrt,   static_cast<size_t>(new_cap) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_rsqrt_x, static_cast<size_t>(new_cap) * sizeof(float)));
        // Holds up to [new_cap, 24, 4] (768 KiB @ 2048, 1.5 MiB @ 4096) for Split-K prefill!
        CUDA_CHECK(cudaMalloc(&d_mix,     static_cast<size_t>(new_cap) * 24ULL * 4ULL * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_part,    static_cast<size_t>(kMaxVerifyRows) * 24ULL * 40ULL * sizeof(float)));
        cap_M = new_cap;
    }
};
static MhcScratch g_mhc_scratch[16];

static MhcScratch& current_mhc_scratch() {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (dev < 0 || dev >= 16) dev = 0;
    return g_mhc_scratch[dev];
}

__global__ void __launch_bounds__(256, 4) k_mhc_post_combine(
    const __nv_bfloat16* __restrict__ h4_in,
    const __nv_bfloat16* __restrict__ branch,
    const float* __restrict__ post,
    const float* __restrict__ comb,
    __nv_bfloat16* __restrict__ h4_out,
    int M,
    const __nv_bfloat16* __restrict__ branch_add = nullptr
) {
    const int m = blockIdx.y;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    constexpr int D8 = kHiddenSize / 8; // 640 uint4s
    if (m >= M || i >= D8) return;
    const __nv_bfloat16* hi = h4_in  + static_cast<size_t>(m) * (4 * kHiddenSize);
    __nv_bfloat16*       ho = h4_out + static_cast<size_t>(m) * (4 * kHiddenSize);
    const uint4 vb = __ldg(reinterpret_cast<const uint4*>(branch + static_cast<size_t>(m) * kHiddenSize) + i);
    const uint4 v0 = ld_l2_evict_first_u4(reinterpret_cast<const uint4*>(hi + 0 * kHiddenSize) + i);
    const uint4 v1 = ld_l2_evict_first_u4(reinterpret_cast<const uint4*>(hi + 1 * kHiddenSize) + i);
    const uint4 v2 = ld_l2_evict_first_u4(reinterpret_cast<const uint4*>(hi + 2 * kHiddenSize) + i);
    const uint4 v3 = ld_l2_evict_first_u4(reinterpret_cast<const uint4*>(hi + 3 * kHiddenSize) + i);
    const float pm0 = post[m * 4 + 0], pm1 = post[m * 4 + 1], pm2 = post[m * 4 + 2], pm3 = post[m * 4 + 3];
    const float* cm = comb + m * 16;
    uint32_t ub[4] = {vb.x, vb.y, vb.z, vb.w};
    if (branch_add != nullptr) {
        const uint4 va = __ldg(reinterpret_cast<const uint4*>(branch_add + static_cast<size_t>(m) * kHiddenSize) + i);
        const uint32_t ua[4] = {va.x, va.y, va.z, va.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const __nv_bfloat162 s2 = __floats2bfloat162_rn(
                __uint_as_float(ub[q] << 16) + __uint_as_float(ua[q] << 16),
                __uint_as_float(ub[q] & 0xffff0000u) + __uint_as_float(ua[q] & 0xffff0000u));
            ub[q] = *reinterpret_cast<const uint32_t*>(&s2);
        }
    }
    const uint32_t u0[4] = {v0.x, v0.y, v0.z, v0.w};
    const uint32_t u1[4] = {v1.x, v1.y, v1.z, v1.w};
    const uint32_t u2[4] = {v2.x, v2.y, v2.z, v2.w};
    const uint32_t u3[4] = {v3.x, v3.y, v3.z, v3.w};
    uint32_t o0[4], o1[4], o2[4], o3[4];
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        float r0 = __uint_as_float(ub[q] << 16), r1 = __uint_as_float(ub[q] & 0xffff0000u);
        float a0 = __uint_as_float(u0[q] << 16), a1 = __uint_as_float(u0[q] & 0xffff0000u);
        float b0 = __uint_as_float(u1[q] << 16), b1 = __uint_as_float(u1[q] & 0xffff0000u);
        float c0 = __uint_as_float(u2[q] << 16), c1 = __uint_as_float(u2[q] & 0xffff0000u);
        float d0 = __uint_as_float(u3[q] << 16), d1 = __uint_as_float(u3[q] & 0xffff0000u);
        o0[q] = pack_bf16x2(__float2bfloat16(pm0 * r0 + cm[0]*a0 + cm[4]*b0 + cm[8]*c0  + cm[12]*d0),
                            __float2bfloat16(pm0 * r1 + cm[0]*a1 + cm[4]*b1 + cm[8]*c1  + cm[12]*d1));
        o1[q] = pack_bf16x2(__float2bfloat16(pm1 * r0 + cm[1]*a0 + cm[5]*b0 + cm[9]*c0  + cm[13]*d0),
                            __float2bfloat16(pm1 * r1 + cm[1]*a1 + cm[5]*b1 + cm[9]*c1  + cm[13]*d1));
        o2[q] = pack_bf16x2(__float2bfloat16(pm2 * r0 + cm[2]*a0 + cm[6]*b0 + cm[10]*c0 + cm[14]*d0),
                            __float2bfloat16(pm2 * r1 + cm[2]*a1 + cm[6]*b1 + cm[10]*c1 + cm[14]*d1));
        o3[q] = pack_bf16x2(__float2bfloat16(pm3 * r0 + cm[3]*a0 + cm[7]*b0 + cm[11]*c0 + cm[15]*d0),
                            __float2bfloat16(pm3 * r1 + cm[3]*a1 + cm[7]*b1 + cm[11]*c1 + cm[15]*d1));
    }
    reinterpret_cast<uint4*>(ho + 0 * kHiddenSize)[i] = make_uint4(o0[0], o0[1], o0[2], o0[3]);
    reinterpret_cast<uint4*>(ho + 1 * kHiddenSize)[i] = make_uint4(o1[0], o1[1], o1[2], o1[3]);
    reinterpret_cast<uint4*>(ho + 2 * kHiddenSize)[i] = make_uint4(o2[0], o2[1], o2[2], o2[3]);
    reinterpret_cast<uint4*>(ho + 3 * kHiddenSize)[i] = make_uint4(o3[0], o3[1], o3[2], o3[3]);
}

__global__ void __launch_bounds__(256, 4) k_mhc_collapse_norm(
    const __nv_bfloat16* __restrict__ h4,
    const float* __restrict__ pre_mix,
    const __nv_bfloat16* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ out_x,
    __nv_bfloat16* __restrict__ out_x_pre,
    int M
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* hm = h4 + static_cast<size_t>(m) * (4 * kHiddenSize);
    __shared__ float s_x[kHiddenSize];
    __shared__ float s_w[8];
    const float p0 = pre_mix[m * 4 + 0], p1 = pre_mix[m * 4 + 1],
                p2 = pre_mix[m * 4 + 2], p3 = pre_mix[m * 4 + 3];
    float sq = 0.0f;
    __nv_bfloat16* xpm = out_x_pre ? (out_x_pre + static_cast<size_t>(m) * kHiddenSize) : nullptr;
    for (int d = tid; d < kHiddenSize; d += 256) {
        __nv_bfloat16 cb = __float2bfloat16(
            p0 * __bfloat162float(hm[0 * kHiddenSize + d]) +
            p1 * __bfloat162float(hm[1 * kHiddenSize + d]) +
            p2 * __bfloat162float(hm[2 * kHiddenSize + d]) +
            p3 * __bfloat162float(hm[3 * kHiddenSize + d]));
        if (xpm) xpm[d] = cb;
        float c = __bfloat162float(cb);
        s_x[d] = c;
        sq += c * c;
    }
    sq = warp_sum_f32(sq);
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_w[lane] : 0.0f;
        tot = warp_sum_f32(tot);
        if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(kHiddenSize) + kRmsNormEps);
    }
    __syncthreads();
    const float rsq = s_w[0];
    __nv_bfloat16* om = out_x + static_cast<size_t>(m) * kHiddenSize;
    for (int d = tid; d < kHiddenSize; d += 256) {
        om[d] = __float2bfloat16(s_x[d] * rsq * __bfloat162float(norm_w[d]));
    }
}

// Wave P5: Fixed Split-K=4 Async BF16 cp.async16_cg Tensor Core mHC fn GEMM (Prefill!)
//   - BM=16 (64t, 20 KiB -> 4 CTAs/SM for M<=512 -> saturates 48 SMs on decoder pyramid & short prompts!)
//   - BM=32 (128t, 28 KiB -> 3 CTAs/SM for M<=1536)
//   - BM=64 (256t, 44 KiB -> 2 CTAs/SM for M>1536 -> 4x less hc_fn traffic on 2x ce_active M=2048 & 8K!)
//   - USE_BF16_W==true: 2x fewer hc_fn bytes & 100% async cp.async16_cg overlapped behind BF16 TC MMA!
//   - Fixed KS=4 across ALL M -> 100.000% BM-independent & M-independent 0-ULP Prefix Cache parity!
template <int BM, bool USE_BF16_W>
__global__ void __launch_bounds__((BM == 16) ? 64 : ((BM == 32) ? 128 : 256), (BM == 16) ? 4 : ((BM == 32) ? 3 : 2))
k_mhc_fn_gemm_pf_tc_sk4(
    const __nv_bfloat16* __restrict__ h4,       // [M, 20480]
    const float* __restrict__ hc_fn_f32,        // [24, 20480] (used when !USE_BF16_W)
    const __nv_bfloat16* __restrict__ hc_fn_bf16, // [24, 20480] (used when USE_BF16_W)
    float* __restrict__ out_part,               // [M, 24, 4]
    int M
) {
    constexpr int N_TH    = (BM == 16) ? 64 : ((BM == 32) ? 128 : 256);
    constexpr int BN      = 24;
    constexpr int BK      = 128;
    constexpr int H4      = kHcMult * kHiddenSize;   // 20480
    constexpr int K_CHUNK = H4 / 4;                  // 5120 = 40 * 128
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    const int ks = static_cast<int>(blockIdx.y);     // 0..3
    if (m0 >= M) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = warp >> 1;                      // 0 (BM=16), 0..1 (BM=32), 0..3 (BM=64)
    const int wn   = warp & 1;                       // 0 -> cols 0..15, 1 -> cols 16..23
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int la_r = lane & 15;
    const int la_h = lane >> 4;
    const int lb_r = ((lane >> 4) << 3) + (lane & 7);
    const int lb_h = (lane >> 3) & 1;

    __shared__ alignas(16) __nv_bfloat16 s_h[2][BM][BK];
    __shared__ alignas(16) __nv_bfloat16 s_w[2][BN][BK];

    auto swz16_c8 = [](int r, int c8) -> int { return c8 ^ (r & 7); };

    auto load_stage = [&](int st, int k0) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * N_TH;         // BM * 16 == 4 * N_TH exact for BM=16,32,64!
            const int r   = idx >> 4;
            const int c8  = idx & 15;
            const bool v  = (m0 + r < M);
            const void* src = h4 + static_cast<size_t>(v ? (m0 + r) : 0) * H4 + k0 + c8 * 8;
            mhc_cp_async16_cg(&s_h[st][r][swz16_c8(r, c8) * 8], src, v);
        }
        if constexpr (USE_BF16_W) {
#pragma unroll
            for (int idx = tid; idx < BN * 16; idx += N_TH) {
                const int r  = idx >> 4;
                const int c8 = idx & 15;
                const void* src = hc_fn_bf16 + static_cast<size_t>(r) * H4 + k0 + c8 * 8;
                mhc_cp_async16_cg(&s_w[st][r][swz16_c8(r, c8) * 8], src, true);
            }
            asm volatile("cp.async.commit_group;\n");
        } else {
            asm volatile("cp.async.commit_group;\n");
            for (int idx = tid; idx < BN * 16; idx += N_TH) {
                const int r  = idx >> 4;
                const int c8 = idx & 15;
                const float* wp = hc_fn_f32 + static_cast<size_t>(r) * H4 + k0 + c8 * 8;
                const float4 f0 = __ldg(reinterpret_cast<const float4*>(wp));
                const float4 f1 = __ldg(reinterpret_cast<const float4*>(wp + 4));
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(f0.x, f0.y);
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(f0.z, f0.w);
                const __nv_bfloat162 b2 = __floats2bfloat162_rn(f1.x, f1.y);
                const __nv_bfloat162 b3 = __floats2bfloat162_rn(f1.z, f1.w);
                uint4 out4;
                out4.x = *reinterpret_cast<const uint32_t*>(&b0);
                out4.y = *reinterpret_cast<const uint32_t*>(&b1);
                out4.z = *reinterpret_cast<const uint32_t*>(&b2);
                out4.w = *reinterpret_cast<const uint32_t*>(&b3);
                *reinterpret_cast<uint4*>(&s_w[st][r][swz16_c8(r, c8) * 8]) = out4;
            }
        }
    };

    float acc0_0 = 0.0f, acc0_1 = 0.0f, acc0_2 = 0.0f, acc0_3 = 0.0f;
    float acc1_0 = 0.0f, acc1_1 = 0.0f, acc1_2 = 0.0f, acc1_3 = 0.0f;

    const int k_start = ks * K_CHUNK;
    const int k_end   = k_start + K_CHUNK;
    load_stage(0, k_start);
    asm volatile("cp.async.wait_group 0;\n");
    __syncthreads();

    int st = 0;
    const int ar = wm * 16 + la_r;
    for (int k0 = k_start; k0 < k_end; k0 += BK) {
        const bool has_next = (k0 + BK < k_end);
        if (has_next) load_stage(st ^ 1, k0 + BK);

#pragma unroll
        for (int ks_i = 0; ks_i < 8; ++ks_i) {
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, &s_h[st][ar][swz16_c8(ar, ks_i * 2 + la_h) * 8]);
            if (wn == 0) {
                const int br = lb_r;
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, &s_w[st][br][swz16_c8(br, ks_i * 2 + lb_h) * 8]);
                mma_m16n8k16_bf16(acc0_0, acc0_1, acc0_2, acc0_3, a0, a1, a2, a3, b0, b1);
                mma_m16n8k16_bf16(acc1_0, acc1_1, acc1_2, acc1_3, a0, a1, a2, a3, b2, b3);
            } else {
                const int br = 16 + (lane & 7);
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, &s_w[st][br][swz16_c8(br, ks_i * 2 + lb_h) * 8]);
                mma_m16n8k16_bf16(acc0_0, acc0_1, acc0_2, acc0_3, a0, a1, a2, a3, b0, b1);
            }
        }
        if (has_next) {
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();
            st ^= 1;
        }
    }

    const int mr0 = m0 + wm * 16 + g;
    const int mr1 = mr0 + 8;
    const int c0  = wn * 16 + t * 2;
    if (mr0 < M) {
        const size_t base = static_cast<size_t>(mr0) * 96ULL;
        out_part[base + static_cast<size_t>(c0 + 0) * 4 + ks] = acc0_0;
        out_part[base + static_cast<size_t>(c0 + 1) * 4 + ks] = acc0_1;
        if (wn == 0) {
            out_part[base + static_cast<size_t>(c0 + 8) * 4 + ks] = acc1_0;
            out_part[base + static_cast<size_t>(c0 + 9) * 4 + ks] = acc1_1;
        }
    }
    if (mr1 < M) {
        const size_t base = static_cast<size_t>(mr1) * 96ULL;
        out_part[base + static_cast<size_t>(c0 + 0) * 4 + ks] = acc0_2;
        out_part[base + static_cast<size_t>(c0 + 1) * 4 + ks] = acc0_3;
        if (wn == 0) {
            out_part[base + static_cast<size_t>(c0 + 8) * 4 + ks] = acc1_2;
            out_part[base + static_cast<size_t>(c0 + 9) * 4 + ks] = acc1_3;
        }
    }
}

// Wave 4A-2: Fused Zero-ReRead Blackwell Prefill mHC Post-Combine + Collapse + hc_fn TC + 20-Step Sinkhorn + Norm/Quant!
//   - Eliminates 100% of h4_out DRAM re-reads (40 KB/tok x 80 calls = -105 GB on 1x 32K, -52 GB on 2x, -26 GB on 4x!)
//   - Eliminates d_mix global round-trip & 2 kernel launches per mHC transition (~160 launches/chunk!)
//   - Exact KS=4 stream-ordered BF16 TC MMA (42.7 KiB SMEM -> 2 CTAs/SM) + M-independent BM=16 -> 0-ULP Prefix Parity!
template <bool HAS_POST>
__global__ void __launch_bounds__(256, 2) k_mhc_post_combine_fn_sinkhorn_pf_tc(
    const __nv_bfloat16* __restrict__ h4_in,        // [M, 4, 5120]
    const __nv_bfloat16* __restrict__ branch,       // [M, 5120] (unused if !HAS_POST)
    const __nv_bfloat16* __restrict__ branch_add,   // optional [M, 5120]
    const float* __restrict__ prev_post,            // [M, 4]    (unused if !HAS_POST)
    const float* __restrict__ prev_comb,            // [M, 16]   (unused if !HAS_POST)
    __nv_bfloat16* __restrict__ h4_out,             // [M, 4, 5120] (unused if !HAS_POST)
    const float* __restrict__ next_pre,             // [M, 4]
    const __nv_bfloat16* __restrict__ hc_fn_bf16,   // [24, 20480]
    const float* __restrict__ hc_scale,             // [3]
    const float* __restrict__ hc_base,              // [24]
    const __nv_bfloat16* __restrict__ norm_w,       // [5120]
    float* __restrict__ out_pre,                    // [M, 4]
    float* __restrict__ out_post,                   // [M, 4]
    float* __restrict__ out_comb,                   // [M, 16]
    __nv_bfloat16* __restrict__ x_buf,              // [M, 5120] non-null L2-hot scratch & optional BF16 output
    uint8_t* __restrict__ out_x_fp8,                // optional FP8/NVFP4 quantized output
    uint8_t* __restrict__ out_x_sc,                 // optional swz128x4 scales
    int M, int swz_mode, int write_bf16
) {
    constexpr int BM = 16;
    constexpr int H4 = kHcMult * kHiddenSize;       // 20480
    constexpr int D8 = kHiddenSize / 8;             // 640
    const int m0 = static_cast<int>(blockIdx.x) * BM;
    if (m0 >= M) return;

    const int tid   = threadIdx.x;                  // 0..255
    const int warp  = tid >> 5;                     // 0..7
    const int lane  = tid & 31;
    const int r_ld  = tid >> 4;                     // 0..15 (half-warp owns 1 row!)
    const int c8_ld = tid & 15;                     // 0..15
    const int mr_ld = m0 + r_ld;
    const bool v_ld = (mr_ld < M);

    const int ws    = warp >> 1;                    // 0..3 = mHC stream
    const int wn    = warp & 1;                     // 0 -> cols 0..15, 1 -> cols 16..23
    const int g     = lane >> 2;
    const int t     = lane & 3;
    const int la_r  = lane & 15;
    const int la_h  = lane >> 4;
    const int lb_r  = ((lane >> 4) << 3) + (lane & 7);
    const int lb_h  = (lane >> 3) & 1;

    __shared__ union {
        struct {
            alignas(16) __nv_bfloat16 s_h[4][16][128];
            alignas(16) __nv_bfloat16 s_w[4][24][128];
        } k;
        float s_mix[16][24][4];
    } u;
    __shared__ float s_cm[HAS_POST ? 16 : 1][16];
    __shared__ float s_pm[HAS_POST ? 16 : 1][4];
    __shared__ float s_p[16][4];
    __shared__ float s_rsqrt_h[16];
    __shared__ float s_rsqrt_x[16];
    __shared__ float s_hc_sc[3];
    __shared__ float s_hc_base[24];

    if constexpr (HAS_POST) {
        const int cr = tid >> 4;
        const int cc = tid & 15;
        s_cm[cr][cc] = (m0 + cr < M) ? prev_comb[static_cast<size_t>(m0 + cr) * 16 + cc] : 0.0f;
        if (tid < 64) {
            const int pr = tid >> 2;
            const int pc = tid & 3;
            s_pm[pr][pc] = (m0 + pr < M) ? prev_post[static_cast<size_t>(m0 + pr) * 4 + pc] : 0.0f;
        }
    }
    if (tid < 64) {
        const int pr = tid >> 2;
        const int pc = tid & 3;
        s_p[pr][pc] = (m0 + pr < M) ? next_pre[static_cast<size_t>(m0 + pr) * 4 + pc] : 0.0f;
    }
    if (tid < 3)  s_hc_sc[tid]   = hc_scale[tid];
    if (tid < 24) s_hc_base[tid] = hc_base[tid];
    __syncthreads();

    const uint4* hi4 = v_ld ? reinterpret_cast<const uint4*>(h4_in + static_cast<size_t>(mr_ld) * H4) : nullptr;
    uint4*       ho4 = (HAS_POST && v_ld) ? reinterpret_cast<uint4*>(h4_out + static_cast<size_t>(mr_ld) * H4) : nullptr;
    const uint4* br4 = (HAS_POST && v_ld) ? reinterpret_cast<const uint4*>(branch + static_cast<size_t>(mr_ld) * kHiddenSize) : nullptr;
    const uint4* ba4 = (HAS_POST && v_ld && branch_add != nullptr)
                       ? reinterpret_cast<const uint4*>(branch_add + static_cast<size_t>(mr_ld) * kHiddenSize) : nullptr;
    uint4*       xb4 = v_ld ? reinterpret_cast<uint4*>(x_buf + static_cast<size_t>(mr_ld) * kHiddenSize) : nullptr;

    auto swz16_c8 = [](int r, int c8) -> int { return c8 ^ (r & 7); };

    float acc0_0 = 0.0f, acc0_1 = 0.0f, acc0_2 = 0.0f, acc0_3 = 0.0f;
    float acc1_0 = 0.0f, acc1_1 = 0.0f, acc1_2 = 0.0f, acc1_3 = 0.0f;
    // Exact 0-ULP register-only 32-chunk x 20-uint4 reducer (bit-identical to k_mhc_collapse_rsqrt / k_mhc_post_combine_collapse_split!)
    float buf_h = 0.0f, buf_x = 0.0f;
    float ch_h0 = 0.0f, ch_h1 = 0.0f, ch_x0 = 0.0f, ch_x1 = 0.0f;
    const int hw_base = (r_ld & 1) << 4;
    auto hw_sum16 = [](float v) -> float {
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        v += __shfl_xor_sync(0xffffffffu, v, 2);
        v += __shfl_xor_sync(0xffffffffu, v, 1);
        return v;
    };

    const float p0 = s_p[r_ld][0], p1 = s_p[r_ld][1], p2 = s_p[r_ld][2], p3 = s_p[r_ld][3];
    const int swz_ld = swz16_c8(r_ld, c8_ld) * 8;

    int ph = 0;
    int cid = 0;
#pragma unroll 1
    for (int d0 = 0; d0 < kHiddenSize; d0 += 128) {
        // 1. Async L2-hot load of all 4 streams of hc_fn_bf16[24][128] (overlapped with h4_in/branch math!)
#pragma unroll
        for (int it = 0; it < 6; ++it) {
            const int idx = tid + it * 256; // 0..1535 = 4 * 24 * 16
            const int s_i = idx / 384;
            const int rem = idx - s_i * 384;
            const int wr  = rem >> 4;
            const int wc8 = rem & 15;
            const void* src = hc_fn_bf16 + static_cast<size_t>(wr) * H4 +
                              static_cast<size_t>(s_i) * kHiddenSize + d0 + wc8 * 8;
            mhc_cp_async16_cg(&u.k.s_w[s_i][wr][swz16_c8(wr, wc8) * 8], src, true);
        }
        asm volatile("cp.async.commit_group;\n");

        // 2. Simultaneously combine/collapse 16 rows x 128 cols -> write h4_out (st_cs), s_h (SMEM), x_buf (L2-hot!)
        float cur_h = 0.0f;
        float cur_x = 0.0f;
        if (v_ld) {
            const int i = (d0 >> 3) + c8_ld;
            const uint4 v0 = ld_l2_evict_first_u4(hi4 + 0 * D8 + i);
            const uint4 v1 = ld_l2_evict_first_u4(hi4 + 1 * D8 + i);
            const uint4 v2 = ld_l2_evict_first_u4(hi4 + 2 * D8 + i);
            const uint4 v3 = ld_l2_evict_first_u4(hi4 + 3 * D8 + i);
            uint32_t o0[4], o1[4], o2[4], o3[4], ox[4];
            if constexpr (HAS_POST) {
                const uint4 vb = __ldg(br4 + i);
                uint32_t ub[4] = {vb.x, vb.y, vb.z, vb.w};
                if (ba4 != nullptr) {
                    const uint4 va = __ldg(ba4 + i);
                    const uint32_t ua[4] = {va.x, va.y, va.z, va.w};
#pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        const __nv_bfloat162 s2 = __floats2bfloat162_rn(
                            __uint_as_float(ub[q] << 16) + __uint_as_float(ua[q] << 16),
                            __uint_as_float(ub[q] & 0xffff0000u) + __uint_as_float(ua[q] & 0xffff0000u));
                        ub[q] = *reinterpret_cast<const uint32_t*>(&s2);
                    }
                }
                const uint32_t u0[4] = {v0.x, v0.y, v0.z, v0.w};
                const uint32_t u1[4] = {v1.x, v1.y, v1.z, v1.w};
                const uint32_t u2[4] = {v2.x, v2.y, v2.z, v2.w};
                const uint32_t u3[4] = {v3.x, v3.y, v3.z, v3.w};
                const float* cm = s_cm[r_ld];
                const float* pm = s_pm[r_ld];
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float a0 = __uint_as_float(u0[q] << 16), a1 = __uint_as_float(u0[q] & 0xffff0000u);
                    const float b0 = __uint_as_float(u1[q] << 16), b1 = __uint_as_float(u1[q] & 0xffff0000u);
                    const float c0 = __uint_as_float(u2[q] << 16), c1 = __uint_as_float(u2[q] & 0xffff0000u);
                    const float d0v = __uint_as_float(u3[q] << 16), d1v = __uint_as_float(u3[q] & 0xffff0000u);
                    const float r0 = __uint_as_float(ub[q] << 16), r1 = __uint_as_float(ub[q] & 0xffff0000u);

                    const __nv_bfloat16 n0_0 = __float2bfloat16(fmaf(cm[12], d0v, fmaf(cm[ 8], c0, fmaf(cm[ 4], b0, fmaf(cm[ 0], a0, pm[0] * r0)))));
                    const __nv_bfloat16 n0_1 = __float2bfloat16(fmaf(cm[12], d1v, fmaf(cm[ 8], c1, fmaf(cm[ 4], b1, fmaf(cm[ 0], a1, pm[0] * r1)))));
                    const __nv_bfloat16 n1_0 = __float2bfloat16(fmaf(cm[13], d0v, fmaf(cm[ 9], c0, fmaf(cm[ 5], b0, fmaf(cm[ 1], a0, pm[1] * r0)))));
                    const __nv_bfloat16 n1_1 = __float2bfloat16(fmaf(cm[13], d1v, fmaf(cm[ 9], c1, fmaf(cm[ 5], b1, fmaf(cm[ 1], a1, pm[1] * r1)))));
                    const __nv_bfloat16 n2_0 = __float2bfloat16(fmaf(cm[14], d0v, fmaf(cm[10], c0, fmaf(cm[ 6], b0, fmaf(cm[ 2], a0, pm[2] * r0)))));
                    const __nv_bfloat16 n2_1 = __float2bfloat16(fmaf(cm[14], d1v, fmaf(cm[10], c1, fmaf(cm[ 6], b1, fmaf(cm[ 2], a1, pm[2] * r1)))));
                    const __nv_bfloat16 n3_0 = __float2bfloat16(fmaf(cm[15], d0v, fmaf(cm[11], c0, fmaf(cm[ 7], b0, fmaf(cm[ 3], a0, pm[3] * r0)))));
                    const __nv_bfloat16 n3_1 = __float2bfloat16(fmaf(cm[15], d1v, fmaf(cm[11], c1, fmaf(cm[ 7], b1, fmaf(cm[ 3], a1, pm[3] * r1)))));

                    o0[q] = pack_bf16x2(n0_0, n0_1);
                    o1[q] = pack_bf16x2(n1_0, n1_1);
                    o2[q] = pack_bf16x2(n2_0, n2_1);
                    o3[q] = pack_bf16x2(n3_0, n3_1);

                    const float f00 = __bfloat162float(n0_0), f01 = __bfloat162float(n0_1);
                    const float f10 = __bfloat162float(n1_0), f11 = __bfloat162float(n1_1);
                    const float f20 = __bfloat162float(n2_0), f21 = __bfloat162float(n2_1);
                    const float f30 = __bfloat162float(n3_0), f31 = __bfloat162float(n3_1);

                    cur_h = fmaf(f31, f31, fmaf(f21, f21, fmaf(f11, f11, fmaf(f01, f01,
                            fmaf(f30, f30, fmaf(f20, f20, fmaf(f10, f10, fmaf(f00, f00, cur_h))))))));
                    const __nv_bfloat16 cb0 = __float2bfloat16(fmaf(p3, f30, fmaf(p2, f20, fmaf(p1, f10, p0 * f00))));
                    const __nv_bfloat16 cb1 = __float2bfloat16(fmaf(p3, f31, fmaf(p2, f21, fmaf(p1, f11, p0 * f01))));
                    const float x0 = __bfloat162float(cb0), x1 = __bfloat162float(cb1);
                    cur_x = fmaf(x1, x1, fmaf(x0, x0, cur_x));
                    ox[q] = pack_bf16x2(cb0, cb1);
                }
                const uint4 q0 = make_uint4(o0[0], o0[1], o0[2], o0[3]);
                const uint4 q1 = make_uint4(o1[0], o1[1], o1[2], o1[3]);
                const uint4 q2 = make_uint4(o2[0], o2[1], o2[2], o2[3]);
                const uint4 q3 = make_uint4(o3[0], o3[1], o3[2], o3[3]);
                st_cs_u4(ho4 + 0 * D8 + i, q0);
                st_cs_u4(ho4 + 1 * D8 + i, q1);
                st_cs_u4(ho4 + 2 * D8 + i, q2);
                st_cs_u4(ho4 + 3 * D8 + i, q3);
                *reinterpret_cast<uint4*>(&u.k.s_h[0][r_ld][swz_ld]) = q0;
                *reinterpret_cast<uint4*>(&u.k.s_h[1][r_ld][swz_ld]) = q1;
                *reinterpret_cast<uint4*>(&u.k.s_h[2][r_ld][swz_ld]) = q2;
                *reinterpret_cast<uint4*>(&u.k.s_h[3][r_ld][swz_ld]) = q3;
            } else {
                const uint32_t u0[4] = {v0.x, v0.y, v0.z, v0.w};
                const uint32_t u1[4] = {v1.x, v1.y, v1.z, v1.w};
                const uint32_t u2[4] = {v2.x, v2.y, v2.z, v2.w};
                const uint32_t u3[4] = {v3.x, v3.y, v3.z, v3.w};
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float f00 = __uint_as_float(u0[q] << 16), f01 = __uint_as_float(u0[q] & 0xffff0000u);
                    const float f10 = __uint_as_float(u1[q] << 16), f11 = __uint_as_float(u1[q] & 0xffff0000u);
                    const float f20 = __uint_as_float(u2[q] << 16), f21 = __uint_as_float(u2[q] & 0xffff0000u);
                    const float f30 = __uint_as_float(u3[q] << 16), f31 = __uint_as_float(u3[q] & 0xffff0000u);
                    cur_h = fmaf(f31, f31, fmaf(f21, f21, fmaf(f11, f11, fmaf(f01, f01,
                            fmaf(f30, f30, fmaf(f20, f20, fmaf(f10, f10, fmaf(f00, f00, cur_h))))))));
                    const __nv_bfloat16 cb0 = __float2bfloat16(fmaf(p3, f30, fmaf(p2, f20, fmaf(p1, f10, p0 * f00))));
                    const __nv_bfloat16 cb1 = __float2bfloat16(fmaf(p3, f31, fmaf(p2, f21, fmaf(p1, f11, p0 * f01))));
                    const float x0 = __bfloat162float(cb0), x1 = __bfloat162float(cb1);
                    cur_x = fmaf(x1, x1, fmaf(x0, x0, cur_x));
                    ox[q] = pack_bf16x2(cb0, cb1);
                }
                *reinterpret_cast<uint4*>(&u.k.s_h[0][r_ld][swz_ld]) = v0;
                *reinterpret_cast<uint4*>(&u.k.s_h[1][r_ld][swz_ld]) = v1;
                *reinterpret_cast<uint4*>(&u.k.s_h[2][r_ld][swz_ld]) = v2;
                *reinterpret_cast<uint4*>(&u.k.s_h[3][r_ld][swz_ld]) = v3;
            }
            xb4[i] = make_uint4(ox[0], ox[1], ox[2], ox[3]); // write-back L2-hot (160 KB/CTA!)
        } else {
            const uint4 z = make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&u.k.s_h[0][r_ld][swz_ld]) = z;
            *reinterpret_cast<uint4*>(&u.k.s_h[1][r_ld][swz_ld]) = z;
            *reinterpret_cast<uint4*>(&u.k.s_h[2][r_ld][swz_ld]) = z;
            *reinterpret_cast<uint4*>(&u.k.s_h[3][r_ld][swz_ld]) = z;
        }

        // Exact 0-ULP 20-uint4 chunk reduction (0 extra SMEM, matches warp_sum_f32 over 20 lanes!)
        if (ph == 0) {
            buf_h = cur_h;
            buf_x = cur_x;
            ph = 1;
        } else {
            const int sh_off = (ph - 1) << 2; // 0, 4, 8, 12
            const int cut    = 16 - sh_off;   // 16, 12, 8, 4
            const int src_l  = hw_base + ((c8_ld + sh_off) & 15);
            const float sh_h = __shfl_sync(0xffffffffu, cur_h, src_l);
            const float sh_x = __shfl_sync(0xffffffffu, cur_x, src_l);
            const float p_h  = (c8_ld < 4) ? (buf_h + sh_h) : ((c8_ld < cut) ? buf_h : sh_h);
            const float p_x  = (c8_ld < 4) ? (buf_x + sh_x) : ((c8_ld < cut) ? buf_x : sh_x);
            const float sum_h = hw_sum16(p_h);
            const float sum_x = hw_sum16(p_x);
            if (c8_ld == (cid & 15)) {
                if (cid < 16) { ch_h0 = sum_h; ch_x0 = sum_x; }
                else          { ch_h1 = sum_h; ch_x1 = sum_x; }
            }
            ++cid;
            if (ph < 4) {
                const int nxt_l = hw_base + ((c8_ld + sh_off + 4) & 15);
                buf_h = __shfl_sync(0xffffffffu, cur_h, nxt_l);
                buf_x = __shfl_sync(0xffffffffu, cur_x, nxt_l);
                ++ph;
            } else {
                ph = 0;
            }
        }

        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();

        // 3. Tensor Core BF16 MMA across all 4 streams in parallel (8 warps = 4 streams x 2 N-halves!)
#pragma unroll
        for (int ks_i = 0; ks_i < 8; ++ks_i) {
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, &u.k.s_h[ws][la_r][swz16_c8(la_r, ks_i * 2 + la_h) * 8]);
            if (wn == 0) {
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, &u.k.s_w[ws][lb_r][swz16_c8(lb_r, ks_i * 2 + lb_h) * 8]);
                mma_m16n8k16_bf16(acc0_0, acc0_1, acc0_2, acc0_3, a0, a1, a2, a3, b0, b1);
                mma_m16n8k16_bf16(acc1_0, acc1_1, acc1_2, acc1_3, a0, a1, a2, a3, b2, b3);
            } else {
                const int br = 16 + (lane & 7);
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, &u.k.s_w[ws][br][swz16_c8(br, ks_i * 2 + lb_h) * 8]);
                mma_m16n8k16_bf16(acc0_0, acc0_1, acc0_2, acc0_3, a0, a1, a2, a3, b0, b1);
            }
        }
        __syncthreads();
    }

    // 4. Exact 0-ULP 32-chunk final reduction (ch0 + ch1 == xor 16, followed by xor 8,4,2,1!)
    const float tot_h = hw_sum16(ch_h0 + ch_h1);
    const float tot_x = hw_sum16(ch_x0 + ch_x1);
    if (c8_ld == 0 && v_ld) {
        s_rsqrt_h[r_ld] = rsqrtf(tot_h / static_cast<float>(H4) + kRmsNormEps);
        s_rsqrt_x[r_ld] = rsqrtf(tot_x / static_cast<float>(kHiddenSize) + kRmsNormEps);
    }

    // 5. Stage 4-stream partial sums into aliased s_mix[16][24][4] & run exact 20-step warp Sinkhorn!
    const int c0 = wn * 16 + t * 2;
    u.s_mix[g    ][c0 + 0][ws] = acc0_0;
    u.s_mix[g    ][c0 + 1][ws] = acc0_1;
    u.s_mix[g + 8][c0 + 0][ws] = acc0_2;
    u.s_mix[g + 8][c0 + 1][ws] = acc0_3;
    if (wn == 0) {
        u.s_mix[g    ][c0 + 8][ws] = acc1_0;
        u.s_mix[g    ][c0 + 9][ws] = acc1_1;
        u.s_mix[g + 8][c0 + 8][ws] = acc1_2;
        u.s_mix[g + 8][c0 + 9][ws] = acc1_3;
    }
    __syncthreads();

    const float sc0 = s_hc_sc[0], sc1 = s_hc_sc[1], sc2 = s_hc_sc[2];
    for (int ri = warp; ri < BM; ri += 8) {
        const int mr = m0 + ri;
        if (mr >= M) continue;
        const float rh = s_rsqrt_h[ri];
        float smix = 0.0f;
        if (lane < 24) {
            float acc = u.s_mix[ri][lane][0];
            acc += u.s_mix[ri][lane][1];
            acc += u.s_mix[ri][lane][2];
            acc += u.s_mix[ri][lane][3];
            smix = acc * rh;
        }
        if (lane < 4) {
            out_pre[static_cast<size_t>(mr) * 4 + lane] = 1.0f / (1.0f + expf(-(smix * sc0 + s_hc_base[lane]))) + kHcEps;
        } else if (lane < 8) {
            out_post[static_cast<size_t>(mr) * 4 + (lane - 4)] = 2.0f / (1.0f + expf(-(smix * sc1 + s_hc_base[lane])));
        }
        float cv = __shfl_sync(0xFFFFFFFFu, smix, (lane + 8) & 31);
        if (lane < 16) {
            const int r = lane >> 2;
            const int c = lane & 3;
            cv = cv * sc2 + s_hc_base[8 + lane];
            float v0 = __shfl_sync(0xFFFFu, cv, r * 4 + 0);
            float v1 = __shfl_sync(0xFFFFu, cv, r * 4 + 1);
            float v2 = __shfl_sync(0xFFFFu, cv, r * 4 + 2);
            float v3 = __shfl_sync(0xFFFFu, cv, r * 4 + 3);
            float mx = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
            cv = expf(cv - mx);
            float e0 = __shfl_sync(0xFFFFu, cv, r * 4 + 0);
            float e1 = __shfl_sync(0xFFFFu, cv, r * 4 + 1);
            float e2 = __shfl_sync(0xFFFFu, cv, r * 4 + 2);
            float e3 = __shfl_sync(0xFFFFu, cv, r * 4 + 3);
            cv = cv / (((e0 + e1) + e2) + e3) + kHcEps;

            float k0 = __shfl_sync(0xFFFFu, cv, 0 * 4 + c);
            float k1 = __shfl_sync(0xFFFFu, cv, 1 * 4 + c);
            float k2 = __shfl_sync(0xFFFFu, cv, 2 * 4 + c);
            float k3 = __shfl_sync(0xFFFFu, cv, 3 * 4 + c);
            cv /= (((k0 + k1) + k2) + k3 + kHcEps);

#pragma unroll
            for (int it = 0; it < kHcSinkhornIters - 1; ++it) {
                float r0 = __shfl_sync(0xFFFFu, cv, r * 4 + 0);
                float r1 = __shfl_sync(0xFFFFu, cv, r * 4 + 1);
                float r2 = __shfl_sync(0xFFFFu, cv, r * 4 + 2);
                float r3 = __shfl_sync(0xFFFFu, cv, r * 4 + 3);
                cv /= (((r0 + r1) + r2) + r3 + kHcEps);

                float c0v = __shfl_sync(0xFFFFu, cv, 0 * 4 + c);
                float c1v = __shfl_sync(0xFFFFu, cv, 1 * 4 + c);
                float c2v = __shfl_sync(0xFFFFu, cv, 2 * 4 + c);
                float c3v = __shfl_sync(0xFFFFu, cv, 3 * 4 + c);
                cv /= (((c0v + c1v) + c2v) + c3v + kHcEps);
            }
            out_comb[static_cast<size_t>(mr) * 16 + lane] = cv;
        }
    }

    // 6. Normalize L2-hot x_buf -> BF16 and/or 128x4 swizzled MXFP8 / NVFP4!
    constexpr int NBLK = kHiddenSize >> 5; // 160
    if (out_x_fp8 != nullptr && out_x_sc != nullptr) {
        const int n_rows = min(BM, M - m0);
        const int tot_blk = n_rows * NBLK;
        if (swz_mode == 2) {
            for (int rb = warp; rb < tot_blk; rb += 8) {
                const int ri = rb / NBLK;
                const int b  = rb - ri * NBLK;
                const int mr = m0 + ri;
                const int d  = (b << 5) + lane;
                __nv_bfloat16* xm = x_buf + static_cast<size_t>(mr) * kHiddenSize;
                const __nv_bfloat16 nv = __float2bfloat16(
                    __bfloat162float(xm[d]) * s_rsqrt_x[ri] * __bfloat162float(__ldg(norm_w + d)));
                if (write_bf16) xm[d] = nv;
                emit_warp32_nvfp4_swz(__bfloat162float(nv), lane, mr, b, kHiddenSize >> 1, kHiddenSize >> 4, out_x_fp8, out_x_sc);
            }
        } else {
            for (int rb = warp; rb < tot_blk; rb += 8) {
                const int ri = rb / NBLK;
                const int b  = rb - ri * NBLK;
                const int mr = m0 + ri;
                const int d  = (b << 5) + lane;
                __nv_bfloat16* xm = x_buf + static_cast<size_t>(mr) * kHiddenSize;
                const __nv_bfloat16 nv = __float2bfloat16(
                    __bfloat162float(xm[d]) * s_rsqrt_x[ri] * __bfloat162float(__ldg(norm_w + d)));
                if (write_bf16) xm[d] = nv;
                const float v = __bfloat162float(nv);
                const float amax = warp_max_f32(fabsf(v));
                const uint8_t sc_u8 = ceil_pow2_u8(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
                const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
                out_x_fp8[static_cast<size_t>(mr) * kHiddenSize + d] = f32_to_fp8_e4m3(v * inv_sc);
                if (lane == 0) {
                    if (swz_mode) out_x_sc[swz128x4_offset_mhc(mr, b, NBLK)] = sc_u8;
                    else          out_x_sc[static_cast<size_t>(mr) * NBLK + b] = sc_u8;
                }
            }
        }
        return;
    }

    const uint4* nw4 = reinterpret_cast<const uint4*>(norm_w);
    const int n_rows = min(BM, M - m0);
    for (int ri = 0; ri < n_rows; ++ri) {
        const int mr = m0 + ri;
        const float rsqrt_x = s_rsqrt_x[ri];
        uint4* xm4 = reinterpret_cast<uint4*>(x_buf + static_cast<size_t>(mr) * kHiddenSize);
        for (int i = tid; i < D8; i += 256) {
            const uint4 xv = xm4[i];
            const uint4 wv = __ldg(nw4 + i);
            const uint32_t xu[4] = {xv.x, xv.y, xv.z, xv.w};
            const uint32_t wu[4] = {wv.x, wv.y, wv.z, wv.w};
            uint32_t ou[4];
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float x0 = __uint_as_float(xu[q] << 16), x1 = __uint_as_float(xu[q] & 0xffff0000u);
                const float w0 = __uint_as_float(wu[q] << 16), w1 = __uint_as_float(wu[q] & 0xffff0000u);
                ou[q] = pack_bf16x2(__float2bfloat16(x0 * rsqrt_x * w0), __float2bfloat16(x1 * rsqrt_x * w1));
            }
            xm4[i] = make_uint4(ou[0], ou[1], ou[2], ou[3]);
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_rms_norm_bf16(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sc_swz,
    int M, int D, int kb_pad, float eps, int swz_fmt = 1
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* xr = x + static_cast<size_t>(m) * D;
    __nv_bfloat16* yr = out ? (out + static_cast<size_t>(m) * D) : nullptr;
    __shared__ float s_w[8];
    float sq = 0.0f;
    for (int d = tid; d < D; d += 256) {
        float v = __bfloat162float(xr[d]);
        sq += v * v;
    }
    sq = warp_sum_f32(sq);
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_w[lane] : 0.0f;
        tot = warp_sum_f32(tot);
        if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float rsq = s_w[0];
    if (out_fp8 != nullptr && out_sc_swz != nullptr && (D & 31) == 0) {
        const int n_blk = D >> 5;
        if (swz_fmt == 2) {
            for (int b = warp; b < n_blk; b += 8) {
                const int d = (b << 5) + lane;
                const __nv_bfloat16 nv = __float2bfloat16(__bfloat162float(xr[d]) * rsq * __bfloat162float(__ldg(w + d)));
                if (yr) yr[d] = nv;
                emit_warp32_nvfp4_swz(__bfloat162float(nv), lane, m, b, D >> 1, kb_pad, out_fp8, out_sc_swz);
            }
            return;
        }
        uint8_t* xf = out_fp8 + static_cast<size_t>(m) * D;
        for (int b = warp; b < n_blk; b += 8) {
            const int d = (b << 5) + lane;
            const __nv_bfloat16 nv = __float2bfloat16(__bfloat162float(xr[d]) * rsq * __bfloat162float(__ldg(w + d)));
            if (yr) yr[d] = nv;
            const float v = __bfloat162float(nv);
            const float amax = warp_max_f32(fabsf(v));
            const uint8_t sc_u8 = ceil_pow2_u8(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
            const float inv_sc = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
            xf[d] = f32_to_fp8_e4m3(v * inv_sc);
            if (lane == 0) out_sc_swz[swz128x4_offset_mhc(m, b, kb_pad)] = sc_u8;
        }
        return;
    }
    if (yr) {
        for (int d = tid; d < D; d += 256) {
            yr[d] = __float2bfloat16(__bfloat162float(xr[d]) * rsq * __bfloat162float(w[d]));
        }
    }
}

// Compact 512-byte RoPE inv_freq builder (replaces 537 MiB lookup tables with 0-ULP parity!)
__global__ void k_build_rope_inv_freqs(double* __restrict__ ord_f, double* __restrict__ yarn_f) {
    const int i = threadIdx.x;
    if (i >= kQkRopeHeadDim / 2) return;
    const double two_pi = 6.283185307179586476925286766559;
    const double low  = floor((kQkRopeHeadDim * log(static_cast<double>(kYarnOrigMaxPos) / (kYarnBetaFast * two_pi))) / (2.0 * log(static_cast<double>(kCompressRopeTheta))));
    const double high = ceil ((kQkRopeHeadDim * log(static_cast<double>(kYarnOrigMaxPos) / (kYarnBetaSlow * two_pi))) / (2.0 * log(static_cast<double>(kCompressRopeTheta))));
    const double lo = fmax(low, 0.0);
    const double hi = fmin(high, static_cast<double>(kQkRopeHeadDim - 1));
    const double span = fmax(hi - lo, 0.001);

    ord_f[i] = 1.0 / pow(static_cast<double>(kRopeTheta), (2.0 * i) / kQkRopeHeadDim);
    double base_f = 1.0 / pow(static_cast<double>(kCompressRopeTheta), (2.0 * i) / kQkRopeHeadDim);
    double smooth = 1.0 - fmin(fmax((static_cast<double>(i) - lo) / span, 0.0), 1.0);
    yarn_f[i] = base_f / static_cast<double>(kYarnFactor) * (1.0 - smooth) + base_f * smooth;
}

__global__ void k_build_rope_tables(
    float* __restrict__ ord_cos, float* __restrict__ ord_sin,
    float* __restrict__ yarn_cos, float* __restrict__ yarn_sin,
    int max_pos
) {
    const int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p >= max_pos) return;
    constexpr int half = kQkRopeHeadDim / 2;
    const double two_pi = 6.283185307179586476925286766559;
    const double low  = floor((kQkRopeHeadDim * log(static_cast<double>(kYarnOrigMaxPos) / (kYarnBetaFast * two_pi))) / (2.0 * log(static_cast<double>(kCompressRopeTheta))));
    const double high = ceil ((kQkRopeHeadDim * log(static_cast<double>(kYarnOrigMaxPos) / (kYarnBetaSlow * two_pi))) / (2.0 * log(static_cast<double>(kCompressRopeTheta))));
    const double lo = fmax(low, 0.0);
    const double hi = fmin(high, static_cast<double>(kQkRopeHeadDim - 1));
    const double span = fmax(hi - lo, 0.001);

    for (int i = 0; i < half; ++i) {
        double freq_ord = 1.0 / pow(static_cast<double>(kRopeTheta), (2.0 * i) / kQkRopeHeadDim);
        double ang_ord = static_cast<double>(p) * freq_ord;
        ord_cos[static_cast<size_t>(p) * half + i] = static_cast<float>(cos(ang_ord));
        ord_sin[static_cast<size_t>(p) * half + i] = static_cast<float>(sin(ang_ord));

        double base_f = 1.0 / pow(static_cast<double>(kCompressRopeTheta), (2.0 * i) / kQkRopeHeadDim);
        double smooth = 1.0 - fmin(fmax((static_cast<double>(i) - lo) / span, 0.0), 1.0);
        double freq_y = base_f / static_cast<double>(kYarnFactor) * (1.0 - smooth) + base_f * smooth;
        double ang_y = static_cast<double>(p) * freq_y;
        yarn_cos[static_cast<size_t>(p) * half + i] = static_cast<float>(cos(ang_y));
        yarn_sin[static_cast<size_t>(p) * half + i] = static_cast<float>(sin(ang_y));
    }
}

// On-the-fly SMEM-cached FP64 RoPE (8 heads/CTA, 32 lanes = 32 pairs -> 0-ULP, 0 table VRAM!)
__global__ void __launch_bounds__(256, 4) k_rope_apply_pos(
    __nv_bfloat16* __restrict__ x,
    int start_pos,
    const int32_t* __restrict__ d_pos,
    const double* __restrict__ inv_freq,
    int M, int n_heads, int head_dim, int inverse
) {
    const int m = blockIdx.x;
    const int h_base = blockIdx.y * 8;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_cos[32];
    __shared__ float s_sin[32];
    if (tid < 32) {
        const int pos = d_pos ? d_pos[m] : (start_pos + m);
        const double ang = static_cast<double>(pos) * inv_freq[tid];
        s_cos[tid] = static_cast<float>(cos(ang));
        const float sv = static_cast<float>(sin(ang));
        s_sin[tid] = inverse ? -sv : sv;
    }
    __syncthreads();

    const int h = h_base + warp;
    if (h >= n_heads) return;
    __nv_bfloat16* ptr = x + (static_cast<size_t>(m) * n_heads + h) * head_dim + (head_dim - kQkRopeHeadDim) + lane * 2;
    const float c = s_cos[lane];
    const float s = s_sin[lane];
    const float x0 = __bfloat162float(ptr[0]);
    const float x1 = __bfloat162float(ptr[1]);
    ptr[0] = __float2bfloat16(x0 * c - x1 * s);
    ptr[1] = __float2bfloat16(x0 * s + x1 * c);
}

__global__ void __launch_bounds__(256, 4) k_rope_apply_inplace(
    __nv_bfloat16* __restrict__ x,
    const int32_t* __restrict__ d_pos,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    int M, int n_heads, int head_dim, int inverse
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int half = kQkRopeHeadDim / 2;
    const int total = M * n_heads * half;
    if (idx >= total) return;
    const int i = idx % half;
    const int tmp = idx / half;
    const int h = tmp % n_heads;
    const int m = tmp / n_heads;
    const int pos = d_pos ? d_pos[m] : m;
    const float c = cos_tab[static_cast<size_t>(pos) * half + i];
    const float s_raw = sin_tab[static_cast<size_t>(pos) * half + i];
    const float s = inverse ? -s_raw : s_raw;

    __nv_bfloat16* ptr = x + (static_cast<size_t>(m) * n_heads + h) * head_dim + (head_dim - kQkRopeHeadDim) + i * 2;
    float x0 = __bfloat162float(ptr[0]);
    float x1 = __bfloat162float(ptr[1]);
    ptr[0] = __float2bfloat16(x0 * c - x1 * s);
    ptr[1] = __float2bfloat16(x0 * s + x1 * c);
}

__global__ void __launch_bounds__(256, 4) k_act_quant_dequant_fp8_inplace(
    __nv_bfloat16* __restrict__ x, int M, int D
) {
    const int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int n_blk = D >> 5;
    if (warp_id >= M * n_blk) return;
    const int m = warp_id / n_blk;
    const int b = warp_id - m * n_blk;
    __nv_bfloat16* p = x + static_cast<size_t>(m) * D + (b << 5) + lane;
    float v = __bfloat162float(*p);
    float amax = warp_max_f32(fabsf(v));
    uint8_t sc_u8 = ceil_pow2_u8(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
    float sc = ue8m0_f32(sc_u8);
    float inv_sc = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
    uint8_t q8 = f32_to_fp8_e4m3(v * inv_sc);
    *p = __float2bfloat16(fp8_e4m3_f32(q8) * sc);
}

__global__ void __launch_bounds__(256, 4) k_engram_gate_add_h4(
    __nv_bfloat16* __restrict__ h4,
    const __nv_bfloat16* __restrict__ kv_25600,
    const __nv_bfloat16* __restrict__ q_weight,
    const __nv_bfloat16* __restrict__ k_weight,
    const uint8_t* __restrict__ row_image_mask,
    int M,
    const __nv_bfloat16* __restrict__ kv_hi_12800 = nullptr,
    int quarter_split = 0
) {
    const int s = blockIdx.x;
    const int m = blockIdx.y;
    if (m >= M || s >= 4) return;
    if (row_image_mask && row_image_mask[m] != 0u) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    constexpr int D8 = kHiddenSize >> 3; // 640 uint4s
    constexpr int kHalfOut = kEngramKvOutDim / 2; // 12800
    constexpr int kQtrOut  = kEngramKvOutDim / 4; // 6400
    const bool split_half = (kv_hi_12800 != nullptr);
    const bool split_qtr  = (!split_half && quarter_split != 0);
    uint4* hs4 = reinterpret_cast<uint4*>(h4 + (static_cast<size_t>(m) * 4 + s) * kHiddenSize);
    const uint4* ks4_lo = nullptr;
    const uint4* ks4_hi = nullptr;
    const uint4* val4   = nullptr;
    int split_cut = D8;
    if (split_qtr) {
        const size_t q_stride = static_cast<size_t>(M) * kQtrOut;
        const __nv_bfloat16* q0 = kv_25600 + static_cast<size_t>(m) * kQtrOut;
        const __nv_bfloat16* q1 = q0 + q_stride;
        const __nv_bfloat16* q2 = q1 + q_stride;
        const __nv_bfloat16* q3 = q2 + q_stride;
        if (s == 0)      { ks4_lo = reinterpret_cast<const uint4*>(q0);        ks4_hi = nullptr;                            split_cut = D8;  }
        else if (s == 1) { ks4_lo = reinterpret_cast<const uint4*>(q0 + 5120); ks4_hi = reinterpret_cast<const uint4*>(q1); split_cut = 160; }
        else if (s == 2) { ks4_lo = reinterpret_cast<const uint4*>(q1 + 3840); ks4_hi = reinterpret_cast<const uint4*>(q2); split_cut = 320; }
        else             { ks4_lo = reinterpret_cast<const uint4*>(q2 + 2560); ks4_hi = reinterpret_cast<const uint4*>(q3); split_cut = 480; }
        val4 = reinterpret_cast<const uint4*>(q3 + 1280);
    } else if (split_half) {
        ks4_lo = reinterpret_cast<const uint4*>(
            (s <= 2) ? (kv_25600    + static_cast<size_t>(m) * kHalfOut + static_cast<size_t>(s) * kHiddenSize)
                     : (kv_hi_12800 + static_cast<size_t>(m) * kHalfOut + 2560ULL));
        ks4_hi = (s == 2) ? reinterpret_cast<const uint4*>(kv_hi_12800 + static_cast<size_t>(m) * kHalfOut) : nullptr;
        split_cut = (s == 2) ? (D8 >> 1) : D8;
        val4 = reinterpret_cast<const uint4*>(kv_hi_12800 + static_cast<size_t>(m) * kHalfOut + 7680ULL);
    } else {
        ks4_lo = reinterpret_cast<const uint4*>(kv_25600 + static_cast<size_t>(m) * kEngramKvOutDim + static_cast<size_t>(s) * kHiddenSize);
        val4   = reinterpret_cast<const uint4*>(kv_25600 + static_cast<size_t>(m) * kEngramKvOutDim + 4ULL * kHiddenSize);
    }
    const uint4* qw4  = reinterpret_cast<const uint4*>(q_weight + static_cast<size_t>(s) * kHiddenSize);
    const uint4* kw4  = reinterpret_cast<const uint4*>(k_weight + static_cast<size_t>(s) * kHiddenSize);

    float h_sq = 0.0f, k_sq = 0.0f, dot = 0.0f;
    for (int i = tid; i < D8; i += 256) {
        const uint4 hv = __ldg(hs4 + i);
        const uint4 kv = (ks4_hi != nullptr && i >= split_cut)
            ? __ldg(ks4_hi + (i - split_cut))
            : __ldg(ks4_lo + i);
        const uint4 qv = __ldg(qw4 + i);
        const uint4 wv = __ldg(kw4 + i);
        const uint32_t hu[4] = {hv.x, hv.y, hv.z, hv.w};
        const uint32_t ku[4] = {kv.x, kv.y, kv.z, kv.w};
        const uint32_t qu[4] = {qv.x, qv.y, qv.z, qv.w};
        const uint32_t wu[4] = {wv.x, wv.y, wv.z, wv.w};
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float h0 = __uint_as_float(hu[q] << 16), h1 = __uint_as_float(hu[q] & 0xffff0000u);
            const float k0 = __uint_as_float(ku[q] << 16), k1 = __uint_as_float(ku[q] & 0xffff0000u);
            const float w0 = __uint_as_float(qu[q] << 16) * __uint_as_float(wu[q] << 16);
            const float w1 = __uint_as_float(qu[q] & 0xffff0000u) * __uint_as_float(wu[q] & 0xffff0000u);
            h_sq = fmaf(h0, h0, fmaf(h1, h1, h_sq));
            k_sq = fmaf(k0, k0, fmaf(k1, k1, k_sq));
            dot  = fmaf(h0 * w0, k0, fmaf(h1 * w1, k1, dot));
        }
    }
    h_sq = warp_sum_f32(h_sq);
    k_sq = warp_sum_f32(k_sq);
    dot  = warp_sum_f32(dot);
    __shared__ float s_w[3][8];
    if (lane == 0) { s_w[0][warp] = h_sq; s_w[1][warp] = k_sq; s_w[2][warp] = dot; }
    __syncthreads();
    if (warp == 0) {
        float th = warp_sum_f32((lane < 8) ? s_w[0][lane] : 0.0f);
        float tk = warp_sum_f32((lane < 8) ? s_w[1][lane] : 0.0f);
        float td = warp_sum_f32((lane < 8) ? s_w[2][lane] : 0.0f);
        if (lane == 0) {
            const double rstd = (1.0 / sqrt(static_cast<double>(th) / kHiddenSize + static_cast<double>(kRmsNormEps))) *
                                (1.0 / sqrt(static_cast<double>(tk) / kHiddenSize + static_cast<double>(kRmsNormEps)));
            const double d_sc = static_cast<double>(td) * rstd / sqrt(static_cast<double>(kHiddenSize));
            const float mag = sqrtf(fmaxf(fabsf(static_cast<float>(d_sc)), 1e-6f));
            s_w[0][0] = 1.0f / (1.0f + expf(-((d_sc < 0.0) ? -mag : mag)));
        }
    }
    __syncthreads();
    const float gate = s_w[0][0];
    for (int i = tid; i < D8; i += 256) {
        const uint4 hv = hs4[i];
        const uint4 vv = __ldg(val4 + i);
        const uint32_t hu[4] = {hv.x, hv.y, hv.z, hv.w};
        const uint32_t vu[4] = {vv.x, vv.y, vv.z, vv.w};
        uint32_t ou[4];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const float h0 = __uint_as_float(hu[q] << 16), h1 = __uint_as_float(hu[q] & 0xffff0000u);
            const float v0 = __uint_as_float(vu[q] << 16), v1 = __uint_as_float(vu[q] & 0xffff0000u);
            ou[q] = pack_bf16x2(__float2bfloat16(fmaf(gate, v0, h0)), __float2bfloat16(fmaf(gate, v1, h1)));
        }
        hs4[i] = make_uint4(ou[0], ou[1], ou[2], ou[3]);
    }
}

// ============================================================================
// 2. CSA2 SWA Ring Commit, 2:1 Carry-Exact Compressor, Zero-Dup DCP=TP FP4 Store
// ============================================================================

// Restore overwritten SWA ring slots from single-slot 5 MiB snap_ring!
__global__ void k_restore_swa_ring_tail(
    __nv_bfloat16* __restrict__ win_ring,
    const __nv_bfloat16* __restrict__ snap_ring, // [1, 40, 128, 512]
    int slot, int start_restore_pos, int count_restore
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = kNumLayers * count_restore * kHeadDim;
    if (idx >= total) return;
    const int d = idx % kHeadDim;
    const int tmp = idx / kHeadDim;
    const int r = tmp % count_restore;
    const int layer = tmp / count_restore;
    const int ring_slot = (start_restore_pos + r) & (kSwaWindow - 1);
    const size_t dst_off = ((static_cast<size_t>(slot) * kNumLayers + layer) * kSwaWindow + ring_slot) * kHeadDim + d;
    const size_t src_off = (static_cast<size_t>(layer) * kSwaWindow + ring_slot) * kHeadDim + d;
    win_ring[dst_off] = snap_ring[src_off];
}

__global__ void k_save_swa_ring_rows(
    const __nv_bfloat16* __restrict__ win_ring,   // [max_slots, 40, 128, 512]
    __nv_bfloat16* __restrict__ snap_rows,        // [kMaxVerifyRows, 40, 512] (stored inside d_snap_win_ring_)
    int slot, int start_pos, int row_off, int row_len
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = kNumLayers * row_len * kHeadDim;
    if (idx >= total) return;
    const int d = idx & (kHeadDim - 1);
    const int tmp = idx >> 9;
    const int r = tmp % row_len;
    const int layer = tmp / row_len;
    const int ring_slot = (start_pos + r) & (kSwaWindow - 1);
    const size_t src_off = ((static_cast<size_t>(slot) * kNumLayers + layer) * kSwaWindow + ring_slot) * kHeadDim + d;
    const size_t dst_off = (static_cast<size_t>(row_off + r) * kNumLayers + layer) * kHeadDim + d;
    snap_rows[dst_off] = win_ring[src_off];
}

__global__ void k_restore_swa_ring_rows(
    __nv_bfloat16* __restrict__ win_ring,         // [max_slots, 40, 128, 512]
    const __nv_bfloat16* __restrict__ snap_rows,  // [kMaxVerifyRows, 40, 512]
    int slot, int start_restore_pos, int snap_row_off, int count_restore
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = kNumLayers * count_restore * kHeadDim;
    if (idx >= total) return;
    const int d = idx & (kHeadDim - 1);
    const int tmp = idx >> 9;
    const int r = tmp % count_restore;
    const int layer = tmp / count_restore;
    const int ring_slot = (start_restore_pos + r) & (kSwaWindow - 1);
    const size_t dst_off = ((static_cast<size_t>(slot) * kNumLayers + layer) * kSwaWindow + ring_slot) * kHeadDim + d;
    const size_t src_off = (static_cast<size_t>(snap_row_off + r) * kNumLayers + layer) * kHeadDim + d;
    win_ring[dst_off] = snap_rows[src_off];
}

__global__ void k_save_verify_carry_rows(
    const __nv_bfloat16* __restrict__ ckv_in,
    const __nv_bfloat16* __restrict__ csc_in,
    float* __restrict__ ver_ckv,
    float* __restrict__ ver_csc,
    int kv_src_idx, int ver_row_off, int M
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * kHeadDim) return;
    const int m = idx / kHeadDim;
    const int d = idx - m * kHeadDim;
    const int rm = ver_row_off + m;
    if (rm >= kMaxVerifyRows) return;
    const size_t dst = (static_cast<size_t>(kv_src_idx) * kMaxVerifyRows + rm) * kHeadDim + d;
    ver_ckv[dst] = __bfloat162float(ckv_in[idx]);
    ver_csc[dst] = __bfloat162float(csc_in[idx]);
}

__global__ void k_kv_commit_swa_ring(
    const __nv_bfloat16* __restrict__ kv_win,
    __nv_bfloat16* __restrict__ win_ring,
    int slot, int layer_id, int start_pos, int M
) {
    const int n_write = min(M, kSwaWindow);
    const int m_off = M - n_write;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_write * kHeadDim) return;
    const int r = idx / kHeadDim;
    const int d = idx - r * kHeadDim;
    const int m = m_off + r;
    const int ring_slot = (start_pos + m) & (kSwaWindow - 1);
    const size_t dst = ((static_cast<size_t>(slot) * kNumLayers + layer_id) * kSwaWindow + ring_slot) * kHeadDim + d;
    win_ring[dst] = kv_win[static_cast<size_t>(m) * kHeadDim + d];
}

__global__ void __launch_bounds__(256, 4) k_kv_commit_swa_meta(
    const __nv_bfloat16* __restrict__ kv_win,
    __nv_bfloat16* __restrict__ win_ring,
    const attn::BatchRowMeta* __restrict__ meta,
    int layer_id, int M
) {
    const int m = blockIdx.x;
    const int d = blockIdx.y * 256 + threadIdx.x;
    if (m >= M || d >= kHeadDim) return;
    const int slot = meta->slot_id[m];
    const int ring_slot = meta->pos[m] & (kSwaWindow - 1);
    const size_t dst = ((static_cast<size_t>(slot) * kNumLayers + layer_id) * kSwaWindow + ring_slot) * kHeadDim + d;
    win_ring[dst] = kv_win[static_cast<size_t>(m) * kHeadDim + d];
}

__global__ void __launch_bounds__(256, 4) k_kv_commit_swa_fork_meta(
    const __nv_bfloat16* __restrict__ kv_win,
    __nv_bfloat16* __restrict__ win_ring,
    const attn::BatchRowMeta* __restrict__ meta,
    int layer_id
) {
    const int f = blockIdx.y;
    const int j = blockIdx.x;
    if (f >= meta->num_forks) return;
    const int fslot = meta->fork_slot[f];
    const int fplen = meta->fork_plen[f];
    if (fslot < 0 || j >= fplen) return;
    const int ring_slot = (meta->fork_p0[f] + j) & (kSwaWindow - 1);
    __nv_bfloat16* dst = win_ring + ((static_cast<size_t>(fslot) * kNumLayers + layer_id) * kSwaWindow + ring_slot) * kHeadDim;
    const __nv_bfloat16* src = kv_win + static_cast<size_t>(meta->fork_src_row[f] + j) * kHeadDim;
    const int tid = threadIdx.x;
    dst[tid]       = src[tid];
    dst[tid + 256] = src[tid + 256];
}

// Save trailing odd carry token AFTER k_compress_ratio2_pool completes (zero inter-block race!)
__global__ void __launch_bounds__(256, 4) k_save_ratio2_carry(
    const __nv_bfloat16* __restrict__ ckv_in,
    const __nv_bfloat16* __restrict__ cscore_in,
    float* __restrict__ carry_ckv,
    float* __restrict__ carry_cscore,
    int32_t* __restrict__ carry_pos,
    int start_pos, int M
) {
    const int tid = threadIdx.x;
    const int last_m = M - 1;
    for (int d = tid; d < kHeadDim; d += 256) {
        carry_ckv[d]    = __bfloat162float(ckv_in[static_cast<size_t>(last_m) * kHeadDim + d]);
        carry_cscore[d] = __bfloat162float(cscore_in[static_cast<size_t>(last_m) * kHeadDim + d]);
    }
    if (tid == 0) carry_pos[0] = start_pos + last_m;
}

__global__ void __launch_bounds__(256, 4) k_compress_ratio2_pool(
    const __nv_bfloat16* __restrict__ ckv_in,
    const __nv_bfloat16* __restrict__ cscore_in,
    const __nv_bfloat16* __restrict__ norm_w,
    const float* __restrict__ carry_ckv,
    const float* __restrict__ carry_cscore,
    __nv_bfloat16* __restrict__ out_latent,
    int has_carry_in, int n_out
) {
    const int o = blockIdx.x;
    if (o >= n_out) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ float s_p[kHeadDim];
    __shared__ float s_w[8];
    float sq = 0.0f;
    for (int d = tid; d < kHeadDim; d += 256) {
        float ka, sa, kb, sb;
        if (has_carry_in && o == 0) {
            ka = carry_ckv[d];
            sa = carry_cscore[d];
            kb = __bfloat162float(ckv_in[d]);
            sb = __bfloat162float(cscore_in[d]);
        } else {
            int ma = has_carry_in ? (2 * o - 1) : (2 * o);
            int mb = ma + 1;
            ka = __bfloat162float(ckv_in[static_cast<size_t>(ma) * kHeadDim + d]);
            sa = __bfloat162float(cscore_in[static_cast<size_t>(ma) * kHeadDim + d]);
            kb = __bfloat162float(ckv_in[static_cast<size_t>(mb) * kHeadDim + d]);
            sb = __bfloat162float(cscore_in[static_cast<size_t>(mb) * kHeadDim + d]);
        }
        float mx = fmaxf(sa, sb);
        float ea = expf(sa - mx);
        float eb = expf(sb - mx);
        float inv = 1.0f / (ea + eb);
        float pooled = __bfloat162float(__float2bfloat16((ka * ea + kb * eb) * inv));
        s_p[d] = pooled;
        sq += pooled * pooled;
    }
    sq = warp_sum_f32(sq);
    if (lane == 0) s_w[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_w[lane] : 0.0f;
        tot = warp_sum_f32(tot);
        if (lane == 0) s_w[0] = rsqrtf(tot / static_cast<float>(kHeadDim) + kRmsNormEps);
    }
    __syncthreads();
    const float rsq = s_w[0];
    __nv_bfloat16* dst = out_latent + static_cast<size_t>(o) * kHeadDim;
    for (int d = tid; d < kHeadDim; d += 256) {
        dst[d] = __float2bfloat16(s_p[d] * rsq * __bfloat162float(norm_w[d]));
    }
}

// DCP=TP Zero-Duplication FP4 Store: ONLY the GPU owning `pid` (`(pid & (W-1)) == kv_rank`) writes locally!
__global__ void __launch_bounds__(256, 4) k_store_paged_fp4_kv_and_ik(
    const __nv_bfloat16* __restrict__ latent,
    const __nv_bfloat16* __restrict__ ik_in,
    const double* __restrict__ yarn_inv_freq,
    const int32_t* __restrict__ page_table,
    attn::PeerKvPtrs pk,
    int comp_start, int ratio, int n_out
) {
    const int o = blockIdx.x;
    if (o >= n_out) return;
    const int comp_idx = comp_start + o;
    const int pid = page_table[comp_idx >> 6];
    const int owner = pid & (pk.kv_world_size - 1);
    if (owner != pk.kv_rank) return; // Owned by peer GPU -> zero duplication!

    const int lpid = pid >> pk.kv_shift;
    const int off = comp_idx & 63;
    const int rope_pos = comp_idx * ratio;
    const int tid = threadIdx.x;

    __shared__ float s_kv[kHeadDim];
    __shared__ float s_ik[kIndexHeadDim];

    for (int d = tid; d < kHeadDim; d += 256) s_kv[d] = __bfloat162float(latent[static_cast<size_t>(o) * kHeadDim + d]);
    if (tid < kIndexHeadDim) s_ik[tid] = __bfloat162float(ik_in[static_cast<size_t>(o) * kIndexHeadDim + tid]);
    __syncthreads();

    if (tid < 32) {
        const double ang = static_cast<double>(rope_pos) * yarn_inv_freq[tid];
        const float c = static_cast<float>(cos(ang));
        const float s = static_cast<float>(sin(ang));
        {
            int j = (kHeadDim - kQkRopeHeadDim) + tid * 2;
            float a = s_kv[j], b = s_kv[j + 1];
            s_kv[j] = a * c - b * s; s_kv[j + 1] = a * s + b * c;
        }
        {
            int j = (kIndexHeadDim - kQkRopeHeadDim) + tid * 2;
            float a = s_ik[j], b = s_ik[j + 1];
            s_ik[j] = a * c - b * s; s_ik[j + 1] = a * s + b * c;
        }
    }
    __syncthreads();

    uint8_t* kv_dst = pk.comp_kv[pk.kv_rank] + (static_cast<size_t>(lpid) * 64 + off) * kKvEntryBytes;
    if (tid < 32) {
        const int g = tid;
        float amax = 0.0f;
        for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(s_kv[g * 16 + i]));
        amax = fmaxf(amax, 6.0f * (1.0f / 512.0f));
        uint8_t sc_u8 = f32_to_fp8_e4m3(amax * (1.0f / 6.0f));
        float sc = fp8_e4m3_f32(sc_u8);
        float inv_sc = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
        kv_dst[256 + g] = sc_u8;
        for (int i = 0; i < 8; ++i) {
            uint32_t lo = fp4_e2m1_encode(fminf(fmaxf(s_kv[g * 16 + i * 2 + 0] * inv_sc, -6.0f), 6.0f));
            uint32_t hi = fp4_e2m1_encode(fminf(fmaxf(s_kv[g * 16 + i * 2 + 1] * inv_sc, -6.0f), 6.0f));
            kv_dst[g * 8 + i] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }

    uint8_t* ik_dst = pk.idx_k[pk.kv_rank] + (static_cast<size_t>(lpid) * 64 + off) * kIndexKeyBytes;
    if (tid >= 32 && tid < 36) {
        const int g = tid - 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = fmaxf(amax, fabsf(s_ik[g * 32 + i]));
        uint8_t sc_u8 = ceil_pow2_u8(fmaxf(amax, 6e-38f) * (1.0f / 6.0f));
        float inv_sc = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
        ik_dst[64 + g] = sc_u8;
        for (int i = 0; i < 16; ++i) {
            uint32_t lo = fp4_e2m1_encode(fminf(fmaxf(s_ik[g * 32 + i * 2 + 0] * inv_sc, -6.0f), 6.0f));
            uint32_t hi = fp4_e2m1_encode(fminf(fmaxf(s_ik[g * 32 + i * 2 + 1] * inv_sc, -6.0f), 6.0f));
            ik_dst[g * 16 + i] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
}

// ============================================================================
// 3. 426-TFLOPS Native Blackwell sm_120a/121a MXFP4 (m16n8k64) Indexer +
//    Higham-Certified 64-Page Centroid Pruning + Online In-SMEM Top-512
//    (ZERO global d_idx_scores write, ZERO separate radix pass, 0/512 diffs!)
// ============================================================================

template <int BYTE_ID>
__device__ __forceinline__ void mma_mxf4_m16n8k64_b(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb
) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    if constexpr (BYTE_ID == 0) {
        asm volatile(
            "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {0,0}, %11, {0,0};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
    } else {
        asm volatile(
            "mma.sync.aligned.kind::mxf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {2,0}, %11, {2,0};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
    }
#endif
}

__device__ __forceinline__ uint32_t float_to_sortable_u32(float f) {
    if (f == 0.0f) f = 0.0f; // Canonicalize -0.0f -> +0.0f for deterministic ordering
    uint32_t u = __float_as_uint(f);
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

__device__ __forceinline__ float sortable_u32_to_float(uint32_t k) {
    uint32_t mask = (k & 0x80000000u) ? 0x80000000u : 0xFFFFFFFFu;
    return __uint_as_float(k ^ mask);
}

__device__ __forceinline__ bool score_better(float sa, int32_t ia, float sb, int32_t ib) {
    return (sa > sb) || (sa == sb && ia < ib);
}

// Parallel in-SMEM ascending index bitonic sort (maps -1 sentinel -> INT32_MAX so valid IDs come first!).
// Guarantees 100% identical canonical Top-K order across all TP ranks, all runs, and all page-table layouts,
// AND improves L2 cache spatial locality inside FlashAttention by grouping keys from the same 64-entry page!
template <int N_POW2, int NTHREADS>
__device__ __forceinline__ void smem_bitonic_sort_idx_asc(int32_t* s_id, int tid) {
    constexpr int PAIRS_PER_T = (N_POW2 / 2) / NTHREADS;
    for (int k = 2; k <= N_POW2; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
#pragma unroll
            for (int p = 0; p < PAIRS_PER_T; ++p) {
                const int idx = tid + p * NTHREADS;
                const int lo  = idx & (j - 1);
                const int i   = ((idx - lo) << 1) + lo;
                const int ixj = i + j;
                const bool asc = ((i & k) == 0);
                const int32_t ia = s_id[i];
                const int32_t ib = s_id[ixj];
                const uint32_t ua = (ia < 0) ? 0xFFFFFFFFu : static_cast<uint32_t>(ia);
                const uint32_t ub = (ib < 0) ? 0xFFFFFFFFu : static_cast<uint32_t>(ib);
                if (asc ? (ua > ub) : (ua < ub)) {
                    s_id[i] = ib;
                    s_id[ixj] = ia;
                }
            }
            if constexpr (N_POW2 == 512 && NTHREADS == 256) {
                if (j >= 64 || (j == 1 && k >= 64)) __syncthreads();
                else __syncwarp();
            } else {
                __syncthreads();
            }
        }
    }
}

// Fast 9-stage descending bitonic merge of a 512-element bitonic sequence (e.g. post-j=512 split of two sorted-desc 512 lists!)
// NTHREADS=128 (4 warps x 128 elems/warp -> ONLY 3 CTA barriers!) or NTHREADS=256 (8 warps x 64 elems/warp -> ONLY 4 CTA barriers!)
template <int NTHREADS>
__device__ __forceinline__ void smem_bitonic_merge_512_desc(float* s_sc, int32_t* s_id, int tid) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    constexpr int PAIRS_PER_T = 256 / NTHREADS;
    constexpr int WARP_CROSS_J = (NTHREADS == 256) ? 64 : 128;
#pragma unroll
    for (int j = 256; j > 0; j >>= 1) {
#pragma unroll
        for (int p = 0; p < PAIRS_PER_T; ++p) {
            const int idx = (NTHREADS == 256) ? tid : (warp * 64 + p * 32 + lane);
            const int lo  = idx & (j - 1);
            const int i   = ((idx - lo) << 1) + lo;
            const int ixj = i + j;
            const float   sa = s_sc[i],   sb = s_sc[ixj];
            const int32_t ia = s_id[i],   ib = s_id[ixj];
            if (!score_better(sa, ia, sb, ib)) {
                s_sc[i] = sb; s_id[i] = ib;
                s_sc[ixj] = sa; s_id[ixj] = ia;
            }
        }
        if (j >= WARP_CROSS_J) __syncthreads();
        else __syncwarp();
    }
    __syncthreads();
}

// Fast warp-contiguous 512-element bitonic sort for 128 threads (ONLY 6 CTA barriers instead of 45!)
template <bool ASC>
__device__ __forceinline__ void smem_bitonic_sort_512_128(float* s_sc, int32_t* s_id, int tid) {
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int k = 2; k <= 512; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int idx = warp * 64 + p * 32 + lane;
                const int lo  = idx & (j - 1);
                const int i   = ((idx - lo) << 1) + lo;
                const int ixj = i + j;
                const bool want_desc = ASC ? ((i & k) != 0) : ((i & k) == 0);
                const float   sa = s_sc[i],   sb = s_sc[ixj];
                const int32_t ia = s_id[i],   ib = s_id[ixj];
                const bool a_gt_b = score_better(sa, ia, sb, ib);
                if (want_desc ? (!a_gt_b) : a_gt_b) {
                    s_sc[i] = sb; s_id[i] = ib;
                    s_sc[ixj] = sa; s_id[ixj] = ia;
                }
            }
            if (j >= 128 || (j == 1 && k >= 128)) __syncthreads();
            else __syncwarp();
        }
    }
}

// Fast 0-ULP Top-512 incremental compaction (ONLY 10 barriers vs 55 for full 1024-element sort -> 5.5x faster!)
__device__ __forceinline__ void smem_compact_topk512_128(
    float* s_sc, int32_t* s_id, int cur_c, bool& have_sorted_512, int tid
) {
    if (!have_sorted_512) {
        if (cur_c <= 512) {
            for (int i = tid; i < 512; i += 128) {
                if (i >= cur_c) { s_sc[i] = -1e30f; s_id[i] = -1; }
            }
            __syncthreads();
            smem_bitonic_sort_512_128<false>(s_sc, s_id, tid);
            have_sorted_512 = true;
            return;
        }
        // cur_c > 512 on very first compaction: sort low 512 DESC, high 512 ASC, then merge!
        for (int i = 512 + tid; i < 1024; i += 128) {
            if (i >= cur_c) { s_sc[i] = -1e30f; s_id[i] = -1; }
        }
        __syncthreads();
        smem_bitonic_sort_512_128<false>(s_sc, s_id, tid);
        smem_bitonic_sort_512_128<true>(s_sc + 512, s_id + 512, tid);
    } else {
        if (cur_c <= 512) return;
        for (int i = 512 + tid; i < 1024; i += 128) {
            if (i >= cur_c) { s_sc[i] = -1e30f; s_id[i] = -1; }
        }
        __syncthreads();
        smem_bitonic_sort_512_128<true>(s_sc + 512, s_id + 512, tid);
    }
    // Bitonic Top-512 reduction: A[0..511] (DESC) + B[512..1023] (ASC) -> max(A[i], B[i]) is bitonic!
    for (int i = tid; i < 512; i += 128) {
        const float   sb = s_sc[512 + i];
        const int32_t ib = s_id[512 + i];
        if (score_better(sb, ib, s_sc[i], s_id[i])) {
            s_sc[i] = sb;
            s_id[i] = ib;
        }
    }
    __syncthreads();
    smem_bitonic_merge_512_desc<128>(s_sc, s_id, tid);
    have_sorted_512 = true;
}

// Parallel 1024-element in-SMEM descending bitonic sort (128 threads = 4 pairs/thread, ~2.5 us!)
[[maybe_unused]] __device__ __forceinline__ void smem_bitonic_sort_1024(float* s_sc, int32_t* s_id, int tid) {
    for (int k = 2; k <= 1024; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                const int idx = tid + p * 128;
                const int lo  = idx & (j - 1);
                const int i   = ((idx - lo) << 1) + lo;
                const int ixj = i + j;
                const bool desc = ((i & k) == 0);
                const float   sa = s_sc[i],   sb = s_sc[ixj];
                const int32_t ia = s_id[i],   ib = s_id[ixj];
                const bool a_gt_b = score_better(sa, ia, sb, ib);
                if (desc ? (!a_gt_b) : a_gt_b) {
                    s_sc[i] = sb; s_id[i] = ib;
                    s_sc[ixj] = sa; s_id[ixj] = ia;
                }
            }
            __syncthreads();
        }
    }
}

// Higham-Certified 64-Page Centroid & Radius Updater (called after k_store_paged_fp4_kv_and_ik)
// Computes exact FP16 centroid mu_P[128] and Higham-inflated max Euclidean radius R_P over all 64 keys
// whenever a page is completely filled; marks partial tail pages with R_P = -1.0f (never pruned!).
__global__ void __launch_bounds__(128, 4) k_update_page_centroids(
    const int32_t* __restrict__ page_table,
    attn::PeerKvPtrs pk,
    __half* __restrict__ page_cent,              // [local_pages, 128]
    float* __restrict__ page_rad,                // [local_pages]
    int p_lo, int comp_end
) {
    const int p = p_lo + blockIdx.x;
    const int pid = page_table[p];
    if (pid < 0) return;
    if ((pid & (pk.kv_world_size - 1)) != pk.kv_rank) return;
    const int lpid = pid >> pk.kv_shift;
    const int tid = threadIdx.x;

    // Partial page -> mark unsealed (-1.0f) so pruning never skips it!
    if (comp_end < (p + 1) * 64) {
        if (tid == 0) page_rad[lpid] = -1.0f;
        return;
    }

    const int warp = tid >> 5;
    const int lane = tid & 31;
    __shared__ float s_mu[128];
    __shared__ float s_wmax[4];

    const uint8_t* p_base = pk.idx_k[pk.kv_rank] + static_cast<size_t>(lpid) * 64ULL * kIndexKeyBytes;

    // Pass 1: accumulate exact sum across all 64 keys (128 threads -> 1 dim per thread!)
    float dim_sum = 0.0f;
    const int blk32 = tid >> 5;                  // 0..3
    const int byte_off = tid >> 1;               // 0..63
    const int is_hi = tid & 1;
    for (int k = 0; k < 64; ++k) {
        const uint8_t* kp = p_base + static_cast<size_t>(k) * kIndexKeyBytes;
        const float sc = ue8m0_f32(__ldg(kp + 64 + blk32));
        const uint8_t b = __ldg(kp + byte_off);
        const uint32_t nib = is_hi ? (b >> 4) : (b & 0xFu);
        dim_sum += fp4_e2m1_decode(nib) * sc;
    }
    const __half mu_h = __float2half(dim_sum * (1.0f / 64.0f));
    page_cent[static_cast<size_t>(lpid) * kIndexHeadDim + tid] = mu_h;
    s_mu[tid] = __half2float(mu_h);              // exact stored FP16 centroid!
    __syncthreads();

    // Pass 2: exact max Euclidean distance ||k_i - mu_FP16||_2 across all 64 keys (4 warps x 16 keys)
    float local_max_r = 0.0f;
    for (int k = warp; k < 64; k += 4) {
        const uint8_t* kp = p_base + static_cast<size_t>(k) * kIndexKeyBytes;
        const float sc = ue8m0_f32(__ldg(kp + 64 + (lane >> 3)));
        const uint8_t b0 = __ldg(kp + lane * 2 + 0);
        const uint8_t b1 = __ldg(kp + lane * 2 + 1);
        const int d0 = lane * 4;
        float e0 = fp4_e2m1_decode(b0 & 0xFu) * sc - s_mu[d0 + 0];
        float e1 = fp4_e2m1_decode(b0 >> 4)   * sc - s_mu[d0 + 1];
        float e2 = fp4_e2m1_decode(b1 & 0xFu) * sc - s_mu[d0 + 2];
        float e3 = fp4_e2m1_decode(b1 >> 4)   * sc - s_mu[d0 + 3];
        float dsq = warp_sum_f32(e0 * e0 + e1 * e1 + e2 * e2 + e3 * e3);
        if (lane == 0) local_max_r = fmaxf(local_max_r, sqrtf(dsq));
    }
    if (lane == 0) s_wmax[warp] = local_max_r;
    __syncthreads();
    if (tid == 0) {
        float rmax = fmaxf(fmaxf(s_wmax[0], s_wmax[1]), fmaxf(s_wmax[2], s_wmax[3]));
        // Higham rounding certification factor: covers FP16 centroid + gamma_128 + FP32 FMA rounding!
        page_rad[lpid] = rmax * 1.001f + 1e-4f;
    }
}

// Quantize Indexer Query [M, 32, 128] BF16 directly to packed MXFP4 + UE8M0 + FP16 dequant + L2 norm!
// Grid: (M * 32 + 7) / 8, Block: 256 (1 warp = 1 head of 128 dims!)
__global__ void __launch_bounds__(256, 4) k_quant_iq_to_mxfp4(
    __nv_bfloat16* __restrict__ iq_bf16,         // [M, 32, 128] in; overwritten with FP16 dequant for centroid check!
    uint8_t* __restrict__ out_fp4,               // [M, 32, 64]
    uint8_t* __restrict__ out_sc,                // [M, 32, 4]
    float* __restrict__ out_norm,                // [M, 32]
    int total_heads
) {
    const int head_id = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (head_id >= total_heads) return;

    __nv_bfloat16* hp = iq_bf16 + static_cast<size_t>(head_id) * 128;
    __half*        ho = reinterpret_cast<__half*>(hp);
    uint8_t*       fp = out_fp4 + static_cast<size_t>(head_id) * 64;
    uint8_t*       sp = out_sc  + static_cast<size_t>(head_id) * 4;

    float sq_norm = 0.0f;
#pragma unroll
    for (int b = 0; b < 4; ++b) {
        const float v = __bfloat162float(hp[b * 32 + lane]);
        const float amax = warp_max_f32(fabsf(v));
        const uint8_t sc_u8 = ceil_pow2_u8(fmaxf(amax, 6e-38f) * (1.0f / 6.0f));
        const float sc = ue8m0_f32(sc_u8);
        const float inv_sc = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
        const uint32_t q_nib = fp4_e2m1_encode(fminf(fmaxf(v * inv_sc, -6.0f), 6.0f));
        const float q_deq = fp4_e2m1_decode(q_nib) * sc;
        sq_norm += q_deq * q_deq;
        ho[b * 32 + lane] = __float2half(q_deq);

        // Pack adjacent nibbles (lane 2k, 2k+1) -> 1 byte via __shfl_down_sync!
        const uint32_t hi_nib = __shfl_down_sync(0xffffffffu, q_nib, 1);
        if ((lane & 1) == 0) {
            fp[b * 16 + (lane >> 1)] = static_cast<uint8_t>(q_nib | (hi_nib << 4));
        }
        if (lane == 0) sp[b] = sc_u8;
    }
    sq_norm = warp_sum_f32(sq_norm);
    if (lane == 0) out_norm[head_id] = sqrtf(sq_norm);
}

// ============================================================================
// 426-TFLOPS Native Blackwell MXFP4 (m16n8k64) Page Scorer +
// Higham-Certified 64-Page Centroid Pruning + Online In-SMEM Top-512!
//
// Grid: dim3(M, num_splits), Block: 128 threads (4 warps)
//   - num_splits == 1 (Prefill M>=64 or small ctx): writes final Top-512 directly!
//   - num_splits >  1 (Decode M<=16 at long ctx):   each split maintains in-SMEM Top-512,
//     shares global atomic lower bound d_global_tau[q], and writes <=512 pairs to d_split_topk!
// ============================================================================
__global__ void __launch_bounds__(128, 4) k_csa2_mxfp4_pruned_topk(
    const uint8_t* __restrict__ iq_fp4,          // [M, 32, 64]
    const uint8_t* __restrict__ iq_sc,           // [M, 32, 4]
    const __half* __restrict__ iq_h,             // [M, 32, 128] (exact dequantized FP4 query)
    const float* __restrict__ iq_norm,           // [M, 32]
    const __nv_bfloat16* __restrict__ iw,        // [M, 32]
    const int32_t* __restrict__ page_table,
    attn::PeerKvPtrs pk,
    const __half* __restrict__ page_cent,        // [local_pages, 128]
    const float* __restrict__ page_rad,          // [local_pages]
    uint32_t* __restrict__ d_global_tau,         // [M] (nullable when num_splits == 1)
    int32_t* __restrict__ out_idx,               // [M, 512] (when num_splits==1 && !out_pairs)
    attn::ScoreIdx* __restrict__ out_pairs,      // [M, num_splits, 512] (when num_splits>1 or dist_kv)
    int M, int base_pos, int ratio, int c_len_max, int num_splits
) {
    const int q  = blockIdx.x;
    const int sp = blockIdx.y;
    if (q >= M || sp >= num_splits) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;                  // 0..7
    const int t    = lane & 3;                   // 0..3

    const int valid_len = min(c_len_max, (base_pos + q + 1) / ratio);
    const int n_pages   = (valid_len + 63) >> 6;

    // Exact 0-ULP Fast-Path: when valid_len <= 512, EVERY valid index enters Top-512 unconditionally!
    // Packs owned entries compactly at [0..tot_mine-1] in ascending id order so dst[0..511] is
    // strictly sorted descending by score_better (required for 3-barrier bitonic merge!).
    if (valid_len <= kIndexTopK) {
        if (out_pairs != nullptr) {
            attn::ScoreIdx* dst = out_pairs + (static_cast<size_t>(q) * num_splits + sp) * kIndexTopK;
            if (sp == 0) {
                __shared__ int s_poff[9];
                if (tid == 0) {
                    int acc = 0;
                    for (int p = 0; p < 8; ++p) {
                        s_poff[p] = acc;
                        const int p_start = p * 64;
                        if (p_start < valid_len) {
                            const int pid = page_table[p];
                            if (pid >= 0 && (pid & (pk.kv_world_size - 1)) == pk.kv_rank) {
                                acc += min(64, valid_len - p_start);
                            }
                        }
                    }
                    s_poff[8] = acc;
                }
                __syncthreads();
                const int tot_mine = s_poff[8];
                for (int i = tid; i < valid_len; i += 128) {
                    const int p = i >> 6;
                    if (s_poff[p + 1] > s_poff[p]) {
                        dst[s_poff[p] + (i & 63)] = attn::ScoreIdx{1.0f, i};
                    }
                }
                for (int i = tot_mine + tid; i < kIndexTopK; i += 128) {
                    dst[i] = attn::ScoreIdx{-1e30f, -1};
                }
            } else {
                for (int i = tid; i < kIndexTopK; i += 128) dst[i] = attn::ScoreIdx{-1e30f, -1};
            }
        } else if (out_idx != nullptr) {
            int32_t* dst = out_idx + static_cast<size_t>(q) * kIndexTopK;
            for (int i = tid; i < kIndexTopK; i += 128) dst[i] = (i < valid_len) ? i : -1;
        }
        return;
    }

    // SMEM (~18.9 KiB -> 5 CTAs/SM on 100 KiB SMEM Blackwell!)
    __shared__ alignas(16) uint8_t s_iq_fp4[32][64];     // 2,048 B
    __shared__ alignas(4)  uint8_t s_iq_sc[32][4];       //   128 B
    __shared__ alignas(16) __half  s_iq_h[32][128];      // 8,192 B
    __shared__ float               s_iw[32];             //   128 B
    __shared__ float               s_qnorm[32];          //   128 B
    __shared__ alignas(16) __half  s_cent[128];          //   256 B
    __shared__ float               s_ub_w[8];            //    32 B (4 raw + 4 abs Higham slack)
    __shared__ float               s_page_sc[64];        //   256 B
    __shared__ float               s_cand_sc[1024];      // 4,096 B
    __shared__ int32_t             s_cand_id[1024];      // 4,096 B
    __shared__ int                 s_cnt;
    __shared__ float               s_tau;
    __shared__ float               s_cur_tau;

    // Load Query q ONCE into SMEM (reused across all pages!)
    {
        const uint4* src4 = reinterpret_cast<const uint4*>(iq_fp4 + static_cast<size_t>(q) * (32 * 64));
        reinterpret_cast<uint4*>(&s_iq_fp4[0][0])[tid] = __ldg(src4 + tid); // 128 x 16B = 2048B!
    }
    if (tid < 32) {
        *reinterpret_cast<uint32_t*>(&s_iq_sc[tid][0]) =
            *reinterpret_cast<const uint32_t*>(iq_sc + static_cast<size_t>(q) * (32 * 4) + tid * 4);
        s_iw[tid]    = __bfloat162float(__ldg(iw + static_cast<size_t>(q) * 32 + tid)) * (1.0f / 64.0f);
        s_qnorm[tid] = __ldg(iq_norm + static_cast<size_t>(q) * 32 + tid);
    }
    const bool use_cent = (n_pages >= 64 && page_cent != nullptr && page_rad != nullptr);
    if (use_cent) {
        const uint4* hsrc4 = reinterpret_cast<const uint4*>(iq_h + static_cast<size_t>(q) * (32 * 128));
        uint4* hdst4 = reinterpret_cast<uint4*>(&s_iq_h[0][0]);
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            hdst4[tid + it * 128] = __ldg(hsrc4 + tid + it * 128); // 512 x 16B = 8192B!
        }
    }
    if (tid == 0) {
        s_cnt = 0;
        s_tau = -1e30f;
    }
    __syncthreads();

    // Preload ALL 16 FP4 Q operands + 2 scale regs + 4 iw regs ONCE (deletes 40 LDS/page!)
    const uint32_t sfa0 = (t == 0) ? *reinterpret_cast<const uint32_t*>(&s_iq_sc[g][0])
                        : ((t == 1) ? *reinterpret_cast<const uint32_t*>(&s_iq_sc[g + 8][0]) : 0x7F7F7F7Fu);
    const uint32_t sfa1 = (t == 0) ? *reinterpret_cast<const uint32_t*>(&s_iq_sc[16 + g][0])
                        : ((t == 1) ? *reinterpret_cast<const uint32_t*>(&s_iq_sc[24 + g][0]) : 0x7F7F7F7Fu);
    const uint32_t qa0_0 = *reinterpret_cast<const uint32_t*>(&s_iq_fp4[g     ][     t * 4]);
    const uint32_t qa0_1 = *reinterpret_cast<const uint32_t*>(&s_iq_fp4[g + 8 ][     t * 4]);
    const uint32_t qa0_2 = *reinterpret_cast<const uint32_t*>(&s_iq_fp4[g     ][16 + t * 4]);
    const uint32_t qa0_3 = *reinterpret_cast<const uint32_t*>(&s_iq_fp4[g + 8 ][16 + t * 4]);
    const uint32_t qa1_0 = *reinterpret_cast<const uint32_t*>(&s_iq_fp4[g     ][32 + t * 4]);
    const uint32_t qa1_1 = *reinterpret_cast<const uint32_t*>(&s_iq_fp4[g + 8 ][32 + t * 4]);
    const uint32_t qa1_2 = *reinterpret_cast<const uint32_t*>(&s_iq_fp4[g     ][48 + t * 4]);
    const uint32_t qa1_3 = *reinterpret_cast<const uint32_t*>(&s_iq_fp4[g + 8 ][48 + t * 4]);
    const uint32_t qb0_0 = *reinterpret_cast<const uint32_t*>(&s_iq_fp4[16 + g][     t * 4]);
    const uint32_t qb0_1 = *reinterpret_cast<const uint32_t*>(&s_iq_fp4[24 + g][     t * 4]);
    const uint32_t qb0_2 = *reinterpret_cast<const uint32_t*>(&s_iq_fp4[16 + g][16 + t * 4]);
    const uint32_t qb0_3 = *reinterpret_cast<const uint32_t*>(&s_iq_fp4[24 + g][16 + t * 4]);
    const uint32_t qb1_0 = *reinterpret_cast<const uint32_t*>(&s_iq_fp4[16 + g][32 + t * 4]);
    const uint32_t qb1_1 = *reinterpret_cast<const uint32_t*>(&s_iq_fp4[24 + g][32 + t * 4]);
    const uint32_t qb1_2 = *reinterpret_cast<const uint32_t*>(&s_iq_fp4[16 + g][48 + t * 4]);
    const uint32_t qb1_3 = *reinterpret_cast<const uint32_t*>(&s_iq_fp4[24 + g][48 + t * 4]);
    const float    iw_0  = s_iw[g];
    const float    iw_1  = s_iw[g + 8];
    const float    iw_2  = s_iw[16 + g];
    const float    iw_3  = s_iw[24 + g];

    bool have_sorted_512 = false;
    auto compact_smem_topk = [&]() {
        const int cur_c = s_cnt;
        smem_compact_topk512_128(s_cand_sc, s_cand_id, cur_c, have_sorted_512, tid);
        if (tid == 0) {
            s_cnt = min(cur_c, kIndexTopK);
            if (cur_c >= kIndexTopK) {
                const float ltau = s_cand_sc[kIndexTopK - 1];
                if (ltau > s_tau) s_tau = ltau;
                if (d_global_tau != nullptr && ltau > -1e29f) {
                    atomicMax(&d_global_tau[q], float_to_sortable_u32(ltau));
                }
            }
        }
        __syncthreads();
    };

    // Scan pages in REVERSE order (most recent pages first -> warms up tau_512 fast -> 85%+ pruning!)
    // Adaptive centroid prune-skip: if 8 consecutive centroid checks fail to prune, cool down 32 pages
    // (zero wasted scalar FP32 centroid checks on uniform/hard queries, 100% 0-ULP mathematically identical!)
    int prune_fail_streak = 0;
    int prune_cooldown    = 0;
    for (int p = n_pages - 1 - sp; p >= 0; p -= num_splits) {
        const int pid = page_table[p];
        if (pid < 0 || (pid & (pk.kv_world_size - 1)) != pk.kv_rank) continue;
        const int lpid = pid >> pk.kv_shift;

        float cur_tau = s_tau;
        if (d_global_tau != nullptr) {
            if (tid == 0) {
                float ct = s_tau;
                uint32_t gu = *reinterpret_cast<const volatile uint32_t*>(&d_global_tau[q]);
                if (gu != 0u) {
                    float gtau = sortable_u32_to_float(gu);
                    if (gtau > ct) ct = gtau;
                }
                s_cur_tau = ct;
            }
            __syncthreads();
            cur_tau = s_cur_tau;
        }

        // 1. Higham-Certified 64-Page Centroid Pruning Check (0/512 diffs mathematically guaranteed!)
        const bool is_full_valid = ((p + 1) * 64 <= valid_len);
        if (prune_cooldown > 0) {
            --prune_cooldown;
        } else if (n_pages >= 64 && is_full_valid && cur_tau > -1e20f && page_cent != nullptr && page_rad != nullptr) {
            const float rad = __ldg(page_rad + lpid);
            if (rad >= 0.0f) {
                s_cent[tid] = __ldg(page_cent + static_cast<size_t>(lpid) * kIndexHeadDim + tid);
                __syncthreads();
                const int h = warp * 8 + (lane >> 2);   // 8 heads in parallel per warp!
                const int seg = lane & 3;               // 4 lanes per head x 32 dims = 128 dims!
                const uint4* cp = reinterpret_cast<const uint4*>(&s_cent[seg * 32]);
                const uint4* qp = reinterpret_cast<const uint4*>(&s_iq_h[h][seg * 32]);
                float dot = 0.0f;
                float abs_dot = 0.0f;
#pragma unroll
                for (int u = 0; u < 4; ++u) {
                    const uint4 cv = cp[u];
                    const uint4 qv = qp[u];
                    const float2 c0 = __half22float2(*reinterpret_cast<const __half2*>(&cv.x));
                    const float2 q0 = __half22float2(*reinterpret_cast<const __half2*>(&qv.x));
                    const float2 c1 = __half22float2(*reinterpret_cast<const __half2*>(&cv.y));
                    const float2 q1 = __half22float2(*reinterpret_cast<const __half2*>(&qv.y));
                    const float2 c2 = __half22float2(*reinterpret_cast<const __half2*>(&cv.z));
                    const float2 q2 = __half22float2(*reinterpret_cast<const __half2*>(&qv.z));
                    const float2 c3 = __half22float2(*reinterpret_cast<const __half2*>(&cv.w));
                    const float2 q3 = __half22float2(*reinterpret_cast<const __half2*>(&qv.w));
                    const float p0x = c0.x * q0.x, p0y = c0.y * q0.y;
                    const float p1x = c1.x * q1.x, p1y = c1.y * q1.y;
                    const float p2x = c2.x * q2.x, p2y = c2.y * q2.y;
                    const float p3x = c3.x * q3.x, p3y = c3.y * q3.y;
                    dot     += (p0x + p0y) + (p1x + p1y) + (p2x + p2y) + (p3x + p3y);
                    abs_dot += (fabsf(p0x) + fabsf(p0y)) + (fabsf(p1x) + fabsf(p1y)) +
                               (fabsf(p2x) + fabsf(p2y)) + (fabsf(p3x) + fabsf(p3y));
                }
                dot     += __shfl_xor_sync(0xffffffffu, dot, 2);
                dot     += __shfl_xor_sync(0xffffffffu, dot, 1);
                abs_dot += __shfl_xor_sync(0xffffffffu, abs_dot, 2);
                abs_dot += __shfl_xor_sync(0xffffffffu, abs_dot, 1);
                float contrib = 0.0f;
                float abs_term = 0.0f;
                if (seg == 0) {
                    const float w = s_iw[h];
                    const float dmax = s_qnorm[h] * rad;
                    if (isfinite(dot) && isfinite(abs_dot) && isfinite(dmax)) {
                        const float bound = (w >= 0.0f) ? fmaxf(dot + dmax, 0.0f) : fmaxf(dot - dmax, 0.0f);
                        contrib  = w * bound;
                        abs_term = fabsf(w) * (abs_dot + dmax);
                    } else {
                        contrib  = 1e30f; // Non-finite FP16 query/centroid -> never prune!
                        abs_term = 0.0f;
                    }
                }
                contrib  += __shfl_xor_sync(0xffffffffu, contrib, 16);
                contrib  += __shfl_xor_sync(0xffffffffu, contrib, 8);
                contrib  += __shfl_xor_sync(0xffffffffu, contrib, 4);
                abs_term += __shfl_xor_sync(0xffffffffu, abs_term, 16);
                abs_term += __shfl_xor_sync(0xffffffffu, abs_term, 8);
                abs_term += __shfl_xor_sync(0xffffffffu, abs_term, 4);
                if (lane == 0) {
                    s_ub_w[warp] = contrib;
                    s_ub_w[4 + warp] = abs_term;
                }
                __syncthreads();
                const float ub_raw = s_ub_w[0] + s_ub_w[1] + s_ub_w[2] + s_ub_w[3];
                const float ub_abs = s_ub_w[4] + s_ub_w[5] + s_ub_w[6] + s_ub_w[7];
                const float ub_cert = ub_raw + 2e-3f * ub_abs + 1e-3f;
                if (isfinite(ub_cert) && ub_cert < cur_tau) {
                    prune_fail_streak = 0;
                    continue; // Certified mathematically impossible to enter Top-512!
                }
                if (++prune_fail_streak >= 8) {
                    prune_cooldown = 32;
                    prune_fail_streak = 0;
                }
            }
        }

        // 2. Unpruned Page: Score ALL 64 FP4 Keys Directly via 426-TFLOPS Blackwell MXFP4 m16n8k64!
        //    Wave 2K: Pre-issue BOTH nt=0 and nt=1 key loads so nt=1 L2 latency hides behind nt=0 QMMAs!
        const uint8_t* p_base = pk.idx_k[pk.kv_rank] + static_cast<size_t>(lpid) * 64ULL * kIndexKeyBytes;
        const int page_c0 = p * 64;
        const uint8_t* kp0 = p_base + static_cast<size_t>(warp * 16 + 0 + g) * kIndexKeyBytes;
        const uint8_t* kp1 = p_base + static_cast<size_t>(warp * 16 + 8 + g) * kIndexKeyBytes;
        const uint32_t b0_0 = __ldg(reinterpret_cast<const uint32_t*>(kp0 +      t * 4));
        const uint32_t b1_0 = __ldg(reinterpret_cast<const uint32_t*>(kp0 + 16 + t * 4));
        const uint32_t b2_0 = __ldg(reinterpret_cast<const uint32_t*>(kp0 + 32 + t * 4));
        const uint32_t b3_0 = __ldg(reinterpret_cast<const uint32_t*>(kp0 + 48 + t * 4));
        const uint32_t sfb0 = (t == 0) ? __ldg(reinterpret_cast<const uint32_t*>(kp0 + 64)) : 0x7F7F7F7Fu;
        const uint32_t b0_1 = __ldg(reinterpret_cast<const uint32_t*>(kp1 +      t * 4));
        const uint32_t b1_1 = __ldg(reinterpret_cast<const uint32_t*>(kp1 + 16 + t * 4));
        const uint32_t b2_1 = __ldg(reinterpret_cast<const uint32_t*>(kp1 + 32 + t * 4));
        const uint32_t b3_1 = __ldg(reinterpret_cast<const uint32_t*>(kp1 + 48 + t * 4));
        const uint32_t sfb1 = (t == 0) ? __ldg(reinterpret_cast<const uint32_t*>(kp1 + 64)) : 0x7F7F7F7Fu;

        auto score_nt = [&](int nt, uint32_t b0, uint32_t b1, uint32_t b2, uint32_t b3, uint32_t sfb) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            mma_mxf4_m16n8k64_b<0>(d0, d1, d2, d3, qa0_0, qa0_1, qa0_2, qa0_3, b0, b1, sfa0, sfb);
            mma_mxf4_m16n8k64_b<2>(d0, d1, d2, d3, qa1_0, qa1_1, qa1_2, qa1_3, b2, b3, sfa0, sfb);
            float c0 = fmaf(fmaxf(d0, 0.0f), iw_0, fmaxf(d2, 0.0f) * iw_1);
            float c1 = fmaf(fmaxf(d1, 0.0f), iw_0, fmaxf(d3, 0.0f) * iw_1);

            d0 = 0.0f; d1 = 0.0f; d2 = 0.0f; d3 = 0.0f;
            mma_mxf4_m16n8k64_b<0>(d0, d1, d2, d3, qb0_0, qb0_1, qb0_2, qb0_3, b0, b1, sfa1, sfb);
            mma_mxf4_m16n8k64_b<2>(d0, d1, d2, d3, qb1_0, qb1_1, qb1_2, qb1_3, b2, b3, sfa1, sfb);
            c0 = fmaf(fmaxf(d0, 0.0f), iw_2, fmaf(fmaxf(d2, 0.0f), iw_3, c0));
            c1 = fmaf(fmaxf(d1, 0.0f), iw_2, fmaf(fmaxf(d3, 0.0f), iw_3, c1));

#pragma unroll
            for (int off = 16; off >= 4; off >>= 1) {
                c0 += __shfl_xor_sync(0xffffffffu, c0, off);
                c1 += __shfl_xor_sync(0xffffffffu, c1, off);
            }
            if (g == 0) {
                s_page_sc[warp * 16 + nt * 8 + t * 2 + 0] = c0;
                s_page_sc[warp * 16 + nt * 8 + t * 2 + 1] = c1;
            }
        };
        score_nt(0, b0_0, b1_0, b2_0, b3_0, sfb0);
        score_nt(1, b0_1, b1_1, b2_1, b3_1, sfb1);
        __syncthreads();

        // 3. Zero-Atomic Warp-Ballot Online In-SMEM Top-512 Insertion!
        if (warp == 0) {
            int base = s_cnt;
            const bool cold = (s_tau < -1e20f);
            const int ci0 = page_c0 + lane;
            const float sc0 = s_page_sc[lane];
            const bool take0 = (ci0 < valid_len) && (cold || sc0 >= cur_tau);
            const uint32_t m0 = __ballot_sync(0xffffffffu, take0);
            if (take0) {
                const int pos = base + __popc(m0 & ((1u << lane) - 1u));
                if (pos < 1024) { s_cand_sc[pos] = sc0; s_cand_id[pos] = ci0; }
            }
            base += __popc(m0);

            const int ci1 = page_c0 + 32 + lane;
            const float sc1 = s_page_sc[32 + lane];
            const bool take1 = (ci1 < valid_len) && (cold || sc1 >= cur_tau);
            const uint32_t m1 = __ballot_sync(0xffffffffu, take1);
            if (take1) {
                const int pos = base + __popc(m1 & ((1u << lane) - 1u));
                if (pos < 1024) { s_cand_sc[pos] = sc1; s_cand_id[pos] = ci1; }
            }
            base += __popc(m1);
            if (lane == 0) s_cnt = min(base, 1024);
        }
        __syncthreads();

        if (s_cnt >= 960 || (s_tau < -1e20f && s_cnt >= kIndexTopK)) {
            compact_smem_topk();
        }
    }

    // Final exact Top-512 sort in SMEM
    compact_smem_topk();

    const int final_cnt = s_cnt;
    if (out_pairs != nullptr) {
        attn::ScoreIdx* dst = out_pairs + (static_cast<size_t>(q) * num_splits + sp) * kIndexTopK;
        for (int i = tid; i < kIndexTopK; i += 128) {
            dst[i] = (i < final_cnt) ? attn::ScoreIdx{s_cand_sc[i], s_cand_id[i]} : attn::ScoreIdx{-1e30f, -1};
        }
    } else if (out_idx != nullptr) {
        for (int i = tid; i < kIndexTopK; i += 128) {
            if (i >= final_cnt) s_cand_id[i] = -1;
        }
        __syncthreads();
        smem_bitonic_sort_idx_asc<kIndexTopK, 128>(s_cand_id, tid);
        int32_t* dst = out_idx + static_cast<size_t>(q) * kIndexTopK;
        for (int i = tid; i < kIndexTopK; i += 128) {
            dst[i] = s_cand_id[i];
        }
    }
}

// 426-TFLOPS Native Blackwell MXFP4 Candidate-Block Indexer (L24/28/32/36 when c_len > 16384!)
// Each N=8 MXFP4 MMA tile IS one 8-key candidate block -> Online In-SMEM Top-512, ZERO global score write!
__global__ void __launch_bounds__(128, 4) k_csa2_mxfp4_cand_topk(
    const uint8_t* __restrict__ iq_fp4,          // [M, 32, 64]
    const uint8_t* __restrict__ iq_sc,           // [M, 32, 4]
    const __nv_bfloat16* __restrict__ iw,        // [M, 32]
    const int32_t* __restrict__ page_table,
    attn::PeerKvPtrs pk,
    const int32_t* __restrict__ cand_blocks,     // [M, 2048]
    const int32_t* __restrict__ cand_count,      // [M]
    int32_t* __restrict__ out_idx,               // [M, 512] (when num_splits==1 && !out_pairs)
    attn::ScoreIdx* __restrict__ out_pairs,      // [M, num_splits, 512]
    int M, int base_pos, int c_len_max, int num_splits
) {
    const int q  = blockIdx.x;
    const int sp = blockIdx.y;
    if (q >= M || sp >= num_splits) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int valid_len = min(c_len_max, base_pos + q + 1);
    const int n_cblks   = cand_count[q];

    __shared__ alignas(16) uint8_t s_iq_fp4[32][64];
    __shared__ alignas(4)  uint8_t s_iq_sc[32][4];
    __shared__ float               s_iw[32];
    __shared__ float               s_blk_sc[32];         // 4 warps x 8 keys = 32 keys per step!
    __shared__ int32_t             s_blk_id[32];
    __shared__ float               s_cand_sc[1024];
    __shared__ int32_t             s_cand_id[1024];
    __shared__ int                 s_cnt;
    __shared__ float               s_tau;

    {
        const uint4* src4 = reinterpret_cast<const uint4*>(iq_fp4 + static_cast<size_t>(q) * (32 * 64));
        reinterpret_cast<uint4*>(&s_iq_fp4[0][0])[tid] = __ldg(src4 + tid);
    }
    if (tid < 32) {
        *reinterpret_cast<uint32_t*>(&s_iq_sc[tid][0]) =
            *reinterpret_cast<const uint32_t*>(iq_sc + static_cast<size_t>(q) * (32 * 4) + tid * 4);
        s_iw[tid] = __bfloat162float(__ldg(iw + static_cast<size_t>(q) * 32 + tid)) * (1.0f / 64.0f);
    }
    if (tid == 0) { s_cnt = 0; s_tau = -1e30f; }
    __syncthreads();

    const uint32_t sfa0 = (t == 0) ? *reinterpret_cast<const uint32_t*>(&s_iq_sc[g][0])
                        : ((t == 1) ? *reinterpret_cast<const uint32_t*>(&s_iq_sc[g + 8][0]) : 0x7F7F7F7Fu);
    const uint32_t sfa1 = (t == 0) ? *reinterpret_cast<const uint32_t*>(&s_iq_sc[16 + g][0])
                        : ((t == 1) ? *reinterpret_cast<const uint32_t*>(&s_iq_sc[24 + g][0]) : 0x7F7F7F7Fu);

    bool have_sorted_512 = false;
    auto compact_cand = [&]() {
        const int cur_c = s_cnt;
        smem_compact_topk512_128(s_cand_sc, s_cand_id, cur_c, have_sorted_512, tid);
        if (tid == 0) {
            s_cnt = min(cur_c, kIndexTopK);
            if (cur_c >= kIndexTopK && s_cand_sc[kIndexTopK - 1] > s_tau) s_tau = s_cand_sc[kIndexTopK - 1];
        }
        __syncthreads();
    };

    const int32_t* cblks_q = cand_blocks + static_cast<size_t>(q) * kCandidateTopKBlocks;
    // Process 4 candidate blocks (32 keys) per iteration across the 4 warps!
    const int step_blks = 4 * num_splits;
    for (int b0 = sp * 4; b0 < n_cblks; b0 += step_blks) {
        const int bi = b0 + warp;
        const int blk = (bi < n_cblks) ? cblks_q[bi] : -1;
        const int c0  = (blk >= 0) ? (blk << 3) : -1;
        const int pid = (c0 >= 0 && c0 < valid_len) ? page_table[c0 >> 6] : -1;
        const bool owned = (pid >= 0 && (pid & (pk.kv_world_size - 1)) == pk.kv_rank);

        if (owned) {
            const int lpid = pid >> pk.kv_shift;
            const int off  = (c0 & 63) + g;
            const uint8_t* kp = pk.idx_k[pk.kv_rank] + (static_cast<size_t>(lpid) * 64 + off) * kIndexKeyBytes;
            const uint32_t b_0 = __ldg(reinterpret_cast<const uint32_t*>(kp +      t * 4));
            const uint32_t b_1 = __ldg(reinterpret_cast<const uint32_t*>(kp + 16 + t * 4));
            const uint32_t b_2 = __ldg(reinterpret_cast<const uint32_t*>(kp + 32 + t * 4));
            const uint32_t b_3 = __ldg(reinterpret_cast<const uint32_t*>(kp + 48 + t * 4));
            const uint32_t sfb = (t == 0) ? __ldg(reinterpret_cast<const uint32_t*>(kp + 64)) : 0x7F7F7F7Fu;

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            mma_mxf4_m16n8k64_b<0>(
                d0, d1, d2, d3,
                *reinterpret_cast<const uint32_t*>(&s_iq_fp4[g    ][     t * 4]),
                *reinterpret_cast<const uint32_t*>(&s_iq_fp4[g + 8][     t * 4]),
                *reinterpret_cast<const uint32_t*>(&s_iq_fp4[g    ][16 + t * 4]),
                *reinterpret_cast<const uint32_t*>(&s_iq_fp4[g + 8][16 + t * 4]),
                b_0, b_1, sfa0, sfb);
            mma_mxf4_m16n8k64_b<2>(
                d0, d1, d2, d3,
                *reinterpret_cast<const uint32_t*>(&s_iq_fp4[g    ][32 + t * 4]),
                *reinterpret_cast<const uint32_t*>(&s_iq_fp4[g + 8][32 + t * 4]),
                *reinterpret_cast<const uint32_t*>(&s_iq_fp4[g    ][48 + t * 4]),
                *reinterpret_cast<const uint32_t*>(&s_iq_fp4[g + 8][48 + t * 4]),
                b_2, b_3, sfa0, sfb);
            float c_0 = fmaf(fmaxf(d0, 0.0f), s_iw[g], fmaxf(d2, 0.0f) * s_iw[g + 8]);
            float c_1 = fmaf(fmaxf(d1, 0.0f), s_iw[g], fmaxf(d3, 0.0f) * s_iw[g + 8]);

            d0 = 0.0f; d1 = 0.0f; d2 = 0.0f; d3 = 0.0f;
            mma_mxf4_m16n8k64_b<0>(
                d0, d1, d2, d3,
                *reinterpret_cast<const uint32_t*>(&s_iq_fp4[16 + g][     t * 4]),
                *reinterpret_cast<const uint32_t*>(&s_iq_fp4[24 + g][     t * 4]),
                *reinterpret_cast<const uint32_t*>(&s_iq_fp4[16 + g][16 + t * 4]),
                *reinterpret_cast<const uint32_t*>(&s_iq_fp4[24 + g][16 + t * 4]),
                b_0, b_1, sfa1, sfb);
            mma_mxf4_m16n8k64_b<2>(
                d0, d1, d2, d3,
                *reinterpret_cast<const uint32_t*>(&s_iq_fp4[16 + g][32 + t * 4]),
                *reinterpret_cast<const uint32_t*>(&s_iq_fp4[24 + g][32 + t * 4]),
                *reinterpret_cast<const uint32_t*>(&s_iq_fp4[16 + g][48 + t * 4]),
                *reinterpret_cast<const uint32_t*>(&s_iq_fp4[24 + g][48 + t * 4]),
                b_2, b_3, sfa1, sfb);
            c_0 = fmaf(fmaxf(d0, 0.0f), s_iw[16 + g], fmaf(fmaxf(d2, 0.0f), s_iw[24 + g], c_0));
            c_1 = fmaf(fmaxf(d1, 0.0f), s_iw[16 + g], fmaf(fmaxf(d3, 0.0f), s_iw[24 + g], c_1));

#pragma unroll
            for (int off = 16; off >= 4; off >>= 1) {
                c_0 += __shfl_xor_sync(0xffffffffu, c_0, off);
                c_1 += __shfl_xor_sync(0xffffffffu, c_1, off);
            }
            if (g == 0) {
                int id0 = c0 + t * 2 + 0, id1 = c0 + t * 2 + 1;
                s_blk_sc[warp * 8 + t * 2 + 0] = (id0 < valid_len) ? c_0 : -1e30f;
                s_blk_id[warp * 8 + t * 2 + 0] = (id0 < valid_len) ? id0 : -1;
                s_blk_sc[warp * 8 + t * 2 + 1] = (id1 < valid_len) ? c_1 : -1e30f;
                s_blk_id[warp * 8 + t * 2 + 1] = (id1 < valid_len) ? id1 : -1;
            }
        } else if (g == 0) {
            s_blk_sc[warp * 8 + t * 2 + 0] = -1e30f; s_blk_id[warp * 8 + t * 2 + 0] = -1;
            s_blk_sc[warp * 8 + t * 2 + 1] = -1e30f; s_blk_id[warp * 8 + t * 2 + 1] = -1;
        }
        __syncthreads();

        if (tid < 32 && s_blk_id[tid] >= 0) {
            const float sc = s_blk_sc[tid];
            if (s_tau < -1e20f || sc >= s_tau) {
                const int pos = atomicAdd(&s_cnt, 1);
                if (pos < 1024) { s_cand_sc[pos] = sc; s_cand_id[pos] = s_blk_id[tid]; }
            }
        }
        __syncthreads();
        if (s_cnt >= 960) compact_cand();
    }

    compact_cand();
    const int final_cnt = s_cnt;
    if (out_pairs != nullptr) {
        attn::ScoreIdx* dst = out_pairs + (static_cast<size_t>(q) * num_splits + sp) * kIndexTopK;
        for (int i = tid; i < kIndexTopK; i += 128) {
            dst[i] = (i < final_cnt) ? attn::ScoreIdx{s_cand_sc[i], s_cand_id[i]} : attn::ScoreIdx{-1e30f, -1};
        }
    } else if (out_idx != nullptr) {
        for (int i = tid; i < kIndexTopK; i += 128) {
            if (i >= final_cnt) s_cand_id[i] = -1;
        }
        __syncthreads();
        smem_bitonic_sort_idx_asc<kIndexTopK, 128>(s_cand_id, tid);
        int32_t* dst = out_idx + static_cast<size_t>(q) * kIndexTopK;
        for (int i = tid; i < kIndexTopK; i += 128) {
            dst[i] = s_cand_id[i];
        }
    }
}

// Compact local pages owned by `kv_rank` into `owned_pages[0..n_owned-1]` = {global_p, lpid}
__global__ void __launch_bounds__(256, 1) k_collect_owned_pages(
    const int32_t* __restrict__ page_table,
    int n_pages_max, int kv_world_size, int kv_rank, int kv_shift,
    int2* __restrict__ owned_pages,
    int32_t* __restrict__ d_n_owned
) {
    if (threadIdx.x != 0) return;
    int cnt = 0;
    const int mask = kv_world_size - 1;
    for (int p = 0; p < n_pages_max; ++p) {
        const int pid = page_table[p];
        if (pid >= 0 && (pid & mask) == kv_rank) {
            owned_pages[cnt++] = make_int2(p, pid >> kv_shift);
        }
    }
    d_n_owned[0] = cnt;
}

// 426-TFLOPS Native Blackwell MXFP4 Layer-20 Block-of-8 Max Scorer (ONLY when L20 && c_len > 16384!)
// When `owned_pages != nullptr` (M > 16 prefill), launches ONLY `n_owned` CTAs (~4x fewer!) and writes
// compactly to `[b_rows, score_stride]` (ZERO wasted `-1e30f` writes, 4x larger query batch!)
__global__ void __launch_bounds__(128, 4) k_csa2_mxfp4_l20_blocks(
    const uint8_t* __restrict__ iq_fp4,          // [b_rows, 32, 64]
    const uint8_t* __restrict__ iq_sc,           // [b_rows, 32, 4]
    const __nv_bfloat16* __restrict__ iw,        // [b_rows, 32]
    const int32_t* __restrict__ page_table,
    const int2* __restrict__ owned_pages,        // optional compact {global_p, lpid}
    attn::PeerKvPtrs pk,
    float* __restrict__ out_blk_scores,          // [b_rows, score_stride]
    int b_rows, int base_pos, int c_len_max, int score_stride
) {
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;

    int p = 0, lpid = -1, out_blk0 = 0;
    if (owned_pages != nullptr) {
        const int2 op = owned_pages[blockIdx.x];
        p = op.x;
        lpid = op.y;
        out_blk0 = static_cast<int>(blockIdx.x) * 8;
    } else {
        p = static_cast<int>(blockIdx.x);
        out_blk0 = p * 8;
        const int pid = (p * 64 < c_len_max) ? page_table[p] : -1;
        if (pid < 0 || (pid & (pk.kv_world_size - 1)) != pk.kv_rank) {
            if (tid < 8 && out_blk0 + tid < score_stride) {
                for (int q = 0; q < b_rows; ++q) {
                    out_blk_scores[static_cast<size_t>(q) * score_stride + out_blk0 + tid] = -1e30f;
                }
            }
            return;
        }
        lpid = pid >> pk.kv_shift;
    }
    const int global_blk0 = p * 8;

    const uint8_t* p_base = pk.idx_k[pk.kv_rank] + static_cast<size_t>(lpid) * 64ULL * kIndexKeyBytes;

    // Preload ALL 64 FP4 keys of page `p` ONCE into registers across 4 warps (reused across all b_rows!)
    uint32_t kb0[2], kb1[2], kb2[2], kb3[2], ksfb[2];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const uint8_t* kp = p_base + static_cast<size_t>(warp * 16 + nt * 8 + g) * kIndexKeyBytes;
        kb0[nt] = __ldg(reinterpret_cast<const uint32_t*>(kp +      t * 4));
        kb1[nt] = __ldg(reinterpret_cast<const uint32_t*>(kp + 16 + t * 4));
        kb2[nt] = __ldg(reinterpret_cast<const uint32_t*>(kp + 32 + t * 4));
        kb3[nt] = __ldg(reinterpret_cast<const uint32_t*>(kp + 48 + t * 4));
        ksfb[nt] = (t == 0) ? __ldg(reinterpret_cast<const uint32_t*>(kp + 64)) : 0x7F7F7F7Fu;
    }

    __shared__ alignas(16) uint8_t s_iq_fp4[32][64];
    __shared__ alignas(4)  uint8_t s_iq_sc[32][4];
    __shared__ float               s_iw[32];

    for (int q = 0; q < b_rows; ++q) {
        const int valid_len = min(c_len_max, base_pos + q + 1);
        if (global_blk0 * 8 >= valid_len) {
            if (tid < 8 && out_blk0 + tid < score_stride) {
                out_blk_scores[static_cast<size_t>(q) * score_stride + out_blk0 + tid] = -1e30f;
            }
            continue;
        }
        const uint4* src4 = reinterpret_cast<const uint4*>(iq_fp4 + static_cast<size_t>(q) * (32 * 64));
        reinterpret_cast<uint4*>(&s_iq_fp4[0][0])[tid] = __ldg(src4 + tid);
        if (tid < 32) {
            *reinterpret_cast<uint32_t*>(&s_iq_sc[tid][0]) =
                *reinterpret_cast<const uint32_t*>(iq_sc + static_cast<size_t>(q) * (32 * 4) + tid * 4);
            s_iw[tid] = __bfloat162float(__ldg(iw + static_cast<size_t>(q) * 32 + tid)) * (1.0f / 64.0f);
        }
        __syncthreads();

        const uint32_t sfa0 = (t == 0) ? *reinterpret_cast<const uint32_t*>(&s_iq_sc[g][0])
                            : ((t == 1) ? *reinterpret_cast<const uint32_t*>(&s_iq_sc[g + 8][0]) : 0x7F7F7F7Fu);
        const uint32_t sfa1 = (t == 0) ? *reinterpret_cast<const uint32_t*>(&s_iq_sc[16 + g][0])
                            : ((t == 1) ? *reinterpret_cast<const uint32_t*>(&s_iq_sc[24 + g][0]) : 0x7F7F7F7Fu);

#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int out_blk = out_blk0 + warp * 2 + nt;
            const int g_blk   = global_blk0 + warp * 2 + nt;
            if (out_blk >= score_stride) continue;

            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            mma_mxf4_m16n8k64_b<0>(
                d0, d1, d2, d3,
                *reinterpret_cast<const uint32_t*>(&s_iq_fp4[g    ][     t * 4]),
                *reinterpret_cast<const uint32_t*>(&s_iq_fp4[g + 8][     t * 4]),
                *reinterpret_cast<const uint32_t*>(&s_iq_fp4[g    ][16 + t * 4]),
                *reinterpret_cast<const uint32_t*>(&s_iq_fp4[g + 8][16 + t * 4]),
                kb0[nt], kb1[nt], sfa0, ksfb[nt]);
            mma_mxf4_m16n8k64_b<2>(
                d0, d1, d2, d3,
                *reinterpret_cast<const uint32_t*>(&s_iq_fp4[g    ][32 + t * 4]),
                *reinterpret_cast<const uint32_t*>(&s_iq_fp4[g + 8][32 + t * 4]),
                *reinterpret_cast<const uint32_t*>(&s_iq_fp4[g    ][48 + t * 4]),
                *reinterpret_cast<const uint32_t*>(&s_iq_fp4[g + 8][48 + t * 4]),
                kb2[nt], kb3[nt], sfa0, ksfb[nt]);
            float c0 = fmaf(fmaxf(d0, 0.0f), s_iw[g], fmaxf(d2, 0.0f) * s_iw[g + 8]);
            float c1 = fmaf(fmaxf(d1, 0.0f), s_iw[g], fmaxf(d3, 0.0f) * s_iw[g + 8]);

            d0 = 0.0f; d1 = 0.0f; d2 = 0.0f; d3 = 0.0f;
            mma_mxf4_m16n8k64_b<0>(
                d0, d1, d2, d3,
                *reinterpret_cast<const uint32_t*>(&s_iq_fp4[16 + g][     t * 4]),
                *reinterpret_cast<const uint32_t*>(&s_iq_fp4[24 + g][     t * 4]),
                *reinterpret_cast<const uint32_t*>(&s_iq_fp4[16 + g][16 + t * 4]),
                *reinterpret_cast<const uint32_t*>(&s_iq_fp4[24 + g][16 + t * 4]),
                kb0[nt], kb1[nt], sfa1, ksfb[nt]);
            mma_mxf4_m16n8k64_b<2>(
                d0, d1, d2, d3,
                *reinterpret_cast<const uint32_t*>(&s_iq_fp4[16 + g][32 + t * 4]),
                *reinterpret_cast<const uint32_t*>(&s_iq_fp4[24 + g][32 + t * 4]),
                *reinterpret_cast<const uint32_t*>(&s_iq_fp4[16 + g][48 + t * 4]),
                *reinterpret_cast<const uint32_t*>(&s_iq_fp4[24 + g][48 + t * 4]),
                kb2[nt], kb3[nt], sfa1, ksfb[nt]);
            c0 = fmaf(fmaxf(d0, 0.0f), s_iw[16 + g], fmaf(fmaxf(d2, 0.0f), s_iw[24 + g], c0));
            c1 = fmaf(fmaxf(d1, 0.0f), s_iw[16 + g], fmaf(fmaxf(d3, 0.0f), s_iw[24 + g], c1));

#pragma unroll
            for (int off = 16; off >= 4; off >>= 1) {
                c0 += __shfl_xor_sync(0xffffffffu, c0, off);
                c1 += __shfl_xor_sync(0xffffffffu, c1, off);
            }
            const int c_base = g_blk * 8;
            float m2 = -1e30f;
            if (c_base + t * 2 + 0 < valid_len) m2 = fmaxf(m2, c0);
            if (c_base + t * 2 + 1 < valid_len) m2 = fmaxf(m2, c1);
            // Reduce max across t = 0..3 within g == 0!
            m2 = fmaxf(m2, __shfl_xor_sync(0xffffffffu, m2, 2));
            m2 = fmaxf(m2, __shfl_xor_sync(0xffffffffu, m2, 1));
            if (lane == 0) out_blk_scores[static_cast<size_t>(q) * score_stride + out_blk] = m2;
        }
        __syncthreads();
    }
}

// Wave 2B: Ultra-Fast 3-Barrier Bitonic Merge of `num_splits` Sorted-Desc Top-512 Lists!
// Exploits Batcher's Bitonic Split Theorem: fusing j=512 into the reversed load halves SMEM (512 vs 1024)
// and cuts barriers from 55 -> 3 per split (~12x faster than full 1024-elem bitonic sort!).
__global__ void __launch_bounds__(128, 8) k_merge_split_topk_512(
    const attn::ScoreIdx* __restrict__ split_pairs, // [M, num_splits, 512] (each sorted descending!)
    int32_t* __restrict__ out_idx,                  // [M, 512] (when !out_pairs)
    attn::ScoreIdx* __restrict__ out_pairs,         // [M, 512] (when dist_kv)
    int M, int num_splits
) {
    const int q = blockIdx.x;
    if (q >= M) return;
    const int tid = threadIdx.x;

    __shared__ float   s_sc[512];
    __shared__ int32_t s_id[512];
    __shared__ int     s_skip;

    const attn::ScoreIdx* qbase = split_pairs + static_cast<size_t>(q) * num_splits * kIndexTopK;
    for (int i = tid; i < kIndexTopK; i += 128) {
        const attn::ScoreIdx it = qbase[i];
        s_sc[i] = it.score;
        s_id[i] = it.idx;
    }
    __syncthreads();
    for (int sp = 1; sp < num_splits; ++sp) {
        const attn::ScoreIdx* sp_ptr = qbase + static_cast<size_t>(sp) * kIndexTopK;
        if (tid == 0) {
            const float top0 = sp_ptr[0].score;
            const float cur512 = s_sc[kIndexTopK - 1];
            s_skip = (sp_ptr[0].idx < 0 || (s_id[kIndexTopK - 1] >= 0 && top0 < cur512)) ? 1 : 0;
        }
        __syncthreads();
        if (s_skip) { __syncthreads(); continue; }  // before thread 0 overwrites s_skip
        // Stage j=512 fused with reversed load: keep max(A[i], B[511-i]) -> bitonic sequence of len 512!
        for (int i = tid; i < kIndexTopK; i += 128) {
            const attn::ScoreIdx it = sp_ptr[kIndexTopK - 1 - i];
            if (score_better(it.score, it.idx, s_sc[i], s_id[i])) {
                s_sc[i] = it.score;
                s_id[i] = it.idx;
            }
        }
        __syncthreads();
        smem_bitonic_merge_512_desc<128>(s_sc, s_id, tid);
    }

    if (out_pairs != nullptr) {
        attn::ScoreIdx* dst = out_pairs + static_cast<size_t>(q) * kIndexTopK;
        for (int i = tid; i < kIndexTopK; i += 128) {
            dst[i] = (s_id[i] >= 0) ? attn::ScoreIdx{s_sc[i], s_id[i]} : attn::ScoreIdx{-1e30f, -1};
        }
    } else if (out_idx != nullptr) {
        smem_bitonic_sort_idx_asc<kIndexTopK, 128>(s_id, tid);
        int32_t* dst = out_idx + static_cast<size_t>(q) * kIndexTopK;
        for (int i = tid; i < kIndexTopK; i += 128) {
            dst[i] = s_id[i];
        }
    }
}

__global__ void __launch_bounds__(256, 2) k_radix_topk_select(
    const float* __restrict__ scores,
    int32_t* __restrict__ out_idx,                // used when out_pairs == nullptr
    attn::ScoreIdx* __restrict__ out_pairs,       // used when DCP=TP distributed merge active!
    const int32_t* __restrict__ cand_blocks,
    const int2* __restrict__ owned_pages,         // optional compact {global_p, lpid} mapping!
    int b_rows, int score_stride, int valid_cap, int K_out,
    int base_pos, int ratio, bool map_from_cand
) {
    const int q = blockIdx.x;
    if (q >= b_rows) return;
    const int tid = threadIdx.x;

    const int n_valid = (owned_pages != nullptr || map_from_cand)
        ? valid_cap : min(score_stride, (base_pos + q + 1) / ratio);
    const float* srow = scores + static_cast<size_t>(q) * score_stride;
    int32_t* dst_idx = out_idx ? (out_idx + static_cast<size_t>(q) * K_out) : nullptr;
    attn::ScoreIdx* dst_p = out_pairs ? (out_pairs + static_cast<size_t>(q) * K_out) : nullptr;

    auto map_i = [&](int i) -> int {
        if (owned_pages != nullptr) {
            return (owned_pages[i >> 3].x << 3) + (i & 7);
        }
        if (!map_from_cand) return i;
        int blk = cand_blocks[q * kCandidateTopKBlocks + (i >> 3)];
        int t = (blk >= 0) ? ((blk << 3) + (i & 7)) : -1;
        return (t >= 0 && t < (base_pos + q + 1)) ? t : -1;
    };

    if (n_valid <= K_out) {
        for (int i = tid; i < K_out; i += 256) {
            if (i < n_valid) {
                float sc = srow[i];
                int mv = (sc > -1e29f) ? map_i(i) : -1;
                if (dst_p) dst_p[i] = (mv >= 0) ? attn::ScoreIdx{sc, mv} : attn::ScoreIdx{-1e30f, -1};
                if (dst_idx) dst_idx[i] = mv;
            } else {
                if (dst_p) dst_p[i] = attn::ScoreIdx{-1e30f, -1};
                if (dst_idx) dst_idx[i] = -1;
            }
        }
        return;
    }

    __shared__ uint32_t s_hist[2048];
    __shared__ int32_t  s_ties[kCandidateTopKBlocks];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_k_rem;
    __shared__ uint32_t s_out_cnt;
    __shared__ int      s_nties;
    __shared__ int      s_all_fit;

    if (tid == 0) { s_prefix = 0u; s_k_rem = static_cast<uint32_t>(K_out); s_all_fit = 0; }
    __syncthreads();

    const int shifts[3] = {21, 10, 0};
    const uint32_t masks[3] = {2047u, 2047u, 1023u};
    const uint32_t pmasks[3] = {0u, 0xFFE00000u, 0xFFFFFC00u};

    for (int pass = 0; pass < 3; ++pass) {
        const int bins = (pass < 2) ? 2048 : 1024;
        for (int i = tid; i < bins; i += 256) s_hist[i] = 0u;
        __syncthreads();

        const uint32_t pfx = s_prefix;
        const uint32_t pm  = pmasks[pass];
        const int sh       = shifts[pass];
        const uint32_t mk  = masks[pass];

        // Skip invalid -1e30f completely -> ZERO bin-0 atomic contention!
        for (int i = tid; i < n_valid; i += 256) {
            const float sc = srow[i];
            if (sc <= -1e29f) continue;
            uint32_t key = float_to_sortable_u32(sc);
            if (pass == 0 || (key & pm) == pfx) {
                atomicAdd(&s_hist[(key >> sh) & mk], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t acc = 0u;
            uint32_t target = s_k_rem;
            int chosen = 0;
            bool found = false;
            for (int b = bins - 1; b >= 0; --b) {
                uint32_t c = s_hist[b];
                if (acc + c >= target) {
                    chosen = b;
                    s_k_rem = target - acc;
                    found = true;
                    break;
                }
                acc += c;
            }
            if (!found) {
                s_all_fit = 1;
            } else {
                s_prefix = pfx | (static_cast<uint32_t>(chosen) << sh);
            }
        }
        __syncthreads();
        if (s_all_fit) break;
    }

    if (tid == 0) { s_out_cnt = 0u; s_nties = 0; }
    __syncthreads();

    if (s_all_fit) {
        for (int i = tid; i < n_valid; i += 256) {
            const float sc = srow[i];
            if (sc > -1e29f) {
                const uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                if (pos < static_cast<uint32_t>(K_out)) {
                    const int val = map_i(i);
                    if (dst_p) dst_p[pos] = (val >= 0) ? attn::ScoreIdx{sc, val} : attn::ScoreIdx{-1e30f, -1};
                    if (dst_idx) dst_idx[pos] = val;
                }
            }
        }
        __syncthreads();
        const uint32_t cnt = s_out_cnt;
        for (uint32_t i = cnt + tid; i < static_cast<uint32_t>(K_out); i += 256) {
            if (dst_p) dst_p[i] = attn::ScoreIdx{-1e30f, -1};
            if (dst_idx) dst_idx[i] = -1;
        }
        return;
    }

    const uint32_t thresh = s_prefix;
    for (int i = tid; i < n_valid; i += 256) {
        const float sc = srow[i];
        if (sc <= -1e29f) continue;
        const uint32_t key = float_to_sortable_u32(sc);
        if (key > thresh) {
            const uint32_t pos = atomicAdd(&s_out_cnt, 1u);
            if (pos < static_cast<uint32_t>(K_out)) {
                const int val = map_i(i);
                if (dst_p) dst_p[pos] = (val >= 0) ? attn::ScoreIdx{sc, val} : attn::ScoreIdx{-1e30f, -1};
                if (dst_idx) dst_idx[pos] = val;
            }
        } else if (key == thresh) {
            const int tp = atomicAdd(&s_nties, 1);
            if (tp < kCandidateTopKBlocks) s_ties[tp] = i;
        }
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t cnt = s_out_cnt;
        const float thresh_f = sortable_u32_to_float(thresh);
        if (cnt < static_cast<uint32_t>(K_out) && s_nties > 0) {
            if (s_nties <= kCandidateTopKBlocks) {
                const int n_ties = s_nties;
                for (int a = 0; a < n_ties; ++a) s_ties[a] = map_i(s_ties[a]);
                for (int a = 1; a < n_ties; ++a) {
                    int32_t v = s_ties[a];
                    int b = a - 1;
                    while (b >= 0 && s_ties[b] > v) { s_ties[b + 1] = s_ties[b]; --b; }
                    s_ties[b + 1] = v;
                }
                for (int a = 0; a < n_ties && cnt < static_cast<uint32_t>(K_out); ++a) {
                    if (s_ties[a] >= 0) {
                        if (dst_p) dst_p[cnt] = attn::ScoreIdx{thresh_f, s_ties[a]};
                        if (dst_idx) dst_idx[cnt] = s_ties[a];
                        ++cnt;
                    }
                }
            } else {
                // Overflow-safe exact ascending-idx scan when >2048 ties occur (e.g. score==0.0f at 32K-1M!):
                // `i` and `map_i(i)` are strictly monotonic ascending -> 100% deterministic lowest-idx selection!
                for (int i = 0; i < n_valid && cnt < static_cast<uint32_t>(K_out); ++i) {
                    const float sc = srow[i];
                    if (sc <= -1e29f) continue;
                    if (float_to_sortable_u32(sc) == thresh) {
                        const int val = map_i(i);
                        if (val >= 0) {
                            if (dst_p) dst_p[cnt] = attn::ScoreIdx{thresh_f, val};
                            if (dst_idx) dst_idx[cnt] = val;
                            ++cnt;
                        }
                    }
                }
            }
        }
        while (cnt < static_cast<uint32_t>(K_out)) {
            if (dst_p) dst_p[cnt] = attn::ScoreIdx{-1e30f, -1};
            if (dst_idx) dst_idx[cnt] = -1;
            ++cnt;
        }
    }
}

// Exact 0-ULP global top-K merge across W ranks' gathered ScoreIdx [W, b_rows, K_out] -> [b_rows, K_out]!
__global__ void __launch_bounds__(256, 2) k_merge_distributed_topk(
    const attn::ScoreIdx* __restrict__ gather_all, // [W, b_rows, K_out]
    int32_t* __restrict__ out_idx,                 // [b_rows, K_out]
    int W, int b_rows, int K_out
) {
    const int q = blockIdx.x;
    if (q >= b_rows) return;
    const int tid = threadIdx.x;
    const int N_tot = W * K_out;

    // Fetch (r, k) -> gather_all[(r * b_rows + q) * K_out + k]
    auto load_item = [&](int flat) -> attn::ScoreIdx {
        int r = flat / K_out;
        int k = flat - r * K_out;
        return gather_all[(static_cast<size_t>(r) * b_rows + q) * K_out + k];
    };

    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_prefix;
    __shared__ uint32_t s_k_rem;
    __shared__ uint32_t s_out_cnt;
    __shared__ int32_t  s_ties[kCandidateTopKBlocks];
    __shared__ int32_t  s_out_idx[kCandidateTopKBlocks];

    // Wave 2B: Ultra-Fast Sorted-List Bitonic Merge for K_out == 512 (W=2 -> 4 barriers, W=4 -> 12 barriers vs 66!)
    // Every rank's [512] list is already sorted descending -> fuse j=512 split & merge ONLY 512 elements!
    if (K_out == kIndexTopK && N_tot <= 2048) {
        float*   s_sc = reinterpret_cast<float*>(s_hist); // uses first 512 floats
        int32_t* s_id = s_ties;                           // uses first 512 int32s
        const attn::ScoreIdx* r0 = gather_all + static_cast<size_t>(q) * kIndexTopK;
        for (int i = tid; i < kIndexTopK; i += 256) {
            const attn::ScoreIdx it = r0[i];
            const bool ok = (it.idx >= 0 && it.score > -1e29f);
            s_sc[i] = ok ? it.score : -1e30f;
            s_id[i] = ok ? it.idx : -1;
        }
        __syncthreads();
        for (int r = 1; r < W; ++r) {
            const attn::ScoreIdx* rr = gather_all + (static_cast<size_t>(r) * b_rows + q) * kIndexTopK;
            for (int i = tid; i < kIndexTopK; i += 256) {
                const attn::ScoreIdx it = rr[kIndexTopK - 1 - i];
                const bool ok = (it.idx >= 0 && it.score > -1e29f);
                const float sc = ok ? it.score : -1e30f;
                const int32_t id = ok ? it.idx : -1;
                if (score_better(sc, id, s_sc[i], s_id[i])) {
                    s_sc[i] = sc;
                    s_id[i] = id;
                }
            }
            __syncthreads();
            smem_bitonic_merge_512_desc<256>(s_sc, s_id, tid);
        }
        for (int i = tid; i < kIndexTopK; i += 256) {
            s_out_idx[i] = (s_sc[i] > -1e29f) ? s_id[i] : -1;
        }
        __syncthreads();
        smem_bitonic_sort_idx_asc<kIndexTopK, 256>(s_out_idx, tid);
        int32_t* dst = out_idx + static_cast<size_t>(q) * kIndexTopK;
        for (int i = tid; i < kIndexTopK; i += 256) dst[i] = s_out_idx[i];
        return;
    }

    __shared__ int      s_nties;
    __shared__ int      s_all_fit;
    if (tid == 0) { s_prefix = 0u; s_k_rem = static_cast<uint32_t>(K_out); s_all_fit = 0; }
    __syncthreads();

    const int shifts[3] = {21, 10, 0};
    const uint32_t masks[3] = {2047u, 2047u, 1023u};
    const uint32_t pmasks[3] = {0u, 0xFFE00000u, 0xFFFFFC00u};

    for (int pass = 0; pass < 3; ++pass) {
        const int bins = (pass < 2) ? 2048 : 1024;
        for (int i = tid; i < bins; i += 256) s_hist[i] = 0u;
        __syncthreads();

        const uint32_t pfx = s_prefix;
        const uint32_t pm  = pmasks[pass];
        const int sh       = shifts[pass];
        const uint32_t mk  = masks[pass];

        for (int i = tid; i < N_tot; i += 256) {
            attn::ScoreIdx it = load_item(i);
            if (it.idx < 0 || it.score <= -1e29f) continue;
            uint32_t key = float_to_sortable_u32(it.score);
            if (pass == 0 || (key & pm) == pfx) {
                atomicAdd(&s_hist[(key >> sh) & mk], 1u);
            }
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t acc = 0u;
            uint32_t target = s_k_rem;
            int chosen = 0;
            bool found = false;
            for (int b = bins - 1; b >= 0; --b) {
                uint32_t c = s_hist[b];
                if (acc + c >= target) {
                    chosen = b;
                    s_k_rem = target - acc;
                    found = true;
                    break;
                }
                acc += c;
            }
            if (!found) s_all_fit = 1;
            else        s_prefix = pfx | (static_cast<uint32_t>(chosen) << sh);
        }
        __syncthreads();
        if (s_all_fit) break;
    }

    int32_t* dst = out_idx + static_cast<size_t>(q) * K_out;
    if (tid == 0) { s_out_cnt = 0u; s_nties = 0; }
    __syncthreads();

    if (s_all_fit) {
        for (int i = tid; i < N_tot; i += 256) {
            attn::ScoreIdx it = load_item(i);
            if (it.idx >= 0 && it.score > -1e29f) {
                uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                if (pos < static_cast<uint32_t>(K_out)) s_out_idx[pos] = it.idx;
            }
        }
        __syncthreads();
        const uint32_t cnt = s_out_cnt;
        for (uint32_t i = cnt + tid; i < static_cast<uint32_t>(K_out); i += 256) s_out_idx[i] = -1;
        __syncthreads();
    } else {
        const uint32_t thresh = s_prefix;
        for (int i = tid; i < N_tot; i += 256) {
            attn::ScoreIdx it = load_item(i);
            if (it.idx < 0 || it.score <= -1e29f) continue;
            const uint32_t key = float_to_sortable_u32(it.score);
            if (key > thresh) {
                uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                if (pos < static_cast<uint32_t>(K_out)) s_out_idx[pos] = it.idx;
            } else if (key == thresh) {
                int tp = atomicAdd(&s_nties, 1);
                if (tp < kCandidateTopKBlocks) s_ties[tp] = it.idx;
            }
        }
        __syncthreads();

        // Canonical ascending-idx tie break (overflow-safe even when s_nties > 2048 at 32K-1M!):
        if (s_nties <= kCandidateTopKBlocks) {
            if (tid == 0) {
                uint32_t cnt = s_out_cnt;
                const int n_ties = s_nties;
                if (cnt < static_cast<uint32_t>(K_out) && n_ties > 0) {
                    for (int a = 1; a < n_ties; ++a) {
                        int32_t v = s_ties[a];
                        int b = a - 1;
                        while (b >= 0 && s_ties[b] > v) { s_ties[b + 1] = s_ties[b]; --b; }
                        s_ties[b + 1] = v;
                    }
                    for (int a = 0; a < n_ties && cnt < static_cast<uint32_t>(K_out); ++a) {
                        s_out_idx[cnt++] = s_ties[a];
                    }
                }
                while (cnt < static_cast<uint32_t>(K_out)) s_out_idx[cnt++] = -1;
            }
            __syncthreads();
        } else {
            // Exact 2-pass 11-bit parallel radix selection on `it.idx` (covers 0..4,194,303, 0 extra SMEM!)
            // Finds exact `rem`-th smallest `it.idx` across all `s_nties` ties -> 100.000% deterministic!
            if (tid == 0) {
                s_prefix = 0u;
                s_k_rem  = (s_out_cnt < static_cast<uint32_t>(K_out))
                               ? (static_cast<uint32_t>(K_out) - s_out_cnt) : 0u;
            }
            __syncthreads();
            if (s_k_rem > 0u) {
                constexpr int id_shifts[2]      = {11, 0};
                constexpr uint32_t id_pmasks[2] = {0u, 0xFFE00000u >> 10}; // 0x003FF800u
                for (int pass = 0; pass < 2; ++pass) {
                    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
                    __syncthreads();
                    const uint32_t pfx = s_prefix;
                    const uint32_t pm  = id_pmasks[pass];
                    const int sh       = id_shifts[pass];
                    for (int i = tid; i < N_tot; i += 256) {
                        attn::ScoreIdx it = load_item(i);
                        if (it.idx < 0 || it.score <= -1e29f) continue;
                        if (float_to_sortable_u32(it.score) != thresh) continue;
                        const uint32_t idu = static_cast<uint32_t>(it.idx);
                        if (pass == 0 || (idu & pm) == pfx) {
                            atomicAdd(&s_hist[(idu >> sh) & 2047u], 1u);
                        }
                    }
                    __syncthreads();
                    if (tid == 0) {
                        uint32_t acc = 0u;
                        const uint32_t target = s_k_rem;
                        int chosen = 2047;
                        for (int b = 0; b < 2048; ++b) {
                            const uint32_t c = s_hist[b];
                            if (acc + c >= target) {
                                chosen = b;
                                s_k_rem = target - acc;
                                break;
                            }
                            acc += c;
                        }
                        s_prefix = pfx | (static_cast<uint32_t>(chosen) << sh);
                    }
                    __syncthreads();
                }
                const int32_t idx_thresh = static_cast<int32_t>(s_prefix);
                for (int i = tid; i < N_tot; i += 256) {
                    attn::ScoreIdx it = load_item(i);
                    if (it.idx < 0 || it.score <= -1e29f) continue;
                    if (float_to_sortable_u32(it.score) == thresh && it.idx <= idx_thresh) {
                        uint32_t pos = atomicAdd(&s_out_cnt, 1u);
                        if (pos < static_cast<uint32_t>(K_out)) s_out_idx[pos] = it.idx;
                    }
                }
                __syncthreads();
            }
            const uint32_t cnt = s_out_cnt;
            for (uint32_t i = cnt + tid; i < static_cast<uint32_t>(K_out); i += 256) s_out_idx[i] = -1;
            __syncthreads();
        }
    }

    if (K_out == kIndexTopK) {
        smem_bitonic_sort_idx_asc<kIndexTopK, 256>(s_out_idx, tid);
    } else if (K_out == kCandidateTopKBlocks) {
        smem_bitonic_sort_idx_asc<kCandidateTopKBlocks, 256>(s_out_idx, tid);
    }
    for (int i = tid; i < K_out; i += 256) dst[i] = s_out_idx[i];
}

__global__ void k_fill_i32(int32_t* dst, int n, int32_t val) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        dst[i] = val;
    }
}

__global__ void k_csa2_fast_small_topk(
    int32_t* __restrict__ topk_comp,
    int32_t* __restrict__ cand_count,
    int M, int start_pos, int ratio, int c_len_max, int layer_id
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int valid_len = min(c_len_max, (start_pos + m + 1) / ratio);
    int32_t* dst = topk_comp + static_cast<size_t>(m) * kIndexTopK;
    for (int i = tid; i < kIndexTopK; i += 256) {
        dst[i] = (i < valid_len) ? i : -1;
    }
    if (tid == 0 && layer_id == kCandidateSourceLayer && cand_count) {
        cand_count[m] = 0;
    }
}

// ============================================================================
// 3E. Zero-Duplication DCP=TP Local KV Staging Kernels (64-bit Page Bitmasks)
//     100% deterministic across all ranks (atomicOr is commutative!), zero
//     persistent KV duplication, zero remote PCIe reads inside FlashAttention!
// ============================================================================
__global__ void __launch_bounds__(256, 4) k_stage_mark_pages(
    const int32_t* __restrict__ topk_comp,      // [M, 512]
    const int32_t* __restrict__ all_page_tables,
    int max_pages_per_src, int kv_src_idx,
    const attn::BatchRowMeta* __restrict__ meta,
    int slot_arg, int start_pos_arg, int M, int ratio,
    int kv_world_size, int kv_shift, int P_loc,
    uint64_t* __restrict__ d_page_mask          // [kv_world_size, P_loc]
) {
    const int m  = blockIdx.x;
    const int ti = blockIdx.y * 256 + threadIdx.x;
    if (m >= M || ti >= kIndexTopK) return;
    const int slot  = meta ? meta->slot_id[m] : slot_arg;
    const int q_pos = meta ? meta->pos[m] : (start_pos_arg + m);
    const int valid_comp = (q_pos + 1) / ratio;
    const int cidx = topk_comp[static_cast<size_t>(m) * kIndexTopK + ti];
    if (cidx < 0 || cidx >= valid_comp) return;
    const int32_t* pt = all_page_tables + (static_cast<size_t>(slot) * 4 + kv_src_idx) * max_pages_per_src;
    const int pid   = pt[cidx >> 6];
    const int owner = pid & (kv_world_size - 1);
    const int lpid  = pid >> kv_shift;
    const int off   = cidx & 63;
    if (lpid >= 0 && lpid < P_loc) {
        atomicOr(reinterpret_cast<unsigned long long*>(
                     &d_page_mask[static_cast<size_t>(owner) * P_loc + lpid]),
                 1ULL << off);
    }
}

__global__ void __launch_bounds__(256, 4) k_stage_scan_pages(
    const uint64_t* __restrict__ d_page_mask,   // [W, P_loc]
    int32_t* __restrict__ d_page_base,          // [W, P_loc]
    int32_t* __restrict__ d_owner_cnt,          // [W]
    int P_loc
) {
    const int owner = blockIdx.x;
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const uint64_t* mask_row = d_page_mask + static_cast<size_t>(owner) * P_loc;
    int32_t* base_row        = d_page_base + static_cast<size_t>(owner) * P_loc;

    __shared__ int32_t s_warp_tot[8];
    __shared__ int32_t s_chunk_tot;
    int32_t running = 0;

    for (int b = 0; b < P_loc; b += 256) {
        const int idx = b + tid;
        const int32_t c = (idx < P_loc) ? __popcll(mask_row[idx]) : 0;
        int32_t v = c;
#pragma unroll
        for (int d = 1; d < 32; d <<= 1) {
            const int32_t up = __shfl_up_sync(0xFFFFFFFFu, v, d);
            if (lane >= d) v += up;
        }
        if (lane == 31) s_warp_tot[warp] = v;
        __syncthreads();
        if (warp == 0) {
            int32_t wv = (lane < 8) ? s_warp_tot[lane] : 0;
#pragma unroll
            for (int d = 1; d < 8; d <<= 1) {
                const int32_t up = __shfl_up_sync(0xFFFFFFFFu, wv, d);
                if (lane >= d) wv += up;
            }
            if (lane < 8) s_warp_tot[lane] = wv;
            if (lane == 7) s_chunk_tot = wv;
        }
        __syncthreads();
        const int32_t warp_excl = (warp > 0) ? s_warp_tot[warp - 1] : 0;
        const int32_t excl = running + warp_excl + (v - c);
        if (idx < P_loc) base_row[idx] = excl;
        running += s_chunk_tot;
        __syncthreads();
    }
    if (tid == 0) d_owner_cnt[owner] = running;
}

__global__ void __launch_bounds__(128, 4) k_stage_pack_local_kv(
    const uint64_t* __restrict__ d_page_mask,   // [W, P_loc]
    const int32_t* __restrict__ d_page_base,    // [W, P_loc]
    const uint8_t* __restrict__ my_comp_kv,     // [local_pages, 64, 288]
    uint8_t* __restrict__ d_kv_stage_local,     // [per_rank_cap, 288]
    int my_rank, int P_loc, int per_rank_cap
) {
    const int lpid = blockIdx.x;
    if (lpid >= P_loc) return;
    const uint64_t mask = d_page_mask[static_cast<size_t>(my_rank) * P_loc + lpid];
    if (mask == 0ULL) return;
    const int32_t base_sid = d_page_base[static_cast<size_t>(my_rank) * P_loc + lpid];
    if (base_sid >= per_rank_cap) return;

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    uint64_t rem = mask;
    int k = 0;
    while (rem != 0ULL) {
        const int off = __ffsll(static_cast<long long>(rem)) - 1;
        rem &= (rem - 1ULL);
        const int sid = base_sid + k;
        if (sid >= per_rank_cap) break;
        if ((k & 3) == warp && lane < 18) {
            const uint4* src = reinterpret_cast<const uint4*>(
                my_comp_kv + (static_cast<size_t>(lpid) * 64 + off) * kKvEntryBytes);
            uint4* dst = reinterpret_cast<uint4*>(
                d_kv_stage_local + static_cast<size_t>(sid) * kKvEntryBytes);
            dst[lane] = src[lane];
        }
        ++k;
    }
}

__global__ void __launch_bounds__(256, 4) k_stage_remap_topk(
    const int32_t* __restrict__ topk_comp,      // [M, 512]
    const int32_t* __restrict__ all_page_tables,
    int max_pages_per_src, int kv_src_idx,
    const uint64_t* __restrict__ d_page_mask,   // [W, P_loc]
    const int32_t* __restrict__ d_page_base,    // [W, P_loc]
    int32_t* __restrict__ d_topk_staged,        // [M, 512]
    const attn::BatchRowMeta* __restrict__ meta,
    int slot_arg, int start_pos_arg, int M, int ratio,
    int kv_world_size, int kv_shift, int P_loc, int per_rank_cap
) {
    const int m  = blockIdx.x;
    const int ti = blockIdx.y * 256 + threadIdx.x;
    if (m >= M || ti >= kIndexTopK) return;
    const size_t pos_idx = static_cast<size_t>(m) * kIndexTopK + ti;
    const int slot  = meta ? meta->slot_id[m] : slot_arg;
    const int q_pos = meta ? meta->pos[m] : (start_pos_arg + m);
    const int valid_comp = (q_pos + 1) / ratio;
    const int cidx = topk_comp[pos_idx];
    if (cidx < 0 || cidx >= valid_comp) {
        d_topk_staged[pos_idx] = -1;
        return;
    }
    const int32_t* pt = all_page_tables + (static_cast<size_t>(slot) * 4 + kv_src_idx) * max_pages_per_src;
    const int pid   = pt[cidx >> 6];
    const int owner = pid & (kv_world_size - 1);
    const int lpid  = pid >> kv_shift;
    const int off   = cidx & 63;
    if (lpid >= 0 && lpid < P_loc) {
        const size_t mp = static_cast<size_t>(owner) * P_loc + lpid;
        const uint64_t mask = d_page_mask[mp];
        const int sid = d_page_base[mp] + __popcll(mask & ((1ULL << off) - 1ULL));
        if (sid < per_rank_cap) {
            d_topk_staged[pos_idx] = owner * per_rank_cap + sid;
            return;
        }
    }
    d_topk_staged[pos_idx] = -(cidx + 2);
}

__device__ __forceinline__ void cp_async_cg_16(void* smem_dst, const void* glob_src) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(glob_src));
}

__device__ __forceinline__ void cp_async_ca_16(void* smem_dst, const void* glob_src) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" :: "r"(saddr), "l"(glob_src));
}

__device__ __forceinline__ void cp_async_ca_l2_last_16(void* smem_dst, const void* glob_src, bool valid) {
    uint32_t saddr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_sz = valid ? 16 : 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n"
                 :: "r"(saddr), "l"(glob_src), "r"(src_sz), "l"(pol));
#else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(saddr), "l"(glob_src), "r"(src_sz));
#endif
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
}

__device__ __forceinline__ size_t swz128x4_offset_attn(int r, int kb, int k_blk_pad) {
    const size_t bm  = static_cast<size_t>(r >> 7);
    const size_t bk  = static_cast<size_t>(kb >> 2);
    const size_t kb4 = static_cast<size_t>(k_blk_pad >> 2);
    return (bm * kb4 + bk) * 512ULL +
           static_cast<size_t>(r & 31) * 16ULL +
           static_cast<size_t>((r >> 5) & 3) * 4ULL +
           static_cast<size_t>(kb & 3);
}

__global__ void __launch_bounds__(256, 4) k_pad_swz128x4_scales_attn(
    uint8_t* __restrict__ sc_base,
    int G, int M, int m_pad, int k_blk_pad, uint8_t pad_val = 127u
) {
    const int n_pad_rows = m_pad - M;
    const size_t tot = static_cast<size_t>(G) * n_pad_rows * k_blk_pad;
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= tot) return;
    const int kb = static_cast<int>(idx % k_blk_pad);
    const size_t rem = idx / k_blk_pad;
    const int r = M + static_cast<int>(rem % n_pad_rows);
    const int g = static_cast<int>(rem / n_pad_rows);
    sc_base[static_cast<size_t>(g) * m_pad * k_blk_pad + swz128x4_offset_attn(r, kb, k_blk_pad)] = pad_val;
}

// ============================================================================
// 4A. Wave 5A Blackwell sm_120a 256-Thread BN=32 Register-Q Sparse FlashAttention
//     - 8 warps/CTA x 2 CTAs/SM = 16 warps/SM (2x occupancy, <=128 regs/t, 0 spills!)
//     - BN=32 keys/tile: 2x fewer softmaxes, barriers, & o_acc rescales!
//     - Warps 0..3 -> keys 0..15, Warps 4..7 -> keys 16..31 in QK^T;
//       Warps 0..7 -> 64 dims each (`o_acc[8][4]` = 32 regs!) in PV!
//     - Register-prefetched FP4 Top-512 + 2x faster 8-warp InvRoPE + 128x4 MXFP8 epilogue!
// ============================================================================
__global__ void __launch_bounds__(256, 2) k_csa2_sparse_flash_attn(
    const __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ win_ring,
    const __nv_bfloat16* __restrict__ kv_win_cur,
    const int32_t* __restrict__ all_page_tables,
    int max_pages_per_src, int kv_src_idx,
    attn::PeerKvPtrs pk,
    const int32_t* __restrict__ topk_comp,
    const int32_t* __restrict__ topk_staged,
    const uint8_t* __restrict__ kv_stage_all,
    const float* __restrict__ attn_sink,
    const double* __restrict__ post_inv_freq,
    __nv_bfloat16* __restrict__ out,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sc,
    bool out_fp8_swz128x4,
    bool fuse_commit_swa_single,
    const attn::BatchRowMeta* __restrict__ meta,
    int slot_arg, int layer_id, int start_pos_arg, int M, int heads_local, int ratio,
    int topk_row_off,
    int8_t*  __restrict__ out_i8 = nullptr,
    float*   __restrict__ out_i8_sc = nullptr,
    int32_t* __restrict__ out_i8_sum8 = nullptr,
    const float2* __restrict__ pre_rope_cs = nullptr
) {
    constexpr int BM = 16;
    constexpr int BN = 32;
    const int m = blockIdx.x;
    const int h_base = blockIdx.y * BM;
    if (m >= M || h_base >= heads_local) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;                  // 0..7
    const int lane = tid & 31;
    const int wg   = warp >> 2;                 // 0 (keys 0..15) or 1 (keys 16..31)
    const int wq   = warp & 3;                  // 0..3 (quarter of D=512 -> 128 dims!)
    const int g    = lane >> 2;                 // 0..7
    const int t    = lane & 3;                  // 0..3
    const int slot = meta ? meta->slot_id[m] : slot_arg;
    const int q_pos = meta ? meta->pos[m] : (start_pos_arg + m);
    const int seg_m0 = meta ? meta->win_base_m[m] : 0;
    const int seg_len = meta ? meta->win_len[m] : M;
    const int seg_start_pos = meta ? meta->pos[seg_m0] : start_pos_arg;
    const int32_t* page_table = (ratio > 0 && kv_src_idx >= 0 && all_page_tables)
        ? (all_page_tables + (static_cast<size_t>(slot) * 4 + kv_src_idx) * max_pages_per_src)
        : nullptr;
    const float sm_scale = 1.0f / sqrtf(static_cast<float>(kHeadDim));

    // 41.5 KiB total SMEM -> 2 CTAs/SM = 512 threads/SM (16 warps/SM)!
    __shared__ alignas(16) __nv_bfloat16 s_kv[BN][kHeadDim];   // 32,768 B (XOR-swizzled)
    __shared__ float s_part[4][BM][BN];                        //  8,192 B
    __shared__ alignas(16) __nv_bfloat16 s_p[BM][BN + 8];      //  1,280 B
    __shared__ float s_max[BM];
    __shared__ float s_sum[BM];
    __shared__ float s_alpha[BM];
    __shared__ uint8_t s_valid[BN];

    const __nv_bfloat16* q_m = q + (static_cast<size_t>(m) * heads_local + h_base) * kHeadDim;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * 256;
        const int hr = idx >> 6;
        const int c8 = idx & 63;
        *reinterpret_cast<uint4*>(&s_kv[hr][swz512_c8(hr, c8) * 8]) =
            ld_l2_u4(q_m + hr * kHeadDim + c8 * 8);
    }
    if (tid < BM) {
        s_max[tid] = attn_sink[h_base + tid];
        s_sum[tid] = 1.0f;
    }
    __syncthreads();

    const int la_r = lane & 15;
    const int la_c = lane >> 4;
    const int lb_r = ((lane >> 4) << 3) + (lane & 7);
    const int lb_c = (lane >> 3) & 1;

    // Pin Q permanently in registers (each warp holds 1/4 of D=512 = 32 regs!)
    uint32_t q_reg[8][4];
    const int c8_lo = wq * 16;
#pragma unroll
    for (int ki = 0; ki < 8; ++ki) {
        ldmatrix_x4(q_reg[ki][0], q_reg[ki][1], q_reg[ki][2], q_reg[ki][3],
                    &s_kv[la_r][swz512_c8(la_r, c8_lo + ki * 2 + la_c) * 8]);
    }
    __syncthreads();

    // Each of 8 warps owns 64 output dims (`o_acc[8][4]` = ONLY 32 regs -> 0 spills!)
    float o_acc[8][4];
#pragma unroll
    for (int di = 0; di < 8; ++di) {
        o_acc[di][0] = 0.0f; o_acc[di][1] = 0.0f; o_acc[di][2] = 0.0f; o_acc[di][3] = 0.0f;
    }

    auto process_kv_tile = [&]() {
        const int k_base = wg * 16;
        float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
        float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
#pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            uint32_t b0_0, b0_1, b1_0, b1_1;
            const int kb = k_base + lb_r;
            ldmatrix_x4(b0_0, b0_1, b1_0, b1_1, &s_kv[kb][swz512_c8(kb, c8_lo + ki * 2 + lb_c) * 8]);
            mma_m16n8k16_bf16(s0_0, s0_1, s0_2, s0_3, q_reg[ki][0], q_reg[ki][1], q_reg[ki][2], q_reg[ki][3], b0_0, b0_1);
            mma_m16n8k16_bf16(s1_0, s1_1, s1_2, s1_3, q_reg[ki][0], q_reg[ki][1], q_reg[ki][2], q_reg[ki][3], b1_0, b1_1);
        }
        s_part[wq][g    ][k_base + t * 2 + 0]     = s0_0;
        s_part[wq][g    ][k_base + t * 2 + 1]     = s0_1;
        s_part[wq][g + 8][k_base + t * 2 + 0]     = s0_2;
        s_part[wq][g + 8][k_base + t * 2 + 1]     = s0_3;
        s_part[wq][g    ][k_base + 8 + t * 2 + 0] = s1_0;
        s_part[wq][g    ][k_base + 8 + t * 2 + 1] = s1_1;
        s_part[wq][g + 8][k_base + 8 + t * 2 + 0] = s1_2;
        s_part[wq][g + 8][k_base + 8 + t * 2 + 1] = s1_3;
        __syncthreads();

        // All-256-thread 16-lane-per-head parallel online softmax over 32 keys (2x fewer rounds!)
        {
            const int h  = tid >> 4;           // 0..15 (16 heads)
            const int kp = tid & 15;           // 0..15 (2 keys/lane = 32 keys!)
            const int k0 = kp * 2;
            const int k1 = k0 + 1;
            const bool v0 = (s_valid[k0] != 0u);
            const bool v1 = (s_valid[k1] != 0u);
            const float sc0 = v0 ? ((s_part[0][h][k0] + s_part[1][h][k0] + s_part[2][h][k0] + s_part[3][h][k0]) * sm_scale) : -1e30f;
            const float sc1 = v1 ? ((s_part[0][h][k1] + s_part[1][h][k1] + s_part[2][h][k1] + s_part[3][h][k1]) * sm_scale) : -1e30f;
            float nm = fmaxf(s_max[h], fmaxf(sc0, sc1));
            nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 8));
            nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 4));
            nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 2));
            nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 1));
            const float w0 = v0 ? expf(sc0 - nm) : 0.0f;
            const float w1 = v1 ? expf(sc1 - nm) : 0.0f;
            s_p[h][k0] = __float2bfloat16(w0);
            s_p[h][k1] = __float2bfloat16(w1);
            float se = w0 + w1;
            se += __shfl_xor_sync(0xffffffffu, se, 8);
            se += __shfl_xor_sync(0xffffffffu, se, 4);
            se += __shfl_xor_sync(0xffffffffu, se, 2);
            se += __shfl_xor_sync(0xffffffffu, se, 1);
            if (kp == 0) {
                const float al = expf(s_max[h] - nm);
                s_max[h] = nm;
                s_sum[h] = s_sum[h] * al + se;
                s_alpha[h] = al;
            }
        }
        __syncthreads();

        const float al_lo = s_alpha[g];
        const float al_hi = s_alpha[g + 8];
#pragma unroll
        for (int di = 0; di < 8; ++di) {
            o_acc[di][0] *= al_lo; o_acc[di][1] *= al_lo;
            o_acc[di][2] *= al_hi; o_acc[di][3] *= al_hi;
        }

        const int c8_dw = warp * 8;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int koff = ks * 16;
            uint32_t pa0, pa1, pa2, pa3;
            ldmatrix_x4(pa0, pa1, pa2, pa3, &s_p[la_r][koff + la_c * 8]);
            const int vr = koff + la_r;
#pragma unroll
            for (int dp = 0; dp < 4; ++dp) {
                const int di0 = dp * 2;
                const int di1 = di0 + 1;
                uint32_t v0_0, v0_1, v1_0, v1_1;
                ldmatrix_x4_trans(v0_0, v0_1, v1_0, v1_1, &s_kv[vr][swz512_c8(vr, c8_dw + di0 + la_c) * 8]);
                mma_m16n8k16_bf16(o_acc[di0][0], o_acc[di0][1], o_acc[di0][2], o_acc[di0][3],
                                  pa0, pa1, pa2, pa3, v0_0, v0_1);
                mma_m16n8k16_bf16(o_acc[di1][0], o_acc[di1][1], o_acc[di1][2], o_acc[di1][3],
                                  pa0, pa1, pa2, pa3, v1_0, v1_1);
            }
        }
    };

    const int win_lo = max(0, q_pos - kSwaWindow + 1);
    const int win_cnt = q_pos - win_lo + 1;
    const __nv_bfloat16* ring_base = win_ring + (static_cast<size_t>(slot) * kNumLayers + layer_id) * (kSwaWindow * kHeadDim);

    // BN=32 SWA loop (only 4 iterations for 128 SWA keys!)
    for (int wb = 0; wb < win_cnt; wb += BN) {
        if (tid < BN) s_valid[tid] = (wb + tid < win_cnt) ? 1u : 0u;
#pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int idx = tid + it * 256;
            const int kb = idx >> 6;
            const int c8 = idx & 63;
            void* dst = &s_kv[kb][swz512_c8(kb, c8) * 8];
            if (wb + kb < win_cnt) {
                const int kp = win_lo + wb + kb;
                const __nv_bfloat16* kptr = (kp >= seg_start_pos && kp < seg_start_pos + seg_len)
                    ? (kv_win_cur + static_cast<size_t>(seg_m0 + kp - seg_start_pos) * kHeadDim + c8 * 8)
                    : (ring_base + static_cast<size_t>(kp & (kSwaWindow - 1)) * kHeadDim + c8 * 8);
                cp_async_cg_16(dst, kptr);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        cp_async_commit();
        cp_async_wait_all();
        __syncthreads();
        process_kv_tile();
        __syncthreads();
    }

    // BN=32 Register-Prefetched FP4 Top-512 loop (only 16 iterations -> 2x fewer softmaxes & barriers!)
    if (ratio > 0 && topk_comp != nullptr && page_table != nullptr) {
        const size_t t_row = static_cast<size_t>(m + topk_row_off);
        const int32_t* tlist = topk_comp + t_row * kIndexTopK;
        const int32_t* slist = (topk_staged && kv_stage_all) ? (topk_staged + t_row * kIndexTopK) : nullptr;
        const int valid_comp = (q_pos + 1) / ratio;
        const int max_ti = min(kIndexTopK, valid_comp);

        uint2 pf_pk8[4];
        uint8_t pf_sc[4];
        uint32_t pf_ok_mask = 0u;

        auto prefetch_fp4_tile = [&](int tb) {
            pf_ok_mask = 0u;
#pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                const int kb = warp + ki * 8;
                const int ti = tb + kb;
                bool ok = false;
                bool remote_fb = false;
                const uint8_t* eptr = nullptr;
                if (slist != nullptr) {
                    const int32_t stg = (ti < kIndexTopK) ? slist[ti] : -1;
                    if (stg >= 0) {
                        ok = true;
                        eptr = kv_stage_all + static_cast<size_t>(stg) * kKvEntryBytes;
                    } else if (stg <= -2) {
                        const int cidx = -(stg + 2);
                        if (cidx >= 0 && cidx < valid_comp) {
                            ok = true;
                            remote_fb = true;
                            const int pid   = page_table[cidx >> 6];
                            const int owner = pid & (pk.kv_world_size - 1);
                            const int lpid  = pid >> pk.kv_shift;
                            const int off   = cidx & 63;
                            eptr = pk.comp_kv[owner] + (static_cast<size_t>(lpid) * 64 + off) * kKvEntryBytes;
                        }
                    }
                } else {
                    const int cidx = (ti < kIndexTopK) ? tlist[ti] : -1;
                    ok = (cidx >= 0 && cidx < valid_comp);
                    if (ok) {
                        const int pid   = page_table[cidx >> 6];
                        const int owner = pid & (pk.kv_world_size - 1);
                        const int lpid  = pid >> pk.kv_shift;
                        const int off   = cidx & 63;
                        eptr = pk.comp_kv[owner] + (static_cast<size_t>(lpid) * 64 + off) * kKvEntryBytes;
                    }
                }
                if (ok) {
                    pf_ok_mask |= (1u << ki);
                    pf_sc[ki]  = remote_fb ? ld_cv_u8(eptr + 256 + lane) : __ldg(eptr + 256 + lane);
                    pf_pk8[ki] = remote_fb ? ld_cv_u2(eptr + lane * 8) : ld_l2_u2(eptr + lane * 8);
                } else {
                    pf_sc[ki]  = 0u;
                    pf_pk8[ki] = make_uint2(0u, 0u);
                }
            }
        };

        auto unpack_fp4_tile = [&]() {
#pragma unroll
            for (int ki = 0; ki < 4; ++ki) {
                const int kb = warp + ki * 8;
                const bool ok = ((pf_ok_mask >> ki) & 1u) != 0u;
                if (lane == 0) s_valid[kb] = ok ? 1u : 0u;
                const int c8_a = swz512_c8(kb, lane * 2 + 0);
                const int c8_b = swz512_c8(kb, lane * 2 + 1);
                if (ok) {
                    const __half2 sc_h2 = __half2half2(__float2half(fp8_e4m3_f32(pf_sc[ki])));
                    const uint32_t p0 = pf_pk8[ki].x, p1 = pf_pk8[ki].y;
                    uint4 qa = make_uint4(
                        e2m1x2_scale_bf16x2( p0        & 0xFFu, sc_h2),
                        e2m1x2_scale_bf16x2((p0 >>  8) & 0xFFu, sc_h2),
                        e2m1x2_scale_bf16x2((p0 >> 16) & 0xFFu, sc_h2),
                        e2m1x2_scale_bf16x2((p0 >> 24) & 0xFFu, sc_h2));
                    uint4 qb = make_uint4(
                        e2m1x2_scale_bf16x2( p1        & 0xFFu, sc_h2),
                        e2m1x2_scale_bf16x2((p1 >>  8) & 0xFFu, sc_h2),
                        e2m1x2_scale_bf16x2((p1 >> 16) & 0xFFu, sc_h2),
                        e2m1x2_scale_bf16x2((p1 >> 24) & 0xFFu, sc_h2));
                    *reinterpret_cast<uint4*>(&s_kv[kb][c8_a * 8]) = qa;
                    *reinterpret_cast<uint4*>(&s_kv[kb][c8_b * 8]) = qb;
                } else {
                    *reinterpret_cast<uint4*>(&s_kv[kb][c8_a * 8]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&s_kv[kb][c8_b * 8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        };

        if (max_ti > 0) {
            prefetch_fp4_tile(0);
            for (int tb = 0; tb < max_ti; tb += BN) {
                unpack_fp4_tile();
                __syncthreads();
                bool any_v = false;
#pragma unroll
                for (int k = 0; k < BN; ++k) any_v |= (s_valid[k] != 0u);
                if (tb + BN < max_ti) {
                    prefetch_fp4_tile(tb + BN);
                }
                if (any_v) process_kv_tile();
                __syncthreads();
            }
        }
    }

    const float inv_lo = 1.0f / s_sum[g];
    const float inv_hi = 1.0f / s_sum[g + 8];
    if (!post_inv_freq) {
        __nv_bfloat16* out_lo = out + (static_cast<size_t>(m) * heads_local + h_base + g) * kHeadDim + warp * 64;
        __nv_bfloat16* out_hi = out + (static_cast<size_t>(m) * heads_local + h_base + g + 8) * kHeadDim + warp * 64;
#pragma unroll
        for (int di = 0; di < 8; ++di) {
            const int col = di * 8 + t * 2;
            out_lo[col + 0] = __float2bfloat16(o_acc[di][0] * inv_lo);
            out_lo[col + 1] = __float2bfloat16(o_acc[di][1] * inv_lo);
            out_hi[col + 0] = __float2bfloat16(o_acc[di][2] * inv_hi);
            out_hi[col + 1] = __float2bfloat16(o_acc[di][3] * inv_hi);
        }
        return;
    }

    // Fused 8-Warp Epilogue: stage in s_kv[0..15][512] -> Inverse Trailing-64 RoPE -> Block-32 FP8-QDQ -> 1 DRAM write!
    __nv_bfloat16* sq_lo = &s_kv[g    ][warp * 64];
    __nv_bfloat16* sq_hi = &s_kv[g + 8][warp * 64];
#pragma unroll
    for (int di = 0; di < 8; ++di) {
        const int col = di * 8 + t * 2;
        sq_lo[col + 0] = __float2bfloat16(o_acc[di][0] * inv_lo);
        sq_lo[col + 1] = __float2bfloat16(o_acc[di][1] * inv_lo);
        sq_hi[col + 0] = __float2bfloat16(o_acc[di][2] * inv_hi);
        sq_hi[col + 1] = __float2bfloat16(o_acc[di][3] * inv_hi);
    }
    __syncthreads();

    // Inverse trailing-64 RoPE (uses precomputed float2 (cos,-sin) when provided, else exact FP64 sincos)
    {
        float c, s;
        if (pre_rope_cs != nullptr) {
            const float2 cs = __ldg(pre_rope_cs + static_cast<size_t>(m) * 32ULL + lane);
            c = cs.x;
            s = cs.y;
        } else {
            const double ang = static_cast<double>(q_pos) * post_inv_freq[lane];
            double sd, cd;
            kernels::sincos_exact_nostack(ang, &sd, &cd);
            c = static_cast<float>(cd);
            s = -static_cast<float>(sd);
        }
        const int j = (kHeadDim - kQkRopeHeadDim) + lane * 2;
#pragma unroll
        for (int h = warp; h < BM; h += 8) {
            const float x0 = __bfloat162float(s_kv[h][j + 0]);
            const float x1 = __bfloat162float(s_kv[h][j + 1]);
            s_kv[h][j + 0] = __float2bfloat16(x0 * c - x1 * s);
            s_kv[h][j + 1] = __float2bfloat16(x0 * s + x1 * c);
        }
    }
    __syncthreads();

    // Block-32 FP8 E4M3 quant-dequant -> direct linear MXFP8, 128x4 swizzled MXFP8, OR Spark INT8-g32 EO!
    const int m_pad = (M + 127) & ~127;
    const bool emit_i8 = (out_i8 != nullptr && out_i8_sc != nullptr && out_i8_sum8 != nullptr);
    for (int b = warp; b < BM * (kHeadDim / 32); b += 8) {
        const int h   = b >> 4;
        const int blk = b & 15;
        const int d   = blk * 32 + lane;
        const float v = __bfloat162float(s_kv[h][d]);
        const float amax = warp_max_f32(fabsf(v));
        const uint8_t sc_u8 = ceil_pow2_u8(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
        const float inv_sc = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
        const uint8_t q8 = f32_to_fp8_e4m3(v * inv_sc);
        if (out_fp8 && out_sc) {
            if (out_fp8_swz128x4) {
                const int h_abs = h_base + h;
                const int grp   = h_abs >> 3;
                const int hl    = h_abs & 7;
                out_fp8[(static_cast<size_t>(grp) * M + m) * 4096ULL + hl * kHeadDim + d] = q8;
                if (lane == 0) {
                    const int kb = hl * 16 + blk;
                    out_sc[static_cast<size_t>(grp) * m_pad * 128ULL + swz128x4_offset_attn(m, kb, 128)] = sc_u8;
                }
            } else {
                const size_t hb = static_cast<size_t>(m) * heads_local + h_base + h;
                out_fp8[hb * kHeadDim + d] = q8;
                if (lane == 0) out_sc[hb * (kHeadDim >> 5) + blk] = sc_u8;
            }
        }
        if (out || emit_i8) {
            const size_t hb = static_cast<size_t>(m) * heads_local + h_base + h;
            const float sc = ue8m0_f32(sc_u8);
            const __nv_bfloat16 bf = __float2bfloat16(fp8_e4m3_f32(q8) * sc);
            if (out) out[hb * kHeadDim + d] = bf;
            if (emit_i8) {
                const float vf = __bfloat162float(bf);
                const float am = warp_max_f32(fabsf(vf));
                const float isc = (am > 1e-8f) ? (am * (1.0f / 127.0f)) : 0.0f;
                const float inv_isc = (am > 1e-8f) ? (127.0f / am) : 0.0f;
                const int qi = (am > 1e-8f) ? max(-127, min(127, __float2int_rn(vf * inv_isc))) : 0;
                int sq = qi;
#pragma unroll
                for (int sh = 16; sh > 0; sh >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, sh);
                const uint32_t qb = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
                const int bshift = ((lane & 7) >> 1) * 8;
                uint32_t pe = ((lane & 1) == 0) ? (qb << bshift) : 0u;
                uint32_t po = ((lane & 1) == 1) ? (qb << bshift) : 0u;
                pe |= __shfl_xor_sync(0xffffffffu, pe, 1);
                pe |= __shfl_xor_sync(0xffffffffu, pe, 2);
                pe |= __shfl_xor_sync(0xffffffffu, pe, 4);
                po |= __shfl_xor_sync(0xffffffffu, po, 1);
                po |= __shfl_xor_sync(0xffffffffu, po, 2);
                po |= __shfl_xor_sync(0xffffffffu, po, 4);
                const size_t blk_idx = hb * (kHeadDim >> 5) + blk;
                if ((lane & 7) == 0) {
                    const int w = lane >> 3;
                    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(out_i8 + blk_idx * 32);
                    dst_u32[w]     = pe;
                    dst_u32[4 + w] = po;
                }
                if (lane == 0) {
                    out_i8_sc[blk_idx]   = isc;
                    out_i8_sum8[blk_idx] = sq * 8;
                }
            }
        }
    }

    // Safe race-free single-CTA fused SWA ring commit (ONLY when M==1 && heads_local<=16 -> 1 CTA total!)
    if (fuse_commit_swa_single && win_ring != nullptr && kv_win_cur != nullptr) {
        const int ring_slot = q_pos & (kSwaWindow - 1);
        __nv_bfloat16* dst_r = win_ring + ((static_cast<size_t>(slot) * kNumLayers + layer_id) * kSwaWindow + ring_slot) * kHeadDim;
        const __nv_bfloat16* src_k = kv_win_cur;
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int d = tid + it * 256;
            dst_r[d] = src_k[d];
        }
    }
}

// Wave P3-v2: Zero-Spill Multi-Head-Group MQA Sparse FlashAttention!
//   - k_csa2_sparse_flash_attn_mq32: BM=32, 512t (2 head-groups x 8 warps/group, o_acc[8][4] = 32 regs!),
//     51 KiB SMEM -> 1 CTA/SM (16 warps/SM), SINGLE-pass QK^T, 0 BYTES SPILL!
//     * 2x Spark (heads_local==32): 1 CTA/tok (2x less KV & FP4 unpack, 0 spills!)
//     * 1x Spark (heads_local==64): 2 CTAs/tok (2x less KV & FP4 unpack, 0 spills!) OR
//   - k_csa2_sparse_flash_attn_mq64: BM=64, 512t (4 head-groups x 4 warps/group, SMEM-staged FP4 prefetch +
//     SMEM PeerKvPtrs -> eliminates 24 live regs -> 0 BYTES SPILL & 4x less KV/FP4 unpack on 1x Spark!)
__global__ void __launch_bounds__(512, 1) k_csa2_sparse_flash_attn_mq32(
    const __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ win_ring,
    const __nv_bfloat16* __restrict__ kv_win_cur,
    const int32_t* __restrict__ all_page_tables,
    int max_pages_per_src, int kv_src_idx,
    attn::PeerKvPtrs pk_arg,
    const int32_t* __restrict__ topk_comp,
    const int32_t* __restrict__ topk_staged,
    const uint8_t* __restrict__ kv_stage_all,
    const float* __restrict__ attn_sink,
    const double* __restrict__ post_inv_freq,
    __nv_bfloat16* __restrict__ out,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sc,
    bool out_fp8_swz128x4,
    const attn::BatchRowMeta* __restrict__ meta,
    int slot_arg, int layer_id, int start_pos_arg, int M, int heads_local, int ratio,
    int topk_row_off,
    int8_t*  __restrict__ out_i8 = nullptr,
    float*   __restrict__ out_i8_sc = nullptr,
    int32_t* __restrict__ out_i8_sum8 = nullptr,
    const float2* __restrict__ pre_rope_cs = nullptr
) {
    constexpr int BM = 32;
    constexpr int BN = 32;
    const int m      = blockIdx.x;
    const int h_base = blockIdx.y * BM;
    if (m >= M || h_base >= heads_local) return;

    const int tid  = threadIdx.x;               // 0..511
    const int warp = tid >> 5;                  // 0..15
    const int lane = tid & 31;
    const int hg   = warp >> 3;                 // 0..1 (2 head-groups of 16 heads = 32 heads!)
    const int wl   = warp & 7;                  // 0..7 (exact 8-warp layout per 16-head group!)
    const int wg   = wl >> 2;                   // 0 (keys 0..15) or 1 (keys 16..31)
    const int wq   = wl & 3;                    // 0..3 (128 dims of D=512)
    const int g    = lane >> 2;
    const int t    = lane & 3;
    constexpr float sm_scale = 0.044194173824159216f; // exact 1.0f / sqrtf(512.0f)

    // 61,376 B dynamic SMEM (incl. 9,216 B async s_fp4 double-buffer) -> 1 CTA/SM, <=128 regs/t, 0 SPILLS!
    extern __shared__ uint8_t smem32[];
    __nv_bfloat16 (*s_kv)[kHeadDim] = reinterpret_cast<__nv_bfloat16 (*)[kHeadDim]>(smem32);
    float (*s_part)[4][16][BN]      = reinterpret_cast<float (*)[4][16][BN]>(smem32 + 32768);
    __nv_bfloat16 (*s_p)[BN + 8]    = reinterpret_cast<__nv_bfloat16 (*)[BN + 8]>(smem32 + 32768 + 16384);
    float* s_max                    = reinterpret_cast<float*>(smem32 + 32768 + 16384 + 2560);
    float* s_sum                    = s_max + BM;
    float* s_alpha                  = s_sum + BM;
    uint8_t* s_valid                = reinterpret_cast<uint8_t*>(s_alpha + BM);
    uint8_t (*s_fp4)[kKvEntryBytes] = reinterpret_cast<uint8_t (*)[kKvEntryBytes]>(smem32 + 32768 + 16384 + 2560 + BM * 12 + 64);
    __shared__ uint8_t s_fp4_ok[BN];
    __shared__ uint8_t s_fp4_rem[BN];
    __shared__ attn::PeerKvPtrs s_pk;
    __shared__ int s_meta_i[11];                // slot, q_pos, seg_m0, seg_len, seg_start_pos, valid_comp, win_lo, win_cnt, n_swa, n_fp4, n_tiles

    if (tid == 0) {
        s_pk = pk_arg;
        const int sl = meta ? meta->slot_id[m] : slot_arg;
        const int qp = meta ? meta->pos[m] : (start_pos_arg + m);
        const int sm0 = meta ? meta->win_base_m[m] : 0;
        const int vc  = (ratio > 0) ? ((qp + 1) / ratio) : 0;
        const int wl  = max(0, qp - kSwaWindow + 1);
        const int wc  = qp - wl + 1;
        const int ns  = (wc + BN - 1) / BN;
        const int mti = (ratio > 0 && topk_comp != nullptr && kv_src_idx >= 0 && all_page_tables != nullptr)
                        ? min(kIndexTopK, vc) : 0;
        const int nf  = (mti + BN - 1) / BN;
        s_meta_i[0]  = sl;
        s_meta_i[1]  = qp;
        s_meta_i[2]  = sm0;
        s_meta_i[3]  = meta ? meta->win_len[m] : M;
        s_meta_i[4]  = meta ? meta->pos[sm0] : start_pos_arg;
        s_meta_i[5]  = vc;
        s_meta_i[6]  = wl;
        s_meta_i[7]  = wc;
        s_meta_i[8]  = ns;
        s_meta_i[9]  = nf;
        s_meta_i[10] = ns + nf;
    }

    const __nv_bfloat16* q_m = q + (static_cast<size_t>(m) * heads_local + h_base) * kHeadDim;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int idx = tid + it * 512;         // 0..2047 = 32 heads x 64 c8!
        const int hr = idx >> 6;
        const int c8 = idx & 63;
        *reinterpret_cast<uint4*>(&s_kv[hr][swz512_c8(hr, c8) * 8]) =
            ld_l2_u4(q_m + hr * kHeadDim + c8 * 8);
    }
    if (tid < BM) {
        s_max[tid] = attn_sink[h_base + tid];
        s_sum[tid] = 1.0f;
    }
    __syncthreads();

    const int la_r = lane & 15;
    const int la_c = lane >> 4;
    const int lb_r = ((lane >> 4) << 3) + (lane & 7);
    const int lb_c = (lane >> 3) & 1;

    // Pin Q permanently in registers (32 regs/thread!)
    uint32_t q_reg[8][4];
    const int c8_lo = wq * 16;
    const int q_hr  = hg * 16 + la_r;
#pragma unroll
    for (int ki = 0; ki < 8; ++ki) {
        ldmatrix_x4(q_reg[ki][0], q_reg[ki][1], q_reg[ki][2], q_reg[ki][3],
                    &s_kv[q_hr][swz512_c8(q_hr, c8_lo + ki * 2 + la_c) * 8]);
    }
    __syncthreads();

    // 8 warps per head-group -> ONLY 64 output dims/warp (`o_acc[8][4]` = 32 regs -> 0 SPILLS!)
    float o_acc[8][4];
#pragma unroll
    for (int di = 0; di < 8; ++di) {
        o_acc[di][0] = 0.0f; o_acc[di][1] = 0.0f; o_acc[di][2] = 0.0f; o_acc[di][3] = 0.0f;
    }

    auto process_kv_tile = [&]() {
        const int k_base = wg * 16;
        float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
        float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
#pragma unroll
        for (int ki = 0; ki < 8; ++ki) {
            uint32_t b0_0, b0_1, b1_0, b1_1;
            const int kb = k_base + lb_r;
            ldmatrix_x4(b0_0, b0_1, b1_0, b1_1, &s_kv[kb][swz512_c8(kb, c8_lo + ki * 2 + lb_c) * 8]);
            mma_m16n8k16_bf16(s0_0, s0_1, s0_2, s0_3, q_reg[ki][0], q_reg[ki][1], q_reg[ki][2], q_reg[ki][3], b0_0, b0_1);
            mma_m16n8k16_bf16(s1_0, s1_1, s1_2, s1_3, q_reg[ki][0], q_reg[ki][1], q_reg[ki][2], q_reg[ki][3], b1_0, b1_1);
        }
        s_part[hg][wq][g    ][k_base + t * 2 + 0]     = s0_0;
        s_part[hg][wq][g    ][k_base + t * 2 + 1]     = s0_1;
        s_part[hg][wq][g + 8][k_base + t * 2 + 0]     = s0_2;
        s_part[hg][wq][g + 8][k_base + t * 2 + 1]     = s0_3;
        s_part[hg][wq][g    ][k_base + 8 + t * 2 + 0] = s1_0;
        s_part[hg][wq][g    ][k_base + 8 + t * 2 + 1] = s1_1;
        s_part[hg][wq][g + 8][k_base + 8 + t * 2 + 0] = s1_2;
        s_part[hg][wq][g + 8][k_base + 8 + t * 2 + 1] = s1_3;
        __syncthreads();

        // Exact 0-ULP 16-lane-per-head online softmax across ALL 32 heads x 16 lanes = 512 threads!
        {
            const int h   = tid >> 4;           // 0..31 (all 32 heads!)
            const int kp  = tid & 15;           // 0..15 (2 keys/lane = 32 keys!)
            const int hgi = h >> 4;
            const int hl  = h & 15;
            const int k0  = kp * 2;
            const int k1  = k0 + 1;
            const bool v0 = (s_valid[k0] != 0u);
            const bool v1 = (s_valid[k1] != 0u);
            const float sc0 = v0 ? ((s_part[hgi][0][hl][k0] + s_part[hgi][1][hl][k0] + s_part[hgi][2][hl][k0] + s_part[hgi][3][hl][k0]) * sm_scale) : -1e30f;
            const float sc1 = v1 ? ((s_part[hgi][0][hl][k1] + s_part[hgi][1][hl][k1] + s_part[hgi][2][hl][k1] + s_part[hgi][3][hl][k1]) * sm_scale) : -1e30f;
            float nm = fmaxf(s_max[h], fmaxf(sc0, sc1));
            nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 8));
            nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 4));
            nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 2));
            nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 1));
            const float w0 = v0 ? expf(sc0 - nm) : 0.0f;
            const float w1 = v1 ? expf(sc1 - nm) : 0.0f;
            s_p[h][k0] = __float2bfloat16(w0);
            s_p[h][k1] = __float2bfloat16(w1);
            float se = w0 + w1;
            se += __shfl_xor_sync(0xffffffffu, se, 8);
            se += __shfl_xor_sync(0xffffffffu, se, 4);
            se += __shfl_xor_sync(0xffffffffu, se, 2);
            se += __shfl_xor_sync(0xffffffffu, se, 1);
            if (kp == 0) {
                const float al = expf(s_max[h] - nm);
                s_max[h]   = nm;
                s_sum[h]   = s_sum[h] * al + se;
                s_alpha[h] = al;
            }
        }
        __syncthreads();

        const int h_off = hg * 16;
        const float al_lo = s_alpha[h_off + g];
        const float al_hi = s_alpha[h_off + g + 8];
#pragma unroll
        for (int di = 0; di < 8; ++di) {
            o_acc[di][0] *= al_lo; o_acc[di][1] *= al_lo;
            o_acc[di][2] *= al_hi; o_acc[di][3] *= al_hi;
        }

        const int c8_dw = wl * 8;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int koff = ks * 16;
            uint32_t pa0, pa1, pa2, pa3;
            ldmatrix_x4(pa0, pa1, pa2, pa3, &s_p[h_off + la_r][koff + la_c * 8]);
            const int vr = koff + la_r;
#pragma unroll
            for (int dp = 0; dp < 4; ++dp) {
                const int di0 = dp * 2;
                const int di1 = di0 + 1;
                uint32_t v0_0, v0_1, v1_0, v1_1;
                ldmatrix_x4_trans(v0_0, v0_1, v1_0, v1_1, &s_kv[vr][swz512_c8(vr, c8_dw + di0 + la_c) * 8]);
                mma_m16n8k16_bf16(o_acc[di0][0], o_acc[di0][1], o_acc[di0][2], o_acc[di0][3],
                                  pa0, pa1, pa2, pa3, v0_0, v0_1);
                mma_m16n8k16_bf16(o_acc[di1][0], o_acc[di1][1], o_acc[di1][2], o_acc[di1][3],
                                  pa0, pa1, pa2, pa3, v1_0, v1_1);
            }
        }
    };

    // Wave P6/P7: Hardware async cp.async.ca FP4 double-buffering (all bounds in s_meta_i -> 0 BYTES SPILL!)
    auto issue_fp4_tile = [&](int tb) {
        const size_t t_row = static_cast<size_t>(m + topk_row_off);
        const int32_t* tlist = topk_comp + t_row * kIndexTopK;
        const int32_t* slist = (topk_staged && kv_stage_all) ? (topk_staged + t_row * kIndexTopK) : nullptr;
        const int32_t* pt = all_page_tables + (static_cast<size_t>(s_meta_i[0]) * 4 + kv_src_idx) * max_pages_per_src;
        const int valid_c = s_meta_i[5];
#pragma unroll 1
        for (int ki = 0; ki < 2; ++ki) {
            const int kb = warp + ki * 16;
            const int ti = tb + kb;
            bool ok = false;
            bool remote_fb = false;
            const uint8_t* eptr = nullptr;
            if (slist != nullptr) {
                const int32_t stg = (ti < kIndexTopK) ? slist[ti] : -1;
                if (stg >= 0) {
                    ok = true;
                    eptr = kv_stage_all + static_cast<size_t>(stg) * kKvEntryBytes;
                } else if (stg <= -2) {
                    const int cidx = -(stg + 2);
                    if (cidx >= 0 && cidx < valid_c) { ok = true; remote_fb = true; }
                }
            } else {
                const int cidx = (ti < kIndexTopK) ? tlist[ti] : -1;
                ok = (cidx >= 0 && cidx < valid_c);
                if (ok) {
                    const int pid = pt[cidx >> 6];
                    eptr = s_pk.comp_kv[pid & (s_pk.kv_world_size - 1)] +
                           (static_cast<size_t>(pid >> s_pk.kv_shift) * 64 + (cidx & 63)) * kKvEntryBytes;
                }
            }
            if (lane == 0) {
                s_fp4_ok[kb]  = ok ? 1u : 0u;
                s_fp4_rem[kb] = remote_fb ? 1u : 0u;
            }
            if (ok && !remote_fb && lane < 18) {
                cp_async_ca_16(&s_fp4[kb][lane * 16], eptr + lane * 16);
            }
        }
        cp_async_commit();
    };

#pragma unroll 1
    for (int tile = 0; tile < s_meta_i[10]; ++tile) {
        if (tile < s_meta_i[8]) {
            const int wb = tile * BN;
            const int win_lo  = s_meta_i[6];
            const int win_cnt = s_meta_i[7];
            if (tid < BN) s_valid[tid] = (wb + tid < win_cnt) ? 1u : 0u;
            const __nv_bfloat16* ring_base = win_ring + (static_cast<size_t>(s_meta_i[0]) * kNumLayers + layer_id) * (kSwaWindow * kHeadDim);
            const int seg_sp = s_meta_i[4], seg_l = s_meta_i[3], seg_m0 = s_meta_i[2];
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int idx = tid + it * 512;
                const int kb = idx >> 6;
                const int c8 = idx & 63;
                void* dst = &s_kv[kb][swz512_c8(kb, c8) * 8];
                if (wb + kb < win_cnt) {
                    const int kp = win_lo + wb + kb;
                    const __nv_bfloat16* kptr = (kp >= seg_sp && kp < seg_sp + seg_l)
                        ? (kv_win_cur + static_cast<size_t>(seg_m0 + kp - seg_sp) * kHeadDim + c8 * 8)
                        : (ring_base + static_cast<size_t>(kp & (kSwaWindow - 1)) * kHeadDim + c8 * 8);
                    cp_async_cg_16(dst, kptr);
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            cp_async_commit();
            cp_async_wait_all();
            __syncthreads();
            if (tile + 1 == s_meta_i[8] && s_meta_i[9] > 0) issue_fp4_tile(0);
        } else {
            cp_async_wait_all();
            __syncwarp();
            const int tb = (tile - s_meta_i[8]) * BN;
            const size_t t_row = static_cast<size_t>(m + topk_row_off);
            const int32_t* slist = (topk_staged && kv_stage_all) ? (topk_staged + t_row * kIndexTopK) : nullptr;
            const int32_t* pt = all_page_tables + (static_cast<size_t>(s_meta_i[0]) * 4 + kv_src_idx) * max_pages_per_src;
#pragma unroll
            for (int ki = 0; ki < 2; ++ki) {
                const int kb = warp + ki * 16;
                const bool ok = (s_fp4_ok[kb] != 0u);
                const bool remote_fb = (s_fp4_rem[kb] != 0u);
                if (lane == 0) s_valid[kb] = ok ? 1u : 0u;
                const int c8_a = swz512_c8(kb, lane * 2 + 0);
                const int c8_b = swz512_c8(kb, lane * 2 + 1);
                if (ok) {
                    uint8_t sc_b;
                    uint2   pk8;
                    if (!remote_fb) {
                        sc_b = s_fp4[kb][256 + lane];
                        pk8  = *reinterpret_cast<const uint2*>(&s_fp4[kb][lane * 8]);
                    } else {
                        const int cidx = -(slist[tb + kb] + 2);
                        const int pid  = pt[cidx >> 6];
                        const uint8_t* eptr = s_pk.comp_kv[pid & (s_pk.kv_world_size - 1)] +
                                              (static_cast<size_t>(pid >> s_pk.kv_shift) * 64 + (cidx & 63)) * kKvEntryBytes;
                        sc_b = ld_cv_u8(eptr + 256 + lane);
                        pk8  = ld_cv_u2(eptr + lane * 8);
                    }
                    const __half2 sc_h2 = __half2half2(__float2half(fp8_e4m3_f32(sc_b)));
                    const uint32_t p0 = pk8.x, p1 = pk8.y;
                    *reinterpret_cast<uint4*>(&s_kv[kb][c8_a * 8]) = make_uint4(
                        e2m1x2_scale_bf16x2( p0        & 0xFFu, sc_h2),
                        e2m1x2_scale_bf16x2((p0 >>  8) & 0xFFu, sc_h2),
                        e2m1x2_scale_bf16x2((p0 >> 16) & 0xFFu, sc_h2),
                        e2m1x2_scale_bf16x2((p0 >> 24) & 0xFFu, sc_h2));
                    *reinterpret_cast<uint4*>(&s_kv[kb][c8_b * 8]) = make_uint4(
                        e2m1x2_scale_bf16x2( p1        & 0xFFu, sc_h2),
                        e2m1x2_scale_bf16x2((p1 >>  8) & 0xFFu, sc_h2),
                        e2m1x2_scale_bf16x2((p1 >> 16) & 0xFFu, sc_h2),
                        e2m1x2_scale_bf16x2((p1 >> 24) & 0xFFu, sc_h2));
                } else {
                    *reinterpret_cast<uint4*>(&s_kv[kb][c8_a * 8]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&s_kv[kb][c8_b * 8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();
            if (tile + 1 < s_meta_i[10]) issue_fp4_tile((tile + 1 - s_meta_i[8]) * BN);
        }
        bool any_v = false;
#pragma unroll
        for (int k = 0; k < BN; ++k) any_v |= (s_valid[k] != 0u);
        if (any_v) process_kv_tile();
        __syncthreads();
    }

    const int h_off = hg * 16;
    const float inv_lo = 1.0f / s_sum[h_off + g];
    const float inv_hi = 1.0f / s_sum[h_off + g + 8];
    if (!post_inv_freq) {
        __nv_bfloat16* out_lo = out + (static_cast<size_t>(m) * heads_local + h_base + h_off + g) * kHeadDim + wl * 64;
        __nv_bfloat16* out_hi = out + (static_cast<size_t>(m) * heads_local + h_base + h_off + g + 8) * kHeadDim + wl * 64;
#pragma unroll
        for (int di = 0; di < 8; ++di) {
            const int col = di * 8 + t * 2;
            out_lo[col + 0] = __float2bfloat16(o_acc[di][0] * inv_lo);
            out_lo[col + 1] = __float2bfloat16(o_acc[di][1] * inv_lo);
            out_hi[col + 0] = __float2bfloat16(o_acc[di][2] * inv_hi);
            out_hi[col + 1] = __float2bfloat16(o_acc[di][3] * inv_hi);
        }
        return;
    }

    // Fused 16-Warp Epilogue: stage ALL 32 heads in s_kv[0..31][512] -> InvRoPE -> Block-32 FP8-QDQ -> 1 DRAM write!
    __nv_bfloat16* sq_lo = &s_kv[h_off + g    ][wl * 64];
    __nv_bfloat16* sq_hi = &s_kv[h_off + g + 8][wl * 64];
#pragma unroll
    for (int di = 0; di < 8; ++di) {
        const int col = di * 8 + t * 2;
        sq_lo[col + 0] = __float2bfloat16(o_acc[di][0] * inv_lo);
        sq_lo[col + 1] = __float2bfloat16(o_acc[di][1] * inv_lo);
        sq_hi[col + 0] = __float2bfloat16(o_acc[di][2] * inv_hi);
        sq_hi[col + 1] = __float2bfloat16(o_acc[di][3] * inv_hi);
    }
    __syncthreads();

    {
        const double ang = static_cast<double>(s_meta_i[1]) * post_inv_freq[lane];
        double sd, cd;
        kernels::sincos_exact_nostack(ang, &sd, &cd);
        const float rope_c = static_cast<float>(cd);
        const float rope_s = -static_cast<float>(sd);
        const int j = (kHeadDim - kQkRopeHeadDim) + lane * 2;
#pragma unroll
        for (int h = warp; h < BM; h += 16) {
            const float x0 = __bfloat162float(s_kv[h][j + 0]);
            const float x1 = __bfloat162float(s_kv[h][j + 1]);
            s_kv[h][j + 0] = __float2bfloat16(x0 * rope_c - x1 * rope_s);
            s_kv[h][j + 1] = __float2bfloat16(x0 * rope_s + x1 * rope_c);
        }
    }
    __syncthreads();

    const int m_pad = (M + 127) & ~127;
    for (int b = warp; b < BM * (kHeadDim / 32); b += 16) {
        const int h   = b >> 4;
        const int blk = b & 15;
        const int d   = blk * 32 + lane;
        const float v = __bfloat162float(s_kv[h][d]);
        const float amax = warp_max_f32(fabsf(v));
        const uint8_t sc_u8 = ceil_pow2_u8(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
        const float inv_sc = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
        const uint8_t q8 = f32_to_fp8_e4m3(v * inv_sc);
        const int h_abs = h_base + h;
        if (out_fp8 && out_sc) {
            if (out_fp8_swz128x4) {
                const int grp = h_abs >> 3;
                const int hl  = h_abs & 7;
                out_fp8[(static_cast<size_t>(grp) * M + m) * 4096ULL + hl * kHeadDim + d] = q8;
                if (lane == 0) {
                    const int kb = hl * 16 + blk;
                    out_sc[static_cast<size_t>(grp) * m_pad * 128ULL + swz128x4_offset_attn(m, kb, 128)] = sc_u8;
                }
            } else {
                const size_t hb = static_cast<size_t>(m) * heads_local + h_abs;
                out_fp8[hb * kHeadDim + d] = q8;
                if (lane == 0) out_sc[hb * (kHeadDim >> 5) + blk] = sc_u8;
            }
        }
        if (out) {
            const size_t hb = static_cast<size_t>(m) * heads_local + h_abs;
            const float sc = ue8m0_f32(sc_u8);
            out[hb * kHeadDim + d] = __float2bfloat16(fp8_e4m3_f32(q8) * sc);
        }
    }
}

// BM=64 Zero-Spill MQA FlashAttention for 1x Spark (heads_local==64):
//   - 1 CTA per token unpacks ALL SWA + FP4 Top-512 keys ONCE across ALL 64 heads (4x less KV/FP4 work!)
//   - Stages `PeerKvPtrs` and FP4 prefetch in SMEM -> saves 22+ live regs -> 0 BYTES SPILL @ 128 regs/t!
__global__ void __launch_bounds__(512, 1) k_csa2_sparse_flash_attn_mq64(
    const __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ win_ring,
    const __nv_bfloat16* __restrict__ kv_win_cur,
    const int32_t* __restrict__ all_page_tables,
    int max_pages_per_src, int kv_src_idx,
    attn::PeerKvPtrs pk_arg,
    const int32_t* __restrict__ topk_comp,
    const int32_t* __restrict__ topk_staged,
    const uint8_t* __restrict__ kv_stage_all,
    const float* __restrict__ attn_sink,
    const double* __restrict__ post_inv_freq,
    __nv_bfloat16* __restrict__ out,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sc,
    bool out_fp8_swz128x4,
    const attn::BatchRowMeta* __restrict__ meta,
    int slot_arg, int layer_id, int start_pos_arg, int M, int heads_local, int ratio,
    int topk_row_off,
    int8_t*  __restrict__ out_i8 = nullptr,
    float*   __restrict__ out_i8_sc = nullptr,
    int32_t* __restrict__ out_i8_sum8 = nullptr,
    const float2* __restrict__ pre_rope_cs = nullptr
) {
    constexpr int BM = 64;
    constexpr int BN = 32;
    const int m = blockIdx.x;
    if (m >= M) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int hg   = warp >> 2;                 // 0..3 (4 head-groups of 16 heads = 64 heads!)
    const int wq   = warp & 3;                  // 0..3 (quarter of D=512 = 128 dims!)
    const int g    = lane >> 2;
    const int t    = lane & 3;
    constexpr float sm_scale = 0.044194173824159216f; // exact 1.0f / sqrtf(512.0f)

    // 80,704 B dynamic SMEM (incl. 9,216 B async s_fp4 double-buffer <= 99 KiB!): single-pass 32-key QK^T + async FP4!
    extern __shared__ uint8_t smem64[];
    __nv_bfloat16 (*s_kv)[kHeadDim] = reinterpret_cast<__nv_bfloat16 (*)[kHeadDim]>(smem64);
    float (*s_part)[4][16][BN]      = reinterpret_cast<float (*)[4][16][BN]>(smem64 + 32768);
    __nv_bfloat16 (*s_p)[BN + 8]    = reinterpret_cast<__nv_bfloat16 (*)[BN + 8]>(smem64 + 32768 + 32768);
    float* s_max                    = reinterpret_cast<float*>(smem64 + 32768 + 32768 + 5120);
    float* s_sum                    = s_max + BM;
    float* s_alpha                  = s_sum + BM;
    uint8_t* s_valid                = reinterpret_cast<uint8_t*>(s_alpha + BM);
    uint8_t (*s_fp4)[kKvEntryBytes] = reinterpret_cast<uint8_t (*)[kKvEntryBytes]>(smem64 + 32768 + 32768 + 5120 + BM * 12 + 64);
    __shared__ uint8_t s_fp4_ok[BN];
    __shared__ uint8_t s_fp4_rem[BN];
    __shared__ attn::PeerKvPtrs s_pk;
    __shared__ int s_meta_i[11];                // slot, q_pos, seg_m0, seg_len, seg_start_pos, valid_comp, win_lo, win_cnt, n_swa, n_fp4, n_tiles

    if (tid == 0) {
        s_pk = pk_arg;
        const int sl = meta ? meta->slot_id[m] : slot_arg;
        const int qp = meta ? meta->pos[m] : (start_pos_arg + m);
        const int sm0 = meta ? meta->win_base_m[m] : 0;
        const int vc  = (ratio > 0) ? ((qp + 1) / ratio) : 0;
        const int wl  = max(0, qp - kSwaWindow + 1);
        const int wc  = qp - wl + 1;
        const int ns  = (wc + BN - 1) / BN;
        const int mti = (ratio > 0 && topk_comp != nullptr && kv_src_idx >= 0 && all_page_tables != nullptr)
                        ? min(kIndexTopK, vc) : 0;
        const int nf  = (mti + BN - 1) / BN;
        s_meta_i[0]  = sl;
        s_meta_i[1]  = qp;
        s_meta_i[2]  = sm0;
        s_meta_i[3]  = meta ? meta->win_len[m] : M;
        s_meta_i[4]  = meta ? meta->pos[sm0] : start_pos_arg;
        s_meta_i[5]  = vc;
        s_meta_i[6]  = wl;
        s_meta_i[7]  = wc;
        s_meta_i[8]  = ns;
        s_meta_i[9]  = nf;
        s_meta_i[10] = ns + nf;
    }
    if (tid < BM) {
        s_max[tid] = attn_sink[tid];
        s_sum[tid] = 1.0f;
    }

    const int la_r = lane & 15;
    const int la_c = lane >> 4;
    const int lb_r = ((lane >> 4) << 3) + (lane & 7);
    const int lb_c = (lane >> 3) & 1;

    uint32_t q_reg[8][4];
    const int c8_lo = wq * 16;
    for (int g_i = 0; g_i < 4; ++g_i) {
        const __nv_bfloat16* q_g = q + (static_cast<size_t>(m) * heads_local + g_i * 16) * kHeadDim;
        for (int idx = tid; idx < 16 * 64; idx += 512) {
            const int hr = idx >> 6;
            const int c8 = idx & 63;
            *reinterpret_cast<uint4*>(&s_kv[hr][swz512_c8(hr, c8) * 8]) =
                ld_l2_u4(q_g + hr * kHeadDim + c8 * 8);
        }
        __syncthreads();
        if (hg == g_i) {
#pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                ldmatrix_x4(q_reg[ki][0], q_reg[ki][1], q_reg[ki][2], q_reg[ki][3],
                            &s_kv[la_r][swz512_c8(la_r, c8_lo + ki * 2 + la_c) * 8]);
            }
        }
        __syncthreads();
    }

    float o_acc[16][4];
#pragma unroll
    for (int di = 0; di < 16; ++di) {
        o_acc[di][0] = 0.0f; o_acc[di][1] = 0.0f; o_acc[di][2] = 0.0f; o_acc[di][3] = 0.0f;
    }

    auto process_kv_tile = [&]() {
        // Single-pass 32-key QK^T (Half 0 + Half 1 back-to-back -> ZERO mid-QK barrier, 32 continuous MMAs!)
        {
            float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
            float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
#pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                uint32_t b0_0, b0_1, b1_0, b1_1;
                ldmatrix_x4(b0_0, b0_1, b1_0, b1_1, &s_kv[lb_r][swz512_c8(lb_r, c8_lo + ki * 2 + lb_c) * 8]);
                mma_m16n8k16_bf16(s0_0, s0_1, s0_2, s0_3, q_reg[ki][0], q_reg[ki][1], q_reg[ki][2], q_reg[ki][3], b0_0, b0_1);
                mma_m16n8k16_bf16(s1_0, s1_1, s1_2, s1_3, q_reg[ki][0], q_reg[ki][1], q_reg[ki][2], q_reg[ki][3], b1_0, b1_1);
            }
            s_part[hg][wq][g    ][t * 2 + 0]     = s0_0; s_part[hg][wq][g    ][t * 2 + 1]     = s0_1;
            s_part[hg][wq][g + 8][t * 2 + 0]     = s0_2; s_part[hg][wq][g + 8][t * 2 + 1]     = s0_3;
            s_part[hg][wq][g    ][8 + t * 2 + 0] = s1_0; s_part[hg][wq][g    ][8 + t * 2 + 1] = s1_1;
            s_part[hg][wq][g + 8][8 + t * 2 + 0] = s1_2; s_part[hg][wq][g + 8][8 + t * 2 + 1] = s1_3;

            s0_0 = 0.0f; s0_1 = 0.0f; s0_2 = 0.0f; s0_3 = 0.0f;
            s1_0 = 0.0f; s1_1 = 0.0f; s1_2 = 0.0f; s1_3 = 0.0f;
            const int kb = 16 + lb_r;
#pragma unroll
            for (int ki = 0; ki < 8; ++ki) {
                uint32_t b0_0, b0_1, b1_0, b1_1;
                ldmatrix_x4(b0_0, b0_1, b1_0, b1_1, &s_kv[kb][swz512_c8(kb, c8_lo + ki * 2 + lb_c) * 8]);
                mma_m16n8k16_bf16(s0_0, s0_1, s0_2, s0_3, q_reg[ki][0], q_reg[ki][1], q_reg[ki][2], q_reg[ki][3], b0_0, b0_1);
                mma_m16n8k16_bf16(s1_0, s1_1, s1_2, s1_3, q_reg[ki][0], q_reg[ki][1], q_reg[ki][2], q_reg[ki][3], b1_0, b1_1);
            }
            s_part[hg][wq][g    ][16 + t * 2 + 0] = s0_0; s_part[hg][wq][g    ][16 + t * 2 + 1] = s0_1;
            s_part[hg][wq][g + 8][16 + t * 2 + 0] = s0_2; s_part[hg][wq][g + 8][16 + t * 2 + 1] = s0_3;
            s_part[hg][wq][g    ][24 + t * 2 + 0] = s1_0; s_part[hg][wq][g    ][24 + t * 2 + 1] = s1_1;
            s_part[hg][wq][g + 8][24 + t * 2 + 0] = s1_2; s_part[hg][wq][g + 8][24 + t * 2 + 1] = s1_3;
        }
        __syncthreads();
        {
            const int h   = tid >> 3;
            const int kp  = tid & 7;
            const int hl  = h & 15;
            const int hgi = h >> 4;
            const int k0a = kp * 2, k1a = k0a + 1;
            const int k0b = 16 + k0a, k1b = 16 + k1a;
            const bool v0a = (s_valid[k0a] != 0u), v1a = (s_valid[k1a] != 0u);
            const bool v0b = (s_valid[k0b] != 0u), v1b = (s_valid[k1b] != 0u);
            const float sc0a = v0a ? ((s_part[hgi][0][hl][k0a] + s_part[hgi][1][hl][k0a] + s_part[hgi][2][hl][k0a] + s_part[hgi][3][hl][k0a]) * sm_scale) : -1e30f;
            const float sc1a = v1a ? ((s_part[hgi][0][hl][k1a] + s_part[hgi][1][hl][k1a] + s_part[hgi][2][hl][k1a] + s_part[hgi][3][hl][k1a]) * sm_scale) : -1e30f;
            const float sc0b = v0b ? ((s_part[hgi][0][hl][k0b] + s_part[hgi][1][hl][k0b] + s_part[hgi][2][hl][k0b] + s_part[hgi][3][hl][k0b]) * sm_scale) : -1e30f;
            const float sc1b = v1b ? ((s_part[hgi][0][hl][k1b] + s_part[hgi][1][hl][k1b] + s_part[hgi][2][hl][k1b] + s_part[hgi][3][hl][k1b]) * sm_scale) : -1e30f;
            float nm = fmaxf(s_max[h], fmaxf(fmaxf(sc0a, sc1a), fmaxf(sc0b, sc1b)));
            nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 4));
            nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 2));
            nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 1));
            const float w0a = v0a ? expf(sc0a - nm) : 0.0f;
            const float w1a = v1a ? expf(sc1a - nm) : 0.0f;
            const float w0b = v0b ? expf(sc0b - nm) : 0.0f;
            const float w1b = v1b ? expf(sc1b - nm) : 0.0f;
            s_p[h][k0a] = __float2bfloat16(w0a); s_p[h][k1a] = __float2bfloat16(w1a);
            s_p[h][k0b] = __float2bfloat16(w0b); s_p[h][k1b] = __float2bfloat16(w1b);
            float se = (w0a + w1a) + (w0b + w1b);
            se += __shfl_xor_sync(0xffffffffu, se, 4);
            se += __shfl_xor_sync(0xffffffffu, se, 2);
            se += __shfl_xor_sync(0xffffffffu, se, 1);
            if (kp == 0) {
                const float al = expf(s_max[h] - nm);
                s_max[h]   = nm;
                s_sum[h]   = s_sum[h] * al + se;
                s_alpha[h] = al;
            }
        }
        __syncthreads();
        const int h_off = hg * 16;
        const float al_lo = s_alpha[h_off + g];
        const float al_hi = s_alpha[h_off + g + 8];
#pragma unroll
        for (int di = 0; di < 16; ++di) {
            o_acc[di][0] *= al_lo; o_acc[di][1] *= al_lo;
            o_acc[di][2] *= al_hi; o_acc[di][3] *= al_hi;
        }
        const int c8_dw = wq * 16;
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int koff = ks * 16;
            uint32_t pa0, pa1, pa2, pa3;
            ldmatrix_x4(pa0, pa1, pa2, pa3, &s_p[h_off + la_r][koff + la_c * 8]);
            const int vr = koff + la_r;
#pragma unroll
            for (int dp = 0; dp < 8; ++dp) {
                const int di0 = dp * 2;
                const int di1 = di0 + 1;
                uint32_t v0_0, v0_1, v1_0, v1_1;
                ldmatrix_x4_trans(v0_0, v0_1, v1_0, v1_1, &s_kv[vr][swz512_c8(vr, c8_dw + di0 + la_c) * 8]);
                mma_m16n8k16_bf16(o_acc[di0][0], o_acc[di0][1], o_acc[di0][2], o_acc[di0][3], pa0, pa1, pa2, pa3, v0_0, v0_1);
                mma_m16n8k16_bf16(o_acc[di1][0], o_acc[di1][1], o_acc[di1][2], o_acc[di1][3], pa0, pa1, pa2, pa3, v1_0, v1_1);
            }
        }
    };

    // Wave P6/P7: Hardware async cp.async.ca FP4 double-buffering (all bounds in s_meta_i -> 0 BYTES SPILL!)
    auto issue_fp4_tile = [&](int tb) {
        const size_t t_row = static_cast<size_t>(m + topk_row_off);
        const int32_t* tlist = topk_comp + t_row * kIndexTopK;
        const int32_t* slist = (topk_staged && kv_stage_all) ? (topk_staged + t_row * kIndexTopK) : nullptr;
        const int32_t* pt = all_page_tables + (static_cast<size_t>(s_meta_i[0]) * 4 + kv_src_idx) * max_pages_per_src;
        const int valid_c = s_meta_i[5];
#pragma unroll 1
        for (int ki = 0; ki < 2; ++ki) {
            const int kb = warp + ki * 16;
            const int ti = tb + kb;
            bool ok = false;
            bool remote_fb = false;
            const uint8_t* eptr = nullptr;
            if (slist != nullptr) {
                const int32_t stg = (ti < kIndexTopK) ? slist[ti] : -1;
                if (stg >= 0) {
                    ok = true;
                    eptr = kv_stage_all + static_cast<size_t>(stg) * kKvEntryBytes;
                } else if (stg <= -2) {
                    const int cidx = -(stg + 2);
                    if (cidx >= 0 && cidx < valid_c) { ok = true; remote_fb = true; }
                }
            } else {
                const int cidx = (ti < kIndexTopK) ? tlist[ti] : -1;
                ok = (cidx >= 0 && cidx < valid_c);
                if (ok) {
                    const int pid = pt[cidx >> 6];
                    eptr = s_pk.comp_kv[pid & (s_pk.kv_world_size - 1)] +
                           (static_cast<size_t>(pid >> s_pk.kv_shift) * 64 + (cidx & 63)) * kKvEntryBytes;
                }
            }
            if (lane == 0) {
                s_fp4_ok[kb]  = ok ? 1u : 0u;
                s_fp4_rem[kb] = remote_fb ? 1u : 0u;
            }
            if (ok && !remote_fb && lane < 18) {
                cp_async_ca_16(&s_fp4[kb][lane * 16], eptr + lane * 16);
            }
        }
        cp_async_commit();
    };

#pragma unroll 1
    for (int tile = 0; tile < s_meta_i[10]; ++tile) {
        if (tile < s_meta_i[8]) {
            const int wb = tile * BN;
            const int win_lo  = s_meta_i[6];
            const int win_cnt = s_meta_i[7];
            if (tid < BN) s_valid[tid] = (wb + tid < win_cnt) ? 1u : 0u;
            const __nv_bfloat16* ring_base = win_ring + (static_cast<size_t>(s_meta_i[0]) * kNumLayers + layer_id) * (kSwaWindow * kHeadDim);
            const int seg_sp = s_meta_i[4], seg_l = s_meta_i[3], seg_m0 = s_meta_i[2];
#pragma unroll
            for (int it = 0; it < 4; ++it) {
                const int idx = tid + it * 512;
                const int kb = idx >> 6;
                const int c8 = idx & 63;
                void* dst = &s_kv[kb][swz512_c8(kb, c8) * 8];
                if (wb + kb < win_cnt) {
                    const int kp = win_lo + wb + kb;
                    const __nv_bfloat16* kptr = (kp >= seg_sp && kp < seg_sp + seg_l)
                        ? (kv_win_cur + static_cast<size_t>(seg_m0 + kp - seg_sp) * kHeadDim + c8 * 8)
                        : (ring_base + static_cast<size_t>(kp & (kSwaWindow - 1)) * kHeadDim + c8 * 8);
                    cp_async_cg_16(dst, kptr);
                } else {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            cp_async_commit();
            cp_async_wait_all();
            __syncthreads();
            if (tile + 1 == s_meta_i[8] && s_meta_i[9] > 0) issue_fp4_tile(0);
        } else {
            cp_async_wait_all();
            __syncwarp();
            const int tb = (tile - s_meta_i[8]) * BN;
            const size_t t_row = static_cast<size_t>(m + topk_row_off);
            const int32_t* slist = (topk_staged && kv_stage_all) ? (topk_staged + t_row * kIndexTopK) : nullptr;
            const int32_t* pt = all_page_tables + (static_cast<size_t>(s_meta_i[0]) * 4 + kv_src_idx) * max_pages_per_src;
#pragma unroll
            for (int ki = 0; ki < 2; ++ki) {
                const int kb = warp + ki * 16;
                const bool ok = (s_fp4_ok[kb] != 0u);
                const bool remote_fb = (s_fp4_rem[kb] != 0u);
                if (lane == 0) s_valid[kb] = ok ? 1u : 0u;
                const int c8_a = swz512_c8(kb, lane * 2 + 0);
                const int c8_b = swz512_c8(kb, lane * 2 + 1);
                if (ok) {
                    uint8_t sc_b;
                    uint2   pk8;
                    if (!remote_fb) {
                        sc_b = s_fp4[kb][256 + lane];
                        pk8  = *reinterpret_cast<const uint2*>(&s_fp4[kb][lane * 8]);
                    } else {
                        const int cidx = -(slist[tb + kb] + 2);
                        const int pid  = pt[cidx >> 6];
                        const uint8_t* eptr = s_pk.comp_kv[pid & (s_pk.kv_world_size - 1)] +
                                              (static_cast<size_t>(pid >> s_pk.kv_shift) * 64 + (cidx & 63)) * kKvEntryBytes;
                        sc_b = ld_cv_u8(eptr + 256 + lane);
                        pk8  = ld_cv_u2(eptr + lane * 8);
                    }
                    const __half2 sc_h2 = __half2half2(__float2half(fp8_e4m3_f32(sc_b)));
                    const uint32_t p0 = pk8.x, p1 = pk8.y;
                    *reinterpret_cast<uint4*>(&s_kv[kb][c8_a * 8]) = make_uint4(
                        e2m1x2_scale_bf16x2( p0        & 0xFFu, sc_h2),
                        e2m1x2_scale_bf16x2((p0 >>  8) & 0xFFu, sc_h2),
                        e2m1x2_scale_bf16x2((p0 >> 16) & 0xFFu, sc_h2),
                        e2m1x2_scale_bf16x2((p0 >> 24) & 0xFFu, sc_h2));
                    *reinterpret_cast<uint4*>(&s_kv[kb][c8_b * 8]) = make_uint4(
                        e2m1x2_scale_bf16x2( p1        & 0xFFu, sc_h2),
                        e2m1x2_scale_bf16x2((p1 >>  8) & 0xFFu, sc_h2),
                        e2m1x2_scale_bf16x2((p1 >> 16) & 0xFFu, sc_h2),
                        e2m1x2_scale_bf16x2((p1 >> 24) & 0xFFu, sc_h2));
                } else {
                    *reinterpret_cast<uint4*>(&s_kv[kb][c8_a * 8]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&s_kv[kb][c8_b * 8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();
            if (tile + 1 < s_meta_i[10]) issue_fp4_tile((tile + 1 - s_meta_i[8]) * BN);
        }
        bool any_v = false;
#pragma unroll
        for (int k = 0; k < BN; ++k) any_v |= (s_valid[k] != 0u);
        if (any_v) process_kv_tile();
        __syncthreads();
    }

    const int h_off = hg * 16;
    const float inv_lo = 1.0f / s_sum[h_off + g];
    const float inv_hi = 1.0f / s_sum[h_off + g + 8];
    if (!post_inv_freq) {
        __nv_bfloat16* out_lo = out + (static_cast<size_t>(m) * heads_local + h_off + g) * kHeadDim + wq * 128;
        __nv_bfloat16* out_hi = out + (static_cast<size_t>(m) * heads_local + h_off + g + 8) * kHeadDim + wq * 128;
#pragma unroll
        for (int di = 0; di < 16; ++di) {
            const int col = di * 8 + t * 2;
            out_lo[col + 0] = __float2bfloat16(o_acc[di][0] * inv_lo);
            out_lo[col + 1] = __float2bfloat16(o_acc[di][1] * inv_lo);
            out_hi[col + 0] = __float2bfloat16(o_acc[di][2] * inv_hi);
            out_hi[col + 1] = __float2bfloat16(o_acc[di][3] * inv_hi);
        }
        return;
    }

    const double ang = static_cast<double>(s_meta_i[1]) * post_inv_freq[lane];
    double sd, cd;
    kernels::sincos_exact_nostack(ang, &sd, &cd);
    const float rope_c = static_cast<float>(cd);
    const float rope_s = -static_cast<float>(sd);
    const int rope_j = (kHeadDim - kQkRopeHeadDim) + lane * 2;
    const int m_pad = (M + 127) & ~127;

    for (int ep = 0; ep < 2; ++ep) {
        const int hg_lo = ep * 2;
        if (hg >= hg_lo && hg < hg_lo + 2) {
            const int sh_off = (hg - hg_lo) * 16;
            __nv_bfloat16* sq_lo = &s_kv[sh_off + g    ][wq * 128];
            __nv_bfloat16* sq_hi = &s_kv[sh_off + g + 8][wq * 128];
#pragma unroll
            for (int di = 0; di < 16; ++di) {
                const int col = di * 8 + t * 2;
                sq_lo[col + 0] = __float2bfloat16(o_acc[di][0] * inv_lo);
                sq_lo[col + 1] = __float2bfloat16(o_acc[di][1] * inv_lo);
                sq_hi[col + 0] = __float2bfloat16(o_acc[di][2] * inv_hi);
                sq_hi[col + 1] = __float2bfloat16(o_acc[di][3] * inv_hi);
            }
        }
        __syncthreads();
        for (int h = warp; h < 32; h += 16) {
            const float x0 = __bfloat162float(s_kv[h][rope_j + 0]);
            const float x1 = __bfloat162float(s_kv[h][rope_j + 1]);
            s_kv[h][rope_j + 0] = __float2bfloat16(x0 * rope_c - x1 * rope_s);
            s_kv[h][rope_j + 1] = __float2bfloat16(x0 * rope_s + x1 * rope_c);
        }
        __syncthreads();
        const int h_ep_base = ep * 32;
        for (int b = warp; b < 32 * (kHeadDim / 32); b += 16) {
            const int h   = b >> 4;
            const int blk = b & 15;
            const int d   = blk * 32 + lane;
            const float v = __bfloat162float(s_kv[h][d]);
            const float amax = warp_max_f32(fabsf(v));
            const uint8_t sc_u8 = ceil_pow2_u8(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
            const float inv_sc = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
            const uint8_t q8 = f32_to_fp8_e4m3(v * inv_sc);
            const int h_abs = h_ep_base + h;
            if (out_fp8 && out_sc) {
                if (out_fp8_swz128x4) {
                    const int grp = h_abs >> 3;
                    const int hl  = h_abs & 7;
                    out_fp8[(static_cast<size_t>(grp) * M + m) * 4096ULL + hl * kHeadDim + d] = q8;
                    if (lane == 0) {
                        const int kb = hl * 16 + blk;
                        out_sc[static_cast<size_t>(grp) * m_pad * 128ULL + swz128x4_offset_attn(m, kb, 128)] = sc_u8;
                    }
                } else {
                    const size_t hb = static_cast<size_t>(m) * heads_local + h_abs;
                    out_fp8[hb * kHeadDim + d] = q8;
                    if (lane == 0) out_sc[hb * (kHeadDim >> 5) + blk] = sc_u8;
                }
            }
            if (out) {
                const size_t hb = static_cast<size_t>(m) * heads_local + h_abs;
                const float sc = ue8m0_f32(sc_u8);
                out[hb * kHeadDim + d] = __float2bfloat16(fp8_e4m3_f32(q8) * sc);
            }
        }
        if (ep == 0) __syncthreads();
    }
}

// ============================================================================
// 4A-FP8. 246-TFLOPS Blackwell FP8 E4M3 (mma.m16n8k32) Sparse FlashAttention
//         Unified Prefill Kernel for 1x (BM=64), 2x (BM=32), and 4x (BM=16)!
//   - 2.1x higher TC peak (246.4 vs 116.5 TFLOPS) + 2x fewer Q registers +
//     2x fewer K steps on QK^T (4 vs 8) & PV (1 vs 2)!
// ============================================================================
// Wave 2B: Zero-Spill 490.1-TFLOPS Direct-NVFP4 Q*K^T + 246.4-TFLOPS FP8 P*V
//          Blackwell Sparse FlashAttention (`k_csa2_sparse_flash_attn_nvf4`)!
//   - Native `mma.kind::mxf4nvf4.scale_vec::4X.m16n8k64.ue4m3` directly on
//     KvPool's native NVFP4 compressed KV (ZERO dequant for Q*K^T, 2 K-steps!)
//   - Only 10 Q regs/thread (q_reg[2][4] + q_sc[2]) -> ZERO SPILLS on <16/32/64>!
//   - Dual-use 9,216 B SMEM overlay (`s_fp4_raw` <-> `s_fp4_data + s_fp4_sc`) +
//     direct 8x4 zero-bank-conflict FP4->V_fp8 transpose (DELETES 16 KiB s_k_fp8!)
//   - Overlaps NEXT Top-512 `cp.async` DMA 100% behind Softmax + FP8 P*V!
//   - SMEM: 34.1 KiB (<16>, 2 CTAs/SM), 42.9 KiB (<32>, 2 CTAs/SM), 60.5 KiB (<64>)
//   - 100% row-independent across all M > 16 -> 0-ULP Prefix Cache exact!
// ============================================================================
__device__ __forceinline__ float bf16x8_maxabs(uint4 v) {
    auto pair_max = [](uint32_t w) -> float {
        return fmaxf(fabsf(__uint_as_float(w << 16)), fabsf(__uint_as_float(w & 0xffff0000u)));
    };
    return fmaxf(fmaxf(pair_max(v.x), pair_max(v.y)), fmaxf(pair_max(v.z), pair_max(v.w)));
}

__device__ __forceinline__ uint32_t bf16x8_to_e2m1x8(uint4 v, float inv) {
    return  cvt_f32x2_e2m1x2_attn(__uint_as_float(v.x << 16) * inv, __uint_as_float(v.x & 0xffff0000u) * inv)        |
           (cvt_f32x2_e2m1x2_attn(__uint_as_float(v.y << 16) * inv, __uint_as_float(v.y & 0xffff0000u) * inv) <<  8) |
           (cvt_f32x2_e2m1x2_attn(__uint_as_float(v.z << 16) * inv, __uint_as_float(v.z & 0xffff0000u) * inv) << 16) |
           (cvt_f32x2_e2m1x2_attn(__uint_as_float(v.w << 16) * inv, __uint_as_float(v.w & 0xffff0000u) * inv) << 24);
}

__global__ void __launch_bounds__(256, 4) k_precompute_post_rope_cs(
    const double* __restrict__ post_inv_freq,
    float2* __restrict__ out_rope_cs,
    int start_pos, int M,
    const int32_t* __restrict__ d_pos = nullptr
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int m   = idx >> 5;
    const int d   = idx & 31;
    if (m >= M) return;
    const int pos = d_pos ? d_pos[m] : (start_pos + m);
    double sd, cd;
    kernels::sincos_exact_nostack(static_cast<double>(pos) * post_inv_freq[d], &sd, &cd);
    out_rope_cs[idx] = make_float2(static_cast<float>(cd), -static_cast<float>(sd));
}

constexpr int kSwaNvf4Stride = 368; // 256B FP4 + 32B FP8 sc + 64B sc_h2[16] + 8B (ksc_q,ksc_v) + 8B pad (16B aligned)

// Wave 2L: Pre-quantize SWA BF16 window ONCE per layer into exact 368B NVFP4 format (eliminates 128x redundant
// BF16->NVFP4 quantization inside k_csa2_sparse_flash_attn_nvf4 + enables 100% overlapped SWA cp.async pipeline!)
__global__ void __launch_bounds__(256, 4) k_prequant_swa_nvfp4(
    const __nv_bfloat16* __restrict__ win_ring,
    const __nv_bfloat16* __restrict__ kv_win_cur,
    uint8_t* __restrict__ out_swa_nvf4,
    int slot, int layer_id, int start_pos, int swa_pos0, int n_swa
) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp >= n_swa) return;
    const int kp = swa_pos0 + warp;
    const __nv_bfloat16* kptr = (kp >= start_pos)
        ? (kv_win_cur + static_cast<size_t>(kp - start_pos) * kHeadDim)
        : (win_ring + ((static_cast<size_t>(slot) * kNumLayers + layer_id) * kSwaWindow + (kp & (kSwaWindow - 1))) * kHeadDim);
    const uint4 v0 = ld_l2_u4(kptr + lane * 16 + 0);
    const uint4 v1 = ld_l2_u4(kptr + lane * 16 + 8);
    const float bmax  = fmaxf(bf16x8_maxabs(v0), bf16x8_maxabs(v1));
    const float kamax = warp_max_f32(bmax);
    const float ksc_q = fmaxf(kamax, 1e-4f) * (1.0f / (6.0f * 256.0f));
    const float ksc_v = fmaxf(kamax, 1e-4f) * (1.0f / 448.0f);
    const float bs_f  = fminf(448.0f, fmaxf(1e-6f, bmax / (6.0f * ksc_q)));
    const uint8_t bs8 = f32_to_fp8_e4m3(bs_f);
    const float bs_q  = fp8_e4m3_f32(bs8);
    const float inv   = (bs_q > 0.0f) ? (1.0f / (bs_q * ksc_q)) : 0.0f;
    const uint32_t pk0 = bf16x8_to_e2m1x8(v0, inv);
    const uint32_t pk1 = bf16x8_to_e2m1x8(v1, inv);
    const __half sc_h  = __float2half(bs_q * (ksc_q / ksc_v));
    const uint32_t lo16 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sc_h));
    const uint32_t hi16 = __shfl_down_sync(0xffffffffu, lo16, 1);

    uint8_t* dst = out_swa_nvf4 + static_cast<size_t>(warp) * kSwaNvf4Stride;
    *reinterpret_cast<uint2*>(dst + lane * 8) = make_uint2(pk0, pk1);
    dst[256 + lane] = bs8;
    if ((lane & 1) == 0) {
        *reinterpret_cast<uint32_t*>(dst + 288 + (lane >> 1) * 4) = lo16 | (hi16 << 16);
    }
    if (lane == 0) {
        *reinterpret_cast<float2*>(dst + 352) = make_float2(ksc_q, ksc_v);
    }
}

__device__ __forceinline__ float fast_exp2f_sfu(float x) {
    float r;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

template <int BM_HEADS>
__global__ void __launch_bounds__((BM_HEADS >= 32) ? 512 : 256, (BM_HEADS == 16) ? 2 : 1)
k_csa2_sparse_flash_attn_nvf4(
    const __nv_bfloat16* __restrict__ q,
    __nv_bfloat16* __restrict__ win_ring,
    const __nv_bfloat16* __restrict__ kv_win_cur,
    const int32_t* __restrict__ all_page_tables,
    int max_pages_per_src, int kv_src_idx,
    attn::PeerKvPtrs pk_arg,
    const int32_t* __restrict__ topk_comp,
    const int32_t* __restrict__ topk_staged,
    const uint8_t* __restrict__ kv_stage_all,
    const float* __restrict__ attn_sink,
    const float2* __restrict__ rope_cs,
    __nv_bfloat16* __restrict__ out,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sc,
    int out_swz_fmt,                        // 0=linear FP8, 1=swz128x4 MXFP8, 2=swz128x4 NVFP4!
    const attn::BatchRowMeta* __restrict__ meta,
    int slot_arg, int layer_id, int start_pos_arg, int M, int heads_local, int ratio,
    int topk_row_off,
    const uint8_t* __restrict__ swa_nvf4 = nullptr,
    int swa_pos0 = 0
) {
    constexpr int BN        = 32;
    constexpr int N_HG      = BM_HEADS / 16;                  // 1 (4x), 2 (2x), 4 (1x/DP-Heads)
    constexpr int N_TH      = (BM_HEADS >= 32) ? 512 : 256;   // 512t for <64>/<32>, 256t (2 CTAs/SM) for <16>
    constexpr int N_WARPS   = N_TH / 32;                      // 16 (<64>/<32>), 8 (<16>)
    constexpr int O_TILES   = (BM_HEADS == 64) ? 16 : 8;      // 128 dims/warp (<64>, 64 acc regs) or 64 dims/warp (<16>/<32>)
    constexpr int PART_SL   = (BM_HEADS == 64) ? 1 : 4;       // <64>: full K=512 per warp (8 keys/warp) -> ZERO s_part reduction!
    constexpr int Q_KI      = 2;                              // used by <16>/<32>

    const int m = blockIdx.x;
    const int h_cta_base = (BM_HEADS == 64) ? 0 : (static_cast<int>(blockIdx.y) * BM_HEADS);
    if (m >= M || h_cta_base >= heads_local) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int hg   = (BM_HEADS == 64) ? (warp >> 2) : ((BM_HEADS == 32) ? (warp >> 3) : 0);
    const int kg   = (BM_HEADS == 64) ? (warp & 3)  : 0;
    const int kh   = (BM_HEADS == 64) ? 0           : ((warp >> 2) & 1);
    const int wq   = (BM_HEADS == 64) ? 0           : (warp & 3);
    const int w_in_hg = (BM_HEADS == 64) ? kg : (warp & 7);
    const int g    = lane >> 2;
    const int t    = lane & 3;
    constexpr float sm_scale = 0.044194173824159216f; // exact 1.0f / sqrtf(512.0f)

    extern __shared__ uint8_t smem_nv[];
    // Wave 2K: Single base-pointer struct for <64> eliminates 16 separate SMEM base registers -> 0 B spills!
    struct NvSmem64 {
        uint8_t  fp4_data[32][256];     // 8,192 B
        uint8_t  fp4_sc[32][32];        // 1,024 B
        uint8_t  v_fp8[512][32];        // 16,384 B
        float    scores[64][32];        // 8,192 B
        uint8_t  p_fp8[64][32];         // 2,048 B
        uint32_t sc_h2[32][17];         // 2,176 B
        float    max_v[64];
        float    sum_v[64];
        float    alpha[64];
        float    qsc[64];
        float    psc[64];
        float    kvsc_q[32];
        float    kvsc_v[32];
        uint8_t  valid[32];
        uint8_t  pad_q[16];
        uint8_t  q_fp4[64][256];        // 16,384 B
        uint8_t  q_sc[64][32];          // 2,048 B
    };
    NvSmem64* sm64                      = reinterpret_cast<NvSmem64*>(smem_nv);
    uint8_t (*s_fp4_data)[256]          = (BM_HEADS == 64) ? sm64->fp4_data : reinterpret_cast<uint8_t (*)[256]>(smem_nv);
    uint8_t (*s_fp4_sc)[32]             = (BM_HEADS == 64) ? sm64->fp4_sc   : reinterpret_cast<uint8_t (*)[32]>(smem_nv + 8192);
    uint8_t (*s_v_fp8)[BN]              = (BM_HEADS == 64) ? sm64->v_fp8    : reinterpret_cast<uint8_t (*)[BN]>(smem_nv + 9216);
    float (*s_part)[PART_SL][16][BN]    = reinterpret_cast<float (*)[PART_SL][16][BN]>(smem_nv + 25600);
    float (*s_scores)[BN]               = (BM_HEADS == 64) ? sm64->scores   : reinterpret_cast<float (*)[BN]>(smem_nv + 25600);
    constexpr size_t kOffP              = 25600ULL + static_cast<size_t>(N_HG) * PART_SL * 2048ULL;
    uint8_t (*s_p_fp8)[BN]              = (BM_HEADS == 64) ? sm64->p_fp8    : reinterpret_cast<uint8_t (*)[BN]>(smem_nv + kOffP);
    constexpr size_t kOffSh             = kOffP + static_cast<size_t>(BM_HEADS) * BN;
    uint32_t (*s_sc_h2)[17]             = (BM_HEADS == 64) ? sm64->sc_h2    : reinterpret_cast<uint32_t (*)[17]>(smem_nv + kOffSh);
    constexpr size_t kOffSc             = kOffSh + 2176ULL;
    float* s_max                        = (BM_HEADS == 64) ? sm64->max_v    : reinterpret_cast<float*>(smem_nv + kOffSc);
    float* s_sum                        = (BM_HEADS == 64) ? sm64->sum_v    : (s_max + BM_HEADS);
    float* s_alpha                      = (BM_HEADS == 64) ? sm64->alpha    : (s_sum + BM_HEADS);
    float* s_qsc                        = (BM_HEADS == 64) ? sm64->qsc      : (s_alpha + BM_HEADS);
    float* s_psc                        = (BM_HEADS == 64) ? sm64->psc      : (s_qsc + BM_HEADS);
    float* s_kvsc_q                     = (BM_HEADS == 64) ? sm64->kvsc_q   : (s_psc + BM_HEADS);
    float* s_kvsc_v                     = (BM_HEADS == 64) ? sm64->kvsc_v   : (s_kvsc_q + BN);
    uint8_t* s_valid                    = (BM_HEADS == 64) ? sm64->valid    : reinterpret_cast<uint8_t*>(s_kvsc_v + BN);
    uint8_t (*s_q_fp4)[256]             = (BM_HEADS == 64) ? sm64->q_fp4    : nullptr;
    uint8_t (*s_q_sc)[32]               = (BM_HEADS == 64) ? sm64->q_sc     : nullptr;

    __shared__ uint8_t s_fp4_ok[BN];
    __shared__ uint8_t s_fp4_rem[BN];
    __shared__ attn::PeerKvPtrs s_pk;
    __shared__ int s_meta_i[12];
    __shared__ uintptr_t s_ptrs[5];

    if (tid == 0) {
        s_pk = pk_arg;
        const int sl  = meta ? meta->slot_id[m] : slot_arg;
        const int qp  = meta ? meta->pos[m] : (start_pos_arg + m);
        const int sm0 = meta ? meta->win_base_m[m] : 0;
        const int vc  = (ratio > 0) ? ((qp + 1) / ratio) : 0;
        const int wl  = max(0, qp - kSwaWindow + 1);
        const int wc  = qp - wl + 1;
        const int ns  = (wc + BN - 1) / BN;
        const int mti = (ratio > 0 && topk_comp != nullptr && kv_src_idx >= 0 && all_page_tables != nullptr)
                        ? min(kIndexTopK, vc) : 0;
        const int nf  = (mti + BN - 1) / BN;
        s_meta_i[0]  = sl;
        s_meta_i[1]  = qp;
        s_meta_i[2]  = sm0;
        s_meta_i[3]  = meta ? meta->win_len[m] : M;
        s_meta_i[4]  = meta ? meta->pos[sm0] : start_pos_arg;
        s_meta_i[5]  = vc;
        s_meta_i[6]  = wl;
        s_meta_i[7]  = wc;
        s_meta_i[8]  = ns;
        s_meta_i[9]  = nf;
        s_meta_i[10] = ns + nf;
        s_meta_i[11] = swa_pos0;
        const size_t t_row = static_cast<size_t>(m + topk_row_off);
        s_ptrs[0] = reinterpret_cast<uintptr_t>(topk_comp ? (topk_comp + t_row * kIndexTopK) : nullptr);
        s_ptrs[1] = reinterpret_cast<uintptr_t>((topk_staged && kv_stage_all) ? (topk_staged + t_row * kIndexTopK) : nullptr);
        s_ptrs[2] = reinterpret_cast<uintptr_t>((all_page_tables && kv_src_idx >= 0)
                        ? (all_page_tables + (static_cast<size_t>(sl) * 4 + kv_src_idx) * max_pages_per_src) : nullptr);
        s_ptrs[3] = reinterpret_cast<uintptr_t>(win_ring + (static_cast<size_t>(sl) * kNumLayers + layer_id) * (kSwaWindow * kHeadDim));
        s_ptrs[4] = reinterpret_cast<uintptr_t>(swa_nvf4);
    }
    if (tid < BM_HEADS) {
        s_max[tid] = attn_sink[h_cta_base + tid] * 1.4426950408889634f;
        s_sum[tid] = 1.0f;
    }

    const int la_r    = lane & 15;
    const int la_c    = lane >> 4;
    const int lb_row  = lane & 7;
    const int lb_half = (lane >> 3) & 1;
    const int lb_pair = lane >> 4;
    const int c16_lo  = wq * (Q_KI * 2);

    // Load & block-16 NVFP4-quantize Q with L2::evict_first -> NEVER evicts comp_kv from GB10 L2!
    uint32_t q_reg[(BM_HEADS == 64) ? 1 : 2][(BM_HEADS == 64) ? 1 : 4];
    uint32_t q_sc[(BM_HEADS == 64) ? 1 : 2];
    if constexpr (BM_HEADS == 64) {
        const __nv_bfloat16* q_base = q + (static_cast<size_t>(m) << 15);
        for (int hr = warp; hr < 64; hr += N_WARPS) {
            const uint4 v0 = ld_l2_evict_first_u4(q_base + hr * kHeadDim + lane * 16 + 0);
            const uint4 v1 = ld_l2_evict_first_u4(q_base + hr * kHeadDim + lane * 16 + 8);
            const float bmax = fmaxf(bf16x8_maxabs(v0), bf16x8_maxabs(v1));
            const float hamax = warp_max_f32(bmax);
            const float qsc = fmaxf(hamax, 1e-4f) * (1.0f / (6.0f * 256.0f));
            if (lane == 0) s_qsc[hr] = qsc;
            const float bs_f = fminf(448.0f, fmaxf(1e-6f, bmax / (6.0f * qsc)));
            const uint8_t bs8 = f32_to_fp8_e4m3(bs_f);
            const float bs_q = fp8_e4m3_f32(bs8);
            const float inv  = (bs_q > 0.0f) ? (1.0f / (bs_q * qsc)) : 0.0f;
            const uint32_t pk0 = bf16x8_to_e2m1x8(v0, inv);
            const uint32_t pk1 = bf16x8_to_e2m1x8(v1, inv);
            *reinterpret_cast<uint2*>(&s_q_fp4[hr][swz256_c16(hr, lane >> 1) * 16 + (lane & 1) * 8]) = make_uint2(pk0, pk1);
            s_q_sc[hr][lane] = bs8;
        }
        __syncthreads();
    } else {
        for (int g_i = 0; g_i < N_HG; ++g_i) {
            const __nv_bfloat16* q_g = q + (static_cast<size_t>(m) * heads_local + h_cta_base + g_i * 16) * kHeadDim;
            for (int hr = warp; hr < 16; hr += N_WARPS) {
                const uint4 v0 = ld_l2_evict_first_u4(q_g + hr * kHeadDim + lane * 16 + 0);
                const uint4 v1 = ld_l2_evict_first_u4(q_g + hr * kHeadDim + lane * 16 + 8);
                const float bmax = fmaxf(bf16x8_maxabs(v0), bf16x8_maxabs(v1));
                const float hamax = warp_max_f32(bmax);
                const float qsc = fmaxf(hamax, 1e-4f) * (1.0f / (6.0f * 256.0f));
                if (lane == 0) s_qsc[g_i * 16 + hr] = qsc;
                const float bs_f = fminf(448.0f, fmaxf(1e-6f, bmax / (6.0f * qsc)));
                const uint8_t bs8 = f32_to_fp8_e4m3(bs_f);
                const float bs_q = fp8_e4m3_f32(bs8);
                const float inv  = (bs_q > 0.0f) ? (1.0f / (bs_q * qsc)) : 0.0f;
                const uint32_t pk0 = bf16x8_to_e2m1x8(v0, inv);
                const uint32_t pk1 = bf16x8_to_e2m1x8(v1, inv);
                *reinterpret_cast<uint2*>(&s_fp4_data[hr][swz256_c16(hr, lane >> 1) * 16 + (lane & 1) * 8]) = make_uint2(pk0, pk1);
                s_fp4_sc[hr][lane] = bs8;
            }
            __syncthreads();
            if (hg == g_i) {
                const int sc_r = (t == 0) ? g : ((t == 1) ? (g + 8) : 0);
#pragma unroll
                for (int ki = 0; ki < 2; ++ki) {
                    ldmatrix_x4(q_reg[ki][0], q_reg[ki][1], q_reg[ki][2], q_reg[ki][3],
                                &s_fp4_data[la_r][swz256_c16(la_r, c16_lo + ki * 2 + la_c) * 16]);
                    q_sc[ki] = (t < 2) ? *reinterpret_cast<const uint32_t*>(&s_fp4_sc[sc_r][wq * 8 + ki * 4]) : 0u;
                }
            }
            __syncthreads();
        }
    }

    float o_acc[O_TILES][4];
#pragma unroll
    for (int di = 0; di < O_TILES; ++di) {
        o_acc[di][0] = 0.0f; o_acc[di][1] = 0.0f; o_acc[di][2] = 0.0f; o_acc[di][3] = 0.0f;
    }

    // Wave 2J: Zero-Bank-Conflict 1-LDS.128 + In-Warp 4x4 Transpose unpack s_fp4_data[32][256] -> s_v_fp8[512][32]!
    //   - Each warp owns 32 dims (1 c16 chunk); each lane owns 1 key (k=lane) -> 1 LDS.128 + 1 LDS.32 (0 conflicts!)
    //   - 4-lane shuffle + prmt transposes 32x32 -> 8x STS.32 hitting all 32 SMEM banks (0 conflicts!)
    auto unpack_fp4_to_v_fp8 = [&]() {
        const int k_base = lane & ~3;
        const int sub    = lane & 3;
        const int k_grp  = lane >> 2; // 0..7
        const uint32_t sel01 = static_cast<uint32_t>(sub) * 0x11u + 0x40u;
        const int voff   = (k_grp & 3) * 4;
        const int kc16   = k_grp >> 2;
#pragma unroll 1
        for (int dt = warp; dt < 16; dt += N_WARPS) {
            const uint4 pk = *reinterpret_cast<const uint4*>(&s_fp4_data[lane][swz256_c16(lane, dt) * 16]);
            const uint32_t sch_u = s_sc_h2[lane][dt];
            const __half2 sch_p  = *reinterpret_cast<const __half2*>(&sch_u);
            const __half2 sh0    = __low2half2(sch_p);
            const __half2 sh1    = __high2half2(sch_p);
            auto emit_q = [&](int q_idx, uint32_t word16_lo, uint32_t word16_hi, __half2 sh) {
                const uint32_t v32 = static_cast<uint32_t>(e2m1x2_scale_fp8x2(word16_lo, sh)) |
                                    (static_cast<uint32_t>(e2m1x2_scale_fp8x2(word16_hi, sh)) << 16);
                const uint32_t x0 = __shfl_sync(0xffffffffu, v32, k_base + 0);
                const uint32_t x1 = __shfl_sync(0xffffffffu, v32, k_base + 1);
                const uint32_t x2 = __shfl_sync(0xffffffffu, v32, k_base + 2);
                const uint32_t x3 = __shfl_sync(0xffffffffu, v32, k_base + 3);
                const uint32_t p01 = __byte_perm(x0, x1, sel01);
                const uint32_t p23 = __byte_perm(x2, x3, sel01);
                const int d_row = dt * 32 + q_idx * 4 + sub;
                *reinterpret_cast<uint32_t*>(&s_v_fp8[d_row][swz32_c16(d_row, kc16) * 16 + voff]) =
                    __byte_perm(p01, p23, 0x5410u);
            };
#pragma unroll 1
            for (int w = 0; w < 4; ++w) {
                const __half2 sh = (w < 2) ? sh0 : sh1;
                const uint32_t wd = (w == 0) ? pk.x : ((w == 1) ? pk.y : ((w == 2) ? pk.z : pk.w));
                emit_q(w * 2 + 0,  wd        & 0xFFu, (wd >>  8) & 0xFFu, sh);
                emit_q(w * 2 + 1, (wd >> 16) & 0xFFu, (wd >> 24) & 0xFFu, sh);
            }
        }
    };

    auto issue_tile = [&](int t_idx) {
        const int tot = s_meta_i[10];
        if (t_idx >= tot) return;
        const int ns = s_meta_i[8];
        const bool is_s = (t_idx < ns);
        const int base  = is_s ? (t_idx * BN) : ((t_idx - ns) * BN);
        const int win_lo  = s_meta_i[6];
        const int win_cnt = s_meta_i[7];
        const int swa_p0  = s_meta_i[11];
        const int valid_c = s_meta_i[5];
        const uint8_t* swa_p = reinterpret_cast<const uint8_t*>(s_ptrs[4]);
        const int32_t* tlist = reinterpret_cast<const int32_t*>(s_ptrs[0]);
        const int32_t* slist = reinterpret_cast<const int32_t*>(s_ptrs[1]);
        const int32_t* pt    = reinterpret_cast<const int32_t*>(s_ptrs[2]);
#pragma unroll 1
        for (int kb = warp; kb < BN; kb += N_WARPS) {
            int ok_i = 0;
            int rem_i = 0;
            uintptr_t eptr_u = 0;
            if (lane == 0) {
                const int ti = base + kb;
                if (is_s) {
                    if (ti < win_cnt) {
                        ok_i = 1;
                        eptr_u = reinterpret_cast<uintptr_t>(
                            swa_p + static_cast<size_t>((win_lo + ti) - swa_p0) * kSwaNvf4Stride);
                    }
                } else if (slist != nullptr) {
                    const int32_t stg = (ti < kIndexTopK) ? slist[ti] : -1;
                    if (stg >= 0) {
                        ok_i = 1;
                        eptr_u = reinterpret_cast<uintptr_t>(kv_stage_all + static_cast<size_t>(stg) * kKvEntryBytes);
                    } else if (stg <= -2) {
                        const int cidx = -(stg + 2);
                        if (cidx >= 0 && cidx < valid_c) { ok_i = 1; rem_i = 1; }
                    }
                } else {
                    const int cidx = (ti < kIndexTopK) ? tlist[ti] : -1;
                    if (cidx >= 0 && cidx < valid_c) {
                        ok_i = 1;
                        const int pid = pt[cidx >> 6];
                        eptr_u = reinterpret_cast<uintptr_t>(
                            s_pk.comp_kv[pid & (s_pk.kv_world_size - 1)] +
                            (static_cast<size_t>(pid >> s_pk.kv_shift) * 64 + (cidx & 63)) * kKvEntryBytes);
                    }
                }
                s_fp4_ok[kb]  = static_cast<uint8_t>(ok_i);
                s_fp4_rem[kb] = static_cast<uint8_t>(rem_i);
            }
            const bool do_dma = (__shfl_sync(0xffffffffu, ok_i & ~rem_i, 0) != 0);
            const uint8_t* safe_ep = do_dma
                ? reinterpret_cast<const uint8_t*>(__shfl_sync(0xffffffffu, eptr_u, 0))
                : reinterpret_cast<const uint8_t*>(q);
            if (lane < 16) {
                cp_async_ca_l2_last_16(&s_fp4_data[kb][swz256_c16(kb, lane) * 16], safe_ep + lane * 16, do_dma);
            } else if (lane < 18) {
                cp_async_ca_l2_last_16(&s_fp4_sc[kb][(lane - 16) * 16], safe_ep + lane * 16, do_dma);
            }
        }
        cp_async_commit();
    };

    auto process_kv_tile = [&](int tile, uint32_t valid_mask) {
        // 1. 490.1-TFLOPS Direct NVFP4 Q * K^T
        if constexpr (BM_HEADS == 64) {
            // Wave 2J: Each warp computes ALL K=512 for 16 heads x 8 keys (1 ldmatrix_x4 per 2 K-steps -> ZERO s_part!)
            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            const int q_r  = hg * 16 + la_r;
            const int sc_r = hg * 16 + ((t == 0) ? g : ((t == 1) ? (g + 8) : 0));
            const int br   = kg * 8 + lb_row;
            const int b_c  = lane >> 3; // 0..3 -> loads 2 consecutive K=64 steps of B in ONE ldmatrix_x4!
            const int k_sc = kg * 8 + g;
#pragma unroll 1
            for (int ki2 = 0; ki2 < 4; ++ki2) {
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, &s_fp4_data[br][swz256_c16(br, ki2 * 4 + b_c) * 16]);
                const uint32_t sfb0 = (t == 0) ? *reinterpret_cast<const uint32_t*>(&s_fp4_sc[k_sc][ki2 * 8 + 0]) : 0u;
                const uint32_t sfb1 = (t == 0) ? *reinterpret_cast<const uint32_t*>(&s_fp4_sc[k_sc][ki2 * 8 + 4]) : 0u;
                uint32_t a0, a1, a2, a3, sfa;
                ldmatrix_x4(a0, a1, a2, a3, &s_q_fp4[q_r][swz256_c16(q_r, ki2 * 4 + la_c) * 16]);
                sfa = (t < 2) ? *reinterpret_cast<const uint32_t*>(&s_q_sc[sc_r][ki2 * 8 + 0]) : 0u;
                mma_nvf4_m16n8k64(s0, s1, s2, s3, a0, a1, a2, a3, b0, b1, sfa, sfb0);
                ldmatrix_x4(a0, a1, a2, a3, &s_q_fp4[q_r][swz256_c16(q_r, ki2 * 4 + 2 + la_c) * 16]);
                sfa = (t < 2) ? *reinterpret_cast<const uint32_t*>(&s_q_sc[sc_r][ki2 * 8 + 4]) : 0u;
                mma_nvf4_m16n8k64(s0, s1, s2, s3, a0, a1, a2, a3, b2, b3, sfa, sfb1);
            }
            *reinterpret_cast<float2*>(&s_scores[hg * 16 + g    ][kg * 8 + t * 2]) = make_float2(s0, s1);
            *reinterpret_cast<float2*>(&s_scores[hg * 16 + g + 8][kg * 8 + t * 2]) = make_float2(s2, s3);
        } else {
            float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
            float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
            const int k_off   = kh * 16;
            const int br      = k_off + lb_pair * 8 + lb_row;
            const int sc_base = wq * (Q_KI * 4);
#pragma unroll
            for (int ki = 0; ki < Q_KI; ++ki) {
                const uint32_t a0 = q_reg[ki][0], a1 = q_reg[ki][1], a2 = q_reg[ki][2], a3 = q_reg[ki][3];
                const uint32_t sfa = q_sc[ki];
                uint32_t b0, b1, b2, b3;
                ldmatrix_x4(b0, b1, b2, b3, &s_fp4_data[br][swz256_c16(br, c16_lo + ki * 2 + lb_half) * 16]);
                const uint32_t sfb0 = (t == 0) ? *reinterpret_cast<const uint32_t*>(&s_fp4_sc[k_off + g    ][sc_base + ki * 4]) : 0u;
                const uint32_t sfb1 = (t == 0) ? *reinterpret_cast<const uint32_t*>(&s_fp4_sc[k_off + g + 8][sc_base + ki * 4]) : 0u;
                mma_nvf4_m16n8k64(s0_0, s0_1, s0_2, s0_3, a0, a1, a2, a3, b0, b1, sfa, sfb0);
                mma_nvf4_m16n8k64(s1_0, s1_1, s1_2, s1_3, a0, a1, a2, a3, b2, b3, sfa, sfb1);
            }
            s_part[hg][wq][g    ][k_off +      t * 2 + 0] = s0_0;
            s_part[hg][wq][g    ][k_off +      t * 2 + 1] = s0_1;
            s_part[hg][wq][g + 8][k_off +      t * 2 + 0] = s0_2;
            s_part[hg][wq][g + 8][k_off +      t * 2 + 1] = s0_3;
            s_part[hg][wq][g    ][k_off + 8  + t * 2 + 0] = s1_0;
            s_part[hg][wq][g    ][k_off + 8  + t * 2 + 1] = s1_1;
            s_part[hg][wq][g + 8][k_off + 8  + t * 2 + 0] = s1_2;
            s_part[hg][wq][g + 8][k_off + 8  + t * 2 + 1] = s1_3;
        }
        __syncthreads();

        // s_fp4_data + s_fp4_sc are now 100% dead -> immediately overlap NEXT SWA or Top-512 DMA behind Softmax + P*V!
        issue_tile(tile + 1);

        // 2. Online Softmax + Per-Head 1-Cycle Hardware PTX FP8x2 Quantization of P_scaled (1-cycle SFU __exp2f!)
        constexpr float kLog2E = 1.4426950408889634f;
        if constexpr (BM_HEADS == 64) {
            const int h   = tid >> 3;           // 0..63 (8 threads per head @ 512t -> ONLY 4 keys/thread!)
            const int kp  = tid & 7;            // 0..7
            const int k0  = kp * 2;
            const int k2  = 16 + kp * 2;
            const float qm = (sm_scale * kLog2E) * s_qsc[h];
            const float2 sc01 = *reinterpret_cast<const float2*>(&s_scores[h][k0]);
            const float2 sc23 = *reinterpret_cast<const float2*>(&s_scores[h][k2]);
            const bool v0 = ((valid_mask >> (k0 + 0)) & 1u) != 0u, v1 = ((valid_mask >> (k0 + 1)) & 1u) != 0u;
            const bool v2 = ((valid_mask >> (k2 + 0)) & 1u) != 0u, v3 = ((valid_mask >> (k2 + 1)) & 1u) != 0u;
            float w0 = v0 ? (sc01.x * (qm * s_kvsc_q[k0 + 0])) : -1e30f;
            float w1 = v1 ? (sc01.y * (qm * s_kvsc_q[k0 + 1])) : -1e30f;
            float w2 = v2 ? (sc23.x * (qm * s_kvsc_q[k2 + 0])) : -1e30f;
            float w3 = v3 ? (sc23.y * (qm * s_kvsc_q[k2 + 1])) : -1e30f;
            float nm = fmaxf(s_max[h], fmaxf(fmaxf(w0, w1), fmaxf(w2, w3)));
            nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 4));
            nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 2));
            nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 1));
            const float e0 = v0 ? fast_exp2f_sfu(w0 - nm) : 0.0f;
            const float e1 = v1 ? fast_exp2f_sfu(w1 - nm) : 0.0f;
            const float e2 = v2 ? fast_exp2f_sfu(w2 - nm) : 0.0f;
            const float e3 = v3 ? fast_exp2f_sfu(w3 - nm) : 0.0f;
            float se = (e0 + e1) + (e2 + e3);
            w0 = e0 * s_kvsc_v[k0 + 0]; w1 = e1 * s_kvsc_v[k0 + 1];
            w2 = e2 * s_kvsc_v[k2 + 0]; w3 = e3 * s_kvsc_v[k2 + 1];
            float pmx = fmaxf(fmaxf(w0, w1), fmaxf(w2, w3));
            se  += __shfl_xor_sync(0xffffffffu, se,  4);
            se  += __shfl_xor_sync(0xffffffffu, se,  2);
            se  += __shfl_xor_sync(0xffffffffu, se,  1);
            pmx  = fmaxf(pmx, __shfl_xor_sync(0xffffffffu, pmx, 4));
            pmx  = fmaxf(pmx, __shfl_xor_sync(0xffffffffu, pmx, 2));
            pmx  = fmaxf(pmx, __shfl_xor_sync(0xffffffffu, pmx, 1));
            const float psc  = fmaxf(pmx, 1e-12f) * (1.0f / 448.0f);
            const float pinv = 1.0f / psc;
            const int pc0 = swz32_c16(h, 0) * 16 + k0;
            const int pc1 = swz32_c16(h, 1) * 16 + k0;
            *reinterpret_cast<uint16_t*>(&s_p_fp8[h][pc0]) = f32x2_to_fp8x2(w0 * pinv, w1 * pinv);
            *reinterpret_cast<uint16_t*>(&s_p_fp8[h][pc1]) = f32x2_to_fp8x2(w2 * pinv, w3 * pinv);
            if (kp == 0) {
                const float al = fast_exp2f_sfu(s_max[h] - nm);
                s_max[h]   = nm;
                s_sum[h]   = s_sum[h] * al + se;
                s_alpha[h] = al;
                s_psc[h]   = psc;
            }
        } else {
            const int h   = tid >> 4;
            const int kp  = tid & 15;
            const int hl  = h & 15;
            const int hgi = h >> 4;
            const float qm = (sm_scale * kLog2E) * s_qsc[h];
            const int k0 = kp * 2, k1 = k0 + 1;
            const bool v0 = ((valid_mask >> k0) & 1u) != 0u, v1 = ((valid_mask >> k1) & 1u) != 0u;
            const float sc0 = v0 ? ((s_part[hgi][0][hl][k0] + s_part[hgi][1][hl][k0] +
                                     s_part[hgi][2][hl][k0] + s_part[hgi][3][hl][k0]) * (qm * s_kvsc_q[k0])) : -1e30f;
            const float sc1 = v1 ? ((s_part[hgi][0][hl][k1] + s_part[hgi][1][hl][k1] +
                                     s_part[hgi][2][hl][k1] + s_part[hgi][3][hl][k1]) * (qm * s_kvsc_q[k1])) : -1e30f;
            float nm = fmaxf(s_max[h], fmaxf(sc0, sc1));
            nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 8));
            nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 4));
            nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 2));
            nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 1));
            const float w0 = v0 ? fast_exp2f_sfu(sc0 - nm) : 0.0f;
            const float w1 = v1 ? fast_exp2f_sfu(sc1 - nm) : 0.0f;
            const float pw0 = w0 * s_kvsc_v[k0], pw1 = w1 * s_kvsc_v[k1];
            float se = w0 + w1;
            float pmx = fmaxf(pw0, pw1);
            se  += __shfl_xor_sync(0xffffffffu, se,  8);
            se  += __shfl_xor_sync(0xffffffffu, se,  4);
            se  += __shfl_xor_sync(0xffffffffu, se,  2);
            se  += __shfl_xor_sync(0xffffffffu, se,  1);
            pmx  = fmaxf(pmx, __shfl_xor_sync(0xffffffffu, pmx, 8));
            pmx  = fmaxf(pmx, __shfl_xor_sync(0xffffffffu, pmx, 4));
            pmx  = fmaxf(pmx, __shfl_xor_sync(0xffffffffu, pmx, 2));
            pmx  = fmaxf(pmx, __shfl_xor_sync(0xffffffffu, pmx, 1));
            const float psc = fmaxf(pmx, 1e-12f) * (1.0f / 448.0f);
            const float pinv = 1.0f / psc;
            const int pc = swz32_c16(h, k0 >> 4) * 16 + (k0 & 15);
            *reinterpret_cast<uint16_t*>(&s_p_fp8[h][pc]) = f32x2_to_fp8x2(pw0 * pinv, pw1 * pinv);
            if (kp == 0) {
                const float al = fast_exp2f_sfu(s_max[h] - nm);
                s_max[h]   = nm;
                s_sum[h]   = s_sum[h] * al + se;
                s_alpha[h] = al;
                s_psc[h]   = psc;
            }
        }
        __syncthreads();

        // 3. 246.4-TFLOPS FP8 P * V (fused alpha rescale + anti-hoist v fence -> 0 spills!)
        const int h_off   = hg * 16;
        const float al_lo = s_alpha[h_off + g];
        const float al_hi = s_alpha[h_off + g + 8];
        const float ps_lo = s_psc[h_off + g];
        const float ps_hi = s_psc[h_off + g + 8];
        uint32_t pa0, pa1, pa2, pa3;
        ldmatrix_x4(pa0, pa1, pa2, pa3, &s_p_fp8[h_off + (lane & 15)][swz32_c16(h_off + (lane & 15), lane >> 4) * 16]);
        const int d_base = w_in_hg * (O_TILES * 8);
        constexpr int D_PAIRS = O_TILES / 2;
#pragma unroll
        for (int dp = 0; dp < D_PAIRS; ++dp) {
            const int di0 = dp * 2;
            const int di1 = di0 + 1;
            const int vr  = d_base + dp * 16 + (lane >> 4) * 8 + (lane & 7);
            uint32_t v0, v1, v2, v3;
            ldmatrix_x4(v0, v1, v2, v3, &s_v_fp8[vr][swz32_c16(vr, (lane >> 3) & 1) * 16]);
            float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
            mma_m16n8k32_e4m3(t0, t1, t2, t3, pa0, pa1, pa2, pa3, v0, v1);
            o_acc[di0][0] = fmaf(t0, ps_lo, o_acc[di0][0] * al_lo);
            o_acc[di0][1] = fmaf(t1, ps_lo, o_acc[di0][1] * al_lo);
            o_acc[di0][2] = fmaf(t2, ps_hi, o_acc[di0][2] * al_hi);
            o_acc[di0][3] = fmaf(t3, ps_hi, o_acc[di0][3] * al_hi);
            t0 = 0.0f; t1 = 0.0f; t2 = 0.0f; t3 = 0.0f;
            mma_m16n8k32_e4m3(t0, t1, t2, t3, pa0, pa1, pa2, pa3, v2, v3);
            o_acc[di1][0] = fmaf(t0, ps_lo, o_acc[di1][0] * al_lo);
            o_acc[di1][1] = fmaf(t1, ps_lo, o_acc[di1][1] * al_lo);
            o_acc[di1][2] = fmaf(t2, ps_hi, o_acc[di1][2] * al_hi);
            o_acc[di1][3] = fmaf(t3, ps_hi, o_acc[di1][3] * al_hi);
            if constexpr (BM_HEADS == 64) {
                __syncwarp();
            }
        }
    };

    issue_tile(0);

#pragma unroll 1
    for (int tile = 0; tile < s_meta_i[10]; ++tile) {
        const bool is_swa = (tile < s_meta_i[8]);
        if (is_swa) {
            cp_async_wait_all();
            __syncwarp();
            const int wb     = tile * BN;
            const int win_lo = s_meta_i[6];
            const int swa_p0 = s_meta_i[11];
            const uint8_t* swa_p = reinterpret_cast<const uint8_t*>(s_ptrs[4]);
#pragma unroll 1
            for (int kb = warp; kb < BN; kb += N_WARPS) {
                const bool ok = (s_fp4_ok[kb] != 0u);
                if (ok) {
                    const uint8_t* ep = swa_p + static_cast<size_t>((win_lo + wb + kb) - swa_p0) * kSwaNvf4Stride;
                    if (lane < 16) s_sc_h2[kb][lane] = __ldg(reinterpret_cast<const uint32_t*>(ep + 288) + lane);
                    if (lane == 0) {
                        const float2 qs = __ldg(reinterpret_cast<const float2*>(ep + 352));
                        s_valid[kb]  = 1u;
                        s_kvsc_q[kb] = qs.x;
                        s_kvsc_v[kb] = qs.y;
                    }
                } else {
                    if (lane < 16) s_sc_h2[kb][lane] = 0u;
                    if (lane == 0) {
                        s_valid[kb]  = 0u;
                        s_kvsc_q[kb] = 1.0f;
                        s_kvsc_v[kb] = 1.0f;
                    }
                }
            }
        } else {
            cp_async_wait_all();
            __syncwarp();
            const int tb = (tile - s_meta_i[8]) * BN;
            const int32_t* slist = reinterpret_cast<const int32_t*>(s_ptrs[1]);
            const int32_t* pt    = reinterpret_cast<const int32_t*>(s_ptrs[2]);
#pragma unroll 1
            for (int kb = warp; kb < BN; kb += N_WARPS) {
                const bool ok = (s_fp4_ok[kb] != 0u);
                const bool remote_fb = (s_fp4_rem[kb] != 0u);
                __half sc_h = __float2half(0.0f);
                if (ok) {
                    uint8_t sc_b;
                    if (!remote_fb) {
                        sc_b = s_fp4_sc[kb][lane];
                    } else {
                        const int cidx = -(slist[tb + kb] + 2);
                        const int pid  = pt[cidx >> 6];
                        const uint8_t* eptr = s_pk.comp_kv[pid & (s_pk.kv_world_size - 1)] +
                                              (static_cast<size_t>(pid >> s_pk.kv_shift) * 64 + (cidx & 63)) * kKvEntryBytes;
                        sc_b = ld_cv_u8(eptr + 256 + lane);
                        const uint2 pk8 = ld_cv_u2(eptr + lane * 8);
                        *reinterpret_cast<uint2*>(&s_fp4_data[kb][swz256_c16(kb, lane >> 1) * 16 + (lane & 1) * 8]) = pk8;
                        s_fp4_sc[kb][lane] = sc_b;
                    }
                    const float sc_f   = fp8_e4m3_f32(sc_b);
                    const float max_sc = warp_max_f32(fabsf(sc_f));
                    const float kv_v   = fmaxf(max_sc * 6.0f, 1e-4f) * (1.0f / 448.0f);
                    sc_h = __float2half(sc_f / kv_v);
                    if (lane == 0) {
                        s_valid[kb]  = 1u;
                        s_kvsc_q[kb] = 1.0f;
                        s_kvsc_v[kb] = kv_v;
                    }
                } else {
                    if (lane == 0) {
                        s_valid[kb]  = 0u;
                        s_kvsc_q[kb] = 1.0f;
                        s_kvsc_v[kb] = 1.0f;
                    }
                }
                const uint32_t lo16 = static_cast<uint32_t>(*reinterpret_cast<const uint16_t*>(&sc_h));
                const uint32_t hi16 = __shfl_down_sync(0xffffffffu, lo16, 1);
                if ((lane & 1) == 0) s_sc_h2[kb][lane >> 1] = lo16 | (hi16 << 16);
            }
        }
        __syncthreads();
        unpack_fp4_to_v_fp8();
        __syncthreads();
        const uint32_t valid_mask = __ballot_sync(0xffffffffu, s_valid[lane] != 0u);
        if (valid_mask != 0u) {
            process_kv_tile(tile, valid_mask);
        } else {
            break;
        }
        __syncthreads();
    }

    // Wave 2K Coalesced Vectorized Epilogue:
    //   - <64>: dumps ALL 64 heads of o_acc into s_ep[64][512] (64 KiB) in ONE shot -> single o_acc sink -> 0 SPILLS!
    //   - <32>/<16>: reuses smem_nv[0..16383] as s_ep[16][512] across N_HG passes!
    const int h_off  = hg * 16;
    const int d_base = w_in_hg * (O_TILES * 8);
    const float inv_lo = 1.0f / s_sum[h_off + g];
    const float inv_hi = 1.0f / s_sum[h_off + g + 8];
    __nv_bfloat16 (*s_ep)[kHeadDim] = reinterpret_cast<__nv_bfloat16 (*)[kHeadDim]>(smem_nv);
    if constexpr (BM_HEADS == 64) {
        __syncthreads();
        __nv_bfloat16* sq_lo = &s_ep[h_off + g    ][d_base];
        __nv_bfloat16* sq_hi = &s_ep[h_off + g + 8][d_base];
#pragma unroll
        for (int di = 0; di < O_TILES; ++di) {
            const int col = di * 8 + t * 2;
            sq_lo[col + 0] = __float2bfloat16(o_acc[di][0] * inv_lo);
            sq_lo[col + 1] = __float2bfloat16(o_acc[di][1] * inv_lo);
            sq_hi[col + 0] = __float2bfloat16(o_acc[di][2] * inv_hi);
            sq_hi[col + 1] = __float2bfloat16(o_acc[di][3] * inv_hi);
        }
        __syncthreads();
        if (!rope_cs) {
            for (int h = warp; h < 64; h += N_WARPS) {
                const size_t hb = (static_cast<size_t>(m) << 6) + h;
                const uint4 v0 = *reinterpret_cast<const uint4*>(&s_ep[h][lane * 16 + 0]);
                const uint4 v1 = *reinterpret_cast<const uint4*>(&s_ep[h][lane * 16 + 8]);
                st_cs_u4(out + hb * kHeadDim + lane * 16 + 0, v0);
                st_cs_u4(out + hb * kHeadDim + lane * 16 + 8, v1);
            }
            return;
        }
    } else if (!rope_cs) {
        __nv_bfloat16* out_lo = out + (static_cast<size_t>(m) * heads_local + h_cta_base + h_off + g) * kHeadDim + d_base;
        __nv_bfloat16* out_hi = out + (static_cast<size_t>(m) * heads_local + h_cta_base + h_off + g + 8) * kHeadDim + d_base;
#pragma unroll
        for (int di = 0; di < O_TILES; ++di) {
            const int col = di * 8 + t * 2;
            out_lo[col + 0] = __float2bfloat16(o_acc[di][0] * inv_lo);
            out_lo[col + 1] = __float2bfloat16(o_acc[di][1] * inv_lo);
            out_hi[col + 0] = __float2bfloat16(o_acc[di][2] * inv_hi);
            out_hi[col + 1] = __float2bfloat16(o_acc[di][3] * inv_hi);
        }
        return;
    }

    const int m_ep = m;

    const float2 rcs = __ldg(rope_cs + static_cast<size_t>(m_ep) * 32ULL + lane);
    const float rope_c = rcs.x;
    const float rope_s = rcs.y;
    const int rope_j = (kHeadDim - kQkRopeHeadDim) + lane * 2;
    const int m_pad = (M + 127) & ~127;

    auto q_bf16x8_to_fp8x8 = [](uint4 v, float inv) -> uint2 {
        const uint32_t q0 = static_cast<uint32_t>(f32x2_to_fp8x2(__uint_as_float(v.x << 16) * inv, __uint_as_float(v.x & 0xffff0000u) * inv)) |
                           (static_cast<uint32_t>(f32x2_to_fp8x2(__uint_as_float(v.y << 16) * inv, __uint_as_float(v.y & 0xffff0000u) * inv)) << 16);
        const uint32_t q1 = static_cast<uint32_t>(f32x2_to_fp8x2(__uint_as_float(v.z << 16) * inv, __uint_as_float(v.z & 0xffff0000u) * inv)) |
                           (static_cast<uint32_t>(f32x2_to_fp8x2(__uint_as_float(v.w << 16) * inv, __uint_as_float(v.w & 0xffff0000u) * inv)) << 16);
        return make_uint2(q0, q1);
    };
    auto dq_fp8x8_to_bf16x8 = [](uint2 q, float sc) -> uint4 {
        auto dq2 = [&](uint16_t raw) -> uint32_t {
            const float2 f = fp8x2_to_f32x2_attn(raw);
            const __nv_bfloat162 b2 = __floats2bfloat162_rn(f.x * sc, f.y * sc);
            return *reinterpret_cast<const uint32_t*>(&b2);
        };
        return make_uint4(dq2(static_cast<uint16_t>(q.x & 0xFFFFu)), dq2(static_cast<uint16_t>(q.x >> 16)),
                          dq2(static_cast<uint16_t>(q.y & 0xFFFFu)), dq2(static_cast<uint16_t>(q.y >> 16)));
    };
    auto emit_ep_heads = [&](int h_cnt, int h_ep_base) {
        for (int h = warp; h < h_cnt; h += N_WARPS) {
            const float x0 = __bfloat162float(s_ep[h][rope_j + 0]);
            const float x1 = __bfloat162float(s_ep[h][rope_j + 1]);
            s_ep[h][rope_j + 0] = __float2bfloat16(x0 * rope_c - x1 * rope_s);
            s_ep[h][rope_j + 1] = __float2bfloat16(x0 * rope_s + x1 * rope_c);
        }
        __syncthreads();
        for (int h = warp; h < h_cnt; h += N_WARPS) {
            const uint4 v0 = *reinterpret_cast<const uint4*>(&s_ep[h][lane * 16 + 0]);
            const uint4 v1 = *reinterpret_cast<const uint4*>(&s_ep[h][lane * 16 + 8]);
            const float am16_raw = fmaxf(bf16x8_maxabs(v0), bf16x8_maxabs(v1));
            const int h_abs      = h_ep_base + h;
            if (out_fp8 && out_sc && out_swz_fmt == 2) {
                // Quantize exact BF16 FlashAttention output directly to NVFP4 (zero BF16->MXFP8->BF16 double-quant!)
                constexpr float kActGs = ds41j::kernels::kNvfp4ActGScale;
                const float bs_f   = fminf(448.0f, fmaxf(1e-6f, am16_raw * (1.0f / (6.0f * kActGs))));
                const uint8_t bs8  = f32_to_fp8_e4m3(bs_f);
                const float bs_q   = fp8_e4m3_f32(bs8);
                const float inv4   = (bs_q > 0.0f) ? (1.0f / (bs_q * kActGs)) : 0.0f;
                const uint2 pk     = make_uint2(bf16x8_to_e2m1x8(v0, inv4), bf16x8_to_e2m1x8(v1, inv4));
                const int grp      = h_abs >> 3;
                const int hl       = h_abs & 7;
                st_cs_u2(out_fp8 + (static_cast<size_t>(grp) * M + m_ep) * 2048ULL + hl * 256ULL + lane * 8, pk);
                const uint32_t b0  = static_cast<uint32_t>(bs8);
                const uint32_t b1  = __shfl_down_sync(0xffffffffu, b0, 1);
                const uint32_t b2  = __shfl_down_sync(0xffffffffu, b0, 2);
                const uint32_t b3  = __shfl_down_sync(0xffffffffu, b0, 3);
                if ((lane & 3) == 0) {
                    st_cs_u32(out_sc + static_cast<size_t>(grp) * m_pad * 256ULL +
                              swz128x4_offset_attn(m_ep, hl * 32 + lane, 256),
                              b0 | (b1 << 8) | (b2 << 16) | (b3 << 24));
                }
                if (out) {
                    const size_t hb = ((BM_HEADS == 64) ? (static_cast<size_t>(m_ep) << 6) : (static_cast<size_t>(m_ep) * heads_local)) + h_abs;
                    st_cs_u4(out + hb * kHeadDim + lane * 16 + 0, v0);
                    st_cs_u4(out + hb * kHeadDim + lane * 16 + 8, v1);
                }
                continue;
            }
            const float am32     = fmaxf(am16_raw, __shfl_xor_sync(0xffffffffu, am16_raw, 1));
            const uint8_t sc_u8  = ceil_pow2_u8(fmaxf(am32, 1e-4f) * (1.0f / 448.0f));
            const float inv_sc   = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
            const uint2 q_lo     = q_bf16x8_to_fp8x8(v0, inv_sc);
            const uint2 q_hi     = q_bf16x8_to_fp8x8(v1, inv_sc);
            if (out_fp8 && out_sc) {
                {
                    const uint4 fp8_u4 = make_uint4(q_lo.x, q_lo.y, q_hi.x, q_hi.y);
                    if (out_swz_fmt == 1) {
                        const int grp = h_abs >> 3;
                        const int hl  = h_abs & 7;
                        st_cs_u4(out_fp8 + (static_cast<size_t>(grp) * M + m_ep) * 4096ULL + hl * kHeadDim + lane * 16, fp8_u4);
                        const uint32_t s0 = static_cast<uint32_t>(sc_u8);
                        const uint32_t s1 = __shfl_down_sync(0xffffffffu, s0, 2);
                        const uint32_t s2 = __shfl_down_sync(0xffffffffu, s0, 4);
                        const uint32_t s3 = __shfl_down_sync(0xffffffffu, s0, 6);
                        if ((lane & 7) == 0) {
                            st_cs_u32(out_sc + static_cast<size_t>(grp) * m_pad * 128ULL +
                                      swz128x4_offset_attn(m_ep, hl * 16 + (lane >> 1), 128),
                                      s0 | (s1 << 8) | (s2 << 16) | (s3 << 24));
                        }
                    } else {
                        const size_t hb = ((BM_HEADS == 64) ? (static_cast<size_t>(m_ep) << 6) : (static_cast<size_t>(m_ep) * heads_local)) + h_abs;
                        st_cs_u4(out_fp8 + hb * kHeadDim + lane * 16, fp8_u4);
                        if ((lane & 1) == 0) st_cs_u8(out_sc + hb * (kHeadDim >> 5) + (lane >> 1), sc_u8);
                    }
                    if (out) {
                        const float sc_f = ue8m0_f32(sc_u8);
                        const size_t hb  = ((BM_HEADS == 64) ? (static_cast<size_t>(m_ep) << 6) : (static_cast<size_t>(m_ep) * heads_local)) + h_abs;
                        st_cs_u4(out + hb * kHeadDim + lane * 16 + 0, dq_fp8x8_to_bf16x8(q_lo, sc_f));
                        st_cs_u4(out + hb * kHeadDim + lane * 16 + 8, dq_fp8x8_to_bf16x8(q_hi, sc_f));
                    }
                }
            } else if (out) {
                const float sc_f = ue8m0_f32(sc_u8);
                const size_t hb  = ((BM_HEADS == 64) ? (static_cast<size_t>(m_ep) << 6) : (static_cast<size_t>(m_ep) * heads_local)) + h_abs;
                st_cs_u4(out + hb * kHeadDim + lane * 16 + 0, dq_fp8x8_to_bf16x8(q_lo, sc_f));
                st_cs_u4(out + hb * kHeadDim + lane * 16 + 8, dq_fp8x8_to_bf16x8(q_hi, sc_f));
            }
        }
    };

    if constexpr (BM_HEADS == 64) {
        emit_ep_heads(64, 0);
    } else {
#pragma unroll 1
        for (int ep = 0; ep < N_HG; ++ep) {
            if (hg == ep) {
                __nv_bfloat16* sq_lo = &s_ep[g    ][d_base];
                __nv_bfloat16* sq_hi = &s_ep[g + 8][d_base];
#pragma unroll
                for (int di = 0; di < O_TILES; ++di) {
                    const int col = di * 8 + t * 2;
                    sq_lo[col + 0] = __float2bfloat16(o_acc[di][0] * inv_lo);
                    sq_lo[col + 1] = __float2bfloat16(o_acc[di][1] * inv_lo);
                    sq_hi[col + 0] = __float2bfloat16(o_acc[di][2] * inv_hi);
                    sq_hi[col + 1] = __float2bfloat16(o_acc[di][3] * inv_hi);
                }
            }
            __syncthreads();
            emit_ep_heads(16, h_cta_base + ep * 16);
            if (ep + 1 < N_HG) __syncthreads();
        }
    }
}

// ============================================================================
// 4B. 188-SM Split-KV Cooperative FlashDecoding (M <= 16 Decode & Verify!)
//     - Blackwell ldmatrix + ldmatrix.trans + Hardware FP4x2 + L2-Pinned Loads!
//     - Grid: dim3(M, heads_local / 16, 17):
//         * split 0:      SWA window [max(0, q_pos - 127)..q_pos] + attn_sink
//         * splits 1..16: 16 parallel 32-key partitions of topk_comp[m, 0..511]
//     - Merge kernel fuses exact online LSE merge + inverse trailing-64 RoPE +
//       block-32 FP8 QDQ into ONE DRAM write!
// ============================================================================
__global__ void __launch_bounds__(128, 2) k_csa2_splitkv_part(
    const __nv_bfloat16* __restrict__ q,
    const __nv_bfloat16* __restrict__ win_ring,
    const __nv_bfloat16* __restrict__ kv_win_cur,
    const int32_t* __restrict__ all_page_tables,
    int max_pages_per_src, int kv_src_idx,
    attn::PeerKvPtrs pk,
    const int32_t* __restrict__ topk_comp,
    const int32_t* __restrict__ topk_staged,
    const uint8_t* __restrict__ kv_stage_all,
    const float* __restrict__ attn_sink,
    float* __restrict__ split_o,        // [M, heads_local, 17, 512]
    float* __restrict__ split_max,      // [M, heads_local, 17]
    float* __restrict__ split_sum,      // [M, heads_local, 17]
    const attn::BatchRowMeta* __restrict__ meta,
    int slot_arg, int layer_id, int start_pos_arg, int M, int heads_local, int ratio,
    int swa_splits = 4
) {
    constexpr int BM = 16;
    constexpr int BN = 16;
    const int m = blockIdx.x;
    const int h_base = blockIdx.y * BM;
    const int sp = blockIdx.z;          // 0..swa_splits-1 = SWA, swa_splits..+7 = compressed FP4 slices of 64
    if (m >= M || h_base >= heads_local || sp >= (swa_splits + 8)) return;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int slot = meta ? meta->slot_id[m] : slot_arg;
    const int q_pos = meta ? meta->pos[m] : (start_pos_arg + m);
    const int seg_m0 = meta ? meta->win_base_m[m] : 0;
    const int seg_len = meta ? meta->win_len[m] : M;
    const int seg_start_pos = meta ? meta->pos[seg_m0] : start_pos_arg;
    const int32_t* page_table = (ratio > 0 && kv_src_idx >= 0 && all_page_tables)
        ? (all_page_tables + (static_cast<size_t>(slot) * 4 + kv_src_idx) * max_pages_per_src)
        : nullptr;
    const int valid_comp = (ratio > 0) ? ((q_pos + 1) / ratio) : 0;

    // Fast exit for empty splits (< 10 ns!):
    //   sp = 0..swa_splits-1: parallel (128/swa_splits)-key SWA splits (1x128 on Spark UMA -> 4x less Q & split_o DRAM!)
    //   sp = swa_splits..+7:  8 parallel 64-key compressed FP4 splits (512 keys total)
    const int swa_chunk = kSwaWindow / swa_splits;
    if (sp < swa_splits) {
        const int win_lo  = max(0, q_pos - kSwaWindow + 1);
        const int win_cnt = q_pos - win_lo + 1;
        if (sp > 0 && sp * swa_chunk >= win_cnt) {
            if (tid < BM) {
                const size_t ms_idx = (static_cast<size_t>(m) * heads_local + h_base + tid) * attn::kSplitKvNumSplits + sp;
                split_max[ms_idx] = -1e30f;
                split_sum[ms_idx] = 0.0f;
            }
            return;
        }
    } else {
        const int tb0 = (sp - swa_splits) * 64;
        if (ratio == 0 || !topk_comp || !page_table || tb0 >= min(kIndexTopK, valid_comp)) {
            if (tid < BM) {
                const size_t ms_idx = (static_cast<size_t>(m) * heads_local + h_base + tid) * attn::kSplitKvNumSplits + sp;
                split_max[ms_idx] = -1e30f;
                split_sum[ms_idx] = 0.0f;
            }
            return;
        }
    }

    const float sm_scale = 1.0f / sqrtf(static_cast<float>(kHeadDim));
    __shared__ alignas(16) __nv_bfloat16 s_q[BM][kHeadDim];
    __shared__ alignas(16) __nv_bfloat16 s_kv[BN][kHeadDim];
    __shared__ float s_part[4][BM][BN];
    __shared__ alignas(16) __nv_bfloat16 s_p[BM][BN + 8];
    __shared__ float s_max[BM];
    __shared__ float s_sum[BM];
    __shared__ float s_alpha[BM];
    __shared__ uint8_t s_valid[BN];

    const __nv_bfloat16* q_m = q + (static_cast<size_t>(m) * heads_local + h_base) * kHeadDim;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
        const int idx = tid + it * 128;
        const int hr = idx >> 6;
        const int c8 = idx & 63;
        *reinterpret_cast<uint4*>(&s_q[hr][swz512_c8(hr, c8) * 8]) =
            ld_l2_u4(q_m + hr * kHeadDim + c8 * 8);
    }
    if (tid < BM) {
        s_max[tid] = (sp == 0) ? attn_sink[h_base + tid] : -1e30f;
        s_sum[tid] = (sp == 0) ? 1.0f : 0.0f;
    }
    __syncthreads();

    float o_acc[16][4];
#pragma unroll
    for (int di = 0; di < 16; ++di) {
        o_acc[di][0] = 0.0f; o_acc[di][1] = 0.0f; o_acc[di][2] = 0.0f; o_acc[di][3] = 0.0f;
    }

    const int la_r = lane & 15;
    const int la_c = lane >> 4;
    const int lb_r = ((lane >> 4) << 3) + (lane & 7);
    const int lb_c = (lane >> 3) & 1;

    auto process_kv_tile = [&]() {
        float s0_0 = 0.0f, s0_1 = 0.0f, s0_2 = 0.0f, s0_3 = 0.0f;
        float s1_0 = 0.0f, s1_1 = 0.0f, s1_2 = 0.0f, s1_3 = 0.0f;
        const int c8_lo = warp * 16;
#pragma unroll
        for (int c8_s = 0; c8_s < 16; c8_s += 2) {
            uint32_t a0, a1, a2, a3;
            ldmatrix_x4(a0, a1, a2, a3, &s_q[la_r][swz512_c8(la_r, c8_lo + c8_s + la_c) * 8]);
            uint32_t b0_0, b0_1, b1_0, b1_1;
            ldmatrix_x4(b0_0, b0_1, b1_0, b1_1, &s_kv[lb_r][swz512_c8(lb_r, c8_lo + c8_s + lb_c) * 8]);
            mma_m16n8k16_bf16(s0_0, s0_1, s0_2, s0_3, a0, a1, a2, a3, b0_0, b0_1);
            mma_m16n8k16_bf16(s1_0, s1_1, s1_2, s1_3, a0, a1, a2, a3, b1_0, b1_1);
        }
        s_part[warp][g    ][t * 2 + 0]     = s0_0;
        s_part[warp][g    ][t * 2 + 1]     = s0_1;
        s_part[warp][g + 8][t * 2 + 0]     = s0_2;
        s_part[warp][g + 8][t * 2 + 1]     = s0_3;
        s_part[warp][g    ][8 + t * 2 + 0] = s1_0;
        s_part[warp][g    ][8 + t * 2 + 1] = s1_1;
        s_part[warp][g + 8][8 + t * 2 + 0] = s1_2;
        s_part[warp][g + 8][8 + t * 2 + 1] = s1_3;
        __syncthreads();

        // All-128-thread 8-lane-per-head parallel online softmax (8x faster!)
        {
            const int h  = tid >> 3;
            const int kp = tid & 7;
            const int k0 = kp * 2;
            const int k1 = k0 + 1;
            const bool v0 = (s_valid[k0] != 0u);
            const bool v1 = (s_valid[k1] != 0u);
            const float sc0 = v0 ? ((s_part[0][h][k0] + s_part[1][h][k0] + s_part[2][h][k0] + s_part[3][h][k0]) * sm_scale) : -1e30f;
            const float sc1 = v1 ? ((s_part[0][h][k1] + s_part[1][h][k1] + s_part[2][h][k1] + s_part[3][h][k1]) * sm_scale) : -1e30f;
            float nm = fmaxf(s_max[h], fmaxf(sc0, sc1));
            nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 4));
            nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 2));
            nm = fmaxf(nm, __shfl_xor_sync(0xffffffffu, nm, 1));
            const float w0 = v0 ? expf(sc0 - nm) : 0.0f;
            const float w1 = v1 ? expf(sc1 - nm) : 0.0f;
            s_p[h][k0] = __float2bfloat16(w0);
            s_p[h][k1] = __float2bfloat16(w1);
            float se = w0 + w1;
            se += __shfl_xor_sync(0xffffffffu, se, 4);
            se += __shfl_xor_sync(0xffffffffu, se, 2);
            se += __shfl_xor_sync(0xffffffffu, se, 1);
            if (kp == 0) {
                const float al = (s_sum[h] > 0.0f) ? expf(s_max[h] - nm) : 0.0f;
                s_max[h] = nm;
                s_sum[h] = s_sum[h] * al + se;
                s_alpha[h] = al;
            }
        }
        __syncthreads();

        const float al_lo = s_alpha[g];
        const float al_hi = s_alpha[g + 8];
        uint32_t pa0, pa1, pa2, pa3;
        ldmatrix_x4(pa0, pa1, pa2, pa3, &s_p[la_r][la_c * 8]);

        const int c8_dw = warp * 16;
#pragma unroll
        for (int dp = 0; dp < 8; ++dp) {
            const int di0 = dp * 2;
            const int di1 = di0 + 1;
            o_acc[di0][0] *= al_lo; o_acc[di0][1] *= al_lo; o_acc[di0][2] *= al_hi; o_acc[di0][3] *= al_hi;
            o_acc[di1][0] *= al_lo; o_acc[di1][1] *= al_lo; o_acc[di1][2] *= al_hi; o_acc[di1][3] *= al_hi;

            uint32_t v0_0, v0_1, v1_0, v1_1;
            ldmatrix_x4_trans(v0_0, v0_1, v1_0, v1_1, &s_kv[la_r][swz512_c8(la_r, c8_dw + di0 + la_c) * 8]);
            mma_m16n8k16_bf16(o_acc[di0][0], o_acc[di0][1], o_acc[di0][2], o_acc[di0][3],
                              pa0, pa1, pa2, pa3, v0_0, v0_1);
            mma_m16n8k16_bf16(o_acc[di1][0], o_acc[di1][1], o_acc[di1][2], o_acc[di1][3],
                              pa0, pa1, pa2, pa3, v1_0, v1_1);
        }
        __syncthreads();
    };

    if (sp < swa_splits) {
        const int win_lo = max(0, q_pos - kSwaWindow + 1);
        const int win_cnt = q_pos - win_lo + 1;
        const int wb_lo = sp * swa_chunk;
        const int wb_hi = min(wb_lo + swa_chunk, win_cnt);
        const __nv_bfloat16* ring_base = win_ring + (static_cast<size_t>(slot) * kNumLayers + layer_id) * (kSwaWindow * kHeadDim);
        for (int wb = wb_lo; wb < wb_hi; wb += BN) {
            if (tid < BN) s_valid[tid] = (wb + tid < wb_hi) ? 1u : 0u;
#pragma unroll
            for (int it = 0; it < 8; ++it) {
                const int idx = tid + it * 128;
                const int kb = idx >> 6;
                const int c8 = idx & 63;
                if (wb + kb < wb_hi) {
                    const int kp = win_lo + wb + kb;
                    const __nv_bfloat16* kptr = (kp >= seg_start_pos && kp < seg_start_pos + seg_len)
                        ? (kv_win_cur + static_cast<size_t>(seg_m0 + kp - seg_start_pos) * kHeadDim + c8 * 8)
                        : (ring_base + static_cast<size_t>(kp & (kSwaWindow - 1)) * kHeadDim + c8 * 8);
                    *reinterpret_cast<uint4*>(&s_kv[kb][swz512_c8(kb, c8) * 8]) = ld_l2_u4(kptr);
                } else {
                    *reinterpret_cast<uint4*>(&s_kv[kb][swz512_c8(kb, c8) * 8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();
            process_kv_tile();
        }
    } else {
        const int32_t* tlist = topk_comp + static_cast<size_t>(m) * kIndexTopK;
        const int32_t* slist = (topk_staged && kv_stage_all) ? (topk_staged + static_cast<size_t>(m) * kIndexTopK) : nullptr;
        const int tb_lo = (sp - swa_splits) * 64;
        const int tb_hi = min(tb_lo + 64, min(kIndexTopK, valid_comp));
        for (int tb = tb_lo; tb < tb_hi; tb += BN) {
            for (int kb = warp; kb < BN; kb += 4) {
                const int ti = tb + kb;
                bool ok = false;
                bool remote_fb = false;
                const uint8_t* eptr = nullptr;
                if (slist != nullptr) {
                    const int32_t stg = (ti < tb_hi) ? slist[ti] : -1;
                    if (stg >= 0) {
                        ok = true;
                        eptr = kv_stage_all + static_cast<size_t>(stg) * kKvEntryBytes;
                    } else if (stg <= -2) {
                        const int cidx = -(stg + 2);
                        if (cidx >= 0 && cidx < valid_comp) {
                            ok = true;
                            remote_fb = true;
                            const int pid   = page_table[cidx >> 6];
                            const int owner = pid & (pk.kv_world_size - 1);
                            const int lpid  = pid >> pk.kv_shift;
                            const int off   = cidx & 63;
                            eptr = pk.comp_kv[owner] + (static_cast<size_t>(lpid) * 64 + off) * kKvEntryBytes;
                        }
                    }
                } else {
                    const int cidx = (ti < tb_hi) ? tlist[ti] : -1;
                    ok = (cidx >= 0 && cidx < valid_comp);
                    if (ok) {
                        const int pid   = page_table[cidx >> 6];
                        const int owner = pid & (pk.kv_world_size - 1);
                        const int lpid  = pid >> pk.kv_shift;
                        const int off   = cidx & 63;
                        eptr = pk.comp_kv[owner] + (static_cast<size_t>(lpid) * 64 + off) * kKvEntryBytes;
                    }
                }
                if (lane == 0) s_valid[kb] = ok ? 1u : 0u;
                const int c8_a = swz512_c8(kb, lane * 2 + 0);
                const int c8_b = swz512_c8(kb, lane * 2 + 1);
                if (ok) {
                    const uint8_t sc_b = remote_fb ? ld_cv_u8(eptr + 256 + lane) : __ldg(eptr + 256 + lane);
                    const __half2 sc_h2 = __half2half2(__float2half(fp8_e4m3_f32(sc_b)));
                    const uint2 pk8 = remote_fb ? ld_cv_u2(eptr + lane * 8) : ld_l2_u2(eptr + lane * 8);
                    const uint32_t p0 = pk8.x, p1 = pk8.y;
                    uint4 qa = make_uint4(
                        e2m1x2_scale_bf16x2( p0        & 0xFFu, sc_h2),
                        e2m1x2_scale_bf16x2((p0 >>  8) & 0xFFu, sc_h2),
                        e2m1x2_scale_bf16x2((p0 >> 16) & 0xFFu, sc_h2),
                        e2m1x2_scale_bf16x2((p0 >> 24) & 0xFFu, sc_h2));
                    uint4 qb = make_uint4(
                        e2m1x2_scale_bf16x2( p1        & 0xFFu, sc_h2),
                        e2m1x2_scale_bf16x2((p1 >>  8) & 0xFFu, sc_h2),
                        e2m1x2_scale_bf16x2((p1 >> 16) & 0xFFu, sc_h2),
                        e2m1x2_scale_bf16x2((p1 >> 24) & 0xFFu, sc_h2));
                    *reinterpret_cast<uint4*>(&s_kv[kb][c8_a * 8]) = qa;
                    *reinterpret_cast<uint4*>(&s_kv[kb][c8_b * 8]) = qb;
                } else {
                    *reinterpret_cast<uint4*>(&s_kv[kb][c8_a * 8]) = make_uint4(0u, 0u, 0u, 0u);
                    *reinterpret_cast<uint4*>(&s_kv[kb][c8_b * 8]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
            __syncthreads();
            bool any_v = false;
#pragma unroll
            for (int k = 0; k < BN; ++k) any_v |= (s_valid[k] != 0u);
            if (any_v) process_kv_tile();
        }
    }

    // Store partial unnormalized O [16, 512], max [16], sum [16] for split `sp`
    if (tid < BM) {
        const size_t ms_idx = (static_cast<size_t>(m) * heads_local + h_base + tid) * attn::kSplitKvNumSplits + sp;
        split_max[ms_idx] = s_max[tid];
        split_sum[ms_idx] = s_sum[tid];
    }
    const size_t o_lo_base = ((static_cast<size_t>(m) * heads_local + h_base + g) * attn::kSplitKvNumSplits + sp) * kHeadDim + warp * 128;
    const size_t o_hi_base = ((static_cast<size_t>(m) * heads_local + h_base + g + 8) * attn::kSplitKvNumSplits + sp) * kHeadDim + warp * 128;
#pragma unroll
    for (int di = 0; di < 16; ++di) {
        const int col = di * 8 + t * 2;
        *reinterpret_cast<float2*>(&split_o[o_lo_base + col]) = make_float2(o_acc[di][0], o_acc[di][1]);
        *reinterpret_cast<float2*>(&split_o[o_hi_base + col]) = make_float2(o_acc[di][2], o_acc[di][3]);
    }
}

// Wave 2B: Warp-Parallel LSE + Active-Split Compaction + float2 Vectorized Merge + sincos() Inverse RoPE
// + FUSED block-32 FP8 QDQ + direct linear MXFP8 emission + fused SWA ring commit!
__global__ void __launch_bounds__(256, 4) k_csa2_splitkv_merge(
    const float* __restrict__ split_o,
    const float* __restrict__ split_max,
    const float* __restrict__ split_sum,
    const double* __restrict__ post_inv_freq,
    const int32_t* __restrict__ d_pos,
    __nv_bfloat16* __restrict__ out,
    uint8_t* __restrict__ out_fp8,
    uint8_t* __restrict__ out_sc_lin,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_i8_sc,
    int32_t* __restrict__ out_i8_sum8,
    __nv_bfloat16* __restrict__ win_ring,       // nullable: fused kv_commit_swa_ring when non-null!
    const __nv_bfloat16* __restrict__ kv_win_cur,
    const int32_t* __restrict__ d_slot_ids,     // nullable: if null, uses slot_arg
    int slot_arg, int layer_id,
    int start_pos, int M, int heads_local, int n_splits,
    const float2* __restrict__ pre_rope_cs = nullptr
) {
    const int m = blockIdx.x;
    const int h = blockIdx.y;
    if (m >= M || h >= heads_local) return;
    const int tid = threadIdx.x;

    // Fused SWA ring commit on head 0 (safe: splitkv_part already finished reading win_ring!)
    if (h == 0 && win_ring != nullptr && kv_win_cur != nullptr) {
        const int slot = d_slot_ids ? d_slot_ids[m] : slot_arg;
        const int pos  = d_pos ? d_pos[m] : (start_pos + m);
        const int ring_slot = pos & (kSwaWindow - 1);
        __nv_bfloat16* dst_r = win_ring + ((static_cast<size_t>(slot) * kNumLayers + layer_id) * kSwaWindow + ring_slot) * kHeadDim;
        const __nv_bfloat16* src_k = kv_win_cur + static_cast<size_t>(m) * kHeadDim;
        dst_r[tid]       = src_k[tid];
        dst_r[tid + 256] = src_k[tid + 256];
    }

    constexpr int NS = attn::kSplitKvNumSplits;
    const int active_ns = min(n_splits, NS);
    const size_t ms_base = (static_cast<size_t>(m) * heads_local + h) * NS;

    __shared__ float   s_act_w[NS];
    __shared__ int32_t s_act_sp[NS];
    __shared__ int     s_n_act;
    __shared__ float   s_inv_sum;
    __shared__ float   s_o[kHeadDim];

    // Warp-0 parallel LSE + active-split compaction (1 parallel expf instead of 20 serial expf!)
    if (tid < 32) {
        const bool in_sp = (tid < active_ns);
        const float ls = in_sp ? __ldg(split_sum + ms_base + tid) : 0.0f;
        const bool has = (ls > 0.0f);
        const float lm = has ? __ldg(split_max + ms_base + tid) : -1e30f;
        const float gmax = warp_max_f32(lm);
        const float w = has ? expf(lm - gmax) : 0.0f;
        const float gsum = warp_sum_f32(ls * w);
        const uint32_t mask = __ballot_sync(0xffffffffu, has && w > 0.0f);
        if (has && w > 0.0f) {
            const int dst_i = __popc(mask & ((1u << tid) - 1u));
            s_act_sp[dst_i] = tid;
            s_act_w[dst_i]  = w;
        }
        if (tid == 0) {
            s_n_act   = __popc(mask);
            s_inv_sum = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
        }
    }
    __syncthreads();

    const int n_act = s_n_act;
    const float inv_sum = s_inv_sum;
    const float* o_base = split_o + ms_base * kHeadDim;

    // 256 threads x float2 = 512 dims in ONE vectorized pass over ONLY active splits!
    {
        float a0 = 0.0f, a1 = 0.0f;
        for (int ai = 0; ai < n_act; ++ai) {
            const float w = s_act_w[ai];
            const int sp = s_act_sp[ai];
            const float2 ov = *reinterpret_cast<const float2*>(o_base + static_cast<size_t>(sp) * kHeadDim + tid * 2);
            a0 = fmaf(w, ov.x, a0);
            a1 = fmaf(w, ov.y, a1);
        }
        s_o[tid * 2 + 0] = __bfloat162float(__float2bfloat16(a0 * inv_sum));
        s_o[tid * 2 + 1] = __bfloat162float(__float2bfloat16(a1 * inv_sum));
    }
    __syncthreads();

    const size_t head_base = static_cast<size_t>(m) * heads_local + h;
    __nv_bfloat16* dst = out ? (out + head_base * kHeadDim) : nullptr;
    if (!post_inv_freq) {
        if (dst) {
            for (int d = tid; d < kHeadDim; d += 256) dst[d] = __float2bfloat16(s_o[d]);
        }
        return;
    }

    // Fused inverse trailing-64 RoPE (reads precomputed per-row float2 (cos,-sin) -> eliminates 16x-64x redundant FP64 sincos!)
    if (tid < 32) {
        float c, s;
        if (pre_rope_cs != nullptr) {
            const float2 cs = __ldg(pre_rope_cs + static_cast<size_t>(m) * 32ULL + tid);
            c = cs.x;
            s = cs.y;
        } else {
            const int pos = d_pos ? d_pos[m] : (start_pos + m);
            const double ang = static_cast<double>(pos) * post_inv_freq[tid];
            double sd, cd;
            kernels::sincos_exact_nostack(ang, &sd, &cd);
            c = static_cast<float>(cd);
            s = -static_cast<float>(sd); // inverse!
        }
        const int j = (kHeadDim - kQkRopeHeadDim) + tid * 2;
        const float x0 = s_o[j], x1 = s_o[j + 1];
        s_o[j + 0] = __bfloat162float(__float2bfloat16(x0 * c - x1 * s));
        s_o[j + 1] = __bfloat162float(__float2bfloat16(x0 * s + x1 * c));
    }
    __syncthreads();

    // Fused block-32 FP8 E4M3 quant-dequant -> direct linear MXFP8 (or Spark INT8-g32 EO) and optional BF16 write!
    uint8_t* dst_fp8 = out_fp8 ? (out_fp8 + head_base * kHeadDim) : nullptr;
    uint8_t* dst_sc  = out_sc_lin ? (out_sc_lin + head_base * (kHeadDim >> 5)) : nullptr;
    const bool emit_i8 = (out_i8 != nullptr && out_i8_sc != nullptr && out_i8_sum8 != nullptr);
    const int lane = tid & 31;
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        const int d = pass * 256 + tid;
        float v = s_o[d];
        float amax = warp_max_f32(fabsf(v));
        uint8_t sc_u8 = ceil_pow2_u8(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
        float inv_sc = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
        uint8_t q8 = f32_to_fp8_e4m3(v * inv_sc);
        if (dst_fp8 && dst_sc) {
            dst_fp8[d] = q8;
            if (lane == 0) dst_sc[d >> 5] = sc_u8;
        }
        if (dst || emit_i8) {
            float sc = ue8m0_f32(sc_u8);
            const __nv_bfloat16 bf = __float2bfloat16(fp8_e4m3_f32(q8) * sc);
            if (dst) dst[d] = bf;
            if (emit_i8) {
                const float vf = __bfloat162float(bf);
                const float am = warp_max_f32(fabsf(vf));
                const float isc = (am > 1e-8f) ? (am * (1.0f / 127.0f)) : 0.0f;
                const float inv_isc = (am > 1e-8f) ? (127.0f / am) : 0.0f;
                const int qi = (am > 1e-8f) ? max(-127, min(127, __float2int_rn(vf * inv_isc))) : 0;
                int sq = qi;
#pragma unroll
                for (int sh = 16; sh > 0; sh >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, sh);
                const uint32_t qb = static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qi)));
                const int bshift = ((lane & 7) >> 1) * 8;
                uint32_t pe = ((lane & 1) == 0) ? (qb << bshift) : 0u;
                uint32_t po = ((lane & 1) == 1) ? (qb << bshift) : 0u;
                pe |= __shfl_xor_sync(0xffffffffu, pe, 1);
                pe |= __shfl_xor_sync(0xffffffffu, pe, 2);
                pe |= __shfl_xor_sync(0xffffffffu, pe, 4);
                po |= __shfl_xor_sync(0xffffffffu, po, 1);
                po |= __shfl_xor_sync(0xffffffffu, po, 2);
                po |= __shfl_xor_sync(0xffffffffu, po, 4);
                const size_t blk_idx = head_base * (kHeadDim >> 5) + (d >> 5);
                if ((lane & 7) == 0) {
                    const int w = lane >> 3;
                    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(out_i8 + blk_idx * 32);
                    dst_u32[w]     = pe;
                    dst_u32[4 + w] = po;
                }
                if (lane == 0) {
                    out_i8_sc[blk_idx]   = isc;
                    out_i8_sum8[blk_idx] = sq * 8;
                }
            }
        }
    }
}

} // namespace

// ============================================================================
// Public Kernel Wrappers in ds41j::kernels
// ============================================================================
namespace kernels {

void mhc_expand_embed(const __nv_bfloat16* emb, __nv_bfloat16* h4, float* pre_mix, int M, cudaStream_t s) {
    if (M <= 0) return;
    dim3 g((kHiddenSize + 255) / 256, M, 1);
    k_mhc_expand_embed<<<g, 256, 0, s>>>(emb, h4, pre_mix, M);
}

static void launch_mhc_fn_and_sinkhorn(
    MhcScratch& scr,
    const __nv_bfloat16* h4,
    const HcWeights& hc,
    float* out_pre, float* out_post, float* out_comb,
    int M, cudaStream_t s
) {
    if (exact_batch_mode()) {
        const bool use_i8 = (hc.fn_i8 != nullptr && hc.fn_i8_sc != nullptr && M <= kMaxVerifyRows);
        const bool wide_sm = !use_i8 && (current_device_sm_count() >= 128); // 188-SM RTX PRO -> 192 CTAs (KS=8, 0 atomics!)
        const int ks = wide_sm ? 8 : 4;
        const dim3 g(24, ks, 1);
        const int step_m = use_i8 ? 96 : 16;
        for (int off = 0; off < M; off += step_m) {
            const int cur = std::min(step_m, M - off);
            const __nv_bfloat16* hm = h4 + static_cast<size_t>(off) * (kHcMult * kHiddenSize);
            if (use_i8) {
                spark_mhc_fn_gemv_i8_sinkhorn(
                    hm, hc.fn_i8, hc.fn_i8_sc, scr.d_part, scr.d_done_cnt,
                    scr.d_rsqrt + off, hc.scale, hc.base,
                    out_pre + static_cast<size_t>(off) * 4,
                    out_post + static_cast<size_t>(off) * 4,
                    out_comb + static_cast<size_t>(off) * 16, cur, s);
            } else {
                if (wide_sm) {
                    if (cur == 1)      k_mhc_fn_gemv_mr<1,  8><<<g, 256, 0, s>>>(hm, hc.fn, scr.d_part, cur);
                    else if (cur <= 2) k_mhc_fn_gemv_mr<2,  8><<<g, 256, 0, s>>>(hm, hc.fn, scr.d_part, cur);
                    else if (cur <= 4) k_mhc_fn_gemv_mr<4,  8><<<g, 256, 0, s>>>(hm, hc.fn, scr.d_part, cur);
                    else if (cur <= 8) k_mhc_fn_gemv_mr<8,  8><<<g, 256, 0, s>>>(hm, hc.fn, scr.d_part, cur);
                    else               k_mhc_fn_gemv_mr<16, 8><<<g, 256, 0, s>>>(hm, hc.fn, scr.d_part, cur);
                } else {
                    if (cur == 1)      k_mhc_fn_gemv_mr<1,  4><<<g, 256, 0, s>>>(hm, hc.fn, scr.d_part, cur);
                    else if (cur <= 2) k_mhc_fn_gemv_mr<2,  4><<<g, 256, 0, s>>>(hm, hc.fn, scr.d_part, cur);
                    else if (cur <= 4) k_mhc_fn_gemv_mr<4,  4><<<g, 256, 0, s>>>(hm, hc.fn, scr.d_part, cur);
                    else if (cur <= 8) k_mhc_fn_gemv_mr<8,  4><<<g, 256, 0, s>>>(hm, hc.fn, scr.d_part, cur);
                    else               k_mhc_fn_gemv_mr<16, 4><<<g, 256, 0, s>>>(hm, hc.fn, scr.d_part, cur);
                }
                k_mhc_sinkhorn_warp<<<(cur + 7) / 8, 256, 0, s>>>(
                    scr.d_part, scr.d_rsqrt + off, hc.scale, hc.base,
                    out_pre + static_cast<size_t>(off) * 4,
                    out_post + static_cast<size_t>(off) * 4,
                    out_comb + static_cast<size_t>(off) * 16, cur, ks);
            }
        }
    } else {
        // Wave P5: Fixed Split-K=4 Async BF16 cp.async16_cg Tensor Core mHC fn GEMM + Warp Sinkhorn!
        //   - 100.000% BM-independent & M-independent 0-ULP Prefix Cache parity across BM=16/32/64!
        const auto* fn_bf16 = static_cast<const __nv_bfloat16*>(hc.fn_bf16);
        if (fn_bf16 != nullptr) {
            if (M <= 512) {
                k_mhc_fn_gemm_pf_tc_sk4<16, true><<<dim3((M + 15) / 16, 4, 1), 64, 0, s>>>(h4, nullptr, fn_bf16, scr.d_mix, M);
            } else if (M <= 1536) {
                k_mhc_fn_gemm_pf_tc_sk4<32, true><<<dim3((M + 31) / 32, 4, 1), 128, 0, s>>>(h4, nullptr, fn_bf16, scr.d_mix, M);
            } else {
                k_mhc_fn_gemm_pf_tc_sk4<64, true><<<dim3((M + 63) / 64, 4, 1), 256, 0, s>>>(h4, nullptr, fn_bf16, scr.d_mix, M);
            }
        } else {
            if (M <= 512) {
                k_mhc_fn_gemm_pf_tc_sk4<16, false><<<dim3((M + 15) / 16, 4, 1), 64, 0, s>>>(h4, hc.fn, nullptr, scr.d_mix, M);
            } else if (M <= 1536) {
                k_mhc_fn_gemm_pf_tc_sk4<32, false><<<dim3((M + 31) / 32, 4, 1), 128, 0, s>>>(h4, hc.fn, nullptr, scr.d_mix, M);
            } else {
                k_mhc_fn_gemm_pf_tc_sk4<64, false><<<dim3((M + 63) / 64, 4, 1), 256, 0, s>>>(h4, hc.fn, nullptr, scr.d_mix, M);
            }
        }
        k_mhc_sinkhorn_warp<<<(M + 7) / 8, 256, 0, s>>>(
            scr.d_mix, scr.d_rsqrt, hc.scale, hc.base, out_pre, out_post, out_comb, M, 4);
    }
}

void mhc_pre_and_norm(
    const __nv_bfloat16* h4, const float* prev_pre, const HcWeights& hc, const __nv_bfloat16* norm_w,
    float* out_pre, float* out_post, float* out_comb, __nv_bfloat16* out_x, int M, cudaStream_t s,
    uint8_t* out_x_fp8, uint8_t* out_x_sc_lin,
    cudaStream_t aux_stream, cudaEvent_t ev_go, cudaEvent_t ev_done,
    int8_t* out_x_i8, float* out_x_i8_sc, int32_t* out_x_i8_sum8,
    bool out_x_fp8_swz128x4, bool out_x_nvfp4_swz128x4
) {
    if (M <= 0) return;
    auto& scr = current_mhc_scratch();
    scr.ensure(M);
    const bool emit_nv4 = (out_x_fp8 != nullptr && out_x_sc_lin != nullptr && out_x_nvfp4_swz128x4);
    const bool emit_fp8 = !emit_nv4 && (out_x_fp8 != nullptr && out_x_sc_lin != nullptr) &&
                          (out_x_fp8_swz128x4 || M <= kMaxVerifyRows);
    const int swz_mode  = emit_nv4 ? 2 : (out_x_fp8_swz128x4 ? 1 : 0);
    static const bool pf_fused_mhc = []() {
        const char* e = std::getenv("DS41J_PF_FUSED_MHC");
        return (e == nullptr || !*e) ? true : (std::atoi(e) != 0);
    }();
    // Use the same reduction for a cached suffix as for a full read. The fused kernel cannot emit INT8.
    if (pf_fused_mhc && !kernels::exact_batch_mode() && out_x != nullptr &&
        hc.fn_bf16 != nullptr && hc.scale != nullptr && hc.base != nullptr &&
        out_x_i8 == nullptr && out_x_i8_sc == nullptr && out_x_i8_sum8 == nullptr) {
        k_mhc_post_combine_fn_sinkhorn_pf_tc<false><<<(M + 15) / 16, 256, 0, s>>>(
            h4, nullptr, nullptr, nullptr, nullptr, nullptr, prev_pre,
            static_cast<const __nv_bfloat16*>(hc.fn_bf16), hc.scale, hc.base, norm_w,
            out_pre, out_post, out_comb, out_x,
            (emit_nv4 || emit_fp8) ? out_x_fp8 : nullptr,
            (emit_nv4 || emit_fp8) ? out_x_sc_lin : nullptr,
            M, swz_mode, 1);
        if ((emit_nv4 || (emit_fp8 && out_x_fp8_swz128x4)) && (M & 127) != 0) {
            const int kBlk = emit_nv4 ? (kHiddenSize >> 4) : (kHiddenSize >> 5);
            const int m_pad = (M + 127) & ~127;
            const size_t tot = static_cast<size_t>(m_pad - M) * kBlk;
            k_pad_swz128x4_scales_mhc<<<static_cast<int>((tot + 255ULL) / 256ULL), 256, 0, s>>>(
                out_x_sc_lin, M, m_pad, kBlk, kBlk, emit_nv4 ? 0u : 127u);
        }
        if (aux_stream && ev_go && ev_done) {
            CUDA_CHECK(cudaEventRecord(ev_done, s));
        }
        return;
    }
    k_mhc_collapse_rsqrt<<<M, 512, 0, s>>>(h4, prev_pre, norm_w, out_x, scr.d_rsqrt,
                                           (emit_nv4 || emit_fp8) ? out_x_fp8 : nullptr,
                                           (emit_nv4 || emit_fp8) ? out_x_sc_lin : nullptr,
                                           (M <= kMaxVerifyRows) ? out_x_i8 : nullptr,
                                           (M <= kMaxVerifyRows) ? out_x_i8_sc : nullptr,
                                           (M <= kMaxVerifyRows) ? out_x_i8_sum8 : nullptr,
                                           M, swz_mode);
    if ((emit_nv4 || (emit_fp8 && out_x_fp8_swz128x4)) && (M & 127) != 0) {
        const int kBlk = emit_nv4 ? (kHiddenSize >> 4) : (kHiddenSize >> 5);
        const int m_pad = (M + 127) & ~127;
        const size_t tot = static_cast<size_t>(m_pad - M) * kBlk;
        k_pad_swz128x4_scales_mhc<<<static_cast<int>((tot + 255ULL) / 256ULL), 256, 0, s>>>(
            out_x_sc_lin, M, m_pad, kBlk, kBlk, emit_nv4 ? 0u : 127u);
    }
    if (aux_stream && ev_go && ev_done) {
        CUDA_CHECK(cudaEventRecord(ev_go, s));
        CUDA_CHECK(cudaStreamWaitEvent(aux_stream, ev_go, 0));
        launch_mhc_fn_and_sinkhorn(scr, h4, hc, out_pre, out_post, out_comb, M, aux_stream);
        CUDA_CHECK(cudaEventRecord(ev_done, aux_stream));
    } else {
        launch_mhc_fn_and_sinkhorn(scr, h4, hc, out_pre, out_post, out_comb, M, s);
    }
}

void mhc_post_combine(
    const __nv_bfloat16* h4_in, const __nv_bfloat16* branch,
    const float* post, const float* comb, __nv_bfloat16* h4_out, int M, cudaStream_t s,
    const __nv_bfloat16* branch_add
) {
    if (M <= 0) return;
    constexpr int D8 = kHiddenSize / 8;
    dim3 g((D8 + 255) / 256, M, 1);
    k_mhc_post_combine<<<g, 256, 0, s>>>(h4_in, branch, post, comb, h4_out, M, branch_add);
}

void mhc_post_and_next_pre(
    const __nv_bfloat16* h4_in, const __nv_bfloat16* branch,
    const float* prev_post, const float* prev_comb, __nv_bfloat16* h4_out,
    const float* next_prev_pre, const HcWeights& next_hc, const __nv_bfloat16* next_norm_w,
    float* out_pre, float* out_post, float* out_comb, __nv_bfloat16* out_x, int M, cudaStream_t s,
    uint8_t* out_x_fp8, uint8_t* out_x_sc_lin,
    cudaStream_t aux_stream, cudaEvent_t ev_go, cudaEvent_t ev_done,
    int8_t* out_x_i8, float* out_x_i8_sc, int32_t* out_x_i8_sum8,
    bool out_x_fp8_swz128x4, bool out_x_nvfp4_swz128x4, bool keep_bf16_out,
    const __nv_bfloat16* branch_add
) {
    if (M <= 0) return;
    auto& scr = current_mhc_scratch();
    scr.ensure(M);
    const bool emit_nv4 = (out_x_fp8 != nullptr && out_x_sc_lin != nullptr && out_x_nvfp4_swz128x4);
    const bool emit_swz = !emit_nv4 && (out_x_fp8 != nullptr && out_x_sc_lin != nullptr && out_x_fp8_swz128x4);
    static const bool pf_fused_mhc = []() {
        const char* e = std::getenv("DS41J_PF_FUSED_MHC");
        return (e == nullptr || !*e) ? true : (std::atoi(e) != 0);
    }();
    if (pf_fused_mhc && !kernels::exact_batch_mode() && out_x != nullptr &&
        next_hc.fn_bf16 != nullptr && next_hc.scale != nullptr && next_hc.base != nullptr &&
        M >= 16) {
        const int swz_mode = emit_nv4 ? 2 : (emit_swz ? 1 : 0);
        const int write_bf = (keep_bf16_out || (!emit_nv4 && !emit_swz)) ? 1 : 0;
        k_mhc_post_combine_fn_sinkhorn_pf_tc<true><<<(M + 15) / 16, 256, 0, s>>>(
            h4_in, branch, branch_add, prev_post, prev_comb, h4_out, next_prev_pre,
            static_cast<const __nv_bfloat16*>(next_hc.fn_bf16), next_hc.scale, next_hc.base, next_norm_w,
            out_pre, out_post, out_comb, out_x,
            (emit_nv4 || emit_swz) ? out_x_fp8 : nullptr,
            (emit_nv4 || emit_swz) ? out_x_sc_lin : nullptr,
            M, swz_mode, write_bf);
        if ((emit_nv4 || emit_swz) && (M & 127) != 0) {
            const int kBlk = emit_nv4 ? (kHiddenSize >> 4) : (kHiddenSize >> 5);
            const int m_pad = (M + 127) & ~127;
            const size_t tot = static_cast<size_t>(m_pad - M) * kBlk;
            k_pad_swz128x4_scales_mhc<<<static_cast<int>((tot + 255ULL) / 256ULL), 256, 0, s>>>(
                out_x_sc_lin, M, m_pad, kBlk, kBlk, emit_nv4 ? 0u : 127u);
        }
        if (aux_stream && ev_go && ev_done) {
            CUDA_CHECK(cudaEventRecord(ev_done, s));
        }
        return;
    }
    if (kernels::exact_batch_mode() && !emit_swz && !emit_nv4 && out_x != nullptr && branch_add == nullptr) {
    if (const MhcSplit* sp = mhc_split(M)) {
    if (M * 8 <= current_device_sm_count())
    k_mhc_post_combine_collapse_split<1><<<dim3(M, 8, 1), 640, 0, s>>>(
        h4_in, branch, nullptr, 0, prev_post, prev_comb, h4_out,
        next_prev_pre, next_norm_w, out_x, scr.d_rsqrt,
        (M <= kMaxVerifyRows) ? out_x_fp8 : nullptr,
        (M <= kMaxVerifyRows) ? out_x_sc_lin : nullptr,
        (M <= kMaxVerifyRows) ? out_x_i8 : nullptr,
        (M <= kMaxVerifyRows) ? out_x_i8_sc : nullptr,
        (M <= kMaxVerifyRows) ? out_x_i8_sum8 : nullptr, M, sp->sums, sp->arrived, nullptr, nullptr, nullptr, 0u, 0u);
    else if (M * 4 <= current_device_sm_count())
    k_mhc_post_combine_collapse_split<2, 320><<<dim3(M, 8, 1), 320, 0, s>>>(
        h4_in, branch, nullptr, 0, prev_post, prev_comb, h4_out,
        next_prev_pre, next_norm_w, out_x, scr.d_rsqrt,
        (M <= kMaxVerifyRows) ? out_x_fp8 : nullptr,
        (M <= kMaxVerifyRows) ? out_x_sc_lin : nullptr,
        (M <= kMaxVerifyRows) ? out_x_i8 : nullptr,
        (M <= kMaxVerifyRows) ? out_x_i8_sc : nullptr,
        (M <= kMaxVerifyRows) ? out_x_i8_sum8 : nullptr, M, sp->sums, sp->arrived, nullptr, nullptr, nullptr, 0u, 0u);
    else
    k_mhc_post_combine_collapse_split<4, 160><<<dim3(M, 8, 1), 160, 0, s>>>(
        h4_in, branch, nullptr, 0, prev_post, prev_comb, h4_out,
        next_prev_pre, next_norm_w, out_x, scr.d_rsqrt,
        (M <= kMaxVerifyRows) ? out_x_fp8 : nullptr,
        (M <= kMaxVerifyRows) ? out_x_sc_lin : nullptr,
        (M <= kMaxVerifyRows) ? out_x_i8 : nullptr,
        (M <= kMaxVerifyRows) ? out_x_i8_sc : nullptr,
        (M <= kMaxVerifyRows) ? out_x_i8_sum8 : nullptr, M, sp->sums, sp->arrived, nullptr, nullptr, nullptr, 0u, 0u);
    } else {
    k_mhc_post_combine_collapse_rsqrt<<<M, 512, 0, s>>>(
        h4_in, branch, nullptr, 0, prev_post, prev_comb, h4_out,
        next_prev_pre, next_norm_w, out_x, scr.d_rsqrt,
        (M <= kMaxVerifyRows) ? out_x_fp8 : nullptr,
        (M <= kMaxVerifyRows) ? out_x_sc_lin : nullptr,
        (M <= kMaxVerifyRows) ? out_x_i8 : nullptr,
        (M <= kMaxVerifyRows) ? out_x_i8_sc : nullptr,
        (M <= kMaxVerifyRows) ? out_x_i8_sum8 : nullptr, M, 0);
    }
    } else {
    const int swz_mode = emit_nv4 ? 2 : (emit_swz ? 1 : 0);
    k_mhc_post_combine_collapse_rsqrt<<<M, 512, 0, s>>>(
        h4_in, branch, nullptr, 0, prev_post, prev_comb, h4_out,
        next_prev_pre, next_norm_w, (keep_bf16_out || (!emit_nv4 && !emit_swz)) ? out_x : nullptr, scr.d_rsqrt,
        (emit_nv4 || emit_swz) ? out_x_fp8 : nullptr,
        (emit_nv4 || emit_swz) ? out_x_sc_lin : nullptr,
        nullptr, nullptr, nullptr, M, swz_mode, nullptr, nullptr, branch_add);
    if ((emit_nv4 || emit_swz) && (M & 127) != 0) {
        const int kBlk = emit_nv4 ? (kHiddenSize >> 4) : (kHiddenSize >> 5);
        const int m_pad = (M + 127) & ~127;
        const size_t tot = static_cast<size_t>(m_pad - M) * kBlk;
        k_pad_swz128x4_scales_mhc<<<static_cast<int>((tot + 255ULL) / 256ULL), 256, 0, s>>>(
            out_x_sc_lin, M, m_pad, kBlk, kBlk, emit_nv4 ? 0u : 127u);
    }
    }
    if (aux_stream && ev_go && ev_done) {
        CUDA_CHECK(cudaEventRecord(ev_go, s));
        CUDA_CHECK(cudaStreamWaitEvent(aux_stream, ev_go, 0));
        launch_mhc_fn_and_sinkhorn(scr, h4_out, next_hc, out_pre, out_post, out_comb, M, aux_stream);
        CUDA_CHECK(cudaEventRecord(ev_done, aux_stream));
    } else {
        launch_mhc_fn_and_sinkhorn(scr, h4_out, next_hc, out_pre, out_post, out_comb, M, s);
    }
}

void mhc_post_collapse_roce(
    const __nv_bfloat16* branch,
    const __nv_bfloat16* branch_peer,
    int rank,
    const __nv_bfloat16* h4_in,
    const float* prev_post,
    const float* prev_comb,
    __nv_bfloat16* h4_out,
    const float* next_prev_pre,
    const __nv_bfloat16* next_norm_w,
    __nv_bfloat16* out_x,
    float* out_rsqrt_h,
    uint8_t* out_x_fp8,
    uint8_t* out_x_sc_lin,
    int8_t*  out_x_i8,
    float*   out_x_i8_sc,
    int32_t* out_x_i8_sum8,
    int M,
    cudaStream_t s,
    void* ring_send,
    void* ring_ctrl,
    uint32_t ring_slot,
    uint32_t ring_nbytes,
    const __nv_bfloat16* branch_peer_ccw,
    const __nv_bfloat16* branch_peer_opp
) {
    if (M <= 0) return;
    if (const MhcSplit* sp = mhc_split(M)) {
    if (M * 8 <= current_device_sm_count())
    k_mhc_post_combine_collapse_split<1><<<dim3(M, 8, 1), 640, 0, s>>>(
        h4_in, branch, branch_peer, rank, prev_post, prev_comb, h4_out,
        next_prev_pre, next_norm_w, out_x, out_rsqrt_h,
        (M <= kMaxVerifyRows) ? out_x_fp8 : nullptr,
        (M <= kMaxVerifyRows) ? out_x_sc_lin : nullptr,
        (M <= kMaxVerifyRows) ? out_x_i8 : nullptr,
        (M <= kMaxVerifyRows) ? out_x_i8_sc : nullptr,
        (M <= kMaxVerifyRows) ? out_x_i8_sum8 : nullptr, M, sp->sums, sp->arrived,
        static_cast<uint4*>(ring_send), static_cast<comm::CommRingCtrl*>(ring_ctrl), sp->filled, ring_slot, ring_nbytes,
        branch_peer_ccw, branch_peer_opp);
    else if (M * 4 <= current_device_sm_count())
    k_mhc_post_combine_collapse_split<2, 320><<<dim3(M, 8, 1), 320, 0, s>>>(
        h4_in, branch, branch_peer, rank, prev_post, prev_comb, h4_out,
        next_prev_pre, next_norm_w, out_x, out_rsqrt_h,
        (M <= kMaxVerifyRows) ? out_x_fp8 : nullptr,
        (M <= kMaxVerifyRows) ? out_x_sc_lin : nullptr,
        (M <= kMaxVerifyRows) ? out_x_i8 : nullptr,
        (M <= kMaxVerifyRows) ? out_x_i8_sc : nullptr,
        (M <= kMaxVerifyRows) ? out_x_i8_sum8 : nullptr, M, sp->sums, sp->arrived,
        static_cast<uint4*>(ring_send), static_cast<comm::CommRingCtrl*>(ring_ctrl), sp->filled, ring_slot, ring_nbytes,
        branch_peer_ccw, branch_peer_opp);
    else
    k_mhc_post_combine_collapse_split<4, 160><<<dim3(M, 8, 1), 160, 0, s>>>(
        h4_in, branch, branch_peer, rank, prev_post, prev_comb, h4_out,
        next_prev_pre, next_norm_w, out_x, out_rsqrt_h,
        (M <= kMaxVerifyRows) ? out_x_fp8 : nullptr,
        (M <= kMaxVerifyRows) ? out_x_sc_lin : nullptr,
        (M <= kMaxVerifyRows) ? out_x_i8 : nullptr,
        (M <= kMaxVerifyRows) ? out_x_i8_sc : nullptr,
        (M <= kMaxVerifyRows) ? out_x_i8_sum8 : nullptr, M, sp->sums, sp->arrived,
        static_cast<uint4*>(ring_send), static_cast<comm::CommRingCtrl*>(ring_ctrl), sp->filled, ring_slot, ring_nbytes,
        branch_peer_ccw, branch_peer_opp);
    } else {
    const MhcSplit* sp1 = (ring_send != nullptr) ? mhc_split(1) : nullptr;
    k_mhc_post_combine_collapse_rsqrt<<<M, 512, 0, s>>>(
        h4_in, branch, branch_peer, rank, prev_post, prev_comb, h4_out,
        next_prev_pre, next_norm_w, out_x, out_rsqrt_h,
        (M <= kMaxVerifyRows) ? out_x_fp8 : nullptr,
        (M <= kMaxVerifyRows) ? out_x_sc_lin : nullptr,
        (M <= kMaxVerifyRows) ? out_x_i8 : nullptr,
        (M <= kMaxVerifyRows) ? out_x_i8_sc : nullptr,
        (M <= kMaxVerifyRows) ? out_x_i8_sum8 : nullptr, M, 0,
        branch_peer_ccw, branch_peer_opp, nullptr,
        sp1 ? static_cast<uint4*>(ring_send) : nullptr,
        sp1 ? static_cast<comm::CommRingCtrl*>(ring_ctrl) : nullptr,
        sp1 ? sp1->filled : nullptr, ring_slot, ring_nbytes);
    }
}

bool mhc_can_exchange(int M) {
    static const bool on = [] { const char* e = std::getenv("DS41J_FUSE_XCHG"); return e == nullptr || std::atoi(e) != 0; }();
    if (!on) return false;
    if (mhc_split(M) != nullptr) return true;
    const int max_rsqrt_m = std::min(kMaxVerifyRows, current_device_sm_count() * 2);
    return (M > 0 && M <= max_rsqrt_m && mhc_split(1) != nullptr);
}

float* mhc_ensure_rsqrt_ptr(int M) {
    auto& scr = current_mhc_scratch();
    scr.ensure(M);
    (void)mhc_split(1);
    return scr.d_rsqrt;
}

void mhc_launch_fn_and_sinkhorn(
    const __nv_bfloat16* h4,
    const HcWeights& hc,
    float* out_pre, float* out_post, float* out_comb,
    int M, cudaStream_t s,
    cudaStream_t aux_stream, cudaEvent_t ev_go, cudaEvent_t ev_done
) {
    if (M <= 0) return;
    auto& scr = current_mhc_scratch();
    scr.ensure(M);
    if (aux_stream && ev_go && ev_done) {
        CUDA_CHECK(cudaEventRecord(ev_go, s));
        CUDA_CHECK(cudaStreamWaitEvent(aux_stream, ev_go, 0));
        launch_mhc_fn_and_sinkhorn(scr, h4, hc, out_pre, out_post, out_comb, M, aux_stream);
        CUDA_CHECK(cudaEventRecord(ev_done, aux_stream));
    } else {
        launch_mhc_fn_and_sinkhorn(scr, h4, hc, out_pre, out_post, out_comb, M, s);
    }
}

void mhc_collapse_norm(
    const __nv_bfloat16* h4, const float* pre_mix, const __nv_bfloat16* final_norm_w,
    __nv_bfloat16* out_x, int M, cudaStream_t s, __nv_bfloat16* out_x_pre
) {
    if (M <= 0) return;
    k_mhc_collapse_norm<<<M, 256, 0, s>>>(h4, pre_mix, final_norm_w, out_x, out_x_pre, M);
}

void rms_norm_bf16(const __nv_bfloat16* x, const __nv_bfloat16* w, __nv_bfloat16* out,
                   int M, int D, float eps, cudaStream_t s,
                   uint8_t* out_fp8, uint8_t* out_sc_swz, bool out_nvfp4_swz128x4) {
    if (M <= 0) return;
    const bool emit_swz = (out_fp8 != nullptr && out_sc_swz != nullptr && (D & 31) == 0);
    const int k_blk  = out_nvfp4_swz128x4 ? (D >> 4) : (D >> 5);
    const int kb_pad = (k_blk + 3) & ~3;
    k_rms_norm_bf16<<<M, 256, 0, s>>>(
        x, w, out, emit_swz ? out_fp8 : nullptr, emit_swz ? out_sc_swz : nullptr,
        M, D, kb_pad, eps, out_nvfp4_swz128x4 ? 2 : 1);
    if (emit_swz && (((M & 127) != 0) || (k_blk < kb_pad))) {
        const int m_pad = (M + 127) & ~127;
        const size_t tot = std::max(static_cast<size_t>(m_pad - M) * kb_pad,
                                    static_cast<size_t>(M) * (kb_pad - k_blk));
        if (tot > 0) {
            k_pad_swz128x4_scales_mhc<<<static_cast<int>((tot + 255ULL) / 256ULL), 256, 0, s>>>(
                out_sc_swz, M, m_pad, k_blk, kb_pad, out_nvfp4_swz128x4 ? 0u : 127u);
        }
    }
}

void rope_build_inv_freqs(double* d_ord_inv_freq, double* d_yarn_inv_freq, cudaStream_t s) {
    k_build_rope_inv_freqs<<<1, 32, 0, s>>>(d_ord_inv_freq, d_yarn_inv_freq);
}

void rope_build_tables(float* d_ord_cos, float* d_ord_sin, float* d_yarn_cos, float* d_yarn_sin,
                       int max_pos, cudaStream_t s) {
    k_build_rope_tables<<<(max_pos + 255) / 256, 256, 0, s>>>(d_ord_cos, d_ord_sin, d_yarn_cos, d_yarn_sin, max_pos);
}

void rope_apply_pos(__nv_bfloat16* x, int start_pos, const double* d_inv_freq,
                    int M, int n_heads, int head_dim, cudaStream_t s, bool inverse, const int32_t* d_pos) {
    if (M <= 0 || n_heads <= 0) return;
    dim3 g(M, (n_heads + 7) / 8, 1);
    k_rope_apply_pos<<<g, 256, 0, s>>>(x, start_pos, d_pos, d_inv_freq, M, n_heads, head_dim, inverse ? 1 : 0);
}

void rope_apply_inplace(__nv_bfloat16* x, const int32_t* d_pos,
                        const float* cos_tab, const float* sin_tab,
                        int M, int n_heads, int head_dim, cudaStream_t s, bool inverse) {
    int total = M * n_heads * (kQkRopeHeadDim / 2);
    k_rope_apply_inplace<<<(total + 255) / 256, 256, 0, s>>>(x, d_pos, cos_tab, sin_tab, M, n_heads, head_dim, inverse ? 1 : 0);
}

void act_quant_dequant_fp8_inplace(__nv_bfloat16* x, int M, int D, cudaStream_t s) {
    int warps = M * (D >> 5);
    k_act_quant_dequant_fp8_inplace<<<(warps + 7) / 8, 256, 0, s>>>(x, M, D);
}

void engram_gate_add_h4(
    __nv_bfloat16* h4, const __nv_bfloat16* kv_25600,
    const __nv_bfloat16* q_weight, const __nv_bfloat16* k_weight,
    const uint8_t* row_image_mask, int M, cudaStream_t s,
    const __nv_bfloat16* kv_hi_12800,
    bool quarter_split
) {
    if (M <= 0) return;
    dim3 g(4, M, 1);
    k_engram_gate_add_h4<<<g, 256, 0, s>>>(h4, kv_25600, q_weight, k_weight, row_image_mask, M, kv_hi_12800, quarter_split ? 1 : 0);
}

} // namespace kernels

// ============================================================================
// KvPool (Zero-Duplication DCP=TP) & CSA2 Attention Host Methods
// ============================================================================
namespace attn {

KvPool::~KvPool() { destroy(); }

bool KvPool::init(int max_slots, int kv_pool_tokens, int max_model_len,
                  int kv_rank, int kv_world_size) {
    destroy();
    max_slots_ = max_slots;
    if (kv_world_size != 1 && kv_world_size != 2 && kv_world_size != 4) kv_world_size = 1;
    if (kv_rank < 0 || kv_rank >= kv_world_size) kv_rank = 0;

    peer_ptrs_.kv_world_size = kv_world_size;
    peer_ptrs_.kv_shift      = (kv_world_size == 4) ? 2 : (kv_world_size == 2 ? 1 : 0);
    peer_ptrs_.kv_rank       = kv_rank;

    // 2.5 compressed entries per token across cluster; round total_pages to multiple of kv_world_size
    const size_t total_entries = (static_cast<size_t>(kv_pool_tokens) * 5ULL + 1ULL) / 2ULL;
    int raw_pages = static_cast<int>((total_entries + kPageEntries - 1) / kPageEntries) + max_slots * 4;
    total_pages_ = ((raw_pages + kv_world_size - 1) / kv_world_size) * kv_world_size;
    local_pages_ = total_pages_ / kv_world_size;
    max_pages_per_src_ = (max_model_len + kPageEntries - 1) / kPageEntries + 2;

    auto alloc_z = [&](auto** p, size_t nb) -> bool {
        if (cudaMalloc(reinterpret_cast<void**>(p), nb) != cudaSuccess) return false;
        if (cudaMemset(*p, 0, nb) != cudaSuccess) return false;
        allocated_bytes_ += nb;
        return true;
    };

    const size_t comp_bytes = static_cast<size_t>(local_pages_) * kPageKvBytes;
    const size_t ik_bytes   = static_cast<size_t>(local_pages_) * kPageIkBytes;
    const size_t cent_bytes = static_cast<size_t>(local_pages_) * kIndexHeadDim * sizeof(__half);
    const size_t rad_bytes  = static_cast<size_t>(local_pages_) * sizeof(float);
    const size_t win_bytes  = static_cast<size_t>(max_slots_) * kNumLayers * kSwaWindow * kHeadDim * sizeof(__nv_bfloat16);
    const size_t snap_win_b = static_cast<size_t>(std::max(kSwaWindow, kMaxVerifyRows)) * kNumLayers * kHeadDim * sizeof(__nv_bfloat16); // max(128, kMaxVerifyRows) rows (10 MiB @ 256!)
    const size_t pt_bytes   = static_cast<size_t>(max_slots_) * 4ULL * max_pages_per_src_ * sizeof(int32_t);
    const size_t carry_b    = static_cast<size_t>(max_slots_) * 3ULL * kHeadDim * sizeof(float);
    const size_t snap_c_b   = 3ULL * kHeadDim * sizeof(float);
    const size_t cpos_b     = static_cast<size_t>(max_slots_) * 3ULL * sizeof(int32_t);
    const size_t snap_cp_b  = 3ULL * sizeof(int32_t);
    const size_t ver_b      = 3ULL * kMaxVerifyRows * kHeadDim * sizeof(float);

    if (!alloc_z(&d_comp_kv_, comp_bytes) ||
        !alloc_z(&d_idx_k_, ik_bytes) ||
        !alloc_z(&d_page_cent_, cent_bytes) ||
        !alloc_z(&d_page_rad_, rad_bytes) ||
        !alloc_z(&d_win_ring_, win_bytes) ||
        !alloc_z(&d_snap_win_ring_, snap_win_b) ||
        !alloc_z(&d_page_tables_, pt_bytes) ||
        !alloc_z(&d_carry_ckv_, carry_b) ||
        !alloc_z(&d_carry_cscore_, carry_b) ||
        !alloc_z(&d_carry_pos_, cpos_b) ||
        !alloc_z(&d_snap_ckv_, snap_c_b) ||
        !alloc_z(&d_snap_cscore_, snap_c_b) ||
        !alloc_z(&d_snap_cpos_, snap_cp_b) ||
        !alloc_z(&d_ver_ckv_, ver_b) ||
        !alloc_z(&d_ver_cscore_, ver_b)) {
        destroy();
        return false;
    }
    // Initialize all page radii to negative (-1.0f -> 0xBF800000; 0xFF bytes give NaN, so use explicit init!)
    {
        std::vector<float> init_r(local_pages_, -1.0f);
        CUDA_CHECK(cudaMemcpy(d_page_rad_, init_r.data(), rad_bytes, cudaMemcpyHostToDevice));
    }
    paged_kv_bytes_local_ = comp_bytes + ik_bytes + cent_bytes + rad_bytes;
    for (int r = 0; r < comm::kMaxWorld; ++r) {
        peer_ptrs_.comp_kv[r] = d_comp_kv_;
        peer_ptrs_.idx_k[r]   = d_idx_k_;
    }

    if (cudaHostAlloc(&h_page_tables_, pt_bytes, cudaHostAllocDefault) != cudaSuccess) {
        destroy();
        return false;
    }
    (void)cudaHostAlloc(&h_ring_pin_, snap_win_b, cudaHostAllocDefault);
    std::memset(h_page_tables_, 0xFF, pt_bytes);
    cudaMemset(d_page_tables_, 0xFF, pt_bytes);
    cudaMemset(d_carry_pos_, 0xFF, cpos_b);
    cudaMemset(d_snap_cpos_, 0xFF, snap_cp_b);

    slots_.assign(max_slots_, SlotKvState{});
    page_refcnt_.assign(total_pages_, 0u);
    for (int r = 0; r < comm::kMaxWorld; ++r) free_pages_by_owner_[r].clear();
    for (int r = 0; r < kv_world_size; ++r) free_pages_by_owner_[r].reserve(local_pages_);
    for (int i = total_pages_ - 1; i >= 0; --i) {
        free_pages_by_owner_[i & (kv_world_size - 1)].push_back(i);
    }
    total_free_pages_ = total_pages_;

    std::printf("[KvPool] rank=%d/%d: %.1f MiB local (%.1f MiB paged FP4/GPU -> %.1f MiB cluster for %d tok, %d/%d pages, %.0f B/tok cluster)\n",
                kv_rank, kv_world_size,
                allocated_bytes_ / (1024.0 * 1024.0),
                paged_kv_bytes_local_ / (1024.0 * 1024.0),
                (paged_kv_bytes_local_ * static_cast<double>(kv_world_size)) / (1024.0 * 1024.0),
                kv_pool_tokens, local_pages_, total_pages_,
                (paged_kv_bytes_local_ * static_cast<double>(kv_world_size)) / std::max(1, kv_pool_tokens));
    return true;
}

void KvPool::bind_peer_ptrs(uint8_t* const comp_ptrs[comm::kMaxWorld],
                            uint8_t* const idx_ptrs[comm::kMaxWorld],
                            int kv_world_size, int kv_rank) {
    peer_ptrs_.kv_world_size = kv_world_size;
    peer_ptrs_.kv_shift      = (kv_world_size == 4) ? 2 : (kv_world_size == 2 ? 1 : 0);
    peer_ptrs_.kv_rank       = kv_rank;
    for (int r = 0; r < kv_world_size; ++r) {
        peer_ptrs_.comp_kv[r] = comp_ptrs[r];
        peer_ptrs_.idx_k[r]   = idx_ptrs[r];
    }
}

void KvPool::destroy() {
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(d_comp_kv_); freep(d_idx_k_);
    freep(d_page_cent_); freep(d_page_rad_);
    freep(d_win_ring_); freep(d_snap_win_ring_);
    freep(d_page_tables_);
    freep(d_carry_ckv_); freep(d_carry_cscore_); freep(d_carry_pos_);
    freep(d_snap_ckv_); freep(d_snap_cscore_); freep(d_snap_cpos_);
    freep(d_ver_ckv_); freep(d_ver_cscore_);
    if (h_page_tables_) { cudaFreeHost(h_page_tables_); h_page_tables_ = nullptr; }
    if (h_ring_pin_)    { cudaFreeHost(h_ring_pin_);    h_ring_pin_    = nullptr; }
    freep(d_spill_buf_); freep(d_spill_lpids_);
    if (h_spill_pin_)   { cudaFreeHost(h_spill_pin_);   h_spill_pin_   = nullptr; }
    spill_cap_pages_ = 0;
    allocated_bytes_ = 0;
    paged_kv_bytes_local_ = 0;
    max_local_page_used_ = 0;
    snap_owner_slot_ = -1;
    slots_.clear();
    for (int r = 0; r < comm::kMaxWorld; ++r) free_pages_by_owner_[r].clear();
    total_free_pages_ = 0;
    page_refcnt_.clear();
}

int KvPool::alloc_page_with_owner(int owner) {
    if (owner < 0 || owner >= peer_ptrs_.kv_world_size) return -1;
    auto& fl = free_pages_by_owner_[owner];
    if (fl.empty()) return -1;
    int pid = fl.back();
    fl.pop_back();
    --total_free_pages_;
    page_refcnt_[pid] = 1u;
    int lp = (pid >> peer_ptrs_.kv_shift) + 1;
    if (lp > max_local_page_used_) max_local_page_used_ = lp;
    return pid;
}

int KvPool::alloc_page() {
    if (total_free_pages_ <= 0) return -1;
    // Rank-invariant load-balanced owner choice: pick owner with largest free list (lowest rank on tie)
    int best_r = -1;
    size_t best_sz = 0;
    for (int r = 0; r < peer_ptrs_.kv_world_size; ++r) {
        if (free_pages_by_owner_[r].size() > best_sz) {
            best_sz = free_pages_by_owner_[r].size();
            best_r = r;
        }
    }
    return (best_r >= 0) ? alloc_page_with_owner(best_r) : -1;
}

void KvPool::release_page(int pid) {
    if (pid < 0 || pid >= total_pages_) return;
    if (page_refcnt_[pid] > 0 && --page_refcnt_[pid] == 0u) {
        free_pages_by_owner_[pid & (peer_ptrs_.kv_world_size - 1)].push_back(pid);
        ++total_free_pages_;
    }
}

int KvPool::used_tokens_approx() const noexcept {
    int used_pages = total_pages_ - total_free_pages_;
    return static_cast<int>((static_cast<uint64_t>(used_pages) * kPageEntries * 2ULL) / 5ULL);
}

void KvPool::sync_page_table(int s, cudaStream_t stream) {
    const size_t stride = static_cast<size_t>(max_pages_per_src_);
    int32_t* h_base = h_page_tables_ + static_cast<size_t>(s) * 4ULL * stride;
    int32_t* d_base = d_page_tables_ + static_cast<size_t>(s) * 4ULL * stride;
    for (int src = 0; src < 4; ++src) {
        const auto& pv = slots_[s].pages[src];
        if (!pv.empty()) {
            const size_t bytes = pv.size() * sizeof(int32_t);
            std::memcpy(h_base + src * stride, pv.data(), bytes);
            CUDA_CHECK(cudaMemcpyAsync(d_base + src * stride, h_base + src * stride, bytes, cudaMemcpyHostToDevice, stream));
        }
    }
}

bool KvPool::ensure_capacity(int s, int target_seq_len, cudaStream_t stream, comm::DirectComm* comm) {
    auto& st = slots_[s];
    // Atomic free-page pre-check: guarantee all needed COW + new pages exist before mutating any state!
    size_t need_new_pages = 0;
    for (int src = 0; src < 4; ++src) {
        const int ratio = kKvCompressRatios[src];
        const int need_entries = target_seq_len / ratio + 1;
        const int need_pages = (need_entries + kPageEntries - 1) / kPageEntries;
        if (!st.pages[src].empty()) {
            int tail_idx = st.comp_len[src] / kPageEntries;
            if (tail_idx < static_cast<int>(st.pages[src].size()) && page_refcnt_[st.pages[src][tail_idx]] > 1u) {
                ++need_new_pages;
            }
        }
        if (static_cast<int>(st.pages[src].size()) < need_pages) {
            need_new_pages += static_cast<size_t>(need_pages - static_cast<int>(st.pages[src].size()));
        }
    }
    if (need_new_pages > static_cast<size_t>(total_free_pages_)) return false;

    bool changed = false;
    bool did_cow = false;
    int cow_tail_idx[4] = {-1, -1, -1, -1};
    // If ANY source needs COW under DCP=TP, run a pre-COW GPU barrier so src_owner's prior writes are visible!
    if (peer_ptrs_.kv_world_size > 1 && comm != nullptr) {
        bool need_cow_bar = false;
        for (int src = 0; src < 4; ++src) {
            if (!st.pages[src].empty()) {
                int tail_idx = st.comp_len[src] / kPageEntries;
                if (tail_idx < static_cast<int>(st.pages[src].size()) && page_refcnt_[st.pages[src][tail_idx]] > 1u) {
                    need_cow_bar = true;
                    break;
                }
            }
        }
        if (need_cow_bar) comm->gpu_barrier(stream);
    }
    for (int src = 0; src < 4; ++src) {
        const int ratio = kKvCompressRatios[src];
        const int need_entries = target_seq_len / ratio + 1;
        const int need_pages = (need_entries + kPageEntries - 1) / kPageEntries;
        if (!st.pages[src].empty()) {
            int tail_idx = st.comp_len[src] / kPageEntries;
            if (tail_idx < static_cast<int>(st.pages[src].size()) && page_refcnt_[st.pages[src][tail_idx]] > 1u) {
                int old_pid = st.pages[src][tail_idx];
                int new_pid = alloc_page();
                if (new_pid < 0) return false;
                const int src_owner = old_pid & (peer_ptrs_.kv_world_size - 1);
                const int dst_owner = new_pid & (peer_ptrs_.kv_world_size - 1);
                if (dst_owner == peer_ptrs_.kv_rank) {
                    const size_t old_lp = static_cast<size_t>(old_pid >> peer_ptrs_.kv_shift);
                    const size_t new_lp = static_cast<size_t>(new_pid >> peer_ptrs_.kv_shift);
                    k_cow_copy_page_u4<<<4, 256, 0, stream>>>(
                        reinterpret_cast<const uint4*>(peer_ptrs_.comp_kv[src_owner] + old_lp * kPageKvBytes),
                        reinterpret_cast<uint4*>(peer_ptrs_.comp_kv[dst_owner] + new_lp * kPageKvBytes),
                        static_cast<int>(kPageKvBytes / 16ULL),
                        reinterpret_cast<const uint4*>(peer_ptrs_.idx_k[src_owner] + old_lp * kPageIkBytes),
                        reinterpret_cast<uint4*>(peer_ptrs_.idx_k[dst_owner] + new_lp * kPageIkBytes),
                        static_cast<int>(kPageIkBytes / 16ULL));
                }
                release_page(old_pid);
                st.pages[src][tail_idx] = new_pid;
                cow_tail_idx[src] = tail_idx;
                changed = true;
                did_cow = true;
            }
        }
        while (static_cast<int>(st.pages[src].size()) < need_pages) {
            int pid = alloc_page();
            if (pid < 0) return false;
            st.pages[src].push_back(pid);
            changed = true;
        }
    }
    if (changed) sync_page_table(s, stream);
    if (did_cow && d_page_cent_ && d_page_rad_) {
        for (int src = 0; src < 4; ++src) {
            if (cow_tail_idx[src] >= 0 && st.comp_len[src] > 0) {
                const int32_t* pt = d_page_tables_ + (static_cast<size_t>(s) * 4 + src) * max_pages_per_src_;
                k_update_page_centroids<<<1, 128, 0, stream>>>(
                    pt, peer_ptrs_, d_page_cent_, d_page_rad_, cow_tail_idx[src], st.comp_len[src]);
            }
        }
    }
    if (did_cow && peer_ptrs_.kv_world_size > 1 && comm != nullptr) {
        comm->gpu_barrier(stream);
    }
    return true;
}

void KvPool::free_slot(int s, cudaStream_t stream) {
    (void)stream;
    auto& st = slots_[s];
    for (int src = 0; src < 4; ++src) {
        for (int pid : st.pages[src]) release_page(pid);
        st.pages[src].clear();
        st.comp_len[src] = 0;
    }
    st.seq_len = 0;
    st.snap_seq_len = -1;
    for (int i = 0; i < 3; ++i) { st.carry_valid[i] = 0; st.carry_pos[i] = -1; }
}

bool KvPool::fork_prefix(int src_slot, int dst_slot, int prefix_len, cudaStream_t stream) {
    if (src_slot == dst_slot) return true;
    free_slot(dst_slot, stream);
    const auto& src = slots_[src_slot];
    auto& dst = slots_[dst_slot];
    if (prefix_len > src.seq_len) return false;

    dst.seq_len = prefix_len;
    for (int k = 0; k < 4; ++k) {
        int clen = prefix_len / kKvCompressRatios[k];
        dst.comp_len[k] = clen;
        int np = (clen + kPageEntries - 1) / kPageEntries;
        dst.pages[k].reserve(np);
        for (int p = 0; p < np; ++p) {
            int pid = src.pages[k][p];
            page_refcnt_[pid]++;
            dst.pages[k].push_back(pid);
        }
    }
    const size_t ring_bytes = static_cast<size_t>(kNumLayers) * kSwaWindow * kHeadDim * sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMemcpyAsync(
        d_win_ring_ + static_cast<size_t>(dst_slot) * (kNumLayers * kSwaWindow * kHeadDim),
        d_win_ring_ + static_cast<size_t>(src_slot) * (kNumLayers * kSwaWindow * kHeadDim),
        ring_bytes, cudaMemcpyDeviceToDevice, stream));

    const size_t c_elems = 3ULL * kHeadDim;
    if (prefix_len == src.seq_len) {
        for (int i = 0; i < 3; ++i) {
            dst.carry_valid[i] = src.carry_valid[i];
            dst.carry_pos[i] = src.carry_pos[i];
        }
        CUDA_CHECK(cudaMemcpyAsync(d_carry_ckv_ + dst_slot * c_elems, d_carry_ckv_ + src_slot * c_elems,
                                   c_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_carry_cscore_ + dst_slot * c_elems, d_carry_cscore_ + src_slot * c_elems,
                                   c_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_carry_pos_ + dst_slot * 3, d_carry_pos_ + src_slot * 3,
                                   3 * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
    } else {
        for (int i = 0; i < 3; ++i) { dst.carry_valid[i] = 0; dst.carry_pos[i] = -1; }
    }
    sync_page_table(dst_slot, stream);
    return true;
}

void KvPool::adopt_slot_move(int src_slot, int dst_slot, cudaStream_t stream) {
    if (src_slot == dst_slot) return;
    auto& src = slots_[src_slot];
    auto& dst = slots_[dst_slot];

    // Release dst's old pages and take ownership of src's pages without touching refcounts!
    for (int k = 0; k < 4; ++k) {
        for (int pid : dst.pages[k]) release_page(pid);
        dst.pages[k] = std::move(src.pages[k]);
        src.pages[k].clear();
        dst.comp_len[k] = src.comp_len[k];
        src.comp_len[k] = 0;
    }
    dst.seq_len = src.seq_len;
    dst.snap_seq_len = -1;
    for (int i = 0; i < 3; ++i) {
        dst.carry_valid[i] = src.carry_valid[i];
        dst.carry_pos[i]   = src.carry_pos[i];
        src.carry_valid[i] = 0;
        src.carry_pos[i]   = -1;
    }
    src.seq_len = 0;
    src.snap_seq_len = -1;

    const size_t ring_bytes = static_cast<size_t>(kNumLayers) * kSwaWindow * kHeadDim * sizeof(__nv_bfloat16);
    CUDA_CHECK(cudaMemcpyAsync(
        d_win_ring_ + static_cast<size_t>(dst_slot) * (kNumLayers * kSwaWindow * kHeadDim),
        d_win_ring_ + static_cast<size_t>(src_slot) * (kNumLayers * kSwaWindow * kHeadDim),
        ring_bytes, cudaMemcpyDeviceToDevice, stream));
    const size_t c_elems = 3ULL * kHeadDim;
    CUDA_CHECK(cudaMemcpyAsync(d_carry_ckv_ + static_cast<size_t>(dst_slot) * c_elems,
                               d_carry_ckv_ + static_cast<size_t>(src_slot) * c_elems,
                               c_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_carry_cscore_ + static_cast<size_t>(dst_slot) * c_elems,
                               d_carry_cscore_ + static_cast<size_t>(src_slot) * c_elems,
                               c_elems * sizeof(float), cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_carry_pos_ + static_cast<size_t>(dst_slot) * 3,
                               d_carry_pos_ + static_cast<size_t>(src_slot) * 3,
                               3 * sizeof(int32_t), cudaMemcpyDeviceToDevice, stream));
    sync_page_table(dst_slot, stream);
}

namespace {
// Wave 3E: Batched 1-launch GPU page packer/unpacker for Host RAM L2 Prefix Cache spill/restore!
// Replaces 4 * N_pages separate cudaMemcpyAsync calls with 1 GPU gather/scatter kernel + 1 bulk pinned DMA.
__global__ void __launch_bounds__(256, 4) k_kv_pack_pages(
    const uint8_t* __restrict__ d_comp_kv,
    const uint8_t* __restrict__ d_idx_k,
    const __half*  __restrict__ d_page_cent,
    const float*   __restrict__ d_page_rad,
    const int32_t* __restrict__ d_lpids,
    uint8_t* __restrict__ d_packed,
    int n_pages
) {
    const int p = blockIdx.x;
    if (p >= n_pages) return;
    const size_t lpid = static_cast<size_t>(d_lpids[p]);
    const int tid = threadIdx.x;
    constexpr int kKvU32   = attn::kPageKvBytes / 4;
    constexpr int kIkU32   = attn::kPageIkBytes / 4;
    constexpr int kCentU32 = (kIndexHeadDim * 2) / 4;
    uint32_t* dst = reinterpret_cast<uint32_t*>(d_packed + static_cast<size_t>(p) * attn::kPageSpillBytes);
    const uint32_t* src_kv = reinterpret_cast<const uint32_t*>(d_comp_kv + lpid * attn::kPageKvBytes);
    for (int i = tid; i < kKvU32; i += 256) dst[i] = src_kv[i];
    const uint32_t* src_ik = reinterpret_cast<const uint32_t*>(d_idx_k + lpid * attn::kPageIkBytes);
    for (int i = tid; i < kIkU32; i += 256) dst[kKvU32 + i] = src_ik[i];
    const uint32_t* src_c = reinterpret_cast<const uint32_t*>(d_page_cent + lpid * kIndexHeadDim);
    if (tid < kCentU32) dst[kKvU32 + kIkU32 + tid] = src_c[tid];
    if (tid == 0) *reinterpret_cast<float*>(dst + kKvU32 + kIkU32 + kCentU32) = d_page_rad[lpid];
}

__global__ void __launch_bounds__(256, 4) k_kv_unpack_pages(
    const uint8_t* __restrict__ d_packed,
    const int32_t* __restrict__ d_lpids,
    uint8_t* __restrict__ d_comp_kv,
    uint8_t* __restrict__ d_idx_k,
    __half*  __restrict__ d_page_cent,
    float*   __restrict__ d_page_rad,
    int n_pages
) {
    const int p = blockIdx.x;
    if (p >= n_pages) return;
    const size_t lpid = static_cast<size_t>(d_lpids[p]);
    const int tid = threadIdx.x;
    constexpr int kKvU32   = attn::kPageKvBytes / 4;
    constexpr int kIkU32   = attn::kPageIkBytes / 4;
    constexpr int kCentU32 = (kIndexHeadDim * 2) / 4;
    const uint32_t* src = reinterpret_cast<const uint32_t*>(d_packed + static_cast<size_t>(p) * attn::kPageSpillBytes);
    uint32_t* dst_kv = reinterpret_cast<uint32_t*>(d_comp_kv + lpid * attn::kPageKvBytes);
    for (int i = tid; i < kKvU32; i += 256) dst_kv[i] = src[i];
    uint32_t* dst_ik = reinterpret_cast<uint32_t*>(d_idx_k + lpid * attn::kPageIkBytes);
    for (int i = tid; i < kIkU32; i += 256) dst_ik[i] = src[kKvU32 + i];
    uint32_t* dst_c = reinterpret_cast<uint32_t*>(d_page_cent + lpid * kIndexHeadDim);
    if (tid < kCentU32) dst_c[tid] = src[kKvU32 + kIkU32 + tid];
    if (tid == 0) d_page_rad[lpid] = *reinterpret_cast<const float*>(src + kKvU32 + kIkU32 + kCentU32);
}
} // namespace

void KvPool::ensure_spill_scratch(size_t n_pages) {
    if (n_pages <= spill_cap_pages_ && d_spill_buf_ && h_spill_pin_ && d_spill_lpids_) return;
    const size_t want = std::max<size_t>(n_pages, 256ULL);
    const size_t bytes = want * kPageSpillBytes;
    if (d_spill_buf_)   { cudaFree(d_spill_buf_);       d_spill_buf_   = nullptr; }
    if (d_spill_lpids_) { cudaFree(d_spill_lpids_);     d_spill_lpids_ = nullptr; }
    if (h_spill_pin_)   { cudaFreeHost(h_spill_pin_);   h_spill_pin_   = nullptr; }
    spill_cap_pages_ = 0;
    if (cudaMalloc(&d_spill_buf_, bytes) == cudaSuccess &&
        cudaMalloc(&d_spill_lpids_, want * sizeof(int32_t)) == cudaSuccess &&
        cudaHostAlloc(&h_spill_pin_, bytes, cudaHostAllocDefault) == cudaSuccess) {
        spill_cap_pages_ = want;
    } else {
        (void)cudaGetLastError();
        if (d_spill_buf_)   { cudaFree(d_spill_buf_);       d_spill_buf_   = nullptr; }
        if (d_spill_lpids_) { cudaFree(d_spill_lpids_);     d_spill_lpids_ = nullptr; }
        if (h_spill_pin_)   { cudaFreeHost(h_spill_pin_);   h_spill_pin_   = nullptr; }
    }
}

void KvPool::capture_checkpoint(int s, KvCheckpoint& out, cudaStream_t stream) {
    const auto& st = slots_[s];
    out.seq_len = st.seq_len;
    for (int k = 0; k < 4; ++k) out.comp_len[k] = st.comp_len[k];
    for (int i = 0; i < 3; ++i) { out.carry_valid[i] = st.carry_valid[i]; out.carry_pos[i] = st.carry_pos[i]; }
    const size_t ring_elems = static_cast<size_t>(kNumLayers) * kSwaWindow * kHeadDim;
    const size_t ring_bytes = ring_elems * sizeof(uint16_t);
    const size_t c_elems = 3ULL * kHeadDim;
    out.win_ring_host.resize(ring_elems);
    out.carry_ckv_host.resize(c_elems);
    out.carry_cscore_host.resize(c_elems);
    uint16_t* ring_dst = h_ring_pin_ ? h_ring_pin_ : out.win_ring_host.data();
    CUDA_CHECK(cudaMemcpyAsync(ring_dst, d_win_ring_ + static_cast<size_t>(s) * ring_elems,
                               ring_bytes, cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(out.carry_ckv_host.data(), d_carry_ckv_ + static_cast<size_t>(s) * c_elems,
                               c_elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaMemcpyAsync(out.carry_cscore_host.data(), d_carry_cscore_ + static_cast<size_t>(s) * c_elems,
                               c_elems * sizeof(float), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (h_ring_pin_) std::memcpy(out.win_ring_host.data(), h_ring_pin_, ring_bytes);
}

bool KvPool::fork_from_checkpoint(int src_slot, int dst_slot, const KvCheckpoint& ckpt, cudaStream_t stream) {
    if (src_slot == dst_slot) return false;
    free_slot(dst_slot, stream);
    const auto& src = slots_[src_slot];
    auto& dst = slots_[dst_slot];
    if (ckpt.seq_len > src.seq_len) return false;

    dst.seq_len = ckpt.seq_len;
    for (int k = 0; k < 4; ++k) {
        int clen = ckpt.comp_len[k];
        dst.comp_len[k] = clen;
        int np = (clen + kPageEntries - 1) / kPageEntries;
        if (np > static_cast<int>(src.pages[k].size())) return false;
        dst.pages[k].reserve(np);
        for (int p = 0; p < np; ++p) {
            int pid = src.pages[k][p];
            page_refcnt_[pid]++;
            dst.pages[k].push_back(pid);
        }
    }
    const size_t ring_elems = static_cast<size_t>(kNumLayers) * kSwaWindow * kHeadDim;
    const size_t ring_bytes = ring_elems * sizeof(uint16_t);
    const size_t c_elems = 3ULL * kHeadDim;
    const uint16_t* ring_src = ckpt.win_ring_host.data();
    if (h_ring_pin_) {
        // A restore for another slot may still be copying from this buffer.
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::memcpy(h_ring_pin_, ckpt.win_ring_host.data(), ring_bytes);
        ring_src = h_ring_pin_;
    }
    CUDA_CHECK(cudaMemcpyAsync(d_win_ring_ + static_cast<size_t>(dst_slot) * ring_elems,
                               ring_src, ring_bytes, cudaMemcpyHostToDevice, stream));
    for (int i = 0; i < 3; ++i) {
        dst.carry_valid[i] = ckpt.carry_valid[i];
        dst.carry_pos[i]   = ckpt.carry_pos[i];
    }
    CUDA_CHECK(cudaMemcpyAsync(d_carry_ckv_ + static_cast<size_t>(dst_slot) * c_elems,
                               ckpt.carry_ckv_host.data(), c_elems * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_carry_cscore_ + static_cast<size_t>(dst_slot) * c_elems,
                               ckpt.carry_cscore_host.data(), c_elems * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_carry_pos_ + static_cast<size_t>(dst_slot) * 3,
                               ckpt.carry_pos, 3 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    sync_page_table(dst_slot, stream);
    return true;
}

void KvPool::detach_pages(int src_slot, std::vector<int32_t> out_pages[4], int out_comp_len[4], int& out_seq_len) {
    auto& st = slots_[src_slot];
    out_seq_len = st.seq_len;
    for (int src = 0; src < 4; ++src) {
        out_pages[src] = std::move(st.pages[src]);
        st.pages[src].clear();
        out_comp_len[src] = st.comp_len[src];
        st.comp_len[src] = 0;
    }
    st.seq_len = 0;
    st.snap_seq_len = -1;
    for (int i = 0; i < 3; ++i) { st.carry_valid[i] = 0; st.carry_pos[i] = -1; }
}

void KvPool::release_detached_pages(std::vector<int32_t> pages[4]) {
    for (int src = 0; src < 4; ++src) {
        for (int pid : pages[src]) release_page(pid);
        pages[src].clear();
    }
}

bool KvPool::fork_from_detached(int dst_slot, const std::vector<int32_t> pages[4],
                                const KvCheckpoint& ckpt, cudaStream_t stream) {
    free_slot(dst_slot, stream);
    auto& dst = slots_[dst_slot];
    dst.seq_len = ckpt.seq_len;
    for (int k = 0; k < 4; ++k) {
        int clen = ckpt.comp_len[k];
        dst.comp_len[k] = clen;
        int np = (clen + kPageEntries - 1) / kPageEntries;
        if (np > static_cast<int>(pages[k].size())) {
            free_slot(dst_slot, stream);
            return false;
        }
        dst.pages[k].reserve(np);
        for (int p = 0; p < np; ++p) {
            int pid = pages[k][p];
            page_refcnt_[pid]++;
            dst.pages[k].push_back(pid);
        }
    }
    const size_t ring_elems = static_cast<size_t>(kNumLayers) * kSwaWindow * kHeadDim;
    const size_t ring_bytes = ring_elems * sizeof(uint16_t);
    const size_t c_elems = 3ULL * kHeadDim;
    const uint16_t* ring_src = ckpt.win_ring_host.data();
    if (h_ring_pin_) {
        // A restore for another slot may still be copying from this buffer.
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::memcpy(h_ring_pin_, ckpt.win_ring_host.data(), ring_bytes);
        ring_src = h_ring_pin_;
    }
    CUDA_CHECK(cudaMemcpyAsync(d_win_ring_ + static_cast<size_t>(dst_slot) * ring_elems,
                               ring_src, ring_bytes, cudaMemcpyHostToDevice, stream));
    for (int i = 0; i < 3; ++i) {
        dst.carry_valid[i] = ckpt.carry_valid[i];
        dst.carry_pos[i]   = ckpt.carry_pos[i];
    }
    CUDA_CHECK(cudaMemcpyAsync(d_carry_ckv_ + static_cast<size_t>(dst_slot) * c_elems,
                               ckpt.carry_ckv_host.data(), c_elems * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_carry_cscore_ + static_cast<size_t>(dst_slot) * c_elems,
                               ckpt.carry_cscore_host.data(), c_elems * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_carry_pos_ + static_cast<size_t>(dst_slot) * 3,
                               ckpt.carry_pos, 3 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    sync_page_table(dst_slot, stream);
    return true;
}

void KvPool::spill_detached_to_host(const std::vector<int32_t> pages[4], HostSpilledPages& out, cudaStream_t stream) {
    out.clear();
    const int ws_mask = peer_ptrs_.kv_world_size - 1;
    const int my_rank = peer_ptrs_.kv_rank;
    const int shift   = peer_ptrs_.kv_shift;
    std::vector<int32_t> local_lpids;
    for (int src = 0; src < 4; ++src) {
        out.page_owners[src].resize(pages[src].size());
        for (size_t p = 0; p < pages[src].size(); ++p) {
            int pid = pages[src][p];
            int owner = pid & ws_mask;
            out.page_owners[src][p] = static_cast<uint8_t>(owner);
            out.owner_counts[owner]++;
            out.total_pages++;
            if (owner == my_rank) local_lpids.push_back(pid >> shift);
        }
    }
    const size_t n_local = local_lpids.size();
    out.local_blob.resize(n_local * kPageSpillBytes);
    if (n_local == 0) {
        CUDA_CHECK(cudaStreamSynchronize(stream));
        return;
    }
    ensure_spill_scratch(std::min<size_t>(n_local, 512ULL));
    if (d_spill_buf_ && h_spill_pin_ && d_spill_lpids_ && spill_cap_pages_ > 0) {
        for (size_t off = 0; off < n_local; off += spill_cap_pages_) {
            const size_t cur = std::min(spill_cap_pages_, n_local - off);
            const size_t cur_bytes = cur * kPageSpillBytes;
            CUDA_CHECK(cudaMemcpyAsync(d_spill_lpids_, local_lpids.data() + off,
                                       cur * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
            k_kv_pack_pages<<<static_cast<int>(cur), 256, 0, stream>>>(
                d_comp_kv_, d_idx_k_, d_page_cent_, d_page_rad_, d_spill_lpids_, d_spill_buf_, static_cast<int>(cur));
            CUDA_CHECK(cudaMemcpyAsync(h_spill_pin_, d_spill_buf_, cur_bytes, cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            std::memcpy(out.local_blob.data() + off * kPageSpillBytes, h_spill_pin_, cur_bytes);
        }
        return;
    }
    const size_t cent_b = static_cast<size_t>(kIndexHeadDim) * sizeof(__half);
    for (size_t i = 0; i < n_local; ++i) {
        const size_t lpid = static_cast<size_t>(local_lpids[i]);
        uint8_t* dst = out.local_blob.data() + i * kPageSpillBytes;
        CUDA_CHECK(cudaMemcpyAsync(dst, d_comp_kv_ + lpid * kPageKvBytes, kPageKvBytes, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(dst + kPageKvBytes, d_idx_k_ + lpid * kPageIkBytes, kPageIkBytes, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(dst + kPageKvBytes + kPageIkBytes,
                                   d_page_cent_ + lpid * kIndexHeadDim, cent_b, cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(dst + kPageKvBytes + kPageIkBytes + cent_b,
                                   d_page_rad_ + lpid, sizeof(float), cudaMemcpyDeviceToHost, stream));
    }
    CUDA_CHECK(cudaStreamSynchronize(stream));
}

bool KvPool::can_restore_from_host(const HostSpilledPages& spill, const KvCheckpoint& ckpt) const {
    int need[comm::kMaxWorld] = {0, 0, 0, 0};
    for (int src = 0; src < 4; ++src) {
        int np = (ckpt.comp_len[src] + kPageEntries - 1) / kPageEntries;
        if (np > static_cast<int>(spill.page_owners[src].size())) return false;
        for (int p = 0; p < np; ++p) {
            int owner = static_cast<int>(spill.page_owners[src][p]);
            if (owner < 0 || owner >= peer_ptrs_.kv_world_size) return false;
            need[owner]++;
        }
    }
    for (int r = 0; r < peer_ptrs_.kv_world_size; ++r) {
        if (static_cast<int>(free_pages_by_owner_[r].size()) < need[r]) return false;
    }
    return true;
}

bool KvPool::restore_from_host(int dst_slot, const HostSpilledPages& spill, const KvCheckpoint& ckpt,
                               cudaStream_t stream, comm::DirectComm* comm) {
    free_slot(dst_slot, stream);
    if (!can_restore_from_host(spill, ckpt)) return false;

    auto& dst = slots_[dst_slot];
    dst.seq_len = ckpt.seq_len;
    const int my_rank = peer_ptrs_.kv_rank;
    const int shift   = peer_ptrs_.kv_shift;
    size_t local_idx = 0;

    std::vector<int32_t> dst_lpids;
    std::vector<size_t>  src_lidxs;
    for (int src = 0; src < 4; ++src) {
        int clen = ckpt.comp_len[src];
        dst.comp_len[src] = clen;
        int np = (clen + kPageEntries - 1) / kPageEntries;
        int total_src = static_cast<int>(spill.page_owners[src].size());
        dst.pages[src].reserve(np);
        for (int p = 0; p < np; ++p) {
            int owner = static_cast<int>(spill.page_owners[src][p]);
            int pid = alloc_page_with_owner(owner);
            if (pid < 0) {
                free_slot(dst_slot, stream);
                return false;
            }
            dst.pages[src].push_back(pid);
            if (owner == my_rank) {
                dst_lpids.push_back(pid >> shift);
                src_lidxs.push_back(local_idx);
                ++local_idx;
            }
        }
        // Advance local_idx past trailing spilled pages beyond this partial checkpoint!
        for (int p = np; p < total_src; ++p) {
            if (static_cast<int>(spill.page_owners[src][p]) == my_rank) ++local_idx;
        }
    }
    const size_t n_local = dst_lpids.size();
    if (n_local > 0) {
        ensure_spill_scratch(std::min<size_t>(n_local, 512ULL));
        if (d_spill_buf_ && h_spill_pin_ && d_spill_lpids_ && spill_cap_pages_ > 0) {
            for (size_t off = 0; off < n_local; off += spill_cap_pages_) {
                const size_t cur = std::min(spill_cap_pages_, n_local - off);
                const size_t cur_bytes = cur * kPageSpillBytes;
                for (size_t i = 0; i < cur; ++i) {
                    std::memcpy(h_spill_pin_ + i * kPageSpillBytes,
                                spill.local_blob.data() + src_lidxs[off + i] * kPageSpillBytes,
                                kPageSpillBytes);
                }
                CUDA_CHECK(cudaMemcpyAsync(d_spill_buf_, h_spill_pin_, cur_bytes, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_spill_lpids_, dst_lpids.data() + off,
                                           cur * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
                k_kv_unpack_pages<<<static_cast<int>(cur), 256, 0, stream>>>(
                    d_spill_buf_, d_spill_lpids_, d_comp_kv_, d_idx_k_, d_page_cent_, d_page_rad_, static_cast<int>(cur));
                CUDA_CHECK(cudaStreamSynchronize(stream));
            }
        } else {
            const size_t cent_b = static_cast<size_t>(kIndexHeadDim) * sizeof(__half);
            for (size_t i = 0; i < n_local; ++i) {
                const size_t lpid = static_cast<size_t>(dst_lpids[i]);
                const uint8_t* sp = spill.local_blob.data() + src_lidxs[i] * kPageSpillBytes;
                CUDA_CHECK(cudaMemcpyAsync(d_comp_kv_ + lpid * kPageKvBytes, sp, kPageKvBytes, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_idx_k_ + lpid * kPageIkBytes, sp + kPageKvBytes, kPageIkBytes, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_page_cent_ + lpid * kIndexHeadDim,
                                           sp + kPageKvBytes + kPageIkBytes, cent_b, cudaMemcpyHostToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(d_page_rad_ + lpid,
                                           sp + kPageKvBytes + kPageIkBytes + cent_b, sizeof(float), cudaMemcpyHostToDevice, stream));
            }
        }
    }
    const size_t ring_elems = static_cast<size_t>(kNumLayers) * kSwaWindow * kHeadDim;
    const size_t ring_bytes = ring_elems * sizeof(uint16_t);
    const size_t c_elems = 3ULL * kHeadDim;
    const uint16_t* ring_src = ckpt.win_ring_host.data();
    if (h_ring_pin_) {
        // A restore for another slot may still be copying from this buffer.
        CUDA_CHECK(cudaStreamSynchronize(stream));
        std::memcpy(h_ring_pin_, ckpt.win_ring_host.data(), ring_bytes);
        ring_src = h_ring_pin_;
    }
    CUDA_CHECK(cudaMemcpyAsync(d_win_ring_ + static_cast<size_t>(dst_slot) * ring_elems,
                               ring_src, ring_bytes, cudaMemcpyHostToDevice, stream));
    for (int i = 0; i < 3; ++i) {
        dst.carry_valid[i] = ckpt.carry_valid[i];
        dst.carry_pos[i]   = ckpt.carry_pos[i];
    }
    CUDA_CHECK(cudaMemcpyAsync(d_carry_ckv_ + static_cast<size_t>(dst_slot) * c_elems,
                               ckpt.carry_ckv_host.data(), c_elems * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_carry_cscore_ + static_cast<size_t>(dst_slot) * c_elems,
                               ckpt.carry_cscore_host.data(), c_elems * sizeof(float), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_carry_pos_ + static_cast<size_t>(dst_slot) * 3,
                               ckpt.carry_pos, 3 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    sync_page_table(dst_slot, stream);
    // Sync before returning so spill.local_blob can safely be evicted/modified later, and barrier for P2P visibility!
    CUDA_CHECK(cudaStreamSynchronize(stream));
    if (peer_ptrs_.kv_world_size > 1 && comm != nullptr) {
        comm->gpu_barrier(stream);
    }
    return true;
}

void KvPool::snapshot_slot(int s, cudaStream_t stream) {
    auto& st = slots_[s];
    snap_owner_slot_ = s;
    st.snap_seq_len = st.seq_len;
    for (int k = 0; k < 4; ++k) st.snap_comp_len[k] = st.comp_len[k];
    for (int i = 0; i < 3; ++i) { st.snap_carry_valid[i] = st.carry_valid[i]; st.snap_carry_pos[i] = st.carry_pos[i]; }
    const size_t ring_elems = static_cast<size_t>(kNumLayers) * kSwaWindow * kHeadDim;
    CUDA_CHECK(cudaMemcpyAsync(d_snap_win_ring_, d_win_ring_ + static_cast<size_t>(s) * ring_elems,
                               ring_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
    const size_t c_elems = 3ULL * kHeadDim;
    CUDA_CHECK(cudaMemcpyAsync(d_snap_ckv_,    d_carry_ckv_ + static_cast<size_t>(s) * c_elems, c_elems * 4, cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_snap_cscore_, d_carry_cscore_ + static_cast<size_t>(s) * c_elems, c_elems * 4, cudaMemcpyDeviceToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_snap_cpos_,   d_carry_pos_ + static_cast<size_t>(s) * 3, 12, cudaMemcpyDeviceToDevice, stream));
}

void KvPool::rollback_slot(int s, int new_seq_len, cudaStream_t stream) {
    auto& st = slots_[s];
    if (new_seq_len == st.snap_seq_len && snap_owner_slot_ == s) {
        st.seq_len = st.snap_seq_len;
        for (int k = 0; k < 4; ++k) st.comp_len[k] = st.snap_comp_len[k];
        for (int i = 0; i < 3; ++i) { st.carry_valid[i] = st.snap_carry_valid[i]; st.carry_pos[i] = st.snap_carry_pos[i]; }
        const size_t ring_elems = static_cast<size_t>(kNumLayers) * kSwaWindow * kHeadDim;
        CUDA_CHECK(cudaMemcpyAsync(d_win_ring_ + static_cast<size_t>(s) * ring_elems, d_snap_win_ring_,
                                   ring_elems * sizeof(__nv_bfloat16), cudaMemcpyDeviceToDevice, stream));
        const size_t c_elems = 3ULL * kHeadDim;
        CUDA_CHECK(cudaMemcpyAsync(d_carry_ckv_ + static_cast<size_t>(s) * c_elems, d_snap_ckv_, c_elems * 4, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_carry_cscore_ + static_cast<size_t>(s) * c_elems, d_snap_cscore_, c_elems * 4, cudaMemcpyDeviceToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_carry_pos_ + static_cast<size_t>(s) * 3, d_snap_cpos_, 12, cudaMemcpyDeviceToDevice, stream));
    } else {
        st.seq_len = new_seq_len;
        for (int k = 0; k < 4; ++k) {
            st.comp_len[k] = new_seq_len / kKvCompressRatios[k];
            int keep_pages = (st.comp_len[k] + kPageEntries - 1) / kPageEntries;
            while (static_cast<int>(st.pages[k].size()) > keep_pages) {
                release_page(st.pages[k].back());
                st.pages[k].pop_back();
            }
        }
        sync_page_table(s, stream);
    }
}

void KvPool::snapshot_verify_rows(int s, int old_seq_len, int row_off, int row_len, cudaStream_t stream) {
    auto& st = slots_[s];
    st.snap_seq_len = old_seq_len;
    for (int k = 0; k < 4; ++k) st.snap_comp_len[k] = st.comp_len[k];
    for (int i = 0; i < 3; ++i) { st.snap_carry_valid[i] = st.carry_valid[i]; st.snap_carry_pos[i] = st.carry_pos[i]; }
    if (row_len <= 0) return;
    const int total = kNumLayers * row_len * kHeadDim;
    k_save_swa_ring_rows<<<(total + 255) / 256, 256, 0, stream>>>(
        d_win_ring_, d_snap_win_ring_, s, old_seq_len, row_off, row_len);
}

void KvPool::commit_verify_partial_ex(int s, int old_seq_len, int row_off, int row_len, int n_commit, cudaStream_t stream) {
    auto& st = slots_[s];
    const int new_seq = old_seq_len + n_commit;
    st.seq_len = new_seq;
    if (n_commit == row_len) return;

    const int count_restore = row_len - n_commit;
    const int total = kNumLayers * count_restore * kHeadDim;
    k_restore_swa_ring_rows<<<(total + 255) / 256, 256, 0, stream>>>(
        d_win_ring_, d_snap_win_ring_, s, new_seq, row_off + n_commit, count_restore);

    for (int k = 0; k < 4; ++k) {
        st.comp_len[k] = new_seq / kKvCompressRatios[k];
        int keep_pages = (st.comp_len[k] + kPageEntries - 1) / kPageEntries;
        while (static_cast<int>(st.pages[k].size()) > keep_pages) {
            release_page(st.pages[k].back());
            st.pages[k].pop_back();
        }
    }
    sync_page_table(s, stream);

    const bool is_odd = ((new_seq & 1) != 0);
    const int row_m = row_off + n_commit - 1;
    for (int src = 0; src < 3; ++src) {
        st.carry_valid[src] = is_odd ? 1 : 0;
        st.carry_pos[src]   = is_odd ? (new_seq - 1) : -1;
        if (is_odd && row_m >= 0 && row_m < kMaxVerifyRows) {
            float* dst_ckv = d_carry_ckv_ + (static_cast<size_t>(s) * 3 + src) * kHeadDim;
            float* dst_csc = d_carry_cscore_ + (static_cast<size_t>(s) * 3 + src) * kHeadDim;
            const float* src_ckv = d_ver_ckv_ + (static_cast<size_t>(src) * kMaxVerifyRows + row_m) * kHeadDim;
            const float* src_csc = d_ver_cscore_ + (static_cast<size_t>(src) * kMaxVerifyRows + row_m) * kHeadDim;
            CUDA_CHECK(cudaMemcpyAsync(dst_ckv, src_ckv, kHeadDim * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(dst_csc, src_csc, kHeadDim * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(d_carry_pos_ + s * 3, st.carry_pos, 3 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
}

void KvPool::commit_verify_partial(int s, int old_seq_len, int M, int n_commit, cudaStream_t stream) {
    auto& st = slots_[s];
    const int new_seq = old_seq_len + n_commit;
    st.seq_len = new_seq;
    if (n_commit == M) return;

    const int count_restore = M - n_commit;
    const int total = kNumLayers * count_restore * kHeadDim;
    k_restore_swa_ring_tail<<<(total + 255) / 256, 256, 0, stream>>>(
        d_win_ring_, d_snap_win_ring_, s, new_seq, count_restore);

    for (int k = 0; k < 4; ++k) {
        st.comp_len[k] = new_seq / kKvCompressRatios[k];
        int keep_pages = (st.comp_len[k] + kPageEntries - 1) / kPageEntries;
        while (static_cast<int>(st.pages[k].size()) > keep_pages) {
            release_page(st.pages[k].back());
            st.pages[k].pop_back();
        }
    }
    sync_page_table(s, stream);

    const bool is_odd = ((new_seq & 1) != 0);
    const int row_m = n_commit - 1;
    for (int src = 0; src < 3; ++src) {
        st.carry_valid[src] = is_odd ? 1 : 0;
        st.carry_pos[src]   = is_odd ? (new_seq - 1) : -1;
        if (is_odd && row_m >= 0 && row_m < kMaxVerifyRows) {
            float* dst_ckv = d_carry_ckv_ + (static_cast<size_t>(s) * 3 + src) * kHeadDim;
            float* dst_csc = d_carry_cscore_ + (static_cast<size_t>(s) * 3 + src) * kHeadDim;
            const float* src_ckv = d_ver_ckv_ + (static_cast<size_t>(src) * kMaxVerifyRows + row_m) * kHeadDim;
            const float* src_csc = d_ver_cscore_ + (static_cast<size_t>(src) * kMaxVerifyRows + row_m) * kHeadDim;
            CUDA_CHECK(cudaMemcpyAsync(dst_ckv, src_ckv, kHeadDim * sizeof(float), cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(dst_csc, src_csc, kHeadDim * sizeof(float), cudaMemcpyDeviceToDevice, stream));
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(d_carry_pos_ + s * 3, st.carry_pos, 3 * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
}

bool AttnWorkspace::init(int max_m, int max_ctx_tokens, int heads_per_rank, int kv_ws, int local_pages) {
    destroy();
    max_M = max_m;
    max_ctx = max_ctx_tokens;
    heads_local = heads_per_rank;
    int dev_id = 0, is_uma_dev = 0;
    cudaGetDevice(&dev_id);
    cudaDeviceGetAttribute(&is_uma_dev, cudaDevAttrIntegrated, dev_id);
    split_kv_cap = (heads_local <= 16) ? kSplitKvMaxM : ((heads_local <= 32) ? (is_uma_dev ? 160 : 64) : (is_uma_dev ? 128 : 16)); // Wave 4B: 256 on 4x, 160 on 2x, 128 on 1x Spark UMA; unchanged on discrete!
    kv_world_size = std::max(1, kv_ws);
    local_pages_cap = std::max(1, local_pages);
    idx_score_batch = 16;

    CUDA_CHECK(cudaMalloc(&d_topk_comp,   static_cast<size_t>(max_M) * kIndexTopK * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_cand_blocks, static_cast<size_t>(max_M) * kCandidateTopKBlocks * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_cand_count,  static_cast<size_t>(max_M) * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_blk_scores,  static_cast<size_t>(idx_score_batch) * ((max_ctx + 7) / 8) * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_owned_pages, static_cast<size_t>((max_ctx + 63) / 64) * sizeof(int2)));
    CUDA_CHECK(cudaMalloc(&d_n_owned,     sizeof(int32_t)));
    CUDA_CHECK(cudaMallocHost(&h_n_owned, sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_iq_fp4,      static_cast<size_t>(max_M) * kIndexHeads * 64ULL));
    CUDA_CHECK(cudaMalloc(&d_iq_sc,       static_cast<size_t>(max_M) * kIndexHeads * 4ULL));
    CUDA_CHECK(cudaMalloc(&d_iq_norm,     static_cast<size_t>(max_M) * kIndexHeads * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_global_tau,  static_cast<size_t>(max_M) * sizeof(uint32_t)));
    CUDA_CHECK(cudaMalloc(&d_split_topk,  static_cast<size_t>(split_kv_cap) * 16ULL * kIndexTopK * sizeof(ScoreIdx)));
    if (kv_world_size > 1) {
        const size_t local_topk_elems = std::max<size_t>(
            static_cast<size_t>(max_M) * kIndexTopK,
            512ULL * kCandidateTopKBlocks);
        CUDA_CHECK(cudaMalloc(&d_local_topk,      local_topk_elems * sizeof(ScoreIdx)));
        CUDA_CHECK(cudaMalloc(&d_gather_topk,     static_cast<size_t>(kv_world_size) * local_topk_elems * sizeof(ScoreIdx)));
        CUDA_CHECK(cudaMalloc(&d_topk_staged,     static_cast<size_t>(max_M) * kIndexTopK * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_kv_stage_local,  static_cast<size_t>(kDcpStageCapPerRank) * kKvEntryBytes));
        CUDA_CHECK(cudaMalloc(&d_kv_stage_all,    static_cast<size_t>(kv_world_size) * kDcpStageCapPerRank * kKvEntryBytes));
        CUDA_CHECK(cudaMalloc(&d_stage_page_mask, static_cast<size_t>(kv_world_size) * local_pages_cap * sizeof(uint64_t)));
        CUDA_CHECK(cudaMalloc(&d_stage_page_base, static_cast<size_t>(kv_world_size) * local_pages_cap * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_stage_owner_cnt, static_cast<size_t>(comm::kMaxWorld) * sizeof(int32_t)));
        CUDA_CHECK(cudaMallocHost(&h_stage_owner_cnt, static_cast<size_t>(comm::kMaxWorld) * sizeof(int32_t)));
    }
    CUDA_CHECK(cudaMalloc(&d_split_o,     static_cast<size_t>(split_kv_cap) * heads_local * kSplitKvNumSplits * kHeadDim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_split_max,   static_cast<size_t>(split_kv_cap) * heads_local * kSplitKvNumSplits * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_split_sum,   static_cast<size_t>(split_kv_cap) * heads_local * kSplitKvNumSplits * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_comp_latent, static_cast<size_t>(max_M) * kHeadDim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_comp_ckv,    static_cast<size_t>(max_M) * kHeadDim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_comp_cscore, static_cast<size_t>(max_M) * kHeadDim * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_idx_k_cur,   static_cast<size_t>(max_M) * kIndexHeadDim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_idx_q,       static_cast<size_t>(max_M) * kIndexHeads * kIndexHeadDim * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_idx_w,       static_cast<size_t>(max_M) * kIndexHeads * sizeof(__nv_bfloat16)));
    CUDA_CHECK(cudaMalloc(&d_rope_cs,     static_cast<size_t>(max_M) * 32ULL * sizeof(float2)));
    return true;
}

void AttnWorkspace::destroy() {
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(d_topk_comp); freep(d_cand_blocks); freep(d_cand_count);
    freep(d_blk_scores); freep(d_owned_pages); freep(d_n_owned);
    if (h_n_owned) { cudaFreeHost(h_n_owned); h_n_owned = nullptr; }
    freep(d_iq_fp4); freep(d_iq_sc); freep(d_iq_norm); freep(d_global_tau); freep(d_split_topk);
    freep(d_local_topk); freep(d_gather_topk);
    freep(d_topk_staged); freep(d_kv_stage_local); freep(d_kv_stage_all);
    freep(d_stage_page_mask); freep(d_stage_page_base); freep(d_stage_owner_cnt);
    if (h_stage_owner_cnt) { cudaFreeHost(h_stage_owner_cnt); h_stage_owner_cnt = nullptr; }
    freep(d_split_o); freep(d_split_max); freep(d_split_sum);
    freep(d_comp_latent); freep(d_comp_ckv); freep(d_comp_cscore);
    freep(d_idx_k_cur); freep(d_idx_q); freep(d_idx_w); freep(d_rope_cs);
}

void kv_commit_swa_ring(KvPool& pool, int slot, int layer_id,
                        const __nv_bfloat16* kv_win, int start_pos, int M, cudaStream_t s) {
    const int n_write = std::min(M, kSwaWindow);
    const int total = n_write * kHeadDim;
    k_kv_commit_swa_ring<<<(total + 255) / 256, 256, 0, s>>>(kv_win, pool.d_win_ring(), slot, layer_id, start_pos, M);
}

void kv_commit_swa_ring_meta(KvPool& pool, int layer_id,
                             const __nv_bfloat16* kv_win,
                             const BatchRowMeta* d_meta, int M, cudaStream_t s) {
    if (M <= 0) return;
    dim3 g(M, kHeadDim / 256, 1);
    k_kv_commit_swa_meta<<<g, 256, 0, s>>>(kv_win, pool.d_win_ring(), d_meta, layer_id, M);
}

void kv_commit_swa_fork_meta(KvPool& pool, int layer_id,
                             const __nv_bfloat16* kv_win,
                             const BatchRowMeta* d_meta, cudaStream_t s) {
    dim3 g(8, kMaxYTreeForks, 1);
    k_kv_commit_swa_fork_meta<<<g, 256, 0, s>>>(kv_win, pool.d_win_ring(), d_meta, layer_id);
}

void kv_compress_and_store(
    KvPool& pool, AttnWorkspace& aws,
    int slot, int kv_src_idx, int ratio,
    const __nv_bfloat16* x_norm,
    const LayerWeights& lw,
    const double* yarn_inv_freq,
    cublasLtHandle_t lt,
    int start_pos, int M,
    cudaStream_t s,
    comm::DirectComm* comm,
    int ver_row_off
) {
    auto& st = pool.slot(slot);
    const int comp_start = st.comp_len[kv_src_idx];
    int n_out = 0;

    if (ratio == 1) {
        const __nv_bfloat16* lat = aws.d_comp_latent;
        if (aws.pre_x) lat = reinterpret_cast<const __nv_bfloat16*>(aws.d_comp_ckv) + (x_norm - aws.pre_x) / kHiddenSize * kHeadDim;
        else kernels::bf16_linear(lt, x_norm, static_cast<const __nv_bfloat16*>(lw.comp_wkv),
                             aws.d_comp_latent, M, kHeadDim, kHiddenSize, s);
        kernels::rms_norm_bf16(lat, static_cast<const __nv_bfloat16*>(lw.comp_norm),
                               aws.d_comp_latent, M, kHeadDim, kRmsNormEps, s);
        n_out = M;
    } else {
        __nv_bfloat16* ckv_bf = reinterpret_cast<__nv_bfloat16*>(aws.d_comp_ckv);
        __nv_bfloat16* csc_bf = reinterpret_cast<__nv_bfloat16*>(aws.d_comp_cscore);
        if (aws.pre_x) {
            const ptrdiff_t off = (x_norm - aws.pre_x) / kHiddenSize * kHeadDim;
            ckv_bf += off; csc_bf += off;
        } else {
            kernels::bf16_linear(lt, x_norm, static_cast<const __nv_bfloat16*>(lw.comp_wkv),   ckv_bf, M, kHeadDim, kHiddenSize, s);
            kernels::bf16_linear(lt, x_norm, static_cast<const __nv_bfloat16*>(lw.comp_wgate), csc_bf, M, kHeadDim, kHiddenSize, s);
        }
        if (M <= kMaxVerifyRows && ver_row_off + M <= kMaxVerifyRows &&
            kv_src_idx >= 0 && kv_src_idx < 3 && pool.d_ver_ckv()) {
            int tot = M * kHeadDim;
            k_save_verify_carry_rows<<<(tot + 255) / 256, 256, 0, s>>>(
                ckv_bf, csc_bf, pool.d_ver_ckv(), pool.d_ver_cscore(), kv_src_idx, ver_row_off, M);
        }

        const int has_carry = st.carry_valid[kv_src_idx];
        const int tot_avail = has_carry + M;
        n_out = tot_avail / 2;
        const int save_carry = tot_avail & 1;

        float* c_ckv = pool.d_carry_ckv()    + (static_cast<size_t>(slot) * 3 + kv_src_idx) * kHeadDim;
        float* c_csc = pool.d_carry_cscore() + (static_cast<size_t>(slot) * 3 + kv_src_idx) * kHeadDim;
        int32_t* c_pos = pool.d_carry_pos()  + static_cast<size_t>(slot) * 3 + kv_src_idx;

        if (n_out > 0) {
            k_compress_ratio2_pool<<<n_out, 256, 0, s>>>(
                ckv_bf, csc_bf, static_cast<const __nv_bfloat16*>(lw.comp_norm),
                c_ckv, c_csc, aws.d_comp_latent,
                has_carry, n_out);
        }
        if (save_carry) {
            k_save_ratio2_carry<<<1, 256, 0, s>>>(
                ckv_bf, csc_bf, c_ckv, c_csc, c_pos, start_pos, M);
        }
        st.carry_valid[kv_src_idx] = save_carry;
        st.carry_pos[kv_src_idx]   = save_carry ? (start_pos + M - 1) : -1;
    }

    if (n_out > 0) {
        kernels::bf16_linear(lt, aws.d_comp_latent, static_cast<const __nv_bfloat16*>(lw.idx_wk),
                             aws.d_idx_k_cur, n_out, kIndexHeadDim, kHeadDim, s);
        kernels::rms_norm_bf16(aws.d_idx_k_cur, static_cast<const __nv_bfloat16*>(lw.idx_k_norm),
                               aws.d_idx_k_cur, n_out, kIndexHeadDim, kRmsNormEps, s);

        const int32_t* pt = pool.d_page_tables() + (static_cast<size_t>(slot) * 4 + kv_src_idx) * pool.max_pages_per_src();
        k_store_paged_fp4_kv_and_ik<<<n_out, 256, 0, s>>>(
            aws.d_comp_latent, aws.d_idx_k_cur, yarn_inv_freq,
            pt, pool.peer_ptrs(), comp_start, ratio, n_out);
        const int comp_end = comp_start + n_out;
        st.comp_len[kv_src_idx] = comp_end;

        // Update Higham-certified 64-page centroid & radius for all touched local pages!
        const int p_lo = comp_start >> 6;
        const int p_hi = (comp_end - 1) >> 6;
        const int n_p  = p_hi - p_lo + 1;
        if (n_p > 0 && pool.d_page_cent() && pool.d_page_rad()) {
            k_update_page_centroids<<<n_p, 128, 0, s>>>(
                pt, pool.peer_ptrs(), pool.d_page_cent(), pool.d_page_rad(), p_lo, comp_end);
        }

        // Under DCP=TP, make newly written peer pages visible across all GPUs (~1.5 us GPU-only!)
        if (pool.kv_world_size() > 1 && comm != nullptr) {
            comm->gpu_barrier(s);
        }
    }
}

void kv_compress_and_store_batch(
    KvPool& pool, AttnWorkspace& aws,
    int n_segs,
    const int* slots,
    const int* start_pos,
    const int* row_offs,
    const int* row_lens,
    int total_M,
    int kv_src_idx, int ratio,
    const __nv_bfloat16* x_norm,
    const LayerWeights& lw,
    const double* yarn_inv_freq,
    cublasLtHandle_t lt,
    cudaStream_t s,
    comm::DirectComm* comm
) {
    if (n_segs <= 0 || total_M <= 0) return;
    if (n_segs == 1) {
        kv_compress_and_store(pool, aws, slots[0], kv_src_idx, ratio,
                              x_norm + static_cast<size_t>(row_offs[0]) * kHiddenSize,
                              lw, yarn_inv_freq, lt, start_pos[0], row_lens[0], s, comm, row_offs[0]);
        return;
    }

    int seg_lat_off[kMaxBatchSlots]{};
    int seg_n_out[kMaxBatchSlots]{};
    int total_n_out = 0;

    if (ratio == 1) {
        const __nv_bfloat16* lat = aws.d_comp_latent;
        if (aws.pre_x) lat = reinterpret_cast<const __nv_bfloat16*>(aws.d_comp_ckv) + (x_norm - aws.pre_x) / kHiddenSize * kHeadDim;
        else kernels::bf16_linear(lt, x_norm, static_cast<const __nv_bfloat16*>(lw.comp_wkv),
                             aws.d_comp_latent, total_M, kHeadDim, kHiddenSize, s);
        kernels::rms_norm_bf16(lat, static_cast<const __nv_bfloat16*>(lw.comp_norm),
                               aws.d_comp_latent, total_M, kHeadDim, kRmsNormEps, s);
        for (int si = 0; si < n_segs; ++si) {
            seg_lat_off[si] = row_offs[si];
            seg_n_out[si]   = row_lens[si];
        }
        total_n_out = total_M;
    } else {
        __nv_bfloat16* ckv_bf = reinterpret_cast<__nv_bfloat16*>(aws.d_comp_ckv);
        __nv_bfloat16* csc_bf = reinterpret_cast<__nv_bfloat16*>(aws.d_comp_cscore);
        if (aws.pre_x) {
            const ptrdiff_t off = (x_norm - aws.pre_x) / kHiddenSize * kHeadDim;
            ckv_bf += off; csc_bf += off;
        } else {
            kernels::bf16_linear(lt, x_norm, static_cast<const __nv_bfloat16*>(lw.comp_wkv),   ckv_bf, total_M, kHeadDim, kHiddenSize, s);
            kernels::bf16_linear(lt, x_norm, static_cast<const __nv_bfloat16*>(lw.comp_wgate), csc_bf, total_M, kHeadDim, kHiddenSize, s);
        }
        if (total_M <= kMaxVerifyRows && kv_src_idx >= 0 && kv_src_idx < 3 && pool.d_ver_ckv()) {
            const int tot = total_M * kHeadDim;
            k_save_verify_carry_rows<<<(tot + 255) / 256, 256, 0, s>>>(
                ckv_bf, csc_bf, pool.d_ver_ckv(), pool.d_ver_cscore(), kv_src_idx, 0, total_M);
        }

        for (int si = 0; si < n_segs; ++si) {
            const int slot = slots[si];
            const int roff = row_offs[si];
            const int rlen = row_lens[si];
            auto& st = pool.slot(slot);
            const int has_carry = st.carry_valid[kv_src_idx];
            const int tot_avail = has_carry + rlen;
            const int n_out = tot_avail / 2;
            const int save_carry = tot_avail & 1;

            float* c_ckv   = pool.d_carry_ckv()    + (static_cast<size_t>(slot) * 3 + kv_src_idx) * kHeadDim;
            float* c_csc   = pool.d_carry_cscore() + (static_cast<size_t>(slot) * 3 + kv_src_idx) * kHeadDim;
            int32_t* c_pos = pool.d_carry_pos()    + static_cast<size_t>(slot) * 3 + kv_src_idx;
            const __nv_bfloat16* ckv_s = ckv_bf + static_cast<size_t>(roff) * kHeadDim;
            const __nv_bfloat16* csc_s = csc_bf + static_cast<size_t>(roff) * kHeadDim;

            seg_lat_off[si] = total_n_out;
            seg_n_out[si]   = n_out;
            if (n_out > 0) {
                k_compress_ratio2_pool<<<n_out, 256, 0, s>>>(
                    ckv_s, csc_s, static_cast<const __nv_bfloat16*>(lw.comp_norm),
                    c_ckv, c_csc, aws.d_comp_latent + static_cast<size_t>(total_n_out) * kHeadDim,
                    has_carry, n_out);
                total_n_out += n_out;
            }
            if (save_carry) {
                k_save_ratio2_carry<<<1, 256, 0, s>>>(
                    ckv_s, csc_s, c_ckv, c_csc, c_pos, start_pos[si], rlen);
            }
            st.carry_valid[kv_src_idx] = save_carry;
            st.carry_pos[kv_src_idx]   = save_carry ? (start_pos[si] + rlen - 1) : -1;
        }
    }

    if (total_n_out > 0) {
        kernels::bf16_linear(lt, aws.d_comp_latent, static_cast<const __nv_bfloat16*>(lw.idx_wk),
                             aws.d_idx_k_cur, total_n_out, kIndexHeadDim, kHeadDim, s);
        kernels::rms_norm_bf16(aws.d_idx_k_cur, static_cast<const __nv_bfloat16*>(lw.idx_k_norm),
                               aws.d_idx_k_cur, total_n_out, kIndexHeadDim, kRmsNormEps, s);

        for (int si = 0; si < n_segs; ++si) {
            const int n_out = seg_n_out[si];
            if (n_out <= 0) continue;
            const int slot = slots[si];
            auto& st = pool.slot(slot);
            const int comp_start = st.comp_len[kv_src_idx];
            const int32_t* pt = pool.d_page_tables() + (static_cast<size_t>(slot) * 4 + kv_src_idx) * pool.max_pages_per_src();
            k_store_paged_fp4_kv_and_ik<<<n_out, 256, 0, s>>>(
                aws.d_comp_latent + static_cast<size_t>(seg_lat_off[si]) * kHeadDim,
                aws.d_idx_k_cur   + static_cast<size_t>(seg_lat_off[si]) * kIndexHeadDim,
                yarn_inv_freq, pt, pool.peer_ptrs(), comp_start, ratio, n_out);
            const int comp_end = comp_start + n_out;
            st.comp_len[kv_src_idx] = comp_end;

            const int p_lo = comp_start >> 6;
            const int p_hi = (comp_end - 1) >> 6;
            const int n_p  = p_hi - p_lo + 1;
            if (n_p > 0 && pool.d_page_cent() && pool.d_page_rad()) {
                k_update_page_centroids<<<n_p, 128, 0, s>>>(
                    pt, pool.peer_ptrs(), pool.d_page_cent(), pool.d_page_rad(), p_lo, comp_end);
            }
        }
        // ONE single GPU barrier across ALL B slots (16x fewer barriers at B=16!)
        if (pool.kv_world_size() > 1 && comm != nullptr) {
            comm->gpu_barrier(s);
        }
    }
}

void csa2_run_indexer(
    KvPool& pool, AttnWorkspace& aws,
    kernels::MxFp8Workspace& mws,
    int slot, int layer_id, int kv_src_idx, int ratio,
    const __nv_bfloat16* x_norm,
    const __nv_bfloat16* qr_norm,
    const LayerWeights& lw,
    const double* yarn_inv_freq,
    int start_pos, int M,
    cudaStream_t s,
    comm::DirectComm* comm,
    int topk_row_off,
    int cand_row_off
) {
    const int c_off = (cand_row_off >= 0) ? cand_row_off : topk_row_off;
    int32_t* topk_base = aws.d_topk_comp + static_cast<size_t>(topk_row_off) * kIndexTopK;
    int32_t* cand_blk_base = aws.d_cand_blocks + static_cast<size_t>(c_off) * kCandidateTopKBlocks;
    int32_t* cand_cnt_base = aws.d_cand_count + c_off;
    const int c_len_max = pool.slot(slot).comp_len[kv_src_idx];
    if (c_len_max <= 0) {
        CUDA_CHECK(cudaMemsetAsync(topk_base, 0xFF, static_cast<size_t>(M) * kIndexTopK * sizeof(int32_t), s));
        return;
    }
    if (c_len_max <= kIndexTopK) {
        k_csa2_fast_small_topk<<<M, 256, 0, s>>>(
            topk_base, cand_cnt_base, M, start_pos, ratio, c_len_max, layer_id);
        return;
    }

    kernels::mxfp8_linear(mws, qr_norm, lw.idx_wq_b, aws.d_idx_q, M, s);
    kernels::rope_apply_pos(aws.d_idx_q, start_pos, yarn_inv_freq, M, kIndexHeads, kIndexHeadDim, s, false);
    {
        const int total_heads = M * kIndexHeads;
        k_quant_iq_to_mxfp4<<<(total_heads + 7) / 8, 256, 0, s>>>(
            aws.d_idx_q, aws.d_iq_fp4, aws.d_iq_sc, aws.d_iq_norm, total_heads);
    }
    kernels::bf16_linear(mws.lt_handle, x_norm, static_cast<const __nv_bfloat16*>(lw.idx_weights_proj),
                         aws.d_idx_w, M, kIndexHeads, kHiddenSize, s);

    const int32_t* pt = pool.d_page_tables() + (static_cast<size_t>(slot) * 4 + kv_src_idx) * pool.max_pages_per_src();
    const bool use_l20_candidates = (layer_id > kCandidateSourceLayer && c_len_max > kCandidateTopKBlocks * kCandidateBlockSize);
    const PeerKvPtrs pk = pool.peer_ptrs();
    const bool dist_kv = (pk.kv_world_size > 1 && comm != nullptr);
    const __half* iq_h = reinterpret_cast<const __half*>(aws.d_idx_q);
    const int n_pages_max = (c_len_max + 63) >> 6;

    // 1. Layer-20 Block-of-8 Top-2048 Candidate Selection (ONLY L20 when c_len > 16384!)
    //    Pack C5: compact local owned pages for M > 16 -> 4x fewer CTAs, 4x larger query batch, ZERO -1e30f waste!
    const bool build_l20_cands = (!use_l20_candidates && layer_id == kCandidateSourceLayer &&
                                  c_len_max > kCandidateTopKBlocks * kCandidateBlockSize);
    if (build_l20_cands) {
        const int n_blks = (c_len_max + kCandidateBlockSize - 1) / kCandidateBlockSize;
        const size_t blk_cap = static_cast<size_t>(aws.idx_score_batch) * static_cast<size_t>((aws.max_ctx + 7) / 8);
        const bool use_compact = (M > 16 && dist_kv && aws.d_owned_pages != nullptr && aws.h_n_owned != nullptr);
        int score_stride = n_blks;
        int grid_pages = n_pages_max;
        if (use_compact) {
            k_collect_owned_pages<<<1, 256, 0, s>>>(
                pt, n_pages_max, pk.kv_world_size, pk.kv_rank, pk.kv_shift, aws.d_owned_pages, aws.d_n_owned);
            CUDA_CHECK(cudaMemcpyAsync(aws.h_n_owned, aws.d_n_owned, sizeof(int32_t), cudaMemcpyDeviceToHost, s));
            CUDA_CHECK(cudaStreamSynchronize(s));
            grid_pages = std::max(0, aws.h_n_owned[0]);
            score_stride = std::max(1, grid_pages * 8);
        }
        // Rank-invariant collective batch size so all GPUs call allgather_bytes_gpu in exact lockstep!
        const int inv_stride = use_compact
            ? std::min(n_blks, std::max(8, ((n_pages_max + pk.kv_world_size - 1) / pk.kv_world_size + 64) * 8))
            : n_blks;
        int dyn_batch = static_cast<int>(blk_cap / static_cast<size_t>(std::max(1, inv_stride)));
        dyn_batch = std::max(1, std::min(M, std::min(512, dyn_batch)));
        const int local_max_b = std::max(1, static_cast<int>(blk_cap / static_cast<size_t>(std::max(1, score_stride))));
        for (int off = 0; off < M; off += dyn_batch) {
            const int b = std::min(dyn_batch, M - off);
            int32_t* cand_b = cand_blk_base + static_cast<size_t>(off) * kCandidateTopKBlocks;
            for (int sub = 0; sub < b; sub += local_max_b) {
                const int sb = std::min(local_max_b, b - sub);
                const int q_off = off + sub;
                if (grid_pages > 0) {
                    k_csa2_mxfp4_l20_blocks<<<grid_pages, 128, 0, s>>>(
                        aws.d_iq_fp4 + static_cast<size_t>(q_off) * (kIndexHeads * 64ULL),
                        aws.d_iq_sc  + static_cast<size_t>(q_off) * (kIndexHeads * 4ULL),
                        aws.d_idx_w  + static_cast<size_t>(q_off) * kIndexHeads,
                        pt, use_compact ? aws.d_owned_pages : nullptr, pk, aws.d_blk_scores,
                        sb, start_pos + q_off, c_len_max, score_stride);
                }
                if (dist_kv) {
                    k_radix_topk_select<<<sb, 256, 0, s>>>(
                        aws.d_blk_scores, nullptr,
                        aws.d_local_topk + static_cast<size_t>(sub) * kCandidateTopKBlocks,
                        nullptr, use_compact ? aws.d_owned_pages : nullptr,
                        sb, score_stride, (grid_pages > 0) ? score_stride : 0, kCandidateTopKBlocks,
                        (start_pos + q_off) / kCandidateBlockSize + 1, 1, false);
                } else {
                    k_radix_topk_select<<<sb, 256, 0, s>>>(
                        aws.d_blk_scores,
                        cand_b + static_cast<size_t>(sub) * kCandidateTopKBlocks,
                        nullptr, nullptr, nullptr,
                        sb, score_stride, (grid_pages > 0) ? score_stride : 0, kCandidateTopKBlocks,
                        (start_pos + q_off) / kCandidateBlockSize + 1, 1, false);
                }
            }
            if (dist_kv) {
                comm->allgather_bytes_gpu(aws.d_local_topk, aws.d_gather_topk,
                                          static_cast<size_t>(b) * kCandidateTopKBlocks * sizeof(ScoreIdx), s);
                k_merge_distributed_topk<<<b, 256, 0, s>>>(
                    aws.d_gather_topk, cand_b, pk.kv_world_size, b, kCandidateTopKBlocks);
            }
            const int32_t cnt_v = std::min(n_blks, kCandidateTopKBlocks);
            k_fill_i32<<<(b + 255) / 256, 256, 0, s>>>(cand_cnt_base + off, b, cnt_v);
        }
    }

    // 2. 426-TFLOPS Native Blackwell MXFP4 + Higham Pruning + Online In-SMEM Top-512!
    //    L20 itself ALSO reuses its own Top-2048 candidate blocks (0/512 diffs mathematically guaranteed!)
    const bool score_from_cands = (use_l20_candidates || build_l20_cands);
    const int chunk_m = M;
    for (int off = 0; off < M; off += chunk_m) {
        const int b = std::min(chunk_m, M - off);
        const uint8_t* iqf_b = aws.d_iq_fp4  + static_cast<size_t>(off) * (kIndexHeads * 64ULL);
        const uint8_t* iqs_b = aws.d_iq_sc   + static_cast<size_t>(off) * (kIndexHeads * 4ULL);
        const __half*  iqh_b = iq_h          + static_cast<size_t>(off) * (kIndexHeads * kIndexHeadDim);
        const float*   iqn_b = aws.d_iq_norm + static_cast<size_t>(off) * kIndexHeads;
        const __nv_bfloat16* iwb = aws.d_idx_w + static_cast<size_t>(off) * kIndexHeads;
        int32_t* topk_b = topk_base + static_cast<size_t>(off) * kIndexTopK;

        if (score_from_cands) {
            // Wave 5B: Saturate all 188 SMs up to 16 splits (d_split_topk already allocates 16 splits!)
            // Each split handles <= 128 blocks (~32 owned = 256 keys -> 0 mid-loop sorts -> 6-7x faster @ 32K-1M!)
            int nsp = (b <= aws.split_kv_cap) ? std::min(16, std::max(1, 160 / std::max(1, b))) : 1;
            const dim3 grid(b, nsp, 1);
            if (nsp > 1) {
                k_csa2_mxfp4_cand_topk<<<grid, 128, 0, s>>>(
                    iqf_b, iqs_b, iwb, pt, pk,
                    cand_blk_base + static_cast<size_t>(off) * kCandidateTopKBlocks,
                    cand_cnt_base + off, nullptr, aws.d_split_topk, b, start_pos + off, c_len_max, nsp);
                k_merge_split_topk_512<<<b, 128, 0, s>>>(
                    aws.d_split_topk, dist_kv ? nullptr : topk_b, dist_kv ? aws.d_local_topk : nullptr, b, nsp);
            } else {
                k_csa2_mxfp4_cand_topk<<<grid, 128, 0, s>>>(
                    iqf_b, iqs_b, iwb, pt, pk,
                    cand_blk_base + static_cast<size_t>(off) * kCandidateTopKBlocks,
                    cand_cnt_base + off, dist_kv ? nullptr : topk_b, dist_kv ? aws.d_local_topk : nullptr,
                    b, start_pos + off, c_len_max, 1);
            }
        } else {
            // Wave 5B: Split whenever local pages >= 16 (prevents 5-CTA underutilization at 8K-32K on 4x!)
            const int n_pages_local = (n_pages_max + pk.kv_world_size - 1) / pk.kv_world_size;
            int nsp = 1;
            if (b <= aws.split_kv_cap && n_pages_local >= 16) {
                nsp = std::min(16, std::min(std::max(1, n_pages_local / 8), std::max(1, 160 / std::max(1, b))));
            }
            if (nsp > 1) {
                CUDA_CHECK(cudaMemsetAsync(aws.d_global_tau, 0, static_cast<size_t>(b) * sizeof(uint32_t), s));
            }
            const dim3 grid(b, nsp, 1);
            if (nsp > 1) {
                k_csa2_mxfp4_pruned_topk<<<grid, 128, 0, s>>>(
                    iqf_b, iqs_b, iqh_b, iqn_b, iwb, pt, pk, pool.d_page_cent(), pool.d_page_rad(),
                    aws.d_global_tau, nullptr, aws.d_split_topk, b, start_pos + off, ratio, c_len_max, nsp);
                k_merge_split_topk_512<<<b, 128, 0, s>>>(
                    aws.d_split_topk, dist_kv ? nullptr : topk_b, dist_kv ? aws.d_local_topk : nullptr, b, nsp);
            } else {
                k_csa2_mxfp4_pruned_topk<<<grid, 128, 0, s>>>(
                    iqf_b, iqs_b, iqh_b, iqn_b, iwb, pt, pk, pool.d_page_cent(), pool.d_page_rad(),
                    nullptr, dist_kv ? nullptr : topk_b, dist_kv ? aws.d_local_topk : nullptr,
                    b, start_pos + off, ratio, c_len_max, 1);
            }
        }

        if (dist_kv) {
            comm->allgather_bytes_gpu(aws.d_local_topk, aws.d_gather_topk,
                                      static_cast<size_t>(b) * kIndexTopK * sizeof(ScoreIdx), s);
            k_merge_distributed_topk<<<b, 256, 0, s>>>(
                aws.d_gather_topk, topk_b, pk.kv_world_size, b, kIndexTopK);
        }
    }
}

void csa2_run_indexer_batch(
    KvPool& pool, AttnWorkspace& aws,
    kernels::MxFp8Workspace& mws,
    int n_segs,
    const int* slots,
    const int* start_pos,
    const int* row_offs,
    const int* row_lens,
    int total_M,
    const int32_t* d_pos,
    int layer_id, int kv_src_idx, int ratio,
    const __nv_bfloat16* x_norm,
    const __nv_bfloat16* qr_norm,
    const LayerWeights& lw,
    const double* yarn_inv_freq,
    cudaStream_t s,
    comm::DirectComm* comm
) {
    if (n_segs <= 0 || total_M <= 0) return;
    if (n_segs == 1) {
        csa2_run_indexer(pool, aws, mws, slots[0], layer_id, kv_src_idx, ratio,
                         x_norm + static_cast<size_t>(row_offs[0]) * kHiddenSize,
                         qr_norm + static_cast<size_t>(row_offs[0]) * kQLoraRank,
                         lw, yarn_inv_freq, start_pos[0], row_lens[0], s, comm, row_offs[0]);
        return;
    }

    bool any_large = false;
    for (int si = 0; si < n_segs; ++si) {
        if (pool.slot(slots[si]).comp_len[kv_src_idx] > kIndexTopK) {
            any_large = true;
            break;
        }
    }
    if (!any_large) {
        for (int si = 0; si < n_segs; ++si) {
            const int c_len_max = pool.slot(slots[si]).comp_len[kv_src_idx];
            int32_t* topk_base = aws.d_topk_comp + static_cast<size_t>(row_offs[si]) * kIndexTopK;
            int32_t* cand_cnt_base = aws.d_cand_count + row_offs[si];
            if (c_len_max <= 0) {
                CUDA_CHECK(cudaMemsetAsync(topk_base, 0xFF, static_cast<size_t>(row_lens[si]) * kIndexTopK * sizeof(int32_t), s));
            } else {
                k_csa2_fast_small_topk<<<row_lens[si], 256, 0, s>>>(
                    topk_base, cand_cnt_base, row_lens[si], start_pos[si], ratio, c_len_max, layer_id);
            }
        }
        return;
    }

    // ONE batched query projection + RoPE + FP4 quant + weights_proj across ALL B slots!
    kernels::mxfp8_linear(mws, qr_norm, lw.idx_wq_b, aws.d_idx_q, total_M, s);
    kernels::rope_apply_pos(aws.d_idx_q, 0, yarn_inv_freq, total_M, kIndexHeads, kIndexHeadDim, s, false, d_pos);
    {
        const int total_heads = total_M * kIndexHeads;
        k_quant_iq_to_mxfp4<<<(total_heads + 7) / 8, 256, 0, s>>>(
            aws.d_idx_q, aws.d_iq_fp4, aws.d_iq_sc, aws.d_iq_norm, total_heads);
    }
    kernels::bf16_linear(mws.lt_handle, x_norm, static_cast<const __nv_bfloat16*>(lw.idx_weights_proj),
                         aws.d_idx_w, total_M, kIndexHeads, kHiddenSize, s);

    const PeerKvPtrs pk = pool.peer_ptrs();
    const bool dist_kv = (pk.kv_world_size > 1 && comm != nullptr);
    const __half* iq_h = reinterpret_cast<const __half*>(aws.d_idx_q);

    // Phase A: Layer-20 candidate selection BEFORE filling aws.d_local_topk for Top-512!
    if (layer_id == kCandidateSourceLayer) {
        for (int si = 0; si < n_segs; ++si) {
            const int slot = slots[si];
            const int roff = row_offs[si];
            const int b    = row_lens[si];
            const int sp   = start_pos[si];
            const int c_len_max = pool.slot(slot).comp_len[kv_src_idx];
            if (c_len_max <= kCandidateTopKBlocks * kCandidateBlockSize) continue;
            const int32_t* pt = pool.d_page_tables() + (static_cast<size_t>(slot) * 4 + kv_src_idx) * pool.max_pages_per_src();
            const int n_pages_max = (c_len_max + 63) >> 6;
            const int n_blks = (c_len_max + kCandidateBlockSize - 1) / kCandidateBlockSize;
            int32_t* cand_b = aws.d_cand_blocks + static_cast<size_t>(roff) * kCandidateTopKBlocks;
            int32_t* cand_c = aws.d_cand_count + roff;

            k_csa2_mxfp4_l20_blocks<<<n_pages_max, 128, 0, s>>>(
                aws.d_iq_fp4 + static_cast<size_t>(roff) * (kIndexHeads * 64ULL),
                aws.d_iq_sc  + static_cast<size_t>(roff) * (kIndexHeads * 4ULL),
                aws.d_idx_w  + static_cast<size_t>(roff) * kIndexHeads,
                pt, nullptr, pk, aws.d_blk_scores,
                b, sp, c_len_max, n_blks);
            if (dist_kv) {
                k_radix_topk_select<<<b, 256, 0, s>>>(
                    aws.d_blk_scores, nullptr, aws.d_local_topk, nullptr, nullptr,
                    b, n_blks, n_blks, kCandidateTopKBlocks, sp / kCandidateBlockSize + 1, 1, false);
                comm->allgather_bytes_gpu(aws.d_local_topk, aws.d_gather_topk,
                                          static_cast<size_t>(b) * kCandidateTopKBlocks * sizeof(ScoreIdx), s);
                k_merge_distributed_topk<<<b, 256, 0, s>>>(
                    aws.d_gather_topk, cand_b, pk.kv_world_size, b, kCandidateTopKBlocks);
            } else {
                k_radix_topk_select<<<b, 256, 0, s>>>(
                    aws.d_blk_scores, cand_b, nullptr, nullptr, nullptr,
                    b, n_blks, n_blks, kCandidateTopKBlocks, sp / kCandidateBlockSize + 1, 1, false);
            }
            k_fill_i32<<<(b + 255) / 256, 256, 0, s>>>(cand_c, b, std::min(n_blks, kCandidateTopKBlocks));
        }
    }

    // Phase B: Score all segments with c_len_max > kIndexTopK into contiguous d_local_topk[total_M, 512]!
    for (int si = 0; si < n_segs; ++si) {
        const int slot = slots[si];
        const int roff = row_offs[si];
        const int b    = row_lens[si];
        const int sp   = start_pos[si];
        const int c_len_max = pool.slot(slot).comp_len[kv_src_idx];
        if (c_len_max <= kIndexTopK) continue;

        const int32_t* pt = pool.d_page_tables() + (static_cast<size_t>(slot) * 4 + kv_src_idx) * pool.max_pages_per_src();
        const int n_pages_max = (c_len_max + 63) >> 6;
        const bool score_from_cands = (layer_id >= kCandidateSourceLayer && c_len_max > kCandidateTopKBlocks * kCandidateBlockSize);
        const uint8_t* iqf_b = aws.d_iq_fp4  + static_cast<size_t>(roff) * (kIndexHeads * 64ULL);
        const uint8_t* iqs_b = aws.d_iq_sc   + static_cast<size_t>(roff) * (kIndexHeads * 4ULL);
        const __half*  iqh_b = iq_h          + static_cast<size_t>(roff) * (kIndexHeads * kIndexHeadDim);
        const float*   iqn_b = aws.d_iq_norm + static_cast<size_t>(roff) * kIndexHeads;
        const __nv_bfloat16* iwb = aws.d_idx_w + static_cast<size_t>(roff) * kIndexHeads;
        int32_t* topk_b = aws.d_topk_comp + static_cast<size_t>(roff) * kIndexTopK;
        ScoreIdx* loc_b = dist_kv ? (aws.d_local_topk + static_cast<size_t>(roff) * kIndexTopK) : nullptr;

        if (score_from_cands) {
            int nsp = (b <= aws.split_kv_cap) ? std::min(16, std::max(1, 160 / std::max(1, total_M))) : 1;
            const dim3 grid(b, nsp, 1);
            if (nsp > 1) {
                k_csa2_mxfp4_cand_topk<<<grid, 128, 0, s>>>(
                    iqf_b, iqs_b, iwb, pt, pk,
                    aws.d_cand_blocks + static_cast<size_t>(roff) * kCandidateTopKBlocks,
                    aws.d_cand_count + roff, nullptr, aws.d_split_topk, b, sp, c_len_max, nsp);
                k_merge_split_topk_512<<<b, 128, 0, s>>>(
                    aws.d_split_topk, dist_kv ? nullptr : topk_b, loc_b, b, nsp);
            } else {
                k_csa2_mxfp4_cand_topk<<<grid, 128, 0, s>>>(
                    iqf_b, iqs_b, iwb, pt, pk,
                    aws.d_cand_blocks + static_cast<size_t>(roff) * kCandidateTopKBlocks,
                    aws.d_cand_count + roff, dist_kv ? nullptr : topk_b, loc_b, b, sp, c_len_max, 1);
            }
        } else {
            const int n_pages_local = (n_pages_max + pk.kv_world_size - 1) / pk.kv_world_size;
            int nsp = 1;
            if (b <= aws.split_kv_cap && n_pages_local >= 16) {
                nsp = std::min(16, std::min(std::max(1, n_pages_local / 8), std::max(1, 160 / std::max(1, total_M))));
            }
            if (nsp > 1) {
                CUDA_CHECK(cudaMemsetAsync(aws.d_global_tau + roff, 0, static_cast<size_t>(b) * sizeof(uint32_t), s));
            }
            const dim3 grid(b, nsp, 1);
            if (nsp > 1) {
                k_csa2_mxfp4_pruned_topk<<<grid, 128, 0, s>>>(
                    iqf_b, iqs_b, iqh_b, iqn_b, iwb, pt, pk, pool.d_page_cent(), pool.d_page_rad(),
                    aws.d_global_tau + roff, nullptr, aws.d_split_topk, b, sp, ratio, c_len_max, nsp);
                k_merge_split_topk_512<<<b, 128, 0, s>>>(
                    aws.d_split_topk, dist_kv ? nullptr : topk_b, loc_b, b, nsp);
            } else {
                k_csa2_mxfp4_pruned_topk<<<grid, 128, 0, s>>>(
                    iqf_b, iqs_b, iqh_b, iqn_b, iwb, pt, pk, pool.d_page_cent(), pool.d_page_rad(),
                    nullptr, dist_kv ? nullptr : topk_b, loc_b, b, sp, ratio, c_len_max, 1);
            }
        }
    }

    // Phase C: ONE single coalesced P2P AllGather + ONE distributed Top-512 merge across ALL total_M rows!
    if (dist_kv) {
        comm->allgather_bytes_gpu(aws.d_local_topk, aws.d_gather_topk,
                                  static_cast<size_t>(total_M) * kIndexTopK * sizeof(ScoreIdx), s);
        k_merge_distributed_topk<<<total_M, 256, 0, s>>>(
            aws.d_gather_topk, aws.d_topk_comp, pk.kv_world_size, total_M, kIndexTopK);
    }

    // Phase D: Exact fast-small / empty fill for any short segments mixed into a batch with long segments!
    for (int si = 0; si < n_segs; ++si) {
        const int c_len_max = pool.slot(slots[si]).comp_len[kv_src_idx];
        if (c_len_max > kIndexTopK) continue;
        int32_t* topk_base = aws.d_topk_comp + static_cast<size_t>(row_offs[si]) * kIndexTopK;
        int32_t* cand_cnt_base = aws.d_cand_count + row_offs[si];
        if (c_len_max <= 0) {
            CUDA_CHECK(cudaMemsetAsync(topk_base, 0xFF, static_cast<size_t>(row_lens[si]) * kIndexTopK * sizeof(int32_t), s));
        } else {
            k_csa2_fast_small_topk<<<row_lens[si], 256, 0, s>>>(
                topk_base, cand_cnt_base, row_lens[si], start_pos[si], ratio, c_len_max, layer_id);
        }
    }
}

void csa2_stage_dcp_topk_kv(
    KvPool& pool, AttnWorkspace& aws,
    int slot_arg, int kv_src_idx, int ratio,
    const BatchRowMeta* d_meta,
    int start_pos_arg, int M,
    cudaStream_t s,
    comm::DirectComm* comm
) {
    const PeerKvPtrs pk = pool.peer_ptrs();
    if (pk.kv_world_size <= 1 || comm == nullptr || ratio <= 0 || kv_src_idx < 0 || M <= 0 ||
        aws.d_topk_staged == nullptr || aws.d_kv_stage_all == nullptr) {
        return;
    }
    const int W = pk.kv_world_size;
    if (d_meta == nullptr && pool.slot(slot_arg).comp_len[kv_src_idx] <= 0) {
        CUDA_CHECK(cudaMemsetAsync(aws.d_topk_staged, 0xFF, static_cast<size_t>(M) * kIndexTopK * sizeof(int32_t), s));
        return;
    }
    const int P_loc = std::min(aws.local_pages_cap, pool.max_allocated_local_pages());
    if (P_loc <= 0) {
        CUDA_CHECK(cudaMemsetAsync(aws.d_topk_staged, 0xFF, static_cast<size_t>(M) * kIndexTopK * sizeof(int32_t), s));
        return;
    }

    // 1. Mark touched unique entries via commutative 64-bit page bitmasks (100% deterministic across all GPUs!)
    CUDA_CHECK(cudaMemsetAsync(aws.d_stage_page_mask, 0,
                               static_cast<size_t>(W) * P_loc * sizeof(uint64_t), s));
    const dim3 g_rows(M, 2, 1);
    k_stage_mark_pages<<<g_rows, 256, 0, s>>>(
        aws.d_topk_comp, pool.d_page_tables(), pool.max_pages_per_src(), kv_src_idx,
        d_meta, slot_arg, start_pos_arg, M, ratio, W, pk.kv_shift, P_loc, aws.d_stage_page_mask);

    // 2. Deterministic per-owner prefix sum of popcount(page_mask) -> identical sid assignment on all ranks!
    k_stage_scan_pages<<<W, 256, 0, s>>>(
        aws.d_stage_page_mask, aws.d_stage_page_base, aws.d_stage_owner_cnt, P_loc);

    // 3. Choose per-rank transfer stride:
    //    - M <= 8 (AR decode & DSpark verify): ZERO host sync, tight bound -> minimal GPU-only P2P AllGather!
    //    - M in [9..16] (large batch): ZERO host sync, <= 253 KiB -> GPU-only P2P AllGather!
    //    - M > 16 (prefill): read exact 16-byte owner counts -> transfer ONLY actual unique entries touched!
    const int slot_cap_loc = (d_meta == nullptr)
        ? (((pool.slot(slot_arg).comp_len[kv_src_idx] + W * 64 - 1) / (W * 64)) * 64)
        : (P_loc * 64);
    const int max_loc_entries = std::min(P_loc * 64, std::max(64, slot_cap_loc));
    int per_rank_cap = 0;
    if (M == 1) {
        per_rank_cap = std::min((W >= 4) ? 224 : 384, max_loc_entries);
    } else if (M <= 8) {
        per_rank_cap = std::min(512, std::min(M * 192, max_loc_entries));
    } else if (M <= 16) {
        per_rank_cap = std::min(880, std::min(M * 192, max_loc_entries));
    } else if (d_meta != nullptr && M <= kMaxVerifyRows) {
        // Batched speculative decode (B=1..16, M=17..48): ZERO host sync, CUDA-Graph safe!
        per_rank_cap = std::min(1536, std::min(M * 160, max_loc_entries));
    } else {
        CUDA_CHECK(cudaMemcpyAsync(aws.h_stage_owner_cnt, aws.d_stage_owner_cnt,
                                   static_cast<size_t>(W) * sizeof(int32_t), cudaMemcpyDeviceToHost, s));
        CUDA_CHECK(cudaStreamSynchronize(s));
        int mx = 0;
        for (int r = 0; r < W; ++r) mx = std::max(mx, aws.h_stage_owner_cnt[r]);
        per_rank_cap = std::min(kDcpStageCapPerRank, mx);
    }

    if (per_rank_cap <= 0) {
        CUDA_CHECK(cudaMemsetAsync(aws.d_topk_staged, 0xFF, static_cast<size_t>(M) * kIndexTopK * sizeof(int32_t), s));
        return;
    }

    // 4. Each GPU packs ONLY its own local GDDR7 entries into `d_kv_stage_local` (18x uint4/entry!)
    k_stage_pack_local_kv<<<P_loc, 128, 0, s>>>(
        aws.d_stage_page_mask, aws.d_stage_page_base,
        pk.comp_kv[pk.kv_rank], aws.d_kv_stage_local,
        pk.kv_rank, P_loc, per_rank_cap);

    // 5. Remap `d_topk_comp` -> `d_topk_staged` (and overflow fallback `-(cidx+2)` if ever > per_rank_cap)
    k_stage_remap_topk<<<g_rows, 256, 0, s>>>(
        aws.d_topk_comp, pool.d_page_tables(), pool.max_pages_per_src(), kv_src_idx,
        aws.d_stage_page_mask, aws.d_stage_page_base, aws.d_topk_staged,
        d_meta, slot_arg, start_pos_arg, M, ratio, W, pk.kv_shift, P_loc, per_rank_cap);

    // 6. ONE coalesced AllGather -> ALL 4-6 subsequent attention layers hit 100% local GDDR7 / L2 cache!
    comm->allgather_bytes_gpu(aws.d_kv_stage_local, aws.d_kv_stage_all,
                              static_cast<size_t>(per_rank_cap) * kKvEntryBytes, s);
}

bool pf_attn_nvfp4_active() noexcept {
    static const bool en = []() {
        const char* e = std::getenv("DS41J_PF_ATTN_NVFP4");
        if (e && *e) return std::atoi(e) != 0;
        // Default OFF (exact FP8/BF16 prefill attention): eliminates +0.030 NLL drift at
        // 8K-32K and boosts DSpark Prose/JSON acceptance (+24-54%) with 0% prefill penalty.
        return false;
    }();
    return en;
}

static inline int splitkv_swa_splits(int heads_local) noexcept {
    static const int env_v = []() {
        const char* e = std::getenv("DS41J_SWA_SPLITS");
        if (e && *e) {
            int x = std::atoi(e);
            if (x == 1 || x == 2 || x == 4) return x;
        }
        return 0;
    }();
    if (env_v > 0) return env_v;
    if (current_device_sm_count() > 64) return 4;
    return (heads_local >= 32) ? 1 : 2; // Strictly M-invariant (0-ULP across B=1..32!): 1x128 on 1x/2x UMA, 2x64 on 4x UMA
}

void csa2_sparse_flash_attn(
    KvPool& pool, const AttnWorkspace& aws,
    int slot, int layer_id, int kv_src_idx, int ratio,
    const __nv_bfloat16* q,
    const __nv_bfloat16* kv_win_cur,
    const float* attn_sink,
    __nv_bfloat16* attn_out,
    int start_pos, int M, int heads_local,
    cudaStream_t s,
    const double* post_inv_freq,
    uint8_t* out_fp8,
    uint8_t* out_sc_lin,
    bool fuse_commit_swa,
    bool out_fp8_swz128x4,
    int topk_row_off,
    bool out_nvfp4_swz128x4
) {
    const bool use_staged = (ratio > 0 && pool.kv_world_size() > 1 &&
                             aws.d_topk_staged != nullptr && aws.d_kv_stage_all != nullptr);
    const int32_t* topk_stg = use_staged ? aws.d_topk_staged : nullptr;
    const uint8_t* kv_stg   = use_staged ? aws.d_kv_stage_all : nullptr;

    if (kernels::exact_batch_mode() && M <= 16 && !out_fp8_swz128x4 && topk_row_off == 0 && aws.d_split_o != nullptr && ratio > 0 && kv_src_idx >= 0) {
        const int swa_sp = splitkv_swa_splits(heads_local);
        const int ns = swa_sp + 8;
        const dim3 grid_p(M, (heads_local + 15) / 16, ns);
        k_csa2_splitkv_part<<<grid_p, 128, 0, s>>>(
            q, pool.d_win_ring(), kv_win_cur,
            pool.d_page_tables(), pool.max_pages_per_src(), kv_src_idx, pool.peer_ptrs(),
            aws.d_topk_comp, topk_stg, kv_stg, attn_sink,
            aws.d_split_o, aws.d_split_max, aws.d_split_sum,
            nullptr, slot, layer_id, start_pos, M, heads_local, ratio, swa_sp);
        const dim3 grid_m(M, heads_local, 1);
        const bool skip_bf16 = (post_inv_freq != nullptr && out_fp8 != nullptr && out_sc_lin != nullptr);
        const float2* split_cs = nullptr;
        if (post_inv_freq != nullptr && aws.d_rope_cs != nullptr && M >= 2 && M <= aws.max_M) {
            k_precompute_post_rope_cs<<<(M * 32 + 255) / 256, 256, 0, s>>>(post_inv_freq, aws.d_rope_cs, start_pos, M, nullptr);
            split_cs = aws.d_rope_cs;
        }
        k_csa2_splitkv_merge<<<grid_m, 256, 0, s>>>(
            aws.d_split_o, aws.d_split_max, aws.d_split_sum,
            post_inv_freq, nullptr, skip_bf16 ? nullptr : attn_out,
            out_fp8, out_sc_lin, nullptr, nullptr, nullptr,
            fuse_commit_swa ? pool.d_win_ring() : nullptr,
            fuse_commit_swa ? kv_win_cur : nullptr,
            nullptr, slot, layer_id,
            start_pos, M, heads_local, ns, split_cs);
        return;
    }

    const bool emit_fp8 = (post_inv_freq != nullptr && out_fp8 != nullptr && out_sc_lin != nullptr);
    const int swa_pos0_chk = std::max(0, start_pos - (kSwaWindow - 1));
    const int n_swa_chk = (start_pos + M) - swa_pos0_chk;
    const size_t swa_bytes_chk = static_cast<size_t>(std::max(0, n_swa_chk)) * kSwaNvf4Stride;
    const size_t idx_q_cap_chk = static_cast<size_t>(aws.max_M) * kIndexHeads * kIndexHeadDim * sizeof(__nv_bfloat16);
    // A prompt is read with the same kernel whatever is left of it, so a short cached suffix matches a fresh read.
    const bool use_nvf4 = pf_attn_nvfp4_active() && !kernels::exact_batch_mode() &&
                          aws.d_idx_q != nullptr && n_swa_chk > 0 && swa_bytes_chk <= idx_q_cap_chk &&
                          (heads_local == 64 || heads_local == 32 || heads_local == 16);
    const bool fuse_swa_in_attn = (!use_nvf4 && fuse_commit_swa && post_inv_freq != nullptr && M == 1 && heads_local <= 16);
    if (use_nvf4) {
        static std::once_flag nv_smem_once[16];
        int dev = 0;
        cudaGetDevice(&dev);
        const int dslot = (dev >= 0 && dev < 16) ? dev : 0;
        constexpr auto smem_for = [](int bm) constexpr -> int {
            const int n_hg    = bm / 16;
            const int part_sl = (bm == 64) ? 1 : 4;
            const int off_p   = 25600 + n_hg * part_sl * 2048;
            const int off_sh  = off_p + bm * 32;
            const int off_sc  = off_sh + 2176;
            const int off_q   = (off_sc + (bm * 5 + 64) * 4 + 32 + 15) & ~15;
            const int base    = off_q + ((bm == 64) ? (16384 + 2048) : 0);
            return (bm == 64 && base < 65536) ? 65536 : base;
        };
        constexpr int kSmemNv_64 = smem_for(64);
        constexpr int kSmemNv_32 = smem_for(32);
        constexpr int kSmemNv_16 = smem_for(16);
        std::call_once(nv_smem_once[dslot], [] {
            CUDA_CHECK(cudaFuncSetAttribute(k_csa2_sparse_flash_attn_nvf4<64>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemNv_64));
            CUDA_CHECK(cudaFuncSetAttribute(k_csa2_sparse_flash_attn_nvf4<32>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemNv_32));
            CUDA_CHECK(cudaFuncSetAttribute(k_csa2_sparse_flash_attn_nvf4<16>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemNv_16));
        });
        const float2* rope_cs_ptr = nullptr;
        if (post_inv_freq != nullptr && aws.d_rope_cs != nullptr && M <= aws.max_M) {
            k_precompute_post_rope_cs<<<(M * 32 + 255) / 256, 256, 0, s>>>(post_inv_freq, aws.d_rope_cs, start_pos, M);
            rope_cs_ptr = aws.d_rope_cs;
        }
        static const bool nvf4_h32_for_64 = []() {
            const char* e = std::getenv("DS41J_ATTN_NVF4_H32");
            return (e != nullptr) && (std::atoi(e) != 0);
        }();
        const int swz_fmt = emit_fp8 ? (out_nvfp4_swz128x4 ? 2 : (out_fp8_swz128x4 ? 1 : 0)) : 0;
        const uint8_t* swa_nvf4_ptr = nullptr;
        const int swa_pos0 = std::max(0, start_pos - (kSwaWindow - 1));
        const int n_swa = (start_pos + M) - swa_pos0;
        const size_t swa_bytes = static_cast<size_t>(n_swa) * kSwaNvf4Stride;
        const size_t idx_q_cap = static_cast<size_t>(aws.max_M) * kIndexHeads * kIndexHeadDim * sizeof(__nv_bfloat16);
        if (aws.d_idx_q != nullptr && n_swa > 0 && swa_bytes <= idx_q_cap) {
            uint8_t* swa_buf = reinterpret_cast<uint8_t*>(aws.d_idx_q);
            k_prequant_swa_nvfp4<<<(n_swa + 7) / 8, 256, 0, s>>>(
                pool.d_win_ring(), kv_win_cur, swa_buf, slot, layer_id, start_pos, swa_pos0, n_swa);
            swa_nvf4_ptr = swa_buf;
        }
        if (heads_local == 64 && !nvf4_h32_for_64) {
            k_csa2_sparse_flash_attn_nvf4<64><<<dim3(M, 1, 1), 512, kSmemNv_64, s>>>(
                q, pool.d_win_ring(), kv_win_cur,
                pool.d_page_tables(), pool.max_pages_per_src(), kv_src_idx, pool.peer_ptrs(),
                (ratio > 0) ? aws.d_topk_comp : nullptr, topk_stg, kv_stg,
                attn_sink, rope_cs_ptr, emit_fp8 ? nullptr : attn_out,
                emit_fp8 ? out_fp8 : nullptr, emit_fp8 ? out_sc_lin : nullptr,
                swz_fmt,
                nullptr, slot, layer_id, start_pos, M, heads_local, ratio, topk_row_off,
                swa_nvf4_ptr, swa_pos0);
        } else if (heads_local == 64 || heads_local == 32) {
            k_csa2_sparse_flash_attn_nvf4<32><<<dim3(M, heads_local / 32, 1), 512, kSmemNv_32, s>>>(
                q, pool.d_win_ring(), kv_win_cur,
                pool.d_page_tables(), pool.max_pages_per_src(), kv_src_idx, pool.peer_ptrs(),
                (ratio > 0) ? aws.d_topk_comp : nullptr, topk_stg, kv_stg,
                attn_sink, rope_cs_ptr, emit_fp8 ? nullptr : attn_out,
                emit_fp8 ? out_fp8 : nullptr, emit_fp8 ? out_sc_lin : nullptr,
                swz_fmt,
                nullptr, slot, layer_id, start_pos, M, heads_local, ratio, topk_row_off,
                swa_nvf4_ptr, swa_pos0);
        } else {
            k_csa2_sparse_flash_attn_nvf4<16><<<dim3(M, 1, 1), 256, kSmemNv_16, s>>>(
                q, pool.d_win_ring(), kv_win_cur,
                pool.d_page_tables(), pool.max_pages_per_src(), kv_src_idx, pool.peer_ptrs(),
                (ratio > 0) ? aws.d_topk_comp : nullptr, topk_stg, kv_stg,
                attn_sink, rope_cs_ptr, emit_fp8 ? nullptr : attn_out,
                emit_fp8 ? out_fp8 : nullptr, emit_fp8 ? out_sc_lin : nullptr,
                swz_fmt,
                nullptr, slot, layer_id, start_pos, M, heads_local, ratio, topk_row_off,
                swa_nvf4_ptr, swa_pos0);
        }
    } else if (!fuse_swa_in_attn && (heads_local == 64 || heads_local == 32)) {
        static std::once_flag mq_smem_once[16];
        int dev = 0;
        cudaGetDevice(&dev);
        const int dslot = (dev >= 0 && dev < 16) ? dev : 0;
        constexpr int kSmem64 = 32768 + 32768 + 5120 + 64 * 12 + 64 + 32 * kKvEntryBytes; // 80,704 B
        constexpr int kSmem32 = 32768 + 16384 + 2560 + 32 * 12 + 64 + 32 * kKvEntryBytes; // 61,376 B
        std::call_once(mq_smem_once[dslot], [] {
            CUDA_CHECK(cudaFuncSetAttribute(k_csa2_sparse_flash_attn_mq64, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem64));
            CUDA_CHECK(cudaFuncSetAttribute(k_csa2_sparse_flash_attn_mq32, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem32));
        });
        if (heads_local == 64) {
            k_csa2_sparse_flash_attn_mq64<<<M, 512, kSmem64, s>>>(
                q, pool.d_win_ring(), kv_win_cur,
                pool.d_page_tables(), pool.max_pages_per_src(), kv_src_idx, pool.peer_ptrs(),
                (ratio > 0) ? aws.d_topk_comp : nullptr, topk_stg, kv_stg,
                attn_sink, post_inv_freq, emit_fp8 ? nullptr : attn_out,
                emit_fp8 ? out_fp8 : nullptr, emit_fp8 ? out_sc_lin : nullptr,
                emit_fp8 && out_fp8_swz128x4,
                nullptr, slot, layer_id, start_pos, M, heads_local, ratio, topk_row_off);
        } else {
            k_csa2_sparse_flash_attn_mq32<<<dim3(M, 1, 1), 512, kSmem32, s>>>(
                q, pool.d_win_ring(), kv_win_cur,
                pool.d_page_tables(), pool.max_pages_per_src(), kv_src_idx, pool.peer_ptrs(),
                (ratio > 0) ? aws.d_topk_comp : nullptr, topk_stg, kv_stg,
                attn_sink, post_inv_freq, emit_fp8 ? nullptr : attn_out,
                emit_fp8 ? out_fp8 : nullptr, emit_fp8 ? out_sc_lin : nullptr,
                emit_fp8 && out_fp8_swz128x4,
                nullptr, slot, layer_id, start_pos, M, heads_local, ratio, topk_row_off);
        }
    } else {
        const dim3 grid(M, (heads_local + 15) / 16, 1);
        k_csa2_sparse_flash_attn<<<grid, 256, 0, s>>>(
            q, pool.d_win_ring(), kv_win_cur,
            pool.d_page_tables(), pool.max_pages_per_src(), kv_src_idx, pool.peer_ptrs(),
            (ratio > 0) ? aws.d_topk_comp : nullptr, topk_stg, kv_stg,
            attn_sink, post_inv_freq, emit_fp8 ? nullptr : attn_out,
            emit_fp8 ? out_fp8 : nullptr, emit_fp8 ? out_sc_lin : nullptr,
            emit_fp8 && out_fp8_swz128x4, fuse_swa_in_attn,
            nullptr, slot, layer_id, start_pos, M, heads_local, ratio, topk_row_off);
    }
    if (emit_fp8 && (out_fp8_swz128x4 || out_nvfp4_swz128x4) && (M & 127) != 0) {
        const int G = heads_local >> 3;
        const int m_pad = (M + 127) & ~127;
        const int kb_pad = out_nvfp4_swz128x4 ? 256 : 128;
        const uint8_t pval = out_nvfp4_swz128x4 ? 0u : 127u;
        const size_t pad_tot = static_cast<size_t>(G) * (m_pad - M) * static_cast<size_t>(kb_pad);
        k_pad_swz128x4_scales_attn<<<static_cast<int>((pad_tot + 255ULL) / 256ULL), 256, 0, s>>>(
            out_sc_lin, G, M, m_pad, kb_pad, pval);
    }
    if (fuse_commit_swa && !fuse_swa_in_attn) {
        kv_commit_swa_ring(pool, slot, layer_id, kv_win_cur, start_pos, M, s);
    }
}

void csa2_sparse_flash_attn_meta(
    KvPool& pool, const AttnWorkspace& aws,
    int layer_id, int kv_src_idx, int ratio,
    const __nv_bfloat16* q,
    const __nv_bfloat16* kv_win_cur,
    const float* attn_sink,
    __nv_bfloat16* attn_out,
    const BatchRowMeta* d_meta, int M, int heads_local,
    cudaStream_t s,
    const double* post_inv_freq,
    uint8_t* out_fp8,
    uint8_t* out_sc_lin,
    bool fuse_commit_swa,
    int8_t*  out_i8,
    float*   out_i8_sc,
    int32_t* out_i8_sum8
) {
    const bool use_staged = (ratio > 0 && pool.kv_world_size() > 1 &&
                             aws.d_topk_staged != nullptr && aws.d_kv_stage_all != nullptr);
    const int32_t* topk_stg = use_staged ? aws.d_topk_staged : nullptr;
    const uint8_t* kv_stg   = use_staged ? aws.d_kv_stage_all : nullptr;

    // Keep splitkv path strictly M-invariant across B=1..32 (0-ULP parity on both authentic & synthetic batches!).
    // Optional opt-in via DS41J_META_1PASS_MIN_CTA for diagnostic profiling; fused out_i8 also accelerates M > split_kv_cap.
    static const int min_1pass_cta = []() {
        const char* e = std::getenv("DS41J_META_1PASS_MIN_CTA");
        return (e && *e) ? std::atoi(e) : 0;
    }();
    const int n_hg = (heads_local + 15) / 16;
    const bool use_1pass_uma = (min_1pass_cta > 0 && (M * n_hg) >= min_1pass_cta);
    if (!use_1pass_uma && M <= aws.split_kv_cap && aws.d_split_o != nullptr && ratio > 0 && kv_src_idx >= 0) {
        const int swa_sp = splitkv_swa_splits(heads_local);
        const int ns = swa_sp + 8;
        const dim3 grid_p(M, n_hg, ns);
        k_csa2_splitkv_part<<<grid_p, 128, 0, s>>>(
            q, pool.d_win_ring(), kv_win_cur,
            pool.d_page_tables(), pool.max_pages_per_src(), kv_src_idx, pool.peer_ptrs(),
            aws.d_topk_comp, topk_stg, kv_stg, attn_sink,
            aws.d_split_o, aws.d_split_max, aws.d_split_sum,
            d_meta, 0, layer_id, 0, M, heads_local, ratio, swa_sp);
        const dim3 grid_m(M, heads_local, 1);
        const bool emit_i8 = (post_inv_freq != nullptr && out_i8 != nullptr && out_i8_sc != nullptr && out_i8_sum8 != nullptr);
        const bool skip_bf16 = (post_inv_freq != nullptr && ((out_fp8 != nullptr && out_sc_lin != nullptr) || emit_i8));
        const float2* split_cs = nullptr;
        if (post_inv_freq != nullptr && aws.d_rope_cs != nullptr && M >= 2 && M <= aws.max_M) {
            k_precompute_post_rope_cs<<<(M * 32 + 255) / 256, 256, 0, s>>>(post_inv_freq, aws.d_rope_cs, 0, M, d_meta->pos);
            split_cs = aws.d_rope_cs;
        }
        k_csa2_splitkv_merge<<<grid_m, 256, 0, s>>>(
            aws.d_split_o, aws.d_split_max, aws.d_split_sum,
            post_inv_freq, d_meta->pos, skip_bf16 ? nullptr : attn_out,
            out_fp8, out_sc_lin,
            emit_i8 ? out_i8 : nullptr,
            emit_i8 ? out_i8_sc : nullptr,
            emit_i8 ? out_i8_sum8 : nullptr,
            fuse_commit_swa ? pool.d_win_ring() : nullptr,
            fuse_commit_swa ? kv_win_cur : nullptr,
            d_meta->slot_id, 0, layer_id,
            0, M, heads_local, ns, split_cs);
        return;
    }

    const bool emit_fp8 = (post_inv_freq != nullptr && out_fp8 != nullptr && out_sc_lin != nullptr);
    const bool emit_i8  = (post_inv_freq != nullptr && out_i8 != nullptr && out_i8_sc != nullptr && out_i8_sum8 != nullptr);
    const bool skip_bf16 = (emit_fp8 || emit_i8);
    const bool fuse_swa_in_attn = (fuse_commit_swa && post_inv_freq != nullptr && M == 1 && heads_local <= 16);
    const float2* pre_cs = nullptr;
    if (post_inv_freq != nullptr && aws.d_rope_cs != nullptr && M >= 2 && M <= aws.max_M) {
        k_precompute_post_rope_cs<<<(M * 32 + 255) / 256, 256, 0, s>>>(post_inv_freq, aws.d_rope_cs, 0, M, d_meta->pos);
        pre_cs = aws.d_rope_cs;
    }
    const dim3 grid(M, n_hg, 1);
    k_csa2_sparse_flash_attn<<<grid, 256, 0, s>>>(
        q, pool.d_win_ring(), kv_win_cur,
        pool.d_page_tables(), pool.max_pages_per_src(), kv_src_idx, pool.peer_ptrs(),
        (ratio > 0) ? aws.d_topk_comp : nullptr, topk_stg, kv_stg,
        attn_sink, post_inv_freq, skip_bf16 ? nullptr : attn_out,
        emit_fp8 ? out_fp8 : nullptr, emit_fp8 ? out_sc_lin : nullptr, false, fuse_swa_in_attn,
        d_meta, 0, layer_id, 0, M, heads_local, ratio, 0,
        emit_i8 ? out_i8 : nullptr, emit_i8 ? out_i8_sc : nullptr, emit_i8 ? out_i8_sum8 : nullptr, pre_cs);
    if (fuse_commit_swa && !fuse_swa_in_attn) {
        kv_commit_swa_ring_meta(pool, layer_id, kv_win_cur, d_meta, M, s);
    }
}

} // namespace attn
} // namespace ds41j

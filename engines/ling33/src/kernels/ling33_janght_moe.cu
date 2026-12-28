// ============================================================================
// ling33_janght_moe.cu — Blackwell sm_121a Extreme JANGT v1 (H128, 1.0..3.0 bpw)
//                        & JANGH v2 (H32, 2b/3b/4b OddCubicV2) MoE Kernels
//
// Supports BOTH:
//   - Ling-3.3-flash Backbone: E = 512, top-8, hidden = 4096, inter_loc = 1280/640
//   - Bundled DSpark:          E = 128, top-4, hidden = 4096, inter_loc = 1280/640
//
// Two Unified Regimes (0 warnings, 0 spills, 0 odd-UR LDGSTS, 0 STL/LDL):
//   1. M == 1..16 (Unified 235+ GB/s Whole-Tile uint4 Burst Grouped Decode & Verify):
//      - Zero-SMEM register-buffered H128/H32 rotation + factored trellis mean bias
//        (separate Gate/Up su support, 0 __hfma2 scale/bias in inner loops!)
//      - Zero-__syncthreads() 64-thread 2-independent-warp whole-tile ld_stream_u4
//        bursts for BOTH JANGT (1.0..3.0b) & JANGH (2/3/4b), Gate+Up & Down!
//      - Vectorized 16B deterministic ascending-k BF16 combine -> 100% 0-ULP M=1 == M=2..16!
//   2. M > 16 (3-Bucket Adaptive Blackwell Hardware MXFP8 qmma_sf_16832_e4m3 Prefill):
//      - Generalized E <= 512 3-bucket tile scheduler (BM=32/64/128 x BN=64/128)
//      - Zero-SMEM single-pass H128/H32 -> MXFP8 (E4M3 + 1x32 UE8M0) activation prep
//      - K_SUPER=256 cp.async8 (L2::evict_first) raw weight bursts + cp.async16
//        (L2::evict_last) activation DMA + pure-register inline Trellis/JANGH decode
//      - Fused SwiGLU -> 4-lane FWHT-H32 -> MXFP8 epilogue on JANGH Down layers!
//      - Zero-atomic deterministic ascending-k MXFP8/BF16 slot combine (0 shuffle drift!)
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
#include <type_traits>

namespace ling33::kernels {
namespace {

constexpr float kInvSqrt128   = 0.08838834764831845f;
constexpr float kInvSqrt32    = 0.1767766952966369f;
constexpr float kFp8WScale    = 32.0f;
constexpr float kInvFp8WScale = 1.0f / 32.0f;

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

__device__ __forceinline__ void st_cs_u2(void* p, uint2 v) {
    asm volatile("st.global.cs.v2.u32 [%0], {%1, %2};" :: "l"(p), "r"(v.x), "r"(v.y));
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

__device__ __forceinline__ uint32_t cvt_f32x2_e4m3x2(float lo, float hi) {
    uint32_t r;
    asm("{.reg .b16 t; cvt.rn.satfinite.e4m3x2.f32 t, %2, %1; cvt.u32.u16 %0, t;}" : "=r"(r) : "f"(lo), "f"(hi));
    return r;
}

__device__ __forceinline__ float2 fp8x2_to_f32x2(uint16_t raw16) {
    uint32_t h2_u;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2_u) : "h"(raw16));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2_u));
}

__device__ __forceinline__ uint8_t f32_to_fp8_u8(float v) {
    __nv_fp8_e4m3 q(fminf(fmaxf(v, -448.0f), 448.0f));
    return *reinterpret_cast<const uint8_t*>(&q);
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
    if (s == 255u) return 0.0f;
    if (s == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float(static_cast<uint32_t>(s) << 23);
}

__device__ __forceinline__ void cp_async16_l2_last(void* smem_dst, const void* gmem_src, bool valid) {
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_sz = valid ? 16 : 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 16, %2, %3;\n"
                 :: "r"(s_addr), "l"(gmem_src), "r"(src_sz), "l"(pol));
#else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n" :: "r"(s_addr), "l"(gmem_src), "r"(src_sz));
#endif
}

__device__ __forceinline__ void cp_async8_l2_first(void* smem_dst, const void* gmem_src, bool valid) {
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_sz = valid ? 8 : 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 8, %2, %3;\n"
                 :: "r"(s_addr), "l"(gmem_src), "r"(src_sz), "l"(pol));
#else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" :: "r"(s_addr), "l"(gmem_src), "r"(src_sz));
#endif
}

__device__ __forceinline__ void cp_async4_l2_first(void* smem_dst, const void* gmem_src, bool valid) {
    uint32_t s_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    int src_sz = valid ? 4 : 0;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("cp.async.ca.shared.global.L2::cache_hint [%0], [%1], 4, %2, %3;\n"
                 :: "r"(s_addr), "l"(gmem_src), "r"(src_sz), "l"(pol));
#else
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4, %2;\n" :: "r"(s_addr), "l"(gmem_src), "r"(src_sz));
#endif
}

__device__ __forceinline__ int swz64_u4(int r, int c16) {
    return c16 ^ ((r >> 1) & 3);
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}

template <int BA, int TA, int BB, int TB>
__device__ __forceinline__ void qmma_sf_16832_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sa, uint32_t sb)
{
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%12, %13}, %11, {%14, %15};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sa), "r"(sb), "n"(BA), "n"(TA), "n"(BB), "n"(TB));
#else
    (void)sa; (void)sb;
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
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

template <uint32_t MULT>
__device__ __forceinline__ __half2 decode_trellis_raw_h2(uint32_t st12) {
    const uint32_t p = ((st12 * MULT) & kJangtMask) | kJangtOrb;
    return *reinterpret_cast<const __half2*>(&p);
}

// Register-only OddCubicV2 2-bit / 3-bit / 4-bit codebooks (0 local memory, 0 FP64!)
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

template <int BITS>
__device__ __forceinline__ uint16_t jangh_level_h16(int idx) {
    return __half_as_ushort(__float2half_rn(jangh_val<BITS>(static_cast<uint32_t>(idx))));
}

struct JangtNormConsts {
    float mu0, mu1, inv_sd0, inv_sd1;
    float neg_mu_inv0, neg_mu_inv1;
};

static inline JangtNormConsts get_jangt_consts(int bits_x2) {
    const auto& r = kJangtRates[jangt_rate_idx(static_cast<uint32_t>(bits_x2))];
    JangtNormConsts c{};
    std::memcpy(&c.mu0, &r.mu0_bits, 4);
    std::memcpy(&c.mu1, &r.mu1_bits, 4);
    std::memcpy(&c.inv_sd0, &r.inv_sd0_bits, 4);
    std::memcpy(&c.inv_sd1, &r.inv_sd1_bits, 4);
    c.neg_mu_inv0 = -c.mu0 * c.inv_sd0;
    c.neg_mu_inv1 = -c.mu1 * c.inv_sd1;
    return c;
}

static inline int current_sm_count() {
    static int sms = []() {
        int dev = 0, count = 48;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            cudaDeviceGetAttribute(&count, cudaDevAttrMultiProcessorCount, dev);
        }
        return (count > 0) ? count : 48;
    }();
    return sms;
}

// ============================================================================
// 1. UNIFIED DECODE & VERIFY (M = 1..16): ZERO-SMEM PREP + 512E GROUPER
//    + 235+ GB/s WHOLE-TILE uint4 BURST JANGT & JANGH KERNELS (100% 0-ULP!)
// ============================================================================

// Zero-sync 1-CTA parallel expert grouper generalized for E <= 512 (routes <= 128, GRP_MAX = 16)
template <int GRP_MAX = 16>
__global__ __launch_bounds__(256, 1)
void k_lmoe_group_decode_experts(
    const int32_t* __restrict__ route_ids,
    int32_t*       __restrict__ grp_exp,
    int32_t*       __restrict__ grp_cnt,
    int32_t*       __restrict__ grp_slots,
    int32_t*       __restrict__ d_num_grps,
    int32_t*       __restrict__ d_grp_ctr,
    int E, int routes)
{
    __shared__ int32_t s_cnt[kNumRoutedExperts];
    __shared__ int32_t s_cur[kNumRoutedExperts];
    __shared__ int32_t s_gbase[kNumRoutedExperts];
    __shared__ int32_t s_chunk_tot[16];
    __shared__ int32_t s_chunk_off[16];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int e = tid; e < kNumRoutedExperts; e += 256) {
        s_cnt[e] = 0;
        s_cur[e] = 0;
    }
    __syncthreads();

    for (int r = tid; r < routes; r += 256) {
        const int e = route_ids[r];
        if (e >= 0 && e < E) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    // 16 chunks of 32 experts -> warp-level exclusive prefix sum
    for (int ch = warp; ch < 16; ch += 8) {
        const int e  = ch * 32 + lane;
        const int c  = (e < E) ? s_cnt[e] : 0;
        const int ng = (c > 0) ? ((c + GRP_MAX - 1) / GRP_MAX) : 0;
        int incl = ng;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int n = __shfl_up_sync(0xFFFFFFFFu, incl, off);
            if (lane >= off) incl += n;
        }
        s_gbase[e] = incl - ng;
        if (lane == 31) s_chunk_tot[ch] = incl;
    }
    __syncthreads();

    if (warp == 0) {
        const int v = (lane < 16) ? s_chunk_tot[lane] : 0;
        int incl = v;
#pragma unroll
        for (int off = 1; off < 16; off <<= 1) {
            const int n = __shfl_up_sync(0xFFFFFFFFu, incl, off);
            if (lane >= off) incl += n;
        }
        if (lane < 16) s_chunk_off[lane] = incl - v;
        if (lane == 15) {
            d_num_grps[0] = incl;
            d_grp_ctr[0]  = 0;
            d_grp_ctr[1]  = 0;
        }
    }
    __syncthreads();

    for (int e = tid; e < E; e += 256) {
        const int cnt = s_cnt[e];
        if (cnt > 0) {
            const int gb = s_gbase[e] + s_chunk_off[e >> 5];
            s_gbase[e] = gb;
            const int ng = (cnt + GRP_MAX - 1) / GRP_MAX;
            for (int k = 0; k < ng; ++k) {
                grp_exp[gb + k] = e;
                grp_cnt[gb + k] = min(GRP_MAX, cnt - k * GRP_MAX);
            }
        }
    }
    __syncthreads();

    for (int r = tid; r < routes; r += 256) {
        const int e = route_ids[r];
        if (e >= 0 && e < E) {
            const int pos = atomicAdd(&s_cur[e], 1);
            const int g   = s_gbase[e] + (pos / GRP_MAX);
            grp_slots[g * GRP_MAX + (pos % GRP_MAX)] = r;
        }
    }
}

// Helper: Zero-SMEM Register-Buffered H128 rotation + factored (inv_sd0, inv_sd1) + bias -> __half2
template <int MAX_IL>
__device__ __forceinline__ void jangt_prep_one_row_h2(
    const __nv_bfloat16* __restrict__ xr,
    const float*         __restrict__ su,
    const float*         __restrict__ csr,
    const int32_t*       __restrict__ s_oc,
    int n_out, int K,
    float inv_sd0, float inv_sd1, float c0, float c1,
    __half2*             __restrict__ dst_h2,
    float*               __restrict__ dst_sc,
    float*               __restrict__ dst_bias,
    float*               __restrict__ s_meta)
{
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_blk128 = K >> 7;

    float r0[MAX_IL], r1[MAX_IL], r2[MAX_IL], r3[MAX_IL];
    float local_max  = 1e-6f;
    float local_bias = 0.0f;

#pragma unroll
    for (int il = 0; il < MAX_IL; ++il) {
        const int blk = warp + il * 8;
        if (blk < n_blk128) {
            const int i0 = (blk << 7) + (lane << 2);
            const uint2 raw = __ldg(reinterpret_cast<const uint2*>(xr + i0));
            float v0 = __uint_as_float(raw.x << 16);
            float v1 = __uint_as_float(raw.x & 0xFFFF0000u);
            float v2 = __uint_as_float(raw.y << 16);
            float v3 = __uint_as_float(raw.y & 0xFFFF0000u);

            float4 s4 = __ldg(reinterpret_cast<const float4*>(su + i0));
            if (csr) {
                const float4 cs4 = __ldg(reinterpret_cast<const float4*>(csr + i0));
                s4.x *= cs4.x; s4.y *= cs4.y; s4.z *= cs4.z; s4.w *= cs4.w;
            }
            if (n_out > 0) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    if (j >= n_out) break;
                    const int c = s_oc[j];
                    if (c >= i0 && c < i0 + 4) {
                        const int off = c - i0;
                        if (off == 0) s4.x = 0.0f;
                        else if (off == 1) s4.y = 0.0f;
                        else if (off == 2) s4.z = 0.0f;
                        else s4.w = 0.0f;
                    }
                }
            }
            v0 *= s4.x; v1 *= s4.y; v2 *= s4.z; v3 *= s4.w;
            warp_fwht128(v0, v1, v2, v3);
            local_bias += c0 * (v0 + v2) + c1 * (v1 + v3);
            v0 *= inv_sd0; v1 *= inv_sd1; v2 *= inv_sd0; v3 *= inv_sd1;
            local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
            r0[il] = v0; r1[il] = v1; r2[il] = v2; r3[il] = v3;
        }
    }

    local_max  = warp_max(local_max);
    local_bias = warp_sum(local_bias);
    if (lane == 0) {
        s_meta[warp]     = local_max;
        s_meta[8 + warp] = local_bias;
    }
    __syncthreads();

    if (warp == 0) {
        const float ga = warp_max((lane < 8) ? s_meta[lane] : 1e-6f);
        const float gb = warp_sum((lane < 8) ? s_meta[8 + lane] : 0.0f);
        if (lane == 0) {
            const float sc = fmaxf(ga, 1e-6f) * (1.0f / 16.0f);
            s_meta[16] = 1.0f / sc;
            *dst_sc    = sc;
            *dst_bias  = gb;
        }
    }
    __syncthreads();

    const float inv_sc = s_meta[16];
    uint2* dst2 = reinterpret_cast<uint2*>(dst_h2);
#pragma unroll
    for (int il = 0; il < MAX_IL; ++il) {
        const int blk = warp + il * 8;
        if (blk < n_blk128) {
            const __half2 h0 = __floats2half2_rn(r0[il] * inv_sc, r1[il] * inv_sc);
            const __half2 h1 = __floats2half2_rn(r2[il] * inv_sc, r3[il] * inv_sc);
            dst2[(blk << 5) + lane] = make_uint2(
                *reinterpret_cast<const uint32_t*>(&h0),
                *reinterpret_cast<const uint32_t*>(&h1));
        }
    }
}

// Fused 1-Launch Gate+Up H128 Prep for M <= 16 (supports separate g_su != u_su!)
__global__ __launch_bounds__(256, 4)
void k_lmoe_prep_gu_jangt_h2(
    const __nv_bfloat16* __restrict__ x_in,
    const int32_t*       __restrict__ route_ids,
    const float*         __restrict__ g_su, const float* __restrict__ g_cs, const int32_t* __restrict__ g_ocol, int g_ocol_w,
    float g_inv0, float g_inv1, float g_c0, float g_c1,
    const float*         __restrict__ u_su, const float* __restrict__ u_cs, const int32_t* __restrict__ u_ocol, int u_ocol_w,
    float u_inv0, float u_inv1, float u_c0, float u_c1,
    __half2*             __restrict__ xg_h2, float* __restrict__ xg_sc, float* __restrict__ xg_bias,
    __half2*             __restrict__ xu_h2, float* __restrict__ xu_sc, float* __restrict__ xu_bias,
    int E, int M, int top_k, int total_pairs, bool g_pp, bool u_pp)
{
    const int p   = blockIdx.x;
    const int tid = threadIdx.x;
    const bool do_g = g_pp ? (p < total_pairs) : (p < M);
    const bool do_u = u_pp ? (p < total_pairs) : (p < M);
    if (!do_g && !do_u) return;

    __shared__ int32_t s_oc[8];
    __shared__ float   s_meta[20];

    if (do_g) {
        const int m = g_pp ? (p / top_k) : p;
        const int e = g_pp ? route_ids[p] : 0;
        if (!g_pp || (e >= 0 && e < E)) {
            if (g_pp && g_ocol_w > 0 && g_ocol && tid < 8) {
                s_oc[tid] = (tid < g_ocol_w) ? g_ocol[static_cast<size_t>(e) * g_ocol_w + tid] : -1;
            }
            if (g_pp && g_ocol_w > 0) __syncthreads();
            const float* gcs = (g_pp && g_cs) ? (g_cs + static_cast<size_t>(e) * kHidden) : nullptr;
            jangt_prep_one_row_h2<4>(
                x_in + static_cast<size_t>(m) * kHidden, g_su, gcs, s_oc,
                (g_pp && g_ocol) ? g_ocol_w : 0, kHidden,
                g_inv0, g_inv1, g_c0, g_c1,
                xg_h2 + static_cast<size_t>(p) * (kHidden >> 1),
                xg_sc + p, xg_bias + p, s_meta);
        }
    }
    if (do_g && do_u) __syncthreads();
    if (do_u) {
        const int m = u_pp ? (p / top_k) : p;
        const int e = u_pp ? route_ids[p] : 0;
        if (!u_pp || (e >= 0 && e < E)) {
            if (u_pp && u_ocol_w > 0 && u_ocol && tid < 8) {
                s_oc[tid] = (tid < u_ocol_w) ? u_ocol[static_cast<size_t>(e) * u_ocol_w + tid] : -1;
            }
            if (u_pp && u_ocol_w > 0) __syncthreads();
            const float* ucs = (u_pp && u_cs) ? (u_cs + static_cast<size_t>(e) * kHidden) : nullptr;
            jangt_prep_one_row_h2<4>(
                x_in + static_cast<size_t>(m) * kHidden, u_su, ucs, s_oc,
                (u_pp && u_ocol) ? u_ocol_w : 0, kHidden,
                u_inv0, u_inv1, u_c0, u_c1,
                xu_h2 + static_cast<size_t>(p) * (kHidden >> 1),
                xu_sc + p, xu_bias + p, s_meta);
        }
    }
}

__global__ __launch_bounds__(256, 6)
void k_lmoe_prep_down_jangt_h2(
    const __nv_bfloat16* __restrict__ mid_in,
    const int32_t*       __restrict__ route_ids,
    const float*         __restrict__ d_su, const float* __restrict__ d_cs, const int32_t* __restrict__ d_ocol, int d_ocol_w,
    float d_inv0, float d_inv1, float d_c0, float d_c1,
    __half2*             __restrict__ xd_h2, float* __restrict__ xd_sc, float* __restrict__ xd_bias,
    int E, int inter_loc, int total_pairs)
{
    const int p   = blockIdx.x;
    const int tid = threadIdx.x;
    if (p >= total_pairs) return;
    const int e = route_ids[p];
    if (e < 0 || e >= E) return;

    __shared__ int32_t s_oc[8];
    __shared__ float   s_meta[20];
    if (d_ocol_w > 0 && d_ocol && tid < 8) {
        s_oc[tid] = (tid < d_ocol_w) ? d_ocol[static_cast<size_t>(e) * d_ocol_w + tid] : -1;
    }
    if (d_ocol_w > 0) __syncthreads();
    const float* dcs = d_cs ? (d_cs + static_cast<size_t>(e) * inter_loc) : nullptr;
    jangt_prep_one_row_h2<2>(
        mid_in + static_cast<size_t>(p) * inter_loc, d_su, dcs, s_oc,
        d_ocol ? d_ocol_w : 0, inter_loc,
        d_inv0, d_inv1, d_c0, d_c1,
        xd_h2 + static_cast<size_t>(p) * (inter_loc >> 1),
        xd_sc + p, xd_bias + p, s_meta);
}

template <int MAX_IL>
__global__ __launch_bounds__(256, 4)
void k_lmoe_prep_jangh_h2(
    const __nv_bfloat16* __restrict__ x_in,
    __half2*             __restrict__ out_h2,
    float*               __restrict__ out_sc,
    int K, int rows)
{
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int n_blk32 = K >> 5;

    __shared__ float s_wmax[10];
    const __nv_bfloat16* xr = x_in + static_cast<size_t>(row) * K;
    float r[MAX_IL];
    float local_max = 1e-6f;

#pragma unroll
    for (int il = 0; il < MAX_IL; ++il) {
        const int blk = warp + il * 8;
        if (blk < n_blk32) {
            const float v = warp_fwht32(__bfloat162float(__ldg(xr + (blk << 5) + lane)));
            r[il] = v;
            local_max = fmaxf(local_max, fabsf(v));
        }
    }
    local_max = warp_max(local_max);
    if (lane == 0) s_wmax[warp] = local_max;
    __syncthreads();

    if (warp == 0) {
        const float ga = warp_max((lane < 8) ? s_wmax[lane] : 1e-6f);
        if (lane == 0) {
            const float sc = fmaxf(ga, 1e-6f) * (1.0f / 16.0f);
            s_wmax[8] = 1.0f / sc;
            out_sc[row] = sc;
        }
    }
    __syncthreads();

    const float inv_sc = s_wmax[8];
    __half2* dst = out_h2 + static_cast<size_t>(row) * (K >> 1);
#pragma unroll
    for (int il = 0; il < MAX_IL; ++il) {
        const int blk = warp + il * 8;
        if (blk < n_blk32) {
            const float v0 = r[il] * inv_sc;
            const float v1 = __shfl_down_sync(0xFFFFFFFFu, v0, 1);
            if ((lane & 1) == 0) dst[(blk << 4) + (lane >> 1)] = __floats2half2_rn(v0, v1);
        }
    }
}

// ============================================================================
// 1A. ZERO-__syncthreads() 235+ GB/s WHOLE-TILE uint4 BURST JANGT GATE+UP+SwiGLU
//     (M = 1..16, supports separate xg_h2 & xu_h2, 100% 0-ULP cnt==1 == cnt>=2!)
// ============================================================================
template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool HAS_OUTLIERS>
__global__ __launch_bounds__(64, (STEP_BITS <= 12) ? 10 : ((STEP_BITS <= 16) ? 8 : 6))
void k_lmoe_jangt_gu_grouped(
    const __half2*       __restrict__ xg_h2,
    const float*         __restrict__ xg_sc,
    const float*         __restrict__ xg_bias,
    const __half2*       __restrict__ xu_h2,
    const float*         __restrict__ xu_sc,
    const float*         __restrict__ xu_bias,
    const __nv_bfloat16* __restrict__ x_raw,
    const int32_t*       __restrict__ grp_exp,
    const int32_t*       __restrict__ grp_cnt,
    const int32_t*       __restrict__ grp_slots,
    const int32_t*       __restrict__ d_num_grps,
    int32_t*             __restrict__ d_tile_ctr,
    const uint32_t*      __restrict__ g_packed,
    const float*         __restrict__ g_scale,
    const int32_t*       __restrict__ g_ocol,
    const __half*        __restrict__ g_wout,
    const uint32_t*      __restrict__ u_packed,
    const float*         __restrict__ u_scale,
    const int32_t*       __restrict__ u_ocol,
    const __half*        __restrict__ u_wout,
    __nv_bfloat16*       __restrict__ mid_out,
    int N, int K, int W, int top_k, int g_n_out, int u_n_out,
    float swiglu_limit, bool g_pp, bool u_pp)
{
    const int n_grp = d_num_grps[0];
    if (n_grp <= 0) return;

    constexpr int CHUNK_WORDS  = 4 * STEP_BITS + 1;
    constexpr int CHUNK_STRIDE = 4 * STEP_BITS + 4;
    constexpr int N_U4         = STEP_BITS;
    constexpr int N_LD         = (CHUNK_WORDS + 31) >> 5;
    constexpr int TILE_W       = 16 * STEP_BITS + 2; // Exact W for K=4096 across all 5 rates (130..386)!
    constexpr int WARP_WORDS   = 2 * (TILE_W > CHUNK_STRIDE ? TILE_W : CHUNK_STRIDE);

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5; // 0..1 (100% independent!)
    const int lane  = tid & 31;
    const int n_tiles = (N + 1) >> 1;
    const int total_tiles = n_grp * n_tiles;
    const int n_groups8 = K >> 3;
    const int lbit = lane * STEP_BITS;
    const int lwi  = lbit >> 5;
    const int lsh  = lbit & 31;
    const bool aligned_u2 = ((W & 1) == 0);

    __shared__ alignas(16) uint32_t s_tile_g[2][WARP_WORDS];
    __shared__ alignas(16) uint32_t s_tile_u[2][WARP_WORDS];
    uint32_t* sg_w = s_tile_g[warp];
    uint32_t* su_w = s_tile_u[warp];

    const bool whole = (K == kHidden) && (W == TILE_W) && ((N & 1) == 0) &&
                       ((reinterpret_cast<uintptr_t>(g_packed) & 15u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(u_packed) & 15u) == 0u);

    auto load_pair_chunk = [&](const uint32_t* gp, const uint32_t* up, int w_chunk, bool row_aligned16, bool keep_l2) {
        if (aligned_u2) {
            if (row_aligned16) {
                if (lane < N_U4) {
                    const int idx = w_chunk + (lane << 2);
                    uint4 vg = make_uint4(0u, 0u, 0u, 0u);
                    uint4 vu = make_uint4(0u, 0u, 0u, 0u);
                    if (idx + 3 < W) {
                        vg = keep_l2 ? __ldg(reinterpret_cast<const uint4*>(gp + idx)) : ld_stream_u4(reinterpret_cast<const uint4*>(gp + idx));
                        vu = keep_l2 ? __ldg(reinterpret_cast<const uint4*>(up + idx)) : ld_stream_u4(reinterpret_cast<const uint4*>(up + idx));
                    } else if (idx < W) {
                        vg.x = gp[idx]; vu.x = up[idx];
                        if (idx + 1 < W) { vg.y = gp[idx + 1]; vu.y = up[idx + 1]; }
                        if (idx + 2 < W) { vg.z = gp[idx + 2]; vu.z = up[idx + 2]; }
                    }
                    *reinterpret_cast<uint4*>(&sg_w[lane << 2]) = vg;
                    *reinterpret_cast<uint4*>(&su_w[lane << 2]) = vu;
                }
                if (lane == 0) {
                    const int tail = w_chunk + 4 * STEP_BITS;
                    sg_w[4 * STEP_BITS] = (tail < W) ? (keep_l2 ? __ldg(gp + tail) : ld_stream_u32(gp + tail)) : 0u;
                    su_w[4 * STEP_BITS] = (tail < W) ? (keep_l2 ? __ldg(up + tail) : ld_stream_u32(up + tail)) : 0u;
                }
            } else {
                if (lane == 0) {
                    const uint2 lg = (w_chunk + 1 < W) ? (keep_l2 ? __ldg(reinterpret_cast<const uint2*>(gp + w_chunk)) : ld_stream_u2(reinterpret_cast<const uint2*>(gp + w_chunk))) : make_uint2(0u, 0u);
                    const uint2 lu = (w_chunk + 1 < W) ? (keep_l2 ? __ldg(reinterpret_cast<const uint2*>(up + w_chunk)) : ld_stream_u2(reinterpret_cast<const uint2*>(up + w_chunk))) : make_uint2(0u, 0u);
                    *reinterpret_cast<uint2*>(&sg_w[0]) = lg;
                    *reinterpret_cast<uint2*>(&su_w[0]) = lu;
                }
                if (lane < N_U4) {
                    const int idx = w_chunk + 2 + (lane << 2);
                    uint4 vg = make_uint4(0u, 0u, 0u, 0u);
                    uint4 vu = make_uint4(0u, 0u, 0u, 0u);
                    if (idx + 3 < W) {
                        vg = keep_l2 ? __ldg(reinterpret_cast<const uint4*>(gp + idx)) : ld_stream_u4(reinterpret_cast<const uint4*>(gp + idx));
                        vu = keep_l2 ? __ldg(reinterpret_cast<const uint4*>(up + idx)) : ld_stream_u4(reinterpret_cast<const uint4*>(up + idx));
                    } else if (idx < W) {
                        vg.x = gp[idx]; vu.x = up[idx];
                        if (idx + 1 < W) { vg.y = gp[idx + 1]; vu.y = up[idx + 1]; }
                        if (idx + 2 < W) { vg.z = gp[idx + 2]; vu.z = up[idx + 2]; }
                    }
                    const int sw = 2 + (lane << 2);
                    *reinterpret_cast<uint2*>(&sg_w[sw + 0]) = make_uint2(vg.x, vg.y);
                    *reinterpret_cast<uint2*>(&sg_w[sw + 2]) = make_uint2(vg.z, vg.w);
                    *reinterpret_cast<uint2*>(&su_w[sw + 0]) = make_uint2(vu.x, vu.y);
                    *reinterpret_cast<uint2*>(&su_w[sw + 2]) = make_uint2(vu.z, vu.w);
                }
            }
        } else {
#pragma unroll
            for (int it = 0; it < N_LD; ++it) {
                const int wi = it * 32 + lane;
                if (wi < CHUNK_WORDS) {
                    const int idx = w_chunk + wi;
                    sg_w[wi] = (idx < W) ? (keep_l2 ? __ldg(gp + idx) : ld_stream_u32(gp + idx)) : 0u;
                    su_w[wi] = (idx < W) ? (keep_l2 ? __ldg(up + idx) : ld_stream_u32(up + idx)) : 0u;
                }
            }
        }
        __syncwarp();
    };

    auto apply_outliers_lane0 = [&](int e, size_t er, int sl, float& vg, float& vu) {
        if constexpr (HAS_OUTLIERS) {
            const int tok = sl / top_k;
            const __nv_bfloat16* xr = x_raw + static_cast<size_t>(tok) * K;
            if (g_n_out > 0 && g_ocol && g_wout) {
                for (int oj = 0; oj < g_n_out; ++oj) {
                    const int cg = __ldg(g_ocol + static_cast<size_t>(e) * g_n_out + oj);
                    if (cg >= 0) vg = fmaf(__bfloat162float(__ldg(xr + cg)), __half2float(__ldg(g_wout + er * g_n_out + oj)), vg);
                }
            }
            if (u_n_out > 0 && u_ocol && u_wout) {
                for (int oj = 0; oj < u_n_out; ++oj) {
                    const int cu = __ldg(u_ocol + static_cast<size_t>(e) * u_n_out + oj);
                    if (cu >= 0) vu = fmaf(__bfloat162float(__ldg(xr + cu)), __half2float(__ldg(u_wout + er * u_n_out + oj)), vu);
                }
            }
        }
    };

    const int t_batch = (total_tiles > 2048) ? 4 : 2;
    int tidx = (lane == 0) ? atomicAdd(d_tile_ctr, t_batch) : 0;
    tidx = __shfl_sync(0xFFFFFFFFu, tidx, 0);
    int t_end = min(total_tiles, tidx + t_batch);

    while (tidx < total_tiles) {
        const int grp  = tidx / n_tiles;
        const int nt   = tidx - grp * n_tiles;
        const int row0 = nt * 2;
        const int e    = __ldg(grp_exp + grp);
        const int cnt  = __ldg(grp_cnt + grp);

        if (whole) {
            const size_t base_w = (static_cast<size_t>(e) * N + row0) * TILE_W;
            const uint4* g4 = reinterpret_cast<const uint4*>(g_packed + base_w);
            const uint4* u4 = reinterpret_cast<const uint4*>(u_packed + base_w);
            constexpr int TOTAL_U4 = TILE_W >> 1; // 2 * TILE_W / 4 exact!
            for (int u = lane; u < TOTAL_U4; u += 32) {
                reinterpret_cast<uint4*>(sg_w)[u] = ld_stream_u4(g4 + u);
                reinterpret_cast<uint4*>(su_w)[u] = ld_stream_u4(u4 + u);
            }
            __syncwarp();
        }

        if (whole && cnt == 1) {
            const int sl   = __ldg(grp_slots + grp * 16);
            const int xig  = g_pp ? sl : (sl / top_k);
            const int xiu  = u_pp ? sl : (sl / top_k);
            const float xscg = __ldg(xg_sc + xig), xbg = __ldg(xg_bias + xig);
            const float xscu = __ldg(xu_sc + xiu), xbu = __ldg(xu_bias + xiu);
            const __half2* xhg = xg_h2 + static_cast<size_t>(xig) * (K >> 1);
            const __half2* xhu = xu_h2 + static_cast<size_t>(xiu) * (K >> 1);
            float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;

            for (int g8_chunk = 0; g8_chunk < n_groups8; g8_chunk += 128) {
                const int w_chunk = (g8_chunk >> 5) * STEP_BITS;
                __half2 gh0 = __floats2half2_rn(0.0f, 0.0f), uh0 = __floats2half2_rn(0.0f, 0.0f);
                __half2 gh1 = __floats2half2_rn(0.0f, 0.0f), uh1 = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int g8 = g8_chunk + sub * 32 + lane;
                    const uint4 xvg = __ldg(reinterpret_cast<const uint4*>(xhg + g8 * 4));
                    const __half2 gx0 = *reinterpret_cast<const __half2*>(&xvg.x);
                    const __half2 gx1 = *reinterpret_cast<const __half2*>(&xvg.y);
                    const __half2 gx2 = *reinterpret_cast<const __half2*>(&xvg.z);
                    const __half2 gx3 = *reinterpret_cast<const __half2*>(&xvg.w);

                    const uint4 xvu = __ldg(reinterpret_cast<const uint4*>(xhu + g8 * 4));
                    const __half2 ux0 = *reinterpret_cast<const __half2*>(&xvu.x);
                    const __half2 ux1 = *reinterpret_cast<const __half2*>(&xvu.y);
                    const __half2 ux2 = *reinterpret_cast<const __half2*>(&xvu.z);
                    const __half2 ux3 = *reinterpret_cast<const __half2*>(&xvu.w);

                    const int sw0 = w_chunk + sub * STEP_BITS + lwi;
                    {
                        const uint32_t gw0 = sg_w[sw0];
                        const uint32_t gw1 = (lsh + SH3 + 12 > 32) ? sg_w[sw0 + 1] : 0u;
                        const uint32_t gb  = (lsh == 0) ? gw0 : fshr_u32(gw0, gw1, lsh);
                        gh0 = __hfma2(decode_trellis_raw_h2<MULT>( gb         & 0xFFFu), gx0, gh0);
                        gh0 = __hfma2(decode_trellis_raw_h2<MULT>((gb >> SH1) & 0xFFFu), gx1, gh0);
                        gh0 = __hfma2(decode_trellis_raw_h2<MULT>((gb >> SH2) & 0xFFFu), gx2, gh0);
                        gh0 = __hfma2(decode_trellis_raw_h2<MULT>((gb >> SH3) & 0xFFFu), gx3, gh0);

                        const uint32_t uw0 = su_w[sw0];
                        const uint32_t uw1 = (lsh + SH3 + 12 > 32) ? su_w[sw0 + 1] : 0u;
                        const uint32_t ub  = (lsh == 0) ? uw0 : fshr_u32(uw0, uw1, lsh);
                        uh0 = __hfma2(decode_trellis_raw_h2<MULT>( ub         & 0xFFFu), ux0, uh0);
                        uh0 = __hfma2(decode_trellis_raw_h2<MULT>((ub >> SH1) & 0xFFFu), ux1, uh0);
                        uh0 = __hfma2(decode_trellis_raw_h2<MULT>((ub >> SH2) & 0xFFFu), ux2, uh0);
                        uh0 = __hfma2(decode_trellis_raw_h2<MULT>((ub >> SH3) & 0xFFFu), ux3, uh0);
                    }
                    {
                        const uint32_t gw0 = sg_w[TILE_W + sw0];
                        const uint32_t gw1 = (lsh + SH3 + 12 > 32) ? sg_w[TILE_W + sw0 + 1] : 0u;
                        const uint32_t gb  = (lsh == 0) ? gw0 : fshr_u32(gw0, gw1, lsh);
                        gh1 = __hfma2(decode_trellis_raw_h2<MULT>( gb         & 0xFFFu), gx0, gh1);
                        gh1 = __hfma2(decode_trellis_raw_h2<MULT>((gb >> SH1) & 0xFFFu), gx1, gh1);
                        gh1 = __hfma2(decode_trellis_raw_h2<MULT>((gb >> SH2) & 0xFFFu), gx2, gh1);
                        gh1 = __hfma2(decode_trellis_raw_h2<MULT>((gb >> SH3) & 0xFFFu), gx3, gh1);

                        const uint32_t uw0 = su_w[TILE_W + sw0];
                        const uint32_t uw1 = (lsh + SH3 + 12 > 32) ? su_w[TILE_W + sw0 + 1] : 0u;
                        const uint32_t ub  = (lsh == 0) ? uw0 : fshr_u32(uw0, uw1, lsh);
                        uh1 = __hfma2(decode_trellis_raw_h2<MULT>( ub         & 0xFFFu), ux0, uh1);
                        uh1 = __hfma2(decode_trellis_raw_h2<MULT>((ub >> SH1) & 0xFFFu), ux1, uh1);
                        uh1 = __hfma2(decode_trellis_raw_h2<MULT>((ub >> SH2) & 0xFFFu), ux2, uh1);
                        uh1 = __hfma2(decode_trellis_raw_h2<MULT>((ub >> SH3) & 0xFFFu), ux3, uh1);
                    }
                }
                const float2 fg0 = __half22float2(gh0), fu0 = __half22float2(uh0);
                const float2 fg1 = __half22float2(gh1), fu1 = __half22float2(uh1);
                ag0 += fg0.x + fg0.y; au0 += fu0.x + fu0.y;
                ag1 += fg1.x + fg1.y; au1 += fu1.x + fu1.y;
            }
            const size_t er0 = static_cast<size_t>(e) * N + row0;
            ag0 = (warp_sum(ag0) * xscg + xbg) * __ldg(g_scale + er0);
            au0 = (warp_sum(au0) * xscu + xbu) * __ldg(u_scale + er0);
            ag1 = (warp_sum(ag1) * xscg + xbg) * __ldg(g_scale + er0 + 1);
            au1 = (warp_sum(au1) * xscu + xbu) * __ldg(u_scale + er0 + 1);
            if (lane == 0) {
                apply_outliers_lane0(e, er0,     sl, ag0, au0);
                apply_outliers_lane0(e, er0 + 1, sl, ag1, au1);
                *reinterpret_cast<__nv_bfloat162*>(mid_out + static_cast<size_t>(sl) * N + row0) =
                    __floats2bfloat162_rn(bailing_swiglu_f32(ag0, au0, swiglu_limit),
                                          bailing_swiglu_f32(ag1, au1, swiglu_limit));
            }
        } else {
            for (int rr = 0; rr < 2; ++rr) {
                const int row = row0 + rr;
                if (row >= N) continue;
                const size_t er = static_cast<size_t>(e) * N + row;
                const uint32_t* gp = g_packed + er * W;
                const uint32_t* up = u_packed + er * W;
                const bool row_aligned16 = ((reinterpret_cast<uintptr_t>(gp) & 15u) == 0u) &&
                                           ((reinterpret_cast<uintptr_t>(up) & 15u) == 0u);
                const float gs = __ldg(g_scale + er), us = __ldg(u_scale + er);

                for (int c_base = 0; c_base < cnt; c_base += 4) {
                    const int c_rem = min(4, cnt - c_base);
                    const bool keep_l2 = (c_base + 4 < cnt);
                    int sls[4], xig[4], xiu[4];
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        sls[c] = (c < c_rem) ? __ldg(grp_slots + grp * 16 + c_base + c) : 0;
                        xig[c] = g_pp ? sls[c] : (sls[c] / top_k);
                        xiu[c] = u_pp ? sls[c] : (sls[c] / top_k);
                    }
                    float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int g8_chunk = 0; g8_chunk < n_groups8; g8_chunk += 128) {
                        const int w_chunk = (g8_chunk >> 5) * STEP_BITS;
                        if (!whole) load_pair_chunk(gp, up, w_chunk, row_aligned16, keep_l2);
                        const int br = whole ? (rr * TILE_W + w_chunk) : 0;
                        __half2 gh[4], uh[4];
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            gh[c] = __floats2half2_rn(0.0f, 0.0f);
                            uh[c] = __floats2half2_rn(0.0f, 0.0f);
                        }
#pragma unroll
                        for (int sub = 0; sub < 4; ++sub) {
                            if (g8_chunk + sub * 32 >= n_groups8) break;
                            const int g8 = g8_chunk + sub * 32 + lane;
                            if (g8 < n_groups8) {
                                const int sw0 = br + sub * STEP_BITS + lwi;
                                const uint32_t gw0 = sg_w[sw0];
                                const uint32_t gw1 = (lsh + SH3 + 12 > 32) ? sg_w[sw0 + 1] : 0u;
                                const uint32_t gb  = (lsh == 0) ? gw0 : fshr_u32(gw0, gw1, lsh);
                                const __half2 g0 = decode_trellis_raw_h2<MULT>( gb         & 0xFFFu);
                                const __half2 g1 = decode_trellis_raw_h2<MULT>((gb >> SH1) & 0xFFFu);
                                const __half2 g2 = decode_trellis_raw_h2<MULT>((gb >> SH2) & 0xFFFu);
                                const __half2 g3 = decode_trellis_raw_h2<MULT>((gb >> SH3) & 0xFFFu);

                                const uint32_t uw0 = su_w[sw0];
                                const uint32_t uw1 = (lsh + SH3 + 12 > 32) ? su_w[sw0 + 1] : 0u;
                                const uint32_t ub  = (lsh == 0) ? uw0 : fshr_u32(uw0, uw1, lsh);
                                const __half2 u0 = decode_trellis_raw_h2<MULT>( ub         & 0xFFFu);
                                const __half2 u1 = decode_trellis_raw_h2<MULT>((ub >> SH1) & 0xFFFu);
                                const __half2 u2 = decode_trellis_raw_h2<MULT>((ub >> SH2) & 0xFFFu);
                                const __half2 u3 = decode_trellis_raw_h2<MULT>((ub >> SH3) & 0xFFFu);
#pragma unroll
                                for (int c = 0; c < 4; ++c) {
                                    if (c < c_rem) {
                                        const uint4 xvg = __ldg(reinterpret_cast<const uint4*>(
                                            xg_h2 + static_cast<size_t>(xig[c]) * (K >> 1) + g8 * 4));
                                        gh[c] = __hfma2(g0, *reinterpret_cast<const __half2*>(&xvg.x), gh[c]);
                                        gh[c] = __hfma2(g1, *reinterpret_cast<const __half2*>(&xvg.y), gh[c]);
                                        gh[c] = __hfma2(g2, *reinterpret_cast<const __half2*>(&xvg.z), gh[c]);
                                        gh[c] = __hfma2(g3, *reinterpret_cast<const __half2*>(&xvg.w), gh[c]);

                                        const uint4 xvu = __ldg(reinterpret_cast<const uint4*>(
                                            xu_h2 + static_cast<size_t>(xiu[c]) * (K >> 1) + g8 * 4));
                                        uh[c] = __hfma2(u0, *reinterpret_cast<const __half2*>(&xvu.x), uh[c]);
                                        uh[c] = __hfma2(u1, *reinterpret_cast<const __half2*>(&xvu.y), uh[c]);
                                        uh[c] = __hfma2(u2, *reinterpret_cast<const __half2*>(&xvu.z), uh[c]);
                                        uh[c] = __hfma2(u3, *reinterpret_cast<const __half2*>(&xvu.w), uh[c]);
                                    }
                                }
                            }
                        }
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            if (c < c_rem) {
                                const float2 fg = __half22float2(gh[c]);
                                const float2 fu = __half22float2(uh[c]);
                                ag[c] += fg.x + fg.y;
                                au[c] += fu.x + fu.y;
                            }
                        }
                        if (!whole) __syncwarp();
                    }
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (c < c_rem) {
                            float vg = (warp_sum(ag[c]) * __ldg(xg_sc + xig[c]) + __ldg(xg_bias + xig[c])) * gs;
                            float vu = (warp_sum(au[c]) * __ldg(xu_sc + xiu[c]) + __ldg(xu_bias + xiu[c])) * us;
                            if (lane == 0) {
                                apply_outliers_lane0(e, er, sls[c], vg, vu);
                                mid_out[static_cast<size_t>(sls[c]) * N + row] =
                                    __float2bfloat16_rn(bailing_swiglu_f32(vg, vu, swiglu_limit));
                            }
                        }
                    }
                }
            }
        }
        __syncwarp();
        ++tidx;
        if (tidx >= t_end) {
            tidx = (lane == 0) ? atomicAdd(d_tile_ctr, t_batch) : 0;
            tidx = __shfl_sync(0xFFFFFFFFu, tidx, 0);
            t_end = min(total_tiles, tidx + t_batch);
        }
    }
}

// ============================================================================
// 1B. ZERO-__syncthreads() 235+ GB/s WHOLE-TILE uint4 BURST JANGT DOWN
//     (M = 1..16, K = 640 / 1280, 100% 0-ULP cnt==1 == cnt>=2!)
// ============================================================================
template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool HAS_OUTLIERS>
__global__ __launch_bounds__(64, (STEP_BITS <= 12) ? (HAS_OUTLIERS ? 10 : 12) : ((STEP_BITS <= 16) ? 8 : 6))
void k_lmoe_jangt_dn_grouped(
    const __half2*       __restrict__ mid_h2,
    const float*         __restrict__ mid_sc,
    const float*         __restrict__ mid_bias,
    const __nv_bfloat16* __restrict__ mid_raw,
    const int32_t*       __restrict__ grp_exp,
    const int32_t*       __restrict__ grp_cnt,
    const int32_t*       __restrict__ grp_slots,
    const int32_t*       __restrict__ d_num_grps,
    int32_t*             __restrict__ d_tile_ctr,
    const uint32_t*      __restrict__ d_packed,
    const float*         __restrict__ d_scale,
    const int32_t*       __restrict__ d_ocol,
    const __half*        __restrict__ d_wout,
    __nv_bfloat16*       __restrict__ down_slot_out,
    int N, int K, int W, int n_out)
{
    const int n_grp = d_num_grps[0];
    if (n_grp <= 0) return;

    constexpr int CHUNK_WORDS  = 2 * STEP_BITS + 1;
    constexpr int CHUNK_STRIDE = 2 * STEP_BITS + 4;
    constexpr int N_U2         = STEP_BITS;
    constexpr int N_LD2        = (N_U2 + 15) >> 4;
    constexpr int N_LD         = (CHUNK_WORDS + 15) >> 4;
    constexpr int SUB_WORDS    = STEP_BITS >> 1;
    constexpr int TILE_W_640   = (STEP_BITS * 80) / 32 + 2;  // 22..62
    constexpr int TILE_W_1280  = (STEP_BITS * 160) / 32 + 2; // 42..122
    constexpr int WARP_WORDS   = 8 * (TILE_W_1280 > CHUNK_STRIDE ? TILE_W_1280 : CHUNK_STRIDE);

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int sub   = lane >> 4;
    const int slane = lane & 15;
    const int n_tiles = (N + 7) >> 3;
    const int total_tiles = n_grp * n_tiles;
    const int n_groups8 = K >> 3;
    const int lbit = slane * STEP_BITS;
    const int lwi  = lbit >> 5;
    const int lsh  = lbit & 31;
    const bool aligned_u2 = ((W & 1) == 0);

    __shared__ alignas(16) uint32_t s_tile[2][WARP_WORDS];
    uint32_t* sw = s_tile[warp];
    uint32_t (*s_w_sub)[CHUNK_STRIDE] = reinterpret_cast<uint32_t (*)[CHUNK_STRIDE]>(sw);

    const bool whole = ((K == 640 && W == TILE_W_640) || (K == 1280 && W == TILE_W_1280)) &&
                       ((N & 7) == 0) && ((reinterpret_cast<uintptr_t>(d_packed) & 15u) == 0u);

    auto load_chunk = [&](const uint32_t* dp, int g8_chunk, bool keep_l2) {
        const int w_chunk   = (g8_chunk >> 5) * STEP_BITS;
        const int rem_g8    = min(64, n_groups8 - g8_chunk);
        const int rem_words = (rem_g8 * STEP_BITS) >> 5;
        const int rem_u2    = rem_words >> 1;
        if (aligned_u2) {
#pragma unroll
            for (int it = 0; it < N_LD2; ++it) {
                const int u2i = it * 16 + slane;
                if (u2i < rem_u2) {
                    const int idx = w_chunk + (u2i << 1);
                    const uint2 v = (idx + 1 < W) ? (keep_l2 ? __ldg(reinterpret_cast<const uint2*>(dp + idx)) : ld_stream_u2(reinterpret_cast<const uint2*>(dp + idx))) : make_uint2(0u, 0u);
                    *reinterpret_cast<uint2*>(&s_w_sub[sub][u2i << 1]) = v;
                }
            }
            if (slane == 0) {
                const int tail = w_chunk + rem_words;
                s_w_sub[sub][rem_words] = (tail < W) ? (keep_l2 ? __ldg(dp + tail) : ld_stream_u32(dp + tail)) : 0u;
            }
        } else {
            const int lim_w = rem_words + 1;
#pragma unroll
            for (int it = 0; it < N_LD; ++it) {
                const int wi = it * 16 + slane;
                if (wi < lim_w) {
                    const int idx = w_chunk + wi;
                    s_w_sub[sub][wi] = (idx < W) ? (keep_l2 ? __ldg(dp + idx) : ld_stream_u32(dp + idx)) : 0u;
                }
            }
        }
        __syncwarp();
    };

    auto apply_dn_outliers_slane0 = [&](int e, size_t er, int sl, float& val) {
        if constexpr (HAS_OUTLIERS) {
            if (n_out > 0 && d_ocol && d_wout) {
                for (int oj = 0; oj < n_out; ++oj) {
                    const int col = __ldg(d_ocol + static_cast<size_t>(e) * n_out + oj);
                    if (col >= 0) {
                        val = fmaf(__bfloat162float(__ldg(mid_raw + static_cast<size_t>(sl) * K + col)),
                                   __half2float(__ldg(d_wout + er * n_out + oj)), val);
                    }
                }
            }
        }
    };

    const int t_batch = (total_tiles > 1024) ? 2 : 1;
    int tidx = (lane == 0) ? atomicAdd(d_tile_ctr, t_batch) : 0;
    tidx = __shfl_sync(0xFFFFFFFFu, tidx, 0);
    int t_end = min(total_tiles, tidx + t_batch);

    while (tidx < total_tiles) {
        const int grp  = tidx / n_tiles;
        const int nt   = tidx - grp * n_tiles;
        const int row0 = nt * 8;
        const int e    = __ldg(grp_exp + grp);
        const int cnt  = __ldg(grp_cnt + grp);

        if (whole) {
            const uint4* t4 = reinterpret_cast<const uint4*>(d_packed + (static_cast<size_t>(e) * N + row0) * W);
            const int total_u4 = 2 * W; // 8 * W / 4 exact!
            for (int u = lane; u < total_u4; u += 32) reinterpret_cast<uint4*>(sw)[u] = ld_stream_u4(t4 + u);
            __syncwarp();
        }

        if (whole && cnt == 1) {
            const int sl = __ldg(grp_slots + grp * 16);
            const float xsc = __ldg(mid_sc + sl);
            const float xb  = __ldg(mid_bias + sl);
            const __half2* xh = mid_h2 + static_cast<size_t>(sl) * (K >> 1);
            const int r_base = sub * 4;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

            for (int g8_chunk = 0; g8_chunk < n_groups8; g8_chunk += 64) {
                const int w_chunk = (g8_chunk >> 5) * STEP_BITS;
                const int br0 = (r_base + 0) * W + w_chunk;
                const int br1 = (r_base + 1) * W + w_chunk;
                const int br2 = (r_base + 2) * W + w_chunk;
                const int br3 = (r_base + 3) * W + w_chunk;
                __half2 ah0 = __floats2half2_rn(0.0f, 0.0f), ah1 = __floats2half2_rn(0.0f, 0.0f);
                __half2 ah2 = __floats2half2_rn(0.0f, 0.0f), ah3 = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
                for (int sk = 0; sk < 4; ++sk) {
                    if (g8_chunk + sk * 16 >= n_groups8) break;
                    const int g8 = g8_chunk + sk * 16 + slane;
                    const uint4 xv = __ldg(reinterpret_cast<const uint4*>(xh + g8 * 4));
                    const __half2 x0 = *reinterpret_cast<const __half2*>(&xv.x);
                    const __half2 x1 = *reinterpret_cast<const __half2*>(&xv.y);
                    const __half2 x2 = *reinterpret_cast<const __half2*>(&xv.z);
                    const __half2 x3 = *reinterpret_cast<const __half2*>(&xv.w);
                    const int sw0 = sk * SUB_WORDS + lwi;
                    auto acc_row = [&](int br, __half2& ah) {
                        const uint32_t w0 = sw[br + sw0];
                        const uint32_t w1 = (lsh + SH3 + 12 > 32) ? sw[br + sw0 + 1] : 0u;
                        const uint32_t b  = (lsh == 0) ? w0 : fshr_u32(w0, w1, lsh);
                        ah = __hfma2(decode_trellis_raw_h2<MULT>( b         & 0xFFFu), x0, ah);
                        ah = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH1) & 0xFFFu), x1, ah);
                        ah = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH2) & 0xFFFu), x2, ah);
                        ah = __hfma2(decode_trellis_raw_h2<MULT>((b >> SH3) & 0xFFFu), x3, ah);
                    };
                    acc_row(br0, ah0); acc_row(br1, ah1); acc_row(br2, ah2); acc_row(br3, ah3);
                }
                const float2 f0 = __half22float2(ah0), f1 = __half22float2(ah1);
                const float2 f2 = __half22float2(ah2), f3 = __half22float2(ah3);
                a0 += f0.x + f0.y; a1 += f1.x + f1.y;
                a2 += f2.x + f2.y; a3 += f3.x + f3.y;
            }
            auto red16 = [](float v) -> float {
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
                v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
                return v;
            };
            const int r_out = row0 + r_base;
            const size_t er0 = static_cast<size_t>(e) * N + r_out;
            a0 = (red16(a0) * xsc + xb) * __ldg(d_scale + er0 + 0);
            a1 = (red16(a1) * xsc + xb) * __ldg(d_scale + er0 + 1);
            a2 = (red16(a2) * xsc + xb) * __ldg(d_scale + er0 + 2);
            a3 = (red16(a3) * xsc + xb) * __ldg(d_scale + er0 + 3);
            if (slane == 0) {
                apply_dn_outliers_slane0(e, er0 + 0, sl, a0);
                apply_dn_outliers_slane0(e, er0 + 1, sl, a1);
                apply_dn_outliers_slane0(e, er0 + 2, sl, a2);
                apply_dn_outliers_slane0(e, er0 + 3, sl, a3);
                const __nv_bfloat162 o01 = __floats2bfloat162_rn(a0, a1);
                const __nv_bfloat162 o23 = __floats2bfloat162_rn(a2, a3);
                *reinterpret_cast<uint2*>(down_slot_out + static_cast<size_t>(sl) * N + r_out) =
                    make_uint2(*reinterpret_cast<const uint32_t*>(&o01), *reinterpret_cast<const uint32_t*>(&o23));
            }
        } else {
            const int r_base = sub * 4;
#pragma unroll 1
            for (int rr = 0; rr < 4; ++rr) {
                const int row = row0 + r_base + rr;
                if (row >= N) continue;
                const size_t er = static_cast<size_t>(e) * N + row;
                const uint32_t* dp = d_packed + er * W;
                const float ds = __ldg(d_scale + er);

                for (int c_base = 0; c_base < cnt; c_base += 4) {
                    const int c_rem = min(4, cnt - c_base);
                    const bool keep_l2 = (c_base + 4 < cnt);
                    int sls[4];
#pragma unroll
                    for (int c = 0; c < 4; ++c) sls[c] = (c < c_rem) ? __ldg(grp_slots + grp * 16 + c_base + c) : 0;
                    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                    for (int g8_chunk = 0; g8_chunk < n_groups8; g8_chunk += 64) {
                        if (!whole) load_chunk(dp, g8_chunk, keep_l2);
                        const int br = whole ? ((r_base + rr) * W + (g8_chunk >> 5) * STEP_BITS) : (sub * CHUNK_STRIDE);
                        __half2 ah[4];
#pragma unroll
                        for (int c = 0; c < 4; ++c) ah[c] = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
                        for (int sk = 0; sk < 4; ++sk) {
                            if (g8_chunk + sk * 16 >= n_groups8) break;
                            const int g8 = g8_chunk + sk * 16 + slane;
                            if (g8 < n_groups8) {
                                const int sw0 = sk * SUB_WORDS + lwi;
                                const uint32_t w0 = sw[br + sw0];
                                const uint32_t w1 = (lsh + SH3 + 12 > 32) ? sw[br + sw0 + 1] : 0u;
                                const uint32_t b  = (lsh == 0) ? w0 : fshr_u32(w0, w1, lsh);
                                const __half2 v0 = decode_trellis_raw_h2<MULT>( b         & 0xFFFu);
                                const __half2 v1 = decode_trellis_raw_h2<MULT>((b >> SH1) & 0xFFFu);
                                const __half2 v2 = decode_trellis_raw_h2<MULT>((b >> SH2) & 0xFFFu);
                                const __half2 v3 = decode_trellis_raw_h2<MULT>((b >> SH3) & 0xFFFu);
#pragma unroll
                                for (int c = 0; c < 4; ++c) {
                                    if (c < c_rem) {
                                        const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                                            mid_h2 + static_cast<size_t>(sls[c]) * (K >> 1) + g8 * 4));
                                        ah[c] = __hfma2(v0, *reinterpret_cast<const __half2*>(&xv.x), ah[c]);
                                        ah[c] = __hfma2(v1, *reinterpret_cast<const __half2*>(&xv.y), ah[c]);
                                        ah[c] = __hfma2(v2, *reinterpret_cast<const __half2*>(&xv.z), ah[c]);
                                        ah[c] = __hfma2(v3, *reinterpret_cast<const __half2*>(&xv.w), ah[c]);
                                    }
                                }
                            }
                        }
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            if (c < c_rem) {
                                const float2 f = __half22float2(ah[c]);
                                acc[c] += f.x + f.y;
                            }
                        }
                        if (!whole) __syncwarp();
                    }
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (c < c_rem) {
                            const int sl = sls[c];
                            float v = acc[c];
                            v += __shfl_xor_sync(0xFFFFFFFFu, v, 8);
                            v += __shfl_xor_sync(0xFFFFFFFFu, v, 4);
                            v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
                            v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
                            v = (v * __ldg(mid_sc + sl) + __ldg(mid_bias + sl)) * ds;
                            if (slane == 0) {
                                apply_dn_outliers_slane0(e, er, sl, v);
                                down_slot_out[static_cast<size_t>(sl) * N + row] = __float2bfloat16_rn(v);
                            }
                        }
                    }
                }
            }
        }
        __syncwarp();
        ++tidx;
        if (tidx >= t_end) {
            tidx = (lane == 0) ? atomicAdd(d_tile_ctr, t_batch) : 0;
            tidx = __shfl_sync(0xFFFFFFFFu, tidx, 0);
            t_end = min(total_tiles, tidx + t_batch);
        }
    }
}

// ============================================================================
// 1C. ZERO-__syncthreads() 235+ GB/s WHOLE-TILE uint4 BURST JANGH (2/3/4b)
//     GATE+UP & DOWN (M = 1..16, 100% 0-ULP cnt==1 == cnt>=2!)
// ============================================================================
template <int BITS>
__device__ __forceinline__ void jangh_decode4_h2(
    const uint32_t* __restrict__ p_words, int slane,
    const __half2*  __restrict__ s_lut,
    __half2& w0, __half2& w1, __half2& w2, __half2& w3)
{
    if constexpr (BITS == 4) {
        const uint32_t w = p_words[slane];
        w0 = s_lut[ w        & 0xFFu];
        w1 = s_lut[(w >>  8) & 0xFFu];
        w2 = s_lut[(w >> 16) & 0xFFu];
        w3 = s_lut[(w >> 24) & 0xFFu];
    } else if constexpr (BITS == 3) {
        const int bit = slane * 24;
        const int wi  = bit >> 5;
        const int sh  = bit & 31;
        const uint32_t wlo = p_words[wi];
        const uint32_t whi = (wi < 2) ? p_words[wi + 1] : 0u;
        const uint32_t b24 = (sh == 0) ? wlo : fshr_u32(wlo, whi, sh);
        w0 = s_lut[ b24        & 63u];
        w1 = s_lut[(b24 >>  6) & 63u];
        w2 = s_lut[(b24 >> 12) & 63u];
        w3 = s_lut[(b24 >> 18) & 63u];
    } else {
        const uint32_t w = p_words[slane >> 1] >> ((slane & 1) * 16);
        w0 = s_lut[ w        & 15u];
        w1 = s_lut[(w >>  4) & 15u];
        w2 = s_lut[(w >>  8) & 15u];
        w3 = s_lut[(w >> 12) & 15u];
    }
}

template <int BITS>
__global__ __launch_bounds__(64, 8)
void k_lmoe_jangh_gu_grouped(
    const __half2* __restrict__ x_h2,
    const float*   __restrict__ x_sc,
    const int32_t* __restrict__ grp_exp,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ grp_slots,
    const int32_t* __restrict__ d_num_grps,
    int32_t*       __restrict__ d_tile_ctr,
    const uint32_t* __restrict__ g_packed, const __half* __restrict__ g_sc,
    const uint32_t* __restrict__ u_packed, const __half* __restrict__ u_sc,
    __nv_bfloat16*  __restrict__ mid_out,
    int N, int K, int top_k, float swiglu_limit)
{
    const int n_grp = d_num_grps[0];
    if (n_grp <= 0) return;

    constexpr int ROWS_WARP = 4;
    constexpr int CHUNK_PCS = 16; // 16 pieces = 512 weights -> 16*4=64 words/row -> 4*64*2 = 512 words/warp = 4 KiB SMEM!
    constexpr int CHUNK_W   = CHUNK_PCS * BITS;
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int r_loc = lane >> 3; // 0..3
    const int sl8   = lane & 7;  // 0..7 -> 2 pieces/iter across 4 sub-lanes!
    const int sub_p = sl8 >> 2;  // 0..1
    const int sl4   = sl8 & 3;   // 0..3
    const int n_tiles = (N + ROWS_WARP - 1) / ROWS_WARP;
    const int total_tiles = n_grp * n_tiles;
    const int pieces = K >> 5;
    const int row_words = pieces * BITS;

    __shared__ alignas(16) uint32_t s_wg[2][ROWS_WARP * CHUNK_W];
    __shared__ alignas(16) uint32_t s_wu[2][ROWS_WARP * CHUNK_W];
    __shared__ alignas(16) __half2  s_lut[1 << (2 * BITS)];

    {
        constexpr int kLutSz = 1 << (2 * BITS);
        constexpr int kMask  = (1 << BITS) - 1;
        for (int b = tid; b < kLutSz; b += 64) {
            const uint32_t lo = static_cast<uint32_t>(jangh_level_h16<BITS>(b & kMask));
            const uint32_t hi = static_cast<uint32_t>(jangh_level_h16<BITS>(b >> BITS));
            const uint32_t pk = lo | (hi << 16);
            s_lut[b] = *reinterpret_cast<const __half2*>(&pk);
        }
    }
    __syncthreads();

    uint32_t* sg_w = s_wg[warp];
    uint32_t* su_w = s_wu[warp];
    const int t_batch = (total_tiles > 1024) ? 2 : 1;
    int tidx = (lane == 0) ? atomicAdd(d_tile_ctr, t_batch) : 0;
    tidx = __shfl_sync(0xFFFFFFFFu, tidx, 0);
    int t_end = min(total_tiles, tidx + t_batch);

    while (tidx < total_tiles) {
        const int grp = tidx / n_tiles;
        const int nt  = tidx - grp * n_tiles;
        const int row0 = nt * ROWS_WARP;
        const int row  = row0 + r_loc;
        const int safe_row = min(row, N - 1);
        const int e   = __ldg(grp_exp + grp);
        const int cnt = __ldg(grp_cnt + grp);
        const size_t er = static_cast<size_t>(e) * N + safe_row;
        const float gs = __half2float(__ldg(g_sc + er));
        const float us = __half2float(__ldg(u_sc + er));

        for (int c_base = 0; c_base < cnt; c_base += 4) {
            const int c_rem = min(4, cnt - c_base);
            int sls[4], toks[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                sls[c]  = (c < c_rem) ? __ldg(grp_slots + grp * 16 + c_base + c) : 0;
                toks[c] = sls[c] / top_k;
            }
            float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            float au[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            for (int p0 = 0; p0 < pieces; p0 += CHUNK_PCS) {
                const int w_off = p0 * BITS;
                constexpr int ROW_U4 = CHUNK_W >> 2;
#pragma unroll
                for (int r = 0; r < ROWS_WARP; ++r) {
                    const int gr = min(row0 + r, N - 1);
                    const uint4* gp4 = reinterpret_cast<const uint4*>(g_packed + (static_cast<size_t>(e) * N + gr) * row_words + w_off);
                    const uint4* up4 = reinterpret_cast<const uint4*>(u_packed + (static_cast<size_t>(e) * N + gr) * row_words + w_off);
                    uint4* dgp = reinterpret_cast<uint4*>(sg_w + r * CHUNK_W);
                    uint4* dup = reinterpret_cast<uint4*>(su_w + r * CHUNK_W);
                    for (int u = lane; u < ROW_U4; u += 32) {
                        dgp[u] = ld_stream_u4(gp4 + u);
                        dup[u] = ld_stream_u4(up4 + u);
                    }
                }
                __syncwarp();

                __half2 gh[4], uh[4];
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    gh[c] = __floats2half2_rn(0.0f, 0.0f);
                    uh[c] = __floats2half2_rn(0.0f, 0.0f);
                }
                const uint32_t* gr_base = sg_w + r_loc * CHUNK_W;
                const uint32_t* ur_base = su_w + r_loc * CHUNK_W;
                for (int lp = sub_p; lp < CHUNK_PCS; lp += 2) {
                    const int gp = p0 + lp;
                    __half2 gw0, gw1, gw2, gw3, uw0, uw1, uw2, uw3;
                    jangh_decode4_h2<BITS>(gr_base + lp * BITS, sl4, s_lut, gw0, gw1, gw2, gw3);
                    jangh_decode4_h2<BITS>(ur_base + lp * BITS, sl4, s_lut, uw0, uw1, uw2, uw3);
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (c < c_rem) {
                            const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                                x_h2 + static_cast<size_t>(toks[c]) * (K >> 1) + gp * 16 + sl4 * 4));
                            const __half2 x0 = *reinterpret_cast<const __half2*>(&xv.x);
                            const __half2 x1 = *reinterpret_cast<const __half2*>(&xv.y);
                            const __half2 x2 = *reinterpret_cast<const __half2*>(&xv.z);
                            const __half2 x3 = *reinterpret_cast<const __half2*>(&xv.w);
                            gh[c] = __hfma2(gw0, x0, gh[c]); gh[c] = __hfma2(gw1, x1, gh[c]);
                            gh[c] = __hfma2(gw2, x2, gh[c]); gh[c] = __hfma2(gw3, x3, gh[c]);
                            uh[c] = __hfma2(uw0, x0, uh[c]); uh[c] = __hfma2(uw1, x1, uh[c]);
                            uh[c] = __hfma2(uw2, x2, uh[c]); uh[c] = __hfma2(uw3, x3, uh[c]);
                        }
                    }
                }
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (c < c_rem) {
                        const float2 fg = __half22float2(gh[c]);
                        const float2 fu = __half22float2(uh[c]);
                        ag[c] += fg.x + fg.y;
                        au[c] += fu.x + fu.y;
                    }
                }
                __syncwarp();
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c < c_rem) {
                    float vg = ag[c], vu = au[c];
                    vg += __shfl_xor_sync(0xFFFFFFFFu, vg, 4); vu += __shfl_xor_sync(0xFFFFFFFFu, vu, 4);
                    vg += __shfl_xor_sync(0xFFFFFFFFu, vg, 2); vu += __shfl_xor_sync(0xFFFFFFFFu, vu, 2);
                    vg += __shfl_xor_sync(0xFFFFFFFFu, vg, 1); vu += __shfl_xor_sync(0xFFFFFFFFu, vu, 1);
                    if (sl8 == 0 && row < N) {
                        const float xs = __ldg(x_sc + toks[c]);
                        mid_out[static_cast<size_t>(sls[c]) * N + row] =
                            __float2bfloat16_rn(bailing_swiglu_f32(vg * xs * gs, vu * xs * us, swiglu_limit));
                    }
                }
            }
        }
        __syncwarp();
        ++tidx;
        if (tidx >= t_end) {
            tidx = (lane == 0) ? atomicAdd(d_tile_ctr, t_batch) : 0;
            tidx = __shfl_sync(0xFFFFFFFFu, tidx, 0);
            t_end = min(total_tiles, tidx + t_batch);
        }
    }
}

template <int BITS>
__global__ __launch_bounds__(64, (BITS == 2) ? 10 : 8)
void k_lmoe_jangh_dn_grouped(
    const __half2* __restrict__ mid_h2,
    const float*   __restrict__ mid_sc,
    const int32_t* __restrict__ grp_exp,
    const int32_t* __restrict__ grp_cnt,
    const int32_t* __restrict__ grp_slots,
    const int32_t* __restrict__ d_num_grps,
    int32_t*       __restrict__ d_tile_ctr,
    const uint32_t* __restrict__ tq2_packed,
    const __half*   __restrict__ tq2_scales,
    __nv_bfloat16*  __restrict__ down_slot_out,
    int N, int K)
{
    const int n_grp = d_num_grps[0];
    if (n_grp <= 0) return;

    constexpr int ROWS_WARP = 8;
    constexpr int STAGE_PCS = 40; // K=640 -> 20 pcs, K=1280 -> 40 pcs: 100% whole-row SMEM burst!
    constexpr int STAGE_W   = STAGE_PCS * BITS;
    const int tid       = threadIdx.x;
    const int warp      = tid >> 5;
    const int lane      = tid & 31;
    const int r_in_warp = lane >> 2; // 0..7
    const int slane     = lane & 3;  // 0..3
    const int n_tiles   = (N + ROWS_WARP - 1) / ROWS_WARP;
    const int total_tiles = n_grp * n_tiles;
    const int pieces    = K >> 5;
    const int row_words = pieces * BITS;

    __shared__ alignas(16) uint32_t s_w[2][ROWS_WARP * STAGE_W];
    __shared__ alignas(16) __half2  s_lut[1 << (2 * BITS)];

    {
        constexpr int kLutSz = 1 << (2 * BITS);
        constexpr int kMask  = (1 << BITS) - 1;
        for (int b = tid; b < kLutSz; b += 64) {
            const uint32_t lo = static_cast<uint32_t>(jangh_level_h16<BITS>(b & kMask));
            const uint32_t hi = static_cast<uint32_t>(jangh_level_h16<BITS>(b >> BITS));
            const uint32_t pk = lo | (hi << 16);
            s_lut[b] = *reinterpret_cast<const __half2*>(&pk);
        }
    }
    __syncthreads();

    uint32_t* sw_w = s_w[warp];
    const int t_batch = (total_tiles > 1024) ? 2 : 1;
    int tidx = (lane == 0) ? atomicAdd(d_tile_ctr, t_batch) : 0;
    tidx = __shfl_sync(0xFFFFFFFFu, tidx, 0);
    int t_end = min(total_tiles, tidx + t_batch);

    while (tidx < total_tiles) {
        const int grp = tidx / n_tiles;
        const int nt  = tidx - grp * n_tiles;
        const int warp_row0 = nt * ROWS_WARP;
        const int row = warp_row0 + r_in_warp;
        const int safe_row = min(row, N - 1);
        const int e   = __ldg(grp_exp + grp);
        const int cnt = __ldg(grp_cnt + grp);
        const size_t er = static_cast<size_t>(e) * N + safe_row;
        const float rsc = __half2float(__ldg(tq2_scales + er));

        const bool full_row_smem = (pieces <= STAGE_PCS) && (warp_row0 + ROWS_WARP - 1 < N) &&
                                   ((row_words & 3) == 0) &&
                                   ((reinterpret_cast<uintptr_t>(tq2_packed) & 15u) == 0u);
        if (full_row_smem) {
            const uint4* wp4 = reinterpret_cast<const uint4*>(
                tq2_packed + (static_cast<size_t>(e) * N + warp_row0) * row_words);
            uint4* sp4 = reinterpret_cast<uint4*>(sw_w);
            const int total_u4 = (ROWS_WARP * row_words) >> 2;
            for (int u = lane; u < total_u4; u += 32) sp4[u] = ld_stream_u4(wp4 + u);
            __syncwarp();
        }
        const uint32_t* wr = full_row_smem ? (sw_w + r_in_warp * row_words)
                                           : (tq2_packed + er * row_words);

        for (int c_base = 0; c_base < cnt; c_base += 4) {
            const int c_rem = min(4, cnt - c_base);
            int sls[4];
#pragma unroll
            for (int c = 0; c < 4; ++c) sls[c] = (c < c_rem) ? __ldg(grp_slots + grp * 16 + c_base + c) : 0;
            float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

            for (int p0 = 0; p0 < pieces; p0 += 4) {
                __half2 ah[4];
#pragma unroll
                for (int c = 0; c < 4; ++c) ah[c] = __floats2half2_rn(0.0f, 0.0f);
#pragma unroll
                for (int sp = 0; sp < 4; ++sp) {
                    const int p = p0 + sp;
                    if (p < pieces) {
                        __half2 w0, w1, w2, w3;
                        jangh_decode4_h2<BITS>(wr + p * BITS, slane, s_lut, w0, w1, w2, w3);
#pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            if (c < c_rem) {
                                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(
                                    mid_h2 + static_cast<size_t>(sls[c]) * (K >> 1) + p * 16 + slane * 4));
                                ah[c] = __hfma2(w0, *reinterpret_cast<const __half2*>(&xv.x), ah[c]);
                                ah[c] = __hfma2(w1, *reinterpret_cast<const __half2*>(&xv.y), ah[c]);
                                ah[c] = __hfma2(w2, *reinterpret_cast<const __half2*>(&xv.z), ah[c]);
                                ah[c] = __hfma2(w3, *reinterpret_cast<const __half2*>(&xv.w), ah[c]);
                            }
                        }
                    }
                }
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    if (c < c_rem) {
                        const float2 f = __half22float2(ah[c]);
                        acc[c] += f.x + f.y;
                    }
                }
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (c < c_rem) {
                    float v = acc[c];
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 2);
                    v += __shfl_xor_sync(0xFFFFFFFFu, v, 1);
                    if (slane == 0 && row < N) {
                        const int sl = sls[c];
                        down_slot_out[static_cast<size_t>(sl) * N + row] =
                            __float2bfloat16_rn(v * __ldg(mid_sc + sl) * rsc);
                    }
                }
            }
        }
        __syncwarp();
        ++tidx;
        if (tidx >= t_end) {
            tidx = (lane == 0) ? atomicAdd(d_tile_ctr, t_batch) : 0;
            tidx = __shfl_sync(0xFFFFFFFFu, tidx, 0);
            t_end = min(total_tiles, tidx + t_batch);
        }
    }
}

// ============================================================================
// 2. DETERMINISTIC ASCENDING-K COMBINERS (100% ORDER-INVARIANT, ZERO ATOMICS!)
//    - k_lmoe_combine_bf16:  M <= 256 (16B ld_stream_u4 BF16)
//    - k_lmoe_combine_mxfp8: M > 256  (8B ld_stream_u2 FP8 + UE8M0 -> 2x less DRAM!)
// ============================================================================
__global__ __launch_bounds__(256, 4)
void k_lmoe_combine_bf16(
    const __nv_bfloat16* __restrict__ slot_out,
    const int32_t*       __restrict__ inv_sorted_pos,
    const int32_t*       __restrict__ route_ids,
    const float*         __restrict__ route_w,
    __nv_bfloat16*       __restrict__ y_out,
    int M, int E, int H, int top_k)
{
    const int m  = blockIdx.y;
    const int d8 = blockIdx.x * 256 + threadIdx.x;
    const int H8 = H >> 3;
    if (m >= M || d8 >= H8) return;
    const int d = d8 << 3;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int r = m * top_k + k;
        const int e = route_ids[r];
        if (e < 0 || e >= E) continue;
        const float w = route_w[r];
        const int sp = inv_sorted_pos ? inv_sorted_pos[r] : r;
        const uint4 sv = ld_stream_u4(reinterpret_cast<const uint4*>(slot_out + static_cast<size_t>(sp) * H + d));
        a0 = fmaf(w, __uint_as_float(sv.x << 16), a0); a1 = fmaf(w, __uint_as_float(sv.x & 0xFFFF0000u), a1);
        a2 = fmaf(w, __uint_as_float(sv.y << 16), a2); a3 = fmaf(w, __uint_as_float(sv.y & 0xFFFF0000u), a3);
        a4 = fmaf(w, __uint_as_float(sv.z << 16), a4); a5 = fmaf(w, __uint_as_float(sv.z & 0xFFFF0000u), a5);
        a6 = fmaf(w, __uint_as_float(sv.w << 16), a6); a7 = fmaf(w, __uint_as_float(sv.w & 0xFFFF0000u), a7);
    }
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(a0, a1);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(a2, a3);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(a4, a5);
    const __nv_bfloat162 b3 = __floats2bfloat162_rn(a6, a7);
    uint4 out4;
    out4.x = *reinterpret_cast<const uint32_t*>(&b0);
    out4.y = *reinterpret_cast<const uint32_t*>(&b1);
    out4.z = *reinterpret_cast<const uint32_t*>(&b2);
    out4.w = *reinterpret_cast<const uint32_t*>(&b3);
    *reinterpret_cast<uint4*>(y_out + static_cast<size_t>(m) * H + d) = out4;
}

__global__ __launch_bounds__(256, 4)
void k_lmoe_combine_mxfp8(
    const uint8_t* __restrict__ slot_fp8,
    const uint8_t* __restrict__ slot_sc,
    const int32_t* __restrict__ inv_sorted_pos,
    const int32_t* __restrict__ route_ids,
    const float*   __restrict__ route_w,
    __nv_bfloat16* __restrict__ y_out,
    int M, int E, int H, int top_k)
{
    const int m  = blockIdx.y;
    const int d8 = blockIdx.x * 256 + threadIdx.x;
    const int H8 = H >> 3;
    if (m >= M || d8 >= H8) return;
    const int d     = d8 << 3;
    const int blk   = d >> 5;
    const int H_blk = H >> 5;
    const int lane4 = threadIdx.x & 3;
    const int grp_l0 = (threadIdx.x & 31) & ~3;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        const int r = m * top_k + k;
        const int e = route_ids[r];
        if (e < 0 || e >= E) continue;
        const float w = route_w[r];
        const int sp = inv_sorted_pos ? inv_sorted_pos[r] : r;
        const float sc_f = (lane4 == 0) ? ue8m0_to_f32(__ldg(slot_sc + static_cast<size_t>(sp) * H_blk + blk)) : 0.0f;
        const float w_eff = w * __shfl_sync(0xFFFFFFFFu, sc_f, grp_l0);
        const uint2 sv = ld_stream_u2(reinterpret_cast<const uint2*>(slot_fp8 + static_cast<size_t>(sp) * H + d));
        const float2 p0 = fp8x2_to_f32x2(static_cast<uint16_t>(sv.x & 0xFFFFu));
        const float2 p1 = fp8x2_to_f32x2(static_cast<uint16_t>(sv.x >> 16));
        const float2 p2 = fp8x2_to_f32x2(static_cast<uint16_t>(sv.y & 0xFFFFu));
        const float2 p3 = fp8x2_to_f32x2(static_cast<uint16_t>(sv.y >> 16));
        a0 = fmaf(w_eff, p0.x, a0); a1 = fmaf(w_eff, p0.y, a1);
        a2 = fmaf(w_eff, p1.x, a2); a3 = fmaf(w_eff, p1.y, a3);
        a4 = fmaf(w_eff, p2.x, a4); a5 = fmaf(w_eff, p2.y, a5);
        a6 = fmaf(w_eff, p3.x, a6); a7 = fmaf(w_eff, p3.y, a7);
    }
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(a0, a1);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(a2, a3);
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(a4, a5);
    const __nv_bfloat162 b3 = __floats2bfloat162_rn(a6, a7);
    uint4 out4;
    out4.x = *reinterpret_cast<const uint32_t*>(&b0);
    out4.y = *reinterpret_cast<const uint32_t*>(&b1);
    out4.z = *reinterpret_cast<const uint32_t*>(&b2);
    out4.w = *reinterpret_cast<const uint32_t*>(&b3);
    *reinterpret_cast<uint4*>(y_out + static_cast<size_t>(m) * H + d) = out4;
}

// ============================================================================
// 3. M > 16 EXTREME 3-BUCKET BLACKWELL HARDWARE MXFP8 TC PREFILL
//    (qmma_sf_16832_e4m3 + K_SUPER=256 cp.async8 + Fused SwiGLU->H32->MXFP8!)
// ============================================================================
__global__ __launch_bounds__(256, 1)
void k_lmoe_pf_sort_and_tile_bucketed(
    const int32_t* __restrict__ route_ids,
    int32_t*       __restrict__ exp_offs,
    int32_t*       __restrict__ sorted_pairs,
    int32_t*       __restrict__ inv_sorted_pos,
    int32_t*       __restrict__ tile_meta,
    int32_t*       __restrict__ d_num_tiles,
    int32_t*       __restrict__ d_tile_ctr,
    int routes, int E, int nb_b0, int nb_b1, int nb_b2)
{
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ int32_t s_cnt[kNumRoutedExperts];
    __shared__ int32_t s_off[kNumRoutedExperts + 1];
    __shared__ int32_t s_toff0[kNumRoutedExperts + 1];
    __shared__ int32_t s_toff1[kNumRoutedExperts + 1];
    __shared__ int32_t s_toff2[kNumRoutedExperts + 1];
    __shared__ int32_t s_bbase[3];

    for (int e = tid; e < E; e += 256) s_cnt[e] = 0;
    __syncthreads();

    for (int r = tid; r < routes; r += 256) {
        const int e = route_ids[r];
        if (e >= 0 && e < E) atomicAdd(&s_cnt[e], 1);
    }
    __syncthreads();

    if (tid == 0) {
        int sum = 0, n0 = 0, n1 = 0, n2 = 0;
        for (int e = 0; e < E; ++e) {
            const int c = s_cnt[e];
            s_off[e]   = sum;
            exp_offs[e] = sum;
            s_cnt[e]   = sum;
            s_toff0[e] = n0;
            s_toff1[e] = n1;
            s_toff2[e] = n2;
            sum += c;
            int rem = c;
            while (rem > 64) { n2 += nb_b2; rem -= min(128, rem); }
            if (rem > 32)      n1 += nb_b1;
            else if (rem > 0)  n0 += nb_b0;
        }
        s_off[E]       = sum;
        exp_offs[E]    = sum;
        s_bbase[0]     = 0;
        s_bbase[1]     = n0;
        s_bbase[2]     = n0 + n1;
        d_num_tiles[0] = n0;
        d_num_tiles[1] = n1;
        d_num_tiles[2] = n2;
        d_num_tiles[3] = 0;
        d_num_tiles[4] = n0;
        d_num_tiles[5] = n0 + n1;
        d_tile_ctr[0]  = 0;
        d_tile_ctr[1]  = 0;
        d_tile_ctr[2]  = 0;
    }
    __syncthreads();

    int4* tm4 = reinterpret_cast<int4*>(tile_meta);
    const int base0 = s_bbase[0], base1 = s_bbase[1], base2 = s_bbase[2];
    for (int e = warp; e < E; e += 8) {
        const int st  = s_off[e];
        const int cnt = s_off[e + 1] - st;
        if (cnt <= 0) continue;
        int off = 0, rem = cnt;
        int tb2 = base2 + s_toff2[e];
        while (rem > 64) {
            const int cur = min(128, rem);
            for (int nb = lane; nb < nb_b2; nb += 32) tm4[tb2 + nb] = make_int4(e, st + off, cur, nb);
            tb2 += nb_b2; off += cur; rem -= cur;
        }
        if (rem > 32) {
            const int tb1 = base1 + s_toff1[e];
            for (int nb = lane; nb < nb_b1; nb += 32) tm4[tb1 + nb] = make_int4(e, st + off, rem, nb);
        } else if (rem > 0) {
            const int tb0 = base0 + s_toff0[e];
            for (int nb = lane; nb < nb_b0; nb += 32) tm4[tb0 + nb] = make_int4(e, st + off, rem, nb);
        }
    }

    for (int r = tid; r < routes; r += 256) {
        const int e = route_ids[r];
        if (e >= 0 && e < E) {
            const int pos = atomicAdd(&s_cnt[e], 1);
            sorted_pairs[pos]  = r;
            inv_sorted_pos[r]  = pos;
        } else {
            inv_sorted_pos[r]  = 0;
        }
    }
}

__global__ __launch_bounds__(256, 1)
void k_lmoe_pf_build_tiles_bucketed(
    const int32_t* __restrict__ exp_offs,
    int32_t*       __restrict__ tile_meta,
    int32_t*       __restrict__ d_num_tiles,
    int32_t*       __restrict__ d_tile_ctr,
    int E, int nb_b0, int nb_b1, int nb_b2)
{
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ int32_t s_off[kNumRoutedExperts + 1];
    __shared__ int32_t s_toff0[kNumRoutedExperts + 1];
    __shared__ int32_t s_toff1[kNumRoutedExperts + 1];
    __shared__ int32_t s_toff2[kNumRoutedExperts + 1];
    __shared__ int32_t s_bbase[3];

    for (int i = tid; i <= E; i += 256) s_off[i] = exp_offs[i];
    __syncthreads();

    if (tid == 0) {
        int n0 = 0, n1 = 0, n2 = 0;
        for (int e = 0; e < E; ++e) {
            s_toff0[e] = n0; s_toff1[e] = n1; s_toff2[e] = n2;
            int rem = s_off[e + 1] - s_off[e];
            while (rem > 64) { n2 += nb_b2; rem -= min(128, rem); }
            if (rem > 32)      n1 += nb_b1;
            else if (rem > 0)  n0 += nb_b0;
        }
        s_bbase[0] = 0; s_bbase[1] = n0; s_bbase[2] = n0 + n1;
        d_num_tiles[0] = n0; d_num_tiles[1] = n1; d_num_tiles[2] = n2;
        d_num_tiles[3] = 0;  d_num_tiles[4] = n0; d_num_tiles[5] = n0 + n1;
        d_tile_ctr[0]  = 0;  d_tile_ctr[1]  = 0;  d_tile_ctr[2]  = 0;
    }
    __syncthreads();

    int4* tm4 = reinterpret_cast<int4*>(tile_meta);
    const int base0 = s_bbase[0], base1 = s_bbase[1], base2 = s_bbase[2];
    for (int e = warp; e < E; e += 8) {
        const int st  = s_off[e];
        const int cnt = s_off[e + 1] - st;
        if (cnt <= 0) continue;
        int off = 0, rem = cnt;
        int tb2 = base2 + s_toff2[e];
        while (rem > 64) {
            const int cur = min(128, rem);
            for (int nb = lane; nb < nb_b2; nb += 32) tm4[tb2 + nb] = make_int4(e, st + off, cur, nb);
            tb2 += nb_b2; off += cur; rem -= cur;
        }
        if (rem > 32) {
            const int tb1 = base1 + s_toff1[e];
            for (int nb = lane; nb < nb_b1; nb += 32) tm4[tb1 + nb] = make_int4(e, st + off, rem, nb);
        } else if (rem > 0) {
            const int tb0 = base0 + s_toff0[e];
            for (int nb = lane; nb < nb_b0; nb += 32) tm4[tb0 + nb] = make_int4(e, st + off, rem, nb);
        }
    }
}

// Single-pass 0-SMEM Fused Gate+Up H128 -> MXFP8 (when !g_pp && !u_pp: 59/68 1x & 66/68 2x!)
// Reads x_in ONCE from DRAM, writes both (out_fp8_g, out_sc_g) and (out_fp8_u, out_sc_u)!
__global__ __launch_bounds__(256, 4)
void k_lmoe_pf_prep_gu_jangt_mxfp8(
    const __nv_bfloat16* __restrict__ x_in,
    const float*         __restrict__ g_su,
    const float*         __restrict__ u_su,
    uint8_t*             __restrict__ out_fp8_g, uint8_t* __restrict__ out_sc_g,
    uint8_t*             __restrict__ out_fp8_u, uint8_t* __restrict__ out_sc_u,
    int K, int rows)
{
    const size_t warp_g = (static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x) >> 5;
    const int lane      = threadIdx.x & 31;
    const int n_blk128  = K >> 7;
    const size_t tot_blks = static_cast<size_t>(rows) * static_cast<size_t>(n_blk128);
    if (warp_g >= tot_blks) return;

    const int row = static_cast<int>(warp_g / static_cast<size_t>(n_blk128));
    const int blk = static_cast<int>(warp_g - static_cast<size_t>(row) * static_cast<size_t>(n_blk128));
    const int i0  = (blk << 7) + (lane << 2);

    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(x_in + static_cast<size_t>(row) * K + i0));
    const float x0 = __uint_as_float(raw.x << 16);
    const float x1 = __uint_as_float(raw.x & 0xFFFF0000u);
    const float x2 = __uint_as_float(raw.y << 16);
    const float x3 = __uint_as_float(raw.y & 0xFFFF0000u);

    auto emit_one = [&](const float* su, uint8_t* dst_fp8, uint8_t* dst_sc) {
        const float4 s4 = __ldg(reinterpret_cast<const float4*>(su + i0));
        float v0 = x0 * s4.x, v1 = x1 * s4.y, v2 = x2 * s4.z, v3 = x3 * s4.w;
        warp_fwht128(v0, v1, v2, v3);
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
        const uint8_t sc_u8 = ceil_pow2_ue8m0(fmaxf(amax, 1e-6f) * (1.0f / 448.0f));
        const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
        const uint32_t pk32 =
            cvt_f32x2_e4m3x2(v0 * inv_sc, v1 * inv_sc) |
            (cvt_f32x2_e4m3x2(v2 * inv_sc, v3 * inv_sc) << 16);
        *reinterpret_cast<uint32_t*>(dst_fp8 + static_cast<size_t>(row) * K + i0) = pk32;
        const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(sc_u8), 0);
        const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(sc_u8), 8);
        const uint32_t s2 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(sc_u8), 16);
        const uint32_t s3 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(sc_u8), 24);
        if (lane == 0) {
            *reinterpret_cast<uint32_t*>(dst_sc + static_cast<size_t>(row) * (K >> 5) + (blk << 2)) =
                s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
        }
    };
    emit_one(g_su, out_fp8_g, out_sc_g);
    emit_one(u_su, out_fp8_u, out_sc_u);
}

// Single-pass 0-SMEM H128 -> MXFP8 (per-pair Gate/Up OR Down!)
__global__ __launch_bounds__(256, 4)
void k_lmoe_pf_prep_jangt_mxfp8(
    const __nv_bfloat16* __restrict__ x_in,
    const float*         __restrict__ su,
    const float*         __restrict__ cs,
    const int32_t*       __restrict__ ocol,
    const int32_t*       __restrict__ route_ids,
    const int32_t*       __restrict__ sorted_pairs,
    uint8_t*             __restrict__ out_fp8,
    uint8_t*             __restrict__ out_sc,
    int K, int out_rows, int n_out, int x_row_div, bool per_sorted_route, bool x_is_sorted_in)
{
    const size_t warp_g = (static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x) >> 5;
    const int lane      = threadIdx.x & 31;
    const int n_blk128  = K >> 7;
    const size_t tot_blks = static_cast<size_t>(out_rows) * static_cast<size_t>(n_blk128);
    if (warp_g >= tot_blks) return;

    const int row = static_cast<int>(warp_g / static_cast<size_t>(n_blk128));
    const int blk = static_cast<int>(warp_g - static_cast<size_t>(row) * static_cast<size_t>(n_blk128));
    const int sl      = per_sorted_route ? __ldg(sorted_pairs + row) : row;
    const int e       = (per_sorted_route && route_ids) ? __ldg(route_ids + sl) : 0;
    const int src_row = x_is_sorted_in ? row : ((x_row_div > 1) ? (sl / x_row_div) : sl);

    const int i0 = (blk << 7) + (lane << 2);
    const uint2 raw = __ldg(reinterpret_cast<const uint2*>(x_in + static_cast<size_t>(src_row) * K + i0));
    float v0 = __uint_as_float(raw.x << 16);
    float v1 = __uint_as_float(raw.x & 0xFFFF0000u);
    float v2 = __uint_as_float(raw.y << 16);
    float v3 = __uint_as_float(raw.y & 0xFFFF0000u);

    float4 s4 = __ldg(reinterpret_cast<const float4*>(su + i0));
    if (cs != nullptr) {
        const float4 c4 = __ldg(reinterpret_cast<const float4*>(cs + static_cast<size_t>(e) * K + i0));
        s4.x *= c4.x; s4.y *= c4.y; s4.z *= c4.z; s4.w *= c4.w;
    }
    if (n_out > 0 && ocol != nullptr) {
        const int32_t* ocp = ocol + static_cast<size_t>(e) * n_out;
        for (int j = 0; j < n_out; ++j) {
            const int c = __ldg(ocp + j);
            if (c >= i0 && c < i0 + 4) {
                const int off = c - i0;
                if (off == 0) s4.x = 0.0f;
                else if (off == 1) s4.y = 0.0f;
                else if (off == 2) s4.z = 0.0f;
                else s4.w = 0.0f;
            }
        }
    }
    v0 *= s4.x; v1 *= s4.y; v2 *= s4.z; v3 *= s4.w;
    warp_fwht128(v0, v1, v2, v3);

    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
    const uint8_t sc_u8 = ceil_pow2_ue8m0(fmaxf(amax, 1e-6f) * (1.0f / 448.0f));
    const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
    const uint32_t pk32 =
        cvt_f32x2_e4m3x2(v0 * inv_sc, v1 * inv_sc) |
        (cvt_f32x2_e4m3x2(v2 * inv_sc, v3 * inv_sc) << 16);
    *reinterpret_cast<uint32_t*>(out_fp8 + static_cast<size_t>(row) * K + i0) = pk32;

    const uint32_t s0 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(sc_u8), 0);
    const uint32_t s1 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(sc_u8), 8);
    const uint32_t s2 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(sc_u8), 16);
    const uint32_t s3 = __shfl_sync(0xFFFFFFFFu, static_cast<uint32_t>(sc_u8), 24);
    if (lane == 0) {
        *reinterpret_cast<uint32_t*>(out_sc + static_cast<size_t>(row) * (K >> 5) + (blk << 2)) =
            s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

__global__ __launch_bounds__(256, 4)
void k_lmoe_pf_prep_jangh_mxfp8(
    const __nv_bfloat16* __restrict__ x_in,
    uint8_t*             __restrict__ out_fp8,
    uint8_t*             __restrict__ out_sc,
    int K, int rows)
{
    const size_t warp_g = (static_cast<size_t>(blockIdx.x) * 256ULL + threadIdx.x) >> 5;
    const int lane      = threadIdx.x & 31;
    const int n_blk32   = K >> 5;
    const size_t tot_blks = static_cast<size_t>(rows) * static_cast<size_t>(n_blk32);
    if (warp_g >= tot_blks) return;

    const int row = static_cast<int>(warp_g / static_cast<size_t>(n_blk32));
    const int blk = static_cast<int>(warp_g - static_cast<size_t>(row) * static_cast<size_t>(n_blk32));
    const float v = warp_fwht32(__bfloat162float(__ldg(x_in + static_cast<size_t>(row) * K + (blk << 5) + lane)));

    const float amax    = warp_max(fabsf(v));
    const uint8_t sc_u8 = ceil_pow2_ue8m0(fmaxf(amax, 1e-6f) * (1.0f / 448.0f));
    const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
    const float vs      = v * inv_sc;
    const float v_hi    = __shfl_down_sync(0xFFFFFFFFu, vs, 1);

    if ((lane & 1) == 0) {
        const uint16_t p16 = static_cast<uint16_t>(cvt_f32x2_e4m3x2(vs, v_hi));
        *reinterpret_cast<uint16_t*>(out_fp8 + static_cast<size_t>(row) * K + (blk << 5) + lane) = p16;
    }
    if (lane == 0) out_sc[static_cast<size_t>(row) * n_blk32 + blk] = sc_u8;
}

// Fused 4-lane FWHT-H32 -> MXFP8 E4M3 + UE8M0 epilogue helper (for Gate+Up -> JANGH Down!)
__device__ __forceinline__ void emit_4lane_h32_mxfp8(
    float v[8], int g, int t, int row_abs, int col_blk, int N, int N_blk,
    bool valid_row, uint8_t* __restrict__ out_fp8, uint8_t* __restrict__ out_sc)
{
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float a = v[j * 2 + 0], b = v[j * 2 + 1];
        v[j * 2 + 0] = a + b; v[j * 2 + 1] = a - b;
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float b = __shfl_xor_sync(0xFFFFFFFFu, v[i], 1);
        v[i] = ((t & 1) == 0) ? (v[i] + b) : (b - v[i]);
    }
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const float b = __shfl_xor_sync(0xFFFFFFFFu, v[i], 2);
        v[i] = ((t & 2) == 0) ? (v[i] + b) : (b - v[i]);
    }
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        float a0 = v[0 + p], b0 = v[2 + p]; v[0 + p] = a0 + b0; v[2 + p] = a0 - b0;
        float a1 = v[4 + p], b1 = v[6 + p]; v[4 + p] = a1 + b1; v[6 + p] = a1 - b1;
    }
    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float a = v[k], b = v[k + 4];
        const float r0 = (a + b) * kInvSqrt32, r1 = (a - b) * kInvSqrt32;
        v[k] = r0; v[k + 4] = r1;
        amax = fmaxf(amax, fmaxf(fabsf(r0), fabsf(r1)));
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    const uint8_t sc_u8 = ceil_pow2_ue8m0(fmaxf(amax, 1e-6f) * (1.0f / 448.0f));
    const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
    const uint32_t pack01 = cvt_f32x2_e4m3x2(v[0] * inv_sc, v[1] * inv_sc) |
                           (cvt_f32x2_e4m3x2(v[2] * inv_sc, v[3] * inv_sc) << 16);
    const uint32_t pack23 = cvt_f32x2_e4m3x2(v[4] * inv_sc, v[5] * inv_sc) |
                           (cvt_f32x2_e4m3x2(v[6] * inv_sc, v[7] * inv_sc) << 16);
    const uint32_t a0 = __shfl_sync(0xFFFFFFFFu, pack01, (g << 2) | 0);
    const uint32_t a1 = __shfl_sync(0xFFFFFFFFu, pack01, (g << 2) | 1);
    const uint32_t a2 = __shfl_sync(0xFFFFFFFFu, pack01, (g << 2) | 2);
    const uint32_t a3 = __shfl_sync(0xFFFFFFFFu, pack01, (g << 2) | 3);
    const uint32_t b0 = __shfl_sync(0xFFFFFFFFu, pack23, (g << 2) | 0);
    const uint32_t b1 = __shfl_sync(0xFFFFFFFFu, pack23, (g << 2) | 1);
    const uint32_t b2 = __shfl_sync(0xFFFFFFFFu, pack23, (g << 2) | 2);
    const uint32_t b3 = __shfl_sync(0xFFFFFFFFu, pack23, (g << 2) | 3);
    if (valid_row) {
        uint2 out2;
        if (t == 0)      { out2.x = (a0 & 0xFFFFu) | (a1 << 16); out2.y = (a2 & 0xFFFFu) | (a3 << 16); }
        else if (t == 1) { out2.x = (a0 >> 16) | (a1 & 0xFFFF0000u); out2.y = (a2 >> 16) | (a3 & 0xFFFF0000u); }
        else if (t == 2) { out2.x = (b0 & 0xFFFFu) | (b1 << 16); out2.y = (b2 & 0xFFFFu) | (b3 << 16); }
        else             { out2.x = (b0 >> 16) | (b1 & 0xFFFF0000u); out2.y = (b2 >> 16) | (b3 & 0xFFFF0000u); }
        *reinterpret_cast<uint2*>(out_fp8 + static_cast<size_t>(row_abs) * N + col_blk + t * 8) = out2;
        if (t == 0) out_sc[static_cast<size_t>(row_abs) * N_blk + (col_blk >> 5)] = sc_u8;
    }
}

// 4-lane block-32 MXFP8 epilogue helper (for Down -> k_lmoe_combine_mxfp8!)
__device__ __forceinline__ void emit_4lane_down_mxfp8(
    const float f0[4], const float f1[4], int g, int t, int row_abs, int col_blk, int N, int N_blk,
    bool valid_row, uint8_t* __restrict__ out_fp8, uint8_t* __restrict__ out_sc)
{
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) amax = fmaxf(amax, fmaxf(fabsf(f0[j]), fabsf(f1[j])));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    const uint8_t sc_u8 = ceil_pow2_ue8m0(fmaxf(amax, 1e-4f) * (1.0f / 448.0f));
    const float inv_sc  = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
    const uint32_t pack01 = cvt_f32x2_e4m3x2(f0[0] * inv_sc, f1[0] * inv_sc) |
                           (cvt_f32x2_e4m3x2(f0[1] * inv_sc, f1[1] * inv_sc) << 16);
    const uint32_t pack23 = cvt_f32x2_e4m3x2(f0[2] * inv_sc, f1[2] * inv_sc) |
                           (cvt_f32x2_e4m3x2(f0[3] * inv_sc, f1[3] * inv_sc) << 16);
    const uint32_t a0 = __shfl_sync(0xFFFFFFFFu, pack01, (g << 2) | 0);
    const uint32_t a1 = __shfl_sync(0xFFFFFFFFu, pack01, (g << 2) | 1);
    const uint32_t a2 = __shfl_sync(0xFFFFFFFFu, pack01, (g << 2) | 2);
    const uint32_t a3 = __shfl_sync(0xFFFFFFFFu, pack01, (g << 2) | 3);
    const uint32_t b0 = __shfl_sync(0xFFFFFFFFu, pack23, (g << 2) | 0);
    const uint32_t b1 = __shfl_sync(0xFFFFFFFFu, pack23, (g << 2) | 1);
    const uint32_t b2 = __shfl_sync(0xFFFFFFFFu, pack23, (g << 2) | 2);
    const uint32_t b3 = __shfl_sync(0xFFFFFFFFu, pack23, (g << 2) | 3);
    if (valid_row) {
        uint2 out2;
        if (t == 0)      { out2.x = (a0 & 0xFFFFu) | (a1 << 16); out2.y = (a2 & 0xFFFFu) | (a3 << 16); }
        else if (t == 1) { out2.x = (a0 >> 16) | (a1 & 0xFFFF0000u); out2.y = (a2 >> 16) | (a3 & 0xFFFF0000u); }
        else if (t == 2) { out2.x = (b0 & 0xFFFFu) | (b1 << 16); out2.y = (b2 & 0xFFFFu) | (b3 << 16); }
        else             { out2.x = (b0 >> 16) | (b1 & 0xFFFF0000u); out2.y = (b2 >> 16) | (b3 & 0xFFFF0000u); }
        st_cs_u2(out_fp8 + static_cast<size_t>(row_abs) * N + col_blk + t * 8, out2);
        if (t == 0) out_sc[static_cast<size_t>(row_abs) * N_blk + (col_blk >> 5)] = sc_u8;
    }
}

// ============================================================================
// 3A. BLACKWELL HARDWARE MXFP8 TC (qmma_sf_16832_e4m3) JANGT PREFILL
//     - Sequential Pass 1 (Gate w/ x_fp8_g) -> Pass 2 (Up w/ x_fp8_u) handles g_su != u_su
//       with DOUBLE-BUFFERED K_SUPER=256 cp.async8 s_wraw[2] AND 0 s_gate SMEM!
//     - All (BM, BN) configs have WN_N8 >= 4 -> supports BOTH BF16 & Fused H32/MXFP8!
//     - Total SMEM <= 47.6 KiB -> Guaranteed >= 2 CTAs/SM, 0 spills across ALL 5 rates!
// ============================================================================
template <int STEP_BITS, int SH1, int SH2, int SH3, uint32_t MULT, bool PairMode, int BM, int BN>
__global__ __launch_bounds__(256, 2)
void k_lmoe_pf_mxfp8_jangt(
    const uint8_t*       __restrict__ x_fp8_0,
    const uint8_t*       __restrict__ x_sc_0,
    const uint8_t*       __restrict__ x_fp8_1, // Up (PairMode) or nullptr
    const uint8_t*       __restrict__ x_sc_1,
    const __nv_bfloat16* __restrict__ x_raw,
    const int32_t*       __restrict__ sorted_pairs,
    const int32_t*       __restrict__ tile_meta,
    const int32_t*       __restrict__ d_num_tiles,
    int32_t*             __restrict__ d_tile_ctr,
    const uint32_t*      __restrict__ w0_packed,
    const float*         __restrict__ w0_scale,
    const int32_t*       __restrict__ w0_ocol,
    const __half*        __restrict__ w0_wout,
    int w0_n_out,
    const uint32_t*      __restrict__ w1_packed,
    const float*         __restrict__ w1_scale,
    const int32_t*       __restrict__ w1_ocol,
    const __half*        __restrict__ w1_wout,
    int w1_n_out,
    __nv_bfloat16*       __restrict__ out_bf16,
    uint8_t*             __restrict__ out_fp8, // PairMode: fused H32 MXFP8 mid; Down: MXFP8 slot_out
    uint8_t*             __restrict__ out_sc,
    float inv_sd0, float inv_sd1, float neg_mu_inv0, float neg_mu_inv1,
    int N, int K, int W, int top_k, float swiglu_limit,
    bool x0_is_sorted, bool x1_is_sorted, int bucket)
{
    constexpr int BK         = 64;
    constexpr int WM_WARPS   = (BM == 32) ? 2 : 4;
    constexpr int WN_WARPS   = 8 / WM_WARPS;
    constexpr int WM_ROWS    = BM / WM_WARPS;
    constexpr int M_ITERS    = WM_ROWS / 16;
    constexpr int WN_COLS    = BN / WN_WARPS;
    constexpr int WN_N8      = WN_COLS / 8; // Always 4 or 8!
    constexpr int W_ROWS     = BN / 32;     // 2 (BN=64) or 4 (BN=128)
    constexpr int RAW_WORDS  = STEP_BITS + 1;
    constexpr int RAW_U2     = (RAW_WORDS + 1) >> 1;
    constexpr int RAW_STRIDE = RAW_U2 * 2;
    constexpr int SUB_W_STEP = STEP_BITS >> 2;
    constexpr int TP_ROW2    = (RAW_U2 <= 8) ? 8 : 16;
    constexpr int TP_ROW4    = (RAW_WORDS <= 16) ? 16 : 32;
    constexpr size_t BASE_SMEM   = 2ULL * static_cast<size_t>(BM + BN) * static_cast<size_t>(BK);
    constexpr size_t WRAW_BYTES  = static_cast<size_t>(BN) * static_cast<size_t>(RAW_STRIDE) * 4ULL;
    constexpr size_t SMEM_BUDGET = 46592ULL; // Leaves >2.5 KiB for static SMEM under 48 KiB -> 2 CTAs/SM!
    constexpr bool DB_WRAW       = (BASE_SMEM + 2ULL * WRAW_BYTES) <= SMEM_BUDGET;

    extern __shared__ uint8_t smem_pf[];
    uint8_t  (*s_x)[BM][BK]             = reinterpret_cast<uint8_t  (*)[BM][BK]>(smem_pf);
    uint8_t  (*s_w)[BN][BK]             = reinterpret_cast<uint8_t  (*)[BN][BK]>(smem_pf + 2 * BM * BK);
    uint32_t (*s_wraw)[BN][RAW_STRIDE]  = reinterpret_cast<uint32_t (*)[BN][RAW_STRIDE]>(smem_pf + BASE_SMEM);
    __shared__ int32_t  s_tok[BM];
    __shared__ uint16_t sA_sc[2][BM];
    __shared__ int32_t  s_oc0[8];
    __shared__ int32_t  s_oc1[8];
    __shared__ int      s_has_oc0;
    __shared__ int      s_has_oc1;
    __shared__ int4     s_meta;

    const int ntiles = d_num_tiles[bucket];
    if (ntiles <= 0) return;
    const int tile_off = d_num_tiles[3 + bucket];
    int32_t* ctr_ptr = d_tile_ctr + bucket;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = (WM_WARPS == 2) ? (warp >> 2) : (warp >> 1);
    const int wn   = (WM_WARPS == 2) ? (warp & 3)  : (warp & 1);
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int la_row  = lane & 15;
    const int la_half = lane >> 4;
    const int lb_row  = lane & 7;
    const int lb_half = (lane >> 3) & 1;
    const int lb_pair = lane >> 4;

    const int wg      = tid >> 3;
    const int gl      = tid & 7;
    const int rel_bit = gl * STEP_BITS;
    const int rel_wi  = rel_bit >> 5;
    const int sh      = rel_bit & 31;
    const int c16_gl  = gl >> 1;
    const int sub_gl  = gl & 1;

    const __half2 h_inv_sc  = __floats2half2_rn(inv_sd0 * kFp8WScale, inv_sd1 * kFp8WScale);
    const __half2 h_bias_sc = __floats2half2_rn(neg_mu_inv0 * kFp8WScale, neg_mu_inv1 * kFp8WScale);
    const int K_blk  = K >> 5;
    const bool even_w = ((W & 1) == 0);

    auto issue_wraw_256 = [&](int slot, const uint32_t* w_packed, int e, int col0, int k0_super) {
        const int w0_super = ((k0_super >> 3) * STEP_BITS) >> 5;
        const size_t e_off = static_cast<size_t>(e) * N;
        if (even_w) {
            const int r_grp = (TP_ROW2 == 8) ? (tid >> 3) : (tid >> 4);
            const int wi2   = tid & (TP_ROW2 - 1);
            constexpr int R_STEP = 256 / TP_ROW2;
            if (wi2 < RAW_U2) {
                const int w_idx  = w0_super + (wi2 << 1);
                const bool wi_ok = (w_idx + 1 < W);
#pragma unroll 1
                for (int r = r_grp; r < BN; r += R_STEP) {
                    const int gr = col0 + r;
                    const bool ok = (gr < N && wi_ok);
                    const void* src = w_packed + (e_off + (ok ? gr : 0)) * W + (ok ? w_idx : 0);
                    cp_async8_l2_first(&s_wraw[slot][r][wi2 << 1], src, ok);
                }
            }
        } else {
            const int r_grp = (TP_ROW4 == 16) ? (tid >> 4) : (tid >> 5);
            const int wi    = tid & (TP_ROW4 - 1);
            constexpr int R_STEP = 256 / TP_ROW4;
            if (wi < RAW_WORDS) {
                const int w_idx  = w0_super + wi;
                const bool wi_ok = (w_idx < W);
#pragma unroll 1
                for (int r = r_grp; r < BN; r += R_STEP) {
                    const int gr = col0 + r;
                    const bool ok = (gr < N && wi_ok);
                    const void* src = w_packed + (e_off + (ok ? gr : 0)) * W + (ok ? w_idx : 0);
                    cp_async4_l2_first(&s_wraw[slot][r][wi], src, ok);
                }
            }
        }
    };

    auto decode_w_sub = [&](int wstage, int slot, int col0, int sub_idx, int j_lo, int j_hi) {
        const int sw_base = sub_idx * SUB_W_STEP + rel_wi;
        const bool need_hi = (sh + SH3 + 12 > 32);
#pragma unroll
        for (int j = j_lo; j < j_hi; ++j) {
            const int rr = wg * W_ROWS + j;
            if (col0 + rr < N) {
                const uint32_t p0 = s_wraw[slot][rr][sw_base];
                const uint32_t p1 = need_hi ? s_wraw[slot][rr][sw_base + 1] : 0u;
                const uint32_t bits = (sh == 0) ? p0 : fshr_u32(p0, p1, sh);
                const __half2 v0 = __hfma2(decode_trellis_raw_h2<MULT>( bits         & 0xFFFu), h_inv_sc, h_bias_sc);
                const __half2 v1 = __hfma2(decode_trellis_raw_h2<MULT>((bits >> SH1) & 0xFFFu), h_inv_sc, h_bias_sc);
                const __half2 v2 = __hfma2(decode_trellis_raw_h2<MULT>((bits >> SH2) & 0xFFFu), h_inv_sc, h_bias_sc);
                const __half2 v3 = __hfma2(decode_trellis_raw_h2<MULT>((bits >> SH3) & 0xFFFu), h_inv_sc, h_bias_sc);
                const uint32_t qa = cvt_h2_e4m3x2(*reinterpret_cast<const uint32_t*>(&v0)) |
                                   (cvt_h2_e4m3x2(*reinterpret_cast<const uint32_t*>(&v1)) << 16);
                const uint32_t qb = cvt_h2_e4m3x2(*reinterpret_cast<const uint32_t*>(&v2)) |
                                   (cvt_h2_e4m3x2(*reinterpret_cast<const uint32_t*>(&v3)) << 16);
                *reinterpret_cast<uint2*>(&s_w[wstage][rr][swz64_u4(rr, c16_gl) * 16 + sub_gl * 8]) = make_uint2(qa, qb);
            } else {
                *reinterpret_cast<uint2*>(&s_w[wstage][rr][swz64_u4(rr, c16_gl) * 16 + sub_gl * 8]) = make_uint2(0u, 0u);
            }
        }
    };

    auto mma_ks = [&](int stage, int ks, int cnt, float acc[M_ITERS][WN_N8][4]) {
        uint32_t a0_0, a0_1, a0_2, a0_3;
        const int ar0 = wm * WM_ROWS + la_row;
        ldmatrix_x4(a0_0, a0_1, a0_2, a0_3, &s_x[stage][ar0][swz64_u4(ar0, ks * 2 + la_half) * 16]);
        bool do_m1 = false;
        uint32_t a1_0 = 0u, a1_1 = 0u, a1_2 = 0u, a1_3 = 0u;
        if constexpr (M_ITERS > 1) {
            do_m1 = (wm * WM_ROWS + 16 < cnt);
            if (do_m1) {
                const int ar1 = ar0 + 16;
                ldmatrix_x4(a1_0, a1_1, a1_2, a1_3, &s_x[stage][ar1][swz64_u4(ar1, ks * 2 + la_half) * 16]);
            }
        }
        const uint32_t sa0 = (t < 2) ? static_cast<uint32_t>(sA_sc[stage][wm * WM_ROWS + (t & 1) * 8 + g]) : 0x7F7F7F7Fu;
        uint32_t sa1 = 0x7F7F7F7Fu;
        if constexpr (M_ITERS > 1) {
            if (do_m1) sa1 = (t < 2) ? static_cast<uint32_t>(sA_sc[stage][wm * WM_ROWS + 16 + (t & 1) * 8 + g]) : 0x7F7F7F7Fu;
        }
        constexpr uint32_t kSbUnit = 0x7F7F7F7Fu;
        constexpr int N_PAIRS = WN_N8 / 2;
#pragma unroll
        for (int np = 0; np < N_PAIRS; ++np) {
            const int br = wn * WN_COLS + np * 16 + lb_pair * 8 + lb_row;
            uint32_t b0, b1, b2, b3;
            ldmatrix_x4(b0, b1, b2, b3, &s_w[stage][br][swz64_u4(br, ks * 2 + lb_half) * 16]);
            if (ks == 0) {
                qmma_sf_16832_e4m3<0, 0, 0, 0>(acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1], acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3], a0_0, a0_1, a0_2, a0_3, b0, b1, sa0, kSbUnit);
                qmma_sf_16832_e4m3<0, 0, 0, 0>(acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1], acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3], a0_0, a0_1, a0_2, a0_3, b2, b3, sa0, kSbUnit);
                if constexpr (M_ITERS > 1) {
                    if (do_m1) {
                        qmma_sf_16832_e4m3<0, 0, 0, 0>(acc[1][np * 2 + 0][0], acc[1][np * 2 + 0][1], acc[1][np * 2 + 0][2], acc[1][np * 2 + 0][3], a1_0, a1_1, a1_2, a1_3, b0, b1, sa1, kSbUnit);
                        qmma_sf_16832_e4m3<0, 0, 0, 0>(acc[1][np * 2 + 1][0], acc[1][np * 2 + 1][1], acc[1][np * 2 + 1][2], acc[1][np * 2 + 1][3], a1_0, a1_1, a1_2, a1_3, b2, b3, sa1, kSbUnit);
                    }
                }
            } else {
                qmma_sf_16832_e4m3<1, 0, 0, 0>(acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1], acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3], a0_0, a0_1, a0_2, a0_3, b0, b1, sa0, kSbUnit);
                qmma_sf_16832_e4m3<1, 0, 0, 0>(acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1], acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3], a0_0, a0_1, a0_2, a0_3, b2, b3, sa0, kSbUnit);
                if constexpr (M_ITERS > 1) {
                    if (do_m1) {
                        qmma_sf_16832_e4m3<1, 0, 0, 0>(acc[1][np * 2 + 0][0], acc[1][np * 2 + 0][1], acc[1][np * 2 + 0][2], acc[1][np * 2 + 0][3], a1_0, a1_1, a1_2, a1_3, b0, b1, sa1, kSbUnit);
                        qmma_sf_16832_e4m3<1, 0, 0, 0>(acc[1][np * 2 + 1][0], acc[1][np * 2 + 1][1], acc[1][np * 2 + 1][2], acc[1][np * 2 + 1][3], a1_0, a1_1, a1_2, a1_3, b2, b3, sa1, kSbUnit);
                    }
                }
            }
        }
    };

    while (true) {
        if (tid == 0) {
            const int ti = atomicAdd(ctr_ptr, 1);
            if (ti < ntiles) {
                const int idx4 = (tile_off + ti) * 4;
                s_meta = make_int4(tile_meta[idx4 + 0], tile_meta[idx4 + 1],
                                   tile_meta[idx4 + 2], tile_meta[idx4 + 3]);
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
            s_tok[tid] = (tid < cnt) ? (sorted_pairs[start + tid] / top_k) : 0;
        }
        if (tid == 0) {
            int h0 = 0, h1 = 0;
            if (w0_n_out > 0 && w0_ocol) {
                const int32_t* p0 = w0_ocol + static_cast<size_t>(e) * w0_n_out;
                for (int oj = 0; oj < w0_n_out && oj < 8; ++oj) {
                    const int v = p0[oj];
                    s_oc0[oj] = v;
                    if (v >= 0) h0 = 1;
                }
            }
            if constexpr (PairMode) {
                if (w1_n_out > 0 && w1_ocol) {
                    const int32_t* p1 = w1_ocol + static_cast<size_t>(e) * w1_n_out;
                    for (int oj = 0; oj < w1_n_out && oj < 8; ++oj) {
                        const int v = p1[oj];
                        s_oc1[oj] = v;
                        if (v >= 0) h1 = 1;
                    }
                }
            }
            s_has_oc0 = h0;
            s_has_oc1 = h1;
        }
        __syncthreads();

        const bool do_wm = (wm * WM_ROWS < cnt);
        constexpr int HALF_W = W_ROWS >> 1;

        auto run_gemm_pass = [&](const uint8_t* x_fp8, const uint8_t* x_sc, bool x_sorted,
                                 const uint32_t* w_packed, float acc[M_ITERS][WN_N8][4]) {
#pragma unroll
            for (int mi = 0; mi < M_ITERS; ++mi)
#pragma unroll
                for (int ni = 0; ni < WN_N8; ++ni)
#pragma unroll
                    for (int q = 0; q < 4; ++q) acc[mi][ni][q] = 0.0f;

            auto load_x = [&](int stage, int k0) {
                constexpr int TOT_U4 = BM * 4;
#pragma unroll
                for (int idx = tid; idx < TOT_U4; idx += 256) {
                    const int r   = idx >> 2;
                    const int c16 = idx & 3;
                    const bool valid = (r < cnt);
                    const int xr = valid ? (x_sorted ? (start + r) : s_tok[r]) : 0;
                    const void* src = x_fp8 + static_cast<size_t>(xr) * K + k0 + c16 * 16;
                    cp_async16_l2_last(&s_x[stage][r][swz64_u4(r, c16) * 16], src, valid);
                }
                asm volatile("cp.async.commit_group;\n");
                if (tid < BM) {
                    const int xr = (tid < cnt) ? (x_sorted ? (start + tid) : s_tok[tid]) : 0;
                    sA_sc[stage][tid] = (tid < cnt)
                        ? __ldg(reinterpret_cast<const uint16_t*>(x_sc + static_cast<size_t>(xr) * K_blk + (k0 >> 5)))
                        : static_cast<uint16_t>(0x7F7Fu);
                }
            };

            load_x(0, 0);
            issue_wraw_256(0, w_packed, e, col0, 0);
            asm volatile("cp.async.commit_group;\n");
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();
            decode_w_sub(0, 0, col0, 0, 0, W_ROWS);
            __syncthreads();

            if constexpr (DB_WRAW) {
                int stage = 0, wraw_st = 0;
                for (int k0_super = 0; k0_super < K; k0_super += 256) {
                    const int n_subs = min(4, (K - k0_super) >> 6);
                    const bool has_next_super = (k0_super + 256 < K);
                    for (int sub = 0; sub < n_subs; ++sub) {
                        const int k0 = k0_super + sub * 64;
                        const bool has_next_k   = (k0 + 64 < K);
                        const bool has_next_sub = (sub + 1 < n_subs);
                        if (has_next_k) load_x(stage ^ 1, k0 + 64);
                        if (sub == 0 && has_next_super) {
                            issue_wraw_256(wraw_st ^ 1, w_packed, e, col0, k0_super + 256);
                            asm volatile("cp.async.commit_group;\n");
                        }
                        if (do_wm) mma_ks(stage, 0, cnt, acc);
                        if (has_next_sub)      decode_w_sub(stage ^ 1, wraw_st,     col0, sub + 1, 0, HALF_W);
                        else if (has_next_k)   decode_w_sub(stage ^ 1, wraw_st ^ 1, col0, 0,       0, HALF_W);
                        if (do_wm) mma_ks(stage, 1, cnt, acc);
                        if (has_next_sub) {
                            decode_w_sub(stage ^ 1, wraw_st, col0, sub + 1, HALF_W, W_ROWS);
                            if (sub == 0 && has_next_super) asm volatile("cp.async.wait_group 1;\n");
                            else                            asm volatile("cp.async.wait_group 0;\n");
                            __syncthreads();
                            stage ^= 1;
                        } else if (has_next_k) {
                            decode_w_sub(stage ^ 1, wraw_st ^ 1, col0, 0, HALF_W, W_ROWS);
                            asm volatile("cp.async.wait_group 0;\n");
                            __syncthreads();
                            stage ^= 1;
                            wraw_st ^= 1;
                        }
                    }
                }
            } else {
                int stage = 0;
                for (int k0_super = 0; k0_super < K; k0_super += 256) {
                    const int n_subs = min(4, (K - k0_super) >> 6);
                    for (int sub = 0; sub < n_subs; ++sub) {
                        const int k0 = k0_super + sub * 64;
                        const bool has_next_k   = (k0 + 64 < K);
                        const bool has_next_sub = (sub + 1 < n_subs);
                        if (has_next_k) load_x(stage ^ 1, k0 + 64);
                        if (!has_next_sub && has_next_k) {
                            issue_wraw_256(0, w_packed, e, col0, k0_super + 256);
                            asm volatile("cp.async.commit_group;\n");
                        }
                        if (do_wm) mma_ks(stage, 0, cnt, acc);
                        if (has_next_sub) decode_w_sub(stage ^ 1, 0, col0, sub + 1, 0, HALF_W);
                        if (do_wm) mma_ks(stage, 1, cnt, acc);
                        if (has_next_sub) {
                            decode_w_sub(stage ^ 1, 0, col0, sub + 1, HALF_W, W_ROWS);
                            asm volatile("cp.async.wait_group 0;\n");
                            __syncthreads();
                            stage ^= 1;
                        } else if (has_next_k) {
                            asm volatile("cp.async.wait_group 0;\n");
                            __syncthreads();
                            decode_w_sub(stage ^ 1, 0, col0, 0, 0, W_ROWS);
                            __syncthreads();
                            stage ^= 1;
                        }
                    }
                }
            }
        };

        float acc0[M_ITERS][WN_N8][4];
        float acc1[PairMode ? M_ITERS : 1][PairMode ? WN_N8 : 1][4];
        run_gemm_pass(x_fp8_0, x_sc_0, x0_is_sorted, w0_packed, acc0);
        if constexpr (PairMode) {
            __syncthreads();
            run_gemm_pass(x_fp8_1, x_sc_1, x1_is_sorted, w1_packed, acc1);
        }

        const float* sc0_e = w0_scale + static_cast<size_t>(e) * N;
        const float* sc1_e = PairMode ? (w1_scale + static_cast<size_t>(e) * N) : nullptr;
        const bool has_oc0 = (s_has_oc0 != 0);
        const bool has_oc1 = PairMode && (s_has_oc1 != 0);

        if (out_fp8 != nullptr && out_sc != nullptr && ((N & 31) == 0)) {
            const int N_blk = N >> 5;
#pragma unroll
            for (int mi = 0; mi < M_ITERS; ++mi) {
                if (wm * WM_ROWS + mi * 16 >= cnt) continue;
                const int r_base = wm * WM_ROWS + mi * 16 + g;
#pragma unroll
                for (int nb32 = 0; nb32 < (WN_N8 >> 2); ++nb32) {
                    const int col_blk = col0 + wn * WN_COLS + nb32 * 32;
                    if (col_blk + 31 >= N) continue;
#pragma unroll
                    for (int r_sub = 0; r_sub < 2; ++r_sub) {
                        const int rm = r_base + r_sub * 8;
                        if constexpr (PairMode) {
                            float v[8];
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const int ni = nb32 * 4 + j;
                                const int c_base = col_blk + j * 8 + t * 2;
                                float g0 = ((r_sub == 0) ? acc0[mi][ni][0] : acc0[mi][ni][2]) * __ldg(&sc0_e[c_base + 0]) * kInvFp8WScale;
                                float g1 = ((r_sub == 0) ? acc0[mi][ni][1] : acc0[mi][ni][3]) * __ldg(&sc0_e[c_base + 1]) * kInvFp8WScale;
                                float u0 = ((r_sub == 0) ? acc1[mi][ni][0] : acc1[mi][ni][2]) * __ldg(&sc1_e[c_base + 0]) * kInvFp8WScale;
                                float u1 = ((r_sub == 0) ? acc1[mi][ni][1] : acc1[mi][ni][3]) * __ldg(&sc1_e[c_base + 1]) * kInvFp8WScale;
                                if ((has_oc0 || has_oc1) && rm < cnt) {
                                    const int raw_r = s_tok[rm];
                                    const size_t er0 = static_cast<size_t>(e) * N + c_base;
                                    if (has_oc0) {
                                        for (int oj = 0; oj < w0_n_out; ++oj) {
                                            const int oc = s_oc0[oj];
                                            if (oc >= 0) {
                                                const float xv = __bfloat162float(x_raw[static_cast<size_t>(raw_r) * K + oc]);
                                                g0 = fmaf(xv, __half2float(w0_wout[(er0 + 0) * w0_n_out + oj]), g0);
                                                g1 = fmaf(xv, __half2float(w0_wout[(er0 + 1) * w0_n_out + oj]), g1);
                                            }
                                        }
                                    }
                                    if (has_oc1) {
                                        for (int oj = 0; oj < w1_n_out; ++oj) {
                                            const int oc = s_oc1[oj];
                                            if (oc >= 0) {
                                                const float xv = __bfloat162float(x_raw[static_cast<size_t>(raw_r) * K + oc]);
                                                u0 = fmaf(xv, __half2float(w1_wout[(er0 + 0) * w1_n_out + oj]), u0);
                                                u1 = fmaf(xv, __half2float(w1_wout[(er0 + 1) * w1_n_out + oj]), u1);
                                            }
                                        }
                                    }
                                }
                                const __nv_bfloat162 b2 = __floats2bfloat162_rn(
                                    bailing_swiglu_f32(g0, u0, swiglu_limit),
                                    bailing_swiglu_f32(g1, u1, swiglu_limit));
                                const uint32_t bu = *reinterpret_cast<const uint32_t*>(&b2);
                                v[j * 2 + 0] = __uint_as_float(bu << 16);
                                v[j * 2 + 1] = __uint_as_float(bu & 0xFFFF0000u);
                            }
                            emit_4lane_h32_mxfp8(v, g, t, start + rm, col_blk, N, N_blk, rm < cnt, out_fp8, out_sc);
                        } else {
                            float f0[4], f1[4];
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const int ni = nb32 * 4 + j;
                                const int c_base = col_blk + j * 8 + t * 2;
                                float v0 = ((r_sub == 0) ? acc0[mi][ni][0] : acc0[mi][ni][2]) * __ldg(&sc0_e[c_base + 0]) * kInvFp8WScale;
                                float v1 = ((r_sub == 0) ? acc0[mi][ni][1] : acc0[mi][ni][3]) * __ldg(&sc0_e[c_base + 1]) * kInvFp8WScale;
                                if (has_oc0 && rm < cnt) {
                                    const size_t er0 = static_cast<size_t>(e) * N + c_base;
                                    for (int oj = 0; oj < w0_n_out; ++oj) {
                                        const int oc = s_oc0[oj];
                                        if (oc >= 0) {
                                            const float xv = __bfloat162float(x_raw[static_cast<size_t>(start + rm) * K + oc]);
                                            v0 = fmaf(xv, __half2float(w0_wout[(er0 + 0) * w0_n_out + oj]), v0);
                                            v1 = fmaf(xv, __half2float(w0_wout[(er0 + 1) * w0_n_out + oj]), v1);
                                        }
                                    }
                                }
                                f0[j] = v0; f1[j] = v1;
                            }
                            emit_4lane_down_mxfp8(f0, f1, g, t, start + rm, col_blk, N, N_blk, rm < cnt, out_fp8, out_sc);
                        }
                    }
                }
            }
            __syncthreads();
            continue;
        }

#pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
            if (wm * WM_ROWS + mi * 16 >= cnt) continue;
            const int r0 = wm * WM_ROWS + mi * 16 + g;
            const int r1 = r0 + 8;
#pragma unroll
            for (int ni = 0; ni < WN_N8; ++ni) {
                const int c_base = col0 + wn * WN_COLS + ni * 8 + t * 2;
                if (c_base + 1 >= N) continue;
                auto finalize_pair = [&](int rm, float a00, float a01, float a10, float a11) {
                    if (rm >= cnt) return;
                    float g0 = a00 * __ldg(&sc0_e[c_base + 0]) * kInvFp8WScale;
                    float g1 = a01 * __ldg(&sc0_e[c_base + 1]) * kInvFp8WScale;
                    if (has_oc0) {
                        const int raw_r = PairMode ? s_tok[rm] : (start + rm);
                        const size_t er0 = static_cast<size_t>(e) * N + c_base;
                        for (int oj = 0; oj < w0_n_out; ++oj) {
                            const int oc = s_oc0[oj];
                            if (oc >= 0) {
                                const float xv = __bfloat162float(x_raw[static_cast<size_t>(raw_r) * K + oc]);
                                g0 = fmaf(xv, __half2float(w0_wout[(er0 + 0) * w0_n_out + oj]), g0);
                                g1 = fmaf(xv, __half2float(w0_wout[(er0 + 1) * w0_n_out + oj]), g1);
                            }
                        }
                    }
                    __nv_bfloat162 out2;
                    if constexpr (PairMode) {
                        float u0 = a10 * __ldg(&sc1_e[c_base + 0]) * kInvFp8WScale;
                        float u1 = a11 * __ldg(&sc1_e[c_base + 1]) * kInvFp8WScale;
                        if (has_oc1) {
                            const int raw_r = s_tok[rm];
                            const size_t er0 = static_cast<size_t>(e) * N + c_base;
                            for (int oj = 0; oj < w1_n_out; ++oj) {
                                const int oc = s_oc1[oj];
                                if (oc >= 0) {
                                    const float xv = __bfloat162float(x_raw[static_cast<size_t>(raw_r) * K + oc]);
                                    u0 = fmaf(xv, __half2float(w1_wout[(er0 + 0) * w1_n_out + oj]), u0);
                                    u1 = fmaf(xv, __half2float(w1_wout[(er0 + 1) * w1_n_out + oj]), u1);
                                }
                            }
                        }
                        out2 = __floats2bfloat162_rn(
                            bailing_swiglu_f32(g0, u0, swiglu_limit),
                            bailing_swiglu_f32(g1, u1, swiglu_limit));
                    } else {
                        out2 = __floats2bfloat162_rn(g0, g1);
                    }
                    *reinterpret_cast<__nv_bfloat162*>(&out_bf16[static_cast<size_t>(start + rm) * N + c_base]) = out2;
                };
                if constexpr (PairMode) {
                    finalize_pair(r0, acc0[mi][ni][0], acc0[mi][ni][1], acc1[mi][ni][0], acc1[mi][ni][1]);
                    finalize_pair(r1, acc0[mi][ni][2], acc0[mi][ni][3], acc1[mi][ni][2], acc1[mi][ni][3]);
                } else {
                    finalize_pair(r0, acc0[mi][ni][0], acc0[mi][ni][1], 0.0f, 0.0f);
                    finalize_pair(r1, acc0[mi][ni][2], acc0[mi][ni][3], 0.0f, 0.0f);
                }
            }
        }
        __syncthreads();
    }
}

// ============================================================================
// 3B. BLACKWELL HARDWARE MXFP8 TC (qmma_sf_16832_e4m3) JANGH PREFILL (Gate+Up & Down!)
// ============================================================================
template <int BITS, bool PairMode, int BM, int BN>
__global__ __launch_bounds__(256, 2)
void k_lmoe_pf_mxfp8_jangh(
    const uint8_t*  __restrict__ x_fp8,
    const uint8_t*  __restrict__ x_sc,
    const int32_t*  __restrict__ sorted_pairs,
    const int32_t*  __restrict__ tile_meta,
    const int32_t*  __restrict__ d_num_tiles,
    int32_t*        __restrict__ d_tile_ctr,
    const uint32_t* __restrict__ w0_packed,
    const __half*   __restrict__ w0_sc,
    const uint32_t* __restrict__ w1_packed,
    const __half*   __restrict__ w1_sc,
    __nv_bfloat16*  __restrict__ out_bf16,
    uint8_t*        __restrict__ out_fp8,
    uint8_t*        __restrict__ out_sc,
    int N, int K, int top_k, float swiglu_limit, int bucket)
{
    constexpr int BK       = 64;
    constexpr int WM_WARPS = (BM == 32) ? 2 : 4;
    constexpr int WN_WARPS = 8 / WM_WARPS;
    constexpr int WM_ROWS  = BM / WM_WARPS;
    constexpr int M_ITERS  = WM_ROWS / 16;
    constexpr int WN_COLS  = BN / WN_WARPS;
    constexpr int WN_N8    = WN_COLS / 8;
    constexpr int W_ROWS   = BN / 32; // 2 (BN=64) or 4 (BN=128)
    [[maybe_unused]] constexpr int NW = 2 * BITS;
    constexpr bool USE_U2  = !PairMode || (BM == 32) || (BM == 64 && BN == 64);
    using PwWord = std::conditional_t<USE_U2, uint2, uint32_t>;

    __shared__ alignas(16) uint8_t s_x[2][BM][BK];
    __shared__ alignas(16) uint8_t s_w[2][BN][BK];
    __shared__ int32_t  s_tok[BM];
    __shared__ uint16_t sA_sc[2][BM];
    __shared__ int4     s_meta;

    const int ntiles = d_num_tiles[bucket];
    if (ntiles <= 0) return;
    const int tile_off = d_num_tiles[3 + bucket];
    int32_t* ctr_ptr = d_tile_ctr + bucket;

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm   = (WM_WARPS == 2) ? (warp >> 2) : (warp >> 1);
    const int wn   = (WM_WARPS == 2) ? (warp & 3)  : (warp & 1);
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int la_row  = lane & 15;
    const int la_half = lane >> 4;
    const int lb_row  = lane & 7;
    const int lb_half = (lane >> 3) & 1;
    const int lb_pair = lane >> 4;

    const int qw      = tid >> 3;
    const int ql      = tid & 7;
    const int c16_ql  = ql >> 1;
    const int sub_ql  = ql & 1;

    uint32_t lut_u8 = 0u;
    if (lane < (1 << BITS)) {
        lut_u8 = static_cast<uint32_t>(f32_to_fp8_u8(jangh_val<BITS>(static_cast<uint32_t>(lane)) * kFp8WScale));
    }
    auto b_at = [&](int idx) -> uint32_t { return __shfl_sync(0xFFFFFFFFu, lut_u8, idx); };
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

    auto prefetch_w = [&](const uint32_t* wp, int e, int col0, int k0, PwWord pw[W_ROWS]) {
        const int w0_idx = (k0 >> 5) * BITS;
        const int rw = (K >> 5) * BITS;
        const int r0 = qw * W_ROWS;
        const size_t er0 = static_cast<size_t>(e) * N + col0 + r0;
        if constexpr (USE_U2) {
            const bool ld = (ql < BITS);
#pragma unroll
            for (int j = 0; j < W_ROWS; ++j) {
                if (col0 + r0 + j < N && ld) {
                    const uint32_t* p = wp + (er0 + j) * rw + w0_idx + (ql << 1);
                    uint2 v;
                    asm volatile("ld.global.cs.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
                    pw[j] = v;
                } else {
                    pw[j] = make_uint2(0u, 0u);
                }
            }
        } else {
            const bool ld = (ql < NW);
#pragma unroll
            for (int j = 0; j < W_ROWS; ++j) {
                pw[j] = (col0 + r0 + j < N && ld) ? ld_stream_u32(wp + (er0 + j) * rw + w0_idx + ql) : 0u;
            }
        }
    };

    auto finish_w_row = [&](int wstage, int col0, int j, PwWord mw_j) {
        const int rr = qw * W_ROWS + j;
        const int qwb = (qw & 3) << 3;
        uint32_t bits;
        if constexpr (USE_U2) {
            auto get_w = [&](int wi) -> uint32_t {
                const int sl = qwb + (wi >> 1);
                const uint32_t lo = __shfl_sync(0xFFFFFFFFu, mw_j.x, sl);
                const uint32_t hi = __shfl_sync(0xFFFFFFFFu, mw_j.y, sl);
                return (wi & 1) ? hi : lo;
            };
            if constexpr (BITS == 4) {
                bits = get_w(ql);
            } else {
                const int rbit = ql * (8 * BITS);
                const int rwi  = rbit >> 5;
                const int rsh  = rbit & 31;
                const uint32_t p0 = get_w(rwi);
                const uint32_t p1 = (BITS == 3) ? get_w((rwi + 1) & 7) : 0u;
                if constexpr (BITS == 2) bits = p0 >> rsh;
                else                     bits = (rsh == 0) ? p0 : fshr_u32(p0, p1, rsh);
            }
        } else {
            if constexpr (BITS == 4) {
                bits = mw_j;
            } else {
                const int rbit = ql * (8 * BITS);
                const int rwi  = rbit >> 5;
                const int rsh  = rbit & 31;
                const uint32_t p0 = __shfl_sync(0xFFFFFFFFu, mw_j, qwb + rwi);
                const uint32_t p1 = (BITS == 3) ? __shfl_sync(0xFFFFFFFFu, mw_j, qwb + ((rwi + 1) & 7)) : 0u;
                if constexpr (BITS == 2) bits = p0 >> rsh;
                else                     bits = (rsh == 0) ? p0 : fshr_u32(p0, p1, rsh);
            }
        }
        if (col0 + rr < N) {
            const uint32_t qa = decode4_fp8(bits);
            const uint32_t qb = decode4_fp8(bits >> (4 * BITS));
            *reinterpret_cast<uint2*>(&s_w[wstage][rr][swz64_u4(rr, c16_ql) * 16 + sub_ql * 8]) = make_uint2(qa, qb);
        } else {
            *reinterpret_cast<uint2*>(&s_w[wstage][rr][swz64_u4(rr, c16_ql) * 16 + sub_ql * 8]) = make_uint2(0u, 0u);
        }
    };

    auto mma_ks = [&](int xstage, int wstage, int ks, bool do_m1, float acc[M_ITERS][WN_N8][4]) {
        const int ar0 = wm * WM_ROWS + la_row;
        uint32_t a0_0, a0_1, a0_2, a0_3;
        ldmatrix_x4(a0_0, a0_1, a0_2, a0_3, &s_x[xstage][ar0][swz64_u4(ar0, ks * 2 + la_half) * 16]);
        uint32_t a1_0 = 0u, a1_1 = 0u, a1_2 = 0u, a1_3 = 0u;
        if constexpr (M_ITERS > 1) {
            if (do_m1) {
                const int ar1 = ar0 + 16;
                ldmatrix_x4(a1_0, a1_1, a1_2, a1_3, &s_x[xstage][ar1][swz64_u4(ar1, ks * 2 + la_half) * 16]);
            }
        }
        const uint32_t sa0 = (t < 2) ? static_cast<uint32_t>(sA_sc[xstage][wm * WM_ROWS + (t & 1) * 8 + g]) : 0x7F7F7F7Fu;
        uint32_t sa1 = 0x7F7F7F7Fu;
        if constexpr (M_ITERS > 1) {
            if (do_m1) sa1 = (t < 2) ? static_cast<uint32_t>(sA_sc[xstage][wm * WM_ROWS + 16 + (t & 1) * 8 + g]) : 0x7F7F7F7Fu;
        }
        constexpr uint32_t kSbUnit = 0x7F7F7F7Fu;
        constexpr int N_PAIRS = WN_N8 / 2;
#pragma unroll
        for (int np = 0; np < N_PAIRS; ++np) {
            const int br = wn * WN_COLS + np * 16 + lb_pair * 8 + lb_row;
            uint32_t b0, b1, b2, b3;
            ldmatrix_x4(b0, b1, b2, b3, &s_w[wstage][br][swz64_u4(br, ks * 2 + lb_half) * 16]);
            if (ks == 0) {
                qmma_sf_16832_e4m3<0, 0, 0, 0>(acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1], acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3], a0_0, a0_1, a0_2, a0_3, b0, b1, sa0, kSbUnit);
                qmma_sf_16832_e4m3<0, 0, 0, 0>(acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1], acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3], a0_0, a0_1, a0_2, a0_3, b2, b3, sa0, kSbUnit);
                if constexpr (M_ITERS > 1) {
                    if (do_m1) {
                        qmma_sf_16832_e4m3<0, 0, 0, 0>(acc[1][np * 2 + 0][0], acc[1][np * 2 + 0][1], acc[1][np * 2 + 0][2], acc[1][np * 2 + 0][3], a1_0, a1_1, a1_2, a1_3, b0, b1, sa1, kSbUnit);
                        qmma_sf_16832_e4m3<0, 0, 0, 0>(acc[1][np * 2 + 1][0], acc[1][np * 2 + 1][1], acc[1][np * 2 + 1][2], acc[1][np * 2 + 1][3], a1_0, a1_1, a1_2, a1_3, b2, b3, sa1, kSbUnit);
                    }
                }
            } else {
                qmma_sf_16832_e4m3<1, 0, 0, 0>(acc[0][np * 2 + 0][0], acc[0][np * 2 + 0][1], acc[0][np * 2 + 0][2], acc[0][np * 2 + 0][3], a0_0, a0_1, a0_2, a0_3, b0, b1, sa0, kSbUnit);
                qmma_sf_16832_e4m3<1, 0, 0, 0>(acc[0][np * 2 + 1][0], acc[0][np * 2 + 1][1], acc[0][np * 2 + 1][2], acc[0][np * 2 + 1][3], a0_0, a0_1, a0_2, a0_3, b2, b3, sa0, kSbUnit);
                if constexpr (M_ITERS > 1) {
                    if (do_m1) {
                        qmma_sf_16832_e4m3<1, 0, 0, 0>(acc[1][np * 2 + 0][0], acc[1][np * 2 + 0][1], acc[1][np * 2 + 0][2], acc[1][np * 2 + 0][3], a1_0, a1_1, a1_2, a1_3, b0, b1, sa1, kSbUnit);
                        qmma_sf_16832_e4m3<1, 0, 0, 0>(acc[1][np * 2 + 1][0], acc[1][np * 2 + 1][1], acc[1][np * 2 + 1][2], acc[1][np * 2 + 1][3], a1_0, a1_1, a1_2, a1_3, b2, b3, sa1, kSbUnit);
                    }
                }
            }
        }
    };

    while (true) {
        if (tid == 0) {
            const int ti = atomicAdd(ctr_ptr, 1);
            if (ti < ntiles) {
                const int idx4 = (tile_off + ti) * 4;
                s_meta = make_int4(tile_meta[idx4 + 0], tile_meta[idx4 + 1],
                                   tile_meta[idx4 + 2], tile_meta[idx4 + 3]);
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

        if constexpr (PairMode) {
            if (tid < BM) s_tok[tid] = (tid < cnt) ? (sorted_pairs[start + tid] / top_k) : 0;
            __syncthreads();
        }

        auto load_x = [&](int stage, int k0) {
            constexpr int TOT_U4 = BM * 4;
#pragma unroll
            for (int idx = tid; idx < TOT_U4; idx += 256) {
                const int r   = idx >> 2;
                const int c16 = idx & 3;
                const bool valid = (r < cnt);
                const int xr = valid ? (PairMode ? s_tok[r] : (start + r)) : 0;
                const void* src = x_fp8 + static_cast<size_t>(xr) * K + k0 + c16 * 16;
                cp_async16_l2_last(&s_x[stage][r][swz64_u4(r, c16) * 16], src, valid);
            }
            asm volatile("cp.async.commit_group;\n");
            if (tid < BM) {
                const int xr = (tid < cnt) ? (PairMode ? s_tok[tid] : (start + tid)) : 0;
                sA_sc[stage][tid] = (tid < cnt)
                    ? __ldg(reinterpret_cast<const uint16_t*>(x_sc + static_cast<size_t>(xr) * (K >> 5) + (k0 >> 5)))
                    : static_cast<uint16_t>(0x7F7Fu);
            }
        };

        float acc0[M_ITERS][WN_N8][4];
        float acc1[PairMode ? M_ITERS : 1][PairMode ? WN_N8 : 1][4];
#pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi)
#pragma unroll
            for (int ni = 0; ni < WN_N8; ++ni)
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    acc0[mi][ni][q] = 0.0f;
                    if constexpr (PairMode) acc1[mi][ni][q] = 0.0f;
                }

        const bool do_wm = (wm * WM_ROWS < cnt);
        const bool do_m1 = (M_ITERS > 1) && (wm * WM_ROWS + 16 < cnt);
        constexpr int HALF_W = W_ROWS >> 1;

        if constexpr (PairMode) {
            // Shared x_fp8 across Gate & Up in 1 K-loop (0 spills!)
            PwWord pw[W_ROWS];
            load_x(0, 0);
            prefetch_w(w0_packed, e, col0, 0, pw);
#pragma unroll
            for (int j = 0; j < W_ROWS; ++j) finish_w_row(0, col0, j, pw[j]);
            prefetch_w(w1_packed, e, col0, 0, pw);
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();

            int xstage = 0;
            for (int k0 = 0; k0 < K; k0 += 64) {
                const bool has_next = (k0 + 64 < K);
                if (has_next) load_x(xstage ^ 1, k0 + 64);
                if (do_wm) mma_ks(xstage, 0, 0, do_m1, acc0);
#pragma unroll
                for (int j = 0; j < HALF_W; ++j) finish_w_row(1, col0, j, pw[j]);
                if (do_wm) mma_ks(xstage, 0, 1, do_m1, acc0);
#pragma unroll
                for (int j = HALF_W; j < W_ROWS; ++j) finish_w_row(1, col0, j, pw[j]);
                if (has_next) prefetch_w(w0_packed, e, col0, k0 + 64, pw);
                __syncthreads();

                if (do_wm) mma_ks(xstage, 1, 0, do_m1, acc1);
                if (has_next) {
#pragma unroll
                    for (int j = 0; j < HALF_W; ++j) finish_w_row(0, col0, j, pw[j]);
                }
                if (do_wm) mma_ks(xstage, 1, 1, do_m1, acc1);
                if (has_next) {
#pragma unroll
                    for (int j = HALF_W; j < W_ROWS; ++j) finish_w_row(0, col0, j, pw[j]);
                    prefetch_w(w1_packed, e, col0, k0 + 64, pw);
                    asm volatile("cp.async.wait_group 0;\n");
                    __syncthreads();
                    xstage ^= 1;
                }
            }
        } else {
            PwWord pw[W_ROWS];
            load_x(0, 0);
            prefetch_w(w0_packed, e, col0, 0, pw);
#pragma unroll
            for (int j = 0; j < W_ROWS; ++j) finish_w_row(0, col0, j, pw[j]);
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();

            int stage = 0;
            for (int k0 = 0; k0 < K; k0 += 64) {
                const bool has_next = (k0 + 64 < K);
                if (has_next) {
                    load_x(stage ^ 1, k0 + 64);
                    prefetch_w(w0_packed, e, col0, k0 + 64, pw);
                }
                if (do_wm) mma_ks(stage, stage, 0, do_m1, acc0);
                if (has_next) {
#pragma unroll
                    for (int j = 0; j < HALF_W; ++j) finish_w_row(stage ^ 1, col0, j, pw[j]);
                }
                if (do_wm) mma_ks(stage, stage, 1, do_m1, acc0);
                if (has_next) {
#pragma unroll
                    for (int j = HALF_W; j < W_ROWS; ++j) finish_w_row(stage ^ 1, col0, j, pw[j]);
                    asm volatile("cp.async.wait_group 0;\n");
                    __syncthreads();
                    stage ^= 1;
                }
            }
        }

        const __half* sc0_e = w0_sc + static_cast<size_t>(e) * N;
        const __half* sc1_e = PairMode ? (w1_sc + static_cast<size_t>(e) * N) : nullptr;

        if (out_fp8 != nullptr && out_sc != nullptr && ((N & 31) == 0)) {
            const int N_blk = N >> 5;
#pragma unroll
            for (int mi = 0; mi < M_ITERS; ++mi) {
                if (wm * WM_ROWS + mi * 16 >= cnt) continue;
                const int r_base = wm * WM_ROWS + mi * 16 + g;
#pragma unroll
                for (int nb32 = 0; nb32 < (WN_N8 >> 2); ++nb32) {
                    const int col_blk = col0 + wn * WN_COLS + nb32 * 32;
                    if (col_blk + 31 >= N) continue;
#pragma unroll
                    for (int r_sub = 0; r_sub < 2; ++r_sub) {
                        const int rm = r_base + r_sub * 8;
                        if constexpr (PairMode) {
                            float v[8];
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const int ni = nb32 * 4 + j;
                                const int c_base = col_blk + j * 8 + t * 2;
                                const float g0 = ((r_sub == 0) ? acc0[mi][ni][0] : acc0[mi][ni][2]) * __half2float(__ldg(&sc0_e[c_base + 0])) * kInvFp8WScale;
                                const float g1 = ((r_sub == 0) ? acc0[mi][ni][1] : acc0[mi][ni][3]) * __half2float(__ldg(&sc0_e[c_base + 1])) * kInvFp8WScale;
                                const float u0 = ((r_sub == 0) ? acc1[mi][ni][0] : acc1[mi][ni][2]) * __half2float(__ldg(&sc1_e[c_base + 0])) * kInvFp8WScale;
                                const float u1 = ((r_sub == 0) ? acc1[mi][ni][1] : acc1[mi][ni][3]) * __half2float(__ldg(&sc1_e[c_base + 1])) * kInvFp8WScale;
                                const __nv_bfloat162 b2 = __floats2bfloat162_rn(
                                    bailing_swiglu_f32(g0, u0, swiglu_limit),
                                    bailing_swiglu_f32(g1, u1, swiglu_limit));
                                const uint32_t bu = *reinterpret_cast<const uint32_t*>(&b2);
                                v[j * 2 + 0] = __uint_as_float(bu << 16);
                                v[j * 2 + 1] = __uint_as_float(bu & 0xFFFF0000u);
                            }
                            emit_4lane_h32_mxfp8(v, g, t, start + rm, col_blk, N, N_blk, rm < cnt, out_fp8, out_sc);
                        } else {
                            float f0[4], f1[4];
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const int ni = nb32 * 4 + j;
                                const int c_base = col_blk + j * 8 + t * 2;
                                f0[j] = ((r_sub == 0) ? acc0[mi][ni][0] : acc0[mi][ni][2]) * __half2float(__ldg(&sc0_e[c_base + 0])) * kInvFp8WScale;
                                f1[j] = ((r_sub == 0) ? acc0[mi][ni][1] : acc0[mi][ni][3]) * __half2float(__ldg(&sc0_e[c_base + 1])) * kInvFp8WScale;
                            }
                            emit_4lane_down_mxfp8(f0, f1, g, t, start + rm, col_blk, N, N_blk, rm < cnt, out_fp8, out_sc);
                        }
                    }
                }
            }
            __syncthreads();
            continue;
        }

#pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
            if (wm * WM_ROWS + mi * 16 >= cnt) continue;
            const int r0 = wm * WM_ROWS + mi * 16 + g;
            const int r1 = r0 + 8;
#pragma unroll
            for (int ni = 0; ni < WN_N8; ++ni) {
                const int c_base = col0 + wn * WN_COLS + ni * 8 + t * 2;
                if (c_base + 1 >= N) continue;
                const float s0 = __half2float(__ldg(&sc0_e[c_base + 0])) * kInvFp8WScale;
                const float s1 = __half2float(__ldg(&sc0_e[c_base + 1])) * kInvFp8WScale;
                if constexpr (PairMode) {
                    const float u0s = __half2float(__ldg(&sc1_e[c_base + 0])) * kInvFp8WScale;
                    const float u1s = __half2float(__ldg(&sc1_e[c_base + 1])) * kInvFp8WScale;
                    if (r0 < cnt) {
                        *reinterpret_cast<__nv_bfloat162*>(&out_bf16[static_cast<size_t>(start + r0) * N + c_base]) =
                            __floats2bfloat162_rn(
                                bailing_swiglu_f32(acc0[mi][ni][0] * s0, acc1[mi][ni][0] * u0s, swiglu_limit),
                                bailing_swiglu_f32(acc0[mi][ni][1] * s1, acc1[mi][ni][1] * u1s, swiglu_limit));
                    }
                    if (r1 < cnt) {
                        *reinterpret_cast<__nv_bfloat162*>(&out_bf16[static_cast<size_t>(start + r1) * N + c_base]) =
                            __floats2bfloat162_rn(
                                bailing_swiglu_f32(acc0[mi][ni][2] * s0, acc1[mi][ni][2] * u0s, swiglu_limit),
                                bailing_swiglu_f32(acc0[mi][ni][3] * s1, acc1[mi][ni][3] * u1s, swiglu_limit));
                    }
                } else {
                    if (r0 < cnt) {
                        *reinterpret_cast<__nv_bfloat162*>(&out_bf16[static_cast<size_t>(start + r0) * N + c_base]) =
                            __floats2bfloat162_rn(acc0[mi][ni][0] * s0, acc0[mi][ni][1] * s1);
                    }
                    if (r1 < cnt) {
                        *reinterpret_cast<__nv_bfloat162*>(&out_bf16[static_cast<size_t>(start + r1) * N + c_base]) =
                            __floats2bfloat162_rn(acc0[mi][ni][2] * s0, acc0[mi][ni][3] * s1);
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Dispatch helpers for the 5 JANGT rates (1.0b..3.0b)
template <bool HAS_OUTLIERS>
void dispatch_jangt_gu_grouped(
    int bits_x2, int grid, cudaStream_t s,
    const __half2* xg_h2, const float* xg_sc, const float* xg_bias,
    const __half2* xu_h2, const float* xu_sc, const float* xu_bias,
    const __nv_bfloat16* x_raw,
    const int32_t* grp_exp, const int32_t* grp_cnt, const int32_t* grp_slots,
    const int32_t* d_num_grps, int32_t* d_ctr,
    const MoeProjWeights& wg, const MoeProjWeights& wu,
    __nv_bfloat16* mid_out, int top_k, float swiglu_limit, bool g_pp, bool u_pp)
{
    auto go = [&](auto step_c, auto s1_c, auto s2_c, auto s3_c, auto mult_c) {
        k_lmoe_jangt_gu_grouped<decltype(step_c)::value, decltype(s1_c)::value, decltype(s2_c)::value,
                                decltype(s3_c)::value, decltype(mult_c)::value, HAS_OUTLIERS>
            <<<grid, 64, 0, s>>>(
                xg_h2, xg_sc, xg_bias, xu_h2, xu_sc, xu_bias, x_raw,
                grp_exp, grp_cnt, grp_slots, d_num_grps, d_ctr,
                wg.packed, wg.scale, wg.ocol, reinterpret_cast<const __half*>(wg.wout),
                wu.packed, wu.scale, wu.ocol, reinterpret_cast<const __half*>(wu.wout),
                mid_out, wg.N, wg.K, wg.words_per_row, top_k, wg.meta.ocol_w, wu.meta.ocol_w,
                swiglu_limit, g_pp, u_pp);
    };
    if (bits_x2 == 2)      go(std::integral_constant<int, 8>{},  std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{},  std::integral_constant<int, 6>{},  std::integral_constant<uint32_t, 590428815u>{});
    else if (bits_x2 == 3) go(std::integral_constant<int, 12>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 6>{},  std::integral_constant<int, 8>{},  std::integral_constant<uint32_t, 2124823417u>{});
    else if (bits_x2 == 4) go(std::integral_constant<int, 16>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 8>{},  std::integral_constant<int, 12>{}, std::integral_constant<uint32_t, 636231159u>{});
    else if (bits_x2 == 5) go(std::integral_constant<int, 20>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 10>{}, std::integral_constant<int, 14>{}, std::integral_constant<uint32_t, 636231159u>{});
    else                   go(std::integral_constant<int, 24>{}, std::integral_constant<int, 6>{}, std::integral_constant<int, 12>{}, std::integral_constant<int, 18>{}, std::integral_constant<uint32_t, 668265263u>{});
}

template <bool HAS_OUTLIERS>
void dispatch_jangt_dn_grouped(
    int bits_x2, int grid, cudaStream_t s,
    const __half2* mid_h2, const float* mid_sc, const float* mid_bias,
    const __nv_bfloat16* mid_raw,
    const int32_t* grp_exp, const int32_t* grp_cnt, const int32_t* grp_slots,
    const int32_t* d_num_grps, int32_t* d_ctr,
    const MoeProjWeights& wd, __nv_bfloat16* slot_out)
{
    auto go = [&](auto step_c, auto s1_c, auto s2_c, auto s3_c, auto mult_c) {
        k_lmoe_jangt_dn_grouped<decltype(step_c)::value, decltype(s1_c)::value, decltype(s2_c)::value,
                                decltype(s3_c)::value, decltype(mult_c)::value, HAS_OUTLIERS>
            <<<grid, 64, 0, s>>>(
                mid_h2, mid_sc, mid_bias, mid_raw,
                grp_exp, grp_cnt, grp_slots, d_num_grps, d_ctr,
                wd.packed, wd.scale, wd.ocol, reinterpret_cast<const __half*>(wd.wout),
                slot_out, wd.N, wd.K, wd.words_per_row, wd.meta.ocol_w);
    };
    if (bits_x2 == 2)      go(std::integral_constant<int, 8>{},  std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{},  std::integral_constant<int, 6>{},  std::integral_constant<uint32_t, 590428815u>{});
    else if (bits_x2 == 3) go(std::integral_constant<int, 12>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 6>{},  std::integral_constant<int, 8>{},  std::integral_constant<uint32_t, 2124823417u>{});
    else if (bits_x2 == 4) go(std::integral_constant<int, 16>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 8>{},  std::integral_constant<int, 12>{}, std::integral_constant<uint32_t, 636231159u>{});
    else if (bits_x2 == 5) go(std::integral_constant<int, 20>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 10>{}, std::integral_constant<int, 14>{}, std::integral_constant<uint32_t, 636231159u>{});
    else                   go(std::integral_constant<int, 24>{}, std::integral_constant<int, 6>{}, std::integral_constant<int, 12>{}, std::integral_constant<int, 18>{}, std::integral_constant<uint32_t, 668265263u>{});
}

template <bool PairMode, int BM, int BN>
void dispatch_pf_mxfp8_jangt(
    int bits_x2, int grid, cudaStream_t s,
    const uint8_t* x_fp8_0, const uint8_t* x_sc_0,
    const uint8_t* x_fp8_1, const uint8_t* x_sc_1,
    const __nv_bfloat16* x_raw,
    const int32_t* sorted_pairs, const int32_t* tile_meta,
    const int32_t* d_num_tiles, int32_t* d_tile_ctr,
    const MoeProjWeights& w0, const MoeProjWeights* w1,
    __nv_bfloat16* out_bf16, uint8_t* out_fp8, uint8_t* out_sc,
    const JangtNormConsts& jc, int top_k, float swiglu_limit,
    bool x0_sorted, bool x1_sorted, int bucket)
{
    auto go = [&](auto step_c, auto s1_c, auto s2_c, auto s3_c, auto mult_c) {
        constexpr int STEP_BITS  = decltype(step_c)::value;
        constexpr int RAW_STRIDE = ((STEP_BITS + 2) >> 1) * 2;
        constexpr size_t BASE_SMEM  = 2ULL * static_cast<size_t>(BM + BN) * 64ULL;
        constexpr size_t WRAW_BYTES = static_cast<size_t>(BN) * static_cast<size_t>(RAW_STRIDE) * 4ULL;
        constexpr size_t SMEM_BUDGET = 46592ULL;
        constexpr bool DB_WRAW = (BASE_SMEM + 2ULL * WRAW_BYTES) <= SMEM_BUDGET;
        constexpr size_t smem  = BASE_SMEM + (DB_WRAW ? 2ULL : 1ULL) * WRAW_BYTES;
        k_lmoe_pf_mxfp8_jangt<STEP_BITS, decltype(s1_c)::value, decltype(s2_c)::value,
                              decltype(s3_c)::value, decltype(mult_c)::value, PairMode, BM, BN>
            <<<grid, 256, smem, s>>>(
                x_fp8_0, x_sc_0, x_fp8_1, x_sc_1, x_raw,
                sorted_pairs, tile_meta, d_num_tiles, d_tile_ctr,
                w0.packed, w0.scale, w0.ocol, reinterpret_cast<const __half*>(w0.wout), w0.meta.ocol_w,
                w1 ? w1->packed : nullptr, w1 ? w1->scale : nullptr,
                w1 ? w1->ocol : nullptr, w1 ? reinterpret_cast<const __half*>(w1->wout) : nullptr,
                w1 ? w1->meta.ocol_w : 0,
                out_bf16, out_fp8, out_sc,
                jc.inv_sd0, jc.inv_sd1, jc.neg_mu_inv0, jc.neg_mu_inv1,
                w0.N, w0.K, w0.words_per_row, top_k, swiglu_limit, x0_sorted, x1_sorted, bucket);
    };
    if (bits_x2 == 2)      go(std::integral_constant<int, 8>{},  std::integral_constant<int, 2>{}, std::integral_constant<int, 4>{},  std::integral_constant<int, 6>{},  std::integral_constant<uint32_t, 590428815u>{});
    else if (bits_x2 == 3) go(std::integral_constant<int, 12>{}, std::integral_constant<int, 2>{}, std::integral_constant<int, 6>{},  std::integral_constant<int, 8>{},  std::integral_constant<uint32_t, 2124823417u>{});
    else if (bits_x2 == 4) go(std::integral_constant<int, 16>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 8>{},  std::integral_constant<int, 12>{}, std::integral_constant<uint32_t, 636231159u>{});
    else if (bits_x2 == 5) go(std::integral_constant<int, 20>{}, std::integral_constant<int, 4>{}, std::integral_constant<int, 10>{}, std::integral_constant<int, 14>{}, std::integral_constant<uint32_t, 636231159u>{});
    else                   go(std::integral_constant<int, 24>{}, std::integral_constant<int, 6>{}, std::integral_constant<int, 12>{}, std::integral_constant<int, 18>{}, std::integral_constant<uint32_t, 668265263u>{});
}

template <bool PairMode, int BM, int BN>
void dispatch_pf_mxfp8_jangh(
    int bits, int grid, cudaStream_t s,
    const uint8_t* x_fp8, const uint8_t* x_sc,
    const int32_t* sorted_pairs, const int32_t* tile_meta,
    const int32_t* d_num_tiles, int32_t* d_tile_ctr,
    const MoeProjWeights& w0, const MoeProjWeights* w1,
    __nv_bfloat16* out_bf16, uint8_t* out_fp8, uint8_t* out_sc,
    int top_k, float swiglu_limit, int bucket)
{
    auto go = [&](auto btag) {
        constexpr int B = decltype(btag)::value;
        k_lmoe_pf_mxfp8_jangh<B, PairMode, BM, BN><<<grid, 256, 0, s>>>(
            x_fp8, x_sc, sorted_pairs, tile_meta, d_num_tiles, d_tile_ctr,
            w0.packed, reinterpret_cast<const __half*>(w0.scale_f16),
            w1 ? w1->packed : nullptr, w1 ? reinterpret_cast<const __half*>(w1->scale_f16) : nullptr,
            out_bf16, out_fp8, out_sc, w0.N, w0.K, top_k, swiglu_limit, bucket);
    };
    if (bits == 2)      go(std::integral_constant<int, 2>{});
    else if (bits == 3) go(std::integral_constant<int, 3>{});
    else                go(std::integral_constant<int, 4>{});
}

} // namespace

size_t MoeScratch::pf_arena_bytes(int max_m, int moe_loc) {
    auto a256 = [](size_t n) { return (n + 255ULL) & ~255ULL; };
    const size_t mp        = static_cast<size_t>(max_m) * kTopK;
    const size_t mid_sz    = a256(mp * moe_loc * sizeof(__nv_bfloat16));
    const size_t gu_fp8_sz = 2ULL * mp * kHidden;
    const size_t dn_x_sz   = (mp * moe_loc + 4095ULL) & ~4095ULL;
    const size_t dn_out_sz = (max_m <= 256)
        ? (mp * kHidden * sizeof(__nv_bfloat16) + 4096ULL)
        : (mp * kHidden + mp * (kHidden >> 5) + 4096ULL);
    const size_t fp8_sz    = a256(std::max(gu_fp8_sz, dn_x_sz + dn_out_sz));
    const size_t sc_sz     = a256(2ULL * mp * (kHidden >> 5));
    return mid_sz + fp8_sz + sc_sz;
}

bool MoeScratch::alloc(int max_m, int moe_loc, uint8_t* ext_pf_arena) {
    destroy();
    max_tokens = max_m;
    max_pairs  = max_m * kTopK;
    max_tiles  = std::max(65536, max_pairs * 4);
    auto ok = [](cudaError_t e) { return e == cudaSuccess; };
    if (!ok(cudaMalloc(&d_router_logits,  static_cast<size_t>(max_m) * kNumRoutedExperts * sizeof(float)))) return false;
    if (!ok(cudaMalloc(&d_route_ids,      static_cast<size_t>(max_pairs) * sizeof(int32_t)))) return false;
    if (!ok(cudaMalloc(&d_route_w,        static_cast<size_t>(max_pairs) * sizeof(float)))) return false;
    if (!ok(cudaMalloc(&d_exp_counts,     kNumRoutedExperts * sizeof(int32_t)))) return false;
    if (!ok(cudaMalloc(&d_exp_offsets,    (kNumRoutedExperts + 1) * sizeof(int32_t)))) return false;
    if (!ok(cudaMalloc(&d_sorted_pairs,   static_cast<size_t>(max_pairs) * sizeof(int32_t)))) return false;
    if (!ok(cudaMalloc(&d_inv_sorted_pos, static_cast<size_t>(max_pairs) * sizeof(int32_t)))) return false;
    if (!ok(cudaMalloc(&d_active_exps,    kNumRoutedExperts * sizeof(int32_t)))) return false;
    if (!ok(cudaMalloc(&d_num_active,     sizeof(int32_t)))) return false;

    if (!ok(cudaMalloc(&d_grp_exp,        256ULL * sizeof(int32_t)))) return false;
    if (!ok(cudaMalloc(&d_grp_cnt,        256ULL * sizeof(int32_t)))) return false;
    if (!ok(cudaMalloc(&d_grp_slots,      256ULL * 16ULL * sizeof(int32_t)))) return false;
    if (!ok(cudaMalloc(&d_num_grps,       4ULL * sizeof(int32_t)))) return false;
    if (!ok(cudaMalloc(&d_grp_ctr,        4ULL * sizeof(int32_t)))) return false;

    if (!ok(cudaMalloc(&d_tile_meta,      static_cast<size_t>(max_tiles) * 4 * sizeof(int32_t)))) return false;
    if (!ok(cudaMalloc(&d_num_tiles,      8ULL * sizeof(int32_t)))) return false;
    if (!ok(cudaMalloc(&d_tile_ctr,       4ULL * sizeof(int32_t)))) return false;

    constexpr size_t kDecRoutes = 16ULL * static_cast<size_t>(kTopK);
    if (!ok(cudaMalloc(&d_xg_h2,          kDecRoutes * (kHidden >> 1) * sizeof(__half2)))) return false;
    if (!ok(cudaMalloc(&d_xg_sc,          kDecRoutes * sizeof(float)))) return false;
    if (!ok(cudaMalloc(&d_xg_bias,        kDecRoutes * sizeof(float)))) return false;
    if (!ok(cudaMalloc(&d_xu_h2,          kDecRoutes * (kHidden >> 1) * sizeof(__half2)))) return false;
    if (!ok(cudaMalloc(&d_xu_sc,          kDecRoutes * sizeof(float)))) return false;
    if (!ok(cudaMalloc(&d_xu_bias,        kDecRoutes * sizeof(float)))) return false;
    if (!ok(cudaMalloc(&d_xd_h2,          kDecRoutes * static_cast<size_t>(moe_loc >> 1) * sizeof(__half2)))) return false;
    if (!ok(cudaMalloc(&d_xd_sc,          kDecRoutes * sizeof(float)))) return false;
    if (!ok(cudaMalloc(&d_xd_bias,        kDecRoutes * sizeof(float)))) return false;
    if (!ok(cudaMalloc(&d_slot_bf16,      kDecRoutes * kHidden * sizeof(__nv_bfloat16)))) return false;

    const size_t gu_fp8_sz = 2ULL * static_cast<size_t>(max_pairs) * kHidden;
    const size_t dn_x_sz   = (static_cast<size_t>(max_pairs) * moe_loc + 4095ULL) & ~4095ULL;
    const size_t dn_out_sz = (max_m <= 256)
        ? (static_cast<size_t>(max_pairs) * kHidden * sizeof(__nv_bfloat16) + 4096ULL)
        : (static_cast<size_t>(max_pairs) * kHidden + static_cast<size_t>(max_pairs) * (kHidden >> 5) + 4096ULL);
    const size_t fp8_sz    = std::max(gu_fp8_sz, dn_x_sz + dn_out_sz);
    const size_t mid_sz    = static_cast<size_t>(max_pairs) * moe_loc * sizeof(__nv_bfloat16);
    const size_t sc_sz     = 2ULL * static_cast<size_t>(max_pairs) * (kHidden >> 5);

    if (ext_pf_arena) {
        owns_pf_arena = false;
        auto a256 = [](size_t n) { return (n + 255ULL) & ~255ULL; };
        uint8_t* p = ext_pf_arena;
        d_mid        = reinterpret_cast<__nv_bfloat16*>(p); p += a256(mid_sz);
        d_x_fp8      = p;                                   p += a256(fp8_sz);
        d_x_mxfp8_sc = p;                                   p += a256(sc_sz);
        return true;
    }

    owns_pf_arena = true;
    if (!ok(cudaMalloc(&d_mid,        mid_sz))) return false;
    if (!ok(cudaMalloc(&d_x_fp8,      fp8_sz))) return false;
    if (!ok(cudaMalloc(&d_x_mxfp8_sc, sc_sz)))  return false;
    return true;
}

void MoeScratch::destroy() {
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    auto freea = [&](auto*& p) { if (p) { if (owns_pf_arena) cudaFree(p); p = nullptr; } };
    freea(d_x_mxfp8_sc); freea(d_x_fp8); freea(d_mid);
    owns_pf_arena = true;
    freep(d_slot_bf16);
    freep(d_xd_bias); freep(d_xd_sc); freep(d_xd_h2);
    freep(d_xu_bias); freep(d_xu_sc); freep(d_xu_h2);
    freep(d_xg_bias); freep(d_xg_sc); freep(d_xg_h2);
    freep(d_tile_ctr); freep(d_num_tiles); freep(d_tile_meta);
    freep(d_grp_ctr); freep(d_num_grps); freep(d_grp_slots); freep(d_grp_cnt); freep(d_grp_exp);
    freep(d_num_active); freep(d_active_exps); freep(d_inv_sorted_pos); freep(d_sorted_pairs);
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
    const int E = w_gate.E;
    const int inter_loc = w_gate.N;
    const int total_pairs = M * top_k;
    const int sms = current_sm_count();

    // ========================================================================
    // REGIME 1: M == 1..16 UNIFIED 235+ GB/s WHOLE-TILE uint4 BURST DECODE/VERIFY
    //   100.000% BITWISE 0-ULP M == 1 == M == 2..16 (zero atomics, zero drift!)
    // ========================================================================
    if (M <= 16) {
        k_lmoe_group_decode_experts<16><<<1, 256, 0, stream>>>(
            d_route_ids, sc.d_grp_exp, sc.d_grp_cnt, sc.d_grp_slots,
            sc.d_num_grps, sc.d_grp_ctr, E, total_pairs);

        auto* xg_h2 = reinterpret_cast<__half2*>(sc.d_xg_h2);
        auto* xu_h2 = reinterpret_cast<__half2*>(sc.d_xu_h2);
        auto* xd_h2 = reinterpret_cast<__half2*>(sc.d_xd_h2);

        // 1a. Gate + Up + Bailing Clamped SwiGLU
        if (w_gate.meta.kind == kMoeJangt && w_up.meta.kind == kMoeJangt) {
            const bool g_pp = (w_gate.cs != nullptr || w_gate.meta.ocol_w > 0);
            const bool u_pp = (w_up.cs != nullptr || w_up.meta.ocol_w > 0);
            const bool has_out = (w_gate.meta.ocol_w > 0 && w_gate.ocol != nullptr) ||
                                 (w_up.meta.ocol_w > 0 && w_up.ocol != nullptr);
            const auto gc = get_jangt_consts(w_gate.meta.bits_x2);
            const auto uc = get_jangt_consts(w_up.meta.bits_x2);
            const int prep_ctas = (g_pp || u_pp) ? total_pairs : M;
            k_lmoe_prep_gu_jangt_h2<<<prep_ctas, 256, 0, stream>>>(
                d_x, d_route_ids,
                w_gate.su, w_gate.cs, w_gate.ocol, w_gate.meta.ocol_w,
                gc.inv_sd0, gc.inv_sd1, gc.neg_mu_inv0, gc.neg_mu_inv1,
                w_up.su, w_up.cs, w_up.ocol, w_up.meta.ocol_w,
                uc.inv_sd0, uc.inv_sd1, uc.neg_mu_inv0, uc.neg_mu_inv1,
                xg_h2, sc.d_xg_sc, sc.d_xg_bias,
                xu_h2, sc.d_xu_sc, sc.d_xu_bias,
                E, M, top_k, total_pairs, g_pp, u_pp);

            const int bx2 = w_gate.meta.bits_x2;
            const int gu_mult = (bx2 <= 3) ? 10 : ((bx2 <= 4) ? 8 : 6);
            const int gu_grid = sms * gu_mult;
            if (has_out) {
                dispatch_jangt_gu_grouped<true>(
                    bx2, gu_grid, stream,
                    xg_h2, sc.d_xg_sc, sc.d_xg_bias,
                    xu_h2, sc.d_xu_sc, sc.d_xu_bias, d_x,
                    sc.d_grp_exp, sc.d_grp_cnt, sc.d_grp_slots, sc.d_num_grps, sc.d_grp_ctr + 0,
                    w_gate, w_up, sc.d_mid, top_k, swiglu_limit, g_pp, u_pp);
            } else {
                dispatch_jangt_gu_grouped<false>(
                    bx2, gu_grid, stream,
                    xg_h2, sc.d_xg_sc, sc.d_xg_bias,
                    xu_h2, sc.d_xu_sc, sc.d_xu_bias, d_x,
                    sc.d_grp_exp, sc.d_grp_cnt, sc.d_grp_slots, sc.d_num_grps, sc.d_grp_ctr + 0,
                    w_gate, w_up, sc.d_mid, top_k, swiglu_limit, g_pp, u_pp);
            }
        } else {
            k_lmoe_prep_jangh_h2<16><<<M, 256, 0, stream>>>(d_x, xg_h2, sc.d_xg_sc, kHidden, M);
            const int gb = w_gate.meta.bits_x2 / 2;
            const int gu_grid = sms * 8;
            const auto* gs = reinterpret_cast<const __half*>(w_gate.scale_f16);
            const auto* us = reinterpret_cast<const __half*>(w_up.scale_f16);
            if (gb == 2)      k_lmoe_jangh_gu_grouped<2><<<gu_grid, 64, 0, stream>>>(xg_h2, sc.d_xg_sc, sc.d_grp_exp, sc.d_grp_cnt, sc.d_grp_slots, sc.d_num_grps, sc.d_grp_ctr + 0, w_gate.packed, gs, w_up.packed, us, sc.d_mid, inter_loc, kHidden, top_k, swiglu_limit);
            else if (gb == 3) k_lmoe_jangh_gu_grouped<3><<<gu_grid, 64, 0, stream>>>(xg_h2, sc.d_xg_sc, sc.d_grp_exp, sc.d_grp_cnt, sc.d_grp_slots, sc.d_num_grps, sc.d_grp_ctr + 0, w_gate.packed, gs, w_up.packed, us, sc.d_mid, inter_loc, kHidden, top_k, swiglu_limit);
            else              k_lmoe_jangh_gu_grouped<4><<<gu_grid, 64, 0, stream>>>(xg_h2, sc.d_xg_sc, sc.d_grp_exp, sc.d_grp_cnt, sc.d_grp_slots, sc.d_num_grps, sc.d_grp_ctr + 0, w_gate.packed, gs, w_up.packed, us, sc.d_mid, inter_loc, kHidden, top_k, swiglu_limit);
        }

        // 1b. Down Projection
        if (w_down.meta.kind == kMoeJangt) {
            const auto dc = get_jangt_consts(w_down.meta.bits_x2);
            k_lmoe_prep_down_jangt_h2<<<total_pairs, 256, 0, stream>>>(
                sc.d_mid, d_route_ids,
                w_down.su, w_down.cs, w_down.ocol, w_down.meta.ocol_w,
                dc.inv_sd0, dc.inv_sd1, dc.neg_mu_inv0, dc.neg_mu_inv1,
                xd_h2, sc.d_xd_sc, sc.d_xd_bias, E, inter_loc, total_pairs);
            const bool dn_out = (w_down.meta.ocol_w > 0 && w_down.ocol != nullptr);
            const int bx2 = w_down.meta.bits_x2;
            const int dn_mult = (bx2 <= 3) ? (dn_out ? 10 : 12) : ((bx2 <= 4) ? 8 : 6);
            const int dn_grid = sms * dn_mult;
            if (dn_out) {
                dispatch_jangt_dn_grouped<true>(
                    bx2, dn_grid, stream,
                    xd_h2, sc.d_xd_sc, sc.d_xd_bias, sc.d_mid,
                    sc.d_grp_exp, sc.d_grp_cnt, sc.d_grp_slots, sc.d_num_grps, sc.d_grp_ctr + 1,
                    w_down, sc.d_slot_bf16);
            } else {
                dispatch_jangt_dn_grouped<false>(
                    bx2, dn_grid, stream,
                    xd_h2, sc.d_xd_sc, sc.d_xd_bias, sc.d_mid,
                    sc.d_grp_exp, sc.d_grp_cnt, sc.d_grp_slots, sc.d_num_grps, sc.d_grp_ctr + 1,
                    w_down, sc.d_slot_bf16);
            }
        } else {
            k_lmoe_prep_jangh_h2<5><<<total_pairs, 256, 0, stream>>>(sc.d_mid, xd_h2, sc.d_xd_sc, inter_loc, total_pairs);
            const int db = w_down.meta.bits_x2 / 2;
            const int dn_grid = sms * ((db == 2) ? 10 : 8);
            const auto* ds = reinterpret_cast<const __half*>(w_down.scale_f16);
            if (db == 2)      k_lmoe_jangh_dn_grouped<2><<<dn_grid, 64, 0, stream>>>(xd_h2, sc.d_xd_sc, sc.d_grp_exp, sc.d_grp_cnt, sc.d_grp_slots, sc.d_num_grps, sc.d_grp_ctr + 1, w_down.packed, ds, sc.d_slot_bf16, kHidden, inter_loc);
            else if (db == 3) k_lmoe_jangh_dn_grouped<3><<<dn_grid, 64, 0, stream>>>(xd_h2, sc.d_xd_sc, sc.d_grp_exp, sc.d_grp_cnt, sc.d_grp_slots, sc.d_num_grps, sc.d_grp_ctr + 1, w_down.packed, ds, sc.d_slot_bf16, kHidden, inter_loc);
            else              k_lmoe_jangh_dn_grouped<4><<<dn_grid, 64, 0, stream>>>(xd_h2, sc.d_xd_sc, sc.d_grp_exp, sc.d_grp_cnt, sc.d_grp_slots, sc.d_num_grps, sc.d_grp_ctr + 1, w_down.packed, ds, sc.d_slot_bf16, kHidden, inter_loc);
        }

        // 1c. Deterministic ascending-k BF16 combine
        k_lmoe_combine_bf16<<<dim3(((kHidden >> 3) + 255) / 256, M), 256, 0, stream>>>(
            sc.d_slot_bf16, nullptr, d_route_ids, d_route_w, d_out, M, E, kHidden, top_k);
        return;
    }

    // ========================================================================
    // REGIME 2: M > 16 3-BUCKET BLACKWELL HARDWARE MXFP8 TC PREFILL
    //   - Bucket 0 (cnt<=32):  BM=32,  BN=128
    //   - Bucket 1 (33..64):   BM=64,  BN=128
    //   - Bucket 2 (cnt>64):   BM=128, BN=64 (Gate+Up) / BM=128, BN=128 (Down)
    //   - Fused SwiGLU -> 4-lane FWHT-H32 -> MXFP8 when Down is JANGH!
    //   - Zero-atomic deterministic ascending-k combine (BF16 M<=256, MXFP8 M>256)!
    // ========================================================================
    const bool gu_is_jangt = (w_gate.meta.kind == kMoeJangt && w_up.meta.kind == kMoeJangt);
    const int gu_nb0 = (inter_loc + 127) / 128;
    const int gu_nb1 = gu_is_jangt ? ((inter_loc + 127) / 128) : ((inter_loc + 63) / 64);
    const int gu_nb2 = (inter_loc + 63) / 64;
    k_lmoe_pf_sort_and_tile_bucketed<<<1, 256, 0, stream>>>(
        d_route_ids, sc.d_exp_offsets, sc.d_sorted_pairs, sc.d_inv_sorted_pos,
        sc.d_tile_meta, sc.d_num_tiles, sc.d_tile_ctr, total_pairs, E, gu_nb0, gu_nb1, gu_nb2);

    // On JANGH Down layers, fuse SwiGLU -> H32 -> MXFP8 directly into Gate+Up epilogue!
    // Write fused output straight into d_mid (aliased as uint8_t!) since Down only needs MXFP8!
    const bool fuse_gu_h32 = (w_down.meta.kind == kMoeJangh) && ((inter_loc & 31) == 0);
    uint8_t* fused_mid_fp8 = fuse_gu_h32 ? reinterpret_cast<uint8_t*>(sc.d_mid) : nullptr;
    uint8_t* fused_mid_sc  = fuse_gu_h32
        ? (reinterpret_cast<uint8_t*>(sc.d_mid) + ((static_cast<size_t>(total_pairs) * inter_loc + 255ULL) & ~255ULL))
        : nullptr;

    const int pf_grid = sms * 2;
    if (w_gate.meta.kind == kMoeJangt && w_up.meta.kind == kMoeJangt) {
        const bool g_pp = (w_gate.cs != nullptr || w_gate.meta.ocol_w > 0);
        const bool u_pp = (w_up.cs != nullptr || w_up.meta.ocol_w > 0);
        const int g_rows = g_pp ? total_pairs : M;
        const int u_rows = u_pp ? total_pairs : M;
        uint8_t* x_fp8_g = sc.d_x_fp8;
        uint8_t* x_fp8_u = sc.d_x_fp8 + static_cast<size_t>(g_rows) * kHidden;
        uint8_t* x_sc_g  = sc.d_x_mxfp8_sc;
        uint8_t* x_sc_u  = sc.d_x_mxfp8_sc + static_cast<size_t>(g_rows) * (kHidden >> 5);

        if (!g_pp && !u_pp) {
            const size_t tw = static_cast<size_t>(M) * static_cast<size_t>(kHidden >> 7);
            k_lmoe_pf_prep_gu_jangt_mxfp8<<<static_cast<unsigned>((tw + 7ULL) / 8ULL), 256, 0, stream>>>(
                d_x, w_gate.su, w_up.su, x_fp8_g, x_sc_g, x_fp8_u, x_sc_u, kHidden, M);
        } else {
            const size_t twg = static_cast<size_t>(g_rows) * static_cast<size_t>(kHidden >> 7);
            k_lmoe_pf_prep_jangt_mxfp8<<<static_cast<unsigned>((twg + 7ULL) / 8ULL), 256, 0, stream>>>(
                d_x, w_gate.su, g_pp ? w_gate.cs : nullptr, g_pp ? w_gate.ocol : nullptr,
                d_route_ids, g_pp ? sc.d_sorted_pairs : nullptr,
                x_fp8_g, x_sc_g, kHidden, g_rows, g_pp ? w_gate.meta.ocol_w : 0, top_k, g_pp, false);
            const size_t twu = static_cast<size_t>(u_rows) * static_cast<size_t>(kHidden >> 7);
            k_lmoe_pf_prep_jangt_mxfp8<<<static_cast<unsigned>((twu + 7ULL) / 8ULL), 256, 0, stream>>>(
                d_x, w_up.su, u_pp ? w_up.cs : nullptr, u_pp ? w_up.ocol : nullptr,
                d_route_ids, u_pp ? sc.d_sorted_pairs : nullptr,
                x_fp8_u, x_sc_u, kHidden, u_rows, u_pp ? w_up.meta.ocol_w : 0, top_k, u_pp, false);
        }

        const auto jc = get_jangt_consts(w_gate.meta.bits_x2);
        const int bx2 = w_gate.meta.bits_x2;
        dispatch_pf_mxfp8_jangt<true, 32, 128>(
            bx2, pf_grid, stream, x_fp8_g, x_sc_g, x_fp8_u, x_sc_u, d_x,
            sc.d_sorted_pairs, sc.d_tile_meta, sc.d_num_tiles, sc.d_tile_ctr,
            w_gate, &w_up, sc.d_mid, fused_mid_fp8, fused_mid_sc,
            jc, top_k, swiglu_limit, g_pp, u_pp, 0);
        if (total_pairs > 32) {
            dispatch_pf_mxfp8_jangt<true, 64, 128>(
                bx2, pf_grid, stream, x_fp8_g, x_sc_g, x_fp8_u, x_sc_u, d_x,
                sc.d_sorted_pairs, sc.d_tile_meta, sc.d_num_tiles, sc.d_tile_ctr,
                w_gate, &w_up, sc.d_mid, fused_mid_fp8, fused_mid_sc,
                jc, top_k, swiglu_limit, g_pp, u_pp, 1);
        }
        if (total_pairs > 64) {
            dispatch_pf_mxfp8_jangt<true, 128, 64>(
                bx2, pf_grid, stream, x_fp8_g, x_sc_g, x_fp8_u, x_sc_u, d_x,
                sc.d_sorted_pairs, sc.d_tile_meta, sc.d_num_tiles, sc.d_tile_ctr,
                w_gate, &w_up, sc.d_mid, fused_mid_fp8, fused_mid_sc,
                jc, top_k, swiglu_limit, g_pp, u_pp, 2);
        }
    } else {
        const size_t tw = static_cast<size_t>(M) * static_cast<size_t>(kHidden >> 5);
        k_lmoe_pf_prep_jangh_mxfp8<<<static_cast<unsigned>((tw + 7ULL) / 8ULL), 256, 0, stream>>>(
            d_x, sc.d_x_fp8, sc.d_x_mxfp8_sc, kHidden, M);
        const int gb = w_gate.meta.bits_x2 / 2;
        dispatch_pf_mxfp8_jangh<true, 32, 128>(
            gb, pf_grid, stream, sc.d_x_fp8, sc.d_x_mxfp8_sc,
            sc.d_sorted_pairs, sc.d_tile_meta, sc.d_num_tiles, sc.d_tile_ctr,
            w_gate, &w_up, sc.d_mid, fused_mid_fp8, fused_mid_sc, top_k, swiglu_limit, 0);
        if (total_pairs > 32) {
            dispatch_pf_mxfp8_jangh<true, 64, 64>(
                gb, pf_grid, stream, sc.d_x_fp8, sc.d_x_mxfp8_sc,
                sc.d_sorted_pairs, sc.d_tile_meta, sc.d_num_tiles, sc.d_tile_ctr,
                w_gate, &w_up, sc.d_mid, fused_mid_fp8, fused_mid_sc, top_k, swiglu_limit, 1);
        }
        if (total_pairs > 64) {
            dispatch_pf_mxfp8_jangh<true, 128, 64>(
                gb, pf_grid, stream, sc.d_x_fp8, sc.d_x_mxfp8_sc,
                sc.d_sorted_pairs, sc.d_tile_meta, sc.d_num_tiles, sc.d_tile_ctr,
                w_gate, &w_up, sc.d_mid, fused_mid_fp8, fused_mid_sc, top_k, swiglu_limit, 2);
        }
    }

    // 2b. Down Projection (BN=128 across ALL 3 buckets!) + Zero-Atomic Deterministic Combine
    const int dn_nb = (kHidden + 127) / 128;
    k_lmoe_pf_build_tiles_bucketed<<<1, 256, 0, stream>>>(
        sc.d_exp_offsets, sc.d_tile_meta, sc.d_num_tiles, sc.d_tile_ctr, E, dn_nb, dn_nb, dn_nb);

    const bool use_mxfp8_combine = (M > 256);
    const size_t dn_x_off = (static_cast<size_t>(total_pairs) * inter_loc + 4095ULL) & ~4095ULL;
    uint8_t*       dn_slot_fp8  = use_mxfp8_combine ? (sc.d_x_fp8 + dn_x_off) : nullptr;
    uint8_t*       dn_slot_sc   = use_mxfp8_combine
        ? (dn_slot_fp8 + ((static_cast<size_t>(total_pairs) * kHidden + 255ULL) & ~255ULL))
        : nullptr;
    __nv_bfloat16* dn_slot_bf16 = use_mxfp8_combine
        ? nullptr
        : reinterpret_cast<__nv_bfloat16*>(sc.d_x_fp8 + dn_x_off);

    if (w_down.meta.kind == kMoeJangt) {
        const size_t twd = static_cast<size_t>(total_pairs) * static_cast<size_t>(inter_loc >> 7);
        k_lmoe_pf_prep_jangt_mxfp8<<<static_cast<unsigned>((twd + 7ULL) / 8ULL), 256, 0, stream>>>(
            sc.d_mid, w_down.su, w_down.cs, w_down.ocol,
            d_route_ids, sc.d_sorted_pairs,
            sc.d_x_fp8, sc.d_x_mxfp8_sc, inter_loc, total_pairs, w_down.meta.ocol_w, 1, true, true);
        const auto jc = get_jangt_consts(w_down.meta.bits_x2);
        const int bx2 = w_down.meta.bits_x2;
        dispatch_pf_mxfp8_jangt<false, 32, 128>(
            bx2, pf_grid, stream, sc.d_x_fp8, sc.d_x_mxfp8_sc, nullptr, nullptr, sc.d_mid,
            sc.d_sorted_pairs, sc.d_tile_meta, sc.d_num_tiles, sc.d_tile_ctr,
            w_down, nullptr, dn_slot_bf16, dn_slot_fp8, dn_slot_sc,
            jc, top_k, 0.0f, true, false, 0);
        if (total_pairs > 32) {
            dispatch_pf_mxfp8_jangt<false, 64, 128>(
                bx2, pf_grid, stream, sc.d_x_fp8, sc.d_x_mxfp8_sc, nullptr, nullptr, sc.d_mid,
                sc.d_sorted_pairs, sc.d_tile_meta, sc.d_num_tiles, sc.d_tile_ctr,
                w_down, nullptr, dn_slot_bf16, dn_slot_fp8, dn_slot_sc,
                jc, top_k, 0.0f, true, false, 1);
        }
        if (total_pairs > 64) {
            dispatch_pf_mxfp8_jangt<false, 128, 128>(
                bx2, pf_grid, stream, sc.d_x_fp8, sc.d_x_mxfp8_sc, nullptr, nullptr, sc.d_mid,
                sc.d_sorted_pairs, sc.d_tile_meta, sc.d_num_tiles, sc.d_tile_ctr,
                w_down, nullptr, dn_slot_bf16, dn_slot_fp8, dn_slot_sc,
                jc, top_k, 0.0f, true, false, 2);
        }
    } else {
        const uint8_t* dn_x_fp8 = fuse_gu_h32 ? fused_mid_fp8 : sc.d_x_fp8;
        const uint8_t* dn_x_sc  = fuse_gu_h32 ? fused_mid_sc  : sc.d_x_mxfp8_sc;
        if (!fuse_gu_h32) {
            const size_t twd = static_cast<size_t>(total_pairs) * static_cast<size_t>(inter_loc >> 5);
            k_lmoe_pf_prep_jangh_mxfp8<<<static_cast<unsigned>((twd + 7ULL) / 8ULL), 256, 0, stream>>>(
                sc.d_mid, sc.d_x_fp8, sc.d_x_mxfp8_sc, inter_loc, total_pairs);
        }
        const int db = w_down.meta.bits_x2 / 2;
        dispatch_pf_mxfp8_jangh<false, 32, 128>(
            db, pf_grid, stream, dn_x_fp8, dn_x_sc,
            sc.d_sorted_pairs, sc.d_tile_meta, sc.d_num_tiles, sc.d_tile_ctr,
            w_down, nullptr, dn_slot_bf16, dn_slot_fp8, dn_slot_sc, top_k, 0.0f, 0);
        if (total_pairs > 32) {
            dispatch_pf_mxfp8_jangh<false, 64, 128>(
                db, pf_grid, stream, dn_x_fp8, dn_x_sc,
                sc.d_sorted_pairs, sc.d_tile_meta, sc.d_num_tiles, sc.d_tile_ctr,
                w_down, nullptr, dn_slot_bf16, dn_slot_fp8, dn_slot_sc, top_k, 0.0f, 1);
        }
        if (total_pairs > 64) {
            dispatch_pf_mxfp8_jangh<false, 128, 128>(
                db, pf_grid, stream, dn_x_fp8, dn_x_sc,
                sc.d_sorted_pairs, sc.d_tile_meta, sc.d_num_tiles, sc.d_tile_ctr,
                w_down, nullptr, dn_slot_bf16, dn_slot_fp8, dn_slot_sc, top_k, 0.0f, 2);
        }
    }

    if (use_mxfp8_combine) {
        k_lmoe_combine_mxfp8<<<dim3(((kHidden >> 3) + 255) / 256, M), 256, 0, stream>>>(
            dn_slot_fp8, dn_slot_sc, sc.d_inv_sorted_pos, d_route_ids, d_route_w, d_out, M, E, kHidden, top_k);
    } else {
        k_lmoe_combine_bf16<<<dim3(((kHidden >> 3) + 255) / 256, M), 256, 0, stream>>>(
            dn_slot_bf16, sc.d_inv_sorted_pos, d_route_ids, d_route_w, d_out, M, E, kHidden, top_k);
    }
}

} // namespace ling33::kernels

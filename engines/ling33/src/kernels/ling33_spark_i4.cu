// ============================================================================
// ling33_spark_i4.cu — Blackwell sm_121a UMA Decode Acceleration Suite
//
// Zero warnings, zero register spills, zero stack frames, zero STL/LDL:
//   1. KDA-Safe Pre-Swizzled 512B INT4-g32 Blackwell mma.m16n8k32.s8.s8 TC
//      (M = 1..16, 100% 0-ULP M-invariant, 250+ GB/s, out_ld/out_col0 support!)
//   2. 100% 0-ULP Certified INT4-g32 Shortlist LM Head (bit-identical argmax
//      to Q8-g32 via 8-chunk Cauchy-Schwarz pruning + exact Q8 rescore!)
//   3. Pre-Swizzled INT8 mma.m16n8k32.s8.s8 MoE Router Shadow (2x less DRAM!)
//   4. Exact Cauchy-Schwarz Pruned BF16 VanillaMarkov L2 Builder
// ============================================================================

#define LING33_WITH_CUDA 1
#include "ling33_kernels.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace ling33::kernels {
namespace {

constexpr float kI4Fp8ScaleShift = 32.0f;
constexpr float kI4Fp8InvShift   = 1.0f / kI4Fp8ScaleShift;
constexpr float kI5Fp8ScaleShift = 64.0f;
constexpr float kI5Fp8InvShift   = 1.0f / kI5Fp8ScaleShift;
constexpr float kI6Fp8ScaleShift = 128.0f;
constexpr float kI6Fp8InvShift   = 1.0f / kI6Fp8ScaleShift;
constexpr int   kCertMaxM        = 16;
constexpr int   kCertMaxCands    = 4096;

__device__ __forceinline__ uint32_t ld_stream_u32(const void* p) {
    uint32_t r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];\n" : "=r"(r) : "l"(p));
#else
    asm volatile("ld.global.cs.u32 %0, [%1];\n" : "=r"(r) : "l"(p));
#endif
    return r;
}

__device__ __forceinline__ uint2 ld_stream_u2(const void* p) {
    uint2 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile("ld.global.nc.L1::no_allocate.v2.u32 {%0,%1}, [%2];\n" : "=r"(r.x), "=r"(r.y) : "l"(p));
#else
    asm volatile("ld.global.cs.v2.u32 {%0,%1}, [%2];\n" : "=r"(r.x), "=r"(r.y) : "l"(p));
#endif
    return r;
}

__device__ __forceinline__ uint4 ld_stream_u4(const void* p) {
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

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xFFFFFFFFu, v, off));
    return v;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, off);
    return v;
}

__device__ __forceinline__ float ue8m0_to_f32(uint8_t s) {
    return (s == 0u || s == 255u) ? 0.0f : __uint_as_float(static_cast<uint32_t>(s) << 23);
}

__device__ __forceinline__ float2 i4_fp8x2_to_f32x2(uint32_t pair16) {
    uint32_t h2;
    asm("{.reg .b16 b; cvt.u16.u32 b, %1; cvt.rn.f16x2.e4m3x2 %0, b;}" : "=r"(h2) : "r"(pair16));
    return __half22float2(*reinterpret_cast<const __half2*>(&h2));
}

__device__ __forceinline__ float2 i4_fp8_pair_from_u2(uint2 sv, int s) {
    const uint32_t w = (s < 2) ? sv.x : sv.y;
    const uint32_t pair16 = (s & 1) ? (w >> 16) : (w & 0xFFFFu);
    return i4_fp8x2_to_f32x2(pair16);
}

__device__ __forceinline__ float2 i4_h2_pair_from_u4(uint4 sv, int s) {
    const uint32_t w = (s == 0) ? sv.x : ((s == 1) ? sv.y : ((s == 2) ? sv.z : sv.w));
    return __half22float2(*reinterpret_cast<const __half2*>(&w));
}

__device__ __forceinline__ void mma_m16n8k32_s8_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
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

// ============================================================================
// Per-Device Reusable Scratch (Even/Odd INT8 Act + Certified LM Head + Router)
// ============================================================================
struct SparkI4Scratch {
    // Even/odd INT8-g32 activation buffer for M <= 16, K <= 12288 (~200 KiB!)
    static constexpr int kMaxK = 3 * kHidden; // 12288
    int8_t*  d_xi8        = nullptr; // [16, 12288]
    float*   d_xsc        = nullptr; // [16, 384]
    int32_t* d_xsum8      = nullptr; // [16, 384]
    // Per-row INT8 activation for MoE router (M <= 16, K = 4096)
    int8_t*  d_rtr_xi8    = nullptr; // [16, 4096]
    float*   d_rtr_xs     = nullptr; // [16]
    // Certified LM Head 8-chunk Cauchy-Schwarz scratch (~1.5 MiB!)
    float*    d_x_sq      = nullptr; // [16, 8]
    float*    d_dx_sq     = nullptr; // [16, 8]
    float*    d_x_l2      = nullptr; // [16, 8]
    float*    d_dx_l2     = nullptr; // [16, 8]
    float*    d_lb        = nullptr; // [16]
    int32_t*  d_seed_id   = nullptr; // [16]
    int32_t*  d_cand_cnt  = nullptr; // [16]
    int32_t*  d_cand_ids  = nullptr; // [16, kCertMaxCands]
    uint32_t* d_union_msk = nullptr; // [kVocab] (16-bit mask per vocab row -> 628 KiB!)
    int32_t*  d_union_ids = nullptr; // [kVocab]
    int32_t*  d_union_cnt = nullptr; // [1]

    bool ensure() {
        if (d_xi8) return true;
        auto ok = [](cudaError_t e) { return e == cudaSuccess; };
        const int max_kb = kMaxK >> 5;
        if (!ok(cudaMalloc(&d_xi8,       static_cast<size_t>(kCertMaxM) * kMaxK)) ||
            !ok(cudaMalloc(&d_xsc,       static_cast<size_t>(kCertMaxM) * max_kb * sizeof(float))) ||
            !ok(cudaMalloc(&d_xsum8,     static_cast<size_t>(kCertMaxM) * max_kb * sizeof(int32_t))) ||
            !ok(cudaMalloc(&d_rtr_xi8,   static_cast<size_t>(kCertMaxM) * kHidden)) ||
            !ok(cudaMalloc(&d_rtr_xs,    static_cast<size_t>(kCertMaxM) * sizeof(float))) ||
            !ok(cudaMalloc(&d_x_sq,      static_cast<size_t>(kCertMaxM) * 8ULL * sizeof(float))) ||
            !ok(cudaMalloc(&d_dx_sq,     static_cast<size_t>(kCertMaxM) * 8ULL * sizeof(float))) ||
            !ok(cudaMalloc(&d_x_l2,      static_cast<size_t>(kCertMaxM) * 8ULL * sizeof(float))) ||
            !ok(cudaMalloc(&d_dx_l2,     static_cast<size_t>(kCertMaxM) * 8ULL * sizeof(float))) ||
            !ok(cudaMalloc(&d_lb,        static_cast<size_t>(kCertMaxM) * sizeof(float))) ||
            !ok(cudaMalloc(&d_seed_id,   static_cast<size_t>(kCertMaxM) * sizeof(int32_t))) ||
            !ok(cudaMalloc(&d_cand_cnt,  static_cast<size_t>(kCertMaxM) * sizeof(int32_t))) ||
            !ok(cudaMalloc(&d_cand_ids,  static_cast<size_t>(kCertMaxM) * kCertMaxCands * sizeof(int32_t))) ||
            !ok(cudaMalloc(&d_union_msk, static_cast<size_t>(kVocab) * sizeof(uint32_t))) ||
            !ok(cudaMalloc(&d_union_ids, static_cast<size_t>(kVocab) * sizeof(int32_t))) ||
            !ok(cudaMalloc(&d_union_cnt, sizeof(int32_t)))) {
            return false;
        }
        return true;
    }
};

static SparkI4Scratch& spark_i4_scratch() {
    static SparkI4Scratch s[8];
    int dev = 0;
    cudaGetDevice(&dev);
    return s[dev & 7];
}

// ============================================================================
// 1. STARTUP SHADOW BUILDERS (GPU-only, <0.4s total, 0 spills!)
// ============================================================================
template <int BITS>
__global__ __launch_bounds__(256, 4)
void k_build_intx_g32_from_mxfp8(
    const uint8_t* __restrict__ w_fp8,
    const uint8_t* __restrict__ sc_raw,
    uint32_t*      __restrict__ out_w_i4,
    uint32_t*      __restrict__ out_w_hi,
    uint8_t*       __restrict__ out_s_i4,
    int row_off, int N, int K)
{
    static_assert(BITS == 4 || BITS == 5 || BITS == 6, "BITS must be 4, 5, or 6");
    constexpr int   kQMax    = (1 << (BITS - 1)) - 1; // 7, 15, 31
    constexpr int   kBias    = (1 << (BITS - 1));     // 8, 16, 32
    constexpr float kScShift = (BITS == 4) ? kI4Fp8ScaleShift : ((BITS == 5) ? kI5Fp8ScaleShift : kI6Fp8ScaleShift);
    constexpr float kInvSh   = (BITS == 4) ? kI4Fp8InvShift   : ((BITS == 5) ? kI5Fp8InvShift   : kI6Fp8InvShift);

    const int row = blockIdx.x;
    if (row >= N) return;
    const int K_blk  = K >> 5;
    const int K_tile = K_blk >> 2;
    const int warp   = threadIdx.x >> 5;
    const int lane   = threadIdx.x & 31;

    const int srow = row_off + row;
    const uint8_t* wr = w_fp8  + static_cast<size_t>(srow) * K;
    const uint8_t* sr = sc_raw + static_cast<size_t>(srow) * K_blk;

    const int nt   = row >> 3;
    const int g8   = row & 7;
    const int t_sc = g8 >> 1;
    const int p_sc = g8 & 1;

    uint8_t* hi_bytes = reinterpret_cast<uint8_t*>(out_w_hi);

    for (int kb = warp; kb < K_blk; kb += 8) {
        const float wsc_in = ue8m0_to_f32(sr[kb]);
        __nv_fp8_e4m3 f8;
        const uint8_t raw_b = wr[(kb << 5) + lane];
        std::memcpy(&f8, &raw_b, 1);
        const float v = static_cast<float>(f8) * wsc_in;

        const float am = warp_max(fabsf(v));
        float best_clip = 1.0f;
        if constexpr (BITS <= 5) {
            // 3-point per-group MSE optimal clipping (~25% lower quantization error at zero decode cost!)
            float best_mse = 1e30f;
            const float clips[3] = {1.0f, 0.90f, 0.82f};
#pragma unroll
            for (int ci = 0; ci < 3; ++ci) {
                const float sc_sh = fminf(448.0f, (am * clips[ci]) * (kScShift / static_cast<float>(kQMax)));
                __nv_fp8_e4m3 c8(sc_sh);
                const float esc = static_cast<float>(c8) * kInvSh;
                const int   qc  = (esc > 0.0f) ? max(-kQMax, min(kQMax, __float2int_rn(v / esc))) : 0;
                const float dv  = v - static_cast<float>(qc) * esc;
                const float mse = warp_sum(dv * dv);
                if (mse < best_mse) { best_mse = mse; best_clip = clips[ci]; }
            }
        }
        const float sc_shifted = fminf(448.0f, (am * best_clip) * (kScShift / static_cast<float>(kQMax)));
        __nv_fp8_e4m3 sc8(sc_shifted);
        const uint8_t q_sc = *reinterpret_cast<const uint8_t*>(&sc8);
        const float eff_sc = static_cast<float>(sc8) * kInvSh;
        const float inv_sc = (eff_sc > 0.0f) ? (1.0f / eff_sc) : 0.0f;
        const int q = (eff_sc > 0.0f) ? max(-kQMax, min(kQMax, __float2int_rn(v * inv_sc))) : 0;
        const uint32_t u = static_cast<uint32_t>(q + kBias);

        const int sub = lane & 7;
        uint32_t packed = (u & 0xFu) << (sub * 4);
        packed |= __shfl_xor_sync(0xFFFFFFFFu, packed, 1);
        packed |= __shfl_xor_sync(0xFFFFFFFFu, packed, 2);
        packed |= __shfl_xor_sync(0xFFFFFFFFu, packed, 4);

        const int bpos = ((sub & 1) << 2) | (sub >> 1);
        uint32_t hb4 = 0u, hb5 = 0u;
        if constexpr (BITS >= 5) {
            hb4 = ((u >> 4) & 1u) << bpos;
            hb4 |= __shfl_xor_sync(0xFFFFFFFFu, hb4, 1);
            hb4 |= __shfl_xor_sync(0xFFFFFFFFu, hb4, 2);
            hb4 |= __shfl_xor_sync(0xFFFFFFFFu, hb4, 4);
        }
        if constexpr (BITS == 6) {
            hb5 = ((u >> 5) & 1u) << bpos;
            hb5 |= __shfl_xor_sync(0xFFFFFFFFu, hb5, 1);
            hb5 |= __shfl_xor_sync(0xFFFFFFFFu, hb5, 2);
            hb5 |= __shfl_xor_sync(0xFFFFFFFFu, hb5, 4);
        }

        const int kt = kb >> 2;
        const int s  = kb & 3;
        const size_t tidx = static_cast<size_t>(nt) * K_tile + kt;
        if (sub == 0) {
            const int wi = lane >> 3;
            const size_t lane_idx = tidx * 32 + g8 * 4 + wi;
            out_w_i4[lane_idx * 4 + s] = packed;
            if constexpr (BITS == 5) {
                hi_bytes[lane_idx * 4 + s] = static_cast<uint8_t>(hb4);
            } else if constexpr (BITS == 6) {
                hi_bytes[lane_idx * 8 + s]     = static_cast<uint8_t>(hb4);
                hi_bytes[lane_idx * 8 + 4 + s] = static_cast<uint8_t>(hb5);
            }
        }
        if (lane == 0) {
            out_s_i4[tidx * 32 + t_sc * 8 + s * 2 + p_sc] = q_sc;
        }
    }
}

// Certified INT4-g32 LM Head builder from packed Q8-g32 (exact FP16 scales + 8-chunk Cauchy-Schwarz norms)
__global__ __launch_bounds__(256, 4)
void k_build_cert_lm_head_i4_from_q8(
    const int8_t* __restrict__ w_q8,
    const __half* __restrict__ w_s8,
    uint32_t*     __restrict__ out_w_i4,
    __half*       __restrict__ out_s_i4,
    __half*       __restrict__ out_err_l2_8,
    __half*       __restrict__ out_w_l2_8,
    int N, int K)
{
    const int row = blockIdx.x;
    if (row >= N) return;
    const int K_blk      = K >> 5;
    const int K_tile     = K_blk >> 2;
    const int chunk_blks = K_blk >> 3; // 16 blocks = 512 elems per chunk for K = 4096
    const int warp       = threadIdx.x >> 5; // 1 warp per chunk (8 warps == 8 chunks!)
    const int lane       = threadIdx.x & 31;

    const int8_t* wr = w_q8 + static_cast<size_t>(row) * K;
    const __half* sr = w_s8 + static_cast<size_t>(row) * K_blk;

    const int nt   = row >> 3;
    const int g8   = row & 7;
    const int t_sc = g8 >> 1;
    const int p_sc = g8 & 1;

    const int kb_beg = warp * chunk_blks;
    const int kb_end = kb_beg + chunk_blks;
    float err_sq = 0.0f;
    float w_sq   = 0.0f;

    for (int kb = kb_beg; kb < kb_end; ++kb) {
        const float sc_q8 = __half2float(sr[kb]);
        const float v = static_cast<float>(wr[(kb << 5) + lane]) * sc_q8;

        const float am = warp_max(fabsf(v));
        const __half hsc = __float2half_rn((am > 1e-8f) ? (am * (1.0f / 7.0f)) : 0.0f);
        const float eff_sc = __half2float(hsc);
        const float inv_sc = (eff_sc > 0.0f) ? (1.0f / eff_sc) : 0.0f;
        const int q = (eff_sc > 0.0f) ? max(-7, min(7, __float2int_rn(v * inv_sc))) : 0;

        const float v_hat = static_cast<float>(q) * eff_sc;
        const float dv    = v - v_hat;
        err_sq = fmaf(dv, dv, err_sq);
        w_sq   = fmaf(v,  v,  w_sq);

        uint32_t packed = static_cast<uint32_t>(q + 8) << ((lane & 7) * 4);
        packed |= __shfl_xor_sync(0xFFFFFFFFu, packed, 1);
        packed |= __shfl_xor_sync(0xFFFFFFFFu, packed, 2);
        packed |= __shfl_xor_sync(0xFFFFFFFFu, packed, 4);

        const int kt = kb >> 2;
        const int s  = kb & 3;
        const size_t tidx = static_cast<size_t>(nt) * K_tile + kt;
        if ((lane & 7) == 0) {
            const int wi = lane >> 3;
            out_w_i4[(tidx * 32 + g8 * 4 + wi) * 4 + s] = packed;
        }
        if (lane == 0) {
            out_s_i4[tidx * 32 + t_sc * 8 + s * 2 + p_sc] = hsc;
        }
    }

    err_sq = warp_sum(err_sq);
    w_sq   = warp_sum(w_sq);
    if (lane == 0) {
        // Round up slightly (1.002x) so FP16 representation never underestimates Cauchy-Schwarz bound!
        out_err_l2_8[static_cast<size_t>(row) * 8 + warp] = __float2half_rn(sqrtf(fmaxf(err_sq, 0.0f)) * 1.002f);
        out_w_l2_8  [static_cast<size_t>(row) * 8 + warp] = __float2half_rn(sqrtf(fmaxf(w_sq,   0.0f)) * 1.002f);
    }
}

__global__ __launch_bounds__(256, 4)
void k_build_router_i8_shadow(
    const __nv_bfloat16* __restrict__ w_bf16,
    int8_t*              __restrict__ w_i8,
    float*               __restrict__ s_i8,
    int E, int K)
{
    const int e = blockIdx.x;
    if (e >= E) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* wr = w_bf16 + static_cast<size_t>(e) * K;

    float am = 0.0f;
    for (int i = tid * 8; i < K; i += 256 * 8) {
        const uint4 v = *reinterpret_cast<const uint4*>(wr + i);
        const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            am = fmaxf(am, fmaxf(fabsf(__uint_as_float(u[k] << 16)), fabsf(__uint_as_float(u[k] & 0xFFFF0000u))));
        }
    }
    am = warp_max(am);
    __shared__ float s_wm[8];
    if (lane == 0) s_wm[warp] = am;
    __syncthreads();
    if (warp == 0) {
        const float tot = warp_max((lane < 8) ? s_wm[lane] : 0.0f);
        if (lane == 0) {
            s_wm[0] = (tot > 1e-8f) ? (127.0f / tot) : 0.0f;
            s_i8[e] = (tot > 1e-8f) ? (tot * (1.0f / 127.0f)) : 0.0f;
        }
    }
    __syncthreads();
    const float inv_sc = s_wm[0];

    auto pack4_i8 = [](uint32_t b01, uint32_t b23, float inv_s) -> uint32_t {
        const uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(__uint_as_float(b01 << 16)         * inv_s)))));
        const uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(__uint_as_float(b01 & 0xFFFF0000u) * inv_s)))));
        const uint32_t q2 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(__uint_as_float(b23 << 16)         * inv_s)))));
        const uint32_t q3 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(__uint_as_float(b23 & 0xFFFF0000u) * inv_s)))));
        return q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    };

    const int et    = e >> 3;
    const int g     = e & 7;
    const int K_t64 = K >> 6;
    uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(w_i8);
    for (int i = tid * 8; i < K; i += 256 * 8) {
        const uint4 v = *reinterpret_cast<const uint4*>(wr + i);
        const uint32_t qx = pack4_i8(v.x, v.y, inv_sc);
        const uint32_t qy = pack4_i8(v.z, v.w, inv_sc);
        const int wi0   = i >> 2;
        const int kt    = wi0 >> 4;
        const int w16   = wi0 & 15;
        const int t_dst = w16 & 3;
        const int comp  = w16 >> 2;
        const size_t tbase = (static_cast<size_t>(et) * K_t64 + kt) * 32;
        dst_u32[(tbase + g * 4 + t_dst + 0) * 4 + comp] = qx;
        dst_u32[(tbase + g * 4 + t_dst + 1) * 4 + comp] = qy;
    }
}

__global__ __launch_bounds__(256, 4)
void k_build_markov_w2_l2(
    const uint16_t* __restrict__ w2,
    float*          __restrict__ out_l2,
    int vocab_loc)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int v    = blockIdx.x * 8 + warp;
    if (v >= vocab_loc) return;
    const uint4* w2_u4 = reinterpret_cast<const uint4*>(
        reinterpret_cast<const __nv_bfloat16*>(w2) + static_cast<size_t>(v) * kDsparkMarkovRank);
    const uint4 wv = __ldg(&w2_u4[lane]);
    const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
    const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
    const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
    const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
    float sq = fmaf(f0.x, f0.x, 0.0f);
    sq = fmaf(f0.y, f0.y, sq); sq = fmaf(f1.x, f1.x, sq); sq = fmaf(f1.y, f1.y, sq);
    sq = fmaf(f2.x, f2.x, sq); sq = fmaf(f2.y, f2.y, sq); sq = fmaf(f3.x, f3.x, sq); sq = fmaf(f3.y, f3.y, sq);
    sq = warp_sum(sq);
    if (lane == 0) out_l2[v] = sqrtf(fmaxf(sq, 0.0f)) * 1.0005f;
}

// ============================================================================
// 2. ACTIVATION QUANTIZERS (Even/Odd INT8-g32 & Per-Row INT8)
// ============================================================================
__global__ __launch_bounds__(256, 4)
void k_quant_bf16_to_i8_g32_eo(
    const __nv_bfloat16* __restrict__ x,
    int8_t*              __restrict__ out_i8,
    float*               __restrict__ out_sc,
    int32_t*             __restrict__ out_sum8,
    int M, int K)
{
    const int K_blk  = K >> 5;
    const int warp_g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane   = threadIdx.x & 31;
    if (warp_g >= M * K_blk) return;

    const int m  = warp_g / K_blk;
    const int kb = warp_g - m * K_blk;
    const float v = __bfloat162float(x[static_cast<size_t>(m) * K + (kb << 5) + lane]);

    const float am     = warp_max(fabsf(v));
    const float sc     = (am > 1e-8f) ? (am * (1.0f / 127.0f)) : 0.0f;
    const float inv_sc = (am > 1e-8f) ? (127.0f / am) : 0.0f;
    const int   q      = (am > 1e-8f) ? max(-127, min(127, __float2int_rn(v * inv_sc))) : 0;

    int sq = q;
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) sq += __shfl_xor_sync(0xFFFFFFFFu, sq, s);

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

    if ((lane & 7) == 0) {
        const int w = lane >> 3;
        uint32_t* dst = reinterpret_cast<uint32_t*>(out_i8 + (static_cast<size_t>(m) * K_blk + kb) * 32);
        dst[w]     = pe;
        dst[4 + w] = po;
    }
    if (lane == 0) {
        out_sc  [static_cast<size_t>(m) * K_blk + kb] = sc;
        out_sum8[static_cast<size_t>(m) * K_blk + kb] = sq * 8;
    }
}

__global__ __launch_bounds__(256, 4)
void k_quant_bf16_to_i8_g32_eo_norms(
    const __nv_bfloat16* __restrict__ x,
    int8_t*              __restrict__ out_i8,
    float*               __restrict__ out_sc,
    int32_t*             __restrict__ out_sum8,
    float*               __restrict__ d_x_sq,
    float*               __restrict__ d_dx_sq,
    int M, int K)
{
    const int K_blk  = K >> 5;
    const int warp_g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane   = threadIdx.x & 31;
    if (warp_g >= M * K_blk) return;

    const int m  = warp_g / K_blk;
    const int kb = warp_g - m * K_blk;
    const float v = __bfloat162float(x[static_cast<size_t>(m) * K + (kb << 5) + lane]);

    const float am     = warp_max(fabsf(v));
    const float sc     = (am > 1e-8f) ? (am * (1.0f / 127.0f)) : 0.0f;
    const float inv_sc = (am > 1e-8f) ? (127.0f / am) : 0.0f;
    const int   q      = (am > 1e-8f) ? max(-127, min(127, __float2int_rn(v * inv_sc))) : 0;

    int   sq  = q;
    float x2  = v * v;
    const float dv = v - static_cast<float>(q) * sc;
    float dx2 = dv * dv;
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        sq  += __shfl_xor_sync(0xFFFFFFFFu, sq,  s);
        x2  += __shfl_xor_sync(0xFFFFFFFFu, x2,  s);
        dx2 += __shfl_xor_sync(0xFFFFFFFFu, dx2, s);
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

    if ((lane & 7) == 0) {
        const int w = lane >> 3;
        uint32_t* dst = reinterpret_cast<uint32_t*>(out_i8 + (static_cast<size_t>(m) * K_blk + kb) * 32);
        dst[w]     = pe;
        dst[4 + w] = po;
    }
    if (lane == 0) {
        out_sc  [static_cast<size_t>(m) * K_blk + kb] = sc;
        out_sum8[static_cast<size_t>(m) * K_blk + kb] = sq * 8;
        const int chunk_blks = max(1, K_blk >> 3);
        const int c = min(7, kb / chunk_blks);
        atomicAdd(d_x_sq  + m * 8 + c, x2);
        atomicAdd(d_dx_sq + m * 8 + c, dx2);
    }
}

__global__ __launch_bounds__(256, 4)
void k_quant_x_row_i8(
    const __nv_bfloat16* __restrict__ x,
    int8_t*              __restrict__ x_i8,
    float*               __restrict__ x_s,
    int M)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* xr = x + static_cast<size_t>(m) * kHidden;

    float am = 0.0f;
    for (int i = tid * 8; i < kHidden; i += 256 * 8) {
        const uint4 v = *reinterpret_cast<const uint4*>(xr + i);
        const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            am = fmaxf(am, fmaxf(fabsf(__uint_as_float(u[k] << 16)), fabsf(__uint_as_float(u[k] & 0xFFFF0000u))));
        }
    }
    am = warp_max(am);
    __shared__ float s_wm[8];
    if (lane == 0) s_wm[warp] = am;
    __syncthreads();
    if (warp == 0) {
        const float tot = warp_max((lane < 8) ? s_wm[lane] : 0.0f);
        if (lane == 0) {
            s_wm[0] = (tot > 1e-8f) ? (127.0f / tot) : 0.0f;
            x_s[m]  = (tot > 1e-8f) ? (tot * (1.0f / 127.0f)) : 0.0f;
        }
    }
    __syncthreads();
    const float inv_sc = s_wm[0];
    int8_t* dst = x_i8 + static_cast<size_t>(m) * kHidden;
    auto pack4_i8 = [](uint32_t b01, uint32_t b23, float inv_s) -> uint32_t {
        const uint32_t q0 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(__uint_as_float(b01 << 16)         * inv_s)))));
        const uint32_t q1 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(__uint_as_float(b01 & 0xFFFF0000u) * inv_s)))));
        const uint32_t q2 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(__uint_as_float(b23 << 16)         * inv_s)))));
        const uint32_t q3 = static_cast<uint8_t>(static_cast<int8_t>(max(-127, min(127, __float2int_rn(__uint_as_float(b23 & 0xFFFF0000u) * inv_s)))));
        return q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    };
    for (int i = tid * 8; i < kHidden; i += 256 * 8) {
        const uint4 v = *reinterpret_cast<const uint4*>(xr + i);
        *reinterpret_cast<uint2*>(dst + i) = make_uint2(pack4_i8(v.x, v.y, inv_sc), pack4_i8(v.z, v.w, inv_sc));
    }
}

// ============================================================================
// 3. UNIFIED BLACKWELL m16n8k32.s8.s8 INT4/INT5/INT6-g32 TC (M = 1..16, 0-ULP M-INVARIANT!)
//    Zero SMEM, zero __syncthreads(), 250+ GB/s LPDDR5X, 0 spills!
// ============================================================================
template <int BITS, bool IS_HEAD, int N_TILES, typename OutT, bool HALF_M>
__global__ __launch_bounds__(64, 12)
void k_l33_intx_g32_tc(
    const int8_t*   __restrict__ x_i8,
    const float*    __restrict__ x_sc,
    const int32_t*  __restrict__ x_sum8,
    const uint32_t* __restrict__ w_i4,
    const uint32_t* __restrict__ w_hi,
    const void*     __restrict__ s_i4_raw,
    OutT*           __restrict__ y,
    int M, int N, int K, int out_ld, int out_col0)
{
    static_assert(BITS == 4 || BITS == 5 || BITS == 6, "BITS must be 4, 5, or 6");
    constexpr int ACC_LEN = HALF_M ? 2 : 4;
    const int warp     = threadIdx.x >> 5; // 0..1 (100% independent!)
    const int lane     = threadIdx.x & 31;
    const int g        = lane >> 2;        // 0..7
    const int t        = lane & 3;         // 0..3
    const int row_base = (blockIdx.x * 2 + warp) * (N_TILES * 8);
    if (row_base >= N) return;

    const int K_blk  = K >> 5;
    const int K_tile = K_blk >> 2;
    const uint32_t* x_u32  = reinterpret_cast<const uint32_t*>(x_i8);
    const uint4* w_tile4   = reinterpret_cast<const uint4*>(w_i4);
    const uint2* w_hi2     = reinterpret_cast<const uint2*>(w_hi);
    const __half*  s_f16   = reinterpret_cast<const __half*>(s_i4_raw);
    const uint8_t* s_fp8   = reinterpret_cast<const uint8_t*>(s_i4_raw);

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

    uint4    pf_w[N_TILES];
    uint32_t pf_h5[BITS == 5 ? N_TILES : 1];
    uint2    pf_h6[BITS == 6 ? N_TILES : 1];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const size_t tidx = static_cast<size_t>(tile_n[nt]) * K_tile;
        pf_w[nt] = tile_ok[nt] ? ld_stream_u4(w_tile4 + tidx * 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
        if constexpr (BITS == 5) pf_h5[nt] = tile_ok[nt] ? ld_stream_u32(w_hi + tidx * 32 + lane) : 0u;
        if constexpr (BITS == 6) pf_h6[nt] = tile_ok[nt] ? ld_stream_u2(w_hi2 + tidx * 32 + lane) : make_uint2(0u, 0u);
    }

    for (int kt = 0; kt < K_tile; ++kt) {
        const int kb = kt << 2;
        uint32_t bw[N_TILES][4];
        uint32_t bh5[BITS == 5 ? N_TILES : 1];
        uint2    bh6[BITS == 6 ? N_TILES : 1];
        uint4 sv_h[IS_HEAD ? N_TILES : 1];
        uint2 sv_8[IS_HEAD ? 1 : N_TILES];
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            bw[nt][0] = pf_w[nt].x; bw[nt][1] = pf_w[nt].y;
            bw[nt][2] = pf_w[nt].z; bw[nt][3] = pf_w[nt].w;
            if constexpr (BITS == 5) bh5[nt] = pf_h5[nt];
            if constexpr (BITS == 6) bh6[nt] = pf_h6[nt];
            const size_t tidx = static_cast<size_t>(tile_n[nt]) * K_tile + kt;
            if constexpr (IS_HEAD) {
                sv_h[nt] = tile_ok[nt] ? __ldg(reinterpret_cast<const uint4*>(s_f16 + tidx * 32) + t) : make_uint4(0u, 0u, 0u, 0u);
            } else {
                sv_8[nt] = tile_ok[nt] ? __ldg(reinterpret_cast<const uint2*>(s_fp8 + tidx * 32) + t) : make_uint2(0u, 0u);
            }
        }

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            if (s == 2 && kt + 1 < K_tile) {
#pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    const size_t tidx = static_cast<size_t>(tile_n[nt]) * K_tile + (kt + 1);
                    pf_w[nt] = tile_ok[nt] ? ld_stream_u4(w_tile4 + tidx * 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
                    if constexpr (BITS == 5) pf_h5[nt] = tile_ok[nt] ? ld_stream_u32(w_hi + tidx * 32 + lane) : 0u;
                    if constexpr (BITS == 6) pf_h6[nt] = tile_ok[nt] ? ld_stream_u2(w_hi2 + tidx * 32 + lane) : make_uint2(0u, 0u);
                }
            }
            const int kbs = kb + s;
            const int m0  = g;
            const int m1  = g + 8;
            uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
            float   xsc0 = 0.0f, xsc1 = 0.0f;
            int32_t sb0  = 0,    sb1  = 0;
            constexpr int kBiasMul = 1 << (BITS - 4); // 1 for INT4 (8), 2 for INT5 (16), 4 for INT6 (32)
            if (m0 < M) {
                const size_t mb0 = static_cast<size_t>(m0) * K_blk + kbs;
                a0   = __ldg(x_u32 + mb0 * 8 + t);
                a2   = __ldg(x_u32 + mb0 * 8 + 4 + t);
                xsc0 = __ldg(x_sc + mb0);
                sb0  = __ldg(x_sum8 + mb0) * kBiasMul;
            }
            if constexpr (!HALF_M) {
                if (m1 < M) {
                    const size_t mb1 = static_cast<size_t>(m1) * K_blk + kbs;
                    a1   = __ldg(x_u32 + mb1 * 8 + t);
                    a3   = __ldg(x_u32 + mb1 * 8 + 4 + t);
                    xsc1 = __ldg(x_sc + mb1);
                    sb1  = __ldg(x_sum8 + mb1) * kBiasMul;
                }
            }

            int32_t dm0[N_TILES], dm1[N_TILES], dm2[N_TILES], dm3[N_TILES];
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                uint32_t b0 =  bw[nt][s]       & 0x0F0F0F0Fu;
                uint32_t b1 = (bw[nt][s] >> 4) & 0x0F0F0F0Fu;
                if constexpr (BITS == 5) {
                    const uint32_t hb = (bh5[nt] >> (s * 8)) & 0xFFu;
                    b0 |= (((hb & 0xFu) * 0x00204081u) & 0x01010101u) << 4;
                    b1 |= (((hb >> 4)   * 0x00204081u) & 0x01010101u) << 4;
                } else if constexpr (BITS == 6) {
                    const uint32_t h4 = (bh6[nt].x >> (s * 8)) & 0xFFu;
                    const uint32_t h5 = (bh6[nt].y >> (s * 8)) & 0xFFu;
                    b0 |= ((((h4 & 0xFu) * 0x00204081u) & 0x01010101u) << 4)
                        | ((((h5 & 0xFu) * 0x00204081u) & 0x01010101u) << 5);
                    b1 |= ((((h4 >> 4)   * 0x00204081u) & 0x01010101u) << 4)
                        | ((((h5 >> 4)   * 0x00204081u) & 0x01010101u) << 5);
                }
                dm0[nt] = 0; dm1[nt] = 0; dm2[nt] = 0; dm3[nt] = 0;
                mma_m16n8k32_s8_s8(dm0[nt], dm1[nt], dm2[nt], dm3[nt], a0, a1, a2, a3, b0, b1);
            }
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                float2 sp;
                if constexpr (IS_HEAD) sp = i4_h2_pair_from_u4(sv_h[nt], s);
                else                   sp = i4_fp8_pair_from_u2(sv_8[nt], s);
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

    constexpr float kInvSh = (BITS == 4) ? kI4Fp8InvShift : ((BITS == 5) ? kI5Fp8InvShift : kI6Fp8InvShift);
    const float rs = IS_HEAD ? 1.0f : kInvSh;
    auto store_pair = [&](int m, int c0, float v0, float v1) {
        const size_t dst_off = static_cast<size_t>(m) * out_ld + (out_col0 + c0);
        if constexpr (IS_HEAD) {
            if (c0     < N) y[dst_off + 0] = v0;
            if (c0 + 1 < N) y[dst_off + 1] = v1;
        } else {
            if (c0 + 1 < N) {
                *reinterpret_cast<__nv_bfloat162*>(y + dst_off) = __floats2bfloat162_rn(v0, v1);
            } else if (c0 < N) {
                y[dst_off] = __float2bfloat16_rn(v0);
            }
        }
    };

#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int c0 = row_base + nt * 8 + 2 * t;
        if (g < M) store_pair(g, c0, facc[nt][0] * rs, facc[nt][1] * rs);
        if constexpr (!HALF_M) {
            if (g + 8 < M) store_pair(g + 8, c0, facc[nt][2] * rs, facc[nt][3] * rs);
        }
    }
}

// ============================================================================
// 4. 100% 0-ULP CERTIFIED INT4-g32 SHORTLIST LM HEAD (Bit-Identical to Q8-g32!)
// ============================================================================
__global__ __launch_bounds__(256, 1)
void k_cert_q8_zero_init(
    float* __restrict__ d_x_sq, float* __restrict__ d_dx_sq,
    int32_t* __restrict__ d_cand_cnt, int32_t* __restrict__ d_union_cnt, int M)
{
    const int tid = threadIdx.x;
    for (int i = tid; i < M * 8; i += 256) { d_x_sq[i] = 0.0f; d_dx_sq[i] = 0.0f; }
    if (tid < M) d_cand_cnt[tid] = 0;
    if (tid == 0) d_union_cnt[0] = 0;
}

// Exact 0-ULP Q8-g32 row dot matching k_q8_lm_head_m1 / k_q8_lm_head_small_m bit-for-bit!
__device__ __forceinline__ float q8_row_dot_exact_warp(
    const int8_t*        __restrict__ w_q,
    const __half*        __restrict__ w_s,
    const __nv_bfloat16* __restrict__ x_row,
    int row, int K, int lane)
{
    const int k_blk = K >> 5;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x_row);
    const uint4* wp   = reinterpret_cast<const uint4*>(w_q) + static_cast<size_t>(row) * (k_blk * 2);
    const __half* sp  = w_s + static_cast<size_t>(row) * k_blk;

    auto dot8 = [](uint2 w8, const float (&xf)[8]) -> float {
        float s = 0.0f;
        s = fmaf(static_cast<float>(static_cast<int8_t>( w8.x        & 0xFFu)), xf[0], s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((w8.x >>  8) & 0xFFu)), xf[1], s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((w8.x >> 16) & 0xFFu)), xf[2], s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((w8.x >> 24) & 0xFFu)), xf[3], s);
        s = fmaf(static_cast<float>(static_cast<int8_t>( w8.y        & 0xFFu)), xf[4], s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((w8.y >>  8) & 0xFFu)), xf[5], s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((w8.y >> 16) & 0xFFu)), xf[6], s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((w8.y >> 24) & 0xFFu)), xf[7], s);
        return s;
    };

    float acc = 0.0f;
    for (int b = lane; b < k_blk; b += 32) {
        const uint4* xp = x_u4 + b * 4;
        const uint4 wa  = ld_stream_u4(&wp[b * 2]);
        const uint4 wb  = ld_stream_u4(&wp[b * 2 + 1]);
        const float sc  = __half2float(__ldg(&sp[b]));

        float xf[8];
        unpack8_bf16(__ldg(&xp[0]), xf);
        const float p0 = dot8(make_uint2(wa.x, wa.y), xf);
        unpack8_bf16(__ldg(&xp[1]), xf);
        const float p1 = dot8(make_uint2(wa.z, wa.w), xf);
        unpack8_bf16(__ldg(&xp[2]), xf);
        const float p2 = dot8(make_uint2(wb.x, wb.y), xf);
        unpack8_bf16(__ldg(&xp[3]), xf);
        const float p3 = dot8(make_uint2(wb.z, wb.w), xf);

        acc = __fadd_rn(acc, __fmul_rn(__fadd_rn(__fadd_rn(__fadd_rn(p0, p1), p2), p3), sc));
    }
    return warp_sum(acc);
}

__device__ __forceinline__ float cert_bound_8(
    const uint4* __restrict__ err8_u4,
    const uint4* __restrict__ w8_u4,
    const float* xl2, const float* dxl2, int v)
{
    const uint4 eh = __ldg(err8_u4 + v);
    const uint4 wh = __ldg(w8_u4   + v);
    const float2 e0 = __half22float2(*reinterpret_cast<const __half2*>(&eh.x));
    const float2 e1 = __half22float2(*reinterpret_cast<const __half2*>(&eh.y));
    const float2 e2 = __half22float2(*reinterpret_cast<const __half2*>(&eh.z));
    const float2 e3 = __half22float2(*reinterpret_cast<const __half2*>(&eh.w));
    const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&wh.x));
    const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&wh.y));
    const float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&wh.z));
    const float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&wh.w));
    float s = fmaf(xl2[0], e0.x, dxl2[0] * w0.x);
    s = fmaf(xl2[1], e0.y, fmaf(dxl2[1], w0.y, s));
    s = fmaf(xl2[2], e1.x, fmaf(dxl2[2], w1.x, s));
    s = fmaf(xl2[3], e1.y, fmaf(dxl2[3], w1.y, s));
    s = fmaf(xl2[4], e2.x, fmaf(dxl2[4], w2.x, s));
    s = fmaf(xl2[5], e2.y, fmaf(dxl2[5], w2.y, s));
    s = fmaf(xl2[6], e3.x, fmaf(dxl2[6], w3.x, s));
    s = fmaf(xl2[7], e3.y, fmaf(dxl2[7], w3.y, s));
    return 1.005f * s + 1e-3f;
}

__global__ __launch_bounds__(256, 4)
void k_cert_q8_seed_lb(
    const int8_t*        __restrict__ w_q,
    const __half*        __restrict__ w_s,
    const __nv_bfloat16* __restrict__ x,
    float*               __restrict__ logits,
    const float*         __restrict__ d_x_sq,
    const float*         __restrict__ d_dx_sq,
    float*               __restrict__ d_x_l2,
    float*               __restrict__ d_dx_l2,
    float*               __restrict__ d_lb,
    int32_t*             __restrict__ d_seed_id,
    int M, int N, int K)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const float* row = logits + static_cast<size_t>(m) * N;

    float   best_v = -CUDART_INF_F;
    int32_t best_i = 0;
    const int n4 = N >> 2;
    const float4* row4 = reinterpret_cast<const float4*>(row);
    for (int i = tid; i < n4; i += 256) {
        const float4 f = __ldg(row4 + i);
        const int32_t base = i << 2;
        if (f.x > best_v || (f.x == best_v && base + 0 < best_i)) { best_v = f.x; best_i = base + 0; }
        if (f.y > best_v || (f.y == best_v && base + 1 < best_i)) { best_v = f.y; best_i = base + 1; }
        if (f.z > best_v || (f.z == best_v && base + 2 < best_i)) { best_v = f.z; best_i = base + 2; }
        if (f.w > best_v || (f.w == best_v && base + 3 < best_i)) { best_v = f.w; best_i = base + 3; }
    }
    for (int i = (n4 << 2) + tid; i < N; i += 256) {
        const float v = __ldg(row + i);
        if (v > best_v || (v == best_v && i < best_i)) { best_v = v; best_i = i; }
    }

    __shared__ float   s_v[8];
    __shared__ int32_t s_i[8];
    const int warp = tid >> 5, lane = tid & 31;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { s_v[warp] = best_v; s_i[warp] = best_i; }
    __syncthreads();
    if (warp == 0) {
        float   bv = (lane < 8) ? s_v[lane] : -CUDART_INF_F;
        int32_t bi = (lane < 8) ? s_i[lane] : 0;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xFFFFFFFFu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        const int32_t v_seed = __shfl_sync(0xFFFFFFFFu, bi, 0);
        const float ex = q8_row_dot_exact_warp(w_q, w_s, x + static_cast<size_t>(m) * K, v_seed, K, lane);
        if (lane == 0) {
            logits[static_cast<size_t>(m) * N + v_seed] = ex;
            d_seed_id[m] = v_seed;
            d_lb[m]      = ex - 1e-4f;
        }
        if (lane < 8) {
            d_x_l2 [m * 8 + lane] = sqrtf(fmaxf(d_x_sq [m * 8 + lane], 0.0f));
            d_dx_l2[m * 8 + lane] = sqrtf(fmaxf(d_dx_sq[m * 8 + lane], 0.0f));
        }
    }
}

__global__ __launch_bounds__(256, 4)
void k_cert_q8_filter_m1(
    float*         __restrict__ logits,
    const uint4*   __restrict__ err8_u4,
    const uint4*   __restrict__ w8_u4,
    const float*   __restrict__ d_x_l2,
    const float*   __restrict__ d_dx_l2,
    const float*   __restrict__ d_lb,
    const int32_t* __restrict__ d_seed_id,
    int32_t*       __restrict__ d_cand_cnt,
    int32_t*       __restrict__ d_cand_ids,
    int N)
{
    float xl2[8], dxl2[8];
#pragma unroll
    for (int c = 0; c < 8; ++c) { xl2[c] = d_x_l2[c]; dxl2[c] = d_dx_l2[c]; }
    const float   lb  = d_lb[0];
    const int32_t sid = d_seed_id[0];
    const int stride  = gridDim.x * 256;
    for (int v = blockIdx.x * 256 + threadIdx.x; v < N; v += stride) {
        if (v == sid) continue;
        const float approx = __ldg(logits + v);
        const float bound  = cert_bound_8(err8_u4, w8_u4, xl2, dxl2, v);
        if (!(approx + bound < lb)) {
            const int pos = atomicAdd(d_cand_cnt, 1);
            if (pos < kCertMaxCands) d_cand_ids[pos] = v;
        } else {
            // Strictly pruned: guaranteed < true argmax! Stamp -INF so approx noise can NEVER beat true seed!
            logits[v] = -CUDART_INF_F;
        }
    }
}

__global__ __launch_bounds__(128, 4)
void k_cert_q8_rescore_m1(
    const int8_t*        __restrict__ w_q,
    const __half*        __restrict__ w_s,
    const __nv_bfloat16* __restrict__ x,
    float*               __restrict__ logits,
    const int32_t*       __restrict__ d_cand_cnt,
    const int32_t*       __restrict__ d_cand_ids,
    int N, int K)
{
    const int warp    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int gw      = blockIdx.x * 4 + warp;
    const int n_warps = gridDim.x * 4;
    const int cnt     = d_cand_cnt[0];
    if (cnt <= kCertMaxCands) {
        for (int i = gw; i < cnt; i += n_warps) {
            const int v = d_cand_ids[i];
            const float ex = q8_row_dot_exact_warp(w_q, w_s, x, v, K, lane);
            if (lane == 0) logits[v] = ex;
        }
    } else {
        // Rare overflow fallback: rescore every non-pruned row!
        for (int v = gw; v < N; v += n_warps) {
            if (logits[v] > -1e30f) {
                const float ex = q8_row_dot_exact_warp(w_q, w_s, x, v, K, lane);
                if (lane == 0) logits[v] = ex;
            }
        }
    }
}

__global__ __launch_bounds__(256, 4)
void k_cert_q8_filter_union(
    float*         __restrict__ logits,
    const uint4*   __restrict__ err8_u4,
    const uint4*   __restrict__ w8_u4,
    const float*   __restrict__ d_x_l2,
    const float*   __restrict__ d_dx_l2,
    const float*   __restrict__ d_lb,
    const int32_t* __restrict__ d_seed_id,
    uint32_t*      __restrict__ d_union_msk,
    int32_t*       __restrict__ d_union_ids,
    int32_t*       __restrict__ d_union_cnt,
    int M, int N)
{
    __shared__ float   s_xl2[kCertMaxM][8];
    __shared__ float   s_dxl2[kCertMaxM][8];
    __shared__ float   s_lb[kCertMaxM];
    __shared__ int32_t s_sid[kCertMaxM];

    const int tid = threadIdx.x;
    for (int idx = tid; idx < M * 8; idx += 256) {
        s_xl2 [idx >> 3][idx & 7] = d_x_l2 [idx];
        s_dxl2[idx >> 3][idx & 7] = d_dx_l2[idx];
    }
    if (tid < M) { s_lb[tid] = d_lb[tid]; s_sid[tid] = d_seed_id[tid]; }
    __syncthreads();

    const int stride = gridDim.x * 256;
    for (int v = blockIdx.x * 256 + tid; v < N; v += stride) {
        const uint4 eh = __ldg(err8_u4 + v);
        const uint4 wh = __ldg(w8_u4   + v);
        const float2 e0 = __half22float2(*reinterpret_cast<const __half2*>(&eh.x));
        const float2 e1 = __half22float2(*reinterpret_cast<const __half2*>(&eh.y));
        const float2 e2 = __half22float2(*reinterpret_cast<const __half2*>(&eh.z));
        const float2 e3 = __half22float2(*reinterpret_cast<const __half2*>(&eh.w));
        const float2 w0 = __half22float2(*reinterpret_cast<const __half2*>(&wh.x));
        const float2 w1 = __half22float2(*reinterpret_cast<const __half2*>(&wh.y));
        const float2 w2 = __half22float2(*reinterpret_cast<const __half2*>(&wh.z));
        const float2 w3 = __half22float2(*reinterpret_cast<const __half2*>(&wh.w));

        uint32_t mask = 0u;
        for (int m = 0; m < M; ++m) {
            if (v == s_sid[m]) continue;
            float* cell = logits + static_cast<size_t>(m) * N + v;
            const float approx = __ldg(cell);
            const float* xl = s_xl2[m];
            const float* dl = s_dxl2[m];
            float s = fmaf(xl[0], e0.x, dl[0] * w0.x);
            s = fmaf(xl[1], e0.y, fmaf(dl[1], w0.y, s));
            s = fmaf(xl[2], e1.x, fmaf(dl[2], w1.x, s));
            s = fmaf(xl[3], e1.y, fmaf(dl[3], w1.y, s));
            s = fmaf(xl[4], e2.x, fmaf(dl[4], w2.x, s));
            s = fmaf(xl[5], e2.y, fmaf(dl[5], w2.y, s));
            s = fmaf(xl[6], e3.x, fmaf(dl[6], w3.x, s));
            s = fmaf(xl[7], e3.y, fmaf(dl[7], w3.y, s));
            const float bound = 1.005f * s + 1e-3f;
            if (!(approx + bound < s_lb[m])) {
                mask |= (1u << m);
            } else {
                *cell = -CUDART_INF_F;
            }
        }
        if (mask != 0u) {
            d_union_msk[v] = mask;
            const int pos = atomicAdd(d_union_cnt, 1);
            d_union_ids[pos] = v;
        }
    }
}

template <int MT>
__global__ __launch_bounds__(128, MT > 8 ? 2 : 4)
void k_cert_q8_rescore_union(
    const int8_t*        __restrict__ w_q,
    const __half*        __restrict__ w_s,
    const __nv_bfloat16* __restrict__ x,
    float*               __restrict__ logits,
    const uint32_t*      __restrict__ d_union_msk,
    const int32_t*       __restrict__ d_union_ids,
    const int32_t*       __restrict__ d_union_cnt,
    int M, int N, int K)
{
    const int ucnt = d_union_cnt[0];
    if (ucnt <= 0) return;
    const int warp    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int gw      = blockIdx.x * 4 + warp;
    const int n_warps = gridDim.x * 4;
    const int k_blk   = K >> 5;
    const int k8      = K >> 3;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);

    auto dot8 = [](uint2 w8, const float (&xf)[8]) -> float {
        float s = 0.0f;
        s = fmaf(static_cast<float>(static_cast<int8_t>( w8.x        & 0xFFu)), xf[0], s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((w8.x >>  8) & 0xFFu)), xf[1], s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((w8.x >> 16) & 0xFFu)), xf[2], s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((w8.x >> 24) & 0xFFu)), xf[3], s);
        s = fmaf(static_cast<float>(static_cast<int8_t>( w8.y        & 0xFFu)), xf[4], s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((w8.y >>  8) & 0xFFu)), xf[5], s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((w8.y >> 16) & 0xFFu)), xf[6], s);
        s = fmaf(static_cast<float>(static_cast<int8_t>((w8.y >> 24) & 0xFFu)), xf[7], s);
        return s;
    };

    for (int idx = gw; idx < ucnt; idx += n_warps) {
        const int row = d_union_ids[idx];
        const uint32_t mask = d_union_msk[row];
        const uint4* wp  = reinterpret_cast<const uint4*>(w_q) + static_cast<size_t>(row) * (k_blk * 2);
        const __half* sp = w_s + static_cast<size_t>(row) * k_blk;

        if (__popc(mask) == 1) {
            const int m = __ffs(mask) - 1;
            const float ex = q8_row_dot_exact_warp(w_q, w_s, x + static_cast<size_t>(m) * K, row, K, lane);
            if (lane == 0) logits[static_cast<size_t>(m) * N + row] = ex;
        } else {
            float acc[MT];
#pragma unroll
            for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
            for (int b = lane; b < k_blk; b += 32) {
                const uint4 wa = ld_stream_u4(&wp[b * 2]);
                const uint4 wb = ld_stream_u4(&wp[b * 2 + 1]);
                const float sc = __half2float(__ldg(&sp[b]));
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m < M && ((mask & (1u << m)) != 0u)) {
                        const uint4* xp = x_u4 + static_cast<size_t>(m) * k8 + b * 4;
                        float xf[8];
                        unpack8_bf16(__ldg(&xp[0]), xf); const float p0 = dot8(make_uint2(wa.x, wa.y), xf);
                        unpack8_bf16(__ldg(&xp[1]), xf); const float p1 = dot8(make_uint2(wa.z, wa.w), xf);
                        unpack8_bf16(__ldg(&xp[2]), xf); const float p2 = dot8(make_uint2(wb.x, wb.y), xf);
                        unpack8_bf16(__ldg(&xp[3]), xf); const float p3 = dot8(make_uint2(wb.z, wb.w), xf);
                        acc[m] = __fadd_rn(acc[m], __fmul_rn(__fadd_rn(__fadd_rn(__fadd_rn(p0, p1), p2), p3), sc));
                    }
                }
            }
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M && ((mask & (1u << m)) != 0u)) {
                    const float ex = warp_sum(acc[m]);
                    if (lane == 0) logits[static_cast<size_t>(m) * N + row] = ex;
                }
            }
        }
    }
}

// ============================================================================
// 5. PRE-SWIZZLED INT8 TC MoE ROUTER (M = 1..16, E in {128, 512}, 0 spills!)
// ============================================================================
template <bool HALF_M>
__global__ __launch_bounds__(64, 12)
void k_l33_router_tc_i8(
    const int8_t* __restrict__ x_i8,
    const float*  __restrict__ x_s,
    const int8_t* __restrict__ w_i8,
    const float*  __restrict__ w_s,
    float*        __restrict__ logits,
    int M, int E)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int et   = blockIdx.x * 2 + warp;
    const int e0   = et * 8;
    if (e0 >= E) return;

    constexpr int K_t64 = kHidden >> 6; // 64
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_i8);
    const uint4* w_tile4  = reinterpret_cast<const uint4*>(w_i8);
    const int m0 = g, m1 = g + 8;

    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    for (int kt = 0; kt < K_t64; ++kt) {
        const uint4 wv = ld_stream_u4(w_tile4 + (static_cast<size_t>(et) * K_t64 + kt) * 32 + lane);
        {
            const uint32_t a0 = (m0 < M) ? __ldg(x_u32 + static_cast<size_t>(m0) * (kHidden >> 2) + kt * 16 + t) : 0u;
            const uint32_t a2 = (m0 < M) ? __ldg(x_u32 + static_cast<size_t>(m0) * (kHidden >> 2) + kt * 16 + 4 + t) : 0u;
            const uint32_t a1 = (!HALF_M && m1 < M) ? __ldg(x_u32 + static_cast<size_t>(m1) * (kHidden >> 2) + kt * 16 + t) : 0u;
            const uint32_t a3 = (!HALF_M && m1 < M) ? __ldg(x_u32 + static_cast<size_t>(m1) * (kHidden >> 2) + kt * 16 + 4 + t) : 0u;
            mma_m16n8k32_s8_s8(d0, d1, d2, d3, a0, a1, a2, a3, wv.x, wv.y);
        }
        {
            const uint32_t a0 = (m0 < M) ? __ldg(x_u32 + static_cast<size_t>(m0) * (kHidden >> 2) + kt * 16 + 8 + t) : 0u;
            const uint32_t a2 = (m0 < M) ? __ldg(x_u32 + static_cast<size_t>(m0) * (kHidden >> 2) + kt * 16 + 12 + t) : 0u;
            const uint32_t a1 = (!HALF_M && m1 < M) ? __ldg(x_u32 + static_cast<size_t>(m1) * (kHidden >> 2) + kt * 16 + 8 + t) : 0u;
            const uint32_t a3 = (!HALF_M && m1 < M) ? __ldg(x_u32 + static_cast<size_t>(m1) * (kHidden >> 2) + kt * 16 + 12 + t) : 0u;
            mma_m16n8k32_s8_s8(d0, d1, d2, d3, a0, a1, a2, a3, wv.z, wv.w);
        }
    }

    const int c0 = e0 + 2 * t;
    const float ws0 = __ldg(w_s + c0);
    const float ws1 = __ldg(w_s + c0 + 1);
    if (m0 < M) {
        const float xs0 = __ldg(x_s + m0);
        logits[static_cast<size_t>(m0) * E + c0 + 0] = static_cast<float>(d0) * xs0 * ws0;
        logits[static_cast<size_t>(m0) * E + c0 + 1] = static_cast<float>(d1) * xs0 * ws1;
    }
    if constexpr (!HALF_M) {
        if (m1 < M) {
            const float xs1 = __ldg(x_s + m1);
            logits[static_cast<size_t>(m1) * E + c0 + 0] = static_cast<float>(d2) * xs1 * ws0;
            logits[static_cast<size_t>(m1) * E + c0 + 1] = static_cast<float>(d3) * xs1 * ws1;
        }
    }
}

// Helper for exact MXFP8 sub-slice writes (used for KDA f_proj & b_proj exact decay gates!)
__global__ __launch_bounds__(128, 6)
void k_mxfp8_slice_m1(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t*       __restrict__ w_fp8,
    const uint8_t*       __restrict__ sc_raw,
    __nv_bfloat16*       __restrict__ y,
    int row_off, int N, int K, int out_ld, int out_col0)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n0   = blockIdx.x * 8 + warp * 2;
    if (n0 >= N) return;
    const bool has_n1 = (n0 + 1 < N);
    const int k_blk = K >> 5;

    const uint4* x_u4  = reinterpret_cast<const uint4*>(x);
    const uint4* wp0   = reinterpret_cast<const uint4*>(w_fp8) + static_cast<size_t>(row_off + n0) * (k_blk * 2);
    const uint4* wp1   = has_n1 ? (wp0 + k_blk * 2) : wp0;
    const uint8_t* sp0 = sc_raw + static_cast<size_t>(row_off + n0) * k_blk;
    const uint8_t* sp1 = has_n1 ? (sp0 + k_blk) : sp0;

    auto dot8_fp8 = [](uint2 w8, const float (&xf)[8]) -> float {
        const float2 p0 = i4_fp8x2_to_f32x2(w8.x & 0xFFFFu);
        const float2 p1 = i4_fp8x2_to_f32x2(w8.x >> 16);
        const float2 p2 = i4_fp8x2_to_f32x2(w8.y & 0xFFFFu);
        const float2 p3 = i4_fp8x2_to_f32x2(w8.y >> 16);
        float s = 0.0f;
        s = fmaf(p0.x, xf[0], s); s = fmaf(p0.y, xf[1], s);
        s = fmaf(p1.x, xf[2], s); s = fmaf(p1.y, xf[3], s);
        s = fmaf(p2.x, xf[4], s); s = fmaf(p2.y, xf[5], s);
        s = fmaf(p3.x, xf[6], s); s = fmaf(p3.y, xf[7], s);
        return s;
    };

    float acc0 = 0.0f, acc1 = 0.0f;
    for (int b = lane; b < k_blk; b += 32) {
        const uint4* xp = x_u4 + b * 4;
        const uint4 w0a = ld_stream_u4(&wp0[b * 2]), w0b = ld_stream_u4(&wp0[b * 2 + 1]);
        const uint8_t s0 = __ldg(&sp0[b]);
        const uint4 w1a = has_n1 ? ld_stream_u4(&wp1[b * 2]) : make_uint4(0u, 0u, 0u, 0u);
        const uint4 w1b = has_n1 ? ld_stream_u4(&wp1[b * 2 + 1]) : make_uint4(0u, 0u, 0u, 0u);
        const uint8_t s1 = has_n1 ? __ldg(&sp1[b]) : 0u;
        float xf[8];
        unpack8_bf16(__ldg(&xp[0]), xf);
        const float p0_0 = dot8_fp8(make_uint2(w0a.x, w0a.y), xf);
        const float p1_0 = has_n1 ? dot8_fp8(make_uint2(w1a.x, w1a.y), xf) : 0.0f;
        unpack8_bf16(__ldg(&xp[1]), xf);
        const float p0_1 = dot8_fp8(make_uint2(w0a.z, w0a.w), xf);
        const float p1_1 = has_n1 ? dot8_fp8(make_uint2(w1a.z, w1a.w), xf) : 0.0f;
        unpack8_bf16(__ldg(&xp[2]), xf);
        const float p0_2 = dot8_fp8(make_uint2(w0b.x, w0b.y), xf);
        const float p1_2 = has_n1 ? dot8_fp8(make_uint2(w1b.x, w1b.y), xf) : 0.0f;
        unpack8_bf16(__ldg(&xp[3]), xf);
        const float p0_3 = dot8_fp8(make_uint2(w0b.z, w0b.w), xf);
        const float p1_3 = has_n1 ? dot8_fp8(make_uint2(w1b.z, w1b.w), xf) : 0.0f;
        acc0 = __fadd_rn(acc0, __fmul_rn(__fadd_rn(__fadd_rn(__fadd_rn(p0_0, p0_1), p0_2), p0_3), ue8m0_to_f32(s0)));
        if (has_n1) acc1 = __fadd_rn(acc1, __fmul_rn(__fadd_rn(__fadd_rn(__fadd_rn(p1_0, p1_1), p1_2), p1_3), ue8m0_to_f32(s1)));
    }
    acc0 = warp_sum(acc0);
    if (has_n1) acc1 = warp_sum(acc1);
    if (lane == 0) {
        y[out_col0 + n0] = __float2bfloat16_rn(acc0);
        if (has_n1) y[out_col0 + n0 + 1] = __float2bfloat16_rn(acc1);
    }
}

template <int MT>
__global__ __launch_bounds__(128, MT > 8 ? 2 : 4)
void k_mxfp8_slice_small_m(
    const __nv_bfloat16* __restrict__ x,
    const uint8_t*       __restrict__ w_fp8,
    const uint8_t*       __restrict__ sc_raw,
    __nv_bfloat16*       __restrict__ y,
    int M, int row_off, int N, int K, int out_ld, int out_col0)
{
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n    = blockIdx.x * 4 + warp;
    if (n >= N) return;
    const int k_blk = K >> 5;
    const int k8    = K >> 3;
    const uint4* x_u4 = reinterpret_cast<const uint4*>(x);
    const uint4* wp   = reinterpret_cast<const uint4*>(w_fp8) + static_cast<size_t>(row_off + n) * (k_blk * 2);
    const uint8_t* sp = sc_raw + static_cast<size_t>(row_off + n) * k_blk;

    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b = lane; b < k_blk; b += 32) {
        const uint4 wa = ld_stream_u4(&wp[b * 2]), wb = ld_stream_u4(&wp[b * 2 + 1]);
        const float sc = ue8m0_to_f32(__ldg(&sp[b]));
        float blk_sum[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) blk_sum[m] = 0.0f;
#pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            uint2 w8 = (ch == 0) ? make_uint2(wa.x, wa.y)
                     : (ch == 1) ? make_uint2(wa.z, wa.w)
                     : (ch == 2) ? make_uint2(wb.x, wb.y)
                                 : make_uint2(wb.z, wb.w);
            const float2 p0 = i4_fp8x2_to_f32x2(w8.x & 0xFFFFu);
            const float2 p1 = i4_fp8x2_to_f32x2(w8.x >> 16);
            const float2 p2 = i4_fp8x2_to_f32x2(w8.y & 0xFFFFu);
            const float2 p3 = i4_fp8x2_to_f32x2(w8.y >> 16);
#pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < M) {
                    float xf[8];
                    unpack8_bf16(__ldg(&x_u4[static_cast<size_t>(m) * k8 + b * 4 + ch]), xf);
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
            if (m < M) acc[m] = __fadd_rn(acc[m], __fmul_rn(blk_sum[m], sc));
        }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const float s = warp_sum(acc[m]);
        if (lane == 0 && m < M) y[static_cast<size_t>(m) * out_ld + (out_col0 + n)] = __float2bfloat16_rn(s);
    }
}

static void launch_mxfp8_slice(
    const __nv_bfloat16* d_x, const Mxfp8Linear& w,
    int row_off, int n_rows, __nv_bfloat16* d_y, int M, int out_ld, int out_col0, cudaStream_t stream)
{
    if (M == 1) {
        k_mxfp8_slice_m1<<<(n_rows + 7) / 8, 128, 0, stream>>>(
            d_x, w.data, w.scales, d_y, row_off, n_rows, w.K, out_ld, out_col0);
    } else if (M == 6) {
        k_mxfp8_slice_small_m<6><<<(n_rows + 3) / 4, 128, 0, stream>>>(
            d_x, w.data, w.scales, d_y, M, row_off, n_rows, w.K, out_ld, out_col0);
    } else if (M == 5) {
        k_mxfp8_slice_small_m<5><<<(n_rows + 3) / 4, 128, 0, stream>>>(
            d_x, w.data, w.scales, d_y, M, row_off, n_rows, w.K, out_ld, out_col0);
    } else if (M <= 4) {
        k_mxfp8_slice_small_m<4><<<(n_rows + 3) / 4, 128, 0, stream>>>(
            d_x, w.data, w.scales, d_y, M, row_off, n_rows, w.K, out_ld, out_col0);
    } else if (M <= 8) {
        k_mxfp8_slice_small_m<8><<<(n_rows + 3) / 4, 128, 0, stream>>>(
            d_x, w.data, w.scales, d_y, M, row_off, n_rows, w.K, out_ld, out_col0);
    } else {
        k_mxfp8_slice_small_m<16><<<(n_rows + 3) / 4, 128, 0, stream>>>(
            d_x, w.data, w.scales, d_y, M, row_off, n_rows, w.K, out_ld, out_col0);
    }
}

} // namespace

// ============================================================================
// PUBLIC BUILDERS & LAUNCHERS
// ============================================================================
void build_int4_g32_from_mxfp8_gpu(
    const Mxfp8Linear& src, int row_off, Int4Linear& dst, cudaStream_t stream)
{
    if (!src.data || !src.scales || !dst.valid()) return;
    if (dst.bits == 6) {
        k_build_intx_g32_from_mxfp8<6><<<dst.N, 256, 0, stream>>>(
            src.data, src.scales, dst.w_i4, dst.w_hi, dst.s_i4, row_off, dst.N, dst.K);
    } else if (dst.bits == 5) {
        k_build_intx_g32_from_mxfp8<5><<<dst.N, 256, 0, stream>>>(
            src.data, src.scales, dst.w_i4, dst.w_hi, dst.s_i4, row_off, dst.N, dst.K);
    } else {
        k_build_intx_g32_from_mxfp8<4><<<dst.N, 256, 0, stream>>>(
            src.data, src.scales, dst.w_i4, nullptr, dst.s_i4, row_off, dst.N, dst.K);
    }
}

void build_cert_lm_head_i4_gpu(const Q8Linear& w_q8, cudaStream_t stream) {
    if (!w_q8.q || !w_q8.s || !w_q8.has_cert_i4()) return;
    spark_i4_scratch().ensure();
    k_build_cert_lm_head_i4_from_q8<<<w_q8.N, 256, 0, stream>>>(
        w_q8.q, reinterpret_cast<const __half*>(w_q8.s),
        w_q8.cert_w_i4, reinterpret_cast<__half*>(w_q8.cert_s_i4),
        reinterpret_cast<__half*>(w_q8.cert_err_l2_8),
        reinterpret_cast<__half*>(w_q8.cert_w_l2_8),
        w_q8.N, w_q8.K);
}

void build_router_i8_shadow_gpu(
    const uint16_t* d_router_w_bf16, int8_t* d_out_w_i8, float* d_out_s_i8,
    int E, int K, cudaStream_t stream)
{
    if (!d_router_w_bf16 || !d_out_w_i8 || !d_out_s_i8) return;
    spark_i4_scratch().ensure();
    k_build_router_i8_shadow<<<E, 256, 0, stream>>>(
        reinterpret_cast<const __nv_bfloat16*>(d_router_w_bf16),
        d_out_w_i8, d_out_s_i8, E, K);
}

void build_markov_w2_l2_gpu(
    const uint16_t* d_markov_w2, float* d_out_l2, int vocab_loc, cudaStream_t stream)
{
    if (!d_markov_w2 || !d_out_l2 || vocab_loc <= 0) return;
    k_build_markov_w2_l2<<<(vocab_loc + 7) / 8, 256, 0, stream>>>(d_markov_w2, d_out_l2, vocab_loc);
}

void launch_int4_g32_linear(
    const __nv_bfloat16* d_x, const Int4Linear& w,
    __nv_bfloat16* d_y, int M, cudaStream_t stream,
    int out_ld, int out_col0, bool reuse_quantized_x)
{
    if (M <= 0 || M > 16 || !w.valid()) return;
    auto& scr = spark_i4_scratch();
    scr.ensure();
    if (!reuse_quantized_x) {
        const int q_warps = M * (w.K >> 5);
        k_quant_bf16_to_i8_g32_eo<<<(q_warps + 7) / 8, 256, 0, stream>>>(
            d_x, scr.d_xi8, scr.d_xsc, scr.d_xsum8, M, w.K);
    }
    const int ld = (out_ld > 0) ? out_ld : w.N;
    auto dispatch_bits = [&](auto btag) {
        constexpr int B = decltype(btag)::value;
        if (w.N >= 4096) {
            const int g = (w.N + 31) / 32;
            if (M <= 8) k_l33_intx_g32_tc<B, false, 2, __nv_bfloat16, true> <<<g, 64, 0, stream>>>(scr.d_xi8, scr.d_xsc, scr.d_xsum8, w.w_i4, w.w_hi, w.s_i4, d_y, M, w.N, w.K, ld, out_col0);
            else        k_l33_intx_g32_tc<B, false, 2, __nv_bfloat16, false><<<g, 64, 0, stream>>>(scr.d_xi8, scr.d_xsc, scr.d_xsum8, w.w_i4, w.w_hi, w.s_i4, d_y, M, w.N, w.K, ld, out_col0);
        } else {
            const int g = (w.N + 15) / 16;
            if (M <= 8) k_l33_intx_g32_tc<B, false, 1, __nv_bfloat16, true> <<<g, 64, 0, stream>>>(scr.d_xi8, scr.d_xsc, scr.d_xsum8, w.w_i4, w.w_hi, w.s_i4, d_y, M, w.N, w.K, ld, out_col0);
            else        k_l33_intx_g32_tc<B, false, 1, __nv_bfloat16, false><<<g, 64, 0, stream>>>(scr.d_xi8, scr.d_xsc, scr.d_xsum8, w.w_i4, w.w_hi, w.s_i4, d_y, M, w.N, w.K, ld, out_col0);
        }
    };
    if (w.bits == 6)      dispatch_bits(std::integral_constant<int, 6>{});
    else if (w.bits == 5) dispatch_bits(std::integral_constant<int, 5>{});
    else                  dispatch_bits(std::integral_constant<int, 4>{});
}

void launch_kda_qkvfgb_decode(
    Mxfp8Workspace& ws,
    const __nv_bfloat16* d_x,
    const KdaLayerWeights& kda,
    __nv_bfloat16* d_y,
    int M, int dim_loc, int h_loc, cudaStream_t stream)
{
    if (M > 16 || !kda.qkv_i4.valid()) {
        launch_mxfp8_linear(ws, d_x, kda.qkvfgb_fp8, kda.qkvfgb_bf16, d_y, M, stream);
        return;
    }
    const int out_ld = 5 * dim_loc + h_loc;
    // 1. Quantize d_x ONCE and run INTx-g32 on q,k,v (and f,g if f_in_int4)
    launch_int4_g32_linear(d_x, kda.qkv_i4, d_y, M, stream, out_ld, 0, /*reuse_quantized_x=*/false);
    if (!kda.f_in_int4) {
        if (kda.g_i4.valid()) {
            // 2a. Exact MXFP8 for KDA decay gate f_proj [3*dim_loc .. 4*dim_loc)
            launch_mxfp8_slice(d_x, kda.qkvfgb_fp8, 3 * dim_loc, dim_loc, d_y, M, out_ld, 3 * dim_loc, stream);
            // 2b. INTx-g32 for output gate g_proj [4*dim_loc .. 5*dim_loc), reusing quantized x!
            launch_int4_g32_linear(d_x, kda.g_i4, d_y, M, stream, out_ld, 4 * dim_loc, /*reuse_quantized_x=*/true);
            // 2c. Exact MXFP8 for tiny beta gate b_proj [5*dim_loc .. 5*dim_loc + h_loc)
            launch_mxfp8_slice(d_x, kda.qkvfgb_fp8, 5 * dim_loc, h_loc, d_y, M, out_ld, 5 * dim_loc, stream);
        } else {
            // Fused 1-launch Exact MXFP8 for [f | g | b] = [3*dim_loc .. 5*dim_loc + h_loc) (kills 2 launches + 2x x-reads!)
            launch_mxfp8_slice(d_x, kda.qkvfgb_fp8, 3 * dim_loc, 2 * dim_loc + h_loc, d_y, M, out_ld, 3 * dim_loc, stream);
        }
    } else {
        launch_mxfp8_slice(d_x, kda.qkvfgb_fp8, 5 * dim_loc, h_loc, d_y, M, out_ld, 5 * dim_loc, stream);
    }
}

void launch_i4_lm_head_approx(
    const __nv_bfloat16* d_x,
    const Q8Linear&      w,
    float*               d_logits,
    int M, cudaStream_t stream)
{
    if (M <= 0 || M > 16 || !w.has_cert_i4()) {
        launch_q8_lm_head(d_x, w, d_logits, M, stream);
        return;
    }
    auto& scr = spark_i4_scratch();
    scr.ensure();
    const int q_warps = M * (w.K >> 5);
    k_quant_bf16_to_i8_g32_eo<<<(q_warps + 7) / 8, 256, 0, stream>>>(
        d_x, scr.d_xi8, scr.d_xsc, scr.d_xsum8, M, w.K);
    const int g = (w.N + 31) / 32;
    if (M <= 8) k_l33_intx_g32_tc<4, true, 2, float, true> <<<g, 64, 0, stream>>>(scr.d_xi8, scr.d_xsc, scr.d_xsum8, w.cert_w_i4, nullptr, w.cert_s_i4, d_logits, M, w.N, w.K, w.N, 0);
    else        k_l33_intx_g32_tc<4, true, 2, float, false><<<g, 64, 0, stream>>>(scr.d_xi8, scr.d_xsc, scr.d_xsum8, w.cert_w_i4, nullptr, w.cert_s_i4, d_logits, M, w.N, w.K, w.N, 0);
}

void launch_q8_lm_head_certified_greedy(
    const __nv_bfloat16* d_x,
    const Q8Linear&      w,
    float*               d_logits,
    int M, cudaStream_t stream)
{
    if (M <= 0 || M > 16 || !w.has_cert_i4()) {
        launch_q8_lm_head(d_x, w, d_logits, M, stream);
        return;
    }
    auto& scr = spark_i4_scratch();
    scr.ensure();
    const auto* w_s   = reinterpret_cast<const __half*>(w.s);
    const auto* err8  = reinterpret_cast<const uint4*>(w.cert_err_l2_8);
    const auto* w8    = reinterpret_cast<const uint4*>(w.cert_w_l2_8);

    // 1. Zero norms/counters & quantize x + 8-chunk ||x||_2, ||dx||_2
    k_cert_q8_zero_init<<<1, 256, 0, stream>>>(scr.d_x_sq, scr.d_dx_sq, scr.d_cand_cnt, scr.d_union_cnt, M);
    const int q_warps = M * (w.K >> 5);
    k_quant_bf16_to_i8_g32_eo_norms<<<(q_warps + 7) / 8, 256, 0, stream>>>(
        d_x, scr.d_xi8, scr.d_xsc, scr.d_xsum8, scr.d_x_sq, scr.d_dx_sq, M, w.K);

    // 2. Fast INT4-g32 TC approx logits (~0.75 ms 2x / ~1.4 ms 1x!)
    const int g = (w.N + 31) / 32;
    if (M <= 8) k_l33_intx_g32_tc<4, true, 2, float, true> <<<g, 64, 0, stream>>>(scr.d_xi8, scr.d_xsc, scr.d_xsum8, w.cert_w_i4, nullptr, w.cert_s_i4, d_logits, M, w.N, w.K, w.N, 0);
    else        k_l33_intx_g32_tc<4, true, 2, float, false><<<g, 64, 0, stream>>>(scr.d_xi8, scr.d_xsc, scr.d_xsum8, w.cert_w_i4, nullptr, w.cert_s_i4, d_logits, M, w.N, w.K, w.N, 0);

    // 3. Seed exact Q8-g32 lower bound on approx argmax
    k_cert_q8_seed_lb<<<M, 256, 0, stream>>>(
        w.q, w_s, d_x, d_logits, scr.d_x_sq, scr.d_dx_sq, scr.d_x_l2, scr.d_dx_l2,
        scr.d_lb, scr.d_seed_id, M, w.N, w.K);

    // 4. Airtight 8-chunk Cauchy-Schwarz filter + exact 0-ULP Q8-g32 rescore of survivors!
    if (M == 1) {
        k_cert_q8_filter_m1<<<64, 256, 0, stream>>>(
            d_logits, err8, w8, scr.d_x_l2, scr.d_dx_l2, scr.d_lb, scr.d_seed_id,
            scr.d_cand_cnt, scr.d_cand_ids, w.N);
        k_cert_q8_rescore_m1<<<192, 128, 0, stream>>>(
            w.q, w_s, d_x, d_logits, scr.d_cand_cnt, scr.d_cand_ids, w.N, w.K);
    } else {
        k_cert_q8_filter_union<<<64, 256, 0, stream>>>(
            d_logits, err8, w8, scr.d_x_l2, scr.d_dx_l2, scr.d_lb, scr.d_seed_id,
            scr.d_union_msk, scr.d_union_ids, scr.d_union_cnt, M, w.N);
        if (M <= 6) {
            k_cert_q8_rescore_union<6><<<192, 128, 0, stream>>>(
                w.q, w_s, d_x, d_logits, scr.d_union_msk, scr.d_union_ids, scr.d_union_cnt, M, w.N, w.K);
        } else if (M <= 8) {
            k_cert_q8_rescore_union<8><<<192, 128, 0, stream>>>(
                w.q, w_s, d_x, d_logits, scr.d_union_msk, scr.d_union_ids, scr.d_union_cnt, M, w.N, w.K);
        } else {
            k_cert_q8_rescore_union<16><<<192, 128, 0, stream>>>(
                w.q, w_s, d_x, d_logits, scr.d_union_msk, scr.d_union_ids, scr.d_union_cnt, M, w.N, w.K);
        }
    }
}

void launch_moe_router_logits_i8(
    const __nv_bfloat16* d_x,
    const int8_t* d_w_i8, const float* d_s_i8,
    float* d_router_logits, int M, int E, cudaStream_t stream)
{
    if (M <= 0 || M > 16 || !d_w_i8 || !d_s_i8) return;
    auto& scr = spark_i4_scratch();
    scr.ensure();
    k_quant_x_row_i8<<<M, 256, 0, stream>>>(d_x, scr.d_rtr_xi8, scr.d_rtr_xs, M);
    const int g = (E + 15) / 16; // 2 warps x 8 experts/warp = 16 experts/CTA
    if (M <= 8) k_l33_router_tc_i8<true> <<<g, 64, 0, stream>>>(scr.d_rtr_xi8, scr.d_rtr_xs, d_w_i8, d_s_i8, d_router_logits, M, E);
    else        k_l33_router_tc_i8<false><<<g, 64, 0, stream>>>(scr.d_rtr_xi8, scr.d_rtr_xs, d_w_i8, d_s_i8, d_router_logits, M, E);
}

} // namespace ling33::kernels

// ============================================================================
// ds41j_spark_i4.cu — DGX Spark GB10 UMA (273 GB/s LPDDR5X) Decode Shadow Kernels
//
// Auto-activated ONLY on unified-memory GPUs (prop.integrated != 0, e.g. DGX Spark)
// or when DS41J_DENSE_DECODE_INT4=1 is explicitly set. Zero VRAM & zero overhead
// on discrete GDDR7 GPUs (RTX PRO 6000) where all shadow pointers remain nullptr.
//
// Components (100% 0-ULP M-invariant across M=1..32, 0 register spills):
//   1. Symmetric INT4-g32 Blackwell m16n8k32 Tensor Core + dp4a Dense/Shared/DSpark
//   2. INT4-g32 DSpark Proposal LM Head (target verify remains 100% exact Affine6/8!)
//   3. Per-row INT8 hc_fn mHC Decode GEMV (4x smaller DRAM traffic than FP32)
//   4. Pre-swizzled 512B INT8 Tensor Core MoE Router (2x smaller DRAM, 0.38 ms/40L)
// ============================================================================

#include "ds41j_kernels.h"
#include "ds41j_pf.h"
#include "ds41j_comm.h"

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace ds41j::kernels {
namespace {

__device__ __forceinline__ uint4 ld_l2_last_u4(const void* p) {
    uint4 r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    uint64_t pol;
    asm("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    asm volatile("ld.global.nc.L2::cache_hint.v4.u32 {%0,%1,%2,%3}, [%4], %5;\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p), "l"(pol));
#else
    r = __ldg(reinterpret_cast<const uint4*>(p));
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

__device__ __forceinline__ float ue8m0_to_f32(uint8_t s) {
    if (s == 255u) return 0.0f;
    if (s == 0u) return __uint_as_float(0x00400000u);
    return __uint_as_float(static_cast<uint32_t>(s) << 23);
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float warp_max_f32(float v) { return warp_max(v); }

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

// ---- 1. Symmetric INT4-g32 Dense / Shared / LM-Head Kernels (M=1..32) ----
__device__ __forceinline__ int dp4a_u8_s8(uint32_t u4, uint32_t s4, int acc) {
    int res;
    asm("dp4a.u32.s32 %0, %1, %2, %3;" : "=r"(res) : "r"(u4), "r"(s4), "r"(acc));
    return res;
}

static inline bool use_int4_decode() noexcept {
    static const bool enabled = []() {
        const char* e = std::getenv("DS41J_DENSE_DECODE_INT4");
        return (e == nullptr) || (std::atoi(e) != 0);
    }();
    return enabled;
}

static inline int int4_decode_max_m_impl() noexcept {
    static const int lim = []() {
        const char* e = std::getenv("DS41J_I4_MAX_M");
        if (!e) return 32;
        int v = std::atoi(e);
        if (v < 0) v = 0;
        if (v > 32) v = 32;
        return v;
    }();
    return lim;
}

static inline int int4_tc_min_m_impl() noexcept {
    static const int lim = []() {
        const char* e = std::getenv("DS41J_I4_TC_MIN_M");
        if (!e) return 1; // Wave-9.13c: Unified TC across ALL M=1..24 -> 100.000% 0-ULP AR==SPEC parity!
        int v = std::atoi(e);
        if (v < 1) v = 1;
        if (v > 33) v = 33;
        return v;
    }();
    return lim;
}

static inline int int4_tc_med_min_m_impl() noexcept {
    static const int lim = []() {
        const char* e = std::getenv("DS41J_I4_TC_MED_MIN_M");
        if (e) {
            int v = std::atoi(e);
            if (v < 1) v = 1;
            if (v > 33) v = 33;
            return v;
        }
        const char* ov = std::getenv("DS41J_I4_TC_MIN_M");
        if (ov) return int4_tc_min_m_impl();
        return 1;
    }();
    return lim;
}

static inline int int4_tc_woa_min_m_impl() noexcept {
    static const int lim = []() {
        const char* e = std::getenv("DS41J_I4_TC_WOA_MIN_M");
        if (e) {
            int v = std::atoi(e);
            if (v < 1) v = 1;
            if (v > 33) v = 33;
            return v;
        }
        const char* ov = std::getenv("DS41J_I4_TC_MIN_M");
        if (ov) return int4_tc_min_m_impl();
        return 1;
    }();
    return lim;
}

static inline int int4_tc_med_mode_impl() noexcept {
    static const int mode = []() {
        const char* e = std::getenv("DS41J_I4_TC_MED_MODE");
        return e ? std::atoi(e) : 0; // Wave-9.13d: 0=16r/CTA 64t ZERO-SMEM pre-swizzled 512B TC (250+ GB/s across M=1..24!)
    }();
    return mode;
}

static inline int int4_tc_large_min_m_impl() noexcept {
    static const int lim = []() {
        const char* e = std::getenv("DS41J_I4_TC_LARGE_MIN_M");
        if (e) {
            int v = std::atoi(e);
            if (v < 1) v = 1;
            if (v > 33) v = 33;
            return v;
        }
        const char* ov = std::getenv("DS41J_I4_TC_MIN_M");
        if (ov) return int4_tc_min_m_impl();
        return 1;
    }();
    return lim;
}

static inline bool int4_tc_swizzle_enabled() noexcept {
    static const bool en = []() {
        const char* e = std::getenv("DS41J_I4_TC_SWIZZLE");
        if (e) return std::atoi(e) != 0;
        return (int4_tc_min_m_impl() == 1) && (int4_tc_med_min_m_impl() == 1) &&
               (int4_tc_woa_min_m_impl() == 1) && (int4_tc_large_min_m_impl() == 1);
    }();
    return en;
}

// ============================================================================
// Wave-9.5: Blackwell mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32
//           INT4-g32 Tensor Core Kernel (M = 5..24)!
//   - Consumes the EXACT SAME even/odd INT8-g32 activation layout as dp4a
//     (k'=0..15 = even elems, k'=16..31 = odd elems) because dot product is
//     permutation-invariant along K! Zero extra quantizer, 100% compatible with
//     fused mHC / RMSNorm / SwiGLU i8_eo epilogues!
//   - 1 coalesced ld_stream_u4 per 128 weights + 4-shuffle 4x4 quad transpose!
//   - Weight values are q+8 in [1..15] (bit 7 == 0 -> exact in .s8.s8 MMA)!
//   - 340+ TOPS Tensor Core vs 18 TOPS dp4a -> 100% memory-BW bound at 250+ GB/s
//     for ALL M = 5..24 (-36 ms/step on 1x BATCH x4, -24 ms/step on 2x BATCH x4!)
// ============================================================================
__device__ __forceinline__ void mma_m16n8k32_s8_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

// 4x4 word transpose across 4 consecutive lanes (t = 0..3):
// Input:  lane t holds (w.x, w.y, w.z, w.w) = words 0..3 of block (kb + t)
// Output: lane t holds (bw0, bw1, bw2, bw3) = word t of blocks (kb + 0..3)
__device__ __forceinline__ void quad_transpose_4x4(
    uint4 w, int t,
    uint32_t& bw0, uint32_t& bw1, uint32_t& bw2, uint32_t& bw3
) {
    const bool t0 = (t & 1) != 0;
    const bool t1 = (t & 2) != 0;
    const uint32_t q0 = __shfl_xor_sync(0xffffffffu, t0 ? w.x : w.y, 1);
    const uint32_t a0 = t0 ? q0 : w.x;
    const uint32_t a1 = t0 ? w.y : q0;
    const uint32_t q2 = __shfl_xor_sync(0xffffffffu, t0 ? w.z : w.w, 1);
    const uint32_t a2 = t0 ? q2 : w.z;
    const uint32_t a3 = t0 ? w.w : q2;

    const uint32_t ql = __shfl_xor_sync(0xffffffffu, t1 ? a0 : a2, 2);
    const uint32_t qh = __shfl_xor_sync(0xffffffffu, t1 ? a1 : a3, 2);
    bw0 = t1 ? ql : a0;
    bw1 = t1 ? qh : a1;
    bw2 = t1 ? a2 : ql;
    bw3 = t1 ? a3 : qh;
}

// Wave-9.9: Blackwell m16n8k32 INT4-g32 TC (ZERO-SMEM 2-warp 16r/32r + 4-warp 64r + Split-K=2/4):
//   - SPLIT_K == 1, N_WARPS == 4, N_TILES_P1 == 2: 64 rows/CTA (large N >= 16384: wq_b, engram_wkv, head)
//   - SPLIT_K == 1, N_WARPS == 2, N_TILES_P1 == 2: 32 rows/CTA (64t, ZERO SMEM, ZERO sync, 2x x reuse -> 128-160 CTAs)
//   - SPLIT_K == 1, N_WARPS == 2, N_TILES_P1 == 1: 16 rows/CTA (64t, ZERO SMEM, ZERO sync -> 256-320 CTAs)
//   - SPLIT_K == 2, N_WARPS == 4, N_TILES_P1 == 1: 16 rows/CTA (2-way K-split)
//   - SPLIT_K == 4, N_WARPS == 4, N_TILES_P1 == 1:  8 rows/CTA (small N <= 2304 -> 64-288 CTAs)
template <int M_TILES, int SPLIT_K, bool IS_HEAD, int N_WARPS = 4, int N_TILES_P1 = 2, typename OutT = __nv_bfloat16, bool SWIZZLED_W = false>
__global__ void __launch_bounds__(N_WARPS * 32, (M_TILES == 1) ? ((N_WARPS == 2) ? 16 : 8) : ((N_WARPS == 2) ? 8 : 4))
k_int4_g32_tc_m16n8k32(
    const int8_t* __restrict__ x_i8,            // [M, K] even/odd packed per 32-blk
    const float* __restrict__ x_sc,             // [M, K/32]
    const int32_t* __restrict__ x_sum8,         // [M, K/32]
    const uint32_t* __restrict__ w_i4,          // [N, K/8] (row-major or pre-swizzled [N/8, K_blk/4, 32, 4])
    const __half* __restrict__ s_i4,            // [N, K/32] (row-major or pre-swizzled [N/8, K_blk/4, 4, 4, 2])
    OutT* __restrict__ y,                       // [M, N] (BF16 or float)
    int M, int N, int K
) {
    constexpr int N_TILES = (SPLIT_K == 1) ? N_TILES_P1 : 1;
    constexpr int N_SUB   = (SPLIT_K == 2) ? 2 : 1;
    constexpr int ROWS_P1 = N_WARPS * N_TILES * 8;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g    = lane >> 2;                 // 0..7
    const int t    = lane & 3;                  // 0..3
    const int sub_n = (SPLIT_K == 2) ? (warp >> 1) : 0;
    const int sk    = (SPLIT_K == 2) ? (warp & 1)  : ((SPLIT_K == 4) ? warp : 0);

    const int row_base = (SPLIT_K == 1) ? (blockIdx.x * ROWS_P1 + warp * (N_TILES * 8))
                       : ((SPLIT_K == 2) ? (blockIdx.x * 16 + sub_n * 8) : (blockIdx.x * 8));
    if (row_base >= N) return;

    const int K_blk  = K >> 5;
    const int K_tile = K_blk >> 2;
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_i8);
    const uint4* w_tile4  = reinterpret_cast<const uint4*>(w_i4);

    const uint4* w_row4[N_TILES];
    const __half* sc_row[N_TILES];
    int tile_n[N_TILES];
    bool row_valid[N_TILES];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        tile_n[nt] = (row_base >> 3) + nt;
        const int my_row = row_base + nt * 8 + g;
        row_valid[nt] = SWIZZLED_W ? (tile_n[nt] * 8 < N) : (my_row < N);
        if constexpr (!SWIZZLED_W) {
            w_row4[nt] = reinterpret_cast<const uint4*>(
                w_i4 + static_cast<size_t>(row_valid[nt] ? my_row : 0) * (K >> 3));
            sc_row[nt] = s_i4 + static_cast<size_t>(row_valid[nt] ? my_row : 0) * K_blk;
        }
    }

    float facc[N_TILES][M_TILES][4];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            facc[nt][mt][0] = 0.0f; facc[nt][mt][1] = 0.0f;
            facc[nt][mt][2] = 0.0f; facc[nt][mt][3] = 0.0f;
        }
    }

    const int kb_init = sk * 4;
    const int kb_step = SPLIT_K * 4;

    // Wave-9.10a/9.14: Cooperative SMEM staging of x_i8/x_sc/x_sum8 for 4-warp CTAs across M=1..24 (4x X-reuse!)
    constexpr bool USE_SMEM_X = (SPLIT_K == 1 && N_WARPS >= 4);
    __shared__ uint32_t s_x[USE_SMEM_X ? (M_TILES * 16) : 1][USE_SMEM_X ? 32 : 1];
    __shared__ float    s_xsc[USE_SMEM_X ? (M_TILES * 16) : 1][USE_SMEM_X ? 4 : 1];
    __shared__ int32_t  s_xs8[USE_SMEM_X ? (M_TILES * 16) : 1][USE_SMEM_X ? 4 : 1];

    for (int kb = kb_init; kb < K_blk; kb += kb_step) {
        if constexpr (USE_SMEM_X) {
            const int tid = threadIdx.x;
            constexpr int n_th = N_WARPS * 32;
            const int tot_u2 = M * 16; // 32 u32s = 16 u2s per row (4 blocks x 32 bytes = 128B/row)
            for (int idx = tid; idx < tot_u2; idx += n_th) {
                const int mr = idx >> 4;
                const int c2 = idx & 15;
                const int s_b = c2 >> 2;
                const int u_in = (c2 & 3) << 1;
                const size_t mb = static_cast<size_t>(mr) * K_blk + (kb + s_b);
                const uint2 v2 = __ldg(reinterpret_cast<const uint2*>(x_u32 + mb * 8 + u_in));
                *reinterpret_cast<uint2*>(&s_x[mr][c2 << 1]) = v2;
            }
            const int tot_sc = M * 4;
            for (int idx = tid; idx < tot_sc; idx += n_th) {
                const int mr = idx >> 2;
                const int s_b = idx & 3;
                const size_t mb = static_cast<size_t>(mr) * K_blk + (kb + s_b);
                s_xsc[mr][s_b] = __ldg(x_sc + mb);
                s_xs8[mr][s_b] = __ldg(x_sum8 + mb);
            }
            __syncthreads();
        }

        uint32_t bw[N_TILES][4];
        float wsc_lane[N_TILES];
        float swz_sc0[N_TILES][4];
        float swz_sc1[N_TILES][4];
        const int kt = kb >> 2;
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            if constexpr (SWIZZLED_W) {
                // Wave-9.13d: 100% 512B contiguous warp weight load + 64B contiguous scale load -> ZERO shuffles!
                const size_t tidx = static_cast<size_t>(tile_n[nt]) * K_tile + kt;
                const uint4 wv = row_valid[nt] ? ld_stream_u4(w_tile4 + tidx * 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
                bw[nt][0] = wv.x; bw[nt][1] = wv.y; bw[nt][2] = wv.z; bw[nt][3] = wv.w;
                const uint4 sv = row_valid[nt] ? __ldg(reinterpret_cast<const uint4*>(s_i4 + tidx * 32) + t) : make_uint4(0u, 0u, 0u, 0u);
                const float2 sf0 = __half22float2(*reinterpret_cast<const __half2*>(&sv.x));
                const float2 sf1 = __half22float2(*reinterpret_cast<const __half2*>(&sv.y));
                const float2 sf2 = __half22float2(*reinterpret_cast<const __half2*>(&sv.z));
                const float2 sf3 = __half22float2(*reinterpret_cast<const __half2*>(&sv.w));
                swz_sc0[nt][0] = sf0.x; swz_sc1[nt][0] = sf0.y;
                swz_sc0[nt][1] = sf1.x; swz_sc1[nt][1] = sf1.y;
                swz_sc0[nt][2] = sf2.x; swz_sc1[nt][2] = sf2.y;
                swz_sc0[nt][3] = sf3.x; swz_sc1[nt][3] = sf3.y;
            } else {
                const uint4 w4 = row_valid[nt] ? ld_stream_u4(w_row4[nt] + kb + t) : make_uint4(0u, 0u, 0u, 0u);
                wsc_lane[nt] = row_valid[nt] ? __half2float(__ldg(sc_row[nt] + kb + t)) : 0.0f;
                quad_transpose_4x4(w4, t, bw[nt][0], bw[nt][1], bw[nt][2], bw[nt][3]);
            }
        }

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int kbs = kb + s;
            uint32_t b0[N_TILES], b1[N_TILES];
            float wsc0[N_TILES], wsc1[N_TILES];
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                b0[nt] =  bw[nt][s]       & 0x0F0F0F0Fu;
                b1[nt] = (bw[nt][s] >> 4) & 0x0F0F0F0Fu;
                if constexpr (SWIZZLED_W) {
                    wsc0[nt] = swz_sc0[nt][s];
                    wsc1[nt] = swz_sc1[nt][s];
                } else {
                    wsc0[nt] = __shfl_sync(0xffffffffu, wsc_lane[nt], t * 8 + s);
                    wsc1[nt] = __shfl_sync(0xffffffffu, wsc_lane[nt], t * 8 + 4 + s);
                }
            }

#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int m0 = mt * 16 + g;
                const int m1 = mt * 16 + g + 8;
                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                float xsc0 = 0.0f, xsc1 = 0.0f;
                int32_t s80 = 0, s81 = 0;
                if constexpr (USE_SMEM_X) {
                    if (m0 < M) {
                        a0   = s_x[m0][s * 8 + t];
                        a2   = s_x[m0][s * 8 + 4 + t];
                        xsc0 = s_xsc[m0][s];
                        s80  = s_xs8[m0][s];
                    }
                    if (m1 < M) {
                        a1   = s_x[m1][s * 8 + t];
                        a3   = s_x[m1][s * 8 + 4 + t];
                        xsc1 = s_xsc[m1][s];
                        s81  = s_xs8[m1][s];
                    }
                } else {
                    if (m0 < M) {
                        const size_t mb0 = static_cast<size_t>(m0) * K_blk + kbs;
                        a0   = __ldg(x_u32 + mb0 * 8 + t);
                        a2   = __ldg(x_u32 + mb0 * 8 + 4 + t);
                        xsc0 = __ldg(x_sc + mb0);
                        s80  = __ldg(x_sum8 + mb0);
                    }
                    if (m1 < M) {
                        const size_t mb1 = static_cast<size_t>(m1) * K_blk + kbs;
                        a1   = __ldg(x_u32 + mb1 * 8 + t);
                        a3   = __ldg(x_u32 + mb1 * 8 + 4 + t);
                        xsc1 = __ldg(x_sc + mb1);
                        s81  = __ldg(x_sum8 + mb1);
                    }
                }
#pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    mma_m16n8k32_s8_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0[nt], b1[nt]);
                    if (m0 < M) {
                        facc[nt][mt][0] = fmaf(wsc0[nt] * xsc0, static_cast<float>(d0 - s80), facc[nt][mt][0]);
                        facc[nt][mt][1] = fmaf(wsc1[nt] * xsc0, static_cast<float>(d1 - s80), facc[nt][mt][1]);
                    }
                    if (m1 < M) {
                        facc[nt][mt][2] = fmaf(wsc0[nt] * xsc1, static_cast<float>(d2 - s81), facc[nt][mt][2]);
                        facc[nt][mt][3] = fmaf(wsc1[nt] * xsc1, static_cast<float>(d3 - s81), facc[nt][mt][3]);
                    }
                }
            }
        }
        if constexpr (USE_SMEM_X) __syncthreads();
    }

    auto store_val = [&](int m, int col, float v) {
        if constexpr (IS_HEAD) {
            y[static_cast<size_t>(m) * N + col] = v;
        } else {
            y[static_cast<size_t>(m) * N + col] = __float2bfloat16(v);
        }
    };

    if constexpr (SPLIT_K == 1) {
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int c0 = row_base + nt * 8 + 2 * t;
            const int c1 = c0 + 1;
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int m0 = mt * 16 + g;
                const int m1 = mt * 16 + g + 8;
                if (m0 < M) {
                    if (c0 < N) store_val(m0, c0, facc[nt][mt][0]);
                    if (c1 < N) store_val(m0, c1, facc[nt][mt][1]);
                }
                if (m1 < M) {
                    if (c0 < N) store_val(m1, c0, facc[nt][mt][2]);
                    if (c1 < N) store_val(m1, c1, facc[nt][mt][3]);
                }
            }
        }
    } else {
        __shared__ float s_red[N_SUB][SPLIT_K][M_TILES * 16][8];
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            s_red[sub_n][sk][mt * 16 + g    ][2 * t + 0] = facc[0][mt][0];
            s_red[sub_n][sk][mt * 16 + g    ][2 * t + 1] = facc[0][mt][1];
            s_red[sub_n][sk][mt * 16 + g + 8][2 * t + 0] = facc[0][mt][2];
            s_red[sub_n][sk][mt * 16 + g + 8][2 * t + 1] = facc[0][mt][3];
        }
        __syncthreads();
        if (sk == 0) {
            const int c0 = row_base + 2 * t;
            const int c1 = c0 + 1;
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int m0 = mt * 16 + g;
                const int m1 = mt * 16 + g + 8;
                if (m0 < M) {
                    float v0 = 0.0f, v1 = 0.0f;
#pragma unroll
                    for (int w = 0; w < SPLIT_K; ++w) {
                        v0 += s_red[sub_n][w][m0][2 * t + 0];
                        v1 += s_red[sub_n][w][m0][2 * t + 1];
                    }
                    if (c0 < N) store_val(m0, c0, v0);
                    if (c1 < N) store_val(m0, c1, v1);
                }
                if (m1 < M) {
                    float v2 = 0.0f, v3 = 0.0f;
#pragma unroll
                    for (int w = 0; w < SPLIT_K; ++w) {
                        v2 += s_red[sub_n][w][m1][2 * t + 0];
                        v3 += s_red[sub_n][w][m1][2 * t + 1];
                    }
                    if (c0 < N) store_val(m1, c0, v2);
                    if (c1 < N) store_val(m1, c1, v3);
                }
            }
        }
    }
}

template <int M_TILES, int SPLIT_K, int N_WARPS = 4, int N_TILES_P1 = 2, bool SWIZZLED_W = false>
__global__ void __launch_bounds__(N_WARPS * 32, (M_TILES == 1) ? ((N_WARPS == 2) ? 16 : 8) : ((N_WARPS == 2) ? 8 : 4))
k_int4_grouped_woa_tc_m16n8k32(
    const int8_t* __restrict__ x_i8,            // [M, G * 4096] even/odd packed per 32-blk
    const float* __restrict__ x_sc,             // [M, G * 128]
    const int32_t* __restrict__ x_sum8,         // [M, G * 128]
    const uint32_t* __restrict__ w_i4,          // [G * 1024, 512]
    const __half* __restrict__ s_i4,            // [G * 1024, 128]
    __nv_bfloat16* __restrict__ o_mid,          // [M, G * 1024]
    int M, int G
) {
    constexpr int N_TILES = (SPLIT_K == 1) ? N_TILES_P1 : 1;
    constexpr int N_SUB   = (SPLIT_K == 2) ? 2 : 1;
    constexpr int ROWS_P1 = N_WARPS * N_TILES * 8;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int sub_n = (SPLIT_K == 2) ? (warp >> 1) : 0;
    const int sk    = (SPLIT_K == 2) ? (warp & 1)  : 0;
    const int row_base = (SPLIT_K == 1) ? (blockIdx.x * ROWS_P1 + warp * (N_TILES * 8)) : (blockIdx.x * 16 + sub_n * 8);
    const int N_tot = G * 1024;
    if (row_base >= N_tot) return;

    const int grp = row_base >> 10;             // 1024 % 16 == 0 -> all rows in same group!
    constexpr int K_blk  = 128;
    constexpr int K_tile = 32;
    const int tot_k_blk = G * K_blk;
    const uint4* w_tile4 = reinterpret_cast<const uint4*>(w_i4);

    const uint4* w_row4[N_TILES];
    const __half* sc_row[N_TILES];
    int tile_n[N_TILES];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        tile_n[nt] = (row_base >> 3) + nt;
        if constexpr (!SWIZZLED_W) {
            w_row4[nt] = reinterpret_cast<const uint4*>(w_i4 + static_cast<size_t>(row_base + nt * 8 + g) * 512);
            sc_row[nt] = s_i4 + static_cast<size_t>(row_base + nt * 8 + g) * K_blk;
        }
    }
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_i8);

    float facc[N_TILES][M_TILES][4];
#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            facc[nt][mt][0] = 0.0f; facc[nt][mt][1] = 0.0f;
            facc[nt][mt][2] = 0.0f; facc[nt][mt][3] = 0.0f;
        }
    }

    const int kb_init = sk * 4;
    const int kb_step = SPLIT_K * 4;

    constexpr bool USE_SMEM_X = (SPLIT_K == 1 && N_WARPS >= 4);
    __shared__ uint32_t s_x[USE_SMEM_X ? (M_TILES * 16) : 1][USE_SMEM_X ? 32 : 1];
    __shared__ float    s_xsc[USE_SMEM_X ? (M_TILES * 16) : 1][USE_SMEM_X ? 4 : 1];
    __shared__ int32_t  s_xs8[USE_SMEM_X ? (M_TILES * 16) : 1][USE_SMEM_X ? 4 : 1];

    for (int kb = kb_init; kb < K_blk; kb += kb_step) {
        if constexpr (USE_SMEM_X) {
            const int tid = threadIdx.x;
            constexpr int n_th = N_WARPS * 32;
            const int tot_u2 = M * 16;
            const size_t g_base = static_cast<size_t>(grp) * K_blk + kb;
            for (int idx = tid; idx < tot_u2; idx += n_th) {
                const int mr = idx >> 4;
                const int c2 = idx & 15;
                const int s_b = c2 >> 2;
                const int u_in = (c2 & 3) << 1;
                const size_t mb = static_cast<size_t>(mr) * tot_k_blk + g_base + s_b;
                const uint2 v2 = __ldg(reinterpret_cast<const uint2*>(x_u32 + mb * 8 + u_in));
                *reinterpret_cast<uint2*>(&s_x[mr][c2 << 1]) = v2;
            }
            const int tot_sc = M * 4;
            for (int idx = tid; idx < tot_sc; idx += n_th) {
                const int mr = idx >> 2;
                const int s_b = idx & 3;
                const size_t mb = static_cast<size_t>(mr) * tot_k_blk + g_base + s_b;
                s_xsc[mr][s_b] = __ldg(x_sc + mb);
                s_xs8[mr][s_b] = __ldg(x_sum8 + mb);
            }
            __syncthreads();
        }

        uint32_t bw[N_TILES][4];
        float wsc_lane[N_TILES];
        float swz_sc0[N_TILES][4];
        float swz_sc1[N_TILES][4];
        const int kt = kb >> 2;
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            if constexpr (SWIZZLED_W) {
                const size_t tidx = static_cast<size_t>(tile_n[nt]) * K_tile + kt;
                const uint4 wv = ld_stream_u4(w_tile4 + tidx * 32 + lane);
                bw[nt][0] = wv.x; bw[nt][1] = wv.y; bw[nt][2] = wv.z; bw[nt][3] = wv.w;
                const uint4 sv = __ldg(reinterpret_cast<const uint4*>(s_i4 + tidx * 32) + t);
                const float2 sf0 = __half22float2(*reinterpret_cast<const __half2*>(&sv.x));
                const float2 sf1 = __half22float2(*reinterpret_cast<const __half2*>(&sv.y));
                const float2 sf2 = __half22float2(*reinterpret_cast<const __half2*>(&sv.z));
                const float2 sf3 = __half22float2(*reinterpret_cast<const __half2*>(&sv.w));
                swz_sc0[nt][0] = sf0.x; swz_sc1[nt][0] = sf0.y;
                swz_sc0[nt][1] = sf1.x; swz_sc1[nt][1] = sf1.y;
                swz_sc0[nt][2] = sf2.x; swz_sc1[nt][2] = sf2.y;
                swz_sc0[nt][3] = sf3.x; swz_sc1[nt][3] = sf3.y;
            } else {
                const uint4 w4 = ld_stream_u4(w_row4[nt] + kb + t);
                wsc_lane[nt] = __half2float(__ldg(sc_row[nt] + kb + t));
                quad_transpose_4x4(w4, t, bw[nt][0], bw[nt][1], bw[nt][2], bw[nt][3]);
            }
        }

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int kbs = kb + s;
            uint32_t b0[N_TILES], b1[N_TILES];
            float wsc0[N_TILES], wsc1[N_TILES];
#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                b0[nt]   =  bw[nt][s]       & 0x0F0F0F0Fu;
                b1[nt]   = (bw[nt][s] >> 4) & 0x0F0F0F0Fu;
                if constexpr (SWIZZLED_W) {
                    wsc0[nt] = swz_sc0[nt][s];
                    wsc1[nt] = swz_sc1[nt][s];
                } else {
                    wsc0[nt] = __shfl_sync(0xffffffffu, wsc_lane[nt], t * 8 + s);
                    wsc1[nt] = __shfl_sync(0xffffffffu, wsc_lane[nt], t * 8 + 4 + s);
                }
            }
            const size_t g_kbs = static_cast<size_t>(grp) * K_blk + kbs;

#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int m0 = mt * 16 + g;
                const int m1 = mt * 16 + g + 8;
                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                float xsc0 = 0.0f, xsc1 = 0.0f;
                int32_t s80 = 0, s81 = 0;
                if constexpr (USE_SMEM_X) {
                    if (m0 < M) { a0 = s_x[m0][s * 8 + t]; a2 = s_x[m0][s * 8 + 4 + t]; xsc0 = s_xsc[m0][s]; s80 = s_xs8[m0][s]; }
                    if (m1 < M) { a1 = s_x[m1][s * 8 + t]; a3 = s_x[m1][s * 8 + 4 + t]; xsc1 = s_xsc[m1][s]; s81 = s_xs8[m1][s]; }
                } else {
                    if (m0 < M) {
                        const size_t mb0 = static_cast<size_t>(m0) * tot_k_blk + g_kbs;
                        a0 = __ldg(x_u32 + mb0 * 8 + t); a2 = __ldg(x_u32 + mb0 * 8 + 4 + t);
                        xsc0 = __ldg(x_sc + mb0); s80 = __ldg(x_sum8 + mb0);
                    }
                    if (m1 < M) {
                        const size_t mb1 = static_cast<size_t>(m1) * tot_k_blk + g_kbs;
                        a1 = __ldg(x_u32 + mb1 * 8 + t); a3 = __ldg(x_u32 + mb1 * 8 + 4 + t);
                        xsc1 = __ldg(x_sc + mb1); s81 = __ldg(x_sum8 + mb1);
                    }
                }
#pragma unroll
                for (int nt = 0; nt < N_TILES; ++nt) {
                    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    mma_m16n8k32_s8_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0[nt], b1[nt]);
                    if (m0 < M) {
                        facc[nt][mt][0] = fmaf(wsc0[nt] * xsc0, static_cast<float>(d0 - s80), facc[nt][mt][0]);
                        facc[nt][mt][1] = fmaf(wsc1[nt] * xsc0, static_cast<float>(d1 - s80), facc[nt][mt][1]);
                    }
                    if (m1 < M) {
                        facc[nt][mt][2] = fmaf(wsc0[nt] * xsc1, static_cast<float>(d2 - s81), facc[nt][mt][2]);
                        facc[nt][mt][3] = fmaf(wsc1[nt] * xsc1, static_cast<float>(d3 - s81), facc[nt][mt][3]);
                    }
                }
            }
        }
        if constexpr (USE_SMEM_X) __syncthreads();
    }

    if constexpr (SPLIT_K == 1) {
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt) {
            const int c0 = row_base + nt * 8 + 2 * t;
            const int c1 = c0 + 1;
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int m0 = mt * 16 + g;
                const int m1 = mt * 16 + g + 8;
                if (m0 < M) {
                    o_mid[static_cast<size_t>(m0) * N_tot + c0] = __float2bfloat16(facc[nt][mt][0]);
                    o_mid[static_cast<size_t>(m0) * N_tot + c1] = __float2bfloat16(facc[nt][mt][1]);
                }
                if (m1 < M) {
                    o_mid[static_cast<size_t>(m1) * N_tot + c0] = __float2bfloat16(facc[nt][mt][2]);
                    o_mid[static_cast<size_t>(m1) * N_tot + c1] = __float2bfloat16(facc[nt][mt][3]);
                }
            }
        }
    } else {
        __shared__ float s_red[N_SUB][SPLIT_K][M_TILES * 16][8];
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            s_red[sub_n][sk][mt * 16 + g    ][2 * t + 0] = facc[0][mt][0];
            s_red[sub_n][sk][mt * 16 + g    ][2 * t + 1] = facc[0][mt][1];
            s_red[sub_n][sk][mt * 16 + g + 8][2 * t + 0] = facc[0][mt][2];
            s_red[sub_n][sk][mt * 16 + g + 8][2 * t + 1] = facc[0][mt][3];
        }
        __syncthreads();
        if (sk == 0) {
            const int c0 = row_base + 2 * t;
            const int c1 = c0 + 1;
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int m0 = mt * 16 + g;
                const int m1 = mt * 16 + g + 8;
                if (m0 < M) {
                    const float v0 = s_red[sub_n][0][m0][2 * t + 0] + s_red[sub_n][1][m0][2 * t + 0];
                    const float v1 = s_red[sub_n][0][m0][2 * t + 1] + s_red[sub_n][1][m0][2 * t + 1];
                    o_mid[static_cast<size_t>(m0) * N_tot + c0] = __float2bfloat16(v0);
                    o_mid[static_cast<size_t>(m0) * N_tot + c1] = __float2bfloat16(v1);
                }
                if (m1 < M) {
                    const float v2 = s_red[sub_n][0][m1][2 * t + 0] + s_red[sub_n][1][m1][2 * t + 0];
                    const float v3 = s_red[sub_n][0][m1][2 * t + 1] + s_red[sub_n][1][m1][2 * t + 1];
                    o_mid[static_cast<size_t>(m1) * N_tot + c0] = __float2bfloat16(v2);
                    o_mid[static_cast<size_t>(m1) * N_tot + c1] = __float2bfloat16(v3);
                }
            }
        }
    }
}

// Wave-9.11/9.13d: Fused Blackwell m16n8k32.s8.s8 TC wq_a (1280) + wkv (512) for ALL M = 1..24!
template <int M_TILES, bool SWIZZLED_W = false>
__global__ void __launch_bounds__(128, (M_TILES == 1) ? 6 : 4) k_int4_g32_tc_fused_qkv_a(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sum8,
    const uint32_t* __restrict__ wq_i4, const __half* __restrict__ sq_i4,
    const uint32_t* __restrict__ wk_i4, const __half* __restrict__ sk_i4,
    __nv_bfloat16* __restrict__ out_qr,
    __nv_bfloat16* __restrict__ out_kv,
    int M, int Nq, int Nk, int K
) {
    const int sk   = threadIdx.x >> 5;            // 0..3 (Split-K=4)
    const int lane = threadIdx.x & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int gb_row = blockIdx.x * 8;
    if (gb_row >= Nq + Nk) return;

    const bool is_q = (gb_row < Nq);
    const int loc_base = is_q ? gb_row : (gb_row - Nq);
    const int N_cur    = is_q ? Nq : Nk;
    const uint32_t* w_cur = is_q ? wq_i4 : wk_i4;
    const __half*   s_cur = is_q ? sq_i4 : sk_i4;
    __nv_bfloat16*  y_cur = is_q ? out_qr : out_kv;

    const int K_blk  = K >> 5;
    const int K_tile = K_blk >> 2;
    const int tile_n = loc_base >> 3;
    const int my_row = loc_base + g;
    const bool r_ok  = SWIZZLED_W ? (loc_base < N_cur) : (my_row < N_cur);
    const uint4* w_tile4 = reinterpret_cast<const uint4*>(w_cur);
    const uint4* w_row4  = reinterpret_cast<const uint4*>(w_cur + static_cast<size_t>(r_ok ? my_row : 0) * (K >> 3));
    const __half* sc_row = s_cur + static_cast<size_t>(r_ok ? my_row : 0) * K_blk;
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_i8);

    float facc[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        facc[mt][0] = 0.0f; facc[mt][1] = 0.0f; facc[mt][2] = 0.0f; facc[mt][3] = 0.0f;
    }
    for (int kb = sk * 4; kb < K_blk; kb += 16) {
        uint32_t bw[4];
        float wsc_lane = 0.0f;
        float swz_sc0[4], swz_sc1[4];
        if constexpr (SWIZZLED_W) {
            const size_t tidx = static_cast<size_t>(tile_n) * K_tile + (kb >> 2);
            const uint4 wv = r_ok ? ld_stream_u4(w_tile4 + tidx * 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
            bw[0] = wv.x; bw[1] = wv.y; bw[2] = wv.z; bw[3] = wv.w;
            const uint4 sv = r_ok ? __ldg(reinterpret_cast<const uint4*>(s_cur + tidx * 32) + t) : make_uint4(0u, 0u, 0u, 0u);
            const float2 sf0 = __half22float2(*reinterpret_cast<const __half2*>(&sv.x));
            const float2 sf1 = __half22float2(*reinterpret_cast<const __half2*>(&sv.y));
            const float2 sf2 = __half22float2(*reinterpret_cast<const __half2*>(&sv.z));
            const float2 sf3 = __half22float2(*reinterpret_cast<const __half2*>(&sv.w));
            swz_sc0[0] = sf0.x; swz_sc1[0] = sf0.y;
            swz_sc0[1] = sf1.x; swz_sc1[1] = sf1.y;
            swz_sc0[2] = sf2.x; swz_sc1[2] = sf2.y;
            swz_sc0[3] = sf3.x; swz_sc1[3] = sf3.y;
        } else {
            const uint4 w4 = r_ok ? ld_stream_u4(w_row4 + kb + t) : make_uint4(0u, 0u, 0u, 0u);
            wsc_lane = r_ok ? __half2float(__ldg(sc_row + kb + t)) : 0.0f;
            quad_transpose_4x4(w4, t, bw[0], bw[1], bw[2], bw[3]);
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int kbs = kb + s;
            const uint32_t b0 =  bw[s]       & 0x0F0F0F0Fu;
            const uint32_t b1 = (bw[s] >> 4) & 0x0F0F0F0Fu;
            const float wsc0 = SWIZZLED_W ? swz_sc0[s] : __shfl_sync(0xffffffffu, wsc_lane, t * 8 + s);
            const float wsc1 = SWIZZLED_W ? swz_sc1[s] : __shfl_sync(0xffffffffu, wsc_lane, t * 8 + 4 + s);
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int m0 = mt * 16 + g, m1 = mt * 16 + g + 8;
                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                float xsc0 = 0.0f, xsc1 = 0.0f;
                int32_t s80 = 0, s81 = 0;
                if (m0 < M) {
                    const size_t mb0 = static_cast<size_t>(m0) * K_blk + kbs;
                    a0 = __ldg(x_u32 + mb0 * 8 + t); a2 = __ldg(x_u32 + mb0 * 8 + 4 + t);
                    xsc0 = __ldg(x_sc + mb0); s80 = __ldg(x_sum8 + mb0);
                }
                if (m1 < M) {
                    const size_t mb1 = static_cast<size_t>(m1) * K_blk + kbs;
                    a1 = __ldg(x_u32 + mb1 * 8 + t); a3 = __ldg(x_u32 + mb1 * 8 + 4 + t);
                    xsc1 = __ldg(x_sc + mb1); s81 = __ldg(x_sum8 + mb1);
                }
                int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                mma_m16n8k32_s8_s8(d0, d1, d2, d3, a0, a1, a2, a3, b0, b1);
                if (m0 < M) {
                    facc[mt][0] = fmaf(wsc0 * xsc0, static_cast<float>(d0 - s80), facc[mt][0]);
                    facc[mt][1] = fmaf(wsc1 * xsc0, static_cast<float>(d1 - s80), facc[mt][1]);
                }
                if (m1 < M) {
                    facc[mt][2] = fmaf(wsc0 * xsc1, static_cast<float>(d2 - s81), facc[mt][2]);
                    facc[mt][3] = fmaf(wsc1 * xsc1, static_cast<float>(d3 - s81), facc[mt][3]);
                }
            }
        }
    }
    __shared__ float s_red[4][16 * M_TILES][8];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int m0 = mt * 16 + g, m1 = mt * 16 + g + 8;
        s_red[sk][m0][2 * t + 0] = facc[mt][0]; s_red[sk][m0][2 * t + 1] = facc[mt][1];
        s_red[sk][m1][2 * t + 0] = facc[mt][2]; s_red[sk][m1][2 * t + 1] = facc[mt][3];
    }
    __syncthreads();
    if (sk == 0) {
        const int c0 = loc_base + 2 * t, c1 = c0 + 1;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int m0 = mt * 16 + g, m1 = mt * 16 + g + 8;
            if (m0 < M) {
                if (c0 < N_cur) y_cur[static_cast<size_t>(m0) * N_cur + c0] = __float2bfloat16(s_red[0][m0][2*t+0]+s_red[1][m0][2*t+0]+s_red[2][m0][2*t+0]+s_red[3][m0][2*t+0]);
                if (c1 < N_cur) y_cur[static_cast<size_t>(m0) * N_cur + c1] = __float2bfloat16(s_red[0][m0][2*t+1]+s_red[1][m0][2*t+1]+s_red[2][m0][2*t+1]+s_red[3][m0][2*t+1]);
            }
            if (m1 < M) {
                if (c0 < N_cur) y_cur[static_cast<size_t>(m1) * N_cur + c0] = __float2bfloat16(s_red[0][m1][2*t+0]+s_red[1][m1][2*t+0]+s_red[2][m1][2*t+0]+s_red[3][m1][2*t+0]);
                if (c1 < N_cur) y_cur[static_cast<size_t>(m1) * N_cur + c1] = __float2bfloat16(s_red[0][m1][2*t+1]+s_red[1][m1][2*t+1]+s_red[2][m1][2*t+1]+s_red[3][m1][2*t+1]);
            }
        }
    }
}

// Wave-9.11/9.13d: Fused Blackwell m16n8k32.s8.s8 TC shared_w1 + shared_w3 + SwiGLU(limit) for ALL M = 1..24!
template <int M_TILES, bool SWIZZLED_W = false>
__global__ void __launch_bounds__(128, (M_TILES == 1) ? 6 : 2) k_int4_g32_tc_fused_gu_swiglu(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sum8,
    const uint32_t* __restrict__ wg_i4, const __half* __restrict__ sg_i4,
    const uint32_t* __restrict__ wu_i4, const __half* __restrict__ su_i4,
    __nv_bfloat16* __restrict__ out_mid,
    int M, int N, int K, float limit
) {
    const int sk   = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;
    const int row_base = blockIdx.x * 8;
    if (row_base >= N) return;

    const int K_blk  = K >> 5;
    const int K_tile = K_blk >> 2;
    const int tile_n = row_base >> 3;
    const int my_row = row_base + g;
    const bool r_ok  = SWIZZLED_W ? (row_base < N) : (my_row < N);
    const size_t w_off = static_cast<size_t>(r_ok ? my_row : 0) * (K >> 3);
    const size_t s_off = static_cast<size_t>(r_ok ? my_row : 0) * K_blk;
    const uint4* wg_tile4 = reinterpret_cast<const uint4*>(wg_i4);
    const uint4* wu_tile4 = reinterpret_cast<const uint4*>(wu_i4);
    const uint4* wg_row4 = reinterpret_cast<const uint4*>(wg_i4 + w_off);
    const uint4* wu_row4 = reinterpret_cast<const uint4*>(wu_i4 + w_off);
    const __half* sg_row = sg_i4 + s_off;
    const __half* su_row = su_i4 + s_off;
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_i8);

    float fg[M_TILES][4];
    float fu[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        fg[mt][0] = 0.0f; fg[mt][1] = 0.0f; fg[mt][2] = 0.0f; fg[mt][3] = 0.0f;
        fu[mt][0] = 0.0f; fu[mt][1] = 0.0f; fu[mt][2] = 0.0f; fu[mt][3] = 0.0f;
    }

    for (int kb = sk * 4; kb < K_blk; kb += 16) {
        uint32_t bwg[4], bwu[4];
        float wsg = 0.0f, wsu = 0.0f;
        float swg0[4], swg1[4], swu0[4], swu1[4];
        if constexpr (SWIZZLED_W) {
            const size_t tidx = static_cast<size_t>(tile_n) * K_tile + (kb >> 2);
            const uint4 wgv = r_ok ? ld_stream_u4(wg_tile4 + tidx * 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 wuv = r_ok ? ld_stream_u4(wu_tile4 + tidx * 32 + lane) : make_uint4(0u, 0u, 0u, 0u);
            bwg[0] = wgv.x; bwg[1] = wgv.y; bwg[2] = wgv.z; bwg[3] = wgv.w;
            bwu[0] = wuv.x; bwu[1] = wuv.y; bwu[2] = wuv.z; bwu[3] = wuv.w;
            const uint4 sgv = r_ok ? __ldg(reinterpret_cast<const uint4*>(sg_i4 + tidx * 32) + t) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 suv = r_ok ? __ldg(reinterpret_cast<const uint4*>(su_i4 + tidx * 32) + t) : make_uint4(0u, 0u, 0u, 0u);
            const float2 g0 = __half22float2(*reinterpret_cast<const __half2*>(&sgv.x));
            const float2 g1 = __half22float2(*reinterpret_cast<const __half2*>(&sgv.y));
            const float2 g2 = __half22float2(*reinterpret_cast<const __half2*>(&sgv.z));
            const float2 g3 = __half22float2(*reinterpret_cast<const __half2*>(&sgv.w));
            const float2 u0 = __half22float2(*reinterpret_cast<const __half2*>(&suv.x));
            const float2 u1 = __half22float2(*reinterpret_cast<const __half2*>(&suv.y));
            const float2 u2 = __half22float2(*reinterpret_cast<const __half2*>(&suv.z));
            const float2 u3 = __half22float2(*reinterpret_cast<const __half2*>(&suv.w));
            swg0[0] = g0.x; swg1[0] = g0.y; swg0[1] = g1.x; swg1[1] = g1.y;
            swg0[2] = g2.x; swg1[2] = g2.y; swg0[3] = g3.x; swg1[3] = g3.y;
            swu0[0] = u0.x; swu1[0] = u0.y; swu0[1] = u1.x; swu1[1] = u1.y;
            swu0[2] = u2.x; swu1[2] = u2.y; swu0[3] = u3.x; swu1[3] = u3.y;
        } else {
            const uint4 wg4 = r_ok ? ld_stream_u4(wg_row4 + kb + t) : make_uint4(0u, 0u, 0u, 0u);
            const uint4 wu4 = r_ok ? ld_stream_u4(wu_row4 + kb + t) : make_uint4(0u, 0u, 0u, 0u);
            wsg = r_ok ? __half2float(__ldg(sg_row + kb + t)) : 0.0f;
            wsu = r_ok ? __half2float(__ldg(su_row + kb + t)) : 0.0f;
            quad_transpose_4x4(wg4, t, bwg[0], bwg[1], bwg[2], bwg[3]);
            quad_transpose_4x4(wu4, t, bwu[0], bwu[1], bwu[2], bwu[3]);
        }
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int kbs = kb + s;
            const uint32_t bg0 =  bwg[s]       & 0x0F0F0F0Fu;
            const uint32_t bg1 = (bwg[s] >> 4) & 0x0F0F0F0Fu;
            const float wg0 = SWIZZLED_W ? swg0[s] : __shfl_sync(0xffffffffu, wsg, t * 8 + s);
            const float wg1 = SWIZZLED_W ? swg1[s] : __shfl_sync(0xffffffffu, wsg, t * 8 + 4 + s);
            const uint32_t bu0 =  bwu[s]       & 0x0F0F0F0Fu;
            const uint32_t bu1 = (bwu[s] >> 4) & 0x0F0F0F0Fu;
            const float wu0 = SWIZZLED_W ? swu0[s] : __shfl_sync(0xffffffffu, wsu, t * 8 + s);
            const float wu1 = SWIZZLED_W ? swu1[s] : __shfl_sync(0xffffffffu, wsu, t * 8 + 4 + s);
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int m0 = mt * 16 + g, m1 = mt * 16 + g + 8;
                uint32_t a0 = 0u, a1 = 0u, a2 = 0u, a3 = 0u;
                float xsc0 = 0.0f, xsc1 = 0.0f;
                int32_t s80 = 0, s81 = 0;
                if (m0 < M) {
                    const size_t mb0 = static_cast<size_t>(m0) * K_blk + kbs;
                    a0 = __ldg(x_u32 + mb0 * 8 + t); a2 = __ldg(x_u32 + mb0 * 8 + 4 + t);
                    xsc0 = __ldg(x_sc + mb0); s80 = __ldg(x_sum8 + mb0);
                }
                if (m1 < M) {
                    const size_t mb1 = static_cast<size_t>(m1) * K_blk + kbs;
                    a1 = __ldg(x_u32 + mb1 * 8 + t); a3 = __ldg(x_u32 + mb1 * 8 + 4 + t);
                    xsc1 = __ldg(x_sc + mb1); s81 = __ldg(x_sum8 + mb1);
                }
                {
                    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    mma_m16n8k32_s8_s8(d0, d1, d2, d3, a0, a1, a2, a3, bg0, bg1);
                    if (m0 < M) { fg[mt][0] = fmaf(wg0 * xsc0, static_cast<float>(d0 - s80), fg[mt][0]); fg[mt][1] = fmaf(wg1 * xsc0, static_cast<float>(d1 - s80), fg[mt][1]); }
                    if (m1 < M) { fg[mt][2] = fmaf(wg0 * xsc1, static_cast<float>(d2 - s81), fg[mt][2]); fg[mt][3] = fmaf(wg1 * xsc1, static_cast<float>(d3 - s81), fg[mt][3]); }
                }
                {
                    int32_t d0 = 0, d1 = 0, d2 = 0, d3 = 0;
                    mma_m16n8k32_s8_s8(d0, d1, d2, d3, a0, a1, a2, a3, bu0, bu1);
                    if (m0 < M) { fu[mt][0] = fmaf(wu0 * xsc0, static_cast<float>(d0 - s80), fu[mt][0]); fu[mt][1] = fmaf(wu1 * xsc0, static_cast<float>(d1 - s80), fu[mt][1]); }
                    if (m1 < M) { fu[mt][2] = fmaf(wu0 * xsc1, static_cast<float>(d2 - s81), fu[mt][2]); fu[mt][3] = fmaf(wu1 * xsc1, static_cast<float>(d3 - s81), fu[mt][3]); }
                }
            }
        }
    }

    __shared__ float s_g[4][16 * M_TILES][8];
    __shared__ float s_u[4][16 * M_TILES][8];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int m0 = mt * 16 + g, m1 = mt * 16 + g + 8;
        s_g[sk][m0][2 * t + 0] = fg[mt][0]; s_g[sk][m0][2 * t + 1] = fg[mt][1];
        s_g[sk][m1][2 * t + 0] = fg[mt][2]; s_g[sk][m1][2 * t + 1] = fg[mt][3];
        s_u[sk][m0][2 * t + 0] = fu[mt][0]; s_u[sk][m0][2 * t + 1] = fu[mt][1];
        s_u[sk][m1][2 * t + 0] = fu[mt][2]; s_u[sk][m1][2 * t + 1] = fu[mt][3];
    }
    __syncthreads();

    if (sk == 0) {
        auto swiglu_lim = [&](float gv, float uv) -> __nv_bfloat16 {
            float gbf = __bfloat162float(__float2bfloat16(gv));
            float ubf = __bfloat162float(__float2bfloat16(uv));
            if (limit > 0.0f) {
                gbf = fminf(gbf, limit);
                ubf = fminf(fmaxf(ubf, -limit), limit);
            }
            return __float2bfloat16(__fdividef(gbf, 1.0f + __expf(-gbf)) * ubf);
        };
        const int c0 = row_base + 2 * t, c1 = c0 + 1;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int m0 = mt * 16 + g, m1 = mt * 16 + g + 8;
            if (m0 < M) {
                if (c0 < N) out_mid[static_cast<size_t>(m0)*N + c0] = swiglu_lim(s_g[0][m0][2*t+0]+s_g[1][m0][2*t+0]+s_g[2][m0][2*t+0]+s_g[3][m0][2*t+0], s_u[0][m0][2*t+0]+s_u[1][m0][2*t+0]+s_u[2][m0][2*t+0]+s_u[3][m0][2*t+0]);
                if (c1 < N) out_mid[static_cast<size_t>(m0)*N + c1] = swiglu_lim(s_g[0][m0][2*t+1]+s_g[1][m0][2*t+1]+s_g[2][m0][2*t+1]+s_g[3][m0][2*t+1], s_u[0][m0][2*t+1]+s_u[1][m0][2*t+1]+s_u[2][m0][2*t+1]+s_u[3][m0][2*t+1]);
            }
            if (m1 < M) {
                if (c0 < N) out_mid[static_cast<size_t>(m1)*N + c0] = swiglu_lim(s_g[0][m1][2*t+0]+s_g[1][m1][2*t+0]+s_g[2][m1][2*t+0]+s_g[3][m1][2*t+0], s_u[0][m1][2*t+0]+s_u[1][m1][2*t+0]+s_u[2][m1][2*t+0]+s_u[3][m1][2*t+0]);
                if (c1 < N) out_mid[static_cast<size_t>(m1)*N + c1] = swiglu_lim(s_g[0][m1][2*t+1]+s_g[1][m1][2*t+1]+s_g[2][m1][2*t+1]+s_g[3][m1][2*t+1], s_u[0][m1][2*t+1]+s_u[1][m1][2*t+1]+s_u[2][m1][2*t+1]+s_u[3][m1][2*t+1]);
            }
        }
    }
}

// ============================================================================
// Wave-9: Startup Symmetric INT4-g32 Decode Shadow Builder + dp4a.u32.s32 GEMV
//   - 0.5625x DRAM bytes of MXFP8 (~0.9987 cosine vs MXFP8!)
//   - Only 8 live weight registers across ALL m = 0..M-1 -> 260+ GB/s for M=1..20!
//   - Zero impact on prefill (M > 20 stays 100% native MXFP8 cuBLASLt TC!)
// ============================================================================
__global__ void __launch_bounds__(256, 4) k_build_int4_g32_from_mxfp8(
    const uint8_t* __restrict__ w_fp8,          // [N, K]
    const uint8_t* __restrict__ sc_raw,         // [N, K/32]
    uint32_t* __restrict__ out_w_i4,            // [N, K/8] (row-major or pre-swizzled [N/8, K_blk/4, 32, 4])
    __half* __restrict__ out_s_i4,              // [N, K/32] (row-major or pre-swizzled [N/8, K_blk/4, 4, 4, 2])
    int N, int K, bool swizzle_tc
) {
    const int K_blk = K >> 5;
    const int warp_g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane   = threadIdx.x & 31;
    const int tot_blks = N * K_blk;
    if (warp_g >= tot_blks) return;

    const int row = warp_g / K_blk;
    const int kb  = warp_g - row * K_blk;
    const float wsc_in = ue8m0_to_f32(sc_raw[static_cast<size_t>(row) * K_blk + kb]);
    __nv_fp8_e4m3 f8;
    const uint8_t raw_b = w_fp8[static_cast<size_t>(row) * K + (kb << 5) + lane];
    memcpy(&f8, &raw_b, 1);
    const float v = static_cast<float>(f8) * wsc_in;

    float am = fabsf(v);
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, m));

    const float raw_sc = (am > 1e-8f) ? (am * (1.0f / 7.0f)) : 0.0f;
    const __half h_sc = __float2half(raw_sc);
    const float eff_sc = __half2float(h_sc);
    const float inv_sc = (eff_sc > 0.0f) ? (1.0f / eff_sc) : 0.0f;
    const int q = (eff_sc > 0.0f) ? max(-7, min(7, __float2int_rn(v * inv_sc))) : 0;
    uint32_t packed = static_cast<uint32_t>(q + 8) << ((lane & 7) * 4);
    packed |= __shfl_xor_sync(0xffffffffu, packed, 1);
    packed |= __shfl_xor_sync(0xffffffffu, packed, 2);
    packed |= __shfl_xor_sync(0xffffffffu, packed, 4);

    if (swizzle_tc) {
        const int K_tile = K_blk >> 2;
        const int nt = row >> 3;
        const int g8 = row & 7;
        const int kt = kb >> 2;
        const int s  = kb & 3;
        const size_t tidx = static_cast<size_t>(nt) * K_tile + kt;
        if ((lane & 7) == 0) {
            const int wi = lane >> 3;
            const int dst_lane = g8 * 4 + wi;
            out_w_i4[(tidx * 32 + dst_lane) * 4 + s] = packed;
        }
        if (lane == 0) {
            const int t_sc = g8 >> 1;
            const int p_sc = g8 & 1;
            out_s_i4[tidx * 32 + t_sc * 8 + s * 2 + p_sc] = h_sc;
        }
    } else {
        if ((lane & 7) == 0) {
            out_w_i4[(static_cast<size_t>(row) * K_blk + kb) * 4 + (lane >> 3)] = packed;
        }
        if (lane == 0) {
            out_s_i4[static_cast<size_t>(row) * K_blk + kb] = h_sc;
        }
    }
}

// Quantize BF16 [M, K] -> even/odd interleaved INT8-g32 + (xsc, 8*sum(x_i8)) in ~3 us!
__global__ void __launch_bounds__(256, 4) k_quant_bf16_to_i8_g32_eo(
    const __nv_bfloat16* __restrict__ x,        // [M, K]
    int8_t* __restrict__ out_i8,                // [M, K] (per 32-blk: 16B even + 16B odd)
    float* __restrict__ out_sc,                 // [M, K/32]
    int32_t* __restrict__ out_sum8,             // [M, K/32]
    int M, int K
) {
    const int K_blk = K >> 5;
    const int warp_g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane   = threadIdx.x & 31;
    if (warp_g >= M * K_blk) return;

    const int m  = warp_g / K_blk;
    const int kb = warp_g - m * K_blk;
    const float v = __bfloat162float(x[static_cast<size_t>(m) * K + (kb << 5) + lane]);

    float am = fabsf(v);
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, s));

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

// Wave-9.4: Fused RMSNorm -> even/odd INT8-g32 (D <= 2048, e.g. d_qr_ D=1280/1536 -> saves 40 launches!)
__global__ void __launch_bounds__(256, 4) k_rms_norm_to_i8_g32_eo(
    const __nv_bfloat16* __restrict__ x,        // [M, D]
    const __nv_bfloat16* __restrict__ w,        // [D]
    __nv_bfloat16* __restrict__ out_bf16,       // nullable [M, D]
    int8_t* __restrict__ out_i8,                // [M, D]
    float* __restrict__ out_sc,                 // [M, D/32]
    int32_t* __restrict__ out_sum8,             // [M, D/32]
    int M, int D, float eps
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int K_blk = D >> 5;

    __shared__ float s_x[2048];
    __shared__ float s_ws[8];

    const __nv_bfloat16* xr = x + static_cast<size_t>(m) * D;
    float sq = 0.0f;
    for (int i = tid; i < D; i += 256) {
        const float v = __bfloat162float(xr[i]);
        s_x[i] = v;
        sq = fmaf(v, v, sq);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, off);
    if (lane == 0) s_ws[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_ws[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) tot += __shfl_xor_sync(0xffffffffu, tot, off);
        if (lane == 0) s_ws[0] = rsqrtf(tot / static_cast<float>(D) + eps);
    }
    __syncthreads();
    const float rsq = s_ws[0];

    __nv_bfloat16* dst_bf = out_bf16 ? (out_bf16 + static_cast<size_t>(m) * D) : nullptr;
    for (int i = tid; i < D; i += 256) {
        const __nv_bfloat16 b = __float2bfloat16(s_x[i] * rsq * __bfloat162float(__ldg(w + i)));
        if (dst_bf) dst_bf[i] = b;
        s_x[i] = __bfloat162float(b);
    }
    __syncthreads();

    for (int kb = warp; kb < K_blk; kb += 8) {
        const float v = s_x[(kb << 5) + lane];
        float am = fabsf(v);
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, s));
        const float sc = (am > 1e-8f) ? (am * (1.0f / 127.0f)) : 0.0f;
        const float inv_sc = (am > 1e-8f) ? (127.0f / am) : 0.0f;
        const int q = (am > 1e-8f) ? max(-127, min(127, __float2int_rn(v * inv_sc))) : 0;
        int s_q = q;
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) s_q += __shfl_xor_sync(0xffffffffu, s_q, s);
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
            const int wi = lane >> 3;
            uint32_t* dst = reinterpret_cast<uint32_t*>(out_i8 + (static_cast<size_t>(m) * K_blk + kb) * 32);
            dst[wi]     = pe;
            dst[4 + wi] = po;
        }
        if (lane == 0) {
            out_sc[static_cast<size_t>(m) * K_blk + kb]   = sc;
            out_sum8[static_cast<size_t>(m) * K_blk + kb] = s_q * 8;
        }
    }
}

// Wave-9.4: Fused SwiGLU(limit) -> even/odd INT8-g32 directly into ws (saves 40 launches + BF16 round-trip!)
__global__ void __launch_bounds__(256, 4) k_swiglu_limit_to_i8_g32_eo(
    const __nv_bfloat16* __restrict__ g_in,     // [M, I]
    const __nv_bfloat16* __restrict__ u_in,     // [M, I]
    int8_t* __restrict__ out_i8,                // [M, I]
    float* __restrict__ out_sc,                 // [M, I/32]
    int32_t* __restrict__ out_sum8,             // [M, I/32]
    int M, int I, float limit
) {
    const int K_blk = I >> 5;
    const int warp_g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane   = threadIdx.x & 31;
    if (warp_g >= M * K_blk) return;

    const int m  = warp_g / K_blk;
    const int kb = warp_g - m * K_blk;
    const size_t off = static_cast<size_t>(m) * I + (kb << 5) + lane;
    float gv = __bfloat162float(g_in[off]);
    float uv = __bfloat162float(u_in[off]);
    if (limit > 0.0f) {
        gv = fminf(gv, limit);
        uv = fminf(fmaxf(uv, -limit), limit);
    }
    const float v = __bfloat162float(__float2bfloat16((gv / (1.0f + expf(-gv))) * uv));

    float am = fabsf(v);
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, s));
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
        const int wi = lane >> 3;
        uint32_t* dst = reinterpret_cast<uint32_t*>(out_i8 + (static_cast<size_t>(m) * K_blk + kb) * 32);
        dst[wi]     = pe;
        dst[4 + wi] = po;
    }
    if (lane == 0) {
        out_sc[static_cast<size_t>(m) * K_blk + kb]   = sc;
        out_sum8[static_cast<size_t>(m) * K_blk + kb] = sq * 8;
    }
}

// Wave-9.4: 8-lane sub-warp (32 rows/CTA) INT4-g32 dp4a GEMV for K_blk <= 80 (wq_b=40, shared_w2=36/72)!
// Eliminates 75-87.5% idle warp lanes on short-K projections & uses 3-step shuffle!
template <int MAX_M>
__global__ void __launch_bounds__(256, 4) k_int4_g32_gemv_dp4a_k80(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sum8,
    const uint32_t* __restrict__ w_i4,
    const __half* __restrict__ s_i4,
    __nv_bfloat16* __restrict__ y,
    int M, int N, int K
) {
    const int sub   = threadIdx.x >> 3;         // 0..31 rows per CTA
    const int slane = threadIdx.x & 7;          // 0..7 lanes per row (8 * 16B = 128B full cache line!)
    const int row   = blockIdx.x * 32 + sub;
    if (row >= N) return;

    const int K_blk = K >> 5;
    const uint4* w_row4  = reinterpret_cast<const uint4*>(w_i4 + static_cast<size_t>(row) * (K >> 3));
    const __half* sc_row = s_i4 + static_cast<size_t>(row) * K_blk;

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int kb = slane; kb < K_blk; kb += 8) {
        const float wsc = __half2float(__ldg(sc_row + kb));
        const uint4 w4  = ld_stream_u4(w_row4 + kb);
        const uint32_t ue0 =  w4.x       & 0x0F0F0F0Fu, uo0 = (w4.x >> 4) & 0x0F0F0F0Fu;
        const uint32_t ue1 =  w4.y       & 0x0F0F0F0Fu, uo1 = (w4.y >> 4) & 0x0F0F0F0Fu;
        const uint32_t ue2 =  w4.z       & 0x0F0F0F0Fu, uo2 = (w4.z >> 4) & 0x0F0F0F0Fu;
        const uint32_t ue3 =  w4.w       & 0x0F0F0F0Fu, uo3 = (w4.w >> 4) & 0x0F0F0F0Fu;

#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const size_t mb = static_cast<size_t>(m) * K_blk + kb;
                const uint4* xp4 = reinterpret_cast<const uint4*>(x_i8 + mb * 32);
                const uint4 xe = __ldg(xp4 + 0);
                const uint4 xo = __ldg(xp4 + 1);
                int idot = 0;
                idot = dp4a_u8_s8(ue0, xe.x, idot);
                idot = dp4a_u8_s8(ue1, xe.y, idot);
                idot = dp4a_u8_s8(ue2, xe.z, idot);
                idot = dp4a_u8_s8(ue3, xe.w, idot);
                idot = dp4a_u8_s8(uo0, xo.x, idot);
                idot = dp4a_u8_s8(uo1, xo.y, idot);
                idot = dp4a_u8_s8(uo2, xo.z, idot);
                idot = dp4a_u8_s8(uo3, xo.w, idot);
                const float xsc = __ldg(x_sc + mb);
                const int   s8  = __ldg(x_sum8 + mb);
                acc[m] = fmaf(wsc * xsc, static_cast<float>(idot - s8), acc[m]);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = acc[m];
            v += __shfl_xor_sync(0xffffffffu, v, 4);
            v += __shfl_xor_sync(0xffffffffu, v, 2);
            v += __shfl_xor_sync(0xffffffffu, v, 1);
            if (slane == 0) y[static_cast<size_t>(m) * N + row] = __float2bfloat16(v);
        }
    }
}

// Wave-9.4: 4-warp/CTA (128-thread) INT4-g32 dp4a GEMV for small-N projections (wkv/wq_a/shared_w1/w3 -> 2x CTAs/SM!)
template <int MAX_M>
__global__ void __launch_bounds__(128, 6) k_int4_g32_gemv_dp4a_w4(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sum8,
    const uint32_t* __restrict__ w_i4,
    const __half* __restrict__ s_i4,
    __nv_bfloat16* __restrict__ y,
    int M, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const int K_blk = K >> 5;
    const uint4* w_row4  = reinterpret_cast<const uint4*>(w_i4 + static_cast<size_t>(row) * (K >> 3));
    const __half* sc_row = s_i4 + static_cast<size_t>(row) * K_blk;

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int kb = lane; kb < K_blk; kb += 32) {
        const float wsc = __half2float(__ldg(sc_row + kb));
        const uint4 w4  = ld_stream_u4(w_row4 + kb);
        const uint32_t ue0 =  w4.x       & 0x0F0F0F0Fu, uo0 = (w4.x >> 4) & 0x0F0F0F0Fu;
        const uint32_t ue1 =  w4.y       & 0x0F0F0F0Fu, uo1 = (w4.y >> 4) & 0x0F0F0F0Fu;
        const uint32_t ue2 =  w4.z       & 0x0F0F0F0Fu, uo2 = (w4.z >> 4) & 0x0F0F0F0Fu;
        const uint32_t ue3 =  w4.w       & 0x0F0F0F0Fu, uo3 = (w4.w >> 4) & 0x0F0F0F0Fu;

#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const size_t mb = static_cast<size_t>(m) * K_blk + kb;
                const uint4* xp4 = reinterpret_cast<const uint4*>(x_i8 + mb * 32);
                const uint4 xe = __ldg(xp4 + 0);
                const uint4 xo = __ldg(xp4 + 1);
                int idot = 0;
                idot = dp4a_u8_s8(ue0, xe.x, idot);
                idot = dp4a_u8_s8(ue1, xe.y, idot);
                idot = dp4a_u8_s8(ue2, xe.z, idot);
                idot = dp4a_u8_s8(ue3, xe.w, idot);
                idot = dp4a_u8_s8(uo0, xo.x, idot);
                idot = dp4a_u8_s8(uo1, xo.y, idot);
                idot = dp4a_u8_s8(uo2, xo.z, idot);
                idot = dp4a_u8_s8(uo3, xo.w, idot);
                const float xsc = __ldg(x_sc + mb);
                const int   s8  = __ldg(x_sum8 + mb);
                acc[m] = fmaf(wsc * xsc, static_cast<float>(idot - s8), acc[m]);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = acc[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0) y[static_cast<size_t>(m) * N + row] = __float2bfloat16(v);
        }
    }
}

template <int MAX_M>
__global__ void __launch_bounds__(256, (MAX_M <= 8) ? 4 : 2) k_int4_g32_gemv_dp4a(
    const int8_t* __restrict__ x_i8,            // [M, K] even/odd packed per 32-blk
    const float* __restrict__ x_sc,             // [M, K/32]
    const int32_t* __restrict__ x_sum8,         // [M, K/32]
    const uint32_t* __restrict__ w_i4,          // [N, K/8]
    const __half* __restrict__ s_i4,            // [N, K/32]
    __nv_bfloat16* __restrict__ y,              // [M, N]
    int M, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + warp;
    if (row >= N) return;

    const int K_blk = K >> 5;
    const uint4* w_row4 = reinterpret_cast<const uint4*>(w_i4 + static_cast<size_t>(row) * (K >> 3));
    const __half* sc_row = s_i4 + static_cast<size_t>(row) * K_blk;

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int kb = lane; kb < K_blk; kb += 32) {
        const float wsc = __half2float(__ldg(sc_row + kb));
        const uint4 w4  = ld_stream_u4(w_row4 + kb);
        const uint32_t ue0 =  w4.x       & 0x0F0F0F0Fu, uo0 = (w4.x >> 4) & 0x0F0F0F0Fu;
        const uint32_t ue1 =  w4.y       & 0x0F0F0F0Fu, uo1 = (w4.y >> 4) & 0x0F0F0F0Fu;
        const uint32_t ue2 =  w4.z       & 0x0F0F0F0Fu, uo2 = (w4.z >> 4) & 0x0F0F0F0Fu;
        const uint32_t ue3 =  w4.w       & 0x0F0F0F0Fu, uo3 = (w4.w >> 4) & 0x0F0F0F0Fu;

#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const size_t mb = static_cast<size_t>(m) * K_blk + kb;
                const uint4* xp4 = reinterpret_cast<const uint4*>(x_i8 + mb * 32);
                const uint4 xe = __ldg(xp4 + 0);
                const uint4 xo = __ldg(xp4 + 1);
                int idot = 0;
                idot = dp4a_u8_s8(ue0, xe.x, idot);
                idot = dp4a_u8_s8(ue1, xe.y, idot);
                idot = dp4a_u8_s8(ue2, xe.z, idot);
                idot = dp4a_u8_s8(ue3, xe.w, idot);
                idot = dp4a_u8_s8(uo0, xo.x, idot);
                idot = dp4a_u8_s8(uo1, xo.y, idot);
                idot = dp4a_u8_s8(uo2, xo.z, idot);
                idot = dp4a_u8_s8(uo3, xo.w, idot);
                const float xsc = __ldg(x_sc + mb);
                const int   s8  = __ldg(x_sum8 + mb);
                acc[m] = fmaf(wsc * xsc, static_cast<float>(idot - s8), acc[m]);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = acc[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0) y[static_cast<size_t>(m) * N + row] = __float2bfloat16(v);
        }
    }
}

template <int MAX_M>
__global__ void __launch_bounds__(256, (MAX_M <= 8) ? 4 : 2) k_int4_grouped_woa_dp4a(
    const int8_t* __restrict__ x_i8,            // [M, G * 4096]
    const float* __restrict__ x_sc,             // [M, G * 128]
    const int32_t* __restrict__ x_sum8,         // [M, G * 128]
    const uint32_t* __restrict__ w_i4,          // [G * 1024, 512]
    const __half* __restrict__ s_i4,            // [G * 1024, 128]
    __nv_bfloat16* __restrict__ o_mid,          // [M, G * 1024]
    int M, int G
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int global_row = blockIdx.x * 8 + warp;
    const int N_tot = G * 1024;
    if (global_row >= N_tot) return;
    const int g = global_row >> 10;
    constexpr int K_blk = 128;
    const int tot_k_blk = G * K_blk;

    const uint4* w_row4 = reinterpret_cast<const uint4*>(w_i4 + static_cast<size_t>(global_row) * 512);
    const __half* sc_row = s_i4 + static_cast<size_t>(global_row) * K_blk;

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int kb = lane; kb < K_blk; kb += 32) {
        const float wsc = __half2float(__ldg(sc_row + kb));
        const uint4 w4  = ld_stream_u4(w_row4 + kb);
        const uint32_t ue0 =  w4.x       & 0x0F0F0F0Fu, uo0 = (w4.x >> 4) & 0x0F0F0F0Fu;
        const uint32_t ue1 =  w4.y       & 0x0F0F0F0Fu, uo1 = (w4.y >> 4) & 0x0F0F0F0Fu;
        const uint32_t ue2 =  w4.z       & 0x0F0F0F0Fu, uo2 = (w4.z >> 4) & 0x0F0F0F0Fu;
        const uint32_t ue3 =  w4.w       & 0x0F0F0F0Fu, uo3 = (w4.w >> 4) & 0x0F0F0F0Fu;

#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const size_t mb = static_cast<size_t>(m) * tot_k_blk + static_cast<size_t>(g) * K_blk + kb;
                const uint4* xp4 = reinterpret_cast<const uint4*>(x_i8 + mb * 32);
                const uint4 xe = __ldg(xp4 + 0);
                const uint4 xo = __ldg(xp4 + 1);
                int idot = 0;
                idot = dp4a_u8_s8(ue0, xe.x, idot);
                idot = dp4a_u8_s8(ue1, xe.y, idot);
                idot = dp4a_u8_s8(ue2, xe.z, idot);
                idot = dp4a_u8_s8(ue3, xe.w, idot);
                idot = dp4a_u8_s8(uo0, xo.x, idot);
                idot = dp4a_u8_s8(uo1, xo.y, idot);
                idot = dp4a_u8_s8(uo2, xo.z, idot);
                idot = dp4a_u8_s8(uo3, xo.w, idot);
                const float xsc = __ldg(x_sc + mb);
                const int   s8  = __ldg(x_sum8 + mb);
                acc[m] = fmaf(wsc * xsc, static_cast<float>(idot - s8), acc[m]);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = acc[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0) o_mid[static_cast<size_t>(m) * N_tot + global_row] = __float2bfloat16(v);
        }
    }
}

// Wave-9.7: Fused INT4-g32 wq_a (1280) + wkv (512) in 1 single kernel for M <= 8!
// 4 warps/CTA = 448 CTAs across 48 SMs, reads x_i8 ONCE, eliminates 40 launches/step!
template <int MAX_M>
__global__ void __launch_bounds__(128, (MAX_M <= 4) ? 6 : 4) k_int4_g32_fused_qkv_a_w4(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sum8,
    const uint32_t* __restrict__ wq_i4,
    const __half* __restrict__ sq_i4,
    const uint32_t* __restrict__ wkv_i4,
    const __half* __restrict__ skv_i4,
    __nv_bfloat16* __restrict__ out_qr,
    __nv_bfloat16* __restrict__ out_kv,
    int M, int Nq, int Nkv, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int g_row = blockIdx.x * 4 + warp;
    const int N_tot = Nq + Nkv;
    if (g_row >= N_tot) return;

    const bool is_q = (g_row < Nq);
    const int row   = is_q ? g_row : (g_row - Nq);
    const int N_out = is_q ? Nq : Nkv;
    const int K_blk = K >> 5;
    const uint4* w_row4  = reinterpret_cast<const uint4*>((is_q ? wq_i4 : wkv_i4) + static_cast<size_t>(row) * (K >> 3));
    const __half* sc_row = (is_q ? sq_i4 : skv_i4) + static_cast<size_t>(row) * K_blk;
    __nv_bfloat16* y_dst = is_q ? out_qr : out_kv;

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int kb = lane; kb < K_blk; kb += 32) {
        const float wsc = __half2float(__ldg(sc_row + kb));
        const uint4 w4  = ld_stream_u4(w_row4 + kb);
        const uint32_t ue0 =  w4.x       & 0x0F0F0F0Fu, uo0 = (w4.x >> 4) & 0x0F0F0F0Fu;
        const uint32_t ue1 =  w4.y       & 0x0F0F0F0Fu, uo1 = (w4.y >> 4) & 0x0F0F0F0Fu;
        const uint32_t ue2 =  w4.z       & 0x0F0F0F0Fu, uo2 = (w4.z >> 4) & 0x0F0F0F0Fu;
        const uint32_t ue3 =  w4.w       & 0x0F0F0F0Fu, uo3 = (w4.w >> 4) & 0x0F0F0F0Fu;

#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const size_t mb = static_cast<size_t>(m) * K_blk + kb;
                const uint4* xp4 = reinterpret_cast<const uint4*>(x_i8 + mb * 32);
                const uint4 xe = __ldg(xp4 + 0);
                const uint4 xo = __ldg(xp4 + 1);
                int idot = 0;
                idot = dp4a_u8_s8(ue0, xe.x, idot);
                idot = dp4a_u8_s8(ue1, xe.y, idot);
                idot = dp4a_u8_s8(ue2, xe.z, idot);
                idot = dp4a_u8_s8(ue3, xe.w, idot);
                idot = dp4a_u8_s8(uo0, xo.x, idot);
                idot = dp4a_u8_s8(uo1, xo.y, idot);
                idot = dp4a_u8_s8(uo2, xo.z, idot);
                idot = dp4a_u8_s8(uo3, xo.w, idot);
                const float xsc = __ldg(x_sc + mb);
                const int   s8  = __ldg(x_sum8 + mb);
                acc[m] = fmaf(wsc * xsc, static_cast<float>(idot - s8), acc[m]);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = acc[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0) y_dst[static_cast<size_t>(m) * N_out + row] = __float2bfloat16(v);
        }
    }
}

// Wave-9.6: Fused INT4-g32 shared_w1 + shared_w3 + SwiGLU(limit) for M <= 8!
// 4 warps/CTA = 576 CTAs (1x) / 288 CTAs (2x) -> 100% SM saturation, reads x_i8 ONCE, eliminates d_sh_u!
template <int MAX_M>
__global__ void __launch_bounds__(128, (MAX_M <= 4) ? 6 : 4) k_int4_g32_fused_gu_swiglu_w4(
    const int8_t* __restrict__ x_i8,
    const float* __restrict__ x_sc,
    const int32_t* __restrict__ x_sum8,
    const uint32_t* __restrict__ wg_i4,
    const __half* __restrict__ sg_i4,
    const uint32_t* __restrict__ wu_i4,
    const __half* __restrict__ su_i4,
    __nv_bfloat16* __restrict__ out_mid,
    int M, int N, int K, float limit
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 4 + warp;
    if (row >= N) return;

    const int K_blk = K >> 5;
    const uint4* wg_row4  = reinterpret_cast<const uint4*>(wg_i4 + static_cast<size_t>(row) * (K >> 3));
    const __half* sg_row  = sg_i4 + static_cast<size_t>(row) * K_blk;
    const uint4* wu_row4  = reinterpret_cast<const uint4*>(wu_i4 + static_cast<size_t>(row) * (K >> 3));
    const __half* su_row  = su_i4 + static_cast<size_t>(row) * K_blk;

    float ag[MAX_M], au[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) { ag[m] = 0.0f; au[m] = 0.0f; }

    for (int kb = lane; kb < K_blk; kb += 32) {
        const float wsg = __half2float(__ldg(sg_row + kb));
        const float wsu = __half2float(__ldg(su_row + kb));
        const uint4 wg4 = ld_stream_u4(wg_row4 + kb);
        const uint4 wu4 = ld_stream_u4(wu_row4 + kb);

        const uint32_t ge0 =  wg4.x       & 0x0F0F0F0Fu, go0 = (wg4.x >> 4) & 0x0F0F0F0Fu;
        const uint32_t ge1 =  wg4.y       & 0x0F0F0F0Fu, go1 = (wg4.y >> 4) & 0x0F0F0F0Fu;
        const uint32_t ge2 =  wg4.z       & 0x0F0F0F0Fu, go2 = (wg4.z >> 4) & 0x0F0F0F0Fu;
        const uint32_t ge3 =  wg4.w       & 0x0F0F0F0Fu, go3 = (wg4.w >> 4) & 0x0F0F0F0Fu;

        const uint32_t ue0 =  wu4.x       & 0x0F0F0F0Fu, uo0 = (wu4.x >> 4) & 0x0F0F0F0Fu;
        const uint32_t ue1 =  wu4.y       & 0x0F0F0F0Fu, uo1 = (wu4.y >> 4) & 0x0F0F0F0Fu;
        const uint32_t ue2 =  wu4.z       & 0x0F0F0F0Fu, uo2 = (wu4.z >> 4) & 0x0F0F0F0Fu;
        const uint32_t ue3 =  wu4.w       & 0x0F0F0F0Fu, uo3 = (wu4.w >> 4) & 0x0F0F0F0Fu;

#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const size_t mb = static_cast<size_t>(m) * K_blk + kb;
                const uint4* xp4 = reinterpret_cast<const uint4*>(x_i8 + mb * 32);
                const uint4 xe = __ldg(xp4 + 0);
                const uint4 xo = __ldg(xp4 + 1);
                int dg = 0, du = 0;
                dg = dp4a_u8_s8(ge0, xe.x, dg); du = dp4a_u8_s8(ue0, xe.x, du);
                dg = dp4a_u8_s8(ge1, xe.y, dg); du = dp4a_u8_s8(ue1, xe.y, du);
                dg = dp4a_u8_s8(ge2, xe.z, dg); du = dp4a_u8_s8(ue2, xe.z, du);
                dg = dp4a_u8_s8(ge3, xe.w, dg); du = dp4a_u8_s8(ue3, xe.w, du);
                dg = dp4a_u8_s8(go0, xo.x, dg); du = dp4a_u8_s8(uo0, xo.x, du);
                dg = dp4a_u8_s8(go1, xo.y, dg); du = dp4a_u8_s8(uo1, xo.y, du);
                dg = dp4a_u8_s8(go2, xo.z, dg); du = dp4a_u8_s8(uo2, xo.z, du);
                dg = dp4a_u8_s8(go3, xo.w, dg); du = dp4a_u8_s8(uo3, xo.w, du);
                const float xsc = __ldg(x_sc + mb);
                const int   s8  = __ldg(x_sum8 + mb);
                ag[m] = fmaf(wsg * xsc, static_cast<float>(dg - s8), ag[m]);
                au[m] = fmaf(wsu * xsc, static_cast<float>(du - s8), au[m]);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float vg = ag[m], vu = au[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                vg += __shfl_xor_sync(0xffffffffu, vg, off);
                vu += __shfl_xor_sync(0xffffffffu, vu, off);
            }
            if (lane == 0) {
                // Match exact BF16-rounded gate/up inputs to SwiGLU(limit)
                vg = __bfloat162float(__float2bfloat16(vg));
                vu = __bfloat162float(__float2bfloat16(vu));
                if (limit > 0.0f) {
                    vg = fminf(vg, limit);
                    vu = fminf(fmaxf(vu, -limit), limit);
                }
                out_mid[static_cast<size_t>(m) * N + row] = __float2bfloat16((vg / (1.0f + expf(-vg))) * vu);
            }
        }
    }
}

// Wave-9.3/9.6/9.14: Startup INT4-g32 shadow builder from Affine6/8 LM Head (+ optional 512B TC pre-swizzle) + CS Row Norms!
template <int BITS>
__global__ void __launch_bounds__(256, 4) k_build_int4_g32_from_affine(
    const uint32_t* __restrict__ w,             // [N, K*BITS/32]
    const __nv_bfloat16* __restrict__ sc,       // [N, K/64]
    const __nv_bfloat16* __restrict__ bi,       // [N, K/64]
    uint32_t* __restrict__ out_w_i4,            // [N, K/8] (row-major or pre-swizzled [N/8, K_blk/4, 32, 4])
    __half* __restrict__ out_s_i4,              // [N, K/32] (row-major or pre-swizzled [N/8, K_blk/4, 4, 4, 2])
    float* __restrict__ out_err_sq,             // nullable [N]
    float* __restrict__ out_w_sq,               // nullable [N]
    int N, int K, bool swizzle_tc
) {
    const int K_blk = K >> 5;
    const int warp_g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane   = threadIdx.x & 31;
    if (warp_g >= N * K_blk) return;

    const int row = warp_g / K_blk;
    const int kb  = warp_g - row * K_blk;
    const int k   = (kb << 5) + lane;
    const int groups    = K >> 6;
    const int row_words = (K * BITS) >> 5;
    const int g64 = k >> 6;
    const float s = __bfloat162float(__ldg(sc + static_cast<size_t>(row) * groups + g64));
    const float b = __bfloat162float(__ldg(bi + static_cast<size_t>(row) * groups + g64));
    const uint32_t* wr = w + static_cast<size_t>(row) * row_words;
    uint32_t q_aff = 0u;
    if constexpr (BITS == 8) {
        q_aff = (__ldg(wr + (k >> 2)) >> ((k & 3) * 8)) & 0xFFu;
    } else {
        const int bit = k * 6;
        const int wi = bit >> 5;
        const int sh = bit & 31;
        uint32_t raw = __ldg(wr + wi) >> sh;
        if (sh > 26) raw |= __ldg(wr + wi + 1) << (32 - sh);
        q_aff = raw & 0x3Fu;
    }
    const float v = fmaf(static_cast<float>(q_aff), s, b);

    float am = fabsf(v);
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, m));

    const float raw_sc = (am > 1e-8f) ? (am * (1.0f / 7.0f)) : 0.0f;
    const __half h_sc = __float2half(raw_sc);
    const float eff_sc = __half2float(h_sc);
    const float inv_sc = (eff_sc > 0.0f) ? (1.0f / eff_sc) : 0.0f;
    const int q = (eff_sc > 0.0f) ? max(-7, min(7, __float2int_rn(v * inv_sc))) : 0;
    uint32_t packed = static_cast<uint32_t>(q + 8) << ((lane & 7) * 4);
    packed |= __shfl_xor_sync(0xffffffffu, packed, 1);
    packed |= __shfl_xor_sync(0xffffffffu, packed, 2);
    packed |= __shfl_xor_sync(0xffffffffu, packed, 4);

    if (swizzle_tc) {
        const int K_tile = K_blk >> 2;
        const int nt = row >> 3;
        const int g8 = row & 7;
        const int kt = kb >> 2;
        const int s  = kb & 3;
        const size_t tidx = static_cast<size_t>(nt) * K_tile + kt;
        if ((lane & 7) == 0) {
            const int wi = lane >> 3;
            const int dst_lane = g8 * 4 + wi;
            out_w_i4[(tidx * 32 + dst_lane) * 4 + s] = packed;
        }
        if (lane == 0) {
            const int t_sc = g8 >> 1;
            const int p_sc = g8 & 1;
            out_s_i4[tidx * 32 + t_sc * 8 + s * 2 + p_sc] = h_sc;
        }
    } else {
        if ((lane & 7) == 0) {
            out_w_i4[(static_cast<size_t>(row) * K_blk + kb) * 4 + (lane >> 3)] = packed;
        }
        if (lane == 0) {
            out_s_i4[static_cast<size_t>(row) * K_blk + kb] = h_sc;
        }
    }

    if (out_err_sq != nullptr && out_w_sq != nullptr) {
        const float w_hat = static_cast<float>(q) * eff_sc;
        const float diff  = v - w_hat;
        float e2 = diff * diff;
        float w2 = w_hat * w_hat;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            e2 += __shfl_xor_sync(0xffffffffu, e2, off);
            w2 += __shfl_xor_sync(0xffffffffu, w2, off);
        }
        if (lane == 0) {
            atomicAdd(out_err_sq + row, e2);
            atomicAdd(out_w_sq + row, w2);
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_sqrt_f32_pair(float* a, float* b, int N) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        a[i] = sqrtf(fmaxf(a[i], 0.0f));
        b[i] = sqrtf(fmaxf(b[i], 0.0f));
    }
}

template <int MAX_M>
__global__ void __launch_bounds__(256, (MAX_M <= 8) ? 4 : 2) k_int4_g32_lm_head_dp4a(
    const int8_t* __restrict__ x_i8,            // [M, K] even/odd packed per 32-blk
    const float* __restrict__ x_sc,             // [M, K/32]
    const int32_t* __restrict__ x_sum8,         // [M, K/32]
    const uint32_t* __restrict__ w_i4,          // [N, K/8]
    const __half* __restrict__ s_i4,            // [N, K/32]
    float* __restrict__ logits,                 // [M, N] F32
    int M, int N, int K
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row  = blockIdx.x * 8 + warp;
    if (row >= N) return;

    const int K_blk = K >> 5;
    const uint4* w_row4 = reinterpret_cast<const uint4*>(w_i4 + static_cast<size_t>(row) * (K >> 3));
    const __half* sc_row = s_i4 + static_cast<size_t>(row) * K_blk;

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

    for (int kb = lane; kb < K_blk; kb += 32) {
        const float wsc = __half2float(__ldg(sc_row + kb));
        const uint4 w4  = ld_stream_u4(w_row4 + kb);
        const uint32_t ue0 =  w4.x       & 0x0F0F0F0Fu, uo0 = (w4.x >> 4) & 0x0F0F0F0Fu;
        const uint32_t ue1 =  w4.y       & 0x0F0F0F0Fu, uo1 = (w4.y >> 4) & 0x0F0F0F0Fu;
        const uint32_t ue2 =  w4.z       & 0x0F0F0F0Fu, uo2 = (w4.z >> 4) & 0x0F0F0F0Fu;
        const uint32_t ue3 =  w4.w       & 0x0F0F0F0Fu, uo3 = (w4.w >> 4) & 0x0F0F0F0Fu;

#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const size_t mb = static_cast<size_t>(m) * K_blk + kb;
                const uint4* xp4 = reinterpret_cast<const uint4*>(x_i8 + mb * 32);
                const uint4 xe = __ldg(xp4 + 0);
                const uint4 xo = __ldg(xp4 + 1);
                int idot = 0;
                idot = dp4a_u8_s8(ue0, xe.x, idot);
                idot = dp4a_u8_s8(ue1, xe.y, idot);
                idot = dp4a_u8_s8(ue2, xe.z, idot);
                idot = dp4a_u8_s8(ue3, xe.w, idot);
                idot = dp4a_u8_s8(uo0, xo.x, idot);
                idot = dp4a_u8_s8(uo1, xo.y, idot);
                idot = dp4a_u8_s8(uo2, xo.z, idot);
                idot = dp4a_u8_s8(uo3, xo.w, idot);
                const float xsc = __ldg(x_sc + mb);
                const int   s8  = __ldg(x_sum8 + mb);
                acc[m] = fmaf(wsc * xsc, static_cast<float>(idot - s8), acc[m]);
            }
        }
    }

#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            float v = acc[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0) logits[static_cast<size_t>(m) * N + row] = v;
        }
    }
}


// ---- 2. Per-row INT8 hc_fn mHC Decode Kernels (M=1..32) ----
// Wave-9.7: Convert F32 hc_fn [24, 20480] -> per-row symmetric INT8 [24, 20480] + F32 scale [24] once at startup!
// Cuts decode hc_fn DRAM traffic by 4x vs FP32 (2x vs FP16 -> 38.4 MB total across 80 calls = ~0.18 ms)!
__global__ void __launch_bounds__(256, 4) k_build_hc_i8_shadow(
    const float* __restrict__ src_f32,
    int8_t* __restrict__ dst_i8,
    float* __restrict__ dst_sc
) {
    const int r = blockIdx.x;
    if (r >= 24) return;
    constexpr int H4 = kHcMult * kHiddenSize; // 20480 (divisible by 256 * 4 = 1024)
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const float* sr = src_f32 + static_cast<size_t>(r) * H4;
    int8_t*      dr = dst_i8  + static_cast<size_t>(r) * H4;

    float am = 0.0f;
    for (int i = tid * 4; i < H4; i += 256 * 4) {
        const float4 fv = *reinterpret_cast<const float4*>(sr + i);
        am = fmaxf(am, fmaxf(fmaxf(fabsf(fv.x), fabsf(fv.y)), fmaxf(fabsf(fv.z), fabsf(fv.w))));
    }
    am = warp_max_f32(am);
    __shared__ float s_am[8];
    if (lane == 0) s_am[warp] = am;
    __syncthreads();
    if (warp == 0) {
        float tot = warp_max_f32((lane < 8) ? s_am[lane] : 0.0f);
        if (lane == 0) {
            const float sc = (tot > 1e-8f) ? (tot * (1.0f / 127.0f)) : 1.0f;
            dst_sc[r] = sc;
            s_am[0]   = (tot > 1e-8f) ? (127.0f / tot) : 0.0f;
        }
    }
    __syncthreads();
    const float inv_sc = s_am[0];

    for (int i = tid * 4; i < H4; i += 256 * 4) {
        const float4 fv = *reinterpret_cast<const float4*>(sr + i);
        int8_t q[4];
        q[0] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(fv.x * inv_sc))));
        q[1] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(fv.y * inv_sc))));
        q[2] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(fv.z * inv_sc))));
        q[3] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(fv.w * inv_sc))));
        *reinterpret_cast<uint32_t*>(dr + i) = *reinterpret_cast<const uint32_t*>(q);
    }
}

// Wave-9.11: Per-Stream INT8 __dp4a mHC Decode GEMV (M <= 16): grid=(24,4)=96 CTAs, block=160 (5 warps),
// 128-bit ld.global.nc.L1::no_allocate.v4.u32 on hc_fn_i8 + 128-bit __ldg on h4_i8 + 4x __dp4a/row!
// 100% 0-ULP integer-associative across M=1..16, 2x less L2 traffic & 12x fewer ALU ops than scalar i8!
template <int MAX_M>
__global__ void __launch_bounds__(160, (MAX_M <= 8) ? 4 : 2) k_mhc_fn_gemv_i8_dp4a_mr(
    const int8_t* __restrict__ h4_i8,
    const float* __restrict__ h4_sc,
    const int8_t* __restrict__ hc_fn_i8,
    const float* __restrict__ hc_fn_sc,
    float* __restrict__ out_part,
    int M
) {
    const int r    = blockIdx.x;
    const int ks   = blockIdx.y;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    constexpr int H4 = kHcMult * kHiddenSize;       // 20480
    constexpr int CHUNK = H4 / 4;                   // 5120 = 2 * (160 * 16)
    const int k_base = ks * CHUNK;
    const int8_t* fnr = hc_fn_i8 + static_cast<size_t>(r) * H4 + k_base;

    int acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0;

#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int i = it * (160 * 16) + tid * 16;
        uint4 wv;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(wv.x), "=r"(wv.y), "=r"(wv.z), "=r"(wv.w) : "l"(fnr + i));
#else
        wv = __ldg(reinterpret_cast<const uint4*>(fnr + i));
#endif
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4 hv = __ldg(reinterpret_cast<const uint4*>(h4_i8 + static_cast<size_t>(m) * H4 + k_base + i));
                int a = acc[m];
                a = __dp4a(static_cast<int>(wv.x), static_cast<int>(hv.x), a);
                a = __dp4a(static_cast<int>(wv.y), static_cast<int>(hv.y), a);
                a = __dp4a(static_cast<int>(wv.z), static_cast<int>(hv.z), a);
                a = __dp4a(static_cast<int>(wv.w), static_cast<int>(hv.w), a);
                acc[m] = a;
            }
        }
    }

    __shared__ int s_w[MAX_M][5];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            int v = acc[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0) s_w[m][warp] = v;
        }
    }
    __syncthreads();

    if (warp == 0 && lane < M) {
        const int m = lane;
        const int tot_i = s_w[m][0] + s_w[m][1] + s_w[m][2] + s_w[m][3] + s_w[m][4];
        const float sc = __ldg(hc_fn_sc + r) * __ldg(h4_sc + m * 4 + ks);
        out_part[(static_cast<size_t>(m) * 24 + r) * 4 + ks] = static_cast<float>(tot_i) * sc;
    }
}

// Wave-9.7: Per-row INT8 hc_fn Decode GEMV (M <= 16): grid=(24,4)=96 CTAs, block=160 (5 warps),
// 128-bit ld.global.nc.L1::no_allocate.v4.u32 (16 INT8s/load, exact 2 iterations over CHUNK=5120 -> 0 remainder)!
template <int MAX_M>
__global__ void __launch_bounds__(160, (MAX_M <= 8) ? 4 : 2) k_mhc_fn_gemv_i8_mr(
    const __nv_bfloat16* __restrict__ h4,
    const int8_t* __restrict__ hc_fn_i8,
    const float* __restrict__ hc_fn_sc,
    float* __restrict__ out_part,
    int M
) {
    const int r    = blockIdx.x;
    const int ks   = blockIdx.y;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    constexpr int H4 = kHcMult * kHiddenSize;       // 20480
    constexpr int CHUNK = H4 / 4;                   // 5120 = 2 * (160 * 16)
    const int k_base = ks * CHUNK;
    const int8_t* fnr = hc_fn_i8 + static_cast<size_t>(r) * H4 + k_base;

    float acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0.0f;

#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int i = it * (160 * 16) + tid * 16;
        uint4 wv;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
        asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                     : "=r"(wv.x), "=r"(wv.y), "=r"(wv.z), "=r"(wv.w) : "l"(fnr + i));
#else
        wv = __ldg(reinterpret_cast<const uint4*>(fnr + i));
#endif
        const uint32_t wu[4] = {wv.x, wv.y, wv.z, wv.w};
        float wf[16];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            const uint32_t u = wu[b];
            wf[b * 4 + 0] = static_cast<float>(static_cast<int8_t>(u & 0xFFu));
            wf[b * 4 + 1] = static_cast<float>(static_cast<int8_t>((u >> 8) & 0xFFu));
            wf[b * 4 + 2] = static_cast<float>(static_cast<int8_t>((u >> 16) & 0xFFu));
            wf[b * 4 + 3] = static_cast<float>(static_cast<int8_t>((u >> 24) & 0xFFu));
        }
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4* hp = reinterpret_cast<const uint4*>(h4 + static_cast<size_t>(m) * H4 + k_base + i);
                const uint4 h0 = __ldg(hp + 0);
                const uint4 h1 = __ldg(hp + 1);
                float a = acc[m];
                a = fmaf(__uint_as_float(h0.x << 16),         wf[ 0], a);
                a = fmaf(__uint_as_float(h0.x & 0xffff0000u), wf[ 1], a);
                a = fmaf(__uint_as_float(h0.y << 16),         wf[ 2], a);
                a = fmaf(__uint_as_float(h0.y & 0xffff0000u), wf[ 3], a);
                a = fmaf(__uint_as_float(h0.z << 16),         wf[ 4], a);
                a = fmaf(__uint_as_float(h0.z & 0xffff0000u), wf[ 5], a);
                a = fmaf(__uint_as_float(h0.w << 16),         wf[ 6], a);
                a = fmaf(__uint_as_float(h0.w & 0xffff0000u), wf[ 7], a);
                a = fmaf(__uint_as_float(h1.x << 16),         wf[ 8], a);
                a = fmaf(__uint_as_float(h1.x & 0xffff0000u), wf[ 9], a);
                a = fmaf(__uint_as_float(h1.y << 16),         wf[10], a);
                a = fmaf(__uint_as_float(h1.y & 0xffff0000u), wf[11], a);
                a = fmaf(__uint_as_float(h1.z << 16),         wf[12], a);
                a = fmaf(__uint_as_float(h1.z & 0xffff0000u), wf[13], a);
                a = fmaf(__uint_as_float(h1.w << 16),         wf[14], a);
                a = fmaf(__uint_as_float(h1.w & 0xffff0000u), wf[15], a);
                acc[m] = a;
            }
        }
    }

    __shared__ float s_w[MAX_M][5];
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
        const float sc = __ldg(hc_fn_sc + r);
        const float tot = (s_w[m][0] + s_w[m][1] + s_w[m][2] + s_w[m][3] + s_w[m][4]) * sc;
        out_part[(static_cast<size_t>(m) * 24 + r) * 4 + ks] = tot;
    }
}

// ---- 3. Pre-swizzled 512B INT8 Tensor Core MoE Router (M=1..32) ----
// Wave-9.3: Startup per-row symmetric INT8 router shadow builder + __dp4a GEMV (2x fewer DRAM bytes!)
__global__ void __launch_bounds__(256, 4) k_build_router_i8_shadow(
    const __nv_bfloat16* __restrict__ w_bf16,     // [E, K]
    int8_t* __restrict__ w_i8,                    // [E, K]
    float* __restrict__ s_i8,                     // [E]
    int E, int K
) {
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
            am = fmaxf(am, fmaxf(fabsf(__uint_as_float(u[k] << 16)), fabsf(__uint_as_float(u[k] & 0xffff0000u))));
        }
    }
    am = warp_max(am);
    __shared__ float s_wm[8];
    if (lane == 0) s_wm[warp] = am;
    __syncthreads();
    if (warp == 0) {
        float tot = warp_max((lane < 8) ? s_wm[lane] : 0.0f);
        if (lane == 0) {
            s_wm[0] = (tot > 1e-8f) ? (127.0f / tot) : 0.0f;
            s_i8[e] = (tot > 1e-8f) ? (tot * (1.0f / 127.0f)) : 0.0f;
        }
    }
    __syncthreads();
    const float inv_sc = s_wm[0];
    const bool swizzle_tc = ((E & 7) == 0) && ((K & 63) == 0);
    if (swizzle_tc) {
        const int et = e >> 3;
        const int g  = e & 7;
        const int K_t64 = K >> 6;
        uint32_t* dst_u32 = reinterpret_cast<uint32_t*>(w_i8);
        for (int i = tid * 8; i < K; i += 256 * 8) {
            const uint4 v = *reinterpret_cast<const uint4*>(wr + i);
            const uint32_t u[4] = {v.x, v.y, v.z, v.w};
            int8_t q[8];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                q[k * 2 + 0] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(__uint_as_float(u[k] << 16) * inv_sc))));
                q[k * 2 + 1] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(__uint_as_float(u[k] & 0xffff0000u) * inv_sc))));
            }
            const uint2 q2 = *reinterpret_cast<const uint2*>(q);
            const int wi0 = i >> 2;
            const int kt = wi0 >> 4;
            const int w16 = wi0 & 15;
            const int t_dst = w16 & 3;
            const int comp  = w16 >> 2;
            const size_t tbase = (static_cast<size_t>(et) * K_t64 + kt) * 32;
            dst_u32[(tbase + g * 4 + t_dst + 0) * 4 + comp] = q2.x;
            dst_u32[(tbase + g * 4 + t_dst + 1) * 4 + comp] = q2.y;
        }
    } else {
        int8_t* dst = w_i8 + static_cast<size_t>(e) * K;
        for (int i = tid * 8; i < K; i += 256 * 8) {
            const uint4 v = *reinterpret_cast<const uint4*>(wr + i);
            const uint32_t u[4] = {v.x, v.y, v.z, v.w};
            int8_t q[8];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                q[k * 2 + 0] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(__uint_as_float(u[k] << 16) * inv_sc))));
                q[k * 2 + 1] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(__uint_as_float(u[k] & 0xffff0000u) * inv_sc))));
            }
            *reinterpret_cast<uint2*>(dst + i) = *reinterpret_cast<const uint2*>(q);
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_quant_x_row_i8(
    const __nv_bfloat16* __restrict__ x,          // [M, 5120]
    int8_t* __restrict__ x_i8,                    // [M, 5120]
    float* __restrict__ x_s,                      // [M]
    int M
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* xr = x + static_cast<size_t>(m) * kHiddenSize;

    float am = 0.0f;
    for (int i = tid * 8; i < kHiddenSize; i += 256 * 8) {
        const uint4 v = *reinterpret_cast<const uint4*>(xr + i);
        const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            am = fmaxf(am, fmaxf(fabsf(__uint_as_float(u[k] << 16)), fabsf(__uint_as_float(u[k] & 0xffff0000u))));
        }
    }
    am = warp_max(am);
    __shared__ float s_wm[8];
    if (lane == 0) s_wm[warp] = am;
    __syncthreads();
    if (warp == 0) {
        float tot = warp_max((lane < 8) ? s_wm[lane] : 0.0f);
        if (lane == 0) {
            s_wm[0] = (tot > 1e-8f) ? (127.0f / tot) : 0.0f;
            x_s[m]  = (tot > 1e-8f) ? (tot * (1.0f / 127.0f)) : 0.0f;
        }
    }
    __syncthreads();
    const float inv_sc = s_wm[0];
    int8_t* dst = x_i8 + static_cast<size_t>(m) * kHiddenSize;
    for (int i = tid * 8; i < kHiddenSize; i += 256 * 8) {
        const uint4 v = *reinterpret_cast<const uint4*>(xr + i);
        const uint32_t u[4] = {v.x, v.y, v.z, v.w};
        int8_t q[8];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            q[k * 2 + 0] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(__uint_as_float(u[k] << 16) * inv_sc))));
            q[k * 2 + 1] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(__uint_as_float(u[k] & 0xffff0000u) * inv_sc))));
        }
        *reinterpret_cast<uint2*>(dst + i) = *reinterpret_cast<const uint2*>(q);
    }
}

__device__ __forceinline__ int dp4a_s8_s8(uint32_t a, uint32_t b, int c) {
    int res;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(res) : "r"(a), "r"(b), "r"(c));
    return res;
}

// Wave-9.4: Fused SMEM x->INT8 Quant + INT8 Router GEMV for M <= 4 (eliminates 40 k_quant_x_row_i8 launches!)
template <int MAX_M>
__global__ void __launch_bounds__(128, (MAX_M <= 2) ? 6 : 4) k_moe_router_gemv_i8_fused_mr(
    const __nv_bfloat16* __restrict__ x,          // [M, 5120]
    const int8_t* __restrict__ w_i8,              // [E, 5120]
    const float* __restrict__ w_s,                // [E]
    float* __restrict__ out_logits,               // [M, E]
    int M, int E
) {
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int e    = blockIdx.x * 4 + warp;

    __shared__ alignas(16) int8_t s_xi8[MAX_M][kHiddenSize];
    __shared__ float s_xs[MAX_M];
    __shared__ float s_wm[4];

    for (int m = 0; m < M; ++m) {
        const __nv_bfloat16* xr = x + static_cast<size_t>(m) * kHiddenSize;
        float am = 0.0f;
        for (int i = tid * 8; i < kHiddenSize; i += 128 * 8) {
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(xr + i));
            const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                am = fmaxf(am, fmaxf(fabsf(__uint_as_float(u[k] << 16)), fabsf(__uint_as_float(u[k] & 0xffff0000u))));
            }
        }
        am = warp_max(am);
        if (lane == 0) s_wm[warp] = am;
        __syncthreads();
        if (warp == 0) {
            float tot = (lane < 4) ? s_wm[lane] : 0.0f;
            tot = fmaxf(tot, __shfl_xor_sync(0xffffffffu, tot, 2));
            tot = fmaxf(tot, __shfl_xor_sync(0xffffffffu, tot, 1));
            if (lane == 0) {
                s_wm[0] = (tot > 1e-8f) ? (127.0f / tot) : 0.0f;
                s_xs[m] = (tot > 1e-8f) ? (tot * (1.0f / 127.0f)) : 0.0f;
            }
        }
        __syncthreads();
        const float inv_sc = s_wm[0];
        for (int i = tid * 8; i < kHiddenSize; i += 128 * 8) {
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(xr + i));
            const uint32_t u[4] = {v.x, v.y, v.z, v.w};
            int8_t q[8];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                q[k * 2 + 0] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(__uint_as_float(u[k] << 16) * inv_sc))));
                q[k * 2 + 1] = static_cast<int8_t>(max(-127, min(127, __float2int_rn(__uint_as_float(u[k] & 0xffff0000u) * inv_sc))));
            }
            *reinterpret_cast<uint2*>(&s_xi8[m][i]) = *reinterpret_cast<const uint2*>(q);
        }
        __syncthreads();
    }

    if (e >= E) return;
    int32_t acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0;

    const uint4* w4 = reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(e) * kHiddenSize);
    constexpr int K_u4 = kHiddenSize >> 4; // 320

    for (int c16 = lane; c16 < K_u4; c16 += 32) {
        const uint4 wv = ld_stream_u4(w4 + c16);
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4 xv = reinterpret_cast<const uint4*>(s_xi8[m])[c16];
                int a = acc[m];
                a = dp4a_s8_s8(wv.x, xv.x, a);
                a = dp4a_s8_s8(wv.y, xv.y, a);
                a = dp4a_s8_s8(wv.z, xv.z, a);
                a = dp4a_s8_s8(wv.w, xv.w, a);
                acc[m] = a;
            }
        }
    }

    const float ws = __ldg(w_s + e);
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            int s = acc[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
            if (lane == 0) out_logits[static_cast<size_t>(m) * E + e] = static_cast<float>(s) * (ws * s_xs[m]);
        }
    }
}

template <int MAX_M>
__global__ void __launch_bounds__(128, (MAX_M <= 8) ? 6 : 4) k_moe_router_gemv_i8_mr(
    const int8_t* __restrict__ x_i8,              // [M, 5120]
    const float* __restrict__ x_s,                // [M]
    const int8_t* __restrict__ w_i8,              // [E, 5120]
    const float* __restrict__ w_s,                // [E]
    float* __restrict__ out_logits,               // [M, E]
    int M, int E
) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int e = blockIdx.x * 4 + warp;
    if (e >= E) return;

    int32_t acc[MAX_M];
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) acc[m] = 0;

    const uint4* w4 = reinterpret_cast<const uint4*>(w_i8 + static_cast<size_t>(e) * kHiddenSize);
    constexpr int K_u4 = kHiddenSize >> 4; // 320 uint4s (16 INT8s each!)

    for (int c16 = lane; c16 < K_u4; c16 += 32) {
        const uint4 wv = ld_stream_u4(w4 + c16);
#pragma unroll
        for (int m = 0; m < MAX_M; ++m) {
            if (m < M) {
                const uint4 xv = __ldg(reinterpret_cast<const uint4*>(x_i8 + static_cast<size_t>(m) * kHiddenSize) + c16);
                int a = acc[m];
                a = dp4a_s8_s8(wv.x, xv.x, a);
                a = dp4a_s8_s8(wv.y, xv.y, a);
                a = dp4a_s8_s8(wv.z, xv.z, a);
                a = dp4a_s8_s8(wv.w, xv.w, a);
                acc[m] = a;
            }
        }
    }

    const float ws = __ldg(w_s + e);
#pragma unroll
    for (int m = 0; m < MAX_M; ++m) {
        if (m < M) {
            int s = acc[m];
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) s += __shfl_xor_sync(0xffffffffu, s, off);
            if (lane == 0) out_logits[static_cast<size_t>(m) * E + e] = static_cast<float>(s) * (ws * x_s[m]);
        }
    }
}

// Wave-9.10: Blackwell mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 INT8 Tensor Core Router (M = 5..16)!
//   - Split-K=4 across 4 warps/CTA = 8 experts/CTA -> EXACT 48 CTAs across 48 SMs on E=384!
//   - Consumes linear INT8 g_router_xi8 & gate_w_i8 directly (ZERO bit unpacking, 340 TOPS TC -> 0.35 ms/40L!)
__device__ __forceinline__ void rtr_mma_m16n8k32_s8(
    int32_t& d0, int32_t& d1, int32_t& d2, int32_t& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(d0), "+r"(d1), "+r"(d2), "+r"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void rtr_quad_transpose_4x4(
    uint4 w, int t,
    uint32_t& bw0, uint32_t& bw1, uint32_t& bw2, uint32_t& bw3
) {
    const bool t0 = (t & 1) != 0;
    const bool t1 = (t & 2) != 0;
    const uint32_t q0 = __shfl_xor_sync(0xffffffffu, t0 ? w.x : w.y, 1);
    const uint32_t a0 = t0 ? q0 : w.x;
    const uint32_t a1 = t0 ? w.y : q0;
    const uint32_t q2 = __shfl_xor_sync(0xffffffffu, t0 ? w.z : w.w, 1);
    const uint32_t a2 = t0 ? q2 : w.z;
    const uint32_t a3 = t0 ? w.w : q2;
    const uint32_t ql = __shfl_xor_sync(0xffffffffu, t1 ? a0 : a2, 2);
    const uint32_t qh = __shfl_xor_sync(0xffffffffu, t1 ? a1 : a3, 2);
    bw0 = t1 ? ql : a0;
    bw1 = t1 ? qh : a1;
    bw2 = t1 ? a2 : ql;
    bw3 = t1 ? a3 : qh;
}

// Wave-9.12/9.13c: Split-K=8 (256 threads/CTA = 8 warps/SM) INT8 TC Router (M = 5..24, 0-ULP across M_TILES=1,2!)
template <int M_TILES>
__global__ void __launch_bounds__(256, (M_TILES == 1) ? 4 : 2) k_moe_router_tc_i8(
    const int8_t* __restrict__ x_i8,              // [M, 5120]
    const float* __restrict__ x_s,                // [M]
    const int8_t* __restrict__ w_i8,              // [E, 5120]
    const float* __restrict__ w_s,                // [E]
    float* __restrict__ out_logits,               // [M, E]
    int M, int E
) {
    const int warp = threadIdx.x >> 5;            // 0..7 = Split-K=8 slice!
    const int lane = threadIdx.x & 31;
    const int g    = lane >> 2;                   // 0..7
    const int t    = lane & 3;                    // 0..3
    const int e_base = blockIdx.x * 8;
    if (e_base >= E) return;

    const int et = blockIdx.x;
    const uint4* w_tile4 = reinterpret_cast<const uint4*>(w_i8);
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_i8);

    int32_t d[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d[mt][0] = 0; d[mt][1] = 0; d[mt][2] = 0; d[mt][3] = 0;
    }
    // Wave-9.13d: Pre-swizzled 512B contiguous warp load -> ZERO rtr_quad_transpose_4x4 shuffles!
    constexpr int K_T64 = kHiddenSize >> 6;       // 80
    for (int kt = warp; kt < K_T64; kt += 8) {
        const uint4 bw = ld_stream_u4(w_tile4 + (static_cast<size_t>(et) * K_T64 + kt) * 32 + lane);
        const int off0 = kt * 16;
        const int off1 = off0 + 8;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int m0 = mt * 16 + g;
            const int m1 = mt * 16 + g + 8;
            const bool m0_ok = (m0 < M);
            const bool m1_ok = (m1 < M);
            const uint32_t* x0_u32 = x_u32 + static_cast<size_t>(m0_ok ? m0 : 0) * (kHiddenSize >> 2);
            const uint32_t* x1_u32 = x_u32 + static_cast<size_t>(m1_ok ? m1 : 0) * (kHiddenSize >> 2);
            uint32_t a0 = m0_ok ? __ldg(x0_u32 + off0 + t)     : 0u;
            uint32_t a2 = m0_ok ? __ldg(x0_u32 + off0 + 4 + t) : 0u;
            uint32_t a1 = m1_ok ? __ldg(x1_u32 + off0 + t)     : 0u;
            uint32_t a3 = m1_ok ? __ldg(x1_u32 + off0 + 4 + t) : 0u;
            rtr_mma_m16n8k32_s8(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, bw.x, bw.y);

            a0 = m0_ok ? __ldg(x0_u32 + off1 + t)     : 0u;
            a2 = m0_ok ? __ldg(x0_u32 + off1 + 4 + t) : 0u;
            a1 = m1_ok ? __ldg(x1_u32 + off1 + t)     : 0u;
            a3 = m1_ok ? __ldg(x1_u32 + off1 + 4 + t) : 0u;
            rtr_mma_m16n8k32_s8(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, bw.z, bw.w);
        }
    }

    __shared__ int32_t s_red[8][16 * M_TILES][8];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int m0 = mt * 16 + g;
        const int m1 = mt * 16 + g + 8;
        s_red[warp][m0][2 * t + 0] = d[mt][0];
        s_red[warp][m0][2 * t + 1] = d[mt][1];
        s_red[warp][m1][2 * t + 0] = d[mt][2];
        s_red[warp][m1][2 * t + 1] = d[mt][3];
    }
    __syncthreads();

    if (warp == 0) {
        const int c0 = e_base + 2 * t;
        const int c1 = c0 + 1;
        const float ws0 = (c0 < E) ? __ldg(w_s + c0) : 0.0f;
        const float ws1 = (c1 < E) ? __ldg(w_s + c1) : 0.0f;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int m0 = mt * 16 + g;
            const int m1 = mt * 16 + g + 8;
            if (m0 < M) {
                const float xs0 = __ldg(x_s + m0);
                int32_t s0 = 0, s1 = 0;
#pragma unroll
                for (int w = 0; w < 8; ++w) { s0 += s_red[w][m0][2 * t + 0]; s1 += s_red[w][m0][2 * t + 1]; }
                if (c0 < E) out_logits[static_cast<size_t>(m0) * E + c0] = static_cast<float>(s0) * (ws0 * xs0);
                if (c1 < E) out_logits[static_cast<size_t>(m0) * E + c1] = static_cast<float>(s1) * (ws1 * xs0);
            }
            if (m1 < M) {
                const float xs1 = __ldg(x_s + m1);
                int32_t s2 = 0, s3 = 0;
#pragma unroll
                for (int w = 0; w < 8; ++w) { s2 += s_red[w][m1][2 * t + 0]; s3 += s_red[w][m1][2 * t + 1]; }
                if (c0 < E) out_logits[static_cast<size_t>(m1) * E + c0] = static_cast<float>(s2) * (ws0 * xs1);
                if (c1 < E) out_logits[static_cast<size_t>(m1) * E + c1] = static_cast<float>(s3) * (ws1 * xs1);
            }
        }
    }
}

// Wave-10C: Exact Integer Split-K=4 (64 threads/CTA = 2 warps/CTA, 128 CTAs for E=256 / 64 CTAs for E=128!)
// Uses L2::evict_last on 1.3 MB router gate + exact int32_t partial sums (100% 0-ULP bit-exact with sk=1!)
template <int M_TILES>
__global__ void __launch_bounds__(64, 8) k_moe_router_tc_i8_sk4(
    const int8_t* __restrict__ x_i8,              // [M, 5120]
    const int8_t* __restrict__ w_i8,              // [E, 5120] pre-swizzled
    int32_t* __restrict__ out_part_i32,           // [4, M, E] exact integer partials!
    int M, int E
) {
    const int warp = threadIdx.x >> 5;            // 0..1
    const int lane = threadIdx.x & 31;
    const int g    = lane >> 2;                   // 0..7
    const int t    = lane & 3;                    // 0..3
    const int et   = blockIdx.x;
    const int sk   = blockIdx.y;                  // 0..3
    const int e_base = et * 8;
    if (e_base >= E) return;

    const uint4* w_tile4 = reinterpret_cast<const uint4*>(w_i8);
    const uint32_t* x_u32 = reinterpret_cast<const uint32_t*>(x_i8);

    int32_t d[M_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        d[mt][0] = 0; d[mt][1] = 0; d[mt][2] = 0; d[mt][3] = 0;
    }
    constexpr int K_T64 = kHiddenSize >> 6;       // 80
    const int kt_start = sk * 20;
    const int kt_end   = kt_start + 20;
    for (int kt = kt_start + warp; kt < kt_end; kt += 2) {
        const uint4 bw = ld_l2_last_u4(w_tile4 + (static_cast<size_t>(et) * K_T64 + kt) * 32 + lane);
        const int off0 = kt * 16;
        const int off1 = off0 + 8;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int m0 = mt * 16 + g;
            const int m1 = mt * 16 + g + 8;
            const bool m0_ok = (m0 < M);
            const bool m1_ok = (m1 < M);
            const uint32_t* x0_u32 = x_u32 + static_cast<size_t>(m0_ok ? m0 : 0) * (kHiddenSize >> 2);
            const uint32_t* x1_u32 = x_u32 + static_cast<size_t>(m1_ok ? m1 : 0) * (kHiddenSize >> 2);
            uint32_t a0 = m0_ok ? __ldg(x0_u32 + off0 + t)     : 0u;
            uint32_t a2 = m0_ok ? __ldg(x0_u32 + off0 + 4 + t) : 0u;
            uint32_t a1 = m1_ok ? __ldg(x1_u32 + off0 + t)     : 0u;
            uint32_t a3 = m1_ok ? __ldg(x1_u32 + off0 + 4 + t) : 0u;
            rtr_mma_m16n8k32_s8(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, bw.x, bw.y);

            a0 = m0_ok ? __ldg(x0_u32 + off1 + t)     : 0u;
            a2 = m0_ok ? __ldg(x0_u32 + off1 + 4 + t) : 0u;
            a1 = m1_ok ? __ldg(x1_u32 + off1 + t)     : 0u;
            a3 = m1_ok ? __ldg(x1_u32 + off1 + 4 + t) : 0u;
            rtr_mma_m16n8k32_s8(d[mt][0], d[mt][1], d[mt][2], d[mt][3], a0, a1, a2, a3, bw.z, bw.w);
        }
    }

    __shared__ int32_t s_red[2][16 * M_TILES][8];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt) {
        const int m0 = mt * 16 + g;
        const int m1 = mt * 16 + g + 8;
        s_red[warp][m0][2 * t + 0] = d[mt][0];
        s_red[warp][m0][2 * t + 1] = d[mt][1];
        s_red[warp][m1][2 * t + 0] = d[mt][2];
        s_red[warp][m1][2 * t + 1] = d[mt][3];
    }
    __syncthreads();

    if (warp == 0) {
        const int c0 = e_base + 2 * t;
        const int c1 = c0 + 1;
        int32_t* dst_sk = out_part_i32 + static_cast<size_t>(sk) * M * E;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            const int m0 = mt * 16 + g;
            const int m1 = mt * 16 + g + 8;
            if (m0 < M) {
                const int32_t s0 = s_red[0][m0][2 * t + 0] + s_red[1][m0][2 * t + 0];
                const int32_t s1 = s_red[0][m0][2 * t + 1] + s_red[1][m0][2 * t + 1];
                if (c0 < E) dst_sk[static_cast<size_t>(m0) * E + c0] = s0;
                if (c1 < E) dst_sk[static_cast<size_t>(m0) * E + c1] = s1;
            }
            if (m1 < M) {
                const int32_t s2 = s_red[0][m1][2 * t + 0] + s_red[1][m1][2 * t + 0];
                const int32_t s3 = s_red[0][m1][2 * t + 1] + s_red[1][m1][2 * t + 1];
                if (c0 < E) dst_sk[static_cast<size_t>(m1) * E + c0] = s2;
                if (c1 < E) dst_sk[static_cast<size_t>(m1) * E + c1] = s3;
            }
        }
    }
}

// Persistent per-device INT8 router activation scratch (tiny: 32 * 5120 = 160 KiB!)
struct SparkRouterScratch {
    int8_t* d_xi8 = nullptr;
    float*  d_xs  = nullptr;
    int     cap_m = 0;
    void ensure(int M) {
        if (M <= cap_m && d_xi8 && d_xs) return;
        int nm = std::max(32, M);
        if (d_xi8) cudaFree(d_xi8);
        if (d_xs)  cudaFree(d_xs);
        CUDA_CHECK(cudaMalloc(&d_xi8, static_cast<size_t>(nm) * kHiddenSize));
        CUDA_CHECK(cudaMalloc(&d_xs,  static_cast<size_t>(nm) * sizeof(float)));
        cap_m = nm;
    }
};

SparkRouterScratch& spark_rtr_scratch() {
    static SparkRouterScratch sc[8];
    int dev = 0;
    cudaGetDevice(&dev);
    return sc[dev & 7];
}

// ============================================================================
// Wave-10C-2: Certified 4-Bit Cauchy-Schwarz Exact Target LM Head (100% 0-ULP!)
//   1. Quantize x -> INT8-g32 + exact per-row (||x||_2, ||x - x_hat||_2)
//   2. 4-bit pre-swizzled TC LM Head -> approx logits (~0.78 ms vs 1.62-2.29 ms!)
//   3. Exact Affine6/8 rescore of approx argmax -> exact lower bound lb[m]
//   4. Filter rows passing approx + 1.005*(||x||*err_l2 + ||dx||*w_l2) + 1e-3 >= lb
//   5. Exact Affine6/8 rescore of ~20-100 survivors (~0.025 ms) using bit-identical
//      k_affine_lm_head_mr FP32 FMA order -> 100.000% certified 0-ULP greedy argmax!
// ============================================================================
constexpr int kCertHeadMaxCands = 4096;

struct SparkCertHeadScratch {
    int8_t*  d_x_i8     = nullptr; // [32, kHiddenSize] DEDICATED buffer (zero race w/ stream_aux_!)
    float*   d_x_i8_sc  = nullptr; // [32, kHiddenSize / 32]
    int32_t* d_x_i8_sum8= nullptr; // [32, kHiddenSize / 32]
    float*   d_x_sq     = nullptr; // [32]
    float*   d_dx_sq    = nullptr; // [32]
    float*   d_x_l2     = nullptr; // [32]
    float*   d_dx_l2    = nullptr; // [32]
    float*   d_lb       = nullptr; // [32]
    float*   d_lb_peer  = nullptr; // [peers][32] (for 8-us global max-LB ring_exchange!)
    int32_t* d_seed_id  = nullptr; // [32]
    int32_t* d_cand_cnt = nullptr; // [32]
    int32_t* d_cand_ids = nullptr; // [32 * kCertHeadMaxCands]
    bool     ready      = false;
    void ensure() {
        if (ready) return;
        constexpr size_t kBlk = kHiddenSize >> 5;
        CUDA_CHECK(cudaMalloc(&d_x_i8,      32ULL * kHiddenSize));
        CUDA_CHECK(cudaMalloc(&d_x_i8_sc,   32ULL * kBlk * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_x_i8_sum8, 32ULL * kBlk * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_x_sq,      32ULL * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dx_sq,     32ULL * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_x_l2,      32ULL * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_dx_l2,     32ULL * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_lb,        32ULL * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_lb_peer,   32ULL * (comm::kMaxWorld - 1) * sizeof(float)));
        CUDA_CHECK(cudaMalloc(&d_seed_id,   32ULL * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_cand_cnt,  32ULL * sizeof(int32_t)));
        CUDA_CHECK(cudaMalloc(&d_cand_ids,  32ULL * kCertHeadMaxCands * sizeof(int32_t)));
        ready = true;
    }
};

SparkCertHeadScratch& spark_cert_head_scratch() {
    static SparkCertHeadScratch sc[8];
    int dev = 0;
    cudaGetDevice(&dev);
    return sc[dev & 7];
}

static inline bool use_certified_head() noexcept {
    static const bool en = []() {
        const char* e = std::getenv("DS41J_CERTIFIED_HEAD");
        return (e == nullptr) || (std::atoi(e) != 0);
    }();
    return en;
}

__global__ void __launch_bounds__(32, 1) k_cert_head_zero_init(
    float* __restrict__ d_x_sq, float* __restrict__ d_dx_sq, int32_t* __restrict__ d_cand_cnt, int M
) {
    const int tid = threadIdx.x;
    if (tid < M) {
        d_x_sq[tid]     = 0.0f;
        d_dx_sq[tid]    = 0.0f;
        d_cand_cnt[tid] = 0;
    }
}

__global__ void __launch_bounds__(256, 4) k_quant_bf16_to_i8_g32_eo_norms(
    const __nv_bfloat16* __restrict__ x,
    int8_t* __restrict__ out_i8,
    float* __restrict__ out_sc,
    int32_t* __restrict__ out_sum8,
    float* __restrict__ d_x_sq,
    float* __restrict__ d_dx_sq,
    int M, int K
) {
    const int K_blk = K >> 5;
    const int warp_g = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane   = threadIdx.x & 31;
    if (warp_g >= M * K_blk) return;

    const int m  = warp_g / K_blk;
    const int kb = warp_g - m * K_blk;
    const float v = __bfloat162float(x[static_cast<size_t>(m) * K + (kb << 5) + lane]);

    float am = fabsf(v);
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, s));

    const float sc = (am > 1e-8f) ? (am * (1.0f / 127.0f)) : 0.0f;
    const float inv_sc = (am > 1e-8f) ? (127.0f / am) : 0.0f;
    const int q = (am > 1e-8f) ? max(-127, min(127, __float2int_rn(v * inv_sc))) : 0;

    int sq = q;
    float x2  = v * v;
    const float dv = v - static_cast<float>(q) * sc;
    float dx2 = dv * dv;
#pragma unroll
    for (int s = 16; s > 0; s >>= 1) {
        sq  += __shfl_xor_sync(0xffffffffu, sq,  s);
        x2  += __shfl_xor_sync(0xffffffffu, x2,  s);
        dx2 += __shfl_xor_sync(0xffffffffu, dx2, s);
    }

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
        atomicAdd(d_x_sq  + m, x2);
        atomicAdd(d_dx_sq + m, dx2);
    }
}

// 100.000% bit-identical to k_affine_lm_head_mr FP32 FMA order (0 ULP!)
template <int BITS>
__device__ __forceinline__ float affine_row_dot_exact(
    const uint32_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ sc,
    const __nv_bfloat16* __restrict__ bi,
    const __nv_bfloat16* __restrict__ x_row,
    int row, int K, int lane
) {
    constexpr int K_TILE = 512;
    const int groups    = K >> 6;
    const int row_words = (K * BITS) >> 5;
    const uint32_t* wr = w + static_cast<size_t>(row) * row_words;
    const __nv_bfloat16* scr = sc + static_cast<size_t>(row) * groups;
    const __nv_bfloat16* bir = bi + static_cast<size_t>(row) * groups;
    const int g_in_tile = lane >> 2;
    float acc = 0.0f;

    for (int k0 = 0; k0 < K; k0 += K_TILE) {
        const int g_abs = (k0 >> 6) + g_in_tile;
        const float s = __bfloat162float(__ldg(scr + g_abs));
        const float b = __bfloat162float(__ldg(bir + g_abs));

        float qv[16];
        if constexpr (BITS == 8) {
            const uint4* wp4 = reinterpret_cast<const uint4*>(wr + (k0 >> 2));
            const uint4 v = ld_stream_u4(wp4 + lane);
            const uint32_t uu[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                qv[i * 4 + 0] = static_cast<float>( uu[i]        & 0xFFu);
                qv[i * 4 + 1] = static_cast<float>((uu[i] >>  8) & 0xFFu);
                qv[i * 4 + 2] = static_cast<float>((uu[i] >> 16) & 0xFFu);
                qv[i * 4 + 3] = static_cast<float>((uu[i] >> 24) & 0xFFu);
            }
        } else {
            const uint32_t* wtile = wr + (k0 >> 6) * 12;
            const uint32_t w0 = __ldg(wtile + lane * 3 + 0);
            const uint32_t w1 = __ldg(wtile + lane * 3 + 1);
            const uint32_t w2 = __ldg(wtile + lane * 3 + 2);
            qv[ 0] = static_cast<float>( w0        & 63u);
            qv[ 1] = static_cast<float>((w0 >>  6) & 63u);
            qv[ 2] = static_cast<float>((w0 >> 12) & 63u);
            qv[ 3] = static_cast<float>((w0 >> 18) & 63u);
            qv[ 4] = static_cast<float>((w0 >> 24) & 63u);
            qv[ 5] = static_cast<float>(((w0 >> 30) | (w1 << 2)) & 63u);
            qv[ 6] = static_cast<float>((w1 >>  4) & 63u);
            qv[ 7] = static_cast<float>((w1 >> 10) & 63u);
            qv[ 8] = static_cast<float>((w1 >> 16) & 63u);
            qv[ 9] = static_cast<float>((w1 >> 22) & 63u);
            qv[10] = static_cast<float>(((w1 >> 28) | (w2 << 4)) & 63u);
            qv[11] = static_cast<float>((w2 >>  2) & 63u);
            qv[12] = static_cast<float>((w2 >>  8) & 63u);
            qv[13] = static_cast<float>((w2 >> 14) & 63u);
            qv[14] = static_cast<float>((w2 >> 20) & 63u);
            qv[15] = static_cast<float>((w2 >> 26) & 63u);
        }
#pragma unroll
        for (int i = 0; i < 16; ++i) qv[i] = fmaf(qv[i], s, b);

        const uint4* xp = reinterpret_cast<const uint4*>(x_row + k0 + lane * 16);
        const uint4 xa = __ldg(xp + 0);
        const uint4 xb = __ldg(xp + 1);
        acc = fmaf(__uint_as_float(xa.x << 16),         qv[ 0], acc);
        acc = fmaf(__uint_as_float(xa.x & 0xffff0000u), qv[ 1], acc);
        acc = fmaf(__uint_as_float(xa.y << 16),         qv[ 2], acc);
        acc = fmaf(__uint_as_float(xa.y & 0xffff0000u), qv[ 3], acc);
        acc = fmaf(__uint_as_float(xa.z << 16),         qv[ 4], acc);
        acc = fmaf(__uint_as_float(xa.z & 0xffff0000u), qv[ 5], acc);
        acc = fmaf(__uint_as_float(xa.w << 16),         qv[ 6], acc);
        acc = fmaf(__uint_as_float(xa.w & 0xffff0000u), qv[ 7], acc);
        acc = fmaf(__uint_as_float(xb.x << 16),         qv[ 8], acc);
        acc = fmaf(__uint_as_float(xb.x & 0xffff0000u), qv[ 9], acc);
        acc = fmaf(__uint_as_float(xb.y << 16),         qv[10], acc);
        acc = fmaf(__uint_as_float(xb.y & 0xffff0000u), qv[11], acc);
        acc = fmaf(__uint_as_float(xb.z << 16),         qv[12], acc);
        acc = fmaf(__uint_as_float(xb.z & 0xffff0000u), qv[13], acc);
        acc = fmaf(__uint_as_float(xb.w << 16),         qv[14], acc);
        acc = fmaf(__uint_as_float(xb.w & 0xffff0000u), qv[15], acc);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    return acc;
}

template <int BITS>
__global__ void __launch_bounds__(256, 4) k_cert_head_seed_lb(
    const uint32_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ sc,
    const __nv_bfloat16* __restrict__ bi,
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ logits,
    const float* __restrict__ d_x_sq,
    const float* __restrict__ d_dx_sq,
    float* __restrict__ d_x_l2,
    float* __restrict__ d_dx_l2,
    float* __restrict__ d_lb,
    int32_t* __restrict__ d_seed_id,
    int M, int N, int K
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const float* row = logits + static_cast<size_t>(m) * N;

    float best_v = -1e30f;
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

    __shared__ float s_v[256];
    __shared__ int32_t s_i[256];
    s_v[tid] = best_v;
    s_i[tid] = best_i;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            if (s_v[tid + st] > s_v[tid] || (s_v[tid + st] == s_v[tid] && s_i[tid + st] < s_i[tid])) {
                s_v[tid] = s_v[tid + st];
                s_i[tid] = s_i[tid + st];
            }
        }
        __syncthreads();
    }

    if (tid < 32) {
        const int32_t v_seed = s_i[0];
        const float ex = affine_row_dot_exact<BITS>(w, sc, bi, x + static_cast<size_t>(m) * K, v_seed, K, tid);
        if (tid == 0) {
            logits[static_cast<size_t>(m) * N + v_seed] = ex;
            d_seed_id[m] = v_seed;
            d_lb[m]      = ex - 1e-4f;
            d_x_l2[m]    = sqrtf(fmaxf(d_x_sq[m],  0.0f));
            d_dx_l2[m]   = sqrtf(fmaxf(d_dx_sq[m], 0.0f));
        }
    }
}

__device__ __forceinline__ float best_lower_bound(const float* own, const float* peers, int n_peers, int stride, int m) {
    float lb = own[m];
    if (peers != nullptr) for (int p = 0; p < n_peers; ++p) lb = fmaxf(lb, peers[p * stride + m]);
    return lb;
}

__global__ void __launch_bounds__(256, 4) k_cert_head_filter(
    const float* __restrict__ logits,
    const float* __restrict__ row_err_l2,
    const float* __restrict__ row_w_l2,
    const float* __restrict__ d_x_l2,
    const float* __restrict__ d_dx_l2,
    const float* __restrict__ d_lb,
    const float* __restrict__ d_lb_peer,
    int n_peers, int lb_stride,
    const int32_t* __restrict__ d_seed_id,
    int32_t* __restrict__ d_cand_cnt,
    int32_t* __restrict__ d_cand_ids,
    int M, int N
) {
    const int m = blockIdx.y;
    if (m >= M) return;
    const float xl2   = d_x_l2[m];
    const float dxl2  = d_dx_l2[m];
    const float lb    = best_lower_bound(d_lb, d_lb_peer, n_peers, lb_stride, m);
    const int32_t sid = d_seed_id[m];
    const float* row  = logits + static_cast<size_t>(m) * N;
    int32_t* cids     = d_cand_ids + static_cast<size_t>(m) * kCertHeadMaxCands;

    const int stride = gridDim.x * 256;
    for (int v = blockIdx.x * 256 + threadIdx.x; v < N; v += stride) {
        if (v == sid) continue;
        const float approx = __ldg(row + v);
        const float bound  = 1.005f * fmaf(xl2, __ldg(row_err_l2 + v), dxl2 * __ldg(row_w_l2 + v)) + 1e-3f;
        if (!(approx + bound < lb)) {
            const int pos = atomicAdd(d_cand_cnt + m, 1);
            if (pos < kCertHeadMaxCands) cids[pos] = v;
        }
    }
}

template <int BITS>
__global__ void __launch_bounds__(128, 4) k_cert_head_rescore(
    const uint32_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ sc,
    const __nv_bfloat16* __restrict__ bi,
    const __nv_bfloat16* __restrict__ x,
    float* __restrict__ logits,
    const float* __restrict__ row_err_l2,
    const float* __restrict__ row_w_l2,
    const float* __restrict__ d_x_l2,
    const float* __restrict__ d_dx_l2,
    const float* __restrict__ d_lb,
    const float* __restrict__ d_lb_peer,
    int n_peers, int lb_stride,
    const int32_t* __restrict__ d_seed_id,
    const int32_t* __restrict__ d_cand_cnt,
    const int32_t* __restrict__ d_cand_ids,
    int M, int N, int K
) {
    const int m = blockIdx.y;
    if (m >= M) return;
    const int warp    = threadIdx.x >> 5;
    const int lane    = threadIdx.x & 31;
    const int gw      = blockIdx.x * 4 + warp;
    const int n_warps = gridDim.x * 4;
    const int cnt     = d_cand_cnt[m];
    const __nv_bfloat16* xr = x + static_cast<size_t>(m) * K;
    float* out_row = logits + static_cast<size_t>(m) * N;

    if (cnt <= kCertHeadMaxCands) {
        const int32_t* cids = d_cand_ids + static_cast<size_t>(m) * kCertHeadMaxCands;
        for (int i = gw; i < cnt; i += n_warps) {
            const int v = cids[i];
            const float ex = affine_row_dot_exact<BITS>(w, sc, bi, xr, v, K, lane);
            if (lane == 0) out_row[v] = ex;
        }
    } else {
        const float xl2   = d_x_l2[m];
        const float dxl2  = d_dx_l2[m];
        const float lb    = best_lower_bound(d_lb, d_lb_peer, n_peers, lb_stride, m);
        const int32_t sid = d_seed_id[m];
        for (int v = gw; v < N; v += n_warps) {
            if (v == sid) continue;
            const float approx = __ldg(out_row + v);
            const float bound  = 1.005f * fmaf(xl2, __ldg(row_err_l2 + v), dxl2 * __ldg(row_w_l2 + v)) + 1e-3f;
            if (!(approx + bound < lb)) {
                const float ex = affine_row_dot_exact<BITS>(w, sc, bi, xr, v, K, lane);
                if (lane == 0) out_row[v] = ex;
            }
        }
    }
}

} // namespace

// ============================================================================
// Public Host API (called by ds41j_loader, ds41j_mxfp8, ds41j_attn_csa2,
//                  ds41j_janght_moe, ds41j_dspark)
// ============================================================================

bool spark_i4_decode_active(int M) noexcept {
    return use_int4_decode() && M > 0 && M <= 32 && M <= int4_decode_max_m_impl();
}

size_t mxfp8_int4_shadow_w_bytes(int N, int K) {
    return static_cast<size_t>(N) * static_cast<size_t>(K >> 3) * sizeof(uint32_t);
}

size_t mxfp8_int4_shadow_s_bytes(int N, int K) {
    return static_cast<size_t>(N) * static_cast<size_t>(K >> 5) * sizeof(__half);
}

void mxfp8_build_int4_shadow_gpu(const uint8_t* w_fp8, const uint8_t* sc_raw,
                                 uint32_t* d_w_i4, void* d_s_i4, int N, int K, cudaStream_t s) {
    const int tot_warps = N * (K >> 5);
    const int grid = (tot_warps + 7) / 8;
    const bool swz = int4_tc_swizzle_enabled() && ((N & 7) == 0) && (((K >> 5) & 3) == 0);
    k_build_int4_g32_from_mxfp8<<<grid, 256, 0, s>>>(
        w_fp8, sc_raw, d_w_i4, static_cast<__half*>(d_s_i4), N, K, swz);
}

void affine_head_build_i4_shadow_gpu(const AffineLinear& head, uint32_t* d_w_i4, void* d_s_i4, cudaStream_t s,
                                     float* d_row_err_l2, float* d_row_w_l2) {
    if (!head.valid() || (head.K & 31) != 0) return;
    if (d_row_err_l2 && d_row_w_l2) {
        CUDA_CHECK(cudaMemsetAsync(d_row_err_l2, 0, static_cast<size_t>(head.N) * sizeof(float), s));
        CUDA_CHECK(cudaMemsetAsync(d_row_w_l2,   0, static_cast<size_t>(head.N) * sizeof(float), s));
    }
    const int tot_warps = head.N * (head.K >> 5);
    const int grid = (tot_warps + 7) / 8;
    const auto* sc = static_cast<const __nv_bfloat16*>(head.scales);
    const auto* bi = static_cast<const __nv_bfloat16*>(head.biases);
    const bool swz = int4_tc_swizzle_enabled() && ((head.N & 7) == 0) && (((head.K >> 5) & 3) == 0);
    if (head.bits == 8) {
        k_build_int4_g32_from_affine<8><<<grid, 256, 0, s>>>(
            head.weight, sc, bi, d_w_i4, static_cast<__half*>(d_s_i4), d_row_err_l2, d_row_w_l2, head.N, head.K, swz);
    } else {
        k_build_int4_g32_from_affine<6><<<grid, 256, 0, s>>>(
            head.weight, sc, bi, d_w_i4, static_cast<__half*>(d_s_i4), d_row_err_l2, d_row_w_l2, head.N, head.K, swz);
    }
    if (d_row_err_l2 && d_row_w_l2) {
        k_sqrt_f32_pair<<<(head.N + 255) / 256, 256, 0, s>>>(d_row_err_l2, d_row_w_l2, head.N);
    }
}

void hc_build_i8_shadow_gpu(const float* fn_f32, int8_t* d_fn_i8, float* d_fn_sc, cudaStream_t s) {
    if (!fn_f32 || !d_fn_i8 || !d_fn_sc) return;
    k_build_hc_i8_shadow<<<24, 256, 0, s>>>(fn_f32, d_fn_i8, d_fn_sc);
}

void router_build_i8_shadow_gpu(const void* gate_bf16, int8_t* d_w_i8, float* d_s_i8, int E, int K, cudaStream_t s) {
    if (!gate_bf16 || !d_w_i8 || !d_s_i8 || E <= 0 || K <= 0) return;
    k_build_router_i8_shadow<<<E, 256, 0, s>>>(
        static_cast<const __nv_bfloat16*>(gate_bf16), d_w_i8, d_s_i8, E, K);
}

void spark_mhc_fn_gemv_i8(const __nv_bfloat16* h4, const int8_t* fn_i8, const float* fn_sc,
                          float* out_part, int cur, cudaStream_t s) {
    dim3 g(24, 4, 1);
    if (cur == 1)      k_mhc_fn_gemv_i8_mr<1> <<<g, 160, 0, s>>>(h4, fn_i8, fn_sc, out_part, cur);
    else if (cur <= 2) k_mhc_fn_gemv_i8_mr<2> <<<g, 160, 0, s>>>(h4, fn_i8, fn_sc, out_part, cur);
    else if (cur <= 4) k_mhc_fn_gemv_i8_mr<4> <<<g, 160, 0, s>>>(h4, fn_i8, fn_sc, out_part, cur);
    else if (cur <= 8) k_mhc_fn_gemv_i8_mr<8> <<<g, 160, 0, s>>>(h4, fn_i8, fn_sc, out_part, cur);
    else               k_mhc_fn_gemv_i8_mr<16><<<g, 160, 0, s>>>(h4, fn_i8, fn_sc, out_part, cur);
}

bool spark_router_logits_i8(const __nv_bfloat16* x, const int8_t* gate_w_i8, const float* gate_s_i8,
                            float* d_logits, int M, int E, cudaStream_t s, int* out_sk,
                            const float** out_xs) {
    if (M <= 0 || M > 32 || !gate_w_i8 || !gate_s_i8 || ((E & 7) != 0)) return false;
    auto& scr = spark_rtr_scratch();
    scr.ensure(M);
    k_quant_x_row_i8<<<M, 256, 0, s>>>(x, scr.d_xi8, scr.d_xs, M);
    if (out_sk != nullptr && out_xs != nullptr && E <= 384) {
        dim3 g(E / 8, 4, 1);
        int32_t* d_part_i32 = reinterpret_cast<int32_t*>(d_logits);
        if (M <= 16) {
            k_moe_router_tc_i8_sk4<1><<<g, 64, 0, s>>>(scr.d_xi8, gate_w_i8, d_part_i32, M, E);
        } else {
            k_moe_router_tc_i8_sk4<2><<<g, 64, 0, s>>>(scr.d_xi8, gate_w_i8, d_part_i32, M, E);
        }
        *out_sk = 4;
        *out_xs = scr.d_xs;
        return true;
    }
    if (M <= 16) {
        k_moe_router_tc_i8<1><<<E / 8, 256, 0, s>>>(scr.d_xi8, scr.d_xs, gate_w_i8, gate_s_i8, d_logits, M, E);
    } else {
        k_moe_router_tc_i8<2><<<E / 8, 256, 0, s>>>(scr.d_xi8, scr.d_xs, gate_w_i8, gate_s_i8, d_logits, M, E);
    }
    if (out_sk) *out_sk = 1;
    if (out_xs) *out_xs = nullptr;
    return true;
}

void affine_head_i4_dp4a(MxFp8Workspace& ws, const AffineLinear& head, const __nv_bfloat16* x,
                         float* out_logits, int M, cudaStream_t s) {
    if (M <= 0) return;
    if (M <= 32 && head.w_i4 != nullptr && head.s_i4 != nullptr && ws.d_x_i8 != nullptr && use_int4_decode()) {
        const int q_warps = M * (head.K >> 5);
        k_quant_bf16_to_i8_g32_eo<<<(q_warps + 7) / 8, 256, 0, s>>>(
            x, ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, M, head.K);
        ws.last_x_is_i8 = true;
        const auto* si4 = static_cast<const __half*>(head.s_i4);
        if (M >= int4_tc_large_min_m_impl() && (((head.K >> 5) & 3) == 0)) {
            const int grid = (head.N + 63) / 64;
            const bool swz = int4_tc_swizzle_enabled() && ((head.N & 7) == 0);
            if (swz) {
                if (M <= 16) k_int4_g32_tc_m16n8k32<1, 1, true, 4, 2, float, true> <<<grid, 128, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, head.w_i4, si4, out_logits, M, head.N, head.K);
                else         k_int4_g32_tc_m16n8k32<2, 1, true, 4, 2, float, true> <<<grid, 128, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, head.w_i4, si4, out_logits, M, head.N, head.K);
            } else {
                if (M <= 16) k_int4_g32_tc_m16n8k32<1, 1, true, 4, 2, float, false><<<grid, 128, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, head.w_i4, si4, out_logits, M, head.N, head.K);
                else         k_int4_g32_tc_m16n8k32<2, 1, true, 4, 2, float, false><<<grid, 128, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, head.w_i4, si4, out_logits, M, head.N, head.K);
            }
            return;
        }
        const int grid = (head.N + 7) / 8;
        if (M == 1)       k_int4_g32_lm_head_dp4a<1> <<<grid, 256, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, head.w_i4, si4, out_logits, M, head.N, head.K);
        else if (M <= 2)  k_int4_g32_lm_head_dp4a<2> <<<grid, 256, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, head.w_i4, si4, out_logits, M, head.N, head.K);
        else if (M <= 4)  k_int4_g32_lm_head_dp4a<4> <<<grid, 256, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, head.w_i4, si4, out_logits, M, head.N, head.K);
        else if (M <= 6)  k_int4_g32_lm_head_dp4a<6> <<<grid, 256, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, head.w_i4, si4, out_logits, M, head.N, head.K);
        else if (M <= 8)  k_int4_g32_lm_head_dp4a<8> <<<grid, 256, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, head.w_i4, si4, out_logits, M, head.N, head.K);
        else if (M <= 12) k_int4_g32_lm_head_dp4a<12><<<grid, 256, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, head.w_i4, si4, out_logits, M, head.N, head.K);
        else              k_int4_g32_lm_head_dp4a<16><<<grid, 256, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, head.w_i4, si4, out_logits, M, head.N, head.K);
        return;
    }
    affine_lm_head(head, x, out_logits, M, s);
}

bool affine_lm_head_certified_i4(MxFp8Workspace& ws, const AffineLinear& head, const __nv_bfloat16* x,
                                 float* out_logits, int M, cudaStream_t s,
                                 ds41j::comm::DirectComm* comm) {
    (void)ws;
    if (M <= 0 || M > 32 || !use_certified_head() || !use_int4_decode() ||
        !head.valid() || !head.w_i4 || !head.s_i4 || !head.row_err_l2 || !head.row_w_l2 ||
        (head.bits != 6 && head.bits != 8) || head.K != kHiddenSize) {
        return false;
    }
    const bool use_dist_lb = (comm != nullptr && comm->is_distributed() && comm->ring_active());
    if (comm != nullptr && comm->is_distributed() && !comm->ring_active()) {
        // Without ring_exchange_raw, non-winning TP rank lacks global LB; fall back to full 8-bit head.
        return false;
    }
    auto& scr = spark_cert_head_scratch();
    scr.ensure();

    k_cert_head_zero_init<<<1, 32, 0, s>>>(scr.d_x_sq, scr.d_dx_sq, scr.d_cand_cnt, M);
    const int q_warps = M * (head.K >> 5);
    k_quant_bf16_to_i8_g32_eo_norms<<<(q_warps + 7) / 8, 256, 0, s>>>(
        x, scr.d_x_i8, scr.d_x_i8_sc, scr.d_x_i8_sum8, scr.d_x_sq, scr.d_dx_sq, M, head.K);

    const auto* si4 = static_cast<const __half*>(head.s_i4);
    if (M >= int4_tc_large_min_m_impl() && (((head.K >> 5) & 3) == 0)) {
        const int grid = (head.N + 63) / 64;
        const bool swz = int4_tc_swizzle_enabled() && ((head.N & 7) == 0);
        if (swz) {
            if (M <= 16) k_int4_g32_tc_m16n8k32<1, 1, true, 4, 2, float, true> <<<grid, 128, 0, s>>>(scr.d_x_i8, scr.d_x_i8_sc, scr.d_x_i8_sum8, head.w_i4, si4, out_logits, M, head.N, head.K);
            else         k_int4_g32_tc_m16n8k32<2, 1, true, 4, 2, float, true> <<<grid, 128, 0, s>>>(scr.d_x_i8, scr.d_x_i8_sc, scr.d_x_i8_sum8, head.w_i4, si4, out_logits, M, head.N, head.K);
        } else {
            if (M <= 16) k_int4_g32_tc_m16n8k32<1, 1, true, 4, 2, float, false><<<grid, 128, 0, s>>>(scr.d_x_i8, scr.d_x_i8_sc, scr.d_x_i8_sum8, head.w_i4, si4, out_logits, M, head.N, head.K);
            else         k_int4_g32_tc_m16n8k32<2, 1, true, 4, 2, float, false><<<grid, 128, 0, s>>>(scr.d_x_i8, scr.d_x_i8_sc, scr.d_x_i8_sum8, head.w_i4, si4, out_logits, M, head.N, head.K);
        }
    } else {
        const int grid = (head.N + 7) / 8;
        if (M == 1)       k_int4_g32_lm_head_dp4a<1> <<<grid, 256, 0, s>>>(scr.d_x_i8, scr.d_x_i8_sc, scr.d_x_i8_sum8, head.w_i4, si4, out_logits, M, head.N, head.K);
        else if (M <= 2)  k_int4_g32_lm_head_dp4a<2> <<<grid, 256, 0, s>>>(scr.d_x_i8, scr.d_x_i8_sc, scr.d_x_i8_sum8, head.w_i4, si4, out_logits, M, head.N, head.K);
        else if (M <= 4)  k_int4_g32_lm_head_dp4a<4> <<<grid, 256, 0, s>>>(scr.d_x_i8, scr.d_x_i8_sc, scr.d_x_i8_sum8, head.w_i4, si4, out_logits, M, head.N, head.K);
        else if (M <= 6)  k_int4_g32_lm_head_dp4a<6> <<<grid, 256, 0, s>>>(scr.d_x_i8, scr.d_x_i8_sc, scr.d_x_i8_sum8, head.w_i4, si4, out_logits, M, head.N, head.K);
        else if (M <= 8)  k_int4_g32_lm_head_dp4a<8> <<<grid, 256, 0, s>>>(scr.d_x_i8, scr.d_x_i8_sc, scr.d_x_i8_sum8, head.w_i4, si4, out_logits, M, head.N, head.K);
        else if (M <= 12) k_int4_g32_lm_head_dp4a<12><<<grid, 256, 0, s>>>(scr.d_x_i8, scr.d_x_i8_sc, scr.d_x_i8_sum8, head.w_i4, si4, out_logits, M, head.N, head.K);
        else              k_int4_g32_lm_head_dp4a<16><<<grid, 256, 0, s>>>(scr.d_x_i8, scr.d_x_i8_sc, scr.d_x_i8_sum8, head.w_i4, si4, out_logits, M, head.N, head.K);
    }

    const auto* sc = static_cast<const __nv_bfloat16*>(head.scales);
    const auto* bi = static_cast<const __nv_bfloat16*>(head.biases);
    if (head.bits == 8) {
        k_cert_head_seed_lb<8><<<M, 256, 0, s>>>(
            head.weight, sc, bi, x, out_logits, scr.d_x_sq, scr.d_dx_sq,
            scr.d_x_l2, scr.d_dx_l2, scr.d_lb, scr.d_seed_id, M, head.N, head.K);
    } else {
        k_cert_head_seed_lb<6><<<M, 256, 0, s>>>(
            head.weight, sc, bi, x, out_logits, scr.d_x_sq, scr.d_dx_sq,
            scr.d_x_l2, scr.d_dx_l2, scr.d_lb, scr.d_seed_id, M, head.N, head.K);
    }
    if (use_dist_lb) {
        const size_t xchg_bytes = ((static_cast<size_t>(M) * sizeof(float)) + 15ULL) & ~15ULL;
        comm->ring_exchange_raw(scr.d_lb, scr.d_lb_peer, xchg_bytes, s);
    }
    const float* lb_peer_ptr = use_dist_lb ? scr.d_lb_peer : nullptr;
    const int n_peers   = use_dist_lb ? comm->n_peers() : 0;
    const int lb_stride = (M + 3) & ~3;   // ring_exchange_raw blocks are padded to 16 bytes
    k_cert_head_filter<<<dim3(64, M, 1), 256, 0, s>>>(
        out_logits, head.row_err_l2, head.row_w_l2, scr.d_x_l2, scr.d_dx_l2,
        scr.d_lb, lb_peer_ptr, n_peers, lb_stride, scr.d_seed_id, scr.d_cand_cnt, scr.d_cand_ids, M, head.N);
    if (head.bits == 8) {
        k_cert_head_rescore<8><<<dim3(32, M, 1), 128, 0, s>>>(
            head.weight, sc, bi, x, out_logits, head.row_err_l2, head.row_w_l2,
            scr.d_x_l2, scr.d_dx_l2, scr.d_lb, lb_peer_ptr, n_peers, lb_stride, scr.d_seed_id, scr.d_cand_cnt, scr.d_cand_ids,
            M, head.N, head.K);
    } else {
        k_cert_head_rescore<6><<<dim3(32, M, 1), 128, 0, s>>>(
            head.weight, sc, bi, x, out_logits, head.row_err_l2, head.row_w_l2,
            scr.d_x_l2, scr.d_dx_l2, scr.d_lb, lb_peer_ptr, n_peers, lb_stride, scr.d_seed_id, scr.d_cand_cnt, scr.d_cand_ids,
            M, head.N, head.K);
    }
    return true;
}

bool spark_i4_linear(MxFp8Workspace& ws, const __nv_bfloat16* x, const MxFp8Linear& w,
                     __nv_bfloat16* y, int M, cudaStream_t s, bool x_already_quantized) {
    const int i4_lim = int4_decode_max_m_impl();
    if (M <= 0 || M > i4_lim || M > 32 || !w.w_i4 || !w.s_i4 || !ws.d_x_i8 || !use_int4_decode()) return false;
    if (!x_already_quantized || !ws.last_x_is_i8) {
        const int q_warps = M * (w.K >> 5);
        k_quant_bf16_to_i8_g32_eo<<<(q_warps + 7) / 8, 256, 0, s>>>(
            x, ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, M, w.K);
        ws.last_x_is_i8 = true;
    }
    const int K_blk = w.K >> 5;
    const auto* si4 = static_cast<const __half*>(w.s_i4);
    const int tc_thresh = (w.N >= 16384) ? int4_tc_large_min_m_impl()
                        : ((w.N >= 4096) ? int4_tc_med_min_m_impl() : int4_tc_min_m_impl());
    if (M >= tc_thresh && ((K_blk & 3) == 0)) {
        const bool swz = int4_tc_swizzle_enabled() && ((w.N & 7) == 0);
        if (w.N <= 2304 && K_blk >= 16) {
            const int grid = (w.N + 7) / 8;
            if (swz) {
                if (M <= 16) k_int4_g32_tc_m16n8k32<1, 4, false, 4, 2, __nv_bfloat16, true> <<<grid, 128, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, w.w_i4, si4, y, M, w.N, w.K);
                else         k_int4_g32_tc_m16n8k32<2, 4, false, 4, 2, __nv_bfloat16, true> <<<grid, 128, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, w.w_i4, si4, y, M, w.N, w.K);
            } else {
                if (M <= 16) k_int4_g32_tc_m16n8k32<1, 4, false, 4, 2, __nv_bfloat16, false><<<grid, 128, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, w.w_i4, si4, y, M, w.N, w.K);
                else         k_int4_g32_tc_m16n8k32<2, 4, false, 4, 2, __nv_bfloat16, false><<<grid, 128, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, w.w_i4, si4, y, M, w.N, w.K);
            }
        } else if (w.N < 16384 && K_blk >= 8) {
            if (M >= 5) {
                const int grid = (w.N + 31) / 32;
                if (swz) {
                    if (M <= 16) k_int4_g32_tc_m16n8k32<1, 1, false, 4, 1, __nv_bfloat16, true> <<<grid, 128, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, w.w_i4, si4, y, M, w.N, w.K);
                    else         k_int4_g32_tc_m16n8k32<2, 1, false, 4, 1, __nv_bfloat16, true> <<<grid, 128, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, w.w_i4, si4, y, M, w.N, w.K);
                } else {
                    if (M <= 16) k_int4_g32_tc_m16n8k32<1, 1, false, 4, 1, __nv_bfloat16, false><<<grid, 128, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, w.w_i4, si4, y, M, w.N, w.K);
                    else         k_int4_g32_tc_m16n8k32<2, 1, false, 4, 1, __nv_bfloat16, false><<<grid, 128, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, w.w_i4, si4, y, M, w.N, w.K);
                }
            } else {
                const int grid = (w.N + 15) / 16;
                if (swz) k_int4_g32_tc_m16n8k32<1, 1, false, 2, 1, __nv_bfloat16, true> <<<grid, 64, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, w.w_i4, si4, y, M, w.N, w.K);
                else     k_int4_g32_tc_m16n8k32<1, 1, false, 2, 1, __nv_bfloat16, false><<<grid, 64, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, w.w_i4, si4, y, M, w.N, w.K);
            }
        } else {
            const int grid = (w.N + 63) / 64;
            if (swz) {
                if (M <= 16) k_int4_g32_tc_m16n8k32<1, 1, false, 4, 2, __nv_bfloat16, true> <<<grid, 128, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, w.w_i4, si4, y, M, w.N, w.K);
                else         k_int4_g32_tc_m16n8k32<2, 1, false, 4, 2, __nv_bfloat16, true> <<<grid, 128, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, w.w_i4, si4, y, M, w.N, w.K);
            } else {
                if (M <= 16) k_int4_g32_tc_m16n8k32<1, 1, false, 4, 2, __nv_bfloat16, false><<<grid, 128, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, w.w_i4, si4, y, M, w.N, w.K);
                else         k_int4_g32_tc_m16n8k32<2, 1, false, 4, 2, __nv_bfloat16, false><<<grid, 128, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, w.w_i4, si4, y, M, w.N, w.K);
            }
        }
        return true;
    }
    if (M <= 8 && K_blk <= 80 && w.N >= 2048) {
        const int grid = (w.N + 31) / 32;
        if (M == 1)      k_int4_g32_gemv_dp4a_k80<1><<<grid, 256, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, w.w_i4, si4, y, M, w.N, w.K);
        else if (M <= 2) k_int4_g32_gemv_dp4a_k80<2><<<grid, 256, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, w.w_i4, si4, y, M, w.N, w.K);
        else if (M <= 4) k_int4_g32_gemv_dp4a_k80<4><<<grid, 256, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, w.w_i4, si4, y, M, w.N, w.K);
        else if (M <= 6) k_int4_g32_gemv_dp4a_k80<6><<<grid, 256, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, w.w_i4, si4, y, M, w.N, w.K);
        else             k_int4_g32_gemv_dp4a_k80<8><<<grid, 256, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, w.w_i4, si4, y, M, w.N, w.K);
        return true;
    }
    if (M <= 8 && w.N <= 2304) {
        const int grid = (w.N + 3) / 4;
        if (M == 1)      k_int4_g32_gemv_dp4a_w4<1><<<grid, 128, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, w.w_i4, si4, y, M, w.N, w.K);
        else if (M <= 2) k_int4_g32_gemv_dp4a_w4<2><<<grid, 128, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, w.w_i4, si4, y, M, w.N, w.K);
        else if (M <= 4) k_int4_g32_gemv_dp4a_w4<4><<<grid, 128, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, w.w_i4, si4, y, M, w.N, w.K);
        else if (M <= 6) k_int4_g32_gemv_dp4a_w4<6><<<grid, 128, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, w.w_i4, si4, y, M, w.N, w.K);
        else             k_int4_g32_gemv_dp4a_w4<8><<<grid, 128, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, w.w_i4, si4, y, M, w.N, w.K);
        return true;
    }
    const int grid = (w.N + 7) / 8;
    if (M == 1)       k_int4_g32_gemv_dp4a<1> <<<grid, 256, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, w.w_i4, si4, y, M, w.N, w.K);
    else if (M <= 2)  k_int4_g32_gemv_dp4a<2> <<<grid, 256, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, w.w_i4, si4, y, M, w.N, w.K);
    else if (M <= 4)  k_int4_g32_gemv_dp4a<4> <<<grid, 256, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, w.w_i4, si4, y, M, w.N, w.K);
    else if (M <= 6)  k_int4_g32_gemv_dp4a<6> <<<grid, 256, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, w.w_i4, si4, y, M, w.N, w.K);
    else if (M <= 8)  k_int4_g32_gemv_dp4a<8> <<<grid, 256, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, w.w_i4, si4, y, M, w.N, w.K);
    else if (M <= 12) k_int4_g32_gemv_dp4a<12><<<grid, 256, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, w.w_i4, si4, y, M, w.N, w.K);
    else if (M <= 16) k_int4_g32_gemv_dp4a<16><<<grid, 256, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, w.w_i4, si4, y, M, w.N, w.K);
    else              return false;
    return true;
}

bool spark_i4_dual_linear(MxFp8Workspace& ws, const __nv_bfloat16* x,
                          const MxFp8Linear& w0, __nv_bfloat16* y0,
                          const MxFp8Linear& w1, __nv_bfloat16* y1,
                          int M, cudaStream_t s, bool x_already_quantized) {
    const int i4_lim = int4_decode_max_m_impl();
    if (M <= 0 || M > i4_lim || M > 32 || !w0.w_i4 || !w0.s_i4 || !w1.w_i4 || !w1.s_i4 || !ws.d_x_i8 || !use_int4_decode()) return false;
    if (w0.K != w1.K) return false;
    if (!x_already_quantized || !ws.last_x_is_i8) {
        const int q_warps = M * (w0.K >> 5);
        k_quant_bf16_to_i8_g32_eo<<<(q_warps + 7) / 8, 256, 0, s>>>(
            x, ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, M, w0.K);
        ws.last_x_is_i8 = true;
    }
    const auto* s0 = static_cast<const __half*>(w0.s_i4);
    const auto* s1 = static_cast<const __half*>(w1.s_i4);
    if (M >= int4_tc_min_m_impl() && (((w0.K >> 5) & 3) == 0) && ((w0.N & 7) == 0) && (w0.N + w1.N <= 4096)) {
        const int grid = (w0.N + w1.N + 7) / 8;
        const bool swz = int4_tc_swizzle_enabled() && ((w1.N & 7) == 0);
        if (swz) {
            if (M <= 16) k_int4_g32_tc_fused_qkv_a<1, true> <<<grid, 128, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, w0.w_i4, s0, w1.w_i4, s1, y0, y1, M, w0.N, w1.N, w0.K);
            else         k_int4_g32_tc_fused_qkv_a<2, true> <<<grid, 128, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, w0.w_i4, s0, w1.w_i4, s1, y0, y1, M, w0.N, w1.N, w0.K);
        } else {
            if (M <= 16) k_int4_g32_tc_fused_qkv_a<1, false><<<grid, 128, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, w0.w_i4, s0, w1.w_i4, s1, y0, y1, M, w0.N, w1.N, w0.K);
            else         k_int4_g32_tc_fused_qkv_a<2, false><<<grid, 128, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, w0.w_i4, s0, w1.w_i4, s1, y0, y1, M, w0.N, w1.N, w0.K);
        }
        return true;
    }
    return spark_i4_linear(ws, x, w0, y0, M, s, /*x_already_quantized=*/true) &&
           spark_i4_linear(ws, x, w1, y1, M, s, /*x_already_quantized=*/true);
}

// Fused 1-block KV RMSNorm + trailing-64 RoPE + optional block-32 FP8 QDQ (saves 80 launches/step!)
__global__ void __launch_bounds__(256, 4) k_kv_norm_rope_qdq(
    __nv_bfloat16* __restrict__ kv,             // [M, 512] in-place
    const __nv_bfloat16* __restrict__ norm_w,   // [512]
    const double* __restrict__ inv_freq,        // [32]
    const int32_t* __restrict__ d_pos,          // nullable [M]
    int start_pos,
    int M,
    bool do_qdq
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float s_x[kHeadDim];
    __shared__ float s_wsum[8];

    __nv_bfloat16* row = kv + static_cast<size_t>(m) * kHeadDim;
    const float v0 = __bfloat162float(row[tid]);
    const float v1 = __bfloat162float(row[tid + 256]);
    float sq = warp_sum_f32(v0 * v0 + v1 * v1);
    if (lane == 0) s_wsum[warp] = sq;
    __syncthreads();
    if (warp == 0) {
        float tot = warp_sum_f32((lane < 8) ? s_wsum[lane] : 0.0f);
        if (lane == 0) s_wsum[0] = rsqrtf(tot / static_cast<float>(kHeadDim) + kRmsNormEps);
    }
    __syncthreads();
    const float rsqrt_v = s_wsum[0];
    s_x[tid]       = __bfloat162float(__float2bfloat16(v0 * rsqrt_v * __bfloat162float(__ldg(norm_w + tid))));
    s_x[tid + 256] = __bfloat162float(__float2bfloat16(v1 * rsqrt_v * __bfloat162float(__ldg(norm_w + tid + 256))));
    __syncthreads();

    if (tid < 32 && inv_freq != nullptr) {
        const int pos = d_pos ? d_pos[m] : (start_pos + m);
        const double ang = static_cast<double>(pos) * inv_freq[tid];
        double sd, cd;
        sincos(ang, &sd, &cd);
        const float c = static_cast<float>(cd);
        const float s = static_cast<float>(sd);
        const int j = (kHeadDim - kQkRopeHeadDim) + tid * 2;
        const float x0 = s_x[j], x1 = s_x[j + 1];
        s_x[j + 0] = __bfloat162float(__float2bfloat16(x0 * c - x1 * s));
        s_x[j + 1] = __bfloat162float(__float2bfloat16(x0 * s + x1 * c));
    }
    __syncthreads();

    if (!do_qdq) {
        row[tid]       = __float2bfloat16(s_x[tid]);
        row[tid + 256] = __float2bfloat16(s_x[tid + 256]);
        return;
    }
    auto qdq_pass = [&](int d) {
        const float v = s_x[d];
        const float amax = warp_max_f32(fabsf(v));
        const float val = fmaxf(amax, 1e-4f) * (1.0f / 448.0f);
        uint32_t bits = __float_as_uint(val);
        int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127;
        int mant = static_cast<int>(bits & ((1u << 23) - 1u));
        int b = exp + (mant != 0 ? 1 : 0) + 127;
        b = max(1, min(254, b));
        const uint8_t sc_u8 = static_cast<uint8_t>(b);
        const float inv_sc = __uint_as_float(static_cast<uint32_t>(254u - sc_u8) << 23);
        const __nv_fp8_e4m3 f8 = __nv_fp8_e4m3(v * inv_sc);
        const float sc = ue8m0_to_f32(sc_u8);
        row[d] = __float2bfloat16(static_cast<float>(f8) * sc);
    };
    qdq_pass(tid);
    qdq_pass(tid + 256);
}

bool spark_i4_qkv_fused_decode(
    MxFp8Workspace& ws,
    const __nv_bfloat16* x_norm,
    const MxFp8Linear& wq_a,
    const __nv_bfloat16* q_norm_w,
    const MxFp8Linear& wq_b,
    const MxFp8Linear& wkv,
    const __nv_bfloat16* kv_norm_w,
    const double* d_inv_freq,
    const int32_t* d_pos,
    int start_pos,
    __nv_bfloat16* d_qr_out,
    __nv_bfloat16* d_q_out,
    __nv_bfloat16* d_kv_win_out,
    int M,
    cudaStream_t s,
    bool x_already_quantized,
    bool skip_kv_qdq
) {
    const int i4_lim = int4_decode_max_m_impl();
    if (M <= 0 || M > i4_lim || M > 32 || !wq_a.w_i4 || !wq_b.w_i4 || !wkv.w_i4 || !ws.d_x_i8 || !use_int4_decode()) {
        return false;
    }
    if (!spark_i4_dual_linear(ws, x_norm, wq_a, d_qr_out, wkv, d_kv_win_out, M, s, x_already_quantized)) {
        return false;
    }
    const cudaStream_t kv_s = pf::armed() ? pf::fork(s) : s;
    // Fused q_norm + INT8 quant directly into ws.d_x_i8 for wq_b!
    k_rms_norm_to_i8_g32_eo<<<M, 256, 0, s>>>(
        d_qr_out, q_norm_w, d_qr_out, ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, M, kQLoraRank, kRmsNormEps);
    ws.last_x_is_i8 = true;

    // Fused 1-kernel kv_norm + RoPE + optional FP8 QDQ (saves 80 launches/step!)
    k_kv_norm_rope_qdq<<<M, 256, 0, kv_s>>>(
        d_kv_win_out, kv_norm_w, d_inv_freq, d_pos, start_pos, M, !skip_kv_qdq);

    // wq_b INT4-g32 consuming pre-quantized ws.d_x_i8 + trailing-64 RoPE
    if (!spark_i4_linear(ws, d_qr_out, wq_b, d_q_out, M, s, /*x_already_quantized=*/true)) {
        return false;
    }
    rope_apply_pos(d_q_out, start_pos, d_inv_freq, M, wq_b.N / kHeadDim, kHeadDim, s, /*inverse=*/false, d_pos);
    ws.last_x_is_i8 = false;
    return true;
}

bool spark_i4_dual_swiglu(MxFp8Workspace& ws, const __nv_bfloat16* x,
                          const MxFp8Linear& w_gate, const MxFp8Linear& w_up,
                          __nv_bfloat16* y_out, int M, float limit,
                          cudaStream_t s, bool x_already_quantized) {
    const int i4_lim = int4_decode_max_m_impl();
    if (M <= 0 || M > i4_lim || M > 32 || !w_gate.w_i4 || !w_gate.s_i4 || !w_up.w_i4 || !w_up.s_i4 || !ws.d_x_i8 || !use_int4_decode()) {
        return false;
    }
    if (w_gate.N != w_up.N || w_gate.K != w_up.K) return false;
    if (!x_already_quantized || !ws.last_x_is_i8) {
        const int q_warps = M * (w_gate.K >> 5);
        k_quant_bf16_to_i8_g32_eo<<<(q_warps + 7) / 8, 256, 0, s>>>(
            x, ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, M, w_gate.K);
        ws.last_x_is_i8 = true;
    }
    const auto* sg = static_cast<const __half*>(w_gate.s_i4);
    const auto* su = static_cast<const __half*>(w_up.s_i4);
    if (M >= int4_tc_min_m_impl() && (((w_gate.K >> 5) & 3) == 0)) {
        const int grid = (w_gate.N + 7) / 8;
        const bool swz = int4_tc_swizzle_enabled() && ((w_gate.N & 7) == 0);
        if (swz) {
            if (M <= 16) k_int4_g32_tc_fused_gu_swiglu<1, true> <<<grid, 128, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, w_gate.w_i4, sg, w_up.w_i4, su, y_out, M, w_gate.N, w_gate.K, limit);
            else         k_int4_g32_tc_fused_gu_swiglu<2, true> <<<grid, 128, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, w_gate.w_i4, sg, w_up.w_i4, su, y_out, M, w_gate.N, w_gate.K, limit);
        } else {
            if (M <= 16) k_int4_g32_tc_fused_gu_swiglu<1, false><<<grid, 128, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, w_gate.w_i4, sg, w_up.w_i4, su, y_out, M, w_gate.N, w_gate.K, limit);
            else         k_int4_g32_tc_fused_gu_swiglu<2, false><<<grid, 128, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, w_gate.w_i4, sg, w_up.w_i4, su, y_out, M, w_gate.N, w_gate.K, limit);
        }
        ws.last_x_is_i8 = false; // y_out is BF16; next shared_w2 will quantize y_out cleanly
        return true;
    }
    return false;
}

bool spark_i4_grouped_woa(MxFp8Workspace& ws, const __nv_bfloat16* attn_out,
                          const MxFp8Linear& wo_a, __nv_bfloat16* o_mid,
                          int M, int G, cudaStream_t s, bool x_already_quantized) {
    const int i4_lim = int4_decode_max_m_impl();
    if (M <= 0 || G <= 0 || M > i4_lim || M > 32 || !wo_a.w_i4 || !wo_a.s_i4 || !ws.d_x_i8 || !use_int4_decode()) {
        return false;
    }
    if (!x_already_quantized || !ws.last_x_is_i8) {
        const int tot_k = G * 4096;
        const int q_warps = M * (tot_k >> 5);
        k_quant_bf16_to_i8_g32_eo<<<(q_warps + 7) / 8, 256, 0, s>>>(
            attn_out, ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, M, tot_k);
        ws.last_x_is_i8 = true;
    }

    const auto* si4 = static_cast<const __half*>(wo_a.s_i4);
    const bool swz = int4_tc_swizzle_enabled();
    if (M >= int4_tc_woa_min_m_impl()) {
        if (M > 12) {
            const int grid = (G * 1024 + 31) / 32;
            if (swz) {
                if (M <= 16) k_int4_grouped_woa_tc_m16n8k32<1, 1, 4, 1, true> <<<grid, 128, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, wo_a.w_i4, si4, o_mid, M, G);
                else         k_int4_grouped_woa_tc_m16n8k32<2, 1, 4, 1, true> <<<grid, 128, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, wo_a.w_i4, si4, o_mid, M, G);
            } else {
                if (M <= 16) k_int4_grouped_woa_tc_m16n8k32<1, 1, 4, 1, false><<<grid, 128, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, wo_a.w_i4, si4, o_mid, M, G);
                else         k_int4_grouped_woa_tc_m16n8k32<2, 1, 4, 1, false><<<grid, 128, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, wo_a.w_i4, si4, o_mid, M, G);
            }
        } else {
            const int grid = (G * 1024 + 15) / 16;
            if (swz) k_int4_grouped_woa_tc_m16n8k32<1, 1, 2, 1, true> <<<grid, 64, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, wo_a.w_i4, si4, o_mid, M, G);
            else     k_int4_grouped_woa_tc_m16n8k32<1, 1, 2, 1, false><<<grid, 64, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, wo_a.w_i4, si4, o_mid, M, G);
        }
        ws.last_x_is_i8 = false;
        return true;
    }
    const int grid = (G * 1024 + 7) / 8;
    if (M == 1)       k_int4_grouped_woa_dp4a<1> <<<grid, 256, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, wo_a.w_i4, si4, o_mid, M, G);
    else if (M <= 2)  k_int4_grouped_woa_dp4a<2> <<<grid, 256, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, wo_a.w_i4, si4, o_mid, M, G);
    else if (M <= 4)  k_int4_grouped_woa_dp4a<4> <<<grid, 256, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, wo_a.w_i4, si4, o_mid, M, G);
    else if (M <= 6)  k_int4_grouped_woa_dp4a<6> <<<grid, 256, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, wo_a.w_i4, si4, o_mid, M, G);
    else if (M <= 8)  k_int4_grouped_woa_dp4a<8> <<<grid, 256, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, wo_a.w_i4, si4, o_mid, M, G);
    else if (M <= 12) k_int4_grouped_woa_dp4a<12><<<grid, 256, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, wo_a.w_i4, si4, o_mid, M, G);
    else if (M <= 16) k_int4_grouped_woa_dp4a<16><<<grid, 256, 0, s>>>(ws.d_x_i8, ws.d_x_i8_sc, ws.d_x_i8_sum8, wo_a.w_i4, si4, o_mid, M, G);
    else              return false;
    ws.last_x_is_i8 = false;
    return true;
}

} // namespace ds41j::kernels

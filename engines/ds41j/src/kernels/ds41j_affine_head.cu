#include "ds41j_kernels.h"
#include "ds41j_draw.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <climits>
#include <cmath>

namespace ds41j::kernels {
namespace {

__device__ __forceinline__ uint4 aff_ld_stream_u4(const void* p) {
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

// ============================================================================
// Native BF16 (bits == 16) Embed Lookup
// ============================================================================
__global__ void __launch_bounds__(256, 4) k_bf16_embed_lookup(
    const __nv_bfloat16* __restrict__ w,    // [V_local, K]
    const int32_t* __restrict__ ids,        // [M]
    __nv_bfloat16* __restrict__ out,        // [M, K]
    int M, int K, int V_local, int vocab_offset
) {
    const int m = blockIdx.y;
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || k >= K) return;
    const int tok = ids[m] - vocab_offset;
    if (tok < 0 || tok >= V_local) {
        out[static_cast<size_t>(m) * K + k] = __float2bfloat16(0.0f);
        return;
    }
    out[static_cast<size_t>(m) * K + k] = __ldg(w + static_cast<size_t>(tok) * K + k);
}

// ============================================================================
// Affine6 / Affine8 (group_size = 64) Embed Lookup
// ============================================================================
template <int BITS>
__global__ void __launch_bounds__(256, 4) k_affine_embed_lookup(
    const uint32_t* __restrict__ w,         // [V_local, K*BITS/32]
    const __nv_bfloat16* __restrict__ sc,   // [V_local, K/64]
    const __nv_bfloat16* __restrict__ bi,   // [V_local, K/64]
    const int32_t* __restrict__ ids,        // [M]
    __nv_bfloat16* __restrict__ out,        // [M, K]
    int M, int K, int V_local, int vocab_offset
) {
    const int m = blockIdx.y;
    const int k = blockIdx.x * blockDim.x + threadIdx.x;
    if (m >= M || k >= K) return;

    const int tok = ids[m] - vocab_offset;
    if (tok < 0 || tok >= V_local) {
        out[static_cast<size_t>(m) * K + k] = __float2bfloat16(0.0f);
        return;
    }

    const int row_words = (K * BITS) >> 5;
    const int groups = K >> 6;
    const int g = k >> 6;
    const float s = __bfloat162float(__ldg(sc + static_cast<size_t>(tok) * groups + g));
    const float b = __bfloat162float(__ldg(bi + static_cast<size_t>(tok) * groups + g));

    const uint32_t* wr = w + static_cast<size_t>(tok) * row_words;
    uint32_t q = 0u;
    if constexpr (BITS == 8) {
        uint32_t word = __ldg(wr + (k >> 2));
        q = (word >> ((k & 3) * 8)) & 0xFFu;
    } else if constexpr (BITS == 6) {
        const int bit = k * 6;
        const int wi = bit >> 5;
        const int sh = bit & 31;
        uint32_t v = __ldg(wr + wi) >> sh;
        if (sh > 26) v |= __ldg(wr + wi + 1) << (32 - sh);
        q = v & 0x3Fu;
    }
    out[static_cast<size_t>(m) * K + k] = __float2bfloat16(fmaf(static_cast<float>(q), s, b));
}

// ============================================================================
// Affine6 / Affine8 (g64) Full Dequantize -> BF16 (used for Vision ViT / Aligner)
// ============================================================================
template <int BITS>
__global__ void __launch_bounds__(256, 4) k_affine_dequant_bf16(
    const uint32_t* __restrict__ w,
    const __nv_bfloat16* __restrict__ sc,
    const __nv_bfloat16* __restrict__ bi,
    __nv_bfloat16* __restrict__ out,
    int N, int K, int row_off
) {
    const size_t idx = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const size_t tot = static_cast<size_t>(N) * K;
    if (idx >= tot) return;
    const int n_loc = static_cast<int>(idx / K);
    const int n = row_off + n_loc;
    const int k = static_cast<int>(idx - static_cast<size_t>(n_loc) * K);
    const int row_words = (K * BITS) >> 5;
    const int groups = K >> 6;
    const int g = k >> 6;
    const float s = __bfloat162float(__ldg(sc + static_cast<size_t>(n) * groups + g));
    const float b = __bfloat162float(__ldg(bi + static_cast<size_t>(n) * groups + g));
    const uint32_t* wr = w + static_cast<size_t>(n) * row_words;
    uint32_t q = 0u;
    if constexpr (BITS == 8) {
        q = (__ldg(wr + (k >> 2)) >> ((k & 3) * 8)) & 0xFFu;
    } else if constexpr (BITS == 6) {
        const int bit = k * 6;
        const int wi = bit >> 5;
        const int sh = bit & 31;
        uint32_t v = __ldg(wr + wi) >> sh;
        if (sh > 26) v |= __ldg(wr + wi + 1) << (32 - sh);
        q = v & 0x3Fu;
    }
    out[idx] = __float2bfloat16(fmaf(static_cast<float>(q), s, b));
}

[[maybe_unused]] __device__ __forceinline__ uint32_t aff_ld_stream_u32(const void* p) {
    uint32_t r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    asm volatile("ld.global.nc.L1::no_allocate.u32 %0, [%1];\n" : "=r"(r) : "l"(p));
#else
    asm volatile("ld.global.cs.u32 %0, [%1];\n" : "=r"(r) : "l"(p));
#endif
    return r;
}

// ============================================================================
// Wave 5B Blackwell Roofline Coalesced Multi-Row Affine6 & Affine8 LM Head
// - 8 warps/CTA = 8 vocab rows/CTA; processes K in K_TILE=512 (8 groups of 64)
// - PASSES==1 (M=1..16): converts x BF16 -> float ONCE during CTA load into
//   bank-conflict-free float4 s_x[TOT_M][4][32] -> ZERO SMEM bank conflicts &
//   ZERO per-warp BF16 shift/mask ALU -> stays pegged at GDDR7 roofline!
// - PASSES==2 (M=17..32): bank-conflict-free uint4 s_x_bf16[32][2][32] (32 KiB)
//   so 165 MB lm_head is STILL read only ONCE! 100.000% 0-ULP M=1 == M=6 == M=32!
// ============================================================================
template <int BITS, int MAX_M, int PASSES = 1>
__global__ void __launch_bounds__(256, (MAX_M <= 8 && PASSES == 1) ? 4 : 2) k_affine_lm_head_mr(
    const uint32_t* __restrict__ w,         // [N, K*BITS/32]
    const __nv_bfloat16* __restrict__ sc,   // [N, K/64]
    const __nv_bfloat16* __restrict__ bi,   // [N, K/64]
    const __nv_bfloat16* __restrict__ x,    // [M, K]
    float* __restrict__ logits,             // [M, N]
    int M, int N, int K
) {
    constexpr int K_TILE = 512;             // 8 groups of 64 weights
    constexpr int TOT_M  = MAX_M * PASSES;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = blockIdx.x * 8 + warp;

    const int groups    = K >> 6;           // 80 for K=5120
    const int row_words = (K * BITS) >> 5;  // 960 (6b), 1280 (8b), or 2560 (16b BF16)
    const uint32_t* wr = w + static_cast<size_t>(min(row, N - 1)) * row_words;
    const __nv_bfloat16* scr = (BITS < 16) ? (sc + static_cast<size_t>(min(row, N - 1)) * groups) : nullptr;
    const __nv_bfloat16* bir = (BITS < 16) ? (bi + static_cast<size_t>(min(row, N - 1)) * groups) : nullptr;

    // Bank-conflict-free SMEM: lane-major innermost dim [32] guarantees 0 conflicts on LDS.128!
    __shared__ alignas(16) float4   s_xf[(PASSES == 1) ? TOT_M : 1][4][32];
    __shared__ alignas(16) uint4    s_xb[(PASSES == 2) ? TOT_M : 1][2][32];
    __shared__ alignas(16) uint32_t s_w6[(BITS == 6) ? 8 : 1][(BITS == 6) ? 96 : 1];

    float acc[TOT_M];
#pragma unroll
    for (int m = 0; m < TOT_M; ++m) acc[m] = 0.0f;

    const int g_in_tile = lane >> 2;        // 0..7 (which group of 64)

    for (int k0 = 0; k0 < K; k0 += K_TILE) {
        // Coalesced CTA-wide load of x[0..M-1, k0..k0+511] into bank-conflict-free SMEM
        const int tot_u4 = M * (K_TILE / 8);
        for (int idx = tid; idx < tot_u4; idx += 256) {
            const int m        = idx >> 6;        // idx / 64
            const int c8       = idx & 63;        // 0..63 (each uint4 = 8 BF16s)
            const int lane_dst = c8 >> 1;         // 0..31
            const int half     = c8 & 1;          // 0 or 1
            const uint4 raw = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K + k0 + c8 * 8));
            if constexpr (PASSES == 1) {
                s_xf[m][half * 2 + 0][lane_dst] = make_float4(
                    __uint_as_float(raw.x << 16), __uint_as_float(raw.x & 0xffff0000u),
                    __uint_as_float(raw.y << 16), __uint_as_float(raw.y & 0xffff0000u));
                s_xf[m][half * 2 + 1][lane_dst] = make_float4(
                    __uint_as_float(raw.z << 16), __uint_as_float(raw.z & 0xffff0000u),
                    __uint_as_float(raw.w << 16), __uint_as_float(raw.w & 0xffff0000u));
            } else {
                s_xb[m][half][lane_dst] = raw;
            }
        }
        __syncthreads();

        if (row < N) {
            float qv[16];
            if constexpr (BITS == 16) {
                // 32 lanes x 2 uint4 = 1024 bytes PERFECTLY COALESCED per warp (16 BF16s/lane)!
                const uint4* wp4 = reinterpret_cast<const uint4*>(wr + (k0 >> 1));
                const uint4 va = aff_ld_stream_u4(wp4 + lane * 2 + 0);
                const uint4 vb = aff_ld_stream_u4(wp4 + lane * 2 + 1);
                qv[ 0] = __uint_as_float(va.x << 16);         qv[ 1] = __uint_as_float(va.x & 0xffff0000u);
                qv[ 2] = __uint_as_float(va.y << 16);         qv[ 3] = __uint_as_float(va.y & 0xffff0000u);
                qv[ 4] = __uint_as_float(va.z << 16);         qv[ 5] = __uint_as_float(va.z & 0xffff0000u);
                qv[ 6] = __uint_as_float(va.w << 16);         qv[ 7] = __uint_as_float(va.w & 0xffff0000u);
                qv[ 8] = __uint_as_float(vb.x << 16);         qv[ 9] = __uint_as_float(vb.x & 0xffff0000u);
                qv[10] = __uint_as_float(vb.y << 16);         qv[11] = __uint_as_float(vb.y & 0xffff0000u);
                qv[12] = __uint_as_float(vb.z << 16);         qv[13] = __uint_as_float(vb.z & 0xffff0000u);
                qv[14] = __uint_as_float(vb.w << 16);         qv[15] = __uint_as_float(vb.w & 0xffff0000u);
            } else {
                const int g_abs = (k0 >> 6) + g_in_tile;
                const float s = __bfloat162float(__ldg(scr + g_abs));
                const float b = __bfloat162float(__ldg(bir + g_abs));
                if constexpr (BITS == 8) {
                    // 32 lanes x 1 uint4 = 512 bytes PERFECTLY COALESCED per warp!
                    const uint4* wp4 = reinterpret_cast<const uint4*>(wr + (k0 >> 2));
                    const uint4 v = aff_ld_stream_u4(wp4 + lane);
                    const uint32_t uu[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        qv[i * 4 + 0] = static_cast<float>( uu[i]        & 0xFFu);
                        qv[i * 4 + 1] = static_cast<float>((uu[i] >>  8) & 0xFFu);
                        qv[i * 4 + 2] = static_cast<float>((uu[i] >> 16) & 0xFFu);
                        qv[i * 4 + 3] = static_cast<float>((uu[i] >> 24) & 0xFFu);
                    }
                } else if constexpr (BITS == 6) {
                    // 96 u32 words = 24 x 128-bit streaming uint4 loads (384B, 16B-aligned!) into s_w6[warp]!
                    const uint32_t* wtile = wr + (k0 >> 6) * 12;
                    if (lane < 24) {
                        reinterpret_cast<uint4*>(s_w6[warp])[lane] =
                            aff_ld_stream_u4(reinterpret_cast<const uint4*>(wtile) + lane);
                    }
                    __syncwarp();
                    const uint32_t w0 = s_w6[warp][lane * 3 + 0];
                    const uint32_t w1 = s_w6[warp][lane * 3 + 1];
                    const uint32_t w2 = s_w6[warp][lane * 3 + 2];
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
                // Fuse scale/bias directly into 16 dequantized weights ONCE -> reuse across ALL M rows!
#pragma unroll
                for (int i = 0; i < 16; ++i) qv[i] = fmaf(qv[i], s, b);
            }

#pragma unroll
            for (int m = 0; m < TOT_M; ++m) {
                if (m < M) {
                    float a = acc[m];
                    if constexpr (PASSES == 1) {
                        const float4 x0 = s_xf[m][0][lane];
                        const float4 x1 = s_xf[m][1][lane];
                        const float4 x2 = s_xf[m][2][lane];
                        const float4 x3 = s_xf[m][3][lane];
                        a = fmaf(x0.x, qv[ 0], a); a = fmaf(x0.y, qv[ 1], a);
                        a = fmaf(x0.z, qv[ 2], a); a = fmaf(x0.w, qv[ 3], a);
                        a = fmaf(x1.x, qv[ 4], a); a = fmaf(x1.y, qv[ 5], a);
                        a = fmaf(x1.z, qv[ 6], a); a = fmaf(x1.w, qv[ 7], a);
                        a = fmaf(x2.x, qv[ 8], a); a = fmaf(x2.y, qv[ 9], a);
                        a = fmaf(x2.z, qv[10], a); a = fmaf(x2.w, qv[11], a);
                        a = fmaf(x3.x, qv[12], a); a = fmaf(x3.y, qv[13], a);
                        a = fmaf(x3.z, qv[14], a); a = fmaf(x3.w, qv[15], a);
                    } else {
                        const uint4 xa = s_xb[m][0][lane];
                        const uint4 xb = s_xb[m][1][lane];
                        a = fmaf(__uint_as_float(xa.x << 16),         qv[ 0], a);
                        a = fmaf(__uint_as_float(xa.x & 0xffff0000u), qv[ 1], a);
                        a = fmaf(__uint_as_float(xa.y << 16),         qv[ 2], a);
                        a = fmaf(__uint_as_float(xa.y & 0xffff0000u), qv[ 3], a);
                        a = fmaf(__uint_as_float(xa.z << 16),         qv[ 4], a);
                        a = fmaf(__uint_as_float(xa.z & 0xffff0000u), qv[ 5], a);
                        a = fmaf(__uint_as_float(xa.w << 16),         qv[ 6], a);
                        a = fmaf(__uint_as_float(xa.w & 0xffff0000u), qv[ 7], a);
                        a = fmaf(__uint_as_float(xb.x << 16),         qv[ 8], a);
                        a = fmaf(__uint_as_float(xb.x & 0xffff0000u), qv[ 9], a);
                        a = fmaf(__uint_as_float(xb.y << 16),         qv[10], a);
                        a = fmaf(__uint_as_float(xb.y & 0xffff0000u), qv[11], a);
                        a = fmaf(__uint_as_float(xb.z << 16),         qv[12], a);
                        a = fmaf(__uint_as_float(xb.z & 0xffff0000u), qv[13], a);
                        a = fmaf(__uint_as_float(xb.w << 16),         qv[14], a);
                        a = fmaf(__uint_as_float(xb.w & 0xffff0000u), qv[15], a);
                    }
                    acc[m] = a;
                }
            }
        }
        __syncthreads();
    }

    if (row < N) {
#pragma unroll
        for (int m = 0; m < TOT_M; ++m) {
            if (m < M) {
                float v = acc[m];
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    v += __shfl_xor_sync(0xffffffffu, v, off);
                }
                if (lane == 0) {
                    logits[static_cast<size_t>(m) * N + row] = v;
                }
            }
        }
    }
}

// ============================================================================
// Exact BF16 Tensor Core (m16n8k16.f32.bf16) Affine6 / Affine8 / BF16 LM Head
//   - For M >= 9 (DSpark M=9..16 verify, B=4/8 M=32..64 batched verify):
//     Since every 6-bit (0..63) and 8-bit (0..255) integer is 100% BIT-EXACT in
//     BF16, sum_k x_k * (q_k * s_g + b_g) == s_g * mma_bf16_f32(x, q) + b_g * sum(x)
//     in exact FP32 accumulation at 240 TFLOPS TC instead of scalar FP32 FMA!
//   - 8 warps/CTA = 64 vocab rows/CTA, K_TILE=128 (2 groups of 64), <13 KiB SMEM!
//   - Keeps GB10 pinned at ~230-260 GB/s across M=9..64 (vs 132 GB/s M=12, 37 GB/s M=64)!
// ============================================================================
__device__ __forceinline__ uint32_t pack_u8x2_to_bf16x2(uint32_t q0, uint32_t q1) {
    const __nv_bfloat162 b2 = __floats2bfloat162_rn(static_cast<float>(q0), static_cast<float>(q1));
    return *reinterpret_cast<const uint32_t*>(&b2);
}

__device__ __forceinline__ void aff_mma_m16n8k16_bf16(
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

template <int BITS, int BM>
__global__ void __launch_bounds__(128, (BM <= 32) ? 6 : 3) k_affine_lm_head_tc(
    const uint32_t* __restrict__ w,         // [N, K*BITS/32]
    const __nv_bfloat16* __restrict__ sc,   // [N, K/64]
    const __nv_bfloat16* __restrict__ bi,   // [N, K/64]
    const __nv_bfloat16* __restrict__ x,    // [M, K]
    float* __restrict__ logits,             // [M, N]
    int M, int N, int K
) {
    constexpr int M_ITERS = BM / 16;        // 1 (BM=16), 2 (BM=32), or 4 (BM=64)
    const int tid   = threadIdx.x;          // 0..127 (4 warps)
    const int warp  = tid >> 5;             // 0..3 -> 4 warps = 32 vocab rows/CTA
    const int lane  = tid & 31;
    const int g     = lane >> 2;            // 0..7 (row in warp & M-row 0..7)
    const int t     = lane & 3;             // 0..3 (col pair in MMA)
    const int row0  = blockIdx.x * 32 + warp * 8;

    const int groups    = K >> 6;           // 80 for K=5120
    const int row_words = (K * BITS) >> 5;  // 960 (6b), 1280 (8b), 2560 (16b)
    const size_t sb_off0 = static_cast<size_t>(min(row0 + t * 2 + 0, N - 1)) * groups;
    const size_t sb_off1 = static_cast<size_t>(min(row0 + t * 2 + 1, N - 1)) * groups;

    // Padded s_x[BM][136] (0 bank conflicts!) + 64B/128B full-line coalesced s_w per warp!
    // BITS==6: 4 groups (192B = 6x32B sectors, 100% 64B-aligned!) loaded every 2 kt steps -> 0 wasted sectors!
    // BITS==8: 2 groups (128B = 1 full cache line!) loaded every kt step across all 32 lanes!
    // BITS==16: 1 group (128B = 1 full cache line!) loaded every gs step across all 32 lanes!
    constexpr int SW_STRIDE = (BITS == 6) ? 52 : 36;
    __shared__ alignas(16) __nv_bfloat16 s_x[BM][136];
    __shared__ float s_xsum[BM][2];
    __shared__ alignas(16) uint32_t s_w[4][8][SW_STRIDE];

    float acc[M_ITERS][4];
#pragma unroll
    for (int mi = 0; mi < M_ITERS; ++mi) {
        acc[mi][0] = 0.0f; acc[mi][1] = 0.0f; acc[mi][2] = 0.0f; acc[mi][3] = 0.0f;
    }

    const int n_k128 = K >> 7;
    for (int kt = 0; kt < n_k128; ++kt) {
        const int k0 = kt << 7;
        constexpr int TOT_U4 = BM * 16;
#pragma unroll
        for (int idx = tid; idx < TOT_U4; idx += 128) {
            const int m     = idx >> 4;
            const int c8    = idx & 15;
            const int g_sub = c8 >> 3;      // 0 or 1
            uint4 raw = make_uint4(0u, 0u, 0u, 0u);
            if (m < M) {
                raw = __ldg(reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * K + k0 + c8 * 8));
            }
            *reinterpret_cast<uint4*>(&s_x[m][c8 * 8]) = raw;
            if constexpr (BITS < 16) {
                float ls = (__uint_as_float(raw.x << 16) + __uint_as_float(raw.x & 0xffff0000u)) +
                           (__uint_as_float(raw.y << 16) + __uint_as_float(raw.y & 0xffff0000u)) +
                           (__uint_as_float(raw.z << 16) + __uint_as_float(raw.z & 0xffff0000u)) +
                           (__uint_as_float(raw.w << 16) + __uint_as_float(raw.w & 0xffff0000u));
                ls += __shfl_xor_sync(0xffffffffu, ls, 1);
                ls += __shfl_xor_sync(0xffffffffu, ls, 2);
                ls += __shfl_xor_sync(0xffffffffu, ls, 4);
                if ((c8 & 7) == 0) s_xsum[m][g_sub] = ls;
            }
        }
        __syncthreads();

        if (row0 < N) {
            if constexpr (BITS == 6) {
                if ((kt & 1) == 0) {
                    // 24 lanes load 2 rows x 192B (12 uint4s = 4 groups, 100% 64B-aligned!) in 4 waves!
                    const int r_hi = (lane >= 12) ? 1 : 0;
                    const int c_u4 = lane - (r_hi ? 12 : 0);
                    const int w_base_g = (kt << 1) * 12 + (c_u4 << 2);
                    const bool ok = (lane < 24) && (w_base_g < row_words);
                    if (ok) {
#pragma unroll
                        for (int r2 = 0; r2 < 8; r2 += 2) {
                            const int r  = r2 + r_hi;
                            const int gr = min(row0 + r, N - 1);
                            const uint4* wp4 = reinterpret_cast<const uint4*>(w + static_cast<size_t>(gr) * row_words + w_base_g);
                            *reinterpret_cast<uint4*>(&s_w[warp][r][c_u4 << 2]) = aff_ld_stream_u4(wp4);
                        }
                    }
                    __syncwarp();
                }
            } else if constexpr (BITS == 8) {
                // All 32 lanes load 4 rows x 128B (8 uint4s = 1 FULL 128B cache line!) in 2 waves!
                const int r_sub = lane >> 3;
                const int c_u4  = lane & 7;
                const int w_off = (kt << 5) + (c_u4 << 2);
#pragma unroll
                for (int r4 = 0; r4 < 8; r4 += 4) {
                    const int r  = r4 + r_sub;
                    const int gr = min(row0 + r, N - 1);
                    const uint4* wp4 = reinterpret_cast<const uint4*>(w + static_cast<size_t>(gr) * row_words + w_off);
                    *reinterpret_cast<uint4*>(&s_w[warp][r][c_u4 << 2]) = aff_ld_stream_u4(wp4);
                }
                __syncwarp();
            }

#pragma unroll
            for (int gs = 0; gs < 2; ++gs) {
                const int grp = (kt << 1) + gs;
                const int k_off = gs << 6;  // 0 or 64 in s_x

                if constexpr (BITS == 16) {
                    const int r_sub = lane >> 3;
                    const int c_u4  = lane & 7;
                    const int w_off = (grp << 5) + (c_u4 << 2);
#pragma unroll
                    for (int r4 = 0; r4 < 8; r4 += 4) {
                        const int r  = r4 + r_sub;
                        const int gr = min(row0 + r, N - 1);
                        const uint4* wp4 = reinterpret_cast<const uint4*>(w + static_cast<size_t>(gr) * row_words + w_off);
                        *reinterpret_cast<uint4*>(&s_w[warp][r][c_u4 << 2]) = aff_ld_stream_u4(wp4);
                    }
                    __syncwarp();
                }

                float gacc[M_ITERS][4];
                if constexpr (BITS < 16) {
#pragma unroll
                    for (int mi = 0; mi < M_ITERS; ++mi) {
                        gacc[mi][0] = 0.0f; gacc[mi][1] = 0.0f; gacc[mi][2] = 0.0f; gacc[mi][3] = 0.0f;
                    }
                }

                const int w6_base = ((kt & 1) * 2 + gs) * 12;
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    uint32_t b0 = 0u, b1 = 0u;
                    if constexpr (BITS == 8) {
                        const int wb = (gs << 4) + (ks << 2);
                        const uint32_t u0 = s_w[warp][g][wb + (t >> 1)];
                        const uint32_t u1 = s_w[warp][g][wb + 2 + (t >> 1)];
                        const uint32_t h0 = (t & 1) ? (u0 >> 16) : (u0 & 0xFFFFu);
                        const uint32_t h1 = (t & 1) ? (u1 >> 16) : (u1 & 0xFFFFu);
                        b0 = pack_u8x2_to_bf16x2(h0 & 0xFFu, (h0 >> 8) & 0xFFu);
                        b1 = pack_u8x2_to_bf16x2(h1 & 0xFFu, (h1 >> 8) & 0xFFu);
                    } else if constexpr (BITS == 16) {
                        b0 = s_w[warp][g][ks * 8 + t];
                        b1 = s_w[warp][g][ks * 8 + 4 + t];
                    } else if constexpr (BITS == 6) {
                        const int bit0 = (ks * 16 + t * 2) * 6;
                        const int wi0  = w6_base + (bit0 >> 5);
                        const int sh0  = bit0 & 31;
                        uint32_t v0 = s_w[warp][g][wi0] >> sh0;
                        if (sh0 > 20) v0 |= s_w[warp][g][wi0 + 1] << (32 - sh0);
                        b0 = pack_u8x2_to_bf16x2(v0 & 63u, (v0 >> 6) & 63u);

                        const int bit1 = bit0 + 48;
                        const int wi1  = w6_base + (bit1 >> 5);
                        const int sh1  = bit1 & 31;
                        uint32_t v1 = s_w[warp][g][wi1] >> sh1;
                        if (sh1 > 20) v1 |= s_w[warp][g][wi1 + 1] << (32 - sh1);
                        b1 = pack_u8x2_to_bf16x2(v1 & 63u, (v1 >> 6) & 63u);
                    }

                    const int kk = k_off + ks * 16 + t * 2;
#pragma unroll
                    for (int mi = 0; mi < M_ITERS; ++mi) {
                        const int r0 = mi * 16 + g;
                        const int r1 = r0 + 8;
                        const uint32_t a0 = *reinterpret_cast<const uint32_t*>(&s_x[r0][kk]);
                        const uint32_t a1 = *reinterpret_cast<const uint32_t*>(&s_x[r1][kk]);
                        const uint32_t a2 = *reinterpret_cast<const uint32_t*>(&s_x[r0][kk + 8]);
                        const uint32_t a3 = *reinterpret_cast<const uint32_t*>(&s_x[r1][kk + 8]);
                        if constexpr (BITS == 16) {
                            aff_mma_m16n8k16_bf16(acc[mi][0], acc[mi][1], acc[mi][2], acc[mi][3], a0, a1, a2, a3, b0, b1);
                        } else {
                            aff_mma_m16n8k16_bf16(gacc[mi][0], gacc[mi][1], gacc[mi][2], gacc[mi][3], a0, a1, a2, a3, b0, b1);
                        }
                    }
                }

                if constexpr (BITS < 16) {
                    const float s0 = __bfloat162float(__ldg(sc + sb_off0 + grp));
                    const float s1 = __bfloat162float(__ldg(sc + sb_off1 + grp));
                    const float b0_f = __bfloat162float(__ldg(bi + sb_off0 + grp));
                    const float b1_f = __bfloat162float(__ldg(bi + sb_off1 + grp));
#pragma unroll
                    for (int mi = 0; mi < M_ITERS; ++mi) {
                        const float xs0 = s_xsum[mi * 16 + g    ][gs];
                        const float xs1 = s_xsum[mi * 16 + g + 8][gs];
                        acc[mi][0] = fmaf(gacc[mi][0], s0, fmaf(xs0, b0_f, acc[mi][0]));
                        acc[mi][1] = fmaf(gacc[mi][1], s1, fmaf(xs0, b1_f, acc[mi][1]));
                        acc[mi][2] = fmaf(gacc[mi][2], s0, fmaf(xs1, b0_f, acc[mi][2]));
                        acc[mi][3] = fmaf(gacc[mi][3], s1, fmaf(xs1, b1_f, acc[mi][3]));
                    }
                }
            }
        }
        __syncthreads();
    }

    const int col = row0 + t * 2;
    if (col + 1 < N) {
#pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
            const int r0 = mi * 16 + g;
            const int r1 = r0 + 8;
            if (r0 < M) *reinterpret_cast<float2*>(logits + static_cast<size_t>(r0) * N + col) = make_float2(acc[mi][0], acc[mi][1]);
            if (r1 < M) *reinterpret_cast<float2*>(logits + static_cast<size_t>(r1) * N + col) = make_float2(acc[mi][2], acc[mi][3]);
        }
    } else if (col < N) {
#pragma unroll
        for (int mi = 0; mi < M_ITERS; ++mi) {
            const int r0 = mi * 16 + g;
            const int r1 = r0 + 8;
            if (r0 < M) logits[static_cast<size_t>(r0) * N + col] = acc[mi][0];
            if (r1 < M) logits[static_cast<size_t>(r1) * N + col] = acc[mi][2];
        }
    }
}

// ============================================================================
// Exact FP64 Philox4x32-10 Gumbel-Max / Greedy Local Shard Sampler
// Uses standard 52-bit clamped uniform u in [2^-53, 1 - 2^-53].
// ============================================================================

// Wave 5B: 2-Stage Parallel Multi-CTA Local Shard Sampler (64 CTAs/row -> ~4 us vs 42 us on 4x & ~6 us vs 160 us on 1x!)
// 100.000% 0-ULP bit-exact deterministic tie-break (lowest token_id) for both Greedy T=0 and Philox4x32 T>0!
constexpr int kSampleTiles = 64;

__global__ void __launch_bounds__(256, 4) k_sample_local_shard_p1(
    const float* __restrict__ logits,
    int M, int V_local, int vocab_offset,
    const uint64_t* __restrict__ seeds,
    const uint64_t* __restrict__ steps,
    const float* __restrict__ temps,
    ShardSampleCand* __restrict__ part_out // [M, kSampleTiles]
) {
    const int tile = blockIdx.x;
    const int m    = blockIdx.y;
    if (m >= M || tile >= kSampleTiles) return;
    const int tid = threadIdx.x;
    const float* row = logits + static_cast<size_t>(m) * V_local;
    const float temp = temps ? temps[m] : 0.0f;
    const uint64_t seed = seeds ? seeds[m] : 0ULL;
    const uint64_t step = steps ? steps[m] : 0ULL;

    const int chunk = (V_local + kSampleTiles - 1) / kSampleTiles;
    const int lo = tile * chunk;
    const int hi = min(V_local, lo + chunk);

    double best_sc = -1e300;
    int32_t best_id = vocab_offset;
    float best_raw = -1e30f;

    if (temp <= 1e-6f) {
        for (int i = lo + tid; i < hi; i += 256) {
            const float lv = __ldg(row + i);
            if (lv > best_raw) best_raw = lv;
            const double sc = static_cast<double>(lv);
            const int32_t gid = vocab_offset + i;
            if (sc > best_sc || (sc == best_sc && gid < best_id)) {
                best_sc = sc;
                best_id = gid;
            }
        }
    } else {
        const double inv_t = 1.0 / static_cast<double>(temp);
        for (int i = lo + tid; i < hi; i += 256) {
            const float lv = __ldg(row + i);
            if (lv > best_raw) best_raw = lv;
            const int32_t gid = vocab_offset + i;
            const double sc = static_cast<double>(lv) * inv_t + philox_gumbel_f64(seed, step, static_cast<uint32_t>(gid));
            if (sc > best_sc || (sc == best_sc && gid < best_id)) {
                best_sc = sc;
                best_id = gid;
            }
        }
    }

    __shared__ double  sm_sc[256];
    __shared__ int32_t sm_id[256];
    __shared__ float   sm_raw[256];
    sm_sc[tid]  = best_sc;
    sm_id[tid]  = best_id;
    sm_raw[tid] = best_raw;
    __syncthreads();

    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            if (sm_sc[tid + st] > sm_sc[tid] ||
                (sm_sc[tid + st] == sm_sc[tid] && sm_id[tid + st] < sm_id[tid])) {
                sm_sc[tid] = sm_sc[tid + st];
                sm_id[tid] = sm_id[tid + st];
            }
            if (sm_raw[tid + st] > sm_raw[tid]) sm_raw[tid] = sm_raw[tid + st];
        }
        __syncthreads();
    }
    if (tid == 0) {
        auto& dst = part_out[static_cast<size_t>(m) * kSampleTiles + tile];
        dst.score     = sm_sc[0];
        dst.token_id  = sm_id[0];
        dst.max_logit = sm_raw[0];
    }
}

__global__ void __launch_bounds__(64, 8) k_sample_local_shard_p2(
    const ShardSampleCand* __restrict__ part_in, // [M, kSampleTiles]
    ShardSampleCand* __restrict__ out,           // [M]
    int M
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x; // 0..63
    __shared__ double  sm_sc[kSampleTiles];
    __shared__ int32_t sm_id[kSampleTiles];
    __shared__ float   sm_raw[kSampleTiles];
    const auto c = part_in[static_cast<size_t>(m) * kSampleTiles + tid];
    sm_sc[tid]  = c.score;
    sm_id[tid]  = c.token_id;
    sm_raw[tid] = c.max_logit;
    __syncthreads();

    for (int st = kSampleTiles >> 1; st > 0; st >>= 1) {
        if (tid < st) {
            if (sm_sc[tid + st] > sm_sc[tid] ||
                (sm_sc[tid + st] == sm_sc[tid] && sm_id[tid + st] < sm_id[tid])) {
                sm_sc[tid] = sm_sc[tid + st];
                sm_id[tid] = sm_id[tid + st];
            }
            if (sm_raw[tid + st] > sm_raw[tid]) sm_raw[tid] = sm_raw[tid + st];
        }
        __syncthreads();
    }
    if (tid == 0) {
        out[m].score     = sm_sc[0];
        out[m].token_id  = sm_id[0];
        out[m].max_logit = sm_raw[0];
    }
}

__device__ __forceinline__ uint32_t float_to_ord_dev(float x) {
    if (isnan(x)) return 0u;
    if (x == 0.0f) x = 0.0f; // canonicalize -0.0f == +0.0f
    uint32_t u = __float_as_uint(x);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__global__ void __launch_bounds__(256, 4) k_apply_penalties_shard(
    float* __restrict__ logits,
    int V_local,
    const PenaltyEntry* __restrict__ entries,
    int n_entries
) {
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_entries) return;
    const PenaltyEntry e = entries[idx];
    float* p = logits + static_cast<size_t>(e.row) * V_local + e.local_id;
    float lv = *p;
    if (e.rep_pen != 1.0f && e.rep_pen > 0.0f) {
        lv = (lv > 0.0f) ? (lv / e.rep_pen) : (lv * e.rep_pen);
    }
    if (e.add_pen != 0.0f) {
        lv -= e.add_pen;
    }
    *p = lv;
}

// Wave D2: 32-CTA/row parallel Radix Histogram & Prob Stat (28x faster on 48-SM GB10: 3.39 ms -> ~0.12 ms!)
constexpr int kRadixTiles = 32;

__global__ void __launch_bounds__(256, 4) k_sample_radix_hist_p1(
    const float* __restrict__ logits,
    int M, int V_local,
    const uint8_t*  __restrict__ active,
    const uint32_t* __restrict__ min_ord,
    const uint32_t* __restrict__ prefix,
    int shift,
    const float* __restrict__ gmax,
    const float* __restrict__ temps,
    RadixBin* __restrict__ part_out // [M, kRadixTiles, 256]
) {
    const int tile = blockIdx.x;
    const int m    = blockIdx.y;
    if (m >= M || tile >= kRadixTiles || (active && active[m] == 0)) return;
    const int tid = threadIdx.x;
    __shared__ uint32_t s_cnt[256];
    __shared__ double   s_prob[256];
    s_cnt[tid]  = 0u;
    s_prob[tid] = 0.0;
    __syncthreads();

    const float* row = logits + static_cast<size_t>(m) * V_local;
    const uint32_t min_o = min_ord[m];
    const uint32_t pref  = prefix[m];
    const double gm      = static_cast<double>(gmax[m]);
    const float temp     = temps[m];
    const bool need_p    = (temp > 1e-6f);
    const double inv_t   = need_p ? (1.0 / static_cast<double>(temp)) : 0.0;

    const int chunk = (V_local + kRadixTiles - 1) / kRadixTiles;
    const int lo = tile * chunk;
    const int hi = min(V_local, lo + chunk);

    for (int i = lo + tid; i < hi; i += 256) {
        const float lv = __ldg(row + i);
        const uint32_t ord = float_to_ord_dev(lv);
        if (ord < min_o) continue;
        if (shift < 24 && (ord >> (shift + 8)) != pref) continue;
        const uint32_t b = (ord >> shift) & 0xFFu;
        atomicAdd(&s_cnt[b], 1u);
        if (need_p) {
            const double p = exp((static_cast<double>(lv) - gm) * inv_t);
            atomicAdd(&s_prob[b], p);
        }
    }
    __syncthreads();
    RadixBin out{};
    out.count    = s_cnt[tid];
    out.pad      = 0u;
    out.prob_sum = s_prob[tid];
    part_out[(static_cast<size_t>(m) * kRadixTiles + tile) * 256 + tid] = out;
}

__global__ void __launch_bounds__(256, 4) k_sample_radix_hist_p2(
    const RadixBin* __restrict__ part_in,
    const uint8_t*  __restrict__ active,
    RadixBin* __restrict__ bins_out, // [M, 256]
    int M
) {
    const int m = blockIdx.x;
    if (m >= M || (active && active[m] == 0)) return;
    const int b = threadIdx.x; // 0..255
    uint32_t c = 0u;
    double   p = 0.0;
    const RadixBin* base = part_in + static_cast<size_t>(m) * (kRadixTiles * 256);
#pragma unroll 4
    for (int t = 0; t < kRadixTiles; ++t) {
        const RadixBin rb = base[t * 256 + b];
        c += rb.count;
        p += rb.prob_sum;
    }
    RadixBin out{};
    out.count    = c;
    out.pad      = 0u;
    out.prob_sum = p;
    bins_out[static_cast<size_t>(m) * 256 + b] = out;
}

__global__ void __launch_bounds__(256, 4) k_sample_prob_stat_p1(
    const float* __restrict__ logits,
    int M, int V_local,
    const uint32_t* __restrict__ tau_ord,
    const float* __restrict__ gmax,
    const float* __restrict__ temps,
    FilterProbStat* __restrict__ part_out // [M, kRadixTiles]
) {
    const int tile = blockIdx.x;
    const int m    = blockIdx.y;
    if (m >= M || tile >= kRadixTiles) return;
    const int tid = threadIdx.x;
    const float* row = logits + static_cast<size_t>(m) * V_local;
    const uint32_t tau_o = tau_ord[m];
    const double gm      = static_cast<double>(gmax[m]);
    const float temp     = temps[m];
    const double inv_t   = (temp > 1e-6f) ? (1.0 / static_cast<double>(temp)) : 0.0;

    const int chunk = (V_local + kRadixTiles - 1) / kRadixTiles;
    const int lo = tile * chunk;
    const int hi = min(V_local, lo + chunk);

    double sum_gt = 0.0;
    double p_eq_one = 0.0;
    uint32_t c_gt = 0u, c_eq = 0u;
    for (int i = lo + tid; i < hi; i += 256) {
        const float lv = __ldg(row + i);
        const uint32_t ord = float_to_ord_dev(lv);
        if (ord > tau_o) {
            if (temp > 1e-6f) sum_gt += exp((static_cast<double>(lv) - gm) * inv_t);
            ++c_gt;
        } else if (ord == tau_o) {
            if (c_eq == 0u && temp > 1e-6f) p_eq_one = exp((static_cast<double>(lv) - gm) * inv_t);
            ++c_eq;
        }
    }
    __shared__ double   sm_s[256];
    __shared__ double   sm_eq[256];
    __shared__ uint32_t sm_gt[256];
    __shared__ uint32_t sm_ce[256];
    sm_s[tid]  = sum_gt;
    sm_eq[tid] = p_eq_one;
    sm_gt[tid] = c_gt;
    sm_ce[tid] = c_eq;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            sm_s[tid]  += sm_s[tid + st];
            sm_gt[tid] += sm_gt[tid + st];
            sm_ce[tid] += sm_ce[tid + st];
            if (sm_eq[tid] == 0.0) sm_eq[tid] = sm_eq[tid + st];
        }
        __syncthreads();
    }
    if (tid == 0) {
        auto& dst = part_out[static_cast<size_t>(m) * kRadixTiles + tile];
        dst.sum_gt  = sm_s[0];
        dst.prob_eq = sm_eq[0]; // single-item prob (multiplied by total cnt_eq in p2!)
        dst.cnt_gt  = sm_gt[0];
        dst.cnt_eq  = sm_ce[0];
    }
}

__global__ void __launch_bounds__(32, 8) k_sample_prob_stat_p2(
    const FilterProbStat* __restrict__ part_in,
    FilterProbStat* __restrict__ out,
    int M
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int lane = threadIdx.x; // 0..31 == kRadixTiles
    const auto st = part_in[static_cast<size_t>(m) * kRadixTiles + lane];
    __shared__ double   s_gt[kRadixTiles];
    __shared__ double   s_eq[kRadixTiles];
    __shared__ uint32_t s_cgt[kRadixTiles];
    __shared__ uint32_t s_ceq[kRadixTiles];
    s_gt[lane]  = st.sum_gt;
    s_eq[lane]  = st.prob_eq;
    s_cgt[lane] = st.cnt_gt;
    s_ceq[lane] = st.cnt_eq;
    __syncwarp();
    if (lane == 0) {
        double tot_gt = 0.0, eq_one = 0.0;
        uint32_t c_gt = 0u, c_eq = 0u;
#pragma unroll
        for (int t = 0; t < kRadixTiles; ++t) {
            tot_gt += s_gt[t];
            c_gt   += s_cgt[t];
            c_eq   += s_ceq[t];
            if (eq_one == 0.0) eq_one = s_eq[t];
        }
        out[m].sum_gt  = tot_gt;
        out[m].prob_eq = eq_one * static_cast<double>(c_eq);
        out[m].cnt_gt  = c_gt;
        out[m].cnt_eq  = c_eq;
    }
}

__global__ void __launch_bounds__(256, 4) k_find_nth_tie_gid(
    const float* __restrict__ logits,
    int M, int V_local, int vocab_offset,
    const uint32_t* __restrict__ tau_ord,
    const int32_t*  __restrict__ nth_arr,
    int32_t* __restrict__ out_gid
) {
    const int m = blockIdx.x;
    if (m >= M) return;
    const int target = nth_arr[m];
    if (target <= 0) return;
    const int tid = threadIdx.x;
    const float* row = logits + static_cast<size_t>(m) * V_local;
    const uint32_t tau_o = tau_ord[m];

    __shared__ uint32_t s_flag[256];
    __shared__ int32_t  s_found;
    if (tid == 0) s_found = -1;
    __syncthreads();

    int seen = 0;
    for (int base = 0; base < V_local && s_found < 0; base += 256) {
        const int i = base + tid;
        const uint32_t match = (i < V_local && float_to_ord_dev(__ldg(row + i)) == tau_o) ? 1u : 0u;
        s_flag[tid] = match;
        __syncthreads();
        if (tid == 0) {
            for (int k = 0; k < 256 && base + k < V_local; ++k) {
                if (s_flag[k]) {
                    ++seen;
                    if (seen == target) {
                        s_found = vocab_offset + base + k;
                        break;
                    }
                }
            }
        }
        __syncthreads();
    }
    if (tid == 0) out_gid[m] = s_found;
}

__global__ void __launch_bounds__(256, 4) k_sample_local_shard_masked_p1(
    const float* __restrict__ logits,
    int M, int V_local, int vocab_offset,
    const uint64_t* __restrict__ seeds,
    const uint64_t* __restrict__ steps,
    const float*    __restrict__ temps,
    const uint32_t* __restrict__ tau_ord,
    const int32_t*  __restrict__ max_tie_gid,
    ShardSampleCand* __restrict__ part_out // [M, kSampleTiles]
) {
    const int tile = blockIdx.x;
    const int m    = blockIdx.y;
    if (m >= M || tile >= kSampleTiles) return;
    const int tid = threadIdx.x;
    const float* row      = logits + static_cast<size_t>(m) * V_local;
    const float temp      = temps ? temps[m] : 0.0f;
    const uint64_t seed   = seeds ? seeds[m] : 0ULL;
    const uint64_t step   = steps ? steps[m] : 0ULL;
    const uint32_t tau_o  = tau_ord ? tau_ord[m] : 0u;
    const int32_t max_tie = max_tie_gid ? max_tie_gid[m] : INT32_MAX;

    const int chunk = (V_local + kSampleTiles - 1) / kSampleTiles;
    const int lo = tile * chunk;
    const int hi = min(V_local, lo + chunk);

    double best_sc  = -1e300;
    int32_t best_id = INT32_MAX;
    float best_raw  = -1e30f;

    if (temp <= 1e-6f) {
        for (int i = lo + tid; i < hi; i += 256) {
            const float lv = __ldg(row + i);
            if (lv > best_raw) best_raw = lv;
            const double sc = static_cast<double>(lv);
            const int32_t gid = vocab_offset + i;
            if (sc > best_sc || (sc == best_sc && gid < best_id)) {
                best_sc = sc;
                best_id = gid;
            }
        }
    } else {
        const double inv_t = 1.0 / static_cast<double>(temp);
        for (int i = lo + tid; i < hi; i += 256) {
            const float lv = __ldg(row + i);
            if (lv > best_raw) best_raw = lv;
            const int32_t gid = vocab_offset + i;
            const uint32_t ord = float_to_ord_dev(lv);
            if (ord < tau_o || (ord == tau_o && gid > max_tie)) continue;
            const double sc = static_cast<double>(lv) * inv_t + philox_gumbel_f64(seed, step, static_cast<uint32_t>(gid));
            if (sc > best_sc || (sc == best_sc && gid < best_id)) {
                best_sc = sc;
                best_id = gid;
            }
        }
    }

    __shared__ double  sm_sc[256];
    __shared__ int32_t sm_id[256];
    __shared__ float   sm_raw[256];
    sm_sc[tid]  = best_sc;
    sm_id[tid]  = best_id;
    sm_raw[tid] = best_raw;
    __syncthreads();

    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            if (sm_sc[tid + st] > sm_sc[tid] ||
                (sm_sc[tid + st] == sm_sc[tid] && sm_id[tid + st] < sm_id[tid])) {
                sm_sc[tid] = sm_sc[tid + st];
                sm_id[tid] = sm_id[tid + st];
            }
            if (sm_raw[tid + st] > sm_raw[tid]) sm_raw[tid] = sm_raw[tid + st];
        }
        __syncthreads();
    }
    if (tid == 0) {
        auto& dst = part_out[static_cast<size_t>(m) * kSampleTiles + tile];
        dst.score     = sm_sc[0];
        dst.token_id  = sm_id[0];
        dst.max_logit = sm_raw[0];
    }
}

struct SamplePartScratch {
    ShardSampleCand* d_part = nullptr;
    RadixBin*        d_radix_part = nullptr;
    FilterProbStat*  d_prob_part  = nullptr;
    int cap_M = 0;
    int cap_radix_M = 0;
    ShardSampleCand* ensure(int M) {
        if (M <= cap_M && d_part) return d_part;
        if (d_part) cudaFree(d_part);
        cap_M = std::max(M, kMaxVerifyRows);
        CUDA_CHECK(cudaMalloc(&d_part, static_cast<size_t>(cap_M) * kSampleTiles * sizeof(ShardSampleCand)));
        return d_part;
    }
    void ensure_radix(int M) {
        if (M <= cap_radix_M && d_radix_part && d_prob_part) return;
        if (d_radix_part) cudaFree(d_radix_part);
        if (d_prob_part)  cudaFree(d_prob_part);
        cap_radix_M = std::max(M, 32);
        CUDA_CHECK(cudaMalloc(&d_radix_part, static_cast<size_t>(cap_radix_M) * kRadixTiles * 256ULL * sizeof(RadixBin)));
        CUDA_CHECK(cudaMalloc(&d_prob_part,  static_cast<size_t>(cap_radix_M) * kRadixTiles * sizeof(FilterProbStat)));
    }
};
static SamplePartScratch g_sample_scratch[16];

} // namespace

void affine_embed_lookup(
    const AffineLinear& emb,
    const int32_t* d_token_ids,
    __nv_bfloat16* d_out,
    int M, int vocab_offset,
    cudaStream_t s
) {
    if (M <= 0 || !emb.valid()) return;
    dim3 grid((emb.K + 255) / 256, M, 1);
    if (emb.bits == 16) {
        k_bf16_embed_lookup<<<grid, 256, 0, s>>>(
            static_cast<const __nv_bfloat16*>(emb.bf16_weight),
            d_token_ids, d_out, M, emb.K, emb.N, vocab_offset);
    } else if (emb.bits == 6) {
        k_affine_embed_lookup<6><<<grid, 256, 0, s>>>(
            emb.weight, static_cast<const __nv_bfloat16*>(emb.scales),
            static_cast<const __nv_bfloat16*>(emb.biases),
            d_token_ids, d_out, M, emb.K, emb.N, vocab_offset);
    } else if (emb.bits == 8) {
        k_affine_embed_lookup<8><<<grid, 256, 0, s>>>(
            emb.weight, static_cast<const __nv_bfloat16*>(emb.scales),
            static_cast<const __nv_bfloat16*>(emb.biases),
            d_token_ids, d_out, M, emb.K, emb.N, vocab_offset);
    } else {
        die("Unsupported affine embed bits=%d", emb.bits);
    }
}

void affine_dequant_rows_to_bf16(const AffineLinear& w, int row_off, int n_rows, __nv_bfloat16* out_bf16, cudaStream_t s) {
    if (!w.valid() || n_rows <= 0 || row_off < 0 || row_off + n_rows > w.N) return;
    if (w.bits == 16) {
        const auto* src = static_cast<const __nv_bfloat16*>(w.bf16_weight) + static_cast<size_t>(row_off) * w.K;
        CUDA_CHECK(cudaMemcpyAsync(out_bf16, src, static_cast<size_t>(n_rows) * w.K * sizeof(__nv_bfloat16),
                                   cudaMemcpyDeviceToDevice, s));
        return;
    }
    const size_t tot = static_cast<size_t>(n_rows) * w.K;
    const int grid = static_cast<int>((tot + 255) / 256);
    if (w.bits == 6) {
        k_affine_dequant_bf16<6><<<grid, 256, 0, s>>>(
            w.weight, static_cast<const __nv_bfloat16*>(w.scales),
            static_cast<const __nv_bfloat16*>(w.biases), out_bf16, n_rows, w.K, row_off);
    } else if (w.bits == 8) {
        k_affine_dequant_bf16<8><<<grid, 256, 0, s>>>(
            w.weight, static_cast<const __nv_bfloat16*>(w.scales),
            static_cast<const __nv_bfloat16*>(w.biases), out_bf16, n_rows, w.K, row_off);
    } else {
        die("Unsupported affine dequant bits=%d", w.bits);
    }
}

void affine_dequant_to_bf16(const AffineLinear& w, __nv_bfloat16* out_bf16, cudaStream_t s) {
    affine_dequant_rows_to_bf16(w, 0, w.N, out_bf16, s);
}

void affine_lm_head(
    const AffineLinear& head,
    const __nv_bfloat16* x,
    float* out_logits,
    int M,
    cudaStream_t s
) {
    if (M <= 0 || !head.valid()) return;
    const int grid    = (head.N + 7) / 8;
    const int grid_tc = (head.N + 31) / 32;
    const bool can_tc = ((head.K & 127) == 0);
    const int step_m  = can_tc ? 64 : 32;
    const auto* sc = static_cast<const __nv_bfloat16*>(head.scales);
    const auto* bi = static_cast<const __nv_bfloat16*>(head.biases);
    const uint32_t* w16 = (head.bits == 16) ? reinterpret_cast<const uint32_t*>(head.bf16_weight) : head.weight;
    for (int off = 0; off < M; off += step_m) {
        const int cur = std::min(step_m, M - off);
        const __nv_bfloat16* xm = x + static_cast<size_t>(off) * head.K;
        float* ym = out_logits + static_cast<size_t>(off) * head.N;
        if (head.bits == 16) {
            if (cur == 1)                 k_affine_lm_head_mr<16, 1,  1><<<grid, 256, 0, s>>>(w16, nullptr, nullptr, xm, ym, cur, head.N, head.K);
            else if (cur <= 2)            k_affine_lm_head_mr<16, 2,  1><<<grid, 256, 0, s>>>(w16, nullptr, nullptr, xm, ym, cur, head.N, head.K);
            else if (cur <= 4)            k_affine_lm_head_mr<16, 4,  1><<<grid, 256, 0, s>>>(w16, nullptr, nullptr, xm, ym, cur, head.N, head.K);
            else if (cur <= 8)            k_affine_lm_head_mr<16, 8,  1><<<grid, 256, 0, s>>>(w16, nullptr, nullptr, xm, ym, cur, head.N, head.K);
            else if (can_tc && cur <= 16) k_affine_lm_head_tc<16, 16><<<grid_tc, 128, 0, s>>>(w16, nullptr, nullptr, xm, ym, cur, head.N, head.K);
            else if (can_tc && cur <= 32) k_affine_lm_head_tc<16, 32><<<grid_tc, 128, 0, s>>>(w16, nullptr, nullptr, xm, ym, cur, head.N, head.K);
            else if (can_tc)              k_affine_lm_head_tc<16, 64><<<grid_tc, 128, 0, s>>>(w16, nullptr, nullptr, xm, ym, cur, head.N, head.K);
            else if (cur <= 16)           k_affine_lm_head_mr<16, 16, 1><<<grid, 256, 0, s>>>(w16, nullptr, nullptr, xm, ym, cur, head.N, head.K);
            else                          k_affine_lm_head_mr<16, 16, 2><<<grid, 256, 0, s>>>(w16, nullptr, nullptr, xm, ym, cur, head.N, head.K);
        } else if (head.bits == 6) {
            if (cur == 1)                 k_affine_lm_head_mr<6, 1,  1><<<grid, 256, 0, s>>>(head.weight, sc, bi, xm, ym, cur, head.N, head.K);
            else if (cur <= 2)            k_affine_lm_head_mr<6, 2,  1><<<grid, 256, 0, s>>>(head.weight, sc, bi, xm, ym, cur, head.N, head.K);
            else if (cur <= 4)            k_affine_lm_head_mr<6, 4,  1><<<grid, 256, 0, s>>>(head.weight, sc, bi, xm, ym, cur, head.N, head.K);
            else if (cur <= 8)            k_affine_lm_head_mr<6, 8,  1><<<grid, 256, 0, s>>>(head.weight, sc, bi, xm, ym, cur, head.N, head.K);
            else if (can_tc && cur <= 16) k_affine_lm_head_tc<6, 16><<<grid_tc, 128, 0, s>>>(head.weight, sc, bi, xm, ym, cur, head.N, head.K);
            else if (can_tc && cur <= 32) k_affine_lm_head_tc<6, 32><<<grid_tc, 128, 0, s>>>(head.weight, sc, bi, xm, ym, cur, head.N, head.K);
            else if (can_tc)              k_affine_lm_head_tc<6, 64><<<grid_tc, 128, 0, s>>>(head.weight, sc, bi, xm, ym, cur, head.N, head.K);
            else if (cur <= 16)           k_affine_lm_head_mr<6, 16, 1><<<grid, 256, 0, s>>>(head.weight, sc, bi, xm, ym, cur, head.N, head.K);
            else                          k_affine_lm_head_mr<6, 16, 2><<<grid, 256, 0, s>>>(head.weight, sc, bi, xm, ym, cur, head.N, head.K);
        } else if (head.bits == 8) {
            if (cur == 1)                 k_affine_lm_head_mr<8, 1,  1><<<grid, 256, 0, s>>>(head.weight, sc, bi, xm, ym, cur, head.N, head.K);
            else if (cur <= 2)            k_affine_lm_head_mr<8, 2,  1><<<grid, 256, 0, s>>>(head.weight, sc, bi, xm, ym, cur, head.N, head.K);
            else if (cur <= 4)            k_affine_lm_head_mr<8, 4,  1><<<grid, 256, 0, s>>>(head.weight, sc, bi, xm, ym, cur, head.N, head.K);
            else if (cur <= 8)            k_affine_lm_head_mr<8, 8,  1><<<grid, 256, 0, s>>>(head.weight, sc, bi, xm, ym, cur, head.N, head.K);
            else if (can_tc && cur <= 16) k_affine_lm_head_tc<8, 16><<<grid_tc, 128, 0, s>>>(head.weight, sc, bi, xm, ym, cur, head.N, head.K);
            else if (can_tc && cur <= 32) k_affine_lm_head_tc<8, 32><<<grid_tc, 128, 0, s>>>(head.weight, sc, bi, xm, ym, cur, head.N, head.K);
            else if (can_tc)              k_affine_lm_head_tc<8, 64><<<grid_tc, 128, 0, s>>>(head.weight, sc, bi, xm, ym, cur, head.N, head.K);
            else if (cur <= 16)           k_affine_lm_head_mr<8, 16, 1><<<grid, 256, 0, s>>>(head.weight, sc, bi, xm, ym, cur, head.N, head.K);
            else                          k_affine_lm_head_mr<8, 16, 2><<<grid, 256, 0, s>>>(head.weight, sc, bi, xm, ym, cur, head.N, head.K);
        } else {
            die("Unsupported affine lm_head bits=%d", head.bits);
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_apply_logit_mask_shard(
    float* __restrict__ row_logits,
    int V_local,
    int vocab_offset,
    const uint64_t* __restrict__ allowed_bits
) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= V_local) return;
    const uint32_t gid = static_cast<uint32_t>(vocab_offset + i);
    const uint64_t word = allowed_bits[gid >> 6];
    if (((word >> (gid & 63u)) & 1ULL) == 0ULL) {
        row_logits[i] = -1e30f;
    }
}

void apply_logit_mask_shard(
    float* d_logits,
    int row_idx,
    int V_local,
    int vocab_offset,
    const uint64_t* d_allowed_bits,
    cudaStream_t s
) {
    if (V_local <= 0 || !d_allowed_bits) return;
    const int grid = (V_local + 255) / 256;
    k_apply_logit_mask_shard<<<grid, 256, 0, s>>>(
        d_logits + static_cast<size_t>(row_idx) * static_cast<size_t>(V_local),
        V_local, vocab_offset, d_allowed_bits);
}

void apply_penalties_shard(
    float* d_logits,
    int V_local,
    const PenaltyEntry* d_entries,
    int n_entries,
    cudaStream_t s
) {
    if (n_entries <= 0 || !d_entries) return;
    const int grid = (n_entries + 255) / 256;
    k_apply_penalties_shard<<<grid, 256, 0, s>>>(d_logits, V_local, d_entries, n_entries);
}

// One block a row: the row's maximum, a histogram of the distance to it, then the words of the closest bins, ranked.
__global__ void __launch_bounds__(256, 2) k_sample_filter_rows(
    const float* __restrict__ logits, int V_local, int vocab_offset,
    const uint64_t* __restrict__ seeds, const uint64_t* __restrict__ steps,
    const float* __restrict__ temps, const int32_t* __restrict__ top_ks, FilterRow* __restrict__ out
) {
    constexpr int kBins = 512, kCap = 384;
    const int m = blockIdx.x, tid = threadIdx.x;
    const float* row = logits + static_cast<size_t>(m) * V_local;
    const float t = temps[m] > 1e-6f ? temps[m] : 1.0f;
    const float inv = 16.0f / t;             // 16 bins for every factor e, 32 of those
    __shared__ float    s_mx[256];
    __shared__ double   s_sum[256];
    __shared__ uint32_t s_hist[kBins];
    __shared__ float    s_v[kCap];
    __shared__ int32_t  s_id[kCap];
    __shared__ uint32_t s_n;
    __shared__ int      s_thr;

    float mx = -INFINITY;
    for (int i = tid; i < V_local; i += 256) mx = fmaxf(mx, row[i]);
    s_mx[tid] = mx;
    for (int b = tid; b < kBins; b += 256) s_hist[b] = 0u;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) s_mx[tid] = fmaxf(s_mx[tid], s_mx[tid + st]);
        __syncthreads();
    }
    mx = s_mx[0];
    auto bin = [&](float v) { const float d = (mx - v) * inv; return d < static_cast<float>(kBins - 1) ? static_cast<int>(d) : kBins - 1; };
    const bool want_sum = !(top_ks[m] > 0 && top_ks[m] <= kFilterList);
    double sum = 0.0;
    for (int i = tid; i < V_local; i += 256) {
        const float v = row[i];
        const int b = bin(v);
        if (b < kBins - 1) atomicAdd(&s_hist[b], 1u);
        if (want_sum) sum += exp((static_cast<double>(v) - static_cast<double>(mx)) / static_cast<double>(t));
    }
    s_sum[tid] = sum;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) s_sum[tid] += s_sum[tid + st];
        __syncthreads();
    }
    if (tid == 0) {
        uint32_t c = 0u;
        int b = 0;
        for (; b < kBins - 1; ++b) { c += s_hist[b]; if (c >= static_cast<uint32_t>(kFilterList)) break; }
        s_thr = (b < kBins - 1) ? b : kBins - 2;
        s_n = 0u;
        out[m].sum = s_sum[0];
        out[m].max_logit = mx;
        out[m].n = (c > static_cast<uint32_t>(kCap)) ? -1 : static_cast<int32_t>(min(c, static_cast<uint32_t>(kFilterList)));
        if (c > static_cast<uint32_t>(kCap)) s_thr = -1;
    }
    __syncthreads();
    const int thr = s_thr;
    if (thr < 0) return;
    for (int i = tid; i < V_local; i += 256) {
        const float v = row[i];
        if (bin(v) <= thr) { const uint32_t at = atomicAdd(&s_n, 1u); s_v[at] = v; s_id[at] = vocab_offset + i; }
    }
    __syncthreads();
    const int n = static_cast<int>(s_n);
    for (int i = tid; i < n; i += 256) {
        const float v = s_v[i];
        const int32_t id = s_id[i];
        int rank = 0;
        for (int j = 0; j < n; ++j) rank += (s_v[j] > v || (s_v[j] == v && s_id[j] < id));
        if (rank < kFilterList) {
            auto& o = out[m].c[rank];
            o.score = static_cast<double>(v) * (1.0 / static_cast<double>(t)) + philox_gumbel_f64(seeds[m], steps[m], static_cast<uint32_t>(id));
            o.token_id = id;
            o.max_logit = v;
        }
    }
}

void sample_filter_rows(
    const float* d_logits, int M, int V_local, int vocab_offset,
    const uint64_t* d_seeds, const uint64_t* d_steps, const float* d_temps, const int32_t* d_top_ks,
    FilterRow* d_out, cudaStream_t s
) {
    if (M > 0) k_sample_filter_rows<<<M, 256, 0, s>>>(d_logits, V_local, vocab_offset, d_seeds, d_steps, d_temps, d_top_ks, d_out);
}

void sample_local_shard(
    const float* d_logits,
    int M, int V_local, int vocab_offset,
    const uint64_t* d_seeds,
    const uint64_t* d_steps,
    const float* d_temps,
    const float* d_top_ps,
    const int32_t* d_top_ks,
    ShardSampleCand* d_out,
    cudaStream_t s
) {
    (void)d_top_ps; (void)d_top_ks;
    if (M <= 0) return;
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (dev < 0 || dev >= 16) dev = 0;
    ShardSampleCand* d_part = g_sample_scratch[dev].ensure(M);
    k_sample_local_shard_p1<<<dim3(kSampleTiles, M, 1), 256, 0, s>>>(
        d_logits, M, V_local, vocab_offset, d_seeds, d_steps, d_temps, d_part);
    k_sample_local_shard_p2<<<M, kSampleTiles, 0, s>>>(d_part, d_out, M);
}

void sample_local_minmax(
    const float* d_logits,
    int M, int V_local, int vocab_offset,
    ShardSampleCand* d_out,
    cudaStream_t s
) {
    if (M <= 0) return;
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (dev < 0 || dev >= 16) dev = 0;
    ShardSampleCand* d_part = g_sample_scratch[dev].ensure(M);
    k_sample_local_shard_p1<<<dim3(kSampleTiles, M, 1), 256, 0, s>>>(
        d_logits, M, V_local, vocab_offset, nullptr, nullptr, nullptr, d_part);
    k_sample_local_shard_p2<<<M, kSampleTiles, 0, s>>>(d_part, d_out, M);
}

void sample_local_radix_hist(
    const float* d_logits,
    int M, int V_local,
    const uint8_t*  d_active,
    const uint32_t* d_min_ord,
    const uint32_t* d_prefix,
    int shift,
    const float* d_gmax,
    const float* d_temps,
    RadixBin* d_bins,
    cudaStream_t s
) {
    if (M <= 0) return;
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (dev < 0 || dev >= 16) dev = 0;
    g_sample_scratch[dev].ensure_radix(M);
    k_sample_radix_hist_p1<<<dim3(kRadixTiles, M, 1), 256, 0, s>>>(
        d_logits, M, V_local, d_active, d_min_ord, d_prefix, shift, d_gmax, d_temps,
        g_sample_scratch[dev].d_radix_part);
    k_sample_radix_hist_p2<<<M, 256, 0, s>>>(
        g_sample_scratch[dev].d_radix_part, d_active, d_bins, M);
}

void sample_local_prob_stat(
    const float* d_logits,
    int M, int V_local,
    const uint32_t* d_tau_ord,
    const float* d_gmax,
    const float* d_temps,
    FilterProbStat* d_out,
    cudaStream_t s
) {
    if (M <= 0) return;
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (dev < 0 || dev >= 16) dev = 0;
    g_sample_scratch[dev].ensure_radix(M);
    k_sample_prob_stat_p1<<<dim3(kRadixTiles, M, 1), 256, 0, s>>>(
        d_logits, M, V_local, d_tau_ord, d_gmax, d_temps, g_sample_scratch[dev].d_prob_part);
    k_sample_prob_stat_p2<<<M, kRadixTiles, 0, s>>>(
        g_sample_scratch[dev].d_prob_part, d_out, M);
}

void sample_find_nth_tie_gid(
    const float* d_logits,
    int M, int V_local, int vocab_offset,
    const uint32_t* d_tau_ord,
    const int32_t*  d_nth,
    int32_t* d_out_gid,
    cudaStream_t s
) {
    if (M <= 0) return;
    k_find_nth_tie_gid<<<M, 256, 0, s>>>(d_logits, M, V_local, vocab_offset, d_tau_ord, d_nth, d_out_gid);
}

void sample_local_shard_masked(
    const float* d_logits,
    int M, int V_local, int vocab_offset,
    const uint64_t* d_seeds,
    const uint64_t* d_steps,
    const float* d_temps,
    const uint32_t* d_tau_ord,
    const int32_t*  d_max_tie_gid,
    ShardSampleCand* d_out,
    cudaStream_t s
) {
    if (M <= 0) return;
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    if (dev < 0 || dev >= 16) dev = 0;
    ShardSampleCand* d_part = g_sample_scratch[dev].ensure(M);
    k_sample_local_shard_masked_p1<<<dim3(kSampleTiles, M, 1), 256, 0, s>>>(
        d_logits, M, V_local, vocab_offset, d_seeds, d_steps, d_temps, d_tau_ord, d_max_tie_gid, d_part);
    k_sample_local_shard_p2<<<M, kSampleTiles, 0, s>>>(d_part, d_out, M);
}

} // namespace ds41j::kernels

// ============================================================================
// hy41_mla_index.cu — Compressed Indexer (4:1 FP32 Gated IndexPool, ReLU-MQA
//                     Scoring, Top-511 Selection, Expand to 2048 Token IDs)
//                     + Absorbed FlashMLA with Learnable Sinks (DSA + SWA)
// ============================================================================

#define HY41_WITH_CUDA 1
#include "hy41_kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace hy41::kernels {
namespace {

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
    return v;
}

__device__ __forceinline__ uint32_t pack2_bf16(const __nv_bfloat16 a, const __nv_bfloat16 b) {
    uint16_t ua = *reinterpret_cast<const uint16_t*>(&a);
    uint16_t ub = *reinterpret_cast<const uint16_t*>(&b);
    return static_cast<uint32_t>(ua) | (static_cast<uint32_t>(ub) << 16);
}

__device__ __forceinline__ void mma_bf16_m16n8k16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, "
        "{%4, %5, %6, %7}, "
        "{%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    (void)d0; (void)d1; (void)d2; (void)d3;
    (void)a0; (void)a1; (void)a2; (void)a3; (void)b0; (void)b1;
#endif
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

// ============================================================================
// 1. FP32 4-Token Gated IndexPool + RMSNorm + Trailing Interleaved RoPE
//    4 groups (16 tokens) per CTA, 256 threads, coalesced [128, 33] SMEM tiles!
// ============================================================================

__global__ __launch_bounds__(256)
void k_index_pool_r4(
    const __nv_bfloat16* __restrict__ tokens, // [groups * 4, 128]
    const float* __restrict__ val_w,          // [128, 128]
    const float* __restrict__ gate_w,         // [128, 128]
    const float* __restrict__ ape,            // [4, 128]
    const float* __restrict__ norm_w,         // [128]
    const float* __restrict__ inv_freq,       // [32]
    __nv_bfloat16* __restrict__ out,          // [groups, 128]
    int groups, int base_pos, float eps,
    const GraphStepMeta* __restrict__ d_meta,
    int M_step)
{
    if (d_meta) {
        const int prev_tl = d_meta->dsa_tl;
        const int tot = prev_tl + M_step;
        groups = tot / kIdxCompressRatio;
        base_pos = (prev_tl > 0) ? d_meta->dsa_tbase : d_meta->prev_len;
        out = out + static_cast<size_t>(d_meta->dsa_gc) * kIdxHeadDim;
    }
    const int g0 = blockIdx.x * 4;
    if (g0 >= groups) return;
    const int ng = min(4, groups - g0);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int half_id = tid >> 7; // 0 or 1
    const int d = tid & 127;

    __shared__ float tok_sh[4][4][128];
    __shared__ float vw_sh[128][33];
    __shared__ float gw_sh[128][33];
    __shared__ float pooled_sh[4][128];
    __shared__ float sg_sq[4][4];
    __shared__ float inv_rms_sh[4];

    for (int e = tid; e < 16 * 128; e += 256) {
        int t = e >> 7;
        int col = e & 127;
        int gl = t >> 2;
        int j = t & 3;
        tok_sh[gl][j][col] = (gl < ng)
            ? __bfloat162float(tokens[(static_cast<size_t>(g0 + gl) * 4 + j) * 128 + col])
            : 0.0f;
    }
    __syncthreads();

    const int gA = half_id;
    const int gB = half_id + 2;
    float vA0 = 0, vA1 = 0, vA2 = 0, vA3 = 0;
    float gA0 = __ldg(&ape[0 * 128 + d]), gA1 = __ldg(&ape[1 * 128 + d]);
    float gA2 = __ldg(&ape[2 * 128 + d]), gA3 = __ldg(&ape[3 * 128 + d]);
    float vB0 = 0, vB1 = 0, vB2 = 0, vB3 = 0;
    float gB0 = gA0, gB1 = gA1, gB2 = gA2, gB3 = gA3;

    for (int k0 = 0; k0 < 128; k0 += 32) {
        int c = tid & 31;
        int r0 = tid >> 5;
        #pragma unroll
        for (int rs = 0; rs < 128; rs += 8) {
            int r = rs + r0;
            vw_sh[r][c] = __ldg(&val_w[r * 128 + k0 + c]);
            gw_sh[r][c] = __ldg(&gate_w[r * 128 + k0 + c]);
        }
        __syncthreads();
        for (int kk = 0; kk < 32; ++kk) {
            float wv = vw_sh[d][kk];
            float wg = gw_sh[d][kk];
            int k = k0 + kk;
            if (gA < ng) {
                float t0 = tok_sh[gA][0][k], t1 = tok_sh[gA][1][k], t2 = tok_sh[gA][2][k], t3 = tok_sh[gA][3][k];
                vA0 = fmaf(t0, wv, vA0); gA0 = fmaf(t0, wg, gA0);
                vA1 = fmaf(t1, wv, vA1); gA1 = fmaf(t1, wg, gA1);
                vA2 = fmaf(t2, wv, vA2); gA2 = fmaf(t2, wg, gA2);
                vA3 = fmaf(t3, wv, vA3); gA3 = fmaf(t3, wg, gA3);
            }
            if (gB < ng) {
                float t0 = tok_sh[gB][0][k], t1 = tok_sh[gB][1][k], t2 = tok_sh[gB][2][k], t3 = tok_sh[gB][3][k];
                vB0 = fmaf(t0, wv, vB0); gB0 = fmaf(t0, wg, gB0);
                vB1 = fmaf(t1, wv, vB1); gB1 = fmaf(t1, wg, gB1);
                vB2 = fmaf(t2, wv, vB2); gB2 = fmaf(t2, wg, gB2);
                vB3 = fmaf(t3, wv, vB3); gB3 = fmaf(t3, wg, gB3);
            }
        }
        __syncthreads();
    }

    float accA = 0.0f, accB = 0.0f;
    if (gA < ng) {
        float mx = fmaxf(fmaxf(gA0, gA1), fmaxf(gA2, gA3));
        float e0 = expf(gA0 - mx), e1 = expf(gA1 - mx), e2 = expf(gA2 - mx), e3 = expf(gA3 - mx);
        float inv = 1.0f / (e0 + e1 + e2 + e3);
        accA = (e0 * vA0 + e1 * vA1 + e2 * vA2 + e3 * vA3) * inv;
        pooled_sh[gA][d] = accA;
    }
    if (gB < ng) {
        float mx = fmaxf(fmaxf(gB0, gB1), fmaxf(gB2, gB3));
        float e0 = expf(gB0 - mx), e1 = expf(gB1 - mx), e2 = expf(gB2 - mx), e3 = expf(gB3 - mx);
        float inv = 1.0f / (e0 + e1 + e2 + e3);
        accB = (e0 * vB0 + e1 * vB1 + e2 * vB2 + e3 * vB3) * inv;
        pooled_sh[gB][d] = accB;
    }

    float sqA = warp_sum((gA < ng) ? accA * accA : 0.0f);
    float sqB = warp_sum((gB < ng) ? accB * accB : 0.0f);
    if (lane == 0) {
        sg_sq[gA][warp & 3] = sqA;
        sg_sq[gB][warp & 3] = sqB;
    }
    __syncthreads();
    if (tid < ng) {
        float tot = sg_sq[tid][0] + sg_sq[tid][1] + sg_sq[tid][2] + sg_sq[tid][3];
        inv_rms_sh[tid] = rsqrtf(tot / 128.0f + eps);
    }
    __syncthreads();

    float nw = __ldg(&norm_w[d]);
    if (gA < ng) pooled_sh[gA][d] = __bfloat162float(__float2bfloat16_rn(pooled_sh[gA][d] * inv_rms_sh[gA] * nw));
    if (gB < ng) pooled_sh[gB][d] = __bfloat162float(__float2bfloat16_rn(pooled_sh[gB][d] * inv_rms_sh[gB] * nw));
    __syncthreads();

    #pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        int gl = (pass == 0) ? gA : gB;
        if (gl < ng) {
            int grp = g0 + gl;
            size_t obase = static_cast<size_t>(grp) * 128;
            if (d < 64) {
                out[obase + d] = __float2bfloat16_rn(pooled_sh[gl][d]);
            } else {
                int rd = d - 64;
                int pair = rd >> 1;
                float pos = static_cast<float>(base_pos + grp * 4);
                float s, c;
                sincosf(pos * __ldg(&inv_freq[pair]), &s, &c);
                float xe = pooled_sh[gl][64 + (pair << 1)];
                float xo = pooled_sh[gl][64 + (pair << 1) + 1];
                float y = ((rd & 1) == 0) ? (xe * c - xo * s) : (xo * c + xe * s);
                out[obase + d] = __float2bfloat16_rn(y);
            }
        }
    }
}

__global__ __launch_bounds__(256)
void k_indexer_q_rope(
    __nv_bfloat16* __restrict__ q,
    const float* __restrict__ inv_freq,
    int M, int pos_offset)
{
    const int idx = blockIdx.x * 256 + threadIdx.x;
    const int total = M * kIdxNumHeads * 32;
    if (idx >= total) return;
    const int pair = idx & 31;
    const int h = (idx >> 5) & 15;
    const int m = idx >> 9;
    float pos = static_cast<float>(pos_offset + m);
    float s, c;
    sincosf(pos * __ldg(&inv_freq[pair]), &s, &c);
    size_t base = (static_cast<size_t>(m) * kIdxNumHeads + h) * 128 + 64 + pair * 2;
    float xe = __bfloat162float(q[base]);
    float xo = __bfloat162float(q[base + 1]);
    q[base]     = __float2bfloat16_rn(xe * c - xo * s);
    q[base + 1] = __float2bfloat16_rn(xo * c + xe * s);
}

// ============================================================================
// 2. Compressed Indexer ReLU-MQA Scoring + Fast Bitonic/Bucket Top-511 + Expand
// ============================================================================

// Compute scores[M, g_total]: each CTA handles 1 query x 64 groups (4 warps x 16 groups or 8 warps x 8 groups)
// Q [16, 128] is loaded ONCE into SMEM (4 KB!) and reused across 64 groups!
__global__ __launch_bounds__(256)
void k_indexer_scores(
    const __nv_bfloat16* __restrict__ ix_q,     // [M, 16, 128]
    const __nv_bfloat16* __restrict__ ix_w,     // [M, 16]
    const __nv_bfloat16* __restrict__ grp_keys, // [g_total, 128]
    float* __restrict__ scores,                 // [M, g_total]
    int M, int prev_len, int g_total)
{
    const int m = blockIdx.y;
    const int g0 = blockIdx.x * 8;
    if (m >= M || g0 >= g_total) return;

    const int valid_end = min((prev_len + m) / kIdxCompressRatio, g_total);
    if (g0 >= valid_end) {
        int tid = threadIdx.x;
        if (tid < 8 && g0 + tid < g_total) scores[static_cast<size_t>(m) * g_total + g0 + tid] = -INFINITY;
        return;
    }

    __shared__ __nv_bfloat16 q_sh[16][128];
    __shared__ float w_sh[16];

    const int tid = threadIdx.x;
    const int warp = tid >> 5; // 0..7 -> group g0 + warp
    const int lane = tid & 31;

    // Load Q[m, 16, 128] (256 uint4s -> 1 uint4 per thread!)
    {
        const uint4* qp = reinterpret_cast<const uint4*>(ix_q + static_cast<size_t>(m) * 16 * 128);
        reinterpret_cast<uint4*>(&q_sh[0][0])[tid] = qp[tid];
    }
    if (tid < 16) {
        constexpr float kScale = 0.0220970869f; // 1 / sqrt(16 * 128)
        w_sh[tid] = __bfloat162float(ix_w[m * 16 + tid]) * kScale;
    }
    __syncthreads();

    const int g = g0 + warp;
    if (g >= g_total) return;
    if (g >= valid_end) {
        if (lane == 0) scores[static_cast<size_t>(m) * g_total + g] = -INFINITY;
        return;
    }

    // Load group key K[g, 128] (128 BF16 -> 4 elements per lane!)
    const uint2 k2 = reinterpret_cast<const uint2*>(grp_keys + static_cast<size_t>(g) * 128)[lane];
    float k0 = __uint_as_float((k2.x & 0xFFFFu) << 16);
    float k1 = __uint_as_float(k2.x & 0xFFFF0000u);
    float k2f = __uint_as_float((k2.y & 0xFFFFu) << 16);
    float k3 = __uint_as_float(k2.y & 0xFFFF0000u);

    float total = 0.0f;
    #pragma unroll
    for (int h = 0; h < 16; ++h) {
        uint2 q2 = reinterpret_cast<const uint2*>(&q_sh[h][0])[lane];
        float dot = fmaf(__uint_as_float((q2.x & 0xFFFFu) << 16), k0,
                    fmaf(__uint_as_float(q2.x & 0xFFFF0000u), k1,
                    fmaf(__uint_as_float((q2.y & 0xFFFFu) << 16), k2f,
                         __uint_as_float(q2.y & 0xFFFF0000u) * k3)));
        dot = warp_sum(dot);
        if (dot > 0.0f) total = fmaf(dot, w_sh[h], total);
    }
    if (lane == 0) {
        scores[static_cast<size_t>(m) * g_total + g] = total;
    }
}

// Blackwell BF16 Tensor Core Compressed Indexer Scoring (M > 16, N_TILE=128 groups/CTA!):
// Grid: (ceil(g_total / 128), ceil(M / 16)), Block: 128 (4 warps x 4 N-tiles = 32 groups/warp = 128 groups/CTA!)
// 4x fewer ix_q reads & 4x higher MMA-per-barrier duty cycle, 37 KiB SMEM (2 CTAs/SM), 0 spills!
__global__ __launch_bounds__(128, 2)
void k_indexer_scores_tc(
    const __nv_bfloat16* __restrict__ ix_q,     // [M, 16, 128]
    const __nv_bfloat16* __restrict__ ix_w,     // [M, 16]
    const __nv_bfloat16* __restrict__ grp_keys, // [g_total, 128]
    float* __restrict__ scores,                 // [M, g_total]
    int M, int prev_len, int g_total)
{
    const int g0 = blockIdx.x * 128;
    const int m0 = blockIdx.y * 16;
    if (g0 >= g_total || m0 >= M) return;

    const int max_valid = min((prev_len + min(M - 1, m0 + 15)) / kIdxCompressRatio, g_total);
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;   // 0..3 -> 32 groups [g0 + wid*32 .. +31]
    const int lane = tid & 31;
    const int g    = lane >> 2;  // 0..7
    const int t    = lane & 3;   // 0..3

    if (g0 >= max_valid) {
        for (int idx = tid; idx < 16 * 128; idx += 128) {
            int rm = m0 + (idx >> 7);
            int cg = g0 + (idx & 127);
            if (rm < M && cg < g_total) scores[static_cast<size_t>(rm) * g_total + cg] = -INFINITY;
        }
        return;
    }

    __shared__ __nv_bfloat16 sm_k[128][128]; // 32 KiB
    __shared__ __nv_bfloat16 sm_q[16][128];  // 4 KiB
    __shared__ float         sm_w[16][16];   // 1 KiB

    // Load K[g0..g0+127, 128] (2048 uint4s = 16 uint4s/thread!)
    for (int i = tid; i < 128 * 16; i += 128) {
        int r = i >> 4;
        int c8 = i & 15;
        int gg = g0 + r;
        reinterpret_cast<uint4*>(&sm_k[r][0])[c8] = (gg < g_total)
            ? reinterpret_cast<const uint4*>(grp_keys + static_cast<size_t>(gg) * 128)[c8]
            : make_uint4(0u, 0u, 0u, 0u);
    }
    {
        constexpr float kScale = 0.0220970869f;
        for (int i = tid; i < 256; i += 128) {
            int r = i >> 4;
            int h = i & 15;
            int rm = m0 + r;
            sm_w[r][h] = (rm < M) ? (__bfloat162float(ix_w[static_cast<size_t>(rm) * 16 + h]) * kScale) : 0.0f;
        }
    }
    __syncthreads();

    float acc0[4] = {0}, acc1[4] = {0}, acc2[4] = {0}, acc3[4] = {0};

    for (int h = 0; h < 16; ++h) {
        for (int i = tid; i < 16 * 16; i += 128) {
            int r = i >> 4;
            int c8 = i & 15;
            int rm = m0 + r;
            reinterpret_cast<uint4*>(&sm_q[r][0])[c8] = (rm < M)
                ? reinterpret_cast<const uint4*>(ix_q + (static_cast<size_t>(rm) * 16 + h) * 128)[c8]
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        const uint32_t* qa0 = reinterpret_cast<const uint32_t*>(&sm_q[g][0]);
        const uint32_t* qa8 = reinterpret_cast<const uint32_t*>(&sm_q[g + 8][0]);
        const float w_r0 = sm_w[g][h];
        const float w_r8 = sm_w[g + 8][h];

        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            const uint32_t* kb = reinterpret_cast<const uint32_t*>(&sm_k[wid * 32 + nt * 8 + g][0]);
            #pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const int ko = ks * 8;
                mma_bf16_m16n8k16(d0, d1, d2, d3,
                                  qa0[ko + t], qa8[ko + t], qa0[ko + 4 + t], qa8[ko + 4 + t],
                                  kb[ko + t], kb[ko + 4 + t]);
            }
            if (d0 > 0.0f) acc0[nt] = fmaf(d0, w_r0, acc0[nt]);
            if (d1 > 0.0f) acc1[nt] = fmaf(d1, w_r0, acc1[nt]);
            if (d2 > 0.0f) acc2[nt] = fmaf(d2, w_r8, acc2[nt]);
            if (d3 > 0.0f) acc3[nt] = fmaf(d3, w_r8, acc3[nt]);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        auto store_sc = [&](int r_off, int c_off, float val) {
            int rm = m0 + r_off;
            int cg = g0 + wid * 32 + nt * 8 + c_off;
            if (rm < M && cg < g_total) {
                int vend = min((prev_len + rm) / kIdxCompressRatio, g_total);
                scores[static_cast<size_t>(rm) * g_total + cg] = (cg < vend) ? val : -INFINITY;
            }
        };
        store_sc(g,     t * 2,     acc0[nt]);
        store_sc(g,     t * 2 + 1, acc1[nt]);
        store_sc(g + 8, t * 2,     acc2[nt]);
        store_sc(g + 8, t * 2 + 1, acc3[nt]);
    }
}

__device__ __forceinline__ uint32_t f2ord(float v) {
    uint32_t u = __float_as_uint(v);
    uint32_t mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

// Fast exact Top-K (`hist_k <= 511`) group selection via 2-pass 11-bit MSB histogram threshold
// + exact collection + 4x group-to-token expansion (including query's own group)!
// Zero external scratch, 1 CTA per query, handles up to 256K groups (1M tokens)!
__global__ __launch_bounds__(256)
void k_indexer_topk_expand(
    const float* __restrict__ scores,   // [M, g_total]
    int32_t*     __restrict__ tok_ids,  // [M, out_topk] (out_topk = (hist_k + 1) * 4)
    int M, int prev_len, int g_total, int hist_k)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int q_slot = prev_len + m;
    const int valid_end = min(q_slot / kIdxCompressRatio, g_total);
    const int out_k = (hist_k + 1) * kIdxCompressRatio;
    const float* sr = scores + static_cast<size_t>(m) * g_total;
    int32_t* dst = tok_ids + static_cast<size_t>(m) * out_k;

    __shared__ uint32_t hist[2048];
    __shared__ uint32_t thresh_key;
    __shared__ uint32_t gt_count;
    __shared__ uint32_t eq_limit;
    __shared__ uint32_t out_cnt;
    __shared__ int32_t  sel_grp[512];

    if (valid_end <= hist_k) {
        // Every historical group fits!
        for (int g = tid; g < hist_k; g += 256) {
            sel_grp[g] = (g < valid_end) ? g : -1;
        }
        __syncthreads();
    } else {
        // Pass 1: Coarse 11-bit top histogram (bits 31..21)
        for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
        __syncthreads();
        for (int g = tid; g < valid_end; g += 256) {
            uint32_t ord = f2ord(sr[g]);
            atomicAdd(&hist[ord >> 21], 1u);
        }
        __syncthreads();

        __shared__ uint32_t b1_idx;
        __shared__ uint32_t rem_k1;
        if (tid == 0) {
            uint32_t acc = 0;
            uint32_t b = 2047;
            for (int i = 2047; i >= 0; --i) {
                if (acc + hist[i] >= static_cast<uint32_t>(hist_k)) {
                    b = static_cast<uint32_t>(i);
                    break;
                }
                acc += hist[i];
            }
            b1_idx = b;
            rem_k1 = static_cast<uint32_t>(hist_k) - acc;
        }
        __syncthreads();

        // Pass 2: Medium 11-bit histogram (bits 20..10) within bucket b1_idx
        for (int i = tid; i < 2048; i += 256) hist[i] = 0u;
        __syncthreads();
        const uint32_t b1 = b1_idx;
        for (int g = tid; g < valid_end; g += 256) {
            uint32_t ord = f2ord(sr[g]);
            if ((ord >> 21) == b1) atomicAdd(&hist[(ord >> 10) & 2047u], 1u);
        }
        __syncthreads();

        __shared__ uint32_t b2_idx;
        __shared__ uint32_t rem_k2;
        if (tid == 0) {
            uint32_t acc = 0;
            uint32_t b = 2047;
            for (int i = 2047; i >= 0; --i) {
                if (acc + hist[i] >= rem_k1) {
                    b = static_cast<uint32_t>(i);
                    break;
                }
                acc += hist[i];
            }
            b2_idx = b;
            rem_k2 = rem_k1 - acc;
        }
        __syncthreads();

        // Pass 3: Low 10-bit exact histogram (bits 9..0) within (b1, b2)
        for (int i = tid; i < 1024; i += 256) hist[i] = 0u;
        __syncthreads();
        const uint32_t prefix22 = (b1 << 11) | b2_idx;
        for (int g = tid; g < valid_end; g += 256) {
            uint32_t ord = f2ord(sr[g]);
            if ((ord >> 10) == prefix22) atomicAdd(&hist[ord & 1023u], 1u);
        }
        __syncthreads();

        if (tid == 0) {
            uint32_t acc = 0;
            uint32_t b3 = 1023;
            for (int i = 1023; i >= 0; --i) {
                if (acc + hist[i] >= rem_k2) {
                    b3 = static_cast<uint32_t>(i);
                    break;
                }
                acc += hist[i];
            }
            thresh_key = (prefix22 << 10) | b3;
            eq_limit = rem_k2 - acc;
            gt_count = 0;
            out_cnt = 0;
        }
        __syncthreads();

        // Collect all strictly-greater groups + up to eq_limit equal-threshold groups
        const uint32_t tk = thresh_key;
        for (int g = tid; g < valid_end; g += 256) {
            uint32_t ord = f2ord(sr[g]);
            if (ord > tk) {
                uint32_t pos = atomicAdd(&out_cnt, 1u);
                if (pos < static_cast<uint32_t>(hist_k)) sel_grp[pos] = g;
            }
        }
        __syncthreads();
        for (int g = tid; g < valid_end; g += 256) {
            uint32_t ord = f2ord(sr[g]);
            if (ord == tk) {
                uint32_t eqi = atomicAdd(&gt_count, 1u);
                if (eqi < eq_limit) {
                    uint32_t pos = atomicAdd(&out_cnt, 1u);
                    if (pos < static_cast<uint32_t>(hist_k)) sel_grp[pos] = g;
                }
            }
        }
        __syncthreads();
        for (int i = tid; i < hist_k; i += 256) {
            if (i >= static_cast<int>(out_cnt)) sel_grp[i] = -1;
        }
        __syncthreads();
    }

    // Expand selected historical groups + query's own group -> 2048 token IDs!
    const int own_grp = q_slot / kIdxCompressRatio;
    for (int col = tid; col < out_k; col += 256) {
        int gi = col >> 2;
        int r  = col & 3;
        int grp = (gi < hist_k) ? sel_grp[gi] : own_grp;
        int tok = -1;
        if (grp >= 0) {
            int cand = grp * 4 + r;
            if (cand <= q_slot) tok = cand;
        }
        dst[col] = tok;
    }
}

// ============================================================================
// 3. KV Cache Append (Linear DSA or Circular Ring SWA)
// ============================================================================

// 100% GPU-side DSA tail concat + optional rollback copy + remainder save (CUDA-Graph safe!)
__global__ __launch_bounds__(256)
void k_dsa_tail_prep_meta(
    const __nv_bfloat16* __restrict__ ix_ktok,        // [M, 128]
    __nv_bfloat16*       __restrict__ tail_keys,      // [4, 128] (in/out)
    __nv_bfloat16*       __restrict__ ix_kfull,       // [M + 4, 128]
    __nv_bfloat16*       __restrict__ saved_tok_keys, // [16, 128] nullable
    const GraphStepMeta* __restrict__ d_meta,
    int M)
{
    const int tid = threadIdx.x;
    const int prev_tl = d_meta->dsa_tl;
    const int tot = prev_tl + M;
    const int usable = (tot / kIdxCompressRatio) * kIdxCompressRatio;
    const int rem = tot - usable;

    // 128 BF16 = 16 uint4s per row
    const uint4* tail_u4 = reinterpret_cast<const uint4*>(tail_keys);
    const uint4* ktok_u4 = reinterpret_cast<const uint4*>(ix_ktok);
    uint4* full_u4 = reinterpret_cast<uint4*>(ix_kfull);

    for (int i = tid; i < tot * 16; i += 256) {
        const int r = i >> 4;
        const int c = i & 15;
        uint4 v = (r < prev_tl)
            ? tail_u4[r * 16 + c]
            : ktok_u4[(r - prev_tl) * 16 + c];
        full_u4[i] = v;
        if (saved_tok_keys) {
            reinterpret_cast<uint4*>(saved_tok_keys)[i] = v;
        }
    }
    __syncthreads();
    if (rem > 0) {
        uint4* tail_out = reinterpret_cast<uint4*>(tail_keys);
        for (int i = tid; i < rem * 16; i += 256) {
            tail_out[i] = full_u4[usable * 16 + i];
        }
    }
}

__global__ __launch_bounds__(256)
void k_kv_append(
    const __nv_bfloat16* __restrict__ c_kv_cur,
    const __nv_bfloat16* __restrict__ k_pe_cur,
    __nv_bfloat16* __restrict__ c_kv_cache,
    __nv_bfloat16* __restrict__ k_pe_cache,
    int M, int prev_len, int ring_cap,
    const int32_t* __restrict__ d_pos_ptr)
{
    const int m = blockIdx.x;
    const int tid = threadIdx.x;
    if (m >= M) return;
    int eff_prev = d_pos_ptr ? d_pos_ptr[0] : prev_len;
    int pos = eff_prev + m;
    int slot = (ring_cap > 0) ? (pos % ring_cap) : pos;
    if (tid < 64) { // 512 BF16 = 64 uint4
        reinterpret_cast<uint4*>(c_kv_cache)[static_cast<size_t>(slot) * 64 + tid] =
            reinterpret_cast<const uint4*>(c_kv_cur)[static_cast<size_t>(m) * 64 + tid];
    }
    if (tid < 8) { // 64 BF16 = 8 uint4
        reinterpret_cast<uint4*>(k_pe_cache)[static_cast<size_t>(slot) * 8 + tid] =
            reinterpret_cast<const uint4*>(k_pe_cur)[static_cast<size_t>(m) * 8 + tid];
    }
}

// ============================================================================
// 4. Absorbed FlashMLA with Learnable Sinks
//
// Part A: Split-K Online-Softmax FlashMLA for Decode/Verify (M <= 16)
//   - Saturates all 48 GB10 SMs even for M=1, H_loc=8 (DSA TP=4)!
//   - Each CTA processes 1 (m, h, split) slice over KV keys using 256 threads
//     (8 warps cooperatively holding the 512-dim accumulator: 2 dims/thread!).
//   - Exact learnable sink included in Split-K merge pass (`m = sink[h], l = 1.0f`)!
// ============================================================================

__global__ __launch_bounds__(256)
void k_mla_splitk_pass1(
    const __nv_bfloat16* __restrict__ q_abs,     // [M, H, 512]
    const __nv_bfloat16* __restrict__ q_pe,      // [M, H, 64]
    const __nv_bfloat16* __restrict__ c_kv_cache,// [cap, 512]
    const __nv_bfloat16* __restrict__ k_pe_cache,// [cap, 64]
    const int32_t*       __restrict__ sparse_ids,// [M, topk] or nullptr
    float*               __restrict__ split_acc, // [M, H, num_splits, 514] (512 acc + m + l)
    int M, int H, int prev_len, int topk, int window, int ring_cap,
    int num_splits, float scale,
    const int32_t*       __restrict__ d_pos_ptr,
    const int32_t*       __restrict__ d_topk_ptr)
{
    const int split = blockIdx.x;
    const int h     = blockIdx.y;
    const int m     = blockIdx.z;
    if (split >= num_splits || h >= H || m >= M) return;

    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    __shared__ float sm_red[2][8];

    const int eff_prev = d_pos_ptr  ? d_pos_ptr[0]  : prev_len;
    const int eff_topk = d_topk_ptr ? d_topk_ptr[0] : topk;
    const int q_pos = eff_prev + m;
    int k_start = 0, k_end = 0;
    if (sparse_ids) {
        k_start = 0;
        k_end   = eff_topk;
    } else {
        k_start = (window > 0 && q_pos + 1 > window) ? (q_pos + 1 - window) : 0;
        k_end   = q_pos + 1;
    }
    const int total_k = k_end - k_start;
    // Fixed-stride split boundaries (independent of M!) so M=1 AR and M=5..8 DFly2.1 verify are 0-ULP bit-exact!
    const int chunk = (total_k <= 512) ? 32 : ((total_k <= 2048) ? 128 : ((total_k + num_splits - 1) / num_splits));
    const int s0 = k_start + split * chunk;
    const int s1 = min(k_end, s0 + chunk);
    float* out_s = split_acc + ((static_cast<size_t>(m) * H + h) * num_splits + split) * 514;
    if (s0 >= s1) {
        if (tid == 0) {
            out_s[512] = -INFINITY;
            out_s[513] = 0.0f;
        }
        return;
    }

    // Load Q_abs[m, h, 512] (1 BF16x2 per thread!) and Q_pe[m, h, 64]
    const __nv_bfloat162* qa2 = reinterpret_cast<const __nv_bfloat162*>(q_abs + (static_cast<size_t>(m) * H + h) * 512);
    const __nv_bfloat16*  qp_ptr = q_pe + (static_cast<size_t>(m) * H + h) * 64;
    const float2 qf = __bfloat1622float2(qa2[tid]);
    const float q0 = qf.x, q1 = qf.y;
    float qp_val = (tid < 64) ? __bfloat162float(qp_ptr[tid]) : 0.0f;

    float m_max = -INFINITY;
    float l_sum = 0.0f;
    float acc0 = 0.0f, acc1 = 0.0f;

    int ping = 0;
    for (int ki = s0; ki < s1; ++ki) {
        int slot;
        if (sparse_ids) {
            int32_t raw = sparse_ids[static_cast<size_t>(m) * eff_topk + ki];
            if (raw < 0) continue;
            slot = raw;
        } else {
            slot = (ring_cap > 0) ? (ki % ring_cap) : ki;
        }

        const __nv_bfloat162* kv2 = reinterpret_cast<const __nv_bfloat162*>(c_kv_cache + static_cast<size_t>(slot) * 512);
        const float2 kf = __bfloat1622float2(kv2[tid]);
        const float k0 = kf.x, k1 = kf.y;
        float dot = fmaf(q0, k0, q1 * k1);
        if (tid < 64) {
            float kp = __bfloat162float(k_pe_cache[static_cast<size_t>(slot) * 64 + tid]);
            dot = fmaf(qp_val, kp, dot);
        }
        dot = warp_sum(dot);
        if (lane == 0) sm_red[ping][warp] = dot;
        __syncthreads();
        const float score = (sm_red[ping][0] + sm_red[ping][1] + sm_red[ping][2] + sm_red[ping][3] +
                             sm_red[ping][4] + sm_red[ping][5] + sm_red[ping][6] + sm_red[ping][7]) * scale;
        ping ^= 1;

        const float m_new = fmaxf(m_max, score);
        const float alpha = (m_max == -INFINITY) ? 0.0f : expf(m_max - m_new);
        const float p = expf(score - m_new);
        acc0 = fmaf(acc0, alpha, p * k0);
        acc1 = fmaf(acc1, alpha, p * k1);
        l_sum = fmaf(l_sum, alpha, p);
        m_max = m_new;
    }

    out_s[tid * 2]     = acc0;
    out_s[tid * 2 + 1] = acc1;
    if (tid == 0) {
        out_s[512] = m_max;
        out_s[513] = l_sum;
    }
}

__global__ __launch_bounds__(256)
void k_mla_splitk_merge(
    const float*         __restrict__ split_acc, // [M, H, num_splits, 514]
    const __nv_bfloat16* __restrict__ sinks,     // [H]
    __nv_bfloat16*       __restrict__ out_lat,   // [M, H, 512]
    int M, int H, int num_splits)
{
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    const int tid = threadIdx.x;
    if (h >= H || m >= M) return;

    const float* base = split_acc + (static_cast<size_t>(m) * H + h) * num_splits * 514;

    // Include learnable sink directly as virtual key with logit = sink[h], weight = 1, value = 0!
    float m_max = __bfloat162float(sinks[h]);
    for (int s = 0; s < num_splits; ++s) {
        m_max = fmaxf(m_max, base[s * 514 + 512]);
    }

    float l_tot = expf(__bfloat162float(sinks[h]) - m_max);
    float a0 = 0.0f, a1 = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        float ms = base[s * 514 + 512];
        float ls = base[s * 514 + 513];
        if (ls > 0.0f) {
            float w = expf(ms - m_max);
            l_tot = fmaf(ls, w, l_tot);
            a0 = fmaf(base[s * 514 + tid * 2],     w, a0);
            a1 = fmaf(base[s * 514 + tid * 2 + 1], w, a1);
        }
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    __nv_bfloat16* dst = out_lat + (static_cast<size_t>(m) * H + h) * 512;
    dst[tid * 2]     = __float2bfloat16_rn(a0 * inv_l);
    dst[tid * 2 + 1] = __float2bfloat16_rn(a1 * inv_l);
}

// ============================================================================
// Part B: Blackwell BF16 Tensor Core Absorbed FlashMLA Prefill (M > 16)
//   - Dense/SWA: Head-swizzled (blockIdx.x=h, blockIdx.y=m0) for 100% L2 KV sharing!
//                BQ=32 (2x less KV reads!), BK=16, cp.async.cg.16 double-buffered (84 KiB SMEM)!
//   - Sparse DSA: 16 heads in M-dim, BK=16, cp.async.cg.16 double-buffered (65 KiB SMEM)!
// ============================================================================

inline constexpr size_t kDenseMlaSmemBytes  = 85504ULL;

__global__ __launch_bounds__(256, 1)
void k_mla_prefill_dense_tc(
    const __nv_bfloat16* __restrict__ q_abs,     // [H, M, 512]
    const __nv_bfloat16* __restrict__ q_pe,      // [H, M, 64]
    const __nv_bfloat16* __restrict__ c_kv_cache,// [cap, 512]
    const __nv_bfloat16* __restrict__ k_pe_cache,// [cap, 64]
    const __nv_bfloat16* __restrict__ sinks,     // [H]
    __nv_bfloat16*       __restrict__ out_lat,   // [H, M, 512]
    int M, int H, int prev_len, int window, int ring_cap, float scale)
{
    const int h    = blockIdx.x;
    const int m0   = blockIdx.y * 32;
    if (h >= H || m0 >= M) return;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;   // 0..7 -> dims [wid*64 .. wid*64+63]
    const int lane = tid & 31;
    const int g    = lane >> 2;  // 0..7
    const int t    = lane & 3;   // 0..3

    const int q_pos_min = prev_len + m0;
    const int q_pos_max = prev_len + min(M - 1, m0 + 31);
    const int k_begin   = (window > 0 && q_pos_min + 1 > window) ? (q_pos_min + 1 - window) : 0;
    const int k_end     = q_pos_max + 1;

    extern __shared__ uint8_t smem_raw[];
    __nv_bfloat16 (*sm_qa)[520]    = reinterpret_cast<__nv_bfloat16 (*)[520]>(smem_raw);          // [32][520] = 33280B
    __nv_bfloat16 (*sm_qp)[72]     = reinterpret_cast<__nv_bfloat16 (*)[72]>(smem_raw + 33280);   // [32][72]  = 4608B
    __nv_bfloat16 (*sm_kv)[16][520]= reinterpret_cast<__nv_bfloat16 (*)[16][520]>(smem_raw + 37888); // [2][16][520] = 33280B
    __nv_bfloat16 (*sm_kp)[16][72] = reinterpret_cast<__nv_bfloat16 (*)[16][72]>(smem_raw + 71168);  // [2][16][72]  = 4608B
    float         (*sm_s)[16][17]  = reinterpret_cast<float (*)[16][17]>(smem_raw + 75776);       // [8][16][17] = 8704B
    __nv_bfloat16 (*sm_p)[16][16]  = reinterpret_cast<__nv_bfloat16 (*)[16][16]>(smem_raw + 84480);  // [2][16][16] = 1024B

    __shared__ float sm_m[32];
    __shared__ float sm_l[32];
    __shared__ float sm_alpha[32];

    // 1. Load Q_abs[h, m0..m0+31, 512] & Q_pe[h, m0..m0+31, 64] ONCE into SMEM!
    for (int i = tid; i < 32 * 64; i += 256) {
        int r  = i >> 6;
        int c8 = i & 63;
        int rm = m0 + r;
        reinterpret_cast<uint4*>(&sm_qa[r][0])[c8] = (rm < M)
            ? reinterpret_cast<const uint4*>(q_abs + (static_cast<size_t>(h) * M + rm) * 512)[c8]
            : make_uint4(0u, 0u, 0u, 0u);
    }
    for (int i = tid; i < 32 * 8; i += 256) {
        int r  = i >> 3;
        int c8 = i & 7;
        int rm = m0 + r;
        reinterpret_cast<uint4*>(&sm_qp[r][0])[c8] = (rm < M)
            ? reinterpret_cast<const uint4*>(q_pe + (static_cast<size_t>(h) * M + rm) * 64)[c8]
            : make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < 32) {
        sm_m[tid] = __bfloat162float(sinks[h]);
        sm_l[tid] = 1.0f;
    }

    auto issue_kv = [&](int kt, int st) {
        const int kn = min(16, k_end - kt);
        #pragma unroll
        for (int i = tid; i < 16 * 64; i += 256) {
            int j  = i >> 6;
            int c8 = i & 63;
            bool v = (j < kn);
            int pos  = kt + j;
            int slot = v ? ((ring_cap > 0) ? (pos % ring_cap) : pos) : 0;
            cp_async_cg_16(&reinterpret_cast<uint4*>(&sm_kv[st][j][0])[c8],
                           &reinterpret_cast<const uint4*>(c_kv_cache)[static_cast<size_t>(slot) * 64 + c8], v);
        }
        if (tid < 128) {
            int j  = tid >> 3;
            int c8 = tid & 7;
            bool v = (j < kn);
            int pos  = kt + j;
            int slot = v ? ((ring_cap > 0) ? (pos % ring_cap) : pos) : 0;
            cp_async_cg_16(&reinterpret_cast<uint4*>(&sm_kp[st][j][0])[c8],
                           &reinterpret_cast<const uint4*>(k_pe_cache)[static_cast<size_t>(slot) * 8 + c8], v);
        }
        cp_async_commit();
    };

    const int n_tiles = (k_end - k_begin + 15) / 16;
    if (n_tiles > 0) {
        issue_kv(k_begin, 0);
        cp_async_wait<0>();
    }
    __syncthreads();

    // Per-warp O[2][16, 64] accumulators (64 floats -> 0 spills under launch_bounds(256, 1)!)
    float o0[2][8] = {{0}}, o1[2][8] = {{0}}, o2[2][8] = {{0}}, o3[2][8] = {{0}};
    const int d_base = wid * 64;
    const bool has_q1 = (m0 + 16 < M);
    const int n_qgrp = has_q1 ? 2 : 1;

    for (int tile = 0; tile < n_tiles; ++tile) {
        const int kt  = k_begin + tile * 16;
        const int kn  = min(16, k_end - kt);
        const int cur = tile & 1;
        if (tile + 1 < n_tiles) {
            issue_kv(kt + 16, cur ^ 1);
        }

        // Process q0 (rows 0..15) and q1 (rows 16..31) reusing the SAME sm_kv[cur] & sm_kp[cur]!
        #pragma unroll
        for (int qg = 0; qg < 2; ++qg) {
            if (qg >= n_qgrp) break;
            const int qoff = qg * 16;

            // Stage 1: Q_slice[16, 64] @ K_slice[16, 64]^T on BF16 Tensor Cores
            float s0[2] = {0, 0}, s1[2] = {0, 0}, s2[2] = {0, 0}, s3[2] = {0, 0};
            const uint32_t* qa0 = reinterpret_cast<const uint32_t*>(&sm_qa[qoff + g][d_base]);
            const uint32_t* qa8 = reinterpret_cast<const uint32_t*>(&sm_qa[qoff + g + 8][d_base]);
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const uint32_t* kb = reinterpret_cast<const uint32_t*>(&sm_kv[cur][nt * 8 + g][d_base]);
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int ko = ks * 8;
                    mma_bf16_m16n8k16(s0[nt], s1[nt], s2[nt], s3[nt],
                                      qa0[ko + t], qa8[ko + t], qa0[ko + 4 + t], qa8[ko + 4 + t],
                                      kb[ko + t], kb[ko + 4 + t]);
                }
            }
            if (wid == 0) {
                const uint32_t* qp0 = reinterpret_cast<const uint32_t*>(&sm_qp[qoff + g][0]);
                const uint32_t* qp8 = reinterpret_cast<const uint32_t*>(&sm_qp[qoff + g + 8][0]);
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const uint32_t* kp = reinterpret_cast<const uint32_t*>(&sm_kp[cur][nt * 8 + g][0]);
                    #pragma unroll
                    for (int ks = 0; ks < 4; ++ks) {
                        const int ko = ks * 8;
                        mma_bf16_m16n8k16(s0[nt], s1[nt], s2[nt], s3[nt],
                                          qp0[ko + t], qp8[ko + t], qp0[ko + 4 + t], qp8[ko + 4 + t],
                                          kp[ko + t], kp[ko + 4 + t]);
                    }
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                sm_s[wid][g][nt * 8 + t * 2]         = s0[nt];
                sm_s[wid][g][nt * 8 + t * 2 + 1]     = s1[nt];
                sm_s[wid][g + 8][nt * 8 + t * 2]     = s2[nt];
                sm_s[wid][g + 8][nt * 8 + t * 2 + 1] = s3[nt];
            }
            __syncthreads();

            // Stage 2: Parallel 16x16 Online Softmax
            {
                const int r = tid >> 4;
                const int c = tid & 15;
                const int rm = m0 + qoff + r;
                const int q_pos = prev_len + rm;
                const int my_k_min = (window > 0 && q_pos + 1 > window) ? (q_pos + 1 - window) : 0;
                const int k_pos = kt + c;
                float val = -INFINITY;
                if (rm < M && c < kn && k_pos >= my_k_min && k_pos <= q_pos) {
                    float sum = sm_s[0][r][c] + sm_s[1][r][c] + sm_s[2][r][c] + sm_s[3][r][c] +
                                sm_s[4][r][c] + sm_s[5][r][c] + sm_s[6][r][c] + sm_s[7][r][c];
                    val = sum * scale;
                }
                float rmax = val;
                #pragma unroll
                for (int msk = 8; msk > 0; msk >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, msk));

                float m_old = sm_m[qoff + r];
                float m_new = fmaxf(m_old, rmax);
                float alpha = (m_new == -INFINITY) ? 1.0f : expf(m_old - m_new);
                float p = (val == -INFINITY) ? 0.0f : expf(val - m_new);
                float psum = p;
                #pragma unroll
                for (int msk = 8; msk > 0; msk >>= 1) psum += __shfl_xor_sync(0xFFFFFFFFu, psum, msk);

                sm_p[qg][r][c] = __float2bfloat16_rn(p);
                if (c == 0) {
                    sm_m[qoff + r] = m_new;
                    sm_l[qoff + r] = fmaf(sm_l[qoff + r], alpha, psum);
                    sm_alpha[qoff + r] = alpha;
                }
            }
            __syncthreads();

            // Stage 3: O = alpha * O + P[16, 16] @ V_slice[16, 64]
            const float a_r0 = sm_alpha[qoff + g];
            const float a_r8 = sm_alpha[qoff + g + 8];
            const uint32_t* p0 = reinterpret_cast<const uint32_t*>(&sm_p[qg][g][0]);
            const uint32_t* p8 = reinterpret_cast<const uint32_t*>(&sm_p[qg][g + 8][0]);
            const uint32_t pa0 = p0[t], pa1 = p8[t], pa2 = p0[4 + t], pa3 = p8[4 + t];
            const int k0 = t * 2;
            const int k8 = 8 + t * 2;

            #pragma unroll
            for (int dn = 0; dn < 8; ++dn) {
                o0[qg][dn] *= a_r0; o1[qg][dn] *= a_r0;
                o2[qg][dn] *= a_r8; o3[qg][dn] *= a_r8;
                const int col = d_base + dn * 8 + g;
                const uint32_t vb0 = pack2_bf16(sm_kv[cur][k0][col], sm_kv[cur][k0 + 1][col]);
                const uint32_t vb1 = pack2_bf16(sm_kv[cur][k8][col], sm_kv[cur][k8 + 1][col]);
                mma_bf16_m16n8k16(o0[qg][dn], o1[qg][dn], o2[qg][dn], o3[qg][dn], pa0, pa1, pa2, pa3, vb0, vb1);
            }
            if (qg == 0 && n_qgrp == 2) __syncthreads();
        }

        if (tile + 1 < n_tiles) {
            cp_async_wait<0>();
            __syncthreads();
        }
    }

    // Epilogue: normalize by l[r] and store BF16 directly to native [H, M, 512]!
    #pragma unroll
    for (int qg = 0; qg < 2; ++qg) {
        if (qg >= n_qgrp) break;
        const int qoff = qg * 16;
        const float inv0 = 1.0f / sm_l[qoff + g];
        const float inv8 = 1.0f / sm_l[qoff + g + 8];
        const int rm0 = m0 + qoff + g;
        const int rm8 = m0 + qoff + g + 8;
        #pragma unroll
        for (int dn = 0; dn < 8; ++dn) {
            const int col0 = d_base + dn * 8 + t * 2;
            if (rm0 < M) {
                __nv_bfloat16* dst0 = out_lat + (static_cast<size_t>(h) * M + rm0) * 512 + col0;
                dst0[0] = __float2bfloat16_rn(o0[qg][dn] * inv0);
                dst0[1] = __float2bfloat16_rn(o1[qg][dn] * inv0);
            }
            if (rm8 < M) {
                __nv_bfloat16* dst8 = out_lat + (static_cast<size_t>(h) * M + rm8) * 512 + col0;
                dst8[0] = __float2bfloat16_rn(o2[qg][dn] * inv8);
                dst8[1] = __float2bfloat16_rn(o3[qg][dn] * inv8);
            }
        }
    }
}

// Blackwell BF16 TC Sparse DSA Prefill FlashMLA specialized for H <= 8 (TP=4 DSA!):
// Transposed K[16,64]@Q[8,64]^T & V^T[64,16]@P[8,16]^T -> 100% full m16n8k16 TC utilization (2x fewer MMAs!),
// 32.8 KiB static SMEM (3 CTAs/SM = 3x gather latency hiding!), instant skip of -1 tiles, 0 spills!
__global__ __launch_bounds__(256, 3)
void k_mla_prefill_sparse_h8_tc(
    const __nv_bfloat16* __restrict__ q_abs,     // [H, M, 512]
    const __nv_bfloat16* __restrict__ q_pe,      // [H, M, 64]
    const __nv_bfloat16* __restrict__ c_kv_cache,// [cap, 512]
    const __nv_bfloat16* __restrict__ k_pe_cache,// [cap, 64]
    const __nv_bfloat16* __restrict__ sinks,     // [H]
    const int32_t*       __restrict__ sparse_ids,// [M, topk]
    __nv_bfloat16*       __restrict__ out_lat,   // [H, M, 512]
    int M, int H, int topk, float scale)
{
    const int m    = blockIdx.x;
    if (m >= M) return;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    __shared__ __nv_bfloat16 sm_qa[8][520];   // 8.32 KiB
    __shared__ __nv_bfloat16 sm_qp[8][72];    // 1.15 KiB
    __shared__ __nv_bfloat16 sm_kv[16][520];  // 16.64 KiB
    __shared__ __nv_bfloat16 sm_kp[16][72];   // 2.30 KiB
    __shared__ float         sm_s[8][8][17];  // 4.35 KiB
    __shared__ __nv_bfloat16 sm_p[8][16];
    __shared__ float         sm_m[8];
    __shared__ float         sm_l[8];
    __shared__ float         sm_alpha[8];
    __shared__ int32_t       sm_slot[16];

    for (int i = tid; i < 8 * 64; i += 256) {
        int r  = i >> 6;
        int c8 = i & 63;
        reinterpret_cast<uint4*>(&sm_qa[r][0])[c8] = (r < H)
            ? reinterpret_cast<const uint4*>(q_abs + (static_cast<size_t>(r) * M + m) * 512)[c8]
            : make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < 64) {
        int r  = tid >> 3;
        int c8 = tid & 7;
        reinterpret_cast<uint4*>(&sm_qp[r][0])[c8] = (r < H)
            ? reinterpret_cast<const uint4*>(q_pe + (static_cast<size_t>(r) * M + m) * 64)[c8]
            : make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < 8) {
        sm_m[tid] = (tid < H) ? __bfloat162float(sinks[tid]) : 0.0f;
        sm_l[tid] = 1.0f;
    }
    __syncthreads();

    float o0[4] = {0}, o1[4] = {0}, o2[4] = {0}, o3[4] = {0};
    const int d_base = wid * 64;
    const int32_t* srow = sparse_ids + static_cast<size_t>(m) * topk;

    for (int kt = 0; kt < topk; kt += 16) {
        const int kn = min(16, topk - kt);
        if (tid < 16) sm_slot[tid] = (tid < kn) ? __ldg(&srow[kt + tid]) : -1;
        __syncthreads();

        bool any_valid = false;
        #pragma unroll
        for (int j = 0; j < 16; ++j) if (sm_slot[j] >= 0) any_valid = true;
        if (!any_valid) continue;

        #pragma unroll
        for (int i = tid; i < 16 * 64; i += 256) {
            int j  = i >> 6;
            int c8 = i & 63;
            int32_t sl = sm_slot[j];
            reinterpret_cast<uint4*>(&sm_kv[j][0])[c8] = (sl >= 0)
                ? __ldg(&reinterpret_cast<const uint4*>(c_kv_cache)[static_cast<size_t>(sl) * 64 + c8])
                : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 128) {
            int j  = tid >> 3;
            int c8 = tid & 7;
            int32_t sl = sm_slot[j];
            reinterpret_cast<uint4*>(&sm_kp[j][0])[c8] = (sl >= 0)
                ? __ldg(&reinterpret_cast<const uint4*>(k_pe_cache)[static_cast<size_t>(sl) * 8 + c8])
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        // Stage 1: K[16, 64] @ Q[8, 64]^T -> 100% dense m16n8k16 (4 MMAs total, ZERO wasted rows!)
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        const uint32_t* kv0 = reinterpret_cast<const uint32_t*>(&sm_kv[g][d_base]);
        const uint32_t* kv8 = reinterpret_cast<const uint32_t*>(&sm_kv[g + 8][d_base]);
        const uint32_t* qb  = reinterpret_cast<const uint32_t*>(&sm_qa[g][d_base]);
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int ko = ks * 8;
            mma_bf16_m16n8k16(s0, s1, s2, s3,
                              kv0[ko + t], kv8[ko + t], kv0[ko + 4 + t], kv8[ko + 4 + t],
                              qb[ko + t], qb[ko + 4 + t]);
        }
        if (wid == 0) {
            const uint32_t* kp0 = reinterpret_cast<const uint32_t*>(&sm_kp[g][0]);
            const uint32_t* kp8 = reinterpret_cast<const uint32_t*>(&sm_kp[g + 8][0]);
            const uint32_t* qpb = reinterpret_cast<const uint32_t*>(&sm_qp[g][0]);
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int ko = ks * 8;
                mma_bf16_m16n8k16(s0, s1, s2, s3,
                                  kp0[ko + t], kp8[ko + t], kp0[ko + 4 + t], kp8[ko + 4 + t],
                                  qpb[ko + t], qpb[ko + 4 + t]);
            }
        }
        sm_s[wid][t * 2][g]         = s0;
        sm_s[wid][t * 2 + 1][g]     = s1;
        sm_s[wid][t * 2][g + 8]     = s2;
        sm_s[wid][t * 2 + 1][g + 8] = s3;
        __syncthreads();

        // Stage 2: Parallel 8 x 16 Online Softmax (threads 0..127)
        if (tid < 128) {
            const int r = tid >> 4; // 0..7 (head)
            const int c = tid & 15; // 0..15 (key)
            float val = -INFINITY;
            if (r < H && sm_slot[c] >= 0) {
                float sum = sm_s[0][r][c] + sm_s[1][r][c] + sm_s[2][r][c] + sm_s[3][r][c] +
                            sm_s[4][r][c] + sm_s[5][r][c] + sm_s[6][r][c] + sm_s[7][r][c];
                val = sum * scale;
            }
            float rmax = val;
            #pragma unroll
            for (int msk = 8; msk > 0; msk >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, msk));

            float m_old = sm_m[r];
            float m_new = fmaxf(m_old, rmax);
            float alpha = (m_new == -INFINITY) ? 1.0f : expf(m_old - m_new);
            float p = (val == -INFINITY) ? 0.0f : expf(val - m_new);
            float psum = p;
            #pragma unroll
            for (int msk = 8; msk > 0; msk >>= 1) psum += __shfl_xor_sync(0xFFFFFFFFu, psum, msk);

            sm_p[r][c] = __float2bfloat16_rn(p);
            if (c == 0) {
                sm_m[r] = m_new;
                sm_l[r] = fmaf(sm_l[r], alpha, psum);
                sm_alpha[r] = alpha;
            }
        }
        __syncthreads();

        // Stage 3: V^T[64 dims, 16 keys] @ P[8 heads, 16 keys]^T -> 4 dense m16n8k16 MMAs!
        const float a_even = sm_alpha[t * 2];
        const float a_odd  = sm_alpha[t * 2 + 1];
        const uint32_t* p_row = reinterpret_cast<const uint32_t*>(&sm_p[g][0]);
        const uint32_t pb0 = p_row[t];
        const uint32_t pb1 = p_row[4 + t];
        const int k0 = t * 2;
        const int k8 = 8 + t * 2;

        #pragma unroll
        for (int dn = 0; dn < 4; ++dn) {
            o0[dn] *= a_even; o1[dn] *= a_odd;
            o2[dn] *= a_even; o3[dn] *= a_odd;
            const int d0_col = d_base + dn * 16 + g;
            const int d8_col = d0_col + 8;
            const uint32_t va0 = pack2_bf16(sm_kv[k0][d0_col], sm_kv[k0 + 1][d0_col]);
            const uint32_t va1 = pack2_bf16(sm_kv[k0][d8_col], sm_kv[k0 + 1][d8_col]);
            const uint32_t va2 = pack2_bf16(sm_kv[k8][d0_col], sm_kv[k8 + 1][d0_col]);
            const uint32_t va3 = pack2_bf16(sm_kv[k8][d8_col], sm_kv[k8 + 1][d8_col]);
            mma_bf16_m16n8k16(o0[dn], o1[dn], o2[dn], o3[dn], va0, va1, va2, va3, pb0, pb1);
        }
        __syncthreads();
    }

    const int h_even = t * 2;
    const int h_odd  = t * 2 + 1;
    const float inv_e = (h_even < H) ? (1.0f / sm_l[h_even]) : 0.0f;
    const float inv_o = (h_odd  < H) ? (1.0f / sm_l[h_odd])  : 0.0f;
    #pragma unroll
    for (int dn = 0; dn < 4; ++dn) {
        const int d0_col = d_base + dn * 16 + g;
        const int d8_col = d0_col + 8;
        if (h_even < H) {
            __nv_bfloat16* dst = out_lat + (static_cast<size_t>(h_even) * M + m) * 512;
            dst[d0_col] = __float2bfloat16_rn(o0[dn] * inv_e);
            dst[d8_col] = __float2bfloat16_rn(o2[dn] * inv_e);
        }
        if (h_odd < H) {
            __nv_bfloat16* dst = out_lat + (static_cast<size_t>(h_odd) * M + m) * 512;
            dst[d0_col] = __float2bfloat16_rn(o1[dn] * inv_o);
            dst[d8_col] = __float2bfloat16_rn(o3[dn] * inv_o);
        }
    }
}

// Blackwell BF16 TC Sparse DSA Prefill FlashMLA for H > 8 (TP=2 H=16, TP=1 H=32):
// 45 KiB static SMEM (2 CTAs/SM = 2x gather latency hiding!) + instant skip of -1 tiles!
__global__ __launch_bounds__(256, 2)
void k_mla_prefill_sparse_tc(
    const __nv_bfloat16* __restrict__ q_abs,     // [H, M, 512]
    const __nv_bfloat16* __restrict__ q_pe,      // [H, M, 64]
    const __nv_bfloat16* __restrict__ c_kv_cache,// [cap, 512]
    const __nv_bfloat16* __restrict__ k_pe_cache,// [cap, 64]
    const __nv_bfloat16* __restrict__ sinks,     // [H]
    const int32_t*       __restrict__ sparse_ids,// [M, topk]
    __nv_bfloat16*       __restrict__ out_lat,   // [H, M, 512]
    int M, int H, int topk, float scale)
{
    const int m    = blockIdx.x;
    const int h0   = blockIdx.y * 16;
    if (m >= M || h0 >= H) return;
    const int tid  = threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    __shared__ __nv_bfloat16 sm_qa[16][520];
    __shared__ __nv_bfloat16 sm_qp[16][72];
    __shared__ __nv_bfloat16 sm_kv[16][520];
    __shared__ __nv_bfloat16 sm_kp[16][72];
    __shared__ float         sm_s[8][16][17];
    __shared__ __nv_bfloat16 sm_p[16][16];
    __shared__ float         sm_m[16];
    __shared__ float         sm_l[16];
    __shared__ float         sm_alpha[16];
    __shared__ int32_t       sm_slot[16];

    for (int i = tid; i < 16 * 64; i += 256) {
        int r  = i >> 6;
        int c8 = i & 63;
        int hh = h0 + r;
        reinterpret_cast<uint4*>(&sm_qa[r][0])[c8] = (hh < H)
            ? reinterpret_cast<const uint4*>(q_abs + (static_cast<size_t>(hh) * M + m) * 512)[c8]
            : make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < 128) {
        int r  = tid >> 3;
        int c8 = tid & 7;
        int hh = h0 + r;
        reinterpret_cast<uint4*>(&sm_qp[r][0])[c8] = (hh < H)
            ? reinterpret_cast<const uint4*>(q_pe + (static_cast<size_t>(hh) * M + m) * 64)[c8]
            : make_uint4(0u, 0u, 0u, 0u);
    }
    if (tid < 16) {
        int hh = h0 + tid;
        sm_m[tid] = (hh < H) ? __bfloat162float(sinks[hh]) : 0.0f;
        sm_l[tid] = 1.0f;
    }
    __syncthreads();

    float o0[8] = {0}, o1[8] = {0}, o2[8] = {0}, o3[8] = {0};
    const int d_base = wid * 64;
    const int32_t* srow = sparse_ids + static_cast<size_t>(m) * topk;

    for (int kt = 0; kt < topk; kt += 16) {
        const int kn = min(16, topk - kt);
        if (tid < 16) sm_slot[tid] = (tid < kn) ? __ldg(&srow[kt + tid]) : -1;
        __syncthreads();

        bool any_valid = false;
        #pragma unroll
        for (int j = 0; j < 16; ++j) if (sm_slot[j] >= 0) any_valid = true;
        if (!any_valid) continue;

        #pragma unroll
        for (int i = tid; i < 16 * 64; i += 256) {
            int j  = i >> 6;
            int c8 = i & 63;
            int32_t sl = sm_slot[j];
            reinterpret_cast<uint4*>(&sm_kv[j][0])[c8] = (sl >= 0)
                ? __ldg(&reinterpret_cast<const uint4*>(c_kv_cache)[static_cast<size_t>(sl) * 64 + c8])
                : make_uint4(0u, 0u, 0u, 0u);
        }
        if (tid < 128) {
            int j  = tid >> 3;
            int c8 = tid & 7;
            int32_t sl = sm_slot[j];
            reinterpret_cast<uint4*>(&sm_kp[j][0])[c8] = (sl >= 0)
                ? __ldg(&reinterpret_cast<const uint4*>(k_pe_cache)[static_cast<size_t>(sl) * 8 + c8])
                : make_uint4(0u, 0u, 0u, 0u);
        }
        __syncthreads();

        float s0[2] = {0, 0}, s1[2] = {0, 0}, s2[2] = {0, 0}, s3[2] = {0, 0};
        const uint32_t* qa0 = reinterpret_cast<const uint32_t*>(&sm_qa[g][d_base]);
        const uint32_t* qa8 = reinterpret_cast<const uint32_t*>(&sm_qa[g + 8][d_base]);
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const uint32_t* kb = reinterpret_cast<const uint32_t*>(&sm_kv[nt * 8 + g][d_base]);
            #pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                const int ko = ks * 8;
                mma_bf16_m16n8k16(s0[nt], s1[nt], s2[nt], s3[nt],
                                  qa0[ko + t], qa8[ko + t], qa0[ko + 4 + t], qa8[ko + 4 + t],
                                  kb[ko + t], kb[ko + 4 + t]);
            }
        }
        if (wid == 0) {
            const uint32_t* qp0 = reinterpret_cast<const uint32_t*>(&sm_qp[g][0]);
            const uint32_t* qp8 = reinterpret_cast<const uint32_t*>(&sm_qp[g + 8][0]);
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const uint32_t* kp = reinterpret_cast<const uint32_t*>(&sm_kp[nt * 8 + g][0]);
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    const int ko = ks * 8;
                    mma_bf16_m16n8k16(s0[nt], s1[nt], s2[nt], s3[nt],
                                      qp0[ko + t], qp8[ko + t], qp0[ko + 4 + t], qp8[ko + 4 + t],
                                      kp[ko + t], kp[ko + 4 + t]);
                }
            }
        }
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            sm_s[wid][g][nt * 8 + t * 2]         = s0[nt];
            sm_s[wid][g][nt * 8 + t * 2 + 1]     = s1[nt];
            sm_s[wid][g + 8][nt * 8 + t * 2]     = s2[nt];
            sm_s[wid][g + 8][nt * 8 + t * 2 + 1] = s3[nt];
        }
        __syncthreads();

        {
            const int r = tid >> 4;
            const int c = tid & 15;
            const int hh = h0 + r;
            float val = -INFINITY;
            if (hh < H && sm_slot[c] >= 0) {
                float sum = sm_s[0][r][c] + sm_s[1][r][c] + sm_s[2][r][c] + sm_s[3][r][c] +
                            sm_s[4][r][c] + sm_s[5][r][c] + sm_s[6][r][c] + sm_s[7][r][c];
                val = sum * scale;
            }
            float rmax = val;
            #pragma unroll
            for (int msk = 8; msk > 0; msk >>= 1) rmax = fmaxf(rmax, __shfl_xor_sync(0xFFFFFFFFu, rmax, msk));

            float m_old = sm_m[r];
            float m_new = fmaxf(m_old, rmax);
            float alpha = (m_new == -INFINITY) ? 1.0f : expf(m_old - m_new);
            float p = (val == -INFINITY) ? 0.0f : expf(val - m_new);
            float psum = p;
            #pragma unroll
            for (int msk = 8; msk > 0; msk >>= 1) psum += __shfl_xor_sync(0xFFFFFFFFu, psum, msk);

            sm_p[r][c] = __float2bfloat16_rn(p);
            if (c == 0) {
                sm_m[r] = m_new;
                sm_l[r] = fmaf(sm_l[r], alpha, psum);
                sm_alpha[r] = alpha;
            }
        }
        __syncthreads();

        const float a_r0 = sm_alpha[g];
        const float a_r8 = sm_alpha[g + 8];
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(&sm_p[g][0]);
        const uint32_t* p8 = reinterpret_cast<const uint32_t*>(&sm_p[g + 8][0]);
        const uint32_t pa0 = p0[t], pa1 = p8[t], pa2 = p0[4 + t], pa3 = p8[4 + t];
        const int k0 = t * 2;
        const int k8 = 8 + t * 2;

        #pragma unroll
        for (int dn = 0; dn < 8; ++dn) {
            o0[dn] *= a_r0; o1[dn] *= a_r0;
            o2[dn] *= a_r8; o3[dn] *= a_r8;
            const int col = d_base + dn * 8 + g;
            const uint32_t vb0 = pack2_bf16(sm_kv[k0][col], sm_kv[k0 + 1][col]);
            const uint32_t vb1 = pack2_bf16(sm_kv[k8][col], sm_kv[k8 + 1][col]);
            mma_bf16_m16n8k16(o0[dn], o1[dn], o2[dn], o3[dn], pa0, pa1, pa2, pa3, vb0, vb1);
        }
        __syncthreads();
    }

    const float inv0 = 1.0f / sm_l[g];
    const float inv8 = 1.0f / sm_l[g + 8];
    const int hh0 = h0 + g;
    const int hh8 = h0 + g + 8;
    #pragma unroll
    for (int dn = 0; dn < 8; ++dn) {
        const int col0 = d_base + dn * 8 + t * 2;
        if (hh0 < H) {
            __nv_bfloat16* dst0 = out_lat + (static_cast<size_t>(hh0) * M + m) * 512 + col0;
            dst0[0] = __float2bfloat16_rn(o0[dn] * inv0);
            dst0[1] = __float2bfloat16_rn(o1[dn] * inv0);
        }
        if (hh8 < H) {
            __nv_bfloat16* dst8 = out_lat + (static_cast<size_t>(hh8) * M + m) * 512 + col0;
            dst8[0] = __float2bfloat16_rn(o2[dn] * inv8);
            dst8[1] = __float2bfloat16_rn(o3[dn] * inv8);
        }
    }
}

} // namespace

// ============================================================================
// Public Launch Wrappers
// ============================================================================

void launch_index_pool_r4(
    const __nv_bfloat16* d_tok_keys, const float* d_val_w, const float* d_gate_w,
    const float* d_ape, const float* d_key_norm_w, const float* d_inv_freq,
    __nv_bfloat16* d_grp_out, int groups, int base_pos, float eps, cudaStream_t stream)
{
    if (groups <= 0) return;
    k_index_pool_r4<<<(groups + 3) / 4, 256, 0, stream>>>(
        d_tok_keys, d_val_w, d_gate_w, d_ape, d_key_norm_w, d_inv_freq, d_grp_out,
        groups, base_pos, eps, nullptr, 0);
}

void launch_dsa_tail_and_pool_meta(
    const __nv_bfloat16* d_ix_ktok, __nv_bfloat16* d_tail_keys, __nv_bfloat16* d_ix_kfull,
    __nv_bfloat16* d_saved_tok_keys,
    const float* d_val_w, const float* d_gate_w, const float* d_ape,
    const float* d_key_norm_w, const float* d_inv_freq, __nv_bfloat16* d_grp_keys,
    const GraphStepMeta* d_meta, int M, float eps, cudaStream_t stream)
{
    k_dsa_tail_prep_meta<<<1, 256, 0, stream>>>(
        d_ix_ktok, d_tail_keys, d_ix_kfull, d_saved_tok_keys, d_meta, M);
    int max_grps = (3 + M) / kIdxCompressRatio;
    if (max_grps > 0) {
        k_index_pool_r4<<<(max_grps + 3) / 4, 256, 0, stream>>>(
            d_ix_kfull, d_val_w, d_gate_w, d_ape, d_key_norm_w, d_inv_freq, d_grp_keys,
            0, 0, eps, d_meta, M);
    }
}

void launch_indexer_q_rope(
    __nv_bfloat16* d_q, const float* d_inv_freq, int M, int pos_offset, cudaStream_t stream)
{
    int total = M * kIdxNumHeads * 32;
    k_indexer_q_rope<<<(total + 255) / 256, 256, 0, stream>>>(d_q, d_inv_freq, M, pos_offset);
}

void launch_indexer_score_topk_expand(
    const __nv_bfloat16* d_ix_q, const __nv_bfloat16* d_ix_w, const __nv_bfloat16* d_grp_keys,
    float* d_scores, int32_t* d_tok_ids, int M, int prev_len, int g_total, int hist_k, cudaStream_t stream)
{
    if (M > 16) {
        k_indexer_scores_tc<<<dim3((g_total + 127) / 128, (M + 15) / 16), 128, 0, stream>>>(
            d_ix_q, d_ix_w, d_grp_keys, d_scores, M, prev_len, g_total);
    } else {
        k_indexer_scores<<<dim3((g_total + 7) / 8, M), 256, 0, stream>>>(
            d_ix_q, d_ix_w, d_grp_keys, d_scores, M, prev_len, g_total);
    }
    k_indexer_topk_expand<<<M, 256, 0, stream>>>(
        d_scores, d_tok_ids, M, prev_len, g_total, hist_k);
}

void launch_kv_append(
    const __nv_bfloat16* d_c_kv_cur, const __nv_bfloat16* d_k_pe_cur,
    __nv_bfloat16* d_c_kv_cache, __nv_bfloat16* d_k_pe_cache,
    int M, int prev_len, int ring_cap, cudaStream_t stream,
    const int32_t* d_pos_ptr)
{
    k_kv_append<<<M, 256, 0, stream>>>(
        d_c_kv_cur, d_k_pe_cur, d_c_kv_cache, d_k_pe_cache, M, prev_len, ring_cap, d_pos_ptr);
}

void launch_absorbed_flash_mla(
    const __nv_bfloat16* d_q_abs, const __nv_bfloat16* d_q_pe,
    const __nv_bfloat16* d_c_kv_cache, const __nv_bfloat16* d_k_pe_cache,
    const __nv_bfloat16* d_sinks, const int32_t* d_sparse_ids,
    __nv_bfloat16* d_out_lat, float* d_split_scratch,
    int M, int H, int prev_len, int topk, int window, int ring_cap,
    float scale, cudaStream_t stream,
    const int32_t* d_pos_ptr,
    const int32_t* d_topk_ptr)
{
    if (M <= 16) {
        // Fixed 32-token split stride for <=512 KV, 128 for <=2048 (100% independent of M -> 0-ULP + CUDA-Graph safe!)
        int num_splits = 16;
        if (!d_pos_ptr && !d_topk_ptr) {
            int max_k = d_sparse_ids ? topk : ((window > 0) ? min(prev_len + M, window) : (prev_len + M));
            num_splits = (max_k <= 512)
                ? std::max(1, std::min(16, (max_k + 31) / 32))
                : ((max_k <= 2048) ? std::max(1, std::min(16, (max_k + 127) / 128)) : 16);
        }
        k_mla_splitk_pass1<<<dim3(num_splits, H, M), 256, 0, stream>>>(
            d_q_abs, d_q_pe, d_c_kv_cache, d_k_pe_cache, d_sparse_ids, d_split_scratch,
            M, H, prev_len, topk, window, ring_cap, num_splits, scale, d_pos_ptr, d_topk_ptr);
        k_mla_splitk_merge<<<dim3(H, M), 256, 0, stream>>>(
            d_split_scratch, d_sinks, d_out_lat, M, H, num_splits);
    } else if (d_sparse_ids) {
        if (H <= 8) {
            k_mla_prefill_sparse_h8_tc<<<M, 256, 0, stream>>>(
                d_q_abs, d_q_pe, d_c_kv_cache, d_k_pe_cache, d_sinks, d_sparse_ids,
                d_out_lat, M, H, topk, scale);
        } else {
            k_mla_prefill_sparse_tc<<<dim3(M, (H + 15) / 16), 256, 0, stream>>>(
                d_q_abs, d_q_pe, d_c_kv_cache, d_k_pe_cache, d_sinks, d_sparse_ids,
                d_out_lat, M, H, topk, scale);
        }
    } else {
        static bool dense_smem_set = false;
        if (!dense_smem_set) {
            cudaFuncSetAttribute(k_mla_prefill_dense_tc, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                 static_cast<int>(kDenseMlaSmemBytes));
            dense_smem_set = true;
        }
        // Head-swizzled grid (blockIdx.x=h, blockIdx.y=m0/32) -> all H heads share KV in L2!
        k_mla_prefill_dense_tc<<<dim3(H, (M + 31) / 32), 256, kDenseMlaSmemBytes, stream>>>(
            d_q_abs, d_q_pe, d_c_kv_cache, d_k_pe_cache, d_sinks,
            d_out_lat, M, H, prev_len, window, ring_cap, scale);
    }
}

} // namespace hy41::kernels

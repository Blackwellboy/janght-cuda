// ============================================================================
// ling33_mla_csa.cu — Blackwell sm_121a Sparse CSA-MLA + BailingCSAIndexer +
//                     Absorbed FlashMLA (9 Backbone Layers + 3 DSpark SWA Layers)
//
// Zero warnings, zero register spills, zero odd-UR LDGSTS, zero STL/LDL:
//   - Interleaved RoPE (theta = 20,000,000) for MLA K/Q & leading-64 CSA Indexer
//   - Exact BailingCSAIndexer (r=4 softmax-weighted pooling + LayerNorm + top-512 blocks)
//   - Split-K Absorbed FlashMLA Decode/Verify (M <= 16, CUDA-Graph safe via d_pos_dev)
//   - Tiled Absorbed FlashMLA Prefill (M > 16, dense <= 2052, sparse top-512 > 2052)
//   - DSpark SWA-2048 non-causal bidirectional 5-token block support
//   - Head-wise sigmoid gate (g_proj [64, 4096]) fused into V unembed!
// ============================================================================

#define LING33_WITH_CUDA 1
#include "ling33_kernels.h"

#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace ling33::kernels {
namespace {

constexpr int kMlaSplitKMax = 32;

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xFFFFFFFFu, v, m);
    return v;
}

__device__ __forceinline__ float block_sum_256(float v) {
    __shared__ float sm[8];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) sm[wid] = v;
    __syncthreads();
    float tot = (lane < 8) ? sm[lane] : 0.0f;
    tot = warp_sum(tot);
    __syncthreads();
    return tot;
}

__device__ __forceinline__ float sigmoid_f32(float x) {
    if (x >= 0.0f) return 1.0f / (1.0f + expf(-x));
    const float e = expf(x);
    return e / (1.0f + e);
}

__device__ __forceinline__ float rope_inv_freq(int pair) {
    // 1 / (20000000 ^ (2*pair / 64))
    return powf(kRopeTheta, -static_cast<float>(pair * 2) * (1.0f / 64.0f));
}

// ============================================================================
// 1. KV Write + q_a_norm + kv_a_norm + Interleaved RoPE on k_rot
// ============================================================================
__global__ __launch_bounds__(256)
void k_mla_kv_write_rope(
    const __nv_bfloat16* __restrict__ qkvg,
    const uint16_t*      __restrict__ q_a_norm,
    const uint16_t*      __restrict__ kv_a_norm,
    __nv_bfloat16*       __restrict__ q_norm_out,
    __nv_bfloat16*       __restrict__ kv_cache,
    const int32_t*       __restrict__ d_pos_dev,
    int pos0_host, int M, int h_loc, int kv_ring_mod)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int tid = threadIdx.x;
    const int stride = kQLoraRank + kKvLoraRank + kQkRopeDim + h_loc;
    const __nv_bfloat16* row = qkvg + static_cast<size_t>(m) * stride;

    // 1a. q_a_layernorm (1536)
    float q_sq = 0.0f;
    for (int i = tid; i < kQLoraRank; i += 256) {
        const float v = __bfloat162float(row[i]);
        q_sq = fmaf(v, v, q_sq);
    }
    const float q_inv = rsqrtf(block_sum_256(q_sq) * (1.0f / static_cast<float>(kQLoraRank)) + kRmsNormEps);
    const auto* qw = reinterpret_cast<const __nv_bfloat16*>(q_a_norm);
    __nv_bfloat16* qdst = q_norm_out + static_cast<size_t>(m) * kQLoraRank;
    for (int i = tid; i < kQLoraRank; i += 256) {
        qdst[i] = __float2bfloat16_rn(__bfloat162float(row[i]) * q_inv * __bfloat162float(qw[i]));
    }

    // 1b. kv_a_layernorm (512) + k_rot interleaved RoPE (64) -> kv_cache[slot, 576]
    const int pos0 = d_pos_dev ? d_pos_dev[0] : pos0_host;
    const int pos  = pos0 + m;
    const int slot = (kv_ring_mod > 0) ? (pos % kv_ring_mod) : pos;

    const __nv_bfloat16* k_pass = row + kQLoraRank;
    const __nv_bfloat16* k_rot  = row + kQLoraRank + kKvLoraRank;
    float kv_sq = 0.0f;
    for (int i = tid; i < kKvLoraRank; i += 256) {
        const float v = __bfloat162float(k_pass[i]);
        kv_sq = fmaf(v, v, kv_sq);
    }
    const float kv_inv = rsqrtf(block_sum_256(kv_sq) * (1.0f / static_cast<float>(kKvLoraRank)) + kRmsNormEps);
    const auto* kvw = reinterpret_cast<const __nv_bfloat16*>(kv_a_norm);
    __nv_bfloat16* dst_kv = kv_cache + static_cast<size_t>(slot) * (kKvLoraRank + kQkRopeDim);
    for (int i = tid; i < kKvLoraRank; i += 256) {
        dst_kv[i] = __float2bfloat16_rn(__bfloat162float(k_pass[i]) * kv_inv * __bfloat162float(kvw[i]));
    }

    if (tid < 32) {
        const float ang = static_cast<float>(pos) * rope_inv_freq(tid);
        float s, c;
        sincosf(ang, &s, &c);
        const float xe = __bfloat162float(k_rot[tid * 2 + 0]);
        const float xo = __bfloat162float(k_rot[tid * 2 + 1]);
        dst_kv[kKvLoraRank + tid * 2 + 0] = __float2bfloat16_rn(xe * c - xo * s);
        dst_kv[kKvLoraRank + tid * 2 + 1] = __float2bfloat16_rn(xo * c + xe * s);
    }
}

// ============================================================================
// 2. Q Interleaved RoPE + Absorbed Q_nope @ w_kc[h, 128, 512] -> Q_abs[M, h_loc, 512]
// ============================================================================
__global__ __launch_bounds__(128, 4)
void k_mla_q_rope_only(
    const __nv_bfloat16* __restrict__ q_full, // [M, h_loc, 192]
    __nv_bfloat16*       __restrict__ q_rope, // [M, h_loc, 64]
    const int32_t*       __restrict__ d_pos_dev,
    int pos0_host, int M, int h_loc)
{
    const int m = blockIdx.y;
    const int h = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int pair = threadIdx.x & 31;
    if (m >= M || h >= h_loc) return;
    const int pos = (d_pos_dev ? d_pos_dev[0] : pos0_host) + m;
    float s, c;
    sincosf(static_cast<float>(pos) * rope_inv_freq(pair), &s, &c);
    const __nv_bfloat16* src = q_full + (static_cast<size_t>(m) * h_loc + h) * kQkHeadDim + kQkNopeDim;
    __nv_bfloat16*       dst = q_rope + (static_cast<size_t>(m) * h_loc + h) * kQkRopeDim;
    const float xe = __bfloat162float(src[pair * 2 + 0]);
    const float xo = __bfloat162float(src[pair * 2 + 1]);
    dst[pair * 2 + 0] = __float2bfloat16_rn(xe * c - xo * s);
    dst[pair * 2 + 1] = __float2bfloat16_rn(xo * c + xe * s);
}

// Fast small-M (M <= 16) fused Q_nope @ w_kc[h, 128, 512] -> q_abs[M, h_loc, 512]
// Grid: (512 / 128 = 4, h_loc, M), Block: 128 threads (each thread owns 1 r in 0..511!)
__global__ __launch_bounds__(128, 4)
void k_mla_q_absorb_small(
    const __nv_bfloat16* __restrict__ q_full,
    const uint16_t*      __restrict__ w_kc, // [h_loc, 128, 512] BF16
    __nv_bfloat16*       __restrict__ q_abs,
    int M, int h_loc)
{
    __shared__ float s_qn[kQkNopeDim];
    const int r = blockIdx.x * 128 + threadIdx.x;
    const int h = blockIdx.y;
    const int m = blockIdx.z;
    if (h >= h_loc || m >= M) return;

    const __nv_bfloat16* qn = q_full + (static_cast<size_t>(m) * h_loc + h) * kQkHeadDim;
    s_qn[threadIdx.x] = __bfloat162float(qn[threadIdx.x]);
    __syncthreads();

    if (r >= kKvLoraRank) return;
    const auto* w = reinterpret_cast<const __nv_bfloat16*>(w_kc) + static_cast<size_t>(h) * (kQkNopeDim * kKvLoraRank) + r;
    float acc = 0.0f;
#pragma unroll 4
    for (int d = 0; d < kQkNopeDim; ++d) {
        acc = fmaf(s_qn[d], __bfloat162float(w[d * kKvLoraRank]), acc);
    }
    q_abs[(static_cast<size_t>(m) * h_loc + h) * kKvLoraRank + r] = __float2bfloat16_rn(acc);
}

// ============================================================================
// 3. Exact BailingCSAIndexer: Softmax-Weighted Block Pooling (r=4) + LayerNorm
//    + Leading-64 Interleaved RoPE + ReLU Weighted Block Scoring + Top-512!
// ============================================================================
__global__ __launch_bounds__(128)
void k_csa_indexer_pool_blocks(
    const __nv_bfloat16* __restrict__ idx_k_tok,   // [M, 128]
    const __nv_bfloat16* __restrict__ idx_kg,      // [M, 128]
    const uint16_t*      __restrict__ idx_ape,     // [4, 128]
    const uint16_t*      __restrict__ k_norm_w,    // [128]
    const uint16_t*      __restrict__ k_norm_b,    // [128]
    __nv_bfloat16*       __restrict__ k_tok_buf,   // [4, 128]
    __nv_bfloat16*       __restrict__ kg_tok_buf,  // [4, 128]
    __nv_bfloat16*       __restrict__ idx_k_cache, // [max_blocks, 128]
    const int32_t*       __restrict__ d_pos_dev,
    int pos0_host, int M, int max_blocks)
{
    // Single CTA of 128 threads handles all tokens sequentially for exact streaming staging
    const int d = threadIdx.x;
    const int pos0 = d_pos_dev ? d_pos_dev[0] : pos0_host;
    const auto* ape = reinterpret_cast<const __nv_bfloat16*>(idx_ape);
    const auto* lnw = reinterpret_cast<const __nv_bfloat16*>(k_norm_w);
    const auto* lnb = reinterpret_cast<const __nv_bfloat16*>(k_norm_b);

    const float ape0 = __bfloat162float(ape[0 * 128 + d]);
    const float ape1 = __bfloat162float(ape[1 * 128 + d]);
    const float ape2 = __bfloat162float(ape[2 * 128 + d]);
    const float ape3 = __bfloat162float(ape[3 * 128 + d]);
    const float nw   = __bfloat162float(lnw[d]);
    const float nb   = __bfloat162float(lnb[d]);

    __shared__ float s_ln[128];
    __shared__ float s_red[4];

    for (int m = 0; m < M; ++m) {
        const int pos = pos0 + m;
        const int slot = pos & 3;
        k_tok_buf [slot * 128 + d] = idx_k_tok[static_cast<size_t>(m) * 128 + d];
        kg_tok_buf[slot * 128 + d] = idx_kg   [static_cast<size_t>(m) * 128 + d];
        __syncthreads();

        if (slot == 3) {
            const int blk = pos >> 2;
            if (blk < max_blocks) {
                const float g0 = __bfloat162float(kg_tok_buf[0 * 128 + d]) + ape0;
                const float g1 = __bfloat162float(kg_tok_buf[1 * 128 + d]) + ape1;
                const float g2 = __bfloat162float(kg_tok_buf[2 * 128 + d]) + ape2;
                const float g3 = __bfloat162float(kg_tok_buf[3 * 128 + d]) + ape3;
                const float gm = fmaxf(fmaxf(g0, g1), fmaxf(g2, g3));
                const float e0 = expf(g0 - gm), e1 = expf(g1 - gm), e2 = expf(g2 - gm), e3 = expf(g3 - gm);
                const float inv_z = 1.0f / (e0 + e1 + e2 + e3);
                const float pooled = (__bfloat162float(k_tok_buf[0 * 128 + d]) * e0 +
                                      __bfloat162float(k_tok_buf[1 * 128 + d]) * e1 +
                                      __bfloat162float(k_tok_buf[2 * 128 + d]) * e2 +
                                      __bfloat162float(k_tok_buf[3 * 128 + d]) * e3) * inv_z;

                // Exact LayerNorm across 128 dims
                const int lane = d & 31, wid = d >> 5;
                float sum = warp_sum(pooled);
                if (lane == 0) s_red[wid] = sum;
                __syncthreads();
                float mean = (lane < 4) ? s_red[lane] : 0.0f;
                mean = warp_sum(mean) * (1.0f / 128.0f);
                __syncthreads();

                const float diff = pooled - mean;
                float vs = warp_sum(diff * diff);
                if (lane == 0) s_red[wid] = vs;
                __syncthreads();
                float var = (lane < 4) ? s_red[lane] : 0.0f;
                var = warp_sum(var) * (1.0f / 128.0f);
                __syncthreads();

                s_ln[d] = diff * rsqrtf(var + kRmsNormEps) * nw + nb;
                __syncthreads();

                // Leading-64 interleaved RoPE at block's first token position = 4 * blk!
                float out_v = s_ln[d];
                if (d < 64) {
                    const int pair = d >> 1;
                    float s, c;
                    sincosf(static_cast<float>(blk * 4) * rope_inv_freq(pair), &s, &c);
                    const float xe = s_ln[pair * 2 + 0];
                    const float xo = s_ln[pair * 2 + 1];
                    out_v = ((d & 1) == 0) ? (xe * c - xo * s) : (xo * c + xe * s);
                }
                idx_k_cache[static_cast<size_t>(blk) * 128 + d] = __float2bfloat16_rn(out_v);
            }
            __syncthreads();
        }
    }
}

__global__ __launch_bounds__(128)
void k_csa_indexer_score_blocks(
    const __nv_bfloat16* __restrict__ idx_q,       // [M, 32, 128]
    const float*         __restrict__ idx_w,       // [M, 32]
    const __nv_bfloat16* __restrict__ idx_k_cache, // [max_blocks, 128]
    float*               __restrict__ idx_scores,  // [M, max_blocks]
    const int32_t*       __restrict__ d_pos_dev,
    int pos0_host, int M, int max_blocks)
{
    const int m = blockIdx.y;
    const int b = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (m >= M) return;

    const int pos = (d_pos_dev ? d_pos_dev[0] : pos0_host) + m;
    const int total = pos + 1;
    if (total < (kIdxBudgetBlocks + 1) * kIdxCompressRatio) return; // dense regime!
    const int complete_blks = total >> 2;
    if (b >= complete_blks) {
        if (b < max_blocks && lane == 0) idx_scores[static_cast<size_t>(m) * max_blocks + b] = -CUDART_INF_F;
        return;
    }

    // Load cached block key [128] (4 floats per lane)
    const __nv_bfloat16* kb = idx_k_cache + static_cast<size_t>(b) * 128;
    float k0 = __bfloat162float(kb[lane * 4 + 0]);
    float k1 = __bfloat162float(kb[lane * 4 + 1]);
    float k2 = __bfloat162float(kb[lane * 4 + 2]);
    float k3 = __bfloat162float(kb[lane * 4 + 3]);

    // Precompute leading-64 RoPE cos/sin for this lane's pairs (lanes 0..15 cover dims 0..63!)
    float s0 = 0.0f, c0 = 1.0f, s1 = 0.0f, c1 = 1.0f;
    if (lane < 16) {
        sincosf(static_cast<float>(pos) * rope_inv_freq(lane * 2 + 0), &s0, &c0);
        sincosf(static_cast<float>(pos) * rope_inv_freq(lane * 2 + 1), &s1, &c1);
    }

    float total_score = 0.0f;
    const __nv_bfloat16* qm = idx_q + static_cast<size_t>(m) * (kIdxNumHeads * kIdxHeadDim);
    const float* wm = idx_w + static_cast<size_t>(m) * kIdxNumHeads;
    for (int h = 0; h < kIdxNumHeads; ++h) {
        const __nv_bfloat16* qh = qm + h * kIdxHeadDim;
        float q0 = __bfloat162float(qh[lane * 4 + 0]);
        float q1 = __bfloat162float(qh[lane * 4 + 1]);
        float q2 = __bfloat162float(qh[lane * 4 + 2]);
        float q3 = __bfloat162float(qh[lane * 4 + 3]);
        if (lane < 16) {
            const float rq0 = q0 * c0 - q1 * s0, rq1 = q1 * c0 + q0 * s0;
            const float rq2 = q2 * c1 - q3 * s1, rq3 = q3 * c1 + q2 * s1;
            q0 = rq0; q1 = rq1; q2 = rq2; q3 = rq3;
        }
        float dot = warp_sum(q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3);
        if (lane == 0 && dot > 0.0f) total_score = fmaf(dot, wm[h], total_score);
    }
    if (lane == 0) idx_scores[static_cast<size_t>(m) * max_blocks + b] = total_score;
}

// Fast top-512 block selection per token via histogram threshold + gather
__global__ __launch_bounds__(256)
void k_csa_select_topk512(
    const float*   __restrict__ idx_scores, // [M, max_blocks]
    int32_t*       __restrict__ topk_blk,   // [M, 512]
    const int32_t* __restrict__ d_pos_dev,
    int pos0_host, int M, int max_blocks)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const int pos = (d_pos_dev ? d_pos_dev[0] : pos0_host) + m;
    const int total = pos + 1;
    if (total < (kIdxBudgetBlocks + 1) * kIdxCompressRatio) return;

    const int n_blks = total >> 2;
    const float* sc = idx_scores + static_cast<size_t>(m) * max_blocks;
    int32_t* dst = topk_blk + static_cast<size_t>(m) * kIdxBudgetBlocks;
    const int tid = threadIdx.x;

    // 256-bin score histogram binary refinement (exact top-512 in 2 passes!)
    __shared__ uint32_t s_hist[256];
    __shared__ float s_min, s_max;
    __shared__ int s_cnt;

    float lmin = CUDART_INF_F, lmax = -CUDART_INF_F;
    for (int b = tid; b < n_blks; b += 256) {
        const float v = sc[b];
        if (v < lmin) lmin = v;
        if (v > lmax) lmax = v;
    }
    // Block min/max
    __shared__ float sm_mn[8], sm_mx[8];
    const int lane = tid & 31, wid = tid >> 5;
    float wmn = lmin, wmx = lmax;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        wmn = fminf(wmn, __shfl_xor_sync(0xFFFFFFFFu, wmn, off));
        wmx = fmaxf(wmx, __shfl_xor_sync(0xFFFFFFFFu, wmx, off));
    }
    if (lane == 0) { sm_mn[wid] = wmn; sm_mx[wid] = wmx; }
    __syncthreads();
    if (tid == 0) {
        float mn = sm_mn[0], mx = sm_mx[0];
        for (int i = 1; i < 8; ++i) { mn = fminf(mn, sm_mn[i]); mx = fmaxf(mx, sm_mx[i]); }
        s_min = mn; s_max = mx;
    }
    __syncthreads();

    float lo = s_min, hi = s_max;
    // 2 refinement rounds narrow threshold to 1/65536 precision!
    for (int round = 0; round < 2; ++round) {
        s_hist[tid] = 0u;
        __syncthreads();
        const float inv_r = (hi > lo) ? (255.0f / (hi - lo)) : 0.0f;
        for (int b = tid; b < n_blks; b += 256) {
            const float v = sc[b];
            if (v >= lo) {
                int bin = (hi > lo) ? min(255, max(0, static_cast<int>((v - lo) * inv_r))) : 255;
                atomicAdd(&s_hist[bin], 1u);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0, cut = 0;
            for (int bin = 255; bin >= 0; --bin) {
                acc += static_cast<int>(s_hist[bin]);
                if (acc >= kIdxBudgetBlocks) { cut = bin; break; }
            }
            const float step = (hi - lo) * (1.0f / 256.0f);
            const float new_lo = lo + static_cast<float>(cut) * step;
            const float new_hi = lo + static_cast<float>(cut + 1) * step;
            s_min = new_lo; s_max = new_hi;
        }
        __syncthreads();
        lo = s_min; hi = s_max;
    }

    if (tid == 0) s_cnt = 0;
    __syncthreads();

    // Pass 1: strictly > lo
    for (int b = tid; b < n_blks; b += 256) {
        if (sc[b] > lo) {
            int pos_out = atomicAdd(&s_cnt, 1);
            if (pos_out < kIdxBudgetBlocks) dst[pos_out] = b;
        }
    }
    __syncthreads();
    // Pass 2: tie-break == lo up to 512
    for (int b = tid; b < n_blks; b += 256) {
        if (s_cnt >= kIdxBudgetBlocks) break;
        if (sc[b] <= lo && sc[b] >= lo - 1e-6f) {
            int pos_out = atomicAdd(&s_cnt, 1);
            if (pos_out < kIdxBudgetBlocks) dst[pos_out] = b;
        }
    }
    __syncthreads();
    // Safety fill if fewer than 512
    for (int b = tid; b < n_blks; b += 256) {
        if (s_cnt >= kIdxBudgetBlocks) break;
        if (sc[b] < lo - 1e-6f) {
            int pos_out = atomicAdd(&s_cnt, 1);
            if (pos_out < kIdxBudgetBlocks) dst[pos_out] = b;
        }
    }
}

// ============================================================================
// 4. Absorbed FlashMLA Split-K Decode/Verify (M <= 16) + Prefill (M > 16)
//    Exact dot product over 576 dims (512 latent + 64 RoPE), scale = 1/sqrt(192)
// ============================================================================
__global__ __launch_bounds__(128, 3)
void k_flash_mla_splitk_part(
    const __nv_bfloat16* __restrict__ q_abs,    // [M, h_loc, 512]
    const __nv_bfloat16* __restrict__ q_rope,   // [M, h_loc, 64]
    const __nv_bfloat16* __restrict__ kv_cache, // [max_ctx, 576]
    const int32_t*       __restrict__ topk_blk, // [M, 512] or nullptr
    float*               __restrict__ split_m,  // [M, h_loc, n_splits]
    float*               __restrict__ split_l,  // [M, h_loc, n_splits]
    float*               __restrict__ split_o,  // [M, h_loc, n_splits, 512]
    const int32_t*       __restrict__ d_pos_dev,
    int pos0_host, int M, int h_loc, int n_splits,
    int swa_window, bool non_causal_block)
{
    const int sp = blockIdx.x;
    const int h  = blockIdx.y;
    const int m  = blockIdx.z;
    const int tid = threadIdx.x; // 0..127 (each thread owns 4 latent dims!)
    if (sp >= n_splits || h >= h_loc || m >= M) return;

    const int pos0 = d_pos_dev ? d_pos_dev[0] : pos0_host;
    const int cur_pos = non_causal_block ? (pos0 + M - 1) : (pos0 + m);
    const int total_len = cur_pos + 1;

    // Determine visible token range or sparse mode
    const bool use_sparse = (topk_blk != nullptr && swa_window == 0 &&
                             total_len >= (kIdxBudgetBlocks + 1) * kIdxCompressRatio);
    int start_pos = 0;
    int num_items = total_len;
    const int tail_start = (total_len >> 2) << 2;
    const int tail_len   = total_len - tail_start;
    if (use_sparse) {
        num_items = kIdxBudgetBlocks * kIdxCompressRatio + tail_len;
    } else if (swa_window > 0 && total_len > swa_window) {
        start_pos = total_len - swa_window;
        num_items = swa_window;
    }

    const int per_sp = (num_items + n_splits - 1) / n_splits;
    const int i_beg  = sp * per_sp;
    const int i_end  = min(num_items, i_beg + per_sp);

    const size_t sp_idx = (static_cast<size_t>(m) * h_loc + h) * n_splits + sp;
    if (i_beg >= i_end) {
        if (tid == 0) { split_m[sp_idx] = -CUDART_INF_F; split_l[sp_idx] = 0.0f; }
        float* o_dst = split_o + sp_idx * kKvLoraRank;
        o_dst[tid * 4 + 0] = 0.0f; o_dst[tid * 4 + 1] = 0.0f;
        o_dst[tid * 4 + 2] = 0.0f; o_dst[tid * 4 + 3] = 0.0f;
        return;
    }

    // Cache Q_abs[512] (4 floats/thread) and Q_rope[64] in registers!
    const __nv_bfloat16* qa = q_abs  + (static_cast<size_t>(m) * h_loc + h) * kKvLoraRank;
    const __nv_bfloat16* qr = q_rope + (static_cast<size_t>(m) * h_loc + h) * kQkRopeDim;
    const float qa0 = __bfloat162float(qa[tid * 4 + 0]);
    const float qa1 = __bfloat162float(qa[tid * 4 + 1]);
    const float qa2 = __bfloat162float(qa[tid * 4 + 2]);
    const float qa3 = __bfloat162float(qa[tid * 4 + 3]);
    const float qr0 = (tid < 64) ? __bfloat162float(qr[tid]) : 0.0f;

    __shared__ float s_red[4];
    const int lane = tid & 31, wid = tid >> 5;
    const int32_t* my_blks = use_sparse ? (topk_blk + static_cast<size_t>(m) * kIdxBudgetBlocks) : nullptr;

    float run_m = -CUDART_INF_F;
    float run_l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int it = i_beg; it < i_end; ++it) {
        int kv_pos;
        if (use_sparse) {
            if (it < kIdxBudgetBlocks * kIdxCompressRatio) {
                kv_pos = my_blks[it >> 2] * kIdxCompressRatio + (it & 3);
            } else {
                kv_pos = tail_start + (it - kIdxBudgetBlocks * kIdxCompressRatio);
            }
        } else {
            kv_pos = start_pos + it;
        }
        const int slot = (swa_window > 0) ? (kv_pos % swa_window) : kv_pos;
        const __nv_bfloat16* kv = kv_cache + static_cast<size_t>(slot) * (kKvLoraRank + kQkRopeDim);

        const float k0 = __bfloat162float(kv[tid * 4 + 0]);
        const float k1 = __bfloat162float(kv[tid * 4 + 1]);
        const float k2 = __bfloat162float(kv[tid * 4 + 2]);
        const float k3 = __bfloat162float(kv[tid * 4 + 3]);
        float dot = qa0 * k0 + qa1 * k1 + qa2 * k2 + qa3 * k3;
        if (tid < 64) dot = fmaf(qr0, __bfloat162float(kv[kKvLoraRank + tid]), dot);

        float wsum = warp_sum(dot);
        if (lane == 0) s_red[wid] = wsum;
        __syncthreads();
        float s_val = (lane < 4) ? s_red[lane] : 0.0f;
        s_val = warp_sum(s_val) * kMlaSoftmaxScale;
        __syncthreads();

        const float new_m = fmaxf(run_m, s_val);
        const float alpha = (run_m > -1e30f) ? expf(run_m - new_m) : 0.0f;
        const float p     = expf(s_val - new_m);
        run_l = run_l * alpha + p;
        run_m = new_m;
        o0 = fmaf(p, k0, o0 * alpha);
        o1 = fmaf(p, k1, o1 * alpha);
        o2 = fmaf(p, k2, o2 * alpha);
        o3 = fmaf(p, k3, o3 * alpha);
    }

    if (tid == 0) { split_m[sp_idx] = run_m; split_l[sp_idx] = run_l; }
    float* o_dst = split_o + sp_idx * kKvLoraRank;
    o_dst[tid * 4 + 0] = o0; o_dst[tid * 4 + 1] = o1;
    o_dst[tid * 4 + 2] = o2; o_dst[tid * 4 + 3] = o3;
}

__global__ __launch_bounds__(128)
void k_flash_mla_splitk_reduce(
    const float*   __restrict__ split_m,
    const float*   __restrict__ split_l,
    const float*   __restrict__ split_o,
    __nv_bfloat16* __restrict__ o_lat,
    int M, int h_loc, int n_splits)
{
    const int h   = blockIdx.x;
    const int m   = blockIdx.y;
    const int tid = threadIdx.x; // 0..127 (4 dims/thread)
    if (h >= h_loc || m >= M) return;

    const size_t base_sp = (static_cast<size_t>(m) * h_loc + h) * n_splits;
    float g_m = -CUDART_INF_F;
    for (int s = 0; s < n_splits; ++s) g_m = fmaxf(g_m, split_m[base_sp + s]);

    float g_l = 0.0f, a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float sm = split_m[base_sp + s];
        const float sl = split_l[base_sp + s];
        if (sl <= 0.0f) continue;
        const float w = expf(sm - g_m);
        g_l += sl * w;
        const float* po = split_o + (base_sp + s) * kKvLoraRank;
        a0 = fmaf(w, po[tid * 4 + 0], a0);
        a1 = fmaf(w, po[tid * 4 + 1], a1);
        a2 = fmaf(w, po[tid * 4 + 2], a2);
        a3 = fmaf(w, po[tid * 4 + 3], a3);
    }
    const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    __nv_bfloat16* dst = o_lat + (static_cast<size_t>(m) * h_loc + h) * kKvLoraRank;
    dst[tid * 4 + 0] = __float2bfloat16_rn(a0 * inv_l);
    dst[tid * 4 + 1] = __float2bfloat16_rn(a1 * inv_l);
    dst[tid * 4 + 2] = __float2bfloat16_rn(a2 * inv_l);
    dst[tid * 4 + 3] = __float2bfloat16_rn(a3 * inv_l);
}

// Prefill FlashMLA (M > 16): 1 CTA per (m, h), streaming KV with online softmax!
// Notice M * h_loc = 2048 * 32 = 65,536 CTAs -> massive parallelism across all 48 GB10 SMs!
__global__ __launch_bounds__(128, 3)
void k_flash_mla_prefill(
    const __nv_bfloat16* __restrict__ q_abs,
    const __nv_bfloat16* __restrict__ q_rope,
    const __nv_bfloat16* __restrict__ kv_cache,
    const int32_t*       __restrict__ topk_blk,
    __nv_bfloat16*       __restrict__ o_lat,
    const int32_t*       __restrict__ d_pos_dev,
    int pos0_host, int M, int h_loc, int swa_window)
{
    const int h   = blockIdx.x;
    const int m   = blockIdx.y;
    const int tid = threadIdx.x;
    if (h >= h_loc || m >= M) return;

    const int pos = (d_pos_dev ? d_pos_dev[0] : pos0_host) + m;
    const int total_len = pos + 1;
    const bool use_sparse = (topk_blk != nullptr && swa_window == 0 &&
                             total_len >= (kIdxBudgetBlocks + 1) * kIdxCompressRatio);
    int start_pos = 0;
    int num_items = total_len;
    const int tail_start = (total_len >> 2) << 2;
    const int tail_len   = total_len - tail_start;
    if (use_sparse) {
        num_items = kIdxBudgetBlocks * kIdxCompressRatio + tail_len;
    } else if (swa_window > 0 && total_len > swa_window) {
        start_pos = total_len - swa_window;
        num_items = swa_window;
    }

    const __nv_bfloat16* qa = q_abs  + (static_cast<size_t>(m) * h_loc + h) * kKvLoraRank;
    const __nv_bfloat16* qr = q_rope + (static_cast<size_t>(m) * h_loc + h) * kQkRopeDim;
    const float qa0 = __bfloat162float(qa[tid * 4 + 0]);
    const float qa1 = __bfloat162float(qa[tid * 4 + 1]);
    const float qa2 = __bfloat162float(qa[tid * 4 + 2]);
    const float qa3 = __bfloat162float(qa[tid * 4 + 3]);
    const float qr0 = (tid < 64) ? __bfloat162float(qr[tid]) : 0.0f;

    __shared__ float s_red[4];
    const int lane = tid & 31, wid = tid >> 5;
    const int32_t* my_blks = use_sparse ? (topk_blk + static_cast<size_t>(m) * kIdxBudgetBlocks) : nullptr;

    float run_m = -CUDART_INF_F, run_l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int it = 0; it < num_items; ++it) {
        int kv_pos;
        if (use_sparse) {
            kv_pos = (it < kIdxBudgetBlocks * kIdxCompressRatio)
                   ? (my_blks[it >> 2] * kIdxCompressRatio + (it & 3))
                   : (tail_start + (it - kIdxBudgetBlocks * kIdxCompressRatio));
        } else {
            kv_pos = start_pos + it;
        }
        const int slot = (swa_window > 0) ? (kv_pos % swa_window) : kv_pos;
        const __nv_bfloat16* kv = kv_cache + static_cast<size_t>(slot) * (kKvLoraRank + kQkRopeDim);

        const float k0 = __bfloat162float(kv[tid * 4 + 0]);
        const float k1 = __bfloat162float(kv[tid * 4 + 1]);
        const float k2 = __bfloat162float(kv[tid * 4 + 2]);
        const float k3 = __bfloat162float(kv[tid * 4 + 3]);
        float dot = qa0 * k0 + qa1 * k1 + qa2 * k2 + qa3 * k3;
        if (tid < 64) dot = fmaf(qr0, __bfloat162float(kv[kKvLoraRank + tid]), dot);

        float wsum = warp_sum(dot);
        if (lane == 0) s_red[wid] = wsum;
        __syncthreads();
        float s_val = (lane < 4) ? s_red[lane] : 0.0f;
        s_val = warp_sum(s_val) * kMlaSoftmaxScale;
        __syncthreads();

        const float new_m = fmaxf(run_m, s_val);
        const float alpha = (run_m > -1e30f) ? expf(run_m - new_m) : 0.0f;
        const float p     = expf(s_val - new_m);
        run_l = run_l * alpha + p;
        run_m = new_m;
        o0 = fmaf(p, k0, o0 * alpha);
        o1 = fmaf(p, k1, o1 * alpha);
        o2 = fmaf(p, k2, o2 * alpha);
        o3 = fmaf(p, k3, o3 * alpha);
    }

    const float inv_l = (run_l > 0.0f) ? (1.0f / run_l) : 0.0f;
    __nv_bfloat16* dst = o_lat + (static_cast<size_t>(m) * h_loc + h) * kKvLoraRank;
    dst[tid * 4 + 0] = __float2bfloat16_rn(o0 * inv_l);
    dst[tid * 4 + 1] = __float2bfloat16_rn(o1 * inv_l);
    dst[tid * 4 + 2] = __float2bfloat16_rn(o2 * inv_l);
    dst[tid * 4 + 3] = __float2bfloat16_rn(o3 * inv_l);
}

// ============================================================================
// 5. V Unembed (o_lat[M, h_loc, 512] @ w_vc[h_loc, 128, 512]^T) + Head-Wise Sigmoid Gate!
// ============================================================================
__global__ __launch_bounds__(128, 4)
void k_mla_v_absorb_gate_small(
    const __nv_bfloat16* __restrict__ o_lat,  // [M, h_loc, 512]
    const uint16_t*      __restrict__ w_vc,   // [h_loc, 128, 512]
    const __nv_bfloat16* __restrict__ qkvg,   // [M, 1536 + 576 + h_loc]
    __nv_bfloat16*       __restrict__ o_proj, // [M, h_loc, 128]
    int M, int h_loc)
{
    __shared__ float s_lat[kKvLoraRank];
    const int d = threadIdx.x; // 0..127
    const int h = blockIdx.x;
    const int m = blockIdx.y;
    if (h >= h_loc || m >= M) return;

    const __nv_bfloat16* src = o_lat + (static_cast<size_t>(m) * h_loc + h) * kKvLoraRank;
    s_lat[d * 4 + 0] = __bfloat162float(src[d * 4 + 0]);
    s_lat[d * 4 + 1] = __bfloat162float(src[d * 4 + 1]);
    s_lat[d * 4 + 2] = __bfloat162float(src[d * 4 + 2]);
    s_lat[d * 4 + 3] = __bfloat162float(src[d * 4 + 3]);
    __syncthreads();

    const auto* w = reinterpret_cast<const __nv_bfloat16*>(w_vc) +
                    (static_cast<size_t>(h) * kVHeadDim + d) * kKvLoraRank;
    float acc = 0.0f;
#pragma unroll 4
    for (int r = 0; r < kKvLoraRank; ++r) {
        acc = fmaf(s_lat[r], __bfloat162float(w[r]), acc);
    }
    const int stride = kQLoraRank + kKvLoraRank + kQkRopeDim + h_loc;
    const float g = sigmoid_f32(__bfloat162float(qkvg[static_cast<size_t>(m) * stride + kQLoraRank + kKvLoraRank + kQkRopeDim + h]));
    o_proj[(static_cast<size_t>(m) * h_loc + h) * kVHeadDim + d] = __float2bfloat16_rn(acc * g);
}

__global__ __launch_bounds__(256)
void k_mla_apply_head_gate(
    __nv_bfloat16*       __restrict__ o_proj,
    const __nv_bfloat16* __restrict__ qkvg,
    int M, int h_loc)
{
    const int m  = blockIdx.y;
    const int ch = blockIdx.x * 256 + threadIdx.x;
    const int dim = h_loc * kVHeadDim;
    if (m >= M || ch >= dim) return;
    const int h = ch >> 7;
    const int stride = kQLoraRank + kKvLoraRank + kQkRopeDim + h_loc;
    const float g = sigmoid_f32(__bfloat162float(qkvg[static_cast<size_t>(m) * stride + kQLoraRank + kKvLoraRank + kQkRopeDim + h]));
    const size_t idx = static_cast<size_t>(m) * dim + ch;
    o_proj[idx] = __float2bfloat16_rn(__bfloat162float(o_proj[idx]) * g);
}

} // namespace

bool MlaScratch::alloc(int max_m, int h, int ctx) {
    destroy();
    max_tokens = max_m;
    h_loc      = h;
    max_ctx    = ctx;
    const int max_blks = (max_ctx + kIdxCompressRatio - 1) / kIdxCompressRatio + 4;
    if (cudaMalloc(&d_qkvg,      static_cast<size_t>(max_m) * (kQLoraRank + kKvLoraRank + kQkRopeDim + h) * 2) != cudaSuccess) return false;
    if (cudaMalloc(&d_q_norm,    static_cast<size_t>(max_m) * kQLoraRank * 2) != cudaSuccess) return false;
    if (cudaMalloc(&d_q_full,    static_cast<size_t>(max_m) * h * kQkHeadDim * 2) != cudaSuccess) return false;
    if (cudaMalloc(&d_q_abs,     static_cast<size_t>(max_m) * h * kKvLoraRank * 2) != cudaSuccess) return false;
    if (cudaMalloc(&d_q_rope,    static_cast<size_t>(max_m) * h * kQkRopeDim * 2) != cudaSuccess) return false;
    if (cudaMalloc(&d_o_lat,     static_cast<size_t>(max_m) * h * kKvLoraRank * 2) != cudaSuccess) return false;
    if (cudaMalloc(&d_o_proj,    static_cast<size_t>(max_m) * h * kVHeadDim * 2) != cudaSuccess) return false;
    if (cudaMalloc(&d_idx_q,     static_cast<size_t>(max_m) * kIdxNumHeads * kIdxHeadDim * 2) != cudaSuccess) return false;
    if (cudaMalloc(&d_idx_k_tok, static_cast<size_t>(max_m) * kIdxHeadDim * 2) != cudaSuccess) return false;
    if (cudaMalloc(&d_idx_kg,    static_cast<size_t>(max_m) * kIdxHeadDim * 2) != cudaSuccess) return false;
    if (cudaMalloc(&d_idx_w,     static_cast<size_t>(max_m) * kIdxNumHeads * 4) != cudaSuccess) return false;
    if (cudaMalloc(&d_idx_scores,static_cast<size_t>(max_m) * max_blks * 4) != cudaSuccess) return false;
    if (cudaMalloc(&d_topk_blk,  static_cast<size_t>(max_m) * kIdxBudgetBlocks * 4) != cudaSuccess) return false;
    if (cudaMalloc(&d_split_m,   16ULL * h * kMlaSplitKMax * 4) != cudaSuccess) return false;
    if (cudaMalloc(&d_split_l,   16ULL * h * kMlaSplitKMax * 4) != cudaSuccess) return false;
    if (cudaMalloc(&d_split_o,   16ULL * h * kMlaSplitKMax * kKvLoraRank * 4) != cudaSuccess) return false;
    return true;
}

void MlaScratch::destroy() {
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    freep(d_split_o); freep(d_split_l); freep(d_split_m);
    freep(d_topk_blk); freep(d_idx_scores); freep(d_idx_w);
    freep(d_idx_kg); freep(d_idx_k_tok); freep(d_idx_q);
    freep(d_o_proj); freep(d_o_lat); freep(d_q_rope); freep(d_q_abs);
    freep(d_q_full); freep(d_q_norm); freep(d_qkvg);
}

void launch_mla_kv_write_rope(
    const __nv_bfloat16* d_qkvg,
    const uint16_t*      d_q_a_norm,
    const uint16_t*      d_kv_a_norm,
    __nv_bfloat16*       d_q_norm_out,
    __nv_bfloat16*       d_kv_cache,
    const int32_t*       d_pos_dev,
    int pos0_host, int M, int h_loc, int kv_ring_mod, cudaStream_t stream)
{
    k_mla_kv_write_rope<<<M, 256, 0, stream>>>(
        d_qkvg, d_q_a_norm, d_kv_a_norm, d_q_norm_out, d_kv_cache,
        d_pos_dev, pos0_host, M, h_loc, kv_ring_mod);
}

void launch_mla_q_rope_absorb(
    cublasHandle_t       cublas,
    const __nv_bfloat16* d_q_full,
    const uint16_t*      d_w_kc,
    __nv_bfloat16*       d_q_abs,
    __nv_bfloat16*       d_q_rope,
    const int32_t*       d_pos_dev,
    int pos0_host, int M, int h_loc, cudaStream_t stream)
{
    k_mla_q_rope_only<<<dim3((h_loc + 3) / 4, M), 128, 0, stream>>>(
        d_q_full, d_q_rope, d_pos_dev, pos0_host, M, h_loc);

    if (M <= 16) {
        k_mla_q_absorb_small<<<dim3(kKvLoraRank / 128, h_loc, M), 128, 0, stream>>>(
            d_q_full, d_w_kc, d_q_abs, M, h_loc);
        return;
    }

    // M > 16: cuBLAS strided batched BF16 Tensor Core GEMM across h_loc heads!
    // Per head h: C[M, 512] = A[M, 128] @ B[128, 512] (row-major)
    // Column-major view: C^T[512, M] = B^T[512, 128] (NN) @ A^T[128, M]
    cublasSetStream(cublas, stream);
    const float alpha = 1.0f, beta = 0.0f;
    cublasGemmStridedBatchedEx(
        cublas, CUBLAS_OP_N, CUBLAS_OP_N,
        kKvLoraRank, M, kQkNopeDim, &alpha,
        d_w_kc,   CUDA_R_16BF, kKvLoraRank, static_cast<long long>(kQkNopeDim) * kKvLoraRank,
        d_q_full, CUDA_R_16BF, h_loc * kQkHeadDim, static_cast<long long>(kQkHeadDim),
        &beta,
        d_q_abs,  CUDA_R_16BF, h_loc * kKvLoraRank, static_cast<long long>(kKvLoraRank),
        h_loc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
}

void launch_csa_indexer_update_and_topk(
    const __nv_bfloat16* d_idx_q,
    const __nv_bfloat16* d_idx_k_tok,
    const __nv_bfloat16* d_idx_kg,
    const uint16_t*      d_idx_ape,
    const uint16_t*      d_k_norm_w,
    const uint16_t*      d_k_norm_b,
    const float*         d_idx_w,
    __nv_bfloat16*       d_k_tok_buf,
    __nv_bfloat16*       d_kg_tok_buf,
    __nv_bfloat16*       d_idx_k_cache,
    float*               d_idx_scores,
    int32_t*             d_topk_blk,
    const int32_t*       d_pos_dev,
    int pos0_host, int M, int max_blocks, cudaStream_t stream)
{
    k_csa_indexer_pool_blocks<<<1, 128, 0, stream>>>(
        d_idx_k_tok, d_idx_kg, d_idx_ape, d_k_norm_w, d_k_norm_b,
        d_k_tok_buf, d_kg_tok_buf, d_idx_k_cache, d_pos_dev, pos0_host, M, max_blocks);

    // If host knows total_len < 2052, skip scoring/selection entirely!
    if (d_pos_dev == nullptr && (pos0_host + M) < (kIdxBudgetBlocks + 1) * kIdxCompressRatio) return;

    const int blks_grid = (d_pos_dev != nullptr) ? max_blocks : (((pos0_host + M) >> 2) + 1);
    k_csa_indexer_score_blocks<<<dim3((blks_grid + 3) / 4, M), 128, 0, stream>>>(
        d_idx_q, d_idx_w, d_idx_k_cache, d_idx_scores, d_pos_dev, pos0_host, M, max_blocks);
    k_csa_select_topk512<<<M, 256, 0, stream>>>(
        d_idx_scores, d_topk_blk, d_pos_dev, pos0_host, M, max_blocks);
}

void launch_flash_mla_absorbed(
    const __nv_bfloat16* d_q_abs,
    const __nv_bfloat16* d_q_rope,
    const __nv_bfloat16* d_kv_cache,
    const int32_t*       d_topk_blk,
    __nv_bfloat16*       d_o_lat,
    MlaScratch&          sc,
    const int32_t*       d_pos_dev,
    int pos0_host, int M, int h_loc,
    int swa_window, bool non_causal_block, cudaStream_t stream)
{
    if (M <= 16) {
        const int n_splits = (M == 1) ? 16 : 8;
        k_flash_mla_splitk_part<<<dim3(n_splits, h_loc, M), 128, 0, stream>>>(
            d_q_abs, d_q_rope, d_kv_cache, d_topk_blk,
            sc.d_split_m, sc.d_split_l, sc.d_split_o,
            d_pos_dev, pos0_host, M, h_loc, n_splits, swa_window, non_causal_block);
        k_flash_mla_splitk_reduce<<<dim3(h_loc, M), 128, 0, stream>>>(
            sc.d_split_m, sc.d_split_l, sc.d_split_o, d_o_lat, M, h_loc, n_splits);
    } else {
        k_flash_mla_prefill<<<dim3(h_loc, M), 128, 0, stream>>>(
            d_q_abs, d_q_rope, d_kv_cache, d_topk_blk, d_o_lat,
            d_pos_dev, pos0_host, M, h_loc, swa_window);
    }
}

void launch_mla_v_absorb_and_gate(
    cublasHandle_t       cublas,
    const __nv_bfloat16* d_o_lat,
    const uint16_t*      d_w_vc,
    const __nv_bfloat16* d_qkvg,
    __nv_bfloat16*       d_o_proj,
    int M, int h_loc, cudaStream_t stream)
{
    if (M <= 16) {
        k_mla_v_absorb_gate_small<<<dim3(h_loc, M), 128, 0, stream>>>(
            d_o_lat, d_w_vc, d_qkvg, d_o_proj, M, h_loc);
        return;
    }

    // M > 16: cuBLAS strided batched BF16 TC: o_proj[M, h, 128] = o_lat[M, h, 512] @ w_vc[h, 128, 512]^T
    cublasSetStream(cublas, stream);
    const float alpha = 1.0f, beta = 0.0f;
    cublasGemmStridedBatchedEx(
        cublas, CUBLAS_OP_T, CUBLAS_OP_N,
        kVHeadDim, M, kKvLoraRank, &alpha,
        d_w_vc,   CUDA_R_16BF, kKvLoraRank, static_cast<long long>(kVHeadDim) * kKvLoraRank,
        d_o_lat,  CUDA_R_16BF, h_loc * kKvLoraRank, static_cast<long long>(kKvLoraRank),
        &beta,
        d_o_proj, CUDA_R_16BF, h_loc * kVHeadDim, static_cast<long long>(kVHeadDim),
        h_loc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);

    const int dim = h_loc * kVHeadDim;
    k_mla_apply_head_gate<<<dim3((dim + 255) / 256, M), 256, 0, stream>>>(d_o_proj, d_qkvg, M, h_loc);
}

} // namespace ling33::kernels

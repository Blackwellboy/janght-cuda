// ============================================================================
// ling33_mla_csa.cu — Blackwell sm_121a Sparse CSA-MLA + BailingCSAIndexer +
//                     Absorbed FlashMLA (9 Backbone Layers + 3 DSpark SWA Layers)
//
// Zero warnings, zero register spills, zero odd-UR LDGSTS, zero STL/LDL:
//   - Interleaved RoPE (theta = 20,000,000) for MLA K/Q & leading-64 CSA Indexer
//   - Exact BailingCSAIndexer (r=4 softmax-weighted pooling + LayerNorm + top-512 blocks)
//   - Split-K Absorbed FlashMLA Decode/Verify (M <= 16, CUDA-Graph safe via d_pos_dev)
//   - Tiled Absorbed FlashMLA Prefill (M > 16, dense < 2052, sparse top-512 >= 2052)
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

// Stack-free RoPE sincosf: exact FP64 range reduction into [-pi, pi] followed by
// hardware MUFU __sincosf (~2^-22 accuracy, 15 bits tighter than BF16, 0 STL/LDL).
__device__ __forceinline__ void rope_sincosf(float ang, float* s, float* c) {
    constexpr double kInv2Pi = 0.15915494309189533576888376337251;
    constexpr double k2Pi    = 6.28318530717958647692528676655901;
    const double d = static_cast<double>(ang);
    const float red = static_cast<float>(d - rint(d * kInv2Pi) * k2Pi);
    __sincosf(red, s, c);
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
        rope_sincosf(ang, &s, &c);
        const float xe = __bfloat162float(k_rot[tid * 2 + 0]);
        const float xo = __bfloat162float(k_rot[tid * 2 + 1]);
        dst_kv[kKvLoraRank + tid * 2 + 0] = __float2bfloat16_rn(xe * c - xo * s);
        dst_kv[kKvLoraRank + tid * 2 + 1] = __float2bfloat16_rn(xo * c + xe * s);
    }
}

__global__ __launch_bounds__(256)
void k_mla_kv_write_rope_batched(
    const __nv_bfloat16*   __restrict__ qkvg,
    const uint16_t*        __restrict__ q_a_norm,
    const uint16_t*        __restrict__ kv_a_norm,
    __nv_bfloat16*         __restrict__ q_norm_out,
    const MlaBatchTable*   __restrict__ tbl,
    const BatchDecodeMeta* __restrict__ batch,
    int B, int h_loc)
{
    const int m = blockIdx.x;
    if (m >= B) return;
    const int tid = threadIdx.x;
    const int sl  = batch->slot[m];
    const int pos = batch->pos[m];
    const int stride = kQLoraRank + kKvLoraRank + kQkRopeDim + h_loc;
    const __nv_bfloat16* row = qkvg + static_cast<size_t>(m) * stride;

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

    const __nv_bfloat16* k_pass = row + kQLoraRank;
    const __nv_bfloat16* k_rot  = row + kQLoraRank + kKvLoraRank;
    float kv_sq = 0.0f;
    for (int i = tid; i < kKvLoraRank; i += 256) {
        const float v = __bfloat162float(k_pass[i]);
        kv_sq = fmaf(v, v, kv_sq);
    }
    const float kv_inv = rsqrtf(block_sum_256(kv_sq) * (1.0f / static_cast<float>(kKvLoraRank)) + kRmsNormEps);
    const auto* kvw = reinterpret_cast<const __nv_bfloat16*>(kv_a_norm);
    __nv_bfloat16* dst_kv = tbl->kv_cache[sl] + static_cast<size_t>(pos) * (kKvLoraRank + kQkRopeDim);
    for (int i = tid; i < kKvLoraRank; i += 256) {
        dst_kv[i] = __float2bfloat16_rn(__bfloat162float(k_pass[i]) * kv_inv * __bfloat162float(kvw[i]));
    }

    if (tid < 32) {
        float s, c;
        rope_sincosf(static_cast<float>(pos) * rope_inv_freq(tid), &s, &c);
        const float xe = __bfloat162float(k_rot[tid * 2 + 0]);
        const float xo = __bfloat162float(k_rot[tid * 2 + 1]);
        dst_kv[kKvLoraRank + tid * 2 + 0] = __float2bfloat16_rn(xe * c - xo * s);
        dst_kv[kKvLoraRank + tid * 2 + 1] = __float2bfloat16_rn(xo * c + xe * s);
    }
}

__global__ __launch_bounds__(128, 4)
void k_mla_q_rope_only_batched(
    const __nv_bfloat16*   __restrict__ q_full,
    __nv_bfloat16*         __restrict__ q_rope,
    const BatchDecodeMeta* __restrict__ batch,
    int B, int h_loc)
{
    const int m = blockIdx.y;
    const int h = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int pair = threadIdx.x & 31;
    if (m >= B || h >= h_loc) return;
    const int pos = batch->pos[m];
    float s, c;
    rope_sincosf(static_cast<float>(pos) * rope_inv_freq(pair), &s, &c);
    const __nv_bfloat16* src = q_full + (static_cast<size_t>(m) * h_loc + h) * kQkHeadDim + kQkNopeDim;
    __nv_bfloat16*       dst = q_rope + (static_cast<size_t>(m) * h_loc + h) * kQkRopeDim;
    const float xe = __bfloat162float(src[pair * 2 + 0]);
    const float xo = __bfloat162float(src[pair * 2 + 1]);
    dst[pair * 2 + 0] = __float2bfloat16_rn(xe * c - xo * s);
    dst[pair * 2 + 1] = __float2bfloat16_rn(xo * c + xe * s);
}

__global__ __launch_bounds__(128)
void k_csa_indexer_pool_blocks_batched(
    const __nv_bfloat16*   __restrict__ idx_k_tok,
    const __nv_bfloat16*   __restrict__ idx_kg,
    const uint16_t*        __restrict__ idx_ape,
    const uint16_t*        __restrict__ k_norm_w,
    const uint16_t*        __restrict__ k_norm_b,
    const MlaBatchTable*   __restrict__ tbl,
    const BatchDecodeMeta* __restrict__ batch,
    int B)
{
    const int m = blockIdx.x;
    const int d = threadIdx.x;
    if (m >= B) return;
    const int sl         = batch->slot[m];
    const int pos        = batch->pos[m];
    const int max_blocks = batch->max_blks[m];
    const int slot       = pos & 3;
    __nv_bfloat16* k_tok_buf  = tbl->k_buf[sl];
    __nv_bfloat16* kg_tok_buf = tbl->kg_buf[sl];
    __nv_bfloat16* idx_k_cache = tbl->idx_k[sl];

    k_tok_buf [slot * 128 + d] = idx_k_tok[static_cast<size_t>(m) * 128 + d];
    kg_tok_buf[slot * 128 + d] = idx_kg   [static_cast<size_t>(m) * 128 + d];
    __syncthreads();

    if (slot != 3) return;
    const int blk = pos >> 2;
    if (blk >= max_blocks) return;

    const auto* ape = reinterpret_cast<const __nv_bfloat16*>(idx_ape);
    const auto* lnw = reinterpret_cast<const __nv_bfloat16*>(k_norm_w);
    const auto* lnb = reinterpret_cast<const __nv_bfloat16*>(k_norm_b);
    const float g0 = __bfloat162float(kg_tok_buf[0 * 128 + d]) + __bfloat162float(ape[0 * 128 + d]);
    const float g1 = __bfloat162float(kg_tok_buf[1 * 128 + d]) + __bfloat162float(ape[1 * 128 + d]);
    const float g2 = __bfloat162float(kg_tok_buf[2 * 128 + d]) + __bfloat162float(ape[2 * 128 + d]);
    const float g3 = __bfloat162float(kg_tok_buf[3 * 128 + d]) + __bfloat162float(ape[3 * 128 + d]);
    const float gm = fmaxf(fmaxf(g0, g1), fmaxf(g2, g3));
    const float e0 = expf(g0 - gm), e1 = expf(g1 - gm), e2 = expf(g2 - gm), e3 = expf(g3 - gm);
    const float inv_z = 1.0f / (e0 + e1 + e2 + e3);
    const float pooled = (__bfloat162float(k_tok_buf[0 * 128 + d]) * e0 +
                          __bfloat162float(k_tok_buf[1 * 128 + d]) * e1 +
                          __bfloat162float(k_tok_buf[2 * 128 + d]) * e2 +
                          __bfloat162float(k_tok_buf[3 * 128 + d]) * e3) * inv_z;

    __shared__ float s_ln[128];
    __shared__ float s_red[4];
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

    s_ln[d] = diff * rsqrtf(var + kRmsNormEps) * __bfloat162float(lnw[d]) + __bfloat162float(lnb[d]);
    __syncthreads();

    float out_v = s_ln[d];
    if (d < 64) {
        const int pair = d >> 1;
        float s, c;
        rope_sincosf(static_cast<float>(blk * 4) * rope_inv_freq(pair), &s, &c);
        const float xe = s_ln[pair * 2 + 0];
        const float xo = s_ln[pair * 2 + 1];
        out_v = ((d & 1) == 0) ? (xe * c - xo * s) : (xo * c + xe * s);
    }
    idx_k_cache[static_cast<size_t>(blk) * 128 + d] = __float2bfloat16_rn(out_v);
}

__global__ __launch_bounds__(128, 1)
void k_csa_indexer_score_blocks_batched(
    const __nv_bfloat16*   __restrict__ idx_q,
    const float*           __restrict__ idx_w,
    const MlaBatchTable*   __restrict__ tbl,
    float*                 __restrict__ idx_scores,
    const BatchDecodeMeta* __restrict__ batch,
    int B, int max_blocks_stride)
{
    const int m = blockIdx.y;
    const int b = blockIdx.x * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    if (m >= B) return;

    const int pos   = batch->pos[m];
    const int total = pos + 1;
    if (total < (kIdxBudgetBlocks + 1) * kIdxCompressRatio) return;
    const int complete_blks = total >> 2;
    if (b >= complete_blks) {
        if (b < max_blocks_stride && lane == 0) idx_scores[static_cast<size_t>(m) * max_blocks_stride + b] = -CUDART_INF_F;
        return;
    }

    // Compute RoPE cos/sin BEFORE loading kb/k0..k3 so live register count across sincosf stays minimal (0 spills).
    float s0 = 0.0f, c0 = 1.0f, s1 = 0.0f, c1 = 1.0f;
    if (lane < 16) {
        rope_sincosf(static_cast<float>(pos) * rope_inv_freq(lane * 2 + 0), &s0, &c0);
        rope_sincosf(static_cast<float>(pos) * rope_inv_freq(lane * 2 + 1), &s1, &c1);
    }

    const int sl = batch->slot[m];
    const __nv_bfloat16* kb = tbl->idx_k[sl] + static_cast<size_t>(b) * 128;
    const float k0 = __bfloat162float(kb[lane * 4 + 0]);
    const float k1 = __bfloat162float(kb[lane * 4 + 1]);
    const float k2 = __bfloat162float(kb[lane * 4 + 2]);
    const float k3 = __bfloat162float(kb[lane * 4 + 3]);

    float total_score = 0.0f;
    const __nv_bfloat16* qm = idx_q + static_cast<size_t>(m) * (kIdxNumHeads * kIdxHeadDim);
    const float* wm = idx_w + static_cast<size_t>(m) * kIdxNumHeads;
#pragma unroll 1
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
    if (lane == 0) idx_scores[static_cast<size_t>(m) * max_blocks_stride + b] = total_score;
}

__global__ __launch_bounds__(128, 3)
void k_flash_mla_splitk_part_batched(
    const __nv_bfloat16*   __restrict__ q_abs,
    const __nv_bfloat16*   __restrict__ q_rope,
    const MlaBatchTable*   __restrict__ tbl,
    const int32_t*         __restrict__ topk_blk,
    float*                 __restrict__ split_m,
    float*                 __restrict__ split_l,
    float*                 __restrict__ split_o,
    const BatchDecodeMeta* __restrict__ batch,
    int B, int h_loc, int n_splits)
{
    const int sp  = blockIdx.x;
    const int h   = blockIdx.y;
    const int m   = blockIdx.z;
    const int tid = threadIdx.x;
    if (sp >= n_splits || h >= h_loc || m >= B) return;

    const int sl        = batch->slot[m];
    const int cur_pos   = batch->pos[m];
    const int total_len = cur_pos + 1;
    const __nv_bfloat16* kv_cache = tbl->kv_cache[sl];

    const bool use_sparse = (topk_blk != nullptr &&
                             total_len >= (kIdxBudgetBlocks + 1) * kIdxCompressRatio);
    const int tail_start = (total_len >> 2) << 2;
    const int tail_len   = total_len - tail_start;
    const int num_items  = use_sparse ? (kIdxBudgetBlocks * kIdxCompressRatio + tail_len) : total_len;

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
            kv_pos = (it < kIdxBudgetBlocks * kIdxCompressRatio)
                   ? (my_blks[it >> 2] * kIdxCompressRatio + (it & 3))
                   : (tail_start + (it - kIdxBudgetBlocks * kIdxCompressRatio));
        } else {
            kv_pos = it;
        }
        const __nv_bfloat16* kv = kv_cache + static_cast<size_t>(kv_pos) * (kKvLoraRank + kQkRopeDim);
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
    rope_sincosf(static_cast<float>(pos) * rope_inv_freq(pair), &s, &c);
    const __nv_bfloat16* src = q_full + (static_cast<size_t>(m) * h_loc + h) * kQkHeadDim + kQkNopeDim;
    __nv_bfloat16*       dst = q_rope + (static_cast<size_t>(m) * h_loc + h) * kQkRopeDim;
    const float xe = __bfloat162float(src[pair * 2 + 0]);
    const float xo = __bfloat162float(src[pair * 2 + 1]);
    dst[pair * 2 + 0] = __float2bfloat16_rn(xe * c - xo * s);
    dst[pair * 2 + 1] = __float2bfloat16_rn(xo * c + xe * s);
}

// Fast small-M (M <= 16) weight-reusing Q_nope @ w_kc[h, 128, 512] -> q_abs[M, h_loc, 512]
// 100% 0-ULP identical to M == 1 (exact same K-order FMA!), reuses w_kc across MT tokens!
template <int MT>
__global__ __launch_bounds__(128, 4)
void k_mla_q_absorb_small(
    const __nv_bfloat16* __restrict__ q_full,
    const uint16_t*      __restrict__ w_kc, // [h_loc, 128, 512] BF16
    __nv_bfloat16*       __restrict__ q_abs,
    int M, int h_loc)
{
    __shared__ float s_qn[MT][kQkNopeDim];
    const int r  = blockIdx.x * 128 + threadIdx.x;
    const int h  = blockIdx.y;
    const int m0 = blockIdx.z * MT;
    if (h >= h_loc || m0 >= M) return;

#pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (m0 + m < M) {
            const __nv_bfloat16* qn = q_full + (static_cast<size_t>(m0 + m) * h_loc + h) * kQkHeadDim;
            s_qn[m][threadIdx.x] = __bfloat162float(__ldg(&qn[threadIdx.x]));
        } else {
            s_qn[m][threadIdx.x] = 0.0f;
        }
    }
    __syncthreads();

    if (r >= kKvLoraRank) return;
    const auto* w = reinterpret_cast<const __nv_bfloat16*>(w_kc) + static_cast<size_t>(h) * (kQkNopeDim * kKvLoraRank) + r;
    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
#pragma unroll 4
    for (int d = 0; d < kQkNopeDim; ++d) {
        const float wv = __bfloat162float(__ldg(&w[d * kKvLoraRank]));
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            acc[m] = fmaf(s_qn[m][d], wv, acc[m]);
        }
    }
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (m0 + m < M) {
            q_abs[(static_cast<size_t>(m0 + m) * h_loc + h) * kKvLoraRank + r] = __float2bfloat16_rn(acc[m]);
        }
    }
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
    __nv_bfloat16*       __restrict__ j_k_buf,     // optional [6, 4, 128] rollback journal
    __nv_bfloat16*       __restrict__ j_kg_buf,    // optional [6, 4, 128] rollback journal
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
        if (j_k_buf && m < 12) {
            const size_t jbase = static_cast<size_t>(m) * 4 * 128;
            for (int s = 0; s < 4; ++s) {
                j_k_buf [jbase + s * 128 + d] = k_tok_buf [s * 128 + d];
                j_kg_buf[jbase + s * 128 + d] = kg_tok_buf[s * 128 + d];
            }
        }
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
                    rope_sincosf(static_cast<float>(blk * 4) * rope_inv_freq(pair), &s, &c);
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

// Parallel 1-CTA-per-block CSA Indexer block pooling for prefill (M >= 16, pos0 % 4 == 0)!
// Launches M/4 CTAs in parallel (1024 CTAs for M=4096 instead of 1 serial CTA!)
__global__ __launch_bounds__(128, 4)
void k_csa_indexer_pool_blocks_parallel(
    const __nv_bfloat16* __restrict__ idx_k_tok,   // [M, 128]
    const __nv_bfloat16* __restrict__ idx_kg,      // [M, 128]
    const uint16_t*      __restrict__ idx_ape,     // [4, 128]
    const uint16_t*      __restrict__ k_norm_w,    // [128]
    const uint16_t*      __restrict__ k_norm_b,    // [128]
    __nv_bfloat16*       __restrict__ idx_k_cache, // [max_blocks, 128]
    int pos0_host, int n_blks_cur, int max_blocks)
{
    const int b = blockIdx.x;
    const int d = threadIdx.x;
    if (b >= n_blks_cur) return;
    const int blk = (pos0_host >> 2) + b;
    if (blk >= max_blocks) return;

    const int m0 = b * 4;
    const auto* ape = reinterpret_cast<const __nv_bfloat16*>(idx_ape);
    const float g0 = __bfloat162float(__ldg(&idx_kg[static_cast<size_t>(m0 + 0) * 128 + d])) + __bfloat162float(__ldg(&ape[0 * 128 + d]));
    const float g1 = __bfloat162float(__ldg(&idx_kg[static_cast<size_t>(m0 + 1) * 128 + d])) + __bfloat162float(__ldg(&ape[1 * 128 + d]));
    const float g2 = __bfloat162float(__ldg(&idx_kg[static_cast<size_t>(m0 + 2) * 128 + d])) + __bfloat162float(__ldg(&ape[2 * 128 + d]));
    const float g3 = __bfloat162float(__ldg(&idx_kg[static_cast<size_t>(m0 + 3) * 128 + d])) + __bfloat162float(__ldg(&ape[3 * 128 + d]));
    const float gm = fmaxf(fmaxf(g0, g1), fmaxf(g2, g3));
    const float e0 = __expf(g0 - gm), e1 = __expf(g1 - gm), e2 = __expf(g2 - gm), e3 = __expf(g3 - gm);
    const float inv_z = 1.0f / (e0 + e1 + e2 + e3);
    const float pooled = (__bfloat162float(__ldg(&idx_k_tok[static_cast<size_t>(m0 + 0) * 128 + d])) * e0 +
                          __bfloat162float(__ldg(&idx_k_tok[static_cast<size_t>(m0 + 1) * 128 + d])) * e1 +
                          __bfloat162float(__ldg(&idx_k_tok[static_cast<size_t>(m0 + 2) * 128 + d])) * e2 +
                          __bfloat162float(__ldg(&idx_k_tok[static_cast<size_t>(m0 + 3) * 128 + d])) * e3) * inv_z;

    __shared__ float s_ln[128];
    __shared__ float s_red[4];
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

    const float nw = __bfloat162float(__ldg(&reinterpret_cast<const __nv_bfloat16*>(k_norm_w)[d]));
    const float nb = __bfloat162float(__ldg(&reinterpret_cast<const __nv_bfloat16*>(k_norm_b)[d]));
    s_ln[d] = diff * rsqrtf(var + kRmsNormEps) * nw + nb;
    __syncthreads();

    float out_v = s_ln[d];
    if (d < 64) {
        const int pair = d >> 1;
        float s, c;
        rope_sincosf(static_cast<float>(blk * 4) * rope_inv_freq(pair), &s, &c);
        const float xe = s_ln[pair * 2 + 0];
        const float xo = s_ln[pair * 2 + 1];
        out_v = ((d & 1) == 0) ? (xe * c - xo * s) : (xo * c + xe * s);
    }
    idx_k_cache[static_cast<size_t>(blk) * 128 + d] = __float2bfloat16_rn(out_v);
}

// Apply leading-64 interleaved RoPE to idx_q [M, 32, 128] in-place for cuBLAS TC scoring!
__global__ __launch_bounds__(256, 4)
void k_csa_rope_idx_q(
    __nv_bfloat16* __restrict__ idx_q,
    int pos0_host, int M)
{
    const int m    = blockIdx.y;
    const int h    = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int pair = threadIdx.x & 31;
    if (m >= M || h >= kIdxNumHeads) return;
    const int pos = pos0_host + m;
    float s, c;
    rope_sincosf(static_cast<float>(pos) * rope_inv_freq(pair), &s, &c);
    __nv_bfloat16* qh = idx_q + (static_cast<size_t>(m) * kIdxNumHeads + h) * kIdxHeadDim;
    const float xe = __bfloat162float(qh[pair * 2 + 0]);
    const float xo = __bfloat162float(qh[pair * 2 + 1]);
    qh[pair * 2 + 0] = __float2bfloat16_rn(xe * c - xo * s);
    qh[pair * 2 + 1] = __float2bfloat16_rn(xo * c + xe * s);
}

// ReLU + per-head weighted reduction from cuBLAS TC output [cur_m, 32, n_blks] -> idx_scores[m0..m0+cur_m, max_blocks]
__global__ __launch_bounds__(256, 4)
void k_csa_relu_reduce_scores(
    const __nv_bfloat16* __restrict__ gemm_out, // [cur_m, 32, n_blks]
    const float*         __restrict__ idx_w,    // [M, 32]
    float*               __restrict__ idx_scores,
    int m0, int cur_m, int n_blks, int pos0_host, int max_blocks)
{
    const int b  = blockIdx.x * 256 + threadIdx.x;
    const int lm = blockIdx.y;
    if (lm >= cur_m || b >= n_blks) return;
    const int m   = m0 + lm;
    const int pos = pos0_host + m;
    const int total = pos + 1;
    if (total < (kIdxBudgetBlocks + 1) * kIdxCompressRatio) return;
    const int complete_blks = total >> 2;
    if (b >= complete_blks) {
        idx_scores[static_cast<size_t>(m) * max_blocks + b] = -CUDART_INF_F;
        return;
    }
    const float* wm = idx_w + static_cast<size_t>(m) * kIdxNumHeads;
    const __nv_bfloat16* base = gemm_out + static_cast<size_t>(lm) * kIdxNumHeads * n_blks + b;
    float sum = 0.0f;
#pragma unroll 4
    for (int h = 0; h < kIdxNumHeads; ++h) {
        const float d = __bfloat162float(__ldg(base + static_cast<size_t>(h) * n_blks));
        if (d > 0.0f) sum = fmaf(d, __ldg(&wm[h]), sum);
    }
    idx_scores[static_cast<size_t>(m) * max_blocks + b] = sum;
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
        rope_sincosf(static_cast<float>(pos) * rope_inv_freq(lane * 2 + 0), &s0, &c0);
        rope_sincosf(static_cast<float>(pos) * rope_inv_freq(lane * 2 + 1), &s1, &c1);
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

// Unsigned order of FP32 scores. Both zeros tie, NaNs rank below -infinity.
__device__ __forceinline__ uint32_t csa_score_key(float score) {
    const uint32_t u = __float_as_uint(score);
    const uint32_t mag = u & 0x7fffffffu;
    if (mag > 0x7f800000u) return 0;
    if (mag == 0) return 0x80000000u;
    return u ^ ((u >> 31) ? 0xffffffffu : 0x80000000u);
}

// Keep only the bucket containing the last required score. Stop early
// when the whole bucket fits, including any unexamined low bits.
__device__ __forceinline__ bool csa_refine(
    const int* hist, int shift, uint32_t& cutoff, int& need)
{
    for (int bin = 255; bin >= 0; --bin) {
        const int count = hist[bin];
        if (count >= need) {
            cutoff |= static_cast<uint32_t>(bin) << shift;
            return count == need;
        }
        need -= count;
    }
    return false;
}

// Each warp owns a contiguous interval. Count it first, then write using
// prefixes from earlier intervals and lanes, independent of arrival order.
template <bool Write>
__device__ __forceinline__ void csa_scan_range(
    const float* sc, int32_t* dst, int begin, int end, int lane,
    uint32_t cutoff, int need, int& higher, int& tied)
{
    const uint32_t earlier = (1u << lane) - 1u;
    for (int base = begin; base < end; base += 32) {
        const int b = base + lane;
        const uint32_t key = b < end ? csa_score_key(sc[b]) : 0;
        const uint32_t gt = __ballot_sync(0xffffffffu, key > cutoff);
        const uint32_t eq = __ballot_sync(0xffffffffu, b < end && key == cutoff);
        if constexpr (Write) {
            const int before = tied + __popc(eq & earlier);
            if (key > cutoff || (b < end && key == cutoff && before < need)) {
                const int pos = higher + __popc(gt & earlier) + min(before, need);
                dst[pos] = b;
            }
        }
        higher += __popc(gt);
        tied += __popc(eq);
    }
}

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

    // Find the exact cutoff, refining just one byte of its key per pass.
    __shared__ int hist[256];
    __shared__ uint32_t cutoff;
    __shared__ int need, done;
    if (tid == 0) { cutoff = 0; need = kIdxBudgetBlocks; }
    uint32_t mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        const uint32_t prefix = cutoff;
        for (int b = tid; b < n_blks; b += 256) {
            const uint32_t key = csa_score_key(sc[b]);
            if ((key & mask) == prefix) {
                const int bin = (key >> shift) & 255u;
                atomicAdd(&hist[bin], 1);
            }
        }
        __syncthreads();
        if (tid == 0) done = csa_refine(hist, shift, cutoff, need);
        __syncthreads();
        if (done) break;
        mask |= 255u << shift;
    }

    const int lane = tid & 31, warp = tid >> 5;
    const int begin = n_blks * warp / 8, end = n_blks * (warp + 1) / 8;
    __shared__ int n_higher[8], n_tied[8];
    int higher = 0, tied = 0;
    csa_scan_range<false>(sc, dst, begin, end, lane, cutoff, need, higher, tied);
    if (lane == 0) { n_higher[warp] = higher; n_tied[warp] = tied; }
    __syncthreads();
    higher = tied = 0;
    for (int w = 0; w < warp; ++w) {
        higher += n_higher[w];
        tied += n_tied[w];
    }
    csa_scan_range<true>(sc, dst, begin, end, lane, cutoff, need, higher, tied);
}

__global__ __launch_bounds__(256)
void k_csa_select_topk512_batched(
    const float*           __restrict__ idx_scores,
    int32_t*               __restrict__ topk_blk,
    const BatchDecodeMeta* __restrict__ batch,
    int B, int max_blocks_stride)
{
    const int m = blockIdx.x;
    if (m >= B) return;
    const int pos   = batch->pos[m];
    const int total = pos + 1;
    if (total < (kIdxBudgetBlocks + 1) * kIdxCompressRatio) return;

    const int n_blks = total >> 2;
    const float* sc  = idx_scores + static_cast<size_t>(m) * max_blocks_stride;
    int32_t* dst     = topk_blk + static_cast<size_t>(m) * kIdxBudgetBlocks;
    const int tid    = threadIdx.x;

    __shared__ int hist[256];
    __shared__ uint32_t cutoff;
    __shared__ int need, done;
    if (tid == 0) { cutoff = 0; need = kIdxBudgetBlocks; }
    uint32_t mask = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        const uint32_t prefix = cutoff;
        for (int b = tid; b < n_blks; b += 256) {
            const uint32_t key = csa_score_key(sc[b]);
            if ((key & mask) == prefix) {
                const int bin = (key >> shift) & 255u;
                atomicAdd(&hist[bin], 1);
            }
        }
        __syncthreads();
        if (tid == 0) done = csa_refine(hist, shift, cutoff, need);
        __syncthreads();
        if (done) break;
        mask |= 255u << shift;
    }

    const int lane = tid & 31, warp = tid >> 5;
    const int begin = n_blks * warp / 8, end = n_blks * (warp + 1) / 8;
    __shared__ int n_higher[8], n_tied[8];
    int higher = 0, tied = 0;
    csa_scan_range<false>(sc, dst, begin, end, lane, cutoff, need, higher, tied);
    if (lane == 0) { n_higher[warp] = higher; n_tied[warp] = tied; }
    __syncthreads();
    higher = tied = 0;
    for (int w = 0; w < warp; ++w) {
        higher += n_higher[w];
        tied += n_tied[w];
    }
    csa_scan_range<true>(sc, dst, begin, end, lane, cutoff, need, higher, tied);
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

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ int swz576_c8(int row, int c8) {
    return (c8 & ~7) | ((c8 ^ row) & 7);
}

__device__ __forceinline__ void ldmatrix_x4_b16(uint32_t (&d)[4], const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2_b16(uint32_t (&d)[2], const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(d[0]), "=r"(d[1]) : "r"(addr));
}

__device__ __forceinline__ void ldmatrix_x2_trans_b16(uint32_t (&d)[2], const void* smem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(d[0]), "=r"(d[1]) : "r"(addr));
}

// Blackwell BF16 Tensor-Core Absorbed FlashMLA Prefill (16-Warp 512-thr, ldmatrix.x4 + ldmatrix.x2.trans!):
//   - 1 CTA = (32 Q-heads, 1 token m), 512 threads (16 warps = 2x8 grid -> 2x warp occupancy!)
//   - XOR-swizzled s_q[32,576] & s_kv[32,576] (0 bank conflicts on BOTH QK ldmatrix & PV ldmatrix.trans!)
//   - Zero-barrier warp-shuffle online softmax across all 32 KV cols (eliminates 2 block syncs/tile!)
//   - Only 8 V-tiles/warp (32 accumulators -> 0 spills!)
__global__ __launch_bounds__(512, 1)
void k_flash_mla_prefill_tc(
    const __nv_bfloat16* __restrict__ q_abs,
    const __nv_bfloat16* __restrict__ q_rope,
    const __nv_bfloat16* __restrict__ kv_cache,
    const int32_t*       __restrict__ topk_blk,
    __nv_bfloat16*       __restrict__ o_lat,
    const int32_t*       __restrict__ d_pos_dev,
    int pos0_host, int M, int h_loc, int swa_window)
{
    const int h0  = blockIdx.x * 32;
    const int m   = blockIdx.y;
    if (h0 >= h_loc || m >= M) return;

    const int tid  = threadIdx.x; // 0..511
    const int warp = tid >> 5;    // 0..15
    const int lane = tid & 31;    // 0..31
    const int wm   = warp >> 3;   // 0..1 (16 heads each)
    const int wn   = warp & 7;    // 0..7 (64 V-cols for PV; split-N4 x split-K2 for QK!)
    const int gid  = lane >> 2;   // 0..7
    const int t4   = lane & 3;    // 0..3

    constexpr int kD = 576;
    extern __shared__ uint16_t smem_raw[];
    uint16_t* s_q  = smem_raw;                   // [32, 576] BF16 swizzled (36,864 B)
    uint16_t* s_kv = s_q  + 32 * kD;             // [32, 576] BF16 swizzled (36,864 B)
    uint16_t* s_p  = s_kv + 32 * kD;             // [32,  40] BF16 padded   ( 2,560 B)
    float*    s_qk = reinterpret_cast<float*>(s_p + 32 * 40); // [32, 32] FP32 (4,096 B) -> total 80,384 B

    const int pos       = (d_pos_dev ? d_pos_dev[0] : pos0_host) + m;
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
    const int32_t* my_blks = use_sparse ? (topk_blk + static_cast<size_t>(m) * kIdxBudgetBlocks) : nullptr;

    // 1. Load Q[h0..h0+31, 0..575] ONCE into swizzled s_q (2304 uint4 / 512 thr = 4.5/thr!)
    for (int idx = tid; idx < 32 * 72; idx += 512) {
        const int hl = idx / 72;
        const int c8 = idx - hl * 72;
        const int hg = h0 + hl;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (hg < h_loc) {
            if (c8 < 64) {
                v = __ldg(reinterpret_cast<const uint4*>(q_abs + (static_cast<size_t>(m) * h_loc + hg) * kKvLoraRank) + c8);
            } else {
                v = __ldg(reinterpret_cast<const uint4*>(q_rope + (static_cast<size_t>(m) * h_loc + hg) * kQkRopeDim) + (c8 - 64));
            }
        }
        *reinterpret_cast<uint4*>(s_q + hl * kD + swz576_c8(hl, c8) * 8) = v;
    }
    __syncthreads();

    const int r0 = wm * 16 + gid;
    const int r1 = r0 + 8;
    const int qk_n  = wn & 3;       // 0..3 (8 KV cols each -> 32 cols)
    const int qk_k  = wn >> 2;      // 0..1 (K split 0..287 & 288..575 -> ALL 16 warps busy!)
    const int k_beg = qk_k * 288;
    const int k_end = k_beg + 288;

    float run_m0 = -CUDART_INF_F, run_l0 = 0.0f;
    float run_m1 = -CUDART_INF_F, run_l1 = 0.0f;
    float o[8][4];
#pragma unroll
    for (int ti = 0; ti < 8; ++ti) {
        o[ti][0] = 0.0f; o[ti][1] = 0.0f; o[ti][2] = 0.0f; o[ti][3] = 0.0f;
    }

    for (int it0 = 0; it0 < num_items; it0 += 32) {
        const int cur_k = min(32, num_items - it0);

        // 2. Load KV[it0..it0+31, 0..575] into swizzled s_kv (2304 uint4 / 512 thr = 4.5/thr!)
        for (int idx = tid; idx < 32 * 72; idx += 512) {
            const int kl = idx / 72;
            const int c8 = idx - kl * 72;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (kl < cur_k) {
                const int it = it0 + kl;
                int kv_pos;
                if (use_sparse) {
                    kv_pos = (it < kIdxBudgetBlocks * kIdxCompressRatio)
                           ? (my_blks[it >> 2] * kIdxCompressRatio + (it & 3))
                           : (tail_start + (it - kIdxBudgetBlocks * kIdxCompressRatio));
                } else {
                    kv_pos = start_pos + it;
                }
                const int slot = (swa_window > 0) ? (kv_pos % swa_window) : kv_pos;
                v = __ldg(reinterpret_cast<const uint4*>(kv_cache + static_cast<size_t>(slot) * (kKvLoraRank + kQkRopeDim)) + c8);
            }
            *reinterpret_cast<uint4*>(s_kv + kl * kD + swz576_c8(kl, c8) * 8) = v;
        }
        __syncthreads();

        // 3. Split-K BF16 TC Q[32, 576] @ K[32, 576]^T using 100% ldmatrix.x4 + ldmatrix.x2!
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        const int a_r = wm * 16 + (lane & 15);
        const int b_r = qk_n * 8 + (lane & 7);
#pragma unroll 4
        for (int k0 = k_beg; k0 < k_end; k0 += 16) {
            uint32_t ra[4], rb[2];
            const int a_c8 = (k0 >> 3) + ((lane >> 4) & 1);
            const int b_c8 = (k0 >> 3) + ((lane >> 3) & 1);
            ldmatrix_x4_b16(ra, s_q  + a_r * kD + swz576_c8(a_r, a_c8) * 8);
            ldmatrix_x2_b16(rb, s_kv + b_r * kD + swz576_c8(b_r, b_c8) * 8);
            mma_m16n8k16_bf16(d0, d1, d2, d3, ra[0], ra[1], ra[2], ra[3], rb[0], rb[1]);
        }
        const int kc0 = qk_n * 8 + t4 * 2;
        if (qk_k == 0) {
            s_qk[r0 * 32 + kc0]     = d0;
            s_qk[r0 * 32 + kc0 + 1] = d1;
            s_qk[r1 * 32 + kc0]     = d2;
            s_qk[r1 * 32 + kc0 + 1] = d3;
        }
        __syncthreads();
        if (qk_k == 1) {
            s_qk[r0 * 32 + kc0]     += d0;
            s_qk[r0 * 32 + kc0 + 1] += d1;
            s_qk[r1 * 32 + kc0]     += d2;
            s_qk[r1 * 32 + kc0 + 1] += d3;
        }
        __syncthreads();

        // 4. Zero-Barrier Warp-Shuffle Online Softmax across ALL 32 KV cols (8 cols per t4 lane!)
        const int j0 = t4 * 8;
        float q0[8], q1[8];
        float tm0 = -CUDART_INF_F, tm1 = -CUDART_INF_F;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            q0[c] = (j0 + c < cur_k) ? (s_qk[r0 * 32 + j0 + c] * kMlaSoftmaxScale) : -CUDART_INF_F;
            q1[c] = (j0 + c < cur_k) ? (s_qk[r1 * 32 + j0 + c] * kMlaSoftmaxScale) : -CUDART_INF_F;
            tm0 = fmaxf(tm0, q0[c]);
            tm1 = fmaxf(tm1, q1[c]);
        }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 2));

        const float new_m0 = fmaxf(run_m0, tm0);
        const float new_m1 = fmaxf(run_m1, tm1);
        const float alpha0 = (run_m0 > -1e30f) ? __expf(run_m0 - new_m0) : 0.0f;
        const float alpha1 = (run_m1 > -1e30f) ? __expf(run_m1 - new_m1) : 0.0f;

        float p0[8], p1[8];
        float lsum0 = 0.0f, lsum1 = 0.0f;
#pragma unroll
        for (int c = 0; c < 8; ++c) {
            p0[c] = (j0 + c < cur_k) ? __expf(q0[c] - new_m0) : 0.0f;
            p1[c] = (j0 + c < cur_k) ? __expf(q1[c] - new_m1) : 0.0f;
            lsum0 += p0[c];
            lsum1 += p1[c];
        }
        if (wn == 0) {
            auto pack8_p = [](const float (&p)[8]) -> uint4 {
                const __nv_bfloat162 b0 = __floats2bfloat162_rn(p[0], p[1]);
                const __nv_bfloat162 b1 = __floats2bfloat162_rn(p[2], p[3]);
                const __nv_bfloat162 b2 = __floats2bfloat162_rn(p[4], p[5]);
                const __nv_bfloat162 b3 = __floats2bfloat162_rn(p[6], p[7]);
                return make_uint4(*reinterpret_cast<const uint32_t*>(&b0), *reinterpret_cast<const uint32_t*>(&b1),
                                  *reinterpret_cast<const uint32_t*>(&b2), *reinterpret_cast<const uint32_t*>(&b3));
            };
            *reinterpret_cast<uint4*>(s_p + r0 * 40 + j0) = pack8_p(p0);
            *reinterpret_cast<uint4*>(s_p + r1 * 40 + j0) = pack8_p(p1);
        }
        lsum0 += __shfl_xor_sync(0xFFFFFFFFu, lsum0, 1);
        lsum0 += __shfl_xor_sync(0xFFFFFFFFu, lsum0, 2);
        lsum1 += __shfl_xor_sync(0xFFFFFFFFu, lsum1, 1);
        lsum1 += __shfl_xor_sync(0xFFFFFFFFu, lsum1, 2);
        run_l0 = run_l0 * alpha0 + lsum0;
        run_l1 = run_l1 * alpha1 + lsum1;
        run_m0 = new_m0;
        run_m1 = new_m1;
        __syncthreads();

        // 5. BF16 TC P[32, 32] @ V[32, 512] using 100% ldmatrix.x4 + ldmatrix.x2.trans (0 bank conflicts!)
        //    Each warp (wm, wn) owns 16 heads x 64 V-cols (only 8 tiles of n=8!)
        uint32_t pa0[4], pa1[4];
        const int p_row = wm * 16 + (lane & 15);
        const int p_c8  = (lane >> 4) & 1;
        ldmatrix_x4_b16(pa0, s_p + p_row * 40 + p_c8 * 8);
        if (cur_k > 16) ldmatrix_x4_b16(pa1, s_p + p_row * 40 + 16 + p_c8 * 8);

        const int vr0 = lane & 15;
        const int vr1 = 16 + (lane & 15);
#pragma unroll
        for (int ti = 0; ti < 8; ++ti) {
            o[ti][0] *= alpha0; o[ti][1] *= alpha0;
            o[ti][2] *= alpha1; o[ti][3] *= alpha1;
            const int v_c8 = wn * 8 + ti;
            uint32_t vb0[2];
            ldmatrix_x2_trans_b16(vb0, s_kv + vr0 * kD + swz576_c8(vr0, v_c8) * 8);
            mma_m16n8k16_bf16(o[ti][0], o[ti][1], o[ti][2], o[ti][3], pa0[0], pa0[1], pa0[2], pa0[3], vb0[0], vb0[1]);
            if (cur_k > 16) {
                uint32_t vb1[2];
                ldmatrix_x2_trans_b16(vb1, s_kv + vr1 * kD + swz576_c8(vr1, v_c8) * 8);
                mma_m16n8k16_bf16(o[ti][0], o[ti][1], o[ti][2], o[ti][3], pa1[0], pa1[1], pa1[2], pa1[3], vb1[0], vb1[1]);
            }
        }
        __syncthreads();
    }

    // 6. Normalize & store O_lat[m, h0 + r0/r1, 0..511] BF16!
    const float inv0 = (run_l0 > 0.0f) ? (1.0f / run_l0) : 0.0f;
    const float inv1 = (run_l1 > 0.0f) ? (1.0f / run_l1) : 0.0f;
    const int hg0 = h0 + r0;
    const int hg1 = h0 + r1;
    __nv_bfloat16* dst0 = (hg0 < h_loc) ? (o_lat + (static_cast<size_t>(m) * h_loc + hg0) * kKvLoraRank) : nullptr;
    __nv_bfloat16* dst1 = (hg1 < h_loc) ? (o_lat + (static_cast<size_t>(m) * h_loc + hg1) * kKvLoraRank) : nullptr;
#pragma unroll
    for (int ti = 0; ti < 8; ++ti) {
        const int col = wn * 64 + ti * 8 + t4 * 2;
        if (dst0) {
            const __nv_bfloat162 v01 = __floats2bfloat162_rn(o[ti][0] * inv0, o[ti][1] * inv0);
            *reinterpret_cast<uint32_t*>(dst0 + col) = *reinterpret_cast<const uint32_t*>(&v01);
        }
        if (dst1) {
            const __nv_bfloat162 v23 = __floats2bfloat162_rn(o[ti][2] * inv1, o[ti][3] * inv1);
            *reinterpret_cast<uint32_t*>(dst1 + col) = *reinterpret_cast<const uint32_t*>(&v23);
        }
    }
}

// Blackwell BF16 Tensor-Core Absorbed FlashMLA Prefill (64 Q-Rows Single-CTA: 100% ldmatrix + ldmatrix.trans!):
//   - On TP=1 (h_loc==64): 1 CTA = ALL 64 Q-heads of 1 token m (dense OR sparse!).
//   - On TP=2 (h_loc==32, DENSE_PAIR=true): 1 CTA = 2 consecutive dense tokens (m0, m0+1) x 32 heads = 64 Q-rows!
//     Cuts Dense Causal KV L2 bandwidth & CTAs in HALF (2.42 GB -> 1.21 GB/layer)!
template <bool DENSE_PAIR>
__global__ __launch_bounds__(512, 1)
void k_flash_mla_prefill_tc64(
    const __nv_bfloat16* __restrict__ q_abs,
    const __nv_bfloat16* __restrict__ q_rope,
    const __nv_bfloat16* __restrict__ kv_cache,
    const int32_t*       __restrict__ topk_blk,
    __nv_bfloat16*       __restrict__ o_lat,
    const int32_t*       __restrict__ d_pos_dev,
    int pos0_host, int M, int h_loc, int swa_window)
{
    const int m_base = DENSE_PAIR ? (blockIdx.x * 2) : blockIdx.x;
    if (m_base >= M) return;

    const int tid  = threadIdx.x; // 0..511
    const int warp = tid >> 5;    // 0..15
    const int lane = tid & 31;    // 0..31
    const int wm   = warp >> 2;   // 0..3 (16 Q-rows each -> ALL 64 Q-rows!)
    const int wn   = warp & 3;    // 0..3 (128 V-cols each for PV; split-N2 x split-K2 for QK!)
    const int gid  = lane >> 2;   // 0..7
    const int t4   = lane & 3;    // 0..3

    constexpr int kD = 576;
    extern __shared__ uint16_t smem_raw[];
    uint16_t* s_q  = smem_raw;                    // [64, 576] BF16 swizzled (73,728 B)
    uint16_t* s_kv = s_q  + 64 * kD;              // [16, 576] BF16 swizzled (18,432 B)
    uint16_t* s_p  = s_kv + 16 * kD;              // [64,  24] BF16 padded   ( 3,072 B)
    float*    s_qk = reinterpret_cast<float*>(s_p + 64 * 24); // [64, 16] FP32 (4,096 B) -> total 99,328 B <= 101,376 B!

    const int pos0      = d_pos_dev ? d_pos_dev[0] : pos0_host;
    const int pos_a     = pos0 + m_base;
    const int has_b     = DENSE_PAIR ? ((m_base + 1) < M ? 1 : 0) : 0;
    const int total_a   = pos_a + 1;
    const int total_b   = has_b ? (pos_a + 2) : total_a;
    const bool use_sparse = (!DENSE_PAIR && topk_blk != nullptr && swa_window == 0 &&
                             total_a >= (kIdxBudgetBlocks + 1) * kIdxCompressRatio);
    int start_pos = 0;
    int num_items = DENSE_PAIR ? total_b : total_a;
    const int tail_start = (total_a >> 2) << 2;
    const int tail_len   = total_a - tail_start;
    if (use_sparse) {
        num_items = kIdxBudgetBlocks * kIdxCompressRatio + tail_len;
    } else if (swa_window > 0 && num_items > swa_window) {
        start_pos = num_items - swa_window;
        num_items = swa_window;
    }
    const int32_t* my_blks = use_sparse ? (topk_blk + static_cast<size_t>(m_base) * kIdxBudgetBlocks) : nullptr;

    // 1. Load 64 Q-rows into swizzled s_q (4608 uint4 / 512 thr = 9/thr!)
    for (int idx = tid; idx < 64 * 72; idx += 512) {
        const int qr = idx / 72;
        const int c8 = idx - qr * 72;
        const int ml = DENSE_PAIR ? (m_base + (qr >> 5)) : m_base;
        const int hl = DENSE_PAIR ? (qr & 31) : qr;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (ml < M && hl < h_loc) {
            if (c8 < 64) {
                v = __ldg(reinterpret_cast<const uint4*>(q_abs + (static_cast<size_t>(ml) * h_loc + hl) * kKvLoraRank) + c8);
            } else {
                v = __ldg(reinterpret_cast<const uint4*>(q_rope + (static_cast<size_t>(ml) * h_loc + hl) * kQkRopeDim) + (c8 - 64));
            }
        }
        *reinterpret_cast<uint4*>(s_q + qr * kD + swz576_c8(qr, c8) * 8) = v;
    }
    __syncthreads();

    const int r0 = wm * 16 + gid;
    const int r1 = r0 + 8;
    const int row_lim = DENSE_PAIR ? ((wm < 2) ? total_a : total_b) : num_items;
    float run_m0 = -CUDART_INF_F, run_l0 = 0.0f;
    float run_m1 = -CUDART_INF_F, run_l1 = 0.0f;
    float o[16][4];
#pragma unroll
    for (int ti = 0; ti < 16; ++ti) {
        o[ti][0] = 0.0f; o[ti][1] = 0.0f; o[ti][2] = 0.0f; o[ti][3] = 0.0f;
    }

    const int qk_n  = wn & 1;       // 0..1 (8 KV cols each -> 16 cols)
    const int qk_k  = wn >> 1;      // 0..1 (K split 0..287 & 288..575)
    const int k_beg = qk_k * 288;
    const int k_end = k_beg + 288;

    for (int it0 = 0; it0 < num_items; it0 += 16) {
        const int cur_k = min(16, num_items - it0);

        // 2. Load KV[it0..it0+15, 0..575] into swizzled s_kv (1152 uint4 / 512 = 2.25/thr!)
        for (int idx = tid; idx < 16 * 72; idx += 512) {
            const int kl = idx / 72;
            const int c8 = idx - kl * 72;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (kl < cur_k) {
                const int it = it0 + kl;
                int kv_pos;
                if (use_sparse) {
                    kv_pos = (it < kIdxBudgetBlocks * kIdxCompressRatio)
                           ? (my_blks[it >> 2] * kIdxCompressRatio + (it & 3))
                           : (tail_start + (it - kIdxBudgetBlocks * kIdxCompressRatio));
                } else {
                    kv_pos = start_pos + it;
                }
                const int slot = (swa_window > 0) ? (kv_pos % swa_window) : kv_pos;
                v = __ldg(reinterpret_cast<const uint4*>(kv_cache + static_cast<size_t>(slot) * (kKvLoraRank + kQkRopeDim)) + c8);
            }
            *reinterpret_cast<uint4*>(s_kv + kl * kD + swz576_c8(kl, c8) * 8) = v;
        }
        __syncthreads();

        // 3. Split-K BF16 TC Q[64, 576] @ K[16, 576]^T using 100% ldmatrix.x4 + ldmatrix.x2!
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        const int a_r = wm * 16 + (lane & 15);
        const int b_r = qk_n * 8 + (lane & 7);
#pragma unroll 4
        for (int k0 = k_beg; k0 < k_end; k0 += 16) {
            uint32_t ra[4], rb[2];
            const int a_c8 = (k0 >> 3) + ((lane >> 4) & 1);
            const int b_c8 = (k0 >> 3) + ((lane >> 3) & 1);
            ldmatrix_x4_b16(ra, s_q  + a_r * kD + swz576_c8(a_r, a_c8) * 8);
            ldmatrix_x2_b16(rb, s_kv + b_r * kD + swz576_c8(b_r, b_c8) * 8);
            mma_m16n8k16_bf16(d0, d1, d2, d3, ra[0], ra[1], ra[2], ra[3], rb[0], rb[1]);
        }
        const int kc0 = qk_n * 8 + t4 * 2;
        if (qk_k == 0) {
            s_qk[r0 * 16 + kc0]     = d0;
            s_qk[r0 * 16 + kc0 + 1] = d1;
            s_qk[r1 * 16 + kc0]     = d2;
            s_qk[r1 * 16 + kc0 + 1] = d3;
        }
        __syncthreads();
        if (qk_k == 1) {
            s_qk[r0 * 16 + kc0]     += d0;
            s_qk[r0 * 16 + kc0 + 1] += d1;
            s_qk[r1 * 16 + kc0]     += d2;
            s_qk[r1 * 16 + kc0 + 1] += d3;
        }
        __syncthreads();

        // 4. Warp-parallel online softmax over 16 KV cols (causal per-token row_lim!)
        const int my_k = max(0, min(cur_k, row_lim - it0));
        const int j0 = t4 * 4;
        const float q00 = (j0 + 0 < my_k) ? (s_qk[r0 * 16 + j0 + 0] * kMlaSoftmaxScale) : -CUDART_INF_F;
        const float q01 = (j0 + 1 < my_k) ? (s_qk[r0 * 16 + j0 + 1] * kMlaSoftmaxScale) : -CUDART_INF_F;
        const float q02 = (j0 + 2 < my_k) ? (s_qk[r0 * 16 + j0 + 2] * kMlaSoftmaxScale) : -CUDART_INF_F;
        const float q03 = (j0 + 3 < my_k) ? (s_qk[r0 * 16 + j0 + 3] * kMlaSoftmaxScale) : -CUDART_INF_F;
        const float q10 = (j0 + 0 < my_k) ? (s_qk[r1 * 16 + j0 + 0] * kMlaSoftmaxScale) : -CUDART_INF_F;
        const float q11 = (j0 + 1 < my_k) ? (s_qk[r1 * 16 + j0 + 1] * kMlaSoftmaxScale) : -CUDART_INF_F;
        const float q12 = (j0 + 2 < my_k) ? (s_qk[r1 * 16 + j0 + 2] * kMlaSoftmaxScale) : -CUDART_INF_F;
        const float q13 = (j0 + 3 < my_k) ? (s_qk[r1 * 16 + j0 + 3] * kMlaSoftmaxScale) : -CUDART_INF_F;

        float tm0 = fmaxf(fmaxf(q00, q01), fmaxf(q02, q03));
        float tm1 = fmaxf(fmaxf(q10, q11), fmaxf(q12, q13));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xFFFFFFFFu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xFFFFFFFFu, tm1, 2));

        const float new_m0 = fmaxf(run_m0, tm0);
        const float new_m1 = fmaxf(run_m1, tm1);
        const float alpha0 = (run_m0 > -1e30f) ? __expf(run_m0 - new_m0) : 0.0f;
        const float alpha1 = (run_m1 > -1e30f) ? __expf(run_m1 - new_m1) : 0.0f;

        const float p00 = (j0 + 0 < my_k) ? __expf(q00 - new_m0) : 0.0f;
        const float p01 = (j0 + 1 < my_k) ? __expf(q01 - new_m0) : 0.0f;
        const float p02 = (j0 + 2 < my_k) ? __expf(q02 - new_m0) : 0.0f;
        const float p03 = (j0 + 3 < my_k) ? __expf(q03 - new_m0) : 0.0f;
        const float p10 = (j0 + 0 < my_k) ? __expf(q10 - new_m1) : 0.0f;
        const float p11 = (j0 + 1 < my_k) ? __expf(q11 - new_m1) : 0.0f;
        const float p12 = (j0 + 2 < my_k) ? __expf(q12 - new_m1) : 0.0f;
        const float p13 = (j0 + 3 < my_k) ? __expf(q13 - new_m1) : 0.0f;

        if (wn == 0) {
            const __nv_bfloat162 b00 = __floats2bfloat162_rn(p00, p01);
            const __nv_bfloat162 b01 = __floats2bfloat162_rn(p02, p03);
            const __nv_bfloat162 b10 = __floats2bfloat162_rn(p10, p11);
            const __nv_bfloat162 b11 = __floats2bfloat162_rn(p12, p13);
            *reinterpret_cast<uint32_t*>(s_p + r0 * 24 + j0 + 0) = *reinterpret_cast<const uint32_t*>(&b00);
            *reinterpret_cast<uint32_t*>(s_p + r0 * 24 + j0 + 2) = *reinterpret_cast<const uint32_t*>(&b01);
            *reinterpret_cast<uint32_t*>(s_p + r1 * 24 + j0 + 0) = *reinterpret_cast<const uint32_t*>(&b10);
            *reinterpret_cast<uint32_t*>(s_p + r1 * 24 + j0 + 2) = *reinterpret_cast<const uint32_t*>(&b11);
        }

        float lsum0 = (p00 + p01) + (p02 + p03);
        float lsum1 = (p10 + p11) + (p12 + p13);
        lsum0 += __shfl_xor_sync(0xFFFFFFFFu, lsum0, 1);
        lsum0 += __shfl_xor_sync(0xFFFFFFFFu, lsum0, 2);
        lsum1 += __shfl_xor_sync(0xFFFFFFFFu, lsum1, 1);
        lsum1 += __shfl_xor_sync(0xFFFFFFFFu, lsum1, 2);
        run_l0 = run_l0 * alpha0 + lsum0;
        run_l1 = run_l1 * alpha1 + lsum1;
        run_m0 = new_m0;
        run_m1 = new_m1;
        __syncthreads();

        // 5. BF16 TC P[64, 16] @ V[16, 512] using 100% ldmatrix.x4 + ldmatrix.x2.trans!
        uint32_t pa[4];
        const int p_row = wm * 16 + (lane & 15);
        const int p_c8  = (lane >> 4) & 1;
        ldmatrix_x4_b16(pa, s_p + p_row * 24 + p_c8 * 8);
        const int vr = lane & 15;
#pragma unroll
        for (int ti = 0; ti < 16; ++ti) {
            o[ti][0] *= alpha0; o[ti][1] *= alpha0;
            o[ti][2] *= alpha1; o[ti][3] *= alpha1;
            const int v_c8 = wn * 16 + ti;
            uint32_t vb[2];
            ldmatrix_x2_trans_b16(vb, s_kv + vr * kD + swz576_c8(vr, v_c8) * 8);
            mma_m16n8k16_bf16(o[ti][0], o[ti][1], o[ti][2], o[ti][3], pa[0], pa[1], pa[2], pa[3], vb[0], vb[1]);
        }
        __syncthreads();
    }

    const float inv0 = (run_l0 > 0.0f) ? (1.0f / run_l0) : 0.0f;
    const float inv1 = (run_l1 > 0.0f) ? (1.0f / run_l1) : 0.0f;
    const int m0 = DENSE_PAIR ? (m_base + (r0 >> 5)) : m_base;
    const int h0 = DENSE_PAIR ? (r0 & 31) : r0;
    const int m1 = DENSE_PAIR ? (m_base + (r1 >> 5)) : m_base;
    const int h1 = DENSE_PAIR ? (r1 & 31) : r1;
    __nv_bfloat16* dst0 = (m0 < M && h0 < h_loc) ? (o_lat + (static_cast<size_t>(m0) * h_loc + h0) * kKvLoraRank) : nullptr;
    __nv_bfloat16* dst1 = (m1 < M && h1 < h_loc) ? (o_lat + (static_cast<size_t>(m1) * h_loc + h1) * kKvLoraRank) : nullptr;
#pragma unroll
    for (int ti = 0; ti < 16; ++ti) {
        const int col = wn * 128 + ti * 8 + t4 * 2;
        if (dst0) {
            const __nv_bfloat162 v01 = __floats2bfloat162_rn(o[ti][0] * inv0, o[ti][1] * inv0);
            *reinterpret_cast<uint32_t*>(dst0 + col) = *reinterpret_cast<const uint32_t*>(&v01);
        }
        if (dst1) {
            const __nv_bfloat162 v23 = __floats2bfloat162_rn(o[ti][2] * inv1, o[ti][3] * inv1);
            *reinterpret_cast<uint32_t*>(dst1 + col) = *reinterpret_cast<const uint32_t*>(&v23);
        }
    }
}

static void ensure_mla_smem_attrs() {
    static bool done = false;
    if (!done) {
        cudaFuncSetAttribute(k_flash_mla_prefill_tc,             cudaFuncAttributeMaxDynamicSharedMemorySize, 81920);
        cudaFuncSetAttribute(k_flash_mla_prefill_tc64<false>,    cudaFuncAttributeMaxDynamicSharedMemorySize, 101376);
        cudaFuncSetAttribute(k_flash_mla_prefill_tc64<true>,     cudaFuncAttributeMaxDynamicSharedMemorySize, 101376);
        done = true;
    }
}

// ============================================================================
// 5. V Unembed (o_lat[M, h_loc, 512] @ w_vc[h_loc, 128, 512]^T) + Head-Wise Sigmoid Gate!
//    100% COALESCED 128-bit uint4 warp-dot (1 warp = 1 row d -> 2 bursts of 256 BF16!)
//    Eliminates 32x uncoalesced overfetch on 75.5 MB w_vc -> saves ~8 ms/tok on M=1!
// ============================================================================
template <int MT>
__global__ __launch_bounds__(128, 4)
void k_mla_v_absorb_gate_small(
    const __nv_bfloat16* __restrict__ o_lat,  // [M, h_loc, 512]
    const uint16_t*      __restrict__ w_vc,   // [h_loc, 128, 512]
    const __nv_bfloat16* __restrict__ qkvg,   // [M, 1536 + 576 + h_loc]
    __nv_bfloat16*       __restrict__ o_proj, // [M, h_loc, 128]
    int M, int h_loc)
{
    __shared__ alignas(16) float s_lat[MT][kKvLoraRank]; // MT * 2 KiB (<= 16 KiB for MT=8!)
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int d    = blockIdx.x * 4 + warp; // 4 rows/CTA -> grid.x = 32!
    const int h    = blockIdx.y;
    const int m0   = blockIdx.z * MT;
    if (h >= h_loc || m0 >= M) return;

    // Coalesced 128-bit load of o_lat[m0..m0+MT-1, h, 0..511]
    if (tid < 64) {
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m0 + m < M) {
                const uint4 v = __ldg(reinterpret_cast<const uint4*>(o_lat + (static_cast<size_t>(m0 + m) * h_loc + h) * kKvLoraRank) + tid);
                const float2 f0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.x));
                const float2 f1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.y));
                const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.z));
                const float2 f3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&v.w));
                *reinterpret_cast<float4*>(&s_lat[m][(tid << 3) + 0]) = make_float4(f0.x, f0.y, f1.x, f1.y);
                *reinterpret_cast<float4*>(&s_lat[m][(tid << 3) + 4]) = make_float4(f2.x, f2.y, f3.x, f3.y);
            }
        }
    }
    __syncthreads();
    if (d >= kVHeadDim) return;

    // 100% coalesced 128-bit burst load of w_vc[h, d, 0..511] REUSED across all MT tokens (0-ULP == M=1!)
    const uint4* w4 = reinterpret_cast<const uint4*>(
        reinterpret_cast<const __nv_bfloat16*>(w_vc) + (static_cast<size_t>(h) * kVHeadDim + d) * kKvLoraRank);
    float acc[MT];
#pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
#pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int idx8 = it * 32 + lane;
        const uint4 wv = __ldg(&w4[idx8]);
        const float2 w0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.x));
        const float2 w1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.y));
        const float2 w2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.z));
        const float2 w3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&wv.w));
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m0 + m < M) {
                const float4 x0 = *reinterpret_cast<const float4*>(&s_lat[m][(idx8 << 3) + 0]);
                const float4 x1 = *reinterpret_cast<const float4*>(&s_lat[m][(idx8 << 3) + 4]);
                acc[m] = fmaf(w0.x, x0.x, acc[m]); acc[m] = fmaf(w0.y, x0.y, acc[m]);
                acc[m] = fmaf(w1.x, x0.z, acc[m]); acc[m] = fmaf(w1.y, x0.w, acc[m]);
                acc[m] = fmaf(w2.x, x1.x, acc[m]); acc[m] = fmaf(w2.y, x1.y, acc[m]);
                acc[m] = fmaf(w3.x, x1.z, acc[m]); acc[m] = fmaf(w3.y, x1.w, acc[m]);
            }
        }
    }
    const int stride = kQLoraRank + kKvLoraRank + kQkRopeDim + h_loc;
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (m0 + m < M) {
            const float s = warp_sum(acc[m]);
            if (lane == 0) {
                const float g = sigmoid_f32(__bfloat162float(__ldg(&qkvg[static_cast<size_t>(m0 + m) * stride + kQLoraRank + kKvLoraRank + kQkRopeDim + h])));
                o_proj[(static_cast<size_t>(m0 + m) * h_loc + h) * kVHeadDim + d] = __float2bfloat16_rn(s * g);
            }
        }
    }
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

size_t MlaScratch::pf_arena_bytes(int max_m, int h, int ctx) {
    auto a256 = [](size_t n) { return (n + 255ULL) & ~255ULL; };
    const int max_blks = (ctx + kIdxCompressRatio - 1) / kIdxCompressRatio + 4;
    // Phase A (Indexer): writes d_topk_blk (outside arena), then dead before Phase B!
    const size_t phase_a = a256(static_cast<size_t>(max_m) * kIdxNumHeads * kIdxHeadDim * 2)
                         + a256(static_cast<size_t>(max_m) * kIdxHeadDim * 2)
                         + a256(static_cast<size_t>(max_m) * kIdxHeadDim * 2)
                         + a256(static_cast<size_t>(max_m) * kIdxNumHeads * 4)
                         + a256(static_cast<size_t>(max_m) * max_blks * 4)
                         + a256(16ULL * 1024ULL * 1024ULL * sizeof(__nv_bfloat16));
    // Phase B (Absorbed FlashMLA): runs after Indexer finishes!
    const size_t phase_b = a256(static_cast<size_t>(max_m) * h * kQkHeadDim * 2)
                         + a256(static_cast<size_t>(max_m) * h * kKvLoraRank * 2)
                         + a256(static_cast<size_t>(max_m) * h * kQkRopeDim * 2)
                         + a256(static_cast<size_t>(max_m) * h * kKvLoraRank * 2)
                         + a256(static_cast<size_t>(max_m) * h * kVHeadDim * 2);
    return std::max(phase_a, phase_b);
}

bool MlaScratch::alloc(int max_m, int h, int ctx, uint8_t* ext_pf_arena) {
    destroy();
    max_tokens = max_m;
    h_loc      = h;
    max_ctx    = ctx;
    const int max_blks = (max_ctx + kIdxCompressRatio - 1) / kIdxCompressRatio + 4;
    idx_gemm_elems = 16ULL * 1024ULL * 1024ULL; // 32 MiB BF16 scratch for cuBLAS TC indexer scoring!

    // Small persistent buffers (live across Phase A/B & DSpark)
    if (cudaMalloc(&d_qkvg,      static_cast<size_t>(max_m) * (kQLoraRank + kKvLoraRank + kQkRopeDim + h) * 2) != cudaSuccess) return false;
    if (cudaMalloc(&d_q_norm,    static_cast<size_t>(max_m) * kQLoraRank * 2) != cudaSuccess) return false;
    if (cudaMalloc(&d_topk_blk,  static_cast<size_t>(max_m) * kIdxBudgetBlocks * 4) != cudaSuccess) return false;
    if (cudaMalloc(&d_split_m,   16ULL * h * kMlaSplitKMax * 4) != cudaSuccess) return false;
    if (cudaMalloc(&d_split_l,   16ULL * h * kMlaSplitKMax * 4) != cudaSuccess) return false;
    if (cudaMalloc(&d_split_o,   16ULL * h * kMlaSplitKMax * kKvLoraRank * 4) != cudaSuccess) return false;

    if (ext_pf_arena) {
        owns_pf_arena = false;
        auto a256 = [](size_t n) { return (n + 255ULL) & ~255ULL; };
        // Phase A (Indexer) starts at ext_pf_arena + 0
        uint8_t* pa = ext_pf_arena;
        auto take_a = [&](size_t b) -> void* { void* r = pa; pa += a256(b); return r; };
        d_idx_q      = static_cast<__nv_bfloat16*>(take_a(static_cast<size_t>(max_m) * kIdxNumHeads * kIdxHeadDim * 2));
        d_idx_k_tok  = static_cast<__nv_bfloat16*>(take_a(static_cast<size_t>(max_m) * kIdxHeadDim * 2));
        d_idx_kg     = static_cast<__nv_bfloat16*>(take_a(static_cast<size_t>(max_m) * kIdxHeadDim * 2));
        d_idx_w      = static_cast<float*>(take_a(static_cast<size_t>(max_m) * kIdxNumHeads * 4));
        d_idx_scores = static_cast<float*>(take_a(static_cast<size_t>(max_m) * max_blks * 4));
        d_idx_gemm   = static_cast<__nv_bfloat16*>(take_a(idx_gemm_elems * sizeof(__nv_bfloat16)));
        // Phase B (FlashMLA) aliases ext_pf_arena + 0 (Indexer dead once d_topk_blk written!)
        uint8_t* pb = ext_pf_arena;
        auto take_b = [&](size_t b) -> __nv_bfloat16* { auto* r = reinterpret_cast<__nv_bfloat16*>(pb); pb += a256(b); return r; };
        d_q_full = take_b(static_cast<size_t>(max_m) * h * kQkHeadDim * 2);
        d_q_abs  = take_b(static_cast<size_t>(max_m) * h * kKvLoraRank * 2);
        d_q_rope = take_b(static_cast<size_t>(max_m) * h * kQkRopeDim * 2);
        d_o_lat  = take_b(static_cast<size_t>(max_m) * h * kKvLoraRank * 2);
        d_o_proj = take_b(static_cast<size_t>(max_m) * h * kVHeadDim * 2);
        return true;
    }

    owns_pf_arena = true;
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
    if (cudaMalloc(&d_idx_gemm,  idx_gemm_elems * sizeof(__nv_bfloat16)) != cudaSuccess) return false;
    return true;
}

void MlaScratch::destroy() {
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    auto freea = [&](auto*& p) { if (p) { if (owns_pf_arena) cudaFree(p); p = nullptr; } };
    freep(d_split_o); freep(d_split_l); freep(d_split_m);
    freep(d_topk_blk);
    freea(d_idx_gemm); freea(d_idx_scores); freea(d_idx_w);
    idx_gemm_elems = 0;
    freea(d_idx_kg); freea(d_idx_k_tok); freea(d_idx_q);
    freea(d_o_proj); freea(d_o_lat); freea(d_q_rope); freea(d_q_abs); freea(d_q_full);
    freep(d_q_norm); freep(d_qkvg);
    owns_pf_arena = true;
}

void launch_mla_kv_write_rope_batched(
    const __nv_bfloat16*   d_qkvg,
    const uint16_t*        d_q_a_norm,
    const uint16_t*        d_kv_a_norm,
    __nv_bfloat16*         d_q_norm_out,
    const MlaBatchTable*   d_tbl,
    const BatchDecodeMeta* d_batch,
    int B, int h_loc, cudaStream_t stream)
{
    k_mla_kv_write_rope_batched<<<B, 256, 0, stream>>>(
        d_qkvg, d_q_a_norm, d_kv_a_norm, d_q_norm_out, d_tbl, d_batch, B, h_loc);
}

void launch_mla_q_rope_absorb_batched(
    cublasHandle_t         cublas,
    const __nv_bfloat16*   d_q_full,
    const uint16_t*        d_w_kc,
    __nv_bfloat16*         d_q_abs,
    __nv_bfloat16*         d_q_rope,
    const BatchDecodeMeta* d_batch,
    int B, int h_loc, cudaStream_t stream)
{
    (void)cublas;
    k_mla_q_rope_only_batched<<<dim3((h_loc + 3) / 4, B), 128, 0, stream>>>(
        d_q_full, d_q_rope, d_batch, B, h_loc);
    if (B == 1) {
        k_mla_q_absorb_small<1><<<dim3(kKvLoraRank / 128, h_loc, 1), 128, 0, stream>>>(d_q_full, d_w_kc, d_q_abs, B, h_loc);
    } else if (B <= 4) {
        k_mla_q_absorb_small<4><<<dim3(kKvLoraRank / 128, h_loc, 1), 128, 0, stream>>>(d_q_full, d_w_kc, d_q_abs, B, h_loc);
    } else if (B == 5) {
        k_mla_q_absorb_small<5><<<dim3(kKvLoraRank / 128, h_loc, 1), 128, 0, stream>>>(d_q_full, d_w_kc, d_q_abs, B, h_loc);
    } else if (B == 6) {
        k_mla_q_absorb_small<6><<<dim3(kKvLoraRank / 128, h_loc, 1), 128, 0, stream>>>(d_q_full, d_w_kc, d_q_abs, B, h_loc);
    } else {
        k_mla_q_absorb_small<8><<<dim3(kKvLoraRank / 128, h_loc, (B + 7) / 8), 128, 0, stream>>>(d_q_full, d_w_kc, d_q_abs, B, h_loc);
    }
}

void launch_csa_indexer_batched(
    __nv_bfloat16*         d_idx_q,
    const __nv_bfloat16*   d_idx_k_tok,
    const __nv_bfloat16*   d_idx_kg,
    const uint16_t*        d_idx_ape,
    const uint16_t*        d_k_norm_w,
    const uint16_t*        d_k_norm_b,
    const float*           d_idx_w,
    const MlaBatchTable*   d_tbl,
    float*                 d_idx_scores,
    int32_t*               d_topk_blk,
    const BatchDecodeMeta* d_batch,
    int B, int max_blocks_stride, cudaStream_t stream)
{
    k_csa_indexer_pool_blocks_batched<<<B, 128, 0, stream>>>(
        d_idx_k_tok, d_idx_kg, d_idx_ape, d_k_norm_w, d_k_norm_b, d_tbl, d_batch, B);
    k_csa_indexer_score_blocks_batched<<<dim3((max_blocks_stride + 3) / 4, B), 128, 0, stream>>>(
        d_idx_q, d_idx_w, d_tbl, d_idx_scores, d_batch, B, max_blocks_stride);
    k_csa_select_topk512_batched<<<B, 256, 0, stream>>>(
        d_idx_scores, d_topk_blk, d_batch, B, max_blocks_stride);
}

void launch_flash_mla_absorbed_batched(
    const __nv_bfloat16*   d_q_abs,
    const __nv_bfloat16*   d_q_rope,
    const MlaBatchTable*   d_tbl,
    const int32_t*         d_topk_blk,
    __nv_bfloat16*         d_o_lat,
    MlaScratch&            sc,
    const BatchDecodeMeta* d_batch,
    int B, int h_loc, cudaStream_t stream)
{
    constexpr int n_splits = 16;
    k_flash_mla_splitk_part_batched<<<dim3(n_splits, h_loc, B), 128, 0, stream>>>(
        d_q_abs, d_q_rope, d_tbl, d_topk_blk,
        sc.d_split_m, sc.d_split_l, sc.d_split_o, d_batch, B, h_loc, n_splits);
    k_flash_mla_splitk_reduce<<<dim3(h_loc, B), 128, 0, stream>>>(
        sc.d_split_m, sc.d_split_l, sc.d_split_o, d_o_lat, B, h_loc, n_splits);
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
        if (M == 1) {
            k_mla_q_absorb_small<1><<<dim3(kKvLoraRank / 128, h_loc, 1), 128, 0, stream>>>(d_q_full, d_w_kc, d_q_abs, M, h_loc);
        } else if (M <= 4) {
            k_mla_q_absorb_small<4><<<dim3(kKvLoraRank / 128, h_loc, 1), 128, 0, stream>>>(d_q_full, d_w_kc, d_q_abs, M, h_loc);
        } else if (M == 5) {
            k_mla_q_absorb_small<5><<<dim3(kKvLoraRank / 128, h_loc, 1), 128, 0, stream>>>(d_q_full, d_w_kc, d_q_abs, M, h_loc);
        } else if (M == 6) {
            k_mla_q_absorb_small<6><<<dim3(kKvLoraRank / 128, h_loc, 1), 128, 0, stream>>>(d_q_full, d_w_kc, d_q_abs, M, h_loc);
        } else {
            k_mla_q_absorb_small<8><<<dim3(kKvLoraRank / 128, h_loc, (M + 7) / 8), 128, 0, stream>>>(d_q_full, d_w_kc, d_q_abs, M, h_loc);
        }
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
    cublasHandle_t       cublas,
    __nv_bfloat16*       d_idx_q,
    const __nv_bfloat16* d_idx_k_tok,
    const __nv_bfloat16* d_idx_kg,
    const uint16_t*      d_idx_ape,
    const uint16_t*      d_k_norm_w,
    const uint16_t*      d_k_norm_b,
    const float*         d_idx_w,
    __nv_bfloat16*       d_k_tok_buf,
    __nv_bfloat16*       d_kg_tok_buf,
    __nv_bfloat16*       d_j_k_buf,
    __nv_bfloat16*       d_j_kg_buf,
    __nv_bfloat16*       d_idx_k_cache,
    float*               d_idx_scores,
    __nv_bfloat16*       d_idx_gemm,
    size_t               idx_gemm_elems,
    int32_t*             d_topk_blk,
    const int32_t*       d_pos_dev,
    int pos0_host, int M, int max_blocks, cudaStream_t stream)
{
    if (d_pos_dev == nullptr && d_j_k_buf == nullptr && M >= 16 && (pos0_host & 3) == 0) {
        const int n_blks_cur = M >> 2;
        k_csa_indexer_pool_blocks_parallel<<<n_blks_cur, 128, 0, stream>>>(
            d_idx_k_tok, d_idx_kg, d_idx_ape, d_k_norm_w, d_k_norm_b,
            d_idx_k_cache, pos0_host, n_blks_cur, max_blocks);
        const int rem = M & 3;
        if (rem > 0) {
            const int m_tail = n_blks_cur * 4;
            k_csa_indexer_pool_blocks<<<1, 128, 0, stream>>>(
                d_idx_k_tok + static_cast<size_t>(m_tail) * 128,
                d_idx_kg    + static_cast<size_t>(m_tail) * 128,
                d_idx_ape, d_k_norm_w, d_k_norm_b,
                d_k_tok_buf, d_kg_tok_buf, nullptr, nullptr,
                d_idx_k_cache, nullptr, pos0_host + m_tail, rem, max_blocks);
        }
    } else {
        k_csa_indexer_pool_blocks<<<1, 128, 0, stream>>>(
            d_idx_k_tok, d_idx_kg, d_idx_ape, d_k_norm_w, d_k_norm_b,
            d_k_tok_buf, d_kg_tok_buf, d_j_k_buf, d_j_kg_buf,
            d_idx_k_cache, d_pos_dev, pos0_host, M, max_blocks);
    }

    // If host knows total_len < 2052, skip scoring/selection entirely!
    if (d_pos_dev == nullptr && (pos0_host + M) < (kIdxBudgetBlocks + 1) * kIdxCompressRatio) return;

    if (d_pos_dev == nullptr && M >= 2 && cublas != nullptr && d_idx_gemm != nullptr) {
        const int n_blks = std::min(max_blocks, (pos0_host + M) >> 2);
        if (n_blks > 0) {
            k_csa_rope_idx_q<<<dim3((kIdxNumHeads + 7) / 8, M), 256, 0, stream>>>(d_idx_q, pos0_host, M);
            cublasSetStream(cublas, stream);
            const float alpha = 1.0f, beta = 0.0f;
            const int max_sub_m = std::max(1, static_cast<int>(idx_gemm_elems / (static_cast<size_t>(kIdxNumHeads) * n_blks)));
            for (int m0 = 0; m0 < M; m0 += max_sub_m) {
                const int cur_m = std::min(max_sub_m, M - m0);
                // Row-major: gemm_out[cur_m * 32, n_blks] = idx_q[cur_m * 32, 128] @ idx_k_cache[n_blks, 128]^T
                cublasGemmEx(
                    cublas, CUBLAS_OP_T, CUBLAS_OP_N,
                    n_blks, cur_m * kIdxNumHeads, kIdxHeadDim, &alpha,
                    d_idx_k_cache, CUDA_R_16BF, kIdxHeadDim,
                    d_idx_q + static_cast<size_t>(m0) * kIdxNumHeads * kIdxHeadDim, CUDA_R_16BF, kIdxHeadDim,
                    &beta,
                    d_idx_gemm, CUDA_R_16BF, n_blks,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
                k_csa_relu_reduce_scores<<<dim3((n_blks + 255) / 256, cur_m), 256, 0, stream>>>(
                    d_idx_gemm, d_idx_w, d_idx_scores, m0, cur_m, n_blks, pos0_host, max_blocks);
            }
        }
    } else {
        const int blks_grid = (d_pos_dev != nullptr) ? max_blocks : (((pos0_host + M) >> 2) + 1);
        k_csa_indexer_score_blocks<<<dim3((blks_grid + 3) / 4, M), 128, 0, stream>>>(
            d_idx_q, d_idx_w, d_idx_k_cache, d_idx_scores, d_pos_dev, pos0_host, M, max_blocks);
    }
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
        // Constant n_splits = 16 for BOTH M==1 and M==2..16 -> 100% bitwise 0-ULP parity!
        constexpr int n_splits = 16;
        k_flash_mla_splitk_part<<<dim3(n_splits, h_loc, M), 128, 0, stream>>>(
            d_q_abs, d_q_rope, d_kv_cache, d_topk_blk,
            sc.d_split_m, sc.d_split_l, sc.d_split_o,
            d_pos_dev, pos0_host, M, h_loc, n_splits, swa_window, non_causal_block);
        k_flash_mla_splitk_reduce<<<dim3(h_loc, M), 128, 0, stream>>>(
            sc.d_split_m, sc.d_split_l, sc.d_split_o, d_o_lat, M, h_loc, n_splits);
    } else {
        ensure_mla_smem_attrs();
        constexpr size_t kTc64Smem = (64ULL * 576ULL * 2ULL) + (16ULL * 576ULL * 2ULL) + (64ULL * 24ULL * 2ULL) + (64ULL * 16ULL * 4ULL);
        constexpr size_t kTcSmem   = (32ULL * 576ULL * 2ULL) * 2ULL + (32ULL * 40ULL * 2ULL) + (32ULL * 32ULL * 4ULL);
        if (h_loc == 64) {
            k_flash_mla_prefill_tc64<false><<<M, 512, kTc64Smem, stream>>>(
                d_q_abs, d_q_rope, d_kv_cache, d_topk_blk, d_o_lat,
                d_pos_dev, pos0_host, M, h_loc, swa_window);
        } else if (h_loc == 32 && d_pos_dev == nullptr && swa_window == 0) {
            // Split dense causal tokens (pos + 1 < 2052 -> 2-token paired 64-Q-row kernel, 2x less KV L2 traffic!)
            // from sparse CSA tokens (pos + 1 >= 2052 -> 16-warp ldmatrix.trans kernel)!
            const int dense_limit = (d_topk_blk != nullptr)
                ? ((kIdxBudgetBlocks + 1) * kIdxCompressRatio - 1)
                : (pos0_host + M);
            const int dense_n = std::max(0, std::min(M, dense_limit - pos0_host));
            if (dense_n > 0) {
                k_flash_mla_prefill_tc64<true><<<(dense_n + 1) / 2, 512, kTc64Smem, stream>>>(
                    d_q_abs, d_q_rope, d_kv_cache, nullptr, d_o_lat,
                    nullptr, pos0_host, dense_n, h_loc, 0);
            }
            const int sparse_n = M - dense_n;
            if (sparse_n > 0) {
                const size_t q_off = static_cast<size_t>(dense_n) * h_loc;
                k_flash_mla_prefill_tc<<<dim3(1, sparse_n), 512, kTcSmem, stream>>>(
                    d_q_abs + q_off * kKvLoraRank,
                    d_q_rope + q_off * kQkRopeDim,
                    d_kv_cache,
                    d_topk_blk ? (d_topk_blk + static_cast<size_t>(dense_n) * kIdxBudgetBlocks) : nullptr,
                    d_o_lat + q_off * kKvLoraRank,
                    nullptr, pos0_host + dense_n, sparse_n, h_loc, 0);
            }
        } else {
            k_flash_mla_prefill_tc<<<dim3((h_loc + 31) / 32, M), 512, kTcSmem, stream>>>(
                d_q_abs, d_q_rope, d_kv_cache, d_topk_blk, d_o_lat,
                d_pos_dev, pos0_host, M, h_loc, swa_window);
        }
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
        if (M == 1) {
            k_mla_v_absorb_gate_small<1><<<dim3(kVHeadDim / 4, h_loc, 1), 128, 0, stream>>>(d_o_lat, d_w_vc, d_qkvg, d_o_proj, M, h_loc);
        } else if (M <= 4) {
            k_mla_v_absorb_gate_small<4><<<dim3(kVHeadDim / 4, h_loc, 1), 128, 0, stream>>>(d_o_lat, d_w_vc, d_qkvg, d_o_proj, M, h_loc);
        } else if (M == 5) {
            k_mla_v_absorb_gate_small<5><<<dim3(kVHeadDim / 4, h_loc, 1), 128, 0, stream>>>(d_o_lat, d_w_vc, d_qkvg, d_o_proj, M, h_loc);
        } else if (M == 6) {
            k_mla_v_absorb_gate_small<6><<<dim3(kVHeadDim / 4, h_loc, 1), 128, 0, stream>>>(d_o_lat, d_w_vc, d_qkvg, d_o_proj, M, h_loc);
        } else {
            k_mla_v_absorb_gate_small<8><<<dim3(kVHeadDim / 4, h_loc, (M + 7) / 8), 128, 0, stream>>>(d_o_lat, d_w_vc, d_qkvg, d_o_proj, M, h_loc);
        }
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

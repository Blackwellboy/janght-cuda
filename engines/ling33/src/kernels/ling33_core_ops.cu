// ============================================================================
// ling33_core_ops.cu — Core Blackwell sm_121a Ops for Ling-3.3-flash + DSpark
//   - Token Embedding lookup
//   - RMSNorm & Fused Residual-Add + RMSNorm
//   - Exact BailingMoeV3MLP Clamped SwiGLU (min(silu(g), lim) * clamp(u, -lim, lim))
//   - Exact FP32 BailingMoeV3Gate Group-Limited Top-K Router (512E 8G/4G top-8 & DSpark 128E top-4)
//   - Argmax over sharded vocab logits
//   - DSpark Target Tap Fusion (concat [h55, h63, h71] -> target_proj -> target_norm),
//     VanillaMarkov residual add, & DSparkConfidenceHead
// ============================================================================

#define LING33_WITH_CUDA 1
#include "ling33_kernels.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math_constants.h>

#include <algorithm>
#include <cstdint>

namespace ling33::kernels {
namespace {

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

// Exact BailingMoeV3MLP Clamped SwiGLU:
//   g = silu(gate) FIRST, THEN min(g, limit) * clamp(up, -limit, limit) when limit > 0!
__device__ __forceinline__ float bailing_swiglu_f32(float gate, float up, float limit) {
    float s = gate / (1.0f + expf(-gate));
    if (limit > 0.0f) {
        if (s > limit) s = limit;
        if (up > limit) up = limit;
        if (up < -limit) up = -limit;
    }
    return s * up;
}

__global__ __launch_bounds__(256)
void k_embed_lookup(
    const uint16_t* __restrict__ embed,
    const int32_t*  __restrict__ tok_ids,
    __nv_bfloat16*  __restrict__ out,
    int M, int hidden)
{
    const int row = blockIdx.y;
    if (row >= M) return;
    int32_t tid = tok_ids[row];
    if (tid < 0 || tid >= kVocab) tid = 0;
    const int d8 = hidden >> 3;
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx < d8) {
        const uint4* src = reinterpret_cast<const uint4*>(embed) + static_cast<size_t>(tid) * d8;
        uint4*       dst = reinterpret_cast<uint4*>(out) + static_cast<size_t>(row) * d8;
        dst[idx] = src[idx];
    }
}

__global__ __launch_bounds__(256, 3)
void k_rmsnorm(
    const __nv_bfloat16* __restrict__ in,
    const uint16_t*      __restrict__ w,
    __nv_bfloat16*       __restrict__ out,
    int M, int D, float eps)
{
    const int row = blockIdx.x;
    if (row >= M) return;
    const __nv_bfloat16* x = in + static_cast<size_t>(row) * D;
    const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(w);
    __nv_bfloat16* y = out + static_cast<size_t>(row) * D;

    float sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += 256) {
        const float v = __bfloat162float(x[d]);
        sq = fmaf(v, v, sq);
    }
    const float inv = rsqrtf(block_sum_256(sq) / static_cast<float>(D) + eps);
    for (int d = threadIdx.x; d < D; d += 256) {
        y[d] = __float2bfloat16_rn(__bfloat162float(x[d]) * inv * __bfloat162float(wp[d]));
    }
}

__global__ __launch_bounds__(256, 3)
void k_residual_add_rmsnorm(
    __nv_bfloat16*       __restrict__ residual,
    const __nv_bfloat16* __restrict__ delta,
    const __nv_bfloat16* __restrict__ extra,
    const uint16_t*      __restrict__ w,
    __nv_bfloat16*       __restrict__ out,
    int M, int D, float eps)
{
    const int row = blockIdx.x;
    if (row >= M) return;
    const size_t base = static_cast<size_t>(row) * D;
    __nv_bfloat16* r = residual + base;
    const __nv_bfloat16* dl = delta + base;
    const __nv_bfloat16* ex = extra ? (extra + base) : nullptr;
    const __nv_bfloat16* wp = reinterpret_cast<const __nv_bfloat16*>(w);
    __nv_bfloat16* y = out ? (out + base) : nullptr;

    float sq = 0.0f;
    for (int d = threadIdx.x; d < D; d += 256) {
        float v = __bfloat162float(r[d]) + __bfloat162float(dl[d]);
        if (ex) v += __bfloat162float(ex[d]);
        __nv_bfloat16 rb = __float2bfloat16_rn(v);
        r[d] = rb;
        if (y) {
            float rf = __bfloat162float(rb);
            sq = fmaf(rf, rf, sq);
        }
    }
    if (!y) return;
    const float inv = rsqrtf(block_sum_256(sq) / static_cast<float>(D) + eps);
    for (int d = threadIdx.x; d < D; d += 256) {
        y[d] = __float2bfloat16_rn(__bfloat162float(r[d]) * inv * __bfloat162float(wp[d]));
    }
}

__global__ __launch_bounds__(256)
void k_clamped_swiglu_split(
    const __nv_bfloat16* __restrict__ gu,  // [M, 2 * inter] non-interleaved [gate | up]
    __nv_bfloat16*       __restrict__ mid, // [M, inter]
    int M, int inter, float limit)
{
    const int row = blockIdx.y;
    const int j   = blockIdx.x * 256 + threadIdx.x;
    if (row >= M || j >= inter) return;
    const size_t src = static_cast<size_t>(row) * (2 * inter);
    const float g = __bfloat162float(gu[src + j]);
    const float u = __bfloat162float(gu[src + inter + j]);
    mid[static_cast<size_t>(row) * inter + j] = __float2bfloat16_rn(bailing_swiglu_f32(g, u, limit));
}

__global__ __launch_bounds__(256)
void k_add_inplace(__nv_bfloat16* __restrict__ dst, const __nv_bfloat16* __restrict__ src, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) {
        dst[i] = __float2bfloat16_rn(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
    }
}

// ============================================================================
// Exact FP32 BailingMoeV3Gate Router (1 CTA = 1 token, 256 threads = 8 warps)
//   Step 1: Exact FP32 logits[e] = dot(x, router_w[e]) -> sigmoid -> scores[e]
//   Step 2: sel[e] = scores[e] + bias[e]
//   Step 3: If n_groups > 1 (8G/4G/top-8): group_score = sum(top-2 sel in group)
//           -> pick topk_groups groups -> pick top_k experts across winning groups
//           Else (DSpark 128E top-4): pick top_k experts directly across all E!
//   Step 4: w[k] = (scores[id[k]] / (sum + 1e-20f)) * routed_scale
// ============================================================================
__global__ __launch_bounds__(256, 2)
void k_moe_router_f32(
    const __nv_bfloat16* __restrict__ x_in,
    const uint16_t*      __restrict__ w_in,
    const float*         __restrict__ bias,
    int32_t*             __restrict__ out_ids,
    float*               __restrict__ out_w,
    int M, int E, int top_k, int n_groups, int topk_groups, float routed_scale)
{
    const int m = blockIdx.x;
    if (m >= M) return;

    __shared__ alignas(16) float s_x[kHidden];     // 16 KiB
    __shared__ float s_scores[kNumRoutedExperts];  // 2 KiB
    __shared__ float s_sel[kNumRoutedExperts];     // 2 KiB
    __shared__ float   s_g_score[16];
    __shared__ int32_t s_chosen[16];
    __shared__ float   s_chosen_sc[16];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const __nv_bfloat16* xr = x_in + static_cast<size_t>(m) * kHidden;
    for (int i = tid; i < kHidden; i += 256) s_x[i] = __bfloat162float(xr[i]);
    __syncthreads();

    const __nv_bfloat16* w_bf = reinterpret_cast<const __nv_bfloat16*>(w_in);
    for (int e = warp; e < E; e += 8) {
        const uint4* wr = reinterpret_cast<const uint4*>(w_bf + static_cast<size_t>(e) * kHidden);
        float acc = 0.0f;
        for (int i = lane; i < (kHidden >> 3); i += 32) {
            const uint4 wv = wr[i];
            const __nv_bfloat162 b0 = *reinterpret_cast<const __nv_bfloat162*>(&wv.x);
            const __nv_bfloat162 b1 = *reinterpret_cast<const __nv_bfloat162*>(&wv.y);
            const __nv_bfloat162 b2 = *reinterpret_cast<const __nv_bfloat162*>(&wv.z);
            const __nv_bfloat162 b3 = *reinterpret_cast<const __nv_bfloat162*>(&wv.w);
            const float2 f0 = __bfloat1622float2(b0);
            const float2 f1 = __bfloat1622float2(b1);
            const float2 f2 = __bfloat1622float2(b2);
            const float2 f3 = __bfloat1622float2(b3);
            const int d0 = i << 3;
            const float4 x0 = *reinterpret_cast<const float4*>(s_x + d0);
            const float4 x1 = *reinterpret_cast<const float4*>(s_x + d0 + 4);
            acc = fmaf(f0.x, x0.x, acc); acc = fmaf(f0.y, x0.y, acc);
            acc = fmaf(f1.x, x0.z, acc); acc = fmaf(f1.y, x0.w, acc);
            acc = fmaf(f2.x, x1.x, acc); acc = fmaf(f2.y, x1.y, acc);
            acc = fmaf(f3.x, x1.z, acc); acc = fmaf(f3.y, x1.w, acc);
        }
        acc = warp_sum(acc);
        if (lane == 0) {
            const float sc = 1.0f / (1.0f + expf(-acc));
            s_scores[e] = sc;
            s_sel[e]    = sc + (bias ? bias[e] : 0.0f);
        }
    }
    __syncthreads();

    if (tid == 0) {
        uint32_t grp_mask = 0xFFFFFFFFu;
        if (n_groups > 1) {
            const int per_g = E / n_groups;
            for (int g = 0; g < n_groups; ++g) {
                float m1 = -1e30f, m2 = -1e30f;
                const int base = g * per_g;
                for (int i = 0; i < per_g; ++i) {
                    const float v = s_sel[base + i];
                    if (v > m1) { m2 = m1; m1 = v; }
                    else if (v > m2) { m2 = v; }
                }
                s_g_score[g] = m1 + m2;
            }
            grp_mask = 0u;
            for (int t = 0; t < topk_groups; ++t) {
                int best_g = -1;
                float best_v = -1e30f;
                for (int g = 0; g < n_groups; ++g) {
                    if ((grp_mask & (1u << g)) == 0u && s_g_score[g] > best_v) {
                        best_v = s_g_score[g];
                        best_g = g;
                    }
                }
                if (best_g >= 0) grp_mask |= (1u << best_g);
            }
        }

        const int per_g = (n_groups > 1) ? (E / n_groups) : E;
        float denom = 0.0f;

        for (int k = 0; k < top_k; ++k) {
            int best_e = 0;
            float best_v = -1e30f;
            for (int e = 0; e < E; ++e) {
                if (n_groups > 1 && ((grp_mask & (1u << (e / per_g))) == 0u)) continue;
                const float v = s_sel[e];
                if (v > best_v) { best_v = v; best_e = e; }
            }
            s_sel[best_e]  = -1e30f;
            s_chosen[k]    = best_e;
            s_chosen_sc[k] = s_scores[best_e];
            denom         += s_chosen_sc[k];
        }

        const float inv_d = routed_scale / (denom + 1e-20f);
        for (int k = 0; k < top_k; ++k) {
            out_ids[m * top_k + k] = s_chosen[k];
            out_w  [m * top_k + k] = s_chosen_sc[k] * inv_d;
        }
    }
}

__global__ __launch_bounds__(256)
void k_argmax_f32_local(
    const float* __restrict__ logits,
    float*       __restrict__ out_val,
    int32_t*     __restrict__ out_id,
    int M, int vocab_loc, int vocab_start)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const float* row = logits + static_cast<size_t>(m) * vocab_loc;
    float best_v = -CUDART_INF_F;
    int32_t best_i = 0;
    for (int i = threadIdx.x; i < vocab_loc; i += 256) {
        const float v = row[i];
        if (v > best_v || (v == best_v && i < best_i)) {
            best_v = v;
            best_i = i;
        }
    }
    __shared__ float s_v[8];
    __shared__ int32_t s_i[8];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
        const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }
    if (lane == 0) { s_v[wid] = best_v; s_i[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        best_v = (lane < 8) ? s_v[lane] : -CUDART_INF_F;
        best_i = (lane < 8) ? s_i[lane] : 0;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xFFFFFFFFu, best_v, off);
            const int32_t oi = __shfl_xor_sync(0xFFFFFFFFu, best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
        }
        if (lane == 0) {
            out_val[m] = best_v;
            out_id[m]  = best_i + vocab_start;
        }
    }
}

__global__ __launch_bounds__(256)
void k_concat3_hidden(
    const __nv_bfloat16* __restrict__ h0,
    const __nv_bfloat16* __restrict__ h1,
    const __nv_bfloat16* __restrict__ h2,
    __nv_bfloat16*       __restrict__ out,
    int M)
{
    const int m = blockIdx.y;
    const int i = blockIdx.x * 256 + threadIdx.x;
    const int d8 = kHidden >> 3;
    if (m >= M || i >= d8) return;
    uint4* dst = reinterpret_cast<uint4*>(out) + static_cast<size_t>(m) * (3 * d8);
    dst[i]          = reinterpret_cast<const uint4*>(h0)[static_cast<size_t>(m) * d8 + i];
    dst[d8 + i]     = reinterpret_cast<const uint4*>(h1)[static_cast<size_t>(m) * d8 + i];
    dst[2 * d8 + i] = reinterpret_cast<const uint4*>(h2)[static_cast<size_t>(m) * d8 + i];
}

__global__ __launch_bounds__(256, 4)
void k_dspark_markov_add(
    float*          __restrict__ logits,
    const int32_t*  __restrict__ prev_toks,
    const uint16_t* __restrict__ w1, // [157184, 256] BF16
    const uint16_t* __restrict__ w2, // [vocab_loc, 256] BF16
    int M, int vocab_loc)
{
    const int m = blockIdx.y;
    if (m >= M) return;
    __shared__ float s_emb[kDsparkMarkovRank];
    int32_t pt = prev_toks[m];
    if (pt < 0 || pt >= kVocab) pt = 0;
    const __nv_bfloat16* w1_row = reinterpret_cast<const __nv_bfloat16*>(w1) + static_cast<size_t>(pt) * kDsparkMarkovRank;
    if (threadIdx.x < kDsparkMarkovRank) s_emb[threadIdx.x] = __bfloat162float(w1_row[threadIdx.x]);
    __syncthreads();

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int v    = blockIdx.x * 8 + warp;
    if (v >= vocab_loc) return;

    const __nv_bfloat16* w2_row = reinterpret_cast<const __nv_bfloat16*>(w2) + static_cast<size_t>(v) * kDsparkMarkovRank;
    float acc = 0.0f;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int idx = lane + k * 32;
        acc = fmaf(s_emb[idx], __bfloat162float(w2_row[idx]), acc);
    }
    acc = warp_sum(acc);
    if (lane == 0) logits[static_cast<size_t>(m) * vocab_loc + v] += acc;
}

__global__ __launch_bounds__(256)
void k_dspark_confidence(
    const __nv_bfloat16* __restrict__ pre_norm_h, // [M, 4096]
    const int32_t*       __restrict__ prev_toks,  // [M]
    const uint16_t*      __restrict__ w1,         // [157184, 256]
    const uint16_t*      __restrict__ conf_proj,  // [4352]
    float conf_bias,
    float* __restrict__ out_conf,
    int M)
{
    const int m = blockIdx.x;
    if (m >= M) return;
    const __nv_bfloat16* h  = pre_norm_h + static_cast<size_t>(m) * kHidden;
    const __nv_bfloat16* cp = reinterpret_cast<const __nv_bfloat16*>(conf_proj);
    int32_t pt = prev_toks[m];
    if (pt < 0 || pt >= kVocab) pt = 0;
    const __nv_bfloat16* me = reinterpret_cast<const __nv_bfloat16*>(w1) + static_cast<size_t>(pt) * kDsparkMarkovRank;

    float acc = 0.0f;
    for (int i = threadIdx.x; i < kHidden; i += 256) {
        acc = fmaf(__bfloat162float(h[i]), __bfloat162float(cp[i]), acc);
    }
    if (threadIdx.x < kDsparkMarkovRank) {
        acc = fmaf(__bfloat162float(me[threadIdx.x]), __bfloat162float(cp[kHidden + threadIdx.x]), acc);
    }
    const float tot = block_sum_256(acc) + conf_bias;
    if (threadIdx.x == 0) out_conf[m] = 1.0f / (1.0f + expf(-tot));
}

} // namespace

void launch_embed_lookup(
    const uint16_t* d_embed, const int32_t* d_tok_ids,
    __nv_bfloat16* d_out, int M, int hidden, cudaStream_t stream)
{
    const int d8 = hidden >> 3;
    k_embed_lookup<<<dim3((d8 + 255) / 256, M), 256, 0, stream>>>(d_embed, d_tok_ids, d_out, M, hidden);
}

void launch_rmsnorm(
    const __nv_bfloat16* d_in, const uint16_t* d_w,
    __nv_bfloat16* d_out, int M, int D, float eps, cudaStream_t stream)
{
    k_rmsnorm<<<M, 256, 0, stream>>>(d_in, d_w, d_out, M, D, eps);
}

void launch_residual_add_rmsnorm(
    __nv_bfloat16* d_residual, const __nv_bfloat16* d_delta,
    const __nv_bfloat16* d_extra, const uint16_t* d_w,
    __nv_bfloat16* d_out, int M, int D, float eps, cudaStream_t stream)
{
    k_residual_add_rmsnorm<<<M, 256, 0, stream>>>(d_residual, d_delta, d_extra, d_w, d_out, M, D, eps);
}

void launch_clamped_swiglu_split(
    const __nv_bfloat16* d_gu, __nv_bfloat16* d_mid,
    int M, int inter, float limit, cudaStream_t stream)
{
    k_clamped_swiglu_split<<<dim3((inter + 255) / 256, M), 256, 0, stream>>>(d_gu, d_mid, M, inter, limit);
}

void launch_add_inplace(
    __nv_bfloat16* d_dst, const __nv_bfloat16* d_src,
    size_t n, cudaStream_t stream)
{
    k_add_inplace<<<static_cast<unsigned>((n + 255) / 256), 256, 0, stream>>>(d_dst, d_src, n);
}

void launch_moe_router(
    const __nv_bfloat16* d_x, const uint16_t* d_w, const float* d_bias,
    int32_t* d_route_ids, float* d_route_w,
    int M, int E, int top_k, int n_groups, int topk_groups,
    float routed_scale, cudaStream_t stream)
{
    k_moe_router_f32<<<M, 256, 0, stream>>>(
        d_x, d_w, d_bias, d_route_ids, d_route_w,
        M, E, top_k, n_groups, topk_groups, routed_scale);
}

void launch_argmax_f32_local(
    const float* d_logits, float* d_max_val, int32_t* d_max_id,
    int M, int vocab_loc, int vocab_start, cudaStream_t stream)
{
    k_argmax_f32_local<<<M, 256, 0, stream>>>(d_logits, d_max_val, d_max_id, M, vocab_loc, vocab_start);
}

void launch_dspark_target_fuse_norm(
    Mxfp8Workspace& ws,
    const __nv_bfloat16* d_h55, const __nv_bfloat16* d_h63, const __nv_bfloat16* d_h71,
    const Mxfp8Linear& w_target_proj, const uint16_t* d_target_proj_bf16,
    const uint16_t* d_target_norm,
    __nv_bfloat16* d_concat_tmp, __nv_bfloat16* d_out, int M, cudaStream_t stream)
{
    const int d8 = kHidden >> 3;
    k_concat3_hidden<<<dim3((d8 + 255) / 256, M), 256, 0, stream>>>(d_h55, d_h63, d_h71, d_concat_tmp, M);
    launch_mxfp8_linear(ws, d_concat_tmp, w_target_proj, d_target_proj_bf16, d_out, M, stream);
    launch_rmsnorm(d_out, d_target_norm, d_out, M, kHidden, kRmsNormEps, stream);
}

void launch_dspark_markov_add(
    float* d_logits, const int32_t* d_prev_toks,
    const uint16_t* d_markov_w1, const uint16_t* d_markov_w2,
    int M, int vocab_loc, cudaStream_t stream)
{
    k_dspark_markov_add<<<dim3((vocab_loc + 7) / 8, M), 256, 0, stream>>>(
        d_logits, d_prev_toks, d_markov_w1, d_markov_w2, M, vocab_loc);
}

void launch_dspark_confidence(
    const __nv_bfloat16* d_pre_norm_h, const int32_t* d_prev_toks,
    const uint16_t* d_markov_w1, const uint16_t* d_conf_proj,
    float conf_bias, float* d_conf_out, int M, cudaStream_t stream)
{
    k_dspark_confidence<<<M, 256, 0, stream>>>(
        d_pre_norm_h, d_prev_toks, d_markov_w1, d_conf_proj, conf_bias, d_conf_out, M);
}

} // namespace ling33::kernels

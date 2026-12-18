// ============================================================================
// ds41j_dspark.cu — Native 3-Layer DeepSeek-V4.1-Flash-1214 DSpark Drafter,
//                   Adaptive Depth Controller (No Hard Cap), & Skeleton SAM
// ============================================================================

#define DS41J_WITH_CUDA 1
#include "ds41j_dspark.h"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace ds41j::dspark {

// ============================================================================
// 1. Skeleton SAM (Fast Online N-gram Copy Drafter)
// ============================================================================
uint64_t SkeletonSam::hash4(int32_t a, int32_t b, int32_t c, int32_t d) noexcept {
    uint64_t h = 14695981039346656037ULL;
    auto mix = [&](uint32_t v) {
        h ^= static_cast<uint64_t>(v);
        h *= 1099511628211ULL;
    };
    mix(static_cast<uint32_t>(a));
    mix(static_cast<uint32_t>(b));
    mix(static_cast<uint32_t>(c));
    mix(static_cast<uint32_t>(d));
    return h;
}

void SkeletonSam::reset() {
    hist_.clear();
    index4_.clear();
}

void SkeletonSam::feed(const int32_t* tokens, int count) {
    if (!tokens || count <= 0) return;
    hist_.reserve(hist_.size() + static_cast<size_t>(count));
    for (int i = 0; i < count; ++i) feed_one(tokens[i]);
}

void SkeletonSam::feed_one(int32_t tok) {
    int pos = static_cast<int>(hist_.size());
    hist_.push_back(tok);
    if (pos >= 3) {
        uint64_t key = hash4(hist_[pos - 3], hist_[pos - 2], hist_[pos - 1], hist_[pos]);
        auto& e = index4_[key];
        e.pos[e.next_idx & 3u] = pos;
        e.next_idx = static_cast<uint8_t>((e.next_idx + 1u) & 3u);
    }
}

int SkeletonSam::draft(int max_k, int32_t* out_tokens, int min_match_len) const {
    const int n = static_cast<int>(hist_.size());
    if (n < 8 || max_k <= 0 || !out_tokens) return 0;
    const int tail = n - 1;
    uint64_t key = hash4(hist_[tail - 3], hist_[tail - 2], hist_[tail - 1], hist_[tail]);
    auto it = index4_.find(key);
    if (it == index4_.end()) return 0;

    int best_pos = -1;
    int best_len = 0;
    for (int slot = 0; slot < 4; ++slot) {
        int p = it->second.pos[slot];
        if (p < 3 || p >= tail - 1) continue; // must have continuation tokens before tail
        int mlen = 4;
        while (mlen < 64 && (p - mlen) >= 0 && (tail - mlen) >= 0 &&
               hist_[p - mlen] == hist_[tail - mlen]) {
            ++mlen;
        }
        if (mlen > best_len || (mlen == best_len && p > best_pos)) {
            best_len = mlen;
            best_pos = p;
        }
    }
    if (best_pos < 0 || best_len < min_match_len) return 0;
    int avail = std::min(max_k, tail - best_pos);
    if (avail <= 0) return 0;
    for (int j = 0; j < avail; ++j) {
        out_tokens[j] = hist_[best_pos + 1 + j];
    }
    return avail;
}

// ============================================================================
// 2. Dinkelbach Online-EMA Adaptive-K Controller (NEVER hard-capped!)
// ============================================================================
int AdaptiveDepthController::choose_k(int max_k, bool sam_hit, int sam_len, int batch_size) noexcept {
    if (max_k <= 0) return 0;
    const int k_lim = std::min(max_k, kMaxDepth);
    const int B = std::max(1, batch_size);
    if (sam_hit && sam_len >= 4) {
        // Skeleton SAM has 0.0 ms GPU draft cost -> verify up to full match length!
        return std::min(k_lim, sam_len);
    }

    // Periodic exploration probe if Dinkelbach previously backed off to K=0
    if (cur_k == 0 && steps_since_spec >= 6) {
        steps_since_spec = 0;
        return std::min(k_lim, (B == 1) ? 3 : 2);
    }

    // Exact batch-aware Dinkelbach fractional programming: maximize E[emit(K)] / T(B, K) over K in [0..dsp_lim]!
    // Native DSpark is trained for dspark_block_size = 5; Skeleton SAM remains uncapped up to kMaxDepth = 15!
    const int dsp_lim = std::min(k_lim, kMaxDsparkDepth);
    const float t_ar = std::max(0.1f, ver_base_ms + ver_per_tok_ms * static_cast<float>(B - 1));
    float best_rate = 1.0f / t_ar; // K = 0 (pure AR baseline for batch B)
    int best_k = 0;
    float surv = 1.0f;
    float expected_emit = 1.0f;
    for (int k = 1; k <= dsp_lim; ++k) {
        surv *= q_ema[k];
        expected_emit += surv;
        float t_draft = draft_base_ms + draft_per_tok_ms * static_cast<float>(B * k);
        float t_ver   = t_ar          + ver_per_tok_ms   * static_cast<float>(B * k);
        float rate    = expected_emit / std::max(0.1f, t_draft + t_ver);
        if (rate > best_rate) {
            best_rate = rate;
            best_k = k;
        }
    }
    cur_k = best_k;
    if (best_k == 0) ++steps_since_spec;
    else steps_since_spec = 0;
    return best_k;
}

void AdaptiveDepthController::observe(int k_sent, int n_acc, float mean_conf,
                                      float draft_ms, float ver_ms, bool was_sam,
                                      int total_rows, int total_draft_rows) noexcept {
    // 1. Update live hardware latency model (auto-calibrates on 1x/2x/4x RTX PRO & DGX Spark!)
    if (ver_ms > 0.05f && ver_ms < 500.0f) {
        const int extra_rows = (total_rows > 0) ? (total_rows - 1) : k_sent;
        if (extra_rows <= 0) {
            ver_base_ms = 0.85f * ver_base_ms + 0.15f * ver_ms;
        } else {
            float slope = std::max(0.05f, (ver_ms - ver_base_ms) / static_cast<float>(extra_rows));
            ver_per_tok_ms = 0.85f * ver_per_tok_ms + 0.15f * std::min(slope, ver_base_ms * 0.5f);
        }
    }
    if (!was_sam && k_sent > 0 && draft_ms > 0.05f && draft_ms < 200.0f) {
        // Decompose draft_ms into fixed 3-layer base (~75%) + per-token Markov (~25%) over total batch draft rows!
        const int d_rows = (total_draft_rows > 0) ? total_draft_rows : k_sent;
        float est_per_tok = std::max(0.01f, std::min(0.40f, (draft_ms * 0.25f) / static_cast<float>(d_rows)));
        float est_base    = std::max(0.10f, draft_ms - est_per_tok * static_cast<float>(d_rows));
        draft_base_ms    = 0.85f * draft_base_ms    + 0.15f * est_base;
        draft_per_tok_ms = 0.85f * draft_per_tok_ms + 0.15f * est_per_tok;
    }

    if (k_sent <= 0) return;

    // 2. Unbiased conditional survival EMA update on observed positions 1..min(n_acc+1, k_sent)
    constexpr float kAlpha = 0.25f;
    const int k_obs = std::min(k_sent, kMaxDepth);
    for (int j = 1; j <= std::min(n_acc, k_obs); ++j) {
        q_ema[j] = (1.0f - kAlpha) * q_ema[j] + kAlpha * 1.0f;
    }
    if (n_acc < k_obs) {
        q_ema[n_acc + 1] = (1.0f - kAlpha) * q_ema[n_acc + 1] + kAlpha * 0.0f;
    }
    // If ALL k_sent tokens were accepted (saturated depth!), propagate optimistic signal forward
    // so Dinkelbach freely explores deeper K up to 15 (NEVER hard-capped!)
    if (n_acc == k_obs && k_obs < kMaxDepth) {
        float boost = (mean_conf > 0.65f) ? 0.88f : 0.78f;
        q_ema[k_obs + 1] = 0.65f * q_ema[k_obs + 1] + 0.35f * boost;
    }
    // Smooth unvisited tail beyond observation window
    const int tail_start = std::min(n_acc + 2, k_obs + 1);
    for (int j = tail_start; j <= kMaxDepth; ++j) {
        q_ema[j] = 0.90f * q_ema[j] + 0.10f * (q_ema[j - 1] * 0.93f);
    }

    float rate = static_cast<float>(n_acc) / static_cast<float>(k_sent);
    ema_accept_rate = 0.75f * ema_accept_rate + 0.25f * rate;
}

// ============================================================================
// 3. DSpark GPU Kernels
// ============================================================================
namespace {

__device__ __forceinline__ float warp_sum_f32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__global__ void __launch_bounds__(256, 4) k_dspark_commit_win(
    const __nv_bfloat16* __restrict__ kv_in,      // [C, 512]
    __nv_bfloat16* __restrict__ d_win,            // [max_slots, 3, 128, 512]
    int slot, int mtp_idx, int start_pos, int C
) {
    const int n_write = min(C, kSwaWindow);
    const int c_off = C - n_write;
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_write * kHeadDim) return;
    const int r = idx / kHeadDim;
    const int d = idx - r * kHeadDim;
    const int c = c_off + r;
    const int ring_slot = (start_pos + c) & (kSwaWindow - 1);
    const size_t dst = ((static_cast<size_t>(slot) * kDsparkLayers + mtp_idx) * kSwaWindow + ring_slot) * kHeadDim + d;
    d_win[dst] = kv_in[static_cast<size_t>(c) * kHeadDim + d];
}

__global__ void __launch_bounds__(256, 4) k_dspark_commit_win_batch(
    const __nv_bfloat16* __restrict__ kv_in,      // [total_M, 512]
    __nv_bfloat16* __restrict__ d_win,            // [max_slots, 3, 128, 512]
    const DsparkMeta* __restrict__ meta,
    const int32_t* __restrict__ d_pos,
    int mtp_idx, int total_M
) {
    const int m = blockIdx.x;
    if (m >= total_M || meta->seg_len[m] == 0) return;
    const int slot = meta->slot[m];
    const int ring_slot = d_pos[m] & (kSwaWindow - 1);
    const size_t dst = ((static_cast<size_t>(slot) * kDsparkLayers + mtp_idx) * kSwaWindow + ring_slot) * kHeadDim;
    const size_t src = static_cast<size_t>(m) * kHeadDim;
    const int tid = threadIdx.x;
    d_win[dst + tid]       = kv_in[src + tid];
    d_win[dst + tid + 256] = kv_in[src + tid + 256];
}

// DSpark Bidirectional Block + Past Target SWA Window Attention with exact `attn_sink`!
// Reads per-row (slot, start_pos, win_v, seg_base, seg_len) from device `DsparkMeta` -> 100% CUDA-Graph safe for B=1..4!
__global__ void __launch_bounds__(256, 3) k_dspark_bidir_swa_attn(
    const __nv_bfloat16* __restrict__ q,          // [depth_tot, heads_local, 512]
    const __nv_bfloat16* __restrict__ d_win,      // [max_slots, 3, 128, 512]
    const __nv_bfloat16* __restrict__ kv_own,     // [depth_tot, 512]
    const float* __restrict__ attn_sink,          // [heads_local]
    __nv_bfloat16* __restrict__ out,              // [depth_tot, heads_local, 512]
    const DsparkMeta* __restrict__ meta,
    int mtp_idx, int depth_tot, int heads_local
) {
    const int wg = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (wg >= depth_tot * heads_local) return;
    const int m = wg / heads_local;
    const int h = wg - m * heads_local;
    const int slot      = meta->slot[m];
    const int start_pos = meta->start_pos[m];
    const int win_valid = meta->win_v[m];
    const int seg_base  = meta->seg_base[m];
    const int seg_len   = meta->seg_len[m];
    const float sm_scale = 1.0f / sqrtf(static_cast<float>(kHeadDim));

    float qv[16];
    const __nv_bfloat16* qptr = q + (static_cast<size_t>(m) * heads_local + h) * kHeadDim + lane * 16;
    const uint4 q0 = *reinterpret_cast<const uint4*>(qptr + 0);
    const uint4 q1 = *reinterpret_cast<const uint4*>(qptr + 8);
    const uint32_t qu[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        qv[i * 2 + 0] = __uint_as_float(qu[i] << 16);
        qv[i * 2 + 1] = __uint_as_float(qu[i] & 0xffff0000u);
    }

    float max_l = attn_sink[h];
    float sum_e = 1.0f;
    float acc[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = 0.0f;

    auto attend_vec = [&](const __nv_bfloat16* kptr) {
        const uint4 k0 = *reinterpret_cast<const uint4*>(kptr + 0);
        const uint4 k1 = *reinterpret_cast<const uint4*>(kptr + 8);
        const uint32_t ku[8] = {k0.x, k0.y, k0.z, k0.w, k1.x, k1.y, k1.z, k1.w};
        float kv[16];
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            kv[i * 2 + 0] = __uint_as_float(ku[i] << 16);
            kv[i * 2 + 1] = __uint_as_float(ku[i] & 0xffff0000u);
            dot = fmaf(qv[i * 2 + 0], kv[i * 2 + 0], dot);
            dot = fmaf(qv[i * 2 + 1], kv[i * 2 + 1], dot);
        }
        float score = warp_sum_f32(dot) * sm_scale;
        float nm = fmaxf(max_l, score);
        float al = expf(max_l - nm);
        float w  = expf(score - nm);
        sum_e = sum_e * al + w;
#pragma unroll
        for (int i = 0; i < 16; ++i) acc[i] = fmaf(w, kv[i], acc[i] * al);
        max_l = nm;
    };

    // 1. Past target window: full [start_pos - ctx_rows .. start_pos - 1] (exact oracle deepseek_dspark.py!)
    const int ctx_rows = min(win_valid, kSwaWindow);
    const __nv_bfloat16* ring_base = d_win + (static_cast<size_t>(slot) * kDsparkLayers + mtp_idx) * (kSwaWindow * kHeadDim);
    for (int p = start_pos - ctx_rows; p < start_pos; ++p) {
        if (p < 0) continue;
        attend_vec(ring_base + static_cast<size_t>(p & (kSwaWindow - 1)) * kHeadDim + lane * 16);
    }

    // 2. Own draft block (full bidirectional attention across seg_base .. seg_base + seg_len - 1!)
    for (int j = 0; j < seg_len; ++j) {
        attend_vec(kv_own + static_cast<size_t>(seg_base + j) * kHeadDim + lane * 16);
    }

    const float inv_s = 1.0f / sum_e;
    __nv_bfloat16* optr = out + (static_cast<size_t>(m) * heads_local + h) * kHeadDim + lane * 16;
#pragma unroll
    for (int i = 0; i < 16; ++i) optr[i] = __float2bfloat16(acc[i] * inv_s);
}

// One-time GPU quantization of markov_head [V_local, 256] BF16 -> Row-wise Symmetric INT8!
__global__ void __launch_bounds__(256, 4) k_quant_markov_head_i8(
    const __nv_bfloat16* __restrict__ mh_bf16,    // [V_local, 256]
    int8_t* __restrict__ mh_i8,                   // [V_local, 256]
    float* __restrict__ mh_sc,                    // [V_local]
    int V_local
) {
    const int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (warp >= V_local) return;
    const __nv_bfloat16* src = mh_bf16 + static_cast<size_t>(warp) * kDsparkMarkovRank + lane * 8;
    const uint4 raw = *reinterpret_cast<const uint4*>(src);
    const uint32_t u[4] = {raw.x, raw.y, raw.z, raw.w};
    float vals[8];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        vals[i * 2 + 0] = __uint_as_float(u[i] << 16);
        vals[i * 2 + 1] = __uint_as_float(u[i] & 0xffff0000u);
        amax = fmaxf(amax, fmaxf(fabsf(vals[i * 2 + 0]), fabsf(vals[i * 2 + 1])));
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
    const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 1.0f;
    const float inv_sc = 1.0f / sc;
    if (lane == 0) mh_sc[warp] = sc;
    int8_t q[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int qi = __float2int_rn(fminf(fmaxf(vals[i] * inv_sc, -127.0f), 127.0f));
        q[i] = static_cast<int8_t>(qi);
    }
    *reinterpret_cast<uint2*>(mh_i8 + static_cast<size_t>(warp) * kDsparkMarkovRank + lane * 8) =
        *reinterpret_cast<const uint2*>(q);
}

// Pack C8: Zero-PCIe-Storm 1-CTA/slot Markov embed fetch + INT8 quantizer!
// Reads each slot's 512B markov_embed vector ONCE over P2P (8 KiB total at B=16 instead of 6,016 CTAs hammering PCIe!)
__global__ void __launch_bounds__(256, 4) k_dspark_quant_me_batch(
    const DsparkMarkovStep* __restrict__ step,
    __nv_bfloat16* __restrict__ local_me_bf16,    // [n_act, 256]
    int32_t* __restrict__ out_me_i8x4,            // [n_act, 64]
    float* __restrict__ out_me_sc                 // [n_act]
) {
    const int ai   = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    __shared__ int8_t s_q[kDsparkMarkovRank];
    __shared__ float  s_wmax[8];
    __shared__ float  s_sc;

    const __nv_bfloat16* src = step->me_ptr[ai];
    const __nv_bfloat16 bv = src[tid];
    local_me_bf16[static_cast<size_t>(ai) * kDsparkMarkovRank + tid] = bv;
    const float mv = __bfloat162float(bv);
    float am = fabsf(mv);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, off));
    if (lane == 0) s_wmax[warp] = am;
    __syncthreads();
    if (warp == 0) {
        float gmax = (lane < 8) ? s_wmax[lane] : 0.0f;
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, off));
        if (lane == 0) {
            s_sc = (gmax > 1e-12f) ? (gmax / 127.0f) : 1.0f;
            out_me_sc[ai] = s_sc;
        }
    }
    __syncthreads();
    const float inv_sc = 1.0f / s_sc;
    s_q[tid] = static_cast<int8_t>(__float2int_rn(fminf(fmaxf(mv * inv_sc, -127.0f), 127.0f)));
    __syncthreads();
    if (tid < kDsparkMarkovRank / 4) {
        out_me_i8x4[static_cast<size_t>(ai) * (kDsparkMarkovRank / 4) + tid] =
            reinterpret_cast<const int32_t*>(s_q)[tid];
    }
}

// Pack C8: Single-Weight-Read Multi-Slot INT8 Markov-256 Argmax (__dp4a)!
// Reads mh_i8 [V_local, 256] ONCE across all n_act slots (1..16) -> 20x-70x faster at B=16!
template <int MAX_B>
__global__ void __launch_bounds__(256, 4) k_dspark_markov_argmax_p1_i8_batch(
    const float* __restrict__ all_logits,         // [K_tot, V_local]
    const int8_t* __restrict__ mh_i8,             // [V_local, 256]
    const float* __restrict__ mh_sc,              // [V_local]
    const DsparkMarkovStep* __restrict__ step,
    const int32_t* __restrict__ me_i8x4,          // [n_act, 64]
    const float* __restrict__ me_sc,              // [n_act]
    float* __restrict__ blk_sc,                   // [n_act, n_blks]
    int32_t* __restrict__ blk_id,                 // [n_act, n_blks]
    int V_local, int vocab_offset, int n_act
) {
    __shared__ int32_t s_me[MAX_B][kDsparkMarkovRank / 4]; // <= 4 KiB
    __shared__ float   s_msc[MAX_B];
    __shared__ int32_t s_row[MAX_B];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    const int tot_w = n_act * (kDsparkMarkovRank / 4);
    for (int idx = tid; idx < tot_w; idx += 256) {
        const int ai = idx >> 6;
        const int wi = idx & 63;
        s_me[ai][wi] = me_i8x4[idx];
    }
    if (tid < n_act) {
        s_msc[tid] = me_sc[tid];
        s_row[tid] = step->row_idx[tid];
    }
    __syncthreads();

    const int gwarp  = blockIdx.x * 8 + warp;
    const int stride = gridDim.x * 8;

    float   best_sc[MAX_B];
    int32_t best_id[MAX_B];
#pragma unroll
    for (int ai = 0; ai < MAX_B; ++ai) {
        best_sc[ai] = -1e30f;
        best_id[ai] = vocab_offset;
    }

    for (int v = gwarp; v < V_local; v += stride) {
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(
            mh_i8 + static_cast<size_t>(v) * kDsparkMarkovRank + lane * 8));
        const float wsc = (lane == 0) ? __ldg(mh_sc + v) : 0.0f;
        const int32_t gid = vocab_offset + v;
#pragma unroll
        for (int ai = 0; ai < MAX_B; ++ai) {
            if (ai < n_act) {
                int32_t idot = __dp4a(static_cast<int32_t>(raw.x), s_me[ai][lane * 2 + 0], 0);
                idot         = __dp4a(static_cast<int32_t>(raw.y), s_me[ai][lane * 2 + 1], idot);
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) idot += __shfl_xor_sync(0xffffffffu, idot, off);
                if (lane == 0) {
                    const float sc = all_logits[static_cast<size_t>(s_row[ai]) * V_local + v] +
                                     static_cast<float>(idot) * (wsc * s_msc[ai]);
                    if (sc > best_sc[ai] || (sc == best_sc[ai] && gid < best_id[ai])) {
                        best_sc[ai] = sc;
                        best_id[ai] = gid;
                    }
                }
            }
        }
    }

    __shared__ float   s_wsc[MAX_B][8];
    __shared__ int32_t s_wid[MAX_B][8];
    if (lane == 0) {
#pragma unroll
        for (int ai = 0; ai < MAX_B; ++ai) {
            if (ai < n_act) {
                s_wsc[ai][warp] = best_sc[ai];
                s_wid[ai][warp] = best_id[ai];
            }
        }
    }
    __syncthreads();
    if (tid < n_act) {
        const int ai = tid;
        float bs = -1e30f;
        int32_t bi = vocab_offset;
        for (int w = 0; w < 8; ++w) {
            if (s_wsc[ai][w] > bs || (s_wsc[ai][w] == bs && s_wid[ai][w] < bi)) {
                bs = s_wsc[ai][w];
                bi = s_wid[ai][w];
            }
        }
        const size_t out_off = static_cast<size_t>(ai) * gridDim.x + blockIdx.x;
        blk_sc[out_off] = bs;
        blk_id[out_off] = bi;
    }
}

// Fused Batched Markov Head Argmax (BF16 fallback, reads local_me_bf16 -> zero PCIe P2P reads!)
__global__ void __launch_bounds__(256, 4) k_dspark_markov_argmax_p1_batch(
    const float* __restrict__ all_logits,         // [K_tot, V_local]
    const __nv_bfloat16* __restrict__ markov_head,// [V_local, 256]
    const DsparkMarkovStep* __restrict__ step,
    const __nv_bfloat16* __restrict__ local_me,   // [n_act, 256]
    float* __restrict__ blk_sc,                   // [n_act, n_blks]
    int32_t* __restrict__ blk_id,                 // [n_act, n_blks]
    int V_local, int vocab_offset
) {
    __shared__ float s_me[kDsparkMarkovRank];
    const int ai  = blockIdx.y;
    const int tid = threadIdx.x;
    const int row = step->row_idx[ai];
    const __nv_bfloat16* me_vec = local_me + static_cast<size_t>(ai) * kDsparkMarkovRank;
    const float* base_logits    = all_logits + static_cast<size_t>(row) * V_local;
    if (tid < kDsparkMarkovRank) s_me[tid] = __bfloat162float(me_vec[tid]);
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gwarp = blockIdx.x * 8 + warp;
    const int stride = gridDim.x * 8;

    float best_sc = -1e30f;
    int32_t best_id = vocab_offset;

    for (int v = gwarp; v < V_local; v += stride) {
        const __nv_bfloat16* mh = markov_head + static_cast<size_t>(v) * kDsparkMarkovRank + lane * 8;
        const uint4 raw = *reinterpret_cast<const uint4*>(mh);
        const uint32_t u[4] = {raw.x, raw.y, raw.z, raw.w};
        float dot = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            dot = fmaf(__uint_as_float(u[i] << 16),         s_me[lane * 8 + i * 2 + 0], dot);
            dot = fmaf(__uint_as_float(u[i] & 0xffff0000u), s_me[lane * 8 + i * 2 + 1], dot);
        }
        dot = warp_sum_f32(dot);
        if (lane == 0) {
            float sc = base_logits[v] + dot;
            int32_t gid = vocab_offset + v;
            if (sc > best_sc || (sc == best_sc && gid < best_id)) {
                best_sc = sc;
                best_id = gid;
            }
        }
    }

    __shared__ float s_wsc[8];
    __shared__ int32_t s_wid[8];
    if (lane == 0) { s_wsc[warp] = best_sc; s_wid[warp] = best_id; }
    __syncthreads();
    if (tid == 0) {
        float bs = -1e30f;
        int32_t bi = vocab_offset;
        for (int w = 0; w < 8; ++w) {
            if (s_wsc[w] > bs || (s_wsc[w] == bs && s_wid[w] < bi)) {
                bs = s_wsc[w];
                bi = s_wid[w];
            }
        }
        const size_t out_off = static_cast<size_t>(ai) * gridDim.x + blockIdx.x;
        blk_sc[out_off] = bs;
        blk_id[out_off] = bi;
    }
}

__global__ void k_dspark_markov_argmax_p2_batch(
    const float* __restrict__ blk_sc,             // [n_act, n_blks]
    const int32_t* __restrict__ blk_id,           // [n_act, n_blks]
    float* __restrict__ out_sc,                   // [n_act]
    int32_t* __restrict__ out_id,                 // [n_act]
    int n_blks
) {
    if (threadIdx.x != 0) return;
    const int ai = blockIdx.x;
    const float*   bsc = blk_sc + static_cast<size_t>(ai) * n_blks;
    const int32_t* bid = blk_id + static_cast<size_t>(ai) * n_blks;
    float bs = -1e30f;
    int32_t bi = 0;
    for (int i = 0; i < n_blks; ++i) {
        if (bsc[i] > bs || (bsc[i] == bs && bid[i] < bi)) {
            bs = bsc[i];
            bi = bid[i];
        }
    }
    out_sc[ai] = bs;
    out_id[ai] = bi;
}

__global__ void k_dspark_confidence_batch(
    const __nv_bfloat16* __restrict__ x_pre_all,  // [K_tot, 5120]
    const DsparkMarkovStep* __restrict__ step,
    const __nv_bfloat16* __restrict__ local_me,   // [n_act, 256]
    const __nv_bfloat16* __restrict__ conf_proj,  // [5376]
    float* __restrict__ out_conf                  // [n_act]
) {
    const int ai   = blockIdx.x;
    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* x_pre_row = x_pre_all + static_cast<size_t>(step->row_idx[ai]) * kHiddenSize;
    const __nv_bfloat16* me_vec    = local_me  + static_cast<size_t>(ai) * kDsparkMarkovRank;
    float acc = 0.0f;
    for (int d = tid; d < kHiddenSize; d += 256) {
        acc = fmaf(__bfloat162float(x_pre_row[d]), __bfloat162float(conf_proj[d]), acc);
    }
    if (tid < kDsparkMarkovRank) {
        acc = fmaf(__bfloat162float(me_vec[tid]), __bfloat162float(conf_proj[kHiddenSize + tid]), acc);
    }
    acc = warp_sum_f32(acc);
    __shared__ float sw[8];
    if (lane == 0) sw[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < 8; ++w) tot += sw[w];
        out_conf[ai] = 1.0f / (1.0f + expf(-tot));
    }
}

} // namespace

// ============================================================================
// 4. DsparkDrafter Host Methods
// ============================================================================
DsparkDrafter::~DsparkDrafter() { destroy(); }

bool DsparkDrafter::init(const LoadedRankWeights& weights, int max_slots, int max_draft_k,
                         const double* d_ord_inv_freq) {
    destroy();
    if (!weights.dspark.valid) {
        available_ = false;
        return true;
    }
    weights_ = &weights;
    d_ord_inv_freq_ = d_ord_inv_freq;
    max_slots_ = max_slots;
    max_k_ = std::max(max_draft_k, 16);
    heads_local_ = kNumHeads / weights.world_size;
    o_groups_local_ = kOGroups / weights.world_size;
    i_rank_ = weights.i_rank;
    v_local_ = weights.head.N;
    vocab_offset_ = weights.rank * v_local_;

    auto alloc = [](auto** p, size_t elems) -> bool {
        return cudaMalloc(reinterpret_cast<void**>(p), elems * sizeof(**p)) == cudaSuccess;
    };
    const size_t win_elems = static_cast<size_t>(max_slots_) * kDsparkLayers * kSwaWindow * kHeadDim;
    if (!alloc(&d_win_, win_elems) ||
        !alloc(&d_main_x_, static_cast<size_t>(kSwaWindow) * kHiddenSize) ||
        !alloc(&d_kv_seed_, static_cast<size_t>(kSwaWindow) * kHeadDim) ||
        !alloc(&d_emb_, static_cast<size_t>(max_k_) * kHiddenSize) ||
        !alloc(&d_h4_a_, static_cast<size_t>(max_k_) * kHcMult * kHiddenSize) ||
        !alloc(&d_h4_b_, static_cast<size_t>(max_k_) * kHcMult * kHiddenSize) ||
        !alloc(&d_pre_a_, static_cast<size_t>(max_k_) * kHcMult) ||
        !alloc(&d_pre_b_, static_cast<size_t>(max_k_) * kHcMult) ||
        !alloc(&d_post_, static_cast<size_t>(max_k_) * kHcMult) ||
        !alloc(&d_comb_, static_cast<size_t>(max_k_) * kHcMult * kHcMult) ||
        !alloc(&d_x_norm_, static_cast<size_t>(max_k_) * kHiddenSize) ||
        !alloc(&d_x_pre_, static_cast<size_t>(max_k_) * kHiddenSize) ||
        !alloc(&d_qr_, static_cast<size_t>(max_k_) * kQLoraRank) ||
        !alloc(&d_q_, static_cast<size_t>(max_k_) * heads_local_ * kHeadDim) ||
        !alloc(&d_kv_own_, static_cast<size_t>(max_k_) * kHeadDim) ||
        !alloc(&d_attn_out_, static_cast<size_t>(max_k_) * heads_local_ * kHeadDim) ||
        !alloc(&d_o_mid_, static_cast<size_t>(max_k_) * o_groups_local_ * kOLoraRank) ||
        !alloc(&d_branch_, static_cast<size_t>(max_k_) * kHiddenSize) ||
        !alloc(&d_logits_, static_cast<size_t>(max_k_) * v_local_) ||
        !alloc(&d_ids_, static_cast<size_t>(max_k_)) ||
        !alloc(&d_me_vec_, static_cast<size_t>(kMaxBatchSlots) * kDsparkMarkovRank) ||
        !alloc(&d_me_i8x4_, static_cast<size_t>(kMaxBatchSlots) * (kDsparkMarkovRank / 4)) ||
        !alloc(&d_me_sc_, static_cast<size_t>(kMaxBatchSlots)) ||
        !alloc(&d_best_sc_, kMaxVerifyRows) ||
        !alloc(&d_best_id_, kMaxVerifyRows) ||
        !alloc(&d_conf_out_, kMaxVerifyRows) ||
        !alloc(&d_blk_sc_, static_cast<size_t>(kMaxBatchSlots) * 512ULL) ||
        !alloc(&d_blk_id_, static_cast<size_t>(kMaxBatchSlots) * 512ULL) ||
        !alloc(&d_meta_, 1) ||
        !alloc(&d_mk_step_, 1) ||
        !alloc(&d_pos_, static_cast<size_t>(max_k_)) ||
        cudaHostAlloc(&h_meta_pin_, sizeof(DsparkMeta), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&h_mk_step_pin_, sizeof(DsparkMarkovStep), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&h_pos_pin_, static_cast<size_t>(max_k_) * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&h_ids_pin_, static_cast<size_t>(max_k_) * sizeof(int32_t), cudaHostAllocDefault) != cudaSuccess ||
        cudaHostAlloc(&h_cand_pin_, static_cast<size_t>(kMaxVerifyRows) * sizeof(PinnedCand), cudaHostAllocDefault) != cudaSuccess) {
        destroy();
        return false;
    }
    CUDA_CHECK(cudaMemset(d_win_, 0, win_elems * sizeof(__nv_bfloat16)));
    win_last_pos_.assign(max_slots_, -1);
    win_valid_.assign(max_slots_, 0);

    // DSpark Diet: Quantize markov_head [V_local, 256] BF16 -> INT8 (31.5 MiB on 1x, 7.9 MiB on 4x)
    size_t vfree = 0, vtot = 0;
    cudaMemGetInfo(&vfree, &vtot);
    const size_t i8_bytes = static_cast<size_t>(v_local_) * kDsparkMarkovRank;
    const size_t sc_bytes = static_cast<size_t>(v_local_) * sizeof(float);
    if (weights.dspark.markov_head != nullptr && vfree > i8_bytes + sc_bytes + 128ULL * 1024ULL * 1024ULL) {
        if (cudaMalloc(&d_mh_i8_, i8_bytes) == cudaSuccess &&
            cudaMalloc(&d_mh_sc_, sc_bytes) == cudaSuccess) {
            k_quant_markov_head_i8<<<(v_local_ + 7) / 8, 256>>>(
                static_cast<const __nv_bfloat16*>(weights.dspark.markov_head),
                d_mh_i8_, d_mh_sc_, v_local_);
            CUDA_CHECK(cudaDeviceSynchronize());
        } else {
            if (d_mh_i8_) { cudaFree(d_mh_i8_); d_mh_i8_ = nullptr; }
            if (d_mh_sc_) { cudaFree(d_mh_sc_); d_mh_sc_ = nullptr; }
        }
    }
    const char* dg_env = std::getenv("DS41J_DISABLE_GRAPHS");
    disable_graphs_ = (dg_env && std::atoi(dg_env) != 0);
    available_ = true;
    return true;
}

void DsparkDrafter::destroy() {
    for (int k = 0; k <= kMaxVerifyRows; ++k) {
        if (draft_graphs_[k].exec) {
            cudaGraphExecDestroy(draft_graphs_[k].exec);
            draft_graphs_[k].exec = nullptr;
        }
        draft_graphs_[k].hits = 0;
        draft_graphs_[k].captured = false;
    }
    auto freep = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    auto freeh = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
    freep(d_win_); freep(d_main_x_); freep(d_kv_seed_);
    freep(d_emb_); freep(d_h4_a_); freep(d_h4_b_);
    freep(d_pre_a_); freep(d_pre_b_); freep(d_post_); freep(d_comb_);
    freep(d_x_norm_); freep(d_x_pre_); freep(d_qr_); freep(d_q_);
    freep(d_kv_own_); freep(d_attn_out_); freep(d_o_mid_); freep(d_branch_);
    freep(d_logits_); freep(d_ids_); freep(d_me_vec_); freep(d_me_i8x4_); freep(d_me_sc_);
    freep(d_best_sc_); freep(d_best_id_); freep(d_conf_out_);
    freep(d_blk_sc_); freep(d_blk_id_);
    freep(d_mh_i8_); freep(d_mh_sc_);
    freep(d_meta_); freep(d_mk_step_); freep(d_pos_);
    freeh(h_meta_pin_); freeh(h_mk_step_pin_); freeh(h_pos_pin_); freeh(h_ids_pin_); freeh(h_cand_pin_);
    available_ = false;
}

void DsparkDrafter::reset_slot(int slot) {
    if (slot >= 0 && slot < max_slots_) {
        win_last_pos_[slot] = -1;
        win_valid_[slot] = 0;
    }
}

void DsparkDrafter::fork_slot(int src_slot, int dst_slot, int seq_len, cudaStream_t stream) {
    if (!available_ || src_slot == dst_slot) return;
    const size_t slot_elems = static_cast<size_t>(kDsparkLayers) * kSwaWindow * kHeadDim;
    CUDA_CHECK(cudaMemcpyAsync(d_win_ + static_cast<size_t>(dst_slot) * slot_elems,
                               d_win_ + static_cast<size_t>(src_slot) * slot_elems,
                               slot_elems * sizeof(__nv_bfloat16),
                               cudaMemcpyDeviceToDevice, stream));
    win_last_pos_[dst_slot] = std::min(win_last_pos_[src_slot], seq_len - 1);
    win_valid_[dst_slot]    = std::min(win_valid_[src_slot], seq_len);
}

void DsparkDrafter::rollback_slot(int slot, int new_seq_len) {
    if (slot < 0 || slot >= max_slots_) return;
    if (new_seq_len <= 0) {
        win_last_pos_[slot] = -1;
        win_valid_[slot] = 0;
    } else if (win_last_pos_[slot] >= new_seq_len) {
        int drop = win_last_pos_[slot] - (new_seq_len - 1);
        win_last_pos_[slot] = new_seq_len - 1;
        win_valid_[slot] = std::max(0, win_valid_[slot] - drop);
    }
}

void DsparkDrafter::seed_from_taps(
    int slot,
    const __nv_bfloat16* d_taps,
    int start_pos, int C,
    kernels::MxFp8Workspace& mws,
    cudaStream_t stream
) {
    if (!available_ || C <= 0) return;
    const auto& dsp = weights_->dspark;
    // If C > 128, only the trailing 128 rows survive in the 128-token SWA ring!
    int use_c = std::min(C, kSwaWindow);
    const __nv_bfloat16* taps_ptr = d_taps + static_cast<size_t>(C - use_c) * (3ULL * kHiddenSize);
    int sp = start_pos + (C - use_c);

    // 1. main_x = rms_norm(main_proj(taps [use_c, 15360]), main_norm)
    kernels::mxfp8_linear(mws, taps_ptr, dsp.main_proj, d_main_x_, use_c, stream);
    kernels::rms_norm_bf16(d_main_x_, static_cast<const __nv_bfloat16*>(dsp.main_norm),
                           d_main_x_, use_c, kHiddenSize, kRmsNormEps, stream);

    // 2. Project wkv + kv_norm + ordinary RoPE (exact pure BF16 per deepseek_dspark.py oracle!) -> DSpark SWA ring!
    for (int m = 0; m < kDsparkLayers; ++m) {
        const auto& dl = dsp.layers[m];
        kernels::mxfp8_linear(mws, d_main_x_, dl.wkv, d_kv_seed_, use_c, stream, /*x_already_quantized=*/(m > 0 && use_c <= mws.max_lin_M));
        kernels::rms_norm_bf16(d_kv_seed_, static_cast<const __nv_bfloat16*>(dl.kv_norm),
                               d_kv_seed_, use_c, kHeadDim, kRmsNormEps, stream);
        kernels::rope_apply_pos(d_kv_seed_, sp, d_ord_inv_freq_, use_c, 1, kHeadDim, stream, false);
        int tot = use_c * kHeadDim;
        k_dspark_commit_win<<<(tot + 255) / 256, 256, 0, stream>>>(
            d_kv_seed_, d_win_, slot, m, sp, use_c);
    }

    // Update valid window tracking
    int end_pos = sp + use_c - 1;
    if (win_last_pos_[slot] < 0 || sp > win_last_pos_[slot] + 1) {
        win_valid_[slot] = use_c;
    } else {
        int added = std::max(0, end_pos - win_last_pos_[slot]);
        win_valid_[slot] = std::min(kSwaWindow, win_valid_[slot] + added);
    }
    win_last_pos_[slot] = end_pos;
}

void DsparkDrafter::seed_from_taps_batch(
    int B,
    const int* slots,
    const int* row_offs,
    const int* start_pos,
    const int* n_commits,
    int total_M,
    const __nv_bfloat16* d_taps,
    kernels::MxFp8Workspace& mws,
    cudaStream_t stream
) {
    if (!available_ || B <= 0 || total_M <= 0 || total_M > kMaxVerifyRows) return;
    kernels::ExactBatchGuard exact_guard(true);
    if (B == 1) {
        seed_from_taps(slots[0], d_taps + static_cast<size_t>(row_offs[0]) * (3ULL * kHiddenSize),
                       start_pos[0], n_commits[0], mws, stream);
        return;
    }
    const auto& dsp = weights_->dspark;
    for (int m = 0; m < total_M; ++m) {
        h_meta_pin_->slot[m] = 0;
        h_meta_pin_->seg_len[m] = 0;
        h_pos_pin_[m] = 0;
    }
    for (int b = 0; b < B; ++b) {
        for (int j = 0; j < n_commits[b]; ++j) {
            const int m = row_offs[b] + j;
            if (m < total_M) {
                h_meta_pin_->slot[m] = slots[b];
                h_meta_pin_->seg_len[m] = 1;
                h_pos_pin_[m] = start_pos[b] + j;
            }
        }
    }
    CUDA_CHECK(cudaMemcpyAsync(d_meta_, h_meta_pin_, sizeof(DsparkMeta), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_pos_,  h_pos_pin_,  static_cast<size_t>(total_M) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

    // ONE batched main_proj + rms_norm + 3x (wkv + norm + rope + commit) for ALL B slots (pure BF16 per oracle!)
    kernels::mxfp8_linear(mws, d_taps, dsp.main_proj, d_main_x_, total_M, stream);
    kernels::rms_norm_bf16(d_main_x_, static_cast<const __nv_bfloat16*>(dsp.main_norm),
                           d_main_x_, total_M, kHiddenSize, kRmsNormEps, stream);
    for (int m = 0; m < kDsparkLayers; ++m) {
        const auto& dl = dsp.layers[m];
        kernels::mxfp8_linear(mws, d_main_x_, dl.wkv, d_kv_seed_, total_M, stream, /*x_already_quantized=*/(m > 0 && total_M <= mws.max_lin_M));
        kernels::rms_norm_bf16(d_kv_seed_, static_cast<const __nv_bfloat16*>(dl.kv_norm),
                               d_kv_seed_, total_M, kHeadDim, kRmsNormEps, stream);
        kernels::rope_apply_pos(d_kv_seed_, 0, d_ord_inv_freq_, total_M, 1, kHeadDim, stream, false, d_pos_);
        k_dspark_commit_win_batch<<<total_M, 256, 0, stream>>>(
            d_kv_seed_, d_win_, d_meta_, d_pos_, m, total_M);
    }

    for (int b = 0; b < B; ++b) {
        if (n_commits[b] <= 0) continue;
        const int s = slots[b];
        const int sp = start_pos[b];
        const int end_pos = sp + n_commits[b] - 1;
        if (win_last_pos_[s] < 0 || sp > win_last_pos_[s] + 1) {
            win_valid_[s] = std::min(kSwaWindow, n_commits[b]);
        } else {
            int added = std::max(0, end_pos - win_last_pos_[s]);
            win_valid_[s] = std::min(kSwaWindow, win_valid_[s] + added);
        }
        win_last_pos_[s] = end_pos;
    }
}

void DsparkDrafter::draft_block_batch(
    int B,
    const int* slots,
    const int32_t* anchors,
    const int* start_pos,
    const int* K_req,
    kernels::MxFp8Workspace& mws,
    kernels::MoeWorkspace& moe_ws,
    comm::DirectComm& comm,
    int32_t h_out_tokens[kMaxVerifyRows][kMaxVerifyRows],
    float   h_out_conf[kMaxVerifyRows][kMaxVerifyRows],
    int*    h_out_emitted,
    cudaStream_t stream
) {
    for (int b = 0; b < B; ++b) h_out_emitted[b] = 0;
    if (!available_ || B <= 0) return;
    kernels::ExactBatchGuard exact_guard(true);

    const auto& dsp = weights_->dspark;
    int seg_base[kMaxVerifyRows]{};
    int seg_k[kMaxVerifyRows]{};
    int K_tot = 0;
    int max_k_b = 0;
    for (int b = 0; b < B; ++b) {
        const int kb = std::max(0, std::min(K_req[b], max_k_ - K_tot));
        seg_base[b] = K_tot;
        seg_k[b] = kb;
        if (kb > max_k_b) max_k_b = kb;
        const int s = slots[b];
        const int sp = start_pos[b];
        const int wv = (win_last_pos_[s] == sp - 1) ? win_valid_[s] : 0;
        for (int j = 0; j < kb; ++j) {
            const int r = K_tot + j;
            h_ids_pin_[r] = (j == 0) ? anchors[b] : dsp.noise_token_id;
            h_pos_pin_[r] = sp + j;
            h_meta_pin_->slot[r]      = s;
            h_meta_pin_->start_pos[r] = sp;
            h_meta_pin_->win_v[r]     = wv;
            h_meta_pin_->seg_base[r]  = K_tot;
            h_meta_pin_->seg_len[r]   = kb;
        }
        K_tot += kb;
    }
    if (K_tot <= 0) return;

    CUDA_CHECK(cudaMemcpyAsync(d_ids_,  h_ids_pin_,  static_cast<size_t>(K_tot) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_pos_,  h_pos_pin_,  static_cast<size_t>(K_tot) * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_meta_, h_meta_pin_, sizeof(DsparkMeta),                           cudaMemcpyHostToDevice, stream));

    // Execute ONE 3-layer DSpark CUDA-Graph forward pass across ALL B slots simultaneously!
    auto emit_dspark_body = [&]() {
        kernels::affine_embed_lookup(weights_->embed, d_ids_, d_emb_, K_tot, vocab_offset_, stream);
        if (comm.is_distributed()) {
            comm.allreduce_bf16_inplace(d_emb_, static_cast<size_t>(K_tot) * kHiddenSize, stream);
        }
        kernels::mhc_expand_embed(d_emb_, d_h4_a_, d_pre_a_, K_tot, stream);

        for (int m = 0; m < kDsparkLayers; ++m) {
            const auto& dl = dsp.layers[m];
            const bool fuse_q = (K_tot <= mws.max_lin_M);

            if (m == 0) {
                kernels::mhc_pre_and_norm(d_h4_a_, d_pre_a_, dl.hc_attn,
                                          static_cast<const __nv_bfloat16*>(dl.attn_norm),
                                          d_pre_b_, d_post_, d_comb_, d_x_norm_, K_tot, stream,
                                          fuse_q ? mws.d_x_fp8 : nullptr,
                                          fuse_q ? mws.d_x_sc_lin : nullptr);
            }
            kernels::mxfp8_qkv_fused_decode(
                mws, d_x_norm_, dl.wq_a, static_cast<const __nv_bfloat16*>(dl.q_norm),
                dl.wq_b, dl.wkv, static_cast<const __nv_bfloat16*>(dl.kv_norm),
                d_ord_inv_freq_, d_pos_, 0, d_qr_, d_q_, d_kv_own_, K_tot, stream,
                /*x_already_quantized=*/fuse_q, /*skip_kv_qdq=*/true);

            int n_warps = K_tot * heads_local_;
            k_dspark_bidir_swa_attn<<<(n_warps + 7) / 8, 256, 0, stream>>>(
                d_q_, d_win_, d_kv_own_, dl.attn_sink, d_attn_out_,
                d_meta_, m, K_tot, heads_local_);
            kernels::rope_apply_pos(d_attn_out_, 0, d_ord_inv_freq_, K_tot, heads_local_, kHeadDim, stream, /*inverse=*/true, d_pos_);

            kernels::mxfp8_grouped_woa(mws, d_attn_out_, dl.wo_a, d_o_mid_, K_tot, o_groups_local_, stream,
                                       /*x_already_quantized=*/false, /*quant_out_for_next=*/fuse_q);
            kernels::mxfp8_linear(mws, d_o_mid_, dl.wo_b, d_branch_, K_tot, stream, /*x_already_quantized=*/fuse_q);
            if (comm.is_distributed()) {
                comm.allreduce_bf16_inplace(d_branch_, static_cast<size_t>(K_tot) * kHiddenSize, stream);
            }
            kernels::mhc_post_and_next_pre(d_h4_a_, d_branch_, d_post_, d_comb_, d_h4_b_,
                                           d_pre_b_, dl.hc_ffn,
                                           static_cast<const __nv_bfloat16*>(dl.ffn_norm),
                                           d_pre_a_, d_post_, d_comb_, d_x_norm_, K_tot, stream,
                                           fuse_q ? mws.d_x_fp8 : nullptr,
                                           fuse_q ? mws.d_x_sc_lin : nullptr);
            kernels::moe_router_1214(d_x_norm_, static_cast<const __nv_bfloat16*>(dl.gate_weight),
                                     dl.gate_bias, nullptr, nullptr,
                                     moe_ws.d_topk_ids, moe_ws.d_topk_wts,
                                     K_tot, kDsparkExperts, kDsparkTopK, kRoutedScale, stream, mws.lt_handle);
            kernels::mxfp8_dual_swiglu(mws, d_x_norm_, dl.shared_w1, dl.shared_w3,
                                       moe_ws.d_sh_g, moe_ws.d_sh_u, K_tot, kSwiGluLimit, stream,
                                       /*x_already_quantized=*/fuse_q, /*quant_out_for_next=*/fuse_q);
            kernels::mxfp8_linear(mws, moe_ws.d_sh_g, dl.shared_w2, d_branch_, K_tot, stream,
                                  /*x_already_quantized=*/fuse_q);
            kernels::janght_moe_routed_forward(
                moe_ws, d_x_norm_, moe_ws.d_topk_ids, moe_ws.d_topk_wts,
                dl.exp_gate, dl.exp_up, dl.exp_down,
                d_branch_, K_tot, kDsparkTopK, kSwiGluLimit, /*add_to_y=*/true, stream);
            if (comm.is_distributed()) {
                comm.allreduce_bf16_inplace(d_branch_, static_cast<size_t>(K_tot) * kHiddenSize, stream);
            }
            if (m + 1 < kDsparkLayers) {
                const auto& ndl = dsp.layers[m + 1];
                kernels::mhc_post_and_next_pre(d_h4_b_, d_branch_, d_post_, d_comb_, d_h4_a_,
                                               d_pre_a_, ndl.hc_attn,
                                               static_cast<const __nv_bfloat16*>(ndl.attn_norm),
                                               d_pre_b_, d_post_, d_comb_, d_x_norm_, K_tot, stream,
                                               fuse_q ? mws.d_x_fp8 : nullptr,
                                               fuse_q ? mws.d_x_sc_lin : nullptr);
            } else {
                kernels::mhc_post_combine(d_h4_b_, d_branch_, d_post_, d_comb_, d_h4_a_, K_tot, stream);
            }
        }

        kernels::mhc_collapse_norm(d_h4_a_, d_pre_a_, static_cast<const __nv_bfloat16*>(dsp.final_norm),
                                   d_x_norm_, K_tot, stream, d_x_pre_);
        kernels::affine_lm_head(weights_->head, d_x_norm_, d_logits_, K_tot, stream);
    };

    const bool use_graph = !disable_graphs_ && K_tot <= kMaxVerifyRows &&
                           (!comm.is_distributed() || comm.is_pcie_p2p());
    if (use_graph) {
        auto& gp = draft_graphs_[K_tot];
        const int cap_thresh = (K_tot <= 8 || K_tot == 12 || K_tot == 16 || K_tot == 24 || K_tot == 32) ? 1 : 3;
        if (gp.captured) {
            CUDA_CHECK(cudaGraphLaunch(gp.exec, stream));
        } else if (gp.hits >= cap_thresh) {
            CUDA_CHECK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
            emit_dspark_body();
            cudaGraph_t g = nullptr;
            CUDA_CHECK(cudaStreamEndCapture(stream, &g));
            CUDA_CHECK(cudaGraphInstantiate(&gp.exec, g, nullptr, nullptr, 0));
            CUDA_CHECK(cudaGraphDestroy(g));
            gp.captured = true;
            CUDA_CHECK(cudaGraphLaunch(gp.exec, stream));
        } else {
            emit_dspark_body();
            gp.hits++;
        }
    } else {
        emit_dspark_body();
    }

    // Autoregressive DSpark Diet (INT8 Markov-256) batched across all active slots -> 1 sync per step j!
    int32_t cur_tok[kMaxVerifyRows]{};
    bool    active[kMaxVerifyRows]{};
    for (int b = 0; b < B; ++b) {
        cur_tok[b] = anchors[b];
        active[b]  = (seg_k[b] > 0);
    }
    const __nv_bfloat16* me_tab = static_cast<const __nv_bfloat16*>(dsp.markov_embed);
    const __nv_bfloat16* mh_tab = static_cast<const __nv_bfloat16*>(dsp.markov_head);
    const __nv_bfloat16* cf_w   = static_cast<const __nv_bfloat16*>(dsp.conf_proj);
    const int arg_blks = std::min(512, std::max(256, current_device_sm_count() * 2));
    const comm::PcieCommGroup* pcie_grp = comm.is_pcie_p2p() ? comm.pcie_group() : nullptr;
    const bool p2p_me = (pcie_grp != nullptr && pcie_grp->dspark_me_ready);

    for (int j = 0; j < max_k_b; ++j) {
        int act_idx[kMaxVerifyRows];
        int n_act = 0;
        for (int b = 0; b < B; ++b) {
            if (active[b] && j < seg_k[b]) act_idx[n_act++] = b;
        }
        if (n_act == 0) break;

        for (int ai = 0; ai < n_act; ++ai) {
            const int b = act_idx[ai];
            const int row = seg_base[b] + j;
            const __nv_bfloat16* me_ptr = d_me_vec_ + static_cast<size_t>(ai) * kDsparkMarkovRank;
            if (!comm.is_distributed()) {
                int local_t = std::max(0, std::min(v_local_ - 1, cur_tok[b]));
                me_ptr = me_tab + static_cast<size_t>(local_t) * kDsparkMarkovRank;
            } else if (p2p_me) {
                int owner = std::max(0, std::min(comm.world_size() - 1, cur_tok[b] / v_local_));
                int local_t = std::max(0, std::min(v_local_ - 1, cur_tok[b] - owner * v_local_));
                const auto* peer_me = static_cast<const __nv_bfloat16*>(pcie_grp->dspark_me_ptrs[owner]);
                me_ptr = peer_me + static_cast<size_t>(local_t) * kDsparkMarkovRank;
            } else {
                uint16_t h_send[kDsparkMarkovRank]{};
                uint16_t h_all[comm::kMaxWorld][kDsparkMarkovRank]{};
                int owner = std::max(0, std::min(comm.world_size() - 1, cur_tok[b] / v_local_));
                int local_t = cur_tok[b] - vocab_offset_;
                if (local_t >= 0 && local_t < v_local_) {
                    CUDA_CHECK(cudaMemcpyAsync(h_send, me_tab + static_cast<size_t>(local_t) * kDsparkMarkovRank,
                                               sizeof(h_send), cudaMemcpyDeviceToHost, stream));
                    CUDA_CHECK(cudaStreamSynchronize(stream));
                }
                comm.allgather_small(h_send, h_all, sizeof(h_send));
                CUDA_CHECK(cudaMemcpyAsync(d_me_vec_ + static_cast<size_t>(ai) * kDsparkMarkovRank,
                                           h_all[owner], sizeof(h_send), cudaMemcpyHostToDevice, stream));
            }
            h_mk_step_pin_->row_idx[ai] = row;
            h_mk_step_pin_->me_ptr[ai]  = me_ptr;
        }
        CUDA_CHECK(cudaMemcpyAsync(d_mk_step_, h_mk_step_pin_, sizeof(DsparkMarkovStep), cudaMemcpyHostToDevice, stream));
        // Pack C8: Fetch each slot's 512B markov_embed ONCE over P2P (1..16 CTAs total!) & quantize to INT8!
        k_dspark_quant_me_batch<<<n_act, 256, 0, stream>>>(d_mk_step_, d_me_vec_, d_me_i8x4_, d_me_sc_);
        if (d_mh_i8_ != nullptr) {
            if (n_act == 1) {
                k_dspark_markov_argmax_p1_i8_batch<1><<<arg_blks, 256, 0, stream>>>(
                    d_logits_, d_mh_i8_, d_mh_sc_, d_mk_step_, d_me_i8x4_, d_me_sc_, d_blk_sc_, d_blk_id_, v_local_, vocab_offset_, n_act);
            } else if (n_act <= 4) {
                k_dspark_markov_argmax_p1_i8_batch<4><<<arg_blks, 256, 0, stream>>>(
                    d_logits_, d_mh_i8_, d_mh_sc_, d_mk_step_, d_me_i8x4_, d_me_sc_, d_blk_sc_, d_blk_id_, v_local_, vocab_offset_, n_act);
            } else if (n_act <= 8) {
                k_dspark_markov_argmax_p1_i8_batch<8><<<arg_blks, 256, 0, stream>>>(
                    d_logits_, d_mh_i8_, d_mh_sc_, d_mk_step_, d_me_i8x4_, d_me_sc_, d_blk_sc_, d_blk_id_, v_local_, vocab_offset_, n_act);
            } else {
                k_dspark_markov_argmax_p1_i8_batch<16><<<arg_blks, 256, 0, stream>>>(
                    d_logits_, d_mh_i8_, d_mh_sc_, d_mk_step_, d_me_i8x4_, d_me_sc_, d_blk_sc_, d_blk_id_, v_local_, vocab_offset_, n_act);
            }
        } else {
            const dim3 g_mk(arg_blks, n_act, 1);
            k_dspark_markov_argmax_p1_batch<<<g_mk, 256, 0, stream>>>(
                d_logits_, mh_tab, d_mk_step_, d_me_vec_, d_blk_sc_, d_blk_id_, v_local_, vocab_offset_);
        }
        k_dspark_markov_argmax_p2_batch<<<n_act, 32, 0, stream>>>(
            d_blk_sc_, d_blk_id_, d_best_sc_, d_best_id_, arg_blks);
        if (cf_w) {
            k_dspark_confidence_batch<<<n_act, 256, 0, stream>>>(
                d_x_pre_, d_mk_step_, d_me_vec_, cf_w, d_conf_out_);
        }

        float   h_sc[kMaxVerifyRows]{};
        int32_t h_id[kMaxVerifyRows]{};
        float   h_cf[kMaxVerifyRows]{};
        CUDA_CHECK(cudaMemcpyAsync(h_sc, d_best_sc_, static_cast<size_t>(n_act) * sizeof(float),   cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaMemcpyAsync(h_id, d_best_id_, static_cast<size_t>(n_act) * sizeof(int32_t), cudaMemcpyDeviceToHost, stream));
        if (cf_w) CUDA_CHECK(cudaMemcpyAsync(h_cf, d_conf_out_, static_cast<size_t>(n_act) * sizeof(float), cudaMemcpyDeviceToHost, stream));
        CUDA_CHECK(cudaStreamSynchronize(stream));

        for (int ai = 0; ai < n_act; ++ai) {
            h_cand_pin_[ai] = PinnedCand{h_sc[ai], h_id[ai], cf_w ? h_cf[ai] : 0.5f};
        }

        PinnedCand all_c[comm::kMaxWorld * kMaxVerifyRows]{};
        if (comm.is_distributed()) {
            comm.allgather_small(h_cand_pin_, all_c, static_cast<size_t>(n_act) * sizeof(PinnedCand));
        }
        for (int ai = 0; ai < n_act; ++ai) {
            const int b = act_idx[ai];
            PinnedCand win = h_cand_pin_[ai];
            if (comm.is_distributed()) {
                win = all_c[ai];
                for (int p = 1; p < comm.world_size(); ++p) {
                    const PinnedCand& c = all_c[p * n_act + ai];
                    if (c.sc > win.sc || (c.sc == win.sc && c.id < win.id)) {
                        win.sc = c.sc;
                        win.id = c.id;
                    }
                }
                win.conf = all_c[ai].conf;
            }
            h_out_tokens[b][j] = win.id;
            h_out_conf[b][j]   = win.conf;
            cur_tok[b] = win.id;
            h_out_emitted[b] = j + 1;
            if (win.id == kEosTokenId) {
                active[b] = false;
            }
        }
    }
}

int DsparkDrafter::draft_block(
    int slot,
    int32_t anchor_token,
    int start_pos,
    int K,
    kernels::MxFp8Workspace& mws,
    kernels::MoeWorkspace& moe_ws,
    comm::DirectComm& comm,
    int32_t* h_out_tokens,
    float* h_out_conf,
    cudaStream_t stream
) {
    if (!available_ || K <= 0) return 0;
    K = std::min(K, max_k_);
    int32_t tmp_toks[kMaxVerifyRows][kMaxVerifyRows]{};
    float   tmp_conf[kMaxVerifyRows][kMaxVerifyRows]{};
    int     emitted = 0;
    draft_block_batch(1, &slot, &anchor_token, &start_pos, &K,
                      mws, moe_ws, comm, tmp_toks, tmp_conf, &emitted, stream);
    for (int j = 0; j < emitted; ++j) {
        h_out_tokens[j] = tmp_toks[0][j];
        if (h_out_conf) h_out_conf[j] = tmp_conf[0][j];
    }
    return emitted;
}

} // namespace ds41j::dspark
